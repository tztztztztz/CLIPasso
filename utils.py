import os

import torch
import torch.nn.functional as F
import pydiffvg


_CLIP_MODEL = None
_CLIP_DEVICE = None


def _points_tensor(stroke):
    points = torch.as_tensor(stroke, dtype=torch.float32)
    if points.numel() == 8:
        points = points.reshape(4, 2)
    if points.shape != (4, 2):
        raise ValueError("each stroke must contain four 2D Bezier control points")
    return points.contiguous()


def diffrender(S, W, H):
    """
    Render a list of points using diffvg.

    Parameters:
        S: strokes, each with four 2D points for one cubic Bezier curve.
           Accepts shape (4, 2), (N, 4, 2), or flattened strokes of length 8.
        W: width of the image
        H: height of the image

    Returns:
        img: RGBA image tensor with shape (H, W, 4)
    """
    W = int(W)
    H = int(H)
    if W <= 0 or H <= 0:
        raise ValueError("W and H must be positive")

    if isinstance(S, torch.Tensor) and S.ndim == 2:
        strokes = [S]
    else:
        strokes = list(S)

    if not strokes:
        return torch.zeros(H, W, 4, dtype=torch.float32, device=pydiffvg.get_device())

    shapes = []
    shape_groups = []
    stroke_color = torch.tensor([0.0, 0.0, 0.0, 1.0])
    num_control_points = torch.tensor([2], dtype=torch.int32)

    for stroke in strokes:
        path = pydiffvg.Path(
            num_control_points=num_control_points,
            points=_points_tensor(stroke),
            stroke_width=torch.tensor(1.5),
            is_closed=False,
        )
        shapes.append(path)
        shape_groups.append(
            pydiffvg.ShapeGroup(
                shape_ids=torch.tensor([len(shapes) - 1], dtype=torch.int32),
                fill_color=None,
                stroke_color=stroke_color,
            )
        )

    scene_args = pydiffvg.RenderFunction.serialize_scene(W, H, shapes, shape_groups)
    render = pydiffvg.RenderFunction.apply
    return render(W, H, 2, 2, 0, None, *scene_args)


def _load_clip_model(device):
    global _CLIP_MODEL, _CLIP_DEVICE

    if _CLIP_MODEL is not None and _CLIP_DEVICE == torch.device(device):
        return _CLIP_MODEL

    import clip

    cache_dir = os.environ.get(
        "CLIP_CACHE_DIR",
        os.path.join(os.path.dirname(__file__), ".cache", "clip"),
    )
    os.makedirs(cache_dir, exist_ok=True)

    model, _ = clip.load("RN101", device=device, jit=False, download_root=cache_dir)
    model.eval()
    for param in model.parameters():
        param.requires_grad_(False)

    _CLIP_MODEL = model
    _CLIP_DEVICE = torch.device(device)
    return _CLIP_MODEL


def _prepare_clip_image(img, device, resolution):
    if not isinstance(img, torch.Tensor):
        img = torch.as_tensor(img, dtype=torch.float32)

    img = img.to(device=device, dtype=torch.float32)
    if img.ndim == 3:
        if img.shape[-1] in (3, 4):
            img = img[..., :3].permute(2, 0, 1).unsqueeze(0)
        elif img.shape[0] in (3, 4):
            img = img[:3].unsqueeze(0)
        else:
            raise ValueError("img must have shape (H, W, 3), (H, W, 4), or (3, H, W)")
    elif img.ndim == 4:
        if img.shape[-1] in (3, 4):
            img = img[..., :3].permute(0, 3, 1, 2)
        elif img.shape[1] in (3, 4):
            img = img[:, :3]
        else:
            raise ValueError("batched img must have shape (N, H, W, 3) or (N, 3, H, W)")
    else:
        raise ValueError("img must be a 3D or 4D tensor")

    if img.shape[2] != resolution or img.shape[3] != resolution:
        img = F.interpolate(img, size=(resolution, resolution), mode="bicubic", align_corners=False)

    mean = torch.tensor([0.48145466, 0.4578275, 0.40821073], device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.26862954, 0.26130258, 0.27577711], device=device).view(1, 3, 1, 1)
    return (img.clamp(0.0, 1.0) - mean) / std


def clip_feature(img):
    """
        compute CLIP model feature of an image. 

        This function first load popolar OpenAI CLIP model, which I have installed by git+https://github.com/openai/CLIP.git.
        Use ResNet-101 CLIP model.

        1. extract its final embedding feature
        2. extract its intermediate feature at layer 2 and layer 3

        Parameters:
            img: image tensor with values in [0, 1] and shape (H, W, 3).
                 Batched/channel-first tensors are also accepted.
        Returns:
            emb: final CLIP image embedding with shape (1, 512) for one image
            l2_feature: layer2 feature map, usually shape (28, 28, 512)
            l3_feature: layer3 feature map, usually shape (14, 14, 1024)
    """
    if not isinstance(img, torch.Tensor):
        img = torch.as_tensor(img, dtype=torch.float32)

    device = img.device if img.is_cuda else torch.device("cpu")
    model = _load_clip_model(device)
    visual = model.visual

    features = {}

    def save_feature(name):
        def hook(_module, _inputs, output):
            features[name] = output

        return hook

    handles = [
        visual.layer2.register_forward_hook(save_feature("layer2")),
        visual.layer3.register_forward_hook(save_feature("layer3")),
    ]
    try:
        clip_img = _prepare_clip_image(img, device, visual.input_resolution)
        clip_img = clip_img.type(next(visual.parameters()).dtype)
        emb = model.encode_image(clip_img).float()
    finally:
        for handle in handles:
            handle.remove()

    l2_feature = features["layer2"].float().permute(0, 2, 3, 1)
    l3_feature = features["layer3"].float().permute(0, 2, 3, 1)

    if l2_feature.shape[0] == 1:
        l2_feature = l2_feature[0]
        l3_feature = l3_feature[0]

    return emb, l2_feature, l3_feature
