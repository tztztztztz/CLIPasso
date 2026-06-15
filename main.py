import os
import subprocess

import numpy as np
from PIL import Image

import torch
import torch.nn.functional as F
import pydiffvg
from torchvision import transforms
from utils import clip_feature, diffrender


CANVAS_SIZE = 224
RESULT_DIR = "results/optimization"
NUM_STROKES = 16
NUM_ITERS = 500
INIT_RADIUS = 0.05
INIT_METHOD = "local"
NUM_AUG_CLIP = 4
USE_AUG = True


def compute_loss(emb, l2_feat, l3_feat, tgt_emb, tgt_l2_feat, tgt_l3_feat, semantic_weight=0.1):
    """
       Compute semantci and geometric loss between the source and target image.
       for embebdding semantic , we minize the cosine similarity loss
       for feature geometric, we minize the L2 loss

       Arguments:
        emb: source image embedding
        l2_feat: source image layer2 feature
        l3_feat: source image layer3 feature
        tgt_emb: target image embedding
        tgt_l2_feat: target image layer2 feature
        tgt_l3_feat: target image layer3 feature
        semantic_weight: weight for semantic embedding loss
        
        Returns:
        loss: total loss
    """

    tgt_emb = tgt_emb.detach().to(device=emb.device, dtype=emb.dtype)
    tgt_l2_feat = tgt_l2_feat.detach().to(device=l2_feat.device, dtype=l2_feat.dtype)
    tgt_l3_feat = tgt_l3_feat.detach().to(device=l3_feat.device, dtype=l3_feat.dtype)

    semantic_loss = 1.0 - F.cosine_similarity(emb, tgt_emb, dim=-1).mean()
    l2_loss = F.mse_loss(l2_feat, tgt_l2_feat, reduction="mean")
    l3_loss = F.mse_loss(l3_feat, tgt_l3_feat, reduction="mean")
    geometric_loss = l2_loss + l3_loss

    loss = geometric_loss + semantic_weight * semantic_loss

    semantic_loss_value = semantic_loss.item()
    geometric_loss_value = geometric_loss.item()
    total_loss_value = loss.item()

    return loss, semantic_loss_value, geometric_loss_value, total_loss_value


def composite_white(rgba):
    alpha = rgba[..., 3:4]
    white = torch.ones_like(rgba[..., :3])
    return rgba[..., :3] * alpha + white * (1.0 - alpha)


def render_strokes(strokes_n):
    strokes = strokes_n * float(CANVAS_SIZE - 1)
    rgba = diffrender(strokes, CANVAS_SIZE, CANVAS_SIZE)
    return composite_white(rgba)


def hwc_to_nchw(img):
    return img.permute(2, 0, 1).unsqueeze(0)


def make_affine_augment():
    return transforms.Compose(
        [
            transforms.RandomPerspective(fill=0, p=1.0, distortion_scale=0.5),
            transforms.RandomResizedCrop(
                224,
                scale=(0.8, 0.8),
                ratio=(1.0, 1.0),
                antialias=True,
            ),
        ]
    )


def make_augmented_batches(sketch_hwc, target_nchw, augment, num_aug):
    sketch_nchw = hwc_to_nchw(sketch_hwc)
    sketch_augs = [sketch_nchw]
    target_augs = [target_nchw]

    for _ in range(num_aug):
        augmented_pair = augment(torch.cat([sketch_nchw, target_nchw], dim=0))
        sketch_augs.append(augmented_pair[0].unsqueeze(0))
        target_augs.append(augmented_pair[1].unsqueeze(0))

    return torch.cat(sketch_augs, dim=0), torch.cat(target_augs, dim=0)


def env_flag(name, default):
    value = os.environ.get(name)
    if value is None:
        return default
    return value.lower() in ("1", "true", "yes", "on")


def init_random_strokes(num_strokes, device, radius=INIT_RADIUS):
    p0 = torch.rand(num_strokes, 1, 2, device=device)
    offsets = radius * (torch.rand(num_strokes, 3, 2, device=device) - 0.5)
    points = torch.cat([p0, p0 + torch.cumsum(offsets, dim=1)], dim=1)
    points.requires_grad_(True)
    return points


def init_uniform_strokes(num_strokes, device):
    return torch.rand(num_strokes, 4, 2, device=device, requires_grad=True)


def init_strokes(num_strokes, device, method=INIT_METHOD):
    if method == "local":
        return init_random_strokes(num_strokes, device)
    if method == "uniform":
        return init_uniform_strokes(num_strokes, device)
    raise ValueError(f"unknown init method: {method}")


def save_frame(img, path):
    pydiffvg.imwrite(img.detach().cpu(), path, gamma=2.2)


def image_to_uint8(img):
    img = img.detach().cpu().clamp(0.0, 1.0)
    img = img.pow(1.0 / 2.2)
    return (img.numpy() * 255.0).astype(np.uint8)


def make_video(frames, output_path, fps=24):
    if not frames:
        print("No frames to write; skipping video generation")
        return

    try:
        subprocess.run(
            ["ffmpeg", "-version"],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    except (FileNotFoundError, subprocess.CalledProcessError):
        print("ffmpeg not found; skipping video generation")
        return

    height, width, _channels = frames[0].shape
    process = subprocess.Popen(
        [
            "ffmpeg",
            "-y",
            "-f",
            "rawvideo",
            "-vcodec",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{width}x{height}",
            "-r",
            str(fps),
            "-i",
            "-",
            "-an",
            "-vcodec",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            output_path,
        ],
        stdin=subprocess.PIPE,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.STDOUT,
    )
    for frame in frames:
        process.stdin.write(frame.tobytes())
    process.stdin.close()
    process.wait()
    if process.returncode != 0:
        raise RuntimeError("ffmpeg failed while writing optimization video")


def clear_old_frames(frame_dir):
    for filename in os.listdir(frame_dir):
        if filename.startswith("iter_") and filename.endswith(".png"):
            os.remove(os.path.join(frame_dir, filename))


def grad_stats(param):
    if param.grad is None:
        return 0.0, 0.0, 0.0

    grad = param.grad.detach()
    return (
        float(grad.norm()),
        float(grad.abs().mean()),
        float(grad.abs().max()),
    )


def main():
    os.makedirs(RESULT_DIR, exist_ok=True)
    clear_old_frames(RESULT_DIR)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    pydiffvg.set_use_gpu(device.type == "cuda")
    print("Using device:", device)

    # Initialize M random cubic Bezier strokes.
    num_strokes = int(os.environ.get("NUM_STROKES", str(NUM_STROKES)))
    init_method = os.environ.get("INIT_METHOD", INIT_METHOD)
    strokes_n = init_strokes(num_strokes, device, init_method)
    print("Number of strokes:", num_strokes)
    print("Init method:", init_method)

    # load target image
    tgt_img = Image.open("images/rose.jpeg").convert("RGB")
    tgt_img = np.array(tgt_img).astype(np.float32) / 255.0
    tgt_img = torch.from_numpy(tgt_img).permute(2, 0, 1).unsqueeze(0)
    tgt_img = tgt_img.to(device)
    if tgt_img.shape[-2:] != (CANVAS_SIZE, CANVAS_SIZE):
        tgt_img = F.interpolate(
            tgt_img,
            size=(CANVAS_SIZE, CANVAS_SIZE),
            mode="bicubic",
            align_corners=False,
        ).clamp(0.0, 1.0)

    # Optimize strokes, keep rendered frames in memory, then write one video.
    num_iters = int(os.environ.get("NUM_ITERS", str(NUM_ITERS)))
    use_aug = env_flag("USE_AUG", USE_AUG)
    num_aug_clip = int(os.environ.get("NUM_AUG_CLIP", str(NUM_AUG_CLIP))) if use_aug else 0
    augment = make_affine_augment()
    optimizer = torch.optim.AdamW([strokes_n], lr=0.01)
    frames = []
    init_img = render_strokes(strokes_n)
    save_frame(init_img, os.path.join(RESULT_DIR, "init.png"))
    print("Use augmentation:", use_aug)
    print("Number of CLIP augmentations:", num_aug_clip)

    for i in range(num_iters):
        optimizer.zero_grad()

        img = render_strokes(strokes_n)
        sketch_batch, target_batch = make_augmented_batches(img, tgt_img, augment, num_aug_clip)
        emb, l2_feat, l3_feat = clip_feature(sketch_batch)
        with torch.no_grad():
            tgt_emb, tgt_l2_feat, tgt_l3_feat = clip_feature(target_batch)
        loss, semantic_loss_value, geometric_loss_value, total_loss_value = compute_loss(
            emb,
            l2_feat,
            l3_feat,
            tgt_emb,
            tgt_l2_feat,
            tgt_l3_feat,
        )

        loss.backward()
        grad_norm, grad_abs_mean, grad_abs_max = grad_stats(strokes_n)
        optimizer.step()

        with torch.no_grad():
            strokes_n.clamp_(0.0, 1.0)

        frames.append(image_to_uint8(img))
        print(
            f"iter {i:04d} total_loss {total_loss_value:.6f} "
            f"semantic_loss {semantic_loss_value:.6f} "
            f"geometric_loss {geometric_loss_value:.6f} "
            f"grad_norm {grad_norm:.6f} "
            f"grad_abs_mean {grad_abs_mean:.6f} "
            f"grad_abs_max {grad_abs_max:.6f}"
        )

    final_img = render_strokes(strokes_n)
    save_frame(final_img, os.path.join(RESULT_DIR, "final.png"))
    make_video(frames, os.path.join(RESULT_DIR, "out.mp4"))


if __name__ == "__main__":
    main()
