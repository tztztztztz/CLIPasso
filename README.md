# Minimal Implementation of CLIPasso

- This is **not official** implementation, just learn it for fun!


[Original Project](https://clipasso.github.io/clipasso/)

## Results

Target images:

<table>
  <tr>
    <td align="center"><img src="images/flamingo.png" alt="Flamingo target" width="260"></td>
    <td align="center"><img src="images/rose.jpeg" alt="Rose target" width="260"></td>
  </tr>
  <tr>
    <td align="center">Flamingo</td>
    <td align="center">Rose</td>
  </tr>
</table>

Optimization videos:

<table>
  <tr>
    <td align="center"><img src="assets/videos/flamingo_optimization.gif" alt="Flamingo optimization" width="260"></td>
    <td align="center"><img src="assets/videos/rose_optimization.gif" alt="Rose optimization" width="260"></td>
  </tr>
  <tr>
    <td align="center">Flamingo</td>
    <td align="center">Rose</td>
  </tr>
</table>

## Installation

### setup python env

    uv sync
    source .venv/bin/activate

### Build diffvg

    git clone --recursive https://github.com/BachiLi/diffvg
    cd diffvg
    python setup.py install
    

## Implementation Notes

### Diffvg Rendering

`diffrender` returns an RGBA image with shape `(H, W, 4)`. The background is transparent, so composite it over white before passing it to CLIP:

```python
alpha = img[..., 3:4]
img = img[..., :3] * alpha + torch.ones_like(img[..., :3]) * (1.0 - alpha)
```

After this, `img` is RGB with values in `[0, 1]`.

### Device Consistency

Keep `pydiffvg`, strokes, target image, and CLIP on the same device:

```python
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
pydiffvg.set_use_gpu(device.type == "cuda")
```

Device mismatch can easily happen between source CLIP features and target CLIP features.

### CLIP Features

For CLIPasso-style geometric loss with RN101, use the intermediate layer2 and layer3 features, not layer3 and layer4:

```text
layer2: (28, 28, 512)
layer3: (14, 14, 1024)
```

The final image embedding is useful for semantic matching, but it should be weighted lower than geometric feature loss.

### Loss Scaling

Do not use `reduction="sum"` for CLIP feature maps. It makes the geometric loss huge because the feature maps contain many values.

Use mean feature loss:

```python
geometric_loss = mse(layer2, target_layer2) + mse(layer3, target_layer3)
loss = geometric_loss + 0.1 * semantic_loss
```

This is closer to the official CLIPasso implementation.

### Augmentation

Augmentation is critical. Without it, the optimizer often finds brittle stroke patterns that only match one fixed view. With augmentation, the sketch must match the target under small crop/perspective changes, which encourages real object structure.

Official-style default:

```text
1 normal pair + 4 augmented pairs
RandomPerspective + RandomResizedCrop
```

Apply the same random transform to sketch and target by concatenating them before augmentation:

```python
augmented_pair = augment(torch.cat([sketch, target], dim=0))
```

Tensor augmentations are differentiable with respect to the sketch image, so gradients still flow back through CLIP and diffvg to the stroke points.

### Initialization

Do not initialize all four Bezier control points independently across the full canvas. That creates long tangled strokes and makes optimization harder.

Better random initialization:

```text
p0 = random point
p1 = p0 + small offset
p2 = p1 + small offset
p3 = p2 + small offset
```

This matches the official random initialization idea. The default local radius is `0.05` in normalized coordinates.

### Normalized Points and Learning Rate

Optimize normalized stroke points in `[0, 1]`, then scale to canvas coordinates only for rendering:

```python
strokes = strokes_n * (CANVAS_SIZE - 1)
```

This makes the learning rate easier to reason about. Watch gradient statistics:

```text
grad_norm
grad_abs_mean
grad_abs_max
```

If `lr * grad_abs_mean` is too large relative to `[0, 1]`, the strokes will jump too much.

### Useful Switches

```bash
NUM_STROKES=16
NUM_ITERS=500
INIT_METHOD=local     # local or uniform
USE_AUG=1             # 1 or 0
NUM_AUG_CLIP=4
```

Use `INIT_METHOD=uniform` or `USE_AUG=0` only for debugging comparisons.


## Advanced Improvements

The current optimization is sensitive to random initialization. Even with local stroke initialization and augmentation, different random seeds can produce noticeably different sketches.

A useful next improvement is to initialize strokes from image structure instead of pure random points, following the original CLIPasso paper more closely:

- Use a ViT/CLIP saliency or attention map to place initial strokes on important object regions.
- Combine the saliency map with border or edge detection so strokes start near meaningful contours.
- Run multiple random seeds and keep the best result according to the CLIP feature loss.

This should make optimization more stable and reduce failed runs caused by poor initial stroke placement.
