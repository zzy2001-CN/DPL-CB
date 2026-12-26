import torch
import torch.nn.functional as F


def _rand_uniform(batch_size, low, high, device, dtype):
    return torch.empty(batch_size, 1, 1, 1, device=device, dtype=dtype).uniform_(
        low, high
    )


def _apply_batch_mask(x, transformed, probability):
    if probability <= 0:
        return x
    mask = (torch.rand(x.size(0), 1, 1, 1, device=x.device) < probability).to(
        dtype=x.dtype
    )
    return x * (1.0 - mask) + transformed * mask


def _box_blur(x, kernel_size=3):
    padding = kernel_size // 2
    kernel = torch.ones(
        x.size(1), 1, kernel_size, kernel_size, device=x.device, dtype=x.dtype
    )
    kernel = kernel / float(kernel_size * kernel_size)
    return F.conv2d(x, kernel, padding=padding, groups=x.size(1))


def _random_cutout(x, probability=0.5, max_ratio=0.25):
    if probability <= 0 or max_ratio <= 0:
        return x
    out = x.clone()
    batch_size, _, height, width = x.shape
    fill = x.mean(dim=(2, 3), keepdim=True)
    for batch_idx in range(batch_size):
        if torch.rand(1, device=x.device).item() >= probability:
            continue
        cut_h = max(
            1,
            int(
                height
                * torch.empty(1, device=x.device).uniform_(0.05, max_ratio).item()
            ),
        )
        cut_w = max(
            1,
            int(
                width * torch.empty(1, device=x.device).uniform_(0.05, max_ratio).item()
            ),
        )
        top = torch.randint(0, max(height - cut_h + 1, 1), (1,), device=x.device).item()
        left = torch.randint(0, max(width - cut_w + 1, 1), (1,), device=x.device).item()
        out[batch_idx, :, top : top + cut_h, left : left + cut_w] = fill[batch_idx]
    return out


def strong_view(images):
    """Keep spatial alignment with the weak teacher view."""
    batch = images.size(0)
    brightness = _rand_uniform(batch, 0.8, 1.2, images.device, images.dtype)
    contrast = _rand_uniform(batch, 0.8, 1.2, images.device, images.dtype)
    out = images * brightness
    mean = out.mean(dim=(2, 3), keepdim=True)
    out = (out - mean) * contrast + mean
    out = _apply_batch_mask(out, out + torch.randn_like(out) * 0.05, 0.5)
    gray = 0.299 * out[:, 0:1] + 0.587 * out[:, 1:2] + 0.114 * out[:, 2:3]
    out = _apply_batch_mask(out, gray, 0.2)
    out = _apply_batch_mask(out, _box_blur(out), 0.3)
    return _random_cutout(out).clamp(0, 1)
