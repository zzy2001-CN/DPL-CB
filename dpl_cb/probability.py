import math

import torch
import torch.nn.functional as F


def _as_channel_mask(mask):
    if mask.dim() == 3:
        mask = mask.unsqueeze(1)
    return mask


def _resize_nearest(mask, size):
    mask = _as_channel_mask(mask)
    if mask.shape[-2:] != size:
        mask = F.interpolate(mask.float(), size=size, mode="nearest")
    return mask


def _resize_prob(prob, size):
    if prob.shape[-2:] != size:
        prob = F.interpolate(prob, size=size, mode="bilinear", align_corners=True)
    return prob


def class_probabilities(logits):
    foreground = logits.sigmoid().clamp(1e-6, 1 - 1e-6)
    return torch.cat((1 - foreground, foreground), dim=1)


def probability_entropy(prob, normalize=True, eps=1e-10):
    """Return per-pixel entropy with shape [B, 1, H, W]."""
    prob = prob.clamp(eps, 1.0)
    entropy = -(prob * torch.log(prob)).sum(dim=1, keepdim=True)
    if normalize:
        entropy = entropy / math.log(prob.shape[1])
    return entropy
