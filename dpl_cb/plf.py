"""Reliable pseudo-label filtering (Sec. III-E)."""

import math

import torch
import torch.nn.functional as F

from .probability import probability_entropy


@torch.no_grad()
def filter_pseudo_labels(teacher_prob, tau_c, tau_h):
    confidence, labels = teacher_prob.max(dim=1, keepdim=True)
    entropy = probability_entropy(teacher_prob).clamp(0, 1)
    reliable = (confidence >= tau_c) & (entropy <= tau_h)
    return labels, confidence * (1 - entropy), reliable


def _binary_weighted_dice_loss(logits, target, reliability, reliable_mask):
    prob = torch.sigmoid(logits)
    weight = reliability.float() * reliable_mask.float()
    intersection = (prob * target * weight).sum(dim=(2, 3))
    denominator = ((prob + target) * weight).sum(dim=(2, 3))
    dice = (2.0 * intersection + 1.0) / (denominator + 1.0)
    return 1.0 - dice.mean()


def pseudo_label_loss(logits, labels, reliability, reliable, min_pixels=10):
    count = reliable.sum()
    if count < min_pixels:
        return logits.sum() * 0
    target = labels.float()
    bce = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
    dice = _binary_weighted_dice_loss(logits, target, reliability, reliable)
    return (bce * reliability * reliable).sum() / count + dice


def confidence_threshold(step, args):
    phase = max(0, 1 - step / args.threshold_steps) if args.threshold_steps > 0 else 0
    return args.initial_confidence + (args.tau_c - args.initial_confidence) * math.exp(
        -5 * phase**2
    )


def interior_mask(labels, radius):
    if radius <= 0:
        return torch.ones_like(labels, dtype=torch.bool)
    labels = labels.float()
    size = 2 * radius + 1
    dilated = F.max_pool2d(labels, size, 1, radius)
    eroded = 1 - F.max_pool2d(1 - labels, size, 1, radius)
    return dilated == eroded
