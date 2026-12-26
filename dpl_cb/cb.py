"""Entropy-guided cross-branch consistency (Sec. III-D)."""

import torch

from .probability import (
    _resize_nearest,
    _resize_prob,
    probability_entropy,
)


def entropy_mask(prob, threshold):
    return probability_entropy(prob, normalize=True) < float(threshold)


def masked_probability_ce(prob, target, mask, min_pixels=1):
    target = _resize_nearest(target, prob.shape[-2:]).long()
    mask = _resize_nearest(mask, prob.shape[-2:]).float()
    selected = mask.sum()
    if selected.item() < min_pixels:
        return prob.sum() * 0.0
    nll = -torch.log(prob.clamp_min(1e-6).gather(1, target).clamp_min(1e-6))
    return (nll * mask).sum() / selected.clamp_min(1.0)


def cross_guidance_loss(
    classifier_prob, prototype_prob, pseudo_label, threshold, min_pixels=1
):
    """CG loss with exchanged entropy masks between classifier and projector branches."""
    classifier_prob = _resize_prob(classifier_prob, prototype_prob.shape[-2:])
    mask_classifier = entropy_mask(classifier_prob, threshold)
    mask_projector = entropy_mask(prototype_prob, threshold)
    loss_classifier = masked_probability_ce(
        classifier_prob, pseudo_label, mask_projector, min_pixels=min_pixels
    )
    loss_projector = masked_probability_ce(
        prototype_prob, pseudo_label, mask_classifier, min_pixels=min_pixels
    )
    return loss_classifier + loss_projector


def symmetric_kl_loss(prob_a, prob_b, mask=None, min_pixels=1):
    prob_b = _resize_prob(prob_b, prob_a.shape[-2:])
    prob_a = prob_a.clamp_min(1e-6)
    prob_b = prob_b.clamp_min(1e-6)
    kl_ab = (prob_a * (torch.log(prob_a) - torch.log(prob_b))).sum(dim=1, keepdim=True)
    kl_ba = (prob_b * (torch.log(prob_b) - torch.log(prob_a))).sum(dim=1, keepdim=True)
    loss_map = 0.5 * (kl_ab + kl_ba)
    if mask is None:
        return loss_map.mean()
    mask = _resize_nearest(mask, prob_a.shape[-2:]).float()
    selected = mask.sum()
    if selected.item() < min_pixels:
        return prob_a.sum() * 0.0
    return (loss_map * mask).sum() / selected.clamp_min(1.0)
