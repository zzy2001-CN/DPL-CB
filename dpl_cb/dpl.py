"""Short-term contrastive learning and long-term prototype memory (Sec. III-C)."""

import torch
import torch.nn.functional as F

from .probability import _resize_nearest


def confidence_rank_scores(mean_entropy, counts):
    valid = counts > 0
    inv_entropy = torch.where(
        valid, 1.0 / mean_entropy.clamp_min(1e-6), torch.zeros_like(mean_entropy)
    )
    denom = inv_entropy.sum(dim=1, keepdim=True).clamp_min(1e-6)
    return inv_entropy / denom


def short_term_contrastive_loss(subclasses, temperature=0.5):
    samples = subclasses["samples"]
    mean_entropy = subclasses["mean_entropy"]
    counts = subclasses["counts"]
    rank_scores = confidence_rank_scores(mean_entropy, counts)
    reference = subclasses["entropy"]
    losses = []
    weights = []

    prototypes = []
    for class_samples in samples:
        class_prototypes = []
        for feats in class_samples:
            if feats.numel() == 0:
                class_prototypes.append(None)
            else:
                class_prototypes.append(
                    F.normalize(feats.mean(dim=0), p=2, dim=0, eps=1e-6)
                )
        prototypes.append(class_prototypes)

    all_proto_entries = []
    for cls_id, class_prototypes in enumerate(prototypes):
        for level, proto in enumerate(class_prototypes):
            if proto is not None:
                all_proto_entries.append((cls_id, level, proto))

    for cls_id, class_samples in enumerate(samples):
        for level, anchors in enumerate(class_samples):
            if anchors.numel() == 0:
                continue
            pos_level = level if level == 0 else level - 1
            pos_proto = prototypes[cls_id][pos_level]
            if pos_proto is None:
                pos_proto = prototypes[cls_id][level]
            if pos_proto is None:
                continue

            negative_protos = [
                proto
                for neg_cls, neg_level, proto in all_proto_entries
                if not (neg_cls == cls_id and neg_level == pos_level)
            ]
            if not negative_protos:
                continue

            anchor = F.normalize(anchors, p=2, dim=1, eps=1e-6)
            proto_bank = torch.stack([pos_proto] + negative_protos, dim=0)
            logits = (anchor @ proto_bank.t()) / max(float(temperature), 1e-6)
            target = torch.zeros(
                anchor.shape[0], device=anchor.device, dtype=torch.long
            )
            losses.append(F.cross_entropy(logits, target))
            weights.append(rank_scores[cls_id, level])

    if not losses:
        zero = reference.sum() * 0.0
        return zero

    weight_tensor = torch.stack(weights).detach()
    loss_tensor = torch.stack(losses)
    loss = (loss_tensor * weight_tensor).sum() / weight_tensor.sum().clamp_min(1e-6)
    return loss


class LongTermPrototypeMemory:
    """EMA memory for binary background/foreground subprototypes.

    Class order is [background, foreground].
    """

    def __init__(
        self, num_classes=2, num_prototypes=4, dim=256, momentum=0.99, device=None
    ):
        self.num_classes = int(num_classes)
        self.num_prototypes = int(num_prototypes)
        self.dim = int(dim)
        self.momentum = float(momentum)
        self.prototypes = torch.randn(
            self.num_classes, self.num_prototypes, self.dim, device=device
        )
        self.prototypes = F.normalize(self.prototypes, p=2, dim=2, eps=1e-6)
        self.initialized = torch.zeros(
            self.num_classes, self.num_prototypes, device=device, dtype=torch.bool
        )

    def ready(self, min_initialized_per_class=1):
        per_class = self.initialized.sum(dim=1)
        return bool((per_class >= int(min_initialized_per_class)).all().item())

    def prototypes_for_logits(self, min_initialized_per_class=1):
        if not self.ready(min_initialized_per_class=min_initialized_per_class):
            return None
        return self.prototypes

    @torch.no_grad()
    def update(self, feature, labels, valid_mask=None, min_pixels=1):
        _, channels, height, width = feature.shape
        if channels != self.dim:
            raise ValueError(
                f"feature channels ({channels}) must match memory dim ({self.dim})."
            )

        labels = _resize_nearest(labels, (height, width)).long().squeeze(1)
        if valid_mask is None:
            valid = torch.ones_like(labels, dtype=torch.bool)
        else:
            valid = _resize_nearest(valid_mask, (height, width)).bool().squeeze(1)

        flat_feature = (
            F.normalize(feature.detach(), p=2, dim=1, eps=1e-6)
            .permute(0, 2, 3, 1)
            .reshape(-1, channels)
        )
        flat_labels = labels.reshape(-1)
        flat_valid = valid.reshape(-1)

        for cls_id in range(self.num_classes):
            cls_mask = (flat_labels == cls_id) & flat_valid
            cls_feature = flat_feature[cls_mask]
            if cls_feature.shape[0] < int(min_pixels):
                continue

            cls_proto = F.normalize(self.prototypes[cls_id], p=2, dim=1, eps=1e-6)
            assign = (cls_feature @ cls_proto.t()).argmax(dim=1)
            for proto_id in range(self.num_prototypes):
                proto_feature = cls_feature[assign == proto_id]
                if proto_feature.numel() == 0:
                    continue
                mean_feature = F.normalize(
                    proto_feature.mean(dim=0), p=2, dim=0, eps=1e-6
                )
                if not self.initialized[cls_id, proto_id]:
                    self.prototypes[cls_id, proto_id] = mean_feature
                    self.initialized[cls_id, proto_id] = True
                else:
                    updated = (
                        self.momentum * self.prototypes[cls_id, proto_id]
                        + (1.0 - self.momentum) * mean_feature
                    )
                    self.prototypes[cls_id, proto_id] = F.normalize(
                        updated, p=2, dim=0, eps=1e-6
                    )
