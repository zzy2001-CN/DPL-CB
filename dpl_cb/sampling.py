import torch

from .probability import _resize_nearest, _resize_prob, probability_entropy


def sample_pixels(flat_feature, indices, sample_count):
    if indices.numel() == 0:
        return flat_feature.new_zeros((0, flat_feature.shape[-1]))
    if indices.numel() > sample_count:
        indices = indices[
            torch.randperm(indices.numel(), device=indices.device)[:sample_count]
        ]
    return flat_feature[indices]


def sample_subclasses(
    feature,
    prob,
    labels,
    num_subclasses=4,
    sample_count=256,
    valid_mask=None,
    num_classes=2,
):
    """Sample feature sets per class and entropy level.

    Level 0 is the lowest-entropy/highest-confidence bin in the current batch.
    """
    _, channels, height, width = feature.shape
    prob = _resize_prob(prob, (height, width))
    labels = _resize_nearest(labels, (height, width)).long().squeeze(1)
    entropy = probability_entropy(prob, normalize=True)
    if valid_mask is None:
        valid = torch.ones_like(labels, dtype=torch.bool)
    else:
        valid = _resize_nearest(valid_mask, (height, width)).bool().squeeze(1)

    entropy_flat = entropy.squeeze(1)
    if valid.any():
        entropy_min = entropy_flat[valid].min()
        entropy_max = entropy_flat[valid].max()
    else:
        entropy_min = entropy_flat.min()
        entropy_max = entropy_flat.max()
    interval = (entropy_max - entropy_min).clamp_min(1e-6) / max(int(num_subclasses), 1)

    flat_feature = feature.permute(0, 2, 3, 1).reshape(-1, channels)
    flat_labels = labels.reshape(-1)
    flat_entropy = entropy_flat.reshape(-1)
    flat_valid = valid.reshape(-1)

    samples = []
    mean_entropy = feature.new_zeros((num_classes, num_subclasses))
    counts = torch.zeros(
        (num_classes, num_subclasses), device=feature.device, dtype=torch.long
    )

    for cls_id in range(num_classes):
        class_samples = []
        for level in range(num_subclasses):
            low = entropy_min + level * interval
            high = entropy_min + (level + 1) * interval
            if level == num_subclasses - 1:
                level_mask = (flat_entropy >= low) & (flat_entropy <= entropy_max)
            else:
                level_mask = (flat_entropy >= low) & (flat_entropy < high)
            mask = (flat_labels == cls_id) & flat_valid & level_mask
            idx = mask.nonzero(as_tuple=False).flatten()
            counts[cls_id, level] = idx.numel()
            if idx.numel() == 0:
                class_samples.append(flat_feature.new_zeros((0, channels)))
                continue
            mean_entropy[cls_id, level] = flat_entropy[idx].mean()
            class_samples.append(sample_pixels(flat_feature, idx, sample_count))
        samples.append(class_samples)

    return {
        "samples": samples,
        "mean_entropy": mean_entropy,
        "counts": counts,
        "entropy": entropy,
    }
