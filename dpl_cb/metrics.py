"""Image-wise segmentation metrics, expressed as percentages."""

import torch
from torchvision.transforms.functional import to_pil_image


def image_scores(pred, gt):
    """Keep the development metrics and zero-TP convention for checkpoint selection."""
    pred_binary = pred.round().float()
    pred_binary_inverse = (pred_binary == 0).float()

    gt_binary = gt.round().float()
    gt_binary_inverse = (gt_binary == 0).float()
    MAE = torch.mean(torch.abs(pred.float() - gt.float()))

    TP = pred_binary.mul(gt_binary).sum()
    FP = pred_binary.mul(gt_binary_inverse).sum()
    TN = pred_binary_inverse.mul(gt_binary_inverse).sum()
    FN = pred_binary_inverse.mul(gt_binary).sum()

    if TP.item() == 0:
        TP = torch.ones_like(TP)

    # recall
    Recall = TP / (TP + FN)

    # Specificity or true negative rate
    Specificity = TN / (TN + FP)

    # Precision or positive predictive value
    Precision = TP / (TP + FP)

    # F2 score
    F2 = 5 * Precision * Recall / (4 * Precision + Recall)

    # Overall accuracy
    ACC_overall = (TP + TN) / (TP + FP + FN + TN)

    # IoU for poly
    IoU_poly = TP / (TP + FP + FN)

    # IoU for background
    IoU_bg = TN / (TN + FP + FN)

    # mean IoU
    IoU_mean = (IoU_poly + IoU_bg) / 2.0

    size = pred.size(0)
    pred_flat = pred.view(size, -1)
    target_flat = gt.view(size, -1)
    intersection = pred_flat * target_flat
    dice_score = torch.mean(
        (2 * intersection.sum(1) + 1e-8)
        / (pred_flat.sum(1) + target_flat.sum(1) + 1e-8)
    )

    return {
        "recall": Recall,
        "specificity": Specificity,
        "precision": Precision,
        "MAE": MAE,
        "Dice": dice_score,
        "F2": F2,
        "ACC_overall": ACC_overall,
        "IoU_poly": IoU_poly,
        "IoU_bg": IoU_bg,
        "IoU_mean": IoU_mean,
    }


@torch.inference_mode()
def evaluate(model, loader, device, output=None, validation=False):
    model.eval()
    if output:
        output.mkdir(parents=True, exist_ok=True)
    scores = []
    for images, targets, names in loader:
        probability = model(images.to(device)).sigmoid()
        for name, pred, target in zip(names, probability, targets.to(device)):
            scores.append(image_scores(pred.unsqueeze(0), target.unsqueeze(0)))
            if output:
                to_pil_image((pred > 0.5).float()).save(output / f"{name}.png")
    keys = scores[0].keys() if validation else ("Dice", "IoU_poly", "MAE")
    return {
        ("IoU" if k == "IoU_poly" else k): 100
        * torch.stack([item[k] for item in scores]).mean().item()
        for k in keys
    }
