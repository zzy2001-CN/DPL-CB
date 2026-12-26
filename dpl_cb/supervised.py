import torch
import torch.nn.functional as F
from torch import nn


class StructureLoss(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, pred, mask):
        if mask.dtype != torch.float32:
            mask = mask.float()

        boundary_weight = 1 + 5 * torch.abs(
            F.avg_pool2d(mask, kernel_size=31, stride=1, padding=15) - mask
        )

        wbce = F.binary_cross_entropy(pred, mask, reduction="none")
        wbce = (boundary_weight * wbce).sum(dim=(2, 3)) / boundary_weight.sum(
            dim=(2, 3)
        )

        inter = ((pred * mask) * boundary_weight).sum(dim=(2, 3))
        union = ((pred + mask) * boundary_weight).sum(dim=(2, 3))
        wiou = 1 - (inter + 1) / (union - inter + 1)

        return (wbce + wiou).mean()
