from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F


def soft_dice_score(logits: torch.Tensor, targets: torch.Tensor, smooth: float = 1.0) -> torch.Tensor:
    # Use continuous probabilities to keep Dice differentiable
    # during training instead of applying a binary threshold.
    probabilities = torch.sigmoid(logits)
    probabilities = probabilities.flatten(1)
    targets = targets.float().flatten(1)
    intersection = (probabilities * targets).sum(dim=1)
    denominator = probabilities.sum(dim=1) + targets.sum(dim=1)
    return ((2.0 * intersection + smooth) / (denominator + smooth)).mean()


class BCEDiceLoss(nn.Module):
    def __init__(self, bce_weight: float = 0.5, dice_weight: float = 0.5, smooth: float = 1.0):
        super().__init__()
        self.bce_weight = bce_weight
        self.dice_weight = dice_weight
        self.smooth = smooth

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        # BCE measures pixel-level classification error, while Dice
        # encourages overlap with small ground-truth defect regions.
        bce = F.binary_cross_entropy_with_logits(logits, targets.float())
        dice_loss = 1.0 - soft_dice_score(logits, targets, self.smooth)
        return self.bce_weight * bce + self.dice_weight * dice_loss


def build_loss(config: dict) -> nn.Module:
    name = config["name"].lower()
    if name == "bce":
        return nn.BCEWithLogitsLoss()
    if name == "bce_dice":
        return BCEDiceLoss(
            bce_weight=float(config.get("bce_weight", 0.5)),
            dice_weight=float(config.get("dice_weight", 0.5)),
            smooth=float(config.get("smooth", 1.0)),
        )
    raise ValueError(f"Unsupported loss: {name}")

