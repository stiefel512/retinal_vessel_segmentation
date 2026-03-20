import torch
import torch.nn.functional as F
from torch import nn
from typing import Optional


class WeightedBCELoss(nn.Module):
    def __init__(self, pos_weight: float):
        super().__init__()
        self.pos_weight = pos_weight

    def forward(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        weight = torch.tensor([self.pos_weight], device=logits.device, dtype=logits.dtype)
        loss = F.binary_cross_entropy_with_logits(logits, targets, pos_weight=weight, reduction="none")
        if mask is not None:
            loss = loss[mask]
        return loss.mean()


class DiceLoss(nn.Module):
    def __init__(self, smooth: float = 1.0):
        super().__init__()
        self.smooth = smooth

    def forward(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        probs = torch.sigmoid(logits)
        if mask is not None:
            probs = probs[mask]
            targets = targets[mask]
            intersection = (probs * targets).sum()
            union = probs.sum() + targets.sum()
        else:
            intersection = (probs * targets).sum(dim=(-2, -1))
            union = probs.sum(dim=(-2, -1)) + targets.sum(dim=(-2, -1))
        dice = (2.0 * intersection + self.smooth) / (union + self.smooth)
        return 1.0 - dice.mean()


class ComboLoss(nn.Module):
    def __init__(self, pos_weight: float, smooth: float = 1.0, bce_weight: float = 0.5):
        super().__init__()
        self.bce = WeightedBCELoss(pos_weight)
        self.dice = DiceLoss(smooth)
        self.bce_weight = bce_weight

    def forward(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        return (
            self.bce_weight * self.bce(logits, targets, mask)
            + (1 - self.bce_weight) * self.dice(logits, targets, mask)
        )


class FocalLoss(nn.Module):
    def __init__(self, alpha: float = 0.25, gamma: float = 2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        probs = torch.sigmoid(logits)
        p_t = probs * targets + (1 - probs) * (1 - targets)
        alpha_t = self.alpha * targets + (1 - self.alpha) * (1 - targets)
        focal = alpha_t * (1 - p_t) ** self.gamma * bce
        if mask is not None:
            focal = focal[mask]
        return focal.mean()
