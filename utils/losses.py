from __future__ import annotations

from typing import Optional

import torch
import torch.nn.functional as F


class WeightedHuberLoss(torch.nn.Module):
    def __init__(
        self,
        delta: float = 1.0,
        alpha: float = 2.0,
        beta: float = 1.5,
        clamp_max: float = 6.0,
    ) -> None:
        super().__init__()
        self.delta = float(delta)
        self.alpha = float(alpha)
        self.beta = float(beta)
        self.clamp_max = float(clamp_max)

    def compute_weight(self, intensity_abs: torch.Tensor) -> torch.Tensor:
        scaled = torch.clamp(intensity_abs / 70.0, min=0.0, max=1.5)
        weight = 1.0 + self.alpha * torch.pow(scaled, self.beta)
        return torch.clamp(weight, 1.0, self.clamp_max)

    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        intensity_abs: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        loss = F.huber_loss(pred, target, reduction="none", delta=self.delta)
        if intensity_abs is not None:
            weight = self.compute_weight(intensity_abs).to(loss.dtype)
            while weight.ndim < loss.ndim:
                weight = weight.unsqueeze(-1)
            loss = loss * weight
        return loss.mean()


def pooled_csi(pred: torch.Tensor, target: torch.Tensor, threshold: float, pool: int = 1, eps: float = 1e-6) -> torch.Tensor:
    """pred/target: (B,T,H,W) in physical Z_H units."""
    if pool > 1:
        b, t, h, w = pred.shape
        pred = F.max_pool2d(pred.reshape(b * t, 1, h, w), kernel_size=pool).reshape(b, t, pred.shape[-2] // pool, pred.shape[-1] // pool)
        target = F.max_pool2d(target.reshape(b * t, 1, h, w), kernel_size=pool).reshape(b, t, target.shape[-2] // pool, target.shape[-1] // pool)
    obs = target >= threshold
    sim = pred >= threshold
    tp = (obs & sim).float().sum()
    fn = (obs & (~sim)).float().sum()
    fp = ((~obs) & sim).float().sum()
    return tp / (tp + fn + fp + eps)
