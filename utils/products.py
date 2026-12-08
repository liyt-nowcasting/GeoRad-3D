from __future__ import annotations

from typing import Literal

import torch

SummaryMethod = Literal["mean", "median", "quantile"]


def deterministic_summary_torch(
    y_pred: torch.Tensor,
    *,
    method: SummaryMethod = "mean",
    quantile: float = 0.9,
) -> torch.Tensor:
    """(B,S,T,C,D,H,W) -> (B,T,C,D,H,W)."""
    if y_pred.ndim != 7:
        raise ValueError(f"y_pred must be (B,S,T,C,D,H,W), got {tuple(y_pred.shape)}")
    if method == "mean":
        return y_pred.mean(dim=1)
    if method == "median":
        return y_pred.median(dim=1).values
    if method == "quantile":
        return torch.quantile(y_pred, q=float(quantile), dim=1)
    raise ValueError(f"Unknown method: {method}")
