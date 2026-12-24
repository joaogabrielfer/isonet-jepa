"""LeJEPA multi-objective loss functions with strong two-sided isotropic anti-collapse."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import torch
import torch.nn.functional as F


@dataclass
class LossWeights:
    lam_equiv: float = 1.0
    lam_exec: float = 1.0
    lam_cliff: float = 2.0
    lam_reg: float = 1.0
    cliff_margin: float = 1.1


def rms_distance(a: torch.Tensor, b: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Dimension-normalized L2 distance `sqrt(mean((a - b)^2))` (scale-invariant in d)."""
    return torch.sqrt(((a - b) ** 2).mean(dim=-1) + eps)


def isotropic_reg_loss(z: torch.Tensor, eps: float = 1e-4) -> torch.Tensor:
    """Strong two-sided isotropic Gaussian regularizer (VICReg / LeJEPA style).

    High variance & covariance weights lock every dimension firmly near mean=0, std=1,
    preventing both collapse (std -> 0) and norm inflation (std -> inf).
    """
    B, D = z.shape
    mean = z.mean(dim=0)
    mean_loss = (mean ** 2).mean()

    zc = z - mean.unsqueeze(0)
    var = (zc ** 2).sum(dim=0) / max(B - 1, 1)
    std = torch.sqrt(var + eps)
    # Tight two-sided pinning to unit std prevents both collapse and v1's std=1.6 drift
    var_loss = (F.relu(1.0 - std) ** 2).mean() + 2.0 * ((std - 1.0) ** 2).mean()

    cov = (zc.T @ zc) / max(B - 1, 1)
    off_diag = cov - torch.diag(torch.diag(cov))
    cov_loss = (off_diag ** 2).sum() / (D * (D - 1))

    return 5.0 * mean_loss + 15.0 * var_loss + 10.0 * cov_loss


def compute_lejepa_loss(
    z_anchor: torch.Tensor,
    z_equiv: torch.Tensor,
    z_best: torch.Tensor,
    z_neg: torch.Tensor,
    pred_a_to_eq: torch.Tensor,
    pred_eq_to_a: torch.Tensor,
    pred_a_to_best: torch.Tensor,
    pred_exec: torch.Tensor,
    z_out: torch.Tensor,
    weights: LossWeights,
    z_equiv2: torch.Tensor | None = None,
) -> tuple[torch.Tensor, Dict[str, float]]:
    # 1. Static equivalence (predictor + multi-positive direct basin attraction)
    l_pred_eq = (
        F.mse_loss(pred_a_to_eq, z_equiv)
        + F.mse_loss(pred_eq_to_a, z_anchor)
        + 0.5 * F.mse_loss(pred_a_to_best, z_best)
    ) / 2.5
    if z_equiv2 is not None:
        l_basin = 0.5 * (
            F.mse_loss(z_anchor, z_equiv)
            + F.mse_loss(z_anchor, z_equiv2)
            + 0.5 * F.mse_loss(z_equiv, z_equiv2)
            + 0.5 * F.mse_loss(z_anchor, z_best)
        ) / 1.5
    else:
        l_basin = 0.5 * (
            F.mse_loss(z_anchor, z_equiv) + 0.5 * F.mse_loss(z_anchor, z_best)
        )
    l_equiv_total = l_pred_eq + l_basin

    # 2. Execution semantics prediction (aligns behaviorally equivalent programs)
    l_exec = F.mse_loss(pred_exec, z_out)

    # 3. Discrete cliff margin (absolute margin + relative triplet separation)
    dist_eq_t = rms_distance(z_anchor, z_equiv)
    dist_neg_t = rms_distance(z_anchor, z_neg)
    l_cliff_abs = (F.relu(weights.cliff_margin - dist_neg_t) ** 2).mean()
    l_cliff_rel = (F.relu(0.45 + dist_eq_t - dist_neg_t) ** 2).mean()
    l_cliff = l_cliff_abs + l_cliff_rel

    # 4. Strong isotropic anti-collapse on program and output latents
    z_all = torch.cat([z_anchor, z_equiv, z_neg], dim=0)
    l_reg = isotropic_reg_loss(z_all) + 0.5 * isotropic_reg_loss(z_out)

    total = (
        weights.lam_equiv * l_equiv_total
        + weights.lam_exec * l_exec
        + weights.lam_cliff * l_cliff
        + weights.lam_reg * l_reg
    )

    with torch.no_grad():
        dist_eq = dist_eq_t.mean().item()
        dist_best = rms_distance(z_anchor, z_best).mean().item()
        dist_neg = dist_neg_t.mean().item()
        cos_eq = F.cosine_similarity(z_anchor, z_equiv, dim=-1).mean().item()
        cos_neg = F.cosine_similarity(z_anchor, z_neg, dim=-1).mean().item()
        z_std = z_anchor.std(dim=0).mean().item()

    metrics = {
        "loss": total.item(),
        "l_equiv": l_equiv_total.item(),
        "l_exec": l_exec.item(),
        "l_cliff": l_cliff.item(),
        "l_reg": l_reg.item(),
        "dist_eq": dist_eq,
        "dist_best": dist_best,
        "dist_neg": dist_neg,
        "cos_eq": cos_eq,
        "cos_neg": cos_neg,
        "z_std": z_std,
    }
    return total, metrics
