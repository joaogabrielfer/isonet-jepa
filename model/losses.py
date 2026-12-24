"""LeJEPA multi-objective loss functions with two-sided isotropic anti-collapse."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import torch
import torch.nn.functional as F


@dataclass
class LossWeights:
    lam_equiv: float = 1.0
    lam_exec: float = 1.0
    lam_cliff: float = 1.5
    lam_reg: float = 1.0
    cliff_margin: float = 1.2


def rms_distance(a: torch.Tensor, b: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Dimension-normalized L2 distance `sqrt(mean((a - b)^2))` (scale-invariant in d)."""
    return torch.sqrt(((a - b) ** 2).mean(dim=-1) + eps)


def isotropic_reg_loss(z: torch.Tensor, eps: float = 1e-4) -> torch.Tensor:
    """Two-sided isotropic Gaussian regularizer (zero mean, unit variance, zero off-diag cov).

    Two-sided variance pinning prevents the encoder from inflating norms to trivially
    satisfy the discrete-cliff margin loss.
    """
    B, D = z.shape
    mean = z.mean(dim=0)
    mean_loss = (mean ** 2).mean()

    zc = z - mean.unsqueeze(0)
    var = (zc ** 2).sum(dim=0) / max(B - 1, 1)
    std = torch.sqrt(var + eps)
    # Two-sided pinning to unit std (stronger below 1 to guarantee anti-collapse)
    var_loss = (F.relu(1.0 - std) ** 2).mean() + 0.25 * ((std - 1.0) ** 2).mean()

    cov = (zc.T @ zc) / max(B - 1, 1)
    off_diag = cov - torch.diag(torch.diag(cov))
    cov_loss = (off_diag ** 2).sum() / (D * (D - 1))

    return mean_loss + var_loss + cov_loss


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
) -> tuple[torch.Tensor, Dict[str, float]]:
    # 1. Static equivalence (symmetric + optimal basin pull)
    l_equiv = (
        F.mse_loss(pred_a_to_eq, z_equiv)
        + F.mse_loss(pred_eq_to_a, z_anchor)
        + 0.5 * F.mse_loss(pred_a_to_best, z_best)
    ) / 2.5

    # Also add a gentle direct attraction inside the basin so z_anchor and z_equiv
    # live in the same Euclidean neighborhood (needed for Phase 4 basin search ||z - z_0||^2)
    l_basin = 0.25 * (
        F.mse_loss(z_anchor, z_equiv) + 0.5 * F.mse_loss(z_anchor, z_best)
    )
    l_equiv_total = l_equiv + l_basin

    # 2. Execution semantics prediction
    l_exec = F.mse_loss(pred_exec, z_out)

    # 3. Discrete cliff margin on 1-node divergent mutations
    dist_neg = rms_distance(z_anchor, z_neg)
    l_cliff = (F.relu(weights.cliff_margin - dist_neg) ** 2).mean()

    # 4. Isotropic anti-collapse across program embeddings and output embeddings
    z_all = torch.cat([z_anchor, z_equiv, z_neg], dim=0)
    l_reg = isotropic_reg_loss(z_all) + 0.5 * isotropic_reg_loss(z_out)

    total = (
        weights.lam_equiv * l_equiv_total
        + weights.lam_exec * l_exec
        + weights.lam_cliff * l_cliff
        + weights.lam_reg * l_reg
    )

    with torch.no_grad():
        dist_eq = rms_distance(z_anchor, z_equiv).mean().item()
        dist_best = rms_distance(z_anchor, z_best).mean().item()
        dist_neg_mean = dist_neg.mean().item()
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
        "dist_neg": dist_neg_mean,
        "cos_eq": cos_eq,
        "cos_neg": cos_neg,
        "z_std": z_std,
    }
    return total, metrics
