"""ML-Guided Equality Saturation Bridge (`Omelette` / `EqiForge`, 2025-2026).

Couples `egg` e-graphs tightly with our frozen JEPA `ASTEncoder`, `CostHead`,
`EquivEnergyHead`, `LatentFlowHead`, and `DiscreteASTFlow`:
  1. Extracts `K` diverse e-graph candidates in `< 1 ms` via `verifier.egg_candidates`.
  2. Batch-encodes all `K` candidates in ONE GPU pass and ranks them by learned
     3-axis Cranelift cost + semantic-basin diversity (farthest-point selection).
  3. Returns the top neural-ranked e-graph seed latents & ASTs to launch multi-basin
     neural jumps (`LatentFlowHead` + `DiscreteASTFlow`), whose Z3-proven discoveries
     can then be fed back into `egg` to unlock cascading rewrites.
"""

from __future__ import annotations

from typing import List, Optional, Tuple

import torch

from model.architecture import ASTJepaBackbone, CostHead, EquivEnergyHead
from model.verifier_client import VerifierClient
from model.vocab import ID_BOS, ID_EOS, ID_PAD


def _pad_batch(
    seqs: List[List[int]], max_len: int, device: torch.device
) -> torch.Tensor:
    rows = []
    for s in seqs:
        n = min(len(s), max_len - 2)
        arr = [ID_BOS] + s[:n] + [ID_EOS] + [ID_PAD] * (max_len - n - 2)
        rows.append(arr)
    return torch.tensor(rows, dtype=torch.long, device=device)


@torch.no_grad()
def select_neural_egraph_seeds(
    backbone: ASTJepaBackbone,
    cost_head: CostHead,
    verifier: VerifierClient,
    orig_tokens: List[int],
    device: torch.device,
    extended: bool = True,
    k_extract: int = 8,
    top_m: int = 3,
    max_tokens: int = 128,
    space_weight: float = 0.25,
    dup_weight: float = 0.20,
    energy_head: Optional[EquivEnergyHead] = None,
) -> Tuple[List[List[int]], torch.Tensor]:
    """Extract `k_extract` diverse e-graph members and pick the `top_m` best neural seeds.

    Selection balances predicted Cranelift 3-axis cost (lowest predicted cost first)
    with latent-space diversity (avoiding redundant near-duplicate e-graph extractions).
    Returns `(selected_token_lists, selected_latents [<=top_m, d_model])`.
    """
    cands = verifier.egg_candidates(
        orig_tokens, extended=extended, max_tokens=max_tokens, k=k_extract
    )
    if not cands:
        cands = [orig_tokens]

    max_len = min(backbone.cfg.max_seq_len, max(len(c) for c in cands) + 4)
    tok_t = _pad_batch(cands, max_len=max_len, device=device)
    latents = backbone.encode(tok_t, dynamic_halt=True).float()  # [N, D]

    costs = cost_head(latents)
    scalar = costs[:, 0] + space_weight * costs[:, 1] + dup_weight * costs[:, 2]
    if energy_head is not None and latents.shape[0] > 1:
        z0 = latents[0:1].expand_as(latents)
        scalar = scalar + 0.35 * energy_head.barrier(z0, latents)

    # Greedy cost-first + farthest-point diversity selection across the e-graph
    order = torch.argsort(scalar).tolist()
    chosen_idx: List[int] = [order[0]]
    while len(chosen_idx) < min(top_m, len(cands)):
        best_next = None
        best_score = float("inf")
        chosen_z = latents[chosen_idx]  # [C, D]
        for idx in order:
            if idx in chosen_idx:
                continue
            min_dist = ((latents[idx].unsqueeze(0) - chosen_z) ** 2).mean(dim=-1).min().item()
            # Prefer low predicted cost AND distinct structural basin
            combined = float(scalar[idx].item()) - 0.25 * min_dist
            if combined < best_score:
                best_score = combined
                best_next = idx
        if best_next is None:
            break
        chosen_idx.append(best_next)

    return [cands[i] for i in chosen_idx], latents[chosen_idx]
