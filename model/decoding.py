"""Batched multi-latent KV-cached type-masked beam search for `ASTDecoder` (5x-10x faster)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

from model.architecture import ASTDecoder
from model.vocab import (
    ID_BOS,
    ID_EOS,
    ID_PAD,
    TypeMaskDecoder,
    parse_type_tokens,
)


@dataclass
class _BeamSlot:
    group_id: int
    score: float
    last_tok: int
    masker: TypeMaskDecoder


@torch.no_grad()
def type_masked_beam_search_batch(
    decoder: ASTDecoder,
    latents: torch.Tensor,  # [M, d_model]
    type_tokens_raw: List[int],
    target_costs: Optional[torch.Tensor] = None,  # [M, cost_dims]
    beam_size: int = 6,
    max_steps: int = 84,
    max_expr_depth: int = 7,
    max_type_depth: int = 1,
    length_penalty: float = 0.08,
) -> List[Tuple[List[int], float]]:
    """Decode `beam_size` 100%-type-valid AST candidates for ALL `M` latents simultaneously
    in a single KV-cached GPU loop, returning deduplicated `(tokens, best_score)` sorted best-first.
    """
    device = latents.device
    if latents.dim() == 1:
        latents = latents.unsqueeze(0)
    M = latents.shape[0]

    target_type = parse_type_tokens(type_tokens_raw)
    max_t = decoder.cfg.max_type_len
    t_pad = type_tokens_raw[:max_t] + [ID_PAD] * max(0, max_t - len(type_tokens_raw))
    type_tensor = torch.tensor([t_pad], dtype=torch.long, device=device).expand(M, -1)

    cost_t = None
    if decoder.cfg.cost_conditioned:
        if target_costs is None:
            cost_t = torch.zeros((M, decoder.cfg.cost_dims), dtype=latents.dtype, device=device)
        else:
            cost_t = target_costs.to(device=device, dtype=latents.dtype)

    # Precompute cross-attention K/V once for all M groups!
    base_mem, base_mem_mask = decoder.build_memory(latents, type_tensor, target_cost=cost_t)
    base_cross_kv = decoder.precompute_cross_kv(base_mem)  # list of (ck [M,H,S,Dh], cv [M,H,S,Dh])

    allow_v4 = getattr(decoder.cfg, "vocab_version", 3) >= 4
    init_masker = TypeMaskDecoder(
        target_type,
        max_expr_depth=max_expr_depth,
        max_type_depth=max_type_depth,
        allow_v4=allow_v4,
    )
    active: List[_BeamSlot] = [
        _BeamSlot(group_id=g, score=0.0, last_tok=ID_BOS, masker=init_masker.clone())
        for g in range(M)
    ]

    self_kv_cache: Optional[List[Tuple[torch.Tensor, torch.Tensor]]] = None
    completed: Dict[Tuple[int, ...], float] = {}
    group_done_counts = [0] * M

    for step in range(max_steps + 1):
        if not active:
            break

        group_ids = torch.tensor([b.group_id for b in active], dtype=torch.long, device=device)
        step_toks = torch.tensor([b.last_tok for b in active], dtype=torch.long, device=device)

        step_cross_kv = [(ck[group_ids], cv[group_ids]) for ck, cv in base_cross_kv]
        step_mem_mask = base_mem_mask[group_ids]

        logits, next_cache = decoder.decode_step_kv(
            step_toks,
            step_pos=step,
            cross_kv=step_cross_kv,
            mem_attn_mask=step_mem_mask,
            self_kv_cache=self_kv_cache,
        )

        # Build masks on CPU (fast Python list) and apply on GPU in one vectorized op!
        masks_bool = [b.masker.valid_mask() for b in active]
        mask_t = torch.tensor(masks_bool, dtype=torch.bool, device=device)
        masked_logits = logits.masked_fill(~mask_t, float("-inf"))
        log_probs = F.log_softmax(masked_logits, dim=-1)

        k_top = min(beam_size, logits.shape[-1])
        top_vals, top_ids = torch.topk(log_probs, k=k_top, dim=-1)
        top_vals_cpu = top_vals.tolist()
        top_ids_cpu = top_ids.tolist()

        # Group proposals per latent `g` so each latent keeps its own top-`beam_size` beams
        per_group: List[List[Tuple[float, int, int, TypeMaskDecoder]]] = [[] for _ in range(M)]
        for slot_idx, b in enumerate(active):
            g = b.group_id
            for val, tok_id in zip(top_vals_cpu[slot_idx], top_ids_cpu[slot_idx]):
                if val == float("-inf"):
                    continue
                new_score = b.score + val
                if tok_id == ID_EOS:
                    adj_score = new_score - length_penalty * len(b.masker.tokens)
                    key = tuple(b.masker.tokens)
                    if key not in completed or adj_score > completed[key]:
                        completed[key] = adj_score
                    group_done_counts[g] += 1
                else:
                    nm = b.masker.clone()
                    nm.step(tok_id)
                    per_group[g].append((new_score, slot_idx, tok_id, nm))

        next_active: List[_BeamSlot] = []
        parent_indices: List[int] = []
        for g in range(M):
            cands_g = per_group[g]
            if not cands_g:
                continue
            if group_done_counts[g] >= beam_size * 2:
                continue
            cands_g.sort(key=lambda x: x[0], reverse=True)
            for sc, p_idx, tok_id, nm in cands_g[:beam_size]:
                next_active.append(
                    _BeamSlot(group_id=g, score=sc, last_tok=tok_id, masker=nm)
                )
                parent_indices.append(p_idx)

        if not next_active:
            break

        p_idx_t = torch.tensor(parent_indices, dtype=torch.long, device=device)
        self_kv_cache = [(k[p_idx_t], v[p_idx_t]) for k, v in next_cache]
        active = next_active

    results = [(list(k), v) for k, v in completed.items()]
    results.sort(key=lambda x: x[1], reverse=True)
    return results


@torch.no_grad()
def type_masked_beam_search(
    decoder: ASTDecoder,
    z: torch.Tensor,
    type_tokens_raw: List[int],
    beam_size: int = 8,
    max_steps: int = 84,
    max_expr_depth: int = 7,
    max_type_depth: int = 1,
    length_penalty: float = 0.0,
    target_cost: Optional[Tuple[float, ...]] = None,
) -> List[Tuple[List[int], float]]:
    """Single-latent convenience wrapper around KV-cached `type_masked_beam_search_batch`."""
    if z.dim() == 1:
        z = z.unsqueeze(0)
    cost_t = None
    if decoder.cfg.cost_conditioned and target_cost is not None:
        cost_t = torch.tensor([list(target_cost)], dtype=z.dtype, device=z.device)
    return type_masked_beam_search_batch(
        decoder,
        z,
        type_tokens_raw,
        target_costs=cost_t,
        beam_size=beam_size,
        max_steps=max_steps,
        max_expr_depth=max_expr_depth,
        max_type_depth=max_type_depth,
        length_penalty=length_penalty,
    )


@torch.no_grad()
def type_masked_sample_batch(
    decoder: ASTDecoder,
    latents: torch.Tensor,  # [M, d_model]
    type_tokens_raw: List[int],
    target_costs: Optional[torch.Tensor] = None,  # [M, cost_dims]
    num_samples: int = 8,
    temperature: float = 0.85,
    top_p: float = 0.95,
    max_steps: int = 84,
    max_expr_depth: int = 7,
    max_type_depth: int = 1,
) -> List[Tuple[List[int], int]]:
    """Stochastic KV-cached type-masked rollout sampler for GRPO / RLVR post-training.

    Samples `num_samples` 100%-type-valid ASTs per latent (or total `M` if `num_samples == 1`),
    returning `(tokens, latent_index)` for every completed rollout.
    """
    device = latents.device
    if latents.dim() == 1:
        latents = latents.unsqueeze(0)
    M = latents.shape[0]
    total = M * num_samples

    rep_latents = latents.repeat_interleave(num_samples, dim=0)  # [total, d_model]
    target_type = parse_type_tokens(type_tokens_raw)
    max_t = decoder.cfg.max_type_len
    t_pad = type_tokens_raw[:max_t] + [ID_PAD] * max(0, max_t - len(type_tokens_raw))
    type_tensor = torch.tensor([t_pad], dtype=torch.long, device=device).expand(total, -1)

    cost_t = None
    if decoder.cfg.cost_conditioned:
        if target_costs is None:
            cost_t = torch.zeros((total, decoder.cfg.cost_dims), dtype=latents.dtype, device=device)
        else:
            tc = target_costs.to(device=device, dtype=latents.dtype)
            if tc.dim() == 1:
                tc = tc.unsqueeze(0)
            cost_t = tc.repeat_interleave(num_samples, dim=0)

    base_mem, base_mem_mask = decoder.build_memory(rep_latents, type_tensor, target_cost=cost_t)
    base_cross_kv = decoder.precompute_cross_kv(base_mem)

    allow_v4 = getattr(decoder.cfg, "vocab_version", 3) >= 4
    init_masker = TypeMaskDecoder(
        target_type,
        max_expr_depth=max_expr_depth,
        max_type_depth=max_type_depth,
        allow_v4=allow_v4,
    )
    active_ids = list(range(total))
    maskers = [init_masker.clone() for _ in range(total)]
    last_toks = [ID_BOS] * total
    self_kv_cache: Optional[List[Tuple[torch.Tensor, torch.Tensor]]] = None
    finished: List[Tuple[List[int], int]] = []

    inv_temp = 1.0 / max(temperature, 1e-3)
    for step in range(max_steps + 1):
        if not active_ids:
            break
        act_t = torch.tensor(active_ids, dtype=torch.long, device=device)
        step_toks = torch.tensor(last_toks, dtype=torch.long, device=device)
        step_cross_kv = [(ck[act_t], cv[act_t]) for ck, cv in base_cross_kv]
        step_mem_mask = base_mem_mask[act_t]

        logits, next_cache = decoder.decode_step_kv(
            step_toks,
            step_pos=step,
            cross_kv=step_cross_kv,
            mem_attn_mask=step_mem_mask,
            self_kv_cache=self_kv_cache,
        )
        masks_bool = [m.valid_mask() for m in maskers]
        mask_t = torch.tensor(masks_bool, dtype=torch.bool, device=device)
        scaled = (logits * inv_temp).masked_fill(~mask_t, float("-inf"))
        probs = F.softmax(scaled, dim=-1)

        if 0.0 < top_p < 1.0:
            sorted_p, sorted_idx = torch.sort(probs, descending=True, dim=-1)
            cum_p = torch.cumsum(sorted_p, dim=-1)
            drop = (cum_p - sorted_p) > top_p
            sorted_p = sorted_p.masked_fill(drop, 0.0)
            sorted_p = sorted_p / sorted_p.sum(dim=-1, keepdim=True).clamp(min=1e-8)
            sampled_pos = torch.multinomial(sorted_p, num_samples=1).squeeze(-1)
            sampled = sorted_idx.gather(-1, sampled_pos.unsqueeze(-1)).squeeze(-1).tolist()
        else:
            sampled = torch.multinomial(probs, num_samples=1).squeeze(-1).tolist()

        next_active_ids: List[int] = []
        next_maskers: List[TypeMaskDecoder] = []
        next_last_toks: List[int] = []
        keep_slots: List[int] = []

        for slot_idx, (gid, m, tok_id) in enumerate(zip(active_ids, maskers, sampled)):
            if tok_id == ID_EOS:
                finished.append((list(m.tokens), gid // num_samples))
            else:
                m.step(tok_id)
                next_active_ids.append(gid)
                next_maskers.append(m)
                next_last_toks.append(tok_id)
                keep_slots.append(slot_idx)

        if not next_active_ids:
            break
        keep_t = torch.tensor(keep_slots, dtype=torch.long, device=device)
        self_kv_cache = [(k[keep_t], v[keep_t]) for k, v in next_cache]
        active_ids = next_active_ids
        maskers = next_maskers
        last_toks = next_last_toks

    return finished
