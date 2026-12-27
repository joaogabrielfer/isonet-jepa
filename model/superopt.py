"""Phase 4 (v3): Milo-Core Latent-Space Superoptimizer & 3-Axis + SIMD + Latency Benchmark Harness.

Upgrades over v2:
  - Autonomous Dynamic Looped Transformer (`dynamic_halt=True` or fixed `num_loops` ablation).
  - Batched multi-latent KV-cached type-masked beam search (5x-10x faster latency!).
  - 3-Axis optimization objective: Execution Time (`steps`), Peak Space (`peak_nodes`),
    and Linearity / Manual-Memory Proxy (`dup_count`).
  - Tracks Scalar -> SIMD (`Vec2`) discoveries & supports Milo-exact `trap_overflow` Z3 proofs!
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch

from model.architecture import (
    ASTDecoder,
    ASTJepaBackbone,
    CostHead,
    EquivEnergyHead,
    LatentFlowHead,
    ModelConfig,
)
from model.dataset import ASTJepaDataset
from model.decoding import type_masked_beam_search_batch, type_masked_sample_batch
from model.discrete_flow import DiscreteASTFlow
from model.guided_egraph import select_neural_egraph_seeds
from model.verifier_client import VerifierClient
from model.vocab import (
    ID_ABS,
    ID_BIT_AND,
    ID_BIT_OR,
    ID_BIT_XOR,
    ID_BOS,
    ID_EOS,
    ID_IF,
    ID_MATCH_OPT,
    ID_MAX,
    ID_MIN,
    ID_PAD,
    ID_SHL,
    ID_SHR,
    tokens_use_simd,
)


@dataclass
class SuperoptResult:
    orig_tokens: List[int]
    best_tokens: List[int]
    orig_steps: int
    best_steps: int
    orig_peak_nodes: int
    best_peak_nodes: int
    orig_dup_count: int
    best_dup_count: int
    orig_uses_simd: bool
    best_uses_simd: bool
    improved: bool
    space_improved: bool
    dup_improved: bool
    smt_proven: bool
    loops_run: int
    candidates_checked: int
    elapsed_ms: float
    orig_pretty: str = ""
    best_pretty: str = ""
    proven_candidates: Optional[List[Tuple[List[int], int, int, int]]] = None
    orig_clif_cycles: int = 0
    best_clif_cycles: int = 0
    orig_native_bytes: int = 0
    best_native_bytes: int = 0
    orig_clif_cells: int = 0
    best_clif_cells: int = 0
    orig_clif_branches: int = 0
    best_clif_branches: int = 0
    clif_improved: bool = False
    proven_clif_candidates: Optional[List[Dict]] = None


def clif_cost_key(
    clif: Optional[Dict[str, int]],
    fallback_inet: Tuple[int, int, int] = (10**9, 10**9, 10**9),
    branch_weight: int = 2,
) -> Tuple[int, int, int, int, int]:
    """Rank candidates by real Cranelift 0.139 compiled cost (cycles + branch penalty, cells, bytes)."""
    if not clif:
        return (10**9, 10**9, 10**9, 10**9, fallback_inet[0])
    cyc = int(clif["clif_cycles"])
    br = int(clif["clif_branches"])
    cells = int(clif["clif_cells"])
    nbytes = int(clif["native_bytes"])
    ops = int(clif["clif_ops"])
    return (cyc + branch_weight * br, cells, cyc, nbytes, ops)


def _paradigm_bucket(tokens: List[int]) -> str:
    """Classify an AST into a coarse operator paradigm for Quality-Diversity stepping-stone search."""
    tok_set = set(tokens)
    has_br = (ID_IF in tok_set) or (ID_MATCH_OPT in tok_set)
    has_bit = bool(tok_set & {ID_BIT_AND, ID_BIT_OR, ID_BIT_XOR, ID_SHL, ID_SHR})
    has_sel = bool(tok_set & {ID_MIN, ID_MAX, ID_ABS})
    if not has_br and has_bit:
        return "branchless_bit"
    if not has_br and has_sel:
        return "branchless_sel"
    if not has_br:
        return "branchless_arith"
    return "branched"


@torch.no_grad()
def _compute_trace_latent(
    backbone: ASTJepaBackbone,
    traces: Optional[List[Dict]],
    device: torch.device,
) -> Optional[torch.Tensor]:
    """Step A5: Compute syntax-blind behavioral latent `z_trace` via AC-JEPA `TraceSignatureEncoder`."""
    if backbone.trace_encoder is None or not traces:
        return None
    use_tr = traces[:8]
    in_seqs = []
    lo_list, hi_list, kind_list = [], [], []
    max_l = 2
    for tr in use_tr:
        flat_in: List[int] = []
        for arg_toks in tr.get("input_tokens", []):
            flat_in.extend(int(t) for t in arg_toks)
        flat_in = flat_in[:40]
        in_seqs.append([ID_BOS] + flat_in + [ID_EOS])
        max_l = max(max_l, len(in_seqs[-1]))
        lo_list.append(int(tr.get("out_lo", 0)))
        hi_list.append(int(tr.get("out_hi", 0)))
        kind_list.append(int(tr.get("out_kind", 0)))
    if not in_seqs:
        return None
    K = len(in_seqs)
    in_t = torch.full((K, max_l), ID_PAD, dtype=torch.long, device=device)
    for i, s in enumerate(in_seqs):
        in_t[i, : len(s)] = torch.tensor(s, dtype=torch.long, device=device)
    z_in = backbone.encode(in_t, num_loops=backbone.cfg.enc_min_loops, dynamic_halt=False).float().unsqueeze(0)
    z_out = backbone.out_encoder(
        torch.tensor(lo_list, dtype=torch.long, device=device),
        torch.tensor(hi_list, dtype=torch.long, device=device),
        torch.tensor(kind_list, dtype=torch.long, device=device),
    ).float().unsqueeze(0)
    return backbone.trace_encoder(z_in, z_out)[0]


def _pad_single(
    tokens: List[int], max_len: int = 136, device: torch.device = torch.device("cpu")
) -> torch.Tensor:
    arr = [ID_PAD] * max_len
    n = min(len(tokens), max_len - 2)
    arr[0] = ID_BOS
    arr[1 : 1 + n] = tokens[:n]
    arr[1 + n] = ID_EOS
    return torch.tensor([arr], dtype=torch.long, device=device)


def _scalar_cost(
    cost_head: CostHead,
    z: torch.Tensor,
    space_weight: float = 0.25,
    dup_weight: float = 0.20,
) -> torch.Tensor:
    out = cost_head(z)
    return out[..., 0] + space_weight * out[..., 1] + dup_weight * out[..., 2]


def optimize_latents(
    backbone: ASTJepaBackbone,
    cost_head: CostHead,
    z0: torch.Tensor,
    alphas: Tuple[float, ...] = (0.15, 0.5, 1.5),
    gd_steps: int = 35,
    gd_lr: float = 0.08,
    use_cem: bool = True,
    space_weight: float = 0.25,
    dup_weight: float = 0.20,
    energy_head: Optional[EquivEnergyHead] = None,
    flow_head: Optional[LatentFlowHead] = None,
    energy_weight: float = 0.60,
    extra_seeds: Optional[List[torch.Tensor]] = None,
    max_perf: bool = False,
) -> torch.Tensor:
    """Search the semantic equivalence basin around `z0` for lower 3-axis cost `[M, d_model]`.

    When `energy_head` is supplied, adds the learned curved equivalence-basin barrier
    `energy_weight * softplus(E_equiv(z0, z))` to both GD and CEM.
    When `flow_head` is supplied, also rolls out multi-modal Conditional Flow Matching
    trajectories (`z0 -> z_best`) in Euler ODE steps (< 2 ms) for zero-shot global jumps.
    When `max_perf=True`, uses wider Flow/GD/CEM search budgets for maximum pre-retraining quality.
    """
    device = z0.device
    if max_perf:
        alphas = (0.05, 0.15, 0.45, 1.2)
        gd_steps = max(gd_steps, 48)
    latents: List[torch.Tensor] = [z0.detach().clone()]
    if extra_seeds:
        for zs in extra_seeds:
            latents.append(zs.detach().clone())

    with torch.no_grad():
        zeros = torch.zeros_like(z0).unsqueeze(0)
        z_pred = backbone.predictor(z0.unsqueeze(0), zeros, mode=0)[0]
        latents.append(z_pred.detach().clone())

        # Conditional Flow Matching multi-modal trajectories (deterministic + exploratory modes)
        flow_starts: List[torch.Tensor] = []
        if flow_head is not None:
            c0 = cost_head(z0.unsqueeze(0))[0].clamp(min=0.0)
            c_targets = torch.stack(
                [
                    (c0 - torch.tensor([0.8, 0.5, 0.5], device=device)).clamp(min=0.0),
                    (c0 - torch.tensor([1.4, 0.9, 0.9], device=device)).clamp(min=0.0),
                    (c0 - torch.tensor([0.4, 0.3, 0.8], device=device)).clamp(min=0.0),
                    torch.zeros_like(c0),
                ],
                dim=0,
            )
            ode_steps = 8 if max_perf else 6
            z_flows = flow_head.sample(z0, c_targets, steps=ode_steps, noise_std=0.08)
            for i in range(z_flows.shape[0]):
                latents.append(z_flows[i].detach().clone())
            flow_starts.append(z_flows[0].detach().clone())
            if max_perf:
                # Extra wider-exploration flow batch + flow from deepest loop seed
                z_flows_wide = flow_head.sample(z0, c_targets, steps=ode_steps, noise_std=0.16)
                for i in range(z_flows_wide.shape[0]):
                    latents.append(z_flows_wide[i].detach().clone())
                flow_starts.append(z_flows[1].detach().clone())
                if extra_seeds:
                    z_deep = extra_seeds[-1]
                    z_deep_flow = flow_head.sample(z_deep, c_targets[:2], steps=ode_steps, noise_std=0.06)
                    for i in range(z_deep_flow.shape[0]):
                        latents.append(z_deep_flow[i].detach().clone())

    starts = [z0.detach(), z_pred.detach()] + flow_starts
    if extra_seeds and max_perf:
        starts.append(extra_seeds[-1].detach())
    batch_starts, batch_alphas = [], []
    for st in starts:
        for a in alphas:
            batch_starts.append(st)
            batch_alphas.append(a)

    z_opt = torch.stack(batch_starts, dim=0).clone().detach().requires_grad_(True)
    z_anchor = z0.detach().unsqueeze(0).expand_as(z_opt)
    alpha_t = torch.tensor(batch_alphas, dtype=torch.float32, device=device)

    opt = torch.optim.Adam([z_opt], lr=gd_lr)
    for _ in range(gd_steps):
        opt.zero_grad(set_to_none=True)
        pred_cost = _scalar_cost(cost_head, z_opt, space_weight=space_weight, dup_weight=dup_weight)
        dist_sq = ((z_opt - z_anchor) ** 2).mean(dim=-1)
        barrier = (
            energy_weight * energy_head.barrier(z_anchor, z_opt)
            if energy_head is not None
            else 0.0
        )
        obj = (pred_cost + alpha_t * dist_sq + barrier).sum()
        obj.backward()
        opt.step()

    with torch.no_grad():
        for i in range(z_opt.shape[0]):
            latents.append(z_opt[i].detach().clone())

        if use_cem:
            b0 = (
                energy_weight * energy_head.barrier(z_anchor, z_opt)
                if energy_head is not None
                else 0.0
            )
            scores0 = (
                _scalar_cost(cost_head, z_opt, space_weight=space_weight, dup_weight=dup_weight)
                + 0.5 * ((z_opt - z_anchor) ** 2).mean(dim=-1)
                + b0
            )
            best_idx = int(scores0.argmin().item())
            mu = z_opt[best_idx].detach().clone()
            sigma = torch.full_like(mu, 0.25)
            pop_sz = 96 if max_perf else 64
            cem_iters = 5 if max_perf else 4
            z0_pop = z0.unsqueeze(0).expand(pop_sz, -1)
            for _ in range(cem_iters):
                pop = mu.unsqueeze(0) + sigma.unsqueeze(0) * torch.randn(
                    (pop_sz, mu.shape[0]), device=device
                )
                bp = (
                    energy_weight * energy_head.barrier(z0_pop, pop)
                    if energy_head is not None
                    else 0.0
                )
                scores = (
                    _scalar_cost(cost_head, pop, space_weight=space_weight, dup_weight=dup_weight)
                    + 0.5 * ((pop - z0_pop) ** 2).mean(dim=-1)
                    + bp
                )
                elite_idx = torch.topk(scores, k=16 if max_perf else 12, largest=False).indices
                elites = pop[elite_idx]
                mu = elites.mean(dim=0)
                sigma = elites.std(dim=0).clamp(min=0.05)
            latents.append(mu.detach().clone())

    return torch.stack(latents, dim=0)


def superoptimize_program(
    backbone: ASTJepaBackbone,
    decoder: ASTDecoder,
    cost_head: CostHead,
    verifier: VerifierClient,
    orig_tokens: List[int],
    type_tokens_raw: List[int],
    device: torch.device,
    beam_size: int = 6,
    probes: int = 16,
    max_expr_depth: int = 7,
    max_decode_steps: int = 84,
    smt_prove: bool = True,
    trap_overflow: bool = False,
    num_loops: Optional[int] = None,
    halt_eps: Optional[float] = None,
    space_weight: float = 0.25,
    dup_weight: float = 0.20,
    energy_head: Optional[EquivEnergyHead] = None,
    flow_head: Optional[LatentFlowHead] = None,
    discrete_flow: Optional[DiscreteASTFlow] = None,
    clif_cost_head: Optional[CostHead] = None,
    clif_flow_head: Optional[LatentFlowHead] = None,
    cost_metric: str = "inet",
    branch_weight: int = 2,
    guided_egraph: bool = False,
    creative_search: bool = False,
    max_perf: bool = False,
    rounds: int = 1,
    param_bounds: Optional[List[Optional[Tuple[int, int]]]] = None,
    cegis_head=None,
    cegis_norm: float = 22.5,
) -> SuperoptResult:
    """Run batched KV-cached latent-space superoptimization + 64-bit Z3 verification.

    When `cost_metric="clif"`, candidate selection and (if `clif_cost_head`/`clif_flow_head`
    are supplied) latent search optimize real Cranelift 0.139 compiled `clif_cycles` +
    `clif_branches` + `clif_cells` + `native_bytes` instead of Interaction Net steps.
    When `creative_search=True`, enables Step A5 (syntax-blind AC-JEPA `TraceSignatureEncoder`
    behavioral seeds) + Step A6 (Quality-Diversity stepping-stone archive + exploratory rollouts).
    """
    t0 = time.perf_counter()
    eff_rounds = max(rounds, 2) if (max_perf or creative_search) else rounds
    eff_beam = max(beam_size, 10) if max_perf else beam_size
    use_clif = cost_metric == "clif"
    search_cost_head = clif_cost_head if (use_clif and clif_cost_head is not None) else cost_head
    search_flow_head = clif_flow_head if (use_clif and clif_flow_head is not None) else flow_head

    orig_info = verifier.cost(
        orig_tokens,
        probes=probes,
        trap_overflow=trap_overflow,
        include_traces=(creative_search and backbone.trace_encoder is not None),
    )
    orig_steps = int(orig_info["total_trace_steps"])
    orig_peak = int(orig_info["peak_nodes"])
    orig_dup = int(orig_info.get("dup_count", 0))
    orig_clif = orig_info.get("clif")
    orig_simd = bool(orig_info.get("uses_simd", tokens_use_simd(orig_tokens)))
    orig_pretty = orig_info.get("pretty", "")

    z_trace_seed = (
        _compute_trace_latent(backbone, orig_info.get("traces"), device)
        if creative_search
        else None
    )

    best_tokens = orig_tokens
    best_steps = orig_steps
    best_peak = orig_peak
    best_dup = orig_dup
    best_clif = orig_clif
    best_simd = orig_simd
    best_pretty = orig_pretty
    best_smt = True
    loops_run = 0
    checked = 0
    seen_cands = {tuple(orig_tokens)}
    proven_cands: List[Tuple[List[int], int, int, int]] = []
    proven_clif_cands: List[Dict] = []
    # Quality-Diversity stepping-stone archive: paradigm -> (cost_key, tokens)
    qd_archive: Dict[str, Tuple[Tuple, List[int]]] = {
        _paradigm_bucket(orig_tokens): (
            clif_cost_key(orig_clif, (orig_steps, orig_peak, orig_dup), branch_weight=branch_weight)
            if use_clif
            else (orig_steps, orig_peak, orig_dup),
            orig_tokens,
        )
    }
    used_seeds = {tuple(orig_tokens)}

    current_seed = orig_tokens
    for r_idx in range(eff_rounds):
        with torch.no_grad():
            max_enc_len = min(backbone.cfg.max_seq_len, max(84, len(current_seed) + 4))
            tok_t = _pad_single(current_seed, max_len=max_enc_len, device=device)
            z0 = backbone.encode(
                tok_t,
                num_loops=num_loops,
                dynamic_halt=(num_loops is None),
                halt_eps=halt_eps,
            )[0].float()
            if r_idx == 0:
                loops_run = backbone.encoder.last_loops_run
            extra_seeds: List[torch.Tensor] = []
            if z_trace_seed is not None and r_idx == 0:
                # Step A5: Syntax-blind behavioral latent seed from AC-JEPA TraceSignatureEncoder!
                extra_seeds.append(z_trace_seed)
            if max_perf and num_loops is None:
                # Test-time compute scaling: deeper fixed loop passes (T=8, T=12)
                for extra_t in (8, 12):
                    if extra_t != backbone.encoder.last_loops_run:
                        z_t = backbone.encode(tok_t, num_loops=extra_t, dynamic_halt=False)[0].float()
                        extra_seeds.append(z_t)
            if guided_egraph and r_idx == 0:
                # Omelette/EqiForge ML-guided e-graph seed selection: pick diverse low-cost e-graph basins
                _eg_toks, eg_z = select_neural_egraph_seeds(
                    backbone,
                    cost_head,
                    verifier,
                    current_seed,
                    device,
                    extended=True,
                    k_extract=8,
                    top_m=3,
                    max_tokens=max_decode_steps,
                    space_weight=space_weight,
                    dup_weight=dup_weight,
                    energy_head=energy_head,
                )
                for i_eg in range(eg_z.shape[0]):
                    extra_seeds.append(eg_z[i_eg])

        search_latents = optimize_latents(
            backbone,
            search_cost_head,
            z0,
            space_weight=0.50 if (use_clif and clif_cost_head is not None) else space_weight,
            dup_weight=0.20 if (use_clif and clif_cost_head is not None) else dup_weight,
            energy_head=energy_head,
            flow_head=search_flow_head,
            extra_seeds=extra_seeds,
            max_perf=max_perf,
        )  # [M, d_model]

        # Build batched (latent, target_cost) queries: all M latents at predicted feasible cost,
        # plus ambitious low-cost queries — decoded in ONE batched KV-cached pass!
        # Note: `decoder` and `discrete_flow` always condition on `cost_head` (their trained space),
        # while `search_cost_head` ranks which latents are most promising for Cranelift!
        with torch.no_grad():
            c_preds = cost_head(search_latents).clamp(min=0.0)  # [M, 3]
            ambitious_delta = torch.tensor([0.6, 0.4, 0.4], device=device)
            extra_latents_list = [search_latents[:2]]
            extra_costs_list = [(c_preds[:2] - ambitious_delta).clamp(min=0.0)]
            if max_perf:
                # Zero-cost ambitious target on top Flow / GD latents ranked by `search_cost_head`
                top_idx = torch.topk(
                    _scalar_cost(search_cost_head, search_latents, space_weight, dup_weight),
                    k=min(4, search_latents.shape[0]),
                    largest=False,
                ).indices
                extra_latents_list.append(search_latents[top_idx])
                extra_costs_list.append(torch.zeros((top_idx.shape[0], c_preds.shape[1]), device=device))

            all_latents = torch.cat([search_latents] + extra_latents_list, dim=0)
            all_costs = torch.cat([c_preds] + extra_costs_list, dim=0)

        decoded = type_masked_beam_search_batch(
            decoder,
            all_latents,
            type_tokens_raw,
            target_costs=all_costs,
            beam_size=eff_beam if r_idx == 0 else max(6, eff_beam - 2),
            max_steps=max_decode_steps,
            max_expr_depth=max_expr_depth,
            length_penalty=0.08,
        )

        # ASTRAL-style bidirectional typed-hole discrete flow proposals (parallel to autoregressive beam!)
        if discrete_flow is not None:
            top_k_df = min(6, all_latents.shape[0])
            top_df_idx = torch.topk(
                _scalar_cost(cost_head, all_latents, space_weight, dup_weight),
                k=top_k_df,
                largest=False,
            ).indices
            df_cands = discrete_flow.sample_shaped(
                all_latents[top_df_idx],
                type_tokens_raw,
                all_costs[top_df_idx],
                orig_tokens=current_seed,
                max_steps=max_decode_steps,
                max_expr_depth=max_expr_depth,
                flow_steps=8,
            )
            decoded = decoded + df_cands

        # Step A6: Exploratory stochastic rollouts from top Cranelift-flow latent (discovers low-prior bit-hacks!)
        if creative_search:
            top_c_idx = torch.topk(
                _scalar_cost(search_cost_head, all_latents, space_weight, dup_weight),
                k=min(2, all_latents.shape[0]),
                largest=False,
            ).indices
            stoch = type_masked_sample_batch(
                decoder,
                all_latents[top_c_idx],
                type_tokens_raw,
                target_costs=all_costs[top_c_idx],
                num_samples=4,
                temperature=1.05,
                top_p=0.95,
                max_steps=max_decode_steps,
                max_expr_depth=max_expr_depth,
            )
            decoded = decoded + [(toks, -5.0) for toks, _ in stoch]

        ordered_cands = sorted(decoded, key=lambda kv: (len(kv[0]), -kv[1]))
        improved_this_round = False
        cegis_nearmisses: List[Tuple[List[int], dict]] = []

        def _accept_verified(cand_toks: List[int], res: dict) -> None:
            nonlocal best_steps, best_peak, best_dup, best_clif, best_simd, best_tokens, best_pretty, best_smt, improved_this_round
            cand_steps = int(res["cand_steps"])
            cand_peak = int(res["cand_peak_nodes"])
            cand_dup = int(res.get("cand_dup_count", 0))
            cand_clif = res.get("cand_clif")
            proven_cands.append((cand_toks, cand_steps, cand_peak, cand_dup))
            proven_clif_cands.append(
                {
                    "tokens": cand_toks,
                    "steps": cand_steps,
                    "peak_nodes": cand_peak,
                    "dup_count": cand_dup,
                    "clif": cand_clif,
                    "pretty": res.get("cand_pretty", ""),
                }
            )
            if use_clif and orig_clif is not None and cand_clif is not None:
                is_better = clif_cost_key(
                    cand_clif, (cand_steps, cand_peak, cand_dup), branch_weight=branch_weight
                ) < clif_cost_key(
                    best_clif, (best_steps, best_peak, best_dup), branch_weight=branch_weight
                )
            else:
                is_better = (cand_steps, cand_peak, cand_dup) < (best_steps, best_peak, best_dup)
            if is_better:
                best_steps = cand_steps
                best_peak = cand_peak
                best_dup = cand_dup
                best_clif = cand_clif
                best_simd = bool(res.get("cand_uses_simd", tokens_use_simd(cand_toks)))
                best_tokens = cand_toks
                best_pretty = res.get("cand_pretty", "")
                best_smt = bool(res.get("smt_proven")) if smt_prove else True
                improved_this_round = True

            # Update Quality-Diversity stepping-stone archive across operator paradigms!
            if creative_search:
                p_bkt = _paradigm_bucket(cand_toks)
                c_key = (
                    clif_cost_key(cand_clif, (cand_steps, cand_peak, cand_dup), branch_weight=branch_weight)
                    if use_clif
                    else (cand_steps, cand_peak, cand_dup)
                )
                if p_bkt not in qd_archive or c_key < qd_archive[p_bkt][0]:
                    qd_archive[p_bkt] = (c_key, cand_toks)

        for cand_toks, _sc in ordered_cands:
            key = tuple(cand_toks)
            if key in seen_cands:
                continue
            seen_cands.add(key)
            checked += 1
            res = verifier.verify(
                orig_tokens,
                cand_toks,
                probes=probes,
                smt_prove=smt_prove,
                smt_timeout_ms=1200 if max_perf else 1000,
                trap_overflow=trap_overflow,
                param_bounds=param_bounds,
                return_counterexample=(cegis_head is not None and smt_prove),
            )
            if not res.get("ok") or not res.get("fuzz_equiv"):
                continue
            if smt_prove and not res.get("smt_proven"):
                ce = res.get("counterexample")
                if cegis_head is not None and ce is not None and len(cegis_nearmisses) < 2:
                    cegis_nearmisses.append((cand_toks, ce))
                continue
            _accept_verified(cand_toks, res)

        # Live CEGIS Z3-Counterexample Latent Repair pass on near-misses that passed fuzzing but hit Z3 sat!
        if cegis_head is not None and cegis_nearmisses:
            try:
                from model.v5_architecture import featurize_counterexample

                with torch.no_grad():
                    z_o_u = F.normalize(z0.unsqueeze(0).float(), dim=-1)
                    z_reps = []
                    for bug_toks, ce_dict in cegis_nearmisses:
                        b_len = min(backbone.cfg.max_seq_len, max(84, len(bug_toks) + 4))
                        b_t = _pad_single(bug_toks, max_len=b_len, device=device)
                        z_b = backbone.encode(b_t, num_loops=backbone.cfg.enc_min_loops, dynamic_halt=False).float()
                        z_b_u = F.normalize(z_b, dim=-1)
                        ce_t = torch.tensor([featurize_counterexample(ce_dict)], dtype=torch.float32, device=device)
                        z_rep = cegis_head(z_o_u, z_b_u, ce_t) * cegis_norm
                        z_reps.append(z_rep)
                    z_rep_cat = torch.cat(z_reps, dim=0)
                    c_rep = cost_head(z_rep_cat).clamp(min=0.0)
                    rep_decoded = type_masked_beam_search_batch(
                        decoder, z_rep_cat, type_tokens_raw, target_costs=c_rep,
                        beam_size=4, max_steps=max_decode_steps, max_expr_depth=max_expr_depth,
                    )
                for r_toks, _rsc in rep_decoded:
                    rkey = tuple(r_toks)
                    if rkey in seen_cands:
                        continue
                    seen_cands.add(rkey)
                    checked += 1
                    rres = verifier.verify(
                        orig_tokens,
                        r_toks,
                        probes=probes,
                        smt_prove=smt_prove,
                        smt_timeout_ms=1200 if max_perf else 1000,
                        trap_overflow=trap_overflow,
                        param_bounds=param_bounds,
                    )
                    if rres.get("ok") and rres.get("fuzz_equiv") and (not smt_prove or rres.get("smt_proven")):
                        _accept_verified(r_toks, rres)
            except Exception:
                pass

        if improved_this_round and tuple(best_tokens) not in used_seeds:
            current_seed = best_tokens
            used_seeds.add(tuple(current_seed))
        elif creative_search:
            # Step A6: Try an unexplored diverse stepping stone from another paradigm (even equal cost!)
            alt_seed = None
            for _bkt, (_ck, stoks) in sorted(qd_archive.items(), key=lambda kv: kv[1][0]):
                if tuple(stoks) not in used_seeds:
                    alt_seed = stoks
                    break
            if alt_seed is None:
                break
            current_seed = alt_seed
            used_seeds.add(tuple(current_seed))
        else:
            break

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    proven_clif_cands.sort(
        key=lambda x: clif_cost_key(
            x.get("clif"), (x["steps"], x["peak_nodes"], x["dup_count"]), branch_weight=branch_weight
        )
    )
    orig_cc = int(orig_clif["clif_cycles"]) if orig_clif else 0
    best_cc = int(best_clif["clif_cycles"]) if best_clif else orig_cc
    orig_nb = int(orig_clif["native_bytes"]) if orig_clif else 0
    best_nb = int(best_clif["native_bytes"]) if best_clif else orig_nb
    orig_cells = int(orig_clif["clif_cells"]) if orig_clif else 0
    best_cells = int(best_clif["clif_cells"]) if best_clif else orig_cells
    orig_br = int(orig_clif["clif_branches"]) if orig_clif else 0
    best_br = int(best_clif["clif_branches"]) if best_clif else orig_br
    clif_imp = (
        clif_cost_key(best_clif, branch_weight=branch_weight)
        < clif_cost_key(orig_clif, branch_weight=branch_weight)
        if (orig_clif is not None and best_clif is not None)
        else False
    )
    return SuperoptResult(
        orig_tokens=orig_tokens,
        best_tokens=best_tokens,
        orig_steps=orig_steps,
        best_steps=best_steps,
        orig_peak_nodes=orig_peak,
        best_peak_nodes=best_peak,
        orig_dup_count=orig_dup,
        best_dup_count=best_dup,
        orig_uses_simd=orig_simd,
        best_uses_simd=best_simd,
        improved=clif_imp if use_clif else (best_steps < orig_steps),
        space_improved=best_peak < orig_peak,
        dup_improved=best_dup < orig_dup,
        smt_proven=best_smt,
        loops_run=loops_run,
        candidates_checked=checked,
        elapsed_ms=elapsed_ms,
        orig_pretty=orig_pretty,
        best_pretty=best_pretty,
        proven_candidates=proven_cands,
        orig_clif_cycles=orig_cc,
        best_clif_cycles=best_cc,
        orig_native_bytes=orig_nb,
        best_native_bytes=best_nb,
        orig_clif_cells=orig_cells,
        best_clif_cells=best_cells,
        orig_clif_branches=orig_br,
        best_clif_branches=best_br,
        clif_improved=clif_imp,
        proven_clif_candidates=proven_clif_cands,
    )


def summarize_method(name: str, rows: List[Dict]) -> Dict:
    n = len(rows)
    improved = [r for r in rows if r["improved"]]
    space_imp = [r for r in rows if r["best_peak_nodes"] < r["orig_peak_nodes"]]
    dup_imp = [r for r in rows if r.get("best_dup_count", 0) < r.get("orig_dup_count", 0)]
    simd_new = [
        r for r in rows
        if r.get("best_uses_simd", False) and not r.get("orig_uses_simd", False)
    ]

    red_time_all = [
        100.0 * (r["orig_steps"] - r["best_steps"]) / max(r["orig_steps"], 1) for r in rows
    ]
    red_time_imp = [
        100.0 * (r["orig_steps"] - r["best_steps"]) / max(r["orig_steps"], 1) for r in improved
    ]
    red_space_all = [
        100.0 * (r["orig_peak_nodes"] - r["best_peak_nodes"]) / max(r["orig_peak_nodes"], 1)
        for r in rows
    ]
    red_dup_all = [
        100.0 * (r.get("orig_dup_count", 0) - r.get("best_dup_count", 0))
        / max(r.get("orig_dup_count", 0), 1)
        for r in rows
        if r.get("orig_dup_count", 0) > 0
    ]
    latencies = [r["elapsed_ms"] for r in rows]
    loops_list = [r["loops_run"] for r in rows if "loops_run" in r]

    return {
        "method": name,
        "count": n,
        "improved_count": len(improved),
        "improved_pct": round(100.0 * len(improved) / max(n, 1), 2),
        "space_improved_pct": round(100.0 * len(space_imp) / max(n, 1), 2),
        "dup_improved_pct": round(100.0 * len(dup_imp) / max(n, 1), 2),
        "simd_discoveries": len(simd_new),
        "avg_time_red_all_pct": round(statistics.mean(red_time_all), 2) if red_time_all else 0.0,
        "avg_time_red_imp_pct": round(statistics.mean(red_time_imp), 2) if red_time_imp else 0.0,
        "avg_space_red_all_pct": round(statistics.mean(red_space_all), 2) if red_space_all else 0.0,
        "avg_dup_red_pct": round(statistics.mean(red_dup_all), 2) if red_dup_all else 0.0,
        "avg_loops": round(statistics.mean(loops_list), 2) if loops_list else 0.0,
        "median_ms": round(statistics.median(latencies), 2) if latencies else 0.0,
        "mean_ms": round(statistics.mean(latencies), 2) if latencies else 0.0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Benchmark Milo-Core v3 Superoptimizer (Time + Space + Dup + SIMD + Latency)"
    )
    parser.add_argument("--data", type=str, default="data/dataset_v3_2m.parquet")
    parser.add_argument("--split", type=str, default="test")
    parser.add_argument("--jepa-ckpt", type=str, default="checkpoints/v3/jepa_v3.pt")
    parser.add_argument("--dec-ckpt", type=str, default="checkpoints/v3/decoder_v3.pt")
    parser.add_argument("--aux-ckpt", type=str, default=None)
    parser.add_argument("--num-programs", type=int, default=150)
    parser.add_argument("--beam-size", type=int, default=6)
    parser.add_argument("--mcmc-budget", type=int, default=200)
    parser.add_argument("--probes", type=int, default=16)
    parser.add_argument("--max-ast-len", type=int, default=136)
    parser.add_argument("--max-expr-depth", type=int, default=7)
    parser.add_argument("--num-loops", type=int, default=None)
    parser.add_argument("--halt-eps", type=float, default=None)
    parser.add_argument("--trap-overflow", action="store_true")
    parser.add_argument("--cost-metric", type=str, choices=["inet", "clif"], default="inet")
    parser.add_argument("--clif-heads", type=str, default=None)
    parser.add_argument("--no-smt", action="store_true")
    parser.add_argument("--max-perf", action="store_true")
    parser.add_argument("--ledger", type=str, default="data/selfplay_ledger.jsonl")
    parser.add_argument("--out", type=str, default="runs/superopt_v3.json")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    jepa_ckpt = torch.load(args.jepa_ckpt, map_location=device, weights_only=False)
    dec_ckpt = torch.load(args.dec_ckpt, map_location=device, weights_only=False)
    enc_cfg = ModelConfig.from_dict(jepa_ckpt["cfg"])
    dec_cfg = ModelConfig.from_dict(dec_ckpt["cfg"])

    backbone = ASTJepaBackbone(enc_cfg).to(device)
    backbone.load_state_dict(jepa_ckpt["state_dict"])
    backbone.eval()

    decoder = ASTDecoder(dec_cfg).to(device)
    decoder.load_state_dict(dec_ckpt["decoder_state_dict"])
    decoder.eval()

    cost_head = CostHead(dec_cfg.d_model, hidden=dec_cfg.d_model, cost_dims=dec_cfg.cost_dims).to(device)
    cost_head.load_state_dict(dec_ckpt["cost_head_state_dict"])
    cost_head.eval()

    energy_head: Optional[EquivEnergyHead] = None
    flow_head: Optional[LatentFlowHead] = None
    discrete_flow: Optional[DiscreteASTFlow] = None
    ckpt_dir = Path(args.dec_ckpt).parent
    default_aux = ckpt_dir / "aux_heads_v4.pt" if (ckpt_dir / "aux_heads_v4.pt").exists() else ckpt_dir / "aux_heads_v3.pt"
    aux_path = args.aux_ckpt if args.aux_ckpt else (str(default_aux) if default_aux.exists() else None)
    aux_src = (
        torch.load(aux_path, map_location=device, weights_only=False)
        if aux_path
        else dec_ckpt
    )
    if "energy_head_state_dict" in aux_src:
        energy_head = EquivEnergyHead(enc_cfg.d_model, hidden=enc_cfg.d_model).to(device)
        energy_head.load_state_dict(aux_src["energy_head_state_dict"])
        energy_head.eval()
    if "flow_head_state_dict" in aux_src:
        flow_head = LatentFlowHead(
            enc_cfg.d_model, hidden=enc_cfg.d_model * 2, cost_dims=dec_cfg.cost_dims
        ).to(device)
        flow_head.load_state_dict(aux_src["flow_head_state_dict"])
        flow_head.eval()
    if "discrete_flow_state_dict" in aux_src:
        discrete_flow = DiscreteASTFlow(
            latent_dim=enc_cfg.d_model,
            d_model=256,
            layers=3,
            heads=4,
            ff=768,
            max_seq_len=max(144, enc_cfg.max_seq_len),
            cost_dims=dec_cfg.cost_dims,
            vocab_version=getattr(enc_cfg, "vocab_version", 4),
        ).to(device)
        discrete_flow.load_state_dict(aux_src["discrete_flow_state_dict"])
        discrete_flow.eval()

    clif_cost_head: Optional[CostHead] = None
    clif_flow_head: Optional[LatentFlowHead] = None
    default_clif = ckpt_dir / "clif_heads_v4.pt"
    clif_path = args.clif_heads if args.clif_heads else (str(default_clif) if (args.cost_metric == "clif" and default_clif.exists()) else None)
    if clif_path and Path(clif_path).exists():
        clif_src = torch.load(clif_path, map_location=device, weights_only=False)
        if "clif_cost_head_state_dict" in clif_src:
            clif_cost_head = CostHead(enc_cfg.d_model, hidden=enc_cfg.d_model, cost_dims=3).to(device).eval()
            clif_cost_head.load_state_dict(clif_src["clif_cost_head_state_dict"])
        if "clif_flow_head_state_dict" in clif_src:
            clif_flow_head = LatentFlowHead(enc_cfg.d_model, hidden=enc_cfg.d_model * 2, cost_dims=3).to(device).eval()
            clif_flow_head.load_state_dict(clif_src["clif_flow_head_state_dict"])

    ds = ASTJepaDataset(
        args.data,
        split=args.split,
        max_ast_len=args.max_ast_len,
        limit=args.num_programs,
        keep_raw=True,
    )
    n = len(ds)
    loops_tag = f"fixed T={args.num_loops}" if args.num_loops else f"dynamic_halt(eps={args.halt_eps or enc_cfg.halt_eps})"
    print(
        f"[superopt_v3] Benchmarking on {n} unseen '{args.split}' programs from {args.data} "
        f"({loops_tag}, energy={energy_head is not None}, flow={flow_head is not None}, "
        f"trap_overflow={args.trap_overflow}, smt={not args.no_smt})...",
        flush=True,
    )

    jepa_rows, hyb_j2e_rows, hyb_e2j_rows = [], [], []
    egg_core_rows, egg_ext_rows, mcmc_rows = [], [], []
    examples = []

    jepa_beats_egg_core = 0
    jepa_ties_or_beats_egg_core = 0
    jepa_beats_mcmc = 0
    hyb_beats_egg_core = 0
    hyb_beats_egg_ext = 0

    with VerifierClient() as verifier:
        for i in range(n):
            orig = ds.anchor_tokens_raw[i]
            ty = ds.type_tokens_raw[i]
            max_toks = max(84, len(orig) + 8)
            orig_simd = tokens_use_simd(orig)

            # 1. Standalone JEPA v3 (Dynamic Halting + Batched KV-Cache)
            jr = superoptimize_program(
                backbone,
                decoder,
                cost_head,
                verifier,
                orig,
                ty,
                device,
                beam_size=args.beam_size,
                probes=args.probes,
                max_expr_depth=args.max_expr_depth,
                max_decode_steps=max_toks,
                smt_prove=not args.no_smt,
                trap_overflow=args.trap_overflow,
                num_loops=args.num_loops,
                halt_eps=args.halt_eps,
                energy_head=energy_head,
                flow_head=flow_head,
                discrete_flow=discrete_flow,
                clif_cost_head=clif_cost_head,
                clif_flow_head=clif_flow_head,
                cost_metric=args.cost_metric,
                max_perf=args.max_perf,
            )
            jepa_rows.append(jr.__dict__)

            # 2. egg (Core rules)
            t0 = time.perf_counter()
            ec = verifier.egg_baseline(orig, extended=False, probes=args.probes, max_tokens=max_toks)["result"]
            ec_ms = (time.perf_counter() - t0) * 1000.0
            egg_core_rows.append({**ec, "orig_uses_simd": orig_simd, "best_uses_simd": ec.get("uses_simd", False), "elapsed_ms": ec_ms})

            # 3. egg (Extended rules)
            t0 = time.perf_counter()
            ee = verifier.egg_baseline(orig, extended=True, probes=args.probes, max_tokens=max_toks)["result"]
            ee_ms = (time.perf_counter() - t0) * 1000.0
            egg_ext_rows.append({**ee, "orig_uses_simd": orig_simd, "best_uses_simd": ee.get("uses_simd", False), "elapsed_ms": ee_ms})

            # 4. STOKE-style MCMC
            t0 = time.perf_counter()
            mc = verifier.mcmc_baseline(
                orig, budget=args.mcmc_budget, probes=args.probes, max_tokens=max_toks, seed=42 + i
            )["result"]
            mc_ms = (time.perf_counter() - t0) * 1000.0
            mcmc_rows.append({**mc, "orig_uses_simd": orig_simd, "best_uses_simd": mc.get("uses_simd", False), "elapsed_ms": mc_ms})

            # 5. Hybrid: JEPA -> egg(Core) cleanup
            t0 = time.perf_counter()
            j2e_egg = verifier.egg_baseline(jr.best_tokens, extended=False, probes=args.probes, max_tokens=max_toks)["result"]
            j2e_ms = jr.elapsed_ms + (time.perf_counter() - t0) * 1000.0
            if (j2e_egg["best_steps"], j2e_egg["best_peak_nodes"], j2e_egg["best_dup_count"]) < (
                jr.best_steps, jr.best_peak_nodes, jr.best_dup_count
            ):
                j2e_steps = j2e_egg["best_steps"]
                j2e_peak = j2e_egg["best_peak_nodes"]
                j2e_dup = j2e_egg["best_dup_count"]
                j2e_simd = bool(j2e_egg.get("uses_simd", False))
            else:
                j2e_steps, j2e_peak, j2e_dup, j2e_simd = (
                    jr.best_steps, jr.best_peak_nodes, jr.best_dup_count, jr.best_uses_simd
                )
            hyb_j2e_rows.append(
                {
                    "orig_steps": jr.orig_steps,
                    "best_steps": j2e_steps,
                    "orig_peak_nodes": jr.orig_peak_nodes,
                    "best_peak_nodes": j2e_peak,
                    "orig_dup_count": jr.orig_dup_count,
                    "best_dup_count": j2e_dup,
                    "orig_uses_simd": orig_simd,
                    "best_uses_simd": j2e_simd,
                    "improved": j2e_steps < jr.orig_steps,
                    "elapsed_ms": j2e_ms,
                }
            )

            # 6. Hybrid: egg(Core) + JEPA
            e2j_steps = ec["best_steps"]
            e2j_peak = ec["best_peak_nodes"]
            e2j_dup = ec["best_dup_count"]
            e2j_simd = bool(ec.get("uses_simd", False))
            e2j_ms = ec_ms
            if ec["best_steps"] > 0:
                jr2 = superoptimize_program(
                    backbone,
                    decoder,
                    cost_head,
                    verifier,
                    ec["best_expr_tokens"],
                    ty,
                    device,
                    beam_size=max(4, args.beam_size - 2),
                    probes=args.probes,
                    max_expr_depth=args.max_expr_depth,
                    max_decode_steps=max_toks,
                    smt_prove=not args.no_smt,
                    trap_overflow=args.trap_overflow,
                    num_loops=args.num_loops,
                    halt_eps=args.halt_eps,
                    energy_head=energy_head,
                    flow_head=flow_head,
                    discrete_flow=discrete_flow,
                    guided_egraph=args.max_perf,
                    max_perf=args.max_perf,
                )
                e2j_ms += jr2.elapsed_ms
                if (jr2.best_steps, jr2.best_peak_nodes, jr2.best_dup_count) < (
                    e2j_steps, e2j_peak, e2j_dup
                ):
                    e2j_steps, e2j_peak, e2j_dup, e2j_simd = (
                        jr2.best_steps, jr2.best_peak_nodes, jr2.best_dup_count, jr2.best_uses_simd
                    )
            if (jr.best_steps, jr.best_peak_nodes, jr.best_dup_count) < (
                e2j_steps, e2j_peak, e2j_dup
            ):
                e2j_steps, e2j_peak, e2j_dup, e2j_simd = (
                    jr.best_steps, jr.best_peak_nodes, jr.best_dup_count, jr.best_uses_simd
                )
            hyb_e2j_rows.append(
                {
                    "orig_steps": jr.orig_steps,
                    "best_steps": e2j_steps,
                    "orig_peak_nodes": jr.orig_peak_nodes,
                    "best_peak_nodes": e2j_peak,
                    "orig_dup_count": jr.orig_dup_count,
                    "best_dup_count": e2j_dup,
                    "orig_uses_simd": orig_simd,
                    "best_uses_simd": e2j_simd,
                    "improved": e2j_steps < jr.orig_steps,
                    "elapsed_ms": e2j_ms,
                }
            )

            if jr.best_steps < ec["best_steps"]:
                jepa_beats_egg_core += 1
            if jr.best_steps <= ec["best_steps"]:
                jepa_ties_or_beats_egg_core += 1
            if jr.best_steps < mc["best_steps"]:
                jepa_beats_mcmc += 1
            if e2j_steps < ec["best_steps"]:
                hyb_beats_egg_core += 1
            if e2j_steps < ee["best_steps"]:
                hyb_beats_egg_ext += 1

            if jr.improved and jr.smt_proven and args.ledger:
                ledger_entry = {
                    "source": args.data,
                    "split": args.split,
                    "type_tokens": ty,
                    "orig_tokens": orig,
                    "opt_tokens": jr.best_tokens,
                    "orig_steps": jr.orig_steps,
                    "opt_steps": jr.best_steps,
                    "orig_peak_nodes": jr.orig_peak_nodes,
                    "opt_peak_nodes": jr.best_peak_nodes,
                    "orig_dup_count": jr.orig_dup_count,
                    "opt_dup_count": jr.best_dup_count,
                    "beats_egg_core": jr.best_steps < ec["best_steps"],
                    "beats_egg_ext": jr.best_steps < ee["best_steps"],
                    "uses_simd": jr.best_uses_simd,
                    "trap_overflow": args.trap_overflow,
                    "orig_pretty": jr.orig_pretty,
                    "opt_pretty": jr.best_pretty,
                }
                ledger_p = Path(args.ledger)
                ledger_p.parent.mkdir(parents=True, exist_ok=True)
                with ledger_p.open("a") as lf:
                    lf.write(json.dumps(ledger_entry) + "\n")

            if jr.best_steps < ec["best_steps"] and len(examples) < 12:
                examples.append(
                    {
                        "orig": jr.orig_pretty,
                        "jepa_opt": jr.best_pretty,
                        "orig_steps": jr.orig_steps,
                        "jepa_steps": jr.best_steps,
                        "egg_core_steps": ec["best_steps"],
                        "egg_ext_steps": ee["best_steps"],
                        "orig_dup": jr.orig_dup_count,
                        "jepa_dup": jr.best_dup_count,
                        "loops_run": jr.loops_run,
                        "simd": jr.best_uses_simd,
                        "smt_proven": jr.smt_proven,
                    }
                )

            if (i + 1) % 25 == 0 or i + 1 == n:
                j_imp = sum(1 for r in jepa_rows if r["improved"])
                e_imp = sum(1 for r in egg_core_rows if r["improved"])
                h_imp = sum(1 for r in hyb_e2j_rows if r["improved"])
                avg_t = statistics.mean(r["loops_run"] for r in jepa_rows)
                med_ms = statistics.median(r["elapsed_ms"] for r in jepa_rows)
                print(
                    f"  [{i+1:3d}/{n}] imp: JEPA={j_imp}, egg(Core)={e_imp}, Hyb={h_imp} | "
                    f"JEPA>egg={jepa_beats_egg_core}, Hyb>eggExt={hyb_beats_egg_ext} | "
                    f"avg_T={avg_t:.1f}, med={med_ms:.1f}ms",
                    flush=True,
                )

    summary = {
        "config": {
            "data": args.data,
            "split": args.split,
            "jepa_ckpt": args.jepa_ckpt,
            "dec_ckpt": args.dec_ckpt,
            "enc_layers": enc_cfg.enc_layers,
            "d_model": enc_cfg.d_model,
            "dynamic_halt": args.num_loops is None,
            "num_loops": args.num_loops,
            "trap_overflow": args.trap_overflow,
        },
        "methods": [
            summarize_method("isonet-jepa v3 (standalone)", jepa_rows),
            summarize_method("Hybrid: JEPA -> egg(Core)", hyb_j2e_rows),
            summarize_method("Hybrid: egg(Core) + JEPA", hyb_e2j_rows),
            summarize_method("egg (Core rules)", egg_core_rows),
            summarize_method("egg (Extended rules)", egg_ext_rows),
            summarize_method(f"MCMC (STOKE, {args.mcmc_budget} props)", mcmc_rows),
        ],
        "head_to_head": {
            "jepa_strictly_beats_egg_core": jepa_beats_egg_core,
            "jepa_ties_or_beats_egg_core": jepa_ties_or_beats_egg_core,
            "jepa_strictly_beats_mcmc": jepa_beats_mcmc,
            "hybrid_strictly_beats_egg_core": hyb_beats_egg_core,
            "hybrid_strictly_beats_egg_ext": hyb_beats_egg_ext,
            "total": n,
        },
        "examples_beating_egg": examples,
    }

    print("\n=== Milo-Core v3 Superoptimizer Benchmark Summary (Time + Space + Dup + Latency) ===")
    for m in summary["methods"]:
        print(
            f"  {m['method']:<28} | imp: {m['improved_pct']:5.1f}% "
            f"| time: -{m['avg_time_red_all_pct']:5.1f}% "
            f"| space: -{m['avg_space_red_all_pct']:5.1f}% "
            f"| dup: -{m['avg_dup_red_pct']:5.1f}% "
            f"| med: {m['median_ms']:5.1f} ms"
        )
    print("Head-to-head:", json.dumps(summary["head_to_head"]))

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2))
    print(f"Saved report to {out_path}")


if __name__ == "__main__":
    main()
