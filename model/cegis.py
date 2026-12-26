"""Phase 0 / V5-4 Neural CEGIS (Counterexample-Guided Inductive Synthesis) Repair Loop.

Turns Z3 `sat` near-miss candidates (which passed Rust fuzzing or are structurally close &
Cranelift-faster, but failed 64-bit Z3 `--trap-overflow` on a concrete counterexample) into
verified proofs via two zero-retraining neural repair mechanisms:

  1. **Counterexample-Repulsion Latent Geodesic:**
     Encodes each failing near-miss `z_fail = backbone.encode(cand)` and steps *away* from
     the disproven sub-basin while pulling back toward `z_orig` under the learned
     `EquivEnergyHead` manifold barrier + `clif_cost_head` cost gradient.
  2. **Typed-Hole Discrete Flow Repair (`ASTRAL`):**
     Seeds `DiscreteASTFlow.sample_shaped` with the near-miss candidate (masking the inner
     expression body / offending constants or trapping arithmetic ops) conditioned on the
     repaired latent so bidirectional discrete flow infills a type-valid fix.

Every candidate emitted by CEGIS is checked with 64-bit Z3 `QF_UFBV` `--trap-overflow` +
exact `proven_ranges` (`0` miscompilations guaranteed).
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import torch

from model.architecture import (
    ASTDecoder,
    ASTJepaBackbone,
    CostHead,
    EquivEnergyHead,
    LatentFlowHead,
    ModelConfig,
)
from model.decoding import type_masked_beam_search_batch
from model.discrete_flow import DiscreteASTFlow
from model.superopt import _pad_single, clif_cost_key, optimize_latents
from model.verifier_client import VerifierClient
from model.vocab import (
    ID_ADD,
    ID_DIV,
    ID_INT_BASE,
    ID_INT_V4_END,
    ID_MUL,
    ID_NEG,
    ID_REM,
    ID_SUB,
    VOCAB_SIZE,
)

_TRAPPING_OP_IDS = frozenset({ID_ADD, ID_SUB, ID_MUL, ID_NEG, ID_DIV, ID_REM})


@dataclass
class NearMiss:
    tokens: List[int]
    clif: Optional[Dict[str, int]]
    counterexample: Dict
    failure_kind: str  # "trap_mismatch" | "val_mismatch"


@dataclass
class CegisResult:
    near_misses_seen: int
    trap_mismatches: int
    val_mismatches: int
    repair_candidates_checked: int
    repaired_proven: int
    repaired_clif_wins: int
    best_repaired_tokens: Optional[List[int]]
    best_repaired_clif: Optional[Dict[str, int]]
    elapsed_ms: float


def classify_ce(ce: Optional[Dict]) -> str:
    if not ce:
        return "val_mismatch"
    if ce.get("orig_trapped") != ce.get("cand_trapped"):
        return "trap_mismatch"
    return "val_mismatch"


def _repair_latents_from_nearmisses(
    backbone: ASTJepaBackbone,
    clif_cost_head: CostHead,
    energy_head: EquivEnergyHead,
    z_orig: torch.Tensor,
    near_misses: Sequence[NearMiss],
    device: torch.device,
    steps: int = 24,
    lr: float = 0.06,
) -> torch.Tensor:
    """Compute counterexample-repelled repair latents in frozen JEPA space."""
    z_fails: List[torch.Tensor] = []
    with torch.no_grad():
        for nm in near_misses[:4]:
            xt = _pad_single(nm.tokens, max_len=backbone.cfg.max_seq_len, device=device)
            zf = backbone.encode(xt, num_loops=backbone.cfg.enc_min_loops, dynamic_halt=False)[0].float()
            z_fails.append(zf)

    if not z_fails:
        return z_orig.unsqueeze(0)

    z_fail_mat = torch.stack(z_fails, dim=0)  # [F, D]

    # Seed repair trajectories halfway between z_orig and each near-miss + mirrored across z_orig
    seeds: List[torch.Tensor] = []
    for zf in z_fails:
        delta = zf - z_orig
        seeds.append((z_orig + 0.45 * delta).detach())
        seeds.append((z_orig - 0.35 * delta).detach())
    z_opt = torch.stack(seeds, dim=0).clone().detach().requires_grad_(True)
    z_anc = z_orig.detach().unsqueeze(0).expand_as(z_opt)

    opt = torch.optim.Adam([z_opt], lr=lr)
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        c = clif_cost_head(z_opt)
        cost_term = c[..., 0] + 0.35 * c[..., 1] + 0.10 * c[..., 2]
        # Pull toward semantic equivalence basin via EquivEnergyHead + L2 anchor
        anchor_term = 0.55 * ((z_opt - z_anc) ** 2).mean(dim=-1)
        energy_term = 0.90 * energy_head.barrier(z_anc, z_opt)
        # Explicit repulsion from every Z3-disproven near-miss embedding!
        # d_fail: [S, F]
        d_fail = ((z_opt.unsqueeze(1) - z_fail_mat.unsqueeze(0)) ** 2).mean(dim=-1)
        repel_term = 0.65 * torch.exp(-d_fail / 0.15).mean(dim=-1)
        loss = (cost_term + anchor_term + energy_term + repel_term).sum()
        loss.backward()
        opt.step()

    return z_opt.detach()


def cegis_repair_region(
    backbone: ASTJepaBackbone,
    decoder: ASTDecoder,
    clif_cost_head: CostHead,
    energy_head: EquivEnergyHead,
    discrete_flow: Optional[DiscreteASTFlow],
    verifier: VerifierClient,
    orig_tokens: List[int],
    type_tokens: List[int],
    near_misses: Sequence[NearMiss],
    orig_clif: Dict[str, int],
    device: torch.device,
    param_bounds: Optional[List[Optional[Tuple[int, int]]]] = None,
    trap_overflow: bool = True,
    max_rounds: int = 2,
    beam_size: int = 6,
) -> CegisResult:
    """Run up to `max_rounds` of Neural CEGIS repair starting from Z3-`sat` near-misses."""
    t0 = time.perf_counter()
    orig_key = clif_cost_key(orig_clif)
    seen: set = {tuple(orig_tokens)} | {tuple(nm.tokens) for nm in near_misses}

    active_nms = list(near_misses)
    trap_cnt = sum(1 for nm in active_nms if nm.failure_kind == "trap_mismatch")
    val_cnt = len(active_nms) - trap_cnt

    if not active_nms:
        return CegisResult(0, 0, 0, 0, 0, 0, None, None, 0.0)

    with torch.no_grad():
        x_orig = _pad_single(orig_tokens, max_len=backbone.cfg.max_seq_len, device=device)
        z_orig = backbone.encode(x_orig, num_loops=backbone.cfg.enc_min_loops, dynamic_halt=False)[0].float()
        c0 = clif_cost_head(z_orig.unsqueeze(0))[0].clamp(min=0.0)
        c_target = (c0 - torch.tensor([0.7, 0.4, 0.3], device=device)).clamp(min=0.0)

    max_steps = min(128, max(72, len(orig_tokens) + 10))
    checked = 0
    proven = 0
    wins = 0
    best_toks: Optional[List[int]] = None
    best_clif: Optional[Dict[str, int]] = None
    best_key = orig_key

    for _round in range(max_rounds):
        if not active_nms:
            break

        # 1. Repel from disproven near-misses inside JEPA latent space
        z_rep = _repair_latents_from_nearmisses(
            backbone, clif_cost_head, energy_head, z_orig, active_nms, device
        )

        # Deduplicate & take top 4 lowest-energy repair seeds
        with torch.no_grad():
            e_scores = energy_head.barrier(z_orig.unsqueeze(0).expand_as(z_rep), z_rep)
            top_k = torch.topk(e_scores, k=min(4, z_rep.shape[0]), largest=False).indices
            z_seeds = z_rep[top_k]

        cand_pool: List[List[int]] = []
        # 2a. Autoregressive KV-cached beam decode from repaired latents
        decoded = type_masked_beam_search_batch(
            decoder,
            z_seeds,
            type_tokens,
            target_costs=c_target.unsqueeze(0).expand(z_seeds.shape[0], -1),
            beam_size=beam_size,
            max_steps=max_steps,
        )
        for toks, _lp in decoded:
            tt = tuple(toks)
            if tt not in seen:
                seen.add(tt)
                cand_pool.append(toks)

        # 2b. ASTRAL Typed-Hole Discrete Flow repair anchored on the top near-miss!
        if discrete_flow is not None:
            df_cands = discrete_flow.sample_shaped(
                z_seeds,
                type_tokens,
                c_target.unsqueeze(0).expand(z_seeds.shape[0], -1),
                orig_tokens=active_nms[0].tokens,
                max_steps=max_steps,
                flow_steps=6,
                allow_v4=(getattr(backbone.cfg, "vocab_version", 4) >= 4),
            )
            for toks, _lp in df_cands:
                tt = tuple(toks)
                if tt not in seen:
                    seen.add(tt)
                    cand_pool.append(toks)

        if not cand_pool:
            break

        # Fast Cranelift pre-filter so we only invoke Z3 on actually promising candidates
        clif_costs = verifier.clif_cost_batch(cand_pool, trap_overflow=trap_overflow)
        promising = [
            (toks, cc)
            for toks, cc in zip(cand_pool, clif_costs)
            if cc is not None and clif_cost_key(cc) < best_key
        ]
        promising.sort(key=lambda pair: clif_cost_key(pair[1]))

        next_nms: List[NearMiss] = []
        for toks, cc in promising[:16]:
            checked += 1
            vres = verifier.verify(
                orig_tokens,
                toks,
                probes=16,
                smt_prove=True,
                trap_overflow=trap_overflow,
                param_bounds=param_bounds,
                return_counterexample=True,
            )
            if vres.get("ok") and vres.get("smt_proven"):
                proven += 1
                ck = clif_cost_key(cc)
                if ck < best_key:
                    wins += 1
                    best_key = ck
                    best_toks = toks
                    best_clif = cc
            elif vres.get("smt_status") == "sat" and vres.get("counterexample"):
                kind = classify_ce(vres["counterexample"])
                if kind == "trap_mismatch":
                    trap_cnt += 1
                else:
                    val_cnt += 1
                next_nms.append(NearMiss(toks, cc, vres["counterexample"], kind))

        if best_toks is not None:
            break
        active_nms = next_nms[:4]

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return CegisResult(
        near_misses_seen=len(near_misses),
        trap_mismatches=trap_cnt,
        val_mismatches=val_cnt,
        repair_candidates_checked=checked,
        repaired_proven=proven,
        repaired_clif_wins=wins,
        best_repaired_tokens=best_toks,
        best_repaired_clif=best_clif,
        elapsed_ms=elapsed_ms,
    )


def _normalize_bounds(raw_bounds) -> Optional[List[Optional[Tuple[int, int]]]]:
    if not raw_bounds or not isinstance(raw_bounds, list):
        return None
    out: List[Optional[Tuple[int, int]]] = []
    any_b = False
    for b in raw_bounds:
        if isinstance(b, (list, tuple)) and len(b) == 2 and b[0] is not None and b[1] is not None:
            out.append((int(b[0]), int(b[1])))
            any_b = True
        else:
            out.append(None)
    return out if any_b else None


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark Phase 0 Neural CEGIS repair on held-out Milo regions")
    parser.add_argument("--programs-json", type=str, default="data/milo_programs_v4.json")
    parser.add_argument("--jepa-ckpt", type=str, default="checkpoints/v4/jepa_v4.pt")
    parser.add_argument("--dec-ckpt", type=str, default="checkpoints/v4/decoder_v4_dpo.pt")
    parser.add_argument("--aux-ckpt", type=str, default="checkpoints/v4/aux_heads_v4.pt")
    parser.add_argument("--clif-heads-ckpt", type=str, default="checkpoints/v4/clif_heads_v4_dpo.pt")
    parser.add_argument("--limit", type=int, default=50)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    jepa_ckpt = torch.load(args.jepa_ckpt, map_location=device, weights_only=False)
    dec_ckpt = torch.load(args.dec_ckpt, map_location=device, weights_only=False)
    aux_ckpt = torch.load(args.aux_ckpt, map_location=device, weights_only=False)
    clif_ckpt = torch.load(args.clif_heads_ckpt, map_location=device, weights_only=False)

    enc_cfg = ModelConfig.from_dict(jepa_ckpt["cfg"])
    dec_cfg = ModelConfig.from_dict(dec_ckpt["cfg"])

    backbone = ASTJepaBackbone(enc_cfg).to(device).eval()
    backbone.load_state_dict(jepa_ckpt["state_dict"])
    decoder = ASTDecoder(dec_cfg).to(device).eval()
    decoder.load_state_dict(dec_ckpt["decoder_state_dict"])
    energy_head = EquivEnergyHead(enc_cfg.d_model, hidden=enc_cfg.d_model).to(device).eval()
    energy_head.load_state_dict(dec_ckpt["energy_head_state_dict"])
    clif_cost_head = CostHead(enc_cfg.d_model, hidden=enc_cfg.d_model, cost_dims=3).to(device).eval()
    clif_cost_head.load_state_dict(clif_ckpt["clif_cost_head_state_dict"])
    clif_flow_head = LatentFlowHead(enc_cfg.d_model, hidden=enc_cfg.d_model * 2, cost_dims=3).to(device).eval()
    clif_flow_head.load_state_dict(clif_ckpt["clif_flow_head_state_dict"])
    discrete_flow = DiscreteASTFlow(
        latent_dim=enc_cfg.d_model,
        d_model=256,
        layers=3,
        heads=4,
        ff=768,
        max_seq_len=max(144, enc_cfg.max_seq_len),
        cost_dims=dec_cfg.cost_dims,
        vocab_version=getattr(enc_cfg, "vocab_version", 4),
    ).to(device).eval()
    discrete_flow.load_state_dict(aux_ckpt["discrete_flow_state_dict"])

    raw = json.loads(Path(args.programs_json).read_text())
    regions = [r for r in raw if r.get("core_tokens") and r.get("type_tokens") and int(r.get("runs", 0)) > 0]
    regions.sort(key=lambda r: (-int(r.get("runs", 0)), len(r["core_tokens"])))
    regions = regions[: args.limit]

    tot_regions = 0
    tot_nm_regions = 0
    tot_nms = 0
    tot_trap_mm = 0
    tot_val_mm = 0
    tot_repaired_proven = 0
    tot_repaired_wins = 0
    tot_cegis_ms = 0.0

    with VerifierClient() as verifier:
        for r in regions:
            orig = [int(t) for t in r["core_tokens"]]
            ty = [int(t) for t in r["type_tokens"]]
            bounds = _normalize_bounds(r.get("proven_ranges"))
            info = verifier.cost(orig, probes=16, trap_overflow=True)
            orig_clif = info.get("clif")
            if not orig_clif:
                continue
            tot_regions += 1
            orig_key = clif_cost_key(orig_clif)

            # Collect initial candidates from 1-shot latent search and gather Z3 `sat` near-misses
            with torch.no_grad():
                xt = _pad_single(orig, max_len=enc_cfg.max_seq_len, device=device)
                z0 = backbone.encode(xt, num_loops=enc_cfg.enc_min_loops, dynamic_halt=False)[0].float()
            z_latents = optimize_latents(
                backbone,
                clif_cost_head,
                z0,
                gd_steps=20,
                use_cem=False,
                energy_head=energy_head,
                flow_head=clif_flow_head,
            )[:4]
            with torch.no_grad():
                c0 = clif_cost_head(z0.unsqueeze(0))[0].clamp(min=0.0)
                ct = (c0 - torch.tensor([0.7, 0.4, 0.3], device=device)).clamp(min=0.0)
            decoded = type_masked_beam_search_batch(
                decoder,
                z_latents,
                ty,
                target_costs=ct.unsqueeze(0).expand(z_latents.shape[0], -1),
                beam_size=6,
                max_steps=min(128, max(72, len(orig) + 8)),
            )
            cands = []
            seen = {tuple(orig)}
            for toks, _ in decoded:
                if tuple(toks) not in seen:
                    seen.add(tuple(toks))
                    cands.append(toks)

            clifs = verifier.clif_cost_batch(cands, trap_overflow=True)
            faster = [(t, c) for t, c in zip(cands, clifs) if c is not None and clif_cost_key(c) < orig_key]
            faster.sort(key=lambda x: clif_cost_key(x[1]))

            near_misses: List[NearMiss] = []
            already_won = False
            for t, c in faster[:12]:
                vr = verifier.verify(
                    orig,
                    t,
                    probes=16,
                    smt_prove=True,
                    trap_overflow=True,
                    param_bounds=bounds,
                    return_counterexample=True,
                )
                if vr.get("ok") and vr.get("smt_proven"):
                    already_won = True
                    break
                if vr.get("smt_status") == "sat" and vr.get("counterexample"):
                    near_misses.append(NearMiss(t, c, vr["counterexample"], classify_ce(vr["counterexample"])))

            if already_won or not near_misses:
                continue

            tot_nm_regions += 1
            tot_nms += len(near_misses)
            cres = cegis_repair_region(
                backbone,
                decoder,
                clif_cost_head,
                energy_head,
                discrete_flow,
                verifier,
                orig,
                ty,
                near_misses,
                orig_clif,
                device,
                param_bounds=bounds,
                trap_overflow=True,
            )
            tot_trap_mm += cres.trap_mismatches
            tot_val_mm += cres.val_mismatches
            tot_repaired_proven += cres.repaired_proven
            tot_repaired_wins += cres.repaired_clif_wins
            tot_cegis_ms += cres.elapsed_ms
            if cres.best_repaired_tokens:
                show = r.get("milo_fn", {}).get("name", "?")
                print(
                    f"  [CEGIS WIN] {show:24s} | cyc {orig_clif['clif_cycles']}->{cres.best_repaired_clif['clif_cycles']} "
                    f"| bytes {orig_clif['native_bytes']}->{cres.best_repaired_clif['native_bytes']} "
                    f"| br {orig_clif['clif_branches']}->{cres.best_repaired_clif['clif_branches']} ({cres.elapsed_ms:.0f} ms)"
                )

    print("\n=== Phase 0 Neural CEGIS Summary ===")
    print(f"Regions evaluated:          {tot_regions}")
    print(f"Regions w/ Z3-sat near-miss:{tot_nm_regions} ({tot_nms} near-misses: trap={tot_trap_mm}, val={tot_val_mm})")
    print(f"CEGIS repaired -> Z3 unsat: {tot_repaired_proven} (strict Cranelift wins: {tot_repaired_wins})")
    if tot_nm_regions > 0:
        print(f"Avg CEGIS repair latency:   {tot_cegis_ms / tot_nm_regions:.1f} ms / near-miss region")


if __name__ == "__main__":
    main()
