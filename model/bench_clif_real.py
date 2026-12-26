"""Phase 1 A/B Benchmark: Real Cranelift 0.139 `clif_cycles` + `clif_branches` + `native_bytes`
on real Milo `programs_v4.json` hot regions under 100% Z3 `--trap-overflow` (+ `proven_ranges`).

Compares head-to-head in REAL compiled x86-64 Cranelift 0.139 metrics (no `inet-runtime` illusions!):
  1. `egg(Extended)` + Z3
  2. `v4_inet`       (previous v4: inet-steps CostHead + inet selection, scored in real clif_cycles)
  3. `v4_clif`       (Phase 1: Cranelift-aligned CostHead + FlowHead + exact clif_cycles selection)
  4. `hybrid_clif`   (Phase 1 Hybrid: `v4_clif` <-> `egg(Extended)` ranked strictly by real clif_cycles)
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from collections import defaultdict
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
from model.discrete_flow import DiscreteASTFlow
from model.superopt import clif_cost_key, superoptimize_program
from model.verifier_client import VerifierClient


def _normalize_bounds(raw_bounds) -> Optional[List[Optional[Tuple[int, int]]]]:
    if not raw_bounds or not isinstance(raw_bounds, list):
        return None
    out: List[Optional[Tuple[int, int]]] = []
    any_bound = False
    for b in raw_bounds:
        if isinstance(b, (list, tuple)) and len(b) == 2 and b[0] is not None and b[1] is not None:
            out.append((int(b[0]), int(b[1])))
            any_bound = True
        else:
            out.append(None)
    return out if any_bound else None


def main() -> None:
    parser = argparse.ArgumentParser(description="Real Cranelift 0.139 A/B benchmark on real Milo regions")
    parser.add_argument("--programs-json", type=str, default="data/milo_programs_v4.json")
    parser.add_argument("--jepa-ckpt", type=str, default="checkpoints/v4/jepa_v4.pt")
    parser.add_argument("--dec-ckpt", type=str, default="checkpoints/v4/decoder_v4.pt")
    parser.add_argument("--aux-ckpt", type=str, default="checkpoints/v4/aux_heads_v4.pt")
    parser.add_argument("--clif-heads-ckpt", type=str, default="checkpoints/v4/clif_heads_v4.pt")
    parser.add_argument("--limit", type=int, default=150)
    parser.add_argument("--use-proven-ranges", action="store_true", default=True)
    parser.add_argument("--out", type=str, default="runs/milo_clif_phase1_ab.json")
    args = parser.parse_args()

    raw = json.loads(Path(args.programs_json).read_text())
    regions = [r for r in raw if r.get("core_tokens") and r.get("type_tokens") and int(r.get("runs", 0)) > 0]
    regions.sort(key=lambda r: (-int(r.get("runs", 0)), len(r["core_tokens"])))
    if args.limit > 0:
        regions = regions[: args.limit]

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

    cost_head = CostHead(dec_cfg.d_model, hidden=dec_cfg.d_model, cost_dims=dec_cfg.cost_dims).to(device).eval()
    cost_head.load_state_dict(dec_ckpt["cost_head_state_dict"])

    energy_head = EquivEnergyHead(enc_cfg.d_model, hidden=enc_cfg.d_model).to(device).eval()
    energy_head.load_state_dict(dec_ckpt["energy_head_state_dict"])

    flow_head = LatentFlowHead(enc_cfg.d_model, hidden=enc_cfg.d_model * 2, cost_dims=dec_cfg.cost_dims).to(device).eval()
    flow_head.load_state_dict(dec_ckpt["flow_head_state_dict"])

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

    print(
        f"[clif-ab] Evaluating {len(regions)} hot real Milo regions "
        f"(total runs={sum(int(r.get('runs', 0)) for r in regions):,}) "
        f"in REAL Cranelift 0.139 clif_cycles + Z3 --trap-overflow...",
        flush=True,
    )

    rows = []
    t_start = time.perf_counter()

    with VerifierClient() as verifier:
        for idx, r in enumerate(regions):
            orig = [int(t) for t in r["core_tokens"]]
            ty = [int(t) for t in r["type_tokens"]]
            runs = int(r.get("runs", 0))
            p_bounds = _normalize_bounds(r.get("proven_ranges")) if args.use_proven_ranges else None
            max_toks = min(128, max(84, len(orig) + 8))

            orig_info = verifier.cost(orig, probes=16, trap_overflow=True)
            orig_clif = orig_info.get("clif")
            if not orig_clif:
                continue
            label_show = (r.get("milo_fn", {}) or {}).get("name", "") or orig_info.get("pretty", "")

            def verify_clif(cand_toks: List[int]) -> Optional[Tuple[Dict[str, int], List[int]]]:
                if cand_toks == orig:
                    return None
                ver = verifier.verify(
                    orig,
                    cand_toks,
                    probes=16,
                    smt_prove=True,
                    smt_timeout_ms=1500,
                    trap_overflow=True,
                    param_bounds=p_bounds,
                )
                if ver.get("ok") and ver.get("smt_proven") and ver.get("cand_clif"):
                    return ver["cand_clif"], cand_toks
                return None

            # 1. egg(Extended) evaluated in REAL Cranelift 0.139 clif_cycles
            egg_best = (orig_clif, orig)
            ee_raw = verifier.egg_baseline(orig, extended=True, probes=16, max_tokens=max_toks)
            if "result" in ee_raw:
                vc = verify_clif(ee_raw["result"]["best_expr_tokens"])
                if vc is not None and clif_cost_key(vc[0]) < clif_cost_key(egg_best[0]):
                    egg_best = vc

            # 2. Old v4 (`cost_metric="inet"` with old CostHead/FlowHead), evaluated in REAL clif_cycles!
            v4_inet_best = (orig_clif, orig)
            try:
                ji = superoptimize_program(
                    backbone,
                    decoder,
                    cost_head,
                    verifier,
                    orig,
                    ty,
                    device,
                    beam_size=10,
                    probes=16,
                    max_decode_steps=max_toks,
                    smt_prove=True,
                    trap_overflow=True,
                    energy_head=energy_head,
                    flow_head=flow_head,
                    discrete_flow=discrete_flow,
                    cost_metric="inet",
                    max_perf=True,
                    param_bounds=p_bounds,
                )
                if ji.best_tokens != orig:
                    ci = verifier.cost(ji.best_tokens, probes=4, trap_overflow=True).get("clif")
                    if ci and clif_cost_key(ci) < clif_cost_key(v4_inet_best[0]):
                        v4_inet_best = (ci, ji.best_tokens)
            except Exception:
                pass

            # 3. Phase 1 v4_clif (`cost_metric="clif"` + Cranelift CostHead & FlowHead + exact clif ranking)
            v4_clif_best = (orig_clif, orig)
            proven_count = 0
            try:
                jc = superoptimize_program(
                    backbone,
                    decoder,
                    cost_head,
                    verifier,
                    orig,
                    ty,
                    device,
                    beam_size=10,
                    probes=16,
                    max_decode_steps=max_toks,
                    smt_prove=True,
                    trap_overflow=True,
                    energy_head=energy_head,
                    flow_head=flow_head,
                    discrete_flow=discrete_flow,
                    clif_cost_head=clif_cost_head,
                    clif_flow_head=clif_flow_head,
                    cost_metric="clif",
                    max_perf=True,
                    param_bounds=p_bounds,
                )
                proven_count = len(jc.proven_clif_candidates or [])
                if jc.best_tokens != orig:
                    cc = verifier.cost(jc.best_tokens, probes=4, trap_overflow=True).get("clif")
                    if cc and clif_cost_key(cc) < clif_cost_key(v4_clif_best[0]):
                        v4_clif_best = (cc, jc.best_tokens)
            except Exception:
                pass

            # 4. Phase 1 Hybrid (`v4_clif` <-> `egg(Extended)` strictly by real Cranelift cost)
            hyb_best = min([egg_best, v4_clif_best], key=lambda x: clif_cost_key(x[0]))
            if egg_best[1] != orig:
                try:
                    j2 = superoptimize_program(
                        backbone,
                        decoder,
                        cost_head,
                        verifier,
                        egg_best[1],
                        ty,
                        device,
                        beam_size=8,
                        probes=16,
                        max_decode_steps=max_toks,
                        smt_prove=True,
                        trap_overflow=True,
                        energy_head=energy_head,
                        flow_head=flow_head,
                        discrete_flow=discrete_flow,
                        clif_cost_head=clif_cost_head,
                        clif_flow_head=clif_flow_head,
                        cost_metric="clif",
                        max_perf=True,
                        rounds=1,
                        param_bounds=p_bounds,
                    )
                    vc = verify_clif(j2.best_tokens)
                    if vc is not None and clif_cost_key(vc[0]) < clif_cost_key(hyb_best[0]):
                        hyb_best = vc
                except Exception:
                    pass

            rows.append(
                {
                    "show": label_show,
                    "programs": r.get("programs", []),
                    "runs": runs,
                    "orig_clif": orig_clif,
                    "egg_clif": egg_best[0],
                    "v4_inet_clif": v4_inet_best[0],
                    "v4_clif_clif": v4_clif_best[0],
                    "hyb_clif": hyb_best[0],
                    "proven_cands": proven_count,
                    "clif_beats_inet": clif_cost_key(v4_clif_best[0]) < clif_cost_key(v4_inet_best[0]),
                    "inet_beats_clif": clif_cost_key(v4_inet_best[0]) < clif_cost_key(v4_clif_best[0]),
                    "hyb_beats_egg": clif_cost_key(hyb_best[0]) < clif_cost_key(egg_best[0]),
                    "best_tokens": hyb_best[1] if clif_cost_key(hyb_best[0]) < clif_cost_key(orig_clif) else None,
                }
            )
            if (idx + 1) % 25 == 0 or (idx + 1) == len(regions):
                print(f"  [{idx + 1}/{len(regions)}] elapsed={time.perf_counter() - t_start:.1f}s", flush=True)

    def summarize(field: str, label: str) -> Dict:
        imp_cyc = [x for x in rows if x[field]["clif_cycles"] < x["orig_clif"]["clif_cycles"]]
        imp_key = [x for x in rows if clif_cost_key(x[field]) < clif_cost_key(x["orig_clif"])]
        tot_c0 = sum(x["orig_clif"]["clif_cycles"] for x in rows)
        tot_c1 = sum(x[field]["clif_cycles"] for x in rows)
        w_c0 = sum(x["orig_clif"]["clif_cycles"] * x["runs"] for x in rows)
        w_c1 = sum(x[field]["clif_cycles"] * x["runs"] for x in rows)
        tot_b0 = sum(x["orig_clif"]["native_bytes"] for x in rows)
        tot_b1 = sum(x[field]["native_bytes"] for x in rows)
        br_saved = sum(x["orig_clif"]["clif_branches"] - x[field]["clif_branches"] for x in rows)
        return {
            "method": label,
            "strict_cyc_wins": len(imp_cyc),
            "clif_key_wins": len(imp_key),
            "unwtd_cyc_red_pct": round(100.0 * (tot_c0 - tot_c1) / max(tot_c0, 1), 2),
            "dyn_cyc_red_pct": round(100.0 * (w_c0 - w_c1) / max(w_c0, 1), 2),
            "dyn_cyc_saved": int(w_c0 - w_c1),
            "native_bytes_red_pct": round(100.0 * (tot_b0 - tot_b1) / max(tot_b0, 1), 2),
            "branches_removed": int(br_saved),
        }

    summary = [
        summarize("egg_clif", "egg(Extended)"),
        summarize("v4_inet_clif", "v4 (old inet)"),
        summarize("v4_clif_clif", "v4 Phase1 (clif)"),
        summarize("hyb_clif", "Hybrid Phase1"),
    ]

    print("\n=== REAL CRANELIFT 0.139 A/B BENCHMARK (100% Z3 --trap-overflow + proven_ranges) ===")
    print(f"Evaluated {len(rows)} hot Milo regions ({sum(x['runs'] for x in rows):,} dynamic runs)")
    print(
        f"{'Method':<18} | {'CycWins':>7} | {'KeyWins':>7} | {'UnwtdCyc%':>9} | "
        f"{'DynCyc%':>8} | {'DynCycSaved':>13} | {'Bytes%':>7} | {'BrRem':>5}"
    )
    print("-" * 92)
    for s in summary:
        print(
            f"{s['method']:<18} | {s['strict_cyc_wins']:>7} | {s['clif_key_wins']:>7} | "
            f"-{s['unwtd_cyc_red_pct']:>7.2f}% | -{s['dyn_cyc_red_pct']:>6.2f}% | "
            f"{s['dyn_cyc_saved']:>13,} | -{s['native_bytes_red_pct']:>5.2f}% | {s['branches_removed']:>5}"
        )

    c_beats_i = sum(1 for x in rows if x["clif_beats_inet"])
    i_beats_c = sum(1 for x in rows if x["inet_beats_clif"])
    h_beats_e = sum(1 for x in rows if x["hyb_beats_egg"])
    print(f"\nHead-to-head (real Cranelift cost): Phase1_clif > old_inet: {c_beats_i} | old_inet > Phase1_clif: {i_beats_c} | Hybrid > egg(Ext): {h_beats_e}/{len(rows)}")

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(
        json.dumps(
            {
                "num_regions": len(rows),
                "summary": summary,
                "head_to_head": {
                    "phase1_clif_beats_old_inet": c_beats_i,
                    "old_inet_beats_phase1_clif": i_beats_c,
                    "hybrid_beats_egg_ext": h_beats_e,
                },
                "rows": rows,
            },
            indent=2,
        )
    )
    print(f"Saved -> {out_p}")


if __name__ == "__main__":
    main()
