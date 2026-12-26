"""Benchmark max pre-retraining superoptimizer performance on REAL harvested Milo regions
(from `milo/superopt/data/programs.json`) under Cranelift cost + 100% Z3 `--trap-overflow`.

Compares on the exact same real Milo programs (both unweighted and weighted by real dynamic `runs`):
  1. egg(Core) + Z3 (--trap-overflow)
  2. egg(Extended) + Z3 (--trap-overflow)
  3. JEPA v3 Base (no aux heads, single-round, beam=6 — what Milo ran before)
  4. JEPA v3 Max  (Flow + Energy + Multi-Loop T={dyn,8,12} + Multi-Round + beam=10)
  5. Hybrid Max   (JEPA v3 Max <-> egg(Extended) + Z3 --trap-overflow)
"""

from __future__ import annotations

import argparse
import gzip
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
from model.superopt import superoptimize_program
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
    parser = argparse.ArgumentParser(description="Real Milo regions Cranelift max-perf benchmark")
    parser.add_argument(
        "--programs-json",
        type=str,
        default="data/milo_programs_v4.json",
    )
    parser.add_argument("--jepa-ckpt", type=str, default="checkpoints/v4/jepa_v4.pt")
    parser.add_argument("--dec-ckpt", type=str, default="checkpoints/v4/decoder_v4.pt")
    parser.add_argument("--aux-ckpt", type=str, default="checkpoints/v4/aux_heads_v4.pt")
    parser.add_argument("--only-hot", action="store_true", help="Only evaluate regions with runs > 0")
    parser.add_argument("--only-v4-ops", action="store_true", help="Only evaluate regions using v4 tokens (>= 108)")
    parser.add_argument("--use-proven-ranges", action="store_true", help="Pass static proven_ranges as param_bounds to Z3")
    parser.add_argument("--guided-egraph", action="store_true", help="Enable Omelette/EqiForge ML-guided e-graph seeds")
    parser.add_argument("--prefer-dec-aux", action="store_true", help="Prefer Energy/Flow heads from decoder ckpt when present")
    parser.add_argument("--limit", type=int, default=0, help="0 = all matching regions")
    parser.add_argument("--out", type=str, default="runs/milo_real_cranelift_max.json")
    parser.add_argument("--ledger", type=str, default="data/selfplay_ledger.jsonl")
    args = parser.parse_args()

    p_path = Path(args.programs_json)
    if p_path.suffix == ".gz":
        with gzip.open(p_path, "rt", encoding="utf-8") as gz:
            raw = json.load(gz)
    else:
        raw = json.loads(p_path.read_text())
    # Keep regions with core_tokens & type_tokens; prioritize by dynamic runs desc
    regions = [r for r in raw if r.get("core_tokens") and r.get("type_tokens")]
    if args.only_hot:
        regions = [r for r in regions if r.get("runs", 0) > 0]
    if args.only_v4_ops:
        regions = [r for r in regions if any(int(t) >= 108 for t in r["core_tokens"])]
    regions.sort(key=lambda r: (-int(r.get("runs", 0)), len(r["core_tokens"])))
    if args.limit > 0:
        regions = regions[: args.limit]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    jepa_ckpt = torch.load(args.jepa_ckpt, map_location=device, weights_only=False)
    dec_ckpt = torch.load(args.dec_ckpt, map_location=device, weights_only=False)
    aux_ckpt = (
        torch.load(args.aux_ckpt, map_location=device, weights_only=False)
        if args.aux_ckpt and Path(args.aux_ckpt).exists()
        else None
    )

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

    energy_src = (
        dec_ckpt
        if (args.prefer_dec_aux and "energy_head_state_dict" in dec_ckpt)
        else (aux_ckpt if (aux_ckpt and "energy_head_state_dict" in aux_ckpt) else dec_ckpt)
    )
    flow_src = (
        dec_ckpt
        if (args.prefer_dec_aux and "flow_head_state_dict" in dec_ckpt)
        else (aux_ckpt if (aux_ckpt and "flow_head_state_dict" in aux_ckpt) else dec_ckpt)
    )

    energy_head: Optional[EquivEnergyHead] = None
    if energy_src and "energy_head_state_dict" in energy_src:
        energy_head = EquivEnergyHead(enc_cfg.d_model, hidden=enc_cfg.d_model).to(device)
        energy_head.load_state_dict(energy_src["energy_head_state_dict"])
        energy_head.eval()

    flow_head: Optional[LatentFlowHead] = None
    if flow_src and "flow_head_state_dict" in flow_src:
        flow_head = LatentFlowHead(
            enc_cfg.d_model, hidden=enc_cfg.d_model * 2, cost_dims=dec_cfg.cost_dims
        ).to(device)
        flow_head.load_state_dict(flow_src["flow_head_state_dict"])
        flow_head.eval()

    discrete_flow: Optional[DiscreteASTFlow] = None
    if aux_ckpt and "discrete_flow_state_dict" in aux_ckpt:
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
        discrete_flow.load_state_dict(aux_ckpt["discrete_flow_state_dict"])
        discrete_flow.eval()

    print(
        f"[milo-real-cranelift] Evaluating {len(regions)} real Milo regions "
        f"(total dynamic runs={sum(int(r.get('runs', 0)) for r in regions):,}, "
        f"vocab_v={dec_cfg.vocab_version}, energy={energy_head is not None}, "
        f"flow={flow_head is not None}, discrete_flow={discrete_flow is not None}, "
        f"proven_ranges={args.use_proven_ranges}, guided_egraph={args.guided_egraph}) "
        f"on {device} with Z3 --trap-overflow...",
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

            orig_info = verifier.cost(orig, probes=16)
            if "total_trace_steps" not in orig_info:
                continue
            orig_steps = int(orig_info["total_trace_steps"])
            orig_peak = int(orig_info["peak_nodes"])
            orig_dup = int(orig_info.get("dup_count", 0))
            orig_cost = (orig_steps, orig_peak, orig_dup)
            label_show = r.get("show") or (r.get("milo_fn", {}) or {}).get("name", "") or orig_info.get("pretty", "")

            def eval_proven(cand_toks: List[int]) -> Optional[Tuple[int, int, int, List[int]]]:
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
                if ver.get("ok") and ver.get("smt_proven"):
                    return (
                        int(ver["cand_steps"]),
                        int(ver["cand_peak_nodes"]),
                        int(ver.get("cand_dup_count", 0)),
                        cand_toks,
                    )
                return None

            # 1. egg(Core) + Z3 --trap-overflow
            ec_raw = verifier.egg_baseline(orig, extended=False, probes=16, max_tokens=max_toks)
            ec_best = (orig_steps, orig_peak, orig_dup, orig)
            if "result" in ec_raw:
                cand = eval_proven(ec_raw["result"]["best_expr_tokens"])
                if cand is not None and cand[:3] < ec_best[:3]:
                    ec_best = cand

            # 2. egg(Extended) + Z3 --trap-overflow
            ee_raw = verifier.egg_baseline(orig, extended=True, probes=16, max_tokens=max_toks)
            ee_best = ec_best
            if "result" in ee_raw:
                cand = eval_proven(ee_raw["result"]["best_expr_tokens"])
                if cand is not None and cand[:3] < ee_best[:3]:
                    ee_best = cand

            # 3. JEPA v3 Base (what Milo ran before: no aux heads, single-round, beam=6)
            jb_best = (orig_steps, orig_peak, orig_dup, orig)
            try:
                jb = superoptimize_program(
                    backbone,
                    decoder,
                    cost_head,
                    verifier,
                    orig,
                    ty,
                    device,
                    beam_size=6,
                    probes=16,
                    max_decode_steps=max_toks,
                    smt_prove=True,
                    trap_overflow=True,
                    max_perf=False,
                    param_bounds=p_bounds,
                )
                if (jb.best_steps, jb.best_peak_nodes, jb.best_dup_count) < jb_best[:3]:
                    jb_best = (jb.best_steps, jb.best_peak_nodes, jb.best_dup_count, jb.best_tokens)
            except Exception:
                pass

            # 4. JEPA Max (Flow + Energy + DiscreteASTFlow + Multi-Loop + Multi-Round + beam=10)
            jm_best = (orig_steps, orig_peak, orig_dup, orig)
            jm_ms = 0.0
            try:
                jm = superoptimize_program(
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
                    guided_egraph=args.guided_egraph,
                    max_perf=True,
                    param_bounds=p_bounds,
                )
                jm_ms = jm.elapsed_ms
                if (jm.best_steps, jm.best_peak_nodes, jm.best_dup_count) < jm_best[:3]:
                    jm_best = (jm.best_steps, jm.best_peak_nodes, jm.best_dup_count, jm.best_tokens)
            except Exception:
                pass

            # 5. Hybrid Max: compose best(JEPA Max, egg Ext) + JEPA Max on egg(Ext) + egg(Ext) on JEPA Max
            hyb_best = min([ee_best, jm_best], key=lambda x: x[:3])
            if ee_best[3] != orig:
                try:
                    j_after_e = superoptimize_program(
                        backbone,
                        decoder,
                        cost_head,
                        verifier,
                        ee_best[3],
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
                        guided_egraph=args.guided_egraph,
                        max_perf=True,
                        rounds=1,
                        param_bounds=p_bounds,
                    )
                    cand = eval_proven(j_after_e.best_tokens)
                    if cand is not None and cand[:3] < hyb_best[:3]:
                        hyb_best = cand
                except Exception:
                    pass
            if jm_best[3] != orig:
                e_after_j = verifier.egg_baseline(
                    jm_best[3], extended=True, probes=16, max_tokens=max_toks
                )
                if "result" in e_after_j:
                    cand = eval_proven(e_after_j["result"]["best_expr_tokens"])
                    if cand is not None and cand[:3] < hyb_best[:3]:
                        hyb_best = cand

            rows.append(
                {
                    "show": label_show,
                    "programs": r.get("programs", []),
                    "runs": runs,
                    "has_v4_ops": any(t >= 108 for t in orig),
                    "used_bounds": p_bounds is not None,
                    "tok_len": len(orig),
                    "orig_steps": orig_steps,
                    "orig_peak": orig_peak,
                    "orig_dup": orig_dup,
                    "egg_core_steps": ec_best[0],
                    "egg_ext_steps": ee_best[0],
                    "jepa_base_steps": jb_best[0],
                    "jepa_max_steps": jm_best[0],
                    "hybrid_max_steps": hyb_best[0],
                    "hybrid_max_peak": hyb_best[1],
                    "hybrid_max_dup": hyb_best[2],
                    "jepa_max_ms": round(jm_ms, 1),
                    "hybrid_beats_egg_ext": hyb_best[0] < ee_best[0],
                    "jepa_max_beats_base": jm_best[0] < jb_best[0],
                    "best_tokens": hyb_best[3] if hyb_best[0] < orig_steps else None,
                }
            )

            # Log new Z3-proven wins that beat egg_ext to selfplay ledger
            if hyb_best[0] < ee_best[0] and args.ledger:
                lp = Path(args.ledger)
                lp.parent.mkdir(parents=True, exist_ok=True)
                with lp.open("a") as lf:
                    lf.write(
                        json.dumps(
                            {
                                "source": "milo_real_programs",
                                "programs": r.get("programs", []),
                                "runs": runs,
                                "type_tokens": ty,
                                "orig_tokens": orig,
                                "opt_tokens": hyb_best[3],
                                "orig_steps": orig_steps,
                                "opt_steps": hyb_best[0],
                                "beats_egg_ext": True,
                                "trap_overflow": True,
                                "used_bounds": p_bounds is not None,
                                "show": label_show,
                            }
                        )
                        + "\n"
                    )

            if (idx + 1) % 25 == 0 or (idx + 1) == len(regions):
                elapsed = time.perf_counter() - t_start
                print(f"  [{idx + 1}/{len(regions)}] elapsed={elapsed:.1f}s", flush=True)

    def agg(key: str) -> Dict:
        imp = [x for x in rows if x[key] < x["orig_steps"]]
        tot_orig = sum(x["orig_steps"] for x in rows)
        tot_opt = sum(x[key] for x in rows)
        w_orig = sum(x["orig_steps"] * x["runs"] for x in rows)
        w_opt = sum(x[key] * x["runs"] for x in rows)
        imp_reds = [100.0 * (x["orig_steps"] - x[key]) / max(x["orig_steps"], 1) for x in imp]
        return {
            "method": key.replace("_steps", ""),
            "improved_regions": len(imp),
            "improved_pct": round(100.0 * len(imp) / max(len(rows), 1), 2),
            "unweighted_step_red_pct": round(100.0 * (tot_orig - tot_opt) / max(tot_orig, 1), 2),
            "weighted_dyn_step_red_pct": round(100.0 * (w_orig - w_opt) / max(w_orig, 1), 2),
            "avg_red_when_improved_pct": round(statistics.mean(imp_reds), 2) if imp_reds else 0.0,
        }

    summary = [
        agg("egg_core_steps"),
        agg("egg_ext_steps"),
        agg("jepa_base_steps"),
        agg("jepa_max_steps"),
        agg("hybrid_max_steps"),
    ]

    print("\n=== REAL MILO PROGRAMS — CRANELIFT COST + 100% Z3 --trap-overflow ===")
    print(f"Evaluated {len(rows)} regions ({sum(x['runs'] for x in rows):,} total dynamic executions)")
    print(
        f"{'Method':<14} | {'Improved':>12} | {'Unwtd Step%':>11} | {'Dyn-Run Step%':>13} | {'Avg When Imp':>12}"
    )
    print("-" * 74)
    for s in summary:
        print(
            f"{s['method']:<14} | {s['improved_regions']:>4}/{len(rows):<3} ({s['improved_pct']:>4.1f}%) | "
            f"-{s['unweighted_step_red_pct']:>9.2f}% | -{s['weighted_dyn_step_red_pct']:>11.2f}% | "
            f"-{s['avg_red_when_improved_pct']:>10.2f}%"
        )

    # Per-program breakdown (weighted by dynamic runs)
    by_prog = defaultdict(list)
    for x in rows:
        for pr in x["programs"]:
            if pr.startswith("programs/"):
                by_prog[pr].append(x)

    print("\n=== PER-PROGRAM DYNAMIC-RUN-WEIGHTED CRANELIFT STEP REDUCTION ===")
    print(f"{'Program':<26} | {'Regs':>4} | {'eggExt':>8} | {'JEPABase':>8} | {'JEPAMax':>8} | {'HybridMax':>9}")
    print("-" * 78)
    per_prog_out = {}
    for pr, items in sorted(by_prog.items()):
        w0 = sum(x["orig_steps"] * x["runs"] for x in items)
        if w0 == 0:
            continue
        def wred(k: str) -> float:
            return 100.0 * (w0 - sum(x[k] * x["runs"] for x in items)) / w0
        per_prog_out[pr] = {
            "regions": len(items),
            "egg_ext": round(wred("egg_ext_steps"), 2),
            "jepa_base": round(wred("jepa_base_steps"), 2),
            "jepa_max": round(wred("jepa_max_steps"), 2),
            "hybrid_max": round(wred("hybrid_max_steps"), 2),
        }
        p = per_prog_out[pr]
        print(
            f"{pr:<26} | {p['regions']:>4} | -{p['egg_ext']:>6.2f}% | -{p['jepa_base']:>6.2f}% | "
            f"-{p['jepa_max']:>6.2f}% | -{p['hybrid_max']:>7.2f}%"
        )

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(
        json.dumps(
            {
                "num_regions": len(rows),
                "total_dynamic_runs": sum(x["runs"] for x in rows),
                "summary": summary,
                "per_program": per_prog_out,
                "top_hybrid_wins_over_egg": [
                    x for x in rows if x["hybrid_beats_egg_ext"]
                ][:20],
                "rows": rows,
            },
            indent=2,
        )
    )
    print(f"\nSaved detailed results -> {out_p}")


if __name__ == "__main__":
    main()
