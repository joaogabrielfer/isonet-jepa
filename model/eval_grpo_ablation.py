"""Fast leak-free ablation evaluator for GRPO RLVR checkpoints on the exact 144 held-out
hot real Milo regions from `runs/milo_clif_phase1_ab.json` (real Cranelift 0.139 metrics)."""

from __future__ import annotations

import argparse
import json
import time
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
    parser = argparse.ArgumentParser(description="Evaluate GRPO checkpoint on exact 144 held-out hot Milo regions")
    parser.add_argument("--programs-json", type=str, default="data/milo_programs_v4.json")
    parser.add_argument("--baseline-ab", type=str, default="runs/milo_clif_phase1_ab.json")
    parser.add_argument("--jepa-ckpt", type=str, default="checkpoints/v4/jepa_v4.pt")
    parser.add_argument("--dec-ckpt", type=str, required=True)
    parser.add_argument("--aux-ckpt", type=str, default="")
    parser.add_argument("--clif-heads-ckpt", type=str, default="")
    parser.add_argument("--cegis-ckpt", type=str, default="")
    parser.add_argument("--label", type=str, default="v4 Phase1+GRPO")
    parser.add_argument("--creative-search", action="store_true", help="Enable A5 trace seeds + A6 stepping-stone search")
    parser.add_argument("--limit", type=int, default=150)
    parser.add_argument("--out", type=str, required=True)
    args = parser.parse_args()

    base_ab = json.loads(Path(args.baseline_ab).read_text())
    base_rows = base_ab["rows"]

    raw = json.loads(Path(args.programs_json).read_text())
    regions = [r for r in raw if r.get("core_tokens") and r.get("type_tokens") and int(r.get("runs", 0)) > 0]
    regions.sort(key=lambda r: (-int(r.get("runs", 0)), len(r["core_tokens"])))
    regions = regions[: args.limit]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    jepa_ckpt = torch.load(args.jepa_ckpt, map_location=device, weights_only=False)
    dec_ckpt = torch.load(args.dec_ckpt, map_location=device, weights_only=False)
    aux_ckpt = torch.load(args.aux_ckpt, map_location=device, weights_only=False) if args.aux_ckpt else None
    clif_ckpt = torch.load(args.clif_heads_ckpt, map_location=device, weights_only=False) if args.clif_heads_ckpt else None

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

    if clif_ckpt is not None:
        clif_cost_head = CostHead(enc_cfg.d_model, hidden=enc_cfg.d_model, cost_dims=3).to(device).eval()
        clif_cost_head.load_state_dict(clif_ckpt["clif_cost_head_state_dict"])
        clif_flow_head = LatentFlowHead(enc_cfg.d_model, hidden=enc_cfg.d_model * 2, cost_dims=3).to(device).eval()
        clif_flow_head.load_state_dict(clif_ckpt["clif_flow_head_state_dict"])
    else:
        clif_cost_head = cost_head
        clif_flow_head = flow_head

    discrete_flow = None
    if aux_ckpt is not None and "discrete_flow_state_dict" in aux_ckpt:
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

    cegis_head = None
    cegis_norm = 22.5
    if args.cegis_ckpt:
        from model.v5_architecture import CegisRepairHead

        cg_ck = torch.load(args.cegis_ckpt, map_location=device, weights_only=False)
        cegis_head = CegisRepairHead(d_model=int(cg_ck["d_model"])).to(device).eval()
        cegis_head.load_state_dict(cg_ck["state_dict"])
        cegis_norm = float(cg_ck.get("raw_opt_norm", 22.5))

    t0 = time.perf_counter()
    rows = []
    b_idx = 0
    with VerifierClient() as verifier:
        for r in regions:
            orig = [int(t) for t in r["core_tokens"]]
            ty = [int(t) for t in r["type_tokens"]]
            runs = int(r.get("runs", 0))
            p_bounds = _normalize_bounds(r.get("proven_ranges"))
            max_toks = min(128, max(84, len(orig) + 8))

            orig_info = verifier.cost(orig, probes=16, trap_overflow=True)
            orig_clif = orig_info.get("clif")
            if not orig_clif:
                continue
            brow = base_rows[b_idx]
            b_idx += 1

            best_clif = orig_clif
            best_toks = orig
            checked = 0
            proven = 0
            try:
                res = superoptimize_program(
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
                    creative_search=args.creative_search,
                    max_perf=True,
                    param_bounds=p_bounds,
                    cegis_head=cegis_head,
                    cegis_norm=cegis_norm,
                )
                checked = res.candidates_checked
                proven = len(res.proven_clif_candidates or [])
                if res.best_tokens != orig:
                    cc = verifier.cost(res.best_tokens, probes=4, trap_overflow=True).get("clif")
                    if cc and clif_cost_key(cc) < clif_cost_key(best_clif):
                        best_clif = cc
                        best_toks = res.best_tokens
            except Exception:
                pass

            rows.append(
                {
                    "show": brow["show"],
                    "runs": runs,
                    "orig_clif": orig_clif,
                    "sft_clif": brow["v4_clif_clif"],
                    "grpo_clif": best_clif,
                    "checked": checked,
                    "proven": proven,
                    "grpo_beats_sft": clif_cost_key(best_clif) < clif_cost_key(brow["v4_clif_clif"]),
                    "sft_beats_grpo": clif_cost_key(brow["v4_clif_clif"]) < clif_cost_key(best_clif),
                    "best_tokens": best_toks if clif_cost_key(best_clif) < clif_cost_key(orig_clif) else None,
                }
            )
            if len(rows) % 36 == 0 or len(rows) == len(base_rows):
                print(f"  [{args.label}] [{len(rows)}/{len(base_rows)}] elapsed={time.perf_counter() - t0:.1f}s", flush=True)

    imp_cyc = sum(1 for x in rows if x["grpo_clif"]["clif_cycles"] < x["orig_clif"]["clif_cycles"])
    imp_key = sum(1 for x in rows if clif_cost_key(x["grpo_clif"]) < clif_cost_key(x["orig_clif"]))
    tot_c0 = sum(x["orig_clif"]["clif_cycles"] for x in rows)
    tot_c1 = sum(x["grpo_clif"]["clif_cycles"] for x in rows)
    w_c0 = sum(x["orig_clif"]["clif_cycles"] * x["runs"] for x in rows)
    w_c1 = sum(x["grpo_clif"]["clif_cycles"] * x["runs"] for x in rows)
    tot_b0 = sum(x["orig_clif"]["native_bytes"] for x in rows)
    tot_b1 = sum(x["grpo_clif"]["native_bytes"] for x in rows)
    br_rem = sum(x["orig_clif"]["clif_branches"] - x["grpo_clif"]["clif_branches"] for x in rows)
    g_gt_s = sum(1 for x in rows if x["grpo_beats_sft"])
    s_gt_g = sum(1 for x in rows if x["sft_beats_grpo"])
    avg_proven_rate = 100.0 * sum(x["proven"] for x in rows) / max(sum(x["checked"] for x in rows), 1)

    summary = {
        "label": args.label,
        "dec_ckpt": args.dec_ckpt,
        "strict_cyc_wins": imp_cyc,
        "clif_key_wins": imp_key,
        "unwtd_cyc_red_pct": round(100.0 * (tot_c0 - tot_c1) / max(tot_c0, 1), 2),
        "dyn_cyc_red_pct": round(100.0 * (w_c0 - w_c1) / max(w_c0, 1), 2),
        "dyn_cyc_saved": int(w_c0 - w_c1),
        "native_bytes_red_pct": round(100.0 * (tot_b0 - tot_b1) / max(tot_b0, 1), 2),
        "branches_removed": int(br_rem),
        "z3_pass_rate_pct": round(avg_proven_rate, 2),
        "grpo_beats_sft": g_gt_s,
        "sft_beats_grpo": s_gt_g,
    }
    print(f"\n=== [{args.label}] HELD-OUT 144 REAL MILO REGIONS (REAL CRANELIFT 0.139) ===")
    print(json.dumps(summary, indent=2))
    Path(args.out).write_text(json.dumps({"summary": summary, "rows": rows}, indent=2))


if __name__ == "__main__":
    main()
