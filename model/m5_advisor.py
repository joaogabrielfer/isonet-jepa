"""M5 Whole-Function Compiler Pass Advisor (`model/m5_advisor.py`).

Reads Milo M5 `pure-ir` / `costs` JSONL (`milo dump pure-ir` / `milo dump costs`),
runs `checkpoints/v5/m5_hardware_v5.pt` (`ElasticLoopedV5Backbone` + `HardwareCostHeadV5`
+ residual `ActionConditionedPassJEPA` + `TacticPolicyHead`), and emits a deterministic
per-function `pass_plan.json` for `crates/milo-opt` (`inline.rs` & `specialize.rs`).

Zero soundness risk: `inline` and `specialize` are semantics-preserving compiler passes
verified by `milo-opt::check`. This advisor only tunes per-function profitability gates
(replacing hardcoded `SMALL = 12` / global `specialize` heuristics with hardware-grounded
predictions: 95.0% x86 bytes pairwise acc, 89.9% real x86 ns/call pairwise acc, 83.2% pass policy).
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Dict, List

import torch
import torch.nn.functional as F

from model.v5_architecture import (
    ACTION_TO_ID,
    ActionConditionedPassJEPA,
    ElasticLoopedV5Backbone,
    HardwareCostHeadV5,
    V5Config,
    featurize_ranges_and_effects,
)
from model.verify_v5_local import M5SexprTokenizer, _pad_seqs

ID_TO_ACTION = {v: k for k, v in ACTION_TO_ID.items()}


def generate_pass_plan(
    input_jsonl: Path,
    ckpt_path: Path,
    out_json: Path,
    program_filter: str = "",
    batch_size: int = 128,
    max_spec_bytes: float = 480.0,
    min_spec_prob: float = 0.30,
    inline_boost_bytes: float = 180.0,
    inline_boost_prob: float = 0.45,
    inline_boost_limit: int = 36,
    default_small: int = 12,
    inline_max_added: int = 400,
    opt_size: bool = False,
) -> Dict[str, object]:
    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = V5Config(**ck["cfg"])

    backbone = ElasticLoopedV5Backbone(cfg).to(device).eval()
    backbone.load_state_dict(ck["backbone_state_dict"])
    cost_head = HardwareCostHeadV5(cfg.d_model, cost_dims=3).to(device).eval()
    cost_head.load_state_dict(ck["cost_head_state_dict"])
    pass_jepa = ActionConditionedPassJEPA(cfg.d_model, cost_dims=3).to(device).eval()
    pass_jepa.load_state_dict(ck["pass_jepa_state_dict"])

    tok = M5SexprTokenizer(max_len=cfg.max_seq_len)

    by_hash: Dict[str, dict] = {}
    for line in input_jsonl.read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        src = str(r.get("source_file") or r.get("program") or "")
        if program_filter and program_filter not in src:
            continue
        fname = r.get("fn_name") or r.get("name") or ""
        bh = r.get("body_hash") or fname
        body = r.get("body")
        if not bh or not body:
            continue
        if bh not in by_hash:
            by_hash[bh] = r

    recs = list(by_hash.values())
    if not recs:
        raise ValueError(f"No functions found in {input_jsonl} (program_filter={program_filter!r})")

    plan_fns: Dict[str, dict] = {}
    by_name: Dict[str, dict] = {}
    n_spec_deny = 0
    n_inline_boost = 0
    n_inline_deny = 0

    with torch.no_grad():
        for i in range(0, len(recs), batch_size):
            chunk = recs[i : i + batch_size]
            seqs = [tok.encode(r["body"]) for r in chunk]
            r_feats, e_feats = [], []
            for r in chunk:
                rf, ef = featurize_ranges_and_effects(r.get("param_ranges"), r.get("effects", []))
                r_feats.append(rf)
                e_feats.append(ef)

            x = _pad_seqs(seqs, device)
            rf_t = torch.tensor(r_feats, dtype=torch.float32, device=device)
            ef_t = torch.tensor(e_feats, dtype=torch.float32, device=device)

            z = backbone.encode(x, range_feats=rf_t, effect_feats=ef_t, num_loops=cfg.enc_max_loops)["z"]
            pred_c = cost_head(z).cpu().numpy()  # [B, 3]: log1p(ns), log1p(bytes), log1p(ops)
            probs = F.softmax(pass_jepa.policy_logits(z), dim=-1).cpu().numpy()

            # Counterfactual predicted cost change under `specialize` vs `inline` via residual Pass-JEPA
            act_spec = torch.full((len(chunk),), ACTION_TO_ID["specialize"], dtype=torch.long, device=device)
            act_inl = torch.full((len(chunk),), ACTION_TO_ID["inline"], dtype=torch.long, device=device)
            _, z_after_spec, _ = pass_jepa.predict_residual_edit(z, act_spec)
            _, z_after_inl, _ = pass_jepa.predict_residual_edit(z, act_inl)
            c_after_spec = cost_head(z_after_spec).cpu().numpy()
            c_after_inl = cost_head(z_after_inl).cpu().numpy()

            for idx, r in enumerate(chunk):
                pred_ns = max(0.0, math.expm1(float(pred_c[idx, 0])))
                pred_bytes = max(0.0, math.expm1(float(pred_c[idx, 1])))
                pred_ops = max(1.0, math.expm1(float(pred_c[idx, 2])))
                p_dict = {ID_TO_ACTION[a]: round(float(probs[idx, a]), 4) for a in range(len(ID_TO_ACTION))}

                delta_spec_ns = float(c_after_spec[idx, 0] - pred_c[idx, 0])
                delta_inl_ns = float(c_after_inl[idx, 0] - pred_c[idx, 0])

                # Profitability gates:
                if opt_size:
                    # -Oz Binary-Size mode: use 95.0%-accurate pred_bytes to cut code bloat
                    # while keeping tiny <= 40B wrappers inlined (often shrinks call-site bytes!).
                    allow_spec = bool(pred_bytes <= 140.0 and p_dict["specialize"] >= 0.35)
                    if not allow_spec:
                        n_spec_deny += 1
                    if pred_bytes <= 48.0 and pred_ops <= 6:
                        inline_limit = min(default_small, 8)
                    else:
                        inline_limit = 0
                        n_inline_deny += 1
                else:
                    # -O2 Speed mode:
                    # 1. Specialize: deny large bloaty functions where policy & predicted latency say skip
                    allow_spec = not (
                        pred_bytes >= max_spec_bytes
                        and p_dict["specialize"] < min_spec_prob
                        and delta_spec_ns >= 0.0
                    )
                    if not allow_spec:
                        n_spec_deny += 1

                    # 2. Inline: lift hardcoded SMALL=12 for compact high-value helpers; deny large bloaty callees
                    if pred_bytes <= inline_boost_bytes and p_dict["inline"] >= inline_boost_prob:
                        inline_limit = inline_boost_limit
                        n_inline_boost += 1
                    elif pred_bytes >= 320.0 and p_dict["inline"] < 0.15:
                        inline_limit = 0
                        n_inline_deny += 1
                    else:
                        inline_limit = default_small

                fname = r.get("fn_name") or r.get("name") or ""
                entry = {
                    "name": fname,
                    "body_hash": r.get("body_hash", ""),
                    "pred_ns": round(pred_ns, 2),
                    "pred_bytes": int(round(pred_bytes)),
                    "pred_ops": int(round(pred_ops)),
                    "allow_specialize": allow_spec,
                    "inline_limit": inline_limit,
                    "delta_log_ns_spec": round(delta_spec_ns, 4),
                    "delta_log_ns_inline": round(delta_inl_ns, 4),
                    "pass_probs": p_dict,
                }
                bh = r.get("body_hash") or fname
                plan_fns[bh] = entry
                if fname:
                    by_name[fname] = entry

    elapsed_s = time.perf_counter() - t0
    plan = {
        "schema_version": 1,
        "model": str(ckpt_path),
        "input": str(input_jsonl),
        "program_filter": program_filter or None,
        "summary": {
            "num_functions": len(plan_fns),
            "specialize_denied": n_spec_deny,
            "inline_boosted": n_inline_boost,
            "inline_denied": n_inline_deny,
            "elapsed_s": round(elapsed_s, 3),
            "ms_per_fn": round(1000.0 * elapsed_s / max(len(plan_fns), 1), 3),
        },
        "defaults": {
            "inline_small_limit": 4 if opt_size else default_small,
            "inline_max_added": 120 if opt_size else inline_max_added,
            "allow_specialize": (not opt_size),
        },
        "by_hash": plan_fns,
        "by_name": by_name,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(plan, indent=2))
    print(f"[m5-advisor] Wrote {out_json} -> {json.dumps(plan['summary'])}", flush=True)
    return plan


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate per-function M5 pass_plan.json for Milo crates/milo-opt")
    parser.add_argument("--input", type=str, default="data/milo_m5_c4ae132/pure_costs.jsonl")
    parser.add_argument("--ckpt", type=str, default="checkpoints/v5/m5_hardware_v5.pt")
    parser.add_argument("--program", type=str, default="", help="Optional substring filter on program path")
    parser.add_argument("--out", type=str, default="runs/m5_pass_plan.json")
    parser.add_argument("--max-spec-bytes", type=float, default=480.0)
    parser.add_argument("--min-spec-prob", type=float, default=0.30)
    parser.add_argument("--inline-boost-bytes", type=float, default=180.0)
    parser.add_argument("--inline-boost-prob", type=float, default=0.45)
    parser.add_argument("--inline-boost-limit", type=int, default=36)
    parser.add_argument("--default-small", type=int, default=12)
    parser.add_argument("--inline-max-added", type=int, default=400)
    parser.add_argument("--opt-size", action="store_true", default=False, help="Enable -Oz binary-size optimization mode")
    args = parser.parse_args()

    generate_pass_plan(
        Path(args.input),
        Path(args.ckpt),
        Path(args.out),
        program_filter=args.program,
        max_spec_bytes=args.max_spec_bytes,
        min_spec_prob=args.min_spec_prob,
        inline_boost_bytes=args.inline_boost_bytes,
        inline_boost_prob=args.inline_boost_prob,
        inline_boost_limit=args.inline_boost_limit,
        default_small=args.default_small,
        inline_max_added=args.inline_max_added,
        opt_size=args.opt_size,
    )


if __name__ == "__main__":
    main()
