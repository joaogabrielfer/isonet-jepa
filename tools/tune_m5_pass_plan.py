"""MLGO Budget-Aware M5 Pass-Plan Evaluator & Guided Tuner (`tools/tune_m5_pass_plan.py`).

Uses `checkpoints/v5/m5_hardware_v5.pt` (`HardwareCostHeadV5` + `TacticPolicyHead` +
residual `ActionConditionedPassJEPA`) to rank every function in each Milo program by
predicted hardware benefit-per-byte, then evaluates clean budget-capped pass plans
(always keeping `default_small=12` to prevent I-cache bloat on large binaries like SQLite!)
and measures interleaved native x86-64 speedups with 100% stdout verification.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Tuple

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

MILO_BIN = Path("/home/joaogabriel/.t3/worktrees/milo/superopt/target/release/milo")
MILO_PROGS = Path("/home/joaogabriel/.t3/worktrees/milo/superopt/programs")

BENCHMARKS = [
    ("chess_fast", "3-chess/fast.milo", 25),
    ("chess_clear", "3-chess/main.milo", 9),
    ("json_fast", "2-json/fast.milo", 15),
    ("inflate_fast", "4-inflate/fast.milo", 9),
    ("bzip2", "6-bzip2/main.milo", 7),
    ("sqlite", "7-sqlite/main.milo", 7),
]


def _score_program_fns(
    inp: Path,
    rel: str,
    backbone: ElasticLoopedV5Backbone,
    cost_head: HardwareCostHeadV5,
    pass_jepa: ActionConditionedPassJEPA,
    tok: M5SexprTokenizer,
    cfg: V5Config,
    device: torch.device,
) -> List[dict]:
    by_hash: Dict[str, dict] = {}
    for line in inp.read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if rel not in str(r.get("source_file", "")):
            continue
        bh = r.get("body_hash") or r.get("fn_name")
        if not bh or not r.get("body"):
            continue
        if bh not in by_hash:
            by_hash[bh] = r
        else:
            # Prefer record with higher observed call count
            if (r.get("num_calls") or 0) > (by_hash[bh].get("num_calls") or 0):
                by_hash[bh] = r

    recs = list(by_hash.values())
    scored: List[dict] = []
    with torch.no_grad():
        for i in range(0, len(recs), 128):
            chunk = recs[i : i + 128]
            seqs = [tok.encode(r["body"]) for r in chunk]
            rfs, efs = [], []
            for r in chunk:
                rf, ef = featurize_ranges_and_effects(r.get("param_ranges"), r.get("effects", []))
                rfs.append(rf)
                efs.append(ef)
            x = _pad_seqs(seqs, device)
            rf_t = torch.tensor(rfs, dtype=torch.float32, device=device)
            ef_t = torch.tensor(efs, dtype=torch.float32, device=device)
            z = backbone.encode(x, range_feats=rf_t, effect_feats=ef_t, num_loops=cfg.enc_max_loops)["z"]
            pred_c = cost_head(z).cpu().numpy()
            probs = F.softmax(pass_jepa.policy_logits(z), dim=-1).cpu().numpy()

            act_inl = torch.full((len(chunk),), ACTION_TO_ID["inline"], dtype=torch.long, device=device)
            act_spec = torch.full((len(chunk),), ACTION_TO_ID["specialize"], dtype=torch.long, device=device)
            _, z_inl, _ = pass_jepa.predict_residual_edit(z, act_inl)
            _, z_spec, _ = pass_jepa.predict_residual_edit(z, act_spec)
            c_inl = cost_head(z_inl).cpu().numpy()
            c_spec = cost_head(z_spec).cpu().numpy()

            for idx, r in enumerate(chunk):
                pred_ns = max(0.0, math.expm1(float(pred_c[idx, 0])))
                pred_bytes = max(1.0, math.expm1(float(pred_c[idx, 1])))
                p_inl = float(probs[idx, ACTION_TO_ID["inline"]])
                p_spec = float(probs[idx, ACTION_TO_ID["specialize"]])
                d_inl = float(c_inl[idx, 0] - pred_c[idx, 0])
                d_spec = float(c_spec[idx, 0] - pred_c[idx, 0])
                # Hardware-grounded benefit-per-byte score (purely from IR + m5_hardware_v5, NO runtime profile needed!)
                inl_score = (p_inl + max(0.0, -d_inl)) / math.log2(pred_bytes + 16.0)
                # Plus optional PGO score when num_calls is observed
                calls = int(r.get("num_calls") or 0)
                pgo_inl_score = inl_score * math.log1p(calls + 1.0)
                scored.append(
                    {
                        "name": r.get("fn_name", ""),
                        "body_hash": r.get("body_hash", ""),
                        "pred_ns": pred_ns,
                        "pred_bytes": pred_bytes,
                        "p_inl": p_inl,
                        "p_spec": p_spec,
                        "d_inl": d_inl,
                        "d_spec": d_spec,
                        "inl_score": inl_score,
                        "pgo_inl_score": pgo_inl_score,
                        "num_calls": calls,
                    }
                )
    return scored


def _write_plan(
    path: Path,
    scored: List[dict],
    top_k_inline: int,
    inline_limit: int,
    inline_max_added: int,
    deny_cold_large_inline: bool = False,
    deny_bloat_spec_bytes: float = 1e9,
    use_pgo: bool = False,
    default_small: int = 12,
    allow_spec_default: bool = True,
) -> dict:
    key_fn = (lambda x: x["pgo_inl_score"]) if use_pgo else (lambda x: x["inl_score"])
    ranked = sorted(scored, key=key_fn, reverse=True)
    boost_hashes = {x["body_hash"] for x in ranked[:top_k_inline] if x["pred_bytes"] <= 600.0}

    by_hash: Dict[str, dict] = {}
    by_name: Dict[str, dict] = {}
    n_boost = n_deny_inl = n_deny_spec = 0
    for x in scored:
        entry = {}
        if x["body_hash"] in boost_hashes:
            entry["inline_limit"] = inline_limit
            n_boost += 1
        elif deny_cold_large_inline and x["pred_bytes"] >= 220.0 and x["p_inl"] < 0.25:
            entry["inline_limit"] = 0
            n_deny_inl += 1

        if x["pred_bytes"] >= deny_bloat_spec_bytes and x["p_spec"] < 0.35 and x["d_spec"] >= 0.0:
            entry["allow_specialize"] = False
            n_deny_spec += 1

        if entry:
            if x["body_hash"]:
                by_hash[x["body_hash"]] = entry
            if x["name"]:
                by_name[x["name"]] = entry

    plan = {
        "schema_version": 1,
        "defaults": {
            "inline_small_limit": default_small,
            "inline_max_added": inline_max_added,
            "allow_specialize": allow_spec_default,
        },
        "by_hash": by_hash,
        "by_name": by_name,
    }
    path.write_text(json.dumps(plan, indent=2))
    return {"boost": n_boost, "deny_inl": n_deny_inl, "deny_spec": n_deny_spec}


def _build(prog: Path, out_bin: Path, plan: Path | None) -> int:
    cmd = [str(MILO_BIN), "build", str(prog), "-o", str(out_bin)]
    if plan is not None:
        cmd.extend(["--pass-plan", str(plan)])
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    return out_bin.stat().st_size


def _run_once(bin_path: Path) -> Tuple[float, bytes]:
    t0 = time.perf_counter()
    p = subprocess.run([str(bin_path)], check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    return (time.perf_counter() - t0) * 1000.0, p.stdout


def main() -> None:
    parser = argparse.ArgumentParser(description="Budget-capped MLGO M5 pass-plan sweep")
    parser.add_argument("--input", type=str, default="data/milo_m5_c4ae132/pure_costs.jsonl")
    parser.add_argument("--ckpt", type=str, default="checkpoints/v5/m5_hardware_v5.pt")
    parser.add_argument("--out", type=str, default="runs/m5_pass_plan_mlgo_bench.json")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(args.ckpt, map_location=device, weights_only=False)
    cfg = V5Config(**ck["cfg"])
    backbone = ElasticLoopedV5Backbone(cfg).to(device).eval()
    backbone.load_state_dict(ck["backbone_state_dict"])
    cost_head = HardwareCostHeadV5(cfg.d_model, cost_dims=3).to(device).eval()
    cost_head.load_state_dict(ck["cost_head_state_dict"])
    pass_jepa = ActionConditionedPassJEPA(cfg.d_model, cost_dims=3).to(device).eval()
    pass_jepa.load_state_dict(ck["pass_jepa_state_dict"])
    tok = M5SexprTokenizer(max_len=cfg.max_seq_len)

    inp = Path(args.input)
    results = []

    with tempfile.TemporaryDirectory(prefix="milo_mlgo_bench_") as tmp_s:
        tmp = Path(tmp_s)
        for label, rel, rounds in BENCHMARKS:
            prog = MILO_PROGS / rel
            scored = _score_program_fns(inp, rel, backbone, cost_head, pass_jepa, tok, cfg, device)
            print(f"\n=== MLGO Budget-Capped Sweep: {label} ({len(scored)} fns, {rounds} interleaved rounds) ===", flush=True)

            configs = [
                ("baseline", None),
                # 1. Pure static MLGO (no runtime profile): top-35 highest benefit/byte fns -> inline_limit=80, default_small=12
                ("mlgo_static_top35", dict(top_k_inline=35, inline_limit=80, inline_max_added=1200, deny_cold_large_inline=False, deny_bloat_spec_bytes=512.0, use_pgo=False)),
                # 2. Pure static MLGO deep inline: top-60 -> inline_limit=140, max_added=2000, keep default_small=12
                ("mlgo_static_top60", dict(top_k_inline=60, inline_limit=140, inline_max_added=2000, deny_cold_large_inline=False, deny_bloat_spec_bytes=420.0, use_pgo=False)),
                # 3. PGO + MLGO hybrid: top-40 hot high-benefit fns -> inline_limit=120, deny cold bloat
                ("mlgo_pgo_top40", dict(top_k_inline=40, inline_limit=120, inline_max_added=2000, deny_cold_large_inline=True, deny_bloat_spec_bytes=480.0, use_pgo=True)),
                # 4. PGO + MLGO ultra-deep: top-80 hot fns -> inline_limit=200, max_added=3000
                ("mlgo_pgo_deep80", dict(top_k_inline=80, inline_limit=200, inline_max_added=3000, deny_cold_large_inline=True, deny_bloat_spec_bytes=480.0, use_pgo=True)),
                # 5. Lean I-cache mode (great for huge binaries like SQLite!): default_small=6, boost ONLY top-25 hot fns -> 64
                ("mlgo_icache_lean", dict(top_k_inline=25, inline_limit=64, inline_max_added=800, deny_cold_large_inline=True, deny_bloat_spec_bytes=360.0, use_pgo=True, default_small=6)),
            ]

            built = []
            for cname, kw in configs:
                bpath = tmp / f"{label}_{cname}"
                if kw is None:
                    sz = _build(prog, bpath, None)
                    meta = {}
                else:
                    ppath = tmp / f"{label}_{cname}.json"
                    meta = _write_plan(ppath, scored, **kw)
                    sz = _build(prog, bpath, ppath)
                built.append((cname, bpath, sz, meta))

            ref_out = None
            for cname, bpath, _, _ in built:
                _, out_b = _run_once(bpath)
                if ref_out is None:
                    ref_out = out_b
                elif out_b != ref_out:
                    raise RuntimeError(f"OUTPUT MISMATCH on {label} / {cname}!")

            times: Dict[str, List[float]] = {c[0]: [] for c in built}
            for r in range(rounds):
                order = built if (r % 2 == 0) else list(reversed(built))
                for cname, bpath, _, _ in order:
                    dt, out_b = _run_once(bpath)
                    assert out_b == ref_out
                    times[cname].append(dt)

            base_med = statistics.median(times["baseline"])
            base_min = min(times["baseline"])
            row = {"program": label, "rel": rel, "num_fns": len(scored), "rounds": rounds, "variants": {}}
            for cname, _, sz, meta in built:
                med = statistics.median(times[cname])
                mn = min(times[cname])
                g_med = 100.0 * (base_med - med) / base_med
                g_min = 100.0 * (base_min - mn) / base_min
                row["variants"][cname] = {
                    "median_ms": round(med, 2),
                    "min_ms": round(mn, 2),
                    "gain_med_pct": round(g_med, 2),
                    "gain_min_pct": round(g_min, 2),
                    "bin_bytes": sz,
                    "meta": meta,
                }
                print(
                    f"  {cname:18s} | med={med:7.2f} ms ({g_med:+6.2f}%) | "
                    f"min={mn:7.2f} ms ({g_min:+6.2f}%) | bin={sz/1024:7.1f} KiB",
                    flush=True,
                )
            results.append(row)

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(results, indent=2))
    print(f"\nSaved MLGO M5 pass-plan sweep -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
