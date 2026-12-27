"""Benchmark Milo M5 `--pass-plan` guided by `checkpoints/v5/m5_hardware_v5.pt` across all 6 big native programs.

Compiles native x86-64 binaries via `milo build` (read-only against Milo worktree),
verifies 100% identical stdout on every variant, measures binary size and interleaved
wall-clock median/min times across clean rounds to eliminate thermal/load drift.
"""

from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Tuple

from model.m5_advisor import generate_pass_plan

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


def _build_bin(prog_path: Path, out_bin: Path, pass_plan: Path | None = None) -> int:
    cmd = [str(MILO_BIN), "build", str(prog_path), "-o", str(out_bin)]
    if pass_plan is not None:
        cmd.extend(["--pass-plan", str(pass_plan)])
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    return out_bin.stat().st_size


def _run_once(bin_path: Path) -> Tuple[float, bytes]:
    t0 = time.perf_counter()
    p = subprocess.run([str(bin_path)], check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    dt_ms = (time.perf_counter() - t0) * 1000.0
    return dt_ms, p.stdout


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark Milo M5 --pass-plan variants")
    parser.add_argument("--input", type=str, default="data/milo_m5_c4ae132/pure_costs.jsonl")
    parser.add_argument("--ckpt", type=str, default="checkpoints/v5/m5_hardware_v5.pt")
    parser.add_argument("--out", type=str, default="runs/m5_pass_plan_bench.json")
    parser.add_argument(
        "--ab-callsites-oz",
        action="store_true",
        help="Run clean 4-way A/B: baseline vs fn-only vs callsite inline_calls vs safe -Oz",
    )
    args = parser.parse_args()

    inp = Path(args.input)
    ckpt = Path(args.ckpt)
    results = []

    with tempfile.TemporaryDirectory(prefix="milo_m5_plan_bench_") as tmp_s:
        tmp = Path(tmp_s)
        for label, rel, rounds in BENCHMARKS:
            prog = MILO_PROGS / rel
            print(f"\n=== Benchmarking {label} ({rel}, {rounds} interleaved rounds) ===", flush=True)

            # Variant A: Baseline (default Milo M5 heuristics)
            bin_base = tmp / f"{label}_base"
            sz_base = _build_bin(prog, bin_base, None)

            if args.ab_callsites_oz:
                plan_fn = tmp / f"{label}_plan_fn.json"
                generate_pass_plan(
                    inp, ckpt, plan_fn, program_filter=rel,
                    max_spec_bytes=480.0, min_spec_prob=0.30,
                    inline_boost_bytes=180.0, inline_boost_prob=0.45,
                    inline_boost_limit=36, default_small=12, inline_max_added=600,
                    emit_callsites=False,
                )
                bin_fn = tmp / f"{label}_fn"
                sz_fn = _build_bin(prog, bin_fn, plan_fn)

                plan_cs = tmp / f"{label}_plan_cs.json"
                generate_pass_plan(
                    inp, ckpt, plan_cs, program_filter=rel,
                    max_spec_bytes=480.0, min_spec_prob=0.30,
                    inline_boost_bytes=180.0, inline_boost_prob=0.45,
                    inline_boost_limit=36, default_small=12, inline_max_added=600,
                    emit_callsites=True,
                )
                bin_cs = tmp / f"{label}_cs"
                sz_cs = _build_bin(prog, bin_cs, plan_cs)

                plan_oz = tmp / f"{label}_plan_oz.json"
                generate_pass_plan(
                    inp, ckpt, plan_oz, program_filter=rel,
                    opt_size=True, emit_callsites=True,
                )
                bin_oz = tmp / f"{label}_oz"
                sz_oz = _build_bin(prog, bin_oz, plan_oz)

                variants = [
                    ("baseline", bin_base, sz_base),
                    ("m5_fn_only", bin_fn, sz_fn),
                    ("m5_callsites", bin_cs, sz_cs),
                    ("m5_oz_safe", bin_oz, sz_oz),
                ]
            else:
                # Variant B: Zero-shot M5 Advisor (balanced: block bloaty specialize, boost compact inline -> 36)
                plan_bal = tmp / f"{label}_plan_bal.json"
                generate_pass_plan(
                    inp, ckpt, plan_bal, program_filter=rel,
                    max_spec_bytes=480.0, min_spec_prob=0.30,
                    inline_boost_bytes=180.0, inline_boost_prob=0.45,
                    inline_boost_limit=36, default_small=12, inline_max_added=600,
                )
                bin_bal = tmp / f"{label}_bal"
                sz_bal = _build_bin(prog, bin_bal, plan_bal)

                # Variant C: Aggressive M5 Advisor (stronger inline boost -> 64, max_added=1200, tighter bloat spec filter)
                plan_agg = tmp / f"{label}_plan_agg.json"
                generate_pass_plan(
                    inp, ckpt, plan_agg, program_filter=rel,
                    max_spec_bytes=360.0, min_spec_prob=0.35,
                    inline_boost_bytes=260.0, inline_boost_prob=0.25,
                    inline_boost_limit=64, default_small=24, inline_max_added=1200,
                )
                bin_agg = tmp / f"{label}_agg"
                sz_agg = _build_bin(prog, bin_agg, plan_agg)

                # Variant D: High-inline only (keep all specialize=true, lift inline guided by m5_hardware_v5)
                plan_inl = tmp / f"{label}_plan_inl.json"
                generate_pass_plan(
                    inp, ckpt, plan_inl, program_filter=rel,
                    max_spec_bytes=1e9, min_spec_prob=0.0,
                    inline_boost_bytes=320.0, inline_boost_prob=0.20,
                    inline_boost_limit=80, default_small=20, inline_max_added=1600,
                )
                bin_inl = tmp / f"{label}_inl"
                sz_inl = _build_bin(prog, bin_inl, plan_inl)

                variants = [
                    ("baseline", bin_base, sz_base),
                    ("m5_balanced", bin_bal, sz_bal),
                    ("m5_aggressive", bin_agg, sz_agg),
                    ("m5_inline_boost", bin_inl, sz_inl),
                ]

            # Warmup + strict output equivalence check
            ref_out = None
            for vname, vbin, _ in variants:
                _, out_bytes = _run_once(vbin)
                if ref_out is None:
                    ref_out = out_bytes
                elif out_bytes != ref_out:
                    raise RuntimeError(f"OUTPUT MISMATCH on {label} variant {vname}!")

            # Interleaved timing rounds to cancel drift/thermal noise
            times: Dict[str, List[float]] = {v[0]: [] for v in variants}
            for r in range(rounds):
                order = variants if (r % 2 == 0) else list(reversed(variants))
                for vname, vbin, _ in order:
                    dt, out_b = _run_once(vbin)
                    assert out_b == ref_out
                    times[vname].append(dt)

            base_med = statistics.median(times["baseline"])
            base_min = min(times["baseline"])
            row = {"program": label, "rel": rel, "rounds": rounds, "variants": {}}
            for vname, _, vsz in variants:
                med = statistics.median(times[vname])
                mn = min(times[vname])
                gain_med = 100.0 * (base_med - med) / base_med
                gain_min = 100.0 * (base_min - mn) / base_min
                row["variants"][vname] = {
                    "median_ms": round(med, 2),
                    "min_ms": round(mn, 2),
                    "gain_med_pct": round(gain_med, 2),
                    "gain_min_pct": round(gain_min, 2),
                    "bin_bytes": vsz,
                }
                print(
                    f"  {vname:16s} | med={med:7.2f} ms ({gain_med:+6.2f}%) | "
                    f"min={mn:7.2f} ms ({gain_min:+6.2f}%) | bin={vsz/1024:6.1f} KiB",
                    flush=True,
                )
            results.append(row)

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(results, indent=2))
    print(f"\nSaved full M5 --pass-plan benchmark report -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
