"""Hardware Flamegraph & `perf` Bottleneck Profiler for Milo Native Binaries.

Measures where the non-scalar ~97% of real wall-clock runtime goes (`cycles:pp`,
`instructions`, `branch-misses`, `LLC-load-misses`) and produces:
  1. Folded stack samples (`*.folded`) compatible with `flamegraph.pl` / `inferno-flamegraph`.
  2. Ranked hot-function JSON summary (self% + inclusive% CPU + hardware counters)
     to guide **A9** (MLGO-style inlining/unboxing profitability) and **v5** IR scope.
  3. Clean A/B binary wall-clock timing with median & IQR for hardware-true DPO / CostHead labels.

Usage:
  # Check host profiler readiness (perf + perf_event_paranoid)
  .venv/bin/python tools/profile_milo.py --check

  # Profile a compiled Milo binary (collects perf stat + perf record folded stacks)
  .venv/bin/python tools/profile_milo.py --bin /path/to/chess_fast --out runs/profiles/chess_fast

  # Compare two compiled Milo binaries A vs B (e.g. baseline vs inlined/superopt)
  .venv/bin/python tools/profile_milo.py --ab-a /path/to/base --ab-b /path/to/opt --rounds 15
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import statistics
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Tuple


def check_host_readiness() -> Dict[str, object]:
    perf_path = shutil.which("perf")
    samply_path = shutil.which("samply")
    inferno_path = shutil.which("inferno-flamegraph")
    paranoid = None
    pfile = Path("/proc/sys/kernel/perf_event_paranoid")
    if pfile.exists():
        try:
            paranoid = int(pfile.read_text().strip())
        except Exception:
            paranoid = None

    ready = perf_path is not None and (paranoid is None or paranoid <= 1)
    return {
        "perf": perf_path,
        "samply": samply_path,
        "inferno_flamegraph": inferno_path,
        "perf_event_paranoid": paranoid,
        "perf_ready": ready,
    }


def fold_perf_script(script_text: str) -> Tuple[Counter, Counter, Counter]:
    """Fold `perf script` stack output into (folded_stacks, self_samples, inclusive_samples)."""
    folded: Counter = Counter()
    self_cnt: Counter = Counter()
    incl_cnt: Counter = Counter()

    cur_stack: List[str] = []

    def flush() -> None:
        if not cur_stack:
            return
        # `perf script` lists leaf first; reverse for root -> leaf flamegraph order
        frames = list(reversed(cur_stack))
        folded[";".join(frames)] += 1
        self_cnt[frames[-1]] += 1
        for fn in set(frames):
            incl_cnt[fn] += 1
        cur_stack.clear()

    for line in script_text.splitlines():
        if not line.strip():
            flush()
            continue
        if line.startswith("\t") or line.startswith("        "):
            parts = line.strip().split()
            if len(parts) >= 2:
                sym = parts[1].split("+")[0]
                if sym and sym != "[unknown]":
                    cur_stack.append(sym)
        else:
            flush()
    flush()
    return folded, self_cnt, incl_cnt


def run_perf_stat(cmd: List[str]) -> Dict[str, Optional[float]]:
    events = "cycles,instructions,branches,branch-misses,LLC-load-misses"
    proc = subprocess.run(
        ["perf", "stat", "-x,", "-e", events, "--", *cmd],
        capture_output=True,
        text=True,
    )
    counters: Dict[str, Optional[float]] = {}
    for line in proc.stderr.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 3 and parts[2]:
            val_str, _, ev = parts[0], parts[1], parts[2]
            try:
                counters[ev] = float(val_str)
            except ValueError:
                counters[ev] = None
    if counters.get("cycles") and counters.get("instructions"):
        counters["ipc"] = round(counters["instructions"] / counters["cycles"], 4)
    if counters.get("branches") and counters.get("branch-misses"):
        counters["branch_miss_pct"] = round(
            100.0 * counters["branch-misses"] / counters["branches"], 4
        )
    return counters


def profile_binary(cmd: List[str], out_prefix: Path, freq: int = 999) -> None:
    status = check_host_readiness()
    if not status["perf"]:
        print("ERROR: `perf` is not installed.", file=sys.stderr)
        print("  Arch Linux: sudo pacman -S perf", file=sys.stderr)
        print("  Ubuntu/Deb: sudo apt install linux-tools-common linux-tools-$(uname -r)", file=sys.stderr)
        sys.exit(2)
    if status["perf_event_paranoid"] is not None and int(status["perf_event_paranoid"]) > 1:
        print(
            f"WARNING: /proc/sys/kernel/perf_event_paranoid = {status['perf_event_paranoid']} (>1). "
            "Enable user-space perf with: sudo sysctl -w kernel.perf_event_paranoid=1",
            file=sys.stderr,
        )

    out_prefix.parent.mkdir(parents=True, exist_ok=True)
    perf_data = out_prefix.with_suffix(".perf.data")

    t0 = time.perf_counter()
    counters = run_perf_stat(cmd)
    stat_ms = (time.perf_counter() - t0) * 1000.0

    rec = subprocess.run(
        ["perf", "record", "-F", str(freq), "-g", "--call-graph", "dwarf", "-o", str(perf_data), "--", *cmd],
        capture_output=True,
        text=True,
    )
    if rec.returncode != 0:
        print(f"perf record failed: {rec.stderr}", file=sys.stderr)
        sys.exit(rec.returncode)

    scr = subprocess.run(
        ["perf", "script", "-i", str(perf_data)],
        capture_output=True,
        text=True,
        check=True,
    )
    folded, self_cnt, incl_cnt = fold_perf_script(scr.stdout)
    total_samples = sum(self_cnt.values()) or 1

    folded_path = out_prefix.with_suffix(".folded")
    folded_path.write_text(
        "\n".join(f"{stack} {cnt}" for stack, cnt in folded.most_common()) + "\n"
    )

    if status["inferno_flamegraph"]:
        svg_path = out_prefix.with_suffix(".svg")
        with folded_path.open("rb") as fin, svg_path.open("wb") as fout:
            subprocess.run(["inferno-flamegraph"], stdin=fin, stdout=fout, check=False)

    top_self = [
        {
            "symbol": sym,
            "self_samples": cnt,
            "self_pct": round(100.0 * cnt / total_samples, 2),
            "inclusive_pct": round(100.0 * incl_cnt[sym] / total_samples, 2),
        }
        for sym, cnt in self_cnt.most_common(30)
    ]

    summary = {
        "cmd": cmd,
        "wall_ms_stat_run": round(stat_ms, 2),
        "total_samples": total_samples,
        "counters": counters,
        "folded_path": str(folded_path),
        "top_hot_functions": top_self,
    }
    json_path = out_prefix.with_suffix(".profile.json")
    json_path.write_text(json.dumps(summary, indent=2))
    print(f"Wrote {json_path} ({total_samples} samples, folded -> {folded_path})")
    for row in top_self[:12]:
        print(
            f"  {row['self_pct']:6.2f}% self | {row['inclusive_pct']:6.2f}% incl | {row['symbol']}"
        )


def bench_ab(cmd_a: List[str], cmd_b: List[str], rounds: int = 15, warmup: int = 2) -> None:
    """Interleaved A/B wall-clock timer (cancels thermal/frequency drift) for A9 & DPO rewards."""
    for _ in range(warmup):
        subprocess.run(cmd_a, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
        subprocess.run(cmd_b, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)

    times_a: List[float] = []
    times_b: List[float] = []
    for r in range(rounds):
        order = [("a", cmd_a), ("b", cmd_b)] if r % 2 == 0 else [("b", cmd_b), ("a", cmd_a)]
        for tag, cmd in order:
            t0 = time.perf_counter()
            subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            (times_a if tag == "a" else times_b).append(dt_ms)

    med_a = statistics.median(times_a)
    med_b = statistics.median(times_b)
    pct = 100.0 * (med_a - med_b) / med_a if med_a > 0 else 0.0
    print(
        json.dumps(
            {
                "rounds": rounds,
                "median_a_ms": round(med_a, 3),
                "median_b_ms": round(med_b, 3),
                "speedup_pct": round(pct, 3),
                "min_a_ms": round(min(times_a), 3),
                "min_b_ms": round(min(times_b), 3),
            },
            indent=2,
        )
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Flamegraph & perf hardware profiler for Milo binaries")
    parser.add_argument("--check", action="store_true", help="Check perf/flamegraph host readiness")
    parser.add_argument("--bin", type=str, help="Binary path to profile")
    parser.add_argument("--bin-args", nargs="*", default=[], help="Arguments passed to --bin")
    parser.add_argument("--out", type=str, default="runs/profiles/milo_profile", help="Output path prefix")
    parser.add_argument("--freq", type=int, default=999, help="perf sampling frequency (Hz)")
    parser.add_argument("--ab-a", type=str, help="Baseline binary for interleaved A/B timing")
    parser.add_argument("--ab-b", type=str, help="Candidate binary for interleaved A/B timing")
    parser.add_argument("--rounds", type=int, default=15, help="Interleaved A/B rounds")
    args = parser.parse_args()

    if args.check:
        status = check_host_readiness()
        print(json.dumps(status, indent=2))
        if not status["perf"]:
            print("\nTo enable hardware flamegraphs on Arch Linux:")
            print("  sudo pacman -S perf && sudo sysctl -w kernel.perf_event_paranoid=1")
            print("  cargo install inferno  # optional: turns .folded into .svg flamegraphs")
        return

    if args.ab_a and args.ab_b:
        bench_ab([args.ab_a], [args.ab_b], rounds=args.rounds)
        return

    if args.bin:
        profile_binary([args.bin, *args.bin_args], Path(args.out), freq=args.freq)
        return

    parser.print_help()


if __name__ == "__main__":
    main()
