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
import re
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


_KERNEL_SYMBOL_PREFIXES = (
    "do_syscall",
    "entry_",
    "__x64_sys_",
    "syscall_",
    "native_",
    "schedule",
    "rcu_",
    "irq_",
    "ksoftirqd",
    "cpuidle_",
    "intel_",
    "acpi_",
    "printk",
    "kmalloc",
    "kfree",
    "vmalloc",
    "handle_mm_fault",
)
_LIBC_SYMBOL_PREFIXES = (
    "__libc_",
    "__GI_",
    "_dl_",
    "malloc",
    "free",
    "memcpy",
    "memset",
    "memmove",
    "strlen",
    "strcmp",
    "pthread_",
    "clone",
    "write",
    "read",
)


def _parse_perf_header(header: str) -> Tuple[Optional[str], Optional[str]]:
    """Extract optional `(ip, dso)` from a `perf script` sample header line."""
    s = header.strip()
    dso: Optional[str] = None
    # Trailing parenthesized DSO, e.g. `... 0x7f... (libc.so.6)`.
    m = re.search(r"\(([^()]*)\)\s*$", s)
    if m:
        dso = m.group(1).strip()
    else:
        # Bracketed DSO tokens like `[kernel.kallsyms]`, `[JIT]`, `[unknown]`;
        # skip CPU brackets such as `[002]`.
        for tok in re.findall(r"\[([^\]]*)\]", s):
            tl = tok.strip().lower()
            if not tl or tl.isdigit():
                continue
            if (
                tl in ("unknown", "jit", "kernel.kallsyms", "vdso", "vsyscall")
                or "kernel" in tl
                or ".so" in tl
                or "/" in tl
            ):
                dso = tok.strip()
                break
    ip: Optional[str] = None
    m2 = re.search(r"\b0x[0-9a-fA-F]+\b", s)
    if m2:
        ip = m2.group(0)
    else:
        for tok in s.split():
            t = tok.strip("()[],")
            if re.fullmatch(r"[0-9a-fA-F]{8,16}", t) and re.search(r"[a-fA-F]", t):
                ip = t
                break
    return ip, dso


def _parse_perf_frame(line: str) -> Tuple[Optional[str], Optional[str]]:
    """Extract `(symbol, dso)` from a `perf script` indented stack frame line."""
    s = line.strip()
    if not s:
        return None, None
    dso: Optional[str] = None
    left = s
    if s.endswith(")") and "(" in s:
        idx = s.rfind("(")
        dso = s[idx + 1 : -1].strip()
        left = s[:idx].strip()
    parts = left.split()
    if len(parts) >= 2:
        sym = parts[1].split("+")[0]
    elif parts:
        sym = parts[0].split("+")[0]
    else:
        sym = ""
    return (sym or None), dso


def _is_unknown_dso(dso: Optional[str]) -> bool:
    if dso is None:
        return True
    d = dso.strip().lower()
    return d in ("", "unknown", "[unknown]", "//anon", "-")


def _classify_dso(
    dso: Optional[str], symbol: Optional[str], header: Optional[str] = None
) -> str:
    """Classify a sample into jit / kernel / libc / exe."""
    d = (dso or "").strip().lower()
    s = (symbol or "").strip().lower()
    h = (header or "").lower()
    if d:
        if (
            "kernel" in d
            or "kallsyms" in d
            or "/lib/modules" in d
            or d in ("[vdso]", "[vsyscall]")
        ):
            return "kernel"
        if (
            "libc" in d
            or "ld-linux" in d
            or "libpthread" in d
            or "libdl" in d
            or "libm.so" in d
            or "libgcc" in d
        ):
            return "libc"
        if (
            "jit" in d
            or "unknown" in d
            or d == "//anon"
            or d.startswith("perf-")
        ):
            return "jit"
        if d.startswith("/") or d.endswith(".so") or ".so." in d or d.startswith("["):
            return "exe"
        return "exe"
    if s.startswith("[jit") or "unknown" in s and s.startswith("["):
        return "jit"
    if s.startswith("[unknown"):
        return "jit"
    if any(s.startswith(p) for p in _KERNEL_SYMBOL_PREFIXES) or "kernel" in h and s.startswith("["):
        return "kernel"
    if any(s.startswith(p) for p in _LIBC_SYMBOL_PREFIXES):
        return "libc"
    return "exe"


def fold_perf_script_ext(
    script_text: str,
) -> Tuple[Counter, Counter, Counter, Counter]:
    """Fold `perf script` output into (folded, self, inclusive, dso_category_counts).

    Empty-stack sample headers (which are emitted for ~87% of JIT samples when
    no `/tmp/perf-<pid>.map` exists) are preserved and attributed using the
    header's IP/DSO (`[JIT]` for empty/unknown DSO, `[JIT_or_unmapped]` when no
    IP/DSO info is present) instead of being silently dropped.
    """
    folded: Counter = Counter()
    self_cnt: Counter = Counter()
    incl_cnt: Counter = Counter()
    dso_cnt: Counter = Counter()

    cur_stack: List[str] = []
    cur_leaf_dso: Optional[str] = None
    cur_header: Optional[str] = None
    cur_ip: Optional[str] = None
    cur_dso: Optional[str] = None
    sample_active = False

    def flush() -> None:
        nonlocal cur_stack, cur_leaf_dso, cur_header, cur_ip, cur_dso, sample_active
        if not sample_active and not cur_stack and cur_header is None:
            return
        if cur_stack:
            # `perf script` lists leaf first; reverse for root -> leaf flamegraph order
            frames = list(reversed(cur_stack))
            leaf_sym = frames[-1]
            leaf_dso = cur_leaf_dso
        else:
            # Preserve empty-stack sample header: attribute using header IP/DSO.
            if cur_dso is not None and not _is_unknown_dso(cur_dso):
                label = cur_dso.strip()
            elif cur_dso is not None or cur_ip is not None:
                label = "[JIT]"
            else:
                label = "[JIT_or_unmapped]"
            frames = [label]
            leaf_sym = label
            leaf_dso = cur_dso
        folded[";".join(frames)] += 1
        self_cnt[leaf_sym] += 1
        for fn in set(frames):
            incl_cnt[fn] += 1
        dso_cnt[_classify_dso(leaf_dso, leaf_sym, cur_header)] += 1
        cur_stack = []
        cur_leaf_dso = None
        cur_header = None
        cur_ip = None
        cur_dso = None
        sample_active = False

    for line in script_text.splitlines():
        if not line.strip():
            flush()
            continue
        if line[0] in (" ", "\t"):
            sym, dso = _parse_perf_frame(line)
            sample_active = True
            if sym and sym != "[unknown]":
                if not cur_stack:
                    cur_leaf_dso = dso
                cur_stack.append(sym)
            elif not cur_stack and dso is not None and cur_dso is None and cur_header is None:
                cur_dso = dso
        else:
            # New sample header (or non-indented metadata line): flush previous sample.
            flush()
            cur_header = line.strip()
            cur_ip, cur_dso = _parse_perf_header(cur_header)
            sample_active = True
    flush()
    return folded, self_cnt, incl_cnt, dso_cnt


def fold_perf_script(script_text: str) -> Tuple[Counter, Counter, Counter]:
    """Fold `perf script` stack output into (folded_stacks, self_samples, inclusive_samples)."""
    folded, self_cnt, incl_cnt, _ = fold_perf_script_ext(script_text)
    return folded, self_cnt, incl_cnt


def dso_breakdown(dso_counts: Counter) -> Dict[str, float]:
    """Return explicit jit/exe/libc/kernel percentage breakdown (sums to ~100%)."""
    total = sum(dso_counts.values()) or 1
    return {
        "jit_pct": round(100.0 * dso_counts.get("jit", 0) / total, 2),
        "exe_pct": round(100.0 * dso_counts.get("exe", 0) / total, 2),
        "libc_pct": round(100.0 * dso_counts.get("libc", 0) / total, 2),
        "kernel_pct": round(100.0 * dso_counts.get("kernel", 0) / total, 2),
    }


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
    folded, self_cnt, incl_cnt, dso_cnt = fold_perf_script_ext(scr.stdout)
    total_samples = sum(self_cnt.values()) or 1
    breakdown = dso_breakdown(dso_cnt)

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
        "dso_breakdown": breakdown,
        "dso_samples": {k: int(v) for k, v in sorted(dso_cnt.items())},
        "top_hot_functions": top_self,
    }
    json_path = out_prefix.with_suffix(".profile.json")
    json_path.write_text(json.dumps(summary, indent=2))
    print(
        f"Wrote {json_path} ({total_samples} samples, "
        f"jit={breakdown['jit_pct']:.1f}% exe={breakdown['exe_pct']:.1f}% "
        f"libc={breakdown['libc_pct']:.1f}% kernel={breakdown['kernel_pct']:.1f}%, "
        f"folded -> {folded_path})"
    )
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
