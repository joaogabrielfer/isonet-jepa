"""Phase 1 M5 Corpus Harvester (`tools/harvest_milo_m5.py`).

Consumes Milo M5's three native compiler-export hooks across a corpus of `.milo` programs:
  1. `milo dump costs <file>`  -> Pure functions + pure sub-pieces + exact `Effects` +
     `machine_code` bytes + `bytecode` histogram + real runtime `(args, result)` traces +
     real x86-64 native `ns/call` hardware timings (`V5-5` & `AC-JEPA`).
  2. `milo dump passes <file>` -> Before/after IR function rewrites across
     `lowering -> constants -> specialize -> inline -> fold` (free real-world equivalence pairs!).
  3. `--without <pass>`        -> Optional interleaved native A/B pass-sensitivity sweep for `A9`.

Outputs clean JSONL under `--out-dir` (`pure_costs.jsonl`, `pass_pairs.jsonl`, `summary.json`).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Tuple


def _json_hash(obj: object) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()).hexdigest()[:16]


def harvest_file(
    milo_bin: Path,
    src_file: Path,
    cwd: Optional[Path] = None,
    timeout_s: int = 30,
) -> Tuple[List[dict], List[dict], Optional[str]]:
    """Run `milo dump costs` and `milo dump passes` on one `.milo` file."""
    run_cwd = str(cwd or src_file.parent)
    pure_records: List[dict] = []
    pass_pairs: List[dict] = []

    # 1. `milo dump costs` (superset of `dump pure-ir` with real x86-64 ns/call & machine_code bytes)
    try:
        p_costs = subprocess.run(
            [str(milo_bin), "dump", "costs", str(src_file)],
            cwd=run_cwd,
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
    except subprocess.TimeoutExpired:
        return [], [], "costs_timeout"

    if p_costs.returncode != 0:
        err = (p_costs.stderr.strip().splitlines() or ["compile_error"])[0][:160]
        return [], [], err

    for line in p_costs.stdout.splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        if "function" not in rec:
            continue
        fn = rec["function"]
        calls = rec.get("calls", [])
        timed_ns = [float(c["ns"]) for c in calls if c.get("ns") is not None]
        pure_records.append(
            {
                "source_file": str(src_file),
                "fn_name": fn.get("name", ""),
                "fn_id": fn.get("id"),
                "arity": fn.get("arity", 0),
                "locals": fn.get("locals", 0),
                "effects": fn.get("effects", []),
                "is_total": len(fn.get("effects", [])) == 0,
                "part_of": rec.get("part_of"),
                "body_hash": _json_hash(fn.get("body")),
                "body": fn.get("body"),
                "machine_code_bytes": rec.get("machine_code"),
                "bytecode": rec.get("bytecode", {}),
                "bytecode_total_ops": sum(rec.get("bytecode", {}).values())
                if isinstance(rec.get("bytecode"), dict)
                else 0,
                "num_calls": len(calls),
                "num_timed_calls": len(timed_ns),
                "median_ns": sorted(timed_ns)[len(timed_ns) // 2] if timed_ns else None,
                "min_ns": min(timed_ns) if timed_ns else None,
                "calls": calls[:16],  # cap stored traces per function to keep dataset lean
            }
        )

    # 2. `milo dump passes` -> extract every before/after function rewrite pair across passes
    try:
        p_passes = subprocess.run(
            [str(milo_bin), "dump", "passes", str(src_file)],
            cwd=run_cwd,
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
    except subprocess.TimeoutExpired:
        return pure_records, [], None

    if p_passes.returncode == 0:
        snapshots = [json.loads(l) for l in p_passes.stdout.splitlines() if l.strip()]
        prev_by_id: Dict[int, dict] = {}
        prev_stage = ""
        for snap in snapshots:
            stage = snap.get("after", "unknown")
            cur_by_id = {f["id"]: f for f in snap.get("functions", []) if "id" in f}
            if prev_by_id:
                for fid, after_fn in cur_by_id.items():
                    before_fn = prev_by_id.get(fid)
                    if before_fn is None:
                        continue
                    bh = _json_hash(before_fn.get("body"))
                    ah = _json_hash(after_fn.get("body"))
                    if bh != ah:
                        pass_pairs.append(
                            {
                                "source_file": str(src_file),
                                "pass": stage,
                                "prev_stage": prev_stage,
                                "fn_id": fid,
                                "fn_name": after_fn.get("name", ""),
                                "arity": after_fn.get("arity", 0),
                                "effects": after_fn.get("effects", []),
                                "before_hash": bh,
                                "after_hash": ah,
                                "before_body": before_fn.get("body"),
                                "after_body": after_fn.get("body"),
                            }
                        )
            # Merge updated functions into rolling state (`dump passes` emits deltas!)
            prev_by_id.update(cur_by_id)
            prev_stage = stage

    return pure_records, pass_pairs, None


def main() -> None:
    parser = argparse.ArgumentParser(description="Harvest Milo M5 pure-IR, native ns/call costs, and pass rewrites")
    parser.add_argument(
        "--milo-bin",
        type=str,
        default="/home/joaogabriel/.t3/worktrees/milo/compiler-performance-82b2ff18845f8427/target/release/milo",
    )
    parser.add_argument(
        "--inputs",
        nargs="+",
        required=True,
        help="Files or directories of .milo programs to harvest",
    )
    parser.add_argument("--out-dir", type=str, default="data/milo_m5_harvest")
    parser.add_argument("--timeout", type=int, default=30)
    args = parser.parse_args()

    milo_bin = Path(args.milo_bin)
    files: List[Path] = []
    for inp in args.inputs:
        p = Path(inp)
        if p.is_file() and p.suffix == ".milo":
            files.append(p)
        elif p.is_dir():
            files.extend(sorted(p.glob("*.milo")))

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    all_pure: List[dict] = []
    all_pairs: List[dict] = []
    ok_files = 0
    err_files: Dict[str, str] = {}
    pass_counts: Counter = Counter()
    effect_counts: Counter = Counter()

    for f in files:
        pure_recs, pairs, err = harvest_file(milo_bin, f, timeout_s=args.timeout)
        if err is not None:
            err_files[str(f)] = err
            continue
        ok_files += 1
        all_pure.extend(pure_recs)
        all_pairs.extend(pairs)
        for r in pure_recs:
            key = ",".join(r["effects"]) if r["effects"] else "total_pure"
            effect_counts[key] += 1
        for p in pairs:
            pass_counts[p["pass"]] += 1

    # Deduplicate by body_hash for unique pure functions while preserving full list
    unique_pure_hashes = len({r["body_hash"] for r in all_pure})
    unique_pair_hashes = len({(p["before_hash"], p["after_hash"]) for p in all_pairs})
    tot_calls = sum(r["num_calls"] for r in all_pure)
    tot_timed = sum(r["num_timed_calls"] for r in all_pure)
    sub_pieces = sum(1 for r in all_pure if r["part_of"] is not None)
    with_mcode = sum(1 for r in all_pure if r["machine_code_bytes"] is not None)

    (out_dir / "pure_costs.jsonl").write_text(
        "\n".join(json.dumps(r) for r in all_pure) + ("\n" if all_pure else "")
    )
    (out_dir / "pass_pairs.jsonl").write_text(
        "\n".join(json.dumps(p) for p in all_pairs) + ("\n" if all_pairs else "")
    )

    summary = {
        "milo_bin": str(milo_bin),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "files_attempted": len(files),
        "files_ok": ok_files,
        "files_err": len(err_files),
        "pure_functions_total": len(all_pure),
        "pure_functions_unique_bodies": unique_pure_hashes,
        "pure_sub_pieces": sub_pieces,
        "with_machine_code_bytes": with_mcode,
        "total_observed_calls": tot_calls,
        "total_timed_x86_ns_calls": tot_timed,
        "pass_rewrite_pairs_total": len(all_pairs),
        "pass_rewrite_pairs_unique": unique_pair_hashes,
        "pass_rewrite_by_pass": dict(pass_counts),
        "effects_distribution": dict(effect_counts),
        "sample_errors": dict(list(err_files.items())[:5]),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
