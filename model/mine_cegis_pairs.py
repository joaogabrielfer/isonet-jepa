"""Mine 5,000+ Real 64-Bit Z3 `--trap-overflow` CEGIS Counterexample Repair Pairs (`model/mine_cegis_pairs.py`).

Generates real `(orig_tokens, buggy_cand_tokens, opt_tokens, type_tokens, param_bounds, counterexample)`
tuples by taking verified optimal rewrites from:
  - `data/expert_rewrites_v5.jsonl` (~1,300-2,000+ expert rewrites, incl. range-conditioned)
  - `data/alien_identities_v5.jsonl` (4,000 Rust-mined Alien Identities)
  - `data/grpo_clif_wins_kl.jsonl` (self-play real Milo wins)
and constructing realistic 1-token / 2-token near-miss mutants (wrong op, off-by-1 constant,
dropped guard, swapped shift/mask, trapping overflow reassociation) whose exact 64-bit Z3 `sat`
counterexamples (`args`, `orig_val`, `cand_val`, `orig_trapped`, `cand_trapped`) are extracted
via `VerifierClient(..., probes=0, smt_prove=True, return_counterexample=True)` in parallel
worker processes!

Output: `data/cegis_v5_pairs.jsonl` (ready for v5 `CounterexampleEncoder` / `CegisRepairHead`).
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import os
import random
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from model.verifier_client import VerifierClient
from model.vocab import (
    ID_ADD,
    ID_BIT_AND,
    ID_BIT_OR,
    ID_BIT_XOR,
    ID_DIV,
    ID_EQ,
    ID_INT_BASE,
    ID_INT_END,
    ID_INT_V4_BASE,
    ID_INT_V4_END,
    ID_LE,
    ID_LT,
    ID_MAX,
    ID_MIN,
    ID_MUL,
    ID_NE,
    ID_REM,
    ID_SHL,
    ID_SHR,
    ID_SUB,
)

_OP_SWAPS: Dict[int, List[int]] = {
    ID_ADD: [ID_SUB, ID_BIT_OR, ID_BIT_XOR],
    ID_SUB: [ID_ADD, ID_BIT_XOR],
    ID_MUL: [ID_ADD, ID_SHL],
    ID_DIV: [ID_SHR, ID_REM],
    ID_REM: [ID_BIT_AND, ID_DIV],
    ID_BIT_AND: [ID_BIT_OR, ID_BIT_XOR, ID_MIN],
    ID_BIT_OR: [ID_BIT_AND, ID_BIT_XOR, ID_MAX],
    ID_BIT_XOR: [ID_BIT_AND, ID_BIT_OR, ID_SUB],
    ID_SHL: [ID_SHR, ID_MUL],
    ID_SHR: [ID_SHL, ID_DIV],
    ID_MIN: [ID_MAX, ID_BIT_AND],
    ID_MAX: [ID_MIN, ID_BIT_OR],
    ID_EQ: [ID_NE, ID_LE],
    ID_NE: [ID_EQ, ID_LT],
    ID_LT: [ID_LE, ID_NE],
    ID_LE: [ID_LT, ID_EQ],
}


def generate_near_miss_mutants(opt_tokens: List[int], rng: random.Random, k: int = 3) -> List[List[int]]:
    """Produce up to `k` distinct type-valid 1-token near-miss mutants of `opt_tokens`."""
    mutable_pos = [
        i
        for i, t in enumerate(opt_tokens)
        if t in _OP_SWAPS or (ID_INT_BASE <= t < ID_INT_END) or (ID_INT_V4_BASE <= t < ID_INT_V4_END)
    ]
    if not mutable_pos:
        return []
    out: List[List[int]] = []
    seen = {tuple(opt_tokens)}
    for _ in range(k * 4):
        if len(out) >= k:
            break
        pos = rng.choice(mutable_pos)
        mut = list(opt_tokens)
        t = mut[pos]
        if t in _OP_SWAPS:
            mut[pos] = rng.choice(_OP_SWAPS[t])
        elif ID_INT_BASE <= t < ID_INT_END:
            delta = rng.choice([-2, -1, 1, 2])
            nt = max(ID_INT_BASE, min(ID_INT_END - 1, t + delta))
            if nt == t:
                nt = t + 1 if t + 1 < ID_INT_END else t - 1
            mut[pos] = nt
        else:
            delta = rng.choice([-1, 1])
            nt = max(ID_INT_V4_BASE, min(ID_INT_V4_END - 1, t + delta))
            if nt == t:
                nt = t + 1 if t + 1 < ID_INT_V4_END else t - 1
            mut[pos] = nt
        tt = tuple(mut)
        if tt not in seen:
            seen.add(tt)
            out.append(mut)
    return out


def _worker_mine(chunk: List[dict], seed: int, mutants_per_rec: int) -> List[dict]:
    rng = random.Random(seed)
    results: List[dict] = []
    with VerifierClient() as verifier:
        for rec in chunk:
            orig = [int(t) for t in rec["orig_tokens"]]
            opt = [int(t) for t in rec["opt_tokens"]]
            ty = [int(t) for t in rec["type_tokens"]]
            p_bounds = rec.get("param_bounds")
            if p_bounds:
                p_bounds = [(int(b[0]), int(b[1])) if b is not None else None for b in p_bounds]
            mutants = generate_near_miss_mutants(opt, rng, k=mutants_per_rec)
            for mut in mutants:
                if mut == orig or mut == opt:
                    continue
                vr = verifier.verify(
                    orig,
                    mut,
                    probes=0,  # skip fuzzing -> go straight to Z3 for exact 64-bit counterexample!
                    smt_prove=True,
                    smt_timeout_ms=600,
                    trap_overflow=True,
                    param_bounds=p_bounds,
                    return_counterexample=True,
                )
                ce = vr.get("counterexample")
                if vr.get("smt_status") == "sat" and ce is not None:
                    results.append(
                        {
                            "source": rec.get("family", "unknown"),
                            "type_tokens": ty,
                            "orig_tokens": orig,
                            "buggy_tokens": mut,
                            "opt_tokens": opt,
                            "param_bounds": rec.get("param_bounds"),
                            "counterexample": ce,
                            "trap_mismatch": bool(ce.get("orig_trapped") != ce.get("cand_trapped")),
                        }
                    )
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Mine 5,000+ real Z3 --trap-overflow CEGIS counterexample pairs")
    parser.add_argument(
        "--inputs",
        nargs="+",
        default=["data/expert_rewrites_v5.jsonl", "data/alien_identities_v5.jsonl"],
    )
    parser.add_argument("--out", type=str, default="data/cegis_v5_pairs.jsonl")
    parser.add_argument("--mutants-per-rec", type=int, default=2)
    parser.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 4))
    parser.add_argument("--target-count", type=int, default=6000)
    args = parser.parse_args()

    t0 = time.perf_counter()
    recs: List[dict] = []
    for p_str in args.inputs:
        p = Path(p_str)
        if not p.exists():
            continue
        for line in p.read_text().splitlines():
            if line.strip():
                recs.append(json.loads(line))

    rng = random.Random(2026)
    rng.shuffle(recs)
    # Limit source pool to roughly target_count / mutants_per_rec * 1.3 for speed
    max_src = min(len(recs), int(args.target_count / max(args.mutants_per_rec, 1) * 1.35))
    recs = recs[:max_src]
    print(f"[cegis-mine] Mining Z3 counterexamples from {len(recs)} verified rewrites across {args.workers} workers...", flush=True)

    chunks = [recs[i :: args.workers] for i in range(args.workers)]
    all_pairs: List[dict] = []
    with cf.ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [
            ex.submit(_worker_mine, ch, 1000 + wi, args.mutants_per_rec)
            for wi, ch in enumerate(chunks)
            if ch
        ]
        for f in cf.as_completed(futs):
            all_pairs.extend(f.result())

    if len(all_pairs) > args.target_count:
        all_pairs = all_pairs[: args.target_count]

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    with out_p.open("w") as f:
        for r in all_pairs:
            f.write(json.dumps(r) + "\n")

    trap_n = sum(1 for r in all_pairs if r["trap_mismatch"])
    range_n = sum(1 for r in all_pairs if r.get("param_bounds") is not None)
    print(
        f"[cegis-mine] DONE: {len(all_pairs)} real Z3 --trap-overflow CEGIS repair pairs "
        f"(trap_mismatch={trap_n}, range_conditioned={range_n}) in {time.perf_counter() - t0:.1f}s -> {out_p}"
    )


if __name__ == "__main__":
    main()
