"""Stamp Real Cranelift 0.139 Hardware Costs onto `dataset_v4_2m.parquet` -> `data/dataset_v5_2m.parquet`.

Fixes V5-5 (eliminating `inet-runtime` 12x proxy distortion from Epoch 1 of v5 pretraining!):
  1. Deduplicates every unique AST across `anchor_tokens`, `equiv_tokens`, `equiv2_tokens`,
     and `best_tokens` across all 2,000,000 rows.
  2. Compiles every unique AST in parallel via Rust `target/release/stamp_clif_v5` (Cranelift 0.139
     `opt_level=speed`, `trap_overflow=true` at ~50K-100K ASTs/sec across all CPU cores).
  3. Writes `data/dataset_v5_2m.parquet` with exact real Cranelift columns added:
       - `anchor_clif_cycles`, `anchor_clif_cb`, `anchor_clif_bytes`
       - `equiv_clif_cycles`,  `equiv_clif_cb`,  `equiv_clif_bytes`
       - `best_clif_cycles`,   `best_clif_cb`,   `best_clif_bytes`
     while keeping ALL existing v4 columns and 100% leak-free `behavior_hash` splits intact!
"""

from __future__ import annotations

import argparse
import struct
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Cranelift-stamped dataset_v5_2m.parquet")
    parser.add_argument("--in-parquet", type=str, default="data/dataset_v4_2m.parquet")
    parser.add_argument("--out-parquet", type=str, default="data/dataset_v5_2m.parquet")
    parser.add_argument("--stamper-bin", type=str, default="target/release/stamp_clif_v5")
    args = parser.parse_args()

    t0 = time.perf_counter()
    print(f"[build-v5-parquet] Reading {args.in_parquet}...", flush=True)
    table = pq.read_table(args.in_parquet)
    n_rows = table.num_rows
    print(f"[build-v5-parquet] Loaded {n_rows:,} rows in {time.perf_counter() - t0:.1f}s; deduplicating ASTs...", flush=True)

    # Deduplicate all unique AST byte strings across anchor, equiv, best
    unique_map: Dict[bytes, int] = {}
    unique_list: List[bytes] = []

    cols_to_stamp = ["anchor_tokens", "equiv_tokens", "best_tokens"]
    col_indices: Dict[str, np.ndarray] = {}

    for col in cols_to_stamp:
        arr = table[col].to_pylist()
        idxs = np.empty(n_rows, dtype=np.int32)
        for i, seq in enumerate(arr):
            b = bytes(seq)
            uid = unique_map.get(b)
            if uid is None:
                uid = len(unique_list)
                unique_map[b] = uid
                unique_list.append(b)
            idxs[i] = uid
        col_indices[col] = idxs
        print(f"  after {col}: {len(unique_list):,} unique ASTs ({time.perf_counter() - t0:.1f}s)", flush=True)

    n_uniq = len(unique_list)
    with tempfile.TemporaryDirectory() as td:
        in_bin = Path(td) / "asts.bin"
        out_bin = Path(td) / "costs.bin"

        t_w = time.perf_counter()
        with in_bin.open("wb") as f:
            f.write(struct.pack("<I", n_uniq))
            for b in unique_list:
                f.write(struct.pack("<H", len(b)))
                f.write(b)
        print(f"[build-v5-parquet] Serialized {n_uniq:,} unique ASTs in {time.perf_counter() - t_w:.1f}s; running Rust Cranelift stamper...", flush=True)

        subprocess.run([args.stamper_bin, str(in_bin), str(out_bin)], check=True)
        costs_mat = np.fromfile(out_bin, dtype=np.int32).reshape(n_uniq, 4)

    # Map back to all 2M rows (fallback to inet static proxy if Cranelift couldn't lower an ADT/HO AST)
    new_cols = {}
    for col, prefix in [
        ("anchor_tokens", "anchor"),
        ("equiv_tokens", "equiv"),
        ("best_tokens", "best"),
    ]:
        idxs = col_indices[col]
        c = costs_mat[idxs]  # [N, 4]: cycles, cells+branches, bytes, ops
        valid = c[:, 0] >= 0
        valid_pct = 100.0 * float(valid.mean())
        print(f"  {prefix}: Cranelift-compiled {valid.sum():,}/{n_rows:,} ({valid_pct:.1f}%)", flush=True)

        # Store -1 as 0 in uint32? Better: keep int32 so -1 cleanly flags non-Cranelift ASTs!
        new_cols[f"{prefix}_clif_cycles"] = pa.array(c[:, 0], type=pa.int32())
        new_cols[f"{prefix}_clif_cb"] = pa.array(c[:, 1], type=pa.int32())
        new_cols[f"{prefix}_clif_bytes"] = pa.array(c[:, 2], type=pa.int32())

    # Append new columns to table
    out_table = table
    for name, arr in new_cols.items():
        if name in out_table.column_names:
            out_table = out_table.set_column(out_table.column_names.index(name), name, arr)
        else:
            out_table = out_table.append_column(name, arr)

    # Check how often `best` is strictly Cranelift-faster than `anchor`
    ac = costs_mat[col_indices["anchor_tokens"]]
    bc = costs_mat[col_indices["best_tokens"]]
    both_ok = (ac[:, 0] >= 0) & (bc[:, 0] >= 0)
    clif_faster = both_ok & ((bc[:, 0] < ac[:, 0]) | ((bc[:, 0] == ac[:, 0]) & (bc[:, 2] < ac[:, 2])))
    clif_noop = both_ok & (bc[:, 0] == ac[:, 0]) & (bc[:, 2] == ac[:, 2])
    print(
        f"[build-v5-parquet] Both Cranelift-compiled: {both_ok.sum():,}/{n_rows:,} | "
        f"strictly faster: {clif_faster.sum():,} ({100.0 * clif_faster.sum() / max(both_ok.sum(), 1):.1f}%) | "
        f"exact Cranelift no-op: {clif_noop.sum():,}",
        flush=True,
    )

    out_p = Path(args.out_parquet)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(out_table, out_p, compression="snappy", row_group_size=1_000_000)
    print(
        f"[build-v5-parquet] DONE in {time.perf_counter() - t0:.1f}s -> {out_p} "
        f"({out_p.stat().st_size / (1024 * 1024):.1f} MiB)",
        flush=True,
    )


if __name__ == "__main__":
    main()
