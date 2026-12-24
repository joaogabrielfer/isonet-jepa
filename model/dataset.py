"""Memory-efficient uint8 Parquet dataset loader for Milo-Core v3 (2M+ tuples in ~1.1 GB RAM)."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pyarrow.parquet as pq
import torch
from torch.utils.data import Dataset

from model.vocab import ID_BOS, ID_EOS, ID_PAD


def _pad_sequences_u8(seqs: List[List[int]], max_len: int, add_bos_eos: bool = True) -> np.ndarray:
    arr = np.full((len(seqs), max_len), ID_PAD, dtype=np.uint8)
    for i, s in enumerate(seqs):
        if add_bos_eos:
            n = min(len(s), max_len - 2)
            arr[i, 0] = ID_BOS
            if n > 0:
                arr[i, 1 : 1 + n] = s[:n]
            arr[i, 1 + n] = ID_EOS
        else:
            n = min(len(s), max_len)
            if n > 0:
                arr[i, :n] = s[:n]
    return arr


class ASTJepaDataset(Dataset):
    """Pre-collated uint8 PyTorch Dataset loaded from `data-gen` v3 Parquet output.

    Stores token sequences as `torch.uint8` (8x smaller than int64) and 64-bit trace
    outputs `(kind, lo, hi)` cleanly, along with 3-axis costs `(steps, peak_nodes, dup_count)`.
    """

    def __init__(
        self,
        parquet_path: str | Path,
        split: Optional[str] = "train",
        max_ast_len: int = 84,
        max_type_len: int = 20,
        max_input_len: int = 36,
        max_probes: int = 8,
        limit: Optional[int] = None,
        keep_raw: bool = False,
    ):
        table = pq.read_table(str(parquet_path))
        splits = table["split"].to_pylist()
        indices = [i for i, s in enumerate(splits) if split is None or s == split]
        if limit is not None:
            indices = indices[:limit]

        sub = table.take(indices)
        del table
        n = len(indices)
        self.n = n
        self.max_ast_len = max_ast_len
        self.max_type_len = max_type_len
        self.max_input_len = max_input_len
        self.max_probes = max_probes

        self.ids = np.asarray(sub["id"].to_pylist(), dtype=np.int64)
        type_raw: List[List[int]] = sub["type_tokens"].to_pylist()
        anchor_raw: List[List[int]] = sub["anchor_tokens"].to_pylist()
        equiv_raw: List[List[int]] = sub["equiv_tokens"].to_pylist()
        best_raw: List[List[int]] = sub["best_tokens"].to_pylist()
        neg_raw: List[List[int]] = sub["neg_tokens"].to_pylist()

        if keep_raw or n <= 50_000:
            self.type_tokens_raw = type_raw
            self.anchor_tokens_raw = anchor_raw
            self.equiv_tokens_raw = equiv_raw
            self.best_tokens_raw = best_raw
            self.neg_tokens_raw = neg_raw
        else:
            self.type_tokens_raw = []
            self.anchor_tokens_raw = []
            self.equiv_tokens_raw = []
            self.best_tokens_raw = []
            self.neg_tokens_raw = []

        self.type_tokens = torch.from_numpy(_pad_sequences_u8(type_raw, max_type_len, add_bos_eos=False))
        self.anchor_tokens = torch.from_numpy(_pad_sequences_u8(anchor_raw, max_ast_len, add_bos_eos=True))
        self.equiv_tokens = torch.from_numpy(_pad_sequences_u8(equiv_raw, max_ast_len, add_bos_eos=True))
        self.best_tokens = torch.from_numpy(_pad_sequences_u8(best_raw, max_ast_len, add_bos_eos=True))
        self.neg_tokens = torch.from_numpy(_pad_sequences_u8(neg_raw, max_ast_len, add_bos_eos=True))

        self.anchor_steps = torch.tensor(sub["anchor_trace_steps"].to_pylist(), dtype=torch.float32)
        self.equiv_steps = torch.tensor(sub["equiv_trace_steps"].to_pylist(), dtype=torch.float32)
        self.best_steps = torch.tensor(sub["best_trace_steps"].to_pylist(), dtype=torch.float32)
        self.neg_steps = torch.tensor(sub["neg_trace_steps"].to_pylist(), dtype=torch.float32)

        self.anchor_size = torch.tensor(sub["anchor_size"].to_pylist(), dtype=torch.float32)
        self.equiv_size = torch.tensor(sub["equiv_size"].to_pylist(), dtype=torch.float32)
        self.best_size = torch.tensor(sub["best_size"].to_pylist(), dtype=torch.float32)
        self.neg_size = torch.tensor(sub["neg_size"].to_pylist(), dtype=torch.float32)

        col_names = set(sub.column_names)
        if "anchor_peak_nodes" in col_names:
            self.anchor_peak_nodes = torch.tensor(sub["anchor_peak_nodes"].to_pylist(), dtype=torch.float32)
            self.equiv_peak_nodes = torch.tensor(sub["equiv_peak_nodes"].to_pylist(), dtype=torch.float32)
            self.best_peak_nodes = torch.tensor(sub["best_peak_nodes"].to_pylist(), dtype=torch.float32)
            self.neg_peak_nodes = torch.tensor(sub["neg_peak_nodes"].to_pylist(), dtype=torch.float32)
        else:
            self.anchor_peak_nodes = self.anchor_size.clone()
            self.equiv_peak_nodes = self.equiv_size.clone()
            self.best_peak_nodes = self.best_size.clone()
            self.neg_peak_nodes = self.neg_size.clone()

        if "anchor_dup_count" in col_names:
            self.anchor_dup_count = torch.tensor(sub["anchor_dup_count"].to_pylist(), dtype=torch.float32)
            self.equiv_dup_count = torch.tensor(sub["equiv_dup_count"].to_pylist(), dtype=torch.float32)
            self.best_dup_count = torch.tensor(sub["best_dup_count"].to_pylist(), dtype=torch.float32)
            self.neg_dup_count = torch.tensor(sub["neg_dup_count"].to_pylist(), dtype=torch.float32)
        else:
            self.anchor_dup_count = torch.zeros(n, dtype=torch.float32)
            self.equiv_dup_count = torch.zeros(n, dtype=torch.float32)
            self.best_dup_count = torch.zeros(n, dtype=torch.float32)
            self.neg_dup_count = torch.zeros(n, dtype=torch.float32)

        raw_inputs: List[List[List[int]]] = sub["trace_input_tokens"].to_pylist()
        if "trace_outputs_lo" in col_names:
            raw_out_lo: List[List[int]] = sub["trace_outputs_lo"].to_pylist()
            raw_out_hi: List[List[int]] = sub["trace_outputs_hi"].to_pylist()
            out_kind: List[int] = sub["trace_output_kind"].to_pylist()
        else:
            raw_out_lo = sub["trace_outputs"].to_pylist()
            raw_out_hi = [[0] * len(x) for x in raw_out_lo]
            out_kind = [1 if b else 0 for b in sub["trace_output_is_bool"].to_pylist()]

        trace_in = np.full((n, max_probes, max_input_len), ID_PAD, dtype=np.uint8)
        trace_out_lo = np.zeros((n, max_probes), dtype=np.int64)
        trace_out_hi = np.zeros((n, max_probes), dtype=np.int64)
        trace_len = np.zeros(n, dtype=np.uint8)

        for i in range(n):
            probes = raw_inputs[i]
            lo_list = raw_out_lo[i]
            hi_list = raw_out_hi[i]
            k = min(len(probes), len(lo_list), max_probes)
            trace_len[i] = max(k, 1)
            for p in range(k):
                seq = probes[p]
                m = min(len(seq), max_input_len - 2)
                trace_in[i, p, 0] = ID_BOS
                if m > 0:
                    trace_in[i, p, 1 : 1 + m] = seq[:m]
                trace_in[i, p, 1 + m] = ID_EOS
                trace_out_lo[i, p] = lo_list[p]
                trace_out_hi[i, p] = hi_list[p]

        self.trace_inputs = torch.from_numpy(trace_in)
        self.trace_outputs_lo = torch.from_numpy(trace_out_lo)
        self.trace_outputs_hi = torch.from_numpy(trace_out_hi)
        self.trace_num_probes = torch.from_numpy(trace_len)
        self.trace_output_kind = torch.tensor(out_kind, dtype=torch.uint8)

    def __len__(self) -> int:
        return self.n

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        k = int(self.trace_num_probes[idx].item())
        p = int(torch.randint(0, k, (1,)).item()) if k > 1 else 0
        return {
            "type_tokens": self.type_tokens[idx].long(),
            "anchor": self.anchor_tokens[idx].long(),
            "equiv": self.equiv_tokens[idx].long(),
            "best": self.best_tokens[idx].long(),
            "neg": self.neg_tokens[idx].long(),
            "anchor_steps": self.anchor_steps[idx],
            "equiv_steps": self.equiv_steps[idx],
            "best_steps": self.best_steps[idx],
            "neg_steps": self.neg_steps[idx],
            "anchor_peak_nodes": self.anchor_peak_nodes[idx],
            "equiv_peak_nodes": self.equiv_peak_nodes[idx],
            "best_peak_nodes": self.best_peak_nodes[idx],
            "neg_peak_nodes": self.neg_peak_nodes[idx],
            "anchor_dup_count": self.anchor_dup_count[idx],
            "equiv_dup_count": self.equiv_dup_count[idx],
            "best_dup_count": self.best_dup_count[idx],
            "neg_dup_count": self.neg_dup_count[idx],
            "trace_in": self.trace_inputs[idx, p].long(),
            "trace_out_lo": self.trace_outputs_lo[idx, p],
            "trace_out_hi": self.trace_outputs_hi[idx, p],
            "trace_out_kind": self.trace_output_kind[idx].long(),
        }
