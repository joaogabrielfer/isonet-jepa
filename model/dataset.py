"""Fast in-memory Parquet dataset loader for isonet-jepa training & evaluation."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pyarrow.parquet as pq
import torch
from torch.utils.data import Dataset

from model.vocab import ID_BOS, ID_EOS, ID_PAD


def _pad_sequences(seqs: List[List[int]], max_len: int, add_bos_eos: bool = True) -> np.ndarray:
    arr = np.full((len(seqs), max_len), ID_PAD, dtype=np.int64)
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
    """Pre-collated PyTorch Dataset loaded from `data-gen`'s Parquet output."""

    def __init__(
        self,
        parquet_path: str | Path,
        split: Optional[str] = "train",
        max_ast_len: int = 80,
        max_type_len: int = 16,
        max_input_len: int = 32,
        max_probes: int = 8,
        limit: Optional[int] = None,
    ):
        table = pq.read_table(str(parquet_path))
        splits = table["split"].to_pylist()

        indices = [i for i, s in enumerate(splits) if split is None or s == split]
        if limit is not None:
            indices = indices[:limit]

        sub = table.take(indices)
        n = len(indices)
        self.n = n
        self.max_ast_len = max_ast_len
        self.max_type_len = max_type_len
        self.max_input_len = max_input_len
        self.max_probes = max_probes

        self.ids = np.asarray(sub["id"].to_pylist(), dtype=np.int64)
        self.type_tokens_raw: List[List[int]] = sub["type_tokens"].to_pylist()
        self.anchor_tokens_raw: List[List[int]] = sub["anchor_tokens"].to_pylist()
        self.equiv_tokens_raw: List[List[int]] = sub["equiv_tokens"].to_pylist()
        self.best_tokens_raw: List[List[int]] = sub["best_tokens"].to_pylist()
        self.neg_tokens_raw: List[List[int]] = sub["neg_tokens"].to_pylist()

        self.type_tokens = torch.from_numpy(
            _pad_sequences(self.type_tokens_raw, max_type_len, add_bos_eos=False)
        )
        self.anchor_tokens = torch.from_numpy(
            _pad_sequences(self.anchor_tokens_raw, max_ast_len, add_bos_eos=True)
        )
        self.equiv_tokens = torch.from_numpy(
            _pad_sequences(self.equiv_tokens_raw, max_ast_len, add_bos_eos=True)
        )
        self.best_tokens = torch.from_numpy(
            _pad_sequences(self.best_tokens_raw, max_ast_len, add_bos_eos=True)
        )
        self.neg_tokens = torch.from_numpy(
            _pad_sequences(self.neg_tokens_raw, max_ast_len, add_bos_eos=True)
        )

        self.anchor_steps = torch.tensor(sub["anchor_trace_steps"].to_pylist(), dtype=torch.float32)
        self.equiv_steps = torch.tensor(sub["equiv_trace_steps"].to_pylist(), dtype=torch.float32)
        self.best_steps = torch.tensor(sub["best_trace_steps"].to_pylist(), dtype=torch.float32)
        self.neg_steps = torch.tensor(sub["neg_trace_steps"].to_pylist(), dtype=torch.float32)

        self.anchor_size = torch.tensor(sub["anchor_size"].to_pylist(), dtype=torch.float32)
        self.equiv_size = torch.tensor(sub["equiv_size"].to_pylist(), dtype=torch.float32)
        self.best_size = torch.tensor(sub["best_size"].to_pylist(), dtype=torch.float32)

        # Execution traces: pad to [N, max_probes, max_input_len] and [N, max_probes]
        raw_inputs: List[List[List[int]]] = sub["trace_input_tokens"].to_pylist()
        raw_outputs: List[List[int]] = sub["trace_outputs"].to_pylist()
        out_is_bool: List[bool] = sub["trace_output_is_bool"].to_pylist()

        trace_in = np.full((n, max_probes, max_input_len), ID_PAD, dtype=np.int64)
        trace_out = np.zeros((n, max_probes), dtype=np.int64)
        trace_len = np.zeros(n, dtype=np.int64)

        for i in range(n):
            probes = raw_inputs[i]
            outs = raw_outputs[i]
            k = min(len(probes), len(outs), max_probes)
            trace_len[i] = max(k, 1)
            for p in range(k):
                seq = probes[p]
                m = min(len(seq), max_input_len - 2)
                trace_in[i, p, 0] = ID_BOS
                if m > 0:
                    trace_in[i, p, 1 : 1 + m] = seq[:m]
                trace_in[i, p, 1 + m] = ID_EOS
                trace_out[i, p] = outs[p]

        self.trace_inputs = torch.from_numpy(trace_in)
        self.trace_outputs = torch.from_numpy(trace_out)
        self.trace_num_probes = torch.from_numpy(trace_len)
        self.trace_is_bool = torch.tensor(out_is_bool, dtype=torch.bool)

    def __len__(self) -> int:
        return self.n

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        # Sample one random probe per access for L_exec diversity across epochs
        k = int(self.trace_num_probes[idx].item())
        p = int(torch.randint(0, k, (1,)).item()) if k > 1 else 0
        return {
            "type_tokens": self.type_tokens[idx],
            "anchor": self.anchor_tokens[idx],
            "equiv": self.equiv_tokens[idx],
            "best": self.best_tokens[idx],
            "neg": self.neg_tokens[idx],
            "anchor_steps": self.anchor_steps[idx],
            "equiv_steps": self.equiv_steps[idx],
            "best_steps": self.best_steps[idx],
            "neg_steps": self.neg_steps[idx],
            "trace_in": self.trace_inputs[idx, p],
            "trace_out": self.trace_outputs[idx, p],
            "trace_is_bool": self.trace_is_bool[idx],
        }
