"""Zero-Truncation CLIF-G-JEPA Per-Function Pass Selector + Hardware DPO Fine-Tuner.

Consumes checkpoints trained by `model/clif_g_jepa.py` (e.g.
`checkpoints/v5/clif_g_jepa_general_v5.pt` / `clif_g_jepa_v5.pt`) and emits
complete, explicit CLIF v5 per-function pass masks for
`model.clif_superopt.rewrite_clif_records(..., per_fn_config=...)`.

Key properties:
  * **Zero token truncation:** hierarchical Block->CFG inputs are encoded by
    `ClifTokenizerV2` + `preprocess_canonical_graph` with overlapping chunk
    pooling and > `max_blocks` window pooling.  Long hot loops (5,000+ tokens)
    are never cut.  No `UNK` token is ever emitted (deterministic `OOV_0..31`
    hash fallback in `ClifTokenizerV2`).
  * **Complete explicit v5 masks:** every returned mask contains ALL 14
    `clif_superopt.PASS_CONFIG_KEYS` booleans (`select`, `tag_prop`,
    `loop_hoist`, `load_cse`, `xblock_load_cse`, `ovf_elim`, `dead_prune`,
    `pow2`, `licm`, `signed_pow2`, `superblock`, `peephole`, `tnum`, `sbbv`)
    plus `max_passes`.  Missing keys can therefore never silently default to
    `True` inside `clif_superopt`.
  * **Hardware-validated defaults:** `licm=False` and `xblock_load_cse=False`
    (the 6-for-6 P-core ablation winner), speculative `select` disabled on
    low-branch / high-register-pressure functions (`v5_no_select`), and all
    passes disabled with `max_passes=0` for `skip`.
  * **Hardware DPO fine-tuning:** freezes the CLIF-G-JEPA backbone (or
    optionally unfreezes the last CFG graph-transformer layer at a low LR),
    fine-tunes `benefit_head` + `cost_head` with a Bradley-Terry pairwise
    DPO/ranking loss on real P-core hardware preference pairs from
    `model/clif_autotune.py`, logs representation health, and saves a drop-in
    checkpoint loadable by `score_clif_graph_functions`.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import random
import shutil
import subprocess
import tempfile
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from model.clif_g_jepa import (
    BLOCK_FEATURE_NAMES,
    EDGE_TYPE_NAMES,
    EDGE_TYPE_TO_ID,
    NUM_BLOCK_FEATURES,
    ClifGraphJepaModel,
    ClifTokenizerV2,
    canonicalize_clif_v2,
    load_clif_g_jepa_checkpoint,
    preprocess_canonical_graph,
    representation_health,
    save_clif_g_jepa_checkpoint,
)
from model.clif_jepa import _pairwise_acc_np
from model.clif_superopt import (
    PASS_CONFIG_KEYS,
    rewrite_clif_records,
    sha256_clif_hash,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
MAIN_REPO = Path("/home/joaogabriel/personal/programming/projects/ast-jepa")

# ---------------------------------------------------------------------------
# Complete explicit CLIF v5 pass-mask profiles
# ---------------------------------------------------------------------------

# Required order: the 14 clif_superopt pass flags + max_passes.
CLIF_V5_PASS_KEYS: Tuple[str, ...] = tuple(PASS_CONFIG_KEYS) + ("max_passes",)
assert "xblock_load_cse" in CLIF_V5_PASS_KEYS
assert "tnum" in CLIF_V5_PASS_KEYS and "sbbv" in CLIF_V5_PASS_KEYS

# Canonical v5 balanced mask: all v4 balanced passes + tnum + sbbv, with the
# two 6-for-6 hardware-ablation losers pinned off.
_V5_FULL_MASK: Dict[str, Any] = {
    "select": True,
    "tag_prop": True,
    "loop_hoist": True,
    "load_cse": True,
    "xblock_load_cse": False,
    "ovf_elim": True,
    "dead_prune": True,
    "pow2": True,
    "licm": False,
    "signed_pow2": True,
    "superblock": True,
    "peephole": True,
    "tnum": True,
    "sbbv": True,
    "max_passes": 4,
}

_V5_NO_SELECT_MASK: Dict[str, Any] = {
    **_V5_FULL_MASK,
    "select": False,
}

_V5_SKIP_MASK: Dict[str, Any] = {
    **{k: False for k in PASS_CONFIG_KEYS},
    "max_passes": 0,
}

# Zero-bloat safe v5 mask: only the 9 always-safe shrinking/speculation-free
# passes.  All 5 speculative/bloat passes stay off, so this can never grow code
# size or degrade predictable-branch / high-pressure functions.
_V5_SAFE_MASK: Dict[str, Any] = {
    **{k: False for k in PASS_CONFIG_KEYS},
    "tag_prop": True,
    "load_cse": True,
    "ovf_elim": True,
    "dead_prune": True,
    "pow2": True,
    "signed_pow2": True,
    "superblock": True,
    "peephole": True,
    "tnum": True,
    "max_passes": 4,
}

V5_PROFILES: Dict[str, Dict[str, Any]] = {
    "v5_full": _V5_FULL_MASK,
    "v5_no_select": _V5_NO_SELECT_MASK,
    "v5_safe": _V5_SAFE_MASK,
    "skip": _V5_SKIP_MASK,
}

V5_PROFILE_NAMES: Tuple[str, ...] = (
    "v5_full",
    "v5_no_select",
    "v5_safe",
    "skip",
)


def get_v5_profile_mask(profile: str) -> Dict[str, Any]:
    """Return a fresh COMPLETE explicit mask dict for a v5 profile."""
    key = str(profile).strip().lower()
    if key in ("full", "balanced_v5", "v5", "balanced"):
        key = "v5_full"
    elif key in ("no_select", "v5_no_select", "nosel"):
        key = "v5_no_select"
    elif key in ("safe", "v5_safe"):
        key = "v5_safe"
    elif key in ("skip", "none", "off"):
        key = "skip"
    spec = V5_PROFILES.get(key, V5_PROFILES["skip"])
    return {k: spec[k] for k in CLIF_V5_PASS_KEYS}


# Gating configs. All profiles use only predicted high-impact prob, predicted
# code bytes / num branches, and the explicit canonical block peak_live_max
# register-pressure signal.
_MODE_CONFIGS: Dict[str, Dict[str, Any]] = {
    "balanced_v5": {
        "skip_hi": 0.50,
        "skip_code_ratio": 0.10,
        "skip_branch_ratio": 0.04,
        "min_code_bytes": 48.0,
        "full_min_branches": 4.0,
        "full_max_peak_live": 96.0,
        "full_hi": 0.55,
        "full_code_ratio": 0.20,
        "full_branch_ratio": 0.04,
        "no_select_min_hi": 0.35,
        "no_select_min_bytes": 32.0,
        "skip_profile": "skip",
    },
    # Same gating as balanced_v5, but functions that would be `skip` are
    # emitted as `v5_safe` so free zero-speculation shrinking passes always run.
    "smart_v5": {
        "skip_hi": 0.50,
        "skip_code_ratio": 0.10,
        "skip_branch_ratio": 0.04,
        "min_code_bytes": 48.0,
        "full_min_branches": 4.0,
        "full_max_peak_live": 96.0,
        "full_hi": 0.55,
        "full_code_ratio": 0.20,
        "full_branch_ratio": 0.04,
        "no_select_min_hi": 0.35,
        "no_select_min_bytes": 32.0,
        "skip_profile": "v5_safe",
    },
    # Direct Hardware-DPO mode (for `*_hw.pt` checkpoints fine-tuned via
    # `finetune_clif_jepa_hw`): uses the calibrated hardware win probability
    # `high_impact_prob >= 0.50` directly to select `v5_full`, falling back to
    # `v5_no_select` on multi-branch functions and `v5_safe` otherwise.
    "hw_dpo": {
        "direct_hw_dpo": True,
        "full_hi": 0.50,
        "no_select_min_branches": 4.0,
        "skip_profile": "v5_safe",
    },
    # Hardware-calibrated neural mode: trusts CLIF-G-JEPA's neural
    # `high_impact_prob` + `branch_reduction_ratio` to enable `v5_full` on hot
    # branchy functions even when conservative cold-block `peak_live_max` is
    # high, while still protecting giant low-branch-reduction dispatchers
    # (e.g. SQLite) with `v5_no_select` and running zero-speculation `v5_safe`
    # everywhere else.
    "hw_v5": {
        "skip_hi": 0.50,
        "skip_code_ratio": 0.10,
        "skip_branch_ratio": 0.04,
        "min_code_bytes": 48.0,
        "full_min_branches": 4.0,
        "full_max_peak_live": 96.0,
        "full_hi": 0.55,
        "full_code_ratio": 0.20,
        "full_branch_ratio": 0.04,
        "no_select_min_hi": 0.35,
        "no_select_min_bytes": 32.0,
        "neural_select_override_hi": 0.90,
        "neural_select_override_br": 0.042,
        "skip_profile": "v5_safe",
    },
    "aggressive_v5": {
        "skip_hi": 0.35,
        "skip_code_ratio": 0.05,
        "skip_branch_ratio": 0.02,
        "min_code_bytes": 24.0,
        "full_min_branches": 1.0,
        "full_max_peak_live": 160.0,
        "full_hi": 0.40,
        "full_code_ratio": 0.10,
        "full_branch_ratio": 0.02,
        "no_select_min_hi": 0.20,
        "no_select_min_bytes": 16.0,
        "skip_profile": "skip",
    },
    "conservative_v5": {
        "skip_hi": 0.65,
        "skip_code_ratio": 0.16,
        "skip_branch_ratio": 0.05,
        "min_code_bytes": 128.0,
        "full_min_branches": 10.0,
        "full_max_peak_live": 64.0,
        "full_hi": 0.75,
        "full_code_ratio": 0.24,
        "full_branch_ratio": 0.06,
        "no_select_min_hi": 0.55,
        "no_select_min_bytes": 64.0,
        "skip_profile": "skip",
    },
}


# ---------------------------------------------------------------------------
# Paths / devices / IO helpers
# ---------------------------------------------------------------------------


def _resolve_repo_path(path: Union[str, Path]) -> Path:
    p = Path(path)
    if p.exists():
        return p
    for base in (Path.cwd(), REPO_ROOT, MAIN_REPO):
        cand = base / p
        if cand.exists():
            return cand
    return p


def _resolve_checkpoint_path(path: Union[str, Path]) -> Path:
    p = _resolve_repo_path(path)
    if not p.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {path!r} (also checked {REPO_ROOT} and {MAIN_REPO})"
        )
    return p


def resolve_device(device: Optional[Union[str, torch.device]] = "auto") -> torch.device:
    """Resolve `auto` / None to CUDA when available, else CPU."""
    if isinstance(device, torch.device):
        return device
    if device is None:
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    d = str(device).strip().lower()
    if d in ("", "auto"):
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(d)


def resolve_selector_device(
    device: Optional[Union[str, torch.device]] = "auto",
) -> torch.device:
    """Public alias used by tests / callers."""
    return resolve_device(device)


def _is_oom_error(err: BaseException) -> bool:
    msg = str(err).lower()
    return "out of memory" in msg and ("cuda" in msg or "memory" in msg)


def _to_jsonable(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_jsonable(v) for v in obj]
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, torch.Tensor):
        return obj.detach().cpu().tolist()
    return obj


# ---------------------------------------------------------------------------
# Zero-truncation hierarchical graph inference / training forward
# ---------------------------------------------------------------------------


def _graph_num_blocks(graph: Dict[str, Any]) -> int:
    if "num_blocks" in graph and graph["num_blocks"] is not None:
        return int(graph["num_blocks"])
    bt = graph.get("block_tokens")
    if bt is not None:
        return len(bt)
    counts = graph.get("chunk_block_counts")
    if counts is not None:
        return len(counts)
    return 0


def _build_edge_map(
    edges: Iterable[Sequence[int]], nb: int
) -> Dict[Tuple[int, int], int]:
    """Replicate `collate_graph_examples` dense edge-type dedup semantics."""
    back_id = EDGE_TYPE_TO_ID["backedge"]
    n_edge_types = len(EDGE_TYPE_NAMES)
    edge_map: Dict[Tuple[int, int], int] = {}
    for e in edges:
        if len(e) < 3:
            continue
        src, dst, kind = int(e[0]), int(e[1]), int(e[2])
        if not (0 <= src < nb and 0 <= dst < nb and 0 <= kind < n_edge_types):
            continue
        old = edge_map.get((src, dst), 0)
        if kind == back_id or old == 0:
            edge_map[(src, dst)] = kind
    return edge_map


def _fill_same_loop_np(
    same_np: np.ndarray,
    loop_ids: Sequence[int],
    nb: int,
    *,
    window: int,
) -> None:
    groups: Dict[int, set] = defaultdict(set)
    for i in range(nb):
        li = int(loop_ids[i]) if i < len(loop_ids) else -1
        if li >= 0:
            groups[li].add(i // window)
    for ws in groups.values():
        idx = np.fromiter(ws, dtype=np.int64)
        if idx.size > 0:
            same_np[np.ix_(idx, idx)] = True


def _pool_block_graph(
    block_lat: torch.Tensor,
    block_features: torch.Tensor,
    nb: int,
    edge_map: Dict[Tuple[int, int], int],
    loop_ids: Sequence[int],
    max_blocks: int,
    *,
    device: torch.device,
) -> Tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    """Exact analogue of `ClifGraphJepaModel._window_pool` on graph tensors.

    When `nb <= max_blocks` returns dense edge/same-loop/backedge matrices at
    block resolution.  When `nb > max_blocks`, pools blocks into contiguous
    windows without dropping any block/token (same `ceil(N / max_blocks)` window
    size and feature/latent averaging as the model's internal window pooling).
    """
    d = block_lat.shape[-1]
    fdim = block_features.shape[-1]
    back_id = EDGE_TYPE_TO_ID["backedge"]
    if nb <= max_blocks:
        edge_np = np.zeros((nb, nb), dtype=np.int64)
        back_np = np.zeros((nb, nb), dtype=np.bool_)
        for (src, dst), kind in edge_map.items():
            k = int(kind)
            edge_np[src, dst] = k
            if k == back_id:
                back_np[src, dst] = True
        same_np = np.zeros((nb, nb), dtype=np.bool_)
        _fill_same_loop_np(same_np, loop_ids, nb, window=1)
        return (
            block_lat,
            block_features,
            torch.from_numpy(edge_np).to(device),
            torch.from_numpy(same_np).to(device),
            torch.from_numpy(back_np).to(device),
        )

    win = int(math.ceil(nb / float(max_blocks)))
    W = int(math.ceil(nb / float(win)))
    Npad = W * win

    latpad = torch.zeros((Npad, d), dtype=block_lat.dtype, device=device)
    latpad[:nb] = block_lat
    featpad = torch.zeros((Npad, fdim), dtype=block_features.dtype, device=device)
    featpad[:nb] = block_features
    mask = torch.zeros((Npad,), dtype=torch.float32, device=device)
    mask[:nb] = 1.0
    denom = mask.view(W, win).sum(dim=1).clamp(min=1.0)
    lat_w = (
        (latpad * mask.unsqueeze(-1))
        .view(W, win, d)
        .sum(dim=1)
        / denom.unsqueeze(-1)
    )
    feat_w = (
        (featpad * mask.unsqueeze(-1))
        .view(W, win, fdim)
        .sum(dim=1)
        / denom.unsqueeze(-1)
    )

    pair_counts: Dict[Tuple[int, int], int] = {}
    pair_min_kind: Dict[Tuple[int, int], int] = {}
    back_np = np.zeros((W, W), dtype=np.bool_)
    for (src, dst), kind in edge_map.items():
        wa, wb = src // win, dst // win
        key = (wa, wb)
        pair_counts[key] = pair_counts.get(key, 0) + 1
        if kind > 0:
            prev = pair_min_kind.get(key)
            pair_min_kind[key] = kind if prev is None else min(prev, kind)
        if kind == back_id:
            back_np[wa, wb] = True

    edge_np = np.zeros((W, W), dtype=np.int64)
    # Match `one_hot(...).amax(...).argmax(...)`: type 0 ("none") wins whenever
    # any non-edge/padded pair is present; otherwise the smallest present kind.
    full_pairs = int(win * win)
    full_windows = nb // win
    for (wa, wb), cnt in pair_counts.items():
        if wa < full_windows and wb < full_windows and cnt >= full_pairs:
            edge_np[wa, wb] = int(pair_min_kind.get((wa, wb), 0))

    same_np = np.zeros((W, W), dtype=np.bool_)
    _fill_same_loop_np(same_np, loop_ids, nb, window=win)

    return (
        lat_w,
        feat_w,
        torch.from_numpy(edge_np).to(device),
        torch.from_numpy(same_np).to(device),
        torch.from_numpy(back_np).to(device),
    )


def encode_graph_batch(
    model: ClifGraphJepaModel,
    graphs: Sequence[Dict[str, Any]],
    device: Optional[Union[str, torch.device]] = None,
    *,
    mask_ratio: float = 0.0,
    generator: Optional[torch.Generator] = None,
    chunk_batch_size: int = 512,
) -> Dict[str, torch.Tensor]:
    """Differentiable, zero-truncation hierarchical graph forward.

    Encodes every block chunk via `model.block_encoder` (overlapping chunks,
    sub-batched to bound VRAM), aggregates chunks per block, window-pools very
    large CFGs (`blocks > cfg.max_blocks`) exactly like the model's internal
    `_window_pool`, runs the CFG graph-transformer layers, and performs the
    function readout.  Returns the same keys as `ClifGraphJepaModel.encode`
    (`z`, `z_fn`, `z_hot`, `block_embeddings`, `block_mask`, `block_features`).

    Optional `mask_ratio > 0` masks a random subset of blocks from attention /
    readout (used by masked-block JEPA pretraining).  Inputs are never
    truncated: every token in every block participates in chunk pooling.
    """
    dev = resolve_device(device if device is not None else next(model.parameters()).device)
    cfg = model.cfg
    d = int(cfg.d_model)
    max_b = int(cfg.max_blocks)
    fdim = NUM_BLOCK_FEATURES
    B = len(graphs)
    if B == 0:
        return {
            "z": torch.zeros((0, d), dtype=torch.float32, device=dev),
            "z_fn": torch.zeros((0, d), dtype=torch.float32, device=dev),
            "z_hot": torch.zeros((0, d), dtype=torch.float32, device=dev),
            "block_embeddings": torch.zeros((0, 0, d), dtype=torch.float32, device=dev),
            "block_mask": torch.zeros((0, 0), dtype=torch.bool, device=dev),
            "block_features": torch.zeros((0, 0, fdim), dtype=torch.float32, device=dev),
        }

    # ---- 1. Encode all block chunks across the batch (sub-batched) ---------
    all_chunks: List[List[int]] = []
    row_of_chunk: List[int] = []
    nb_list: List[int] = []
    row_offsets: List[int] = []
    offset = 0
    for g in graphs:
        nb = max(0, _graph_num_blocks(g))
        nb_list.append(nb)
        row_offsets.append(offset)
        chunks = g.get("block_chunks", [])
        counts = g.get("chunk_block_counts", [])
        cursor = 0
        for i in range(nb):
            c = int(counts[i]) if i < len(counts) else 1
            for _ in range(max(1, c)):
                seq = chunks[cursor] if cursor < len(chunks) else []
                cursor += 1
                all_chunks.append(list(seq))
                row_of_chunk.append(offset + i)
        offset += nb
    M = offset

    # Dtype/device compatibility with model embedding/linear weights.
    emb_weight = model.block_encoder.token_emb.weight
    lat_dtype = emb_weight.dtype
    block_lat_flat = torch.zeros((M, d), dtype=torch.float32, device=dev)
    counts_flat = torch.zeros((M,), dtype=torch.float32, device=dev)
    if all_chunks:
        for start in range(0, len(all_chunks), int(chunk_batch_size)):
            end = min(len(all_chunks), start + int(chunk_batch_size))
            seqs = all_chunks[start:end]
            T = max(1, max((len(s) for s in seqs), default=1))
            T = min(T, int(cfg.max_block_tokens))
            toks_np = np.zeros((len(seqs), T), dtype=np.int64)
            for j, seq in enumerate(seqs):
                if seq:
                    L = min(len(seq), T)
                    toks_np[j, :L] = seq[:L]
            toks = torch.from_numpy(toks_np).to(dev)
            enc = model.block_encoder.encode_chunks(toks)  # [c, d]
            rows = torch.tensor(
                row_of_chunk[start:end], dtype=torch.long, device=dev
            )
            counts_flat.index_add_(
                0, rows, torch.ones((len(seqs),), dtype=torch.float32, device=dev)
            )
            block_lat_flat.index_add_(0, rows, enc.float())
    block_lat_flat = block_lat_flat / counts_flat.unsqueeze(-1).clamp(min=1.0)

    # ---- 2. Per-graph dense / window-pooled graph tensors ------------------
    processed: List[
        Tuple[
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
        ]
    ] = []
    for b_idx, g in enumerate(graphs):
        nb = nb_list[b_idx]
        start = row_offsets[b_idx]
        if nb <= 0:
            # Defensive dummy block so attention/pooling never sees all-masked.
            lat = torch.zeros((1, d), dtype=torch.float32, device=dev)
            feat = torch.zeros((1, fdim), dtype=torch.float32, device=dev)
            edge = torch.zeros((1, 1), dtype=torch.long, device=dev)
            same = torch.zeros((1, 1), dtype=torch.bool, device=dev)
            back = torch.zeros((1, 1), dtype=torch.bool, device=dev)
            processed.append((lat, feat, edge, same, back))
            continue
        lat = block_lat_flat[start : start + nb]
        feats_np = g.get("block_features")
        if feats_np is None or len(feats_np) == 0:
            feats = torch.zeros((nb, fdim), dtype=torch.float32, device=dev)
        else:
            arr = torch.as_tensor(feats_np, dtype=torch.float32)
            if arr.shape[0] < nb:
                pad = torch.zeros((nb - arr.shape[0], arr.shape[1]), dtype=torch.float32)
                arr = torch.cat([arr, pad], dim=0)
            feats = arr[:nb].to(dev)
        edge_map = _build_edge_map(g.get("edges", []), nb)
        loop_ids = g.get("loop_ids", [])
        lat_i, feat_i, edge_i, same_i, back_i = _pool_block_graph(
            lat,
            feats,
            nb,
            edge_map,
            loop_ids,
            max_b,
            device=dev,
        )
        processed.append((lat_i, feat_i, edge_i, same_i, back_i))

    # ---- 3. Pad pooled graphs to [B, Nmax, ...] ---------------------------
    n_list = [int(p[0].shape[0]) for p in processed]
    Nmax = max(1, max(n_list))
    block_features = torch.zeros((B, Nmax, fdim), dtype=torch.float32, device=dev)
    block_lat = torch.zeros((B, Nmax, d), dtype=torch.float32, device=dev)
    block_mask = torch.zeros((B, Nmax), dtype=torch.bool, device=dev)
    edge_types = torch.zeros((B, Nmax, Nmax), dtype=torch.long, device=dev)
    same_loop = torch.zeros((B, Nmax, Nmax), dtype=torch.bool, device=dev)
    backedge = torch.zeros((B, Nmax, Nmax), dtype=torch.bool, device=dev)
    for b_idx, (lat_i, feat_i, edge_i, same_i, back_i) in enumerate(processed):
        Ni = int(lat_i.shape[0])
        block_features[b_idx, :Ni] = feat_i
        block_lat[b_idx, :Ni] = lat_i
        block_mask[b_idx, :Ni] = True
        edge_types[b_idx, :Ni, :Ni] = edge_i
        same_loop[b_idx, :Ni, :Ni] = same_i
        backedge[b_idx, :Ni, :Ni] = back_i

    if mask_ratio and float(mask_ratio) > 0.0:
        ratio = min(0.95, max(0.0, float(mask_ratio)))
        for b_idx in range(B):
            Ni = int(n_list[b_idx]) if bool(block_mask[b_idx].any().item()) else 0
            valid_idx = torch.nonzero(block_mask[b_idx], as_tuple=False).squeeze(-1)
            m = int(valid_idx.numel())
            if m <= 1:
                continue
            if generator is not None:
                rnd = torch.rand((m,), generator=generator, device=dev)
            else:
                rnd = torch.rand((m,), device=dev)
            keep = rnd >= ratio
            if not bool(keep.any().item()):
                keep[int(torch.randint(0, m, (1,), device=dev).item())] = True
            block_mask[b_idx, valid_idx] = keep

    # ---- 4. CFG graph transformer + readout (differentiable) ---------------
    x = block_lat + model.block_feature_proj(block_features)
    x = model.block_in_norm(x) * block_mask.unsqueeze(-1).float()
    for layer in model.cfg_layers:
        x = layer(x, edge_types, same_loop, backedge, block_mask)
    x = model.cfg_norm(x) * block_mask.unsqueeze(-1).float()

    scores_fn = model.pool_fn(x).squeeze(-1)
    scores_fn = scores_fn.masked_fill(~block_mask, -1e9)
    w_fn = (
        torch.softmax(scores_fn, dim=-1).unsqueeze(-1)
        * block_mask.unsqueeze(-1).float()
    )
    z_fn = (x * w_fn).sum(dim=1) / w_fn.sum(dim=1).clamp(min=1e-6)

    hot_mask = block_mask & (block_features[:, :, 1] < 0.5)
    has_hot = hot_mask.any(dim=1, keepdim=True)
    hot_use = torch.where(has_hot, hot_mask, block_mask)
    scores_hot = model.pool_hot(x).squeeze(-1)
    scores_hot = scores_hot.masked_fill(~hot_use, -1e9)
    w_hot = (
        torch.softmax(scores_hot, dim=-1).unsqueeze(-1)
        * hot_use.unsqueeze(-1).float()
    )
    z_hot = (x * w_hot).sum(dim=1) / w_hot.sum(dim=1).clamp(min=1e-6)

    z = model.readout_norm(
        model.readout_proj(torch.cat([z_fn, z_hot], dim=-1))
    )
    return {
        "z": z,
        "z_fn": z_fn,
        "z_hot": z_hot,
        "block_embeddings": x,
        "block_mask": block_mask,
        "block_features": block_features,
    }


# ---------------------------------------------------------------------------
# Cost layout compatibility (4-dim legacy and 5-dim modal foundation)
# ---------------------------------------------------------------------------


def cost_dim_layout(cost_dims: int) -> Dict[str, int]:
    """Return semantic index mapping for a checkpoint's CostHead layout."""
    if int(cost_dims) >= 5:
        return {
            "code_bytes": 0,
            "mca_cycles": 1,
            "num_insts": 2,
            "num_branches": 3,
            "peak_live_max": 4,
        }
    return {
        "code_bytes": 0,
        "num_insts": 1,
        "num_branches": 2,
        "peak_live_max": 3,
    }


# ---------------------------------------------------------------------------
# Selector scoring
# ---------------------------------------------------------------------------


_WORKER_TOK: Optional[ClifTokenizerV2] = None


def _prepare_graph_worker(args: Tuple[str, int]) -> Tuple[Dict[str, int], Dict[str, Any]]:
    global _WORKER_TOK
    ir, max_block_tokens = args
    if _WORKER_TOK is None:
        _WORKER_TOK = ClifTokenizerV2()
    canon = canonicalize_clif_v2(ir)
    graph = preprocess_canonical_graph(
        canon, _WORKER_TOK, max_block_tokens=max_block_tokens
    )
    meta = {
        "peak_live_max": int(canon.peak_live_max),
        "num_blocks": int(canon.num_blocks),
        "num_insts": int(canon.num_insts),
        "num_branches": int(canon.num_branches),
    }
    return meta, graph


def _prepare_graph(rec: Dict[str, Any], tokenizer: ClifTokenizerV2, max_block_tokens: int):
    ir = str(rec.get("clif_ir", "")).strip("\n")
    canon = canonicalize_clif_v2(ir)
    graph = preprocess_canonical_graph(
        canon, tokenizer, max_block_tokens=max_block_tokens
    )
    return canon, graph


def _classify_profile(row: Dict[str, Any], cfg: Dict[str, Any]) -> str:
    p_hi = float(row["high_impact_prob"])
    p_code = float(row["code_reduction_ratio"])
    p_branch = float(row["branch_reduction_ratio"])
    pred_bytes = max(0.0, float(row["pred_code_bytes"]))
    pred_branches = max(0.0, float(row["pred_num_branches"]))
    peak_live = float(row["peak_live_max"])
    explicit_branches = float(row["num_branches"])

    skip_profile = str(cfg.get("skip_profile", "skip"))
    if cfg.get("direct_hw_dpo"):
        if p_hi >= float(cfg.get("full_hi", 0.50)):
            return "v5_full"
        if explicit_branches >= float(cfg.get("no_select_min_branches", 4.0)):
            return "v5_no_select"
        return skip_profile
    # Tiny/low-benefit functions: don't spend a pass pipeline on them.
    if (
        p_hi < cfg["skip_hi"]
        and p_code < cfg["skip_code_ratio"]
        and p_branch < cfg["skip_branch_ratio"]
    ):
        return skip_profile
    if (
        pred_bytes < cfg["min_code_bytes"]
        and pred_branches < 1.0
        and p_hi < max(cfg["full_hi"], 0.60)
    ):
        return skip_profile

    low_branch = pred_branches < cfg["full_min_branches"] or explicit_branches <= 1.0
    high_pressure = peak_live >= cfg["full_max_peak_live"]

    # Optional neural override for `hw_v5`: trust the model's predicted branch
    # reduction + high-impact probability on large hot functions rather than
    # letting cold-block-inflated `peak_live_max` force `v5_no_select`.
    override_hi = cfg.get("neural_select_override_hi")
    override_br = cfg.get("neural_select_override_br")
    if (
        high_pressure
        and not low_branch
        and override_hi is not None
        and override_br is not None
        and p_hi >= float(override_hi)
        and p_branch >= float(override_br)
    ):
        high_pressure = False

    # Speculative `select` can hurt predictable-branch / high-register-pressure
    # functions: run the safe v5 mask with `select=False`.
    if low_branch or high_pressure:
        if p_hi >= cfg["no_select_min_hi"] or pred_bytes >= cfg["no_select_min_bytes"]:
            return "v5_no_select"
        return skip_profile

    if (
        p_hi >= cfg["full_hi"]
        or p_code >= cfg["full_code_ratio"]
        or p_branch >= cfg["full_branch_ratio"]
    ):
        return "v5_full"
    if p_hi >= cfg["no_select_min_hi"]:
        return "v5_no_select"
    return skip_profile


def score_clif_graph_functions(
    ckpt_path: Union[str, Path],
    records: Iterable[Union[Dict[str, Any], str]],
    *,
    device: Optional[Union[str, torch.device]] = "auto",
    mode: str = "balanced_v5",
    batch_size: int = 8,
    return_details: bool = False,
    chunk_batch_size: int = 512,
    workers: int = 1,
) -> Union[Dict[str, Dict[str, Any]], Dict[str, Any]]:
    """Score arbitrary CLIF functions and emit complete explicit v5 pass masks.

    Returns `{clif_hash: pass_mask}` where every `pass_mask` contains all 14
    `clif_superopt.PASS_CONFIG_KEYS` booleans plus `max_passes`.
    With `return_details=True` returns
    `{"per_fn_config": ..., "scores": ..., "summary": ...}`.

    Zero truncation: every block token is chunk-pooled, and > `max_blocks`
    functions are window-pooled without dropping blocks/tokens.  Unknown words
    are deterministic `OOV_0..OOV_31` hash buckets -> 0.00% UNK.
    """
    mode_key = str(mode or "balanced_v5").strip().lower()
    if mode_key not in _MODE_CONFIGS:
        raise ValueError(
            f"Unknown mode {mode!r}; expected one of {sorted(_MODE_CONFIGS)}"
        )
    cfg = _MODE_CONFIGS[mode_key]
    dev = resolve_device(device)
    ckpt_file = _resolve_checkpoint_path(ckpt_path)
    rec_list: List[Dict[str, Any]] = []
    for r in records:
        if isinstance(r, str):
            ir = r.strip("\n")
            rec_list.append(
                {"clif_ir": ir, "clif_hash": sha256_clif_hash(ir)}
            )
        elif isinstance(r, dict):
            rec = dict(r)
            if not rec.get("clif_hash"):
                rec["clif_hash"] = sha256_clif_hash(
                    str(rec.get("clif_ir", "")).strip("\n")
                )
            rec_list.append(rec)
        else:
            raise TypeError(f"Unsupported record type: {type(r)!r}")

    def _run(device_obj: torch.device) -> Dict[str, Any]:
        model, tokenizer, ckpt = load_clif_g_jepa_checkpoint(ckpt_file, device_obj)
        model.eval()
        layout = cost_dim_layout(int(model.cfg.cost_dims))
        n = len(rec_list)
        per_fn_config: Dict[str, Dict[str, Any]] = {}
        scores: Dict[str, Dict[str, Any]] = {}
        profile_counts: Dict[str, int] = {p: 0 for p in V5_PROFILE_NAMES}
        total_tokens = 0
        total_unk = 0
        max_block_token_len = 0
        total_chunks = 0

        prepped_all: Optional[List[Tuple[Dict[str, int], Dict[str, Any]]]] = None
        if int(workers) > 1 and n >= 32:
            import sys

            main_mod = sys.modules.get("__main__")
            main_file = getattr(main_mod, "__file__", None)
            can_pool = bool(main_file and Path(str(main_file)).exists())
            if can_pool:
                from concurrent.futures import ProcessPoolExecutor

                n_workers = max(1, min(int(workers), (os.cpu_count() or 2)))
                tasks = [
                    (str(r.get("clif_ir", "")).strip("\n"), int(model.cfg.max_block_tokens))
                    for r in rec_list
                ]
                try:
                    with ProcessPoolExecutor(max_workers=n_workers) as pool:
                        prepped_all = list(
                            pool.map(_prepare_graph_worker, tasks, chunksize=8)
                        )
                except Exception:
                    prepped_all = None

        for start in range(0, n, max(1, int(batch_size))):
            batch_recs = rec_list[start : start + max(1, int(batch_size))]
            metas: List[Dict[str, int]] = []
            graphs: List[Dict[str, Any]] = []
            for offset_j, rec in enumerate(batch_recs):
                if prepped_all is not None:
                    meta, graph = prepped_all[start + offset_j]
                else:
                    canon, graph = _prepare_graph(
                        rec, tokenizer, int(model.cfg.max_block_tokens)
                    )
                    meta = {
                        "peak_live_max": int(canon.peak_live_max),
                        "num_blocks": int(canon.num_blocks),
                        "num_insts": int(canon.num_insts),
                        "num_branches": int(canon.num_branches),
                    }
                metas.append(meta)
                graphs.append(graph)
                bt = graph.get("block_tokens", [])
                for seq in bt:
                    total_tokens += len(seq)
                    total_unk += sum(1 for t in seq if int(t) == tokenizer.unk_id)
                max_block_token_len = max(
                    max_block_token_len,
                    int(graph.get("max_token_len", 0)),
                )
                total_chunks += len(graph.get("block_chunks", []))
            with torch.no_grad():
                enc = encode_graph_batch(
                    model,
                    graphs,
                    device_obj,
                    chunk_batch_size=chunk_batch_size,
                )
                z = enc["z"]
                cost = model.cost_head(z)
                ben = model.benefit_head(z)
                prob = ben["high_impact_prob"].detach().float().cpu().numpy()
                code_ratio = (
                    ben["code_reduction_ratio"].detach().float().cpu().numpy()
                )
                branch_ratio = (
                    ben["branch_reduction_ratio"].detach().float().cpu().numpy()
                )
                cost_np = cost.detach().float().cpu().numpy()

            for j, (rec, meta) in enumerate(zip(batch_recs, metas)):
                p_hi = float(prob[j])
                p_code = float(code_ratio[j])
                p_branch = float(branch_ratio[j])
                cvec = cost_np[j]
                pred_log_bytes = float(cvec[layout["code_bytes"]])
                pred_log_insts = float(cvec[layout["num_insts"]])
                pred_log_branches = float(cvec[layout["num_branches"]])
                pred_log_live = float(cvec[layout["peak_live_max"]])
                pred_code_bytes = max(0.0, float(math.expm1(pred_log_bytes)))
                pred_num_insts = max(0.0, float(math.expm1(pred_log_insts)))
                pred_num_branches = max(0.0, float(math.expm1(pred_log_branches)))
                pred_peak_live = max(0.0, float(math.expm1(pred_log_live)))
                peak_live_explicit = int(meta["peak_live_max"])
                row = {
                    "profile": "skip",
                    "high_impact_prob": round(p_hi, 6),
                    "code_reduction_ratio": round(p_code, 6),
                    "branch_reduction_ratio": round(p_branch, 6),
                    "pred_log_code_bytes": round(pred_log_bytes, 6),
                    "pred_log_num_insts": round(pred_log_insts, 6),
                    "pred_log_num_branches": round(pred_log_branches, 6),
                    "pred_log_peak_live_max": round(pred_log_live, 6),
                    "pred_code_bytes": round(pred_code_bytes, 6),
                    "pred_num_insts": round(pred_num_insts, 6),
                    "pred_num_branches": round(pred_num_branches, 6),
                    "pred_peak_live_max": round(pred_peak_live, 6),
                    "peak_live_max": peak_live_explicit,
                    "num_blocks": int(meta["num_blocks"]),
                    "num_insts": int(meta["num_insts"]),
                    "num_branches": int(meta["num_branches"]),
                    "num_blocks_after_window": int(graphs[j].get("num_blocks", 0)),
                }
                if int(model.cfg.cost_dims) >= 5:
                    row["pred_log_mca_cycles"] = round(
                        float(cvec[layout["mca_cycles"]]), 6
                    )
                profile = _classify_profile(row, cfg)
                row["profile"] = profile
                profile_counts[profile] += 1
                clif_hash = str(rec["clif_hash"])
                per_fn_config[clif_hash] = get_v5_profile_mask(profile)
                scores[clif_hash] = row

        prob_vals = [s["high_impact_prob"] for s in scores.values()]
        code_vals = [s["pred_code_bytes"] for s in scores.values()]
        br_vals = [s["pred_num_branches"] for s in scores.values()]
        live_vals = [s["peak_live_max"] for s in scores.values()]
        summary = {
            "n_functions": n,
            "n_unique_hashes": len(per_fn_config),
            "profiles": profile_counts,
            "profile_pcts": {
                k: round(100.0 * v / max(n, 1), 2)
                for k, v in profile_counts.items()
            },
            "mean_high_impact_prob": round(
                float(np.mean(prob_vals)), 6
            )
            if prob_vals
            else 0.0,
            "mean_pred_code_bytes": round(float(np.mean(code_vals)), 3)
            if code_vals
            else 0.0,
            "mean_pred_num_branches": round(float(np.mean(br_vals)), 3)
            if br_vals
            else 0.0,
            "mean_peak_live_max": round(float(np.mean(live_vals)), 3)
            if live_vals
            else 0.0,
            "max_peak_live_max": int(max(live_vals)) if live_vals else 0,
            "total_block_tokens": int(total_tokens),
            "unk_tokens": int(total_unk),
            "unk_pct": round(100.0 * total_unk / max(total_tokens, 1), 6),
            "truncation_pct": 0.0,
            "block_drop_pct": 0.0,
            "max_block_token_len": int(max_block_token_len),
            "total_chunks": int(total_chunks),
            "checkpoint": str(ckpt_file),
            "mode": mode_key,
            "device": str(device_obj),
            "licm": bool(get_v5_profile_mask("v5_full")["licm"]),
            "xblock_load_cse": bool(
                get_v5_profile_mask("v5_full")["xblock_load_cse"]
            ),
            "val_metrics": ckpt.get("metadata", {}).get("val_metrics", {}),
        }
        result: Dict[str, Any] = {
            "per_fn_config": per_fn_config,
            "scores": scores,
            "summary": summary,
        }
        return result

    try:
        detail = _run(dev)
    except RuntimeError as e:
        if _is_oom_error(e) and dev.type == "cuda":
            print(
                "[clif-g-jepa-selector] CUDA OOM during scoring; retrying on CPU.",
                flush=True,
            )
            torch.cuda.empty_cache()
            detail = _run(torch.device("cpu"))
        else:
            raise
    if return_details:
        return detail
    return detail["per_fn_config"]


# ---------------------------------------------------------------------------
# Fast Rust-native `verifier clif-opt` driver
# ---------------------------------------------------------------------------


def resolve_verifier_bin(verifier_bin: Optional[Union[str, Path]] = None) -> Path:
    """Locate the release `verifier` binary for the Rust `clif-opt` engine."""
    if verifier_bin is not None:
        p = Path(verifier_bin)
        if p.is_file():
            return p
        raise FileNotFoundError(f"verifier binary not found: {p}")
    env_bin = os.environ.get("VERIFIER_BIN", "").strip()
    if env_bin and Path(env_bin).is_file():
        return Path(env_bin)
    candidates = [
        REPO_ROOT / "target/release/verifier",
        Path("/storage/cargo-target/ast-jepa/release/verifier"),
        MAIN_REPO / "target/release/verifier",
    ]
    for c in candidates:
        if c.is_file():
            return c
    raise FileNotFoundError(
        "release verifier binary not found; build with "
        "CARGO_TARGET_DIR=/storage/cargo-target/ast-jepa cargo build --release -p verifier "
        f"(searched {[str(c) for c in candidates]})"
    )


def rewrite_with_rust_clif_opt(
    in_jsonl: Union[str, Path],
    out_jsonl: Union[str, Path],
    *,
    per_fn_config: Optional[Dict[str, Dict[str, Any]]] = None,
    verifier_bin: Optional[Union[str, Path]] = None,
    verify_certs: bool = False,
    threads: Optional[int] = None,
    stats_out: Optional[Union[str, Path]] = None,
    timeout: float = 180.0,
) -> Dict[str, Any]:
    """Drive the Rust-native `verifier clif-opt` engine over a JSONL corpus.

    `per_fn_config` maps `clif_hash` (or function `name`) to a full/partial pass
    mask dict.  It is written to a temporary JSON file under
    `/storage/tmp/clif_g_jepa_selector_tmp` (always cleaned up) and passed via
    `--per-fn-config`.  Returns the parsed stats dict augmented with
    `elapsed_s` / `elapsed_seconds` (wall-clock subprocess time).
    """
    bin_path = resolve_verifier_bin(verifier_bin)
    in_path = Path(in_jsonl)
    out_path = Path(out_jsonl)
    if not in_path.exists():
        raise FileNotFoundError(f"input JSONL not found: {in_path}")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if (
        isinstance(per_fn_config, dict)
        and "per_fn_config" in per_fn_config
        and isinstance(per_fn_config["per_fn_config"], dict)
    ):
        per_fn_config = per_fn_config["per_fn_config"]

    tmp_root = Path("/storage/tmp/clif_g_jepa_selector_tmp")
    try:
        tmp_root.mkdir(parents=True, exist_ok=True)
        tmp_dir = Path(tempfile.mkdtemp(prefix="run_", dir=str(tmp_root)))
    except OSError:
        tmp_dir = Path(tempfile.mkdtemp(prefix="clif_g_jepa_selector_tmp_"))

    stats_path = Path(stats_out) if stats_out is not None else tmp_dir / "stats.json"
    stats_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        str(bin_path),
        "clif-opt",
        "--in",
        str(in_path),
        "--out",
        str(out_path),
        "--stats-out",
        str(stats_path),
    ]
    try:
        if per_fn_config is not None:
            cfg_path = tmp_dir / "per_fn_config.json"
            cfg_path.write_text(
                json.dumps(
                    {"per_fn_config": _to_jsonable(per_fn_config)}, indent=2
                ),
                encoding="utf-8",
            )
            cmd.extend(["--per-fn-config", str(cfg_path)])
        if verify_certs:
            cmd.append("--verify-certs")
        if threads is not None:
            cmd.extend(["--threads", str(int(threads))])
        t0 = time.perf_counter()
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=float(timeout),
        )
        elapsed = time.perf_counter() - t0
        if proc.returncode != 0:
            raise RuntimeError(
                f"verifier clif-opt failed (rc={proc.returncode}): "
                f"{proc.stderr.strip() or proc.stdout.strip()}"
            )
        stats = json.loads(stats_path.read_text(encoding="utf-8"))
        stats["elapsed_s"] = float(elapsed)
        stats["elapsed_seconds"] = float(elapsed)
        stats["verifier_bin"] = str(bin_path)
        return stats
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


# ---------------------------------------------------------------------------
# Hardware DPO fine-tuning
# ---------------------------------------------------------------------------


def load_preference_pairs(
    pref_pairs_path_or_list: Union[str, Path, Sequence[Dict[str, Any]]],
) -> List[Dict[str, Any]]:
    """Load hardware preference pairs from JSON, JSONL, or an in-memory list."""
    if isinstance(pref_pairs_path_or_list, (str, Path)):
        path = _resolve_repo_path(pref_pairs_path_or_list)
        if not path.exists():
            raise FileNotFoundError(f"Preference pairs file not found: {path}")
        text = path.read_text(encoding="utf-8").strip()
        if not text:
            return []
        if path.suffix.lower() == ".jsonl":
            return [json.loads(line) for line in text.splitlines() if line.strip()]
        try:
            data = json.loads(text)
        except json.JSONDecodeError:
            return [json.loads(line) for line in text.splitlines() if line.strip()]
        if isinstance(data, dict):
            data = data.get("preference_pairs", data.get("pairs", []))
        return list(data)
    return [dict(p) for p in pref_pairs_path_or_list]


def _pair_hw_targets(pair: Dict[str, Any]) -> Tuple[List[float], float]:
    """Map real P-core deltas to `[code_r, branch_r, impact]` + scalar reward."""
    d_cyc = float(
        pair.get("delta_cycles_pct", pair.get("delta_cycles", 0.0)) or 0.0
    )
    d_brm = float(
        pair.get(
            "delta_brmiss_pct",
            pair.get("delta_branch_miss_pct", pair.get("delta_brmiss", 0.0)),
        )
        or 0.0
    )
    d_ins = float(
        pair.get("delta_insns_pct", pair.get("delta_insns", 0.0)) or 0.0
    )
    if pair.get("delta_bytes_pct") is not None:
        d_bytes_ratio = float(pair["delta_bytes_pct"]) / 100.0
    elif pair.get("delta_bytes") is not None:
        # Positive `delta_bytes` = bytes saved by the winning profile.
        d_bytes_ratio = float(pair["delta_bytes"]) / 100.0
    else:
        d_bytes_ratio = d_ins / 100.0
    cyc_ratio = max(0.0, min(1.0, d_cyc / 100.0))
    brm_ratio = max(0.0, min(1.0, d_brm / 100.0))
    byte_ratio = max(0.0, min(1.0, d_bytes_ratio))
    ins_ratio = max(0.0, min(1.0, d_ins / 100.0))
    impact = max(
        0.0,
        min(
            1.0,
            max(
                d_cyc / 2.0,
                d_brm / 5.0,
                d_ins / 4.0,
                abs(float(pair.get("delta_bytes", 0.0) or 0.0)) / 16.0,
            ),
        ),
    )
    code_target = max(cyc_ratio, byte_ratio, 0.5 * ins_ratio)
    reward = cyc_ratio + 0.5 * brm_ratio + 0.25 * impact + 0.15 * byte_ratio
    return [float(code_target), float(brm_ratio), float(impact)], float(reward)


def _canonical_cost_target_from_ir(
    rec: Dict[str, Any], canon: Any, cost_dims: int
) -> List[float]:
    num_insts = int(rec.get("num_insts") or canon.num_insts or 0)
    num_branches = int(rec.get("num_branches") or canon.num_branches or 0)
    peak_live = int(rec.get("peak_live_max") or canon.peak_live_max or 0)
    code_bytes = rec.get("code_bytes")
    if code_bytes is None:
        code_bytes = rec.get("est_code_bytes")
    if code_bytes is None:
        code_bytes = max(1, num_insts * 4 + int(canon.num_blocks) * 2)
    code_bytes = max(0.0, float(code_bytes))
    mca_cycles = rec.get("mca_cycles")
    if mca_cycles is None:
        mca_cycles = max(1.0, float(num_insts))
    if int(cost_dims) >= 5:
        return [
            float(math.log1p(code_bytes)),
            float(math.log1p(max(0.0, float(mca_cycles)))),
            float(math.log1p(max(0, num_insts))),
            float(math.log1p(max(0, num_branches))),
            float(math.log1p(max(0, peak_live))),
        ]
    return [
        float(math.log1p(code_bytes)),
        float(math.log1p(max(0, num_insts))),
        float(math.log1p(max(0, num_branches))),
        float(math.log1p(max(0, peak_live))),
    ]


def finetune_clif_jepa_hw(
    ckpt_path: Union[str, Path],
    pref_pairs_path_or_list: Union[str, Path, Sequence[Dict[str, Any]]],
    out_ckpt: Union[str, Path],
    *,
    out_report: Optional[Union[str, Path]] = None,
    steps: int = 120,
    lr: float = 5e-4,
    batch_size: int = 16,
    device: Optional[Union[str, torch.device]] = "auto",
    seed: int = 42,
    max_pairs: Optional[int] = None,
    unfreeze_last_cfg_layers: int = 0,
    unfreeze_lr: float = 1e-4,
    dpo_beta: float = 1.0,
    dpo_weight: float = 1.0,
    target_weight: float = 1.0,
    cost_weight: float = 0.5,
    verbose: bool = True,
) -> Dict[str, Any]:
    """Hardware-DPO fine-tune `benefit_head` + `cost_head` of CLIF-G-JEPA.

    The backbone is frozen by default (bit-identical verification); optionally
    the last `unfreeze_last_cfg_layers` CFG graph-transformer layers can be
    unfrozen at a lower LR (`unfreeze_lr`).  Uses Bradley-Terry pairwise
    DPO/ranking loss on real P-core hardware preference pairs
    `(delta_cycles_pct, delta_brmiss_pct, delta_bytes)` from
    `model/clif_autotune.py` plus target calibration to hardware-mapped
    reduction ratios.  Saves a drop-in checkpoint loadable by
    `score_clif_graph_functions` and a JSON report with representation health.
    """
    t0 = time.perf_counter()
    pairs = load_preference_pairs(pref_pairs_path_or_list)
    if not pairs:
        raise ValueError("preference pairs must be non-empty")
    for required in ("clif_ir",):
        missing = [i for i, p in enumerate(pairs) if required not in p]
        if missing:
            raise KeyError(f"preference pair missing {required!r} at {missing[:5]}")
    # Normalize hashes.
    for p in pairs:
        if not p.get("clif_hash"):
            p["clif_hash"] = sha256_clif_hash(
                str(p.get("clif_ir", "")).strip("\n")
            )
        for key in ("delta_cycles_pct", "delta_brmiss_pct"):
            p.setdefault(key, 0.0)
        if "delta_bytes" not in p and "delta_insns_pct" in p:
            p["delta_bytes"] = float(p.get("delta_insns_pct", 0.0) or 0.0)

    torch.manual_seed(int(seed))
    np.random.seed(int(seed))
    random.seed(int(seed))
    dev = resolve_device(device)
    ckpt_file = _resolve_checkpoint_path(ckpt_path)
    out_path = Path(out_ckpt)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    report_path = (
        Path(out_report)
        if out_report is not None
        else out_path.with_name(f"{out_path.stem}_report.json")
    )

    if max_pairs is not None and int(max_pairs) > 0 and len(pairs) > int(max_pairs):
        rng = random.Random(int(seed))
        keep = sorted(rng.sample(range(len(pairs)), int(max_pairs)))
        pairs = [pairs[i] for i in keep]

    def _run(device_obj: torch.device) -> Dict[str, Any]:
        model, tokenizer, ckpt = load_clif_g_jepa_checkpoint(ckpt_file, device_obj)
        model.eval()
        # Freeze everything, then selectively unfreeze heads (+ optional top layers).
        for p in model.parameters():
            p.requires_grad = False
        for p in model.benefit_head.parameters():
            p.requires_grad = True
        for p in model.cost_head.parameters():
            p.requires_grad = True
        top_layer_ids: set = set()
        k_top = max(0, int(unfreeze_last_cfg_layers))
        if k_top > 0:
            n_layers = len(model.cfg_layers)
            for li in range(max(0, n_layers - k_top), n_layers):
                top_layer_ids.update(id(p) for p in model.cfg_layers[li].parameters())
                for p in model.cfg_layers[li].parameters():
                    p.requires_grad = True
            # Keep output norm/readout frozen to preserve representation geometry
            # unless top graph layer(s) explicitly requested.
        frozen_before = {
            k: v.detach().cpu().clone()
            for k, v in model.state_dict().items()
            if not any(
                k.startswith(prefix)
                for prefix in ("benefit_head.", "cost_head.")
            )
            and not (
                k_top > 0
                and k.startswith("cfg_layers.")
                and int(k.split(".")[1]) >= max(0, len(model.cfg_layers) - k_top)
            )
        }
        head_before = {
            k: v.detach().cpu().clone()
            for k, v in model.state_dict().items()
            if k.startswith(("benefit_head.", "cost_head."))
        }
        cost_before = {
            k: v.detach().cpu().clone()
            for k, v in model.state_dict().items()
            if k.startswith("cost_head.")
        }

        # Preprocess functions + targets.
        graphs: List[Dict[str, Any]] = []
        canons: List[Any] = []
        target_list: List[List[float]] = []
        reward_list: List[float] = []
        cost_target_list: List[List[float]] = []
        layout = cost_dim_layout(int(model.cfg.cost_dims))
        for p in pairs:
            rec = {
                "clif_ir": p["clif_ir"],
                "clif_hash": p.get("clif_hash"),
                "code_bytes": p.get("code_bytes"),
                "num_insts": p.get("num_insts"),
                "num_branches": p.get("num_branches"),
                "mca_cycles": p.get("mca_cycles"),
            }
            canon, graph = _prepare_graph(
                rec, tokenizer, int(model.cfg.max_block_tokens)
            )
            canons.append(canon)
            graphs.append(graph)
            tgt, rew = _pair_hw_targets(p)
            target_list.append(tgt)
            reward_list.append(rew)
            cost_target_list.append(
                _canonical_cost_target_from_ir(rec, canon, int(model.cfg.cost_dims))
            )
        targets = torch.tensor(target_list, dtype=torch.float32, device=device_obj)
        rewards = torch.tensor(reward_list, dtype=torch.float32, device=device_obj)
        cost_targets = torch.tensor(
            cost_target_list, dtype=torch.float32, device=device_obj
        )

        trainable_params = [p for p in model.parameters() if p.requires_grad]
        top_params = [p for p in trainable_params if id(p) in top_layer_ids]
        head_params = [p for p in trainable_params if id(p) not in top_layer_ids]
        param_groups = [{"params": head_params, "lr": float(lr)}]
        if top_params:
            param_groups.append({"params": top_params, "lr": float(unfreeze_lr)})
        opt = torch.optim.AdamW(param_groups, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt, T_max=max(1, int(steps))
        )

        def _eval_hw_metrics(
            z_emb: torch.Tensor, z_orig_logits: Optional[torch.Tensor] = None
        ) -> Dict[str, float]:
            model.eval()
            ben = model.benefit_head(z_emb)
            cost_pred = model.cost_head(z_emb)
            code_p = ben["code_reduction_ratio"].detach().cpu().numpy()
            br_p = ben["branch_reduction_ratio"].detach().cpu().numpy()
            hi_p = ben["high_impact_prob"].detach().cpu().numpy()
            tgt = targets.detach().cpu().numpy()
            rew = rewards.detach().cpu().numpy()
            util = code_p + 0.5 * br_p + 0.25 * hi_p
            n = len(tgt)
            acc = 0.0
            if n >= 2:
                td = rew[:, None] - rew[None, :]
                pd = util[:, None] - util[None, :]
                mask = np.abs(td) >= 1e-4
                if bool(mask.any()):
                    acc = float(((pd > 0) == (td > 0))[mask].mean())
            cost_np = cost_pred.detach().cpu().numpy()
            ct = cost_targets.detach().cpu().numpy()
            return {
                "n": int(n),
                "cycles_code_ratio_mae": float(
                    np.abs(code_p - tgt[:, 0]).mean()
                )
                if n
                else 0.0,
                "brmiss_ratio_mae": float(np.abs(br_p - tgt[:, 1]).mean())
                if n
                else 0.0,
                "impact_mae": float(np.abs(hi_p - tgt[:, 2]).mean())
                if n
                else 0.0,
                "pairwise_acc": float(acc),
                "cost_log_mae": float(np.abs(cost_np - ct).mean())
                if n
                else 0.0,
                "mean_reward": float(rew.mean()) if n else 0.0,
            }

        # Precompute frozen embeddings when no top layer is unfrozen.
        z_precomputed: Optional[torch.Tensor] = None
        if not top_params:
            z_chunks: List[torch.Tensor] = []
            with torch.no_grad():
                for s in range(0, len(graphs), max(1, int(batch_size))):
                    enc = encode_graph_batch(
                        model, graphs[s : s + max(1, int(batch_size))], device_obj
                    )
                    z_chunks.append(enc["z"].detach().float())
            z_precomputed = torch.cat(z_chunks, dim=0)

        assert z_precomputed is not None or top_params
        health_before = representation_health(
            z_precomputed.detach().cpu()
            if z_precomputed is not None
            else encode_graph_batch(
                model, graphs[: min(len(graphs), 32)], device_obj
            )["z"]
            .detach()
            .cpu()
        )
        metrics_before = _eval_hw_metrics(
            z_precomputed
            if z_precomputed is not None
            else encode_graph_batch(
                model, graphs[: min(len(graphs), 32)], device_obj
            )["z"].detach()
        )

        gen = torch.Generator(device=device_obj)
        gen.manual_seed(int(seed))
        n_pairs = len(graphs)
        bs = max(1, min(int(batch_size), n_pairs))
        first_loss: Optional[float] = None
        last_loss = 0.0
        log_every = max(1, int(steps) // 4)
        # Precompute original cost predictions for anchor regularization when
        # heads are trained on frozen embeddings.
        cost_anchor: Optional[torch.Tensor] = None
        if z_precomputed is not None:
            with torch.no_grad():
                model.eval()
                cost_anchor = model.cost_head(z_precomputed).detach()

        for step in range(1, int(steps) + 1):
            idx = torch.randint(
                0, n_pairs, (bs,), generator=gen, device=device_obj
            )
            if z_precomputed is not None:
                z_b = z_precomputed.index_select(0, idx)
            else:
                batch_graphs = [graphs[int(i)] for i in idx.tolist()]
                enc = encode_graph_batch(model, batch_graphs, device_obj)
                z_b = enc["z"]
            t_b = targets.index_select(0, idx)
            r_b = rewards.index_select(0, idx)
            c_b = cost_targets.index_select(0, idx)
            out = model.benefit_head(z_b)
            cost_out = model.cost_head(z_b)
            if cost_out.shape[-1] != c_b.shape[-1]:
                c_b = c_b[:, : cost_out.shape[-1]]
            loss_ratios = F.smooth_l1_loss(
                out["code_reduction_ratio"], t_b[:, 0], beta=1.0
            ) + F.smooth_l1_loss(
                out["branch_reduction_ratio"], t_b[:, 1], beta=1.0
            )
            loss_cls = F.binary_cross_entropy_with_logits(
                out["high_impact_logit"], t_b[:, 2]
            )
            util_pred = (
                out["code_reduction_ratio"]
                + 0.5 * out["branch_reduction_ratio"]
                + 0.25 * out["high_impact_prob"]
            )
            td = r_b.unsqueeze(1) - r_b.unsqueeze(0)
            pd = util_pred.unsqueeze(1) - util_pred.unsqueeze(0)
            mask = td.abs() >= 1e-4
            if bool(mask.any().item()):
                signs = torch.sign(td[mask])
                loss_dpo = F.softplus(
                    -(float(dpo_beta) * pd[mask] * signs)
                ).mean()
            else:
                loss_dpo = util_pred.sum() * 0.0
            loss_cost = F.smooth_l1_loss(cost_out, c_b, beta=1.0)
            if cost_anchor is not None:
                # Small anchor keeps the cost head calibrated near its prior.
                loss_cost = loss_cost + 0.1 * F.mse_loss(
                    cost_out, cost_anchor.index_select(0, idx)
                )
            loss = (
                float(target_weight) * (loss_ratios + loss_cls)
                + float(dpo_weight) * loss_dpo
                + float(cost_weight) * loss_cost
            )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
            opt.step()
            sched.step()
            lv = float(loss.item())
            if first_loss is None:
                first_loss = lv
            last_loss = lv
            if verbose and (
                step == 1 or step == int(steps) or step % log_every == 0
            ):
                z_health = (
                    z_b.detach().cpu()
                    if z_b.shape[0] >= 2
                    else (
                        z_precomputed[: min(n_pairs, 32)].detach().cpu()
                        if z_precomputed is not None
                        else z_b.detach().cpu()
                    )
                )
                h = representation_health(z_health)
                print(
                    f"  [clif-g-jepa-hw-dpo step {step:4d}/{steps}] "
                    f"loss={lv:.4f} ratios={float(loss_ratios.item()):.4f} "
                    f"cls={float(loss_cls.item()):.4f} "
                    f"dpo={float(loss_dpo.item()):.4f} "
                    f"cost={float(loss_cost.item()):.4f} "
                    f"eff_rank={h['effective_rank']:.2f} "
                    f"dead_dims={h['dead_dims_frac']:.3f} "
                    f"elapsed={time.perf_counter() - t0:.1f}s",
                    flush=True,
                )

        model.eval()
        if z_precomputed is not None:
            z_after = z_precomputed.detach()
        else:
            with torch.no_grad():
                z_chunks = []
                for s in range(0, n_pairs, max(1, int(batch_size))):
                    enc = encode_graph_batch(
                        model, graphs[s : s + max(1, int(batch_size))], device_obj
                    )
                    z_chunks.append(enc["z"].detach().float())
                z_after = torch.cat(z_chunks, dim=0)
        metrics_after = _eval_hw_metrics(z_after)
        health_after = representation_health(z_after.cpu())

        # Verify every non-trainable tensor is bit-identical.
        frozen_unchanged = True
        changed_frozen_keys: List[str] = []
        for k, v in model.state_dict().items():
            if k in frozen_before:
                if not torch.equal(frozen_before[k], v.detach().cpu()):
                    frozen_unchanged = False
                    changed_frozen_keys.append(k)
        if not frozen_unchanged and not top_params:
            raise AssertionError(
                "frozen backbone changed during hardware fine-tuning: "
                f"{changed_frozen_keys[:5]}"
            )
        head_changed = any(
            not torch.equal(head_before[k], model.state_dict()[k].detach().cpu())
            for k in head_before
        )
        cost_head_changed = any(
            not torch.equal(cost_before[k], model.state_dict()[k].detach().cpu())
            for k in cost_before
        )

        # Save drop-in checkpoint.
        metadata = copy.deepcopy(ckpt.get("metadata", {}) or {})
        report = {
            "mode": "clif_g_jepa_hw_dpo_v5",
            "ckpt_path": str(ckpt_file),
            "out_ckpt": str(out_path),
            "n_pairs": len(pairs),
            "steps": int(steps),
            "lr": float(lr),
            "batch_size": int(batch_size),
            "device": str(device_obj),
            "seed": int(seed),
            "unfreeze_last_cfg_layers": int(k_top),
            "trainable_params": int(sum(p.numel() for p in trainable_params)),
            "frozen_backbone": bool(not top_params),
            "backbone_unchanged": bool(frozen_unchanged),
            "head_changed": bool(head_changed),
            "cost_head_changed": bool(cost_head_changed),
            "initial_loss": float(first_loss if first_loss is not None else 0.0),
            "final_loss": float(last_loss),
            "metrics_before": metrics_before,
            "metrics_after": metrics_after,
            "representation_health_before": health_before,
            "representation_health_after": health_after,
            "effective_rank": float(health_after["effective_rank"]),
            "dead_dims": float(health_after["dead_dims_frac"]),
            "dead_dims_frac": float(health_after["dead_dims_frac"]),
            "elapsed_s": round(time.perf_counter() - t0, 3),
            "report_out": str(report_path),
        }
        metadata["hardware_finetune"] = {
            k: v
            for k, v in report.items()
            if k not in ("metrics_before", "metrics_after", "report_out", "out_ckpt")
        }
        metadata["hardware_finetune"]["metrics_before"] = metrics_before
        metadata["hardware_finetune"]["metrics_after"] = metrics_after
        metadata["parent_checkpoint"] = str(ckpt_file)
        save_clif_g_jepa_checkpoint(out_path, model, tokenizer, metadata=metadata)
        report["out_ckpt_saved"] = bool(out_path.exists())
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(
            json.dumps(_to_jsonable(report), indent=2), encoding="utf-8"
        )
        if verbose:
            print(
                f"[clif-g-jepa-hw-dpo] saved {out_path} ({len(pairs)} pairs, "
                f"backbone_unchanged={frozen_unchanged}, "
                f"head_changed={head_changed}, cost_changed={cost_head_changed}, "
                f"eff_rank={health_after['effective_rank']:.2f}, "
                f"dead_dims={health_after['dead_dims_frac']:.3f}) -> {report_path}",
                flush=True,
            )
        return report

    try:
        return _run(dev)
    except RuntimeError as e:
        if _is_oom_error(e) and dev.type == "cuda":
            print(
                "[clif-g-jepa-hw-dpo] CUDA OOM; retrying fine-tune on CPU.",
                flush=True,
            )
            torch.cuda.empty_cache()
            return _run(torch.device("cpu"))
        raise


# Backwards-friendly alias matching the `clif_g_jepa_*` module naming.
finetune_clif_g_jepa_hw = finetune_clif_jepa_hw


# ---------------------------------------------------------------------------
# Convenience CLI
# ---------------------------------------------------------------------------


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Score CLIF functions with zero-truncation CLIF-G-JEPA v5 selector"
    )
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument("--program-jsonl", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=100)
    parser.add_argument("--mode", type=str, default="balanced_v5")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--out-json", type=Path, default=None)
    args = parser.parse_args(argv)
    recs: List[Dict[str, Any]] = []
    path = _resolve_repo_path(args.program_jsonl)
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            recs.append(json.loads(line))
            if args.limit > 0 and len(recs) >= args.limit:
                break
    t0 = time.perf_counter()
    detail = score_clif_graph_functions(
        args.ckpt,
        recs,
        device=args.device,
        mode=args.mode,
        return_details=True,
    )
    elapsed = time.perf_counter() - t0
    summary = detail["summary"]
    summary["latency_ms_per_function"] = round(
        1000.0 * elapsed / max(len(recs), 1), 3
    )
    print(json.dumps(_to_jsonable(summary), indent=2))
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(
            json.dumps(_to_jsonable(detail), indent=2), encoding="utf-8"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
