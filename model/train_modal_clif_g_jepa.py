"""Self-contained, resumable Modal v5 Foundation Pretraining + Milo Adaptation.

Trains the Hierarchical Block->CFG `CLIF-G-JEPA` (`model/clif_g_jepa.py`) in two
stages and writes drop-in checkpoints loadable by
`model/clif_g_jepa_selector.score_clif_graph_functions`:

  Stage A — General Arbitrary-CLIF Foundation Pretraining
    * 100k+ general arbitrary CLIF corpus (`filetests` + multi-domain synthetic
      + Wasm/Rust CLIF JSONLs on Modal Volume `isonet-jepa-v3-vol`).
    * Multi-task CostHead over
      `[code_bytes, mca_cycles, num_insts, num_branches, peak_live_max]`
      (real Cranelift `code_bytes` on Milo; Alder-Lake `mca_cycles` / estimated
      bytes on General CLIF).
    * BF16 mixed precision + gradient accumulation, masked-block JEPA +
      contrastive InfoNCE objective + Inverse Dynamics Model (IDM) on real CLIF
      rewrite pairs + VICReg anti-collapse regularization.
    * Automatic wall-clock budget cap (`--max-minutes`, default 150 min on L40S
      ~= $5 max spend), periodic step checkpointing to the Modal Volume, and
      `--resume` from latest model + optimizer/scheduler state.
    * Representation-health guard: warns and aborts if `effective_rank`
      collapses or `dead_dims > 0.1`.

  Stage B — Milo Specialist Fine-Tuning
    * Adapts Stage A foundation checkpoint on the 12-program Milo CLIF corpus
      (strict LOPO held-out-program validation by default, or full-corpus
      release mode), with head + top graph-transformer layer adaptation or full
      fine-tuning, followed by real P-core hardware DPO preference fine-tuning
      (`finetune_clif_jepa_hw`) when preference pairs are available.
    * Emits a complete JSON report + SHA-256 manifest snippet ready to paste
      into `checkpoints/MANIFEST.json`.

  Mandatory `--local-dry-run`
    * Runs a real 10-step Stage A -> save -> resume -> Stage B -> hardware DPO
      -> checkpoint-verify -> `score_clif_graph_functions` round-trip locally
      (RTX 3050, `$0`) in < 20s, proving zero syntax/import/device/resume bugs.

Usage:
  Local dry run ($0, no Modal needed):
    .venv/bin/python -m model.train_modal_clif_g_jepa --local-dry-run

  Modal ephemeral L40S run (never `modal deploy`):
    modal run model/train_modal_clif_g_jepa.py --preset v5_base --max-minutes 150
"""

from __future__ import annotations

import argparse
import copy
import glob
import hashlib
import json
import math
import os
import random
import re
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn.functional as F

from model.clif_g_jepa import (
    BLOCK_FEATURE_NAMES,
    CLIF_V4_ACTION_NAMES,
    ClifGraphJepaConfig,
    ClifGraphJepaModel,
    ClifTokenizerV2,
    NUM_ACTIONS_GRAPH,
    _action_vec_v4_from_rewrites,
    _benefit_loss,
    _cost_loss,
    canonicalize_clif_v2,
    load_clif_g_jepa_checkpoint,
    preprocess_canonical_graph,
    representation_health,
    save_clif_g_jepa_checkpoint,
)
from model.clif_g_jepa_selector import (
    CLIF_V5_PASS_KEYS,
    cost_dim_layout,
    encode_graph_batch,
    finetune_clif_jepa_hw,
    get_v5_profile_mask,
    resolve_device,
    score_clif_graph_functions,
    _prepare_graph,
)
from model.clif_jepa import _pairwise_acc_np, resolve_clif_dir
from model.clif_superopt import (
    parse_clif_function,
    rewrite_clif_records,
    sha256_clif_hash,
    validate_clif_ir,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
MAIN_REPO = Path("/home/joaogabriel/personal/programming/projects/ast-jepa")

APP_NAME = "isonet-jepa-v5-clif-g-jepa"
VOL_NAME = "isonet-jepa-v3-vol"

COST_NAMES_5: Tuple[str, ...] = (
    "code_bytes",
    "mca_cycles",
    "num_insts",
    "num_branches",
    "peak_live_max",
)

# Presets: d_model / heads / FF / block-encoder layers / CFG block-transformer
# layers / head hidden sizes.  Base ~18.2M params, large ~35.8M params.
PRESETS: Dict[str, Dict[str, Any]] = {
    "small": {
        "vocab_size": 512,
        "d_model": 160,
        "n_heads": 4,
        "d_ff": 320,
        "block_encoder_layers": 2,
        "cfg_layers": 2,
        "max_block_tokens": 64,
        "max_blocks": 256,
        "dropout": 0.05,
        "num_actions": NUM_ACTIONS_GRAPH,
        "cost_dims": 5,
        "idm_hidden": 160,
        "benefit_hidden": 160,
    },
    "v5_base": {
        "vocab_size": 512,
        "d_model": 384,
        "n_heads": 6,
        "d_ff": 1536,
        "block_encoder_layers": 4,
        "cfg_layers": 4,
        "max_block_tokens": 64,
        "max_blocks": 256,
        "dropout": 0.05,
        "num_actions": NUM_ACTIONS_GRAPH,
        "cost_dims": 5,
        "idm_hidden": 768,
        "benefit_hidden": 768,
    },
    "v5_large": {
        "vocab_size": 512,
        "d_model": 512,
        "n_heads": 8,
        "d_ff": 2048,
        "block_encoder_layers": 4,
        "cfg_layers": 6,
        "max_block_tokens": 64,
        "max_blocks": 256,
        "dropout": 0.05,
        "num_actions": NUM_ACTIONS_GRAPH,
        "cost_dims": 5,
        "idm_hidden": 384,
        "benefit_hidden": 384,
    },
}

DEFAULT_GENERAL_REMOTE_PATTERNS: Tuple[str, ...] = (
    "/vol/data/general_clif_pilot/general_clif.jsonl",
    "/vol/data/v5/clif_general/*.jsonl",
    "/vol/data/general_clif/*.jsonl",
    "/vol/data/clif_general/*.jsonl",
    "/vol/data/v5/clif_general_100k/*.jsonl",
)
DEFAULT_GENERAL_LOCAL_PATTERNS: Tuple[str, ...] = (
    "data/general_clif_pilot/general_clif.jsonl",
)
DEFAULT_MILO_REMOTE_DIR = "/vol/data/milo_clif_3c83887_all12"
DEFAULT_MILO_LOCAL_DIR = "data/milo_clif_3c83887_all12"
DEFAULT_PREF_REMOTE = "/vol/data/v5/clif_hw_pref_pairs.jsonl"
DEFAULT_PREF_LOCAL = "data/clif_hw_pref_pairs.jsonl"
DEFAULT_REMOTE_OUT_DIR = "/vol/checkpoints/v5_clif_g_jepa_modal"
DEFAULT_HELD_OUT_PROGRAMS: Tuple[str, ...] = ("bzip2_main", "json_fast")

_RAW_BLOCK_RE = re.compile(r"^\s*block\d+(?:\([^)]*\))?(?:\s+cold)?\s*:", re.MULTILINE)


# ---------------------------------------------------------------------------
# Small utilities
# ---------------------------------------------------------------------------


class _Args:
    """Attribute dictionary with argparse-like access for pipeline helpers."""

    def __init__(self, **kwargs: Any):
        self.__dict__.update(kwargs)

    def __getattr__(self, item: str) -> Any:
        return None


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


def _safe_sha256_file(path: Union[str, Path]) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _resolve_any_path(path: Union[str, Path]) -> Path:
    p = Path(path)
    if p.exists():
        return p
    for base in (Path.cwd(), REPO_ROOT, MAIN_REPO):
        cand = base / p
        if cand.exists():
            return cand
    return p


def _expand_jsonl_specs(
    specs: Sequence[Union[str, Path]], *, verbose: bool = True
) -> List[Path]:
    files: List[Path] = []
    for spec in specs:
        s = str(spec)
        base_candidates: List[Path] = []
        p = Path(s)
        if p.is_absolute():
            base_candidates.append(p)
        else:
            base_candidates.extend([Path.cwd() / p, REPO_ROOT / p, MAIN_REPO / p, p])
        matched: List[Path] = []
        has_glob = any(ch in s for ch in "*?[")
        if has_glob:
            for cand in base_candidates:
                matches = sorted(Path(x) for x in glob.glob(str(cand)))
                if matches:
                    matched.extend(matches)
                    break
        else:
            for cand in base_candidates:
                if cand.exists():
                    matched.append(cand)
                    break
        for m in matched:
            if m.is_dir():
                files.extend(sorted(m.glob("*.jsonl")))
            elif m.suffix.lower() in (".jsonl", ".json"):
                files.append(m)
    dedup: List[Path] = []
    seen: set = set()
    for f in files:
        key = str(f.resolve()) if f.exists() else str(f)
        if key in seen:
            continue
        seen.add(key)
        dedup.append(f)
    if verbose:
        print(
            f"[data] resolved {len(dedup)} JSONL file(s): "
            f"{[str(f) for f in dedup[:6]]}{' ...' if len(dedup) > 6 else ''}",
            flush=True,
        )
    return dedup


def _raw_block_count(ir: str) -> int:
    return len(_RAW_BLOCK_RE.findall(ir or ""))


def _record_hash(rec: Dict[str, Any]) -> str:
    h = rec.get("clif_hash")
    if h:
        return str(h)
    return sha256_clif_hash(str(rec.get("clif_ir", "")).strip("\n"))


# ---------------------------------------------------------------------------
# Dataset loading / strict splits
# ---------------------------------------------------------------------------


def load_jsonl_records(
    specs: Sequence[Union[str, Path]],
    *,
    max_records: int = 0,
    max_tokens_filter: int = 0,
    max_blocks_filter: int = 0,
    seed: int = 42,
    verbose: bool = True,
) -> List[Dict[str, Any]]:
    """Stream JSONL functions, dedup by clif_hash, deterministic reservoir sample."""
    files = _expand_jsonl_specs(specs, verbose=verbose)
    if not files:
        raise FileNotFoundError(f"No general CLIF JSONL files found for {list(specs)}")
    rng = random.Random(int(seed))
    seen: set = set()
    reservoir: List[Dict[str, Any]] = []
    eligible = 0
    records_seen = 0
    duplicates = 0
    filtered = 0
    missing_ir = 0
    for fp in files:
        with fp.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                records_seen += 1
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                ir = rec.get("clif_ir")
                if not ir or not isinstance(ir, str):
                    missing_ir += 1
                    continue
                ir_s = ir.strip("\n")
                h = str(rec.get("clif_hash") or sha256_clif_hash(ir_s))
                if h in seen:
                    duplicates += 1
                    continue
                seen.add(h)
                if max_tokens_filter > 0 and len(ir_s.split()) > int(max_tokens_filter):
                    filtered += 1
                    continue
                if max_blocks_filter > 0 and _raw_block_count(ir_s) > int(max_blocks_filter):
                    filtered += 1
                    continue
                rec = dict(rec)
                rec["clif_hash"] = h
                rec["clif_ir"] = ir_s
                if not rec.get("program"):
                    rec["program"] = rec.get("name") and fp.stem or fp.stem
                rec.setdefault("source_file", fp.name)
                eligible += 1
                if max_records <= 0 or len(reservoir) < int(max_records):
                    reservoir.append(rec)
                else:
                    j = rng.randint(0, eligible - 1)
                    if j < int(max_records):
                        reservoir[j] = rec
    if verbose:
        print(
            f"[data] loaded {len(reservoir)} records (seen={records_seen}, "
            f"unique={len(seen)}, dupes={duplicates}, filtered={filtered}, "
            f"missing_ir={missing_ir})",
            flush=True,
        )
    return reservoir


def split_general_records(
    records: Sequence[Dict[str, Any]],
    *,
    seed: int = 42,
    val_frac: float = 0.20,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, Any]]:
    """Strict hash-grouped train/val split per source domain (zero overlap)."""
    by_domain: Dict[str, List[Dict[str, Any]]] = {}
    for rec in records:
        dom = str(rec.get("source_domain", rec.get("source_kind", "general")))
        by_domain.setdefault(dom, []).append(rec)
    train: List[Dict[str, Any]] = []
    val: List[Dict[str, Any]] = []
    domain_counts: Dict[str, Any] = {}
    for dom in sorted(by_domain):
        arr = list(by_domain[dom])
        arr.sort(
            key=lambda r: hashlib.sha256(
                f"clif-general-split:{int(seed)}:{dom}:{_record_hash(r)}".encode(
                    "utf-8"
                )
            ).hexdigest()
        )
        n = len(arr)
        if n >= 5:
            n_val = max(1, min(n - 1, int(round(n * float(val_frac)))))
        elif n > 1:
            n_val = 1
        else:
            n_val = 0
        val.extend(arr[:n_val])
        train.extend(arr[n_val:])
        domain_counts[dom] = {
            "total": n,
            "train": n - n_val,
            "val": n_val,
        }
    tr_h = {_record_hash(r) for r in train}
    va_h = {_record_hash(r) for r in val}
    assert len(tr_h) == len(train), "duplicate clif_hash inside general train"
    assert len(va_h) == len(val), "duplicate clif_hash inside general val"
    assert tr_h.isdisjoint(va_h), "general train/val hash overlap!"
    info = {
        "method": "strict_hash_grouped_per_source_domain",
        "seed": int(seed),
        "val_frac": float(val_frac),
        "total_functions": len(records),
        "train_functions": len(train),
        "val_functions": len(val),
        "train_val_hash_overlap": 0,
        "domain_counts": domain_counts,
    }
    return train, val, info


def _resolve_milo_dir(data_dir: Union[str, Path]) -> Path:
    p = Path(data_dir)
    if p.exists() and p.is_dir():
        return p
    try:
        return resolve_clif_dir(data_dir)
    except FileNotFoundError:
        for base in (REPO_ROOT, MAIN_REPO):
            cand = base / p
            if cand.exists() and cand.is_dir():
                return cand
        raise


def _sample_program_records(
    fp: Path,
    *,
    max_n: int,
    max_tokens: int,
    max_blocks: int,
    seed: int,
) -> List[Dict[str, Any]]:
    """Deterministic reservoir sample + always keep longest eligible function."""
    program = fp.stem
    rng = random.Random((int(seed) * 1000003) ^ int(hashlib.sha256(program.encode()).hexdigest()[:8], 16))
    reservoir: List[Dict[str, Any]] = []
    seen: set = set()
    eligible = 0
    largest: Optional[Dict[str, Any]] = None
    largest_tokens = -1
    with fp.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            ir = rec.get("clif_ir")
            if not ir:
                continue
            ir_s = str(ir).strip("\n")
            h = str(rec.get("clif_hash") or sha256_clif_hash(ir_s))
            if h in seen:
                continue
            seen.add(h)
            raw_toks = len(ir_s.split())
            if max_tokens > 0 and raw_toks > int(max_tokens):
                continue
            if max_blocks > 0 and _raw_block_count(ir_s) > int(max_blocks):
                continue
            rec = dict(rec)
            rec["clif_hash"] = h
            rec["clif_ir"] = ir_s
            rec["program"] = program
            rec.setdefault("source_file", fp.name)
            eligible += 1
            if max_n <= 0 or len(reservoir) < int(max_n):
                reservoir.append(rec)
            else:
                j = rng.randint(0, eligible - 1)
                if j < int(max_n):
                    reservoir[j] = rec
            if raw_toks > largest_tokens:
                largest_tokens = raw_toks
                largest = rec
    if largest is not None and reservoir:
        hashes = {r["clif_hash"] for r in reservoir}
        if largest["clif_hash"] not in hashes:
            reservoir[-1] = largest
    return reservoir


def load_milo_records(
    *,
    data_dir: Union[str, Path],
    held_out_programs: Sequence[str] = DEFAULT_HELD_OUT_PROGRAMS,
    train_programs: Optional[Sequence[str]] = None,
    mode: str = "lopo",
    max_train_per_program: int = 64,
    max_val_per_program: int = 64,
    max_tokens: int = 16000,
    max_blocks: int = 384,
    seed: int = 42,
    verbose: bool = True,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, Any]]:
    """Load Milo corpus with strict program-disjoint LOPO split (or full release)."""
    corpus_dir = _resolve_milo_dir(data_dir)
    files = sorted(corpus_dir.glob("*.jsonl"))
    if not files:
        raise FileNotFoundError(f"No Milo CLIF *.jsonl files under {corpus_dir}")
    program_files = {fp.stem: fp for fp in files}
    mode_norm = str(mode or "lopo").strip().lower()
    if mode_norm == "full":
        train_prog_names = (
            list(train_programs)
            if train_programs is not None
            else sorted(program_files.keys())
        )
        val_prog_names: List[str] = []
        held_out_set: set = set()
    else:
        held_out_set = set(held_out_programs)
        missing_held = held_out_set - set(program_files)
        if missing_held:
            raise ValueError(
                f"held-out program(s) missing from {corpus_dir}: {sorted(missing_held)}"
            )
        if train_programs is None:
            train_prog_names = sorted(
                p for p in program_files if p not in held_out_set
            )
        else:
            train_prog_names = list(train_programs)
            missing_train = set(train_prog_names) - set(program_files)
            if missing_train:
                raise ValueError(
                    f"train program(s) missing from {corpus_dir}: {sorted(missing_train)}"
                )
        overlap = set(train_prog_names) & held_out_set
        if overlap:
            raise ValueError(f"program overlap train/held-out: {sorted(overlap)}")
        val_prog_names = [p for p in held_out_programs if p in program_files]
    train_records: List[Dict[str, Any]] = []
    val_records: List[Dict[str, Any]] = []
    program_stats: Dict[str, Any] = {}
    for prog in train_prog_names:
        recs = _sample_program_records(
            program_files[prog],
            max_n=max_train_per_program,
            max_tokens=max_tokens,
            max_blocks=max_blocks,
            seed=seed,
        )
        program_stats[prog] = {"split": "train", "used": len(recs)}
        train_records.extend(recs)
    for prog in val_prog_names:
        recs = _sample_program_records(
            program_files[prog],
            max_n=max_val_per_program,
            max_tokens=max_tokens,
            max_blocks=max_blocks,
            seed=seed + 17,
        )
        program_stats[prog] = {"split": "val", "used": len(recs)}
        val_records.extend(recs)
    if mode_norm != "full":
        val_hashes = {_record_hash(r) for r in val_records}
        train_records = [
            r for r in train_records if _record_hash(r) not in val_hashes
        ]
        train_hashes = {_record_hash(r) for r in train_records}
        assert len(train_hashes) == len(train_records)
        assert len(val_hashes) == len(val_records)
        assert train_hashes.isdisjoint(val_hashes), "Milo LOPO clif_hash leaked!"
        assert set(train_prog_names).isdisjoint(set(val_prog_names))
    else:
        train_hashes = {_record_hash(r) for r in train_records}
        val_hashes = set()
    info = {
        "corpus_dir": str(corpus_dir),
        "mode": mode_norm,
        "train_programs": list(train_prog_names),
        "held_out_programs": list(val_prog_names),
        "train_functions": len(train_records),
        "val_functions": len(val_records),
        "train_unique_hashes": len(train_hashes),
        "val_unique_hashes": len(val_hashes),
        "train_val_hash_overlap": 0,
        "program_stats": program_stats,
        "max_train_per_program": int(max_train_per_program),
        "max_val_per_program": int(max_val_per_program),
        "max_tokens_filter": int(max_tokens),
        "max_blocks_filter": int(max_blocks),
        "seed": int(seed),
    }
    if verbose:
        print(
            f"[milo] mode={mode_norm} programs train={len(train_prog_names)} "
            f"val={len(val_prog_names)} records train={len(train_records)} "
            f"val={len(val_records)}",
            flush=True,
        )
    return train_records, val_records, info


# ---------------------------------------------------------------------------
# MCA calibration / cost labels / example construction
# ---------------------------------------------------------------------------


def _try_load_calibration() -> Optional[Dict[str, Any]]:
    try:
        from model.harvest_general_clif import (
            load_or_build_mca_calibration,
            resolve_mca_calibration_path,
        )

        cal_path = resolve_mca_calibration_path(None)
        if not Path(cal_path).exists():
            return None
        return load_or_build_mca_calibration(cal_path)
    except Exception:
        return None


def _cost_target_5_from_rec(
    rec: Dict[str, Any],
    canon: Any,
    calibration: Optional[Dict[str, Any]],
    *,
    is_milo: bool,
) -> List[float]:
    num_insts = int(rec.get("num_insts") or canon.num_insts or 0)
    num_branches = int(rec.get("num_branches") or canon.num_branches or 0)
    peak_live = int(rec.get("peak_live_max") or canon.peak_live_max or 0)
    code_bytes = rec.get("code_bytes")
    if code_bytes is None:
        code_bytes = rec.get("est_code_bytes")
    if code_bytes is None and calibration is not None:
        try:
            from model.harvest_general_clif import estimate_function_labels

            lbl = estimate_function_labels(canon, calibration)
            code_bytes = lbl.get("est_code_bytes", 1)
        except Exception:
            code_bytes = None
    if code_bytes is None:
        code_bytes = max(1, num_insts * 4 + int(canon.num_blocks) * 2)
    mca_cycles = rec.get("mca_cycles")
    if mca_cycles is None and calibration is not None:
        try:
            from model.harvest_general_clif import estimate_function_labels

            lbl = estimate_function_labels(canon, calibration)
            mca_cycles = lbl.get("mca_cycles", None)
        except Exception:
            mca_cycles = None
    if mca_cycles is None:
        mca_cycles = max(1.0, float(num_insts))
    return [
        float(math.log1p(max(0.0, float(code_bytes)))),
        float(math.log1p(max(0.0, float(mca_cycles)))),
        float(math.log1p(max(0, num_insts))),
        float(math.log1p(max(0, num_branches))),
        float(math.log1p(max(0, peak_live))),
    ]


def build_examples(
    records: Sequence[Dict[str, Any]],
    tokenizer: ClifTokenizerV2,
    *,
    max_block_tokens: int = 64,
    calibration: Optional[Dict[str, Any]] = None,
    is_milo: bool = False,
    max_blocks_filter: int = 384,
    verbose: bool = True,
    tag: str = "examples",
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    examples: List[Dict[str, Any]] = []
    kept_records: List[Dict[str, Any]] = []
    t0 = time.perf_counter()
    skipped = 0
    for idx, rec in enumerate(records):
        canon, graph = _prepare_graph(rec, tokenizer, int(max_block_tokens))
        if max_blocks_filter > 0 and canon.num_blocks > int(max_blocks_filter):
            skipped += 1
            continue
        cost_target = _cost_target_5_from_rec(
            rec, canon, calibration, is_milo=is_milo
        )
        examples.append(
            {
                "clif_hash": _record_hash(rec),
                "source_domain": str(
                    rec.get(
                        "source_domain",
                        "milo/" + str(rec.get("program", "milo"))
                        if is_milo
                        else "general",
                    )
                ),
                "program": str(
                    rec.get(
                        "program",
                        "milo" if is_milo else "general",
                    )
                ),
                "graph_orig": graph,
                "cost_target": cost_target,
                "num_insts": int(rec.get("num_insts") or canon.num_insts),
                "num_blocks": int(canon.num_blocks),
                "num_branches": int(rec.get("num_branches") or canon.num_branches),
                "num_calls": int(canon.num_calls),
                "num_loads": int(canon.num_loads),
                "num_stores": int(canon.num_stores),
                "peak_live_max": int(rec.get("peak_live_max") or canon.peak_live_max),
                "canonical_token_count": int(canon.canonical_token_count),
                "alias_lines_removed": int(canon.alias_lines_removed),
            }
        )
        kept_records.append(rec)
        if verbose and ((idx + 1) % 1000 == 0 or idx + 1 == len(records)):
            print(
                f"  [{tag}] prepared {idx + 1}/{len(records)} "
                f"(kept={len(examples)}, skipped_blocks={skipped}) "
                f"elapsed={time.perf_counter() - t0:.1f}s",
                flush=True,
            )
    if verbose and len(records) < 1000:
        print(
            f"  [{tag}] prepared {len(examples)}/{len(records)} "
            f"elapsed={time.perf_counter() - t0:.2f}s",
            flush=True,
        )
    return examples, kept_records


def build_rewrite_pair_examples(
    records: Sequence[Dict[str, Any]],
    tokenizer: ClifTokenizerV2,
    *,
    max_pairs: int = 4000,
    max_block_tokens: int = 64,
    calibration: Optional[Dict[str, Any]] = None,
    is_milo: bool = False,
    workers: int = 1,
    seed: int = 42,
    verbose: bool = True,
    tag: str = "rewrite-pairs",
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Generate real `clif_superopt` rewrite pairs for JEPA/IDM/benefit training."""
    if max_pairs <= 0 or not records:
        return [], {"selected": 0, "changed": 0, "pairs": 0}
    arr = list(records)
    rng = random.Random(int(seed))
    if len(arr) > int(max_pairs):
        idxs = sorted(rng.sample(range(len(arr)), int(max_pairs)))
        arr = [arr[i] for i in idxs]
    t0 = time.perf_counter()
    # Rewrite records preserving required fields.
    rewrite_inputs = []
    for rec in arr:
        r2 = dict(rec)
        if not r2.get("clif_hash"):
            r2["clif_hash"] = _record_hash(r2)
        rewrite_inputs.append(r2)
    rw_outputs = rewrite_clif_records(
        rewrite_inputs, workers=workers if workers and workers > 0 else None
    )
    pairs: List[Dict[str, Any]] = []
    changed_cnt = 0
    for rec, rw in zip(rewrite_inputs, rw_outputs):
        orig_ir = str(rec.get("clif_ir", "")).strip("\n")
        rw_ir = str(rw.get("clif_ir", "")).strip("\n")
        changed = bool(rw.get("rewrites_applied")) and rw_ir != orig_ir
        canon_orig, graph_orig = _prepare_graph(rec, tokenizer, int(max_block_tokens))
        if changed:
            changed_cnt += 1
            canon_rw = canonicalize_clif_v2(rw_ir)
            graph_rw = preprocess_canonical_graph(
                canon_rw, tokenizer, max_block_tokens=int(max_block_tokens)
            )
        else:
            canon_rw = canon_orig
            graph_rw = graph_orig
        action_vec = _action_vec_v4_from_rewrites(rw.get("rewrites_applied", []))
        if changed and sum(action_vec) == 0.0:
            action_vec[CLIF_V4_ACTION_NAMES.index("dead_prune")] = 1.0
        orig_insts = max(int(canon_orig.num_insts), 1)
        rw_insts = int(canon_rw.num_insts)
        code_reduction_ratio = max(
            0.0, min(1.0, (orig_insts - rw_insts) / float(orig_insts))
        )
        orig_branches = int(canon_orig.num_branches)
        branches_removed = int(rw.get("branches_removed", 0))
        branch_reduction_ratio = (
            max(0.0, min(1.0, branches_removed / float(max(orig_branches, 1))))
            if orig_branches > 0
            else 0.0
        )
        n_rewrites = len(rw.get("rewrites_applied", []) or [])
        high_impact = (
            1.0
            if (
                branch_reduction_ratio >= 0.15
                or (code_reduction_ratio >= 0.10 and n_rewrites >= 2)
                or branches_removed >= 3
            )
            else 0.0
        )
        cost_target = _cost_target_5_from_rec(
            rec, canon_orig, calibration, is_milo=is_milo
        )
        pairs.append(
            {
                "clif_hash": _record_hash(rec),
                "graph_orig": graph_orig,
                "graph_rw": graph_rw,
                "action_vec_v4": action_vec,
                "benefit_target": [
                    float(code_reduction_ratio),
                    float(branch_reduction_ratio),
                    float(high_impact),
                ],
                "cost_target": cost_target,
                "changed": bool(changed),
                "rewrites_count": int(n_rewrites),
                "branches_removed": int(branches_removed),
            }
        )
    info = {
        "selected": len(rewrite_inputs),
        "changed": changed_cnt,
        "pairs": len(pairs),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "workers": int(workers or 0),
    }
    if verbose:
        print(
            f"[{tag}] selected={info['selected']} changed={info['changed']} "
            f"elapsed={info['elapsed_s']}s",
            flush=True,
        )
    return pairs, info


# ---------------------------------------------------------------------------
# Evaluation / health / checkpoint helpers
# ---------------------------------------------------------------------------


@torch.no_grad()
def evaluate_examples(
    model: ClifGraphJepaModel,
    examples: Sequence[Dict[str, Any]],
    *,
    device: torch.device,
    batch_size: int = 16,
    tag: str = "eval",
    verbose: bool = False,
) -> Dict[str, Any]:
    if not examples:
        return {"n_val": 0, "health": representation_health(torch.zeros(0, 1))}
    model.eval()
    cost_chunks: List[np.ndarray] = []
    target_chunks: List[np.ndarray] = []
    z_chunks: List[torch.Tensor] = []
    for start in range(0, len(examples), max(1, int(batch_size))):
        batch = list(examples[start : start + max(1, int(batch_size))])
        graphs = [ex["graph_orig"] for ex in batch]
        enc = encode_graph_batch(model, graphs, device)
        z = enc["z"]
        cost = model.cost_head(z)
        cost_chunks.append(cost.detach().float().cpu().numpy())
        target_chunks.append(
            np.asarray([ex["cost_target"] for ex in batch], dtype=np.float32)
        )
        z_chunks.append(z.detach().float().cpu())
    cost_pred = np.concatenate(cost_chunks, axis=0)
    cost_target = np.concatenate(target_chunks, axis=0)
    z_all = torch.cat(z_chunks, dim=0)
    names = COST_NAMES_5[: cost_pred.shape[1]]
    metrics: Dict[str, Any] = {"n_val": len(examples)}
    for dim, name in enumerate(names):
        p = cost_pred[:, dim]
        t = cost_target[:, dim]
        metrics[f"{name}_log_mae"] = round(float(np.abs(p - t).mean()), 6)
        metrics[f"{name}_pairwise_acc_pct"] = (
            round(100.0 * _pairwise_acc_np(p, t, min_gap=0.20), 4)
            if len(p) >= 2
            else 0.0
        )
    health = representation_health(z_all)
    metrics["health"] = health
    metrics["effective_rank"] = health["effective_rank"]
    metrics["dead_dims"] = health["dead_dims_frac"]
    if verbose:
        print(
            f"[{tag}] n={len(examples)} "
            f"{names[0]}_mae={metrics[f'{names[0]}_log_mae']:.4f} "
            f"{names[0]}_acc={metrics[f'{names[0]}_pairwise_acc_pct']:.1f}% "
            f"eff_rank={health['effective_rank']:.2f} "
            f"dead_dims={health['dead_dims_frac']:.3f}",
            flush=True,
        )
    return metrics


def _pair_pos_weight(pair_examples: Sequence[Dict[str, Any]], device: torch.device) -> torch.Tensor:
    if not pair_examples:
        return torch.ones(NUM_ACTIONS_GRAPH, dtype=torch.float32, device=device)
    labels = np.asarray(
        [ex["action_vec_v4"] for ex in pair_examples if ex.get("changed")],
        dtype=np.float64,
    )
    if labels.size == 0:
        return torch.ones(NUM_ACTIONS_GRAPH, dtype=torch.float32, device=device)
    pos = labels.sum(axis=0)
    neg = labels.shape[0] - pos
    pw = np.clip(neg / np.maximum(pos, 1.0), 0.25, 8.0)
    return torch.tensor(pw, dtype=torch.float32, device=device)


def _init_model_weights_from_checkpoint(
    model: ClifGraphJepaModel,
    init_ckpt: Union[str, Path],
    *,
    verbose: bool = True,
) -> Dict[str, Any]:
    path = _resolve_any_path(init_ckpt)
    if not path.exists():
        if verbose:
            print(f"[init] init checkpoint not found: {init_ckpt}; using fresh init", flush=True)
        return {"loaded": False}
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    src_sd = ckpt.get("state_dict") or ckpt.get("model_state_dict") or {}
    dst_sd = model.state_dict()
    matched = {}
    skipped = []
    for k, v in src_sd.items():
        if k in dst_sd and tuple(dst_sd[k].shape) == tuple(v.shape):
            matched[k] = v
        else:
            skipped.append(k)
    model.load_state_dict(matched, strict=False)
    info = {
        "loaded": True,
        "init_ckpt": str(path),
        "matched_tensors": len(matched),
        "skipped_tensors": len(skipped),
        "skipped_keys_sample": skipped[:8],
    }
    if verbose:
        print(
            f"[init] copied {len(matched)} compatible tensors from {path} "
            f"(skipped {len(skipped)} shape/key mismatches)",
            flush=True,
        )
    return info


def _save_stage_checkpoint(
    stage: str,
    out_dir: Path,
    model: ClifGraphJepaModel,
    tokenizer: ClifTokenizerV2,
    optimizer: torch.optim.Optimizer,
    scheduler: Any,
    *,
    step: int,
    history: List[Dict[str, Any]],
    metadata: Dict[str, Any],
    final: bool = False,
) -> Dict[str, str]:
    latest_path = out_dir / f"{stage}_latest.pt"
    state_path = out_dir / f"{stage}_train_state.pt"
    meta = copy.deepcopy(metadata)
    meta.update(
        {
            "stage": stage,
            "step": int(step),
            "history_tail": history[-5:],
            "saved_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
    )
    save_clif_g_jepa_checkpoint(latest_path, model, tokenizer, metadata=meta)
    torch.save(
        {
            "stage": stage,
            "step": int(step),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "history": history,
            "model_checkpoint": str(latest_path),
        },
        state_path,
    )
    out_paths = {"latest": str(latest_path), "train_state": str(state_path)}
    if final:
        final_path = out_dir / f"{stage}_final.pt"
        # Copy via load/save so metadata is identical and file is standalone.
        torch.save(
            {
                **torch.load(latest_path, map_location="cpu", weights_only=False),
                "metadata": meta,
            },
            final_path,
        )
        out_paths["final"] = str(final_path)
    return out_paths


def _check_health(
    health: Dict[str, float],
    *,
    step: int,
    warmup: int,
    bad_streak: int,
    abort: bool,
    sample_n: int = 16,
) -> Tuple[int, bool]:
    # Effective rank of a centered batch is at most min(sample_n - 1, d_model).
    min_rank = 1.5 if int(sample_n) >= 4 else max(0.5, 0.4 * max(1, int(sample_n) - 1))
    collapsed = (
        float(health.get("dead_dims_frac", 0.0)) > 0.1
        or float(health.get("effective_rank", 0.0)) < min_rank
    )
    if not collapsed:
        return 0, False
    bad_streak += 1
    print(
        f"  [health warning step {step}] representation collapse risk: "
        f"effective_rank={health.get('effective_rank')} "
        f"dead_dims={health.get('dead_dims_frac')}",
        flush=True,
    )
    should_abort = (
        bool(abort) and step >= int(warmup) and bad_streak >= 3
    )
    return bad_streak, should_abort


# ---------------------------------------------------------------------------
# Core training stage
# ---------------------------------------------------------------------------


def run_training_stage(
    stage: str,
    model: ClifGraphJepaModel,
    tokenizer: ClifTokenizerV2,
    train_examples: Sequence[Dict[str, Any]],
    val_examples: Sequence[Dict[str, Any]],
    pair_examples: Sequence[Dict[str, Any]],
    *,
    out_dir: Path,
    steps: int,
    batch_size: int = 16,
    grad_accum: int = 1,
    lr: float = 3e-4,
    device: torch.device,
    seed: int = 42,
    deadline: Optional[float] = None,
    resume: bool = True,
    ckpt_every: int = 500,
    use_bf16: bool = True,
    pair_batch_size: int = 8,
    mask_ratio: float = 0.15,
    health_abort: bool = True,
    health_warmup_steps: int = 10,
    on_checkpoint: Optional[Callable[[], None]] = None,
    verbose: bool = True,
    stage_metadata: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Train (or resume) one stage with budget guard + step checkpointing."""
    if not train_examples:
        raise ValueError(f"{stage}: cannot train on empty train split")
    out_dir.mkdir(parents=True, exist_ok=True)
    latest_path = out_dir / f"{stage}_latest.pt"
    state_path = out_dir / f"{stage}_train_state.pt"
    start_step = 0
    history: List[Dict[str, Any]] = []
    resumed = False
    if resume and latest_path.exists() and state_path.exists():
        # Load model weights into the provided model object.
        loaded_model, _, ck = load_clif_g_jepa_checkpoint(latest_path, device)
        model.load_state_dict(loaded_model.state_dict(), strict=True)
        model.to(device)
        state = torch.load(state_path, map_location="cpu", weights_only=False)
        start_step = int(state.get("step", 0))
        history = list(state.get("history", []))
        resumed = True
        if verbose:
            print(
                f"[{stage}] RESUMED from step {start_step} ({latest_path}); "
                f"target total steps={steps}",
                flush=True,
            )

    trainable = [p for p in model.parameters() if p.requires_grad]
    if not trainable:
        raise RuntimeError(f"{stage}: no trainable parameters")
    optimizer = torch.optim.AdamW(trainable, lr=float(lr), weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, int(steps))
    )
    if resumed:
        state = torch.load(state_path, map_location="cpu", weights_only=False)
        try:
            optimizer.load_state_dict(state["optimizer"])
        except Exception as e:
            if verbose:
                print(f"[{stage}] optimizer state load warning: {e}", flush=True)
        try:
            scheduler.load_state_dict(state["scheduler"])
        except Exception as e:
            if verbose:
                print(f"[{stage}] scheduler state load warning: {e}", flush=True)
        if verbose:
            print(
                f"[{stage}] resume state loaded (step={start_step}, "
                f"history_len={len(history)})",
                flush=True,
            )

    pair_pos_weight = _pair_pos_weight(pair_examples, device)
    changed_pairs = [
        ex for ex in pair_examples if ex.get("changed") and sum(ex["action_vec_v4"]) > 0
    ] or list(pair_examples)
    n_train = len(train_examples)
    bs = max(1, min(int(batch_size), n_train))
    ga = max(1, int(grad_accum))
    pair_bs = max(1, min(int(pair_batch_size), len(changed_pairs))) if changed_pairs else 0
    autocast_enabled = bool(use_bf16 and device.type == "cuda")
    t0 = time.perf_counter()
    log_every = max(1, int(steps) // 10)
    bad_streak = 0
    stopped_by_budget = False
    steps_run = 0
    last_losses: Dict[str, float] = {}
    last_health: Dict[str, float] = {}
    last_saved_step = start_step
    meta_base = dict(stage_metadata or {})
    n_steps_total = int(steps)

    if start_step >= n_steps_total:
        if verbose:
            print(f"[{stage}] already at step {start_step} >= {steps}; skipping.", flush=True)
        eval_metrics = (
            evaluate_examples(
                model, val_examples, device=device, batch_size=max(8, bs), tag=f"{stage}-val"
            )
            if val_examples
            else {}
        )
        return {
            "stage": stage,
            "start_step": start_step,
            "final_step": start_step,
            "steps_run": 0,
            "resumed": resumed,
            "stopped_by_budget": False,
            "last_losses": last_losses,
            "last_health": last_health,
            "eval": eval_metrics,
            "history": history,
            "latest_checkpoint": str(latest_path),
            "final_checkpoint": str(
                out_dir / f"{stage}_final.pt"
                if (out_dir / f"{stage}_final.pt").exists()
                else latest_path
            ),
        }

    for step in range(start_step + 1, n_steps_total + 1):
        if deadline is not None and time.time() >= deadline:
            stopped_by_budget = True
            if verbose:
                print(
                    f"[{stage}] wall-clock budget reached at step {step - 1}; "
                    "saving checkpointed state.",
                    flush=True,
                )
            break
        model.train()
        optimizer.zero_grad(set_to_none=True)
        step_loss = 0.0
        step_parts: Dict[str, float] = {}
        z_last: Optional[torch.Tensor] = None
        for ga_i in range(ga):
            rng = random.Random(int(seed) + int(step) * 1009 + ga_i * 97)
            idxs = [rng.randrange(n_train) for _ in range(bs)]
            batch = [train_examples[i] for i in idxs]
            graphs = [ex["graph_orig"] for ex in batch]
            cost_target = torch.tensor(
                [ex["cost_target"] for ex in batch],
                dtype=torch.float32,
                device=device,
            )
            ctx = (
                torch.autocast(device_type="cuda", dtype=torch.bfloat16)
                if autocast_enabled
                else torch.autocast(device_type="cpu", enabled=False)
            )
            with ctx:
                enc = encode_graph_batch(model, graphs, device)
                z = enc["z"]
                cost_pred = model.cost_head(z)
                loss_smooth, loss_rank = _cost_loss(cost_pred, cost_target)
                vreg = model.vicreg(z)
                loss_vicreg = vreg["variance"] + vreg["covariance"]
                loss = loss_smooth + 0.5 * loss_rank + 2.0 * loss_vicreg

                # Masked-block / contrastive JEPA objective (no truncation).
                loss_masked = z.sum() * 0.0
                if mask_ratio and float(mask_ratio) > 0.0 and bs >= 1:
                    enc_m = encode_graph_batch(
                        model, graphs, device, mask_ratio=float(mask_ratio)
                    )
                    z_m = enc_m["z"]
                    z_t = z.detach()
                    cos_loss = (1.0 - F.cosine_similarity(z_m, z_t)).mean()
                    mse_loss = F.mse_loss(z_m, z_t)
                    if bs >= 2:
                        zn_m = F.normalize(z_m, dim=-1)
                        zn_t = F.normalize(z_t, dim=-1)
                        logits_c = (zn_m @ zn_t.T) / 0.1
                        labels_c = torch.arange(bs, device=device)
                        infonce = F.cross_entropy(logits_c, labels_c)
                    else:
                        infonce = z_m.sum() * 0.0
                    loss_masked = 2.0 * cos_loss + 0.25 * mse_loss + 0.1 * infonce
                    loss = loss + 0.5 * loss_masked

                # Real CLIF rewrite-pair JEPA + IDM + benefit supervision.
                loss_pair_jepa = z.sum() * 0.0
                loss_idm = z.sum() * 0.0
                loss_benefit = z.sum() * 0.0
                if pair_bs > 0:
                    p_rng = random.Random(int(seed) + int(step) * 7919 + ga_i * 31 + 13)
                    p_idxs = [p_rng.randrange(len(changed_pairs)) for _ in range(pair_bs)]
                    p_batch = [changed_pairs[i] for i in p_idxs]
                    act = torch.tensor(
                        [ex["action_vec_v4"] for ex in p_batch],
                        dtype=torch.float32,
                        device=device,
                    )
                    ben_tgt = torch.tensor(
                        [ex["benefit_target"] for ex in p_batch],
                        dtype=torch.float32,
                        device=device,
                    )
                    p_graphs_orig = [ex["graph_orig"] for ex in p_batch]
                    p_graphs_rw = [ex["graph_rw"] for ex in p_batch]
                    enc_po = encode_graph_batch(model, p_graphs_orig, device)
                    z_po = enc_po["z"]
                    with torch.no_grad():
                        enc_pr = encode_graph_batch(model, p_graphs_rw, device)
                        z_pr = enc_pr["z"].detach()
                    delta, z_pred = model.action_delta(z_po, act)
                    true_delta = z_pr - z_po.detach()
                    loss_pair_jepa = (
                        2.0 * (1.0 - F.cosine_similarity(z_pred, z_pr)).mean()
                        + 0.25 * F.mse_loss(z_pred, z_pr)
                        + 0.1 * F.mse_loss(delta, true_delta)
                    )
                    idm_logits = model.idm(z_po, z_pr)
                    loss_idm = F.binary_cross_entropy_with_logits(
                        idm_logits, act, pos_weight=pair_pos_weight
                    )
                    ben_out = model.benefit_head(z_po)
                    loss_benefit = _benefit_loss(
                        ben_out,
                        ben_tgt,
                        pos_weight=torch.tensor([1.0], device=device),
                    )
                    loss = (
                        loss
                        + 0.8 * loss_pair_jepa
                        + 1.0 * loss_idm
                        + 0.5 * loss_benefit
                    )
                loss = loss / float(ga)
            loss.backward()
            step_loss += float(loss.detach().item())
            z_last = z.detach()
            step_parts = {
                "cost": float(loss_smooth.detach().item()),
                "cost_rank": float(loss_rank.detach().item()),
                "vicreg": float(loss_vicreg.detach().item()),
                "masked_jepa": float(loss_masked.detach().item()),
                "pair_jepa": float(loss_pair_jepa.detach().item()),
                "idm": float(loss_idm.detach().item()),
                "benefit": float(loss_benefit.detach().item()),
            }
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        optimizer.step()
        scheduler.step()
        steps_run += 1
        last_saved_step = step
        health = (
            representation_health(z_last.cpu())
            if z_last is not None and z_last.shape[0] >= 2
            else dict(last_health)
        )
        if health:
            last_health = health
        last_losses = {"loss": step_loss, **step_parts}
        history.append(
            {
                "step": int(step),
                "loss": round(step_loss, 6),
                **{k: round(v, 6) for k, v in step_parts.items()},
                "health": last_health,
                "elapsed_s": round(time.perf_counter() - t0, 3),
            }
        )
        if health:
            bad_streak, should_abort = _check_health(
                health,
                step=step,
                warmup=health_warmup_steps,
                bad_streak=bad_streak,
                abort=health_abort,
                sample_n=bs,
            )
            if should_abort:
                raise RuntimeError(
                    f"{stage}: aborted due to representation collapse at step {step} "
                    f"(effective_rank={health.get('effective_rank')}, "
                    f"dead_dims={health.get('dead_dims_frac')})"
                )
        if verbose and (step == start_step + 1 or step % log_every == 0 or step == n_steps_total):
            print(
                f"  [{stage} step {step:5d}/{n_steps_total}] "
                f"loss={step_loss:.4f} cost={step_parts.get('cost', 0.0):.3f} "
                f"vicreg={step_parts.get('vicreg', 0.0):.3f} "
                f"masked={step_parts.get('masked_jepa', 0.0):.3f} "
                f"idm={step_parts.get('idm', 0.0):.3f} "
                f"ben={step_parts.get('benefit', 0.0):.3f} "
                f"eff_rank={last_health.get('effective_rank', 0.0):.2f} "
                f"dead_dims={last_health.get('dead_dims_frac', 0.0):.3f} "
                f"elapsed={time.perf_counter() - t0:.1f}s",
                flush=True,
            )
        if ckpt_every > 0 and step % int(ckpt_every) == 0:
            _save_stage_checkpoint(
                stage,
                out_dir,
                model,
                tokenizer,
                optimizer,
                scheduler,
                step=step,
                history=history,
                metadata={
                    **meta_base,
                    "steps_target": n_steps_total,
                    "resumed": resumed,
                    "last_losses": last_losses,
                    "last_health": last_health,
                },
                final=False,
            )
            if on_checkpoint is not None:
                on_checkpoint()

    # Final save always (including budget-stop).
    eval_metrics = (
        evaluate_examples(
            model,
            val_examples,
            device=device,
            batch_size=max(8, bs),
            tag=f"{stage}-val",
            verbose=verbose,
        )
        if val_examples
        else {}
    )
    saved = _save_stage_checkpoint(
        stage,
        out_dir,
        model,
        tokenizer,
        optimizer,
        scheduler,
        step=last_saved_step,
        history=history,
        metadata={
            **meta_base,
            "steps_target": n_steps_total,
            "resumed": resumed,
            "stopped_by_budget": stopped_by_budget,
            "last_losses": last_losses,
            "last_health": last_health,
            "eval": eval_metrics,
        },
        final=True,
    )
    if on_checkpoint is not None:
        on_checkpoint()
    return {
        "stage": stage,
        "start_step": start_step,
        "final_step": last_saved_step,
        "steps_run": steps_run,
        "resumed": resumed,
        "stopped_by_budget": stopped_by_budget,
        "last_losses": last_losses,
        "last_health": last_health,
        "eval": eval_metrics,
        "history": history,
        "latest_checkpoint": saved["latest"],
        "final_checkpoint": saved.get("final", saved["latest"]),
    }


# ---------------------------------------------------------------------------
# Stage A / Stage B builders
# ---------------------------------------------------------------------------


def _configure_stage_b_trainable(
    model: ClifGraphJepaModel,
    *,
    adapt_mode: str,
    top_layers: int,
) -> Dict[str, Any]:
    mode = str(adapt_mode or "head_top").strip().lower()
    if mode == "full":
        for p in model.parameters():
            p.requires_grad = True
        return {"adapt_mode": "full", "trainable_params": sum(p.numel() for p in model.parameters())}
    for p in model.parameters():
        p.requires_grad = False
    prefixes = (
        "cost_head.",
        "benefit_head.",
        "idm.",
        "action_delta.",
        "readout_proj.",
        "readout_norm.",
        "cfg_norm.",
    )
    for name, p in model.named_parameters():
        if name.startswith(prefixes):
            p.requires_grad = True
    n_cfg = len(model.cfg_layers)
    k = max(0, min(int(top_layers), n_cfg))
    for li in range(max(0, n_cfg - k), n_cfg):
        for p in model.cfg_layers[li].parameters():
            p.requires_grad = True
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {
        "adapt_mode": "head_top",
        "top_cfg_layers": k,
        "trainable_params": int(trainable),
    }


def _build_manifest_snippet(
    *,
    preset: str,
    final_ckpt: Path,
    remote_path: Optional[str],
    report_summary: Dict[str, Any],
    cfg_dict: Dict[str, Any],
    params: int,
) -> Dict[str, Any]:
    sha = _safe_sha256_file(final_ckpt)
    size_bytes = final_ckpt.stat().st_size
    artifact = {
        "local_path": str(final_ckpt),
        "modal_volume_path": remote_path
        or f"{VOL_NAME}:{final_ckpt}",
        "size_bytes": int(size_bytes),
        "sha256": sha,
        "params": int(params),
        "config": cfg_dict,
        "val_metrics": report_summary.get("stage_b_eval", {}),
        "note": (
            f"CLIF-G-JEPA v5 foundation ({preset}) pretrained on General Arbitrary-CLIF "
            f"+ Milo specialist adaptation + hardware DPO. Trained by "
            f"model/train_modal_clif_g_jepa.py."
        ),
    }
    return {
        "release": {
            "version": f"v5-clif-g-jepa-{preset}",
            "git_commit": _current_git_commit(),
            "artifacts": {"clif_g_jepa_modal_foundation": artifact},
        },
        "artifact": artifact,
    }


def _current_git_commit() -> str:
    try:
        import subprocess

        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(REPO_ROOT),
            stderr=subprocess.DEVNULL,
        )
        return out.decode("utf-8").strip()
    except Exception:
        return "unknown"


# ---------------------------------------------------------------------------
# Local dry-run (real 10-step Stage A -> save -> resume -> Stage B -> selector)
# ---------------------------------------------------------------------------


def _build_dry_run_pairs(
    train_records: Sequence[Dict[str, Any]],
    tokenizer: ClifTokenizerV2,
    *,
    max_pairs: int = 8,
    max_block_tokens: int = 64,
    calibration: Optional[Dict[str, Any]] = None,
    verbose: bool = True,
) -> List[Dict[str, Any]]:
    """Build real-schema hardware preference pairs from real rewrite deltas.

    Uses actual `clif_superopt` baseline vs v5_full rewrites on real Milo
    functions; hardware delta fields are deterministic smoke values (local
    dry-run has no perf counters), preserving the exact
    `model/clif_autotune.py` preference pair schema.
    """
    records: List[Dict[str, Any]] = []
    outputs_base: List[Dict[str, Any]] = []
    outputs_win: List[Dict[str, Any]] = []
    for rec in list(train_records):
        if len(records) >= max_pairs:
            break
        ir = str(rec.get("clif_ir", "")).strip("\n")
        base_out = {
            "fn_id": rec.get("fn_id", 0),
            "name": str(rec.get("name", "")),
            "clif_hash": _record_hash(rec),
            "clif_ir": ir,
            "rewrites_applied": [],
            "branches_removed": 0,
            "loads_removed": 0,
        }
        win_map = {_record_hash(rec): get_v5_profile_mask("v5_full")}
        win_out = rewrite_clif_records(
            [rec], workers=1, per_fn_config=win_map
        )[0]
        records.append(rec)
        outputs_base.append(base_out)
        outputs_win.append(win_out)
    pairs: List[Dict[str, Any]] = []
    delta_cycle = 5.0
    delta_brm = 9.0
    delta_bytes = 14.0
    for rec, b_out, w_out in zip(records, outputs_base, outputs_win):
        if str(b_out.get("clif_ir", "")).strip() == str(w_out.get("clif_ir", "")).strip():
            continue
        pairs.append(
            {
                "clif_hash": _record_hash(rec),
                "clif_ir": str(rec.get("clif_ir", "")).strip("\n"),
                "winner_profile": "v5_full",
                "loser_profile": "baseline",
                "delta_cycles_pct": float(delta_cycle),
                "delta_brmiss_pct": float(delta_brm),
                "delta_bytes": float(delta_bytes),
                "delta_insns_pct": float(delta_bytes / 2.0),
                "source": "dry_run_real_rewrite_delta_smoke",
            }
        )
        delta_cycle += 1.5
        delta_brm += 2.0
        delta_bytes += 1.0
    if not pairs:
        # Fallback: all selected real functions with smoke schema deltas.
        for i, rec in enumerate(records):
            pairs.append(
                {
                    "clif_hash": _record_hash(rec),
                    "clif_ir": str(rec.get("clif_ir", "")).strip("\n"),
                    "winner_profile": "v5_full",
                    "loser_profile": "baseline",
                    "delta_cycles_pct": 3.0 + i,
                    "delta_brmiss_pct": 6.0 + i,
                    "delta_bytes": 10.0 + i,
                    "delta_insns_pct": 2.0 + i,
                    "source": "dry_run_smoke_schema",
                }
            )
    if verbose:
        print(
            f"[dry-run] built {len(pairs)} hardware-DPO preference pairs "
            f"(real rewrite deltas on {len(records)} functions)",
            flush=True,
        )
    return pairs


def run_local_dry_run(args: Any) -> Dict[str, Any]:
    """Real local `$0` dry run proving Stage A/B/resume/selector end-to-end."""
    t0 = time.perf_counter()
    out_dir = Path(args.out_dir or "/tmp/opencode/clif_g_jepa_modal_dryrun")
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = resolve_device(getattr(args, "device", "auto") or "auto")
    print(
        f"[dry-run] device={dev} out_dir={out_dir} preset=small "
        f"budget=$0 local",
        flush=True,
    )
    seed = int(getattr(args, "seed", 42) or 42)
    tokenizer = ClifTokenizerV2()
    calibration = _try_load_calibration()

    # --- Local small corpora (real data, tiny slices for <20s wall clock) ----
    general_paths: List[Union[str, Path]] = []
    for spec in DEFAULT_GENERAL_LOCAL_PATTERNS:
        p = _resolve_any_path(spec)
        if p.exists():
            general_paths.append(p)
    if not general_paths:
        raise FileNotFoundError(
            "Local general CLIF corpus not found for dry run "
            f"(checked {DEFAULT_GENERAL_LOCAL_PATTERNS} under {REPO_ROOT} and {MAIN_REPO})"
        )
    general_records = load_jsonl_records(
        general_paths,
        max_records=int(getattr(args, "dry_general_records", 16) or 16),
        max_tokens_filter=1800,
        max_blocks_filter=48,
        seed=seed,
        verbose=False,
    )
    if len(general_records) < 4:
        # Relax filter if the first slice happened to be dense.
        general_records = load_jsonl_records(
            general_paths,
            max_records=16,
            max_tokens_filter=4000,
            max_blocks_filter=80,
            seed=seed,
            verbose=False,
        )
    gen_train_recs, gen_val_recs, gen_split_info = split_general_records(
        general_records, seed=seed, val_frac=0.25
    )
    if not gen_train_recs:
        gen_train_recs, gen_val_recs = list(general_records), []
    gen_train_examples, gen_train_kept = build_examples(
        gen_train_recs, tokenizer, max_blocks_filter=256, calibration=calibration,
        is_milo=False, verbose=False, tag="dry-gen-train",
    )
    gen_val_examples, _ = build_examples(
        gen_val_recs, tokenizer, max_blocks_filter=256, calibration=calibration,
        is_milo=False, verbose=False, tag="dry-gen-val",
    )
    general_pair_records = (
        gen_train_kept[: int(getattr(args, "dry_pair_records", 6) or 6)]
    )
    print(
        f"[dry-run] general train={len(gen_train_examples)} "
        f"val={len(gen_val_examples)} records={len(general_records)}",
        flush=True,
    )

    # Milo tiny LOPO slice (strict program-disjoint train/held-out).
    milo_dir = _resolve_milo_dir(
        getattr(args, "milo_data_dir", None) or DEFAULT_MILO_LOCAL_DIR
    )
    # Pick a small existing program subset for speed.
    all_milo_files = sorted(p.stem for p in milo_dir.glob("*.jsonl"))
    dry_train_progs = [
        p for p in ("chess_fast", "inflate_fast") if p in all_milo_files
    ] or all_milo_files[:2]
    dry_held_progs = [
        p for p in ("json_fast",) if p in all_milo_files
    ] or [p for p in all_milo_files if p not in dry_train_progs][:1]
    milo_train_records, milo_val_records, milo_split_info = load_milo_records(
        data_dir=milo_dir,
        held_out_programs=dry_held_progs,
        train_programs=dry_train_progs,
        mode="lopo",
        max_train_per_program=3,
        max_val_per_program=2,
        max_tokens=1800,
        max_blocks=48,
        seed=seed,
        verbose=False,
    )
    if not milo_train_records:
        milo_train_records, milo_val_records, milo_split_info = load_milo_records(
            data_dir=milo_dir,
            held_out_programs=dry_held_progs,
            train_programs=dry_train_progs,
            mode="lopo",
            max_train_per_program=2,
            max_val_per_program=1,
            max_tokens=12000,
            max_blocks=96,
            seed=seed,
            verbose=False,
        )
    milo_train_examples, milo_train_kept = build_examples(
        milo_train_records, tokenizer, max_blocks_filter=256,
        calibration=calibration, is_milo=True, verbose=False, tag="dry-milo-train",
    )
    milo_val_examples, _ = build_examples(
        milo_val_records, tokenizer, max_blocks_filter=256,
        calibration=calibration, is_milo=True, verbose=False, tag="dry-milo-val",
    )
    print(
        f"[dry-run] milo train={len(milo_train_examples)} "
        f"val={len(milo_val_examples)} programs={dry_train_progs}->{dry_held_progs}",
        flush=True,
    )

    # --- Config + optional warm init from existing small checkpoint ----------
    cfg = build_preset_config("small", cost_dims=5)
    init_ckpt = _resolve_any_path(
        getattr(args, "init_from", None)
        or "checkpoints/v5/clif_g_jepa_general_v5.pt"
    )
    model = ClifGraphJepaModel(cfg).to(dev)
    init_info = {"loaded": False}
    if init_ckpt.exists():
        init_info = _init_model_weights_from_checkpoint(
            model, init_ckpt, verbose=False
        )
        model.to(dev)

    # --- Stage A: 10 steps ----------------------------------------------------
    pair_examples, pair_info = build_rewrite_pair_examples(
        general_pair_records,
        tokenizer,
        max_pairs=len(general_pair_records),
        calibration=calibration,
        is_milo=False,
        workers=1,
        seed=seed,
        verbose=False,
        tag="dry-general-pairs",
    )
    steps_a_initial = int(getattr(args, "dry_steps_a", 10) or 10)
    dry_batch = int(getattr(args, "dry_batch_size", 2) or 2)
    print(
        f"[dry-run] Stage A initial: {steps_a_initial} steps "
        f"(batch={dry_batch}, pairs={len(pair_examples)}, "
        f"params={sum(p.numel() for p in model.parameters()):,})",
        flush=True,
    )
    stage_a_meta = {
        "preset": "small",
        "cost_names": list(COST_NAMES_5),
        "general_split": gen_split_info,
        "init_info": init_info,
        "dry_run": True,
    }
    stage_a_res = run_training_stage(
        "stage_a",
        model,
        tokenizer,
        gen_train_examples,
        gen_val_examples,
        pair_examples,
        out_dir=out_dir,
        steps=steps_a_initial,
        batch_size=dry_batch,
        grad_accum=1,
        lr=float(getattr(args, "lr", 3e-4) or 3e-4),
        device=dev,
        seed=seed,
        deadline=None,
        resume=False,
        ckpt_every=max(1, steps_a_initial // 2),
        use_bf16=bool(dev.type == "cuda"),
        pair_batch_size=min(2, max(1, len(pair_examples)))
        if pair_examples
        else 0,
        mask_ratio=0.15,
        health_abort=True,
        health_warmup_steps=min(8, max(3, steps_a_initial // 2)),
        on_checkpoint=None,
        verbose=bool(getattr(args, "verbose", False)),
        stage_metadata=stage_a_meta,
    )
    assert stage_a_res["final_step"] == steps_a_initial
    assert (out_dir / "stage_a_latest.pt").exists()
    assert (out_dir / "stage_a_train_state.pt").exists()

    # --- Resume proof: reload checkpoint/optimizer and continue 2 steps ------
    model_resumed = ClifGraphJepaModel(cfg).to(dev)
    stage_a_resume_res = run_training_stage(
        "stage_a",
        model_resumed,
        tokenizer,
        gen_train_examples,
        gen_val_examples,
        pair_examples,
        out_dir=out_dir,
        steps=steps_a_initial + 2,
        batch_size=dry_batch,
        grad_accum=1,
        lr=float(getattr(args, "lr", 3e-4) or 3e-4),
        device=dev,
        seed=seed,
        deadline=None,
        resume=True,
        ckpt_every=2,
        use_bf16=bool(dev.type == "cuda"),
        pair_batch_size=min(2, max(1, len(pair_examples)))
        if pair_examples
        else 0,
        mask_ratio=0.15,
        health_abort=True,
        health_warmup_steps=min(8, max(3, steps_a_initial // 2)),
        on_checkpoint=None,
        verbose=bool(getattr(args, "verbose", False)),
        stage_metadata=stage_a_meta,
    )
    resume_verified = bool(
        stage_a_resume_res["resumed"]
        and stage_a_resume_res["start_step"] == steps_a_initial
        and stage_a_resume_res["steps_run"] == 2
        and stage_a_resume_res["final_step"] == steps_a_initial + 2
    )
    assert resume_verified, f"resume verification failed: {stage_a_resume_res}"
    print(
        f"[dry-run] Stage A resume verified: start_step="
        f"{stage_a_resume_res['start_step']} -> final_step="
        f"{stage_a_resume_res['final_step']} (run={stage_a_resume_res['steps_run']} steps)",
        flush=True,
    )

    # --- Stage B: Milo adaptation from Stage A final -------------------------
    stage_a_final_ckpt = Path(stage_a_resume_res["final_checkpoint"])
    model_b, _, _ = load_clif_g_jepa_checkpoint(stage_a_final_ckpt, dev)
    model_b.to(dev)
    train_meta_b = _configure_stage_b_trainable(
        model_b, adapt_mode="head_top", top_layers=1
    )
    milo_pairs, milo_pair_info = build_rewrite_pair_examples(
        milo_train_kept,
        tokenizer,
        max_pairs=len(milo_train_kept),
        calibration=calibration,
        is_milo=True,
        workers=1,
        seed=seed,
        verbose=False,
        tag="dry-milo-pairs",
    )
    steps_b = int(getattr(args, "dry_steps_b", 4) or 4)
    print(
        f"[dry-run] Stage B: {steps_b} steps (adapt={train_meta_b}, "
        f"milo_train={len(milo_train_examples)}, pairs={len(milo_pairs)})",
        flush=True,
    )
    stage_b_res = run_training_stage(
        "stage_b",
        model_b,
        tokenizer,
        milo_train_examples,
        milo_val_examples,
        milo_pairs,
        out_dir=out_dir,
        steps=steps_b,
        batch_size=dry_batch,
        grad_accum=1,
        lr=float(getattr(args, "stage_b_lr", 1e-4) or 1e-4),
        device=dev,
        seed=seed,
        deadline=None,
        resume=False,
        ckpt_every=max(1, steps_b // 2),
        use_bf16=bool(dev.type == "cuda"),
        pair_batch_size=min(2, max(1, len(milo_pairs))) if milo_pairs else 0,
        mask_ratio=0.15,
        health_abort=True,
        health_warmup_steps=min(8, max(2, steps_b // 2)),
        on_checkpoint=None,
        verbose=bool(getattr(args, "verbose", False)),
        stage_metadata={
            "preset": "small",
            "stage_b_adapt": train_meta_b,
            "milo_split": milo_split_info,
            "stage_a_checkpoint": str(stage_a_final_ckpt),
            "dry_run": True,
        },
    )
    stage_b_pre_hw = out_dir / "stage_b_pre_hw.pt"
    shutil.copyfile(stage_b_res["final_checkpoint"], stage_b_pre_hw)

    # --- Hardware DPO smoke ---------------------------------------------------
    hw_pairs = _build_dry_run_pairs(
        milo_train_kept, tokenizer, max_pairs=len(milo_train_kept),
        calibration=calibration, verbose=False,
    )
    if not hw_pairs:
        hw_pairs = _build_dry_run_pairs(
            general_pair_records, tokenizer, max_pairs=len(general_pair_records),
            calibration=calibration, verbose=False,
        )
    final_ckpt = out_dir / "stage_b_final.pt"
    hw_report = finetune_clif_jepa_hw(
        stage_b_pre_hw,
        hw_pairs,
        final_ckpt,
        out_report=out_dir / "stage_b_hw_dpo_report.json",
        steps=int(getattr(args, "dry_hw_steps", 4) or 4),
        lr=1e-3,
        batch_size=2,
        device=dev,
        seed=seed,
        unfreeze_last_cfg_layers=0,
        verbose=False,
    )
    assert hw_report["out_ckpt_saved"] and hw_report["backbone_unchanged"] is not False
    print(
        f"[dry-run] Hardware DPO complete: {len(hw_pairs)} pairs, "
        f"backbone_unchanged={hw_report['backbone_unchanged']}, "
        f"eff_rank={hw_report['effective_rank']:.2f}, "
        f"dead_dims={hw_report['dead_dims']:.3f}",
        flush=True,
    )

    # --- Checkpoint verification ---------------------------------------------
    loaded_model, loaded_tok, loaded_ck = load_clif_g_jepa_checkpoint(final_ckpt, dev)
    state_a = torch.load(out_dir / "stage_a_train_state.pt", map_location="cpu", weights_only=False)
    state_b = torch.load(out_dir / "stage_b_train_state.pt", map_location="cpu", weights_only=False)
    ckpt_verify = {
        "final_checkpoint": str(final_ckpt),
        "final_checkpoint_exists": final_ckpt.exists(),
        "final_sha256": _safe_sha256_file(final_ckpt),
        "final_size_bytes": final_ckpt.stat().st_size,
        "loaded_model_type": loaded_ck.get("model_type"),
        "loaded_cfg_d_model": int(loaded_model.cfg.d_model),
        "loaded_cfg_cost_dims": int(loaded_model.cfg.cost_dims),
        "loaded_params": int(sum(p.numel() for p in loaded_model.parameters())),
        "stage_a_train_state_step": int(state_a.get("step", -1)),
        "stage_b_train_state_step": int(state_b.get("step", -1)),
        "stage_a_final_exists": (out_dir / "stage_a_final.pt").exists(),
        "stage_b_pre_hw_exists": stage_b_pre_hw.exists(),
        "metadata_keys": sorted(loaded_ck.get("metadata", {}).keys()),
        "checkpoint_verified": bool(
            loaded_ck.get("model_type") == "clif_g_jepa_v2"
            and loaded_model.cfg.cost_dims == 5
            and int(state_a.get("step", -1)) == steps_a_initial + 2
            and int(state_b.get("step", -1)) == steps_b
        ),
    }
    assert ckpt_verify["checkpoint_verified"], ckpt_verify

    # --- Selector round-trip + real CLIF rewrite validation ------------------
    selector_records = list(milo_val_records) + list(milo_train_records)
    # de-dup by hash
    seen_sc: set = set()
    unique_sel_recs: List[Dict[str, Any]] = []
    for r in selector_records:
        h = _record_hash(r)
        if h not in seen_sc:
            seen_sc.add(h)
            unique_sel_recs.append(r)
    sel_t0 = time.perf_counter()
    sel_detail = score_clif_graph_functions(
        final_ckpt,
        unique_sel_recs,
        device=dev,
        mode="balanced_v5",
        return_details=True,
    )
    sel_elapsed = time.perf_counter() - sel_t0
    masks = sel_detail["per_fn_config"]
    for h, mask in masks.items():
        assert set(mask.keys()) == set(CLIF_V5_PASS_KEYS)
        assert mask["licm"] is False and mask["xblock_load_cse"] is False
        if sel_detail["scores"][h]["profile"] == "skip":
            assert mask["max_passes"] == 0 and all(
                mask[k] is False for k in CLIF_V5_PASS_KEYS if k != "max_passes"
            )
    rewrite_inputs = unique_sel_recs[: min(4, len(unique_sel_recs))]
    rw_outputs = rewrite_clif_records(
        rewrite_inputs, workers=1, per_fn_config=masks
    )
    rewrite_errors: List[str] = []
    for rec, out in zip(rewrite_inputs, rw_outputs):
        expected_header = parse_clif_function(
            str(rec["clif_ir"]).strip("\n")
        ).header_raw
        errs = validate_clif_ir(out.get("clif_ir", ""), expected_header=expected_header)
        if errs:
            rewrite_errors.append(f"{rec.get('clif_hash')}: {errs[:3]}")
    assert not rewrite_errors, f"selector rewrite errors: {rewrite_errors}"
    print(
        f"[dry-run] Selector round-trip OK: {len(unique_sel_recs)} functions, "
        f"profiles={sel_detail['summary']['profiles']}, "
        f"unk_pct={sel_detail['summary']['unk_pct']}, "
        f"truncation_pct={sel_detail['summary']['truncation_pct']}, "
        f"rewrite_valid={len(rw_outputs)}/{len(rw_outputs)}, "
        f"latency={1000.0 * sel_elapsed / max(len(unique_sel_recs), 1):.2f} ms/fn",
        flush=True,
    )

    elapsed = time.perf_counter() - t0
    report: Dict[str, Any] = {
        "mode": "local_dry_run",
        "device": str(dev),
        "preset": "small",
        "config": cfg.to_dict(),
        "params": int(sum(p.numel() for p in ClifGraphJepaModel(cfg).parameters())),
        "stage_a_initial": {
            "steps": stage_a_res["steps_run"],
            "final_step": stage_a_res["final_step"],
            "last_losses": stage_a_res["last_losses"],
            "last_health": stage_a_res["last_health"],
        },
        "stage_a_resume": {
            "resumed": stage_a_resume_res["resumed"],
            "start_step": stage_a_resume_res["start_step"],
            "steps_run": stage_a_resume_res["steps_run"],
            "final_step": stage_a_resume_res["final_step"],
            "resume_verified": resume_verified,
        },
        "stage_b": {
            "steps_run": stage_b_res["steps_run"],
            "final_step": stage_b_res["final_step"],
            "adapt": train_meta_b,
            "last_losses": stage_b_res["last_losses"],
            "last_health": stage_b_res["last_health"],
            "eval": stage_b_res.get("eval", {}),
        },
        "hardware_dpo": {
            k: hw_report[k]
            for k in (
                "n_pairs",
                "frozen_backbone",
                "backbone_unchanged",
                "head_changed",
                "cost_head_changed",
                "effective_rank",
                "dead_dims",
                "final_loss",
            )
            if k in hw_report
        },
        "checkpoint_verify": ckpt_verify,
        "selector_roundtrip": {
            "summary": sel_detail["summary"],
            "rewrite_records": len(rw_outputs),
            "rewrite_valid": len(rw_outputs) - len(rewrite_errors),
            "latency_ms_per_function": round(
                1000.0 * sel_elapsed / max(len(unique_sel_recs), 1), 3
            ),
            "profiles": sel_detail["summary"]["profiles"],
            "masks_complete": True,
            "licm_false": True,
            "xblock_load_cse_false": True,
        },
        "data": {
            "general_split": gen_split_info,
            "milo_split": milo_split_info,
            "general_pairs": pair_info,
            "milo_pairs": milo_pair_info,
            "dry_hw_pairs_source": hw_pairs[0].get("source", "unknown") if hw_pairs else None,
        },
        "dry_run_elapsed_s": round(elapsed, 3),
        "dry_run_under_20s": bool(elapsed < 20.0),
        "report_path": str(out_dir / "dry_run_report.json"),
    }
    (out_dir / "dry_run_report.json").write_text(
        json.dumps(_to_jsonable(report), indent=2), encoding="utf-8"
    )
    print(
        f"[dry-run] PASS in {elapsed:.2f}s "
        f"({'< 20s' if elapsed < 20.0 else 'WARNING: >= 20s'}) -> "
        f"{out_dir / 'dry_run_report.json'}",
        flush=True,
    )
    return report


# ---------------------------------------------------------------------------
# Full pipeline (local CLI non-dry-run + Modal remote)
# ---------------------------------------------------------------------------


def _build_local_args_from_cli(args: argparse.Namespace) -> _Args:
    return _Args(**vars(args))


def run_full_pipeline(
    args: Any,
    *,
    on_checkpoint: Optional[Callable[[], None]] = None,
) -> Dict[str, Any]:
    t_pipeline = time.time()
    max_minutes = float(getattr(args, "max_minutes", 150) or 150)
    deadline = t_pipeline + max_minutes * 60.0
    out_dir = Path(getattr(args, "out_dir", None) or DEFAULT_REMOTE_OUT_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = resolve_device(getattr(args, "device", "auto") or "auto")
    preset = str(getattr(args, "preset", "v5_base") or "v5_base")
    if preset not in PRESETS:
        raise ValueError(f"Unknown preset {preset!r}; choose from {sorted(PRESETS)}")
    seed = int(getattr(args, "seed", 42) or 42)
    tokenizer = ClifTokenizerV2()
    calibration = _try_load_calibration()
    cfg = build_preset_config(preset, cost_dims=5)
    verbose = bool(getattr(args, "verbose", True))

    # --- General records ------------------------------------------------------
    general_specs: List[Any] = list(getattr(args, "general_data", None) or [])
    if not general_specs:
        if Path("/vol").exists():
            general_specs = list(DEFAULT_GENERAL_REMOTE_PATTERNS)
        else:
            general_specs = list(DEFAULT_GENERAL_LOCAL_PATTERNS)
    general_records = load_jsonl_records(
        general_specs,
        max_records=int(getattr(args, "max_general_records", 130000) or 130000),
        max_tokens_filter=int(getattr(args, "max_tokens_filter", 16000) or 16000),
        max_blocks_filter=int(getattr(args, "max_blocks_filter", 384) or 384),
        seed=seed,
        verbose=verbose,
    )
    if len(general_records) < 2:
        raise ValueError("Need at least 2 general CLIF records for train/val split")
    gen_train_recs, gen_val_recs, gen_split_info = split_general_records(
        general_records,
        seed=seed,
        val_frac=float(getattr(args, "val_frac", 0.1) or 0.1),
    )
    max_train = int(getattr(args, "max_general_train", 120000) or 120000)
    max_val = int(getattr(args, "max_general_val", 4000) or 4000)
    if len(gen_train_recs) > max_train:
        rng = random.Random(seed)
        gen_train_recs = rng.sample(gen_train_recs, max_train)
    if len(gen_val_recs) > max_val:
        rng = random.Random(seed + 1)
        gen_val_recs = rng.sample(gen_val_recs, max_val)
    gen_train_examples, gen_train_kept = build_examples(
        gen_train_recs,
        tokenizer,
        max_block_tokens=int(cfg.max_block_tokens),
        calibration=calibration,
        is_milo=False,
        max_blocks_filter=int(getattr(args, "max_blocks_filter", 384) or 384),
        verbose=verbose,
        tag="stage-a-train",
    )
    gen_val_examples, _ = build_examples(
        gen_val_recs,
        tokenizer,
        max_block_tokens=int(cfg.max_block_tokens),
        calibration=calibration,
        is_milo=False,
        max_blocks_filter=int(getattr(args, "max_blocks_filter", 384) or 384),
        verbose=verbose,
        tag="stage-a-val",
    )
    if not gen_train_examples:
        raise RuntimeError("Stage A train examples empty after preprocessing")
    # Rewrite pairs for JEPA/IDM. `pairs_frac` of selected records, capped.
    pairs_frac = float(getattr(args, "pairs_frac", 0.05) or 0.0)
    max_pairs = int(getattr(args, "max_pairs", 6000) or 0)
    n_pair_recs = min(
        len(gen_train_kept),
        max(16, int(len(gen_train_kept) * pairs_frac)),
        max_pairs if max_pairs > 0 else len(gen_train_kept),
    ) if pairs_frac > 0 and max_pairs > 0 else 0
    workers = int(getattr(args, "workers", 0) or 0)
    general_pairs, gen_pair_info = build_rewrite_pair_examples(
        gen_train_kept,
        tokenizer,
        max_pairs=n_pair_recs,
        max_block_tokens=int(cfg.max_block_tokens),
        calibration=calibration,
        is_milo=False,
        workers=workers,
        seed=seed,
        verbose=verbose,
        tag="stage-a-pairs",
    )
    print(
        f"[pipeline] general split train={len(gen_train_examples)} "
        f"val={len(gen_val_examples)} pairs={len(general_pairs)} "
        f"domains={sorted(gen_split_info['domain_counts'].keys())}",
        flush=True,
    )

    # --- Stage A model --------------------------------------------------------
    model = ClifGraphJepaModel(cfg).to(dev)
    init_info = {"loaded": False}
    if getattr(args, "init_from", None):
        init_info = _init_model_weights_from_checkpoint(
            model, args.init_from, verbose=verbose
        )
    steps_a = int(getattr(args, "steps_a", 20000) or 20000)
    # Reserve some remaining wall clock for Stage B unless steps finish earlier.
    stage_b_reserve_min = float(getattr(args, "stage_b_reserve_minutes", 20) or 20)
    stage_a_deadline = min(deadline, t_pipeline + max(30.0, max_minutes * 60.0 - stage_b_reserve_min * 60.0))
    stage_a_meta = {
        "preset": preset,
        "cost_names": list(COST_NAMES_5),
        "general_split": gen_split_info,
        "init_info": init_info,
        "num_params": int(sum(p.numel() for p in model.parameters())),
    }
    stage_a_res = None
    if steps_a > 0:
        if verbose:
            print(
                f"[pipeline] Stage A preset={preset} params="
                f"{sum(p.numel() for p in model.parameters()):,} steps={steps_a} "
                f"max_minutes={max_minutes}",
                flush=True,
            )
        stage_a_res = run_training_stage(
            "stage_a",
            model,
            tokenizer,
            gen_train_examples,
            gen_val_examples,
            general_pairs,
            out_dir=out_dir,
            steps=steps_a,
            batch_size=int(getattr(args, "batch_size", 16) or 16),
            grad_accum=int(getattr(args, "grad_accum", 2) or 2),
            lr=float(getattr(args, "lr", 3e-4) or 3e-4),
            device=dev,
            seed=seed,
            deadline=stage_a_deadline,
            resume=bool(getattr(args, "resume", True)),
            ckpt_every=int(getattr(args, "ckpt_every", 500) or 500),
            use_bf16=bool(getattr(args, "bf16", True)),
            pair_batch_size=int(getattr(args, "pair_batch_size", 8) or 8),
            mask_ratio=float(getattr(args, "mask_ratio", 0.15) or 0.15),
            health_abort=bool(getattr(args, "health_abort", True)),
            health_warmup_steps=int(getattr(args, "health_warmup_steps", 20) or 20),
            on_checkpoint=on_checkpoint,
            verbose=verbose,
            stage_metadata=stage_a_meta,
        )
    stage_a_ckpt = (
        Path(stage_a_res["final_checkpoint"])
        if stage_a_res is not None
        else out_dir / "stage_a_final.pt"
    )
    if not stage_a_ckpt.exists():
        raise FileNotFoundError(f"Stage A checkpoint missing: {stage_a_ckpt}")

    # --- Stage B Milo adaptation ---------------------------------------------
    milo_data_dir = getattr(args, "milo_data_dir", None) or (
        DEFAULT_MILO_REMOTE_DIR if Path("/vol").exists() else DEFAULT_MILO_LOCAL_DIR
    )
    stage_b_mode = str(getattr(args, "stage_b_mode", "lopo") or "lopo")
    held_out = list(
        getattr(args, "held_out_programs", None) or DEFAULT_HELD_OUT_PROGRAMS
    )
    milo_train_recs, milo_val_recs, milo_split_info = load_milo_records(
        data_dir=milo_data_dir,
        held_out_programs=held_out,
        train_programs=getattr(args, "train_programs", None),
        mode=stage_b_mode,
        max_train_per_program=int(getattr(args, "milo_max_train_per_program", 64) or 64),
        max_val_per_program=int(getattr(args, "milo_max_val_per_program", 64) or 64),
        max_tokens=int(getattr(args, "max_tokens_filter", 16000) or 16000),
        max_blocks=int(getattr(args, "max_blocks_filter", 384) or 384),
        seed=seed,
        verbose=verbose,
    )
    milo_train_examples, milo_train_kept = build_examples(
        milo_train_recs,
        tokenizer,
        max_block_tokens=int(cfg.max_block_tokens),
        calibration=calibration,
        is_milo=True,
        max_blocks_filter=int(getattr(args, "max_blocks_filter", 384) or 384),
        verbose=verbose,
        tag="stage-b-train",
    )
    milo_val_examples, _ = build_examples(
        milo_val_recs,
        tokenizer,
        max_block_tokens=int(cfg.max_block_tokens),
        calibration=calibration,
        is_milo=True,
        max_blocks_filter=int(getattr(args, "max_blocks_filter", 384) or 384),
        verbose=verbose,
        tag="stage-b-val",
    )
    milo_max_pairs = int(getattr(args, "milo_max_pairs", 2500) or 2500)
    milo_pairs, milo_pair_info = build_rewrite_pair_examples(
        milo_train_kept,
        tokenizer,
        max_pairs=min(len(milo_train_kept), milo_max_pairs),
        max_block_tokens=int(cfg.max_block_tokens),
        calibration=calibration,
        is_milo=True,
        workers=workers,
        seed=seed,
        verbose=verbose,
        tag="stage-b-pairs",
    )

    model_b, _, _ = load_clif_g_jepa_checkpoint(stage_a_ckpt, dev)
    model_b.to(dev)
    adapt_meta = _configure_stage_b_trainable(
        model_b,
        adapt_mode=str(getattr(args, "stage_b_adapt_mode", "head_top") or "head_top"),
        top_layers=int(getattr(args, "stage_b_top_layers", 2) or 2),
    )
    steps_b = int(getattr(args, "steps_b", 2500) or 0)
    stage_b_res = None
    if steps_b > 0 and milo_train_examples:
        stage_b_res = run_training_stage(
            "stage_b",
            model_b,
            tokenizer,
            milo_train_examples,
            milo_val_examples,
            milo_pairs,
            out_dir=out_dir,
            steps=steps_b,
            batch_size=int(getattr(args, "stage_b_batch_size", 16) or 16),
            grad_accum=int(getattr(args, "stage_b_grad_accum", 2) or 2),
            lr=float(getattr(args, "stage_b_lr", 1e-4) or 1e-4),
            device=dev,
            seed=seed,
            deadline=deadline,
            resume=bool(getattr(args, "resume", True)),
            ckpt_every=int(getattr(args, "ckpt_every_b", 250) or 250),
            use_bf16=bool(getattr(args, "bf16", True)),
            pair_batch_size=int(getattr(args, "pair_batch_size", 8) or 8),
            mask_ratio=float(getattr(args, "mask_ratio", 0.15) or 0.15),
            health_abort=bool(getattr(args, "health_abort", True)),
            health_warmup_steps=int(getattr(args, "health_warmup_steps", 20) or 20),
            on_checkpoint=on_checkpoint,
            verbose=verbose,
            stage_metadata={
                "preset": preset,
                "stage_b_adapt": adapt_meta,
                "milo_split": milo_split_info,
                "stage_a_checkpoint": str(stage_a_ckpt),
            },
        )
    stage_b_final = (
        Path(stage_b_res["final_checkpoint"])
        if stage_b_res is not None
        else out_dir / "stage_b_final.pt"
    )
    if not stage_b_final.exists():
        shutil.copyfile(stage_a_ckpt, out_dir / "stage_b_final.pt")
        stage_b_final = out_dir / "stage_b_final.pt"

    # --- Real hardware DPO preference pairs ----------------------------------
    pref_spec = getattr(args, "pref_pairs", None)
    if not pref_spec:
        pref_spec = (
            DEFAULT_PREF_REMOTE if Path("/vol").exists() else DEFAULT_PREF_LOCAL
        )
    pref_files = _expand_jsonl_specs([pref_spec], verbose=False)
    if not pref_files and Path(str(pref_spec)).exists():
        pref_files = [Path(str(pref_spec))]
    hw_report = None
    if pref_files or isinstance(pref_spec, (list, str)) and Path(str(pref_spec)).exists():
        hw_steps = int(getattr(args, "hw_dpo_steps", 200) or 0)
        if hw_steps > 0 and time.time() < deadline:
            pre_hw_ckpt = out_dir / "stage_b_pre_hw.pt"
            shutil.copyfile(stage_b_final, pre_hw_ckpt)
            try:
                hw_report = finetune_clif_jepa_hw(
                    pre_hw_ckpt,
                    pref_spec if pref_files else pref_spec,
                    stage_b_final,
                    out_report=out_dir / "stage_b_hw_dpo_report.json",
                    steps=hw_steps,
                    lr=float(getattr(args, "hw_dpo_lr", 5e-4) or 5e-4),
                    batch_size=int(getattr(args, "hw_dpo_batch_size", 16) or 16),
                    device=dev,
                    seed=seed,
                    unfreeze_last_cfg_layers=int(
                        getattr(args, "hw_unfreeze_last_cfg_layers", 0) or 0
                    ),
                    verbose=verbose,
                )
            except Exception as e:
                print(f"[pipeline] hardware DPO skipped/failed: {e}", flush=True)
                hw_report = {"error": str(e)}
    else:
        if verbose:
            print(
                f"[pipeline] no hardware preference pairs found at {pref_spec}; "
                "skipping hardware DPO stage",
                flush=True,
            )

    # --- Final evaluation on Stage B validation (if any) + selector audit -----
    final_model, final_tok, final_ck = load_clif_g_jepa_checkpoint(
        stage_b_final, dev
    )
    final_eval = (
        evaluate_examples(
            final_model,
            milo_val_examples,
            device=dev,
            batch_size=16,
            tag="stage-b-final-val",
            verbose=verbose,
        )
        if milo_val_examples
        else {}
    )
    # Selector audit on a small subset of validation/first train records.
    audit_records = list(milo_val_recs[: min(32, len(milo_val_recs))])
    if not audit_records:
        audit_records = list(milo_train_recs[: min(32, len(milo_train_recs))])
    selector_summary: Dict[str, Any] = {}
    if audit_records:
        sel_detail = score_clif_graph_functions(
            stage_b_final,
            audit_records,
            device=dev,
            mode="balanced_v5",
            return_details=True,
        )
        selector_summary = sel_detail["summary"]

    sha = _safe_sha256_file(stage_b_final)
    params = int(sum(p.numel() for p in final_model.parameters()))
    remote_path = (
        f"{VOL_NAME}:{stage_b_final}"
        if str(stage_b_final).startswith("/vol/")
        else None
    )
    report = {
        "mode": "modal_v5_clif_g_jepa_foundation_pipeline",
        "preset": preset,
        "config": cfg.to_dict(),
        "device": str(dev),
        "seed": seed,
        "params": params,
        "max_minutes": max_minutes,
        "deadline_hit": bool(time.time() >= deadline),
        "data": {
            "general_split": gen_split_info,
            "general_pairs": gen_pair_info,
            "milo_split": milo_split_info,
            "milo_pairs": milo_pair_info,
        },
        "stage_a": {
            "steps_run": stage_a_res["steps_run"] if stage_a_res else 0,
            "start_step": stage_a_res["start_step"] if stage_a_res else 0,
            "final_step": stage_a_res["final_step"] if stage_a_res else 0,
            "stopped_by_budget": stage_a_res["stopped_by_budget"] if stage_a_res else False,
            "last_losses": stage_a_res["last_losses"] if stage_a_res else {},
            "last_health": stage_a_res["last_health"] if stage_a_res else {},
            "eval": stage_a_res.get("eval", {}) if stage_a_res else {},
            "final_checkpoint": str(stage_a_ckpt),
        },
        "stage_b": {
            "steps_run": stage_b_res["steps_run"] if stage_b_res else 0,
            "start_step": stage_b_res["start_step"] if stage_b_res else 0,
            "final_step": stage_b_res["final_step"] if stage_b_res else 0,
            "stopped_by_budget": stage_b_res["stopped_by_budget"] if stage_b_res else False,
            "adapt": adapt_meta,
            "last_losses": stage_b_res["last_losses"] if stage_b_res else {},
            "last_health": stage_b_res["last_health"] if stage_b_res else {},
            "eval": stage_b_res.get("eval", {}) if stage_b_res else {},
        },
        "stage_b_eval": final_eval,
        "hardware_dpo": hw_report,
        "selector_audit": selector_summary,
        "final_checkpoint": str(stage_b_final),
        "final_checkpoint_size_bytes": int(stage_b_final.stat().st_size),
        "final_checkpoint_sha256": sha,
        "elapsed_s": round(time.time() - t_pipeline, 3),
        "manifest_snippet": _build_manifest_snippet(
            preset=preset,
            final_ckpt=stage_b_final,
            remote_path=remote_path,
            report_summary={"stage_b_eval": final_eval},
            cfg_dict=cfg.to_dict(),
            params=params,
        ),
    }
    report = _to_jsonable(report)
    report_path = out_dir / "final_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    if on_checkpoint is not None:
        on_checkpoint()
    print(
        f"[pipeline] COMPLETE in {report['elapsed_s']:.1f}s -> "
        f"{stage_b_final} sha256={sha[:16]}... report={report_path}",
        flush=True,
    )
    return report


# ---------------------------------------------------------------------------
# Preset config builder
# ---------------------------------------------------------------------------


def build_preset_config(preset: str, *, cost_dims: Optional[int] = None) -> ClifGraphJepaConfig:
    key = str(preset or "v5_base").strip().lower()
    if key not in PRESETS:
        raise ValueError(f"Unknown preset {preset!r}; choose from {sorted(PRESETS)}")
    kwargs = dict(PRESETS[key])
    if cost_dims is not None:
        kwargs["cost_dims"] = int(cost_dims)
    return ClifGraphJepaConfig(**kwargs)


# ---------------------------------------------------------------------------
# Modal app (optional import so local dry-run works without `modal`)
# ---------------------------------------------------------------------------


try:  # pragma: no cover - exercised only when modal is installed
    import modal as _modal
except Exception:  # pragma: no cover
    _modal = None  # type: ignore[assignment]

if _modal is not None:  # pragma: no cover - Modal cloud wrappers
    app = _modal.App(APP_NAME)
    vol = _modal.Volume.from_name(VOL_NAME, create_if_missing=True)
    image = (
        _modal.Image.debian_slim(python_version="3.12")
        .pip_install(
            "torch>=2.5.0",
            "numpy>=2.0.0",
            "pyarrow>=18.0.0",
        )
        .add_local_dir("model", remote_path="/workspace/model")
    )

    @app.function(
        image=image,
        gpu="L40S",
        volumes={"/vol": vol},
        timeout=10800,  # 180 min hard cap (default budget 150 min ~= $5 on L40S)
        cpu=8,
        memory=32768,
    )
    def train_clif_g_jepa_v5_remote(
        preset: str = "v5_base",
        max_minutes: float = 150.0,
        steps_a: int = 20000,
        steps_b: int = 2500,
        batch_size: int = 16,
        grad_accum: int = 2,
        stage_b_batch_size: int = 16,
        stage_b_grad_accum: int = 2,
        lr: float = 3e-4,
        stage_b_lr: float = 1e-4,
        ckpt_every: int = 500,
        ckpt_every_b: int = 250,
        pairs_frac: float = 0.05,
        max_pairs: int = 6000,
        resume: bool = True,
        stage_b_mode: str = "lopo",
        stage_b_adapt_mode: str = "head_top",
        stage_b_top_layers: int = 2,
        hw_dpo_steps: int = 200,
        hw_dpo_lr: float = 5e-4,
        hw_dpo_batch_size: int = 16,
        pref_pairs: str = DEFAULT_PREF_REMOTE,
        general_data: Optional[List[str]] = None,
        milo_data_dir: str = DEFAULT_MILO_REMOTE_DIR,
        out_dir: str = DEFAULT_REMOTE_OUT_DIR,
        seed: int = 42,
        verbose: bool = True,
    ) -> dict:
        os.chdir("/workspace")
        if "/workspace" not in sys.path:
            sys.path.insert(0, "/workspace")
        os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
        vol.reload()
        args = _Args(
            preset=preset,
            max_minutes=max_minutes,
            steps_a=steps_a,
            steps_b=steps_b,
            batch_size=batch_size,
            grad_accum=grad_accum,
            stage_b_batch_size=stage_b_batch_size,
            stage_b_grad_accum=stage_b_grad_accum,
            lr=lr,
            stage_b_lr=stage_b_lr,
            ckpt_every=ckpt_every,
            ckpt_every_b=ckpt_every_b,
            pairs_frac=pairs_frac,
            max_pairs=max_pairs,
            resume=resume,
            stage_b_mode=stage_b_mode,
            stage_b_adapt_mode=stage_b_adapt_mode,
            stage_b_top_layers=stage_b_top_layers,
            hw_dpo_steps=hw_dpo_steps,
            hw_dpo_lr=hw_dpo_lr,
            hw_dpo_batch_size=hw_dpo_batch_size,
            pref_pairs=pref_pairs,
            general_data=general_data or [],
            milo_data_dir=milo_data_dir,
            out_dir=out_dir,
            seed=seed,
            verbose=verbose,
            device="auto",
            bf16=True,
            workers=8,
            health_abort=True,
            health_warmup_steps=20,
        )
        report = run_full_pipeline(args, on_checkpoint=vol.commit)
        vol.commit()
        return report

    @app.local_entrypoint()
    def modal_entrypoint(
        preset: str = "v5_base",
        max_minutes: float = 150.0,
        steps_a: int = 20000,
        steps_b: int = 2500,
        detach_spawn: bool = True,
    ):
        print(
            f"[modal-clif-g-jepa] preset={preset} max_minutes={max_minutes} "
            f"L40S volume={VOL_NAME}",
            flush=True,
        )
        if detach_spawn:
            call = train_clif_g_jepa_v5_remote.spawn(
                preset=preset,
                max_minutes=max_minutes,
                steps_a=steps_a,
                steps_b=steps_b,
            )
            print(
                f"[modal-clif-g-jepa] Spawned ID {call.object_id}; safe to close terminal.",
                flush=True,
            )
        else:
            res = train_clif_g_jepa_v5_remote.remote(
                preset=preset,
                max_minutes=max_minutes,
                steps_a=steps_a,
                steps_b=steps_b,
            )
            print("[modal-clif-g-jepa] Complete:", json.dumps(res.get("manifest_snippet", {}), indent=2))


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Modal v5 CLIF-G-JEPA foundation pretraining + Milo adaptation"
    )
    parser.add_argument("--local-dry-run", action="store_true")
    parser.add_argument("--preset", type=str, default="v5_base")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-minutes", type=float, default=150.0)
    parser.add_argument("--steps-a", type=int, default=20000)
    parser.add_argument("--steps-b", type=int, default=2500)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--stage-b-batch-size", type=int, default=16)
    parser.add_argument("--stage-b-grad-accum", type=int, default=2)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--stage-b-lr", type=float, default=1e-4)
    parser.add_argument("--ckpt-every", type=int, default=500)
    parser.add_argument("--ckpt-every-b", type=int, default=250)
    parser.add_argument("--pairs-frac", type=float, default=0.05)
    parser.add_argument("--max-pairs", type=int, default=6000)
    parser.add_argument("--milo-max-pairs", type=int, default=2500)
    parser.add_argument("--stage-b-mode", type=str, default="lopo", choices=["lopo", "full"])
    parser.add_argument("--stage-b-adapt-mode", type=str, default="head_top", choices=["head_top", "full"])
    parser.add_argument("--stage-b-top-layers", type=int, default=2)
    parser.add_argument("--hw-dpo-steps", type=int, default=200)
    parser.add_argument("--hw-dpo-lr", type=float, default=5e-4)
    parser.add_argument("--hw-dpo-batch-size", type=int, default=16)
    parser.add_argument("--hw-unfreeze-last-cfg-layers", type=int, default=0)
    parser.add_argument("--pref-pairs", type=str, default=None)
    parser.add_argument("--general-data", nargs="*", default=None)
    parser.add_argument("--milo-data-dir", type=Path, default=None)
    parser.add_argument("--init-from", type=Path, default=None)
    parser.add_argument("--no-resume", dest="resume", action="store_false")
    parser.add_argument("--no-bf16", dest="bf16", action="store_false")
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--max-general-records", type=int, default=130000)
    parser.add_argument("--max-general-train", type=int, default=120000)
    parser.add_argument("--max-general-val", type=int, default=4000)
    parser.add_argument("--max-tokens-filter", type=int, default=16000)
    parser.add_argument("--max-blocks-filter", type=int, default=384)
    parser.add_argument("--val-frac", type=float, default=0.1)
    parser.add_argument("--milo-max-train-per-program", type=int, default=64)
    parser.add_argument("--milo-max-val-per-program", type=int, default=64)
    parser.add_argument("--held-out-programs", nargs="*", default=None)
    parser.add_argument("--train-programs", nargs="*", default=None)
    parser.add_argument("--health-warmup-steps", type=int, default=20)
    parser.add_argument("--no-health-abort", dest="health_abort", action="store_false")
    # Dry-run knobs
    parser.add_argument("--dry-steps-a", type=int, default=10)
    parser.add_argument("--dry-steps-b", type=int, default=4)
    parser.add_argument("--dry-hw-steps", type=int, default=4)
    parser.add_argument("--dry-batch-size", type=int, default=4)
    parser.add_argument("--dry-general-records", type=int, default=16)
    parser.add_argument("--dry-pair-records", type=int, default=6)
    parser.add_argument("--verbose", action="store_true", default=True)
    parser.add_argument("--quiet", dest="verbose", action="store_false")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    if args.local_dry_run:
        report = run_local_dry_run(args)
        print(json.dumps(_to_jsonable(report), indent=2))
        return 0 if report.get("checkpoint_verify", {}).get("checkpoint_verified") else 1
    # If modal is available and caller used `modal run`, local_entrypoint handles
    # invocation; plain local `python -m ...` without --local-dry-run runs the
    # pipeline directly (useful for local debugging with local paths).
    args.device = args.device or "auto"
    report = run_full_pipeline(_build_local_args_from_cli(args))
    print(json.dumps(_to_jsonable(report.get("manifest_snippet", {})), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
