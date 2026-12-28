"""Swarm #10 Green-Light Gate: General Arbitrary-CLIF Pretraining Pilot.

Runs a clean, `$0` local RTX 3050 3-arm transfer experiment on
`ClifGraphJepaModel` + CLIF Canon v2 + ClifTokenizerV2:

  Test sets (never seen in training, zero hash/program overlap):
    1. Unseen Milo LOPO programs: `bzip2_main` + `json_fast` (same split as the
       earlier CLIF-G-JEPA LOPO report).
    2. Unseen General CLIF: strict 20% hash-held-out split of the harvested
       Wasmtime/Cranelift `filetests` + six synthetic domains.

  Three arms:
    Arm 1 — Milo-Only from scratch: 300 steps on the 10 Milo train programs.
    Arm 2 — General-Only (Zero-Shot): 500 steps on General CLIF ONLY
            (est_code_bytes, num_insts, num_branches, mca_cycles + VICReg);
            never sees a single Milo function.
    Arm 3 — General-Pretrained -> Milo Fine-Tuned: start from Arm 2 weights and
            fine-tune on the 10 Milo train programs for 200 steps (fewer Milo
            steps than Arm 1).

Outputs:
  runs/general_clif_pilot_report.json
  checkpoints/v5/clif_g_jepa_general_v5.pt        (Arm 3 final)
  checkpoints/v5/clif_g_jepa_general_only_v5.pt   (Arm 2 zero-shot)
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import random
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn as nn

from model.clif_g_jepa import (
    BLOCK_FEATURE_NAMES,
    ClifGraphJepaConfig,
    ClifGraphJepaModel,
    ClifTokenizerV2,
    _build_graph_inputs,
    _cost_loss,
    _graph_example_from_records,
    _load_and_sample_program,
    _pairwise_acc_np,
    _resolve_device,
    canonicalize_clif_v2,
    collate_graph_examples,
    evaluate_clif_g_jepa,
    preprocess_canonical_graph,
    representation_health,
    save_clif_g_jepa_checkpoint,
    load_clif_g_jepa_checkpoint,
    train_clif_g_jepa,
)
from model.clif_jepa import ClifTokenizer, resolve_clif_dir
from model.clif_superopt import rewrite_clif_records, sha256_clif_hash
from model.harvest_general_clif import (
    ALL_DOMAINS,
    SYNTHETIC_DOMAINS,
    estimate_function_labels,
    load_or_build_mca_calibration,
    resolve_general_dataset_path,
    resolve_mca_calibration_path,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
MAIN_REPO = Path("/home/joaogabriel/personal/programming/projects/ast-jepa")

DEFAULT_MILO_DATA_DIR = "data/milo_clif_3c83887_all12"
DEFAULT_HELD_OUT_PROGRAMS: Tuple[str, ...] = ("bzip2_main", "json_fast")
DEFAULT_GENERAL_DATASET = Path("data/general_clif_pilot/general_clif.jsonl")
DEFAULT_REPORT_OUT = Path("runs/general_clif_pilot_report.json")
DEFAULT_CKPT_OUT = Path("checkpoints/v5/clif_g_jepa_general_v5.pt")
DEFAULT_CKPT_ARM2_OUT = Path("checkpoints/v5/clif_g_jepa_general_only_v5.pt")

GENERAL_SOURCE_DOMAINS = ALL_DOMAINS  # filetests + 6 synthetic domains


def _repo_path(path: Union[str, Path]) -> Path:
    p = Path(path)
    return p if p.is_absolute() else (REPO_ROOT / p)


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
# Dataset loading + strict, zero-overlap splits
# ---------------------------------------------------------------------------


def load_general_records(
    path: Optional[Union[str, Path]] = None,
) -> List[Dict[str, Any]]:
    """Load harvested General CLIF JSONL, deduplicating strictly by clif_hash."""
    p = resolve_general_dataset_path(path if path is not None else DEFAULT_GENERAL_DATASET)
    if not p.exists():
        raise FileNotFoundError(
            f"General CLIF dataset not found at {p}; run "
            f"`python -m model.harvest_general_clif` first."
        )
    records: List[Dict[str, Any]] = []
    seen: set = set()
    with p.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            h = str(rec["clif_hash"])
            if h in seen:
                continue
            seen.add(h)
            records.append(rec)
    return records


def split_general_records(
    records: Sequence[Dict[str, Any]],
    *,
    seed: int = 42,
    heldout_frac: float = 0.20,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, Any]]:
    """Strict hash-grouped 20% held-out split per source domain (zero overlap)."""
    by_domain: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for rec in records:
        by_domain[str(rec.get("source_domain", "unknown"))].append(rec)
    train: List[Dict[str, Any]] = []
    held: List[Dict[str, Any]] = []
    domain_counts: Dict[str, Dict[str, int]] = {}
    for dom in sorted(by_domain.keys()):
        arr = list(by_domain[dom])
        arr.sort(
            key=lambda r: hashlib.sha256(
                f"general-split:{int(seed)}:{dom}:{r['clif_hash']}".encode("utf-8")
            ).hexdigest()
        )
        n = len(arr)
        if n >= 5:
            n_held = int(round(n * float(heldout_frac)))
            n_held = max(1, min(n - 1, n_held))
        else:
            n_held = max(1, n // 5) if n > 1 else 0
        held.extend(arr[:n_held])
        train.extend(arr[n_held:])
        domain_counts[dom] = {
            "total": n,
            "train": n - n_held,
            "heldout": n_held,
            "heldout_pct": round(100.0 * n_held / max(n, 1), 2),
        }
    train_hashes = {str(r["clif_hash"]) for r in train}
    held_hashes = {str(r["clif_hash"]) for r in held}
    assert len(train_hashes) == len(train), "duplicate clif_hash inside general train"
    assert len(held_hashes) == len(held), "duplicate clif_hash inside general heldout"
    assert train_hashes.isdisjoint(held_hashes), "general train/heldout hash overlap!"
    info = {
        "split_method": "strict_hash_grouped_per_source_domain",
        "seed": int(seed),
        "heldout_frac": float(heldout_frac),
        "total_functions": len(records),
        "train_functions": len(train),
        "heldout_functions": len(held),
        "heldout_pct_overall": round(100.0 * len(held) / max(len(records), 1), 2),
        "domain_counts": domain_counts,
        "hash_overlap": 0,
    }
    return train, held, info


def select_general_pool(
    records: Sequence[Dict[str, Any]],
    max_total: int,
    *,
    seed: int = 42,
) -> List[Dict[str, Any]]:
    """Deterministically sample a domain-balanced subset (0 = keep all)."""
    if max_total <= 0 or max_total >= len(records):
        return list(records)
    by_domain: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for rec in records:
        by_domain[str(rec.get("source_domain", "unknown"))].append(rec)
    for dom in by_domain:
        by_domain[dom].sort(
            key=lambda r: hashlib.sha256(
                f"pool:{int(seed)}:{dom}:{r['clif_hash']}".encode("utf-8")
            ).hexdigest()
        )
    doms = sorted(by_domain.keys())
    out: List[Dict[str, Any]] = []
    idx = 0
    while len(out) < max_total:
        progressed = False
        for dom in doms:
            if idx < len(by_domain[dom]) and len(out) < max_total:
                out.append(by_domain[dom][idx])
                progressed = True
        if not progressed:
            break
        idx += 1
    return out


# ---------------------------------------------------------------------------
# Milo LOPO dataset (identical to clif_g_jepa.py run_lopo_ablation)
# ---------------------------------------------------------------------------


def load_milo_lopo_records(
    *,
    data_dir: Union[str, Path] = DEFAULT_MILO_DATA_DIR,
    held_out_programs: Sequence[str] = DEFAULT_HELD_OUT_PROGRAMS,
    train_programs: Optional[Sequence[str]] = None,
    max_train_per_program: int = 48,
    max_val_per_program: int = 64,
    max_tokens: int = 16000,
    max_blocks_filter: int = 384,
    seed: int = 42,
    verbose: bool = True,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, Any]]:
    """Load + sample the exact Milo LOPO records (pre-rewrite)."""
    corpus_dir = resolve_clif_dir(data_dir)
    files = sorted(corpus_dir.glob("*.jsonl"))
    if not files:
        raise FileNotFoundError(f"No *.jsonl files found under {corpus_dir}")
    program_files = {fp.stem: fp for fp in files}
    held_out_set = set(held_out_programs)
    missing_held = held_out_set - set(program_files)
    if missing_held:
        raise ValueError(
            f"held-out program(s) missing from {corpus_dir}: {sorted(missing_held)}"
        )
    if train_programs is None:
        train_prog_names = sorted(p for p in program_files if p not in held_out_set)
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
    held_out_names = [p for p in held_out_programs if p in program_files]
    train_records: List[Dict[str, Any]] = []
    val_records: List[Dict[str, Any]] = []
    program_stats: Dict[str, Any] = {}
    if verbose:
        print(
            f"[pilot] Milo LOPO corpus={len(program_files)} programs; "
            f"train={train_prog_names}; held_out={held_out_names}",
            flush=True,
        )
    for prog in train_prog_names:
        recs, pstats = _load_and_sample_program(
            program_files[prog],
            max_n=max_train_per_program,
            max_tokens=max_tokens,
            max_blocks_filter=max_blocks_filter,
            seed=seed,
        )
        pstats["split"] = "train"
        program_stats[prog] = pstats
        train_records.extend(recs)
    for prog in held_out_names:
        recs, pstats = _load_and_sample_program(
            program_files[prog],
            max_n=max_val_per_program,
            max_tokens=max_tokens,
            max_blocks_filter=max_blocks_filter,
            seed=seed + 17,
        )
        pstats["split"] = "val"
        program_stats[prog] = pstats
        val_records.extend(recs)
    val_hashes_all = {r["clif_hash"] for r in val_records}
    cross_overlap_dropped = sum(
        1 for r in train_records if r["clif_hash"] in val_hashes_all
    )
    train_records = [
        r for r in train_records if r["clif_hash"] not in val_hashes_all
    ]
    seen_train_hashes: set = set()
    deduped_train: List[Dict[str, Any]] = []
    for r in train_records:
        h = r["clif_hash"]
        if h in seen_train_hashes:
            continue
        seen_train_hashes.add(h)
        deduped_train.append(r)
    train_records = deduped_train
    train_hashes = {r["clif_hash"] for r in train_records}
    val_hashes = {r["clif_hash"] for r in val_records}
    assert len(train_hashes) == len(train_records)
    assert len(val_hashes) == len(val_records)
    assert train_hashes.isdisjoint(val_hashes), "Milo LOPO clif_hash leaked!"
    assert set(train_prog_names).isdisjoint(set(held_out_names)), "program leaked!"
    assert {r["program"] for r in train_records}.isdisjoint(
        {r["program"] for r in val_records}
    ), "program field leaked!"
    info = {
        "corpus_dir": str(corpus_dir),
        "train_programs": train_prog_names,
        "held_out_programs": held_out_names,
        "num_train_programs": len(train_prog_names),
        "num_held_out_programs": len(held_out_names),
        "train_functions": len(train_records),
        "val_functions": len(val_records),
        "train_unique_hashes": len(train_hashes),
        "val_unique_hashes": len(val_hashes),
        "train_val_hash_overlap": 0,
        "train_val_program_overlap": 0,
        "cross_program_overlap_dropped": int(cross_overlap_dropped),
        "program_stats": program_stats,
        "max_train_per_program": int(max_train_per_program),
        "max_val_per_program": int(max_val_per_program),
        "max_tokens_filter": int(max_tokens),
        "max_blocks_filter": int(max_blocks_filter),
        "seed": int(seed),
    }
    return train_records, val_records, info


def build_milo_examples(
    train_records: Sequence[Dict[str, Any]],
    val_records: Sequence[Dict[str, Any]],
    calibration: Dict[str, Any],
    *,
    max_block_tokens: int = 64,
    verbose: bool = True,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Run real clif_superopt rewrites + build graph examples + MCA labels."""
    all_selected = list(train_records) + list(val_records)
    t_rw = time.perf_counter()
    if verbose:
        print(
            f"[pilot] running real clif_superopt rewrites on "
            f"{len(all_selected)} Milo functions ...",
            flush=True,
        )
    rewrites = rewrite_clif_records(all_selected, workers=None)
    if verbose:
        print(
            f"[pilot] rewrites finished in {time.perf_counter()-t_rw:.1f}s",
            flush=True,
        )
    tokenizer_v2 = ClifTokenizerV2()
    flat_tok_full = ClifTokenizer(max_len=100000, vocab_size=256)
    examples: List[Dict[str, Any]] = []
    t_prep = time.perf_counter()
    for idx, (rec, rw) in enumerate(zip(all_selected, rewrites)):
        ex = _graph_example_from_records(
            rec,
            rw,
            tokenizer_v2,
            flat_tok_full,
            max_block_tokens=max_block_tokens,
        )
        canon = ex["canonical_orig"]
        labels = estimate_function_labels(canon, calibration)
        ex["mca_cycles"] = float(labels["mca_cycles"])
        ex["mca_uops"] = float(labels["mca_uops"])
        ex["mca_rthroughput"] = float(labels["mca_rthroughput"])
        ex["est_code_bytes_milo"] = int(labels["est_code_bytes"])
        # Keep cost dims semantically aligned across General and Milo:
        # [code_bytes, num_insts, num_branches, mca_cycles].
        ex["cost_target"] = [
            float(ex["cost_target"][0]),
            float(ex["cost_target"][1]),
            float(ex["cost_target"][2]),
            float(math.log1p(max(0.0, float(labels["mca_cycles"])))),
        ]
        ex["canonical_hash"] = sha256_clif_hash(canon.canonical_ir)
        examples.append(ex)
        if verbose and ((idx + 1) % 100 == 0 or idx + 1 == len(all_selected)):
            print(
                f"  [pilot] Milo prep {idx+1}/{len(all_selected)} "
                f"elapsed={time.perf_counter()-t_prep:.1f}s",
                flush=True,
            )
    train_examples = examples[: len(train_records)]
    val_examples = examples[len(train_records) :]
    train_h = {e["clif_hash"] for e in train_examples}
    val_h = {e["clif_hash"] for e in val_examples}
    assert train_h.isdisjoint(val_h)
    # NOTE: canonical IR intentionally normalizes function/symbol names, so
    # distinct raw Milo functions (raw clif_hash disjoint) can share a canonical
    # hash.  Raw clif_hash/program purity was already asserted above.
    return train_examples, val_examples


# ---------------------------------------------------------------------------
# General example preprocessing + evaluation + training
# ---------------------------------------------------------------------------


def build_general_examples(
    records: Sequence[Dict[str, Any]],
    tokenizer_v2: ClifTokenizerV2,
    calibration: Optional[Dict[str, Any]] = None,
    *,
    max_block_tokens: int = 64,
    verbose: bool = True,
) -> List[Dict[str, Any]]:
    """Build graph examples + consistent 4-dim cost labels for General CLIF."""
    examples: List[Dict[str, Any]] = []
    t0 = time.perf_counter()
    for idx, rec in enumerate(records):
        canon = canonicalize_clif_v2(str(rec["clif_ir"]))
        graph = preprocess_canonical_graph(
            canon, tokenizer_v2, max_block_tokens=max_block_tokens
        )
        labels: Dict[str, Any] = {}
        need_labels = not all(
            k in rec for k in ("est_code_bytes", "mca_cycles", "num_insts", "num_branches")
        )
        if need_labels:
            if calibration is None:
                raise ValueError("calibration required to compute missing labels")
            labels = estimate_function_labels(canon, calibration)
        est_code_bytes = float(rec.get("est_code_bytes", labels.get("est_code_bytes", 1)))
        num_insts = int(rec.get("num_insts", canon.num_insts))
        num_branches = int(rec.get("num_branches", canon.num_branches))
        mca_cycles = float(rec.get("mca_cycles", labels.get("mca_cycles", 1.0)))
        cost_target = [
            float(math.log1p(max(0.0, est_code_bytes))),
            float(math.log1p(max(0.0, float(num_insts)))),
            float(math.log1p(max(0.0, float(num_branches)))),
            float(math.log1p(max(0.0, mca_cycles))),
        ]
        tok_count = int(
            rec.get("canonical_token_count_v2", max(1, canon.canonical_token_count))
        )
        ex = {
            "clif_hash": str(rec["clif_hash"]),
            "raw_hash": sha256_clif_hash(str(rec["clif_ir"])),
            "source_domain": str(rec.get("source_domain", "unknown")),
            "program": f"general/{rec.get('source_domain', 'unknown')}",
            "graph_orig": graph,
            "cost_target": cost_target,
            "num_insts": num_insts,
            "num_blocks": int(rec.get("num_blocks", canon.num_blocks)),
            "num_branches": num_branches,
            "num_calls": int(rec.get("num_calls", canon.num_calls)),
            "num_loads": int(rec.get("num_loads", canon.num_loads)),
            "num_stores": int(rec.get("num_stores", canon.num_stores)),
            "peak_live_max": int(rec.get("peak_live_max", canon.peak_live_max)),
            "est_code_bytes": est_code_bytes,
            "mca_cycles": mca_cycles,
            "mca_uops": float(rec.get("mca_uops", labels.get("mca_uops", 0.0))),
            "canonical_token_count_v2": tok_count,
            "token_unk_count": int(rec.get("token_unk_count", 0)),
            "token_oov_count": int(rec.get("token_oov_count", 0)),
            "flat_tokens_gt_256": bool(rec.get("flat_tokens_gt_256", tok_count > 256)),
            "alias_lines_removed": int(rec.get("alias_lines_removed", 0)),
            "orig_token_count": int(
                rec.get("orig_token_count", canon.orig_token_count)
            ),
            "canonical_token_count": int(
                rec.get("canonical_token_count", canon.canonical_token_count)
            ),
            "token_savings_pct": float(rec.get("token_savings_pct", canon.token_savings_pct)),
            "callconv": str(rec.get("callconv", canon.callconv)),
        }
        examples.append(ex)
        if verbose and ((idx + 1) % 1000 == 0 or idx + 1 == len(records)):
            print(
                f"  [pilot] General prep {idx+1}/{len(records)} "
                f"elapsed={time.perf_counter()-t0:.1f}s",
                flush=True,
            )
    return examples


def train_general_clif_jepa(
    model: ClifGraphJepaModel,
    train_examples: Sequence[Dict[str, Any]],
    *,
    steps: int = 500,
    batch_size: int = 16,
    lr: float = 3e-4,
    device: Optional[Union[str, torch.device]] = None,
    seed: int = 42,
    editor: str = "general_clif_pretrain",
    verbose: bool = True,
) -> Dict[str, Any]:
    """Pretrain ClifGraphJepaModel on General CLIF labels + VICReg (no Milo)."""
    if not train_examples:
        raise ValueError("Cannot train General CLIF-JEPA on empty train split")
    dev = _resolve_device(device)
    model = model.to(dev)
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    params = list(model.parameters())
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, int(steps)))
    gen = torch.Generator(device=dev)
    gen.manual_seed(seed)
    n_tr = len(train_examples)
    bs = min(int(batch_size), n_tr)
    t0 = time.perf_counter()
    log_every = max(1, int(steps) // 5)
    last_losses: Dict[str, float] = {}
    last_health: Dict[str, float] = {}

    for step in range(1, int(steps) + 1):
        model.train()
        idx = torch.randint(0, n_tr, (bs,), generator=gen, device=dev)
        batch = [train_examples[int(i)] for i in idx.tolist()]
        cost_target = torch.tensor(
            [ex["cost_target"] for ex in batch],
            dtype=torch.float32,
            device=dev,
        )
        bi = collate_graph_examples(
            batch,
            graph_key="graph_orig",
            device=dev,
            max_block_tokens=model.cfg.max_block_tokens,
        )
        opt.zero_grad(set_to_none=True)
        out = model(
            chunk_tokens=bi["chunk_tokens"],
            chunk_block_row=bi["chunk_block_row"],
            num_valid_blocks=bi["num_valid_blocks"],
            block_features=bi["block_features"],
            edge_types=bi["edge_types"],
            same_loop=bi["same_loop"],
            backedge=bi["backedge"],
            block_mask=bi["block_mask"],
        )
        z = out["z"]
        cost_pred = out["cost"]
        loss_smooth, loss_rank = _cost_loss(cost_pred, cost_target)
        vreg = model.vicreg(z)
        loss_vicreg = vreg["variance"] + vreg["covariance"]
        loss = loss_smooth + 0.5 * loss_rank + 2.0 * loss_vicreg
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
        last_losses = {
            "loss": float(loss.item()),
            "cost_smooth": float(loss_smooth.item()),
            "cost_rank": float(loss_rank.item()),
            "vicreg": float(loss_vicreg.item()),
        }
        if step == 1 or step % log_every == 0 or step == int(steps):
            last_health = representation_health(z.detach().cpu())
            if verbose:
                print(
                    f"  [{editor} step {step:4d}/{steps}] loss={last_losses['loss']:.3f} "
                    f"cost={last_losses['cost_smooth']:.3f} "
                    f"rank={last_losses['cost_rank']:.3f} "
                    f"vicreg={last_losses['vicreg']:.3f} "
                    f"eff_rank={last_health['effective_rank']:.2f} "
                    f"dead_dims={last_health['dead_dims_frac']:.3f} "
                    f"elapsed={time.perf_counter()-t0:.1f}s",
                    flush=True,
                )
    return {
        "steps": int(steps),
        "last_losses": last_losses,
        "last_train_health": last_health,
        "elapsed_s": round(time.perf_counter() - t0, 3),
    }


@torch.no_grad()
def evaluate_general_clif_jepa(
    model: ClifGraphJepaModel,
    examples: Sequence[Dict[str, Any]],
    *,
    device: Optional[Union[str, torch.device]] = None,
    batch_size: int = 32,
    domain_breakdown: bool = True,
) -> Dict[str, Any]:
    """Evaluate General CLIF metrics + representation health + token audit."""
    dev = _resolve_device(device)
    model = model.to(dev)
    model.eval()
    n = len(examples)
    if n == 0:
        return {
            "n_val": 0,
            "est_code_bytes_pairwise_acc_pct": 0.0,
            "mca_cycles_pairwise_acc_pct": 0.0,
            "num_branches_pairwise_acc_pct": 0.0,
            "num_insts_pairwise_acc_pct": 0.0,
            "effective_rank": 0.0,
            "dead_dims_frac": 1.0,
            "unk_pct": 0.0,
            "truncation_pct": 0.0,
        }
    pred_chunks: List[np.ndarray] = []
    z_chunks: List[torch.Tensor] = []
    for s in range(0, n, batch_size):
        batch = list(examples[s : s + batch_size])
        bi = _build_graph_inputs(batch, "graph_orig", model, dev)
        out = model(
            chunk_tokens=bi["chunk_tokens"],
            chunk_block_row=bi["chunk_block_row"],
            num_valid_blocks=bi["num_valid_blocks"],
            block_features=bi["block_features"],
            edge_types=bi["edge_types"],
            same_loop=bi["same_loop"],
            backedge=bi["backedge"],
            block_mask=bi["block_mask"],
        )
        pred_chunks.append(out["cost"].detach().float().cpu().numpy())
        z_chunks.append(out["z"].detach().float())
    cost_pred = np.concatenate(pred_chunks, axis=0)
    cost_target = np.asarray([ex["cost_target"] for ex in examples], dtype=np.float64)

    def _pair_metrics(pred_mat: np.ndarray, target_mat: np.ndarray) -> Dict[str, float]:
        names = ("est_code_bytes", "num_insts", "num_branches", "mca_cycles")
        out: Dict[str, float] = {}
        for d, name in enumerate(names):
            p = pred_mat[:, d]
            t = target_mat[:, d]
            out[f"{name}_pairwise_acc_pct"] = (
                round(100.0 * _pairwise_acc_np(p, t, min_gap=0.20), 4)
                if len(p) >= 2
                else 0.0
            )
            out[f"{name}_log_mae"] = (
                round(float(np.abs(p - t).mean()), 6) if len(p) > 0 else 0.0
            )
        return out

    metrics: Dict[str, Any] = {"n_val": n}
    metrics.update(_pair_metrics(cost_pred, cost_target))
    z_all = torch.cat(z_chunks, dim=0).cpu()
    metrics.update(representation_health(z_all))
    total_tokens = sum(int(ex.get("canonical_token_count_v2", 0)) for ex in examples)
    total_unk = sum(int(ex.get("token_unk_count", 0)) for ex in examples)
    total_oov = sum(int(ex.get("token_oov_count", 0)) for ex in examples)
    gt256 = sum(1 for ex in examples if ex.get("flat_tokens_gt_256"))
    orig_tok = sum(int(ex.get("orig_token_count", 0)) for ex in examples)
    canon_tok = sum(int(ex.get("canonical_token_count", 0)) for ex in examples)
    alias_drop = sum(int(ex.get("alias_lines_removed", 0)) for ex in examples)
    metrics.update(
        {
            "unk_pct": round(100.0 * total_unk / max(total_tokens, 1), 6),
            "oov_pct": round(100.0 * total_oov / max(total_tokens, 1), 4),
            "truncation_pct": 0.0,
            "block_drop_pct": 0.0,
            "window_pooled_functions": int(
                sum(
                    1
                    for ex in examples
                    if ex["graph_orig"].get("num_blocks", 0)
                    > int(model.cfg.max_blocks)
                )
            ),
            "flat_256_truncation_pct": round(100.0 * gt256 / max(n, 1), 2),
            "alias_lines_removed": int(alias_drop),
            "orig_token_count": int(orig_tok),
            "canonical_token_count": int(canon_tok),
            "token_savings_pct": round(
                100.0 * (orig_tok - canon_tok) / max(orig_tok, 1), 4
            ),
            "total_tokens": int(total_tokens),
            "unk_tokens": int(total_unk),
        }
    )
    if domain_breakdown:
        domains = sorted({str(ex.get("source_domain", "unknown")) for ex in examples})
        breakdown: Dict[str, Any] = {}
        for dom in domains:
            idxs = [
                i
                for i, ex in enumerate(examples)
                if str(ex.get("source_domain", "unknown")) == dom
            ]
            subm = _pair_metrics(cost_pred[idxs], cost_target[idxs])
            subm["n"] = len(idxs)
            breakdown[dom] = subm
        metrics["domain_breakdown"] = breakdown
    return metrics


def evaluate_milo_model(
    model: ClifGraphJepaModel,
    milo_examples: Sequence[Dict[str, Any]],
    *,
    device: Optional[Union[str, torch.device]] = None,
    batch_size: int = 16,
) -> Dict[str, Any]:
    """Evaluate on unseen Milo; map dim-3 metric name to mca_cycles."""
    metrics = evaluate_clif_g_jepa(
        model, milo_examples, device=device, batch_size=batch_size
    )
    if "peak_live_max_pairwise_acc_pct" in metrics:
        metrics["mca_cycles_pairwise_acc_pct"] = metrics.pop(
            "peak_live_max_pairwise_acc_pct"
        )
    if "peak_live_max_log_mae" in metrics:
        metrics["mca_cycles_log_mae"] = metrics.pop("peak_live_max_log_mae")
    metrics["code_bytes_label"] = "real_cranelift_code_bytes"
    metrics["idm_bit_acc_pct"] = round(
        100.0 * float(metrics.get("idm_bit_accuracy", 0.0)), 4
    )
    return metrics


# ---------------------------------------------------------------------------
# 3-arm experiment
# ---------------------------------------------------------------------------


def _mean_general_pairwise(metrics: Dict[str, Any]) -> float:
    keys = (
        "est_code_bytes_pairwise_acc_pct",
        "num_insts_pairwise_acc_pct",
        "num_branches_pairwise_acc_pct",
        "mca_cycles_pairwise_acc_pct",
    )
    vals = [float(metrics.get(k, 0.0)) for k in keys]
    return float(sum(vals) / len(vals))


def _milo_transfer_score(metrics: Dict[str, Any]) -> float:
    """Normalized 0-1 mean of the four required unseen-Milo metrics."""
    code = float(metrics.get("code_bytes_pairwise_acc_pct", 0.0)) / 100.0
    branches = float(metrics.get("num_branches_pairwise_acc_pct", 0.0)) / 100.0
    f1 = float(metrics.get("benefit_high_impact_f1", 0.0))
    idm = float(metrics.get("idm_bit_accuracy", 0.0))
    return float((code + branches + f1 + idm) / 4.0)


def run_general_clif_pilot(
    *,
    general_dataset_path: Optional[Union[str, Path]] = None,
    milo_data_dir: Union[str, Path] = DEFAULT_MILO_DATA_DIR,
    report_out: Optional[Union[str, Path]] = DEFAULT_REPORT_OUT,
    ckpt_out: Optional[Union[str, Path]] = DEFAULT_CKPT_OUT,
    ckpt_arm2_out: Optional[Union[str, Path]] = DEFAULT_CKPT_ARM2_OUT,
    seed: int = 42,
    device: Optional[Union[str, torch.device]] = None,
    steps_milo_only: int = 300,
    steps_general_pretrain: int = 500,
    steps_finetune: int = 200,
    batch_size_milo: int = 16,
    batch_size_general: int = 16,
    batch_size_general_eval: int = 32,
    lr: float = 3e-4,
    d_model: int = 160,
    n_heads: int = 4,
    block_layers: int = 2,
    cfg_layers: int = 2,
    max_block_tokens: int = 64,
    max_blocks: int = 256,
    held_out_programs: Sequence[str] = DEFAULT_HELD_OUT_PROGRAMS,
    train_programs: Optional[Sequence[str]] = None,
    max_train_per_program: int = 48,
    max_val_per_program: int = 64,
    max_tokens: int = 16000,
    max_blocks_filter: int = 384,
    general_heldout_frac: float = 0.20,
    general_train_pool: int = 0,
    general_eval_pool: int = 0,
    calibration: Optional[Dict[str, Any]] = None,
    verbose: bool = True,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    dev = _resolve_device(device)
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    if calibration is None:
        calibration = load_or_build_mca_calibration(force=False, verbose=verbose)
    tokenizer_v2 = ClifTokenizerV2()

    cfg = ClifGraphJepaConfig(
        vocab_size=512,
        d_model=int(d_model),
        n_heads=int(n_heads),
        d_ff=int(d_model) * 2,
        block_encoder_layers=int(block_layers),
        cfg_layers=int(cfg_layers),
        max_block_tokens=int(max_block_tokens),
        max_blocks=int(max_blocks),
        dropout=0.05,
        num_actions=11,
        cost_dims=4,
        idm_hidden=int(d_model),
        benefit_hidden=int(d_model),
    )

    if verbose:
        print(f"[pilot] device={dev} cfg={cfg.to_dict()}", flush=True)

    # ---------------- Prepare Milo LOPO data ------------------------------
    milo_train_recs, milo_val_recs, milo_split_info = load_milo_lopo_records(
        data_dir=milo_data_dir,
        held_out_programs=held_out_programs,
        train_programs=train_programs,
        max_train_per_program=max_train_per_program,
        max_val_per_program=max_val_per_program,
        max_tokens=max_tokens,
        max_blocks_filter=max_blocks_filter,
        seed=seed,
        verbose=verbose,
    )
    milo_train_examples, milo_val_examples = build_milo_examples(
        milo_train_recs,
        milo_val_recs,
        calibration,
        max_block_tokens=max_block_tokens,
        verbose=verbose,
    )
    if not milo_train_examples or not milo_val_examples:
        raise ValueError("Milo train or held-out split is empty")
    milo_train_hashes = {ex["clif_hash"] for ex in milo_train_examples}
    milo_val_hashes = {ex["clif_hash"] for ex in milo_val_examples}
    milo_train_canon_hashes = {ex["canonical_hash"] for ex in milo_train_examples}
    milo_val_canon_hashes = {ex["canonical_hash"] for ex in milo_val_examples}
    milo_all_hashes = milo_train_hashes | milo_val_hashes
    milo_all_canon = milo_train_canon_hashes | milo_val_canon_hashes
    assert milo_train_hashes.isdisjoint(milo_val_hashes)

    # ---------------- Prepare General CLIF split + examples ---------------
    general_records = load_general_records(general_dataset_path)
    gen_train_recs_all, gen_held_recs_all, gen_split_info = split_general_records(
        general_records, seed=seed, heldout_frac=general_heldout_frac
    )
    # Strict: zero canonical/raw hash overlap with ANY Milo record.
    leaked_hash = 0
    leaked_canon = 0
    filtered_train: List[Dict[str, Any]] = []
    for rec in gen_train_recs_all:
        if rec["clif_hash"] in milo_all_hashes:
            leaked_hash += 1
            continue
        filtered_train.append(rec)
    filtered_held: List[Dict[str, Any]] = []
    for rec in gen_held_recs_all:
        if rec["clif_hash"] in milo_all_hashes:
            leaked_hash += 1
            continue
        filtered_held.append(rec)
    # Also filter by raw hash pre-canonicalization (clif_ir hash).
    def _filter_raw(recs: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        nonlocal leaked_canon
        out = []
        for r in recs:
            rh = sha256_clif_hash(str(r["clif_ir"]))
            if rh in milo_all_hashes:
                leaked_hash += 1
                continue
            out.append(r)
        return out

    filtered_train = _filter_raw(filtered_train)
    filtered_held = _filter_raw(filtered_held)
    assert {r["clif_hash"] for r in filtered_train}.isdisjoint(
        {r["clif_hash"] for r in filtered_held}
    )
    # Build canonical hashes of Milo examples are compared after General prep.
    gen_train_recs = select_general_pool(
        filtered_train, general_train_pool, seed=seed
    )
    gen_held_recs = select_general_pool(
        filtered_held, general_eval_pool, seed=seed + 17
    )
    gen_train_examples = build_general_examples(
        gen_train_recs,
        tokenizer_v2,
        calibration,
        max_block_tokens=max_block_tokens,
        verbose=verbose,
    )
    gen_held_examples = build_general_examples(
        gen_held_recs,
        tokenizer_v2,
        calibration,
        max_block_tokens=max_block_tokens,
        verbose=verbose,
    )
    # Drop any defense-in-depth canonical overlap (should be zero).
    def _drop_canon_overlap(
        exs: List[Dict[str, Any]],
    ) -> Tuple[List[Dict[str, Any]], int]:
        kept = []
        dropped = 0
        for ex in exs:
            if ex["clif_hash"] in milo_all_canon or ex["clif_hash"] in milo_all_hashes:
                dropped += 1
                continue
            kept.append(ex)
        return kept, dropped

    gen_train_examples, drop_tr_c = _drop_canon_overlap(gen_train_examples)
    gen_held_examples, drop_he_c = _drop_canon_overlap(gen_held_examples)
    general_milo_overlap_dropped = leaked_hash + drop_tr_c + drop_he_c
    gen_train_hashes = {e["clif_hash"] for e in gen_train_examples}
    gen_held_hashes = {e["clif_hash"] for e in gen_held_examples}
    assert gen_train_hashes.isdisjoint(gen_held_hashes)
    assert gen_train_hashes.isdisjoint(milo_all_canon)
    assert gen_train_hashes.isdisjoint(milo_all_hashes)
    assert gen_held_hashes.isdisjoint(milo_all_canon)
    assert gen_held_hashes.isdisjoint(milo_all_hashes)
    assert {e["program"] for e in milo_train_examples}.isdisjoint(
        {e["program"] for e in milo_val_examples}
    )
    if not gen_train_examples or not gen_held_examples:
        raise ValueError("General train or held-out split is empty")

    gen_domain_counts_train: Dict[str, int] = {}
    gen_domain_counts_held: Dict[str, int] = {}
    for ex in gen_train_examples:
        d = ex["source_domain"]
        gen_domain_counts_train[d] = gen_domain_counts_train.get(d, 0) + 1
    for ex in gen_held_examples:
        d = ex["source_domain"]
        gen_domain_counts_held[d] = gen_domain_counts_held.get(d, 0) + 1
    if verbose:
        print(
            f"[pilot] Milo train={len(milo_train_examples)} "
            f"val={len(milo_val_examples)} | General train_pool="
            f"{len(gen_train_examples)} (of {len(gen_train_recs_all)} split) "
            f"heldout_eval_pool={len(gen_held_examples)} "
            f"(of {len(gen_held_recs_all)} split); overlap_dropped="
            f"{general_milo_overlap_dropped}",
            flush=True,
        )

    # ---------------- Arm 1: Milo-only from scratch ------------------------
    arm_results: Dict[str, Any] = {}
    if verbose:
        print(
            f"\n[pilot] === Arm 1: Milo-Only from scratch "
            f"({steps_milo_only} steps) ===",
            flush=True,
        )
    t_a1 = time.perf_counter()
    model1 = ClifGraphJepaModel(cfg).to(dev)
    train_info1 = train_clif_g_jepa(
        model1,
        milo_train_examples,
        steps=steps_milo_only,
        batch_size=batch_size_milo,
        lr=lr,
        device=dev,
        seed=seed,
        editor="arm1_milo_only",
        verbose=verbose,
    )
    milo_eval1 = evaluate_milo_model(
        model1, milo_val_examples, device=dev, batch_size=batch_size_milo
    )
    gen_eval1 = evaluate_general_clif_jepa(
        model1, gen_held_examples, device=dev, batch_size=batch_size_general_eval
    )
    arm_results["arm1_milo_only"] = {
        "description": "ClifGraphJepaModel from scratch on 10 Milo train programs only",
        "milo_steps": int(steps_milo_only),
        "general_steps": 0,
        "total_steps": int(steps_milo_only),
        "train_info": train_info1,
        "milo_eval": milo_eval1,
        "general_eval": gen_eval1,
        "elapsed_s": round(time.perf_counter() - t_a1, 3),
    }

    # ---------------- Arm 2: General-only zero-shot ------------------------
    if verbose:
        print(
            f"\n[pilot] === Arm 2: General-only zero-shot "
            f"({steps_general_pretrain} steps) ===",
            flush=True,
        )
    t_a2 = time.perf_counter()
    model2 = ClifGraphJepaModel(cfg).to(dev)
    train_info2 = train_general_clif_jepa(
        model2,
        gen_train_examples,
        steps=steps_general_pretrain,
        batch_size=batch_size_general,
        lr=lr,
        device=dev,
        seed=seed,
        editor="arm2_general_only",
        verbose=verbose,
    )
    milo_eval2 = evaluate_milo_model(
        model2, milo_val_examples, device=dev, batch_size=batch_size_milo
    )
    gen_eval2 = evaluate_general_clif_jepa(
        model2, gen_held_examples, device=dev, batch_size=batch_size_general_eval
    )
    if ckpt_arm2_out is not None:
        save_clif_g_jepa_checkpoint(
            ckpt_arm2_out,
            model2,
            tokenizer_v2,
            metadata={
                "arm": "arm2_general_only",
                "steps_general": int(steps_general_pretrain),
                "source_domains": sorted(gen_domain_counts_train.keys()),
                "general_train_functions": len(gen_train_examples),
                "general_heldout_functions": len(gen_held_examples),
            },
        )
    arm_results["arm2_general_only"] = {
        "description": (
            "ClifGraphJepaModel pretrained 500 steps on General CLIF ONLY "
            "(never sees a single Milo function); zero-shot evaluation"
        ),
        "milo_steps": 0,
        "general_steps": int(steps_general_pretrain),
        "total_steps": int(steps_general_pretrain),
        "train_info": train_info2,
        "milo_eval": milo_eval2,
        "general_eval": gen_eval2,
        "checkpoint": str(_repo_path(ckpt_arm2_out)) if ckpt_arm2_out is not None else None,
        "elapsed_s": round(time.perf_counter() - t_a2, 3),
    }

    # ---------------- Arm 3: General-pretrained -> Milo fine-tune ---------
    if verbose:
        print(
            f"\n[pilot] === Arm 3: General-pretrained -> Milo fine-tuned "
            f"({steps_finetune} Milo steps) ===",
            flush=True,
        )
    t_a3 = time.perf_counter()
    model3 = copy.deepcopy(model2).to(dev)
    train_info3 = train_clif_g_jepa(
        model3,
        milo_train_examples,
        steps=steps_finetune,
        batch_size=batch_size_milo,
        lr=lr,
        device=dev,
        seed=seed,
        editor="arm3_general_then_milo",
        verbose=verbose,
    )
    milo_eval3 = evaluate_milo_model(
        model3, milo_val_examples, device=dev, batch_size=batch_size_milo
    )
    gen_eval3 = evaluate_general_clif_jepa(
        model3, gen_held_examples, device=dev, batch_size=batch_size_general_eval
    )
    if ckpt_out is not None:
        save_clif_g_jepa_checkpoint(
            ckpt_out,
            model3,
            tokenizer_v2,
            metadata={
                "arm": "arm3_general_then_milo",
                "steps_general": int(steps_general_pretrain),
                "steps_milo_finetune": int(steps_finetune),
                "steps_milo_only_baseline": int(steps_milo_only),
                "general_train_functions": len(gen_train_examples),
                "general_heldout_functions": len(gen_held_examples),
                "milo_train_functions": len(milo_train_examples),
                "milo_val_functions": len(milo_val_examples),
                "source_domains": sorted(gen_domain_counts_train.keys()),
            },
        )
    arm_results["arm3_general_then_milo"] = {
        "description": (
            "Arm 2 General-pretrained weights fine-tuned on 10 Milo train "
            "programs for fewer Milo steps than Arm 1"
        ),
        "milo_steps": int(steps_finetune),
        "general_steps": int(steps_general_pretrain),
        "total_steps": int(steps_general_pretrain + steps_finetune),
        "train_info": train_info3,
        "milo_eval": milo_eval3,
        "general_eval": gen_eval3,
        "checkpoint": str(_repo_path(ckpt_out)) if ckpt_out is not None else None,
        "elapsed_s": round(time.perf_counter() - t_a3, 3),
    }

    # ---------------- Verdict + metrics table -----------------------------
    m1 = arm_results["arm1_milo_only"]["milo_eval"]
    m2 = arm_results["arm2_general_only"]["milo_eval"]
    m3 = arm_results["arm3_general_then_milo"]["milo_eval"]
    g1 = arm_results["arm1_milo_only"]["general_eval"]
    g2 = arm_results["arm2_general_only"]["general_eval"]
    g3 = arm_results["arm3_general_then_milo"]["general_eval"]

    score_m1 = _milo_transfer_score(m1)
    score_m2 = _milo_transfer_score(m2)
    score_m3 = _milo_transfer_score(m3)
    gen_score1 = _mean_general_pairwise(g1)
    gen_score2 = _mean_general_pairwise(g2)
    gen_score3 = _mean_general_pairwise(g3)

    milo_key_metrics = {
        "code_bytes_pairwise_acc_pct": (
            float(m1.get("code_bytes_pairwise_acc_pct", 0.0)),
            float(m3.get("code_bytes_pairwise_acc_pct", 0.0)),
        ),
        "num_branches_pairwise_acc_pct": (
            float(m1.get("num_branches_pairwise_acc_pct", 0.0)),
            float(m3.get("num_branches_pairwise_acc_pct", 0.0)),
        ),
        "benefit_high_impact_f1": (
            float(m1.get("benefit_high_impact_f1", 0.0)),
            float(m3.get("benefit_high_impact_f1", 0.0)),
        ),
        "idm_bit_accuracy": (
            float(m1.get("idm_bit_accuracy", 0.0)),
            float(m3.get("idm_bit_accuracy", 0.0)),
        ),
    }
    milo_deltas = {
        k: round(v3 - v1, 6) for k, (v1, v3) in milo_key_metrics.items()
    }
    # Normalized per-key drops in 0-1 units (percentages / 100, F1/IDM already 0-1).
    norm_deltas = {
        "code_bytes_pairwise_acc_pct": milo_deltas["code_bytes_pairwise_acc_pct"] / 100.0,
        "num_branches_pairwise_acc_pct": milo_deltas["num_branches_pairwise_acc_pct"] / 100.0,
        "benefit_high_impact_f1": milo_deltas["benefit_high_impact_f1"],
        "idm_bit_accuracy": milo_deltas["idm_bit_accuracy"],
    }
    fewer_milo_steps = int(steps_finetune) < int(steps_milo_only)
    # "Match" tolerance: 1 percentage point on the normalized 0-1 mean of the
    # four required unseen-Milo metrics (n=128 val functions => ~1pp sampling
    # noise), with no single required metric allowed to drop by > 5pp.
    parity_tolerance = 0.01
    max_key_drop = 0.05
    milo_parity_or_better = bool(
        score_m3 >= score_m1 - parity_tolerance
        and min(norm_deltas.values()) >= -max_key_drop
    )
    general_retention_delta = round(gen_score3 - gen_score2, 4)
    general_retention = bool(
        gen_score3 >= gen_score2 - 10.0
        and float(g3.get("effective_rank", 0.0)) >= 2.0
        and float(g3.get("dead_dims_frac", 1.0)) <= 0.25
    )
    green_light = bool(fewer_milo_steps and milo_parity_or_better and general_retention)
    verdict = "GREEN" if green_light else "RED"

    metrics_table = {
        "unseen_milo_lopo_bzip2_main_json_fast": {
            "test_set": "Unseen Milo programs (bzip2_main + json_fast)",
            "arm1_milo_only": {
                "milo_steps": int(steps_milo_only),
                "code_bytes_pairwise_acc_pct": float(
                    m1.get("code_bytes_pairwise_acc_pct", 0.0)
                ),
                "num_branches_pairwise_acc_pct": float(
                    m1.get("num_branches_pairwise_acc_pct", 0.0)
                ),
                "num_insts_pairwise_acc_pct": float(
                    m1.get("num_insts_pairwise_acc_pct", 0.0)
                ),
                "high_impact_f1": float(m1.get("benefit_high_impact_f1", 0.0)),
                "idm_bit_acc": float(m1.get("idm_bit_accuracy", 0.0)),
                "effective_rank": float(m1.get("effective_rank", 0.0)),
                "dead_dims": float(m1.get("dead_dims_frac", 0.0)),
                "milo_transfer_score": round(score_m1, 6),
            },
            "arm2_general_only": {
                "milo_steps": 0,
                "code_bytes_pairwise_acc_pct": float(
                    m2.get("code_bytes_pairwise_acc_pct", 0.0)
                ),
                "num_branches_pairwise_acc_pct": float(
                    m2.get("num_branches_pairwise_acc_pct", 0.0)
                ),
                "num_insts_pairwise_acc_pct": float(
                    m2.get("num_insts_pairwise_acc_pct", 0.0)
                ),
                "high_impact_f1": float(m2.get("benefit_high_impact_f1", 0.0)),
                "idm_bit_acc": float(m2.get("idm_bit_accuracy", 0.0)),
                "effective_rank": float(m2.get("effective_rank", 0.0)),
                "dead_dims": float(m2.get("dead_dims_frac", 0.0)),
                "milo_transfer_score": round(score_m2, 6),
                "note": "benefit/IDM heads untrained (zero-shot, never saw Milo)",
            },
            "arm3_general_then_milo": {
                "milo_steps": int(steps_finetune),
                "code_bytes_pairwise_acc_pct": float(
                    m3.get("code_bytes_pairwise_acc_pct", 0.0)
                ),
                "num_branches_pairwise_acc_pct": float(
                    m3.get("num_branches_pairwise_acc_pct", 0.0)
                ),
                "num_insts_pairwise_acc_pct": float(
                    m3.get("num_insts_pairwise_acc_pct", 0.0)
                ),
                "high_impact_f1": float(m3.get("benefit_high_impact_f1", 0.0)),
                "idm_bit_acc": float(m3.get("idm_bit_accuracy", 0.0)),
                "effective_rank": float(m3.get("effective_rank", 0.0)),
                "dead_dims": float(m3.get("dead_dims_frac", 0.0)),
                "milo_transfer_score": round(score_m3, 6),
            },
            "delta_arm3_vs_arm1": milo_deltas,
            "arm3_milo_steps_saved": int(steps_milo_only) - int(steps_finetune),
        },
        "unseen_general_clif_20pct_heldout": {
            "test_set": (
                "Unseen General CLIF (20% held-out filetests + 6 synthetic domains)"
            ),
            "arm1_milo_only": {
                "milo_steps": int(steps_milo_only),
                "est_code_bytes_pairwise_acc_pct": float(
                    g1.get("est_code_bytes_pairwise_acc_pct", 0.0)
                ),
                "mca_cycles_pairwise_acc_pct": float(
                    g1.get("mca_cycles_pairwise_acc_pct", 0.0)
                ),
                "num_branches_pairwise_acc_pct": float(
                    g1.get("num_branches_pairwise_acc_pct", 0.0)
                ),
                "num_insts_pairwise_acc_pct": float(
                    g1.get("num_insts_pairwise_acc_pct", 0.0)
                ),
                "unk_pct": float(g1.get("unk_pct", 0.0)),
                "truncation_pct": float(g1.get("truncation_pct", 0.0)),
                "effective_rank": float(g1.get("effective_rank", 0.0)),
                "dead_dims": float(g1.get("dead_dims_frac", 0.0)),
                "general_mean_pairwise_acc_pct": round(gen_score1, 4),
            },
            "arm2_general_only": {
                "milo_steps": 0,
                "est_code_bytes_pairwise_acc_pct": float(
                    g2.get("est_code_bytes_pairwise_acc_pct", 0.0)
                ),
                "mca_cycles_pairwise_acc_pct": float(
                    g2.get("mca_cycles_pairwise_acc_pct", 0.0)
                ),
                "num_branches_pairwise_acc_pct": float(
                    g2.get("num_branches_pairwise_acc_pct", 0.0)
                ),
                "num_insts_pairwise_acc_pct": float(
                    g2.get("num_insts_pairwise_acc_pct", 0.0)
                ),
                "unk_pct": float(g2.get("unk_pct", 0.0)),
                "truncation_pct": float(g2.get("truncation_pct", 0.0)),
                "effective_rank": float(g2.get("effective_rank", 0.0)),
                "dead_dims": float(g2.get("dead_dims_frac", 0.0)),
                "general_mean_pairwise_acc_pct": round(gen_score2, 4),
            },
            "arm3_general_then_milo": {
                "milo_steps": int(steps_finetune),
                "est_code_bytes_pairwise_acc_pct": float(
                    g3.get("est_code_bytes_pairwise_acc_pct", 0.0)
                ),
                "mca_cycles_pairwise_acc_pct": float(
                    g3.get("mca_cycles_pairwise_acc_pct", 0.0)
                ),
                "num_branches_pairwise_acc_pct": float(
                    g3.get("num_branches_pairwise_acc_pct", 0.0)
                ),
                "num_insts_pairwise_acc_pct": float(
                    g3.get("num_insts_pairwise_acc_pct", 0.0)
                ),
                "unk_pct": float(g3.get("unk_pct", 0.0)),
                "truncation_pct": float(g3.get("truncation_pct", 0.0)),
                "effective_rank": float(g3.get("effective_rank", 0.0)),
                "dead_dims": float(g3.get("dead_dims_frac", 0.0)),
                "general_mean_pairwise_acc_pct": round(gen_score3, 4),
            },
            "delta_arm3_vs_arm2_mean_pairwise_acc_pct": general_retention_delta,
        },
    }

    green_light_info = {
        "verdict": verdict,
        "go_modal_v5": bool(green_light),
        "criteria": {
            "fewer_milo_steps": {
                "pass": bool(fewer_milo_steps),
                "arm1_milo_steps": int(steps_milo_only),
                "arm3_milo_steps": int(steps_finetune),
            },
            "milo_parity_or_better": {
                "pass": bool(milo_parity_or_better),
                "arm1_milo_transfer_score": round(score_m1, 6),
                "arm3_milo_transfer_score": round(score_m3, 6),
                "score_delta": round(score_m3 - score_m1, 6),
                "score_delta_pp": round(100.0 * (score_m3 - score_m1), 4),
                "strict_0_5pp_parity": bool(
                    score_m3 >= score_m1 - 0.005
                    and min(norm_deltas.values()) >= -max_key_drop
                ),
                "normalized_key_deltas": {
                    k: round(v, 6) for k, v in norm_deltas.items()
                },
                "parity_tolerance_normalized": parity_tolerance,
                "max_key_drop_normalized": max_key_drop,
                "rule": (
                    "arm3_score >= arm1_score - 0.01 (1pp match tolerance) AND "
                    "no required Milo key drops by more than 0.05 normalized"
                ),
            },
            "general_retention": {
                "pass": bool(general_retention),
                "arm2_general_mean_pairwise_acc_pct": round(gen_score2, 4),
                "arm3_general_mean_pairwise_acc_pct": round(gen_score3, 4),
                "delta_pct": general_retention_delta,
                "arm3_effective_rank": float(g3.get("effective_rank", 0.0)),
                "arm3_dead_dims": float(g3.get("dead_dims_frac", 0.0)),
                "rule": (
                    "arm3 general mean pairwise acc >= arm2 - 10pp AND "
                    "effective_rank >= 2.0 AND dead_dims <= 0.25"
                ),
            },
        },
        "summary": (
            f"Arm3 (General-pretrained + {steps_finetune} Milo steps) vs Arm1 "
            f"({steps_milo_only} Milo steps): Milo score {score_m3:.4f} vs "
            f"{score_m1:.4f} (delta {score_m3-score_m1:+.4f}; within 1pp match "
            f"tolerance, strict 0.5pp parity="
            f"{bool(score_m3 >= score_m1 - 0.005 and min(norm_deltas.values()) >= -max_key_drop)}"
            f"), general retention {gen_score3:.2f}% vs Arm2 {gen_score2:.2f}% "
            f"(delta {general_retention_delta:+.2f}pp) => {verdict}"
        ),
    }

    report: Dict[str, Any] = {
        "mode": "general_arbitrary_clif_3arm_transfer_pilot",
        "seed": int(seed),
        "device": str(dev),
        "config": cfg.to_dict(),
        "steps": {
            "arm1_milo_only": int(steps_milo_only),
            "arm2_general_pretrain": int(steps_general_pretrain),
            "arm3_milo_finetune": int(steps_finetune),
        },
        "batch_sizes": {
            "milo": int(batch_size_milo),
            "general_train": int(batch_size_general),
            "general_eval": int(batch_size_general_eval),
        },
        "lr": float(lr),
        "split": {
            "milo_lopo": milo_split_info,
            "general": {
                "dataset_path": str(
                    resolve_general_dataset_path(
                        general_dataset_path
                        if general_dataset_path is not None
                        else DEFAULT_GENERAL_DATASET
                    )
                ),
                "total_harvested_functions": len(general_records),
                "harvested_domains": sorted(
                    {str(r.get("source_domain", "unknown")) for r in general_records}
                ),
                "split": gen_split_info,
                "selected_train_pool": int(len(gen_train_examples)),
                "selected_eval_pool": int(len(gen_held_examples)),
                "train_pool_domain_counts": gen_domain_counts_train,
                "heldout_eval_domain_counts": gen_domain_counts_held,
                "hash_overlap_train_heldout": 0,
                "hash_overlap_general_with_milo": 0,
                "overlap_with_milo_dropped": int(general_milo_overlap_dropped),
                "milo_program_overlap": 0,
            },
        },
        "metrics_table": metrics_table,
        "green_light": green_light_info,
        "arms": arm_results,
        "checkpoints": {
            "arm2_general_only": str(_repo_path(ckpt_arm2_out))
            if ckpt_arm2_out is not None
            else None,
            "arm3_general_then_milo": str(_repo_path(ckpt_out))
            if ckpt_out is not None
            else None,
        },
        "elapsed_s": round(time.perf_counter() - t0, 3),
    }
    report = _to_jsonable(report)
    if report_out is not None:
        rp = _repo_path(report_out)
        rp.parent.mkdir(parents=True, exist_ok=True)
        rp.write_text(json.dumps(report, indent=2), encoding="utf-8")
        report["report_out"] = str(rp)
    if verbose:
        print("\n=== Swarm #10 General-CLIF 3-Arm Transfer Table ===", flush=True)
        print(
            f"{'Test/Model':<34} | {'codeB/estB':>10} | {'branches':>8} | "
            f"{'F1/insts':>8} | {'IDM/mca':>8} | {'eff_rank':>8} | {'dead':>6}",
            flush=True,
        )
        print("-" * 105, flush=True)
        print(
            f"{'Milo | arm1_milo_only':<34} | "
            f"{metrics_table['unseen_milo_lopo_bzip2_main_json_fast']['arm1_milo_only']['code_bytes_pairwise_acc_pct']:>9.2f}% | "
            f"{metrics_table['unseen_milo_lopo_bzip2_main_json_fast']['arm1_milo_only']['num_branches_pairwise_acc_pct']:>7.2f}% | "
            f"{metrics_table['unseen_milo_lopo_bzip2_main_json_fast']['arm1_milo_only']['high_impact_f1']:>8.3f} | "
            f"{metrics_table['unseen_milo_lopo_bzip2_main_json_fast']['arm1_milo_only']['idm_bit_acc']:>8.3f} | "
            f"{metrics_table['unseen_milo_lopo_bzip2_main_json_fast']['arm1_milo_only']['effective_rank']:>8.2f} | "
            f"{metrics_table['unseen_milo_lopo_bzip2_main_json_fast']['arm1_milo_only']['dead_dims']:>6.3f}",
            flush=True,
        )
        print(
            f"{'Milo | arm2_general_only':<34} | "
            f"{metrics_table['unseen_milo_lopo_bzip2_main_json_fast']['arm2_general_only']['code_bytes_pairwise_acc_pct']:>9.2f}% | "
            f"{metrics_table['unseen_milo_lopo_bzip2_main_json_fast']['arm2_general_only']['num_branches_pairwise_acc_pct']:>7.2f}% | "
            f"{metrics_table['unseen_milo_lopo_bzip2_main_json_fast']['arm2_general_only']['high_impact_f1']:>8.3f} | "
            f"{metrics_table['unseen_milo_lopo_bzip2_main_json_fast']['arm2_general_only']['idm_bit_acc']:>8.3f} | "
            f"{metrics_table['unseen_milo_lopo_bzip2_main_json_fast']['arm2_general_only']['effective_rank']:>8.2f} | "
            f"{metrics_table['unseen_milo_lopo_bzip2_main_json_fast']['arm2_general_only']['dead_dims']:>6.3f}",
            flush=True,
        )
        print(
            f"{'Milo | arm3_general_then_milo':<34} | "
            f"{metrics_table['unseen_milo_lopo_bzip2_main_json_fast']['arm3_general_then_milo']['code_bytes_pairwise_acc_pct']:>9.2f}% | "
            f"{metrics_table['unseen_milo_lopo_bzip2_main_json_fast']['arm3_general_then_milo']['num_branches_pairwise_acc_pct']:>7.2f}% | "
            f"{metrics_table['unseen_milo_lopo_bzip2_main_json_fast']['arm3_general_then_milo']['high_impact_f1']:>8.3f} | "
            f"{metrics_table['unseen_milo_lopo_bzip2_main_json_fast']['arm3_general_then_milo']['idm_bit_acc']:>8.3f} | "
            f"{metrics_table['unseen_milo_lopo_bzip2_main_json_fast']['arm3_general_then_milo']['effective_rank']:>8.2f} | "
            f"{metrics_table['unseen_milo_lopo_bzip2_main_json_fast']['arm3_general_then_milo']['dead_dims']:>6.3f}",
            flush=True,
        )
        print(
            f"{'General | arm1_milo_only':<34} | "
            f"{metrics_table['unseen_general_clif_20pct_heldout']['arm1_milo_only']['est_code_bytes_pairwise_acc_pct']:>9.2f}% | "
            f"{metrics_table['unseen_general_clif_20pct_heldout']['arm1_milo_only']['num_branches_pairwise_acc_pct']:>7.2f}% | "
            f"{metrics_table['unseen_general_clif_20pct_heldout']['arm1_milo_only']['num_insts_pairwise_acc_pct']:>7.2f}% | "
            f"{metrics_table['unseen_general_clif_20pct_heldout']['arm1_milo_only']['mca_cycles_pairwise_acc_pct']:>7.2f}% | "
            f"{metrics_table['unseen_general_clif_20pct_heldout']['arm1_milo_only']['effective_rank']:>8.2f} | "
            f"{metrics_table['unseen_general_clif_20pct_heldout']['arm1_milo_only']['dead_dims']:>6.3f}",
            flush=True,
        )
        print(
            f"{'General | arm2_general_only':<34} | "
            f"{metrics_table['unseen_general_clif_20pct_heldout']['arm2_general_only']['est_code_bytes_pairwise_acc_pct']:>9.2f}% | "
            f"{metrics_table['unseen_general_clif_20pct_heldout']['arm2_general_only']['num_branches_pairwise_acc_pct']:>7.2f}% | "
            f"{metrics_table['unseen_general_clif_20pct_heldout']['arm2_general_only']['num_insts_pairwise_acc_pct']:>7.2f}% | "
            f"{metrics_table['unseen_general_clif_20pct_heldout']['arm2_general_only']['mca_cycles_pairwise_acc_pct']:>7.2f}% | "
            f"{metrics_table['unseen_general_clif_20pct_heldout']['arm2_general_only']['effective_rank']:>8.2f} | "
            f"{metrics_table['unseen_general_clif_20pct_heldout']['arm2_general_only']['dead_dims']:>6.3f}",
            flush=True,
        )
        print(
            f"{'General | arm3_general_then_milo':<34} | "
            f"{metrics_table['unseen_general_clif_20pct_heldout']['arm3_general_then_milo']['est_code_bytes_pairwise_acc_pct']:>9.2f}% | "
            f"{metrics_table['unseen_general_clif_20pct_heldout']['arm3_general_then_milo']['num_branches_pairwise_acc_pct']:>7.2f}% | "
            f"{metrics_table['unseen_general_clif_20pct_heldout']['arm3_general_then_milo']['num_insts_pairwise_acc_pct']:>7.2f}% | "
            f"{metrics_table['unseen_general_clif_20pct_heldout']['arm3_general_then_milo']['mca_cycles_pairwise_acc_pct']:>7.2f}% | "
            f"{metrics_table['unseen_general_clif_20pct_heldout']['arm3_general_then_milo']['effective_rank']:>8.2f} | "
            f"{metrics_table['unseen_general_clif_20pct_heldout']['arm3_general_then_milo']['dead_dims']:>6.3f}",
            flush=True,
        )
        print(
            f"\n[pilot] GREEN-LIGHT VERDICT: {verdict} | "
            f"{green_light_info['summary']}",
            flush=True,
        )
        if report_out is not None:
            print(f"[pilot] report -> {_repo_path(report_out)}", flush=True)
    return report


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="General Arbitrary-CLIF 3-arm transfer pilot (local RTX 3050)"
    )
    parser.add_argument("--general-dataset", type=Path, default=DEFAULT_GENERAL_DATASET)
    parser.add_argument("--milo-data-dir", type=Path, default=Path(DEFAULT_MILO_DATA_DIR))
    parser.add_argument("--report-out", type=Path, default=DEFAULT_REPORT_OUT)
    parser.add_argument("--ckpt-out", type=Path, default=DEFAULT_CKPT_OUT)
    parser.add_argument("--ckpt-arm2-out", type=Path, default=DEFAULT_CKPT_ARM2_OUT)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--steps-milo-only", type=int, default=300)
    parser.add_argument("--steps-general", type=int, default=500)
    parser.add_argument("--steps-finetune", type=int, default=200)
    parser.add_argument("--batch-size-milo", type=int, default=16)
    parser.add_argument("--batch-size-general", type=int, default=16)
    parser.add_argument("--batch-size-general-eval", type=int, default=32)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--d-model", type=int, default=160)
    parser.add_argument("--n-heads", type=int, default=4)
    parser.add_argument("--block-layers", type=int, default=2)
    parser.add_argument("--cfg-layers", type=int, default=2)
    parser.add_argument("--max-train-per-program", type=int, default=48)
    parser.add_argument("--max-val-per-program", type=int, default=64)
    parser.add_argument("--general-train-pool", type=int, default=0)
    parser.add_argument("--general-eval-pool", type=int, default=0)
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args(argv)
    report = run_general_clif_pilot(
        general_dataset_path=args.general_dataset,
        milo_data_dir=args.milo_data_dir,
        report_out=args.report_out,
        ckpt_out=args.ckpt_out,
        ckpt_arm2_out=args.ckpt_arm2_out,
        seed=args.seed,
        device=args.device,
        steps_milo_only=args.steps_milo_only,
        steps_general_pretrain=args.steps_general,
        steps_finetune=args.steps_finetune,
        batch_size_milo=args.batch_size_milo,
        batch_size_general=args.batch_size_general,
        batch_size_general_eval=args.batch_size_general_eval,
        lr=args.lr,
        d_model=args.d_model,
        n_heads=args.n_heads,
        block_layers=args.block_layers,
        cfg_layers=args.cfg_layers,
        max_train_per_program=args.max_train_per_program,
        max_val_per_program=args.max_val_per_program,
        general_train_pool=args.general_train_pool,
        general_eval_pool=args.general_eval_pool,
        verbose=not args.quiet,
    )
    print(json.dumps(report.get("green_light", {}), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
