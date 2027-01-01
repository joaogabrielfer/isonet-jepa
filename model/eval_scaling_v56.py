"""Multi-scale strict-OOD evaluation harness for v5.6 scaled Rootstock models.

Evaluates one or more checkpoints on three strictly unseen slices:

  1. ``heldout_milo``   -- whole-program LOPO Milo programs (e.g. bzip2_main,
     json_fast), loaded from ``--milo-dir``.
  2. ``heldout_sqlite`` -- a held-out ``sqlite_main`` sample.
  3. ``ood_domains``    -- arbitrary non-Milo CLIF domains (``filetests`` plus
     held-out ``rust_wasm_*`` domains if present) from ``--diverse-jsonl``.

All slices are deduplicated by ``clif_hash`` and rewritten with the fast Rust
``verifier clif-opt`` engine when available (falling back to the Python
rewriter automatically).

Example::

    python -m model.eval_scaling_v56 \
      --ckpts v55_rootstock=checkpoints/v5/clif_g_jepa_v55_rootstock.pt,\
v55_384=checkpoints/v5/clif_g_jepa_v55_384.pt \
      --max-per-slice 16 --device cuda --out-json runs/v56_scaling_eval.json
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch

from model.clif_g_jepa import (
    ClifTokenizerV2,
    _load_and_sample_program,
    _raw_block_count,
    _resolve_device,
    evaluate_clif_g_jepa,
    load_clif_g_jepa_checkpoint,
)
from model.clif_jepa import ClifTokenizer
from model.clif_superopt import sha256_clif_hash
from model.train_v55_rootstock import (
    DEFAULT_MILO_DATA_DIR,
    _resolve_milo_data_dir,
    _resolve_repo_file,
    build_v55_examples,
)

DEFAULT_DIVERSE_JSONL = "data/diverse_clif_v56/diverse_clif.jsonl"
FALLBACK_DIVERSE_JSONL = "data/general_clif_pilot/general_clif.jsonl"
DEFAULT_HOLDOUT_MILO = "bzip2_main,json_fast"
DEFAULT_HOLDOUT_DOMAINS = "rust_wasm_crypto_compress,rust_wasm_o2"
DEFAULT_SQLITE_PROGRAM = "sqlite_main"
DEFAULT_OUT_JSON = "runs/v56_scaling_eval.json"


def _parse_csv_list(text: str) -> List[str]:
    out: List[str] = []
    seen: set = set()
    for part in str(text or "").split(","):
        s = part.strip()
        if s and s not in seen:
            seen.add(s)
            out.append(s)
    return out


def _dedup_records(
    records: Sequence[Dict[str, Any]], limit: Optional[int] = None
) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    seen: set = set()
    for r in records:
        h = str(r.get("clif_hash") or sha256_clif_hash(str(r.get("clif_ir", ""))))
        if h in seen:
            continue
        seen.add(h)
        out.append(r)
        if limit is not None and len(out) >= int(limit):
            break
    return out


def _round_robin_merge(
    per_program: Sequence[Sequence[Dict[str, Any]]],
    limit: int,
    seen: set,
) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    cursors = [0] * len(per_program)
    progressed = True
    while len(out) < limit and progressed:
        progressed = False
        for li, recs in enumerate(per_program):
            while cursors[li] < len(recs):
                r = recs[cursors[li]]
                cursors[li] += 1
                h = str(r.get("clif_hash", ""))
                if h in seen:
                    continue
                seen.add(h)
                out.append(r)
                progressed = True
                break
            if len(out) >= limit:
                break
    return out


def load_heldout_milo_slice(
    milo_dir: Path,
    programs: Sequence[str],
    *,
    max_per_slice: int = 400,
    max_tokens: int = 4000,
    max_blocks_filter: int = 128,
    seed: int = 42,
) -> List[Dict[str, Any]]:
    files = {fp.stem: fp for fp in sorted(milo_dir.glob("*.jsonl"))}
    present = [p for p in programs if p in files]
    if not present:
        return []
    per_prog = max(1, int(math.ceil(max_per_slice / len(present))))
    per_program: List[List[Dict[str, Any]]] = []
    for name in present:
        recs, _stats = _load_and_sample_program(
            files[name],
            max_n=per_prog,
            max_tokens=max_tokens,
            max_blocks_filter=max_blocks_filter,
            seed=seed,
        )
        per_program.append(recs)
    return _round_robin_merge(per_program, int(max_per_slice), set())


def load_sqlite_slice(
    milo_dir: Path,
    program: str,
    *,
    max_per_slice: int = 400,
    max_tokens: int = 4000,
    max_blocks_filter: int = 128,
    seed: int = 42,
) -> List[Dict[str, Any]]:
    fp = milo_dir / f"{program}.jsonl"
    if not fp.is_file():
        return []
    recs, _stats = _load_and_sample_program(
        fp,
        max_n=int(max_per_slice),
        max_tokens=max_tokens,
        max_blocks_filter=max_blocks_filter,
        seed=seed,
    )
    return _dedup_records(recs, limit=int(max_per_slice))


def load_ood_domains_slice(
    jsonl_path: Path,
    domains: Sequence[str],
    *,
    max_per_slice: int = 400,
    max_tokens: int = 4000,
    max_blocks_filter: int = 128,
    seed: int = 42,
) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    """Reservoir-sample non-Milo CLIF records from held-out domains."""
    domain_set = set(domains) | {"filetests"}
    rng = random.Random(int(seed) * 7919 + 29)
    seen: set = set()
    reservoir: List[Dict[str, Any]] = []
    eligible = 0
    domain_counts: Dict[str, int] = {}
    if not jsonl_path.is_file():
        return [], domain_counts
    with jsonl_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            ir = rec.get("clif_ir")
            if not ir:
                continue
            source_domain = str(rec.get("source_domain", "") or "")
            if source_domain not in domain_set:
                continue
            ir_s = str(ir).strip("\n")
            h = str(rec.get("clif_hash") or sha256_clif_hash(ir_s))
            if h in seen:
                continue
            seen.add(h)
            if len(ir_s.split()) > max_tokens:
                continue
            if _raw_block_count(ir_s) > max_blocks_filter:
                continue
            rec = dict(rec)
            rec["clif_hash"] = h
            rec.setdefault(
                "program",
                f"general/{source_domain or 'unknown'}",
            )
            eligible += 1
            if len(reservoir) < max_per_slice:
                reservoir.append(rec)
                domain_counts[source_domain] = domain_counts.get(source_domain, 0) + 1
            else:
                j = rng.randint(0, eligible - 1)
                if j < max_per_slice:
                    old_domain = str(reservoir[j].get("source_domain", "") or "")
                    domain_counts[old_domain] = max(
                        0, domain_counts.get(old_domain, 0) - 1
                    )
                    reservoir[j] = rec
                    domain_counts[source_domain] = (
                        domain_counts.get(source_domain, 0) + 1
                    )
    return reservoir, domain_counts


def _resolve_eval_ckpts(spec: str) -> List[Tuple[str, Path]]:
    out: List[Tuple[str, Path]] = []
    for part in str(spec).split(","):
        part = part.strip()
        if not part:
            continue
        if "=" in part:
            name, path_str = part.split("=", 1)
            name = name.strip()
            path_str = path_str.strip()
        else:
            path_str = part
            name = Path(part).stem
        out.append((name, _resolve_repo_file(path_str)))
    if not out:
        raise ValueError("--ckpts must specify at least one name=path checkpoint")
    return out


def _metric_summary(metrics: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "code_pair_pct": float(metrics.get("code_bytes_pairwise_acc_pct", 0.0)),
        "br_pair_pct": float(metrics.get("num_branches_pairwise_acc_pct", 0.0)),
        "hi_auroc": float(metrics.get("benefit_high_impact_auroc", 0.5)),
        "hi_acc_pct": float(metrics.get("benefit_high_impact_acc_pct", 0.0)),
        "idm_exact_pct": float(metrics.get("idm_exact_match_acc_pct", 0.0)),
        "idm_bit_pct": 100.0 * float(metrics.get("idm_bit_accuracy", 0.0)),
        "eff_rank": float(metrics.get("effective_rank", 0.0)),
        "dead_dims": float(metrics.get("dead_dims_frac", 1.0)),
    }


def format_markdown_table(rows: Sequence[Dict[str, Any]]) -> str:
    header = (
        "| model | params | slice | n | code_pair% | br_pair% | hi_auroc | "
        "hi_acc% | idm_exact% | idm_bit% | eff_rank | dead_dims |"
    )
    sep = "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
    lines = [header, sep]
    for r in rows:
        lines.append(
            f"| {r['model']} | {r['params']:,} | {r['slice']} | {r['n']} | "
            f"{r['code_pair_pct']:.1f} | {r['br_pair_pct']:.1f} | "
            f"{r['hi_auroc']:.3f} | {r['hi_acc_pct']:.1f} | "
            f"{r['idm_exact_pct']:.1f} | {r['idm_bit_pct']:.1f} | "
            f"{r['eff_rank']:.1f} | {r['dead_dims']:.4f} |"
        )
    return "\n".join(lines)


def _parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Multi-scale strict-OOD evaluation for v5.6 scaled models"
    )
    parser.add_argument("--ckpts", type=str, required=True)
    parser.add_argument(
        "--diverse-jsonl", type=str, default=DEFAULT_DIVERSE_JSONL
    )
    parser.add_argument("--milo-dir", type=str, default=DEFAULT_MILO_DATA_DIR)
    parser.add_argument(
        "--holdout-milo", type=str, default=DEFAULT_HOLDOUT_MILO
    )
    parser.add_argument(
        "--holdout-domains", type=str, default=DEFAULT_HOLDOUT_DOMAINS
    )
    parser.add_argument(
        "--sqlite-program", type=str, default=DEFAULT_SQLITE_PROGRAM
    )
    parser.add_argument("--max-per-slice", type=int, default=400)
    parser.add_argument("--max-tokens", type=int, default=4000)
    parser.add_argument("--max-blocks-filter", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-json", type=str, default=DEFAULT_OUT_JSON)
    parser.add_argument("--quiet", action="store_true")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _parse_args(argv)
    t0 = time.perf_counter()
    verbose = not args.quiet
    max_per_slice = int(args.max_per_slice)
    holdout_milo = _parse_csv_list(args.holdout_milo)
    holdout_domains = _parse_csv_list(args.holdout_domains)
    ckpt_specs = _resolve_eval_ckpts(args.ckpts)
    milo_dir = _resolve_milo_data_dir(args.milo_dir)

    # Resolve diverse corpus with graceful fallback to the pilot corpus.
    diverse_path = Path(args.diverse_jsonl)
    if not diverse_path.is_absolute() and not diverse_path.exists():
        try:
            diverse_path = _resolve_repo_file(diverse_path)
        except FileNotFoundError:
            pass
    diverse_used = str(diverse_path)
    diverse_fallback = False
    if not diverse_path.is_file():
        fallback_path = _resolve_repo_file(FALLBACK_DIVERSE_JSONL)
        diverse_path = fallback_path
        diverse_used = str(fallback_path)
        diverse_fallback = True

    if verbose:
        print(
            f"[eval-scaling] milo_dir={milo_dir} diverse={diverse_used}"
            f"{' (fallback)' if diverse_fallback else ''} max_per_slice={max_per_slice}",
            flush=True,
        )

    slice_records: Dict[str, List[Dict[str, Any]]] = {}
    slice_meta: Dict[str, Dict[str, Any]] = {}

    # 1. Held-out Milo whole programs (LOPO).
    recs_milo = load_heldout_milo_slice(
        milo_dir,
        holdout_milo,
        max_per_slice=max_per_slice,
        max_tokens=args.max_tokens,
        max_blocks_filter=args.max_blocks_filter,
        seed=args.seed,
    )
    slice_records["heldout_milo"] = recs_milo
    slice_meta["heldout_milo"] = {
        "programs": holdout_milo,
        "n_records": len(recs_milo),
        "rec_hash_sample": [r["clif_hash"] for r in recs_milo[:8]],
    }

    # 2. Held-out sqlite_main sample.
    recs_sqlite = load_sqlite_slice(
        milo_dir,
        args.sqlite_program,
        max_per_slice=max_per_slice,
        max_tokens=args.max_tokens,
        max_blocks_filter=args.max_blocks_filter,
        seed=args.seed,
    )
    slice_records["heldout_sqlite"] = recs_sqlite
    slice_meta["heldout_sqlite"] = {
        "programs": [args.sqlite_program],
        "n_records": len(recs_sqlite),
        "rec_hash_sample": [r["clif_hash"] for r in recs_sqlite[:8]],
    }

    # 3. Held-out OOD non-Milo arbitrary CLIF domains.
    recs_ood, ood_domain_counts = load_ood_domains_slice(
        diverse_path,
        holdout_domains,
        max_per_slice=max_per_slice,
        max_tokens=args.max_tokens,
        max_blocks_filter=args.max_blocks_filter,
        seed=args.seed,
    )
    slice_records["ood_domains"] = recs_ood
    slice_meta["ood_domains"] = {
        "domains": sorted(set(holdout_domains) | {"filetests"}),
        "domain_counts": ood_domain_counts,
        "n_records": len(recs_ood),
        "rec_hash_sample": [r["clif_hash"] for r in recs_ood[:8]],
    }

    device = _resolve_device(
        None if str(args.device).lower() == "auto" else args.device
    )
    tokenizer = ClifTokenizerV2()
    flat_tokenizer = ClifTokenizer(max_len=100000, vocab_size=256)

    # Build examples per (slice, max_block_tokens) once and reuse across ckpts.
    example_cache: Dict[Tuple[str, int], List[Dict[str, Any]]] = {}

    def _get_examples(slice_name: str, max_block_tokens: int) -> List[Dict[str, Any]]:
        key = (slice_name, int(max_block_tokens))
        if key not in example_cache:
            t_b = time.perf_counter()
            ex = build_v55_examples(
                slice_records[slice_name],
                tokenizer,
                flat_tokenizer,
                use_rewrites=True,
                use_rust_rewrites=True,
                max_block_tokens=int(max_block_tokens),
            )
            example_cache[key] = ex
            if verbose:
                n_changed = sum(1 for e in ex if e.get("changed"))
                print(
                    f"[eval-scaling] built {slice_name} examples="
                    f"{len(ex)} (changed={n_changed}) in "
                    f"{time.perf_counter()-t_b:.2f}s",
                    flush=True,
                )
        return example_cache[key]

    results: Dict[str, Dict[str, Any]] = {}
    table_rows: List[Dict[str, Any]] = []

    for model_name, ckpt_path in ckpt_specs:
        t_m = time.perf_counter()
        model, _tok, ckpt = load_clif_g_jepa_checkpoint(
            ckpt_path, device=device
        )
        n_params = int(sum(p.numel() for p in model.parameters()))
        model_results: Dict[str, Any] = {}
        for slice_name in ("heldout_milo", "heldout_sqlite", "ood_domains"):
            examples = _get_examples(slice_name, int(model.cfg.max_block_tokens))
            if not examples:
                metrics: Dict[str, Any] = {}
                summ = {
                    "code_pair_pct": 0.0,
                    "br_pair_pct": 0.0,
                    "hi_auroc": 0.5,
                    "hi_acc_pct": 0.0,
                    "idm_exact_pct": 0.0,
                    "idm_bit_pct": 0.0,
                    "eff_rank": 0.0,
                    "dead_dims": 1.0,
                }
            else:
                metrics = evaluate_clif_g_jepa(
                    model,
                    examples,
                    device=device,
                    batch_size=max(1, min(int(args.batch_size), len(examples))),
                )
                summ = _metric_summary(metrics)
            n_eval = len(examples)
            model_results[slice_name] = {
                "n": n_eval,
                **summ,
                "full_metrics": metrics,
            }
            table_rows.append(
                {
                    "model": model_name,
                    "params": n_params,
                    "slice": slice_name,
                    "n": n_eval,
                    **summ,
                }
            )
        results[model_name] = {
            "path": str(ckpt_path),
            "params": n_params,
            "cfg": model.cfg.to_dict(),
            "metadata": ckpt.get("metadata", {}),
            "slices": model_results,
        }
        if verbose:
            print(
                f"[eval-scaling] evaluated {model_name} (params={n_params:,}) "
                f"in {time.perf_counter()-t_m:.2f}s",
                flush=True,
            )
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    table_md = format_markdown_table(table_rows)
    print(table_md, flush=True)

    report: Dict[str, Any] = {
        "harness": "eval_scaling_v56",
        "config": {
            "ckpts": [
                {"name": n, "path": str(p)} for n, p in ckpt_specs
            ],
            "milo_dir": str(milo_dir),
            "diverse_jsonl_requested": str(args.diverse_jsonl),
            "diverse_jsonl_used": diverse_used,
            "diverse_jsonl_fallback": bool(diverse_fallback),
            "holdout_milo": holdout_milo,
            "holdout_domains": holdout_domains,
            "sqlite_program": args.sqlite_program,
            "max_per_slice": max_per_slice,
            "max_tokens": int(args.max_tokens),
            "max_blocks_filter": int(args.max_blocks_filter),
            "device": str(device),
            "seed": int(args.seed),
        },
        "slices": slice_meta,
        "results": results,
        "table_markdown": table_md,
        "elapsed_s": round(time.perf_counter() - t0, 3),
    }
    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    if verbose:
        print(
            f"[eval-scaling] wrote {out_path} in {report['elapsed_s']:.2f}s",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
