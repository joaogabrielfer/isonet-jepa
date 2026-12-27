"""Export 100% Z3 `--trap-overflow` verified, strictly scalar, Cranelift-faster
`isonet-jepa` Full Beast rewrites into Milo's exact `found_v4.jsonl.gz` schema.

Sources merged & deduplicated:
  1. `runs/milo_clif_phase1_ab.json`       (Phase 1 SFT + Hybrid)
  2. `runs/milo_clif_creative_rest_ab.json` (Experiment C: 35%-genius ReST-EM)
  3. `runs/milo_clif_dpo_aliens_ab.json`    (Experiment A4: Verified DPO + 1,000 Aliens)
  4. `runs/milo_clif_full_beast_ab.json`    (Experiment A5+A6: Trace Seeds + QD Stepping-Stones)
  5. `data/grpo_clif_wins.jsonl` & `data/grpo_clif_wins_kl.jsonl` (Self-play Cranelift wins)

Every single exported rewrite is:
  - Strictly scalar (filters out Vec2/SIMD tokens `{5, 35..43}`) for Milo's native backend.
  - Re-verified end-to-end by Rust `verifier` with 64-bit Z3 `QF_UFBV` `--trap-overflow`
    (respecting exact `proven_ranges`) and real Cranelift 0.139 `clif_cost_key` improvement.
"""

from __future__ import annotations

import argparse
import gzip
import json
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from model.superopt import clif_cost_key
from model.verifier_client import VerifierClient
from model.vocab import ID_T_VEC2, _SIMD_TOKEN_IDS

_SCALAR_DISALLOWED = frozenset(_SIMD_TOKEN_IDS) | {ID_T_VEC2}


def tokens_use_simd(tokens: Sequence[int]) -> bool:
    return any(int(t) in _SCALAR_DISALLOWED for t in tokens)


def milo_region_name(entry: dict) -> str:
    f = entry["milo_fn"]
    return json.dumps(
        [[p["ty"] for p in f["params"]], f["body"], entry.get("proven_ranges")],
        sort_keys=True,
    )


def normalize_bounds(raw_bounds) -> Optional[List[Optional[Tuple[int, int]]]]:
    if not raw_bounds or not isinstance(raw_bounds, list):
        return None
    out: List[Optional[Tuple[int, int]]] = []
    any_bound = False
    for b in raw_bounds:
        if isinstance(b, (list, tuple)) and len(b) == 2 and b[0] is not None and b[1] is not None:
            out.append((int(b[0]), int(b[1])))
            any_bound = True
        else:
            out.append(None)
    return out if any_bound else None


def main() -> None:
    parser = argparse.ArgumentParser(description="Export verified scalar Full Beast wins for Milo hardware timing")
    parser.add_argument("--programs-json", type=str, default="data/milo_programs_v4.json")
    parser.add_argument("--out", type=str, default="runs/found_v4_beast.jsonl.gz")
    parser.add_argument("--limit", type=int, default=150)
    parser.add_argument("--ab-files", type=str, nargs="*", default=None)
    parser.add_argument("--include-selfplay", action="store_true", default=True)
    parser.add_argument("--no-selfplay", dest="include_selfplay", action="store_false")
    args = parser.parse_args()

    raw = json.loads(Path(args.programs_json).read_text())

    # Index by core_tokens for self-play JSONL lookups (may map to multiple entries with different ranges)
    by_core_tokens: Dict[Tuple[int, ...], List[dict]] = defaultdict(list)
    for e in raw:
        ct = e.get("core_tokens")
        if ct and e.get("milo_fn"):
            by_core_tokens[tuple(int(t) for t in ct)].append(e)

    # Exact top-150 hot region ordering matching bench_clif_real.py & eval_grpo_ablation.py
    hot_regions = [r for r in raw if r.get("core_tokens") and r.get("type_tokens") and int(r.get("runs", 0)) > 0]
    hot_regions.sort(key=lambda r: (-int(r.get("runs", 0)), len(r["core_tokens"])))
    hot_regions = hot_regions[: args.limit]

    # Collect candidate (entry, cand_tokens, source_label)
    candidates_by_name: Dict[str, dict] = {}

    def register_cand(entry: dict, cand_tokens: Sequence[int], source: str) -> None:
        toks = [int(t) for t in cand_tokens]
        orig = [int(t) for t in entry["core_tokens"]]
        if not toks or toks == orig or tokens_use_simd(toks):
            return
        name = milo_region_name(entry)
        slot = candidates_by_name.get(name)
        if slot is None:
            slot = {
                "entry": entry,
                "name": name,
                "cands": {},  # tuple(toks) -> set of sources
            }
            candidates_by_name[name] = slot
        slot["cands"].setdefault(tuple(toks), set()).add(source)

    with VerifierClient() as verifier:
        # Map the exact 144 valid hot regions in order (same skip rule as bench_clif_real.py)
        valid_hot: List[dict] = []
        for r in hot_regions:
            orig = [int(t) for t in r["core_tokens"]]
            info = verifier.cost(orig, probes=16, trap_overflow=True)
            if info.get("clif"):
                valid_hot.append(r)

        if args.ab_files:
            ab_files = [(p, Path(p).stem) for p in args.ab_files]
        else:
            ab_files = [
                ("runs/milo_clif_phase1_ab.json", "phase1"),
                ("runs/milo_clif_creative_rest_ab.json", "creative_rest"),
                ("runs/milo_clif_dpo_aliens_ab.json", "dpo_aliens"),
                ("runs/milo_clif_full_beast_ab.json", "full_beast_trace_qd"),
            ]
        for path_str, label in ab_files:
            p = Path(path_str)
            if not p.exists():
                continue
            data = json.loads(p.read_text())
            rows = data.get("rows", [])
            assert len(rows) == len(valid_hot), f"Row count mismatch in {path_str}: {len(rows)} vs {len(valid_hot)}"
            for entry, row in zip(valid_hot, rows):
                bt = row.get("best_tokens")
                if bt:
                    register_cand(entry, bt, label)
                # Also inspect any proven_cands list if present
                pcs = row.get("proven_cands")
                if isinstance(pcs, list):
                    for pc in pcs:
                        if isinstance(pc, dict) and pc.get("tokens"):
                            register_cand(entry, pc["tokens"], f"{label}_cand")

        # Also harvest self-play wins across the broader 1,200 leak-free Milo regions
        sp_sources = [
            ("data/grpo_clif_wins.jsonl", "selfplay_grpo"),
            ("data/grpo_clif_wins_kl.jsonl", "selfplay_grpo_kl"),
        ] if args.include_selfplay else []
        for sp_path, label in sp_sources:
            p = Path(sp_path)
            if not p.exists():
                continue
            for line in p.read_text().splitlines():
                if not line.strip():
                    continue
                rec = json.loads(line)
                orig_t = tuple(int(t) for t in rec.get("orig_tokens", []))
                opt_t = rec.get("opt_tokens")
                if not orig_t or not opt_t:
                    continue
                for entry in by_core_tokens.get(orig_t, []):
                    register_cand(entry, opt_t, label)

        # Re-verify every single candidate via Rust verifier (64-bit Z3 --trap-overflow + Cranelift 0.139)
        exported_lines: List[dict] = []
        total_verified_cands = 0
        total_rejected_simd = 0
        total_rejected_z3 = 0
        total_rejected_cost = 0
        highlights: List[Tuple[int, str, dict, dict, List[int], List[str]]] = []

        for name, slot in candidates_by_name.items():
            entry = slot["entry"]
            orig = [int(t) for t in entry["core_tokens"]]
            bounds = normalize_bounds(entry.get("proven_ranges"))
            orig_info = verifier.cost(orig, probes=16, trap_overflow=True)
            orig_clif = orig_info.get("clif")
            if not orig_clif:
                continue
            orig_key = clif_cost_key(orig_clif)

            verified_for_region: List[Tuple[tuple, List[int], dict, List[str]]] = []
            for cand_tuple, sources in slot["cands"].items():
                cand = list(cand_tuple)
                if tokens_use_simd(cand):
                    total_rejected_simd += 1
                    continue
                cand_info = verifier.cost(cand, probes=16, trap_overflow=True)
                cand_clif = cand_info.get("clif")
                if not cand_clif:
                    total_rejected_cost += 1
                    continue
                cand_key = clif_cost_key(cand_clif)
                if cand_key >= orig_key:
                    total_rejected_cost += 1
                    continue
                vres = verifier.verify(
                    orig,
                    cand,
                    probes=24,
                    smt_prove=True,
                    trap_overflow=True,
                    param_bounds=bounds,
                )
                if not (vres.get("ok") and vres.get("smt_proven")) or vres.get("cand_uses_simd"):
                    total_rejected_z3 += 1
                    continue
                verified_for_region.append((cand_key, cand, cand_clif, sorted(sources)))

            if not verified_for_region:
                continue

            # Sort best Cranelift key first
            verified_for_region.sort(key=lambda x: x[0])
            found_list = [{"by": "model", "tokens": c} for _, c, _, _ in verified_for_region]
            exported_lines.append({"name": name, "found": found_list})
            total_verified_cands += len(found_list)

            best_key, best_cand, best_clif, best_sources = verified_for_region[0]
            runs = int(entry.get("runs", 0))
            show = entry.get("milo_fn", {}).get("name", "?")
            highlights.append((runs, show, orig_clif, best_clif, best_cand, best_sources))

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(out_path, "wt", encoding="utf-8") as gz:
        for obj in exported_lines:
            gz.write(json.dumps(obj) + "\n")

    print(f"Exported {len(exported_lines)} regions ({total_verified_cands} strictly-scalar Z3-proven Cranelift wins) -> {out_path}")
    print(f"Filtered: simd={total_rejected_simd}, non_improving={total_rejected_cost}, z3_rejected={total_rejected_z3}")
    highlights.sort(key=lambda x: -x[0])
    print("\nTop 15 hottest verified scalar wins:")
    for runs, show, oc, bc, _, srcs in highlights[:15]:
        print(
            f"  {show:28s} runs={runs:10,d} | "
            f"cyc {oc['clif_cycles']:2d}->{bc['clif_cycles']:2d} | "
            f"bytes {oc['native_bytes']:3d}->{bc['native_bytes']:3d} | "
            f"br {oc['clif_branches']}->{bc['clif_branches']} | src={','.join(srcs)}"
        )


if __name__ == "__main__":
    main()
