"""End-to-end tests for Level-3 Phase C Verified Array (QF_ABV) & Loop Bisimulation Miner.

Verifies:
  1. All 5 Phase C families end-to-end against `target/release/verifier` (`trap_overflow=True`):
     - 100% positive pairs return `smt_proven == True` (`unsat`).
     - 100% hard-negative pairs return `smt_proven == False` (`sat`).
  2. Exact leak-free `orig_hash` split grouping (zero overlap between train/val/test,
     and matched positive/hard-negative pairs sharing an `orig_hash` stay in the same split).
  3. Deterministic JSONL output with complete Z3 proof metadata (`smt_proven`, `status`,
     `base_ok`, `step_ok`, `exit_ok`, `trap_overflow: True`).
  4. Milo `644d2b7` `pure_costs.jsonl` loop/array motif scanner sanity check.
"""

from __future__ import annotations

import json
import random
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import Dict, Set

from model.v5_phase_c_mine import (
    ALL_FAMILIES,
    DEFAULT_MILO_IR_PATH,
    canonical_orig_hash,
    gen_bounds_check_elimination,
    gen_dead_store_elimination,
    gen_loop_bisimulation,
    gen_non_aliasing_hoist_commute,
    gen_store_to_load_forwarding,
    mine_phase_c_dataset,
    resolve_verifier_bin,
    resolve_z3_bin,
    scan_milo_ir,
    split_for_orig_hash,
    verify_candidate,
)
from model.verifier_client import VerifierClient


def test_all_five_families_positive_and_hard_negative() -> None:
    """Exhaustively test all 5 Phase C families for 100% Z3 unsat/sat separation."""
    rng = random.Random(12345)
    bin_path = resolve_verifier_bin()
    z3_bin = resolve_z3_bin()

    generators = [
        ("store_to_load_forwarding", gen_store_to_load_forwarding, 12),
        ("non_aliasing_hoist_commute", gen_non_aliasing_hoist_commute, 12),
        ("dead_store_elimination", gen_dead_store_elimination, 12),
        ("bounds_check_elimination", gen_bounds_check_elimination, 12),
        ("loop_bisimulation", gen_loop_bisimulation, 12),
    ]

    seen_subfamilies: Dict[str, Set[str]] = defaultdict(set)
    with VerifierClient(bin_path) as client:
        for expected_family, gen, n_samples in generators:
            for _ in range(n_samples):
                pos, neg = gen(rng)
                assert pos.family == expected_family
                assert neg.family == expected_family
                assert pos.label == "positive" and pos.mutation is None
                assert neg.label == "hard_negative" and neg.mutation is not None
                # Positive and hard-negative MUST share identical canonical orig_hash!
                assert canonical_orig_hash(pos.orig_canonical) == canonical_orig_hash(
                    neg.orig_canonical
                )

                pos_proof = verify_candidate(client, pos, timeout_ms=3000, z3_bin=z3_bin)
                assert pos_proof["ok"] is True, f"RPC failed on {pos}: {pos_proof}"
                assert pos_proof["smt_proven"] is True, (
                    f"Positive {pos.family}/{pos.subfamily} was NOT proven: {pos_proof}"
                )
                assert pos_proof["status"] == "unsat"
                assert pos_proof["trap_overflow"] is True
                if pos.kind == "loop_bisim":
                    assert (
                        pos_proof["base_ok"] is True
                        and pos_proof["step_ok"] is True
                        and pos_proof["exit_ok"] is True
                    ), f"Loop proof obligations incomplete: {pos_proof}"

                neg_proof = verify_candidate(client, neg, timeout_ms=3000, z3_bin=z3_bin)
                assert neg_proof["ok"] is True, f"RPC failed on {neg}: {neg_proof}"
                assert neg_proof["smt_proven"] is False, (
                    f"Hard negative {neg.family}/{neg.subfamily} ({neg.mutation}) "
                    f"was falsely proven: {neg_proof}"
                )
                assert neg_proof["status"] == "sat"
                assert neg_proof["trap_overflow"] is True
                if neg.kind == "loop_bisim":
                    assert not (
                        neg_proof["base_ok"] and neg_proof["step_ok"] and neg_proof["exit_ok"]
                    ), f"Buggy loop passed all 3 obligations: {neg_proof}"

                seen_subfamilies[expected_family].add(pos.subfamily)

    for fam in ALL_FAMILIES:
        assert len(seen_subfamilies[fam]) >= 3, (
            f"Expected >=3 distinct subfamilies for {fam}, got {seen_subfamilies[fam]}"
        )
    print(
        "[OK] All 5 Phase C families verified (100% positive unsat, 100% hard-negative sat): "
        + ", ".join(f"{k}={len(v)} subfamilies" for k, v in seen_subfamilies.items())
    )


def test_leak_free_orig_hash_splits_and_jsonl_roundtrip() -> None:
    """Mine a small dataset to a temp JSONL and assert zero split leakage + schema integrity."""
    with tempfile.TemporaryDirectory() as tmpdir:
        out_path = Path(tmpdir) / "phase_c_test.jsonl"
        records, summary = mine_phase_c_dataset(
            num_array=40,
            num_loop=20,
            seed=7,
            timeout_ms=3000,
            out_path=out_path,
        )

        assert summary["total_records"] == 120
        assert summary["positive_verified"] == 60
        assert summary["hard_negative_verified"] == 60
        assert summary["unverified_or_rejected"] == 0
        assert out_path.exists()

        # Reload JSONL and verify schema + zero split leakage
        reloaded = [json.loads(line) for line in out_path.read_text(encoding="utf-8").splitlines()]
        assert len(reloaded) == len(records) == 120

        hashes_by_split: Dict[str, Set[str]] = defaultdict(set)
        splits_by_hash: Dict[str, Set[str]] = defaultdict(set)
        for rec in reloaded:
            for key in (
                "id",
                "kind",
                "family",
                "subfamily",
                "label",
                "orig_hash",
                "split",
                "smt_proven",
                "status",
                "base_ok",
                "step_ok",
                "exit_ok",
                "trap_overflow",
                "payload",
            ):
                assert key in rec, f"Missing required key {key} in record"
            assert rec["trap_overflow"] is True
            assert rec["split"] == split_for_orig_hash(rec["orig_hash"])
            if rec["label"] == "positive":
                assert rec["smt_proven"] is True and rec["status"] == "unsat"
            else:
                assert rec["smt_proven"] is False and rec["status"] == "sat"

            hashes_by_split[rec["split"]].add(rec["orig_hash"])
            splits_by_hash[rec["orig_hash"]].add(rec["split"])

        # Zero overlap across train/val/test
        assert hashes_by_split["train"].isdisjoint(hashes_by_split["val"])
        assert hashes_by_split["train"].isdisjoint(hashes_by_split["test"])
        assert hashes_by_split["val"].isdisjoint(hashes_by_split["test"])
        assert all(len(s) == 1 for s in splits_by_hash.values())

        # Determinism check: re-running with same seed produces identical JSONL
        out_path2 = Path(tmpdir) / "phase_c_test_2.jsonl"
        mine_phase_c_dataset(
            num_array=40,
            num_loop=20,
            seed=7,
            timeout_ms=3000,
            out_path=out_path2,
        )
        assert out_path.read_text(encoding="utf-8") == out_path2.read_text(encoding="utf-8")

    print(
        f"[OK] Leak-free orig_hash split grouping & deterministic JSONL verified "
        f"(splits={summary['by_split']}, z3_proofs/s={summary['z3_proofs_per_sec']})"
    )


def test_milo_ir_scan_if_present() -> None:
    """Verify `--scan-milo` scanner against real Milo 644d2b7 pure_costs.jsonl if available."""
    if not DEFAULT_MILO_IR_PATH.exists():
        print(f"[SKIP] Milo IR file not present at {DEFAULT_MILO_IR_PATH}")
        return
    report = scan_milo_ir(DEFAULT_MILO_IR_PATH)
    assert report["unique_functions"] > 0
    assert report["motifs"]["loop_bisimulation"]["count"] > 0
    assert report["motifs"]["store_to_load_forwarding"]["count"] > 0
    print(
        f"[OK] Milo 644d2b7 motif scan: {report['unique_functions']} unique fns, "
        f"loops={report['motifs']['loop_bisimulation']['count']}, "
        f"strength_red={report['motifs']['loop_strength_reduction']['count']}, "
        f"bce={report['motifs']['bounds_check_elimination']['count']}"
    )


def main() -> None:
    test_all_five_families_positive_and_hard_negative()
    test_leak_free_orig_hash_splits_and_jsonl_roundtrip()
    test_milo_ir_scan_if_present()
    print("[OK] All Phase C tests passed!")


if __name__ == "__main__":
    main()
