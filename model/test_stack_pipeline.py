"""End-to-end tests for the true 2-stage stacked optimizer (`model/stack_pipeline.py`).

Verifies on real Milo `chess_fast` + `json_fast`:
  1. Stage 1 emits a fresh size-safe m5_advisor `--pass-plan` JSON.
  2. Stage 2 dumps CLIF *after* `--pass-plan`, rewrites it with BALANCED_V5 CLIF v5,
     and achieves a 100% post-plan `clif_hash` hit rate (no stale-hash miss).
  3. Stage 3 builds the stacked binary with 0 warnings and 100% identical stdout.
"""

from __future__ import annotations

import json
import shutil
import tempfile
from pathlib import Path
from typing import Dict

from model.stack_pipeline import (
    BALANCED_V5,
    DEFAULT_TMP_ROOT,
    run_stacked_optimize,
)

MILO_BIN_DEFAULT = Path("/home/joaogabriel/.t3/worktrees/milo/superopt/target/release/milo")
MAIN_REPO = Path("/home/joaogabriel/personal/programming/projects/ast-jepa")


def _milo_bin() -> Path:
    if MILO_BIN_DEFAULT.exists():
        return MILO_BIN_DEFAULT
    raise AssertionError(f"Missing Milo binary: {MILO_BIN_DEFAULT}")


def test_balanced_v5_profile_shape() -> None:
    # Must be the zero-regression balanced profile (no LICM / xblock CSE).
    assert BALANCED_V5.get("licm") is False
    assert BALANCED_V5.get("xblock_load_cse") is False
    assert BALANCED_V5.get("select") is True
    assert BALANCED_V5.get("pow2") is True
    assert BALANCED_V5.get("scheduled_pow2") is None  # no accidental unknown key
    assert BALANCED_V5.get("signed_pow2") is True
    assert BALANCED_V5.get("superblock") is True
    assert BALANCED_V5.get("peephole") is True
    print("[OK] BALANCED_V5 zero-regression CLIF pass profile")


def test_true_stacked_pipeline_end_to_end() -> None:
    milo_bin = _milo_bin()
    tmp_root = DEFAULT_TMP_ROOT
    tmp_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix="test_stack_pipeline_", dir=str(tmp_root), ignore_cleanup_errors=True
    ) as tmp_s:
        tmp = Path(tmp_s)
        for prog_label in ("chess_fast", "json_fast"):
            out_dir = tmp / prog_label
            res = run_stacked_optimize(
                prog_label,
                out_dir=out_dir,
                milo_bin=milo_bin,
                cpu="native",
                include_clif_v5_only=True,
                bench=False,
                timeout=180.0,
                tmp_root=tmp_root,
            )
            assert res.get("ok"), f"pipeline failed for {prog_label}: {res.get('error')}"
            assert res["program"] == prog_label

            # Stage 1 artifacts
            plan_path = Path(res["plan_json"])
            assert plan_path.exists() and plan_path.name == f"{prog_label}_plan.json"
            plan = json.loads(plan_path.read_text())
            assert plan["summary"]["num_functions"] > 0
            assert plan["defaults"]["allow_fuse"] is True
            assert plan["defaults"]["allow_unbox"] is True
            assert plan["defaults"]["inline_small_limit"] <= 12
            assert all(int(e["inline_limit"]) <= 28 for e in plan["by_hash"].values())
            assert "inline_growth_budget_exprs" in plan["summary"]
            assert plan["summary"]["loop_hot_forced"] == 0

            # Stage 2: exact post-plan clif_hash match (100%, no stale hashes)
            assert float(res["clif_hash_hit_rate"]) == 100.0, res["clif_hash"]
            ch = res["clif_hash"]
            assert ch["counts_match"] is True
            assert ch["clif_hash_matched"] == ch["clif_hash_total"]
            assert ch["post_plan_functions"] > 0
            clif_jsonl = Path(res["post_plan_clif_jsonl"])
            assert clif_jsonl.exists()
            assert clif_jsonl.name == f"{prog_label}_post_plan_clif_v5.jsonl"
            recs = [
                json.loads(line)
                for line in clif_jsonl.read_text().splitlines()
                if line.strip()
            ]
            assert len(recs) == ch["post_plan_functions"]
            assert all("rewrites_applied" in r and "clif_hash" in r for r in recs)

            # Stage 3: zero warnings + 100% identical stdout + exact size report
            assert res["warnings_clean"] is True
            assert all(int(v) == 0 for v in res["warnings"].values())
            assert res["stdout_identical"] is True
            assert all(bool(v) for v in res["stdout_match"].values())
            sizes: Dict[str, int] = res["sizes"]
            assert sizes["baseline"] > 0 and sizes["plan_only"] > 0
            assert sizes["clif_v5_only"] is not None and sizes["clif_v5_only"] > 0
            assert sizes["true_stacked"] > 0
            assert res["delta_kib"]["true_stacked"] is not None
            # The stacked build should be no larger than baseline on these programs.
            assert sizes["true_stacked"] <= sizes["baseline"], (
                f"{prog_label} stacked binary grew: {sizes}"
            )
            print(
                f"[OK] true-stacked {prog_label}: clif_hash=100%, warn0, stdout_eq, "
                f"sizes {sizes['baseline']} -> {sizes['true_stacked']} bytes "
                f"({res['delta_kib']['true_stacked']:+.2f} KiB)"
            )

    # Clean up the shared temp root if empty (leave it for sibling tools otherwise).
    try:
        tmp_root.rmdir()
    except OSError:
        pass
    print("[OK] true 2-stage stacked pipeline verified on chess_fast + json_fast")


if __name__ == "__main__":
    test_balanced_v5_profile_shape()
    test_true_stacked_pipeline_end_to_end()
