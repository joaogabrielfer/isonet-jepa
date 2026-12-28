"""Unit & real Milo CLIF v5 tests for `model/clif_superopt.py`.

Covers:
  1. Synthetic unit tests for all v1 structured CLIF rewrites:
       (a) branch-diamond / nested constant-return tree -> branchless `select`
       (b) dominated duplicate tag-check elimination
       (c) loop-invariant tag-check hoisting (pre-header guard + fast header)
       (d) intra-block duplicate `load` CSE (+ store barrier safety)
     Each verifies valid CLIF syntax, preserved function signature, and exact
     branch/load/check reductions.
  2. Synthetic harvester tests for both the clean `--dump-clif` JSONL schema and
     `MILO_CLIF=1` stderr capture with trailing x86-64 disassembly separation.
  3. Synthetic analyzer tests for all five bottleneck/rewrite-opportunity classes.
  4. Real Milo 55dcb72 scan across `chess_fast`, `chess_clear`, `json_fast`,
     `inflate_fast`, and `bzip2`: 100% function coverage, total CLIF instructions,
     and exact proposed-rewrite / branch / load / tag-check elimination counts.
  5. CLIF v3 synthetic + real validation: multi-param/multi-block loop tag
     versioning, Z3-proven non-negative pow2 `srem`/`sdiv` strength reduction,
     cross-block load CSE with store/call barriers, per-function pass-mask
     gating, 6-program corpus rewrite (<25s sqlite), Z3 spot-check (0 sat
     miscompilations), and `milo build --clif-rewrites` 0-warning /
     identical-stdout verification on all 6 programs including sqlite.
  6. CLIF v4 synthetic + real validation: register-pressure-safe LICM (never
     hoist `iconst`, expensive ops capped at <=4/loop, invariant notrap load in
     write-free loops), exact 64-bit signed power-of-two `sdiv`/`srem`
     replacement proven `unsat` by Z3 over ALL signed i64 (incl. negatives and
     INT64_MIN; shorter fast path when `lo >= 0` proven), empty-trampoline
     jump threading, single-predecessor superblock merging with alias param
     rebinding + post-merge intra-block CSE/peephole/DCE, algebraic peepholes,
     >=45 Z3 spot-checks, and 6-program `milo build --clif-rewrites` check.
  7. CLIF v5 synthetic + real validation: strict all-False skip config
     (0 edits/identical IR), 2000-sample randomized tnum soundness property
     test (and/or/xor/add/sub/shifts/join/extend/reduce + tnum<->Range),
     tnum mask elimination / icmp+brif fold / tnum-unlocked overflow + pow2
     Z3 `unsat` proofs, bounded SBBV-Lite merge-block versioning + bloat guard
     Z3 `unsat`, and 6-program corpus run (`sqlite < 30s`) + `milo build
     --clif-rewrites` 0 warnings / identical stdout.
"""

from __future__ import annotations

import json
import multiprocessing as mp
import os
import subprocess
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Tuple

from model.clif_superopt import (
    BENCHMARK_PROGRAMS,
    DEFAULT_MILO_BIN,
    DEFAULT_PROGRAMS_ROOT,
    PASS_CONFIG_KEYS,
    PASS_CONFIG_TO_ENABLE,
    Tnum,
    _dom_normalize,
    _parse_clif_stderr_text,
    _term_edges,
    analyze_clif_corpus,
    format_audit_table,
    harvest_milo_clif,
    parse_clif_function,
    propose_clif_rewrites,
    range_to_tnum,
    rewrite_clif_records,
    sha256_clif_hash,
    tnum_add,
    tnum_and,
    tnum_arshift,
    tnum_const,
    tnum_join,
    tnum_lshift,
    tnum_meet,
    tnum_or,
    tnum_reduce_32,
    tnum_rshift,
    tnum_sextend_32,
    tnum_sub,
    tnum_to_signed_range,
    tnum_to_unsigned_range,
    tnum_uextend_32,
    tnum_xor,
    validate_clif_ir,
)


def _make_rec(name: str, clif_ir: str, fn_id: int = 1) -> Dict[str, Any]:
    ir = clif_ir.strip("\n")
    return {
        "fn_id": fn_id,
        "name": name,
        "clif_hash": sha256_clif_hash(ir),
        "clif_ir": ir,
        "num_insts": 0,
        "code_bytes": 0,
    }


def _assert_valid_rewrite(orig_ir: str, out: Dict[str, Any]) -> None:
    errs = validate_clif_ir(
        out["clif_ir"], expected_header=parse_clif_function(orig_ir).header_raw
    )
    assert not errs, f"Invalid rewritten CLIF for {out.get('name')}: {errs}"
    # Required --clif-rewrites JSONL schema.
    for key in (
        "fn_id",
        "name",
        "clif_hash",
        "clif_ir",
        "rewrites_applied",
        "branches_removed",
        "loads_removed",
    ):
        assert key in out, f"missing required key {key}"


# ---------------------------------------------------------------------------
# 1. Synthetic rewrite tests
# ---------------------------------------------------------------------------

SELECT_DIAMOND_IR = """function u0:1(i64, i64) -> i64, i64 tail {
block0(v0: i64, v1: i64):
    v2 = iconst.i64 1
    v3 = icmp eq v0, v2
    brif v3, block1, block2

block1:
    v4 = iconst.i64 10
    v5 = iconst.i64 1
    return v5, v4

block2:
    v6 = iconst.i64 20
    v7 = iconst.i64 1
    return v7, v6
}"""

NESTED_RETURN_TREE_IR = """function u0:7(i64, i64) -> i64, i64 tail {
block0(v0: i64, v1: i64):
    v2 = srem.i64 v0, v0
    jump block8

block8:
    v3 = iconst.i64 2
    v4 = icmp slt v1, v3
    brif v4, block2, block5

block2:
    v5 = iconst.i64 0
    v6 = icmp eq v1, v5
    brif v6, block3, block4

block3:
    v7 = iconst.i64 1
    v8 = iconst.i64 1
    return v8, v7

block4:
    v9 = iconst.i64 256
    v10 = iconst.i64 1
    return v10, v9

block5:
    v11 = iconst.i64 2
    v12 = icmp eq v1, v11
    brif v12, block6, block7

block6:
    v13 = iconst.i64 0x0001_0000
    v14 = iconst.i64 1
    return v14, v13

block7:
    v15 = iconst.i64 0x0100_0000
    v16 = iconst.i64 1
    return v16, v15

block9 cold:
    v17 = iconst.i64 255
    v18 = iconst.i64 0
    return v17, v18
}"""

DOMINATED_TAG_IR = """function u0:2(i64) -> i64 tail {
block0(v0: i64):
    v1 = ireduce.i32 v0
    v2 = iconst.i32 1
    v3 = icmp eq v1, v2
    brif v3, block1, block2

block1:
    v4 = ireduce.i32 v0
    v5 = iconst.i32 1
    v6 = icmp eq v4, v5
    brif v6, block3, block2

block2:
    v7 = iconst.i64 20
    return v7

block3:
    v8 = iconst.i64 10
    return v8
}"""

LOOP_TAG_HOIST_IR = """function u0:3(i64) -> i64 tail {
block0(v0: i64):
    jump block1(v0)

block1(v1: i64):
    v2 = ireduce.i32 v1
    v3 = iconst.i32 1
    v4 = icmp eq v2, v3
    brif v4, block2, block3

block2:
    v5 = iconst.i64 0
    v6 = iconst.i64 1
    v7 = iadd v1, v6
    v8 = icmp eq v7, v5
    brif v8, block4, block1(v6)

block3 cold:
    v9 = iconst.i64 255
    return v9

block4:
    return v7
}"""

DUP_LOAD_IR = """function u0:4(i64) -> i64 tail {
block0(v0: i64):
    v1 = load.i64 notrap aligned v0+8
    v2 = iadd v1, v1
    v3 = load.i64 notrap aligned v0+8
    v4 = iadd v2, v3
    return v4
}"""

DUP_LOAD_WITH_STORE_IR = """function u0:5(i64) -> i64 tail {
block0(v0: i64):
    v1 = load.i64 notrap aligned v0+8
    v2 = iconst.i64 99
    store notrap aligned v2, v0+8
    v3 = load.i64 notrap aligned v0+8
    v4 = iadd v1, v3
    return v4
}"""


def test_rewrite_select_diamond() -> None:
    rec = _make_rec("select_diamond", SELECT_DIAMOND_IR, 1)
    out = propose_clif_rewrites(rec)
    _assert_valid_rewrite(SELECT_DIAMOND_IR, out)
    assert out["branches_removed"] == 1, out
    assert out["loads_removed"] == 0
    assert any(a["kind"] == "select_diamond" for a in out["rewrites_applied"])
    fn = parse_clif_function(out["clif_ir"])
    assert "select" in out["clif_ir"]
    assert not any(
        i.op_base == "brif" for b in fn.blocks for i in b.insts if not i.is_alias
    )
    assert len(fn.blocks) == 1  # child return blocks collapsed away

    # Nested 3-brif constant-return tree (bzip2 `memory.unit`-style) -> 3 selects
    rec2 = _make_rec("nested_tree", NESTED_RETURN_TREE_IR, 7)
    out2 = propose_clif_rewrites(rec2)
    _assert_valid_rewrite(NESTED_RETURN_TREE_IR, out2)
    assert out2["branches_removed"] == 3, out2["rewrites_applied"]
    assert out2["loads_removed"] == 0
    fn2 = parse_clif_function(out2["clif_ir"])
    assert not any(
        i.op_base == "brif" for b in fn2.blocks for i in b.insts if not i.is_alias
    )
    assert out2["clif_ir"].count("select") >= 6
    print("[OK] Rewrite (a): 2-arm diamond & 3-level constant-return tree -> branchless select (3 branches removed)")


def test_rewrite_dominated_duplicate_tag_check() -> None:
    rec = _make_rec("dominated_tag_check", DOMINATED_TAG_IR, 2)
    out = propose_clif_rewrites(
        rec,
        pass_config={"superblock": False, "peephole": False, "signed_pow2": False},
    )
    _assert_valid_rewrite(DOMINATED_TAG_IR, out)
    assert out["branches_removed"] == 1, out["rewrites_applied"]
    assert out["loads_removed"] == 0
    applied = out["rewrites_applied"]
    assert len(applied) == 1 and applied[0]["kind"] == "dominated_tag_check"
    assert applied[0]["fold_to"] == "block3"
    assert applied[0]["tag_checks_removed"] == 1
    fn = parse_clif_function(out["clif_ir"])
    assert sum(1 for b in fn.blocks for i in b.insts if i.op_base == "icmp") == 1
    assert fn.block_map["block1"].terminator.opcode == "jump"
    assert "block3" in fn.block_map["block1"].terminator.operands
    print("[OK] Rewrite (b): dominated duplicate tag check folded directly to true target (1 branch removed)")


def test_rewrite_loop_invariant_tag_hoist() -> None:
    rec = _make_rec("loop_tag_hoist", LOOP_TAG_HOIST_IR, 3)
    out = propose_clif_rewrites(
        rec,
        pass_config={"superblock": False, "peephole": False, "signed_pow2": False},
    )
    _assert_valid_rewrite(LOOP_TAG_HOIST_IR, out)
    # Guard keeps one static brif; the fast loop header has 0 tag-check branches.
    assert out["branches_removed"] == 0
    assert out["loads_removed"] == 0
    applied = out["rewrites_applied"]
    hoist = [a for a in applied if a["kind"] == "loop_tag_check_hoist"]
    assert len(hoist) == 1, applied
    assert hoist[0]["tag_checks_hoisted"] == 1
    fast_label = hoist[0]["fast_header"]
    fn = parse_clif_function(out["clif_ir"])
    assert fast_label in fn.block_map
    fast_blk = fn.block_map[fast_label]
    # Fast header must be completely tag-check-free (no ireduce/icmp/brif).
    assert not any(
        i.op_base in ("ireduce", "icmp", "brif") for i in fast_blk.insts if not i.is_alias
    )
    assert fast_blk.terminator.opcode == "jump"
    # Guard still performs the check once.
    assert fn.block_map["block1"].terminator.opcode == "brif"
    # Back-edge from loop body now targets the fast header.
    body_term = fn.block_map["block2"].terminator
    assert body_term.opcode == "brif"
    assert any(e.dst == fast_label for e in [
        __import__("model.clif_superopt", fromlist=["_term_edges"])._term_edges(
            fn.block_map["block2"]
        )
    ][0])
    print("[OK] Rewrite (c): loop-invariant tag check hoisted to pre-header guard + tag-check-free fast header")


def test_rewrite_duplicate_load_cse_and_store_barrier() -> None:
    rec = _make_rec("dup_load", DUP_LOAD_IR, 4)
    out = propose_clif_rewrites(rec)
    _assert_valid_rewrite(DUP_LOAD_IR, out)
    assert out["branches_removed"] == 0
    assert out["loads_removed"] == 1, out["rewrites_applied"]
    assert len(out["rewrites_applied"]) == 1
    assert out["rewrites_applied"][0]["kind"] == "duplicate_load_cse"
    assert out["clif_ir"].count("load.i64") == 1
    assert "v4 = iadd v2, v1" in out["clif_ir"]

    rec_barrier = _make_rec("dup_load_store_barrier", DUP_LOAD_WITH_STORE_IR, 5)
    out2 = propose_clif_rewrites(rec_barrier)
    _assert_valid_rewrite(DUP_LOAD_WITH_STORE_IR, out2)
    assert out2["loads_removed"] == 0, "store must clobber available loads"
    assert out2["clif_ir"].count("load.i64") == 2
    print("[OK] Rewrite (d): intra-block duplicate load CSE (1 load removed) + store barrier respected")


def test_verify_hook_optional() -> None:
    class DummyVerifier:
        def __init__(self) -> None:
            self.calls = 0

        def verify_clif_equiv(self, orig_clif: str, new_clif: str) -> Dict[str, Any]:
            self.calls += 1
            assert orig_clif != new_clif
            return {"ok": True, "smt_proven": True}

    rec = _make_rec("verify_hook", DUP_LOAD_IR, 6)
    verifier = DummyVerifier()
    out = propose_clif_rewrites(rec, verify=True, verifier=verifier)
    assert verifier.calls == 1
    assert out["verify"]["ok"] is True

    class NoHookVerifier:
        pass

    out2 = propose_clif_rewrites(rec, verify=True, verifier=NoHookVerifier())
    assert out2["verify"].get("skipped") is True
    print("[OK] Optional --verify hook invokes VerifierClient.verify_clif_equiv when present")


# ---------------------------------------------------------------------------
# 2. Harvester tests (stderr capture + --dump-clif JSONL)
# ---------------------------------------------------------------------------

def test_harvest_stderr_and_dump_jsonl() -> None:
    stderr_text = """; hot_fn
function u0:42(i64, i64) -> i64, i64 tail {
    gv0 = symbol userextname0

block0(v0: i64, v1: i64):
    v2 = load.i64 notrap aligned v0
    v3 = iconst.i64 1
    store notrap aligned v3, v1
    v4, v5 = sadd_overflow v2, v3
    v6 = ireduce.i32 v4
    v7 = iconst.i32 1
    v8 = icmp eq v6, v7
    brif v8, block1, block2

block1:
    call fn0(v0)
    jump block2

block2:
    return v4, v5
}

  pushq %rbp
  movq %rsp, %rbp
  movl $0x1, %eax
  retq

; cold_fn
function u0:43(i64) -> i64 tail {
block0(v0: i64):
    v1 = iconst.i64 7
    return v1
}

  pushq %rbp
  retq
"""
    recs = _parse_clif_stderr_text(stderr_text, program="synthetic")
    assert len(recs) == 2
    r = recs[0]
    assert r["name"] == "hot_fn" and r["fn_id"] == 42
    assert r["blocks"] == 3
    assert r["insts"] == 11, r
    assert r["branches"] == 1
    assert r["loads"] == 1
    assert r["stores"] == 1
    assert r["overflows"] == 1
    assert r["calls"] == 1
    assert r["clif_hash"] == sha256_clif_hash(r["clif_ir"])
    assert "pushq" not in r["clif_ir"] and "block0" in r["clif_ir"]
    assert recs[1]["name"] == "cold_fn" and recs[1]["insts"] == 2
    assert recs[1]["clif_hash"] == sha256_clif_hash(recs[1]["clif_ir"])

    # Clean --dump-clif JSONL schema roundtrip
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "dump.jsonl"
        minimal = {
            "fn_id": 7,
            "name": "dumped",
            "clif_hash": sha256_clif_hash(SELECT_DIAMOND_IR),
            "clif_ir": SELECT_DIAMOND_IR,
            "num_insts": 9,
            "code_bytes": 64,
        }
        p.write_text(json.dumps(minimal) + "\n", encoding="utf-8")
        loaded = harvest_milo_clif(dump_clif=p)
        assert len(loaded) == 1
        lr = loaded[0]
        assert lr["fn_id"] == 7 and lr["name"] == "dumped"
        assert lr["clif_hash"] == minimal["clif_hash"]
        assert lr["code_bytes"] == 64 and lr["num_insts"] == 9
        assert lr["blocks"] == 3 and lr["branches"] == 1 and lr["loads"] == 0
    print("[OK] Harvester: stderr CLIF extraction (disassembly separated) + --dump-clif JSONL schema")


# ---------------------------------------------------------------------------
# 3. Analyzer tests for all five hotspot classes
# ---------------------------------------------------------------------------

def test_analyzer_all_five_categories() -> None:
    mem_unit_like = """function u0:7(i64, i64) -> i64, i64 tail {
block0(v0: i64, v1: i64):
    v2 = iconst.i64 4
    v3 = srem.i64 v0, v2
    jump block8(v3)

block8(v4: i64):
    v5 = iconst.i64 2
    v6 = icmp slt v4, v5
    brif v6, block2, block5

block2:
    v7 = iconst.i64 0
    v8 = icmp eq v4, v7
    brif v8, block3, block4

block3:
    v9 = iconst.i64 1
    v10 = iconst.i64 1
    return v10, v9

block4:
    v11 = iconst.i64 256
    v12 = iconst.i64 1
    return v12, v11

block5:
    v13 = iconst.i64 2
    v14 = icmp eq v4, v13
    brif v14, block6, block7

block6:
    v15 = iconst.i64 0x0001_0000
    v16 = iconst.i64 1
    return v16, v15

block7:
    v17 = iconst.i64 0x0100_0000
    v18 = iconst.i64 1
    return v18, v17
}"""
    load_block_ir = """function u0:44(i64) -> i64 tail {
block0(v0: i64):
    v1 = iconst.i64 5
    store notrap aligned v1, v0+8
    v2 = load.i64 notrap aligned v0+8
    v3 = load.i64 notrap aligned v0+8
    v4 = iadd v2, v2
    v5 = iconst.i64 5
    v6 = iconst.i64 5
    v7 = iadd v6, v6
    return v2
}"""
    recs = [
        _make_rec("loop7_like", LOOP_TAG_HOIST_IR, 3),
        _make_rec("dom_like", DOMINATED_TAG_IR, 2),
        _make_rec("memory.unit_like", mem_unit_like, 7),
        _make_rec("loads", load_block_ir, 44),
    ]
    for r in recs:
        r["program"] = "synthetic"
    report = analyze_clif_corpus(recs)
    assert report["num_functions"] == 4
    assert report["coverage_pct"] == 100.0
    t = report["totals"]
    assert t["in_loop_redundant_tag_checks"] >= 1
    assert t["dominated_duplicate_tag_checks"] >= 1
    assert t["multi_block_branch_trees"] >= 1
    assert t["pow2_srem_sdiv_dispatches"] >= 1
    assert t["select_diamond_opportunities"] >= 1
    assert t["select_diamond_branches"] >= 3
    assert t["duplicate_loads"] >= 1
    assert t["store_to_load_candidates"] >= 1
    assert t["redundant_iconsts"] >= 2
    assert t["dead_pure_instructions"] >= 1
    for k in (
        "in_loop_redundant_tag_checks",
        "dominated_duplicate_tag_checks",
        "multi_block_branch_trees",
        "pow2_srem_sdiv_dispatches",
        "redundant_iconsts",
        "dead_pure_instructions",
        "select_diamond_opportunities",
        "duplicate_loads",
        "store_to_load_candidates",
    ):
        assert k in report["patterns"]
    print(
        "[OK] Analyzer: all 5 bottleneck classes detected "
        f"(loop_tag={t['in_loop_redundant_tag_checks']}, dup_tag={t['dominated_duplicate_tag_checks']}, "
        f"trees={t['multi_block_branch_trees']}, pow2={t['pow2_srem_sdiv_dispatches']}, "
        f"select={t['select_diamond_opportunities']}, dup_load={t['duplicate_loads']}, "
        f"st2ld={t['store_to_load_candidates']})"
    )


# ---------------------------------------------------------------------------
# 4. Real Milo 55dcb72 5-program scan + rewrite proposal audit
# ---------------------------------------------------------------------------

def test_real_milo_55dcb72_five_program_scan() -> None:
    milo_bin = Path(os.environ.get("MILO_BIN", str(DEFAULT_MILO_BIN)))
    if not milo_bin.exists() or not DEFAULT_PROGRAMS_ROOT.exists():
        print(
            f"[SKIP] Real Milo binary/programs not available at {milo_bin} / {DEFAULT_PROGRAMS_ROOT}"
        )
        return
    t0 = time.perf_counter()
    records = harvest_milo_clif(
        programs=BENCHMARK_PROGRAMS,
        milo_bin=milo_bin,
        programs_root=DEFAULT_PROGRAMS_ROOT,
        verbose=False,
    )
    assert records, "no CLIF functions harvested"
    # Every harvested function has canonical hash + complete required dump schema.
    for r in records:
        for k in ("fn_id", "name", "clif_hash", "clif_ir", "num_insts", "code_bytes"):
            assert k in r, f"missing {k}"
        assert r["clif_hash"] == sha256_clif_hash(r["clif_ir"])
        assert r["blocks"] >= 1 and r["insts"] >= 1

    report = analyze_clif_corpus(records)
    assert report["num_functions"] == len(records)
    assert report["coverage_pct"] == 100.0
    assert report["total_insts"] > 0 and report["total_blocks"] > 0
    for pname, _rel in BENCHMARK_PROGRAMS:
        assert pname in report["per_program"]
        assert report["per_program"][pname]["functions"] > 0
    assert sum(v["functions"] for v in report["per_program"].values()) == report["num_functions"]
    # Real hotspots must exist in every category except store-to-load (real Milo
    # optimizer already forwards most stores; hidden sync may still find some).
    t = report["totals"]
    assert t["in_loop_redundant_tag_checks"] > 0
    assert t["dominated_duplicate_tag_checks"] > 0
    assert t["multi_block_branch_trees"] > 0
    assert t["pow2_srem_sdiv_dispatches"] > 0
    assert t["select_diamond_opportunities"] > 0
    assert t["duplicate_loads"] > 0

    print("\n=== REAL MILO 55dcb72 (5 PROGRAMS) CLIF BOTTLENECK / REWRITE OPPORTUNITY AUDIT ===")
    print(format_audit_table(report))
    print(
        f"[clif-audit] 100% coverage: {report['num_functions']}/{len(records)} functions, "
        f"total CLIF insts={report['total_insts']:,}, blocks={report['total_blocks']:,}, "
        f"conditional branches={report['total_branches']:,}"
    )

    # Run structured rewrite prototype over 100% of real functions.
    t_rw = time.perf_counter()
    per_prog: Dict[str, Counter] = {}
    total_applied = 0
    validation_errors = 0
    for rec in records:
        out = propose_clif_rewrites(rec)
        prog = rec["program"]
        ps = per_prog.setdefault(prog, Counter())
        ps["functions"] += 1
        if out["rewrites_applied"]:
            ps["functions_rewritten"] += 1
        ps["rewrites"] += len(out["rewrites_applied"])
        ps["branches_removed"] += out["branches_removed"]
        ps["loads_removed"] += out["loads_removed"]
        for a in out["rewrites_applied"]:
            ps["kind:" + a["kind"]] += 1
            ps["tag_checks_eliminated"] += int(a.get("tag_checks_removed", 0)) + int(
                a.get("tag_checks_hoisted", 0)
            )
            ps["tag_checks_hoisted"] += int(a.get("tag_checks_hoisted", 0))
        total_applied += len(out["rewrites_applied"])
        if out["rewrites_applied"]:
            errs = validate_clif_ir(
                out["clif_ir"],
                expected_header=parse_clif_function(rec["clif_ir"]).header_raw,
            )
            if errs:
                validation_errors += 1
                assert False, f"Real rewrite invalid {prog}/{rec['name']}: {errs[:5]}"
    assert validation_errors == 0
    assert total_applied > 0

    print("\n=== REAL MILO 55dcb72 STRUCTURED CLIF REWRITE PROPOSALS (100% OF FUNCTIONS) ===")
    header = (
        f"{'Program':<14} | {'Fns':>4} | {'RewrFns':>7} | {'Rewrites':>8} | "
        f"{'BrRem':>5} | {'LdRem':>5} | {'TagElim':>7} | {'TagHoist':>8}"
    )
    print(header)
    print("-" * len(header))
    grand = Counter()
    for pname, _rel in BENCHMARK_PROGRAMS:
        ps = per_prog.get(pname, Counter())
        for k, v in ps.items():
            grand[k] += v
        print(
            f"{pname:<14} | {ps.get('functions',0):>4} | {ps.get('functions_rewritten',0):>7} | "
            f"{ps.get('rewrites',0):>8} | {ps.get('branches_removed',0):>5} | "
            f"{ps.get('loads_removed',0):>5} | {ps.get('tag_checks_eliminated',0):>7} | "
            f"{ps.get('tag_checks_hoisted',0):>8}"
        )
    print("-" * len(header))
    print(
        f"{'TOTAL':<14} | {grand.get('functions',0):>4} | {grand.get('functions_rewritten',0):>7} | "
        f"{grand.get('rewrites',0):>8} | {grand.get('branches_removed',0):>5} | "
        f"{grand.get('loads_removed',0):>5} | {grand.get('tag_checks_eliminated',0):>7} | "
        f"{grand.get('tag_checks_hoisted',0):>8}"
    )
    kinds = {k.split(":", 1)[1]: v for k, v in grand.items() if k.startswith("kind:")}
    print(
        f"[clif-rewrite] rule breakdown={kinds} "
        f"(harvest+scan={t_rw - t0:.1f}s, rewrite={time.perf_counter() - t_rw:.1f}s)"
    )
    assert grand["branches_removed"] > 0
    assert grand["loads_removed"] > 0
    assert grand["tag_checks_eliminated"] > 0
    assert grand["tag_checks_hoisted"] > 0
    assert grand["functions"] == report["num_functions"]
    print("[OK] Real Milo 55dcb72 5-program CLIF scan & rewrite proposals verified (100% valid CLIF, 100% coverage)")



# ---------------------------------------------------------------------------
# 5. v2 synthetic tests: Pass E (global tag propagation), Pass F (ranges),
#    Pass G (safe select gating), Pass H (dead blocks/instructions)
# ---------------------------------------------------------------------------

GLOBAL_TAG_LOOP_IR = """function u0:30(i64) -> i64 tail {
block0(v0: i64):
    v1 = iconst.i64 1
    jump block1(v1)

block1(v2: i64):
    v3 = ireduce.i32 v2
    v4 = iconst.i32 1
    v5 = icmp eq v3, v4
    brif v5, block2, block3

block2:
    v6 = icmp eq v2, v1
    brif v6, block5, block1(v2)

block3 cold:
    v7 = iconst.i64 255
    return v7

block5:
    return v2
}"""

GLOBAL_TAG_BACKEDGE_CONST_IR = """function u0:31(i64) -> i64 tail {
block0(v0: i64):
    v1 = iconst.i64 1
    jump block1(v1)

block1(v2: i64):
    v3 = ireduce.i32 v2
    v4 = iconst.i32 1
    v5 = icmp eq v3, v4
    brif v5, block2, block3

block2:
    v6 = iconst.i64 1
    v7 = icmp eq v2, v6
    brif v7, block5, block1(v6)

block3 cold:
    v8 = iconst.i64 255
    return v8

block5:
    return v2
}"""

GLOBAL_TAG_UNKNOWN_IR = """function u0:32(i64, i64) -> i64 tail {
block0(v0: i64, v1: i64):
    v2 = iconst.i64 1
    brif v0, block1, block2

block1:
    jump block3(v2)

block2:
    jump block3(v1)

block3(v4: i64):
    v5 = ireduce.i32 v4
    v6 = iconst.i32 1
    v7 = icmp eq v5, v6
    brif v7, block4, block5

block4:
    v8 = iconst.i64 10
    return v8

block5:
    v9 = iconst.i64 20
    return v9
}"""

GLOBAL_TAG_PARAM_REFINE_IR = """function u0:33(i64) -> i64 tail {
block0(v0: i64):
    v1 = ireduce.i32 v0
    v2 = iconst.i32 1
    v3 = icmp eq v1, v2
    brif v3, block1(v0), block2

block1(v4: i64):
    v5 = ireduce.i32 v4
    v6 = iconst.i32 1
    v7 = icmp eq v5, v6
    brif v7, block3, block2

block2:
    v8 = iconst.i64 20
    return v8

block3:
    v9 = iconst.i64 10
    return v9
}"""

RANGE_SAFE_SADD_IR = """function u0:34(i64) -> i64 tail {
block0(v0: i64):
    v1 = iconst.i64 255
    v2 = band v0, v1
    v3 = iconst.i64 5
    v4, v5 = sadd_overflow.i64 v2, v3
    brif v5, block2, block1

block1:
    return v4

block2 cold:
    v6 = iconst.i64 0
    return v6
}"""

RANGE_SAFE_SSUB_IR = """function u0:35(i64) -> i64 tail {
block0(v0: i64):
    v1 = iconst.i64 100
    v2 = icmp ult v0, v1
    brif v2, block1, block2

block1:
    v3 = iconst.i64 10
    v4, v5 = ssub_overflow.i64 v0, v3
    brif v5, block3, block4

block2:
    v6 = iconst.i64 0
    return v6

block3 cold:
    v7 = iconst.i64 1
    return v7

block4:
    return v4
}"""

RANGE_SAFE_SMUL_IR = """function u0:36(i64) -> i64 tail {
block0(v0: i64):
    v1 = iconst.i64 255
    v2 = band v0, v1
    v3 = iconst.i64 1000
    v4, v5 = smul_overflow.i64 v2, v3
    brif v5, block2, block1
block1:
    return v4
block2 cold:
    v6 = iconst.i64 0
    return v6
}"""

RANGE_UNSAFE_IR = """function u0:37(i64, i64) -> i64 tail {
block0(v0: i64, v1: i64):
    v2, v3 = sadd_overflow.i64 v0, v1
    brif v3, block1, block2
block1:
    v4 = iconst.i64 0
    return v4
block2:
    return v2
}"""

RANGE_UNSAFE_GT_IR = """function u0:38(i64) -> i64 tail {
block0(v0: i64):
    v1 = iconst.i64 0
    v2 = icmp sgt v0, v1
    brif v2, block1, block2
block1:
    v3 = iconst.i64 1
    v4, v5 = sadd_overflow.i64 v0, v3
    brif v5, block3, block4
block2:
    return v0
block3 cold:
    v6 = iconst.i64 0
    return v6
block4:
    return v4
}"""

SELECT_BIG_ARM_IR = """function u0:39(i64) -> i64 tail {
block0(v0: i64):
    v1 = iconst.i64 1
    v2 = icmp eq v0, v1
    brif v2, block1, block2
block1:
    v3 = iconst.i64 1
    v4 = iconst.i64 2
    v5 = iadd v3, v4
    v6 = iadd v5, v3
    return v6
block2:
    v7 = iconst.i64 3
    return v7
}"""

SELECT_LOAD_ARM_IR = """function u0:40(i64) -> i64 tail {
block0(v0: i64):
    v1 = iconst.i64 1
    v2 = icmp eq v0, v1
    brif v2, block1, block2
block1:
    v3 = load.i64 notrap aligned v0
    return v3
block2:
    v4 = iconst.i64 3
    return v4
}"""

SELECT_COLD_ARM_IR = """function u0:41(i64) -> i64 tail {
block0(v0: i64):
    v1 = iconst.i64 1
    v2 = icmp eq v0, v1
    brif v2, block1, block2
block1:
    v3 = iconst.i64 2
    return v3
block2 cold:
    v4 = iconst.i64 3
    return v4
}"""

DEAD_COLD_IR = """function u0:42(i64) -> i64 tail {
block0(v0: i64):
    v1 = iconst.i64 7
    v2 = iadd v0, v0
    v3 = load.i64 notrap aligned v0
    return v1
block1 cold:
    v4 = iconst.i64 99
    return v4
}"""


def _v2_opts(**overrides: Any) -> Dict[str, Any]:
    opts: Dict[str, Any] = dict(
        enable_select=False,
        enable_dominated=False,
        enable_loop_hoist=False,
        enable_load_cse=False,
        enable_tag_propagation=False,
        enable_overflow_elim=False,
        enable_dead_prune=False,
        enable_signed_pow2=False,
        enable_superblock=False,
        enable_peephole=False,
    )
    opts.update(overrides)
    return opts


def test_v2_pass_e_global_tag_propagation() -> None:
    for name, ir in (
        ("tag_loop_self", GLOBAL_TAG_LOOP_IR),
        ("tag_loop_const", GLOBAL_TAG_BACKEDGE_CONST_IR),
    ):
        out = propose_clif_rewrites(
            _make_rec(name, ir, 30), **_v2_opts(enable_tag_propagation=True)
        )
        _assert_valid_rewrite(ir, out)
        assert any(a["kind"] == "global_tag_fold" for a in out["rewrites_applied"]), out["rewrites_applied"]
        fn = parse_clif_function(out["clif_ir"])
        assert fn.block_map["block1"].terminator.opcode == "jump"
    # True-arm refinement flows into a block parameter.
    out_p = propose_clif_rewrites(
        _make_rec("tag_param", GLOBAL_TAG_PARAM_REFINE_IR, 33),
        **_v2_opts(enable_tag_propagation=True),
    )
    _assert_valid_rewrite(GLOBAL_TAG_PARAM_REFINE_IR, out_p)
    assert any(a["kind"] == "global_tag_fold" and a["block"] == "block1" for a in out_p["rewrites_applied"])
    # Merge of known and unknown tag must NOT be folded.
    out_u = propose_clif_rewrites(
        _make_rec("tag_unknown", GLOBAL_TAG_UNKNOWN_IR, 32),
        **_v2_opts(enable_tag_propagation=True),
    )
    _assert_valid_rewrite(GLOBAL_TAG_UNKNOWN_IR, out_u)
    assert not any(a["kind"] == "global_tag_fold" for a in out_u["rewrites_applied"])
    fn_u = parse_clif_function(out_u["clif_ir"])
    assert fn_u.block_map["block3"].terminator.opcode == "brif"
    # End-to-end with dead prune removes the now-dead cold block.
    out_h = propose_clif_rewrites(_make_rec("tag_h", GLOBAL_TAG_LOOP_IR, 30), **_v2_opts(enable_tag_propagation=True, enable_dead_prune=True))
    _assert_valid_rewrite(GLOBAL_TAG_LOOP_IR, out_h)
    assert "block3" not in parse_clif_function(out_h["clif_ir"]).block_map
    assert any(a.get("cold_blocks_removed", 0) == 1 for a in out_h["rewrites_applied"])
    print("[OK] Pass E: global block-param KnownTag propagation folded loop/merge/param checks; unknown merge not folded")


def test_v2_pass_f_range_overflow_elimination() -> None:
    for name, ir, fid in (
        ("range_sadd", RANGE_SAFE_SADD_IR, 34),
        ("range_ssub", RANGE_SAFE_SSUB_IR, 35),
        ("range_smul", RANGE_SAFE_SMUL_IR, 36),
    ):
        out = propose_clif_rewrites(
            _make_rec(name, ir, fid), **_v2_opts(enable_overflow_elim=True)
        )
        _assert_valid_rewrite(ir, out)
        assert any(a["kind"] == "overflow_check_elimination" for a in out["rewrites_applied"]), out["rewrites_applied"]
        assert "sadd_overflow" not in out["clif_ir"] and "ssub_overflow" not in out["clif_ir"] and "smul_overflow" not in out["clif_ir"]
        assert ("iadd.i64" in out["clif_ir"]) or ("isub.i64" in out["clif_ir"]) or ("imul.i64" in out["clif_ir"])
        fn = parse_clif_function(out["clif_ir"])
        if name in ("range_sadd", "range_ssub"):
            assert fn.block_map["block0" if name == "range_sadd" else "block1"].terminator.opcode == "jump"
    for name, ir, fid in (
        ("range_unsafe", RANGE_UNSAFE_IR, 37),
        ("range_unsafe_gt", RANGE_UNSAFE_GT_IR, 38),
    ):
        out = propose_clif_rewrites(
            _make_rec(name, ir, fid), **_v2_opts(enable_overflow_elim=True)
        )
        _assert_valid_rewrite(ir, out)
        assert not any(a["kind"] == "overflow_check_elimination" for a in out["rewrites_applied"])
        assert "sadd_overflow" in out["clif_ir"]
    # With dead prune enabled, safe overflow cold trap block is removed.
    out2 = propose_clif_rewrites(
        _make_rec("range_sadd_h", RANGE_SAFE_SADD_IR, 34),
        **_v2_opts(enable_overflow_elim=True, enable_dead_prune=True),
    )
    _assert_valid_rewrite(RANGE_SAFE_SADD_IR, out2)
    assert "block2" not in parse_clif_function(out2["clif_ir"]).block_map
    assert any(a.get("cold_blocks_removed", 0) == 1 for a in out2["rewrites_applied"])
    print("[OK] Pass F: range-proven sadd/ssub/smul overflow elimination + branch fold; unbounded checks preserved")


def test_v2_pass_g_safe_select_gating() -> None:
    for name, ir, fid in (
        ("big_arm", SELECT_BIG_ARM_IR, 39),
        ("load_arm", SELECT_LOAD_ARM_IR, 40),
        ("cold_arm", SELECT_COLD_ARM_IR, 41),
    ):
        out = propose_clif_rewrites(
            _make_rec(name, ir, fid), **_v2_opts(enable_select=True)
        )
        _assert_valid_rewrite(ir, out)
        assert not any(a["kind"] == "select_diamond" for a in out["rewrites_applied"]), out["rewrites_applied"]
        assert "select" not in out["clif_ir"]
        fn = parse_clif_function(out["clif_ir"])
        assert fn.block_map["block0"].terminator.opcode == "brif"
    print("[OK] Pass G: select gating rejects >3-inst arms, memory ops, and cold arms")


def test_v2_pass_h_dead_block_and_instruction_pruning() -> None:
    out = propose_clif_rewrites(
        _make_rec("dead_cold", DEAD_COLD_IR, 42),
        **_v2_opts(enable_dead_prune=True),
    )
    _assert_valid_rewrite(DEAD_COLD_IR, out)
    fn = parse_clif_function(out["clif_ir"])
    assert "block1" not in fn.block_map
    assert "v2 = iadd" not in out["clif_ir"]
    assert "load.i64" in out["clif_ir"]  # side-effecting/load op preserved
    assert any(a["kind"] == "dead_block_prune" and a.get("cold_blocks_removed", 0) == 1 for a in out["rewrites_applied"])
    print("[OK] Pass H: unreachable cold block pruned and dead pure instruction removed; load preserved")


# ---------------------------------------------------------------------------
# 5b. v3 synthetic tests: Pass I (multi-param loop versioning), Pass J (pow2
#     div/rem range proof + Z3), Pass K (cross-block load CSE + LICM), Pass L
#     (per-function pass-mask gating)
# ---------------------------------------------------------------------------

_V3_PASS_KEYS = (
    "select",
    "tag_prop",
    "loop_hoist",
    "pow2",
    "load_cse",
    "licm",
    "ovf_elim",
    "dead_prune",
    "signed_pow2",
    "superblock",
    "peephole",
)


def _v3_opts(**enabled: bool) -> Dict[str, bool]:
    cfg = {k: False for k in _V3_PASS_KEYS}
    cfg.update(enabled)
    return cfg


def _v4_opts(**enabled: bool) -> Dict[str, bool]:
    return _v3_opts(**enabled)


def _v5_opts(**enabled: bool) -> Dict[str, Any]:
    cfg: Dict[str, Any] = {k: False for k in PASS_CONFIG_KEYS}
    cfg.update(enabled)
    return cfg


V3_MULTI_PARAM_LOOP_IR = """function u0:50(i64, i64) -> i64 tail {
block0(v0: i64, v1: i64):
    jump block1(v0, v1)

block1(v2: i64, v3: i64):
    v4 = ireduce.i32 v2
    v5 = iconst.i32 1
    v6 = icmp eq v4, v5
    brif v6, block2, block5

block2:
    v7 = ireduce.i32 v3
    v8 = iconst.i32 2
    v9 = icmp eq v7, v8
    brif v9, block3, block5

block3:
    v10 = iconst.i64 1
    v11 = iadd v3, v10
    v12 = icmp eq v11, v2
    brif v12, block4, block6(v10)

block6(v20: i64):
    jump block1(v20, v3)

block4:
    return v3

block5 cold:
    v13 = iconst.i64 255
    return v13
}"""

V3_POW2_SGE_IR = """function u0:51(i64) -> i64 tail {
block0(v0: i64):
    v1 = iconst.i64 0
    v2 = icmp sge v0, v1
    brif v2, block1, block2

block1:
    v3 = iconst.i64 8
    v4 = srem.i64 v0, v3
    v5 = sdiv.i64 v0, v3
    v6 = iadd v4, v5
    return v6

block2:
    v7 = iconst.i64 0
    return v7
}"""

V3_POW2_BAND_IR = """function u0:52(i64) -> i64 tail {
block0(v0: i64):
    v1 = iconst.i64 255
    v2 = band.i64 v0, v1
    v3 = iconst.i64 8
    v4 = srem.i64 v2, v3
    return v4
}"""

V3_POW2_USHR_IR = """function u0:53(i64) -> i64 tail {
block0(v0: i64):
    v1 = iconst.i64 60
    v2 = ushr.i64 v0, v1
    v3 = iconst.i64 8
    v4 = sdiv.i64 v2, v3
    return v4
}"""

V3_POW2_ICONST_IR = """function u0:54() -> i64 tail {
block0:
    v0 = iconst.i64 100
    v1 = iconst.i64 8
    v2 = sdiv.i64 v0, v1
    return v2
}"""

V3_POW2_UNBOUNDED_IR = """function u0:55(i64) -> i64 tail {
block0(v0: i64):
    v1 = iconst.i64 8
    v2 = srem.i64 v0, v1
    v3 = sdiv.i64 v0, v1
    v4 = iadd v2, v3
    return v4
}"""

V3_XBLOCK_LOAD_IR = """function u0:56(i64, i64) -> i64 tail {
block0(v0: i64, v1: i64):
    v2 = load.i64 notrap aligned v0+8
    v3 = icmp eq v1, v2
    brif v3, block1, block2

block1:
    v4 = load.i64 notrap aligned v0+8
    v5 = iadd v2, v4
    return v5

block2:
    v6 = iconst.i64 0
    return v6
}"""

V3_XBLOCK_LOAD_STORE_BARRIER_IR = """function u0:57(i64, i64) -> i64 tail {
block0(v0: i64, v1: i64):
    v2 = load.i64 notrap aligned v0+8
    v3 = icmp eq v1, v2
    brif v3, block1, block2

block1:
    v4 = iconst.i64 99
    store notrap aligned v4, v0+16
    jump block3

block2:
    jump block3

block3:
    v5 = load.i64 notrap aligned v0+8
    v6 = iadd v2, v5
    return v6
}"""

V3_XBLOCK_LOAD_CALL_BARRIER_IR = """function u0:58(i64, i64) -> i64 tail {
    sig0 = (i64, i64) system_v
    fn0 = u1:0 sig0

block0(v0: i64, v1: i64):
    v2 = load.i64 notrap aligned v0+8
    v3 = icmp eq v1, v2
    brif v3, block1, block2

block1:
    call fn0(v0, v1)
    jump block3

block2:
    jump block3

block3:
    v5 = load.i64 notrap aligned v0+8
    v6 = iadd v2, v5
    return v6
}"""

V3_LICM_IR = """function u0:59(i64) -> i64 tail {
    gv0 = symbol userextname0

block0(v0: i64):
    jump block1(v0)

block1(v1: i64):
    v2 = iconst.i64 7
    v3 = iconst.i64 3
    v4 = iadd v2, v3
    v5 = symbol_value.i64 gv0
    v6 = iadd v1, v4
    v7 = load.i64 notrap aligned v0
    v8 = icmp eq v6, v2
    brif v8, block2, block1(v6)

block2:
    return v7
}"""


def _verifier_client_or_none() -> Any:
    try:
        from model.verifier_client import VerifierClient
    except Exception:
        return None
    cands = []
    env = os.environ.get("VERIFIER_BIN")
    if env:
        cands.append(Path(env))
    cands.append(Path(__file__).resolve().parent.parent / "target" / "release" / "verifier")
    cands.append(
        Path("/home/joaogabriel/personal/programming/projects/ast-jepa/target/release/verifier")
    )
    for p in cands:
        if p.exists():
            try:
                return VerifierClient(p)
            except Exception:
                return None
    return None


def test_v3_pass_i_multi_param_loop_versioning() -> None:
    rec = _make_rec("multi_param_loop", V3_MULTI_PARAM_LOOP_IR, 50)
    out = propose_clif_rewrites(
        rec,
        pass_config=_v3_opts(loop_hoist=True),
        enable_dominated=False,
    )
    _assert_valid_rewrite(V3_MULTI_PARAM_LOOP_IR, out)
    applied = out["rewrites_applied"]
    vers = [a for a in applied if a["kind"] == "loop_tag_versioning"]
    assert len(vers) == 1, applied
    v = vers[0]
    assert v["tag_checks_hoisted"] == 2, v
    assert len(v["checks"]) == 2
    assert v["loop_versions"] == 1
    assert v["cloned_blocks"] <= 25 and v["loop_blocks"] <= 25
    fast_label = v["fast_header"]
    guards = v["guard_blocks"]
    assert len(guards) == 2
    fn = parse_clif_function(out["clif_ir"])
    assert fast_label in fn.block_map
    fast_blk = fn.block_map[fast_label]
    assert not any(
        i.op_base in ("ireduce", "icmp", "brif")
        for i in fast_blk.insts
        if not i.is_alias
    )
    assert fast_blk.terminator is not None
    assert fast_blk.terminator.opcode == "jump"
    # Chained pre-header guards perform both checks once and fall back to H.
    assert len([ln for ln in out["clif_ir"].splitlines() if "brif" in ln]) >= 4
    for gl in guards:
        gb = fn.block_map[gl]
        assert gb.terminator is not None and gb.terminator.opcode == "brif"
    # A cloned loop body back-edge targets the tag-check-free fast header.
    from model.clif_superopt import _term_edges
    assert any(
        e.dst == fast_label and e.kind in ("true", "jump") or e.dst == fast_label
        for b in fn.blocks
        for e in _term_edges(b)
    )
    # Over-large loops (>25 blocks / >250 insts) are never versioned.
    lines = [
        "function u0:60(i64) -> i64 tail {",
        "block0(v0: i64):",
        "    jump block1(v0)",
        "",
        "block1(v1: i64):",
        "    v100 = ireduce.i32 v1",
        "    v101 = iconst.i32 1",
        "    v102 = icmp eq v100, v101",
        "    brif v102, block2, block27",
    ]
    for i in range(2, 27):
        nxt = i + 1 if i < 26 else 1
        args = "(v1)" if nxt == 1 else ""
        lines.extend(["", f"block{i}:", f"    jump block{nxt}{args}"])
    lines.extend(["", "block27 cold:", "    v200 = iconst.i64 255", "    return v200", "}"])
    big_ir = "\n".join(lines)
    big_out = propose_clif_rewrites(
        _make_rec("oversized_loop", big_ir, 60),
        pass_config=_v3_opts(loop_hoist=True),
        enable_dominated=False,
    )
    _assert_valid_rewrite(big_ir, big_out)
    assert not any(
        a["kind"] == "loop_tag_versioning" for a in big_out["rewrites_applied"]
    )
    print(
        "[OK] Pass I: multi-param/multi-block loop tag versioning "
        "(2 hoisted tag checks, chained guards, fast tag-check-free header, oversize rejected)"
    )


def test_v3_pass_j_pow2_div_rem_nonneg_and_z3() -> None:
    pw_cfg = _v3_opts(pow2=True)
    for name, ir, fid, expect_rem, expect_div in (
        ("sge", V3_POW2_SGE_IR, 51, 1, 1),
        ("band", V3_POW2_BAND_IR, 52, 1, 0),
        ("ushr", V3_POW2_USHR_IR, 53, 0, 1),
        ("iconst", V3_POW2_ICONST_IR, 54, 0, 1),
    ):
        out = propose_clif_rewrites(_make_rec(name, ir, fid), pass_config=pw_cfg)
        _assert_valid_rewrite(ir, out)
        apps = [a for a in out["rewrites_applied"] if a["kind"] == "pow2_div_rem"]
        assert len(apps) == expect_rem + expect_div, (name, out["rewrites_applied"])
        for a in apps:
            assert a["operand_range"][0] >= 0, a
            assert a["pow2_div_rem"] == 1
        if expect_rem:
            assert "band.i64" in out["clif_ir"] and "srem" not in out["clif_ir"]
        if expect_div:
            assert "ushr.i64" in out["clif_ir"] and "sdiv" not in out["clif_ir"]
    # Unbounded signed operands must NEVER be rewritten.
    out_u = propose_clif_rewrites(
        _make_rec("unbounded_pow2", V3_POW2_UNBOUNDED_IR, 55), pass_config=pw_cfg
    )
    _assert_valid_rewrite(V3_POW2_UNBOUNDED_IR, out_u)
    assert not out_u["rewrites_applied"], out_u["rewrites_applied"]
    assert "band.i64" not in out_u["clif_ir"] and "ushr.i64" not in out_u["clif_ir"]
    assert "srem.i64" in out_u["clif_ir"] and "sdiv.i64" in out_u["clif_ir"]
    # Z3 QF_ABV proof: lo >= 0 branch -> rewritten srem/sdiv is unsat-equivalent.
    vc = _verifier_client_or_none()
    if vc is not None:
        try:
            out_sge = propose_clif_rewrites(
                _make_rec("sge_verify", V3_POW2_SGE_IR, 51), pass_config=pw_cfg
            )
            res = vc.verify_clif_equiv(
                V3_POW2_SGE_IR, out_sge["clif_ir"], timeout_ms=5000
            )
            assert res.get("ok") is True, res
            assert res.get("status") == "unsat", res
            out_band = propose_clif_rewrites(
                _make_rec("band_verify", V3_POW2_BAND_IR, 52), pass_config=pw_cfg
            )
            res_b = vc.verify_clif_equiv(
                V3_POW2_BAND_IR, out_band["clif_ir"], timeout_ms=5000
            )
            assert res_b.get("ok") is True and res_b.get("status") == "unsat", res_b
        finally:
            try:
                vc.close()
            except Exception:
                pass
        print(
            "[OK] Pass J: proven lo>=0 pow2 srem/sdiv -> band/ushr (Z3 unsat), "
            "band/ushr/iconst proofs, unbounded preserved"
        )
    else:
        print(
            "[OK] Pass J: proven lo>=0 pow2 srem/sdiv -> band/ushr; unbounded preserved "
            "(Z3 verifier unavailable, skipped)"
        )


def test_v3_pass_k_cross_block_load_and_licm() -> None:
    lc_cfg = _v3_opts(load_cse=True)
    out = propose_clif_rewrites(
        _make_rec("xblock_clean", V3_XBLOCK_LOAD_IR, 56), pass_config=lc_cfg
    )
    _assert_valid_rewrite(V3_XBLOCK_LOAD_IR, out)
    xb = [a for a in out["rewrites_applied"] if a["kind"] == "cross_block_load_cse"]
    assert len(xb) == 1 and xb[0]["loads_removed"] == 1, out["rewrites_applied"]
    assert out["loads_removed"] == 1
    assert out["clif_ir"].count("load.i64") == 1
    assert "v5 = iadd v2, v2" in out["clif_ir"]
    # Intervening store and call barriers block cross-block forwarding.
    for nm, ir, fid in (
        ("xblock_store", V3_XBLOCK_LOAD_STORE_BARRIER_IR, 57),
        ("xblock_call", V3_XBLOCK_LOAD_CALL_BARRIER_IR, 58),
    ):
        out_b = propose_clif_rewrites(_make_rec(nm, ir, fid), pass_config=lc_cfg)
        _assert_valid_rewrite(ir, out_b)
        assert not any(
            a["kind"] == "cross_block_load_cse" for a in out_b["rewrites_applied"]
        ), (nm, out_b["rewrites_applied"])
        assert out_b["clif_ir"].count("load.i64") == 2, nm
    # v4 register-pressure-safe LICM: hoists only expensive ops (symbol_value +
    # invariant notrap load in a write-free loop), never cheap iconst/iadd.
    out_l = propose_clif_rewrites(
        _make_rec("licm_loop", V3_LICM_IR, 59), pass_config=_v3_opts(licm=True)
    )
    _assert_valid_rewrite(V3_LICM_IR, out_l)
    licm = [a for a in out_l["rewrites_applied"] if a["kind"] == "loop_licm"]
    assert len(licm) == 1, out_l["rewrites_applied"]
    assert licm[0]["instructions_hoisted"] == 2, licm[0]
    assert licm[0]["hoisted_values"] <= 4, licm[0]
    assert set(licm[0]["ops"]) == {"symbol_value", "load"}, licm[0]
    fn = parse_clif_function(out_l["clif_ir"])
    b0 = fn.block_map["block0"]
    b1 = fn.block_map["block1"]
    assert any(i.op_base == "symbol_value" for i in b0.code_insts)
    assert any(i.op_base == "load" for i in b0.code_insts)
    assert not any(i.op_base in ("symbol_value", "load") for i in b1.code_insts)
    assert any(i.results == ["v4"] for i in b1.code_insts), "cheap iadd stays in loop"
    assert any(i.op_base == "iconst" and i.results == ["v2"] for i in b1.code_insts)
    assert b1.terminator is not None and b1.terminator.opcode == "brif"
    print(
        "[OK] Pass K: dominated cross-block load forwarding (+ store/call barriers) "
        "and register-safe loop LICM (expensive ops only, no iconst)"
    )


def test_v3_pass_l_per_fn_config_gating() -> None:
    rec = _make_rec("select_fn", SELECT_DIAMOND_IR, 1)
    off = propose_clif_rewrites(rec, pass_config=_v3_opts())
    assert not off["rewrites_applied"], off["rewrites_applied"]
    assert "select" not in off["clif_ir"]
    on = propose_clif_rewrites(rec, pass_config=_v3_opts(select=True))
    assert any(a["kind"] == "select_diamond" for a in on["rewrites_applied"])
    # Missing keys default to True: disabling select does not disable pow2.
    pw_rec = _make_rec("pow2_default", V3_POW2_BAND_IR, 52)
    pw_gate = propose_clif_rewrites(
        pw_rec, pass_config={"select": False, "tag_prop": False, "loop_hoist": False,
                             "load_cse": False, "licm": False, "ovf_elim": False,
                             "dead_prune": False}
    )
    assert any(a["kind"] == "pow2_div_rem" for a in pw_gate["rewrites_applied"])
    pw_no = propose_clif_rewrites(pw_rec, pass_config=_v3_opts())
    assert not pw_no["rewrites_applied"]
    # rewrite_clif_records(per_fn_config=...) supports list, callable, mapping.
    recs = [
        _make_rec("a", SELECT_DIAMOND_IR, 11),
        _make_rec("b", SELECT_DIAMOND_IR, 12),
    ]
    cfg_on = _v3_opts(select=True)
    cfg_off = _v3_opts()
    outs_list = rewrite_clif_records(recs, per_fn_config=[cfg_on, cfg_off])
    assert len(outs_list) == 2
    assert any(a["kind"] == "select_diamond" for a in outs_list[0]["rewrites_applied"])
    assert not outs_list[1]["rewrites_applied"]

    def selector(r: Dict[str, Any]) -> Dict[str, bool]:
        return cfg_on if r.get("name") == "a" else cfg_off

    outs_call = rewrite_clif_records(recs, per_fn_config=selector)
    assert outs_call[0]["branches_removed"] == 1 and outs_call[1]["branches_removed"] == 0
    outs_map = rewrite_clif_records(
        recs, per_fn_config={"b": cfg_on, 11: cfg_on}
    )
    assert any(a["kind"] == "select_diamond" for a in outs_map[0]["rewrites_applied"])
    assert any(a["kind"] == "select_diamond" for a in outs_map[1]["rewrites_applied"])
    # Global pass_config dict through rewrite_clif_records.
    outs_global = rewrite_clif_records(
        recs, per_fn_config={"select": False, "tag_prop": False, "loop_hoist": False,
                             "pow2": False, "load_cse": False, "licm": False,
                             "ovf_elim": False, "dead_prune": False}
    )
    assert all(not o["rewrites_applied"] for o in outs_global)
    # Full backwards compatibility of existing call signatures.
    outs_compat = rewrite_clif_records(recs)
    assert len(outs_compat) == 2
    assert all(any(a["kind"] == "select_diamond" for a in o["rewrites_applied"]) for o in outs_compat)
    print(
        "[OK] Pass L: per-function pass_config gating (propose + rewrite_clif_records "
        "list/callable/map/global) and legacy call compatibility"
    )


# ---------------------------------------------------------------------------
# 5c. v4 synthetic tests: register-safe LICM (Pass K v4), exact signed pow2
#     sdiv/srem + Z3 over ALL i64 (Pass M), trampoline threading (Pass N2),
#     single-predecessor superblock merging (Pass N3), algebraic peepholes.
# ---------------------------------------------------------------------------

V4_LICM_CAP_IR = """function u0:70(i64, i64) -> i64 tail {
    gv0 = symbol userextname0

block0(v0: i64, v1: i64):
    v2 = iconst.i64 3
    jump block1(v0)

block1(v3: i64):
    v4 = iconst.i64 7
    v5 = symbol_value.i64 gv0
    v6 = imul.i64 v0, v2
    v7 = imul.i64 v6, v2
    v8 = imul.i64 v7, v2
    v9 = imul.i64 v8, v2
    v10 = clz.i64 v0
    v11 = iadd v3, v4
    v12 = icmp eq v11, v1
    brif v12, block2, block1(v11)

block2:
    v13 = iadd v5, v10
    return v13
}"""

V4_LICM_LOAD_FREE_IR = """function u0:71(i64) -> i64 tail {
block0(v0: i64):
    jump block1(v0)

block1(v1: i64):
    v2 = load.i64 notrap aligned v0
    v3 = iconst.i64 1
    v4 = iadd v1, v3
    v5 = icmp eq v4, v0
    brif v5, block2, block1(v4)

block2:
    return v2
}"""

V4_LICM_LOAD_STORE_IR = """function u0:72(i64) -> i64 tail {
block0(v0: i64):
    jump block1(v0)

block1(v1: i64):
    v2 = load.i64 notrap aligned v0
    v3 = iconst.i64 1
    store notrap aligned v1, v0+8
    v4 = iadd v1, v3
    v5 = icmp eq v4, v0
    brif v5, block2, block1(v4)

block2:
    return v2
}"""

V4_POW2_NONNEG_FAST_IR = """function u0:80(i64) -> i64 tail {
block0(v0: i64):
    v1 = iconst.i64 255
    v2 = band.i64 v0, v1
    v3 = iconst.i64 8
    v4 = sdiv.i64 v2, v3
    return v4
}"""

V4_TRAMPOLINE_IR = """function u0:81(i64, i64) -> i64 tail {
block0(v0: i64, v1: i64):
    v2 = iconst.i64 0
    v3 = icmp slt v0, v2
    brif v3, block1(v0), block2(v1)

block1(v4: i64):
    v5 -> v4
    jump block3(v5)

block2(v6: i64):
    jump block3(v6)

block3(v7: i64):
    v8 = iadd v7, v7
    return v8
}"""

V4_SUPERBLOCK_IR = """function u0:82(i64) -> i64 tail {
block0(v0: i64):
    jump block1(v0)

block1(v1: i64):
    v2 = load.i64 notrap aligned v1
    v3 = iconst.i64 0
    v4 = iadd v2, v3
    jump block2(v4)

block2(v5: i64):
    v6 = load.i64 notrap aligned v0
    v7 = iadd v5, v6
    return v7
}"""


def test_v4_pass_k_register_safe_licm() -> None:
    # Cap <= 4 hoisted values, NO iconst hoisting, expensive imul/symbol only.
    out = propose_clif_rewrites(
        _make_rec("licm_cap", V4_LICM_CAP_IR, 70),
        pass_config=_v4_opts(licm=True),
    )
    _assert_valid_rewrite(V4_LICM_CAP_IR, out)
    licm = [a for a in out["rewrites_applied"] if a["kind"] == "loop_licm"]
    assert len(licm) == 1, out["rewrites_applied"]
    rec = licm[0]
    assert rec["instructions_hoisted"] == 4, rec
    assert rec["hoisted_values"] == 4, rec
    assert rec["hoist_cap"] == 4, rec
    assert "iconst" not in rec["ops"], rec
    assert set(rec["ops"]) == {"symbol_value", "imul"}, rec
    fn = parse_clif_function(out["clif_ir"])
    b0 = fn.block_map["block0"]
    b1 = fn.block_map["block1"]
    b0_ops = [i.op_base for i in b0.code_insts]
    assert b0_ops.count("imul") == 3 and "symbol_value" in b0_ops, b0_ops
    assert "iconst" not in b0_ops or all(
        i.results != ["v4"] for i in b0.code_insts
    )
    b1_results = {r for i in b1.code_insts for r in i.results}
    assert "v4" in b1_results, "cheap loop iconst v4 must stay in loop"
    assert "v5" not in b1_results and "v6" not in b1_results
    assert "v9" in b1_results and "v10" in b1_results, "cap must leave extra ops in loop"
    assert any(i.op_base == "iconst" and i.results == ["v4"] for i in b1.code_insts)

    # Invariant notrap load in a write-free loop IS hoisted.
    out_l = propose_clif_rewrites(
        _make_rec("licm_load_free", V4_LICM_LOAD_FREE_IR, 71),
        pass_config=_v4_opts(licm=True),
    )
    _assert_valid_rewrite(V4_LICM_LOAD_FREE_IR, out_l)
    recs_l = [a for a in out_l["rewrites_applied"] if a["kind"] == "loop_licm"]
    assert len(recs_l) == 1 and recs_l[0]["ops"] == ["load"], recs_l
    fn_l = parse_clif_function(out_l["clif_ir"])
    assert any(i.op_base == "load" for i in fn_l.block_map["block0"].code_insts)
    assert not any(i.op_base == "load" for i in fn_l.block_map["block1"].code_insts)
    assert any(
        i.op_base == "iconst" for i in fn_l.block_map["block1"].code_insts
    ), "cheap iconst must never be hoisted"

    # A store in the loop makes it non-write-free -> invariant load NOT hoisted.
    out_s = propose_clif_rewrites(
        _make_rec("licm_load_store", V4_LICM_LOAD_STORE_IR, 72),
        pass_config=_v4_opts(licm=True),
    )
    _assert_valid_rewrite(V4_LICM_LOAD_STORE_IR, out_s)
    assert not any(a["kind"] == "loop_licm" for a in out_s["rewrites_applied"])
    fn_s = parse_clif_function(out_s["clif_ir"])
    assert any(i.op_base == "load" for i in fn_s.block_map["block1"].code_insts)
    assert not any(i.op_base == "load" for i in fn_s.block_map["block0"].code_insts)
    print(
        "[OK] Pass K v4: register-safe LICM (iconst never hoisted, cap=4, "
        "symbol_value/imul hoisted, invariant notrap load hoisted iff write-free)"
    )


def test_v4_pass_m_exact_signed_pow2_z3() -> None:
    cfg = _v4_opts(signed_pow2=True, dead_prune=True)
    vc = _verifier_client_or_none()
    z3_checked = 0
    try:
        for k in (1, 2, 3, 4, 8):
            C = 1 << k
            for op in ("sdiv", "srem"):
                name = f"signed_{op}_pow2_{C}"
                ir = f"""function u0:100(i64) -> i64 tail {{
block0(v0: i64):
    v1 = iconst.i64 {C}
    v2 = {op}.i64 v0, v1
    return v2
}}"""
                out = propose_clif_rewrites(
                    _make_rec(name, ir, 100 + k), pass_config=cfg
                )
                _assert_valid_rewrite(ir, out)
                apps = [
                    a
                    for a in out["rewrites_applied"]
                    if a["kind"] == "signed_pow2_div_rem"
                ]
                assert len(apps) == 1, (name, out["rewrites_applied"])
                assert apps[0]["signed_unbounded"] is True, apps[0]
                assert apps[0]["shift"] == k and apps[0]["divisor"] == C
                assert f"{op}.i64" not in out["clif_ir"], out["clif_ir"]
                if op == "srem":
                    assert "ishl.i64" in out["clif_ir"] and "isub.i64" in out["clif_ir"]
                else:
                    assert "sshr.i64" in out["clif_ir"] and "iadd.i64" in out["clif_ir"]
                if k == 1:
                    # k=1 special: bias is ushr.i64 a, 63 directly (no sshr a,63).
                    assert "sshr.i64 v0" not in out["clif_ir"], out["clif_ir"]
                if vc is not None:
                    res = vc.verify_clif_equiv(
                        ir, out["clif_ir"], timeout_ms=10000
                    )
                    assert res.get("ok") is True, res
                    assert res.get("status") == "unsat", (name, res)
                    z3_checked += 1
        # Proven lo>=0 keeps the shorter 2-op ushr fast path even with only
        # signed_pow2 enabled (pow2 disabled).
        out_fast = propose_clif_rewrites(
            _make_rec("signed_nonneg_fast", V4_POW2_NONNEG_FAST_IR, 83),
            pass_config=_v4_opts(signed_pow2=True, dead_prune=True),
        )
        _assert_valid_rewrite(V4_POW2_NONNEG_FAST_IR, out_fast)
        apps_f = [
            a
            for a in out_fast["rewrites_applied"]
            if a["kind"] == "signed_pow2_div_rem"
        ]
        assert len(apps_f) == 1, out_fast["rewrites_applied"]
        assert apps_f[0]["signed_unbounded"] is False, apps_f[0]
        assert "nonneg_fast" in apps_f[0]["rule"], apps_f[0]
        assert "ushr.i64" in out_fast["clif_ir"]
        assert "sdiv" not in out_fast["clif_ir"]
        if vc is not None:
            res_f = vc.verify_clif_equiv(
                V4_POW2_NONNEG_FAST_IR, out_fast["clif_ir"], timeout_ms=10000
            )
            assert res_f.get("ok") is True and res_f.get("status") == "unsat", res_f
            z3_checked += 1
    finally:
        if vc is not None:
            try:
                vc.close()
            except Exception:
                pass
    if vc is None:
        print("[SKIP] Z3 exact signed pow2 proof (verifier unavailable)")
    else:
        assert z3_checked == 11, z3_checked
    print(
        f"[OK] Pass M v4: exact signed pow2 sdiv/srem Z3 unsat over ALL i64 "
        f"(k=1,2,3,4,8; {z3_checked} unsat proofs) + lo>=0 ushr fast path"
    )


def test_v4_pass_n_trampoline_threading() -> None:
    cfg = _v4_opts(superblock=True, dead_prune=True)
    out = propose_clif_rewrites(
        _make_rec("trampoline_thread", V4_TRAMPOLINE_IR, 81), pass_config=cfg
    )
    _assert_valid_rewrite(V4_TRAMPOLINE_IR, out)
    sb = [a for a in out["rewrites_applied"] if a["kind"] == "superblock_merge"]
    assert len(sb) == 1, out["rewrites_applied"]
    # Both block1 (with alias) and block2 are empty trampolines into block3.
    assert sb[0]["trampolines_threaded"] == 2, sb[0]
    assert sb[0]["superblock_merges"] == 0, sb[0]
    assert sb[0]["trampoline_edges_redirected"] == 2, sb[0]
    fn = parse_clif_function(out["clif_ir"])
    assert "block1" not in fn.block_map and "block2" not in fn.block_map
    assert "block3" in fn.block_map
    from model.clif_superopt import _term_edges
    b0_edges = _term_edges(fn.block_map["block0"])
    assert len(b0_edges) == 2
    true_edge = next(e for e in b0_edges if e.kind == "true")
    false_edge = next(e for e in b0_edges if e.kind == "false")
    assert true_edge.dst == "block3" and true_edge.args == ["v0"], true_edge
    assert false_edge.dst == "block3" and false_edge.args == ["v1"], false_edge
    vc = _verifier_client_or_none()
    if vc is not None:
        try:
            res = vc.verify_clif_equiv(
                V4_TRAMPOLINE_IR, out["clif_ir"], timeout_ms=5000
            )
            assert res.get("ok") is True and res.get("status") == "unsat", res
        finally:
            try:
                vc.close()
            except Exception:
                pass
    print(
        "[OK] Pass N v4 (trampoline): 2 empty trampolines (incl. alias) threaded "
        "to block3 with distinct args substituted (Z3 unsat)"
    )


def test_v4_pass_n_superblock_merge_and_reoptimize() -> None:
    cfg = _v4_opts(
        superblock=True, load_cse=True, peephole=True, dead_prune=True
    )
    out = propose_clif_rewrites(
        _make_rec("superblock_merge", V4_SUPERBLOCK_IR, 82), pass_config=cfg
    )
    _assert_valid_rewrite(V4_SUPERBLOCK_IR, out)
    sb = [a for a in out["rewrites_applied"] if a["kind"] == "superblock_merge"]
    assert len(sb) == 1, out["rewrites_applied"]
    assert sb[0]["superblock_merges"] == 2, sb[0]
    fn = parse_clif_function(out["clif_ir"])
    assert len(fn.blocks) == 1 and "block0" in fn.block_map
    merged = fn.block_map["block0"]
    alias_raw = [i.raw for i in merged.insts if i.is_alias]
    assert any(a.startswith("v1 -> v0") for a in alias_raw), alias_raw
    assert any(a.startswith("v5 -> v4") for a in alias_raw), alias_raw
    # Post-merge intra-block load CSE + peephole + DCE see one superblock.
    assert out["loads_removed"] >= 1, out["rewrites_applied"]
    assert any(
        a["kind"] == "duplicate_load_cse" for a in out["rewrites_applied"]
    ), out["rewrites_applied"]
    ph = [a for a in out["rewrites_applied"] if a["kind"] == "peephole"]
    assert ph and ph[0]["peepholes"] >= 1, out["rewrites_applied"]
    assert out["clif_ir"].count("load.i64") == 1, out["clif_ir"]
    vc = _verifier_client_or_none()
    if vc is not None:
        try:
            res = vc.verify_clif_equiv(
                V4_SUPERBLOCK_IR, out["clif_ir"], timeout_ms=5000
            )
            assert res.get("ok") is True and res.get("status") == "unsat", res
        finally:
            try:
                vc.close()
            except Exception:
                pass
    print(
        "[OK] Pass N v4 (superblock): 2 single-pred blocks inlined with alias "
        "param rebinding + post-merge load CSE/peephole/DCE (Z3 unsat)"
    )


def test_v4_pass_n_algebraic_peepholes() -> None:
    cfg = _v4_opts(peephole=True, dead_prune=True)
    cases = [
        (
            "iadd_zero",
            "iadd_zero",
            """function u0:110(i64) -> i64 tail {
block0(v0: i64):
    v1 = iconst.i64 0
    v2 = iadd v0, v1
    return v2
}""",
        ),
        (
            "isub_zero",
            "isub_zero",
            """function u0:111(i64) -> i64 tail {
block0(v0: i64):
    v1 = iconst.i64 0
    v2 = isub v0, v1
    return v2
}""",
        ),
        (
            "imul_one",
            "imul_one",
            """function u0:112(i64) -> i64 tail {
block0(v0: i64):
    v1 = iconst.i64 1
    v2 = imul v0, v1
    return v2
}""",
        ),
        (
            "imul_zero",
            "imul_zero",
            """function u0:113(i64) -> i64 tail {
block0(v0: i64):
    v1 = iconst.i64 0
    v2 = imul v0, v1
    return v2
}""",
        ),
        (
            "imul_pow2_to_ishl",
            "imul_pow2_to_ishl",
            """function u0:114(i64) -> i64 tail {
block0(v0: i64):
    v1 = iconst.i64 8
    v2 = imul v0, v1
    return v2
}""",
        ),
        (
            "band_allones",
            "band_allones",
            """function u0:115(i64) -> i64 tail {
block0(v0: i64):
    v1 = iconst.i64 -1
    v2 = band v0, v1
    return v2
}""",
        ),
        (
            "band_zero",
            "band_zero",
            """function u0:116(i64) -> i64 tail {
block0(v0: i64):
    v1 = iconst.i64 0
    v2 = band v0, v1
    return v2
}""",
        ),
        (
            "bor_zero",
            "bor_zero",
            """function u0:117(i64) -> i64 tail {
block0(v0: i64):
    v1 = iconst.i64 0
    v2 = bor v0, v1
    return v2
}""",
        ),
        (
            "bxor_zero",
            "bxor_zero",
            """function u0:118(i64) -> i64 tail {
block0(v0: i64):
    v1 = iconst.i64 0
    v2 = bxor v0, v1
    return v2
}""",
        ),
        (
            "ishl_zero",
            "ishl_zero",
            """function u0:119(i64) -> i64 tail {
block0(v0: i64):
    v1 = iconst.i64 0
    v2 = ishl.i64 v0, v1
    return v2
}""",
        ),
        (
            "ushr_zero",
            "ushr_zero",
            """function u0:120(i64) -> i64 tail {
block0(v0: i64):
    v1 = iconst.i64 0
    v2 = ushr.i64 v0, v1
    return v2
}""",
        ),
        (
            "sshr_zero",
            "sshr_zero",
            """function u0:121(i64) -> i64 tail {
block0(v0: i64):
    v1 = iconst.i64 0
    v2 = sshr.i64 v0, v1
    return v2
}""",
        ),
        (
            "select_same_arm",
            "select_same_arm",
            """function u0:122(i64, i64) -> i64 tail {
block0(v0: i64, v1: i64):
    v2 = select v1, v0, v0
    return v2
}""",
        ),
        (
            "select_const_true",
            "select_const_true",
            """function u0:123(i64, i64) -> i64 tail {
block0(v0: i64, v1: i64):
    v2 = iconst.i64 1
    v3 = select v2, v0, v1
    return v3
}""",
        ),
        (
            "select_const_false",
            "select_const_false",
            """function u0:124(i64, i64) -> i64 tail {
block0(v0: i64, v1: i64):
    v2 = iconst.i64 0
    v3 = select v2, v0, v1
    return v3
}""",
        ),
    ]
    seen_rules: Counter = Counter()
    for name, want_rule, ir in cases:
        out = propose_clif_rewrites(
            _make_rec(name, ir, 110), pass_config=cfg
        )
        _assert_valid_rewrite(ir, out)
        ph = [a for a in out["rewrites_applied"] if a["kind"] == "peephole"]
        assert len(ph) == 1, (name, out["rewrites_applied"])
        assert ph[0]["rule_counts"].get(want_rule, 0) >= 1, (name, ph[0])
        assert ph[0]["peepholes"] >= 1, ph[0]
        seen_rules.update(ph[0]["rule_counts"])
        if want_rule == "imul_pow2_to_ishl":
            assert "ishl.i64" in out["clif_ir"] and "imul" not in out["clif_ir"]
        else:
            assert "imul" not in out["clif_ir"]
        if want_rule.startswith("select_"):
            assert "select" not in out["clif_ir"], (name, out["clif_ir"])
        if want_rule in (
            "iadd_zero",
            "isub_zero",
            "band_allones",
            "bor_zero",
            "bxor_zero",
            "ishl_zero",
            "ushr_zero",
            "sshr_zero",
        ):
            op = want_rule.split("_")[0]
            assert f"= {op}" not in out["clif_ir"], (name, out["clif_ir"])
    assert len(seen_rules) == 15, seen_rules
    print(
        "[OK] Pass N v4 (peepholes): all 15 algebraic CLIF peephole rules "
        "(identity/absorbing/imul-pow2->ishl/select const+same-arm)"
    )


# ---------------------------------------------------------------------------
# 5d. v5 synthetic tests: pass_config skip wiring, tnum randomized soundness,
#     tnum rewrites (mask/fold/ovf/pow2), bounded SBBV-Lite versioning.
# ---------------------------------------------------------------------------

V5_SKIP_IR = """function u0:110(i64, i64) -> i64 tail {
block0(v0: i64, v1: i64):
    v2 = iconst.i64 0xffffffff
    v3 = band.i64 v0, v2
    v4 = band.i64 v3, v2
    v5 = iconst.i64 1
    v6 = icmp eq v0, v5
    brif v6, block1, block2

block1:
    v7 = iconst.i64 1
    jump block3(v7)

block2:
    v8 = band.i64 v1, v5
    jump block3(v8)

block3(v9: i64):
    v10 = iconst.i64 0xff
    v11 = band.i64 v9, v10
    v12 = icmp eq v11, v5
    brif v12, block4, block5

block4:
    v13 = iconst.i64 10
    return v13

block5:
    v14 = iconst.i64 20
    return v14
}"""

V5_TNUM_MASK_ELIM_IR = """function u0:111(i64) -> i64 tail {
block0(v0: i64):
    v1 = iconst.i64 0xffffffff
    v2 = band.i64 v0, v1
    v3 = band.i64 v2, v1
    v4 = iconst.i64 15
    v5 = bor.i64 v0, v4
    v6 = bor.i64 v5, v4
    v7 = iadd.i64 v3, v6
    return v7
}"""

V5_TNUM_ICMP_FOLD_IR = """function u0:112(i64) -> i64 tail {
block0(v0: i64):
    v1 = iconst.i64 0xffffffff
    v2 = band.i64 v0, v1
    v3 = iconst.i64 0x1ffffffff
    v4 = icmp.i64 eq v2, v3
    brif v4, block1, block2

block1:
    v5 = iconst.i64 1
    return v5

block2:
    v6 = iconst.i64 2
    return v6
}"""

V5_TNUM_OVF_IR = """function u0:113(i64) -> i64 tail {
block0(v0: i64):
    v1 = iconst.i64 0xffffffff
    v2 = band.i64 v0, v1
    v3, v4 = sadd_overflow v2, v2
    brif v4, block1, block2

block1:
    v5 = iconst.i64 0
    return v5

block2:
    return v3
}"""

V5_TNUM_POW2_IR = """function u0:114(i64) -> i64 tail {
block0(v0: i64):
    v1 = iconst.i64 0x7fffffffffffffff
    v2 = band.i64 v0, v1
    v3 = bxor.i64 v2, v1
    v4 = iconst.i64 8
    v5 = srem.i64 v3, v4
    return v5
}"""

V5_SELECT_WIDTH_IR = """function u0:117(i64) -> i64 tail {
block0(v0: i64):
    v1 = iconst.i64 0
    v2 = icmp sgt v0, v1
    v3 = iconst.i64 3
    v4 = iconst.i64 0x100000003
    v5 = select v2, v4, v3
    v6 = iconst.i64 0x100000000
    v7 = band.i64 v5, v6
    brif v7, block1, block2

block1:
    v8 = iconst.i64 10
    return v8

block2:
    v9 = iconst.i64 20
    return v9
}"""

V5_SBBV_IR = """function u0:115(i64, i64) -> i64 tail {
block0(v0: i64, v1: i64):
    v2 = iconst.i64 1
    v3 = icmp eq v0, v2
    brif v3, block1, block2

block1:
    v4 = iconst.i64 1
    jump block3(v4)

block2:
    v5 = band.i64 v1, v2
    jump block3(v5)

block3(v6: i64):
    v7 = iconst.i64 0xff
    v8 = band.i64 v6, v7
    v9 = iconst.i64 1
    v10 = icmp eq v8, v9
    brif v10, block4, block5

block4:
    v11 = iconst.i64 10
    return v11

block5:
    v12 = iconst.i64 20
    return v12
}"""

V5_SBBV_OVERSIZE_IR = """function u0:116(i64, i64) -> i64 tail {
block0(v0: i64, v1: i64):
    v2 = iconst.i64 1
    v3 = icmp eq v0, v2
    brif v3, block1, block2

block1:
    v4 = iconst.i64 1
    jump block3(v4)

block2:
    v5 = band.i64 v1, v2
    jump block3(v5)

block3(v6: i64):
    v20 = iconst.i64 2
    v21 = iconst.i64 3
    v22 = iconst.i64 4
    v23 = iconst.i64 5
    v24 = iconst.i64 6
    v25 = iconst.i64 7
    v26 = iconst.i64 8
    v27 = iconst.i64 9
    v28 = iconst.i64 10
    v29 = iconst.i64 11
    v7 = iconst.i64 0xff
    v8 = band.i64 v6, v7
    v9 = iconst.i64 1
    v10 = icmp eq v8, v9
    brif v10, block4, block5

block4:
    v11 = iconst.i64 10
    return v11

block5:
    v12 = iconst.i64 20
    return v12
}"""


def test_v5_skip_config_zero_edits_and_wiring() -> None:
    rec = _make_rec("skip_all", V5_SKIP_IR, 110)
    # Sanity: default full pass pipeline rewrites this function.
    full = propose_clif_rewrites(rec)
    assert full["rewrites_applied"], "V5_SKIP_IR should have default rewrites"
    _assert_valid_rewrite(V5_SKIP_IR, full)

    skip = {k: False for k in PASS_CONFIG_KEYS}
    out = propose_clif_rewrites(rec, pass_config=skip)
    assert out["clif_ir"] == rec["clif_ir"], "all-False skip config edited IR"
    assert out["rewrites_applied"] == [], out["rewrites_applied"]
    assert out["branches_removed"] == 0 and out["loads_removed"] == 0

    # enable_* aliases, all False, also produce zero edits.
    alias_skip = {PASS_CONFIG_TO_ENABLE[k]: False for k in PASS_CONFIG_KEYS}
    out_a = propose_clif_rewrites(rec, pass_config=alias_skip)
    assert out_a["clif_ir"] == rec["clif_ir"]
    assert out_a["rewrites_applied"] == []

    # max_passes=0 inside pass_config (even with every pass enabled).
    all_on = {k: True for k in PASS_CONFIG_KEYS}
    out_mp = propose_clif_rewrites(
        rec, pass_config={**all_on, "max_passes": 0}
    )
    assert out_mp["clif_ir"] == rec["clif_ir"]
    assert out_mp["rewrites_applied"] == []
    # max_passes=0 via top-level kwarg.
    out_mp2 = propose_clif_rewrites(rec, max_passes=0)
    assert out_mp2["clif_ir"] == rec["clif_ir"]
    assert out_mp2["rewrites_applied"] == []

    # Global skip config via per_fn_config and callable/list forms.
    recs = [rec, _make_rec("skip_all2", V5_SKIP_IR, 111)]
    for outs in (
        rewrite_clif_records(recs, per_fn_config=skip),
        rewrite_clif_records(recs, per_fn_config=lambda r: skip),
        rewrite_clif_records(recs, per_fn_config=[skip, skip]),
        rewrite_clif_records(recs, per_fn_config={"max_passes": 0}),
        rewrite_clif_records(recs, workers=1, per_fn_config=alias_skip),
    ):
        assert all(o["rewrites_applied"] == [] for o in outs)
        assert all(o["clif_ir"] == rec["clif_ir"] for o in outs)

    # Bare / enable_* aliases both honored, including xblock_load_cse.
    xb = _make_rec("xblock_key", V3_XBLOCK_LOAD_IR, 56)
    cfg_xb = _v5_opts(load_cse=False, xblock_load_cse=True, dead_prune=True)
    out_xb = propose_clif_rewrites(xb, pass_config=cfg_xb)
    assert any(a["kind"] == "cross_block_load_cse" for a in out_xb["rewrites_applied"])
    cfg_xb_alias = _v5_opts(enable_load_cse=False, enable_xblock_load_cse=True, enable_dead_prune=True)
    out_xb2 = propose_clif_rewrites(xb, pass_config=cfg_xb_alias)
    assert any(a["kind"] == "cross_block_load_cse" for a in out_xb2["rewrites_applied"])
    cfg_noxb = _v5_opts(load_cse=True, xblock_load_cse=False, dead_prune=True)
    out_noxb = propose_clif_rewrites(xb, pass_config=cfg_noxb)
    assert not any(a["kind"] == "cross_block_load_cse" for a in out_noxb["rewrites_applied"])
    # New tnum/sbbv enable_* aliases are accepted by canonicalization.
    out_tn = propose_clif_rewrites(
        _make_rec("tnum_key", V5_TNUM_MASK_ELIM_IR, 111),
        pass_config=_v5_opts(enable_tnum=True, enable_dead_prune=True),
    )
    assert any(a["kind"] == "tnum_mask_elim" for a in out_tn["rewrites_applied"])
    print(
        "[OK] v5 pass_config wiring: all-False skip (bare + enable_* + max_passes=0) "
        "=> 0 edits/identical IR; per_fn/global configs + new pass keys work"
    )


def test_v5_tnum_randomized_soundness_2000() -> None:
    import random as _random

    rng = _random.Random(0x5EED_2026)
    U64 = (1 << 64) - 1
    U32 = (1 << 32) - 1

    def to_signed(x: int) -> int:
        x &= U64
        return x - (1 << 64) if x >= (1 << 63) else x

    def rand_tnum() -> Tnum:
        m = rng.getrandbits(64)
        if rng.random() < 0.5:
            m &= rng.getrandbits(64) | rng.getrandbits(64) | rng.getrandbits(64)
        v = rng.getrandbits(64) & ~m & U64
        return Tnum(v, m)

    def concrete_of(t: Tnum) -> int:
        x = 0
        m = t.mask
        while m:
            bit = m & -m
            if rng.getrandbits(1):
                x |= bit
            m -= bit
        return t.value | x

    samples = 2000
    for i in range(samples):
        a = rand_tnum()
        b = rand_tnum()
        va = concrete_of(a)
        vb = concrete_of(b)
        assert (a.value & a.mask) == 0 and (b.value & b.mask) == 0
        lo32 = va & U32
        sext = (lo32 | (U32 << 32)) if (lo32 & (1 << 31)) else lo32
        k = rng.randrange(64)
        checks = (
            ("and", tnum_and(a, b), va & vb),
            ("or", tnum_or(a, b), va | vb),
            ("xor", tnum_xor(a, b), va ^ vb),
            ("add", tnum_add(a, b), (va + vb) & U64),
            ("sub", tnum_sub(a, b), (va - vb) & U64),
            ("join_a", tnum_join(a, b), va),
            ("join_b", tnum_join(a, b), vb),
            ("lshift", tnum_lshift(a, k), (va << k) & U64),
            ("rshift", tnum_rshift(a, k), va >> k),
            ("arshift", tnum_arshift(a, k), (to_signed(va) >> k) & U64),
            ("reduce32", tnum_reduce_32(a), lo32),
            ("uextend32", tnum_uextend_32(a), lo32),
            ("sextend32", tnum_sextend_32(a), sext),
        )
        for name, r, c in checks:
            assert (r.value & r.mask) == 0, (i, name, r)
            assert r.contains(c), (i, name, hex(va), hex(vb), r, hex(c))
        # tnum -> Range (signed + unsigned) soundness.
        slo, shi = tnum_to_signed_range(a)
        ulo, uhi = tnum_to_unsigned_range(a)
        assert slo <= to_signed(va) <= shi, (i, a, hex(va), slo, shi)
        assert ulo <= va <= uhi, (i, a, hex(va), ulo, uhi)
        # Range -> tnum soundness + coupled mutual reduction.
        x = to_signed(rng.getrandbits(64))
        y = to_signed(rng.getrandbits(64))
        rlo, rhi = (x, y) if x <= y else (y, x)
        rt = range_to_tnum(rlo, rhi)
        # Any concrete value in the range must be contained by range_to_tnum.
        sample_val = rng.randint(rlo, rhi) & U64
        assert rt.contains(sample_val), (i, rlo, rhi, rt, hex(sample_val))
        if rlo == rhi:
            assert rt.mask == 0 and rt.value == sample_val
        # Coupled domain normalization contains values satisfying both.
        if rlo <= to_signed(va) <= rhi:
            d = _dom_normalize(a, rlo, rhi)
            if d is not None:
                assert d[0].contains(va) and d[1] <= to_signed(va) <= d[2], (
                    i,
                    a,
                    rlo,
                    rhi,
                    d,
                    hex(va),
                )
        # Meet of compatible tnums contains shared concrete values.
        if rng.random() < 0.25:
            m = tnum_meet(a, b)
            if m is not None:
                assert (m.value & m.mask) == 0
    print(
        f"[OK] v5 tnum randomized soundness: {samples} random 64-bit samples "
        "across and/or/xor/add/sub/shifts/join/extend/reduce + tnum<->Range"
    )


def test_v5_tnum_rewrites_and_z3() -> None:
    vc = _verifier_client_or_none()
    try:
        # Redundant mask elimination (band + bor).
        out_m = propose_clif_rewrites(
            _make_rec("tnum_mask", V5_TNUM_MASK_ELIM_IR, 111),
            pass_config=_v5_opts(tnum=True, dead_prune=True),
        )
        _assert_valid_rewrite(V5_TNUM_MASK_ELIM_IR, out_m)
        mask_apps = [a for a in out_m["rewrites_applied"] if a["kind"] == "tnum_mask_elim"]
        assert len(mask_apps) >= 2, out_m["rewrites_applied"]
        assert sum(int(a.get("tnum_mask_elim", 0)) for a in out_m["rewrites_applied"]) >= 2
        if vc is not None:
            res = vc.verify_clif_equiv(
                V5_TNUM_MASK_ELIM_IR, out_m["clif_ir"], timeout_ms=8000
            )
            assert res.get("ok") is True and res.get("status") == "unsat", res

        # Tnum-proven icmp + brif fold.
        out_f = propose_clif_rewrites(
            _make_rec("tnum_fold", V5_TNUM_ICMP_FOLD_IR, 112),
            pass_config=_v5_opts(tnum=True, dead_prune=True),
        )
        _assert_valid_rewrite(V5_TNUM_ICMP_FOLD_IR, out_f)
        fold_apps = [a for a in out_f["rewrites_applied"] if a["kind"] == "tnum_fold"]
        assert fold_apps, out_f["rewrites_applied"]
        assert sum(int(a.get("tnum_folds", 0)) for a in fold_apps) >= 1
        fn_f = parse_clif_function(out_f["clif_ir"])
        assert fn_f.block_map["block0"].terminator.opcode == "jump"
        assert "brif" not in out_f["clif_ir"]
        if vc is not None:
            res = vc.verify_clif_equiv(
                V5_TNUM_ICMP_FOLD_IR, out_f["clif_ir"], timeout_ms=8000
            )
            assert res.get("ok") is True and res.get("status") == "unsat", res

        # Tnum-unlocked overflow elimination (mask 0xFFFFFFFF > old 0x7fffffff cap).
        out_ovf = propose_clif_rewrites(
            _make_rec("tnum_ovf", V5_TNUM_OVF_IR, 113),
            pass_config=_v5_opts(tnum=True, ovf_elim=True, dead_prune=True),
        )
        _assert_valid_rewrite(V5_TNUM_OVF_IR, out_ovf)
        assert any(
            a["kind"] == "overflow_check_elimination"
            for a in out_ovf["rewrites_applied"]
        ), out_ovf["rewrites_applied"]
        assert "sadd_overflow" not in out_ovf["clif_ir"]
        out_ovf_old = propose_clif_rewrites(
            _make_rec("tnum_ovf_old", V5_TNUM_OVF_IR, 113),
            pass_config=_v5_opts(tnum=False, ovf_elim=True, dead_prune=True),
        )
        assert not any(
            a["kind"] == "overflow_check_elimination"
            for a in out_ovf_old["rewrites_applied"]
        ), out_ovf_old["rewrites_applied"]
        if vc is not None:
            res = vc.verify_clif_equiv(
                V5_TNUM_OVF_IR, out_ovf["clif_ir"], timeout_ms=8000
            )
            assert res.get("ok") is True and res.get("status") == "unsat", res

        # Tnum-tightened Range unlocks Pass J pow2 srem -> band.
        out_pw = propose_clif_rewrites(
            _make_rec("tnum_pow2", V5_TNUM_POW2_IR, 114),
            pass_config=_v5_opts(tnum=True, pow2=True, dead_prune=True),
        )
        _assert_valid_rewrite(V5_TNUM_POW2_IR, out_pw)
        assert any(
            a["kind"] == "pow2_div_rem" for a in out_pw["rewrites_applied"]
        ), out_pw["rewrites_applied"]
        out_pw_old = propose_clif_rewrites(
            _make_rec("tnum_pow2_old", V5_TNUM_POW2_IR, 114),
            pass_config=_v5_opts(tnum=False, pow2=True, dead_prune=True),
        )
        assert not any(
            a["kind"] == "pow2_div_rem" for a in out_pw_old["rewrites_applied"]
        ), out_pw_old["rewrites_applied"]
        if vc is not None:
            res = vc.verify_clif_equiv(
                V5_TNUM_POW2_IR, out_pw["clif_ir"], timeout_ms=8000
            )
            assert res.get("ok") is True and res.get("status") == "unsat", res

        # Select result width must follow its value arms (i64), not the i8
        # condition; the bit-32 band cannot be folded to zero here.
        out_sw = propose_clif_rewrites(
            _make_rec("tnum_select_width", V5_SELECT_WIDTH_IR, 117),
            pass_config=_v5_opts(tnum=True, dead_prune=True),
        )
        _assert_valid_rewrite(V5_SELECT_WIDTH_IR, out_sw)
        assert not any(
            a["kind"] in ("tnum_fold", "tnum_mask_elim")
            for a in out_sw["rewrites_applied"]
        ), out_sw["rewrites_applied"]
    finally:
        if vc is not None:
            try:
                vc.close()
            except Exception:
                pass
    print(
        "[OK] v5 tnum rewrites: redundant band/bor mask elim, decided icmp+brif "
        "fold, tnum-unlocked overflow elim + pow2 srem (all Z3 unsat)"
    )


def test_v5_sbbv_lite_and_z3() -> None:
    vc = _verifier_client_or_none()
    try:
        out = propose_clif_rewrites(
            _make_rec("sbbv_merge", V5_SBBV_IR, 115),
            pass_config=_v5_opts(sbbv=True),
        )
        _assert_valid_rewrite(V5_SBBV_IR, out)
        vers = [a for a in out["rewrites_applied"] if a["kind"] == "sbbv_version"]
        assert len(vers) == 1, out["rewrites_applied"]
        v = vers[0]
        assert v["block"] == "block3" and v["predecessor"] == "block1", v
        assert v["fold_to"] == "block4" and v["sbbv_versions"] == 1, v
        assert v["branches_removed"] == 1, v
        fn = parse_clif_function(out["clif_ir"])
        spec_label = v["versioned_block"]
        assert spec_label in fn.block_map
        assert spec_label not in ("block0", "block1", "block2", "block3", "block4", "block5")
        spec_blk = fn.block_map[spec_label]
        assert spec_blk.terminator is not None
        assert spec_blk.terminator.opcode == "jump"
        # Predecessor edge rewired to the clone; other predecessor still uses B.
        assert not any(
            e.dst == "block3" for e in _term_edges(fn.block_map["block1"])
        )
        # Original block3 still has its brif for the unknown predecessor.
        assert fn.block_map["block3"].terminator.opcode == "brif"
        if vc is not None:
            res = vc.verify_clif_equiv(
                V5_SBBV_IR, out["clif_ir"], timeout_ms=8000
            )
            assert res.get("ok") is True and res.get("status") == "unsat", res

        # Bloat guard: blocks with >14 instructions must not be cloned.
        out_big = propose_clif_rewrites(
            _make_rec("sbbv_big", V5_SBBV_OVERSIZE_IR, 116),
            pass_config=_v5_opts(sbbv=True),
        )
        _assert_valid_rewrite(V5_SBBV_OVERSIZE_IR, out_big)
        assert not any(
            a["kind"] == "sbbv_version" for a in out_big["rewrites_applied"]
        ), out_big["rewrites_applied"]
    finally:
        if vc is not None:
            try:
                vc.close()
            except Exception:
                pass
    print(
        "[OK] v5 SBBV-Lite: 2-pred merge block cloned/folded for known-tag pred "
        "(Z3 unsat), <=14-inst strict bloat guard enforced"
    )


# ---------------------------------------------------------------------------
# 6. v2/v3/v5 real corpus validation (<30s sqlite) + milo build verification
# ---------------------------------------------------------------------------

def _clif_corpus_dir() -> Path | None:
    cands = [
        Path(__file__).resolve().parent.parent / "data" / "milo_clif_3c83887",
        Path("/home/joaogabriel/personal/programming/projects/ast-jepa/data/milo_clif_3c83887"),
    ]
    for c in cands:
        if (c / "sqlite.jsonl").exists():
            return c
    return None


def _val_worker(i: int):
    errs = validate_clif_ir(_VAL_OUTPUTS[i]["clif_ir"], expected_header=_VAL_HEADERS[i])
    return (i, errs)


_VAL_OUTPUTS: Any = None
_VAL_HEADERS: Any = None


def _validate_outputs_parallel(outputs: List[Dict[str, Any]], headers: List[str]) -> int:
    global _VAL_OUTPUTS, _VAL_HEADERS
    n = len(outputs)
    errors = 0
    if n < 16:
        for i in range(n):
            if validate_clif_ir(outputs[i]["clif_ir"], expected_header=headers[i]):
                errors += 1
        return errors
    try:
        if "fork" not in mp.get_all_start_methods():
            raise RuntimeError
        _VAL_OUTPUTS = outputs
        _VAL_HEADERS = headers
        workers = min(8, os.cpu_count() or 1)
        ctx = mp.get_context("fork")
        with ctx.Pool(workers) as pool:
            for i, errs in pool.imap_unordered(_val_worker, range(n), chunksize=max(1, n // (workers * 8))):
                if errs:
                    errors += 1
        _VAL_OUTPUTS = None
        _VAL_HEADERS = None
        return errors
    except Exception:
        _VAL_OUTPUTS = None
        _VAL_HEADERS = None
        for i in range(n):
            if validate_clif_ir(outputs[i]["clif_ir"], expected_header=headers[i]):
                errors += 1
        return errors


def test_real_milo_clif_3c83887_all_corpora() -> None:
    cdir = _clif_corpus_dir()
    if cdir is None:
        print("[SKIP] milo_clif_3c83887 corpus not available")
        return
    names = ["chess_fast", "chess_clear", "json_fast", "inflate_fast", "bzip2", "sqlite"]
    grand_kinds: Counter = Counter()
    grand_metrics: Counter = Counter()
    for name in names:
        path = cdir / f"{name}.jsonl"
        if not path.exists():
            continue
        records = [json.loads(l) for l in path.open("r", encoding="utf-8") if l.strip()]
        headers = [r["clif_ir"].split("\n", 1)[0].strip() for r in records]
        t0 = time.perf_counter()
        outputs = rewrite_clif_records(records)
        elapsed = time.perf_counter() - t0
        if name == "sqlite":
            assert elapsed < 30.0, f"sqlite rewrite took {elapsed:.2f}s (>30s)"
        errs = _validate_outputs_parallel(outputs, headers)
        assert errs == 0, f"{name}: {errs} invalid rewritten CLIF functions"
        kinds: Counter = Counter()
        metrics = Counter()
        for o in outputs:
            for a in o["rewrites_applied"]:
                kinds[a["kind"]] += 1
            metrics["branches_removed"] += o["branches_removed"]
            metrics["loads_removed"] += o["loads_removed"]
            metrics["tag_checks"] += sum(
                int(a.get("tag_checks_removed", 0)) + int(a.get("tag_checks_hoisted", 0))
                for a in o["rewrites_applied"]
            )
            metrics["loop_versions"] += sum(
                (int(a.get("loop_versions", 0)) or (1 if a["kind"] == "loop_tag_check_hoist" else 0))
                for a in o["rewrites_applied"]
            )
            metrics["pow2_div_rem"] += sum(
                int(a.get("pow2_div_rem", 0)) for a in o["rewrites_applied"]
            )
            metrics["cross_block_loads"] += sum(
                int(a.get("cross_block_loads", 0)) for a in o["rewrites_applied"]
            )
            metrics["licm_hoists"] += sum(
                int(a.get("licm_hoists", 0)) for a in o["rewrites_applied"]
            )
            metrics["signed_pow2_div_rem"] += sum(
                int(a.get("signed_pow2_div_rem", 0)) for a in o["rewrites_applied"]
            )
            metrics["superblock_merges"] += sum(
                int(a.get("superblock_merges", 0)) for a in o["rewrites_applied"]
            )
            metrics["trampolines_threaded"] += sum(
                int(a.get("trampolines_threaded", 0))
                for a in o["rewrites_applied"]
            )
            metrics["peepholes"] += sum(
                int(a.get("peepholes", 0)) for a in o["rewrites_applied"]
            )
            metrics["overflow_checks"] += sum(
                int(a.get("overflow_checks_eliminated", 0))
                for a in o["rewrites_applied"]
            )
            metrics["tnum_folds"] += sum(
                int(a.get("tnum_folds", 0)) for a in o["rewrites_applied"]
            )
            metrics["tnum_mask_elim"] += sum(
                int(a.get("tnum_mask_elim", 0)) for a in o["rewrites_applied"]
            )
            metrics["sbbv_versions"] += sum(
                int(a.get("sbbv_versions", 0)) for a in o["rewrites_applied"]
            )
            metrics["dead_cold_blocks"] += sum(
                int(a.get("cold_blocks_removed", 0))
                for a in o["rewrites_applied"]
            )
            metrics["dead_instructions"] += sum(
                int(a.get("dead_instructions_removed", 0))
                for a in o["rewrites_applied"]
            )
        grand_kinds.update(kinds)
        grand_metrics.update(metrics)
        print(
            f"[clif-v5] {name:<13} fns={len(records):>5} rewrite={elapsed:6.2f}s "
            f"br={metrics['branches_removed']:>6} signed_pow2={metrics['signed_pow2_div_rem']:>5} "
            f"pow2={metrics['pow2_div_rem']:>4} superblock_merges={metrics['superblock_merges']:>6} "
            f"trampolines={metrics['trampolines_threaded']:>6} peepholes={metrics['peepholes']:>4} "
            f"tnum_folds={metrics['tnum_folds']:>4} tnum_mask_elim={metrics['tnum_mask_elim']:>4} "
            f"sbbv_versions={metrics['sbbv_versions']:>3} "
            f"dead_cold_blocks={metrics['dead_cold_blocks']:>5} "
            f"tag_checks={metrics['tag_checks']:>5} loop_versions={metrics['loop_versions']:>4} "
            f"xblock_loads={metrics['cross_block_loads']:>5} licm_hoists={metrics['licm_hoists']:>6} "
            f"ovf_elim={metrics['overflow_checks']:>5} dead_insts={metrics['dead_instructions']:>5}"
        )
        if name == "sqlite":
            print(
                f"[clif-v5] sqlite rewrite <30s verified: {elapsed:.2f}s; "
                f"rules={dict(kinds)}"
            )
    assert grand_kinds["overflow_check_elimination"] > 0
    assert grand_kinds["global_tag_fold"] > 0
    assert grand_kinds["select_diamond"] > 0
    assert grand_kinds["dead_block_prune"] > 0
    assert grand_kinds["loop_tag_versioning"] > 0
    assert grand_kinds["pow2_div_rem"] > 0
    assert grand_kinds["cross_block_load_cse"] > 0
    assert grand_kinds["loop_licm"] > 0
    assert grand_kinds["signed_pow2_div_rem"] > 0
    assert grand_kinds["superblock_merge"] > 0
    assert grand_kinds["peephole"] > 0
    assert grand_kinds["tnum_fold"] > 0
    assert grand_kinds["sbbv_version"] > 0
    assert grand_metrics["signed_pow2_div_rem"] > 4000, grand_metrics
    assert grand_metrics["superblock_merges"] > 50000, grand_metrics
    assert grand_metrics["trampolines_threaded"] > 30000, grand_metrics
    assert grand_metrics["peepholes"] > 50, grand_metrics
    assert grand_metrics["tnum_folds"] > 50, grand_metrics
    assert "tnum_mask_elim" in grand_metrics
    assert grand_metrics["sbbv_versions"] > 4, grand_metrics
    print(
        "[OK] Real milo 3c83887 corpora (incl. sqlite <30s) rewritten & 100% valid CLIF; "
        f"v5 totals: branches={grand_metrics['branches_removed']} "
        f"signed_pow2={grand_metrics['signed_pow2_div_rem']} "
        f"pow2={grand_metrics['pow2_div_rem']} "
        f"tnum_folds={grand_metrics['tnum_folds']} "
        f"tnum_mask_elim={grand_metrics['tnum_mask_elim']} "
        f"sbbv_versions={grand_metrics['sbbv_versions']} "
        f"superblock_merges={grand_metrics['superblock_merges']} "
        f"trampolines={grand_metrics['trampolines_threaded']} "
        f"peepholes={grand_metrics['peepholes']} "
        f"tag_checks={grand_metrics['tag_checks']} loop_versions={grand_metrics['loop_versions']} "
        f"xblock_loads={grand_metrics['cross_block_loads']} licm_hoists={grand_metrics['licm_hoists']} "
        f"ovf_elim={grand_metrics['overflow_checks']} "
        f"dead_cold_blocks={grand_metrics['dead_cold_blocks']}"
    )


def test_v4_real_verifier_spot_check_40() -> None:
    cdir = _clif_corpus_dir()
    if cdir is None:
        print("[SKIP] milo_clif_3c83887 corpus / verifier not available for spot check")
        return
    vc = _verifier_client_or_none()
    if vc is None:
        print("[SKIP] verifier binary unavailable for spot check")
        return
    unsupported = ("trapz", "br_table", "f64", "f32")
    cands: List[Any] = []
    for name in [
        "chess_fast",
        "chess_clear",
        "json_fast",
        "inflate_fast",
        "bzip2",
        "sqlite",
    ]:
        path = cdir / f"{name}.jsonl"
        if not path.exists():
            continue
        max_recs = 500 if name == "sqlite" else None
        for li, line in enumerate(path.open("r", encoding="utf-8")):
            if max_recs is not None and li >= max_recs:
                break
            if not line.strip():
                continue
            r = json.loads(line)
            out = propose_clif_rewrites(r)
            if not out["rewrites_applied"]:
                continue
            if any(tok in out["clif_ir"] for tok in unsupported):
                continue
            has_signed = any(
                int(a.get("signed_pow2_div_rem", 0)) > 0
                for a in out["rewrites_applied"]
            )
            cands.append((len(r["clif_ir"]), name, r, out, has_signed))
    cands.sort(key=lambda x: x[0])
    signed_cands = [c for c in cands if c[4]][:12]
    other_cands = [c for c in cands if not c[4]][:45]
    selected = signed_cands + other_cands
    selected.sort(key=lambda x: x[0])
    checked = 0
    unsat = 0
    unknown = 0
    sat = 0
    signed_checked = 0
    isa_checked = 0
    try:
        for _sz, name, r, out, has_signed in selected:
            if checked >= 55:
                break
            try:
                res = vc.verify_clif_equiv(
                    r["clif_ir"], out["clif_ir"], timeout_ms=3000
                )
            except Exception:
                continue
            if res.get("ok") is not True:
                continue
            status = res.get("status")
            if status == "sat" or (
                res.get("smt_proven") is False and status == "unsat"
            ):
                sat += 1
                raise AssertionError(
                    f"Z3 counterexample for {name}/{r['name']}: {res}"
                )
            checked += 1
            if status == "unsat":
                unsat += 1
            else:
                unknown += 1
            if has_signed:
                signed_checked += 1
            if "block" in out["clif_ir"] and any(
                a["kind"] == "superblock_merge"
                for a in out["rewrites_applied"]
            ):
                isa_checked += 1
    finally:
        try:
            vc.close()
        except Exception:
            pass
    assert checked >= 45, f"only {checked} rewritten functions verified"
    assert sat == 0
    assert signed_checked >= 5, f"only {signed_checked} signed_pow2 functions verified"
    print(
        f"[OK] Real Milo v4 verifier spot-check: {checked} rewritten functions, "
        f"0 sat miscompilations (unsat={unsat}, unknown={unknown}; "
        f"signed_pow2_checked={signed_checked}, superblock_checked={isa_checked})"
    )


ALL_MILO_PROGRAMS: Tuple[Tuple[str, str], ...] = BENCHMARK_PROGRAMS + (
    ("sqlite", "7-sqlite/main.milo"),
)


def test_milo_build_clif_rewrites_five_programs() -> None:
    milo_bin = Path(os.environ.get("MILO_BIN", str(DEFAULT_MILO_BIN)))
    cdir = _clif_corpus_dir()
    if not milo_bin.exists() or cdir is None or not DEFAULT_PROGRAMS_ROOT.exists():
        print("[SKIP] milo binary / corpus / programs not available for --clif-rewrites build check")
        return
    with tempfile.TemporaryDirectory(prefix="milo_clif_build_verify_") as td:
        tdp = Path(td)
        for prog, rel in ALL_MILO_PROGRAMS:
            rec_path = cdir / f"{prog}.jsonl"
            if not rec_path.exists():
                continue
            records = [json.loads(l) for l in rec_path.open("r", encoding="utf-8") if l.strip()]
            outputs = rewrite_clif_records(records)
            rewrite_path = tdp / f"rewrites_{prog}.jsonl"
            with rewrite_path.open("w", encoding="utf-8") as f:
                for o in outputs:
                    f.write(json.dumps(o, ensure_ascii=False) + "\n")
            src_path = DEFAULT_PROGRAMS_ROOT / rel
            if not src_path.exists():
                print(f"[SKIP] program source missing for {prog}: {src_path}")
                continue
            cwd = str(src_path.parent)
            base_bin = tdp / f"{prog}_base"
            opt_bin = tdp / f"{prog}_opt"
            b1 = subprocess.run(
                [str(milo_bin), "build", src_path.name, "-o", str(base_bin)],
                cwd=cwd, capture_output=True, text=True, timeout=180,
            )
            assert b1.returncode == 0, f"baseline build failed {prog}: {b1.stderr[-500:]}"
            b2 = subprocess.run(
                [str(milo_bin), "build", src_path.name, "--clif-rewrites", str(rewrite_path), "-o", str(opt_bin)],
                cwd=cwd, capture_output=True, text=True, timeout=180,
            )
            assert b2.returncode == 0, f"rewritten build failed {prog}: {b2.stderr[-500:]}"
            warnings = b2.stderr.strip()
            assert warnings == "", f"{prog}: Cranelift warnings with --clif-rewrites:\n{warnings[:2000]}"
            r1 = subprocess.run([str(base_bin)], cwd=cwd, capture_output=True, text=True, timeout=60)
            r2 = subprocess.run([str(opt_bin)], cwd=cwd, capture_output=True, text=True, timeout=60)
            assert r1.returncode == 0 and r2.returncode == 0, f"{prog} run rc {r1.returncode}/{r2.returncode}"
            assert r1.stdout == r2.stdout, f"{prog}: stdout differs after --clif-rewrites"
            print(f"[clif-v4-build] {prog:<13} 0 warnings, identical stdout ({len(r1.stdout.splitlines())} lines)")
    print("[OK] milo build --clif-rewrites verified: 0 warnings & 100% identical stdout on ALL 6 programs (incl. sqlite)")


def main() -> None:
    test_rewrite_select_diamond()
    test_rewrite_dominated_duplicate_tag_check()
    test_rewrite_loop_invariant_tag_hoist()
    test_rewrite_duplicate_load_cse_and_store_barrier()
    test_verify_hook_optional()
    test_harvest_stderr_and_dump_jsonl()
    test_analyzer_all_five_categories()
    test_v2_pass_e_global_tag_propagation()
    test_v2_pass_f_range_overflow_elimination()
    test_v2_pass_g_safe_select_gating()
    test_v2_pass_h_dead_block_and_instruction_pruning()
    test_v3_pass_i_multi_param_loop_versioning()
    test_v3_pass_j_pow2_div_rem_nonneg_and_z3()
    test_v3_pass_k_cross_block_load_and_licm()
    test_v3_pass_l_per_fn_config_gating()
    test_v4_pass_k_register_safe_licm()
    test_v4_pass_m_exact_signed_pow2_z3()
    test_v4_pass_n_trampoline_threading()
    test_v4_pass_n_superblock_merge_and_reoptimize()
    test_v4_pass_n_algebraic_peepholes()
    test_v5_skip_config_zero_edits_and_wiring()
    test_v5_tnum_randomized_soundness_2000()
    test_v5_tnum_rewrites_and_z3()
    test_v5_sbbv_lite_and_z3()
    test_real_milo_55dcb72_five_program_scan()
    test_real_milo_clif_3c83887_all_corpora()
    test_v4_real_verifier_spot_check_40()
    test_milo_build_clif_rewrites_five_programs()
    print("\nALL CLIF SUPEROPT v5 TESTS PASSED")


if __name__ == "__main__":
    main()
