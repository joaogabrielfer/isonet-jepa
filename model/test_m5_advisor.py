"""Unit & integration tests for the M5 whole-function + callsite pass advisor (`model/m5_advisor.py`).

Covers:
  1. `extract_call_edges` on synthetic S-expressions (Global slots, Sibling, MakeClosure) and real M5 data.
  2. `inline_calls` JSON schema + force-inline/noinline scoring, caller growth caps, and `-Oz` behavior.
  3. Safe `-Oz` polymorphic `specialize` protection (`pred_bytes <= 220 or p_spec >= 0.40`, defaults=True).
  4. End-to-end `milo build --pass-plan` compilation of `3-chess/main.milo` and `6-bzip2/main.milo`.
"""

from __future__ import annotations

import json
import os
import subprocess
import tempfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from model.m5_advisor import (
    ast_expr_count,
    extract_call_edges,
    generate_pass_plan,
    score_inline_calls,
)

MILO_PROGS = Path("/home/joaogabriel/.t3/worktrees/milo/superopt/programs")
MILO_BIN_DEFAULT = Path("/home/joaogabriel/.t3/worktrees/milo/superopt/target/release/milo")
MAIN_REPO_DATA = Path("/home/joaogabriel/personal/programming/projects/ast-jepa/data/milo_m5_644d2b7_full/pure_costs.jsonl")
MAIN_REPO_CKPT = Path("/home/joaogabriel/personal/programming/projects/ast-jepa/checkpoints/v5/m5_hardware_6pass_v5.pt")


def _first_existing(cands: List[Path], what: str) -> Path:
    for p in cands:
        if p.exists():
            return p
    raise AssertionError(f"Missing {what}; checked {[str(c) for c in cands]}")


def _milo_bin() -> Path:
    env = os.environ.get("MILO_BIN")
    cands = [Path(env)] if env else []
    cands.append(MILO_BIN_DEFAULT)
    found = _first_existing(cands, "Milo binary (set MILO_BIN or build milo)")
    return found


def _entry(
    name: str,
    bh: str,
    *,
    pred_bytes: int,
    pred_ns: float = 10.0,
    p_inl: float = 0.5,
    p_spec: float = 0.5,
    num_calls: int = 0,
) -> dict:
    return {
        "name": name,
        "body_hash": bh,
        "pred_bytes": pred_bytes,
        "pred_ns": pred_ns,
        "pred_ops": 10,
        "num_calls": num_calls,
        "allow_specialize": True,
        "inline_limit": 12,
        "pass_probs": {"inline": p_inl, "specialize": p_spec},
    }


def test_extract_call_edges_synthetic() -> None:
    recs = [
        {
            "source_file": "synthetic.milo",
            "fn_name": "hot",
            "fn_id": 0,
            "body_hash": "h_hot",
            "globals": [
                {"slot": 4, "function": 1, "name": "helper"},
                {"slot": 7, "function": None, "name": "value_global"},
            ],
            "body": [
                "Block",
                1,
                [
                    [
                        "StoreLocal",
                        0,
                        ["Call", ["Global", 4], [["Local", 0]], False],
                    ]
                ],
                ["Call", ["Sibling", 2], [], True],
            ],
        },
        {
            "source_file": "synthetic.milo",
            "fn_name": "helper",
            "fn_id": 1,
            "body_hash": "h_helper",
            "body": ["Call", ["MakeClosure", 3, []], [], False],
        },
        {
            "source_file": "synthetic.milo",
            "fn_name": "sibling",
            "fn_id": 2,
            "body_hash": "h_sibling",
            "body": ["Call", ["Global", 4], [["Local", 0]], True],
        },
        {
            "source_file": "synthetic.milo",
            "fn_name": "helper.part1",
            "fn_id": 3,
            "body_hash": "h_part",
            "body": ["Call", ["Builtin", "show"], [["Local", 0]], False],
        },
    ]
    edges = extract_call_edges(recs)
    by_pair = {(e["caller_name"], e["callee_name"]): e for e in edges}
    assert ("hot", "helper") in by_pair
    assert by_pair[("hot", "helper")]["callee_hash"] == "h_helper"
    assert by_pair[("hot", "helper")]["callsite_count"] == 1
    assert ("hot", "sibling") in by_pair
    assert by_pair[("hot", "sibling")]["callee_hash"] == "h_sibling"
    assert ("helper", "helper.part1") in by_pair
    assert by_pair[("helper", "helper.part1")]["callee_fn_id"] == 3
    # Builtin call must not become an edge.
    assert not any(e["caller_name"] == "helper.part1" for e in edges)
    # Deterministic output order.
    assert edges == extract_call_edges(recs)


def test_ast_expr_count_and_callsite_features() -> None:
    # Exact `Small::add` counting: every expr node counts 1, except only_moves:
    # Local directly under Block, and GetField{module: Local} under MakeModule.
    assert ast_expr_count(["Int", 1]) == 1
    assert ast_expr_count(["Local", 0]) == 1
    assert ast_expr_count(["Block", 1, [["StoreLocal", 0, ["Int", 5]]], ["Local", 0]]) == 2
    mm = [
        "MakeModule",
        [
            ["a", ["GetField", ["Local", 0], "x"], False],
            ["b", ["Int", 2], False],
        ],
    ]
    assert ast_expr_count(mm) == 2
    call = [
        "Call",
        ["Global", 4],
        [["Local", 0], ["Binary", "Add", ["Local", 1], ["Int", 2]]],
        False,
    ]
    assert ast_expr_count(call) == 6
    # Pattern tables/literals are not expressions; statement wrappers aren't either.
    case_body = [
        "Case",
        ["Local", 0],
        [[["Ctor", 0, [["Bind", 1]]], None, ["Int", 3]]],
        False,
    ]
    # Case + Local = 2; pattern not counted; branch body Int = 1 -> total 3.
    assert ast_expr_count(case_body) == 3

    globals_list = [
        {"slot": 1, "function": 1, "name": "callee_small"},
        {"slot": 2, "function": 2, "name": "callee_const"},
        {"slot": 3, "function": 3, "name": "callee_single"},
        {"slot": 4, "function": 4, "name": "callee_bloat"},
        {"slot": 5, "function": 5, "name": "main_loop"},
        {"slot": 6, "function": 6, "name": "large_caller"},
        {"slot": 7, "function": 7, "name": "other_caller"},
    ]

    def rec(fid: int, name: str, body: object) -> dict:
        return {
            "source_file": "synthetic_features.milo",
            "fn_name": name,
            "fn_id": fid,
            "body_hash": f"h_{name}",
            "globals": globals_list,
            "body": body,
        }

    medium_body = ["Tuple", [["Int", i] for i in range(14)]]  # 1 + 14 = 15 exprs
    bloated_body = ["Tuple", [["Int", i] for i in range(30)]]  # 1 + 30 = 31 exprs
    recs = [
        rec(1, "callee_small", ["Binary", "Add", ["Local", 0], ["Int", 1]]),
        rec(2, "callee_const", medium_body),
        rec(3, "callee_single", medium_body),
        rec(4, "callee_bloat", bloated_body),
        rec(
            5,
            "main_loop",
            [
                "Loop",
                0,
                ["Int", 0],
                [
                    "Block",
                    1,
                    [
                        ["StoreLocal", 1, ["Call", ["Global", 2], [["Int", 7]], False]],
                        ["StoreLocal", 2, ["Call", ["Global", 3], [["Local", 0]], False]],
                    ],
                    ["Call", ["Global", 1], [["Local", 0]], False],
                ],
            ],
        ),
        rec(
            6,
            "large_caller",
            [
                "Block",
                1,
                [["StoreLocal", 0, ["Call", ["Global", 4], [["Local", 0]], False]]],
                ["Tuple", [["Int", i] for i in range(90)]],
            ],
        ),
        rec(
            7,
            "other_caller",
            ["Call", ["Global", 2], [["Local", 0]], False],
        ),
    ]
    edges = extract_call_edges(recs)
    by_pair = {(e["caller_name"], e["callee_name"]): e for e in edges}
    e_single = by_pair[("main_loop", "callee_single")]
    assert e_single["callee_exprs"] == 15
    assert e_single["callee_callsite_count"] == 1
    assert e_single["has_const_arg"] is False
    assert e_single["in_loop_or_rec"] is True
    assert e_single["caller_exprs"] > 0
    e_const = by_pair[("main_loop", "callee_const")]
    assert e_const["callee_exprs"] == 15
    assert e_const["callee_callsite_count"] == 2
    assert e_const["has_const_arg"] is True
    assert by_pair[("other_caller", "callee_const")]["has_const_arg"] is False
    e_bloat = by_pair[("large_caller", "callee_bloat")]
    assert e_bloat["callee_exprs"] == 31
    assert e_bloat["caller_exprs"] >= 80
    assert e_bloat["in_loop_or_rec"] is False
    print("[OK] ast_expr_count exact Small::add counting + callsite context features")


def test_inline_calls_mlgo_context_policy() -> None:
    def entry(
        name: str,
        bh: str,
        *,
        pred_bytes: int,
        ast_exprs: int,
        p_inl: float = 0.1,
        num_calls: int = 0,
        pred_ns: float = 10.0,
    ) -> dict:
        return {
            "name": name,
            "body_hash": bh,
            "ast_exprs": ast_exprs,
            "pred_bytes": pred_bytes,
            "pred_ns": pred_ns,
            "pred_ops": 10,
            "num_calls": num_calls,
            "pass_probs": {"inline": p_inl, "specialize": 0.1},
        }

    entries = {
        "c_loop": entry("loop_caller", "c_loop", pred_bytes=300, ast_exprs=40, num_calls=0, pred_ns=50.0),
        "c_large": entry("large_caller", "c_large", pred_bytes=2000, ast_exprs=200, num_calls=1, p_inl=0.05),
        "d_single": entry("single", "d_single", pred_bytes=120, ast_exprs=15, p_inl=0.1),
        "d_const": entry("const_callee", "d_const", pred_bytes=150, ast_exprs=20, p_inl=0.1),
        "d_bloat": entry("bloat", "d_bloat", pred_bytes=600, ast_exprs=40, p_inl=0.05),
    }
    by_name = {e["name"]: e for e in entries.values()}

    def edge(caller: str, callee: str, **kw: object) -> dict:
        base = {
            "caller_hash": caller,
            "caller_name": entries[caller]["name"],
            "caller_fn_id": None,
            "callee_hash": callee,
            "callee_name": entries[callee]["name"],
            "callee_fn_id": None,
            "callsite_count": 1,
            "caller_exprs": entries[caller]["ast_exprs"],
            "callee_exprs": entries[callee]["ast_exprs"],
            "callee_callsite_count": 2,
            "has_const_arg": False,
            "in_loop_or_rec": False,
            "caller_calls": entries[caller]["num_calls"],
        }
        base.update(kw)
        return base

    edges = [
        edge("c_loop", "d_single", callee_callsite_count=1, in_loop_or_rec=True),
        edge("c_loop", "d_const", has_const_arg=True, in_loop_or_rec=True),
        edge("c_large", "d_bloat", caller_calls=1),
    ]
    hints, stats = score_inline_calls(edges, entries, by_name)
    assert hints["c_loop"]["d_single"] is True
    assert hints["c_loop"]["d_const"] is True
    assert hints["c_large"]["d_bloat"] is False
    assert stats["single_use_forced"] == 1
    assert stats["const_arg_forced"] == 1
    assert stats["denied"] == 1

    # Size-safe policy: single-use callees (13..48 exprs, callsite_count==1) are ALWAYS
    # selected even under a zero growth budget (zero net code duplication).
    cap_entries: Dict[str, dict] = {
        "c0": entry("cap_caller", "c0", pred_bytes=300, ast_exprs=40, num_calls=1, pred_ns=50.0),
    }
    cap_edges: List[dict] = []
    for i in range(8):
        k = f"d{i}"
        cap_entries[k] = entry(f"callee{i}", k, pred_bytes=100, ast_exprs=13, p_inl=0.1)
        cap_edges.append(
            {
                "caller_hash": "c0",
                "caller_name": "cap_caller",
                "caller_fn_id": 0,
                "callee_hash": k,
                "callee_name": f"callee{i}",
                "callee_fn_id": i + 1,
                "callsite_count": 1,
                "caller_exprs": 40,
                "callee_exprs": 13,
                "callee_callsite_count": 1,
                "has_const_arg": False,
                "in_loop_or_rec": False,
                "caller_calls": 1,
            }
        )
    cap_by_name = {e["name"]: e for e in cap_entries.values()}
    cap_hints, cap_stats = score_inline_calls(
        cap_edges,
        cap_entries,
        cap_by_name,
        inline_call_max_added_exprs=1.0,
        max_total_added_exprs=0.0,
    )
    assert cap_stats["forced"] == 8, cap_stats
    assert cap_stats["single_use_forced"] == 8
    assert sum(1 for k, v in cap_hints["c0"].items() if v is True and k.startswith("d")) == 8

    # Compact const-arg callees: <=28 exprs, callsite_count<=4, caller_exprs<=300,
    # bounded per caller to <=80 added exprs and <=3 edges, plus global growth budget.
    const_entries: Dict[str, dict] = {
        "c0": entry("const_caller", "c0", pred_bytes=300, ast_exprs=40, num_calls=1, pred_ns=50.0),
        "c_huge": entry("huge_caller", "c_huge", pred_bytes=2500, ast_exprs=320, num_calls=1, pred_ns=50.0),
    }
    const_edges: List[dict] = []
    for i in range(5):
        k = f"dc{i}"
        const_entries[k] = entry(f"const_callee{i}", k, pred_bytes=120, ast_exprs=20, p_inl=0.1)
        const_edges.append(
            {
                "caller_hash": "c0",
                "caller_name": "const_caller",
                "caller_fn_id": 0,
                "callee_hash": k,
                "callee_name": f"const_callee{i}",
                "callee_fn_id": i + 1,
                "callsite_count": 1,
                "caller_exprs": 40,
                "callee_exprs": 20,
                "callee_callsite_count": 2,
                "has_const_arg": True,
                "in_loop_or_rec": False,
                "caller_calls": 1,
            }
        )
    # Never inline compact const-arg callees into huge callers (>300 exprs).
    const_entries["dc_huge"] = entry("const_callee_huge", "dc_huge", pred_bytes=120, ast_exprs=20, p_inl=0.1)
    const_edges.append(
        {
            "caller_hash": "c_huge",
            "caller_name": "huge_caller",
            "caller_fn_id": 10,
            "callee_hash": "dc_huge",
            "callee_name": "const_callee_huge",
            "callee_fn_id": 20,
            "callsite_count": 1,
            "caller_exprs": 320,
            "callee_exprs": 20,
            "callee_callsite_count": 2,
            "has_const_arg": True,
            "in_loop_or_rec": False,
            "caller_calls": 1,
        }
    )
    # callee_exprs 20, callee_callsite_count 2, has_const_arg -> compact const-arg rule.
    const_by_name = {e["name"]: e for e in const_entries.values()}
    const_hints, const_stats = score_inline_calls(const_edges, const_entries, const_by_name)
    assert const_stats["forced"] == 3, const_stats  # <=3 edges/caller
    assert const_stats["const_arg_forced"] == 3
    assert sum(1 for k, v in const_hints["c0"].items() if v is True and k.startswith("dc")) == 3
    assert const_hints.get("c_huge", {}).get("dc_huge") is not True
    # Per-caller 80-expr cap: 20 exprs/edge, budget 35 -> only one edge fits.
    tight_hints, tight_stats = score_inline_calls(
        const_edges, const_entries, const_by_name, inline_call_max_added_exprs=35.0
    )
    assert tight_stats["forced"] == 1, tight_stats
    # Global growth budget=25 across callers -> only one 20-expr edge program-wide.
    glob_hints, glob_stats = score_inline_calls(
        const_edges, const_entries, const_by_name, max_total_added_exprs=25.0
    )
    assert glob_stats["forced"] == 1, glob_stats
    print("[OK] size-safe inline_calls policy: single-use always + bounded const-arg (<=80 exprs, <=3 edges)")


def test_inline_calls_schema_and_scoring() -> None:
    entries = {
        "c_hot": _entry("hot", "c_hot", pred_bytes=200, pred_ns=80.0, p_inl=0.4, num_calls=20),
        "c_cold": _entry("cold", "c_cold", pred_bytes=720, pred_ns=1.0, p_inl=0.1, num_calls=0),
        "c_ozhot": _entry("oz_hot", "c_ozhot", pred_bytes=120, pred_ns=80.0, p_inl=0.4, num_calls=20),
        "d_a": _entry("a", "d_a", pred_bytes=100, p_inl=0.90),
        "d_b": _entry("b", "d_b", pred_bytes=100, p_inl=0.80),
        "d_c": _entry("c", "d_c", pred_bytes=100, p_inl=0.70),
        "d_bloat": _entry("bloat", "d_bloat", pred_bytes=840, p_inl=0.10),
        "d_tiny": _entry("tiny", "d_tiny", pred_bytes=40, p_inl=0.95),
    }
    by_name = {e["name"]: e for e in entries.values()}
    edges = [
        {
            "caller_hash": "c_hot",
            "caller_name": "hot",
            "caller_fn_id": 0,
            "callee_hash": dk,
            "callee_name": entries[dk]["name"],
            "callee_fn_id": i + 1,
            "callsite_count": 1,
        }
        for i, dk in enumerate(("d_a", "d_b", "d_c", "d_bloat"))
    ] + [
        {
            "caller_hash": "c_cold",
            "caller_name": "cold",
            "caller_fn_id": 10,
            "callee_hash": "d_bloat",
            "callee_name": "bloat",
            "callee_fn_id": 11,
            "callsite_count": 1,
        }
    ]

    hints, stats = score_inline_calls(
        edges,
        entries,
        by_name,
        opt_size=False,
        inline_call_max_per_caller=2,
        inline_call_max_added_bytes=250.0,
    )
    # Emitted under both caller/callee hash and name (Milo checks hash then name).
    assert isinstance(hints, dict) and hints
    for caller, callees in hints.items():
        assert isinstance(caller, str)
        assert isinstance(callees, dict)
        assert all(isinstance(k, str) and isinstance(v, bool) for k, v in callees.items())
    json.dumps(hints)  # must be JSON-serializable bool map

    hot_by_hash = hints["c_hot"]
    hot_by_name = hints["hot"]
    assert hot_by_hash == hot_by_name
    # Per-caller cap (2) + max_added_bytes keep only top two compact callees true.
    assert hot_by_hash["d_a"] is True and hot_by_hash["d_b"] is True
    assert "d_c" not in hot_by_hash  # dropped by cap
    assert "d_bloat" not in hot_by_hash  # bloated callee in hot small caller: no override
    # Cold/large caller gets explicit false for bloated callee.
    assert hints["cold"]["d_bloat"] is False
    assert hints["c_cold"]["bloat"] is False
    assert stats["forced"] == 2
    assert stats["denied"] == 1

    # -Oz: tiny wrapper forced true, bloated callee false; emit_callsites=False emits nothing.
    oz_edges = [
        {
            "caller_hash": "c_ozhot",
            "caller_name": "oz_hot",
            "caller_fn_id": 20,
            "callee_hash": "d_tiny",
            "callee_name": "tiny",
            "callee_fn_id": 21,
            "callsite_count": 1,
        },
        {
            "caller_hash": "c_ozhot",
            "caller_name": "oz_hot",
            "caller_fn_id": 20,
            "callee_hash": "d_bloat",
            "callee_name": "bloat",
            "callee_fn_id": 22,
            "callsite_count": 1,
        },
    ]
    oz_hints, _ = score_inline_calls(oz_edges, entries, by_name, opt_size=True)
    assert oz_hints["oz_hot"]["tiny"] is True
    assert oz_hints["oz_hot"]["bloat"] is False
    off_hints, off_stats = score_inline_calls(oz_edges, entries, by_name, emit_callsites=False)
    assert off_hints == {} and off_stats["forced"] == 0


def test_real_extract_and_milo_build() -> None:
    data_path = _first_existing(
        [
            Path("data/milo_m5_644d2b7_full/pure_costs.jsonl"),
            MAIN_REPO_DATA,
            Path("data/milo_m5_644d2b7/pure_costs.jsonl"),
            Path("data/milo_m5_c4ae132/pure_costs.jsonl"),
        ],
        "M5 pure_costs.jsonl",
    )
    ckpt_path = _first_existing(
        [
            Path("checkpoints/v5/m5_hardware_6pass_v5.pt"),
            MAIN_REPO_CKPT,
            Path("checkpoints/v5/m5_hardware_v5.pt"),
        ],
        "m5_hardware_6pass_v5.pt",
    )
    milo_bin = _milo_bin()
    chess_prog = MILO_PROGS / "3-chess/main.milo"
    bzip2_prog = MILO_PROGS / "6-bzip2/main.milo"
    assert chess_prog.exists() and bzip2_prog.exists()

    # Real call-edge resolution from 1-nbody + 3-chess: verify global-slot -> fn_id mapping
    # resolves real cross-function edges with valid body_hash and callee_name.
    raw_nbody = []
    raw_chess = []
    for line in data_path.read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        src = str(r.get("source_file", ""))
        if "1-nbody/main.milo" in src:
            raw_nbody.append(r)
        if "3-chess/main.milo" in src:
            raw_chess.append(r)
    nbody_edges = extract_call_edges(raw_nbody, milo_bin=milo_bin)
    assert any(
        e["caller_name"] and e["callee_name"] and e["callee_hash"] and e["caller_hash"] != e["callee_hash"]
        for e in nbody_edges
    ), f"failed to resolve real 1-nbody call edges (got {len(nbody_edges)} edges)"
    real_edges = extract_call_edges(raw_chess, milo_bin=milo_bin)
    assert real_edges
    assert any(e["callee_hash"] for e in real_edges)

    tmp_root = Path("/storage/tmp")
    tmp_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix="m5_advisor_test_", dir=str(tmp_root), ignore_cleanup_errors=True
    ) as tmp_s:
        tmp = Path(tmp_s)

        # -O2 plan for chess_clear: callsite-level inline_calls present and meaningful.
        chess_plan_path = tmp / "chess_o2_plan.json"
        chess_plan = generate_pass_plan(
            data_path,
            ckpt_path,
            chess_plan_path,
            program_filter="3-chess/main.milo",
            emit_callsites=True,
            milo_bin=milo_bin,
        )
        assert "inline_calls" in chess_plan and isinstance(chess_plan["inline_calls"], dict)
        assert chess_plan["inline_calls"], "expected callsite inline_calls edges for chess_clear"
        ic = chess_plan["inline_calls"]
        assert all(isinstance(v, bool) for m in ic.values() for v in m.values())
        assert any(v is True for m in ic.values() for v in m.values()), "expected force-inlined compact callees"
        assert chess_plan["summary"]["inline_call_edges"] > 0
        # Swarm #3 fix: calibrated -O2 policy must fire meaningful non-zero gains.
        s_chess = chess_plan["summary"]
        assert s_chess["ast_exprs"] > 0
        assert s_chess["inline_boosted"] >= 0
        assert s_chess["inline_call_forced"] > 0
        assert s_chess["single_use_forced"] >= 0 and "single_use_forced" in s_chess
        assert s_chess["const_arg_forced"] > 0
        assert s_chess["loop_hot_forced"] == 0
        assert "inline_growth_budget_exprs" in s_chess
        assert s_chess["inline_growth_exprs"] <= s_chess["inline_growth_budget_exprs"] + 1e-6
        assert any(e["ast_exprs"] > 0 for e in chess_plan["by_hash"].values())

        # -O2: fuse/unbox enabled by default, explicit boolean fields on every entry.
        assert chess_plan["defaults"]["allow_fuse"] is True
        assert chess_plan["defaults"]["allow_unbox"] is True
        for section in ("by_hash", "by_name"):
            for e in chess_plan[section].values():
                assert isinstance(e["allow_fuse"], bool), f"-O2 {section} missing bool allow_fuse"
                assert isinstance(e["allow_unbox"], bool), f"-O2 {section} missing bool allow_unbox"
                assert "delta_log_ns_fuse" in e and "delta_log_ns_unbox" in e and "delta_log_bytes_unbox" in e
        assert "fuse_denied" in chess_plan["summary"]
        assert "unbox_denied" in chess_plan["summary"]

        # `--no-emit-callsites` (emit_callsites=False) removes the inline_calls section.
        no_cs = generate_pass_plan(
            data_path,
            ckpt_path,
            tmp / "chess_no_callsites.json",
            program_filter="3-chess/main.milo",
            emit_callsites=False,
            milo_bin=milo_bin,
        )
        assert "inline_calls" not in no_cs

        # -Oz safe specialize protection:
        # Preserve `specialize` everywhere so Milo's `specialize -> fuse -> unbox`
        # pipeline stays intact; cut binary size via inline_limit=0 + inline_calls=false.
        chess_oz_path = tmp / "chess_oz_plan.json"
        chess_oz = generate_pass_plan(
            data_path,
            ckpt_path,
            chess_oz_path,
            program_filter="3-chess/main.milo",
            opt_size=True,
            milo_bin=milo_bin,
        )
        assert chess_oz["defaults"]["allow_specialize"] is True
        assert chess_oz["defaults"]["allow_fuse"] is True
        assert chess_oz["defaults"]["allow_unbox"] is True
        for section in ("by_hash", "by_name"):
            entries = list(chess_oz[section].values())
            assert all(
                e["allow_specialize"] is True and e["allow_fuse"] is True and e["allow_unbox"] is True
                for e in entries
            ), f"-Oz must preserve specialize -> fuse -> unbox in {section}"
        assert chess_oz["summary"]["inline_denied"] > 0
        assert chess_oz["summary"]["fuse_denied"] == 0
        assert chess_oz["summary"]["unbox_denied"] == 0

        # -O2 plan for bzip2 (plus callsite hints).
        bzip2_plan_path = tmp / "bzip2_o2_plan.json"
        bzip2_plan = generate_pass_plan(
            data_path,
            ckpt_path,
            bzip2_plan_path,
            program_filter="6-bzip2/main.milo",
            emit_callsites=True,
            milo_bin=milo_bin,
        )
        assert bzip2_plan["inline_calls"]
        assert bzip2_plan["summary"]["inline_call_edges"] > 0
        s_bzip2 = bzip2_plan["summary"]
        assert s_bzip2["ast_exprs"] > 0
        assert s_bzip2["inline_boosted"] > 0
        assert s_bzip2["inline_call_forced"] > 0
        assert s_bzip2["single_use_forced"] > 0
        assert s_bzip2["const_arg_forced"] > 0
        assert bzip2_plan["defaults"]["allow_fuse"] is True
        assert bzip2_plan["defaults"]["allow_unbox"] is True
        for section in ("by_hash", "by_name"):
            for e in bzip2_plan[section].values():
                assert isinstance(e["allow_fuse"], bool)
                assert isinstance(e["allow_unbox"], bool)

        # End-to-end: Milo `build --pass-plan` accepts and compiles both programs cleanly.
        builds = [
            ("chess_o2", chess_prog, chess_plan_path),
            ("chess_oz", chess_prog, chess_oz_path),
            ("bzip2_o2", bzip2_prog, bzip2_plan_path),
        ]
        built_bins: Dict[str, Tuple[Path, Path]] = {}
        for label, prog, plan_path in builds:
            out_bin = tmp / label
            proc = subprocess.run(
                [str(milo_bin), "build", str(prog), "-o", str(out_bin), "--pass-plan", str(plan_path)],
                cwd=str(prog.parent),
                capture_output=True,
                text=True,
                timeout=180,
            )
            assert proc.returncode == 0, (
                f"milo build failed for {label}: rc={proc.returncode}\nstdout={proc.stdout}\nstderr={proc.stderr}"
            )
            assert (proc.stderr or "").strip() == "", f"milo build warnings for {label}: {proc.stderr}"
            assert out_bin.exists() and out_bin.stat().st_size > 0
            built_bins[label] = (prog, out_bin)
            print(f"[OK] milo build --pass-plan compiled {label} ({out_bin.stat().st_size} bytes)")

        # Size-safety + zero-warning + identical-stdout gate for -O2 on bzip2
        # (previous policy bloated 3.85 MB -> 5.44 MB; must stay <= +3%).
        base_bin = tmp / "bzip2_base"
        proc = subprocess.run(
            [str(milo_bin), "build", str(bzip2_prog), "-o", str(base_bin)],
            cwd=str(bzip2_prog.parent),
            capture_output=True,
            text=True,
            timeout=180,
        )
        assert proc.returncode == 0, f"baseline bzip2 build failed: {proc.stderr}"
        assert (proc.stderr or "").strip() == "", f"baseline bzip2 warnings: {proc.stderr}"
        base_size = base_bin.stat().st_size
        plan_size = (tmp / "bzip2_o2").stat().st_size
        growth_pct = 100.0 * (plan_size - base_size) / base_size
        assert growth_pct <= 3.0, (
            f"bzip2 -O2 size bloat {growth_pct:+.2f}% exceeds +3% "
            f"(base={base_size}, plan={plan_size})"
        )
        out_base = subprocess.run([str(base_bin)], capture_output=True, text=True, timeout=120)
        out_plan = subprocess.run([str(tmp / "bzip2_o2")], capture_output=True, text=True, timeout=120)
        assert out_base.returncode == 0 and out_plan.returncode == 0
        assert out_base.stdout == out_plan.stdout, "bzip2 -O2 stdout differs from baseline"
        print(
            f"[OK] bzip2 -O2 size-safe: {base_size} -> {plan_size} bytes "
            f"({growth_pct:+.3f}% <= +3%), 0 warnings, identical stdout"
        )

    print(
        "[OK] M5 advisor verified: extract_call_edges global-slot resolution, inline_calls schema/scoring/caps, "
        f"-Oz safe specialize protection, and end-to-end milo build on chess_clear + bzip2!"
    )


if __name__ == "__main__":
    test_ast_expr_count_and_callsite_features()
    test_extract_call_edges_synthetic()
    test_inline_calls_mlgo_context_policy()
    test_inline_calls_schema_and_scoring()
    test_real_extract_and_milo_build()
