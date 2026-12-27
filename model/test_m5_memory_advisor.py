"""Unit & real Milo 644d2b7 integration tests for `model/m5_memory_advisor.py`.

Exercises:
  1. Synthetic tests: borrowed params, stack promotion, arena promotion, Perceus reuse,
     dominance safety (no cross-branch reuse), escaping return/store_ref/Call fallback,
     unsafe-plan rejection by Rust `verify_memory_plan` + automatic repair loop,
     and `MemoryPlan` JSON schema compliance.
  2. Real Milo `644d2b7` tests on `1-nbody/main.milo` and `3-chess/main.milo` confirming
     100% of emitted `FnMemoryPlan` entries pass `VerifierClient.verify_memory_plan`.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List

from model.m5_memory_advisor import (
    DEFAULT_PURE_COSTS_JSONL,
    audit_milo_jsonl,
    extract_memory_ops,
    format_audit_markdown,
    generate_memory_plan,
    propose_fn_memory_plan,
    resolve_verifier_bin,
    verify_and_repair_memory_plan,
)
from model.verifier_client import VerifierClient


def _make_client() -> VerifierClient:
    return VerifierClient(resolve_verifier_bin())


def test_borrowed_params(client: VerifierClient) -> None:
    """Read-only params become `borrowed`; escaping/returned/called params stay `owned`."""
    # Function: (p0, p1) -> p0.0 + p1.1 (pure scalar return, params only read)
    rec_borrowed = {
        "fn_name": "sum_tuple_fields",
        "body_hash": "hash_borrowed_1",
        "arity": 2,
        "locals": 2,
        "body": [
            "Binary",
            "Add",
            ["TupleGet", ["Local", 0], 0],
            ["TupleGet", ["Local", 1], 1],
        ],
    }
    ext = extract_memory_ops(rec_borrowed)
    plan, st = propose_fn_memory_plan(ext, client)
    assert st["verified"] is True
    assert plan["param_modes"] == ["borrowed", "borrowed"], f"got {plan}"
    assert plan["unbox_return"] is True

    # Function: (p0, p1) -> returns p0 directly, passes p1 to unknown Call
    rec_escaping = {
        "fn_name": "escape_params",
        "body_hash": "hash_escape_1",
        "arity": 2,
        "locals": 2,
        "body": [
            "Block",
            0,
            [["Expr", ["Call", ["Global", 99], [["Local", 1]], False]]],
            ["Local", 0],
        ],
    }
    ext2 = extract_memory_ops(rec_escaping)
    plan2, st2 = propose_fn_memory_plan(ext2, client)
    assert st2["verified"] is True
    assert plan2["param_modes"] == ["owned", "owned"], f"got {plan2}"


def test_stack_promotion(client: VerifierClient) -> None:
    """Short-lived non-escaping Tuple/MakeCtor gets `stack` with exact `drop_points`."""
    # let tmp = (p0, p1); return tmp.0 + tmp.1
    rec = {
        "fn_name": "short_lived_tuple",
        "body_hash": "hash_stack_1",
        "arity": 2,
        "locals": 3,
        "body": [
            "Block",
            0,
            [["StoreLocal", 2, ["Tuple", [["Local", 0], ["Local", 1]]]]],
            [
                "Binary",
                "Add",
                ["TupleGet", ["Local", 2], 0],
                ["TupleGet", ["Local", 2], 1],
            ],
        ],
    }
    ext = extract_memory_ops(rec)
    plan, st = propose_fn_memory_plan(ext, client, arena_use_threshold=5)
    assert st["verified"] is True
    assert plan["alloc_modes"]["2"] == {"kind": "stack"}, f"got {plan}"
    assert "2" in plan["drop_points"], f"expected drop point for local 2: {plan}"
    assert plan["param_modes"] == ["borrowed", "borrowed"], f"got {plan}"
    assert plan["unbox_return"] is True


def test_arena_promotion(client: VerifierClient) -> None:
    """Multi-use non-escaping allocation within function scope gets `arena` (region_id=0)."""
    # let tmp = MakeCtor(1, [p0, p1]); read tmp 4 times, return scalar sum
    rec = {
        "fn_name": "multi_use_ctor",
        "body_hash": "hash_arena_1",
        "arity": 2,
        "locals": 3,
        "body": [
            "Block",
            0,
            [["StoreLocal", 2, ["MakeCtor", 1, [["Local", 0], ["Local", 1]]]]],
            [
                "Binary",
                "Add",
                ["Binary", "Add", ["TupleGet", ["Local", 2], 0], ["TupleGet", ["Local", 2], 1]],
                ["Binary", "Add", ["TupleGet", ["Local", 2], 0], ["TupleGet", ["Local", 2], 1]],
            ],
        ],
    }
    ext = extract_memory_ops(rec)
    plan, st = propose_fn_memory_plan(ext, client, arena_use_threshold=3)
    assert st["verified"] is True
    assert plan["alloc_modes"]["2"] == {"kind": "arena", "region_id": 0}, f"got {plan}"
    assert "2" in plan["drop_points"], f"expected drop point for local 2: {plan}"


def test_perceus_reuse(client: VerifierClient) -> None:
    """Dead owned container param before escaping compatible MakeCtor gets Perceus `reuse`."""
    # Case p0 of Ctor(1, [Bind 2, Bind 3]) -> MakeCtor(1, [Local 2, Local 1])
    rec = {
        "fn_name": "cons_reuse",
        "body_hash": "hash_reuse_1",
        "arity": 2,
        "locals": 4,
        "body": [
            "Case",
            ["Local", 0],
            [
                [
                    ["Ctor", 1, [["Bind", 2], ["Bind", 3]]],
                    None,
                    ["MakeCtor", 1, [["Local", 2], ["Local", 1]]],
                ]
            ],
            True,
        ],
    }
    ext = extract_memory_ops(rec)
    plan, st = propose_fn_memory_plan(ext, client)
    assert st["verified"] is True
    assert st["reuse"] == 1, f"expected 1 reuse site, got stats={st}, plan={plan}"
    # The reused param 0 must be owned (verify_memory_plan forbids reusing borrowed params).
    assert plan["param_modes"][0] == "owned", f"got {plan}"
    reused_entries = [m for m in plan["alloc_modes"].values() if m.get("kind") == "reuse"]
    assert reused_entries == [{"kind": "reuse", "source_local": 0}], f"got {plan}"
    assert plan["unbox_return"] is True


def test_cross_branch_reuse_forbidden(client: VerifierClient) -> None:
    """Sibling If/Case arms must NEVER reuse an allocation from a mutually exclusive arm."""
    rec = {
        "fn_name": "branch_exclusive_tuples",
        "body_hash": "hash_dom_1",
        "arity": 1,
        "locals": 3,
        "body": [
            "If",
            ["Binary", "Eq", ["Local", 0], ["Int", 0]],
            ["Tuple", [["Int", 1], ["Int", 2]]],
            ["Tuple", [["Int", 3], ["Int", 4]]],
        ],
    }
    ext = extract_memory_ops(rec)
    plan, st = propose_fn_memory_plan(ext, client)
    assert st["verified"] is True
    assert st["reuse"] == 0, f"cross-branch reuse must be forbidden, got {plan}"


def test_escaping_fallback_and_unsafe_plan_repair(client: VerifierClient) -> None:
    """Rust `verify_memory_plan` rejects unsafe plans and repair loop downgrades them safely."""
    # 1. Returning a locally allocated tuple: must stay `heap`, not `stack`
    rec_ret = {
        "fn_name": "return_fresh_tuple",
        "body_hash": "hash_ret_tuple",
        "arity": 1,
        "locals": 2,
        "body": [
            "Block",
            0,
            [["StoreLocal", 1, ["Tuple", [["Local", 0], ["Int", 42]]]]],
            ["Local", 1],
        ],
    }
    ext = extract_memory_ops(rec_ret)
    plan, st = propose_fn_memory_plan(ext, client)
    assert st["verified"] is True
    assert plan["alloc_modes"]["1"] == {"kind": "heap"}, f"escaping tuple must be heap: {plan}"
    assert plan["param_modes"] == ["owned"], f"captured-in-escaping param must be owned: {plan}"

    # 2. Explicitly submit an UNSAFE plan (stack-promoted escaping local + borrowed escaping param)
    unsafe_plan = {
        "param_modes": ["borrowed"],
        "alloc_modes": {"1": {"kind": "stack"}},
        "unbox_return": True,
        "drop_points": {"1": 1},
    }
    raw_resp = client.verify_memory_plan(ext["num_params"], ext["ops"], unsafe_plan)
    assert raw_resp["ok"] is True and raw_resp["safe"] is False, (
        f"Expected Rust verifier to reject unsafe plan, got {raw_resp}"
    )

    # 3. Repair loop must automatically downgrade offending locals and achieve safe=True
    repaired_plan, rep_resp, num_repairs = verify_and_repair_memory_plan(
        client, ext["num_params"], ext["ops"], unsafe_plan
    )
    assert rep_resp["ok"] is True and rep_resp["safe"] is True
    assert num_repairs >= 1
    assert repaired_plan["alloc_modes"]["1"] == {"kind": "heap"}
    assert repaired_plan["param_modes"] == ["owned"]

    # 4. Double-reuse unsafe plan: rejected by Rust, repaired to safe
    ops_double_reuse = [
        {"op": "alloc", "local": 1},
        {"op": "alloc", "local": 2},
        {"op": "return", "local": 2},
    ]
    unsafe_double_reuse = {
        "param_modes": ["owned"],
        "alloc_modes": {
            "1": {"kind": "reuse", "source_local": 0},
            "2": {"kind": "reuse", "source_local": 0},
        },
        "unbox_return": False,
        "drop_points": {},
    }
    raw_dr = client.verify_memory_plan(1, ops_double_reuse, unsafe_double_reuse)
    assert raw_dr["ok"] is True and raw_dr["safe"] is False
    fixed_dr, fixed_resp, dr_repairs = verify_and_repair_memory_plan(
        client, 1, ops_double_reuse, unsafe_double_reuse
    )
    assert fixed_resp["ok"] is True and fixed_resp["safe"] is True
    assert dr_repairs >= 1
    assert fixed_dr["alloc_modes"]["2"] == {"kind": "heap"} or fixed_dr["alloc_modes"]["1"] == {"kind": "heap"}


def test_memory_plan_json_schema_compliance(client: VerifierClient) -> None:
    """`generate_memory_plan` outputs exact `core-lang/src/tactics.rs` `MemoryPlan` JSON schema."""
    records = [
        {
            "fn_name": "f_scalar",
            "body_hash": "aaaa1111",
            "arity": 2,
            "locals": 2,
            "body": ["Binary", "Add", ["Local", 0], ["Local", 1]],
        },
        {
            "fn_name": "f_stack",
            "body_hash": "bbbb2222",
            "arity": 1,
            "locals": 2,
            "body": [
                "Block",
                0,
                [["StoreLocal", 1, ["Tuple", [["Local", 0], ["Int", 1]]]]],
                ["TupleGet", ["Local", 1], 0],
            ],
        },
    ]
    doc = generate_memory_plan(records, client=client)
    assert doc["schema_version"] == 1
    assert set(doc.keys()) == {"schema_version", "by_hash", "by_name", "summary"}
    assert set(doc["by_hash"].keys()) == {"aaaa1111", "bbbb2222"}
    assert set(doc["by_name"].keys()) == {"f_scalar", "f_stack"}

    for entry in doc["by_hash"].values():
        assert set(entry.keys()) == {"param_modes", "alloc_modes", "unbox_return", "drop_points"}
        assert all(m in ("owned", "borrowed") for m in entry["param_modes"])
        for k, am in entry["alloc_modes"].items():
            int(k)  # stringified usize key
            assert am["kind"] in ("heap", "stack", "arena", "reuse")
        for k, stmt in entry["drop_points"].items():
            int(k)
            assert isinstance(stmt, int)

    assert doc["summary"]["verify_pass_rate_pct"] == 100.0
    assert doc["summary"]["functions_analyzed"] == 2
    assert doc["summary"]["stack_promotions"] == 1


def test_real_milo_nbody_and_chess_main(client: VerifierClient) -> None:
    """Real Milo 644d2b7 test on `1-nbody/main.milo` + `3-chess/main.milo` (100% verified)."""
    if not DEFAULT_PURE_COSTS_JSONL.exists():
        raise FileNotFoundError(f"Expected Milo dataset at {DEFAULT_PURE_COSTS_JSONL}")

    selected: List[Dict[str, Any]] = []
    with DEFAULT_PURE_COSTS_JSONL.open("r", encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            sf = str(rec.get("source_file", ""))
            if sf.endswith("1-nbody/main.milo") or sf.endswith("3-chess/main.milo"):
                selected.append(rec)

    assert len(selected) == 24 + 168, f"unexpected record count: {len(selected)}"

    doc = generate_memory_plan(selected, client=client)
    s = doc["summary"]
    assert s["functions_analyzed"] == len(selected)
    assert s["verified_functions"] == len(selected)
    assert s["verify_pass_rate_pct"] == 100.0
    assert s["allocs_eliminated"] > 0, f"expected real allocation eliminations: {s}"
    assert s["borrowed_params"] > 0, f"expected real borrowed params: {s}"

    # Independent re-verification of every emitted FnMemoryPlan entry against Rust RPC
    for rec in selected:
        ext = extract_memory_ops(rec)
        bhash = rec["body_hash"]
        emitted = doc["by_hash"][bhash]
        resp = client.verify_memory_plan(ext["num_params"], ext["ops"], emitted)
        assert resp.get("ok") is True and resp.get("safe") is True, (
            f"Emitted plan failed independent Rust re-verification for {rec['fn_name']}: {resp}"
        )


def run_all_tests() -> None:
    tests = [
        test_borrowed_params,
        test_stack_promotion,
        test_arena_promotion,
        test_perceus_reuse,
        test_cross_branch_reuse_forbidden,
        test_escaping_fallback_and_unsafe_plan_repair,
        test_memory_plan_json_schema_compliance,
        test_real_milo_nbody_and_chess_main,
    ]
    with _make_client() as client:
        for fn in tests:
            fn(client)
            print(f"[PASS] {fn.__name__}")
    print(f"\nAll {len(tests)}/{len(tests)} m5_memory_advisor tests PASSED.")


if __name__ == "__main__":
    run_all_tests()
