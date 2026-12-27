"""End-to-end JSONL RPC tests for Phase B/C verification commands.

Exercises the persistent Rust verifier RPC (`target/release/verifier`, debug fallback):
  1. `verify_memory_plan` — deterministic Perceus `Reuse` / `Borrowed` / `Stack` plan checker.
  2. `verify_array_equiv` — real Z3 `QF_ABV` store-to-load forwarding + unsound index swap.
  3. `verify_loop_bisim` — real Z3 unbounded loop strength-reduction bisimulation + broken step.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any, Dict, List

from model.verifier_client import (
    DEBUG_VERIFIER_BIN,
    RELEASE_VERIFIER_BIN,
    VerifierClient,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


def _ensure_verifier_binary() -> Path:
    src_dir = REPO_ROOT / "verifier" / "src"
    needs_build = not RELEASE_VERIFIER_BIN.exists()
    if not needs_build and src_dir.exists():
        newest_src = max((p.stat().st_mtime for p in src_dir.rglob("*.rs")), default=0.0)
        needs_build = newest_src > RELEASE_VERIFIER_BIN.stat().st_mtime
    if needs_build:
        subprocess.run(
            ["cargo", "build", "--release", "-p", "verifier"],
            cwd=REPO_ROOT,
            check=True,
        )
    if RELEASE_VERIFIER_BIN.exists():
        return RELEASE_VERIFIER_BIN
    if DEBUG_VERIFIER_BIN.exists():
        return DEBUG_VERIFIER_BIN
    raise FileNotFoundError(
        f"Verifier binary not found at {RELEASE_VERIFIER_BIN} or {DEBUG_VERIFIER_BIN}. "
        "Run `cargo build --release -p verifier` first."
    )


# --- Compact constructors for symbolic V5 / ArrExpr JSON wire objects. ---
def _int(n: int) -> Dict[str, Any]:
    return {"Int": int(n)}


def _var(name: str) -> Dict[str, Any]:
    return {"Var": name}


def _add(a: Dict[str, Any], b: Dict[str, Any]) -> Dict[str, Any]:
    return {"Add": [a, b]}


def _mul(a: Dict[str, Any], b: Dict[str, Any]) -> Dict[str, Any]:
    return {"Mul": [a, b]}


def _eq(a: Dict[str, Any], b: Dict[str, Any]) -> Dict[str, Any]:
    return {"Eq": [a, b]}


def _lt(a: Dict[str, Any], b: Dict[str, Any]) -> Dict[str, Any]:
    return {"Lt": [a, b]}


def _le(a: Dict[str, Any], b: Dict[str, Any]) -> Dict[str, Any]:
    return {"Le": [a, b]}


def _and(a: Dict[str, Any], b: Dict[str, Any]) -> Dict[str, Any]:
    return {"And": [a, b]}


def _arr_int(expr: Dict[str, Any]) -> Dict[str, Any]:
    return {"sort": "int", "expr": expr}


def _arr_mem(expr: Dict[str, Any]) -> Dict[str, Any]:
    return {"sort": "mem", "expr": expr}


def _mvar(name: str) -> Dict[str, Any]:
    return {"Var": name}


def _store(mem: Dict[str, Any], idx: Dict[str, Any], val: Dict[str, Any]) -> Dict[str, Any]:
    return {"Store": {"mem": mem, "idx": idx, "val": val}}


def _load(mem: Dict[str, Any], idx: Dict[str, Any]) -> Dict[str, Any]:
    return {"Load": {"mem": mem, "idx": idx}}


def _loop_bisim_spec(buggy_step: bool = False) -> Dict[str, Any]:
    orig = {
        "state_ints": ["i_o", "acc_o"],
        "init_ints": [_int(0), _int(0)],
        "cond": _lt(_var("i_o"), _var("n")),
        "step_ints": [
            _add(_var("i_o"), _int(1)),
            _add(_var("acc_o"), _mul(_var("i_o"), _int(8))),
        ],
        "exit_val": _var("acc_o"),
    }
    cand = {
        "state_ints": ["i_c", "acc_c", "str_c"],
        "init_ints": [_int(0), _int(0), _int(0)],
        "cond": _lt(_var("i_c"), _var("n")),
        "step_ints": [
            _add(_var("i_c"), _int(1)),
            _add(_var("acc_c"), _var("str_c")),
            _add(_var("str_c"), _int(4 if buggy_step else 8)),
        ],
        "exit_val": _var("acc_c"),
    }
    invariant = _and(
        _and(_eq(_var("i_o"), _var("i_c")), _eq(_var("acc_o"), _var("acc_c"))),
        _and(
            _and(_le(_int(0), _var("i_o")), _le(_var("i_o"), _var("n"))),
            _eq(_var("str_c"), _mul(_var("i_o"), _int(8))),
        ),
    )
    return {
        "params": ["n"],
        "guards": [_le(_int(0), _var("n")), _le(_var("n"), _int(1_000_000))],
        "orig": orig,
        "cand": cand,
        "invariant": invariant,
    }


def test_memory_plan_rpc(client: VerifierClient) -> None:
    # Valid Borrowed + Stack + Arena + Perceus Reuse plan.
    valid_plan = {
        "param_modes": ["borrowed", "owned"],
        "alloc_modes": {
            "2": {"kind": "stack"},
            "3": {"kind": "arena", "region_id": 9},
            "4": {"kind": "reuse", "source_local": 1},
        },
        "unbox_return": True,
        "drop_points": {"2": 5, "3": 7},
    }
    valid_ops: List[Dict[str, Any]] = [
        {"op": "alloc", "local": 2},
        {"op": "alloc", "local": 3},
        {"op": "use", "local": 0},
        {"op": "read", "local": 0},
        {"op": "use", "local": 1},
        {"op": "use", "local": 2},
        {"op": "alloc", "local": 4},
        {"op": "use", "local": 3},
        {"op": "return", "local": 4},
    ]
    res = client.verify_memory_plan(2, valid_ops, valid_plan)
    assert res == {"ok": True, "safe": True}, f"Valid plan rejected: {res}"

    # Reject use-after-reuse.
    uar = client.verify_memory_plan(
        1,
        [{"op": "alloc", "local": 1}, {"op": "use", "local": 0}],
        {
            "param_modes": ["owned"],
            "alloc_modes": {"1": {"kind": "reuse", "source_local": 0}},
        },
    )
    assert uar["ok"] is True and uar["safe"] is False, f"Expected unsafe UAR: {uar}"
    assert "use-after-reuse of local 0" in uar["error"], f"Wrong UAR error: {uar}"

    # Reject escaping stack allocation via return.
    esc_ret = client.verify_memory_plan(
        0,
        [{"op": "alloc", "local": 0}, {"op": "return", "local": 0}],
        {"alloc_modes": {"0": {"kind": "stack"}}},
    )
    assert esc_ret["ok"] is True and esc_ret["safe"] is False, f"Expected unsafe stack escape: {esc_ret}"
    assert "stack/arena local 0 cannot escape via return" in esc_ret["error"], (
        f"Wrong stack escape error: {esc_ret}"
    )

    # Reject escaping stack allocation via StoreRef into heap container.
    esc_store = client.verify_memory_plan(
        0,
        [
            {"op": "alloc", "local": 0},
            {"op": "alloc", "local": 1},
            {"op": "store_ref", "target": 0, "val": 1},
        ],
        {"alloc_modes": {"0": {"kind": "heap"}, "1": {"kind": "stack"}}},
    )
    assert esc_store["ok"] is True and esc_store["safe"] is False, (
        f"Expected unsafe stack StoreRef escape: {esc_store}"
    )
    assert "cannot escape into heap/global container" in esc_store["error"], (
        f"Wrong stack StoreRef error: {esc_store}"
    )

    # Reject moving a borrowed parameter.
    borrow_move = client.verify_memory_plan(
        1,
        [{"op": "move", "src": 0, "dst": 1}],
        {"param_modes": ["borrowed"]},
    )
    assert borrow_move["ok"] is True and borrow_move["safe"] is False, (
        f"Expected unsafe borrowed move: {borrow_move}"
    )
    assert "cannot move borrowed parameter local 0" in borrow_move["error"], (
        f"Wrong borrowed move error: {borrow_move}"
    )
    print(f"[OK] verify_memory_plan RPC: valid={json.dumps(res)} uar={json.dumps(uar)}")
    print(f"     stack_escape={json.dumps(esc_ret)} stack_store={json.dumps(esc_store)}")


def test_array_equiv_rpc(client: VerifierClient) -> None:
    # Store-to-load forwarding: Load(Store(m, i, v), i) == v -> unsat.
    orig_forward = _arr_int(_load(_store(_mvar("m"), _var("i"), _var("v")), _var("i")))
    cand_forward = _arr_int(_var("v"))
    forward = client.verify_array_equiv(orig_forward, cand_forward, timeout_ms=3000)
    assert forward == {"ok": True, "smt_proven": True, "status": "unsat"}, (
        f"Store-to-load forwarding not proven: {forward}"
    )

    # Unsound array index swap: Load(Store(m, i, v), j) vs Load(Store(m, j, v), i) -> sat.
    orig_swap = _arr_int(_load(_store(_mvar("m"), _var("i"), _var("v")), _var("j")))
    cand_swap = _arr_int(_load(_store(_mvar("m"), _var("j"), _var("v")), _var("i")))
    swapped = client.verify_array_equiv(orig_swap, cand_swap, timeout_ms=3000)
    assert swapped["ok"] is True and swapped["smt_proven"] is False and swapped["status"] == "sat", (
        f"Unsound array index swap not caught: {swapped}"
    )

    # Guarded non-alias hoisting: guard i != j makes Load(Store(m, i, v), j) == Load(m, j).
    orig_alias = _arr_int(_load(_store(_mvar("m"), _var("i"), _var("v")), _var("j")))
    cand_alias = _arr_int(_load(_mvar("m"), _var("j")))
    guarded = client.verify_array_equiv(
        orig_alias,
        cand_alias,
        guards=[{"guard": "ne", "a": _var("i"), "b": _var("j")}],
        timeout_ms=3000,
    )
    assert guarded == {"ok": True, "smt_proven": True, "status": "unsat"}, (
        f"Guarded non-alias load hoisting not proven: {guarded}"
    )

    # Array-valued dead-store elimination via extensional equality.
    orig_mem = _arr_mem(
        _store(_store(_mvar("m"), _var("i"), _var("v1")), _var("i"), _var("v2"))
    )
    cand_mem = _arr_mem(_store(_mvar("m"), _var("i"), _var("v2")))
    dead_store = client.verify_array_equiv(orig_mem, cand_mem, timeout_ms=3000)
    assert dead_store == {"ok": True, "smt_proven": True, "status": "unsat"}, (
        f"Dead-store elimination not proven: {dead_store}"
    )
    print(f"[OK] verify_array_equiv RPC: forward={json.dumps(forward)}")
    print(f"     swapped={json.dumps(swapped)}")
    print(f"     guarded={json.dumps(guarded)} dead_store={json.dumps(dead_store)}")


def test_loop_bisim_rpc(client: VerifierClient) -> None:
    valid_spec = _loop_bisim_spec(buggy_step=False)
    valid = client.verify_loop_bisim(valid_spec, timeout_ms=3000)
    assert valid == {
        "ok": True,
        "smt_proven": True,
        "base_ok": True,
        "step_ok": True,
        "exit_ok": True,
    }, f"Valid loop strength reduction not proven: {valid}"

    buggy_spec = _loop_bisim_spec(buggy_step=True)
    buggy = client.verify_loop_bisim(
        orig_loop=buggy_spec["orig"],
        cand_loop=buggy_spec["cand"],
        invariant=buggy_spec["invariant"],
        params=buggy_spec["params"],
        guards=buggy_spec["guards"],
        timeout_ms=3000,
    )
    assert buggy["ok"] is True and buggy["smt_proven"] is False, (
        f"Buggy loop step not caught: {buggy}"
    )
    assert buggy["base_ok"] is True and buggy["step_ok"] is False and buggy["exit_ok"] is True, (
        f"Unexpected buggy loop obligation outcomes: {buggy}"
    )
    print(f"[OK] verify_loop_bisim RPC: valid={json.dumps(valid)}")
    print(f"     buggy={json.dumps(buggy)}")


def main() -> None:
    binary = _ensure_verifier_binary()
    with VerifierClient(binary) as client:
        test_memory_plan_rpc(client)
        test_array_equiv_rpc(client)
        test_loop_bisim_rpc(client)
    print(f"[OK] All Phase B/C verifier JSONL RPC tests passed using {binary}")


if __name__ == "__main__":
    main()
