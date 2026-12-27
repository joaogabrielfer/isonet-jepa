"""Level-3 Phase C Verified Array (QF_ABV) & Unbounded Loop Bisimulation Dataset Miner.

Generates diverse, parameterized symbolic Phase C optimization pairs AND 1-mutation
hard negatives across 5 families, verifying 100% through the persistent Rust `verifier`
RPC with 64-bit Z3 `QF_ABV` and `trap_overflow=True`:

  1. `store_to_load_forwarding`   — `load(store(m, i, v), i) -> v` (simple, chained, arithmetic idx)
  2. `non_aliasing_hoist_commute` — guarded (`i != j` / `no_alias`) load hoist & store commutation
  3. `dead_store_elimination`     — overwritten stores (direct, across non-aliasing store, idempotent)
  4. `bounds_check_elimination`   — `in_bounds` guarded `CheckedLoad`/`CheckedStore` -> unchecked
  5. `loop_bisimulation`          — unbounded loop strength reduction, LICM hoisting, stride fusion,
                                    and accumulator algebraic simplification (`verify_loop_bisim`)

Also provides `--scan-milo` to scan real Milo `644d2b7` `pure_costs.jsonl` functions for
loop and array/indexing motifs corresponding to each Phase C family.

All emitted JSONL records are deterministically grouped into leak-free `train`/`val`/`test`
splits by canonical `orig` SHA-256 hash so positive and hard-negative pairs sharing an
original program never cross split boundaries.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import shutil
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from model.verifier_client import (
    DEBUG_VERIFIER_BIN,
    RELEASE_VERIFIER_BIN,
    VerifierClient,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MILO_IR_PATH = Path(
    "/home/joaogabriel/personal/programming/projects/ast-jepa/data/milo_m5_644d2b7/pure_costs.jsonl"
)
DEFAULT_OUT_PATH = REPO_ROOT / "data" / "phase_c_verified.jsonl"

ARRAY_FAMILIES = (
    "store_to_load_forwarding",
    "non_aliasing_hoist_commute",
    "dead_store_elimination",
    "bounds_check_elimination",
)
ALL_FAMILIES = ARRAY_FAMILIES + ("loop_bisimulation",)


# ---------------------------------------------------------------------------
# Compact symbolic V5 / ArrExpr / ArrGuard JSON wire constructors
# ---------------------------------------------------------------------------


def v_int(n: int) -> Dict[str, Any]:
    return {"Int": int(n)}


def v_var(name: str) -> Dict[str, Any]:
    return {"Var": name}


def v_add(a: Dict[str, Any], b: Dict[str, Any]) -> Dict[str, Any]:
    return {"Add": [a, b]}


def v_sub(a: Dict[str, Any], b: Dict[str, Any]) -> Dict[str, Any]:
    return {"Sub": [a, b]}


def v_mul(a: Dict[str, Any], b: Dict[str, Any]) -> Dict[str, Any]:
    return {"Mul": [a, b]}


def v_bitxor(a: Dict[str, Any], b: Dict[str, Any]) -> Dict[str, Any]:
    return {"BitXor": [a, b]}


def v_bitand(a: Dict[str, Any], b: Dict[str, Any]) -> Dict[str, Any]:
    return {"BitAnd": [a, b]}


def v_bitor(a: Dict[str, Any], b: Dict[str, Any]) -> Dict[str, Any]:
    return {"BitOr": [a, b]}


def v_shl(a: Dict[str, Any], b: Dict[str, Any]) -> Dict[str, Any]:
    return {"Shl": [a, b]}


def v_mvar(name: str) -> Dict[str, Any]:
    return {"Var": name}


def v_store(mem: Dict[str, Any], idx: Dict[str, Any], val: Dict[str, Any]) -> Dict[str, Any]:
    return {"Store": {"mem": mem, "idx": idx, "val": val}}


def v_checked_store(
    mem: Dict[str, Any],
    length: Dict[str, Any],
    idx: Dict[str, Any],
    val: Dict[str, Any],
) -> Dict[str, Any]:
    return {"CheckedStore": {"mem": mem, "len": length, "idx": idx, "val": val}}


def v_load(mem: Dict[str, Any], idx: Dict[str, Any]) -> Dict[str, Any]:
    return {"Load": {"mem": mem, "idx": idx}}


def v_checked_load(
    mem: Dict[str, Any], length: Dict[str, Any], idx: Dict[str, Any]
) -> Dict[str, Any]:
    return {"CheckedLoad": {"mem": mem, "len": length, "idx": idx}}


def b_eq(a: Dict[str, Any], b: Dict[str, Any]) -> Dict[str, Any]:
    return {"Eq": [a, b]}


def b_ne(a: Dict[str, Any], b: Dict[str, Any]) -> Dict[str, Any]:
    return {"Ne": [a, b]}


def b_lt(a: Dict[str, Any], b: Dict[str, Any]) -> Dict[str, Any]:
    return {"Lt": [a, b]}


def b_le(a: Dict[str, Any], b: Dict[str, Any]) -> Dict[str, Any]:
    return {"Le": [a, b]}


def b_and(a: Dict[str, Any], b: Dict[str, Any]) -> Dict[str, Any]:
    return {"And": [a, b]}


def b_and_all(exprs: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    assert exprs, "b_and_all requires at least one expression"
    acc = exprs[0]
    for e in exprs[1:]:
        acc = b_and(acc, e)
    return acc


def arr_int(expr: Dict[str, Any]) -> Dict[str, Any]:
    return {"sort": "int", "expr": expr}


def arr_mem(expr: Dict[str, Any]) -> Dict[str, Any]:
    return {"sort": "mem", "expr": expr}


def g_ne(a: Dict[str, Any], b: Dict[str, Any]) -> Dict[str, Any]:
    return {"guard": "ne", "a": a, "b": b}


def g_le(a: Dict[str, Any], b: Dict[str, Any]) -> Dict[str, Any]:
    return {"guard": "le", "a": a, "b": b}


def g_lt(a: Dict[str, Any], b: Dict[str, Any]) -> Dict[str, Any]:
    return {"guard": "lt", "a": a, "b": b}


def g_in_bounds(idx: Dict[str, Any], length: Dict[str, Any]) -> Dict[str, Any]:
    return {"guard": "in_bounds", "idx": idx, "len": length}


def g_no_alias(
    base_a: Dict[str, Any],
    len_a: Dict[str, Any],
    base_b: Dict[str, Any],
    len_b: Dict[str, Any],
) -> Dict[str, Any]:
    return {
        "guard": "no_alias",
        "base_a": base_a,
        "len_a": len_a,
        "base_b": base_b,
        "len_b": len_b,
    }


def resolve_verifier_bin(explicit: Optional[str | Path] = None) -> Path:
    """Locate the compiled Rust `verifier` binary across worktrees and target dirs."""
    candidates: List[Path] = []
    if explicit is not None:
        candidates.append(Path(explicit))
    candidates.extend([RELEASE_VERIFIER_BIN, DEBUG_VERIFIER_BIN])
    cargo_target = os.environ.get("CARGO_TARGET_DIR")
    if cargo_target:
        candidates.append(Path(cargo_target) / "release" / "verifier")
        candidates.append(Path(cargo_target) / "debug" / "verifier")
    candidates.extend(
        [
            Path("/home/joaogabriel/personal/programming/projects/ast-jepa/target/release/verifier"),
            Path("/storage/cargo-target/ast-jepa/release/verifier"),
        ]
    )
    for path in candidates:
        if path.exists():
            return path
    raise FileNotFoundError(
        "Verifier binary not found. Checked: " + ", ".join(str(p) for p in candidates)
    )


def resolve_z3_bin(explicit: Optional[str] = None) -> Optional[str]:
    """Locate `z3` binary (explicit, repo .venv, main repo .venv, or PATH)."""
    if explicit:
        return explicit
    candidates = [
        REPO_ROOT / ".venv" / "bin" / "z3",
        Path("/home/joaogabriel/personal/programming/projects/ast-jepa/.venv/bin/z3"),
    ]
    for p in candidates:
        if p.exists():
            return str(p)
    return shutil.which("z3")


def canonical_orig_hash(orig_obj: Any) -> str:
    """Deterministic 24-hex-char SHA-256 hash of a canonical `orig` representation."""
    blob = json.dumps(orig_obj, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()[:24]


def split_for_orig_hash(orig_hash: str) -> str:
    """Deterministic leak-free 80/10/10 train/val/test split grouped strictly by `orig_hash`."""
    bucket = int(orig_hash[:8], 16) % 100
    if bucket < 80:
        return "train"
    if bucket < 90:
        return "val"
    return "test"


# ---------------------------------------------------------------------------
# Candidate Pair Specification
# ---------------------------------------------------------------------------


@dataclass
class PhaseCCandidate:
    kind: str  # "array_equiv" | "loop_bisim"
    family: str
    subfamily: str
    label: str  # "positive" | "hard_negative"
    mutation: Optional[str]
    orig_canonical: Dict[str, Any]
    payload: Dict[str, Any]


# ---------------------------------------------------------------------------
# Family 1: Array Store-to-Load Forwarding
# ---------------------------------------------------------------------------


def gen_store_to_load_forwarding(rng: random.Random) -> Tuple[PhaseCCandidate, PhaseCCandidate]:
    """Generate a positive store-to-load forwarding pair + a 1-mutation hard negative."""
    variant = rng.choice(["simple", "arith_idx", "chained_same", "chained_disjoint"])
    c = rng.choice([1, 2, 3, 4, 5, 7, 8, 12, 16, -1, -2, -4])
    val_variant = rng.choice(["var", "xor_mask", "add_const"])
    mask = rng.choice([7, 15, 31, 63, 255])

    def make_val(vname: str) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
        if val_variant == "var":
            return v_var(vname), []
        if val_variant == "xor_mask":
            return v_bitxor(v_var(vname), v_int(mask)), []
        return v_add(v_var(vname), v_int(c)), [
            g_le(v_int(-1_000_000), v_var(vname)),
            g_le(v_var(vname), v_int(1_000_000)),
        ]

    val_expr, val_guards = make_val("v")

    if variant == "simple":
        idx = v_var("i")
        orig = arr_int(v_load(v_store(v_mvar("m"), idx, val_expr), idx))
        cand = arr_int(val_expr)
        guards = list(val_guards)
        # Hard negative: load from a different index j (aliasing not guaranteed) -> sat
        neg_cand = arr_int(v_load(v_mvar("m"), v_var("i")))
        mutation = "load_bypass_without_forward"
        neg_guards = list(guards)
        subfamily = "simple_forward"

    elif variant == "arith_idx":
        idx = v_add(v_var("i"), v_int(c))
        orig = arr_int(v_load(v_store(v_mvar("m"), idx, val_expr), idx))
        cand = arr_int(val_expr)
        # Guard `i` so `i + c` cannot overflow (required for trap_overflow=True!)
        idx_guards = [
            g_le(v_int(-1_000_000), v_var("i")),
            g_le(v_var("i"), v_int(1_000_000)),
        ]
        guards = idx_guards + val_guards
        # Hard negative: drop the overflow guard on `i + c` -> trap mismatch on i64::MAX!
        neg_cand = arr_int(val_expr)
        neg_guards = list(val_guards)
        mutation = "overflow_unguarded_index"
        subfamily = "arith_idx_forward"

    elif variant == "chained_same":
        # load(store(store(m, k, v0), i, v), i) -> v
        orig = arr_int(
            v_load(
                v_store(
                    v_store(v_mvar("m"), v_var("k"), v_var("v0")),
                    v_var("i"),
                    val_expr,
                ),
                v_var("i"),
            )
        )
        cand = arr_int(val_expr)
        guards = list(val_guards)
        # Hard negative: forward the earlier overwritten value v0 instead of v
        neg_cand = arr_int(v_var("v0"))
        neg_guards = list(guards)
        mutation = "forwarded_stale_store_val"
        subfamily = "chained_inner_overwrite_forward"

    else:  # chained_disjoint
        # i != j => load(store(store(m, i, v), j, v2), i) -> v
        orig = arr_int(
            v_load(
                v_store(
                    v_store(v_mvar("m"), v_var("i"), val_expr),
                    v_var("j"),
                    v_var("v2"),
                ),
                v_var("i"),
            )
        )
        cand = arr_int(val_expr)
        guards = [g_ne(v_var("i"), v_var("j"))] + val_guards
        # Hard negative: drop i != j guard (j may alias i and overwrite with v2)
        neg_cand = arr_int(val_expr)
        neg_guards = list(val_guards)
        mutation = "dropped_non_alias_guard"
        subfamily = "chained_disjoint_forward"

    pos = PhaseCCandidate(
        kind="array_equiv",
        family="store_to_load_forwarding",
        subfamily=subfamily,
        label="positive",
        mutation=None,
        orig_canonical=orig,
        payload={"orig": orig, "cand": cand, "guards": guards},
    )
    neg = PhaseCCandidate(
        kind="array_equiv",
        family="store_to_load_forwarding",
        subfamily=subfamily,
        label="hard_negative",
        mutation=mutation,
        orig_canonical=orig,
        payload={"orig": orig, "cand": neg_cand, "guards": neg_guards},
    )
    return pos, neg


# ---------------------------------------------------------------------------
# Family 2: Guarded Non-Aliasing Load Hoist / Store Commutation
# ---------------------------------------------------------------------------


def gen_non_aliasing_hoist_commute(rng: random.Random) -> Tuple[PhaseCCandidate, PhaseCCandidate]:
    """Generate guarded non-aliasing load hoist or store commutation + hard negative."""
    variant = rng.choice(
        ["ne_load_hoist", "no_alias_load_hoist", "ne_store_commute", "no_alias_store_commute"]
    )
    c = rng.choice([0, 1, 2, 4, 8])

    if variant == "ne_load_hoist":
        idx_s = v_var("i")
        idx_l = v_var("j")
        val = v_var("v") if c == 0 else v_bitxor(v_var("v"), v_int(c))
        orig = arr_int(v_load(v_store(v_mvar("m"), idx_s, val), idx_l))
        cand = arr_int(v_load(v_mvar("m"), idx_l))
        guards = [g_ne(idx_s, idx_l)]
        neg_kind = rng.choice(["dropped_guard", "swapped_load_index"])
        if neg_kind == "dropped_guard":
            neg_cand = cand
            neg_guards: List[Dict[str, Any]] = []
            mutation = "dropped_ne_guard"
        else:
            neg_cand = arr_int(v_load(v_mvar("m"), idx_s))
            neg_guards = list(guards)
            mutation = "swapped_load_index"
        subfamily = "ne_load_hoist"

    elif variant == "no_alias_load_hoist":
        idx_a = v_add(v_var("base_a"), v_var("off_a"))
        idx_b = v_add(v_var("base_b"), v_var("off_b"))
        val = v_var("v") if c == 0 else v_bitand(v_var("v"), v_int(255 - c))
        orig = arr_int(v_load(v_store(v_mvar("m"), idx_a, val), idx_b))
        cand = arr_int(v_load(v_mvar("m"), idx_b))
        guards = [
            g_no_alias(v_var("base_a"), v_var("len_a"), v_var("base_b"), v_var("len_b")),
            g_in_bounds(v_var("off_a"), v_var("len_a")),
            g_in_bounds(v_var("off_b"), v_var("len_b")),
        ]
        # Hard negative: drop no_alias guard (slices may overlap)
        neg_cand = cand
        neg_guards = [
            g_in_bounds(v_var("off_a"), v_var("len_a")),
            g_in_bounds(v_var("off_b"), v_var("len_b")),
        ]
        mutation = "dropped_no_alias_guard"
        subfamily = "no_alias_load_hoist"

    elif variant == "ne_store_commute":
        v1 = v_var("v1") if c == 0 else v_bitor(v_var("v1"), v_int(c))
        v2 = v_var("v2")
        orig = arr_mem(v_store(v_store(v_mvar("m"), v_var("i"), v1), v_var("j"), v2))
        cand = arr_mem(v_store(v_store(v_mvar("m"), v_var("j"), v2), v_var("i"), v1))
        guards = [g_ne(v_var("i"), v_var("j"))]
        neg_kind = rng.choice(["dropped_guard", "swapped_store_values"])
        if neg_kind == "dropped_guard":
            neg_cand = cand
            neg_guards = []
            mutation = "dropped_ne_guard"
        else:
            neg_cand = arr_mem(v_store(v_store(v_mvar("m"), v_var("j"), v1), v_var("i"), v2))
            neg_guards = list(guards)
            mutation = "swapped_store_values"
        subfamily = "ne_store_commute"

    else:  # no_alias_store_commute
        idx_a = v_add(v_var("base_a"), v_var("off_a"))
        idx_b = v_add(v_var("base_b"), v_var("off_b"))
        v1 = v_var("v1") if c == 0 else v_bitxor(v_var("v1"), v_int(c))
        v2 = v_var("v2")
        orig = arr_mem(v_store(v_store(v_mvar("m"), idx_a, v1), idx_b, v2))
        cand = arr_mem(v_store(v_store(v_mvar("m"), idx_b, v2), idx_a, v1))
        guards = [
            g_no_alias(v_var("base_a"), v_var("len_a"), v_var("base_b"), v_var("len_b")),
            g_in_bounds(v_var("off_a"), v_var("len_a")),
            g_in_bounds(v_var("off_b"), v_var("len_b")),
        ]
        neg_cand = cand
        neg_guards = [
            g_in_bounds(v_var("off_a"), v_var("len_a")),
            g_in_bounds(v_var("off_b"), v_var("len_b")),
        ]
        mutation = "dropped_no_alias_guard"
        subfamily = "no_alias_store_commute"

    pos = PhaseCCandidate(
        kind="array_equiv",
        family="non_aliasing_hoist_commute",
        subfamily=subfamily,
        label="positive",
        mutation=None,
        orig_canonical=orig,
        payload={"orig": orig, "cand": cand, "guards": guards},
    )
    neg = PhaseCCandidate(
        kind="array_equiv",
        family="non_aliasing_hoist_commute",
        subfamily=subfamily,
        label="hard_negative",
        mutation=mutation,
        orig_canonical=orig,
        payload={"orig": orig, "cand": neg_cand, "guards": neg_guards},
    )
    return pos, neg


# ---------------------------------------------------------------------------
# Family 3: Dead-Store Elimination
# ---------------------------------------------------------------------------


def gen_dead_store_elimination(rng: random.Random) -> Tuple[PhaseCCandidate, PhaseCCandidate]:
    """Generate dead-store elimination pairs (direct, intermediate non-aliasing, idempotent)."""
    variant = rng.choice(["direct", "direct_arith_idx", "across_ne_store", "idempotent_load_store"])
    c = rng.choice([1, 2, 3, 4, 8, -1, -2])

    if variant == "direct":
        v1 = v_bitxor(v_var("v1"), v_int(c & 0xFF))
        v2 = v_var("v2")
        orig = arr_mem(v_store(v_store(v_mvar("m"), v_var("i"), v1), v_var("i"), v2))
        cand = arr_mem(v_store(v_mvar("m"), v_var("i"), v2))
        guards: List[Dict[str, Any]] = []
        # Hard negative: keep the dead value v1 instead of v2
        neg_cand = arr_mem(v_store(v_mvar("m"), v_var("i"), v1))
        neg_guards: List[Dict[str, Any]] = []
        mutation = "kept_dead_store_value"
        subfamily = "direct_dead_store"

    elif variant == "direct_arith_idx":
        idx = v_add(v_var("i"), v_int(c))
        orig = arr_mem(v_store(v_store(v_mvar("m"), idx, v_var("v1")), idx, v_var("v2")))
        cand = arr_mem(v_store(v_mvar("m"), idx, v_var("v2")))
        guards = []
        # Hard negative: wrong store index (i instead of i + c)
        neg_cand = arr_mem(v_store(v_mvar("m"), v_var("i"), v_var("v2")))
        neg_guards = []
        mutation = "dropped_index_offset"
        subfamily = "direct_arith_idx_dead_store"

    elif variant == "across_ne_store":
        # i != j => store(store(store(m, i, v1), j, vm), i, v2) -> store(store(m, j, vm), i, v2)
        v1 = v_var("v1")
        vm = v_bitxor(v_var("vm"), v_int(abs(c)))
        v2 = v_var("v2")
        orig = arr_mem(
            v_store(
                v_store(v_store(v_mvar("m"), v_var("i"), v1), v_var("j"), vm),
                v_var("i"),
                v2,
            )
        )
        cand = arr_mem(v_store(v_store(v_mvar("m"), v_var("j"), vm), v_var("i"), v2))
        guards = [g_ne(v_var("i"), v_var("j"))]
        # Hard negative: eliminate the non-aliasing middle store at j too!
        neg_cand = arr_mem(v_store(v_mvar("m"), v_var("i"), v2))
        neg_guards = list(guards)
        mutation = "eliminated_live_intermediate_store"
        subfamily = "across_ne_dead_store"

    else:  # idempotent_load_store
        # store(m, i, load(m, i)) -> m
        idx = v_var("i") if c < 0 else v_bitand(v_var("i"), v_int(c * 16 - 1))
        orig = arr_mem(v_store(v_mvar("m"), idx, v_load(v_mvar("m"), idx)))
        cand = arr_mem(v_mvar("m"))
        guards = []
        # Hard negative: store load(m, j) at i -> not idempotent!
        neg_orig_cand = arr_mem(v_store(v_mvar("m"), idx, v_load(v_mvar("m"), v_var("j"))))
        neg_cand = neg_orig_cand
        neg_guards = []
        mutation = "mismatched_idempotent_load_idx"
        subfamily = "idempotent_load_store"

    pos = PhaseCCandidate(
        kind="array_equiv",
        family="dead_store_elimination",
        subfamily=subfamily,
        label="positive",
        mutation=None,
        orig_canonical=orig,
        payload={"orig": orig, "cand": cand, "guards": guards},
    )
    neg = PhaseCCandidate(
        kind="array_equiv",
        family="dead_store_elimination",
        subfamily=subfamily,
        label="hard_negative",
        mutation=mutation,
        orig_canonical=orig,
        payload={"orig": orig, "cand": neg_cand, "guards": neg_guards},
    )
    return pos, neg


# ---------------------------------------------------------------------------
# Family 4: Guarded Bounds-Check Elimination (BCE)
# ---------------------------------------------------------------------------


def gen_bounds_check_elimination(rng: random.Random) -> Tuple[PhaseCCandidate, PhaseCCandidate]:
    """Generate guarded CheckedLoad/CheckedStore -> unchecked Load/Store + hard negatives."""
    variant = rng.choice(["bce_load", "bce_store", "bce_offset_load", "bce_store_forward"])
    c = rng.choice([1, 2, 3, 4, 7, 8])

    if variant == "bce_load":
        orig = arr_int(v_checked_load(v_mvar("m"), v_var("len"), v_var("i")))
        cand = arr_int(v_load(v_mvar("m"), v_var("i")))
        guards = [g_in_bounds(v_var("i"), v_var("len"))]
        neg_kind = rng.choice(["dropped_guard", "off_by_one_upper", "missing_lower_bound"])
        if neg_kind == "dropped_guard":
            neg_guards: List[Dict[str, Any]] = []
            mutation = "dropped_in_bounds_guard"
        elif neg_kind == "off_by_one_upper":
            neg_guards = [g_le(v_int(0), v_var("i")), g_le(v_var("i"), v_var("len"))]
            mutation = "off_by_one_upper_bound"
        else:
            neg_guards = [g_lt(v_var("i"), v_var("len"))]
            mutation = "missing_lower_bound_guard"
        neg_cand = cand
        subfamily = "bce_load"

    elif variant == "bce_store":
        val = v_bitxor(v_var("v"), v_int(c))
        orig = arr_mem(v_checked_store(v_mvar("m"), v_var("len"), v_var("i"), val))
        cand = arr_mem(v_store(v_mvar("m"), v_var("i"), val))
        guards = [g_in_bounds(v_var("i"), v_var("len"))]
        neg_kind = rng.choice(["dropped_guard", "off_by_one_upper"])
        if neg_kind == "dropped_guard":
            neg_guards = []
            mutation = "dropped_in_bounds_guard"
        else:
            neg_guards = [g_le(v_int(0), v_var("i")), g_le(v_var("i"), v_var("len"))]
            mutation = "off_by_one_upper_bound"
        neg_cand = cand
        subfamily = "bce_store"

    elif variant == "bce_offset_load":
        idx = v_add(v_var("i"), v_int(c))
        orig = arr_int(v_checked_load(v_mvar("m"), v_var("len"), idx))
        cand = arr_int(v_load(v_mvar("m"), idx))
        # 0 <= i && i + c < len && len <= 1_000_000 (ensures i + c never overflows and is in bounds)
        guards = [
            g_le(v_int(0), v_var("i")),
            g_le(v_var("len"), v_int(1_000_000)),
            g_lt(idx, v_var("len")),
        ]
        # Hard negative: guard only `in_bounds(i, len)` without accounting for `+ c`
        neg_cand = cand
        neg_guards = [g_in_bounds(v_var("i"), v_var("len"))]
        mutation = "insufficient_offset_bounds_guard"
        subfamily = "bce_offset_load"

    else:  # bce_store_forward
        val = v_bitand(v_var("v"), v_int((1 << c) - 1))
        orig = arr_int(
            v_checked_load(
                v_checked_store(v_mvar("m"), v_var("len"), v_var("i"), val),
                v_var("len"),
                v_var("i"),
            )
        )
        cand = arr_int(val)
        guards = [g_in_bounds(v_var("i"), v_var("len"))]
        # Hard negative: drop in_bounds guard (checked store/load traps on OOB, cand does not!)
        neg_cand = cand
        neg_guards = []
        mutation = "dropped_in_bounds_guard"
        subfamily = "bce_store_load_forward"

    pos = PhaseCCandidate(
        kind="array_equiv",
        family="bounds_check_elimination",
        subfamily=subfamily,
        label="positive",
        mutation=None,
        orig_canonical=orig,
        payload={"orig": orig, "cand": cand, "guards": guards},
    )
    neg = PhaseCCandidate(
        kind="array_equiv",
        family="bounds_check_elimination",
        subfamily=subfamily,
        label="hard_negative",
        mutation=mutation,
        orig_canonical=orig,
        payload={"orig": orig, "cand": neg_cand, "guards": neg_guards},
    )
    return pos, neg


# ---------------------------------------------------------------------------
# Family 5: Unbounded Loop Bisimulations (`verify_loop_bisim`)
# ---------------------------------------------------------------------------


def gen_loop_bisimulation(rng: random.Random) -> Tuple[PhaseCCandidate, PhaseCCandidate]:
    """Generate an unbounded loop bisimulation proof + 1-mutation hard negative."""
    subfamily = rng.choice(
        ["strength_reduction", "licm_hoist", "stride_fusion", "acc_algebraic"]
    )
    n_max = rng.choice([10_000, 100_000, 1_000_000])

    if subfamily == "strength_reduction":
        stride = rng.choice([2, 3, 4, 5, 6, 7, 8, 12, 16, 24, 32])
        offset = rng.choice([0, 1, 4, 8, 16])
        # Orig: i_o = 0, acc_o = 0; while i_o < n { acc_o += i_o * stride + offset; i_o += 1 }
        # Cand: i_c = 0, acc_c = 0, str_c = offset; while i_c < n { acc_c += str_c; str_c += stride; i_c += 1 }
        term_orig = (
            v_mul(v_var("i_o"), v_int(stride))
            if offset == 0
            else v_add(v_mul(v_var("i_o"), v_int(stride)), v_int(offset))
        )
        orig = {
            "state_ints": ["i_o", "acc_o"],
            "init_ints": [v_int(0), v_int(0)],
            "cond": b_lt(v_var("i_o"), v_var("n")),
            "step_ints": [
                v_add(v_var("i_o"), v_int(1)),
                v_add(v_var("acc_o"), term_orig),
            ],
            "exit_val": v_var("acc_o"),
        }
        cand = {
            "state_ints": ["i_c", "acc_c", "str_c"],
            "init_ints": [v_int(0), v_int(0), v_int(offset)],
            "cond": b_lt(v_var("i_c"), v_var("n")),
            "step_ints": [
                v_add(v_var("i_c"), v_int(1)),
                v_add(v_var("acc_c"), v_var("str_c")),
                v_add(v_var("str_c"), v_int(stride)),
            ],
            "exit_val": v_var("acc_c"),
        }
        str_rel = (
            b_eq(v_var("str_c"), v_mul(v_var("i_o"), v_int(stride)))
            if offset == 0
            else b_eq(v_var("str_c"), v_add(v_mul(v_var("i_o"), v_int(stride)), v_int(offset)))
        )
        inv = b_and_all(
            [
                b_eq(v_var("i_o"), v_var("i_c")),
                b_eq(v_var("acc_o"), v_var("acc_c")),
                b_le(v_int(0), v_var("i_o")),
                b_le(v_var("i_o"), v_var("n")),
                str_rel,
            ]
        )
        guards = [b_le(v_int(0), v_var("n")), b_le(v_var("n"), v_int(n_max))]
        pos_spec = {
            "params": ["n"],
            "guards": guards,
            "orig": orig,
            "cand": cand,
            "invariant": inv,
        }

        neg_kind = rng.choice(
            ["off_by_one_stride", "wrong_init", "wrong_invariant", "overflow_unguarded_n"]
        )
        if neg_kind == "off_by_one_stride":
            bad_cand = json.loads(json.dumps(cand))
            bad_cand["step_ints"][2] = v_add(v_var("str_c"), v_int(stride + 1))
            neg_spec = {**pos_spec, "cand": bad_cand}
            mutation = "off_by_one_stride"
        elif neg_kind == "wrong_init":
            bad_cand = json.loads(json.dumps(cand))
            bad_cand["init_ints"][2] = v_int(offset + 1)
            neg_spec = {**pos_spec, "cand": bad_cand}
            mutation = "wrong_induction_init"
        elif neg_kind == "wrong_invariant":
            bad_inv = b_and_all(
                [
                    b_eq(v_var("i_o"), v_var("i_c")),
                    b_eq(v_var("acc_o"), v_var("acc_c")),
                    b_le(v_int(0), v_var("i_o")),
                    b_le(v_var("i_o"), v_var("n")),
                    b_eq(v_var("str_c"), v_mul(v_var("i_o"), v_int(stride + 1))),
                ]
            )
            neg_spec = {**pos_spec, "invariant": bad_inv}
            mutation = "wrong_loop_invariant"
        else:  # overflow_unguarded_n
            # Dropping n <= n_max allows str_c += stride to overflow on last iter when i*stride doesn't!
            neg_spec = {**pos_spec, "guards": [b_le(v_int(0), v_var("n"))]}
            mutation = "overflow_unguarded_trip_count"

    elif subfamily == "licm_hoist":
        # Loop-invariant expression hoisting:
        #   Orig: while i_o < n { acc_o += (a * c1 + b * c2) + i_o; i_o += 1 }
        #   Cand: inv_c = a * c1 + b * c2; while i_c < n { acc_c += inv_c + i_c; i_c += 1 }
        c1 = rng.choice([2, 3, 5, 7, 11])
        c2 = rng.choice([1, 4, 6, 9, 13])
        inv_expr = v_add(v_mul(v_var("a"), v_int(c1)), v_mul(v_var("b"), v_int(c2)))
        orig = {
            "state_ints": ["i_o", "acc_o"],
            "init_ints": [v_int(0), v_int(0)],
            "cond": b_lt(v_var("i_o"), v_var("n")),
            "step_ints": [
                v_add(v_var("i_o"), v_int(1)),
                v_add(v_var("acc_o"), v_add(inv_expr, v_var("i_o"))),
            ],
            "exit_val": v_var("acc_o"),
        }
        cand = {
            "state_ints": ["i_c", "acc_c", "inv_c"],
            "init_ints": [v_int(0), v_int(0), inv_expr],
            "cond": b_lt(v_var("i_c"), v_var("n")),
            "step_ints": [
                v_add(v_var("i_c"), v_int(1)),
                v_add(v_var("acc_c"), v_add(v_var("inv_c"), v_var("i_c"))),
                v_var("inv_c"),
            ],
            "exit_val": v_var("acc_c"),
        }
        inv = b_and_all(
            [
                b_eq(v_var("i_o"), v_var("i_c")),
                b_eq(v_var("acc_o"), v_var("acc_c")),
                b_le(v_int(0), v_var("i_o")),
                b_le(v_var("i_o"), v_var("n")),
                b_eq(v_var("inv_c"), inv_expr),
            ]
        )
        guards = [
            b_le(v_int(0), v_var("n")),
            b_le(v_var("n"), v_int(n_max)),
            b_le(v_int(-1_000_000), v_var("a")),
            b_le(v_var("a"), v_int(1_000_000)),
            b_le(v_int(-1_000_000), v_var("b")),
            b_le(v_var("b"), v_int(1_000_000)),
        ]
        pos_spec = {
            "params": ["n", "a", "b"],
            "guards": guards,
            "orig": orig,
            "cand": cand,
            "invariant": inv,
        }

        neg_kind = rng.choice(["wrong_hoisted_coeff", "wrong_exit_val"])
        if neg_kind == "wrong_hoisted_coeff":
            bad_cand = json.loads(json.dumps(cand))
            bad_cand["init_ints"][2] = v_add(
                v_mul(v_var("a"), v_int(c1)), v_mul(v_var("b"), v_int(c2 + 1))
            )
            neg_spec = {**pos_spec, "cand": bad_cand}
            mutation = "wrong_hoisted_invariant_expr"
        else:
            bad_cand = json.loads(json.dumps(cand))
            bad_cand["exit_val"] = v_add(v_var("acc_c"), v_int(1))
            neg_spec = {**pos_spec, "cand": bad_cand}
            mutation = "wrong_exit_value"

    elif subfamily == "stride_fusion":
        # Constant-stride fusion:
        #   Orig: acc_o += (i_o * k1) + (i_o * k2)
        #   Cand: acc_c += str_c; str_c += (k1 + k2)
        k1 = rng.choice([2, 3, 4, 5, 8])
        k2 = rng.choice([1, 3, 5, 7, 12])
        k_sum = k1 + k2
        orig = {
            "state_ints": ["i_o", "acc_o"],
            "init_ints": [v_int(0), v_int(0)],
            "cond": b_lt(v_var("i_o"), v_var("n")),
            "step_ints": [
                v_add(v_var("i_o"), v_int(1)),
                v_add(
                    v_var("acc_o"),
                    v_add(v_mul(v_var("i_o"), v_int(k1)), v_mul(v_var("i_o"), v_int(k2))),
                ),
            ],
            "exit_val": v_var("acc_o"),
        }
        cand = {
            "state_ints": ["i_c", "acc_c", "str_c"],
            "init_ints": [v_int(0), v_int(0), v_int(0)],
            "cond": b_lt(v_var("i_c"), v_var("n")),
            "step_ints": [
                v_add(v_var("i_c"), v_int(1)),
                v_add(v_var("acc_c"), v_var("str_c")),
                v_add(v_var("str_c"), v_int(k_sum)),
            ],
            "exit_val": v_var("acc_c"),
        }
        inv = b_and_all(
            [
                b_eq(v_var("i_o"), v_var("i_c")),
                b_eq(v_var("acc_o"), v_var("acc_c")),
                b_le(v_int(0), v_var("i_o")),
                b_le(v_var("i_o"), v_var("n")),
                b_eq(v_var("str_c"), v_mul(v_var("i_o"), v_int(k_sum))),
            ]
        )
        guards = [b_le(v_int(0), v_var("n")), b_le(v_var("n"), v_int(n_max))]
        pos_spec = {
            "params": ["n"],
            "guards": guards,
            "orig": orig,
            "cand": cand,
            "invariant": inv,
        }

        neg_kind = rng.choice(["off_by_one_fused_stride", "off_by_one_cond"])
        if neg_kind == "off_by_one_fused_stride":
            bad_cand = json.loads(json.dumps(cand))
            bad_cand["step_ints"][2] = v_add(v_var("str_c"), v_int(k_sum - 1))
            neg_spec = {**pos_spec, "cand": bad_cand}
            mutation = "off_by_one_fused_stride"
        else:
            bad_cand = json.loads(json.dumps(cand))
            bad_cand["cond"] = b_le(v_var("i_c"), v_var("n"))
            neg_spec = {**pos_spec, "cand": bad_cand}
            mutation = "off_by_one_loop_cond"

    else:  # acc_algebraic
        # Accumulator algebraic simplification:
        #   Orig: acc_o = (acc_o + c1) + c2  (with 0 <= acc_o <= i_o * (c1 + c2))
        #   Cand: acc_c = acc_c + (c1 + c2)
        c1 = rng.choice([1, 2, 3, 5, 7, 10])
        c2 = rng.choice([2, 4, 6, 8, 11, 15])
        c_sum = c1 + c2
        orig = {
            "state_ints": ["i_o", "acc_o"],
            "init_ints": [v_int(0), v_int(0)],
            "cond": b_lt(v_var("i_o"), v_var("n")),
            "step_ints": [
                v_add(v_var("i_o"), v_int(1)),
                v_add(v_add(v_var("acc_o"), v_int(c1)), v_int(c2)),
            ],
            "exit_val": v_var("acc_o"),
        }
        cand = {
            "state_ints": ["i_c", "acc_c"],
            "init_ints": [v_int(0), v_int(0)],
            "cond": b_lt(v_var("i_c"), v_var("n")),
            "step_ints": [
                v_add(v_var("i_c"), v_int(1)),
                v_add(v_var("acc_c"), v_int(c_sum)),
            ],
            "exit_val": v_var("acc_c"),
        }
        inv = b_and_all(
            [
                b_eq(v_var("i_o"), v_var("i_c")),
                b_eq(v_var("acc_o"), v_var("acc_c")),
                b_le(v_int(0), v_var("i_o")),
                b_le(v_var("i_o"), v_var("n")),
                b_eq(v_var("acc_o"), v_mul(v_var("i_o"), v_int(c_sum))),
            ]
        )
        guards = [b_le(v_int(0), v_var("n")), b_le(v_var("n"), v_int(n_max))]
        pos_spec = {
            "params": ["n"],
            "guards": guards,
            "orig": orig,
            "cand": cand,
            "invariant": inv,
        }

        neg_kind = rng.choice(["wrong_folded_const", "wrong_exit_val"])
        if neg_kind == "wrong_folded_const":
            bad_cand = json.loads(json.dumps(cand))
            bad_cand["step_ints"][1] = v_add(v_var("acc_c"), v_int(c_sum + 1))
            neg_spec = {**pos_spec, "cand": bad_cand}
            mutation = "wrong_folded_constant"
        else:
            bad_cand = json.loads(json.dumps(cand))
            bad_cand["exit_val"] = v_sub(v_var("acc_c"), v_int(1))
            neg_spec = {**pos_spec, "cand": bad_cand}
            mutation = "wrong_exit_value"

    orig_canonical = {"params": pos_spec["params"], "orig": pos_spec["orig"]}
    pos = PhaseCCandidate(
        kind="loop_bisim",
        family="loop_bisimulation",
        subfamily=subfamily,
        label="positive",
        mutation=None,
        orig_canonical=orig_canonical,
        payload={"spec": pos_spec},
    )
    neg = PhaseCCandidate(
        kind="loop_bisim",
        family="loop_bisimulation",
        subfamily=subfamily,
        label="hard_negative",
        mutation=mutation,
        orig_canonical=orig_canonical,
        payload={"spec": neg_spec},
    )
    return pos, neg


# ---------------------------------------------------------------------------
# Verification & Mining Pipeline
# ---------------------------------------------------------------------------


def verify_candidate(
    client: VerifierClient,
    cand: PhaseCCandidate,
    timeout_ms: int = 3000,
    z3_bin: Optional[str] = None,
) -> Dict[str, Any]:
    """Verify a single PhaseCCandidate through `VerifierClient` with `trap_overflow=True`."""
    if cand.kind == "array_equiv":
        resp = client.verify_array_equiv(
            cand.payload["orig"],
            cand.payload["cand"],
            guards=cand.payload.get("guards") or None,
            timeout_ms=timeout_ms,
            trap_overflow=True,
            z3_bin=z3_bin,
        )
        return {
            "ok": bool(resp.get("ok", False)),
            "smt_proven": bool(resp.get("smt_proven", False)),
            "status": str(resp.get("status", "unknown")),
            "base_ok": None,
            "step_ok": None,
            "exit_ok": None,
            "trap_overflow": True,
        }

    resp = client.verify_loop_bisim(
        cand.payload["spec"],
        timeout_ms=timeout_ms,
        trap_overflow=True,
        z3_bin=z3_bin,
    )
    proven = bool(resp.get("smt_proven", False))
    return {
        "ok": bool(resp.get("ok", False)),
        "smt_proven": proven,
        "status": "unsat" if proven else "sat",
        "base_ok": bool(resp.get("base_ok", False)),
        "step_ok": bool(resp.get("step_ok", False)),
        "exit_ok": bool(resp.get("exit_ok", False)),
        "trap_overflow": True,
    }


def mine_phase_c_dataset(
    num_array: int = 80,
    num_loop: int = 40,
    seed: int = 42,
    timeout_ms: int = 3000,
    verifier_bin: Optional[str | Path] = None,
    z3_bin: Optional[str] = None,
    out_path: Optional[str | Path] = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Generate and 100%-verify Phase C positive + hard-negative dataset."""
    rng = random.Random(seed)
    bin_path = resolve_verifier_bin(verifier_bin)
    resolved_z3 = resolve_z3_bin(z3_bin)

    array_generators = [
        gen_store_to_load_forwarding,
        gen_non_aliasing_hoist_commute,
        gen_dead_store_elimination,
        gen_bounds_check_elimination,
    ]

    candidates: List[PhaseCCandidate] = []
    # Round-robin across all 4 array families for balanced coverage
    for i in range(num_array):
        gen = array_generators[i % len(array_generators)]
        pos, neg = gen(rng)
        candidates.extend([pos, neg])

    for _ in range(num_loop):
        pos, neg = gen_loop_bisimulation(rng)
        candidates.extend([pos, neg])

    records: List[Dict[str, Any]] = []
    family_counts: Counter[str] = Counter()
    label_counts: Counter[str] = Counter()
    split_counts: Counter[str] = Counter()
    rejected = 0

    t0 = time.perf_counter()
    with VerifierClient(bin_path) as client:
        for idx, cand in enumerate(candidates):
            proof = verify_candidate(
                client, cand, timeout_ms=timeout_ms, z3_bin=resolved_z3
            )
            expected_proven = cand.label == "positive"
            if not proof["ok"] or proof["smt_proven"] != expected_proven:
                rejected += 1
                raise RuntimeError(
                    f"Phase C verification mismatch on {cand.family}/{cand.subfamily} "
                    f"({cand.label}, mutation={cand.mutation}): expected smt_proven={expected_proven}, "
                    f"got {proof}"
                )

            orig_hash = canonical_orig_hash(cand.orig_canonical)
            split = split_for_orig_hash(orig_hash)
            rec = {
                "id": f"phase_c_{cand.kind}_{idx:05d}",
                "kind": cand.kind,
                "family": cand.family,
                "subfamily": cand.subfamily,
                "label": cand.label,
                "mutation": cand.mutation,
                "orig_hash": orig_hash,
                "split": split,
                "smt_proven": proof["smt_proven"],
                "status": proof["status"],
                "base_ok": proof["base_ok"],
                "step_ok": proof["step_ok"],
                "exit_ok": proof["exit_ok"],
                "trap_overflow": proof["trap_overflow"],
                "payload": cand.payload,
            }
            records.append(rec)
            family_counts[cand.family] += 1
            label_counts[cand.label] += 1
            split_counts[split] += 1

    elapsed = max(time.perf_counter() - t0, 1e-9)
    # Each loop bisimulation discharges 3 Z3 obligations (base, step, exit); array_equiv discharges 1.
    total_z3_obligations = sum(3 if r["kind"] == "loop_bisim" else 1 for r in records)

    if out_path is not None:
        out_p = Path(out_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        with out_p.open("w", encoding="utf-8") as f:
            for rec in records:
                f.write(json.dumps(rec, sort_keys=True) + "\n")

    summary = {
        "total_records": len(records),
        "positive_verified": label_counts["positive"],
        "hard_negative_verified": label_counts["hard_negative"],
        "unverified_or_rejected": rejected,
        "by_family": dict(family_counts),
        "by_split": dict(split_counts),
        "elapsed_sec": round(elapsed, 3),
        "records_per_sec": round(len(records) / elapsed, 2),
        "z3_obligations": total_z3_obligations,
        "z3_proofs_per_sec": round(total_z3_obligations / elapsed, 2),
        "verifier_bin": str(bin_path),
        "out_path": str(out_path) if out_path is not None else None,
    }
    return records, summary


# ---------------------------------------------------------------------------
# Real Milo 644d2b7 IR Motif Scanner (`--scan-milo`)
# ---------------------------------------------------------------------------


def _analyze_milo_body(body: Any, bytecode: Dict[str, int], fn_name: str) -> Dict[str, bool]:
    """Classify a single Milo 644d2b7 IR function against Phase C loop/array motifs."""
    stored_locals: List[int] = []
    read_locals: set[int] = set()
    has_tuple_or_mod_make = False
    proj_count = 0
    has_cmp = False
    has_panic = False
    has_range = False
    has_tail_call = False
    has_mul = False
    has_add_sub = False
    has_capture = False

    def walk(node: Any) -> None:
        nonlocal has_tuple_or_mod_make, proj_count, has_cmp, has_panic
        nonlocal has_range, has_tail_call, has_mul, has_add_sub, has_capture
        if not isinstance(node, list) or not node:
            return
        tag = node[0]
        if tag == "StoreLocal" and len(node) >= 3 and isinstance(node[1], int):
            stored_locals.append(node[1])
            walk(node[2])
            return
        if tag == "Local" and len(node) >= 2 and isinstance(node[1], int):
            read_locals.add(node[1])
            return
        if tag in ("Tuple", "MakeModule", "List", "MakeCtor"):
            has_tuple_or_mod_make = True
        elif tag in ("TupleGet", "GetField"):
            proj_count += 1
        elif tag == "Capture":
            has_capture = True
        elif tag == "Range":
            has_range = True
        elif tag == "Builtin" and len(node) >= 2 and node[1] == "panic":
            has_panic = True
        elif tag == "Call" and len(node) >= 4 and node[3] is True:
            has_tail_call = True
        elif tag == "Binary" and len(node) >= 2:
            op = node[1]
            if op in ("Lt", "Le", "Gt", "Ge"):
                has_cmp = True
            elif op == "Mul":
                has_mul = True
            elif op in ("Add", "Sub"):
                has_add_sub = True
        for child in node[1:]:
            if isinstance(child, list):
                walk(child)

    walk(body)

    bc_keys = set(bytecode.keys())
    is_loop = (
        has_tail_call
        or bool(bc_keys & {"TailFn", "TailSibling", "TailCall"})
        or fn_name.startswith("loop")
    )

    store_counts = Counter(stored_locals)
    # 1. Store-to-load forwarding motif: local stored & read, or aggregate constructed & projected
    m_forward = any(loc in read_locals for loc in store_counts) or (
        has_tuple_or_mod_make and proj_count >= 1
    )
    # 2. Non-aliasing load hoist / store commutation: >=2 projections or >=2 distinct stores + projection
    m_non_alias = (proj_count >= 2) or (len(store_counts) >= 2 and proj_count >= 1)
    # 3. Dead-store elimination: same local written >=2 times, or written and never read
    m_dead_store = any(cnt >= 2 for cnt in store_counts.values()) or any(
        loc not in read_locals for loc in store_counts
    )
    # 4. Bounds-check elimination: Range/JumpNotInRange or comparison guarding projection/panic
    m_bce = (
        has_range
        or ("JumpNotInRange" in bc_keys)
        or (has_cmp and (proj_count >= 1 or has_panic))
    )
    # 5. Unbounded loop bisimulation motifs
    m_loop_strength = is_loop and (has_mul or "Mul" in bc_keys) and (
        has_add_sub or bool(bc_keys & {"Add", "Sub"})
    )
    m_loop_licm = is_loop and (has_capture or (len(store_counts) >= 1 and (has_mul or has_add_sub)))
    m_loop_acc = is_loop and (has_add_sub or bool(bc_keys & {"Add", "Sub"}))

    return {
        "store_to_load_forwarding": m_forward,
        "non_aliasing_hoist_commute": m_non_alias,
        "dead_store_elimination": m_dead_store,
        "bounds_check_elimination": m_bce,
        "loop_bisimulation": is_loop,
        "loop_strength_reduction": m_loop_strength,
        "loop_licm_hoist": m_loop_licm,
        "loop_acc_fusion": m_loop_acc,
    }


def scan_milo_ir(milo_ir_path: str | Path = DEFAULT_MILO_IR_PATH) -> Dict[str, Any]:
    """Scan Milo 644d2b7 `pure_costs.jsonl` and report Phase C loop/array motif counts."""
    path = Path(milo_ir_path)
    if not path.exists():
        raise FileNotFoundError(f"Milo IR JSONL not found at {path}")

    total_rows = 0
    seen_hashes: set[str] = set()
    motif_counts: Counter[str] = Counter()

    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            total_rows += 1
            row = json.loads(line)
            bh = row.get("body_hash") or f"row_{total_rows}"
            if bh in seen_hashes:
                continue
            seen_hashes.add(bh)
            hits = _analyze_milo_body(
                row.get("body"),
                row.get("bytecode") or {},
                str(row.get("fn_name") or ""),
            )
            for k, matched in hits.items():
                if matched:
                    motif_counts[k] += 1

    unique_fns = len(seen_hashes)
    return {
        "milo_ir_path": str(path),
        "total_rows": total_rows,
        "unique_functions": unique_fns,
        "motifs": {
            k: {
                "count": motif_counts[k],
                "pct": round(100.0 * motif_counts[k] / max(unique_fns, 1), 2),
            }
            for k in (
                "store_to_load_forwarding",
                "non_aliasing_hoist_commute",
                "dead_store_elimination",
                "bounds_check_elimination",
                "loop_bisimulation",
                "loop_strength_reduction",
                "loop_licm_hoist",
                "loop_acc_fusion",
            )
        },
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Level-3 Phase C Verified Array (QF_ABV) & Loop Bisimulation Dataset Miner"
    )
    parser.add_argument("--num-array", type=int, default=80, help="Positive array pairs to mine")
    parser.add_argument("--num-loop", type=int, default=40, help="Positive loop bisimulations to mine")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed")
    parser.add_argument("--timeout-ms", type=int, default=3000, help="Z3 timeout per query (ms)")
    parser.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_OUT_PATH,
        help="Output JSONL path (default: data/phase_c_verified.jsonl)",
    )
    parser.add_argument("--verifier-bin", type=Path, default=None, help="Path to verifier binary")
    parser.add_argument("--z3-bin", type=str, default=None, help="Optional explicit z3 binary path")
    parser.add_argument(
        "--scan-milo",
        action="store_true",
        help="Scan real Milo 644d2b7 pure_costs.jsonl for Phase C loop/array motifs",
    )
    parser.add_argument(
        "--milo-ir",
        type=Path,
        default=DEFAULT_MILO_IR_PATH,
        help="Path to Milo pure_costs.jsonl",
    )
    args = parser.parse_args()

    _, summary = mine_phase_c_dataset(
        num_array=args.num_array,
        num_loop=args.num_loop,
        seed=args.seed,
        timeout_ms=args.timeout_ms,
        verifier_bin=args.verifier_bin,
        z3_bin=args.z3_bin,
        out_path=args.out,
    )
    print("=== Phase C Verified Mining Summary ===")
    print(json.dumps(summary, indent=2))

    if args.scan_milo:
        scan = scan_milo_ir(args.milo_ir)
        print("\n=== Milo 644d2b7 Phase C Motif Scan ===")
        print(json.dumps(scan, indent=2))


if __name__ == "__main__":
    main()
