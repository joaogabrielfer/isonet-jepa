"""Level-3 Phase B MemoryPlan Advisor & Real Milo Allocation-Elimination Auditor.

Conservatively lowers Milo M5 S-expression IR (`pure_costs.jsonl`) into statement-level
`MemoryOp` sequences, proposes per-function `FnMemoryPlan` annotations (borrowed params,
stack/arena promotion, Perceus in-place reuse, drop points, return unboxing), and
formally certifies EVERY emitted plan through the Rust `verifier` RPC
(`verify_memory_plan` in `core-lang/src/tactics.rs`).

Zero unsound plans can ever be emitted: if `verify_memory_plan` rejects any proposed
plan, offending locals are automatically downgraded to safe defaults (`heap`/`owned`)
and re-verified until `{"ok": true, "safe": true}`.
"""

from __future__ import annotations

import argparse
import json
import re
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from model.verifier_client import DEFAULT_VERIFIER_BIN, VerifierClient

# Default paths (auto-discovered relative to repo root / standard Milo M5 data location).
_REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_PURE_COSTS_JSONL = Path(
    "/home/joaogabriel/personal/programming/projects/ast-jepa/data/milo_m5_644d2b7/pure_costs.jsonl"
)
DEFAULT_FALLBACK_VERIFIER_BIN = Path(
    "/home/joaogabriel/personal/programming/projects/ast-jepa/target/release/verifier"
)

# Canonical benchmark program display order for `--audit-milo`.
BENCHMARK_PROGRAMS: Tuple[str, ...] = (
    "3-chess/fast.milo",
    "3-chess/main.milo",
    "2-json/fast.milo",
    "4-inflate/fast.milo",
    "6-bzip2/main.milo",
    "7-sqlite/main.milo",
)

# AST tags that perform heap allocation when constructing a payload-bearing object.
# Note: nullary `["MakeCtor", tag, []]` is a tagged immediate in Milo bytecode (no `Make` op).
HEAP_ALLOC_TAGS: Set[str] = {
    "MakeCtor",
    "Tuple",
    "MakeClosure",
    "List",
    "Array",
    "MakeModule",
}

# Builtins known to only read their arguments without retaining references.
READONLY_BUILTINS: Set[str] = {"show", "panic"}

# Scalar expression tags (never heap-allocated, safe for unboxed return).
SCALAR_TAGS: Set[str] = {
    "Int",
    "Float",
    "Bool",
    "Unit",
    "Binary",
    "Unary",
    "TypeTest",
    "Range",
}

_LOCAL_ERR_RE = re.compile(r"local (\d+)")


def resolve_verifier_bin(verifier_bin: Optional[str | Path] = None) -> Path:
    """Resolve the Rust `verifier` binary path with worktree + main-repo fallback."""
    if verifier_bin is not None:
        return Path(verifier_bin)
    if DEFAULT_VERIFIER_BIN.exists():
        return DEFAULT_VERIFIER_BIN
    debug_bin = _REPO_ROOT / "target" / "debug" / "verifier"
    if debug_bin.exists():
        return debug_bin
    if DEFAULT_FALLBACK_VERIFIER_BIN.exists():
        return DEFAULT_FALLBACK_VERIFIER_BIN
    return DEFAULT_VERIFIER_BIN


def _program_key(source_file: str) -> str:
    if "programs/" in source_file:
        return source_file.split("programs/", 1)[1]
    return source_file or "<unknown>"


def _is_heap_alloc_expr(node: Any) -> bool:
    """Return True if `node` is a heap-allocating Milo M5 S-expression."""
    if not isinstance(node, list) or not node or not isinstance(node[0], str):
        return False
    tag = node[0]
    if tag == "MakeCtor":
        # Nullary MakeCtor (e.g. Nil / None / enum tag) is an unboxed tagged immediate.
        fields = node[2] if len(node) > 2 and isinstance(node[2], list) else []
        return len(fields) > 0
    if tag == "Tuple":
        elems = node[1] if len(node) > 1 and isinstance(node[1], list) else []
        return len(elems) > 0
    if tag == "List":
        elems = node[1] if len(node) > 1 and isinstance(node[1], list) else []
        return len(elems) > 0
    if tag == "Array":
        elems = node[1] if len(node) > 1 and isinstance(node[1], list) else []
        return len(elems) > 0
    if tag == "MakeModule":
        fields = node[1] if len(node) > 1 and isinstance(node[1], list) else []
        return len(fields) > 0
    if tag == "MakeClosure":
        return True
    return False


def _alloc_kind_tag(node: Any) -> str:
    """Coarse compatibility class for Perceus in-place cell reuse."""
    if not isinstance(node, list) or not node or not isinstance(node[0], str):
        return "unknown"
    tag = node[0]
    if tag in ("MakeCtor", "List"):
        return "ctor"
    if tag == "Tuple":
        return "tuple"
    if tag == "MakeModule":
        return "module"
    if tag == "MakeClosure":
        return "closure"
    if tag == "Array":
        return "array"
    return tag.lower()


def _alloc_arity(node: Any) -> int:
    if not isinstance(node, list) or not node:
        return 0
    tag = node[0]
    if tag == "MakeCtor":
        return len(node[2]) if len(node) > 2 and isinstance(node[2], list) else 0
    if tag in ("Tuple", "Array", "MakeModule"):
        return len(node[1]) if len(node) > 1 and isinstance(node[1], list) else 0
    if tag == "List":
        elems = node[1] if len(node) > 1 and isinstance(node[1], list) else []
        return len(elems) + (1 if len(node) > 2 and node[2] is not None else 0)
    if tag == "MakeClosure":
        return len(node[2]) if len(node) > 2 and isinstance(node[2], list) else 0
    return 0


class _MemoryOpExtractor:
    """Conservative execution-order walker lowering Milo M5 S-expression IR to `MemoryOp`s."""

    def __init__(self, arity: int, declared_locals: int) -> None:
        self.num_params = max(0, int(arity))
        self.ops: List[Dict[str, Any]] = []
        self.defined_locals: Set[int] = set(range(self.num_params))
        self.slot_alias: Dict[int, int] = {i: i for i in range(self.num_params)}
        self.next_fresh: int = max(self.num_params, int(declared_locals))

        # Metadata for proposal & audit:
        # heap_alloc_sites[lid] = {"tag": str, "kind": str, "arity": int, "stmt": int, "named_slot": Optional[int]}
        self.heap_alloc_sites: Dict[int, Dict[str, Any]] = {}
        # Dominance tree path for every defined local: `src` dominates `dst` iff path[src] is a prefix of path[dst].
        self.branch_path: List[Tuple[int, int]] = []
        self._next_branch_id: int = 0
        self.local_dom_path: Dict[int, Tuple[Tuple[int, int], ...]] = {
            p: () for p in range(self.num_params)
        }
        # Coarse container kind inferred for params/locals via destructuring (`Case`/`TupleGet`/`GetField`).
        self.inferred_kinds: Dict[int, str] = {}
        # Locals known to hold scalar values (non-heap).
        self.scalar_locals: Set[int] = set()
        # Synthetic escaping sink local for unknown Call arguments (lazily allocated).
        self.call_sink_local: Optional[int] = None
        # Locals that escape via direct function return (emitted once at end of ops).
        self.return_locals: List[int] = []
        self._return_local_set: Set[int] = set()
        # Track whether all return paths are freshly constructed Tuple/MakeCtor or scalar.
        self.return_paths_unboxable: List[bool] = []
        # Track locals that are directly passed as unknown call arguments.
        self.unknown_call_args: Set[int] = set()

    def _fresh_local(self) -> int:
        lid = self.next_fresh
        while lid in self.defined_locals:
            lid += 1
        self.next_fresh = lid + 1
        return lid

    def _ensure_call_sink(self) -> int:
        if self.call_sink_local is None:
            sink = self._fresh_local()
            self.defined_locals.add(sink)
            self.ops.append({"op": "alloc", "local": sink})
            self.call_sink_local = sink
        return self.call_sink_local

    def _resolve_slot(self, slot: int) -> Optional[int]:
        lid = self.slot_alias.get(slot, slot)
        if lid in self.defined_locals:
            return lid
        return None

    def _emit_use(self, lid: Optional[int]) -> None:
        if lid is not None and lid in self.defined_locals:
            self.ops.append({"op": "use", "local": lid})

    def _emit_alloc(
        self,
        preferred_slot: Optional[int] = None,
        heap_meta: Optional[Dict[str, Any]] = None,
    ) -> int:
        if (
            preferred_slot is not None
            and preferred_slot >= self.num_params
            and preferred_slot not in self.defined_locals
        ):
            lid = preferred_slot
        else:
            lid = self._fresh_local()
        self.defined_locals.add(lid)
        self.local_dom_path[lid] = tuple(self.branch_path)
        if preferred_slot is not None:
            self.slot_alias[preferred_slot] = lid
        stmt_idx = len(self.ops)
        self.ops.append({"op": "alloc", "local": lid})
        if heap_meta is not None:
            meta = dict(heap_meta)
            meta["stmt"] = stmt_idx
            meta["named_slot"] = preferred_slot
            self.heap_alloc_sites[lid] = meta
            self.inferred_kinds[lid] = meta["kind"]
        return lid

    def _emit_store_ref(self, target: int, val: Optional[int]) -> None:
        if val is not None and val in self.defined_locals and target in self.defined_locals:
            if val != target:
                self.ops.append({"op": "store_ref", "target": target, "val": val})

    def _mark_return_local(self, lid: Optional[int]) -> None:
        if lid is not None and lid in self.defined_locals and lid not in self._return_local_set:
            self._return_local_set.add(lid)
            self.return_locals.append(lid)

    def _walk_pattern(self, pat: Any, scrut_lid: Optional[int]) -> None:
        """Define any `Bind` / `As` locals introduced by a `Case` pattern."""
        if not isinstance(pat, list) or not pat:
            return
        tag = pat[0]
        if tag == "Bind" and len(pat) > 1 and isinstance(pat[1], int):
            slot = pat[1]
            self._emit_use(scrut_lid)
            self._emit_alloc(preferred_slot=slot, heap_meta=None)
        elif tag == "As" and len(pat) > 2:
            self._walk_pattern(pat[1], scrut_lid)
            if isinstance(pat[2], int):
                self._emit_use(scrut_lid)
                lid = self._emit_alloc(preferred_slot=pat[2], heap_meta=None)
                if scrut_lid is not None:
                    self._emit_store_ref(lid, scrut_lid)
        elif tag == "Ctor":
            if scrut_lid is not None and scrut_lid not in self.inferred_kinds:
                self.inferred_kinds[scrut_lid] = "ctor"
            if len(pat) > 2 and isinstance(pat[2], list):
                for sub in pat[2]:
                    self._walk_pattern(sub, scrut_lid)
        elif tag == "Tuple":
            if scrut_lid is not None and scrut_lid not in self.inferred_kinds:
                self.inferred_kinds[scrut_lid] = "tuple"
            if len(pat) > 1 and isinstance(pat[1], list):
                for sub in pat[1]:
                    self._walk_pattern(sub, scrut_lid)
        elif tag == "Or" and len(pat) > 1 and isinstance(pat[1], list):
            for sub in pat[1]:
                self._walk_pattern(sub, scrut_lid)
        elif tag == "Module" and len(pat) > 1 and isinstance(pat[1], list):
            if scrut_lid is not None and scrut_lid not in self.inferred_kinds:
                self.inferred_kinds[scrut_lid] = "module"
            for entry in pat[1]:
                if isinstance(entry, list) and len(entry) >= 2 and isinstance(entry[1], int):
                    self._emit_use(scrut_lid)
                    self._emit_alloc(preferred_slot=entry[1], heap_meta=None)
        else:
            for sub in pat[1:]:
                if isinstance(sub, list):
                    self._walk_pattern(sub, scrut_lid)

    def walk(
        self,
        node: Any,
        target_slot: Optional[int] = None,
        is_return: bool = False,
    ) -> Tuple[Optional[int], bool]:
        """Walk an expression node.

        Returns `(result_local_id_or_None, is_unboxable_fresh_ctor_or_scalar)`.
        """
        if not isinstance(node, list) or not node or not isinstance(node[0], str):
            if is_return:
                self.return_paths_unboxable.append(True)
            return None, True

        tag = node[0]

        # 1. Local read
        if tag == "Local" and len(node) > 1 and isinstance(node[1], int):
            lid = self._resolve_slot(node[1])
            self._emit_use(lid)
            is_unbox = lid in self.scalar_locals or (
                lid in self.heap_alloc_sites
                and self.heap_alloc_sites[lid]["tag"] in ("MakeCtor", "Tuple")
            )
            if is_return:
                self._mark_return_local(lid)
                self.return_paths_unboxable.append(is_unbox)
            return lid, is_unbox

        # 2. StoreLocal statement: ["StoreLocal", slot, rhs_expr]
        if tag == "StoreLocal" and len(node) > 2 and isinstance(node[1], int):
            slot = node[1]
            rhs = node[2]
            if _is_heap_alloc_expr(rhs):
                lid, is_unbox = self.walk(rhs, target_slot=slot, is_return=False)
                return lid, is_unbox
            # Pure register copy `StoreLocal slot (Local src)`: alias directly without a fake alloc.
            if isinstance(rhs, list) and len(rhs) > 1 and rhs[0] == "Local" and isinstance(rhs[1], int):
                src_lid = self._resolve_slot(rhs[1])
                if src_lid is not None:
                    self._emit_use(src_lid)
                    self.slot_alias[slot] = src_lid
                    is_unbox = src_lid in self.scalar_locals or (
                        src_lid in self.heap_alloc_sites
                        and self.heap_alloc_sites[src_lid]["tag"] in ("MakeCtor", "Tuple")
                    )
                    if is_return:
                        self._mark_return_local(src_lid)
                        self.return_paths_unboxable.append(is_unbox)
                    return src_lid, is_unbox
            rhs_lid, rhs_unbox = self.walk(rhs, target_slot=None, is_return=False)
            lid = self._emit_alloc(preferred_slot=slot, heap_meta=None)
            if rhs_unbox and rhs_lid is None:
                self.scalar_locals.add(lid)
            elif rhs_lid is not None:
                if rhs_lid in self.scalar_locals:
                    self.scalar_locals.add(lid)
                else:
                    # Conservative aliasing: if `lid` escapes later, `rhs_lid` escapes too.
                    self._emit_store_ref(lid, rhs_lid)
            if is_return:
                self._mark_return_local(lid)
                self.return_paths_unboxable.append(rhs_unbox)
            return lid, rhs_unbox

        # 3. Block: ["Block", block_id, [stmts...], tail_expr]
        if tag == "Block" and len(node) >= 4:
            stmts = node[2] if isinstance(node[2], list) else []
            for stmt in stmts:
                self.walk(stmt, target_slot=None, is_return=False)
            return self.walk(node[3], target_slot=target_slot, is_return=is_return)

        # 4. Expr statement wrapper: ["Expr", inner]
        if tag == "Expr" and len(node) > 1:
            return self.walk(node[1], target_slot=target_slot, is_return=is_return)

        # 5. Heap-allocating constructors: MakeCtor, Tuple, List, Array, MakeClosure, MakeModule
        if _is_heap_alloc_expr(node):
            child_lids: List[int] = []
            if tag == "MakeCtor":
                fields = node[2] if len(node) > 2 and isinstance(node[2], list) else []
                for fexpr in fields:
                    clid, _ = self.walk(fexpr, target_slot=None, is_return=False)
                    if clid is not None:
                        child_lids.append(clid)
            elif tag in ("Tuple", "Array"):
                elems = node[1] if len(node) > 1 and isinstance(node[1], list) else []
                for eexpr in elems:
                    clid, _ = self.walk(eexpr, target_slot=None, is_return=False)
                    if clid is not None:
                        child_lids.append(clid)
            elif tag == "List":
                elems = node[1] if len(node) > 1 and isinstance(node[1], list) else []
                for eexpr in elems:
                    clid, _ = self.walk(eexpr, target_slot=None, is_return=False)
                    if clid is not None:
                        child_lids.append(clid)
                if len(node) > 2 and node[2] is not None:
                    tlid, _ = self.walk(node[2], target_slot=None, is_return=False)
                    if tlid is not None:
                        child_lids.append(tlid)
            elif tag == "MakeClosure":
                caps = node[2] if len(node) > 2 and isinstance(node[2], list) else []
                for cexpr in caps:
                    clid, _ = self.walk(cexpr, target_slot=None, is_return=False)
                    if clid is not None:
                        child_lids.append(clid)
            elif tag == "MakeModule":
                fields = node[1] if len(node) > 1 and isinstance(node[1], list) else []
                for entry in fields:
                    if isinstance(entry, list) and len(entry) >= 2:
                        clid, _ = self.walk(entry[1], target_slot=None, is_return=False)
                        if clid is not None:
                            child_lids.append(clid)

            meta = {
                "tag": tag,
                "kind": _alloc_kind_tag(node),
                "arity": _alloc_arity(node),
            }
            lid = self._emit_alloc(preferred_slot=target_slot, heap_meta=meta)
            for clid in child_lids:
                self._emit_store_ref(lid, clid)

            is_unbox = tag in ("MakeCtor", "Tuple")
            if is_return:
                self._mark_return_local(lid)
                self.return_paths_unboxable.append(is_unbox)
            return lid, is_unbox

        # 6. Nullary MakeCtor / empty Tuple / empty List (unboxed tagged immediate)
        if tag in ("MakeCtor", "Tuple", "List", "Array", "MakeModule"):
            if is_return:
                self.return_paths_unboxable.append(tag in ("MakeCtor", "Tuple"))
            return None, tag in ("MakeCtor", "Tuple")

        # 7. Call: ["Call", callee, [args...], is_tail]
        if tag == "Call" and len(node) >= 3:
            callee = node[1]
            args = node[2] if isinstance(node[2], list) else []
            is_readonly_builtin = (
                isinstance(callee, list)
                and len(callee) >= 2
                and callee[0] == "Builtin"
                and callee[1] in READONLY_BUILTINS
            )
            # Evaluating callee only reads/invokes it (does not escape callee).
            self.walk(callee, target_slot=None, is_return=False)

            arg_lids: List[int] = []
            for aexpr in args:
                alid, _ = self.walk(aexpr, target_slot=None, is_return=False)
                if alid is not None:
                    arg_lids.append(alid)

            if not is_readonly_builtin and arg_lids:
                sink = self._ensure_call_sink()
                for alid in arg_lids:
                    if alid not in self.scalar_locals:
                        self.unknown_call_args.add(alid)
                        self._emit_store_ref(sink, alid)
                    else:
                        self._emit_use(alid)

            if is_return:
                self.return_paths_unboxable.append(False)
            return None, False

        # 8. If: ["If", cond, then_expr, else_expr]
        if tag == "If" and len(node) >= 4:
            self.walk(node[1], target_slot=None, is_return=False)
            bid = self._next_branch_id
            self._next_branch_id += 1
            self.branch_path.append((bid, 0))
            t_lid, t_unbox = self.walk(node[2], target_slot=None, is_return=is_return)
            self.branch_path.pop()
            self.branch_path.append((bid, 1))
            e_lid, e_unbox = self.walk(node[3], target_slot=None, is_return=is_return)
            self.branch_path.pop()
            if not is_return and (t_lid is not None or e_lid is not None):
                # If an If produces a value used by an outer expr, merge conservatively.
                if t_lid is not None and e_lid is None:
                    return t_lid, t_unbox and e_unbox
                if e_lid is not None and t_lid is None:
                    return e_lid, t_unbox and e_unbox
                if t_lid == e_lid:
                    return t_lid, t_unbox and e_unbox
                merged = self._emit_alloc(preferred_slot=target_slot, heap_meta=None)
                self._emit_store_ref(merged, t_lid)
                self._emit_store_ref(merged, e_lid)
                return merged, t_unbox and e_unbox
            return None, t_unbox and e_unbox

        # 9. Case: ["Case", scrutinee, [[pattern, guard, body], ...], is_exhaustive]
        if tag == "Case" and len(node) >= 3:
            scrut_lid, _ = self.walk(node[1], target_slot=None, is_return=False)
            arms = node[2] if isinstance(node[2], list) else []
            arm_lids: List[int] = []
            all_unbox = True
            bid = self._next_branch_id
            self._next_branch_id += 1
            for arm_idx, arm in enumerate(arms):
                if not isinstance(arm, list) or len(arm) < 3:
                    continue
                pat, guard, body = arm[0], arm[1], arm[2]
                self.branch_path.append((bid, arm_idx))
                self._walk_pattern(pat, scrut_lid)
                if guard is not None:
                    self.walk(guard, target_slot=None, is_return=False)
                alid, aunbox = self.walk(body, target_slot=None, is_return=is_return)
                self.branch_path.pop()
                all_unbox = all_unbox and aunbox
                if alid is not None:
                    arm_lids.append(alid)
            if not is_return and arm_lids:
                if len(arm_lids) == 1:
                    return arm_lids[0], all_unbox
                merged = self._emit_alloc(preferred_slot=target_slot, heap_meta=None)
                for alid in arm_lids:
                    self._emit_store_ref(merged, alid)
                return merged, all_unbox
            return None, all_unbox

        # 10. Attempt: ["Attempt", try_expr, fallback_expr]
        if tag == "Attempt" and len(node) >= 3:
            bid = self._next_branch_id
            self._next_branch_id += 1
            self.branch_path.append((bid, 0))
            t_lid, t_unbox = self.walk(node[1], target_slot=None, is_return=is_return)
            self.branch_path.pop()
            self.branch_path.append((bid, 1))
            f_lid, f_unbox = self.walk(node[2], target_slot=None, is_return=is_return)
            self.branch_path.pop()
            if not is_return and (t_lid is not None or f_lid is not None):
                if t_lid is not None and f_lid is None:
                    return t_lid, t_unbox and f_unbox
                if f_lid is not None and t_lid is None:
                    return f_lid, t_unbox and f_unbox
                merged = self._emit_alloc(preferred_slot=target_slot, heap_meta=None)
                self._emit_store_ref(merged, t_lid)
                self._emit_store_ref(merged, f_lid)
                return merged, t_unbox and f_unbox
            return None, t_unbox and f_unbox

        # 11. EarlyReturn: ["EarlyReturn", label, expr]
        if tag == "EarlyReturn" and len(node) >= 3:
            rlid, runbox = self.walk(node[2], target_slot=None, is_return=True)
            return rlid, runbox

        # 12. TupleGet / GetField (read-only projection; infers container kind!)
        if tag == "TupleGet" and len(node) >= 2:
            src_lid, _ = self.walk(node[1], target_slot=None, is_return=False)
            if src_lid is not None and src_lid not in self.inferred_kinds:
                self.inferred_kinds[src_lid] = "tuple"
            if is_return:
                self.return_paths_unboxable.append(False)
            return None, False

        if tag == "GetField" and len(node) >= 2:
            src_lid, _ = self.walk(node[1], target_slot=None, is_return=False)
            if src_lid is not None and src_lid not in self.inferred_kinds:
                self.inferred_kinds[src_lid] = "module"
            if is_return:
                self.return_paths_unboxable.append(False)
            return None, False

        # 13. Pure scalar operations / literals
        if tag in SCALAR_TAGS:
            for child in node[1:]:
                if isinstance(child, list):
                    self.walk(child, target_slot=None, is_return=False)
            if is_return:
                self.return_paths_unboxable.append(True)
            return None, True

        # 14. ConcatAll / String / Global / Capture / Sibling / Builtin / fallback
        for child in node[1:]:
            if isinstance(child, list):
                if child and isinstance(child[0], str):
                    self.walk(child, target_slot=None, is_return=False)
                else:
                    for elem in child:
                        if isinstance(elem, list):
                            self.walk(elem, target_slot=None, is_return=False)
        if is_return:
            self.return_paths_unboxable.append(False)
        return None, False

    def finalize(self) -> Dict[str, Any]:
        for rlid in self.return_locals:
            self.ops.append({"op": "return", "local": rlid})

        # Compute conservative escape closure over `self.ops`.
        escaping: Set[int] = set(self.return_locals)
        if self.call_sink_local is not None:
            escaping.add(self.call_sink_local)
        changed = True
        while changed:
            changed = False
            for op in self.ops:
                kind = op["op"]
                if kind == "store_ref":
                    if op["target"] in escaping and op["val"] not in escaping:
                        escaping.add(op["val"])
                        changed = True
                elif kind == "move":
                    if op["dst"] in escaping and op["src"] not in escaping:
                        escaping.add(op["src"])
                        changed = True

        return {
            "num_params": self.num_params,
            "ops": self.ops,
            "heap_alloc_sites": self.heap_alloc_sites,
            "local_dom_path": self.local_dom_path,
            "inferred_kinds": self.inferred_kinds,
            "scalar_locals": sorted(self.scalar_locals),
            "escaping_locals": sorted(escaping),
            "return_locals": list(self.return_locals),
            "call_sink_local": self.call_sink_local,
            "unknown_call_args": sorted(self.unknown_call_args),
            "unbox_return": bool(
                self.return_paths_unboxable and all(self.return_paths_unboxable)
            ),
        }


def extract_memory_ops(rec: Dict[str, Any]) -> Dict[str, Any]:
    """Conservatively lower a Milo M5 `pure_costs.jsonl` record into `MemoryOp`s + metadata."""
    arity = int(rec.get("arity", 0))
    declared_locals = int(rec.get("locals", arity))
    extractor = _MemoryOpExtractor(arity=arity, declared_locals=declared_locals)
    body = rec.get("body")
    if body is not None:
        extractor.walk(body, target_slot=None, is_return=True)
    return extractor.finalize()


def _analyze_lifetimes(
    num_params: int, ops: Sequence[Dict[str, Any]]
) -> Tuple[Dict[int, int], Dict[int, int], Dict[int, int], Set[int], Set[int]]:
    """Compute `(def_stmt, last_use_stmt, use_count, moved_or_dropped, returned)` over `ops`."""
    def_stmt: Dict[int, int] = {p: -1 for p in range(num_params)}
    last_use_stmt: Dict[int, int] = {p: -1 for p in range(num_params)}
    use_count: Dict[int, int] = {p: 0 for p in range(num_params)}
    moved_or_dropped: Set[int] = set()
    returned: Set[int] = set()

    for idx, op in enumerate(ops):
        kind = op["op"]
        if kind == "alloc":
            loc = int(op["local"])
            def_stmt[loc] = idx
            last_use_stmt[loc] = idx
            use_count.setdefault(loc, 0)
        elif kind in ("use", "read"):
            loc = int(op["local"])
            last_use_stmt[loc] = idx
            use_count[loc] = use_count.get(loc, 0) + 1
        elif kind == "move":
            src = int(op["src"])
            dst = int(op["dst"])
            last_use_stmt[src] = idx
            use_count[src] = use_count.get(src, 0) + 1
            moved_or_dropped.add(src)
            def_stmt[dst] = idx
            last_use_stmt[dst] = idx
            use_count.setdefault(dst, 0)
        elif kind in ("store_ref", "store"):
            target = int(op["target"])
            val = int(op["val"] if "val" in op else op["value"])
            last_use_stmt[target] = idx
            last_use_stmt[val] = idx
            use_count[target] = use_count.get(target, 0) + 1
            use_count[val] = use_count.get(val, 0) + 1
        elif kind == "drop":
            loc = int(op["local"])
            last_use_stmt[loc] = idx
            moved_or_dropped.add(loc)
        elif kind == "return":
            loc = int(op["local"])
            last_use_stmt[loc] = idx
            use_count[loc] = use_count.get(loc, 0) + 1
            returned.add(loc)

    return def_stmt, last_use_stmt, use_count, moved_or_dropped, returned


def _escape_closure(ops: Sequence[Dict[str, Any]], seed_escaping: Set[int]) -> Set[int]:
    escaping = set(seed_escaping)
    for op in ops:
        if op["op"] == "return":
            escaping.add(int(op["local"]))
    changed = True
    while changed:
        changed = False
        for op in ops:
            kind = op["op"]
            if kind in ("store_ref", "store"):
                target = int(op["target"])
                val = int(op["val"] if "val" in op else op["value"])
                if target in escaping and val not in escaping:
                    escaping.add(val)
                    changed = True
            elif kind == "move":
                src = int(op["src"])
                dst = int(op["dst"])
                if dst in escaping and src not in escaping:
                    escaping.add(src)
                    changed = True
    return escaping


def _normalize_plan(plan: Dict[str, Any]) -> Dict[str, Any]:
    """Produce a canonical `FnMemoryPlan` dict with stringified sorted integer keys."""
    alloc_modes = {
        str(int(k)): v
        for k, v in sorted(plan.get("alloc_modes", {}).items(), key=lambda kv: int(kv[0]))
    }
    drop_points = {
        str(int(k)): int(v)
        for k, v in sorted(plan.get("drop_points", {}).items(), key=lambda kv: int(kv[0]))
    }
    out: Dict[str, Any] = {
        "param_modes": list(plan.get("param_modes", [])),
        "alloc_modes": alloc_modes,
        "unbox_return": plan.get("unbox_return"),
        "drop_points": drop_points,
    }
    return out


def verify_and_repair_memory_plan(
    client: VerifierClient,
    num_params: int,
    ops: Sequence[Dict[str, Any]],
    plan: Dict[str, Any],
) -> Tuple[Dict[str, Any], Dict[str, Any], int]:
    """Formally verify `plan` via Rust `verify_memory_plan`; auto-downgrade on rejection.

    Returns `(verified_plan, last_rpc_response, num_repairs)`.
    Raises `RuntimeError` if even the fully conservative fallback fails (impossible for valid ops).
    """
    cur = _normalize_plan(plan)
    repairs = 0
    max_repairs = len(ops) + num_params + 6

    while True:
        resp = client.verify_memory_plan(num_params, list(ops), cur)
        if resp.get("ok") and resp.get("safe"):
            return cur, resp, repairs

        if repairs >= max_repairs:
            raise RuntimeError(
                f"verify_memory_plan failed after {repairs} repair attempts: {resp}"
            )
        repairs += 1

        err = str(resp.get("error", ""))
        bad_locals = [int(m.group(1)) for m in _LOCAL_ERR_RE.finditer(err)]
        changed = False

        for loc in bad_locals:
            key = str(loc)
            # 1. Downgrade borrowed param -> owned
            if 0 <= loc < len(cur["param_modes"]) and cur["param_modes"][loc] == "borrowed":
                cur["param_modes"][loc] = "owned"
                changed = True
            # 2. Downgrade alloc_mode -> heap
            if key in cur["alloc_modes"] and cur["alloc_modes"][key].get("kind") != "heap":
                cur["alloc_modes"][key] = {"kind": "heap"}
                changed = True
            # 3. Remove drop_point for offending local
            if key in cur["drop_points"]:
                del cur["drop_points"][key]
                changed = True
            # 4. Downgrade any allocation reusing `loc` -> heap
            for ak, am in list(cur["alloc_modes"].items()):
                if am.get("kind") == "reuse" and am.get("source_local") == loc:
                    cur["alloc_modes"][ak] = {"kind": "heap"}
                    changed = True

        if not changed:
            # Conservative total fallback: all owned params, all heap allocs, no drop points.
            if cur["param_modes"]:
                cur["param_modes"] = ["owned"] * num_params
            cur["alloc_modes"] = {k: {"kind": "heap"} for k in cur["alloc_modes"]}
            cur["drop_points"] = {}


def propose_fn_memory_plan(
    extracted: Dict[str, Any],
    client: VerifierClient,
    *,
    arena_use_threshold: int = 3,
    enable_reuse: bool = True,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Propose and formally verify a `FnMemoryPlan` for an extracted function IR.

    Returns `(verified_plan, stats_dict)` where `verified_plan` is guaranteed to have
    passed `VerifierClient.verify_memory_plan` with `{"ok": True, "safe": True}`.
    """
    num_params: int = int(extracted["num_params"])
    ops: List[Dict[str, Any]] = list(extracted["ops"])
    heap_alloc_sites: Dict[int, Dict[str, Any]] = extracted.get("heap_alloc_sites", {})
    local_dom_path: Dict[int, Tuple[Tuple[int, int], ...]] = extracted.get("local_dom_path", {})
    inferred_kinds: Dict[int, str] = extracted.get("inferred_kinds", {})
    call_sink_local: Optional[int] = extracted.get("call_sink_local")
    unbox_return: bool = bool(extracted.get("unbox_return", False))

    def _dominates(src: int, dst: int) -> bool:
        sp = local_dom_path.get(src, ())
        dp = local_dom_path.get(dst, ())
        return len(sp) <= len(dp) and dp[: len(sp)] == sp

    def_stmt, last_use_stmt, use_count, moved_or_dropped, returned = _analyze_lifetimes(
        num_params, ops
    )

    seed_escaping: Set[int] = set(returned)
    if call_sink_local is not None:
        seed_escaping.add(call_sink_local)
    escaping = _escape_closure(ops, seed_escaping)

    # 1. Start with maximally borrowed params for any param that does not escape and is not moved/dropped.
    param_modes: List[str] = []
    for p in range(num_params):
        if p in escaping or p in moved_or_dropped or p in returned:
            param_modes.append("owned")
        else:
            param_modes.append("borrowed")

    alloc_modes: Dict[int, Dict[str, Any]] = {}
    drop_points: Dict[int, int] = {}
    reused_sources: Set[int] = set()

    # Track locals that are eligible Perceus reuse sources:
    # - Owned or destructured parameters of compatible container kind (`ctor`/`tuple`/`module`), OR
    # - Earlier heap-allocated locals of compatible container kind.
    compatible_reuse_kinds = {"ctor", "tuple", "module"}

    # Process heap allocation sites in execution order.
    sorted_sites = sorted(heap_alloc_sites.items(), key=lambda kv: int(kv[1]["stmt"]))

    for lid, meta in sorted_sites:
        alloc_stmt = int(meta["stmt"])
        kind = str(meta.get("kind", "unknown"))
        is_escaping = lid in escaping

        # Non-escaping allocations: stack (short-lived) or arena (multi-use within function scope).
        if not is_escaping:
            uc = use_count.get(lid, 0)
            if uc >= arena_use_threshold:
                alloc_modes[lid] = {"kind": "arena", "region_id": 0}
            else:
                alloc_modes[lid] = {"kind": "stack"}
            # Drop immediately after last use (if not already moved/dropped/returned).
            if lid not in moved_or_dropped and lid not in returned:
                drop_points[lid] = max(alloc_stmt, last_use_stmt.get(lid, alloc_stmt))
            continue

        # Escaping allocation: check Perceus in-place reuse of a dead compatible container!
        chosen_src: Optional[int] = None
        if enable_reuse and kind in compatible_reuse_kinds:
            # Prefer reusing a dead earlier heap local first (doesn't require changing a borrowed param),
            # then a dead parameter of matching container kind.
            candidates: List[int] = []
            for prev_lid, prev_meta in sorted_sites:
                if prev_lid == lid or int(prev_meta["stmt"]) >= alloc_stmt:
                    continue
                if not _dominates(prev_lid, lid):
                    continue
                if prev_lid in reused_sources or prev_lid in moved_or_dropped or prev_lid in returned:
                    continue
                # Must be heap-backed (not stack/arena) so the reused escaping cell is heap-backed!
                prev_mode = alloc_modes.get(prev_lid, {"kind": "heap"})
                if prev_mode.get("kind") in ("stack", "arena"):
                    continue
                if str(prev_meta.get("kind", "")) == kind and last_use_stmt.get(prev_lid, -1) < alloc_stmt:
                    candidates.append(prev_lid)
            for p in range(num_params):
                if p in reused_sources or p in moved_or_dropped or p in returned:
                    continue
                if not _dominates(p, lid):
                    continue
                if inferred_kinds.get(p) == kind and last_use_stmt.get(p, -1) < alloc_stmt:
                    candidates.append(p)

            if candidates:
                chosen_src = candidates[0]

        if chosen_src is not None:
            reused_sources.add(chosen_src)
            if 0 <= chosen_src < num_params:
                # Perceus reuse requires ownership of the reused parameter.
                param_modes[chosen_src] = "owned"
            if chosen_src in drop_points:
                del drop_points[chosen_src]
            alloc_modes[lid] = {"kind": "reuse", "source_local": chosen_src}
        else:
            alloc_modes[lid] = {"kind": "heap"}

    # Ensure call_sink_local is explicitly Heap if present (not counted as a user heap alloc site).
    if call_sink_local is not None:
        alloc_modes[call_sink_local] = {"kind": "heap"}

    proposal: Dict[str, Any] = {
        "param_modes": param_modes,
        "alloc_modes": alloc_modes,
        "unbox_return": unbox_return,
        "drop_points": drop_points,
    }

    # Mandatory formal verification gate via Rust `verify_memory_plan`!
    verified_plan, rpc_resp, repairs = verify_and_repair_memory_plan(
        client, num_params, ops, proposal
    )

    # Strip synthetic call_sink_local from reported user alloc stats (keep it in verified plan if needed,
    # though Rust defaults omitted alloc_modes to Heap anyway).
    site_counts = {"stack": 0, "arena": 0, "reuse": 0, "heap": 0}
    for lid in heap_alloc_sites:
        mode = verified_plan["alloc_modes"].get(str(lid), {"kind": "heap"})
        mk = str(mode.get("kind", "heap"))
        site_counts[mk] = site_counts.get(mk, 0) + 1

    # Clean out synthetic call_sink_local from the emitted JSON plan (omitted locals default to Heap).
    if call_sink_local is not None and str(call_sink_local) in verified_plan["alloc_modes"]:
        del verified_plan["alloc_modes"][str(call_sink_local)]

    stats = {
        "num_params": num_params,
        "borrowed_params": sum(1 for m in verified_plan["param_modes"] if m == "borrowed"),
        "heap_alloc_sites": len(heap_alloc_sites),
        "stack": site_counts["stack"],
        "arena": site_counts["arena"],
        "reuse": site_counts["reuse"],
        "heap": site_counts["heap"],
        "unbox_return": bool(verified_plan.get("unbox_return")),
        "verified": bool(rpc_resp.get("ok") and rpc_resp.get("safe")),
        "repairs": repairs,
    }
    return verified_plan, stats


def generate_memory_plan(
    records: Sequence[Dict[str, Any]],
    *,
    verifier_bin: Optional[str | Path] = None,
    client: Optional[VerifierClient] = None,
    arena_use_threshold: int = 3,
    enable_reuse: bool = True,
) -> Dict[str, Any]:
    """Generate a formally verified whole-program `MemoryPlan` JSON document.

    Output matches `core-lang/src/tactics.rs::MemoryPlan`:
    `{"schema_version": 1, "by_hash": {...}, "by_name": {...}, "summary": {...}}`.
    """
    owns_client = client is None
    if client is None:
        client = VerifierClient(resolve_verifier_bin(verifier_bin))

    by_hash: Dict[str, Dict[str, Any]] = {}
    by_name: Dict[str, Dict[str, Any]] = {}

    total_fns = 0
    total_verified = 0
    total_repairs = 0
    total_params = 0
    total_borrowed = 0
    total_allocs = 0
    total_stack = 0
    total_arena = 0
    total_reuse = 0
    total_heap = 0
    total_unbox = 0

    t0 = time.perf_counter()
    try:
        for rec in records:
            extracted = extract_memory_ops(rec)
            plan, st = propose_fn_memory_plan(
                extracted,
                client,
                arena_use_threshold=arena_use_threshold,
                enable_reuse=enable_reuse,
            )
            bhash = str(rec.get("body_hash", "") or "")
            fname = str(rec.get("fn_name", "") or "")
            if bhash:
                by_hash[bhash] = plan
            if fname:
                by_name[fname] = plan

            total_fns += 1
            total_verified += 1 if st["verified"] else 0
            total_repairs += st["repairs"]
            total_params += st["num_params"]
            total_borrowed += st["borrowed_params"]
            total_allocs += st["heap_alloc_sites"]
            total_stack += st["stack"]
            total_arena += st["arena"]
            total_reuse += st["reuse"]
            total_heap += st["heap"]
            total_unbox += 1 if st["unbox_return"] else 0
    finally:
        if owns_client:
            client.close()

    wall_s = time.perf_counter() - t0
    eliminated = total_stack + total_arena + total_reuse
    elim_pct = (100.0 * eliminated / total_allocs) if total_allocs > 0 else 0.0
    borrowed_pct = (100.0 * total_borrowed / total_params) if total_params > 0 else 0.0
    pass_pct = (100.0 * total_verified / total_fns) if total_fns > 0 else 100.0

    return {
        "schema_version": 1,
        "by_hash": by_hash,
        "by_name": by_name,
        "summary": {
            "functions_analyzed": total_fns,
            "verified_functions": total_verified,
            "verify_pass_rate_pct": round(pass_pct, 2),
            "repairs_performed": total_repairs,
            "heap_alloc_sites": total_allocs,
            "stack_promotions": total_stack,
            "arena_promotions": total_arena,
            "perceus_reuse_sites": total_reuse,
            "remaining_heap_allocs": total_heap,
            "allocs_eliminated": eliminated,
            "alloc_elimination_pct": round(elim_pct, 2),
            "total_params": total_params,
            "borrowed_params": total_borrowed,
            "borrowed_param_pct": round(borrowed_pct, 2),
            "unbox_return_functions": total_unbox,
            "rpc_wall_time_s": round(wall_s, 3),
        },
    }


def audit_milo_jsonl(
    jsonl_path: str | Path = DEFAULT_PURE_COSTS_JSONL,
    *,
    verifier_bin: Optional[str | Path] = None,
    programs: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Run the formal allocation-elimination audit grouped by Milo benchmark program."""
    path = Path(jsonl_path)
    grouped: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            prog = _program_key(str(rec.get("source_file", "")))
            grouped[prog].append(rec)

    if programs is not None:
        ordered_progs = [p for p in programs if p in grouped]
    else:
        ordered_progs = [p for p in BENCHMARK_PROGRAMS if p in grouped]
        for p in sorted(grouped.keys()):
            if p not in ordered_progs:
                ordered_progs.append(p)

    per_program: List[Dict[str, Any]] = []
    totals = {
        "program": "TOTAL",
        "functions": 0,
        "verified": 0,
        "repairs": 0,
        "alloc_sites": 0,
        "stack": 0,
        "arena": 0,
        "reuse": 0,
        "heap": 0,
        "eliminated": 0,
        "total_params": 0,
        "borrowed_params": 0,
        "unbox_return": 0,
        "rpc_wall_s": 0.0,
    }

    t_all = time.perf_counter()
    with VerifierClient(resolve_verifier_bin(verifier_bin)) as client:
        for prog in ordered_progs:
            plan_doc = generate_memory_plan(grouped[prog], client=client)
            s = plan_doc["summary"]
            row = {
                "program": prog,
                "functions": s["functions_analyzed"],
                "verified": s["verified_functions"],
                "verify_pass_pct": s["verify_pass_rate_pct"],
                "repairs": s["repairs_performed"],
                "alloc_sites": s["heap_alloc_sites"],
                "stack": s["stack_promotions"],
                "arena": s["arena_promotions"],
                "reuse": s["perceus_reuse_sites"],
                "heap": s["remaining_heap_allocs"],
                "eliminated": s["allocs_eliminated"],
                "elim_pct": s["alloc_elimination_pct"],
                "total_params": s["total_params"],
                "borrowed_params": s["borrowed_params"],
                "borrowed_pct": s["borrowed_param_pct"],
                "unbox_return": s["unbox_return_functions"],
                "rpc_wall_s": s["rpc_wall_time_s"],
            }
            per_program.append(row)
            totals["functions"] += row["functions"]
            totals["verified"] += row["verified"]
            totals["repairs"] += row["repairs"]
            totals["alloc_sites"] += row["alloc_sites"]
            totals["stack"] += row["stack"]
            totals["arena"] += row["arena"]
            totals["reuse"] += row["reuse"]
            totals["heap"] += row["heap"]
            totals["eliminated"] += row["eliminated"]
            totals["total_params"] += row["total_params"]
            totals["borrowed_params"] += row["borrowed_params"]
            totals["unbox_return"] += row["unbox_return"]

    total_wall = time.perf_counter() - t_all
    totals["rpc_wall_s"] = round(total_wall, 3)
    totals["verify_pass_pct"] = (
        round(100.0 * totals["verified"] / totals["functions"], 2)
        if totals["functions"] > 0
        else 100.0
    )
    totals["elim_pct"] = (
        round(100.0 * totals["eliminated"] / totals["alloc_sites"], 2)
        if totals["alloc_sites"] > 0
        else 0.0
    )
    totals["borrowed_pct"] = (
        round(100.0 * totals["borrowed_params"] / totals["total_params"], 2)
        if totals["total_params"] > 0
        else 0.0
    )

    return {
        "input": str(path),
        "programs": per_program,
        "totals": totals,
    }


def format_audit_markdown(audit: Dict[str, Any]) -> str:
    """Format an `audit_milo_jsonl` result as a crisp Markdown summary table."""
    lines = [
        "| Program | Fns | Heap Allocs | Stack | Arena | Reuse | Eliminated (%) | Borrowed Params (%) | Unbox Ret | Verified | RPC (s) |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in list(audit["programs"]) + [audit["totals"]]:
        prog = f"**{row['program']}**" if row["program"] == "TOTAL" else row["program"]
        elim_str = f"{row['eliminated']} ({row['elim_pct']:.1f}%)"
        borr_str = f"{row['borrowed_params']}/{row['total_params']} ({row['borrowed_pct']:.1f}%)"
        ver_str = f"{row['verify_pass_pct']:.1f}%"
        lines.append(
            f"| {prog} | {row['functions']} | {row['alloc_sites']} | {row['stack']} | "
            f"{row['arena']} | {row['reuse']} | {elim_str} | {borr_str} | "
            f"{row['unbox_return']} | {ver_str} | {row['rpc_wall_s']:.2f}s |"
        )
    return "\n".join(lines)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Level-3 Phase B MemoryPlan Advisor & Milo Allocation-Elimination Auditor"
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_PURE_COSTS_JSONL,
        help="Path to Milo M5 pure_costs.jsonl",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional path to write whole-program MemoryPlan JSON",
    )
    parser.add_argument(
        "--audit-milo",
        action="store_true",
        help="Run grouped allocation-elimination audit across Milo benchmark programs",
    )
    parser.add_argument(
        "--all-programs",
        action="store_true",
        help="In --audit-milo mode, include all programs in the JSONL (not just the 6 benchmarks)",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print JSON output instead of Markdown table in --audit-milo mode",
    )
    parser.add_argument(
        "--verifier-bin",
        type=Path,
        default=None,
        help="Path to Rust verifier binary",
    )
    args = parser.parse_args(argv)

    if args.audit_milo:
        progs = None if args.all_programs else BENCHMARK_PROGRAMS
        audit = audit_milo_jsonl(
            args.input,
            verifier_bin=args.verifier_bin,
            programs=progs,
        )
        if args.json:
            print(json.dumps(audit, indent=2))
        else:
            print(format_audit_markdown(audit))
        if args.output is not None:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
        return 0

    records: List[Dict[str, Any]] = []
    with args.input.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    plan_doc = generate_memory_plan(records, verifier_bin=args.verifier_bin)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(plan_doc, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(plan_doc["summary"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
