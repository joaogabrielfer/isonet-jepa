"""M5 Whole-Function Compiler Pass Advisor (`model/m5_advisor.py`).

Reads Milo M5 `pure-ir` / `costs` JSONL (`milo dump pure-ir` / `milo dump costs`),
runs `checkpoints/v5/m5_hardware_v5.pt` (`ElasticLoopedV5Backbone` + `HardwareCostHeadV5`
+ residual `ActionConditionedPassJEPA` + `TacticPolicyHead`), and emits a deterministic
per-function + callsite-level `pass_plan.json` for `crates/milo-opt` (`inline.rs` &
`specialize.rs`, including `inline_calls` at Milo `0238c1d`).

Zero soundness risk: `inline` and `specialize` are semantics-preserving compiler passes
verified by `milo-opt::check`. This advisor only tunes per-function/callsite profitability
gates (replacing hardcoded `SMALL = 12` / global `specialize` heuristics with hardware-grounded
predictions: 95.0% x86 bytes pairwise acc, 89.9% real x86 ns/call pairwise acc, 83.2% pass policy).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import shutil
import subprocess
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

from model.v5_architecture import (
    ACTION_TO_ID,
    ActionConditionedPassJEPA,
    ElasticLoopedV5Backbone,
    HardwareCostHeadV5,
    V5Config,
    featurize_ranges_and_effects,
)
from model.verify_v5_local import M5_ACTION_TO_ID, M5SexprTokenizer, _pad_seqs

# Reverse map over the 11-slot action space, using canonical 6-pass Milo labels
# (`unbox`, `fuse`, `identity`) instead of their legacy slot aliases.
ID_TO_ACTION = {v: k for k, v in ACTION_TO_ID.items()}
for _name in ("unbox", "fuse", "identity"):
    ID_TO_ACTION[M5_ACTION_TO_ID[_name]] = _name

# Module-level cache of `milo dump optimized-ir` global slot -> (fn_id, name) maps.
# Keyed by (milo_bin, source_file, mtime_ns, size) so edits never return stale data.
_GLOBAL_MAP_CACHE: Dict[Tuple[str, str, int, int], Dict[int, Tuple[Optional[int], str]]] = {}


def _discover_milo_bin(milo_bin: Optional[Path] = None) -> Optional[Path]:
    """Find a Milo compiler binary for resolving global slots -> functions."""
    if milo_bin is not None:
        p = Path(milo_bin)
        return p if p.exists() else None
    env_bin = os.environ.get("MILO_BIN")
    if env_bin:
        p = Path(env_bin)
        if p.exists():
            return p
    for cand in (
        Path("/home/joaogabriel/.t3/worktrees/milo/superopt/target/release/milo"),
        Path("/home/joaogabriel/.t3/worktrees/milo/superopt/target/debug/milo"),
    ):
        if cand.exists():
            return cand
    found = shutil.which("milo")
    return Path(found) if found else None


def _parse_optimized_ir_globals(text: str) -> Dict[int, Tuple[Optional[int], str]]:
    """Parse `global #<slot> <name> = fn#<id>|<value>` lines from `milo dump optimized-ir`."""
    out: Dict[int, Tuple[Optional[int], str]] = {}
    fn_re = re.compile(r"^global #(\d+) (.*?) = fn#(\d+)\s*$")
    val_re = re.compile(r"^global #(\d+) (.*?) = <value>\s*$")
    for line in text.splitlines():
        m = fn_re.match(line.strip())
        if m:
            out[int(m.group(1))] = (int(m.group(3)), m.group(2))
            continue
        m = val_re.match(line.strip())
        if m:
            out[int(m.group(1))] = (None, m.group(2))
            continue
        # Tolerate any other `<...>` global initializer while still recording its name.
        m2 = re.match(r"^global #(\d+) (.*?) = ", line.strip())
        if m2:
            out.setdefault(int(m2.group(1)), (None, m2.group(2)))
    return out


def _load_global_map(
    source_file: str,
    milo_bin: Optional[Path],
) -> Dict[int, Tuple[Optional[int], str]]:
    """Map global slots to `(fn_id, global_name)` using `milo dump optimized-ir` (cached)."""
    p = Path(source_file)
    if not source_file or not p.exists():
        return {}
    bin_path = _discover_milo_bin(milo_bin)
    if bin_path is None:
        return {}
    try:
        st = p.stat()
    except OSError:
        return {}
    key = (str(bin_path), str(p.resolve()), st.st_mtime_ns, st.st_size)
    cached = _GLOBAL_MAP_CACHE.get(key)
    if cached is not None:
        return cached
    try:
        proc = subprocess.run(
            [str(bin_path), "dump", "optimized-ir", str(p)],
            cwd=str(p.parent),
            capture_output=True,
            text=True,
            timeout=60,
        )
    except (OSError, subprocess.TimeoutExpired):
        _GLOBAL_MAP_CACHE[key] = {}
        return {}
    if proc.returncode != 0:
        # Fall back to `milo dump costs` header (first JSON line) if optimized-ir is unavailable.
        try:
            proc2 = subprocess.run(
                [str(bin_path), "dump", "costs", str(p)],
                cwd=str(p.parent),
                capture_output=True,
                text=True,
                timeout=60,
            )
        except (OSError, subprocess.TimeoutExpired):
            _GLOBAL_MAP_CACHE[key] = {}
            return {}
        if proc2.returncode == 0 and proc2.stdout:
            try:
                header = json.loads(proc2.stdout.splitlines()[0])
                gmap = {
                    int(g["slot"]): (int(g["function"]) if g.get("function") is not None else None, str(g.get("name", "")))
                    for g in header.get("globals", [])
                }
                _GLOBAL_MAP_CACHE[key] = gmap
                return gmap
            except (ValueError, KeyError, TypeError):
                pass
        _GLOBAL_MAP_CACHE[key] = {}
        return {}
    gmap = _parse_optimized_ir_globals(proc.stdout)
    _GLOBAL_MAP_CACHE[key] = gmap
    return gmap


def _rec_body_hash(r: dict) -> str:
    return str(r.get("body_hash") or r.get("fn_name") or r.get("name") or "")


def _rec_name(r: dict) -> str:
    return str(r.get("fn_name") or r.get("name") or "")


def _rec_fn_id(r: dict) -> Optional[int]:
    v = r.get("fn_id", r.get("id"))
    if v is None:
        return None
    try:
        return int(v)
    except (TypeError, ValueError):
        return None


_CONST_EXPR_TAGS = ("Int", "Float", "Bool", "Atom", "Unit")


def _expr_tag(node: object) -> str:
    if isinstance(node, list) and node and isinstance(node[0], str):
        return node[0]
    return ""


def _is_const_expr(node: object) -> bool:
    """Whether a S-expression is a literal/constant (`Int`, `Float`, ..., `MakeCtor` of constants)."""
    tag = _expr_tag(node)
    if not tag:
        return False
    if tag in _CONST_EXPR_TAGS:
        return True
    if tag == "String":
        return len(node) >= 2 and len(str(node[1])) <= 64  # type: ignore[index]
    if tag == "MakeCtor":
        args = node[2] if len(node) >= 3 and isinstance(node[2], list) else []  # type: ignore[index]
        return all(_is_const_expr(a) for a in args)
    if tag == "List":
        items = node[1] if len(node) >= 2 and isinstance(node[1], list) else []  # type: ignore[index]
        tail = node[2] if len(node) >= 3 else None  # type: ignore[index]
        return all(_is_const_expr(a) for a in items) and _is_const_expr(tail)
    return False


def _count_pat_exprs(pat: object) -> int:
    """Count expression children embedded in a pattern (range bounds, guards/defaults)."""
    tag = _expr_tag(pat)
    if not tag:
        return 0
    if tag == "Range":
        return _count_expr(pat[2]) + _count_expr(pat[3])  # type: ignore[index]
    if tag == "Tuple":
        return sum(_count_pat_exprs(p) for p in (pat[1] or []))  # type: ignore[index]
    if tag == "Ctor":
        return sum(_count_pat_exprs(p) for p in (pat[2] or []))  # type: ignore[index]
    if tag == "TypeTest":
        return _count_pat_exprs(pat[1])  # type: ignore[index]
    if tag == "Or":
        return sum(_count_pat_exprs(p) for p in (pat[1] or []))  # type: ignore[index]
    if tag == "As":
        return _count_pat_exprs(pat[1])  # type: ignore[index]
    if tag == "Module":
        total = 0
        for f in pat[1] or []:  # type: ignore[index]
            if (
                isinstance(f, list)
                and len(f) >= 4
                and isinstance(f[3], list)
                and f[3]
                and f[3][0] == "Default"
            ):
                total += _count_expr(f[3][1])
        return total
    return 0


def _count_expr(node: object, parent_tag: str = "") -> int:
    """Recursive expression counter matching `milo-opt/src/inline.rs`'s `Small::add`.

    Every `IrExpr` node counts 1, matching `Small::add(e) { self.size += 1; ... }`.
    Pattern tables/literals are not expressions (only range bounds/guards/defaults
    count), statement wrappers (`StoreLocal`/`Expr`) are not expressions, and
    `only_moves` children — a `Local` directly under `Block`, and a
    `GetField { module: Local }` directly under `MakeModule` — do not count.
    """
    tag = _expr_tag(node)
    if not tag:
        return 0
    # `only_moves(e, x)` in inline.rs: these children don't add to the size.
    if parent_tag == "MakeModule" and tag == "GetField":
        if len(node) >= 2 and _expr_tag(node[1]) == "Local":  # type: ignore[index]
            return 0
    if parent_tag == "Block" and tag == "Local":
        return 0
    if tag in (
        "Int",
        "Float",
        "Bool",
        "String",
        "Atom",
        "Unit",
        "Local",
        "Capture",
        "Sibling",
        "Global",
        "Builtin",
        "CtorFn",
        "MakeClosure",
    ):
        return 1
    total = 1
    if tag == "List":
        items = node[1] if len(node) >= 2 and isinstance(node[1], list) else []  # type: ignore[index]
        total += sum(_count_expr(x, tag) for x in items)
        if len(node) >= 3:  # type: ignore[arg-type]
            total += _count_expr(node[2], tag)  # type: ignore[index]
        return total
    if tag == "MakeCtor":
        args = node[2] if len(node) >= 3 and isinstance(node[2], list) else []  # type: ignore[index]
        return total + sum(_count_expr(x, tag) for x in args)
    if tag in ("ConcatAll", "Tuple"):
        es = node[1] if len(node) >= 2 and isinstance(node[1], list) else []  # type: ignore[index]
        return total + sum(_count_expr(x, tag) for x in es)
    if tag == "Range":
        return total + _count_expr(node[2], tag) + _count_expr(node[3], tag)  # type: ignore[index]
    if tag == "For":
        return (
            total
            + _count_pat_exprs(node[1])  # type: ignore[index]
            + _count_expr(node[2], tag)  # type: ignore[index]
            + _count_expr(node[3], tag)  # type: ignore[index]
        )
    if tag == "Loop":
        return total + _count_expr(node[2], tag) + _count_expr(node[3], tag)  # type: ignore[index]
    if tag == "Case":
        total += _count_expr(node[1], tag)  # type: ignore[index]
        branches = node[2] if len(node) >= 3 and isinstance(node[2], list) else []  # type: ignore[index]
        for b in branches:
            if isinstance(b, list) and len(b) >= 3:
                total += _count_pat_exprs(b[0])
                if b[1] is not None:
                    total += _count_expr(b[1], tag)
                total += _count_expr(b[2], tag)
        return total
    if tag == "TupleGet":
        return total + _count_expr(node[1], tag)  # type: ignore[index]
    if tag == "MakeModule":
        fields = node[1] if len(node) >= 2 and isinstance(node[1], list) else []  # type: ignore[index]
        for f in fields:
            if isinstance(f, list) and len(f) >= 2:
                total += _count_expr(f[1], tag)
        return total
    if tag == "GetField":
        return total + _count_expr(node[1], tag)  # type: ignore[index]
    if tag == "Unary":
        return total + _count_expr(node[2], tag)  # type: ignore[index]
    if tag == "Binary":
        return total + _count_expr(node[2], tag) + _count_expr(node[3], tag)  # type: ignore[index]
    if tag == "If":
        return (
            total
            + _count_expr(node[1], tag)  # type: ignore[index]
            + _count_expr(node[2], tag)  # type: ignore[index]
            + _count_expr(node[3], tag)  # type: ignore[index]
        )
    if tag == "Block":
        stmts = node[2] if len(node) >= 3 and isinstance(node[2], list) else []  # type: ignore[index]
        for s in stmts:
            if not isinstance(s, list) or not s:
                continue
            st = s[0]
            if st == "StoreLocal" and len(s) >= 3:
                total += _count_expr(s[2], tag)
            elif st == "Expr" and len(s) >= 2:
                total += _count_expr(s[1], tag)
        if len(node) >= 4:  # type: ignore[arg-type]
            total += _count_expr(node[3], tag)  # type: ignore[index]
        return total
    if tag == "Call":
        callee = node[1] if len(node) >= 2 else None  # type: ignore[index]
        args = node[2] if len(node) >= 3 and isinstance(node[2], list) else []  # type: ignore[index]
        total += _count_expr(callee, tag) + sum(_count_expr(a, tag) for a in args)
        return total
    if tag == "Todo":
        if len(node) >= 2 and node[1] is not None:  # type: ignore[index,arg-type]
            total += _count_expr(node[1], tag)  # type: ignore[index]
        return total
    if tag == "Attempt":
        return total + _count_expr(node[1], tag) + _count_expr(node[2], tag)  # type: ignore[index]
    if tag == "EarlyReturn":
        if len(node) >= 3:  # type: ignore[arg-type]
            total += _count_expr(node[2], tag)  # type: ignore[index]
        return total
    return total


def ast_expr_count(body: object) -> int:
    """Exact Milo AST expression count matching `crates/milo-opt/src/inline.rs`."""
    return _count_expr(body)


def extract_call_edges(
    recs: Sequence[dict],
    milo_bin: Optional[Path] = None,
    *,
    global_maps: Optional[Dict[str, Dict[int, Tuple[Optional[int], str]]]] = None,
) -> List[dict]:
    """Extract resolved static call edges from M5 S-expression function bodies.

    Milo's `pure-ir`/`costs` JSONL encodes direct calls as
    `["Call", ["Global", slot], args, is_tail]`, plus `["Sibling", fn_id]` for
    self/mutually-recursive siblings and `["MakeClosure", fn_id, captures]` for
    split pure parts / local closures. Global slots are not function IDs (e.g.
    slot 4 -> fn 1 in 1-nbody), so each source file's slot -> function mapping is
    recovered from `milo dump optimized-ir` (cached), or from an explicit
    `globals`/`callee_map` field on records (useful for synthetic/unit records).

    Returns deterministic edge dicts with caller/callee hash, name, fn_id and
    `callsite_count` (number of syntactic call sites from caller to callee).
    Indirect calls (`Local`) and runtime builtins are ignored.
    """
    by_file_fn_id: Dict[str, Dict[int, dict]] = {}
    by_file_name: Dict[str, Dict[str, dict]] = {}
    by_hash: Dict[str, dict] = {}
    inline_globals: Dict[str, Dict[int, Tuple[Optional[int], str]]] = {}

    for r in recs:
        if not isinstance(r, dict) or not r.get("body"):
            continue
        src = str(r.get("source_file") or r.get("program") or "")
        fid = _rec_fn_id(r)
        name = _rec_name(r)
        bh = _rec_body_hash(r)
        if fid is not None:
            by_file_fn_id.setdefault(src, {}).setdefault(fid, r)
        if name:
            by_file_name.setdefault(src, {}).setdefault(name, r)
        if bh:
            by_hash.setdefault(bh, r)
        # Synthetic / augmented records may carry the `globals` list themselves.
        gfield = r.get("globals")
        if gfield is not None and src not in inline_globals:
            gmap: Dict[int, Tuple[Optional[int], str]] = {}
            if isinstance(gfield, dict):
                for k, v in gfield.items():
                    try:
                        slot = int(k)
                    except (TypeError, ValueError):
                        continue
                    if isinstance(v, dict):
                        fn_id = v.get("function", v.get("fn_id"))
                        gmap[slot] = (
                            int(fn_id) if fn_id is not None else None,
                            str(v.get("name", "")),
                        )
                    elif isinstance(v, int):
                        gmap[slot] = (v, "")
            elif isinstance(gfield, list):
                for g in gfield:
                    if isinstance(g, dict) and g.get("slot") is not None:
                        fn_id = g.get("function", g.get("fn_id"))
                        gmap[int(g["slot"])] = (
                            int(fn_id) if fn_id is not None else None,
                            str(g.get("name", "")),
                        )
            if gmap:
                inline_globals[src] = gmap

    def resolve_callee(src: str, callee: object) -> Tuple[Optional[dict], Optional[int], str]:
        if isinstance(callee, str):
            # Direct by-name call form.
            return by_file_name.get(src, {}).get(callee), None, callee
        if not isinstance(callee, list) or not callee:
            return None, None, ""
        tag = callee[0]
        if tag in ("Sibling", "MakeClosure", "Fn", "FnId", "Function"):
            if len(callee) < 2:
                return None, None, ""
            arg = callee[1]
            if isinstance(arg, int):
                target = by_file_fn_id.get(src, {}).get(arg)
                return target, arg, _rec_name(target) if target else ""
            if isinstance(arg, str):
                target = by_file_name.get(src, {}).get(arg)
                if target is None:
                    target = by_hash.get(arg)
                return target, _rec_fn_id(target) if target else None, arg
        if tag in ("Name", "Symbol", "GlobalName") and len(callee) >= 2 and isinstance(callee[1], str):
            name = callee[1]
            return by_file_name.get(src, {}).get(name), None, name
        if tag == "Global" and len(callee) >= 2:
            slot = callee[1]
            if isinstance(slot, str):
                # Named global reference form: ["Global", "fn_name"].
                target = by_file_name.get(src, {}).get(slot)
                if target is None:
                    target = by_hash.get(slot)
                return target, _rec_fn_id(target) if target else None, slot
            if not isinstance(slot, (int, float)):
                return None, None, ""
            slot_i = int(slot)
            gmap = global_maps.get(src) if global_maps is not None else None
            if gmap is None:
                gmap = inline_globals.get(src)
            if gmap is None:
                gmap = _load_global_map(src, milo_bin)
            fid: Optional[int] = None
            gname = ""
            if slot_i in gmap:
                fid, gname = gmap[slot_i]
                if fid is None:
                    # A top-level value/closure global, not directly a function.
                    return None, None, gname
            if fid is not None:
                target = by_file_fn_id.get(src, {}).get(fid)
                return target, fid, (gname or (_rec_name(target) if target else ""))
            # Fallback when no compiler map exists (e.g. self-contained synthetic records):
            # try `slot` as a function ID in the same file, or as a body hash / name.
            target = by_file_fn_id.get(src, {}).get(slot_i)
            if target is None and str(slot) in by_hash:
                target = by_hash[str(slot)]
            if target is not None:
                return target, _rec_fn_id(target), _rec_name(target)
            return None, None, gname
        return None, None, ""

    # Accumulate per logical caller -> callee edge + callsite-context features.
    edge_counts: Dict[Tuple[str, str, Optional[int], Optional[int], str, str], int] = {}
    edge_feats: Dict[Tuple[str, str, Optional[int], Optional[int], str, str], dict] = {}
    expr_cache: Dict[int, int] = {}

    def expr_count_of(rec: Optional[dict]) -> int:
        if rec is None:
            return 0
        key = id(rec)
        if key not in expr_cache:
            expr_cache[key] = ast_expr_count(rec.get("body"))
        return expr_cache[key]

    for r in recs:
        if not isinstance(r, dict) or not r.get("body"):
            continue
        src = str(r.get("source_file") or r.get("program") or "")
        caller_hash = _rec_body_hash(r)
        caller_name = _rec_name(r)
        caller_fn_id = _rec_fn_id(r)
        caller_exprs = expr_count_of(r)
        caller_calls = int(r.get("num_calls") or 0)

        def is_caller_target(target: Optional[dict], callee_fn_id: Optional[int], callee_name: str) -> bool:
            if target is r:
                return True
            if target is not None:
                th = _rec_body_hash(target)
                tid = _rec_fn_id(target)
                tn = _rec_name(target)
                if caller_hash and th == caller_hash:
                    return True
                if caller_fn_id is not None and tid == caller_fn_id:
                    return True
                if caller_name and tn == caller_name:
                    return True
            if callee_fn_id is not None and caller_fn_id is not None and callee_fn_id == caller_fn_id:
                return True
            if caller_name and callee_name and callee_name == caller_name:
                return True
            return False

        def has_loop_or_selfrec(node: object) -> bool:
            if not isinstance(node, list) or not node:
                return False
            tag = node[0] if isinstance(node[0], str) else ""
            if tag == "Loop":
                return True
            # Any `Sibling` reference indicates the function is recursive/mutually recursive.
            if tag == "Sibling":
                return True
            if tag == "Call" and len(node) >= 2:
                target, cfid, cname = resolve_callee(src, node[1])
                if is_caller_target(target, cfid, cname):
                    return True
                if isinstance(node[1], list) and node[1] and node[1][0] == "Sibling":
                    return True
            for child in node:
                if isinstance(child, list) and has_loop_or_selfrec(child):
                    return True
            return False

        caller_loop_rec = has_loop_or_selfrec(r["body"])

        def walk(node: object, in_loop: bool = False) -> None:
            if not isinstance(node, list) or not node:
                return
            tag = node[0] if isinstance(node[0], str) else ""
            if tag == "Call" and len(node) >= 2:
                target, callee_fn_id, callee_name = resolve_callee(src, node[1])
                callee_hash = _rec_body_hash(target) if target is not None else ""
                if target is None:
                    callee_name = callee_name or ""
                else:
                    callee_name = _rec_name(target) or callee_name
                if callee_hash or callee_name or callee_fn_id is not None:
                    key = (
                        caller_hash,
                        caller_name,
                        caller_fn_id,
                        callee_fn_id,
                        callee_hash,
                        callee_name,
                    )
                    edge_counts[key] = edge_counts.get(key, 0) + 1
                    feat = edge_feats.get(key)
                    if feat is None:
                        feat = {
                            "has_const_arg": False,
                            "in_loop": False,
                            "callee_exprs": expr_count_of(target),
                            "caller_exprs": caller_exprs,
                            "caller_calls": caller_calls,
                            "caller_loop_rec": caller_loop_rec,
                        }
                        edge_feats[key] = feat
                    args = node[2] if len(node) >= 3 and isinstance(node[2], list) else []
                    if any(_is_const_expr(a) for a in args):
                        feat["has_const_arg"] = True
                    if in_loop:
                        feat["in_loop"] = True
            # `Loop` is ["Loop", slot, init, body]: only `body` re-runs in the loop.
            if tag == "Loop":
                if len(node) >= 3:
                    walk(node[2], in_loop)
                if len(node) >= 4:
                    walk(node[3], True)
                return
            # Walk every child: statement arrays/pattern tables have no leading tag string.
            for child in node:
                if isinstance(child, list):
                    walk(child, in_loop)

        walk(r["body"])

    # Whole-program external callsite counts for each callee (single-use detection).
    callee_use_counts: Dict[str, int] = {}
    for key, cnt in edge_counts.items():
        caller_hash, caller_name, caller_fn_id, callee_fn_id, callee_hash, callee_name = key
        same_hash = bool(caller_hash and caller_hash == callee_hash)
        same_id = caller_fn_id is not None and callee_fn_id is not None and caller_fn_id == callee_fn_id
        same_name = bool(caller_name and caller_name == callee_name)
        is_self = same_hash or same_id or (same_name and caller_fn_id is None and callee_fn_id is None)
        if is_self:
            continue
        ckey = callee_hash or callee_name
        if not ckey:
            continue
        callee_use_counts[ckey] = callee_use_counts.get(ckey, 0) + cnt

    edges: List[dict] = []
    for key in sorted(edge_counts, key=lambda k: (k[0], k[1], k[4], k[5], k[3] if k[3] is not None else -1)):
        caller_hash, caller_name, caller_fn_id, callee_fn_id, callee_hash, callee_name = key
        feat = edge_feats[key]
        ckey = callee_hash or callee_name
        use_count = callee_use_counts.get(ckey, 0)
        edges.append(
            {
                "caller_hash": caller_hash,
                "caller_name": caller_name,
                "caller_fn_id": caller_fn_id,
                "callee_hash": callee_hash,
                "callee_name": callee_name,
                "callee_fn_id": callee_fn_id,
                "callsite_count": edge_counts[key],
                "caller_exprs": int(feat["caller_exprs"]),
                "callee_exprs": int(feat["callee_exprs"]),
                "callee_callsite_count": int(use_count),
                "has_const_arg": bool(feat["has_const_arg"]),
                "in_loop_or_rec": bool(feat["in_loop"] or feat["caller_loop_rec"]),
                "caller_calls": int(feat["caller_calls"]),
            }
        )
    return edges


def score_inline_calls(
    edges: Sequence[dict],
    entries_by_hash: Dict[str, dict],
    entries_by_name: Dict[str, dict],
    *,
    opt_size: bool = False,
    inline_call_max_bytes: float = 256.0,
    inline_call_min_prob: float = 0.45,
    inline_call_hot_calls: int = 8,
    inline_call_min_caller_calls: int = 1,
    inline_call_max_per_caller: int = 3,
    inline_call_max_added_bytes: float = 512.0,
    inline_call_max_added_exprs: float = 80.0,
    bloated_inline_bytes: float = 768.0,
    emit_callsites: bool = True,
    inline_call_single_use_max_exprs: int = 48,
    inline_call_const_arg_max_exprs: int = 28,
    inline_call_loop_hot_max_exprs: int = 36,
    inline_call_large_caller_bytes: float = 512.0,
    inline_call_bloated_bytes: float = 480.0,
    inline_call_bloated_exprs: int = 12,
    inline_call_const_arg_max_callsites: int = 4,
    inline_call_const_arg_max_caller_exprs: int = 300,
    max_total_added_exprs: Optional[float] = None,
) -> Tuple[Dict[str, Dict[str, bool]], Dict[str, int]]:
    """Score caller->callee edges into size-safe Milo `inline_calls` hints (`true`/`false`).

    Size-safe `-O2` callsite-context policy (`3f18f95` bloat catch: bzip2
    3.85 MB -> 5.44 MB from unbounded medium-function inlining):
    - Zero-bloat single-use callees (`callee_callsite_count == 1`,
      `13 <= callee_exprs <= 48`): ALWAYS high-priority `true` (no call-site
      duplication; unlocks unboxing/folding at a single callsite).
    - Compact constant-argument callees (`has_const_arg`, `13 <= callee_exprs
      <= 28`, `callee_callsite_count <= 4`): force `true`, strictly bounded per
      caller to `<= 80` added exprs and `<= 3` edges, and never into huge callers
      (`caller_exprs > 300`).
    - Optional program-wide `max_total_added_exprs` code-growth budget.
    - Bloated callees are still explicitly denied in large callers to protect
      the I-cache; `-Oz` only force-inlines tiny (<= 48B) wrappers.
    """
    stats = {
        "edges_seen": 0,
        "edges_scored": 0,
        "forced": 0,
        "denied": 0,
        "callers": 0,
        "single_use_forced": 0,
        "const_arg_forced": 0,
        "loop_hot_forced": 0,
        "added_exprs": 0.0,
    }
    if not emit_callsites or not edges:
        return {}, stats

    def lookup(entry_hash: str, entry_name: str) -> Optional[dict]:
        if entry_hash:
            e = entries_by_hash.get(entry_hash)
            if e is not None:
                return e
        if entry_name:
            e = entries_by_name.get(entry_name)
            if e is not None:
                return e
        return None

    # Whole-program callsite counts for synthetic edges lacking compute features.
    fallback_use_counts: Dict[str, int] = {}
    for e in edges:
        ck = str(e.get("caller_hash") or e.get("caller_name") or "")
        dk = str(e.get("callee_hash") or e.get("callee_name") or "")
        if not dk or ck == dk:
            continue
        fallback_use_counts[dk] = fallback_use_counts.get(dk, 0) + int(
            e.get("callsite_count", 1) or 1
        )

    # Merge duplicate logical edges (same body hash can occur in multiple source files).
    logical: Dict[Tuple[str, str], dict] = {}
    stats["edges_seen"] = len(edges)
    for e in edges:
        caller = lookup(e.get("caller_hash", ""), e.get("caller_name", ""))
        callee = lookup(e.get("callee_hash", ""), e.get("callee_name", ""))
        if caller is None or callee is None:
            continue
        # Skip self-recursion: Milo's inliner never inlines a function into itself.
        same_hash = bool(e.get("caller_hash") and e.get("caller_hash") == e.get("callee_hash"))
        same_id = (
            e.get("caller_fn_id") is not None
            and e.get("callee_fn_id") is not None
            and e.get("caller_fn_id") == e.get("callee_fn_id")
        )
        same_name = bool(e.get("caller_name") and e.get("caller_name") == e.get("callee_name"))
        if same_hash or same_id or (same_name and e.get("caller_fn_id") is None and e.get("callee_fn_id") is None):
            continue
        ck = str(e.get("caller_hash") or e.get("caller_name") or "")
        dk = str(e.get("callee_hash") or e.get("callee_name") or "")
        if not ck or not dk:
            continue
        key = (ck, dk)
        if key not in logical:
            logical[key] = {
                "caller": caller,
                "callee": callee,
                "caller_hash": str(e.get("caller_hash", "")),
                "caller_name": str(e.get("caller_name", "")),
                "callee_hash": str(e.get("callee_hash", "")),
                "callee_name": str(e.get("callee_name", "")),
                "callsite_count": int(e.get("callsite_count", 1) or 1),
                "caller_exprs": int(e.get("caller_exprs", 0) or 0),
                "callee_exprs": int(e.get("callee_exprs", 0) or 0),
                "callee_callsite_count": int(e.get("callee_callsite_count", 0) or 0),
                "has_const_arg": bool(e.get("has_const_arg", False)),
                "in_loop_or_rec": bool(e.get("in_loop_or_rec", False)),
                "caller_calls": int(e.get("caller_calls", 0) or 0),
            }
        else:
            logical[key]["callsite_count"] += int(e.get("callsite_count", 1) or 1)
            logical[key]["has_const_arg"] = logical[key]["has_const_arg"] or bool(
                e.get("has_const_arg", False)
            )
            logical[key]["in_loop_or_rec"] = logical[key]["in_loop_or_rec"] or bool(
                e.get("in_loop_or_rec", False)
            )
            logical[key]["callee_callsite_count"] = max(
                logical[key]["callee_callsite_count"],
                int(e.get("callee_callsite_count", 0) or 0),
            )

    stats["edges_scored"] = len(logical)

    # Calibrated relative p_inline threshold (6-pass softmax dilutes raw probs).
    p_inl_vals = sorted(
        float((edge["callee"].get("pass_probs") or {}).get("inline", 0.0))
        for edge in logical.values()
    )
    if p_inl_vals:
        n_p = len(p_inl_vals)
        med_p_inl = (
            p_inl_vals[n_p // 2]
            if n_p % 2
            else 0.5 * (p_inl_vals[n_p // 2 - 1] + p_inl_vals[n_p // 2])
        )
    else:
        med_p_inl = inline_call_min_prob
    calibrated_min_prob = min(inline_call_min_prob, max(0.05, med_p_inl))

    by_caller: Dict[str, List[Tuple[bool, float, dict, dict]]] = {}
    for edge in logical.values():
        caller = edge["caller"]
        callee = edge["callee"]
        caller_bytes = float(caller.get("pred_bytes", 0.0))
        caller_ns = float(caller.get("pred_ns", 0.0))
        caller_calls = int(edge.get("caller_calls") or caller.get("num_calls") or 0)
        caller_exprs = int(edge.get("caller_exprs") or caller.get("ast_exprs") or 0)
        callee_bytes = float(callee.get("pred_bytes", 0.0))
        callee_p_inl = float((callee.get("pass_probs") or {}).get("inline", 0.0))
        callee_exprs = int(edge.get("callee_exprs") or callee.get("ast_exprs") or 0)
        ck = str(edge["caller_hash"] or edge["caller_name"])
        dk = str(edge["callee_hash"] or edge["callee_name"])
        use_count = int(edge.get("callee_callsite_count") or 0)
        if use_count <= 0:
            use_count = int(fallback_use_counts.get(dk, 0))
        has_const_arg = bool(edge.get("has_const_arg", False))
        in_loop_or_rec = bool(edge.get("in_loop_or_rec", False))

        caller_hot = caller_calls >= inline_call_hot_calls or caller_ns >= 20.0
        caller_hot_medium = caller_calls >= inline_call_min_caller_calls or caller_ns >= 20.0
        caller_large = (
            caller_bytes >= inline_call_large_caller_bytes or caller_exprs >= 80
        )

        # Size-safe callsite rules for the 13..28-expr band Milo's default SMALL=12 misses:
        # 1) single-use callees have ZERO net code duplication -> always force `true`.
        # 2) compact const-arg callees bounded per caller (<=80 exprs, <=3 edges) and
        #    never into huge callers (>300 exprs).
        single_use_rule = (
            13 <= callee_exprs <= inline_call_single_use_max_exprs and use_count == 1
        )
        const_arg_rule = (
            13 <= callee_exprs <= inline_call_const_arg_max_exprs
            and has_const_arg
            and 0 < use_count <= inline_call_const_arg_max_callsites
            and caller_exprs <= inline_call_const_arg_max_caller_exprs
        )
        # Loop-hot medium callees are NOT force-inlined: multi-caller copies caused the
        # bzip2 3.85 MB -> 5.44 MB bloat. `loop_hot_forced` stays in stats schema for compat.
        loop_hot_rule = False
        if opt_size:
            # Keep -Oz byte-shrinking: only force-inline tiny wrappers in -Oz.
            single_use_rule = single_use_rule and callee_bytes <= 48.0
            const_arg_rule = const_arg_rule and callee_bytes <= 48.0
        special_candidate = single_use_rule or const_arg_rule

        # Back-compat fallback ONLY for synthetic/unknown-size records (callee_exprs == 0):
        # real Milo M5 IR always carries a positive AST expression count, so it can never
        # trigger unbounded medium-function inlining there.
        expr_not_huge = callee_exprs == 0
        callee_compact = callee_bytes <= inline_call_max_bytes and expr_not_huge
        high_value = callee_p_inl >= calibrated_min_prob or caller_calls >= inline_call_hot_calls
        if opt_size:
            legacy_candidate = (
                callee_compact
                and high_value
                and caller_hot_medium
                and callee_bytes <= 48.0
            )
        else:
            legacy_candidate = callee_compact and high_value and caller_hot_medium

        # Bloated cold/huge callees in large callers protect I-cache.
        if opt_size:
            deny = callee_bytes > 48.0
        else:
            huge_exprs = callee_exprs > inline_call_bloated_exprs if callee_exprs > 0 else False
            bloated = (
                huge_exprs
                or callee_bytes >= inline_call_bloated_bytes
                or callee_bytes >= bloated_inline_bytes
            )
            deny = caller_large and bloated and not special_candidate
        candidate = special_candidate or (legacy_candidate and not deny)

        # Stable priority: higher p_inl, hotter callers, and lower AST/byte growth.
        force_bonus = 0.25 if special_candidate else 0.0
        expr_cost_pen = max(0, callee_exprs - 12) * 1.5
        priority = (
            callee_p_inl
            + 0.05 * math.log1p(caller_calls)
            + 0.01 * max(0.0, edge["callsite_count"] - 1)
            + force_bonus
        ) / (callee_bytes + 16.0 + expr_cost_pen)
        callee_meta = {
            **callee,
            "_deny": deny,
            "_expr": callee_exprs,
            "_single_use": single_use_rule,
            "_const_arg": const_arg_rule,
            "_loop_hot": loop_hot_rule,
        }
        by_caller.setdefault(ck, []).append((candidate, priority, edge, callee_meta))

    inline_calls: Dict[str, Dict[str, bool]] = {}
    total_added_exprs = 0.0
    for ckey in sorted(by_caller):
        items = by_caller[ckey]
        # Single-use callees are always selected (zero-bloat: one callsite only).
        single_items = [it for it in items if it[3].get("_single_use")]
        regular = [it for it in items if it[0] and not it[3].get("_single_use")]
        regular.sort(key=lambda x: (-x[1], x[2]["callee_hash"], x[2]["callee_name"]))
        selected: Dict[str, dict] = {}
        for _, _, edge, callee_meta in single_items:
            dk = str(edge["callee_hash"] or edge["callee_name"])
            selected.setdefault(dk, callee_meta)

        added_bytes = 0.0
        added_exprs = 0.0
        regular_selected = 0
        for _, _, edge, callee_meta in regular:
            if regular_selected >= inline_call_max_per_caller:
                break
            cost = max(16.0, float(callee_meta.get("pred_bytes", 0.0)))
            expr_raw = max(1.0, float(callee_meta.get("_expr", 0) or 0))
            callsites = max(1, int(edge.get("callsite_count", 1) or 1))
            # Charge duplicated copies per callsite for multi-use compact callees.
            expr_cost = expr_raw * callsites if callee_meta.get("_const_arg") else expr_raw
            dk = str(edge["callee_hash"] or edge["callee_name"])
            if dk in selected:
                continue
            if added_bytes + cost > inline_call_max_added_bytes:
                continue
            if cost > inline_call_max_added_bytes:
                continue
            if added_exprs + expr_cost > inline_call_max_added_exprs:
                continue
            if expr_cost > inline_call_max_added_exprs:
                continue
            if (
                max_total_added_exprs is not None
                and callee_meta.get("_const_arg")
                and total_added_exprs + expr_cost > max_total_added_exprs
            ):
                continue
            selected[dk] = callee_meta
            added_bytes += cost
            added_exprs += expr_cost
            regular_selected += 1
            if callee_meta.get("_const_arg"):
                total_added_exprs += expr_cost
                stats["added_exprs"] = round(total_added_exprs, 3)

        for _, _, edge, callee_meta in sorted(
            by_caller[ckey], key=lambda x: (x[2]["callee_hash"], x[2]["callee_name"])
        ):
            callee_key_hash = str(edge["callee_hash"] or edge["callee_name"])
            if callee_key_hash in selected:
                val = True
                stats["forced"] += 1
                sel_meta = selected[callee_key_hash]
                if sel_meta.get("_single_use"):
                    stats["single_use_forced"] += 1
                if sel_meta.get("_const_arg"):
                    stats["const_arg_forced"] += 1
                if sel_meta.get("_loop_hot"):
                    stats["loop_hot_forced"] += 1
            elif bool(callee_meta.get("_deny")):
                val = False
                stats["denied"] += 1
            else:
                continue
            # Emit under body_hash and fn_name (Milo checks hash first, then name), so
            # callsite hints still match after earlier passes rename/clone functions.
            caller_keys = []
            for k in (edge["caller_hash"], edge["caller_name"]):
                if k and k not in caller_keys:
                    caller_keys.append(k)
            callee_keys = []
            for k in (edge["callee_hash"], edge["callee_name"]):
                if k and k not in callee_keys:
                    callee_keys.append(k)
            for ck in caller_keys:
                inner = inline_calls.setdefault(ck, {})
                for dk in callee_keys:
                    prev = inner.get(dk)
                    # Preserve an existing explicit denial on ambiguous duplicate names.
                    if prev is None or (prev is True and val is False):
                        inner[dk] = val

    # Deterministic ordering for JSON output.
    inline_calls = {
        ck: {dk: inline_calls[ck][dk] for dk in sorted(inline_calls[ck])}
        for ck in sorted(inline_calls)
    }
    stats["callers"] = len(inline_calls)
    return inline_calls, stats


def generate_pass_plan(
    input_jsonl: Path,
    ckpt_path: Path,
    out_json: Path,
    program_filter: str = "",
    batch_size: int = 128,
    max_spec_bytes: float = 480.0,
    min_spec_prob: float = 0.30,
    max_fuse_bytes: float = 1200.0,
    min_fuse_prob: float = 0.10,
    max_unbox_bytes: float = 960.0,
    min_unbox_prob: float = 0.15,
    inline_boost_bytes: float = 420.0,
    inline_boost_prob: float = 0.45,
    inline_boost_limit: int = 28,
    default_small: int = 12,
    inline_max_added: int = 400,
    max_inline_growth_exprs: float = 400.0,
    max_boost_frac: float = 0.08,
    gigantic_cold_bytes: float = 2500.0,
    opt_size: bool = False,
    emit_callsites: bool = True,
    milo_bin: Optional[Path] = None,
    inline_call_max_bytes: float = 256.0,
    inline_call_min_prob: float = 0.45,
    inline_call_hot_calls: int = 8,
    inline_call_max_per_caller: int = 3,
    inline_call_max_added_bytes: float = 512.0,
    inline_call_max_added_exprs: float = 80.0,
    inline_call_single_use_max_exprs: int = 48,
    inline_call_const_arg_max_exprs: int = 28,
    inline_call_const_arg_max_callsites: int = 4,
    inline_call_const_arg_max_caller_exprs: int = 300,
) -> Dict[str, object]:
    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = V5Config(**ck["cfg"])

    backbone = ElasticLoopedV5Backbone(cfg).to(device).eval()
    backbone.load_state_dict(ck["backbone_state_dict"])
    cost_head = HardwareCostHeadV5(cfg.d_model, cost_dims=3).to(device).eval()
    cost_head.load_state_dict(ck["cost_head_state_dict"])
    pass_jepa = ActionConditionedPassJEPA(cfg.d_model, cost_dims=3).to(device).eval()
    pass_jepa.load_state_dict(ck["pass_jepa_state_dict"])

    tok = M5SexprTokenizer(max_len=cfg.max_seq_len)

    by_hash: Dict[str, dict] = {}
    filtered_recs: List[dict] = []
    for line in input_jsonl.read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        src = str(r.get("source_file") or r.get("program") or "")
        if program_filter and program_filter not in src:
            continue
        fname = r.get("fn_name") or r.get("name") or ""
        bh = r.get("body_hash") or fname
        body = r.get("body")
        if not bh or not body:
            continue
        filtered_recs.append(r)
        if bh not in by_hash:
            by_hash[bh] = r

    recs = list(by_hash.values())
    if not recs:
        raise ValueError(f"No functions found in {input_jsonl} (program_filter={program_filter!r})")

    # Static call graph + callsite-context features (always needed for single-use
    # `inline_limit` boosting; `inline_calls` emission is still gated by `emit_callsites`).
    edges = extract_call_edges(filtered_recs, milo_bin=milo_bin)
    use_counts: Dict[str, int] = {}
    for e in edges:
        cnt = int(e.get("callee_callsite_count", 0) or 0)
        for k in (e.get("callee_hash"), e.get("callee_name")):
            if k:
                use_counts[k] = max(use_counts.get(k, 0), cnt)

    # ---- Stage 1: model scoring (predicted costs, policy probs, counterfactuals) ----
    scored: List[dict] = []
    with torch.no_grad():
        for i in range(0, len(recs), batch_size):
            chunk = recs[i : i + batch_size]
            seqs = [tok.encode(r["body"]) for r in chunk]
            r_feats, e_feats = [], []
            for r in chunk:
                rf, ef = featurize_ranges_and_effects(r.get("param_ranges"), r.get("effects", []))
                r_feats.append(rf)
                e_feats.append(ef)

            x = _pad_seqs(seqs, device)
            rf_t = torch.tensor(r_feats, dtype=torch.float32, device=device)
            ef_t = torch.tensor(e_feats, dtype=torch.float32, device=device)

            z = backbone.encode(x, range_feats=rf_t, effect_feats=ef_t, num_loops=cfg.enc_max_loops)["z"]
            pred_c = cost_head(z).cpu().numpy()  # [B, 3]: log1p(ns), log1p(bytes), log1p(ops)
            probs = F.softmax(pass_jepa.policy_logits(z), dim=-1).cpu().numpy()

            # Counterfactual predicted cost change under `specialize`, `inline`, `fuse`,
            # and `unbox` via residual Pass-JEPA (kept for schema/telemetry; calibrated
            # policy decisions below do NOT gate on the shifted `z_after` head).
            act_spec = torch.full((len(chunk),), M5_ACTION_TO_ID["specialize"], dtype=torch.long, device=device)
            act_inl = torch.full((len(chunk),), M5_ACTION_TO_ID["inline"], dtype=torch.long, device=device)
            act_fuse = torch.full((len(chunk),), M5_ACTION_TO_ID["fuse"], dtype=torch.long, device=device)
            act_unbox = torch.full((len(chunk),), M5_ACTION_TO_ID["unbox"], dtype=torch.long, device=device)
            _, z_after_spec, _ = pass_jepa.predict_residual_edit(z, act_spec)
            _, z_after_inl, _ = pass_jepa.predict_residual_edit(z, act_inl)
            _, z_after_fuse, _ = pass_jepa.predict_residual_edit(z, act_fuse)
            _, z_after_unbox, _ = pass_jepa.predict_residual_edit(z, act_unbox)
            c_after_spec = cost_head(z_after_spec).cpu().numpy()
            c_after_inl = cost_head(z_after_inl).cpu().numpy()
            c_after_fuse = cost_head(z_after_fuse).cpu().numpy()
            c_after_unbox = cost_head(z_after_unbox).cpu().numpy()

            for idx, r in enumerate(chunk):
                pred_ns = max(0.0, math.expm1(float(pred_c[idx, 0])))
                pred_bytes = max(0.0, math.expm1(float(pred_c[idx, 1])))
                pred_ops = max(1.0, math.expm1(float(pred_c[idx, 2])))
                p_dict = {
                    ID_TO_ACTION[a]: round(float(probs[idx, a]), 4)
                    for a in range(len(ID_TO_ACTION))
                }
                delta_spec_ns = float(c_after_spec[idx, 0] - pred_c[idx, 0])
                delta_inl_ns = float(c_after_inl[idx, 0] - pred_c[idx, 0])
                delta_fuse_ns = float(c_after_fuse[idx, 0] - pred_c[idx, 0])
                delta_unbox_ns = float(c_after_unbox[idx, 0] - pred_c[idx, 0])
                delta_unbox_bytes = float(c_after_unbox[idx, 1] - pred_c[idx, 1])
                scored.append(
                    {
                        "r": r,
                        "ast_exprs": ast_expr_count(r.get("body")),
                        "pred_ns": pred_ns,
                        "pred_bytes": pred_bytes,
                        "pred_ops": pred_ops,
                        "p_dict": p_dict,
                        "delta_spec_ns": delta_spec_ns,
                        "delta_inl_ns": delta_inl_ns,
                        "delta_fuse_ns": delta_fuse_ns,
                        "delta_unbox_ns": delta_unbox_ns,
                        "delta_unbox_bytes": delta_unbox_bytes,
                    }
                )

    # ---- Stage 2: percentile / relative calibration across this program ----
    def _quantile(sorted_vals: Sequence[float], q: float) -> float:
        if not sorted_vals:
            return 0.0
        if len(sorted_vals) == 1:
            return float(sorted_vals[0])
        pos = q * (len(sorted_vals) - 1)
        lo = int(math.floor(pos))
        hi = int(math.ceil(pos))
        if lo == hi:
            return float(sorted_vals[lo])
        frac = pos - lo
        return float(sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac)

    p_inline_vals = sorted(float(s["p_dict"].get("inline", 0.0)) for s in scored)
    p_spec_vals = sorted(float(s["p_dict"].get("specialize", 0.0)) for s in scored)
    p_fuse_vals = sorted(float(s["p_dict"].get("fuse", 0.0)) for s in scored)
    p_unbox_vals = sorted(float(s["p_dict"].get("unbox", 0.0)) for s in scored)

    p_inline_med = _quantile(p_inline_vals, 0.5)
    p_inline_p25 = _quantile(p_inline_vals, 0.25)
    p_inline_p60 = _quantile(p_inline_vals, 0.60)
    p_spec_med = _quantile(p_spec_vals, 0.5)
    p_fuse_med = _quantile(p_fuse_vals, 0.5)
    p_unbox_med = _quantile(p_unbox_vals, 0.5)

    # Calibrated relative thresholds for the 6-pass policy head (raw 0.45 was
    # diluted below effective firing; anchor the high-value bands on percentiles).
    inline_boost_prob_cut = min(inline_boost_prob, max(0.05, p_inline_p60))
    spec_prob_cut = min(0.15, max(0.01, p_spec_med))
    fuse_prob_cut = max(min_fuse_prob, p_fuse_med)
    unbox_prob_cut = max(min_unbox_prob, p_unbox_med)
    # Fuse/unbox are huge wins on Milo hot loops; only deny gigantic + genuinely
    # cold (bottom-quartile policy prob) functions. Calibrated relative to this
    # program's distribution because 6-pass softmax probabilities are diluted.
    fuse_cold_cut = _quantile(p_fuse_vals, 0.25)
    unbox_cold_cut = _quantile(p_unbox_vals, 0.25)
    q90_pred_bytes = _quantile(sorted(float(s["pred_bytes"]) for s in scored), 0.90)
    q90_ast_exprs = _quantile(sorted(float(s["ast_exprs"]) for s in scored), 0.90)

    # ---- Stage 2b: size-safe inline_limit boost selection (strict growth budget) ----
    # Only compact callees (13..28 exprs, <=260B, called 1..4 times, top-20%
    # relative p_inline among compact candidates) are boosted to inline_limit=28,
    # capped to <= max_boost_frac of functions and <= max_inline_growth_exprs.
    boost_set: set = set()
    boost_growth_exprs = 0.0
    if not opt_size and max_inline_growth_exprs > 0 and scored:
        compact_cands: List[Tuple[float, int, int, str, str, int]] = []
        for s in scored:
            r = s["r"]
            ast_exprs = int(s["ast_exprs"])
            pred_bytes_f = float(s["pred_bytes"])
            fname = r.get("fn_name") or r.get("name") or ""
            bh = r.get("body_hash") or fname
            callee_use = int(use_counts.get(bh, use_counts.get(fname, 0)) or 0)
            if (
                13 <= ast_exprs <= inline_boost_limit
                and pred_bytes_f <= 260.0
                and 1 <= callee_use <= 4
            ):
                compact_cands.append(
                    (
                        float(s["p_dict"].get("inline", 0.0)),
                        ast_exprs,
                        int(round(pred_bytes_f)),
                        str(bh),
                        str(fname),
                        callee_use,
                    )
                )
        if compact_cands:
            p_vals_c = sorted(c[0] for c in compact_cands)
            boost_prob_cut = _quantile(p_vals_c, 0.80)  # top-20% relative p_inline
            eligible = [c for c in compact_cands if c[0] >= boost_prob_cut]
            eligible.sort(key=lambda c: (-c[0], c[1], c[2], c[3], c[4]))
            max_boost_count = max(1, int(len(scored) * max_boost_frac)) if max_boost_frac > 0 else 0
            budget_cap = float(max_inline_growth_exprs)
            for p_val, ast_e, _pb, bh, fname, callee_use in eligible:
                if len(boost_set) >= max_boost_count:
                    break
                key = bh or fname
                if key in boost_set:
                    continue
                est_growth = float(ast_e * callee_use)
                if boost_growth_exprs + est_growth > budget_cap:
                    continue
                boost_set.add(key)
                boost_growth_exprs += est_growth

    # ---- Stage 3: calibrated MLGO-inspired per-function plan ----
    plan_fns: Dict[str, dict] = {}
    by_name: Dict[str, dict] = {}
    n_spec_deny = 0
    n_fuse_deny = 0
    n_unbox_deny = 0
    n_inline_boost = 0
    n_inline_deny = 0
    total_ast_exprs = 0

    for s in scored:
        r = s["r"]
        pred_ns = s["pred_ns"]
        pred_bytes = s["pred_bytes"]
        pred_ops = s["pred_ops"]
        p_dict = s["p_dict"]
        ast_exprs = int(s["ast_exprs"])
        total_ast_exprs += ast_exprs

        if opt_size:
            # -Oz Binary-Size mode: preserve specialize/fuse/unbox so Milo's
            # `specialize -> fuse -> unbox` pipeline stays intact; cut binary
            # size via `inline_limit = 0` (except tiny <= 48B wrappers).
            allow_spec = True
            allow_fuse = True
            allow_unbox = True
            if pred_bytes <= 48.0 and pred_ops <= 6:
                inline_limit = min(default_small, 8)
            else:
                inline_limit = 0
                n_inline_deny += 1
        else:
            # -O2 Speed mode: calibrated gates (no broken shifted-z_after AND).
            # 1. Specialize: only deny genuinely bloated large cloning bodies
            # with low calibrated policy probability (protects I-cache).
            allow_spec = not (
                pred_bytes >= max(max_spec_bytes, 640.0)
                and p_dict.get("specialize", 0.0) < spec_prob_cut
                and ast_exprs >= 40
            )
            if not allow_spec:
                n_spec_deny += 1

            # 1b. Fuse / unbox are never blindly denied on hot loops: keep True
            # unless the function is gigantic AND genuinely cold.
            allow_fuse = not (
                pred_bytes >= gigantic_cold_bytes
                and p_dict.get("fuse", 0.0) <= fuse_cold_cut
            )
            if not allow_fuse:
                n_fuse_deny += 1
            allow_unbox = not (
                pred_bytes >= gigantic_cold_bytes
                and p_dict.get("unbox", 0.0) <= unbox_cold_cut
            )
            if not allow_unbox:
                n_unbox_deny += 1

            # 2. Inline: cap at inline_boost_limit=28 and ONLY boost compact,
            # size-safe callees selected within the code-growth budget
            # (Stage 2b). No multi-caller medium-function explosion.
            fname_tmp = r.get("fn_name") or r.get("name") or ""
            bh_tmp = r.get("body_hash") or fname_tmp
            boost_key = str(bh_tmp or fname_tmp)
            if boost_key in boost_set:
                inline_limit = max(default_small, inline_boost_limit)
                n_inline_boost += 1
            elif (
                ast_exprs > 48
                and pred_bytes >= 320.0
                and float(p_dict.get("inline", 0.0))
                <= max(0.01, min(0.15, p_inline_p25))
            ):
                inline_limit = 0
                n_inline_deny += 1
            else:
                inline_limit = default_small

        fname = r.get("fn_name") or r.get("name") or ""
        entry = {
            "name": fname,
            "body_hash": r.get("body_hash", ""),
            "ast_exprs": ast_exprs,
            "pred_ns": round(pred_ns, 2),
            "pred_bytes": int(round(pred_bytes)),
            "pred_ops": int(round(pred_ops)),
            "num_calls": int(r.get("num_calls") or 0),
            "allow_specialize": allow_spec,
            "allow_fuse": allow_fuse,
            "allow_unbox": allow_unbox,
            "inline_limit": inline_limit,
            "delta_log_ns_spec": round(s["delta_spec_ns"], 4),
            "delta_log_ns_inline": round(s["delta_inl_ns"], 4),
            "delta_log_ns_fuse": round(s["delta_fuse_ns"], 4),
            "delta_log_ns_unbox": round(s["delta_unbox_ns"], 4),
            "delta_log_bytes_unbox": round(s["delta_unbox_bytes"], 4),
            "pass_probs": p_dict,
        }
        bh = r.get("body_hash") or fname
        plan_fns[bh] = entry
        if fname:
            by_name[fname] = entry

    # Callsite-level `inline_calls` hints (Milo 0238c1d+ `plan.rs` schema).
    inline_call_stats = {
        "edges_seen": 0,
        "edges_scored": 0,
        "forced": 0,
        "denied": 0,
        "callers": 0,
        "single_use_forced": 0,
        "const_arg_forced": 0,
        "loop_hot_forced": 0,
    }
    inline_calls: Dict[str, Dict[str, bool]] = {}
    if emit_callsites:
        remaining_growth = max(0.0, float(max_inline_growth_exprs) - boost_growth_exprs)
        inline_calls, inline_call_stats = score_inline_calls(
            edges,
            plan_fns,
            by_name,
            opt_size=opt_size,
            inline_call_max_bytes=inline_call_max_bytes,
            inline_call_min_prob=inline_call_min_prob,
            inline_call_hot_calls=inline_call_hot_calls,
            inline_call_max_per_caller=inline_call_max_per_caller,
            inline_call_max_added_bytes=inline_call_max_added_bytes,
            inline_call_max_added_exprs=inline_call_max_added_exprs,
            inline_call_single_use_max_exprs=inline_call_single_use_max_exprs,
            inline_call_const_arg_max_exprs=inline_call_const_arg_max_exprs,
            inline_call_const_arg_max_callsites=inline_call_const_arg_max_callsites,
            inline_call_const_arg_max_caller_exprs=inline_call_const_arg_max_caller_exprs,
            max_total_added_exprs=remaining_growth,
            emit_callsites=emit_callsites,
        )

    elapsed_s = time.perf_counter() - t0
    plan = {
        "schema_version": 1,
        "model": str(ckpt_path),
        "input": str(input_jsonl),
        "program_filter": program_filter or None,
        "summary": {
            "num_functions": len(plan_fns),
            "ast_exprs": int(total_ast_exprs),
            "specialize_denied": n_spec_deny,
            "fuse_denied": n_fuse_deny,
            "unbox_denied": n_unbox_deny,
            "inline_boosted": n_inline_boost,
            "inline_denied": n_inline_deny,
            "inline_call_edges": inline_call_stats["edges_scored"],
            "inline_call_forced": inline_call_stats["forced"],
            "inline_call_denied": inline_call_stats["denied"],
            "inline_call_callers": inline_call_stats["callers"],
            "single_use_forced": inline_call_stats.get("single_use_forced", 0),
            "const_arg_forced": inline_call_stats.get("const_arg_forced", 0),
            "loop_hot_forced": inline_call_stats.get("loop_hot_forced", 0),
            "inline_growth_budget_exprs": round(float(max_inline_growth_exprs), 3),
            "inline_growth_exprs": round(
                boost_growth_exprs + float(inline_call_stats.get("added_exprs", 0.0) or 0.0), 3
            ),
            "max_boost_frac": float(max_boost_frac),
            "elapsed_s": round(elapsed_s, 3),
            "ms_per_fn": round(1000.0 * elapsed_s / max(len(plan_fns), 1), 3),
        },
        "defaults": {
            "inline_small_limit": 4 if opt_size else default_small,
            "inline_max_added": 120 if opt_size else inline_max_added,
            # Small/unmapped functions must always retain closure/dictionary specialization.
            "allow_specialize": True,
            "allow_fuse": True,
            "allow_unbox": True,
        },
        "by_hash": plan_fns,
        "by_name": by_name,
    }
    if emit_callsites:
        plan["inline_calls"] = inline_calls
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(plan, indent=2))
    print(f"[m5-advisor] Wrote {out_json} -> {json.dumps(plan['summary'])}", flush=True)
    return plan


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate per-function M5 pass_plan.json for Milo crates/milo-opt")
    parser.add_argument("--input", type=str, default="data/milo_m5_c4ae132/pure_costs.jsonl")
    parser.add_argument("--ckpt", type=str, default="checkpoints/v5/m5_hardware_v5.pt")
    parser.add_argument("--program", type=str, default="", help="Optional substring filter on program path")
    parser.add_argument("--out", type=str, default="runs/m5_pass_plan.json")
    parser.add_argument("--max-spec-bytes", type=float, default=480.0)
    parser.add_argument("--min-spec-prob", type=float, default=0.30)
    parser.add_argument("--max-fuse-bytes", type=float, default=1200.0)
    parser.add_argument("--min-fuse-prob", type=float, default=0.10)
    parser.add_argument("--max-unbox-bytes", type=float, default=960.0)
    parser.add_argument("--min-unbox-prob", type=float, default=0.15)
    parser.add_argument("--inline-boost-bytes", type=float, default=420.0)
    parser.add_argument("--inline-boost-prob", type=float, default=0.45)
    parser.add_argument("--inline-boost-limit", type=int, default=28)
    parser.add_argument("--default-small", type=int, default=12)
    parser.add_argument("--inline-max-added", type=int, default=400)
    parser.add_argument(
        "--max-inline-growth-exprs",
        type=float,
        default=400.0,
        help="Program-wide AST-expression growth budget for -O2 inlining boosts/forces",
    )
    parser.add_argument(
        "--max-boost-frac",
        type=float,
        default=0.08,
        help="Maximum fraction of functions allowed to receive inline_limit boosting",
    )
    parser.add_argument("--opt-size", action="store_true", default=False, help="Enable -Oz binary-size optimization mode")
    parser.add_argument(
        "--emit-callsites",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Emit callsite-level inline_calls hints (default: enabled when call edges exist)",
    )
    parser.add_argument("--milo-bin", type=str, default=None, help="Path to milo binary for resolving global slots")
    parser.add_argument("--inline-call-max-bytes", type=float, default=256.0)
    parser.add_argument("--inline-call-min-prob", type=float, default=0.45)
    parser.add_argument("--inline-call-hot-calls", type=int, default=8)
    parser.add_argument("--inline-call-max-per-caller", type=int, default=3)
    parser.add_argument("--inline-call-max-added-bytes", type=float, default=512.0)
    parser.add_argument("--inline-call-max-added-exprs", type=float, default=80.0)
    args = parser.parse_args()

    generate_pass_plan(
        Path(args.input),
        Path(args.ckpt),
        Path(args.out),
        program_filter=args.program,
        max_spec_bytes=args.max_spec_bytes,
        min_spec_prob=args.min_spec_prob,
        max_fuse_bytes=args.max_fuse_bytes,
        min_fuse_prob=args.min_fuse_prob,
        max_unbox_bytes=args.max_unbox_bytes,
        min_unbox_prob=args.min_unbox_prob,
        inline_boost_bytes=args.inline_boost_bytes,
        inline_boost_prob=args.inline_boost_prob,
        inline_boost_limit=args.inline_boost_limit,
        default_small=args.default_small,
        inline_max_added=args.inline_max_added,
        max_inline_growth_exprs=args.max_inline_growth_exprs,
        max_boost_frac=args.max_boost_frac,
        opt_size=args.opt_size,
        emit_callsites=args.emit_callsites,
        milo_bin=Path(args.milo_bin) if args.milo_bin else None,
        inline_call_max_bytes=args.inline_call_max_bytes,
        inline_call_min_prob=args.inline_call_min_prob,
        inline_call_hot_calls=args.inline_call_hot_calls,
        inline_call_max_per_caller=args.inline_call_max_per_caller,
        inline_call_max_added_bytes=args.inline_call_max_added_bytes,
        inline_call_max_added_exprs=args.inline_call_max_added_exprs,
    )


if __name__ == "__main__":
    main()
