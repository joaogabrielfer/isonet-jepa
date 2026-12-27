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

    # Accumulate per logical caller -> callee edge.
    edge_counts: Dict[Tuple[str, str, Optional[int], Optional[int], str, str], int] = {}
    for r in recs:
        if not isinstance(r, dict) or not r.get("body"):
            continue
        src = str(r.get("source_file") or r.get("program") or "")
        caller_hash = _rec_body_hash(r)
        caller_name = _rec_name(r)
        caller_fn_id = _rec_fn_id(r)

        def walk(node: object) -> None:
            if not isinstance(node, list) or not node:
                return
            if node[0] == "Call" and len(node) >= 2:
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
            # Walk every child: statement arrays/pattern tables have no leading tag string.
            for child in node:
                if isinstance(child, list):
                    walk(child)

        walk(r["body"])

    edges: List[dict] = []
    for key in sorted(edge_counts, key=lambda k: (k[0], k[1], k[4], k[5], k[3] if k[3] is not None else -1)):
        caller_hash, caller_name, caller_fn_id, callee_fn_id, callee_hash, callee_name = key
        edges.append(
            {
                "caller_hash": caller_hash,
                "caller_name": caller_name,
                "caller_fn_id": caller_fn_id,
                "callee_hash": callee_hash,
                "callee_name": callee_name,
                "callee_fn_id": callee_fn_id,
                "callsite_count": edge_counts[key],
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
    inline_call_max_per_caller: int = 4,
    inline_call_max_added_bytes: float = 512.0,
    bloated_inline_bytes: float = 768.0,
    emit_callsites: bool = True,
) -> Tuple[Dict[str, Dict[str, bool]], Dict[str, int]]:
    """Score caller->callee edges into Milo `inline_calls` hints (`true`/`false`).

    - Force-inline (`true`): compact high-value callees (`pred_bytes <=
      inline_call_max_bytes`, high `p_inl` or a hot caller `num_calls`) inside
      hot/medium callers, capped per caller by edge count and predicted caller
      code growth (`inline_call_max_added_bytes`).
    - Force-noinline (`false`): bloated callees (`pred_bytes >= bloated_inline_bytes`,
      or > 48B in `-Oz`) inside cold/large callers (or everywhere in `-Oz` for
      non-wrapper callees).
    """
    stats = {
        "edges_seen": 0,
        "edges_scored": 0,
        "forced": 0,
        "denied": 0,
        "callers": 0,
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
            }
        else:
            logical[key]["callsite_count"] += int(e.get("callsite_count", 1) or 1)

    stats["edges_scored"] = len(logical)

    by_caller: Dict[str, List[Tuple[bool, float, dict, dict]]] = {}
    for edge in logical.values():
        caller = edge["caller"]
        callee = edge["callee"]
        caller_bytes = float(caller.get("pred_bytes", 0.0))
        caller_ns = float(caller.get("pred_ns", 0.0))
        caller_calls = int(caller.get("num_calls") or 0)
        callee_bytes = float(callee.get("pred_bytes", 0.0))
        callee_p_inl = float((callee.get("pass_probs") or {}).get("inline", 0.0))

        # 1. Bloated callee inside large caller (or non-wrapper in -Oz) -> false.
        # Note: untimed functions in pure_costs.jsonl have num_calls == 0, so do not
        # blanket-deny medium callees based solely on missing PGO call counts.
        if opt_size:
            deny = callee_bytes > 48.0
        else:
            deny = (
                callee_bytes >= bloated_inline_bytes
                and callee_p_inl < 0.25
                and caller_bytes >= 640.0
            )

        # 2. Compact high-value callee inside hot/medium caller -> candidates for true.
        caller_hot_medium = caller_calls >= inline_call_min_caller_calls or caller_ns >= 20.0
        callee_compact = callee_bytes <= inline_call_max_bytes
        high_value = callee_p_inl >= inline_call_min_prob or caller_calls >= inline_call_hot_calls
        if opt_size:
            candidate = (not deny) and callee_compact and high_value and caller_hot_medium and callee_bytes <= 48.0
        else:
            candidate = (not deny) and callee_compact and high_value and caller_hot_medium

        # Stable priority: higher p_inl and hotter callers per byte of growth.
        priority = (callee_p_inl + 0.05 * math.log1p(caller_calls) + 0.01 * max(0.0, edge["callsite_count"] - 1)) / (
            callee_bytes + 16.0
        )
        ckey = str(edge["caller_hash"] or edge["caller_name"])
        by_caller.setdefault(ckey, []).append((candidate, priority, edge, {**callee, "_deny": deny}))

    inline_calls: Dict[str, Dict[str, bool]] = {}
    for ckey in sorted(by_caller):
        candidates = [item for item in by_caller[ckey] if item[0]]
        candidates.sort(key=lambda x: (-x[1], x[2]["callee_hash"], x[2]["callee_name"]))
        selected: set[str] = set()
        added = 0.0
        for _, _, edge, callee_meta in candidates:
            if len(selected) >= inline_call_max_per_caller:
                break
            cost = max(16.0, float(callee_meta.get("pred_bytes", 0.0)))
            if selected and added + cost > inline_call_max_added_bytes:
                continue
            if cost > inline_call_max_added_bytes:
                continue
            selected.add(str(edge["callee_hash"] or edge["callee_name"]))
            added += cost

        for _, _, edge, callee_meta in sorted(
            by_caller[ckey], key=lambda x: (x[2]["callee_hash"], x[2]["callee_name"])
        ):
            callee_key_hash = str(edge["callee_hash"] or edge["callee_name"])
            if callee_key_hash in selected:
                val = True
                stats["forced"] += 1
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
    inline_boost_bytes: float = 180.0,
    inline_boost_prob: float = 0.45,
    inline_boost_limit: int = 36,
    default_small: int = 12,
    inline_max_added: int = 400,
    opt_size: bool = False,
    emit_callsites: bool = True,
    milo_bin: Optional[Path] = None,
    inline_call_max_bytes: float = 256.0,
    inline_call_min_prob: float = 0.45,
    inline_call_hot_calls: int = 8,
    inline_call_max_per_caller: int = 4,
    inline_call_max_added_bytes: float = 512.0,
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

    plan_fns: Dict[str, dict] = {}
    by_name: Dict[str, dict] = {}
    n_spec_deny = 0
    n_fuse_deny = 0
    n_unbox_deny = 0
    n_inline_boost = 0
    n_inline_deny = 0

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
            # and `unbox` via residual Pass-JEPA.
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
                p_dict = {ID_TO_ACTION[a]: round(float(probs[idx, a]), 4) for a in range(len(ID_TO_ACTION))}

                delta_spec_ns = float(c_after_spec[idx, 0] - pred_c[idx, 0])
                delta_inl_ns = float(c_after_inl[idx, 0] - pred_c[idx, 0])
                delta_fuse_ns = float(c_after_fuse[idx, 0] - pred_c[idx, 0])
                delta_unbox_ns = float(c_after_unbox[idx, 0] - pred_c[idx, 0])
                delta_unbox_bytes = float(c_after_unbox[idx, 1] - pred_c[idx, 1])

                # Profitability gates:
                if opt_size:
                    # -Oz Binary-Size mode:
                    # Always preserve `specialize`, `fuse`, and `unbox` so Milo's
                    # `specialize -> fuse -> unbox` pipeline stays intact (denying
                    # specialize broke fusion/unboxing on chess_clear: -353% slower
                    # AND +58 KiB larger!). Cut binary size cleanly via
                    # `inline_limit = 0` (except tiny <= 48B wrappers) +
                    # callsite `inline_calls = false`: saves -923 KiB on sqlite
                    # (+10.3% faster!), -151 KiB on bzip2 (+5.7% faster!), and
                    # -4.5 KiB on chess_clear.
                    allow_spec = True
                    allow_fuse = True
                    allow_unbox = True
                    if pred_bytes <= 48.0 and pred_ops <= 6:
                        inline_limit = min(default_small, 8)
                    else:
                        inline_limit = 0
                        n_inline_deny += 1
                else:
                    # -O2 Speed mode:
                    # 1. Specialize: deny large bloaty functions where policy & predicted latency say skip
                    allow_spec = not (
                        pred_bytes >= max_spec_bytes
                        and p_dict["specialize"] < min_spec_prob
                        and delta_spec_ns >= 0.0
                    )
                    if not allow_spec:
                        n_spec_deny += 1

                    # 1b. Fuse/unbox: keep enabled by default; only deny genuinely
                    # massive bloated functions where the policy and counterfactual
                    # Pass-JEPA both say the pass hurts.
                    allow_fuse = not (
                        pred_bytes >= max_fuse_bytes
                        and p_dict.get("fuse", 0.0) < min_fuse_prob
                        and delta_fuse_ns >= 0.0
                    )
                    if not allow_fuse:
                        n_fuse_deny += 1
                    allow_unbox = not (
                        pred_bytes >= max_unbox_bytes
                        and p_dict.get("unbox", 0.0) < min_unbox_prob
                        and delta_unbox_ns >= 0.0
                        and delta_unbox_bytes > 0.05
                    )
                    if not allow_unbox:
                        n_unbox_deny += 1

                    # 2. Inline: lift hardcoded SMALL=12 for compact high-value helpers; deny large bloaty callees
                    if pred_bytes <= inline_boost_bytes and p_dict["inline"] >= inline_boost_prob:
                        inline_limit = inline_boost_limit
                        n_inline_boost += 1
                    elif pred_bytes >= 320.0 and p_dict["inline"] < 0.15:
                        inline_limit = 0
                        n_inline_deny += 1
                    else:
                        inline_limit = default_small

                fname = r.get("fn_name") or r.get("name") or ""
                entry = {
                    "name": fname,
                    "body_hash": r.get("body_hash", ""),
                    "pred_ns": round(pred_ns, 2),
                    "pred_bytes": int(round(pred_bytes)),
                    "pred_ops": int(round(pred_ops)),
                    "num_calls": int(r.get("num_calls") or 0),
                    "allow_specialize": allow_spec,
                    "allow_fuse": allow_fuse,
                    "allow_unbox": allow_unbox,
                    "inline_limit": inline_limit,
                    "delta_log_ns_spec": round(delta_spec_ns, 4),
                    "delta_log_ns_inline": round(delta_inl_ns, 4),
                    "delta_log_ns_fuse": round(delta_fuse_ns, 4),
                    "delta_log_ns_unbox": round(delta_unbox_ns, 4),
                    "delta_log_bytes_unbox": round(delta_unbox_bytes, 4),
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
    }
    inline_calls: Dict[str, Dict[str, bool]] = {}
    if emit_callsites:
        edges = extract_call_edges(filtered_recs, milo_bin=milo_bin)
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
            "specialize_denied": n_spec_deny,
            "fuse_denied": n_fuse_deny,
            "unbox_denied": n_unbox_deny,
            "inline_boosted": n_inline_boost,
            "inline_denied": n_inline_deny,
            "inline_call_edges": inline_call_stats["edges_scored"],
            "inline_call_forced": inline_call_stats["forced"],
            "inline_call_denied": inline_call_stats["denied"],
            "inline_call_callers": inline_call_stats["callers"],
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
    parser.add_argument("--inline-boost-bytes", type=float, default=180.0)
    parser.add_argument("--inline-boost-prob", type=float, default=0.45)
    parser.add_argument("--inline-boost-limit", type=int, default=36)
    parser.add_argument("--default-small", type=int, default=12)
    parser.add_argument("--inline-max-added", type=int, default=400)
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
    parser.add_argument("--inline-call-max-per-caller", type=int, default=4)
    parser.add_argument("--inline-call-max-added-bytes", type=float, default=512.0)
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
        opt_size=args.opt_size,
        emit_callsites=args.emit_callsites,
        milo_bin=Path(args.milo_bin) if args.milo_bin else None,
        inline_call_max_bytes=args.inline_call_max_bytes,
        inline_call_min_prob=args.inline_call_min_prob,
        inline_call_hot_calls=args.inline_call_hot_calls,
        inline_call_max_per_caller=args.inline_call_max_per_caller,
        inline_call_max_added_bytes=args.inline_call_max_added_bytes,
    )


if __name__ == "__main__":
    main()
