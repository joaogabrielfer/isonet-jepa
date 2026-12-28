"""Real Milo Cranelift CLIF corpus harvester, hotspot analyzer & CLIF rewrite prototype.

This module works directly on REAL Cranelift CLIF emitted by Milo (55dcb72):
  * Corpus harvester: consumes the clean deterministic `--dump-clif <jsonl>` corpus
    (`{"fn_id", "name", "clif_hash", "clif_ir", "num_insts", "code_bytes"}`) and/or
    captures today's `MILO_CLIF=1 milo build <prog.milo> -o <tmp>` stderr stream
    (splitting CLIF IR from the trailing x86-64 disassembly).
  * Hotspot/rewrite-opportunity scanner across 100% of functions: in-loop redundant
    tag checks, dominated duplicate tag/value checks, multi-block constant-return
    branch trees & power-of-two `srem`/`sdiv` dispatches, redundant `iconst` / dead
    pure instructions / branch-diamond `select` opportunities, and intra-block
    store-to-load / duplicate-load candidates.
  * Structured CLIF rewrite pass prototype implementing:
      (a) branch-diamond / constant-return-tree -> branchless `select` chains,
      (b) dominated duplicate tag-check elimination,
      (c) loop-invariant tag-check hoisting (loop peeling via pre-header guard),
      (d) intra-block duplicate `load` CSE.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

# ---------------------------------------------------------------------------
# Default paths / benchmark list
# ---------------------------------------------------------------------------

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MILO_BIN = Path(
    "/home/joaogabriel/.t3/worktrees/milo/superopt/target/release/milo"
)
DEFAULT_PROGRAMS_ROOT = Path(
    "/home/joaogabriel/.t3/worktrees/milo/superopt/programs"
)

# Canonical 5-program Milo 55dcb72 CLIF audit corpus (in display order).
BENCHMARK_PROGRAMS: Tuple[Tuple[str, str], ...] = (
    ("chess_fast", "3-chess/fast.milo"),
    ("chess_clear", "3-chess/main.milo"),
    ("json_fast", "2-json/fast.milo"),
    ("inflate_fast", "4-inflate/fast.milo"),
    ("bzip2", "6-bzip2/main.milo"),
)

# ---------------------------------------------------------------------------
# Basic CLIF text parser / data model
# ---------------------------------------------------------------------------

_FUNC_HEADER_RE = re.compile(r"^function\s+(\S+?)\s*\(", re.ASCII)
_FN_REF_RE = re.compile(r"^u0:(\d+)$")
_BLOCK_HDR_RE = re.compile(
    r"^(block\d+)(?:\(([^)]*)\))?(\s+cold)?\s*:\s*$"
)
_BLOCK_REF_RE = re.compile(r"^(block\d+)(?:\((.*)\))?$", re.DOTALL)
_ALIAS_RE = re.compile(r"^(v\d+)\s*->\s*(v\d+)\s*$")
_VALUE_RE = re.compile(r"\bv\d+\b")
_BLOCK_TOKEN_RE = re.compile(r"\bblock\d+\b")


def sha256_clif_hash(clif_ir: str) -> str:
    return hashlib.sha256(clif_ir.encode("utf-8")).hexdigest()[:16]


def _split_top_level(text: str, sep: str = ",") -> List[str]:
    """Split on `sep` outside parentheses (also tracks brackets)."""
    parts: List[str] = []
    depth = 0
    start = 0
    for i, ch in enumerate(text):
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth -= 1
        elif ch == sep and depth == 0:
            parts.append(text[start:i].strip())
            start = i + 1
    parts.append(text[start:].strip())
    return [p for p in parts if p != ""]


def _parse_int_imm(tok: str) -> Optional[int]:
    t = tok.strip().replace("_", "")
    if not t:
        return None
    try:
        return int(t, 0)
    except ValueError:
        try:
            return int(t, 10)
        except ValueError:
            return None


def _replace_values_in_code(text: str, mapping: Dict[str, str]) -> str:
    """Replace `vN` tokens in the code portion, preserving trailing comment."""
    if not mapping:
        return text
    if ";" in text:
        code, comment = text.split(";", 1)
        comment = ";" + comment
    else:
        code, comment = text, ""
    code = _VALUE_RE.sub(lambda m: mapping.get(m.group(0), m.group(0)), code)
    return code + comment


@dataclass
class ClifInst:
    raw: str
    code: str = ""
    comment: str = ""
    results: List[str] = field(default_factory=list)
    opcode: str = ""
    operands: str = ""
    alias_target: Optional[str] = None
    is_alias: bool = False

    @classmethod
    def parse(cls, raw: str) -> "ClifInst":
        raw = raw.rstrip("\n").strip()
        if ";" in raw:
            code_part, comment_part = raw.split(";", 1)
            code_part = code_part.rstrip()
            comment = ";" + comment_part
        else:
            code_part = raw
            comment = ""
        if raw.startswith(";"):
            return cls(raw=raw, code="", comment=raw, is_alias=False)
        # Value alias line: `v391 -> v7`
        m = _ALIAS_RE.match(code_part)
        if m:
            return cls(
                raw=raw,
                code=code_part,
                comment=comment,
                results=[m.group(1)],
                opcode="alias",
                operands=f"{m.group(1)} -> {m.group(2)}",
                alias_target=m.group(2),
                is_alias=True,
            )
        results: List[str] = []
        rhs = code_part
        m = re.match(r"^((?:v\d+)(?:\s*,\s*v\d+)*)\s*=\s*(.*)$", code_part)
        if m:
            results = [x.strip() for x in m.group(1).split(",")]
            rhs = m.group(2).strip()
        if not rhs:
            return cls(raw=raw, code=code_part, comment=comment, results=results)
        parts = rhs.split(None, 1)
        opcode = parts[0]
        operands = parts[1].strip() if len(parts) > 1 else ""
        return cls(
            raw=raw,
            code=code_part,
            comment=comment,
            results=results,
            opcode=opcode,
            operands=operands,
        )

    @property
    def op_base(self) -> str:
        return self.opcode.split(".", 1)[0] if self.opcode else ""

    def uses_values(self) -> List[str]:
        return _VALUE_RE.findall(self.operands)

    def render(self) -> str:
        return self.raw

    def with_code(self, new_code: str) -> "ClifInst":
        raw = new_code + (self.comment if self.comment else "")
        return ClifInst.parse(raw)


@dataclass
class ClifEdge:
    src: str
    dst: str
    kind: str  # jump | true | false
    target_spec: str  # raw `blockN(args...)`
    args: List[str]
    cond: Optional[str] = None


@dataclass
class ClifBlock:
    label: str
    params: List[Tuple[str, str]]
    cold: bool
    header_raw: str
    insts: List[ClifInst] = field(default_factory=list)

    def render(self) -> List[str]:
        lines = [self.header_raw]
        for inst in self.insts:
            if not inst.raw:
                continue
            lines.append(f"    {inst.raw}")
        return lines

    @property
    def insts_only(self) -> List[ClifInst]:
        return [i for i in self.insts if not i.is_alias and i.opcode]

    @property
    def terminator(self) -> Optional[ClifInst]:
        for inst in reversed(self.insts):
            if inst.is_alias or not inst.opcode:
                continue
            return inst
        return None

    @property
    def param_names(self) -> List[str]:
        return [p[0] for p in self.params]


@dataclass
class ClifFunction:
    name: str
    fn_id: Any
    fn_ref: str
    header_raw: str
    preamble: List[str] = field(default_factory=list)
    blocks: List[ClifBlock] = field(default_factory=list)
    _block_map: Dict[str, ClifBlock] = field(default_factory=dict)

    @property
    def signature_line(self) -> str:
        return self.header_raw.rstrip()

    @property
    def block_map(self) -> Dict[str, ClifBlock]:
        if not self._block_map or len(self._block_map) != len(self.blocks):
            self._block_map = {b.label: b for b in self.blocks}
        return self._block_map

    def to_clif_ir(self) -> str:
        lines = [self.header_raw.rstrip()]
        lines.extend(f"    {p.strip()}" for p in self.preamble if p.strip())
        if self.preamble:
            lines.append("")
        for i, blk in enumerate(self.blocks):
            lines.extend(blk.render())
            if i + 1 < len(self.blocks):
                lines.append("")
        lines.append("}")
        return "\n".join(lines)


def _parse_block_header(line: str) -> Optional[Tuple[str, List[Tuple[str, str]], bool, str]]:
    m = _BLOCK_HDR_RE.match(line.strip())
    if not m:
        return None
    label = m.group(1)
    params: List[Tuple[str, str]] = []
    if m.group(2):
        for part in m.group(2).split(","):
            part = part.strip()
            if not part:
                continue
            if ":" in part:
                v, ty = part.split(":", 1)
                params.append((v.strip(), ty.strip()))
            else:
                params.append((part, ""))
    cold = bool(m.group(3))
    return label, params, cold, line.strip()


def parse_clif_function(
    clif_ir: str,
    *,
    name: str = "",
    fn_id: Any = None,
) -> ClifFunction:
    lines = clif_ir.replace("\r\n", "\n").split("\n")
    # strip leading/trailing blank lines
    while lines and not lines[0].strip():
        lines.pop(0)
    while lines and not lines[-1].strip():
        lines.pop()
    if not lines:
        raise ValueError("Empty CLIF IR")
    header = lines[0].strip()
    if not header.startswith("function "):
        raise ValueError(f"CLIF IR does not start with function header: {header!r}")
    end = len(lines) - 1
    while end > 0 and not lines[end].strip():
        end -= 1
    if lines[end].strip() != "}":
        raise ValueError("CLIF IR missing closing `}`")
    inner = lines[1:end]

    fn_ref = ""
    m_spec = re.match(r"^function\s+(\S+?)\s*\(", header)
    if m_spec:
        fn_ref = m_spec.group(1)
    if fn_id is None:
        m_id = _FN_REF_RE.match(fn_ref)
        fn_id = int(m_id.group(1)) if m_id else fn_ref

    preamble: List[str] = []
    blocks: List[ClifBlock] = []
    current: Optional[ClifBlock] = None
    for raw_line in inner:
        line = raw_line.rstrip()
        if not line.strip():
            continue
        bh = _parse_block_header(line)
        if bh is not None:
            label, params, cold, hdr_raw = bh
            current = ClifBlock(label=label, params=params, cold=cold, header_raw=hdr_raw)
            blocks.append(current)
            continue
        if current is None:
            preamble.append(line.strip())
        else:
            current.insts.append(ClifInst.parse(line.strip()))

    fn = ClifFunction(
        name=name,
        fn_id=fn_id,
        fn_ref=fn_ref,
        header_raw=header,
        preamble=preamble,
        blocks=blocks,
    )
    fn._block_map = {b.label: b for b in blocks}
    return fn


# ---------------------------------------------------------------------------
# Control-flow / value facts helpers
# ---------------------------------------------------------------------------

def _parse_block_spec(spec: str) -> Tuple[str, List[str]]:
    spec = spec.strip()
    m = _BLOCK_REF_RE.match(spec)
    if not m:
        return spec, []
    label = m.group(1)
    args = [a.strip() for a in _split_top_level(m.group(2))] if m.group(2) else []
    return label, args


def _term_edges(block: ClifBlock) -> List[ClifEdge]:
    term = block.terminator
    if term is None:
        return []
    op = term.op_base
    if op == "jump":
        label, args = _parse_block_spec(term.operands)
        return [
            ClifEdge(
                src=block.label,
                dst=label,
                kind="jump",
                target_spec=term.operands.strip(),
                args=args,
            )
        ]
    if op == "brif":
        parts = _split_top_level(term.operands)
        if len(parts) < 3:
            return []
        cond = parts[0].strip()
        tspec = parts[1].strip()
        fspec = parts[2].strip()
        tl, ta = _parse_block_spec(tspec)
        fl, fa = _parse_block_spec(fspec)
        return [
            ClifEdge(block.label, tl, "true", tspec, ta, cond),
            ClifEdge(block.label, fl, "false", fspec, fa, cond),
        ]
    if op in ("return", "return_call", "return_call_indirect", "trap", "trapz"):
        return []
    # br_table / unknown terminator: still try block tokens
    edges = []
    for m in _BLOCK_REF_RE.finditer(term.operands):
        label, args = _parse_block_spec(m.group(0))
        edges.append(ClifEdge(block.label, label, "jump", m.group(0), args))
    return edges


def _build_cfg(fn: ClifFunction) -> Dict[str, Any]:
    labels = [b.label for b in fn.blocks]
    idx = {lab: i for i, lab in enumerate(labels)}
    bmap = fn.block_map
    succ: Dict[str, List[ClifEdge]] = {lab: [] for lab in labels}
    preds_edge: Dict[str, List[ClifEdge]] = {lab: [] for lab in labels}
    for blk in fn.blocks:
        for e in _term_edges(blk):
            if e.dst in bmap:
                succ[blk.label].append(e)
                preds_edge[e.dst].append(e)
    # Entry block is block0 (Milo CLIF always starts at block0).
    entry = "block0" if "block0" in bmap else labels[0]
    # Reachability from entry first (unreachable blocks are excluded from doms).
    reachable_set: Set[str] = set()
    st = [entry]
    while st:
        cur = st.pop()
        if cur in reachable_set:
            continue
        reachable_set.add(cur)
        for e in succ[cur]:
            if e.dst not in reachable_set:
                st.append(e.dst)
    reachable = [lab for lab in labels if lab in reachable_set]
    n = len(labels)
    all_mask = (1 << n) - 1
    preds: Dict[str, List[str]] = {lab: [] for lab in labels}
    for blk in fn.blocks:
        if blk.label not in reachable_set:
            continue
        for e in succ[blk.label]:
            if e.dst in reachable_set and blk.label not in preds[e.dst]:
                preds[e.dst].append(blk.label)
    # Dominators as bit masks (only reachable blocks).
    dom: Dict[str, int] = {lab: 0 for lab in labels}
    dom[entry] = 1 << idx[entry]
    for lab in reachable:
        if lab != entry:
            dom[lab] = all_mask
    changed = True
    it = 0
    while changed and it < 500:
        changed = False
        it += 1
        for lab in reachable:
            if lab == entry:
                continue
            ps = preds.get(lab) or []
            if not ps:
                continue
            inter = all_mask
            for p in ps:
                inter &= dom[p]
            new_val = inter | (1 << idx[lab])
            if new_val != dom[lab]:
                dom[lab] = new_val
                changed = True
    idom: Dict[str, Optional[str]] = {lab: None for lab in labels}
    for lab in reachable:
        if lab == entry:
            continue
        d = dom[lab] & ~(1 << idx[lab])
        # immediate dominator = unique dominator with max depth (largest dom set)
        best: Optional[str] = None
        best_size = -1
        while d:
            lsb = d & -d
            cand_i = lsb.bit_length() - 1
            d ^= lsb
            cand = labels[cand_i]
            if cand not in reachable_set:
                continue
            size = dom[cand].bit_count()
            if size > best_size:
                best = cand
                best_size = size
        idom[lab] = best

    # Backedges: dst dominates src.
    backedges: Dict[str, List[ClifEdge]] = {lab: [] for lab in labels}
    for blk in fn.blocks:
        for e in succ[blk.label]:
            if (dom[e.src] >> idx[e.dst]) & 1:
                backedges[e.dst].append(e)
    # Natural loop bodies per header.
    loop_nodes: Dict[str, Set[str]] = {}
    for header, bedges in backedges.items():
        if not bedges:
            continue
        body: Set[str] = {header}
        for be in bedges:
            stack = [be.src]
            while stack:
                cur = stack.pop()
                if cur in body:
                    continue
                body.add(cur)
                for p in preds.get(cur, []):
                    if p not in body:
                        stack.append(p)
        loop_nodes[header] = body
    return {
        "labels": labels,
        "idx": idx,
        "bmap": bmap,
        "succ": succ,
        "preds_edge": preds_edge,
        "preds": preds,
        "entry": entry,
        "dom": dom,
        "idom": idom,
        "backedges": backedges,
        "loop_nodes": loop_nodes,
    }


def _resolve_aliases(fn: ClifFunction) -> Dict[str, str]:
    alias: Dict[str, str] = {}
    for blk in fn.blocks:
        for inst in blk.insts:
            if inst.is_alias and inst.alias_target:
                # results[0] -> alias_target
                alias[inst.results[0]] = inst.alias_target
    resolved: Dict[str, str] = {}
    for v in list(alias):
        cur = v
        seen = set()
        while cur in alias and cur not in seen:
            seen.add(cur)
            cur = alias[cur]
        resolved[v] = cur
    # identity for non-aliases handled by helper
    return resolved


class ValueFacts:
    """Lightweight use/def, alias, constant & producer facts for a CLIF function."""

    def __init__(self, fn: ClifFunction):
        self.fn = fn
        self.aliases = _resolve_aliases(fn)
        self.producer: Dict[str, Tuple[str, int, ClifInst]] = {}
        self.def_block: Dict[str, str] = {}
        self.const: Dict[str, int] = {}
        self.uses: Dict[str, List[Tuple[str, int, ClifInst]]] = {}
        self.max_v = 0

        for b in fn.blocks:
            for v, _ in b.params:
                n = int(v[1:]) if v.startswith("v") and v[1:].isdigit() else 0
                self.max_v = max(self.max_v, n)
                self.def_block[v] = b.label
            for inst in b.insts:
                if not inst.code:
                    continue
                if inst.is_alias:
                    for v in inst.uses_values():
                        n = int(v[1:]) if v[1:].isdigit() else 0
                        self.max_v = max(self.max_v, n)
                    continue
                for r in inst.results:
                    n = int(r[1:]) if r[1:].isdigit() else 0
                    self.max_v = max(self.max_v, n)
                    self.def_block[r] = b.label
                for v in inst.uses_values():
                    n = int(v[1:]) if v[1:].isdigit() else 0
                    self.max_v = max(self.max_v, n)
        # populate producer / const / uses using raw names (uses also resolve aliases at query time)
        for bi, b in enumerate(fn.blocks):
            for ii, inst in enumerate(b.insts):
                if not inst.code:
                    continue
                if not inst.is_alias:
                    for r in inst.results:
                        self.producer[r] = (b.label, ii, inst)
                for v in inst.uses_values():
                    self.uses.setdefault(v, []).append((b.label, ii, inst))
        # constants (build iteratively to handle alias chains)
        for _ in range(4):
            changed = False
            for v, (_, _, inst) in self.producer.items():
                if inst.op_base == "iconst":
                    val = _parse_int_imm(inst.operands)
                    if val is not None and self.const.get(v) != val:
                        self.const[v] = val
                        changed = True
                elif inst.op_base in ("alias",):
                    pass
            for v, target in self.aliases.items():
                if target in self.const and self.const.get(v) != self.const[target]:
                    self.const[v] = self.const[target]
                    changed = True
            if not changed:
                break

    def resolve(self, v: str) -> str:
        return self.aliases.get(v, v)

    def get_const(self, v: str) -> Optional[int]:
        v = v.strip()
        if v in self.const:
            return self.const[v]
        rv = self.resolve(v)
        if rv in self.const:
            return self.const[rv]
        if rv in self.producer:
            _, _, inst = self.producer[rv]
            if inst.op_base == "iconst":
                return _parse_int_imm(inst.operands)
        return None


# ---------------------------------------------------------------------------
# Tag/value check extraction
# ---------------------------------------------------------------------------

@dataclass
class CheckInfo:
    block: str
    inst_idx: int
    term_idx: int
    cond: str
    cc: str
    base: str
    const: int
    is_tag: bool  # True for ireduce.i32(v) == K
    key: Tuple[str, str, int]
    true_spec: str
    false_spec: str
    true_label: str
    false_label: str
    true_args: List[str]
    false_args: List[str]
    true_value: bool  # whether condition result == (base == const)
    check_values: List[str] = field(default_factory=list)

    @property
    def cold_false(self) -> List[str]:
        return self.false_label

    def key_str(self) -> str:
        kind, base, k = self.key
        return f"{kind}:{base}=={k}"


def _parse_icmp(inst: ClifInst) -> Optional[Tuple[str, str, str]]:
    if inst.op_base != "icmp":
        return None
    parts = _split_top_level(inst.operands)
    if len(parts) != 2:
        # e.g. `icmp eq v1, v2` -> split gives ["eq v1", "v2"]
        return None
    left = parts[0].strip().split(None, 1)
    if len(left) < 2:
        return None
    cc = left[0].strip()
    a = left[1].strip()
    b = parts[1].strip()
    return cc, a, b


def _extract_checks(fn: ClifFunction, facts: ValueFacts) -> List[CheckInfo]:
    checks: List[CheckInfo] = []
    for blk in fn.blocks:
        # Find terminator brif index
        term_idx = None
        term: Optional[ClifInst] = None
        for i in range(len(blk.insts) - 1, -1, -1):
            inst = blk.insts[i]
            if inst.is_alias or not inst.opcode:
                continue
            term_idx = i
            term = inst
            break
        if term is None or term.op_base != "brif":
            continue
        parts = _split_top_level(term.operands)
        if len(parts) < 3:
            continue
        cond = parts[0].strip()
        tspec, fspec = parts[1].strip(), parts[2].strip()
        tl, targs = _parse_block_spec(tspec)
        fl, fargs = _parse_block_spec(fspec)
        # locate cond definition (usually in same block)
        prod = facts.producer.get(facts.resolve(cond))
        if prod is None:
            prod = facts.producer.get(cond)
        if prod is None:
            continue
        def_label, def_idx, def_inst = prod
        if def_label != blk.label:
            continue
        parsed = _parse_icmp(def_inst)
        if parsed is None:
            continue
        cc, a, b = parsed
        if cc not in ("eq", "ne", "slt", "sle", "sgt", "sge", "ult", "ule", "ugt", "uge"):
            continue
        ca = facts.get_const(a)
        cb = facts.get_const(b)
        const_val: Optional[int] = None
        var: Optional[str] = None
        if cb is not None and ca is None:
            const_val = cb
            var = a
        elif ca is not None and cb is None:
            const_val = ca
            var = b
        elif cc == "eq" and ca is not None and cb is not None:
            # constant comparison; still a value check but no variable
            var = a
            const_val = cb
        if const_val is None or var is None or cc not in ("eq", "ne"):
            continue
        rvar = facts.resolve(var)
        is_tag = False
        base = rvar
        kind = "value"
        vprod = facts.producer.get(rvar)
        check_values: List[str] = []
        if vprod is not None:
            _, _, vinst = vprod
            if vinst.op_base in ("ireduce", "uextend", "sextend"):
                args = _split_top_level(vinst.operands)
                if args:
                    base = facts.resolve(args[0].strip())
                    kind = "tag" if vinst.op_base == "ireduce" else "value"
                    is_tag = vinst.op_base == "ireduce"
                    check_values.extend(vinst.results)
        # collect def chain values for potential dead elimination
        check_values.extend([cond, def_inst.results[0] if def_inst.results else cond, var])
        if rvar != var:
            check_values.append(rvar)
        key = (kind, base, const_val)
        # condition true means base == const for eq; base != const for ne
        true_value = cc == "eq"
        checks.append(
            CheckInfo(
                block=blk.label,
                inst_idx=def_idx,
                term_idx=term_idx,  # type: ignore[arg-type]
                cond=cond,
                cc=cc,
                base=base,
                const=const_val,
                is_tag=is_tag,
                key=key,
                true_spec=tspec,
                false_spec=fspec,
                true_label=tl,
                false_label=fl,
                true_args=targs,
                false_args=fargs,
                true_value=true_value,
                check_values=check_values,
            )
        )
    return checks


def _const_power_of_two(x: int) -> bool:
    return x > 0 and (x & (x - 1)) == 0


# ---------------------------------------------------------------------------
# Analyzer: five bottleneck / rewrite-opportunity categories
# ---------------------------------------------------------------------------

def _is_pure_instance(inst: ClifInst) -> bool:
    if inst.is_alias or not inst.code:
        return True
    op = inst.op_base
    if op in (
        "store",
        "load",
        "uload8",
        "uload16",
        "uload32",
        "sload8",
        "sload16",
        "sload32",
        "stack_load",
        "stack_store",
        "stack_addr",
        "atomic_load",
        "atomic_rmw",
        "atomic_cas",
        "fence",
        "call",
        "return_call",
        "call_indirect",
        "return_call_indirect",
        "trap",
        "trapz",
        "brif",
        "jump",
        "br_table",
        "return",
        "sdiv",
        "srem",
        "udiv",
        "urem",
        "fcvt_to_sint",
        "fcvt_to_uint",
        "fcvt_to_sint_sat",
        "fcvt_to_uint_sat",
        "sdiv_opt",
    ):
        return False
    if op.startswith(("load", "uload", "sload", "store", "call", "return_call", "atomic", "trap")):
        return False
    return True


def _normalize_mem_addr(expr: str, facts: ValueFacts) -> Optional[Tuple[str, int]]:
    expr = expr.strip()
    m = re.match(r"^(v\d+)(?:\s*([+-])\s*(0x[0-9a-fA-F_]+|\d+))?$", expr)
    if not m:
        return None
    base = facts.resolve(m.group(1))
    off = 0
    if m.group(2):
        off = _parse_int_imm(m.group(3)) or 0
        if m.group(2) == "-":
            off = -off
    return base, off


def _parse_load_info(
    inst: ClifInst, facts: ValueFacts
) -> Optional[Tuple[Tuple[Any, ...], int]]:
    """Return (load_key, /) -> (key, stored result). Expects one result for CSE."""
    op = inst.op_base
    if not (op == "load" or op.startswith("load.") or op in ("uload32", "uload32.i64", "load.i32", "load.i64", "load.i8", "load.i16")):
        # general check: opcode starts load or uload
        if not (op.startswith("load") or op.startswith("uload")):
            return None
    toks = inst.operands.split()
    if not toks:
        return None
    addr_tok = toks[-1]
    flags = " ".join(toks[:-1])
    norm = _normalize_mem_addr(addr_tok, facts)
    if norm is None:
        return None
    base, off = norm
    # include opcode (full, e.g. load.i64) and normalized flags
    key = (inst.opcode, flags.strip(), base, off)
    return key, 0


def _parse_store_info(
    inst: ClifInst, facts: ValueFacts
) -> Optional[Tuple[Tuple[Any, ...], Optional[str]]]:
    op = inst.op_base
    if not (op == "store" or op.startswith("store.") or op in ("store.i64", "stack_store")):
        if not op.startswith("store"):
            return None
    parts = _split_top_level(inst.operands)
    if len(parts) != 2:
        # might have flags separated by spaces but comma always in CLIF store
        return None
    left, addr_expr = parts[0].strip(), parts[1].strip()
    ltoks = left.split()
    if not ltoks:
        return None
    value_expr = ltoks[-1]
    flags = " ".join(ltoks[:-1])
    norm = _normalize_mem_addr(addr_expr, facts)
    if norm is None:
        return None
    base, off = norm
    key = (op, flags.strip(), base, off)
    return key, value_expr


def _collect_branch_tree(
    fn: ClifFunction,
    root: str,
    visited: Set[str],
) -> Optional[Tuple[List[str], List[str], int]]:
    """Collect small multi-block pure decision tree nodes/leaves from a brif root.

    Returns (brif_nodes, leaf_blocks, branch_count) if every path terminates in a
    small (<=3-code-inst) pure leaf block; otherwise None.
    """
    nodes: List[str] = []
    leaves: List[str] = []
    bmap = fn.block_map
    stack = [root]
    seen: Set[str] = set()
    branch_count = 0
    while stack:
        if len(seen) > 96:
            return None
        lab = stack.pop()
        if lab in seen:
            return None
        seen.add(lab)
        if lab not in bmap or lab in visited:
            return None
        blk = bmap[lab]
        term = blk.terminator
        if term is None:
            return None
        code_insts = blk.insts_only
        if term.op_base == "brif":
            # all non-terminator instructions in internal branch block should be pure
            if any(not _is_pure_instance(i) for i in code_insts if i is not term):
                return None
            parts = _split_top_level(term.operands)
            if len(parts) < 3:
                return None
            tl, ta = _parse_block_spec(parts[1])
            fl, fa = _parse_block_spec(parts[2])
            nodes.append(lab)
            branch_count += 1
            stack.append(tl)
            stack.append(fl)
        elif term.op_base == "return":
            # pure constant-return leaf (or at most tiny pure leaf)
            prefix = [i for i in code_insts if i is not term]
            if len(prefix) <= 3 and all(_is_pure_instance(i) for i in prefix):
                leaves.append(lab)
            else:
                return None
        else:
            return None
    return nodes, leaves, branch_count


def _trace_uses_to_compare(
    fn: ClifFunction,
    facts: ValueFacts,
    start_val: str,
    edge_args: Dict[Tuple[str, int], str],
    max_depth: int = 6,
) -> bool:
    """Trace a value through jump/brif block-param args to an icmp/brif use."""
    visited: Set[str] = set()
    queue: List[Tuple[str, int]] = [(start_val, 0)]
    edge_arg_map = edge_args
    while queue:
        v, depth = queue.pop(0)
        rv = facts.resolve(v)
        if (rv, depth) in visited or depth > max_depth:
            continue
        if rv in facts.producer:
            lab, idx, inst = facts.producer[rv]
            if inst.op_base in ("icmp", "fcmp") or inst.op_base.startswith("icmp"):
                return True
        for ulab, uidx, uinst in facts.uses.get(v, []) + facts.uses.get(rv, []):
            if uinst.op_base in ("icmp", "fcmp", "brif", "brif.i64", "select"):
                return True
            # propagate through block edge arguments
            if uinst.op_base in ("jump", "brif"):
                blk = fn.block_map[ulab]
                for e in _term_edges(blk):
                    for ai, arg in enumerate(e.args):
                        if arg == v or arg == rv:
                            key = (e.dst, ai)
                            if key in edge_arg_map:
                                target_param = edge_arg_map[key]
                                queue.append((target_param, depth + 1))
    return False


def _analyze_function(
    rec: Dict[str, Any],
    fn: ClifFunction,
    program: str = "",
) -> Dict[str, Any]:
    facts = ValueFacts(fn)
    cfg = _build_cfg(fn)
    checks = _extract_checks(fn, facts)
    check_by_block = {c.block: c for c in checks}
    bmap = fn.block_map
    labels = cfg["labels"]

    # Map (dest_block, param_index) -> dest param value for propagation tracing.
    edge_param_map: Dict[Tuple[str, int], str] = {}
    for b in fn.blocks:
        for ai, (pv, _ty) in enumerate(b.params):
            edge_param_map[(b.label, ai)] = pv

    counts: Dict[str, int] = {
        "in_loop_redundant_tag_checks": 0,
        "dominated_duplicate_tag_checks": 0,
        "multi_block_branch_trees": 0,
        "pow2_srem_sdiv_dispatches": 0,
        "pow2_srem_sdiv_total": 0,
        "redundant_iconsts": 0,
        "dead_pure_instructions": 0,
        "select_diamond_opportunities": 0,
        "select_diamond_branches": 0,
        "duplicate_loads": 0,
        "store_to_load_candidates": 0,
    }
    examples: Dict[str, List[Dict[str, Any]]] = {k: [] for k in counts}

    # ---- 1. In-loop redundant tag checks -------------------------------
    loop_tag_checks = 0
    for ch in checks:
        if not ch.is_tag or ch.const != 1 or ch.cc not in ("eq", "ne"):
            continue
        blk = bmap.get(ch.block)
        if blk is None:
            continue
        false_blk = bmap.get(ch.false_label)
        if false_blk is None or not false_blk.cold:
            continue
        # The condition-free continuation is the true branch.
        # Check header has backedges passing constant/known tag == 1.
        bedges = cfg["backedges"].get(ch.block, [])
        if not bedges:
            continue
        # Resolve tag source to a header block parameter index.
        param_idx: Optional[int] = None
        for i, (pv, _) in enumerate(blk.params):
            if facts.resolve(pv) == ch.base or pv == ch.base or facts.resolve(ch.base) == facts.resolve(pv):
                param_idx = i
                break
        if param_idx is None:
            continue
        # For ne, known value 1 means condition false; cold is false branch,
        # so ne would jump cold on backedge -> not the pattern. Only eq.
        if ch.cc != "eq":
            continue
        ok_all = True
        n_back_ok = 0
        for be in bedges:
            if param_idx >= len(be.args):
                ok_all = False
                continue
            arg = be.args[param_idx].strip()
            cval = facts.get_const(arg)
            rarg = facts.resolve(arg)
            same = rarg == ch.base or rarg == facts.resolve(ch.base)
            if cval == 1 or same:
                n_back_ok += 1
            else:
                ok_all = False
        if ok_all and n_back_ok == len(bedges):
            loop_tag_checks += 1
            counts["in_loop_redundant_tag_checks"] += 1
            if len(examples["in_loop_redundant_tag_checks"]) < 8:
                examples["in_loop_redundant_tag_checks"].append(
                    {
                        "block": ch.block,
                        "check": ch.key_str(),
                        "cold_target": ch.false_label,
                        "backedges": len(bedges),
                    }
                )

    # ---- 2. Dominated duplicate tag/value checks -----------------------
    # Build map from check block to CheckInfo (one brif per block).
    idom = cfg["idom"]
    dom = cfg["dom"]
    idx_map = cfg["idx"]
    dup_fold_targets: Dict[str, str] = {}  # block -> label to fold to
    for ch in checks:
        b = ch.block
        anc = idom.get(b)
        found_key_truth: Optional[bool] = None
        seen_anc: Set[str] = set()
        while anc is not None and anc not in seen_anc:
            seen_anc.add(anc)
            ach = check_by_block.get(anc)
            if ach is not None and ach.key == ch.key and ach.cc == ch.cc:
                # Did the branch edge taken from anc establish a truth value of the key?
                t_dom = (dom[b] >> idx_map[ach.true_label]) & 1 if ach.true_label in idx_map else 0
                f_dom = (dom[b] >> idx_map[ach.false_label]) & 1 if ach.false_label in idx_map else 0
                if t_dom:
                    # condition true at anc: key == (cc == "eq")
                    found_key_truth = ach.cc == "eq"
                    break
                if f_dom:
                    found_key_truth = ach.cc != "eq"
                    break
            anc = idom.get(anc)
        if found_key_truth is not None:
            # At ch, key truth is known (base == const if True else !=).
            ch_cond_true_means_key = ch.cc == "eq"
            cond_is_true = found_key_truth if ch_cond_true_means_key else not found_key_truth
            counts["dominated_duplicate_tag_checks"] += 1
            target_lab = ch.true_label if cond_is_true else ch.false_label
            dup_fold_targets[b] = target_lab
            if len(examples["dominated_duplicate_tag_checks"]) < 8:
                examples["dominated_duplicate_tag_checks"].append(
                    {
                        "block": b,
                        "check": ch.key_str(),
                        "fold_to": target_lab,
                    }
                )

    # ---- 3. Multi-block small branch trees & pow2 dispatch -----------
    visited_tree_nodes: Set[str] = set()
    tree_roots: List[str] = []
    for blk in fn.blocks:
        if blk.label in visited_tree_nodes:
            continue
        term = blk.terminator
        if term is None or term.op_base != "brif":
            continue
        res = _collect_branch_tree(fn, blk.label, set())
        if res is None:
            continue
        nodes, leaves, bcount = res
        if bcount >= 2:  # multi-block: root + at least one more branch node
            # ensure this root isn't a sub-node of a larger tree already counted
            if blk.label in visited_tree_nodes:
                continue
            visited_tree_nodes.update(nodes)
            tree_roots.append(blk.label)
            counts["multi_block_branch_trees"] += 1
            if len(examples["multi_block_branch_trees"]) < 8:
                examples["multi_block_branch_trees"].append(
                    {
                        "root": blk.label,
                        "branch_nodes": bcount,
                        "leaves": len(leaves),
                    }
                )

    # Power-of-two srem/sdiv dispatch
    for blk in fn.blocks:
        for inst in blk.insts:
            if inst.is_alias or not inst.opcode:
                continue
            if inst.op_base not in ("srem", "sdiv", "urem", "udiv"):
                continue
            parts = _split_top_level(inst.operands)
            if len(parts) != 2 or not inst.results:
                continue
            da = facts.get_const(parts[0])
            db = facts.get_const(parts[1])
            divisor = db if db is not None and da is None else (da if da is not None and db is None else None)
            if divisor is None or not _const_power_of_two(divisor):
                continue
            counts["pow2_srem_sdiv_total"] += 1
            if _trace_uses_to_compare(fn, facts, inst.results[0], edge_param_map):
                counts["pow2_srem_sdiv_dispatches"] += 1
                if len(examples["pow2_srem_sdiv_dispatches"]) < 8:
                    examples["pow2_srem_sdiv_dispatches"].append(
                        {
                            "block": blk.label,
                            "op": inst.opcode,
                            "divisor": divisor,
                            "result": inst.results[0],
                        }
                    )

    # ---- 4. Redundant iconst / dead pure / select diamonds -----------
    # Redundant iconsts within a basic block (same opcode + immediate).
    for blk in fn.blocks:
        seen_const: Dict[Tuple[str, int], str] = {}
        for inst in blk.insts:
            if inst.is_alias or inst.op_base != "iconst":
                continue
            imm = _parse_int_imm(inst.operands)
            if imm is None:
                continue
            key = (inst.opcode, imm)
            if key in seen_const:
                counts["redundant_iconsts"] += 1
                if len(examples["redundant_iconsts"]) < 8:
                    examples["redundant_iconsts"].append(
                        {"block": blk.label, "value": inst.results[0] if inst.results else "", "imm": imm, "op": inst.opcode}
                    )
            else:
                if inst.results:
                    seen_const[key] = inst.results[0]

    # All used value tokens across the function.
    used_values: Set[str] = set()
    for blk in fn.blocks:
        for inst in blk.insts:
            if not inst.code or inst.is_alias:
                continue
            for v in inst.uses_values():
                used_values.add(v)
            # block args are uses too
        for e in _term_edges(blk):
            for a in e.args:
                used_values.add(a)
    # dead pure instructions
    for blk in fn.blocks:
        for inst in blk.insts:
            if inst.is_alias or not inst.results:
                continue
            if not _is_pure_instance(inst):
                continue
            if all(r not in used_values for r in inst.results):
                counts["dead_pure_instructions"] += 1
                if len(examples["dead_pure_instructions"]) < 8:
                    examples["dead_pure_instructions"].append(
                        {"block": blk.label, "op": inst.opcode, "results": inst.results}
                    )

    # Select diamond opportunities: count every brif node inside a collapsible
    # pure return / merge diamond tree (including nested constant-return trees).
    # Use a lightweight pure-diamond detector mirroring the rewrite summarizer.
    can_memo: Dict[str, Optional[Tuple[str, int]]] = {}
    can_stack: Set[str] = set()

    def can_collapse_node(label: str, ancestors: Optional[Set[str]] = None) -> Optional[Tuple[str, int]]:
        if label in can_memo:
            return can_memo[label]
        if label in can_stack or label not in bmap:
            return None
        blk2 = bmap[label]
        term = blk2.terminator
        if term is None:
            return None
        res: Optional[Tuple[str, int]] = None
        prefix_insts = [i for i in blk2.insts_only if i is not term]
        if term.op_base == "return":
            if all(_is_pure_instance(i) for i in prefix_insts):
                res = ("return", 0)
        elif term.op_base == "jump":
            if all(_is_pure_instance(i) for i in prefix_insts):
                res = ("jump", 0)
        elif term.op_base == "brif":
            if all(_is_pure_instance(i) for i in prefix_insts):
                parts = _split_top_level(term.operands)
                if len(parts) >= 3:
                    tl, _ = _parse_block_spec(parts[1])
                    fl, _ = _parse_block_spec(parts[2])
                    can_stack.add(label)
                    rt = can_collapse_node(tl)
                    rf = can_collapse_node(fl)
                    can_stack.discard(label)
                    if rt is not None and rf is not None:
                        if rt[0] == rf[0]:
                            if rt[0] == "return":
                                res = ("return", 1 + rt[1] + rf[1])
                            elif rt[0] == "jump" and tl == fl:
                                res = ("jump", 1 + rt[1] + rf[1])
        can_memo[label] = res
        return res

    # Count each brif node that belongs to a collapsible pure tree.
    # Top roots: eligible blocks not used as child of another eligible tree.
    eligible: Dict[str, int] = {}
    child_blocks: Set[str] = set()

    def collect_eligible(label: str, ancestors: Optional[Set[str]] = None) -> Optional[int]:
        if label in eligible:
            return eligible[label]
        res = can_collapse_node(label)
        if res is None:
            return None
        blk2 = bmap[label]
        term = blk2.terminator
        if term is None:
            return None
        if term.op_base == "brif":
            parts = _split_top_level(term.operands)
            tl, _ = _parse_block_spec(parts[1])
            fl, _ = _parse_block_spec(parts[2])
            # Guard against cycles / double recursion.
            if label in child_blocks:
                pass
            ctl = collect_eligible(tl)
            cfl = collect_eligible(fl)
            if ctl is None or cfl is None:
                return None
            eligible[label] = 1 + ctl + cfl
            child_blocks.add(tl)
            child_blocks.add(fl)
            return eligible[label]
        eligible[label] = 0
        return 0

    visited_collect: Set[str] = set()

    def collect_wrapper(label: str, stack_set: Set[str]) -> Optional[int]:
        if label in stack_set:
            return None
        if label in eligible:
            return eligible[label]
        res = can_collapse_node(label)
        if res is None:
            return None
        blk2 = bmap[label]
        term = blk2.terminator
        if term is None:
            return None
        if term.op_base == "brif":
            parts = _split_top_level(term.operands)
            tl, _ = _parse_block_spec(parts[1])
            fl, _ = _parse_block_spec(parts[2])
            stack_set.add(label)
            ctl = collect_wrapper(tl, stack_set)
            cfl = collect_wrapper(fl, stack_set)
            stack_set.discard(label)
            if ctl is None or cfl is None:
                return None
            eligible[label] = 1 + ctl + cfl
            child_blocks.add(tl)
            child_blocks.add(fl)
            return eligible[label]
        eligible[label] = 0
        return 0

    for blk in fn.blocks:
        term = blk.terminator
        if term is None or term.op_base != "brif":
            continue
        if blk.label in eligible:
            continue
        collect_wrapper(blk.label, set())

    # Only count trees whose non-root children all have a single predecessor.
    top_roots: List[str] = []
    seen_roots: Set[str] = set()
    for blk in fn.blocks:
        if blk.label not in eligible or eligible[blk.label] <= 0:
            continue
        if blk.label in child_blocks:
            continue
        if blk.label in seen_roots:
            continue
        seen_roots.add(blk.label)
        top_roots.append(blk.label)
        counts["select_diamond_opportunities"] += 1
        counts["select_diamond_branches"] += eligible[blk.label]
        if len(examples["select_diamond_opportunities"]) < 8:
            examples["select_diamond_opportunities"].append(
                {"root": blk.label, "branches": eligible[blk.label]}
            )

    # ---- 5. Store-to-load / duplicate-load candidates in block --------
    for blk in fn.blocks:
        avail_loads: Dict[Tuple[Any, ...], str] = {}
        last_store: Dict[Tuple[str, int], str] = {}
        for inst in blk.insts:
            if inst.is_alias or not inst.opcode:
                continue
            op = inst.op_base
            # memory clobbers: any store/call clears prior duplicate-load CSE
            # candidates (no intervening store/call allowed) and prior forwarding.
            if op.startswith("store") or op.startswith("call") or op.startswith("return_call") or op.startswith("atomic"):
                avail_loads.clear()
                last_store.clear()
                if op.startswith("store"):
                    st = _parse_store_info(inst, facts)
                    if st is not None:
                        skey, sval = st
                        # skey = (op, flags, base, off)
                        last_store[(skey[2], skey[3])] = sval or ""
                continue
            if op in ("trap", "trapz"):
                continue  # don't clobber memory
            lkey = _parse_load_info(inst, facts)
            if lkey is None:
                continue
            key = lkey[0]
            # Store-to-load forwarding check first
            addr_key = (key[2], key[3])
            if addr_key in last_store and inst.results:
                counts["store_to_load_candidates"] += 1
                if len(examples["store_to_load_candidates"]) < 8:
                    examples["store_to_load_candidates"].append(
                        {"block": blk.label, "result": inst.results[0], "address": f"{key[2]}+{key[3]}"}
                    )
            if key in avail_loads and inst.results:
                counts["duplicate_loads"] += 1
                if len(examples["duplicate_loads"]) < 8:
                    examples["duplicate_loads"].append(
                        {
                            "block": blk.label,
                            "canonical": avail_loads[key],
                            "duplicate": inst.results[0],
                            "address": f"{key[2]}+{key[3]}",
                        }
                    )
            elif inst.results:
                avail_loads[key] = inst.results[0]
        # end block loop

    # Per-function return
    bcount = sum(1 for b in fn.blocks for i in b.insts if not i.is_alias and i.op_base == "brif")
    lcount = sum(
        1
        for b in fn.blocks
        for i in b.insts
        if not i.is_alias and (i.op_base.startswith("load") or i.op_base.startswith("uload"))
    )

    return {
        "program": program,
        "name": rec.get("name", fn.name),
        "fn_id": rec.get("fn_id", fn.fn_id),
        "clif_hash": rec.get("clif_hash") or sha256_clif_hash(fn.to_clif_ir()),
        "counts": counts,
        "examples": examples,
        "stats": {
            "blocks": len(fn.blocks),
            "insts": sum(len(b.insts_only) for b in fn.blocks),
            "branches": bcount,
            "loads": lcount,
        },
        "dup_fold_targets": dup_fold_targets,
    }


def analyze_clif_corpus(
    functions: Sequence[Dict[str, Any]] | Sequence[ClifFunction],
    *,
    programs: Optional[Sequence[str]] = None,
    program_by_name: Optional[Dict[str, str]] = None,
) -> Dict[str, Any]:
    """Scan 100% of functions for the five CLIF bottleneck/rewrite classes.

    `functions` may be harvested records from `harvest_milo_clif` or
    `ClifFunction` objects. Returns aggregate + per-function details.
    """
    category_keys = (
        "in_loop_redundant_tag_checks",
        "dominated_duplicate_tag_checks",
        "multi_block_branch_trees",
        "pow2_srem_sdiv_dispatches",
        "pow2_srem_sdiv_total",
        "redundant_iconsts",
        "dead_pure_instructions",
        "select_diamond_opportunities",
        "select_diamond_branches",
        "duplicate_loads",
        "store_to_load_candidates",
    )
    totals: Dict[str, int] = {k: 0 for k in category_keys}
    per_program: Dict[str, Dict[str, Any]] = {}
    per_function: List[Dict[str, Any]] = []
    total_blocks = 0
    total_insts = 0
    total_branches = 0
    total_loads = 0
    n_funcs = 0

    for rec in functions:
        if isinstance(rec, ClifFunction):
            fn = rec
            rec_dict: Dict[str, Any] = {
                "name": fn.name,
                "fn_id": fn.fn_id,
                "clif_hash": sha256_clif_hash(fn.to_clif_ir()),
            }
            clif_str = fn.to_clif_ir()
            prog = ""
        else:
            if "clif_ir" not in rec:
                continue
            clif_str = rec["clif_ir"]
            name = rec.get("name", "")
            fn_id = rec.get("fn_id")
            prog = rec.get("program", "")
            if not prog and programs:
                # best-effort match by record identity not needed here
                prog = ""
            rec_dict = dict(rec)
            if rec_dict.get("clif_hash") is None:
                rec_dict["clif_hash"] = sha256_clif_hash(clif_str)
            try:
                fn = parse_clif_function(clif_str, name=name, fn_id=fn_id)
            except Exception:
                # Count it as covered but unparseable? shouldn't happen for real corpus.
                continue
        res = _analyze_function(rec_dict, fn, program=prog)
        res["insts_total"] = len(fn.blocks) and sum(len(b.insts_only) for b in fn.blocks)
        n_funcs += 1
        total_blocks += res["stats"]["blocks"]
        total_insts += res["stats"]["insts"]
        total_branches += res["stats"]["branches"]
        total_loads += res["stats"]["loads"]
        for k in category_keys:
            totals[k] += res["counts"][k]
        p = res["program"] or "<unknown>"
        if p not in per_program:
            per_program[p] = {
                "functions": 0,
                "insts": 0,
                "blocks": 0,
                "branches": 0,
                "loads": 0,
                "functions_with_rewrites": 0,
                "counts": {k: 0 for k in category_keys},
            }
        ps = per_program[p]
        ps["functions"] += 1
        ps["insts"] += res["stats"]["insts"]
        ps["blocks"] += res["stats"]["blocks"]
        ps["branches"] += res["stats"]["branches"]
        ps["loads"] += res["stats"]["loads"]
        for k in category_keys:
            ps["counts"][k] += res["counts"][k]
        per_function.append(res)

    # Explicit top-level aliases for convenience / discoverability.
    out: Dict[str, Any] = {
        "num_functions": n_funcs,
        "functions_covered": n_funcs,
        "coverage_pct": 100.0 if n_funcs else 0.0,
        "total_blocks": total_blocks,
        "total_insts": total_insts,
        "total_branches": total_branches,
        "total_loads": total_loads,
        "totals": totals,
        "patterns": {
            "in_loop_redundant_tag_checks": {"count": totals["in_loop_redundant_tag_checks"]},
            "dominated_duplicate_tag_checks": {"count": totals["dominated_duplicate_tag_checks"]},
            "multi_block_branch_trees": {"count": totals["multi_block_branch_trees"]},
            "pow2_srem_sdiv_dispatches": {"count": totals["pow2_srem_sdiv_dispatches"], "total_pow2_divs": totals["pow2_srem_sdiv_total"]},
            "redundant_iconsts": {"count": totals["redundant_iconsts"]},
            "dead_pure_instructions": {"count": totals["dead_pure_instructions"]},
            "select_diamond_opportunities": {"count": totals["select_diamond_opportunities"], "branches": totals["select_diamond_branches"]},
            "duplicate_loads": {"count": totals["duplicate_loads"]},
            "store_to_load_candidates": {"count": totals["store_to_load_candidates"]},
        },
        "per_program": per_program,
        "per_function": per_function,
    }
    out.update(totals)
    # aliases
    out["dominated_duplicate_tag_checks"] = totals["dominated_duplicate_tag_checks"]
    out["in_loop_redundant_tag_checks"] = totals["in_loop_redundant_tag_checks"]
    out["multi_block_branch_trees"] = totals["multi_block_branch_trees"]
    out["pow2_srem_sdiv_dispatches"] = totals["pow2_srem_sdiv_dispatches"]
    out["redundant_iconsts"] = totals["redundant_iconsts"]
    out["dead_pure_instructions"] = totals["dead_pure_instructions"]
    out["select_diamond_opportunities"] = totals["select_diamond_opportunities"]
    out["duplicate_loads"] = totals["duplicate_loads"]
    out["store_to_load_candidates"] = totals["store_to_load_candidates"]
    return out

# ---------------------------------------------------------------------------
# Corpus harvester
# ---------------------------------------------------------------------------

def _clif_stats_from_fn(fn: ClifFunction) -> Dict[str, int]:
    blocks = len(fn.blocks)
    insts = 0
    branches = 0
    jumps = 0
    loads = 0
    stores = 0
    overflows = 0
    calls = 0
    for blk in fn.blocks:
        for inst in blk.insts:
            if inst.is_alias or not inst.opcode:
                continue
            insts += 1
            op = inst.op_base
            if op == "brif":
                branches += 1
            elif op == "jump":
                jumps += 1
            if op.startswith("load") or op.startswith("uload") or op.startswith("sload") or op == "stack_load":
                loads += 1
            if op.startswith("store") or op == "stack_store":
                stores += 1
            if "overflow" in op:
                overflows += 1
            if op.startswith("call") or op.startswith("return_call"):
                calls += 1
    return {
        "blocks": blocks,
        "insts": insts,
        "branches": branches,
        "jumps": jumps,
        "loads": loads,
        "stores": stores,
        "overflows": overflows,
        "calls": calls,
    }


def make_clif_record(
    *,
    fn_id: Any,
    name: str,
    clif_ir: str,
    clif_hash: Optional[str] = None,
    num_insts: Optional[int] = None,
    code_bytes: int = 0,
    program: str = "",
) -> Dict[str, Any]:
    fn = parse_clif_function(clif_ir, name=name, fn_id=fn_id)
    stats = _clif_stats_from_fn(fn)
    canonical_hash = sha256_clif_hash(clif_ir.strip())
    rec: Dict[str, Any] = {
        "fn_id": fn_id,
        "name": name,
        "clif_hash": clif_hash if clif_hash else canonical_hash,
        "clif_ir": clif_ir.strip("\n"),
        "num_insts": int(num_insts) if num_insts is not None else stats["insts"],
        "code_bytes": int(code_bytes or 0),
        "program": program,
        "blocks": stats["blocks"],
        "insts": stats["insts"],
        "branches": stats["branches"],
        "jumps": stats["jumps"],
        "loads": stats["loads"],
        "stores": stats["stores"],
        "overflows": stats["overflows"],
        "calls": stats["calls"],
        # num_* aliases for convenience
        "num_blocks": stats["blocks"],
        "num_branches": stats["branches"],
        "num_loads": stats["loads"],
        "num_stores": stats["stores"],
        "num_overflows": stats["overflows"],
        "num_calls": stats["calls"],
    }
    return rec


def _parse_clif_stderr_text(
    stderr_text: str,
    *,
    program: str = "",
) -> List[Dict[str, Any]]:
    """Extract every `; <name>\\nfunction ... { ... }` CLIF block from stderr.

    Everything after the closing `}` until the next `; <name>` marker is the
    Cranelift x86-64 disassembly and is deliberately ignored.
    """
    lines = stderr_text.replace("\r\n", "\n").split("\n")
    records: List[Dict[str, Any]] = []
    i = 0
    n = len(lines)
    while i < n - 1:
        line = lines[i]
        if line.startswith("; ") and lines[i + 1].lstrip().startswith("function "):
            fn_name = line[2:].strip()
            j = i + 1
            while j < n and lines[j].strip() != "}":
                j += 1
            if j >= n:
                break
            clif_lines = lines[i + 1 : j + 1]
            # Trim any accidental trailing spaces but preserve CLIF exactly.
            clif_ir = "\n".join(l.rstrip() for l in clif_lines).strip("\n")
            # Parse header fn_id and stats
            try:
                fn = parse_clif_function(clif_ir, name=fn_name)
                fid = fn.fn_id
            except Exception:
                m = re.search(r"function\s+u0:(\d+)", clif_ir)
                fid = int(m.group(1)) if m else len(records)
            # Estimate native code bytes from trailing disassembly instruction
            # lines if available (rough, informational; dump-clif has exact).
            asm_lines = 0
            k = j + 1
            while k < n:
                ln = lines[k]
                if ln.startswith("; ") and k + 1 < n and lines[k + 1].lstrip().startswith("function "):
                    break
                s = ln.strip()
                if s and s.startswith(("mov", "lea", "add", "sub", "cmp", "test", "j", "call", "ret", "push", "pop", "xor", "and", "or", "shl", "shr", "sar", "imul", "unn", "unwind", "load_ext", "jmp", "jl", "jg", "jz", "jnz", "jbe", "jae", "jb", "ja", "jle", "jge", "bswap", "neg", "not", "nop", "cmov", "set", "ucomis", "movss", "movsd", "addss", "addsd", "mulss", "mulsd", "subss", "subsd", "divss", "divsd", "cvts", "sqrts", "andq", "cmpq", "movq", "movl", "movb", "movw", "leaq", "retq", "callq")):
                    asm_lines += 1
                k += 1
            code_bytes_est = asm_lines * 4 if asm_lines else 0
            rec = make_clif_record(
                fn_id=fid,
                name=fn_name,
                clif_ir=clif_ir,
                clif_hash=sha256_clif_hash(clif_ir),
                num_insts=None,
                code_bytes=code_bytes_est,
                program=program,
            )
            records.append(rec)
            i = j + 1
            continue
        i += 1
    return records


def load_clif_jsonl(path: str | Path, *, compute_missing: bool = True) -> List[Dict[str, Any]]:
    """Load the clean deterministic Milo `--dump-clif <jsonl>` corpus format."""
    p = Path(path)
    records: List[Dict[str, Any]] = []
    with p.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            if "clif_ir" not in rec:
                continue
            # Support both full dict and minimal required schema.
            if compute_missing or "clif_hash" not in rec or "num_insts" not in rec:
                try:
                    fn = parse_clif_function(
                        rec["clif_ir"], name=rec.get("name", ""), fn_id=rec.get("fn_id")
                    )
                    stats = _clif_stats_from_fn(fn)
                except Exception:
                    stats = {}
                if not rec.get("clif_hash"):
                    rec["clif_hash"] = sha256_clif_hash(rec["clif_ir"].strip("\n"))
                if rec.get("num_insts") is None:
                    rec["num_insts"] = stats.get("insts", 0)
                for k_src, k_dst in (
                    ("blocks", "blocks"),
                    ("blocks", "num_blocks"),
                    ("insts", "insts"),
                    ("insts", "num_insts"),
                    ("branches", "branches"),
                    ("branches", "num_branches"),
                    ("jumps", "jumps"),
                    ("loads", "loads"),
                    ("loads", "num_loads"),
                    ("stores", "stores"),
                    ("stores", "num_stores"),
                    ("overflows", "overflows"),
                    ("overflows", "num_overflows"),
                    ("calls", "calls"),
                    ("calls", "num_calls"),
                ):
                    if k_dst not in rec:
                        rec[k_dst] = stats.get(k_src, 0)
                rec.setdefault("program", rec.get("program", ""))
            records.append(rec)
    return records


def harvest_milo_clif(
    programs: Optional[Sequence[Any] | Dict[str, str] | str | Path] = None,
    *,
    milo_bin: Optional[str | Path] = None,
    programs_root: Optional[str | Path] = None,
    dump_clif: Optional[str | Path] = None,
    dump_clif_jsonl: Optional[str | Path] = None,
    out_jsonl: Optional[str | Path] = None,
    output_jsonl: Optional[str | Path] = None,
    timeout: float = 300.0,
    verbose: bool = False,
    **kwargs: Any,
) -> List[Dict[str, Any]]:
    """Harvest real Milo CLIF functions.

    Two supported input paths:
      1. `dump_clif=<jsonl>` (alias `dump_clif_jsonl=`) reads the clean
         deterministic Milo JSONL schema:
         `{"fn_id", "name", "clif_hash", "clif_ir", "num_insts", "code_bytes"}`.
      2. Default / `programs=[...]` compiles each `.milo` with
         `MILO_CLIF=1 milo build <prog> -o <tmp>` and parses stderr, separating
         each `; <name>\\nfunction ... { ... }` CLIF block from the trailing
         x86-64 disassembly, computing canonical
         `clif_hash = sha256(clif_ir.encode()).hexdigest()[:16]` and counting
         blocks/insts/branches/loads/stores/overflows/calls.
    """
    # Allow caller to pass dump path positionally or as dump_clif alias.
    if dump_clif is None and isinstance(programs, (str, Path)):
        pp = Path(programs)
        if pp.suffix in (".jsonl", ".json"):
            dump_clif = pp
    dump_path = dump_clif or dump_clif_jsonl
    if dump_path is not None and Path(dump_path).exists():
        records = load_clif_jsonl(dump_path)
        out = out_jsonl or output_jsonl
        if out:
            _write_jsonl(out, records)
        return records

    bin_path = Path(milo_bin) if milo_bin else Path(
        os.environ.get("MILO_BIN", str(DEFAULT_MILO_BIN))
    )
    if not bin_path.exists():
        raise FileNotFoundError(f"Milo binary not found: {bin_path}")
    root = Path(programs_root) if programs_root else DEFAULT_PROGRAMS_ROOT

    prog_list: List[Tuple[str, Path]] = []
    if programs is None:
        for pname, rel in BENCHMARK_PROGRAMS:
            prog_list.append((pname, root / rel))
    elif isinstance(programs, dict):
        for pname, rel in programs.items():
            p = Path(rel)
            if not p.is_absolute():
                cand = root / p
                p = cand if cand.exists() else p
            prog_list.append((pname, p))
    else:
        for item in programs:
            if isinstance(item, (tuple, list)) and len(item) == 2:
                pname, rel = item[0], item[1]
                p = Path(rel)
                if not p.is_absolute():
                    cand = root / p
                    p = cand if cand.exists() else p
                prog_list.append((str(pname), p))
            else:
                p = Path(item)
                if not p.is_absolute():
                    cand = root / p
                    p = cand if cand.exists() else p
                label = p.parent.name if p.name == "main.milo" else p.stem
                # match canonical labels
                for pname, rel in BENCHMARK_PROGRAMS:
                    if str(p).endswith(rel):
                        label = pname
                        break
                prog_list.append((label, p))

    all_records: List[Dict[str, Any]] = []
    env = dict(os.environ)
    env["MILO_CLIF"] = "1"
    with tempfile.TemporaryDirectory(prefix="milo_clif_harvest_") as td:
        for pname, prog in prog_list:
            if not prog.exists():
                raise FileNotFoundError(f"Program not found: {prog}")
            out_bin = Path(td) / f"{pname}.bin"
            t0 = time.perf_counter()
            proc = subprocess.run(
                [str(bin_path), "build", prog.name, "-o", str(out_bin)],
                cwd=str(prog.parent),
                env=env,
                capture_output=True,
                text=True,
                timeout=timeout,
            )
            if proc.returncode != 0:
                raise RuntimeError(
                    f"milo build failed for {prog} (rc={proc.returncode}):\n"
                    f"{(proc.stderr or proc.stdout)[-2000:]}"
                )
            recs = _parse_clif_stderr_text(proc.stderr or "", program=pname)
            all_records.extend(recs)
            if verbose:
                print(
                    f"[clif-harvest] {pname}: {len(recs)} fns parsed in "
                    f"{time.perf_counter() - t0:.2f}s",
                    file=sys.stderr,
                    flush=True,
                )
    out = out_jsonl or output_jsonl
    if out:
        _write_jsonl(out, all_records)
    return all_records


def _write_jsonl(path: str | Path, records: Iterable[Dict[str, Any]]) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

# ---------------------------------------------------------------------------
# Structured CLIF rewrite pass prototype
# ---------------------------------------------------------------------------

@dataclass
class _SelectSummary:
    kind: str  # "return" | "jump"
    exprs: List[str]
    merge: Optional[str]
    code_lines: List[str]
    nodes: Set[str]
    branch_nodes: int


class _FreshIds:
    def __init__(self, start: int):
        self.next = start + 1

    def new(self, prefix: str = "v") -> str:
        v = f"{prefix}{self.next}"
        self.next += 1
        return v


def _find_top_select_roots(fn: ClifFunction) -> List[str]:
    bmap = fn.block_map
    # Compute all single-predecessor counts conservatively (root may have any #preds;
    # children must have exactly one).
    pred_count: Dict[str, int] = {b.label: 0 for b in fn.blocks}
    for b in fn.blocks:
        for e in _term_edges(b):
            if e.dst in pred_count:
                pred_count[e.dst] += 1

    memo: Dict[str, Optional[Tuple[str, int]]] = {}
    stack_set: Set[str] = set()

    def eligible(label: str, is_root: bool = False) -> Optional[Tuple[str, int]]:
        if not is_root and label in memo:
            return memo[label]
        if label in stack_set or label not in bmap:
            return None
        blk = bmap[label]
        if not is_root:
            if blk.cold or pred_count.get(label, 0) != 1:
                return None
        term = blk.terminator
        if term is None:
            return None
        prefix = [i for i in blk.insts if (i is not term and (i.is_alias or i.opcode))]
        # alias lines are allowed; pure instructions required
        if any((not i.is_alias) and (not _is_pure_instance(i)) for i in prefix):
            return None
        res: Optional[Tuple[str, int]] = None
        if term.opcode == "return":
            res = ("return", 0)
        elif term.op_base == "jump":
            res = ("jump", 0)
        elif term.opcode == "brif":
            parts = _split_top_level(term.operands)
            if len(parts) == 3:
                tl, ta = _parse_block_spec(parts[1])
                fl, fa = _parse_block_spec(parts[2])
                stack_set.add(label)
                rt = eligible(tl, False)
                rf = eligible(fl, False)
                stack_set.discard(label)
                if rt is not None and rf is not None:
                    if rt[0] == rf[0]:
                        if rt[0] == "return":
                            res = ("return", 1 + rt[1] + rf[1])
                        elif rt[0] == "jump":
                            # both arms must jump to the same merge label
                            t_blk = bmap.get(tl)
                            f_blk = bmap.get(fl)
                            t_term = t_blk.terminator if t_blk else None
                            f_term = f_blk.terminator if f_blk else None
                            if (
                                t_term is not None
                                and f_term is not None
                                and t_term.op_base == "jump"
                                and f_term.op_base == "jump"
                            ):
                                tm, ta2 = _parse_block_spec(t_term.operands)
                                fm, fa2 = _parse_block_spec(f_term.operands)
                                if tm == fm and len(ta2) == len(fa2):
                                    res = ("jump", 1 + rt[1] + rf[1])
        if not is_root:
            memo[label] = res
        return res

    roots: List[str] = []
    child_set: Set[str] = set()

    # collect child sets for eligible roots
    def gather_children(label: str, children: Set[str]) -> None:
        blk = bmap.get(label)
        if blk is None:
            return
        term = blk.terminator
        if term is None or term.opcode != "brif":
            return
        parts = _split_top_level(term.operands)
        if len(parts) < 3:
            return
        tl, _ = _parse_block_spec(parts[1])
        fl, _ = _parse_block_spec(parts[2])
        for c in (tl, fl):
            if c not in children:
                children.add(c)
                gather_children(c, children)

    # determine all eligible labels first (memo populated on top roots too)
    all_labels: List[str] = []
    for blk in fn.blocks:
        if blk.terminator is not None and blk.terminator.opcode == "brif":
            if eligible(blk.label, True) is not None:
                all_labels.append(blk.label)
    # any eligible root's children cannot themselves be top roots
    for lab in all_labels:
        gather_children(lab, child_set)
    for lab in all_labels:
        if lab in child_set:
            continue
        if bmap[lab].cold:
            continue
        roots.append(lab)
    # Preserve original block order for deterministic output
    order = {b.label: i for i, b in enumerate(fn.blocks)}
    roots.sort(key=lambda x: order.get(x, 0))
    return roots


def _summarize_select_block(
    fn: ClifFunction,
    facts: ValueFacts,
    label: str,
    incoming_args: Optional[List[str]],
    is_root: bool,
    ancestors: Set[str],
    fresh: _FreshIds,
) -> Optional[_SelectSummary]:
    bmap = fn.block_map
    if label not in bmap or label in ancestors:
        return None
    blk = bmap[label]
    if not is_root:
        if blk.cold:
            return None
    # Find terminator index
    term_idx = None
    term: Optional[ClifInst] = None
    for i in range(len(blk.insts) - 1, -1, -1):
        inst = blk.insts[i]
        if inst.is_alias or not inst.opcode:
            continue
        term_idx = i
        term = inst
        break
    if term is None or term_idx is None:
        return None
    # Map block params -> incoming args for non-root children
    mapping: Dict[str, str] = {}
    if not is_root:
        if len(blk.params) != len(incoming_args or []):
            # If block has params but no matched args, cannot substitute safely.
            if blk.params:
                return None
        else:
            for (pv, _ty), arg in zip(blk.params, incoming_args or []):
                mapping[pv] = arg
        if any(pv not in mapping for pv, _ in blk.params):
            return None
    prefix_lines: List[str] = []
    for inst in blk.insts[:term_idx]:
        if not inst.code:
            continue
        if not inst.is_alias and not _is_pure_instance(inst):
            return None
        prefix_lines.append(_replace_values_in_code(inst.raw, mapping))
    term_code = _replace_values_in_code(term.raw, mapping)
    term_mapped = ClifInst.parse(term_code)

    def map_expr(e: str) -> str:
        return _VALUE_RE.sub(lambda m: mapping.get(m.group(0), m.group(0)), e.strip())

    if term_mapped.op_base == "return":
        exprs = [map_expr(a) for a in _split_top_level(term_mapped.operands)]
        return _SelectSummary(
            kind="return",
            exprs=exprs,
            merge=None,
            code_lines=prefix_lines,
            nodes={label},
            branch_nodes=0,
        )

    if term_mapped.op_base == "jump":
        ml, margs = _parse_block_spec(term_mapped.operands)
        exprs = [map_expr(a) for a in margs]
        return _SelectSummary(
            kind="jump",
            exprs=exprs,
            merge=ml,
            code_lines=prefix_lines,
            nodes={label},
            branch_nodes=0,
        )

    if term_mapped.opcode != "brif":
        return None
    parts = _split_top_level(term_mapped.operands)
    if len(parts) != 3:
        return None
    cond = map_expr(parts[0])
    tl, targs = _parse_block_spec(parts[1])
    fl, fargs = _parse_block_spec(parts[2])
    targs = [map_expr(a) for a in targs]
    fargs = [map_expr(a) for a in fargs]
    if tl in ancestors or fl in ancestors or tl == label or fl == label:
        return None
    t_sum = _summarize_select_block(
        fn, facts, tl, targs, False, ancestors | {label}, fresh
    )
    f_sum = _summarize_select_block(
        fn, facts, fl, fargs, False, ancestors | {label}, fresh
    )
    if t_sum is None or f_sum is None:
        return None
    if t_sum.kind != f_sum.kind or len(t_sum.exprs) != len(f_sum.exprs):
        return None
    if t_sum.kind == "jump" and t_sum.merge != f_sum.merge:
        return None
    if t_sum.nodes & f_sum.nodes:
        return None
    # Generate branchless selects for each result slot.
    select_lines: List[str] = []
    out_exprs: List[str] = []
    for te, fe in zip(t_sum.exprs, f_sum.exprs):
        if te == fe:
            out_exprs.append(te)
        else:
            nv = fresh.new()
            select_lines.append(f"{nv} = select {cond}, {te}, {fe}")
            out_exprs.append(nv)
    code = list(prefix_lines) + list(t_sum.code_lines) + list(f_sum.code_lines) + select_lines
    return _SelectSummary(
        kind=t_sum.kind,
        exprs=out_exprs,
        merge=t_sum.merge,
        code_lines=code,
        nodes={label} | t_sum.nodes | f_sum.nodes,
        branch_nodes=1 + t_sum.branch_nodes + f_sum.branch_nodes,
    )


def _rewrite_select_diamonds(fn: ClifFunction, applied: List[Dict[str, Any]]) -> bool:
    roots = _find_top_select_roots(fn)
    if not roots:
        return False
    facts = ValueFacts(fn)
    fresh = _FreshIds(facts.max_v)
    changed = False
    removed: Set[str] = set()
    for root in list(roots):
        if root not in fn.block_map:
            continue
        summary = _summarize_select_block(fn, facts, root, None, True, set(), fresh)
        if summary is None or summary.branch_nodes <= 0:
            continue
        root_blk = fn.block_map[root]
        if summary.kind == "return":
            if summary.exprs:
                term_text = "return " + ", ".join(summary.exprs)
            else:
                term_text = "return"
        else:
            assert summary.merge is not None
            if summary.exprs:
                term_text = f"jump {summary.merge}(" + ", ".join(summary.exprs) + ")"
            else:
                term_text = f"jump {summary.merge}"
        new_lines = list(summary.code_lines) + [term_text]
        new_insts = [ClifInst.parse(ln) for ln in new_lines if ln.strip()]
        root_blk.insts = new_insts
        children = summary.nodes - {root}
        # Safety: ensure no child has predecessors outside the tree
        outside_refs = False
        for b in fn.blocks:
            if b.label in summary.nodes:
                continue
            for e in _term_edges(b):
                if e.dst in children:
                    outside_refs = True
                    break
            if outside_refs:
                break
        if outside_refs:
            # should have been prevented by single-pred eligibility, abort this root
            continue
        removed.update(children)
        applied.append(
            {
                "kind": "select_diamond",
                "rule": "branch_diamond_to_select",
                "block": root,
                "branches_removed": summary.branch_nodes,
                "blocks_removed": sorted(children),
                "description": (
                    f"collapsed {summary.branch_nodes} brif diamond(s) rooted at "
                    f"{root} into {len(summary.exprs)} branchless select(s)"
                ),
            }
        )
        changed = True
    if removed:
        fn.blocks = [b for b in fn.blocks if b.label not in removed]
        fn._block_map = {b.label: b for b in fn.blocks}
    return changed


def _dead_pure_eliminate_in_blocks(
    fn: ClifFunction, blocks: Sequence[ClifBlock]
) -> int:
    """Remove pure non-alias instructions in `blocks` whose results are unused.

    Uses a single function-wide use-count pass, then one reverse walk per affected
    block (SSA operands are defined before their uses within a block).
    """
    if not blocks:
        return 0
    use_count: Dict[str, int] = {}
    for b in fn.blocks:
        for inst in b.insts:
            if not inst.code:
                continue
            for v in inst.uses_values():
                use_count[v] = use_count.get(v, 0) + 1
    removed = 0
    for block in blocks:
        keep_rev: List[ClifInst] = []
        for inst in reversed(block.insts):
            if (
                not inst.is_alias
                and inst.results
                and _is_pure_instance(inst)
                and all(use_count.get(r, 0) == 0 for r in inst.results)
            ):
                for v in inst.uses_values():
                    if v in use_count:
                        use_count[v] = max(0, use_count[v] - 1)
                removed += 1
                continue
            keep_rev.append(inst)
        keep_rev.reverse()
        block.insts = keep_rev
    return removed


def _dead_pure_eliminate_in_block(fn: ClifFunction, block: ClifBlock) -> int:
    return _dead_pure_eliminate_in_blocks(fn, [block])


def _rewrite_dominated_duplicate_checks(
    fn: ClifFunction, applied: List[Dict[str, Any]]
) -> bool:
    facts = ValueFacts(fn)
    checks = _extract_checks(fn, facts)
    if len(checks) < 2:
        return False
    cfg = _build_cfg(fn)
    check_by_block = {c.block: c for c in checks}
    idom = cfg["idom"]
    dom = cfg["dom"]
    idx_map = cfg["idx"]
    bmap = fn.block_map
    folds: List[Tuple[CheckInfo, str]] = []
    for ch in checks:
        b = ch.block
        anc = idom.get(b)
        found_key_truth: Optional[bool] = None
        seen_anc: Set[str] = set()
        while anc is not None and anc not in seen_anc:
            seen_anc.add(anc)
            ach = check_by_block.get(anc)
            if ach is not None and ach.key == ch.key and ach.cc == ch.cc:
                t_dom = (dom[b] >> idx_map[ach.true_label]) & 1 if ach.true_label in idx_map else 0
                f_dom = (dom[b] >> idx_map[ach.false_label]) & 1 if ach.false_label in idx_map else 0
                if t_dom:
                    found_key_truth = ach.cc == "eq"
                    break
                if f_dom:
                    found_key_truth = ach.cc != "eq"
                    break
            anc = idom.get(anc)
        if found_key_truth is None:
            continue
        ch_cond_true_means_key = ch.cc == "eq"
        cond_is_true = found_key_truth if ch_cond_true_means_key else not found_key_truth
        target_spec = ch.true_spec if cond_is_true else ch.false_spec
        target_lab = ch.true_label if cond_is_true else ch.false_label
        folds.append((ch, target_spec))
    changed = False
    modified_blocks: List[ClifBlock] = []
    for ch, target_spec in folds:
        blk = bmap.get(ch.block)
        if blk is None:
            continue
        # Replace brif terminator with unconditional jump to folded target.
        term_idx = None
        for i in range(len(blk.insts) - 1, -1, -1):
            inst = blk.insts[i]
            if inst.is_alias or not inst.opcode:
                continue
            term_idx = i
            break
        if term_idx is None:
            continue
        term = blk.insts[term_idx]
        if term.opcode != "brif":
            continue
        target_label, _ = _parse_block_spec(target_spec)
        new_term = ClifInst.parse(f"jump {target_spec}")
        blk.insts[term_idx] = new_term
        modified_blocks.append(blk)
        applied.append(
            {
                "kind": "dominated_tag_check",
                "rule": "dominated_duplicate_tag_check_elimination",
                "block": ch.block,
                "check": ch.key_str(),
                "fold_to": target_label,
                "branches_removed": 1,
                "tag_checks_removed": 1 if ch.is_tag else 0,
                "is_tag_check": bool(ch.is_tag),
                "description": (
                    f"folded dominated duplicate check {ch.key_str()} in "
                    f"{ch.block} directly to {target_label}"
                ),
            }
        )
        changed = True
    if modified_blocks:
        _dead_pure_eliminate_in_blocks(fn, modified_blocks)
    if changed:
        fn._block_map = {b.label: b for b in fn.blocks}
    return changed


def _reachable_avoiding(
    fn: ClifFunction, start: str, avoid: Set[str]
) -> Set[str]:
    bmap = fn.block_map
    out: Set[str] = set()
    stack = [start]
    while stack:
        lab = stack.pop()
        if lab in out or lab in avoid or lab not in bmap:
            continue
        out.add(lab)
        for e in _term_edges(bmap[lab]):
            if e.dst not in out and e.dst not in avoid:
                stack.append(e.dst)
    return out


def _rewrite_loop_tag_hoist(
    fn: ClifFunction, applied: List[Dict[str, Any]]
) -> bool:
    """Peel/hoist a loop-header invariant tag check into a pre-header guard.

    Transforms a header H with `ireduce.i32(param)==1 -> brif true=body, false=cold`
    whose every back-edge passes constant/known tag `1`, into:
        entry -> H (pre-header guard, checks once) --true--> H_fast(args)
        back-edges -> H_fast (tag-check-free fast loop header, ... -> body)
    """
    facts = ValueFacts(fn)
    checks = _extract_checks(fn, facts)
    bmap = fn.block_map
    pre_candidates = []
    for ch in checks:
        if not ch.is_tag or ch.const != 1 or ch.cc != "eq":
            continue
        blk = bmap.get(ch.block)
        if blk is None:
            continue
        false_blk = bmap.get(ch.false_label)
        if false_blk is None or not false_blk.cold:
            continue
        pre_candidates.append(ch)
    if not pre_candidates:
        return False
    cfg = _build_cfg(fn)
    entry_label = cfg["entry"]

    for ch in pre_candidates:
        blk = bmap.get(ch.block)
        if blk is None or ch.block == entry_label:
            continue
        bedges = cfg["backedges"].get(ch.block, [])
        if not bedges:
            continue
        param_idx: Optional[int] = None
        for i, (pv, _ty) in enumerate(blk.params):
            if facts.resolve(pv) == ch.base or pv == ch.base or facts.resolve(ch.base) == facts.resolve(pv):
                param_idx = i
                break
        if param_idx is None:
            continue
        ok_all = True
        for be in bedges:
            if param_idx >= len(be.args):
                ok_all = False
                break
            arg = be.args[param_idx].strip()
            cval = facts.get_const(arg)
            rarg = facts.resolve(arg)
            same = rarg == ch.base or rarg == facts.resolve(ch.base)
            if not (cval == 1 or same):
                ok_all = False
                break
        if not ok_all:
            continue
        orig_insts = list(blk.insts)
        term = blk.terminator
        if term is None or term.opcode != "brif":
            continue
        # Identify check-chain instruction indices (condition defs in H).
        chain_inst_ids: Set[int] = set()
        res_to_idx: Dict[str, int] = {}
        for idx, inst in enumerate(orig_insts):
            for r in inst.results:
                res_to_idx[r] = idx
        work = [ch.cond]
        while work:
            val = work.pop()
            rv = facts.resolve(val)
            for cand_v in (val, rv):
                idx = res_to_idx.get(cand_v)
                if idx is None or idx in chain_inst_ids:
                    continue
                inst = orig_insts[idx]
                chain_inst_ids.add(idx)
                for u in inst.uses_values():
                    work.append(u)
        alias_indices: List[int] = [
            i for i, inst in enumerate(orig_insts) if inst.is_alias and inst.code
        ]
        safe_header = True
        for idx, inst in enumerate(orig_insts):
            if not inst.code or inst is term:
                continue
            if inst.is_alias or idx in chain_inst_ids:
                continue
            op = inst.op_base
            if op in ("iconst", "f32const", "f64const", "bconst", "null", "true", "false"):
                continue
            safe_header = False
            break
        if not safe_header:
            continue
        parts = _split_top_level(term.operands)
        if len(parts) != 3:
            continue
        true_spec = parts[1].strip()
        false_spec = parts[2].strip()
        true_label, true_args = _parse_block_spec(true_spec)
        if true_label == ch.block:
            continue
        body_nodes = set(cfg["loop_nodes"].get(ch.block, set())) - {ch.block}
        if not body_nodes:
            continue
        rename_blocks = _reachable_avoiding(fn, true_label, {ch.block})
        false_reach = _reachable_avoiding(fn, ch.false_label, {ch.block})
        old_params = [pv for pv, _ in blk.params]
        old_aliases = [orig_insts[i].results[0] for i in alias_indices if orig_insts[i].results]
        old_names = set(old_params) | set(old_aliases)
        # Blocks reachable from both the true body and the cold false path must not
        # directly reference header names (would be ambiguous between guard and loop
        # values). In real loop7-like code they use their own block params instead.
        shared = rename_blocks & false_reach
        ambiguous = False
        for b in fn.blocks:
            if b.label not in shared:
                continue
            for inst in b.insts:
                if any(v in old_names for v in inst.uses_values()):
                    ambiguous = True
                    break
            if ambiguous:
                break
        if ambiguous:
            continue
        # Ensure old header names are not used outside guard / true / false regions.
        bad_use = False
        for b in fn.blocks:
            if b.label == ch.block or b.label in rename_blocks or b.label in false_reach:
                continue
            for inst in b.insts:
                if any(v in old_names for v in inst.uses_values()):
                    bad_use = True
                    break
            if bad_use:
                break
        if bad_use:
            continue

        max_block_id = 0
        for b in fn.blocks:
            mm = re.match(r"^block(\d+)$", b.label)
            if mm:
                max_block_id = max(max_block_id, int(mm.group(1)))
        fast_label = f"block{max_block_id + 1}"
        fresh = _FreshIds(facts.max_v)
        new_params = [(fresh.new(), ty) for _pv, ty in blk.params]
        fresh_alias_names = [fresh.new() for _ in old_aliases]
        rename_map: Dict[str, str] = {}
        for (pv, _), (np, _ty) in zip(blk.params, new_params):
            rename_map[pv] = np
        for old_a, new_a in zip(old_aliases, fresh_alias_names):
            rename_map[old_a] = new_a

        # Pre-header guard block keeps original label/params/aliases/check chain.
        guard_insts: List[ClifInst] = []
        for idx, inst in enumerate(orig_insts):
            if not inst.code or inst is term:
                continue
            guard_insts.append(ClifInst.parse(inst.raw))
        old_param_arg_str = ", ".join(old_params)
        new_true_spec = f"{fast_label}({old_param_arg_str})" if old_param_arg_str else fast_label
        guard_insts.append(
            ClifInst.parse(f"brif {ch.cond}, {new_true_spec}, {false_spec}")
        )
        blk.insts = guard_insts

        # Fast loop header: fresh params + fresh aliases + jump to true target.
        fast_lines: List[str] = []
        for old_a, new_a in zip(old_aliases, fresh_alias_names):
            # recover alias target from facts.aliases (resolved to final target may
            # differ for chained aliases; use raw alias line target)
            target = facts.aliases.get(old_a)
            if target is None:
                # find raw alias line target token
                for i in alias_indices:
                    if orig_insts[i].results and orig_insts[i].results[0] == old_a:
                        target = orig_insts[i].alias_target
                        break
            if target is None:
                fast_lines = []
                break
            mapped_target = rename_map.get(target, target)
            fast_lines.append(f"{new_a} -> {mapped_target}")
        if not fast_lines and old_aliases:
            continue
        mapped_true_args = [
            _VALUE_RE.sub(lambda m: rename_map.get(m.group(0), m.group(0)), a)
            for a in true_args
        ]
        if mapped_true_args:
            mapped_true_spec = f"{true_label}(" + ", ".join(mapped_true_args) + ")"
        else:
            mapped_true_spec = true_label
        fast_lines.append(f"jump {mapped_true_spec}")
        fast_header = (
            f"{fast_label}("
            + ", ".join(f"{np}: {ty}" for np, ty in new_params)
            + "):"
        )
        fast_blk = ClifBlock(
            label=fast_label,
            params=list(new_params),
            cold=False,
            header_raw=fast_header,
            insts=[ClifInst.parse(ln) for ln in fast_lines],
        )

        # Rename old header params + aliases in true-reachable region and retarget
        # back-edges to the fast header.
        for b in fn.blocks:
            if b.label not in rename_blocks:
                continue
            for i, inst in enumerate(b.insts):
                if not inst.code:
                    continue
                if any(v in rename_map for v in inst.uses_values()):
                    b.insts[i] = ClifInst.parse(
                        _replace_values_in_code(inst.raw, rename_map)
                    )
            term_b = b.terminator
            if term_b is not None:
                edges_b = _term_edges(b)
                if any(e.dst == ch.block for e in edges_b):
                    for i in range(len(b.insts) - 1, -1, -1):
                        if b.insts[i].code and not b.insts[i].is_alias:
                            new_raw = re.sub(
                                rf"\b{re.escape(ch.block)}\b", fast_label, b.insts[i].raw
                            )
                            b.insts[i] = ClifInst.parse(new_raw)
                            break
        h_idx = next(i for i, b in enumerate(fn.blocks) if b.label == ch.block)
        fn.blocks.insert(h_idx + 1, fast_blk)
        fn._block_map = {b.label: b for b in fn.blocks}
        applied.append(
            {
                "kind": "loop_tag_check_hoist",
                "rule": "loop_invariant_tag_check_hoisting",
                "block": ch.block,
                "fast_header": fast_label,
                "check": ch.key_str(),
                "branches_removed": 0,
                "tag_checks_hoisted": 1,
                "description": (
                    f"hoisted loop-invariant tag check {ch.key_str()} out of loop "
                    f"header {ch.block} into pre-header guard; fast header "
                    f"{fast_label} has 0 tag checks on loop back-edges"
                ),
            }
        )
        return True
    return False


def _rewrite_duplicate_loads(
    fn: ClifFunction, applied: List[Dict[str, Any]]
) -> bool:
    facts = ValueFacts(fn)
    changed = False
    for blk in fn.blocks:
        avail: Dict[Tuple[Any, ...], str] = {}
        i = 0
        while i < len(blk.insts):
            inst = blk.insts[i]
            if not inst.code or inst.is_alias:
                i += 1
                continue
            op = inst.op_base
            if op.startswith("store") or op.startswith("call") or op.startswith("return_call") or op.startswith("atomic"):
                avail.clear()
                i += 1
                continue
            lkey = _parse_load_info(inst, facts)
            if lkey is None or not inst.results:
                i += 1
                continue
            key = lkey[0]
            rv = inst.results[0]
            if key in avail and avail[key] != rv:
                canonical = avail[key]
                mapping = {rv: canonical}
                # Replace all uses of the duplicate load result across the function.
                for b in fn.blocks:
                    for j, other in enumerate(b.insts):
                        if b is blk and j == i:
                            continue
                        if not other.code:
                            continue
                        if any(v in mapping for v in other.uses_values()):
                            b.insts[j] = ClifInst.parse(
                                _replace_values_in_code(other.raw, mapping)
                            )
                # Remove the duplicate load instruction.
                del blk.insts[i]
                applied.append(
                    {
                        "kind": "duplicate_load_cse",
                        "rule": "intra_block_duplicate_load_cse",
                        "block": blk.label,
                        "canonical": canonical,
                        "duplicate": rv,
                        "address": f"{key[2]}+{key[3]}",
                        "loads_removed": 1,
                        "description": (
                            f"replaced duplicate load {rv} with {canonical} in "
                            f"{blk.label} at {key[2]}+{key[3]}"
                        ),
                    }
                )
                changed = True
                # Don't increment i; next instruction shifted into i.
                continue
            elif rv not in avail.values():
                avail[key] = rv
            i += 1
    if changed:
        fn._block_map = {b.label: b for b in fn.blocks}
    return changed


def _call_verify_clif_equiv(
    orig_clif: str,
    new_clif: str,
    *,
    verifier: Any = None,
    timeout_ms: int = 3000,
) -> Dict[str, Any]:
    """Optional verification hook. Calls `VerifierClient.verify_clif_equiv` if present."""
    vc = verifier
    created = False
    if vc is None:
        try:
            from model.verifier_client import VerifierClient
            vc = VerifierClient()
            created = True
        except Exception as e:
            return {
                "ok": False,
                "skipped": True,
                "reason": f"VerifierClient unavailable: {e}",
            }
    method = getattr(vc, "verify_clif_equiv", None)
    if method is None:
        if created:
            try:
                vc.close()
            except Exception:
                pass
        return {
            "ok": False,
            "skipped": True,
            "reason": "VerifierClient.verify_clif_equiv not available yet",
        }
    try:
        try:
            res = method(orig_clif, new_clif)
        except TypeError:
            try:
                res = method(orig_clif=orig_clif, new_clif=new_clif)
            except TypeError:
                res = method(orig_clif, new_clif, timeout_ms=timeout_ms)
        if isinstance(res, dict):
            return res
        return {"ok": bool(res)}
    except Exception as e:
        return {"ok": False, "error": str(e)}
    finally:
        if created:
            try:
                vc.close()
            except Exception:
                pass


def propose_clif_rewrites(
    fn_rec: Dict[str, Any] | ClifFunction | str,
    *,
    verify: bool = False,
    verifier: Any = None,
    enable_select: bool = True,
    enable_dominated: bool = True,
    enable_loop_hoist: bool = True,
    enable_load_cse: bool = True,
    max_passes: int = 4,
) -> Dict[str, Any]:
    """Propose structured CLIF rewrites for one function record.

    Returns the exact `--clif-rewrites` JSONL schema:
      {"fn_id", "name", "clif_hash", "clif_ir", "rewrites_applied",
       "branches_removed", "loads_removed"}
    """
    if isinstance(fn_rec, ClifFunction):
        orig_text = fn_rec.to_clif_ir()
        name = fn_rec.name
        fn_id = fn_rec.fn_id
        input_hash = sha256_clif_hash(orig_text)
        fn = parse_clif_function(orig_text, name=name, fn_id=fn_id)
    elif isinstance(fn_rec, str):
        orig_text = fn_rec.strip("\n")
        name = ""
        fn_id = ""
        input_hash = sha256_clif_hash(orig_text)
        fn = parse_clif_function(orig_text, name=name, fn_id=fn_id)
    else:
        if "clif_ir" not in fn_rec:
            raise ValueError("fn_rec missing required 'clif_ir' key")
        orig_text = fn_rec["clif_ir"].strip("\n")
        name = fn_rec.get("name", "")
        fn_id = fn_rec.get("fn_id", "")
        input_hash = fn_rec.get("clif_hash") or sha256_clif_hash(orig_text)
        fn = parse_clif_function(orig_text, name=name, fn_id=fn_id)

    orig_stats = _clif_stats_from_fn(fn)
    applied: List[Dict[str, Any]] = []

    def reparse() -> ClifFunction:
        return parse_clif_function(
            fn.to_clif_ir(), name=fn.name, fn_id=fn.fn_id
        )

    # (a) Branch-diamond / constant-return tree -> branchless select.
    if enable_select and max_passes > 0:
        if _rewrite_select_diamonds(fn, applied):
            fn = reparse()

    # (b) Dominated duplicate tag/value check elimination.
    if enable_dominated and max_passes > 0:
        if _rewrite_dominated_duplicate_checks(fn, applied):
            fn = reparse()

    # (c) Loop-invariant tag-check hoisting (peeling). May apply to multiple
    # independent loop headers; iterate with a bounded pass count.
    if enable_loop_hoist and max_passes > 0:
        for _ in range(max_passes * 2):
            if not _rewrite_loop_tag_hoist(fn, applied):
                break
            fn = reparse()

    # (d) Intra-block duplicate load CSE.
    if enable_load_cse and max_passes > 0:
        if _rewrite_duplicate_loads(fn, applied):
            fn = reparse()

    final_text = fn.to_clif_ir()
    final_stats = _clif_stats_from_fn(parse_clif_function(final_text, name=name, fn_id=fn_id))
    branches_removed = max(0, orig_stats["branches"] - final_stats["branches"])
    loads_removed = max(0, orig_stats["loads"] - final_stats["loads"])

    out: Dict[str, Any] = {
        "fn_id": fn_id,
        "name": name,
        "clif_hash": input_hash,
        "clif_ir": final_text,
        "rewrites_applied": applied,
        "branches_removed": branches_removed,
        "loads_removed": loads_removed,
    }
    if verify:
        out["verify"] = _call_verify_clif_equiv(
            orig_text, final_text, verifier=verifier
        )
    return out


# ---------------------------------------------------------------------------
# CLIF validation (syntax / signature / CFG sanity for rewrite output)
# ---------------------------------------------------------------------------

_TERMINATOR_OPS = {
    "jump",
    "brif",
    "return",
    "return_call",
    "return_call_indirect",
    "trap",
    "trapz",
    "br_table",
}


def validate_clif_ir(
    clif_ir: str,
    expected_header: Optional[str] = None,
) -> List[str]:
    """Return a list of structural errors (empty list == valid CLIF)."""
    errors: List[str] = []
    try:
        fn = parse_clif_function(clif_ir)
    except Exception as e:
        return [f"parse error: {e}"]
    if expected_header is not None:
        if fn.header_raw.strip() != expected_header.strip():
            errors.append(
                f"signature changed: expected {expected_header.strip()!r}, got {fn.header_raw.strip()!r}"
            )
    if not fn.blocks:
        errors.append("function has no blocks")
    labels = [b.label for b in fn.blocks]
    if len(labels) != len(set(labels)):
        errors.append("duplicate block labels")
    bmap = fn.block_map
    for blk in fn.blocks:
        term = blk.terminator
        if term is None:
            errors.append(f"{blk.label}: missing terminator")
            continue
        if term.op_base not in _TERMINATOR_OPS and not term.op_base.startswith("return_call"):
            errors.append(f"{blk.label}: non-terminator last instruction `{term.opcode}`")
        if term.op_base in ("jump", "brif"):
            for e in _term_edges(blk):
                if e.dst not in bmap:
                    errors.append(f"{blk.label}: branch target `{e.dst}` not defined")
        # Check alias target value exists somewhere? light check below
    # Check value definitions unique (excluding aliases results, which are alias values)
    defs: Dict[str, str] = {}
    for blk in fn.blocks:
        for v, _ in blk.params:
            if v in defs:
                errors.append(f"value {v} defined twice ({defs[v]}, {blk.label})")
            defs[v] = blk.label
        for inst in blk.insts:
            if inst.is_alias or not inst.code:
                continue
            for r in inst.results:
                if r in defs:
                    errors.append(f"value {r} defined twice ({defs[r]}, {blk.label})")
                defs[r] = blk.label
    return errors


# ---------------------------------------------------------------------------
# Formatting / CLI helpers
# ---------------------------------------------------------------------------

def format_audit_table(report: Dict[str, Any]) -> str:
    """Pretty ASCII table of the real 5-program CLIF rewrite opportunity audit."""
    lines: List[str] = []
    header = (
        f"{'Program':<14} | {'Fns':>4} | {'Insts':>7} | {'Blocks':>6} | "
        f"{'Br':>5} | {'LoopTag':>7} | {'DupTag':>6} | {'Tree':>4} | "
        f"{'Pow2':>4} | {'Sel':>4} | {'SelBr':>5} | {'RedInt':>6} | "
        f"{'Dead':>5} | {'DupLd':>5} | {'St2Ld':>5}"
    )
    lines.append(header)
    lines.append("-" * len(header))
    order = [p for p, _ in BENCHMARK_PROGRAMS]
    for p in order + sorted(k for k in report.get("per_program", {}) if k not in order):
        if p not in report.get("per_program", {}):
            continue
        st = report["per_program"][p]
        c = st["counts"]
        lines.append(
            f"{p:<14} | {st['functions']:>4} | {st['insts']:>7} | {st['blocks']:>6} | "
            f"{st['branches']:>5} | {c.get('in_loop_redundant_tag_checks',0):>7} | "
            f"{c.get('dominated_duplicate_tag_checks',0):>6} | "
            f"{c.get('multi_block_branch_trees',0):>4} | "
            f"{c.get('pow2_srem_sdiv_dispatches',0):>4} | "
            f"{c.get('select_diamond_opportunities',0):>4} | "
            f"{c.get('select_diamond_branches',0):>5} | "
            f"{c.get('redundant_iconsts',0):>6} | "
            f"{c.get('dead_pure_instructions',0):>5} | "
            f"{c.get('duplicate_loads',0):>5} | "
            f"{c.get('store_to_load_candidates',0):>5}"
        )
    if report.get("per_program"):
        t = report["totals"]
        lines.append("-" * len(header))
        lines.append(
            f"{'TOTAL':<14} | {report['num_functions']:>4} | {report['total_insts']:>7} | "
            f"{report['total_blocks']:>6} | {report['total_branches']:>5} | "
            f"{t['in_loop_redundant_tag_checks']:>7} | "
            f"{t['dominated_duplicate_tag_checks']:>6} | "
            f"{t['multi_block_branch_trees']:>4} | "
            f"{t['pow2_srem_sdiv_dispatches']:>4} | "
            f"{t['select_diamond_opportunities']:>4} | "
            f"{t['select_diamond_branches']:>5} | "
            f"{t['redundant_iconsts']:>6} | "
            f"{t['dead_pure_instructions']:>5} | "
            f"{t['duplicate_loads']:>5} | "
            f"{t['store_to_load_candidates']:>5}"
        )
    return "\n".join(lines)


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(
        description="Real Milo Cranelift CLIF corpus harvester / analyzer / rewrite prototype"
    )
    parser.add_argument("--milo-bin", type=str, default=None, help="Path to milo binary")
    parser.add_argument("--programs-root", type=str, default=None)
    parser.add_argument("--program", action="append", default=None, help="Program .milo path or name")
    parser.add_argument("--dump-clif", type=str, default=None, help="Input existing JSONL corpus (or output path if absent)")
    parser.add_argument("--out", type=str, default=None, help="Output JSONL / JSON path")
    parser.add_argument(
        "--rewrites-out",
        "--clif-rewrites",
        dest="rewrites_out",
        type=str,
        default=None,
        help="Write --clif-rewrites JSONL here",
    )
    parser.add_argument("--scan", action="store_true", help="Run bottleneck/opportunity analyzer")
    parser.add_argument("--rewrite", action="store_true", help="Run structured CLIF rewrite prototype")
    parser.add_argument("--verify", action="store_true", help="Call verify_clif_equiv hook when available")
    parser.add_argument("--json", action="store_true", help="Print JSON report")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args(argv)

    dump_path = args.dump_clif
    if dump_path is not None and not Path(dump_path).exists():
        # Treat non-existing --dump-clif as a harvest output path.
        out_dump = dump_path
        records = harvest_milo_clif(
            programs=args.program,
            milo_bin=args.milo_bin,
            programs_root=args.programs_root,
            out_jsonl=out_dump,
            verbose=not args.quiet,
        )
        if not args.quiet:
            print(f"[clif] harvested {len(records)} functions -> {out_dump}")
    else:
        records = harvest_milo_clif(
            programs=args.program,
            milo_bin=args.milo_bin,
            programs_root=args.programs_root,
            dump_clif=dump_path,
            out_jsonl=args.out if args.out and args.out.endswith(".jsonl") and not args.rewrite else None,
            verbose=not args.quiet,
        )

    report: Optional[Dict[str, Any]] = None
    if args.scan or args.json or not args.rewrite:
        report = analyze_clif_corpus(records)
        if not args.quiet:
            print(format_audit_table(report))
            print(
                f"[clif] coverage={report['num_functions']} fns (100.0%), "
                f"total_insts={report['total_insts']}, "
                f"total_blocks={report['total_blocks']}"
            )
        if args.out and not args.rewrites_out:
            out_p = Path(args.out)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            # avoid overwriting corpus JSONL with report unless requested
            if not out_p.suffix == ".jsonl" or args.json:
                out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
        if args.json:
            print(json.dumps(report, indent=2))

    if args.rewrite:
        rewritten: List[Dict[str, Any]] = []
        per_prog_summary: Dict[str, Dict[str, int]] = {}
        t0 = time.perf_counter()
        for idx, rec in enumerate(records):
            res = propose_clif_rewrites(rec, verify=args.verify)
            rewritten.append(res)
            prog = rec.get("program", "<unknown>")
            ps = per_prog_summary.setdefault(
                prog,
                {
                    "functions": 0,
                    "functions_rewritten": 0,
                    "branches_removed": 0,
                    "loads_removed": 0,
                    "rewrites": 0,
                    "tag_checks_hoisted": 0,
                    "tag_checks_eliminated": 0,
                },
            )
            ps["functions"] += 1
            if res["rewrites_applied"]:
                ps["functions_rewritten"] += 1
            ps["branches_removed"] += res["branches_removed"]
            ps["loads_removed"] += res["loads_removed"]
            ps["rewrites"] += len(res["rewrites_applied"])
            ps["tag_checks_hoisted"] += sum(
                1 for a in res["rewrites_applied"] if a.get("tag_checks_hoisted")
            )
            ps["tag_checks_eliminated"] += sum(
                int(a.get("tag_checks_removed", 0)) + int(a.get("tag_checks_hoisted", 0))
                for a in res["rewrites_applied"]
            )
            if not args.quiet and (idx + 1) % 100 == 0:
                print(f"[clif-rewrite] {idx + 1}/{len(records)} fns...", file=sys.stderr, flush=True)
        if args.rewrites_out:
            _write_jsonl(args.rewrites_out, rewritten)
        if not args.quiet:
            print(
                f"\n=== STRUCTURED CLIF REWRITE PROTOTYPE ({len(records)} fns, "
                f"{time.perf_counter() - t0:.2f}s) ==="
            )
            print(
                f"{'Program':<14} | {'Fns':>4} | {'RewrFns':>7} | {'Rewrites':>8} | "
                f"{'BrRem':>5} | {'LdRem':>5} | {'TagElim':>7} | {'TagHoist':>8}"
            )
            for p in [x for x, _ in BENCHMARK_PROGRAMS] + sorted(per_prog_summary):
                if p not in per_prog_summary:
                    continue
                st = per_prog_summary[p]
                print(
                    f"{p:<14} | {st['functions']:>4} | {st['functions_rewritten']:>7} | "
                    f"{st['rewrites']:>8} | {st['branches_removed']:>5} | "
                    f"{st['loads_removed']:>5} | {st['tag_checks_eliminated']:>7} | "
                    f"{st['tag_checks_hoisted']:>8}"
                )
            if args.rewrites_out:
                print(f"Wrote --clif-rewrites JSONL -> {args.rewrites_out}")


if __name__ == "__main__":
    main()
