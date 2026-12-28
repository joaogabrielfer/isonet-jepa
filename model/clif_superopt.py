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
  * Structured CLIF rewrite pass prototype implementing CLIF Superoptimizer v4:
      (a) branch-diamond / constant-return-tree -> branchless `select` chains
          with safe gating (<=3 pure instructions per arm, never cold),
      (b) dominated duplicate tag/value-check elimination (O(N) dominance sweep),
      (c/I) multi-param / multi-block loop-header tag versioning (chained
          pre-header guards + cloned tag-check-free fast loop, <=25 blocks /
          <=250 insts) plus legacy single-param pre-header guard hoisting,
      (d/K1) intra-block and dominated cross-block duplicate `load` CSE
          (memory-barrier-free backward BFS region),
      (e) global block-param KnownTag fact propagation + branch folding,
      (f) range-proven sadd/ssub/smul overflow-check elimination,
      (h) dead unreachable block / dead pure instruction pruning,
      (J) non-negative power-of-two `srem`/`sdiv` -> `band`/`ushr` strength
          reduction gated by sound signed-64 interval proofs (`lo >= 0`),
      (K2) register-pressure-safe loop-invariant code motion (LICM): only
          expensive ops (`symbol_value`, `imul`, `sdiv/udiv/srem/urem`,
          `clz/ctz/popcnt`, invariant `notrap` load in write-free loops),
          never cheap `iconst` literals, capped at <=4 hoisted values/loop,
      (M) exact 64-bit signed power-of-two `sdiv`/`srem` replacement valid for
          ALL signed 64-bit integers (including negatives and INT64_MIN):
          sign-bias arithmetic right shift, no `lo >= 0` guard required
          (shorter 2-op `ushr`/`band` fast path kept when `lo >= 0` proven),
      (N) empty-trampoline jump threading, single-predecessor superblock
          merging (params rebound via SSA aliases + post-merge intra-block
          CSE/peephole/DCE), and algebraic CLIF peepholes,
      (L) per-function pass-mask gating (`pass_config` / `per_fn_config`),
      (O) Linux eBPF `tnum` (tristate known bits) + coupled signed/unsigned
          interval domain reduction, constant branch folding and redundant
          mask elimination (also feeds tightened ranges to F/J),
      (P) bounded SBBV-Lite static basic block versioning (merge-block
          specialization for distinct predecessor tag/tnum facts, <=4 blocks
          per function, <=14-instruction clones, 100% SSA-safe).
  * CFG/dominator engine uses Cooper-Harvey-Kennedy iterative dominators on
    reverse postorder with Euler interval dominance queries (O(N) per function).
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from collections import Counter, deque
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

# Per-function pass-mask keys (CLIF v5, for neural CLIF-JEPA pass selection).
PASS_CONFIG_KEYS: Tuple[str, ...] = (
    "select",
    "tag_prop",
    "loop_hoist",
    "pow2",
    "load_cse",
    "xblock_load_cse",
    "licm",
    "ovf_elim",
    "dead_prune",
    "signed_pow2",
    "superblock",
    "peephole",
    "tnum",
    "sbbv",
)
PASS_CONFIG_TO_ENABLE: Dict[str, str] = {
    "select": "enable_select",
    "tag_prop": "enable_tag_propagation",
    "loop_hoist": "enable_loop_hoist",
    "pow2": "enable_pow2",
    "load_cse": "enable_load_cse",
    "xblock_load_cse": "enable_xblock_load_cse",
    "licm": "enable_licm",
    "ovf_elim": "enable_overflow_elim",
    "dead_prune": "enable_dead_prune",
    "signed_pow2": "enable_signed_pow2",
    "superblock": "enable_superblock",
    "peephole": "enable_peephole",
    "tnum": "enable_tnum",
    "sbbv": "enable_sbbv",
}
# Additional accepted keys/aliases for legacy configs.
_PASS_CONFIG_ALIAS_TO_CANON: Dict[str, str] = {
    "select": "select",
    "enable_select": "select",
    "tag_prop": "tag_prop",
    "enable_tag_propagation": "tag_prop",
    "dominated": "dominated",
    "enable_dominated": "dominated",
    "loop_hoist": "loop_hoist",
    "enable_loop_hoist": "loop_hoist",
    "pow2": "pow2",
    "enable_pow2": "pow2",
    "load_cse": "load_cse",
    "enable_load_cse": "load_cse",
    "xblock_load_cse": "xblock_load_cse",
    "enable_xblock_load_cse": "xblock_load_cse",
    "licm": "licm",
    "enable_licm": "licm",
    "ovf_elim": "ovf_elim",
    "enable_overflow_elim": "ovf_elim",
    "dead_prune": "dead_prune",
    "enable_dead_prune": "dead_prune",
    "signed_pow2": "signed_pow2",
    "enable_signed_pow2": "signed_pow2",
    "superblock": "superblock",
    "enable_superblock": "superblock",
    "peephole": "peephole",
    "enable_peephole": "peephole",
    "tnum": "tnum",
    "enable_tnum": "tnum",
    "sbbv": "sbbv",
    "enable_sbbv": "sbbv",
    "max_passes": "max_passes",
}
_PASS_CONFIG_RECOGNIZED_KEYS = frozenset(_PASS_CONFIG_ALIAS_TO_CANON.keys()) | frozenset(
    PASS_CONFIG_KEYS
)


def _canonicalize_pass_config(cfg: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Normalize bare/`enable_*` pass keys to canonical keys, preserving order.

    Iterating items in insertion order means that when a merged config has a
    later explicit key (bare or alias) it wins over an earlier one, fixing the
    cross-alias precedence bug between `pass_config` and `per_fn_config`.
    """
    if not cfg:
        return {}
    out: Dict[str, Any] = {}
    for k, v in cfg.items():
        canon = _PASS_CONFIG_ALIAS_TO_CANON.get(str(k))
        if canon is None:
            continue
        if canon == "max_passes":
            try:
                out[canon] = int(v)
            except Exception:
                pass
        else:
            out[canon] = bool(v)
    return out


def _merge_pass_configs(
    base: Optional[Dict[str, Any]], override: Optional[Dict[str, Any]]
) -> Optional[Dict[str, Any]]:
    b = _canonicalize_pass_config(base)
    c = _canonicalize_pass_config(override)
    if not b and not c:
        return None
    out = dict(b)
    out.update(c)
    return out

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
_BLOCK_SPEC_SCAN_RE = re.compile(r"(block\d+)(?:\(([^)]*)\))?")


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


_VALUE_FINDALL = _VALUE_RE.findall
_EMPTY_RESULTS: Tuple[str, ...] = ()
_MISSING = object()
_OPERAND_TRANS = str.maketrans({",": " ", "(": " ", ")": " ", "+": " ", "-": " ", "[": " ", "]": " ", "=": " "})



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


class ClifInst:
    __slots__ = (
        "raw",
        "results",
        "opcode",
        "operands",
        "alias_target",
        "is_alias",
        "_edges",
        "_op_base",
        "_pure",
        "_uses_cache",
    )

    def __init__(
        self,
        raw: str,
        code: str = "",
        comment: str = "",
        results: Optional[List[str]] = None,
        opcode: str = "",
        operands: str = "",
        alias_target: Optional[str] = None,
        is_alias: bool = False,
    ) -> None:
        self.raw = raw
        self.results = results if results is not None else []
        self.opcode = opcode
        self.operands = operands
        self.alias_target = alias_target
        self.is_alias = is_alias
        self._edges = None
        dot = opcode.find(".")
        self._op_base = opcode[:dot] if dot != -1 else opcode
        self._pure = None
        self._uses_cache = None

    @classmethod
    def parse(cls, raw: str) -> "ClifInst":
        raw = raw.rstrip("\n").strip()
        if not raw:
            return cls(raw=raw)
        return cls._parse_stripped(raw)

    @classmethod
    def _parse_stripped(cls, raw: str) -> "ClifInst":
        if ";" not in raw:
            if raw[:1] == "v":
                apos = raw.find("->")
                if apos != -1 and raw[apos - 1 : apos] == " " and raw[apos + 2 : apos + 3] == " ":
                    left = raw[: apos - 1]
                    right = raw[apos + 3 :]
                    if left[:1] == "v" and right[:1] == "v":
                        o = cls.__new__(cls)
                        o.raw = raw
                        o.results = [left]
                        o.opcode = "alias"
                        o.operands = ""
                        o.alias_target = right
                        o.is_alias = True
                        o._edges = None
                        o._op_base = "alias"
                        o._pure = None
                        o._uses_cache = None
                        return o
                eq = raw.find(" = ")
                if eq > 0:
                    lhs = raw[:eq]
                    if "," not in lhs and lhs[:1] == "v":
                        rhs = raw[eq + 3 :]
                        sp = rhs.find(" ")
                        if sp == -1:
                            opcode = rhs
                            operands = ""
                        else:
                            opcode = rhs[:sp]
                            operands = rhs[sp + 1 :]
                            if operands[:1] == " " or operands[-1:] == " ":
                                parts = rhs.split(None, 1)
                                opcode = parts[0]
                                operands = parts[1].strip() if len(parts) > 1 else ""
                        o = cls.__new__(cls)
                        o.raw = raw
                        o.results = [lhs]
                        o.opcode = opcode
                        o.operands = operands
                        o.alias_target = None
                        o.is_alias = False
                        o._edges = None
                        dot = opcode.find(".")
                        o._op_base = opcode[:dot] if dot != -1 else opcode
                        o._pure = None
                        o._uses_cache = None
                        return o
        cpos = raw.find(";")
        if cpos == 0:
            return cls(raw=raw, code="", comment=raw, is_alias=False)
        if cpos != -1:
            code_part = raw[:cpos].rstrip()
            comment = raw[cpos:]
        else:
            code_part = raw
            comment = ""
        # Value alias line: `v391 -> v7` (fast manual check; regex fallback).
        apos = code_part.find("->")
        if apos != -1:
            if apos >= 1 and code_part[apos - 1 : apos] == " " and code_part[apos + 2 : apos + 3] == " ":
                left = code_part[: apos - 1]
                right = code_part[apos + 3 :]
            else:
                left = code_part[:apos].strip()
                right = code_part[apos + 2 :].strip()
            if left[:1] == "v" and right[:1] == "v":
                return cls(
                    raw=raw,
                    code=code_part,
                    comment=comment,
                    results=[left],
                    opcode="alias",
                    operands="",
                    alias_target=right,
                    is_alias=True,
                )
            m = _ALIAS_RE.match(code_part)
            if m:
                return cls(
                    raw=raw,
                    code=code_part,
                    comment=comment,
                    results=[m.group(1)],
                    opcode="alias",
                    operands="",
                    alias_target=m.group(2),
                    is_alias=True,
                )
        results: List[str] = []
        rhs = code_part
        eq = code_part.find("=")
        if eq > 0:
            lhs = code_part[:eq]
            if "," in lhs:
                parts_lhs = lhs.split(",")
                results = [tok.strip() for tok in parts_lhs]
                if all(tok[:1] == "v" for tok in results):
                    rhs = code_part[eq + 1 :].strip()
                else:
                    results = []
            else:
                lhs_s = lhs.strip()
                if lhs_s[:1] == "v":
                    results = [lhs_s]
                    rhs = code_part[eq + 1 :].strip()
        if not rhs:
            return cls(raw=raw, code=code_part, comment=comment, results=results)
        parts = rhs.split(None, 1)
        opcode = parts[0]
        operands = parts[1] if len(parts) > 1 else ""
        return cls(
            raw=raw,
            code=code_part,
            comment=comment,
            results=results,
            opcode=opcode,
            operands=operands,
        )

    @property
    def code(self) -> str:
        raw = self.raw
        if raw[:1] == ";":
            return ""
        c = raw.find(";")
        return raw if c == -1 else raw[:c].rstrip()

    @property
    def comment(self) -> str:
        raw = self.raw
        if raw[:1] == ";":
            return raw
        c = raw.find(";")
        return raw[c:] if c != -1 else ""

    @property
    def op_base(self) -> str:
        return self._op_base

    def uses_values(self) -> List[str]:
        if self.is_alias:
            target = self.alias_target
            cache = getattr(self, "_uses_cache", None)
            if cache is None:
                cache = [target] if target else []
                self._uses_cache = cache
            return cache
        cache = getattr(self, "_uses_cache", None)
        if cache is None:
            ops = self.operands
            cache = _VALUE_FINDALL(ops) if "v" in ops else []
            self._uses_cache = cache
        return cache

    def render(self) -> str:
        return self.raw

    def with_code(self, new_code: str) -> "ClifInst":
        raw = new_code + (self.comment if self.comment else "")
        return ClifInst.parse(raw)


class _CodeInst:
    __slots__ = ("raw", "results", "opcode", "operands", "_op_base", "_edges", "_pure", "_uses_cache")
    alias_target = None
    is_alias = False

    def __init__(self, raw: str, results: List[str], opcode: str, operands: str, op_base: str) -> None:
        self.raw = raw
        self.results = results
        self.opcode = opcode
        self.operands = operands
        self._op_base = op_base


class _AliasInst:
    __slots__ = ("raw", "results", "alias_target")
    opcode = "alias"
    operands = ""
    is_alias = True
    _op_base = "alias"

    def __init__(self, raw: str, left: str, right: str) -> None:
        self.raw = raw
        self.results = [left]
        self.alias_target = right

    def uses_values(self) -> List[str]:
        target = self.alias_target
        return [target] if target else []


class _CommentInst:
    __slots__ = ("raw",)
    results: Tuple[str, ...] = ()
    opcode = ""
    operands = ""
    alias_target = None
    is_alias = False
    _op_base = ""

    def __init__(self, raw: str) -> None:
        self.raw = raw

    def uses_values(self) -> List[str]:
        return []


for _cls in (_CodeInst, _AliasInst, _CommentInst):
    _cls.code = ClifInst.code  # type: ignore[attr-defined]
    _cls.comment = ClifInst.comment  # type: ignore[attr-defined]
    _cls.op_base = ClifInst.op_base  # type: ignore[attr-defined]
    _cls.render = ClifInst.render  # type: ignore[attr-defined]
    _cls.with_code = ClifInst.with_code  # type: ignore[attr-defined]
_CodeInst.uses_values = ClifInst.uses_values  # type: ignore[attr-defined]


@dataclass(slots=True)
class ClifEdge:
    src: str
    dst: str
    kind: str  # jump | true | false
    target_spec: str  # raw `blockN(args...)`
    cond: Optional[str] = None
    src_idx: int = -1
    _args: Optional[List[str]] = None

    @property
    def args(self) -> List[str]:
        a = self._args
        if a is None:
            spec = self.target_spec
            p = spec.find("(")
            if p == -1:
                a = []
            else:
                end = spec.rfind(")")
                inner = spec[p + 1 : end] if end != -1 else spec[p + 1 :]
                a = [x.strip() for x in inner.split(",")] if inner.strip() else []
            self._args = a
        return a


@dataclass(slots=True)
class ClifBlock:
    label: str
    params: List[Tuple[str, str]]
    cold: bool
    header_raw: str
    insts: List[ClifInst] = field(default_factory=list)
    _code_cache: Optional[List[ClifInst]] = field(default=None, repr=False)
    _alias_cache: Optional[List[ClifInst]] = field(default=None, repr=False)

    def _ensure_caches(self) -> None:
        if self._code_cache is None or self._alias_cache is None:
            code: List[ClifInst] = []
            aliases: List[ClifInst] = []
            for i in self.insts:
                if not i.opcode:
                    continue
                if i.is_alias:
                    aliases.append(i)
                elif i.opcode:
                    code.append(i)
            self._code_cache = code
            self._alias_cache = aliases

    @property
    def code_insts(self) -> List[ClifInst]:
        if self._code_cache is None or self._alias_cache is None:
            self._ensure_caches()
        return self._code_cache  # type: ignore[return-value]

    @property
    def alias_insts(self) -> List[ClifInst]:
        if self._code_cache is None or self._alias_cache is None:
            self._ensure_caches()
        return self._alias_cache  # type: ignore[return-value]

    def invalidate(self) -> None:
        self._code_cache = None
        self._alias_cache = None

    def render(self) -> List[str]:
        lines = [self.header_raw]
        lines.extend("    " + inst.raw for inst in self.insts if inst.raw)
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


@dataclass(slots=True)
class ClifFunction:
    name: str
    fn_id: Any
    fn_ref: str
    header_raw: str
    preamble: List[str] = field(default_factory=list)
    blocks: List[ClifBlock] = field(default_factory=list)
    _block_map: Dict[str, ClifBlock] = field(default_factory=dict)
    _versioned_headers: Set[str] = field(default_factory=set)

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
        if self.preamble:
            lines.extend("    " + p.strip() for p in self.preamble if p.strip())
            lines.append("")
        for i, blk in enumerate(self.blocks):
            lines.extend(blk.render())
            if i + 1 < len(self.blocks):
                lines.append("")
        lines.append("}")
        return "\n".join(lines)


def _parse_block_header(line: str) -> Optional[Tuple[str, List[Tuple[str, str]], bool, str]]:
    s = line if line[:1] != " " else line.strip()
    if s[:5] != "block":
        return None
    colon = s.rfind(":")
    if colon == -1 or s[colon + 1 :].strip():
        return None
    head = s[:colon].rstrip()
    cold = False
    if head.endswith(" cold"):
        cold = True
        head = head[:-5].rstrip()
    p = head.find("(")
    params: List[Tuple[str, str]] = []
    if p == -1:
        label = head
    else:
        if head[-1:] != ")":
            return None
        label = head[:p]
        inner = head[p + 1 : -1]
        if inner:
            for part in inner.split(","):
                if part[:1] == " ":
                    part = part[1:]
                if ": " in part:
                    v, ty = part.split(": ", 1)
                    params.append((v.strip(), ty.strip()))
                elif ":" in part:
                    v, ty = part.split(":", 1)
                    params.append((v.strip(), ty.strip()))
                else:
                    params.append((part.strip(), ""))
    if len(label) <= 5 or not label[5:].isdigit():
        return None
    return label, params, cold, s


def parse_clif_function(
    clif_ir: str,
    *,
    name: str = "",
    fn_id: Any = None,
) -> ClifFunction:
    lines = (clif_ir.replace("\r\n", "\n") if "\r\n" in clif_ir else clif_ir).split("\n")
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
    parse_inst = ClifInst._parse_stripped
    code_inst = _CodeInst
    alias_inst = _AliasInst
    comment_inst = _CommentInst
    for raw_line in inner:
        if not raw_line:
            continue
        if raw_line[0] == " ":
            if raw_line.startswith("    ") and raw_line[-1] not in " \t\r":
                s = raw_line[4:]
            else:
                s = raw_line.strip()
        elif raw_line[-1] in " \t\r":
            s = raw_line.rstrip()
        else:
            s = raw_line
        if not s:
            continue
        c0 = s[0]
        if c0 == "b" and s.startswith("block"):
            bh = _parse_block_header(s)
            if bh is not None:
                label, params, cold, hdr_raw = bh
                current = ClifBlock(label=label, params=params, cold=cold, header_raw=hdr_raw)
                current._code_cache = []
                current._alias_cache = []
                blocks.append(current)
                continue
        if current is None:
            preamble.append(s)
            continue
        cpos = s.find(";")
        if cpos == 0:
            current.insts.append(comment_inst(s))
            continue
        body = s if cpos == -1 else s[:cpos].rstrip()
        if body and body[0] == "v":
            lhs, sep_eq, rhs = body.partition(" = ")
            if sep_eq:
                if "," in lhs:
                    results = [tok.strip() for tok in lhs.split(",")]
                else:
                    results = [lhs]
                sp = rhs.find(" ")
                if sp == -1:
                    opcode = rhs
                    operands = ""
                else:
                    opcode = rhs[:sp]
                    operands = rhs[sp + 1 :]
                dot = opcode.find(".")
                o = code_inst(s, results, opcode, operands, opcode[:dot] if dot != -1 else opcode)
                current.insts.append(o)
                current._code_cache.append(o)
                continue
            left, sep_arr, right = body.partition(" -> ")
            if sep_arr:
                o = alias_inst(s, left, right)
                current.insts.append(o)
                current._alias_cache.append(o)
                continue
        elif body:
            sp = body.find(" ")
            if sp == -1:
                opcode = body
                operands = ""
            else:
                opcode = body[:sp]
                operands = body[sp + 1 :]
            dot = opcode.find(".")
            o = code_inst(s, _EMPTY_RESULTS, opcode, operands, opcode[:dot] if dot != -1 else opcode)
            current.insts.append(o)
            current._code_cache.append(o)
            continue
        o = parse_inst(s)
        current.insts.append(o)
        if o.is_alias:
            current._alias_cache.append(o)
        elif o.opcode:
            current._code_cache.append(o)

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
    p = spec.find("(")
    if p == -1:
        return spec, []
    label = spec[:p].strip()
    end = spec.rfind(")")
    inner = spec[p + 1 : end] if end != -1 else spec[p + 1 :]
    if not inner.strip():
        return label, []
    return label, [a.strip() for a in inner.split(",")]


def _block_label_of_spec(spec: str) -> str:
    p = spec.find("(")
    return spec[:p].strip() if p != -1 else spec.strip()


def _term_edges(block: ClifBlock, term: Optional[ClifInst] = None) -> List[ClifEdge]:
    if term is None:
        insts = block.insts
        if insts:
            term = insts[-1]
            if term.is_alias or not term.opcode:
                term = block.terminator
        else:
            term = None
    if term is None:
        return []
    cached = getattr(term, "_edges", None)
    if cached is not None:
        return cached
    op = term._op_base
    edges: List[ClifEdge]
    if op == "jump":
        ops = term.operands.strip()
        label = _block_label_of_spec(ops)
        edges = [
            ClifEdge(
                src=block.label,
                dst=label,
                kind="jump",
                target_spec=ops,
            )
        ]
    elif op == "brif":
        s = term.operands
        c1 = s.find(",")
        if c1 == -1:
            edges = []
        else:
            cond = s[:c1].strip()
            rest = s[c1 + 1 :]
            depth = 0
            c2 = -1
            for i, ch in enumerate(rest):
                if ch == "(":
                    depth += 1
                elif ch == ")":
                    depth -= 1
                elif ch == "," and depth == 0:
                    c2 = i
                    break
            if c2 == -1:
                edges = []
            else:
                tspec = rest[:c2].strip()
                fspec = rest[c2 + 1 :].strip()
                tl = _block_label_of_spec(tspec)
                fl = _block_label_of_spec(fspec)
                edges = [
                    ClifEdge(block.label, tl, "true", tspec, cond),
                    ClifEdge(block.label, fl, "false", fspec, cond),
                ]
    elif op in ("return", "return_call", "return_call_indirect", "trap", "trapz"):
        edges = []
    elif op == "br_table":
        edges = []
        for m in _BLOCK_SPEC_SCAN_RE.finditer(term.operands):
            spec = m.group(0)
            label = m.group(1)
            inner = m.group(2)
            args = [a.strip() for a in inner.split(",")] if inner else []
            edges.append(ClifEdge(block.label, label, "jump", spec, None, -1, args))
    else:
        edges = []
        for m in _BLOCK_REF_RE.finditer(term.operands):
            spec = m.group(0)
            label = _block_label_of_spec(spec)
            edges.append(ClifEdge(block.label, label, "jump", spec))
    term._edges = edges
    return edges


def _build_cfg(fn: ClifFunction) -> Dict[str, Any]:
    """Build CFG + O(N) Cooper-Harvey-Kennedy dominator tree (Euler intervals)."""
    blocks = fn.blocks
    n = len(blocks)
    labels = [b.label for b in blocks]
    idx = {lab: i for i, lab in enumerate(labels)}
    bmap = fn.block_map
    if n == 0:
        return {
            "labels": [],
            "idx": {},
            "bmap": bmap,
            "entry": "",
            "idom_idx": [],
            "tin": [],
            "tout": [],
            "reachable": [],
            "preds_edges_idx": [],
            "n": 0,
        }
    succ_edges: List[List[ClifEdge]] = [[] for _ in range(n)]
    preds_edges_idx: List[List[ClifEdge]] = [[] for _ in range(n)]
    idx_get = idx.get
    get_edges = _term_edges
    for bi, blk in enumerate(blocks):
        for e in get_edges(blk):
            j = idx_get(e.dst)
            if j is not None:
                e.src_idx = bi
                succ_edges[bi].append(e)
                preds_edges_idx[j].append(e)
    entry_label = "block0" if "block0" in idx else labels[0]
    entry = idx[entry_label]

    # Iterative DFS postorder -> reverse postorder (RPO), also reachability.
    visited = [False] * n
    post: List[int] = []
    visited[entry] = True
    stack: List[int] = [entry]
    spos: List[int] = [0]
    while stack:
        v = stack[-1]
        succs = succ_edges[v]
        si = spos[-1]
        if si < len(succs):
            spos[-1] = si + 1
            w = idx_get(succs[si].dst)
            if w is not None and not visited[w]:
                visited[w] = True
                stack.append(w)
                spos.append(0)
        else:
            stack.pop()
            spos.pop()
            post.append(v)
    rpo = post[::-1]
    rpo_pos = [-1] * n
    for i, b in enumerate(rpo):
        rpo_pos[b] = i

    # Cooper-Harvey-Kennedy uses predecessor edges directly (duplicates are
    # harmless for meet/intersection on RPO).
    pred_edges = preds_edges_idx
    # Cooper-Harvey-Kennedy iterative dominator idom on RPO.
    idom_idx = [-1] * n
    idom_idx[entry] = entry
    changed = True
    it = 0
    while changed and it < 1000:
        changed = False
        it += 1
        for b in rpo[1:]:
            ps = pred_edges[b]
            if not ps:
                continue
            new = -1
            for pe in ps:
                p = pe.src_idx
                if idom_idx[p] == -1:
                    continue
                if new == -1:
                    new = p
                else:
                    f1, f2 = p, new
                    while f1 != f2:
                        r1 = rpo_pos[f1]
                        r2 = rpo_pos[f2]
                        while r1 > r2:
                            f1 = idom_idx[f1]
                            r1 = rpo_pos[f1]
                        while r2 > r1:
                            f2 = idom_idx[f2]
                            r2 = rpo_pos[f2]
                    new = f1
            if new != -1 and idom_idx[b] != new:
                idom_idx[b] = new
                changed = True

    # Dominator tree via first_child/next_sib arrays, then Euler tin/tout.
    first_child = [-1] * n
    next_sib = [-1] * n
    for b in reversed(rpo[1:]):
        p = idom_idx[b]
        if p != -1:
            next_sib[b] = first_child[p]
            first_child[p] = b
    tin = [-1] * n
    tout = [-1] * n
    if visited[entry]:
        tin[entry] = 0
        timer = 1
        estack: List[int] = [entry]
        ecursor: List[int] = [first_child[entry]]
        while estack:
            v = estack[-1]
            c = ecursor[-1]
            if c != -1:
                ecursor[-1] = next_sib[c]
                tin[c] = timer
                timer += 1
                estack.append(c)
                ecursor.append(first_child[c])
            else:
                tout[v] = timer - 1
                estack.pop()
                ecursor.pop()

    return {
        "labels": labels,
        "idx": idx,
        "bmap": bmap,
        "entry": entry_label,
        "idom_idx": idom_idx,
        "tin": tin,
        "tout": tout,
        "reachable": visited,
        "preds_edges_idx": preds_edges_idx,
        "n": n,
    }


def _cfg_dominates(cfg: Dict[str, Any], a_label: str, b_label: str) -> bool:
    ia = cfg["idx"].get(a_label)
    ib = cfg["idx"].get(b_label)
    if ia is None or ib is None:
        return False
    tin = cfg["tin"]
    tout = cfg["tout"]
    if tin[ia] == -1 or tin[ib] == -1:
        return False
    return tin[ia] <= tin[ib] and tout[ib] <= tout[ia]


def _cfg_dominates_i(cfg: Dict[str, Any], ia: int, ib: int) -> bool:
    tin = cfg["tin"]
    tout = cfg["tout"]
    if ia < 0 or ib < 0 or tin[ia] == -1 or tin[ib] == -1:
        return False
    return tin[ia] <= tin[ib] and tout[ib] <= tout[ia]


def _cfg_backedges_into(cfg: Dict[str, Any], header_label: str) -> List[ClifEdge]:
    hi = cfg["idx"].get(header_label)
    if hi is None or not cfg["reachable"][hi]:
        return []
    out: List[ClifEdge] = []
    tin = cfg["tin"]
    tout = cfg["tout"]
    th = tin[hi]
    toh = tout[hi]
    for e in cfg["preds_edges_idx"][hi]:
        src = e.src_idx
        if tin[src] != -1 and th <= tin[src] and tout[src] <= toh:
            out.append(e)
    return out


def _loop_nodes_for_header(cfg: Dict[str, Any], header_label: str) -> Set[str]:
    """Proper natural-loop node set: header + backedge sources' dominated region."""
    labels = cfg["labels"]
    hi = cfg["idx"].get(header_label)
    if hi is None or not cfg["reachable"][hi]:
        return set()
    preds_edges = cfg["preds_edges_idx"]
    body: Set[int] = {hi}
    for e in preds_edges[hi]:
        p = e.src_idx
        if not _cfg_dominates_i(cfg, hi, p):
            continue
        stack = [p]
        while stack:
            cur = stack.pop()
            if cur in body:
                continue
            if not _cfg_dominates_i(cfg, hi, cur):
                continue
            body.add(cur)
            for pe in preds_edges[cur]:
                q = pe.src_idx
                if q not in body and _cfg_dominates_i(cfg, hi, q):
                    stack.append(q)
    return {labels[i] for i in body}


def _resolve_aliases(fn: ClifFunction) -> Dict[str, str]:
    alias: Dict[str, str] = {}
    for blk in fn.blocks:
        for inst in blk.insts:
            if inst.is_alias and inst.alias_target:
                alias[inst.results[0]] = inst.alias_target
    resolved: Dict[str, str] = {}
    for v in alias:
        if v in resolved:
            continue
        cur = v
        path: List[str] = []
        seen: Optional[Set[str]] = None
        while cur in alias and cur not in resolved:
            if len(path) > 512:
                if seen is None:
                    seen = set(path)
                if cur in seen:
                    break
                seen.add(cur)
            path.append(cur)
            cur = alias[cur]
        target = resolved.get(cur, cur)
        for p in path:
            resolved[p] = target
    return resolved


class ValueFacts:
    """Lightweight use/def, alias, constant & producer facts for a CLIF function."""

    def __init__(self, fn: ClifFunction):
        self.fn = fn
        self.aliases: Dict[str, str] = {}
        self._alias_resolved: Dict[str, str] = {}
        self.producer: Dict[str, ClifInst] = {}
        self.def_block: Dict[str, str] = {}
        self.const: Dict[str, int] = {}
        self._uses: Optional[Dict[str, List[Tuple[str, int, ClifInst]]]] = None
        self._max_v: Optional[int] = None
        self.overflow_insts: List[Tuple[str, ClifInst]] = []
        self.brif_insts: List[Tuple[str, ClifInst]] = []
        self.mem_insts: List[Tuple[str, ClifInst]] = []
        self.param_info: Dict[str, Tuple[str, int]] = {}
        self.param_types: Dict[str, str] = {}
        producer = self.producer
        const = self.const
        def_block = self.def_block
        alias = self.aliases
        parse_imm = _parse_int_imm
        for b in fn.blocks:
            blabel = b.label
            for pi, (v, ty) in enumerate(b.params):
                def_block[v] = blabel
                self.param_info[v] = (blabel, pi)
                self.param_types[v] = ty
            for inst in b.alias_insts:
                rs = inst.results
                if rs:
                    if inst.alias_target:
                        alias[rs[0]] = inst.alias_target
            for inst in b.code_insts:
                for r in inst.results:
                    producer[r] = inst
                    def_block[r] = blabel
                opc = inst.opcode
                c = opc[0] if opc else ""
                if c == "s":
                    if "overflow" in opc:
                        self.overflow_insts.append((blabel, inst))
                    elif inst._op_base.startswith("store"):
                        self.mem_insts.append((blabel, inst))
                elif c == "b" and inst._op_base == "brif":
                    self.brif_insts.append((blabel, inst))
                elif c == "l" or c == "u":
                    opb = inst._op_base
                    if opb.startswith("load") or opb.startswith("uload"):
                        self.mem_insts.append((blabel, inst))
                elif c == "c":
                    if inst._op_base.startswith("call"):
                        self.mem_insts.append((blabel, inst))
                elif c == "a":
                    if inst._op_base.startswith("atomic"):
                        self.mem_insts.append((blabel, inst))
                elif c == "r":
                    if inst._op_base.startswith("return_call"):
                        self.mem_insts.append((blabel, inst))

    @property
    def max_v(self) -> int:
        mv = self._max_v
        if mv is not None:
            return mv
        mv = 0
        for b in self.fn.blocks:
            for pv, _ty in b.params:
                try:
                    n = int(pv[1:])
                    if n > mv:
                        mv = n
                except Exception:
                    pass
            for inst in b.alias_insts:
                rs = inst.results
                if rs:
                    try:
                        n = int(rs[0][1:])
                        if n > mv:
                            mv = n
                    except Exception:
                        pass
            for inst in b.code_insts:
                for r in inst.results:
                    try:
                        n = int(r[1:])
                        if n > mv:
                            mv = n
                    except Exception:
                        pass
        self._max_v = mv
        return mv

    @property
    def uses(self) -> Dict[str, List[Tuple[str, int, ClifInst]]]:
        if self._uses is None:
            uses: Dict[str, List[Tuple[str, int, ClifInst]]] = {}
            for b in self.fn.blocks:
                blabel = b.label
                for ii, inst in enumerate(b.insts):
                    if not inst.opcode:
                        continue
                    for v in inst.uses_values():
                        uses.setdefault(v, []).append((blabel, ii, inst))
            self._uses = uses
        return self._uses

    def resolve(self, v: str) -> str:
        resolved = self._alias_resolved
        r = resolved.get(v)
        if r is not None:
            return r
        alias = self.aliases
        if v not in alias:
            return v
        cur = v
        path: List[str] = []
        while cur in alias:
            cached = resolved.get(cur)
            if cached is not None:
                cur = cached
                break
            path.append(cur)
            cur = alias[cur]
            if len(path) > 512:
                break
        for p in path:
            resolved[p] = cur
        return cur

    def get_const(self, v: str) -> Optional[int]:
        v = v.strip()
        if v in self.const:
            return self.const[v]
        rv = self.resolve(v)
        if rv in self.const:
            val = self.const[rv]
            self.const[v] = val
            return val
        inst = self.producer.get(rv)
        if inst is not None:
            if inst._op_base == "iconst":
                val = _parse_int_imm(inst.operands)
                if val is not None:
                    self.const[rv] = val
                    self.const[v] = val
                    return val
        return None


# ---------------------------------------------------------------------------
# Tag/value check extraction
# ---------------------------------------------------------------------------

@dataclass(slots=True)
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
    ops = inst.operands
    c = ops.find(",")
    if c == -1:
        return None
    left = ops[:c].split()
    if len(left) < 2:
        left = ops[:c].strip().split(None, 1)
        if len(left) < 2:
            return None
    return left[0], left[1], ops[c + 1 :].strip()


def _extract_checks(fn: ClifFunction, facts: ValueFacts) -> List[CheckInfo]:
    checks: List[CheckInfo] = []
    bmap = fn.block_map
    resolve = facts.resolve
    producer = facts.producer
    def_block = facts.def_block
    consts = facts.const
    parse_imm = _parse_int_imm

    def quick_const(tok: str) -> Optional[int]:
        c = consts.get(tok)
        if c is not None:
            return c
        rv = resolve(tok)
        c = consts.get(rv)
        if c is not None:
            consts[tok] = c
            return c
        inst = producer.get(rv)
        if inst is not None and inst._op_base == "iconst":
            c = parse_imm(inst.operands)
            if c is not None:
                consts[rv] = c
                consts[tok] = c
                return c
        return None

    for blk_label, term in facts.brif_insts:
        blk = bmap.get(blk_label)
        if blk is None or blk.terminator is not term:
            continue
        ops = term.operands
        c1 = ops.find(",")
        if c1 == -1:
            continue
        cond = ops[:c1].strip()
        cond_leaf = resolve(cond)
        def_inst = producer.get(cond_leaf)
        if def_inst is None:
            def_inst = producer.get(cond)
        if def_inst is None or def_inst._op_base != "icmp":
            continue
        if def_block.get(cond_leaf, blk_label) != blk_label:
            continue
        parsed = _parse_icmp(def_inst)
        if parsed is None:
            continue
        cc, a, b = parsed
        if cc != "eq" and cc != "ne":
            continue
        ca = quick_const(a)
        cb = quick_const(b)
        const_val: Optional[int] = None
        var: Optional[str] = None
        if cb is not None and ca is None:
            const_val = cb
            var = a
        elif ca is not None and cb is None:
            const_val = ca
            var = b
        elif cc == "eq" and ca is not None and cb is not None:
            var = a
            const_val = cb
        if const_val is None or var is None:
            continue
        edges = _term_edges(blk, term)
        if len(edges) < 2:
            continue
        e0, e1 = edges[0], edges[1]
        tspec, fspec = e0.target_spec, e1.target_spec
        tl, fl = e0.dst, e1.dst
        rvar = resolve(var)
        is_tag = False
        base = rvar
        kind = "value"
        vinst = producer.get(rvar)
        check_values: List[str] = []
        if vinst is not None:
            opb = vinst._op_base
            if opb == "ireduce" or opb == "uextend" or opb == "sextend":
                apos = vinst.operands.find(",")
                if apos == -1:
                    arg = vinst.operands.strip()
                    base = resolve(arg)
                    is_tag = opb == "ireduce" and (
                        vinst.opcode == "ireduce.i32" or vinst.opcode == "ireduce"
                    )
                    kind = "tag" if is_tag else "value"
                    check_values.extend(vinst.results)
        check_values.extend([cond, def_inst.results[0] if def_inst.results else cond, var])
        if rvar != var:
            check_values.append(rvar)
        key = (kind, base, const_val)
        checks.append(
            CheckInfo(
                block=blk_label,
                inst_idx=0,
                term_idx=0,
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
                true_args=_EMPTY_RESULTS,  # type: ignore[arg-type]
                false_args=_EMPTY_RESULTS,  # type: ignore[arg-type]
                true_value=cc == "eq",
                check_values=check_values,
            )
        )
    return checks


def _const_power_of_two(x: int) -> bool:
    return x > 0 and (x & (x - 1)) == 0


# ---------------------------------------------------------------------------
# Analyzer: five bottleneck / rewrite-opportunity categories
# ---------------------------------------------------------------------------

def _dominated_check_truths(
    checks: List[CheckInfo], cfg: Dict[str, Any]
) -> Dict[str, bool]:
    """O(N + checks) dominance-interval sweep for duplicate check elimination.

    Returns {check_block_label: found_key_truth} where found_key_truth is the
    truth value of `base == const` established by a dominating duplicate check.
    """
    if not checks:
        return {}
    idx = cfg["idx"]
    tin = cfg["tin"]
    tout = cfg["tout"]
    labels = cfg["labels"]
    n = cfg["n"]
    by_block: Dict[str, CheckInfo] = {}
    starts: Dict[int, List[Tuple[Tuple[Any, ...], bool]]] = {}
    ends: Dict[int, List[Tuple[Tuple[Any, ...], bool]]] = {}
    for ach in checks:
        by_block[ach.block] = ach
        bi = idx.get(ach.block)
        if bi is None or tin[bi] == -1:
            continue
        key2 = (ach.key, ach.cc)
        for target_label, truth in (
            (ach.true_label, ach.cc == "eq"),
            (ach.false_label, ach.cc != "eq"),
        ):
            ti = idx.get(target_label)
            if ti is None or tin[ti] == -1 or ti == bi:
                continue
            unique = True
            for pe in cfg["preds_edges_idx"][ti]:
                q = pe.src_idx
                if q != bi and not _cfg_dominates_i(cfg, ti, q):
                    unique = False
                    break
            if not unique:
                continue
            lpos = tin[ti]
            rpos = tout[ti] + 1
            starts.setdefault(lpos, []).append((key2, truth))
            ends.setdefault(rpos, []).append((key2, truth))
    if not starts:
        return {}
    order: List[Optional[str]] = [None] * n
    for i, lab in enumerate(labels):
        t = tin[i]
        if t >= 0:
            order[t] = lab
    active: Dict[Tuple[Any, ...], int] = {}
    # encode counts as bitmask-ish: low bits true count, high false? use two dicts
    active_t: Dict[Tuple[Any, ...], int] = {}
    active_f: Dict[Tuple[Any, ...], int] = {}
    out: Dict[str, bool] = {}
    for pos in range(n):
        ev = ends.get(pos)
        if ev:
            for key2, truth in ev:
                d = active_t if truth else active_f
                c = d.get(key2, 0) - 1
                if c > 0:
                    d[key2] = c
                else:
                    d.pop(key2, None)
        ev = starts.get(pos)
        if ev:
            for key2, truth in ev:
                d = active_t if truth else active_f
                d[key2] = d.get(key2, 0) + 1
        lab = order[pos]
        if lab is None:
            continue
        ch = by_block.get(lab)
        if ch is None:
            continue
        key2 = (ch.key, ch.cc)
        ct = active_t.get(key2, 0)
        cf = active_f.get(key2, 0)
        if ct and not cf:
            out[lab] = True
        elif cf and not ct:
            out[lab] = False
    return out


def _is_pure_instance(inst: ClifInst) -> bool:
    cached = getattr(inst, "_pure", None)
    if cached is not None:
        return cached
    if inst.is_alias or not inst.opcode:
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
        inst._pure = False
        return False
    if op.startswith(("load", "uload", "sload", "store", "call", "return_call", "atomic", "trap")):
        inst._pure = False
        return False
    inst._pure = True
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
        instp = facts.producer.get(rv)
        if instp is not None:
            if instp.op_base in ("icmp", "fcmp") or instp.op_base.startswith("icmp"):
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
        bedges = _cfg_backedges_into(cfg, ch.block)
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
    dominated_truths = _dominated_check_truths(checks, cfg)
    dup_fold_targets: Dict[str, str] = {}  # block -> label to fold to
    for ch in checks:
        b = ch.block
        if b not in dominated_truths:
            continue
        found_key_truth = dominated_truths[b]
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
            if not inst.is_alias or not inst.opcode:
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


_AN_RECS: Optional[Sequence[Any]] = None


def _analyze_one_record(rec: Any) -> Optional[Dict[str, Any]]:
    if isinstance(rec, ClifFunction):
        fn = rec
        clif_str = fn.to_clif_ir()
        rec_dict: Dict[str, Any] = {
            "name": fn.name,
            "fn_id": fn.fn_id,
            "clif_hash": sha256_clif_hash(clif_str),
        }
        prog = ""
    else:
        if "clif_ir" not in rec:
            return None
        clif_str = rec["clif_ir"]
        name = rec.get("name", "")
        fn_id = rec.get("fn_id")
        prog = rec.get("program", "")
        rec_dict = dict(rec)
        if rec_dict.get("clif_hash") is None:
            rec_dict["clif_hash"] = sha256_clif_hash(clif_str)
        try:
            fn = parse_clif_function(clif_str, name=name, fn_id=fn_id)
        except Exception:
            return None
    res = _analyze_function(rec_dict, fn, program=prog)
    res["insts_total"] = len(fn.blocks) and sum(len(b.insts_only) for b in fn.blocks)
    return res


def _analyze_index_worker(i: int) -> Optional[Dict[str, Any]]:
    assert _AN_RECS is not None
    return _analyze_one_record(_AN_RECS[i])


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

    results: List[Optional[Dict[str, Any]]]
    if len(functions) >= 64:
        try:
            import multiprocessing as mp

            if "fork" not in mp.get_all_start_methods():
                raise RuntimeError
            global _AN_RECS
            _AN_RECS = functions
            workers = min(12, os.cpu_count() or 1)
            ctx = mp.get_context("fork")
            chunksize = max(1, len(functions) // (workers * 8))
            with ctx.Pool(processes=workers) as pool:
                results = list(pool.imap(_analyze_index_worker, range(len(functions)), chunksize=chunksize))
            _AN_RECS = None
        except Exception:
            _AN_RECS = None
            results = [_analyze_one_record(r) for r in functions]
    else:
        results = [_analyze_one_record(r) for r in functions]
    for res in results:
        if res is None:
            continue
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
        code = blk.code_insts
        insts += len(code)
        for inst in code:
            op = inst._op_base
            if op == "brif":
                branches += 1
            elif op == "jump":
                jumps += 1
            elif op == "return":
                pass
            c = op[0] if op else ""
            if c == "l" or c == "u" or c == "s":
                if op.startswith("load") or op.startswith("uload") or op.startswith("sload") or op == "stack_load":
                    loads += 1
                if op.startswith("store") or op == "stack_store":
                    stores += 1
                if "overflow" in op:
                    overflows += 1
            elif c == "c" or c == "r":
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


def _find_top_select_roots(
    fn: ClifFunction,
    cfg: Optional[Dict[str, Any]] = None,
    facts: Optional[ValueFacts] = None,
) -> List[str]:
    bmap = fn.block_map
    block_term: Dict[str, ClifInst] = {}

    def get_term(label: str) -> Optional[ClifInst]:
        term = block_term.get(label, _MISSING)
        if term is _MISSING:
            blk = bmap.get(label)
            term = blk.terminator if blk is not None else None
            block_term[label] = term
        return term

    brif_labels: List[str] = []
    if facts is not None:
        for blk_label, term in facts.brif_insts:
            blk = bmap.get(blk_label)
            if blk is not None and blk.terminator is term:
                block_term[blk_label] = term
                brif_labels.append(blk_label)
    else:
        for b in fn.blocks:
            insts = b.insts
            if not insts:
                continue
            term = insts[-1]
            if term.is_alias or not term.opcode:
                term = b.terminator
            if term is None:
                continue
            block_term[b.label] = term
            if term._op_base == "brif":
                brif_labels.append(b.label)
    if not brif_labels:
        return []

    pure_cache: Dict[str, Tuple[bool, int]] = {}

    def block_purity_ncode(label: str) -> Tuple[bool, int]:
        cached = pure_cache.get(label)
        if cached is not None:
            return cached
        blk = bmap.get(label)
        term = get_term(label)
        if blk is None or term is None:
            pure_cache[label] = (False, 99)
            return (False, 99)
        n = 0
        for inst in blk.code_insts:
            if inst is term:
                continue
            n += 1
            if not _is_pure_instance(inst):
                res = (False, n)
                pure_cache[label] = res
                return res
        res = (True, n)
        pure_cache[label] = res
        return res

    if cfg is not None:
        cfg_labels = cfg["labels"]
        cfg_preds = cfg["preds_edges_idx"]
        pred_count: Dict[str, int] = {
            cfg_labels[i]: len(cfg_preds[i]) for i in range(cfg["n"])
        }
    else:
        pred_count = {b.label: 0 for b in fn.blocks}
        get_edges = _term_edges
        for b in fn.blocks:
            for e in get_edges(b):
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
        term = get_term(label)
        if term is None:
            if not is_root:
                memo[label] = None
            return None
        if not is_root:
            if blk.cold or pred_count.get(label, 0) != 1:
                memo[label] = None
                return None
            code = blk.code_insts
            if len(code) - 1 > 3:
                memo[label] = None
                return None
            pure, ncode = block_purity_ncode(label)
            if not pure or ncode > 3:
                memo[label] = None
                return None
        tbase = term._op_base
        res: Optional[Tuple[str, int]] = None
        if tbase == "return":
            res = ("return", 0)
        elif tbase == "jump":
            res = ("jump", 0)
        elif tbase == "brif":
            edges = _term_edges(blk, term)
            if len(edges) >= 2:
                tl = edges[0].dst
                fl = edges[1].dst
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
                            t_term = get_term(tl)
                            f_term = get_term(fl)
                            if (
                                t_term is not None
                                and f_term is not None
                                and t_term._op_base == "jump"
                                and f_term._op_base == "jump"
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

    def gather_children(label: str, children: Set[str]) -> None:
        blk = bmap.get(label)
        if blk is None:
            return
        term = get_term(label)
        if term is None or term._op_base != "brif":
            return
        edges = _term_edges(blk, term)
        if len(edges) < 2:
            return
        for c in (edges[0].dst, edges[1].dst):
            if c not in children:
                children.add(c)
                gather_children(c, children)

    def quick_child_ok(lab: str) -> bool:
        blk = bmap.get(lab)
        if blk is None or blk.cold or pred_count.get(lab, 0) != 1:
            return False
        if get_term(lab) is None:
            return False
        return len(blk.code_insts) - 1 <= 3

    all_labels: List[str] = []
    for lab in brif_labels:
        blk = bmap.get(lab)
        term = block_term.get(lab) or get_term(lab)
        edges = _term_edges(blk, term) if blk is not None and term is not None else []
        if len(edges) >= 2:
            if not (quick_child_ok(edges[0].dst) and quick_child_ok(edges[1].dst)):
                continue
        if eligible(lab, True) is not None:
            all_labels.append(lab)
    for lab in all_labels:
        gather_children(lab, child_set)
    for lab in all_labels:
        if lab in child_set:
            continue
        if bmap[lab].cold:
            continue
        roots.append(lab)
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
        if not inst.opcode:
            continue
        if not is_root and not inst.is_alias and not _is_pure_instance(inst):
            return None
        prefix_lines.append(_replace_values_in_code(inst.raw, mapping))
    term_code = _replace_values_in_code(term.raw, mapping)
    term_mapped = ClifInst.parse(term_code)

    def map_expr(e: str) -> str:
        return _VALUE_RE.sub(lambda m: mapping.get(m.group(0), m.group(0)), e.strip())

    if not is_root and len(prefix_lines) > 3:
        # Count only non-alias code lines; alias lines are free.
        n_code = sum(
            1
            for inst in blk.insts[:term_idx]
            if not inst.is_alias and inst.opcode
        )
        if n_code > 3:
            return None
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

    if term_mapped.op_base != "brif":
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


def _max_value_id(fn: ClifFunction) -> int:
    mv = 0
    for b in fn.blocks:
        for pv, _ty in b.params:
            try:
                n = int(pv[1:])
                if n > mv:
                    mv = n
            except Exception:
                pass
        for inst in b.alias_insts:
            rs = inst.results
            if rs:
                try:
                    n = int(rs[0][1:])
                    if n > mv:
                        mv = n
                except Exception:
                    pass
        for inst in b.code_insts:
            for r in inst.results:
                try:
                    n = int(r[1:])
                    if n > mv:
                        mv = n
                except Exception:
                    pass
    return mv


def _rewrite_select_diamonds(
    fn: ClifFunction,
    applied: List[Dict[str, Any]],
    facts: Optional[ValueFacts] = None,
    cfg: Optional[Dict[str, Any]] = None,
) -> bool:
    roots = _find_top_select_roots(fn, cfg, facts)
    if not roots:
        return False
    if facts is None:
        fresh = _FreshIds(_max_value_id(fn))
    else:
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
        root_blk.invalidate()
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
            if not inst.opcode:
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
        block.invalidate()
    return removed


def _dead_pure_eliminate_in_block(fn: ClifFunction, block: ClifBlock) -> int:
    return _dead_pure_eliminate_in_blocks(fn, [block])


def _rewrite_dominated_duplicate_checks(
    fn: ClifFunction,
    applied: List[Dict[str, Any]],
    facts: Optional[ValueFacts] = None,
    cfg: Optional[Dict[str, Any]] = None,
    checks: Optional[List[CheckInfo]] = None,
    keep_values: Optional[Set[str]] = None,
) -> bool:
    if facts is None:
        facts = ValueFacts(fn)
    if checks is None:
        checks = _extract_checks(fn, facts)
    if len(checks) < 2:
        return False
    if cfg is None:
        cfg = _build_cfg(fn)
    bmap = fn.block_map
    dominated_truths = _dominated_check_truths(checks, cfg)
    folds: List[Tuple[CheckInfo, str]] = []
    for ch in checks:
        b = ch.block
        if b not in dominated_truths:
            continue
        found_key_truth = dominated_truths[b]
        ch_cond_true_means_key = ch.cc == "eq"
        cond_is_true = found_key_truth if ch_cond_true_means_key else not found_key_truth
        target_spec = ch.true_spec if cond_is_true else ch.false_spec
        folds.append((ch, target_spec))
    changed = False
    modified_blocks: List[ClifBlock] = []
    folded_blocks: Set[str] = set()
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
        if term._op_base != "brif":
            continue
        target_label, _ = _parse_block_spec(target_spec)
        new_term = ClifInst.parse(f"jump {target_spec}")
        blk.insts[term_idx] = new_term
        blk.invalidate()
        modified_blocks.append(blk)
        folded_blocks.add(ch.block)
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
    # Dead-instruction cleanup is deferred to Pass H (single global sweep).
    if folded_blocks:
        checks[:] = [c for c in checks if c.block not in folded_blocks]
    if changed:
        fn._block_map = {b.label: b for b in fn.blocks}
    return changed



# ---------------------------------------------------------------------------
# Pass E: Global block-param tag-fact propagation
# ---------------------------------------------------------------------------

_TAG_UNINIT = -1
_TAG_TOP = -2
_TAG_CONFLICT = -3


def _tag_join(a: int, b: int) -> int:
    """Union at CFG merges (block params): TOP absorbs, equal KnownTag stays."""
    if a == _TAG_UNINIT:
        return b
    if b == _TAG_UNINIT:
        return a
    if a < 0 or b < 0:
        return _TAG_TOP
    if a == b:
        return a
    return _TAG_TOP


def _tag_refine(a: int, k: int) -> int:
    """Path restriction: intersect with KnownTag(k) (TOP -> KnownTag(k))."""
    if a == _TAG_UNINIT or a == _TAG_TOP:
        return k
    if a < 0:
        return a
    if a == k:
        return k
    return _TAG_CONFLICT


def _inst_is_ireduce_i32(inst: ClifInst) -> bool:
    if inst.op_base != "ireduce":
        return False
    return inst.opcode == "ireduce.i32" or inst.opcode == "ireduce"


def _value_is_i32(v: str, facts: ValueFacts, param_types: Dict[str, str]) -> bool:
    if v in param_types:
        return param_types[v] == "i32"
    inst = facts.producer.get(v)
    if inst is None:
        return False
    op = inst.opcode
    if op.endswith(".i32"):
        return True
    if op.startswith("icmp"):
        return True if op.endswith(".i32") else False
    return False


def _rewrite_global_tag_propagation(
    fn: ClifFunction,
    checks: List[CheckInfo],
    facts: ValueFacts,
    cfg: Dict[str, Any],
    applied: List[Dict[str, Any]],
) -> bool:
    """Pass E: sound forward KnownTag(k) dataflow over SSA values and block params."""
    if not checks:
        return False
    idx = cfg["idx"]
    labels = cfg["labels"]
    reachable = cfg["reachable"]
    tin = cfg["tin"]
    tout = cfg["tout"]
    preds_edges_idx = cfg["preds_edges_idx"]
    bmap = fn.block_map
    resolve = facts.resolve
    consts = facts.const
    producer = facts.producer

    param_info: Dict[str, Tuple[str, int]] = {}
    param_def_idx: Dict[str, int] = {}
    param_types: Dict[str, str] = {}
    for b in fn.blocks:
        bi = idx.get(b.label)
        for pi, (pv, ty) in enumerate(b.params):
            param_info[pv] = (b.label, pi)
            if bi is not None:
                param_def_idx[pv] = bi
            param_types[pv] = ty

    def _dom_i(a: int, b: int) -> bool:
        return a >= 0 and b >= 0 and tin[a] != -1 and tin[b] != -1 and tin[a] <= tin[b] and tout[b] <= tout[a]

    leaf_cache: Dict[str, str] = {}

    def leaf_of(v: str) -> str:
        v = v.strip()
        cached = leaf_cache.get(v)
        if cached is not None:
            return cached
        cur = resolve(v)
        seen = 0
        while True:
            if cur in param_info or cur in consts:
                break
            inst = producer.get(cur)
            if inst is None:
                break
            opb = inst._op_base
            if opb == "iconst":
                break
            if _inst_is_ireduce_i32(inst):
                args = _split_top_level(inst.operands)
                if len(args) == 1:
                    nxt = resolve(args[0].strip())
                    if nxt != cur:
                        cur = nxt
                        seen += 1
                        if seen < 64:
                            continue
            break
        leaf_cache[v] = cur
        return cur

    eligible: List[Tuple[CheckInfo, str, int]] = []
    for ch in checks:
        bi = idx.get(ch.block)
        if bi is None or not reachable[bi]:
            continue
        if not (ch.is_tag or _value_is_i32(ch.base, facts, param_types)):
            continue
        eligible.append((ch, leaf_of(ch.base), bi))
    if not eligible:
        return False

    # Collect relevant block params backward from checks through block-arg chains.
    relevant: Set[str] = set()
    queue: List[str] = []

    def mark_param(pv: str) -> None:
        if pv in param_info and pv not in relevant:
            relevant.add(pv)
            queue.append(pv)

    for _ch, leaf, _bi in eligible:
        if leaf in param_info:
            mark_param(leaf)

    rev_deps: Dict[str, List[str]] = {}
    qi = 0
    while qi < len(queue):
        pv = queue[qi]
        qi += 1
        pblock, pidx = param_info[pv]
        bi = idx.get(pblock)
        if bi is None:
            continue
        seen_leaf: Set[str] = set()
        for edge in preds_edges_idx[bi]:
            pi = edge.src_idx
            if not reachable[pi]:
                continue
            if pidx < len(edge.args):
                arg_leaf = leaf_of(edge.args[pidx])
                if arg_leaf in param_info and arg_leaf not in seen_leaf:
                    seen_leaf.add(arg_leaf)
                    if arg_leaf not in relevant:
                        relevant.add(arg_leaf)
                        queue.append(arg_leaf)
                    rev_deps.setdefault(arg_leaf, []).append(pv)

    # Build branch-refinement constraints and per-edge refinements.
    ref_constraints: Dict[str, List[Tuple[int, int]]] = {}
    edge_refine: Dict[int, Tuple[str, int, bool]] = {}
    for ch, leaf, bi in eligible:
        if not (0 <= ch.const <= 255):
            continue
        src_idx = bi
        if ch.cc == "eq":
            target_label = ch.true_label
            want_true = True
        else:
            target_label = ch.false_label
            want_true = False
        target_idx = idx.get(target_label)
        if target_idx is not None and reachable[target_idx] and target_idx != src_idx:
            unique_entry = True
            for pe in preds_edges_idx[target_idx]:
                q = pe.src_idx
                if q != src_idx and not _dom_i(target_idx, q):
                    unique_entry = False
                    break
            if unique_entry:
                ref_constraints.setdefault(leaf, []).append((target_idx, ch.const))
        edge_refine[src_idx] = (leaf, ch.const, want_true)

    param_fact: Dict[str, int] = {pv: _TAG_UNINIT for pv in relevant}
    entry_label = cfg["entry"]
    entry_idx = idx.get(entry_label, 0)

    def const_of_leaf(leaf: str) -> Optional[int]:
        c = consts.get(leaf)
        if c is not None:
            return c
        inst = producer.get(leaf)
        if inst is not None:
            if inst._op_base == "iconst":
                c = _parse_int_imm(inst.operands)
                if c is not None:
                    consts[leaf] = c
                    return c
        return None

    def fact_at_leaf(leaf: str, block_idx: int) -> int:
        if leaf in param_info:
            pbidx = param_def_idx.get(leaf)
            if pbidx == block_idx or (pbidx is not None and _dom_i(pbidx, block_idx)):
                f = param_fact.get(leaf, _TAG_UNINIT)
            else:
                f = _TAG_TOP
        else:
            c = const_of_leaf(leaf)
            if c is not None and 0 <= c <= 255:
                f = c
            else:
                f = _TAG_TOP
        cons = ref_constraints.get(leaf)
        if cons:
            for target_idx, k in cons:
                if target_idx == block_idx or _dom_i(target_idx, block_idx):
                    f = _tag_refine(f, k)
        return f

    def edge_arg_fact(arg: str, pred_idx: int, edge: ClifEdge) -> int:
        leaf = leaf_of(arg)
        f = fact_at_leaf(leaf, pred_idx)
        ref = edge_refine.get(pred_idx)
        if ref is not None:
            base_leaf, k, want_true = ref
            if leaf == base_leaf and ((edge.kind == "true") == want_true):
                f = _tag_refine(f, k)
        return f

    def eval_param(pv: str) -> int:
        pblock, pidx = param_info[pv]
        bi = idx.get(pblock)
        if bi is None or not reachable[bi]:
            return _TAG_TOP
        if bi == entry_idx:
            return _TAG_TOP
        f = _TAG_UNINIT
        for edge in preds_edges_idx[bi]:
            pi = edge.src_idx
            if not reachable[pi]:
                continue
            if pidx < len(edge.args):
                ff = edge_arg_fact(edge.args[pidx], pi, edge)
            else:
                ff = _TAG_TOP
            f = _tag_join(f, ff)
        if f == _TAG_UNINIT:
            return _TAG_TOP
        return f

    # Worklist fixed point on param facts (monotone UNINIT -> Known/Unknown).
    work = list(relevant)
    in_work: Set[str] = set(work)
    wi = 0
    while wi < len(work):
        pv = work[wi]
        wi += 1
        in_work.discard(pv)
        new = eval_param(pv)
        if new != param_fact[pv]:
            param_fact[pv] = new
            for dep in rev_deps.get(pv, ()):
                if dep not in in_work:
                    in_work.add(dep)
                    work.append(dep)
        if wi > 64 and wi * 2 > len(work):
            del work[:wi]
            wi = 0

    # Fold provably constant tag checks.
    changed = False
    folded_blocks: Set[str] = set()
    for ch, leaf, bi in eligible:
        if ch.block in folded_blocks:
            continue
        fact = fact_at_leaf(leaf, bi)
        if fact < 0:
            continue
        if ch.cc == "eq":
            cond_true = fact == ch.const
        else:
            cond_true = fact != ch.const
        target_spec = ch.true_spec if cond_true else ch.false_spec
        target_label = ch.true_label if cond_true else ch.false_label
        blk = bmap.get(ch.block)
        if blk is None:
            continue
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
        if term.op_base != "brif":
            continue
        blk.insts[term_idx] = ClifInst.parse("jump " + target_spec)
        blk.invalidate()
        folded_blocks.add(ch.block)
        changed = True
        applied.append(
            {
                "kind": "global_tag_fold",
                "rule": "global_block_param_tag_propagation",
                "block": ch.block,
                "check": ch.key_str(),
                "fold_to": target_label,
                "branches_removed": 1,
                "tag_checks_removed": 1 if ch.is_tag else 0,
                "is_tag_check": bool(ch.is_tag),
                "description": (
                    f"propagated KnownTag({fact}) to {ch.base} in {ch.block}; "
                    f"folded tag check {ch.key_str()} to {target_label}"
                ),
            }
        )
    if changed:
        fn._block_map = {b.label: b for b in fn.blocks}
    return changed



# ---------------------------------------------------------------------------
# Pass F: Range-proven overflow-check elimination
# ---------------------------------------------------------------------------

_MIN64 = -(1 << 63)
_MAX64 = (1 << 63) - 1
_FULL64 = (_MIN64, _MAX64)


def _to_signed64(x: int) -> int:
    x &= (1 << 64) - 1
    if x >= (1 << 63):
        x -= 1 << 64
    return x


def _iv_meet(a: Tuple[int, int], b: Tuple[int, int]) -> Tuple[int, int]:
    lo = a[0] if a[0] >= b[0] else b[0]
    hi = a[1] if a[1] <= b[1] else b[1]
    if lo > hi:
        return _FULL64
    return (lo, hi)


def _iv_hull(a: Tuple[int, int], b: Tuple[int, int]) -> Tuple[int, int]:
    if a == _FULL64 or b == _FULL64:
        return _FULL64
    return (min(a[0], b[0]), max(a[1], b[1]))


def _iv_add(a: Tuple[int, int], b: Tuple[int, int]) -> Tuple[int, int]:
    lo = a[0] + b[0]
    hi = a[1] + b[1]
    if _MIN64 <= lo and hi <= _MAX64:
        return (lo, hi)
    return _FULL64


def _iv_sub(a: Tuple[int, int], b: Tuple[int, int]) -> Tuple[int, int]:
    lo = a[0] - b[1]
    hi = a[1] - b[0]
    if _MIN64 <= lo and hi <= _MAX64:
        return (lo, hi)
    return _FULL64


def _iv_mul(a: Tuple[int, int], b: Tuple[int, int]) -> Tuple[int, int]:
    p1 = a[0] * b[0]
    p2 = a[0] * b[1]
    p3 = a[1] * b[0]
    p4 = a[1] * b[1]
    lo = min(p1, p2, p3, p4)
    hi = max(p1, p2, p3, p4)
    if _MIN64 <= lo and hi <= _MAX64:
        return (lo, hi)
    return _FULL64


def _rel_arm_bounds(cc: str, c: int) -> Tuple[Optional[Tuple[int, int]], Optional[Tuple[int, int]]]:
    """Signed comparisons: return (true_arm_bounds, false_arm_bounds) each as (lo, hi)."""
    c = _to_signed64(c)
    if cc == "slt":
        return ((_MIN64, c - 1) if c > _MIN64 else None, (_MAX64 if False else (c, _MAX64)) if c <= _MAX64 else None)
    if cc == "sle":
        return ((_MIN64, c), (c + 1, _MAX64) if c < _MAX64 else None)
    if cc == "sgt":
        return ((c + 1, _MAX64) if c < _MAX64 else None, (_MIN64, c))
    if cc == "sge":
        return ((c, _MAX64), (_MIN64, c - 1) if c > _MIN64 else None)
    if c > 0 and c <= _MAX64:
        if cc == "ult":
            return (_iv_meet(_FULL64, (0, c - 1)), None)
        if cc == "ule":
            return (_iv_meet(_FULL64, (0, c)), None)
        if cc == "ugt":
            return (None, _iv_meet(_FULL64, (0, c)))
        if cc == "uge":
            return (None, _iv_meet(_FULL64, (0, c - 1)))
    return (None, None)


_FLIP_CC = {
    "slt": "sgt",
    "sle": "sge",
    "sgt": "slt",
    "sge": "sle",
    "ult": "ugt",
    "ule": "uge",
    "ugt": "ult",
    "uge": "ule",
}


def _rewrite_overflow_checks(
    fn: ClifFunction,
    facts: ValueFacts,
    cfg: Optional[Dict[str, Any]],
    applied: List[Dict[str, Any]],
    *,
    use_tnum: bool = True,
) -> bool:
    """Pass F: eliminate sadd/ssub/smul_overflow when operand intervals prove no overflow."""
    resolve = facts.resolve
    producer = facts.producer
    consts = facts.const
    ovf_by_block: Dict[str, List[Tuple[ClifInst, str, str, str]]] = {}
    ovf_values: List[str] = []
    for blk_label, inst in facts.overflow_insts:
        opc = inst.opcode
        opb = inst._op_base
        if opb not in ("sadd_overflow", "ssub_overflow", "smul_overflow"):
            continue
        if opc not in (opb, opb + ".i64"):
            continue
        if len(inst.results) != 2:
            continue
        ops = inst.operands.split(",", 1)
        if len(ops) != 2:
            continue
        a, b = ops[0].strip(), ops[1].strip()
        ovf_by_block.setdefault(blk_label, []).append((inst, a, b, opb))
        ovf_values.append(a)
        ovf_values.append(b)
    if not ovf_by_block:
        return False
    if cfg is None:
        cfg = _build_cfg(fn)

    idx = cfg["idx"]
    labels = cfg["labels"]
    reachable = cfg["reachable"]
    tin = cfg["tin"]
    tout = cfg["tout"]
    preds_edges_idx = cfg["preds_edges_idx"]
    bmap = fn.block_map

    def _dom_i(a: int, b: int) -> bool:
        return a >= 0 and b >= 0 and tin[a] != -1 and tin[b] != -1 and tin[a] <= tin[b] and tout[b] <= tout[a]

    # All block params metadata (cheap scan of block headers).
    param_info = facts.param_info
    seen_vals: Set[str] = set()
    if not param_info:
        relevant_params: Set[str] = set()
    else:
        relevant_params = set()
        stack_vals = list(ovf_values)
        while stack_vals:
            v = stack_vals.pop()
            if not v:
                continue
            rv = resolve(v.strip())
            if rv in seen_vals:
                continue
            seen_vals.add(rv)
            pinfo = param_info.get(rv)
            if pinfo is not None:
                relevant_params.add(rv)
                pblock, pidx = pinfo
                pbi = idx.get(pblock)
                if pbi is None:
                    continue
                for edge in preds_edges_idx[pbi]:
                    if pidx < len(edge.args):
                        arg = edge.args[pidx].strip()
                        if arg and resolve(arg) != rv:
                            stack_vals.append(arg)
                continue
            inst = producer.get(rv)
            if inst is None:
                continue
            opb = inst._op_base
            if opb in ("band", "ushr", "uextend", "iconst"):
                continue
            if opb in ("iadd", "isub", "imul"):
                ops = inst.operands.split(",")
                if len(ops) == 2:
                    stack_vals.append(ops[0].strip())
                    stack_vals.append(ops[1].strip())
            elif opb == "select":
                ops = inst.operands.split(",")
                if len(ops) == 3:
                    stack_vals.append(ops[1].strip())
                    stack_vals.append(ops[2].strip())

    # Branch interval constraints (dominance-based) and per-edge refinements.
    ref_constraints: Dict[str, List[Tuple[int, Tuple[int, int]]]] = {}
    edge_cons: Dict[int, Tuple[str, Optional[Tuple[int, int]], Optional[Tuple[int, int]]]] = {}
    get_edges = _term_edges
    parse_icmp = _parse_icmp
    for blk_label, term in facts.brif_insts:
        blk = bmap.get(blk_label)
        if blk is None or blk.terminator is not term:
            continue
        bi = idx.get(blk_label)
        if bi is None or not reachable[bi]:
            continue
        edges = get_edges(blk, term)
        if len(edges) < 2:
            continue
        cond = edges[0].cond or ""
        rc = resolve(cond)
        cond_inst = producer.get(rc)
        if cond_inst is None:
            continue
        if cond_inst._op_base != "icmp":
            continue
        parsed = parse_icmp(cond_inst)
        if parsed is None:
            continue
        cc, a, b = parsed
        if cc not in _FLIP_CC and cc not in ("slt", "sle", "sgt", "sge", "ult", "ule", "ugt", "uge"):
            continue
        ra = resolve(a)
        rb = resolve(b)
        if ra not in seen_vals and rb not in seen_vals:
            continue
        ca = consts.get(ra)
        if ca is None and ra not in consts:
            instc = producer.get(ra)
            if instc is not None and instc._op_base == "iconst":
                ca = _parse_int_imm(instc.operands)
                if ca is not None:
                    consts[ra] = ca
        cb = consts.get(rb)
        if cb is None and rb not in consts:
            instc = producer.get(rb)
            if instc is not None and instc._op_base == "iconst":
                cb = _parse_int_imm(instc.operands)
                if cb is not None:
                    consts[rb] = cb
        var_tok: Optional[str] = None
        ch_const: Optional[int] = None
        if cb is not None and ca is None:
            var_tok, ch_const = a, cb
        elif ca is not None and cb is None:
            var_tok, ch_const = b, ca
            cc = _FLIP_CC.get(cc, cc)
        if var_tok is None or ch_const is None:
            continue
        var_leaf = resolve(var_tok.strip())
        if var_leaf not in seen_vals:
            continue
        true_iv, false_iv = _rel_arm_bounds(cc, ch_const)
        if true_iv is None and false_iv is None:
            continue
        edge_cons[bi] = (var_leaf, true_iv, false_iv)
        for target_label, arm_iv in ((edges[0].dst, true_iv), (edges[1].dst, false_iv)):
            if arm_iv is None:
                continue
            target_idx = idx.get(target_label)
            if target_idx is None or not reachable[target_idx] or target_idx == bi:
                continue
            unique_entry = True
            for pe in preds_edges_idx[target_idx]:
                q = pe.src_idx
                if q != bi and not _dom_i(target_idx, q):
                    unique_entry = False
                    break
            if unique_entry:
                ref_constraints.setdefault(var_leaf, []).append((target_idx, arm_iv))

    def _apply_constraints(leaf: str, block_idx: int, iv: Tuple[int, int]) -> Tuple[int, int]:
        cons = ref_constraints.get(leaf)
        if cons:
            for target_idx, arm_iv in cons:
                if target_idx == block_idx or _dom_i(target_idx, block_idx):
                    iv = _iv_meet(iv, arm_iv)
        return iv

    def _const_token(tok: str) -> Optional[int]:
        tok = tok.strip()
        c = consts.get(tok)
        if c is not None:
            return c
        rv = resolve(tok)
        c = consts.get(rv)
        if c is not None:
            return c
        p = producer.get(rv)
        if p is not None and p._op_base == "iconst":
            c = _parse_int_imm(p.operands)
            if c is not None:
                consts[rv] = c
                return c
        return _parse_int_imm(tok)

    def interval_of(
        v: str,
        block_idx: int,
        local: Dict[str, Tuple[int, int]],
        deps: Optional[Set[str]] = None,
        depth: int = 0,
    ) -> Tuple[int, int]:
        rv = resolve(v.strip())
        cached = local.get(rv)
        if cached is not None:
            return cached
        if depth > 24:
            return _FULL64
        if rv in param_info:
            if rv not in relevant_params:
                return _FULL64
            if deps is not None:
                deps.add(rv)
            pblock, _pidx = param_info[rv]
            pbi = idx.get(pblock)
            if pbi is not None and (pbi == block_idx or _dom_i(pbi, block_idx)):
                iv = param_iv[rv]
            else:
                iv = _FULL64
            iv = _apply_constraints(rv, block_idx, iv)
            local[rv] = iv
            return iv
        inst = producer.get(rv)
        iv: Tuple[int, int] = _FULL64
        if inst is not None:
            opb = inst._op_base
            if opb == "iconst":
                c = _parse_int_imm(inst.operands)
                if c is not None:
                    c = _to_signed64(c)
                    iv = (c, c)
            elif opb == "band":
                eq = inst.operands.find(",")
                if eq != -1:
                    mask = _const_token(inst.operands[eq + 1 :])
                    if mask is not None and 0 <= mask <= 0x7FFFFFFF:
                        iv = (0, mask)
            elif opb == "ushr":
                eq = inst.operands.find(",")
                if eq != -1:
                    sh = _const_token(inst.operands[eq + 1 :])
                    if sh is not None and 1 <= sh <= 63:
                        iv = (0, (1 << (64 - sh)) - 1)
            elif opb in ("iadd", "isub", "imul"):
                eq = inst.operands.find(",")
                if eq != -1:
                    a = inst.operands[:eq].strip()
                    b = inst.operands[eq + 1 :].strip()
                    ia = interval_of(a, block_idx, local, deps, depth + 1)
                    ib = interval_of(b, block_idx, local, deps, depth + 1)
                    if opb == "iadd":
                        iv = _iv_add(ia, ib)
                    elif opb == "isub":
                        iv = _iv_sub(ia, ib)
                    else:
                        iv = _iv_mul(ia, ib)
            elif opb == "uextend":
                if inst.opcode in ("uextend.i64", "uextend"):
                    iv = (0, 0xFFFFFFFF)
            elif opb == "select":
                parts = inst.operands.split(",")
                if len(parts) == 3:
                    ia = interval_of(parts[1].strip(), block_idx, local, deps, depth + 1)
                    ib = interval_of(parts[2].strip(), block_idx, local, deps, depth + 1)
                    iv = _iv_hull(ia, ib)
            else:
                iv = _FULL64
        else:
            c = _parse_int_imm(v)
            if c is not None:
                c = _to_signed64(c)
                iv = (c, c)
        iv = _apply_constraints(rv, block_idx, iv)
        local[rv] = iv
        return iv

    param_iv: Dict[str, Tuple[int, int]] = {pv: _FULL64 for pv in relevant_params}
    if relevant_params:
        entry_idx = idx.get(cfg["entry"], 0)
        rev_deps: Dict[str, List[str]] = {}
        rev_seen: Dict[str, Set[str]] = {}

        def eval_param(pv: str, deps: Optional[Set[str]] = None) -> Tuple[int, int]:
            pblock, pidx = param_info[pv]
            pbi = idx.get(pblock)
            if pbi is None or not reachable[pbi] or pbi == entry_idx:
                return _FULL64
            hull: Optional[Tuple[int, int]] = None
            for edge in preds_edges_idx[pbi]:
                pi = edge.src_idx
                if not reachable[pi]:
                    continue
                if pidx < len(edge.args):
                    arg = edge.args[pidx]
                    arg_leaf = resolve(arg.strip())
                    if arg_leaf == pv:
                        continue
                    local: Dict[str, Tuple[int, int]] = {}
                    iv = interval_of(arg, pi, local, deps)
                    ec = edge_cons.get(pi)
                    if ec is not None:
                        var_leaf, true_iv, false_iv = ec
                        arm = true_iv if edge.kind == "true" else (false_iv if edge.kind == "false" else None)
                        if arg_leaf == var_leaf and arm is not None:
                            iv = _iv_meet(iv, arm)
                else:
                    iv = _FULL64
                hull = iv if hull is None else _iv_hull(hull, iv)
            if hull is None:
                return _FULL64
            return hull

        work: List[str] = list(relevant_params)
        in_work: Set[str] = set(work)
        wi = 0
        updates = 0
        max_updates = max(2000, 8 * len(relevant_params))
        while wi < len(work) and updates < max_updates:
            pv = work[wi]
            wi += 1
            in_work.discard(pv)
            deps: Set[str] = set()
            new = eval_param(pv, deps)
            for d in deps:
                if d != pv:
                    rs = rev_seen.setdefault(d, set())
                    if pv not in rs:
                        rs.add(pv)
                        rev_deps.setdefault(d, []).append(pv)
            if new != param_iv[pv]:
                param_iv[pv] = new
                updates += 1
                for dep in rev_deps.get(pv, ()):
                    if dep not in in_work:
                        in_work.add(dep)
                        work.append(dep)
            if wi > 64 and wi * 2 > len(work):
                del work[:wi]
                wi = 0

    tprov_ovf: Optional[_TnumProver] = None
    if use_tnum:
        try:
            tprov_ovf = _TnumProver(fn, facts, cfg, ovf_values)
        except Exception:
            tprov_ovf = None

    # Rewrite proven-safe overflow ops.
    changed = False
    known_zero: Set[str] = set()
    for blk_label, entries in ovf_by_block.items():
        blk = bmap.get(blk_label)
        if blk is None:
            continue
        bi = idx.get(blk_label)
        if bi is None or not reachable[bi]:
            continue
        local: Dict[str, Tuple[int, int]] = {}
        entry_map: Dict[int, Tuple[ClifInst, str, str, str]] = {
            id(inst): (inst, a, b, opb) for inst, a, b, opb in entries
        }
        new_insts: List[ClifInst] = []
        block_changed = False
        for inst in blk.insts:
            ent = entry_map.get(id(inst))
            if ent is None:
                new_insts.append(inst)
                continue
            inst, a, b, opb = ent
            ia = interval_of(a, bi, local)
            ib = interval_of(b, bi, local)
            if tprov_ovf is not None:
                try:
                    ta_d = tprov_ovf.domain_of(a, bi)
                    tb_d = tprov_ovf.domain_of(b, bi)
                    ia = _iv_meet(ia, (ta_d[1], ta_d[2]))
                    ib = _iv_meet(ib, (tb_d[1], tb_d[2]))
                except Exception:
                    pass
            if opb == "sadd_overflow":
                lo, hi = ia[0] + ib[0], ia[1] + ib[1]
                repl = "iadd.i64" if "." in inst.opcode else "iadd"
            elif opb == "ssub_overflow":
                lo, hi = ia[0] - ib[1], ia[1] - ib[0]
                repl = "isub.i64" if "." in inst.opcode else "isub"
            else:
                p1 = ia[0] * ib[0]
                p2 = ia[0] * ib[1]
                p3 = ia[1] * ib[0]
                p4 = ia[1] * ib[1]
                lo = min(p1, p2, p3, p4)
                hi = max(p1, p2, p3, p4)
                repl = "imul.i64" if "." in inst.opcode else "imul"
            if not (_MIN64 <= lo and hi <= _MAX64):
                new_insts.append(inst)
                continue
            res, ovf = inst.results[0], inst.results[1]
            new_res = ClifInst.parse(f"{res} = {repl} {a}, {b}")
            new_ovf = ClifInst.parse(f"{ovf} = iconst.i8 0")
            facts.producer[res] = new_res
            facts.producer[ovf] = new_ovf
            facts.def_block[res] = blk.label
            facts.def_block[ovf] = blk.label
            new_insts.append(new_res)
            new_insts.append(new_ovf)
            block_changed = True
            known_zero.add(ovf)
            changed = True
            applied.append(
                {
                    "kind": "overflow_check_elimination",
                    "rule": "range_proven_overflow_check_elimination",
                    "block": blk.label,
                    "op": inst.opcode,
                    "result": res,
                    "overflow_result": ovf,
                    "operand_a_range": [ia[0], ia[1]],
                    "operand_b_range": [ib[0], ib[1]],
                    "branches_removed": 0,
                    "overflow_checks_eliminated": 1,
                    "description": (
                        f"proved [{ia[0]},{ia[1]}] and [{ib[0]},{ib[1]}] cannot "
                        f"overflow {opb}; replaced {inst.opcode} {res} with {repl}"
                    ),
                }
            )
        if block_changed:
            blk.insts = new_insts
            blk.invalidate()
        # Fold `brif ovf, ...` in this block to the false (ok) arm.
        if known_zero:
            term = blk.terminator
            if term is not None and term._op_base == "brif":
                edges = _term_edges(blk, term)
                if len(edges) >= 2:
                    cond = edges[0].cond or ""
                    rc = resolve(cond)
                    if cond in known_zero or rc in known_zero:
                        false_spec = edges[1].target_spec
                        false_label = edges[1].dst
                        term_idx = -1
                        for j in range(len(blk.insts) - 1, -1, -1):
                            if blk.insts[j] is term:
                                term_idx = j
                                break
                        if term_idx >= 0:
                            blk.insts[term_idx] = ClifInst.parse("jump " + false_spec)
                            blk.invalidate()
                            changed = True
                            applied.append(
                                {
                                    "kind": "overflow_branch_fold",
                                    "rule": "range_proven_overflow_check_elimination",
                                    "block": blk.label,
                                    "fold_to": false_label,
                                    "branches_removed": 1,
                                    "description": (
                                        f"folded overflow brif on constant-zero {cond} "
                                        f"in {blk.label} to {false_label}"
                                    ),
                                }
                            )
    if changed:
        for v in known_zero:
            facts.const[v] = 0
        fn._block_map = {b.label: b for b in fn.blocks}
    return changed


# ---------------------------------------------------------------------------
# Pass H: dead unreachable block + dead instruction pruning
# ---------------------------------------------------------------------------

def _prune_unreachable_blocks(fn: ClifFunction, applied: List[Dict[str, Any]]) -> bool:
    if not fn.blocks:
        return False
    bmap = fn.block_map
    entry = "block0" if "block0" in bmap else fn.blocks[0].label
    reachable: Set[str] = set()
    stack = [entry]
    while stack:
        lab = stack.pop()
        if lab in reachable:
            continue
        blk = bmap.get(lab)
        if blk is None:
            continue
        reachable.add(lab)
        for e in _term_edges(blk):
            if e.dst in bmap and e.dst not in reachable:
                stack.append(e.dst)
    dead = [b for b in fn.blocks if b.label not in reachable]
    if not dead:
        return False
    cold_removed = sum(1 for b in dead if b.cold)
    dead_branches = 0
    dead_loads = 0
    for b in dead:
        for inst in b.code_insts:
            opb = inst._op_base
            if opb == "brif":
                dead_branches += 1
            elif opb == "load" or opb == "uload" or opb.startswith("load") or opb.startswith("uload"):
                dead_loads += 1
    fn.blocks = [b for b in fn.blocks if b.label in reachable]
    fn._block_map = {b.label: b for b in fn.blocks}
    applied.append(
        {
            "kind": "dead_block_prune",
            "rule": "dead_unreachable_block_pruning",
            "blocks_removed": len(dead),
            "cold_blocks_removed": cold_removed,
            "dead_cold_blocks_removed": cold_removed,
            "dead_blocks_removed": len(dead) - cold_removed,
            "branches_removed": dead_branches,
            "loads_removed": dead_loads,
            "description": (
                f"pruned {len(dead)} unreachable block(s) "
                f"({cold_removed} cold) from {entry} CFG"
            ),
        }
    )
    return True


def _prune_dead_instructions(
    fn: ClifFunction,
    applied: Optional[List[Dict[str, Any]]] = None,
    keep_values: Optional[Set[str]] = None,
    facts: Optional[ValueFacts] = None,
    compact: bool = True,
) -> int:
    """Mark-sweep dead pure instructions; never drops side-effecting ops."""
    blocks = fn.blocks
    if not blocks:
        return 0
    operands_all = [inst.operands for blk in blocks for inst in blk.code_insts]
    token_stream = " ".join(operands_all)
    if token_stream:
        toks = token_stream.translate(_OPERAND_TRANS).split()
        use_count: Counter = Counter([t for t in toks if t[0] == "v"])
    else:
        use_count = Counter()
    if keep_values is not None:
        for kv in keep_values:
            use_count[kv] = use_count.get(kv, 0) + 1
    else:
        for blk in blocks:
            for inst in blk.alias_insts:
                if inst.alias_target:
                    target = inst.alias_target
                    use_count[target] = use_count.get(target, 0) + 1

    producer: Dict[str, ClifInst]
    if facts is not None:
        producer = facts.producer
        def_block: Optional[Dict[str, str]] = facts.def_block
    else:
        producer = {}
        def_block = {}
        bmap0 = fn.block_map
        for blk in blocks:
            for inst in blk.code_insts:
                for r in inst.results:
                    producer[r] = inst
                    def_block[r] = blk.label
    bmap = fn.block_map
    use_get = use_count.get
    is_pure = _is_pure_instance
    # Values with a definition but zero uses (set difference done in C).
    if use_count:
        unused_values = producer.keys() - use_count.keys()
    else:
        unused_values = producer.keys()
    removed: Set[ClifInst] = set()
    in_queue: Set[ClifInst] = set()
    queue: List[ClifInst] = []
    for v in unused_values:
        dinst = producer.get(v)
        if dinst is None or dinst.is_alias or not dinst.results:
            continue
        if def_block is not None:
            dl = def_block.get(v)
            if dl is not None and dl not in bmap:
                continue
        if not is_pure(dinst):
            continue
        if dinst in in_queue:
            continue
        # all results must currently be unused
        dok = True
        for r in dinst.results:
            if use_get(r, 0):
                dok = False
                break
        if dok:
            in_queue.add(dinst)
            queue.append(dinst)
    any_removed = False
    touched_blocks: Optional[Set[str]] = set()
    qi = 0
    while qi < len(queue):
        inst = queue[qi]
        qi += 1
        in_queue.discard(inst)
        if inst in removed:
            continue
        rs = inst.results
        ok = True
        for r in rs:
            if use_get(r, 0):
                ok = False
                break
        if not ok:
            continue
        removed.add(inst)
        any_removed = True
        if touched_blocks is not None and def_block is not None:
            dl = def_block.get(rs[0]) if rs else None
            if dl is not None:
                touched_blocks.add(dl)
            else:
                touched_blocks = None
        elif def_block is None:
            touched_blocks = None
        for v in inst.uses_values():
            cur = use_get(v, 0)
            if cur <= 0:
                continue
            cur -= 1
            if cur > 0:
                use_count[v] = cur
                continue
            use_count.pop(v, None)
            dinst = producer.get(v)
            if dinst is None or dinst.is_alias:
                continue
            if dinst in removed or dinst in in_queue:
                continue
            if def_block is not None:
                dl = def_block.get(v)
                if dl is not None and dl not in bmap:
                    continue
            if not is_pure(dinst) or not dinst.results:
                continue
            dok = True
            for r in dinst.results:
                if use_get(r, 0):
                    dok = False
                    break
            if dok:
                in_queue.add(dinst)
                queue.append(dinst)
        if qi > 64 and qi * 2 > len(queue):
            del queue[:qi]
            qi = 0
    if not any_removed:
        return 0
    dead_insts = 0
    if not compact:
        # Streaming mode for propose (DCE is the final pass): blank the raw text
        # so render skips dead instructions without a full block-list rewrite.
        for inst in removed:
            inst.raw = ""
            dead_insts += 1
    else:
        if touched_blocks is not None:
            target_blocks = [bmap[lab] for lab in touched_blocks if lab in bmap]
        else:
            target_blocks = blocks
        for blk in target_blocks:
            old = blk.insts
            if not old:
                continue
            changed = False
            for inst in old:
                if inst in removed:
                    changed = True
                    dead_insts += 1
            if changed:
                blk.insts = [inst for inst in old if inst not in removed]
                blk.invalidate()
    total = dead_insts
    if total:
        fn._block_map = {b.label: b for b in fn.blocks}
        if applied is not None:
            applied.append(
                {
                    "kind": "dead_instruction_prune",
                    "rule": "dead_pure_instruction_pruning",
                    "dead_instructions_removed": dead_insts,
                    "dead_aliases_removed": 0,
                    "dead_pure_instructions_removed": dead_insts,
                    "description": f"removed {dead_insts} dead pure instruction(s)",
                }
            )
    return total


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
    fn: ClifFunction,
    applied: List[Dict[str, Any]],
    facts: Optional[ValueFacts] = None,
    cfg: Optional[Dict[str, Any]] = None,
    checks: Optional[List[CheckInfo]] = None,
) -> bool:
    """Peel/hoist a loop-header invariant tag check into a pre-header guard.

    Transforms a header H with `ireduce.i32(param)==1 -> brif true=body, false=cold`
    whose every back-edge passes constant/known tag `1`, into:
        entry -> H (pre-header guard, checks once) --true--> H_fast(args)
        back-edges -> H_fast (tag-check-free fast loop header, ... -> body)
    """
    if facts is None:
        facts = ValueFacts(fn)
    if checks is None:
        checks = _extract_checks(fn, facts)
    bmap = fn.block_map
    check_blocks = {c.block for c in checks if c.is_tag}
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
        # Multi-block header check chains are handled by the generalized v3
        # loop_tag_versioning pass (full tag-check-free loop cloning).
        if ch.true_label in check_blocks:
            continue
        pre_candidates.append(ch)
    if not pre_candidates:
        return False
    if cfg is None:
        cfg = _build_cfg(fn)
    entry_label = cfg["entry"]

    for ch in pre_candidates:
        blk = bmap.get(ch.block)
        if blk is None or ch.block == entry_label:
            continue
        if ch.block in fn._versioned_headers:
            continue
        bedges = _cfg_backedges_into(cfg, ch.block)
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
            i for i, inst in enumerate(orig_insts) if inst.is_alias and inst.opcode
        ]
        safe_header = True
        for idx, inst in enumerate(orig_insts):
            if not inst.opcode or inst is term:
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
        loop_nodes_all = _loop_nodes_for_header(cfg, ch.block)
        body_nodes = loop_nodes_all - {ch.block}
        if not body_nodes:
            continue
        if len(loop_nodes_all) > 25:
            continue
        if (
            sum(
                len(bmap[lab].code_insts)
                for lab in loop_nodes_all
                if lab in bmap
            )
            > 250
        ):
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
            if not inst.opcode or inst is term:
                continue
            guard_insts.append(ClifInst.parse(inst.raw))
        old_param_arg_str = ", ".join(old_params)
        new_true_spec = f"{fast_label}({old_param_arg_str})" if old_param_arg_str else fast_label
        guard_insts.append(
            ClifInst.parse(f"brif {ch.cond}, {new_true_spec}, {false_spec}")
        )
        blk.insts = guard_insts
        blk.invalidate()

        # Fast loop header: fresh params + fresh aliases + jump to true target.
        fast_lines: List[str] = []
        for old_a, new_a in zip(old_aliases, fresh_alias_names):
            # recover alias target from facts.aliases (resolved to final target may
            # differ for chained aliases; use raw alias line target)
            target = facts.resolve(old_a)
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
                if not inst.opcode:
                    continue
                if any(v in rename_map for v in inst.uses_values()):
                    b.insts[i] = ClifInst.parse(
                        _replace_values_in_code(inst.raw, rename_map)
                    )
                    b.invalidate()
            term_b = b.terminator
            if term_b is not None:
                edges_b = _term_edges(b)
                if any(e.dst == ch.block for e in edges_b):
                    for i in range(len(b.insts) - 1, -1, -1):
                        if b.insts[i].opcode and not b.insts[i].is_alias:
                            new_raw = re.sub(
                                rf"\b{re.escape(ch.block)}\b", fast_label, b.insts[i].raw
                            )
                            b.insts[i] = ClifInst.parse(new_raw)
                            b.invalidate()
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
    fn: ClifFunction,
    applied: List[Dict[str, Any]],
    facts: Optional[ValueFacts] = None,
) -> bool:
    if facts is None:
        facts = ValueFacts(fn)
    mapping: Dict[str, str] = {}
    remove_ids: Set[int] = set()
    removes_by_block: Dict[str, Set[int]] = {}
    changes: List[Tuple[ClifBlock, str, str, Tuple[Any, ...]]] = []
    resolve = facts.resolve
    parse_imm = _parse_int_imm
    avail: Dict[Tuple[Any, ...], str] = {}
    avail_rvs: Set[str] = set()
    cur_blk_label: Optional[str] = None
    for blk_label, inst in facts.mem_insts:
        if blk_label != cur_blk_label:
            avail.clear()
            avail_rvs.clear()
            cur_blk_label = blk_label
        op = inst._op_base
        if op.startswith("store") or op.startswith("call") or op.startswith("return_call") or op.startswith("atomic"):
            avail.clear()
            avail_rvs.clear()
            continue
        if not inst.results:
            continue
        operands = inst.operands
        sp = operands.rfind(" ")
        if sp == -1:
            addr_tok = operands
            flags = ""
        else:
            addr_tok = operands[sp + 1 :]
            flags = operands[:sp]
        plus = addr_tok.find("+", 1)
        minus = addr_tok.find("-", 1)
        if plus != -1:
            base_tok = addr_tok[:plus]
            off = parse_imm(addr_tok[plus + 1 :]) or 0
        elif minus != -1:
            base_tok = addr_tok[:minus]
            off = -(parse_imm(addr_tok[minus + 1 :]) or 0)
        else:
            base_tok = addr_tok
            off = 0
        if base_tok[:1] != "v":
            continue
        base = resolve(base_tok)
        key = (inst.opcode, flags, base, off)
        rv = inst.results[0]
        if key in avail and avail[key] != rv:
            canonical = avail[key]
            mapping[rv] = canonical
            iid = id(inst)
            remove_ids.add(iid)
            removes_by_block.setdefault(blk_label, set()).add(iid)
            changes.append((fn.block_map[blk_label], canonical, rv, key))
        elif rv not in avail_rvs:
            avail[key] = rv
            avail_rvs.add(rv)
    if not changes:
        return False
    if mapping:
        # Resolve any chains defensively (canonical normally never a duplicate).
        for k in list(mapping):
            cur = mapping[k]
            seen = 0
            while cur in mapping and seen < 64:
                cur = mapping[cur]
                seen += 1
            mapping[k] = cur
        keys = list(mapping.keys())
        key_pat = re.compile(r"\b(?:" + "|".join(re.escape(k) for k in keys) + r")\b")
        key_search = key_pat.search
        for b in fn.blocks:
            new_insts: Optional[List[ClifInst]] = None
            rset = removes_by_block.get(b.label)
            for idx, inst in enumerate(b.insts):
                repl: Optional[ClifInst] = None
                drop = False
                if rset is not None and id(inst) in rset:
                    drop = True
                elif inst.is_alias:
                    if inst.alias_target in mapping:
                        raw = inst.raw
                        nr = _replace_values_in_code(raw, mapping)
                        if nr != raw:
                            repl = ClifInst.parse(nr)
                elif inst.opcode:
                    opnds = inst.operands
                    if opnds and "v" in opnds and key_search(opnds):
                        raw = inst.raw
                        nr = _replace_values_in_code(raw, mapping)
                        if nr != raw:
                            repl = ClifInst.parse(nr)
                if drop or repl is not None:
                    if new_insts is None:
                        new_insts = b.insts[:idx]
                    if repl is not None:
                        new_insts.append(repl)
                elif new_insts is not None:
                    new_insts.append(inst)
            if new_insts is not None:
                b.insts = new_insts
                b.invalidate()
    else:
        for b in fn.blocks:
            if any(id(i) in remove_ids for i in b.insts):
                b.insts = [i for i in b.insts if id(i) not in remove_ids]
                b.invalidate()
    for blk, canonical, rv, key in changes:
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
    fn._block_map = {b.label: b for b in fn.blocks}
    return True


# ---------------------------------------------------------------------------
# v3 shared helpers: token remapping, fresh block labels, tag/range proofs
# ---------------------------------------------------------------------------

class _FreshBlockIds:
    def __init__(self, fn: ClifFunction):
        max_id = 0
        for b in fn.blocks:
            m = re.match(r"^block(\d+)$", b.label)
            if m:
                n = int(m.group(1))
                if n > max_id:
                    max_id = n
        self.next = max_id + 1

    def new(self) -> str:
        lab = f"block{self.next}"
        self.next += 1
        return lab


def _replace_inst_tokens(
    inst: ClifInst,
    val_map: Optional[Dict[str, str]] = None,
    label_map: Optional[Dict[str, str]] = None,
) -> ClifInst:
    """Replace `vN` and/or `blockN` tokens in the code part of an instruction."""
    raw = inst.raw
    if ";" in raw:
        code, comment = raw.split(";", 1)
        comment = ";" + comment
    else:
        code, comment = raw, ""
    if val_map and "v" in code:
        code = _VALUE_RE.sub(
            lambda m: val_map.get(m.group(0), m.group(0)), code
        )
    if label_map and "block" in code:
        code = _BLOCK_TOKEN_RE.sub(
            lambda m: label_map.get(m.group(0), m.group(0)), code
        )
    return ClifInst.parse(code + comment)


def _replace_value_tokens_str(text: str, val_map: Dict[str, str]) -> str:
    return _VALUE_RE.sub(lambda m: val_map.get(m.group(0), m.group(0)), text)


def _prove_known_tag_value(
    facts: ValueFacts, cfg: Dict[str, Any], start_v: str
) -> Optional[int]:
    """Best-effort sound KnownTag(K) (low 32 bits) proof for a value token."""
    producer = facts.producer
    resolve = facts.resolve
    memo: Dict[str, Optional[int]] = {}
    in_prog: Set[str] = set()
    entry_label = cfg.get("entry", "")
    idx = cfg["idx"]
    preds = cfg["preds_edges_idx"]
    reachable = cfg["reachable"]

    def known(v: str) -> Optional[int]:
        rv = resolve(v.strip())
        if rv in memo:
            return memo[rv]
        if rv in in_prog:
            return None
        c = facts.get_const(rv)
        if c is None:
            p = producer.get(rv)
            if p is not None and p._op_base == "iconst":
                c = _parse_int_imm(p.operands)
        if c is not None:
            res = c & 0xFFFFFFFF
            memo[rv] = res
            return res
        if rv in facts.param_info:
            pblock, pidx = facts.param_info[rv]
            bi = idx.get(pblock)
            if bi is None or not reachable[bi] or pblock == entry_label:
                memo[rv] = None
                return None
            in_prog.add(rv)
            common: Optional[int] = None
            ok = True
            for pe in preds[bi]:
                if not reachable[pe.src_idx]:
                    continue
                if pidx >= len(pe.args):
                    ok = False
                    break
                arg = pe.args[pidx].strip()
                if resolve(arg) == rv:
                    continue
                t = known(arg)
                if t is None:
                    ok = False
                    break
                if common is None:
                    common = t
                elif common != t:
                    ok = False
                    break
            in_prog.discard(rv)
            res = common if (ok and common is not None) else None
            memo[rv] = res
            return res
        inst = producer.get(rv)
        if inst is not None:
            opb = inst._op_base
            in_prog.add(rv)
            res: Optional[int] = None
            if opb == "iconst":
                c2 = _parse_int_imm(inst.operands)
                if c2 is not None:
                    res = c2 & 0xFFFFFFFF
            elif opb == "ireduce" and inst.opcode in ("ireduce.i32", "ireduce"):
                parts = _split_top_level(inst.operands)
                if len(parts) == 1:
                    t = known(parts[0].strip())
                    if t is not None:
                        res = t & 0xFFFFFFFF
            elif opb == "select":
                parts = _split_top_level(inst.operands)
                if len(parts) == 3:
                    t1 = known(parts[1].strip())
                    t2 = known(parts[2].strip())
                    if t1 is not None and t1 == t2:
                        res = t1
            in_prog.discard(rv)
            memo[rv] = res
            return res
        memo[rv] = None
        return None

    return known(start_v)


def _find_header_param_index(
    val: str,
    val_to_hidx: Dict[str, int],
    facts: ValueFacts,
) -> Optional[int]:
    cur = facts.resolve(val.strip())
    seen: Set[str] = set()
    raw = val.strip()
    if raw in val_to_hidx:
        return val_to_hidx[raw]
    while cur and cur not in seen:
        seen.add(cur)
        hidx = val_to_hidx.get(cur)
        if hidx is not None:
            return hidx
        inst = facts.producer.get(cur)
        if inst is not None and inst._op_base in ("ireduce", "uextend", "sextend"):
            parts = _split_top_level(inst.operands)
            if len(parts) != 1:
                break
            cur = facts.resolve(parts[0].strip())
            continue
        break
    return None


# ---------------------------------------------------------------------------
# Pass J: Non-negative power-of-two srem/sdiv strength reduction
# ---------------------------------------------------------------------------

class _IntervalProver:
    """Sound signed-64 interval analysis reused for pow2 div/rem proofs."""

    def __init__(
        self,
        fn: ClifFunction,
        facts: ValueFacts,
        cfg: Dict[str, Any],
        seeds: Sequence[str],
    ):
        self.fn = fn
        self.facts = facts
        self.cfg = cfg
        resolve = facts.resolve
        producer = facts.producer
        consts = facts.const
        bmap = fn.block_map
        idx = cfg["idx"]
        labels = cfg["labels"]
        reachable = cfg["reachable"]
        tin = cfg["tin"]
        tout = cfg["tout"]
        preds_edges_idx = cfg["preds_edges_idx"]
        param_info = facts.param_info
        parse_imm = _parse_int_imm

        def _dom_i(a: int, b: int) -> bool:
            return (
                a >= 0
                and b >= 0
                and tin[a] != -1
                and tin[b] != -1
                and tin[a] <= tin[b]
                and tout[b] <= tout[a]
            )

        def const_token(tok: str) -> Optional[int]:
            tok = tok.strip()
            c = consts.get(tok)
            if c is not None:
                return c
            rv = resolve(tok)
            c = consts.get(rv)
            if c is not None:
                return c
            p = producer.get(rv)
            if p is not None and p._op_base == "iconst":
                c = parse_imm(p.operands)
                if c is not None:
                    consts[rv] = c
                    return c
            return parse_imm(tok)

        self._const_token = const_token
        # Collect all values reachable backward from query seeds.
        seen_vals: Set[str] = set()
        relevant_params: Set[str] = set()
        stack = [resolve(s.strip()) for s in seeds if s and s.strip()]
        while stack:
            rv = stack.pop()
            if not rv or rv in seen_vals:
                continue
            seen_vals.add(rv)
            pinfo = param_info.get(rv)
            if pinfo is not None:
                relevant_params.add(rv)
                pblock, pidx = pinfo
                pbi = idx.get(pblock)
                if pbi is None:
                    continue
                for edge in preds_edges_idx[pbi]:
                    if not reachable[edge.src_idx]:
                        continue
                    if pidx < len(edge.args):
                        arg = edge.args[pidx].strip()
                        rarg = resolve(arg)
                        if rarg and rarg != rv and rarg not in seen_vals:
                            stack.append(rarg)
                continue
            inst = producer.get(rv)
            if inst is None:
                continue
            if inst._op_base == "iconst":
                continue
            for u in inst.uses_values():
                ru = resolve(u)
                if ru and ru not in seen_vals:
                    stack.append(ru)

        # Branch interval constraints (dominance based) + edge refinements.
        ref_constraints: Dict[str, List[Tuple[int, Tuple[int, int]]]] = {}
        edge_cons: Dict[int, Tuple[str, Optional[Tuple[int, int]], Optional[Tuple[int, int]]]] = {}
        get_edges = _term_edges
        parse_icmp = _parse_icmp
        for blk_label, term in facts.brif_insts:
            blk = bmap.get(blk_label)
            if blk is None or blk.terminator is not term:
                continue
            bi = idx.get(blk_label)
            if bi is None or not reachable[bi]:
                continue
            edges = get_edges(blk, term)
            if len(edges) < 2:
                continue
            cond = edges[0].cond or ""
            rc = resolve(cond)
            cond_inst = producer.get(rc)
            if cond_inst is None or cond_inst._op_base != "icmp":
                continue
            parsed = parse_icmp(cond_inst)
            if parsed is None:
                continue
            cc, a, b = parsed
            if cc not in (
                "slt",
                "sle",
                "sgt",
                "sge",
                "ult",
                "ule",
                "ugt",
                "uge",
            ):
                continue
            ra = resolve(a)
            rb = resolve(b)
            if ra not in seen_vals and rb not in seen_vals:
                continue
            ca = const_token(a)
            cb = const_token(b)
            var_tok: Optional[str] = None
            ch_const: Optional[int] = None
            if cb is not None and ca is None:
                var_tok, ch_const = a, cb
            elif ca is not None and cb is None:
                var_tok, ch_const = b, ca
                cc = _FLIP_CC.get(cc, cc)
            if var_tok is None or ch_const is None:
                continue
            var_leaf = resolve(var_tok.strip())
            if var_leaf not in seen_vals:
                continue
            true_iv, false_iv = _rel_arm_bounds(cc, ch_const)
            if true_iv is None and false_iv is None:
                continue
            edge_cons[bi] = (var_leaf, true_iv, false_iv)
            for target_label, arm_iv in (
                (edges[0].dst, true_iv),
                (edges[1].dst, false_iv),
            ):
                if arm_iv is None:
                    continue
                target_idx = idx.get(target_label)
                if target_idx is None or not reachable[target_idx] or target_idx == bi:
                    continue
                unique_entry = True
                for pe in preds_edges_idx[target_idx]:
                    q = pe.src_idx
                    if q != bi and not _dom_i(target_idx, q):
                        unique_entry = False
                        break
                if unique_entry:
                    ref_constraints.setdefault(var_leaf, []).append((target_idx, arm_iv))

        self._ref_constraints = ref_constraints
        self._edge_cons = edge_cons
        self._seen_vals = seen_vals
        self._relevant_params = relevant_params
        self._param_info = param_info
        self._bmap = bmap
        self._idx = idx
        self._reachable = reachable

        def apply_constraints(
            leaf: str, block_idx: int, iv: Tuple[int, int]
        ) -> Tuple[int, int]:
            cons = ref_constraints.get(leaf)
            if cons:
                for target_idx, arm_iv in cons:
                    if target_idx == block_idx or _dom_i(target_idx, block_idx):
                        iv = _iv_meet(iv, arm_iv)
            return iv

        self._apply_constraints = apply_constraints

        def interval_of(
            v: str,
            block_idx: int,
            local: Dict[str, Tuple[int, int]],
            deps: Optional[Set[str]] = None,
            depth: int = 0,
        ) -> Tuple[int, int]:
            rv = resolve(v.strip())
            cached = local.get(rv)
            if cached is not None:
                return cached
            if depth > 24:
                return _FULL64
            if rv in param_info:
                if rv not in relevant_params:
                    return _FULL64
                if deps is not None:
                    deps.add(rv)
                pblock, _pidx = param_info[rv]
                pbi = idx.get(pblock)
                if pbi is not None and (pbi == block_idx or _dom_i(pbi, block_idx)):
                    iv = param_iv[rv]
                else:
                    iv = _FULL64
                iv = apply_constraints(rv, block_idx, iv)
                local[rv] = iv
                return iv
            inst = producer.get(rv)
            iv = _FULL64
            if inst is not None:
                opb = inst._op_base
                if opb == "iconst":
                    c = parse_imm(inst.operands)
                    if c is not None:
                        c = _to_signed64(c)
                        iv = (c, c)
                elif opb == "band":
                    eq = inst.operands.find(",")
                    if eq != -1:
                        mask = const_token(inst.operands[eq + 1 :])
                        if mask is not None:
                            ms = _to_signed64(mask)
                            if 0 <= ms <= _MAX64:
                                iv = (0, ms)
                elif opb == "ushr":
                    eq = inst.operands.find(",")
                    if eq != -1:
                        sh = const_token(inst.operands[eq + 1 :])
                        if sh is not None and 1 <= sh <= 63:
                            iv = (0, (1 << (64 - sh)) - 1)
                elif opb in ("iadd", "isub", "imul"):
                    eq = inst.operands.find(",")
                    if eq != -1:
                        a = inst.operands[:eq].strip()
                        b = inst.operands[eq + 1 :].strip()
                        ia = interval_of(a, block_idx, local, deps, depth + 1)
                        ib = interval_of(b, block_idx, local, deps, depth + 1)
                        if opb == "iadd":
                            iv = _iv_add(ia, ib)
                        elif opb == "isub":
                            iv = _iv_sub(ia, ib)
                        else:
                            iv = _iv_mul(ia, ib)
                elif opb == "uextend":
                    if inst.opcode in ("uextend.i64", "uextend"):
                        iv = (0, 0xFFFFFFFF)
                elif opb == "select":
                    parts = _split_top_level(inst.operands)
                    if len(parts) == 3:
                        ia = interval_of(parts[1].strip(), block_idx, local, deps, depth + 1)
                        ib = interval_of(parts[2].strip(), block_idx, local, deps, depth + 1)
                        iv = _iv_hull(ia, ib)
            else:
                c = parse_imm(v)
                if c is not None:
                    c = _to_signed64(c)
                    iv = (c, c)
            iv = apply_constraints(rv, block_idx, iv)
            local[rv] = iv
            return iv

        param_iv: Dict[str, Tuple[int, int]] = {pv: _FULL64 for pv in relevant_params}
        if relevant_params:
            entry_idx = idx.get(cfg["entry"], 0)
            rev_deps: Dict[str, List[str]] = {}
            rev_seen: Dict[str, Set[str]] = {}

            def eval_param(
                pv: str, deps: Optional[Set[str]] = None
            ) -> Tuple[int, int]:
                pblock, pidx = param_info[pv]
                pbi = idx.get(pblock)
                if pbi is None or not reachable[pbi] or pbi == entry_idx:
                    return _FULL64
                hull: Optional[Tuple[int, int]] = None
                for edge in preds_edges_idx[pbi]:
                    pi = edge.src_idx
                    if not reachable[pi]:
                        continue
                    if pidx < len(edge.args):
                        arg = edge.args[pidx]
                        arg_leaf = resolve(arg.strip())
                        if arg_leaf == pv:
                            continue
                        local_p: Dict[str, Tuple[int, int]] = {}
                        iv = interval_of(arg, pi, local_p, deps)
                        ec = edge_cons.get(pi)
                        if ec is not None:
                            var_leaf, true_iv, false_iv = ec
                            arm = (
                                true_iv
                                if edge.kind == "true"
                                else (false_iv if edge.kind == "false" else None)
                            )
                            if arg_leaf == var_leaf and arm is not None:
                                iv = _iv_meet(iv, arm)
                    else:
                        iv = _FULL64
                    hull = iv if hull is None else _iv_hull(hull, iv)
                if hull is None:
                    return _FULL64
                return hull

            work: List[str] = list(relevant_params)
            in_work: Set[str] = set(work)
            wi = 0
            updates = 0
            max_updates = max(2000, 8 * len(relevant_params))
            while wi < len(work) and updates < max_updates:
                pv = work[wi]
                wi += 1
                in_work.discard(pv)
                deps_p: Set[str] = set()
                new = eval_param(pv, deps_p)
                for d in deps_p:
                    if d != pv:
                        rs = rev_seen.setdefault(d, set())
                        if pv not in rs:
                            rs.add(pv)
                            rev_deps.setdefault(d, []).append(pv)
                if new != param_iv[pv]:
                    param_iv[pv] = new
                    updates += 1
                    for dep in rev_deps.get(pv, ()):
                        if dep not in in_work:
                            in_work.add(dep)
                            work.append(dep)
                if wi > 64 and wi * 2 > len(work):
                    del work[:wi]
                    wi = 0
        self._param_iv = param_iv
        self._interval_of = interval_of

    def interval_of(
        self, v: str, block_idx: int, local: Dict[str, Tuple[int, int]]
    ) -> Tuple[int, int]:
        return self._interval_of(v, block_idx, local)


def _rewrite_pow2_div_rem(
    fn: ClifFunction,
    facts: ValueFacts,
    cfg: Optional[Dict[str, Any]],
    applied: List[Dict[str, Any]],
    *,
    use_tnum: bool = True,
) -> bool:
    """Pass J: srem/sdiv by 2^k -> band/ushr when lo >= 0 is statically proven."""
    if cfg is None:
        cfg = _build_cfg(fn)
    resolve = facts.resolve
    producer = facts.producer

    def const_token(tok: str) -> Optional[int]:
        tok = tok.strip()
        c = facts.get_const(tok)
        if c is not None:
            return c
        rv = resolve(tok)
        c = facts.const.get(rv)
        if c is not None:
            return c
        p = producer.get(rv)
        if p is not None and p._op_base == "iconst":
            c = _parse_int_imm(p.operands)
            if c is not None:
                facts.const[rv] = c
                return c
        return _parse_int_imm(tok)

    candidates: List[Tuple[str, ClifInst, str, int, int]] = []
    seeds: List[str] = []
    for blk in fn.blocks:
        for inst in blk.code_insts:
            if inst.opcode not in ("srem", "srem.i64", "sdiv", "sdiv.i64"):
                continue
            if len(inst.results) != 1:
                continue
            parts = _split_top_level(inst.operands)
            if len(parts) != 2:
                continue
            a_tok = parts[0].strip()
            c_val_raw = const_token(parts[1].strip())
            if c_val_raw is None:
                continue
            C = _to_signed64(c_val_raw)
            if C <= 0 or not _const_power_of_two(C):
                continue
            k = C.bit_length() - 1
            if not (1 <= k <= 62):
                continue
            candidates.append((blk.label, inst, a_tok, C, k))
            seeds.append(a_tok)
    if not candidates:
        return False

    prov = _IntervalProver(fn, facts, cfg, seeds)
    tprov: Optional[_TnumProver] = None
    if use_tnum:
        try:
            tprov = _TnumProver(fn, facts, cfg, seeds)
        except Exception:
            tprov = None
    fresh = _FreshIds(facts.max_v)
    by_block: Dict[str, List[Tuple[ClifInst, str, int, int]]] = {}
    for blk_label, inst, a_tok, C, k in candidates:
        by_block.setdefault(blk_label, []).append((inst, a_tok, C, k))

    changed = False
    for blk in fn.blocks:
        entries = by_block.get(blk.label)
        if not entries:
            continue
        bi = cfg["idx"].get(blk.label)
        if bi is None or not cfg["reachable"][bi]:
            continue
        entry_map = {id(inst): (inst, a_tok, C, k) for inst, a_tok, C, k in entries}
        local: Dict[str, Tuple[int, int]] = {}
        new_insts: List[ClifInst] = []
        block_changed = False
        for inst in blk.insts:
            ent = entry_map.get(id(inst))
            if ent is None:
                new_insts.append(inst)
                continue
            inst, a_tok, C, k = ent
            iv = prov.interval_of(a_tok, bi, local)
            if tprov is not None:
                try:
                    td = tprov.domain_of(a_tok, bi)
                    iv = _iv_meet(iv, (td[1], td[2]))
                except Exception:
                    pass
            if iv[0] < 0:
                new_insts.append(inst)
                continue
            res = inst.results[0]
            opb = inst.op_base
            if opb == "srem":
                maskv = fresh.new()
                mask_inst = ClifInst.parse(f"{maskv} = iconst.i64 {C - 1}")
                new_inst = ClifInst.parse(f"{res} = band.i64 {a_tok}, {maskv}")
                repl = f"band.i64 {a_tok}, {C - 1}"
            else:
                shiftv = fresh.new()
                mask_inst = ClifInst.parse(f"{shiftv} = iconst.i64 {k}")
                new_inst = ClifInst.parse(f"{res} = ushr.i64 {a_tok}, {shiftv}")
                repl = f"ushr.i64 {a_tok}, {k}"
            new_insts.append(mask_inst)
            new_insts.append(new_inst)
            block_changed = True
            changed = True
            applied.append(
                {
                    "kind": "pow2_div_rem",
                    "rule": "nonnegative_pow2_division_strength_reduction",
                    "block": blk.label,
                    "op": inst.opcode,
                    "result": res,
                    "divisor": C,
                    "shift": k,
                    "operand": a_tok,
                    "operand_range": [iv[0], iv[1]],
                    "replacement": repl,
                    "pow2_div_rem": 1,
                    "pow2_div_rem_rewrites": 1,
                    "div_rem_strength_reduced": 1,
                    "branches_removed": 0,
                    "description": (
                        f"proved {a_tok} in [{iv[0]},{iv[1]}] (>=0); replaced "
                        f"{inst.opcode} {res}, {C} with {repl}"
                    ),
                }
            )
        if block_changed:
            blk.insts = new_insts
            blk.invalidate()
    if changed:
        fn._block_map = {b.label: b for b in fn.blocks}
    return changed


# ---------------------------------------------------------------------------
# Pass M (v4): exact 64-bit signed power-of-two sdiv/srem replacement
# ---------------------------------------------------------------------------

def _is_64bit_signed_divrem_inst(
    inst: ClifInst, divisor_tok: str, facts: ValueFacts
) -> bool:
    op = inst.opcode
    if op in ("sdiv.i64", "srem.i64", "udiv.i64", "urem.i64"):
        return True
    if op not in ("sdiv", "srem", "udiv", "urem"):
        return False
    # Unsuffixed ops infer their width from operands. Inspect the constant
    # divisor / other operand producers; only rewrite 64-bit operations.
    for tok in (divisor_tok,):
        rv = facts.resolve(tok.strip())
        prod = facts.producer.get(rv)
        if prod is not None and prod._op_base == "iconst":
            if prod.opcode.endswith(".i32"):
                return False
            if prod.opcode.endswith(".i64"):
                return True
    if ".i32" in op or ".i16" in op or ".i8" in op:
        return False
    return True


def _signed_pow2_universal_lines(
    a_tok: str, res: str, is_rem: bool, k: int, fresh: _FreshIds
) -> List[str]:
    """Emit exact CLIF for q = trunc(a / 2^k) or r = a - q*2^k over ALL i64."""
    lines: List[str] = []
    if k == 1:
        # sign bit itself is the bias (1 for negative, 0 for non-negative).
        v63 = fresh.new()
        v1 = fresh.new()
        vbias = fresh.new()
        vadj = fresh.new()
        lines.append(f"{v63} = iconst.i64 63")
        lines.append(f"{v1} = iconst.i64 1")
        lines.append(f"{vbias} = ushr.i64 {a_tok}, {v63}")
        lines.append(f"{vadj} = iadd.i64 {a_tok}, {vbias}")
        if not is_rem:
            lines.append(f"{res} = sshr.i64 {vadj}, {v1}")
        else:
            vq = fresh.new()
            vmul = fresh.new()
            lines.append(f"{vq} = sshr.i64 {vadj}, {v1}")
            lines.append(f"{vmul} = ishl.i64 {vq}, {v1}")
            lines.append(f"{res} = isub.i64 {a_tok}, {vmul}")
        return lines
    v63 = fresh.new()
    vsign = fresh.new()
    v64mk = fresh.new()
    vbias = fresh.new()
    vk = fresh.new()
    vadj = fresh.new()
    lines.append(f"{v63} = iconst.i64 63")
    lines.append(f"{vsign} = sshr.i64 {a_tok}, {v63}")
    lines.append(f"{v64mk} = iconst.i64 {64 - k}")
    lines.append(f"{vbias} = ushr.i64 {vsign}, {v64mk}")
    lines.append(f"{vk} = iconst.i64 {k}")
    lines.append(f"{vadj} = iadd.i64 {a_tok}, {vbias}")
    if not is_rem:
        lines.append(f"{res} = sshr.i64 {vadj}, {vk}")
    else:
        vq = fresh.new()
        vmul = fresh.new()
        lines.append(f"{vq} = sshr.i64 {vadj}, {vk}")
        lines.append(f"{vmul} = ishl.i64 {vq}, {vk}")
        lines.append(f"{res} = isub.i64 {a_tok}, {vmul}")
    return lines


def _rewrite_signed_pow2_div_rem(
    fn: ClifFunction,
    facts: ValueFacts,
    cfg: Optional[Dict[str, Any]],
    applied: List[Dict[str, Any]],
    *,
    prove_ranges: bool = True,
) -> bool:
    """Pass M (v4): exact signed 64-bit sdiv/srem by 2^k for ALL integers.

    Unlike Pass J (which requires a `lo >= 0` range proof and emits 2-op
    `ushr`/`band`), this pass handles negative dividends and INT64_MIN via
    sign-bias correction:

        v_sign = sshr.i64 a, v_63               ; 0 if a>=0 else -1
        v_bias = ushr.i64 v_sign, v_64_minus_k  ; 0 or 2^k - 1
        v_adj  = iadd.i64 a, v_bias
        q      = sshr.i64 v_adj, v_k            ; truncating signed division
        r      = isub.i64 a, ishl.i64 q, v_k

    When `lo >= 0` IS proven it still emits the shorter 2-op `ushr`/`band`
    fast path. When `k == 1` the bias is simply `ushr.i64 a, 63`.
    """
    if cfg is None:
        cfg = _build_cfg(fn)
    resolve = facts.resolve
    producer = facts.producer

    def const_token(tok: str) -> Optional[int]:
        tok = tok.strip()
        c = facts.get_const(tok)
        if c is not None:
            return c
        rv = resolve(tok)
        c = facts.const.get(rv)
        if c is not None:
            return c
        p = producer.get(rv)
        if p is not None and p._op_base == "iconst":
            c = _parse_int_imm(p.operands)
            if c is not None:
                facts.const[rv] = c
                return c
        return _parse_int_imm(tok)

    candidates: List[Tuple[str, ClifInst, str, int, int]] = []
    seeds: List[str] = []
    for blk in fn.blocks:
        for inst in blk.code_insts:
            if inst.opcode not in (
                "srem",
                "srem.i64",
                "sdiv",
                "sdiv.i64",
            ):
                continue
            if len(inst.results) != 1:
                continue
            parts = _split_top_level(inst.operands)
            if len(parts) != 2:
                continue
            a_tok = parts[0].strip()
            c_tok = parts[1].strip()
            c_val_raw = const_token(c_tok)
            if c_val_raw is None:
                continue
            if not _is_64bit_signed_divrem_inst(inst, c_tok, facts):
                continue
            C = _to_signed64(c_val_raw)
            if C <= 0 or not _const_power_of_two(C):
                continue
            k = C.bit_length() - 1
            if not (1 <= k <= 62):
                continue
            candidates.append((blk.label, inst, a_tok, C, k))
            seeds.append(a_tok)
    if not candidates:
        return False

    prov = _IntervalProver(fn, facts, cfg, seeds) if prove_ranges else None
    fresh = _FreshIds(max(facts.max_v, _max_value_id(fn)))
    by_block: Dict[str, List[Tuple[ClifInst, str, int, int]]] = {}
    for blk_label, inst, a_tok, C, k in candidates:
        by_block.setdefault(blk_label, []).append((inst, a_tok, C, k))

    changed = False
    for blk in fn.blocks:
        entries = by_block.get(blk.label)
        if not entries:
            continue
        bi = cfg["idx"].get(blk.label)
        if bi is None or not cfg["reachable"][bi]:
            continue
        entry_map = {id(inst): (inst, a_tok, C, k) for inst, a_tok, C, k in entries}
        local: Dict[str, Tuple[int, int]] = {}
        new_insts: List[ClifInst] = []
        block_changed = False
        for inst in blk.insts:
            ent = entry_map.get(id(inst))
            if ent is None:
                new_insts.append(inst)
                continue
            inst, a_tok, C, k = ent
            if prov is not None:
                iv = prov.interval_of(a_tok, bi, local)
            else:
                iv = (-9223372036854775808, 9223372036854775807)
            res = inst.results[0]
            opb = inst.op_base
            is_rem = opb == "srem"
            if iv[0] >= 0:
                # Even shorter 2-op fast path when non-negativity is proven.
                if is_rem:
                    maskv = fresh.new()
                    mask_inst = ClifInst.parse(f"{maskv} = iconst.i64 {C - 1}")
                    new_inst = ClifInst.parse(
                        f"{res} = band.i64 {a_tok}, {maskv}"
                    )
                    lines = [mask_inst, new_inst]
                    repl = f"band.i64 {a_tok}, {C - 1}"
                    rule = "signed_pow2_division_strength_reduction_nonneg_fast"
                else:
                    shiftv = fresh.new()
                    shift_inst = ClifInst.parse(f"{shiftv} = iconst.i64 {k}")
                    new_inst = ClifInst.parse(
                        f"{res} = ushr.i64 {a_tok}, {shiftv}"
                    )
                    lines = [shift_inst, new_inst]
                    repl = f"ushr.i64 {a_tok}, {k}"
                    rule = "signed_pow2_division_strength_reduction_nonneg_fast"
                new_insts.extend(lines)
                desc = (
                    f"proved {a_tok} in [{iv[0]},{iv[1]}] (>=0); replaced "
                    f"{inst.opcode} {res}, {C} with {repl}"
                )
                rec: Dict[str, Any] = {
                    "kind": "signed_pow2_div_rem",
                    "rule": rule,
                    "block": blk.label,
                    "op": inst.opcode,
                    "result": res,
                    "divisor": C,
                    "shift": k,
                    "operand": a_tok,
                    "operand_range": [iv[0], iv[1]],
                    "replacement": repl,
                    "signed_pow2_div_rem": 1,
                    "signed_pow2_div_rem_rewrites": 1,
                    "div_rem_strength_reduced": 1,
                    "signed_unbounded": False,
                    "branches_removed": 0,
                    "description": desc,
                }
            else:
                out_lines = _signed_pow2_universal_lines(
                    a_tok, res, is_rem, k, fresh
                )
                for ln in out_lines:
                    new_insts.append(ClifInst.parse(ln))
                repl = " ; ".join(out_lines)
                rec = {
                    "kind": "signed_pow2_div_rem",
                    "rule": "signed_pow2_division_strength_reduction",
                    "block": blk.label,
                    "op": inst.opcode,
                    "result": res,
                    "divisor": C,
                    "shift": k,
                    "operand": a_tok,
                    "operand_range": [-9223372036854775808, 9223372036854775807],
                    "replacement": repl,
                    "signed_pow2_div_rem": 1,
                    "signed_pow2_div_rem_rewrites": 1,
                    "div_rem_strength_reduced": 1,
                    "signed_unbounded": True,
                    "branches_removed": 0,
                    "description": (
                        f"replaced signed {inst.opcode} {res}, {C} with exact "
                        f"64-bit sign-bias {k}-shift sequence (all i64 incl. "
                        f"negatives/INT64_MIN)"
                    ),
                }
            applied.append(rec)
            block_changed = True
            changed = True
        if block_changed:
            blk.insts = new_insts
            blk.invalidate()
    if changed:
        fn._block_map = {b.label: b for b in fn.blocks}
    return changed


# ---------------------------------------------------------------------------
# Pass K1: Cross-block dominated load forwarding
# ---------------------------------------------------------------------------

def _is_memory_barrier(inst: ClifInst) -> bool:
    op = inst.op_base
    return (
        op.startswith("store")
        or op.startswith("call")
        or op.startswith("return_call")
        or op.startswith("atomic")
        or op in ("fence", "stack_store")
    )


def _rewrite_cross_block_loads(
    fn: ClifFunction,
    applied: List[Dict[str, Any]],
    facts: Optional[ValueFacts] = None,
    cfg: Optional[Dict[str, Any]] = None,
) -> bool:
    if facts is None:
        facts = ValueFacts(fn)
    if cfg is None:
        cfg = _build_cfg(fn)
    bmap = fn.block_map
    labels = cfg["labels"]
    idx = cfg["idx"]
    idom = cfg["idom_idx"]
    tin = cfg["tin"]
    tout = cfg["tout"]
    preds_edges_idx = cfg["preds_edges_idx"]
    reachable = cfg["reachable"]

    def dom_i(a: int, b: int) -> bool:
        return (
            a >= 0
            and b >= 0
            and tin[a] != -1
            and tin[b] != -1
            and tin[a] <= tin[b]
            and tout[b] <= tout[a]
        )

    barrier_any: Dict[str, bool] = {}
    avail_exit: Dict[str, Dict[Tuple[Any, ...], str]] = {}
    block_loads: Dict[str, List[Tuple[int, Tuple[Any, ...], str]]] = {}
    for blk in fn.blocks:
        avail: Dict[Tuple[Any, ...], str] = {}
        any_b = False
        loads_here: List[Tuple[int, Tuple[Any, ...], str]] = []
        for ii, inst in enumerate(blk.insts):
            if inst.is_alias or not inst.opcode:
                continue
            if _is_memory_barrier(inst):
                avail.clear()
                any_b = True
                continue
            if len(inst.results) != 1:
                continue
            lkey = _parse_load_info(inst, facts)
            if lkey is None:
                continue
            key = lkey[0]
            rv = inst.results[0]
            loads_here.append((ii, key, rv))
            avail[key] = rv
        barrier_any[blk.label] = any_b
        avail_exit[blk.label] = avail
        block_loads[blk.label] = loads_here

    region_cache: Dict[Tuple[int, str], bool] = {}

    def region_clear(a_idx: int, b_label: str, b_idx: int) -> bool:
        key = (a_idx, b_label)
        cached = region_cache.get(key)
        if cached is not None:
            return cached
        # Backward BFS from all predecessors of B until A is reached.
        stack = [pe.src_idx for pe in preds_edges_idx[b_idx]]
        visited: Set[int] = set()
        ok = True
        while stack:
            x = stack.pop()
            if x == a_idx:
                continue
            if x in visited:
                continue
            visited.add(x)
            xlab = labels[x]
            if barrier_any.get(xlab, True):
                ok = False
                break
            if not dom_i(a_idx, x):
                ok = False
                break
            for pe in preds_edges_idx[x]:
                q = pe.src_idx
                if q != a_idx and q not in visited:
                    stack.append(q)
        region_cache[key] = ok
        return ok

    mapping: Dict[str, str] = {}
    remove_ids: Set[int] = set()
    changes: List[Tuple[str, str, str, str, Tuple[Any, ...]]] = []
    for b_label in labels:
        b_idx = idx.get(b_label)
        if b_idx is None or not reachable[b_idx]:
            continue
        loads_here = block_loads.get(b_label, [])
        if not loads_here:
            continue
        blk = bmap.get(b_label)
        if blk is None:
            continue
        # Find first barrier index in B; target loads before it are candidates.
        first_barrier = len(blk.insts) + 1
        for ii, inst in enumerate(blk.insts):
            if not inst.is_alias and inst.opcode and _is_memory_barrier(inst):
                first_barrier = ii
                break
        for load_idx, key, rv in loads_here:
            if load_idx > first_barrier:
                continue
            if rv in remove_ids:
                continue
            anc = idom[b_idx]
            if anc == b_idx:
                continue
            canonical: Optional[str] = None
            from_label = ""
            steps = 0
            while anc != -1 and anc != b_idx and steps < 256:
                steps += 1
                a_label = labels[anc]
                if a_label != b_label:
                    cand = avail_exit.get(a_label, {}).get(key)
                    if cand is not None and cand != rv:
                        if region_clear(anc, b_label, b_idx):
                            canonical = cand
                            from_label = a_label
                            break
                parent = idom[anc]
                if parent == anc:
                    break
                anc = parent
            if canonical is None:
                continue
            mapping[rv] = canonical
            remove_ids.add(id(bmap[b_label].insts[load_idx]))
            changes.append(
                (from_label, b_label, canonical, rv, key)
            )
    if not changes:
        return False
    # Resolve canonical chains defensively.
    for k in list(mapping):
        cur = mapping[k]
        seen = 0
        while cur in mapping and seen < 64:
            cur = mapping[cur]
            seen += 1
        mapping[k] = cur
    # Global value replacement + removal of duplicate loads.
    keys = list(mapping.keys())
    key_pat = re.compile(r"\b(?:" + "|".join(re.escape(k) for k in keys) + r")\b")
    key_search = key_pat.search
    removed_inst_ids = {
        id(inst) for blk in fn.blocks for inst in blk.insts if id(inst) in remove_ids
    }
    for b in fn.blocks:
        new_insts: Optional[List[ClifInst]] = None
        for ii, inst in enumerate(b.insts):
            drop = id(inst) in removed_inst_ids
            repl: Optional[ClifInst] = None
            if not drop:
                if inst.is_alias:
                    if inst.alias_target in mapping:
                        nr = _replace_values_in_code(inst.raw, mapping)
                        if nr != inst.raw:
                            repl = ClifInst.parse(nr)
                elif inst.opcode:
                    opnds = inst.operands
                    if opnds and "v" in opnds and key_search(opnds):
                        nr = _replace_values_in_code(inst.raw, mapping)
                        if nr != inst.raw:
                            repl = ClifInst.parse(nr)
            if drop or repl is not None:
                if new_insts is None:
                    new_insts = b.insts[:ii]
                if repl is not None:
                    new_insts.append(repl)
            elif new_insts is not None:
                new_insts.append(inst)
        if new_insts is not None:
            b.insts = new_insts
            b.invalidate()
    for from_label, to_label, canonical, rv, key in changes:
        applied.append(
            {
                "kind": "cross_block_load_cse",
                "rule": "dominated_cross_block_load_cse",
                "block": to_label,
                "from_block": from_label,
                "to_block": to_label,
                "canonical": canonical,
                "duplicate": rv,
                "address": f"{key[2]}+{key[3]}",
                "loads_removed": 1,
                "cross_block_loads": 1,
                "description": (
                    f"forwarded dominated load {rv} in {to_label} from "
                    f"{canonical} in {from_label} at {key[2]}+{key[3]}"
                ),
            }
        )
    fn._block_map = {b.label: b for b in fn.blocks}
    return True


# ---------------------------------------------------------------------------
# Pass K2 (v4): Register-pressure-safe loop-invariant code motion (LICM)
# ---------------------------------------------------------------------------

# Only genuinely expensive loop-invariant operations may be hoisted. Cheap
# `iconst` literals are NEVER hoisted: x86-64 encodes small immediates directly
# in instructions with zero registers, and hoisting them out of hot loops
# increases live register pressure enough to cause stack spills.
_LICM_EXPENSIVE_OPS = {
    "symbol_value",
    "imul",
    "sdiv",
    "udiv",
    "srem",
    "urem",
    "clz",
    "ctz",
    "popcnt",
}
_LICM_LOAD_OPS = {
    "load",
    "uload8",
    "uload16",
    "uload32",
    "sload8",
    "sload16",
    "sload32",
}
_LICM_TRAPPING_OPS = {"sdiv", "udiv", "srem", "urem"}
_LICM_MAX_HOISTS_PER_LOOP = 4


def _loop_is_write_free(bmap: Dict[str, ClifBlock], nodes: Set[str]) -> bool:
    for lab in nodes:
        blk = bmap.get(lab)
        if blk is None:
            continue
        for inst in blk.code_insts:
            if inst.op_base == "alias":
                continue
            if _is_memory_barrier(inst):
                return False
    return True


def _rewrite_loop_licm(
    fn: ClifFunction,
    applied: List[Dict[str, Any]],
    facts: Optional[ValueFacts] = None,
    cfg: Optional[Dict[str, Any]] = None,
) -> bool:
    if facts is None:
        facts = ValueFacts(fn)
    if cfg is None:
        cfg = _build_cfg(fn)
    bmap = fn.block_map
    idx = cfg["idx"]
    tin = cfg["tin"]
    labels = cfg["labels"]

    loops: List[Tuple[int, str, Set[str], str]] = []
    for blk in fn.blocks:
        h = blk.label
        bedges = _cfg_backedges_into(cfg, h)
        if not bedges:
            continue
        nodes = _loop_nodes_for_header(cfg, h)
        if not nodes:
            continue
        hi = idx.get(h)
        if hi is None:
            continue
        entry_srcs: Set[str] = set()
        for e in cfg["preds_edges_idx"][hi]:
            src_lab = labels[e.src_idx]
            if src_lab not in nodes and cfg["reachable"][e.src_idx]:
                entry_srcs.add(src_lab)
        if len(entry_srcs) != 1:
            continue
        pre = next(iter(entry_srcs))
        if pre == h or pre not in bmap:
            continue
        loops.append((len(nodes), h, nodes, pre))
    if not loops:
        return False
    # Inner loops first so hoisted code can cascade into outer preheaders.
    loops.sort(key=lambda x: x[0])

    changed = False
    for _sz, h, nodes, pre in loops:
        if pre not in bmap or h not in bmap:
            continue
        pre_blk = bmap[pre]
        pre_term = pre_blk.terminator
        pre_uncond_header = False
        if pre_term is not None and pre_term.op_base == "jump":
            pe = _term_edges(pre_blk, pre_term)
            if pe and pe[0].dst == h:
                pre_uncond_header = True
        write_free = _loop_is_write_free(bmap, nodes)
        # Blocks guaranteed to execute on loop entry before any branch (header
        # plus straight-line unconditional-jump chain within the loop).
        entry_guaranteed: Set[str] = {h}
        cur_guar = h
        for _step in range(len(nodes)):
            gblk = bmap.get(cur_guar)
            if gblk is None:
                break
            gterm = gblk.terminator
            if gterm is None or gterm.op_base != "jump":
                break
            ge = _term_edges(gblk, gterm)
            if len(ge) != 1 or ge[0].dst not in nodes:
                break
            nxt = ge[0].dst
            if nxt in entry_guaranteed:
                break
            entry_guaranteed.add(nxt)
            cur_guar = nxt

        moved: List[Tuple[str, ClifInst]] = []
        moved_ids: Set[int] = set()
        hoisted_values = 0
        for _round in range(32):
            if hoisted_values >= _LICM_MAX_HOISTS_PER_LOOP:
                break
            round_moved = False
            ordered = sorted(
                (lab for lab in nodes if lab in bmap),
                key=lambda lab: tin[idx[lab]] if idx.get(lab) is not None and tin[idx[lab]] != -1 else (1 << 30),
            )
            for lab in ordered:
                if hoisted_values >= _LICM_MAX_HOISTS_PER_LOOP:
                    break
                blk = bmap.get(lab)
                if blk is None:
                    continue
                term = blk.terminator
                for inst in blk.code_insts:
                    if hoisted_values >= _LICM_MAX_HOISTS_PER_LOOP:
                        break
                    if inst is term or id(inst) in moved_ids:
                        continue
                    if inst.is_alias or not inst.results or not inst.opcode:
                        continue
                    opb = inst.op_base
                    if opb == "iconst":
                        # Register-pressure-safe LICM: never hoist cheap literals.
                        continue
                    is_load = opb in _LICM_LOAD_OPS or opb.startswith("load")
                    if opb in _LICM_EXPENSIVE_OPS:
                        if opb in _LICM_TRAPPING_OPS:
                            # Trapping arithmetic may only be hoisted from an
                            # entry-guaranteed block when the preheader
                            # unconditionally enters the loop (preserves the
                            # first-iteration trap behavior).
                            if lab not in entry_guaranteed or not pre_uncond_header:
                                continue
                    elif is_load:
                        if not write_free:
                            continue
                        is_notrap = "notrap" in inst.operands
                        if not (
                            is_notrap
                            or (lab in entry_guaranteed and pre_uncond_header)
                        ):
                            continue
                    else:
                        # Cheap / non-allowlisted ops (iadd, isub, iconst, ...)
                        # stay in the loop to avoid x86-64 register spills.
                        continue
                    ok = True
                    for u in inst.uses_values():
                        ru = facts.resolve(u)
                        dblock = facts.def_block.get(ru)
                        if dblock is None:
                            dblock = facts.def_block.get(u)
                        if dblock is None or dblock in nodes:
                            ok = False
                            break
                    if not ok:
                        continue
                    nvals = len(inst.results)
                    if hoisted_values + nvals > _LICM_MAX_HOISTS_PER_LOOP:
                        continue
                    moved.append((lab, inst))
                    moved_ids.add(id(inst))
                    hoisted_values += nvals
                    for r in inst.results:
                        facts.def_block[r] = pre
                    round_moved = True
                    changed = True
            if not round_moved:
                break
        if not moved:
            continue
        for lab in {src for src, _ in moved}:
            blk = bmap.get(lab)
            if blk is None:
                continue
            blk.insts = [i for i in blk.insts if id(i) not in moved_ids]
            blk.invalidate()
        term = pre_blk.terminator
        insert_idx = len(pre_blk.insts)
        if term is not None:
            for j in range(len(pre_blk.insts) - 1, -1, -1):
                if pre_blk.insts[j] is term:
                    insert_idx = j
                    break
        pre_blk.insts[insert_idx:insert_idx] = [inst for _, inst in moved]
        pre_blk.invalidate()
        ops = [inst.op_base for _, inst in moved]
        applied.append(
            {
                "kind": "loop_licm",
                "rule": "register_pressure_safe_loop_invariant_hoisting",
                "header": h,
                "hoisted_to": pre,
                "instructions_hoisted": len(moved),
                "licm_hoists": len(moved),
                "hoisted_values": hoisted_values,
                "hoist_cap": _LICM_MAX_HOISTS_PER_LOOP,
                "ops": ops,
                "branches_removed": 0,
                "description": (
                    f"hoisted {len(moved)} expensive loop-invariant "
                    f"instruction(s) (cap {_LICM_MAX_HOISTS_PER_LOOP}, no "
                    f"iconst) from loop {h} into preheader {pre}"
                ),
            }
        )
    if changed:
        fn._block_map = {b.label: b for b in fn.blocks}
    return changed


# ---------------------------------------------------------------------------
# Pass N (v4): algebraic peepholes + trampoline threading + superblocks
# ---------------------------------------------------------------------------

def _peephole_type_of(
    inst: ClifInst, toks: Sequence[str], facts: ValueFacts
) -> str:
    op = inst.opcode
    dot = op.find(".")
    if dot != -1:
        return op[dot + 1 :]
    for tok in toks:
        tv = tok.strip()
        if not _VALUE_RE.fullmatch(tv):
            continue
        rv = facts.resolve(tv)
        prod = facts.producer.get(rv)
        if prod is not None and "." in prod.opcode:
            return prod.opcode.split(".", 1)[1]
        ty = facts.param_types.get(rv)
        if ty:
            return ty
    return "i64"


def _rewrite_peepholes(
    fn: ClifFunction,
    applied: List[Dict[str, Any]],
    facts: Optional[ValueFacts] = None,
) -> bool:
    """Pass N1 (v4): algebraic CLIF peepholes (identity/absorbing/select)."""
    if facts is None:
        cand_ops = {
            "iadd",
            "isub",
            "imul",
            "band",
            "bor",
            "bxor",
            "ishl",
            "ushr",
            "sshr",
            "select",
        }
        has_cand = False
        for blk in fn.blocks:
            for inst in blk.code_insts:
                if inst.op_base in cand_ops:
                    has_cand = True
                    break
            if has_cand:
                break
        if not has_cand:
            return False
        facts = ValueFacts(fn)
    total = 0
    rule_counts: Counter = Counter()
    next_v = facts.max_v

    def new_v() -> str:
        nonlocal next_v
        next_v += 1
        return f"v{next_v}"

    for blk in fn.blocks:
        local_alias: Dict[str, str] = {}
        local_const: Dict[str, int] = {}

        def canon(tok: str) -> str:
            t = tok.strip()
            seen = 0
            while t in local_alias and seen < 32:
                nt = local_alias[t]
                if nt == t:
                    break
                t = nt
                seen += 1
            if t in local_const:
                return t
            return facts.resolve(t)

        def const_of(tok: str) -> Optional[int]:
            t = tok.strip()
            c = local_const.get(t)
            if c is not None:
                return c
            ct = canon(tok)
            c = local_const.get(ct)
            if c is not None:
                local_const[t] = c
                return c
            c = facts.get_const(ct)
            if c is not None:
                local_const[ct] = c
                return c
            c = facts.get_const(t.strip())
            if c is not None:
                local_const[t] = c
                return c
            return _parse_int_imm(t)

        def is_val_token(tok: str) -> bool:
            return bool(_VALUE_RE.fullmatch(tok.strip()))

        new_insts: List[ClifInst] = []
        block_changed = False
        for inst in blk.insts:
            if (
                inst.is_alias
                or not inst.opcode
                or len(inst.results) != 1
                or not inst.operands
            ):
                new_insts.append(inst)
                continue
            opb = inst.op_base
            if opb not in (
                "iadd",
                "isub",
                "imul",
                "band",
                "bor",
                "bxor",
                "ishl",
                "ushr",
                "sshr",
                "select",
            ):
                new_insts.append(inst)
                continue
            res = inst.results[0]
            parts = _split_top_level(inst.operands)
            ty = _peephole_type_of(inst, parts, facts)
            suffix = inst.opcode.split(".", 1)[1] if "." in inst.opcode else ty

            alias_target: Optional[str] = None
            alias_const: Optional[int] = None
            alias_rule = ""
            repl_insts: Optional[List[ClifInst]] = None
            repl_rule = ""
            zero_tok: Optional[str] = None

            def forward(target: str, rule: str, cval: Optional[int] = None) -> None:
                nonlocal alias_target, alias_const, alias_rule
                if not is_val_token(target):
                    return
                alias_target = target.strip()
                alias_rule = rule
                if cval is not None:
                    alias_const = cval
                else:
                    alias_const = const_of(alias_target)

            def zero_forward(hint: Optional[str], rule: str) -> None:
                nonlocal zero_tok
                if hint is not None and is_val_token(hint):
                    forward(hint, rule, cval=0)
                    return
                z = new_v()
                zero_tok = z
                forward(z, rule, cval=0)

            if opb == "iadd" and len(parts) == 2:
                a, b = parts[0].strip(), parts[1].strip()
                ca, cb = const_of(a), const_of(b)
                if cb == 0:
                    forward(a, "iadd_zero")
                elif ca == 0:
                    forward(b, "iadd_zero")
            elif opb == "isub" and len(parts) == 2:
                a, b = parts[0].strip(), parts[1].strip()
                if const_of(b) == 0:
                    forward(a, "isub_zero")
            elif opb == "imul" and len(parts) == 2:
                a, b = parts[0].strip(), parts[1].strip()
                ca, cb = const_of(a), const_of(b)
                if ca == 0:
                    zero_forward(a, "imul_zero")
                elif cb == 0:
                    zero_forward(b, "imul_zero")
                elif ca == 1:
                    forward(b, "imul_one")
                elif cb == 1:
                    forward(a, "imul_one")
                else:
                    cnc: Optional[int] = None
                    xc: Optional[str] = None
                    if ca is not None:
                        cnc, xc = _to_signed64(ca), b
                    elif cb is not None:
                        cnc, xc = _to_signed64(cb), a
                    if (
                        cnc is not None
                        and cnc > 1
                        and (cnc & (cnc - 1)) == 0
                        and xc is not None
                        and is_val_token(xc)
                    ):
                        k = cnc.bit_length() - 1
                        max_k = 30 if ty == "i32" else 62
                        if 1 <= k <= max_k:
                            fk = new_v()
                            repl_insts = [
                                ClifInst.parse(f"{fk} = iconst.{ty} {k}"),
                                ClifInst.parse(
                                    f"{res} = ishl.{suffix} {xc.strip()}, {fk}"
                                ),
                            ]
                            repl_rule = "imul_pow2_to_ishl"
            elif opb == "band" and len(parts) == 2:
                a, b = parts[0].strip(), parts[1].strip()
                ca, cb = const_of(a), const_of(b)
                if ca is not None and _to_signed64(ca) == -1:
                    forward(b, "band_allones")
                elif cb is not None and _to_signed64(cb) == -1:
                    forward(a, "band_allones")
                elif ca == 0:
                    zero_forward(a, "band_zero")
                elif cb == 0:
                    zero_forward(b, "band_zero")
            elif opb in ("bor", "bxor") and len(parts) == 2:
                a, b = parts[0].strip(), parts[1].strip()
                ca, cb = const_of(a), const_of(b)
                if cb == 0:
                    forward(a, f"{opb}_zero")
                elif ca == 0:
                    forward(b, f"{opb}_zero")
            elif opb in ("ishl", "ushr", "sshr") and len(parts) == 2:
                a, b = parts[0].strip(), parts[1].strip()
                if const_of(b) == 0:
                    forward(a, f"{opb}_zero")
            elif opb == "select" and len(parts) == 3:
                c, t, f = parts[0].strip(), parts[1].strip(), parts[2].strip()
                if canon(t) == canon(f):
                    forward(t, "select_same_arm")
                else:
                    cc = const_of(c)
                    if cc == 1:
                        forward(t, "select_const_true")
                    elif cc == 0:
                        forward(f, "select_const_false")

            if repl_insts is not None:
                new_insts.extend(repl_insts)
                rule_counts[repl_rule] += 1
                total += 1
                block_changed = True
                continue
            if alias_target is not None:
                if zero_tok is not None:
                    new_insts.append(
                        ClifInst.parse(f"{zero_tok} = iconst.{ty} 0")
                    )
                raw = f"{res} -> {alias_target}"
                if inst.comment:
                    raw += inst.comment
                new_insts.append(ClifInst.parse(raw))
                local_alias[res] = alias_target
                if alias_const is not None:
                    local_const[res] = alias_const
                    local_const[alias_target] = alias_const
                    if zero_tok is not None:
                        local_const[zero_tok] = 0
                rule_counts[alias_rule] += 1
                total += 1
                block_changed = True
                continue
            new_insts.append(inst)
        if block_changed:
            blk.insts = new_insts
            blk.invalidate()
    if not total:
        return False
    applied.append(
        {
            "kind": "peephole",
            "rule": "algebraic_clif_peephole",
            "peepholes": total,
            "rule_counts": dict(rule_counts),
            "branches_removed": 0,
            "description": (
                f"applied {total} algebraic CLIF peephole(s): "
                + ", ".join(f"{k}={v}" for k, v in sorted(rule_counts.items()))
            ),
        }
    )
    fn._block_map = {b.label: b for b in fn.blocks}
    return True


def _subst_value_tokens(text: str, mapping: Dict[str, str]) -> str:
    if not mapping or "v" not in text:
        return text
    cur = text
    for _ in range(32):
        nxt = _VALUE_RE.sub(
            lambda m: mapping.get(m.group(0), m.group(0)), cur
        )
        if nxt == cur:
            break
        cur = nxt
    return cur


def _rewrite_superblock_merge(
    fn: ClifFunction,
    applied: List[Dict[str, Any]],
    facts: Optional[ValueFacts] = None,
    cfg: Optional[Dict[str, Any]] = None,
) -> bool:
    """Pass N2/N3 (v4): empty-trampoline threading + single-pred superblocks.

    Phase 1 threads empty trampoline blocks `B(p...) { aliases; jump C(args) }`
    directly to `C` by substituting B's params/aliases into each predecessor's
    branch/brif target.  Phase 2 inlines any block B with exactly one
    predecessor A (where A ends `jump B(args)`) directly into A, rebinding B's
    params via SSA aliases `param -> arg` and preserving all value names.
    """
    bmap = fn.block_map
    order = [b.label for b in fn.blocks]
    if not order:
        return False
    entry = "block0" if "block0" in bmap else order[0]
    alive: Dict[str, bool] = {lab: True for lab in order}
    out_targets: Dict[str, List[str]] = {}
    preds: Dict[str, List[str]] = {lab: [] for lab in order}
    for blk in fn.blocks:
        tg = [e.dst for e in _term_edges(blk)]
        out_targets[blk.label] = tg
        for t in tg:
            if t in preds:
                preds[t].append(blk.label)
    # Global value use counts (maintained incrementally in Phase 1 so empty
    # trampoline qualification is O(|B|), not O(|function|)).
    use_count: Dict[str, int] = {}
    for blk in fn.blocks:
        for inst in blk.insts:
            if not inst.is_alias and not inst.opcode:
                continue
            for v in inst.uses_values():
                use_count[v] = use_count.get(v, 0) + 1

    def adjust_uses(inst: Any, delta: int) -> None:
        if not inst.is_alias and not inst.opcode:
            return
        for v in inst.uses_values():
            nv = use_count.get(v, 0) + delta
            if nv <= 0:
                use_count.pop(v, None)
            else:
                use_count[v] = nv

    def remove_one(lst: Optional[List[str]], item: str) -> None:
        if not lst:
            return
        try:
            lst.remove(item)
        except ValueError:
            pass

    trampolines_threaded = 0
    trampoline_edges = 0
    superblock_merges = 0

    # ---- Phase 1: empty trampoline jump-threading -------------------------
    work = deque(order)
    queued: Set[str] = set(order)

    def push(lab: str) -> None:
        if alive.get(lab, False) and lab not in queued:
            queued.add(lab)
            work.append(lab)

    def trampoline_info(
        B: str,
    ) -> Optional[Tuple[ClifBlock, str, List[Tuple[str, List[str]]]]]:
        if B == entry or B == "block0" or not alive.get(B, False):
            return None
        blk = bmap.get(B)
        if blk is None:
            return None
        code = blk.code_insts
        if len(code) != 1:
            return None
        term = code[0]
        if term is not blk.terminator or term.op_base != "jump":
            return None
        edges = _term_edges(blk, term)
        if len(edges) != 1:
            return None
        e0 = edges[0]
        C = e0.dst
        if C == B or not alive.get(C, False):
            return None
        # No value defined by block B (params or aliases) may be used outside B.
        defined: Set[str] = {pv for pv, _ty in blk.params}
        for inst in blk.insts:
            if inst.is_alias and inst.results:
                defined.add(inst.results[0])
        if defined:
            local_uses: Dict[str, int] = {}
            for inst in blk.insts:
                if not inst.is_alias and not inst.opcode:
                    continue
                for u in inst.uses_values():
                    if u in defined:
                        local_uses[u] = local_uses.get(u, 0) + 1
            for name in defined:
                if use_count.get(name, 0) > local_uses.get(name, 0):
                    return None
        plist = [p for p in set(preds.get(B, [])) if alive.get(p, False)]
        if not plist:
            return None
        for P in plist:
            pblk = bmap.get(P)
            if pblk is None:
                return None
            pterm = pblk.terminator
            if pterm is None or pterm.op_base not in ("jump", "brif"):
                return None
            for pe in _term_edges(pblk, pterm):
                if pe.dst == B and len(pe.args) != len(blk.params):
                    return None
        return blk, C, []

    while work:
        B = work.popleft()
        queued.discard(B)
        if not alive.get(B, False):
            continue
        info = trampoline_info(B)
        if info is None:
            continue
        blk_B, C, _ = info
        b_edges = _term_edges(blk_B)
        if len(b_edges) != 1:
            continue
        b_tgt_args = b_edges[0].args
        alias_raw: Dict[str, str] = {}
        for inst in blk_B.insts:
            if inst.is_alias and inst.results and inst.alias_target:
                alias_raw[inst.results[0]] = inst.alias_target.strip()

        def compute_new_spec(edge_args: List[str]) -> Optional[str]:
            mapping: Dict[str, str] = {}
            for i, (pv, _ty) in enumerate(blk_B.params):
                mapping[pv] = edge_args[i].strip()
            for a_res, a_tgt in alias_raw.items():
                mapping[a_res] = _subst_value_tokens(a_tgt, mapping)
            new_args = [
                _subst_value_tokens(a.strip(), mapping) for a in b_tgt_args
            ]
            if new_args:
                return f"{C}(" + ", ".join(new_args) + ")"
            return C

        plist = [
            p for p in dict.fromkeys(preds.get(B, [])) if alive.get(p, False)
        ]
        if not plist:
            continue
        # Precompute rewrites for every predecessor; abort cleanly on any issue.
        planned: List[Tuple[str, ClifInst, List[str], int]] = []
        bad = False
        for P in plist:
            pblk = bmap.get(P)
            if pblk is None:
                bad = True
                break
            pterm = pblk.terminator
            if pterm is None or pterm.op_base not in ("jump", "brif"):
                bad = True
                break
            op = pterm.op_base
            redirected = 0
            if op == "jump":
                spec = pterm.operands.strip()
                lab, args = _parse_block_spec(spec)
                if lab != B:
                    bad = True
                    break
                if len(args) != len(blk_B.params):
                    bad = True
                    break
                ns = compute_new_spec(args)
                if ns is None or ns == spec:
                    bad = True
                    break
                new_code = f"{pterm.opcode} {ns}"
                redirected = 1
            else:
                parts = _split_top_level(pterm.operands)
                if len(parts) != 3:
                    bad = True
                    break
                cond = parts[0].strip()
                new_specs: List[str] = []
                for sp in (parts[1].strip(), parts[2].strip()):
                    lab, args = _parse_block_spec(sp)
                    if lab != B:
                        new_specs.append(sp)
                        continue
                    if len(args) != len(blk_B.params):
                        bad = True
                        break
                    ns = compute_new_spec(args)
                    if ns is None:
                        bad = True
                        break
                    new_specs.append(ns)
                    redirected += 1
                if bad:
                    break
                if redirected == 0:
                    bad = True
                    break
                new_code = (
                    f"{pterm.opcode} {cond}, {new_specs[0]}, {new_specs[1]}"
                )
            if pterm.comment:
                new_code = new_code + pterm.comment
            planned.append((P, ClifInst.parse(new_code), list(out_targets[P]), redirected))
        if bad:
            continue
        # Apply planned predecessor rewrites.
        for P, new_term, old_targets, redirected in planned:
            pblk = bmap[P]
            old_term = pblk.terminator
            if old_term is not None:
                adjust_uses(old_term, -1)
                for i in range(len(pblk.insts) - 1, -1, -1):
                    inst = pblk.insts[i]
                    if inst is old_term:
                        pblk.insts[i] = new_term
                        break
                pblk.invalidate()
                adjust_uses(new_term, 1)
            for t in old_targets:
                if t in preds:
                    remove_one(preds[t], P)
            new_edges = _term_edges(pblk)
            new_targets = [e.dst for e in new_edges]
            out_targets[P] = new_targets
            for t in new_targets:
                if t in preds:
                    preds[t].append(P)
            trampoline_edges += redirected
            push(P)
        # Remove B and its outgoing edge from the predecessor map.
        for inst in blk_B.insts:
            adjust_uses(inst, -1)
        for t in out_targets.get(B, []):
            if t in preds:
                remove_one(preds[t], B)
        out_targets.pop(B, None)
        preds.pop(B, None)
        alive[B] = False
        trampolines_threaded += 1
        push(C)

    # ---- Phase 2: single-predecessor superblock merging -------------------
    work = deque(order)
    queued = set(order)
    while work:
        B = work.popleft()
        queued.discard(B)
        if not alive.get(B, False):
            continue
        if B == entry or B == "block0":
            continue
        plist = preds.get(B, [])
        if len(plist) != 1:
            continue
        A = plist[0]
        if A == B or not alive.get(A, False):
            continue
        ablk = bmap.get(A)
        bblk = bmap.get(B)
        if ablk is None or bblk is None:
            continue
        aterm = ablk.terminator
        if aterm is None or aterm.op_base != "jump":
            continue
        aedges = _term_edges(ablk, aterm)
        if len(aedges) != 1 or aedges[0].dst != B:
            continue
        aargs = aedges[0].args
        if len(aargs) != len(bblk.params):
            continue
        if any(not _VALUE_RE.fullmatch(a.strip()) for a in aargs):
            continue
        bterm = bblk.terminator
        if bterm is None:
            continue
        # Inline B into A: remove A's jump, bind B params via aliases, move B.
        ti = -1
        for i in range(len(ablk.insts) - 1, -1, -1):
            if ablk.insts[i] is aterm:
                ti = i
                break
        if ti == -1:
            continue
        alias_insts: List[ClifInst] = []
        for (pv, _ty), arg in zip(bblk.params, aargs):
            raw = f"{pv} -> {arg.strip()}"
            alias_insts.append(ClifInst.parse(raw))
        # Moving B's terminator to A requires recomputing its edge cache.
        try:
            bterm._edges = None
        except Exception:
            pass
        # In-place tail edit avoids O(N^2) copying when block0 absorbs a long
        # chain of single-predecessor superblocks.
        trailing = ablk.insts[ti + 1 :]
        del ablk.insts[ti:]
        ablk.insts.extend(alias_insts)
        ablk.insts.extend(bblk.insts)
        if trailing:
            ablk.insts.extend(trailing)
        ablk.invalidate()
        b_targets = list(out_targets.get(B, []))
        # Remove A -> B predecessor entry.
        remove_one(preds.get(B), A)
        # Replace B with A as predecessor of B's successors.
        for t in b_targets:
            lst = preds.get(t)
            if lst is None:
                continue
            try:
                idx = lst.index(B)
            except ValueError:
                continue
            lst[idx] = A
        new_targets = [e.dst for e in _term_edges(ablk)]
        # Fallback safety: if B had no edges, ensure old state consistency.
        if not b_targets and new_targets:
            for t in new_targets:
                if t in preds:
                    preds[t].append(A)
        out_targets[A] = new_targets
        out_targets.pop(B, None)
        preds.pop(B, None)
        alive[B] = False
        superblock_merges += 1
        push(A)
        for t in new_targets:
            push(t)

    if superblock_merges == 0 and trampolines_threaded == 0:
        return False
    fn.blocks = [b for b in fn.blocks if alive.get(b.label, False)]
    fn._block_map = {b.label: b for b in fn.blocks}
    applied.append(
        {
            "kind": "superblock_merge",
            "rule": "trampoline_threading_and_single_pred_superblock_merge",
            "superblock_merges": superblock_merges,
            "trampolines_threaded": trampolines_threaded,
            "trampoline_edges_redirected": trampoline_edges,
            "blocks_removed": superblock_merges + trampolines_threaded,
            "branches_removed": 0,
            "description": (
                f"threaded {trampolines_threaded} empty trampoline block(s) "
                f"({trampoline_edges} edge(s)) and inlined "
                f"{superblock_merges} single-predecessor superblock(s)"
            ),
        }
    )
    return True


def _rewrite_trampoline_and_superblock(
    fn: ClifFunction,
    applied: List[Dict[str, Any]],
    facts: Optional[ValueFacts] = None,
    cfg: Optional[Dict[str, Any]] = None,
) -> bool:
    return _rewrite_superblock_merge(fn, applied, facts=facts, cfg=cfg)


# ---------------------------------------------------------------------------
# Pass I (v3): Multi-param / multi-block loop-header tag versioning
# ---------------------------------------------------------------------------

def _try_version_loop_tag(
    fn: ClifFunction,
    facts: ValueFacts,
    cfg: Dict[str, Any],
    checks_by_block: Dict[str, CheckInfo],
    header_label: str,
    bedges: List[ClifEdge],
    applied: List[Dict[str, Any]],
) -> bool:
    bmap = fn.block_map
    hblk = bmap.get(header_label)
    if hblk is None or not hblk.params:
        return False
    loop_nodes = _loop_nodes_for_header(cfg, header_label)
    if len(loop_nodes) <= 1 or len(loop_nodes) > 25:
        return False
    loop_inst_count = sum(
        len(bmap[lab].code_insts) for lab in loop_nodes if lab in bmap
    )
    if loop_inst_count > 250:
        return False
    hi = cfg["idx"][header_label]
    labels = cfg["labels"]
    idx = cfg["idx"]
    tin = cfg["tin"]
    pre_edges = [
        e
        for e in cfg["preds_edges_idx"][hi]
        if labels[e.src_idx] not in loop_nodes and cfg["reachable"][e.src_idx]
    ]
    if not pre_edges:
        return False
    nparams = len(hblk.params)
    for e in pre_edges:
        if len(e.args) != nparams:
            return False
    if header_label == cfg["entry"]:
        return False

    block_maps: Dict[str, Dict[str, int]] = {}
    cur_map: Dict[str, int] = {pv: i for i, (pv, _ty) in enumerate(hblk.params)}
    block_maps[header_label] = dict(cur_map)
    chain_records: List[Dict[str, Any]] = []
    chain_order: List[str] = [header_label]
    cur = header_label
    seen_chain: Set[str] = {header_label}
    guard_source_blocks: List[str] = [header_label]

    while True:
        cblock = bmap.get(cur)
        if cblock is None:
            break
        ch = checks_by_block.get(cur)
        check_ok = False
        if ch is not None and ch.is_tag and ch.cc == "eq":
            false_blk = bmap.get(ch.false_label)
            false_is_cold = (false_blk is not None and false_blk.cold) or (
                ch.false_label not in loop_nodes
            )
            if false_is_cold:
                hidx = _find_header_param_index(ch.base, cur_map, facts)
                if hidx is not None and 0 <= hidx < nparams:
                    check_ok = True
        if check_ok:
            assert ch is not None
            term = cblock.terminator
            if term is None or term._op_base != "brif":
                return False
            cur_map = dict(cur_map)
            block_maps[cur] = dict(cur_map)
            chain_records.append(
                {
                    "block": cur,
                    "ch": ch,
                    "hidx": _find_header_param_index(ch.base, cur_map, facts),
                    "K": ch.const,
                }
            )
            if cur not in guard_source_blocks:
                guard_source_blocks.append(cur)
            fast_label, fast_args = _parse_block_spec(ch.true_spec)
            # Continue chain only through a unique-predecessor dominated tag-check.
            if (
                fast_label in loop_nodes
                and fast_label in checks_by_block
                and checks_by_block[fast_label].is_tag
                and checks_by_block[fast_label].cc == "eq"
                and fast_label not in seen_chain
                and fast_label != header_label
            ):
                ti = cfg["idx"].get(fast_label)
                preds = (
                    [
                        pe
                        for pe in cfg["preds_edges_idx"][ti]
                        if cfg["reachable"][pe.src_idx]
                    ]
                    if ti is not None
                    else []
                )
                if len(preds) == 1 and labels[preds[0].src_idx] == cur:
                    fb = bmap.get(fast_label)
                    if fb is not None and len(fb.params) == len(fast_args):
                        next_map = dict(cur_map)
                        for (pv, _ty), arg in zip(fb.params, fast_args):
                            h_arg = _find_header_param_index(arg, cur_map, facts)
                            if h_arg is not None:
                                next_map[pv] = h_arg
                        seen_chain.add(fast_label)
                        cur = fast_label
                        cur_map = next_map
                        chain_order.append(cur)
                        continue
            break
        else:
            # Allow a tag-check-free header that unconditionally jumps into the
            # first dominated tag-check block of the chain.
            if cur == header_label and not chain_records:
                term = cblock.terminator
                if term is not None and term._op_base == "jump":
                    nxt, nargs = _parse_block_spec(term.operands)
                    if (
                        nxt in loop_nodes
                        and nxt != header_label
                        and nxt in checks_by_block
                        and checks_by_block[nxt].is_tag
                        and checks_by_block[nxt].cc == "eq"
                    ):
                        ni = cfg["idx"].get(nxt)
                        preds = (
                            [
                                pe
                                for pe in cfg["preds_edges_idx"][ni]
                                if cfg["reachable"][pe.src_idx]
                            ]
                            if ni is not None
                            else []
                        )
                        nb = bmap.get(nxt)
                        if (
                            len(preds) == 1
                            and labels[preds[0].src_idx] == cur
                            and nb is not None
                            and len(nb.params) == len(nargs)
                        ):
                            next_map = dict(cur_map)
                            for (pv, _ty), arg in zip(nb.params, nargs):
                                h_arg = _find_header_param_index(arg, cur_map, facts)
                                if h_arg is not None:
                                    next_map[pv] = h_arg
                            block_maps[nxt] = dict(next_map)
                            cur = nxt
                            cur_map = next_map
                            guard_source_blocks.append(nxt)
                            continue
            break

    if not chain_records:
        return False

    # Every backedge into the header must preserve every checked tag invariant.
    for crec in chain_records:
        pi = crec["hidx"]
        K = crec["K"]
        if pi is None or not (0 <= pi < nparams):
            return False
        pv = hblk.params[pi][0]
        rpv = facts.resolve(pv)
        for be in bedges:
            if pi >= len(be.args):
                return False
            arg = be.args[pi].strip()
            rarg = facts.resolve(arg)
            preserved = rarg == rpv or arg == pv
            if not preserved:
                tag = _prove_known_tag_value(facts, cfg, arg)
                if tag is None or (tag & 0xFFFFFFFF) != (K & 0xFFFFFFFF):
                    return False

    # Backward-close check-chain instruction dependencies across chain source blocks.
    def_map: Dict[str, ClifInst] = {}
    inst_order: Dict[int, int] = {}
    ordered_chain_insts: List[ClifInst] = []
    order_counter = 0
    for lab in guard_source_blocks:
        lb = bmap.get(lab)
        if lb is None:
            continue
        for inst in lb.insts:
            if not inst.opcode:
                continue
            for r in inst.results:
                def_map[r] = inst
            inst_order[id(inst)] = order_counter
            order_counter += 1
    global_chain_ids: Set[int] = set()
    for crec in chain_records:
        ch = crec["ch"]
        ids_here: Set[int] = set()
        work = [ch.cond]
        while work:
            tok = work.pop()
            cands = [tok, facts.resolve(tok)]
            for cv in cands:
                inst = def_map.get(cv)
                if inst is None or id(inst) in ids_here:
                    continue
                if not _is_pure_instance(inst):
                    return False
                ids_here.add(id(inst))
                global_chain_ids.add(id(inst))
                for u in inst.uses_values():
                    work.append(u)
    chain_inst_by_id: Dict[int, ClifInst] = {}
    for lab in guard_source_blocks:
        lb = bmap.get(lab)
        if lb is None:
            continue
        for inst in lb.insts:
            if id(inst) in global_chain_ids:
                ordered_chain_insts.append(inst)
                chain_inst_by_id[id(inst)] = inst
    # Determine chain instructions safely droppable from the fast clone. Uses
    # in the check-branch condition (or dead false arm) vanish with the check;
    # uses in the true-arm block args or non-chain instructions do not.
    check_terms: Dict[int, Tuple[int, str, str]] = {}
    for crec in chain_records:
        cb = bmap.get(crec["block"])
        term = cb.terminator if cb is not None else None
        if term is not None:
            parts = _split_top_level(term.operands)
            if len(parts) >= 3:
                check_terms[id(term)] = (id(cb), parts[1].strip(), parts[2].strip())
    droppable_ids: Set[int] = set(global_chain_ids)
    changed_drop = True
    while changed_drop:
        changed_drop = False
        for oid in list(droppable_ids):
            inst = chain_inst_by_id.get(oid)
            if inst is None:
                droppable_ids.discard(oid)
                changed_drop = True
                continue
            keep = False
            for r in inst.results:
                for _ulab, _uii, uinst in facts.uses.get(r, []):
                    uid = id(uinst)
                    if uid in check_terms:
                        _cbid, tspec, _fspec = check_terms[uid]
                        if _VALUE_RE.search(tspec) and any(
                            re.search(rf"\b{re.escape(r)}\b", tspec)
                            for _ in (0,)
                        ):
                            keep = True
                            break
                        continue
                    if uid in global_chain_ids:
                        if uid not in droppable_ids:
                            keep = True
                            break
                        continue
                    keep = True
                    break
                if keep:
                    break
            if keep:
                droppable_ids.discard(oid)
                changed_drop = True

    # Loop-defined values & fast-reachable exit taint closure. Every outside
    # block reachable after the fast exits that directly touches a loop value
    # (or is a predecessor of such a block) must be cloned with the fast loop.
    loop_def_vals: Set[str] = set()
    for lab in loop_nodes:
        lb = bmap.get(lab)
        if lb is None:
            continue
        for pv, _ty in lb.params:
            loop_def_vals.add(pv)
        for inst in lb.insts:
            for r in inst.results:
                loop_def_vals.add(r)
    check_block_set = {crec["block"] for crec in chain_records}
    out_stack: List[str] = []
    for lab in loop_nodes:
        lb = bmap.get(lab)
        if lb is None:
            continue
        edges = _term_edges(lb)
        if lab in check_block_set:
            # Fast path follows only the matching true arm of each check.
            if edges:
                edges = [edges[0]]
        for e in edges:
            if e.dst in bmap and e.dst not in loop_nodes:
                out_stack.append(e.dst)
    fast_out: Set[str] = set()
    while out_stack:
        x = out_stack.pop()
        if x in fast_out or x in loop_nodes or x not in bmap:
            continue
        fast_out.add(x)
        for e in _term_edges(bmap[x]):
            if e.dst in loop_nodes:
                # Fast exit re-entering the loop would need SSA fixups.
                return False
            if e.dst not in fast_out and e.dst not in loop_nodes:
                out_stack.append(e.dst)
    tainted_set: Set[str] = set()
    tainted_list: List[str] = []
    for x in fast_out:
        xb = bmap.get(x)
        if xb is None:
            continue
        used = False
        for inst in xb.insts:
            if not inst.is_alias and not inst.opcode:
                continue
            for v in inst.uses_values():
                if v in loop_def_vals:
                    used = True
                    break
            if used:
                break
        if used:
            tainted_set.add(x)
            tainted_list.append(x)
    qi = 0
    while qi < len(tainted_list):
        xlab = tainted_list[qi]
        qi += 1
        xb = bmap.get(xlab)
        if xb is None:
            continue
        # Backward closure: outside predecessors reachable on the fast path.
        xi = idx.get(xlab)
        if xi is not None:
            for pe in cfg["preds_edges_idx"][xi]:
                plab = labels[pe.src_idx]
                if plab in fast_out and plab not in tainted_set:
                    tainted_set.add(plab)
                    tainted_list.append(plab)
        # Forward value closure through values defined in the tainted block.
        xvals = [pv for pv, _ty in xb.params] + [
            r for inst in xb.insts for r in inst.results
        ]
        for v in xvals:
            for ulab, _uii, _uinst in facts.uses.get(v, []):
                if ulab in fast_out and ulab not in tainted_set:
                    tainted_set.add(ulab)
                    tainted_list.append(ulab)
        if len(tainted_set) > 25:
            return False
    clone_region = [lab for lab in loop_nodes if lab in bmap] + [
        lab for lab in tainted_list if lab not in loop_nodes
    ]
    if len(clone_region) > 25:
        return False
    if (
        sum(len(bmap[lab].code_insts) for lab in clone_region if lab in bmap)
        > 250
    ):
        return False

    fresh = _FreshIds(max(facts.max_v, _max_value_id(fn)))
    gparams = [fresh.new() for _ in range(nparams)]
    guard_val_map: Dict[str, str] = {
        pv: gparams[i] for i, (pv, _ty) in enumerate(hblk.params)
    }
    guard_insts: List[ClifInst] = []
    # Clone chain instruction dependencies into the pre-header guard.
    for lab in guard_source_blocks:
        lb = bmap.get(lab)
        if lb is None:
            continue
        bmap_here = block_maps.get(lab)
        if bmap_here:
            for pv, _ty in lb.params:
                if pv in bmap_here:
                    guard_val_map[pv] = gparams[bmap_here[pv]]
        for inst in lb.insts:
            if id(inst) not in global_chain_ids:
                continue
            # Verify all operands are mapped or externally dominating.
            for u in inst.uses_values():
                if u in guard_val_map:
                    continue
                ru = facts.resolve(u)
                if ru in guard_val_map:
                    guard_val_map[u] = guard_val_map[ru]
                    continue
                db = facts.def_block.get(ru) or facts.def_block.get(u)
                if db is None or db in loop_nodes:
                    return False
                for pe in pre_edges:
                    if not _cfg_dominates(cfg, db, labels[pe.src_idx]):
                        return False
                guard_val_map[u] = u
            local_map = dict(guard_val_map)
            new_results = []
            for r in inst.results:
                nr = fresh.new()
                new_results.append(nr)
                local_map[r] = nr
            new_inst = _replace_inst_tokens(inst, local_map)
            guard_insts.append(new_inst)
            for r, nr in zip(inst.results, new_results):
                guard_val_map[r] = nr
    cond_tokens: List[str] = []
    for crec in chain_records:
        cond = crec["ch"].cond
        mapped = guard_val_map.get(cond)
        if mapped is None:
            mapped = guard_val_map.get(facts.resolve(cond))
        if mapped is None:
            return False
        cond_tokens.append(mapped)

    fblocks = _FreshBlockIds(fn)
    guard_labels = [fblocks.new() for _ in chain_records]
    clone_label_map: Dict[str, str] = {}
    for lab in clone_region:
        if lab in bmap:
            clone_label_map[lab] = fblocks.new()
    fast_H = clone_label_map[header_label]
    fast_val_map: Dict[str, str] = {}
    for lab in clone_region:
        lb = bmap.get(lab)
        if lb is None:
            continue
        for pv, _ty in lb.params:
            fast_val_map[pv] = fresh.new()
        for inst in lb.insts:
            for r in inst.results:
                fast_val_map[r] = fresh.new()

    gparams_spec = ", ".join(gparams)
    fast_arg_spec = f"{fast_H}({gparams_spec})" if gparams else fast_H
    fallback_spec = f"{header_label}({gparams_spec})" if gparams else header_label

    # Build chained guard blocks (all pure tag checks hoisted before fast loop).
    guard_blocks: List[ClifBlock] = []
    for k, glabel in enumerate(guard_labels):
        true_spec = (
            f"{guard_labels[k + 1]}" if k + 1 < len(guard_labels) else fast_arg_spec
        )
        br = ClifInst.parse(f"brif {cond_tokens[k]}, {true_spec}, {fallback_spec}")
        if k == 0:
            if gparams:
                hdr = f"{glabel}(" + ", ".join(
                    f"{gparams[i]}: {hblk.params[i][1]}" for i in range(nparams)
                ) + "):"
            else:
                hdr = f"{glabel}:"
            ginsts = list(guard_insts) + [br]
            gparams_list = [(gparams[i], hblk.params[i][1]) for i in range(nparams)]
        else:
            hdr = f"{glabel}:"
            ginsts = [br]
            gparams_list = []
        guard_blocks.append(
            ClifBlock(
                label=glabel,
                params=gparams_list,
                cold=False,
                header_raw=hdr,
                insts=ginsts,
            )
        )

    # Build fast cloned loop (+ tainted fast exit blocks) in dominator order so
    # every cloned value definition precedes its textual uses.
    crec_by_block = {crec["block"]: crec for crec in chain_records}
    clone_blocks: List[ClifBlock] = []
    order_pos = {b.label: i for i, b in enumerate(fn.blocks)}
    ordered_clone_region = sorted(
        clone_region,
        key=lambda lab: (
            tin[idx[lab]]
            if idx.get(lab) is not None and tin[idx[lab]] != -1
            else (1 << 30) + order_pos.get(lab, 1 << 20)
        ),
    )
    for old_lab in ordered_clone_region:
        ob = bmap.get(old_lab)
        if ob is None:
            continue
        new_lab = clone_label_map[old_lab]
        new_params = [(fast_val_map[pv], ty) for pv, ty in ob.params]
        if new_params:
            hdr = f"{new_lab}(" + ", ".join(
                f"{pv}: {ty}" for pv, ty in new_params
            ) + "):"
        else:
            hdr = f"{new_lab}:"
        term = ob.terminator
        new_insts: List[ClifInst] = []
        for inst in ob.insts:
            if inst is term:
                continue
            if not inst.opcode:
                continue
            if id(inst) in droppable_ids:
                continue
            new_insts.append(_replace_inst_tokens(inst, fast_val_map, clone_label_map))
        if term is not None:
            crec = crec_by_block.get(old_lab)
            if crec is not None:
                ch = crec["ch"]
                tlab, targs = _parse_block_spec(ch.true_spec)
                mapped_lab = clone_label_map.get(tlab, tlab)
                mapped_args = [_replace_value_tokens_str(a, fast_val_map) for a in targs]
                if mapped_args:
                    new_insts.append(
                        ClifInst.parse(f"jump {mapped_lab}(" + ", ".join(mapped_args) + ")")
                    )
                else:
                    new_insts.append(ClifInst.parse(f"jump {mapped_lab}"))
            else:
                new_insts.append(
                    _replace_inst_tokens(term, fast_val_map, clone_label_map)
                )
        clone_blocks.append(
            ClifBlock(
                label=new_lab,
                params=new_params,
                cold=False,
                header_raw=hdr,
                insts=new_insts,
            )
        )

    # Retarget non-backedge (pre-header) edges into H to the new guard block.
    pre_src_labels = {labels[e.src_idx] for e in pre_edges}
    for src_lab in pre_src_labels:
        sb = bmap.get(src_lab)
        if sb is None:
            continue
        term = sb.terminator
        if term is None or term._op_base not in ("jump", "brif"):
            return False
        for idx_i in range(len(sb.insts) - 1, -1, -1):
            if sb.insts[idx_i] is term:
                sb.insts[idx_i] = _replace_inst_tokens(
                    term, None, {header_label: guard_labels[0]}
                )
                sb.invalidate()
                break

    # Insert guards in textual position before the original header so values
    # they define dominate (and textually precede) the original fallback loop.
    h_pos = next(
        (i for i, b in enumerate(fn.blocks) if b.label == header_label),
        len(fn.blocks),
    )
    fn.blocks[h_pos:h_pos] = guard_blocks
    fn.blocks.extend(clone_blocks)
    fn._block_map = {b.label: b for b in fn.blocks}
    applied.append(
        {
            "kind": "loop_tag_versioning",
            "rule": "multi_param_loop_header_tag_versioning",
            "block": header_label,
            "header": header_label,
            "fast_header": fast_H,
            "guard_blocks": guard_labels,
            "checks": [
                {
                    "block": crec["block"],
                    "check": crec["ch"].key_str(),
                    "param_index": crec["hidx"],
                    "tag": crec["K"],
                }
                for crec in chain_records
            ],
            "tag_checks_hoisted": len(chain_records),
            "branches_removed": 0,
            "loop_blocks": len(loop_nodes),
            "cloned_blocks": len(clone_region),
            "cloned_exit_blocks": sorted(tainted_set),
            "loop_versions": 1,
            "description": (
                f"versioned loop header {header_label} for "
                f"{len(chain_records)} invariant tag check(s); guard "
                f"{guard_labels[0]} -> fast loop {fast_H} (fallback "
                f"{header_label})"
            ),
        }
    )
    return True


def _rewrite_loop_tag_versioning(
    fn: ClifFunction,
    applied: List[Dict[str, Any]],
    facts: Optional[ValueFacts] = None,
    cfg: Optional[Dict[str, Any]] = None,
    checks: Optional[List[CheckInfo]] = None,
) -> bool:
    if facts is None:
        facts = ValueFacts(fn)
    if cfg is None:
        cfg = _build_cfg(fn)
    if checks is None:
        checks = _extract_checks(fn, facts)
    if not checks:
        return False
    checks_by_block = {c.block: c for c in checks}
    for blk in list(fn.blocks):
        h = blk.label
        if h in fn._versioned_headers:
            continue
        bedges = _cfg_backedges_into(cfg, h)
        if not bedges:
            continue
        if _try_version_loop_tag(
            fn, facts, cfg, checks_by_block, h, bedges, applied
        ):
            fn._versioned_headers.add(h)
            return True
    return False


# ---------------------------------------------------------------------------
# Pass O: Linux eBPF tnum (tristate known bits) + coupled interval domain
# ---------------------------------------------------------------------------

_TNUM_U64 = (1 << 64) - 1
_TNUM_U32 = (1 << 32) - 1
_TNUM_SIGN64 = 1 << 63
_TNUM_MIN_S64 = -(1 << 63)
_TNUM_MAX_S64 = (1 << 63) - 1


class Tnum:
    """Tristate known-bits domain: bit i known-0 (val 0,mask 0), known-1
    (val 1,mask 0), or unknown (val 0,mask 1) with invariant `(value & mask)==0`.
    """

    __slots__ = ("value", "mask")

    def __init__(self, value: int, mask: int) -> None:
        m = mask & _TNUM_U64
        self.mask = m
        self.value = value & _TNUM_U64 & ~m & _TNUM_U64

    @staticmethod
    def const(c: int) -> "Tnum":
        return Tnum(c & _TNUM_U64, 0)

    @staticmethod
    def full() -> "Tnum":
        return Tnum(0, _TNUM_U64)

    @property
    def is_const(self) -> bool:
        return self.mask == 0

    def contains(self, concrete: int) -> bool:
        c = concrete & _TNUM_U64
        return (c & (~self.mask & _TNUM_U64)) == self.value

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Tnum):
            return NotImplemented
        return self.value == other.value and self.mask == other.mask

    def __hash__(self) -> int:
        return hash((self.value, self.mask))

    def __repr__(self) -> str:
        return f"Tnum(value=0x{self.value:x}, mask=0x{self.mask:x})"


def tnum_const(c: int) -> Tnum:
    return Tnum(c & _TNUM_U64, 0)


def tnum_and(a: Tnum, b: Tnum) -> Tnum:
    alpha = (a.value | a.mask) & _TNUM_U64
    beta = (b.value | b.mask) & _TNUM_U64
    v = a.value & b.value
    return Tnum(v, alpha & beta & ~v & _TNUM_U64)


def tnum_or(a: Tnum, b: Tnum) -> Tnum:
    # Dual of tnum_and: known-1 if either known-1; unknown iff not known-1
    # and at least one operand bit is unknown.
    v = (a.value | b.value) & _TNUM_U64
    return Tnum(v, (a.mask | b.mask) & ~v & _TNUM_U64)


def tnum_xor(a: Tnum, b: Tnum) -> Tnum:
    mu = (a.mask | b.mask) & _TNUM_U64
    v = (a.value ^ b.value) & _TNUM_U64
    return Tnum(v & ~mu, mu)


def tnum_add(a: Tnum, b: Tnum) -> Tnum:
    """Exact eBPF carry-propagating tnum addition (64-bit wrapping)."""
    sm = (a.mask + b.mask) & _TNUM_U64
    sv = (a.value + b.value) & _TNUM_U64
    sigma = (sm + sv) & _TNUM_U64
    chi = (sigma ^ sv) & _TNUM_U64
    mu = (chi | a.mask | b.mask) & _TNUM_U64
    return Tnum(sv & ~mu, mu)


def tnum_sub(a: Tnum, b: Tnum) -> Tnum:
    """Exact eBPF borrow-propagating tnum subtraction (64-bit wrapping)."""
    dv = (a.value - b.value) & _TNUM_U64
    alpha = (dv + a.mask) & _TNUM_U64
    beta = (dv - b.mask) & _TNUM_U64
    chi = (alpha ^ beta) & _TNUM_U64
    mu = (chi | a.mask | b.mask) & _TNUM_U64
    return Tnum(dv & ~mu, mu)


def tnum_lshift(a: Tnum, k: int) -> Tnum:
    if k < 0 or k > 63:
        return Tnum(0, _TNUM_U64)
    if k == 0:
        return Tnum(a.value, a.mask)
    return Tnum((a.value << k) & _TNUM_U64, (a.mask << k) & _TNUM_U64)


def tnum_rshift(a: Tnum, k: int) -> Tnum:
    if k < 0 or k > 63:
        return Tnum(0, _TNUM_U64)
    if k == 0:
        return Tnum(a.value, a.mask)
    return Tnum(a.value >> k, a.mask >> k)


def tnum_arshift(a: Tnum, k: int) -> Tnum:
    if k < 0 or k > 63:
        return Tnum(0, _TNUM_U64)
    if k == 0:
        return Tnum(a.value, a.mask)
    if (a.mask & _TNUM_SIGN64) == 0:
        # Sign bit known: shift in copies of the known sign bit.
        if a.value & _TNUM_SIGN64:
            sign_fill = (_TNUM_U64 << (64 - k)) & _TNUM_U64
            val = (a.value >> k) | sign_fill
        else:
            val = a.value >> k
        return Tnum(val, a.mask >> k)
    # Sign unknown: top k bits become unknown copies of the sign bit.
    top = ((_TNUM_U64 >> (64 - k)) << (64 - k)) & _TNUM_U64
    return Tnum(a.value >> k, (a.mask >> k) | top)


def tnum_reduce_32(a: Tnum) -> Tnum:
    return Tnum(a.value & _TNUM_U32, a.mask & _TNUM_U32)


def tnum_uextend_32(a: Tnum) -> Tnum:
    return Tnum(a.value & _TNUM_U32, a.mask & _TNUM_U32)


def tnum_sextend_32(a: Tnum) -> Tnum:
    lo_v = a.value & _TNUM_U32
    lo_m = a.mask & _TNUM_U32
    sign_bit = 1 << 31
    if lo_m & sign_bit:
        return Tnum(lo_v, lo_m | (_TNUM_U32 << 32))
    if lo_v & sign_bit:
        return Tnum(lo_v | (_TNUM_U32 << 32), lo_m)
    return Tnum(lo_v, lo_m)


def tnum_join(a: Tnum, b: Tnum) -> Tnum:
    mu = (a.mask | b.mask | (a.value ^ b.value)) & _TNUM_U64
    val = (a.value & b.value & ~mu) & _TNUM_U64
    return Tnum(val, mu)


def tnum_meet(a: Tnum, b: Tnum) -> Optional[Tnum]:
    conflict = ((a.value ^ b.value) & ~(a.mask | b.mask)) & _TNUM_U64
    if conflict:
        return None
    mask = (a.mask & b.mask) & _TNUM_U64
    val = ((a.value | b.value) & ~mask) & _TNUM_U64
    return Tnum(val, mask)


def tnum_to_unsigned_range(t: Tnum) -> Tuple[int, int]:
    umin = t.value & _TNUM_U64
    umax = (t.value | t.mask) & _TNUM_U64
    return umin, umax


def tnum_to_signed_range(t: Tnum) -> Tuple[int, int]:
    umin, umax = tnum_to_unsigned_range(t)
    if t.mask & _TNUM_SIGN64:
        return (_TNUM_MIN_S64, _TNUM_MAX_S64)
    if t.value & _TNUM_SIGN64:
        return (umin - (1 << 64), umax - (1 << 64))
    return (umin, umax)


def unsigned_range_to_signed_hull(ulo: int, uhi: int) -> Tuple[int, int]:
    """Sound signed-64 interval hull of unsigned [ulo, uhi] subset [0, 2^64-1]."""
    ulo &= _TNUM_U64
    uhi &= _TNUM_U64
    if ulo > uhi:
        return _FULL64
    if ulo == 0 and uhi == _TNUM_U64:
        return _FULL64
    if uhi <= _TNUM_MAX_S64:
        return (ulo, uhi)
    if ulo >= _TNUM_SIGN64:
        return (ulo - (1 << 64), uhi - (1 << 64))
    return _FULL64


def range_to_tnum(lo: int, hi: Optional[int] = None) -> Tnum:
    """Sound Range -> tnum reduction (signed 64 interval)."""
    if hi is None:
        if isinstance(lo, tuple):
            lo, hi = lo
        else:
            raise TypeError("range_to_tnum expects (lo, hi)")
    if lo > hi:
        return Tnum(0, _TNUM_U64)
    if lo == hi:
        return Tnum.const(lo & _TNUM_U64)
    if 0 <= lo and hi <= _TNUM_MAX_S64:
        bits = hi.bit_length()
        mask = ((1 << bits) - 1) if bits < 64 else _TNUM_U64
        return Tnum(0, mask)
    if hi < 0 and lo >= _TNUM_MIN_S64:
        # All values negative => sign bit known 1, lower 63 bits unknown.
        return Tnum(_TNUM_SIGN64, (1 << 63) - 1)
    return Tnum(0, _TNUM_U64)


def unsigned_range_to_tnum(ulo: int, uhi: int) -> Tnum:
    ulo &= _TNUM_U64
    uhi &= _TNUM_U64
    if ulo > uhi:
        return Tnum(0, _TNUM_U64)
    if ulo == uhi:
        return Tnum.const(ulo)
    bits = uhi.bit_length()
    mask = ((1 << bits) - 1) if bits < 64 else _TNUM_U64
    return Tnum(0, mask)


# Internal coupled domain = (Tnum, signed_lo, signed_hi) quantized to 64-bit.
TnumDom = Tuple[Tnum, int, int]


def _dom_top() -> TnumDom:
    return (Tnum(0, _TNUM_U64), _TNUM_MIN_S64, _TNUM_MAX_S64)


def _dom_const_pattern(pattern: int, bits: int = 64) -> TnumDom:
    if bits < 64:
        pattern &= (1 << bits) - 1
        return (Tnum.const(pattern), pattern, pattern)
    pattern &= _TNUM_U64
    s = _to_signed64(pattern)
    return (Tnum.const(pattern), s, s)


def _dom_from_tnum(t: Tnum) -> TnumDom:
    lo, hi = tnum_to_signed_range(t)
    return (t, lo, hi)


def _dom_normalize(t: Tnum, lo: int, hi: int) -> Optional[TnumDom]:
    if lo < _TNUM_MIN_S64:
        lo = _TNUM_MIN_S64
    if hi > _TNUM_MAX_S64:
        hi = _TNUM_MAX_S64
    if lo > hi:
        return None
    # tnum -> Range meet
    s_lo, s_hi = tnum_to_signed_range(t)
    lo = max(lo, s_lo)
    hi = min(hi, s_hi)
    if lo > hi:
        return None
    # Range -> tnum meet
    t2 = tnum_meet(t, range_to_tnum(lo, hi))
    if t2 is None:
        return None
    s2_lo, s2_hi = tnum_to_signed_range(t2)
    lo = max(lo, s2_lo)
    hi = min(hi, s2_hi)
    if lo > hi:
        return None
    return (t2, lo, hi)


def _dom_meet(a: TnumDom, b: TnumDom) -> Optional[TnumDom]:
    t = tnum_meet(a[0], b[0])
    if t is None:
        return None
    lo = max(a[1], b[1])
    hi = min(a[2], b[2])
    if lo > hi:
        return None
    return _dom_normalize(t, lo, hi)


def _dom_join(a: TnumDom, b: TnumDom) -> TnumDom:
    t = tnum_join(a[0], b[0])
    lo = min(a[1], b[1])
    hi = max(a[2], b[2])
    d = _dom_normalize(t, lo, hi)
    if d is None:
        return _dom_top()
    return d


def _dom_restrict_range(a: TnumDom, lo: int, hi: int) -> Optional[TnumDom]:
    lo = max(a[1], lo)
    hi = min(a[2], hi)
    if lo > hi:
        return None
    return _dom_normalize(a[0], lo, hi)


def _tnum_width(t: Tnum, bits: int) -> Tnum:
    if bits >= 64:
        return t
    m = (1 << bits) - 1
    return Tnum(t.value & m, t.mask & m)


def _signed_width(x: int, bits: int) -> int:
    m = (1 << bits) - 1
    x &= m
    if x & (1 << (bits - 1)):
        return x - (1 << bits)
    return x


def _tnum_signed_range_bits(t: Tnum, bits: int) -> Tuple[int, int]:
    t = _tnum_width(t, bits)
    umin = t.value
    umax = (t.value | t.mask) & ((1 << bits) - 1)
    sign = 1 << (bits - 1)
    if t.mask & sign:
        return (-(1 << (bits - 1)), (1 << (bits - 1)) - 1)
    if t.value & sign:
        return (umin - (1 << bits), umax - (1 << bits))
    return (umin, umax)


def _tnum_unsigned_range_bits(t: Tnum, bits: int) -> Tuple[int, int]:
    t = _tnum_width(t, bits)
    m = (1 << bits) - 1
    return (t.value & m, (t.value | t.mask) & m)


def _dom_unsigned_range_bits(dom: TnumDom, bits: int) -> Tuple[int, int]:
    t_lo, t_hi = _tnum_unsigned_range_bits(dom[0], bits)
    if bits == 64:
        lo, hi = dom[1], dom[2]
        if lo >= 0:
            r_lo, r_hi = lo, hi
        elif hi < 0:
            r_lo, r_hi = lo + (1 << 64), hi + (1 << 64)
        else:
            r_lo, r_hi = 0, _TNUM_U64
        return max(t_lo, r_lo), min(t_hi, r_hi)
    return t_lo, t_hi


def _dom_signed_range_bits(dom: TnumDom, bits: int) -> Tuple[int, int]:
    if bits == 64:
        return dom[1], dom[2]
    return _tnum_signed_range_bits(dom[0], bits)


_NEGATE_CC = {
    "eq": "ne",
    "ne": "eq",
    "slt": "sge",
    "sle": "sgt",
    "sgt": "sle",
    "sge": "slt",
    "ult": "uge",
    "ule": "ugt",
    "ugt": "ule",
    "uge": "ult",
}
_SWAP_CC = {
    "eq": "eq",
    "ne": "ne",
    "slt": "sgt",
    "sle": "sge",
    "sgt": "slt",
    "sge": "sle",
    "ult": "ugt",
    "ule": "uge",
    "ugt": "ult",
    "uge": "ule",
}


def _cmp_arm_signed_range(cc: str, c: int) -> Tuple[Optional[Tuple[int, int]], Optional[Tuple[int, int]]]:
    """(true_arm, false_arm) signed intervals for `x <cc> c`."""
    if cc == "slt":
        return (
            (_TNUM_MIN_S64, c - 1) if c > _TNUM_MIN_S64 else None,
            (c, _TNUM_MAX_S64),
        )
    if cc == "sle":
        return (
            (_TNUM_MIN_S64, c),
            (c + 1, _TNUM_MAX_S64) if c < _TNUM_MAX_S64 else None,
        )
    if cc == "sgt":
        return (
            (c + 1, _TNUM_MAX_S64) if c < _TNUM_MAX_S64 else None,
            (_TNUM_MIN_S64, c),
        )
    if cc == "sge":
        return (
            (c, _TNUM_MAX_S64),
            (_TNUM_MIN_S64, c - 1) if c > _TNUM_MIN_S64 else None,
        )
    if cc == "eq":
        return ((c, c), None)
    if cc == "ne":
        return (None, (c, c))
    return (None, None)


def _cmp_arm_unsigned_range(
    cc: str, c: int
) -> Tuple[Optional[Tuple[int, int]], Optional[Tuple[int, int]]]:
    c &= _TNUM_U64
    if cc == "ult":
        return ((0, c - 1) if c > 0 else None, (c, _TNUM_U64))
    if cc == "ule":
        return ((0, c), (c + 1, _TNUM_U64) if c < _TNUM_U64 else None)
    if cc == "ugt":
        return ((c + 1, _TNUM_U64) if c < _TNUM_U64 else None, (0, c))
    if cc == "uge":
        return ((c, _TNUM_U64), (0, c - 1) if c > 0 else None)
    if cc == "eq":
        return ((c, c), None)
    if cc == "ne":
        return (None, (c, c))
    return (None, None)


def tnum_prove_cmp(
    da: TnumDom, db: TnumDom, cc: str, bits: int = 64
) -> Optional[bool]:
    """Return True/False if tnum+range prove `a <cc> b` for ALL values, else None."""
    ta = _tnum_width(da[0], bits)
    tb = _tnum_width(db[0], bits)
    wmask = (1 << bits) - 1 if bits < 64 else _TNUM_U64
    if cc in ("eq", "ne"):
        fixed_conflict = ((ta.value ^ tb.value) & ~(ta.mask | tb.mask) & wmask) != 0
        must_equal = (
            (ta.mask & wmask) == 0
            and (tb.mask & wmask) == 0
            and (ta.value & wmask) == (tb.value & wmask)
        )
        if not fixed_conflict:
            # Ranges can also prove inequality.
            if bits == 64:
                if da[2] < db[1] or db[2] < da[1]:
                    fixed_conflict = True
            else:
                a_lo, a_hi = _tnum_signed_range_bits(ta, bits)
                b_lo, b_hi = _tnum_signed_range_bits(tb, bits)
                if a_hi < b_lo or b_hi < a_lo:
                    fixed_conflict = True
        if must_equal:
            res = True
        elif fixed_conflict:
            res = False
        else:
            return None
        return res if cc == "eq" else (not res)
    if cc in ("slt", "sle", "sgt", "sge"):
        a_lo, a_hi = _dom_signed_range_bits(da, bits)
        b_lo, b_hi = _dom_signed_range_bits(db, bits)
        if a_hi < b_lo:
            return True if cc in ("slt", "sle") else False
        if a_lo > b_hi:
            return False if cc in ("slt", "sle") else True
        if cc == "slt":
            if a_hi < b_lo:
                return True
            if a_lo >= b_hi:
                return False
        elif cc == "sle":
            if a_hi <= b_lo:
                return True
            if a_lo > b_hi:
                return False
        elif cc == "sgt":
            if a_lo > b_hi:
                return True
            if a_hi <= b_lo:
                return False
        elif cc == "sge":
            if a_lo >= b_hi:
                return True
            if a_hi < b_lo:
                return False
        return None
    if cc in ("ult", "ule", "ugt", "uge"):
        a_lo, a_hi = _dom_unsigned_range_bits(da, bits)
        b_lo, b_hi = _dom_unsigned_range_bits(db, bits)
        if a_lo > a_hi or b_lo > b_hi:
            return None
        if cc == "ult":
            if a_hi < b_lo:
                return True
            if a_lo >= b_hi:
                return False
        elif cc == "ule":
            if a_hi <= b_lo:
                return True
            if a_lo > b_hi:
                return False
        elif cc == "ugt":
            if a_lo > b_hi:
                return True
            if a_hi <= b_lo:
                return False
        elif cc == "uge":
            if a_lo >= b_hi:
                return True
            if a_hi < b_lo:
                return False
        return None
    return None


def _dom_apply_cmp(
    dom: TnumDom, cc: str, c_pattern: int, bits: int = 64
) -> Optional[TnumDom]:
    wmask = (1 << bits) - 1 if bits < 64 else _TNUM_U64
    c = c_pattern & wmask
    if cc == "eq":
        dc = _dom_const_pattern(c, bits)
        return _dom_meet(dom, dc)
    if cc == "ne":
        # If domain already exactly this constant, ne is unreachable.
        if bits == 64:
            exact = dom[0].mask == 0 and (dom[0].value & _TNUM_U64) == c
        else:
            exact = (
                dom[0].mask == 0
                and dom[0].value == c
                and not (dom[0].value & ~wmask & _TNUM_U64)
            )
        if exact:
            return None
        if bits == 64:
            cs = _to_signed64(c)
            if dom[1] == cs and dom[2] > cs and dom[1] < dom[2]:
                return _dom_restrict_range(dom, cs + 1, dom[2])
            if dom[2] == cs and dom[1] < cs:
                return _dom_restrict_range(dom, dom[1], cs - 1)
        return dom
    if bits != 64:
        # Width-32 ordering: constrain via width-aware bounds converted to
        # signed-64 storage interval when unambiguous.
        if cc in ("slt", "sle", "sgt", "sge"):
            cs = _signed_width(c, bits)
            true_iv, false_iv = _cmp_arm_signed_range(cc, cs)
        else:
            true_iv, false_iv = _cmp_arm_unsigned_range(cc, c)
        # For bits<64 we only apply the arm when it stays within positive
        # storage range [0, 2^bits - 1]; conservatively skip otherwise.
        if dom[0].mask & ~wmask:
            return dom
        if cc in ("ult", "ule", "ugt", "uge"):
            ulo_hi = true_iv
            if ulo_hi is not None and 0 <= ulo_hi[0] <= ulo_hi[1] <= wmask:
                d2 = _dom_restrict_range(dom, ulo_hi[0], ulo_hi[1])
                return d2
        return dom
    # bits == 64
    if cc in ("slt", "sle", "sgt", "sge"):
        cs = _to_signed64(c)
        true_iv, false_iv = _cmp_arm_signed_range(cc, cs)
    else:
        ut, uf = _cmp_arm_unsigned_range(cc, c)
        true_iv = unsigned_range_to_signed_hull(*ut) if ut is not None else None
        false_iv = unsigned_range_to_signed_hull(*uf) if uf is not None else None
    # Need both arms? _dom_apply_cmp is called with already-oriented edge cc
    # (true-arm condition). So only true arm is needed.
    if cc in ("slt", "sle", "sgt", "sge"):
        arm = _cmp_arm_signed_range(cc, _to_signed64(c))[0]
    elif cc in ("ult", "ule", "ugt", "uge"):
        ut = _cmp_arm_unsigned_range(cc, c)[0]
        arm = unsigned_range_to_signed_hull(*ut) if ut is not None else None
    else:
        arm = None
    if arm is None:
        return dom
    return _dom_restrict_range(dom, arm[0], arm[1])


def _dom_apply_band(
    dom: TnumDom, mask: int, value: int, bits: int = 64
) -> Optional[TnumDom]:
    """Refine `x` given `(x & mask) == value` on an edge."""
    wmask = (1 << bits) - 1 if bits < 64 else _TNUM_U64
    M = mask & wmask
    K = value & wmask
    if K & (~M & wmask):
        return None  # impossible: x&M has zero bits outside M
    t = _tnum_width(dom[0], bits)
    # Check known fixed bits in M do not conflict.
    fixed = ~t.mask & M & wmask
    if ((t.value ^ K) & fixed) != 0:
        return None
    new_val = ((t.value & ~M) | (K & M)) & _TNUM_U64
    new_mask = (t.mask & ~M & wmask) | (t.mask & ~wmask & _TNUM_U64)
    nt = Tnum(new_val, new_mask)
    d = _dom_normalize(nt, dom[1], dom[2])
    return d


def _value_type_bits(tok: str, facts: ValueFacts, memo: Dict[str, int]) -> int:
    """Infer 32/64 width of a value token; returns 0 for unsupported widths."""
    t = tok.strip()
    if not t:
        return 0
    if not _VALUE_RE.fullmatch(t):
        return 0
    rv = facts.resolve(t)
    cached = memo.get(rv)
    if cached is not None:
        return cached
    bits = 64
    ty = facts.param_types.get(rv)
    if ty:
        if ty == "i64":
            bits = 64
        elif ty == "i32":
            bits = 32
        elif ty in ("i8", "i16", "b1"):
            bits = 0
        else:
            bits = 0
    else:
        prod = facts.producer.get(rv)
        if prod is not None:
            op = prod.opcode
            if prod._op_base == "icmp":
                bits = 8
            elif op in ("sadd_overflow", "uadd_overflow", "ssub_overflow", "usub_overflow", "smul_overflow", "umul_overflow"):
                bits = 64
            elif "." in op:
                suf = op.rsplit(".", 1)[1]
                if suf == "i64":
                    bits = 64
                elif suf == "i32":
                    bits = 32
                elif suf in ("i8", "i16", "b1"):
                    bits = 0
                elif suf in ("f32", "f64") or suf.startswith("v"):
                    bits = 0
                else:
                    bits = 64 if not suf else 0
            elif prod._op_base == "select":
                parts = _split_top_level(prod.operands)
                bits = 64
                if len(parts) >= 3:
                    tarm = parts[1].strip()
                    if _VALUE_RE.fullmatch(tarm):
                        memo[rv] = 64  # cycle guard
                        ub = _value_type_bits(tarm, facts, memo)
                        if ub:
                            bits = ub
            elif prod._op_base == "ireduce":
                bits = 32
            elif prod._op_base in ("uextend", "sextend"):
                bits = 64
            elif prod._op_base in ("load", "uload32", "uload16", "uload8", "sload32", "sload16", "sload8"):
                bits = 64
            else:
                # unsuffixed: infer from first value operand
                memo[rv] = 64  # cycle guard default
                bits = 64
                for u in prod.uses_values():
                    if _VALUE_RE.fullmatch(u):
                        ub = _value_type_bits(u, facts, memo)
                        if ub:
                            bits = ub
                        break
    memo[rv] = bits
    return bits


def _inst_result_bits(
    inst: ClifInst, facts: ValueFacts, memo: Dict[str, int]
) -> int:
    if inst._op_base == "icmp":
        return 8
    op = inst.opcode
    if inst._op_base in (
        "sadd_overflow",
        "uadd_overflow",
        "ssub_overflow",
        "usub_overflow",
        "smul_overflow",
        "umul_overflow",
    ):
        return 64 if (op == inst._op_base or op.endswith(".i64")) else (
            32 if op.endswith(".i32") else 0
        )
    if "." in op:
        suf = op.rsplit(".", 1)[1]
        if suf == "i64":
            return 64
        if suf == "i32":
            return 32
        if suf in ("i8", "i16", "b1"):
            return 0
        if suf in ("f32", "f64") or suf.startswith("v"):
            return 0
        return 64 if not suf else 0
    if inst._op_base == "select":
        # Result type comes from the value arms, NOT the i8/i1 condition.
        parts = _split_top_level(inst.operands)
        for tok in (parts[1:2] if len(parts) >= 3 else []):
            t = tok.strip()
            if _VALUE_RE.fullmatch(t):
                b = _value_type_bits(t, facts, memo)
                return b if b else 0
        return 64
    if inst._op_base == "ireduce":
        return 32
    if inst._op_base in ("uextend", "sextend"):
        return 64
    for u in inst.uses_values():
        if _VALUE_RE.fullmatch(u):
            b = _value_type_bits(u, facts, memo)
            return b if b else 0
    return 64


def _tnum_transfer_inst(
    inst: ClifInst,
    lookup: Any,
    facts: ValueFacts,
    bits_memo: Dict[str, int],
    const_of: Any,
) -> List[Tuple[str, TnumDom]]:
    """Transfer a single pure value instruction; returns (result, domain) list."""
    res = inst.results
    if not res:
        return []
    bits = _inst_result_bits(inst, facts, bits_memo)
    if bits == 0:
        return [(r, _dom_top()) for r in res]
    opb = inst._op_base
    top = _dom_top()
    if opb == "iconst":
        imm = _parse_int_imm(inst.operands)
        if imm is None:
            return [(r, top) for r in res]
        return [(res[0], _dom_const_pattern(imm, bits))] + [
            (r, top) for r in res[1:]
        ]
    if opb == "alias" or inst.is_alias:
        return [(r, top) for r in res]
    if opb == "icmp":
        parsed = _parse_icmp(inst)
        if parsed is None:
            return [(r, _dom_top_bool()) for r in res[:1]] + [
                (r, top) for r in res[1:]
            ]
        cc, a, b = parsed
        cbits = _value_type_bits(a, facts, bits_memo) or _value_type_bits(
            b, facts, bits_memo
        )
        if cbits in (32, 64):
            da = lookup(a)
            db = lookup(b)
            val = tnum_prove_cmp(da, db, cc, cbits)
            if val is True:
                d: TnumDom = (Tnum.const(1), 1, 1)
            elif val is False:
                d = (Tnum.const(0), 0, 0)
            else:
                d = _dom_top_bool()
        else:
            d = _dom_top_bool()
        return [(res[0], d)] + [(r, top) for r in res[1:]]
    if opb in ("band", "bor", "bxor", "iadd", "isub", "imul", "ishl", "ushr", "sshr"):
        parts = _split_top_level(inst.operands)
        if len(parts) != 2:
            return [(r, top) for r in res]
        a_tok, b_tok = parts[0].strip(), parts[1].strip()
        da = lookup(a_tok)
        db = lookup(b_tok)
        ta = _tnum_width(da[0], bits if bits < 64 else _value_type_bits(a_tok, facts, bits_memo) or bits)
        tb = _tnum_width(db[0], bits if bits < 64 else _value_type_bits(b_tok, facts, bits_memo) or bits)
        if bits < 64:
            ta = _tnum_width(da[0], bits)
            tb = _tnum_width(db[0], bits)
        op_width = bits
        if opb == "band":
            t = tnum_and(ta, tb)
        elif opb == "bor":
            t = tnum_or(ta, tb)
        elif opb == "bxor":
            t = tnum_xor(ta, tb)
        elif opb == "iadd":
            t = tnum_add(ta, tb)
        elif opb == "isub":
            t = tnum_sub(ta, tb)
        elif opb == "imul":
            ca = const_of(a_tok)
            cb = const_of(b_tok)
            if ca == 0 or cb == 0:
                t = tnum_const(0)
            elif ca is not None and (ca & _TNUM_U64) != 0 and (
                (ca & _TNUM_U64) & ((ca & _TNUM_U64) - 1)
            ) == 0:
                k = (ca & _TNUM_U64).bit_length() - 1
                t = tnum_lshift(tb, k) if k < 64 else Tnum(0, _TNUM_U64)
            elif cb is not None and (cb & _TNUM_U64) != 0 and (
                (cb & _TNUM_U64) & ((cb & _TNUM_U64) - 1)
            ) == 0:
                k = (cb & _TNUM_U64).bit_length() - 1
                t = tnum_lshift(ta, k) if k < 64 else Tnum(0, _TNUM_U64)
            else:
                t = Tnum(0, _TNUM_U64)
        elif opb in ("ishl", "ushr", "sshr"):
            kb = const_of(b_tok)
            k = kb & 63 if kb is not None else -1
            if kb is None or kb < 0 or kb >= bits:
                # Unknown/out-of-range shift amount: keep sound top.
                if bits < 64:
                    t = Tnum(0, (1 << bits) - 1)
                else:
                    t = Tnum(0, _TNUM_U64)
            elif opb == "ishl":
                t = tnum_lshift(ta, k)
            elif opb == "ushr":
                t = tnum_rshift(ta, k)
            else:
                if bits == 32:
                    t = tnum_reduce_32(
                        tnum_arshift(tnum_sextend_32(_tnum_width(ta, 32)), k)
                    )
                else:
                    t = tnum_arshift(ta, k)
        else:
            t = Tnum(0, _TNUM_U64)
        if bits < 64:
            t = _tnum_width(t, bits)
        # Combine with sound interval arithmetic where width==64 and safe.
        base_ranges: List[Tuple[int, int]] = []
        if bits == 64 and opb in ("iadd", "isub"):
            if opb == "iadd":
                r = _iv_add((da[1], da[2]), (db[1], db[2]))
            else:
                r = _iv_sub((da[1], da[2]), (db[1], db[2]))
            base_ranges.append(r)
        if opb == "band":
            # mask constant gives nonnegative bound too
            pass
        d = _dom_from_tnum(t)
        for r in base_ranges:
            lo = max(d[1], r[0])
            hi = min(d[2], r[1])
            if lo <= hi:
                dn = _dom_normalize(d[0], lo, hi)
                if dn is not None:
                    d = dn
        return [(res[0], d)] + [(r, top) for r in res[1:]]
    if opb == "ireduce":
        parts = _split_top_level(inst.operands)
        if len(parts) != 1:
            return [(r, top) for r in res]
        da = lookup(parts[0].strip())
        if bits == 32:
            t = tnum_reduce_32(da[0])
            return [(res[0], _dom_from_tnum(t))] + [(r, top) for r in res[1:]]
        if bits == 64:
            # ireduce to i64 from wider unsupported -> top
            return [(r, top) for r in res]
        return [(r, top) for r in res]
    if opb == "uextend":
        parts = _split_top_level(inst.operands)
        if len(parts) != 1:
            return [(r, top) for r in res]
        da = lookup(parts[0].strip())
        if bits == 64:
            t = tnum_uextend_32(da[0])
            return [(res[0], _dom_from_tnum(t))] + [(r, top) for r in res[1:]]
        if bits == 32:
            t = _tnum_width(da[0], 32)
            return [(res[0], _dom_from_tnum(t))] + [(r, top) for r in res[1:]]
        return [(r, top) for r in res]
    if opb == "sextend":
        parts = _split_top_level(inst.operands)
        if len(parts) != 1:
            return [(r, top) for r in res]
        da = lookup(parts[0].strip())
        if bits == 64:
            t = tnum_sextend_32(da[0])
            return [(res[0], _dom_from_tnum(t))] + [(r, top) for r in res[1:]]
        return [(r, top) for r in res]
    if opb == "select":
        parts = _split_top_level(inst.operands)
        if len(parts) != 3:
            return [(r, top) for r in res]
        dc = lookup(parts[0].strip())
        dt = lookup(parts[1].strip())
        df = lookup(parts[2].strip())
        if dc[0].mask == 0 and dc[0].value in (0, 1):
            d = dt if dc[0].value == 1 else df
        else:
            d = _dom_join(dt, df)
        if bits < 64:
            d2 = _dom_from_tnum(_tnum_width(d[0], bits))
            d = d2
        return [(res[0], d)] + [(r, top) for r in res[1:]]
    if opb == "alias":
        return [(r, top) for r in res]
    return [(r, top) for r in res]


def _dom_top_bool() -> TnumDom:
    # i8 boolean 0/1: low bit unknown, higher bits known zero.
    return (Tnum(0, 1), 0, 1)


class _TnumProver:
    """Sparse tnum + coupled interval prover with branch-edge refinement."""

    def __init__(
        self,
        fn: ClifFunction,
        facts: ValueFacts,
        cfg: Dict[str, Any],
        seeds: Sequence[str],
    ):
        self.fn = fn
        self.facts = facts
        self.cfg = cfg
        resolve = facts.resolve
        producer = facts.producer
        bmap = fn.block_map
        idx = cfg["idx"]
        reachable = cfg["reachable"]
        tin = cfg["tin"]
        tout = cfg["tout"]
        preds_edges_idx = cfg["preds_edges_idx"]
        param_info = facts.param_info
        self._resolve = resolve
        self._producer = producer
        self._idx = idx
        self._reachable = reachable
        self._param_info = param_info
        self._bits_memo: Dict[str, int] = {}
        self._const_cache: Dict[str, Optional[int]] = {}

        def dom_i(a: int, b: int) -> bool:
            return (
                a >= 0
                and b >= 0
                and tin[a] != -1
                and tin[b] != -1
                and tin[a] <= tin[b]
                and tout[b] <= tout[a]
            )

        self._dom_i = dom_i

        def const_pattern(tok: str, bits: int = 64) -> Optional[int]:
            t = tok.strip()
            c = facts.get_const(t)
            if c is None:
                rv = resolve(t)
                c = facts.get_const(rv)
                if c is None:
                    p = producer.get(rv)
                    if p is not None and p._op_base == "iconst":
                        c = _parse_int_imm(p.operands)
            if c is None:
                c = _parse_int_imm(t)
            if c is None:
                return None
            m = (1 << bits) - 1 if bits < 64 else _TNUM_U64
            return c & m

        self._const_pattern = const_pattern
        self._tnum_of = self._tnum_of_impl

        # Backward seed collection.
        seen_vals: Set[str] = set()
        relevant_params: Set[str] = set()
        stack = [resolve(s.strip()) for s in seeds if s and s.strip()]
        while stack:
            rv = stack.pop()
            if not rv or rv in seen_vals:
                continue
            seen_vals.add(rv)
            pinfo = param_info.get(rv)
            if pinfo is not None:
                relevant_params.add(rv)
                pblock, pidx = pinfo
                pbi = idx.get(pblock)
                if pbi is not None:
                    for pe in preds_edges_idx[pbi]:
                        if not reachable[pe.src_idx]:
                            continue
                        if pidx < len(pe.args):
                            arg = pe.args[pidx].strip()
                            rarg = resolve(arg)
                            if rarg and rarg != rv and rarg not in seen_vals:
                                stack.append(rarg)
                continue
            inst = producer.get(rv)
            if inst is not None:
                for u in inst.uses_values():
                    ru = resolve(u)
                    if ru and ru not in seen_vals:
                        stack.append(ru)
        self._seen_vals = seen_vals
        self._relevant_params = relevant_params

        # Branch-edge conditions + unique-entry constraints.
        edge_conds: Dict[int, Tuple[Any, ...]] = {}
        ref_constraints: Dict[str, List[Tuple[int, Tuple[Any, ...]]]] = {}
        get_edges = _term_edges
        for blk_label, term in facts.brif_insts:
            blk = bmap.get(blk_label)
            if blk is None or blk.terminator is not term:
                continue
            bi = idx.get(blk_label)
            if bi is None or not reachable[bi]:
                continue
            edges = get_edges(blk, term)
            if len(edges) < 2:
                continue
            cond = edges[0].cond or ""
            cond_leaf = resolve(cond)
            cond_inst = producer.get(cond_leaf)
            if cond_inst is None:
                cond_inst = producer.get(cond)
            if cond_inst is None or cond_inst._op_base != "icmp":
                continue
            parsed = _parse_icmp(cond_inst)
            if parsed is None:
                continue
            cc, a, b = parsed
            if cc not in _NEGATE_CC:
                continue
            cbits = _value_type_bits(a, facts, self._bits_memo)
            bbits = _value_type_bits(b, facts, self._bits_memo)
            cbits = bbits if bbits in (32, 64) else cbits
            if cbits not in (32, 64):
                continue
            ca = const_pattern(a, cbits)
            cb = const_pattern(b, cbits)
            var_tok: Optional[str] = None
            cpat: Optional[int] = None
            if cb is not None and ca is None:
                var_tok, cpat = a, cb
            elif ca is not None and cb is None:
                var_tok, cpat = b, ca
                cc = _SWAP_CC.get(cc, cc)
            if var_tok is None or cpat is None:
                continue
            var_leaf = resolve(var_tok)
            # Detect `(band base, mask) <cc> const` tag-mask refinement.
            band_spec: Optional[Tuple[str, int, int]] = None
            vprod = producer.get(var_leaf)
            if vprod is not None and vprod._op_base == "band":
                parts = _split_top_level(vprod.operands)
                if len(parts) == 2:
                    ma = const_pattern(parts[0].strip(), cbits)
                    mb = const_pattern(parts[1].strip(), cbits)
                    if mb is not None and ma is None:
                        base_leaf = resolve(parts[0].strip())
                        if base_leaf in seen_vals:
                            band_spec = (base_leaf, mb, cpat)
                    elif ma is not None and mb is None:
                        base_leaf = resolve(parts[1].strip())
                        if base_leaf in seen_vals:
                            band_spec = (base_leaf, ma, cpat)
            if band_spec is not None and cc in ("eq", "ne"):
                base_leaf, bm, bk = band_spec
                # edge condition descriptor: ("band", base, mask, value, eq_on_true?)
                eq_on_true = cc == "eq"
                edge_conds[bi] = ("band", base_leaf, bm, bk, cbits, eq_on_true)
                for edge_idx, (target_label, is_true) in enumerate(
                    ((edges[0].dst, True), (edges[1].dst, False))
                ):
                    if edges[0].dst == edges[1].dst:
                        continue
                    if is_true != eq_on_true:
                        continue
                    target_idx = idx.get(target_label)
                    if (
                        target_idx is None
                        or not reachable[target_idx]
                        or target_idx == bi
                    ):
                        continue
                    unique_entry = True
                    for pe in preds_edges_idx[target_idx]:
                        q = pe.src_idx
                        if q != bi and not dom_i(target_idx, q):
                            unique_entry = False
                            break
                    if unique_entry:
                        ref_constraints.setdefault(base_leaf, []).append(
                            (target_idx, ("band", bm, bk, cbits))
                        )
                continue
            if var_leaf not in seen_vals:
                continue
            edge_conds[bi] = ("cmp", var_leaf, cc, cpat, cbits)
            for target_label, is_true in ((edges[0].dst, True), (edges[1].dst, False)):
                if edges[0].dst == edges[1].dst:
                    continue
                edge_cc = cc if is_true else _NEGATE_CC[cc]
                # eq/ne inequalities are the useful ones; skip no-op ne
                # constraints when false arm of eq (keep range endpoint refine).
                target_idx = idx.get(target_label)
                if target_idx is None or not reachable[target_idx] or target_idx == bi:
                    continue
                unique_entry = True
                for pe in preds_edges_idx[target_idx]:
                    q = pe.src_idx
                    if q != bi and not dom_i(target_idx, q):
                        unique_entry = False
                        break
                if unique_entry:
                    ref_constraints.setdefault(var_leaf, []).append(
                        (target_idx, ("cmp", edge_cc, cpat, cbits))
                    )
        self._edge_conds = edge_conds
        self._ref_constraints = ref_constraints

        # Param fixed point via reverse dependencies.
        self._param_dom: Dict[str, TnumDom] = {
            pv: _dom_top() for pv in relevant_params
        }

        def apply_constraints(leaf: str, block_idx: int, dom: TnumDom) -> TnumDom:
            cons = ref_constraints.get(leaf)
            if not cons:
                return dom
            cur = dom
            for target_idx, con in cons:
                if target_idx == block_idx or dom_i(target_idx, block_idx):
                    kind = con[0]
                    if kind == "cmp":
                        nxt = _dom_apply_cmp(cur, con[1], con[2], con[3])
                    else:
                        nxt = _dom_apply_band(cur, con[1], con[2], con[3])
                    if nxt is None:
                        # Contradiction => this path is unreachable; keep a
                        # sound over-approximation rather than bottom.
                        return _dom_top()
                    cur = nxt
            return cur

        self._apply_constraints = apply_constraints
        self._local_caches: Dict[int, Dict[str, TnumDom]] = {}

        # Evaluate params to fixed point.
        if relevant_params:
            entry_idx = idx.get(cfg["entry"], 0)
            rev_deps: Dict[str, List[str]] = {}
            rev_seen: Dict[str, Set[str]] = {}

            def eval_param(pv: str, deps: Optional[Set[str]] = None) -> TnumDom:
                pblock, pidx = param_info[pv]
                pbi = idx.get(pblock)
                if pbi is None or not reachable[pbi] or pbi == entry_idx:
                    return _dom_top()
                hull: Optional[TnumDom] = None
                for edge in preds_edges_idx[pbi]:
                    pi = edge.src_idx
                    if not reachable[pi]:
                        continue
                    if pidx < len(edge.args):
                        arg = edge.args[pidx].strip()
                        arg_leaf = resolve(arg)
                        if arg_leaf == pv:
                            continue
                        local_p: Dict[str, TnumDom] = {}
                        d = self._tnum_of(arg, pi, local_p, deps, 0)
                        ec = edge_conds.get(pi)
                        if ec is not None and edge.kind in ("true", "false"):
                            kind = ec[0]
                            if kind == "cmp" and arg_leaf == ec[1]:
                                cc = ec[2] if edge.kind == "true" else _NEGATE_CC[ec[2]]
                                d2 = _dom_apply_cmp(d, cc, ec[3], ec[4])
                                if d2 is None:
                                    continue
                                d = d2
                            elif kind == "band" and arg_leaf == ec[1]:
                                is_eq = edge.kind == "true" if ec[5] else edge.kind == "false"
                                if is_eq:
                                    d2 = _dom_apply_band(d, ec[2], ec[3], ec[4])
                                    if d2 is None:
                                        continue
                                    d = d2
                    else:
                        d = _dom_top()
                    hull = d if hull is None else _dom_join(hull, d)
                if hull is None:
                    return _dom_top()
                return hull

            work: List[str] = list(relevant_params)
            in_work: Set[str] = set(work)
            wi = 0
            updates = 0
            max_updates = max(2000, 8 * len(relevant_params))
            converged = False
            while wi < len(work):
                if updates >= max_updates:
                    break
                pv = work[wi]
                wi += 1
                in_work.discard(pv)
                deps_p: Set[str] = set()
                new = eval_param(pv, deps_p)
                for d in deps_p:
                    if d != pv:
                        rs = rev_seen.setdefault(d, set())
                        if pv not in rs:
                            rs.add(pv)
                            rev_deps.setdefault(d, []).append(pv)
                if new != self._param_dom[pv]:
                    self._param_dom[pv] = new
                    updates += 1
                    for dep in rev_deps.get(pv, ()):
                        if dep not in in_work:
                            in_work.add(dep)
                            work.append(dep)
                if wi > 64 and wi * 2 > len(work):
                    del work[:wi]
                    wi = 0
                if wi >= len(work):
                    # one more sweep to confirm stability
                    converged = True
            if not converged:
                # Sound fallback if iteration budget exhausted.
                self._param_dom = {pv: _dom_top() for pv in relevant_params}
        # End param fixed point.

    def _get_const(self, tok: str) -> Optional[int]:
        cached = self._const_cache.get(tok)
        if cached is not None or tok in self._const_cache:
            return cached
        c = self.facts.get_const(tok)
        if c is None:
            rv = self._resolve(tok.strip())
            p = self._producer.get(rv)
            if p is not None and p._op_base == "iconst":
                c = _parse_int_imm(p.operands)
        self._const_cache[tok] = c
        return c

    def _tnum_of_impl(
        self,
        v: str,
        block_idx: int,
        local: Dict[str, TnumDom],
        deps: Optional[Set[str]] = None,
        depth: int = 0,
    ) -> TnumDom:
        tok = v.strip()
        rv = self._resolve(tok)
        cached = local.get(rv)
        if cached is not None:
            return cached
        if depth > 24:
            return _dom_top()
        pinfo = self._param_info.get(rv)
        if pinfo is not None:
            if rv not in self._relevant_params:
                d = _dom_top()
            else:
                if deps is not None:
                    deps.add(rv)
                pblock, _pidx = pinfo
                pbi = self._idx.get(pblock)
                if pbi is not None and (pbi == block_idx or self._dom_i(pbi, block_idx)):
                    d = self._param_dom[rv]
                else:
                    d = _dom_top()
            d = self._apply_constraints(rv, block_idx, d)
            local[rv] = d
            return d
        inst = self._producer.get(rv)
        if inst is None:
            imm = _parse_int_imm(tok)
            if imm is not None:
                d = _dom_const_pattern(imm, 64)
            else:
                d = _dom_top()
            d = self._apply_constraints(rv, block_idx, d)
            local[rv] = d
            return d
        opb = inst._op_base
        if opb == "alias":
            d = _dom_top()
        else:
            def lookup(t: str, _bi: int = block_idx, _lc: Dict[str, TnumDom] = local,
                       _dp: Optional[Set[str]] = deps, _d: int = depth) -> TnumDom:
                return self._tnum_of(t, _bi, _lc, _dp, _d + 1)

            # Immediate literal lookup edge case.
            def safe_lookup(t: str) -> TnumDom:
                tt = t.strip()
                if _VALUE_RE.fullmatch(tt):
                    return lookup(tt)
                imm = _parse_int_imm(tt)
                if imm is not None:
                    return _dom_const_pattern(imm, 64)
                return _dom_top()

            outs = _tnum_transfer_inst(
                inst,
                safe_lookup,
                self.facts,
                self._bits_memo,
                lambda t: self._get_const(t),
            )
            d = _dom_top()
            for rname, rdom in outs:
                if rname == rv:
                    d = rdom
                    break
        d = self._apply_constraints(rv, block_idx, d)
        local[rv] = d
        return d

    def domain_of(self, v: str, block_idx: int) -> TnumDom:
        local = self._local_caches.setdefault(block_idx, {})
        return self._tnum_of(v, block_idx, local, None, 0)

    def range_of(self, v: str, block_idx: int) -> Tuple[int, int]:
        d = self.domain_of(v, block_idx)
        return (d[1], d[2])

    def refine_for_edge(
        self, dom: TnumDom, pred_idx: int, arg_token: str, edge_kind: str
    ) -> Optional[TnumDom]:
        ec = self._edge_conds.get(pred_idx)
        if ec is None or edge_kind not in ("true", "false"):
            return dom
        arg_leaf = self._resolve(arg_token.strip())
        if ec[0] == "cmp" and arg_leaf == ec[1]:
            cc = ec[2] if edge_kind == "true" else _NEGATE_CC[ec[2]]
            d = _dom_apply_cmp(dom, cc, ec[3], ec[4])
            return d
        if ec[0] == "band" and arg_leaf == ec[1]:
            is_eq = edge_kind == "true" if ec[5] else edge_kind == "false"
            if is_eq:
                return _dom_apply_band(dom, ec[2], ec[3], ec[4])
        return dom


# ---------------------------------------------------------------------------
# Pass O: tnum fold + redundant mask elimination driver
# ---------------------------------------------------------------------------

def _tnum_value_interesting(
    tok: str,
    facts: ValueFacts,
    memo: Dict[str, bool],
    visiting: Optional[Set[str]] = None,
    depth: int = 0,
) -> bool:
    """Cheap heuristic prefilter: could this value have non-trivial tnum bits?

    Soundness does not depend on this (it only decides whether to query the
    exact tnum prover); it avoids paying recursive tnum analysis on branches
    like `iadd(load, -1)` that can never yield a known-bit proof.
    """
    if depth > 20:
        return False
    t = tok.strip()
    if not t:
        return False
    if not _VALUE_RE.fullmatch(t):
        return _parse_int_imm(t) is not None
    rv = facts.resolve(t)
    if rv in memo:
        return memo[rv]
    prod = facts.producer.get(rv)
    if prod is None:
        # Block params may be refined by incoming joins / branch constraints.
        res = rv in facts.param_types
        memo[rv] = res
        return res
    if facts.get_const(rv) is not None:
        memo[rv] = True
        return True
    if visiting is None:
        visiting = set()
    if rv in visiting:
        return False
    visiting.add(rv)
    try:
        opb = prod._op_base
        res = False
        if opb in ("iconst", "bconst"):
            res = True
        elif opb in ("band", "bor", "bxor"):
            parts = _split_top_level(prod.operands)
            if len(parts) == 2:
                res = _tnum_value_interesting(parts[0], facts, memo, visiting, depth + 1) or _tnum_value_interesting(parts[1], facts, memo, visiting, depth + 1)
        elif opb in ("iadd", "isub"):
            parts = _split_top_level(prod.operands)
            if len(parts) == 2:
                res = _tnum_value_interesting(parts[0], facts, memo, visiting, depth + 1) and _tnum_value_interesting(parts[1], facts, memo, visiting, depth + 1)
        elif opb == "imul":
            parts = _split_top_level(prod.operands)
            if len(parts) == 2:
                c0 = facts.get_const(parts[0])
                if c0 is None:
                    p0 = facts.producer.get(facts.resolve(parts[0]))
                    if p0 is not None and p0._op_base == "iconst":
                        c0 = _parse_int_imm(p0.operands)
                c1 = facts.get_const(parts[1])
                if c1 is None:
                    p1 = facts.producer.get(facts.resolve(parts[1]))
                    if p1 is not None and p1._op_base == "iconst":
                        c1 = _parse_int_imm(p1.operands)
                special = False
                for cv in (c0, c1):
                    if cv is not None:
                        u = cv & _TNUM_U64
                        if u == 0 or ((u & (u - 1)) == 0 and u != 0):
                            special = True
                res = special or (
                    _tnum_value_interesting(parts[0], facts, memo, visiting, depth + 1)
                    and _tnum_value_interesting(parts[1], facts, memo, visiting, depth + 1)
                )
        elif opb in ("ishl", "ushr", "sshr"):
            parts = _split_top_level(prod.operands)
            if len(parts) == 2:
                kb = facts.get_const(parts[1])
                if kb is None:
                    pk = facts.producer.get(facts.resolve(parts[1]))
                    if pk is not None and pk._op_base == "iconst":
                        kb = _parse_int_imm(pk.operands)
                if kb is None:
                    res = False
                elif kb == 0:
                    res = _tnum_value_interesting(parts[0], facts, memo, visiting, depth + 1)
                elif opb in ("ishl", "ushr"):
                    res = True
                else:
                    res = _tnum_value_interesting(parts[0], facts, memo, visiting, depth + 1)
        elif opb == "ireduce":
            parts = _split_top_level(prod.operands)
            if len(parts) == 1:
                res = _tnum_value_interesting(parts[0], facts, memo, visiting, depth + 1)
        elif opb == "uextend":
            res = True
        elif opb == "sextend":
            parts = _split_top_level(prod.operands)
            if len(parts) == 1:
                res = _tnum_value_interesting(parts[0], facts, memo, visiting, depth + 1)
        elif opb == "select":
            parts = _split_top_level(prod.operands)
            if len(parts) == 3:
                dc = _tnum_value_interesting(parts[0], facts, memo, visiting, depth + 1)
                dt = _tnum_value_interesting(parts[1], facts, memo, visiting, depth + 1)
                df = _tnum_value_interesting(parts[2], facts, memo, visiting, depth + 1)
                res = dc and (dt or df)
        elif opb == "icmp":
            parsed = _parse_icmp(prod)
            if parsed is not None:
                res = _tnum_value_interesting(parsed[1], facts, memo, visiting, depth + 1) and _tnum_value_interesting(parsed[2], facts, memo, visiting, depth + 1)
        memo[rv] = res
        return res
    finally:
        visiting.discard(rv)


def _rewrite_tnum_domain(
    fn: ClifFunction,
    facts: ValueFacts,
    cfg: Dict[str, Any],
    applied: List[Dict[str, Any]],
) -> bool:
    bmap = fn.block_map
    idx = cfg["idx"]
    reachable = cfg["reachable"]
    resolve = facts.resolve
    producer = facts.producer
    interest_memo: Dict[str, bool] = {}
    type_memo: Dict[str, int] = {}

    def interesting(tok: str) -> bool:
        return _tnum_value_interesting(tok, facts, interest_memo)

    # Collect seeds: admissibly-interesting branch conditions + mask ops.
    branch_folds: List[Tuple[str, str, Optional[ClifInst], Optional[Tuple[str, str, str]], int]] = []
    mask_candidates: List[Tuple[str, ClifInst, str, str]] = []
    seeds: List[str] = []
    for blk in fn.blocks:
        bi = idx.get(blk.label)
        if bi is None or not reachable[bi]:
            continue
        term = blk.terminator
        if term is not None and term._op_base == "brif":
            edges = _term_edges(blk, term)
            if len(edges) >= 2:
                cond = edges[0].cond or ""
                cond_leaf = resolve(cond)
                cond_inst = producer.get(cond_leaf)
                if cond_inst is not None and cond_inst._op_base == "icmp":
                    parsed = _parse_icmp(cond_inst)
                    if parsed is not None:
                        cc, a, b = parsed
                        cbits = _value_type_bits(a, facts, type_memo)
                        bbits = _value_type_bits(b, facts, type_memo)
                        cbits = bbits if bbits in (32, 64) else cbits
                        if (
                            cbits in (32, 64)
                            and interesting(a)
                            and interesting(b)
                        ):
                            seeds.append(cond)
                            branch_folds.append(
                                (blk.label, cond, cond_inst, parsed, cbits)
                            )
                elif interesting(cond):
                    seeds.append(cond)
                    branch_folds.append((blk.label, cond, None, None, 0))
        for inst in blk.code_insts:
            opb = inst._op_base
            if opb in ("band", "bor", "bxor") and len(inst.results) == 1:
                parts = _split_top_level(inst.operands)
                if len(parts) == 2:
                    a, b = parts[0].strip(), parts[1].strip()
                    # Identify constant operand
                    ca = facts.get_const(a)
                    if ca is None:
                        pa = producer.get(resolve(a))
                        if pa is not None and pa._op_base == "iconst":
                            ca = _parse_int_imm(pa.operands)
                    cb = facts.get_const(b)
                    if cb is None:
                        pb = producer.get(resolve(b))
                        if pb is not None and pb._op_base == "iconst":
                            cb = _parse_int_imm(pb.operands)
                    if cb is not None and ca is None:
                        x_tok = a
                    elif ca is not None and cb is None:
                        x_tok = b
                    else:
                        continue
                    if not interesting(x_tok):
                        continue
                    mask_candidates.append((blk.label, inst, x_tok, parts[1].strip() if x_tok == a else parts[0].strip()))
                    seeds.append(x_tok)
    if not seeds:
        return False

    prov = _TnumProver(fn, facts, cfg, seeds)

    # 1) Fold statically decided brif branches (including icmp comparisons).
    folded_blocks = 0
    for blk_label, cond, cond_inst, parsed, cbits in branch_folds:
        blk = bmap.get(blk_label)
        if blk is None:
            continue
        bi = idx.get(blk_label)
        if bi is None or not reachable[bi]:
            continue
        term = blk.terminator
        if term is None or term._op_base != "brif":
            continue
        edges = _term_edges(blk, term)
        if len(edges) < 2:
            continue
        truth: Optional[bool] = None
        if parsed is not None:
            cc, a, b = parsed
            da = (
                prov.domain_of(a, bi)
                if _VALUE_RE.fullmatch(a.strip())
                else (
                    _dom_const_pattern(_parse_int_imm(a) or 0, cbits)
                    if _parse_int_imm(a) is not None
                    else _dom_top()
                )
            )
            db = (
                prov.domain_of(b, bi)
                if _VALUE_RE.fullmatch(b.strip())
                else (
                    _dom_const_pattern(_parse_int_imm(b) or 0, cbits)
                    if _parse_int_imm(b) is not None
                    else _dom_top()
                )
            )
            truth = tnum_prove_cmp(da, db, cc, cbits)
        else:
            cdom = prov.domain_of(cond, bi)
            if cdom[0].mask == 0:
                val = cdom[0].value
                if val in (0, 1):
                    truth = bool(val)
                elif cdom[1] == cdom[2]:
                    truth = val != 0
        if truth is None:
            continue
        chosen = edges[0] if truth else edges[1]
        # Preserve comment if any.
        raw = "jump " + chosen.target_spec
        if term.comment:
            raw += term.comment
        new_term = ClifInst.parse(raw)
        for j in range(len(blk.insts) - 1, -1, -1):
            if blk.insts[j] is term:
                blk.insts[j] = new_term
                blk.invalidate()
                break
        folded_blocks += 1
        applied.append(
            {
                "kind": "tnum_fold",
                "rule": "tnum_known_bits_branch_fold",
                "block": blk_label,
                "branch_from": cond,
                "fold_to": chosen.dst,
                "branches_removed": 1,
                "tnum_folds": 1,
                "description": (
                    f"tnum proved brif {cond} in {blk_label} is statically "
                    f"{int(truth)}; folded to jump {chosen.dst}"
                ),
            }
        )

    # 2) Fold icmp instructions whose operands are statically ordered/equal
    #    (path-insensitive at their defining block; safe to replace globally).
    icmp_folded = 0
    for blk in fn.blocks:
        bi = idx.get(blk.label)
        if bi is None or not reachable[bi]:
            continue
        new_insts: List[ClifInst] = []
        blk_changed = False
        for inst in blk.insts:
            if (
                not inst.is_alias
                and inst._op_base == "icmp"
                and len(inst.results) == 1
            ):
                parsed = _parse_icmp(inst)
                if parsed is not None:
                    cc, a, b = parsed
                    cbits = _value_type_bits(a, facts, prov._bits_memo)
                    bbits = _value_type_bits(b, facts, prov._bits_memo)
                    cbits = bbits if bbits in (32, 64) else cbits
                    if cbits in (32, 64) and interesting(a) and interesting(b):
                        da = (
                            prov.domain_of(a, bi)
                            if _VALUE_RE.fullmatch(a.strip())
                            else (
                                _dom_const_pattern(_parse_int_imm(a) or 0, cbits)
                                if _parse_int_imm(a) is not None
                                else _dom_top()
                            )
                        )
                        db = (
                            prov.domain_of(b, bi)
                            if _VALUE_RE.fullmatch(b.strip())
                            else (
                                _dom_const_pattern(_parse_int_imm(b) or 0, cbits)
                                if _parse_int_imm(b) is not None
                                else _dom_top()
                            )
                        )
                        truth = tnum_prove_cmp(da, db, cc, cbits)
                        if truth is not None:
                            raw = f"{inst.results[0]} = iconst.i8 {1 if truth else 0}"
                            if inst.comment:
                                raw += inst.comment
                            new_insts.append(ClifInst.parse(raw))
                            blk_changed = True
                            icmp_folded += 1
                            applied.append(
                                {
                                    "kind": "tnum_fold",
                                    "rule": "tnum_known_bits_icmp_fold",
                                    "block": blk.label,
                                    "result": inst.results[0],
                                    "truth": bool(truth),
                                    "branches_removed": 0,
                                    "tnum_folds": 1,
                                    "description": (
                                        f"tnum proved icmp {inst.operands} always "
                                        f"{int(truth)}; replaced with iconst.i8"
                                    ),
                                }
                            )
                            continue
            new_insts.append(inst)
        if blk_changed:
            blk.insts = new_insts
            blk.invalidate()

    # 3) Redundant mask elimination / zero folds for band/bor/bxor.
    mask_elims = 0
    for blk_label, inst, x_tok, other_tok in mask_candidates:
        blk = bmap.get(blk_label)
        if blk is None:
            continue
        bi = idx.get(blk_label)
        if bi is None or not reachable[bi]:
            continue
        # Locate current instance (may have been replaced by prior branch fold? no)
        cur_inst: Optional[ClifInst] = None
        for cand in blk.insts:
            if cand is inst:
                cur_inst = cand
                break
        if cur_inst is None:
            continue
        if not _VALUE_RE.fullmatch(x_tok.strip()):
            continue
        bits = _inst_result_bits(cur_inst, facts, prov._bits_memo)
        if bits not in (32, 64):
            continue
        xbits = _value_type_bits(x_tok, facts, prov._bits_memo)
        if xbits not in (32, 64) or xbits != bits:
            continue
        wmask = (1 << bits) - 1 if bits < 64 else _TNUM_U64
        mask_val = facts.get_const(other_tok)
        if mask_val is None:
            p = producer.get(resolve(other_tok))
            if p is not None and p._op_base == "iconst":
                mask_val = _parse_int_imm(p.operands)
        if mask_val is None:
            continue
        M = mask_val & wmask
        if M == 0 or M == wmask:
            # Trivial mask identities are owned by Pass N1 peepholes.
            continue
        dom = prov.domain_of(x_tok, bi)
        t = _tnum_width(dom[0], bits)
        res = cur_inst.results[0]
        opb = cur_inst._op_base
        redundant = False
        always_zero = False
        always_ones = False
        if opb == "band":
            # bits cleared by ~M already known 0 in x?
            if ((t.value | t.mask) & (~M & wmask)) == 0:
                redundant = True
            elif ((t.value | t.mask) & M & wmask) == 0:
                always_zero = True
        elif opb == "bor":
            # bits set by M already known 1 in x?
            if (M & ~t.value & wmask) == 0:
                redundant = True
            elif ((~(t.value | t.mask)) & M & wmask) == 0 and False:
                pass
        elif opb == "bxor":
            # xor with bits known 0 is identity; xor with empty mask identity
            known_zero_bits = (~(t.value | t.mask)) & wmask
            if (M & ~known_zero_bits & wmask) == 0:
                redundant = True
        if redundant:
            if _VALUE_RE.fullmatch(x_tok.strip()):
                target = resolve(x_tok)
            else:
                target = x_tok.strip()
            raw = f"{res} -> {target}"
            if cur_inst.comment:
                raw += cur_inst.comment
            repl = ClifInst.parse(raw)
            for j, cand in enumerate(blk.insts):
                if cand is cur_inst:
                    blk.insts[j] = repl
                    blk.invalidate()
                    break
            mask_elims += 1
            applied.append(
                {
                    "kind": "tnum_mask_elim",
                    "rule": "tnum_redundant_mask_elimination",
                    "block": blk_label,
                    "op": cur_inst.opcode,
                    "result": res,
                    "operand": x_tok,
                    "mask": M,
                    "replacement": f"{res} -> {target}",
                    "branches_removed": 0,
                    "tnum_mask_elim": 1,
                    "description": (
                        f"tnum proved {cur_inst.opcode} {x_tok}, 0x{M:x} is "
                        f"redundant; replaced with alias {target}"
                    ),
                }
            )
        elif always_zero:
            ty = "i64" if bits == 64 else "i32"
            if "." in cur_inst.opcode:
                suf = cur_inst.opcode.rsplit(".", 1)[1]
                if suf in ("i64", "i32"):
                    ty = suf
            raw = f"{res} = iconst.{ty} 0"
            if cur_inst.comment:
                raw += cur_inst.comment
            repl = ClifInst.parse(raw)
            for j, cand in enumerate(blk.insts):
                if cand is cur_inst:
                    blk.insts[j] = repl
                    blk.invalidate()
                    break
            mask_elims += 1
            applied.append(
                {
                    "kind": "tnum_mask_elim",
                    "rule": "tnum_known_zero_mask_fold",
                    "block": blk_label,
                    "op": cur_inst.opcode,
                    "result": res,
                    "branches_removed": 0,
                    "tnum_folds": 1,
                    "tnum_mask_elim": 1,
                    "description": (
                        f"tnum proved {cur_inst.opcode} {x_tok}, 0x{M:x} == 0"
                    ),
                }
            )

    if folded_blocks or icmp_folded or mask_elims:
        fn._block_map = {b.label: b for b in fn.blocks}
        return True
    return False


def _rewrite_tnum_pass(
    fn: ClifFunction, applied: List[Dict[str, Any]]
) -> bool:
    facts = ValueFacts(fn)
    cfg = _build_cfg(fn)
    return _rewrite_tnum_domain(fn, facts, cfg, applied)


# ---------------------------------------------------------------------------
# Pass P: Bounded SBBV-Lite (Static Basic Block Versioning)
# ---------------------------------------------------------------------------

def _sbbv_eval_block_branch(
    blk: ClifBlock,
    param_env: Dict[str, TnumDom],
    prov: _TnumProver,
    pred_idx: int,
) -> Optional[bool]:
    facts = prov.facts
    bits_memo = prov._bits_memo
    env: Dict[str, TnumDom] = {}
    for pv, ty in blk.params:
        if pv in param_env:
            env[pv] = param_env[pv]
        elif ty == "i32":
            env[pv] = _dom_top()
        else:
            env[pv] = _dom_top()
    resolve = prov._resolve

    def lookup(tok: str) -> TnumDom:
        t = tok.strip()
        if not _VALUE_RE.fullmatch(t):
            imm = _parse_int_imm(t)
            if imm is not None:
                return _dom_const_pattern(imm, 64)
            return _dom_top()
        rv = resolve(t)
        d = env.get(rv)
        if d is not None:
            return d
        if rv in facts.const:
            return _dom_const_pattern(facts.const[rv], 64)
        p = facts.producer.get(rv)
        if p is not None and p._op_base == "iconst":
            imm = _parse_int_imm(p.operands)
            if imm is not None:
                bits = _inst_result_bits(p, facts, bits_memo)
                return _dom_const_pattern(imm, bits if bits in (32, 64) else 64)
        return prov.domain_of(t, pred_idx)

    for inst in blk.code_insts:
        if not inst.results:
            continue
        outs = _tnum_transfer_inst(
            inst, lookup, facts, bits_memo, lambda t: prov._get_const(t)
        )
        for rname, rdom in outs:
            env[rname] = rdom
    term = blk.terminator
    if term is None or term._op_base != "brif":
        return None
    edges = _term_edges(blk, term)
    if len(edges) < 2:
        return None
    cdom = lookup(edges[0].cond or "")
    if cdom[0].mask == 0:
        val = cdom[0].value
        if val in (0, 1):
            return bool(val)
        if cdom[1] == cdom[2]:
            return val != 0
    return None


def _retarget_target_spec(spec: str, old_label: str, new_label: str) -> str:
    s = spec.strip()
    if s == old_label:
        return new_label
    if s.startswith(old_label) and len(s) > len(old_label) and s[len(old_label)] == "(":
        return new_label + s[len(old_label):]
    return s


def _redirect_edge_to_label(
    fn: ClifFunction,
    pred_label: str,
    old_label: str,
    edge_kind: str,
    new_label: str,
) -> bool:
    blk = fn.block_map.get(pred_label)
    if blk is None:
        return False
    term = blk.terminator
    if term is None:
        return False
    if term._op_base == "jump":
        edges = _term_edges(blk, term)
        if not edges or edges[0].dst != old_label:
            return False
        spec = term.operands.strip()
        new_spec = _retarget_target_spec(spec, old_label, new_label)
        raw = f"{term.opcode} {new_spec}"
        if term.comment:
            raw += term.comment
        for j in range(len(blk.insts) - 1, -1, -1):
            if blk.insts[j] is term:
                blk.insts[j] = ClifInst.parse(raw)
                blk.invalidate()
                return True
        return False
    if term._op_base == "brif":
        parts = _split_top_level(term.operands)
        if len(parts) != 3:
            return False
        cond, tspec, fspec = parts[0].strip(), parts[1].strip(), parts[2].strip()
        if edge_kind == "true":
            if _block_label_of_spec(tspec) != old_label:
                return False
            tspec = _retarget_target_spec(tspec, old_label, new_label)
        elif edge_kind == "false":
            if _block_label_of_spec(fspec) != old_label:
                return False
            fspec = _retarget_target_spec(fspec, old_label, new_label)
        else:
            return False
        raw = f"{term.opcode} {cond}, {tspec}, {fspec}"
        if term.comment:
            raw += term.comment
        for j in range(len(blk.insts) - 1, -1, -1):
            if blk.insts[j] is term:
                blk.insts[j] = ClifInst.parse(raw)
                blk.invalidate()
                return True
    return False


def _sbbv_local_dce(blk: ClifBlock, defined_results: Set[str]) -> int:
    """Remove dead pure instructions/aliases inside a cloned block."""
    removed = 0
    changed = True
    while changed:
        changed = False
        uses: Set[str] = set()
        for inst in blk.insts:
            if inst.opcode:
                for u in inst.uses_values():
                    uses.add(u)
        keep: List[ClifInst] = []
        for inst in blk.insts:
            if not inst.opcode:
                keep.append(inst)
                continue
            if inst.is_alias:
                if inst.results and inst.results[0] in defined_results and inst.results[0] not in uses:
                    removed += 1
                    changed = True
                    continue
                keep.append(inst)
                continue
            if inst.results and all(r in defined_results and r not in uses for r in inst.results):
                if _is_pure_instance(inst):
                    removed += 1
                    changed = True
                    continue
            keep.append(inst)
        if changed:
            blk.insts = keep
            blk.invalidate()
    return removed


def _rewrite_sbbv_pass(
    fn: ClifFunction, applied: List[Dict[str, Any]], max_versions: int = 4
) -> bool:
    versions_done = 0
    any_changed = False
    while versions_done < max_versions:
        facts = ValueFacts(fn)
        cfg = _build_cfg(fn)
        idx = cfg["idx"]
        reachable = cfg["reachable"]
        bmap = fn.block_map
        preds = cfg["preds_edges_idx"]
        tin = cfg["tin"]
        tout = cfg["tout"]

        def dom_i(a: int, b: int) -> bool:
            return (
                a >= 0
                and b >= 0
                and tin[a] != -1
                and tin[b] != -1
                and tin[a] <= tin[b]
                and tout[b] <= tout[a]
            )

        # Cheap structural candidate scan.
        candidates: List[Tuple[ClifBlock, List[ClifEdge], int, str]] = []
        seeds: List[str] = []
        for blk in fn.blocks:
            if blk.label not in idx:
                continue
            bi = idx[blk.label]
            if not reachable[bi]:
                continue
            if len(blk.code_insts) > 14 or len(blk.insts) > 16:
                continue
            if not blk.params:
                continue
            if any(inst._op_base == "br_table" for inst in blk.code_insts):
                continue
            # Preds: exactly two reachable edges from two distinct blocks.
            pedges = [
                e for e in preds[bi] if reachable[e.src_idx]
            ]
            if len(pedges) != 2 or pedges[0].src_idx == pedges[1].src_idx:
                continue
            # Not a loop header (no predecessor dominated by this block).
            if any(dom_i(bi, e.src_idx) for e in pedges):
                continue
            if any(e.dst != blk.label for e in pedges):
                continue
            # B itself must branch (brif) on a value derived from a block param.
            term = blk.terminator
            if term is None or term._op_base != "brif":
                continue
            # Identify param(s) actually used inside block's branch/check logic.
            # Quick check: terminator cond defined in block and its operand tree
            # includes one of the block's params.
            cond_leaf = facts.resolve((_term_edges(blk, term)[0].cond or "").strip())
            cond_inst = facts.producer.get(cond_leaf)
            if cond_inst is None or cond_inst._op_base != "icmp":
                continue
            if facts.def_block.get(cond_leaf, blk.label) != blk.label:
                continue
            pnames = set(blk.param_names)
            # Walk uses within block to find a param feeding the cond chain.
            used_params: List[str] = []

            def trace(tok: str, depth: int, seen: Set[str]) -> None:
                if depth > 8:
                    return
                rv = facts.resolve(tok.strip())
                if rv in pnames:
                    if rv not in used_params:
                        used_params.append(rv)
                    return
                if not rv or rv in seen:
                    return
                seen.add(rv)
                p = facts.producer.get(rv)
                if p is None:
                    return
                if p._op_base in ("ireduce", "uextend", "sextend", "band", "bor", "bxor"):
                    for u in p.uses_values():
                        trace(u, depth + 1, seen)

            parsed = _parse_icmp(cond_inst)
            if parsed is not None:
                for tok in (parsed[1], parsed[2]):
                    trace(tok, 0, set())
            # Also condition may itself be direct param truthiness? brif cond is icmp
            # so trace through cond_inst operands covered above; add param used
            # in prior checks in block? Keep directly branch check params only.
            if not used_params:
                continue
            # Strict SSA external-use rule checked BEFORE expensive prover work:
            # all values defined in B (params, code results, aliases) must be
            # used only inside B (incl. as terminator block args).
            defined_names: Set[str] = set(pnames)
            for inst in blk.insts:
                if inst.opcode:
                    defined_names.update(inst.results)
            ssa_ok = True
            for nm in defined_names:
                for ub, _ii, _ui in facts.uses.get(nm, ()):
                    if ub != blk.label:
                        ssa_ok = False
                        break
                if not ssa_ok:
                    break
            if not ssa_ok:
                continue
            # At least one pred must supply a non-trivial arg for a checked param.
            interesting_memo: Dict[str, bool] = {}
            arg_seeds: List[str] = []
            any_interesting_arg = False
            for e in pedges:
                for pv in used_params:
                    pidx = blk.param_names.index(pv)
                    if pidx < len(e.args):
                        tok = e.args[pidx].strip()
                        arg_seeds.append(tok)
                        if _tnum_value_interesting(tok, facts, interesting_memo):
                            any_interesting_arg = True
            if not arg_seeds or not any_interesting_arg:
                continue
            for tok in arg_seeds:
                seeds.append(tok)
            # Seed the other uses of the block too for local transfer fallback.
            for inst in blk.insts:
                if inst.opcode:
                    for u in inst.uses_values():
                        if _VALUE_RE.fullmatch(u):
                            seeds.append(u)
            candidates.append((blk, pedges, bi, used_params[0]))

        if not candidates:
            break
        prov = _TnumProver(fn, facts, cfg, seeds)

        applied_this_round = False
        for blk, pedges, bi, bp in candidates:
            if versions_done >= max_versions:
                break
            pnames = blk.param_names
            bp_idx = pnames.index(bp)
            # Evaluate each predecessor's incoming value domain for bp.
            pred_doms: List[Optional[TnumDom]] = []
            for pe in pedges:
                if bp_idx >= len(pe.args):
                    pred_doms.append(None)
                    continue
                arg = pe.args[bp_idx].strip()
                if _VALUE_RE.fullmatch(arg):
                    d = prov.domain_of(arg, pe.src_idx)
                    d = prov.refine_for_edge(d, pe.src_idx, arg, pe.kind)
                else:
                    imm = _parse_int_imm(arg)
                    d = _dom_const_pattern(imm, 64) if imm is not None else None
                pred_doms.append(d)
            d0, d1 = pred_doms[0], pred_doms[1]
            if d0 is None or d1 is None:
                continue
            if d0 == d1:
                continue
            # Find a predecessor whose arg domain folds the block branch.
            chosen: Optional[Tuple[int, ClifEdge, bool, TnumDom]] = None
            for pi in (0, 1):
                pe = pedges[pi]
                # Build param env for this predecessor's edge args.
                penv: Dict[str, TnumDom] = {}
                for k, pv in enumerate(pnames):
                    if k >= len(pe.args):
                        continue
                    arg = pe.args[k].strip()
                    if _VALUE_RE.fullmatch(arg):
                        d_arg = prov.domain_of(arg, pe.src_idx)
                        d_arg = prov.refine_for_edge(d_arg, pe.src_idx, arg, pe.kind)
                        if d_arg is not None:
                            penv[pv] = d_arg
                    else:
                        imm = _parse_int_imm(arg)
                        if imm is not None:
                            penv[pv] = _dom_const_pattern(imm, 64)
                truth = _sbbv_eval_block_branch(blk, penv, prov, pe.src_idx)
                if truth is None:
                    continue
                chosen = (pi, pe, truth, pred_doms[pi])
                break
            if chosen is None:
                continue
            pi, pe, truth, chosen_dom = chosen
            # Clone block with fresh labels/values.
            fblocks = _FreshBlockIds(fn)
            new_label = fblocks.new()
            fvals = _FreshIds(_max_value_id(fn))
            val_map: Dict[str, str] = {}
            for pv, _ty in blk.params:
                val_map[pv] = fvals.new()
            for inst in blk.insts:
                if not inst.opcode:
                    continue
                for r in inst.results:
                    if r not in val_map:
                        val_map[r] = fvals.new()
            # Strict SSA external-use rule.
            defined_names = set(val_map.keys())
            ssa_ok = True
            uses = facts.uses
            for nm in defined_names:
                for ub, _ii, _ui in uses.get(nm, ()):
                    if ub != blk.label:
                        ssa_ok = False
                        break
                if not ssa_ok:
                    break
            if not ssa_ok:
                continue
            new_params = [(val_map[pv], ty) for pv, ty in blk.params]
            if new_params:
                hdr = f"{new_label}(" + ", ".join(
                    f"{pv}: {ty}" for pv, ty in new_params
                ) + ")"
            else:
                hdr = new_label
            if blk.cold:
                hdr += " cold"
            hdr += ":"
            new_insts: List[ClifInst] = []
            for inst in blk.insts:
                if not inst.opcode:
                    # preserve comments
                    if inst.raw:
                        new_insts.append(ClifInst.parse(inst.raw))
                    continue
                new_insts.append(_replace_inst_tokens(inst, val_map))
            new_blk = ClifBlock(
                label=new_label,
                params=new_params,
                cold=blk.cold,
                header_raw=hdr,
                insts=new_insts,
            )
            # Fold the clone's branch using the already-proven truth.
            term = new_blk.terminator
            if term is None or term._op_base != "brif":
                continue
            edges = _term_edges(new_blk, term)
            if len(edges) < 2:
                continue
            chosen_edge = edges[0] if truth else edges[1]
            fold_raw = "jump " + chosen_edge.target_spec
            if term.comment:
                fold_raw += term.comment
            for j in range(len(new_blk.insts) - 1, -1, -1):
                if new_blk.insts[j] is term:
                    new_blk.insts[j] = ClifInst.parse(fold_raw)
                    new_blk.invalidate()
                    break
            # Remove now-dead pure check instructions inside clone.
            dead_removed = _sbbv_local_dce(new_blk, set(val_map.values()))
            # Redirect predecessor edge to the cloned block.
            if not _redirect_edge_to_label(
                fn, pe.src, blk.label, pe.kind, new_label
            ):
                continue
            fn.blocks.append(new_blk)
            fn._block_map = {b.label: b for b in fn.blocks}
            versions_done += 1
            any_changed = True
            applied_this_round = True
            applied.append(
                {
                    "kind": "sbbv_version",
                    "rule": "bounded_static_basic_block_versioning",
                    "block": blk.label,
                    "versioned_block": new_label,
                    "predecessor": pe.src,
                    "param": bp,
                    "fold_to": chosen_edge.dst,
                    "branches_removed": 1,
                    "sbbv_versions": 1,
                    "cloned_instructions": len(blk.code_insts),
                    "dead_instructions_removed": dead_removed,
                    "description": (
                        f"SBBV-Lite specialized merge {blk.label} for pred "
                        f"{pe.src} (param {bp} tnum/range known); cloned as "
                        f"{new_label}, folded check to jump {chosen_edge.dst}"
                    ),
                }
            )
            break  # rebuild facts/cfg for next version
        if not applied_this_round:
            break
    return any_changed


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


def _propose_clif_rewrites_impl(
    fn_rec: Dict[str, Any] | ClifFunction | str,
    *,
    verify: bool = False,
    verifier: Any = None,
    enable_select: bool = True,
    enable_dominated: bool = True,
    enable_loop_hoist: bool = True,
    enable_load_cse: bool = True,
    enable_xblock_load_cse: Optional[bool] = None,
    enable_tag_propagation: bool = True,
    enable_overflow_elim: bool = True,
    enable_dead_prune: bool = True,
    enable_pow2: bool = True,
    enable_licm: bool = True,
    enable_signed_pow2: bool = True,
    enable_superblock: bool = True,
    enable_peephole: bool = True,
    enable_tnum: bool = True,
    enable_sbbv: bool = True,
    pass_config: Optional[Dict[str, Any]] = None,
    max_passes: int = 4,
) -> Dict[str, Any]:
    pc = _canonicalize_pass_config(pass_config)
    if "max_passes" in pc:
        max_passes = int(pc["max_passes"])
    if "select" in pc:
        enable_select = bool(pc["select"])
    if "tag_prop" in pc:
        v = bool(pc["tag_prop"])
        enable_tag_propagation = v
        enable_dominated = v
    if "dominated" in pc:
        enable_dominated = bool(pc["dominated"])
    if "loop_hoist" in pc:
        enable_loop_hoist = bool(pc["loop_hoist"])
    if "pow2" in pc:
        enable_pow2 = bool(pc["pow2"])
    if "load_cse" in pc:
        enable_load_cse = bool(pc["load_cse"])
    if "xblock_load_cse" in pc:
        enable_xblock_load_cse = bool(pc["xblock_load_cse"])
    if "licm" in pc:
        enable_licm = bool(pc["licm"])
    if "ovf_elim" in pc:
        enable_overflow_elim = bool(pc["ovf_elim"])
    if "dead_prune" in pc:
        enable_dead_prune = bool(pc["dead_prune"])
    if "signed_pow2" in pc:
        enable_signed_pow2 = bool(pc["signed_pow2"])
    if "superblock" in pc:
        enable_superblock = bool(pc["superblock"])
    if "peephole" in pc:
        enable_peephole = bool(pc["peephole"])
    if "tnum" in pc:
        enable_tnum = bool(pc["tnum"])
    if "sbbv" in pc:
        enable_sbbv = bool(pc["sbbv"])
    if enable_xblock_load_cse is None:
        enable_xblock_load_cse = enable_load_cse
    any_pass_enabled = bool(
        enable_select
        or enable_dominated
        or enable_loop_hoist
        or enable_load_cse
        or enable_xblock_load_cse
        or enable_tag_propagation
        or enable_overflow_elim
        or enable_dead_prune
        or enable_pow2
        or enable_licm
        or enable_signed_pow2
        or enable_superblock
        or enable_peephole
        or enable_tnum
        or enable_sbbv
    )
    parse_fn = parse_clif_function
    if isinstance(fn_rec, ClifFunction):
        orig_text = fn_rec.to_clif_ir()
        name = fn_rec.name
        fn_id = fn_rec.fn_id
        input_hash = sha256_clif_hash(orig_text)
    elif isinstance(fn_rec, str):
        orig_text = fn_rec.strip("\n")
        name = ""
        fn_id = ""
        input_hash = sha256_clif_hash(orig_text)
    else:
        if "clif_ir" not in fn_rec:
            raise ValueError("fn_rec missing required 'clif_ir' key")
        orig_text = fn_rec["clif_ir"].strip("\n")
        name = fn_rec.get("name", "")
        fn_id = fn_rec.get("fn_id", "")
        input_hash = fn_rec.get("clif_hash") or sha256_clif_hash(orig_text)
    if max_passes <= 0 or not any_pass_enabled:
        out_unchanged: Dict[str, Any] = {
            "fn_id": fn_id,
            "name": name,
            "clif_hash": input_hash,
            "clif_ir": orig_text,
            "rewrites_applied": [],
            "branches_removed": 0,
            "loads_removed": 0,
        }
        if verify:
            out_unchanged["verify"] = _call_verify_clif_equiv(
                orig_text, orig_text, verifier=verifier
            )
        return out_unchanged
    fn = parse_fn(orig_text, name=name, fn_id=fn_id)

    applied: List[Dict[str, Any]] = []
    changed_any = False
    if enable_dead_prune and max_passes > 0:
        if _prune_unreachable_blocks(fn, applied):
            changed_any = True
    facts: Optional[ValueFacts] = None
    cfg: Optional[Dict[str, Any]] = None
    checks: Optional[List[CheckInfo]] = None
    alias_keep: Set[str] = set()

    def ensure_facts() -> ValueFacts:
        nonlocal facts
        if facts is None:
            facts = ValueFacts(fn)
            alias_keep.update(facts.aliases.values())
        return facts

    def ensure_cfg() -> Dict[str, Any]:
        nonlocal cfg
        if cfg is None:
            cfg = _build_cfg(fn)
        return cfg

    def ensure_checks() -> List[CheckInfo]:
        nonlocal checks
        if checks is None:
            checks = _extract_checks(fn, ensure_facts())
        return checks

    def invalidate_facts() -> None:
        nonlocal facts, cfg, checks
        facts = None
        cfg = None
        checks = None

    def invalidate_facts_only() -> None:
        # Non-CFG-changing instruction rewrites keep the CFG/dominator data
        # valid (saves rebuilding huge dominator trees on multi-MB functions).
        nonlocal facts, checks
        facts = None
        checks = None

    def invalidate_cfg_checks() -> None:
        nonlocal cfg, checks
        cfg = None
        checks = None

    dce_clean = False
    dominated_changed = False

    # (a) Branch-diamond / constant-return tree -> branchless select (Pass A+G).
    if enable_select and max_passes > 0:
        if _rewrite_select_diamonds(fn, applied, ensure_facts(), ensure_cfg()):
            changed_any = True
            invalidate_facts()

    # (b) Dominated duplicate tag/value check elimination (Pass B).
    if enable_dominated and max_passes > 0:
        checks_cur = ensure_checks()
        if len(checks_cur) >= 2:
            cfg_cur = ensure_cfg()
            if _rewrite_dominated_duplicate_checks(
                fn, applied, ensure_facts(), cfg_cur, checks_cur, alias_keep
            ):
                changed_any = True
                # Dominated folding only swaps terminators; filtered checks, SSA
                # facts and the (slightly conservative) CFG remain sound for E/F.
                dominated_changed = True

    # (e) Global block-param tag-fact propagation + branch folding (Pass E).
    if enable_tag_propagation and max_passes > 0:
        ensure_facts()
        for _ in range(max_passes):
            checks_cur = ensure_checks()
            if not checks_cur:
                break
            cfg_cur = ensure_cfg()
            if not _rewrite_global_tag_propagation(
                fn, checks_cur, facts, cfg_cur, applied  # type: ignore[arg-type]
            ):
                break
            changed_any = True
            dce_clean = False
            # Only CFG edges changed (brif -> jump); old CFG dominance is a sound
            # conservative over-approximation for further folding/range analysis.
            checks = None

    if dominated_changed or changed_any:
        # Ensure loop versioning / LICM / range passes see exact CFG state after
        # branch folding and block-removing select rewrites.
        if enable_loop_hoist or enable_licm or enable_pow2 or enable_overflow_elim:
            invalidate_facts()

    # (c/I) Loop-header tag versioning: legacy simple hoist + generalized v3
    # multi-param / multi-block loop tag versioning. May apply to multiple
    # independent loops; iterate with a bounded pass count.
    if enable_loop_hoist and max_passes > 0:
        for _ in range(max(8, max_passes * 4)):
            f_cur = ensure_facts()
            cfg_cur = cfg if cfg is not None else ensure_cfg()
            checks_cur = ensure_checks()
            did = False
            if _rewrite_loop_tag_hoist(fn, applied, f_cur, cfg_cur, checks_cur):
                did = True
            elif _rewrite_loop_tag_versioning(
                fn, applied, f_cur, cfg_cur, checks_cur
            ):
                did = True
            if not did:
                break
            changed_any = True
            dce_clean = False
            invalidate_facts()

    # (K2) Loop-invariant pure code motion (LICM).
    if enable_licm and max_passes > 0:
        if _rewrite_loop_licm(fn, applied, ensure_facts(), ensure_cfg()):
            changed_any = True
            dce_clean = False
            invalidate_facts_only()

    # (d/K1) Intra-block + dominated cross-block duplicate load CSE.
    if enable_load_cse and max_passes > 0:
        if _rewrite_duplicate_loads(fn, applied, ensure_facts()):
            changed_any = True
            dce_clean = False
            invalidate_facts_only()
    if enable_xblock_load_cse and max_passes > 0:
        if _rewrite_cross_block_loads(
            fn, applied, ensure_facts(), ensure_cfg()
        ):
            changed_any = True
            dce_clean = False
            invalidate_facts_only()

    # (O) Linux eBPF tnum known-bits + coupled interval domain: fold decided
    # comparisons/branches and eliminate redundant mask operations.
    if enable_tnum and max_passes > 0:
        if _rewrite_tnum_pass(fn, applied):
            changed_any = True
            dce_clean = False
            invalidate_facts()

    _has_divrem = any(
        inst.op_base in ("sdiv", "srem")
        for blk in fn.blocks
        for inst in blk.code_insts
    )
    pow2_proved_ranges = False

    # (J) Non-negative power-of-two srem/sdiv strength reduction.
    if enable_pow2 and max_passes > 0 and _has_divrem:
        pow2_proved_ranges = True
        if _rewrite_pow2_div_rem(
            fn, ensure_facts(), ensure_cfg(), applied, use_tnum=enable_tnum
        ):
            changed_any = True
            dce_clean = False
            invalidate_facts_only()
            _has_divrem = any(
                inst.op_base in ("sdiv", "srem")
                for blk in fn.blocks
                for inst in blk.code_insts
            )

    # (M) Exact 64-bit signed power-of-two sdiv/srem (all i64 incl. negatives).
    # When Pass J already ran its interval prover, every remaining provably
    # non-negative site was already emitted via its 2-op fast path.
    if enable_signed_pow2 and max_passes > 0 and _has_divrem:
        if _rewrite_signed_pow2_div_rem(
            fn,
            ensure_facts(),
            ensure_cfg(),
            applied,
            prove_ranges=not pow2_proved_ranges,
        ):
            changed_any = True
            dce_clean = False
            invalidate_facts_only()

    # (f) Range-proven overflow-check elimination (Pass F).
    if enable_overflow_elim and max_passes > 0:
        _has_overflow = any(
            "overflow" in inst.opcode
            for blk in fn.blocks
            for inst in blk.code_insts
        )
        if _has_overflow and _rewrite_overflow_checks(
            fn, ensure_facts(), ensure_cfg(), applied, use_tnum=enable_tnum
        ):
            changed_any = True
            dce_clean = False
            invalidate_facts()

    # (P) Bounded SBBV-Lite: clone compact merge blocks for predecessors with
    # distinct known tag/tnum facts and fold their runtime tag check.
    if enable_sbbv and max_passes > 0:
        if _rewrite_sbbv_pass(fn, applied):
            changed_any = True
            dce_clean = False
            invalidate_facts()

    # (N2/N3) Trampoline threading + single-predecessor superblock merging,
    # then re-run intra-block load CSE on the newly formed straight-line blocks.
    if enable_superblock and max_passes > 0:
        if _rewrite_superblock_merge(fn, applied):
            changed_any = True
            dce_clean = False
            invalidate_facts()
            if enable_load_cse:
                if _rewrite_duplicate_loads(fn, applied, ensure_facts()):
                    changed_any = True
                    invalidate_facts_only()

    # (N1) Algebraic CLIF peepholes (after superblock merging + load CSE).
    if enable_peephole and max_passes > 0:
        if _rewrite_peepholes(fn, applied):
            changed_any = True
            dce_clean = False
            invalidate_facts_only()

    # (h) Dead unreachable block & dead pure instruction pruning (Pass H).
    if enable_dead_prune and max_passes > 0:
        if _prune_unreachable_blocks(fn, applied):
            changed_any = True
            dce_clean = False
            invalidate_facts()
        if not dce_clean:
            # DCE builds its own lightweight producer/def map (factoring in
            # current alias targets directly) without rescanning full ValueFacts.
            if dominated_changed:
                # Preserve v1 dominated-check rewrite list contract (dead chain
                # cleanup stays implicit; dead cold blocks are still reported).
                if _prune_dead_instructions(fn, None, None, None, compact=False):
                    changed_any = True
                    invalidate_facts_only()
            elif _prune_dead_instructions(fn, applied, None, None, compact=False):
                changed_any = True
                invalidate_facts_only()

    if changed_any:
        final_text = fn.to_clif_ir()
    else:
        final_text = orig_text
    branches_removed = sum(int(a.get("branches_removed", 0)) for a in applied)
    loads_removed = sum(int(a.get("loads_removed", 0)) for a in applied)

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


def propose_clif_rewrites(
    fn_rec: Dict[str, Any] | ClifFunction | str,
    *,
    verify: bool = False,
    verifier: Any = None,
    enable_select: bool = True,
    enable_dominated: bool = True,
    enable_loop_hoist: bool = True,
    enable_load_cse: bool = True,
    enable_xblock_load_cse: Optional[bool] = None,
    enable_tag_propagation: bool = True,
    enable_overflow_elim: bool = True,
    enable_dead_prune: bool = True,
    enable_pow2: bool = True,
    enable_licm: bool = True,
    enable_signed_pow2: bool = True,
    enable_superblock: bool = True,
    enable_peephole: bool = True,
    enable_tnum: bool = True,
    enable_sbbv: bool = True,
    pass_config: Optional[Dict[str, Any]] = None,
    max_passes: int = 4,
) -> Dict[str, Any]:
    """Propose structured CLIF rewrites for one function record.

    `pass_config` (optional) gates individual pass families for neural CLIF-JEPA
    selection: keys `select`, `tag_prop`, `loop_hoist`, `pow2`, `load_cse`,
    `xblock_load_cse`, `licm`, `ovf_elim`, `dead_prune`, `signed_pow2`,
    `superblock`, `peephole`, `tnum`, `sbbv` (all default True; `enable_*`
    aliases and `max_passes` are also accepted).

    Returns the exact `--clif-rewrites` JSONL schema:
      {"fn_id", "name", "clif_hash", "clif_ir", "rewrites_applied",
       "branches_removed", "loads_removed"}
    """
    was = gc.isenabled()
    if was:
        gc.disable()
    try:
        return _propose_clif_rewrites_impl(
            fn_rec,
            verify=verify,
            verifier=verifier,
            enable_select=enable_select,
            enable_dominated=enable_dominated,
            enable_loop_hoist=enable_loop_hoist,
            enable_load_cse=enable_load_cse,
            enable_xblock_load_cse=enable_xblock_load_cse,
            enable_tag_propagation=enable_tag_propagation,
            enable_overflow_elim=enable_overflow_elim,
            enable_dead_prune=enable_dead_prune,
            enable_pow2=enable_pow2,
            enable_licm=enable_licm,
            enable_signed_pow2=enable_signed_pow2,
            enable_superblock=enable_superblock,
            enable_peephole=enable_peephole,
            enable_tnum=enable_tnum,
            enable_sbbv=enable_sbbv,
            pass_config=pass_config,
            max_passes=max_passes,
        )
    finally:
        if was:
            gc.enable()


_PAR_RECS: Optional[Sequence[Any]] = None
_PAR_KW: Dict[str, Any] = {}
_PAR_CFGS: Optional[List[Optional[Dict[str, Any]]]] = None


def _parallel_rewrite_index(i: int) -> Dict[str, Any]:
    assert _PAR_RECS is not None
    if _PAR_CFGS is not None:
        kwargs = dict(_PAR_KW)
        base = kwargs.pop("pass_config", None)
        cfg_i = _PAR_CFGS[i]
        merged = _merge_pass_configs(base, cfg_i)
        if merged:
            kwargs["pass_config"] = merged
        return propose_clif_rewrites(_PAR_RECS[i], **kwargs)
    return propose_clif_rewrites(_PAR_RECS[i], **_PAR_KW)


def _resolve_per_fn_configs(
    records: Sequence[Any], per_fn_config: Any
) -> List[Optional[Dict[str, Any]]]:
    n = len(records)
    cfgs: List[Optional[Dict[str, Any]]] = [None] * n
    if per_fn_config is None:
        return cfgs
    if callable(per_fn_config):
        for i, rec in enumerate(records):
            try:
                c = per_fn_config(rec)
            except TypeError:
                try:
                    c = per_fn_config(rec, i)
                except TypeError:
                    c = per_fn_config(i)
            cfgs[i] = _canonicalize_pass_config(dict(c)) if c is not None else None
        return cfgs
    if isinstance(per_fn_config, dict):
        keys = set(per_fn_config.keys())
        # A mapping whose keys are pass names (or max_passes) is a global
        # pass_config. Accept both bare and enable_* aliases.
        if keys <= _PASS_CONFIG_RECOGNIZED_KEYS:
            g = _canonicalize_pass_config(dict(per_fn_config))
            for i in range(n):
                cfgs[i] = g
            return cfgs
        # Otherwise treat as lookup keyed by index / fn_id / name / hash.
        for i, rec in enumerate(records):
            if isinstance(rec, dict):
                lookup_keys: List[Any] = [
                    i,
                    str(i),
                    rec.get("fn_id"),
                    rec.get("name"),
                    rec.get("clif_hash"),
                ]
            else:
                lookup_keys = [
                    i,
                    str(i),
                    getattr(rec, "fn_id", None),
                    getattr(rec, "name", None),
                ]
            c = None
            for lk in lookup_keys:
                if lk is not None and lk in per_fn_config:
                    c = per_fn_config[lk]
                    break
            cfgs[i] = _canonicalize_pass_config(dict(c)) if isinstance(c, dict) else None
        return cfgs
    if isinstance(per_fn_config, (list, tuple)):
        if len(per_fn_config) != n:
            raise ValueError(
                f"per_fn_config sequence length {len(per_fn_config)} != {n}"
            )
        for i, c in enumerate(per_fn_config):
            cfgs[i] = _canonicalize_pass_config(dict(c)) if isinstance(c, dict) else None
        return cfgs
    raise TypeError(f"Unsupported per_fn_config type: {type(per_fn_config)!r}")


def rewrite_clif_records(
    records: Sequence[Any],
    *,
    workers: Optional[int] = None,
    per_fn_config: Any = None,
    **kwargs: Any,
) -> List[Dict[str, Any]]:
    """Rewrite a batch of records, optionally across forked worker processes.

    `per_fn_config` supports per-function pass-mask gating via:
      * callable(rec[, idx]) -> pass_config dict,
      * sequence of pass_config dicts aligned with `records`,
      * mapping lookup by index / fn_id / name / clif_hash, or
      * a global pass_config dict whose keys are PASS_CONFIG_KEYS (bare or
        `enable_*` aliases) plus optional `max_passes`.
    Order is preserved. Falls back to sequential rewriting on unsupported
    platforms or when the batch is tiny.
    """
    n = len(records)
    cfgs = _resolve_per_fn_configs(records, per_fn_config) if per_fn_config is not None else None
    if workers is None:
        workers = min(12, os.cpu_count() or 1)

    def _call_one(i: int) -> Dict[str, Any]:
        kw = dict(kwargs)
        base = kw.pop("pass_config", None)
        cfg_i = cfgs[i] if cfgs is not None else None
        merged = _merge_pass_configs(base, cfg_i)
        if merged:
            kw["pass_config"] = merged
        return propose_clif_rewrites(records[i], **kw)

    if n < 32 or workers <= 1:
        return [_call_one(i) for i in range(n)]
    try:
        import multiprocessing as mp

        if "fork" not in mp.get_all_start_methods():
            raise RuntimeError("fork unavailable")
        global _PAR_RECS, _PAR_KW, _PAR_CFGS
        _PAR_RECS = records
        _PAR_KW = dict(kwargs)
        _PAR_CFGS = cfgs
        ctx = mp.get_context("fork")
        # Small dynamic chunks keep huge single functions from straggling behind
        # a 50-record static chunk on the I/O wall of the process pool.
        chunksize = max(1, min(8, n // (workers * 16)))
        with ctx.Pool(processes=workers) as pool:
            out = list(pool.imap(_parallel_rewrite_index, range(n), chunksize=chunksize))
        _PAR_RECS = None
        _PAR_KW = {}
        _PAR_CFGS = None
        return out
    except Exception:
        _PAR_RECS = None
        _PAR_KW = {}
        _PAR_CFGS = None
        return [_call_one(i) for i in range(n)]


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
            if inst.is_alias or not inst.opcode:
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
        per_prog_summary: Dict[str, Dict[str, int]] = {}
        t0 = time.perf_counter()
        rewritten = rewrite_clif_records(records, verify=args.verify)
        for idx, (rec, res) in enumerate(zip(records, rewritten)):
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
                    "overflow_checks_eliminated": 0,
                    "tnum_folds": 0,
                    "tnum_mask_elim": 0,
                    "sbbv_versions": 0,
                    "dead_cold_blocks_removed": 0,
                    "dead_blocks_removed": 0,
                    "dead_instructions_removed": 0,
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
            ps["overflow_checks_eliminated"] += sum(
                int(a.get("overflow_checks_eliminated", 0))
                for a in res["rewrites_applied"]
            )
            ps["tnum_folds"] += sum(
                int(a.get("tnum_folds", 0)) for a in res["rewrites_applied"]
            )
            ps["tnum_mask_elim"] += sum(
                int(a.get("tnum_mask_elim", 0)) for a in res["rewrites_applied"]
            )
            ps["sbbv_versions"] += sum(
                int(a.get("sbbv_versions", 0)) for a in res["rewrites_applied"]
            )
            ps["dead_cold_blocks_removed"] += sum(
                int(a.get("cold_blocks_removed", 0))
                for a in res["rewrites_applied"]
            )
            for a in res["rewrites_applied"]:
                br = a.get("blocks_removed", 0)
                ps["dead_blocks_removed"] += len(br) if isinstance(br, list) else int(br)
            ps["dead_instructions_removed"] += sum(
                int(a.get("dead_instructions_removed", 0))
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
                f"{'BrRem':>5} | {'LdRem':>5} | {'TagElim':>7} | {'TagHoist':>8} | "
                f"{'OvfRem':>6} | {'TnumFold':>8} | {'TnumMask':>8} | {'SBBV':>4} | "
                f"{'ColdBlk':>7} | {'DeadInst':>8}"
            )
            for p in [x for x, _ in BENCHMARK_PROGRAMS] + sorted(per_prog_summary):
                if p not in per_prog_summary:
                    continue
                st = per_prog_summary[p]
                print(
                    f"{p:<14} | {st['functions']:>4} | {st['functions_rewritten']:>7} | "
                    f"{st['rewrites']:>8} | {st['branches_removed']:>5} | "
                    f"{st['loads_removed']:>5} | {st['tag_checks_eliminated']:>7} | "
                    f"{st['tag_checks_hoisted']:>8} | {st['overflow_checks_eliminated']:>6} | "
                    f"{st['tnum_folds']:>8} | {st['tnum_mask_elim']:>8} | {st['sbbv_versions']:>4} | "
                    f"{st['dead_cold_blocks_removed']:>7} | {st['dead_instructions_removed']:>8}"
                )
            if args.rewrites_out:
                print(f"Wrote --clif-rewrites JSONL -> {args.rewrites_out}")


if __name__ == "__main__":
    main()
