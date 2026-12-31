"""CLIF-G-JEPA: Generalized Arbitrary-CLIF Foundation Architecture.

Builds the next-generation general-purpose CLIF foundation stack on top of the
CLIF-JEPA v5 codebase:

  1. `canonicalize_clif_v2`: alias-resolving, RPO/SSA-normalizing CLIF Canon v2
     preserving arbitrary Cranelift 0.139 input (Milo, Wasmtime, rustc_codegen_cranelift,
     SIMD, arbitrary calling conventions), with structured CFG edge types, natural loop
     depths, cold-block flags, and cheap backward-liveness register-pressure features.
     Alias lines (`vN -> vM`, ~42% of Milo CLIF lines) are fully resolved and dropped.
  2. `ClifTokenizerV2`: full Cranelift 0.139 vocabulary (all 164 opcodes, scalar + SIMD
     vector types, calling conventions, memflags/trap codes, relative block/def-distance
     buckets, deterministic `OOV_0..OOV_31` hash fallback -> 0.00% UNK on arbitrary CLIF).
  3. `ClifGraphJepaModel` (CLIF-G-JEPA): hierarchical Level-1 per-block token encoder
     (2-layer Transformer with overlapping chunk pooling => ZERO token truncation) +
     Level-2 CFG Graph Transformer over blocks with learnable edge-type/same-loop/backedge
     attention bias + structural/register-pressure features + attention readout + hot
     non-cold pooled vector + CostHead + 11-action ActionConditionedDeltaPredictor +
     InverseDynamicsHead (IDM) + VICReg anti-collapse + representation health telemetry +
     BenefitHead.
  4. Strict Leave-One-Program-Out (LOPO) local RTX 3050 ablation (`--lopo-eval`):
     trains on 10 Milo programs and validates on 2 completely unseen held-out programs
     (`bzip2_main`, `json_fast`), comparing:
       - matched No-JEPA static-feature MLP,
       - flat 256-token ClifJepaModel baseline,
       - CLIF Canon v2 + ClifTokenizerV2 + CLIF-G-JEPA (+ IDM + VICReg).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import re
import time
from collections import defaultdict, deque
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from model.clif_jepa import (
    CLIF_ACTION_NAMES,
    CLIF_REWRITE_KIND_TO_ACTION_NAME,
    CLIF_V4_ACTION_NAMES,
    MAIN_REPO,
    NUM_CLIF_V4_ACTIONS,
    REPO_ROOT,
    REWRITE_KIND_TO_CLIF_V4_ACTION,
    STATIC_FEATURE_NAMES,
    ClifJepaModel,
    ClifTokenizer,
    NoJepaClifBaseline,
    _action_vec_from_rewrites,
    _action_vec_v4_from_rewrites,
    _benefit_loss,
    _binary_metrics,
    _clif_stats_from_ir,
    _compute_auroc,
    _compute_cost_benefit_metrics,
    _cost_loss,
    _load_clif_jepa_model,
    _pairwise_acc_np,
    _pairwise_ranking_loss,
    _resolve_device,
    _static_feats_from_stats,
    default_clif_v5_config,
    resolve_clif_dir,
)
from model.clif_superopt import (
    parse_clif_function,
    rewrite_clif_records,
    sha256_clif_hash,
)

# ---------------------------------------------------------------------------
# Full Cranelift 0.139.0 instruction, type, calling-convention & flag vocabulary
# ---------------------------------------------------------------------------

CRANELIFT_139_OPCODES: Tuple[str, ...] = (
    "atomic_cas", "atomic_load", "atomic_rmw", "atomic_store", "avg_round", "band", "bitcast", "bitrev",
    "bitselect", "blendv", "bmask", "bnot", "bor", "br_table", "brif", "bswap",
    "bxor", "call", "call_indirect", "ceil", "cls", "clz", "ctz", "debugtrap",
    "dynamic_stack_addr", "extract_vector", "extractlane", "f128const", "f16const", "f32const", "f64const", "fabs",
    "fadd", "fcmp", "fcopysign", "fcvt_from_sint", "fcvt_from_uint", "fcvt_to_sint", "fcvt_to_sint_sat", "fcvt_to_uint",
    "fcvt_to_uint_sat", "fdemote", "fdiv", "fence", "floor", "fma", "fmax", "fmin",
    "fmul", "fneg", "fpromote", "fsub", "func_addr", "fvdemote", "fvpromote_low", "get_exception_handler_address",
    "get_frame_pointer", "get_pinned_reg", "get_return_address", "get_stack_pointer", "iabs", "iadd", "iadd_pairwise", "icmp",
    "iconcat", "iconst", "imul", "ineg", "insertlane", "interrupt_poll", "ireduce", "ishl",
    "isplit", "istore16", "istore32", "istore8", "isub", "jump", "load", "nearest",
    "nop", "popcnt", "return", "return_call", "return_call_indirect", "rotl", "rotr", "sadd_overflow",
    "sadd_overflow_cin", "sadd_sat", "scalar_to_vector", "sdiv", "select", "select_spectre_guard", "sequence_point", "set_pinned_reg",
    "sextend", "shuffle", "sload16", "sload16x4", "sload32", "sload32x2", "sload8", "sload8x8",
    "smax", "smin", "smul_overflow", "smulhi", "snarrow", "splat", "sqmul_round_sat", "sqrt",
    "srem", "sshr", "ssub_overflow", "ssub_overflow_bin", "ssub_sat", "stack_addr", "stack_switch", "store",
    "swiden_high", "swiden_low", "swizzle", "symbol_value", "tls_value", "trap", "trapnz", "trapz",
    "trunc", "try_call", "try_call_indirect", "uadd_overflow", "uadd_overflow_cin", "uadd_overflow_trap", "uadd_sat", "udiv",
    "uextend", "uload16", "uload16x4", "uload32", "uload32x2", "uload8", "uload8x8", "umax",
    "umin", "umul_overflow", "umulhi", "unarrow", "urem", "ushr", "usub_overflow", "usub_overflow_bin",
    "usub_sat", "uunarrow", "uwiden_high", "uwiden_low", "vall_true", "vany_true", "vconst", "vhigh_bits",
    "x86_cvtt2dq", "x86_pmaddubsw", "x86_pmulhrsw", "x86_pshufb",
)
assert len(CRANELIFT_139_OPCODES) == 164 and len(set(CRANELIFT_139_OPCODES)) == 164

# Legacy/helper pseudo-opcodes kept for broad tool compatibility (Milo older
# dumps and synthetic test CLIF).
EXTRA_OPCODE_TOKENS: Tuple[str, ...] = (
    "stack_load",
    "stack_store",
    "sdiv_opt",
    "explicit_slot",
    "jump_table",
    "block_address",
    "symbol",
    "fn",
    "add",
    "sub",
    "and",
    "nand",
    "or",
    "xor",
    "xchg",
)
CLIF_OPCODE_TOKENS_V2: Tuple[str, ...] = CRANELIFT_139_OPCODES + EXTRA_OPCODE_TOKENS


def _build_scalar_type_tokens() -> Tuple[str, ...]:
    ints = tuple(f"i{b}" for b in (8, 16, 32, 64, 128))
    floats = tuple(f"f{b}" for b in (16, 32, 64, 128))
    bools = tuple(f"b{b}" for b in (1, 8, 16, 32, 64, 128))
    return ints + floats + bools


def _build_vector_type_tokens() -> Tuple[str, ...]:
    lanes: List[Tuple[str, int]] = [
        *[(f"i{b}", b) for b in (8, 16, 32, 64, 128)],
        *[(f"f{b}", b) for b in (16, 32, 64, 128)],
    ]
    fixed: List[str] = []
    dynamic: List[str] = []
    for total_bits in (16, 32, 64, 128, 256, 512):
        vec_bytes = total_bits // 8
        for prefix, lane_bits in lanes:
            lane_bytes = lane_bits // 8
            if lane_bytes == 0 or lane_bytes >= vec_bytes:
                continue
            lanes_count = vec_bytes // lane_bytes
            name = f"{prefix}x{lanes_count}"
            if name not in fixed:
                fixed.append(name)
            dyn = f"{name}xN"
            if dyn not in dynamic:
                dynamic.append(dyn)
    return tuple(fixed) + tuple(dynamic)


SCALAR_TYPE_TOKENS: Tuple[str, ...] = _build_scalar_type_tokens()
VECTOR_TYPE_TOKENS: Tuple[str, ...] = _build_vector_type_tokens()
TYPE_TOKENS_V2: Tuple[str, ...] = SCALAR_TYPE_TOKENS + VECTOR_TYPE_TOKENS

CALL_CONV_TOKENS: Tuple[str, ...] = (
    "system_v",
    "tail",
    "fast",
    "preserve_all",
    "windows_fastcall",
    "apple_aarch64",
    "winch",
    "probestack",
)

COND_TOKENS_V2: Tuple[str, ...] = (
    "eq",
    "ne",
    "slt",
    "sle",
    "sgt",
    "sge",
    "ult",
    "ule",
    "ugt",
    "uge",
    "ord",
    "uno",
    "one",
    "ueq",
    "lt",
    "le",
    "gt",
    "ge",
    "not",
)

MEMFLAG_TRAP_TOKENS: Tuple[str, ...] = (
    "notrap",
    "aligned",
    "align",
    "readonly",
    "can_move",
    "little",
    "big",
    "volatile",
    "heap",
    "colocated",
    "table",
    "vmctx",
    "stack",
    "stk_ovf",
    "heap_oob",
    "int_ovf",
    "int_divz",
    "bad_toint",
)

CONST_TOKENS_V2: Tuple[str, ...] = (
    "C_0",
    "C_1",
    "C_2",
    "C_4",
    "C_8",
    "C_POW2",
    "C_SMALL_POS",
    "C_LARGE_POS",
    "C_NEG",
    "C_FLOAT",
)

BLOCK_TARGET_TOKENS: Tuple[str, ...] = (
    "BLK_SELF",
    "BLK_NEXT",
    "BLK_FWD_NEAR",
    "BLK_FWD_FAR",
    "BLK_BACK_NEAR",
    "BLK_BACK_FAR",
)

DEF_DIST_TOKENS: Tuple[str, ...] = (
    "DEF_DIST_1",
    "DEF_DIST_2",
    "DEF_DIST_3",
    "DEF_DIST_4",
    "DEF_DIST_5",
    "DEF_DIST_6",
    "DEF_DIST_7",
    "DEF_DIST_8",
    "DEF_DIST_8PLUS",
)

PARAM_BUCKET_TOKENS: Tuple[str, ...] = (
    "PARAM_0",
    "PARAM_1",
    "PARAM_2",
    "PARAM_3",
    "PARAM_4",
    "PARAM_5",
    "PARAM_6",
    "PARAM_7",
    "PARAM_7PLUS",
)

VALUE_FALLBACK_TOKENS: Tuple[str, ...] = (
    "V_PARAM",
    "V_LOCAL_NEAR",
    "V_LOCAL_FAR",
)

STRUCT_TOKENS_V2: Tuple[str, ...] = (
    "BLOCK",
    "BLOCK_COLD",
    "PARAM",
    "ALIAS",
    "FUNC",
    "FN_REF",
    "EXT_REF",
    "GLOBAL_REF",
    "SIG_DECL",
    "STACK_SLOT",
    "JUMP_TABLE",
    "SYM_DECL",
    "TRAP_USER",
    "SYSTEM_V",
)

SPECIAL_TOKENS_V2: Tuple[str, ...] = ("PAD", "BOS", "EOS", "UNK")
OOV_TOKENS: Tuple[str, ...] = tuple(f"OOV_{i}" for i in range(32))

CLIF_V2_BASE_TOKENS: Tuple[str, ...] = (
    SPECIAL_TOKENS_V2
    + STRUCT_TOKENS_V2
    + CLIF_OPCODE_TOKENS_V2
    + TYPE_TOKENS_V2
    + CALL_CONV_TOKENS
    + COND_TOKENS_V2
    + MEMFLAG_TRAP_TOKENS
    + CONST_TOKENS_V2
    + BLOCK_TARGET_TOKENS
    + DEF_DIST_TOKENS
    + PARAM_BUCKET_TOKENS
    + VALUE_FALLBACK_TOKENS
    + OOV_TOKENS
)

# Sanity: deterministic, duplicate-free, within the 512-token budget.
if len(set(CLIF_V2_BASE_TOKENS)) != len(CLIF_V2_BASE_TOKENS):
    _dups = [t for t in set(CLIF_V2_BASE_TOKENS) if CLIF_V2_BASE_TOKENS.count(t) > 1]
    raise AssertionError(f"duplicate CLIF-V2 token(s): {_dups}")
if len(CLIF_V2_BASE_TOKENS) > 512:
    raise AssertionError(
        f"CLIF-V2 alphabet {len(CLIF_V2_BASE_TOKENS)} exceeds vocab_size=512"
    )

_TYPE_TOKEN_SET_V2 = set(TYPE_TOKENS_V2)
_CALL_CONV_SET_V2 = set(CALL_CONV_TOKENS)
_OPCODE_TOKEN_SET_V2 = set(CLIF_OPCODE_TOKENS_V2)
_CONST_TOKEN_NAMES = set(CONST_TOKENS_V2)

_INT_LITERAL_RE_V2 = re.compile(r"^[+-]?(?:0x[0-9a-fA-F_]+|\d[\d_]*)$")
_FLOAT_LITERAL_RE_V2 = re.compile(
    r"^[+-]?(?:(?:\d+\.\d*|\.\d+)(?:[eE][+-]?\d+)?|\d+[eE][+-]?\d+)$"
)
_VAR_RE = re.compile(r"\bv(\d+)\b")
_BLOCK_TOKEN_RE = re.compile(r"\bblock(\d+)\b")
_CANON_BLOCK_LABEL_RE = re.compile(r"^b(\d+)$")
_PREF_REF_RE = re.compile(r"\b(sig|gv|ss|jt|fn)(\d+)\b")
_USEREXT_RE = re.compile(r"\buserextname\d+\b")
_INLINE_EXT_RE = re.compile(r"\bu[01]:\d+\b")

_TOKEN_SCAN_RE = re.compile(
    r"\bv\d+\b"
    r"|\bb\d+\b"
    r"|\bblock\d+\b"
    r"|\bext\d+\b"
    r"|\bg\d+\b"
    r"|\bsig\d+\b"
    r"|\bss\d+\b"
    r"|\bjt\d+\b"
    r"|\bfn\d+\b"
    r"|\bgv\d+\b"
    r"|\buserextname\d+\b"
    r"|\bu[01]:\d+\b"
    r"|[+-]?(?:(?:\d+\.\d*|\.\d+)(?:[eE][+-]?\d+)?|\d+[eE][+-]?\d+)"
    r"|[+-]?0x[0-9a-fA-F_]+"
    r"|[+-]?\d[\d_]*"
    r"|[A-Za-z_][A-Za-z0-9_]*"
    r"|->"
    r"|[^\s,()\[\]{}]+"
)
_PUNCT_ONLY = set("(),[]{}:+-=>=.")


def _parse_int_literal_v2(text: str) -> Optional[int]:
    t = text.strip().replace("_", "")
    if not t:
        return None
    try:
        return int(t, 0)
    except ValueError:
        try:
            return int(t, 10)
        except ValueError:
            return None


def _const_bucket_name(value: int) -> str:
    if value == 0:
        return "C_0"
    if value == 1:
        return "C_1"
    if value == 2:
        return "C_2"
    if value == 4:
        return "C_4"
    if value == 8:
        return "C_8"
    if value < 0:
        return "C_NEG"
    if (value & (value - 1)) == 0:
        return "C_POW2"
    if value <= 255:
        return "C_SMALL_POS"
    return "C_LARGE_POS"


def _block_target_bucket(
    cur_idx: int, target_idx: int, near_window: int = 8
) -> str:
    if target_idx == cur_idx:
        return "BLK_SELF"
    if target_idx == cur_idx + 1:
        return "BLK_NEXT"
    if target_idx > cur_idx:
        dist = target_idx - cur_idx
        return "BLK_FWD_NEAR" if dist <= near_window else "BLK_FWD_FAR"
    dist = cur_idx - target_idx
    return "BLK_BACK_NEAR" if dist <= near_window else "BLK_BACK_FAR"


def _def_dist_bucket(dist: int) -> str:
    if dist <= 0:
        return "DEF_DIST_8PLUS"
    if dist >= 8:
        return "DEF_DIST_8PLUS"
    return f"DEF_DIST_{dist}"


def _param_bucket_name(index: int) -> str:
    if index >= 7:
        return "PARAM_7PLUS"
    return f"PARAM_{index}"


# ---------------------------------------------------------------------------
# Canonical CLIF v2 data model
# ---------------------------------------------------------------------------


@dataclass
class CFGEdge:
    target: int
    kind: str  # jump | true | false | br_table | fallthrough | backedge

    def to_dict(self) -> Dict[str, Any]:
        return {"target": int(self.target), "kind": self.kind}


@dataclass
class CanonicalInst:
    """Structured canonical CLIF instruction."""

    opcode: str
    full_opcode: str
    type_suffixes: List[str] = field(default_factory=list)
    results: List[str] = field(default_factory=list)
    operands_text: str = ""
    operand_kinds: List[str] = field(default_factory=list)
    immediate_buckets: List[str] = field(default_factory=list)
    memflags: List[str] = field(default_factory=list)
    callconv: Optional[str] = None
    used_values: List[str] = field(default_factory=list)
    is_terminator: bool = False
    is_call: bool = False
    is_load: bool = False
    is_store: bool = False
    is_branch: bool = False
    def_pos: int = 0
    text: str = ""


@dataclass
class CanonicalBlock:
    index: int
    label: str
    orig_label: str
    params: List[Tuple[str, str]] = field(default_factory=list)  # (vN, type)
    instructions: List[CanonicalInst] = field(default_factory=list)
    successors: List[CFGEdge] = field(default_factory=list)
    predecessors: List[int] = field(default_factory=list)
    is_cold: bool = False
    loop_depth: int = 0  # capped 0, 1, 2+
    loop_depth_raw: int = 0
    is_loop_header: bool = False
    loop_id: int = -1  # innermost natural loop header index, -1 if none
    live_in_count: int = 0
    live_out_count: int = 0
    peak_live_values: int = 0
    num_insts: int = 0
    num_calls: int = 0
    num_loads: int = 0
    num_stores: int = 0
    num_branches: int = 0

    @property
    def in_degree(self) -> int:
        return len(self.predecessors)

    @property
    def out_degree(self) -> int:
        return len(self.successors)

    @property
    def edge_kinds(self) -> List[str]:
        return [e.kind for e in self.successors]

    def to_feature_dict(self) -> Dict[str, float]:
        return {
            "num_insts": float(self.num_insts),
            "is_cold": 1.0 if self.is_cold else 0.0,
            "loop_depth": float(self.loop_depth),
            "is_loop_header": 1.0 if self.is_loop_header else 0.0,
            "peak_live": float(self.peak_live_values),
            "live_in": float(self.live_in_count),
            "live_out": float(self.live_out_count),
            "num_calls": float(self.num_calls),
            "num_loads": float(self.num_loads),
            "num_stores": float(self.num_stores),
            "num_branches": float(self.num_branches),
            "in_degree": float(self.in_degree),
            "out_degree": float(self.out_degree),
        }


@dataclass
class CanonicalClif:
    function_name: str
    param_types: List[str]
    return_types: List[str]
    callconv: str
    preamble: List[str]
    blocks: List[CanonicalBlock]
    canonical_ir: str
    alias_lines_removed: int
    orig_line_count: int
    orig_token_count: int
    canonical_token_count: int
    token_savings: int
    token_savings_pct: float
    num_blocks: int
    num_insts: int
    num_calls: int
    num_loads: int
    num_stores: int
    num_branches: int
    peak_live_max: int
    value_def_order: Dict[str, int] = field(default_factory=dict, repr=False)
    value_param_index: Dict[str, int] = field(default_factory=dict, repr=False)
    block_label_to_index: Dict[str, int] = field(default_factory=dict, repr=False)

    @property
    def ir(self) -> str:
        return self.canonical_ir

    @property
    def token_length_savings(self) -> int:
        return self.token_savings

    @property
    def token_length_savings_pct(self) -> float:
        return self.token_savings_pct


# ---------------------------------------------------------------------------
# Canonicalizer: alias resolution + RPO SSA/block normalization + CFG features
# ---------------------------------------------------------------------------

_RAW_BLOCK_HDR_RE = re.compile(
    r"^(block\d+)(?:\(([^)]*)\))?(\s+cold)?\s*:\s*$"
)
_RAW_ALIAS_RE = re.compile(r"^v(\d+)\s*->\s*v(\d+)\s*$")
_DECL_RE = re.compile(r"^(sig|gv|ss|jt|fn)(\d+)\s*=\s*(.*)$")

_TERMINATOR_OPS = frozenset(
    {
        "jump",
        "brif",
        "br_table",
        "return",
        "return_call",
        "return_call_indirect",
        "trap",
        "debugtrap",
        "try_call",
        "try_call_indirect",
    }
)
_BRANCH_OPS = frozenset({"jump", "brif", "br_table"})
_CALL_OPS = frozenset(
    {
        "call",
        "call_indirect",
        "return_call",
        "return_call_indirect",
        "try_call",
        "try_call_indirect",
    }
)
_LOAD_OPS = frozenset({"load", "uload8", "uload16", "uload32", "uload8x8", "uload16x4", "uload32x2", "sload8", "sload16", "sload32", "sload8x8", "sload16x4", "sload32x2", "atomic_load", "stack_load"})
_STORE_OPS = frozenset({"store", "istore8", "istore16", "istore32", "atomic_store", "stack_store"})
_BRANCH_COUNT_OPS = frozenset({"brif", "br_table"})


def _split_top_level_v2(text: str, sep: str = ",") -> List[str]:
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
    tail = text[start:].strip()
    if tail:
        parts.append(tail)
    return parts


def _parse_function_header_v2(line: str) -> Tuple[str, List[str], List[str], str]:
    s = line.strip()
    if not s.startswith("function "):
        return "fn", [], [], "system_v"
    body = s[len("function ") :].strip()
    if body.endswith("{"):
        body = body[:-1].strip()
    p_open = body.find("(")
    if p_open < 0:
        return "fn", [], [], "system_v"
    depth = 0
    p_close = -1
    for i in range(p_open, len(body)):
        ch = body[i]
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth == 0:
                p_close = i
                break
    if p_close < 0:
        return "fn", [], [], "system_v"
    params_str = body[p_open + 1 : p_close].strip()
    param_types = [
        p.strip()
        for p in _split_top_level_v2(params_str, ",")
        if p.strip()
    ]
    rest = body[p_close + 1 :].strip()
    return_types: List[str] = []
    callconv = "system_v"
    if rest.startswith("->"):
        rest = rest[2:].strip()
        # Last whitespace-separated word may be calling convention.
        m = re.search(r"\s+([a-z_]+)$", rest)
        if m is not None and m.group(1) in _CALL_CONV_SET_V2:
            callconv = m.group(1)
            rest = rest[: m.start()].strip()
        return_types = [
            p.strip()
            for p in _split_top_level_v2(rest, ",")
            if p.strip()
        ]
    else:
        for cc in CALL_CONV_TOKENS:
            if rest == cc or rest.endswith(" " + cc):
                callconv = cc
                break
    return "fn", param_types, return_types, callconv


@dataclass
class _RawInst:
    results: List[str]
    full_opcode: str
    opcode: str
    suffixes: List[str]
    operands: str


@dataclass
class _RawBlock:
    orig_label: str
    params: List[Tuple[str, str]]
    cold: bool
    instructions: List[_RawInst] = field(default_factory=list)


def _analyze_operands_v2(text: str) -> Tuple[List[str], List[str], List[str], Optional[str]]:
    kinds: List[str] = []
    imm_buckets: List[str] = []
    memflags: List[str] = []
    callconv: Optional[str] = None
    for m in _TOKEN_SCAN_RE.finditer(text):
        tok = m.group(0)
        if not tok or tok == "->":
            continue
        if tok.startswith("v") and tok[1:].isdigit():
            kinds.append("value")
        elif tok.startswith("b") and tok[1:].isdigit():
            kinds.append("block")
        elif tok.startswith("block") and tok[6:].isdigit():
            kinds.append("block")
        elif tok.startswith(("ext", "fn", "gv", "sig", "ss", "jt", "g")) and any(c.isdigit() for c in tok):
            if tok.startswith("sig"):
                kinds.append("sig")
            elif tok.startswith("ss"):
                kinds.append("stack_slot")
            elif tok.startswith("jt"):
                kinds.append("jump_table")
            elif tok.startswith(("ext", "fn")):
                kinds.append("ext")
            else:
                kinds.append("global")
        elif tok.startswith("u0:") or tok.startswith("u1:") or (
            tok.startswith("user") and tok[4:].isdigit()
        ):
            kinds.append("ext")
        elif tok in MEMFLAG_TRAP_TOKENS:
            kinds.append("flag")
            if tok in ("notrap", "aligned", "readonly", "can_move", "little", "big", "volatile", "heap", "table", "vmctx", "stack"):
                memflags.append(tok)
        elif tok in _CALL_CONV_SET_V2:
            kinds.append("callconv")
            callconv = tok
        elif tok in COND_TOKENS_V2:
            kinds.append("cond")
        elif tok in _TYPE_TOKEN_SET_V2:
            kinds.append("type")
        elif _INT_LITERAL_RE_V2.match(tok):
            val = _parse_int_literal_v2(tok)
            if val is None:
                kinds.append("const")
            else:
                kinds.append("const")
                imm_buckets.append(_const_bucket_name(val))
        elif _FLOAT_LITERAL_RE_V2.match(tok) or tok.lower() in ("nan", "inf", "-inf", "+inf"):
            kinds.append("const")
            imm_buckets.append("C_FLOAT")
        elif all(ch in _PUNCT_ONLY for ch in tok):
            continue
        else:
            kinds.append("word")
    return kinds, imm_buckets, memflags, callconv


def _resolve_alias_map(alias_map: Dict[str, str]) -> Dict[str, str]:
    resolved: Dict[str, str] = {}
    for start in alias_map:
        if start in resolved:
            continue
        seen = set()
        cur = start
        chain: List[str] = []
        while cur in alias_map and cur not in seen:
            seen.add(cur)
            chain.append(cur)
            nxt = alias_map[cur]
            if nxt in resolved:
                cur = resolved[nxt]
                break
            cur = nxt
        for node in chain:
            resolved[node] = cur
    return resolved


def canonicalize_clif_v2(clif_ir: str) -> CanonicalClif:
    """Canonicalize arbitrary Cranelift CLIF into alias-free RPO `CLIF Canon v2`.

    Resolves transitive `vN -> vM` aliases and drops alias lines, renumbers
    canonical SSA values (`v0, v1, ...`) and RPO block labels (`b0, b1, ...`),
    normalizes external symbols to `ext0, ext1, ...`, strips comments, and
    extracts structured per-block CFG/loop/cold/liveness/register-pressure info.
    """
    raw_text = clif_ir or ""
    orig_token_count = len(raw_text.split())
    cleaned_lines: List[str] = []
    for raw_line in raw_text.splitlines():
        s = raw_line
        if ";" in s:
            s = s.split(";", 1)[0]
        s = s.strip()
        if not s:
            continue
        cleaned_lines.append(s)
    orig_line_count = len(cleaned_lines)

    function_name = "fn"
    param_types: List[str] = []
    return_types: List[str] = []
    callconv = "system_v"
    preamble_raw: List[str] = []
    raw_blocks: List[_RawBlock] = []
    alias_map: Dict[str, str] = {}
    alias_lines_removed = 0
    seen_block = False
    cur_block: Optional[_RawBlock] = None
    i = 0
    n_lines = len(cleaned_lines)
    while i < n_lines:
        s = cleaned_lines[i]
        i += 1
        if s == "}":
            continue
        if s.startswith("function ") and not seen_block:
            # Header may wrap lines until `{`.
            while "{" not in s and i < n_lines:
                s = s + " " + cleaned_lines[i]
                i += 1
            _name, param_types, return_types, callconv = _parse_function_header_v2(s)
            function_name = "fn"
            continue
        bm = _RAW_BLOCK_HDR_RE.match(s)
        if bm is not None:
            label = bm.group(1)
            params: List[Tuple[str, str]] = []
            inner = bm.group(2) or ""
            if inner:
                for part in _split_top_level_v2(inner, ","):
                    part = part.strip()
                    if not part:
                        continue
                    if ":" in part:
                        vpart, typart = part.split(":", 1)
                        vm = _VAR_RE.match(vpart.strip())
                        if vm is not None:
                            params.append((f"v{vm.group(1)}", typart.strip()))
                        else:
                            params.append((vpart.strip(), typart.strip()))
                    else:
                        params.append((part.strip(), "i64"))
            cur_block = _RawBlock(
                orig_label=label,
                params=params,
                cold=bool(bm.group(3)),
            )
            raw_blocks.append(cur_block)
            seen_block = True
            continue
        if not seen_block or cur_block is None:
            preamble_raw.append(s)
            continue
        am = _RAW_ALIAS_RE.match(s)
        if am is not None:
            alias_map[f"v{am.group(1)}"] = f"v{am.group(2)}"
            alias_lines_removed += 1
            continue
        # Instruction line: assignment or terminator.
        if "=" in s:
            lhs, rhs = s.split("=", 1)
            lhs = lhs.strip()
            results = [f"v{m}" for m in re.findall(r"\bv(\d+)\b", lhs)]
            rhs_body = rhs.strip() if results else s
        else:
            results = []
            rhs_body = s
        if not rhs_body:
            continue
        parts = rhs_body.split(None, 1)
        full_op = parts[0].strip()
        operands = parts[1].strip() if len(parts) > 1 else ""
        if not full_op or full_op in ("{", "}"):
            continue
        op_parts = full_op.split(".")
        base_op = op_parts[0]
        suffixes = op_parts[1:]
        cur_block.instructions.append(
            _RawInst(
                results=results,
                full_opcode=full_op,
                opcode=base_op,
                suffixes=suffixes,
                operands=operands,
            )
        )

    resolved_alias = _resolve_alias_map(alias_map)

    def resolve_v(raw_v: str) -> str:
        return resolved_alias.get(raw_v, raw_v)

    # ---- Raw CFG edges ---------------------------------------------------
    nb = len(raw_blocks)
    raw_label_index = {b.orig_label: idx for idx, b in enumerate(raw_blocks)}
    raw_edges: List[List[Tuple[int, str]]] = [[] for _ in range(nb)]
    for idx, blk in enumerate(raw_blocks):
        edges_i: List[Tuple[int, str]] = []
        last = blk.instructions[-1] if blk.instructions else None
        base = last.opcode if last is not None else ""
        if last is not None and (base in _TERMINATOR_OPS or base in _BRANCH_OPS):
            refs = re.findall(r"\bblock\d+\b", last.operands)
            if base == "jump" and refs:
                t0 = raw_label_index.get(refs[0])
                if t0 is not None:
                    edges_i.append((t0, "jump"))
            elif base == "brif":
                if len(refs) >= 1:
                    t0 = raw_label_index.get(refs[0])
                    if t0 is not None:
                        edges_i.append((t0, "true"))
                if len(refs) >= 2:
                    t1 = raw_label_index.get(refs[1])
                    if t1 is not None:
                        edges_i.append((t1, "false"))
            elif base == "br_table":
                seen_t = set()
                for r in refs:
                    t = raw_label_index.get(r)
                    if t is not None and t not in seen_t:
                        seen_t.add(t)
                        edges_i.append((t, "br_table"))
            elif refs:
                # try_call etc: conditional blocks (true/false or jump)
                seen_t = set()
                for ridx, r in enumerate(refs):
                    t = raw_label_index.get(r)
                    if t is not None and t not in seen_t:
                        seen_t.add(t)
                        kind = "true" if ridx == 0 else ("false" if ridx == 1 else "br_table")
                        edges_i.append((t, kind))
        elif idx + 1 < nb:
            edges_i.append((idx + 1, "fallthrough"))
        raw_edges[idx] = edges_i

    # ---- Reverse postorder (RPO) block ordering --------------------------
    if nb > 0:
        visited = [False] * nb
        postorder: List[int] = []
        succ_raw = [[t for t, _ in raw_edges[v]] for v in range(nb)]
        stack: List[Tuple[int, int]] = [(0, 0)]
        visited[0] = True
        while stack:
            v, it = stack[-1]
            if it < len(succ_raw[v]):
                w = succ_raw[v][it]
                stack[-1] = (v, it + 1)
                if not visited[w]:
                    visited[w] = True
                    stack.append((w, 0))
            else:
                postorder.append(v)
                stack.pop()
        rpo = list(reversed(postorder))
        for idx in range(nb):
            if not visited[idx]:
                rpo.append(idx)
    else:
        rpo = []
    new_idx_of_raw = {raw_i: new_i for new_i, raw_i in enumerate(rpo)}
    raw_label_to_canon = {
        raw_blocks[raw_i].orig_label: f"b{new_i}"
        for raw_i, new_i in new_idx_of_raw.items()
    }
    canon_label_to_idx = {f"b{i}": i for i in range(nb)}

    # ---- Preamble declaration canonicalization maps ----------------------
    sig_map: Dict[str, str] = {}
    gv_map: Dict[str, str] = {}
    ss_map: Dict[str, str] = {}
    jt_map: Dict[str, str] = {}
    fn_map: Dict[str, str] = {}
    declared: List[Tuple[str, str, str]] = []  # (prefix, old_id, rhs)
    for line in preamble_raw:
        m = _DECL_RE.match(line)
        if m is not None:
            prefix, num, rhs = m.group(1), m.group(2), m.group(3).strip()
            old_id = f"{prefix}{num}"
            declared.append((prefix, old_id, rhs))
    for prefix, old_id, _rhs in declared:
        # Pass 1: assign canonical fn/ext ids first, then others.
        if prefix == "fn" and old_id not in fn_map:
            fn_map[old_id] = f"ext{len(fn_map)}"
    for prefix, old_id, _rhs in declared:
        if prefix == "sig" and old_id not in sig_map:
            sig_map[old_id] = f"sig{len(sig_map)}"
        elif prefix == "gv" and old_id not in gv_map:
            gv_map[old_id] = f"g{len(gv_map)}"
        elif prefix == "ss" and old_id not in ss_map:
            ss_map[old_id] = f"ss{len(ss_map)}"
        elif prefix == "jt" and old_id not in jt_map:
            jt_map[old_id] = f"jt{len(jt_map)}"
    symbol_map: Dict[str, str] = {}
    ext_seq = len(fn_map)
    for _prefix, _old_id, rhs in declared:
        if rhs.startswith("symbol "):
            sym = rhs.split(None, 1)[1].strip().split()[0]
            if sym not in symbol_map:
                symbol_map[sym] = f"ext{ext_seq}"
                ext_seq += 1
    # Also normalize any bare userextname* references seen anywhere.
    for m in _USEREXT_RE.finditer(raw_text):
        tok = m.group(0)
        if tok not in symbol_map:
            symbol_map[tok] = f"ext{ext_seq}"
            ext_seq += 1

    def pref_repl(m: re.Match) -> str:
        prefix = m.group(1)
        old = f"{prefix}{m.group(2)}"
        if prefix == "sig":
            return sig_map.get(old, old)
        if prefix == "gv":
            return gv_map.get(old, old)
        if prefix == "ss":
            return ss_map.get(old, old)
        if prefix == "jt":
            return jt_map.get(old, old)
        if prefix == "fn":
            return fn_map.get(old, old)
        return old

    def block_repl(m: re.Match) -> str:
        return raw_label_to_canon.get(m.group(0), m.group(0))

    def static_ref_subst(text: str) -> str:
        text = _PREF_REF_RE.sub(pref_repl, text)
        text = _USEREXT_RE.sub(lambda m: symbol_map.get(m.group(0), "ext_ref"), text)
        text = _INLINE_EXT_RE.sub("ext_ref", text)
        text = _BLOCK_TOKEN_RE.sub(block_repl, text)
        return text

    preamble_canon: List[str] = []
    for line in preamble_raw:
        m = _DECL_RE.match(line)
        if m is None:
            preamble_canon.append(static_ref_subst(line))
            continue
        prefix, num, rhs = m.group(1), m.group(2), m.group(3).strip()
        old_id = f"{prefix}{num}"
        if prefix == "fn":
            sig_refs = re.findall(r"\bsig\d+\b", rhs)
            sig_ref = pref_repl(re.match(r"(sig)(\d+)", sig_refs[0])) if sig_refs else ""
            colocated = "colocated" in rhs.split()
            parts = [fn_map[old_id], "="]
            if colocated:
                parts.append("colocated")
            parts.append("fn")
            if sig_ref:
                parts.append(sig_ref)
            preamble_canon.append(" ".join(parts))
        elif prefix == "gv":
            canon_id = gv_map[old_id]
            if rhs.startswith("symbol "):
                sym = rhs.split(None, 1)[1].strip().split()[0]
                target = symbol_map.get(sym, "ext_ref")
                preamble_canon.append(f"{canon_id} = symbol {target}")
            else:
                preamble_canon.append(
                    f"{canon_id} = {static_ref_subst(rhs)}"
                )
        elif prefix == "sig":
            canon_id = sig_map[old_id]
            # Normalize inner whitespace & substitute any refs.
            rhs_norm = re.sub(r"\s+", " ", rhs).strip()
            preamble_canon.append(f"{canon_id} = {static_ref_subst(rhs_norm)}")
        elif prefix == "ss":
            canon_id = ss_map[old_id]
            rhs_norm = re.sub(r"\s+", " ", static_ref_subst(rhs)).strip()
            preamble_canon.append(f"{canon_id} = {rhs_norm}")
        elif prefix == "jt":
            canon_id = jt_map[old_id]
            rhs_norm = re.sub(r"\s+", " ", static_ref_subst(rhs)).strip()
            preamble_canon.append(f"{canon_id} = {rhs_norm}")
        else:
            preamble_canon.append(static_ref_subst(line))

    # ---- Collect canonical SSA definitions in RPO order ------------------
    raw_def_to_canon: Dict[str, str] = {}
    value_def_order: Dict[str, int] = {}
    value_param_index: Dict[str, int] = {}
    def_seq = 0
    for raw_i in rpo:
        blk = raw_blocks[raw_i]
        for pidx, (rv, _ty) in enumerate(blk.params):
            if rv not in raw_def_to_canon:
                cname = f"v{def_seq}"
                def_seq += 1
                raw_def_to_canon[rv] = cname
                value_def_order[cname] = def_seq - 1
                value_param_index[cname] = pidx
        for inst in blk.instructions:
            for rv in inst.results:
                if rv not in raw_def_to_canon:
                    cname = f"v{def_seq}"
                    def_seq += 1
                    raw_def_to_canon[rv] = cname
                    value_def_order[cname] = def_seq - 1

    fallback_counter = [def_seq]

    def canon_value(raw_v: str) -> str:
        resolved = resolve_v(raw_v)
        cname = raw_def_to_canon.get(resolved)
        if cname is None:
            cname = f"v{fallback_counter[0]}"
            fallback_counter[0] += 1
            raw_def_to_canon[resolved] = cname
            value_def_order[cname] = fallback_counter[0] - 1
        return cname

    def var_repl(m: re.Match) -> str:
        return canon_value(m.group(0))

    def operands_subst(text: str) -> str:
        text = static_ref_subst(text)
        text = _VAR_RE.sub(var_repl, text)
        return text

    # ---- Build canonical blocks/instructions -----------------------------
    canon_blocks: List[CanonicalBlock] = []
    cursor_pos = 0
    for new_i, raw_i in enumerate(rpo):
        raw_blk = raw_blocks[raw_i]
        label = f"b{new_i}"
        params: List[Tuple[str, str]] = []
        for pidx, (rv, ty) in enumerate(raw_blk.params):
            cname = canon_value(rv)
            params.append((cname, ty))
            value_param_index.setdefault(cname, pidx)
        insts: List[CanonicalInst] = []
        for r_inst in raw_blk.instructions:
            results = [canon_value(rv) for rv in r_inst.results]
            operands = operands_subst(r_inst.operands)
            full_op = r_inst.full_opcode
            base = r_inst.opcode
            suffixes = list(r_inst.suffixes)
            kinds, imm_buckets, memflags, cc = _analyze_operands_v2(operands)
            used_vals = [canon_value(f"v{m.group(1)}") for m in _VAR_RE.finditer(operands)]
            is_term = base in _TERMINATOR_OPS
            is_call = base in _CALL_OPS
            is_load = base in _LOAD_OPS
            is_store = base in _STORE_OPS
            is_branch = base in _BRANCH_OPS or base in ("return", "return_call", "return_call_indirect", "trap")
            lhs_part = ", ".join(results) + " = " if results else ""
            text = f"{lhs_part}{full_op}" + (f" {operands}" if operands else "")
            inst = CanonicalInst(
                opcode=base,
                full_opcode=full_op,
                type_suffixes=suffixes,
                results=results,
                operands_text=operands,
                operand_kinds=kinds,
                immediate_buckets=imm_buckets,
                memflags=memflags,
                callconv=cc,
                used_values=used_vals,
                is_terminator=is_term,
                is_call=is_call,
                is_load=is_load,
                is_store=is_store,
                is_branch=is_branch,
                def_pos=cursor_pos,
                text=text,
            )
            if results:
                for rv in results:
                    value_def_order[rv] = cursor_pos
                    cursor_pos += 1
            insts.append(inst)
        num_calls = sum(1 for x in insts if x.is_call)
        num_loads = sum(1 for x in insts if x.is_load)
        num_stores = sum(1 for x in insts if x.is_store)
        num_branches = sum(1 for x in insts if x.opcode in _BRANCH_COUNT_OPS)
        cblk = CanonicalBlock(
            index=new_i,
            label=label,
            orig_label=raw_blk.orig_label,
            params=params,
            instructions=insts,
            is_cold=raw_blk.cold,
            num_insts=len(insts),
            num_calls=num_calls,
            num_loads=num_loads,
            num_stores=num_stores,
            num_branches=num_branches,
        )
        canon_blocks.append(cblk)

    # ---- Canonical CFG successors, backedges, natural loops --------------
    for raw_i in rpo:
        new_i = new_idx_of_raw[raw_i]
        edges: List[CFGEdge] = []
        for tgt_raw, kind in raw_edges[raw_i]:
            tgt_new = new_idx_of_raw[tgt_raw]
            edges.append(CFGEdge(target=tgt_new, kind=kind))
        canon_blocks[new_i].successors = edges

    # DFS classify backedges (target on current DFS stack) and rewrite edge kind.
    if nb > 0:
        color = [0] * nb
        back_edges: List[Tuple[int, int, int]] = []

        def push_dfs(start: int) -> None:
            stack_frames: List[List[int]] = [[start, 0]]
            color[start] = 1
            while stack_frames:
                frame = stack_frames[-1]
                u, ei = frame[0], frame[1]
                succ = canon_blocks[u].successors
                if ei < len(succ):
                    frame[1] += 1
                    edge = succ[ei]
                    v = edge.target
                    if color[v] == 1:
                        edge.kind = "backedge"
                        back_edges.append((u, v, ei))
                    elif color[v] == 0:
                        color[v] = 1
                        stack_frames.append([v, 0])
                else:
                    color[u] = 2
                    stack_frames.pop()

        push_dfs(0)
        for start in range(nb):
            if color[start] == 0:
                push_dfs(start)

    # Pred lists from final edges.
    for blk in canon_blocks:
        for e in blk.successors:
            if 0 <= e.target < nb:
                canon_blocks[e.target].predecessors.append(blk.index)

    # Natural loops from classified backedges.
    loop_sets: List[Tuple[int, set]] = []  # (header, node set)
    if nb > 0:
        preds = [list(b.predecessors) for b in canon_blocks]
        for tail, header, _ei in back_edges:
            nodes = {header}
            work = [tail]
            while work:
                cur = work.pop()
                if cur in nodes:
                    continue
                nodes.add(cur)
                if cur == header:
                    continue
                for pr in preds[cur]:
                    if pr not in nodes:
                        work.append(pr)
            loop_sets.append((header, nodes))
    headers = {h for h, _ in loop_sets}
    for blk in canon_blocks:
        depth = sum(1 for _h, nodes in loop_sets if blk.index in nodes)
        blk.loop_depth_raw = depth
        blk.loop_depth = min(depth, 2)
        blk.is_loop_header = blk.index in headers
        containing = [(len(nodes), h) for h, nodes in loop_sets if blk.index in nodes]
        if containing:
            containing.sort()
            blk.loop_id = containing[0][1]

    # ---- Cheap backward liveness approximation (Python int bitsets) ------
    val_to_bit: Dict[str, int] = {}

    def _vbit(name: str) -> int:
        b = val_to_bit.get(name)
        if b is None:
            b = 1 << len(val_to_bit)
            val_to_bit[name] = b
        return b

    block_uses: List[int] = [0] * nb
    block_defs: List[int] = [0] * nb
    for idx, blk in enumerate(canon_blocks):
        defs = 0
        uses = 0
        for pname, _ty in blk.params:
            defs |= _vbit(pname)
        for inst in blk.instructions:
            for v in inst.used_values:
                vb = _vbit(v)
                if not (defs & vb):
                    uses |= vb
            for r in inst.results:
                defs |= _vbit(r)
        block_uses[idx] = uses
        block_defs[idx] = defs

    live_in: List[int] = [0] * nb
    live_out: List[int] = [0] * nb
    max_iters = 8 if nb > 512 else max(8, min(64, nb + 2))
    succ_ids = [
        [e.target for e in blk.successors if 0 <= e.target < nb]
        for blk in canon_blocks
    ]
    if nb > 0:
        for _it in range(max_iters):
            changed = False
            for idx in range(nb - 1, -1, -1):
                out_bits = 0
                for t in succ_ids[idx]:
                    out_bits |= live_in[t]
                in_bits = block_uses[idx] | (out_bits & ~block_defs[idx])
                if out_bits != live_out[idx] or in_bits != live_in[idx]:
                    live_out[idx] = out_bits
                    live_in[idx] = in_bits
                    changed = True
            if not changed:
                break

    for idx, blk in enumerate(canon_blocks):
        li_cnt = live_in[idx].bit_count()
        lo_cnt = live_out[idx].bit_count()
        blk.live_in_count = li_cnt
        blk.live_out_count = lo_cnt
        live = live_out[idx]
        peak = lo_cnt
        for inst in reversed(blk.instructions):
            for r in inst.results:
                live &= ~val_to_bit[r]
            for v in inst.used_values:
                live |= val_to_bit[v]
            cur_cnt = live.bit_count()
            if cur_cnt > peak:
                peak = cur_cnt
        if li_cnt > peak:
            peak = li_cnt
        blk.peak_live_values = peak

    # ---- Canonical header / text assembly --------------------------------
    fn_params_str = ", ".join(param_types)
    header = f"function {function_name}({fn_params_str})"
    if return_types:
        header += " -> " + ", ".join(return_types)
    header += f" {callconv} {{"
    out_lines: List[str] = [header]
    for line in preamble_canon:
        out_lines.append(f"    {line}")
    if preamble_canon:
        out_lines.append("")
    for blk in canon_blocks:
        if blk.params:
            pstr = ", ".join(f"{v}: {ty}" for v, ty in blk.params)
            hdr = f"{blk.label}({pstr}):"
        else:
            hdr = f"{blk.label}:"
        if blk.is_cold:
            hdr = hdr[:-1] + " cold:" if hdr.endswith(":") else hdr + " cold:"
        out_lines.append(hdr)
        for inst in blk.instructions:
            out_lines.append(f"    {inst.text}")
        out_lines.append("")
    out_lines.append("}")
    canonical_ir = "\n".join(out_lines).strip() + "\n"
    canonical_token_count = len(canonical_ir.split())
    token_savings = max(0, orig_token_count - canonical_token_count)
    token_savings_pct = (
        round(100.0 * token_savings / orig_token_count, 4)
        if orig_token_count > 0
        else 0.0
    )
    total_calls = sum(b.num_calls for b in canon_blocks)
    total_loads = sum(b.num_loads for b in canon_blocks)
    total_stores = sum(b.num_stores for b in canon_blocks)
    total_branches = sum(b.num_branches for b in canon_blocks)
    total_insts = sum(b.num_insts for b in canon_blocks)
    peak_live_max = max((b.peak_live_values for b in canon_blocks), default=0)

    return CanonicalClif(
        function_name=function_name,
        param_types=param_types,
        return_types=return_types,
        callconv=callconv,
        preamble=preamble_canon,
        blocks=canon_blocks,
        canonical_ir=canonical_ir,
        alias_lines_removed=alias_lines_removed,
        orig_line_count=orig_line_count,
        orig_token_count=orig_token_count,
        canonical_token_count=canonical_token_count,
        token_savings=token_savings,
        token_savings_pct=token_savings_pct,
        num_blocks=nb,
        num_insts=total_insts,
        num_calls=total_calls,
        num_loads=total_loads,
        num_stores=total_stores,
        num_branches=total_branches,
        peak_live_max=peak_live_max,
        value_def_order=value_def_order,
        value_param_index=value_param_index,
        block_label_to_index=canon_label_to_idx,
    )


# ---------------------------------------------------------------------------
# ClifTokenizerV2 (general Cranelift 0.139 vocabulary, vocab_size=512)
# ---------------------------------------------------------------------------


class ClifTokenizerV2:
    """Full Cranelift 0.139 general-purpose CLIF tokenizer (`vocab_size=512`).

    Covers all 164 Cranelift 0.139 opcodes, scalar + SIMD vector types, all 8
    calling conventions, memflags/trap codes, relative block-target buckets
    (`BLK_SELF`/`BLK_NEXT`/`BLK_FWD_*`/`BLK_BACK_*`), relative SSA def-use
    distance buckets (`DEF_DIST_1..8+` / `PARAM_0..7+`), and deterministic
    `OOV_0..OOV_31` hash fallback tokens (never emits `UNK` on arbitrary CLIF).
    """

    def __init__(self, max_len: Optional[int] = None, vocab_size: int = 512):
        assert len(CLIF_V2_BASE_TOKENS) <= vocab_size, (
            f"CLIF-V2 alphabet {len(CLIF_V2_BASE_TOKENS)} exceeds vocab_size={vocab_size}"
        )
        self.max_len = None if max_len is None else int(max_len)
        self.vocab_size = int(vocab_size)
        self.vocab: List[str] = list(CLIF_V2_BASE_TOKENS)
        self.token_to_id: Dict[str, int] = {
            tok: i for i, tok in enumerate(self.vocab)
        }
        for tok, alias in (
            ("PAD", "<PAD>"),
            ("BOS", "<BOS>"),
            ("EOS", "<EOS>"),
            ("UNK", "<UNK>"),
        ):
            self.token_to_id.setdefault(alias, self.token_to_id[tok])
        self.tok2id = self.token_to_id
        self.id_to_token = {i: tok for i, tok in enumerate(self.vocab)}
        self.id2tok = self.id_to_token
        self.pad_id = self.token_to_id["PAD"]
        self.bos_id = self.token_to_id["BOS"]
        self.eos_id = self.token_to_id["EOS"]
        self.unk_id = self.token_to_id["UNK"]
        self.oov_ids: Tuple[int, ...] = tuple(
            self.token_to_id[f"OOV_{i}"] for i in range(32)
        )
        self.oov_id_set = set(self.oov_ids)

    # -- helpers ------------------------------------------------------------
    def _oov_id(self, word: str) -> int:
        digest = hashlib.sha256(word.encode("utf-8", errors="replace")).digest()
        return self.oov_ids[int.from_bytes(digest[:4], "big") % len(self.oov_ids)]

    def _word_or_oov(self, word: str) -> int:
        if not word:
            return self.oov_ids[0]
        tid = self.token_to_id.get(word)
        if tid is not None:
            return tid
        if word in ("nan", "inf", "-inf", "+inf", "NaN", "Inf"):
            return self.token_to_id["C_FLOAT"]
        if word.startswith("user") and word[4:].isdigit():
            return self.token_to_id["TRAP_USER"]
        # Alias spellings for legacy/structural tokens.
        if word.startswith("userextname"):
            return self.token_to_id["EXT_REF"]
        if word in ("block", "blocklabel"):
            return self.token_to_id["BLOCK"]
        return self._oov_id(word)

    def _type_or_oov(self, text: str) -> int:
        t = text.strip()
        tid = self.token_to_id.get(t)
        if tid is not None:
            return tid
        if t in ("", "()"):
            return self.token_to_id["PAD"]
        return self._oov_id(t)

    def _const_token_id(self, value: int) -> int:
        return self.token_to_id[_const_bucket_name(value)]

    def _value_bucket_id(
        self,
        tok: str,
        *,
        value_def_order: Optional[Dict[str, int]],
        value_param_index: Optional[Dict[str, int]],
        current_def_order: Optional[int],
    ) -> int:
        if value_param_index and tok in value_param_index:
            return self.token_to_id[
                _param_bucket_name(int(value_param_index[tok]))
            ]
        if (
            value_def_order
            and current_def_order is not None
            and tok in value_def_order
        ):
            dist = int(current_def_order) - int(value_def_order[tok])
            return self.token_to_id[_def_dist_bucket(dist)]
        # Fallback buckets for raw/non-canonical text.
        if tok and tok[1:].isdigit():
            num = int(tok[1:])
            return self.token_to_id["V_PARAM" if num < 8 else "V_LOCAL_FAR"]
        return self.token_to_id["V_LOCAL_NEAR"]

    def _tokenize_text(
        self,
        text: str,
        *,
        current_block_idx: Optional[int] = None,
        total_blocks: Optional[int] = None,
        block_map: Optional[Dict[str, int]] = None,
        value_def_order: Optional[Dict[str, int]] = None,
        value_param_index: Optional[Dict[str, int]] = None,
        current_def_order: Optional[int] = None,
        in_operands: bool = False,
    ) -> List[int]:
        out: List[int] = []
        if not text:
            return out
        t2i = self.token_to_id
        for m in _TOKEN_SCAN_RE.finditer(text):
            tok = m.group(0)
            if not tok or tok == "->":
                continue
            if tok.startswith("v") and tok[1:].isdigit():
                out.append(
                    self._value_bucket_id(
                        tok,
                        value_def_order=value_def_order,
                        value_param_index=value_param_index,
                        current_def_order=current_def_order,
                    )
                )
                continue
            if tok.startswith("block") and tok[5:].isdigit():
                # Raw block name; canonicalize via block map if available.
                cname = tok
                if block_map is not None and tok in block_map:
                    cname = f"b{block_map[tok]}"
                if (
                    block_map is not None
                    and current_block_idx is not None
                    and total_blocks is not None
                ):
                    m_c = _CANON_BLOCK_LABEL_RE.match(cname)
                    if m_c is not None:
                        tgt = int(m_c.group(1))
                        out.append(
                            t2i[
                                _block_target_bucket(
                                    current_block_idx, tgt
                                )
                            ]
                        )
                        continue
                out.append(t2i["BLOCK"])
                continue
            if tok.startswith("b") and tok[1:].isdigit():
                # In operand context canonical block labels win; otherwise bool
                # type tokens (`b1`, `b8`, `b16`, ...) win.
                is_block_label = (
                    block_map is not None and tok in block_map
                )
                if is_block_label and (
                    in_operands or tok not in t2i
                ):
                    tgt = int(block_map[tok])
                    if current_block_idx is not None and total_blocks is not None:
                        out.append(
                            t2i[_block_target_bucket(current_block_idx, tgt)]
                        )
                    else:
                        out.append(t2i["BLOCK"])
                    continue
                if tok in t2i:
                    out.append(t2i[tok])
                    continue
                out.append(self._oov_id(tok))
                continue
            if tok.startswith(("ext", "fn")) and any(c.isdigit() for c in tok):
                out.append(t2i["EXT_REF"])
                continue
            if tok.startswith("userextname") or tok.startswith(("u0:", "u1:")):
                out.append(t2i["EXT_REF"])
                continue
            if tok.startswith("gv") and tok[2:].isdigit():
                out.append(t2i["GLOBAL_REF"])
                continue
            if tok.startswith("g") and tok[1:].isdigit():
                out.append(t2i["GLOBAL_REF"])
                continue
            if tok.startswith("sig") and tok[3:].isdigit():
                out.append(t2i["SIG_DECL"])
                continue
            if tok.startswith("ss") and tok[2:].isdigit():
                out.append(t2i["STACK_SLOT"])
                continue
            if tok.startswith("jt") and tok[2:].isdigit():
                out.append(t2i["JUMP_TABLE"])
                continue
            if tok.startswith("user") and tok[4:].isdigit():
                out.append(t2i["TRAP_USER"])
                continue
            if _INT_LITERAL_RE_V2.match(tok):
                val = _parse_int_literal_v2(tok)
                if val is None:
                    out.append(t2i["C_LARGE_POS"])
                else:
                    out.append(self._const_token_id(val))
                continue
            if _FLOAT_LITERAL_RE_V2.match(tok) or tok.lower() in (
                "nan",
                "inf",
                "-inf",
                "+inf",
            ):
                out.append(t2i["C_FLOAT"])
                continue
            if tok in t2i:
                out.append(t2i[tok])
                continue
            if all(ch in _PUNCT_ONLY for ch in tok):
                continue
            # Deterministic hash-bucket OOV fallback => ZERO UNK emissions.
            out.append(self._oov_id(tok))
        return out

    def _encode_instruction_tokens(
        self,
        inst: CanonicalInst,
        blk: CanonicalBlock,
        canon: CanonicalClif,
    ) -> List[int]:
        out: List[int] = []
        out.append(self._word_or_oov(inst.opcode))
        for suf in inst.type_suffixes:
            if suf in self.token_to_id:
                out.append(self.token_to_id[suf])
            else:
                out.append(self._word_or_oov(suf))
        if inst.operands_text:
            out.extend(
                self._tokenize_text(
                    inst.operands_text,
                    current_block_idx=blk.index,
                    total_blocks=canon.num_blocks,
                    block_map=canon.block_label_to_index,
                    value_def_order=canon.value_def_order,
                    value_param_index=canon.value_param_index,
                    current_def_order=inst.def_pos,
                    in_operands=True,
                )
            )
        return out

    def _encode_block_tokens(
        self,
        blk: CanonicalBlock,
        canon: CanonicalClif,
        *,
        include_bos_eos: bool = True,
    ) -> List[int]:
        out: List[int] = [self.bos_id] if include_bos_eos else []
        out.append(
            self.token_to_id["BLOCK_COLD" if blk.is_cold else "BLOCK"]
        )
        for pidx, (_vname, ty) in enumerate(blk.params):
            out.append(self.token_to_id["PARAM"])
            out.append(self._type_or_oov(ty))
            out.append(self.token_to_id[_param_bucket_name(pidx)])
        for inst in blk.instructions:
            out.extend(self._encode_instruction_tokens(inst, blk, canon))
        if include_bos_eos:
            out.append(self.eos_id)
        return out

    def encode_blocks(self, canon: CanonicalClif) -> List[List[int]]:
        """Tokenize each canonical block separately (zero truncation).

        Returns a list `[tokens_b0, tokens_b1, ...]`; each block sequence is
        `BOS ... EOS` and is never truncated.  Long blocks are chunk-pooled by
        `ClifGraphJepaModel` with overlapping chunks.
        """
        return [
            self._encode_block_tokens(blk, canon, include_bos_eos=True)
            for blk in canon.blocks
        ]

    def encode_canonical(
        self, canon: CanonicalClif, max_len: Optional[int] = None
    ) -> List[int]:
        t2i = self.token_to_id
        out: List[int] = [self.bos_id]
        out.append(t2i["FUNC"])
        for ty in canon.param_types:
            out.append(self._type_or_oov(ty))
        for ty in canon.return_types:
            out.append(self._type_or_oov(ty))
        if canon.callconv in t2i:
            out.append(t2i[canon.callconv])
        else:
            out.append(self._oov_id(canon.callconv))
        for line in canon.preamble:
            if "jump_table" in line:
                out.extend(
                    self._tokenize_text(
                        line,
                        current_block_idx=0,
                        total_blocks=max(canon.num_blocks, 1),
                        block_map=canon.block_label_to_index,
                    )
                )
            else:
                out.extend(self._tokenize_text(line))
        for blk in canon.blocks:
            out.extend(
                self._encode_block_tokens(blk, canon, include_bos_eos=False)
            )
        out.append(self.eos_id)
        limit = self.max_len if max_len is None else int(max_len)
        if limit is not None:
            if len(out) > limit:
                out = out[:limit]
                if limit >= 2:
                    out[-1] = self.eos_id
            elif limit >= 2 and len(out) == 1:
                out.append(self.eos_id)
        return out

    def encode(
        self, clif_ir: str, max_len: Optional[int] = None
    ) -> List[int]:
        """Canonicalize arbitrary CLIF and return full (alias-free) tokens.

        No truncation by default (`max_len=None`); pass an explicit `max_len`
        only when a flat fixed-length sequence is desired.
        """
        canon = canonicalize_clif_v2(clif_ir)
        return self.encode_canonical(canon, max_len=max_len)

    def decode(self, ids: Sequence[int]) -> List[str]:
        out: List[str] = []
        for i in ids:
            ii = int(i)
            if ii == self.pad_id:
                continue
            out.append(self.id_to_token.get(ii, "OOV_0"))
        return out


# ---------------------------------------------------------------------------
# Graph/Block feature & collation utilities
# ---------------------------------------------------------------------------

NUM_ACTIONS_GRAPH: int = NUM_CLIF_V4_ACTIONS

BLOCK_FEATURE_NAMES: Tuple[str, ...] = (
    "log1p_insts",
    "is_cold",
    "loop_depth",
    "is_loop_header",
    "log1p_peak_live",
    "log1p_live_in",
    "log1p_live_out",
    "log1p_num_calls",
    "log1p_num_loads",
    "log1p_num_stores",
    "log1p_num_branches",
    "log1p_in_degree",
    "log1p_out_degree",
)
NUM_BLOCK_FEATURES: int = len(BLOCK_FEATURE_NAMES)

EDGE_TYPE_NAMES: Tuple[str, ...] = (
    "none",
    "jump",
    "true",
    "false",
    "br_table",
    "fallthrough",
    "backedge",
)
EDGE_TYPE_TO_ID: Dict[str, int] = {
    name: i for i, name in enumerate(EDGE_TYPE_NAMES)
}

STATIC_FEATURE_NAMES_V2: Tuple[str, ...] = STATIC_FEATURE_NAMES + (
    "peak_live_max",
)


def block_features_from_canonical(canon: CanonicalClif) -> np.ndarray:
    rows: List[List[float]] = []
    for blk in canon.blocks:
        rows.append(
            [
                math.log1p(max(0.0, float(blk.num_insts))),
                1.0 if blk.is_cold else 0.0,
                float(blk.loop_depth),
                1.0 if blk.is_loop_header else 0.0,
                math.log1p(max(0.0, float(blk.peak_live_values))),
                math.log1p(max(0.0, float(blk.live_in_count))),
                math.log1p(max(0.0, float(blk.live_out_count))),
                math.log1p(max(0.0, float(blk.num_calls))),
                math.log1p(max(0.0, float(blk.num_loads))),
                math.log1p(max(0.0, float(blk.num_stores))),
                math.log1p(max(0.0, float(blk.num_branches))),
                math.log1p(max(0.0, float(blk.in_degree))),
                math.log1p(max(0.0, float(blk.out_degree))),
            ]
        )
    if not rows:
        return np.zeros((0, NUM_BLOCK_FEATURES), dtype=np.float32)
    return np.asarray(rows, dtype=np.float32)


def _split_tokens_into_chunks(
    tokens: Sequence[int], max_block_tokens: int = 64
) -> List[List[int]]:
    """Split a block token sequence into overlapping chunks (no token dropped)."""
    toks = list(tokens)
    if not toks:
        return [[]]
    if len(toks) <= max_block_tokens:
        return [toks]
    stride = max(1, max_block_tokens // 2)
    starts = list(range(0, max(1, len(toks) - max_block_tokens) + 1, stride))
    last = len(toks) - max_block_tokens
    if not starts or starts[-1] != last:
        starts.append(last)
    return [toks[s : s + max_block_tokens] for s in starts]


def preprocess_canonical_graph(
    canon: CanonicalClif,
    tokenizer: ClifTokenizerV2,
    *,
    max_block_tokens: int = 64,
) -> Dict[str, Any]:
    """Tokenize + featurize a canonical CLIF graph for CLIF-G-JEPA."""
    block_tokens = tokenizer.encode_blocks(canon)
    chunks: List[List[int]] = []
    chunk_block_counts: List[int] = []
    for seq in block_tokens:
        blk_chunks = _split_tokens_into_chunks(seq, max_block_tokens)
        chunks.extend(blk_chunks)
        chunk_block_counts.append(len(blk_chunks))
    edges: List[Tuple[int, int, int]] = []
    loop_ids: List[int] = []
    for blk in canon.blocks:
        loop_ids.append(int(blk.loop_id))
        for e in blk.successors:
            if 0 <= e.target < canon.num_blocks:
                edges.append(
                    (
                        int(blk.index),
                        int(e.target),
                        int(EDGE_TYPE_TO_ID.get(e.kind, 0)),
                    )
                )
    return {
        "num_blocks": canon.num_blocks,
        "block_tokens": block_tokens,
        "block_chunks": chunks,
        "chunk_block_counts": chunk_block_counts,
        "block_features": block_features_from_canonical(canon),
        "edges": edges,
        "loop_ids": loop_ids,
        "max_token_len": max((len(s) for s in block_tokens), default=0),
    }


def collate_graph_examples(
    examples: Sequence[Dict[str, Any]],
    *,
    graph_key: str = "graph_orig",
    device: Optional[Union[str, torch.device]] = None,
    max_block_tokens: int = 64,
) -> Dict[str, Any]:
    """Collate a batch of examples' canonical block graphs into padded tensors.

    Uses pre-chunked block token sequences (`chunk_tokens` + `chunk_block_row`)
    so long blocks never force a huge `[B,N,T]` padding allocation and never
    lose tokens.  Also returns dense CFG edge-type / same-loop / backedge
    relation matrices `[B, Nmax, Nmax]`.
    """
    B = len(examples)
    graphs = [ex[graph_key] for ex in examples]
    n_list = [int(g.get("num_blocks", 0)) for g in graphs]
    Nmax = max(n_list) if n_list else 1
    Nmax = max(1, Nmax)
    feature_arrays = [
        np.asarray(g["block_features"], dtype=np.float32)
        if len(g.get("block_features", [])) > 0
        else np.zeros((0, NUM_BLOCK_FEATURES), dtype=np.float32)
        for g in graphs
    ]
    Fdim = int(feature_arrays[0].shape[1]) if feature_arrays else NUM_BLOCK_FEATURES
    block_features = torch.zeros((B, Nmax, Fdim), dtype=torch.float32)
    block_mask = torch.zeros((B, Nmax), dtype=torch.bool)
    edge_types = torch.zeros((B, Nmax, Nmax), dtype=torch.long)
    same_loop = torch.zeros((B, Nmax, Nmax), dtype=torch.bool)
    backedge = torch.zeros((B, Nmax, Nmax), dtype=torch.bool)

    # Collect chunks across all valid blocks of all examples.
    chunk_lists: List[List[int]] = []
    chunk_row_ids: List[int] = []
    valid_row = 0
    for b_idx, g in enumerate(graphs):
        nb = int(g.get("num_blocks", 0))
        if nb <= 0:
            continue
        n_use = min(nb, Nmax)
        feats = feature_arrays[b_idx]
        if feats.shape[0] > 0:
            block_features[b_idx, :n_use] = torch.from_numpy(
                feats[:n_use]
            )
        block_mask[b_idx, :n_use] = True
        # Edges / loop relations.
        for src, dst, kind in g.get("edges", []):
            if src < n_use and dst < n_use and 0 <= kind < len(EDGE_TYPE_NAMES):
                old = int(edge_types[b_idx, src, dst])
                # Prefer backedge if conflicting parallel edges.
                if kind == EDGE_TYPE_TO_ID["backedge"] or old == 0:
                    edge_types[b_idx, src, dst] = kind
        loop_ids = g.get("loop_ids", [])
        for i in range(n_use):
            li = int(loop_ids[i]) if i < len(loop_ids) else -1
            if li < 0:
                continue
            for j in range(n_use):
                lj = int(loop_ids[j]) if j < len(loop_ids) else -1
                if lj == li:
                    same_loop[b_idx, i, j] = True
        for src, dst, kind in g.get("edges", []):
            if (
                0 <= src < n_use
                and 0 <= dst < n_use
                and kind == EDGE_TYPE_TO_ID["backedge"]
            ):
                backedge[b_idx, src, dst] = True
        # Chunks for each valid block, preserving exact 1-to-1 row mapping.
        chunk_counts = g.get("chunk_block_counts", [])
        chunks = g.get("block_chunks", [])
        cursor = 0
        for i in range(nb):
            c = int(chunk_counts[i]) if i < len(chunk_counts) else 1
            for _ in range(max(1, c)):
                seq = chunks[cursor] if cursor < len(chunks) else []
                cursor += 1
                if i < n_use:
                    chunk_lists.append(list(seq))
                    chunk_row_ids.append(valid_row)
            if i < n_use:
                valid_row += 1

    if not chunk_lists:
        chunk_lists = [[0]]
        chunk_row_ids = []
    Tmax = max(1, max((len(c) for c in chunk_lists), default=1))
    Tmax = min(Tmax, max_block_tokens) if max_block_tokens > 0 else Tmax
    chunk_tokens = torch.zeros((len(chunk_lists), Tmax), dtype=torch.long)
    for ci, seq in enumerate(chunk_lists):
        if not seq:
            continue
        L = min(len(seq), Tmax)
        chunk_tokens[ci, :L] = torch.tensor(seq[:L], dtype=torch.long)
    chunk_block_row = torch.tensor(chunk_row_ids, dtype=torch.long)

    out: Dict[str, Any] = {
        "block_features": block_features,
        "block_mask": block_mask,
        "edge_types": edge_types,
        "same_loop": same_loop,
        "backedge": backedge,
        "chunk_tokens": chunk_tokens,
        "chunk_block_row": chunk_block_row,
        "num_valid_blocks": int(valid_row),
        "num_blocks_per_example": torch.tensor(n_list, dtype=torch.long),
    }
    if device is not None:
        dev = torch.device(device)
        for k, v in out.items():
            if isinstance(v, torch.Tensor):
                out[k] = v.to(dev)
    return out


# ---------------------------------------------------------------------------
# VICReg loss + representation health telemetry
# ---------------------------------------------------------------------------


class VICRegLoss(nn.Module):
    """Variance-Invariance-Covariance regularization (anti-collapse)."""

    def __init__(
        self,
        sim_coeff: float = 1.0,
        std_coeff: float = 1.0,
        cov_coeff: float = 0.04,
        eps: float = 1e-4,
    ):
        super().__init__()
        self.sim_coeff = float(sim_coeff)
        self.std_coeff = float(std_coeff)
        self.cov_coeff = float(cov_coeff)
        self.eps = float(eps)

    def components(
        self, z: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # z: [B, D]
        if z.ndim != 2:
            z = z.reshape(-1, z.shape[-1])
        B, D = z.shape
        if B < 2:
            zero = z.sum() * 0.0
            return zero, zero, z.std(dim=0, unbiased=False)
        mean = z.mean(dim=0, keepdim=True)
        zc = z - mean
        std = torch.sqrt(zc.var(dim=0, unbiased=False) + self.eps)
        var_loss = torch.relu(1.0 - std).mean()
        cov = (zc.T @ zc) / float(B - 1)
        off_diag = cov - torch.diag_embed(torch.diagonal(cov))
        cov_loss = off_diag.pow(2).sum() / float(D)
        return var_loss, cov_loss, std

    def forward(
        self,
        z_pred: torch.Tensor,
        z_target: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        var_loss, cov_loss, std = self.components(z_pred)
        if z_target is not None:
            inv_loss = F.mse_loss(z_pred, z_target)
        else:
            inv_loss = z_pred.sum() * 0.0
        total = (
            self.sim_coeff * inv_loss
            + self.std_coeff * var_loss
            + self.cov_coeff * cov_loss
        )
        return {
            "loss": total,
            "invariance": inv_loss,
            "variance": var_loss,
            "covariance": cov_loss,
            "min_dim_std": std.min(),
            "mean_dim_std": std.mean(),
        }


@torch.no_grad()
def representation_health(z: torch.Tensor) -> Dict[str, float]:
    """Compute effective rank / std / dead-dim / pair-cos collapse telemetry."""
    z = z.detach().float()
    if z.ndim == 1:
        z = z.unsqueeze(0)
    if z.ndim != 2 or z.shape[0] == 0 or z.shape[1] == 0:
        return {
            "effective_rank": 0.0,
            "min_dim_std": 0.0,
            "mean_dim_std": 0.0,
            "dead_dims_frac": 1.0,
            "mean_pair_cos": 0.0,
        }
    n, d = z.shape
    std = z.std(dim=0, unbiased=False)
    min_dim_std = float(std.min().item())
    mean_dim_std = float(std.mean().item())
    dead_dims_frac = float((std < 1e-3).float().mean().item())
    zc = z - z.mean(dim=0, keepdim=True)
    eff_rank = 0.0
    if n >= 2:
        try:
            sv = torch.linalg.svdvals(zc.double())
            p = sv.pow(2)
            total = p.sum()
            if float(total.item()) > 1e-12:
                p = p / total
                ent = -(p * (p + 1e-12).log()).sum()
                eff_rank = float(torch.exp(ent).item())
        except Exception:
            eff_rank = float((std > 1e-3).float().sum().item())
    else:
        eff_rank = float((std > 1e-3).float().sum().item())
    mean_pair_cos = 0.0
    if n >= 2:
        z_sub = zc[: min(n, 256)]
        zn = F.normalize(z_sub, dim=-1, eps=1e-8)
        sim = zn @ zn.T
        mask = ~torch.eye(zn.shape[0], dtype=torch.bool, device=zn.device)
        if bool(mask.any().item()):
            mean_pair_cos = float(sim[mask].mean().item())
    return {
        "effective_rank": round(eff_rank, 4),
        "min_dim_std": round(min_dim_std, 6),
        "mean_dim_std": round(mean_dim_std, 6),
        "dead_dims_frac": round(dead_dims_frac, 6),
        "mean_pair_cos": round(mean_pair_cos, 6),
    }


# ---------------------------------------------------------------------------
# CLIF-G-JEPA model
# ---------------------------------------------------------------------------


@dataclass
class ClifGraphJepaConfig:
    vocab_size: int = 512
    d_model: int = 160
    n_heads: int = 4
    d_ff: int = 320
    block_encoder_layers: int = 2
    cfg_layers: int = 2
    max_block_tokens: int = 64
    max_blocks: int = 256
    dropout: float = 0.05
    num_actions: int = NUM_ACTIONS_GRAPH
    cost_dims: int = 4
    idm_hidden: int = 160
    benefit_hidden: int = 160

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "ClifGraphJepaConfig":
        valid = {k: v for k, v in d.items() if k in cls.__dataclass_fields__}
        return cls(**valid)


class BlockTokenEncoder(nn.Module):
    """Level-1 per-block lightweight 2-layer Transformer encoder."""

    def __init__(self, cfg: ClifGraphJepaConfig):
        super().__init__()
        self.cfg = cfg
        self.token_emb = nn.Embedding(
            cfg.vocab_size, cfg.d_model, padding_idx=0
        )
        self.pos_emb = nn.Embedding(cfg.max_block_tokens, cfg.d_model)
        self.layers = nn.ModuleList(
            [
                nn.TransformerEncoderLayer(
                    d_model=cfg.d_model,
                    nhead=cfg.n_heads,
                    dim_feedforward=cfg.d_ff,
                    dropout=cfg.dropout,
                    activation="gelu",
                    batch_first=True,
                    norm_first=True,
                )
                for _ in range(cfg.block_encoder_layers)
            ]
        )
        self.norm = nn.LayerNorm(cfg.d_model)
        self.pool_score = nn.Linear(cfg.d_model, 1)

    def encode_chunks(
        self, chunk_tokens: torch.Tensor
    ) -> torch.Tensor:
        # chunk_tokens: [C, T] with T <= max_block_tokens
        if chunk_tokens.numel() == 0:
            return chunk_tokens.new_zeros((0, self.cfg.d_model), dtype=torch.float32)
        C, T = chunk_tokens.shape
        device = chunk_tokens.device
        if T > self.cfg.max_block_tokens:
            raise ValueError(
                f"chunk length {T} > max_block_tokens={self.cfg.max_block_tokens}"
            )
        pos = torch.arange(T, device=device).unsqueeze(0).expand(C, T)
        x = self.token_emb(chunk_tokens) + self.pos_emb(pos)
        pad_mask = chunk_tokens == self.pad_id
        # Guard fully-padded rows so attention never sees all-masked keys.
        all_pad = pad_mask.all(dim=1)
        if bool(all_pad.any().item()):
            pad_mask = pad_mask.clone()
            pad_mask[all_pad, 0] = False
        for layer in self.layers:
            x = layer(x, src_key_padding_mask=pad_mask)
        x = self.norm(x)
        valid = (~pad_mask).unsqueeze(-1).float()
        # Use attention pooling over valid tokens for a stronger block latent.
        scores = self.pool_score(x).squeeze(-1)
        scores = scores.masked_fill(pad_mask, -1e9)
        weights = torch.softmax(scores, dim=-1).unsqueeze(-1) * valid
        denom = weights.sum(dim=1).clamp(min=1e-6)
        pooled = (x * weights).sum(dim=1) / denom
        return pooled

    pad_id: int = 0

    def encode_block_tensor(
        self, block_tokens: torch.Tensor
    ) -> torch.Tensor:
        """Encode [B, N, T] block tokens (handles T > max_block_tokens by chunking)."""
        B, N, T = block_tokens.shape
        max_tok = self.cfg.max_block_tokens
        if T <= max_tok:
            flat = block_tokens.reshape(B * N, T)
            enc = self.encode_chunks(flat)
            return enc.view(B, N, self.cfg.d_model)
        # Ragged chunking: never drop instructions from long blocks.
        flat = block_tokens.reshape(B * N, T)
        lengths = (flat != self.pad_id).sum(dim=1).tolist()
        chunk_seqs: List[torch.Tensor] = []
        row_ids: List[int] = []
        for row, length in enumerate(lengths):
            L = int(length)
            if L <= max_tok:
                seq = flat[row, : max(L, 1)]
                if seq.numel() < max_tok:
                    seq = F.pad(seq, (0, max_tok - seq.numel()), value=self.pad_id)
                chunk_seqs.append(seq)
                row_ids.append(row)
            else:
                stride = max(1, max_tok // 2)
                starts = list(range(0, max(1, L - max_tok) + 1, stride))
                last = L - max_tok
                if not starts or starts[-1] != last:
                    starts.append(last)
                for s in starts:
                    chunk_seqs.append(flat[row, s : s + max_tok])
                    row_ids.append(row)
        chunks = torch.stack(chunk_seqs, dim=0) if chunk_seqs else flat.new_zeros(
            (0, max_tok)
        )
        enc_chunks = self.encode_chunks(chunks)  # [C, d]
        out = flat.new_zeros((B * N, self.cfg.d_model), dtype=torch.float32)
        if enc_chunks.numel() > 0:
            row_tensor = torch.tensor(
                row_ids, dtype=torch.long, device=enc_chunks.device
            )
            counts = torch.zeros(
                B * N, dtype=torch.float32, device=enc_chunks.device
            )
            counts.index_add_(0, row_tensor, torch.ones_like(row_tensor, dtype=torch.float32))
            summed = torch.zeros_like(out)
            summed.index_add_(0, row_tensor, enc_chunks)
            out = summed / counts.unsqueeze(-1).clamp(min=1.0)
        return out.view(B, N, self.cfg.d_model)


class GraphTransformerLayer(nn.Module):
    """CFG Graph Transformer layer with learnable edge/loop/backedge attention bias."""

    def __init__(self, cfg: ClifGraphJepaConfig):
        super().__init__()
        d = cfg.d_model
        self.n_heads = cfg.n_heads
        self.head_dim = d // cfg.n_heads
        self.dropout = cfg.dropout
        self.norm1 = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.out_proj = nn.Linear(d, d)
        self.drop = nn.Dropout(cfg.dropout)
        self.norm2 = nn.LayerNorm(d)
        self.ff = nn.Sequential(
            nn.Linear(d, cfg.d_ff),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.d_ff, d),
            nn.Dropout(cfg.dropout),
        )
        self.edge_bias = nn.Embedding(len(EDGE_TYPE_NAMES), cfg.n_heads)
        self.same_loop_bias = nn.Parameter(torch.zeros(cfg.n_heads))
        self.backedge_bias = nn.Parameter(torch.zeros(cfg.n_heads))

    def forward(
        self,
        x: torch.Tensor,
        edge_types: torch.Tensor,
        same_loop: torch.Tensor,
        backedge: torch.Tensor,
        block_mask: torch.Tensor,
    ) -> torch.Tensor:
        B, N, d = x.shape
        H, hd = self.n_heads, self.head_dim
        h = self.norm1(x)
        qkv = (
            self.qkv(h)
            .view(B, N, 3, H, hd)
            .permute(2, 0, 3, 1, 4)
        )
        q, k, v = qkv[0], qkv[1], qkv[2]
        bias = self.edge_bias(edge_types).permute(0, 3, 1, 2)
        bias = (
            bias
            + self.same_loop_bias.view(1, H, 1, 1) * same_loop[:, None].float()
            + self.backedge_bias.view(1, H, 1, 1) * backedge[:, None].float()
        )
        key_pad = (~block_mask)[:, None, None, :]
        attn_bias = bias.masked_fill(key_pad, -1e9)
        y = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=attn_bias,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=False,
        )
        y = y.transpose(1, 2).contiguous().view(B, N, d)
        x = x + self.drop(self.out_proj(y))
        x = x + self.ff(self.norm2(x))
        return x * block_mask.unsqueeze(-1).float()


class ActionConditionedDeltaPredictor(nn.Module):
    """Residual action-conditioned latent transition `Δz_fn = P(z_fn, action_vec)`."""

    def __init__(
        self,
        d_model: int,
        num_actions: int = NUM_ACTIONS_GRAPH,
        action_hidden: int = 64,
        dropout: float = 0.05,
    ):
        super().__init__()
        self.action_encoder = nn.Sequential(
            nn.Linear(num_actions, action_hidden),
            nn.GELU(),
            nn.Linear(action_hidden, d_model),
            nn.LayerNorm(d_model),
        )
        self.predictor = nn.Sequential(
            nn.LayerNorm(d_model * 2),
            nn.Linear(d_model * 2, d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
        )
        nn.init.zeros_(self.predictor[-1].bias)
        with torch.no_grad():
            self.predictor[-1].weight.mul_(0.05)

    def forward(
        self, z_orig: torch.Tensor, action_vec: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if action_vec.dtype != z_orig.dtype:
            action_vec = action_vec.to(z_orig.dtype)
        a = self.action_encoder(action_vec)
        delta = self.predictor(torch.cat([z_orig, a], dim=-1))
        z_pred = F.normalize(z_orig + delta, dim=-1)
        return delta, z_pred


class InverseDynamicsHead(nn.Module):
    """IDM: predicts 11-dim v4 action vector from `(z_before, z_after, z_after-z_before)`."""

    def __init__(
        self,
        d_model: int,
        num_actions: int = NUM_ACTIONS_GRAPH,
        hidden: int = 160,
        dropout: float = 0.05,
    ):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(d_model * 3),
            nn.Linear(d_model * 3, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Linear(hidden, num_actions),
        )

    def forward(
        self, z_before: torch.Tensor, z_after: torch.Tensor
    ) -> torch.Tensor:
        inp = torch.cat(
            [z_before, z_after, z_after - z_before], dim=-1
        )
        return self.net(inp)


class ClifGraphBenefitHead(nn.Module):
    def __init__(
        self,
        d_model: int,
        hidden: int = 160,
        dropout: float = 0.05,
    ):
        super().__init__()
        mid = max(1, hidden // 2)
        self.trunk = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, mid),
            nn.GELU(),
        )
        self.ratio_head = nn.Linear(mid, 2)
        self.cls_head = nn.Linear(mid, 1)

    def forward(self, z: torch.Tensor) -> Dict[str, torch.Tensor]:
        h = self.trunk(z)
        ratios = torch.sigmoid(self.ratio_head(h))
        logit = self.cls_head(h).squeeze(-1)
        prob = torch.sigmoid(logit)
        return {
            "code_reduction_ratio": ratios[:, 0],
            "branch_reduction_ratio": ratios[:, 1],
            "high_impact_logit": logit,
            "high_impact_prob": prob,
            "benefit": torch.stack([ratios[:, 0], ratios[:, 1], prob], dim=-1),
        }


class ClifGraphJepaModel(nn.Module):
    """Hierarchical Block->CFG CLIF-G-JEPA with IDM + VICReg-ready embeddings."""

    def __init__(self, cfg: Optional[ClifGraphJepaConfig] = None):
        super().__init__()
        self.cfg = cfg if cfg is not None else ClifGraphJepaConfig()
        d = self.cfg.d_model
        self.block_encoder = BlockTokenEncoder(self.cfg)
        self.block_feature_proj = nn.Sequential(
            nn.LayerNorm(NUM_BLOCK_FEATURES),
            nn.Linear(NUM_BLOCK_FEATURES, d),
            nn.GELU(),
            nn.Linear(d, d),
        )
        self.block_in_norm = nn.LayerNorm(d)
        self.cfg_layers = nn.ModuleList(
            [GraphTransformerLayer(self.cfg) for _ in range(self.cfg.cfg_layers)]
        )
        self.cfg_norm = nn.LayerNorm(d)
        self.pool_fn = nn.Linear(d, 1)
        self.pool_hot = nn.Linear(d, 1)
        self.readout_proj = nn.Sequential(
            nn.Linear(d * 2, d),
            nn.GELU(),
            nn.Linear(d, d),
        )
        self.readout_norm = nn.LayerNorm(d)
        self.cost_head = nn.Sequential(
            nn.LayerNorm(d),
            nn.Linear(d, d),
            nn.GELU(),
            nn.Linear(d, self.cfg.cost_dims),
        )
        self.benefit_head = ClifGraphBenefitHead(
            d, hidden=self.cfg.benefit_hidden, dropout=self.cfg.dropout
        )
        self.action_delta = ActionConditionedDeltaPredictor(
            d, num_actions=self.cfg.num_actions, dropout=self.cfg.dropout
        )
        self.idm = InverseDynamicsHead(
            d,
            num_actions=self.cfg.num_actions,
            hidden=self.cfg.idm_hidden,
            dropout=self.cfg.dropout,
        )
        self.vicreg = VICRegLoss()

    def _window_pool(
        self,
        block_lat: torch.Tensor,
        block_features: torch.Tensor,
        edge_types: torch.Tensor,
        same_loop: torch.Tensor,
        backedge: torch.Tensor,
        block_mask: torch.Tensor,
    ) -> Tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        """Hierarchical contiguous window pooling for > max_blocks functions.

        Every block is aggregated into a window (no block is dropped), preserving
        all structural/CFG/loop information at max_blocks resolution.
        """
        B, N, d = block_lat.shape
        max_b = int(self.cfg.max_blocks)
        win_size = int(math.ceil(N / max_b))
        W = int(math.ceil(N / win_size))
        Npad = W * win_size
        pad_n = Npad - N
        lat = F.pad(block_lat, (0, 0, 0, pad_n))
        feat = F.pad(block_features, (0, 0, 0, pad_n))
        mask = F.pad(block_mask, (0, pad_n)).float()
        denom = mask.view(B, W, win_size).sum(dim=2).clamp(min=1.0)
        lat_w = (
            (lat * mask.unsqueeze(-1))
            .view(B, W, win_size, d)
            .sum(dim=2)
            / denom.unsqueeze(-1)
        )
        feat_w = (
            (feat * mask.unsqueeze(-1))
            .view(B, W, win_size, feat.shape[-1])
            .sum(dim=2)
            / denom.unsqueeze(-1)
        )
        mask_w = denom > 0
        et = F.pad(edge_types, (0, pad_n, 0, pad_n))
        sl = F.pad(same_loop.float(), (0, pad_n, 0, pad_n))
        be = F.pad(backedge.float(), (0, pad_n, 0, pad_n))
        et_oh = F.one_hot(et, num_classes=len(EDGE_TYPE_NAMES)).float()
        et_w = (
            et_oh.view(B, W, win_size, W, win_size, len(EDGE_TYPE_NAMES))
            .amax(dim=(2, 4))
            .argmax(dim=-1)
        )
        sl_w = (
            sl.view(B, W, win_size, W, win_size)
            .amax(dim=(2, 4))
            > 0.5
        )
        be_w = (
            be.view(B, W, win_size, W, win_size)
            .amax(dim=(2, 4))
            > 0.5
        )
        return lat_w, feat_w, et_w, sl_w, be_w, mask_w

    def _finalize_blocks(
        self,
        block_lat_valid: torch.Tensor,
        block_features: torch.Tensor,
        block_mask: torch.Tensor,
        edge_types: torch.Tensor,
        same_loop: torch.Tensor,
        backedge: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        B, N, d = block_features.shape[0], block_features.shape[1], self.cfg.d_model
        block_lat = block_lat_valid.new_zeros((B, N, d))
        if bool(block_mask.any().item()):
            block_lat[block_mask] = block_lat_valid
        if N > int(self.cfg.max_blocks):
            (
                block_lat,
                block_features,
                edge_types,
                same_loop,
                backedge,
                block_mask,
            ) = self._window_pool(
                block_lat,
                block_features,
                edge_types,
                same_loop,
                backedge,
                block_mask,
            )
            N = block_lat.shape[1]
        x = block_lat + self.block_feature_proj(block_features)
        x = self.block_in_norm(x) * block_mask.unsqueeze(-1).float()
        for layer in self.cfg_layers:
            x = layer(x, edge_types, same_loop, backedge, block_mask)
        x = self.cfg_norm(x)
        x = x * block_mask.unsqueeze(-1).float()
        # Attention pooled full-function vector.
        scores_fn = self.pool_fn(x).squeeze(-1)
        scores_fn = scores_fn.masked_fill(~block_mask, -1e9)
        w_fn = torch.softmax(scores_fn, dim=-1).unsqueeze(-1) * block_mask.unsqueeze(-1).float()
        z_fn = (x * w_fn).sum(dim=1) / w_fn.sum(dim=1).clamp(min=1e-6)
        # Hot (non-cold) pooled vector.
        hot_mask = block_mask & (block_features[:, :, 1] < 0.5)
        has_hot = hot_mask.any(dim=1, keepdim=True)
        hot_use = torch.where(has_hot, hot_mask, block_mask)
        scores_hot = self.pool_hot(x).squeeze(-1)
        scores_hot = scores_hot.masked_fill(~hot_use, -1e9)
        w_hot = torch.softmax(scores_hot, dim=-1).unsqueeze(-1) * hot_use.unsqueeze(-1).float()
        z_hot = (x * w_hot).sum(dim=1) / w_hot.sum(dim=1).clamp(min=1e-6)
        z = self.readout_norm(
            self.readout_proj(torch.cat([z_fn, z_hot], dim=-1))
        )
        return x, z, z_fn, z_hot, block_mask, block_features

    def encode(
        self,
        block_tokens: Optional[torch.Tensor] = None,
        block_features: Optional[torch.Tensor] = None,
        edge_types: Optional[torch.Tensor] = None,
        same_loop: Optional[torch.Tensor] = None,
        backedge: Optional[torch.Tensor] = None,
        block_mask: Optional[torch.Tensor] = None,
        *,
        chunk_tokens: Optional[torch.Tensor] = None,
        chunk_block_row: Optional[torch.Tensor] = None,
        num_valid_blocks: Optional[int] = None,
    ) -> Dict[str, Any]:
        if block_features is None:
            raise ValueError("block_features is required")
        B, N, Fdim = block_features.shape
        device = block_features.device
        if block_mask is None:
            block_mask = torch.ones((B, N), dtype=torch.bool, device=device)
        if edge_types is None:
            edge_types = torch.zeros((B, N, N), dtype=torch.long, device=device)
        if same_loop is None:
            same_loop = torch.zeros((B, N, N), dtype=torch.bool, device=device)
        if backedge is None:
            backedge = torch.zeros((B, N, N), dtype=torch.bool, device=device)
        d = self.cfg.d_model
        M = int(num_valid_blocks) if num_valid_blocks is not None else int(block_mask.sum().item())
        if chunk_tokens is not None and chunk_block_row is not None:
            enc_chunks = self.block_encoder.encode_chunks(chunk_tokens)  # [C,d]
            if M > 0 and enc_chunks.numel() > 0:
                row = chunk_block_row
                counts = torch.zeros(M, dtype=torch.float32, device=device)
                counts.index_add_(0, row, torch.ones_like(row, dtype=torch.float32))
                summed = torch.zeros((M, d), dtype=enc_chunks.dtype, device=device)
                summed.index_add_(0, row, enc_chunks)
                block_lat_valid = summed / counts.unsqueeze(-1).clamp(min=1.0)
            else:
                block_lat_valid = torch.zeros((0, d), device=device)
        else:
            if block_tokens is None:
                raise ValueError("Either block_tokens or chunk_tokens is required")
            if block_tokens.dim() != 3:
                raise ValueError("block_tokens must be [B, N, T]")
            if block_tokens.shape[0] != B or block_tokens.shape[1] != N:
                raise ValueError("block_tokens shape must match block_features")
            valid_tokens = block_tokens[block_mask]
            block_lat_valid = self.block_encoder.encode_block_tensor(
                valid_tokens.unsqueeze(0)
            ).squeeze(0)
        x, z, z_fn, z_hot, out_mask, out_feats = self._finalize_blocks(
            block_lat_valid,
            block_features,
            block_mask,
            edge_types,
            same_loop,
            backedge,
        )
        return {
            "z": z,
            "z_fn": z_fn,
            "z_hot": z_hot,
            "block_embeddings": x,
            "block_mask": out_mask,
            "block_features": out_feats,
        }

    def forward(
        self,
        block_tokens: Optional[torch.Tensor] = None,
        block_features: Optional[torch.Tensor] = None,
        edge_types: Optional[torch.Tensor] = None,
        same_loop: Optional[torch.Tensor] = None,
        backedge: Optional[torch.Tensor] = None,
        block_mask: Optional[torch.Tensor] = None,
        action_vec: Optional[torch.Tensor] = None,
        *,
        chunk_tokens: Optional[torch.Tensor] = None,
        chunk_block_row: Optional[torch.Tensor] = None,
        num_valid_blocks: Optional[int] = None,
        return_blocks: bool = False,
    ) -> Dict[str, Any]:
        enc = self.encode(
            block_tokens,
            block_features,
            edge_types,
            same_loop,
            backedge,
            block_mask,
            chunk_tokens=chunk_tokens,
            chunk_block_row=chunk_block_row,
            num_valid_blocks=num_valid_blocks,
        )
        z = enc["z"]
        cost = self.cost_head(z)
        benefit = self.benefit_head(z)
        out: Dict[str, Any] = {
            "z": z,
            "z_fn": enc["z_fn"],
            "z_hot": enc["z_hot"],
            "cost": cost,
            "benefit": benefit,
        }
        if return_blocks:
            out["block_embeddings"] = enc["block_embeddings"]
            out["block_mask"] = enc["block_mask"]
        if action_vec is not None:
            delta, z_pred = self.action_delta(z, action_vec)
            out["delta"] = delta
            out["z_pred"] = z_pred
        return out

    def predict_action(
        self, z_before: torch.Tensor, z_after: torch.Tensor
    ) -> torch.Tensor:
        return self.idm(z_before, z_after)


# ---------------------------------------------------------------------------
# Dataset construction / strict LOPO splitting
# ---------------------------------------------------------------------------

DEFAULT_CLIF_ALL12_DIR = Path("data/milo_clif_3c83887_all12")
DEFAULT_HELD_OUT_PROGRAMS: Tuple[str, ...] = ("bzip2_main", "json_fast")
DEFAULT_GRAPH_CKPT_OUT = Path("checkpoints/v5/clif_g_jepa_v5.pt")
DEFAULT_LOPO_REPORT_OUT = Path("runs/clif_g_jepa_lopo_report.json")
DEFAULT_LOPO_STEPS = 350


def _raw_block_count(ir: str) -> int:
    cnt = 0
    for line in ir.splitlines():
        s = line.split(";", 1)[0].strip()
        if _RAW_BLOCK_HDR_RE.match(s) is not None:
            cnt += 1
    return cnt


def _load_and_sample_program(
    fp: Path,
    *,
    max_n: int,
    max_tokens: int,
    max_blocks_filter: int,
    seed: int,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Stream a program JSONL and deterministically reservoir-sample functions.

    Keeps one longest eligible function so long-function behaviour is always
    exercised, while never truncating any function's content.
    """
    program = fp.stem
    prog_fingerprint = int(
        hashlib.sha256(program.encode("utf-8")).hexdigest()[:8], 16
    )
    rng = random.Random((seed * 1000003) ^ prog_fingerprint)
    seen_hashes: set = set()
    reservoir: List[Dict[str, Any]] = []
    largest_rec: Optional[Dict[str, Any]] = None
    largest_tokens = -1
    records_seen = 0
    unique_records = 0
    duplicate_records = 0
    missing_ir = 0
    eligible_count = 0
    with fp.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            records_seen += 1
            ir = rec.get("clif_ir")
            if not ir:
                missing_ir += 1
                continue
            ir_s = str(ir).strip("\n")
            clif_hash = str(rec.get("clif_hash") or sha256_clif_hash(ir_s))
            if clif_hash in seen_hashes:
                duplicate_records += 1
                continue
            seen_hashes.add(clif_hash)
            unique_records += 1
            raw_toks = len(ir_s.split())
            if raw_toks > max_tokens:
                continue
            raw_blocks = _raw_block_count(ir_s)
            if raw_blocks > max_blocks_filter:
                continue
            rec = dict(rec)
            rec["clif_hash"] = clif_hash
            rec["program"] = program
            rec["_raw_tokens"] = raw_toks
            rec["_raw_blocks"] = raw_blocks
            eligible_count += 1
            if len(reservoir) < max_n:
                reservoir.append(rec)
            else:
                j = rng.randint(0, eligible_count - 1)
                if j < max_n:
                    reservoir[j] = rec
            if raw_toks > largest_tokens:
                largest_tokens = raw_toks
                largest_rec = rec
    selected = list(reservoir)
    if largest_rec is not None and selected:
        hashes = {r["clif_hash"] for r in selected}
        if largest_rec["clif_hash"] not in hashes:
            selected[-1] = largest_rec
    stats = {
        "program": program,
        "file": fp.name,
        "records_seen": records_seen,
        "unique_records": unique_records,
        "duplicate_records": duplicate_records,
        "missing_clif_ir": missing_ir,
        "eligible_functions": eligible_count,
        "used_functions": len(selected),
        "max_tokens_filter": int(max_tokens),
        "max_blocks_filter": int(max_blocks_filter),
    }
    return selected, stats


def _truncate_flat_tokens(
    full_tokens: Sequence[int], max_len: int = 256, eos_id: int = 2
) -> List[int]:
    toks = list(full_tokens)
    if len(toks) <= max_len:
        return toks
    out = toks[: max_len - 1]
    if max_len >= 2:
        out.append(eos_id)
    return out


def _graph_example_from_records(
    rec: Dict[str, Any],
    rw_out: Dict[str, Any],
    tokenizer_v2: ClifTokenizerV2,
    flat_tok_full: ClifTokenizer,
    *,
    max_block_tokens: int = 64,
) -> Dict[str, Any]:
    orig_ir = str(rec["clif_ir"]).strip("\n")
    rw_ir = str(rw_out["clif_ir"]).strip("\n")
    canon_orig = canonicalize_clif_v2(orig_ir)
    changed = bool(rw_out.get("rewrites_applied")) and rw_ir != orig_ir
    canon_rw = canonicalize_clif_v2(rw_ir) if changed else canon_orig
    graph_orig = preprocess_canonical_graph(
        canon_orig, tokenizer_v2, max_block_tokens=max_block_tokens
    )
    graph_rw = (
        preprocess_canonical_graph(
            canon_rw, tokenizer_v2, max_block_tokens=max_block_tokens
        )
        if changed
        else graph_orig
    )
    full_orig = flat_tok_full.encode(orig_ir)
    full_rw = flat_tok_full.encode(rw_ir)
    flat_orig = _truncate_flat_tokens(
        full_orig, max_len=256, eos_id=flat_tok_full.eos_id
    )
    flat_rw = _truncate_flat_tokens(
        full_rw, max_len=256, eos_id=flat_tok_full.eos_id
    )
    flat_truncated = len(full_orig) > 256

    action_vec_v4 = _action_vec_v4_from_rewrites(
        rw_out.get("rewrites_applied", [])
    )
    action_vec_legacy = _action_vec_from_rewrites(
        rw_out.get("rewrites_applied", [])
    )
    if changed and sum(action_vec_v4) == 0.0:
        # Defensive: any future unknown rewrite kind still marks an action.
        action_vec_v4[CLIF_V4_ACTION_NAMES.index("dead_prune")] = 1.0

    ireduce_count = sum(
        1
        for b in canon_orig.blocks
        for inst in b.instructions
        if inst.opcode == "ireduce"
    )
    ovf_count = sum(
        1
        for b in canon_orig.blocks
        for inst in b.instructions
        if "overflow" in inst.opcode
    )
    stats8 = {
        "num_insts": canon_orig.num_insts,
        "num_blocks": canon_orig.num_blocks,
        "num_brif": canon_orig.num_branches,
        "num_loads": canon_orig.num_loads,
        "num_stores": canon_orig.num_stores,
        "num_ireduce": ireduce_count,
        "num_ovf": ovf_count,
        "num_calls": canon_orig.num_calls,
    }
    static_feats_flat = _static_feats_from_stats(stats8)
    static_feats_v2 = static_feats_flat + [
        math.log1p(max(0.0, float(canon_orig.peak_live_max)))
    ]

    orig_insts = max(int(canon_orig.num_insts), 1)
    rw_insts = int(canon_rw.num_insts)
    code_reduction_ratio = max(
        0.0, min(1.0, (orig_insts - rw_insts) / float(orig_insts))
    )
    orig_branches = int(canon_orig.num_branches)
    branches_removed = int(rw_out.get("branches_removed", 0))
    branch_reduction_ratio = (
        max(0.0, min(1.0, branches_removed / float(max(orig_branches, 1))))
        if orig_branches > 0
        else 0.0
    )
    n_rewrites = len(rw_out.get("rewrites_applied", []) or [])
    high_impact = (
        1.0
        if (
            branch_reduction_ratio >= 0.15
            or (code_reduction_ratio >= 0.10 and n_rewrites >= 2)
            or branches_removed >= 3
        )
        else 0.0
    )
    code_bytes = int(rec.get("code_bytes") or 0)
    num_insts_field = int(rec.get("num_insts") or canon_orig.num_insts)
    cost_target_3 = [
        math.log1p(max(0.0, float(code_bytes))),
        math.log1p(max(0.0, float(num_insts_field))),
        math.log1p(max(0.0, float(orig_branches))),
    ]
    cost_target = cost_target_3 + [
        math.log1p(max(0.0, float(canon_orig.peak_live_max)))
    ]
    return {
        "clif_hash": str(rec["clif_hash"]),
        "fn_id": rec.get("fn_id", ""),
        "name": str(rec.get("name", "")),
        "program": rec.get("program", ""),
        "orig_clif": orig_ir,
        "rewritten_clif": rw_ir,
        "canonical_orig": canon_orig,
        "canonical_rw": canon_rw,
        "graph_orig": graph_orig,
        "graph_rw": graph_rw,
        "block_tokens": graph_orig["block_tokens"],
        "flat_orig_tokens": flat_orig,
        "flat_rw_tokens": flat_rw,
        "flat_full_orig_len": len(full_orig),
        "flat_full_rw_len": len(full_rw),
        "flat_truncated": bool(flat_truncated),
        "action_vec_v4": action_vec_v4,
        "action_vec_legacy": action_vec_legacy,
        "cost_target": cost_target,
        "cost_target_3": cost_target_3,
        "benefit_target": [
            float(code_reduction_ratio),
            float(branch_reduction_ratio),
            float(high_impact),
        ],
        "static_feats_flat": static_feats_flat,
        "static_feats_v2": static_feats_v2,
        "changed": bool(changed),
        "rewrites_count": n_rewrites,
        "branches_removed": branches_removed,
        "loads_removed": int(rw_out.get("loads_removed", 0)),
        "alias_lines_removed": int(canon_orig.alias_lines_removed),
        "orig_token_count": int(canon_orig.orig_token_count),
        "canonical_token_count": int(canon_orig.canonical_token_count),
        "token_savings": int(canon_orig.token_savings),
    }


# ---------------------------------------------------------------------------
# Training / evaluation helpers
# ---------------------------------------------------------------------------


def _compute_graph_metrics(
    cost_pred: np.ndarray,
    benefit_pred: Dict[str, np.ndarray],
    examples: Sequence[Dict[str, Any]],
) -> Dict[str, Any]:
    n = len(examples)
    cost_target = np.array(
        [ex["cost_target"] for ex in examples], dtype=np.float64
    ) if n else np.zeros((0, 4))
    benefit_target = np.array(
        [ex["benefit_target"] for ex in examples], dtype=np.float64
    ) if n else np.zeros((0, 3))
    metrics: Dict[str, Any] = {"n_val": n}
    names = ("code_bytes", "num_insts", "num_branches", "peak_live_max")
    for dim, name in enumerate(names):
        if n == 0:
            p = t = np.zeros((0,))
        else:
            p = cost_pred[:, dim]
            t = cost_target[:, dim]
        metrics[f"{name}_log_mae"] = float(np.abs(p - t).mean()) if n else 0.0
        metrics[f"{name}_pairwise_acc_pct"] = (
            100.0 * _pairwise_acc_np(p, t, min_gap=0.20) if n else 0.0
        )
    code_p = (
        np.asarray(benefit_pred["code_reduction_ratio"], dtype=np.float64)
        if n else np.zeros((0,))
    )
    branch_p = (
        np.asarray(benefit_pred["branch_reduction_ratio"], dtype=np.float64)
        if n else np.zeros((0,))
    )
    high_p = (
        np.asarray(benefit_pred["high_impact_prob"], dtype=np.float64)
        if n else np.zeros((0,))
    )
    if n:
        code_t = benefit_target[:, 0]
        branch_t = benefit_target[:, 1]
        high_t = benefit_target[:, 2]
        bm = _binary_metrics(high_t, high_p)
        metrics.update(
            {
                "benefit_code_reduction_ratio_mae": float(
                    np.abs(code_p - code_t).mean()
                ),
                "benefit_branch_reduction_ratio_mae": float(
                    np.abs(branch_p - branch_t).mean()
                ),
                "benefit_high_impact_acc_pct": 100.0 * bm["accuracy"],
                "benefit_high_impact_accuracy": bm["accuracy"],
                "benefit_high_impact_auroc": bm["auroc"],
                "benefit_high_impact_f1": bm["f1"],
            }
        )
    else:
        metrics.update(
            {
                "benefit_code_reduction_ratio_mae": 0.0,
                "benefit_branch_reduction_ratio_mae": 0.0,
                "benefit_high_impact_acc_pct": 0.0,
                "benefit_high_impact_accuracy": 0.0,
                "benefit_high_impact_auroc": 0.5,
                "benefit_high_impact_f1": 0.0,
            }
        )
    return metrics


def train_clif_g_jepa(
    model: ClifGraphJepaModel,
    train_examples: Sequence[Dict[str, Any]],
    *,
    steps: int = DEFAULT_LOPO_STEPS,
    batch_size: int = 16,
    lr: float = 3e-4,
    device: Optional[Union[str, torch.device]] = None,
    seed: int = 42,
    editor: str = "clif_g_jepa",
    verbose: bool = True,
) -> Dict[str, Any]:
    """Train CLIF-G-JEPA with cost/benefit + residual JEPA + IDM + VICReg."""
    if not train_examples:
        raise ValueError("Cannot train CLIF-G-JEPA on empty train split")
    dev = _resolve_device(device)
    model = model.to(dev)
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    params = list(model.parameters())
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, int(steps)))
    gen = torch.Generator(device=dev)
    gen.manual_seed(seed)
    n_tr = len(train_examples)
    bs = min(int(batch_size), n_tr)
    hi_train = np.array(
        [ex["benefit_target"][2] for ex in train_examples], dtype=np.float64
    )
    n_pos = float(hi_train.sum())
    n_neg = float(len(hi_train) - n_pos)
    pos_weight_val = min(8.0, max(0.25, n_neg / max(n_pos, 1.0)))
    pos_weight = torch.tensor([pos_weight_val], dtype=torch.float32, device=dev)
    # Multi-label IDM positive weights from changed training examples.
    changed_labels = np.array(
        [
            ex["action_vec_v4"]
            for ex in train_examples
            if ex["changed"]
        ],
        dtype=np.float64,
    ) if any(ex["changed"] for ex in train_examples) else np.zeros((1, NUM_ACTIONS_GRAPH))
    pos_c = changed_labels.sum(axis=0)
    neg_c = changed_labels.shape[0] - pos_c
    idm_pw = np.clip(neg_c / np.maximum(pos_c, 1.0), 0.25, 8.0)
    action_pos_weight = torch.tensor(
        idm_pw, dtype=torch.float32, device=dev
    )
    idm_loss_fn = nn.BCEWithLogitsLoss(pos_weight=action_pos_weight)
    t0 = time.perf_counter()
    log_every = max(1, int(steps) // 5)
    last_losses: Dict[str, float] = {}
    last_health: Dict[str, float] = {}

    for step in range(1, int(steps) + 1):
        model.train()
        idx = torch.randint(0, n_tr, (bs,), generator=gen, device=dev)
        batch = [train_examples[int(i)] for i in idx.tolist()]
        action_vec = torch.tensor(
            [ex["action_vec_v4"] for ex in batch],
            dtype=torch.float32,
            device=dev,
        )
        cost_target = torch.tensor(
            [ex["cost_target"] for ex in batch],
            dtype=torch.float32,
            device=dev,
        )
        benefit_target = torch.tensor(
            [ex["benefit_target"] for ex in batch],
            dtype=torch.float32,
            device=dev,
        )
        orig_inputs = collate_graph_examples(
            batch,
            graph_key="graph_orig",
            device=dev,
            max_block_tokens=model.cfg.max_block_tokens,
        )
        opt.zero_grad(set_to_none=True)
        out = model(
            chunk_tokens=orig_inputs["chunk_tokens"],
            chunk_block_row=orig_inputs["chunk_block_row"],
            num_valid_blocks=orig_inputs["num_valid_blocks"],
            block_features=orig_inputs["block_features"],
            edge_types=orig_inputs["edge_types"],
            same_loop=orig_inputs["same_loop"],
            backedge=orig_inputs["backedge"],
            block_mask=orig_inputs["block_mask"],
        )
        z_orig = out["z"]
        cost_pred = out["cost"]
        benefit_out = out["benefit"]
        loss_smooth, loss_rank = _cost_loss(cost_pred, cost_target)
        loss_benefit = _benefit_loss(
            benefit_out, benefit_target, pos_weight=pos_weight
        )
        loss = loss_smooth + 0.5 * loss_rank + loss_benefit

        vreg_pred = model.vicreg(z_orig)
        loss_vicreg = vreg_pred["variance"] + vreg_pred["covariance"]
        loss_jepa = torch.zeros((), dtype=torch.float32, device=dev)
        loss_idm = torch.zeros((), dtype=torch.float32, device=dev)

        changed_pos = [
            j
            for j, ex in enumerate(batch)
            if ex["changed"] and sum(ex["action_vec_v4"]) > 0.0
        ]
        if changed_pos:
            changed_examples = [batch[j] for j in changed_pos]
            rw_inputs = collate_graph_examples(
                changed_examples,
                graph_key="graph_rw",
                device=dev,
                max_block_tokens=model.cfg.max_block_tokens,
            )
            # Target rewritten-function embeddings are detached (standard JEPA
            # target branch) to save VRAM/backward graph while still training
            # the residual transition predictor + IDM on real CLIF edits.
            with torch.no_grad():
                rw_enc = model.encode(
                    chunk_tokens=rw_inputs["chunk_tokens"],
                    chunk_block_row=rw_inputs["chunk_block_row"],
                    num_valid_blocks=rw_inputs["num_valid_blocks"],
                    block_features=rw_inputs["block_features"],
                    edge_types=rw_inputs["edge_types"],
                    same_loop=rw_inputs["same_loop"],
                    backedge=rw_inputs["backedge"],
                    block_mask=rw_inputs["block_mask"],
                )
                z_rw_t = rw_enc["z"].detach()
            ch_idx = torch.tensor(changed_pos, dtype=torch.long, device=dev)
            z_orig_c = z_orig.index_select(0, ch_idx)
            act_c = action_vec.index_select(0, ch_idx)
            delta, z_pred = model.action_delta(z_orig_c, act_c)
            cos_loss = (1.0 - F.cosine_similarity(z_pred, z_rw_t)).mean()
            mse_loss = F.mse_loss(z_pred, z_rw_t)
            true_delta = z_rw_t - z_orig_c.detach()
            delta_mse = F.mse_loss(delta, true_delta)
            active_delta = true_delta.norm(dim=-1) > 1e-5
            if bool(active_delta.any().item()):
                delta_dir = (
                    1.0
                    - F.cosine_similarity(
                        delta[active_delta], true_delta[active_delta]
                    )
                ).mean()
            else:
                delta_dir = delta.sum() * 0.0
            loss_jepa = (
                2.0 * cos_loss
                + 0.25 * mse_loss
                + 0.1 * delta_mse
                + 0.1 * delta_dir
            )
            # IDM sees (z_before, z_after, z_after - z_before) -> action logits.
            # z_before gradients flow into the encoder (anti-action-collapse),
            # while z_after stays a detached JEPA target state.
            idm_logits = model.idm(z_orig_c, z_rw_t)
            loss_idm = idm_loss_fn(idm_logits, act_c)

        loss = (
            loss
            + 0.8 * loss_jepa
            + 1.0 * loss_idm
            + 2.0 * loss_vicreg
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()

        last_losses = {
            "loss": float(loss.item()),
            "cost": float(loss_smooth.item()),
            "rank": float(loss_rank.item()),
            "benefit": float(loss_benefit.item()),
            "jepa": float(loss_jepa.item()),
            "idm": float(loss_idm.item()),
            "vicreg": float(loss_vicreg.item()),
        }
        if step == 1 or step % log_every == 0 or step == int(steps):
            last_health = representation_health(z_orig.detach().cpu())
            if verbose:
                print(
                    f"  [{editor} step {step:4d}/{steps}] loss={last_losses['loss']:.3f} "
                    f"cost={last_losses['cost']:.3f} rank={last_losses['rank']:.3f} "
                    f"benefit={last_losses['benefit']:.3f} jepa={last_losses['jepa']:.3f} "
                    f"idm={last_losses['idm']:.3f} vicreg={last_losses['vicreg']:.3f} "
                    f"eff_rank={last_health['effective_rank']:.2f} "
                    f"dead_dims={last_health['dead_dims_frac']:.3f} "
                    f"elapsed={time.perf_counter()-t0:.1f}s",
                    flush=True,
                )
    return {
        "steps": int(steps),
        "last_losses": last_losses,
        "last_train_health": last_health,
        "elapsed_s": round(time.perf_counter() - t0, 3),
    }


def _build_graph_inputs(
    examples: Sequence[Dict[str, Any]],
    graph_key: str,
    model: ClifGraphJepaModel,
    device: torch.device,
) -> Dict[str, Any]:
    return collate_graph_examples(
        examples,
        graph_key=graph_key,
        device=device,
        max_block_tokens=model.cfg.max_block_tokens,
    )


@torch.no_grad()
def evaluate_clif_g_jepa(
    model: ClifGraphJepaModel,
    examples: Sequence[Dict[str, Any]],
    *,
    device: Optional[Union[str, torch.device]] = None,
    batch_size: int = 16,
) -> Dict[str, Any]:
    dev = _resolve_device(device)
    model = model.to(dev)
    model.eval()
    n = len(examples)
    if n == 0:
        metrics = _compute_graph_metrics(
            np.zeros((0, 4)),
            {
                "code_reduction_ratio": np.zeros((0,)),
                "branch_reduction_ratio": np.zeros((0,)),
                "high_impact_prob": np.zeros((0,)),
            },
            [],
        )
        metrics.update(
            {
                "effective_rank": 0.0,
                "min_dim_std": 0.0,
                "mean_dim_std": 0.0,
                "dead_dims_frac": 1.0,
                "mean_pair_cos": 0.0,
                "idm_action_accuracy": 0.0,
                "idm_action_f1": 0.0,
                "idm_macro_f1": 0.0,
                "idm_micro_f1": 0.0,
                "idm_bit_accuracy": 0.0,
                "idm_eval_n": 0,
            }
        )
        return metrics
    z_chunks: List[torch.Tensor] = []
    cost_chunks: List[np.ndarray] = []
    code_chunks: List[np.ndarray] = []
    br_chunks: List[np.ndarray] = []
    prob_chunks: List[np.ndarray] = []
    for s in range(0, n, batch_size):
        batch = list(examples[s : s + batch_size])
        bi = _build_graph_inputs(batch, "graph_orig", model, dev)
        out = model(
            chunk_tokens=bi["chunk_tokens"],
            chunk_block_row=bi["chunk_block_row"],
            num_valid_blocks=bi["num_valid_blocks"],
            block_features=bi["block_features"],
            edge_types=bi["edge_types"],
            same_loop=bi["same_loop"],
            backedge=bi["backedge"],
            block_mask=bi["block_mask"],
        )
        z_chunks.append(out["z"].detach().float())
        cost_chunks.append(out["cost"].detach().float().cpu().numpy())
        ben = out["benefit"]
        code_chunks.append(
            ben["code_reduction_ratio"].detach().float().cpu().numpy()
        )
        br_chunks.append(
            ben["branch_reduction_ratio"].detach().float().cpu().numpy()
        )
        prob_chunks.append(
            ben["high_impact_prob"].detach().float().cpu().numpy()
        )
    z_all = torch.cat(z_chunks, dim=0)
    cost_pred = np.concatenate(cost_chunks, axis=0)
    benefit_pred = {
        "code_reduction_ratio": np.concatenate(code_chunks, axis=0),
        "branch_reduction_ratio": np.concatenate(br_chunks, axis=0),
        "high_impact_prob": np.concatenate(prob_chunks, axis=0),
    }
    metrics = _compute_graph_metrics(cost_pred, benefit_pred, examples)
    health = representation_health(z_all.cpu())
    metrics.update(health)

    # IDM evaluation on changed validation functions (real action transitions).
    changed_indices = [
        i
        for i, ex in enumerate(examples)
        if ex["changed"] and sum(ex["action_vec_v4"]) > 0.0
    ]
    if not changed_indices:
        changed_indices = list(range(n))
    labels = np.array(
        [examples[i]["action_vec_v4"] for i in changed_indices],
        dtype=np.float64,
    )
    z_after_chunks: List[torch.Tensor] = []
    for s in range(0, len(changed_indices), batch_size):
        sub = [examples[i] for i in changed_indices[s : s + batch_size]]
        bi = _build_graph_inputs(sub, "graph_rw", model, dev)
        enc = model.encode(
            chunk_tokens=bi["chunk_tokens"],
            chunk_block_row=bi["chunk_block_row"],
            num_valid_blocks=bi["num_valid_blocks"],
            block_features=bi["block_features"],
            edge_types=bi["edge_types"],
            same_loop=bi["same_loop"],
            backedge=bi["backedge"],
            block_mask=bi["block_mask"],
        )
        z_after_chunks.append(enc["z"].detach().float())
    z_after = torch.cat(z_after_chunks, dim=0).to(dev)
    z_before = z_all[changed_indices].to(dev)
    logits = model.idm(z_before, z_after)
    probs = torch.sigmoid(logits).detach().float().cpu().numpy()
    idm_metrics = _compute_idm_metrics(
        labels, probs, action_names=CLIF_V4_ACTION_NAMES
    )
    metrics.update(idm_metrics)
    metrics["idm_eval_n"] = len(changed_indices)
    return metrics


def _compute_idm_metrics(
    labels: np.ndarray,
    probs: np.ndarray,
    action_names: Sequence[str],
) -> Dict[str, Any]:
    labels = np.asarray(labels, dtype=np.float64)
    probs = np.asarray(probs, dtype=np.float64)
    if labels.size == 0:
        return {
            "idm_action_accuracy": 0.0,
            "idm_bit_accuracy": 0.0,
            "idm_exact_match_acc_pct": 0.0,
            "idm_macro_f1": 0.0,
            "idm_micro_f1": 0.0,
            "idm_action_f1": 0.0,
            "idm_per_action_f1": {name: 0.0 for name in action_names},
        }
    preds = (probs >= 0.5).astype(np.float64)
    bit_acc = float((preds == labels).mean())
    exact = float((preds == labels).all(axis=1).mean())
    tp = ((preds == 1.0) & (labels == 1.0)).sum(axis=0).astype(np.float64)
    fp = ((preds == 1.0) & (labels == 0.0)).sum(axis=0).astype(np.float64)
    fn = ((preds == 0.0) & (labels == 1.0)).sum(axis=0).astype(np.float64)
    f1s: List[float] = []
    per_action: Dict[str, float] = {}
    for j, name in enumerate(action_names):
        denom = 2.0 * tp[j] + fp[j] + fn[j]
        f1 = float(2.0 * tp[j] / denom) if denom > 0 else 0.0
        f1s.append(f1)
        per_action[name] = round(f1, 6)
    macro_f1 = float(np.mean(f1s)) if f1s else 0.0
    micro_denom = 2.0 * tp.sum() + fp.sum() + fn.sum()
    micro_f1 = float(2.0 * tp.sum() / micro_denom) if micro_denom > 0 else 0.0
    return {
        "idm_action_accuracy": round(exact, 6),
        "idm_exact_match_acc_pct": round(100.0 * exact, 4),
        "idm_bit_accuracy": round(bit_acc, 6),
        "idm_macro_f1": round(macro_f1, 6),
        "idm_micro_f1": round(micro_f1, 6),
        "idm_action_f1": round(macro_f1, 6),
        "idm_per_action_f1": per_action,
    }


class StaticClifMlpBaseline(nn.Module):
    """Matched No-JEPA MLP over static canonical CLIF counts + peak live."""

    def __init__(
        self,
        in_dim: int = len(STATIC_FEATURE_NAMES_V2),
        hidden: int = 256,
        dropout: float = 0.05,
        cost_dims: int = 4,
    ):
        super().__init__()
        mid = max(1, hidden // 2)
        self.trunk = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, mid),
            nn.GELU(),
        )
        self.cost_head = nn.Linear(mid, cost_dims)
        self.ratio_head = nn.Linear(mid, 2)
        self.cls_head = nn.Linear(mid, 1)

    def forward(self, static_feats: torch.Tensor) -> Dict[str, Any]:
        h = self.trunk(static_feats)
        ratios = torch.sigmoid(self.ratio_head(h))
        logit = self.cls_head(h).squeeze(-1)
        prob = torch.sigmoid(logit)
        return {
            "cost": self.cost_head(h),
            "benefit": {
                "code_reduction_ratio": ratios[:, 0],
                "branch_reduction_ratio": ratios[:, 1],
                "high_impact_logit": logit,
                "high_impact_prob": prob,
                "benefit": torch.stack([ratios[:, 0], ratios[:, 1], prob], dim=-1),
            },
        }


def train_static_baseline(
    model: StaticClifMlpBaseline,
    train_examples: Sequence[Dict[str, Any]],
    *,
    steps: int,
    batch_size: int,
    lr: float,
    device: Optional[Union[str, torch.device]],
    seed: int,
) -> None:
    if not train_examples:
        return
    dev = _resolve_device(device)
    model = model.to(dev)
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    params = list(model.parameters())
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, int(steps)))
    gen = torch.Generator(device=dev)
    gen.manual_seed(seed)
    n_tr = len(train_examples)
    bs = min(int(batch_size), n_tr)
    hi_train = np.array(
        [ex["benefit_target"][2] for ex in train_examples], dtype=np.float64
    )
    n_pos = float(hi_train.sum())
    n_neg = float(len(hi_train) - n_pos)
    pos_weight = torch.tensor(
        [min(8.0, max(0.25, n_neg / max(n_pos, 1.0)))],
        dtype=torch.float32,
        device=dev,
    )
    for _step in range(1, int(steps) + 1):
        model.train()
        idx = torch.randint(0, n_tr, (bs,), generator=gen, device=dev)
        batch = [train_examples[int(i)] for i in idx.tolist()]
        sf = torch.tensor(
            [ex["static_feats_v2"] for ex in batch],
            dtype=torch.float32,
            device=dev,
        )
        cost_target = torch.tensor(
            [ex["cost_target"] for ex in batch],
            dtype=torch.float32,
            device=dev,
        )
        benefit_target = torch.tensor(
            [ex["benefit_target"] for ex in batch],
            dtype=torch.float32,
            device=dev,
        )
        opt.zero_grad(set_to_none=True)
        out = model(sf)
        loss_smooth, loss_rank = _cost_loss(out["cost"], cost_target)
        loss_benefit = _benefit_loss(
            out["benefit"], benefit_target, pos_weight=pos_weight
        )
        loss = loss_smooth + 0.5 * loss_rank + loss_benefit
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()


@torch.no_grad()
def evaluate_static_baseline(
    model: StaticClifMlpBaseline,
    val_examples: Sequence[Dict[str, Any]],
    *,
    device: Optional[Union[str, torch.device]] = None,
    batch_size: int = 128,
) -> Dict[str, Any]:
    dev = _resolve_device(device)
    model = model.to(dev)
    model.eval()
    n = len(val_examples)
    if n == 0:
        return _compute_graph_metrics(
            np.zeros((0, 4)),
            {
                "code_reduction_ratio": np.zeros((0,)),
                "branch_reduction_ratio": np.zeros((0,)),
                "high_impact_prob": np.zeros((0,)),
            },
            [],
        )
    cost_chunks: List[np.ndarray] = []
    code_chunks: List[np.ndarray] = []
    br_chunks: List[np.ndarray] = []
    prob_chunks: List[np.ndarray] = []
    for s in range(0, n, batch_size):
        batch = list(val_examples[s : s + batch_size])
        sf = torch.tensor(
            [ex["static_feats_v2"] for ex in batch],
            dtype=torch.float32,
            device=dev,
        )
        out = model(sf)
        cost_chunks.append(out["cost"].detach().float().cpu().numpy())
        ben = out["benefit"]
        code_chunks.append(
            ben["code_reduction_ratio"].detach().float().cpu().numpy()
        )
        br_chunks.append(
            ben["branch_reduction_ratio"].detach().float().cpu().numpy()
        )
        prob_chunks.append(
            ben["high_impact_prob"].detach().float().cpu().numpy()
        )
    cost_pred = np.concatenate(cost_chunks, axis=0)
    benefit_pred = {
        "code_reduction_ratio": np.concatenate(code_chunks, axis=0),
        "branch_reduction_ratio": np.concatenate(br_chunks, axis=0),
        "high_impact_prob": np.concatenate(prob_chunks, axis=0),
    }
    return _compute_graph_metrics(cost_pred, benefit_pred, val_examples)


def _to_flat_example(ex: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "orig_tokens": ex["flat_orig_tokens"],
        "rewritten_tokens": ex["flat_rw_tokens"],
        "action_vec": ex["action_vec_legacy"],
        "cost_target": ex["cost_target_3"],
        "benefit_target": ex["benefit_target"],
        "changed": ex["changed"],
        "static_feats": ex["static_feats_flat"],
    }


# ---------------------------------------------------------------------------
# Checkpoints
# ---------------------------------------------------------------------------


def save_clif_g_jepa_checkpoint(
    path: Union[str, Path],
    model: ClifGraphJepaModel,
    tokenizer: ClifTokenizerV2,
    metadata: Optional[Dict[str, Any]] = None,
) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    ckpt = {
        "model_type": "clif_g_jepa_v2",
        "cfg": model.cfg.to_dict(),
        "action_names": list(CLIF_V4_ACTION_NAMES),
        "block_feature_names": list(BLOCK_FEATURE_NAMES),
        "tokenizer": {
            "vocab_size": tokenizer.vocab_size,
            "max_len": tokenizer.max_len,
            "vocab": list(tokenizer.vocab),
        },
        "state_dict": {
            k: v.detach().cpu() for k, v in model.state_dict().items()
        },
        "metadata": metadata or {},
    }
    torch.save(ckpt, p)


def load_clif_g_jepa_checkpoint(
    path: Union[str, Path],
    device: Optional[Union[str, torch.device]] = None,
) -> Tuple[ClifGraphJepaModel, ClifTokenizerV2, Dict[str, Any]]:
    dev = _resolve_device(device)
    ckpt = torch.load(Path(path), map_location=dev, weights_only=False)
    cfg = ClifGraphJepaConfig.from_dict(ckpt.get("cfg", {}))
    model = ClifGraphJepaModel(cfg).to(dev)
    model.load_state_dict(ckpt["state_dict"], strict=True)
    model.eval()
    tokenizer = ClifTokenizerV2(max_len=ckpt.get("tokenizer", {}).get("max_len"))
    return model, tokenizer, ckpt


# ---------------------------------------------------------------------------
# Strict Leave-One-Program-Out (LOPO) local RTX 3050 ablation
# ---------------------------------------------------------------------------


def run_lopo_ablation(
    *,
    data_dir: Union[str, Path] = DEFAULT_CLIF_ALL12_DIR,
    report_out: Optional[Union[str, Path]] = DEFAULT_LOPO_REPORT_OUT,
    ckpt_out: Optional[Union[str, Path]] = None,
    held_out_programs: Sequence[str] = DEFAULT_HELD_OUT_PROGRAMS,
    train_programs: Optional[Sequence[str]] = None,
    steps: int = DEFAULT_LOPO_STEPS,
    flat_steps: Optional[int] = None,
    batch_size: int = 8,
    lr: float = 3e-4,
    seed: int = 42,
    device: Optional[Union[str, torch.device]] = None,
    workers: Optional[int] = None,
    max_train_per_program: int = 48,
    max_val_per_program: int = 64,
    max_tokens: int = 16000,
    max_blocks_filter: int = 384,
    d_model: int = 160,
    n_heads: int = 4,
    block_layers: int = 2,
    cfg_layers: int = 2,
    max_block_tokens: int = 64,
    max_blocks: int = 256,
    include_static_baseline: bool = True,
    include_flat_baseline: bool = True,
    verbose: bool = True,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    dev = _resolve_device(device)
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    corpus_dir = resolve_clif_dir(data_dir)
    files = sorted(corpus_dir.glob("*.jsonl"))
    if not files:
        raise FileNotFoundError(f"No *.jsonl files found under {corpus_dir}")
    program_files = {fp.stem: fp for fp in files}
    held_out_set = set(held_out_programs)
    missing_held = held_out_set - set(program_files)
    if missing_held:
        raise ValueError(
            f"held-out program(s) missing from {corpus_dir}: {sorted(missing_held)}"
        )
    if train_programs is None:
        train_prog_names = sorted(
            p for p in program_files if p not in held_out_set
        )
    else:
        train_prog_names = list(train_programs)
        missing_train = set(train_prog_names) - set(program_files)
        if missing_train:
            raise ValueError(
                f"train program(s) missing from {corpus_dir}: {sorted(missing_train)}"
            )
        overlap = set(train_prog_names) & held_out_set
        if overlap:
            raise ValueError(f"program overlap train/held-out: {sorted(overlap)}")
    held_out_names = [p for p in held_out_programs if p in program_files]

    train_records: List[Dict[str, Any]] = []
    val_records: List[Dict[str, Any]] = []
    program_stats: Dict[str, Any] = {}
    if verbose:
        print(
            f"[clif-g-jepa] LOPO corpora={len(program_files)} programs; "
            f"train_programs={len(train_prog_names)} ({train_prog_names}); "
            f"held_out={held_out_names}; device={dev}",
            flush=True,
        )
    for prog in train_prog_names:
        recs, pstats = _load_and_sample_program(
            program_files[prog],
            max_n=max_train_per_program,
            max_tokens=max_tokens,
            max_blocks_filter=max_blocks_filter,
            seed=seed,
        )
        pstats["split"] = "train"
        program_stats[prog] = pstats
        train_records.extend(recs)
    for prog in held_out_names:
        recs, pstats = _load_and_sample_program(
            program_files[prog],
            max_n=max_val_per_program,
            max_tokens=max_tokens,
            max_blocks_filter=max_blocks_filter,
            seed=seed + 17,
        )
        pstats["split"] = "val"
        program_stats[prog] = pstats
        val_records.extend(recs)

    val_hashes_all = {r["clif_hash"] for r in val_records}
    cross_overlap_dropped = sum(
        1 for r in train_records if r["clif_hash"] in val_hashes_all
    )
    train_records = [
        r for r in train_records if r["clif_hash"] not in val_hashes_all
    ]
    # Deduplicate samely-hashed functions that appear across train programs.
    seen_train_hashes: set = set()
    deduped_train: List[Dict[str, Any]] = []
    for r in train_records:
        h = r["clif_hash"]
        if h in seen_train_hashes:
            continue
        seen_train_hashes.add(h)
        deduped_train.append(r)
    train_records = deduped_train
    train_hashes = {r["clif_hash"] for r in train_records}
    assert len(train_hashes) == len(train_records)
    val_hashes = {r["clif_hash"] for r in val_records}
    if not train_records:
        raise ValueError("LOPO train split is empty after sampling")
    if not val_records:
        raise ValueError("LOPO held-out program split is empty after sampling")
    assert train_hashes.isdisjoint(val_hashes), "LOPO clif_hash train/val leaked!"
    assert set(train_prog_names).isdisjoint(set(held_out_names)), "program leaked!"
    assert {r["program"] for r in train_records}.isdisjoint(
        {r["program"] for r in val_records}
    ), "program field leaked!"

    if verbose:
        print(
            f"[clif-g-jepa] selected train={len(train_records)} fns "
            f"({len(train_prog_names)} programs), "
            f"held-out={len(val_records)} fns "
            f"({held_out_names}); hash_overlap=0",
            flush=True,
        )
    all_selected = train_records + val_records
    t_rw = time.perf_counter()
    if verbose:
        print(
            f"[clif-g-jepa] running real clif_superopt rewrites on "
            f"{len(all_selected)} selected functions...",
            flush=True,
        )
    rewrites = rewrite_clif_records(all_selected, workers=workers)
    if verbose:
        print(
            f"[clif-g-jepa] rewrite pass finished in "
            f"{time.perf_counter()-t_rw:.1f}s",
            flush=True,
        )

    # Build rich graph + flat examples.
    tokenizer_v2 = ClifTokenizerV2()
    flat_tok_full = ClifTokenizer(max_len=100000, vocab_size=256)
    all_examples: List[Dict[str, Any]] = []
    t_prep = time.perf_counter()
    for idx, (rec, rw) in enumerate(zip(all_selected, rewrites)):
        ex = _graph_example_from_records(
            rec,
            rw,
            tokenizer_v2,
            flat_tok_full,
            max_block_tokens=max_block_tokens,
        )
        all_examples.append(ex)
        if verbose and ((idx + 1) % 100 == 0 or idx + 1 == len(all_selected)):
            print(
                f"  [clif-g-jepa prep {idx+1}/{len(all_selected)}] "
                f"elapsed={time.perf_counter()-t_prep:.1f}s",
                flush=True,
            )
    train_examples = all_examples[: len(train_records)]
    val_examples = all_examples[len(train_records) :]
    assert {e["clif_hash"] for e in train_examples}.isdisjoint(
        {e["clif_hash"] for e in val_examples}
    )

    def _canon_stats(examples: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
        alias = sum(e["alias_lines_removed"] for e in examples)
        orig = sum(e["orig_token_count"] for e in examples)
        canon = sum(e["canonical_token_count"] for e in examples)
        saved = orig - canon
        return {
            "n_functions": len(examples),
            "alias_lines_removed": int(alias),
            "orig_token_count": int(orig),
            "canonical_token_count": int(canon),
            "token_savings": int(saved),
            "token_savings_pct": round(100.0 * saved / max(orig, 1), 4),
            "long_functions_gt5000_tokens": int(
                sum(1 for e in examples if e["orig_token_count"] > 5000)
            ),
            "max_orig_tokens": int(
                max((e["orig_token_count"] for e in examples), default=0)
            ),
            "max_canonical_tokens": int(
                max((e["canonical_token_count"] for e in examples), default=0)
            ),
            "max_blocks": int(
                max((e["canonical_orig"].num_blocks for e in examples), default=0)
            ),
            "functions_with_gt_max_blocks": int(
                sum(
                    1
                    for e in examples
                    if e["canonical_orig"].num_blocks > max_blocks
                )
            ),
            "changed_functions": int(sum(1 for e in examples if e["changed"])),
        }

    canon_train = _canon_stats(train_examples)
    canon_val = _canon_stats(val_examples)
    trunc_train_pct = 100.0 * sum(
        1 for e in train_examples if e["flat_truncated"]
    ) / max(len(train_examples), 1)
    trunc_val_pct = 100.0 * sum(
        1 for e in val_examples if e["flat_truncated"]
    ) / max(len(val_examples), 1)

    # ---- Train static-feature MLP baseline -------------------------------
    results: Dict[str, Any] = {}
    train_times: Dict[str, float] = {}
    if include_static_baseline:
        t_s = time.perf_counter()
        static_model = StaticClifMlpBaseline().to(dev)
        train_static_baseline(
            static_model,
            train_examples,
            steps=steps,
            batch_size=batch_size,
            lr=lr,
            device=dev,
            seed=seed,
        )
        static_val = evaluate_static_baseline(
            static_model, val_examples, device=dev
        )
        static_val["params"] = int(
            sum(p.numel() for p in static_model.parameters())
        )
        static_val["train_time_s"] = round(time.perf_counter() - t_s, 3)
        results["static_mlp_no_jepa"] = static_val
        train_times["static_mlp_no_jepa"] = static_val["train_time_s"]
        if verbose:
            print(
                f"[clif-g-jepa] Static MLP held-out: "
                f"code_bytes_pair_acc={static_val['code_bytes_pairwise_acc_pct']:.2f}% "
                f"num_branches_pair_acc={static_val['num_branches_pairwise_acc_pct']:.2f}% "
                f"in {static_val['train_time_s']:.1f}s",
                flush=True,
            )

    # ---- Train flat 256-token ClifJepaModel baseline ---------------------
    if include_flat_baseline:
        t_f = time.perf_counter()
        flat_train = [_to_flat_example(e) for e in train_examples]
        flat_val = [_to_flat_example(e) for e in val_examples]
        flat_cfg = default_clif_v5_config()
        flat_model = ClifJepaModel(flat_cfg).to(dev)
        from model.clif_jepa import _evaluate_jepa_model, _train_jepa_model

        hi_train = np.array(
            [ex["benefit_target"][2] for ex in flat_train],
            dtype=np.float64,
        )
        n_pos = float(hi_train.sum())
        n_neg = float(len(hi_train) - n_pos)
        pos_weight = torch.tensor(
            [min(8.0, max(0.25, n_neg / max(n_pos, 1.0)))],
            dtype=torch.float32,
            device=dev,
        )
        _train_jepa_model(
            flat_model,
            flat_train,
            steps=int(flat_steps if flat_steps is not None else steps),
            batch_size=batch_size,
            lr=lr,
            device=dev,
            seed=seed,
            pos_weight=pos_weight,
        )
        flat_metrics = _evaluate_jepa_model(flat_model, flat_val, dev)
        flat_metrics["params"] = int(
            sum(p.numel() for p in flat_model.parameters())
        )
        flat_metrics["train_time_s"] = round(time.perf_counter() - t_f, 3)
        flat_metrics["truncated_val_pct"] = round(trunc_val_pct, 2)
        flat_metrics["truncated_train_pct"] = round(trunc_train_pct, 2)
        results["flat_256_clif_jepa"] = flat_metrics
        train_times["flat_256_clif_jepa"] = flat_metrics["train_time_s"]
        if verbose:
            print(
                f"[clif-g-jepa] Flat-256 ClifJepa held-out: "
                f"code_bytes_pair_acc={flat_metrics['code_bytes_pairwise_acc_pct']:.2f}% "
                f"num_branches_pair_acc={flat_metrics['num_branches_pairwise_acc_pct']:.2f}% "
                f"truncated={trunc_val_pct:.1f}% "
                f"in {flat_metrics['train_time_s']:.1f}s",
                flush=True,
            )

    # ---- Train generalized CLIF Canon v2 + ClifTokenizerV2 + CLIF-G-JEPA -
    t_g = time.perf_counter()
    cfg = ClifGraphJepaConfig(
        vocab_size=512,
        d_model=d_model,
        n_heads=n_heads,
        d_ff=d_model * 2,
        block_encoder_layers=block_layers,
        cfg_layers=cfg_layers,
        max_block_tokens=max_block_tokens,
        max_blocks=max_blocks,
        num_actions=NUM_ACTIONS_GRAPH,
        cost_dims=4,
        idm_hidden=d_model,
        benefit_hidden=d_model,
    )
    graph_model = ClifGraphJepaModel(cfg).to(dev)
    train_info = train_clif_g_jepa(
        graph_model,
        train_examples,
        steps=steps,
        batch_size=batch_size,
        lr=lr,
        device=dev,
        seed=seed,
        verbose=verbose,
    )
    graph_val = evaluate_clif_g_jepa(
        graph_model, val_examples, device=dev, batch_size=batch_size
    )
    graph_val["params"] = int(
        sum(p.numel() for p in graph_model.parameters())
    )
    graph_val["train_time_s"] = round(time.perf_counter() - t_g, 3)
    graph_val["truncation_pct"] = 0.0
    graph_val["token_truncation_pct"] = 0.0
    graph_val["block_drop_pct"] = 0.0
    graph_val["window_pooled_val_functions"] = int(
        sum(
            1
            for e in val_examples
            if e["canonical_orig"].num_blocks > max_blocks
        )
    )
    results["clif_g_jepa_v2"] = graph_val
    train_times["clif_g_jepa_v2"] = graph_val["train_time_s"]
    if verbose:
        print(
            f"[clif-g-jepa] CLIF-G-JEPA held-out: "
            f"code_bytes_pair_acc={graph_val['code_bytes_pairwise_acc_pct']:.2f}% "
            f"num_branches_pair_acc={graph_val['num_branches_pairwise_acc_pct']:.2f}% "
            f"IDM acc={graph_val['idm_action_accuracy']:.3f} "
            f"IDM macro_f1={graph_val['idm_macro_f1']:.3f} | "
            f"eff_rank={graph_val['effective_rank']:.1f} "
            f"dead_dims={graph_val['dead_dims_frac']:.4f} "
            f"pair_cos={graph_val['mean_pair_cos']:.3f} "
            f"in {graph_val['train_time_s']:.1f}s",
            flush=True,
        )

    if ckpt_out is not None:
        save_clif_g_jepa_checkpoint(
            ckpt_out,
            graph_model,
            tokenizer_v2,
            metadata={
                "lopo": {
                    "train_programs": train_prog_names,
                    "held_out_programs": held_out_names,
                    "steps": int(steps),
                }
            },
        )

    head_to_head: Dict[str, Dict[str, Any]] = {}
    metric_keys = [
        "code_bytes_pairwise_acc_pct",
        "num_branches_pairwise_acc_pct",
        "num_insts_pairwise_acc_pct",
        "peak_live_max_pairwise_acc_pct",
        "code_bytes_log_mae",
        "num_branches_log_mae",
        "benefit_high_impact_acc_pct",
        "benefit_high_impact_auroc",
        "benefit_high_impact_f1",
        "benefit_branch_reduction_ratio_mae",
    ]
    for key in metric_keys:
        row: Dict[str, Any] = {}
        for model_name, m in results.items():
            if key in m:
                row[model_name] = m[key]
        if row:
            head_to_head[key] = row
    for key in (
        "effective_rank",
        "min_dim_std",
        "mean_dim_std",
        "dead_dims_frac",
        "mean_pair_cos",
        "idm_action_accuracy",
        "idm_macro_f1",
        "idm_micro_f1",
        "idm_bit_accuracy",
    ):
        if key in results["clif_g_jepa_v2"]:
            head_to_head[key] = {
                "clif_g_jepa_v2": results["clif_g_jepa_v2"][key]
            }

    report: Dict[str, Any] = {
        "mode": "strict_lopo_clif_g_jepa_v2",
        "seed": int(seed),
        "device": str(dev),
        "steps": int(steps),
        "batch_size": int(batch_size),
        "lr": float(lr),
        "config": cfg.to_dict(),
        "split": {
            "corpus_dir": str(corpus_dir),
            "train_programs": train_prog_names,
            "held_out_programs": held_out_names,
            "num_train_programs": len(train_prog_names),
            "num_held_out_programs": len(held_out_names),
            "train_functions": len(train_examples),
            "val_functions": len(val_examples),
            "train_unique_hashes": len(train_hashes),
            "val_unique_hashes": len(val_hashes),
            "train_val_hash_overlap": 0,
            "train_val_program_overlap": 0,
            "cross_program_overlap_dropped": int(cross_overlap_dropped),
            "program_stats": program_stats,
            "max_train_per_program": int(max_train_per_program),
            "max_val_per_program": int(max_val_per_program),
            "max_tokens_filter": int(max_tokens),
            "max_blocks_filter": int(max_blocks_filter),
        },
        "canonicalization": {
            "train": canon_train,
            "val": canon_val,
            "total_alias_lines_removed": int(
                canon_train["alias_lines_removed"]
                + canon_val["alias_lines_removed"]
            ),
            "total_orig_token_count": int(
                canon_train["orig_token_count"] + canon_val["orig_token_count"]
            ),
            "total_canonical_token_count": int(
                canon_train["canonical_token_count"]
                + canon_val["canonical_token_count"]
            ),
            "total_token_savings_pct": round(
                100.0
                * (
                    (canon_train["orig_token_count"] + canon_val["orig_token_count"])
                    - (
                        canon_train["canonical_token_count"]
                        + canon_val["canonical_token_count"]
                    )
                )
                / max(
                    canon_train["orig_token_count"] + canon_val["orig_token_count"], 1
                ),
                4,
            ),
        },
        "truncation": {
            "flat_256_truncated_train_pct": round(trunc_train_pct, 2),
            "flat_256_truncated_val_pct": round(trunc_val_pct, 2),
            "clif_g_jepa_token_truncation_pct": 0.0,
            "clif_g_jepa_block_drop_pct": 0.0,
            "clif_g_jepa_zero_token_truncation_pct": 100.0,
            "clif_g_jepa_zero_block_loss_pct": 100.0,
            "long_functions_gt5000_tokens_train": canon_train[
                "long_functions_gt5000_tokens"
            ],
            "long_functions_gt5000_tokens_val": canon_val[
                "long_functions_gt5000_tokens"
            ],
            "window_pooled_val_functions": graph_val[
                "window_pooled_val_functions"
            ],
        },
        "results": results,
        "head_to_head": head_to_head,
        "train_info": train_info,
        "checkpoint": str(ckpt_out) if ckpt_out is not None else None,
        "elapsed_s": round(time.perf_counter() - t0, 3),
    }
    if report_out is not None:
        rp = Path(report_out)
        rp.parent.mkdir(parents=True, exist_ok=True)
        rp.write_text(json.dumps(report, indent=2), encoding="utf-8")
        report["report_out"] = str(rp)
    if verbose:
        _print_lopo_table(results)
        print(f"[clif-g-jepa] report -> {report_out}", flush=True)
    return report


def _print_lopo_table(results: Dict[str, Any]) -> None:
    print("\n=== Strict LOPO Held-Out-Program Results ===")
    header = (
        f"{'Model':<24} | {'code_bytes':>10} | {'branches':>10} | "
        f"{'high_imp_f1':>11} | {'IDM_acc':>8} | {'eff_rank':>8} | "
        f"{'dead_dims':>9} | {'pair_cos':>8}"
    )
    print(header)
    print("-" * len(header))
    for name in (
        "static_mlp_no_jepa",
        "flat_256_clif_jepa",
        "clif_g_jepa_v2",
    ):
        m = results.get(name)
        if not m:
            continue
        idm_acc = (
            f"{100.0*m.get('idm_action_accuracy', 0.0):.1f}%"
            if "idm_action_accuracy" in m
            else "n/a"
        )
        eff = (
            f"{m.get('effective_rank', 0.0):.1f}"
            if "effective_rank" in m
            else "n/a"
        )
        dead = (
            f"{m.get('dead_dims_frac', 0.0):.3f}"
            if "dead_dims_frac" in m
            else "n/a"
        )
        pc = (
            f"{m.get('mean_pair_cos', 0.0):.3f}"
            if "mean_pair_cos" in m
            else "n/a"
        )
        print(
            f"{name:<24} | "
            f"{m.get('code_bytes_pairwise_acc_pct', 0.0):>9.2f}% | "
            f"{m.get('num_branches_pairwise_acc_pct', 0.0):>9.2f}% | "
            f"{m.get('benefit_high_impact_f1', 0.0):>11.3f} | "
            f"{idm_acc:>8} | {eff:>8} | {dead:>9} | {pc:>8}"
        )
    print()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="CLIF Canon v2 + ClifTokenizerV2 + CLIF-G-JEPA (IDM + VICReg)"
    )
    parser.add_argument(
        "--lopo-eval",
        action="store_true",
        help="Run strict held-out-program (LOPO) local ablation",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=DEFAULT_CLIF_ALL12_DIR,
        help="Directory of 12-program Milo CLIF JSONLs",
    )
    parser.add_argument(
        "--report-out",
        type=Path,
        default=DEFAULT_LOPO_REPORT_OUT,
    )
    parser.add_argument(
        "--ckpt-out",
        type=Path,
        default=DEFAULT_GRAPH_CKPT_OUT,
    )
    parser.add_argument("--steps", type=int, default=DEFAULT_LOPO_STEPS)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--max-train-per-program", type=int, default=48)
    parser.add_argument("--max-val-per-program", type=int, default=64)
    parser.add_argument("--max-tokens", type=int, default=16000)
    parser.add_argument("--max-blocks-filter", type=int, default=384)
    parser.add_argument("--d-model", type=int, default=160)
    parser.add_argument("--n-heads", type=int, default=4)
    parser.add_argument("--block-layers", type=int, default=2)
    parser.add_argument("--cfg-layers", type=int, default=2)
    parser.add_argument("--no-flat-baseline", action="store_true")
    parser.add_argument("--no-static-baseline", action="store_true")
    args = parser.parse_args(argv)
    if not args.lopo_eval:
        parser.print_help()
        return 0
    report = run_lopo_ablation(
        data_dir=args.data_dir,
        report_out=args.report_out,
        ckpt_out=args.ckpt_out,
        steps=args.steps,
        batch_size=args.batch_size,
        lr=args.lr,
        seed=args.seed,
        device=args.device,
        workers=args.workers,
        max_train_per_program=args.max_train_per_program,
        max_val_per_program=args.max_val_per_program,
        max_tokens=args.max_tokens,
        max_blocks_filter=args.max_blocks_filter,
        d_model=args.d_model,
        n_heads=args.n_heads,
        block_layers=args.block_layers,
        cfg_layers=args.cfg_layers,
        include_flat_baseline=not args.no_flat_baseline,
        include_static_baseline=not args.no_static_baseline,
    )
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
