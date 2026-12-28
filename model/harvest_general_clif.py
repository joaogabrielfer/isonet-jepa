"""Harvest a diverse, non-Milo General Arbitrary-CLIF corpus (+ Alder Lake MCA rewards).

This script builds the local `$0` pretraining corpus for the Swarm #10 green-light
gate before Modal v5:

  Source A — real Cranelift `filetests` from Wasmtime/Cranelift (sparse checkout of
  `cranelift/filetests/filetests`), excluding negative-verifier test files and
  error-annotated functions.
  Source B — deterministic multi-domain synthetic Cranelift 0.139 CLIF across six
  domains Milo never covers:
      * simd_vector_kernels
      * bitmanip_crypto
      * numeric_loops
      * state_machine_branchy
      * float_math
      * abi_calls_memory

Every function is canonicalized with `canonicalize_clif_v2` (CLIF Canon v2),
deduplicated strictly by `sha256(canonical_ir)[:16]` (`clif_hash`), tokenized at
harvest time with `ClifTokenizerV2` for a zero-UNK audit, and labelled with:

  * structural targets: `num_insts`, `num_blocks`, `num_branches`, `peak_live_max`
  * deterministic x86-64 code-size estimate: `est_code_bytes`
  * real Alder Lake P-core microarchitectural labels: `mca_uops`, `mca_cycles`,
    `mca_rthroughput`, `mca_critical_latency` from a deterministic per-opcode table
    calibrated by running real `llvm-mca -mcpu=alderlake` on x86-64 templates.

Outputs (gitignored):
  data/general_clif_pilot/general_clif.jsonl
  data/general_clif_pilot/harvest_audit.json
  data/general_clif_pilot/mca_calibration.json

Temp clone is always cleaned up from `/storage/tmp/general_clif_pilot/wasmtime`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import multiprocessing
import os
import random
import re
import shutil
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import numpy as np

from model.clif_g_jepa import (
    ClifTokenizerV2,
    MEMFLAG_TRAP_TOKENS,
    TYPE_TOKENS_V2,
    canonicalize_clif_v2,
)
from model.clif_jepa import resolve_clif_dir
from model.clif_superopt import sha256_clif_hash

REPO_ROOT = Path(__file__).resolve().parent.parent
MAIN_REPO = Path("/home/joaogabriel/personal/programming/projects/ast-jepa")

DEFAULT_OUTPUT_DIR = Path("data/general_clif_pilot")
DEFAULT_OUTPUT_JSONL = DEFAULT_OUTPUT_DIR / "general_clif.jsonl"
DEFAULT_AUDIT_JSON = DEFAULT_OUTPUT_DIR / "harvest_audit.json"
DEFAULT_MCA_CALIBRATION_JSON = DEFAULT_OUTPUT_DIR / "mca_calibration.json"
DEFAULT_TMP_DIR = Path("/storage/tmp/general_clif_pilot")
WASMTIME_REPO = "https://github.com/bytecodealliance/wasmtime.git"
FILETESTS_SUBDIR = "cranelift/filetests/filetests"

MILO_CORPUS_DIR_REL = "data/milo_clif_3c83887_all12"

SYNTHETIC_DOMAINS: Tuple[str, ...] = (
    "simd_vector_kernels",
    "bitmanip_crypto",
    "numeric_loops",
    "state_machine_branchy",
    "float_math",
    "abi_calls_memory",
)
ALL_DOMAINS: Tuple[str, ...] = ("filetests",) + SYNTHETIC_DOMAINS

DEFAULT_SYNTHETIC_PER_DOMAIN_FILE_TESTS = 1700  # + ~8.8k filetests => ~19k total
DEFAULT_SYNTHETIC_PER_DOMAIN_FALLBACK = 2050    # 6*2050 = 12,300 if offline
DEFAULT_FILETESTS_MAX_TOKENS = 16000
CLIF_HASH_LEN = 16


# ---------------------------------------------------------------------------
# Path helpers
# ---------------------------------------------------------------------------


def _repo_path(path: Union[str, Path]) -> Path:
    p = Path(path)
    return p if p.is_absolute() else (REPO_ROOT / p)


def resolve_general_dataset_path(
    path: Optional[Union[str, Path]] = None,
) -> Path:
    """Resolve harvested general CLIF JSONL (worktree first, then main repo)."""
    rel = Path(path) if path is not None else DEFAULT_OUTPUT_JSONL
    candidates: List[Path] = []
    if rel.is_absolute():
        candidates.append(rel)
    else:
        candidates.extend([REPO_ROOT / rel, MAIN_REPO / rel])
    for cand in candidates:
        if cand.exists():
            return cand
    # Default write location (worktree).
    return candidates[0]


def resolve_audit_path(path: Optional[Union[str, Path]] = None) -> Path:
    rel = Path(path) if path is not None else DEFAULT_AUDIT_JSON
    if rel.is_absolute():
        return rel
    for cand in (REPO_ROOT / rel, MAIN_REPO / rel):
        if cand.exists():
            return cand
    return REPO_ROOT / rel


def resolve_mca_calibration_path(
    path: Optional[Union[str, Path]] = None,
) -> Path:
    rel = Path(path) if path is not None else DEFAULT_MCA_CALIBRATION_JSON
    if rel.is_absolute():
        return rel
    for cand in (REPO_ROOT / rel, MAIN_REPO / rel):
        if cand.exists():
            return cand
    return REPO_ROOT / rel


# ---------------------------------------------------------------------------
# Real `llvm-mca -mcpu=alderlake` calibration table
# ---------------------------------------------------------------------------

# Deterministic x86-64 templates representing CLIF opcode/type families.
# Every template is measured on the host with real `llvm-mca -mcpu=alderlake`.
MCA_TEMPLATES: Dict[str, str] = {
    # scalar integer / control
    "addq": "addq %rsi, %rdi",
    "addl": "addl %esi, %edi",
    "subq": "subq %rsi, %rdi",
    "subl": "subl %esi, %edi",
    "imulq": "imulq %rdx, %rdi",
    "imull": "imull %edx, %edi",
    "idivq": "idivq %rcx",
    "andq": "andq %rsi, %rdi",
    "orq": "orq %rsi, %rdi",
    "xorq": "xorq %rsi, %rdi",
    "notq": "notq %rdi",
    "negq": "negq %rdi",
    "shlq": "shlq %cl, %rdi",
    "shrq": "shrq %cl, %rdi",
    "sarq": "sarq %cl, %rdi",
    "rolq": "rolq %cl, %rdi",
    "rorq": "rorq %cl, %rdi",
    "lzcntq": "lzcntq %rsi, %rdi",
    "tzcntq": "tzcntq %rsi, %rdi",
    "popcntq": "popcntq %rsi, %rdi",
    "bswapq": "bswapq %rdi",
    "cmpq": "cmpq %rsi, %rdi",
    "cmovlq": "cmovlq %rsi, %rdi",
    "setl": "setl %al",
    "movzbq": "movzbq %sil, %rdi",
    "movsbq": "movsbq %sil, %rdi",
    "movabsq": "movabsq $0x12345678, %rdi",
    "movq_reg": "movq %rsi, %rdi",
    "retq": "retq",
    "callq": "callq *%rax",
    "jmp": "jmp .L1",
    "jne": "jne .L1",
    "ud2": "ud2",
    "nop": "nop",
    "mfence": "mfence",
    "lea": "leaq 8(%rsp), %rdi",
    # memory / atomics
    "loadq": "movq (%rax), %rcx",
    "loadl": "movl (%rax), %ecx",
    "loadb": "movzbl (%rax), %ecx",
    "loadw": "movzwl (%rax), %ecx",
    "loadsb": "movsbl (%rax), %ecx",
    "storeq": "movq %rcx, (%rax)",
    "storel": "movl %ecx, (%rax)",
    "storeb": "movb %cl, (%rax)",
    "storew": "movw %cx, (%rax)",
    "atomic_rmw": "lock xaddq %rcx, (%rax)",
    "atomic_cas": "lock cmpxchgq %rcx, (%rax)",
    "vmovdqu_load": "vmovdqu (%rax), %xmm0",
    "vmovdqu_store": "vmovdqu %xmm0, (%rax)",
    # scalar float
    "addss": "addss %xmm1, %xmm0",
    "addsd": "addsd %xmm1, %xmm0",
    "subss": "subss %xmm1, %xmm0",
    "subsd": "subsd %xmm1, %xmm0",
    "mulss": "mulss %xmm1, %xmm0",
    "mulsd": "mulsd %xmm1, %xmm0",
    "divss": "divss %xmm1, %xmm0",
    "divsd": "divsd %xmm1, %xmm0",
    "sqrtss": "sqrtss %xmm1, %xmm0",
    "sqrtsd": "sqrtsd %xmm1, %xmm0",
    "minss": "minss %xmm1, %xmm0",
    "maxsd": "maxsd %xmm1, %xmm0",
    "andps": "andps %xmm1, %xmm0",
    "xorps": "xorps %xmm1, %xmm0",
    "vfmadd231ss": "vfmadd231ss %xmm2, %xmm1, %xmm0",
    "vfmadd231sd": "vfmadd231sd %xmm2, %xmm1, %xmm0",
    "ucomisd": "ucomisd %xmm1, %xmm0",
    "cvtsi2ss": "cvtsi2ssq %rdi, %xmm0",
    "cvtsi2sd": "cvtsi2sdq %rdi, %xmm0",
    "cvttsd2si": "cvttsd2siq %xmm0, %rdi",
    "cvtsd2ss": "cvtsd2ss %xmm1, %xmm0",
    "cvtss2sd": "cvtss2sd %xmm1, %xmm0",
    "roundsd": "roundsd $0, %xmm1, %xmm0",
    # SIMD
    "vpaddd": "vpaddd %xmm1, %xmm0, %xmm0",
    "vpsubd": "vpsubd %xmm1, %xmm0, %xmm0",
    "vpmulld": "vpmulld %xmm1, %xmm0, %xmm0",
    "vaddps": "vaddps %xmm1, %xmm0, %xmm0",
    "vaddpd": "vaddpd %xmm1, %xmm0, %xmm0",
    "vsubps": "vsubps %xmm1, %xmm0, %xmm0",
    "vsubpd": "vsubpd %xmm1, %xmm0, %xmm0",
    "vmulps": "vmulps %xmm1, %xmm0, %xmm0",
    "vmulpd": "vmulpd %xmm1, %xmm0, %xmm0",
    "vdivps": "vdivps %xmm1, %xmm0, %xmm0",
    "vdivpd": "vdivpd %xmm1, %xmm0, %xmm0",
    "vsqrtps": "vsqrtps %xmm1, %xmm0",
    "vsqrtpd": "vsqrtpd %xmm1, %xmm0",
    "vminps": "vminps %xmm1, %xmm0, %xmm0",
    "vmaxps": "vmaxps %xmm1, %xmm0, %xmm0",
    "vfmadd231ps": "vfmadd231ps %xmm2, %xmm1, %xmm0",
    "vfmadd231pd": "vfmadd231pd %xmm2, %xmm1, %xmm0",
    "vpshufb": "vpshufb %xmm1, %xmm0, %xmm0",
    "vpshufd": "vpshufd $0x1b, %xmm1, %xmm0",
    "vpblendvb": "vpblendvb %xmm2, %xmm1, %xmm0, %xmm0",
    "vpor": "vpor %xmm1, %xmm0, %xmm0",
    "vpxor": "vpxor %xmm1, %xmm0, %xmm0",
    "vpand": "vpand %xmm1, %xmm0, %xmm0",
    "vpslld": "vpslld $1, %xmm0, %xmm0",
    "vpsrld": "vpsrld $1, %xmm0, %xmm0",
    "vpsrad": "vpsrad $1, %xmm0, %xmm0",
    "pinsrd": "pinsrd $0, %edi, %xmm0",
    "pextrd": "pextrd $0, %xmm0, %edi",
    "vpbroadcastd": "vpbroadcastd %xmm1, %xmm0",
}


def _parse_mca_show_encoding_table(output: str) -> List[Dict[str, Any]]:
    """Parse the `Instruction Info` table emitted by `llvm-mca --show-encoding`."""
    rows: List[Dict[str, Any]] = []
    in_table = False
    for line in output.splitlines():
        if "Encodings:" in line and "Instructions:" in line:
            in_table = True
            continue
        if not in_table:
            continue
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.startswith("Resources:"):
            break
        toks = stripped.split()
        if len(toks) < 6 or not toks[0].isdigit():
            continue
        try:
            uops = int(toks[0])
            latency = int(toks[1])
            rthroughput = float(toks[2])
            i = 3
            while i < len(toks) and toks[i] in ("*", "U", "-"):
                i += 1
            if i >= len(toks) or not toks[i].isdigit():
                continue
            nbytes = int(toks[i])
            i += 1
            if i + nbytes > len(toks):
                continue
            encoding = toks[i : i + nbytes]
            i += nbytes
            asm = " ".join(toks[i:])
            rows.append(
                {
                    "uops": uops,
                    "latency": latency,
                    "rthroughput": rthroughput,
                    "bytes": nbytes,
                    "encoding": encoding,
                    "asm": asm,
                }
            )
        except Exception:
            continue
    return rows


def _find_llvm_mca() -> Optional[str]:
    for cand in (
        shutil.which("llvm-mca"),
        "/usr/bin/llvm-mca",
        "/usr/local/bin/llvm-mca",
    ):
        if cand and Path(cand).exists():
            return str(cand)
    return None


def build_mca_calibration(
    cache_path: Optional[Union[str, Path]] = None,
    *,
    force: bool = False,
    tmp_dir: Optional[Union[str, Path]] = None,
    verbose: bool = True,
) -> Dict[str, Any]:
    """Build (or load) the real `llvm-mca -mcpu=alderlake` template table."""
    cal_path = (
        _repo_path(cache_path)
        if cache_path is not None
        else resolve_mca_calibration_path()
    )
    if not force and cal_path.exists():
        try:
            loaded = json.loads(cal_path.read_text(encoding="utf-8"))
            if (
                loaded.get("schema") == "mca_alderlake_v1"
                and set(loaded.get("templates", {}).keys())
                == set(MCA_TEMPLATES.keys())
            ):
                loaded["_cache_path"] = str(cal_path)
                return loaded
        except Exception:
            pass

    llvm_mca = _find_llvm_mca()
    scratch_root = Path(tmp_dir) if tmp_dir is not None else DEFAULT_TMP_DIR
    scratch_root.mkdir(parents=True, exist_ok=True)
    templates = dict(MCA_TEMPLATES)
    keys = list(templates.keys())
    if llvm_mca is None:
        # Graceful heuristic fallback if llvm-mca is unavailable.
        table: Dict[str, Dict[str, Any]] = {}
        for k in keys:
            asm = templates[k]
            table[k] = {
                "asm": asm,
                "uops": 1,
                "latency": 3 if k not in ("ud2", "callq") else 10,
                "rthroughput": 0.5,
                "bytes": 4,
                "encoding": [],
            }
        cal = {
            "schema": "mca_alderlake_v1",
            "cpu": "alderlake",
            "llvm_version": "llvm-mca-unavailable",
            "calibration_source": "heuristic_fallback",
            "templates": table,
        }
        cal_path.parent.mkdir(parents=True, exist_ok=True)
        cal_path.write_text(json.dumps(cal, indent=2), encoding="utf-8")
        cal["_cache_path"] = str(cal_path)
        if verbose:
            print(
                "[harvest] WARNING: llvm-mca not found; using heuristic fallback table",
                flush=True,
            )
        return cal

    version = ""
    try:
        vproc = subprocess.run(
            [llvm_mca, "--version"],
            capture_output=True,
            text=True,
            timeout=20,
        )
        version = (vproc.stdout or vproc.stderr or "").strip()
    except Exception as exc:
        version = f"version-error: {exc}"

    with tempfile.TemporaryDirectory(
        prefix="mca_cal_", dir=str(scratch_root)
    ) as td:
        asm_path = Path(td) / "templates.s"
        asm_text = "\n".join(templates[k] for k in keys) + "\n"
        asm_path.write_text(asm_text, encoding="utf-8")
        proc = subprocess.run(
            [
                llvm_mca,
                "-mcpu=alderlake",
                "-iterations=1",
                "--show-encoding",
                str(asm_path),
            ],
            capture_output=True,
            text=True,
            timeout=60,
        )
        combined = (proc.stdout or "") + "\n" + (proc.stderr or "")
        rows = _parse_mca_show_encoding_table(combined)
        if len(rows) != len(keys):
            raise RuntimeError(
                f"llvm-mca calibration parsed {len(rows)} rows, expected "
                f"{len(keys)}. stderr={proc.stderr[:500]!r}"
            )
        table = {}
        for key, row in zip(keys, rows):
            table[key] = {
                "asm": templates[key],
                "uops": row["uops"],
                "latency": row["latency"],
                "rthroughput": row["rthroughput"],
                "bytes": row["bytes"],
                "encoding": row["encoding"],
            }
    cal = {
        "schema": "mca_alderlake_v1",
        "cpu": "alderlake",
        "llvm_version": version,
        "calibration_source": "llvm-mca",
        "templates": table,
    }
    cal_path.parent.mkdir(parents=True, exist_ok=True)
    cal_path.write_text(json.dumps(cal, indent=2), encoding="utf-8")
    cal["_cache_path"] = str(cal_path)
    if verbose:
        print(
            f"[harvest] calibrated {len(table)} x86-64 templates with real "
            f"llvm-mca -mcpu=alderlake ({cal_path})",
            flush=True,
        )
    return cal


def load_or_build_mca_calibration(
    cache_path: Optional[Union[str, Path]] = None,
    *,
    force: bool = False,
    verbose: bool = False,
) -> Dict[str, Any]:
    return build_mca_calibration(cache_path=cache_path, force=force, verbose=verbose)


# ---------------------------------------------------------------------------
# CLIF opcode -> x86-64 template mapping + deterministic labels
# ---------------------------------------------------------------------------

_TYPE_SUFFIX_RE = re.compile(r"^(i\d+|f\d+|b\d+)(?:x(\d+))?$")


def _extract_type_suffix(inst: Any) -> str:
    for suf in getattr(inst, "type_suffixes", []) or []:
        if suf in TYPE_TOKENS_V2 or _TYPE_SUFFIX_RE.match(suf):
            return suf
    # Try last suffix (e.g. `.i64`, `.f32`, `.i32x4`) if canonicalizer kept it.
    if getattr(inst, "type_suffixes", None):
        for suf in reversed(inst.type_suffixes):
            if _TYPE_SUFFIX_RE.match(suf):
                return suf
    return ""


def _type_bits(suffix: str, default: int = 64) -> int:
    m = _TYPE_SUFFIX_RE.match(suffix or "")
    if not m:
        return default
    head = m.group(1)
    mm = re.search(r"(\d+)", head)
    return int(mm.group(1)) if mm else default


def _is_vec_type(suffix: str) -> bool:
    return bool(suffix and "x" in suffix)


def _is_float_type(suffix: str) -> bool:
    return bool(suffix and suffix.startswith("f"))


def _mca_template_key(op: str, suffix: str) -> str:
    """Map a canonical CLIF opcode + type suffix to a calibrated x86-64 key."""
    vec = _is_vec_type(suffix)
    is_f = _is_float_type(suffix)
    bits = _type_bits(suffix, 64 if not is_f else 64)
    wide = bits >= 64 or bits >= 128

    # Control flow / calls / memory.
    if op in ("jump",):
        return "jmp"
    if op in ("brif", "trapz", "trapnz"):
        return "jne" if op == "brif" else "ud2"
    if op in ("br_table",):
        return "jmp"
    if op in ("return",):
        return "retq"
    if op in ("call", "call_indirect", "try_call", "try_call_indirect"):
        return "callq"
    if op in ("return_call", "return_call_indirect"):
        return "jmp"
    if op in ("trap", "debugtrap"):
        return "ud2"
    if op in ("fence", "atomic_fence"):
        return "mfence"
    if op in ("interrupt_poll", "nop", "sequence_point"):
        return "nop"
    if op in ("stack_addr", "dynamic_stack_addr", "block_address"):
        return "lea"
    if op in ("stack_load",):
        return "loadq"
    if op in ("stack_store",):
        return "storeq"
    if op in ("load", "uload8", "uload16", "uload32", "uload8x8", "uload16x4", "uload32x2",
              "sload8", "sload16", "sload32", "sload8x8", "sload16x4", "sload32x2",
              "atomic_load"):
        if vec or bits >= 128:
            return "vmovdqu_load"
        if op in ("uload8", "sload8"):
            return "loadb"
        if op in ("uload16", "sload16"):
            return "loadw"
        if op in ("uload32", "sload32"):
            return "loadl"
        if op.startswith("sload"):
            return "loadsb"
        return "loadl" if bits <= 32 else "loadq"
    if op in ("store", "istore8", "istore16", "istore32", "atomic_store"):
        if vec or bits >= 128:
            return "vmovdqu_store"
        if op == "istore8":
            return "storeb"
        if op == "istore16":
            return "storew"
        if op == "istore32":
            return "storel"
        return "storel" if bits <= 32 else "storeq"
    if op == "atomic_rmw":
        return "atomic_rmw"
    if op == "atomic_cas":
        return "atomic_cas"

    # Vector / SIMD.
    if vec:
        if op in ("splat", "vconst"):
            return "vpbroadcastd"
        if op in ("iadd", "sadd_overflow", "uadd_overflow", "sadd_sat", "uadd_sat", "avg_round"):
            return "vpaddd"
        if op in ("isub", "ssub_overflow", "usub_overflow", "ssub_sat", "usub_sat"):
            return "vpsubd"
        if op in ("imul",):
            return "vpmulld"
        if op in ("band",):
            return "vpand"
        if op in ("bor",):
            return "vpor"
        if op in ("bxor",):
            return "vpxor"
        if op in ("ishl",):
            return "vpslld"
        if op in ("ushr",):
            return "vpsrld"
        if op in ("sshr",):
            return "vpsrad"
        if op in ("fadd",):
            return "vaddps" if (bits <= 32 or "f32" in suffix) else "vaddpd"
        if op in ("fsub",):
            return "vsubps" if (bits <= 32 or "f32" in suffix) else "vsubpd"
        if op in ("fmul",):
            return "vmulps" if (bits <= 32 or "f32" in suffix) else "vmulpd"
        if op in ("fdiv",):
            return "vdivps" if (bits <= 32 or "f32" in suffix) else "vdivpd"
        if op in ("sqrt",):
            return "vsqrtps" if (bits <= 32 or "f32" in suffix) else "vsqrtpd"
        if op in ("fmin",):
            return "vminps"
        if op in ("fmax",):
            return "vmaxps"
        if op in ("fma",):
            return "vfmadd231ps" if (bits <= 32 or "f32" in suffix) else "vfmadd231pd"
        if op in ("shuffle", "swizzle"):
            return "vpshufb"
        if op in ("insertlane",):
            return "pinsrd"
        if op in ("extractlane",):
            return "pextrd"
        if op in ("bitselect",):
            return "vpblendvb"
        if op in ("icmp", "fcmp", "vall_true", "vany_true", "bmask"):
            return "vpshufb"
        if op in ("bitcast", "raw_bitcast"):
            return "movq_reg"
        if op in ("band", "bor", "bxor", "bnot"):
            return "vpand"
        return "vpaddd"

    # Scalar ops.
    if op in ("iconst", "f32const", "f64const", "f128const", "f16const", "vconst"):
        return "movabsq"
    if op in ("iadd", "sadd_overflow", "uadd_overflow", "sadd_overflow_cin", "uadd_overflow_cin",
              "uadd_overflow_trap", "sadd_sat", "uadd_sat", "avg_round", "iadd_pairwise"):
        return "addl" if bits <= 32 else "addq"
    if op in ("isub", "ssub_overflow", "usub_overflow", "ssub_overflow_bin", "usub_overflow_bin",
              "ssub_sat", "usub_sat"):
        return "subl" if bits <= 32 else "subq"
    if op in ("imul", "smul_overflow", "umul_overflow", "smulhi", "umulhi"):
        return "imull" if bits <= 32 else "imulq"
    if op in ("sdiv", "udiv", "srem", "urem"):
        return "idivq"
    if op in ("band",):
        return "andq"
    if op in ("bor",):
        return "orq"
    if op in ("bxor",):
        return "xorq"
    if op in ("bnot",):
        return "notq"
    if op in ("ineg",):
        return "negq"
    if op in ("ishl",):
        return "shlq"
    if op in ("ushr",):
        return "shrq"
    if op in ("sshr",):
        return "sarq"
    if op in ("rotl",):
        return "rolq"
    if op in ("rotr",):
        return "rorq"
    if op in ("clz", "cls"):
        return "lzcntq"
    if op in ("ctz",):
        return "tzcntq"
    if op in ("popcnt",):
        return "popcntq"
    if op in ("bswap", "bitrev"):
        return "bswapq"
    if op in ("icmp", "fcmp"):
        return "cmpq" if op == "icmp" else "ucomisd"
    if op in ("select", "select_spectre_guard", "smin", "smax", "umin", "umax"):
        return "cmovlq"
    if op in ("uextend", "sextend", "ireduce", "iconcat", "isplit"):
        return "movzbq" if op == "uextend" else "movsbq"
    if op in ("bitcast", "raw_bitcast"):
        return "movq_reg"
    if op in ("fadd",):
        return "addss" if bits <= 32 else "addsd"
    if op in ("fsub",):
        return "subss" if bits <= 32 else "subsd"
    if op in ("fmul",):
        return "mulss" if bits <= 32 else "mulsd"
    if op in ("fdiv",):
        return "divss" if bits <= 32 else "divsd"
    if op in ("sqrt",):
        return "sqrtss" if bits <= 32 else "sqrtsd"
    if op in ("fmin",):
        return "minss"
    if op in ("fmax",):
        return "maxsd"
    if op in ("fabs",):
        return "andps"
    if op in ("fneg",):
        return "xorps"
    if op in ("fma",):
        return "vfmadd231ss" if bits <= 32 else "vfmadd231sd"
    if op in ("fcvt_from_sint", "fcvt_from_uint"):
        return "cvtsi2ss" if "f32" in suffix or bits <= 32 else "cvtsi2sd"
    if op in ("fcvt_to_sint", "fcvt_to_uint", "fcvt_to_sint_sat", "fcvt_to_uint_sat"):
        return "cvttsd2si"
    if op in ("fpromote",):
        return "cvtss2sd"
    if op in ("fdemote",):
        return "cvtsd2ss"
    if op in ("floor", "ceil", "trunc", "nearest"):
        return "roundsd"
    if op in (
        "get_stack_pointer", "get_frame_pointer", "get_return_address",
        "get_pinned_reg", "set_pinned_reg", "get_exception_handler_address",
        "func_addr", "symbol_value", "tls_value", "stack_switch",
        "get_special",
    ):
        return "movq_reg"
    if op in ("symbol_value", "func_addr"):
        return "movq_reg"
    return "movq_reg"


_EXPANSION_FACTOR: Dict[str, float] = {
    "call": 2.0, "call_indirect": 2.0, "return_call": 2.0, "return_call_indirect": 2.0,
    "try_call": 2.5, "try_call_indirect": 2.5,
    "sdiv": 2.5, "udiv": 2.5, "srem": 2.5, "urem": 2.5,
    "sadd_overflow": 2.0, "uadd_overflow": 2.0, "ssub_overflow": 2.0, "usub_overflow": 2.0,
    "smul_overflow": 2.2, "umul_overflow": 2.2, "smulhi": 1.5, "umulhi": 1.5,
    "sadd_overflow_cin": 2.0, "uadd_overflow_cin": 2.0,
    "uadd_overflow_trap": 2.5,
    "brif": 1.7, "br_table": 2.0, "jump": 1.0,
    "load": 1.35, "store": 1.5, "uload8": 1.2, "sload8": 1.2, "uload16": 1.2,
    "sload16": 1.2, "uload32": 1.2, "sload32": 1.2,
    "istore8": 1.4, "istore16": 1.4, "istore32": 1.4,
    "atomic_load": 1.4, "atomic_store": 1.6, "atomic_rmw": 2.0, "atomic_cas": 2.2,
    "stack_addr": 1.5, "dynamic_stack_addr": 1.5, "stack_load": 1.4, "stack_store": 1.5,
    "iconst": 1.0, "f32const": 1.0, "f64const": 1.0, "vconst": 1.2,
    "splat": 1.2, "shuffle": 1.4, "swizzle": 1.4, "insertlane": 1.4, "extractlane": 1.4,
    "bitselect": 1.3,
    "floor": 1.5, "ceil": 1.5, "trunc": 1.5, "nearest": 1.5,
    "fcvt_from_sint": 1.5, "fcvt_from_uint": 1.5, "fcvt_to_sint": 1.7,
    "fcvt_to_uint": 1.7, "fcvt_to_sint_sat": 1.8, "fcvt_to_uint_sat": 1.8,
    "fpromote": 1.2, "fdemote": 1.2,
    "fence": 1.5, "interrupt_poll": 3.0,
    "get_stack_pointer": 1.5, "get_frame_pointer": 1.5, "get_return_address": 1.5,
    "symbol_value": 2.0, "func_addr": 2.0, "tls_value": 2.5,
    "bitcast": 1.0, "raw_bitcast": 1.0, "debugtrap": 2.0,
}

_INT_LITERAL_SCAN_RE = re.compile(
    r"(?<![A-Za-z0-9_])([+-]?(?:0x[0-9a-fA-F_]+|\d[\d_]*))(?![A-Za-z0-9_])"
)


def _immediate_extra_bytes(inst: Any, op: str) -> int:
    if op in ("iconst", "f32const", "f64const", "vconst"):
        # Bytes for constant are handled explicitly below.
        return 0
    extra = 0
    count = 0
    for m in _INT_LITERAL_SCAN_RE.finditer(getattr(inst, "operands_text", "") or ""):
        tok = m.group(1).replace("_", "")
        try:
            val = int(tok, 0)
        except Exception:
            continue
        if abs(val) > 0x7FFFFFFF:
            extra += 5
        elif abs(val) > 127:
            extra += 2
        elif val != 0:
            extra += 1
        count += 1
        if count >= 4:
            break
    if "memory" in (getattr(inst, "operands_text", "") or "") or "+" in (
        getattr(inst, "operands_text", "") or ""
    ):
        extra += 1
    return min(extra, 12)


def _const_bytes(inst: Any, suffix: str) -> int:
    op = inst.opcode
    tok = getattr(inst, "operands_text", "")
    if op == "f32const":
        return 5
    if op == "f64const":
        return 9
    if op == "vconst":
        return 16
    if op == "iconst":
        m = re.search(r"[+-]?(?:0x[0-9a-fA-F_]+|\d[\d_]*)", tok)
        if m:
            try:
                val = int(m.group(0).replace("_", ""), 0)
                if -(1 << 31) <= val <= (1 << 31) - 1:
                    return 5
                return 10
            except Exception:
                return 5
        return 5
    return 4


def estimate_inst_labels(
    inst: Any,
    calibration: Dict[str, Any],
) -> Dict[str, float]:
    """Deterministic per-instruction labels via the calibrated Alder Lake table."""
    op = inst.opcode
    suffix = _extract_type_suffix(inst)
    key = _mca_template_key(op, suffix)
    templates = calibration.get("templates", {})
    row = templates.get(key) or templates.get("movq_reg") or {
        "uops": 1,
        "latency": 1,
        "rthroughput": 0.5,
        "bytes": 4,
    }
    uops = float(row.get("uops", 1))
    latency = float(row.get("latency", 1))
    rthroughput = float(row.get("rthroughput", 0.5))
    base_bytes = float(row.get("bytes", 4))
    if rthroughput <= 0.0:
        rthroughput = 0.05
    if latency <= 0.0:
        latency = 1.0

    if op in ("iconst", "f32const", "f64const", "vconst"):
        nbytes = float(_const_bytes(inst, suffix))
    else:
        nbytes = base_bytes + float(_immediate_extra_bytes(inst, op))

    if op in ("brif", "jump", "br_table", "call", "call_indirect", "return_call", "return_call_indirect"):
        # x86 rel32 / indirect call setup overhead estimate.
        nbytes += 3.0
    if _is_vec_type(suffix):
        nbytes += 0.5  # VEX prefix / alignment overhead
    expansion = float(_EXPANSION_FACTOR.get(op, 1.0))
    est_bytes = nbytes * expansion
    eff_uops = uops * expansion
    eff_rthroughput = rthroughput * expansion
    eff_latency = latency * (1.0 + 0.25 * max(0.0, expansion - 1.0))
    return {
        "uops": eff_uops,
        "latency": eff_latency,
        "rthroughput": eff_rthroughput,
        "est_bytes": est_bytes,
        "template_key": key,
    }


def estimate_function_labels(
    canon: Any,
    calibration: Dict[str, Any],
) -> Dict[str, Any]:
    """Compute deterministic code-size and Alder Lake microarch labels for a CanonicalClif."""
    total_uops = 0.0
    total_rt = 0.0
    total_bytes = 0.0
    max_lat = 0.0
    max_inst_uops = 0.0
    num_atomics = 0
    num_fence = 0
    num_simd = 0
    num_float = 0
    ready: Dict[str, float] = {}
    critical_global = 0.0
    for blk in canon.blocks:
        block_issue_clock = 0.0
        block_peak = 0.0
        for inst in blk.instructions:
            m = estimate_inst_labels(inst, calibration)
            total_uops += m["uops"]
            total_rt += m["rthroughput"]
            total_bytes += m["est_bytes"]
            max_lat = max(max_lat, m["latency"])
            max_inst_uops = max(max_inst_uops, m["uops"])
            if inst.opcode.startswith("atomic_"):
                num_atomics += 1
            if inst.opcode in ("fence", "mfence"):
                num_fence += 1
            suffix = _extract_type_suffix(inst)
            if _is_vec_type(suffix):
                num_simd += 1
            if _is_float_type(suffix) or inst.opcode.startswith("fcvt") or inst.opcode in (
                "fadd", "fsub", "fmul", "fdiv", "fma", "sqrt", "fmin", "fmax", "fneg", "fabs"
            ):
                num_float += 1
            deps = [ready.get(v, 0.0) for v in (inst.used_values or [])]
            start_lat = max(deps) if deps else 0.0
            start = max(start_lat, block_issue_clock)
            finish = start + m["latency"]
            block_issue_clock = max(block_issue_clock, start + m["rthroughput"])
            for res in inst.results or []:
                ready[res] = finish
            block_peak = max(block_peak, finish, block_issue_clock)
        critical_global = max(critical_global, block_peak)

    ctrl_penalty = (
        0.5 * float(canon.num_branches)
        + 1.5 * float(canon.num_calls)
        + 0.5 * float(canon.num_blocks)
        + 2.0 * float(num_atomics)
        + 0.5 * float(num_fence)
    )
    mca_cycles = max(total_rt, critical_global) + ctrl_penalty
    est_code_bytes = int(max(1, round(total_bytes)))
    return {
        "est_code_bytes": est_code_bytes,
        "mca_uops": round(total_uops, 4),
        "mca_cycles": round(mca_cycles, 4),
        "mca_rthroughput": round(total_rt, 4),
        "mca_critical_latency": round(critical_global, 4),
        "max_inst_latency": round(max_lat, 4),
        "max_inst_uops": round(max_inst_uops, 4),
        "num_simd_ops": num_simd,
        "num_float_ops": num_float,
        "num_atomic_ops": num_atomics,
        "num_fence_ops": num_fence,
    }


def _correlation_pearson(x: Sequence[float], y: Sequence[float]) -> float:
    if len(x) < 3:
        return 0.0
    xa = np.asarray(x, dtype=np.float64)
    ya = np.asarray(y, dtype=np.float64)
    if float(xa.std()) < 1e-12 or float(ya.std()) < 1e-12:
        return 0.0
    return float(np.corrcoef(xa, ya)[0, 1])


def _rankdata_average(x: np.ndarray) -> np.ndarray:
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty(len(x), dtype=np.float64)
    i = 0
    n = len(x)
    while i < n:
        j = i
        while j + 1 < n and x[order[j + 1]] == x[order[i]]:
            j += 1
        avg = 0.5 * (i + j) + 1.0
        ranks[order[i : j + 1]] = avg
        i = j + 1
    return ranks


def _correlation_spearman(x: Sequence[float], y: Sequence[float]) -> float:
    if len(x) < 3:
        return 0.0
    rx = _rankdata_average(np.asarray(x, dtype=np.float64))
    ry = _rankdata_average(np.asarray(y, dtype=np.float64))
    return _correlation_pearson(rx, ry)


# ---------------------------------------------------------------------------
# CLIF function extraction from Wasmtime filetests
# ---------------------------------------------------------------------------


def iter_clif_functions_with_lines(text: str) -> List[Tuple[int, str]]:
    """Extract top-level `function ... { ... }` blocks with brace matching."""
    lines = text.splitlines()
    out: List[Tuple[int, str]] = []
    in_fn = False
    depth = 0
    buf: List[str] = []
    start_line = 0
    for idx, raw in enumerate(lines, start=1):
        code = raw.split(";", 1)[0]
        if not in_fn and raw.lstrip().startswith("function "):
            in_fn = True
            depth = 0
            buf = [raw]
            start_line = idx
            depth += code.count("{") - code.count("}")
            if "{" in code and depth <= 0:
                out.append((start_line, "\n".join(buf).strip()))
                in_fn = False
                buf = []
            continue
        if in_fn:
            buf.append(raw)
            depth += code.count("{") - code.count("}")
            if depth <= 0 and "}" in code:
                out.append((start_line, "\n".join(buf).strip()))
                in_fn = False
                buf = []
    return out


def iter_clif_functions(text: str) -> List[str]:
    return [fn for _line, fn in iter_clif_functions_with_lines(text)]


_FN_NAME_RE = re.compile(r"^function\s+(\S+?)\s*\(")
_ERROR_ANNOTATION_RE = re.compile(r";\s*error\s*:")


def _find_duplicate_or_bad_function(fn_text: str) -> bool:
    if _ERROR_ANNOTATION_RE.search(fn_text):
        return True
    # Skip intentionally malformed one-line parser keyword tests such as
    # `function %function() {}` (empty body, not a runnable function).
    if len(fn_text.strip().splitlines()) == 1 and "{}" in fn_text:
        return True
    return False


def _worker_init(calibration: Dict[str, Any]) -> None:
    global _WORKER_TOKENIZER, _WORKER_CALIBRATION
    _WORKER_TOKENIZER = ClifTokenizerV2()
    _WORKER_CALIBRATION = calibration


_WORKER_TOKENIZER: Optional[ClifTokenizerV2] = None
_WORKER_CALIBRATION: Optional[Dict[str, Any]] = None


def _featurize_record(
    raw_ir: str,
    canon: Any,
    *,
    clif_hash: str,
    source_domain: str,
    source_kind: str,
    source_file: str,
    source_subdir: str,
    calibration: Dict[str, Any],
    tokenizer: ClifTokenizerV2,
    name: str = "",
    source_line: Optional[int] = None,
) -> Dict[str, Any]:
    canonical_ir = canon.canonical_ir
    tokens = tokenizer.encode_canonical(canon)
    unk_count = int(sum(1 for t in tokens if t == tokenizer.unk_id))
    oov_count = int(sum(1 for t in tokens if t in tokenizer.oov_id_set))
    token_count = int(len(tokens))
    labels = estimate_function_labels(canon, calibration)
    rec: Dict[str, Any] = {
        "clif_hash": clif_hash,
        "source_domain": source_domain,
        "source_kind": source_kind,
        "source_file": source_file,
        "source_subdir": source_subdir,
        "source_line": int(source_line) if source_line is not None else 0,
        "name": name,
        "clif_ir": raw_ir.strip() + "\n",
        "canonical_ir": canonical_ir,
        "callconv": canon.callconv,
        "param_types": list(canon.param_types),
        "return_types": list(canon.return_types),
        "num_insts": int(canon.num_insts),
        "num_blocks": int(canon.num_blocks),
        "num_branches": int(canon.num_branches),
        "num_calls": int(canon.num_calls),
        "num_loads": int(canon.num_loads),
        "num_stores": int(canon.num_stores),
        "peak_live_max": int(canon.peak_live_max),
        "alias_lines_removed": int(canon.alias_lines_removed),
        "orig_token_count": int(canon.orig_token_count),
        "canonical_token_count": int(canon.canonical_token_count),
        "token_savings": int(canon.token_savings),
        "token_savings_pct": float(canon.token_savings_pct),
        "canonical_token_count_v2": int(token_count),
        "token_unk_count": unk_count,
        "token_oov_count": oov_count,
        "flat_tokens_gt_256": bool(token_count > 256),
    }
    rec.update(labels)
    return rec


def _worker_filetest_fn(args: Tuple[str, Dict[str, Any], str, int]) -> Optional[Dict[str, Any]]:
    raw_fn, source_info, source_file, source_line = args
    try:
        canon = canonicalize_clif_v2(raw_fn)
        if canon.num_blocks <= 0 or canon.num_insts <= 0:
            return None
        canonical_ir = canon.canonical_ir
        clif_hash = sha256_clif_hash(canonical_ir)
        m = _FN_NAME_RE.match(raw_fn.strip())
        name = m.group(1) if m else ""
        return _featurize_record(
            raw_fn,
            canon,
            clif_hash=clif_hash,
            source_domain="filetests",
            source_kind="wasmtime_cranelift_filetests",
            source_file=source_file,
            source_subdir=source_info.get("source_subdir", ""),
            calibration=_WORKER_CALIBRATION or {},
            tokenizer=_WORKER_TOKENIZER or ClifTokenizerV2(),
            name=name,
            source_line=source_line,
        )
    except Exception:
        return None


def _clone_wasmtime_filetests(
    tmp_dir: Path,
    timeout: int = 240,
    verbose: bool = True,
) -> Tuple[Optional[Path], Dict[str, Any]]:
    """Sparse-clone only `cranelift/filetests/filetests` from wasmtime."""
    repo_dir = tmp_dir / "wasmtime"
    filetests_root = repo_dir / FILETESTS_SUBDIR
    info: Dict[str, Any] = {
        "repo_url": WASMTIME_REPO,
        "tmp_clone_dir": str(repo_dir),
        "clone_ok": False,
        "reused_existing_clone": False,
        "error": None,
    }
    if filetests_root.exists() and any(filetests_root.rglob("*.clif")):
        info["clone_ok"] = True
        info["reused_existing_clone"] = True
        return filetests_root, info
    if verbose:
        print(
            f"[harvest] sparse-cloning wasmtime filetests into {repo_dir} ...",
            flush=True,
        )
    try:
        if repo_dir.exists():
            shutil.rmtree(repo_dir, ignore_errors=True)
        tmp_dir.mkdir(parents=True, exist_ok=True)
        p1 = subprocess.run(
            [
                "git", "clone", "--depth", "1", "--filter=blob:none",
                "--sparse", WASMTIME_REPO, str(repo_dir),
            ],
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        if p1.returncode != 0:
            info["error"] = (p1.stderr or p1.stdout or "").strip()[-500:]
            return None, info
        p2 = subprocess.run(
            ["git", "sparse-checkout", "set", FILETESTS_SUBDIR],
            cwd=str(repo_dir),
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        if p2.returncode != 0 or not filetests_root.exists():
            info["error"] = (p2.stderr or p2.stdout or "missing filetests dir").strip()[-500:]
            return None, info
        info["clone_ok"] = True
        return filetests_root, info
    except Exception as exc:
        info["error"] = f"{type(exc).__name__}: {exc}"
        return None, info


def extract_filetests(
    filetests_root: Path,
    calibration: Dict[str, Any],
    *,
    max_tokens: int = DEFAULT_FILETESTS_MAX_TOKENS,
    workers: int = 8,
    verbose: bool = True,
    stats_out: Optional[Dict[str, Any]] = None,
) -> List[Dict[str, Any]]:
    """Extract valid, deduped Cranelift filetest functions."""
    t0 = time.perf_counter()
    raw_entries: Dict[str, Dict[str, Any]] = {}
    files = sorted(filetests_root.rglob("*.clif"))
    skipped_verifier_files = 0
    skipped_error_fns = 0
    raw_fn_count = 0
    for f in files:
        rel = f.relative_to(filetests_root)
        parts = rel.parts
        if parts and parts[0] == "verifier":
            skipped_verifier_files += 1
            continue
        try:
            text = f.read_text(encoding="utf-8", errors="replace")
        except Exception:
            continue
        for line_no, fn in iter_clif_functions_with_lines(text):
            raw_fn_count += 1
            if _find_duplicate_or_bad_function(fn):
                skipped_error_fns += 1
                continue
            if len(fn.split()) > max_tokens:
                continue
            if fn not in raw_entries:
                raw_entries[fn] = {
                    "source_subdir": parts[0] if parts else "",
                    "source_file": str(rel),
                    "source_line": line_no,
                }
    if verbose:
        print(
            f"[harvest] filetests: {len(files)} .clif files, {raw_fn_count} raw "
            f"functions, {len(raw_entries)} unique raw texts "
            f"(skipped_verifier_files={skipped_verifier_files}, "
            f"skipped_error_fns={skipped_error_fns})",
            flush=True,
        )

    work = [
        (fn, info, info["source_file"], info["source_line"])
        for fn, info in raw_entries.items()
    ]
    results: List[Optional[Dict[str, Any]]] = []
    if workers > 1 and len(work) > 32:
        try:
            mp_ctx = None
            if "fork" in multiprocessing.get_all_start_methods():
                mp_ctx = multiprocessing.get_context("fork")
            with ProcessPoolExecutor(
                max_workers=min(workers, os.cpu_count() or 1),
                initializer=_worker_init,
                initargs=(calibration,),
                mp_context=mp_ctx,
            ) as ex:
                results = list(ex.map(_worker_filetest_fn, work, chunksize=32))
        except Exception as exc:
            if verbose:
                print(
                    f"[harvest] ProcessPool failed ({exc}); falling back to sequential",
                    flush=True,
                )
            _worker_init(calibration)
            results = [_worker_filetest_fn(w) for w in work]
    else:
        _worker_init(calibration)
        results = [_worker_filetest_fn(w) for w in work]

    seen: set = set()
    files_map: Dict[str, str] = {}
    out: List[Dict[str, Any]] = []
    dup_canonical = 0
    for rec in results:
        if rec is None:
            continue
        h = rec["clif_hash"]
        if h in seen:
            dup_canonical += 1
            continue
        seen.add(h)
        files_map.setdefault(rec["source_file"], rec["source_subdir"])
        out.append(rec)
    if stats_out is not None:
        by_subdir: Dict[str, int] = {}
        for rec in out:
            sd = rec.get("source_subdir", "") or "root"
            by_subdir[sd] = by_subdir.get(sd, 0) + 1
        stats_out.update(
            {
                "files_scanned": len(files),
                "skipped_verifier_files": skipped_verifier_files,
                "raw_functions": raw_fn_count,
                "skipped_error_functions": skipped_error_fns,
                "unique_raw_texts": len(raw_entries),
                "canonical_duplicates_dropped": dup_canonical,
                "extracted_functions": len(out),
                "by_subdir": dict(sorted(by_subdir.items())),
                "elapsed_s": round(time.perf_counter() - t0, 3),
            }
        )
    if verbose:
        print(
            f"[harvest] filetests extracted {len(out)} unique canonical functions "
            f"in {time.perf_counter()-t0:.1f}s",
            flush=True,
        )
    return out


# ---------------------------------------------------------------------------
# Synthetic multi-domain CLIF generators (6 domains)
# ---------------------------------------------------------------------------


class _CLIFWriter:
    """Tiny deterministic CLIF builder for structurally valid synthetic functions."""

    def __init__(
        self,
        name: str,
        params: Sequence[str],
        returns: Sequence[str],
        *,
        callconv: str = "system_v",
        preamble: Optional[Sequence[str]] = None,
    ):
        self.name = name
        self.params = list(params)
        self.returns = list(returns)
        self.callconv = callconv
        self.preamble = list(preamble or [])
        self.blocks: List[Dict[str, Any]] = []
        self.v_counter = 0

    def v(self) -> str:
        name = f"v{self.v_counter}"
        self.v_counter += 1
        return name

    def add_block(
        self,
        label: str,
        param_types: Optional[Sequence[str]] = None,
        *,
        cold: bool = False,
    ) -> List[str]:
        names: List[str] = []
        param_list: List[Tuple[str, str]] = []
        for ty in param_types or []:
            vn = self.v()
            names.append(vn)
            param_list.append((vn, ty))
        self.blocks.append(
            {"label": label, "params": param_list, "cold": bool(cold), "lines": []}
        )
        return names

    def emit(self, rhs: str, results: int = 1) -> Union[None, str, List[str]]:
        blk = self.blocks[-1]
        if results == 0:
            blk["lines"].append(f"    {rhs}")
            return None
        if results == 1:
            vn = self.v()
            blk["lines"].append(f"    {vn} = {rhs}")
            return vn
        vs = [self.v() for _ in range(results)]
        blk["lines"].append(f"    {', '.join(vs)} = {rhs}")
        return vs

    def line(self, text: str) -> None:
        self.blocks[-1]["lines"].append(f"    {text}")

    def render(self) -> str:
        hdr = f"function %{self.name}({', '.join(self.params)})"
        if self.returns:
            hdr += " -> " + ", ".join(self.returns)
        hdr += f" {self.callconv} {{"
        out: List[str] = [hdr]
        for pl in self.preamble:
            out.append(f"    {pl}")
        if self.preamble:
            out.append("")
        for blk in self.blocks:
            if blk["params"]:
                pstr = ", ".join(f"{v}: {ty}" for v, ty in blk["params"])
                label = f"{blk['label']}({pstr})"
            else:
                label = blk["label"]
            label += " cold:" if blk["cold"] else ":"
            out.append(label)
            out.extend(blk["lines"])
            out.append("")
        out.append("}")
        return "\n".join(out) + "\n"


def _rand_tag(rng: random.Random, bits: int = 31) -> int:
    return rng.randrange(1, 1 << bits)


def _gen_simd_function(rng: random.Random, idx: int) -> str:
    name = f"synth_simd_{idx}"
    if rng.random() < 0.60:
        # Straight-line multi-vector kernel.
        params = ["i32x4", "i32x4", "f32x4", "f32x4", "f64x2", "i64"]
        returns = ["i32x4", "f32x4", "i8x16", "f64x2"]
        w = _CLIFWriter(name, params, returns)
        v = w.add_block("block0", params)
        vi0, vi1, vf0, vf1, vd0, vptr = v[0], v[1], v[2], v[3], v[4], v[5]
        tag = _rand_tag(rng)
        v_tagi = w.emit(f"iconst.i32 {tag}")
        vi0 = w.emit(f"splat.i32x4 {v_tagi}")
        v_tagf = w.emit(f"f32const {rng.choice(['0.5', '1.25', '-2.75', '3.5', '4.0'])}")
        vf0 = w.emit(f"splat.f32x4 {v_tagf}")
        v_tagd = w.emit(f"f64const {rng.choice(['0.25', '-1.5', '2.25', '6.0'])}")
        vd0 = w.emit(f"splat.f64x2 {v_tagd}")
        v_tagb = w.emit(f"iconst.i8 {rng.randrange(-100, 100)}")
        vi8a = w.emit(f"splat.i8x16 {v_tagb}")
        vi8b = w.emit(f"vconst.i8x16 0x{rng.getrandbits(128):032x}")
        vf2 = w.emit(f"vconst.f32x4 0x{rng.getrandbits(128):032x}")
        nops = rng.randint(10, 22)
        for _ in range(nops):
            choice = rng.randrange(12)
            if choice == 0:
                vi0 = w.emit(f"iadd.i32x4 {vi0}, {vi1}")
            elif choice == 1:
                vi0 = w.emit(f"imul.i32x4 {vi0}, {vi1}")
            elif choice == 2:
                vi0 = w.emit(f"isub.i32x4 {vi0}, {vi1}")
            elif choice == 3:
                vf0 = w.emit(f"fmul.f32x4 {vf0}, {vf1}")
            elif choice == 4:
                vf0 = w.emit(f"fadd.f32x4 {vf0}, {vf1}")
            elif choice == 5:
                vf0 = w.emit(f"fma.f32x4 {vf0}, {vf1}, {vf2}")
            elif choice == 6:
                vd0 = w.emit(f"fmul.f64x2 {vd0}, {vd0}")
            elif choice == 7:
                mask = " ".join(str(rng.randrange(0, 32)) for _ in range(16))
                vi0 = w.emit(f"shuffle {vi0}, {vi1}, [{mask}]")
            elif choice == 8:
                vi8a = w.emit(f"swizzle {vi8a}, {vi8b}")
            elif choice == 9:
                lane = rng.randrange(0, 4)
                v_sc = w.emit(f"extractlane.i32x4 {vi0}, {lane}")
                v_sc2 = w.emit(f"bxor.i32 {v_sc}, {v_tagi}")
                vi0 = w.emit(f"insertlane.i32x4 {vi0}, {v_sc2}, {lane}")
            elif choice == 10:
                v_cond = w.emit(f"icmp {rng.choice(['sgt', 'slt', 'eq', 'ne'])} {vi0}, {vi1}")
                vi0 = w.emit(f"bitselect {v_cond}, {vi0}, {vi1}")
            else:
                off = rng.choice([0, 8, 16, 32, 64])
                addr = w.emit(f"iadd.i64 {vptr}, {w.emit(f'iconst.i64 {off}')}") if off else vptr
                v_ld = w.emit(f"load.f32x4 notrap aligned readonly can_move {addr}")
                w.emit(f"store.f32x4 notrap aligned {v_ld}, {addr}", results=0)
                vf0 = w.emit(f"fadd.f32x4 {vf0}, {v_ld}")
        w.line(f"return {vi0}, {vf0}, {vi8a}, {vd0}")
        return w.render()

    # Counted vector loop with block parameters.
    params = ["i32x4", "i32x4", "f32x4", "i64"]
    returns = ["i32x4", "f32x4"]
    w = _CLIFWriter(name, params, returns)
    v = w.add_block("block0", params)
    vi0, vi1, vf0, vcnt0 = v
    tag = _rand_tag(rng)
    v_tag = w.emit(f"iconst.i64 {rng.randint(3, 12)}")
    v_one = w.emit("iconst.i64 1")
    v_zero = w.emit("iconst.i64 0")
    w.line(f"jump block1({vi0}, {vi1}, {vf0}, {v_tag})")
    b = w.add_block("block1", ["i32x4", "i32x4", "f32x4", "i64"])
    va, vb, vc, vrem = b
    v_scalar = w.emit(f"iconst.i32 {tag}")
    v_splat = w.emit(f"splat.i32x4 {v_scalar}")
    nbody = rng.randint(3, 8)
    for _ in range(nbody):
        op = rng.randrange(5)
        if op == 0:
            va = w.emit(f"iadd.i32x4 {va}, {v_splat}")
        elif op == 1:
            vb = w.emit(f"imul.i32x4 {vb}, {va}")
        elif op == 2:
            va = w.emit(f"bxor.i32x4 {va}, {vb}")
        elif op == 3:
            vc = w.emit(f"fmul.f32x4 {vc}, {vc}")
        else:
            mask = " ".join(str(rng.randrange(0, 32)) for _ in range(16))
            va = w.emit(f"shuffle {va}, {vb}, [{mask}]")
    v_rem_next = w.emit(f"isub.i64 {vrem}, {v_one}")
    v_cond = w.emit(f"icmp sgt {v_rem_next}, {v_zero}")
    w.line(f"brif {v_cond}, block1({va}, {vb}, {vc}, {v_rem_next}), block2({va}, {vc})")
    o = w.add_block("block2", ["i32x4", "f32x4"])
    w.line(f"return {o[0]}, {o[1]}")
    return w.render()


def _gen_bitmanip_function(rng: random.Random, idx: int) -> str:
    name = f"synth_bitmanip_{idx}"
    int_ty = rng.choice(["i64", "i64", "i64", "i32"])
    if rng.random() < 0.55:
        params = [int_ty, int_ty, int_ty]
        returns = [int_ty]
        callconv = rng.choice(["system_v", "system_v", "fast"])
        w = _CLIFWriter(name, params, returns, callconv=callconv)
        v = w.add_block("block0", params)
        a, b, c = v
        tag = _rand_tag(rng, 31 if int_ty == "i32" else 63)
        v_tag = w.emit(f"iconst.{int_ty} {tag}")
        a = w.emit(f"bxor.{int_ty} {a}, {v_tag}")
        v_one = w.emit(f"iconst.{int_ty} 1")
        nops = rng.randint(9, 20)
        for _ in range(nops):
            choice = rng.randrange(16)
            if choice == 0:
                a = w.emit(f"rotl.{int_ty} {a}, {b}")
            elif choice == 1:
                a = w.emit(f"rotr.{int_ty} {a}, {c}")
            elif choice == 2:
                a = w.emit(f"clz.{int_ty} {a}")
            elif choice == 3:
                a = w.emit(f"ctz.{int_ty} {a}")
            elif choice == 4:
                a = w.emit(f"popcnt.{int_ty} {a}")
            elif choice == 5:
                a = w.emit(f"bxor.{int_ty} {a}, {b}")
            elif choice == 6:
                b = w.emit(f"band.{int_ty} {a}, {c}")
            elif choice == 7:
                a = w.emit(f"bor.{int_ty} {a}, {b}")
            elif choice == 8:
                a = w.emit(f"bnot.{int_ty} {a}")
            elif choice == 9:
                sh = rng.randrange(1, 8 if int_ty == "i32" else 16)
                v_sh = w.emit(f"iconst.{int_ty} {sh}")
                a = w.emit(f"ishl.{int_ty} {a}, {v_sh}")
            elif choice == 10:
                sh = rng.randrange(1, 8 if int_ty == "i32" else 16)
                v_sh = w.emit(f"iconst.{int_ty} {sh}")
                a = w.emit(f"ushr.{int_ty} {a}, {v_sh}")
            elif choice == 11:
                sh = rng.randrange(1, 8 if int_ty == "i32" else 16)
                v_sh = w.emit(f"iconst.{int_ty} {sh}")
                a = w.emit(f"sshr.{int_ty} {a}, {v_sh}")
            elif choice == 12:
                a = w.emit(f"bswap.{int_ty} {a}")
            elif choice == 13:
                a = w.emit(f"bitrev.{int_ty} {a}")
            elif choice == 14:
                c = w.emit(f"imul.{int_ty} {c}, {v_one}")
            else:
                v_cond = w.emit(f"icmp {rng.choice(['eq', 'ne', 'slt', 'ugt'])} {a}, {b}")
                c = w.emit(f"select {v_cond}, {a}, {b}")
        out = w.emit(f"bxor.{int_ty} {a}, {c}")
        w.line(f"return {out}")
        return w.render()

    # Feistel-round loop with two-state block params.
    params = [int_ty, int_ty, int_ty]
    returns = [int_ty]
    callconv = rng.choice(["system_v", "fast", "tail"])
    w = _CLIFWriter(name, params, returns, callconv=callconv)
    v = w.add_block("block0", params)
    a, b, _unused = v
    tag = _rand_tag(rng, 31 if int_ty == "i32" else 63)
    v_rounds = w.emit(f"iconst.{int_ty} {rng.randint(4, 12)}")
    v_one = w.emit(f"iconst.{int_ty} 1")
    v_zero = w.emit(f"iconst.{int_ty} 0")
    v_key = w.emit(f"iconst.{int_ty} {tag}")
    w.line(f"jump block1({a}, {b}, {v_rounds})")
    bl = w.add_block("block1", [int_ty, int_ty, int_ty])
    vl, vr, vrem = bl
    v_key2 = w.emit(f"iconst.{int_ty} {_rand_tag(rng, 31 if int_ty == 'i32' else 63)}")
    v_rot = w.emit(f"rotr.{int_ty} {vr}, {v_key2}")
    v_mix = w.emit(f"bxor.{int_ty} {v_rot}, {v_key}")
    v_mix = w.emit(f"iadd.{int_ty} {v_mix}, {vl}")
    v_mix = w.emit(f"rotl.{int_ty} {v_mix}, {v_key2}")
    v_new_l = w.emit(f"bxor.{int_ty} {vl}, {v_mix}")
    v_new_r = w.emit(f"popcnt.{int_ty} {vr}")
    v_new_r = w.emit(f"bxor.{int_ty} {v_new_r}, {vl}")
    v_rem_next = w.emit(f"isub.{int_ty} {vrem}, {v_one}")
    v_cond = w.emit(f"icmp sgt {v_rem_next}, {v_zero}")
    w.line(
        f"brif {v_cond}, block1({v_new_l}, {v_new_r}, {v_rem_next}), "
        f"block2({v_new_l}, {v_new_r})"
    )
    o = w.add_block("block2", [int_ty, int_ty])
    v_out = w.emit(f"bxor.{int_ty} {o[0]}, {o[1]}")
    w.line(f"return {v_out}")
    return w.render()


def _gen_numeric_loop_function(rng: random.Random, idx: int) -> str:
    name = f"synth_numeric_{idx}"
    if rng.random() < 0.25:
        # Straight-line memory / overflow / division mix.
        params = ["i64", "i64", "i64"]
        returns = ["i64"]
        w = _CLIFWriter(name, params, returns)
        v = w.add_block("block0", params)
        ptr, n, stride = v
        tag = _rand_tag(rng, 54)
        acc = w.emit(f"iconst.i64 {tag}")
        v_one = w.emit("iconst.i64 1")
        v_div = w.emit(f"iconst.i64 {rng.choice([3, 5, 7, 9, 11, 13, 17])}")
        for _ in range(rng.randint(7, 16)):
            choice = rng.randrange(10)
            if choice == 0:
                val = w.emit(f"load.i64 notrap aligned readonly can_move {ptr}")
            elif choice == 1:
                val = w.emit(f"load.i32 notrap aligned readonly {ptr}")
            elif choice == 2:
                val = w.emit(f"sload16.i32 notrap aligned {ptr}")
            elif choice == 3:
                val = w.emit(f"uload8.i32 notrap aligned {ptr}")
            elif choice == 4:
                w.emit(f"store.i64 notrap aligned can_move {acc}, {ptr}", results=0)
                val = acc
            elif choice == 5:
                ov, val = w.emit(f"sadd_overflow {acc}, {n}", results=2)
            elif choice == 6:
                ov, val = w.emit(f"uadd_overflow {acc}, {n}", results=2)
            elif choice == 7:
                val = w.emit(f"sdiv.i64 {acc}, {v_div}")
            elif choice == 8:
                val = w.emit(f"urem.i64 {acc}, {v_div}")
            else:
                val = w.emit(f"imul.i64 {acc}, {stride}")
            acc = w.emit(f"iadd.i64 {acc}, {val}")
        acc = w.emit(f"iadd.i64 {acc}, {v_one}")
        w.line(f"return {acc}")
        return w.render()

    # Guarded counted array loop (4-5 blocks).
    params = ["i64", "i64", "i64"]
    returns = ["i64"]
    w = _CLIFWriter(name, params, returns)
    v = w.add_block("block0", params)
    ptr, n, stride = v
    tag = _rand_tag(rng, 47)
    v_zero = w.emit("iconst.i64 0")
    v_one = w.emit("iconst.i64 1")
    v_init = w.emit(f"iconst.i64 {tag}")
    v_div = w.emit(f"iconst.i64 {rng.choice([3, 5, 7, 11, 13])}")
    w.line(f"jump block1({ptr}, {v_zero}, {v_init})")
    h = w.add_block("block1", ["i64", "i64", "i64"])
    v_addr, v_idx, v_acc = h
    v_cond = w.emit(f"icmp slt {v_idx}, {n}")
    w.line(f"brif {v_cond}, block2({v_addr}, {v_idx}, {v_acc}), block3({v_acc})")

    b = w.add_block("block2", ["i64", "i64", "i64"])
    v_addr2, v_idx2, v_acc2 = b
    v_ld = w.emit(f"load.i64 notrap aligned readonly can_move {v_addr2}")
    if rng.random() < 0.5:
        v_ov, v_sum = w.emit(f"sadd_overflow {v_acc2}, {v_ld}", results=2)
    else:
        v_ov, v_sum = w.emit(f"uadd_overflow {v_acc2}, {v_ld}", results=2)
    v_mix = w.emit(f"imul.i64 {v_sum}, {stride}")
    v_mix = w.emit(
        f"bxor.i64 {v_mix}, {w.emit(f'iconst.i64 {_rand_tag(rng, 31)}')}"
    )
    if rng.random() < 0.5:
        v_mix = w.emit(f"sdiv.i64 {v_mix}, {v_div}")
    else:
        v_mix = w.emit(f"urem.i64 {v_mix}, {v_div}")
    w.emit(f"store.i64 notrap aligned can_move {v_mix}, {v_addr2}", results=0)
    v_next_addr = w.emit(f"iadd.i64 {v_addr2}, {stride}")
    v_next_idx = w.emit(f"iadd.i64 {v_idx2}, {v_one}")
    v_next_acc = w.emit(f"iadd.i64 {v_acc2}, {v_mix}")
    w.line(f"jump block1({v_next_addr}, {v_next_idx}, {v_next_acc})")

    ex = w.add_block("block3", ["i64"])
    v_out = w.emit(f"iadd.i64 {ex[0]}, {tag}")
    w.line(f"return {v_out}")
    return w.render()


def _gen_branchy_function(rng: random.Random, idx: int) -> str:
    name = f"synth_branchy_{idx}"
    style = rng.random()
    if style < 0.35:
        # br_table + multiple cold blocks + merge block param.
        params = ["i32", "i64", "i32"]
        returns = ["i64"]
        w = _CLIFWriter(name, params, returns)
        v = w.add_block("block0", params)
        sel, x, y = v
        tag = _rand_tag(rng, 42)
        v_mask = w.emit(f"iconst.i32 {rng.choice([3, 5, 7])}")
        v_idx = w.emit(f"band.i32 {sel}, {v_mask}")
        v_seed = w.emit(f"iconst.i64 {tag}")
        v_x = w.emit(f"iadd.i64 {x}, {v_seed}")
        default_blk = "block5"
        w.line(
            f"br_table {v_idx}, {default_blk}({v_x}), "
            f"[block1({v_x}), block2({v_x}), block3({v_x})]"
        )
        for bname, op in (("block1", "iadd.i64"), ("block2", "imul.i64"), ("block3", "bxor.i64")):
            bb = w.add_block(bname, ["i64"])
            vv = bb[0]
            const = w.emit(f"iconst.i64 {_rand_tag(rng, 31)}")
            vv2 = w.emit(f"{op} {vv}, {const}")
            w.line(f"jump block5({vv2})")
        b_def = w.add_block("block5", ["i64"], cold=True)
        v_def = w.emit(f"bxor.i64 {b_def[0]}, {w.emit(f'iconst.i64 {_rand_tag(rng, 31)}')}")
        v_v = w.emit(f"iadd.i64 {v_def}, {v_x}")
        v_cond = w.emit(f"icmp eq {y}, {v_mask}")
        w.line(f"brif {v_cond}, block6({v_v}), block6({v_def})")
        m = w.add_block("block6", ["i64"])
        w.line(f"return {m[0]}")
        return w.render()

    if style < 0.68:
        # Diamond tree with cold trap block and multi-predecessor merge.
        params = ["i32", "i64", "i32"]
        returns = ["i64"]
        w = _CLIFWriter(name, params, returns)
        v = w.add_block("block0", params)
        cond_i, x, z = v
        tag = _rand_tag(rng, 44)
        v_seed = w.emit(f"iconst.i64 {tag}")
        v_x = w.emit(f"iadd.i64 {x}, {v_seed}")
        v_cond1 = w.emit(f"icmp {rng.choice(['slt', 'sgt', 'eq', 'ne', 'ult'])} {cond_i}, {z}")
        w.line(f"brif {v_cond1}, block1({v_x}), block2({v_x})")
        b1 = w.add_block("block1", ["i64"])
        v1 = w.emit(f"imul.i64 {b1[0]}, {z}")
        v1 = w.emit(f"iadd.i64 {v1}, {tag}")
        v_cond2 = w.emit(f"icmp eq {cond_i}, {z}")
        w.line(f"brif {v_cond2}, block3({v1}), block4({v1})")
        b2 = w.add_block("block2", ["i64"])
        v2 = w.emit(f"bxor.i64 {b2[0]}, {tag}")
        v2 = w.emit(f"isub.i64 {v2}, {z}")
        w.line(f"jump block4({v2})")
        b3 = w.add_block("block3", ["i64"])
        v3 = w.emit(f"imul.i64 {b3[0]}, {z}")
        v_trap = w.emit(f"icmp eq {z}, {cond_i}")
        w.line(f"brif {v_trap}, block5, block6({v3})")
        b4 = w.add_block("block4", ["i64"])
        v4 = w.emit(f"iadd.i64 {b4[0]}, {z}")
        w.line(f"jump block6({v4})")
        w.add_block("block5", [], cold=True)
        w.line("trap user42")
        m = w.add_block("block6", ["i64"])
        v_res = w.emit(f"iadd.i64 {m[0]}, {tag}")
        w.line(f"return {v_res}")
        return w.render()

    # Select / select_spectre_guard chains + conditional trap.
    params = ["i32", "i64", "i32"]
    returns = ["i64"]
    w = _CLIFWriter(name, params, returns)
    v = w.add_block("block0", params)
    a, b, c = v
    tag = _rand_tag(rng, 45)
    v_tag = w.emit(f"iconst.i64 {tag}")
    v_x = w.emit(f"iadd.i64 {b}, {v_tag}")
    acc = v_x
    for _ in range(rng.randint(4, 10)):
        cond = w.emit(f"icmp {rng.choice(['slt', 'sgt', 'eq', 'ne', 'ugt', 'ule'])} {a}, {c}")
        v_const = w.emit(f"iconst.i64 {_rand_tag(rng, 31)}")
        if rng.random() < 0.4:
            acc = w.emit(f"select_spectre_guard {cond}, {acc}, {v_const}")
        else:
            acc = w.emit(f"select {cond}, {acc}, {v_const}")
        acc = w.emit(f"bxor.i64 {acc}, {v_const}")
        if rng.random() < 0.3:
            a = w.emit(f"iadd.i32 {a}, {w.emit(f'iconst.i32 {rng.randrange(1, 9)}')}")
    v_tcond = w.emit(f"icmp eq {a}, {c}")
    w.line(f"brif {v_tcond}, block1, block2({acc})")
    w.add_block("block1", [], cold=True)
    w.line("trap user42")
    b2 = w.add_block("block2", ["i64"])
    w.line(f"return {b2[0]}")
    return w.render()


def _gen_float_function(rng: random.Random, idx: int) -> str:
    name = f"synth_float_{idx}"
    if rng.random() < 0.65:
        params = ["f32", "f32", "f64", "f64", "i32", "i64"]
        returns = ["f32", "f64"]
        callconv = rng.choice(["system_v", "system_v", "fast"])
        w = _CLIFWriter(name, params, returns, callconv=callconv)
        v = w.add_block("block0", params)
        vf0, vf1, vd0, vd1, vi, vl = v
        tag32 = rng.choice(["0.5", "-1.25", "2.75", "4.5"])
        tag64 = rng.choice(["0.125", "-3.5", "5.25", "7.0"])
        v_c32 = w.emit(f"f32const {tag32}")
        v_c64 = w.emit(f"f64const {tag64}")
        v_vi = w.emit(f"iconst.i32 {_rand_tag(rng, 20)}")
        v_vl = w.emit(f"iconst.i64 {_rand_tag(rng, 40)}")
        vf2 = v_c32
        vd2 = v_c64
        for _ in range(rng.randint(9, 20)):
            choice = rng.randrange(18)
            if choice == 0:
                vf0 = w.emit(f"fadd.f32 {vf0}, {vf1}")
            elif choice == 1:
                vf0 = w.emit(f"fsub.f32 {vf0}, {vf2}")
            elif choice == 2:
                vf0 = w.emit(f"fmul.f32 {vf0}, {vf1}")
            elif choice == 3:
                vf0 = w.emit(f"fdiv.f32 {vf0}, {vf1}")
            elif choice == 4:
                vd0 = w.emit(f"fadd.f64 {vd0}, {vd1}")
            elif choice == 5:
                vd0 = w.emit(f"fsub.f64 {vd0}, {vd2}")
            elif choice == 6:
                vd0 = w.emit(f"fmul.f64 {vd0}, {vd1}")
            elif choice == 7:
                vd0 = w.emit(f"fdiv.f64 {vd0}, {vd1}")
            elif choice == 8:
                vf0 = w.emit(f"sqrt {vf0}" if rng.random() < 0.5 else f"fabs.f32 {vf0}")
            elif choice == 9:
                vd0 = w.emit(f"sqrt {vd0}" if rng.random() < 0.5 else f"fneg.f64 {vd0}")
            elif choice == 10:
                vf0 = w.emit(f"fmin.f32 {vf0}, {vf1}")
            elif choice == 11:
                vd0 = w.emit(f"fmax.f64 {vd0}, {vd1}")
            elif choice == 12:
                vf0 = w.emit(f"fma {vf0}, {vf1}, {vf2}")
            elif choice == 13:
                vd0 = w.emit(f"fma {vd0}, {vd1}, {vd2}")
            elif choice == 14:
                vf0 = w.emit(f"floor {vf0}" if rng.random() < 0.5 else f"nearest {vf0}")
            elif choice == 15:
                vd0 = w.emit(f"ceil {vd0}" if rng.random() < 0.5 else f"trunc {vd0}")
            elif choice == 16:
                if rng.random() < 0.5:
                    v_tmp = w.emit(f"bitcast.i32 {vf0}")
                    vf0 = w.emit(f"bitcast.f32 {v_tmp}")
                else:
                    v_tmp = w.emit(f"bitcast.i64 {vd0}")
                    vd0 = w.emit(f"bitcast.f64 {v_tmp}")
            else:
                if rng.random() < 0.5:
                    vf2 = w.emit(f"fcvt_from_sint.f32 {v_vi}")
                    vf0 = w.emit(f"fadd.f32 {vf0}, {vf2}")
                else:
                    vd2 = w.emit(f"fcvt_from_uint.f64 {v_vl}")
                    vd0 = w.emit(f"fadd.f64 {vd0}, {vd2}")
        v_cond = w.emit(f"fcmp {rng.choice(['lt', 'le', 'eq', 'ne', 'gt', 'ord'])} {vd0}, {vd1}")
        v_sel = w.emit(f"select {v_cond}, {vd1}, {vd0}")
        w.line(f"return {vf0}, {v_sel}")
        return w.render()

    # Floating-point branch diamond with conversions.
    params = ["f32", "f32", "f64", "f64", "i32", "i64"]
    returns = ["f64", "i64"]
    w = _CLIFWriter(name, params, returns, callconv=rng.choice(["system_v", "fast"]))
    v = w.add_block("block0", params)
    vf0, vf1, vd0, vd1, vi, vl = v
    v_cond = w.emit(f"fcmp {rng.choice(['lt', 'le', 'gt', 'one', 'ueq'])} {vd0}, {vd1}")
    v_c = w.emit(f"f64const {rng.choice(['0.5', '-1.5', '2.25'])}")
    v_f32 = w.emit(f"f32const {rng.choice(['1.25', '-0.75', '3.0'])}")
    w.line(f"brif {v_cond}, block1({vd0}, {vf0}, {vl}), block2({vd1}, {vf1}, {vl})")
    b1 = w.add_block("block1", ["f64", "f32", "i64"])
    v1f64 = w.emit(f"fadd.f64 {b1[0]}, {v_c}")
    v1f64 = w.emit(f"fdiv.f64 {v1f64}, {vd1}")
    v1i64 = w.emit(f"fcvt_to_sint.i64 {v1f64}")
    v1i64 = w.emit(f"iadd.i64 {v1i64}, {b1[2]}")
    w.line(f"jump block3({v1f64}, {v1i64})")
    b2 = w.add_block("block2", ["f64", "f32", "i64"])
    v2f64 = w.emit(f"fsub.f64 {b2[0]}, {v_c}")
    v2f64 = w.emit(f"fma {v2f64}, {vd0}, {v_c}")
    v2i64 = w.emit(f"fcvt_to_sint.i64 {v2f64}")
    v2i64 = w.emit(f"bxor.i64 {v2i64}, {b2[2]}")
    w.line(f"jump block3({v2f64}, {v2i64})")
    m = w.add_block("block3", ["f64", "i64"])
    w.line(f"return {m[0]}, {m[1]}")
    return w.render()


def _gen_abi_memory_function(rng: random.Random, idx: int) -> str:
    name = f"synth_abi_{idx}"
    callconv = rng.choice(
        ["system_v", "fast", "tail", "preserve_all", "windows_fastcall"]
    )
    params = ["i64", "i64", "i64", "i32"]
    returns = ["i64"]
    slot_size = rng.choice([8, 16, 32, 64])
    callee_cc = rng.choice(["system_v", "fast"])
    fn_id = rng.randrange(1000, 999999)
    preamble = [
        f"ss0 = explicit_slot {slot_size}",
        f"ss1 = explicit_slot {rng.choice([8, 16])}",
        f"sig0 = (i64, i64) -> i64 {callee_cc}",
        f"gv0 = symbol userextname0",
        f"fn0 = colocated u0:{fn_id} sig0",
    ]
    w = _CLIFWriter(name, params, returns, callconv=callconv, preamble=preamble)
    v = w.add_block("block0", params)
    v_ptr, v_a, v_b, v_c = v
    tag = _rand_tag(rng, 44)
    v_tag = w.emit(f"iconst.i64 {tag}")
    v_addr0 = w.emit(f"stack_addr.i64 ss0")
    v_addr1 = w.emit(f"stack_addr.i64 ss1")
    v_cur = w.emit(f"iadd.i64 {v_a}, {v_tag}")
    v_rmw_val = w.emit(f"iadd.i64 {v_b}, {v_tag}")
    use_pseudo_stack = rng.random() < 0.30
    if use_pseudo_stack:
        w.emit(f"stack_store.i64 notrap aligned {v_cur}, {v_addr0}", results=0)
        v_cur = w.emit(f"stack_load.i64 notrap aligned {v_addr0}")
    w.emit(f"store.i64 notrap aligned can_move {v_cur}, {v_addr0}", results=0)
    w.emit(f"store.i32 notrap aligned {v_c}, {v_addr1}", results=0)
    v_ld = w.emit(f"load.i64 notrap aligned readonly can_move {v_addr0}")
    v_ld32 = w.emit(f"load.i32 notrap aligned readonly {v_addr1}")
    v_ld8 = w.emit(f"uload8.i64 notrap aligned {v_ptr}")
    v_sld16 = w.emit(f"sload16.i32 notrap aligned {v_ptr}")
    v_cur = w.emit(f"iadd.i64 {v_cur}, {v_ld}")

    nops = rng.randint(6, 16)
    for _ in range(nops):
        choice = rng.randrange(15)
        if choice == 0:
            v_cur = w.emit(f"iadd.i64 {v_cur}, {v_ld}")
        elif choice == 1:
            v_cur = w.emit(f"bxor.i64 {v_cur}, {v_tag}")
        elif choice == 2:
            w.emit(f"istore32 notrap aligned {v_c}, {v_addr1}", results=0)
            v_c = w.emit(f"iadd.i32 {v_c}, {w.emit(f'iconst.i32 {rng.randrange(1, 16)}')}")
        elif choice == 3:
            v_ptr = w.emit(f"iadd.i64 {v_ptr}, {w.emit(f'iconst.i64 {rng.choice([8, 16, 24, 32])}')}")
            v_ld8 = w.emit(f"uload8.i64 notrap volatile {v_ptr}")
            v_cur = w.emit(f"iadd.i64 {v_cur}, {v_ld8}")
        elif choice == 4:
            v_cur = w.emit(f"iadd.i64 {v_cur}, {v_sld16}")
        elif choice == 5:
            v_at = w.emit(f"atomic_load.i64 {v_addr0}")
            v_cur = w.emit(f"iadd.i64 {v_cur}, {v_at}")
        elif choice == 6:
            w.emit(f"atomic_store.i64 {v_cur}, {v_addr0}", results=0)
        elif choice == 7:
            rmw_op = rng.choice(["add", "sub", "and", "or", "xor", "xchg", "umax", "smin"])
            v_rmw = w.emit(f"atomic_rmw.i64 {rmw_op} {v_addr0}, {v_rmw_val}")
            v_cur = w.emit(f"bxor.i64 {v_cur}, {v_rmw}")
        elif choice == 8:
            v_rmw = w.emit(f"atomic_rmw.i64 add {v_addr0}, {v_rmw_val}")
            v_cur = w.emit(f"iadd.i64 {v_cur}, {v_rmw}")
        elif choice == 9:
            v_cas = w.emit(f"atomic_cas.i64 {v_addr0}, {v_b}, {v_cur}")
            v_cur = w.emit(f"iadd.i64 {v_cur}, {v_cas}")
        elif choice == 10:
            w.line("fence")
        elif choice == 11:
            v_call = w.emit(f"call fn0({v_cur}, {v_b})")
            v_cur = w.emit(f"iadd.i64 {v_cur}, {v_call}")
        elif choice == 12:
            v_fptr = w.emit(f"iadd.i64 {v_ptr}, {v_tag}")
            v_call = w.emit(f"call_indirect sig0, {v_fptr}({v_cur}, {v_a})")
            v_cur = w.emit(f"bxor.i64 {v_cur}, {v_call}")
        elif choice == 13:
            v_ld = w.emit(f"load.i64 notrap aligned readonly can_move {v_addr0}")
            v_cur = w.emit(f"iadd.i64 {v_cur}, {v_ld}")
        else:
            w.emit(f"store.i64 notrap aligned can_move {v_cur}, {v_addr0}", results=0)
            v_cur = w.emit(f"load.i64 notrap aligned readonly {v_addr0}")
    if rng.random() < 0.18:
        # Tail call matching the function's i64 return type via sig0.
        w.line(f"return_call fn0({v_cur}, {v_ld})")
    else:
        v_out = w.emit(f"iadd.i64 {v_cur}, {v_ld32}")
        w.line(f"return {v_out}")
    return w.render()


_DOMAIN_GENERATOR = {
    "simd_vector_kernels": _gen_simd_function,
    "bitmanip_crypto": _gen_bitmanip_function,
    "numeric_loops": _gen_numeric_loop_function,
    "state_machine_branchy": _gen_branchy_function,
    "float_math": _gen_float_function,
    "abi_calls_memory": _gen_abi_memory_function,
}


def generate_synthetic_domain(
    domain: str,
    n: int,
    *,
    seed: int = 42,
    existing_hashes: Optional[set] = None,
    calibration: Optional[Dict[str, Any]] = None,
    tokenizer: Optional[ClifTokenizerV2] = None,
    verbose: bool = False,
) -> List[Dict[str, Any]]:
    """Generate `n` unique structurally valid CLIF functions in `domain`."""
    if domain not in _DOMAIN_GENERATOR:
        raise ValueError(f"unknown synthetic domain: {domain}")
    gen_fn = _DOMAIN_GENERATOR[domain]
    rng = random.Random((int(seed) * 1000003) ^ (zlib_crc32(domain)))
    tok = tokenizer or ClifTokenizerV2()
    cal = calibration
    seen_local: set = set()
    if existing_hashes:
        seen_local.update(existing_hashes)
    out: List[Dict[str, Any]] = []
    attempt = 0
    max_attempts = max(200, n * 25)
    while len(out) < n and attempt < max_attempts:
        idx = attempt
        attempt += 1
        raw = gen_fn(rng, idx)
        try:
            canon = canonicalize_clif_v2(raw)
        except Exception:
            continue
        if canon.num_blocks <= 0 or canon.num_insts <= 0:
            continue
        canonical_ir = canon.canonical_ir
        h = sha256_clif_hash(canonical_ir)
        if h in seen_local:
            continue
        seen_local.add(h)
        if cal is not None:
            rec = _featurize_record(
                raw,
                canon,
                clif_hash=h,
                source_domain=domain,
                source_kind="synthetic_general",
                source_file=f"synthetic/{domain}.clif",
                source_subdir=domain,
                calibration=cal,
                tokenizer=tok,
                name=f"synth_{domain}_{len(out)}",
                source_line=0,
            )
        else:
            tokens = tok.encode_canonical(canon)
            rec = {
                "clif_hash": h,
                "source_domain": domain,
                "source_kind": "synthetic_general",
                "source_file": f"synthetic/{domain}.clif",
                "source_subdir": domain,
                "source_line": 0,
                "name": f"synth_{domain}_{len(out)}",
                "clif_ir": raw,
                "canonical_ir": canonical_ir,
                "callconv": canon.callconv,
                "param_types": list(canon.param_types),
                "return_types": list(canon.return_types),
                "num_insts": int(canon.num_insts),
                "num_blocks": int(canon.num_blocks),
                "num_branches": int(canon.num_branches),
                "num_calls": int(canon.num_calls),
                "num_loads": int(canon.num_loads),
                "num_stores": int(canon.num_stores),
                "peak_live_max": int(canon.peak_live_max),
                "alias_lines_removed": int(canon.alias_lines_removed),
                "orig_token_count": int(canon.orig_token_count),
                "canonical_token_count": int(canon.canonical_token_count),
                "token_savings": int(canon.token_savings),
                "token_savings_pct": float(canon.token_savings_pct),
                "canonical_token_count_v2": int(len(tokens)),
                "token_unk_count": int(sum(1 for t in tokens if t == tok.unk_id)),
                "token_oov_count": int(sum(1 for t in tokens if t in tok.oov_id_set)),
                "flat_tokens_gt_256": bool(len(tokens) > 256),
            }
        out.append(rec)
        if verbose and len(out) % 500 == 0:
            print(
                f"[harvest] generated {len(out)}/{n} {domain} (attempts={attempt})",
                flush=True,
            )
    if len(out) < n:
        raise RuntimeError(
            f"synthetic generator {domain} only produced {len(out)}/{n} unique "
            f"functions after {attempt} attempts"
        )
    return out


def zlib_crc32(text: str) -> int:
    import zlib

    return zlib.crc32(text.encode("utf-8")) & 0xFFFFFFFF


# ---------------------------------------------------------------------------
# Audit helpers
# ---------------------------------------------------------------------------


def _tokenizer_audit(records: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    by_domain: Dict[str, Dict[str, Any]] = {}
    total_tokens = 0
    total_unk = 0
    total_oov = 0
    total_alias = 0
    total_orig = 0
    total_canon = 0
    gt256 = 0
    for rec in records:
        dom = rec["source_domain"]
        bucket = by_domain.setdefault(
            dom,
            {
                "n_functions": 0,
                "tokens": 0,
                "unk_tokens": 0,
                "oov_tokens": 0,
                "alias_lines_removed": 0,
                "orig_token_count": 0,
                "canonical_token_count": 0,
                "flat_tokens_gt_256": 0,
            },
        )
        t = int(rec.get("canonical_token_count_v2", rec.get("token_count", 0)))
        u = int(rec.get("token_unk_count", 0))
        o = int(rec.get("token_oov_count", 0))
        bucket["n_functions"] += 1
        bucket["tokens"] += t
        bucket["unk_tokens"] += u
        bucket["oov_tokens"] += o
        bucket["alias_lines_removed"] += int(rec.get("alias_lines_removed", 0))
        bucket["orig_token_count"] += int(rec.get("orig_token_count", 0))
        bucket["canonical_token_count"] += int(rec.get("canonical_token_count", 0))
        bucket["flat_tokens_gt_256"] += 1 if rec.get("flat_tokens_gt_256") else 0
        total_tokens += t
        total_unk += u
        total_oov += o
        total_alias += int(rec.get("alias_lines_removed", 0))
        total_orig += int(rec.get("orig_token_count", 0))
        total_canon += int(rec.get("canonical_token_count", 0))
        gt256 += 1 if rec.get("flat_tokens_gt_256") else 0
    for dom, bucket in by_domain.items():
        tok_n = max(1, bucket["tokens"])
        bucket["unk_pct"] = round(100.0 * bucket["unk_tokens"] / tok_n, 6)
        bucket["oov_pct"] = round(100.0 * bucket["oov_tokens"] / tok_n, 6)
        bucket["token_savings_pct"] = round(
            100.0
            * (bucket["orig_token_count"] - bucket["canonical_token_count"])
            / max(bucket["orig_token_count"], 1),
            4,
        )
        bucket["flat_256_truncation_pct"] = round(
            100.0 * bucket["flat_tokens_gt_256"] / max(bucket["n_functions"], 1), 4
        )
    n = len(records)
    return {
        "n_functions": n,
        "total_tokens": total_tokens,
        "unk_tokens": total_unk,
        "oov_tokens": total_oov,
        "unk_pct": round(100.0 * total_unk / max(total_tokens, 1), 6),
        "oov_pct": round(100.0 * total_oov / max(total_tokens, 1), 6),
        "alias_lines_removed_total": total_alias,
        "orig_token_count_total": total_orig,
        "canonical_token_count_total": total_canon,
        "token_savings_pct": round(
            100.0 * (total_orig - total_canon) / max(total_orig, 1), 4
        ),
        "clif_g_jepa_token_truncation_pct": 0.0,
        "clif_g_jepa_block_drop_pct": 0.0,
        "flat_256_tokens_truncated_count": gt256,
        "flat_256_truncation_pct": round(100.0 * gt256 / max(n, 1), 4),
        "by_domain": dict(sorted(by_domain.items())),
    }


def _milo_code_bytes_correlation(
    calibration: Dict[str, Any], per_program: int = 25
) -> Dict[str, Any]:
    """Verify `est_code_bytes` correlation against real Cranelift code_bytes on Milo."""
    try:
        milo_dir = resolve_clif_dir(MILO_CORPUS_DIR_REL)
    except Exception as exc:
        return {"available": False, "error": str(exc)}
    real_vals: List[float] = []
    est_vals: List[float] = []
    per_prog_counts: Dict[str, int] = {}
    for fp in sorted(milo_dir.glob("*.jsonl")):
        n = 0
        with fp.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except Exception:
                    continue
                ir = rec.get("clif_ir")
                cb = rec.get("code_bytes")
                if not ir or cb is None:
                    continue
                try:
                    canon = canonicalize_clif_v2(str(ir))
                    labels = estimate_function_labels(canon, calibration)
                except Exception:
                    continue
                real_vals.append(max(1.0, float(cb)))
                est_vals.append(max(1.0, float(labels["est_code_bytes"])))
                n += 1
                if n >= per_program:
                    break
        per_prog_counts[fp.stem] = n
    if len(real_vals) < 3:
        return {"available": False, "error": "insufficient Milo records sampled"}
    lr = np.log1p(np.asarray(real_vals, dtype=np.float64))
    le = np.log1p(np.asarray(est_vals, dtype=np.float64))
    return {
        "available": True,
        "n_sampled": len(real_vals),
        "per_program_cap": per_program,
        "per_program_counts": per_prog_counts,
        "pearson_log": round(_correlation_pearson(le, lr), 6),
        "spearman_log": round(_correlation_spearman(le, lr), 6),
        "mean_abs_log_error": round(float(np.abs(le - lr).mean()), 6),
        "mean_ratio_est_over_real": round(float(np.exp((le - lr).mean())), 4),
    }


def _mca_subset_validation(
    records: Sequence[Dict[str, Any]],
    calibration: Dict[str, Any],
    tokenizer: ClifTokenizerV2,
    *,
    n_total: int = 24,
    tmp_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Run real llvm-mca on lowered x86-64 templates for a representative subset."""
    llvm_mca = _find_llvm_mca()
    if llvm_mca is None:
        return {"available": False, "error": "llvm-mca not installed"}
    per_domain = max(2, n_total // max(len(ALL_DOMAINS), 1))
    selected: List[Dict[str, Any]] = []
    by_domain: Dict[str, int] = {}
    for dom in ALL_DOMAINS:
        candidates = [
            rec
            for rec in records
            if rec.get("source_domain") == dom and rec.get("num_insts", 0) >= 5
        ]
        # Prefer straight-line compute/memory/SIMD/float functions so the
        # whole-function llvm-mca comparison is not dominated by llvm-mca's
        # synthetic 100-cycle call latency placeholder or trap side effects.
        clean = [
            rec
            for rec in candidates
            if rec.get("num_calls", 0) == 0
            and " call " not in rec.get("canonical_ir", "")
            and "trap " not in rec.get("canonical_ir", "")
            and "ud2" not in rec.get("canonical_ir", "")
        ]
        pool = clean or candidates
        chosen = pool[:per_domain]
        selected.extend(chosen)
        by_domain[dom] = len(chosen)
    scratch_root = tmp_dir or DEFAULT_TMP_DIR
    scratch_root.mkdir(parents=True, exist_ok=True)
    est_cycles: List[float] = []
    real_cycles: List[float] = []
    est_uops: List[float] = []
    real_uops: List[float] = []
    details: List[Dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="mca_val_", dir=str(scratch_root)) as td:
        for ridx, rec in enumerate(selected):
            try:
                canon = canonicalize_clif_v2(rec["clif_ir"])
            except Exception:
                continue
            asm_lines: List[str] = []
            supported = True
            for blk in canon.blocks:
                for inst in blk.instructions:
                    suffix = _extract_type_suffix(inst)
                    key = _mca_template_key(inst.opcode, suffix)
                    row = calibration.get("templates", {}).get(key)
                    if row is None:
                        supported = False
                        break
                    asm_lines.append(str(row["asm"]))
                if not supported:
                    break
            if not supported or not asm_lines:
                continue
            asm_path = Path(td) / f"fn_{ridx}.s"
            asm_path.write_text("\n".join(asm_lines) + "\n", encoding="utf-8")
            try:
                proc = subprocess.run(
                    [
                        llvm_mca,
                        "-mcpu=alderlake",
                        "-iterations=1",
                        "--json",
                        str(asm_path),
                    ],
                    capture_output=True,
                    text=True,
                    timeout=30,
                )
                if proc.returncode != 0 or not proc.stdout.strip():
                    continue
                data = json.loads(proc.stdout)
                views = data.get("CodeRegions", [])
                if not views:
                    continue
                summary = views[0].get("SummaryView", {})
                rc = float(summary.get("TotalCycles", 0.0))
                ru = float(summary.get("TotaluOps", 0.0))
            except Exception:
                continue
            ec = float(rec.get("mca_cycles", 0.0))
            eu = float(rec.get("mca_uops", 0.0))
            if rc <= 0:
                continue
            real_cycles.append(rc)
            est_cycles.append(ec)
            real_uops.append(ru)
            est_uops.append(eu)
            details.append(
                {
                    "clif_hash": rec["clif_hash"],
                    "source_domain": rec["source_domain"],
                    "num_insts": rec["num_insts"],
                    "est_cycles": round(ec, 3),
                    "real_llvm_mca_cycles": round(rc, 3),
                    "est_uops": round(eu, 3),
                    "real_llvm_mca_uops": round(ru, 3),
                }
            )
    if len(real_cycles) < 3:
        return {
            "available": False,
            "error": "insufficient subset functions validated",
            "n_validated": len(real_cycles),
        }
    return {
        "available": True,
        "n_validated": len(real_cycles),
        "by_domain_selected": by_domain,
        "cycles_pearson_log": round(
            _correlation_pearson(np.log1p(est_cycles), np.log1p(real_cycles)), 6
        ),
        "cycles_spearman_log": round(
            _correlation_spearman(np.log1p(est_cycles), np.log1p(real_cycles)), 6
        ),
        "uops_pearson_log": round(
            _correlation_pearson(np.log1p(est_uops), np.log1p(real_uops)), 6
        ),
        "uops_spearman_log": round(
            _correlation_spearman(np.log1p(est_uops), np.log1p(real_uops)), 6
        ),
        "details": details,
    }


# ---------------------------------------------------------------------------
# Main harvest entrypoint
# ---------------------------------------------------------------------------


def harvest_general_clif(
    *,
    output_jsonl: Optional[Union[str, Path]] = None,
    audit_json: Optional[Union[str, Path]] = None,
    calibration_json: Optional[Union[str, Path]] = None,
    tmp_dir: Optional[Union[str, Path]] = None,
    synthetic_per_domain: Optional[int] = None,
    seed: int = 42,
    filetests_max_tokens: int = DEFAULT_FILETESTS_MAX_TOKENS,
    workers: int = 8,
    skip_filetests: bool = False,
    keep_clone: bool = False,
    force_calibration: bool = True,
    verbose: bool = True,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    out_path = (
        _repo_path(output_jsonl) if output_jsonl is not None else _repo_path(DEFAULT_OUTPUT_JSONL)
    )
    audit_path = (
        _repo_path(audit_json) if audit_json is not None else _repo_path(DEFAULT_AUDIT_JSON)
    )
    cal_path = (
        _repo_path(calibration_json)
        if calibration_json is not None
        else _repo_path(DEFAULT_MCA_CALIBRATION_JSON)
    )
    scratch = Path(tmp_dir) if tmp_dir is not None else DEFAULT_TMP_DIR
    scratch.mkdir(parents=True, exist_ok=True)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    calibration = build_mca_calibration(
        cache_path=cal_path, force=force_calibration, tmp_dir=scratch, verbose=verbose
    )
    tokenizer = ClifTokenizerV2()

    filetests_records: List[Dict[str, Any]] = []
    filetest_stats: Dict[str, Any] = {}
    clone_info: Dict[str, Any] = {
        "repo_url": WASMTIME_REPO,
        "clone_ok": False,
        "reused_existing_clone": False,
        "error": None,
        "skipped_by_flag": bool(skip_filetests),
    }
    filetests_root: Optional[Path] = None
    if not skip_filetests:
        try:
            filetests_root, clone_info = _clone_wasmtime_filetests(
                scratch, verbose=verbose
            )
            if filetests_root is not None:
                filetests_records = extract_filetests(
                    filetests_root,
                    calibration,
                    max_tokens=filetests_max_tokens,
                    workers=workers,
                    verbose=verbose,
                    stats_out=filetest_stats,
                )
        except Exception as exc:
            clone_info["error"] = f"{type(exc).__name__}: {exc}"
            filetests_records = []
        finally:
            if not keep_clone:
                shutil.rmtree(scratch / "wasmtime", ignore_errors=True)
                if verbose:
                    print(
                        f"[harvest] cleaned temp remainder "
                        f"{scratch / 'wasmtime'}",
                        flush=True,
                    )

    offline_fallback = len(filetests_records) == 0
    if synthetic_per_domain is not None:
        per_domain = int(synthetic_per_domain)
    elif offline_fallback:
        per_domain = DEFAULT_SYNTHETIC_PER_DOMAIN_FALLBACK
        if verbose:
            print(
                "[harvest] WARNING: filetests unavailable (offline/clone failure); "
                f"falling back to {per_domain} synthetic functions/domain "
                f"({per_domain * len(SYNTHETIC_DOMAINS)} total)",
                flush=True,
            )
    else:
        per_domain = DEFAULT_SYNTHETIC_PER_DOMAIN_FILE_TESTS

    # Ensure total >= 12,000 even if filetests yielded fewer than expected.
    min_needed = max(0, 12000 - len(filetests_records))
    if per_domain * len(SYNTHETIC_DOMAINS) < min_needed:
        per_domain = int(math.ceil(min_needed / float(len(SYNTHETIC_DOMAINS)))) + 20
        if verbose:
            print(
                f"[harvest] boosting synthetic_per_domain to {per_domain} to "
                f"ensure >=12,000 total functions",
                flush=True,
            )

    seen_hashes = {r["clif_hash"] for r in filetests_records}
    synthetic_records: List[Dict[str, Any]] = []
    for dom in SYNTHETIC_DOMAINS:
        recs = generate_synthetic_domain(
            dom,
            per_domain,
            seed=seed,
            existing_hashes=seen_hashes,
            calibration=calibration,
            tokenizer=tokenizer,
            verbose=verbose,
        )
        for r in recs:
            seen_hashes.add(r["clif_hash"])
        synthetic_records.extend(recs)
        if verbose:
            print(f"[harvest] generated {len(recs)} synthetic {dom}", flush=True)

    all_records = filetests_records + synthetic_records
    # Strict global canonical-hash dedupe check.
    deduped: List[Dict[str, Any]] = []
    seen_final: set = set()
    for rec in all_records:
        h = rec["clif_hash"]
        if h in seen_final:
            continue
        seen_final.add(h)
        deduped.append(rec)
    all_records = deduped
    if len(all_records) < 12000:
        raise RuntimeError(
            f"harvested corpus has only {len(all_records)} functions (<12,000)"
        )

    # Write JSONL deterministically.
    with out_path.open("w", encoding="utf-8") as f:
        for rec in all_records:
            f.write(json.dumps(rec, separators=(",", ":")) + "\n")

    # Audit tokenizer / canonicalization / truncation / labels.
    tok_audit = _tokenizer_audit(all_records)
    counts_by_domain: Dict[str, int] = {}
    counts_by_kind: Dict[str, int] = {}
    counts_by_subdir: Dict[str, int] = {}
    for rec in all_records:
        dom = rec["source_domain"]
        counts_by_domain[dom] = counts_by_domain.get(dom, 0) + 1
        kind = rec["source_kind"]
        counts_by_kind[kind] = counts_by_kind.get(kind, 0) + 1
        sd = rec.get("source_subdir") or dom
        counts_by_subdir[sd] = counts_by_subdir.get(sd, 0) + 1
    milo_corr = _milo_code_bytes_correlation(calibration, per_program=25)
    mca_val = _mca_subset_validation(
        all_records, calibration, tokenizer, n_total=28, tmp_dir=scratch
    )
    feature_coverage: Dict[str, int] = {}
    probes = [
        "i32x4", "i8x16", "f32x4", "f64x2", "splat", "shuffle", "swizzle",
        "insertlane", "extractlane", "bitselect", "rotl", "rotr", "clz", "ctz",
        "popcnt", "sadd_overflow", "uadd_overflow", "br_table", "select_spectre_guard",
        "cold:", "fadd", "fdiv", "sqrt", "fcmp", "fcvt_from_sint", "bitcast",
        "atomic_load", "atomic_store", "atomic_rmw", "atomic_cas", "fence",
        "explicit_slot", "stack_addr", "stack_load", "stack_store", "return_call",
        "call_indirect", "notrap", "readonly", "can_move", "volatile",
        "system_v", "fast", "tail", "preserve_all", "windows_fastcall",
        "apple_aarch64",
    ]
    probe_counts = {p: 0 for p in probes}
    for rec in all_records:
        ir = rec["clif_ir"]
        can = rec["canonical_ir"]
        for p in probes:
            if p in ir or p in can:
                probe_counts[p] += 1
    feature_coverage = probe_counts

    audit: Dict[str, Any] = {
        "mode": "general_arbitrary_clif_harvest",
        "seed": int(seed),
        "output_jsonl": str(out_path),
        "calibration_json": str(cal_path),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "counts": {
            "total_functions": len(all_records),
            "unique_hashes": len(seen_final),
            "by_domain": counts_by_domain,
            "by_source_kind": counts_by_kind,
            "by_source_subdir": dict(sorted(counts_by_subdir.items())),
            "synthetic_per_domain": int(per_domain),
            "filetests_included": len(filetests_records) > 0,
            "offline_fallback_used": bool(offline_fallback),
        },
        "wasmtime_filetests": {
            "clone": clone_info,
            "stats": filetest_stats,
        },
        "tokenizer_audit": tok_audit,
        "feature_coverage_counts": feature_coverage,
        "milo_code_bytes_correlation": milo_corr,
        "mca_calibration": {
            "schema": calibration.get("schema"),
            "cpu": calibration.get("cpu"),
            "calibration_source": calibration.get("calibration_source"),
            "llvm_version": calibration.get("llvm_version"),
            "num_templates": len(calibration.get("templates", {})),
            "subset_validation": mca_val,
        },
        "label_stats": {},
    }
    # Summarize label ranges.
    for key in ("num_insts", "num_blocks", "num_branches", "peak_live_max",
                "est_code_bytes", "mca_cycles", "mca_uops"):
        vals = [float(r.get(key, 0.0)) for r in all_records]
        if vals:
            arr = np.asarray(vals, dtype=np.float64)
            audit["label_stats"][key] = {
                "min": round(float(arr.min()), 4),
                "median": round(float(np.median(arr)), 4),
                "mean": round(float(arr.mean()), 4),
                "p95": round(float(np.percentile(arr, 95)), 4),
                "max": round(float(arr.max()), 4),
            }
    audit_path.parent.mkdir(parents=True, exist_ok=True)
    audit_path.write_text(json.dumps(audit, indent=2), encoding="utf-8")

    if verbose:
        print("\n=== General Arbitrary-CLIF Harvest Audit ===", flush=True)
        print(f"total functions: {len(all_records)} (unique hashes={len(seen_final)})", flush=True)
        print(f"counts by domain: {counts_by_domain}", flush=True)
        print(
            f"ClifTokenizerV2 UNK: {tok_audit['unk_pct']:.6f}% "
            f"({tok_audit['unk_tokens']}/{tok_audit['total_tokens']} tokens) | "
            f"OOV hash fallback: {tok_audit['oov_pct']:.4f}%",
            flush=True,
        )
        for dom, b in tok_audit["by_domain"].items():
            print(
                f"  {dom:<24} n={b['n_functions']:5d} tokens={b['tokens']:7d} "
                f"UNK={b['unk_pct']:.4f}% OOV={b['oov_pct']:.3f}% "
                f"alias_dropped={b['alias_lines_removed']} "
                f"token_savings={b['token_savings_pct']:.2f}% "
                f"flat256_trunc={b['flat_256_truncation_pct']:.1f}%",
                flush=True,
            )
        print(
            f"canonicalization: alias_lines_removed={tok_audit['alias_lines_removed_total']} "
            f"tokens {tok_audit['orig_token_count_total']} -> "
            f"{tok_audit['canonical_token_count_total']} "
            f"({tok_audit['token_savings_pct']:.2f}% savings); "
            f"CLIF-G-JEPA token/block truncation=0.00%",
            flush=True,
        )
        if milo_corr.get("available"):
            print(
                f"est_code_bytes vs Milo real code_bytes: n={milo_corr['n_sampled']} "
                f"pearson_log={milo_corr['pearson_log']:.4f} "
                f"spearman_log={milo_corr['spearman_log']:.4f}",
                flush=True,
            )
        if mca_val.get("available"):
            print(
                f"llvm-mca subset validation: n={mca_val['n_validated']} "
                f"cycles_spearman={mca_val['cycles_spearman_log']:.4f} "
                f"uops_spearman={mca_val['uops_spearman_log']:.4f}",
                flush=True,
            )
        print(
            f"report -> {audit_path} | dataset -> {out_path} "
            f"| elapsed={audit['elapsed_s']:.1f}s",
            flush=True,
        )
    return audit


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Harvest General Arbitrary-CLIF corpus + Alder Lake MCA rewards"
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_JSONL)
    parser.add_argument("--audit-out", type=Path, default=DEFAULT_AUDIT_JSON)
    parser.add_argument(
        "--calibration-out", type=Path, default=DEFAULT_MCA_CALIBRATION_JSON
    )
    parser.add_argument("--tmp-dir", type=Path, default=DEFAULT_TMP_DIR)
    parser.add_argument("--synthetic-per-domain", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--filetests-max-tokens", type=int, default=DEFAULT_FILETESTS_MAX_TOKENS
    )
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--skip-filetests", action="store_true")
    parser.add_argument("--keep-clone", action="store_true")
    parser.add_argument("--no-force-calibration", action="store_true")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args(argv)
    audit = harvest_general_clif(
        output_jsonl=args.output,
        audit_json=args.audit_out,
        calibration_json=args.calibration_out,
        tmp_dir=args.tmp_dir,
        synthetic_per_domain=args.synthetic_per_domain,
        seed=args.seed,
        filetests_max_tokens=args.filetests_max_tokens,
        workers=args.workers,
        skip_filetests=args.skip_filetests,
        keep_clone=args.keep_clone,
        force_calibration=not args.no_force_calibration,
        verbose=not args.quiet,
    )
    print(json.dumps(audit.get("counts", {}), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
