"""Hunt a real multi-source Diverse Arbitrary-CLIF corpus (v56).

Sources combined (all canonicalized with CLIF Canon v2, strictly deduped by
``sha256(canonical_ir)[:16]``, tokenized with ``ClifTokenizerV2``):

  A. Real Rust -> WebAssembly -> Cranelift 0.139 CLIF:
     ``tools/wasm2clif`` translates every defined function of
     ``rust_bench_crate`` compiled to ``wasm32-wasip1`` at opt levels 0/1/2/z.
     Exact x86-64 Cranelift 0.139 ``code_bytes`` are captured when available.
     Functions whose Rust symbol names contain ``crypto``/``compress`` are
     tagged ``rust_wasm_crypto_compress`` as a clean held-out OOD Rust domain.
  B. Existing ``data/general_clif_pilot/general_clif.jsonl`` (19,018 fns:
     Cranelift filetests + 6 synthetic domains).
  C. Four new Cranelift-hard synthetic domains (1,500 each by default):
     ``atomics_concurrency``, ``vector_shuffle_simd``,
     ``switch_brtable_interpreters``, ``struct_field_abi``.

Outputs (gitignored):
  <out-dir>/diverse_clif.jsonl
  <out-dir>/harvest_audit.json

Usage:
  python -m model.harvest_diverse_clif --out-dir data/diverse_clif_v56

Temporary build/wasm scratch lives in ``/storage/tmp/diverse_clif_v56`` and is
always cleaned up in a ``finally`` block.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing
import os
import random
import shutil
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from model.clif_g_jepa import ClifTokenizerV2, canonicalize_clif_v2
from model.clif_superopt import sha256_clif_hash
from model.harvest_general_clif import (
    MAIN_REPO,
    REPO_ROOT,
    _CLIFWriter,
    _featurize_record,
    _rand_tag,
    _tokenizer_audit,
    build_mca_calibration,
    resolve_general_dataset_path,
    resolve_mca_calibration_path,
    zlib_crc32,
)

DEFAULT_OUT_DIR = Path("data/diverse_clif_v56")
DEFAULT_TMP_DIR = Path("/storage/tmp/diverse_clif_v56")
WASM2CLIF_TARGET_DIR = Path("/storage/cargo-target/wasm2clif")
WASM_BENCH_TARGET_DIR = Path("/storage/cargo-target/wasm_bench")
DEFAULT_WASM_OPT_LEVELS = "0,1,2,z"
DEFAULT_SYNTHETIC_PER_DOMAIN = 1500
DEFAULT_MIN_TOTAL = 35000

HARD_SYNTHETIC_DOMAINS: Tuple[str, ...] = (
    "atomics_concurrency",
    "vector_shuffle_simd",
    "switch_brtable_interpreters",
    "struct_field_abi",
)
OPT_LEVEL_DOMAIN = {
    "0": "rust_wasm_o0",
    "1": "rust_wasm_o1",
    "2": "rust_wasm_o2",
    "z": "rust_wasm_oz",
}
OOD_RUST_DOMAIN = "rust_wasm_crypto_compress"
OOD_NAME_TOKENS: Tuple[str, ...] = ("crypto", "compress")


# ---------------------------------------------------------------------------
# Build helpers
# ---------------------------------------------------------------------------


def _run_cargo(cmd: Sequence[str], env: Dict[str, str], cwd: Path, verbose: bool) -> None:
    proc = subprocess.run(
        list(cmd),
        cwd=str(cwd),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"command failed ({proc.returncode}): {' '.join(cmd)}\n{proc.stdout}"
        )
    if verbose and proc.stdout.strip():
        tail = "\n".join(proc.stdout.strip().splitlines()[-3:])
        print(f"[diverse] {tail}", flush=True)


def build_wasm2clif(verbose: bool = True) -> Path:
    tool_dir = REPO_ROOT / "tools" / "wasm2clif"
    manifest = tool_dir / "Cargo.toml"
    if not manifest.exists():
        raise FileNotFoundError(f"missing wasm2clif manifest: {manifest}")
    env = dict(os.environ)
    env["CARGO_TARGET_DIR"] = str(WASM2CLIF_TARGET_DIR)
    lock = tool_dir / "Cargo.lock"
    lock_existed = lock.exists()
    try:
        _run_cargo(
            ["cargo", "build", "--manifest-path", str(manifest), "--release"],
            env,
            REPO_ROOT,
            verbose,
        )
    finally:
        if not lock_existed and lock.exists():
            try:
                lock.unlink()
            except OSError:
                pass
    binary = WASM2CLIF_TARGET_DIR / "release" / "wasm2clif"
    if not binary.exists():
        raise FileNotFoundError(f"wasm2clif binary not found after build: {binary}")
    return binary


def build_rust_bench_wasm(
    opt_level: str, out_wasm: Path, verbose: bool = True
) -> Path:
    crate_dir = REPO_ROOT / "tools" / "wasm2clif" / "rust_bench_crate"
    manifest = crate_dir / "Cargo.toml"
    if not manifest.exists():
        raise FileNotFoundError(f"missing rust_bench_crate manifest: {manifest}")
    env = dict(os.environ)
    env["CARGO_TARGET_DIR"] = str(WASM_BENCH_TARGET_DIR)
    env["RUSTFLAGS"] = f"-C opt-level={opt_level}"
    lock = crate_dir / "Cargo.lock"
    lock_existed = lock.exists()
    try:
        _run_cargo(
            [
                "cargo",
                "build",
                "--manifest-path",
                str(manifest),
                "--release",
                "--target",
                "wasm32-wasip1",
            ],
            env,
            REPO_ROOT,
            verbose,
        )
    finally:
        if not lock_existed and lock.exists():
            try:
                lock.unlink()
            except OSError:
                pass
    built = WASM_BENCH_TARGET_DIR / "wasm32-wasip1" / "release" / "rust_bench_crate.wasm"
    if not built.exists():
        raise FileNotFoundError(f"built wasm missing: {built}")
    out_wasm.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(built, out_wasm)
    return out_wasm


def run_wasm2clif(
    binary: Path,
    wasm_path: Path,
    out_jsonl: Path,
    *,
    domain: str,
    opt_tag: str,
    compile_x86: bool = True,
    verbose: bool = True,
) -> List[Dict[str, Any]]:
    cmd = [
        str(binary),
        "--out",
        str(out_jsonl),
        "--domain",
        domain,
        "--opt-level",
        opt_tag,
    ]
    if compile_x86:
        cmd.append("--compile-x86")
    cmd.append(str(wasm_path))
    proc = subprocess.run(
        cmd,
        cwd=str(REPO_ROOT),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"wasm2clif failed ({proc.returncode}): {' '.join(cmd)}\n"
            f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
        )
    if verbose and proc.stderr.strip():
        for line in proc.stderr.strip().splitlines()[-3:]:
            print(f"[diverse] {line}", flush=True)
    records: List[Dict[str, Any]] = []
    with out_jsonl.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            records.append(json.loads(line))
    return records


# ---------------------------------------------------------------------------
# Four new Cranelift-hard synthetic domains
# ---------------------------------------------------------------------------


def _gen_atomics_function(rng: random.Random, idx: int) -> str:
    name = f"synth_atomics_{idx}"
    style = rng.random()
    int_ty = rng.choice(["i64", "i64", "i32"])
    addr_ty = rng.choice(["i64", "i32"])
    ptr_ty = rng.choice(["i64", "i32"])
    params = [addr_ty, int_ty, int_ty]
    returns = [int_ty]
    callconv = rng.choice(["system_v", "fast"])
    w = _CLIFWriter(name, params, returns, callconv=callconv)
    v = w.add_block("block0", params)
    addr, val, cnt = v
    tag = _rand_tag(rng, 31 if int_ty == "i32" else 63)
    v_tag = w.emit(f"iconst.{int_ty} {tag}")
    v_val = w.emit(f"iadd.{int_ty} {val}, {v_tag}")
    acc = v_val
    rmw_ops = ["add", "sub", "and", "or", "xor", "xchg", "umin", "umax", "smin", "smax"]
    if style < 0.45:
        for _ in range(rng.randint(6, 16)):
            choice = rng.randrange(12)
            if choice in (0, 1):
                ld = w.emit(f"atomic_load.{int_ty} {addr}")
                acc = w.emit(f"iadd.{int_ty} {acc}, {ld}")
            elif choice == 2:
                w.emit(f"atomic_store.{int_ty} {acc}, {addr}", results=0)
            elif choice == 3:
                ld32 = w.emit(f"atomic_load.i32 {addr}")
                vc = w.emit(f"iconst.{int_ty} {_rand_tag(rng, 14)}")
                acc = w.emit(f"bxor.{int_ty} {acc}, {vc}")
                _ = ld32
            elif choice == 4:
                w.emit(f"fence", results=0)
            elif choice in (5, 6, 7):
                op = rng.choice(rmw_ops)
                rmw = w.emit(f"atomic_rmw.{int_ty} {op} {addr}, {v_val}")
                acc = w.emit(f"bxor.{int_ty} {acc}, {rmw}")
            elif choice == 8:
                cas = w.emit(f"atomic_cas.{int_ty} {addr}, {v_val}, {acc}")
                acc = w.emit(f"iadd.{int_ty} {acc}, {cas}")
            elif choice == 9:
                w.emit(f"atomic_store.i32 {cnt}, {addr}", results=0)
            elif choice == 10:
                sub = w.emit(f"isub.{int_ty} {acc}, {val}")
                acc = w.emit(f"imul.{int_ty} {sub}, {v_tag}")
            else:
                cond = w.emit(
                    f"icmp {rng.choice(['eq', 'ne', 'slt', 'ugt'])} {acc}, {v_val}"
                )
                acc = w.emit(f"select {cond}, {acc}, {val}")
        w.line(f"return {acc}")
        return w.render()

    # Concurrent-style CAS retry loop with block params + fence.
    w = _CLIFWriter(name, params, returns, callconv=callconv)
    v = w.add_block("block0", params)
    addr, val, cnt = v
    tag = _rand_tag(rng, 31 if int_ty == "i32" else 63)
    v_tag = w.emit(f"iconst.{int_ty} {tag}")
    v_one = w.emit(f"iconst.{int_ty} 1")
    v_zero = w.emit(f"iconst.{int_ty} 0")
    v_rounds = w.emit(f"iconst.{int_ty} {rng.randint(4, 12)}")
    w.line(f"jump block1({val}, {v_rounds})")
    h = w.add_block("block1", [int_ty, int_ty])
    cur, rem = h
    v_val2 = w.emit(f"iadd.{int_ty} {cur}, {v_tag}")
    old = w.emit(f"atomic_rmw.{int_ty} {rng.choice(rmw_ops)} {addr}, {v_val2}")
    cas_new = w.emit(f"iadd.{int_ty} {cur}, {v_one}")
    if rng.random() < 0.5:
        _ = w.emit(f"atomic_cas.{int_ty} {addr}, {old}, {cas_new}")
    else:
        _ = w.emit(f"atomic_load.{int_ty} {addr}")
    w.emit(f"fence", results=0)
    v_next = w.emit(f"isub.{int_ty} {rem}, {v_one}")
    v_cond = w.emit(f"icmp sgt {v_next}, {v_zero}")
    w.line(f"brif {v_cond}, block1({cas_new}, {v_next}), block2({old})")
    e = w.add_block("block2", [int_ty])
    v_mix = w.emit(f"bxor.{int_ty} {e[0]}, {cas_new}")
    if rng.random() < 0.5:
        v_mix = w.emit(f"atomic_load.i32 {addr}")
        v_mix = w.emit(f"uextend.{int_ty} {v_mix}")
    w.line(f"return {v_mix}")
    return w.render()


def _gen_vector_shuffle_function(rng: random.Random, idx: int) -> str:
    name = f"synth_vec_perm_{idx}"
    params = ["i8x16", "i8x16", "i32x4", "i32x4", "f32x4", "f32x4", "i32"]
    returns = ["i8x16", "i32x4", "f32x4"]
    callconv = rng.choice(["system_v", "fast"])
    w = _CLIFWriter(name, params, returns, callconv=callconv)
    v = w.add_block("block0", params)
    va, vb, vi0, vi1, vf0, vf1, lane_in = v
    mask = ", ".join(str(rng.randrange(32)) for _ in range(16))
    va = w.emit(f"shuffle {va}, {vb}, [{mask}]")
    vi0 = w.emit(f"iadd.i32x4 {vi0}, {vi1}")
    vf0 = w.emit(f"fadd.f32x4 {vf0}, {vf1}")
    va = w.emit(f"swizzle {va}, {vb}")
    nops = rng.randint(8, 20)
    for _ in range(nops):
        choice = rng.randrange(16)
        if choice == 0:
            m2 = ", ".join(str(rng.randrange(32)) for _ in range(16))
            va = w.emit(f"shuffle {va}, {vb}, [{m2}]")
        elif choice == 1:
            va = w.emit(f"swizzle {va}, {vb}")
        elif choice == 2:
            vc = w.emit(f"vconst.i8x16 0x{rng.getrandbits(128):032x}")
            va = w.emit(f"bitselect {vc}, {va}, {vb}")
        elif choice == 3:
            lane = rng.randrange(4)
            sc = w.emit(f"extractlane.i32x4 {vi0}, {lane}")
            lane2 = rng.randrange(4)
            vi0 = w.emit(f"insertlane.i32x4 {vi0}, {sc}, {lane2}")
        elif choice == 4:
            lane = rng.randrange(16)
            vc = w.emit(f"iconst.i8 {_rand_tag(rng, 7)}")
            va = w.emit(f"insertlane.i8x16 {va}, {vc}, {lane}")
        elif choice == 5:
            lane = rng.randrange(4)
            vf = w.emit(f"extractlane.f32x4 {vf0}, {lane}")
            lane2 = rng.randrange(4)
            vf0 = w.emit(f"insertlane.f32x4 {vf0}, {vf}, {lane2}")
        elif choice == 6:
            vi0 = w.emit(f"iadd.i32x4 {vi0}, {vi1}")
        elif choice == 7:
            vi0 = w.emit(f"isub.i32x4 {vi0}, {vi1}")
        elif choice == 8:
            vi0 = w.emit(f"imul.i32x4 {vi0}, {vi1}")
        elif choice == 9:
            vsh = w.emit(f"iconst.i32x4 {rng.randrange(1, 16)}")
            vi0 = w.emit(f"rotl.i32x4 {vi0}, {vsh}")
        elif choice == 10:
            vsh = w.emit(f"iconst.i32x4 {rng.randrange(1, 16)}")
            vi0 = w.emit(f"ishl.i32x4 {vi0}, {vsh}")
        elif choice == 11:
            vi0 = w.emit(f"bxor.i32x4 {vi0}, {vi1}")
        elif choice == 12:
            va = w.emit(f"bxor.i8x16 {va}, {vb}")
        elif choice == 13:
            vf0 = w.emit(f"fmul.f32x4 {vf0}, {vf1}")
        elif choice == 14:
            vf0 = w.emit(f"fsub.f32x4 {vf0}, {vf1}")
        else:
            vc = w.emit(f"splat.i8x16 {w.emit(f'iconst.i8 {rng.randrange(-120, 120)}')}")
            va = w.emit(f"band.i8x16 {va}, {vc}")
    if rng.random() < 0.35:
        # Lane-shuffle loop with block params.
        w.line(f"jump block1({va}, {vi0}, {vf0})")
        h = w.add_block("block1", ["i8x16", "i32x4", "f32x4"])
        vha, vhi, vhf = h
        cond = w.emit(f"icmp eq {lane_in}, {lane_in}")
        vhi2 = w.emit(f"iadd.i32x4 {vhi}, {vi1}")
        vhf2 = w.emit(f"fmul.f32x4 {vhf}, {vf1}")
        vha2 = w.emit(f"swizzle {vha}, {vb}")
        w.line(
            f"brif {cond}, block2({vha2}, {vhi2}, {vhf2}), "
            f"block2({vha}, {vhi}, {vhf})"
        )
        e = w.add_block("block2", ["i8x16", "i32x4", "f32x4"])
        w.line(f"return {e[0]}, {e[1]}, {e[2]}")
    else:
        w.line(f"return {va}, {vi0}, {vf0}")
    return w.render()


def _gen_switch_brtable_function(rng: random.Random, idx: int) -> str:
    name = f"synth_switch_{idx}"
    callconv = rng.choice(["system_v", "fast", "tail"])
    n_cases = rng.choice([4, 8, 12, 16])
    params = ["i32", "i64", "i32"]
    returns = ["i64"]
    w = _CLIFWriter(name, params, returns, callconv=callconv)
    v = w.add_block("block0", params)
    sel, x, y = v
    tag = _rand_tag(rng, 44)
    v_mask = w.emit(f"iconst.i32 {n_cases - 1}")
    v_idx = w.emit(f"band.i32 {sel}, {v_mask}")
    v_tag = w.emit(f"iconst.i64 {tag}")
    v_x = w.emit(f"iadd.i64 {x}, {v_tag}")
    default_label = f"block{n_cases + 1}"
    case_entries = ", ".join(f"block{i + 1}({v_x})" for i in range(n_cases))
    w.line(f"br_table {v_idx}, {default_label}({v_x}), [{case_entries}]")
    ops = ["iadd", "isub", "imul", "bxor", "band", "bor", "rotl", "rotr"]
    for i in range(n_cases):
        b = w.add_block(f"block{i + 1}", ["i64"])
        vv = b[0]
        c1 = w.emit(f"iconst.i64 {_rand_tag(rng, 34)}")
        op = rng.choice(ops)
        if op in ("rotl", "rotr"):
            vv2 = w.emit(f"{op}.i64 {vv}, {c1}")
        else:
            vv2 = w.emit(f"{op}.i64 {vv}, {c1}")
        if i % 3 == 0:
            cond = w.emit(f"icmp eq {y}, {w.emit(f'iconst.i32 {i}')}")
            w.line(f"brif {cond}, block{n_cases + 3}({vv2}), block{n_cases + 2}({vv2})")
        else:
            w.line(f"jump block{n_cases + 2}({vv2})")
    bd = w.add_block(default_label, ["i64"], cold=True)
    vd = w.emit(f"bxor.i64 {bd[0]}, {w.emit(f'iconst.i64 {_rand_tag(rng, 33)}')}")
    vd = w.emit(f"iadd.i64 {vd}, {v_tag}")
    w.line(f"jump block{n_cases + 2}({vd})")
    m = w.add_block(f"block{n_cases + 2}", ["i64"])
    if rng.random() < 0.5:
        # Interpreter-style second dispatch inside same function.
        v_op = w.emit(f"iconst.i32 {rng.choice([1, 2, 3])}")
        w.line(f"br_table {v_op}, block{n_cases + 4}({m[0]}), [block{n_cases + 3}({m[0]}), block{n_cases + 4}({m[0]})]")
        e1 = w.add_block(f"block{n_cases + 3}", ["i64"])
        v1 = w.emit(f"iadd.i64 {e1[0]}, {v_tag}")
        w.line(f"return {v1}")
        e2 = w.add_block(f"block{n_cases + 4}", ["i64"])
        v2 = w.emit(f"bxor.i64 {e2[0]}, {v_tag}")
        w.line(f"return {v2}")
    else:
        b3 = w.add_block(f"block{n_cases + 3}", ["i64"], cold=True)
        v_o = w.emit(f"iadd.i64 {b3[0]}, {v_tag}")
        w.line(f"jump block{n_cases + 4}({v_o})")
        e2 = w.add_block(f"block{n_cases + 4}", ["i64"])
        v2 = w.emit(f"imul.i64 {e2[0]}, {w.emit(f'iconst.i64 {_rand_tag(rng, 24)}')}")
        w.line(f"return {v2}")
    return w.render()


def _gen_struct_field_abi_function(rng: random.Random, idx: int) -> str:
    name = f"synth_struct_abi_{idx}"
    callconv = rng.choice(
        ["system_v", "fast", "preserve_all", "windows_fastcall", "tail"]
    )
    callee_cc = rng.choice(["system_v", "fast"])
    slot_size = rng.choice([32, 48, 64, 96])
    params = ["i64", "i64", "i64", "i32", "i64"]
    returns = ["i64"]
    fn_id = rng.randrange(1000, 999999)
    preamble = [
        f"ss0 = explicit_slot {slot_size}",
        f"ss1 = explicit_slot {rng.choice([16, 32])}",
        f"sig0 = (i64, i64) -> i64 {callee_cc}",
        f"sig1 = (i64, i32) -> i64 {callee_cc}",
        f"gv0 = symbol userextname0",
        f"fn0 = colocated u0:{fn_id} sig0",
        f"fn1 = colocated u0:{fn_id + 1} sig1",
    ]
    w = _CLIFWriter(name, params, returns, callconv=callconv, preamble=preamble)
    v = w.add_block("block0", params)
    base_ptr, a, b, c, extra = v
    tag = _rand_tag(rng, 45)
    v_tag = w.emit(f"iconst.i64 {tag}")
    v_s0 = w.emit(f"stack_addr.i64 ss0")
    v_s1 = w.emit(f"stack_addr.i64 ss1")
    v_cur = w.emit(f"iadd.i64 {a}, {v_tag}")
    v_off = w.emit(f"iconst.i64 {rng.choice([0, 8, 16, 24])}")
    v_field = w.emit(f"iadd.i64 {v_s0}, {v_off}")
    w.emit(f"store.i64 notrap aligned {v_cur}, {v_field}+8", results=0)
    w.emit(f"store.i32 notrap aligned {c}, {v_field}+16", results=0)
    w.emit(f"store.i64 notrap aligned {b}, {v_s1}+8", results=0)
    v_f8 = w.emit(f"load.i64 notrap aligned readonly can_move {v_field}+8")
    v_f32 = w.emit(f"load.i32 notrap aligned readonly {v_field}+16")
    v_f8_2 = w.emit(f"load.i64 notrap aligned {v_s1}+8")
    acc = w.emit(f"iadd.i64 {v_f8}, {v_f8_2}")
    acc = w.emit(f"iadd.i64 {acc}, {v_cur}")
    nops = rng.randint(7, 16)
    for _ in range(nops):
        choice = rng.randrange(14)
        if choice == 0:
            nf = w.emit(f"iadd.i64 {v_field}, {w.emit(f'iconst.i64 {rng.choice([8, 16, 24])}')}")
            v_ld = w.emit(f"load.i64 notrap aligned {nf}+8")
            acc = w.emit(f"bxor.i64 {acc}, {v_ld}")
        elif choice == 1:
            w.emit(f"store.i32 notrap aligned {v_f32}, {v_field}+{rng.choice([4, 12, 20])}", results=0)
            acc = w.emit(f"iadd.i64 {acc}, {b}")
        elif choice == 2:
            v_call = w.emit(f"call fn0({acc}, {b})")
            acc = w.emit(f"iadd.i64 {acc}, {v_call}")
        elif choice == 3:
            v_call = w.emit(f"call fn1({acc}, {v_f32})")
            acc = w.emit(f"bxor.i64 {acc}, {v_call}")
        elif choice == 4:
            v_sz = w.emit(f"iadd.i64 {v_s0}, {w.emit(f'iconst.i64 {rng.choice([32, 40, 48])}')}")
            w.emit(f"store.i64 notrap aligned {acc}, {v_sz}", results=0)
            v_ld = w.emit(f"load.i64 notrap aligned {v_sz}")
            acc = w.emit(f"iadd.i64 {acc}, {v_ld}")
        elif choice == 5:
            fptr = w.emit(f"iadd.i64 {base_ptr}, {v_tag}")
            v_call = w.emit(f"call_indirect sig0, {fptr}({acc}, {extra})")
            acc = w.emit(f"iadd.i64 {acc}, {v_call}")
        elif choice == 6:
            w.emit(f"istore8.i32 notrap aligned {c}, {v_field}+24", results=0)
            v_ld = w.emit(f"uload8.i64 notrap aligned {base_ptr}")
            acc = w.emit(f"iadd.i64 {acc}, {v_ld}")
        elif choice == 7:
            v_ld = w.emit(f"sload16.i32 notrap aligned {base_ptr}")
            acc = w.emit(f"iadd.i64 {acc}, {w.emit(f'uextend.i64 {v_ld}')}")
        elif choice == 8:
            v_fptr = w.emit(f"func_addr.i64 fn0")
            acc = w.emit(f"iadd.i64 {acc}, {v_fptr}")
        elif choice == 9:
            v_cur = w.emit(f"imul.i64 {v_cur}, {v_tag}")
            acc = w.emit(f"iadd.i64 {acc}, {v_cur}")
        elif choice == 10:
            cond = w.emit(f"icmp {rng.choice(['eq', 'ne', 'slt', 'ugt'])} {c}, {v_f32}")
            acc = w.emit(f"select {cond}, {acc}, {b}")
        elif choice == 11:
            acc = w.emit(f"rotl.i64 {acc}, {w.emit(f'iconst.i64 {rng.randrange(1, 16)}')}")
        elif choice == 12:
            v_at = w.emit(f"atomic_load.i64 {v_field}")
            acc = w.emit(f"iadd.i64 {acc}, {v_at}")
        else:
            v_ld = w.emit(f"load.i64 notrap aligned readonly {v_s1}+8")
            acc = w.emit(f"iadd.i64 {acc}, {v_ld}")
    if rng.random() < 0.30 and callconv == "tail":
        w.line(f"return_call fn0({acc}, {b})")
    elif rng.random() < 0.25:
        cond = w.emit(f"icmp eq {c}, {v_f32}")
        w.line(f"brif {cond}, block1({acc}), block2({acc})")
        b1 = w.add_block("block1", ["i64"])
        v1 = w.emit(f"iadd.i64 {b1[0]}, {tag}")
        w.line(f"jump block2({v1})")
        b2 = w.add_block("block2", ["i64"])
        w.line(f"return {b2[0]}")
    else:
        w.line(f"return {acc}")
    return w.render()


_HARD_DOMAIN_GENERATOR = {
    "atomics_concurrency": _gen_atomics_function,
    "vector_shuffle_simd": _gen_vector_shuffle_function,
    "switch_brtable_interpreters": _gen_switch_brtable_function,
    "struct_field_abi": _gen_struct_field_abi_function,
}


# ---------------------------------------------------------------------------
# Parallel featurization worker
# ---------------------------------------------------------------------------

_WORKER_TOK: Optional[ClifTokenizerV2] = None
_WORKER_CAL: Optional[Dict[str, Any]] = None


def _worker_init(calibration: Dict[str, Any]) -> None:
    global _WORKER_TOK, _WORKER_CAL
    _WORKER_TOK = ClifTokenizerV2()
    _WORKER_CAL = calibration


def _worker_featurize(item: Tuple[str, Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    raw_ir, meta = item
    try:
        canon = canonicalize_clif_v2(raw_ir)
        if canon.num_blocks <= 0 or canon.num_insts <= 0:
            return None
        h = sha256_clif_hash(canon.canonical_ir)
        tok = _WORKER_TOK or ClifTokenizerV2()
        cal = _WORKER_CAL or {}
        rec = _featurize_record(
            raw_ir,
            canon,
            clif_hash=h,
            source_domain=meta["source_domain"],
            source_kind=meta["source_kind"],
            source_file=meta.get("source_file", ""),
            source_subdir=meta.get("source_subdir", meta["source_domain"]),
            calibration=cal,
            tokenizer=tok,
            name=meta.get("name", ""),
            source_line=meta.get("source_line", 0),
        )
        rec.update(meta.get("extra", {}))
        return rec
    except Exception:
        return None


def _featurize_items(
    items: List[Tuple[str, Dict[str, Any]]],
    calibration: Dict[str, Any],
    workers: int,
    verbose: bool,
) -> List[Optional[Dict[str, Any]]]:
    if not items:
        return []
    if workers > 1 and len(items) > 128:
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
                return list(ex.map(_worker_featurize, items, chunksize=64))
        except Exception as exc:
            if verbose:
                print(
                    f"[diverse] ProcessPool featurize failed ({exc}); sequential fallback",
                    flush=True,
                )
    _worker_init(calibration)
    return [_worker_featurize(it) for it in items]


def _retag_wasm_domain(base_domain: str, name: str) -> str:
    low = name.lower()
    if any(tok in low for tok in OOD_NAME_TOKENS):
        return OOD_RUST_DOMAIN
    return base_domain


# ---------------------------------------------------------------------------
# Main harvest
# ---------------------------------------------------------------------------


def _record_label_stats(records: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    stats: Dict[str, Any] = {}
    for key in (
        "num_insts",
        "num_blocks",
        "num_branches",
        "peak_live_max",
        "est_code_bytes",
        "mca_cycles",
        "mca_uops",
    ):
        vals = [float(r.get(key, 0.0)) for r in records if r.get(key) is not None]
        if vals:
            arr = np.asarray(vals, dtype=np.float64)
            stats[key] = {
                "min": round(float(arr.min()), 4),
                "median": round(float(np.median(arr)), 4),
                "mean": round(float(arr.mean()), 4),
                "p95": round(float(np.percentile(arr, 95)), 4),
                "max": round(float(arr.max()), 4),
            }
    return stats


def harvest_diverse_clif(
    *,
    out_dir: Optional[Union[str, Path]] = None,
    tmp_dir: Optional[Union[str, Path]] = None,
    general_jsonl: Optional[Union[str, Path]] = None,
    calibration_json: Optional[Union[str, Path]] = None,
    wasm_opt_levels: Sequence[str] = ("0", "1", "2", "z"),
    synthetic_per_domain: int = DEFAULT_SYNTHETIC_PER_DOMAIN,
    max_wasm_functions: Optional[int] = None,
    seed: int = 42,
    workers: int = 8,
    min_total: int = DEFAULT_MIN_TOTAL,
    compile_x86: bool = True,
    verbose: bool = True,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    out_root = Path(out_dir) if out_dir is not None else DEFAULT_OUT_DIR
    if not out_root.is_absolute():
        # Worktree-local by default (unless caller passes absolute).
        out_root = REPO_ROOT / out_root
    out_jsonl = out_root / "diverse_clif.jsonl"
    out_audit = out_root / "harvest_audit.json"
    scratch = Path(tmp_dir) if tmp_dir is not None else DEFAULT_TMP_DIR
    if scratch.exists():
        shutil.rmtree(scratch, ignore_errors=True)
    scratch.mkdir(parents=True, exist_ok=True)
    out_root.mkdir(parents=True, exist_ok=True)

    tokenizer = ClifTokenizerV2()
    cal_path = (
        Path(calibration_json)
        if calibration_json is not None
        else resolve_mca_calibration_path()
    )
    calibration = build_mca_calibration(
        cache_path=cal_path, force=False, tmp_dir=scratch, verbose=verbose
    )

    seen_hashes: set = set()
    all_records: List[Dict[str, Any]] = []
    raw_counts: Dict[str, int] = {}
    kept_counts: Dict[str, int] = {}

    def add_records(records: Sequence[Optional[Dict[str, Any]]], raw_domain: str) -> int:
        added = 0
        for rec in records:
            if rec is None:
                continue
            h = rec["clif_hash"]
            if h in seen_hashes:
                continue
            seen_hashes.add(h)
            rec.setdefault("code_bytes", None)
            rec.setdefault("code_bytes_source", "estimated")
            all_records.append(rec)
            dom = rec.get("source_domain", raw_domain)
            kept_counts[dom] = kept_counts.get(dom, 0) + 1
            added += 1
        return added

    try:
        # ------------------------------------------------------------------
        # A. Existing general corpus (filetests + 6 synthetic domains)
        # ------------------------------------------------------------------
        gen_path = (
            Path(general_jsonl)
            if general_jsonl is not None
            else resolve_general_dataset_path()
        )
        if not gen_path.exists():
            raise FileNotFoundError(
                f"general_clif.jsonl not found at {gen_path}; run "
                "model.harvest_general_clif first or pass --general-jsonl"
            )
        general_loaded = 0
        with gen_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                canon_ir = rec.get("canonical_ir")
                if not canon_ir:
                    canon = canonicalize_clif_v2(rec.get("clif_ir", ""))
                    rec["canonical_ir"] = canon.canonical_ir
                    canon_ir = canon.canonical_ir
                h = sha256_clif_hash(canon_ir)
                rec["clif_hash"] = h
                if h in seen_hashes:
                    continue
                seen_hashes.add(h)
                rec.setdefault("code_bytes", None)
                rec.setdefault("code_bytes_source", "estimated")
                all_records.append(rec)
                general_loaded += 1
                dom = rec.get("source_domain", "filetests")
                kept_counts[dom] = kept_counts.get(dom, 0) + 1
        if verbose:
            print(
                f"[diverse] merged general corpus {gen_path}: +{general_loaded} fns",
                flush=True,
            )

        # ------------------------------------------------------------------
        # B. Real Rust -> wasm32-wasip1 -> Cranelift 0.139 CLIF
        # ------------------------------------------------------------------
        wasm2clif_bin = build_wasm2clif(verbose=verbose)
        wasm_audit: Dict[str, Any] = {}
        # Preserve deterministic opt-level order.
        opt_levels = [str(x).strip() for x in wasm_opt_levels if str(x).strip()]
        for opt_level in opt_levels:
            base_domain = OPT_LEVEL_DOMAIN.get(opt_level, f"rust_wasm_o{opt_level}")
            opt_tag = f"o{opt_level}"
            wasm_path = scratch / f"rust_bench_crate_o{opt_level}.wasm"
            raw_jsonl = scratch / f"wasm2clif_o{opt_level}.jsonl"
            build_rust_bench_wasm(opt_level, wasm_path, verbose=verbose)
            raw_records = run_wasm2clif(
                wasm2clif_bin,
                wasm_path,
                raw_jsonl,
                domain=base_domain,
                opt_tag=opt_tag,
                compile_x86=compile_x86,
                verbose=verbose,
            )
            raw_total = len(raw_records)
            if max_wasm_functions is not None and max_wasm_functions >= 0:
                raw_records = raw_records[: int(max_wasm_functions)]
            items: List[Tuple[str, Dict[str, Any]]] = []
            domain_raw: Dict[str, int] = {}
            compiled_raw = 0
            for raw in raw_records:
                name = str(raw.get("name", ""))
                dom = _retag_wasm_domain(base_domain, name)
                domain_raw[dom] = domain_raw.get(dom, 0) + 1
                cb = raw.get("code_bytes")
                if cb is not None:
                    compiled_raw += 1
                extra = {
                    "code_bytes": cb,
                    "code_bytes_source": (
                        "cranelift_0.139_x86_64_speed"
                        if cb is not None
                        else "estimated"
                    ),
                    "opt_level": raw.get("opt_level", opt_tag),
                    "wasm_opt_level": opt_tag,
                    "wasm_raw_clif_hash": raw.get("clif_hash"),
                    "wasm_code_bytes_exact": cb is not None,
                }
                items.append(
                    (
                        raw.get("clif_ir", ""),
                        {
                            "source_domain": dom,
                            "source_kind": "rust_wasm_cranelift_0139",
                            "source_file": f"wasm/rust_bench_crate_o{opt_level}.wasm",
                            "source_subdir": dom,
                            "name": name,
                            "source_line": 0,
                            "extra": extra,
                        },
                    )
                )
            feated = _featurize_items(items, calibration, workers, verbose)
            added = add_records(feated, base_domain)
            wasm_audit[opt_level] = {
                "domain": base_domain,
                "opt_tag": opt_tag,
                "raw_functions": raw_total,
                "featurized_requested": len(items),
                "featurized_ok": sum(1 for r in feated if r is not None),
                "kept_unique": added,
                "compiled_x86": compiled_raw,
                "raw_by_domain": dict(sorted(domain_raw.items())),
            }
            if verbose:
                print(
                    f"[diverse] wasm opt-level={opt_level}: raw={raw_total} "
                    f"compiled_x86={compiled_raw} kept_unique={added} "
                    f"domains={dict(sorted(domain_raw.items()))}",
                    flush=True,
                )

        # ------------------------------------------------------------------
        # C. Four new Cranelift-hard synthetic domains
        # ------------------------------------------------------------------
        synth_audit: Dict[str, Any] = {}
        for dom in HARD_SYNTHETIC_DOMAINS:
            if synthetic_per_domain > 0:
                rng = random.Random((int(seed) * 1000003) ^ zlib_crc32(dom))
                gen = _HARD_DOMAIN_GENERATOR[dom]
                kept_dom = 0
                generated = 0
                attempt_budget = max(200, int(synthetic_per_domain) * 20)
                idx = 0
                while kept_dom < int(synthetic_per_domain) and generated < attempt_budget:
                    batch_n = min(
                        max(32, (int(synthetic_per_domain) - kept_dom) + 32),
                        512,
                    )
                    raw_items: List[Tuple[str, Dict[str, Any]]] = []
                    for _ in range(batch_n):
                        if generated >= attempt_budget:
                            break
                        raw_ir = gen(rng, idx)
                        idx += 1
                        generated += 1
                        raw_items.append(
                            (
                                raw_ir,
                                {
                                    "source_domain": dom,
                                    "source_kind": "synthetic_cranelift_hard",
                                    "source_file": f"synthetic/{dom}.clif",
                                    "source_subdir": dom,
                                    "name": f"synth_{dom}_{idx}",
                                    "source_line": 0,
                                    "extra": {
                                        "code_bytes": None,
                                        "code_bytes_source": "estimated",
                                    },
                                },
                            )
                        )
                    raw_counts[dom] = raw_counts.get(dom, 0) + len(raw_items)
                    feated = _featurize_items(raw_items, calibration, workers, verbose)
                    remaining = int(synthetic_per_domain) - kept_counts.get(dom, 0)
                    valid = [r for r in feated if r is not None][: max(0, remaining)]
                    add_records(valid, dom)
                    kept_dom = kept_counts.get(dom, 0)
                if kept_dom < int(synthetic_per_domain):
                    raise RuntimeError(
                        f"hard synthetic domain {dom} produced only {kept_dom}/"
                        f"{synthetic_per_domain} unique functions after "
                        f"{generated} attempts"
                    )
                synth_audit[dom] = {
                    "requested": int(synthetic_per_domain),
                    "generated_raw": generated,
                    "kept_unique": kept_dom,
                }
                if verbose:
                    print(
                        f"[diverse] synthetic {dom}: kept={kept_dom} "
                        f"(generated={generated})",
                        flush=True,
                    )
            else:
                synth_audit[dom] = {
                    "requested": 0,
                    "generated_raw": 0,
                    "kept_unique": 0,
                }

        # Ensure code_bytes key exists everywhere and audit label presence.
        for rec in all_records:
            rec.setdefault("code_bytes", None)
            rec.setdefault("code_bytes_source", "estimated")

        if len(all_records) < int(min_total):
            raise RuntimeError(
                f"diverse corpus has only {len(all_records)} functions (< {min_total})"
            )

        # ------------------------------------------------------------------
        # Write JSONL + audit
        # ------------------------------------------------------------------
        with out_jsonl.open("w", encoding="utf-8") as f:
            for rec in all_records:
                f.write(json.dumps(rec, separators=(",", ":")) + "\n")

        tok_audit = _tokenizer_audit(all_records)
        counts_by_domain: Dict[str, int] = {}
        counts_by_kind: Dict[str, int] = {}
        for rec in all_records:
            dom = rec["source_domain"]
            counts_by_domain[dom] = counts_by_domain.get(dom, 0) + 1
            kind = rec.get("source_kind", "unknown")
            counts_by_kind[kind] = counts_by_kind.get(kind, 0) + 1

        exact_vals = [
            int(r["code_bytes"])
            for r in all_records
            if r.get("code_bytes") is not None
        ]
        by_domain_exact: Dict[str, int] = {}
        by_domain_est: Dict[str, int] = {}
        for rec in all_records:
            dom = rec["source_domain"]
            if rec.get("code_bytes") is not None:
                by_domain_exact[dom] = by_domain_exact.get(dom, 0) + 1
            else:
                by_domain_est[dom] = by_domain_est.get(dom, 0) + 1

        probes = [
            "i32x4", "i8x16", "f32x4", "f64x2", "splat", "shuffle", "swizzle",
            "insertlane", "extractlane", "bitselect", "rotl", "rotr", "clz",
            "ctz", "popcnt", "br_table", "atomic_load", "atomic_store",
            "atomic_rmw", "atomic_cas", "fence", "call_indirect", "return_call",
            "stack_addr", "f64const", "fcmp", "imul", "load", "store",
        ]
        feature_coverage = {p: 0 for p in probes}
        for rec in all_records:
            ir = rec.get("clif_ir", "")
            can = rec.get("canonical_ir", "")
            for p in probes:
                if p in ir or p in can:
                    feature_coverage[p] += 1

        audit: Dict[str, Any] = {
            "mode": "diverse_arbitrary_clif_harvest_v56",
            "seed": int(seed),
            "elapsed_s": round(time.perf_counter() - t0, 3),
            "output_jsonl": str(out_jsonl),
            "audit_json": str(out_audit),
            "general_jsonl": str(gen_path),
            "counts": {
                "total_functions": len(all_records),
                "unique_hashes": len(seen_hashes),
                "general_merged": general_loaded,
                "by_domain": dict(sorted(counts_by_domain.items())),
                "by_source_kind": dict(sorted(counts_by_kind.items())),
                "wasm": wasm_audit,
                "synthetic_hard": synth_audit,
            },
            "tokenizer_audit": tok_audit,
            "code_bytes": {
                "exact_code_bytes_functions": len(exact_vals),
                "estimated_code_bytes_functions": len(all_records) - len(exact_vals),
                "mean_exact_code_bytes": (
                    round(float(np.mean(exact_vals)), 4) if exact_vals else None
                ),
                "min_exact_code_bytes": min(exact_vals) if exact_vals else None,
                "max_exact_code_bytes": max(exact_vals) if exact_vals else None,
                "by_domain_exact": dict(sorted(by_domain_exact.items())),
                "by_domain_estimated": dict(sorted(by_domain_est.items())),
            },
            "feature_coverage_counts": feature_coverage,
            "label_stats": _record_label_stats(all_records),
        }
        out_audit.write_text(json.dumps(audit, indent=2), encoding="utf-8")

        if verbose:
            print("\n=== Diverse Arbitrary-CLIF Harvest Audit ===", flush=True)
            print(
                f"total functions: {len(all_records)} "
                f"(unique hashes={len(seen_hashes)})",
                flush=True,
            )
            print(f"by domain: {dict(sorted(counts_by_domain.items()))}", flush=True)
            print(
                f"ClifTokenizerV2 UNK: {tok_audit['unk_pct']:.6f}% "
                f"({tok_audit['unk_tokens']}/{tok_audit['total_tokens']} tokens)",
                flush=True,
            )
            print(
                f"exact x86-64 code_bytes: {len(exact_vals)} fns | "
                f"estimated: {len(all_records) - len(exact_vals)} fns",
                flush=True,
            )
            print(
                f"dataset -> {out_jsonl} | audit -> {out_audit} | "
                f"elapsed={audit['elapsed_s']:.1f}s",
                flush=True,
            )
        return audit

    finally:
        shutil.rmtree(scratch, ignore_errors=True)
        if verbose:
            print(f"[diverse] cleaned temporary workspace {scratch}", flush=True)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Harvest the multi-source Diverse Arbitrary-CLIF corpus (v56)"
    )
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--tmp-dir", type=Path, default=DEFAULT_TMP_DIR)
    parser.add_argument("--general-jsonl", type=Path, default=None)
    parser.add_argument("--calibration-json", type=Path, default=None)
    parser.add_argument(
        "--wasm-opt-levels",
        type=str,
        default=DEFAULT_WASM_OPT_LEVELS,
        help="comma-separated rustc opt levels, e.g. 0,1,2,z",
    )
    parser.add_argument(
        "--synthetic-per-domain",
        type=int,
        default=DEFAULT_SYNTHETIC_PER_DOMAIN,
    )
    parser.add_argument(
        "--max-wasm-functions",
        type=int,
        default=None,
        help="optional per-opt-level cap on wasm functions (debug/mini runs)",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--min-total", type=int, default=DEFAULT_MIN_TOTAL)
    parser.add_argument("--no-compile-x86", action="store_true")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args(argv)
    opt_levels = [
        x.strip() for x in args.wasm_opt_levels.split(",") if x.strip()
    ]
    audit = harvest_diverse_clif(
        out_dir=args.out_dir,
        tmp_dir=args.tmp_dir,
        general_jsonl=args.general_jsonl,
        calibration_json=args.calibration_json,
        wasm_opt_levels=opt_levels,
        synthetic_per_domain=args.synthetic_per_domain,
        max_wasm_functions=args.max_wasm_functions,
        seed=args.seed,
        workers=args.workers,
        min_total=args.min_total,
        compile_x86=not args.no_compile_x86,
        verbose=not args.quiet,
    )
    print(json.dumps(audit["counts"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
