"""True 2-stage stacked Milo optimizer: `PassPlan -> post-plan dump-clif -> CLIF v5`.

Why this exists: applying baseline `clif_v5_rewrites/*.jsonl` alongside a
`--pass-plan` silently skipped functions whose `clif_hash` changed under
`--pass-plan` (the stale-hash miss: bzip2 only got `-92.9 KiB` instead of
`-182.8 KiB`, sqlite `-1,018` instead of `-1,251 KiB`).

Pipeline:
  1. Stage 1 (Milo IR -> `--pass-plan`): generate a fresh size-safe
     `m5_advisor.py` plan (or reuse a provided/runs plan) and emit
     `<out_dir>/<prog>_plan.json`.
  2. Stage 2 (post-plan `--dump-clif` -> CLIF v5): build with
     `milo build <src> --pass-plan <plan> --dump-clif <post_plan.jsonl>`, then
     rewrite that exact post-plan CLIF with zero-regression `BALANCED_V5`
     (`model.clif_superopt.rewrite_clif_records`, or Rust-native
     `verifier clif-opt` with `--rust-clif-opt`) and emit
     `<out_dir>/<prog>_post_plan_clif_v5.jsonl`.
  3. Stage 3 (final build + gate): build with both `--pass-plan` and
     `--clif-rewrites` (+ `--cpu native`), verify 0 warnings and 100% identical
     stdout, report exact binary sizes and post-plan `clif_hash_hit_rate` (100%),
     and optionally measure interleaved paired A/B P-core `perf stat`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

from model.clif_autotune import (
    BALANCED_PASS_CONFIG,
    REPO_ROOT,
    measure_paired_ab,
)
from model.clif_jepa import MAIN_REPO
from model.clif_superopt import (
    BENCHMARK_PROGRAMS,
    DEFAULT_MILO_BIN,
    DEFAULT_PROGRAMS_ROOT,
    rewrite_clif_records,
    sha256_clif_hash,
)
from model.m5_advisor import generate_pass_plan

# Exact zero-regression balanced CLIF v5 pass profile (licm=False,
# xblock_load_cse=False; tnum/sbbv remain at their default-True values in both
# Python and Rust implementations).
BALANCED_V5: Dict[str, bool] = dict(BALANCED_PASS_CONFIG)

DEFAULT_TMP_ROOT = Path("/storage/tmp/stack_pipeline_test")
DEFAULT_M5_IR_CANDIDATES: Tuple[Path, ...] = (
    Path("data/milo_m5_644d2b7_full/pure_costs.jsonl"),
    Path("data/milo_m5_644d2b7/pure_costs.jsonl"),
)
DEFAULT_CKPT_CANDIDATES: Tuple[Path, ...] = (
    Path("checkpoints/v5/m5_hardware_6pass_v5.pt"),
    Path("checkpoints/v5/m5_hardware_v5.pt"),
)
DEFAULT_VERIFIER_CANDIDATES: Tuple[Path, ...] = (
    Path("target/release/verifier"),
    Path("/home/joaogabriel/personal/programming/projects/ast-jepa/target/release/verifier"),
)
DEFAULT_BENCH_PROGRAMS: Tuple[str, ...] = (
    "chess_fast",
    "chess_clear",
    "json_fast",
    "inflate_fast",
    "bzip2",
)


# ---------------------------------------------------------------------------
# Path / JSON helpers
# ---------------------------------------------------------------------------


def _resolve_existing(path: Union[str, Path], candidates: Sequence[Union[str, Path]] = ()) -> Path:
    p = Path(path)
    checks: List[Path] = [p]
    if not p.is_absolute():
        checks.extend([REPO_ROOT / p, MAIN_REPO / p])
    checks.extend(Path(c) for c in candidates)
    for c in checks:
        if c.exists():
            return c
    raise FileNotFoundError(f"{path!r} not found; checked {[str(c) for c in checks]}")


def _resolve_program(program: Union[str, Path], programs_root: Union[str, Path] = DEFAULT_PROGRAMS_ROOT) -> Path:
    p = Path(program)
    if p.exists():
        return p
    root = Path(programs_root)
    for label, rel in BENCHMARK_PROGRAMS:
        if str(program) == label:
            cand = root / rel
            if cand.exists():
                return cand
    cand = root / p
    if cand.exists():
        return cand
    # Try common aliases such as `bzip2_main` / `chess_main` / bare filenames.
    for label, rel in BENCHMARK_PROGRAMS:
        if p.stem and p.stem in rel:
            cand = root / rel
            if cand.exists():
                return cand
    matches = sorted(root.glob(f"*/{p.name}")) if p.name else []
    if len(matches) == 1 and matches[0].exists():
        return matches[0]
    raise FileNotFoundError(f"program not found: {program}")


def _program_label(program: Union[str, Path], programs_root: Union[str, Path] = DEFAULT_PROGRAMS_ROOT) -> str:
    prog = Path(program)
    root = Path(programs_root)
    resolved = prog.resolve()
    for label, rel in BENCHMARK_PROGRAMS:
        target = (root / rel).resolve()
        if resolved == target or str(resolved).endswith(rel):
            return label
    if prog.name == "main.milo":
        return prog.parent.name
    return prog.stem


def _json_hash(obj: object) -> str:
    return hashlib.sha256(
        json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()[:16]


def _write_jsonl(path: Path, records: Sequence[Dict[str, Any]]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, separators=(",", ":")) + "\n")
    return path


def _read_jsonl(path: Path) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            out.append(json.loads(line))
    return out


def _rmtree_retry(path: Path, attempts: int = 6, delay: float = 0.05) -> None:
    for i in range(max(1, attempts)):
        if not path.exists():
            return
        try:
            shutil.rmtree(path)
            return
        except FileNotFoundError:
            return
        except OSError:
            if i + 1 < attempts:
                time.sleep(delay)
    shutil.rmtree(path, ignore_errors=True)


# ---------------------------------------------------------------------------
# Stage 1: MILO IR -> size-safe `--pass-plan`
# ---------------------------------------------------------------------------


def _normalize_dumped_costs(text: str, source_path: Path) -> List[Dict[str, Any]]:
    """Convert raw `milo dump costs` JSONL (header + `{"function": ...}`) to M5 schema."""
    header_globals: Any = None
    out: List[Dict[str, Any]] = []
    for line in text.splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        if not isinstance(rec, dict):
            continue
        if "globals" in rec and header_globals is None:
            header_globals = rec.get("globals")
        fn = rec.get("function")
        if not isinstance(fn, dict):
            if "body" in rec and "fn_name" in rec:
                out.append(rec)
            continue
        body = fn.get("body")
        calls = rec.get("calls", []) or []
        timed_ns = [float(c["ns"]) for c in calls if c.get("ns") is not None]
        norm = {
            "source_file": str(source_path),
            "fn_name": fn.get("name", ""),
            "fn_id": fn.get("id"),
            "arity": fn.get("arity", 0),
            "locals": fn.get("locals", 0),
            "effects": fn.get("effects", []),
            "is_total": len(fn.get("effects", []) or []) == 0,
            "part_of": rec.get("part_of"),
            "body_hash": _json_hash(body),
            "body": body,
            "machine_code_bytes": rec.get("machine_code"),
            "bytecode": rec.get("bytecode", {}),
            "bytecode_total_ops": sum(rec.get("bytecode", {}).values())
            if isinstance(rec.get("bytecode"), dict)
            else 0,
            "num_calls": len(calls),
            "num_timed_calls": len(timed_ns),
            "median_ns": sorted(timed_ns)[len(timed_ns) // 2] if timed_ns else None,
            "min_ns": min(timed_ns) if timed_ns else None,
            "calls": calls[:16],
        }
        if header_globals is not None:
            norm["globals"] = header_globals
        out.append(norm)
    return out


def _dump_m5_ir(milo_bin: Path, program: Path, out_path: Path, timeout: float) -> Path:
    proc = subprocess.run(
        [str(milo_bin), "dump", "costs", program.name],
        cwd=str(program.parent),
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"milo dump costs failed for {program}: {(proc.stderr or proc.stdout)[-1000:]}"
        )
    recs = _normalize_dumped_costs(proc.stdout, program.resolve())
    if not recs:
        raise RuntimeError(f"milo dump costs returned no functions for {program}")
    return _write_jsonl(out_path, recs)


def _generate_fresh_plan(
    program: Path,
    plan_out: Path,
    *,
    milo_bin: Path,
    ckpt_path: Optional[Union[str, Path]],
    m5_ir: Optional[Union[str, Path]],
    input_jsonl: Optional[Union[str, Path]],
    program_filter: Optional[str],
    timeout: float,
) -> Tuple[Path, str]:
    if ckpt_path is not None:
        ckpt = _resolve_existing(ckpt_path)
    else:
        ckpt = _resolve_existing(
            DEFAULT_CKPT_CANDIDATES[0],
            candidates=[REPO_ROOT / p for p in DEFAULT_CKPT_CANDIDATES]
            + [MAIN_REPO / p for p in DEFAULT_CKPT_CANDIDATES],
        )

    # Explicit pre-dumped M5 IR (normalize if raw `milo dump costs` output).
    if m5_ir is not None:
        ir_path = _resolve_existing(m5_ir)
        first = next(
            (ln for ln in ir_path.read_text(encoding="utf-8").splitlines() if ln.strip()),
            "",
        )
        raw_dump = bool(first and '"function"' in first and '"source_file"' not in first)
        if raw_dump:
            norm_path = plan_out.parent / f"{plan_out.stem}_m5_ir.jsonl"
            recs = _normalize_dumped_costs(
                ir_path.read_text(encoding="utf-8"), program.resolve()
            )
            ir_path = _write_jsonl(norm_path, recs)
            filt = program_filter or ""
        else:
            filt = program_filter or f"{program.parent.name}/{program.name}"
        plan = generate_pass_plan(
            ir_path,
            ckpt,
            plan_out,
            program_filter=filt,
            emit_callsites=True,
            milo_bin=milo_bin,
        )
        return plan_out, "fresh_m5_advisor"

    # Default/reused harvested M5 IR corpus; fall back to a fresh `milo dump costs`
    # when the corpus does not cover this program.
    corpus: Optional[Path] = None
    if input_jsonl is not None:
        corpus = _resolve_existing(input_jsonl)
    else:
        for p in DEFAULT_M5_IR_CANDIDATES:
            try:
                corpus = _resolve_existing(p)
                break
            except FileNotFoundError:
                continue

    filt = program_filter or f"{program.parent.name}/{program.name}"
    if corpus is not None:
        try:
            generate_pass_plan(
                corpus,
                ckpt,
                plan_out,
                program_filter=filt,
                emit_callsites=True,
                milo_bin=milo_bin,
            )
            return plan_out, "fresh_m5_advisor"
        except ValueError:
            pass  # corpus does not contain this program -> dump it fresh

    dumped = plan_out.parent / f"{plan_out.stem}_m5_ir.jsonl"
    _dump_m5_ir(milo_bin, program, dumped, timeout=timeout)
    generate_pass_plan(
        dumped,
        ckpt,
        plan_out,
        program_filter=program_filter or "",
        emit_callsites=True,
        milo_bin=milo_bin,
    )
    return plan_out, "fresh_m5_advisor_dump"


def _find_runs_plan(program: Path, label: str) -> Optional[Path]:
    parent_tail = program.parent.name.split("-")[-1]
    names = [
        f"{label}_plan.json",
        f"{parent_tail}_{program.stem}_plan.json",
    ]
    for root in (REPO_ROOT, MAIN_REPO):
        d = root / "runs" / "m5_6pass_plans"
        for n in names:
            cand = d / n
            if cand.exists():
                return cand
    return None


def _select_or_generate_plan(
    program: Path,
    label: str,
    out_dir: Path,
    *,
    plan_json: Optional[Union[str, Path]],
    reuse_runs_plan: bool,
    milo_bin: Path,
    ckpt_path: Optional[Union[str, Path]],
    m5_ir: Optional[Union[str, Path]],
    input_jsonl: Optional[Union[str, Path]],
    program_filter: Optional[str],
    timeout: float,
) -> Tuple[Path, str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    plan_out = out_dir / f"{label}_plan.json"
    if plan_json is not None:
        src = _resolve_existing(plan_json)
        if src.resolve() != plan_out.resolve():
            shutil.copyfile(src, plan_out)
        return plan_out, "provided"
    if reuse_runs_plan:
        found = _find_runs_plan(program, label)
        if found is not None:
            shutil.copyfile(found, plan_out)
            return plan_out, "runs_reuse"
    return _generate_fresh_plan(
        program,
        plan_out,
        milo_bin=milo_bin,
        ckpt_path=ckpt_path,
        m5_ir=m5_ir,
        input_jsonl=input_jsonl,
        program_filter=program_filter,
        timeout=timeout,
    )


# ---------------------------------------------------------------------------
# Build / run / CLIF rewrite helpers
# ---------------------------------------------------------------------------


def _build_milo(
    program: Path,
    out_bin: Path,
    *,
    milo_bin: Path,
    pass_plan: Optional[Path] = None,
    clif_rewrites: Optional[Path] = None,
    dump_clif: Optional[Path] = None,
    cpu: Optional[str] = "native",
    timeout: float = 180.0,
) -> Dict[str, Any]:
    cmd: List[str] = [str(milo_bin), "build", program.name, "-o", str(out_bin)]
    if cpu:
        cmd.extend(["--cpu", str(cpu)])
    if pass_plan is not None:
        cmd.extend(["--pass-plan", str(pass_plan)])
    if clif_rewrites is not None:
        cmd.extend(["--clif-rewrites", str(clif_rewrites)])
    if dump_clif is not None:
        cmd.extend(["--dump-clif", str(dump_clif)])
    t0 = time.perf_counter()
    try:
        proc = subprocess.run(
            cmd,
            cwd=str(program.parent),
            capture_output=True,
            text=True,
            timeout=timeout,
        )
    except Exception as exc:
        return {
            "cmd": cmd,
            "compiled": False,
            "returncode": -1,
            "warnings": [str(exc)],
            "stdout": "",
            "stderr": str(exc),
            "build_time_s": time.perf_counter() - t0,
        }
    warnings = [ln for ln in (proc.stderr or "").splitlines() if ln.strip()]
    compiled = proc.returncode == 0 and out_bin.exists()
    if not compiled and not warnings:
        warnings = [ln for ln in (proc.stdout or "").splitlines() if ln.strip()][-5:]
    return {
        "cmd": cmd,
        "compiled": compiled,
        "returncode": int(proc.returncode),
        "warnings": warnings,
        "stdout": proc.stdout or "",
        "stderr": proc.stderr or "",
        "build_time_s": time.perf_counter() - t0,
    }


def _run_binary(binary: Path, cwd: Path, timeout: float) -> Dict[str, Any]:
    t0 = time.perf_counter()
    try:
        proc = subprocess.run(
            [str(binary)],
            cwd=str(cwd),
            capture_output=True,
            text=True,
            timeout=timeout,
        )
    except Exception as exc:
        return {
            "ok": False,
            "error": str(exc),
            "stdout": "",
            "returncode": -1,
            "wall_time_s": time.perf_counter() - t0,
        }
    return {
        "ok": proc.returncode == 0,
        "error": "" if proc.returncode == 0 else f"rc={proc.returncode}",
        "stdout": proc.stdout or "",
        "returncode": int(proc.returncode),
        "wall_time_s": time.perf_counter() - t0,
    }


def _resolve_verifier(verifier_bin: Optional[Union[str, Path]] = None) -> Path:
    if verifier_bin is not None:
        return _resolve_existing(verifier_bin)
    env = os.environ.get("VERIFIER_BIN")
    if env:
        return _resolve_existing(env)
    return _resolve_existing(
        DEFAULT_VERIFIER_CANDIDATES[0],
        candidates=[REPO_ROOT / p for p in DEFAULT_VERIFIER_CANDIDATES]
        + [MAIN_REPO / p for p in DEFAULT_VERIFIER_CANDIDATES],
    )


def _rewrite_clif(
    input_jsonl: Path,
    output_jsonl: Path,
    *,
    rust_clif_opt: bool = False,
    verifier_bin: Optional[Union[str, Path]] = None,
    workers: Optional[int] = None,
    timeout: float = 300.0,
) -> Dict[str, Any]:
    output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    if rust_clif_opt:
        verifier = _resolve_verifier(verifier_bin)
        cmd: List[str] = [
            str(verifier),
            "clif-opt",
            "--in",
            str(input_jsonl),
            "--out",
            str(output_jsonl),
            "--pass-config=" + json.dumps(BALANCED_V5, separators=(",", ":")),
        ]
        if workers:
            cmd.extend(["--threads", str(int(workers))])
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        if proc.returncode != 0 or not output_jsonl.exists():
            raise RuntimeError(
                f"verifier clif-opt failed rc={proc.returncode}: "
                f"{(proc.stderr or proc.stdout)[-1000:]}"
            )
        return {
            "tool": "rust_clif_opt",
            "elapsed_s": round(time.perf_counter() - t0, 4),
            "cmd": cmd,
            "stdout": proc.stdout.strip(),
            "stderr": proc.stderr.strip(),
        }

    records = _read_jsonl(input_jsonl)
    outputs = rewrite_clif_records(
        records,
        workers=workers,
        pass_config=BALANCED_V5,
    )
    _write_jsonl(output_jsonl, outputs)
    return {
        "tool": "python_clif_superopt",
        "elapsed_s": round(time.perf_counter() - t0, 4),
        "records": len(records),
    }


def _clif_hash_hit_rate(
    post_plan_jsonl: Path, rewrites_jsonl: Path
) -> Dict[str, Any]:
    post_recs = _read_jsonl(post_plan_jsonl)
    rewrite_recs = _read_jsonl(rewrites_jsonl)
    post_hashes: List[str] = []
    for r in post_recs:
        h = r.get("clif_hash") or sha256_clif_hash(str(r.get("clif_ir", "")).strip("\n"))
        post_hashes.append(str(h))
    rewrite_hashes = [str(r.get("clif_hash", "")) for r in rewrite_recs]
    post_set = set(post_hashes)
    rewrite_set = set(rewrite_hashes)
    matched = sum(1 for h in rewrite_hashes if h in post_set)
    total = len(rewrite_hashes)
    rate_pct = 100.0 * matched / total if total else 100.0
    return {
        "clif_hash_hit_rate": round(rate_pct, 4),
        "clif_hash_hit_rate_pct": round(rate_pct, 4),
        "clif_hash_hit_fraction": round(rate_pct / 100.0, 6),
        "clif_hash_matched": matched,
        "clif_hash_total": total,
        "post_plan_functions": len(post_recs),
        "rewrite_entries": len(rewrite_recs),
        "post_plan_hashes_covered": len(post_set & rewrite_set),
        "counts_match": len(post_recs) == len(rewrite_recs),
    }


def _load_plan_summary(plan_path: Path) -> Dict[str, Any]:
    try:
        data = json.loads(plan_path.read_text(encoding="utf-8"))
    except Exception:
        return {}
    summary = data.get("summary")
    return dict(summary) if isinstance(summary, dict) else {}


# ---------------------------------------------------------------------------
# Main library entry point
# ---------------------------------------------------------------------------


def run_stacked_optimize(
    program: Union[str, Path],
    *,
    out_dir: Optional[Union[str, Path]] = None,
    plan_json: Optional[Union[str, Path]] = None,
    reuse_runs_plan: bool = False,
    m5_ir: Optional[Union[str, Path]] = None,
    input_jsonl: Optional[Union[str, Path]] = None,
    program_filter: Optional[str] = None,
    ckpt_path: Optional[Union[str, Path]] = None,
    milo_bin: Union[str, Path] = DEFAULT_MILO_BIN,
    verifier_bin: Optional[Union[str, Path]] = None,
    rust_clif_opt: bool = False,
    workers: Optional[int] = None,
    cpu: Optional[str] = "native",
    include_clif_v5_only: bool = True,
    bench: bool = False,
    repeats: int = 9,
    warmup: int = 1,
    timeout: float = 180.0,
    run_timeout: float = 120.0,
    tmp_root: Union[str, Path] = DEFAULT_TMP_ROOT,
    programs_root: Union[str, Path] = DEFAULT_PROGRAMS_ROOT,
) -> Dict[str, Any]:
    """Run Stage 1 (plan) -> Stage 2 (post-plan dump-clif + CLIF v5) -> Stage 3 (final build)."""
    prog = _resolve_program(program, programs_root)
    label = _program_label(prog, programs_root)
    milo = _resolve_existing(milo_bin)
    tmp_root_p = Path(tmp_root)
    tmp_root_p.mkdir(parents=True, exist_ok=True)
    work_dir = Path(tempfile.mkdtemp(prefix=f"stack_{label}_", dir=str(tmp_root_p)))

    out_root: Optional[Path] = None
    if out_dir is not None:
        out_root = Path(out_dir)
        out_root.mkdir(parents=True, exist_ok=True)
        artifacts_dir = out_root
    else:
        artifacts_dir = work_dir / "out"
        artifacts_dir.mkdir(parents=True, exist_ok=True)

    result: Dict[str, Any] = {
        "program": label,
        "program_path": str(prog),
        "milo_bin": str(milo),
        "cpu": cpu,
        "ok": False,
        "warnings_clean": False,
        "stdout_identical": False,
    }

    try:
        # ---- Stage 1: Milo IR -> `--pass-plan` ----
        t_plan = time.perf_counter()
        plan_path, plan_source = _select_or_generate_plan(
            prog,
            label,
            artifacts_dir,
            plan_json=plan_json,
            reuse_runs_plan=reuse_runs_plan,
            milo_bin=milo,
            ckpt_path=ckpt_path,
            m5_ir=m5_ir,
            input_jsonl=input_jsonl,
            program_filter=program_filter,
            timeout=timeout,
        )
        result["plan_json"] = str(plan_path)
        result["plan_source"] = plan_source
        result["plan_summary"] = _load_plan_summary(plan_path)
        result["stage1_plan_elapsed_s"] = round(time.perf_counter() - t_plan, 4)

        # ---- Stage 2: post-plan `--dump-clif` -> CLIF v5 ----
        t_stage2 = time.perf_counter()
        post_plan_dump = work_dir / f"{label}_post_plan_clif.jsonl"
        plan_only_bin = work_dir / f"{label}_plan_only.bin"
        build_plan = _build_milo(
            prog,
            plan_only_bin,
            milo_bin=milo,
            pass_plan=plan_path,
            dump_clif=post_plan_dump,
            cpu=cpu,
            timeout=timeout,
        )
        if not build_plan["compiled"] or not post_plan_dump.exists():
            result["error"] = (
                f"post-plan build/dump failed rc={build_plan['returncode']}: "
                f"{(build_plan['stderr'] or build_plan['stdout'])[-1200:]}"
            )
            return result

        post_plan_clif_v5 = artifacts_dir / f"{label}_post_plan_clif_v5.jsonl"
        rewrite_info = _rewrite_clif(
            post_plan_dump,
            post_plan_clif_v5,
            rust_clif_opt=rust_clif_opt,
            verifier_bin=verifier_bin,
            workers=workers,
            timeout=max(timeout, 300.0),
        )
        hit = _clif_hash_hit_rate(post_plan_dump, post_plan_clif_v5)
        result["post_plan_clif_jsonl"] = str(post_plan_clif_v5)
        result["post_plan_clif_raw"] = str(post_plan_dump)
        result["clif_hash_hit_rate"] = hit["clif_hash_hit_rate"]
        result["clif_hash"] = hit
        result["rewrite"] = rewrite_info
        result["stage2_elapsed_s"] = round(time.perf_counter() - t_stage2, 4)

        # ---- Baseline build (also dumps baseline CLIF for `clif_v5_only`) ----
        baseline_bin = work_dir / f"{label}_baseline.bin"
        baseline_clif = (
            work_dir / f"{label}_baseline_clif.jsonl" if include_clif_v5_only else None
        )
        build_base = _build_milo(
            prog,
            baseline_bin,
            milo_bin=milo,
            dump_clif=baseline_clif,
            cpu=cpu,
            timeout=timeout,
        )
        if not build_base["compiled"]:
            result["error"] = (
                f"baseline build failed rc={build_base['returncode']}: "
                f"{(build_base['stderr'] or build_base['stdout'])[-1200:]}"
            )
            return result

        base_run = _run_binary(baseline_bin, prog.parent, run_timeout)
        if not base_run["ok"]:
            result["error"] = f"baseline run failed: {base_run['error']}"
            return result
        expected_stdout = base_run["stdout"]

        # Plan-only run (uses the Stage 2 binary).
        plan_run = _run_binary(plan_only_bin, prog.parent, run_timeout)

        warnings: Dict[str, int] = {
            "baseline": len(build_base["warnings"]),
            "plan_only": len(build_plan["warnings"]),
        }
        stdout_match: Dict[str, bool] = {
            "baseline": True,
            "plan_only": bool(plan_run["ok"] and plan_run["stdout"] == expected_stdout),
        }
        sizes: Dict[str, Optional[int]] = {
            "baseline": baseline_bin.stat().st_size,
            "plan_only": plan_only_bin.stat().st_size,
            "clif_v5_only": None,
            "true_stacked": None,
        }

        # ---- Optional baseline CLIF v5 variant ----
        clif_v5_bin: Optional[Path] = None
        if include_clif_v5_only and baseline_clif is not None and baseline_clif.exists():
            baseline_clif_v5_jsonl = work_dir / f"{label}_baseline_clif_v5.jsonl"
            _rewrite_clif(
                baseline_clif,
                baseline_clif_v5_jsonl,
                rust_clif_opt=rust_clif_opt,
                verifier_bin=verifier_bin,
                workers=workers,
                timeout=max(timeout, 300.0),
            )
            clif_v5_bin = work_dir / f"{label}_clif_v5.bin"
            build_cv5 = _build_milo(
                prog,
                clif_v5_bin,
                milo_bin=milo,
                clif_rewrites=baseline_clif_v5_jsonl,
                cpu=cpu,
                timeout=timeout,
            )
            if not build_cv5["compiled"]:
                result["error"] = (
                    f"clif_v5_only build failed rc={build_cv5['returncode']}: "
                    f"{(build_cv5['stderr'] or build_cv5['stdout'])[-1200:]}"
                )
                return result
            cv5_run = _run_binary(clif_v5_bin, prog.parent, run_timeout)
            warnings["clif_v5_only"] = len(build_cv5["warnings"])
            stdout_match["clif_v5_only"] = bool(
                cv5_run["ok"] and cv5_run["stdout"] == expected_stdout
            )
            sizes["clif_v5_only"] = clif_v5_bin.stat().st_size

        # ---- Stage 3: final stacked build (plan + post-plan CLIF v5 + cpu) ----
        t_stage3 = time.perf_counter()
        final_bin = work_dir / f"{label}_stacked.bin"
        build_final = _build_milo(
            prog,
            final_bin,
            milo_bin=milo,
            pass_plan=plan_path,
            clif_rewrites=post_plan_clif_v5,
            cpu=cpu,
            timeout=timeout,
        )
        if not build_final["compiled"]:
            result["error"] = (
                f"true-stacked build failed rc={build_final['returncode']}: "
                f"{(build_final['stderr'] or build_final['stdout'])[-1200:]}"
            )
            return result
        final_run = _run_binary(final_bin, prog.parent, run_timeout)
        warnings["true_stacked"] = len(build_final["warnings"])
        stdout_match["true_stacked"] = bool(
            final_run["ok"] and final_run["stdout"] == expected_stdout
        )
        sizes["true_stacked"] = final_bin.stat().st_size
        result["stage3_elapsed_s"] = round(time.perf_counter() - t_stage3, 4)

        base_size = int(sizes["baseline"] or 0)
        delta_kib: Dict[str, Optional[float]] = {}
        for name, sz in sizes.items():
            if sz is None:
                delta_kib[name] = None
            else:
                delta_kib[name] = round((int(sz) - base_size) / 1024.0, 3)
        result["sizes"] = sizes
        result["delta_kib"] = delta_kib
        result["warnings"] = warnings
        result["stdout_match"] = stdout_match
        result["warnings_clean"] = all(v == 0 for v in warnings.values())
        result["stdout_identical"] = all(stdout_match.values())

        bench_res: Dict[str, Any] = {}
        if bench:
            bench_res["clif_v5_nat"] = (
                measure_paired_ab(
                    baseline_bin,
                    clif_v5_bin,
                    repeats=repeats,
                    cwd=prog.parent,
                    timeout=run_timeout,
                    warmup=warmup,
                )
                if clif_v5_bin is not None
                else {"ok": False, "error": "clif_v5 bin not built"}
            )
            bench_res["true_stacked"] = measure_paired_ab(
                baseline_bin,
                final_bin,
                repeats=repeats,
                cwd=prog.parent,
                timeout=run_timeout,
                warmup=warmup,
            )
        result["bench"] = bench_res if bench else None
        result["ok"] = bool(
            result["warnings_clean"]
            and result["stdout_identical"]
            and float(result["clif_hash_hit_rate"]) >= 99.999
        )
        return result
    finally:
        _rmtree_retry(work_dir)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _fmt_delta(bench_entry: Optional[Dict[str, Any]]) -> str:
    if not bench_entry or not bench_entry.get("ok"):
        return "n/a"
    return f"{float(bench_entry.get('median_delta_pct', 0.0)):+.2f}%"


def _fmt_iqr(bench_entry: Optional[Dict[str, Any]]) -> str:
    if not bench_entry or not bench_entry.get("ok"):
        return "n/a"
    return f"{float(bench_entry.get('iqr_pct', 0.0)):.2f}%"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="True 2-stage stacked Milo optimizer: PassPlan -> post-plan dump-clif -> CLIF v5"
    )
    parser.add_argument(
        "--program",
        type=str,
        default=None,
        help="Single program label or path (e.g. chess_fast or 3-chess/fast.milo)",
    )
    parser.add_argument(
        "--programs",
        nargs="+",
        default=None,
        help="Multiple programs (default with --bench: chess_fast chess_clear json_fast inflate_fast bzip2)",
    )
    parser.add_argument("--out-dir", type=str, default=None, help="Directory for plan + post-plan CLIF v5 JSONL")
    parser.add_argument("--plan-json", type=str, default=None, help="Reuse an existing pass plan JSON")
    parser.add_argument("--reuse-runs-plan", action="store_true", help="Reuse runs/m5_6pass_plans plan if present")
    parser.add_argument("--m5-ir", type=str, default=None, help="Pre-dumped M5 IR JSONL")
    parser.add_argument("--input-jsonl", type=str, default=None, help="M5 pure_costs corpus JSONL")
    parser.add_argument("--program-filter", type=str, default=None)
    parser.add_argument("--ckpt", type=str, default=None, help="M5 checkpoint path (default: 6-pass v5)")
    parser.add_argument("--milo-bin", type=str, default=str(DEFAULT_MILO_BIN))
    parser.add_argument("--verifier-bin", type=str, default=None)
    parser.add_argument("--rust-clif-opt", action="store_true", help="Use Rust-native verifier clif-opt")
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--cpu", type=str, default="native")
    parser.add_argument("--no-clif-v5-only", action="store_true", help="Skip baseline clif_v5_only build")
    parser.add_argument("--bench", action="store_true", help="Run interleaved paired A/B P-core perf stat")
    parser.add_argument("--repeats", type=int, default=9)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--timeout", type=float, default=180.0)
    parser.add_argument("--run-timeout", type=float, default=120.0)
    parser.add_argument("--tmp-root", type=str, default=str(DEFAULT_TMP_ROOT))
    parser.add_argument(
        "--out-json",
        type=str,
        default=None,
        help="Write benchmark summary JSON (default with --bench: runs/true_stacked_v5_bench.json)",
    )
    args = parser.parse_args()

    programs: List[str]
    if args.programs:
        programs = list(args.programs)
    elif args.program:
        programs = [args.program]
    elif args.bench:
        programs = list(DEFAULT_BENCH_PROGRAMS)
    else:
        raise SystemExit("Provide --program, --programs, or --bench")

    out_dir = args.out_dir
    summary_programs: Dict[str, Any] = {}
    for p in programs:
        res = run_stacked_optimize(
            p,
            out_dir=(str(Path(out_dir) / p) if out_dir else None),
            plan_json=args.plan_json,
            reuse_runs_plan=args.reuse_runs_plan,
            m5_ir=args.m5_ir,
            input_jsonl=args.input_jsonl,
            program_filter=args.program_filter,
            ckpt_path=args.ckpt,
            milo_bin=args.milo_bin,
            verifier_bin=args.verifier_bin,
            rust_clif_opt=args.rust_clif_opt,
            workers=args.workers,
            cpu=args.cpu,
            include_clif_v5_only=not args.no_clif_v5_only,
            bench=args.bench,
            repeats=args.repeats,
            warmup=args.warmup,
            timeout=args.timeout,
            run_timeout=args.run_timeout,
            tmp_root=args.tmp_root,
        )
        summary_programs[res.get("program", p)] = res
        sizes = res.get("sizes") or {}
        dk = res.get("delta_kib") or {}
        b = res.get("bench") or {}
        print(
            f"[stack] {res.get('program', p):12s} | plan={res.get('plan_source', '?'):20s} "
            f"| clif_hash={res.get('clif_hash_hit_rate', 0.0):.1f}% "
            f"| sizes B/plan/clif_v5/stacked="
            f"{sizes.get('baseline')}/{sizes.get('plan_only')}/{sizes.get('clif_v5_only')}/{sizes.get('true_stacked')} "
            f"(stacked {dk.get('true_stacked')} KiB) "
            f"| warn0={res.get('warnings_clean')} stdout_eq={res.get('stdout_identical')} "
            f"| clif_v5+nat {_fmt_delta(b.get('clif_v5_nat'))} (IQR {_fmt_iqr(b.get('clif_v5_nat'))}) "
            f"| stacked {_fmt_delta(b.get('true_stacked'))} (IQR {_fmt_iqr(b.get('true_stacked'))})",
            flush=True,
        )

    if args.bench or args.out_json:
        out_json = Path(args.out_json or "runs/true_stacked_v5_bench.json")
        out_json.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema_version": 1,
            "pipeline": "true_stacked(plan+post_plan_clif_v5+nat)",
            "milo_bin": args.milo_bin,
            "cpu": args.cpu,
            "rust_clif_opt": bool(args.rust_clif_opt),
            "repeats": args.repeats,
            "programs": summary_programs,
        }
        out_json.write_text(json.dumps(payload, indent=2))
        print(f"[stack] Saved summary JSON -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
