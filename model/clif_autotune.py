"""Real-hardware-rewarded CLIF-JEPA per-function autotuner & hardware DPO fine-tuner.

This module closes the loop between Milo's Cranelift CLIF rewrites and actual P-core
silicon counters: it compiles candidate rewrite profiles into real executables under
``/storage/tmp``, measures pinned ``perf stat`` CPU cycles / branch misses, verifies
zero Cranelift warnings and byte-identical stdout, performs greedy hot-function
ablation over ``select`` and ``loop_hoist``, emits real hardware preference pairs,
and fine-tunes only the CLIF-JEPA ``benefit_head`` (frozen backbone) against those
rewards.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import random
import re
import shutil
import statistics
import subprocess
import tempfile
import time
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from model.clif_jepa import (
    MAIN_REPO,
    REPO_ROOT,
    _load_clif_jepa_model,
    _pad_seqs,
    _resolve_device,
    score_clif_functions,
)
from model.clif_superopt import (
    BENCHMARK_PROGRAMS,
    DEFAULT_MILO_BIN,
    DEFAULT_PROGRAMS_ROOT,
    PASS_CONFIG_KEYS,
    rewrite_clif_records,
    sha256_clif_hash,
)

# ---------------------------------------------------------------------------
# Constants / paths
# ---------------------------------------------------------------------------

DEFAULT_TMP_ROOT = Path("/storage/tmp")
DEFAULT_CKPT = Path("checkpoints/v5/clif_jepa_v5.pt")
DEFAULT_HW_CKPT_OUT = Path("checkpoints/v5/clif_jepa_hw_v5.pt")
DEFAULT_REPORT_OUT = Path("runs/clif_autotune_report.json")
DEFAULT_REWRITES_OUT_DIR = Path("runs/clif_rewrites")

# The exact P-core (hybrid performance core) user-space events requested for
# load-immune hardware measurement.  Fall back to generic events if the host is
# not hybrid or lacks cpu_core PMUs, then finally to pinned wall-clock timing.
P_CORE_PERF_EVENTS = (
    "cpu_core/cycles/u,"
    "cpu_core/instructions/u,"
    "cpu_core/branches/u,"
    "cpu_core/branch-misses/u,"
    "cpu_core/L1-icache-load-misses/u"
)
GENERIC_PERF_EVENTS = (
    "cycles:u,instructions:u,branches:u,branch-misses:u,L1-icache-load-misses:u"
)
PERF_EVENT_KEYS: Tuple[str, ...] = (
    "cycles",
    "instructions",
    "branches",
    "branch_misses",
    "l1_icache_load_misses",
)
WALL_CLOCK_CYCLES_PER_SEC = 3.0e9

# Reusable pass profiles.  All v4 keys are present so ablation/masks never fall
# back to `clif_superopt`'s all-True defaults.
CONSERVATIVE_PASS_CONFIG: Dict[str, bool] = {
    "select": False,
    "tag_prop": True,
    "loop_hoist": False,
    "pow2": False,
    "load_cse": True,
    "licm": False,
    "ovf_elim": True,
    "dead_prune": True,
    "signed_pow2": False,
    "superblock": False,
    "peephole": True,
    "xblock_load_cse": False,
}
BALANCED_PASS_CONFIG: Dict[str, bool] = {
    **CONSERVATIVE_PASS_CONFIG,
    "select": True,
    "pow2": True,
    "loop_hoist": True,
    "load_cse": True,  # intra-block only; cross-block disabled below
    "licm": False,
    "signed_pow2": True,
    "superblock": True,
    "peephole": True,
    "xblock_load_cse": False,
}
# Balanced + register-safe v4 LICM (lets A/B compare licm=False vs licm=True).
V4_SAFE_PASS_CONFIG: Dict[str, bool] = {
    **BALANCED_PASS_CONFIG,
    "licm": True,
}
AGGRESSIVE_PASS_CONFIG: Dict[str, bool] = {
    key: True for key in PASS_CONFIG_KEYS
}
AGGRESSIVE_PASS_CONFIG["xblock_load_cse"] = True
BASELINE_PASS_CONFIG: Dict[str, bool] = {key: False for key in PASS_CONFIG_KEYS}
BASELINE_PASS_CONFIG["xblock_load_cse"] = False
PROFILE_CONFIGS: Dict[str, Dict[str, bool]] = {
    "conservative": CONSERVATIVE_PASS_CONFIG,
    "balanced": BALANCED_PASS_CONFIG,
    "v4_safe": V4_SAFE_PASS_CONFIG,
    "aggressive": AGGRESSIVE_PASS_CONFIG,
}
PROFILE_ORDER: Tuple[str, ...] = (
    "baseline",
    "conservative",
    "balanced",
    "v4_safe",
    "aggressive",
    "jepa_guided",
)

# ---------------------------------------------------------------------------
# Small path / formatting helpers
# ---------------------------------------------------------------------------


def _ensure_tmp_root(tmp_root: Union[str, Path] = DEFAULT_TMP_ROOT) -> Path:
    p = Path(tmp_root)
    p.mkdir(parents=True, exist_ok=True)
    return p


def _make_temp_dir(prefix: str, tmp_root: Union[str, Path] = DEFAULT_TMP_ROOT) -> Path:
    root = _ensure_tmp_root(tmp_root)
    return Path(tempfile.mkdtemp(prefix=prefix, dir=str(root)))


def _rmtree_retry(
    path: Union[str, Path], *, attempts: int = 8, delay: float = 0.05
) -> bool:
    """Remove a temp tree robustly (retries transient NTFS/fuseblk ENOTEMPTY)."""
    p = Path(path)
    for i in range(max(1, int(attempts))):
        if not p.exists():
            return True
        try:
            shutil.rmtree(p)
            return True
        except FileNotFoundError:
            return True
        except OSError:
            if i + 1 < max(1, int(attempts)):
                time.sleep(delay)
    shutil.rmtree(p, ignore_errors=True)
    return not p.exists()


def _resolve_existing_path(
    path: Union[str, Path], *, extra_candidates: Sequence[Union[str, Path]] = ()
) -> Path:
    """Resolve a repo-relative artifact from the worktree, then the main repo."""
    p = Path(path)
    candidates: List[Path] = [p]
    if not p.is_absolute():
        candidates.extend(
            [
                REPO_ROOT / p,
                MAIN_REPO / p,
                *(Path(c) for c in extra_candidates),
            ]
        )
    else:
        candidates.extend(Path(c) for c in extra_candidates)
    for cand in candidates:
        if cand.exists():
            return cand
    checked = ", ".join(str(c) for c in candidates)
    raise FileNotFoundError(f"{path!r} not found; checked: {checked}")


def _resolve_program_path(
    program_path: Union[str, Path],
    programs_root: Union[str, Path] = DEFAULT_PROGRAMS_ROOT,
) -> Path:
    p = Path(program_path)
    if p.exists():
        return p
    root = Path(programs_root)
    candidates: List[Path] = []
    for pname, rel in BENCHMARK_PROGRAMS:
        if str(program_path) == pname or p.name == pname:
            candidates.append(root / rel)
    if not p.is_absolute():
        candidates.extend([root / p, REPO_ROOT / p, MAIN_REPO / p])
    for cand in candidates:
        if cand.exists():
            return cand
    raise FileNotFoundError(f"program not found: {program_path}")


def _program_label(
    program_path: Union[str, Path],
    program_name: Optional[str] = None,
    programs_root: Union[str, Path] = DEFAULT_PROGRAMS_ROOT,
) -> str:
    if program_name:
        return str(program_name)
    prog = Path(program_path)
    root = Path(programs_root)
    candidates = [prog.resolve(), (root / prog).resolve() if not prog.is_absolute() else prog.resolve()]
    for pname, rel in BENCHMARK_PROGRAMS:
        target = (root / rel).resolve()
        for cand in candidates:
            if str(cand).endswith(rel) or cand == target:
                return pname
    if prog.name == "main.milo":
        return prog.parent.name
    return prog.stem


def _canonical_rewrite_payload(entries: Sequence[Dict[str, Any]]) -> str:
    """Stable content hash of the rewrite replacements seen by Cranelift."""
    payload = [
        (str(e.get("name", "")), str(e.get("clif_hash", "")), str(e.get("clif_ir", "")))
        for e in entries
    ]
    raw = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _write_jsonl(path: Union[str, Path], entries: Sequence[Dict[str, Any]]) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as f:
        for e in entries:
            f.write(json.dumps(e, ensure_ascii=False) + "\n")
    return p


# ---------------------------------------------------------------------------
# perf stat parsing & measurement
# ---------------------------------------------------------------------------

_PERF_EVENT_CANONICAL: Dict[str, str] = {
    "cycles": "cycles",
    "instructions": "instructions",
    "branches": "branches",
    "branch-misses": "branch_misses",
    "branch_miss": "branch_misses",
    "branch_misses": "branch_misses",
    "l1-icache-load-misses": "l1_icache_load_misses",
    "l1-icache-loads": "l1_icache_loads",
    "l1_icache_load_misses": "l1_icache_load_misses",
    "icache-load-misses": "l1_icache_load_misses",
}
_EVENT_DOMAIN_PRIORITY = {"atom": 1, "generic": 2, "core": 3}


def _canonical_perf_event(raw_event: str) -> Optional[Tuple[str, int]]:
    """Return `(canonical_key, domain_priority)` for a perf event name."""
    ev = raw_event.strip().strip('"').strip("'")
    if not ev:
        return None
    domain = "generic"
    if "/" in ev:
        prefix, rest = ev.split("/", 1)
        pref = prefix.strip().lower()
        if pref in ("cpu_core", "cpu_atom"):
            domain = "core" if pref == "cpu_core" else "atom"
            ev = rest
    # Event may end with `/u`, `/k`, `/uk` or `:u`, `:k`, etc.
    ev = ev.split("/", 1)[0]
    ev = ev.split(":", 1)[0]
    ev_l = ev.strip().lower()
    canonical = _PERF_EVENT_CANONICAL.get(ev_l)
    if canonical is None:
        return None
    return canonical, _EVENT_DOMAIN_PRIORITY[domain]


def parse_perf_stat_csv(text: str) -> Dict[str, float]:
    """Parse `perf stat -x,` CSV output into canonical hardware counters.

    Supports both hybrid P-core event names like ``cpu_core/cycles/u`` and
    generic user-space names like ``cycles:u`` (and prefixed atom lines).
    When the same canonical event appears for multiple PMU domains (hybrid CPUs
    emit both ``cpu_atom/...`` and ``cpu_core/...``), the ``cpu_core`` value wins.
    Unsupported / uncounted entries are ignored.
    """
    chosen: Dict[str, Tuple[int, float]] = {}
    for raw_line in (text or "").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split(",")
        if len(parts) < 3:
            continue
        value_s = parts[0].strip().strip('"')
        event_s = parts[2].strip().strip('"')
        if not value_s or not event_s:
            continue
        if value_s.startswith("<"):  # <not supported>, <not counted>
            continue
        try:
            value = float(value_s.replace("_", ""))
        except ValueError:
            continue
        resolved = _canonical_perf_event(event_s)
        if resolved is None:
            continue
        key, priority = resolved
        prev = chosen.get(key)
        if prev is None or priority > prev[0]:
            chosen[key] = (priority, value)
    return {k: v for k, (_, v) in chosen.items()}


def _pin_prefix() -> List[str]:
    taskset = shutil.which("taskset")
    if taskset:
        return [taskset, "-c", "0"]
    return []


@lru_cache(maxsize=1)
def _detect_perf_mode() -> Tuple[str, str]:
    """Select P-core perf events, generic perf events, or wall-clock fallback."""
    perf = shutil.which("perf")
    if perf is None:
        return "wall_clock", ""
    probe_bin = "/bin/true" if Path("/bin/true").exists() else shutil.which("true") or "true"
    for mode, events in (
        ("perf_core", P_CORE_PERF_EVENTS),
        ("perf_generic", GENERIC_PERF_EVENTS),
    ):
        cmd = _pin_prefix() + [
            perf,
            "stat",
            "-x,",
            "-e",
            events,
            probe_bin,
        ]
        try:
            proc = subprocess.run(
                cmd, capture_output=True, text=True, timeout=15.0
            )
        except Exception:
            continue
        parsed = parse_perf_stat_csv(proc.stderr or "")
        if "cycles" in parsed and parsed["cycles"] > 0:
            return mode, events
    return "wall_clock", ""


def _parse_milo_warning_lines(stderr: str) -> List[str]:
    return [line for line in (stderr or "").splitlines() if line.strip()]


def _compile_program(
    program_path: Path,
    out_bin: Path,
    *,
    milo_bin: Path,
    clif_rewrites_path: Optional[Path] = None,
    pass_plan_path: Optional[Path] = None,
    cpu: Optional[str] = "native",
    timeout: float = 180.0,
) -> Dict[str, Any]:
    cmd: List[str] = [
        str(milo_bin),
        "build",
        program_path.name,
        "-o",
        str(out_bin),
    ]
    if cpu:
        cmd.extend(["--cpu", str(cpu)])
    if pass_plan_path is not None:
        cmd.extend(["--pass-plan", str(pass_plan_path)])
    if clif_rewrites_path is not None:
        cmd.extend(["--clif-rewrites", str(clif_rewrites_path)])
    t0 = time.perf_counter()
    try:
        proc = subprocess.run(
            cmd,
            cwd=str(program_path.parent),
            capture_output=True,
            text=True,
            timeout=timeout,
        )
    except Exception as exc:  # timeout, OSError
        return {
            "cmd": cmd,
            "compiled": False,
            "returncode": -1,
            "warnings": [f"build exception: {exc}"],
            "stdout": "",
            "stderr": str(exc),
            "build_time_s": time.perf_counter() - t0,
        }
    warnings = _parse_milo_warning_lines(proc.stderr or "")
    compiled = proc.returncode == 0 and out_bin.exists()
    if not compiled and not warnings:
        warnings = _parse_milo_warning_lines(proc.stdout or "")[-5:]
    return {
        "cmd": cmd,
        "compiled": compiled,
        "returncode": int(proc.returncode),
        "warnings": warnings,
        "stdout": proc.stdout or "",
        "stderr": proc.stderr or "",
        "build_time_s": time.perf_counter() - t0,
    }


def _run_binary_once(
    binary: Path,
    *,
    cwd: Path,
    mode: str,
    events: str,
    timeout: float,
) -> Dict[str, Any]:
    """Run one measurement invocation, returning stdout + counters/wall time."""
    perf = shutil.which("perf")
    if mode in ("perf_core", "perf_generic") and perf is not None:
        cmd = _pin_prefix() + [
            perf,
            "stat",
            "-x,",
            "-e",
            events,
            str(binary),
        ]
        t0 = time.perf_counter()
        try:
            proc = subprocess.run(
                cmd,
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
                "counters": {},
            }
        wall = time.perf_counter() - t0
        counters = parse_perf_stat_csv(proc.stderr or "")
        ok = proc.returncode == 0 and "cycles" in counters and counters["cycles"] > 0
        return {
            "ok": ok,
            "error": "" if ok else (proc.stderr or f"rc={proc.returncode}")[-500:],
            "stdout": proc.stdout or "",
            "returncode": int(proc.returncode),
            "wall_time_s": wall,
            "counters": counters,
        }

    # Wall-clock fallback (pinned with taskset when available).
    cmd = _pin_prefix() + [str(binary)]
    t0 = time.perf_counter()
    try:
        proc = subprocess.run(
            cmd,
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
            "counters": {},
        }
    wall = time.perf_counter() - t0
    return {
        "ok": proc.returncode == 0,
        "error": "" if proc.returncode == 0 else f"rc={proc.returncode}",
        "stdout": proc.stdout or "",
        "returncode": int(proc.returncode),
        "wall_time_s": wall,
        "counters": {},
    }


def measure_clif_config(
    program_path: Union[str, Path],
    clif_rewrites: Optional[
        Union[str, Path, Sequence[Dict[str, Any]]]
    ] = None,
    pass_plan: Optional[Union[str, Path]] = None,
    *,
    rewrites_jsonl: Optional[Union[str, Path]] = None,
    milo_bin: Union[str, Path] = DEFAULT_MILO_BIN,
    cpu: Optional[str] = "native",
    expected_stdout: Optional[str] = None,
    repeats: int = 3,
    tmp_root: Union[str, Path] = DEFAULT_TMP_ROOT,
    timeout: float = 180.0,
    run_timeout: float = 120.0,
) -> Dict[str, Any]:
    """Compile + verify + measure one CLIF rewrite configuration.

    Compiles ``program_path`` with optional ``--clif-rewrites`` and
    ``--pass-plan`` into a temporary directory under ``/storage/tmp`` (cleaned up
    in ``finally``), requires zero Cranelift warnings and 100% identical stdout
    against the baseline, and measures P-core pinned ``perf stat`` counters
    (``cycles``, ``instructions``, ``branches``, ``branch_misses``,
    ``l1_icache_load_misses``).  Falls back cleanly to pinned wall-clock timing
    if ``perf`` / PMU events are unavailable.
    """
    program_path = _resolve_program_path(program_path)
    milo_bin = Path(milo_bin)
    if not milo_bin.exists():
        milo_bin = _resolve_existing_path(milo_bin)
    pass_plan_path: Optional[Path] = None
    if pass_plan is not None:
        pass_plan_path = Path(pass_plan)
        if not pass_plan_path.is_absolute() and not pass_plan_path.exists():
            pass_plan_path = _resolve_existing_path(pass_plan_path)
    rewrite_path: Optional[Path] = None
    if rewrites_jsonl is not None:
        rewrite_path = Path(rewrites_jsonl)
    elif clif_rewrites is not None:
        if isinstance(clif_rewrites, (str, os.PathLike)):
            rewrite_path = Path(clif_rewrites)
        else:
            rewrite_path = None  # written below after temp dir creation

    repeats = max(1, int(repeats))
    tmp_dir = _make_temp_dir("clif_autotune_measure_", tmp_root)
    mode, events = _detect_perf_mode()
    result: Dict[str, Any] = {
        "program": str(program_path),
        "compiled": False,
        "warnings": [],
        "warnings_clean": False,
        "zero_warnings": False,
        "stdout_identical": False,
        "valid": False,
        "ok": False,
        "stdout": "",
        "mode": mode,
        "cycles_source": "perf_core" if mode == "perf_core" else (
            "perf_generic" if mode == "perf_generic" else "wall_clock_estimated"
        ),
        "cycles": None,
        "instructions": None,
        "branches": None,
        "branch_misses": None,
        "l1_icache_load_misses": None,
        "wall_time_s": None,
        "runs": [],
        "build_time_s": 0.0,
    }
    try:
        if rewrite_path is None and clif_rewrites is not None:
            rewrite_path = tmp_dir / "rewrites.jsonl"
            _write_jsonl(rewrite_path, list(clif_rewrites))  # type: ignore[arg-type]
        if rewrite_path is not None and not rewrite_path.exists():
            raise FileNotFoundError(f"rewrites JSONL not found: {rewrite_path}")

        target_bin = tmp_dir / "target.bin"
        build = _compile_program(
            program_path,
            target_bin,
            milo_bin=milo_bin,
            clif_rewrites_path=rewrite_path,
            pass_plan_path=pass_plan_path,
            cpu=cpu,
            timeout=timeout,
        )
        warnings = list(build["warnings"])
        result["build"] = {
            "cmd": build["cmd"],
            "returncode": build["returncode"],
            "compiled": build["compiled"],
        }
        result["build_time_s"] = round(float(build["build_time_s"]), 4)
        result["warnings"] = warnings
        result["compiled"] = bool(build["compiled"])
        result["warnings_clean"] = bool(build["compiled"] and len(warnings) == 0)
        result["zero_warnings"] = result["warnings_clean"]
        if not build["compiled"]:
            result["error"] = (build["stderr"] or build["stdout"])[-1000:]
            return result

        # Capture baseline stdout if not supplied by caller.
        if expected_stdout is None:
            if rewrite_path is None and pass_plan_path is None:
                expected_stdout = None  # first run defines it below
            else:
                base_bin = tmp_dir / "baseline.bin"
                base_build = _compile_program(
                    program_path,
                    base_bin,
                    milo_bin=milo_bin,
                    clif_rewrites_path=None,
                    pass_plan_path=pass_plan_path,
                    cpu=cpu,
                    timeout=timeout,
                )
                if not base_build["compiled"]:
                    result["error"] = "baseline build failed"
                    result["warnings"] = list(base_build["warnings"])
                    result["warnings_clean"] = False
                    return result
                base_run = subprocess.run(
                    _pin_prefix() + [str(base_bin)],
                    cwd=str(program_path.parent),
                    capture_output=True,
                    text=True,
                    timeout=run_timeout,
                )
                if base_run.returncode != 0:
                    result["error"] = f"baseline run failed rc={base_run.returncode}"
                    return result
                expected_stdout = base_run.stdout or ""

        # Measure `repeats` times with the chosen perf mode.
        runs: List[Dict[str, Any]] = []
        active_mode, active_events = mode, events
        for _ in range(repeats):
            run = _run_binary_once(
                target_bin,
                cwd=program_path.parent,
                mode=active_mode,
                events=active_events,
                timeout=run_timeout,
            )
            runs.append(run)
        if active_mode in ("perf_core", "perf_generic") and not any(
            r.get("ok") for r in runs
        ):
            # Perf was detected but unusable for this run: clean wall fallback.
            active_mode, active_events = "wall_clock", ""
            runs = [
                _run_binary_once(
                    target_bin,
                    cwd=program_path.parent,
                    mode=active_mode,
                    events=active_events,
                    timeout=run_timeout,
                )
                for _ in range(repeats)
            ]
            result["mode"] = active_mode
            result["cycles_source"] = "wall_clock_estimated"

        if expected_stdout is None:
            expected_stdout = runs[0]["stdout"] if runs else ""
        stdout_ok = bool(runs) and all(
            r.get("ok") and r.get("stdout") == expected_stdout for r in runs
        )
        result["stdout"] = runs[0]["stdout"] if runs else ""
        result["stdout_identical"] = bool(stdout_ok)

        ok_runs = [r for r in runs if r.get("ok")]
        if active_mode in ("perf_core", "perf_generic"):
            counters: Dict[str, Optional[float]] = {}
            for key in PERF_EVENT_KEYS:
                vals = [
                    float(r["counters"][key])
                    for r in ok_runs
                    if key in r.get("counters", {})
                ]
                counters[key] = float(statistics.median(vals)) if vals else None
            cycles = counters["cycles"]
        else:
            wall_vals = [float(r["wall_time_s"]) for r in ok_runs]
            wall_med = float(statistics.median(wall_vals)) if wall_vals else None
            counters = {key: None for key in PERF_EVENT_KEYS}
            cycles = (
                wall_med * WALL_CLOCK_CYCLES_PER_SEC if wall_med is not None else None
            )
            counters["cycles"] = cycles
            result["wall_time_s"] = wall_med

        result["cycles"] = counters["cycles"]
        result["instructions"] = counters["instructions"]
        result["branches"] = counters["branches"]
        result["branch_misses"] = counters["branch_misses"]
        result["l1_icache_load_misses"] = counters["l1_icache_load_misses"]
        result["metrics"] = dict(counters)
        wall_ok = [float(r["wall_time_s"]) for r in ok_runs]
        if result.get("wall_time_s") is None:
            result["wall_time_s"] = (
                float(statistics.median(wall_ok)) if wall_ok else None
            )
        result["runs"] = [
            {
                "ok": bool(r.get("ok")),
                "wall_time_s": round(float(r.get("wall_time_s", 0.0)), 6),
                **{
                    k: (float(r["counters"][k]) if k in r.get("counters", {}) else None)
                    for k in PERF_EVENT_KEYS
                },
            }
            for r in runs
        ]
        result["valid"] = bool(
            result["warnings_clean"]
            and result["stdout_identical"]
            and result["cycles"] is not None
            and cycle_positive(result["cycles"])
        )
        result["ok"] = result["valid"]
        return result
    finally:
        _rmtree_retry(tmp_dir)


def cycle_positive(value: Optional[float]) -> bool:
    return value is not None and math.isfinite(float(value)) and float(value) > 0.0


# ---------------------------------------------------------------------------
# Interleaved paired A/B + TopdownL1 microarchitecture telemetry
# ---------------------------------------------------------------------------


_TOPDOWN_METRIC_ALIASES: Dict[str, Tuple[str, ...]] = {
    "retiring": ("tma_retiring", "topdown-retiring", "retiring"),
    "frontend_bound": (
        "tma_frontend_bound",
        "topdown-fe-bound",
        "frontend_bound",
    ),
    "bad_speculation": (
        "tma_bad_speculation",
        "topdown-bad-spec",
        "bad_speculation",
    ),
    "backend_bound": ("tma_backend_bound", "topdown-be-bound", "backend_bound"),
}


def _parse_perf_pct(raw: str) -> Optional[float]:
    s = raw.strip().replace(" ", "")
    if not s or s.lower() == "nan":
        return None
    if "," in s and "." not in s:
        s = s.replace(",", ".")
    else:
        s = s.replace(",", "")
    try:
        v = float(s)
    except ValueError:
        return None
    if not math.isfinite(v):
        return None
    return v


def parse_topdown_l1(text: str) -> Dict[str, float]:
    """Parse `perf stat -M TopdownL1` output into canonical percentage metrics."""
    out: Dict[str, float] = {}
    for line in (text or "").splitlines():
        if "%" not in line:
            continue
        # Metric fraction labels appear after `#` (hardware event names like
        # `topdown-retiring` also appear before `#`, so prefer the `#` suffix).
        metric_part = line.split("#", 1)[1] if "#" in line else line
        low = metric_part.lower()
        key: Optional[str] = None
        for canonical, aliases in _TOPDOWN_METRIC_ALIASES.items():
            if any(a in low for a in aliases):
                key = canonical
                break
        if key is None:
            continue
        m = re.search(r"([0-9]+(?:[.,][0-9]+)?)\s*%", metric_part)
        if not m:
            continue
        val = _parse_perf_pct(m.group(1))
        if val is None:
            continue
        out[key] = val
    return out


def collect_topdown_l1(
    binary_path: Union[str, Path],
    *,
    args: Sequence[str] = (),
    cwd: Optional[Union[str, Path]] = None,
    timeout: float = 120.0,
) -> Optional[Dict[str, Any]]:
    """Run `taskset -c 0 perf stat -M TopdownL1` and report TMAM percentages.

    Returns ``None`` gracefully if `perf`, TopdownL1 metrics, or the binary is
    unavailable on this host.
    """
    perf = shutil.which("perf")
    bin_path = Path(binary_path)
    if perf is None or not bin_path.exists():
        return None
    cmd = _pin_prefix() + [
        perf,
        "stat",
        "-M",
        "TopdownL1",
        "--",
        str(bin_path),
        *[str(a) for a in args],
    ]
    try:
        proc = subprocess.run(
            cmd,
            cwd=str(cwd) if cwd is not None else None,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
    except Exception:
        return None
    parsed = parse_topdown_l1((proc.stderr or "") + "\n" + (proc.stdout or ""))
    if not parsed:
        return None
    result: Dict[str, Any] = {
        "ok": True,
        "metrics": dict(parsed),
        "cmd": cmd,
    }
    labels = {
        "retiring": "Retiring",
        "frontend_bound": "Frontend Bound",
        "bad_speculation": "Bad Speculation",
        "backend_bound": "Backend Bound",
    }
    for key, label in labels.items():
        val = parsed.get(key)
        result[key] = val
        result[f"{key}_pct"] = val
        result[label] = val
    return result


def measure_paired_ab(
    base_bin: Union[str, Path],
    cand_bin: Union[str, Path],
    repeats: int = 9,
    *,
    args: Sequence[str] = (),
    cwd: Optional[Union[str, Path]] = None,
    timeout: float = 120.0,
    warmup: int = 1,
) -> Dict[str, Any]:
    """Strictly interleaved paired A/B measurement on P-core 0.

    Runs ``base, cand, base, cand, ...`` for ``repeats`` pairs, computes per-pair
    ``(base_i - cand_i) / base_i * 100`` % deltas (positive = candidate faster),
    and reports median, IQR, and ``noisy`` (``IQR > 5%``) so transient host load
    cannot silently corrupt rankings.
    """
    base_path = Path(base_bin)
    cand_path = Path(cand_bin)
    repeats_i = max(1, int(repeats))
    if not base_path.exists() or not cand_path.exists():
        return {
            "ok": False,
            "error": f"binary not found: base={base_path} cand={cand_path}",
            "repeats": repeats_i,
            "base_bin": str(base_path),
            "cand_bin": str(cand_path),
            "median_delta_pct": 0.0,
            "iqr_pct": 0.0,
            "noisy": False,
            "paired_deltas_pct": [],
        }
    run_cwd = Path(cwd) if cwd is not None else Path.cwd()
    mode, events = _detect_perf_mode()
    use_perf = mode in ("perf_core", "perf_generic")
    active_mode = mode if use_perf else "wall_clock"
    active_events = events if use_perf else ""

    def _run(binary: Path) -> Dict[str, Any]:
        return _run_binary_once(
            binary,
            cwd=run_cwd,
            mode=active_mode,
            events=active_events,
            timeout=timeout,
        )

    for _ in range(max(0, int(warmup))):
        for binary in (base_path, cand_path):
            r = _run(binary)
            if not r.get("ok"):
                return {
                    "ok": False,
                    "error": f"warmup failed for {binary}: {r.get('error', '')}",
                    "repeats": repeats_i,
                    "base_bin": str(base_path),
                    "cand_bin": str(cand_path),
                    "median_delta_pct": 0.0,
                    "iqr_pct": 0.0,
                    "noisy": False,
                    "paired_deltas_pct": [],
                }

    base_vals: List[float] = []
    cand_vals: List[float] = []
    base_wall: List[float] = []
    cand_wall: List[float] = []
    paired_deltas: List[float] = []
    metric_kind = "cycles" if use_perf else "wall_s"
    for i in range(repeats_i):
        # Strictly interleaved base_i, cand_i on P-core 0.
        rb = _run(base_path)
        rc = _run(cand_path)
        if not rb.get("ok") or not rc.get("ok"):
            return {
                "ok": False,
                "error": (
                    f"run pair {i} failed: base={rb.get('error', '')!r} "
                    f"cand={rc.get('error', '')!r}"
                ),
                "repeats": repeats_i,
                "base_bin": str(base_path),
                "cand_bin": str(cand_path),
                "median_delta_pct": 0.0,
                "iqr_pct": 0.0,
                "noisy": False,
                "paired_deltas_pct": paired_deltas,
            }
        bwall = float(rb.get("wall_time_s", 0.0))
        cwall = float(rc.get("wall_time_s", 0.0))
        base_wall.append(bwall)
        cand_wall.append(cwall)
        bcyc = rb.get("counters", {}).get("cycles")
        ccyc = rc.get("counters", {}).get("cycles")
        if use_perf and cycle_positive(bcyc) and cycle_positive(ccyc):
            bval, cval = float(bcyc), float(ccyc)
        else:
            bval, cval = bwall, cwall
            if use_perf and metric_kind == "cycles":
                metric_kind = "wall_s"
        base_vals.append(bval)
        cand_vals.append(cval)
        if bval > 0.0 and cval is not None:
            paired_deltas.append(100.0 * (bval - cval) / bval)

    if not paired_deltas:
        return {
            "ok": False,
            "error": "no valid paired measurements",
            "repeats": repeats_i,
            "base_bin": str(base_path),
            "cand_bin": str(cand_path),
            "median_delta_pct": 0.0,
            "iqr_pct": 0.0,
            "noisy": False,
            "paired_deltas_pct": [],
        }
    med_delta = float(statistics.median(paired_deltas))
    if len(paired_deltas) >= 2:
        q1, _q2, q3 = statistics.quantiles(paired_deltas, n=4, method="inclusive")
    else:
        q1 = q3 = med_delta
    iqr = float(q3 - q1)
    med_base = float(statistics.median(base_vals))
    med_cand = float(statistics.median(cand_vals))
    overall_pct = 100.0 * (med_base - med_cand) / med_base if med_base > 0 else 0.0
    out: Dict[str, Any] = {
        "ok": True,
        "base_bin": str(base_path),
        "cand_bin": str(cand_path),
        "repeats": len(paired_deltas),
        "metric": metric_kind,
        "measure_mode": active_mode,
        "median_delta_pct": round(med_delta, 4),
        "overall_delta_pct": round(overall_pct, 4),
        "iqr_pct": round(iqr, 4),
        "q1_pct": round(float(q1), 4),
        "q3_pct": round(float(q3), 4),
        "noisy": bool(iqr > 5.0),
        "paired_deltas_pct": [round(d, 4) for d in paired_deltas],
        "base_median": med_base,
        "cand_median": med_cand,
        "base_median_ms": round(float(statistics.median(base_wall)) * 1000.0, 4),
        "cand_median_ms": round(float(statistics.median(cand_wall)) * 1000.0, 4),
    }
    if metric_kind == "cycles":
        out["base_median_cycles"] = med_base
        out["cand_median_cycles"] = med_cand
    return out


# ---------------------------------------------------------------------------
# Profile configs / rewriting
# ---------------------------------------------------------------------------


_PASS_KEY_ALIASES: Tuple[Tuple[str, Tuple[str, ...]], ...] = (
    ("select", ("select", "enable_select")),
    (
        "tag_prop",
        ("tag_prop", "enable_tag_propagation", "enable_dominated", "dominated"),
    ),
    ("loop_hoist", ("loop_hoist", "enable_loop_hoist")),
    ("pow2", ("pow2", "enable_pow2")),
    ("load_cse", ("load_cse", "enable_load_cse")),
    ("licm", ("licm", "enable_licm")),
    ("ovf_elim", ("ovf_elim", "enable_overflow_elim")),
    ("dead_prune", ("dead_prune", "enable_dead_prune")),
    ("signed_pow2", ("signed_pow2", "enable_signed_pow2")),
    ("superblock", ("superblock", "enable_superblock")),
    ("peephole", ("peephole", "enable_peephole")),
    (
        "xblock_load_cse",
        ("xblock_load_cse", "enable_xblock_load_cse", "enable_cross_block_load_cse"),
    ),
)


def _normalize_pass_config(
    cfg: Optional[Dict[str, Any]], *, default_enabled: bool = False
) -> Dict[str, bool]:
    """Return a complete pass mask for any clif_superopt/JEPA config dict.

    Missing keys default to ``default_enabled`` (``False`` for sparse explicit
    masks such as per-function neural configs / ``"skip"``); they are NEVER
    silently defaulted to ``True`` (which previously left `pow2`, `licm`,
    `signed_pow2`, `superblock`, and `peephole` enabled on `"skip"` masks).
    """
    raw = dict(cfg or {})
    keys: List[str] = list(PASS_CONFIG_KEYS)
    if "xblock_load_cse" not in keys:
        keys.append("xblock_load_cse")
    out: Dict[str, bool] = {key: bool(default_enabled) for key in keys}
    for key, aliases in _PASS_KEY_ALIASES:
        if key not in out:
            continue
        for alias in aliases:
            if alias in raw:
                out[key] = bool(raw[alias])
                break
    return {key: bool(out[key]) for key in keys}


def _record_hash(rec: Dict[str, Any]) -> str:
    h = rec.get("clif_hash")
    if h:
        return str(h)
    return sha256_clif_hash(str(rec.get("clif_ir", "")).strip("\n"))


def _original_outputs(records: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Baseline 'rewrite' output (identity replacement) matching rewrite schema."""
    out: List[Dict[str, Any]] = []
    for rec in records:
        ir = str(rec.get("clif_ir", "")).strip("\n")
        out.append(
            {
                "fn_id": rec.get("fn_id", 0),
                "name": str(rec.get("name", "")),
                "clif_hash": _record_hash(rec),
                "clif_ir": ir,
                "rewrites_applied": [],
                "branches_removed": 0,
                "loads_removed": 0,
            }
        )
    return out


def _rewrite_with_per_fn(
    records: Sequence[Dict[str, Any]],
    per_fn_config: Optional[Dict[str, Dict[str, bool]]],
    *,
    workers: int = 1,
) -> List[Dict[str, Any]]:
    if per_fn_config is None:
        return _original_outputs(records)
    return rewrite_clif_records(
        list(records), workers=workers, per_fn_config=per_fn_config
    )


def _effective_config_map(
    records: Sequence[Dict[str, Any]],
    profile_name: str,
    profile_per_fn: Optional[Dict[str, Dict[str, bool]]],
) -> Dict[str, Dict[str, bool]]:
    hashes = [_record_hash(r) for r in records]
    if profile_name == "baseline":
        base = dict(BASELINE_PASS_CONFIG)
        return {h: dict(base) for h in hashes}
    if profile_name in PROFILE_CONFIGS:
        cfg = dict(PROFILE_CONFIGS[profile_name])
        return {h: dict(cfg) for h in hashes}
    # jepa_guided / per-function profile
    out: Dict[str, Dict[str, bool]] = {}
    source = profile_per_fn or {}
    for h in hashes:
        out[h] = _normalize_pass_config(source.get(h))
    return out


def load_program_clif_records(
    program_path: Union[str, Path],
    *,
    program_name: Optional[str] = None,
    clif_jsonl: Optional[Union[str, Path]] = None,
    corpus_dir: Optional[Union[str, Path]] = None,
    milo_bin: Union[str, Path] = DEFAULT_MILO_BIN,
    cpu: Optional[str] = "native",
    tmp_root: Union[str, Path] = DEFAULT_TMP_ROOT,
    timeout: float = 180.0,
) -> List[Dict[str, Any]]:
    """Load CLIF records for one Milo program from the deterministic corpus.

    Search order: explicit ``clif_jsonl``, worktree/main-repo
    ``data/milo_clif_3c83887/<label>.jsonl``, ``*_all12`` corpus, then a fresh
    ``milo build --dump-clif`` into ``/storage/tmp`` (cleaned up in ``finally``).
    """
    if clif_jsonl is not None:
        p = Path(clif_jsonl)
        if not p.exists() and not p.is_absolute():
            p = _resolve_existing_path(p)
        return [
            json.loads(line)
            for line in p.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]

    prog_path = _resolve_program_path(program_path)
    label = _program_label(prog_path, program_name)

    search_dirs: List[Path] = []
    if corpus_dir is not None:
        search_dirs.append(Path(corpus_dir))
    for root in (REPO_ROOT, MAIN_REPO):
        search_dirs.extend(
            [
                root / "data" / "milo_clif_3c83887",
                root / "data" / "milo_clif_3c83887_all12",
            ]
        )
    for d in search_dirs:
        cand = d / f"{label}.jsonl"
        if cand.exists():
            return [
                json.loads(line)
                for line in cand.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]

    # Fallback: harvest directly from the Milo binary into /storage/tmp.
    milo_bin = Path(milo_bin)
    if not milo_bin.exists():
        milo_bin = _resolve_existing_path(milo_bin)
    tmp_dir = _make_temp_dir("clif_autotune_dump_", tmp_root)
    try:
        dump_path = tmp_dir / f"{label}.jsonl"
        cmd = [
            str(milo_bin),
            "build",
            prog_path.name,
            "--dump-clif",
            str(dump_path),
            "-o",
            str(tmp_dir / "dump.bin"),
        ]
        if cpu:
            cmd.extend(["--cpu", str(cpu)])
        proc = subprocess.run(
            cmd,
            cwd=str(prog_path.parent),
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        if proc.returncode != 0 or not dump_path.exists():
            raise RuntimeError(
                f"failed to dump CLIF for {prog_path}: {(proc.stderr or proc.stdout)[-1000:]}"
            )
        return [
            json.loads(line)
            for line in dump_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    finally:
        _rmtree_retry(tmp_dir)


# ---------------------------------------------------------------------------
# Preference pair generation
# ---------------------------------------------------------------------------


def _pct_reduction(loser_val: Optional[float], winner_val: Optional[float]) -> float:
    if loser_val is None or winner_val is None:
        return 0.0
    lo = float(loser_val)
    wi = float(winner_val)
    if lo == 0.0:
        return 0.0
    return round(100.0 * (lo - wi) / abs(lo), 6)


def make_hardware_preference_pairs(
    winner_metrics: Dict[str, Any],
    loser_metrics: Dict[str, Any],
    winner_profile: str,
    loser_profile: str,
    winner_outputs: Sequence[Dict[str, Any]],
    loser_outputs: Sequence[Dict[str, Any]],
    records: Sequence[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Build real hardware preference pairs for functions differing between configs.

    Each pair carries the original function's ``clif_hash``/``clif_ir`` plus the
    real measured program-level deltas (positive = winner reduction in percent).
    Only functions whose rewritten CLIF differs between winner and loser are
    emitted, so the benefit head receives hardware-grounded signal tied to actual
    transform decisions rather than unrelated functions.
    """
    delta_cycles = _pct_reduction(
        loser_metrics.get("cycles"), winner_metrics.get("cycles")
    )
    delta_brmiss = _pct_reduction(
        loser_metrics.get("branch_misses"), winner_metrics.get("branch_misses")
    )
    delta_insns = _pct_reduction(
        loser_metrics.get("instructions"), winner_metrics.get("instructions")
    )
    if not (
        delta_cycles > 0.0 or delta_brmiss > 0.0 or delta_insns > 0.0
    ):
        return []

    # Match outputs to records by position (rewrite_clif_records preserves order).
    n = min(len(records), len(winner_outputs), len(loser_outputs))
    pairs: List[Dict[str, Any]] = []
    seen: set = set()
    for i in range(n):
        rec = records[i]
        w_out = winner_outputs[i]
        l_out = loser_outputs[i]
        w_ir = str(w_out.get("clif_ir", "")).strip("\n")
        l_ir = str(l_out.get("clif_ir", "")).strip("\n")
        if w_ir == l_ir:
            continue
        clif_hash = _record_hash(rec)
        orig_ir = str(rec.get("clif_ir", "")).strip("\n")
        key = (clif_hash, winner_profile, loser_profile)
        if key in seen:
            continue
        seen.add(key)
        pairs.append(
            {
                "clif_hash": clif_hash,
                "clif_ir": orig_ir,
                "winner_profile": str(winner_profile),
                "loser_profile": str(loser_profile),
                "delta_cycles_pct": float(delta_cycles),
                "delta_brmiss_pct": float(delta_brmiss),
                "delta_insns_pct": float(delta_insns),
            }
        )
    return pairs


def _hardware_improved(cand: Dict[str, Any], best: Dict[str, Any]) -> bool:
    """True if candidate strictly reduces measured cycles or branch misses."""
    if not cand.get("valid"):
        return False
    c_cyc = cand.get("cycles")
    b_cyc = best.get("cycles")
    if cycle_positive(c_cyc) and cycle_positive(b_cyc) and float(c_cyc) < float(b_cyc):
        return True
    c_bm = cand.get("branch_misses")
    b_bm = best.get("branch_misses")
    if c_bm is not None and b_bm is not None and float(c_bm) < float(b_bm):
        return True
    return False


def _ranking_better(cand: Dict[str, Any], best: Dict[str, Any]) -> bool:
    """Total ordering used to pick the best profile (cycles, then branch misses)."""
    if not cand.get("valid"):
        return False
    if not best.get("valid"):
        return True
    c_cyc = cand.get("cycles")
    b_cyc = best.get("cycles")
    if c_cyc is not None and b_cyc is not None and float(c_cyc) != float(b_cyc):
        return float(c_cyc) < float(b_cyc)
    c_bm = cand.get("branch_misses")
    b_bm = best.get("branch_misses")
    if c_bm is not None and b_bm is not None and float(c_bm) != float(b_bm):
        return float(c_bm) < float(b_bm)
    c_in = cand.get("instructions")
    b_in = best.get("instructions")
    if c_in is not None and b_in is not None:
        return float(c_in) < float(b_in)
    return False


def _summary_of_measurement(
    meas: Dict[str, Any], baseline: Optional[Dict[str, Any]] = None
) -> Dict[str, Any]:
    out = {
        "valid": bool(meas.get("valid")),
        "compiled": bool(meas.get("compiled")),
        "warnings_clean": bool(meas.get("warnings_clean")),
        "zero_warnings": bool(meas.get("warnings_clean")),
        "stdout_identical": bool(meas.get("stdout_identical")),
        "warnings": list(meas.get("warnings", [])),
        "mode": meas.get("mode"),
        "cycles": meas.get("cycles"),
        "instructions": meas.get("instructions"),
        "branches": meas.get("branches"),
        "branch_misses": meas.get("branch_misses"),
        "l1_icache_load_misses": meas.get("l1_icache_load_misses"),
        "wall_time_s": meas.get("wall_time_s"),
    }
    if baseline is not None:
        out["delta_cycles_pct"] = _pct_reduction(
            baseline.get("cycles"), meas.get("cycles")
        )
        out["delta_brmiss_pct"] = _pct_reduction(
            baseline.get("branch_misses"), meas.get("branch_misses")
        )
        out["delta_insns_pct"] = _pct_reduction(
            baseline.get("instructions"), meas.get("instructions")
        )
    return out


# ---------------------------------------------------------------------------
# Autotuning search
# ---------------------------------------------------------------------------


def autotune_program(
    program_path: Union[str, Path],
    *,
    program_name: Optional[str] = None,
    records: Optional[Sequence[Dict[str, Any]]] = None,
    clif_jsonl: Optional[Union[str, Path]] = None,
    ckpt_path: Union[str, Path] = DEFAULT_CKPT,
    milo_bin: Union[str, Path] = DEFAULT_MILO_BIN,
    pass_plan: Optional[Union[str, Path]] = None,
    cpu: Optional[str] = "native",
    top_k_fns: int = 8,
    rewrites_out: Optional[Union[str, Path]] = None,
    repeats: int = 3,
    workers: int = 1,
    tmp_root: Union[str, Path] = DEFAULT_TMP_ROOT,
    timeout: float = 180.0,
    run_timeout: float = 120.0,
) -> Dict[str, Any]:
    """Per-program CLIF profile search + greedy hot-function ablation on real hardware."""
    t_start = time.perf_counter()
    prog = _resolve_program_path(program_path)
    milo_bin = Path(milo_bin)
    if not milo_bin.exists():
        milo_bin = _resolve_existing_path(milo_bin)
    label = _program_label(prog, program_name)

    if records is None:
        records = load_program_clif_records(
            prog,
            program_name=label,
            clif_jsonl=clif_jsonl,
            milo_bin=milo_bin,
            cpu=cpu,
            tmp_root=tmp_root,
            timeout=timeout,
        )
    records = [dict(r) for r in records]
    if not records:
        raise ValueError(f"no CLIF records for program {prog}")

    ckpt_resolved: Optional[Path]
    try:
        ckpt_resolved = _resolve_existing_path(ckpt_path)
    except FileNotFoundError:
        ckpt_resolved = None

    tmp_dir = _make_temp_dir("clif_autotune_search_", tmp_root)
    measurement_cache: Dict[str, Dict[str, Any]] = {}
    profile_results: Dict[str, Dict[str, Any]] = {}
    profile_outputs: Dict[str, List[Dict[str, Any]]] = {}
    profile_per_fn: Dict[str, Optional[Dict[str, Dict[str, bool]]]] = {}
    profile_payload: Dict[str, str] = {}
    profile_measure_raw: Dict[str, Dict[str, Any]] = {}
    preference_pairs: List[Dict[str, Any]] = []

    def _measure_payload(
        payload_hash: str,
        rewrite_path: Optional[Path],
        expected_stdout: Optional[str],
    ) -> Dict[str, Any]:
        if payload_hash in measurement_cache:
            return copy.deepcopy(measurement_cache[payload_hash])
        meas = measure_clif_config(
            prog,
            rewrites_jsonl=rewrite_path,
            milo_bin=milo_bin,
            pass_plan=pass_plan,
            cpu=cpu,
            expected_stdout=expected_stdout,
            repeats=repeats,
            tmp_root=tmp_root,
            timeout=timeout,
            run_timeout=run_timeout,
        )
        measurement_cache[payload_hash] = copy.deepcopy(meas)
        return meas

    try:
        # --- Baseline ------------------------------------------------------
        base_outputs = _original_outputs(records)
        base_payload = _canonical_rewrite_payload(base_outputs)
        baseline_meas = _measure_payload(base_payload, None, None)
        profile_outputs["baseline"] = base_outputs
        profile_payload["baseline"] = base_payload
        profile_per_fn["baseline"] = _effective_config_map(records, "baseline", None)
        profile_measure_raw["baseline"] = baseline_meas
        profile_results["baseline"] = _summary_of_measurement(baseline_meas)
        if not baseline_meas.get("valid"):
            return {
                "program": label,
                "program_path": str(prog),
                "baseline": profile_results["baseline"],
                "profiles": profile_results,
                "best_profile": "baseline",
                "best": profile_results["baseline"],
                "best_metrics": {},
                "improvement": {"cycles_pct": 0.0, "brmiss_pct": 0.0, "insns_pct": 0.0},
                "ablation": [],
                "preference_pairs": [],
                "rewrites_out": None,
                "error": "baseline measurement invalid",
                "elapsed_s": round(time.perf_counter() - t_start, 3),
            }
        expected_stdout = baseline_meas["stdout"]

        # --- Fixed profiles + JEPA-guided profile -------------------------
        jepa_per_fn: Optional[Dict[str, Dict[str, bool]]] = None
        if ckpt_resolved is not None:
            raw_per_fn = score_clif_functions(str(ckpt_resolved), records)
            jepa_per_fn = {
                _record_hash(rec): _normalize_pass_config(raw_per_fn.get(_record_hash(rec)))
                for rec in records
            }
        else:
            print(
                f"[clif-autotune] warning: checkpoint {ckpt_path} missing; skipping jepa_guided",
                flush=True,
            )

        for pname in PROFILE_ORDER:
            if pname == "baseline":
                continue
            if pname == "jepa_guided" and jepa_per_fn is None:
                continue
            if pname == "jepa_guided":
                per_fn = {
                    _record_hash(rec): dict(jepa_per_fn[_record_hash(rec)])
                    for rec in records
                }
                outputs = _rewrite_with_per_fn(records, per_fn, workers=workers)
            else:
                cfg = dict(PROFILE_CONFIGS[pname])
                per_fn = {_record_hash(rec): dict(cfg) for rec in records}
                outputs = _rewrite_with_per_fn(records, per_fn, workers=workers)
            payload_hash = _canonical_rewrite_payload(outputs)
            rw_path = tmp_dir / f"rewrites_{pname}.jsonl"
            if payload_hash == base_payload:
                # No effective change: reuse baseline conditions; still write
                # the JSONL so the profile is directly usable.
                _write_jsonl(rw_path, outputs)
            else:
                _write_jsonl(rw_path, outputs)
            meas = _measure_payload(payload_hash, rw_path, expected_stdout)
            profile_outputs[pname] = outputs
            profile_per_fn[pname] = per_fn
            profile_payload[pname] = payload_hash
            profile_measure_raw[pname] = meas
            profile_results[pname] = _summary_of_measurement(meas, baseline_meas)

        # --- Choose best profile ------------------------------------------
        best_name = "baseline"
        best_meas = baseline_meas
        best_outputs = base_outputs
        best_per_fn = profile_per_fn["baseline"]
        best_payload = base_payload
        for pname in PROFILE_ORDER:
            if pname not in profile_measure_raw:
                continue
            meas = profile_measure_raw[pname]
            if pname == "baseline":
                continue
            if _ranking_better(meas, best_meas):
                best_name = pname
                best_meas = meas
                best_outputs = profile_outputs[pname]
                best_per_fn = {
                    _record_hash(rec): dict(
                        (profile_per_fn[pname] or {}).get(
                            _record_hash(rec), BASELINE_PASS_CONFIG
                        )
                    )
                    for rec in records
                }
                best_payload = profile_payload[pname]

        # Profile-level real hardware preference pairs (all ordered pairs where
        # one profile is strictly better on cycles/branch-misses/deltas).
        valid_profile_names = [
            p
            for p in PROFILE_ORDER
            if p in profile_measure_raw and profile_measure_raw[p].get("valid")
        ]
        for i, p_win in enumerate(valid_profile_names):
            for p_lose in valid_profile_names:
                if p_win == p_lose:
                    continue
                w_meas = profile_measure_raw[p_win]
                l_meas = profile_measure_raw[p_lose]
                if not _ranking_better(w_meas, l_meas):
                    continue
                d_cyc = _pct_reduction(l_meas.get("cycles"), w_meas.get("cycles"))
                d_bm = _pct_reduction(
                    l_meas.get("branch_misses"), w_meas.get("branch_misses")
                )
                d_in = _pct_reduction(
                    l_meas.get("instructions"), w_meas.get("instructions")
                )
                if not (d_cyc > 0.0 or d_bm > 0.0 or d_in > 0.0):
                    continue
                pairs = make_hardware_preference_pairs(
                    w_meas,
                    l_meas,
                    p_win,
                    p_lose,
                    profile_outputs[p_win],
                    profile_outputs[p_lose],
                    records,
                )
                existing = {
                    (
                        p["clif_hash"],
                        p["winner_profile"],
                        p["loser_profile"],
                    )
                    for p in preference_pairs
                }
                for pr in pairs:
                    key = (
                        pr["clif_hash"],
                        pr["winner_profile"],
                        pr["loser_profile"],
                    )
                    if key not in existing:
                        preference_pairs.append(pr)
                        existing.add(key)

        # --- Greedy hot-function ablation / coordinate descent ------------
        # Rank unique functions by size (hottest proxy: largest CLIF body).
        def _size_key(rec: Dict[str, Any]) -> Tuple[int, int, int, str]:
            ni = rec.get("num_insts")
            if ni is None:
                ni = rec.get("insts")
            if ni is None:
                ni = str(rec.get("clif_ir", "")).count("\n")
            cb = rec.get("code_bytes", 0)
            try:
                ni_i = int(ni)
            except Exception:
                ni_i = 0
            try:
                cb_i = int(cb)
            except Exception:
                cb_i = 0
            return (ni_i, cb_i, len(str(rec.get("clif_ir", ""))), str(rec.get("name", "")))

        sorted_recs = sorted(records, key=_size_key, reverse=True)
        hot_records: List[Dict[str, Any]] = []
        seen_hot: set = set()
        for rec in sorted_recs:
            h = _record_hash(rec)
            if h in seen_hot:
                continue
            seen_hot.add(h)
            hot_records.append(rec)
            if len(hot_records) >= max(0, int(top_k_fns)):
                break

        current_configs = {
            _record_hash(rec): dict(
                best_per_fn.get(_record_hash(rec), BASELINE_PASS_CONFIG)
            )
            for rec in records
        }
        current_outputs = best_outputs
        current_meas = best_meas
        current_name = best_name
        current_payload = best_payload
        ablation_log: List[Dict[str, Any]] = []

        for rec in hot_records:
            h = _record_hash(rec)
            fn_name = str(rec.get("name", h))
            for knob in ("select", "loop_hoist"):
                old_cfg = dict(current_configs.get(h, BASELINE_PASS_CONFIG))
                new_cfg = dict(old_cfg)
                new_cfg[knob] = not bool(old_cfg.get(knob, False))
                trial_configs = {
                    k: dict(v) for k, v in current_configs.items()
                }
                trial_configs[h] = new_cfg
                trial_outputs = _rewrite_with_per_fn(
                    records, trial_configs, workers=workers
                )
                trial_payload = _canonical_rewrite_payload(trial_outputs)
                if trial_payload == current_payload:
                    ablation_log.append(
                        {
                            "function": fn_name,
                            "clif_hash": h,
                            "knob": knob,
                            "new_value": bool(new_cfg[knob]),
                            "accepted": False,
                            "reason": "no_ir_change",
                        }
                    )
                    continue
                trial_name = (
                    f"ablate:{fn_name}:{knob}="
                    f"{'on' if new_cfg[knob] else 'off'}"
                )
                trial_rw_path = tmp_dir / f"trial_{len(ablation_log)}.jsonl"
                _write_jsonl(trial_rw_path, trial_outputs)
                trial_meas = _measure_payload(
                    trial_payload, trial_rw_path, expected_stdout
                )
                improved = bool(
                    trial_meas.get("valid")
                    and trial_meas.get("warnings_clean")
                    and trial_meas.get("stdout_identical")
                    and _hardware_improved(trial_meas, current_meas)
                )
                entry: Dict[str, Any] = {
                    "function": fn_name,
                    "clif_hash": h,
                    "knob": knob,
                    "new_value": bool(new_cfg[knob]),
                    "accepted": improved,
                    "valid": bool(trial_meas.get("valid")),
                    "warnings_clean": bool(trial_meas.get("warnings_clean")),
                    "stdout_identical": bool(trial_meas.get("stdout_identical")),
                    "delta_cycles_pct": _pct_reduction(
                        current_meas.get("cycles"), trial_meas.get("cycles")
                    ),
                    "delta_brmiss_pct": _pct_reduction(
                        current_meas.get("branch_misses"),
                        trial_meas.get("branch_misses"),
                    ),
                    "delta_insns_pct": _pct_reduction(
                        current_meas.get("instructions"),
                        trial_meas.get("instructions"),
                    ),
                }
                ablation_log.append(entry)
                if improved:
                    # Emit real hardware preference pair for the changed function(s).
                    pairs = make_hardware_preference_pairs(
                        trial_meas,
                        current_meas,
                        trial_name,
                        current_name,
                        trial_outputs,
                        current_outputs,
                        records,
                    )
                    preference_pairs.extend(pairs)
                    current_configs = trial_configs
                    current_outputs = trial_outputs
                    current_meas = trial_meas
                    current_name = trial_name
                    current_payload = trial_payload
                    best_name = trial_name
                    best_meas = trial_meas
                    best_outputs = trial_outputs
                    best_per_fn = current_configs
                    best_payload = trial_payload

        # --- Write best verified --clif-rewrites JSONL ---------------------
        rewrites_path: Optional[Path] = None
        if rewrites_out is not None:
            rewrites_path = _write_jsonl(rewrites_out, best_outputs)

        best_summary = _summary_of_measurement(best_meas, baseline_meas)
        result = {
            "program": label,
            "program_path": str(prog),
            "measure_mode": baseline_meas.get("mode"),
            "n_records": len(records),
            "top_k_fns": int(top_k_fns),
            "hot_functions": [
                {
                    "name": str(r.get("name", "")),
                    "clif_hash": _record_hash(r),
                    "size": _size_key(r)[:3],
                }
                for r in hot_records
            ],
            "baseline": profile_results["baseline"],
            "profiles": profile_results,
            "best_profile": best_name,
            "best": best_summary,
            "best_metrics": {
                k: best_meas.get(k)
                for k in (
                    "cycles",
                    "instructions",
                    "branches",
                    "branch_misses",
                    "l1_icache_load_misses",
                    "wall_time_s",
                )
            },
            "improvement": {
                "cycles_pct": _pct_reduction(
                    baseline_meas.get("cycles"), best_meas.get("cycles")
                ),
                "brmiss_pct": _pct_reduction(
                    baseline_meas.get("branch_misses"),
                    best_meas.get("branch_misses"),
                ),
                "insns_pct": _pct_reduction(
                    baseline_meas.get("instructions"),
                    best_meas.get("instructions"),
                ),
            },
            "ablation": ablation_log,
            "preference_pairs": preference_pairs,
            "rewrites_out": str(rewrites_path) if rewrites_path is not None else None,
            "elapsed_s": round(time.perf_counter() - t_start, 3),
        }
        return result
    finally:
        _rmtree_retry(tmp_dir)


# ---------------------------------------------------------------------------
# Frozen-backbone hardware reward fine-tuning of CLIF-JEPA benefit_head
# ---------------------------------------------------------------------------


def _preference_targets(
    pair: Dict[str, Any],
) -> Tuple[float, float, float, float]:
    """Map real hardware deltas to benefit-head labels & scalar reward.

    Returns ``(cycles_reduction_ratio, branch_reduction_ratio, impact_target,
    scalar_reward)`` in ``[0, 1]``.
    """
    d_cyc = float(pair.get("delta_cycles_pct", 0.0) or 0.0)
    d_brm = float(pair.get("delta_brmiss_pct", 0.0) or 0.0)
    d_ins = float(pair.get("delta_insns_pct", 0.0) or 0.0)
    cyc_ratio = max(0.0, min(1.0, d_cyc / 100.0))
    brm_ratio = max(0.0, min(1.0, d_brm / 100.0))
    # Soft high-impact target: >=2% cycle reduction or >=5% branch-miss
    # reduction saturates at 1.0.
    impact = max(
        0.0,
        min(1.0, max(d_cyc / 2.0, d_brm / 5.0, d_ins / 4.0)),
    )
    reward = cyc_ratio + 0.5 * brm_ratio + 0.25 * impact
    return cyc_ratio, brm_ratio, impact, reward


@torch.no_grad()
def _eval_hardware_head(
    head: nn.Module,
    z: torch.Tensor,
    targets: torch.Tensor,
    rewards: torch.Tensor,
) -> Dict[str, float]:
    head.eval()
    out = head(z)
    code_pred = out["code_reduction_ratio"].detach().cpu().numpy()
    br_pred = out["branch_reduction_ratio"].detach().cpu().numpy()
    prob = out["high_impact_prob"].detach().cpu().numpy()
    tgt = targets.detach().cpu().numpy()
    rew = rewards.detach().cpu().numpy()
    util_pred = code_pred + 0.5 * br_pred + 0.25 * prob
    util_tgt = rew
    n = len(tgt)
    acc = 0.0
    if n >= 2:
        td = util_tgt[:, None] - util_tgt[None, :]
        pd = util_pred[:, None] - util_pred[None, :]
        mask = np.abs(td) > 1e-4
        if bool(mask.any()):
            acc = float(((pd > 0) == (td > 0))[mask].mean())
    return {
        "n": int(n),
        "cycles_ratio_mae": float(np.abs(code_pred - tgt[:, 0]).mean()) if n else 0.0,
        "brmiss_ratio_mae": float(np.abs(br_pred - tgt[:, 1]).mean()) if n else 0.0,
        "impact_mae": float(np.abs(prob - tgt[:, 2]).mean()) if n else 0.0,
        "pairwise_acc": acc,
    }


def finetune_clif_jepa_from_hardware(
    preference_pairs: Sequence[Dict[str, Any]],
    *,
    ckpt_path: Union[str, Path] = DEFAULT_CKPT,
    out_ckpt: Union[str, Path] = DEFAULT_HW_CKPT_OUT,
    out_report: Optional[Union[str, Path]] = None,
    steps: int = 120,
    lr: float = 5e-4,
    batch_size: int = 32,
    device: Optional[Union[str, torch.device]] = None,
    seed: int = 42,
    max_pairs: Optional[int] = None,
) -> Dict[str, Any]:
    """Fine-tune only CLIF-JEPA ``benefit_head`` from real hardware rewards.

    Freezes the ``ElasticLoopedV5Backbone`` (precomputing embeddings once), maps
    real hardware ``delta_cycles_pct`` / ``delta_brmiss_pct`` to benefit targets,
    adds a hardware-reward pairwise ranking loss, saves the updated checkpoint in
    the exact format expected by ``score_clif_functions``, and writes a JSON
    report.
    """
    t0 = time.perf_counter()
    pairs = [dict(p) for p in preference_pairs]
    if not pairs:
        raise ValueError("preference_pairs must be non-empty")
    for required in (
        "clif_hash",
        "clif_ir",
        "winner_profile",
        "loser_profile",
        "delta_cycles_pct",
        "delta_brmiss_pct",
        "delta_insns_pct",
    ):
        missing = [i for i, p in enumerate(pairs) if required not in p]
        if missing:
            raise KeyError(
                f"preference pair missing {required!r} at indices {missing[:5]}"
            )
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    dev = _resolve_device(device)

    resolved_ckpt = _resolve_existing_path(ckpt_path)
    model, tokenizer, ckpt = _load_clif_jepa_model(resolved_ckpt, dev)
    model.eval()
    # Freeze everything, then unfreeze only benefit_head.
    for param in model.parameters():
        param.requires_grad = False
    for param in model.benefit_head.parameters():
        param.requires_grad = True
    backbone_before = {
        k: v.detach().cpu().clone()
        for k, v in model.backbone.state_dict().items()
    }
    head_before = {
        k: v.detach().cpu().clone()
        for k, v in model.benefit_head.state_dict().items()
    }

    if max_pairs is not None and max_pairs > 0 and len(pairs) > max_pairs:
        rng = random.Random(seed)
        idx = sorted(rng.sample(range(len(pairs)), int(max_pairs)))
        pairs = [pairs[i] for i in idx]

    token_lists = [
        tokenizer.encode(str(p.get("clif_ir", "")).strip("\n")) for p in pairs
    ]
    targets_list: List[List[float]] = []
    rewards_list: List[float] = []
    for p in pairs:
        cyc_r, brm_r, impact, reward = _preference_targets(p)
        targets_list.append([cyc_r, brm_r, impact])
        rewards_list.append(reward)
    targets = torch.tensor(targets_list, dtype=torch.float32, device=dev)
    rewards = torch.tensor(rewards_list, dtype=torch.float32, device=dev)

    # Frozen backbone embeddings are computed once.
    z_chunks: List[torch.Tensor] = []
    with torch.no_grad():
        for start in range(0, len(token_lists), 64):
            chunk = token_lists[start : start + 64]
            x = _pad_seqs(chunk, dev)
            z = model.backbone.encode(
                x, num_loops=model.cfg.enc_min_loops
            )["z"]
            z_chunks.append(z.detach().float())
    z_all = torch.cat(z_chunks, dim=0)

    metrics_before = _eval_hardware_head(
        model.benefit_head, z_all, targets, rewards
    )

    params = [p for p in model.benefit_head.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=float(lr), weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=max(1, int(steps))
    )
    n = len(pairs)
    bs = max(1, min(int(batch_size), n))
    gen = torch.Generator(device=dev)
    gen.manual_seed(int(seed))
    first_loss: Optional[float] = None
    last_loss = 0.0
    for step in range(1, int(steps) + 1):
        model.eval()
        model.benefit_head.train()
        idx = torch.randint(0, n, (bs,), generator=gen, device=dev)
        z_b = z_all.index_select(0, idx)
        t_b = targets.index_select(0, idx)
        r_b = rewards.index_select(0, idx)
        out = model.benefit_head(z_b)
        loss_ratios = F.smooth_l1_loss(
            out["code_reduction_ratio"], t_b[:, 0], beta=1.0
        ) + F.smooth_l1_loss(
            out["branch_reduction_ratio"], t_b[:, 1], beta=1.0
        )
        loss_cls = F.binary_cross_entropy_with_logits(
            out["high_impact_logit"], t_b[:, 2]
        )
        util_pred = (
            out["code_reduction_ratio"]
            + 0.5 * out["branch_reduction_ratio"]
            + 0.25 * out["high_impact_prob"]
        )
        # Hardware DPO-style pairwise ranking over real reward orderings.
        td = r_b.unsqueeze(1) - r_b.unsqueeze(0)
        pd = util_pred.unsqueeze(1) - util_pred.unsqueeze(0)
        mask = td.abs() >= 1e-4
        if bool(mask.any().item()):
            signs = torch.sign(td[mask])
            loss_rank = F.softplus(-(pd[mask] * signs)).mean()
        else:
            loss_rank = util_pred.sum() * 0.0
        loss = loss_ratios + loss_cls + 0.5 * loss_rank
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
        lv = float(loss.item())
        if first_loss is None:
            first_loss = lv
        last_loss = lv
        if step == 1 or step == int(steps) or step % max(1, int(steps) // 4) == 0:
            print(
                f"  [clif-hw-dpo step {step:4d}/{steps}] loss={lv:.4f} "
                f"ratios={float(loss_ratios.item()):.4f} "
                f"cls={float(loss_cls.item()):.4f} "
                f"rank={float(loss_rank.item()):.4f} "
                f"elapsed={time.perf_counter() - t0:.1f}s",
                flush=True,
            )

    model.eval()
    metrics_after = _eval_hardware_head(
        model.benefit_head, z_all, targets, rewards
    )

    backbone_unchanged = all(
        torch.equal(backbone_before[k], v.detach().cpu())
        for k, v in model.backbone.state_dict().items()
    )
    head_changed = any(
        not torch.equal(head_before[k], v.detach().cpu())
        for k, v in model.benefit_head.state_dict().items()
    )
    if not backbone_unchanged:
        raise AssertionError("frozen backbone changed during hardware fine-tuning")

    out_path = Path(out_ckpt)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    report_path = (
        Path(out_report)
        if out_report is not None
        else out_path.with_name(f"{out_path.stem}_report.json")
    )
    report = {
        "ckpt_path": str(resolved_ckpt),
        "out_ckpt": str(out_path),
        "n_pairs": len(pairs),
        "steps": int(steps),
        "lr": float(lr),
        "batch_size": int(batch_size),
        "device": str(dev),
        "frozen_backbone": True,
        "backbone_unchanged": bool(backbone_unchanged),
        "head_changed": bool(head_changed),
        "trainable_params": int(sum(p.numel() for p in params)),
        "initial_loss": float(first_loss if first_loss is not None else 0.0),
        "final_loss": float(last_loss),
        "metrics_before": metrics_before,
        "metrics_after": metrics_after,
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "report_out": str(report_path),
    }

    # Update checkpoint in the exact schema `_load_clif_jepa_model` and
    # `score_clif_functions` expect.
    new_ckpt = dict(ckpt)
    new_ckpt["backbone_state_dict"] = {
        k: v.detach().cpu() for k, v in model.backbone.state_dict().items()
    }
    new_ckpt["cost_head_state_dict"] = {
        k: v.detach().cpu() for k, v in model.cost_head.state_dict().items()
    }
    new_ckpt["rewrite_jepa_state_dict"] = {
        k: v.detach().cpu() for k, v in model.rewrite_jepa.state_dict().items()
    }
    new_ckpt["benefit_head_state_dict"] = {
        k: v.detach().cpu() for k, v in model.benefit_head.state_dict().items()
    }
    new_ckpt["model_state_dict"] = {
        k: v.detach().cpu() for k, v in model.state_dict().items()
    }
    new_ckpt["hardware_finetune"] = {
        k: v
        for k, v in report.items()
        if k not in ("metrics_before", "metrics_after")
    }
    new_ckpt["hardware_finetune"]["metrics_before"] = metrics_before
    new_ckpt["hardware_finetune"]["metrics_after"] = metrics_after
    torch.save(new_ckpt, out_path)

    report["out_ckpt_saved"] = out_path.exists()
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(
        f"[clif-hw-dpo] saved {out_path} ({len(pairs)} pairs, "
        f"backbone_unchanged={backbone_unchanged}, head_changed={head_changed}) "
        f"-> report {report_path}",
        flush=True,
    )
    return report


# ---------------------------------------------------------------------------
# Human-readable table + CLI
# ---------------------------------------------------------------------------


def format_autotune_table(result: Dict[str, Any]) -> str:
    lines = [
        f"=== CLIF Autotune Hardware Counter Table: {result.get('program')} "
        f"(mode={result.get('measure_mode')}, n={result.get('n_records')}) ==="
    ]
    header = (
        f"{'Profile':<34} | {'Valid':>5} | {'Cycles':>12} | "
        f"{'dCyc%':>8} | {'BranchMiss':>10} | {'dBrM%':>8} | "
        f"{'Insns':>12} | {'dIns%':>8} | {'Warn':>4} | {'Stdout':>6}"
    )
    lines.append(header)
    lines.append("-" * len(header))
    profiles = result.get("profiles", {})
    order = [p for p in PROFILE_ORDER if p in profiles]
    best_name = result.get("best_profile")
    if best_name and best_name not in order:
        order.append(best_name)

    def _fmt(v: Any, width: int) -> str:
        if v is None:
            return f"{'n/a':>{width}}"
        if isinstance(v, float):
            return f"{v:>{width},.0f}" if abs(v) >= 10 else f"{v:>{width}.4f}"
        return f"{str(v):>{width}}"

    def _row(name: str, s: Dict[str, Any]) -> str:
        return (
            f"{name[:34]:<34} | {str(bool(s.get('valid'))):>5} | "
            f"{_fmt(s.get('cycles'), 12)} | "
            f"{s.get('delta_cycles_pct', 0.0):>8.2f} | "
            f"{_fmt(s.get('branch_misses'), 10)} | "
            f"{s.get('delta_brmiss_pct', 0.0):>8.2f} | "
            f"{_fmt(s.get('instructions'), 12)} | "
            f"{s.get('delta_insns_pct', 0.0):>8.2f} | "
            f"{'OK' if s.get('warnings_clean') else 'NO':>4} | "
            f"{'OK' if s.get('stdout_identical') else 'NO':>6}"
        )

    for pname in order:
        if pname == "baseline":
            lines.append(_row(pname, profiles[pname]))
        elif pname in profiles:
            lines.append(_row(pname, profiles[pname]))
    best_summary = result.get("best", {})
    if best_name not in ("baseline",) and best_name not in profiles:
        lines.append(_row(f"BEST {best_name}", best_summary))
    lines.append("-" * len(header))
    lines.append(
        f"BEST={best_name} | improvement: cycles={result.get('improvement', {}).get('cycles_pct', 0.0):+.2f}% "
        f"branch_misses={result.get('improvement', {}).get('brmiss_pct', 0.0):+.2f}% "
        f"instructions={result.get('improvement', {}).get('insns_pct', 0.0):+.2f}% | "
        f"pairs={len(result.get('preference_pairs', []))} "
        f"ablation_steps={len(result.get('ablation', []))}"
    )
    return "\n".join(lines)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Real P-core hardware-rewarded CLIF-JEPA autotuner and frozen-backbone "
            "hardware DPO fine-tuner"
        )
    )
    parser.add_argument(
        "--program",
        action="append",
        default=None,
        help="Program .milo path or benchmark name (repeatable; default chess_fast)",
    )
    parser.add_argument(
        "--programs-root",
        type=Path,
        default=DEFAULT_PROGRAMS_ROOT,
    )
    parser.add_argument(
        "--clif-jsonl",
        type=Path,
        default=None,
        help="Optional explicit CLIF JSONL corpus for a single program",
    )
    parser.add_argument("--milo-bin", type=Path, default=DEFAULT_MILO_BIN)
    parser.add_argument("--pass-plan", type=Path, default=None)
    parser.add_argument("--cpu", type=str, default="native")
    parser.add_argument("--ckpt", type=Path, default=DEFAULT_CKPT)
    parser.add_argument("--out-ckpt", type=Path, default=DEFAULT_HW_CKPT_OUT)
    parser.add_argument("--out-report", type=Path, default=DEFAULT_REPORT_OUT)
    parser.add_argument(
        "--rewrites-dir", type=Path, default=DEFAULT_REWRITES_OUT_DIR
    )
    parser.add_argument("--top-k-fns", type=int, default=8)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--steps", type=int, default=120)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-pairs", type=int, default=None)
    parser.add_argument("--skip-finetune", action="store_true")
    parser.add_argument(
        "--paired-ab-base",
        type=Path,
        default=None,
        help="Optional baseline binary for standalone interleaved paired A/B",
    )
    parser.add_argument(
        "--paired-ab-cand",
        type=Path,
        default=None,
        help="Optional candidate binary for standalone interleaved paired A/B",
    )
    parser.add_argument("--paired-ab-repeats", type=int, default=9)
    parser.add_argument(
        "--topdown-l1",
        type=Path,
        default=None,
        help="Optional binary path to measure `perf stat -M TopdownL1`",
    )
    args = parser.parse_args(argv)

    if args.paired_ab_base is not None and args.paired_ab_cand is not None:
        print(
            json.dumps(
                measure_paired_ab(
                    args.paired_ab_base,
                    args.paired_ab_cand,
                    repeats=args.paired_ab_repeats,
                ),
                indent=2,
            )
        )
        return 0
    if args.topdown_l1 is not None:
        print(json.dumps(collect_topdown_l1(args.topdown_l1), indent=2))
        return 0

    bench_rel = dict(BENCHMARK_PROGRAMS)
    prog_specs: List[Tuple[str, Path]] = []
    if not args.program:
        prog_specs.append(("chess_fast", args.programs_root / bench_rel["chess_fast"]))
    else:
        for item in args.program:
            if item in bench_rel:
                prog_specs.append((item, args.programs_root / bench_rel[item]))
            else:
                p = Path(item)
                if not p.is_absolute() and not p.exists():
                    cand = args.programs_root / p
                    if cand.exists():
                        p = cand
                prog_specs.append((_program_label(p), p))

    all_results: List[Dict[str, Any]] = []
    all_pairs: List[Dict[str, Any]] = []
    args.rewrites_dir.mkdir(parents=True, exist_ok=True)
    for pname, prog in prog_specs:
        res = autotune_program(
            prog,
            program_name=pname,
            clif_jsonl=args.clif_jsonl if len(prog_specs) == 1 else None,
            ckpt_path=args.ckpt,
            milo_bin=args.milo_bin,
            pass_plan=args.pass_plan,
            cpu=args.cpu,
            top_k_fns=args.top_k_fns,
            rewrites_out=args.rewrites_dir / f"{pname}.jsonl",
            repeats=args.repeats,
            workers=args.workers,
        )
        print(format_autotune_table(res), flush=True)
        all_pairs.extend(res.get("preference_pairs", []))
        all_results.append(
            {
                k: v
                for k, v in res.items()
                if k != "preference_pairs"
            }
        )
        # Fold preference pairs into report summary path separately.
        all_results[-1]["n_preference_pairs"] = len(
            res.get("preference_pairs", [])
        )

    pairs_path = args.out_report.parent / "clif_hardware_preference_pairs.jsonl"
    pairs_path.parent.mkdir(parents=True, exist_ok=True)
    with pairs_path.open("w", encoding="utf-8") as f:
        for pr in all_pairs:
            f.write(json.dumps(pr, ensure_ascii=False) + "\n")

    ft_report: Optional[Dict[str, Any]] = None
    if not args.skip_finetune and all_pairs:
        ft_report = finetune_clif_jepa_from_hardware(
            all_pairs,
            ckpt_path=args.ckpt,
            out_ckpt=args.out_ckpt,
            out_report=args.out_report,
            steps=args.steps,
            lr=args.lr,
            batch_size=args.batch_size,
            device=args.device,
            seed=args.seed,
            max_pairs=args.max_pairs,
        )

    full_report = {
        "programs": all_results,
        "n_preference_pairs": len(all_pairs),
        "preference_pairs_path": str(pairs_path),
        "finetune": ft_report,
        "out_ckpt": str(args.out_ckpt),
    }
    args.out_report.parent.mkdir(parents=True, exist_ok=True)
    args.out_report.write_text(
        json.dumps(full_report, indent=2), encoding="utf-8"
    )
    print(f"Wrote autotune report -> {args.out_report}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
