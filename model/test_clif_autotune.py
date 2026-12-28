"""Tests for `model/clif_autotune.py` (real P-core hardware CLIF-JEPA autotuner).

Covers:
  1. `perf stat -x,` CSV parsing for hybrid `cpu_core/...` and generic `cycles:u`
     event formats (including `<not supported>` and atom/core priority).
  2. Hardware preference-pair generation + frozen-backbone fine-tuning of
     `CLIF-JEPA` `benefit_head`, verifying backbone state is untouched and that
     `score_clif_functions` works on the saved/reloaded fine-tuned checkpoint.
  3. Fast real end-to-end smoke test running `autotune_program` on
     `3-chess/fast.milo` with `top_k_fns=2`: zero Cranelift warnings, 100%
     identical stdout, positive measured hardware counter improvement, verified
     `--clif-rewrites` JSONL output, and real preference pairs.  Prints the real
     chess_fast P-core counter table.
"""

from __future__ import annotations

import json
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List

import torch

from model.clif_autotune import (
    AGGRESSIVE_PASS_CONFIG,
    BALANCED_PASS_CONFIG,
    CONSERVATIVE_PASS_CONFIG,
    DEFAULT_CKPT,
    DEFAULT_MILO_BIN,
    DEFAULT_PROGRAMS_ROOT,
    DEFAULT_TMP_ROOT,
    PROFILE_CONFIGS,
    V4_SAFE_PASS_CONFIG,
    _normalize_pass_config,
    _resolve_existing_path,
    autotune_program,
    collect_topdown_l1,
    finetune_clif_jepa_from_hardware,
    format_autotune_table,
    make_hardware_preference_pairs,
    measure_paired_ab,
    parse_perf_stat_csv,
    parse_topdown_l1,
)
from model.clif_jepa import score_clif_functions
from model.clif_superopt import (
    PASS_CONFIG_KEYS,
    sha256_clif_hash,
    validate_clif_ir,
)
from tools.profile_milo import (
    dso_breakdown,
    fold_perf_script,
    fold_perf_script_ext,
)


# ---------------------------------------------------------------------------
# 1. perf stat CSV parsing
# ---------------------------------------------------------------------------


def test_parse_perf_stat_csv_hybrid_and_generic() -> None:
    hybrid = """
111780676,,cpu_core/cycles/u,35897010,100,00,,
<not supported>,,cpu_atom/cycles/u,0,100,00,,
300604814,,cpu_core/instructions/u,35897010,100,00,,
<not supported>,,cpu_atom/instructions/u,0,100,00,,
62749451,,cpu_core/branches/u,35897010,100,00,,
476531,,cpu_core/branch-misses/u,35897010,100,00,,
<not supported>,,cpu_atom/branch-misses/u,0,100,00,,
15340568,,cpu_core/L1-icache-load-misses/u,35897010,100,00,,
"""
    parsed = parse_perf_stat_csv(hybrid)
    assert parsed["cycles"] == 111780676.0, parsed
    assert parsed["instructions"] == 300604814.0, parsed
    assert parsed["branches"] == 62749451.0, parsed
    assert parsed["branch_misses"] == 476531.0, parsed
    assert parsed["l1_icache_load_misses"] == 15340568.0, parsed
    assert "cpu_core" not in parsed

    # Hybrid perf output for a generic `cycles:u` command emits both atom and
    # core lines; the core PMU value must win.
    hybrid_generic_events = """
250231,,cpu_atom/cycles/u,395862,100,00,,
250231,,cpu_core/cycles/u,395862,100,00,,
<not supported>,,cpu_atom/instructions/u,0,100,00,,
176573,,cpu_core/instructions/u,395862,100,00,,
37428,,cpu_atom/branches/u,395862,100,00,,
37428,,cpu_core/branches/u,395862,100,00,,
2910,,cpu_core/branch-misses/u,395862,100,00,,
"""
    gp = parse_perf_stat_csv(hybrid_generic_events)
    assert gp["cycles"] == 250231.0
    assert gp["instructions"] == 176573.0
    assert gp["branches"] == 37428.0
    assert gp["branch_misses"] == 2910.0

    generic = """
1234567,,cycles:u,2000,100,00,,
2222222,,instructions:u,2000,100,00,,
333333,,branches:u,2000,100,00,,
44444,,branch-misses:u,2000,100,00,,
5555,,L1-icache-load-misses:u,2000,100,00,,
"""
    p = parse_perf_stat_csv(generic)
    assert p["cycles"] == 1234567.0
    assert p["instructions"] == 2222222.0
    assert p["branches"] == 333333.0
    assert p["branch_misses"] == 44444.0
    assert p["l1_icache_load_misses"] == 5555.0

    # Empty/non-CSV/noisy lines are safely ignored.
    assert parse_perf_stat_csv("") == {}
    assert parse_perf_stat_csv("some warning\n<not supported>,,cycles:u,0,100,00,,") == {}
    print("[OK] perf stat CSV parsing: hybrid cpu_core + generic cycles:u formats")


# ---------------------------------------------------------------------------
# 1b. Explicit pass masks + v4 profiles
# ---------------------------------------------------------------------------


def test_pass_config_masks_and_v4_profiles() -> None:
    # All v4 keys must be explicitly present in every preset.
    for name, cfg in (
        ("conservative", CONSERVATIVE_PASS_CONFIG),
        ("balanced", BALANCED_PASS_CONFIG),
        ("v4_safe", V4_SAFE_PASS_CONFIG),
        ("aggressive", AGGRESSIVE_PASS_CONFIG),
    ):
        missing = [k for k in PASS_CONFIG_KEYS if k not in cfg]
        assert not missing, f"{name} missing v4 keys: {missing}"
        assert all(isinstance(cfg[k], bool) for k in PASS_CONFIG_KEYS), name

    # Sparse explicit mask MUST NOT silently default missing keys to True.
    sparse = _normalize_pass_config({"select": True})
    assert sparse["select"] is True
    for k in PASS_CONFIG_KEYS:
        if k != "select":
            assert sparse[k] is False, f"sparse mask silently enabled {k}: {sparse}"
    skip = _normalize_pass_config({"enable_select": False})
    assert all(skip[k] is False for k in PASS_CONFIG_KEYS), skip
    for k in ("pow2", "licm", "signed_pow2", "superblock", "peephole"):
        assert skip[k] is False, f"skip mask left v4 key {k}=True"

    # Explicit default_enabled=True remains available for full-profile semantics.
    full = _normalize_pass_config({}, default_enabled=True)
    assert all(full[k] is True for k in PASS_CONFIG_KEYS)
    enabled = _normalize_pass_config(
        {
            "enable_pow2": True,
            "enable_licm": True,
            "enable_signed_pow2": True,
            "enable_superblock": True,
            "enable_peephole": True,
        }
    )
    for k in ("pow2", "licm", "signed_pow2", "superblock", "peephole"):
        assert enabled[k] is True, (k, enabled)

    # Balanced enables safe v4 passes while keeping licm/xblock off.
    b = BALANCED_PASS_CONFIG
    for k in (
        "select",
        "tag_prop",
        "loop_hoist",
        "load_cse",
        "ovf_elim",
        "dead_prune",
        "pow2",
        "signed_pow2",
        "superblock",
        "peephole",
    ):
        assert b[k] is True, f"balanced should enable {k}"
    assert b["licm"] is False
    assert b.get("xblock_load_cse") is False
    assert "v4_safe" in PROFILE_CONFIGS and "v4_safe" in PROFILE_CONFIGS
    vs = PROFILE_CONFIGS["v4_safe"]
    assert vs["licm"] is True
    assert vs["signed_pow2"] is True and vs["superblock"] is True and vs["peephole"] is True
    assert AGGRESSIVE_PASS_CONFIG["signed_pow2"] is True
    assert AGGRESSIVE_PASS_CONFIG["superblock"] is True
    assert AGGRESSIVE_PASS_CONFIG["peephole"] is True
    print("[OK] explicit pass masks (no silent True defaults) + v4 profiles")


# ---------------------------------------------------------------------------
# 1c. profile_milo JIT sample retention + dso breakdown
# ---------------------------------------------------------------------------


def test_profile_milo_jit_sample_retention() -> None:
    script = """
milo 1234 [000] 1.000: 100000 cycles:ppp:
\t7f1234567890 main+0x10 (/storage/tmp/prog)
\tffffffff81012345 native_safe_halt+0x10 ([kernel.kallsyms])

milo 1234 [000] 2.000: 200000 cycles:ppp:

milo 1234 [000] 3.000: 300000 cycles:ppp: 0x7f9999999999 [unknown]

milo 1234 [000] 4.000: 400000 cycles:ppp:
\t7fabc0000000 printf+0x20 (libc.so.6)

milo 1234 [000] 5.000: 500000 cycles:ppp:
\tffffffff8100abcd do_syscall_64+0x1 ([kernel.kallsyms])

milo 1234 [000] 6.000: 600000 cycles:ppp: 0x7fab00000000 (libc.so.6)
"""
    folded, self_cnt, incl_cnt = fold_perf_script(script)
    folded_ext, self_ext, incl_ext, dso_cnt = fold_perf_script_ext(script)
    assert folded == folded_ext and self_cnt == self_ext and incl_cnt == incl_ext
    # All 6 sample headers are preserved (empty-stack JIT samples are NOT dropped).
    assert sum(self_cnt.values()) == 6, self_cnt
    assert sum(folded.values()) == 6, folded
    assert "[JIT_or_unmapped]" in self_cnt
    assert "[JIT]" in self_cnt
    assert "main" in self_cnt and "printf" in self_cnt and "do_syscall_64" in self_cnt
    # Header DSO `(libc.so.6)` is retained when a frame stack is missing.
    assert any(k == "libc.so.6" for k in self_cnt), self_cnt.keys()
    bd = dso_breakdown(dso_cnt)
    for key in ("jit_pct", "exe_pct", "libc_pct", "kernel_pct"):
        assert key in bd
        assert 0.0 <= bd[key] <= 100.0
    assert abs(sum(bd.values()) - 100.0) <= 0.05, bd
    assert bd["jit_pct"] == round(100.0 * 2 / 6, 2), bd
    assert bd["exe_pct"] == round(100.0 * 1 / 6, 2), bd
    assert bd["libc_pct"] == round(100.0 * 2 / 6, 2), bd
    assert bd["kernel_pct"] == round(100.0 * 1 / 6, 2), bd
    print("[OK] profile_milo JIT sample retention + dso_breakdown")


# ---------------------------------------------------------------------------
# 1d. Interleaved paired A/B + TopdownL1
# ---------------------------------------------------------------------------


def test_paired_ab_and_topdown_l1() -> None:
    td_text = """
 Performance counter stats for '/bin/true':

         1.965.342      cpu_core/TOPDOWN.SLOTS/u         #     17,5 %  tma_bad_speculation
                                                         #     48,0 %  tma_frontend_bound
           200.387      cpu_core/topdown-retiring/u      #     24,3 %  tma_backend_bound
            53.950      cpu_core/topdown-heavy-ops/u     #     10,2 %  tma_retiring
"""
    parsed = parse_topdown_l1(td_text)
    assert parsed["bad_speculation"] == 17.5, parsed
    assert parsed["frontend_bound"] == 48.0, parsed
    assert parsed["backend_bound"] == 24.3, parsed
    assert parsed["retiring"] == 10.2, parsed

    ab = measure_paired_ab("/bin/true", "/bin/true", repeats=3, warmup=1)
    assert ab["ok"] is True, ab
    assert ab["repeats"] == 3, ab
    assert len(ab["paired_deltas_pct"]) == 3
    assert isinstance(ab["median_delta_pct"], float)
    assert isinstance(ab["iqr_pct"], float) and ab["iqr_pct"] >= 0.0
    assert isinstance(ab["noisy"], bool)
    if ab["iqr_pct"] > 5.05:
        assert ab["noisy"] is True
    missing = measure_paired_ab("/nonexistent/base", "/nonexistent/cand", repeats=1)
    assert missing["ok"] is False

    td = collect_topdown_l1("/bin/true")
    if td is not None:
        assert td["ok"] is True
        for key in ("retiring", "frontend_bound", "bad_speculation", "backend_bound"):
            assert key in td, td
            assert key in td["metrics"] or td[key] is None
        assert td["Retiring"] == td["retiring"]
        assert td["Frontend Bound"] == td["frontend_bound"]
    else:
        print("[SKIP] TopdownL1 unavailable on this host (returned None gracefully)")
    print("[OK] interleaved paired A/B (median/IQR/noisy) + TopdownL1 parsing")


# ---------------------------------------------------------------------------
# 2. Hardware preference pairs + frozen-backbone fine-tuning
# ---------------------------------------------------------------------------


_SMALL_CLIF_FUNCS = [
    """function u0:1(i64) -> i64 tail {
block0(v0: i64):
    v1 = iconst.i64 2
    v2 = icmp eq v0, v1
    brif v2, block1, block2

block1:
    v3 = iconst.i64 10
    return v3

block2:
    v4 = iconst.i64 20
    return v4
}""",
    """function u0:2(i64) -> i64 tail {
block0(v0: i64):
    v1 = iconst.i64 10
    v2 = iadd v0, v1
    return v2
}""",
    """function u0:3(i64) -> i64 tail {
block0(v0: i64):
    v1 = iconst.i64 0
    v2 = icmp eq v0, v1
    brif v2, block1, block2

block1:
    return v0

block2:
    v3 = iconst.i64 1
    v4 = iadd v0, v3
    return v4
}""",
]


def test_preference_pair_generation() -> None:
    records = [
        {
            "fn_id": i,
            "name": f"fn{i}",
            "clif_hash": sha256_clif_hash(ir),
            "clif_ir": ir,
            "num_insts": len(ir.splitlines()),
            "code_bytes": len(ir),
        }
        for i, ir in enumerate(_SMALL_CLIF_FUNCS)
    ]
    loser_outputs = [
        {"name": r["name"], "clif_hash": r["clif_hash"], "clif_ir": r["clif_ir"]}
        for r in records
    ]
    # Only fn0 and fn1 are rewritten by the winner profile.
    winner_outputs = [
        dict(loser_outputs[0], clif_ir=records[0]["clif_ir"].replace("iconst.i64 20", "iconst.i64 10")),
        dict(loser_outputs[1], clif_ir=records[1]["clif_ir"].replace("iadd v0, v1", "iadd v0, v0")),
        dict(loser_outputs[2]),
    ]
    winner = {
        "cycles": 900.0,
        "branch_misses": 80.0,
        "instructions": 900.0,
    }
    loser = {
        "cycles": 1000.0,
        "branch_misses": 100.0,
        "instructions": 1000.0,
    }
    pairs = make_hardware_preference_pairs(
        winner,
        loser,
        "aggressive",
        "baseline",
        winner_outputs,
        loser_outputs,
        records,
    )
    assert len(pairs) == 2, pairs
    required = {
        "clif_hash",
        "clif_ir",
        "winner_profile",
        "loser_profile",
        "delta_cycles_pct",
        "delta_brmiss_pct",
        "delta_insns_pct",
    }
    for pr in pairs:
        assert set(pr.keys()) == required, pr.keys()
        assert pr["winner_profile"] == "aggressive"
        assert pr["loser_profile"] == "baseline"
        assert pr["delta_cycles_pct"] == 10.0
        assert pr["delta_brmiss_pct"] == 20.0
        assert pr["delta_insns_pct"] == 10.0
    assert {p["clif_hash"] for p in pairs} == {
        records[0]["clif_hash"],
        records[1]["clif_hash"],
    }
    assert pairs[0]["clif_ir"] == records[0]["clif_ir"]

    # A worse/equal winner must not emit preference pairs.
    assert (
        make_hardware_preference_pairs(
            loser,
            winner,
            "baseline",
            "aggressive",
            loser_outputs,
            winner_outputs,
            records,
        )
        == []
    )
    print("[OK] Hardware preference-pair generation (exact schema + real deltas)")


def test_frozen_backbone_hardware_finetune_roundtrip() -> None:
    try:
        ckpt_path = _resolve_existing_path(DEFAULT_CKPT)
    except FileNotFoundError:
        print("[SKIP] clif_jepa_v5.pt checkpoint not available for finetune test")
        return
    tmp_root = Path(DEFAULT_TMP_ROOT)
    tmp_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix="clif_autotune_test_ft_",
        dir=str(tmp_root),
        ignore_cleanup_errors=True,
    ) as td:
        tdp = Path(td)
        records = [
            {
                "fn_id": i,
                "name": f"fn{i}",
                "clif_hash": sha256_clif_hash(ir),
                "clif_ir": ir,
            }
            for i, ir in enumerate(_SMALL_CLIF_FUNCS)
        ]
        pairs: List[Dict[str, Any]] = []
        delta_sets = [
            (8.0, 12.0, 6.0),
            (4.0, 9.0, 3.0),
            (2.0, 5.0, 1.5),
            (6.0, 15.0, 4.0),
            (1.0, 2.0, 0.5),
            (9.0, 18.0, 7.0),
        ]
        for rep in range(2):
            for i, rec in enumerate(records):
                d_cyc, d_brm, d_ins = delta_sets[(rep * len(records) + i) % len(delta_sets)]
                pairs.append(
                    {
                        "clif_hash": rec["clif_hash"],
                        "clif_ir": rec["clif_ir"],
                        "winner_profile": "aggressive",
                        "loser_profile": "baseline",
                        "delta_cycles_pct": d_cyc,
                        "delta_brmiss_pct": d_brm,
                        "delta_insns_pct": d_ins,
                    }
                )

        raw_before = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        backbone_before = raw_before["backbone_state_dict"]
        head_before = raw_before["benefit_head_state_dict"]

        out_ckpt = tdp / "clif_jepa_hw_test.pt"
        out_report = tdp / "clif_jepa_hw_test_report.json"
        report = finetune_clif_jepa_from_hardware(
            pairs,
            ckpt_path=ckpt_path,
            out_ckpt=out_ckpt,
            out_report=out_report,
            steps=20,
            lr=1e-3,
            batch_size=4,
            device="cpu",
            seed=7,
        )
        assert out_ckpt.exists() and out_report.exists()
        assert report["frozen_backbone"] is True
        assert report["backbone_unchanged"] is True
        assert report["head_changed"] is True
        assert report["n_pairs"] == len(pairs)
        assert json.loads(out_report.read_text(encoding="utf-8"))["out_ckpt_saved"] is True

        raw_after = torch.load(out_ckpt, map_location="cpu", weights_only=False)
        # Backbone weights must be bit-identical (strictly frozen).
        assert set(raw_after["backbone_state_dict"].keys()) == set(backbone_before.keys())
        for key, before in backbone_before.items():
            after = raw_after["backbone_state_dict"][key]
            assert torch.equal(before.cpu(), after.cpu()), f"backbone changed: {key}"
        # benefit_head weights must have moved with hardware rewards.
        assert set(raw_after["benefit_head_state_dict"].keys()) == set(head_before.keys())
        assert any(
            not torch.equal(head_before[k].cpu(), raw_after["benefit_head_state_dict"][k].cpu())
            for k in head_before
        )
        # model_state_dict must mirror updated benefit_head for strict load.
        for key, val in raw_after["benefit_head_state_dict"].items():
            model_key = f"benefit_head.{key}"
            assert model_key in raw_after["model_state_dict"]
            assert torch.equal(val.cpu(), raw_after["model_state_dict"][model_key].cpu())

        # score_clif_functions must load and score the fine-tuned checkpoint.
        scoring_recs = [
            {
                "fn_id": r["fn_id"],
                "name": r["name"],
                "clif_hash": r["clif_hash"],
                "clif_ir": r["clif_ir"],
                "num_insts": len(r["clif_ir"].splitlines()),
                "code_bytes": len(r["clif_ir"]),
            }
            for r in records
        ]
        detail = score_clif_functions(
            out_ckpt, scoring_recs, device="cpu", return_details=True
        )
        per_fn = detail["per_fn_config"]
        assert set(per_fn.keys()) == {r["clif_hash"] for r in records}
        for cfg in per_fn.values():
            assert isinstance(cfg, dict) and cfg
        assert detail["summary"]["n_functions"] == len(records)
        assert set(detail["scores"].keys()) == set(per_fn.keys())
    print("[OK] Frozen-backbone hardware fine-tune + checkpoint reload + score_clif_functions")


# ---------------------------------------------------------------------------
# 3. Fast real end-to-end smoke test on 3-chess/fast.milo
# ---------------------------------------------------------------------------


def test_real_chess_fast_autotune_smoke() -> None:
    milo_bin = Path(DEFAULT_MILO_BIN)
    prog = Path(DEFAULT_PROGRAMS_ROOT) / "3-chess" / "fast.milo"
    try:
        ckpt_path = _resolve_existing_path(DEFAULT_CKPT)
    except FileNotFoundError:
        ckpt_path = None
    if not milo_bin.exists() or not prog.exists() or ckpt_path is None:
        print("[SKIP] milo binary / chess fast program / checkpoint unavailable")
        return

    tmp_root = Path(DEFAULT_TMP_ROOT)
    tmp_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix="clif_autotune_test_e2e_",
        dir=str(tmp_root),
        ignore_cleanup_errors=True,
    ) as td:
        tdp = Path(td)
        # Isolate this run's build root so concurrent host/agent activity in
        # `/storage/tmp` cannot be mistaken for a temp-dir leak.
        isolated_root = tdp / "tmp_root"
        isolated_root.mkdir(parents=True, exist_ok=True)
        before_tmp = {
            p.name for p in isolated_root.glob("clif_autotune_measure_*")
        } | {
            p.name for p in isolated_root.glob("clif_autotune_search_*")
        }
        rewrites_out = tdp / "chess_fast_best_rewrites.jsonl"
        t0 = time.perf_counter()
        result = autotune_program(
            prog,
            program_name="chess_fast",
            ckpt_path=ckpt_path,
            milo_bin=milo_bin,
            top_k_fns=2,
            rewrites_out=rewrites_out,
            repeats=3,
            workers=1,
            tmp_root=isolated_root,
            timeout=180.0,
            run_timeout=60.0,
        )
        elapsed = time.perf_counter() - t0
        table = format_autotune_table(result)
        print(table)
        print(f"[clif-autotune] chess_fast real autotune elapsed={elapsed:.1f}s")

        base = result["baseline"]
        best = result["best"]
        profiles = result["profiles"]
        for required_profile in (
            "baseline",
            "conservative",
            "balanced",
            "aggressive",
            "jepa_guided",
        ):
            assert required_profile in profiles, f"missing profile {required_profile}"
        assert base["valid"] and base["warnings_clean"] and base["stdout_identical"]
        assert base["warnings"] == []
        for pname, ps in profiles.items():
            assert ps["valid"], f"{pname} profile invalid: {ps}"
            assert ps["warnings_clean"], f"{pname} has Cranelift warnings: {ps['warnings']}"
            assert ps["stdout_identical"], f"{pname} stdout mismatch"
        assert best["valid"] and best["warnings_clean"] and best["stdout_identical"]
        assert best["warnings"] == []

        base_cycles = float(base["cycles"])
        best_cycles = float(best["cycles"])
        base_bm = float(base["branch_misses"])
        best_bm = float(best["branch_misses"])
        base_ins = float(base["instructions"])
        best_ins = float(best["instructions"])
        improvement = result["improvement"]
        assert (
            best_cycles < base_cycles
            or best_bm < base_bm
            or best_ins < base_ins
        ), (
            "no positive hardware counter improvement: "
            f"cycles {base_cycles}->{best_cycles}, "
            f"branch_misses {base_bm}->{best_bm}, "
            f"instructions {base_ins}->{best_ins}"
        )
        assert (
            improvement["cycles_pct"] > 0.0
            or improvement["brmiss_pct"] > 0.0
            or improvement["insns_pct"] > 0.0
        ), improvement

        # Best verified --clif-rewrites JSONL exists and is valid CLIF.
        assert result["rewrites_out"] == str(rewrites_out), result["rewrites_out"]
        assert rewrites_out.exists()
        rewrite_lines = [
            json.loads(line)
            for line in rewrites_out.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        assert len(rewrite_lines) == result["n_records"]
        for entry in rewrite_lines:
            for key in (
                "fn_id",
                "name",
                "clif_hash",
                "clif_ir",
                "rewrites_applied",
                "branches_removed",
                "loads_removed",
            ):
                assert key in entry, f"missing rewrite JSONL key {key}"
            errs = validate_clif_ir(entry["clif_ir"])
            assert not errs, f"invalid rewritten CLIF for {entry.get('name')}: {errs[:3]}"

        # Real hardware preference pairs schema + positive headline deltas.
        pairs = result["preference_pairs"]
        assert pairs, "expected real hardware preference pairs"
        rewrite_hashes = {entry["clif_hash"] for entry in rewrite_lines}
        required_keys = {
            "clif_hash",
            "clif_ir",
            "winner_profile",
            "loser_profile",
            "delta_cycles_pct",
            "delta_brmiss_pct",
            "delta_insns_pct",
        }
        for pr in pairs:
            assert set(pr.keys()) == required_keys, pr.keys()
            assert isinstance(pr["clif_ir"], str) and pr["clif_ir"].startswith("function ")
            assert pr["clif_hash"] in rewrite_hashes
            assert not validate_clif_ir(pr["clif_ir"])
            assert pr["winner_profile"] != pr["loser_profile"]
            assert (
                float(pr["delta_cycles_pct"]) > 0.0
                or float(pr["delta_brmiss_pct"]) > 0.0
                or float(pr["delta_insns_pct"]) > 0.0
            )

        after_tmp = {
            p.name for p in isolated_root.glob("clif_autotune_measure_*")
        } | {
            p.name for p in isolated_root.glob("clif_autotune_search_*")
        }
        assert after_tmp == before_tmp, (
            f"autotune leaked temp build dirs in {isolated_root}: {after_tmp - before_tmp}"
        )
    print(
        "[OK] Real chess_fast autotune smoke: 0 warnings, identical stdout, "
        "positive P-core hardware improvement, verified rewrite JSONL + preference pairs"
    )


def main() -> None:
    test_parse_perf_stat_csv_hybrid_and_generic()
    test_pass_config_masks_and_v4_profiles()
    test_profile_milo_jit_sample_retention()
    test_paired_ab_and_topdown_l1()
    test_preference_pair_generation()
    test_frozen_backbone_hardware_finetune_roundtrip()
    test_real_chess_fast_autotune_smoke()
    print("\nALL CLIF AUTOTUNE TESTS PASSED")


if __name__ == "__main__":
    main()
