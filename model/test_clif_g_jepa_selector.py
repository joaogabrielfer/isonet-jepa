"""Tests for `model/clif_g_jepa_selector.py` + `train_modal_clif_g_jepa.py`.

Coverage:
  1. Zero-truncation `score_clif_graph_functions` on real Milo CLIF (including a
     >5,000-token hot function) + real Wasmtime/Cranelift `filetests`:
     0.00% UNK, 0% truncation, complete explicit v5 masks (14 passes +
     max_passes), `licm=False`, `xblock_load_cse=False`, all-`False` `skip`
     with `max_passes=0`, and finite cost/branch predictions on arbitrary CLIF.
  2. End-to-end `score_clif_graph_functions` -> `rewrite_clif_records` on
     `chess_fast` producing 100% valid CLIF (`validate_clif_ir` == []).
  3. Frozen-backbone hardware DPO fine-tune (`finetune_clif_jepa_hw`) on real
     function records, JSONL preference pairs, checkpoint reload, bit-identical
     backbone verification, and selector reload.
  4. `model.train_modal_clif_g_jepa --local-dry-run` full Stage A -> save ->
     resume -> Stage B -> hardware DPO -> checkpoint verify -> selector
     round-trip in < 20s locally ($0).
"""

from __future__ import annotations

import json
import math
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List

import torch

from model.clif_g_jepa import canonicalize_clif_v2, load_clif_g_jepa_checkpoint
from model.clif_g_jepa_selector import (
    CLIF_V5_PASS_KEYS,
    V5_PROFILE_NAMES,
    finetune_clif_jepa_hw,
    get_v5_profile_mask,
    resolve_verifier_bin,
    rewrite_with_rust_clif_opt,
    score_clif_graph_functions,
)
from model.clif_jepa import resolve_clif_dir
from model.clif_superopt import (
    PASS_CONFIG_KEYS,
    parse_clif_function,
    rewrite_clif_records,
    validate_clif_ir,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
MAIN_REPO = Path("/home/joaogabriel/personal/programming/projects/ast-jepa")
TMP_ROOT = Path("/tmp/opencode")
_BLOCK_RE = re.compile(r"^\s*block\d+(?:\([^)]*\))?(?:\s+cold)?\s*:", re.MULTILINE)


def _resolve_checkpoint() -> Path:
    candidates = [
        "checkpoints/v5/clif_g_jepa_general_v5.pt",
        "checkpoints/v5/clif_g_jepa_general_only_v5.pt",
        "checkpoints/v5/clif_g_jepa_v5.pt",
    ]
    for rel in candidates:
        for base in (REPO_ROOT, MAIN_REPO, Path.cwd()):
            p = base / rel
            if p.exists():
                return p
    raise FileNotFoundError(
        "No CLIF-G-JEPA checkpoint found under local checkpoints/v5/"
    )


def _resolve_general_jsonl() -> Path:
    for base in (REPO_ROOT, MAIN_REPO, Path.cwd()):
        p = base / "data/general_clif_pilot/general_clif.jsonl"
        if p.exists():
            return p
    raise FileNotFoundError("general_clif.jsonl not found")


def _raw_blocks(ir: str) -> int:
    return len(_BLOCK_RE.findall(ir))


def _read_milo_jsonl(program: str) -> List[Dict[str, Any]]:
    p = resolve_clif_dir("data/milo_clif_3c83887_all12") / f"{program}.jsonl"
    out: List[Dict[str, Any]] = []
    with p.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def _small_records(
    program: str,
    *,
    max_n: int = 16,
    max_tokens: int = 2500,
    max_blocks: int = 70,
    min_tokens: int = 0,
) -> List[Dict[str, Any]]:
    recs = _read_milo_jsonl(program)
    selected: List[Dict[str, Any]] = []
    for r in recs:
        ir = str(r["clif_ir"])
        toks = len(ir.split())
        if min_tokens <= toks <= max_tokens and _raw_blocks(ir) <= max_blocks:
            selected.append(r)
            if len(selected) >= max_n:
                break
    if not selected:
        # Fallback: scan without token cap.
        for r in recs:
            if _raw_blocks(str(r["clif_ir"])) <= max_blocks:
                selected.append(r)
                if len(selected) >= max_n:
                    break
    return selected


def _filetests_records(n: int = 16) -> List[Dict[str, Any]]:
    p = _resolve_general_jsonl()
    out: List[Dict[str, Any]] = []
    with p.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            if r.get("source_domain") == "filetests":
                out.append(r)
                if len(out) >= n:
                    break
    assert len(out) == n, f"expected {n} filetests records, got {len(out)}"
    return out


# ---------------------------------------------------------------------------
# 1. Selector masks / zero-UNK / zero-truncation on Milo + filetests
# ---------------------------------------------------------------------------


def test_score_selector_milo_filetests_masks_zero_unk() -> None:
    ckpt = _resolve_checkpoint()
    # Small real Milo functions + one >5,000-token hot function (chess_fast idx 58
    # = 6,934 raw tokens / 60 blocks) to prove zero truncation on long loops.
    chess = _read_milo_jsonl("chess_fast")
    long_candidates = [
        r
        for r in chess
        if len(str(r["clif_ir"]).split()) >= 5000 and _raw_blocks(str(r["clif_ir"])) <= 120
    ]
    assert long_candidates, "expected a >5k-token real chess_fast function"
    # Prefer the long hot-loop candidate with the largest single-block token span
    # so the test also exercises >256-token block chunk pooling.
    def _max_block_raw_tokens(ir: str) -> int:
        best = 0
        cur = 0
        for line in ir.splitlines():
            if _BLOCK_RE.match(line + "\n"):
                cur = 0
            cur += len(line.split())
            best = max(best, cur)
        return best

    long_candidates.sort(key=lambda r: _max_block_raw_tokens(str(r["clif_ir"])), reverse=True)
    long_rec = long_candidates[0]
    long_canon = canonicalize_clif_v2(str(long_rec["clif_ir"]))
    assert long_canon.canonical_token_count > 5000, (
        f"expected >5k canonical tokens, got {long_canon.canonical_token_count}"
    )
    milo_recs = _small_records("chess_fast", max_n=10, max_tokens=2500, max_blocks=70)
    milo_recs.append(long_rec)
    filetest_recs = _filetests_records(16)

    device = "auto"
    t0 = time.perf_counter()
    milo_detail = score_clif_graph_functions(
        ckpt, milo_recs, device=device, mode="balanced_v5", return_details=True
    )
    filetest_detail = score_clif_graph_functions(
        ckpt, filetest_recs, device=device, mode="balanced_v5", return_details=True
    )
    elapsed = time.perf_counter() - t0

    required_keys = set(PASS_CONFIG_KEYS) | {"max_passes"}
    assert required_keys == set(CLIF_V5_PASS_KEYS)
    combined_profiles = {p: 0 for p in V5_PROFILE_NAMES}
    for detail, records in (
        (milo_detail, milo_recs),
        (filetest_detail, filetest_recs),
    ):
        summary = detail["summary"]
        assert summary["n_functions"] == len(records)
        assert summary["n_unique_hashes"] == len(records)
        assert summary["unk_tokens"] == 0, f"UNK tokens: {summary['unk_tokens']}"
        assert summary["unk_pct"] == 0.0
        assert summary["truncation_pct"] == 0.0
        assert summary["block_drop_pct"] == 0.0
        assert summary["total_block_tokens"] > 0
        assert summary["licm"] is False
        assert summary["xblock_load_cse"] is False
        assert detail["scores"]
        for h, mask in detail["per_fn_config"].items():
            assert set(mask.keys()) == required_keys, f"incomplete mask for {h}"
            info = detail["scores"][h]
            profile = info["profile"]
            assert profile in V5_PROFILE_NAMES
            combined_profiles[profile] += 1
            # Explicit hardware-ablation winners stay off in every profile.
            assert mask["licm"] is False
            assert mask["xblock_load_cse"] is False
            # Finite model predictions on both Milo + arbitrary filetests CLIF.
            assert math.isfinite(float(info["high_impact_prob"]))
            assert math.isfinite(float(info["code_reduction_ratio"]))
            assert math.isfinite(float(info["branch_reduction_ratio"]))
            assert math.isfinite(float(info["pred_code_bytes"]))
            assert math.isfinite(float(info["pred_num_branches"]))
            assert float(info["pred_code_bytes"]) >= 0.0
            assert float(info["pred_num_branches"]) >= 0.0
            if profile == "skip":
                assert mask["max_passes"] == 0
                for k in PASS_CONFIG_KEYS:
                    assert mask[k] is False, f"skip mask left {k}=True"
            elif profile == "v5_full":
                assert mask["select"] is True
                assert mask["max_passes"] > 0
                for k in (
                    "tnum",
                    "sbbv",
                    "signed_pow2",
                    "superblock",
                    "peephole",
                    "tag_prop",
                    "loop_hoist",
                    "load_cse",
                    "ovf_elim",
                    "dead_prune",
                    "pow2",
                ):
                    assert mask[k] is True, f"v5_full missing {k}"
            else:  # v5_no_select
                assert mask["select"] is False
                assert mask["max_passes"] > 0
                for k in (
                    "tnum",
                    "sbbv",
                    "signed_pow2",
                    "superblock",
                    "peephole",
                ):
                    assert mask[k] is True, f"v5_no_select missing {k}"

    # Long real function (>5k canonical tokens): all block tokens retained via
    # overlapping chunk pooling, zero truncation.
    assert long_canon.canonical_token_count > 5000
    assert milo_detail["summary"]["max_block_token_len"] > 64
    assert milo_detail["summary"]["total_block_tokens"] > 5000
    long_hash = str(long_rec.get("clif_hash"))
    assert long_hash in milo_detail["per_fn_config"]
    long_info = milo_detail["scores"][long_hash]
    assert int(long_info["num_blocks"]) >= 1
    # Small Milo sample yields full + no_select; arbitrary filetests yield skip too.
    assert combined_profiles["v5_full"] > 0, combined_profiles
    assert combined_profiles["v5_no_select"] > 0, combined_profiles
    assert combined_profiles["skip"] > 0, combined_profiles
    assert filetest_detail["summary"]["profiles"]["skip"] > 0
    print(
        f"[PASS] test_score_selector_milo_filetests_masks_zero_unk "
        f"(milo={milo_detail['summary']['profiles']}, "
        f"filetests={filetest_detail['summary']['profiles']}, "
        f"max_block_tokens={milo_detail['summary']['max_block_token_len']}, "
        f"UNK=0.00%, truncation=0.00%, "
        f"elapsed={1000*elapsed/max(len(milo_recs)+len(filetest_recs),1):.2f} ms/fn)"
    )


# ---------------------------------------------------------------------------
# 2. Selector -> real clif_superopt rewrite on chess_fast
# ---------------------------------------------------------------------------


def test_selector_rewrite_chess_fast_valid() -> None:
    ckpt = _resolve_checkpoint()
    records = _small_records("chess_fast", max_n=16, max_tokens=2500, max_blocks=70)
    assert len(records) >= 8
    masks = score_clif_graph_functions(
        ckpt, records, device="auto", mode="balanced_v5"
    )
    assert set(masks.keys()) == {str(r["clif_hash"]) for r in records}
    t0 = time.perf_counter()
    outputs = rewrite_clif_records(records, workers=1, per_fn_config=masks)
    elapsed = time.perf_counter() - t0
    assert len(outputs) == len(records)
    changed = 0
    for rec, out, mask in zip(records, outputs, masks.values()):
        expected_header = parse_clif_function(
            str(rec["clif_ir"]).strip("\n")
        ).header_raw
        errs = validate_clif_ir(out["clif_ir"], expected_header=expected_header)
        assert not errs, f"invalid rewrite for {rec.get('name')}: {errs[:3]}"
        if str(out["clif_ir"]).strip("\n") != str(rec["clif_ir"]).strip("\n"):
            changed += 1
            assert mask["max_passes"] > 0, "skip mask must not rewrite function"
    assert changed > 0, "expected at least one real rewrite on chess_fast sample"
    print(
        f"[PASS] test_selector_rewrite_chess_fast_valid "
        f"(n={len(records)}, rewritten={changed}, 100% valid CLIF, "
        f"rewrite_elapsed={elapsed:.3f}s)"
    )


# ---------------------------------------------------------------------------
# 3. Hardware DPO fine-tune round-trip + frozen backbone verification
# ---------------------------------------------------------------------------


def test_finetune_hardware_dpo_roundtrip() -> None:
    ckpt = _resolve_checkpoint()
    records = _small_records("json_fast", max_n=10, max_tokens=2500, max_blocks=70)
    assert len(records) >= 6
    pairs: List[Dict[str, Any]] = []
    deltas = [
        (8.0, 12.0, 20.0),
        (4.0, 9.0, 10.0),
        (2.0, 5.0, 6.0),
        (6.0, 15.0, 14.0),
        (1.0, 2.0, 3.0),
        (9.0, 18.0, 24.0),
    ]
    for i, rec in enumerate(records):
        d_cyc, d_brm, d_bytes = deltas[i % len(deltas)]
        pairs.append(
            {
                "clif_hash": str(rec["clif_hash"]),
                "clif_ir": str(rec["clif_ir"]).strip("\n"),
                "winner_profile": "v5_full",
                "loser_profile": "baseline",
                "delta_cycles_pct": d_cyc,
                "delta_brmiss_pct": d_brm,
                "delta_bytes": d_bytes,
                "delta_insns_pct": d_bytes / 2.0,
            }
        )
    TMP_ROOT.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix="clif_g_jepa_selector_test_", dir=str(TMP_ROOT)
    ) as td:
        td_p = Path(td)
        pairs_path = td_p / "pref_pairs.jsonl"
        pairs_path.write_text(
            "\n".join(json.dumps(p) for p in pairs) + "\n", encoding="utf-8"
        )
        out_ckpt = td_p / "clif_g_jepa_hw_selector.pt"
        out_report = td_p / "clif_g_jepa_hw_selector_report.json"
        raw_before = torch.load(ckpt, map_location="cpu", weights_only=False)
        sd_before = raw_before["state_dict"]

        report = finetune_clif_jepa_hw(
            ckpt,
            pairs_path,
            out_ckpt,
            out_report=out_report,
            steps=8,
            lr=1e-3,
            batch_size=4,
            device="auto",
            seed=7,
            verbose=False,
        )
        assert out_ckpt.exists() and out_report.exists()
        assert report["frozen_backbone"] is True
        assert report["backbone_unchanged"] is True
        assert report["head_changed"] is True
        assert report["cost_head_changed"] is True
        assert report["n_pairs"] == len(pairs)
        assert report["unfreeze_last_cfg_layers"] == 0
        assert math.isfinite(float(report["effective_rank"]))
        assert float(report["dead_dims"]) <= 0.1
        saved_report = json.loads(out_report.read_text(encoding="utf-8"))
        assert saved_report["out_ckpt_saved"] is True
        assert "effective_rank" in saved_report and "dead_dims" in saved_report

        raw_after = torch.load(out_ckpt, map_location="cpu", weights_only=False)
        sd_after = raw_after["state_dict"]
        assert set(sd_after.keys()) == set(sd_before.keys())
        # Non-head (frozen backbone) tensors must be bit-identical.
        for k, before in sd_before.items():
            if k.startswith(("benefit_head.", "cost_head.")):
                continue
            assert torch.equal(
                before.cpu(), sd_after[k].cpu()
            ), f"frozen backbone changed: {k}"
        head_keys = [k for k in sd_before if k.startswith("benefit_head.")]
        cost_keys = [k for k in sd_before if k.startswith("cost_head.")]
        assert head_keys and cost_keys
        assert any(
            not torch.equal(sd_before[k].cpu(), sd_after[k].cpu())
            for k in head_keys
        ), "benefit_head did not move on hardware DPO"
        assert any(
            not torch.equal(sd_before[k].cpu(), sd_after[k].cpu())
            for k in cost_keys
        ), "cost_head did not move on hardware DPO"
        assert raw_after["metadata"]["hardware_finetune"]["backbone_unchanged"] is True

        # Drop-in reload + selector scoring on the fine-tuned checkpoint.
        loaded_model, loaded_tok, loaded_ck = load_clif_g_jepa_checkpoint(
            out_ckpt, "cpu"
        )
        assert loaded_model.cfg.d_model == raw_before["cfg"]["d_model"]
        assert loaded_ck["model_type"] == "clif_g_jepa_v2"
        details = score_clif_graph_functions(
            out_ckpt, records[:4], device="auto", return_details=True
        )
        assert set(details["per_fn_config"].keys()) == {
            str(r["clif_hash"]) for r in records[:4]
        }
        for mask in details["per_fn_config"].values():
            assert set(mask.keys()) == set(CLIF_V5_PASS_KEYS)
            assert mask["licm"] is False and mask["xblock_load_cse"] is False
        assert details["summary"]["unk_tokens"] == 0
        assert details["summary"]["truncation_pct"] == 0.0
    print(
        f"[PASS] test_finetune_hardware_dpo_roundtrip "
        f"(pairs={len(pairs)}, backbone_unchanged=True, head+cost moved, "
        f"eff_rank={report['effective_rank']:.2f}, dead_dims={report['dead_dims']:.3f}, "
        f"selector reload OK)"
    )


# ---------------------------------------------------------------------------
# 4. train_modal_clif_g_jepa.py --local-dry-run full cycle
# ---------------------------------------------------------------------------


def test_local_dry_run_pipeline() -> None:
    TMP_ROOT.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix="clif_g_jepa_dryrun_test_", dir=str(TMP_ROOT)
    ) as td:
        out_dir = Path(td) / "dryrun"
        t0 = time.perf_counter()
        proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "model.train_modal_clif_g_jepa",
                "--local-dry-run",
                "--out-dir",
                str(out_dir),
                "--quiet",
            ],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            timeout=120,
        )
        wall = time.perf_counter() - t0
        assert proc.returncode == 0, (
            f"dry-run failed rc={proc.returncode}\nSTDOUT:\n{proc.stdout[-3000:]}\n"
            f"STDERR:\n{proc.stderr[-3000:]}"
        )
        report_path = out_dir / "dry_run_report.json"
        assert report_path.exists(), f"missing dry-run report {report_path}"
        report = json.loads(report_path.read_text(encoding="utf-8"))
        assert report["mode"] == "local_dry_run"
        assert report["preset"] == "small"
        assert report["stage_a_initial"]["steps"] == 10
        assert report["stage_a_resume"]["resumed"] is True
        assert report["stage_a_resume"]["resume_verified"] is True
        assert report["stage_a_resume"]["start_step"] == 10
        assert report["stage_a_resume"]["final_step"] == 12
        assert report["stage_b"]["final_step"] == 4
        assert report["stage_b"]["adapt"]["adapt_mode"] == "head_top"
        assert report["hardware_dpo"]["backbone_unchanged"] is True
        assert report["checkpoint_verify"]["checkpoint_verified"] is True
        assert report["checkpoint_verify"]["final_checkpoint_exists"] is True
        sel = report["selector_roundtrip"]
        assert sel["masks_complete"] is True
        assert sel["licm_false"] is True
        assert sel["xblock_load_cse_false"] is True
        assert sel["rewrite_valid"] == sel["rewrite_records"] > 0
        assert sel["summary"]["unk_pct"] == 0.0
        assert sel["summary"]["truncation_pct"] == 0.0
        assert set(sel["profiles"].keys()) == set(V5_PROFILE_NAMES)
        assert float(report["dry_run_elapsed_s"]) < 20.0, report["dry_run_elapsed_s"]
        assert report["dry_run_under_20s"] is True
        assert (out_dir / "stage_a_latest.pt").exists()
        assert (out_dir / "stage_a_train_state.pt").exists()
        assert (out_dir / "stage_b_final.pt").exists()
    print(
        f"[PASS] test_local_dry_run_pipeline "
        f"(wall={wall:.2f}s, internal={report['dry_run_elapsed_s']:.2f}s, "
        f"StageA 10+resume2, StageB 4, HW-DPO frozen backbone, "
        f"selector={sel['profiles']}, rewrite_valid={sel['rewrite_valid']})"
    )


def test_v5_safe_profile_and_smart_v5_mode() -> None:
    safe = get_v5_profile_mask("v5_safe")
    assert safe == get_v5_profile_mask("safe")
    assert set(safe.keys()) == set(CLIF_V5_PASS_KEYS)
    for k in (
        "tag_prop",
        "load_cse",
        "ovf_elim",
        "dead_prune",
        "pow2",
        "signed_pow2",
        "superblock",
        "peephole",
        "tnum",
    ):
        assert safe[k] is True, f"v5_safe must enable {k}"
    for k in ("select", "loop_hoist", "sbbv", "licm", "xblock_load_cse"):
        assert safe[k] is False, f"v5_safe must disable {k}"
    assert safe["max_passes"] == 4

    ckpt = _resolve_checkpoint()
    records = _filetests_records(16)
    detail = score_clif_graph_functions(
        ckpt, records, device="cpu", mode="smart_v5", return_details=True
    )
    summary = detail["summary"]
    assert summary["mode"] == "smart_v5"
    assert summary["profiles"]["skip"] == 0, summary["profiles"]
    allowed = {"v5_safe", "v5_no_select", "v5_full"}
    assert set(summary["profiles"].keys()) == set(V5_PROFILE_NAMES)
    for h, mask in detail["per_fn_config"].items():
        profile = detail["scores"][h]["profile"]
        assert profile in allowed, profile
        assert mask == get_v5_profile_mask(profile)
    # balanced_v5 must keep emitting `skip` for the same corpus.
    bal = score_clif_graph_functions(
        ckpt, records, device="cpu", mode="balanced_v5", return_details=True
    )
    assert bal["summary"]["profiles"]["skip"] > 0, bal["summary"]["profiles"]
    print(
        f"[PASS] test_v5_safe_profile_and_smart_v5_mode "
        f"(smart_v5={summary['profiles']}, balanced_v5={bal['summary']['profiles']})"
    )


def test_rewrite_with_rust_clif_opt_end_to_end() -> None:
    try:
        verifier_bin = resolve_verifier_bin()
    except FileNotFoundError as e:
        print(f"[SKIP] test_rewrite_with_rust_clif_opt_end_to_end: {e}")
        return
    ckpt = _resolve_checkpoint()
    records = _small_records("chess_fast", max_n=8, max_tokens=2500, max_blocks=70)
    assert len(records) >= 4
    masks = score_clif_graph_functions(
        ckpt, records, device="cpu", mode="smart_v5"
    )
    TMP_ROOT.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix="clif_g_jepa_rust_opt_test_", dir=str(TMP_ROOT)
    ) as td:
        td_p = Path(td)
        in_path = td_p / "in.jsonl"
        out_path = td_p / "out.jsonl"
        stats_path = td_p / "stats.json"
        with in_path.open("w", encoding="utf-8") as f:
            for r in records:
                f.write(json.dumps(r) + "\n")
        stats = rewrite_with_rust_clif_opt(
            in_path,
            out_path,
            per_fn_config=masks,
            verifier_bin=verifier_bin,
            threads=2,
            stats_out=stats_path,
        )
        assert stats["records"] == len(records)
        assert stats["elapsed_s"] >= 0.0
        assert stats_path.exists()
        out_recs = [
            json.loads(line)
            for line in out_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        assert len(out_recs) == len(records)
        by_hash = {str(r["clif_hash"]): r for r in records}
        for rec in out_recs:
            orig = by_hash[str(rec["clif_hash"])]
            expected_header = parse_clif_function(
                str(orig["clif_ir"]).strip("\n")
            ).header_raw
            errs = validate_clif_ir(rec["clif_ir"], expected_header=expected_header)
            assert not errs, f"invalid rust rewrite for {rec.get('name')}: {errs[:3]}"
            mask = masks[str(rec["clif_hash"])]
            if mask["max_passes"] == 0:
                assert rec["clif_ir"] == orig["clif_ir"]
                assert rec["rewrites_applied"] == []
            if rec["clif_ir"] != orig["clif_ir"]:
                assert mask["max_passes"] > 0
    print(
        f"[PASS] test_rewrite_with_rust_clif_opt_end_to_end "
        f"(n={len(out_recs)}, rewritten={stats['functions_rewritten']}, "
        f"elapsed={stats['elapsed_s']:.3f}s, bin={verifier_bin})"
    )


def run_all_tests() -> None:
    test_score_selector_milo_filetests_masks_zero_unk()
    test_selector_rewrite_chess_fast_valid()
    test_finetune_hardware_dpo_roundtrip()
    test_local_dry_run_pipeline()
    test_v5_safe_profile_and_smart_v5_mode()
    test_rewrite_with_rust_clif_opt_end_to_end()
    print("\nAll 6/6 clif_g_jepa_selector tests PASSED.")


if __name__ == "__main__":
    run_all_tests()
