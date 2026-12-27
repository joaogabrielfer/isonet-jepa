"""Unit & real Milo 644d2b7 integration tests for `model/train_memory_advisor.py`.

Verifies:
  1. Strict leak-free 80/20 `body_hash` train/val split (zero overlap, deduplicated).
  2. 100% Rust-`verify_memory_plan`-certified label extraction on real
     `1-nbody/main.milo` + `3-chess/main.milo` records.
  3. Fast 20-step smoke training of `MemoryPlanHead` + No-JEPA baseline, checkpoint
     saving `{cfg, head_state_dict, val_metrics, no_jepa_val_metrics}` and clean reload.
"""

from __future__ import annotations

import json
import math
import tempfile
from pathlib import Path
from typing import List

import torch

from model.m5_memory_advisor import DEFAULT_PURE_COSTS_JSONL, resolve_verifier_bin
from model.train_memory_advisor import (
    BINARY_TARGETS,
    STATIC_FEATURE_NAMES,
    TARGET_NAMES,
    MemoryPlanHead,
    build_verified_memory_dataset,
    train_memory_head,
)
from model.v5_architecture import V5Config

MAIN_REPO = Path("/home/joaogabriel/personal/programming/projects/ast-jepa")


def _first_existing(cands: List[Path], what: str) -> Path:
    for p in cands:
        if p.exists():
            return p
    raise AssertionError(f"Missing {what}; checked {[str(c) for c in cands]}")


def _data_and_ckpt() -> tuple[Path, Path, Path]:
    data = _first_existing(
        [
            Path("data/milo_m5_644d2b7/pure_costs.jsonl"),
            MAIN_REPO / "data/milo_m5_644d2b7/pure_costs.jsonl",
            DEFAULT_PURE_COSTS_JSONL,
        ],
        "data/milo_m5_644d2b7/pure_costs.jsonl",
    )
    ckpt = _first_existing(
        [
            Path("checkpoints/v5/m5_hardware_v5.pt"),
            MAIN_REPO / "checkpoints/v5/m5_hardware_v5.pt",
        ],
        "checkpoints/v5/m5_hardware_v5.pt",
    )
    verifier = resolve_verifier_bin()
    if not Path(verifier).exists():
        verifier = MAIN_REPO / "target/release/verifier"
    assert Path(verifier).exists(), f"Missing verifier binary at {verifier}"
    return data, ckpt, Path(verifier)


def test_leak_free_split_and_verified_labels() -> tuple[dict, Path, Path]:
    """Real 1-nbody + 3-chess records: zero body_hash overlap + 100% verified labels."""
    data_path, ckpt_path, verifier_bin = _data_and_ckpt()

    selected: List[dict] = []
    with data_path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            sf = str(rec.get("source_file", ""))
            if sf.endswith("1-nbody/main.milo") or sf.endswith("3-chess/main.milo"):
                selected.append(rec)

    assert len(selected) == 192, f"expected 24+168=192 records, got {len(selected)}"
    expected_hashes = {str(r["body_hash"]) for r in selected if r.get("body")}
    assert len(expected_hashes) == 182, f"unexpected unique hashes: {len(expected_hashes)}"

    with tempfile.TemporaryDirectory(prefix="mem_advisor_test_") as tmp_s:
        tmp = Path(tmp_s)
        subset_path = tmp / "nbody_chess.jsonl"
        with subset_path.open("w", encoding="utf-8") as f:
            for rec in selected:
                f.write(json.dumps(rec) + "\n")

        ds = build_verified_memory_dataset(
            subset_path, verifier_bin=verifier_bin, limit=None
        )
        ds_lim = build_verified_memory_dataset(
            subset_path, verifier_bin=verifier_bin, limit=10
        )

    stats = ds["stats"]
    assert stats["unique_functions"] == 182, stats
    assert stats["train_functions"] + stats["val_functions"] == 182
    assert stats["verified_functions"] == 182, stats
    assert stats["verify_pass_rate_pct"] == 100.0, stats
    assert stats["train_functions"] == int(0.8 * 182)
    assert stats["val_functions"] == 182 - int(0.8 * 182)

    train_hashes = {ex["body_hash"] for ex in ds["train"]}
    val_hashes = {ex["body_hash"] for ex in ds["val"]}
    assert len(train_hashes) == len(ds["train"]), "duplicate body_hash in train split"
    assert len(val_hashes) == len(ds["val"]), "duplicate body_hash in val split"
    assert train_hashes.isdisjoint(val_hashes), "train/val body_hash overlap detected!"
    assert train_hashes | val_hashes == expected_hashes
    assert len(val_hashes) > 0, "expected non-empty unseen val split"

    n_elim_pos = 0
    n_unbox_pos = 0
    for split_name in ("train", "val"):
        for ex in ds[split_name]:
            assert ex["verified"] is True
            assert ex["memory_stats"]["verified"] is True
            labels = ex["labels"]
            assert set(labels.keys()) == set(TARGET_NAMES)
            for name in BINARY_TARGETS:
                assert labels[name] in (0.0, 1.0), f"bad binary label {name}={labels[name]}"
            br = labels["borrowed_ratio"]
            assert 0.0 <= br <= 1.0
            ms = ex["memory_stats"]
            expected_br = (
                float(ms["borrowed_params"]) / float(ms["num_params"])
                if ms["num_params"] > 0
                else 0.0
            )
            assert abs(br - expected_br) < 1e-9
            # Sound label implications from verified alloc modes:
            if labels["has_stack_or_arena"] == 1.0:
                assert labels["has_eliminable_alloc"] == 1.0
            if labels["has_perceus_reuse"] == 1.0:
                assert labels["has_eliminable_alloc"] == 1.0
            assert len(ex["tokens"]) >= 2 and ex["tokens"][0] == 1
            assert len(ex["static_feats"]) == len(STATIC_FEATURE_NAMES) == 5
            assert all(math.isfinite(v) for v in ex["static_feats"])
            n_elim_pos += int(labels["has_eliminable_alloc"] == 1.0)
            n_unbox_pos += int(labels["unbox_return"] == 1.0)

    assert n_elim_pos > 0, "expected real eliminable-alloc positive labels"
    assert n_unbox_pos > 0, "expected real unbox-return positive labels"

    # `limit` caps deduplicated functions deterministically.
    assert ds_lim["stats"]["unique_functions"] == 10
    assert ds_lim["stats"]["verify_pass_rate_pct"] == 100.0

    print(
        f"[PASS] test_leak_free_split_and_verified_labels "
        f"(unique=182, train={stats['train_functions']}, val={stats['val_functions']}, "
        f"verified=100.0%, elim_pos={n_elim_pos}, unbox_pos={n_unbox_pos})"
    )
    return ds, ckpt_path, verifier_bin


def test_smoke_training_and_checkpoint_reload(
    ds: dict, ckpt_path: Path, verifier_bin: Path
) -> None:
    """Fast 20-step smoke training saving & reloading checkpoint cleanly."""
    with tempfile.TemporaryDirectory(prefix="mem_head_ckpt_") as tmp_s:
        out_path = Path(tmp_s) / "m5_memory_advisor_v5.pt"
        report = train_memory_head(
            ds,
            ckpt_path,
            out_path,
            steps=20,
            batch_size=32,
            lr=1e-3,
            device=torch.device("cpu"),
            seed=42,
        )
        assert out_path.exists(), "checkpoint was not saved"
        assert set(report.keys()) >= {"val_metrics", "no_jepa_val_metrics"}

        ck = torch.load(out_path, map_location="cpu", weights_only=False)
        assert set(ck.keys()) == {
            "cfg",
            "head_state_dict",
            "val_metrics",
            "no_jepa_val_metrics",
        }, f"unexpected checkpoint keys: {list(ck.keys())}"

        cfg = V5Config.from_dict(ck["cfg"])
        for metrics_name in ("val_metrics", "no_jepa_val_metrics"):
            m = ck[metrics_name]
            assert m["n_val"] == ds["stats"]["val_functions"]
            for name in BINARY_TARGETS:
                hm = m[name]
                assert 0.0 <= hm["accuracy"] <= 1.0
                assert 0.0 <= hm["auroc"] <= 1.0
                assert 0.0 <= hm["f1"] <= 1.0
                assert math.isfinite(hm["accuracy"])
                assert math.isfinite(hm["auroc"])
                assert math.isfinite(hm["f1"])
            mae = m["borrowed_ratio"]["mae"]
            assert math.isfinite(mae) and mae >= 0.0

        # Clean state_dict reload into fresh MemoryPlanHead and deterministic forward.
        head = MemoryPlanHead(d_model=cfg.d_model)
        head.load_state_dict(ck["head_state_dict"], strict=True)
        head.eval()
        torch.manual_seed(0)
        z_probe = torch.randn(5, cfg.d_model)
        with torch.no_grad():
            out = head(z_probe)
        for name in BINARY_TARGETS:
            assert out[name].shape == (5,)
            assert torch.isfinite(out[name]).all()
        br = out["borrowed_ratio"]
        assert br.shape == (5,)
        assert torch.isfinite(br).all()
        assert ((br >= 0.0) & (br <= 1.0)).all()

        # Reload a second time and assert bit-identical deterministic predictions.
        head2 = MemoryPlanHead(d_model=cfg.d_model)
        head2.load_state_dict(ck["head_state_dict"], strict=True)
        head2.eval()
        with torch.no_grad():
            out2 = head2(z_probe)
        for name in TARGET_NAMES:
            assert torch.equal(out[name], out2[name])

        print(
            f"[PASS] test_smoke_training_and_checkpoint_reload "
            f"(steps=20, val={ck['val_metrics']['n_val']}, "
            f"jepa_acc_elim={ck['val_metrics']['has_eliminable_alloc']['accuracy']:.3f}, "
            f"nojepa_acc_elim={ck['no_jepa_val_metrics']['has_eliminable_alloc']['accuracy']:.3f})"
        )


def test_cli_smoke() -> None:
    """CLI `--input ... --limit ... --steps 5` end-to-end run."""
    from model.train_memory_advisor import main as advisor_main

    data_path, ckpt_path, verifier_bin = _data_and_ckpt()
    with tempfile.TemporaryDirectory(prefix="mem_advisor_cli_") as tmp_s:
        tmp = Path(tmp_s)
        subset_path = tmp / "small.jsonl"
        with data_path.open("r", encoding="utf-8") as f_in, subset_path.open(
            "w", encoding="utf-8"
        ) as f_out:
            kept = 0
            for line in f_in:
                if not line.strip():
                    continue
                rec = json.loads(line)
                sf = str(rec.get("source_file", ""))
                if not (sf.endswith("1-nbody/main.milo") or sf.endswith("3-chess/main.milo")):
                    continue
                f_out.write(json.dumps(rec) + "\n")
                kept += 1
                if kept >= 40:
                    break
        out_path = tmp / "cli_head.pt"
        rc = advisor_main(
            [
                "--input",
                str(subset_path),
                "--m5-ckpt",
                str(ckpt_path),
                "--out",
                str(out_path),
                "--steps",
                "5",
                "--batch-size",
                "16",
                "--limit",
                "32",
                "--verifier-bin",
                str(verifier_bin),
                "--device",
                "cpu",
            ]
        )
        assert rc == 0
        ck = torch.load(out_path, map_location="cpu", weights_only=False)
        assert set(ck.keys()) == {
            "cfg",
            "head_state_dict",
            "val_metrics",
            "no_jepa_val_metrics",
        }
        print("[PASS] test_cli_smoke (--limit 32, --steps 5)")


def run_all_tests() -> None:
    ds, ckpt_path, verifier_bin = test_leak_free_split_and_verified_labels()
    test_smoke_training_and_checkpoint_reload(ds, ckpt_path, verifier_bin)
    test_cli_smoke()
    print("\nAll 3/3 train_memory_advisor tests PASSED.")


if __name__ == "__main__":
    run_all_tests()
