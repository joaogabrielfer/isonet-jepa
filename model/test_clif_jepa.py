"""Unit & real Milo CLIF tests for `model/clif_jepa.py`.

Exercises:
  1. `ClifTokenizer` determinism, special-token IDs, required opcode/type/condition/
     constant/value-bucket coverage, and clean encoding of real `chess_fast.jsonl`.
  2. Strict leak-free 80/20 `clif_hash` split with zero overlap, deduplication, and real
     CLIF rewrite pairs produced via `clif_superopt.rewrite_clif_records`.
  3. Fast 15-step (`--limit 160 --steps 15`) smoke training via the CLI: checkpoint
     save/reload determinism, JEPA vs. No-JEPA report JSON, and `score_clif_functions`
     `per_fn_config` schema directly compatible with `propose_clif_rewrites` kwargs.
"""

from __future__ import annotations

import json
import math
import tempfile
from pathlib import Path
from typing import Any, Dict, List

import torch

from model.clif_jepa import (
    CLIF_ACTION_NAMES,
    CLIF_V4_ACTION_NAMES,
    PER_FN_CONFIG_KEYS,
    REWRITE_KIND_TO_CLIF_V4_ACTION,
    ClifJepaModel,
    ClifTokenizer,
    STATIC_FEATURE_NAMES,
    _config_for_profile,
    build_clif_jepa_dataset,
    main as clif_jepa_main,
    resolve_clif_dir,
    score_clif_functions,
)
from model.clif_superopt import (
    parse_clif_function,
    propose_clif_rewrites,
    validate_clif_ir,
)
from model.v5_architecture import V5Config

MAIN_REPO = Path("/home/joaogabriel/personal/programming/projects/ast-jepa")
REQUIRED_OPCODES = (
    "iconst",
    "iadd",
    "isub",
    "imul",
    "sdiv",
    "udiv",
    "srem",
    "urem",
    "band",
    "bor",
    "bxor",
    "ishl",
    "ushr",
    "sshr",
    "bnot",
    "ineg",
    "icmp",
    "select",
    "brif",
    "br_table",
    "jump",
    "return",
    "return_call",
    "trap",
    "call",
    "load",
    "store",
    "ireduce",
    "sextend",
    "uextend",
    "sadd_overflow",
    "ssub_overflow",
    "smul_overflow",
    "clz",
    "ctz",
    "popcnt",
    "symbol_value",
    "stack_load",
    "stack_store",
    "fadd",
    "fsub",
    "fmul",
    "fdiv",
    "fcmp",
)
REQUIRED_TYPES = ("i64", "i32", "i8", "f64")
REQUIRED_CONDS = ("eq", "ne", "slt", "sle", "sgt", "sge", "ult", "ule", "ugt", "uge")
REQUIRED_CONSTS = (
    "C_0",
    "C_1",
    "C_2",
    "C_4",
    "C_8",
    "C_SMALL_POS",
    "C_POW2",
    "C_LARGE_POS",
    "C_NEG",
)
REQUIRED_VALUES = ("V_PARAM", "V_LOCAL_NEAR", "V_LOCAL_FAR")
EXPECTED_PASS_KEYS = (
    "select",
    "tag_prop",
    "loop_hoist",
    "pow2",
    "load_cse",
    "licm",
    "ovf_elim",
    "dead_prune",
    "signed_pow2",
    "superblock",
    "peephole",
)


def _chess_fast_records(n: int = 25) -> List[Dict[str, Any]]:
    data_dir = resolve_clif_dir("data/milo_clif_3c83887")
    path = data_dir / "chess_fast.jsonl"
    recs: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            recs.append(json.loads(line))
            if len(recs) >= n:
                break
    return recs


def test_tokenizer_determinism_and_coverage() -> None:
    tok = ClifTokenizer(max_len=256, vocab_size=256)
    tok2 = ClifTokenizer(max_len=256, vocab_size=256)
    assert tok.vocab_size == 256 and tok.max_len == 256
    assert tok.pad_id == 0 and tok.bos_id == 1 and tok.eos_id == 2 and tok.unk_id == 3
    assert tok.token_to_id["<PAD>"] == 0 and tok.token_to_id["<EOS>"] == 2

    for name in (
        "BLOCK",
        "BLOCK_COLD",
        "PARAM",
        "ALIAS",
        *REQUIRED_OPCODES,
        *REQUIRED_TYPES,
        *REQUIRED_CONDS,
        *REQUIRED_CONSTS,
        *REQUIRED_VALUES,
    ):
        assert name in tok.token_to_id, f"missing required token {name}"
        assert tok.token_to_id[name] < tok.vocab_size

    # Real Milo chess_fast CLIF: deterministic, bounded, and high-coverage.
    recs = _chess_fast_records(25)
    assert len(recs) == 25
    total_tokens = 0
    unk_tokens = 0
    seen_ids = set()
    for rec in recs:
        ir = rec["clif_ir"]
        a = tok.encode(ir)
        b = tok.encode(ir)
        c = tok2.encode(ir)
        assert a == b == c, f"non-deterministic tokenization for {rec['name']}"
        assert 2 <= len(a) <= 256
        assert a[0] == tok.bos_id and a[-1] == tok.eos_id
        assert all(0 <= t < 256 for t in a)
        total_tokens += len(a)
        unk_tokens += sum(1 for t in a if t == tok.unk_id)
        seen_ids.update(a)
    unk_frac = unk_tokens / max(total_tokens, 1)
    assert unk_frac < 0.05, f"tokenizer UNK fraction too high: {unk_frac:.4f}"
    # Real CLIF exercises block/param/alias, opcodes, types, conditions, buckets.
    names_seen = {tok.id_to_token[i] for i in seen_ids}
    assert {"BLOCK", "PARAM", "ALIAS", "iconst", "icmp", "brif", "return"} <= names_seen
    assert {"i64", "i32", "eq", "C_0", "C_1", "V_PARAM"} <= names_seen

    # Synthetic IR verifies exact bucket generalization (constants + relative SSA).
    synth = """function u0:1(i64, i64) -> i64 tail {
block0(v0: i64, v1: i64):
    v2 = iconst.i64 0
    v3 = iconst.i64 1
    v4 = iconst.i64 2
    v5 = iconst.i64 4
    v6 = iconst.i64 8
    v7 = iconst.i64 100
    v8 = iconst.i64 256
    v9 = iconst.i64 -5
    v10 -> v0
    v11 = icmp eq v0, v3
    brif v11, block1, block2
block1:
    v50 = iadd v3, v4
    return v50
block2 cold:
    return v2
}"""
    toks = tok.encode(synth)
    names = tok.decode(toks)
    assert tok.encode(synth) == toks
    for expected in (
        "BLOCK",
        "PARAM",
        "ALIAS",
        "iconst",
        "C_0",
        "C_1",
        "C_2",
        "C_4",
        "C_8",
        "C_SMALL_POS",
        "C_POW2",
        "C_NEG",
        "icmp",
        "eq",
        "brif",
        "BLOCK_COLD",
        "V_PARAM",
        "V_LOCAL_NEAR",
        "V_LOCAL_FAR",
    ):
        assert expected in names, f"expected token {expected} in {names}"

    # Long input is cleanly truncated to max_len and still EOS-terminated.
    long_ir = "function u0:9(i64) -> i64 tail {\nblock0(v0: i64):\n" + (
        "    v1 = iadd v0, v0\n" * 400
    ) + "    return v0\n}"
    long_toks = tok.encode(long_ir)
    assert len(long_toks) == 256
    assert long_toks[0] == tok.bos_id and long_toks[-1] == tok.eos_id

    print(
        f"[PASS] test_tokenizer_determinism_and_coverage "
        f"(chess_fast=25 fns, unk={100.0 * unk_frac:.2f}%, vocab={len(tok.vocab)}/256)"
    )


def test_leak_free_clif_hash_split() -> None:
    # Deduplication check on a tiny temp corpus with repeated clif_hash records.
    recs = _chess_fast_records(5)
    assert len({r["clif_hash"] for r in recs}) == 5
    with tempfile.TemporaryDirectory(prefix="clif_jepa_dedup_") as tmp_s:
        tmp_path = Path(tmp_s)
        tiny_path = tmp_path / "tiny.jsonl"
        with tiny_path.open("w", encoding="utf-8") as f:
            for r in recs:
                f.write(json.dumps(r) + "\n")
            for r in recs[:2]:
                f.write(json.dumps(r) + "\n")
        tiny_ds = build_clif_jepa_dataset(
            tmp_path, limit=None, workers=1, validate_rewrites=True
        )
        assert tiny_ds["stats"]["records_seen"] == 7
        assert tiny_ds["stats"]["duplicate_records_dropped"] == 2
        assert tiny_ds["stats"]["unique_functions"] == 5
        assert tiny_ds["stats"]["train_functions"] + tiny_ds["stats"]["val_functions"] == 5

    # Main real-corpus split check.
    ds = build_clif_jepa_dataset(
        "data/milo_clif_3c83887", limit=160, seed=42, workers=1
    )
    train = ds["train"]
    val = ds["val"]
    stats = ds["stats"]
    assert stats["unique_functions"] == 160
    assert stats["train_functions"] == 128
    assert stats["val_functions"] == 32
    assert len(train) == 128 and len(val) == 32

    tr_hashes = {ex["clif_hash"] for ex in train}
    va_hashes = {ex["clif_hash"] for ex in val}
    assert len(tr_hashes) == len(train), "duplicate clif_hash inside train split"
    assert len(va_hashes) == len(val), "duplicate clif_hash inside val split"
    assert tr_hashes.isdisjoint(va_hashes), "train/val clif_hash overlap detected!"
    assert tr_hashes | va_hashes == {
        ex["clif_hash"] for ex in train + val
    }
    assert stats["train_val_hash_overlap"] == 0
    assert stats["unique_functions"] == stats["train_functions"] + stats["val_functions"]

    n_changed = 0
    n_high = 0
    for split_name, examples in (("train", train), ("val", val)):
        for ex in examples:
            for key in (
                "clif_hash",
                "orig_clif",
                "rewritten_clif",
                "orig_tokens",
                "rewritten_tokens",
                "action_vec",
                "cost_target",
                "benefit_target",
                "static_feats",
                "changed",
            ):
                assert key in ex, f"{split_name} example missing {key}"
            assert len(ex["action_vec"]) == len(CLIF_ACTION_NAMES) == 6
            assert all(v in (0.0, 1.0) for v in ex["action_vec"])
            assert len(ex["orig_tokens"]) <= 256
            assert len(ex["rewritten_tokens"]) <= 256
            assert len(ex["static_feats"]) == len(STATIC_FEATURE_NAMES) == 8
            assert all(math.isfinite(v) for v in ex["static_feats"])
            assert len(ex["cost_target"]) == 3
            assert all(math.isfinite(v) and v >= 0.0 for v in ex["cost_target"])
            code_red, branch_red, high = ex["benefit_target"]
            assert 0.0 <= code_red <= 1.0
            assert 0.0 <= branch_red <= 1.0
            assert high in (0.0, 1.0)
            if ex["changed"]:
                n_changed += 1
                assert ex["rewritten_clif"] != ex["orig_clif"]
                assert sum(ex["action_vec"]) >= 1.0
                assert ex["rewrites_count"] >= 1
            else:
                assert ex["rewritten_clif"] == ex["orig_clif"]
                assert sum(ex["action_vec"]) == 0.0
            n_high += int(high == 1.0)

    assert n_changed > 0, "expected real changed CLIF rewrite pairs"
    assert n_changed == stats["rewritten_functions"]
    assert 0 < n_high < len(train) + len(val), "expected both high-impact classes"
    assert n_high == stats["high_impact_functions"]
    # Validate one real rewritten function parses and preserves signature.
    changed_ex = next(ex for ex in train if ex["changed"])
    orig_header = parse_clif_function(changed_ex["orig_clif"]).header_raw
    errs = validate_clif_ir(
        changed_ex["rewritten_clif"], expected_header=orig_header
    )
    assert not errs, f"invalid real rewritten CLIF in dataset: {errs}"

    print(
        f"[PASS] test_leak_free_clif_hash_split "
        f"(unique=160, train=128, val=32, overlap=0, changed={n_changed}, "
        f"high_impact={n_high})"
    )


def test_cli_smoke_training_checkpoint_report_and_scorer() -> None:
    data_dir = resolve_clif_dir("data/milo_clif_3c83887")
    chess_recs = _chess_fast_records(12)
    with tempfile.TemporaryDirectory(prefix="clif_jepa_smoke_") as tmp_s:
        tmp = Path(tmp_s)
        ckpt_path = tmp / "clif_jepa_v5.pt"
        report_path = tmp / "clif_jepa_v5_report.json"
        rc = clif_jepa_main(
            [
                "--clif-dir",
                str(data_dir),
                "--out",
                str(ckpt_path),
                "--report-out",
                str(report_path),
                "--limit",
                "160",
                "--steps",
                "15",
                "--batch-size",
                "16",
                "--lr",
                "3e-4",
                "--device",
                "cpu",
                "--workers",
                "1",
            ]
        )
        assert rc == 0
        assert ckpt_path.exists(), "smoke checkpoint was not saved"
        assert report_path.exists(), "JEPA vs No-JEPA report JSON was not saved"

        report = json.loads(report_path.read_text(encoding="utf-8"))
        for key in (
            "steps",
            "batch_size",
            "val_metrics",
            "no_jepa_val_metrics",
            "jepa_vs_no_jepa_lift",
            "dataset_stats",
            "action_names",
            "static_feature_names",
        ):
            assert key in report, f"report missing {key}"
        assert report["steps"] == 15
        assert report["dataset_stats"]["train_functions"] == 128
        assert report["dataset_stats"]["val_functions"] == 32
        assert report["action_names"] == list(CLIF_ACTION_NAMES)
        assert report["static_feature_names"] == list(STATIC_FEATURE_NAMES)

        vm = report["val_metrics"]
        njm = report["no_jepa_val_metrics"]
        required_metrics = (
            "code_bytes_log_mae",
            "code_bytes_pairwise_acc_pct",
            "num_insts_log_mae",
            "num_insts_pairwise_acc_pct",
            "num_branches_log_mae",
            "num_branches_pairwise_acc_pct",
            "benefit_code_reduction_ratio_mae",
            "benefit_branch_reduction_ratio_mae",
            "benefit_high_impact_acc_pct",
            "benefit_high_impact_auroc",
            "benefit_high_impact_f1",
        )
        for m in (vm, njm):
            assert m["n_val"] == 32
            for key in required_metrics:
                assert key in m, f"metrics missing {key}"
                assert math.isfinite(float(m[key]))
            assert 0.0 <= m["benefit_high_impact_acc_pct"] <= 100.0
            assert 0.0 <= m["benefit_high_impact_auroc"] <= 1.0
            assert m["code_bytes_log_mae"] >= 0.0
            assert m["benefit_branch_reduction_ratio_mae"] >= 0.0
        for key in ("pred_cos", "identity_cos", "jepa_cos_lift"):
            assert key in vm, f"JEPA metrics missing {key}"
            assert math.isfinite(float(vm[key]))
            assert -1.0 <= float(vm[key]) <= 1.0 if key != "jepa_cos_lift" else -2.0 <= float(vm[key]) <= 2.0
        lift = report["jepa_vs_no_jepa_lift"]
        assert "code_bytes_pairwise_acc_pct" in lift
        assert "num_branches_pairwise_acc_pct" in lift
        assert "benefit_branch_reduction_ratio_mae" in lift
        assert abs(
            lift["code_bytes_pairwise_acc_pct"]
            - (vm["code_bytes_pairwise_acc_pct"] - njm["code_bytes_pairwise_acc_pct"])
        ) < 1e-4
        assert abs(
            lift["benefit_branch_reduction_ratio_mae"]
            - (
                vm["benefit_branch_reduction_ratio_mae"]
                - njm["benefit_branch_reduction_ratio_mae"]
            )
        ) < 1e-4

        # Checkpoint save/reload + deterministic forward.
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        for key in (
            "cfg",
            "action_names",
            "tokenizer",
            "backbone_state_dict",
            "cost_head_state_dict",
            "rewrite_jepa_state_dict",
            "benefit_head_state_dict",
            "model_state_dict",
            "val_metrics",
            "no_jepa_val_metrics",
            "jepa_vs_no_jepa_lift",
        ):
            assert key in ck, f"checkpoint missing {key}"
        cfg = V5Config.from_dict(ck["cfg"])
        assert cfg.vocab_size == 256 and cfg.d_model == 256
        assert cfg.enc_shared_layers == 2 and cfg.enc_min_loops == 3
        assert cfg.enc_max_loops == 6 and cfg.max_seq_len == 256

        model = ClifJepaModel(cfg)
        model.load_state_dict(ck["model_state_dict"], strict=True)
        model.eval()
        model2 = ClifJepaModel(cfg)
        model2.load_state_dict(ck["model_state_dict"], strict=True)
        model2.eval()
        torch.manual_seed(0)
        x_probe = torch.randint(
            4, 100, (3, 32), dtype=torch.long
        )
        x_probe[:, 0] = 1
        x_probe[:, -1] = 2
        act_probe = torch.tensor(
            [
                [1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
            ],
            dtype=torch.float32,
        )
        with torch.no_grad():
            out = model(x_probe, action_vec=act_probe)
            out2 = model2(x_probe, action_vec=act_probe)
        assert out["cost"].shape == (3, 3)
        assert out["z"].shape == (3, cfg.d_model)
        assert out["z_pred"].shape == (3, cfg.d_model)
        assert out["edit_delta"].shape == (3, cfg.d_model)
        assert out["benefit"]["benefit"].shape == (3, 3)
        assert ((out["benefit"]["code_reduction_ratio"] >= 0.0) & (out["benefit"]["code_reduction_ratio"] <= 1.0)).all()
        assert ((out["benefit"]["branch_reduction_ratio"] >= 0.0) & (out["benefit"]["branch_reduction_ratio"] <= 1.0)).all()
        assert torch.isfinite(out["cost"]).all()
        assert torch.allclose(
            out["z_pred"].norm(dim=-1), torch.ones(3), atol=1e-4
        )
        assert torch.equal(out["cost"], out2["cost"])
        assert torch.equal(out["z_pred"], out2["z_pred"])
        assert torch.equal(out["benefit"]["benefit"], out2["benefit"]["benefit"])

        # `score_clif_functions` -> per_fn_config dict ready for rewrite_clif_records.
        per_fn_config = score_clif_functions(
            ckpt_path, chess_recs, device="cpu", batch_size=4
        )
        assert isinstance(per_fn_config, dict)
        assert len(per_fn_config) == len(chess_recs)
        expected_hashes = {str(r["clif_hash"]) for r in chess_recs}
        assert set(per_fn_config.keys()) == expected_hashes
        for clif_hash, fn_cfg in per_fn_config.items():
            assert set(fn_cfg.keys()) == set(PER_FN_CONFIG_KEYS), (
                f"bad per_fn_config keys for {clif_hash}: {sorted(fn_cfg)}"
            )
            assert set(fn_cfg.keys()) == set(EXPECTED_PASS_KEYS) | {"max_passes"}
            for k in EXPECTED_PASS_KEYS:
                assert isinstance(fn_cfg[k], bool)
            assert isinstance(fn_cfg["max_passes"], int)
        # Compatibility with real `propose_clif_rewrites` (pass_config + max_passes).
        rec = chess_recs[0]
        cfg0 = dict(per_fn_config[str(rec["clif_hash"])])
        mp = int(cfg0.pop("max_passes"))
        out_rw = propose_clif_rewrites(rec, pass_config=cfg0, max_passes=mp)
        hdr = parse_clif_function(rec["clif_ir"]).header_raw
        assert not validate_clif_ir(out_rw["clif_ir"], expected_header=hdr)

        # Deterministic scoring + detailed summary.
        per_fn_config2 = score_clif_functions(
            ckpt_path, chess_recs, device="cpu", batch_size=4
        )
        assert per_fn_config == per_fn_config2
        details = score_clif_functions(
            ckpt_path, chess_recs, device="cpu", batch_size=4, return_details=True
        )
        assert details["per_fn_config"] == per_fn_config
        assert details["summary"]["n_functions"] == len(chess_recs)
        assert details["summary"]["n_unique_hashes"] == len(chess_recs)
        assert sum(details["summary"]["profiles"].values()) == len(chess_recs)

        print(
            f"[PASS] test_cli_smoke_training_checkpoint_report_and_scorer "
            f"(limit=160, steps=15, val={vm['n_val']}, "
            f"code_pair_acc={vm['code_bytes_pairwise_acc_pct']:.2f}% "
            f"vs nojepa={njm['code_bytes_pairwise_acc_pct']:.2f}%, "
            f"cos_pred={vm['pred_cos']:.4f} vs id={vm['identity_cos']:.4f}, "
            f"profiles={details['summary']['profiles']})"
        )


def test_complete_profile_masks_and_v4_action_taxonomy() -> None:
    # Every profile explicitly carries ALL 11 pass keys + max_passes.
    assert tuple(PER_FN_CONFIG_KEYS) == EXPECTED_PASS_KEYS + ("max_passes",)
    for profile in ("skip", "conservative", "balanced", "aggressive"):
        cfg = _config_for_profile(profile)
        assert set(cfg.keys()) == set(EXPECTED_PASS_KEYS) | {"max_passes"}, (
            f"{profile} missing/extra keys: {sorted(cfg)}"
        )
        for k in EXPECTED_PASS_KEYS:
            assert isinstance(cfg[k], bool)
        assert isinstance(cfg["max_passes"], int)
    skip = _config_for_profile("skip")
    assert all(skip[k] is False for k in EXPECTED_PASS_KEYS), (
        f'"skip" must explicitly disable EVERY pass, got {skip}'
    )
    assert skip["max_passes"] == 0
    # Skip config through real rewrite_clif_records must perform ZERO rewrites.
    recs = _chess_fast_records(6)
    skip_map = {str(r["clif_hash"]): _config_for_profile("skip") for r in recs}
    from model.clif_superopt import rewrite_clif_records

    out_skip = rewrite_clif_records(recs, workers=1, per_fn_config=skip_map)
    assert all(not o["rewrites_applied"] for o in out_skip), (
        "skip profile silently ran passes via clif_superopt defaults!"
    )
    assert all(
        o["clif_ir"] == str(r["clif_ir"]).strip("\n")
        for o, r in zip(out_skip, recs)
    )

    # Full v3/v4 action taxonomy covers all rewrite kinds.
    assert len(CLIF_V4_ACTION_NAMES) == 11
    assert set(EXPECTED_PASS_KEYS) == set(CLIF_V4_ACTION_NAMES)
    required_kinds = {
        "select_diamond",
        "dominated_tag_check",
        "global_tag_fold",
        "loop_tag_check_hoist",
        "loop_tag_versioning",
        "duplicate_load_cse",
        "cross_block_load_cse",
        "overflow_check_elimination",
        "overflow_branch_fold",
        "dead_block_prune",
        "dead_instruction_prune",
        "pow2_div_rem",
        "signed_pow2_div_rem",
        "loop_licm",
        "superblock_merge",
        "trampoline_thread",
        "peephole",
    }
    assert required_kinds <= set(REWRITE_KIND_TO_CLIF_V4_ACTION.keys())
    for kind, idx in REWRITE_KIND_TO_CLIF_V4_ACTION.items():
        assert 0 <= idx < len(CLIF_V4_ACTION_NAMES), f"bad action idx for {kind}"
    print("[PASS] test_complete_profile_masks_and_v4_action_taxonomy")


def _find_legacy_ckpt() -> Path:
    candidates = [
        Path("checkpoints/v5/clif_jepa_v5.pt"),
        MAIN_REPO / "checkpoints/v5/clif_jepa_v5.pt",
    ]
    for cand in candidates:
        if cand.exists():
            return cand
    raise FileNotFoundError(
        f"legacy clif_jepa_v5.pt not found; checked {[str(c) for c in candidates]}"
    )


def test_legacy_checkpoint_loading_compatibility() -> None:
    ckpt_path = _find_legacy_ckpt()
    recs = _chess_fast_records(8)
    scores = score_clif_functions(
        ckpt_path, recs, device="cpu", batch_size=4, return_details=True
    )
    # Checkpoint on disk is the 6-class legacy taxonomy; loading + scoring works.
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    assert list(ck["action_names"]) == list(CLIF_ACTION_NAMES)
    assert len(ck["action_names"]) == 6
    assert 0 in REWRITE_KIND_TO_CLIF_V4_ACTION.values()
    per_fn = scores["per_fn_config"]
    assert set(per_fn.keys()) == {str(r["clif_hash"]) for r in recs}
    for fn_cfg in per_fn.values():
        assert set(fn_cfg.keys()) == set(PER_FN_CONFIG_KEYS)
        if fn_cfg["max_passes"] == 0:
            assert all(fn_cfg[k] is False for k in EXPECTED_PASS_KEYS)
    assert scores["summary"]["n_functions"] == len(recs)
    print(
        f"[PASS] test_legacy_checkpoint_loading_compatibility "
        f"(ckpt={ckpt_path.name}, n={len(recs)}, "
        f"profiles={scores['summary']['profiles']})"
    )


def run_all_tests() -> None:
    test_tokenizer_determinism_and_coverage()
    test_leak_free_clif_hash_split()
    test_cli_smoke_training_checkpoint_report_and_scorer()
    test_complete_profile_masks_and_v4_action_taxonomy()
    test_legacy_checkpoint_loading_compatibility()
    print("\nAll 5/5 clif_jepa tests PASSED.")


if __name__ == "__main__":
    run_all_tests()
