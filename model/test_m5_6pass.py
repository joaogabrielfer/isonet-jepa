"""Unit & integration tests for Level-3 6-pass Milo 644d2b7 support, frozen-JEPA PolicyHead
fine-tuning, and unconfounded LOPO HardwareAnnotationHead feature parity (`model/test_m5_6pass.py`).
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import List

import numpy as np
import torch

from model.m5_advisor import generate_pass_plan
from model.train_v5_post_heads import finetune_policy_head
from model.v5_architecture import (
    ACTION_TO_ID,
    NUM_ACTIONS,
    ActionConditionedPassJEPA,
    ElasticLoopedV5Backbone,
    HardwareCostHeadV5,
    V5Config,
    featurize_ranges_and_effects,
)
from model.verify_v5_local import M5_ACTION_TO_ID, M5_SIX_PASSES, M5SexprTokenizer, _pad_seqs
from tools.train_m5_annotator import (
    PGO_FEATURE_NAMES,
    STATIC_FEATURE_NAMES,
    build_feature_matrices,
    extract_pgo_features,
    extract_static_features,
)

MAIN_REPO = Path("/home/joaogabriel/personal/programming/projects/ast-jepa")


def _first_existing(cands: List[Path], what: str) -> Path:
    for p in cands:
        if p.exists():
            return p
    raise AssertionError(f"Missing {what}; checked {[str(c) for c in cands]}")


def test_tokenizer_attempt_and_644d2b7_records() -> None:
    tok = M5SexprTokenizer(max_len=256)

    # 1. Dedicated deterministic token ID for `Attempt` (not <UNK>) and backwards-compatible IDs
    assert "Attempt" in tok.tok2id
    attempt_id = tok.tok2id["Attempt"]
    assert attempt_id != tok.unk_id
    assert attempt_id < 256
    # Verify core existing token IDs were not shifted when `Attempt` was appended
    assert tok.tok2id["<PAD>"] == 0
    assert tok.tok2id["<BOS>"] == 1
    assert tok.tok2id["<EOS>"] == 2
    assert tok.tok2id["<UNK>"] == 3
    assert tok.tok2id["Local"] == 6
    assert tok.tok2id["Call"] == 18

    # 2. Synthetic `Attempt` S-expression encoding + determinism
    expr = ["Attempt", ["Call", ["Global", 12], [["Local", 0], ["Int", 1]], False], ["Int", 0]]
    ids1 = tok.encode(expr)
    ids2 = tok.encode(expr)
    assert ids1 == ids2
    assert ids1[0] == 1 and ids1[-1] == 2
    assert attempt_id in ids1
    assert tok.tok2id["Call"] in ids1
    assert tok.tok2id["INT_0"] in ids1

    # 3. Unknown future tags never crash and map cleanly to <UNK>
    weird = ["FutureUnknownTag", ["AnotherUnknown", None, 3.14, {"k": "v"}], ["Int", 42]]
    weird_ids = tok.encode(weird)
    assert weird_ids[0] == 1 and weird_ids[-1] == 2
    assert tok.unk_id in weird_ids
    assert all(0 <= tid < 256 for tid in weird_ids)

    # 4. Real Milo 644d2b7 records (both pass_pairs.jsonl and pure_costs.jsonl)
    d644 = _first_existing(
        [Path("data/milo_m5_644d2b7"), MAIN_REPO / "data/milo_m5_644d2b7"],
        "data/milo_m5_644d2b7",
    )
    seen_passes = set()
    attempt_found = 0
    for idx, line in enumerate((d644 / "pass_pairs.jsonl").read_text().splitlines()):
        if not line.strip():
            continue
        rec = json.loads(line)
        seen_passes.add(rec["pass"])
        b_ids = tok.encode(rec["before_body"])
        a_ids = tok.encode(rec["after_body"])
        assert b_ids[0] == 1 and b_ids[-1] == 2 and len(b_ids) <= 256
        assert a_ids[0] == 1 and a_ids[-1] == 2 and len(a_ids) <= 256
        if attempt_id in b_ids or attempt_id in a_ids:
            attempt_found += 1
        if idx >= 400 and len(seen_passes) >= 5 and attempt_found > 0:
            break
    assert attempt_found > 0, "Expected at least one real `Attempt` node in 644d2b7 pass_pairs.jsonl"

    # Also verify all 6 passes in 644d2b7 pass_pairs.jsonl map into M5_ACTION_TO_ID
    all_passes_in_file = {
        json.loads(line)["pass"]
        for line in (d644 / "pass_pairs.jsonl").read_text().splitlines()
        if line.strip()
    }
    for p in all_passes_in_file:
        assert p in M5_ACTION_TO_ID, f"Pass {p!r} from 644d2b7 missing from M5_ACTION_TO_ID"
    print(f"[OK] M5SexprTokenizer verified on Attempt, unknown tags, and real 644d2b7 records (passes={sorted(all_passes_in_file)})")


def test_6pass_action_map_and_ckpt_backcompat() -> None:
    # 1. All 6 Milo 644d2b7 passes + identity/none are present and valid within NUM_ACTIONS
    expected_distinct = (*M5_SIX_PASSES, "identity")
    ids = [M5_ACTION_TO_ID[p] for p in expected_distinct]
    assert len(set(ids)) == len(expected_distinct), f"Duplicate IDs among 6 passes + identity: {dict(zip(expected_distinct, ids))}"
    assert all(0 <= i < NUM_ACTIONS for i in ids)
    assert M5_ACTION_TO_ID["none"] == M5_ACTION_TO_ID["identity"]
    # Backwards-compatible with original ACTION_TO_ID
    for k, v in ACTION_TO_ID.items():
        assert M5_ACTION_TO_ID[k] == v

    # 2. Existing 4-pass checkpoint `checkpoints/v5/m5_hardware_v5.pt` loads cleanly & runs in m5_advisor
    ckpt_path = _first_existing(
        [Path("checkpoints/v5/m5_hardware_v5.pt"), MAIN_REPO / "checkpoints/v5/m5_hardware_v5.pt"],
        "checkpoints/v5/m5_hardware_v5.pt",
    )
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = V5Config(**ck["cfg"])
    backbone = ElasticLoopedV5Backbone(cfg).eval()
    backbone.load_state_dict(ck["backbone_state_dict"])
    cost_head = HardwareCostHeadV5(cfg.d_model, cost_dims=3).eval()
    cost_head.load_state_dict(ck["cost_head_state_dict"])
    pass_jepa = ActionConditionedPassJEPA(cfg.d_model, cost_dims=3).eval()
    pass_jepa.load_state_dict(ck["pass_jepa_state_dict"])

    # Forward pass on an `Attempt` AST with the existing 4-pass checkpoint must work cleanly
    tok = M5SexprTokenizer(max_len=cfg.max_seq_len)
    seq = tok.encode(["Attempt", ["Call", ["Global", 4], [["Local", 0]], False], ["Int", 0]])
    x = _pad_seqs([seq], torch.device("cpu"))
    rf, ef = featurize_ranges_and_effects(None, [])
    with torch.no_grad():
        z = backbone.encode(
            x,
            range_feats=torch.tensor([rf], dtype=torch.float32),
            effect_feats=torch.tensor([ef], dtype=torch.float32),
            num_loops=cfg.enc_max_loops,
        )["z"]
        c = cost_head(z)
        logits = pass_jepa.policy_logits(z)
    assert c.shape == (1, 3) and torch.isfinite(c).all()
    assert logits.shape == (1, NUM_ACTIONS) and torch.isfinite(logits).all()

    # Also verify `m5_advisor.generate_pass_plan` runs cleanly on 644d2b7 with existing checkpoint
    data_644 = _first_existing(
        [Path("data/milo_m5_644d2b7/pure_costs.jsonl"), MAIN_REPO / "data/milo_m5_644d2b7/pure_costs.jsonl"],
        "data/milo_m5_644d2b7/pure_costs.jsonl",
    )
    with tempfile.TemporaryDirectory(prefix="m5_6pass_test_") as tmp_s:
        plan = generate_pass_plan(
            data_644,
            ckpt_path,
            Path(tmp_s) / "plan.json",
            program_filter="1-nbody/main.milo",
            emit_callsites=False,
        )
        assert plan["summary"]["num_functions"] > 0
    print("[OK] 6-pass M5_ACTION_TO_ID & backwards-compatible loading of m5_hardware_v5.pt verified")


def test_frozen_jepa_policy_finetune_10_steps() -> None:
    torch.manual_seed(0)
    device = torch.device("cpu")
    cfg = V5Config(
        vocab_size=256,
        d_model=64,
        n_heads=4,
        d_ff=128,
        enc_shared_layers=1,
        enc_min_loops=2,
        enc_max_loops=3,
        max_seq_len=64,
        patch_size=8,
    )
    backbone = ElasticLoopedV5Backbone(cfg).to(device)
    pass_jepa = ActionConditionedPassJEPA(cfg.d_model, cost_dims=3).to(device)
    tok = M5SexprTokenizer(max_len=cfg.max_seq_len)

    # Snapshot all frozen weights before fine-tuning
    bb_before = {k: v.detach().clone() for k, v in backbone.state_dict().items()}
    pj_non_policy_before = {
        k: v.detach().clone()
        for k, v in pass_jepa.state_dict().items()
        if not k.startswith("tactic_policy.")
    }
    policy_before = {
        k: v.detach().clone()
        for k, v in pass_jepa.state_dict().items()
        if k.startswith("tactic_policy.")
    }

    # Synthetic 6-pass + identity dataset
    pass_bodies = {
        "constants": ["Binary", "Add", ["Int", 1], ["Int", 2]],
        "specialize": ["MakeClosure", 1, [["Local", 0]]],
        "fuse": ["Attempt", ["Call", ["Global", 3], [["Local", 0]], False], ["Int", 0]],
        "inline": ["Call", ["Global", 1], [["Local", 0]], False],
        "unbox": ["TupleGet", ["Tuple", [["Local", 0], ["Int", 1]]], 0],
        "fold": ["If", ["Bool", True], ["Local", 0], ["Int", 0]],
        "identity": ["Local", 0],
    }
    rf, ef = featurize_ranges_and_effects(None, [])
    tr_pairs = []
    va_pairs = []
    for pname, body in pass_bodies.items():
        act = M5_ACTION_TO_ID[pname]
        item = {"b_toks": tok.encode(body), "r_feat": rf, "e_feat": ef, "action": act}
        for _ in range(4):
            tr_pairs.append(item)
        va_pairs.append(item)

    res = finetune_policy_head(
        backbone,
        pass_jepa,
        tr_pairs,
        va_pairs,
        cfg,
        device,
        steps=10,
        batch_size=16,
        lr=5e-3,
        label_smoothing=0.05,
        seed=7,
    )
    assert res["steps"] == 10
    assert np.isfinite(res["initial_loss"]) and np.isfinite(res["final_loss"])
    assert res["final_loss"] < res["initial_loss"], f"Expected loss to decrease: {res}"

    # Verify JEPA backbone & non-policy transition predictor were 100% frozen!
    for k, v0 in bb_before.items():
        assert torch.equal(backbone.state_dict()[k], v0), f"Backbone param {k} mutated during frozen policy fine-tune!"
    for k, v0 in pj_non_policy_before.items():
        assert torch.equal(pass_jepa.state_dict()[k], v0), f"PassJEPA non-policy param {k} mutated!"

    # Verify TacticPolicyHead weights actually updated
    changed = any(
        not torch.equal(pass_jepa.state_dict()[k], v0) for k, v0 in policy_before.items()
    )
    assert changed, "Expected TacticPolicyHead weights to update during fine-tuning!"
    print(f"[OK] Frozen-JEPA 10-step PolicyHead fine-tune verified: {res}")


def test_annotator_unconfounded_feature_builders() -> None:
    tok = M5SexprTokenizer(max_len=256)
    rng = np.random.default_rng(123)

    for corpus_name in ("milo_m5_c4ae132", "milo_m5_644d2b7"):
        data_path = _first_existing(
            [Path(f"data/{corpus_name}/pure_costs.jsonl"), MAIN_REPO / f"data/{corpus_name}/pure_costs.jsonl"],
            f"data/{corpus_name}/pure_costs.jsonl",
        )
        recs = []
        for line in data_path.read_text().splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("body"):
                recs.append(r)
            if len(recs) >= 16:
                break
        assert len(recs) == 16

        fns = []
        for r in recs:
            seq = tok.encode(r["body"])
            fns.append(
                {
                    "z": rng.standard_normal(256).astype(np.float32),
                    "pred_c": rng.standard_normal(3).astype(np.float32),
                    "probs": rng.random(NUM_ACTIONS).astype(np.float32),
                    "static_feat": extract_static_features(r, len(seq)),
                    "pgo_feat": extract_pgo_features(r),
                }
            )

        # 1. Static-only: identical static features for JEPA and No-JEPA
        X_j_s, X_r_s = build_feature_matrices(fns, with_pgo=False)
        assert X_r_s.shape == (16, len(STATIC_FEATURE_NAMES))
        assert X_j_s.shape == (16, 256 + 3 + NUM_ACTIONS + len(STATIC_FEATURE_NAMES))
        assert np.array_equal(X_j_s[:, -X_r_s.shape[1] :], X_r_s), "Confound detected in static-only features!"

        # 2. Static + PGO: identical static+PGO features for JEPA and No-JEPA
        X_j_p, X_r_p = build_feature_matrices(fns, with_pgo=True)
        expected_shared = len(STATIC_FEATURE_NAMES) + len(PGO_FEATURE_NAMES)
        assert X_r_p.shape == (16, expected_shared)
        assert X_j_p.shape == (16, 256 + 3 + NUM_ACTIONS + expected_shared)
        assert np.array_equal(X_j_p[:, -X_r_p.shape[1] :], X_r_p), "Confound detected in static+pgo features!"

        # 3. Verify static features have ZERO PGO leakage (invariant to mutating num_calls & median_ns)
        r0 = dict(recs[0])
        r0_mut = dict(recs[0])
        r0_mut["num_calls"] = (r0.get("num_calls") or 0) + 999999
        r0_mut["median_ns"] = 123456.7
        sf0 = extract_static_features(r0, 42)
        sf1 = extract_static_features(r0_mut, 42)
        assert np.array_equal(sf0, sf1), "Static features leaked PGO fields!"
        pf0 = extract_pgo_features(r0)
        pf1 = extract_pgo_features(r0_mut)
        assert not np.array_equal(pf0, pf1), "PGO features did not reflect num_calls/median_ns!"

    print("[OK] Unconfounded LOPO feature builders verified (static-only & static+pgo, c4ae132 & 644d2b7)")


if __name__ == "__main__":
    test_tokenizer_attempt_and_644d2b7_records()
    test_6pass_action_map_and_ckpt_backcompat()
    test_frozen_jepa_policy_finetune_10_steps()
    test_annotator_unconfounded_feature_builders()
