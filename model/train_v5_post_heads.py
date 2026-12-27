"""Train and save the two local ($0) v5 post-training heads:

1. `checkpoints/v5/cegis_v5.pt`:
   Full `CegisRepairHead` trained on frozen `checkpoints/v5/jepa_v5.pt` (`d_model=512`)
   using all 6,000 real 64-bit Z3 `--trap-overflow` `sat` counterexample repair pairs
   (`data/cegis_v5_pairs.jsonl`, strict leak-free split grouped by `orig_tokens`),
   evaluated end-to-end with real Z3 `--trap-overflow` + `checkpoints/v5/decoder_v5_dpo.pt`.

2. `checkpoints/v5/m5_hardware_v5.pt`:
   Full `ElasticLoopedV5Backbone` + `HardwareCostHeadV5` (real native x86-64 `ns/call`,
   x86 `machine_code_bytes`, bytecode ops) + residual `ActionConditionedPassJEPA` +
   `TacticPolicyHead` trained on the full 12-program M5 corpus (`data/milo_m5_c4ae132/`,
   20,519 functions, 14,092 native x86 ns/call timings, 6,499 pass pairs, strict leak-free
   `body_hash` & `before_hash` splits).
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from model.architecture import ASTDecoder, ASTJepaBackbone, ModelConfig
from model.decoding import type_masked_beam_search_batch
from model.v5_architecture import (
    ACTION_TO_ID,
    NUM_ACTIONS,
    ActionConditionedPassJEPA,
    CegisRepairHead,
    ElasticLoopedV5Backbone,
    HardwareCostHeadV5,
    V5Config,
    featurize_counterexample,
    featurize_ranges_and_effects,
)
from model.verifier_client import VerifierClient
from model.verify_v5_local import M5_ACTION_TO_ID, M5_SIX_PASSES, M5SexprTokenizer, _pad_seqs, _pairwise_acc
from model.vocab import ID_BOS, ID_EOS, ID_PAD, compute_tree_positions_np


def _encode_jepa_batch(
    backbone: ASTJepaBackbone,
    tok_lists: List[List[int]],
    device: torch.device,
    max_len: int = 128,
    bs: int = 256,
) -> torch.Tensor:
    n = len(tok_lists)
    arr = np.full((n, max_len), ID_PAD, dtype=np.int64)
    for i, toks in enumerate(tok_lists):
        m = min(len(toks), max_len - 2)
        arr[i, 0] = ID_BOS
        arr[i, 1 : 1 + m] = toks[:m]
        arr[i, 1 + m] = ID_EOS
    use_tree = backbone.cfg.tree_pos or backbone.cfg.hier_pool
    depths_np = slots_np = None
    if use_tree:
        depths_np, slots_np = compute_tree_positions_np(arr)
    outs = []
    # Stage 2: Freeze JEPA backbone + hardware cost head and fine-tune dedicated TacticPolicyHead
    ft_metrics = finetune_policy_head(
        backbone,
        pass_jepa,
        tr_pairs,
        va_pairs,
        cfg,
        device,
        steps=finetune_policy_steps,
    )
    if finetune_policy_steps > 0:
        print(
            f"  [m5-v5 policy-ft {finetune_policy_steps} steps] "
            f"val_acc: {ft_metrics['before_acc_pct']:.2f}% -> {ft_metrics['after_acc_pct']:.2f}% | "
            f"per_pass={ft_metrics['per_pass_val_acc_pct']}",
            flush=True,
        )

    backbone.eval()
    with torch.no_grad():
        for s in range(0, n, bs):
            e = min(n, s + bs)
            b_np = arr[s:e]
            non_pad = (b_np != ID_PAD).any(axis=0)
            L = max(int(np.where(non_pad)[0][-1]) + 1, 2) if non_pad.any() else 2
            tt = torch.from_numpy(b_np[:, :L]).to(device)
            td = torch.from_numpy(depths_np[s:e, :L].astype(np.int64)).to(device) if depths_np is not None else None
            ts = torch.from_numpy(slots_np[s:e, :L].astype(np.int64)).to(device) if slots_np is not None else None
            outs.append(
                backbone.encode(tt, num_loops=backbone.cfg.enc_min_loops, dynamic_halt=False, tree_depths=td, tree_slots=ts)
                .float()
                .cpu()
            )
    return torch.cat(outs, dim=0)


def train_cegis_v5(
    cegis_jsonl: Path,
    jepa_ckpt_path: Path,
    dec_ckpt_path: Path,
    out_path: Path,
    device: torch.device,
    steps: int = 900,
    batch_size: int = 128,
    eval_n: int = 50,
) -> Dict[str, object]:
    print("\n=== [1/2] Training Full v5 CegisRepairHead on 6,000 Real Z3 Counterexamples ===", flush=True)
    t0 = time.perf_counter()

    jc = torch.load(jepa_ckpt_path, map_location=device, weights_only=False)
    dc = torch.load(dec_ckpt_path, map_location=device, weights_only=False)
    enc_cfg = ModelConfig.from_dict(jc["cfg"])
    dec_cfg = ModelConfig.from_dict(dc["cfg"])

    backbone = ASTJepaBackbone(enc_cfg).to(device).eval()
    backbone.load_state_dict(jc["state_dict"])
    decoder = ASTDecoder(dec_cfg).to(device).eval()
    decoder.load_state_dict(dc["decoder_state_dict"])

    items: List[dict] = []
    for line in cegis_jsonl.read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        orig = [int(t) for t in r["orig_tokens"]]
        bug = [int(t) for t in r["buggy_tokens"]]
        opt = [int(t) for t in r["opt_tokens"]]
        ty = [int(t) for t in r["type_tokens"]]
        if max(len(orig), len(bug), len(opt)) > enc_cfg.max_seq_len - 2:
            continue
        items.append(
            {
                "orig": orig,
                "bug": bug,
                "opt": opt,
                "ty": ty,
                "bounds": r.get("param_bounds"),
                "ce_feat": featurize_counterexample(r["counterexample"]),
                "orig_key": tuple(orig),
            }
        )

    # Strict leak-free 85/15 split grouped by `orig_key`!
    rng = random.Random(42)
    orig_keys = sorted({x["orig_key"] for x in items})
    rng.shuffle(orig_keys)
    split_k = int(0.85 * len(orig_keys))
    tr_keys = set(orig_keys[:split_k])

    tr_items = [x for x in items if x["orig_key"] in tr_keys]
    va_items = [x for x in items if x["orig_key"] not in tr_keys]
    print(f"[cegis-v5] total={len(items):,} | train={len(tr_items):,} | unseen_val={len(va_items):,}", flush=True)

    all_items = tr_items + va_items
    z_orig_raw = _encode_jepa_batch(backbone, [x["orig"] for x in all_items], device, max_len=enc_cfg.max_seq_len)
    z_bug_raw = _encode_jepa_batch(backbone, [x["bug"] for x in all_items], device, max_len=enc_cfg.max_seq_len)
    z_opt_raw = _encode_jepa_batch(backbone, [x["opt"] for x in all_items], device, max_len=enc_cfg.max_seq_len)
    raw_opt_norm = float(z_opt_raw[: len(tr_items)].norm(dim=-1).mean().item())

    z_orig = F.normalize(z_orig_raw, dim=-1).to(device)
    z_bug = F.normalize(z_bug_raw, dim=-1).to(device)
    z_opt = F.normalize(z_opt_raw, dim=-1).to(device)
    ce_t = torch.tensor([x["ce_feat"] for x in all_items], dtype=torch.float32, device=device)

    n_tr = len(tr_items)
    repair_head = CegisRepairHead(d_model=enc_cfg.d_model).to(device)
    opt_r = torch.optim.AdamW(repair_head.parameters(), lr=1e-3, weight_decay=1e-2)
    sched_r = torch.optim.lr_scheduler.CosineAnnealingLR(opt_r, T_max=steps)

    for step in range(1, steps + 1):
        repair_head.train()
        idx = torch.randint(0, n_tr, (min(batch_size, n_tr),), device=device)
        opt_r.zero_grad(set_to_none=True)
        z_pred = repair_head(z_orig[idx], z_bug[idx], ce_t[idx])
        loss = (1.0 - F.cosine_similarity(z_pred, z_opt[idx])).mean() + 0.5 * F.mse_loss(z_pred, z_opt[idx])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(repair_head.parameters(), 1.0)
        opt_r.step()
        sched_r.step()

    repair_head.eval()
    with torch.no_grad():
        z_rep_va = repair_head(z_orig[n_tr:], z_bug[n_tr:], ce_t[n_tr:])
        cos_orig_opt = float(F.cosine_similarity(z_orig[n_tr:], z_opt[n_tr:]).mean().item())
        cos_bug_opt = float(F.cosine_similarity(z_bug[n_tr:], z_opt[n_tr:]).mean().item())
        cos_rep_opt = float(F.cosine_similarity(z_rep_va, z_opt[n_tr:]).mean().item())

    # End-to-end Z3 --trap-overflow verified recovery on unseen held-out near-misses!
    # Pick distinct orig_keys from va_items so every test case is unique
    seen_va = set()
    eval_indices: List[int] = []
    for i, item in enumerate(va_items):
        if item["orig_key"] not in seen_va and item["bounds"] is None:
            seen_va.add(item["orig_key"])
            eval_indices.append(i)
            if len(eval_indices) >= eval_n:
                break

    recovered_z3 = 0
    exact_opt_hits = 0
    baseline_recovered = 0
    union_recovered = 0
    cegis_only_rescues = 0
    with VerifierClient() as verifier:
        for idx_local in eval_indices:
            item = va_items[idx_local]
            c_zero = torch.zeros((1, dec_cfg.cost_dims), device=device)

            # Baseline: decode directly from z_orig without CEGIS repair
            z_o = (z_orig[n_tr + idx_local] * raw_opt_norm).unsqueeze(0)
            base_dec = type_masked_beam_search_batch(decoder, z_o, item["ty"], target_costs=c_zero, beam_size=6, max_steps=64)
            base_ok = False
            for toks, _ in base_dec:
                if toks == item["opt"]:
                    base_ok = True
                    break
                if toks == item["orig"] or toks == item["bug"]:
                    continue
                vr = verifier.verify(item["orig"], toks, probes=12, smt_prove=True, trap_overflow=True)
                if vr.get("ok") and vr.get("smt_proven"):
                    base_ok = True
                    break
            if base_ok:
                baseline_recovered += 1

            # CEGIS-repaired latent decoding
            z_r = (z_rep_va[idx_local] * raw_opt_norm).unsqueeze(0)
            rep_dec = type_masked_beam_search_batch(decoder, z_r, item["ty"], target_costs=c_zero, beam_size=6, max_steps=64)
            found_valid = False
            for toks, _ in rep_dec:
                if toks == item["opt"]:
                    exact_opt_hits += 1
                    found_valid = True
                    break
                if toks == item["orig"] or toks == item["bug"]:
                    continue
                vr = verifier.verify(item["orig"], toks, probes=12, smt_prove=True, trap_overflow=True)
                if vr.get("ok") and vr.get("smt_proven"):
                    found_valid = True
                    break
            if found_valid:
                recovered_z3 += 1
            if base_ok or found_valid:
                union_recovered += 1
            if found_valid and not base_ok:
                cegis_only_rescues += 1

    res = {
        "total_pairs": len(items),
        "train_pairs": len(tr_items),
        "unseen_val_pairs": len(va_items),
        "d_model": enc_cfg.d_model,
        "params": sum(p.numel() for p in repair_head.parameters()),
        "raw_opt_norm": round(raw_opt_norm, 4),
        "val_cos_orig_to_opt": round(cos_orig_opt, 4),
        "val_cos_nearmiss_to_opt": round(cos_bug_opt, 4),
        "val_cos_cegis_repaired_to_opt": round(cos_rep_opt, 4),
        "cos_lift": round(cos_rep_opt - cos_bug_opt, 4),
        "end_to_end_eval_n": len(eval_indices),
        "baseline_no_cegis_z3_recovered": baseline_recovered,
        "cegis_z3_recovered": recovered_z3,
        "cegis_z3_recovery_rate_pct": round(100.0 * recovered_z3 / max(len(eval_indices), 1), 1),
        "union_z3_recovered": union_recovered,
        "union_z3_recovery_rate_pct": round(100.0 * union_recovered / max(len(eval_indices), 1), 1),
        "cegis_only_rescues": cegis_only_rescues,
        "exact_opt_hits": exact_opt_hits,
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "d_model": enc_cfg.d_model,
            "raw_opt_norm": raw_opt_norm,
            "state_dict": {k: v.cpu() for k, v in repair_head.state_dict().items()},
            "metrics": res,
        },
        out_path,
    )
    print(f"[cegis-v5] Saved -> {out_path}\n{json.dumps(res, indent=2)}", flush=True)
    return res


def finetune_policy_head(
    backbone: ElasticLoopedV5Backbone,
    pass_jepa: ActionConditionedPassJEPA,
    tr_pairs: List[dict],
    va_pairs: List[dict],
    cfg: V5Config,
    device: torch.device,
    steps: int = 400,
    batch_size: int = 128,
    lr: float = 2e-3,
    label_smoothing: float = 0.05,
    seed: int = 42,
) -> Dict[str, object]:
    """Freeze the JEPA backbone + transition predictor and fine-tune ONLY `pass_jepa.tactic_policy`.

    Uses damped inverse-frequency class weights + label smoothing across all active passes
    (supporting all 6 Milo 644d2b7 passes + identity/none) while guaranteeing zero drift
    in frozen JEPA embeddings and hardware cost predictions.
    """
    if steps <= 0 or not tr_pairs:
        return {
            "steps": 0,
            "before_acc_pct": 0.0,
            "after_acc_pct": 0.0,
            "initial_loss": 0.0,
            "final_loss": 0.0,
            "per_pass_val_acc_pct": {},
        }

    # Save original requires_grad flags and freeze everything except `pass_jepa.tactic_policy`
    bb_grad_state = [p.requires_grad for p in backbone.parameters()]
    pj_grad_state = [p.requires_grad for p in pass_jepa.parameters()]
    for p in backbone.parameters():
        p.requires_grad_(False)
    for name, p in pass_jepa.named_parameters():
        p.requires_grad_(name.startswith("tactic_policy."))

    backbone.eval()

    def _encode_pairs(pairs: List[dict]) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        z_fast_list, z_deep_list, act_list = [], [], []
        with torch.no_grad():
            for i in range(0, len(pairs), 128):
                chunk = pairs[i : i + 128]
                xb = _pad_seqs([c["b_toks"] for c in chunk], device)
                rf = torch.tensor([c["r_feat"] for c in chunk], dtype=torch.float32, device=device)
                ef = torch.tensor([c["e_feat"] for c in chunk], dtype=torch.float32, device=device)
                z_f = backbone.encode(xb, range_feats=rf, effect_feats=ef, num_loops=cfg.enc_min_loops)["z"]
                z_d = backbone.encode(xb, range_feats=rf, effect_feats=ef, num_loops=cfg.enc_max_loops)["z"]
                z_fast_list.append(z_f.detach())
                z_deep_list.append(z_d.detach())
                act_list.extend(int(c["action"]) for c in chunk)
        return (
            torch.cat(z_fast_list, dim=0),
            torch.cat(z_deep_list, dim=0),
            torch.tensor(act_list, dtype=torch.long, device=device),
        )

    id_to_pass: Dict[int, str] = {}
    for pname in (*M5_SIX_PASSES, "identity"):
        id_to_pass[M5_ACTION_TO_ID[pname]] = pname
    for pname, pid in ACTION_TO_ID.items():
        id_to_pass.setdefault(pid, pname)

    def _eval_policy(z_eval: torch.Tensor, y_eval: torch.Tensor) -> Tuple[float, Dict[str, float]]:
        if z_eval.shape[0] == 0:
            return 0.0, {}
        pass_jepa.tactic_policy.eval()
        with torch.no_grad():
            preds = pass_jepa.policy_logits(z_eval).argmax(dim=-1)
            overall = 100.0 * float((preds == y_eval).float().mean().item())
            per_pass: Dict[str, float] = {}
            for cid in sorted(set(y_eval.tolist())):
                mask = y_eval == cid
                per_pass[id_to_pass.get(cid, str(cid))] = round(
                    100.0 * float((preds[mask] == y_eval[mask]).float().mean().item()), 2
                )
        return round(overall, 2), per_pass

    try:
        z_tr_fast, z_tr_deep, y_tr = _encode_pairs(tr_pairs)
        if va_pairs:
            z_va_fast, _, y_va = _encode_pairs(va_pairs)
        else:
            z_va_fast = torch.empty((0, cfg.d_model), device=device)
            y_va = torch.empty((0,), dtype=torch.long, device=device)

        before_acc, _ = _eval_policy(z_va_fast, y_va)

        # Damped inverse-frequency class weights so rare passes (fold/unbox/fuse) get signal
        # without sacrificing overall accuracy on dominant passes (inline/specialize/constants).
        num_actions = pass_jepa.tactic_policy[-1].out_features
        counts = torch.bincount(y_tr, minlength=num_actions).float()
        active = counts > 0
        class_weights = torch.ones(num_actions, dtype=torch.float32, device=device)
        if active.any():
            n_total = counts[active].sum()
            n_active = active.sum().float()
            raw_w = (n_total / (n_active * counts[active])).pow(0.25)
            class_weights[active] = raw_w.clamp(min=0.5, max=4.0)

        # Train on both T_min and T_max frozen embeddings for elastic-depth invariance
        z_tr_all = torch.cat([z_tr_fast, z_tr_deep], dim=0)
        y_tr_all = torch.cat([y_tr, y_tr], dim=0)
        n_tr = z_tr_all.shape[0]

        policy_params = list(pass_jepa.tactic_policy.parameters())
        opt = torch.optim.AdamW(policy_params, lr=lr, weight_decay=1e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
        gen = torch.Generator(device=device)
        gen.manual_seed(seed)

        initial_loss = 0.0
        final_loss = 0.0
        bs = min(batch_size, n_tr)
        for step in range(1, steps + 1):
            pass_jepa.tactic_policy.train()
            idx = torch.randint(0, n_tr, (bs,), generator=gen, device=device)
            opt.zero_grad(set_to_none=True)
            logits = pass_jepa.policy_logits(z_tr_all[idx])
            loss = F.cross_entropy(
                logits,
                y_tr_all[idx],
                weight=class_weights,
                label_smoothing=label_smoothing,
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy_params, 1.0)
            opt.step()
            sched.step()
            lv = float(loss.item())
            if step == 1:
                initial_loss = lv
            final_loss = lv

        after_acc, per_pass_acc = _eval_policy(z_va_fast, y_va)
        return {
            "steps": int(steps),
            "before_acc_pct": before_acc,
            "after_acc_pct": after_acc,
            "initial_loss": round(initial_loss, 4),
            "final_loss": round(final_loss, 4),
            "per_pass_val_acc_pct": per_pass_acc,
        }
    finally:
        for p, flag in zip(backbone.parameters(), bb_grad_state):
            p.requires_grad_(flag)
        for p, flag in zip(pass_jepa.parameters(), pj_grad_state):
            p.requires_grad_(flag)


def train_m5_hardware_v5(
    corpus_dir: Path,
    out_path: Path,
    device: torch.device,
    steps: int = 1000,
    batch_size: int = 64,
    finetune_policy_steps: int = 400,
) -> Dict[str, object]:
    print(f"\n=== [2/2] Training Full M5 HardwareCostHeadV5 + Residual Action-JEPA on {corpus_dir} ===", flush=True)
    t0 = time.perf_counter()
    tok = M5SexprTokenizer(max_len=256)

    # Deduplicate by body_hash for strict leak-free split
    by_hash: Dict[str, dict] = {}
    for line in (corpus_dir / "pure_costs.jsonl").read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        bh = r.get("body_hash")
        if not bh or not r.get("body"):
            continue
        if bh not in by_hash:
            by_hash[bh] = r
        else:
            prev = by_hash[bh]
            if r.get("median_ns") is not None and prev.get("median_ns") is None:
                by_hash[bh] = r

    all_recs = list(by_hash.values())
    rng = random.Random(42)
    rng.shuffle(all_recs)
    split = int(0.8 * len(all_recs))
    tr_recs, va_recs = all_recs[:split], all_recs[split:]

    def prep_cost_item(r: dict) -> dict:
        p_f, e_f = featurize_ranges_and_effects(r.get("param_ranges"), r.get("effects", []))
        m_ns = r.get("median_ns")
        m_bytes = r.get("machine_code_bytes") or 0
        ops = r.get("bytecode_total_ops") or r.get("bytecode_ops") or 1
        return {
            "toks": tok.encode(r["body"]),
            "r_feat": p_f,
            "e_feat": e_f,
            "y_ns": math.log1p(max(float(m_ns), 0.0)) if m_ns is not None else 0.0,
            "has_ns": 1.0 if (m_ns is not None and float(m_ns) > 0.0) else 0.0,
            "y_bytes": math.log1p(max(float(m_bytes), 0.0)),
            "has_bytes": 1.0 if m_bytes > 0 else 0.0,
            "y_ops": math.log1p(max(float(ops), 1.0)),
        }

    tr_cost = [prep_cost_item(r) for r in tr_recs]
    va_cost = [prep_cost_item(r) for r in va_recs]
    timed_tr = [x for x in tr_cost if x["has_ns"] > 0.5]

    pair_by_key: Dict[Tuple[str, str], dict] = {}
    for line in (corpus_dir / "pass_pairs.jsonl").read_text().splitlines():
        if not line.strip():
            continue
        p = json.loads(line)
        if p.get("pass") not in M5_ACTION_TO_ID:
            continue
        k = (p["before_hash"], p["after_hash"])
        if k not in pair_by_key:
            pair_by_key[k] = p

    before_hashes = sorted({p["before_hash"] for p in pair_by_key.values()})
    rng.shuffle(before_hashes)
    tr_bh = set(before_hashes[: int(0.8 * len(before_hashes))])
    tr_pairs, va_pairs = [], []
    for p in pair_by_key.values():
        p_f, e_f = featurize_ranges_and_effects(None, p.get("effects", []))
        item = {
            "b_toks": tok.encode(p["before_body"]),
            "a_toks": tok.encode(p["after_body"]),
            "r_feat": p_f,
            "e_feat": e_f,
            "action": M5_ACTION_TO_ID[p["pass"]],
        }
        (tr_pairs if p["before_hash"] in tr_bh else va_pairs).append(item)

    print(
        f"[m5-v5] unique_fns={len(all_recs):,} (train={len(tr_cost):,}, val={len(va_cost):,}, timed_tr={len(timed_tr):,}) | "
        f"pass_pairs={len(pair_by_key):,} (train={len(tr_pairs):,}, val={len(va_pairs):,})",
        flush=True,
    )

    cfg = V5Config(
        vocab_size=256,
        d_model=256,
        n_heads=4,
        d_ff=1024,
        enc_shared_layers=2,
        enc_min_loops=3,
        enc_max_loops=6,
        max_seq_len=256,
    )
    backbone = ElasticLoopedV5Backbone(cfg).to(device)
    cost_head = HardwareCostHeadV5(cfg.d_model, cost_dims=3).to(device)
    pass_jepa = ActionConditionedPassJEPA(cfg.d_model, cost_dims=3).to(device)

    params = list(backbone.parameters()) + list(cost_head.parameters()) + list(pass_jepa.parameters())
    n_params = sum(p.numel() for p in params)
    opt = torch.optim.AdamW(params, lr=5e-4, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    for step in range(1, steps + 1):
        backbone.train()
        cost_head.train()
        pass_jepa.train()
        opt.zero_grad(set_to_none=True)

        k_ns = min(len(timed_tr), batch_size // 2)
        c_batch = rng.sample(timed_tr, k_ns) + rng.sample(tr_cost, batch_size - k_ns)
        p_batch = rng.sample(tr_pairs, min(len(tr_pairs), batch_size // 2))

        x_c = _pad_seqs([x["toks"] for x in c_batch], device)
        rf_c = torch.tensor([x["r_feat"] for x in c_batch], dtype=torch.float32, device=device)
        ef_c = torch.tensor([x["e_feat"] for x in c_batch], dtype=torch.float32, device=device)
        y_ns = torch.tensor([x["y_ns"] for x in c_batch], dtype=torch.float32, device=device)
        m_ns = torch.tensor([x["has_ns"] for x in c_batch], dtype=torch.float32, device=device)
        y_by = torch.tensor([x["y_bytes"] for x in c_batch], dtype=torch.float32, device=device)
        m_by = torch.tensor([x["has_bytes"] for x in c_batch], dtype=torch.float32, device=device)
        y_op = torch.tensor([x["y_ops"] for x in c_batch], dtype=torch.float32, device=device)

        x_pb = _pad_seqs([x["b_toks"] for x in p_batch], device)
        x_pa = _pad_seqs([x["a_toks"] for x in p_batch], device)
        rf_p = torch.tensor([x["r_feat"] for x in p_batch], dtype=torch.float32, device=device)
        ef_p = torch.tensor([x["e_feat"] for x in p_batch], dtype=torch.float32, device=device)
        act_p = torch.tensor([x["action"] for x in p_batch], dtype=torch.long, device=device)

        with torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=(device.type == "cuda")):
            enc_c = backbone.encode(x_c, range_feats=rf_c, effect_feats=ef_c, return_dual_depth=True)
            pred_c = cost_head(enc_c["z"])
            loss_bytes = (F.smooth_l1_loss(pred_c[:, 1], y_by, reduction="none") * m_by).sum() / m_by.sum().clamp(min=1.0)
            loss_ops = F.smooth_l1_loss(pred_c[:, 2], y_op)
            loss_ns = (F.smooth_l1_loss(pred_c[:, 0], y_ns, reduction="none") * m_ns).sum() / m_ns.sum().clamp(min=1.0)
            loss_elastic = enc_c["elastic_loss"]

            z_b = backbone.encode(x_pb, range_feats=rf_p, effect_feats=ef_p, num_loops=cfg.enc_min_loops)["z"]
            with torch.no_grad():
                z_a = backbone.encode(x_pa, range_feats=rf_p, effect_feats=ef_p, num_loops=cfg.enc_min_loops)["z"]
            edit_pred, z_a_pred, _ = pass_jepa.predict_residual_edit(z_b, act_p)
            true_edit = z_a - z_b.detach()
            active_edit = true_edit.norm(dim=-1) > 1e-3
            loss_edit_dir = (
                (1.0 - F.cosine_similarity(edit_pred[active_edit], true_edit[active_edit])).mean()
                if active_edit.any()
                else torch.tensor(0.0, device=device)
            )
            loss_edit_mse = F.mse_loss(edit_pred, true_edit)
            logits_nce = (z_a_pred @ z_a.t()) / 0.12
            labels_nce = torch.arange(z_a.shape[0], device=device)
            loss_pass_jepa = 0.4 * F.cross_entropy(logits_nce, labels_nce) + loss_edit_dir + 2.0 * loss_edit_mse
            loss_policy = F.cross_entropy(pass_jepa.policy_logits(z_b), act_p)

            loss = loss_bytes + loss_ops + 1.5 * loss_ns + 0.5 * loss_elastic + 0.6 * loss_pass_jepa + 0.4 * loss_policy

        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        scaler.step(opt)
        scaler.update()
        sched.step()

        if step % 250 == 0 or step == steps:
            print(
                f"  [m5-v5 step {step:4d}/{steps}] loss={loss.item():.3f} ns={loss_ns.item():.3f} "
                f"bytes={loss_bytes.item():.3f} policy={loss_policy.item():.3f} elapsed={time.perf_counter()-t0:.1f}s",
                flush=True,
            )

    # Stage 2: Freeze JEPA backbone + hardware cost head and fine-tune dedicated TacticPolicyHead
    ft_metrics = finetune_policy_head(
        backbone,
        pass_jepa,
        tr_pairs,
        va_pairs,
        cfg,
        device,
        steps=finetune_policy_steps,
    )
    if finetune_policy_steps > 0:
        print(
            f"  [m5-v5 policy-ft {finetune_policy_steps} steps] "
            f"val_acc: {ft_metrics['before_acc_pct']:.2f}% -> {ft_metrics['after_acc_pct']:.2f}% | "
            f"per_pass={ft_metrics['per_pass_val_acc_pct']}",
            flush=True,
        )

    backbone.eval()
    cost_head.eval()
    pass_jepa.eval()
    with torch.no_grad():
        preds_all, y_ns_all, m_ns_all, y_by_all, m_by_all, y_op_all = [], [], [], [], [], []
        cos_3_6, cos_6_12 = [], []
        for i in range(0, len(va_cost), 64):
            chunk = va_cost[i : i + 64]
            x = _pad_seqs([c["toks"] for c in chunk], device)
            rf = torch.tensor([c["r_feat"] for c in chunk], dtype=torch.float32, device=device)
            ef = torch.tensor([c["e_feat"] for c in chunk], dtype=torch.float32, device=device)
            z_fast = backbone.encode(x, range_feats=rf, effect_feats=ef, num_loops=cfg.enc_min_loops)["z"]
            z_deep = backbone.encode(x, range_feats=rf, effect_feats=ef, num_loops=cfg.enc_max_loops)["z"]
            if i == 0:
                z_ext = backbone.encode(x, range_feats=rf, effect_feats=ef, num_loops=12)["z"]
                cos_6_12.append(float(F.cosine_similarity(z_deep, z_ext).mean().item()))
            cos_3_6.append(float(F.cosine_similarity(z_fast, z_deep).mean().item()))
            preds_all.append(cost_head(z_deep))
            y_ns_all.extend(c["y_ns"] for c in chunk)
            m_ns_all.extend(c["has_ns"] for c in chunk)
            y_by_all.extend(c["y_bytes"] for c in chunk)
            m_by_all.extend(c["has_bytes"] for c in chunk)
            y_op_all.extend(c["y_ops"] for c in chunk)

        preds = torch.cat(preds_all, dim=0).cpu().numpy()
        y_ns_np = np.array(y_ns_all)
        m_ns_np = np.array(m_ns_all) > 0.5
        y_by_np = np.array(y_by_all)
        m_by_np = np.array(m_by_all) > 0.5
        y_op_np = np.array(y_op_all)

        ns_mae = float(np.abs(preds[m_ns_np, 0] - y_ns_np[m_ns_np]).mean())
        ns_pair_acc = _pairwise_acc(
            torch.from_numpy(preds[m_ns_np, 0]), torch.from_numpy(y_ns_np[m_ns_np])
        )
        by_mae = float(np.abs(preds[m_by_np, 1] - y_by_np[m_by_np]).mean())
        by_pair_acc = _pairwise_acc(
            torch.from_numpy(preds[m_by_np, 1]), torch.from_numpy(y_by_np[m_by_np])
        )
        op_mae = float(np.abs(preds[:, 2] - y_op_np).mean())

        # Residual Action-JEPA & TacticPolicyHead on unseen pass pairs!
        edit_cos_list, pred_cos_list, id_cos_list = [], [], []
        pol_correct = pol_total = 0
        for i in range(0, len(va_pairs), 64):
            chunk = va_pairs[i : i + 64]
            xb = _pad_seqs([c["b_toks"] for c in chunk], device)
            xa = _pad_seqs([c["a_toks"] for c in chunk], device)
            rf = torch.tensor([c["r_feat"] for c in chunk], dtype=torch.float32, device=device)
            ef = torch.tensor([c["e_feat"] for c in chunk], dtype=torch.float32, device=device)
            act = torch.tensor([c["action"] for c in chunk], dtype=torch.long, device=device)
            zb = backbone.encode(xb, range_feats=rf, effect_feats=ef, num_loops=cfg.enc_min_loops)["z"]
            za = backbone.encode(xa, range_feats=rf, effect_feats=ef, num_loops=cfg.enc_min_loops)["z"]
            edit_pred, za_pred, _ = pass_jepa.predict_residual_edit(zb, act)
            true_edit = za - zb
            active = true_edit.norm(dim=-1) > 1e-3
            if active.any():
                edit_cos_list.append(float(F.cosine_similarity(edit_pred[active], true_edit[active]).mean().item()))
            pred_cos_list.append(float(F.cosine_similarity(za_pred, za).mean().item()))
            id_cos_list.append(float(F.cosine_similarity(zb, za).mean().item()))
            pol_preds = pass_jepa.policy_logits(zb).argmax(dim=-1)
            pol_correct += int((pol_preds == act).sum().item())
            pol_total += len(chunk)

    res = {
        "corpus": str(corpus_dir),
        "params": n_params,
        "train_fns": len(tr_cost),
        "val_fns": len(va_cost),
        "val_timed_ns_fns": int(m_ns_np.sum()),
        "val_bytes_fns": int(m_by_np.sum()),
        "val_pass_pairs": len(va_pairs),
        "val_ns_log_mae": round(ns_mae, 4),
        "val_ns_pairwise_acc_pct": round(100.0 * ns_pair_acc, 2),
        "val_bytes_log_mae": round(by_mae, 4),
        "val_bytes_pairwise_acc_pct": round(100.0 * by_pair_acc, 2),
        "val_ops_log_mae": round(op_mae, 4),
        "elastic_cos_T3_vs_T6": round(float(np.mean(cos_3_6)), 4),
        "elastic_cos_T6_vs_T12_extrap": round(float(np.mean(cos_6_12)), 4),
        "residual_edit_dir_cos": round(float(np.mean(edit_cos_list)), 4),
        "pass_jepa_pred_cos": round(float(np.mean(pred_cos_list)), 4),
        "pass_jepa_identity_cos": round(float(np.mean(id_cos_list)), 4),
        "tactic_policy_acc_before_ft_pct": ft_metrics["before_acc_pct"] if finetune_policy_steps > 0 else round(100.0 * pol_correct / max(pol_total, 1), 2),
        "tactic_policy_acc_pct": round(100.0 * pol_correct / max(pol_total, 1), 2),
        "tactic_policy_per_pass_acc_pct": ft_metrics["per_pass_val_acc_pct"],
        "finetune_policy_steps": int(finetune_policy_steps),
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "cfg": cfg.__dict__,
            "action_to_id": dict(M5_ACTION_TO_ID),
            "backbone_state_dict": {k: v.cpu() for k, v in backbone.state_dict().items()},
            "cost_head_state_dict": {k: v.cpu() for k, v in cost_head.state_dict().items()},
            "pass_jepa_state_dict": {k: v.cpu() for k, v in pass_jepa.state_dict().items()},
            "metrics": res,
        },
        out_path,
    )
    print(f"[m5-v5] Saved -> {out_path}\n{json.dumps(res, indent=2)}", flush=True)
    return res


def main() -> None:
    parser = argparse.ArgumentParser(description="Train full local v5 CEGIS & M5 HardwareCost/Pass-JEPA heads")
    parser.add_argument("--cegis-jsonl", type=str, default="data/cegis_v5_pairs.jsonl")
    parser.add_argument("--jepa-ckpt", type=str, default="checkpoints/v5/jepa_v5.pt")
    parser.add_argument("--dec-ckpt", type=str, default="checkpoints/v5/decoder_v5_dpo.pt")
    parser.add_argument("--cegis-out", type=str, default="checkpoints/v5/cegis_v5.pt")
    parser.add_argument("--corpus-dir", type=str, default="data/milo_m5_c4ae132")
    parser.add_argument("--m5-out", type=str, default="checkpoints/v5/m5_hardware_v5.pt")
    parser.add_argument("--cegis-steps", type=int, default=900)
    parser.add_argument("--m5-steps", type=int, default=1000)
    parser.add_argument(
        "--finetune-policy-steps",
        type=int,
        default=400,
        help="Frozen-JEPA TacticPolicyHead fine-tuning steps after joint training (0 to disable)",
    )
    parser.add_argument("--skip-cegis", action="store_true", default=False)
    parser.add_argument("--report-out", type=str, default="runs/v5_post_heads_report.json")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.skip_cegis and Path(args.cegis_out).exists():
        r_cegis = torch.load(args.cegis_out, map_location="cpu", weights_only=False).get("metrics", {})
    else:
        r_cegis = train_cegis_v5(
            Path(args.cegis_jsonl),
            Path(args.jepa_ckpt),
            Path(args.dec_ckpt),
            Path(args.cegis_out),
            device,
            steps=args.cegis_steps,
        )
    r_m5 = train_m5_hardware_v5(
        Path(args.corpus_dir),
        Path(args.m5_out),
        device,
        steps=args.m5_steps,
        finetune_policy_steps=args.finetune_policy_steps,
    )
    report = {"cegis_v5": r_cegis, "m5_hardware_v5": r_m5}
    Path(args.report_out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.report_out).write_text(json.dumps(report, indent=2))
    print(f"\n[v5-post-heads] Full report saved -> {args.report_out}", flush=True)


if __name__ == "__main__":
    main()
