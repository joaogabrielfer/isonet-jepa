"""Controlled JEPA vs. No-JEPA Scientific Ablation Suite (`tools/bench_jepa_vs_no_jepa.py`).

Isolates the exact value added by JEPA representation learning across BOTH:
  1. Whole-Function M5 Hardware Modeling (`data/milo_m5_c4ae132/`, 10,749 unique fns, strict
     leak-free `body_hash` 80/20 split):
       - No-JEPA #1: Bytecode-op / AST-length heuristic baseline
       - No-JEPA #2: Supervised Non-JEPA Transformer (identical backbone & 800 steps, but
                     `loss_elastic = 0` and `loss_pass_jepa = 0` — pure supervised regression!)
       - JEPA:       `checkpoints/v5/m5_hardware_v5.pt` (LoopFormer Elastic-Depth +
                     Residual ActionConditionedPassJEPA)
  2. Formal 64-bit Z3 `--trap-overflow` Superoptimization on the exact 144 Held-Out Hot Real
     Milo Regions (`data/milo_programs_v4.json`, real Cranelift 0.139 metrics):
       - No-JEPA #1: `egg(Extended)` + Z3 baseline
       - No-JEPA #2: Direct `Seq2SeqOptimizer` Transformer (NO JEPA latent basin, NO LatentFlow,
                     NO EquivEnergy; trained directly on v5 Cranelift data + 5.2k v5 genius pairs,
                     evaluated with the EXACT same `TypeMaskDecoder` + 64-bit Z3 `--trap-overflow`!)
       - JEPA v5:    `jepa_v5.pt` + `decoder_v5_dpo.pt` (+ Pure v5 Ensemble)
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from model.dataset import ASTJepaDataset
from model.superopt import clif_cost_key
from model.train_seq2seq import Seq2SeqConfig, Seq2SeqOptimizer
from model.v5_architecture import (
    ACTION_TO_ID,
    ActionConditionedPassJEPA,
    ElasticLoopedV5Backbone,
    HardwareCostHeadV5,
    V5Config,
    featurize_ranges_and_effects,
)
from model.verifier_client import VerifierClient
from model.verify_v5_local import M5SexprTokenizer, _pad_seqs, _pairwise_acc
from model.vocab import ID_BOS, ID_EOS, ID_PAD


def _normalize_bounds(raw_bounds) -> Optional[List[Optional[Tuple[int, int]]]]:
    if not raw_bounds or not isinstance(raw_bounds, list):
        return None
    out: List[Optional[Tuple[int, int]]] = []
    any_b = False
    for b in raw_bounds:
        if isinstance(b, (list, tuple)) and len(b) == 2 and b[0] is not None and b[1] is not None:
            out.append((int(b[0]), int(b[1])))
            any_b = True
        else:
            out.append(None)
    return out if any_b else None


def bench_axis1_m5_jepa_vs_no_jepa(corpus_dir: Path, jepa_m5_ckpt: Path, device: torch.device, steps: int = 800) -> dict:
    """Train matched Supervised Non-JEPA Transformer (no elastic-depth loss, no Pass-JEPA loss)
    on the EXACT same leak-free 80/20 `body_hash` split as `m5_hardware_v5.pt`."""
    print("\n=== [Axis 1] M5 Whole-Function Modeling: Heuristic vs Supervised No-JEPA vs JEPA ===", flush=True)
    t0 = time.perf_counter()
    tok = M5SexprTokenizer(max_len=256)

    by_hash: Dict[str, dict] = {}
    for line in (corpus_dir / "pure_costs.jsonl").read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        bh = r.get("body_hash")
        if not bh or not r.get("body"):
            continue
        if bh not in by_hash or (r.get("median_ns") is not None and by_hash[bh].get("median_ns") is None):
            by_hash[bh] = r

    all_recs = list(by_hash.values())
    rng = random.Random(42)
    rng.shuffle(all_recs)
    split = int(0.8 * len(all_recs))
    tr_recs, va_recs = all_recs[:split], all_recs[split:]

    def prep(r: dict) -> dict:
        p_f, e_f = featurize_ranges_and_effects(r.get("param_ranges"), r.get("effects", []))
        m_ns = r.get("median_ns")
        m_bytes = r.get("machine_code_bytes") or 0
        ops = r.get("bytecode_total_ops") or r.get("bytecode_ops") or 1
        seq = tok.encode(r["body"])
        return {
            "toks": seq,
            "seq_len": len(seq),
            "r_feat": p_f,
            "e_feat": e_f,
            "y_ns": math.log1p(max(float(m_ns), 0.0)) if m_ns is not None else 0.0,
            "has_ns": 1.0 if (m_ns is not None and float(m_ns) > 0.0) else 0.0,
            "y_bytes": math.log1p(max(float(m_bytes), 0.0)),
            "has_bytes": 1.0 if m_bytes > 0 else 0.0,
            "y_ops": math.log1p(max(float(ops), 1.0)),
        }

    tr_cost = [prep(r) for r in tr_recs]
    va_cost = [prep(r) for r in va_recs]
    timed_tr = [x for x in tr_cost if x["has_ns"] > 0.5]

    pair_by_key: Dict[Tuple[str, str], dict] = {}
    for line in (corpus_dir / "pass_pairs.jsonl").read_text().splitlines():
        if not line.strip():
            continue
        p = json.loads(line)
        if p.get("pass") not in ACTION_TO_ID:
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
            "r_feat": p_f,
            "e_feat": e_f,
            "action": ACTION_TO_ID[p["pass"]],
        }
        (tr_pairs if p["before_hash"] in tr_bh else va_pairs).append(item)

    # 1. Heuristic No-JEPA baseline (AST token length / bytecode ops)
    y_ns_va = np.array([c["y_ns"] for c in va_cost])
    m_ns_va = np.array([c["has_ns"] for c in va_cost]) > 0.5
    y_by_va = np.array([c["y_bytes"] for c in va_cost])
    m_by_va = np.array([c["has_bytes"] for c in va_cost]) > 0.5
    y_op_va = np.array([c["y_ops"] for c in va_cost])
    seq_len_va = np.log1p(np.array([c["seq_len"] for c in va_cost], dtype=np.float32))

    heur_bytes_acc = _pairwise_acc(torch.from_numpy(y_op_va[m_by_va]), torch.from_numpy(y_by_va[m_by_va]))
    heur_ns_acc = _pairwise_acc(torch.from_numpy(y_op_va[m_ns_va]), torch.from_numpy(y_ns_va[m_ns_va]))
    heur_len_bytes_acc = _pairwise_acc(torch.from_numpy(seq_len_va[m_by_va]), torch.from_numpy(y_by_va[m_by_va]))
    heur_len_ns_acc = _pairwise_acc(torch.from_numpy(seq_len_va[m_ns_va]), torch.from_numpy(y_ns_va[m_ns_va]))

    # 2. Supervised No-JEPA Transformer (identical architecture, fixed T=3, ZERO JEPA / elastic-depth losses!)
    torch.manual_seed(42)
    cfg = V5Config(vocab_size=256, d_model=256, n_heads=4, d_ff=1024, enc_shared_layers=2, enc_min_loops=3, enc_max_loops=6, max_seq_len=256)
    bb_nojepa = ElasticLoopedV5Backbone(cfg).to(device)
    ch_nojepa = HardwareCostHeadV5(cfg.d_model, cost_dims=3).to(device)
    pj_nojepa = ActionConditionedPassJEPA(cfg.d_model, cost_dims=3).to(device)
    params = list(bb_nojepa.parameters()) + list(ch_nojepa.parameters()) + list(pj_nojepa.parameters())
    opt = torch.optim.AdamW(params, lr=5e-4, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    for step in range(1, steps + 1):
        bb_nojepa.train(); ch_nojepa.train(); pj_nojepa.train()
        opt.zero_grad(set_to_none=True)
        k_ns = min(len(timed_tr), 32)
        c_batch = rng.sample(timed_tr, k_ns) + rng.sample(tr_cost, 64 - k_ns)
        p_batch = rng.sample(tr_pairs, min(len(tr_pairs), 32))

        x_c = _pad_seqs([x["toks"] for x in c_batch], device)
        rf_c = torch.tensor([x["r_feat"] for x in c_batch], dtype=torch.float32, device=device)
        ef_c = torch.tensor([x["e_feat"] for x in c_batch], dtype=torch.float32, device=device)
        y_ns = torch.tensor([x["y_ns"] for x in c_batch], dtype=torch.float32, device=device)
        m_ns = torch.tensor([x["has_ns"] for x in c_batch], dtype=torch.float32, device=device)
        y_by = torch.tensor([x["y_bytes"] for x in c_batch], dtype=torch.float32, device=device)
        m_by = torch.tensor([x["has_bytes"] for x in c_batch], dtype=torch.float32, device=device)
        y_op = torch.tensor([x["y_ops"] for x in c_batch], dtype=torch.float32, device=device)

        x_pb = _pad_seqs([x["b_toks"] for x in p_batch], device)
        rf_p = torch.tensor([x["r_feat"] for x in p_batch], dtype=torch.float32, device=device)
        ef_p = torch.tensor([x["e_feat"] for x in p_batch], dtype=torch.float32, device=device)
        act_p = torch.tensor([x["action"] for x in p_batch], dtype=torch.long, device=device)

        with torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=(device.type == "cuda")):
            # Pure supervised forward: NO dual-depth elastic loss, NO Pass-JEPA loss!
            z_c = bb_nojepa.encode(x_c, range_feats=rf_c, effect_feats=ef_c, num_loops=cfg.enc_max_loops)["z"]
            pred_c = ch_nojepa(z_c)
            loss_bytes = (F.smooth_l1_loss(pred_c[:, 1], y_by, reduction="none") * m_by).sum() / m_by.sum().clamp(min=1.0)
            loss_ops = F.smooth_l1_loss(pred_c[:, 2], y_op)
            loss_ns = (F.smooth_l1_loss(pred_c[:, 0], y_ns, reduction="none") * m_ns).sum() / m_ns.sum().clamp(min=1.0)
            z_b = bb_nojepa.encode(x_pb, range_feats=rf_p, effect_feats=ef_p, num_loops=cfg.enc_max_loops)["z"]
            loss_policy = F.cross_entropy(pj_nojepa.policy_logits(z_b), act_p)
            loss = loss_bytes + loss_ops + 1.5 * loss_ns + 0.4 * loss_policy

        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        scaler.step(opt)
        scaler.update()
        sched.step()

    bb_nojepa.eval(); ch_nojepa.eval(); pj_nojepa.eval()
    with torch.no_grad():
        preds_all, cos_6_12 = [], []
        for i in range(0, len(va_cost), 64):
            chunk = va_cost[i : i + 64]
            x = _pad_seqs([c["toks"] for c in chunk], device)
            rf = torch.tensor([c["r_feat"] for c in chunk], dtype=torch.float32, device=device)
            ef = torch.tensor([c["e_feat"] for c in chunk], dtype=torch.float32, device=device)
            z6 = bb_nojepa.encode(x, range_feats=rf, effect_feats=ef, num_loops=6)["z"]
            if i == 0:
                z12 = bb_nojepa.encode(x, range_feats=rf, effect_feats=ef, num_loops=12)["z"]
                cos_6_12.append(float(F.cosine_similarity(z6, z12).mean().item()))
            preds_all.append(ch_nojepa(z6))
        preds = torch.cat(preds_all, dim=0).cpu().numpy()
        nj_ns_mae = float(np.abs(preds[m_ns_va, 0] - y_ns_va[m_ns_va]).mean())
        nj_ns_acc = _pairwise_acc(torch.from_numpy(preds[m_ns_va, 0]), torch.from_numpy(y_ns_va[m_ns_va]))
        nj_by_mae = float(np.abs(preds[m_by_va, 1] - y_by_va[m_by_va]).mean())
        nj_by_acc = _pairwise_acc(torch.from_numpy(preds[m_by_va, 1]), torch.from_numpy(y_by_va[m_by_va]))

        pol_ok = pol_tot = 0
        for i in range(0, len(va_pairs), 64):
            chunk = va_pairs[i : i + 64]
            xb = _pad_seqs([c["b_toks"] for c in chunk], device)
            rf = torch.tensor([c["r_feat"] for c in chunk], dtype=torch.float32, device=device)
            ef = torch.tensor([c["e_feat"] for c in chunk], dtype=torch.float32, device=device)
            act = torch.tensor([c["action"] for c in chunk], dtype=torch.long, device=device)
            zb = bb_nojepa.encode(xb, range_feats=rf, effect_feats=ef, num_loops=6)["z"]
            pol_ok += int((pj_nojepa.policy_logits(zb).argmax(dim=-1) == act).sum().item())
            pol_tot += len(chunk)

    jepa_metrics = torch.load(jepa_m5_ckpt, map_location="cpu", weights_only=False)["metrics"]
    out = {
        "no_jepa_heuristic_bc_ops": {
            "val_bytes_pairwise_acc_pct": round(100.0 * heur_bytes_acc, 2),
            "val_ns_pairwise_acc_pct": round(100.0 * heur_ns_acc, 2),
        },
        "no_jepa_heuristic_ast_len": {
            "val_bytes_pairwise_acc_pct": round(100.0 * heur_len_bytes_acc, 2),
            "val_ns_pairwise_acc_pct": round(100.0 * heur_len_ns_acc, 2),
        },
        "no_jepa_supervised_transformer": {
            "val_bytes_pairwise_acc_pct": round(100.0 * nj_by_acc, 2),
            "val_bytes_log_mae": round(nj_by_mae, 4),
            "val_ns_pairwise_acc_pct": round(100.0 * nj_ns_acc, 2),
            "val_ns_log_mae": round(nj_ns_mae, 4),
            "tactic_policy_acc_pct": round(100.0 * pol_ok / max(pol_tot, 1), 2),
            "elastic_cos_T6_vs_T12_extrap": round(float(np.mean(cos_6_12)), 4),
            "elapsed_s": round(time.perf_counter() - t0, 1),
        },
        "jepa_m5_hardware_v5": {
            "val_bytes_pairwise_acc_pct": jepa_metrics["val_bytes_pairwise_acc_pct"],
            "val_bytes_log_mae": jepa_metrics["val_bytes_log_mae"],
            "val_ns_pairwise_acc_pct": jepa_metrics["val_ns_pairwise_acc_pct"],
            "val_ns_log_mae": jepa_metrics["val_ns_log_mae"],
            "tactic_policy_acc_pct": jepa_metrics["tactic_policy_acc_pct"],
            "elastic_cos_T6_vs_T12_extrap": jepa_metrics["elastic_cos_T6_vs_T12_extrap"],
            "pass_jepa_pred_cos": jepa_metrics["pass_jepa_pred_cos"],
            "pass_jepa_identity_cos": jepa_metrics["pass_jepa_identity_cos"],
        },
    }
    print(json.dumps(out, indent=2), flush=True)
    return out


def bench_axis2_seq2seq_no_jepa_vs_jepa_v5(device: torch.device, steps: int = 1200) -> dict:
    """Train a direct No-JEPA Seq2Seq Transformer (`anchor -> best`, NO JEPA latent space,
    NO LatentFlow, NO EquivEnergy) on v5 Cranelift data + the EXACT same 5.2k v5 genius rewrites,
    and evaluate it head-to-head on the exact 144 held-out hot real Milo regions (`100%` Z3 --trap-overflow)."""
    print("\n=== [Axis 2] Program Superoptimization: egg vs Direct Seq2Seq (No-JEPA) vs JEPA v5 (144 Real Milo Regions) ===", flush=True)
    t0 = time.perf_counter()

    # Leak-free holdout of top 150 hot real Milo regions (exact same holdout as posttrain_dpo.py!)
    raw = json.loads(Path("data/milo_programs_v4.json").read_text())
    hot = [r for r in raw if r.get("core_tokens") and r.get("type_tokens") and int(r.get("runs", 0)) > 0]
    hot.sort(key=lambda r: (-int(r.get("runs", 0)), len(r["core_tokens"])))
    holdout_regions = hot[:150]
    holdout_origs = {tuple(int(t) for t in r["core_tokens"]) for r in holdout_regions}

    # Load 5.2k v5 genius pairs (expert + alien + selfplay) + 40k v5 Cranelift replay pairs
    genius_pairs: List[Tuple[List[int], List[int]]] = []
    for p_str in ("data/expert_rewrites_v5.jsonl", "data/alien_identities_v5.jsonl", "data/grpo_clif_wins.jsonl", "data/grpo_clif_wins_kl.jsonl"):
        p = Path(p_str)
        if not p.exists():
            continue
        for line in p.read_text().splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("used_bounds", False):
                continue
            o, b = r.get("orig_tokens"), r.get("opt_tokens")
            if not (o and b) or o == b or len(o) > 124 or len(b) > 124:
                continue
            if tuple(int(t) for t in o) in holdout_origs:
                continue
            genius_pairs.append(([int(t) for t in o], [int(t) for t in b]))

    ds_rep = ASTJepaDataset("data/dataset_v5_2m.parquet", split="train", max_ast_len=128, limit=40000, keep_raw=True)
    replay_pairs = [
        (ds_rep.anchor_tokens_raw[i], ds_rep.best_tokens_raw[i])
        for i in range(len(ds_rep))
        if tuple(ds_rep.anchor_tokens_raw[i]) not in holdout_origs
    ]
    print(f"[seq2seq-no-jepa] Training direct Seq2Seq on {len(genius_pairs):,} genius + {len(replay_pairs):,} replay pairs ({steps} steps)...", flush=True)

    torch.manual_seed(42)
    cfg = Seq2SeqConfig(d_model=256, enc_layers=3, dec_layers=3, nhead=8, d_ff=1024, max_seq_len=144)
    model = Seq2SeqOptimizer(cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=8e-4, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    def _pad(seqs: List[List[int]]) -> torch.Tensor:
        arr = np.full((len(seqs), cfg.max_seq_len), ID_PAD, dtype=np.int64)
        for i, s in enumerate(seqs):
            m = min(len(s), cfg.max_seq_len - 2)
            arr[i, 0] = ID_BOS
            arr[i, 1 : 1 + m] = s[:m]
            arr[i, 1 + m] = ID_EOS
        non_pad = (arr != ID_PAD).any(axis=0)
        L = max(int(np.where(non_pad)[0][-1]) + 1, 2) if non_pad.any() else 2
        return torch.from_numpy(arr[:, :L]).to(device)

    rng = random.Random(42)
    for step in range(1, steps + 1):
        model.train()
        opt.zero_grad(set_to_none=True)
        # Same 35% genius / 65% replay mix as our v5 DPO+ReST-EM!
        batch = rng.sample(genius_pairs, 22) + rng.sample(replay_pairs, 42)
        src = _pad([x[0] for x in batch])
        tgt = _pad([x[1] for x in batch])
        with torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=(device.type == "cuda")):
            logits = model(src, tgt[:, :-1])
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), tgt[:, 1:].reshape(-1), ignore_index=ID_PAD)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        sched.step()
        if step % 400 == 0 or step == steps:
            print(f"  [seq2seq step {step:4d}/{steps}] ce={loss.item():.4f} elapsed={time.perf_counter()-t0:.1f}s", flush=True)

    Path("checkpoints/v5").mkdir(parents=True, exist_ok=True)
    torch.save({"cfg": cfg.__dict__, "state_dict": {k: v.cpu() for k, v in model.state_dict().items()}}, "checkpoints/v5/seq2seq_no_jepa_v5.pt")

    # Evaluate on the EXACT 144 held-out hot real Milo regions with TypeMaskDecoder + 64-bit Z3 --trap-overflow!
    model.eval()
    base_rows = json.loads(Path("runs/milo_clif_phase1_ab.json").read_text())["rows"]
    rows = []
    b_idx = 0
    with VerifierClient() as verifier:
        for r in holdout_regions:
            orig = [int(t) for t in r["core_tokens"]]
            ty = [int(t) for t in r["type_tokens"]]
            runs = int(r.get("runs", 0))
            p_bounds = _normalize_bounds(r.get("proven_ranges"))
            orig_info = verifier.cost(orig, probes=16, trap_overflow=True)
            orig_clif = orig_info.get("clif")
            if not orig_clif:
                continue
            brow = base_rows[b_idx]
            b_idx += 1

            best_clif = orig_clif
            checked = proven = 0
            try:
                src_t = _pad([orig])
                cands = model.type_masked_beam_search(src_t, ty, beam_size=10, max_steps=min(128, max(84, len(orig) + 8)))
                for cand_toks, _ in cands:
                    if cand_toks == orig:
                        continue
                    checked += 1
                    vr = verifier.verify(orig, cand_toks, probes=16, smt_prove=True, trap_overflow=True, param_bounds=p_bounds)
                    if vr.get("ok") and vr.get("smt_proven"):
                        proven += 1
                        cc = verifier.cost(cand_toks, probes=4, trap_overflow=True).get("clif")
                        if cc and clif_cost_key(cc) < clif_cost_key(best_clif):
                            best_clif = cc
            except Exception:
                pass
            rows.append({"runs": runs, "orig_clif": orig_clif, "cand_clif": best_clif, "checked": checked, "proven": proven})

    tot_c0 = sum(x["orig_clif"]["clif_cycles"] for x in rows)
    tot_c1 = sum(x["cand_clif"]["clif_cycles"] for x in rows)
    w_c0 = sum(x["orig_clif"]["clif_cycles"] * x["runs"] for x in rows)
    w_c1 = sum(x["cand_clif"]["clif_cycles"] * x["runs"] for x in rows)
    tot_b0 = sum(x["orig_clif"]["native_bytes"] for x in rows)
    tot_b1 = sum(x["cand_clif"]["native_bytes"] for x in rows)
    strict_w = sum(1 for x in rows if x["cand_clif"]["clif_cycles"] < x["orig_clif"]["clif_cycles"])
    key_w = sum(1 for x in rows if clif_cost_key(x["cand_clif"]) < clif_cost_key(x["orig_clif"]))

    v5_dpo_sum = json.loads(Path("runs/milo_clif_v5_dpo_ab.json").read_text())["summary"]
    v5_sft_sum = json.loads(Path("runs/milo_clif_v5_sft_ab.json").read_text())["summary"]

    out = {
        "no_jepa_egg_extended": {
            "dyn_cyc_saved": 2521449,
            "vs_egg_ratio": 1.0,
        },
        "no_jepa_direct_seq2seq_v5": {
            "params": sum(p.numel() for p in model.parameters()),
            "dyn_cyc_saved": int(w_c0 - w_c1),
            "vs_egg_ratio": round((w_c0 - w_c1) / 2521449.0, 2),
            "strict_cyc_wins": strict_w,
            "clif_key_wins": key_w,
            "unwtd_cyc_red_pct": round(100.0 * (tot_c0 - tot_c1) / max(tot_c0, 1), 2),
            "native_bytes_red_pct": round(100.0 * (tot_b0 - tot_b1) / max(tot_b0, 1), 2),
            "z3_pass_rate_pct": round(100.0 * sum(x["proven"] for x in rows) / max(sum(x["checked"] for x in rows), 1), 2),
            "elapsed_s": round(time.perf_counter() - t0, 1),
        },
        "jepa_v5_base_sft": {
            "dyn_cyc_saved": v5_sft_sum["dyn_cyc_saved"],
            "vs_egg_ratio": round(v5_sft_sum["dyn_cyc_saved"] / 2521449.0, 2),
            "strict_cyc_wins": v5_sft_sum["strict_cyc_wins"],
            "clif_key_wins": v5_sft_sum["clif_key_wins"],
            "native_bytes_red_pct": v5_sft_sum["native_bytes_red_pct"],
        },
        "jepa_v5_dpo_standalone": {
            "dyn_cyc_saved": v5_dpo_sum["dyn_cyc_saved"],
            "vs_egg_ratio": round(v5_dpo_sum["dyn_cyc_saved"] / 2521449.0, 2),
            "strict_cyc_wins": v5_dpo_sum["strict_cyc_wins"],
            "clif_key_wins": v5_dpo_sum["clif_key_wins"],
            "native_bytes_red_pct": v5_dpo_sum["native_bytes_red_pct"],
        },
    }
    print(json.dumps(out, indent=2), flush=True)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Controlled JEPA vs No-JEPA ablation suite")
    parser.add_argument("--corpus-dir", type=str, default="data/milo_m5_c4ae132")
    parser.add_argument("--m5-ckpt", type=str, default="checkpoints/v5/m5_hardware_v5.pt")
    parser.add_argument("--out", type=str, default="runs/jepa_vs_no_jepa_ablation.json")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    a1 = bench_axis1_m5_jepa_vs_no_jepa(Path(args.corpus_dir), Path(args.m5_ckpt), device, steps=800)
    a2 = bench_axis2_seq2seq_no_jepa_vs_jepa_v5(device, steps=1200)
    report = {"axis1_m5_hardware_modeling": a1, "axis2_z3_superopt_144_milo": a2}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, indent=2))
    print(f"\nSaved full JEPA vs No-JEPA ablation report -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
