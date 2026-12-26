"""Experiment B: Z3 + Cranelift 0.139 Verified RLVR (GRPO) Post-Training + Hard-Negative Energy Mining.

Keeps pretrained `jepa_v4.pt` frozen and post-trains:
  1. `ASTDecoder` via Group Relative Policy Optimization (GRPO) + KL regularization to `decoder_v4.pt`,
     directly optimizing a deterministic, unhackable formal-verification + native-cost reward:
       - Z3 (`--trap-overflow` + `proven_ranges`) reject -> -1.0
       - Identity (`y == x`)                             ->  0.0
       - Z3 proven, Cranelift 0.139 no-op / regression   -> -0.15
       - Z3 proven + REAL Cranelift cost reduction       -> +1.0 + 2.0 * rel_reduction
  2. `EquivEnergyHead` via online Active Hard-Negative Mining on real Z3-rejected near-misses
     discovered during stochastic rollouts!

Strictly leak-free evaluation:
  Excludes the top `--holdout-top-hot` (default 150) hottest real Milo regions from `programs_v4.json`
  so `model/bench_clif_real.py --limit 150` measures 100% UNSEEN generalization!
"""

from __future__ import annotations

import argparse
import copy
import json
import random
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

from model.architecture import (
    ASTDecoder,
    ASTJepaBackbone,
    CostHead,
    EquivEnergyHead,
    LatentFlowHead,
    ModelConfig,
)
from model.decoding import type_masked_sample_batch
from model.superopt import _pad_single, clif_cost_key
from model.verifier_client import VerifierClient
from model.vocab import ID_BOS, ID_EOS, ID_PAD


def _normalize_bounds(raw_bounds) -> Optional[List[Optional[Tuple[int, int]]]]:
    if not raw_bounds or not isinstance(raw_bounds, list):
        return None
    out: List[Optional[Tuple[int, int]]] = []
    any_bound = False
    for b in raw_bounds:
        if isinstance(b, (list, tuple)) and len(b) == 2 and b[0] is not None and b[1] is not None:
            out.append((int(b[0]), int(b[1])))
            any_bound = True
        else:
            out.append(None)
    return out if any_bound else None


def _weighted_clif(c: Dict[str, int], branch_weight: int = 2) -> float:
    return float(
        int(c["clif_cycles"])
        + branch_weight * int(c["clif_branches"])
        + 20 * int(c["clif_cells"])
    )


def _seq_logprob_and_kl(
    policy: ASTDecoder,
    ref: ASTDecoder,
    z_cond: torch.Tensor,  # [G, d_model]
    type_tensor: torch.Tensor,  # [G, max_t]
    cost_cond: torch.Tensor,  # [G, 3]
    cand_toks_list: List[List[int]],
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute per-sequence sum log-prob under `policy` and token-mean KL(policy || ref)."""
    G = len(cand_toks_list)
    max_l = max(len(t) for t in cand_toks_list) + 2
    max_l = min(max_l, policy.cfg.max_seq_len)
    inp = torch.full((G, max_l - 1), ID_PAD, dtype=torch.long, device=device)
    tgt = torch.full((G, max_l - 1), ID_PAD, dtype=torch.long, device=device)
    for i, toks in enumerate(cand_toks_list):
        m = min(len(toks), max_l - 2)
        seq = [ID_BOS] + toks[:m] + [ID_EOS]
        inp[i, : len(seq) - 1] = torch.tensor(seq[:-1], dtype=torch.long, device=device)
        tgt[i, : len(seq) - 1] = torch.tensor(seq[1:], dtype=torch.long, device=device)

    logits_pi = policy(z_cond, type_tensor, inp, target_cost=cost_cond)  # [G, L-1, V]
    with torch.no_grad():
        logits_ref = ref(z_cond, type_tensor, inp, target_cost=cost_cond)

    logp_pi = F.log_softmax(logits_pi, dim=-1)
    logp_ref = F.log_softmax(logits_ref, dim=-1)
    mask = (tgt != ID_PAD).float()  # [G, L-1]

    tok_lp = logp_pi.gather(-1, tgt.unsqueeze(-1)).squeeze(-1) * mask
    seq_lp = tok_lp.sum(dim=-1) / mask.sum(dim=-1).clamp(min=1.0)

    # Exact token-level KL(pi || ref) over valid positions
    p_pi = logp_pi.exp()
    kl_tok = (p_pi * (logp_pi - logp_ref)).sum(dim=-1) * mask
    kl_mean = kl_tok.sum() / mask.sum().clamp(min=1.0)
    return seq_lp, kl_mean


def main() -> None:
    parser = argparse.ArgumentParser(description="Z3 + Cranelift 0.139 GRPO RLVR post-training")
    parser.add_argument("--programs-json", type=str, default="data/milo_programs_v4.json")
    parser.add_argument("--jepa-ckpt", type=str, default="checkpoints/v4/jepa_v4.pt")
    parser.add_argument("--dec-ckpt", type=str, default="checkpoints/v4/decoder_v4.pt")
    parser.add_argument("--clif-heads-ckpt", type=str, default="checkpoints/v4/clif_heads_v4.pt")
    parser.add_argument("--out", type=str, default="checkpoints/v4/decoder_v4_grpo.pt")
    parser.add_argument("--wins-log", type=str, default="data/grpo_clif_wins.jsonl")
    parser.add_argument("--holdout-top-hot", type=int, default=150, help="Hold out top-N hottest regions for leak-free test")
    parser.add_argument("--train-regions", type=int, default=450)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--group-size", type=int, default=8)
    parser.add_argument("--temperature", type=float, default=0.85)
    parser.add_argument("--lr", type=float, default=4e-5)
    parser.add_argument("--beta-kl", type=float, default=0.04)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    t_start = time.perf_counter()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    jepa_ckpt = torch.load(args.jepa_ckpt, map_location=device, weights_only=False)
    dec_ckpt = torch.load(args.dec_ckpt, map_location=device, weights_only=False)
    clif_ckpt = torch.load(args.clif_heads_ckpt, map_location=device, weights_only=False)

    enc_cfg = ModelConfig.from_dict(jepa_ckpt["cfg"])
    dec_cfg = ModelConfig.from_dict(dec_ckpt["cfg"])

    backbone = ASTJepaBackbone(enc_cfg).to(device).eval()
    backbone.load_state_dict(jepa_ckpt["state_dict"])
    for p in backbone.parameters():
        p.requires_grad_(False)

    policy = ASTDecoder(dec_cfg).to(device)
    policy.load_state_dict(dec_ckpt["decoder_state_dict"])

    ref_decoder = copy.deepcopy(policy).eval()
    for p in ref_decoder.parameters():
        p.requires_grad_(False)

    cost_head = CostHead(dec_cfg.d_model, hidden=dec_cfg.d_model, cost_dims=dec_cfg.cost_dims).to(device).eval()
    cost_head.load_state_dict(dec_ckpt["cost_head_state_dict"])
    for p in cost_head.parameters():
        p.requires_grad_(False)

    energy_head = EquivEnergyHead(enc_cfg.d_model, hidden=enc_cfg.d_model).to(device)
    energy_head.load_state_dict(dec_ckpt["energy_head_state_dict"])

    clif_cost_head = CostHead(enc_cfg.d_model, hidden=enc_cfg.d_model, cost_dims=3).to(device).eval()
    clif_cost_head.load_state_dict(clif_ckpt["clif_cost_head_state_dict"])
    for p in clif_cost_head.parameters():
        p.requires_grad_(False)

    clif_flow_head = LatentFlowHead(enc_cfg.d_model, hidden=enc_cfg.d_model * 2, cost_dims=3).to(device).eval()
    clif_flow_head.load_state_dict(clif_ckpt["clif_flow_head_state_dict"])
    for p in clif_flow_head.parameters():
        p.requires_grad_(False)

    # Leak-free split: sort hot regions by runs desc, strictly HOLD OUT the top `--holdout-top-hot`!
    raw = json.loads(Path(args.programs_json).read_text())
    all_tok = [r for r in raw if r.get("core_tokens") and r.get("type_tokens") and len(r["core_tokens"]) <= 112]
    hot = [r for r in all_tok if int(r.get("runs", 0)) > 0]
    hot.sort(key=lambda r: (-int(r.get("runs", 0)), len(r["core_tokens"])))
    holdout_bodies = {tuple(r["core_tokens"]) for r in hot[: args.holdout_top_hot]}
    # Train on remaining hot regions (150..) + diverse non-hot real Milo regions (all non-overlapping!)
    pool = [r for r in hot[args.holdout_top_hot :] if tuple(r["core_tokens"]) not in holdout_bodies]
    if len(pool) < args.train_regions:
        cold = [r for r in all_tok if int(r.get("runs", 0)) == 0 and tuple(r["core_tokens"]) not in holdout_bodies]
        random.shuffle(cold)
        pool.extend(cold)
    # Prefer non-trivial regions (len >= 6) where optimizations exist
    pool = [r for r in pool if len(r["core_tokens"]) >= 6][: args.train_regions]

    print(
        f"[grpo-rlvr] Starting Z3+Cranelift 0.139 GRPO on {len(pool)} leak-free real Milo regions "
        f"(held out top {args.holdout_top_hot} hot regions), epochs={args.epochs}, G={args.group_size}, lr={args.lr}",
        flush=True,
    )

    opt_pi = torch.optim.AdamW(policy.parameters(), lr=args.lr, weight_decay=1e-3)
    opt_en = torch.optim.AdamW(energy_head.parameters(), lr=3e-4, weight_decay=1e-2)

    total_rollouts = 0
    total_z3_proven = 0
    total_clif_wins = 0
    total_noops = 0
    total_z3_fails = 0
    total_updates = 0
    best_wins_seen: Dict[Tuple[int, ...], Tuple[List[int], Dict[str, int]]] = {}

    with VerifierClient() as verifier:
        for ep in range(1, args.epochs + 1):
            random.shuffle(pool)
            ep_wins = ep_updates = ep_fails = ep_noops = 0
            ep_reward_sum = ep_kl_sum = 0.0

            for idx, r in enumerate(pool):
                orig = [int(t) for t in r["core_tokens"]]
                ty = [int(t) for t in r["type_tokens"]]
                p_bounds = _normalize_bounds(r.get("proven_ranges"))
                max_toks = min(116, max(72, len(orig) + 8))

                orig_info = verifier.cost(orig, probes=16, trap_overflow=True)
                orig_clif = orig_info.get("clif")
                if not orig_clif:
                    continue
                orig_key = clif_cost_key(orig_clif)
                orig_w = _weighted_clif(orig_clif)

                # Encode orig + run 2 Cranelift-flow target latents (z0 + z_flow)
                with torch.no_grad():
                    tok_t = _pad_single(orig, max_len=min(enc_cfg.max_seq_len, max(84, len(orig) + 4)), device=device)
                    z0 = backbone.encode(tok_t, num_loops=4, dynamic_halt=False)[0].float()
                    c0_clif = clif_cost_head(z0.unsqueeze(0))[0].clamp(min=0.0)
                    c_tgt_clif = (c0_clif - torch.tensor([0.7, 0.5, 0.4], device=device)).clamp(min=0.0).unsqueeze(0)
                    z_flow = clif_flow_head.sample(z0, c_tgt_clif, steps=6, noise_std=0.08)[0]
                    latents = torch.stack([z0, z_flow], dim=0)  # [2, D]
                    c_dec = cost_head(latents).clamp(min=0.0)
                    # Ambitious conditioning for z_flow
                    c_dec[1] = (c_dec[1] - torch.tensor([0.5, 0.3, 0.3], device=device)).clamp(min=0.0)

                # Sample G rollouts (G/2 from z0, G/2 from z_flow) via stochastic KV-cached TypeMaskDecoder
                policy.eval()
                half_g = max(args.group_size // 2, 2)
                samples = type_masked_sample_batch(
                    policy,
                    latents,
                    ty,
                    target_costs=c_dec,
                    num_samples=half_g,
                    temperature=args.temperature,
                    top_p=0.95,
                    max_steps=max_toks,
                    max_expr_depth=7,
                )
                if len(samples) < 2:
                    continue

                # Score every rollout with Z3 --trap-overflow + exact Cranelift 0.139 cost
                cache_ver: Dict[Tuple[int, ...], Tuple[float, bool, Optional[Dict[str, int]]]] = {}
                rewards: List[float] = []
                cand_toks_list: List[List[int]] = []
                lat_idxs: List[int] = []
                z3_bad_toks: List[List[int]] = []
                z3_win_toks: List[List[int]] = []

                for cand_toks, l_idx in samples:
                    cand_toks_list.append(cand_toks)
                    lat_idxs.append(l_idx)
                    ckey = tuple(cand_toks)
                    if ckey == tuple(orig):
                        rewards.append(0.0)
                        continue
                    if ckey in cache_ver:
                        rw, proven, _ = cache_ver[ckey]
                        rewards.append(rw)
                        continue

                    ver = verifier.verify(
                        orig,
                        cand_toks,
                        probes=16,
                        smt_prove=True,
                        smt_timeout_ms=900,
                        trap_overflow=True,
                        param_bounds=p_bounds,
                    )
                    total_rollouts += 1
                    if ver.get("ok") and ver.get("smt_proven") and ver.get("cand_clif"):
                        total_z3_proven += 1
                        cc = ver["cand_clif"]
                        if clif_cost_key(cc) < orig_key:
                            rel = (orig_w - _weighted_clif(cc)) / max(orig_w, 1.0)
                            rw = 1.0 + 2.0 * max(rel, 0.05)
                            total_clif_wins += 1
                            ep_wins += 1
                            z3_win_toks.append(cand_toks)
                            okey = tuple(orig)
                            if okey not in best_wins_seen or clif_cost_key(cc) < clif_cost_key(best_wins_seen[okey][1]):
                                best_wins_seen[okey] = (cand_toks, cc)
                                if args.wins_log:
                                    wp = Path(args.wins_log)
                                    wp.parent.mkdir(parents=True, exist_ok=True)
                                    with wp.open("a") as wf:
                                        wf.write(
                                            json.dumps(
                                                {
                                                    "orig_tokens": orig,
                                                    "opt_tokens": cand_toks,
                                                    "type_tokens": ty,
                                                    "orig_clif": orig_clif,
                                                    "opt_clif": cc,
                                                    "used_bounds": p_bounds is not None,
                                                    "fn": (r.get("milo_fn", {}) or {}).get("name", ""),
                                                }
                                            )
                                            + "\n"
                                        )
                        else:
                            rw = -0.15  # Cranelift no-op or regression!
                            total_noops += 1
                            ep_noops += 1
                        cache_ver[ckey] = (rw, True, cc)
                    else:
                        rw = -1.0  # Z3 or fuzz failure!
                        total_z3_fails += 1
                        ep_fails += 1
                        z3_bad_toks.append(cand_toks)
                        cache_ver[ckey] = (rw, False, None)
                    rewards.append(rw)

                r_t = torch.tensor(rewards, dtype=torch.float32, device=device)
                ep_reward_sum += float(r_t.mean().item())

                # 1. GRPO update on ASTDecoder whenever reward has non-trivial signal
                if float(r_t.std().item()) > 1e-3:
                    adv = (r_t - r_t.mean()) / (r_t.std() + 1e-6)
                    adv = adv.clamp(-2.5, 2.5)

                    G = len(cand_toks_list)
                    l_idx_t = torch.tensor(lat_idxs, dtype=torch.long, device=device)
                    z_cond = latents[l_idx_t]
                    c_cond = c_dec[l_idx_t]
                    max_t = dec_cfg.max_type_len
                    t_pad = ty[:max_t] + [ID_PAD] * max(0, max_t - len(ty))
                    type_t = torch.tensor([t_pad], dtype=torch.long, device=device).expand(G, -1)

                    policy.train()
                    opt_pi.zero_grad(set_to_none=True)
                    seq_lp, kl_val = _seq_logprob_and_kl(
                        policy, ref_decoder, z_cond, type_t, c_cond, cand_toks_list, device
                    )
                    loss_grpo = -(adv * seq_lp).mean() + args.beta_kl * kl_val
                    # Extra positive SFT reinforcement on genuinely faster Cranelift wins!
                    win_mask = r_t > 0.5
                    if win_mask.any():
                        loss_grpo = loss_grpo - 0.15 * seq_lp[win_mask].mean()

                    loss_grpo.backward()
                    torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
                    opt_pi.step()
                    total_updates += 1
                    ep_updates += 1
                    ep_kl_sum += float(kl_val.item())

                # 2. Active Hard-Negative Mining on EquivEnergyHead using real Z3 rejections!
                if z3_bad_toks:
                    energy_head.train()
                    with torch.no_grad():
                        bad_zs = []
                        for bt in z3_bad_toks[:4]:
                            bt_t = _pad_single(bt, max_len=min(enc_cfg.max_seq_len, max(84, len(bt) + 4)), device=device)
                            bad_zs.append(backbone.encode(bt_t, num_loops=4, dynamic_halt=False)[0].float())
                        z_bad = torch.stack(bad_zs, dim=0)
                        pos_zs = [z0 + 0.04 * torch.randn_like(z0)]
                        for wt in z3_win_toks[:3]:
                            wt_t = _pad_single(wt, max_len=min(enc_cfg.max_seq_len, max(84, len(wt) + 4)), device=device)
                            pos_zs.append(backbone.encode(wt_t, num_loops=4, dynamic_halt=False)[0].float())
                        z_pos = torch.stack(pos_zs, dim=0)

                    opt_en.zero_grad(set_to_none=True)
                    z0_pos = z0.unsqueeze(0).expand_as(z_pos)
                    z0_bad = z0.unsqueeze(0).expand_as(z_bad)
                    e_loss = 0.5 * (
                        F.binary_cross_entropy_with_logits(energy_head(z0_pos, z_pos), torch.zeros((z_pos.shape[0],), device=device))
                        + F.binary_cross_entropy_with_logits(energy_head(z0_bad, z_bad), torch.ones((z_bad.shape[0],), device=device))
                    )
                    e_loss.backward()
                    torch.nn.utils.clip_grad_norm_(energy_head.parameters(), 1.0)
                    opt_en.step()

                if (idx + 1) % 75 == 0 or (idx + 1) == len(pool):
                    print(
                        f"  [ep {ep}/{args.epochs} {idx + 1:3d}/{len(pool)}] "
                        f"updates={ep_updates}, clif_wins={ep_wins}, noops={ep_noops}, z3_fails={ep_fails}, "
                        f"avg_kl={ep_kl_sum / max(ep_updates, 1):.4f}, elapsed={time.perf_counter() - t_start:.1f}s",
                        flush=True,
                    )

    out_ckpt = dict(dec_ckpt)
    out_ckpt["decoder_state_dict"] = {k: v.cpu() for k, v in policy.state_dict().items()}
    out_ckpt["energy_head_state_dict"] = {k: v.cpu() for k, v in energy_head.state_dict().items()}
    out_ckpt["grpo_meta"] = {
        "train_regions": len(pool),
        "holdout_top_hot": args.holdout_top_hot,
        "epochs": args.epochs,
        "group_size": args.group_size,
        "total_rollouts": total_rollouts,
        "total_z3_proven": total_z3_proven,
        "total_clif_wins": total_clif_wins,
        "total_noops": total_noops,
        "total_z3_fails": total_z3_fails,
        "unique_regions_improved": len(best_wins_seen),
        "total_updates": total_updates,
        "elapsed_s": round(time.perf_counter() - t_start, 1),
    }
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    torch.save(out_ckpt, out_p)
    print(f"[grpo-rlvr] Saved GRPO post-trained checkpoint -> {out_p} | meta={out_ckpt['grpo_meta']}", flush=True)


if __name__ == "__main__":
    main()
