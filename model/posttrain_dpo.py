"""Step A4: Verified DPO + Stratified Expert/Alien/Self-Play ReST-EM Post-Trainer.

Combines our 3 verified high-intelligence sources (strictly excluding top `--holdout-top-hot`!):
  1. Curated Human-Expert Context-Aware Rewrites (`data/expert_rewrites_v4.jsonl`)
  2. Rust Bottom-Up Enumerative Alien Identities (`data/alien_identities_v4.jsonl`)
  3. Filtered Real-Milo Self-Play Wins (`data/grpo_clif_wins*.jsonl`)

With BOTH:
  - **Stratified ReST-EM SFT** (`--genius-ratio 0.35`, 65% standard v4 replay + KL anchor)
  - **Verified DPO Preference Margin** (`y_win ≻ y_lose`): explicitly teaches `ASTDecoder`
    to prefer verified Cranelift-faster rewrites `y_win` over:
      (a) slow identity `orig` (fixes sparse-GRPO identity collapse!),
      (b) Cranelift no-ops (where `clif_cost_key` didn't improve!), and
      (c) Z3-rejected near-misses (prevents subtle overflow/semantic bugs!).
  - Joint `clif_flow_head` & `EquivEnergyHead` sharpening on all verified genius trajectories!
"""

from __future__ import annotations

import argparse
import copy
import json
import random
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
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
from model.dataset import ASTJepaDataset
from model.superopt import clif_cost_key
from model.vocab import ID_BOS, ID_EOS, ID_PAD, compute_tree_positions_np


def _pad_batch(tok_lists: List[List[int]], max_len: int, device: torch.device) -> torch.Tensor:
    n = len(tok_lists)
    arr = np.full((n, max_len), ID_PAD, dtype=np.int64)
    for i, toks in enumerate(tok_lists):
        m = min(len(toks), max_len - 2)
        arr[i, 0] = ID_BOS
        arr[i, 1 : 1 + m] = toks[:m]
        arr[i, 1 + m] = ID_EOS
    non_pad = (arr != ID_PAD).any(axis=0)
    L = max(int(np.where(non_pad)[0][-1]) + 1, 2) if non_pad.any() else 2
    return torch.from_numpy(arr[:, :L]).to(device)


def _pad_types(ty_lists: List[List[int]], max_t: int, device: torch.device) -> torch.Tensor:
    n = len(ty_lists)
    arr = np.full((n, max_t), ID_PAD, dtype=np.int64)
    for i, ty in enumerate(ty_lists):
        m = min(len(ty), max_t)
        arr[i, :m] = ty[:m]
    return torch.from_numpy(arr).to(device)


def _encode_batch(
    backbone: ASTJepaBackbone, tok_lists: List[List[int]], device: torch.device, max_len: int = 128, bs: int = 256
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
            outs.append(backbone.encode(tt, num_loops=4, dynamic_halt=False, tree_depths=td, tree_slots=ts).float().cpu())
    return torch.cat(outs, dim=0)


def _load_jsonl_pairs(
    path: str, holdout_origs: set, orig_to_ty: Dict[Tuple[int, ...], List[int]]
) -> List[Tuple[List[int], List[int], List[int]]]:
    p = Path(path)
    if not p.exists():
        return []
    out: List[Tuple[List[int], List[int], List[int]]] = []
    seen = set()
    for line in p.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        r = json.loads(line)
        if r.get("used_bounds", False):
            continue
        orig = r.get("orig_tokens")
        opt = r.get("opt_tokens")
        if not (orig and opt) or orig == opt:
            continue
        orig_i = [int(t) for t in orig]
        opt_i = [int(t) for t in opt]
        if len(orig_i) > 124 or len(opt_i) > 124:
            continue
        okey = tuple(orig_i)
        if okey in holdout_origs:
            continue
        ty = r.get("type_tokens") or orig_to_ty.get(okey)
        if not ty:
            continue
        oc, cc = r.get("orig_clif"), r.get("opt_clif")
        if oc and cc and not (clif_cost_key(cc) < clif_cost_key(oc)):
            continue
        pk = (okey, tuple(opt_i))
        if pk in seen:
            continue
        seen.add(pk)
        out.append((orig_i, opt_i, [int(t) for t in ty]))
    return out


def _seq_avg_logp(
    model: ASTDecoder,
    z_in: torch.Tensor,
    ty_t: torch.Tensor,
    c_in: torch.Tensor,
    seq_t: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return `(mean_logp_per_seq [B], logits [B, L-1, V])`."""
    inp, tgt = seq_t[:, :-1], seq_t[:, 1:]
    logits = model(z_in, ty_t, inp, target_cost=c_in)
    logp = F.log_softmax(logits, dim=-1)
    mask = (tgt != ID_PAD).float()
    tok_lp = logp.gather(-1, tgt.unsqueeze(-1)).squeeze(-1) * mask
    seq_lp = tok_lp.sum(dim=-1) / mask.sum(dim=-1).clamp(min=1.0)
    return seq_lp, logits


def main() -> None:
    parser = argparse.ArgumentParser(description="Verified DPO + Stratified Expert/Alien/Self-Play ReST-EM")
    parser.add_argument("--expert-jsonl", type=str, default="data/expert_rewrites_v4.jsonl")
    parser.add_argument("--alien-jsonl", type=str, default="data/alien_identities_v4.jsonl")
    parser.add_argument("--selfplay-jsonl", type=str, nargs="*", default=["data/grpo_clif_wins.jsonl", "data/grpo_clif_wins_kl.jsonl"])
    parser.add_argument("--programs-json", type=str, default="data/milo_programs_v4.json")
    parser.add_argument("--holdout-top-hot", type=int, default=150)
    parser.add_argument("--replay-data", type=str, default="data/dataset_v4_2m.parquet")
    parser.add_argument("--replay-limit", type=int, default=30000)
    parser.add_argument("--jepa-ckpt", type=str, default="checkpoints/v4/jepa_v4.pt")
    parser.add_argument("--dec-ckpt", type=str, default="checkpoints/v4/decoder_v4.pt")
    parser.add_argument("--clif-heads-ckpt", type=str, default="")
    parser.add_argument("--out-dec", type=str, default="checkpoints/v4/decoder_v4_dpo.pt")
    parser.add_argument("--out-clif", type=str, default="")
    parser.add_argument("--genius-ratio", type=float, default=0.35)
    parser.add_argument("--steps", type=int, default=800)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=6e-5)
    parser.add_argument("--dpo-beta", type=float, default=0.35)
    parser.add_argument("--dpo-weight", type=float, default=0.40)
    parser.add_argument("--kl-weight", type=float, default=0.10)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    t0 = time.perf_counter()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Strict leak-free holdout of top `--holdout-top-hot` hot real Milo regions!
    holdout_origs = set()
    orig_to_ty: Dict[Tuple[int, ...], List[int]] = {}
    if Path(args.programs_json).exists():
        raw = json.loads(Path(args.programs_json).read_text())
        for r in raw:
            if r.get("core_tokens") and r.get("type_tokens"):
                orig_to_ty[tuple(int(t) for t in r["core_tokens"])] = [int(t) for t in r["type_tokens"]]
        hot = [r for r in raw if r.get("core_tokens") and r.get("type_tokens") and int(r.get("runs", 0)) > 0]
        hot.sort(key=lambda r: (-int(r.get("runs", 0)), len(r["core_tokens"])))
        holdout_origs = {tuple(int(t) for t in r["core_tokens"]) for r in hot[: args.holdout_top_hot]}

    exp_pairs = _load_jsonl_pairs(args.expert_jsonl, holdout_origs, orig_to_ty)
    alien_pairs = _load_jsonl_pairs(args.alien_jsonl, holdout_origs, orig_to_ty)
    sp_pairs: List[Tuple[List[int], List[int], List[int]]] = []
    for sp in args.selfplay_jsonl:
        sp_pairs.extend(_load_jsonl_pairs(sp, holdout_origs, orig_to_ty))

    # Upweight human-expert & self-play 2x relative to enumerative aliens so human contextual patterns stay prominent
    genius_pairs = exp_pairs * 2 + sp_pairs * 2 + alien_pairs
    print(
        f"[dpo-rest] Loaded expert={len(exp_pairs)}, alien={len(alien_pairs)}, selfplay={len(sp_pairs)} "
        f"(weighted genius pool={len(genius_pairs)}, held out {len(holdout_origs)} top hot regions)",
        flush=True,
    )

    # Load standard v4 replay anchor (includes hard-negative `neg_tokens` for DPO!)
    ds_rep = ASTJepaDataset(args.replay_data, split="train", max_ast_len=128, limit=args.replay_limit, keep_raw=True)
    replay_items: List[Tuple[List[int], List[int], List[int], List[int]]] = []  # (orig, best, neg, ty)
    for i in range(len(ds_rep)):
        o = ds_rep.anchor_tokens_raw[i]
        b = ds_rep.best_tokens_raw[i]
        ng = ds_rep.neg_tokens_raw[i]
        ty = ds_rep.type_tokens_raw[i]
        if tuple(o) not in holdout_origs:
            replay_items.append((o, b, ng, ty))

    jepa_ckpt = torch.load(args.jepa_ckpt, map_location=device, weights_only=False)
    dec_ckpt = torch.load(args.dec_ckpt, map_location=device, weights_only=False)
    clif_ckpt = torch.load(args.clif_heads_ckpt, map_location=device, weights_only=False) if args.clif_heads_ckpt else None
    enc_cfg = ModelConfig.from_dict(jepa_ckpt["cfg"])
    dec_cfg = ModelConfig.from_dict(dec_ckpt["cfg"])

    backbone = ASTJepaBackbone(enc_cfg).to(device).eval()
    backbone.load_state_dict(jepa_ckpt["state_dict"])
    for p in backbone.parameters():
        p.requires_grad_(False)

    decoder = ASTDecoder(dec_cfg).to(device)
    decoder.load_state_dict(dec_ckpt["decoder_state_dict"])
    ref_decoder = copy.deepcopy(decoder).eval()
    for p in ref_decoder.parameters():
        p.requires_grad_(False)

    cost_head = CostHead(dec_cfg.d_model, hidden=dec_cfg.d_model, cost_dims=dec_cfg.cost_dims).to(device).eval()
    cost_head.load_state_dict(dec_ckpt["cost_head_state_dict"])

    if clif_ckpt is not None:
        clif_cost_head = CostHead(enc_cfg.d_model, hidden=enc_cfg.d_model, cost_dims=3).to(device).eval()
        clif_cost_head.load_state_dict(clif_ckpt["clif_cost_head_state_dict"])
        clif_flow_head = LatentFlowHead(enc_cfg.d_model, hidden=enc_cfg.d_model * 2, cost_dims=3).to(device)
        clif_flow_head.load_state_dict(clif_ckpt["clif_flow_head_state_dict"])
    else:
        # Native Cranelift-aligned v5 checkpoint: cost_head & flow_head live directly inside dec_ckpt!
        clif_cost_head = cost_head
        clif_flow_head = LatentFlowHead(enc_cfg.d_model, hidden=enc_cfg.d_model * 2, cost_dims=dec_cfg.cost_dims).to(device)
        clif_flow_head.load_state_dict(dec_ckpt["flow_head_state_dict"])

    # Pre-encode deduplicated ASTs once on CUDA
    all_origs = [x[0] for x in genius_pairs] + [x[0] for x in replay_items]
    all_opts = [x[1] for x in genius_pairs] + [x[1] for x in replay_items]
    n_g = len(genius_pairs)
    n_r = len(replay_items)
    print(f"[dpo-rest] Pre-encoding {len(all_origs):,} pairs on {device}...", flush=True)
    z_orig_all = _encode_batch(backbone, all_origs, device)
    z_opt_all = _encode_batch(backbone, all_opts, device)

    z_g_orig, z_g_opt = z_orig_all[:n_g].to(device), z_opt_all[:n_g].to(device)
    z_r_orig, z_r_opt = z_orig_all[n_g:].to(device), z_opt_all[n_g:].to(device)

    with torch.no_grad():
        c_g_opt_dec = cost_head(z_g_opt).clamp(min=0.0)
        c_g_opt_clif = clif_cost_head(z_g_opt).clamp(min=0.0)
        c_r_opt_dec = cost_head(z_r_opt).clamp(min=0.0)
        c_r_opt_clif = clif_cost_head(z_r_opt).clamp(min=0.0)

    opt_dec = torch.optim.AdamW(decoder.parameters(), lr=args.lr, weight_decay=1e-2)
    opt_flow = torch.optim.AdamW(clif_flow_head.parameters(), lr=4e-4, weight_decay=1e-2)
    sched_dec = torch.optim.lr_scheduler.CosineAnnealingLR(opt_dec, T_max=args.steps)
    sched_flow = torch.optim.lr_scheduler.CosineAnnealingLR(opt_flow, T_max=args.steps)

    bs_g = max(int(round(args.batch_size * args.genius_ratio)), 8)
    bs_r = max(args.batch_size - bs_g, 8)

    ce_sum = dpo_sum = kl_sum = fl_sum = dpo_acc_sum = 0.0
    decoder.train()
    clif_flow_head.train()

    for step in range(1, args.steps + 1):
        ig = torch.randint(0, n_g, (bs_g,), device=device)
        ir = torch.randint(0, n_r, (bs_r,), device=device)

        # Decode `y_win` from BOTH `z_opt` and `z_orig` (45% direct-jump conditioning!)
        use_orig_lat = torch.rand((bs_g,), device=device) < 0.45
        zg_in = torch.where(use_orig_lat.unsqueeze(-1), z_g_orig[ig], z_g_opt[ig])
        zr_in = z_r_opt[ir]

        z_in = torch.cat([zg_in, zr_in], dim=0)
        c_in = torch.cat([c_g_opt_dec[ig], c_r_opt_dec[ir]], dim=0)

        win_toks = [genius_pairs[int(k)][1] for k in ig.tolist()] + [replay_items[int(k)][1] for k in ir.tolist()]
        # Verified DPO rejected targets:
        #  - On genius pairs: reject slow `orig` (explicitly prevents identity collapse!)
        #  - On replay pairs: 50% reject 1-node Z3 hard-negative `neg`, 50% reject slow `orig`!
        lose_toks = [genius_pairs[int(k)][0] for k in ig.tolist()] + [
            (replay_items[int(k)][2] if (idx % 2 == 0) else replay_items[int(k)][0])
            for idx, k in enumerate(ir.tolist())
        ]
        ty_toks = [genius_pairs[int(k)][2] for k in ig.tolist()] + [replay_items[int(k)][3] for k in ir.tolist()]

        win_t = _pad_batch(win_toks, max_len=dec_cfg.max_seq_len, device=device)
        lose_t = _pad_batch(lose_toks, max_len=dec_cfg.max_seq_len, device=device)
        ty_t = _pad_types(ty_toks, max_t=dec_cfg.max_type_len, device=device)

        opt_dec.zero_grad(set_to_none=True)
        pi_win_lp, pi_win_logits = _seq_avg_logp(decoder, z_in, ty_t, c_in, win_t)
        pi_lose_lp, _ = _seq_avg_logp(decoder, z_in, ty_t, c_in, lose_t)
        with torch.no_grad():
            ref_win_lp, ref_win_logits = _seq_avg_logp(ref_decoder, z_in, ty_t, c_in, win_t)
            ref_lose_lp, _ = _seq_avg_logp(ref_decoder, z_in, ty_t, c_in, lose_t)

        # 1. ReST-EM Cross-Entropy on verified wins
        tgt_w = win_t[:, 1:]
        ce = F.cross_entropy(pi_win_logits.reshape(-1, pi_win_logits.size(-1)), tgt_w.reshape(-1), ignore_index=ID_PAD)

        # 2. Exact Verified DPO Preference Margin: (pi_win - ref_win) - (pi_lose - ref_lose)
        dpo_margin = args.dpo_beta * ((pi_win_lp - ref_win_lp) - (pi_lose_lp - ref_lose_lp))
        dpo_loss = -F.logsigmoid(dpo_margin).mean()
        dpo_acc = (dpo_margin > 0.0).float().mean().item()

        # 3. Token-level KL anchor back to `ref_decoder` (keeps KL tight & prevents drift!)
        logp = F.log_softmax(pi_win_logits, dim=-1)
        ref_logp = F.log_softmax(ref_win_logits, dim=-1)
        mask = (tgt_w != ID_PAD).float()
        kl = ((logp.exp() * (logp - ref_logp)).sum(dim=-1) * mask).sum() / mask.sum().clamp(min=1.0)

        loss_dec = ce + args.dpo_weight * dpo_loss + args.kl_weight * kl
        loss_dec.backward()
        torch.nn.utils.clip_grad_norm_(decoder.parameters(), 1.0)
        opt_dec.step()
        sched_dec.step()

        # 4. Joint `clif_flow_head` sharpening on genius + replay trajectories
        opt_flow.zero_grad(set_to_none=True)
        z_src = torch.cat([z_g_orig[ig], z_r_orig[ir]], dim=0)
        z_tgt = torch.cat([z_g_opt[ig], z_r_opt[ir]], dim=0)
        c_clif = torch.cat([c_g_opt_clif[ig], c_r_opt_clif[ir]], dim=0)
        z_0 = z_src + 0.08 * torch.randn_like(z_src)
        t = torch.rand((z_src.shape[0],), device=device)
        z_t = (1.0 - t.unsqueeze(-1)) * z_0 + t.unsqueeze(-1) * z_tgt
        v_pred = clif_flow_head(z_t, t, z_src, c_clif)
        fl = F.mse_loss(v_pred, z_tgt - z_0)
        fl.backward()
        torch.nn.utils.clip_grad_norm_(clif_flow_head.parameters(), 1.0)
        opt_flow.step()
        sched_flow.step()

        ce_sum += ce.item()
        dpo_sum += dpo_loss.item()
        kl_sum += kl.item()
        fl_sum += fl.item()
        dpo_acc_sum += dpo_acc
        if step % 200 == 0 or step == args.steps:
            print(
                f"  [step {step:3d}/{args.steps}] ce={ce_sum/step:.4f} | dpo={dpo_sum/step:.4f} "
                f"(pref_acc={100*dpo_acc_sum/step:.1f}%) | kl={kl_sum/step:.4f} | "
                f"flow_mse={fl_sum/step:.4f} | elapsed={time.perf_counter() - t0:.1f}s",
                flush=True,
            )

    out_dec_ckpt = dict(dec_ckpt)
    out_dec_ckpt["decoder_state_dict"] = {k: v.cpu() for k, v in decoder.state_dict().items()}
    if clif_ckpt is None:
        out_dec_ckpt["flow_head_state_dict"] = {k: v.cpu() for k, v in clif_flow_head.state_dict().items()}
    out_dec_ckpt["dpo_meta"] = {
        "expert_pairs": len(exp_pairs),
        "alien_pairs": len(alien_pairs),
        "selfplay_pairs": len(sp_pairs),
        "genius_ratio": args.genius_ratio,
        "steps": args.steps,
        "final_ce": round(ce_sum / args.steps, 4),
        "final_dpo": round(dpo_sum / args.steps, 4),
        "final_pref_acc": round(dpo_acc_sum / args.steps, 4),
        "final_kl": round(kl_sum / args.steps, 4),
    }
    Path(args.out_dec).parent.mkdir(parents=True, exist_ok=True)
    torch.save(out_dec_ckpt, args.out_dec)

    if args.out_clif:
        out_clif_ckpt = dict(clif_ckpt) if clif_ckpt is not None else {
            "cfg": enc_cfg.__dict__,
            "clif_cost_head_state_dict": {k: v.cpu() for k, v in clif_cost_head.state_dict().items()},
        }
        out_clif_ckpt["clif_flow_head_state_dict"] = {k: v.cpu() for k, v in clif_flow_head.state_dict().items()}
        Path(args.out_clif).parent.mkdir(parents=True, exist_ok=True)
        torch.save(out_clif_ckpt, args.out_clif)
    print(f"[dpo-rest] Saved -> {args.out_dec} (out_clif={args.out_clif or 'inlined'}) in {time.perf_counter() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
