"""Stratified High-Weight Expert + Self-Play Discovery Post-Trainer.

Solves the 2M-dataset dilution problem by dedicating an explicit fraction (`--genius-ratio`,
default 0.35 = 35% of every gradient step!) to:
  1. Curated human-expert context-aware & Hacker's Delight rewrites (`data/expert_rewrites_v4.jsonl`)
  2. Model-discovered creative self-play wins (`data/grpo_clif_wins*.jsonl`, `data/genius_discoveries_v4.jsonl`)
  3. Z3-proven Cranelift-faster real Milo + LLVM pairs (strictly holding out top `--holdout-top-hot`!)

Anchored with:
  - 65% standard v4 replay (`dataset_v4_2m.parquet`) + light KL penalty back to `decoder_v4.pt`
    so the decoder absorbs human-style contextual intelligence with ZERO catastrophic forgetting!
  - Joint update of `clif_flow_head` so latent-space Flow ODE learns to jump straight into
    branchless / path-sensitive / deforested target basins!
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
    LatentFlowHead,
    ModelConfig,
)
from model.dataset import ASTJepaDataset
from model.superopt import clif_cost_key
from model.verifier_client import VerifierClient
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
            # Keep unbounded-proven pairs for non-range-conditioned v4 decoder
            continue
        orig = r.get("orig_tokens")
        opt = r.get("opt_tokens")
        if not (orig and opt) or orig == opt:
            continue
        orig_i = [int(t) for t in orig]
        opt_i = [int(t) for t in opt]
        okey = tuple(orig_i)
        if okey in holdout_origs:
            continue
        ty = r.get("type_tokens") or orig_to_ty.get(okey)
        if not ty:
            continue
        # Require strict Cranelift win if clif metadata is present
        oc, cc = r.get("orig_clif"), r.get("opt_clif")
        if oc and cc and not (clif_cost_key(cc) < clif_cost_key(oc)):
            continue
        pk = (okey, tuple(opt_i))
        if pk in seen:
            continue
        seen.add(pk)
        out.append((orig_i, opt_i, [int(t) for t in ty]))
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Stratified high-weight expert + self-play discovery post-trainer")
    parser.add_argument("--expert-jsonl", type=str, default="data/expert_rewrites_v4.jsonl")
    parser.add_argument("--selfplay-jsonl", type=str, nargs="*", default=["data/grpo_clif_wins_kl.jsonl", "data/genius_discoveries_v4.jsonl"])
    parser.add_argument("--programs-json", type=str, default="data/milo_programs_v4.json")
    parser.add_argument("--holdout-top-hot", type=int, default=150)
    parser.add_argument("--replay-data", type=str, default="data/dataset_v4_2m.parquet")
    parser.add_argument("--replay-limit", type=int, default=20000)
    parser.add_argument("--jepa-ckpt", type=str, default="checkpoints/v4/jepa_v4.pt")
    parser.add_argument("--dec-ckpt", type=str, default="checkpoints/v4/decoder_v4.pt")
    parser.add_argument("--clif-heads-ckpt", type=str, default="checkpoints/v4/clif_heads_v4.pt")
    parser.add_argument("--out-dec", type=str, default="checkpoints/v4/decoder_v4_creative.pt")
    parser.add_argument("--out-clif", type=str, default="checkpoints/v4/clif_heads_v4_creative.pt")
    parser.add_argument("--genius-ratio", type=float, default=0.35, help="Fraction of every batch reserved for upweighted expert/genius wins")
    parser.add_argument("--steps", type=int, default=600)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=8e-5)
    parser.add_argument("--beta-kl", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    t0 = time.perf_counter()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Build strict holdout set (exact top-N hot real Milo regions!) & orig->type lookup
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

    genius_pairs: List[Tuple[List[int], List[int], List[int]]] = []
    exp_pairs = _load_jsonl_pairs(args.expert_jsonl, holdout_origs, orig_to_ty)
    genius_pairs.extend(exp_pairs)
    sp_count = 0
    for sp in args.selfplay_jsonl:
        ps = _load_jsonl_pairs(sp, holdout_origs, orig_to_ty)
        genius_pairs.extend(ps)
        sp_count += len(ps)
    print(
        f"[creative-post] Loaded {len(exp_pairs)} expert + {sp_count} self-play genius pairs "
        f"(total genius={len(genius_pairs)}, held out {len(holdout_origs)} top hot regions)",
        flush=True,
    )
    if not genius_pairs:
        raise RuntimeError("No genius/expert pairs found!")

    # Load standard v4 replay anchor
    ds_rep = ASTJepaDataset(args.replay_data, split="train", max_ast_len=128, limit=args.replay_limit, keep_raw=True)
    replay_pairs: List[Tuple[List[int], List[int], List[int]]] = []
    for i in range(len(ds_rep)):
        o = ds_rep.anchor_tokens_raw[i]
        b = ds_rep.best_tokens_raw[i]
        ty = ds_rep.type_tokens_raw[i]
        if tuple(o) not in holdout_origs:
            replay_pairs.append((o, b, ty))

    jepa_ckpt = torch.load(args.jepa_ckpt, map_location=device, weights_only=False)
    dec_ckpt = torch.load(args.dec_ckpt, map_location=device, weights_only=False)
    clif_ckpt = torch.load(args.clif_heads_ckpt, map_location=device, weights_only=False)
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

    clif_cost_head = CostHead(enc_cfg.d_model, hidden=enc_cfg.d_model, cost_dims=3).to(device).eval()
    clif_cost_head.load_state_dict(clif_ckpt["clif_cost_head_state_dict"])

    clif_flow_head = LatentFlowHead(enc_cfg.d_model, hidden=enc_cfg.d_model * 2, cost_dims=3).to(device)
    clif_flow_head.load_state_dict(clif_ckpt["clif_flow_head_state_dict"])

    # Pre-encode all genius & replay pairs ONCE through frozen jepa_v4 backbone!
    all_origs = [x[0] for x in genius_pairs] + [x[0] for x in replay_pairs]
    all_opts = [x[1] for x in genius_pairs] + [x[1] for x in replay_pairs]
    n_g = len(genius_pairs)
    print(f"[creative-post] Pre-encoding {len(all_origs):,} (orig, opt) pairs on {device}...", flush=True)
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
    opt_flow = torch.optim.AdamW(clif_flow_head.parameters(), lr=5e-4, weight_decay=1e-2)
    sched_dec = torch.optim.lr_scheduler.CosineAnnealingLR(opt_dec, T_max=args.steps)
    sched_flow = torch.optim.lr_scheduler.CosineAnnealingLR(opt_flow, T_max=args.steps)

    bs_g = max(int(round(args.batch_size * args.genius_ratio)), 8)
    bs_r = max(args.batch_size - bs_g, 8)
    n_r = len(replay_pairs)

    ce_sum = kl_sum = fl_sum = 0.0
    decoder.train()
    clif_flow_head.train()
    for step in range(1, args.steps + 1):
        ig = torch.randint(0, n_g, (bs_g,), device=device)
        ir = torch.randint(0, n_r, (bs_r,), device=device)

        # Decode target `opt` from BOTH `z_opt` (pure manifold decode) AND `z_orig` (direct jump!),
        # teaching the decoder to emit the smart rewrite straight from `orig`'s latent as well as flow-shifted latents!
        use_orig_lat = torch.rand((bs_g,), device=device) < 0.45
        zg_in = torch.where(use_orig_lat.unsqueeze(-1), z_g_orig[ig], z_g_opt[ig])
        zr_in = z_r_opt[ir]

        z_in = torch.cat([zg_in, zr_in], dim=0)
        c_in = torch.cat([c_g_opt_dec[ig], c_r_opt_dec[ir]], dim=0)
        opt_toks = [genius_pairs[int(k)][1] for k in ig.tolist()] + [replay_pairs[int(k)][1] for k in ir.tolist()]
        ty_toks = [genius_pairs[int(k)][2] for k in ig.tolist()] + [replay_pairs[int(k)][2] for k in ir.tolist()]

        seq_t = _pad_batch(opt_toks, max_len=dec_cfg.max_seq_len, device=device)
        ty_t = _pad_types(ty_toks, max_t=dec_cfg.max_type_len, device=device)
        inp, tgt = seq_t[:, :-1], seq_t[:, 1:]

        opt_dec.zero_grad(set_to_none=True)
        logits = decoder(z_in, ty_t, inp, target_cost=c_in)
        ce = F.cross_entropy(logits.reshape(-1, logits.size(-1)), tgt.reshape(-1), ignore_index=ID_PAD)
        with torch.no_grad():
            ref_logits = ref_decoder(z_in, ty_t, inp, target_cost=c_in)
        logp = F.log_softmax(logits, dim=-1)
        ref_logp = F.log_softmax(ref_logits, dim=-1)
        mask = (tgt != ID_PAD).float()
        kl = ((logp.exp() * (logp - ref_logp)).sum(dim=-1) * mask).sum() / mask.sum().clamp(min=1.0)
        loss_dec = ce + args.beta_kl * kl
        loss_dec.backward()
        torch.nn.utils.clip_grad_norm_(decoder.parameters(), 1.0)
        opt_dec.step()
        sched_dec.step()

        # Also sharpen `clif_flow_head` on upweighted genius trajectories `z_orig -> z_opt`!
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
        kl_sum += kl.item()
        fl_sum += fl.item()
        if step % 150 == 0 or step == args.steps:
            print(
                f"  [step {step:3d}/{args.steps}] ce={ce_sum/step:.4f} | kl={kl_sum/step:.4f} | "
                f"flow_mse={fl_sum/step:.4f} | elapsed={time.perf_counter() - t0:.1f}s",
                flush=True,
            )

    out_dec_ckpt = dict(dec_ckpt)
    out_dec_ckpt["decoder_state_dict"] = {k: v.cpu() for k, v in decoder.state_dict().items()}
    out_dec_ckpt["creative_meta"] = {
        "expert_pairs": len(exp_pairs),
        "selfplay_pairs": sp_count,
        "genius_ratio": args.genius_ratio,
        "steps": args.steps,
        "final_ce": round(ce_sum / args.steps, 4),
        "final_kl": round(kl_sum / args.steps, 4),
    }
    torch.save(out_dec_ckpt, args.out_dec)

    out_clif_ckpt = dict(clif_ckpt)
    out_clif_ckpt["clif_flow_head_state_dict"] = {k: v.cpu() for k, v in clif_flow_head.state_dict().items()}
    torch.save(out_clif_ckpt, args.out_clif)
    print(f"[creative-post] Saved -> {args.out_dec} & {args.out_clif} in {time.perf_counter() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
