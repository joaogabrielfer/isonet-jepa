"""Fast Stage-2b trainer for the two frontier latent-search heads on any frozen JEPA backbone:
  1. `EquivEnergyHead`: Learned semantic-basin boundary discriminator E_equiv(z0, z_cand)
     separating `(anchor, equiv/best)` from `(anchor, 1-node hard_neg)` and out-of-basin pairs.
  2. `LatentFlowHead`: Conditional Flow Matching velocity field transporting `z_anchor -> z_best`
     conditioned on target 3-axis cost `[log1p(steps), log1p(peak_nodes), log1p(dup_count)]`.

Trains locally on an RTX 3050 in ~2-3 minutes ($0) on top of frozen `checkpoints/v3/jepa_v3.pt`!
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Dict

import torch
import torch.nn.functional as F

from model.architecture import (
    ASTJepaBackbone,
    EquivEnergyHead,
    LatentFlowHead,
    ModelConfig,
    count_parameters,
)
from model.dataset import ASTJepaDataset
from model.discrete_flow import DiscreteASTFlow
from model.vocab import ID_PAD


def _trim_pad(tokens: torch.Tensor) -> torch.Tensor:
    non_pad = (tokens != ID_PAD).any(dim=0)
    if not non_pad.any():
        return tokens[:, :2]
    last_col = int(non_pad.nonzero(as_tuple=False)[-1].item()) + 1
    return tokens[:, : max(last_col, 2)]


def compute_aux_losses(
    energy_head: EquivEnergyHead,
    flow_head: LatentFlowHead,
    z_a: torch.Tensor,
    z_eq: torch.Tensor,
    z_best: torch.Tensor,
    z_neg: torch.Tensor,
    c_best: torch.Tensor,
    noise_std: float = 0.08,
) -> tuple[torch.Tensor, Dict[str, float]]:
    B, D = z_a.shape
    device = z_a.device

    # --- 1. Learned Semantic-Basin Energy Barrier (BCE: 0 = same basin, 1 = crossed cliff) ---
    # Positives: (a, eq), (a, best), (eq, best), (a, a + tiny_noise)
    tiny_noise = z_a + 0.05 * torch.randn_like(z_a)
    pos_l = torch.cat([z_a, z_a, z_eq, z_a], dim=0)
    pos_r = torch.cat([z_eq, z_best, z_best, tiny_noise], dim=0)
    # Negatives: (a, hard_neg), (best, hard_neg), (eq, hard_neg), (a, rolled_other_prog)
    z_other = torch.roll(z_a, shifts=1, dims=0)
    neg_l = torch.cat([z_a, z_best, z_eq, z_a], dim=0)
    neg_r = torch.cat([z_neg, z_neg, z_neg, z_other], dim=0)

    logits_pos = energy_head(pos_l, pos_r)
    logits_neg = energy_head(neg_l, neg_r)
    e_loss = 0.5 * (
        F.binary_cross_entropy_with_logits(logits_pos, torch.zeros_like(logits_pos))
        + F.binary_cross_entropy_with_logits(logits_neg, torch.ones_like(logits_neg))
    )

    # --- 2. Conditional Flow Matching (straight optimal-transport path z_src_noisy -> z_best) ---
    # Train on both anchor -> best and equiv -> best so flow generalizes across starting points!
    z_src = torch.cat([z_a, z_eq], dim=0)
    z_tgt = torch.cat([z_best, z_best], dim=0)
    c_tgt = torch.cat([c_best, c_best], dim=0)

    z_0 = z_src + noise_std * torch.randn_like(z_src)
    t = torch.rand((2 * B,), device=device, dtype=z_a.dtype)
    t_col = t.unsqueeze(-1)
    z_t = (1.0 - t_col) * z_0 + t_col * z_tgt
    v_target = z_tgt - z_0
    v_pred = flow_head(z_t, t, z_src, c_tgt)
    flow_loss = F.mse_loss(v_pred, v_target)

    total = e_loss + flow_loss
    with torch.no_grad():
        # Hard-negative specific accuracy: (a, eq) < 0 and (a, hard_neg) > 0
        pos_ok = (logits_pos[:B] < 0.0).float().mean().item()
        hard_neg_ok = (logits_neg[:B] > 0.0).float().mean().item()
        hard_acc = 0.5 * (pos_ok + hard_neg_ok)
        # Check 4-step ODE transport quality on a quick slice
        z_cur = z_a[: min(B, 64)].clone()
        z_src_s = z_cur.clone()
        c_s = c_best[: min(B, 64)]
        dt = 0.25
        for s in range(4):
            tv = torch.full((z_cur.shape[0],), (s + 0.5) * dt, device=device, dtype=z_cur.dtype)
            z_cur = z_cur + dt * flow_head(z_cur, tv, z_src_s, c_s)
        cos_before = F.cosine_similarity(z_src_s, z_best[: z_cur.shape[0]], dim=-1).mean().item()
        cos_after = F.cosine_similarity(z_cur, z_best[: z_cur.shape[0]], dim=-1).mean().item()

    return total, {
        "loss": total.item(),
        "e_loss": e_loss.item(),
        "flow_loss": flow_loss.item(),
        "hard_acc": hard_acc,
        "cos_before": cos_before,
        "cos_after": cos_after,
    }


def run_epoch(
    backbone: ASTJepaBackbone,
    energy_head: EquivEnergyHead,
    flow_head: LatentFlowHead,
    ds: ASTJepaDataset,
    batch_size: int,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
    scheduler: torch.optim.lr_scheduler.LRScheduler | None = None,
    enc_loops: int = 4,
    discrete_flow: DiscreteASTFlow | None = None,
) -> Dict[str, float]:
    training = optimizer is not None
    backbone.eval()
    energy_head.train(training)
    flow_head.train(training)
    if discrete_flow is not None:
        discrete_flow.train(training)

    n = len(ds)
    lengths = (ds.anchor_tokens != ID_PAD).sum(dim=1).float()
    order = torch.argsort(lengths + (torch.rand(n) * 10.0 if training else 0.0))
    batches = [order[s : s + batch_size] for s in range(0, n, batch_size)]
    if training:
        batches = [b for b in batches if len(b) == batch_size]
        batches = [batches[i] for i in torch.randperm(len(batches)).tolist()]

    amp_dtype = (
        torch.bfloat16
        if device.type == "cuda" and torch.cuda.is_bf16_supported()
        else torch.float16
    )
    sums: Dict[str, float] = {}
    steps = 0

    for idx in batches:
        B = len(idx)
        a = ds.anchor_tokens[idx].to(device=device, dtype=torch.long, non_blocking=True)
        e = ds.equiv_tokens[idx].to(device=device, dtype=torch.long, non_blocking=True)
        b = ds.best_tokens[idx].to(device=device, dtype=torch.long, non_blocking=True)
        ng = ds.neg_tokens[idx].to(device=device, dtype=torch.long, non_blocking=True)
        c_best = torch.stack(
            [
                torch.log1p(ds.best_steps[idx].to(device, non_blocking=True)),
                torch.log1p(ds.best_peak_nodes[idx].to(device, non_blocking=True)),
                torch.log1p(ds.best_dup_count[idx].to(device, non_blocking=True)),
            ],
            dim=-1,
        )

        cat = _trim_pad(torch.cat([a, e, b, ng], dim=0))
        L_trim = cat.shape[1]
        t_depths = t_slots = None
        if (backbone.cfg.tree_pos or backbone.cfg.hier_pool) and ds.has_tree_pos:
            t_depths = torch.cat(
                [ds.anchor_depths[idx], ds.equiv_depths[idx], ds.best_depths[idx], ds.neg_depths[idx]],
                dim=0,
            )[:, :L_trim].to(device=device, dtype=torch.long, non_blocking=True)
            t_slots = torch.cat(
                [ds.anchor_slots[idx], ds.equiv_slots[idx], ds.best_slots[idx], ds.neg_slots[idx]],
                dim=0,
            )[:, :L_trim].to(device=device, dtype=torch.long, non_blocking=True)
        with torch.no_grad():
            with torch.amp.autocast(
                device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")
            ):
                z_all = backbone.encode(
                    cat,
                    num_loops=enc_loops,
                    dynamic_halt=False,
                    tree_depths=t_depths,
                    tree_slots=t_slots,
                ).float()
        z_a, z_eq, z_best, z_neg = z_all.split(B, dim=0)

        if training:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(training):
            loss, met = compute_aux_losses(
                energy_head, flow_head, z_a, z_eq, z_best, z_neg, c_best
            )
            if discrete_flow is not None:
                ty = ds.type_tokens[idx].to(device=device, dtype=torch.long, non_blocking=True)
                b_trim = _trim_pad(b)
                df_loss, df_met = discrete_flow.compute_loss(b_trim, ty, z_best, c_best)
                loss = loss + df_loss
                met.update(df_met)
            if training:
                loss.backward()
                all_p = list(energy_head.parameters()) + list(flow_head.parameters())
                if discrete_flow is not None:
                    all_p += list(discrete_flow.parameters())
                torch.nn.utils.clip_grad_norm_(all_p, 1.0)
                optimizer.step()
                if scheduler is not None:
                    scheduler.step()

        for k, v in met.items():
            sums[k] = sums.get(k, 0.0) + v
        steps += 1

    return {k: v / max(steps, 1) for k, v in sums.items()}


def main() -> None:
    parser = argparse.ArgumentParser(description="Train EquivEnergyHead + LatentFlowHead on frozen JEPA")
    parser.add_argument("--data", type=str, default="data/dataset_v3_2m.parquet")
    parser.add_argument("--jepa-ckpt", type=str, default="checkpoints/v3/jepa_v3.pt")
    parser.add_argument("--out", type=str, default="checkpoints/v3/aux_heads_v3.pt")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1.2e-3)
    parser.add_argument("--limit", type=int, default=200_000)
    parser.add_argument("--val-limit", type=int, default=12_000)
    parser.add_argument("--enc-loops", type=int, default=4)
    parser.add_argument("--max-ast-len", type=int, default=84)
    parser.add_argument("--train-discrete-flow", action="store_true", default=False)
    parser.add_argument("--use-clif-costs", action="store_true", default=False)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ckpt = torch.load(args.jepa_ckpt, map_location=device, weights_only=False)
    cfg = ModelConfig.from_dict(ckpt["cfg"])
    backbone = ASTJepaBackbone(cfg).to(device)
    backbone.load_state_dict(ckpt["state_dict"])
    for p in backbone.parameters():
        p.requires_grad_(False)
    backbone.eval()

    energy_head = EquivEnergyHead(cfg.d_model, hidden=cfg.d_model).to(device)
    flow_head = LatentFlowHead(cfg.d_model, hidden=cfg.d_model * 2, cost_dims=cfg.cost_dims).to(device)
    discrete_flow = (
        DiscreteASTFlow(
            latent_dim=cfg.d_model,
            d_model=256,
            layers=3,
            heads=4,
            ff=768,
            max_seq_len=max(144, args.max_ast_len + 8),
            cost_dims=cfg.cost_dims,
            vocab_version=getattr(cfg, "vocab_version", 3),
        ).to(device)
        if args.train_discrete_flow
        else None
    )
    print(
        f"[train_aux_heads] Frozen E_theta (d={cfg.d_model}) | "
        f"EquivEnergyHead={count_parameters(energy_head):,} | "
        f"LatentFlowHead={count_parameters(flow_head):,}"
        + (f" | DiscreteASTFlow={count_parameters(discrete_flow):,}" if discrete_flow else ""),
        flush=True,
    )

    need_tree = bool(cfg.tree_pos or cfg.hier_pool)
    train_ds = ASTJepaDataset(
        args.data, split="train", max_ast_len=args.max_ast_len, limit=args.limit,
        precompute_tree_pos=need_tree, use_clif_costs=args.use_clif_costs,
    )
    val_ds = ASTJepaDataset(
        args.data, split="val", max_ast_len=args.max_ast_len, limit=args.val_limit,
        precompute_tree_pos=need_tree, use_clif_costs=args.use_clif_costs,
    )
    print(f"[train_aux_heads] train={len(train_ds):,}, val={len(val_ds):,}, use_clif_costs={train_ds.has_clif_costs}", flush=True)

    params = list(energy_head.parameters()) + list(flow_head.parameters())
    if discrete_flow is not None:
        params += list(discrete_flow.parameters())
    total_steps = max(1, (len(train_ds) // args.batch_size) * args.epochs)
    warmup = max(50, int(0.05 * total_steps))
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=1e-2)

    def lr_lambda(step: int) -> float:
        if step < warmup:
            return (step + 1) / float(warmup)
        p = (step - warmup) / max(total_steps - warmup, 1)
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * p))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    best_e_loss = float("inf")
    best_flow_loss = float("inf")
    best_dflow_acc = -1.0
    best_energy_sd = None
    best_flow_sd = None
    best_dflow_sd = None
    best_metrics = {}
    hist = []

    for ep in range(1, args.epochs + 1):
        t0 = time.time()
        tr = run_epoch(
            backbone, energy_head, flow_head, train_ds, args.batch_size, device,
            optimizer=opt, scheduler=sched, enc_loops=args.enc_loops, discrete_flow=discrete_flow,
        )
        va = run_epoch(
            backbone, energy_head, flow_head, val_ds, args.batch_size, device,
            optimizer=None, enc_loops=args.enc_loops, discrete_flow=discrete_flow,
        )
        df_str = f" | dflow_acc={va['dflow_acc']:.3f}" if "dflow_acc" in va else ""
        print(
            f"Epoch {ep:02d}/{args.epochs} ({time.time()-t0:.1f}s) | "
            f"val_loss={va['loss']:.4f} (e={va['e_loss']:.3f}, flow={va['flow_loss']:.3f}) | "
            f"hard_neg_acc={va['hard_acc']:.3f} | "
            f"flow_cos(z_a->z_best: {va['cos_before']:.3f} -> {va['cos_after']:.3f}){df_str}",
            flush=True,
        )
        hist.append({"epoch": ep, "train": tr, "val": va})
        updated = False
        if va["e_loss"] < best_e_loss:
            best_e_loss = va["e_loss"]
            best_energy_sd = {k: v.detach().cpu().clone() for k, v in energy_head.state_dict().items()}
            best_metrics["e_loss"] = va["e_loss"]
            best_metrics["hard_acc"] = va["hard_acc"]
            updated = True
        if va["flow_loss"] < best_flow_loss:
            best_flow_loss = va["flow_loss"]
            best_flow_sd = {k: v.detach().cpu().clone() for k, v in flow_head.state_dict().items()}
            best_metrics["flow_loss"] = va["flow_loss"]
            best_metrics["cos_before"] = va["cos_before"]
            best_metrics["cos_after"] = va["cos_after"]
            updated = True
        if discrete_flow is not None and va.get("dflow_acc", -1.0) > best_dflow_acc:
            best_dflow_acc = va["dflow_acc"]
            best_dflow_sd = {k: v.detach().cpu().clone() for k, v in discrete_flow.state_dict().items()}
            best_metrics["dflow_acc"] = va["dflow_acc"]
            updated = True
        if updated:
            payload = {
                "cfg": cfg.__dict__,
                "energy_head_state_dict": best_energy_sd,
                "flow_head_state_dict": best_flow_sd,
                "val_metrics": best_metrics,
                "history": hist,
            }
            if best_dflow_sd is not None:
                payload["discrete_flow_state_dict"] = best_dflow_sd
            torch.save(payload, out_path)

    print(
        f"[train_aux_heads] Saved per-head best aux heads "
        f"(e={best_e_loss:.4f}, flow={best_flow_loss:.4f}, dflow_acc={best_dflow_acc:.3f}) -> {out_path}",
        flush=True,
    )


if __name__ == "__main__":
    main()
