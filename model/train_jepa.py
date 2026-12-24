"""Phase 3 (Stage 1): Fast GPU training of LeJEPA / Looped-Transformer AST-JEPA backbone."""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Dict

import torch

from model.architecture import ASTJepaBackbone, ModelConfig, count_parameters
from model.dataset import ASTJepaDataset
from model.losses import LossWeights, compute_lejepa_loss
from model.vocab import ID_PAD


def _trim_pad(tokens: torch.Tensor) -> torch.Tensor:
    non_pad = (tokens != ID_PAD).any(dim=0)
    if not non_pad.any():
        return tokens[:, :2]
    last_col = int(non_pad.nonzero(as_tuple=False)[-1].item()) + 1
    return tokens[:, : max(last_col, 2)]


def _make_length_bucketed_batches(
    ds: ASTJepaDataset, batch_size: int, training: bool
) -> list[torch.Tensor]:
    n = len(ds)
    lengths = (ds.anchor_tokens != ID_PAD).sum(dim=1).float()
    keys = lengths + (torch.rand(n) * 10.0 if training else 0.0)
    order = torch.argsort(keys)
    batches = [order[s : s + batch_size] for s in range(0, n, batch_size)]
    if training:
        batches = [b for b in batches if len(b) == batch_size]
        perm = torch.randperm(len(batches)).tolist()
        batches = [batches[i] for i in perm]
    return batches


def run_epoch(
    model: ASTJepaBackbone,
    ds: ASTJepaDataset,
    batch_size: int,
    weights: LossWeights,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
    use_amp: bool = True,
    log_every: int = 1000,
) -> Dict[str, float]:
    training = optimizer is not None
    model.train(training)

    batches = _make_length_bucketed_batches(ds, batch_size, training)
    total_batches = len(batches)
    amp_dtype = (
        torch.bfloat16
        if device.type == "cuda" and torch.cuda.is_bf16_supported()
        else torch.float16
    )

    sums: Dict[str, float] = {}
    steps = 0
    t_start = time.time()

    for idx in batches:
        B = len(idx)
        anchor = ds.anchor_tokens[idx].to(device=device, dtype=torch.long, non_blocking=True)
        equiv = ds.equiv_tokens[idx].to(device=device, dtype=torch.long, non_blocking=True)
        best = ds.best_tokens[idx].to(device=device, dtype=torch.long, non_blocking=True)
        neg = ds.neg_tokens[idx].to(device=device, dtype=torch.long, non_blocking=True)

        num_p = ds.trace_num_probes[idx]
        p1 = (torch.rand(B) * num_p.float()).long().clamp(max=ds.max_probes - 1)
        p2 = (torch.rand(B) * num_p.float()).long().clamp(max=ds.max_probes - 1)
        t_in = torch.cat(
            [ds.trace_inputs[idx, p1], ds.trace_inputs[idx, p2]], dim=0
        ).to(device=device, dtype=torch.long, non_blocking=True)
        t_out = torch.cat(
            [ds.trace_outputs[idx, p1], ds.trace_outputs[idx, p2]], dim=0
        ).to(device=device, dtype=torch.long, non_blocking=True)
        t_bool = torch.cat([ds.trace_is_bool[idx], ds.trace_is_bool[idx]], dim=0).to(
            device=device, non_blocking=True
        )

        ast_cat = _trim_pad(torch.cat([anchor, equiv, best, neg], dim=0))
        t_in = _trim_pad(t_in)

        if training:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(training):
            with torch.amp.autocast(
                device_type=device.type,
                dtype=amp_dtype,
                enabled=use_amp and device.type == "cuda",
            ):
                z_cat = model.encode(ast_cat)
                z_a, z_eq, z_best, z_neg = z_cat.split(B, dim=0)

                z_in = model.encode(t_in)
                z_out = model.out_encoder(t_out, t_bool)

                zeros = torch.zeros_like(z_a)
                pred_a_to_eq = model.predictor(z_a, zeros, mode=0)
                pred_eq_to_a = model.predictor(z_eq, zeros, mode=0)
                pred_a_to_best = pred_a_to_eq
                pred_exec = model.predictor(torch.cat([z_a, z_a], dim=0), z_in, mode=1)

                loss, metrics = compute_lejepa_loss(
                    z_a.float(),
                    z_eq.float(),
                    z_best.float(),
                    z_neg.float(),
                    pred_a_to_eq.float(),
                    pred_eq_to_a.float(),
                    pred_a_to_best.float(),
                    pred_exec.float(),
                    z_out.float(),
                    weights,
                )

            if training:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()

        for k, v in metrics.items():
            sums[k] = sums.get(k, 0.0) + v
        steps += 1
        if training and log_every > 0 and steps % log_every == 0:
            dt = time.time() - t_start
            print(
                f"  step {steps:5d}/{total_batches} ({dt:.0f}s) | "
                f"loss={sums['loss']/steps:.3f} "
                f"dist(eq={sums['dist_eq']/steps:.3f}, neg={sums['dist_neg']/steps:.3f}) "
                f"cos(eq={sums['cos_eq']/steps:.3f}, neg={sums['cos_neg']/steps:.3f}) "
                f"std={sums['z_std']/steps:.3f}"
            )

    return {k: v / max(steps, 1) for k, v in sums.items()}


def main() -> None:
    parser = argparse.ArgumentParser(description="Train isonet-jepa LeJEPA / Looped backbone")
    parser.add_argument("--data", type=str, default="data/dataset_100k.parquet")
    parser.add_argument("--out", type=str, default="checkpoints/jepa_backbone.pt")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--d-model", type=int, default=256)
    parser.add_argument("--enc-layers", type=int, default=4)
    parser.add_argument("--enc-loops", type=int, default=1)
    parser.add_argument("--pred-loops", type=int, default=1)
    parser.add_argument("--max-ast-len", type=int, default=80)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--val-limit", type=int, default=8000)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"[train_jepa] Loading dataset from {args.data} on {device}...")
    train_ds = ASTJepaDataset(args.data, split="train", max_ast_len=args.max_ast_len, limit=args.limit)
    val_ds = ASTJepaDataset(
        args.data,
        split="val",
        max_ast_len=args.max_ast_len,
        limit=min(args.val_limit, args.limit) if args.limit else args.val_limit,
    )
    print(f"[train_jepa] train={len(train_ds):,}, val={len(val_ds):,}")

    cfg = ModelConfig(
        d_model=args.d_model,
        enc_layers=args.enc_layers,
        enc_loops=args.enc_loops,
        pred_loops=args.pred_loops,
        max_seq_len=max(136, args.max_ast_len + 8),
    )
    model = ASTJepaBackbone(cfg).to(device)
    eff_depth = cfg.enc_layers * cfg.enc_loops
    print(
        f"[train_jepa] ASTJepaBackbone params: total={count_parameters(model):,} "
        f"(encoder={count_parameters(model.encoder):,}, layers={cfg.enc_layers}x{cfg.enc_loops}={eff_depth} eff depth, "
        f"predictor={count_parameters(model.predictor):,}, pred_loops={cfg.pred_loops})"
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    def lr_lambda(ep: int) -> float:
        warmup = min(2, max(1, args.epochs // 4))
        if ep < warmup:
            return (ep + 1) / float(warmup)
        progress = (ep - warmup) / max(args.epochs - warmup, 1)
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    weights = LossWeights()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    best_val_score = float("-inf")
    history = []

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        tr = run_epoch(model, train_ds, args.batch_size, weights, device, optimizer=optimizer)
        va = run_epoch(model, val_ds, args.batch_size, weights, device, optimizer=None)
        scheduler.step()
        dt = time.time() - t0

        margin = va["dist_neg"] - va["dist_eq"]
        cos_gap = va["cos_eq"] - va["cos_neg"]
        # Combined selection metric: cosine separation + distance margin
        score = cos_gap + 0.5 * margin
        print(
            f"Epoch {epoch:02d}/{args.epochs} ({dt:.1f}s) | "
            f"tr={tr['loss']:.3f} val={va['loss']:.3f} | "
            f"dist(eq={va['dist_eq']:.3f}, best={va['dist_best']:.3f}, neg={va['dist_neg']:.3f}, gap={margin:+.3f}) | "
            f"cos(eq={va['cos_eq']:.3f}, neg={va['cos_neg']:.3f}, gap={cos_gap:+.3f}) | "
            f"std={va['z_std']:.3f}"
        )

        rec = {"epoch": epoch, "train": tr, "val": va, "margin": margin, "cos_gap": cos_gap}
        history.append(rec)

        if score > best_val_score:
            best_val_score = score
            torch.save(
                {
                    "cfg": cfg.__dict__,
                    "state_dict": model.state_dict(),
                    "epoch": epoch,
                    "val_metrics": va,
                    "history": history,
                },
                out_path,
            )

    hist_path = out_path.with_suffix(".history.json")
    hist_path.write_text(json.dumps(history, indent=2))
    print(f"[train_jepa] Saved best checkpoint (score={best_val_score:+.3f}) to {out_path}")


if __name__ == "__main__":
    main()
