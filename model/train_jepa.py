"""Phase 3 (Stage 1): Train the Semantic AST-JEPA backbone (E_theta + P_phi + E_out)."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict

import torch
from torch.utils.data import DataLoader

from model.architecture import ASTJepaBackbone, ModelConfig, count_parameters
from model.dataset import ASTJepaDataset
from model.losses import LossWeights, compute_lejepa_loss


def run_epoch(
    model: ASTJepaBackbone,
    loader: DataLoader,
    weights: LossWeights,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
    scaler: torch.amp.GradScaler | None = None,
    use_amp: bool = True,
) -> Dict[str, float]:
    training = optimizer is not None
    model.train(training)

    sums: Dict[str, float] = {}
    steps = 0

    for batch in loader:
        anchor = batch["anchor"].to(device, non_blocking=True)
        equiv = batch["equiv"].to(device, non_blocking=True)
        best = batch["best"].to(device, non_blocking=True)
        neg = batch["neg"].to(device, non_blocking=True)
        trace_in = batch["trace_in"].to(device, non_blocking=True)
        trace_out = batch["trace_out"].to(device, non_blocking=True)
        trace_is_bool = batch["trace_is_bool"].to(device, non_blocking=True)

        if training:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(training):
            with torch.amp.autocast(
                device_type=device.type,
                dtype=torch.bfloat16 if device.type == "cuda" and torch.cuda.is_bf16_supported() else torch.float16,
                enabled=use_amp and device.type == "cuda",
            ):
                z_a = model.encode(anchor)
                z_eq = model.encode(equiv)
                z_best = model.encode(best)
                z_neg = model.encode(neg)
                z_in = model.encode(trace_in)
                z_out = model.out_encoder(trace_out, trace_is_bool)

                zeros = torch.zeros_like(z_a)
                pred_a_to_eq = model.predictor(z_a, zeros, mode=0)
                pred_eq_to_a = model.predictor(z_eq, zeros, mode=0)
                pred_a_to_best = model.predictor(z_a, zeros, mode=0)
                pred_exec = model.predictor(z_a, z_in, mode=1)

                # Compute losses in fp32 for covariance stability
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
                if scaler is not None and scaler.is_enabled():
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()

        for k, v in metrics.items():
            sums[k] = sums.get(k, 0.0) + v
        steps += 1

    return {k: v / max(steps, 1) for k, v in sums.items()}


def main() -> None:
    parser = argparse.ArgumentParser(description="Train isonet-jepa LeJEPA backbone")
    parser.add_argument("--data", type=str, default="data/dataset_100k.parquet")
    parser.add_argument("--out", type=str, default="checkpoints/jepa_backbone.pt")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--d-model", type=int, default=256)
    parser.add_argument("--enc-layers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"[train_jepa] Loading dataset from {args.data} on {device}...")
    train_ds = ASTJepaDataset(args.data, split="train", limit=args.limit)
    val_ds = ASTJepaDataset(args.data, split="val", limit=args.limit)
    print(f"[train_jepa] train={len(train_ds)}, val={len(val_ds)}")

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        drop_last=True,
        num_workers=2,
        pin_memory=(device.type == "cuda"),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        drop_last=False,
        num_workers=2,
        pin_memory=(device.type == "cuda"),
    )

    cfg = ModelConfig(d_model=args.d_model, enc_layers=args.enc_layers)
    model = ASTJepaBackbone(cfg).to(device)
    print(
        f"[train_jepa] ASTJepaBackbone params: total={count_parameters(model):,} "
        f"(encoder={count_parameters(model.encoder):,}, predictor={count_parameters(model.predictor):,})"
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-5)
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    scaler = torch.amp.GradScaler(enabled=(device.type == "cuda" and not use_bf16))
    weights = LossWeights()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    best_val_margin = float("-inf")
    history = []

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        tr = run_epoch(model, train_loader, weights, device, optimizer=optimizer, scaler=scaler)
        va = run_epoch(model, val_loader, weights, device, optimizer=None)
        scheduler.step()
        dt = time.time() - t0

        margin = va["dist_neg"] - va["dist_eq"]
        cos_gap = va["cos_eq"] - va["cos_neg"]
        print(
            f"Epoch {epoch:02d}/{args.epochs} ({dt:.1f}s) | "
            f"tr_loss={tr['loss']:.4f} val_loss={va['loss']:.4f} | "
            f"dist(eq={va['dist_eq']:.3f}, best={va['dist_best']:.3f}, neg={va['dist_neg']:.3f}, gap={margin:+.3f}) | "
            f"cos(eq={va['cos_eq']:.3f}, neg={va['cos_neg']:.3f}, gap={cos_gap:+.3f}) | "
            f"std={va['z_std']:.3f}"
        )

        rec = {"epoch": epoch, "train": tr, "val": va, "margin": margin, "cos_gap": cos_gap}
        history.append(rec)

        if margin > best_val_margin:
            best_val_margin = margin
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
    print(f"[train_jepa] Saved best checkpoint (margin={best_val_margin:+.3f}) to {out_path}")


if __name__ == "__main__":
    main()
