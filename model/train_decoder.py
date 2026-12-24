"""Phase 3 (Stage 2): Freeze E_theta and train lightweight ASTDecoder (D_psi) + CostHead (C_omega)."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from model.architecture import (
    ASTDecoder,
    ASTJepaBackbone,
    CostHead,
    ModelConfig,
    count_parameters,
)
from model.dataset import ASTJepaDataset
from model.decoding import type_masked_beam_search
from model.verifier_client import VerifierClient
from model.vocab import ID_PAD


def _decode_ce_loss(
    decoder: ASTDecoder,
    z: torch.Tensor,
    type_tokens: torch.Tensor,
    target_tokens: torch.Tensor,
) -> tuple[torch.Tensor, float]:
    # Teacher forcing: input = [BOS, t0, ..., t_{n-1}], target = [t0, ..., t_{n-1}, EOS]
    dec_in = target_tokens[:, :-1]
    dec_tgt = target_tokens[:, 1:]
    logits = decoder(z, type_tokens, dec_in)
    loss = F.cross_entropy(
        logits.reshape(-1, logits.size(-1)),
        dec_tgt.reshape(-1),
        ignore_index=ID_PAD,
    )
    with torch.no_grad():
        mask = dec_tgt != ID_PAD
        acc = (logits.argmax(dim=-1)[mask] == dec_tgt[mask]).float().mean().item()
    return loss, acc


def run_epoch(
    backbone: ASTJepaBackbone,
    decoder: ASTDecoder,
    cost_head: CostHead,
    loader: DataLoader,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
    use_amp: bool = True,
) -> Dict[str, float]:
    training = optimizer is not None
    backbone.eval()
    decoder.train(training)
    cost_head.train(training)

    sums = {"dec_loss": 0.0, "dec_acc": 0.0, "cost_loss": 0.0, "cost_mae": 0.0}
    steps = 0
    amp_dtype = (
        torch.bfloat16
        if device.type == "cuda" and torch.cuda.is_bf16_supported()
        else torch.float16
    )

    for batch in loader:
        type_toks = batch["type_tokens"].to(device, non_blocking=True)
        anchor = batch["anchor"].to(device, non_blocking=True)
        equiv = batch["equiv"].to(device, non_blocking=True)
        best = batch["best"].to(device, non_blocking=True)
        neg = batch["neg"].to(device, non_blocking=True)

        a_steps = torch.log1p(batch["anchor_steps"].to(device, non_blocking=True))
        e_steps = torch.log1p(batch["equiv_steps"].to(device, non_blocking=True))
        b_steps = torch.log1p(batch["best_steps"].to(device, non_blocking=True))
        n_steps = torch.log1p(batch["neg_steps"].to(device, non_blocking=True))

        with torch.no_grad():
            with torch.amp.autocast(
                device_type=device.type, dtype=amp_dtype, enabled=use_amp and device.type == "cuda"
            ):
                z_a = backbone.encode(anchor).float()
                z_eq = backbone.encode(equiv).float()
                z_best = backbone.encode(best).float()
                z_neg = backbone.encode(neg).float()

        if training:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(training):
            with torch.amp.autocast(
                device_type=device.type, dtype=amp_dtype, enabled=use_amp and device.type == "cuda"
            ):
                # Train D_psi across anchor, equiv, and best ASTs so it decodes the full basin
                loss_a, acc_a = _decode_ce_loss(decoder, z_a, type_toks, anchor)
                loss_eq, acc_eq = _decode_ce_loss(decoder, z_eq, type_toks, equiv)
                loss_best, acc_best = _decode_ce_loss(decoder, z_best, type_toks, best)
                dec_loss = (loss_a + loss_eq + loss_best) / 3.0
                dec_acc = (acc_a + acc_eq + acc_best) / 3.0

                # Train C_omega across all 4 programs per tuple to predict log1p(interaction_steps)
                z_all = torch.cat([z_a, z_eq, z_best, z_neg], dim=0)
                c_tgt = torch.cat([a_steps, e_steps, b_steps, n_steps], dim=0)
                c_pred = cost_head(z_all)
                cost_loss = F.smooth_l1_loss(c_pred, c_tgt)
                cost_mae = (c_pred - c_tgt).abs().mean().item()

                total = dec_loss + cost_loss

            if training:
                total.backward()
                torch.nn.utils.clip_grad_norm_(
                    list(decoder.parameters()) + list(cost_head.parameters()), 1.0
                )
                optimizer.step()

        sums["dec_loss"] += dec_loss.item()
        sums["dec_acc"] += dec_acc
        sums["cost_loss"] += cost_loss.item()
        sums["cost_mae"] += cost_mae
        steps += 1

    return {k: v / max(steps, 1) for k, v in sums.items()}


@torch.no_grad()
def evaluate_decoder_fidelity(
    backbone: ASTJepaBackbone,
    decoder: ASTDecoder,
    dataset: ASTJepaDataset,
    device: torch.device,
    num_samples: int = 100,
    beam_size: int = 4,
) -> Dict[str, float]:
    """Measure exact syntax match and exact semantic equivalence of `decode(encode(A))`."""
    backbone.eval()
    decoder.eval()
    n = min(num_samples, len(dataset))
    exact_ast = 0
    sem_equiv_top1 = 0
    sem_equiv_topk = 0
    valid_decoded = 0

    with VerifierClient() as verifier:
        for i in range(n):
            a_toks = dataset.anchor_tokens[i : i + 1].to(device)
            z = backbone.encode(a_toks)[0]
            orig_raw = dataset.anchor_tokens_raw[i]
            type_raw = dataset.type_tokens_raw[i]

            cands = type_masked_beam_search(
                decoder, z, type_raw, beam_size=beam_size, max_expr_depth=6
            )
            if not cands:
                continue
            valid_decoded += 1
            top1_toks = cands[0][0]
            if top1_toks == orig_raw:
                exact_ast += 1
                sem_equiv_top1 += 1
                sem_equiv_topk += 1
                continue

            # Check top-1 and top-k semantic equivalence
            r1 = verifier.verify(orig_raw, top1_toks, probes=16, smt_prove=False)
            if r1.get("fuzz_equiv"):
                sem_equiv_top1 += 1
                sem_equiv_topk += 1
                continue

            for cand_toks, _ in cands[1:]:
                rk = verifier.verify(orig_raw, cand_toks, probes=16, smt_prove=False)
                if rk.get("fuzz_equiv"):
                    sem_equiv_topk += 1
                    break

    return {
        "evaluated": n,
        "valid_rate": valid_decoded / max(n, 1),
        "exact_ast_top1": exact_ast / max(n, 1),
        "sem_equiv_top1": sem_equiv_top1 / max(n, 1),
        "sem_equiv_topk": sem_equiv_topk / max(n, 1),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train frozen-backbone ASTDecoder and CostHead")
    parser.add_argument("--data", type=str, default="data/dataset_100k.parquet")
    parser.add_argument("--jepa-ckpt", type=str, default="checkpoints/jepa_backbone.pt")
    parser.add_argument("--out", type=str, default="checkpoints/decoder_and_cost.pt")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--eval-samples", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ckpt = torch.load(args.jepa_ckpt, map_location=device, weights_only=False)
    cfg = ModelConfig(**ckpt["cfg"])
    backbone = ASTJepaBackbone(cfg).to(device)
    backbone.load_state_dict(ckpt["state_dict"])
    for p in backbone.parameters():
        p.requires_grad_(False)
    backbone.eval()

    decoder = ASTDecoder(cfg).to(device)
    cost_head = CostHead(cfg.d_model).to(device)
    print(
        f"[train_decoder] Frozen E_theta ({count_parameters(backbone):,} trainable=0) | "
        f"D_psi={count_parameters(decoder):,} | C_omega={count_parameters(cost_head):,}"
    )

    train_ds = ASTJepaDataset(args.data, split="train", limit=args.limit)
    val_ds = ASTJepaDataset(args.data, split="val", limit=args.limit)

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

    optimizer = torch.optim.AdamW(
        list(decoder.parameters()) + list(cost_head.parameters()),
        lr=args.lr,
        weight_decay=1e-2,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-5)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    best_val_loss = float("inf")
    history = []

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        tr = run_epoch(backbone, decoder, cost_head, train_loader, device, optimizer=optimizer)
        va = run_epoch(backbone, decoder, cost_head, val_loader, device, optimizer=None)
        scheduler.step()
        dt = time.time() - t0

        val_total = va["dec_loss"] + va["cost_loss"]
        print(
            f"Epoch {epoch:02d}/{args.epochs} ({dt:.1f}s) | "
            f"dec_loss(tr={tr['dec_loss']:.4f}, val={va['dec_loss']:.4f}) "
            f"tok_acc(tr={tr['dec_acc']:.3f}, val={va['dec_acc']:.3f}) | "
            f"cost_mae(tr={tr['cost_mae']:.3f}, val={va['cost_mae']:.3f})"
        )
        history.append({"epoch": epoch, "train": tr, "val": va})

        if val_total < best_val_loss:
            best_val_loss = val_total
            torch.save(
                {
                    "cfg": cfg.__dict__,
                    "decoder_state_dict": decoder.state_dict(),
                    "cost_head_state_dict": cost_head.state_dict(),
                    "epoch": epoch,
                    "val_metrics": va,
                    "history": history,
                },
                out_path,
            )

    # Load best and evaluate end-to-end type-masked semantic fidelity
    best_ckpt = torch.load(out_path, map_location=device, weights_only=False)
    decoder.load_state_dict(best_ckpt["decoder_state_dict"])
    fidelity = evaluate_decoder_fidelity(
        backbone, decoder, val_ds, device, num_samples=args.eval_samples, beam_size=4
    )
    print(f"[train_decoder] Val type-masked decoder fidelity: {json.dumps(fidelity, indent=2)}")
    out_path.with_suffix(".fidelity.json").write_text(json.dumps(fidelity, indent=2))


if __name__ == "__main__":
    main()
