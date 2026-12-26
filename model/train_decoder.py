"""Phase 3 (Stage 2, v3): Freeze Dynamic E_theta and train 3-Axis Cost-Conditioned KV-Cached Decoder + CostHead."""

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
    ASTDecoder,
    ASTJepaBackbone,
    CostHead,
    EquivEnergyHead,
    LatentFlowHead,
    ModelConfig,
    count_parameters,
)
from model.dataset import ASTJepaDataset
from model.decoding import type_masked_beam_search
from model.train_aux_heads import compute_aux_losses
from model.verifier_client import VerifierClient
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


def _decode_ce_loss(
    decoder: ASTDecoder,
    z: torch.Tensor,
    type_tokens: torch.Tensor,
    target_tokens: torch.Tensor,
    target_cost: torch.Tensor | None = None,
) -> tuple[torch.Tensor, float]:
    dec_in = target_tokens[:, :-1]
    dec_tgt = target_tokens[:, 1:]
    logits = decoder(z, type_tokens, dec_in, target_cost=target_cost)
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
    ds: ASTJepaDataset,
    batch_size: int,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
    scheduler: torch.optim.lr_scheduler.LRScheduler | None = None,
    use_amp: bool = True,
    enc_loops: int | None = None,
    log_every: int = 500,
    energy_head: EquivEnergyHead | None = None,
    flow_head: LatentFlowHead | None = None,
) -> Dict[str, float]:
    training = optimizer is not None
    backbone.eval()
    decoder.train(training)
    cost_head.train(training)
    if energy_head is not None:
        energy_head.train(training)
    if flow_head is not None:
        flow_head.train(training)

    batches = _make_length_bucketed_batches(ds, batch_size, training)
    total_batches = len(batches)
    sums = {
        "dec_loss": 0.0,
        "dec_acc": 0.0,
        "best_acc": 0.0,
        "cost_loss": 0.0,
        "time_mae": 0.0,
        "space_mae": 0.0,
        "dup_mae": 0.0,
    }
    steps = 0
    t_start = time.time()
    amp_dtype = (
        torch.bfloat16
        if device.type == "cuda" and torch.cuda.is_bf16_supported()
        else torch.float16
    )

    for idx in batches:
        B = len(idx)
        type_toks = ds.type_tokens[idx].to(device=device, dtype=torch.long, non_blocking=True)
        anchor = ds.anchor_tokens[idx].to(device=device, dtype=torch.long, non_blocking=True)
        equiv = ds.equiv_tokens[idx].to(device=device, dtype=torch.long, non_blocking=True)
        best = ds.best_tokens[idx].to(device=device, dtype=torch.long, non_blocking=True)
        neg = ds.neg_tokens[idx].to(device=device, dtype=torch.long, non_blocking=True)

        c_a = torch.stack(
            [
                torch.log1p(ds.anchor_steps[idx].to(device, non_blocking=True)),
                torch.log1p(ds.anchor_peak_nodes[idx].to(device, non_blocking=True)),
                torch.log1p(ds.anchor_dup_count[idx].to(device, non_blocking=True)),
            ],
            dim=-1,
        )
        c_e = torch.stack(
            [
                torch.log1p(ds.equiv_steps[idx].to(device, non_blocking=True)),
                torch.log1p(ds.equiv_peak_nodes[idx].to(device, non_blocking=True)),
                torch.log1p(ds.equiv_dup_count[idx].to(device, non_blocking=True)),
            ],
            dim=-1,
        )
        c_b = torch.stack(
            [
                torch.log1p(ds.best_steps[idx].to(device, non_blocking=True)),
                torch.log1p(ds.best_peak_nodes[idx].to(device, non_blocking=True)),
                torch.log1p(ds.best_dup_count[idx].to(device, non_blocking=True)),
            ],
            dim=-1,
        )
        c_n = torch.stack(
            [
                torch.log1p(ds.neg_steps[idx].to(device, non_blocking=True)),
                torch.log1p(ds.neg_peak_nodes[idx].to(device, non_blocking=True)),
                torch.log1p(ds.neg_dup_count[idx].to(device, non_blocking=True)),
            ],
            dim=-1,
        )

        ast_cat = _trim_pad(torch.cat([anchor, equiv, best, neg], dim=0))
        L_trim = ast_cat.shape[1]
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
                device_type=device.type, dtype=amp_dtype, enabled=use_amp and device.type == "cuda"
            ):
                z_all = backbone.encode(
                    ast_cat,
                    num_loops=enc_loops,
                    dynamic_halt=(enc_loops is None),
                    tree_depths=t_depths,
                    tree_slots=t_slots,
                ).float()
        z_a, z_eq, z_best, z_neg = z_all.split(B, dim=0)

        if training:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(training):
            with torch.amp.autocast(
                device_type=device.type, dtype=amp_dtype, enabled=use_amp and device.type == "cuda"
            ):
                # Cross-basin 3-axis cost-conditioned supervision:
                #   1. (z_anchor, c_best) -> best  (direct semantic superoptimization jump!)
                #   2. (z_best,   c_best) -> best  (canonical low-cost reconstruction)
                #   3. (z_anchor, c_e)    -> equiv (equivalence basin coverage)
                #   4. (z_anchor, c_a)    -> anchor
                loss_opt, acc_opt = _decode_ce_loss(
                    decoder,
                    torch.cat([z_a, z_best], dim=0),
                    torch.cat([type_toks, type_toks], dim=0),
                    _trim_pad(torch.cat([best, best], dim=0)),
                    target_cost=torch.cat([c_b, c_b], dim=0),
                )
                loss_aux, acc_aux = _decode_ce_loss(
                    decoder,
                    torch.cat([z_a, z_a], dim=0),
                    torch.cat([type_toks, type_toks], dim=0),
                    _trim_pad(torch.cat([equiv, anchor], dim=0)),
                    target_cost=torch.cat([c_e, c_a], dim=0),
                )
                dec_loss = 0.65 * loss_opt + 0.35 * loss_aux
                dec_acc = 0.5 * (acc_opt + acc_aux)
                best_acc = acc_opt

                c_tgt = torch.cat([c_a, c_e, c_b, c_n], dim=0)
                c_pred = cost_head(z_all)
                cost_loss = F.smooth_l1_loss(c_pred, c_tgt)
                time_mae = (c_pred[:, 0] - c_tgt[:, 0]).abs().mean().item()
                space_mae = (c_pred[:, 1] - c_tgt[:, 1]).abs().mean().item()
                dup_mae = (c_pred[:, 2] - c_tgt[:, 2]).abs().mean().item()

                total = dec_loss + cost_loss
                if energy_head is not None and flow_head is not None:
                    aux_loss, _aux_m = compute_aux_losses(
                        energy_head, flow_head, z_a, z_eq, z_best, z_neg, c_b
                    )
                    total = total + 0.5 * aux_loss

            if training:
                total.backward()
                all_params = list(decoder.parameters()) + list(cost_head.parameters())
                if energy_head is not None:
                    all_params += list(energy_head.parameters())
                if flow_head is not None:
                    all_params += list(flow_head.parameters())
                torch.nn.utils.clip_grad_norm_(all_params, 1.0)
                optimizer.step()
                if scheduler is not None:
                    scheduler.step()

        sums["dec_loss"] += dec_loss.item()
        sums["dec_acc"] += dec_acc
        sums["best_acc"] += best_acc
        sums["cost_loss"] += cost_loss.item()
        sums["time_mae"] += time_mae
        sums["space_mae"] += space_mae
        sums["dup_mae"] += dup_mae
        steps += 1
        if training and log_every > 0 and steps % log_every == 0:
            dt = time.time() - t_start
            print(
                f"  step {steps:5d}/{total_batches} ({dt:.0f}s) | "
                f"dec={sums['dec_loss']/steps:.4f} best_acc={sums['best_acc']/steps:.3f} | "
                f"mae(time={sums['time_mae']/steps:.3f}, space={sums['space_mae']/steps:.3f}, dup={sums['dup_mae']/steps:.3f})",
                flush=True,
            )

    return {k: v / max(steps, 1) for k, v in sums.items()}


@torch.no_grad()
def evaluate_decoder_fidelity(
    backbone: ASTJepaBackbone,
    decoder: ASTDecoder,
    cost_head: CostHead,
    dataset: ASTJepaDataset,
    device: torch.device,
    num_samples: int = 100,
    beam_size: int = 4,
) -> Dict[str, float]:
    """Measure semantic equivalence and immediate step-reduction rate using feasible predicted cost."""
    backbone.eval()
    decoder.eval()
    cost_head.eval()
    n = min(num_samples, len(dataset))
    sem_equiv_top1 = 0
    sem_equiv_topk = 0
    strictly_improved_topk = 0
    valid_decoded = 0

    with VerifierClient() as verifier:
        for i in range(n):
            a_toks = dataset.anchor_tokens[i : i + 1].to(device=device, dtype=torch.long)
            z = backbone.encode(a_toks)[0]
            c_pred = cost_head(z.unsqueeze(0))[0]
            target_cost = (
                max(0.0, float(c_pred[0].item()) - 0.5),
                max(0.0, float(c_pred[1].item()) - 0.3),
                max(0.0, float(c_pred[2].item()) - 0.3),
            )
            orig_raw = dataset.anchor_tokens_raw[i]
            type_raw = dataset.type_tokens_raw[i]

            cands = type_masked_beam_search(
                decoder,
                z,
                type_raw,
                beam_size=beam_size,
                max_expr_depth=7,
                target_cost=target_cost,
            )
            if not cands:
                continue
            valid_decoded += 1

            found_equiv = False
            found_imp = False
            for idx, (cand_toks, _) in enumerate(cands):
                r = verifier.verify(orig_raw, cand_toks, probes=16, smt_prove=False)
                if r.get("fuzz_equiv"):
                    if idx == 0:
                        sem_equiv_top1 += 1
                    found_equiv = True
                    if r["cand_steps"] < r["orig_steps"]:
                        found_imp = True
                        break
            if found_equiv:
                sem_equiv_topk += 1
            if found_imp:
                strictly_improved_topk += 1

    return {
        "evaluated": n,
        "valid_rate": valid_decoded / max(n, 1),
        "sem_equiv_top1": sem_equiv_top1 / max(n, 1),
        "sem_equiv_topk": sem_equiv_topk / max(n, 1),
        "strictly_improved_topk": strictly_improved_topk / max(n, 1),
    }


def _atomic_torch_save(payload: dict, path: Path) -> None:
    tmp = path.with_name(path.name + ".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)


def _commit_modal_volume(on_epoch_end, modal_vol_name: str, epoch: int) -> None:
    if on_epoch_end is not None:
        on_epoch_end()
        print(f"[train_decoder_v3] Epoch {epoch:02d} committed via on_epoch_end callback.", flush=True)
    elif modal_vol_name:
        import modal

        modal.Volume.from_name(modal_vol_name).commit()
        print(f"[train_decoder_v3] Epoch {epoch:02d} committed to Modal volume '{modal_vol_name}'.", flush=True)


def main(argv: list[str] | None = None, on_epoch_end=None) -> None:
    parser = argparse.ArgumentParser(description="Train Milo-Core v3 3-Axis Decoder & CostHead")
    parser.add_argument("--data", type=str, default="data/dataset_v3_2m.parquet")
    parser.add_argument("--jepa-ckpt", type=str, default="checkpoints/v3/jepa_v3.pt")
    parser.add_argument("--out", type=str, default="checkpoints/v3/decoder_v3.pt")
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=1.5e-3)
    parser.add_argument("--dec-d-model", type=int, default=256)
    parser.add_argument("--dec-layers", type=int, default=2)
    parser.add_argument("--dec-ff", type=int, default=768)
    parser.add_argument("--enc-loops", type=int, default=None)
    parser.add_argument("--eval-samples", type=int, default=0)
    parser.add_argument("--max-ast-len", type=int, default=84)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--use-clif-costs", action="store_true", default=False)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--val-limit", type=int, default=12000)
    parser.add_argument("--resume", action="store_true", default=False)
    parser.add_argument("--modal-vol", type=str, default="")
    args = parser.parse_args(argv)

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

    dec_cfg = ModelConfig(**cfg.__dict__)
    dec_cfg.dec_d_model = args.dec_d_model
    dec_cfg.dec_layers = args.dec_layers
    dec_cfg.dec_ff = args.dec_ff
    dec_cfg.cost_conditioned = True
    dec_cfg.cost_dims = 3
    dec_cfg.max_seq_len = max(dec_cfg.max_seq_len, args.max_ast_len + 8)

    decoder = ASTDecoder(dec_cfg).to(device)
    cost_head = CostHead(dec_cfg.d_model, hidden=dec_cfg.d_model, cost_dims=3).to(device)
    energy_head = EquivEnergyHead(dec_cfg.d_model, hidden=dec_cfg.d_model).to(device)
    flow_head = LatentFlowHead(dec_cfg.d_model, hidden=dec_cfg.d_model * 2, cost_dims=3).to(device)
    print(
        f"[train_decoder_v3] Frozen Dynamic E_theta | "
        f"D_psi={count_parameters(decoder):,} (3-axis cost_cond) | "
        f"C_omega={count_parameters(cost_head):,} | "
        f"E_equiv={count_parameters(energy_head):,} | "
        f"Flow={count_parameters(flow_head):,}",
        flush=True,
    )

    need_tree = bool(cfg.tree_pos or cfg.hier_pool)
    train_ds = ASTJepaDataset(
        args.data,
        split="train",
        max_ast_len=args.max_ast_len,
        limit=args.limit,
        precompute_tree_pos=need_tree,
        use_clif_costs=args.use_clif_costs,
    )
    val_ds = ASTJepaDataset(
        args.data,
        split="val",
        max_ast_len=args.max_ast_len,
        limit=min(args.val_limit, args.limit) if args.limit else args.val_limit,
        keep_raw=(args.eval_samples > 0),
        precompute_tree_pos=need_tree,
        use_clif_costs=args.use_clif_costs,
    )
    print(f"[train_decoder_v3] train={len(train_ds):,}, val={len(val_ds):,}, use_clif_costs={train_ds.has_clif_costs}", flush=True)

    steps_per_epoch = max(1, len(train_ds) // args.batch_size)
    total_steps = steps_per_epoch * args.epochs
    warmup_steps = max(100, int(0.05 * total_steps))

    optimizer = torch.optim.AdamW(
        list(decoder.parameters())
        + list(cost_head.parameters())
        + list(energy_head.parameters())
        + list(flow_head.parameters()),
        lr=args.lr,
        weight_decay=1e-2,
    )

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return (step + 1) / float(warmup_steps)
        progress = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    latest_path = out_path.with_suffix(".latest.pt")
    hist_path = out_path.with_suffix(".history.json")
    best_val_loss = float("inf")
    history: list[dict] = []
    start_epoch = 1

    if args.resume:
        if latest_path.exists():
            resume_ckpt = torch.load(latest_path, map_location=device, weights_only=False)
            decoder.load_state_dict(resume_ckpt["decoder_state_dict"])
            cost_head.load_state_dict(resume_ckpt["cost_head_state_dict"])
            if "energy_head_state_dict" in resume_ckpt:
                energy_head.load_state_dict(resume_ckpt["energy_head_state_dict"])
            if "flow_head_state_dict" in resume_ckpt:
                flow_head.load_state_dict(resume_ckpt["flow_head_state_dict"])
            if "optimizer_state_dict" in resume_ckpt:
                optimizer.load_state_dict(resume_ckpt["optimizer_state_dict"])
            if "scheduler_state_dict" in resume_ckpt:
                scheduler.load_state_dict(resume_ckpt["scheduler_state_dict"])
            best_val_loss = float(resume_ckpt.get("best_val_loss", float("inf")))
            history = list(resume_ckpt.get("history", []))
            start_epoch = int(resume_ckpt["epoch"]) + 1
            print(
                f"[train_decoder_v3] Resuming from {latest_path} "
                f"(completed epoch {resume_ckpt['epoch']}/{args.epochs}, best_val_loss={best_val_loss:.4f})",
                flush=True,
            )
        elif out_path.exists():
            done_ckpt = torch.load(out_path, map_location=device, weights_only=False)
            done_ep = int(done_ckpt.get("epoch", 0))
            if done_ep >= args.epochs:
                print(
                    f"[train_decoder_v3] Found completed checkpoint {out_path} (epoch {done_ep}/{args.epochs}); skipping.",
                    flush=True,
                )
                return

    if start_epoch > args.epochs:
        print(
            f"[train_decoder_v3] Already completed {args.epochs} epochs (best_val_loss={best_val_loss:.4f}); skipping.",
            flush=True,
        )
        return

    if start_epoch > 1:
        torch.manual_seed(args.seed + start_epoch - 1)

    for epoch in range(start_epoch, args.epochs + 1):
        t0 = time.time()
        tr = run_epoch(
            backbone, decoder, cost_head, train_ds, args.batch_size, device,
            optimizer=optimizer, scheduler=scheduler, enc_loops=args.enc_loops,
            energy_head=energy_head, flow_head=flow_head,
        )
        va = run_epoch(
            backbone, decoder, cost_head, val_ds, args.batch_size, device,
            optimizer=None, enc_loops=args.enc_loops,
            energy_head=energy_head, flow_head=flow_head,
        )
        dt = time.time() - t0

        val_total = va["dec_loss"] + va["cost_loss"]
        print(
            f"Epoch {epoch:02d}/{args.epochs} ({dt:.1f}s) | "
            f"dec(tr={tr['dec_loss']:.4f}, val={va['dec_loss']:.4f}) "
            f"best_acc(tr={tr['best_acc']:.3f}, val={va['best_acc']:.3f}) | "
            f"mae(time={va['time_mae']:.3f}, space={va['space_mae']:.3f}, dup={va['dup_mae']:.3f})",
            flush=True,
        )
        history.append({"epoch": epoch, "train": tr, "val": va})

        if val_total < best_val_loss:
            best_val_loss = val_total
            _atomic_torch_save(
                {
                    "cfg": dec_cfg.__dict__,
                    "decoder_state_dict": decoder.state_dict(),
                    "cost_head_state_dict": cost_head.state_dict(),
                    "energy_head_state_dict": energy_head.state_dict(),
                    "flow_head_state_dict": flow_head.state_dict(),
                    "epoch": epoch,
                    "val_metrics": va,
                    "history": history,
                },
                out_path,
            )

        _atomic_torch_save(
            {
                "cfg": dec_cfg.__dict__,
                "decoder_state_dict": decoder.state_dict(),
                "cost_head_state_dict": cost_head.state_dict(),
                "energy_head_state_dict": energy_head.state_dict(),
                "flow_head_state_dict": flow_head.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "epoch": epoch,
                "best_val_loss": best_val_loss,
                "val_metrics": va,
                "history": history,
            },
            latest_path,
        )
        hist_path.write_text(json.dumps(history, indent=2))
        _commit_modal_volume(on_epoch_end, args.modal_vol, epoch)

        if device.type == "cuda":
            torch.cuda.empty_cache()

    if args.eval_samples > 0:
        best_ckpt = torch.load(out_path, map_location=device, weights_only=False)
        decoder.load_state_dict(best_ckpt["decoder_state_dict"])
        cost_head.load_state_dict(best_ckpt["cost_head_state_dict"])
        fidelity = evaluate_decoder_fidelity(
            backbone, decoder, cost_head, val_ds, device,
            num_samples=args.eval_samples, beam_size=4,
        )
        print(f"[train_decoder_v3] Val type-masked decoder fidelity: {json.dumps(fidelity, indent=2)}", flush=True)
        out_path.with_suffix(".fidelity.json").write_text(json.dumps(fidelity, indent=2))


if __name__ == "__main__":
    main()
