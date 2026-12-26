"""Phase 3 (Stage 1, v3): Autonomous Dynamic Looped AST-JEPA backbone training on Milo-Core v3."""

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
    scheduler: torch.optim.lr_scheduler.LRScheduler | None = None,
    use_amp: bool = True,
    train_num_loops: int | None = None,
    eval_num_loops: int | None = None,
    log_every: int = 500,
    grad_accum: int = 1,
) -> Dict[str, float]:
    training = optimizer is not None
    model.train(training)
    grad_accum = max(1, int(grad_accum))

    batches = _make_length_bucketed_batches(ds, batch_size, training)
    total_batches = len(batches)
    amp_dtype = (
        torch.bfloat16
        if device.type == "cuda" and torch.cuda.is_bf16_supported()
        else torch.float16
    )

    sums: Dict[str, float] = {}
    loop_sum = 0.0
    steps = 0
    t_start = time.time()

    if training:
        optimizer.zero_grad(set_to_none=True)

    for b_idx, idx in enumerate(batches):
        B = len(idx)
        anchor = ds.anchor_tokens[idx].to(device=device, dtype=torch.long, non_blocking=True)
        equiv = ds.equiv_tokens[idx].to(device=device, dtype=torch.long, non_blocking=True)
        best = ds.best_tokens[idx].to(device=device, dtype=torch.long, non_blocking=True)
        neg = ds.neg_tokens[idx].to(device=device, dtype=torch.long, non_blocking=True)
        use_eq2 = ds.has_equiv2
        if use_eq2:
            equiv2 = ds.equiv2_tokens[idx].to(device=device, dtype=torch.long, non_blocking=True)

        num_p = ds.trace_num_probes[idx]
        p1 = (torch.rand(B) * num_p.float()).long().clamp(max=ds.max_probes - 1)
        p2 = (torch.rand(B) * num_p.float()).long().clamp(max=ds.max_probes - 1)
        t_in = torch.cat(
            [ds.trace_inputs[idx, p1], ds.trace_inputs[idx, p2]], dim=0
        ).to(device=device, dtype=torch.long, non_blocking=True)
        t_out_lo = torch.cat(
            [ds.trace_outputs_lo[idx, p1], ds.trace_outputs_lo[idx, p2]], dim=0
        ).to(device=device, dtype=torch.long, non_blocking=True)
        t_out_hi = torch.cat(
            [ds.trace_outputs_hi[idx, p1], ds.trace_outputs_hi[idx, p2]], dim=0
        ).to(device=device, dtype=torch.long, non_blocking=True)
        t_out_kind = torch.cat(
            [ds.trace_output_kind[idx], ds.trace_output_kind[idx]], dim=0
        ).to(device=device, dtype=torch.long, non_blocking=True)

        cat_list = [anchor, equiv, equiv2, best, neg] if use_eq2 else [anchor, equiv, best, neg]
        ast_cat = _trim_pad(torch.cat(cat_list, dim=0))
        L_trim = ast_cat.shape[1]
        t_depths = t_slots = None
        if (model.cfg.tree_pos or model.cfg.hier_pool) and ds.has_tree_pos:
            d_list = (
                [ds.anchor_depths[idx], ds.equiv_depths[idx], ds.equiv2_depths[idx], ds.best_depths[idx], ds.neg_depths[idx]]
                if use_eq2
                else [ds.anchor_depths[idx], ds.equiv_depths[idx], ds.best_depths[idx], ds.neg_depths[idx]]
            )
            s_list = (
                [ds.anchor_slots[idx], ds.equiv_slots[idx], ds.equiv2_slots[idx], ds.best_slots[idx], ds.neg_slots[idx]]
                if use_eq2
                else [ds.anchor_slots[idx], ds.equiv_slots[idx], ds.best_slots[idx], ds.neg_slots[idx]]
            )
            t_depths = torch.cat(d_list, dim=0)[:, :L_trim].to(device=device, dtype=torch.long, non_blocking=True)
            t_slots = torch.cat(s_list, dim=0)[:, :L_trim].to(device=device, dtype=torch.long, non_blocking=True)
        t_in = _trim_pad(t_in)

        with torch.set_grad_enabled(training):
            with torch.amp.autocast(
                device_type=device.type,
                dtype=amp_dtype,
                enabled=use_amp and device.type == "cuda",
            ):
                if training:
                    z_cat = model.encode(
                        ast_cat, num_loops=train_num_loops, tree_depths=t_depths, tree_slots=t_slots
                    )
                else:
                    z_cat = model.encode(
                        ast_cat,
                        num_loops=eval_num_loops,
                        dynamic_halt=(eval_num_loops is None),
                        tree_depths=t_depths,
                        tree_slots=t_slots,
                    )
                loop_sum += model.encoder.last_loops_run
                fp_delta_sq = model.encoder.last_delta_sq
                if use_eq2:
                    z_a, z_eq, z_eq2, z_best, z_neg = z_cat.split(B, dim=0)
                else:
                    z_a, z_eq, z_best, z_neg = z_cat.split(B, dim=0)
                    z_eq2 = None

                z_in = model.encode(t_in, num_loops=model.cfg.enc_min_loops)
                z_out = model.out_encoder(t_out_lo, t_out_hi, t_out_kind)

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
                    z_equiv2=z_eq2.float() if z_eq2 is not None else None,
                )
                if training and fp_delta_sq is not None:
                    metrics["fp_rms"] = model.encoder.last_delta_rms
                if training and model.encoder.last_shortcut_loss is not None:
                    # LoopFormer elastic-depth shortcut consistency (monotonic unrolling)
                    sc_loss = model.encoder.last_shortcut_loss
                    loss = loss + 0.15 * sc_loss
                    metrics["l_shortcut"] = sc_loss.item()
                if model.trace_encoder is not None:
                    # AC-JEPA cross-modal behavioral grounding: anchor both z_a and z_best
                    # to the permutation-invariant execution trace fingerprint z_trace!
                    z_in_pair = torch.stack(z_in.split(B, dim=0), dim=1)    # [B, 2, D]
                    z_out_pair = torch.stack(z_out.split(B, dim=0), dim=1)  # [B, 2, D]
                    z_trace = model.trace_encoder(z_in_pair, z_out_pair)
                    l_ac = 0.5 * (
                        model.trace_encoder.cross_modal_loss(z_a, z_trace)
                        + model.trace_encoder.cross_modal_loss(z_best, z_trace)
                    )
                    loss = loss + 0.25 * l_ac
                    metrics["l_ac_trace"] = float(l_ac.item())

            if training:
                (loss / grad_accum).backward()
                if ((b_idx + 1) % grad_accum == 0) or ((b_idx + 1) == total_batches):
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
                    if scheduler is not None:
                        scheduler.step()

        for k, v in metrics.items():
            sums[k] = sums.get(k, 0.0) + v
        steps += 1
        if training and log_every > 0 and steps % log_every == 0:
            dt = time.time() - t_start
            print(
                f"  step {steps:5d}/{total_batches} ({dt:.0f}s) | "
                f"loss={sums['loss']/steps:.3f} avg_T={loop_sum/steps:.1f} | "
                f"dist(eq={sums['dist_eq']/steps:.3f}, neg={sums['dist_neg']/steps:.3f}) "
                f"cos(eq={sums['cos_eq']/steps:.3f}, neg={sums['cos_neg']/steps:.3f}) "
                f"std={sums['z_std']/steps:.3f}",
                flush=True,
            )

    out = {k: v / max(steps, 1) for k, v in sums.items()}
    out["avg_loops"] = loop_sum / max(steps, 1)
    return out


def _atomic_torch_save(payload: dict, path: Path) -> None:
    tmp = path.with_name(path.name + ".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)


def _commit_modal_volume(on_epoch_end, modal_vol_name: str, epoch: int) -> None:
    if on_epoch_end is not None:
        on_epoch_end()
        print(f"[train_jepa_v3] Epoch {epoch:02d} committed via on_epoch_end callback.", flush=True)
    elif modal_vol_name:
        import modal

        modal.Volume.from_name(modal_vol_name).commit()
        print(f"[train_jepa_v3] Epoch {epoch:02d} committed to Modal volume '{modal_vol_name}'.", flush=True)


def main(argv: list[str] | None = None, on_epoch_end=None) -> None:
    parser = argparse.ArgumentParser(description="Train Milo-Core v3 Autonomous Dynamic Looped JEPA")
    parser.add_argument("--data", type=str, default="data/dataset_v3_2m.parquet")
    parser.add_argument("--out", type=str, default="checkpoints/v3/jepa_v3.pt")
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--grad-accum", type=int, default=1)
    parser.add_argument("--lr", type=float, default=1.2e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--d-model", type=int, default=384)
    parser.add_argument("--enc-layers", type=int, default=2)
    parser.add_argument("--enc-heads", type=int, default=8)
    parser.add_argument("--enc-ff", type=int, default=1536)
    parser.add_argument("--enc-min-loops", type=int, default=3)
    parser.add_argument("--enc-max-loops", type=int, default=6)
    parser.add_argument("--enc-bptt-loops", type=int, default=6)
    parser.add_argument("--curriculum-fixed-epochs", type=int, default=1)
    parser.add_argument("--halt-eps", type=float, default=0.08)
    parser.add_argument("--pred-loops", type=int, default=2)
    parser.add_argument("--tree-pos", action="store_true", default=False)
    parser.add_argument("--ac-jepa", action="store_true", default=False)
    parser.add_argument("--hier-pool", action="store_true", default=False)
    parser.add_argument("--vocab-version", type=int, default=4)
    parser.add_argument("--anneal-weights", action="store_true", default=False)
    parser.add_argument("--max-ast-len", type=int, default=84)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--val-limit", type=int, default=12000)
    parser.add_argument("--resume", action="store_true", default=False)
    parser.add_argument("--modal-vol", type=str, default="")
    args = parser.parse_args(argv)

    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"[train_jepa_v3] Loading dataset from {args.data} on {device}...", flush=True)
    train_ds = ASTJepaDataset(
        args.data,
        split="train",
        max_ast_len=args.max_ast_len,
        limit=args.limit,
        precompute_tree_pos=(args.tree_pos or args.hier_pool),
    )
    val_ds = ASTJepaDataset(
        args.data,
        split="val",
        max_ast_len=args.max_ast_len,
        limit=min(args.val_limit, args.limit) if args.limit else args.val_limit,
        precompute_tree_pos=(args.tree_pos or args.hier_pool),
    )
    print(
        f"[train_jepa] train={len(train_ds):,}, val={len(val_ds):,} "
        f"(v{args.vocab_version}, has_equiv2={train_ds.has_equiv2}, tree_pos={args.tree_pos}, "
        f"ac_jepa={args.ac_jepa}, hier_pool={args.hier_pool})",
        flush=True,
    )

    cfg = ModelConfig(
        d_model=args.d_model,
        enc_layers=args.enc_layers,
        enc_heads=args.enc_heads,
        enc_ff=args.enc_ff,
        enc_dynamic_loops=True,
        enc_min_loops=args.enc_min_loops,
        enc_max_loops=args.enc_max_loops,
        enc_bptt_loops=args.enc_bptt_loops,
        halt_eps=args.halt_eps,
        pred_loops=args.pred_loops,
        tree_pos=args.tree_pos,
        vocab_version=args.vocab_version,
        ac_jepa_trace=args.ac_jepa,
        hier_pool=args.hier_pool,
        max_seq_len=max(144, args.max_ast_len + 8),
    )
    model = ASTJepaBackbone(cfg).to(device)
    print(
        f"[train_jepa_v3] ASTJepaBackbone params: total={count_parameters(model):,} "
        f"(encoder={count_parameters(model.encoder):,}, {cfg.enc_layers} shared layers, "
        f"dynamic T~U({cfg.enc_min_loops},{cfg.enc_max_loops}) T-BPTT={cfg.enc_bptt_loops}, "
        f"predictor={count_parameters(model.predictor):,} x{cfg.pred_loops})",
        flush=True,
    )

    grad_accum = max(1, int(args.grad_accum))
    micro_batches_per_epoch = max(1, len(train_ds) // args.batch_size)
    steps_per_epoch = max(1, (micro_batches_per_epoch + grad_accum - 1) // grad_accum)
    total_steps = steps_per_epoch * args.epochs
    warmup_steps = max(100, int(0.05 * total_steps))

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return (step + 1) / float(warmup_steps)
        progress = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    weights = LossWeights()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    latest_path = out_path.with_suffix(".latest.pt")
    hist_path = out_path.with_suffix(".history.json")
    best_val_score = float("-inf")
    history: list[dict] = []
    start_epoch = 1

    if args.resume:
        if latest_path.exists():
            resume_ckpt = torch.load(latest_path, map_location=device, weights_only=False)
            model.load_state_dict(resume_ckpt["state_dict"])
            if "optimizer_state_dict" in resume_ckpt:
                optimizer.load_state_dict(resume_ckpt["optimizer_state_dict"])
            if "scheduler_state_dict" in resume_ckpt:
                scheduler.load_state_dict(resume_ckpt["scheduler_state_dict"])
            best_val_score = float(resume_ckpt.get("best_val_score", float("-inf")))
            history = list(resume_ckpt.get("history", []))
            start_epoch = int(resume_ckpt["epoch"]) + 1
            print(
                f"[train_jepa_v3] Resuming from {latest_path} "
                f"(completed epoch {resume_ckpt['epoch']}/{args.epochs}, best_score={best_val_score:+.3f})",
                flush=True,
            )
        elif out_path.exists():
            done_ckpt = torch.load(out_path, map_location=device, weights_only=False)
            done_ep = int(done_ckpt.get("epoch", 0))
            if done_ep >= args.epochs:
                print(
                    f"[train_jepa_v3] Found completed checkpoint {out_path} (epoch {done_ep}/{args.epochs}); skipping.",
                    flush=True,
                )
                return

    if start_epoch > args.epochs:
        print(
            f"[train_jepa_v3] Already completed {args.epochs} epochs (best_score={best_val_score:+.3f}); skipping.",
            flush=True,
        )
        return

    if start_epoch > 1:
        torch.manual_seed(args.seed + start_epoch - 1)

    for epoch in range(start_epoch, args.epochs + 1):
        t0 = time.time()
        fixed_t = args.enc_min_loops if epoch <= args.curriculum_fixed_epochs else None
        if args.anneal_weights:
            frac = (epoch - 1) / max(args.epochs - 1, 1)
            epoch_weights = LossWeights(
                lam_equiv=1.0 + 0.8 * frac,
                lam_exec=1.0,
                lam_cliff=2.0 - 0.8 * frac,
                lam_reg=1.0,
            )
        else:
            epoch_weights = weights
        tr = run_epoch(
            model, train_ds, args.batch_size, epoch_weights, device,
            optimizer=optimizer, scheduler=scheduler, train_num_loops=fixed_t,
            grad_accum=grad_accum,
        )
        va = run_epoch(
            model, val_ds, args.batch_size, weights, device,
            optimizer=None, eval_num_loops=cfg.enc_loops,
        )
        va_halt = run_epoch(
            model, val_ds, args.batch_size, weights, device,
            optimizer=None, eval_num_loops=None,
        )
        dt = time.time() - t0

        margin = va["dist_neg"] - va["dist_eq"]
        cos_gap = va["cos_eq"] - va["cos_neg"]
        score = cos_gap + 0.5 * margin
        print(
            f"Epoch {epoch:02d}/{args.epochs} ({dt:.1f}s) | "
            f"tr={tr['loss']:.3f} val(T={cfg.enc_loops})={va['loss']:.3f} "
            f"val(halt={va_halt['avg_loops']:.1f})={va_halt['loss']:.3f} | "
            f"dist(eq={va['dist_eq']:.3f}, best={va['dist_best']:.3f}, neg={va['dist_neg']:.3f}, gap={margin:+.3f}) | "
            f"cos(eq={va['cos_eq']:.3f}, neg={va['cos_neg']:.3f}, gap={cos_gap:+.3f}) | "
            f"std={va['z_std']:.3f} (halt_std={va_halt['z_std']:.3f})",
            flush=True,
        )

        # Collapse kill-switch: never burn cloud GPU budget on a collapsed representation
        if len(train_ds) >= 5_000 and (va["z_std"] < 0.30 or va_halt["z_std"] < 0.30):
            raise RuntimeError(
                f"Collapse detected at epoch {epoch}: std={va['z_std']:.3f}, halt_std={va_halt['z_std']:.3f}"
            )
        if epoch >= 2 and len(train_ds) >= 100_000 and cos_gap < 0.0:
            raise RuntimeError(
                f"Negative separation at epoch {epoch} on large dataset: cos_gap={cos_gap:+.3f}"
            )

        rec = {
            "epoch": epoch,
            "train": tr,
            "val": va,
            "val_halt": va_halt,
            "margin": margin,
            "cos_gap": cos_gap,
        }
        history.append(rec)

        if score > best_val_score:
            best_val_score = score
            _atomic_torch_save(
                {
                    "cfg": cfg.__dict__,
                    "state_dict": model.state_dict(),
                    "epoch": epoch,
                    "val_metrics": va,
                    "val_halt_metrics": va_halt,
                    "history": history,
                },
                out_path,
            )

        _atomic_torch_save(
            {
                "cfg": cfg.__dict__,
                "state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "epoch": epoch,
                "best_val_score": best_val_score,
                "val_metrics": va,
                "val_halt_metrics": va_halt,
                "history": history,
            },
            latest_path,
        )
        hist_path.write_text(json.dumps(history, indent=2))
        _commit_modal_volume(on_epoch_end, args.modal_vol, epoch)

        if device.type == "cuda":
            torch.cuda.empty_cache()

    print(f"[train_jepa_v3] Saved best checkpoint (score={best_val_score:+.3f}) to {out_path}", flush=True)


if __name__ == "__main__":
    main()
