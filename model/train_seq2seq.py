"""Matched ~10M-parameter autoregressive Seq2Seq Transformer baseline (`anchor -> best`).

Scientific control experiment for paper-grade evaluation: trained on the EXACT same dataset
and evaluated with the EXACT same `TypeMaskDecoder` + 64-bit Z3 verifier as `isonet-jepa`,
isolating the exact value added by JEPA's continuous semantic basin, dynamic loops, and
multi-axis latent-space search.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from model.architecture import FastDecoderBlock, FastEncoderBlock, count_parameters
from model.dataset import ASTJepaDataset
from model.vocab import ID_BOS, ID_EOS, ID_PAD, TypeMaskDecoder, VOCAB_SIZE, parse_type_tokens


@dataclass
class Seq2SeqConfig:
    vocab_size: int = VOCAB_SIZE
    d_model: int = 384
    enc_layers: int = 4
    dec_layers: int = 4
    nhead: int = 8
    d_ff: int = 1280
    dropout: float = 0.05
    max_seq_len: int = 144


class Seq2SeqOptimizer(nn.Module):
    """Standard encoder-decoder Transformer (~10M params) directly mapping `anchor -> best`."""

    def __init__(self, cfg: Seq2SeqConfig):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model, padding_idx=ID_PAD)
        self.pos_emb = nn.Embedding(cfg.max_seq_len, cfg.d_model)
        self.drop = nn.Dropout(cfg.dropout)

        self.enc_layers = nn.ModuleList(
            [FastEncoderBlock(cfg.d_model, cfg.nhead, cfg.d_ff, cfg.dropout) for _ in range(cfg.enc_layers)]
        )
        self.enc_norm = nn.LayerNorm(cfg.d_model)

        self.dec_layers = nn.ModuleList(
            [FastDecoderBlock(cfg.d_model, cfg.nhead, cfg.d_ff, cfg.dropout) for _ in range(cfg.dec_layers)]
        )
        self.dec_norm = nn.LayerNorm(cfg.d_model)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size)

    def encode(self, src_tokens: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        B, L = src_tokens.shape
        pos = torch.arange(L, device=src_tokens.device).clamp(max=self.cfg.max_seq_len - 1).unsqueeze(0)
        x = self.drop(self.tok_emb(src_tokens) + self.pos_emb(pos))
        pad_mask = src_tokens == ID_PAD
        attn_mask = torch.zeros((B, 1, 1, L), dtype=x.dtype, device=src_tokens.device)
        attn_mask.masked_fill_(pad_mask.unsqueeze(1).unsqueeze(2), float("-inf"))
        for layer in self.enc_layers:
            x = layer(x, attn_mask)
        return self.enc_norm(x), attn_mask

    def forward(self, src_tokens: torch.Tensor, dec_input_tokens: torch.Tensor) -> torch.Tensor:
        mem, mem_mask = self.encode(src_tokens)
        L = dec_input_tokens.shape[1]
        pos = torch.arange(L, device=dec_input_tokens.device).clamp(max=self.cfg.max_seq_len - 1).unsqueeze(0)
        y = self.drop(self.tok_emb(dec_input_tokens) + self.pos_emb(pos))
        for layer in self.dec_layers:
            y = layer(y, mem, mem_mask)
        return self.lm_head(self.dec_norm(y))

    @torch.no_grad()
    def type_masked_beam_search(
        self,
        src_tokens: torch.Tensor,  # [1, L_src]
        type_tokens_raw: List[int],
        beam_size: int = 8,
        max_steps: int = 84,
        max_expr_depth: int = 7,
    ) -> List[Tuple[List[int], float]]:
        device = src_tokens.device
        mem, mem_mask = self.encode(src_tokens)
        cross_kv = [layer.project_cross_kv(mem) for layer in self.dec_layers]

        target_type = parse_type_tokens(type_tokens_raw)
        beams = [(0.0, ID_BOS, TypeMaskDecoder(target_type, max_expr_depth=max_expr_depth, max_type_depth=1))]
        self_cache: Optional[List[Tuple[torch.Tensor, torch.Tensor]]] = None
        completed: Dict[Tuple[int, ...], float] = {}

        for step in range(max_steps + 1):
            if not beams:
                break
            B = len(beams)
            step_toks = torch.tensor([b[1] for b in beams], dtype=torch.long, device=device)
            pos_idx = min(step, self.cfg.max_seq_len - 1)
            x = self.tok_emb(step_toks).unsqueeze(1) + self.pos_emb.weight[pos_idx].view(1, 1, -1)

            next_cache = []
            for idx, layer in enumerate(self.dec_layers):
                ck = cross_kv[idx][0].expand(B, -1, -1, -1)
                cv = cross_kv[idx][1].expand(B, -1, -1, -1)
                sk = self_cache[idx][0] if self_cache is not None else None
                sv = self_cache[idx][1] if self_cache is not None else None
                x, k_full, v_full = layer.forward_step_kv(x, sk, sv, ck, cv, mem_mask.expand(B, -1, -1, -1))
                next_cache.append((k_full, v_full))
            logits = self.lm_head(self.dec_norm(x)).squeeze(1)

            mask_t = torch.tensor([b[2].valid_mask() for b in beams], dtype=torch.bool, device=device)
            log_probs = F.log_softmax(logits.masked_fill(~mask_t, float("-inf")), dim=-1)
            top_vals, top_ids = torch.topk(log_probs, k=min(beam_size, logits.shape[-1]), dim=-1)

            cands = []
            for slot_idx, (sc, _lt, masker) in enumerate(beams):
                for val, tid in zip(top_vals[slot_idx].tolist(), top_ids[slot_idx].tolist()):
                    if val == float("-inf"):
                        continue
                    nsc = sc + val
                    if tid == ID_EOS:
                        key = tuple(masker.tokens)
                        if key not in completed or nsc > completed[key]:
                            completed[key] = nsc
                    else:
                        nm = masker.clone()
                        nm.step(tid)
                        cands.append((nsc, slot_idx, tid, nm))
            cands.sort(key=lambda c: c[0], reverse=True)
            top = cands[:beam_size]
            if not top:
                break
            p_idx = torch.tensor([c[1] for c in top], dtype=torch.long, device=device)
            self_cache = [(k[p_idx], v[p_idx]) for k, v in next_cache]
            beams = [(c[0], c[2], c[3]) for c in top]

        out = [(list(k), v) for k, v in completed.items()]
        out.sort(key=lambda kv: kv[1], reverse=True)
        return out


def _trim_pad(tokens: torch.Tensor) -> torch.Tensor:
    non_pad = (tokens != ID_PAD).any(dim=0)
    if not non_pad.any():
        return tokens[:, :2]
    last_col = int(non_pad.nonzero(as_tuple=False)[-1].item()) + 1
    return tokens[:, : max(last_col, 2)]


def run_epoch(
    model: Seq2SeqOptimizer,
    ds: ASTJepaDataset,
    batch_size: int,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
    scheduler: torch.optim.lr_scheduler.LRScheduler | None = None,
) -> Dict[str, float]:
    training = optimizer is not None
    model.train(training)
    n = len(ds)
    lengths = (ds.anchor_tokens != ID_PAD).sum(dim=1).float()
    order = torch.argsort(lengths + (torch.rand(n) * 10.0 if training else 0.0))
    batches = [order[s : s + batch_size] for s in range(0, n, batch_size)]
    if training:
        batches = [b for b in batches if len(b) == batch_size]
        batches = [batches[i] for i in torch.randperm(len(batches)).tolist()]

    amp_dtype = torch.bfloat16 if device.type == "cuda" and torch.cuda.is_bf16_supported() else torch.float16
    loss_sum = acc_sum = 0.0
    steps = 0

    for idx in batches:
        src = _trim_pad(ds.anchor_tokens[idx].to(device=device, dtype=torch.long, non_blocking=True))
        tgt = _trim_pad(ds.best_tokens[idx].to(device=device, dtype=torch.long, non_blocking=True))
        if training:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(training):
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
                logits = model(src, tgt[:, :-1])
                dec_tgt = tgt[:, 1:]
                loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), dec_tgt.reshape(-1), ignore_index=ID_PAD)
            if training:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                if scheduler is not None:
                    scheduler.step()
        with torch.no_grad():
            mask = dec_tgt != ID_PAD
            acc = (logits.argmax(dim=-1)[mask] == dec_tgt[mask]).float().mean().item()
        loss_sum += loss.item()
        acc_sum += acc
        steps += 1

    return {"loss": loss_sum / max(steps, 1), "acc": acc_sum / max(steps, 1)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Train matched ~10M Seq2Seq baseline (anchor -> best)")
    parser.add_argument("--data", type=str, default="data/dataset_v3_2m.parquet")
    parser.add_argument("--out", type=str, default="checkpoints/v4/seq2seq_10m.pt")
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=1.0e-3)
    parser.add_argument("--d-model", type=int, default=384)
    parser.add_argument("--enc-layers", type=int, default=4)
    parser.add_argument("--dec-layers", type=int, default=4)
    parser.add_argument("--d-ff", type=int, default=1280)
    parser.add_argument("--max-ast-len", type=int, default=116)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--val-limit", type=int, default=12000)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = Seq2SeqConfig(
        d_model=args.d_model,
        enc_layers=args.enc_layers,
        dec_layers=args.dec_layers,
        d_ff=args.d_ff,
        max_seq_len=max(144, args.max_ast_len + 8),
    )
    model = Seq2SeqOptimizer(cfg).to(device)
    print(f"[train_seq2seq] Seq2SeqOptimizer params: {count_parameters(model):,}", flush=True)

    train_ds = ASTJepaDataset(args.data, split="train", max_ast_len=args.max_ast_len, limit=args.limit)
    val_ds = ASTJepaDataset(
        args.data,
        split="val",
        max_ast_len=args.max_ast_len,
        limit=min(args.val_limit, args.limit) if args.limit else args.val_limit,
    )

    steps_per_ep = max(1, len(train_ds) // args.batch_size)
    total_steps = steps_per_ep * args.epochs
    warmup = max(100, int(0.05 * total_steps))
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)

    def lr_lambda(step: int) -> float:
        if step < warmup:
            return (step + 1) / float(warmup)
        p = (step - warmup) / max(total_steps - warmup, 1)
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * p))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    best_val = float("inf")
    hist = []

    for ep in range(1, args.epochs + 1):
        t0 = time.time()
        tr = run_epoch(model, train_ds, args.batch_size, device, optimizer=opt, scheduler=sched)
        va = run_epoch(model, val_ds, args.batch_size, device)
        print(
            f"Epoch {ep:02d}/{args.epochs} ({time.time()-t0:.1f}s) | "
            f"loss(tr={tr['loss']:.4f}, val={va['loss']:.4f}) acc(tr={tr['acc']:.3f}, val={va['acc']:.3f})",
            flush=True,
        )
        hist.append({"epoch": ep, "train": tr, "val": va})
        if va["loss"] < best_val:
            best_val = va["loss"]
            torch.save({"cfg": cfg.__dict__, "state_dict": model.state_dict(), "val": va, "history": hist}, out_path)


if __name__ == "__main__":
    main()
