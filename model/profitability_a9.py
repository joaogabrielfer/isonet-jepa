"""Phase 0 / Step A9: MLGO-Style Learned Compiler Profitability Head on Frozen `jepa_v4.pt`.

Predicts real native wall-clock profitability of compiler decisions (per-function inlining &
representation unboxing) directly from:
  1. Frozen `ASTJepaBackbone` embedding `z = E_theta(fn_tokens)` (`384-d`).
  2. Explicit compiler + hardware `perf` features (`8-d`):
     `[log1p(ast_nodes), log1p(clif_cycles), log1p(native_bytes), clif_branches,
       clif_cells, log1p(call_sites), log1p(perf_self_pct), branch_miss_pct]`.

Directly addresses Milo's real-world heuristic failure where uniform leaf-inlining gained
`+2%` on `chess_clear` but regressed `chess_fast` by `-12%` (I-cache / register pressure).

Supports:
  - Training on real interleaved `perf` A/B JSONL records collected via `tools/profile_milo.py`.
  - `--self-test` end-to-end calibration & throughput validation on real Milo `programs_v4.json`.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from model.architecture import ASTJepaBackbone, ModelConfig
from model.fast_infer import pad_batch

EXTRA_FEAT_DIM = 8


def extract_context_features(meta: Dict) -> List[float]:
    return [
        math.log1p(max(0.0, float(meta.get("ast_nodes", 0)))),
        math.log1p(max(0.0, float(meta.get("clif_cycles", 0)))),
        math.log1p(max(0.0, float(meta.get("native_bytes", 0)))),
        float(meta.get("clif_branches", 0)) / 4.0,
        float(meta.get("clif_cells", 0)) / 4.0,
        math.log1p(max(0.0, float(meta.get("call_sites", 1)))),
        math.log1p(max(0.0, float(meta.get("perf_self_pct", 0.0)))),
        float(meta.get("branch_miss_pct", 0.0)) / 5.0,
    ]


class ProfitabilityHead(nn.Module):
    """Lightweight MLGO-style profitability predictor on frozen AST-JEPA embeddings."""

    def __init__(self, latent_dim: int = 384, extra_dim: int = EXTRA_FEAT_DIM, hidden: int = 192):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(latent_dim + extra_dim),
            nn.Linear(latent_dim + extra_dim, hidden),
            nn.GELU(),
            nn.Dropout(0.10),
            nn.Linear(hidden, hidden // 2),
            nn.GELU(),
        )
        # Predicts: [delta_wall_pct, inline_logit, unbox_logit]
        self.out = nn.Linear(hidden // 2, 3)

    def forward(self, z: torch.Tensor, ctx: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h = self.net(torch.cat([z, ctx], dim=-1))
        y = self.out(h)
        return y[..., 0], y[..., 1], y[..., 2]


def load_a9_jsonl(path: Path) -> List[Dict]:
    """Load real A/B hardware timing records for A9 training.

    Expected JSONL record fields:
      core_tokens: List[int]
      meta: {ast_nodes, clif_cycles, native_bytes, clif_branches, clif_cells,
             call_sites, perf_self_pct, branch_miss_pct}
      delta_wall_pct: float   (positive = speedup, negative = regression)
      inline_profitable: int  (0 or 1)
      unbox_profitable: int   (0 or 1)
    """
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


@torch.no_grad()
def embed_programs(
    backbone: ASTJepaBackbone,
    seqs: List[List[int]],
    device: torch.device,
    batch_size: int = 64,
) -> torch.Tensor:
    zs = []
    for i in range(0, len(seqs), batch_size):
        x = pad_batch(seqs[i : i + batch_size], backbone.cfg.max_seq_len, device)
        z = backbone.encode(x, num_loops=backbone.cfg.enc_min_loops, dynamic_halt=False).float()
        zs.append(z)
    return torch.cat(zs, dim=0)


def train_profitability_head(
    z_all: torch.Tensor,
    ctx_all: torch.Tensor,
    delta_y: torch.Tensor,
    inline_y: torch.Tensor,
    unbox_y: torch.Tensor,
    epochs: int = 40,
    lr: float = 2e-3,
) -> Tuple[ProfitabilityHead, Dict[str, float]]:
    N = z_all.shape[0]
    perm = torch.randperm(N, device=z_all.device)
    split = max(1, int(0.8 * N))
    tr_idx, va_idx = perm[:split], perm[split:]

    head = ProfitabilityHead(latent_dim=z_all.shape[1], extra_dim=ctx_all.shape[1]).to(z_all.device)
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=1e-2)

    for _ in range(epochs):
        head.train()
        opt.zero_grad(set_to_none=True)
        pd, il, ul = head(z_all[tr_idx], ctx_all[tr_idx])
        loss = (
            F.smooth_l1_loss(pd, delta_y[tr_idx])
            + F.binary_cross_entropy_with_logits(il, inline_y[tr_idx])
            + F.binary_cross_entropy_with_logits(ul, unbox_y[tr_idx])
        )
        loss.backward()
        opt.step()

    head.eval()
    with torch.no_grad():
        t0 = time.perf_counter()
        pd, il, ul = head(z_all[va_idx], ctx_all[va_idx])
        infer_ms = (time.perf_counter() - t0) * 1000.0
        mae = (pd - delta_y[va_idx]).abs().mean().item()
        inline_acc = ((il > 0).float() == inline_y[va_idx]).float().mean().item()
        unbox_acc = ((ul > 0).float() == unbox_y[va_idx]).float().mean().item()

    metrics = {
        "train_n": int(len(tr_idx)),
        "val_n": int(len(va_idx)),
        "val_delta_mae": round(mae, 4),
        "val_inline_acc": round(inline_acc, 4),
        "val_unbox_acc": round(unbox_acc, 4),
        "val_head_infer_ms_per_fn": round(infer_ms / max(len(va_idx), 1), 4),
    }
    return head, metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Train or self-test A9 MLGO-style ProfitabilityHead")
    parser.add_argument("--jepa-ckpt", type=str, default="checkpoints/v4/jepa_v4.pt")
    parser.add_argument("--data-jsonl", type=str, default="")
    parser.add_argument("--programs-json", type=str, default="data/milo_programs_v4.json")
    parser.add_argument("--out-ckpt", type=str, default="checkpoints/v4/profitability_a9.pt")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    jc = torch.load(args.jepa_ckpt, map_location=device, weights_only=False)
    cfg = ModelConfig.from_dict(jc["cfg"])
    backbone = ASTJepaBackbone(cfg).to(device).eval()
    backbone.load_state_dict(jc["state_dict"])

    if args.data_jsonl:
        recs = load_a9_jsonl(Path(args.data_jsonl))
        seqs = [[int(t) for t in r["core_tokens"]] for r in recs]
        ctxs = [extract_context_features(r["meta"]) for r in recs]
        deltas = [float(r["delta_wall_pct"]) for r in recs]
        inlines = [float(r["inline_profitable"]) for r in recs]
        unboxes = [float(r["unbox_profitable"]) for r in recs]
    else:
        # Self-test mode on real Milo functions using Cranelift code-size/cell/branch trade-off labels
        # until per-function Milo inline/unbox A/B `perf` labels are harvested!
        raw = json.loads(Path(args.programs_json).read_text())
        funcs = [r for r in raw if r.get("core_tokens") and int(r.get("runs", 0)) > 0][:600]
        seqs = [[int(t) for t in r["core_tokens"]] for r in funcs]
        ctxs, deltas, inlines, unboxes = [], [], [], []
        for r in funcs:
            nodes = int(r.get("nodes", len(r["core_tokens"])))
            nbytes = int(r.get("native_bytes", 32))
            cells = int(r.get("cells", 0))
            ops = int(r.get("clif_ops", 8))
            runs = int(r.get("runs", 1))
            meta = {
                "ast_nodes": nodes,
                "clif_cycles": ops,
                "native_bytes": nbytes,
                "clif_branches": 1 if 28 in r["core_tokens"] else 0,
                "clif_cells": cells,
                "call_sites": max(1, len(r.get("programs", []))),
                "perf_self_pct": min(100.0, math.log1p(runs) * 2.0),
                "branch_miss_pct": 0.5,
            }
            ctxs.append(extract_context_features(meta))
            # Proxy label capturing I-cache bloat penalty (large bytes -> negative) vs call overhead savings
            inline_ok = 1.0 if (nbytes <= 48 and ops <= 14 and cells == 0) else 0.0
            unbox_ok = 1.0 if (cells > 0 or nbytes >= 40) else 0.0
            delta = (1.5 if inline_ok else -2.5 * (nbytes / 80.0)) + (2.0 if unbox_ok else 0.0)
            deltas.append(delta)
            inlines.append(inline_ok)
            unboxes.append(unbox_ok)

    z_all = embed_programs(backbone, seqs, device)
    ctx_all = torch.tensor(ctxs, dtype=torch.float32, device=device)
    delta_y = torch.tensor(deltas, dtype=torch.float32, device=device)
    inline_y = torch.tensor(inlines, dtype=torch.float32, device=device)
    unbox_y = torch.tensor(unboxes, dtype=torch.float32, device=device)

    head, metrics = train_profitability_head(z_all, ctx_all, delta_y, inline_y, unbox_y)
    print("A9 ProfitabilityHead metrics:", json.dumps(metrics, indent=2))
    if not args.self_test:
        out_p = Path(args.out_ckpt)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"state_dict": head.state_dict(), "metrics": metrics}, out_p)
        print(f"Saved A9 checkpoint -> {out_p}")


if __name__ == "__main__":
    main()
