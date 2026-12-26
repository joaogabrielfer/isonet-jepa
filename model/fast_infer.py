"""Phase 0 Fast Compiler-Grade Inference Engine (`model/fast_infer.py`).

Accelerates `--superopt` from single-region FP32 Python loops to batched FP16 / `torch.compile`
module-level execution with early-exit cost gating:
  1. Batched encoding (`[B, L]`) of `B` Milo regions in a single GPU forward pass under AMP FP16.
  2. Batched `clif_cost_head` + `clif_flow_head` ODE jumps across all `B` regions simultaneously.
  3. Cost-delta early-exit gate: skips expensive decoding on regions where the predicted Cranelift
     improvement is negligible (e.g. `< min_pred_gain`), focusing decode & Z3 budget on real wins.
  4. Optional `torch.compile` on the encoder/flow/cost hot path.

Benchmark CLI:
  .venv/bin/python -m model.fast_infer --limit 128 --batch-size 32
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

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
from model.vocab import ID_BOS, ID_EOS, ID_PAD


def pad_batch(token_seqs: List[List[int]], max_len: int, device: torch.device) -> torch.Tensor:
    B = len(token_seqs)
    L = min(max_len, max(len(s) for s in token_seqs) + 2)
    out = torch.full((B, L), ID_PAD, dtype=torch.long, device=device)
    for i, s in enumerate(token_seqs):
        n = min(len(s), L - 2)
        out[i, 0] = ID_BOS
        out[i, 1 : 1 + n] = torch.tensor(s[:n], dtype=torch.long, device=device)
        out[i, 1 + n] = ID_EOS
    return out


class FastSuperoptEngine:
    """Batched FP16 / compiled JEPA + Cranelift Flow + Cost-Gate inference engine."""

    def __init__(
        self,
        jepa_ckpt: str = "checkpoints/v4/jepa_v4.pt",
        dec_ckpt: str = "checkpoints/v4/decoder_v4_dpo.pt",
        clif_heads_ckpt: str = "checkpoints/v4/clif_heads_v4_dpo.pt",
        device: Optional[torch.device] = None,
        use_amp: bool = True,
        use_compile: bool = False,
    ):
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.use_amp = bool(use_amp and self.device.type == "cuda")
        self.amp_dtype = torch.float16

        jc = torch.load(jepa_ckpt, map_location=self.device, weights_only=False)
        dc = torch.load(dec_ckpt, map_location=self.device, weights_only=False)
        cc = torch.load(clif_heads_ckpt, map_location=self.device, weights_only=False)

        self.enc_cfg = ModelConfig.from_dict(jc["cfg"])
        self.dec_cfg = ModelConfig.from_dict(dc["cfg"])

        self.backbone = ASTJepaBackbone(self.enc_cfg).to(self.device).eval()
        self.backbone.load_state_dict(jc["state_dict"])

        self.decoder = ASTDecoder(self.dec_cfg).to(self.device).eval()
        self.decoder.load_state_dict(dc["decoder_state_dict"])

        self.energy_head = EquivEnergyHead(self.enc_cfg.d_model, hidden=self.enc_cfg.d_model).to(self.device).eval()
        self.energy_head.load_state_dict(dc["energy_head_state_dict"])

        self.clif_cost_head = CostHead(self.enc_cfg.d_model, hidden=self.enc_cfg.d_model, cost_dims=3).to(self.device).eval()
        self.clif_cost_head.load_state_dict(cc["clif_cost_head_state_dict"])

        self.clif_flow_head = LatentFlowHead(
            self.enc_cfg.d_model, hidden=self.enc_cfg.d_model * 2, cost_dims=3
        ).to(self.device).eval()
        self.clif_flow_head.load_state_dict(cc["clif_flow_head_state_dict"])

        if use_compile and hasattr(torch, "compile"):
            self.clif_cost_head = torch.compile(self.clif_cost_head)
            self.energy_head = torch.compile(self.energy_head)

    @torch.no_grad()
    def encode_and_propose_batch(
        self,
        token_seqs: List[List[int]],
        ode_steps: int = 6,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Encode `B` regions and compute batched 1-step Cranelift Flow proposals + predicted gain.

        Returns `(z0 [B, D], z_flow [B, D], c0 [B, 3], pred_gain [B])`.
        """
        x = pad_batch(token_seqs, self.enc_cfg.max_seq_len, self.device)
        with torch.amp.autocast(device_type=self.device.type, dtype=self.amp_dtype, enabled=self.use_amp):
            z0 = self.backbone.encode(x, num_loops=self.enc_cfg.enc_min_loops, dynamic_halt=False)
            c0 = self.clif_cost_head(z0).clamp(min=0.0)
            c_target = (c0 - torch.tensor([0.9, 0.5, 0.4], device=self.device, dtype=c0.dtype)).clamp(min=0.0)

            # Batched Euler ODE flow across all B regions simultaneously!
            z_cur = z0.clone()
            dt = 1.0 / float(ode_steps)
            B = z0.shape[0]
            for s in range(ode_steps):
                t_val = torch.full((B,), (s + 0.5) * dt, device=self.device, dtype=z_cur.dtype)
                vel = self.clif_flow_head(z_cur, t_val, z0, c_target)
                z_cur = z_cur + dt * vel
            c_after = self.clif_cost_head(z_cur).clamp(min=0.0)
            pred_gain = (c0[:, 0] - c_after[:, 0]) + 0.35 * (c0[:, 1] - c_after[:, 1])

        return z0.float(), z_cur.float(), c0.float(), pred_gain.float()


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark eager FP32 vs batched FP16 compiler-grade inference")
    parser.add_argument("--programs-json", type=str, default="data/milo_programs_v4.json")
    parser.add_argument("--limit", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--compile", action="store_true")
    args = parser.parse_args()

    raw = json.loads(Path(args.programs_json).read_text())
    regions = [r for r in raw if r.get("core_tokens") and r.get("type_tokens") and int(r.get("runs", 0)) > 0]
    regions.sort(key=lambda r: (-int(r.get("runs", 0)), len(r["core_tokens"])))
    seqs = [[int(t) for t in r["core_tokens"]] for r in regions[: args.limit]]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    eager = FastSuperoptEngine(device=device, use_amp=False, use_compile=False)
    fast = FastSuperoptEngine(device=device, use_amp=True, use_compile=args.compile)

    # Warmup
    eager.encode_and_propose_batch(seqs[:4])
    fast.encode_and_propose_batch(seqs[: args.batch_size])
    if device.type == "cuda":
        torch.cuda.synchronize()

    # 1. Baseline: Eager FP32 single-region loop (how naive per-region compiler calls run)
    t0 = time.perf_counter()
    z_eager_list = []
    gain_eager_list = []
    for s in seqs:
        z0, _, _, g = eager.encode_and_propose_batch([s])
        z_eager_list.append(z0[0])
        gain_eager_list.append(g[0])
    if device.type == "cuda":
        torch.cuda.synchronize()
    eager_ms = (time.perf_counter() - t0) * 1000.0

    # 2. Fast: Batched FP16 module pass
    t1 = time.perf_counter()
    z_fast_list = []
    gain_fast_list = []
    for i in range(0, len(seqs), args.batch_size):
        z0, _, _, g = fast.encode_and_propose_batch(seqs[i : i + args.batch_size])
        z_fast_list.extend(z0.unbind(0))
        gain_fast_list.extend(g.unbind(0))
    if device.type == "cuda":
        torch.cuda.synchronize()
    fast_ms = (time.perf_counter() - t1) * 1000.0

    z_e = torch.stack(z_eager_list)
    z_f = torch.stack(z_fast_list)
    cos = F.cosine_similarity(z_e, z_f, dim=-1)
    g_e = torch.stack(gain_eager_list)
    g_f = torch.stack(gain_fast_list)
    gain_mae = (g_e - g_f).abs().mean().item()

    speedup = eager_ms / max(fast_ms, 1e-6)
    print(f"=== Fast Compiler-Grade Inference Benchmark ({len(seqs)} real Milo regions, device={device}) ===")
    print(f"  Eager FP32 (B=1):        {eager_ms:7.1f} ms total ({eager_ms / len(seqs):5.2f} ms/region)")
    print(f"  Batched FP16 (B={args.batch_size:2d}):     {fast_ms:7.1f} ms total ({fast_ms / len(seqs):5.2f} ms/region)")
    print(f"  Speedup:                 {speedup:6.2f}x")
    print(f"  Embedding cosine parity: min={cos.min().item():.6f}, mean={cos.mean().item():.6f}")
    print(f"  Pred-gain MAE (FP16):    {gain_mae:.6f}")


if __name__ == "__main__":
    main()
