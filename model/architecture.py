"""Semantic AST-JEPA v3 Neural Architecture (Milo-Core Autonomous Dynamic Looped Transformer).

Key v3 Upgrades:
  - Autonomous Dynamic Looped `ASTEncoder`: Weight-tied Pre-LN SDPA Transformer with
    input injection and NO finite step-embedding wall. Trains with randomized depth
    `T ~ Uniform(enc_min_loops, enc_max_loops)` + Truncated BPTT on the final
    `enc_bptt_loops` iterations, and dynamically halts at inference when the hidden
    state converges (`rms(h_t - h_{t-1}) < halt_eps`, up to `halt_max_loops=16`).
  - 64-bit + SIMD `OutputValueEncoder`: Encodes `(kind: Int/Bool/Vec2, lo: i64, hi: i64)`
    using exact 64-bit binary + log-magnitude + Fourier features.
  - 3-Axis `CostHead`: Predicts `[log1p(steps), log1p(peak_nodes), log1p(dup_count)]`.
  - KV-Cached 3-Axis Cost-Conditioned `ASTDecoder`: O(L) incremental decoding with
    precomputed cross-attention K/V for 5x-10x faster batched beam search.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from model.vocab import ID_PAD, MAX_CHILD_SLOT, MAX_TREE_DEPTH, VOCAB_SIZE, compute_tree_positions_seq


@dataclass
class ModelConfig:
    vocab_size: int = VOCAB_SIZE
    d_model: int = 384
    enc_layers: int = 2
    enc_loops: int = 4          # canonical eval loop count when dynamic halting is disabled
    enc_dynamic_loops: bool = True
    enc_min_loops: int = 2
    enc_max_loops: int = 6
    enc_bptt_loops: int = 4
    halt_min_loops: int = 3
    halt_max_loops: int = 12
    halt_eps: float = 0.08
    enc_heads: int = 8
    enc_ff: int = 1536
    enc_dropout: float = 0.05
    max_seq_len: int = 144      # supports OOD depth 6-9 ASTs up to 136+ tokens
    tree_pos: bool = False      # v4: add exact AST (depth, child_slot) structural embeddings
    vocab_version: int = 3      # 3 = v3 IDs 0..=107 only; 4 = full v4 IDs 0..=127 (Div/Rem/Ne/Abs + 16 Milo consts)
    ac_jepa_trace: bool = False # v4 frontier: AC-JEPA cross-modal execution-trace behavioral grounding
    hier_pool: bool = False     # v4 frontier: H-JEPA macro (shallow spine) + micro (deep subtree) pooling

    pred_loops: int = 2

    # Deliberately lightweight decoder (Section 8 guardrail)
    dec_d_model: int = 256
    dec_layers: int = 2
    dec_heads: int = 4
    dec_ff: int = 768
    dec_dropout: float = 0.05
    num_latent_tokens: int = 8
    max_type_len: int = 20
    cost_conditioned: bool = True
    cost_dims: int = 3          # [log1p(steps), log1p(peak_nodes), log1p(dup_count)]

    @classmethod
    def from_dict(cls, d: dict) -> "ModelConfig":
        valid = {k: v for k, v in d.items() if k in cls.__dataclass_fields__}
        return cls(**valid)


class FastEncoderBlock(nn.Module):
    """Pre-LN Transformer encoder block powered directly by `F.scaled_dot_product_attention`."""

    def __init__(self, d_model: int, nhead: int, d_ff: int, dropout: float):
        super().__init__()
        assert d_model % nhead == 0
        self.nhead = nhead
        self.head_dim = d_model // nhead
        self.dropout = dropout

        self.norm1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.out_proj = nn.Linear(d_model, d_model)

        self.norm2 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor, attn_mask: torch.Tensor | None) -> torch.Tensor:
        B, L, D = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).view(B, L, 3, self.nhead, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        y = F.scaled_dot_product_attention(
            q.transpose(1, 2),
            k.transpose(1, 2),
            v.transpose(1, 2),
            attn_mask=attn_mask,
            dropout_p=self.dropout if self.training else 0.0,
        )
        y = y.transpose(1, 2).contiguous().view(B, L, D)
        x = x + F.dropout(self.out_proj(y), p=self.dropout, training=self.training)
        x = x + self.ff(self.norm2(x))
        return x


class FastDecoderBlock(nn.Module):
    """Pre-LN causal Transformer decoder block with both full-sequence and O(1) KV-cached step."""

    def __init__(self, d_model: int, nhead: int, d_ff: int, dropout: float):
        super().__init__()
        assert d_model % nhead == 0
        self.nhead = nhead
        self.head_dim = d_model // nhead
        self.dropout = dropout

        self.norm1 = nn.LayerNorm(d_model)
        self.self_qkv = nn.Linear(d_model, 3 * d_model)
        self.self_out = nn.Linear(d_model, d_model)

        self.norm2 = nn.LayerNorm(d_model)
        self.cross_q = nn.Linear(d_model, d_model)
        self.cross_kv = nn.Linear(d_model, 2 * d_model)
        self.cross_out = nn.Linear(d_model, d_model)

        self.norm3 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )

    def project_cross_kv(self, mem: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        B, M, _ = mem.shape
        ckv = self.cross_kv(mem).view(B, M, 2, self.nhead, self.head_dim)
        ck, cv = ckv.unbind(dim=2)
        return ck.transpose(1, 2).contiguous(), cv.transpose(1, 2).contiguous()

    def forward(
        self,
        x: torch.Tensor,
        mem: torch.Tensor,
        mem_attn_mask: torch.Tensor | None,
    ) -> torch.Tensor:
        B, L, D = x.shape
        M = mem.shape[1]

        h = self.norm1(x)
        qkv = self.self_qkv(h).view(B, L, 3, self.nhead, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        y = F.scaled_dot_product_attention(
            q.transpose(1, 2),
            k.transpose(1, 2),
            v.transpose(1, 2),
            is_causal=True,
            dropout_p=self.dropout if self.training else 0.0,
        )
        y = y.transpose(1, 2).contiguous().view(B, L, D)
        x = x + F.dropout(self.self_out(y), p=self.dropout, training=self.training)

        h2 = self.norm2(x)
        cq = self.cross_q(h2).view(B, L, self.nhead, self.head_dim).transpose(1, 2)
        ckv = self.cross_kv(mem).view(B, M, 2, self.nhead, self.head_dim)
        ck, cv = ckv.unbind(dim=2)
        cy = F.scaled_dot_product_attention(
            cq,
            ck.transpose(1, 2),
            cv.transpose(1, 2),
            attn_mask=mem_attn_mask,
            dropout_p=self.dropout if self.training else 0.0,
        )
        cy = cy.transpose(1, 2).contiguous().view(B, L, D)
        x = x + F.dropout(self.cross_out(cy), p=self.dropout, training=self.training)

        x = x + self.ff(self.norm3(x))
        return x

    def forward_step_kv(
        self,
        x_step: torch.Tensor,  # [B, 1, D]
        self_k_cache: Optional[torch.Tensor],  # [B, H, T_prev, D_h]
        self_v_cache: Optional[torch.Tensor],
        cross_k: torch.Tensor,  # [B, H, M, D_h]
        cross_v: torch.Tensor,
        mem_attn_mask: torch.Tensor | None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, _, D = x_step.shape

        h = self.norm1(x_step)
        qkv = self.self_qkv(h).view(B, 1, 3, self.nhead, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)  # [B, H, 1, D_h]
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        if self_k_cache is not None and self_v_cache is not None:
            k_full = torch.cat([self_k_cache, k], dim=2)
            v_full = torch.cat([self_v_cache, v], dim=2)
        else:
            k_full = k
            v_full = v

        y = F.scaled_dot_product_attention(q, k_full, v_full, is_causal=False, dropout_p=0.0)
        y = y.transpose(1, 2).contiguous().view(B, 1, D)
        x_step = x_step + self.self_out(y)

        h2 = self.norm2(x_step)
        cq = self.cross_q(h2).view(B, 1, self.nhead, self.head_dim).transpose(1, 2)
        cy = F.scaled_dot_product_attention(
            cq, cross_k, cross_v, attn_mask=mem_attn_mask, dropout_p=0.0
        )
        cy = cy.transpose(1, 2).contiguous().view(B, 1, D)
        x_step = x_step + self.cross_out(cy)

        x_step = x_step + self.ff(self.norm3(x_step))
        return x_step, k_full, v_full


class ASTEncoder(nn.Module):
    """Autonomous Dynamic Looped Transformer mapping prefix AST tokens -> continuous latent z."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model, padding_idx=ID_PAD)
        self.pos_emb = nn.Embedding(cfg.max_seq_len, cfg.d_model)
        if cfg.tree_pos:
            self.depth_emb = nn.Embedding(MAX_TREE_DEPTH + 1, cfg.d_model)
            self.slot_emb = nn.Embedding(MAX_CHILD_SLOT + 1, cfg.d_model)
        self.emb_drop = nn.Dropout(cfg.enc_dropout)

        self.layers = nn.ModuleList(
            [
                FastEncoderBlock(cfg.d_model, cfg.enc_heads, cfg.enc_ff, cfg.enc_dropout)
                for _ in range(cfg.enc_layers)
            ]
        )

        # Autonomous Huginn-style input-injected recurrence (no finite step embedding -> unlimited unrolling!)
        self.state_norm = nn.LayerNorm(cfg.d_model)
        self.input_norm = nn.LayerNorm(cfg.d_model)
        self.inj_proj = nn.Linear(cfg.d_model * 2, cfg.d_model)
        # Learnable per-channel residual gate initialized near 0.5 for smooth convergence
        self.loop_gate = nn.Parameter(torch.zeros(cfg.d_model))

        self.norm = nn.LayerNorm(cfg.d_model)
        self.pool_attn = nn.Linear(cfg.d_model, 1)
        self.proj = nn.Sequential(
            nn.Linear(cfg.d_model * 2, cfg.d_model),
            nn.GELU(),
            nn.Linear(cfg.d_model, cfg.d_model),
        )
        if cfg.hier_pool:
            # H-JEPA: separate shallow control/ADT spine (depth <= 3) vs deep leaf/arithmetic subtrees (depth > 3)
            self.macro_pool_attn = nn.Linear(cfg.d_model, 1)
            self.micro_pool_attn = nn.Linear(cfg.d_model, 1)
            self.hier_proj = nn.Sequential(
                nn.Linear(cfg.d_model * 2, cfg.d_model),
                nn.GELU(),
                nn.Linear(cfg.d_model, cfg.d_model),
            )
            self.hier_gate = nn.Parameter(torch.full((cfg.d_model,), -2.0))
        self.last_loops_run: int = cfg.enc_loops
        self.last_delta_rms: float = 0.0
        self.last_delta_sq: Optional[torch.Tensor] = None
        self.last_shortcut_loss: Optional[torch.Tensor] = None

    def _pool(
        self,
        x: torch.Tensor,
        pad_mask: torch.Tensor,
        tree_depths: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        h = self.norm(x)
        cls_h = h[:, 0, :]
        scores = self.pool_attn(h).squeeze(-1).masked_fill(pad_mask, -1e4)
        weights = F.softmax(scores, dim=-1).unsqueeze(-1)
        attn_h = (h * weights).sum(dim=1)
        out = self.proj(torch.cat([cls_h, attn_h], dim=-1))
        if self.cfg.hier_pool:
            if tree_depths is not None:
                shallow_mask = pad_mask | (tree_depths > 3)
                deep_mask = pad_mask | (tree_depths <= 3)
                shallow_empty = shallow_mask.all(dim=-1, keepdim=True)
                deep_empty = deep_mask.all(dim=-1, keepdim=True)
                shallow_mask = torch.where(shallow_empty, pad_mask, shallow_mask)
                deep_mask = torch.where(deep_empty, pad_mask, deep_mask)
            else:
                shallow_mask = pad_mask
                deep_mask = pad_mask
            w_macro = F.softmax(
                self.macro_pool_attn(h).squeeze(-1).masked_fill(shallow_mask, -1e4), dim=-1
            ).unsqueeze(-1)
            w_micro = F.softmax(
                self.micro_pool_attn(h).squeeze(-1).masked_fill(deep_mask, -1e4), dim=-1
            ).unsqueeze(-1)
            macro_h = (h * w_macro).sum(dim=1)
            micro_h = (h * w_micro).sum(dim=1)
            out = out + torch.sigmoid(self.hier_gate) * self.hier_proj(
                torch.cat([macro_h, micro_h], dim=-1)
            )
        return out

    def _run_one_loop(
        self,
        x: torch.Tensor,
        x0: torch.Tensor,
        attn_mask: torch.Tensor,
        first: bool,
    ) -> torch.Tensor:
        if first:
            h = x
        else:
            # Always re-inject unit-normalized x0 alongside unit-normalized state x
            # so x can never drown out x0 or collapse to a program-independent constant!
            h = self.inj_proj(torch.cat([self.state_norm(x), self.input_norm(x0)], dim=-1))
        for layer in self.layers:
            h = layer(h, attn_mask)
        if first:
            return h
        alpha = torch.sigmoid(self.loop_gate).view(1, 1, -1)
        return (1.0 - alpha) * x + alpha * h

    def forward(
        self,
        tokens: torch.Tensor,
        num_loops: Optional[int] = None,
        dynamic_halt: Optional[bool] = None,
        halt_eps: Optional[float] = None,
        tree_depths: Optional[torch.Tensor] = None,
        tree_slots: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Encode `[B, L]` token IDs into `[B, d_model]` continuous latents.

        Training (`enc_dynamic_loops=True`):
          Samples `T ~ Uniform(enc_min_loops, enc_max_loops)` and uses Truncated BPTT
          over the final `enc_bptt_loops` iterations for O(1) memory scaling.
        Inference:
          If `num_loops` is set, runs exactly `num_loops` iterations.
          Otherwise, when `dynamic_halt` is True, runs until `rms(h_t - h_{t-1}) < halt_eps`
          (clamped to `[halt_min_loops, halt_max_loops]`).
        """
        B, L = tokens.shape
        pos = torch.arange(L, device=tokens.device).clamp(max=self.cfg.max_seq_len - 1).unsqueeze(0)
        emb = self.tok_emb(tokens) + self.pos_emb(pos)
        if self.cfg.tree_pos or self.cfg.hier_pool:
            if tree_depths is None or tree_slots is None:
                tok_lists = tokens.detach().cpu().tolist()
                d_rows, s_rows = [], []
                for seq in tok_lists:
                    d, s = compute_tree_positions_seq(seq)
                    d_rows.append(d)
                    s_rows.append(s)
                tree_depths = torch.tensor(d_rows, dtype=torch.long, device=tokens.device)
                tree_slots = torch.tensor(s_rows, dtype=torch.long, device=tokens.device)
            if self.cfg.tree_pos:
                emb = emb + self.depth_emb(tree_depths.clamp(0, MAX_TREE_DEPTH)) + self.slot_emb(
                    tree_slots.clamp(0, MAX_CHILD_SLOT)
                )
        x0 = self.emb_drop(emb)

        pad_mask = tokens == ID_PAD
        attn_mask = torch.zeros((B, 1, 1, L), dtype=x0.dtype, device=tokens.device)
        attn_mask.masked_fill_(pad_mask.unsqueeze(1).unsqueeze(2), float("-inf"))

        self.last_shortcut_loss = None
        if self.training and self.cfg.enc_dynamic_loops and num_loops is None:
            T = int(
                torch.randint(
                    self.cfg.enc_min_loops, self.cfg.enc_max_loops + 1, (1,)
                ).item()
            )
            warmup_loops = max(0, T - self.cfg.enc_bptt_loops)
            x = x0
            x_mid: Optional[torch.Tensor] = None
            if warmup_loops > 0:
                with torch.no_grad():
                    for t in range(warmup_loops):
                        x = self._run_one_loop(x, x0, attn_mask, first=(t == 0))
                x = x.detach()
            prev = x
            for t in range(warmup_loops, T):
                prev = x
                x = self._run_one_loop(x, x0, attn_mask, first=(t == 0))
                # LoopFormer elastic-depth shortcut anchor (zero extra forward passes!)
                if T >= 5 and t == 2:
                    x_mid = x
            valid_f = (~pad_mask).float().unsqueeze(-1)
            denom = valid_f.sum().clamp(min=1.0) * x.shape[-1]
            diff = (x.float() - prev.float()) * valid_f
            self.last_delta_sq = (diff * diff).sum() / denom
            self.last_delta_rms = float(torch.sqrt(self.last_delta_sq.detach() + 1e-8).item())
            self.last_loops_run = T
            z_out = self._pool(x, pad_mask, tree_depths)
            if x_mid is not None:
                z_mid = self._pool(x_mid, pad_mask, tree_depths)
                self.last_shortcut_loss = F.mse_loss(z_mid.float(), z_out.detach().float())
            return z_out
        else:
            use_halt = (
                (not self.training)
                and self.cfg.enc_dynamic_loops
                and (num_loops is None)
                and (dynamic_halt if dynamic_halt is not None else True)
            )
            if use_halt:
                eps = halt_eps if halt_eps is not None else self.cfg.halt_eps
                min_l = self.cfg.halt_min_loops
                max_l = self.cfg.halt_max_loops
                valid_f = (~pad_mask).float().unsqueeze(-1)
                denom = valid_f.sum().clamp(min=1.0) * x0.shape[-1]
                x = x0
                loops_done = 0
                delta_rms = 1.0
                prev_normed = self.norm(x0)
                for t in range(max_l):
                    x = self._run_one_loop(x, x0, attn_mask, first=(t == 0))
                    loops_done = t + 1
                    cur_normed = self.norm(x)
                    if loops_done >= min_l:
                        diff = (cur_normed.float() - prev_normed.float()) * valid_f
                        delta_rms = float(torch.sqrt((diff * diff).sum() / denom + 1e-8).item())
                        if delta_rms < eps:
                            break
                    prev_normed = cur_normed
                self.last_loops_run = loops_done
                self.last_delta_rms = delta_rms
            else:
                loops = num_loops if num_loops is not None else self.cfg.enc_loops
                x = x0
                for t in range(loops):
                    x = self._run_one_loop(x, x0, attn_mask, first=(t == 0))
                self.last_loops_run = loops

        return self._pool(x, pad_mask, tree_depths)


class JEPAPredictor(nn.Module):
    """Autonomous residual MLP / Looped Latent Refiner P_phi(z_prog, cond, mode) -> z_target."""

    def __init__(
        self,
        d_model: int = 384,
        hidden: int = 768,
        dropout: float = 0.05,
        pred_loops: int = 2,
    ):
        super().__init__()
        self.pred_loops = pred_loops
        self.mode_emb = nn.Embedding(2, d_model)  # 0 = static equiv / refine, 1 = execution trace
        self.in_proj = nn.Linear(d_model * 3, hidden)
        self.block1 = nn.Sequential(
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
        )
        self.block2 = nn.Sequential(
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
        )
        self.out_proj = nn.Sequential(
            nn.LayerNorm(hidden),
            nn.Linear(hidden, d_model),
        )

    def forward(
        self,
        z_prog: torch.Tensor,
        cond: torch.Tensor,
        mode: int,
        num_loops: Optional[int] = None,
    ) -> torch.Tensor:
        mode_vec = self.mode_emb(
            torch.full((z_prog.shape[0],), mode, dtype=torch.long, device=z_prog.device)
        )
        h0 = self.in_proj(torch.cat([z_prog, cond, mode_vec], dim=-1))
        loops = num_loops if num_loops is not None else max(1, self.pred_loops)
        h = h0
        for t in range(loops):
            inp = h if t == 0 else (h + 0.25 * h0)
            h = h + self.block1(inp)
            h = h + self.block2(h)
        return self.out_proj(h)


class OutputValueEncoder(nn.Module):
    """Encodes exact 64-bit Int, Bool, or 128-bit Vec2(i64, i64) outputs into R^d_model."""

    def __init__(self, d_model: int = 384):
        super().__init__()
        self.register_buffer("bit_shifts", torch.arange(64, dtype=torch.int64), persistent=False)
        freqs = torch.exp(torch.linspace(0.0, math.log(64.0), 8))
        self.register_buffer("freqs", freqs, persistent=False)
        # 3 (kind one-hot) + 2 lanes * (1 sign + 1 logmag + 64 bits + 16 fourier = 82) = 167
        self.net = nn.Sequential(
            nn.Linear(167, d_model),
            nn.GELU(),
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model),
        )

    def _encode_lane(self, vals: torch.Tensor) -> torch.Tensor:
        vf = vals.float()
        sign = torch.sign(vf).unsqueeze(-1)
        mag = torch.log1p(vf.abs()).unsqueeze(-1) / 44.0
        # Exact 64-bit two's complement bit decomposition
        bits = ((vals.unsqueeze(-1) >> self.bit_shifts) & 1).float() * 2.0 - 1.0
        angles = (vf.clamp(-1e6, 1e6).unsqueeze(-1) / 16.0) * self.freqs
        fourier = torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1)
        return torch.cat([sign, mag, bits, fourier], dim=-1)

    def forward(
        self,
        lo: torch.Tensor,
        hi: torch.Tensor,
        kind: torch.Tensor,
    ) -> torch.Tensor:
        kind_oh = F.one_hot(kind.long().clamp(0, 2), num_classes=3).float()
        f_lo = self._encode_lane(lo.long())
        f_hi = self._encode_lane(hi.long())
        return self.net(torch.cat([kind_oh, f_lo, f_hi], dim=-1))


class TraceSignatureEncoder(nn.Module):
    """AC-JEPA (2025-2026) Cross-Modal Execution-Trace Behavioral Grounding Encoder.

    Encodes a permutation-invariant set of `K` `(input_i, output_i)` execution pairs into
    a shared behavioral fingerprint `z_trace ∈ R^{d_model}` aligned via symmetric InfoNCE
    against the symbolic AST latent `z_ast`.
    """

    def __init__(self, d_model: int = 384):
        super().__init__()
        self.pair_mlp = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.GELU(),
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model),
        )
        self.set_attn = nn.Linear(d_model, 1)
        self.out_proj = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model),
        )
        self.log_scale = nn.Parameter(torch.tensor(math.log(10.0)))

    def forward(self, z_in: torch.Tensor, z_out: torch.Tensor) -> torch.Tensor:
        pair_h = self.pair_mlp(torch.cat([z_in, z_out], dim=-1))
        w = F.softmax(self.set_attn(pair_h), dim=1)
        pooled = (pair_h * w).sum(dim=1)
        return self.out_proj(pooled)

    def cross_modal_loss(self, z_ast: torch.Tensor, z_trace: torch.Tensor) -> torch.Tensor:
        za = F.normalize(z_ast.float(), dim=-1)
        zt = F.normalize(z_trace.float(), dim=-1)
        scale = self.log_scale.exp().clamp(1.0, 30.0)
        logits = scale * (za @ zt.t())
        labels = torch.arange(logits.shape[0], device=logits.device)
        return 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.t(), labels))


class ASTJepaBackbone(nn.Module):
    """Full Milo-Core v3/v4 LeJEPA backbone (Autonomous Dynamic Looped E_theta + P_phi + E_out + AC-JEPA)."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.encoder = ASTEncoder(cfg)
        self.predictor = JEPAPredictor(
            cfg.d_model, hidden=cfg.d_model * 2, pred_loops=cfg.pred_loops
        )
        self.out_encoder = OutputValueEncoder(cfg.d_model)
        self.trace_encoder = TraceSignatureEncoder(cfg.d_model) if cfg.ac_jepa_trace else None

    def encode(
        self,
        tokens: torch.Tensor,
        num_loops: Optional[int] = None,
        dynamic_halt: Optional[bool] = None,
        halt_eps: Optional[float] = None,
        tree_depths: Optional[torch.Tensor] = None,
        tree_slots: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        return self.encoder(
            tokens,
            num_loops=num_loops,
            dynamic_halt=dynamic_halt,
            halt_eps=halt_eps,
            tree_depths=tree_depths,
            tree_slots=tree_slots,
        )


class ASTDecoder(nn.Module):
    """Lightweight KV-cached causal Transformer decoder D_psi conditioned on z + type + 3-axis cost."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.latent_to_mem = nn.Sequential(
            nn.Linear(cfg.d_model, cfg.num_latent_tokens * cfg.dec_d_model),
            nn.GELU(),
        )
        self.mem_norm = nn.LayerNorm(cfg.dec_d_model)

        self.type_emb = nn.Embedding(cfg.vocab_size, cfg.dec_d_model, padding_idx=ID_PAD)
        self.type_pos = nn.Embedding(cfg.max_type_len, cfg.dec_d_model)

        if cfg.cost_conditioned:
            # Projects [log1p(steps), log1p(peak_nodes), log1p(dup_count)] into 2 memory tokens
            self.cost_to_mem = nn.Sequential(
                nn.Linear(cfg.cost_dims, cfg.dec_d_model),
                nn.GELU(),
                nn.Linear(cfg.dec_d_model, 2 * cfg.dec_d_model),
            )
            self.cost_norm = nn.LayerNorm(cfg.dec_d_model)

        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.dec_d_model, padding_idx=ID_PAD)
        self.pos_emb = nn.Embedding(cfg.max_seq_len, cfg.dec_d_model)
        self.drop = nn.Dropout(cfg.dec_dropout)

        self.layers = nn.ModuleList(
            [
                FastDecoderBlock(cfg.dec_d_model, cfg.dec_heads, cfg.dec_ff, cfg.dec_dropout)
                for _ in range(cfg.dec_layers)
            ]
        )
        self.out_norm = nn.LayerNorm(cfg.dec_d_model)
        self.lm_head = nn.Linear(cfg.dec_d_model, cfg.vocab_size)

    def build_memory(
        self,
        z: torch.Tensor,
        type_tokens: torch.Tensor,
        target_cost: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        B = z.shape[0]
        K = self.cfg.num_latent_tokens
        lat_mem = self.mem_norm(self.latent_to_mem(z).view(B, K, self.cfg.dec_d_model))

        T = type_tokens.shape[1]
        t_pos = torch.arange(T, device=z.device).clamp(max=self.cfg.max_type_len - 1).unsqueeze(0)
        type_mem = self.type_emb(type_tokens) + self.type_pos(t_pos)

        parts = [lat_mem, type_mem]
        keep_parts = [
            torch.ones((B, K), dtype=torch.bool, device=z.device),
            type_tokens != ID_PAD,
        ]

        if self.cfg.cost_conditioned:
            if target_cost is None:
                target_cost = torch.zeros(
                    (B, self.cfg.cost_dims), dtype=z.dtype, device=z.device
                )
            cost_mem = self.cost_norm(
                self.cost_to_mem(target_cost.to(z.dtype)).view(B, 2, self.cfg.dec_d_model)
            )
            parts.append(cost_mem)
            keep_parts.append(torch.ones((B, 2), dtype=torch.bool, device=z.device))

        memory = torch.cat(parts, dim=1)
        mem_keep = torch.cat(keep_parts, dim=1)
        mem_attn_mask = torch.zeros(
            (B, 1, 1, memory.shape[1]), dtype=memory.dtype, device=z.device
        )
        mem_attn_mask.masked_fill_(~mem_keep.unsqueeze(1).unsqueeze(2), float("-inf"))
        return memory, mem_attn_mask

    def precompute_cross_kv(
        self, memory: torch.Tensor
    ) -> List[Tuple[torch.Tensor, torch.Tensor]]:
        return [layer.project_cross_kv(memory) for layer in self.layers]

    def decode_step_kv(
        self,
        step_tokens: torch.Tensor,  # [B]
        step_pos: int,
        cross_kv: List[Tuple[torch.Tensor, torch.Tensor]],
        mem_attn_mask: torch.Tensor,
        self_kv_cache: Optional[List[Tuple[torch.Tensor, torch.Tensor]]] = None,
    ) -> Tuple[torch.Tensor, List[Tuple[torch.Tensor, torch.Tensor]]]:
        """O(1)-token incremental decoding step returning `(logits [B, V], new_self_kv_cache)`."""
        pos_idx = min(step_pos, self.cfg.max_seq_len - 1)
        x = self.tok_emb(step_tokens).unsqueeze(1) + self.pos_emb.weight[pos_idx].view(1, 1, -1)
        new_cache: List[Tuple[torch.Tensor, torch.Tensor]] = []
        for idx, layer in enumerate(self.layers):
            ck, cv = cross_kv[idx]
            sk = self_kv_cache[idx][0] if self_kv_cache is not None else None
            sv = self_kv_cache[idx][1] if self_kv_cache is not None else None
            x, k_full, v_full = layer.forward_step_kv(x, sk, sv, ck, cv, mem_attn_mask)
            new_cache.append((k_full, v_full))
        logits = self.lm_head(self.out_norm(x)).squeeze(1)
        return logits, new_cache

    def decode_from_memory(
        self,
        memory: torch.Tensor,
        mem_attn_mask: torch.Tensor,
        dec_input_tokens: torch.Tensor,
    ) -> torch.Tensor:
        L = dec_input_tokens.shape[1]
        pos = (
            torch.arange(L, device=dec_input_tokens.device)
            .clamp(max=self.cfg.max_seq_len - 1)
            .unsqueeze(0)
        )
        x = self.drop(self.tok_emb(dec_input_tokens) + self.pos_emb(pos))
        for layer in self.layers:
            x = layer(x, memory, mem_attn_mask)
        return self.lm_head(self.out_norm(x))

    def forward(
        self,
        z: torch.Tensor,
        type_tokens: torch.Tensor,
        dec_input_tokens: torch.Tensor,
        target_cost: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        memory, mem_attn_mask = self.build_memory(z, type_tokens, target_cost=target_cost)
        return self.decode_from_memory(memory, mem_attn_mask, dec_input_tokens)


class CostHead(nn.Module):
    """3-axis differentiable surrogate C_omega(z) -> [log1p(steps), log1p(peak_nodes), log1p(dup_count)]."""

    def __init__(self, d_model: int = 384, hidden: int = 384, cost_dims: int = 3):
        super().__init__()
        self.cost_dims = cost_dims
        self.net = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Linear(hidden, cost_dims),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.net(z)


class EquivEnergyHead(nn.Module):
    """Learned semantic-basin boundary discriminator E_equiv(z0, z_cand) -> divergence logit.

    Trained on frozen JEPA latents with `(anchor, equiv/best)` positives (label 0) vs
    `(anchor, 1-node hard_neg)` and cross-program negatives (label 1).
    Provides a smooth curved manifold barrier `softplus(E_equiv(z0, z))` during latent GD/CEM
    so search can travel further along the true equivalence basin without crossing a cliff.
    """

    def __init__(self, d_model: int = 384, hidden: int = 384):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model * 4, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden // 2),
            nn.LayerNorm(hidden // 2),
            nn.GELU(),
            nn.Linear(hidden // 2, 1),
        )

    def forward(self, z0: torch.Tensor, z_cand: torch.Tensor) -> torch.Tensor:
        """Returns divergence logit `[B]` (negative = same equivalence basin, positive = cliff)."""
        feats = torch.cat([z0, z_cand, (z0 - z_cand).abs(), z0 * z_cand], dim=-1)
        return self.net(feats).squeeze(-1)

    def barrier(self, z0: torch.Tensor, z_cand: torch.Tensor) -> torch.Tensor:
        """Smooth non-negative barrier penalty for gradient-based latent search."""
        return F.softplus(self.forward(z0, z_cand))


class LatentFlowHead(nn.Module):
    """Conditional Flow Matching velocity field v_theta(z_t, t, z_src, target_cost) -> dz/dt.

    Learns straight optimal-transport trajectories from `z_anchor (+ tiny noise)` to `z_best`
    inside the frozen JEPA semantic space, capturing multi-modal optimization jumps (e.g.
    SIMD vectorization vs algebraic cancellation) in 4-6 Euler ODE steps (< 2 ms).
    """

    def __init__(self, d_model: int = 384, hidden: int = 768, cost_dims: int = 3, t_dim: int = 32):
        super().__init__()
        self.d_model = d_model
        self.cost_dims = cost_dims
        self.t_dim = t_dim
        half = t_dim // 2
        freqs = torch.exp(torch.linspace(0.0, math.log(100.0), half))
        self.register_buffer("t_freqs", freqs, persistent=False)

        self.in_proj = nn.Linear(d_model * 2 + cost_dims + t_dim, hidden)
        self.block1 = nn.Sequential(
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
        )
        self.block2 = nn.Sequential(
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
        )
        self.out_proj = nn.Sequential(
            nn.LayerNorm(hidden),
            nn.Linear(hidden, d_model),
        )

    def _embed_t(self, t: torch.Tensor) -> torch.Tensor:
        # t: [B] in [0, 1]
        angles = t.unsqueeze(-1) * self.t_freqs.unsqueeze(0) * (2.0 * math.pi)
        return torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1)

    def forward(
        self,
        z_t: torch.Tensor,
        t: torch.Tensor,
        z_src: torch.Tensor,
        target_cost: torch.Tensor,
    ) -> torch.Tensor:
        t_emb = self._embed_t(t.to(z_t.dtype))
        h = self.in_proj(torch.cat([z_t, z_src, target_cost.to(z_t.dtype), t_emb], dim=-1))
        h = h + self.block1(h)
        h = h + self.block2(h)
        return self.out_proj(h)

    @torch.no_grad()
    def sample(
        self,
        z0: torch.Tensor,            # [d_model]
        target_costs: torch.Tensor,  # [M, cost_dims]
        steps: int = 6,
        noise_std: float = 0.08,
    ) -> torch.Tensor:
        """Transport `z0` along `M` multi-modal flow trajectories -> `[M, d_model]`."""
        M = target_costs.shape[0]
        device = z0.device
        z_src = z0.unsqueeze(0).expand(M, -1)
        z = z_src.clone()
        if M > 1 and noise_std > 0.0:
            # Keep mode 0 deterministic; perturb modes 1..M-1 slightly to explore multi-modal optima
            noise = torch.randn((M - 1, self.d_model), device=device, dtype=z.dtype) * noise_std
            z[1:] = z[1:] + noise

        dt = 1.0 / float(steps)
        for s in range(steps):
            t_val = torch.full((M,), (s + 0.5) * dt, device=device, dtype=z.dtype)
            v = self.forward(z, t_val, z_src, target_costs)
            z = z + dt * v
        return z


def count_parameters(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters() if p.requires_grad)
