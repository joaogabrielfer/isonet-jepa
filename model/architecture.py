"""Semantic AST-JEPA neural architecture (~4M total parameters).

Components:
  - ASTEncoder (E_theta): 4-layer Pre-LN Transformer Encoder -> d=256 continuous latent z
  - JEPAPredictor (P_phi): Lightweight residual MLP predicting target latents from (z, cond)
  - OutputValueEncoder (E_out): Embeds exact 32-bit Int / Bool execution outputs into R^256
  - ASTDecoder (D_psi): Deliberately compact 2-layer causal Transformer conditioned on frozen z + type
  - CostHead (C_omega): Small MLP predicting log1p(interaction_steps) from frozen z
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from model.vocab import ID_PAD, VOCAB_SIZE


@dataclass
class ModelConfig:
    vocab_size: int = VOCAB_SIZE
    d_model: int = 256
    enc_layers: int = 4
    enc_heads: int = 8
    enc_ff: int = 1024
    enc_dropout: float = 0.05
    max_seq_len: int = 96

    # Deliberately lightweight decoder (Section 8 guardrail against Decoder Complexity Trap)
    dec_d_model: int = 192
    dec_layers: int = 2
    dec_heads: int = 4
    dec_ff: int = 512
    dec_dropout: float = 0.05
    num_latent_tokens: int = 8
    max_type_len: int = 16


class ASTEncoder(nn.Module):
    """Transformer encoder mapping prefix AST token streams to a continuous latent vector z."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model, padding_idx=ID_PAD)
        self.pos_emb = nn.Embedding(cfg.max_seq_len, cfg.d_model)
        self.emb_drop = nn.Dropout(cfg.enc_dropout)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=cfg.d_model,
            nhead=cfg.enc_heads,
            dim_feedforward=cfg.enc_ff,
            dropout=cfg.enc_dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=cfg.enc_layers)
        self.norm = nn.LayerNorm(cfg.d_model)

        # Learned attention pooling over non-pad tokens combined with BOS token
        self.pool_attn = nn.Linear(cfg.d_model, 1)
        self.proj = nn.Sequential(
            nn.Linear(cfg.d_model * 2, cfg.d_model),
            nn.GELU(),
            nn.Linear(cfg.d_model, cfg.d_model),
        )

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        """Encode `[B, L]` token IDs into `[B, d_model]` continuous latents."""
        B, L = tokens.shape
        pos = torch.arange(L, device=tokens.device).unsqueeze(0)
        pad_mask = tokens == ID_PAD

        x = self.emb_drop(self.tok_emb(tokens) + self.pos_emb(pos))
        h = self.norm(self.encoder(x, src_key_padding_mask=pad_mask))

        cls_h = h[:, 0, :]
        scores = self.pool_attn(h).squeeze(-1).masked_fill(pad_mask, -1e4)
        weights = F.softmax(scores, dim=-1).unsqueeze(-1)
        attn_h = (h * weights).sum(dim=1)

        return self.proj(torch.cat([cls_h, attn_h], dim=-1))


class JEPAPredictor(nn.Module):
    """Lightweight residual MLP predictor P_phi(z_prog, cond, mode) -> z_target."""

    def __init__(self, d_model: int = 256, hidden: int = 512, dropout: float = 0.05):
        super().__init__()
        self.mode_emb = nn.Embedding(2, d_model)  # 0 = static equiv, 1 = execution trace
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

    def forward(self, z_prog: torch.Tensor, cond: torch.Tensor, mode: int) -> torch.Tensor:
        mode_vec = self.mode_emb(
            torch.full((z_prog.shape[0],), mode, dtype=torch.long, device=z_prog.device)
        )
        h = self.in_proj(torch.cat([z_prog, cond, mode_vec], dim=-1))
        h = h + self.block1(h)
        h = h + self.block2(h)
        return self.out_proj(h)


class OutputValueEncoder(nn.Module):
    """Encodes exact 32-bit signed Int / Bool outputs into R^d_model without vocab truncation."""

    def __init__(self, d_model: int = 256):
        super().__init__()
        # Features: [is_bool (1), sign (1), log1p(|v|) (1), 32 bits (32), 16 Fourier (16)] = 51
        self.register_buffer(
            "bit_shifts", torch.arange(32, dtype=torch.int64), persistent=False
        )
        freqs = torch.exp(torch.linspace(0.0, math.log(64.0), 8))
        self.register_buffer("freqs", freqs, persistent=False)
        self.net = nn.Sequential(
            nn.Linear(51, d_model),
            nn.GELU(),
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model),
        )

    def forward(self, values: torch.Tensor, is_bool: torch.Tensor) -> torch.Tensor:
        # values: [B] int64, is_bool: [B] bool
        val_f = values.float()
        is_b = is_bool.float().unsqueeze(-1)
        sign = torch.sign(val_f).unsqueeze(-1)
        mag = torch.log1p(val_f.abs()).unsqueeze(-1) / 10.0

        # Exact 32-bit two's complement bit vector
        u32 = values & 0xFFFFFFFF
        bits = ((u32.unsqueeze(-1) >> self.bit_shifts) & 1).float() * 2.0 - 1.0

        # Smooth sinusoidal features for local integer geometry
        angles = (val_f.unsqueeze(-1) / 16.0) * self.freqs
        fourier = torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1)

        feats = torch.cat([is_b, sign, mag, bits, fourier], dim=-1)
        return self.net(feats)


class ASTJepaBackbone(nn.Module):
    """Full Phase 3 LeJEPA backbone (E_theta + P_phi + E_out)."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.encoder = ASTEncoder(cfg)
        self.predictor = JEPAPredictor(cfg.d_model)
        self.out_encoder = OutputValueEncoder(cfg.d_model)

    def encode(self, tokens: torch.Tensor) -> torch.Tensor:
        return self.encoder(tokens)


class ASTDecoder(nn.Module):
    """Deliberately small causal Transformer decoder D_psi conditioned on frozen z + type."""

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

        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.dec_d_model, padding_idx=ID_PAD)
        self.pos_emb = nn.Embedding(cfg.max_seq_len, cfg.dec_d_model)
        self.drop = nn.Dropout(cfg.dec_dropout)

        dec_layer = nn.TransformerDecoderLayer(
            d_model=cfg.dec_d_model,
            nhead=cfg.dec_heads,
            dim_feedforward=cfg.dec_ff,
            dropout=cfg.dec_dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.decoder = nn.TransformerDecoder(dec_layer, num_layers=cfg.dec_layers)
        self.out_norm = nn.LayerNorm(cfg.dec_d_model)
        self.lm_head = nn.Linear(cfg.dec_d_model, cfg.vocab_size)

    def build_memory(self, z: torch.Tensor, type_tokens: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        B = z.shape[0]
        K = self.cfg.num_latent_tokens
        lat_mem = self.latent_to_mem(z).view(B, K, self.cfg.dec_d_model)
        lat_mem = self.mem_norm(lat_mem)

        T = type_tokens.shape[1]
        t_pos = torch.arange(T, device=z.device).unsqueeze(0)
        type_mem = self.type_emb(type_tokens) + self.type_pos(t_pos)

        memory = torch.cat([lat_mem, type_mem], dim=1)
        lat_mask = torch.zeros((B, K), dtype=torch.bool, device=z.device)
        type_mask = type_tokens == ID_PAD
        mem_pad_mask = torch.cat([lat_mask, type_mask], dim=1)
        return memory, mem_pad_mask

    def forward(
        self,
        z: torch.Tensor,
        type_tokens: torch.Tensor,
        dec_input_tokens: torch.Tensor,
    ) -> torch.Tensor:
        """Predict next-token logits `[B, L, VOCAB_SIZE]` given latent `z` and prefix tokens."""
        B, L = dec_input_tokens.shape
        memory, mem_pad_mask = self.build_memory(z, type_tokens)

        pos = torch.arange(L, device=z.device).unsqueeze(0)
        tgt = self.drop(self.tok_emb(dec_input_tokens) + self.pos_emb(pos))
        causal_mask = nn.Transformer.generate_square_subsequent_mask(L, device=z.device)
        tgt_pad_mask = dec_input_tokens == ID_PAD

        h = self.decoder(
            tgt,
            memory,
            tgt_mask=causal_mask,
            tgt_key_padding_mask=tgt_pad_mask,
            memory_key_padding_mask=mem_pad_mask,
        )
        return self.lm_head(self.out_norm(h))


class CostHead(nn.Module):
    """Differentiable surrogate C_omega(z) -> log1p(interaction_steps) on frozen embeddings."""

    def __init__(self, d_model: int = 256, hidden: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.net(z).squeeze(-1)


def count_parameters(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters() if p.requires_grad)
