"""Semantic AST-JEPA neural architecture (~4M total parameters) using fast PyTorch SDPA.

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
        q = q.transpose(1, 2)  # [B, H, L, Dh]
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        y = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=attn_mask,
            dropout_p=self.dropout if self.training else 0.0,
        )
        y = y.transpose(1, 2).contiguous().view(B, L, D)
        x = x + F.dropout(self.out_proj(y), p=self.dropout, training=self.training)
        x = x + self.ff(self.norm2(x))
        return x


class FastDecoderBlock(nn.Module):
    """Pre-LN causal Transformer decoder block using `F.scaled_dot_product_attention`."""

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

    def forward(
        self,
        x: torch.Tensor,
        mem: torch.Tensor,
        mem_attn_mask: torch.Tensor | None,
    ) -> torch.Tensor:
        B, L, D = x.shape
        M = mem.shape[1]

        # 1. Causal self-attention (uses FlashAttention when is_causal=True!)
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

        # 2. Cross-attention onto latent + type memory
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

        # 3. FFN
        x = x + self.ff(self.norm3(x))
        return x


class ASTEncoder(nn.Module):
    """Transformer encoder mapping prefix AST token streams to a continuous latent vector z."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model, padding_idx=ID_PAD)
        self.pos_emb = nn.Embedding(cfg.max_seq_len, cfg.d_model)
        self.emb_drop = nn.Dropout(cfg.enc_dropout)

        self.layers = nn.ModuleList(
            [
                FastEncoderBlock(cfg.d_model, cfg.enc_heads, cfg.enc_ff, cfg.enc_dropout)
                for _ in range(cfg.enc_layers)
            ]
        )
        self.norm = nn.LayerNorm(cfg.d_model)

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
        x = self.emb_drop(self.tok_emb(tokens) + self.pos_emb(pos))
        pad_mask = tokens == ID_PAD  # True where padded
        attn_mask = torch.zeros((B, 1, 1, L), dtype=x.dtype, device=tokens.device)
        attn_mask.masked_fill_(pad_mask.unsqueeze(1).unsqueeze(2), float("-inf"))

        for layer in self.layers:
            x = layer(x, attn_mask)
        h = self.norm(x)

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
        val_f = values.float()
        is_b = is_bool.float().unsqueeze(-1)
        sign = torch.sign(val_f).unsqueeze(-1)
        mag = torch.log1p(val_f.abs()).unsqueeze(-1) / 10.0

        u32 = values & 0xFFFFFFFF
        bits = ((u32.unsqueeze(-1) >> self.bit_shifts) & 1).float() * 2.0 - 1.0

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

        self.layers = nn.ModuleList(
            [
                FastDecoderBlock(cfg.dec_d_model, cfg.dec_heads, cfg.dec_ff, cfg.dec_dropout)
                for _ in range(cfg.dec_layers)
            ]
        )
        self.out_norm = nn.LayerNorm(cfg.dec_d_model)
        self.lm_head = nn.Linear(cfg.dec_d_model, cfg.vocab_size)

    def build_memory(
        self, z: torch.Tensor, type_tokens: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B = z.shape[0]
        K = self.cfg.num_latent_tokens
        lat_mem = self.mem_norm(self.latent_to_mem(z).view(B, K, self.cfg.dec_d_model))

        T = type_tokens.shape[1]
        t_pos = torch.arange(T, device=z.device).unsqueeze(0)
        type_mem = self.type_emb(type_tokens) + self.type_pos(t_pos)

        memory = torch.cat([lat_mem, type_mem], dim=1)
        lat_keep = torch.ones((B, K), dtype=torch.bool, device=z.device)
        type_keep = type_tokens != ID_PAD
        mem_keep = torch.cat([lat_keep, type_keep], dim=1).unsqueeze(1).unsqueeze(2)
        return memory, mem_keep

    def decode_from_memory(
        self,
        memory: torch.Tensor,
        mem_keep_mask: torch.Tensor,
        dec_input_tokens: torch.Tensor,
    ) -> torch.Tensor:
        L = dec_input_tokens.shape[1]
        pos = torch.arange(L, device=dec_input_tokens.device).unsqueeze(0)
        x = self.drop(self.tok_emb(dec_input_tokens) + self.pos_emb(pos))
        for layer in self.layers:
            x = layer(x, memory, mem_keep_mask)
        return self.lm_head(self.out_norm(x))

    def forward(
        self,
        z: torch.Tensor,
        type_tokens: torch.Tensor,
        dec_input_tokens: torch.Tensor,
    ) -> torch.Tensor:
        memory, mem_keep = self.build_memory(z, type_tokens)
        return self.decode_from_memory(memory, mem_keep, dec_input_tokens)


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
