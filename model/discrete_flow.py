"""ASTRAL-style AST-Anchored Typed-Hole Discrete Flow Matching (`DiscreteASTFlow`, 2025-2026).

Non-autoregressive bidirectional discrete flow refiner over Milo-Core v4 AST token streams:
  - Treats masked AST positions (`ID_MASK = VOCAB_SIZE = 128`) as **typed holes**.
  - Conditions bidirectionally on `(z_target, target_cost, type_tokens, t)` so global
    structural rewrites (hoisting branches, swapping operands across deep subtrees,
    localized subtree repair) are resolved simultaneously rather than strictly left-to-right.
  - At inference (`sample_shaped`), iteratively unmasks high-confidence positions across
    `K` discrete flow steps and projects the converged categorical marginals through our
    exact `TypeMaskDecoder` so 100% of emitted candidates are syntactically & type-valid!
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from model.architecture import FastEncoderBlock
from model.vocab import (
    ID_BOS,
    ID_EOS,
    ID_PAD,
    VOCAB_SIZE,
    TypeMaskDecoder,
    parse_type_tokens,
)

ID_MASK = VOCAB_SIZE  # 128: absorbing [MASK] state for Discrete Flow Matching


class DiscreteASTFlow(nn.Module):
    """Bidirectional Discrete Flow Matching denoiser p_theta(x_1 | x_t, t, z_target, type, cost)."""

    def __init__(
        self,
        latent_dim: int = 384,
        d_model: int = 256,
        layers: int = 3,
        heads: int = 4,
        ff: int = 768,
        max_seq_len: int = 144,
        max_type_len: int = 24,
        cost_dims: int = 3,
        dropout: float = 0.05,
        vocab_version: int = 4,
    ):
        super().__init__()
        self.latent_dim = latent_dim
        self.d_model = d_model
        self.max_seq_len = max_seq_len
        self.max_type_len = max_type_len
        self.cost_dims = cost_dims
        self.vocab_version = vocab_version

        self.tok_emb = nn.Embedding(VOCAB_SIZE + 1, d_model, padding_idx=ID_PAD)
        self.pos_emb = nn.Embedding(max_seq_len, d_model)
        self.type_emb = nn.Embedding(VOCAB_SIZE, d_model, padding_idx=ID_PAD)
        self.type_pos_emb = nn.Embedding(max_type_len, d_model)

        self.z_proj = nn.Sequential(
            nn.Linear(latent_dim, d_model * 2),
            nn.GELU(),
            nn.Linear(d_model * 2, d_model * 2),
        )
        self.cost_proj = nn.Sequential(
            nn.Linear(cost_dims, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        freqs = torch.exp(torch.linspace(0.0, math.log(100.0), 16))
        self.register_buffer("t_freqs", freqs, persistent=False)
        self.time_mlp = nn.Sequential(
            nn.Linear(32, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model * 2),  # FiLM (scale, shift)
        )

        self.blocks = nn.ModuleList(
            [FastEncoderBlock(d_model, heads, ff, dropout) for _ in range(layers)]
        )
        self.norm = nn.LayerNorm(d_model)
        self.out_head = nn.Linear(d_model, VOCAB_SIZE)

    def _embed_t(self, t: torch.Tensor) -> torch.Tensor:
        angles = t.unsqueeze(-1) * self.t_freqs.unsqueeze(0) * (2.0 * math.pi)
        return torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1)

    def forward(
        self,
        x_t: torch.Tensor,          # [B, L] with tokens in 0..=128 (ID_MASK = 128)
        t: torch.Tensor,            # [B] in [0, 1]
        z_target: torch.Tensor,     # [B, latent_dim]
        type_tokens: torch.Tensor,  # [B, T_ty]
        target_cost: torch.Tensor,  # [B, cost_dims]
    ) -> torch.Tensor:
        """Return clean-token logits `[B, L, VOCAB_SIZE]` for every AST position."""
        B, L = x_t.shape
        T_ty = type_tokens.shape[1]

        # Prefix conditioning tokens: [z_tok0, z_tok1, cost_tok, type_tokens...]
        z_toks = self.z_proj(z_target).view(B, 2, self.d_model)
        c_tok = self.cost_proj(target_cost.to(z_target.dtype)).unsqueeze(1)
        t_pos = torch.arange(T_ty, device=x_t.device).clamp(max=self.max_type_len - 1).unsqueeze(0)
        ty_toks = self.type_emb(type_tokens) + self.type_pos_emb(t_pos)
        prefix = torch.cat([z_toks, c_tok, ty_toks], dim=1)  # [B, 3 + T_ty, D]

        pos = torch.arange(L, device=x_t.device).clamp(max=self.max_seq_len - 1).unsqueeze(0)
        seq_h = self.tok_emb(x_t) + self.pos_emb(pos)

        # FiLM modulation by discrete flow time t
        film = self.time_mlp(self._embed_t(t.to(seq_h.dtype)))  # [B, 2*D]
        scale, shift = film.chunk(2, dim=-1)
        seq_h = seq_h * (1.0 + scale.unsqueeze(1)) + shift.unsqueeze(1)

        h = torch.cat([prefix, seq_h], dim=1)
        prefix_pad = torch.cat(
            [
                torch.zeros((B, 3), dtype=torch.bool, device=x_t.device),
                type_tokens == ID_PAD,
            ],
            dim=1,
        )
        seq_pad = x_t == ID_PAD
        full_pad = torch.cat([prefix_pad, seq_pad], dim=1)
        attn_mask = torch.zeros((B, 1, 1, full_pad.shape[1]), dtype=h.dtype, device=h.device)
        attn_mask.masked_fill_(full_pad.unsqueeze(1).unsqueeze(2), float("-inf"))

        for blk in self.blocks:
            h = blk(h, attn_mask)

        ast_h = self.norm(h[:, 3 + T_ty :, :])
        return self.out_head(ast_h)

    def compute_loss(
        self,
        target_tokens: torch.Tensor,  # [B, L] clean BOS..EOS..PAD
        type_tokens: torch.Tensor,    # [B, T_ty]
        z_target: torch.Tensor,       # [B, latent_dim]
        target_cost: torch.Tensor,    # [B, cost_dims]
        span_mask_prob: float = 0.35,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Masked Discrete Flow Matching objective with hybrid random + subtree-span typed holes."""
        B, L = target_tokens.shape
        device = target_tokens.device

        # Maskable positions: everything after BOS and up to (and including) EOS
        valid = (target_tokens != ID_PAD) & (target_tokens != ID_BOS)
        t = torch.empty((B,), device=device).uniform_(0.05, 0.95)
        mask_prob = (1.0 - t).unsqueeze(1)  # [B, 1]

        rand_mask = (torch.rand((B, L), device=device) < mask_prob) & valid

        # 35% of batch uses contiguous span masking (trains localized typed-hole infilling!)
        if span_mask_prob > 0.0:
            use_span = torch.rand((B,), device=device) < span_mask_prob
            lengths = valid.sum(dim=1).clamp(min=2)
            for b in use_span.nonzero(as_tuple=False).flatten().tolist():
                n_tok = int(lengths[b].item())
                span_len = max(1, int(round(n_tok * float(1.0 - t[b].item()))))
                start = int(torch.randint(1, max(2, n_tok - span_len + 2), (1,)).item())
                rand_mask[b] = False
                rand_mask[b, start : min(L, start + span_len)] = True
                rand_mask[b] &= valid[b]

        # Guarantee at least 1 masked token per row if any valid token exists
        empty_rows = (~rand_mask.any(dim=1)) & valid.any(dim=1)
        if empty_rows.any():
            for b in empty_rows.nonzero(as_tuple=False).flatten().tolist():
                vpos = valid[b].nonzero(as_tuple=False).flatten()
                pick = vpos[torch.randint(0, len(vpos), (1,)).item()]
                rand_mask[b, pick] = True

        x_t = torch.where(rand_mask, torch.full_like(target_tokens, ID_MASK), target_tokens)
        logits = self.forward(x_t, t, z_target, type_tokens, target_cost)  # [B, L, V]

        # Discrete Flow Matching inverse-(1-t) weighting (clamped for stability)
        per_tok_ce = F.cross_entropy(
            logits.reshape(-1, VOCAB_SIZE),
            target_tokens.reshape(-1),
            reduction="none",
        ).view(B, L)
        inv_w = (1.0 / (1.0 - t).clamp(min=0.15)).unsqueeze(1)
        masked_ce = per_tok_ce * rand_mask.float() * inv_w
        loss = masked_ce.sum() / rand_mask.float().sum().clamp(min=1.0)

        with torch.no_grad():
            preds = logits.argmax(dim=-1)
            acc = ((preds == target_tokens) & rand_mask).float().sum() / rand_mask.float().sum().clamp(min=1.0)

        return loss, {"dflow_loss": float(loss.item()), "dflow_acc": float(acc.item())}

    @torch.no_grad()
    def sample_shaped(
        self,
        z_latents: torch.Tensor,          # [M, latent_dim]
        type_tokens_raw: List[int],
        target_costs: torch.Tensor,       # [M, cost_dims]
        orig_tokens: Optional[List[int]] = None,
        max_steps: int = 84,
        max_expr_depth: int = 7,
        max_type_depth: int = 1,
        flow_steps: int = 8,
        allow_v4: Optional[bool] = None,
    ) -> List[Tuple[List[int], float]]:
        """Run `flow_steps` bidirectional discrete flow steps and project through `TypeMaskDecoder`
        so every emitted AST is 100% syntactically and type-valid.

        When `orig_tokens` is provided, also runs localized typed-hole infilling on suffix/inner
        windows of `orig_tokens` alongside full-sequence generation.
        """
        device = z_latents.device
        if z_latents.dim() == 1:
            z_latents = z_latents.unsqueeze(0)
        M = z_latents.shape[0]

        t_pad = type_tokens_raw[: self.max_type_len] + [ID_PAD] * max(
            0, self.max_type_len - len(type_tokens_raw)
        )
        type_t = torch.tensor([t_pad], dtype=torch.long, device=device).expand(M, -1)
        cost_t = target_costs.to(device=device, dtype=z_latents.dtype)

        L = min(self.max_seq_len, max_steps + 2)
        x = torch.full((M, L), ID_MASK, dtype=torch.long, device=device)
        x[:, 0] = ID_BOS

        # Optionally seed the second half of the batch with partial typed-hole versions of orig_tokens
        if orig_tokens is not None and M >= 2 and len(orig_tokens) >= 6:
            half = M // 2
            n_orig = min(len(orig_tokens), L - 2)
            for b in range(half, M):
                x[b, 1 : 1 + n_orig] = torch.tensor(orig_tokens[:n_orig], dtype=torch.long, device=device)
                # Keep outer lambdas / prefix intact, mask the inner expression body as typed holes!
                keep = min(n_orig // 2, 2 + 2 * (b - half))
                x[b, 1 + keep : 1 + n_orig] = ID_MASK

        # Iterative confidence-guided bidirectional unmasking (Discrete Flow Euler schedule)
        for s in range(flow_steps):
            t_cur = (s + 0.5) / float(flow_steps)
            t_vec = torch.full((M,), t_cur, device=device, dtype=z_latents.dtype)
            logits = self.forward(x, t_vec, z_latents, type_t, cost_t)  # [M, L, V]
            probs = F.softmax(logits, dim=-1)
            conf, pred = probs.max(dim=-1)

            if s < flow_steps - 1:
                # Commit the most confident masked positions proportional to schedule step
                is_masked = x == ID_MASK
                target_unmask_frac = float(s + 1) / float(flow_steps)
                for b in range(M):
                    m_idx = is_masked[b].nonzero(as_tuple=False).flatten()
                    if len(m_idx) == 0:
                        continue
                    k = max(1, int(round(len(m_idx) * target_unmask_frac / max(1.0 - t_cur + 0.1, 0.25))))
                    k = min(k, len(m_idx))
                    top_local = torch.topk(conf[b, m_idx], k=k).indices
                    chosen = m_idx[top_local]
                    x[b, chosen] = pred[b, chosen]

        # Final pass: obtain full clean-token log-probabilities & project through TypeMaskDecoder!
        t_final = torch.full((M,), 0.98, device=device, dtype=z_latents.dtype)
        final_logits = self.forward(x, t_final, z_latents, type_t, cost_t)
        final_lp = F.log_softmax(final_logits, dim=-1).cpu()

        target_type = parse_type_tokens(type_tokens_raw)
        use_v4 = (self.vocab_version >= 4) if allow_v4 is None else allow_v4
        results: Dict[Tuple[int, ...], float] = {}

        for b in range(M):
            masker = TypeMaskDecoder(
                target_type,
                max_expr_depth=max_expr_depth,
                max_type_depth=max_type_depth,
                allow_v4=use_v4,
            )
            score = 0.0
            for pos in range(1, L):
                # Guarantee tree closure within token budget L: once remaining tokens get tight,
                # zero out remaining expr/free_type depths so TypeMaskDecoder only allows shrinking/leaf tokens.
                if (L - 1 - pos) <= max(16, len(masker.tasks) * 4 + 6) or (
                    pos >= (L - 1) // 2 and len(masker.tasks) > 3
                ):
                    new_tasks = []
                    for tk in masker.tasks:
                        if tk[0] == "expr":
                            new_tasks.append((tk[0], tk[1], 0))
                        elif tk[0] == "free_type":
                            new_tasks.append((tk[0], 0, False))
                        elif tk[0] in ("finish_app", "finish_fst", "finish_snd", "finish_match_opt"):
                            new_tasks.append((tk[0], tk[1], 0))
                        else:
                            new_tasks.append(tk)
                    masker.tasks = new_tasks
                mask = masker.valid_mask()
                row = final_lp[b, pos]
                best_id = -1
                best_val = float("-inf")
                for tid, ok in enumerate(mask):
                    if ok:
                        v = float(row[tid].item())
                        if v > best_val:
                            best_val = v
                            best_id = tid
                if best_id < 0:
                    break
                if best_id == ID_EOS:
                    score += best_val
                    break
                masker.step(best_id)
                score += best_val
                if masker.is_done():
                    break
            if not masker.is_done():
                # Finish closing any open depth=0 branches cleanly using the final marginal row
                new_tasks = []
                for tk in masker.tasks:
                    if tk[0] == "expr":
                        new_tasks.append((tk[0], tk[1], 0))
                    elif tk[0] == "free_type":
                        new_tasks.append((tk[0], 0, False))
                    elif tk[0] in ("finish_app", "finish_fst", "finish_snd", "finish_match_opt"):
                        new_tasks.append((tk[0], tk[1], 0))
                    else:
                        new_tasks.append(tk)
                masker.tasks = new_tasks
                row = final_lp[b, L - 1]
                for _ in range(128):
                    if masker.is_done():
                        break
                    mask = masker.valid_mask()
                    best_id = max((tid for tid, ok in enumerate(mask) if ok), key=lambda tid: float(row[tid].item()), default=-1)
                    if best_id < 0 or best_id == ID_EOS:
                        break
                    masker.step(best_id)
                    score += float(row[best_id].item())
            if masker.is_done() and len(masker.tokens) <= max(max_steps, 128):
                key = tuple(masker.tokens)
                if key not in results or score > results[key]:
                    results[key] = score

        return sorted([(list(k), v) for k, v in results.items()], key=lambda kv: -kv[1])
