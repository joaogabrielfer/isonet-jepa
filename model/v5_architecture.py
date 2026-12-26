"""Milo-Core v5 Frontier Architecture (`model/v5_architecture.py`).

Unifies every empirically validated v4 lesson + all 5 Phase 0/v5 upgrades from
`docs/V5_ROADMAP.md` & `docs/FUTURE_NOTES.md` into a single modular PyTorch stack:

  1. `ParamRangeEncoder` (`V5-3`): Encodes per-parameter signed 64-bit `proven_ranges`
     `(lo, hi)` + M5 `Effects` bitmask (`writes`, `reads`, `calls`, `may_stop`, `may_loop`).
  2. `CounterexampleEncoder` (`V5-4` — Trained Neural CEGIS): Encodes concrete Z3 `sat`
     counterexamples `(args, orig_val, cand_val, orig_trapped, cand_trapped)` into a
     repair-conditioning embedding (solving the 0/6 zero-shot CEGIS limit from Entry 12).
  3. `ElasticLoopedV5Backbone` (`LoopFormer` 2026 + H-JEPA): Dynamic looped Transformer with
     explicit **Elastic-Depth Shortcut Consistency** (`T_fast=4` vs `T_deep=8`) and
     multi-scale block/patch pooling for large M5 functions (up to 512 tokens).
  4. `ActionConditionedPassJEPA` (`P_phi(z, a)` + `TacticPolicyHead`): Predicts post-pass
     latent embedding `z_after` and hardware cost delta for discrete compiler tactics
     (`constants`, `specialize`, `inline`, `fold`, `unbox`, `borrow`, `reuse_cell`,
     `promote_arena`, `guard_unique`, `vectorize`).
  5. `HardwareCostHeadV5` (`V5-5`): Predicts real x86-64 hardware metrics
     `[log1p(native_ns), log1p(machine_code_bytes), log1p(bytecode_ops)]`.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from model.architecture import FastEncoderBlock

# Action / Proof-Carrying Tactic IDs (matches `core-lang/src/tactics.rs` + M5 passes)
ACTION_NAMES: Tuple[str, ...] = (
    "constants",
    "specialize",
    "inline",
    "fold",
    "unbox_param",
    "worker_wrapper",
    "borrow_param",
    "reuse_cell",
    "promote_arena",
    "guard_unique",
    "vectorize_loop",
)
ACTION_TO_ID: Dict[str, int] = {name: i for i, name in enumerate(ACTION_NAMES)}
NUM_ACTIONS = len(ACTION_NAMES)

# M5 IR Effects bit positions (matches `milo-opt/src/effects.rs`)
EFFECT_NAMES: Tuple[str, ...] = ("writes", "reads", "calls", "may stop", "may not end")
NUM_EFFECTS = len(EFFECT_NAMES)


def encode_signed_log(v: float) -> Tuple[float, float]:
    """Smooth sign-preserving log1p encoding for arbitrary 64-bit signed integers."""
    sign = 1.0 if v > 0 else (-1.0 if v < 0 else 0.0)
    mag = math.log1p(abs(float(v))) / 45.0  # log1p(2^63) ~ 43.7 -> normalized to [0, 1]
    return sign, mag


def featurize_ranges_and_effects(
    param_bounds: Optional[Sequence[Optional[Tuple[int, int]]]],
    effects: Optional[Sequence[str]] = None,
    max_params: int = 8,
) -> Tuple[List[List[float]], List[float]]:
    """Build dense numeric tensors for `ParamRangeEncoder` (`[max_params, 8]`, `[5]`)."""
    p_feats: List[List[float]] = []
    bounds_list = list(param_bounds) if param_bounds else []
    for i in range(max_params):
        b = bounds_list[i] if i < len(bounds_list) else None
        if b is not None and b[0] is not None and b[1] is not None:
            lo, hi = int(b[0]), int(b[1])
            s_lo, m_lo = encode_signed_log(lo)
            s_hi, m_hi = encode_signed_log(hi)
            span = max(0, hi - lo)
            _, m_span = encode_signed_log(span)
            is_nonneg = 1.0 if lo >= 0 else 0.0
            is_small_mask = 1.0 if (lo == 0 and hi > 0 and ((hi + 1) & hi) == 0) else 0.0
            p_feats.append([1.0, s_lo, m_lo, s_hi, m_hi, m_span, is_nonneg, is_small_mask])
        else:
            p_feats.append([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])

    eff_set = set(effects or [])
    e_feats = [1.0 if name in eff_set else 0.0 for name in EFFECT_NAMES]
    return p_feats, e_feats


def featurize_counterexample(
    ce: Optional[Dict],
    max_args: int = 4,
) -> List[float]:
    """Encode a concrete Z3 `sat` counterexample into a fixed `20-d` float vector."""
    if not ce:
        return [0.0] * (1 + max_args * 3 + 7)

    feats: List[float] = [1.0]  # has_ce flag
    args = ce.get("args") or {}
    for i in range(max_args):
        key = f"arg_{i}"
        if key in args and isinstance(args[key], (int, float)):
            s, m = encode_signed_log(args[key])
            feats.extend([1.0, s, m])
        else:
            feats.extend([0.0, 0.0, 0.0])

    ov = ce.get("orig_val")
    cv = ce.get("cand_val")
    s_ov, m_ov = encode_signed_log(ov if isinstance(ov, (int, float)) else (1 if ov else 0))
    s_cv, m_cv = encode_signed_log(cv if isinstance(cv, (int, float)) else (1 if cv else 0))
    ot = 1.0 if ce.get("orig_trapped") else 0.0
    ct = 1.0 if ce.get("cand_trapped") else 0.0
    trap_diff = 1.0 if (ot != ct) else 0.0
    feats.extend([s_ov, m_ov, s_cv, m_cv, ot, ct, trap_diff])
    return feats


CE_FEAT_DIM = 1 + 4 * 3 + 7  # 20


@dataclass
class V5Config:
    vocab_size: int = 256
    d_model: int = 384
    n_heads: int = 6
    d_ff: int = 1536
    enc_shared_layers: int = 2
    enc_min_loops: int = 4
    enc_max_loops: int = 8
    max_seq_len: int = 384
    max_params: int = 8
    patch_size: int = 16
    dropout: float = 0.05
    num_actions: int = NUM_ACTIONS
    hw_cost_dims: int = 3  # [log1p(ns), log1p(machine_code_bytes), log1p(bytecode_ops)]

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "V5Config":
        valid = {k: v for k, v in d.items() if k in cls.__dataclass_fields__}
        return cls(**valid)


class ParamRangeEncoder(nn.Module):
    """V5-3: Encodes per-parameter 64-bit `proven_ranges` + M5 `Effects` into a `d_model` token."""

    def __init__(self, d_model: int, max_params: int = 8):
        super().__init__()
        self.param_mlp = nn.Sequential(
            nn.Linear(8, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, d_model),
        )
        self.param_pos = nn.Embedding(max_params, d_model)
        self.effect_mlp = nn.Sequential(
            nn.Linear(NUM_EFFECTS, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, d_model),
        )
        self.out_norm = nn.LayerNorm(d_model)

    def forward(self, range_feats: torch.Tensor, effect_feats: torch.Tensor) -> torch.Tensor:
        # range_feats: [B, P, 8], effect_feats: [B, 5]
        B, P, _ = range_feats.shape
        pos_ids = torch.arange(P, device=range_feats.device)
        p_emb = self.param_mlp(range_feats) + self.param_pos(pos_ids).unsqueeze(0)
        # Mask-aware mean over active bounded parameters (fallback to zero if unbounded)
        active = range_feats[..., 0:1]  # [B, P, 1]
        denom = active.sum(dim=1).clamp(min=1.0)
        p_pool = (p_emb * active).sum(dim=1) / denom
        e_emb = self.effect_mlp(effect_feats)
        return self.out_norm(p_pool + e_emb)  # [B, d_model]


class CounterexampleEncoder(nn.Module):
    """V5-4: Encodes concrete Z3 `sat` counterexamples into a `d_model` CEGIS repair signal."""

    def __init__(self, d_model: int, ce_dim: int = CE_FEAT_DIM):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(ce_dim, d_model),
            nn.GELU(),
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model),
        )

    def forward(self, ce_feats: torch.Tensor) -> torch.Tensor:
        # ce_feats: [B, CE_FEAT_DIM] -> [B, d_model]
        has_ce = ce_feats[..., 0:1]
        return self.net(ce_feats) * has_ce


class ElasticLoopedV5Backbone(nn.Module):
    """Dynamic Looped AST-JEPA v5 with Elastic-Depth Shortcut Consistency & H-JEPA Patch Pooling."""

    def __init__(self, cfg: V5Config):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model, padding_idx=0)
        self.pos_emb = nn.Embedding(cfg.max_seq_len + 4, cfg.d_model)
        self.range_encoder = ParamRangeEncoder(cfg.d_model, max_params=cfg.max_params)
        self.ce_encoder = CounterexampleEncoder(cfg.d_model)

        self.in_norm = nn.LayerNorm(cfg.d_model)
        self.inject_norm = nn.LayerNorm(cfg.d_model)
        self.blocks = nn.ModuleList(
            [
                FastEncoderBlock(cfg.d_model, cfg.n_heads, cfg.d_ff, cfg.dropout)
                for _ in range(cfg.enc_shared_layers)
            ]
        )
        self.out_norm = nn.LayerNorm(cfg.d_model)
        self.patch_proj = nn.Linear(cfg.d_model * 2, cfg.d_model)

    def _run_loops(
        self,
        h0: torch.Tensor,
        key_padding_mask: torch.Tensor,
        num_loops: int,
        t_bptt: int = 4,
    ) -> torch.Tensor:
        # FastEncoderBlock uses SDPA boolean mask where True = allowed to attend
        attn_mask = (~key_padding_mask)[:, None, None, :]
        h = h0
        for step in range(num_loops):
            if self.training and num_loops > t_bptt and step == (num_loops - t_bptt):
                h = h.detach()
            h_in = self.inject_norm(h + h0)
            for blk in self.blocks:
                h_in = blk(h_in, attn_mask=attn_mask)
            h = h_in
        return self.out_norm(h)

    def _pool(self, h: torch.Tensor, mask_f: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """H-JEPA multi-scale pooling: global mean + hierarchical fixed-stride patch max-mean."""
        # mask_f: [B, L, 1] (1 for valid, 0 for pad)
        global_mean = (h * mask_f).sum(dim=1) / mask_f.sum(dim=1).clamp(min=1.0)
        # Patch-level max pooling across `patch_size` blocks (captures localized hot loops/branches!)
        B, L, D = h.shape
        ps = self.cfg.patch_size
        pad_rem = (ps - (L % ps)) % ps
        if pad_rem > 0:
            h_pad = F.pad(h, (0, 0, 0, pad_rem))
            m_pad = F.pad(mask_f, (0, 0, 0, pad_rem))
        else:
            h_pad, m_pad = h, mask_f
        num_patches = h_pad.shape[1] // ps
        hp = h_pad.view(B, num_patches, ps, D)
        mp = m_pad.view(B, num_patches, ps, 1)
        patch_valid = (mp.sum(dim=2) > 0).float()  # [B, P, 1]
        patch_means = (hp * mp).sum(dim=2) / mp.sum(dim=2).clamp(min=1.0)  # [B, P, D]
        patch_agg = (patch_means * patch_valid).sum(dim=1) / patch_valid.sum(dim=1).clamp(min=1.0)
        z = F.normalize(self.patch_proj(torch.cat([global_mean, patch_agg], dim=-1)), dim=-1)
        return z, patch_means

    def encode(
        self,
        tokens: torch.Tensor,
        range_feats: Optional[torch.Tensor] = None,
        effect_feats: Optional[torch.Tensor] = None,
        ce_feats: Optional[torch.Tensor] = None,
        num_loops: Optional[int] = None,
        return_dual_depth: bool = False,
    ) -> Dict[str, torch.Tensor]:
        B, L = tokens.shape
        device = tokens.device
        pos = torch.arange(L, device=device).unsqueeze(0)
        h0 = self.tok_emb(tokens) + self.pos_emb(pos)

        # Prepend Range+Effect conditioning token (position L) if provided
        cond_toks = []
        if range_feats is not None and effect_feats is not None:
            cond_toks.append(self.range_encoder(range_feats, effect_feats).unsqueeze(1))
        if ce_feats is not None:
            cond_toks.append(self.ce_encoder(ce_feats).unsqueeze(1))

        pad_mask = tokens == 0
        if cond_toks:
            c_cat = torch.cat(cond_toks, dim=1)
            h0 = torch.cat([c_cat, h0], dim=1)
            c_pad = torch.zeros((B, c_cat.shape[1]), dtype=torch.bool, device=device)
            pad_mask = torch.cat([c_pad, pad_mask], dim=1)

        h0 = self.in_norm(h0)
        mask_f = (~pad_mask).float().unsqueeze(-1)

        if return_dual_depth:
            h_fast = self._run_loops(h0, pad_mask, num_loops=self.cfg.enc_min_loops)
            h_deep = self._run_loops(h0, pad_mask, num_loops=self.cfg.enc_max_loops)
            z_fast, patches_fast = self._pool(h_fast, mask_f)
            z_deep, patches_deep = self._pool(h_deep, mask_f)
            # LoopFormer 2026 Elastic-Depth Shortcut Consistency Loss
            elastic_loss = F.mse_loss(z_fast, z_deep.detach())
            return {
                "z": z_deep,
                "z_fast": z_fast,
                "z_deep": z_deep,
                "patches": patches_deep,
                "elastic_loss": elastic_loss,
            }

        loops = num_loops if num_loops is not None else self.cfg.enc_min_loops
        h = self._run_loops(h0, pad_mask, num_loops=loops)
        z, patches = self._pool(h, mask_f)
        return {"z": z, "patches": patches}


class ActionConditionedPassJEPA(nn.Module):
    """Predicts post-pass latent `z_after` & cost delta given `(z_before, action_id)`,
    plus a `TacticPolicyHead` scoring which compiler tactic to apply to `z`.
    """

    def __init__(self, d_model: int = 384, num_actions: int = NUM_ACTIONS, cost_dims: int = 3):
        super().__init__()
        self.action_emb = nn.Embedding(num_actions, d_model)
        self.predictor = nn.Sequential(
            nn.LayerNorm(d_model * 2),
            nn.Linear(d_model * 2, d_model * 2),
            nn.GELU(),
            nn.Linear(d_model * 2, d_model),
        )
        self.delta_cost_head = nn.Sequential(
            nn.LayerNorm(d_model * 2),
            nn.Linear(d_model * 2, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, cost_dims),
        )
        self.tactic_policy = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, num_actions),
        )

    def predict_transition(
        self, z_before: torch.Tensor, action_ids: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        a = self.action_emb(action_ids)
        inp = torch.cat([z_before, a], dim=-1)
        edit_delta = self.predictor(inp)
        z_after = F.normalize(z_before + edit_delta, dim=-1)
        delta_cost = self.delta_cost_head(inp)
        return z_after, delta_cost

    def predict_residual_edit(
        self, z_before: torch.Tensor, action_ids: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Entry 15 fix: explicitly predict the residual edit vector `(z_after - z_before)`
        so localized single-pass rewrites aren't washed out by high identity cosine."""
        a = self.action_emb(action_ids)
        inp = torch.cat([z_before, a], dim=-1)
        edit_delta = self.predictor(inp)
        z_after = F.normalize(z_before + edit_delta, dim=-1)
        delta_cost = self.delta_cost_head(inp)
        return edit_delta, z_after, delta_cost

    def policy_logits(self, z: torch.Tensor) -> torch.Tensor:
        return self.tactic_policy(z)


class HardwareCostHeadV5(nn.Module):
    """V5-5: Predicts real x86-64 hardware metrics `[log1p(ns), log1p(bytes), log1p(ops)]`."""

    def __init__(self, d_model: int = 384, cost_dims: int = 3):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Dropout(0.05),
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, cost_dims),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.net(z)


class CegisRepairHead(nn.Module):
    """V5-4: Trained counterexample-conditioned latent repair predictor `(z_orig, z_fail, ce) -> z_fixed`."""

    def __init__(self, d_model: int = 384, ce_dim: int = CE_FEAT_DIM):
        super().__init__()
        self.ce_enc = CounterexampleEncoder(d_model, ce_dim=ce_dim)
        self.net = nn.Sequential(
            nn.LayerNorm(d_model * 3),
            nn.Linear(d_model * 3, d_model * 2),
            nn.GELU(),
            nn.Dropout(0.05),
            nn.Linear(d_model * 2, d_model),
        )

    def forward(
        self, z_orig: torch.Tensor, z_fail: torch.Tensor, ce_feats: torch.Tensor
    ) -> torch.Tensor:
        z_ce = self.ce_enc(ce_feats)
        delta = self.net(torch.cat([z_orig, z_fail, z_ce], dim=-1))
        return F.normalize(z_orig + delta, dim=-1)
