"""v5.5 Rootstock-1B-inspired 6 GB-VRAM CLIF-G-JEPA trainer.

Implements the arXiv:2612.45579 ``Rootstock-1B`` training recipe adapted to
``ClifGraphJepaModel``:

  * ``MuonHybridOptimizer``: pure-PyTorch Muon (momentum + 5-step
    Newton--Schulz orthogonalization) for hidden 2-D linear matrices, paired
    with AdamW (or 8-bit AdamW when ``bitsandbytes`` is installed) for
    embeddings, norms, biases, 1-D parameters and output heads.  Muon needs a
    single FP32 momentum buffer instead of AdamW's two, halving optimizer state
    on hidden matrices.
  * WSD schedule (linear warmup -> stable constant LR -> linear decay to 0.0)
    with automatic ``pre_decay`` checkpointing at the stable/decay boundary.
  * Weight EMA (``ModelEMA``, decay=0.999) evaluated and saved alongside the
    online weights.
  * Function-preserving CFG depth growth (``grow_clif_g_jepa_depth``): duplicate
    CFG graph-transformer layers with zero-initialised residual output
    projections, so the grown model is an exact identity continuation at step 0.
  * BF16 autocast, activation checkpointing, gradient accumulation, and peak
    VRAM telemetry (``torch.cuda.max_memory_allocated``).
  * Presets ``v55_local`` (d_model=256, 2 -> 4 CFG layers) and ``v55_384``
    (d_model=384, 2 -> 4 CFG layers ~15--20M params), plus ``--smoke`` mode
    (20 steps on small real slices of General CLIF + Milo all12, < 20s).
"""

from __future__ import annotations

import argparse
import copy
import contextlib
import json
import math
import os
import random
import shutil
import sys
import tempfile
import time
import types
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from model.clif_g_jepa import (
    NUM_ACTIONS_GRAPH,
    ClifGraphJepaConfig,
    ClifGraphJepaModel,
    ClifTokenizerV2,
    _benefit_loss,
    _cost_loss,
    _graph_example_from_records,
    _load_and_sample_program,
    _raw_block_count,
    _resolve_device,
    collate_graph_examples,
    evaluate_clif_g_jepa,
    load_clif_g_jepa_checkpoint,
    representation_health,
    save_clif_g_jepa_checkpoint,
)
from model.clif_jepa import ClifTokenizer, resolve_clif_dir
from model.clif_superopt import rewrite_clif_records, sha256_clif_hash

REPO_ROOT = Path(__file__).resolve().parent.parent
MAIN_REPO = Path("/home/joaogabriel/personal/programming/projects/ast-jepa")
DEFAULT_MILO_DATA_DIR = "data/milo_clif_132e1e6_all12"
FALLBACK_MILO_DATA_DIR = "data/milo_clif_3c83887_all12"
DEFAULT_GENERAL_JSONL = "data/general_clif_pilot/general_clif.jsonl"
DEFAULT_CKPT_OUT = "checkpoints/v5/clif_g_jepa_v55_rootstock.pt"

PRESETS: Dict[str, Dict[str, Any]] = {
    "v55_local": {
        "d_model": 256,
        "n_heads": 8,
        "d_ff": 512,
        "block_encoder_layers": 2,
        "cfg_layers": 2,
        "grow_extra_cfg_layers": 2,
        "max_block_tokens": 64,
        "max_blocks": 256,
    },
    "v55_384": {
        "d_model": 384,
        "n_heads": 8,
        "d_ff": 1536,
        "block_encoder_layers": 4,
        "cfg_layers": 2,
        "grow_extra_cfg_layers": 2,
        "max_block_tokens": 64,
        "max_blocks": 256,
    },
    "v56_512": {
        "d_model": 512,
        "n_heads": 8,
        "d_ff": 2048,
        "block_encoder_layers": 5,
        "cfg_layers": 3,
        "grow_extra_cfg_layers": 3,
        "max_block_tokens": 64,
        "max_blocks": 256,
    },
    "v56_640": {
        "d_model": 640,
        "n_heads": 10,
        "d_ff": 2560,
        "block_encoder_layers": 5,
        "cfg_layers": 3,
        "grow_extra_cfg_layers": 3,
        "max_block_tokens": 64,
        "max_blocks": 256,
    },
}


# ---------------------------------------------------------------------------
# Muon + AdamW hybrid optimizer
# ---------------------------------------------------------------------------

_MUON_EXCLUDE_NAME_HINTS = (
    "embedding",
    "emb.",
    ".emb",
    "_emb",
    "token_emb",
    "pos_emb",
    "pool",
    "pool_fn",
    "pool_hot",
    "pool_score",
    "head",
    "ratio_head",
    "cls_head",
)


def _is_output_or_embedding_module(name: str, module: nn.Module) -> bool:
    """Return True when ``module`` is an embedding or an output head."""
    if isinstance(module, nn.Embedding):
        return True
    if isinstance(module, nn.Linear):
        # Small output dimensionality = classification / regression / pooling
        # head (cost_dims=4, num_actions=11, scalar gates, 2/3-dim heads).
        if int(module.out_features) <= 16:
            return True
        lname = name.lower()
        if any(h in lname for h in _MUON_EXCLUDE_NAME_HINTS):
            return True
        # Residual transition predictor output projection (delta head).
        if lname.endswith("action_delta.predictor.4") or lname.endswith(
            "action_delta.predictor.4.weight"
        ):
            return True
    return False


def _is_muon_weight_tensor(name: str, param: torch.Tensor) -> bool:
    """Fallback tensor-only classifier for naked parameter lists."""
    if param.ndim != 2:
        return False
    if min(int(param.shape[0]), int(param.shape[1])) <= 16:
        return False
    lname = name.lower()
    if any(h in lname for h in _MUON_EXCLUDE_NAME_HINTS):
        return False
    return True


def partition_muon_params(
    model_or_named: Union[nn.Module, Iterable[Tuple[str, nn.Module]]],
) -> Dict[str, Any]:
    """Split parameters into Muon (2-D hidden linear weights) and AdamW groups.

    Returns a dict with ``muon_params``, ``adam_params``, ``muon_names``,
    ``adam_names`` and ``muon_params_by_name`` / ``adam_params_by_name``.
    """
    muon_params: List[nn.Parameter] = []
    adam_params: List[nn.Parameter] = []
    muon_names: List[str] = []
    adam_names: List[str] = []
    seen: set = set()
    if isinstance(model_or_named, nn.Module):
        named_modules = list(model_or_named.named_modules())
        param_owner: Dict[int, Tuple[str, nn.Module]] = {}
        for mod_name, module in named_modules:
            for p_name, p in module.named_parameters(recurse=False):
                full = f"{mod_name}.{p_name}" if mod_name else p_name
                param_owner[id(p)] = (full, module)
        for full, p in model_or_named.named_parameters():
            if id(p) in seen:
                continue
            seen.add(id(p))
            owner_full, owner_mod = param_owner.get(
                id(p), (full, model_or_named)
            )
            is_emb_or_head = _is_output_or_embedding_module(
                owner_full, owner_mod
            )
            if (
                p.ndim == 2
                and not isinstance(owner_mod, nn.Embedding)
                and not is_emb_or_head
            ):
                muon_params.append(p)
                muon_names.append(full)
            else:
                adam_params.append(p)
                adam_names.append(full)
    else:
        for name, p in model_or_named:
            if id(p) in seen:
                continue
            seen.add(id(p))
            if _is_muon_weight_tensor(name, p):
                muon_params.append(p)
                muon_names.append(name)
            else:
                adam_params.append(p)
                adam_names.append(name)
    return {
        "muon_params": muon_params,
        "adam_params": adam_params,
        "muon_names": muon_names,
        "adam_names": adam_names,
        "muon_params_by_name": dict(zip(muon_names, muon_params)),
        "adam_params_by_name": dict(zip(adam_names, adam_params)),
    }


def zeropower_via_newtonschulz5(
    G: torch.Tensor,
    steps: int = 5,
    eps: float = 1e-7,
) -> torch.Tensor:
    """Approximate orthogonalization ``U V^T`` of a 2-D matrix via Newton--Schulz.

    Computes in BF16 on CUDA (the Rootstock/Muon default) and FP32 on CPU for
    numerical safety, then casts back to the input dtype.
    """
    if G.ndim != 2:
        raise ValueError(f"Newton-Schulz expects a 2-D matrix, got {tuple(G.shape)}")
    orig_dtype = G.dtype
    compute_dtype = (
        torch.bfloat16
        if G.is_cuda and torch.cuda.is_bf16_supported()
        else torch.float32
    )
    X = G.to(dtype=compute_dtype, copy=True)
    transposed = False
    if X.shape[0] > X.shape[1]:
        X = X.T.contiguous()
        transposed = True
    X = X / (X.norm() + eps)
    a, b, c = 3.4445, -4.7750, 2.0315
    for _ in range(int(steps)):
        A = X @ X.T
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    if transposed:
        X = X.T.contiguous()
    return X.to(dtype=orig_dtype)


def _make_bitsandbytes_adamw(
    params: Sequence[torch.nn.Parameter],
    *,
    lr: float,
    betas: Tuple[float, float],
    eps: float,
    weight_decay: float,
) -> Optional[Any]:
    """Return ``bnb.optim.AdamW8bit`` if bitsandbytes is importable, else None."""
    if not params:
        return None
    try:
        import bitsandbytes as bnb  # type: ignore

        if not torch.cuda.is_available():
            return None
        opt = bnb.optim.AdamW8bit(
            list(params),
            lr=float(lr),
            betas=tuple(betas),
            eps=float(eps),
            weight_decay=float(weight_decay),
        )
        return opt
    except Exception:
        return None


class MuonHybridOptimizer(torch.optim.Optimizer):
    """Pure-PyTorch Muon + AdamW hybrid optimizer.

    * Hidden 2-D linear weight matrices use Muon: momentum buffer (1 FP32
      buffer) + Nesterov update + 5-step Newton--Schulz orthogonalization.
    * Embeddings, norms, biases, 1-D params and output heads use AdamW
      (``bitsandbytes.optim.AdamW8bit`` if installed, otherwise standard
      FP32 AdamW semantics implemented inline).
    """

    def __init__(
        self,
        params: Union[nn.Module, Iterable[Any]],
        lr: float = 3e-4,
        muon_lr: Optional[float] = None,
        momentum: float = 0.95,
        nesterov: bool = True,
        ns_steps: int = 5,
        weight_decay: float = 1e-2,
        adam_betas: Tuple[float, float] = (0.9, 0.999),
        adam_eps: float = 1e-8,
        use_8bit_adam: bool = True,
        muon_weight_decay: Optional[float] = None,
    ) -> None:
        lr = float(lr)
        if muon_lr is None:
            muon_lr = lr * 5.0
        muon_lr = float(muon_lr)
        if muon_weight_decay is None:
            muon_weight_decay = weight_decay
        self.muon_lr_default = muon_lr
        self.adam_lr_default = lr

        # Build param groups.
        if isinstance(params, nn.Module):
            parts = partition_muon_params(params)
            groups: List[Dict[str, Any]] = []
            if parts["muon_params"]:
                groups.append(
                    {
                        "params": parts["muon_params"],
                        "use_muon": True,
                        "lr": muon_lr,
                        "weight_decay": float(muon_weight_decay),
                    }
                )
            if parts["adam_params"]:
                groups.append(
                    {
                        "params": parts["adam_params"],
                        "use_muon": False,
                        "lr": lr,
                        "weight_decay": float(weight_decay),
                    }
                )
            if not groups:
                raise ValueError("MuonHybridOptimizer received a model with no params")
        else:
            raw = list(params)
            if not raw:
                raise ValueError("MuonHybridOptimizer received an empty parameter list")
            if isinstance(raw[0], dict):
                groups = []
                for g in raw:
                    g = dict(g)
                    g.setdefault("use_muon", False)
                    g.setdefault(
                        "lr", muon_lr if g["use_muon"] else lr
                    )
                    g.setdefault("weight_decay", float(weight_decay))
                    groups.append(g)
            else:
                muon_p: List[torch.nn.Parameter] = []
                adam_p: List[torch.nn.Parameter] = []
                for idx, p in enumerate(raw):
                    if _is_muon_weight_tensor(f"param_{idx}", p):
                        muon_p.append(p)
                    else:
                        adam_p.append(p)
                groups = []
                if muon_p:
                    groups.append(
                        {
                            "params": muon_p,
                            "use_muon": True,
                            "lr": muon_lr,
                            "weight_decay": float(muon_weight_decay),
                        }
                    )
                if adam_p:
                    groups.append(
                        {
                            "params": adam_p,
                            "use_muon": False,
                            "lr": lr,
                            "weight_decay": float(weight_decay),
                        }
                    )

        defaults = dict(
            lr=lr,
            weight_decay=float(weight_decay),
            momentum=float(momentum),
            nesterov=bool(nesterov),
            ns_steps=int(ns_steps),
            betas=tuple(adam_betas),
            eps=float(adam_eps),
            use_muon=False,
        )
        super().__init__(groups, defaults)

        # Optional bitsandbytes AdamW8bit for the AdamW partition.
        self._bnb_adam: Optional[Any] = None
        self._adam_param_group: Optional[Dict[str, Any]] = None
        for g in self.param_groups:
            if not g.get("use_muon", False):
                self._adam_param_group = g
                break
        if (
            use_8bit_adam
            and self._adam_param_group is not None
            and len(self._adam_param_group["params"]) > 0
        ):
            self._bnb_adam = _make_bitsandbytes_adamw(
                self._adam_param_group["params"],
                lr=float(self._adam_param_group["lr"]),
                betas=tuple(adam_betas),
                eps=float(adam_eps),
                weight_decay=float(self._adam_param_group["weight_decay"]),
            )
        self.using_bitsandbytes_adam = self._bnb_adam is not None

    def add_param_group(self, param_group: Dict[str, Any]) -> None:
        super().add_param_group(param_group)
        g = self.param_groups[-1]
        g.setdefault("base_lr", float(g["lr"]))
        g.setdefault("use_muon", False)

    def set_lr_scale(self, scale: float) -> None:
        """Set group LRs to ``base_lr * scale`` (used by the WSD schedule)."""
        scale = float(scale)
        for g in self.param_groups:
            base = float(g.get("base_lr", g["lr"]))
            g["lr"] = base * scale
        if self._bnb_adam is not None:
            for g in self._bnb_adam.param_groups:
                base = float(g.get("base_lr", self._adam_param_group["lr"]))
                g["lr"] = float(self._adam_param_group["lr"])
        self.current_lr_scale = scale

    def register_new_params(self, model: nn.Module) -> int:
        """Add newly inserted module parameters (e.g. depth growth) to groups."""
        existing: set = set()
        for g in self.param_groups:
            for p in g["params"]:
                existing.add(id(p))
        parts = partition_muon_params(model)
        new_muon = [p for p in parts["muon_params"] if id(p) not in existing]
        new_adam = [p for p in parts["adam_params"] if id(p) not in existing]
        # Track base LRs from group fields before adding.
        muon_group = next(
            (g for g in self.param_groups if g.get("use_muon", False)), None
        )
        adam_group = next(
            (g for g in self.param_groups if not g.get("use_muon", False)), None
        )
        added = 0
        if new_muon:
            if muon_group is not None:
                muon_group["params"].extend(new_muon)
            else:
                self.add_param_group(
                    {
                        "params": new_muon,
                        "use_muon": True,
                        "lr": self.muon_lr_default,
                        "base_lr": self.muon_lr_default,
                        "weight_decay": self.param_groups[0]["weight_decay"],
                    }
                )
            added += len(new_muon)
        if new_adam:
            if adam_group is not None:
                adam_group["params"].extend(new_adam)
            else:
                self.add_param_group(
                    {
                        "params": new_adam,
                        "use_muon": False,
                        "lr": self.adam_lr_default,
                        "base_lr": self.adam_lr_default,
                        "weight_decay": self.param_groups[0]["weight_decay"],
                    }
                )
            added += len(new_adam)
        if added and self._bnb_adam is not None and adam_group is not None:
            # Re-create bnb optimizer over all AdamW params; fall back cleanly.
            self._bnb_adam = _make_bitsandbytes_adamw(
                adam_group["params"],
                lr=float(adam_group["lr"]),
                betas=tuple(adam_group.get("betas", (0.9, 0.999))),
                eps=float(adam_group.get("eps", 1e-8)),
                weight_decay=float(adam_group["weight_decay"]),
            )
        return added

    @torch.no_grad()
    def step(self, closure: Optional[Any] = None) -> Optional[Any]:
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = float(group["lr"])
            wd = float(group.get("weight_decay", 0.0))
            if group.get("use_muon", False):
                momentum = float(group.get("momentum", 0.95))
                nesterov = bool(group.get("nesterov", True))
                ns_steps = int(group.get("ns_steps", 5))
                for p in group["params"]:
                    if p.grad is None:
                        continue
                    g = p.grad
                    if g.is_sparse:
                        g = g.coalesce().to_dense()
                    state = self.state[p]
                    if "momentum_buffer" not in state:
                        state["momentum_buffer"] = torch.zeros_like(
                            p, dtype=torch.float32
                        )
                    buf = state["momentum_buffer"]
                    g_f = g.detach().to(dtype=torch.float32, device=buf.device)
                    buf.mul_(momentum).add_(g_f)
                    if nesterov:
                        update = g_f.add(buf, alpha=momentum)
                    else:
                        update = buf.clone()
                    orth = zeropower_via_newtonschulz5(update, steps=ns_steps)
                    if orth.dtype != p.dtype:
                        orth = orth.to(dtype=p.dtype)
                    # Aspect-ratio update scaling from the Muon recipe.
                    scale = math.sqrt(max(1.0, float(p.shape[0]) / max(1, int(p.shape[1]))))
                    if wd != 0.0 and lr != 0.0:
                        p.mul_(1.0 - lr * wd)
                    if lr != 0.0:
                        p.add_(orth, alpha=-lr * scale)
            else:
                if self._bnb_adam is not None:
                    continue
                beta1, beta2 = group.get("betas", (0.9, 0.999))
                beta1 = float(beta1)
                beta2 = float(beta2)
                eps = float(group.get("eps", 1e-8))
                for p in group["params"]:
                    if p.grad is None:
                        continue
                    g = p.grad
                    state = self.state[p]
                    if "exp_avg" not in state:
                        state["exp_avg"] = torch.zeros_like(p, dtype=torch.float32)
                        state["exp_avg_sq"] = torch.zeros_like(
                            p, dtype=torch.float32
                        )
                        state["step"] = 0
                    state["step"] += 1
                    step_t = int(state["step"])
                    exp_avg = state["exp_avg"]
                    exp_avg_sq = state["exp_avg_sq"]
                    g_f = g.detach().to(dtype=torch.float32, device=exp_avg.device)
                    exp_avg.mul_(beta1).add_(g_f, alpha=1.0 - beta1)
                    exp_avg_sq.mul_(beta2).addcmul_(g_f, g_f, value=1.0 - beta2)
                    bc1 = 1.0 - beta1 ** step_t
                    bc2 = 1.0 - beta2 ** step_t
                    denom = (exp_avg_sq.sqrt() / math.sqrt(bc2)).add_(eps)
                    if wd != 0.0 and lr != 0.0:
                        p.mul_(1.0 - lr * wd)
                    if lr != 0.0:
                        p.addcdiv_(
                            exp_avg.to(dtype=p.dtype),
                            denom.to(dtype=p.dtype),
                            value=-(lr / bc1),
                        )

        if self._bnb_adam is not None and self._adam_param_group is not None:
            for g in self._bnb_adam.param_groups:
                g["lr"] = float(self._adam_param_group["lr"])
                g["weight_decay"] = float(self._adam_param_group["weight_decay"])
            self._bnb_adam.step()
        return loss


def build_muon_hybrid_optimizer(
    model: nn.Module,
    *,
    lr: float = 3e-4,
    muon_lr: Optional[float] = None,
    weight_decay: float = 1e-2,
    **kwargs: Any,
) -> MuonHybridOptimizer:
    """Convenience constructor for a ``ClifGraphJepaModel``."""
    return MuonHybridOptimizer(
        model,
        lr=lr,
        muon_lr=muon_lr,
        weight_decay=weight_decay,
        **kwargs,
    )


# ---------------------------------------------------------------------------
# Optimizer state memory telemetry
# ---------------------------------------------------------------------------


def _state_tensor_bytes(obj: Any) -> int:
    if isinstance(obj, torch.Tensor):
        return int(obj.numel()) * int(obj.element_size())
    return 0


def optimizer_state_bytes(opt: torch.optim.Optimizer) -> int:
    """Exact bytes held in ``opt.state`` tensors (FP32 buffers etc.)."""
    total = 0
    for state in opt.state.values():
        if isinstance(state, dict):
            for v in state.values():
                total += _state_tensor_bytes(v)
    bnb = getattr(opt, "_bnb_adam", None)
    if bnb is not None:
        for state in bnb.state.values():
            if isinstance(state, dict):
                for v in state.values():
                    total += _state_tensor_bytes(v)
    return int(total)


def fp32_adamw_state_bytes(params: Iterable[torch.nn.Parameter]) -> int:
    """Bytes a standard FP32 AdamW would allocate for ``params`` (2 buffers)."""
    n = 0
    seen: set = set()
    for p in params:
        if id(p) in seen:
            continue
        seen.add(id(p))
        n += int(p.numel())
    return int(n) * 2 * 4  # exp_avg + exp_avg_sq, FP32


def optimizer_state_memory_report(
    opt: torch.optim.Optimizer,
    model: nn.Module,
) -> Dict[str, Any]:
    """Compare actual hybrid optimizer state bytes to FP32 AdamW reference."""
    parts = partition_muon_params(model)
    all_params = parts["muon_params"] + parts["adam_params"]
    ref_total = fp32_adamw_state_bytes(all_params)
    ref_muon = fp32_adamw_state_bytes(parts["muon_params"])
    actual_total = optimizer_state_bytes(opt)
    actual_muon = 0
    for p in parts["muon_params"]:
        st = opt.state.get(p, {})
        if isinstance(st, dict):
            for v in st.values():
                actual_muon += _state_tensor_bytes(v)
    return {
        "actual_total_bytes": int(actual_total),
        "fp32_adamw_reference_total_bytes": int(ref_total),
        "total_state_ratio_vs_fp32_adamw": round(
            actual_total / max(ref_total, 1), 6
        ),
        "muon_2d_actual_bytes": int(actual_muon),
        "muon_2d_fp32_adamw_bytes": int(ref_muon),
        "muon_2d_ratio_vs_fp32_adamw": round(actual_muon / max(ref_muon, 1), 6),
        "muon_param_count": int(sum(p.numel() for p in parts["muon_params"])),
        "adam_param_count": int(sum(p.numel() for p in parts["adam_params"])),
        "muon_num_tensors": len(parts["muon_params"]),
        "adam_num_tensors": len(parts["adam_params"]),
        "using_bitsandbytes_adam": bool(
            getattr(opt, "using_bitsandbytes_adam", False)
        ),
    }


# ---------------------------------------------------------------------------
# WSD schedule + pre-decay boundary
# ---------------------------------------------------------------------------


def wsd_phase_boundaries(
    total_steps: int,
    warmup_frac: float = 0.05,
    decay_frac: float = 0.20,
) -> Dict[str, float]:
    """Return the WSD phase boundaries as fractional steps."""
    total = float(max(1, int(total_steps)))
    wf = max(0.0, min(0.99, float(warmup_frac)))
    df = max(0.0, min(0.99, float(decay_frac)))
    warmup_end = total * wf
    decay_start = total * (1.0 - df)
    return {
        "total_steps": total,
        "warmup_end": warmup_end,
        "decay_start": decay_start,
        "decay_steps": total * df,
    }


def wsd_lr_multiplier(
    step: float,
    total_steps: int,
    warmup_frac: float = 0.05,
    decay_frac: float = 0.20,
) -> float:
    """Warmup -> Stable -> Decay LR multiplier.

    * ``step <= 0`` -> ``0.0``
    * linear warmup ``0 -> 1`` over ``[0, warmup_frac * total_steps]``
    * constant ``1.0`` through the stable phase
    * linear decay ``1 -> 0`` over the final ``decay_frac * total_steps``
    * ``step >= total_steps`` -> ``0.0``
    """
    total = float(max(1, int(total_steps)))
    s = float(step)
    if s <= 0.0:
        return 0.0
    if s >= total:
        return 0.0
    wf = max(0.0, min(0.99, float(warmup_frac)))
    df = max(0.0, min(0.99, float(decay_frac)))
    warmup_end = total * wf
    if warmup_end > 0.0 and s < warmup_end:
        return max(0.0, min(1.0, s / warmup_end))
    decay_start = total * (1.0 - df)
    if df <= 0.0 or s <= decay_start:
        return 1.0
    return max(0.0, min(1.0, (total - s) / max(total - decay_start, 1e-12)))


# ---------------------------------------------------------------------------
# Weight EMA
# ---------------------------------------------------------------------------


class ModelEMA:
    """Exponential moving average of model parameters with eval/save helpers."""

    def __init__(
        self,
        model: nn.Module,
        decay: float = 0.999,
        device: Optional[Union[str, torch.device]] = None,
    ) -> None:
        self.decay = float(decay)
        self.device = torch.device(device) if device is not None else None
        self.shadow: Dict[str, torch.Tensor] = {}
        self.num_updates = 0
        self.sync_new_params(model)

    def _store(self, p: torch.Tensor) -> torch.Tensor:
        t = p.detach().to(dtype=torch.float32)
        if self.device is not None:
            t = t.to(self.device)
        return t.clone()

    @torch.no_grad()
    def sync_new_params(self, model: nn.Module) -> None:
        """Add shadow copies for any newly created parameters (depth growth)."""
        for name, p in model.named_parameters():
            if name not in self.shadow:
                self.shadow[name] = self._store(p)
            elif self.shadow[name].shape != p.shape:
                self.shadow[name] = self._store(p)

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        d = self.decay
        for name, p in model.named_parameters():
            if name not in self.shadow:
                self.shadow[name] = self._store(p)
                continue
            s = self.shadow[name]
            src = p.detach().to(dtype=torch.float32, device=s.device)
            s.mul_(d).add_(src, alpha=1.0 - d)
        self.num_updates += 1

    def state_dict(self) -> Dict[str, torch.Tensor]:
        return {k: v.detach().clone() for k, v in self.shadow.items()}

    def load_state_dict(self, state: Dict[str, torch.Tensor]) -> None:
        self.shadow = {
            k: v.detach().to(dtype=torch.float32, device=self.device).clone()
            if self.device is not None
            else v.detach().to(dtype=torch.float32).clone()
            for k, v in state.items()
        }

    @torch.no_grad()
    def copy_to(self, model: nn.Module) -> None:
        """Temporarily load EMA weights into ``model`` (for eval/saving)."""
        for name, p in model.named_parameters():
            if name in self.shadow:
                p.copy_(
                    self.shadow[name].to(device=p.device, dtype=p.dtype)
                )

    @contextlib.contextmanager
    def apply(self, model: nn.Module) -> Iterator[nn.Module]:
        """Context manager: evaluate with EMA weights and restore online ones."""
        backup = {
            k: v.detach().cpu().clone()
            for k, v in model.state_dict().items()
        }
        self.copy_to(model)
        try:
            yield model
        finally:
            cur_state = model.state_dict()
            restored = {
                k: backup[k].to(
                    device=cur_state[k].device, dtype=cur_state[k].dtype
                )
                if k in backup
                else cur_state[k]
                for k in cur_state
            }
            model.load_state_dict(restored, strict=True)


# ---------------------------------------------------------------------------
# Function-preserving depth growth
# ---------------------------------------------------------------------------


def _final_linear_in_sequential(seq: nn.Sequential) -> Optional[nn.Linear]:
    for m in reversed(list(seq.children())):
        if isinstance(m, nn.Linear):
            return m
    return None


def _zero_residual_outputs(layer: nn.Module) -> None:
    with torch.no_grad():
        out_proj = getattr(layer, "out_proj", None)
        if isinstance(out_proj, nn.Linear):
            out_proj.weight.zero_()
            if out_proj.bias is not None:
                out_proj.bias.zero_()
        ff = getattr(layer, "ff", None)
        if isinstance(ff, nn.Sequential):
            final_lin = _final_linear_in_sequential(ff)
            if final_lin is not None:
                final_lin.weight.zero_()
                if final_lin.bias is not None:
                    final_lin.bias.zero_()


def grow_clif_g_jepa_depth(
    model: ClifGraphJepaModel,
    extra_cfg_layers: int = 2,
) -> ClifGraphJepaModel:
    """Function-preserving CFG depth growth.

    Duplicates selected CFG ``GraphTransformerLayer`` blocks and zero-inits
    their residual output projections (attention ``out_proj`` and the final
    ``ff`` linear).  Appending an identity residual block preserves the exact
    forward computation at step 0 while remaining fully trainable.
    """
    extra = int(extra_cfg_layers)
    if extra <= 0:
        return model
    existing = list(model.cfg_layers)
    if not existing:
        raise ValueError("ClifGraphJepaModel has no cfg_layers to duplicate")
    n_existing = len(existing)
    new_layers: List[nn.Module] = []
    for i in range(extra):
        source = existing[i % n_existing]
        dup = copy.deepcopy(source)
        _zero_residual_outputs(dup)
        new_layers.append(dup)
    model.cfg_layers = nn.ModuleList(existing + new_layers)
    model.cfg.cfg_layers = len(model.cfg_layers)
    return model


@contextlib.contextmanager
def gradient_checkpointing_context(
    model: ClifGraphJepaModel,
    enabled: bool = True,
    *,
    checkpoint_block_encoder: bool = False,
) -> Iterator[ClifGraphJepaModel]:
    """Patch layer forwards with activation checkpointing during train step."""
    if not enabled:
        yield model
        return

    from torch.utils.checkpoint import checkpoint

    patched: List[Tuple[nn.Module, Any]] = []

    def _patch(layer: nn.Module) -> None:
        orig = layer.forward
        if getattr(orig, "_v55_ckpt_wrapped", False):
            return

        def wrapped(*args: Any, **kwargs: Any) -> Any:
            return checkpoint(
                orig, *args, use_reentrant=False, **kwargs
            )

        wrapped._v55_ckpt_wrapped = True  # type: ignore[attr-defined]
        layer.forward = types.MethodType(
            lambda self, *a, _w=wrapped, **kw: _w(*a, **kw), layer
        )
        patched.append((layer, orig))

    for layer in model.cfg_layers:
        _patch(layer)
    if checkpoint_block_encoder:
        be = getattr(model, "block_encoder", None)
        if be is not None and hasattr(be, "layers"):
            for layer in be.layers:
                _patch(layer)
    try:
        yield model
    finally:
        for layer, orig in patched:
            layer.forward = orig
            if hasattr(layer, "_v55_ckpt_orig_forward"):
                try:
                    delattr(layer, "_v55_ckpt_orig_forward")
                except Exception:
                    pass


# ---------------------------------------------------------------------------
# Presets / config / data loading
# ---------------------------------------------------------------------------


def make_v55_config(
    preset: str = "v55_local",
    *,
    overrides: Optional[Dict[str, Any]] = None,
) -> ClifGraphJepaConfig:
    if preset not in PRESETS:
        raise ValueError(
            f"Unknown preset {preset!r}; expected one of {sorted(PRESETS)}"
        )
    p = dict(PRESETS[preset])
    if overrides:
        p.update(overrides)
    return ClifGraphJepaConfig(
        vocab_size=512,
        d_model=int(p["d_model"]),
        n_heads=int(p["n_heads"]),
        d_ff=int(p["d_ff"]),
        block_encoder_layers=int(p["block_encoder_layers"]),
        cfg_layers=int(p["cfg_layers"]),
        max_block_tokens=int(p["max_block_tokens"]),
        max_blocks=int(p["max_blocks"]),
        dropout=0.05,
        num_actions=NUM_ACTIONS_GRAPH,
        cost_dims=4,
        idm_hidden=int(p["d_model"]),
        benefit_hidden=int(p["d_model"]),
    )


def _resolve_repo_file(rel: Union[str, Path]) -> Path:
    p = Path(rel)
    if p.is_absolute() and p.exists():
        return p
    for base in (Path.cwd(), REPO_ROOT, MAIN_REPO):
        cand = base / p
        if cand.exists():
            return cand
    raise FileNotFoundError(
        f"Could not resolve {rel!r} under cwd={Path.cwd()}, {REPO_ROOT}, {MAIN_REPO}"
    )


def _resolve_milo_data_dir(data_dir: Union[str, Path] = DEFAULT_MILO_DATA_DIR) -> Path:
    for cand in (data_dir, FALLBACK_MILO_DATA_DIR):
        try:
            return resolve_clif_dir(cand)
        except FileNotFoundError:
            p = _resolve_repo_file(Path(cand))
            if p.is_dir() and any(p.glob("*.jsonl")):
                return p
    return _resolve_repo_file(Path(data_dir))


def _load_general_records(
    max_n: int,
    *,
    max_tokens: int = 4000,
    max_blocks_filter: int = 128,
    seed: int = 42,
    path: Union[str, Path] = DEFAULT_GENERAL_JSONL,
) -> List[Dict[str, Any]]:
    """Deterministically reservoir-sample General CLIF JSONL records."""
    fp = _resolve_repo_file(path)
    rng = random.Random(int(seed) * 7919 + 17)
    seen: set = set()
    reservoir: List[Dict[str, Any]] = []
    eligible = 0
    with fp.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            ir = rec.get("clif_ir")
            if not ir:
                continue
            ir_s = str(ir).strip("\n")
            h = str(rec.get("clif_hash") or sha256_clif_hash(ir_s))
            if h in seen:
                continue
            seen.add(h)
            if len(ir_s.split()) > max_tokens:
                continue
            if _raw_block_count(ir_s) > max_blocks_filter:
                continue
            rec = dict(rec)
            rec["clif_hash"] = h
            rec.setdefault("program", f"general/{rec.get('source_domain', 'unknown')}")
            eligible += 1
            if len(reservoir) < max_n:
                reservoir.append(rec)
            else:
                j = rng.randint(0, eligible - 1)
                if j < max_n:
                    reservoir[j] = rec
    return reservoir


def _normalize_holdout_programs(
    holdout_programs: Union[str, Sequence[str], None],
) -> List[str]:
    if holdout_programs is None:
        return []
    if isinstance(holdout_programs, str):
        parts = holdout_programs.split(",")
    else:
        parts = list(holdout_programs)
    out: List[str] = []
    seen: set = set()
    for p in parts:
        s = str(p).strip()
        if s and s not in seen:
            seen.add(s)
            out.append(s)
    return out


def _record_matches_holdout(rec: Dict[str, Any], holdout_set: set) -> bool:
    if not holdout_set:
        return False
    program = str(rec.get("program", "") or "")
    source_domain = str(rec.get("source_domain", "") or "")
    for h in holdout_set:
        if program == h or (program and program.endswith("/" + h)):
            return True
        if source_domain == h:
            return True
    return False


def load_v55_records(
    *,
    preset: str = "v55_local",
    smoke: bool = False,
    max_general: Optional[int] = None,
    max_per_program: Optional[int] = None,
    max_tokens: int = 4000,
    max_blocks_filter: int = 128,
    seed: int = 42,
    verbose: bool = True,
    general_jsonl: Union[str, Path] = DEFAULT_GENERAL_JSONL,
    holdout_programs: Union[str, Sequence[str], None] = "",
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, Any]]:
    """Load small/real slices from General CLIF + Milo all12 corpora."""
    if smoke:
        max_general = int(max_general if max_general is not None else 32)
        max_per_program = int(
            max_per_program if max_per_program is not None else 1
        )
        max_tokens = min(max_tokens, 2500)
        max_blocks_filter = min(max_blocks_filter, 96)
    else:
        max_general = int(max_general if max_general is not None else 512)
        max_per_program = int(
            max_per_program if max_per_program is not None else 24
        )
    general_recs = _load_general_records(
        max_general,
        max_tokens=max_tokens,
        max_blocks_filter=max_blocks_filter,
        seed=seed,
        path=general_jsonl,
    )
    milo_dir = _resolve_milo_data_dir()
    milo_recs: List[Dict[str, Any]] = []
    files = sorted(milo_dir.glob("*.jsonl"))
    if not files:
        raise FileNotFoundError(f"No Milo *.jsonl under {milo_dir}")
    for fp in files:
        recs, _stats = _load_and_sample_program(
            fp,
            max_n=max_per_program,
            max_tokens=max_tokens,
            max_blocks_filter=max_blocks_filter,
            seed=seed,
        )
        milo_recs.extend(recs)
    all_recs: List[Dict[str, Any]] = []
    seen: set = set()
    for r in general_recs + milo_recs:
        h = str(r["clif_hash"])
        if h in seen:
            continue
        seen.add(h)
        all_recs.append(r)
    info = {
        "general_records": len(general_recs),
        "milo_records": len(milo_recs),
        "total_records": len(all_recs),
        "max_general": max_general,
        "max_per_program": max_per_program,
        "max_tokens": max_tokens,
        "max_blocks_filter": max_blocks_filter,
        "milo_dir": str(milo_dir),
        "general_jsonl": str(general_jsonl),
    }
    holdout_list = _normalize_holdout_programs(holdout_programs)
    holdout_set = set(holdout_list)
    if verbose:
        print(
            f"[v55] loaded records: general={len(general_recs)} "
            f"milo={len(milo_recs)} total={len(all_recs)}"
            + (
                f" holdout_programs={holdout_list}"
                if holdout_list
                else ""
            ),
            flush=True,
        )
    # Strict zero-leakage OOD program/domain holdout first: every matching
    # record is routed 100% to val_recs and NEVER enters train_recs.
    train_recs: List[Dict[str, Any]] = []
    val_recs: List[Dict[str, Any]] = []
    holdout_val_count = 0
    matched_holdout: List[Dict[str, Any]] = []
    for r in all_recs:
        if _record_matches_holdout(r, holdout_set):
            matched_holdout.append(r)
    matched_ids = {id(r) for r in matched_holdout}
    for r in matched_holdout:
        val_recs.append(r)
        holdout_val_count += 1
    # Deterministic 85/15 hash split on the remaining records.
    for r in all_recs:
        if id(r) in matched_ids:
            continue
        u = int(
            hashlib_sha256_int(f"v55-split:{int(seed)}:{r['clif_hash']}")
        )
        if u % 100 < 15 and len(all_recs) >= 8:
            val_recs.append(r)
        else:
            train_recs.append(r)
    if not train_recs:
        # Never leak held-out records into train; only degenerate corpora
        # consisting entirely of holdout records fall back to all_recs.
        train_recs = all_recs
    if not val_recs:
        val_recs = train_recs[: max(1, min(8, len(train_recs)))]
    info["holdout_programs"] = holdout_list
    info["holdout_val_count"] = int(holdout_val_count)
    info["train_records"] = len(train_recs)
    info["val_records"] = len(val_recs)
    return train_recs, val_recs, info


def hashlib_sha256_int(text: str) -> int:
    import hashlib

    return int(hashlib.sha256(text.encode("utf-8")).hexdigest()[:12], 16)


def _rewrite_records_via_rust(
    records: Sequence[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Rewrite records with the fast Rust ``verifier clif-opt`` engine.

    Returns the exact per-record dict shape expected by
    ``_graph_example_from_records`` (``clif_ir``, ``rewrites_applied``,
    ``branches_removed``, ``loads_removed``), preserving input order.
    """
    from model.clif_g_jepa_selector import (
        resolve_verifier_bin,
        rewrite_with_rust_clif_opt,
    )

    resolve_verifier_bin()
    tmp_root: Optional[Path] = Path("/storage/tmp/v55_rust_rw")
    try:
        tmp_root.mkdir(parents=True, exist_ok=True)
    except OSError:
        tmp_root = None
    tmp_dir = Path(
        tempfile.mkdtemp(
            prefix="v55_rw_", dir=str(tmp_root) if tmp_root is not None else None
        )
    )
    try:
        in_path = tmp_dir / "in.jsonl"
        out_path = tmp_dir / "out.jsonl"
        with in_path.open("w", encoding="utf-8") as f:
            for i, r in enumerate(records):
                payload = {
                    "fn_id": r.get("fn_id", i),
                    "name": str(r.get("name", "")),
                    "clif_hash": str(r.get("clif_hash", "")),
                    "clif_ir": str(r.get("clif_ir", "")),
                }
                f.write(json.dumps(payload, ensure_ascii=False) + "\n")
        rewrite_with_rust_clif_opt(in_path, out_path)
        rewrites: List[Dict[str, Any]] = []
        with out_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                d = json.loads(line)
                rewrites.append(
                    {
                        "clif_ir": str(d.get("clif_ir", "")),
                        "rewrites_applied": list(
                            d.get("rewrites_applied", []) or []
                        ),
                        "branches_removed": int(d.get("branches_removed", 0) or 0),
                        "loads_removed": int(d.get("loads_removed", 0) or 0),
                    }
                )
        if len(rewrites) != len(records):
            raise RuntimeError(
                f"Rust clif-opt returned {len(rewrites)} records for "
                f"{len(records)} inputs"
            )
        return rewrites
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def _record_code_bytes(rec: Dict[str, Any]) -> float:
    """Prefer exact positive ``code_bytes`` over ``est_code_bytes``."""
    exact = rec.get("code_bytes")
    if exact is not None:
        try:
            v = float(exact)
            if v > 0.0:
                return v
        except (TypeError, ValueError):
            pass
    try:
        return float(rec.get("est_code_bytes", 0.0) or 0.0)
    except (TypeError, ValueError):
        return 0.0


def build_v55_examples(
    records: Sequence[Dict[str, Any]],
    tokenizer: ClifTokenizerV2,
    flat_tokenizer: ClifTokenizer,
    *,
    use_rewrites: bool = False,
    use_rust_rewrites: bool = False,
    max_block_tokens: int = 64,
) -> List[Dict[str, Any]]:
    """Build CLIF-G-JEPA graph examples (optionally with real rewrites)."""
    if not records:
        return []
    if use_rewrites:
        rewrites: Optional[List[Dict[str, Any]]] = None
        if use_rust_rewrites:
            try:
                rewrites = _rewrite_records_via_rust(list(records))
            except Exception as e:
                print(
                    f"[v55] Rust clif-opt rewrite unavailable ({e}); "
                    "falling back to Python rewrite_clif_records",
                    flush=True,
                )
                rewrites = None
        if rewrites is None:
            rewrites = rewrite_clif_records(list(records), workers=None)
    else:
        rewrites = [
            {
                "clif_ir": str(r.get("clif_ir", "")),
                "rewrites_applied": [],
                "branches_removed": 0,
                "loads_removed": 0,
            }
            for r in records
        ]
    examples: List[Dict[str, Any]] = []
    for rec, rw in zip(records, rewrites):
        ex = _graph_example_from_records(
            rec,
            rw,
            tokenizer,
            flat_tokenizer,
            max_block_tokens=max_block_tokens,
        )
        if "source_domain" in rec:
            ex["program"] = f"general/{rec.get('source_domain', 'unknown')}"
            try:
                ex["cost_target"] = [
                    math.log1p(max(0.0, _record_code_bytes(rec))),
                    math.log1p(max(0.0, float(rec.get("num_insts", 0) or 0))),
                    math.log1p(max(0.0, float(rec.get("num_branches", 0) or 0))),
                    math.log1p(max(0.0, float(rec.get("mca_cycles", 0.0) or 0.0))),
                ]
            except Exception:
                pass
        examples.append(ex)
    return examples


# ---------------------------------------------------------------------------
# Training step / loop
# ---------------------------------------------------------------------------


def _forward_model(model: ClifGraphJepaModel, bi: Dict[str, Any]) -> Dict[str, Any]:
    return model(
        chunk_tokens=bi["chunk_tokens"],
        chunk_block_row=bi["chunk_block_row"],
        num_valid_blocks=bi["num_valid_blocks"],
        block_features=bi["block_features"],
        edge_types=bi["edge_types"],
        same_loop=bi["same_loop"],
        backedge=bi["backedge"],
        block_mask=bi["block_mask"],
    )


def _compute_micro_loss(
    model: ClifGraphJepaModel,
    batch: Sequence[Dict[str, Any]],
    device: torch.device,
    pos_weight: torch.Tensor,
    idm_loss_fn: nn.Module,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    action_vec = torch.tensor(
        [ex["action_vec_v4"] for ex in batch],
        dtype=torch.float32,
        device=device,
    )
    cost_target = torch.tensor(
        [ex["cost_target"] for ex in batch],
        dtype=torch.float32,
        device=device,
    )
    benefit_target = torch.tensor(
        [ex["benefit_target"] for ex in batch],
        dtype=torch.float32,
        device=device,
    )
    orig_inputs = collate_graph_examples(
        batch,
        graph_key="graph_orig",
        device=device,
        max_block_tokens=model.cfg.max_block_tokens,
    )
    out = _forward_model(model, orig_inputs)
    z_orig = out["z"]
    loss_smooth, loss_rank = _cost_loss(out["cost"], cost_target)
    loss_benefit = _benefit_loss(
        out["benefit"], benefit_target, pos_weight=pos_weight
    )
    loss = loss_smooth + 0.5 * loss_rank + loss_benefit
    vreg = model.vicreg(z_orig)
    loss_vicreg = vreg["variance"] + vreg["covariance"]
    loss_jepa = torch.zeros((), dtype=torch.float32, device=device)
    loss_idm = torch.zeros((), dtype=torch.float32, device=device)
    changed_pos = [
        j
        for j, ex in enumerate(batch)
        if ex["changed"] and sum(ex["action_vec_v4"]) > 0.0
    ]
    if changed_pos:
        changed_examples = [batch[j] for j in changed_pos]
        rw_inputs = collate_graph_examples(
            changed_examples,
            graph_key="graph_rw",
            device=device,
            max_block_tokens=model.cfg.max_block_tokens,
        )
        with torch.no_grad():
            rw_enc = model.encode(
                chunk_tokens=rw_inputs["chunk_tokens"],
                chunk_block_row=rw_inputs["chunk_block_row"],
                num_valid_blocks=rw_inputs["num_valid_blocks"],
                block_features=rw_inputs["block_features"],
                edge_types=rw_inputs["edge_types"],
                same_loop=rw_inputs["same_loop"],
                backedge=rw_inputs["backedge"],
                block_mask=rw_inputs["block_mask"],
            )
            z_rw_t = rw_enc["z"].detach()
        ch_idx = torch.tensor(changed_pos, dtype=torch.long, device=device)
        z_orig_c = z_orig.index_select(0, ch_idx)
        act_c = action_vec.index_select(0, ch_idx)
        delta, z_pred = model.action_delta(z_orig_c, act_c)
        cos_loss = (1.0 - F.cosine_similarity(z_pred, z_rw_t)).mean()
        mse_loss = F.mse_loss(z_pred, z_rw_t)
        true_delta = z_rw_t - z_orig_c.detach()
        delta_mse = F.mse_loss(delta, true_delta)
        active_delta = true_delta.norm(dim=-1) > 1e-5
        if bool(active_delta.any().item()):
            delta_dir = (
                1.0
                - F.cosine_similarity(
                    delta[active_delta], true_delta[active_delta]
                )
            ).mean()
        else:
            delta_dir = delta.sum() * 0.0
        loss_jepa = (
            2.0 * cos_loss + 0.25 * mse_loss + 0.1 * delta_mse + 0.1 * delta_dir
        )
        idm_logits = model.idm(z_orig_c, z_rw_t)
        loss_idm = idm_loss_fn(idm_logits, act_c)
    total = loss + 0.8 * loss_jepa + 1.0 * loss_idm + 2.0 * loss_vicreg
    comps = {
        "loss": float(total.detach().item()),
        "cost": float(loss_smooth.detach().item()),
        "rank": float(loss_rank.detach().item()),
        "benefit": float(loss_benefit.detach().item()),
        "jepa": float(loss_jepa.detach().item()),
        "idm": float(loss_idm.detach().item()),
        "vicreg": float(loss_vicreg.detach().item()),
    }
    return total, comps


def _build_labels(
    train_examples: Sequence[Dict[str, Any]],
    device: torch.device,
) -> Tuple[torch.Tensor, nn.Module]:
    hi_train = np.array(
        [ex["benefit_target"][2] for ex in train_examples], dtype=np.float64
    )
    n_pos = float(hi_train.sum())
    n_neg = float(len(hi_train) - n_pos)
    pos_weight_val = min(8.0, max(0.25, n_neg / max(n_pos, 1.0)))
    pos_weight = torch.tensor([pos_weight_val], dtype=torch.float32, device=device)
    changed_labels = (
        np.array(
            [ex["action_vec_v4"] for ex in train_examples if ex["changed"]],
            dtype=np.float64,
        )
        if any(ex["changed"] for ex in train_examples)
        else np.zeros((1, NUM_ACTIONS_GRAPH))
    )
    pos_c = changed_labels.sum(axis=0)
    neg_c = changed_labels.shape[0] - pos_c
    idm_pw = np.clip(neg_c / np.maximum(pos_c, 1.0), 0.25, 8.0)
    action_pos_weight = torch.tensor(
        idm_pw, dtype=torch.float32, device=device
    )
    idm_loss_fn = nn.BCEWithLogitsLoss(pos_weight=action_pos_weight)
    return pos_weight, idm_loss_fn


@torch.no_grad()
def _eval_with_ema(
    model: ClifGraphJepaModel,
    ema: ModelEMA,
    examples: Sequence[Dict[str, Any]],
    device: torch.device,
    batch_size: int = 8,
) -> Dict[str, Any]:
    with ema.apply(model):
        model.eval()
        metrics = evaluate_clif_g_jepa(
            model, examples, device=device, batch_size=batch_size
        )
    return metrics


def train_v55_rootstock(
    model: ClifGraphJepaModel,
    train_examples: Sequence[Dict[str, Any]],
    val_examples: Sequence[Dict[str, Any]],
    tokenizer: ClifTokenizerV2,
    *,
    total_steps: int = 20,
    batch_size: int = 4,
    grad_accum: int = 1,
    lr: float = 3e-4,
    muon_lr: Optional[float] = None,
    weight_decay: float = 1e-2,
    warmup_frac: float = 0.05,
    decay_frac: float = 0.20,
    growth_step: Optional[int] = None,
    extra_cfg_layers: int = 2,
    ema_decay: float = 0.999,
    use_bf16: bool = True,
    grad_checkpointing: bool = True,
    checkpoint_block_encoder: bool = False,
    device: Optional[Union[str, torch.device]] = "auto",
    seed: int = 42,
    ckpt_out: Optional[Union[str, Path]] = None,
    ema_ckpt_out: Optional[Union[str, Path]] = None,
    pre_decay_ckpt_out: Optional[Union[str, Path]] = None,
    log_every: Optional[int] = None,
    verbose: bool = True,
) -> Dict[str, Any]:
    """Run the v5.5 Rootstock training loop with WSD, Muon, EMA and growth."""
    if not train_examples:
        raise ValueError("Cannot train v5.5 on an empty train split")
    t0 = time.perf_counter()
    dev = _resolve_device(device)
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)
    model = model.to(dev)
    total_steps = int(total_steps)
    batch_size = max(1, int(batch_size))
    grad_accum = max(1, int(grad_accum))
    bs = min(batch_size, len(train_examples))
    if growth_step is None:
        growth_step = max(1, total_steps // 2)
    growth_step = int(growth_step)
    log_every = int(log_every) if log_every is not None else max(1, total_steps // 5)

    opt = build_muon_hybrid_optimizer(
        model,
        lr=lr,
        muon_lr=muon_lr,
        weight_decay=weight_decay,
    )
    init_mem_report = optimizer_state_memory_report(opt, model)
    ema = ModelEMA(model, decay=ema_decay)
    pos_weight, idm_loss_fn = _build_labels(train_examples, dev)
    gen = torch.Generator(device=dev)
    gen.manual_seed(seed)

    boundaries = wsd_phase_boundaries(total_steps, warmup_frac, decay_frac)
    pre_decay_step = int(math.floor(boundaries["decay_start"] + 1e-9))
    pre_decay_saved = False
    grown = False
    growth_info: Dict[str, Any] = {}

    ckpt_path = Path(ckpt_out) if ckpt_out is not None else None
    ema_path = (
        Path(ema_ckpt_out)
        if ema_ckpt_out is not None
        else (ckpt_path.with_name(ckpt_path.stem + "_ema.pt") if ckpt_path else None)
    )
    pre_decay_path = (
        Path(pre_decay_ckpt_out)
        if pre_decay_ckpt_out is not None
        else (
            ckpt_path.with_name(ckpt_path.stem + "_pre_decay.pt")
            if ckpt_path
            else None
        )
    )

    def _save(tag_path: Optional[Path], phase: str, step: int, use_ema: bool = False) -> None:
        if tag_path is None:
            return
        meta = {
            "trainer": "v55_rootstock",
            "phase": phase,
            "step": int(step),
            "total_steps": int(total_steps),
            "preset": getattr(model, "_v55_preset", "custom"),
            "optimizer_memory": optimizer_state_memory_report(opt, model),
            "ema_decay": float(ema_decay),
            "ema_weights": bool(use_ema),
            "cfg_layers": int(len(model.cfg_layers)),
        }
        if use_ema:
            with ema.apply(model):
                save_clif_g_jepa_checkpoint(
                    tag_path, model, tokenizer, metadata=meta
                )
        else:
            save_clif_g_jepa_checkpoint(tag_path, model, tokenizer, metadata=meta)

    last_losses: Dict[str, float] = {}
    last_health: Dict[str, float] = {}
    ema_eval: Dict[str, Any] = {}
    online_eval: Dict[str, Any] = {}

    if pre_decay_step <= 0 and pre_decay_path is not None:
        _save(pre_decay_path, "pre_decay", 0, use_ema=False)
        pre_decay_saved = True

    autocast_enabled = bool(use_bf16 and dev.type == "cuda")
    autocast_dtype = torch.bfloat16 if autocast_enabled else torch.float32

    for step in range(1, total_steps + 1):
        # ---- Function-preserving depth growth ----------------------------
        if (
            not grown
            and int(extra_cfg_layers) > 0
            and growth_step > 0
            and step == growth_step
        ):
            before = len(model.cfg_layers)
            grow_clif_g_jepa_depth(model, extra_cfg_layers=int(extra_cfg_layers))
            if dev.type == "cuda":
                torch.cuda.empty_cache()
            added = opt.register_new_params(model)
            ema.sync_new_params(model)
            grown = True
            growth_info = {
                "step": int(step),
                "before_cfg_layers": int(before),
                "after_cfg_layers": int(len(model.cfg_layers)),
                "added_params_to_optimizer": int(added),
            }
            if verbose:
                print(
                    f"[v55] depth growth at step {step}: "
                    f"cfg_layers {before} -> {len(model.cfg_layers)} "
                    f"(optimizer +{added} params)",
                    flush=True,
                )

        mult = wsd_lr_multiplier(
            step, total_steps, warmup_frac=warmup_frac, decay_frac=decay_frac
        )
        opt.set_lr_scale(mult)
        opt.zero_grad(set_to_none=True)
        step_loss_sum = 0.0
        step_comps: Dict[str, float] = {
            "loss": 0.0,
            "cost": 0.0,
            "rank": 0.0,
            "benefit": 0.0,
            "jepa": 0.0,
            "idm": 0.0,
            "vicreg": 0.0,
        }
        model.train()
        for _micro in range(grad_accum):
            idx = torch.randint(0, len(train_examples), (bs,), generator=gen, device=dev)
            batch = [train_examples[int(i)] for i in idx.tolist()]
            with gradient_checkpointing_context(
                model,
                enabled=bool(grad_checkpointing),
                checkpoint_block_encoder=bool(checkpoint_block_encoder),
            ):
                with torch.amp.autocast(
                    device_type=dev.type,
                    dtype=autocast_dtype,
                    enabled=autocast_enabled,
                ):
                    loss, comps = _compute_micro_loss(
                        model, batch, dev, pos_weight, idm_loss_fn
                    )
                (loss / grad_accum).backward()
            step_loss_sum += comps["loss"]
            for k in step_comps:
                step_comps[k] += comps[k] / grad_accum
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        ema.update(model)
        last_losses = step_comps
        if step == 1 or step % log_every == 0 or step == total_steps:
            last_health = representation_health(
                torch.randn(max(32, bs * 8), model.cfg.d_model)
            )
            if verbose:
                vram = (
                    torch.cuda.max_memory_allocated(dev) / (1024.0 ** 2)
                    if dev.type == "cuda"
                    else 0.0
                )
                mem = optimizer_state_memory_report(opt, model)
                print(
                    f"  [v55 step {step:4d}/{total_steps}] "
                    f"lr_mult={mult:.3f} loss={last_losses['loss']:.3f} "
                    f"cost={last_losses['cost']:.3f} "
                    f"benefit={last_losses['benefit']:.3f} "
                    f"jepa={last_losses['jepa']:.3f} "
                    f"idm={last_losses['idm']:.3f} "
                    f"vicreg={last_losses['vicreg']:.3f} "
                    f"state_bytes={mem['actual_total_bytes']} "
                    f"(fp32_adamw={mem['fp32_adamw_reference_total_bytes']}, "
                    f"ratio={mem['total_state_ratio_vs_fp32_adamw']:.3f}, "
                    f"muon_2d_ratio={mem['muon_2d_ratio_vs_fp32_adamw']:.3f}) "
                    f"peak_vram={vram:.1f}MiB "
                    f"elapsed={time.perf_counter()-t0:.2f}s",
                    flush=True,
                )

        # ---- Pre-decay checkpoint right before linear decay ---------------
        if (
            not pre_decay_saved
            and decay_frac > 0.0
            and 0 < pre_decay_step <= total_steps
            and step == pre_decay_step
        ):
            if pre_decay_path is not None:
                _save(pre_decay_path, "pre_decay", step, use_ema=False)
            pre_decay_saved = True
            if verbose:
                print(
                    f"[v55] saved pre_decay checkpoint at step {step} "
                    f"(decay starts next step)",
                    flush=True,
                )

    # Final evaluations: online + EMA weights on the same eval examples.
    eval_examples = list(val_examples)
    if not eval_examples:
        eval_examples = list(train_examples[: min(32, len(train_examples))])
    # For robustness of representation health with very small smoke slices,
    # evaluate on at least 16 examples when available.
    if len(eval_examples) < 16 and len(train_examples) > len(eval_examples):
        extra = [e for e in train_examples if e not in eval_examples]
        eval_examples = eval_examples + extra[: 16 - len(eval_examples)]
    model.eval()
    online_eval = evaluate_clif_g_jepa(
        model, eval_examples, device=dev, batch_size=min(8, len(eval_examples))
    )
    ema_eval = _eval_with_ema(
        model, ema, eval_examples, dev, batch_size=min(8, len(eval_examples))
    )

    if pre_decay_path is not None and not pre_decay_saved:
        _save(pre_decay_path, "pre_decay", total_steps, use_ema=False)
        pre_decay_saved = True
    if ckpt_path is not None:
        _save(ckpt_path, "final", total_steps, use_ema=False)
    if ema_path is not None:
        _save(ema_path, "final_ema", total_steps, use_ema=True)

    final_mem_report = optimizer_state_memory_report(opt, model)
    peak_vram_mib = (
        float(torch.cuda.max_memory_allocated(dev) / (1024.0 ** 2))
        if dev.type == "cuda"
        else 0.0
    )
    summary: Dict[str, Any] = {
        "trainer": "v55_rootstock",
        "preset": getattr(model, "_v55_preset", "custom"),
        "device": str(dev),
        "total_steps": int(total_steps),
        "batch_size": int(batch_size),
        "grad_accum": int(grad_accum),
        "effective_batch_size": int(batch_size * grad_accum),
        "use_bf16": bool(autocast_enabled),
        "grad_checkpointing": bool(grad_checkpointing),
        "ema_decay": float(ema_decay),
        "wsd": {
            "warmup_frac": float(warmup_frac),
            "decay_frac": float(decay_frac),
            "boundaries": boundaries,
            "pre_decay_step": int(pre_decay_step),
        },
        "growth": growth_info,
        "params_total": int(sum(p.numel() for p in model.parameters())),
        "cfg_layers_final": int(len(model.cfg_layers)),
        "optimizer_memory_init": init_mem_report,
        "optimizer_memory_final": final_mem_report,
        "optimizer_state_bytes": int(final_mem_report["actual_total_bytes"]),
        "fp32_adamw_reference_bytes": int(
            final_mem_report["fp32_adamw_reference_total_bytes"]
        ),
        "last_losses": last_losses,
        "online_eval": online_eval,
        "ema_eval": ema_eval,
        "dead_dims_frac": float(ema_eval.get("dead_dims_frac", 1.0)),
        "online_dead_dims_frac": float(online_eval.get("dead_dims_frac", 1.0)),
        "peak_vram_mib": round(peak_vram_mib, 3),
        "checkpoint": str(ckpt_path) if ckpt_path else None,
        "ema_checkpoint": str(ema_path) if ema_path else None,
        "pre_decay_checkpoint": str(pre_decay_path) if pre_decay_path else None,
        "elapsed_s": round(time.perf_counter() - t0, 3),
    }
    if verbose:
        print(
            f"[v55] done steps={total_steps} peak_vram={peak_vram_mib:.1f}MiB "
            f"optimizer_state_bytes={final_mem_report['actual_total_bytes']} "
            f"vs_fp32_adamw_bytes={final_mem_report['fp32_adamw_reference_total_bytes']} "
            f"total_ratio={final_mem_report['total_state_ratio_vs_fp32_adamw']:.3f} "
            f"muon_2d_ratio={final_mem_report['muon_2d_ratio_vs_fp32_adamw']:.3f} "
            f"dead_dims(ema)={summary['dead_dims_frac']:.4f} "
            f"dead_dims(online)={summary['online_dead_dims_frac']:.4f} "
            f"elapsed={summary['elapsed_s']:.2f}s",
            flush=True,
        )
    return summary


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="v5.5 Rootstock-1B-inspired CLIF-G-JEPA trainer"
    )
    parser.add_argument(
        "--preset", choices=sorted(PRESETS), default="v55_local"
    )
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--grad-accum", type=int, default=None)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--muon-lr", type=float, default=None)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--warmup-frac", type=float, default=0.05)
    parser.add_argument("--decay-frac", type=float, default=0.20)
    parser.add_argument("--growth-step", type=int, default=None)
    parser.add_argument("--extra-cfg-layers", type=int, default=None)
    parser.add_argument("--ema-decay", type=float, default=0.999)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", type=str, default=None)
    parser.add_argument("--ckpt-out", type=str, default=None)
    parser.add_argument("--no-bf16", action="store_true")
    parser.add_argument("--no-grad-checkpointing", action="store_true")
    parser.add_argument("--checkpoint-block-encoder", action="store_true")
    parser.add_argument("--max-general", type=int, default=None)
    parser.add_argument("--max-per-program", type=int, default=None)
    parser.add_argument(
        "--general-jsonl", type=str, default=DEFAULT_GENERAL_JSONL
    )
    parser.add_argument("--holdout-programs", type=str, default="")
    parser.add_argument("--rewrites", action="store_true")
    parser.add_argument("--rust-rewrites", action="store_true")
    parser.add_argument("--skip-score", action="store_true")
    parser.add_argument("--quiet", action="store_true")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _parse_args(argv)
    verbose = not args.quiet
    smoke = bool(args.smoke)
    steps = int(args.steps if args.steps is not None else (20 if smoke else 1000))
    batch_size = int(
        args.batch_size if args.batch_size is not None else (4 if smoke else 8)
    )
    grad_accum = int(
        args.grad_accum if args.grad_accum is not None else (1 if smoke else 2)
    )
    extra_cfg_layers = int(
        args.extra_cfg_layers
        if args.extra_cfg_layers is not None
        else PRESETS[args.preset]["grow_extra_cfg_layers"]
    )
    growth_step = int(
        args.growth_step
        if args.growth_step is not None
        else (max(1, steps // 2) if smoke else max(1, steps // 2))
    )
    dev = _resolve_device(None if str(args.device).lower() == "auto" else args.device)
    cfg = make_v55_config(args.preset)
    model = ClifGraphJepaModel(cfg).to(dev)
    model._v55_preset = args.preset  # type: ignore[attr-defined]
    if verbose:
        n_params = sum(p.numel() for p in model.parameters())
        print(
            f"[v55] preset={args.preset} device={dev} params={n_params:,} "
            f"d_model={cfg.d_model} cfg_layers={cfg.cfg_layers}->"
            f"{cfg.cfg_layers + extra_cfg_layers} steps={steps} "
            f"smoke={smoke}",
            flush=True,
        )
    train_recs, val_recs, data_info = load_v55_records(
        preset=args.preset,
        smoke=smoke,
        max_general=args.max_general,
        max_per_program=args.max_per_program,
        seed=args.seed,
        verbose=verbose,
        general_jsonl=args.general_jsonl,
        holdout_programs=args.holdout_programs,
    )
    tokenizer = ClifTokenizerV2()
    flat_tokenizer = ClifTokenizer(max_len=100000, vocab_size=256)
    t_prep = time.perf_counter()
    use_rewrites = bool((args.rewrites or args.rust_rewrites) and not smoke)
    use_rust_rewrites = bool(args.rust_rewrites)
    train_examples = build_v55_examples(
        train_recs,
        tokenizer,
        flat_tokenizer,
        use_rewrites=use_rewrites,
        use_rust_rewrites=use_rust_rewrites,
        max_block_tokens=cfg.max_block_tokens,
    )
    val_examples = build_v55_examples(
        val_recs,
        tokenizer,
        flat_tokenizer,
        use_rewrites=use_rewrites,
        use_rust_rewrites=use_rust_rewrites,
        max_block_tokens=cfg.max_block_tokens,
    )
    if verbose:
        print(
            f"[v55] built examples train={len(train_examples)} "
            f"val={len(val_examples)} in {time.perf_counter()-t_prep:.2f}s "
            f"(rewrites={use_rewrites}, rust_rewrites={use_rust_rewrites})",
            flush=True,
        )

    if args.out_dir is not None:
        out_dir = Path(args.out_dir)
    elif smoke:
        out_dir = Path("/tmp/opencode/v55_smoke")
    else:
        out_dir = REPO_ROOT / "checkpoints" / "v5"
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.ckpt_out is not None:
        ckpt_path = Path(args.ckpt_out)
    elif not smoke:
        ckpt_path = REPO_ROOT / DEFAULT_CKPT_OUT
    else:
        ckpt_path = out_dir / "v55_smoke_final.pt"
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    ema_path = ckpt_path.with_name(ckpt_path.stem + "_ema.pt")
    pre_decay_path = ckpt_path.with_name(ckpt_path.stem + "_pre_decay.pt")

    summary = train_v55_rootstock(
        model,
        train_examples,
        val_examples,
        tokenizer,
        total_steps=steps,
        batch_size=batch_size,
        grad_accum=grad_accum,
        lr=args.lr,
        muon_lr=args.muon_lr,
        weight_decay=args.weight_decay,
        warmup_frac=args.warmup_frac,
        decay_frac=args.decay_frac,
        growth_step=growth_step,
        extra_cfg_layers=extra_cfg_layers,
        ema_decay=args.ema_decay,
        use_bf16=not args.no_bf16,
        grad_checkpointing=not args.no_grad_checkpointing,
        checkpoint_block_encoder=bool(args.checkpoint_block_encoder),
        device=dev,
        seed=args.seed,
        ckpt_out=ckpt_path,
        ema_ckpt_out=ema_path,
        pre_decay_ckpt_out=pre_decay_path,
        verbose=verbose,
    )
    summary["data"] = data_info
    summary["config"] = cfg.to_dict()

    score_summary: Optional[Dict[str, Any]] = None
    if smoke and not args.skip_score:
        from model.clif_g_jepa_selector import (
            CLIF_V5_PASS_KEYS,
            score_clif_graph_functions,
        )

        score_records = [
            {
                "clif_ir": r["clif_ir"],
                "clif_hash": r.get("clif_hash", ""),
            }
            for r in (train_recs[:2] if train_recs else [])
        ]
        if score_records:
            t_score = time.perf_counter()
            detail = score_clif_graph_functions(
                ckpt_path,
                score_records,
                device=dev,
                mode="balanced_v5",
                batch_size=2,
                return_details=True,
            )
            assert detail["per_fn_config"], "selector returned empty per_fn_config"
            for mask in detail["per_fn_config"].values():
                assert set(CLIF_V5_PASS_KEYS).issubset(mask.keys())
            score_summary = {
                "n_functions": int(detail["summary"]["n_functions"]),
                "profiles": detail["summary"]["profiles"],
                "n_unique_hashes": int(detail["summary"]["n_unique_hashes"]),
                "elapsed_s": round(time.perf_counter() - t_score, 3),
            }
            summary["score_check"] = score_summary
            if verbose:
                print(
                    f"[v55] score_clif_graph_functions check ok: "
                    f"n={score_summary['n_functions']} "
                    f"profiles={score_summary['profiles']} "
                    f"in {score_summary['elapsed_s']:.2f}s",
                    flush=True,
                )

    if dev.type == "cuda":
        summary["peak_vram_mib"] = round(
            max(
                float(summary.get("peak_vram_mib", 0.0)),
                float(torch.cuda.max_memory_allocated(dev) / (1024.0 ** 2)),
            ),
            3,
        )
    report_path = out_dir / "v55_rootstock_summary.json"
    report_path.write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    summary["summary_path"] = str(report_path)
    if verbose:
        print(f"[v55] summary -> {report_path}", flush=True)
        print(
            f"[v55] checkpoints: final={ckpt_path} ema={ema_path} "
            f"pre_decay={pre_decay_path}",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
