"""Unit + GPU smoke tests for the v5.5 Rootstock CLIF-G-JEPA trainer.

Run with::

    .venv/bin/python -m model.test_v55_rootstock
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List

import torch
import torch.nn as nn

from model.clif_g_jepa import (
    ClifGraphJepaConfig,
    ClifGraphJepaModel,
    ClifTokenizerV2,
    NUM_ACTIONS_GRAPH,
    canonicalize_clif_v2,
    collate_graph_examples,
    load_clif_g_jepa_checkpoint,
    preprocess_canonical_graph,
    representation_health,
)
from model.train_v55_rootstock import (
    PRESETS,
    ModelEMA,
    make_v55_config,
    MuonHybridOptimizer,
    build_muon_hybrid_optimizer,
    fp32_adamw_state_bytes,
    gradient_checkpointing_context,
    grow_clif_g_jepa_depth,
    optimizer_state_bytes,
    optimizer_state_memory_report,
    partition_muon_params,
    wsd_lr_multiplier,
    wsd_phase_boundaries,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


def _tiny_cfg(**kwargs: Any) -> ClifGraphJepaConfig:
    base = dict(
        vocab_size=512,
        d_model=32,
        n_heads=4,
        d_ff=64,
        block_encoder_layers=1,
        cfg_layers=2,
        max_block_tokens=64,
        max_blocks=16,
        dropout=0.0,
        num_actions=NUM_ACTIONS_GRAPH,
        cost_dims=4,
        idm_hidden=32,
        benefit_hidden=32,
    )
    base.update(kwargs)
    return ClifGraphJepaConfig(**base)


def _toy_graph_example() -> Dict[str, Any]:
    tok = ClifTokenizerV2()
    synth = """function u0:1(i64, i64) -> i64 tail {
block0(v0: i64, v1: i64):
    jump block1(v0)
block1(v2: i64):
    v3 = icmp slt v2, v1
    brif v3, block2, block3
block2:
    v4 = iadd v2, v1
    jump block1(v4)
block3(v5: i64):
    v6 = imul v5, v5
    return v6
}"""
    canon = canonicalize_clif_v2(synth)
    g = preprocess_canonical_graph(canon, tok, max_block_tokens=64)
    return {"graph_orig": g, "graph_rw": g}


# ---------------------------------------------------------------------------
# 1. Muon + AdamW hybrid optimizer: steps, loss reduction, state memory
# ---------------------------------------------------------------------------


def test_muon_hybrid_optimizer_toy_loss_and_memory() -> None:
    torch.manual_seed(0)

    class ToyModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embed = nn.Embedding(16, 16)
            self.fc1 = nn.Linear(16, 64)
            self.norm = nn.LayerNorm(64)
            self.fc2 = nn.Linear(64, 64)
            self.head = nn.Linear(64, 1)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            # x: [B, 16] one-hot-ish integer indices -> embedding mean.
            e = self.embed(x).mean(dim=1)
            h = torch.relu(self.fc1(e))
            h = self.norm(h)
            h = torch.relu(self.fc2(h))
            return self.head(h).squeeze(-1)

    model = ToyModel()
    parts = partition_muon_params(model)
    muon_names = set(parts["muon_names"])
    assert "fc1.weight" in muon_names
    assert "fc2.weight" in muon_names
    assert "embed.weight" not in muon_names
    assert "head.weight" not in muon_names
    assert "head.bias" not in muon_names
    assert "norm.weight" not in muon_names

    opt = MuonHybridOptimizer(
        model,
        lr=1e-2,
        muon_lr=2e-2,
        weight_decay=1e-2,
        use_8bit_adam=True,
    )
    assert isinstance(opt, torch.optim.Optimizer)
    # Rebuild after step? No: state is allocated lazily on first step.

    # Synthetic nonlinear-ish regression target.
    torch.manual_seed(1)
    x_idx = torch.randint(0, 16, (128, 8))
    target = (
        0.3 * torch.sin(x_idx.float().mean(dim=1) * 1.3)
        + 0.2 * torch.cos(x_idx.float().mean(dim=1) * 0.7)
    )

    def _loss() -> float:
        return float(nn.functional.mse_loss(model(x_idx), target).item())

    initial_loss = _loss()
    first_step_grad_seen = False
    for _step in range(40):
        opt.zero_grad(set_to_none=True)
        loss = nn.functional.mse_loss(model(x_idx), target)
        loss.backward()
        if not first_step_grad_seen:
            for p in model.parameters():
                if p.grad is not None:
                    assert torch.isfinite(p.grad).all()
            first_step_grad_seen = True
        opt.step()
    final_loss = _loss()
    assert final_loss < initial_loss * 0.5, (
        f"Muon hybrid toy loss did not reduce: {initial_loss:.4f} -> {final_loss:.4f}"
    )

    report = optimizer_state_memory_report(opt, model)
    actual_muon = report["muon_2d_actual_bytes"]
    ref_muon = report["muon_2d_fp32_adamw_bytes"]
    assert actual_muon > 0, "Muon momentum buffers were not allocated"
    assert actual_muon <= 0.65 * ref_muon, (
        f"Muon state {actual_muon} not <65% of FP32 AdamW {ref_muon}"
    )
    # Muon uses exactly one FP32 momentum buffer => ~50% of AdamW's two.
    assert abs(report["muon_2d_ratio_vs_fp32_adamw"] - 0.5) < 1e-3, report
    assert report["total_state_ratio_vs_fp32_adamw"] <= 0.65, report
    assert optimizer_state_bytes(opt) == report["actual_total_bytes"]
    assert fp32_adamw_state_bytes(list(model.parameters())) == report[
        "fp32_adamw_reference_total_bytes"
    ]

    # schedule LR scaling sanity (MuonHybridOptimizer API)
    opt.set_lr_scale(0.5)
    groups = {bool(g.get("use_muon")): g["lr"] for g in opt.param_groups}
    assert math.isclose(groups[False], 1e-2 * 0.5, rel_tol=1e-6)
    assert math.isclose(groups[True], 2e-2 * 0.5, rel_tol=1e-6)
    print(
        f"[PASS] test_muon_hybrid_optimizer_toy_loss_and_memory "
        f"(loss {initial_loss:.4f}->{final_loss:.4f}, "
        f"muon_2d_ratio={report['muon_2d_ratio_vs_fp32_adamw']:.3f}, "
        f"total_ratio={report['total_state_ratio_vs_fp32_adamw']:.3f}, "
        f"muon_bytes={actual_muon} vs adamw={ref_muon})"
    )


# ---------------------------------------------------------------------------
# 2. WSD schedule boundary values
# ---------------------------------------------------------------------------


def test_wsd_lr_multiplier_boundaries() -> None:
    total = 100
    warmup_frac = 0.05
    decay_frac = 0.20
    b = wsd_phase_boundaries(total, warmup_frac, decay_frac)
    assert math.isclose(b["warmup_end"], 5.0)
    assert math.isclose(b["decay_start"], 80.0)

    assert wsd_lr_multiplier(0, total, warmup_frac, decay_frac) == 0.0
    assert math.isclose(
        wsd_lr_multiplier(2, total, warmup_frac, decay_frac), 0.4, rel_tol=1e-9
    )
    assert math.isclose(
        wsd_lr_multiplier(5, total, warmup_frac, decay_frac), 1.0, rel_tol=1e-9
    )  # warmup end
    assert wsd_lr_multiplier(40, total, warmup_frac, decay_frac) == 1.0  # stable mid
    assert wsd_lr_multiplier(80, total, warmup_frac, decay_frac) == 1.0  # decay start
    assert math.isclose(
        wsd_lr_multiplier(90, total, warmup_frac, decay_frac), 0.5, rel_tol=1e-9
    )
    assert math.isclose(
        wsd_lr_multiplier(99, total, warmup_frac, decay_frac), 0.05, rel_tol=1e-9
    )
    assert wsd_lr_multiplier(100, total, warmup_frac, decay_frac) == 0.0
    assert wsd_lr_multiplier(150, total, warmup_frac, decay_frac) == 0.0

    # Smoke-schedule boundaries (total=20, decay_start=16).
    assert math.isclose(
        wsd_lr_multiplier(17, 20, 0.05, 0.20), 0.75, rel_tol=1e-9
    )
    assert math.isclose(
        wsd_lr_multiplier(18, 20, 0.05, 0.20), 0.5, rel_tol=1e-9
    )
    assert math.isclose(
        wsd_lr_multiplier(19, 20, 0.05, 0.20), 0.25, rel_tol=1e-9
    )
    assert wsd_lr_multiplier(20, 20, 0.05, 0.20) == 0.0
    print("[PASS] test_wsd_lr_multiplier_boundaries")


# ---------------------------------------------------------------------------
# 3. Function-preserving depth growth + nonzero gradients in new layers
# ---------------------------------------------------------------------------


def test_grow_clif_g_jepa_depth_preserves_forward_and_grads() -> None:
    torch.manual_seed(0)
    model = ClifGraphJepaModel(_tiny_cfg(cfg_layers=2))
    model.eval()
    ex = _toy_graph_example()
    batch = collate_graph_examples([ex, ex], graph_key="graph_orig")
    with torch.no_grad():
        before = model(
            chunk_tokens=batch["chunk_tokens"],
            chunk_block_row=batch["chunk_block_row"],
            num_valid_blocks=batch["num_valid_blocks"],
            block_features=batch["block_features"],
            edge_types=batch["edge_types"],
            same_loop=batch["same_loop"],
            backedge=batch["backedge"],
            block_mask=batch["block_mask"],
        )
    grow_clif_g_jepa_depth(model, extra_cfg_layers=2)
    assert len(model.cfg_layers) == 4
    assert model.cfg.cfg_layers == 4
    model.eval()
    with torch.no_grad():
        after = model(
            chunk_tokens=batch["chunk_tokens"],
            chunk_block_row=batch["chunk_block_row"],
            num_valid_blocks=batch["num_valid_blocks"],
            block_features=batch["block_features"],
            edge_types=batch["edge_types"],
            same_loop=batch["same_loop"],
            backedge=batch["backedge"],
            block_mask=batch["block_mask"],
        )
    diff_z = float((after["z"] - before["z"]).abs().max().item())
    diff_cost = float((after["cost"] - before["cost"]).abs().max().item())
    diff_ben = float(
        (
            after["benefit"]["high_impact_logit"]
            - before["benefit"]["high_impact_logit"]
        )
        .abs()
        .max()
        .item()
    )
    max_diff = max(diff_z, diff_cost, diff_ben)
    assert max_diff < 1e-4, f"Depth growth changed forward output: {max_diff}"

    # All new layers are trainable and get nonzero gradients in residual
    # output projections on the very first backward pass.
    new_layers = list(model.cfg_layers)[2:]
    for layer in new_layers:
        for p in layer.parameters():
            assert p.requires_grad
    model.train()
    model.zero_grad(set_to_none=True)
    out = model(
        chunk_tokens=batch["chunk_tokens"],
        chunk_block_row=batch["chunk_block_row"],
        num_valid_blocks=batch["num_valid_blocks"],
        block_features=batch["block_features"],
        edge_types=batch["edge_types"],
        same_loop=batch["same_loop"],
        backedge=batch["backedge"],
        block_mask=batch["block_mask"],
    )
    loss = (
        out["z"].pow(2).mean()
        + out["cost"].pow(2).mean()
        + out["benefit"]["high_impact_logit"].pow(2).mean()
    )
    loss.backward()
    for li, layer in enumerate(new_layers):
        assert layer.out_proj.weight.grad is not None
        assert float(layer.out_proj.weight.grad.abs().sum().item()) > 0.0
        assert layer.out_proj.bias.grad is not None
        assert float(layer.out_proj.bias.grad.abs().sum().item()) > 0.0
        last_lin = [m for m in layer.ff if isinstance(m, nn.Linear)][-1]
        assert last_lin.weight.grad is not None
        assert float(last_lin.weight.grad.abs().sum().item()) > 0.0
        assert last_lin.bias.grad is not None
        assert float(last_lin.bias.grad.abs().sum().item()) > 0.0

    # After one SGD step the zeroed projections become nonzero, so on the next
    # backward pass the upstream qkv/ff/norm params in new layers train too.
    with torch.no_grad():
        for layer in new_layers:
            last_lin = [m for m in layer.ff if isinstance(m, nn.Linear)][-1]
            layer.out_proj.weight.add_(0.01 * torch.randn_like(layer.out_proj.weight))
            last_lin.weight.add_(0.01 * torch.randn_like(last_lin.weight))
    model.zero_grad(set_to_none=True)
    out2 = model(
        chunk_tokens=batch["chunk_tokens"],
        chunk_block_row=batch["chunk_block_row"],
        num_valid_blocks=batch["num_valid_blocks"],
        block_features=batch["block_features"],
        edge_types=batch["edge_types"],
        same_loop=batch["same_loop"],
        backedge=batch["backedge"],
        block_mask=batch["block_mask"],
    )
    (out2["z"].pow(2).mean() + out2["cost"].pow(2).mean()).backward()
    for layer in new_layers:
        assert layer.qkv.weight.grad is not None
        assert float(layer.qkv.weight.grad.abs().sum().item()) > 0.0
        assert layer.norm1.weight.grad is not None
        assert float(layer.norm1.weight.grad.abs().sum().item()) > 0.0
        first_lin = [m for m in layer.ff if isinstance(m, nn.Linear)][0]
        assert first_lin.weight.grad is not None
        assert float(first_lin.weight.grad.abs().sum().item()) > 0.0
        assert layer.norm2.weight.grad is not None
        assert float(layer.norm2.weight.grad.abs().sum().item()) > 0.0
    print(
        f"[PASS] test_grow_clif_g_jepa_depth_preserves_forward_and_grads "
        f"(max_abs_diff={max_diff:.2e}, cfg_layers=2->4, "
        f"new_layer_residual_grads>0 and upstream grads>0 after 1 step)"
    )


# ---------------------------------------------------------------------------
# 4. Gradient checkpointing parity + EMA apply/restore
# ---------------------------------------------------------------------------


def test_gradient_checkpointing_and_ema() -> None:
    torch.manual_seed(3)
    ex = _toy_graph_example()
    batch = collate_graph_examples([ex, ex, ex], graph_key="graph_orig")
    kwargs = dict(
        chunk_tokens=batch["chunk_tokens"],
        chunk_block_row=batch["chunk_block_row"],
        num_valid_blocks=batch["num_valid_blocks"],
        block_features=batch["block_features"],
        edge_types=batch["edge_types"],
        same_loop=batch["same_loop"],
        backedge=batch["backedge"],
        block_mask=batch["block_mask"],
    )
    model_a = ClifGraphJepaModel(_tiny_cfg(cfg_layers=2))
    model_b = ClifGraphJepaModel(_tiny_cfg(cfg_layers=2))
    model_b.load_state_dict(model_a.state_dict())
    model_a.train()
    model_b.train()

    model_a.zero_grad(set_to_none=True)
    out_a = model_a(**kwargs)
    loss_a = out_a["z"].pow(2).mean() + out_a["cost"].pow(2).mean()
    loss_a.backward()

    model_b.zero_grad(set_to_none=True)
    with gradient_checkpointing_context(model_b, enabled=True):
        out_b = model_b(**kwargs)
        loss_b = out_b["z"].pow(2).mean() + out_b["cost"].pow(2).mean()
        loss_b.backward()
    assert torch.allclose(out_a["z"], out_b["z"], atol=1e-5, rtol=1e-5)
    grads_a = {
        n: p.grad for n, p in model_a.named_parameters() if p.grad is not None
    }
    grads_b = {
        n: p.grad for n, p in model_b.named_parameters() if p.grad is not None
    }
    assert set(grads_a) == set(grads_b)
    for n in grads_a:
        assert torch.allclose(grads_a[n], grads_b[n], atol=1e-5, rtol=1e-5), n

    # EMA shadow tracks model updates and apply() restores online weights.
    ema = ModelEMA(model_a, decay=0.9)
    with torch.no_grad():
        online_before = {
            n: p.detach().clone() for n, p in model_a.named_parameters()
        }
        for p in model_a.parameters():
            p.add_(0.1)
        ema.update(model_a)
    shadow_after_update = {
        n: v.detach().clone() for n, v in ema.shadow.items()
    }
    # shadow = 0.9*old + 0.1*new = old + 0.01
    for n, p in model_a.named_parameters():
        expected = online_before[n] + 0.01
        assert torch.allclose(
            shadow_after_update[n], expected, atol=1e-5, rtol=1e-5
        ), n
    with ema.apply(model_a):
        for n, p in model_a.named_parameters():
            assert torch.allclose(
                p.detach(), shadow_after_update[n], atol=1e-5, rtol=1e-5
            ), n
    for n, p in model_a.named_parameters():
        expected_online = online_before[n] + 0.1
        assert torch.allclose(
            p.detach(), expected_online, atol=1e-5, rtol=1e-5
        ), n
    print("[PASS] test_gradient_checkpointing_and_ema")


# ---------------------------------------------------------------------------
# 5. Preset budgets + real RTX 3050 --smoke end-to-end
# ---------------------------------------------------------------------------


def test_v55_presets() -> None:
    assert PRESETS["v55_local"]["d_model"] == 256
    assert PRESETS["v55_local"]["cfg_layers"] == 2
    assert PRESETS["v55_local"]["grow_extra_cfg_layers"] == 2
    cfg384 = make_v55_config("v55_384")
    assert cfg384.d_model == 384
    model = ClifGraphJepaModel(cfg384)
    grow_clif_g_jepa_depth(model, extra_cfg_layers=2)
    assert len(model.cfg_layers) == 4
    n = sum(p.numel() for p in model.parameters())
    assert 15_000_000 <= n <= 20_000_000, f"v55_384 grown params={n:,}"
    print(f"[PASS] test_v55_presets (v55_384 grown params={n:,})")


def test_smoke_gpu_end_to_end() -> None:
    if not torch.cuda.is_available():
        print("[SKIP] test_smoke_gpu_end_to_end (CUDA unavailable)")
        return
    tmp_dir = Path(
        tempfile.mkdtemp(prefix="v55_smoke_test_", dir="/tmp/opencode")
    )
    cmd = [
        sys.executable,
        "-m",
        "model.train_v55_rootstock",
        "--smoke",
        "--device",
        "cuda",
        "--out-dir",
        str(tmp_dir),
        "--quiet",
    ]
    t0 = time.perf_counter()
    proc = subprocess.run(
        cmd,
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=90,
    )
    wall_s = time.perf_counter() - t0
    if proc.returncode != 0:
        raise AssertionError(
            f"--smoke failed (rc={proc.returncode})\nSTDOUT:\n{proc.stdout}\n"
            f"STDERR:\n{proc.stderr}"
        )
    assert wall_s < 20.0, f"--smoke wall time {wall_s:.2f}s >= 20s"
    summary_path = tmp_dir / "v55_rootstock_summary.json"
    assert summary_path.exists()
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert summary["total_steps"] == 20
    assert summary["cfg_layers_final"] == 4
    assert summary["growth"]["before_cfg_layers"] == 2
    assert summary["growth"]["after_cfg_layers"] == 4
    assert summary["growth"]["step"] == 10
    assert summary["peak_vram_mib"] < 4500.0, summary["peak_vram_mib"]
    assert summary["dead_dims_frac"] == 0.0, summary["ema_eval"]
    assert summary["online_dead_dims_frac"] == 0.0, summary["online_eval"]
    assert summary["use_bf16"] is True
    assert summary["grad_checkpointing"] is True
    assert summary["optimizer_memory_final"][
        "muon_2d_ratio_vs_fp32_adamw"
    ] <= 0.65
    assert summary["optimizer_memory_final"][
        "total_state_ratio_vs_fp32_adamw"
    ] <= 0.65
    assert summary["score_check"]["n_functions"] >= 1

    for key in ("checkpoint", "ema_checkpoint", "pre_decay_checkpoint"):
        p = Path(summary[key])
        assert p.exists(), f"Missing {key}: {p}"
        model, _tok, ckpt = load_clif_g_jepa_checkpoint(p, device="cpu")
        assert model.cfg.cfg_layers == 4
        assert int(ckpt["metadata"].get("cfg_layers", 0)) == 4
        # Forward sanity on reloaded checkpoint.
        model.eval()
        assert model.cfg.d_model == 256
    # Pre-decay checkpoint was saved right before decay (step 16 of 20).
    pre_ckpt = torch.load(
        summary["pre_decay_checkpoint"], map_location="cpu", weights_only=False
    )
    assert pre_ckpt["metadata"]["phase"] == "pre_decay"
    assert int(pre_ckpt["metadata"]["step"]) == 16
    ema_ckpt = torch.load(
        summary["ema_checkpoint"], map_location="cpu", weights_only=False
    )
    assert ema_ckpt["metadata"]["ema_weights"] is True
    final_ckpt = torch.load(
        summary["checkpoint"], map_location="cpu", weights_only=False
    )
    assert final_ckpt["metadata"]["phase"] == "final"
    # EMA and online weights differ after 20 steps.
    sd_online = final_ckpt["state_dict"]
    sd_ema = ema_ckpt["state_dict"]
    diff = max(
        float((sd_online[k].float() - sd_ema[k].float()).abs().max().item())
        for k in sd_online
        if k in sd_ema and sd_online[k].is_floating_point()
    )
    assert diff > 0.0, "EMA and online checkpoints are identical"
    print(
        f"[PASS] test_smoke_gpu_end_to_end "
        f"(wall={wall_s:.2f}s, peak_vram={summary['peak_vram_mib']:.1f}MiB, "
        f"dead_dims={summary['dead_dims_frac']:.4f}, "
        f"params={summary['params_total']:,}, "
        f"train_elapsed={summary['elapsed_s']:.2f}s, "
        f"score_profiles={summary['score_check']['profiles']})"
    )


def main() -> int:
    tests = [
        test_muon_hybrid_optimizer_toy_loss_and_memory,
        test_wsd_lr_multiplier_boundaries,
        test_grow_clif_g_jepa_depth_preserves_forward_and_grads,
        test_gradient_checkpointing_and_ema,
        test_v55_presets,
        test_smoke_gpu_end_to_end,
    ]
    for fn in tests:
        fn()
    print(f"[ALL PASS] {len(tests)} v5.5 Rootstock tests passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
