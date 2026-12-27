"""Ephemeral Modal L40S Cloud Training Runner for `isonet-jepa` v5 (`modal_train_v5.py`).

Uses the full verified v5 data bundle uploaded to `isonet-jepa-v3-vol:/data/v5/`:
  - `/vol/data/v5/dataset_v5_2m.parquet`        (2M leak-free rows stamped with real Cranelift 0.139 costs)
  - `/vol/data/v5/milo_m5_c4ae132/`             (20,519 real M5 fns, 14,092 native x86 ns/call, 6,499 pass pairs)
  - `/vol/data/v5/expert_rewrites_v5.jsonl`     (1,426 Z3 --trap-overflow proven, 1,277 beating egg, 369 bounded)
  - `/vol/data/v5/alien_identities_v5.jsonl`    (4,000 Z3 --trap-overflow proven, egg-beating Alien Identities)
  - `/vol/data/v5/cegis_v5_pairs.jsonl`         (6,000 real Z3 `sat` counterexample repair pairs)

Stages (all ephemeral `modal run` on `L40S` with tight timeouts, committing checkpoints to
`/vol/checkpoints/v5/`):
  - Stage 1A: Scaled Looped AST-JEPA (`d_model=512`, `T=4..8`, LoopFormer Elastic-Depth + TreePos + AC-JEPA + H-JEPA)
  - Stage 1B: Universal M5 IR Backbone (`ElasticLoopedV5` + real x86 `ns/call` `HardwareCostHeadV5` + residual `ActionConditionedPassJEPA`)
  - Stage 2:  Cranelift-Aligned 3-Axis `ASTDecoder` + `CostHead` + `EquivEnergyHead` + `LatentFlowHead` (`--use-clif-costs`)

Usage (NEVER `modal deploy`):
  /home/joaogabriel/personal/programming/projects/clip-ml-lab/.venv/bin/modal run modal_train_v5.py
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import modal

APP_NAME = "isonet-jepa-v5-train"
VOL_NAME = "isonet-jepa-v3-vol"

app = modal.App(APP_NAME)
vol = modal.Volume.from_name(VOL_NAME, create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "torch>=2.5.0",
        "pyarrow>=18.0.0",
        "numpy>=2.0.0",
        "z3-solver>=4.13.0",
    )
    .add_local_dir("model", remote_path="/workspace/model")
)


@app.function(
    image=image,
    gpu="L40S",
    volumes={"/vol": vol},
    timeout=10800,  # 180 min hard cap on L40S
    cpu=8,
    memory=32768,
)
def train_v5_jepa_remote(
    remote_dataset: str = "/vol/data/v5/dataset_v5_2m.parquet",
    epochs: int = 5,
    batch_size: int = 192,
    grad_accum: int = 2,
    lr: float = 3.0e-4,
    d_model: int = 512,
    enc_layers: int = 2,
    enc_min_loops: int = 4,
    enc_max_loops: int = 8,
    enc_bptt_loops: int = 4,
    max_ast_len: int = 120,
) -> dict:
    """Stage 1A: Scaled v5 Dynamic Looped AST-JEPA (`d_model=512`, `T=4..8`, Elastic-Depth)."""
    import torch

    os.chdir("/workspace")
    if "/workspace" not in sys.path:
        sys.path.insert(0, "/workspace")
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    vol.reload()
    print(
        f"[modal-v5-stage1a] GPU={torch.cuda.get_device_name(0)} "
        f"d_model={d_model} loops={enc_min_loops}..{enc_max_loops} data={remote_dataset}",
        flush=True,
    )
    ckpt_dir = Path("/vol/checkpoints/v5")
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    jepa_out = str(ckpt_dir / "jepa_v5.pt")

    t0 = time.time()
    from model import train_jepa

    argv = [
        "--data", remote_dataset,
        "--out", jepa_out,
        "--epochs", str(epochs),
        "--batch-size", str(batch_size),
        "--grad-accum", str(grad_accum),
        "--lr", str(lr),
        "--d-model", str(d_model),
        "--enc-layers", str(enc_layers),
        "--enc-heads", "8",
        "--enc-ff", str(d_model * 4),
        "--enc-min-loops", str(enc_min_loops),
        "--enc-max-loops", str(enc_max_loops),
        "--enc-bptt-loops", str(enc_bptt_loops),
        "--curriculum-fixed-epochs", "1",
        "--halt-eps", "0.08",
        "--pred-loops", "2",
        "--max-ast-len", str(max_ast_len),
        "--val-limit", "12000",
        "--vocab-version", "4",
        "--tree-pos",
        "--ac-jepa",
        "--hier-pool",
        "--anneal-weights",
        "--resume",
    ]
    train_jepa.main(argv=argv, on_epoch_end=vol.commit)
    vol.commit()
    secs = time.time() - t0
    print(f"[modal-v5-stage1a] Complete in {secs / 60:.1f} min -> {jepa_out}", flush=True)
    return {"stage1a_secs": round(secs, 1), "jepa_out": jepa_out}


@app.function(
    image=image,
    gpu="L40S",
    volumes={"/vol": vol},
    timeout=7200,  # 120 min hard cap on L40S
    cpu=8,
    memory=32768,
)
def train_v5_decoder_remote(
    remote_dataset: str = "/vol/data/v5/dataset_v5_2m.parquet",
    jepa_ckpt: str = "/vol/checkpoints/v5/jepa_v5.pt",
    epochs: int = 3,
    batch_size: int = 256,
    lr: float = 1.5e-3,
    dec_d_model: int = 320,
    dec_layers: int = 3,
    max_ast_len: int = 120,
) -> dict:
    """Stage 2: Train Cranelift-aligned 3-axis Decoder + CostHead + Energy + LatentFlow (`--use-clif-costs`)."""
    import torch

    os.chdir("/workspace")
    if "/workspace" not in sys.path:
        sys.path.insert(0, "/workspace")
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    vol.reload()
    print(f"[modal-v5-stage2] GPU={torch.cuda.get_device_name(0)} jepa={jepa_ckpt}", flush=True)
    ckpt_dir = Path("/vol/checkpoints/v5")
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    dec_out = str(ckpt_dir / "decoder_v5.pt")

    t0 = time.time()
    from model import train_decoder

    argv = [
        "--data", remote_dataset,
        "--jepa-ckpt", jepa_ckpt,
        "--out", dec_out,
        "--epochs", str(epochs),
        "--batch-size", str(batch_size),
        "--lr", str(lr),
        "--dec-d-model", str(dec_d_model),
        "--dec-layers", str(dec_layers),
        "--dec-ff", str(dec_d_model * 3),
        "--max-ast-len", str(max_ast_len),
        "--val-limit", "12000",
        "--use-clif-costs",
        "--resume",
    ]
    train_decoder.main(argv=argv, on_epoch_end=vol.commit)
    vol.commit()
    secs = time.time() - t0
    print(f"[modal-v5-stage2] Complete in {secs / 60:.1f} min -> {dec_out}", flush=True)
    return {"stage2_secs": round(secs, 1), "dec_out": dec_out}


@app.function(
    image=image,
    cpu=1,
    memory=512,
    timeout=18000,  # 300 min pipeline coordinator (CPU-only, ~$0.01 total)
)
def run_v5_pipeline_remote(
    run_stage1a: bool = True,
    run_stage2: bool = True,
    epochs: int = 5,
    dec_epochs: int = 3,
    d_model: int = 512,
) -> dict:
    """Cloud-side coordinator so Stage 1A -> Stage 2 runs unattended under `modal run --detach`."""
    out: dict = {}
    if run_stage1a:
        print(f"[modal-v5-pipeline] Launching Stage 1A (epochs={epochs}, d_model={d_model})...", flush=True)
        out["stage1a"] = train_v5_jepa_remote.remote(epochs=epochs, d_model=d_model)
        print("[modal-v5-pipeline] Stage 1A finished:", out["stage1a"], flush=True)
    if run_stage2:
        print(f"[modal-v5-pipeline] Launching Stage 2 (dec_epochs={dec_epochs})...", flush=True)
        out["stage2"] = train_v5_decoder_remote.remote(epochs=dec_epochs)
        print("[modal-v5-pipeline] Stage 2 finished:", out["stage2"], flush=True)
    return out


@app.local_entrypoint()
def main(
    run_stage1a: bool = True,
    run_stage2: bool = True,
    epochs: int = 5,
    dec_epochs: int = 3,
    d_model: int = 512,
    detach_spawn: bool = True,
):
    print(f"[modal-v5] Starting ephemeral L40S v5 training (stage1a={run_stage1a}, stage2={run_stage2})")
    if detach_spawn:
        call = run_v5_pipeline_remote.spawn(
            run_stage1a=run_stage1a,
            run_stage2=run_stage2,
            epochs=epochs,
            dec_epochs=dec_epochs,
            d_model=d_model,
        )
        print(f"[modal-v5] Spawned cloud pipeline FunctionCall ID: {call.object_id}")
        print("[modal-v5] Safe to close terminal; use `modal app list` / dashboard to monitor.")
    else:
        res = run_v5_pipeline_remote.remote(
            run_stage1a=run_stage1a,
            run_stage2=run_stage2,
            epochs=epochs,
            dec_epochs=dec_epochs,
            d_model=d_model,
        )
        print("[modal-v5] Pipeline complete:", res)
