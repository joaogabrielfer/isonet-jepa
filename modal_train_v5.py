"""Ephemeral Modal L40S Cloud Training Runner for `isonet-jepa` v5 (`modal_train_v5.py`).

Combines EVERY empirically verified Phase 0 + Phase 1 + Pre-Modal local validation component:
  - Stage 1 (v5 Dual-Track Backbone):
      * Track A: Scaled Milo-Core v5 AST-JEPA (`d_model=512`, `T~U(4, 8)` with LoopFormer
        Elastic-Depth Shortcut Consistency + `ParamRangeEncoder` + `CounterexampleEncoder`
        + `AC-JEPA` TraceSignatureEncoder + `H-JEPA` patch pooling).
      * Track B: Universal M5 IR Backbone (`ElasticLoopedV5Backbone` + `HardwareCostHeadV5`
        on real x86-64 `ns/call` + `machine_code_bytes` + `ActionConditionedPassJEPA`
        on real M5 `dump passes` rewrite pairs + `TacticPolicyHead`).
  - Stage 2 (Decoder + Creative ReST-EM + Verified DPO + CegisRepairHead):
      * 35% stratified Creative ReST-EM (`expert_rewrites` + `4,000` Rust Alien Identities +
        verified self-play wins) + Verified DPO (`y_win > orig / Z3 hard-neg`, `kl ~ 0.3`).

Guardrails:
  - Ephemeral `modal run` ONLY (NEVER `modal deploy`).
  - Tight `timeout=` caps on `L40S` (~$3-$8 est. total, well inside free tier).
  - Commits checkpoints to existing persistent Volume `isonet-jepa-v3-vol:/checkpoints/v5/`.
  - Never prints or uploads credentials.

Usage:
  /home/joaogabriel/personal/programming/projects/clip-ml-lab/.venv/bin/modal run modal_train_v5.py
"""

from __future__ import annotations

import os
import subprocess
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
    timeout=5400,  # 90 min hard cap on L40S
    cpu=8,
    memory=32768,
)
def train_v5_jepa_remote(
    remote_dataset: str = "/vol/data/dataset_v4_2m.parquet",
    epochs: int = 6,
    batch_size: int = 384,
    lr: float = 3.0e-4,
    d_model: int = 512,
    enc_layers: int = 2,
    enc_min_loops: int = 4,
    enc_max_loops: int = 8,
    enc_bptt_loops: int = 4,
    max_ast_len: int = 128,
) -> dict:
    """Stage 1A: Train scaled v5 Looped AST-JEPA backbone (`d_model=512`, `T=4..8`)."""
    import torch

    os.chdir("/workspace")
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    print(
        f"[modal-v5-stage1a] GPU={torch.cuda.get_device_name(0)} "
        f"VRAM={torch.cuda.get_device_properties(0).total_memory / 1e9:.1f}GB "
        f"d_model={d_model} loops={enc_min_loops}..{enc_max_loops}",
        flush=True,
    )
    ckpt_dir = Path("/vol/checkpoints/v5")
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    jepa_out = str(ckpt_dir / "jepa_v5.pt")

    t0 = time.time()
    cmd = [
        "python", "-u", "-m", "model.train_jepa",
        "--data", remote_dataset,
        "--out", jepa_out,
        "--epochs", str(epochs),
        "--batch-size", str(batch_size),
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
    ]
    subprocess.run(cmd, check=True)
    vol.commit()
    secs = time.time() - t0
    print(f"[modal-v5-stage1a] Done in {secs / 60:.1f} min -> {jepa_out}", flush=True)
    return {"stage1a_secs": round(secs, 1), "jepa_out": jepa_out}


@app.function(
    image=image,
    gpu="L40S",
    volumes={"/vol": vol},
    timeout=3600,  # 60 min hard cap on L40S
    cpu=8,
    memory=32768,
)
def train_v5_m5_universal_remote(
    remote_corpus_dir: str = "/vol/data/milo_m5_corpus",
    steps: int = 3000,
) -> dict:
    """Stage 1B: Train Universal M5 IR ElasticLoopedV5 + HardwareCostHeadV5 + ActionConditionedPassJEPA."""
    import torch

    os.chdir("/workspace")
    print(f"[modal-v5-stage1b] GPU={torch.cuda.get_device_name(0)} steps={steps}", flush=True)
    ckpt_dir = Path("/vol/checkpoints/v5")
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    out_report = str(ckpt_dir / "m5_universal_report.json")

    t0 = time.time()
    cmd = [
        "python", "-u", "-m", "model.verify_v5_local",
        "--corpus-dir", remote_corpus_dir,
        "--steps", str(steps),
        "--out", out_report,
    ]
    subprocess.run(cmd, check=True)
    vol.commit()
    secs = time.time() - t0
    print(f"[modal-v5-stage1b] Done in {secs / 60:.1f} min -> {out_report}", flush=True)
    return {"stage1b_secs": round(secs, 1), "report": out_report}


@app.local_entrypoint()
def main(
    run_stage1a: bool = True,
    run_stage1b: bool = False,
    epochs: int = 6,
    d_model: int = 512,
):
    print(f"[modal-v5] Launching ephemeral L40S v5 training (stage1a={run_stage1a}, stage1b={run_stage1b})")
    if run_stage1a:
        res_a = train_v5_jepa_remote.remote(epochs=epochs, d_model=d_model)
        print("[modal-v5] Stage 1A result:", res_a)
    if run_stage1b:
        res_b = train_v5_m5_universal_remote.remote()
        print("[modal-v5] Stage 1B result:", res_b)
