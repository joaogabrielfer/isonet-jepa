"""Ephemeral Modal L40S cloud training runner for Milo-Core v3 (Stage 1 JEPA + Stage 2 Decoder).

Split into two independent ephemeral Modal functions committing to persistent Volume
`isonet-jepa-v3-vol` between stages, with tight per-stage timeouts and automatic
collapse kill-switches inside `model.train_jepa`.

Usage (NEVER `modal deploy`):
  /home/joaogabriel/personal/programming/projects/clip-ml-lab/.venv/bin/modal run modal_train.py \
      --dataset data/dataset_v3_2m.parquet --skip-upload
"""

from __future__ import annotations

import os
import subprocess
import time
from pathlib import Path

import modal

APP_NAME = "isonet-jepa-v3-train"
VOL_NAME = "isonet-jepa-v3-vol"

app = modal.App(APP_NAME)
vol = modal.Volume.from_name(VOL_NAME, create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "torch>=2.5.0",
        "pyarrow>=18.0.0",
        "numpy>=2.0.0",
    )
    .add_local_dir("model", remote_path="/workspace/model")
)


@app.function(
    image=image,
    gpu="L40S",
    volumes={"/vol": vol},
    timeout=7200,  # 120 min hard cap for 5-epoch 2M x L=120 5-view AC-JEPA + H-JEPA
    cpu=8,
    memory=32768,
)
def train_jepa_remote(
    remote_dataset: str = "/vol/data/dataset_v4_2m.parquet",
    version: str = "v4",
    epochs: int = 5,
    batch_size: int = 384,
    lr: float = 3.5e-4,
    d_model: int = 384,
    enc_layers: int = 2,
    enc_min_loops: int = 3,
    enc_max_loops: int = 6,
    enc_bptt_loops: int = 4,
    max_ast_len: int = 120,
    enable_v4_frontier: bool = True,
) -> dict:
    import torch

    os.chdir("/workspace")
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    print(
        f"[modal-stage1] GPU={torch.cuda.get_device_name(0)} "
        f"VRAM={torch.cuda.get_device_properties(0).total_memory / 1e9:.1f}GB "
        f"version={version} dataset={remote_dataset}",
        flush=True,
    )
    ckpt_dir = Path(f"/vol/checkpoints/{version}")
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    jepa_out = str(ckpt_dir / f"jepa_{version}.pt")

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
    ]
    if enable_v4_frontier:
        cmd += ["--vocab-version", "4", "--tree-pos", "--ac-jepa", "--hier-pool", "--anneal-weights"]
    subprocess.run(cmd, check=True)
    vol.commit()
    secs = time.time() - t0
    print(f"[modal-stage1] Complete in {secs / 60:.1f} min!", flush=True)
    return {"jepa_secs": round(secs, 1)}


@app.function(
    image=image,
    gpu="L40S",
    volumes={"/vol": vol},
    timeout=4800,  # 80 min hard cap (~$2.50 max) for L=120 Decoder + Energy/LatentFlow/DiscreteFlow
    cpu=8,
    memory=32768,
)
def train_decoder_and_aux_remote(
    remote_dataset: str = "/vol/data/dataset_v4.parquet",
    version: str = "v4",
    epochs: int = 3,
    aux_epochs: int = 3,
    batch_size: int = 512,
    lr: float = 1.6e-3,
    dec_d_model: int = 256,
    dec_layers: int = 2,
    dec_ff: int = 768,
    enc_loops: int = 4,
    max_ast_len: int = 120,
    train_discrete_flow: bool = True,
) -> dict:
    import torch

    os.chdir("/workspace")
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    print(
        f"[modal-stage2] GPU={torch.cuda.get_device_name(0)} "
        f"version={version} dataset={remote_dataset}",
        flush=True,
    )
    ckpt_dir = Path(f"/vol/checkpoints/{version}")
    jepa_out = str(ckpt_dir / f"jepa_{version}.pt")
    dec_out = str(ckpt_dir / f"decoder_{version}.pt")
    aux_out = str(ckpt_dir / f"aux_heads_{version}.pt")

    t0 = time.time()
    cmd = [
        "python", "-u", "-m", "model.train_decoder",
        "--data", remote_dataset,
        "--jepa-ckpt", jepa_out,
        "--out", dec_out,
        "--epochs", str(epochs),
        "--batch-size", str(batch_size),
        "--lr", str(lr),
        "--dec-d-model", str(dec_d_model),
        "--dec-layers", str(dec_layers),
        "--dec-ff", str(dec_ff),
        "--enc-loops", str(enc_loops),
        "--max-ast-len", str(max_ast_len),
        "--val-limit", "12000",
        "--eval-samples", "0",
    ]
    subprocess.run(cmd, check=True)
    vol.commit()

    aux_cmd = [
        "python", "-u", "-m", "model.train_aux_heads",
        "--data", remote_dataset,
        "--jepa-ckpt", jepa_out,
        "--out", aux_out,
        "--epochs", str(aux_epochs),
        "--batch-size", "256",
        "--lr", "1.2e-3",
        "--limit", "300000",
        "--val-limit", "12000",
        "--enc-loops", str(enc_loops),
        "--max-ast-len", str(max_ast_len),
    ]
    if train_discrete_flow:
        aux_cmd.append("--train-discrete-flow")
    subprocess.run(aux_cmd, check=True)
    vol.commit()
    secs = time.time() - t0
    print(f"[modal-stage2] Decoder + Aux (Energy/LatentFlow/DiscreteFlow) complete in {secs / 60:.1f} min!", flush=True)
    return {"dec_aux_secs": round(secs, 1)}


@app.local_entrypoint()
def main(
    dataset: str = "data/dataset_v4_2m.parquet",
    version: str = "v4",
    jepa_epochs: int = 5,
    dec_epochs: int = 4,
    aux_epochs: int = 4,
    batch_size: int = 384,
    max_ast_len: int = 120,
    skip_upload: bool = False,
    skip_jepa: bool = False,
):
    local_ds = Path(dataset)
    if not local_ds.exists():
        raise FileNotFoundError(f"Dataset not found locally: {local_ds}")

    remote_rel = f"data/{local_ds.name}"
    if not skip_upload:
        print(f"[local] Uploading {local_ds} ({local_ds.stat().st_size / 1e6:.1f} MB) to Modal Volume '{VOL_NAME}'...")
        with vol.batch_upload(force=True) as batch:
            batch.put_file(str(local_ds), remote_rel)
        print("[local] Upload complete.")

    if not skip_jepa:
        s1 = train_jepa_remote.remote(
            remote_dataset=f"/vol/{remote_rel}",
            version=version,
            epochs=jepa_epochs,
            batch_size=batch_size,
            max_ast_len=max_ast_len,
            enable_v4_frontier=(version != "v3"),
        )
        print(f"[local] Stage 1 finished: {s1}")

    s2 = train_decoder_and_aux_remote.remote(
        remote_dataset=f"/vol/{remote_rel}",
        version=version,
        epochs=dec_epochs,
        aux_epochs=aux_epochs,
        batch_size=batch_size,
        max_ast_len=max_ast_len,
        train_discrete_flow=(version != "v3"),
    )
    print(f"[local] Stage 2 finished: {s2}")

    local_ckpt_dir = Path(f"checkpoints/{version}")
    local_ckpt_dir.mkdir(parents=True, exist_ok=True)
    for fname in [
        f"jepa_{version}.pt",
        f"jepa_{version}.history.json",
        f"decoder_{version}.pt",
        f"aux_heads_{version}.pt",
    ]:
        remote_p = f"checkpoints/{version}/{fname}"
        local_p = local_ckpt_dir / fname
        print(f"[local] Downloading {remote_p} -> {local_p}...")
        data = b"".join(vol.read_file(remote_p))
        local_p.write_bytes(data)
    print(f"[local] All {version} checkpoints downloaded to {local_ckpt_dir}/!")
