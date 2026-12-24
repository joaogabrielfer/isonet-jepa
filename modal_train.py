"""Ephemeral Modal L40S cloud training runner for Milo-Core v3 (Autonomous Dynamic Looped JEPA + 3-Axis Decoder).

Usage (ephemeral, shuts down automatically when finished — NEVER `modal deploy`):
  /home/joaogabriel/personal/programming/projects/clip-ml-lab/.venv/bin/modal run modal_train.py \
      --dataset data/dataset_v3_2m.parquet --jepa-epochs 6 --dec-epochs 4 --batch-size 1024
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
    timeout=3600,  # strict 1h hard cap (~$1.95 max on L40S, safely inside $5 budget)
    cpu=8,
    memory=32768,
)
def train_v3_remote(
    remote_dataset: str = "/vol/data/dataset_v3_2m.parquet",
    jepa_epochs: int = 6,
    dec_epochs: int = 4,
    batch_size: int = 1024,
    d_model: int = 384,
    enc_layers: int = 2,
    enc_min_loops: int = 2,
    enc_max_loops: int = 10,
    enc_bptt_loops: int = 3,
    dec_d_model: int = 256,
    dec_layers: int = 2,
    dec_ff: int = 768,
) -> dict:
    import torch

    os.chdir("/workspace")
    print(
        f"[modal] GPU={torch.cuda.get_device_name(0)} "
        f"VRAM={torch.cuda.get_device_properties(0).total_memory / 1e9:.1f}GB "
        f"dataset={remote_dataset}",
        flush=True,
    )

    ckpt_dir = Path("/vol/checkpoints/v3")
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    jepa_out = str(ckpt_dir / "jepa_v3.pt")
    dec_out = str(ckpt_dir / "decoder_v3.pt")

    t0 = time.time()
    cmd_jepa = [
        "python", "-u", "-m", "model.train_jepa",
        "--data", remote_dataset,
        "--out", jepa_out,
        "--epochs", str(jepa_epochs),
        "--batch-size", str(batch_size),
        "--lr", "1.4e-3",
        "--d-model", str(d_model),
        "--enc-layers", str(enc_layers),
        "--enc-heads", "8",
        "--enc-ff", str(d_model * 4),
        "--enc-min-loops", str(enc_min_loops),
        "--enc-max-loops", str(enc_max_loops),
        "--enc-bptt-loops", str(enc_bptt_loops),
        "--pred-loops", "2",
        "--max-ast-len", "84",
        "--val-limit", "15000",
    ]
    print("[modal] Stage 1: Training Autonomous Dynamic Looped JEPA backbone...", flush=True)
    subprocess.run(cmd_jepa, check=True)
    vol.commit()
    t_jepa = time.time() - t0
    print(f"[modal] Stage 1 complete in {t_jepa / 60:.1f} min!", flush=True)

    t1 = time.time()
    cmd_dec = [
        "python", "-u", "-m", "model.train_decoder",
        "--data", remote_dataset,
        "--jepa-ckpt", jepa_out,
        "--out", dec_out,
        "--epochs", str(dec_epochs),
        "--batch-size", str(batch_size),
        "--lr", "1.8e-3",
        "--dec-d-model", str(dec_d_model),
        "--dec-layers", str(dec_layers),
        "--dec-ff", str(dec_ff),
        "--max-ast-len", "84",
        "--val-limit", "15000",
        "--eval-samples", "0",
    ]
    print("[modal] Stage 2: Training 3-Axis Cost-Conditioned KV-Cached Decoder + CostHead...", flush=True)
    subprocess.run(cmd_dec, check=True)
    vol.commit()
    t_dec = time.time() - t1
    print(f"[modal] Stage 2 complete in {t_dec / 60:.1f} min! Total: {(t_jepa + t_dec) / 60:.1f} min", flush=True)

    return {
        "jepa_secs": round(t_jepa, 1),
        "dec_secs": round(t_dec, 1),
        "total_secs": round(t_jepa + t_dec, 1),
    }


@app.local_entrypoint()
def main(
    dataset: str = "data/dataset_v3_2m.parquet",
    jepa_epochs: int = 6,
    dec_epochs: int = 4,
    batch_size: int = 1024,
    skip_upload: bool = False,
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

    stats = train_v3_remote.remote(
        remote_dataset=f"/vol/{remote_rel}",
        jepa_epochs=jepa_epochs,
        dec_epochs=dec_epochs,
        batch_size=batch_size,
    )
    print(f"[local] Remote L40S training finished: {stats}")

    local_ckpt_dir = Path("checkpoints/v3")
    local_ckpt_dir.mkdir(parents=True, exist_ok=True)
    for fname in ["jepa_v3.pt", "jepa_v3.history.json", "decoder_v3.pt"]:
        remote_p = f"checkpoints/v3/{fname}"
        local_p = local_ckpt_dir / fname
        print(f"[local] Downloading {remote_p} -> {local_p}...")
        data = b"".join(vol.read_file(remote_p))
        local_p.write_bytes(data)
    print("[local] All v3 checkpoints downloaded to checkpoints/v3/!")
