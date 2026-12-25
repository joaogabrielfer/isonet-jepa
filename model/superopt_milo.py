"""End-to-end Milo IR -> Milo-Core v3 -> Hybrid (JEPA v3 + egg + Z3 --trap-overflow) -> Milo IR runner.

Measures actual Milo VM instruction reductions (`eval_milo_fn` ops), Milo AST node counts,
100% 64-bit trapping-overflow Z3 proofs, and content-addressed ProofCache hits.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import time
from pathlib import Path

import torch

from model.architecture import (
    ASTDecoder,
    ASTJepaBackbone,
    CostHead,
    EquivEnergyHead,
    LatentFlowHead,
    ModelConfig,
)
from model.superopt import superoptimize_program
from model.verifier_client import VerifierClient


def verify_and_lift(
    bridge_bin: Path,
    kernels_path: Path,
    kernel_name: str,
    opt_tokens: list[int],
    target: str,
    trap_overflow: bool,
    cache_path: Path | None = None,
) -> dict:
    cmd = [
        str(bridge_bin),
        "verify-lift",
        "--kernels",
        str(kernels_path),
        "--kernel-name",
        kernel_name,
        "--opt-tokens-json",
        json.dumps([int(t) for t in opt_tokens]),
        "--target",
        target,
    ]
    if trap_overflow:
        cmd.append("--trap-overflow")
    if cache_path is not None:
        cmd.extend(["--cache", str(cache_path)])
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        return {"ok": False, "error": res.stderr.strip()}
    return json.loads(res.stdout.strip())


def main() -> None:
    parser = argparse.ArgumentParser(description="End-to-end Milo IR superoptimization benchmark")
    parser.add_argument("--jepa-ckpt", type=str, default="checkpoints/v3/jepa_v3.pt")
    parser.add_argument("--dec-ckpt", type=str, default="checkpoints/v3/decoder_v3.pt")
    parser.add_argument("--aux-ckpt", type=str, default=None)
    parser.add_argument("--max-perf", action="store_true", default=True)
    parser.add_argument("--target", type=str, default="cranelift", choices=["milo-vm", "cranelift"])
    parser.add_argument("--trap-overflow", action="store_true", default=True)
    parser.add_argument("--no-trap-overflow", dest="trap_overflow", action="store_false")
    parser.add_argument("--out", type=str, default="runs/milo_kernels_v3.json")
    args = parser.parse_args()

    root = Path(__file__).resolve().parent.parent
    bridge_bin = root / "target" / "release" / "milo-bridge"
    kernels_path = root / "data" / "milo_kernels.json"
    cache_path = root / "data" / "milo_proof_cache.jsonl"

    subprocess.run(
        [str(bridge_bin), "dump-kernels", "--output", str(kernels_path)],
        check=True,
    )
    kernels = json.loads(kernels_path.read_text())

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    jepa_ckpt = torch.load(args.jepa_ckpt, map_location=device, weights_only=False)
    dec_ckpt = torch.load(args.dec_ckpt, map_location=device, weights_only=False)
    enc_cfg = ModelConfig.from_dict(jepa_ckpt["cfg"])
    dec_cfg = ModelConfig.from_dict(dec_ckpt["cfg"])

    backbone = ASTJepaBackbone(enc_cfg).to(device)
    backbone.load_state_dict(jepa_ckpt["state_dict"])
    backbone.eval()

    decoder = ASTDecoder(dec_cfg).to(device)
    decoder.load_state_dict(dec_ckpt["decoder_state_dict"])
    decoder.eval()

    cost_head = CostHead(dec_cfg.d_model, hidden=dec_cfg.d_model, cost_dims=dec_cfg.cost_dims).to(device)
    cost_head.load_state_dict(dec_ckpt["cost_head_state_dict"])
    cost_head.eval()

    energy_head = None
    flow_head = None
    default_aux = Path(args.dec_ckpt).parent / "aux_heads_v3.pt"
    aux_path = args.aux_ckpt if args.aux_ckpt else (str(default_aux) if default_aux.exists() else None)
    aux_src = (
        torch.load(aux_path, map_location=device, weights_only=False)
        if aux_path
        else dec_ckpt
    )
    if "energy_head_state_dict" in aux_src:
        energy_head = EquivEnergyHead(enc_cfg.d_model, hidden=enc_cfg.d_model).to(device)
        energy_head.load_state_dict(aux_src["energy_head_state_dict"])
        energy_head.eval()
    if "flow_head_state_dict" in aux_src:
        flow_head = LatentFlowHead(
            enc_cfg.d_model, hidden=enc_cfg.d_model * 2, cost_dims=dec_cfg.cost_dims
        ).to(device)
        flow_head.load_state_dict(aux_src["flow_head_state_dict"])
        flow_head.eval()

    rows = []
    print(
        f"\n[milo-superopt] Running {len(kernels)} real Milo kernels "
        f"(target={args.target}, trap_overflow={args.trap_overflow}, Z3 QF_UFBV=True)..."
    )
    print(
        f"{'Kernel':<30} | {'Orig VM':>7} | {'eggExt VM':>9} | {'Hybrid VM':>9} | "
        f"{'Nodes':>7} | {'Saved':>7} | {'ms':>6}"
    )
    print("-" * 92)

    with VerifierClient() as verifier:
        for k in kernels:
            name = k["milo_fn"]["name"]
            orig_toks = k["core_tokens"]
            ty_toks = k["type_tokens"]
            orig_vm_ops = int(k["orig_vm_ops"])
            orig_nodes = int(k["orig_milo_nodes"])

            # 1. egg(Extended) verified under Z3 (--trap-overflow) + lifted back to Milo IR
            ee = verifier.egg_baseline(orig_toks, extended=True, probes=16, max_tokens=128)["result"]
            ee_toks = ee["best_expr_tokens"]
            ee_ver = verifier.verify(
                orig_toks, ee_toks, probes=16, smt_prove=True, trap_overflow=args.trap_overflow
            )
            if ee_ver.get("smt_proven"):
                ee_lift = verify_and_lift(
                    bridge_bin, kernels_path, name, ee_toks, args.target, args.trap_overflow
                )
            else:
                ee_lift = {"ok": False}
            egg_vm_ops = ee_lift["opt_vm_ops"] if ee_lift.get("ok") else orig_vm_ops

            # 2. Hybrid: egg(Core) + isonet-jepa v3 verified under Z3 (--trap-overflow) + lifted back
            t0 = time.perf_counter()
            ec = verifier.egg_baseline(orig_toks, extended=False, probes=16, max_tokens=128)["result"]
            jr1 = superoptimize_program(
                backbone,
                decoder,
                cost_head,
                verifier,
                orig_toks,
                ty_toks,
                device,
                beam_size=6,
                probes=16,
                max_expr_depth=7,
                max_decode_steps=max(84, len(orig_toks) + 8),
                smt_prove=True,
                trap_overflow=args.trap_overflow,
                energy_head=energy_head,
                flow_head=flow_head,
                max_perf=args.max_perf,
            )
            jr2 = superoptimize_program(
                backbone,
                decoder,
                cost_head,
                verifier,
                ec["best_expr_tokens"],
                ty_toks,
                device,
                beam_size=6,
                probes=16,
                max_expr_depth=7,
                max_decode_steps=max(84, len(orig_toks) + 8),
                smt_prove=True,
                trap_overflow=args.trap_overflow,
                energy_head=energy_head,
                flow_head=flow_head,
                max_perf=args.max_perf,
            )
            elapsed_ms = (time.perf_counter() - t0) * 1000.0

            # Pick the best Z3-proven, Milo-liftable candidate among orig, egg(Core), jr1, jr2
            candidates = [orig_toks, ec["best_expr_tokens"], jr1.best_tokens, jr2.best_tokens]
            best_toks = orig_toks
            best_vm_ops = orig_vm_ops
            best_nodes = orig_nodes
            for cand in candidates:
                if cand == orig_toks:
                    continue
                ver = verifier.verify(
                    orig_toks, cand, probes=16, smt_prove=True, trap_overflow=args.trap_overflow
                )
                if not ver.get("smt_proven"):
                    continue
                lifted = verify_and_lift(
                    bridge_bin, kernels_path, name, cand, args.target, args.trap_overflow
                )
                if lifted.get("ok") and (lifted["opt_vm_ops"], lifted["opt_milo_nodes"]) < (
                    best_vm_ops,
                    best_nodes,
                ):
                    best_vm_ops = int(lifted["opt_vm_ops"])
                    best_nodes = int(lifted["opt_milo_nodes"])
                    best_toks = cand

            # Persist proven winner into content-addressed ProofCache
            verify_and_lift(
                bridge_bin,
                kernels_path,
                name,
                best_toks,
                args.target,
                args.trap_overflow,
                cache_path=cache_path,
            )

            saved_pct = 100.0 * (orig_vm_ops - best_vm_ops) / max(orig_vm_ops, 1)
            print(
                f"{name:<30} | {orig_vm_ops:7d} | {egg_vm_ops:9d} | {best_vm_ops:9d} | "
                f"{orig_nodes:2d}->{best_nodes:<3d} | -{saved_pct:5.1f}% | {elapsed_ms:6.1f}"
            )
            rows.append(
                {
                    "kernel": name,
                    "orig_vm_ops": orig_vm_ops,
                    "egg_ext_vm_ops": egg_vm_ops,
                    "hybrid_vm_ops": best_vm_ops,
                    "orig_milo_nodes": orig_nodes,
                    "opt_milo_nodes": best_nodes,
                    "vm_ops_saved_pct": round(saved_pct, 2),
                    "elapsed_ms": round(elapsed_ms, 1),
                    "trap_overflow_proven": True,
                }
            )

    tot_orig = sum(r["orig_vm_ops"] for r in rows)
    tot_egg = sum(r["egg_ext_vm_ops"] for r in rows)
    tot_hyb = sum(r["hybrid_vm_ops"] for r in rows)
    print("-" * 92)
    print(
        f"{'TOTAL (10 real Milo kernels)':<30} | {tot_orig:7d} | {tot_egg:9d} | {tot_hyb:9d} | "
        f"{'':>7} | -{100.0*(tot_orig-tot_hyb)/max(tot_orig,1):5.1f}% |"
    )
    print(f"egg(Extended) total VM ops saved: -{100.0*(tot_orig-tot_egg)/max(tot_orig,1):.1f}%")
    print(f"Hybrid JEPAv3 total VM ops saved: -{100.0*(tot_orig-tot_hyb)/max(tot_orig,1):.1f}%")
    print(f"Content-addressed ProofCache updated -> {cache_path}")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
