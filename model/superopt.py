"""Phase 4: Latent-Space Superoptimizer & Head-to-Head Benchmark Harness.

Compares:
  1. isonet-jepa Latent Superoptimizer (GD + CEM on CostHead C_omega + Type-Masked Beam Search + Z3)
  2. Equality Saturation (`egg` Core rules — same rules seen in training data)
  3. Equality Saturation (`egg` Extended rules — superset with held-out algebraic/if-lifting rules)
  4. STOKE-style MCMC Superoptimizer (discrete Metropolis-Hastings over Core AST)
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch

from model.architecture import ASTDecoder, ASTJepaBackbone, CostHead, ModelConfig
from model.dataset import ASTJepaDataset
from model.decoding import type_masked_beam_search
from model.verifier_client import VerifierClient
from model.vocab import ID_BOS, ID_EOS, ID_PAD


@dataclass
class SuperoptResult:
    orig_tokens: List[int]
    best_tokens: List[int]
    orig_steps: int
    best_steps: int
    improved: bool
    smt_proven: bool
    candidates_checked: int
    elapsed_ms: float
    orig_pretty: str = ""
    best_pretty: str = ""


def _pad_single(tokens: List[int], max_len: int = 80, device: torch.device = torch.device("cpu")) -> torch.Tensor:
    arr = [ID_PAD] * max_len
    n = min(len(tokens), max_len - 2)
    arr[0] = ID_BOS
    arr[1 : 1 + n] = tokens[:n]
    arr[1 + n] = ID_EOS
    return torch.tensor([arr], dtype=torch.long, device=device)


def optimize_latents(
    backbone: ASTJepaBackbone,
    cost_head: CostHead,
    z0: torch.Tensor,
    alphas: Tuple[float, ...] = (0.15, 0.5, 1.5),
    gd_steps: int = 40,
    gd_lr: float = 0.08,
    use_cem: bool = True,
) -> List[torch.Tensor]:
    """Search the semantic equivalence basin around `z0` for lower predicted cost C_omega(z)."""
    device = z0.device
    latents: List[torch.Tensor] = [z0.detach().clone()]

    # Include the predictor's equivalence-basin hop P_phi(z0, 0)
    with torch.no_grad():
        zeros = torch.zeros_like(z0).unsqueeze(0)
        z_pred = backbone.predictor(z0.unsqueeze(0), zeros, mode=0)[0]
        latents.append(z_pred.detach().clone())

    # Batched gradient descent across multiple basin-stiffness alphas and both start points
    starts = [z0.detach(), z_pred.detach()]
    batch_starts = []
    batch_alphas = []
    for st in starts:
        for a in alphas:
            batch_starts.append(st)
            batch_alphas.append(a)

    z_opt = torch.stack(batch_starts, dim=0).clone().detach().requires_grad_(True)  # [M, D]
    z_anchor = z0.detach().unsqueeze(0).expand_as(z_opt)
    alpha_t = torch.tensor(batch_alphas, dtype=torch.float32, device=device)

    opt = torch.optim.Adam([z_opt], lr=gd_lr)
    for _ in range(gd_steps):
        opt.zero_grad(set_to_none=True)
        pred_cost = cost_head(z_opt)
        dist_sq = ((z_opt - z_anchor) ** 2).mean(dim=-1)
        obj = (pred_cost + alpha_t * dist_sq).sum()
        obj.backward()
        opt.step()

    with torch.no_grad():
        for i in range(z_opt.shape[0]):
            latents.append(z_opt[i].detach().clone())

        # Optional Cross-Entropy Method (CEM) local exploration around best GD latent
        if use_cem:
            best_idx = int((cost_head(z_opt) + 0.5 * ((z_opt - z_anchor) ** 2).mean(dim=-1)).argmin().item())
            mu = z_opt[best_idx].detach().clone()
            sigma = torch.full_like(mu, 0.25)
            for _ in range(4):
                pop = mu.unsqueeze(0) + sigma.unsqueeze(0) * torch.randn((64, mu.shape[0]), device=device)
                scores = cost_head(pop) + 0.5 * ((pop - z0.unsqueeze(0)) ** 2).mean(dim=-1)
                elite_idx = torch.topk(scores, k=12, largest=False).indices
                elites = pop[elite_idx]
                mu = elites.mean(dim=0)
                sigma = elites.std(dim=0).clamp(min=0.05)
            latents.append(mu.detach().clone())

    return latents


def superoptimize_program(
    backbone: ASTJepaBackbone,
    decoder: ASTDecoder,
    cost_head: CostHead,
    verifier: VerifierClient,
    orig_tokens: List[int],
    type_tokens_raw: List[int],
    device: torch.device,
    beam_size: int = 6,
    probes: int = 16,
    smt_prove: bool = True,
) -> SuperoptResult:
    """Run the full Phase 4 latent-space superoptimizer on a single program."""
    t0 = time.perf_counter()

    # Exact baseline cost of orig
    orig_info = verifier.cost(orig_tokens, probes=probes)
    orig_steps = int(orig_info["total_trace_steps"])
    orig_pretty = orig_info.get("pretty", "")

    # 1. Encode original program
    with torch.no_grad():
        tok_t = _pad_single(orig_tokens, max_len=80, device=device)
        z0 = backbone.encode(tok_t)[0].float()

    # 2. Optimize z in the semantic equivalence basin
    search_latents = optimize_latents(backbone, cost_head, z0)

    # 3. Decode diverse candidates with type-masked beam search
    cand_pool: Dict[Tuple[int, ...], float] = {}
    for z_c in search_latents:
        beams = type_masked_beam_search(
            decoder,
            z_c,
            type_tokens_raw,
            beam_size=beam_size,
            max_expr_depth=6,
            length_penalty=0.1,
        )
        for toks, sc in beams:
            key = tuple(toks)
            if key not in cand_pool or sc > cand_pool[key]:
                cand_pool[key] = sc

    # Order candidates: shorter / higher-scoring first (fast verification pruning)
    ordered_cands = sorted(cand_pool.items(), key=lambda kv: (len(kv[0]), -kv[1]))

    best_tokens = orig_tokens
    best_steps = orig_steps
    best_pretty = orig_pretty
    best_smt = True
    checked = 0

    for key, _sc in ordered_cands:
        cand_toks = list(key)
        if cand_toks == orig_tokens:
            continue
        checked += 1
        res = verifier.verify(
            orig_tokens, cand_toks, probes=probes, smt_prove=smt_prove, smt_timeout_ms=1000
        )
        if not res.get("ok") or not res.get("fuzz_equiv"):
            continue
        if smt_prove and not res.get("smt_proven"):
            continue
        cand_steps = int(res["cand_steps"])
        if cand_steps < best_steps:
            best_steps = cand_steps
            best_tokens = cand_toks
            best_pretty = res.get("cand_pretty", "")
            best_smt = bool(res.get("smt_proven")) if smt_prove else True

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return SuperoptResult(
        orig_tokens=orig_tokens,
        best_tokens=best_tokens,
        orig_steps=orig_steps,
        best_steps=best_steps,
        improved=best_steps < orig_steps,
        smt_proven=best_smt,
        candidates_checked=checked,
        elapsed_ms=elapsed_ms,
        orig_pretty=orig_pretty,
        best_pretty=best_pretty,
    )


def summarize_method(name: str, rows: List[Dict]) -> Dict:
    n = len(rows)
    improved = [r for r in rows if r["improved"]]
    pct_improved = 100.0 * len(improved) / max(n, 1)

    red_all = [
        100.0 * (r["orig_steps"] - r["best_steps"]) / max(r["orig_steps"], 1)
        for r in rows
    ]
    red_imp = [
        100.0 * (r["orig_steps"] - r["best_steps"]) / max(r["orig_steps"], 1)
        for r in improved
    ]
    latencies = [r["elapsed_ms"] for r in rows]

    return {
        "method": name,
        "count": n,
        "improved_count": len(improved),
        "improved_pct": round(pct_improved, 2),
        "avg_step_reduction_all_pct": round(statistics.mean(red_all), 2) if red_all else 0.0,
        "avg_step_reduction_improved_pct": round(statistics.mean(red_imp), 2) if red_imp else 0.0,
        "median_ms": round(statistics.median(latencies), 2) if latencies else 0.0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark isonet-jepa superoptimizer vs egg & MCMC")
    parser.add_argument("--data", type=str, default="data/dataset_100k.parquet")
    parser.add_argument("--split", type=str, default="test")
    parser.add_argument("--jepa-ckpt", type=str, default="checkpoints/jepa_backbone.pt")
    parser.add_argument("--dec-ckpt", type=str, default="checkpoints/decoder_and_cost.pt")
    parser.add_argument("--num-programs", type=int, default=150)
    parser.add_argument("--beam-size", type=int, default=6)
    parser.add_argument("--mcmc-budget", type=int, default=200)
    parser.add_argument("--probes", type=int, default=16)
    parser.add_argument("--no-smt", action="store_true")
    parser.add_argument("--out", type=str, default="runs/superopt_benchmark.json")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    jepa_ckpt = torch.load(args.jepa_ckpt, map_location=device, weights_only=False)
    dec_ckpt = torch.load(args.dec_ckpt, map_location=device, weights_only=False)
    cfg = ModelConfig(**jepa_ckpt["cfg"])

    backbone = ASTJepaBackbone(cfg).to(device)
    backbone.load_state_dict(jepa_ckpt["state_dict"])
    backbone.eval()

    decoder = ASTDecoder(cfg).to(device)
    decoder.load_state_dict(dec_ckpt["decoder_state_dict"])
    decoder.eval()

    cost_head = CostHead(cfg.d_model).to(device)
    cost_head.load_state_dict(dec_ckpt["cost_head_state_dict"])
    cost_head.eval()

    ds = ASTJepaDataset(args.data, split=args.split, limit=args.num_programs)
    n = len(ds)
    print(f"[superopt] Benchmarking on {n} unseen '{args.split}' programs (device={device}, smt={not args.no_smt})...")

    jepa_rows, egg_core_rows, egg_ext_rows, mcmc_rows = [], [], [], []
    examples = []
    jepa_beats_egg_core = 0
    jepa_ties_or_beats_egg_core = 0
    jepa_beats_mcmc = 0

    with VerifierClient() as verifier:
        for i in range(n):
            orig = ds.anchor_tokens_raw[i]
            ty = ds.type_tokens_raw[i]

            # 1. JEPA Latent Superoptimizer
            jr = superoptimize_program(
                backbone,
                decoder,
                cost_head,
                verifier,
                orig,
                ty,
                device,
                beam_size=args.beam_size,
                probes=args.probes,
                smt_prove=not args.no_smt,
            )
            jepa_rows.append(jr.__dict__)

            # 2. egg (Core rules)
            t0 = time.perf_counter()
            ec = verifier.egg_baseline(orig, extended=False, probes=args.probes)["result"]
            ec_ms = (time.perf_counter() - t0) * 1000.0
            egg_core_rows.append({**ec, "elapsed_ms": ec_ms})

            # 3. egg (Extended rules)
            t0 = time.perf_counter()
            ee = verifier.egg_baseline(orig, extended=True, probes=args.probes)["result"]
            ee_ms = (time.perf_counter() - t0) * 1000.0
            egg_ext_rows.append({**ee, "elapsed_ms": ee_ms})

            # 4. STOKE-style MCMC
            t0 = time.perf_counter()
            mc = verifier.mcmc_baseline(orig, budget=args.mcmc_budget, probes=args.probes, seed=42 + i)["result"]
            mc_ms = (time.perf_counter() - t0) * 1000.0
            mcmc_rows.append({**mc, "elapsed_ms": mc_ms})

            if jr.best_steps < ec["best_steps"]:
                jepa_beats_egg_core += 1
            if jr.best_steps <= ec["best_steps"]:
                jepa_ties_or_beats_egg_core += 1
            if jr.best_steps < mc["best_steps"]:
                jepa_beats_mcmc += 1

            if jr.improved and len(examples) < 10:
                examples.append(
                    {
                        "orig": jr.orig_pretty,
                        "jepa_opt": jr.best_pretty,
                        "orig_steps": jr.orig_steps,
                        "jepa_steps": jr.best_steps,
                        "egg_core_steps": ec["best_steps"],
                        "mcmc_steps": mc["best_steps"],
                        "smt_proven": jr.smt_proven,
                    }
                )

            if (i + 1) % 25 == 0 or i + 1 == n:
                j_imp = sum(1 for r in jepa_rows if r["improved"])
                e_imp = sum(1 for r in egg_core_rows if r["improved"])
                m_imp = sum(1 for r in mcmc_rows if r["improved"])
                print(
                    f"  [{i+1:3d}/{n}] improved so far: JEPA={j_imp}, egg(Core)={e_imp}, MCMC={m_imp}"
                )

    summary = {
        "methods": [
            summarize_method("isonet-jepa (Latent GD+CEM)", jepa_rows),
            summarize_method("egg (Core rules)", egg_core_rows),
            summarize_method("egg (Extended rules)", egg_ext_rows),
            summarize_method(f"MCMC (STOKE-style, {args.mcmc_budget} props)", mcmc_rows),
        ],
        "head_to_head": {
            "jepa_strictly_beats_egg_core": jepa_beats_egg_core,
            "jepa_ties_or_beats_egg_core": jepa_ties_or_beats_egg_core,
            "jepa_strictly_beats_mcmc": jepa_beats_mcmc,
            "total": n,
        },
        "examples": examples,
    }

    print("\n=== Superoptimizer Benchmark Summary ===")
    for m in summary["methods"]:
        print(
            f"  {m['method']:<34} | improved: {m['improved_pct']:5.1f}% ({m['improved_count']:3d}/{m['count']}) "
            f"| avg red (all): {m['avg_step_reduction_all_pct']:5.1f}% "
            f"| avg red (imp): {m['avg_step_reduction_improved_pct']:5.1f}% "
            f"| med: {m['median_ms']:6.1f} ms"
        )
    print("Head-to-head:", json.dumps(summary["head_to_head"]))

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2))
    print(f"Saved full benchmark report to {out_path}")


if __name__ == "__main__":
    main()
