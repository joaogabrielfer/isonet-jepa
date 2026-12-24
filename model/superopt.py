"""Phase 4 (v2): Latent-Space Superoptimizer & Full Time + Space + Latency Benchmark Harness.

Compares:
  1. isonet-jepa standalone (Cost+Space-conditioned latent GD/CEM + Type-Masked Beam Search + Z3)
  2. Hybrid JEPA -> egg(Core) (global latent jump + 0.3 ms symbolic cleanup)
  3. Hybrid egg(Core) -> JEPA (fast symbolic canonicalization + latent leap when stuck)
  4. egg (Core rules)
  5. egg (Extended rules)
  6. STOKE-style MCMC (200 discrete proposals)

Tracks:
  - % programs improved (100% Z3 QF_UFBV proven)
  - Execution Time reduction (% Interaction Net steps saved)
  - Peak Space reduction (% peak live Interaction Net nodes saved)
  - Optimizer wall-clock latency (median & mean ms)
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import time
from dataclasses import dataclass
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
    orig_peak_nodes: int
    best_peak_nodes: int
    improved: bool
    space_improved: bool
    smt_proven: bool
    candidates_checked: int
    elapsed_ms: float
    orig_pretty: str = ""
    best_pretty: str = ""


def _pad_single(
    tokens: List[int], max_len: int = 128, device: torch.device = torch.device("cpu")
) -> torch.Tensor:
    arr = [ID_PAD] * max_len
    n = min(len(tokens), max_len - 2)
    arr[0] = ID_BOS
    arr[1 : 1 + n] = tokens[:n]
    arr[1 + n] = ID_EOS
    return torch.tensor([arr], dtype=torch.long, device=device)


def _scalar_cost(cost_head: CostHead, z: torch.Tensor, space_weight: float = 0.25) -> torch.Tensor:
    out = cost_head(z)
    if cost_head.predict_space:
        return out[..., 0] + space_weight * out[..., 1]
    return out


def optimize_latents(
    backbone: ASTJepaBackbone,
    cost_head: CostHead,
    z0: torch.Tensor,
    alphas: Tuple[float, ...] = (0.15, 0.5, 1.5),
    gd_steps: int = 35,
    gd_lr: float = 0.08,
    use_cem: bool = True,
    space_weight: float = 0.25,
) -> List[torch.Tensor]:
    """Search the semantic equivalence basin around `z0` for lower joint (time + space) cost."""
    device = z0.device
    latents: List[torch.Tensor] = [z0.detach().clone()]

    with torch.no_grad():
        zeros = torch.zeros_like(z0).unsqueeze(0)
        z_pred = backbone.predictor(z0.unsqueeze(0), zeros, mode=0)[0]
        latents.append(z_pred.detach().clone())

    starts = [z0.detach(), z_pred.detach()]
    batch_starts, batch_alphas = [], []
    for st in starts:
        for a in alphas:
            batch_starts.append(st)
            batch_alphas.append(a)

    z_opt = torch.stack(batch_starts, dim=0).clone().detach().requires_grad_(True)
    z_anchor = z0.detach().unsqueeze(0).expand_as(z_opt)
    alpha_t = torch.tensor(batch_alphas, dtype=torch.float32, device=device)

    opt = torch.optim.Adam([z_opt], lr=gd_lr)
    for _ in range(gd_steps):
        opt.zero_grad(set_to_none=True)
        pred_cost = _scalar_cost(cost_head, z_opt, space_weight=space_weight)
        dist_sq = ((z_opt - z_anchor) ** 2).mean(dim=-1)
        obj = (pred_cost + alpha_t * dist_sq).sum()
        obj.backward()
        opt.step()

    with torch.no_grad():
        for i in range(z_opt.shape[0]):
            latents.append(z_opt[i].detach().clone())

        if use_cem:
            scores0 = _scalar_cost(cost_head, z_opt, space_weight=space_weight) + 0.5 * (
                (z_opt - z_anchor) ** 2
            ).mean(dim=-1)
            best_idx = int(scores0.argmin().item())
            mu = z_opt[best_idx].detach().clone()
            sigma = torch.full_like(mu, 0.25)
            for _ in range(4):
                pop = mu.unsqueeze(0) + sigma.unsqueeze(0) * torch.randn(
                    (64, mu.shape[0]), device=device
                )
                scores = _scalar_cost(cost_head, pop, space_weight=space_weight) + 0.5 * (
                    (pop - z0.unsqueeze(0)) ** 2
                ).mean(dim=-1)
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
    max_expr_depth: int = 6,
    max_decode_steps: int = 80,
    smt_prove: bool = True,
    num_loops: Optional[int] = None,
    space_weight: float = 0.25,
) -> SuperoptResult:
    """Run latent-space superoptimization with joint time+space cost and Z3 verification."""
    t0 = time.perf_counter()

    orig_info = verifier.cost(orig_tokens, probes=probes)
    orig_steps = int(orig_info["total_trace_steps"])
    orig_peak = int(orig_info["peak_nodes"])
    orig_pretty = orig_info.get("pretty", "")

    with torch.no_grad():
        max_enc_len = min(backbone.cfg.max_seq_len, max(80, len(orig_tokens) + 4))
        tok_t = _pad_single(orig_tokens, max_len=max_enc_len, device=device)
        z0 = backbone.encode(tok_t, num_loops=num_loops)[0].float()

    search_latents = optimize_latents(
        backbone, cost_head, z0, space_weight=space_weight
    )

    # Target cost sweep using CostHead's feasible cost prediction at each optimized latent z*
    cand_pool: Dict[Tuple[int, ...], float] = {}
    for z_idx, z_c in enumerate(search_latents):
        if decoder.cfg.cost_conditioned:
            with torch.no_grad():
                c_pred = cost_head(z_c.unsqueeze(0))[0]
                if cost_head.predict_space:
                    ct = max(0.0, float(c_pred[0].item()))
                    cs = max(0.0, float(c_pred[1].item()))
                else:
                    ct = max(0.0, float(c_pred.item()))
                    cs = math.log1p(max(1.0, 0.5 * orig_peak))
            # Query feasible predicted cost + slightly lower ambitious cost
            if z_idx < 2:
                costs_here: List[Optional[Tuple[float, float]]] = [
                    (ct, cs),
                    (max(0.0, ct - 0.6), max(0.0, cs - 0.4)),
                ]
            else:
                costs_here = [(ct, cs)]
        else:
            costs_here = [None]

        for tc in costs_here:
            beams = type_masked_beam_search(
                decoder,
                z_c,
                type_tokens_raw,
                beam_size=beam_size,
                max_steps=max_decode_steps,
                max_expr_depth=max_expr_depth,
                length_penalty=0.1,
                target_cost=tc,
            )
            for toks, sc in beams:
                key = tuple(toks)
                if key not in cand_pool or sc > cand_pool[key]:
                    cand_pool[key] = sc

    ordered_cands = sorted(cand_pool.items(), key=lambda kv: (len(kv[0]), -kv[1]))

    best_tokens = orig_tokens
    best_steps = orig_steps
    best_peak = orig_peak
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
        cand_peak = int(res["cand_peak_nodes"])
        if cand_steps < best_steps or (cand_steps == best_steps and cand_peak < best_peak):
            best_steps = cand_steps
            best_peak = cand_peak
            best_tokens = cand_toks
            best_pretty = res.get("cand_pretty", "")
            best_smt = bool(res.get("smt_proven")) if smt_prove else True

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return SuperoptResult(
        orig_tokens=orig_tokens,
        best_tokens=best_tokens,
        orig_steps=orig_steps,
        best_steps=best_steps,
        orig_peak_nodes=orig_peak,
        best_peak_nodes=best_peak,
        improved=best_steps < orig_steps,
        space_improved=best_peak < orig_peak,
        smt_proven=best_smt,
        candidates_checked=checked,
        elapsed_ms=elapsed_ms,
        orig_pretty=orig_pretty,
        best_pretty=best_pretty,
    )


def summarize_method(name: str, rows: List[Dict]) -> Dict:
    n = len(rows)
    improved = [r for r in rows if r["improved"]]
    space_imp = [r for r in rows if r["best_peak_nodes"] < r["orig_peak_nodes"]]

    red_time_all = [
        100.0 * (r["orig_steps"] - r["best_steps"]) / max(r["orig_steps"], 1) for r in rows
    ]
    red_time_imp = [
        100.0 * (r["orig_steps"] - r["best_steps"]) / max(r["orig_steps"], 1) for r in improved
    ]
    red_space_all = [
        100.0 * (r["orig_peak_nodes"] - r["best_peak_nodes"]) / max(r["orig_peak_nodes"], 1)
        for r in rows
    ]
    latencies = [r["elapsed_ms"] for r in rows]

    return {
        "method": name,
        "count": n,
        "improved_count": len(improved),
        "improved_pct": round(100.0 * len(improved) / max(n, 1), 2),
        "space_improved_pct": round(100.0 * len(space_imp) / max(n, 1), 2),
        "avg_time_red_all_pct": round(statistics.mean(red_time_all), 2) if red_time_all else 0.0,
        "avg_time_red_imp_pct": round(statistics.mean(red_time_imp), 2) if red_time_imp else 0.0,
        "avg_space_red_all_pct": round(statistics.mean(red_space_all), 2) if red_space_all else 0.0,
        "median_ms": round(statistics.median(latencies), 2) if latencies else 0.0,
        "mean_ms": round(statistics.mean(latencies), 2) if latencies else 0.0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Benchmark isonet-jepa (time + space + latency) vs egg, MCMC, and Hybrids"
    )
    parser.add_argument("--data", type=str, default="data/dataset_100k.parquet")
    parser.add_argument("--split", type=str, default="test")
    parser.add_argument("--jepa-ckpt", type=str, default="checkpoints/jepa_backbone.pt")
    parser.add_argument("--dec-ckpt", type=str, default="checkpoints/decoder_and_cost_v2a.pt")
    parser.add_argument("--num-programs", type=int, default=150)
    parser.add_argument("--beam-size", type=int, default=6)
    parser.add_argument("--mcmc-budget", type=int, default=200)
    parser.add_argument("--probes", type=int, default=16)
    parser.add_argument("--max-ast-len", type=int, default=128)
    parser.add_argument("--max-expr-depth", type=int, default=7)
    parser.add_argument("--num-loops", type=int, default=None)
    parser.add_argument("--no-smt", action="store_true")
    parser.add_argument("--out", type=str, default="runs/superopt_benchmark_v2.json")
    args = parser.parse_args()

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

    cost_head = CostHead(dec_cfg.d_model, predict_space=dec_cfg.predict_space).to(device)
    cost_head.load_state_dict(dec_ckpt["cost_head_state_dict"])
    cost_head.eval()

    ds = ASTJepaDataset(
        args.data,
        split=args.split,
        max_ast_len=args.max_ast_len,
        limit=args.num_programs,
        keep_raw=True,
    )
    n = len(ds)
    loops_tag = f"loops={args.num_loops or enc_cfg.enc_loops}"
    print(
        f"[superopt] Benchmarking on {n} unseen '{args.split}' programs from {args.data} "
        f"({loops_tag}, cost_cond={dec_cfg.cost_conditioned}, smt={not args.no_smt})..."
    )

    jepa_rows, hyb_j2e_rows, hyb_e2j_rows = [], [], []
    egg_core_rows, egg_ext_rows, mcmc_rows = [], [], []
    examples = []

    jepa_beats_egg_core = 0
    jepa_ties_or_beats_egg_core = 0
    jepa_beats_mcmc = 0
    hyb_beats_egg_core = 0
    hyb_beats_egg_ext = 0

    with VerifierClient() as verifier:
        for i in range(n):
            orig = ds.anchor_tokens_raw[i]
            ty = ds.type_tokens_raw[i]
            max_toks = max(80, len(orig) + 8)

            # 1. Standalone JEPA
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
                max_expr_depth=args.max_expr_depth,
                max_decode_steps=max_toks,
                smt_prove=not args.no_smt,
                num_loops=args.num_loops,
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
            mc = verifier.mcmc_baseline(
                orig, budget=args.mcmc_budget, probes=args.probes, seed=42 + i
            )["result"]
            mc_ms = (time.perf_counter() - t0) * 1000.0
            mcmc_rows.append({**mc, "elapsed_ms": mc_ms})

            # 5. Hybrid: JEPA -> egg(Core) cleanup
            t0 = time.perf_counter()
            j2e_egg = verifier.egg_baseline(jr.best_tokens, extended=False, probes=args.probes)["result"]
            j2e_ms = jr.elapsed_ms + (time.perf_counter() - t0) * 1000.0
            j2e_steps = min(jr.best_steps, j2e_egg["best_steps"])
            j2e_peak = (
                j2e_egg["best_peak_nodes"]
                if j2e_egg["best_steps"] < jr.best_steps
                else min(jr.best_peak_nodes, j2e_egg["best_peak_nodes"])
            )
            hyb_j2e_rows.append(
                {
                    "orig_steps": jr.orig_steps,
                    "best_steps": j2e_steps,
                    "orig_peak_nodes": jr.orig_peak_nodes,
                    "best_peak_nodes": j2e_peak,
                    "improved": j2e_steps < jr.orig_steps,
                    "elapsed_ms": j2e_ms,
                }
            )

            # 6. Hybrid: best of (egg(Core) + JEPA on egg's output)
            e2j_best_steps = ec["best_steps"]
            e2j_best_peak = ec["best_peak_nodes"]
            e2j_ms = ec_ms
            if ec["best_steps"] > 0:
                jr2 = superoptimize_program(
                    backbone,
                    decoder,
                    cost_head,
                    verifier,
                    ec["best_expr_tokens"],
                    ty,
                    device,
                    beam_size=max(4, args.beam_size - 2),
                    probes=args.probes,
                    max_expr_depth=args.max_expr_depth,
                    max_decode_steps=max_toks,
                    smt_prove=not args.no_smt,
                    num_loops=args.num_loops,
                )
                e2j_ms += jr2.elapsed_ms
                if jr2.best_steps < e2j_best_steps or (
                    jr2.best_steps == e2j_best_steps and jr2.best_peak_nodes < e2j_best_peak
                ):
                    e2j_best_steps = jr2.best_steps
                    e2j_best_peak = jr2.best_peak_nodes
            # Also allow taking jr directly if JEPA beat egg from orig
            if jr.best_steps < e2j_best_steps or (
                jr.best_steps == e2j_best_steps and jr.best_peak_nodes < e2j_best_peak
            ):
                e2j_best_steps = jr.best_steps
                e2j_best_peak = jr.best_peak_nodes
            hyb_e2j_rows.append(
                {
                    "orig_steps": jr.orig_steps,
                    "best_steps": e2j_best_steps,
                    "orig_peak_nodes": jr.orig_peak_nodes,
                    "best_peak_nodes": e2j_best_peak,
                    "improved": e2j_best_steps < jr.orig_steps,
                    "elapsed_ms": e2j_ms,
                }
            )

            if jr.best_steps < ec["best_steps"]:
                jepa_beats_egg_core += 1
            if jr.best_steps <= ec["best_steps"]:
                jepa_ties_or_beats_egg_core += 1
            if jr.best_steps < mc["best_steps"]:
                jepa_beats_mcmc += 1
            if e2j_best_steps < ec["best_steps"]:
                hyb_beats_egg_core += 1
            if e2j_best_steps < ee["best_steps"]:
                hyb_beats_egg_ext += 1

            if jr.best_steps < ec["best_steps"] and len(examples) < 12:
                examples.append(
                    {
                        "orig": jr.orig_pretty,
                        "jepa_opt": jr.best_pretty,
                        "orig_steps": jr.orig_steps,
                        "jepa_steps": jr.best_steps,
                        "egg_core_steps": ec["best_steps"],
                        "egg_ext_steps": ee["best_steps"],
                        "mcmc_steps": mc["best_steps"],
                        "orig_peak_nodes": jr.orig_peak_nodes,
                        "jepa_peak_nodes": jr.best_peak_nodes,
                        "egg_core_peak_nodes": ec["best_peak_nodes"],
                        "smt_proven": jr.smt_proven,
                    }
                )

            if (i + 1) % 25 == 0 or i + 1 == n:
                j_imp = sum(1 for r in jepa_rows if r["improved"])
                e_imp = sum(1 for r in egg_core_rows if r["improved"])
                h_imp = sum(1 for r in hyb_e2j_rows if r["improved"])
                print(
                    f"  [{i+1:3d}/{n}] improved: JEPA={j_imp}, egg(Core)={e_imp}, "
                    f"Hybrid={h_imp} | JEPA>egg={jepa_beats_egg_core}, Hyb>eggExt={hyb_beats_egg_ext}"
                )

    summary = {
        "config": {
            "data": args.data,
            "split": args.split,
            "jepa_ckpt": args.jepa_ckpt,
            "dec_ckpt": args.dec_ckpt,
            "enc_layers": enc_cfg.enc_layers,
            "enc_loops": args.num_loops or enc_cfg.enc_loops,
            "cost_conditioned": dec_cfg.cost_conditioned,
        },
        "methods": [
            summarize_method("isonet-jepa (standalone)", jepa_rows),
            summarize_method("Hybrid: JEPA -> egg(Core)", hyb_j2e_rows),
            summarize_method("Hybrid: egg(Core) + JEPA", hyb_e2j_rows),
            summarize_method("egg (Core rules)", egg_core_rows),
            summarize_method("egg (Extended rules)", egg_ext_rows),
            summarize_method(f"MCMC (STOKE, {args.mcmc_budget} props)", mcmc_rows),
        ],
        "head_to_head": {
            "jepa_strictly_beats_egg_core": jepa_beats_egg_core,
            "jepa_ties_or_beats_egg_core": jepa_ties_or_beats_egg_core,
            "jepa_strictly_beats_mcmc": jepa_beats_mcmc,
            "hybrid_strictly_beats_egg_core": hyb_beats_egg_core,
            "hybrid_strictly_beats_egg_ext": hyb_beats_egg_ext,
            "total": n,
        },
        "examples_beating_egg": examples,
    }

    print("\n=== Superoptimizer v2 Benchmark Summary (Time + Space + Latency) ===")
    for m in summary["methods"]:
        print(
            f"  {m['method']:<28} | imp: {m['improved_pct']:5.1f}% "
            f"| time red: {m['avg_time_red_all_pct']:5.1f}% (imp {m['avg_time_red_imp_pct']:5.1f}%) "
            f"| space red: {m['avg_space_red_all_pct']:5.1f}% "
            f"| med: {m['median_ms']:6.1f} ms"
        )
    print("Head-to-head:", json.dumps(summary["head_to_head"]))

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2))
    print(f"Saved report to {out_path}")


if __name__ == "__main__":
    main()
