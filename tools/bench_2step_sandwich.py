"""True 2-Step ("Sandwich") Optimization Pipeline Benchmark (`tools/bench_2step_sandwich.py`)
using Milo `0238c1d`:
  Step 1: Neural M5 Annotator (`m5_hardware_v5.pt`) generates `--pass-plan <plan.json>`
  Step 2: `milo-opt` runs `constants -> specialize -> inline -> fold` guided by `<plan.json>`
  Step 3: `milo-superopt --dump-v4 --pass-plan` harvests the newly-exposed post-inline/post-specialize
          pure regions, `jepa_v5 + decoder_v5_dpo` optimizes them (100% Z3 --trap-overflow + Milo
          `v4lib.prove`), and `milo-superopt native --pass-plan --rewrites` times:
            - `as it is` (No-JEPA baseline)
            - `pass-plan` (Step 1+2 only)
            - `pass-plan + egg` (Step 1+2 + No-JEPA egg)
            - `pass-plan + egg + jepa_v5` (Full 2-Step JEPA Sandwich!)
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch

from model.architecture import (
    ASTDecoder,
    ASTJepaBackbone,
    CostHead,
    EquivEnergyHead,
    LatentFlowHead,
    ModelConfig,
)
from model.m5_advisor import generate_pass_plan
from model.superopt import clif_cost_key, superoptimize_program
from model.verifier_client import VerifierClient
from model.vocab import ID_T_VEC2, _SIMD_TOKEN_IDS

MILO_ROOT = Path("/home/joaogabriel/.t3/worktrees/milo/superopt")
MILO_SO = MILO_ROOT / "superopt"
MILO_SO_BIN = MILO_SO / "target/release/milo-superopt"
MILO_PROGS = MILO_ROOT / "programs"
AST_JEPA_ROOT = Path("/home/joaogabriel/personal/programming/projects/ast-jepa")

_SCALAR_DISALLOWED = frozenset(_SIMD_TOKEN_IDS) | {ID_T_VEC2}


def _milo_region_name(entry: dict) -> str:
    f = entry["milo_fn"]
    return json.dumps(
        [[p["ty"] for p in f["params"]], f["body"], entry.get("proven_ranges")],
        sort_keys=True,
    )


def _normalize_bounds(raw_bounds) -> Optional[List[Optional[Tuple[int, int]]]]:
    if not raw_bounds or not isinstance(raw_bounds, list):
        return None
    out: List[Optional[Tuple[int, int]]] = []
    any_b = False
    for b in raw_bounds:
        if isinstance(b, (list, tuple)) and len(b) == 2 and b[0] is not None and b[1] is not None:
            out.append((int(b[0]), int(b[1])))
            any_b = True
        else:
            out.append(None)
    return out if any_b else None


def _run_sandwich_for_program(
    label: str,
    rel: str,
    rounds: int,
    plan_path: Path,
    backbone: ASTJepaBackbone,
    decoder: ASTDecoder,
    cost_head: CostHead,
    energy_head: EquivEnergyHead,
    flow_head: LatentFlowHead,
    device: torch.device,
    top_n_search: int = 40,
) -> dict:
    prog = MILO_PROGS / rel
    t0 = time.perf_counter()
    print(f"\n=== 2-Step Sandwich Pipeline: {label} ({rel}, {rounds} rounds) ===", flush=True)

    with tempfile.TemporaryDirectory(prefix=f"sandwich_{label}_") as tmp_s:
        tmp = Path(tmp_s)
        dump_base = tmp / "dump_base.json"
        dump_plan = tmp / "dump_plan.json"

        # Step 2 harvest: compare default IR vs post-pass-plan IR!
        subprocess.run(
            [str(MILO_SO_BIN), "--dump-v4", str(dump_base), str(prog), "--limit", "15"],
            check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        subprocess.run(
            [str(MILO_SO_BIN), "--dump-v4", str(dump_plan), str(prog), "--pass-plan", str(plan_path), "--limit", "15"],
            check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )

        # Tokenize post-plan dump using Milo's v4_tokens.py (in-process via subprocess)
        env = dict(os.environ)
        env["ISONET_JEPA"] = str(AST_JEPA_ROOT)
        env["PYTHONPATH"] = f"{AST_JEPA_ROOT}:{MILO_SO}"

        tok_plan = dump_plan
        subprocess.run(
            [sys.executable, str(MILO_SO / "v4_tokens.py"), str(tok_plan)],
            check=True, env=env, stdout=subprocess.DEVNULL,
        )

        base_entries = json.loads(dump_base.read_text())
        plan_entries = json.loads(tok_plan.read_text())
        base_names = {_milo_region_name(e) for e in base_entries}
        plan_names = {_milo_region_name(e) for e in plan_entries}
        new_regions = plan_names - base_names
        print(
            f"  [Step 1+2 IR] base_regions={len(base_entries)} -> post_plan_regions={len(plan_entries)} "
            f"(+{len(new_regions)} brand-new post-inline/spec regions!)",
            flush=True,
        )

        # Seed found map from existing verified v5 + v4 + egg discoveries
        found_map: Dict[str, Dict[Tuple[int, ...], str]] = {}
        for gz_path, tag_ov in [
            (MILO_SO / "data/found_v4.jsonl.gz", None),
            (AST_JEPA_ROOT / "runs/found_v5_pure.jsonl.gz", "v5"),
            (AST_JEPA_ROOT / "runs/found_v5_combined.jsonl.gz", "v5"),
        ]:
            if not gz_path.exists():
                continue
            with gzip.open(gz_path, "rt") as f:
                for line in f:
                    if not line.strip():
                        continue
                    r = json.loads(line)
                    slot = found_map.setdefault(r["name"], {})
                    for item in r["found"]:
                        t = tuple(int(z) for z in item["tokens"])
                        if any(z in _SCALAR_DISALLOWED for z in t):
                            continue
                        by = tag_ov if tag_ov else item["by"]
                        if by != "egg":
                            by = "v5"
                        slot.setdefault(t, by)

        # Step 3: Run JEPA v5 + egg on the hottest post-plan regions (especially brand-new ones!)
        hot_plan = [e for e in plan_entries if e.get("core_tokens") and e.get("type_tokens") and int(e.get("runs", 0)) > 0]
        hot_plan.sort(key=lambda e: (-int(e.get("runs", 0)), len(e["core_tokens"])))
        # Prioritize top-N hot + top-15 brand-new post-plan regions!
        selected = []
        seen_sel = set()
        for e in hot_plan[:top_n_search]:
            k = _milo_region_name(e)
            if k not in seen_sel:
                seen_sel.add(k)
                selected.append(e)
        for e in hot_plan:
            k = _milo_region_name(e)
            if k in new_regions and k not in seen_sel:
                seen_sel.add(k)
                selected.append(e)
                if len(selected) >= top_n_search + 15:
                    break

        step3_new_wins = 0
        with VerifierClient() as verifier:
            for e in selected:
                orig = [int(t) for t in e["core_tokens"]]
                ty = [int(t) for t in e["type_tokens"]]
                p_bounds = _normalize_bounds(e.get("proven_ranges"))
                rname = _milo_region_name(e)
                orig_info = verifier.cost(orig, probes=16, trap_overflow=True)
                orig_clif = orig_info.get("clif")
                if not orig_clif:
                    continue
                slot = found_map.setdefault(rname, {})

                # egg baseline
                try:
                    eb = verifier.egg_baseline(orig, extended=True, probes=16, max_tokens=128)
                    if "result" in eb:
                        et = [int(t) for t in eb["result"]["best_expr_tokens"]]
                        if et != orig and not any(z in _SCALAR_DISALLOWED for z in et):
                            vr = verifier.verify(orig, et, probes=16, smt_prove=True, trap_overflow=True, param_bounds=p_bounds)
                            if vr.get("ok") and vr.get("smt_proven"):
                                slot.setdefault(tuple(et), "egg")
                except Exception:
                    pass

                # JEPA v5 DPO search
                try:
                    res = superoptimize_program(
                        backbone, decoder, cost_head, verifier, orig, ty, device,
                        beam_size=8, probes=16, max_decode_steps=min(128, max(84, len(orig) + 8)),
                        smt_prove=True, trap_overflow=True,
                        energy_head=energy_head, flow_head=flow_head,
                        clif_cost_head=cost_head, clif_flow_head=flow_head,
                        cost_metric="clif", max_perf=True, param_bounds=p_bounds,
                    )
                    if res.best_tokens != orig and not any(z in _SCALAR_DISALLOWED for z in res.best_tokens):
                        cc = verifier.cost(res.best_tokens, probes=4, trap_overflow=True).get("clif")
                        if cc and clif_cost_key(cc) < clif_cost_key(orig_clif):
                            bt = tuple(int(z) for z in res.best_tokens)
                            if bt not in slot:
                                step3_new_wins += 1
                            slot[bt] = "v5"
                except Exception:
                    pass

        found_jsonl = tmp / "found_sandwich.jsonl"
        with found_jsonl.open("w") as f:
            for rname, sm in found_map.items():
                if rname in plan_names and sm:
                    f.write(json.dumps({"name": rname, "found": [{"by": b, "tokens": list(t)} for t, b in sm.items()]}) + "\n")

        # Lift & independently re-prove with Milo's own optimize_v4.py choose!
        rewrites_json = tmp / "rewrites_sandwich.json"
        ch = subprocess.run(
            [sys.executable, str(MILO_SO / "optimize_v4.py"), "choose", str(tok_plan), str(found_jsonl), str(rewrites_json)],
            env=env, capture_output=True, text=True, check=True,
        )
        print("  [Milo choose]", " | ".join(l.strip() for l in ch.stdout.splitlines() if l.strip()), flush=True)

        # Native interleaved timing via `milo-superopt native --pass-plan --rewrites`!
        nat = subprocess.run(
            [
                str(MILO_SO_BIN), "native", str(prog),
                "--pass-plan", str(plan_path),
                "--rewrites", str(rewrites_json),
                "--rounds", str(rounds),
                "--sets", "egg/egg,v5",
            ],
            capture_output=True, text=True, check=True,
        )
        print(nat.stdout.strip(), flush=True)

        return {
            "program": label,
            "rel": rel,
            "rounds": rounds,
            "base_regions": len(base_entries),
            "post_plan_regions": len(plan_entries),
            "brand_new_post_plan_regions": len(new_regions),
            "step3_new_v5_wins": step3_new_wins,
            "choose_summary": ch.stdout.strip(),
            "native_output": nat.stdout.strip(),
            "elapsed_s": round(time.perf_counter() - t0, 1),
        }


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark true 2-Step Sandwich pipeline on Milo 0238c1d")
    parser.add_argument("--jepa-ckpt", type=str, default="checkpoints/v5/jepa_v5.pt")
    parser.add_argument("--dec-ckpt", type=str, default="checkpoints/v5/decoder_v5_dpo.pt")
    parser.add_argument("--m5-ckpt", type=str, default="checkpoints/v5/m5_hardware_v5.pt")
    parser.add_argument("--m5-input", type=str, default="data/milo_m5_644d2b7/pure_costs.jsonl")
    parser.add_argument("--fresh-plan", action="store_true", help="Ignore old oracle plans; generate fresh m5_callsites plan from --m5-input")
    parser.add_argument("--out", type=str, default="runs/m5_2step_sandwich_bench.json")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    jc = torch.load(args.jepa_ckpt, map_location=device, weights_only=False)
    dc = torch.load(args.dec_ckpt, map_location=device, weights_only=False)
    enc_cfg = ModelConfig.from_dict(jc["cfg"])
    dec_cfg = ModelConfig.from_dict(dc["cfg"])

    backbone = ASTJepaBackbone(enc_cfg).to(device).eval()
    backbone.load_state_dict(jc["state_dict"])
    decoder = ASTDecoder(dec_cfg).to(device).eval()
    decoder.load_state_dict(dc["decoder_state_dict"])
    cost_head = CostHead(dec_cfg.d_model, hidden=dec_cfg.d_model, cost_dims=dec_cfg.cost_dims).to(device).eval()
    cost_head.load_state_dict(dc["cost_head_state_dict"])
    energy_head = EquivEnergyHead(enc_cfg.d_model, hidden=enc_cfg.d_model).to(device).eval()
    energy_head.load_state_dict(dc["energy_head_state_dict"])
    flow_head = LatentFlowHead(enc_cfg.d_model, hidden=enc_cfg.d_model * 2, cost_dims=dec_cfg.cost_dims).to(device).eval()
    flow_head.load_state_dict(dc["flow_head_state_dict"])

    targets = [
        ("chess_fast", "3-chess/fast.milo", 35),
        ("chess_clear", "3-chess/main.milo", 9),
        ("bzip2", "6-bzip2/main.milo", 7),
        ("inflate_fast", "4-inflate/fast.milo", 9),
    ]

    results = []
    for label, rel, rounds in targets:
        # Use oracle plan if saved by train_m5_annotator (unless --fresh-plan), else generate fresh m5_callsites plan
        oracle_p = Path(f"runs/m5_oracle_plan_{label}.json")
        use_oracle = False
        if (not args.fresh_plan) and oracle_p.exists():
            op_data = json.loads(oracle_p.read_text())
            use_oracle = any(v.get("inline_limit", 12) > 12 for v in op_data.get("by_hash", {}).values())
        if use_oracle:
            plan_path = oracle_p
        else:
            plan_path = Path(f"runs/m5_sandwich_plan_{label}.json")
            generate_pass_plan(
                Path(args.m5_input), Path(args.m5_ckpt), plan_path, program_filter=rel,
                max_spec_bytes=480.0, min_spec_prob=0.30,
                inline_boost_bytes=180.0, inline_boost_prob=0.45,
                inline_boost_limit=36, default_small=12, inline_max_added=600,
                emit_callsites=True,
            )
        r = _run_sandwich_for_program(
            label, rel, rounds, plan_path,
            backbone, decoder, cost_head, energy_head, flow_head, device,
        )
        results.append(r)

    Path(args.out).write_text(json.dumps(results, indent=2))
    print(f"\nSaved full 2-Step Sandwich benchmark -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
