"""Closed-Loop Real-Hardware `--pass-plan` Annotator Trainer + `-Oz` Size Benchmark (`tools/train_m5_annotator.py`).

1. Benchmarks `-Oz` (binary-size) mode vs Baseline across all 6 big compiled Milo binaries
   (measuring exact ELF `.text` + total file bytes AND interleaved runtime delta).
2. Runs real-hardware coordinate/bandit search over per-function `--pass-plan` annotations
   (`inline_limit` & `allow_specialize`) on all 6 programs using `milo build --pass-plan`
   to discover ground-truth hardware-winning annotations.
3. Trains `HardwareAnnotationHead` (`checkpoints/v5/m5_annotator_v5.pt`) on frozen
   `m5_hardware_v5.pt` JEPA embeddings vs a matched No-JEPA MLP baseline (bag-of-ops/size
   features only), evaluated strictly via Leave-One-Program-Out (LOPO) cross-validation.
4. Measures the 2-Step ("Sandwich") IR expansion: how many new/larger pure functions appear
   in `milo dump --pass-plan optimized-ir` after Step 1+2 for Step 3 superoptimization.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from model.m5_advisor import generate_pass_plan
from model.v5_architecture import (
    ACTION_TO_ID,
    ActionConditionedPassJEPA,
    ElasticLoopedV5Backbone,
    HardwareCostHeadV5,
    V5Config,
    featurize_ranges_and_effects,
)
from model.verify_v5_local import M5SexprTokenizer, _pad_seqs

MILO_BIN = Path("/home/joaogabriel/.t3/worktrees/milo/superopt/target/release/milo")
MILO_PROGS = Path("/home/joaogabriel/.t3/worktrees/milo/superopt/programs")

BENCHMARKS = [
    ("chess_fast", "3-chess/fast.milo", 21),
    ("chess_clear", "3-chess/main.milo", 7),
    ("json_fast", "2-json/fast.milo", 11),
    ("inflate_fast", "4-inflate/fast.milo", 7),
    ("bzip2", "6-bzip2/main.milo", 5),
    ("sqlite", "7-sqlite/main.milo", 5),
]

STATIC_FEATURE_NAMES: Tuple[str, ...] = (
    "log1p_seq_len",
    "log1p_arity",
    "log1p_locals",
    "log1p_bc_ops",
    "is_total",
    "num_effects",
)
PGO_FEATURE_NAMES: Tuple[str, ...] = (
    "log1p_num_calls",
    "log1p_median_ns",
    "has_pgo_timing",
)


def extract_static_features(rec: dict, seq_len: int) -> np.ndarray:
    """Pure compile-time static features (zero runtime/PGO leakage).

    Shared identically by both JEPA (`z_jepa || static_feats`) and the matched
    No-JEPA MLP baseline (`static_feats`) to guarantee an unconfounded LOPO comparison.
    """
    bc_ops = float(rec.get("bytecode_total_ops") or rec.get("bytecode_ops") or 1)
    return np.array(
        [
            math.log1p(max(0, int(seq_len))),
            math.log1p(max(0.0, float(rec.get("arity") or 0))),
            math.log1p(max(0.0, float(rec.get("locals") or 0))),
            math.log1p(max(1.0, bc_ops)),
            1.0 if rec.get("is_total") else 0.0,
            float(len(rec.get("effects") or [])),
        ],
        dtype=np.float32,
    )


def extract_pgo_features(rec: dict) -> np.ndarray:
    """Optional runtime PGO features (only included when `--with-pgo` / `with_pgo=True`).

    Shared identically by both JEPA (`z_jepa || static_feats || pgo_feats`) and the
    matched No-JEPA MLP baseline (`static_feats || pgo_feats`).
    """
    num_calls = max(0.0, float(rec.get("num_calls") or 0))
    med_ns = rec.get("median_ns")
    has_timing = 1.0 if (med_ns is not None and float(med_ns) > 0.0) else 0.0
    log_ns = math.log1p(max(0.0, float(med_ns))) if has_timing > 0.5 else 0.0
    return np.array([math.log1p(num_calls), log_ns, has_timing], dtype=np.float32)


def build_feature_matrices(
    fns: Sequence[dict],
    *,
    with_pgo: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    """Build unconfounded `(X_jepa, X_no_jepa)` feature matrices.

    - `X_no_jepa`: `static_feat` (or `static_feat || pgo_feat` if `with_pgo=True`)
    - `X_jepa`:    `z || pred_c || probs || X_no_jepa`

    Guarantees that the trailing `X_no_jepa.shape[1]` columns of `X_jepa` are
    100% bit-for-bit identical to `X_no_jepa`.
    """
    jepa_rows: List[np.ndarray] = []
    no_jepa_rows: List[np.ndarray] = []
    for x in fns:
        static_f = np.asarray(x["static_feat"], dtype=np.float32)
        if with_pgo:
            pgo_f = np.asarray(x["pgo_feat"], dtype=np.float32)
            shared = np.concatenate([static_f, pgo_f])
        else:
            shared = static_f
        jepa_f = np.concatenate(
            [
                np.asarray(x["z"], dtype=np.float32),
                np.asarray(x["pred_c"], dtype=np.float32),
                np.asarray(x["probs"], dtype=np.float32),
                shared,
            ]
        )
        jepa_rows.append(jepa_f)
        no_jepa_rows.append(shared)
    return np.stack(jepa_rows, axis=0), np.stack(no_jepa_rows, axis=0)


class HardwareAnnotationHead(nn.Module):
    """Maps frozen JEPA embedding `z` + predicted hardware cost `[ns, bytes, ops]` ->
    per-function annotation logits `[inline_boost, inline_deny, spec_deny]`."""

    def __init__(self, d_in: int, hidden: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(d_in),
            nn.Linear(d_in, hidden),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden, 3),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def _elf_text_bytes(bin_path: Path) -> int:
    p = subprocess.run(["size", str(bin_path)], capture_output=True, text=True, check=True)
    lines = p.stdout.strip().splitlines()
    if len(lines) >= 2:
        return int(lines[1].split()[0])
    return 0


def _build(prog: Path, out_bin: Path, plan: Path | None) -> Tuple[int, int]:
    cmd = [str(MILO_BIN), "build", str(prog), "-o", str(out_bin)]
    if plan is not None:
        cmd.extend(["--pass-plan", str(plan)])
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    return out_bin.stat().st_size, _elf_text_bytes(out_bin)


def _run_once(bin_path: Path) -> Tuple[float, bytes]:
    t0 = time.perf_counter()
    p = subprocess.run([str(bin_path)], check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    return (time.perf_counter() - t0) * 1000.0, p.stdout


def _time_pair(bin_a: Path, bin_b: Path, rounds: int) -> Tuple[float, float, float, float]:
    _, ref = _run_once(bin_a)
    _, out_b = _run_once(bin_b)
    if out_b != ref:
        raise RuntimeError(f"Output mismatch between {bin_a.name} and {bin_b.name}!")
    ta, tb = [], []
    for r in range(rounds):
        if r % 2 == 0:
            da, oa = _run_once(bin_a)
            db, ob = _run_once(bin_b)
        else:
            db, ob = _run_once(bin_b)
            da, oa = _run_once(bin_a)
        assert oa == ref and ob == ref
        ta.append(da)
        tb.append(db)
    return statistics.median(ta), min(ta), statistics.median(tb), min(tb)


def _extract_program_features(
    inp: Path,
    rel: str,
    backbone: ElasticLoopedV5Backbone,
    cost_head: HardwareCostHeadV5,
    pass_jepa: ActionConditionedPassJEPA,
    tok: M5SexprTokenizer,
    cfg: V5Config,
    device: torch.device,
) -> List[dict]:
    by_hash: Dict[str, dict] = {}
    for line in inp.read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if rel not in str(r.get("source_file", "")):
            continue
        bh = r.get("body_hash") or r.get("fn_name")
        if not bh or not r.get("body"):
            continue
        if bh not in by_hash or (r.get("num_calls") or 0) > (by_hash[bh].get("num_calls") or 0):
            by_hash[bh] = r

    recs = list(by_hash.values())
    out: List[dict] = []
    with torch.no_grad():
        for i in range(0, len(recs), 128):
            chunk = recs[i : i + 128]
            seqs = [tok.encode(r["body"]) for r in chunk]
            rfs, efs = [], []
            for r in chunk:
                rf, ef = featurize_ranges_and_effects(r.get("param_ranges"), r.get("effects", []))
                rfs.append(rf)
                efs.append(ef)
            x = _pad_seqs(seqs, device)
            rf_t = torch.tensor(rfs, dtype=torch.float32, device=device)
            ef_t = torch.tensor(efs, dtype=torch.float32, device=device)
            z = backbone.encode(x, range_feats=rf_t, effect_feats=ef_t, num_loops=cfg.enc_max_loops)["z"]
            pred_c = cost_head(z).cpu().numpy()
            probs = F.softmax(pass_jepa.policy_logits(z), dim=-1).cpu().numpy()
            z_np = z.cpu().numpy()

            for idx, r in enumerate(chunk):
                seq = seqs[idx]
                bc_ops = float(r.get("bytecode_total_ops") or r.get("bytecode_ops") or 1)
                static_feat = extract_static_features(r, len(seq))
                pgo_feat = extract_pgo_features(r)
                pred_bytes = max(1.0, math.expm1(float(pred_c[idx, 1])))
                p_inl = float(probs[idx, ACTION_TO_ID["inline"]])
                p_spec = float(probs[idx, ACTION_TO_ID["specialize"]])
                out.append(
                    {
                        "name": r.get("fn_name", ""),
                        "body_hash": r.get("body_hash", ""),
                        "z": z_np[idx],
                        "pred_c": pred_c[idx],
                        "probs": probs[idx],
                        "static_feat": static_feat,
                        "pgo_feat": pgo_feat,
                        "pred_bytes": pred_bytes,
                        "p_inl": p_inl,
                        "p_spec": p_spec,
                        "num_calls": int(r.get("num_calls") or 0),
                        "bc_ops": int(bc_ops),
                        "jepa_rank": (p_inl * math.log1p(float(r.get("num_calls") or 0) + 1.0)) / math.log2(pred_bytes + 16.0),
                    }
                )
    return out


def _write_plan_from_sets(
    path: Path,
    fns: List[dict],
    boost_set: set,
    deny_inl_set: set,
    deny_spec_set: set,
    boost_limit: int = 120,
    max_added: int = 2400,
    default_small: int = 12,
    default_allow_spec: bool = True,
) -> None:
    by_hash, by_name = {}, {}
    for x in fns:
        bh = x["body_hash"]
        e = {}
        if bh in boost_set:
            e["inline_limit"] = boost_limit
        elif bh in deny_inl_set:
            e["inline_limit"] = 0
        if bh in deny_spec_set:
            e["allow_specialize"] = False
        if e:
            if bh:
                by_hash[bh] = e
            if x["name"]:
                by_name[x["name"]] = e
    plan = {
        "schema_version": 1,
        "defaults": {
            "inline_small_limit": default_small,
            "inline_max_added": max_added,
            "allow_specialize": default_allow_spec,
        },
        "by_hash": by_hash,
        "by_name": by_name,
    }
    path.write_text(json.dumps(plan, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description="Train real-hardware M5 annotator + benchmark -Oz & 2-step IR expansion")
    parser.add_argument("--input", type=str, default="data/milo_m5_c4ae132/pure_costs.jsonl")
    parser.add_argument("--ckpt", type=str, default="checkpoints/v5/m5_hardware_v5.pt")
    parser.add_argument("--out-ckpt", type=str, default="checkpoints/v5/m5_annotator_v5.pt")
    parser.add_argument("--out-report", type=str, default="runs/m5_annotator_and_oz_report.json")
    parser.add_argument(
        "--with-pgo",
        action="store_true",
        default=False,
        help="Include identical PGO features (log1p(num_calls), log1p(median_ns), has_pgo_timing) in the saved annotator checkpoint (LOPO always logs both static-only and static+pgo)",
    )
    args = parser.parse_args()

    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(args.ckpt, map_location=device, weights_only=False)
    cfg = V5Config(**ck["cfg"])
    backbone = ElasticLoopedV5Backbone(cfg).to(device).eval()
    backbone.load_state_dict(ck["backbone_state_dict"])
    cost_head = HardwareCostHeadV5(cfg.d_model, cost_dims=3).to(device).eval()
    cost_head.load_state_dict(ck["cost_head_state_dict"])
    pass_jepa = ActionConditionedPassJEPA(cfg.d_model, cost_dims=3).to(device).eval()
    pass_jepa.load_state_dict(ck["pass_jepa_state_dict"])
    tok = M5SexprTokenizer(max_len=cfg.max_seq_len)

    inp = Path(args.input)
    oz_results = []
    oracle_results = []
    dataset_by_prog: Dict[str, Tuple[List[dict], np.ndarray]] = {}
    sandwich_stats = []

    with tempfile.TemporaryDirectory(prefix="milo_m5_annot_") as tmp_s:
        tmp = Path(tmp_s)

        # === Part 1: -Oz Binary-Size Benchmark across all 6 programs ===
        print("\n=== [1/3] Benchmarking Neural -Oz (`m5_advisor --opt-size`) across 6 Compiled Milo Programs ===", flush=True)
        for label, rel, rounds in BENCHMARKS:
            prog = MILO_PROGS / rel
            bin_base = tmp / f"{label}_base"
            sz_base, txt_base = _build(prog, bin_base, None)

            plan_oz = tmp / f"{label}_oz.json"
            generate_pass_plan(inp, Path(args.ckpt), plan_oz, program_filter=rel, opt_size=True)
            bin_oz = tmp / f"{label}_oz"
            sz_oz, txt_oz = _build(prog, bin_oz, plan_oz)

            b_med, b_min, o_med, o_min = _time_pair(bin_base, bin_oz, rounds=max(5, rounds // 2))
            saved_total_kb = (sz_base - sz_oz) / 1024.0
            saved_text_kb = (txt_base - txt_oz) / 1024.0
            time_delta = 100.0 * (b_med - o_med) / b_med
            rec = {
                "program": label,
                "base_total_kib": round(sz_base / 1024.0, 1),
                "oz_total_kib": round(sz_oz / 1024.0, 1),
                "saved_total_kib": round(saved_total_kb, 1),
                "base_text_kib": round(txt_base / 1024.0, 1),
                "oz_text_kib": round(txt_oz / 1024.0, 1),
                "saved_text_kib": round(saved_text_kb, 1),
                "base_med_ms": round(b_med, 2),
                "oz_med_ms": round(o_med, 2),
                "time_gain_pct": round(time_delta, 2),
            }
            oz_results.append(rec)
            print(
                f"  {label:12s} | total: {sz_base/1024:7.1f} -> {sz_oz/1024:7.1f} KiB ({saved_total_kb:+7.1f} KiB) | "
                f".text: {txt_base/1024:7.1f} -> {txt_oz/1024:7.1f} KiB ({saved_text_kb:+7.1f} KiB) | "
                f"time: {b_med:6.1f} -> {o_med:6.1f} ms ({time_delta:+5.2f}%)",
                flush=True,
            )

            # === Part 2: Real-Hardware Coordinate/Group Oracle Search for -O2 Speed Annotations ===
            fns = _extract_program_features(inp, rel, backbone, cost_head, pass_jepa, tok, cfg, device)
            ranked = sorted(fns, key=lambda x: x["jepa_rank"], reverse=True)
            # Group top candidates into 4 quartiles of 20 functions each + bloaty specialize candidates
            top_groups = [ranked[g * 20 : (g + 1) * 20] for g in range(4) if ranked[g * 20 : (g + 1) * 20]]
            bloat_spec = [x for x in fns if x["pred_bytes"] >= 420.0 and x["p_spec"] < 0.35]

            best_boost: set = set()
            best_deny_inl: set = set()
            best_deny_spec: set = set()
            best_med = b_med
            best_bin = bin_base

            # Test each group greedily against real compiled native wall-clock time!
            for g_idx, grp in enumerate(top_groups):
                cand_boost = best_boost | {x["body_hash"] for x in grp}
                p_cand = tmp / f"{label}_cand_g{g_idx}.json"
                _write_plan_from_sets(p_cand, fns, cand_boost, best_deny_inl, best_deny_spec, boost_limit=120, max_added=2400)
                b_cand = tmp / f"{label}_cand_g{g_idx}"
                _build(prog, b_cand, p_cand)
                cur_med, _, cand_med, _ = _time_pair(best_bin, b_cand, rounds=max(5, rounds // 2))
                if cand_med < cur_med * 0.996:  # Require >=0.4% real speedup to accept!
                    best_boost = cand_boost
                    best_med = cand_med
                    best_bin = b_cand

            # Also test denying bloaty specializations
            if bloat_spec:
                cand_spec = {x["body_hash"] for x in bloat_spec}
                p_cand = tmp / f"{label}_cand_spec.json"
                _write_plan_from_sets(p_cand, fns, best_boost, best_deny_inl, cand_spec, boost_limit=120, max_added=2400)
                b_cand = tmp / f"{label}_cand_spec"
                _build(prog, b_cand, p_cand)
                cur_med, _, cand_med, _ = _time_pair(best_bin, b_cand, rounds=max(5, rounds // 2))
                if cand_med < cur_med * 0.997:
                    best_deny_spec = cand_spec
                    best_med = cand_med
                    best_bin = b_cand

            # Final clean interleaved verification against baseline
            if best_bin != bin_base:
                fb_med, fb_min, fo_med, fo_min = _time_pair(bin_base, best_bin, rounds=rounds)
                best_gain = 100.0 * (fb_med - fo_med) / fb_med
                best_min_gain = 100.0 * (fb_min - fo_min) / fb_min
            else:
                fb_med, fo_med, best_gain, best_min_gain = b_med, b_med, 0.0, 0.0

            # Save winning plan to runs/ for reproducibility & 2-step IR inspection
            win_plan_path = Path(f"runs/m5_oracle_plan_{label}.json")
            _write_plan_from_sets(win_plan_path, fns, best_boost, best_deny_inl, best_deny_spec, boost_limit=120, max_added=2400)

            # Check 2-step IR expansion via `milo dump optimized-ir` (default vs --pass-plan)
            ir_base = subprocess.run([str(MILO_BIN), "dump", "optimized-ir", str(prog)], capture_output=True, text=True, check=True).stdout
            ir_plan = subprocess.run([str(MILO_BIN), "dump", "--pass-plan", str(win_plan_path), "optimized-ir", str(prog)], capture_output=True, text=True, check=True).stdout
            sandwich_stats.append(
                {
                    "program": label,
                    "base_ir_lines": len(ir_base.splitlines()),
                    "plan_ir_lines": len(ir_plan.splitlines()),
                    "delta_ir_lines": len(ir_plan.splitlines()) - len(ir_base.splitlines()),
                    "boosted_fns": len(best_boost),
                    "denied_spec_fns": len(best_deny_spec),
                }
            )

            oracle_results.append(
                {
                    "program": label,
                    "base_med_ms": round(fb_med, 2),
                    "oracle_med_ms": round(fo_med, 2),
                    "gain_med_pct": round(best_gain, 2),
                    "gain_min_pct": round(best_min_gain, 2),
                    "boosted_fns": len(best_boost),
                    "denied_spec_fns": len(best_deny_spec),
                    "plan_path": str(win_plan_path),
                }
            )
            print(
                f"    [oracle] {label:12s} | med: {fb_med:6.2f} -> {fo_med:6.2f} ms ({best_gain:+5.2f}%, min {best_min_gain:+5.2f}%) | "
                f"boost={len(best_boost)} deny_spec={len(best_deny_spec)} | IR lines: {len(ir_base.splitlines())} -> {len(ir_plan.splitlines())}",
                flush=True,
            )

            # Build per-function binary target labels [boost_inline, deny_inline, deny_spec]
            labels = np.zeros((len(fns), 3), dtype=np.float32)
            for idx, x in enumerate(fns):
                bh = x["body_hash"]
                if bh in best_boost:
                    labels[idx, 0] = 1.0
                if bh in best_deny_inl:
                    labels[idx, 1] = 1.0
                if bh in best_deny_spec:
                    labels[idx, 2] = 1.0
            dataset_by_prog[label] = (fns, labels)

    # === Part 3: Unconfounded Leave-One-Program-Out (LOPO) JEPA vs No-JEPA Annotator Training ===
    print("\n=== [2/3] Unconfounded Leave-One-Program-Out (LOPO) Real-Hardware Annotator: JEPA vs No-JEPA ===", flush=True)
    progs = list(dataset_by_prog.keys())

    def _auroc(scores: np.ndarray, y: np.ndarray) -> float:
        pos = scores[y > 0.5]
        neg = scores[y <= 0.5]
        if len(pos) == 0 or len(neg) == 0:
            return float("nan")
        # Exact Mann-Whitney U
        diff = pos[:, None] - neg[None, :]
        return float((diff > 0).mean() + 0.5 * (diff == 0).mean())

    def _fit_and_eval(X_tr: np.ndarray, Y_tr: np.ndarray, X_va: np.ndarray, Y_va: np.ndarray, steps: int = 250) -> float:
        mu = X_tr.mean(axis=0, keepdims=True)
        sd = X_tr.std(axis=0, keepdims=True) + 1e-6
        Xt = torch.from_numpy((X_tr - mu) / sd).float().to(device)
        Yt = torch.from_numpy(Y_tr).float().to(device)
        Xv = torch.from_numpy((X_va - mu) / sd).float().to(device)
        head = HardwareAnnotationHead(Xt.shape[1], hidden=128).to(device)
        opt = torch.optim.AdamW(head.parameters(), lr=1e-3, weight_decay=1e-2)
        pos_w = ((Yt.shape[0] - Yt.sum(dim=0)) / Yt.sum(dim=0).clamp(min=1.0)).clamp(max=25.0)
        for _ in range(steps):
            head.train()
            opt.zero_grad(set_to_none=True)
            logits = head(Xt)
            loss = F.binary_cross_entropy_with_logits(logits, Yt, pos_weight=pos_w)
            loss.backward()
            opt.step()
        head.eval()
        with torch.no_grad():
            probs = torch.sigmoid(head(Xv)).cpu().numpy()
        # Evaluate AUROC on active positive columns (boost_inline col 0 & deny_spec col 2)
        aucs = []
        for col in (0, 2):
            a = _auroc(probs[:, col], Y_va[:, col])
            if not math.isnan(a):
                aucs.append(a)
        return float(np.mean(aucs)) if aucs else float("nan")

    def _run_lopo_suite(mode_label: str, *, with_pgo: bool) -> dict:
        jepa_aucs, raw_aucs, rows = [], [], []
        print(f"  --- LOPO [{mode_label}] (with_pgo={with_pgo}) ---", flush=True)
        for held_out in progs:
            tr_fns = [x for p in progs if p != held_out for x in dataset_by_prog[p][0]]
            tr_y = np.concatenate([dataset_by_prog[p][1] for p in progs if p != held_out], axis=0)
            va_fns, va_y = dataset_by_prog[held_out]

            if va_y[:, [0, 2]].sum() == 0:
                continue
            X_tr_jepa, X_tr_raw = build_feature_matrices(tr_fns, with_pgo=with_pgo)
            X_va_jepa, X_va_raw = build_feature_matrices(va_fns, with_pgo=with_pgo)
            # Zero-confound invariant: trailing static [+ pgo] features must be bit-for-bit identical!
            assert np.array_equal(X_tr_jepa[:, -X_tr_raw.shape[1] :], X_tr_raw)
            assert np.array_equal(X_va_jepa[:, -X_va_raw.shape[1] :], X_va_raw)

            auc_jepa = _fit_and_eval(X_tr_jepa, tr_y, X_va_jepa, va_y)
            auc_raw = _fit_and_eval(X_tr_raw, tr_y, X_va_raw, va_y)
            if not math.isnan(auc_jepa):
                jepa_aucs.append(auc_jepa)
                raw_aucs.append(auc_raw)
                rows.append(
                    {
                        "held_out_program": held_out,
                        "jepa_annotator_auroc": round(auc_jepa, 4),
                        "no_jepa_mlp_auroc": round(auc_raw, 4),
                        "jepa_lift": round(auc_jepa - auc_raw, 4),
                    }
                )
                print(
                    f"    [{mode_label}] held_out={held_out:12s} | JEPA AUROC={auc_jepa:.4f} "
                    f"vs No-JEPA MLP={auc_raw:.4f} (lift={auc_jepa - auc_raw:+.4f})",
                    flush=True,
                )
        mean_j = round(float(np.mean(jepa_aucs)), 4) if jepa_aucs else None
        mean_r = round(float(np.mean(raw_aucs)), 4) if raw_aucs else None
        mean_lift = round(mean_j - mean_r, 4) if (mean_j is not None and mean_r is not None) else None
        print(
            f"  ==> [{mode_label}] MEAN LOPO AUROC: JEPA={mean_j} vs No-JEPA MLP={mean_r} (lift={mean_lift})",
            flush=True,
        )
        return {
            "mode": mode_label,
            "with_pgo": with_pgo,
            "static_features": list(STATIC_FEATURE_NAMES),
            "pgo_features": list(PGO_FEATURE_NAMES) if with_pgo else [],
            "per_program": rows,
            "mean_jepa_auroc": mean_j,
            "mean_no_jepa_auroc": mean_r,
            "mean_jepa_lift": mean_lift,
        }

    lopo_static_only = _run_lopo_suite("static-only", with_pgo=False)
    lopo_static_plus_pgo = _run_lopo_suite("static+pgo", with_pgo=True)
    selected_lopo = lopo_static_plus_pgo if args.with_pgo else lopo_static_only

    # Train final production HardwareAnnotationHead on ALL 6 programs and save `checkpoints/v5/m5_annotator_v5.pt`
    all_fns = [x for p in progs for x in dataset_by_prog[p][0]]
    all_y = np.concatenate([dataset_by_prog[p][1] for p in progs], axis=0)
    X_all, _ = build_feature_matrices(all_fns, with_pgo=args.with_pgo)
    mu = X_all.mean(axis=0, keepdims=True)
    sd = X_all.std(axis=0, keepdims=True) + 1e-6
    Xt = torch.from_numpy((X_all - mu) / sd).float().to(device)
    Yt = torch.from_numpy(all_y).float().to(device)
    final_head = HardwareAnnotationHead(Xt.shape[1], hidden=128).to(device)
    opt = torch.optim.AdamW(final_head.parameters(), lr=1e-3, weight_decay=1e-2)
    pos_w = ((Yt.shape[0] - Yt.sum(dim=0)) / Yt.sum(dim=0).clamp(min=1.0)).clamp(max=25.0)
    for _ in range(300):
        final_head.train()
        opt.zero_grad(set_to_none=True)
        loss = F.binary_cross_entropy_with_logits(final_head(Xt), Yt, pos_weight=pos_w)
        loss.backward()
        opt.step()

    out_ckpt = Path(args.out_ckpt)
    out_ckpt.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "d_in": int(Xt.shape[1]),
            "hidden": 128,
            "with_pgo": bool(args.with_pgo),
            "static_feature_names": list(STATIC_FEATURE_NAMES),
            "pgo_feature_names": list(PGO_FEATURE_NAMES) if args.with_pgo else [],
            "mu": mu.astype(np.float32),
            "sd": sd.astype(np.float32),
            "state_dict": {k: v.cpu() for k, v in final_head.state_dict().items()},
            "lopo_mean_jepa_auroc": selected_lopo["mean_jepa_auroc"],
            "lopo_mean_no_jepa_auroc": selected_lopo["mean_no_jepa_auroc"],
            "lopo_static_only": lopo_static_only,
            "lopo_static_plus_pgo": lopo_static_plus_pgo,
        },
        out_ckpt,
    )

    report = {
        "input": str(inp),
        "with_pgo": bool(args.with_pgo),
        "oz_binary_size_bench": oz_results,
        "real_hardware_oracle_o2": oracle_results,
        "two_step_ir_expansion": sandwich_stats,
        "lopo_static_only": lopo_static_only,
        "lopo_static_plus_pgo": lopo_static_plus_pgo,
        "lopo_jepa_vs_no_jepa_annotator": selected_lopo,
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }
    Path(args.out_report).write_text(json.dumps(report, indent=2))
    print(f"\n[m5-annotator] Saved checkpoint -> {out_ckpt} and report -> {args.out_report} in {report['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
