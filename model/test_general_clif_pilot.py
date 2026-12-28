"""Tests for General Arbitrary-CLIF harvest + Swarm #10 3-arm pilot.

Verifies:
  1. `ClifTokenizerV2` achieves 0.00% UNK on real harvested Cranelift
     `filetests` + all 6 synthetic domains (SIMD vectors, atomics, calling
     conventions, memflags, stack slots, overflow ops, etc.).
  2. Real `llvm-mca -mcpu=alderlake` calibration runs cleanly on this host and
     produces deterministic throughput/uOp/encoding tables.
  3. Zero `clif_hash` / program leakage between train and held-out sets
     (General hash-grouped split + Milo LOPO programs/hashes).
  4. Mini end-to-end 3-arm transfer smoke test + checkpoint round-trip.
"""

from __future__ import annotations

import json
import math
import shutil
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import torch

from model.clif_g_jepa import (
    ClifGraphJepaConfig,
    ClifGraphJepaModel,
    ClifTokenizerV2,
    canonicalize_clif_v2,
    evaluate_clif_g_jepa,
    load_clif_g_jepa_checkpoint,
    preprocess_canonical_graph,
    save_clif_g_jepa_checkpoint,
)
from model.clif_superopt import sha256_clif_hash
from model.harvest_general_clif import (
    ALL_DOMAINS,
    MCA_TEMPLATES,
    SYNTHETIC_DOMAINS,
    _featurize_record,
    build_mca_calibration,
    estimate_function_labels,
    estimate_inst_labels,
    generate_synthetic_domain,
    load_or_build_mca_calibration,
    resolve_general_dataset_path,
)
from model.train_general_clif_pilot import (
    _milo_transfer_score,
    evaluate_general_clif_jepa,
    load_general_records,
    load_milo_lopo_records,
    run_general_clif_pilot,
    split_general_records,
)

# Real Wasmtime/Cranelift filetest-style functions used when the harvested
# dataset is not present (fresh offline checkout) and in the mini smoke dataset.
EMBEDDED_REAL_FILETESTS: Tuple[str, ...] = (
    # runtests/simd-swizzle.clif
    """function %swizzle_i8x16(i8x16, i8x16) -> i8x16 {
block0(v0: i8x16, v1: i8x16):
    v2 = swizzle v0, v1
    return v2
}""",
    # runtests/simd-lane-access.clif
    """function %insertlane_i32x4(i32x4, i32) -> i32x4 {
block0(v0: i32x4, v1: i32):
    v2 = insertlane.i32x4 v0, v1, 2
    return v2
}""",
    # alias/fence.clif
    """function %atomic_rmw_between(i64, i32, i32) -> i32 {
block0(v0: i64, v1: i32, v2: i32):
    v3 = atomic_rmw.i32 add v0, v1
    fence
    v4 = atomic_load.i32 v0
    atomic_store.i32 v2, v0
    v5 = atomic_cas.i32 v0, v4, v2
    return v5
}""",
    # isa/aarch64/patchable-call.clif
    """function %preserve_call(i64, i64, i64) -> i64 preserve_all {
    sig0 = (i64, i64, i64) -> i64 preserve_all
    fn0 = colocated %callee sig0
block0(v0: i64, v1: i64, v2: i64):
    v3 = call fn0(v0, v1, v2)
    return v3
}""",
    # runtests/float / memory flags
    """function %float_mem(i64, f64, f64) -> f64 system_v {
block0(v0: i64, v1: f64, v2: f64):
    v3 = load.f64 notrap aligned readonly can_move v0
    v4 = fadd.f64 v1, v3
    v5 = fmul.f64 v4, v2
    store.f64 notrap aligned volatile v5, v0
    v6 = fcmp lt v5, v2
    v7 = select v6, v5, v2
    return v7
}""",
)


def _make_record_from_ir(
    raw_ir: str,
    domain: str,
    calibration: Dict[str, Any],
    *,
    name: str = "",
) -> Dict[str, Any]:
    canon = canonicalize_clif_v2(raw_ir)
    h = sha256_clif_hash(canon.canonical_ir)
    return _featurize_record(
        raw_ir,
        canon,
        clif_hash=h,
        source_domain=domain,
        source_kind="wasmtime_cranelift_filetests" if domain == "filetests" else "synthetic_general",
        source_file=f"embedded/{domain}.clif",
        source_subdir=domain,
        calibration=calibration,
        tokenizer=ClifTokenizerV2(),
        name=name or f"embedded_{domain}_{h[:6]}",
        source_line=0,
    )


# ---------------------------------------------------------------------------
# 1. Tokenizer zero-UNK audit
# ---------------------------------------------------------------------------


def _check_zero_unk_on_corpus(records: Sequence[Dict[str, Any]], label: str) -> Dict[str, Any]:
    tok = ClifTokenizerV2()
    by_domain: Dict[str, Dict[str, Any]] = {}
    total_tokens = 0
    total_unk = 0
    total_oov = 0
    # Re-encode every synthetic record and a deterministic stratified slice of
    # filetests directly (in addition to checking the stored per-record harvest
    # tokenization fields over all 19k functions).
    filetests_seen = 0
    for idx, rec in enumerate(records):
        dom = str(rec.get("source_domain", "unknown"))
        b = by_domain.setdefault(dom, {"n": 0, "tokens": 0, "unk": 0, "oov": 0})
        b["n"] += 1
        stored_tokens = int(rec.get("canonical_token_count_v2", 0))
        stored_unk = int(rec.get("token_unk_count", 0))
        stored_oov = int(rec.get("token_oov_count", 0))
        assert stored_tokens > 0, f"{dom} record has 0 tokens"
        assert stored_unk == 0, f"{dom} record has stored UNK tokens"
        b["tokens"] += stored_tokens
        b["unk"] += stored_unk
        b["oov"] += stored_oov
        total_tokens += stored_tokens
        total_unk += stored_unk
        total_oov += stored_oov
        # Independent live tokenization check.
        reencode = dom != "filetests" or (idx % 37 == 0)
        if dom != "filetests":
            reencode = True
        if reencode and filetests_seen < 400:
            ids = tok.encode(str(rec["clif_ir"]))
            assert len(ids) > 0
            assert tok.unk_id not in ids, f"UNK token re-encoded in {dom}"
            if dom == "filetests":
                filetests_seen += 1
    for dom, b in by_domain.items():
        pct = 100.0 * b["unk"] / max(b["tokens"], 1)
        assert pct == 0.0, f"{label}: {dom} UNK%={pct}"
    overall_pct = 100.0 * total_unk / max(total_tokens, 1)
    assert overall_pct == 0.0, f"{label}: overall UNK%={overall_pct}"
    return {
        "n_functions": len(records),
        "total_tokens": total_tokens,
        "unk_tokens": total_unk,
        "unk_pct": overall_pct,
        "oov_tokens": total_oov,
        "by_domain": by_domain,
    }


def test_tokenizer_zero_unk_filetests_and_six_domains() -> None:
    cal = load_or_build_mca_calibration(force=False, verbose=False)
    dataset_path = resolve_general_dataset_path()
    if dataset_path.exists():
        records = load_general_records(dataset_path)
        assert len(records) >= 12000, f"expected >=12k harvested fns, got {len(records)}"
        counts: Dict[str, int] = {}
        for r in records:
            counts[r["source_domain"]] = counts.get(r["source_domain"], 0) + 1
        assert counts.get("filetests", 0) >= 1500, f"too few filetests: {counts}"
        for dom in SYNTHETIC_DOMAINS:
            assert counts.get(dom, 0) >= 1000, f"too few {dom}: {counts.get(dom, 0)}"
        audit = _check_zero_unk_on_corpus(records, "harvested")
        # Feature-family coverage in real + synthetic harvested corpus.
        all_ir = "\n".join(str(r["canonical_ir"]) for r in records)
        required_probes = [
            # SIMD vectors + ops
            "i32x4", "f32x4", "i8x16", "f64x2", "splat", "shuffle", "swizzle",
            "insertlane", "extractlane", "bitselect",
            # atomics + fences + stack slots
            "atomic_load", "atomic_store", "atomic_rmw", "atomic_cas", "fence",
            "explicit_slot", "stack_addr", "stack_load", "stack_store",
            # calling conventions + calls
            "system_v", "fast", "tail", "preserve_all", "windows_fastcall",
            "apple_aarch64", "return_call", "call_indirect",
            # memflags + trap / overflow / controls / float
            "notrap", "aligned", "readonly", "can_move", "volatile",
            "sadd_overflow", "uadd_overflow", "br_table", "select_spectre_guard",
            "fma", "bitcast", "fcvt_from_sint", "fdiv", "sqrt",
        ]
        missing = [p for p in required_probes if p not in all_ir]
        assert not missing, f"missing feature probes in harvested corpus: {missing}"
        # Verify stored harvest audit agrees with 0.00% UNK.
        audit_path = dataset_path.parent / "harvest_audit.json"
        if audit_path.exists():
            ha = json.loads(audit_path.read_text(encoding="utf-8"))
            assert float(ha["tokenizer_audit"]["unk_pct"]) == 0.0
            assert int(ha["counts"]["total_functions"]) == len(records)
            assert ha["mca_calibration"]["calibration_source"] == "llvm-mca"
        print(
            f"[PASS] test_tokenizer_zero_unk_filetests_and_six_domains "
            f"(harvested n={audit['n_functions']}, tokens={audit['total_tokens']}, "
            f"UNK={audit['unk_pct']:.4f}%, counts={counts})"
        )
        return

    # Offline / fresh-checkout fallback: embedded real filetest snippets +
    # generated samples from all 6 synthetic domains.
    records: List[Dict[str, Any]] = []
    for i, raw in enumerate(EMBEDDED_REAL_FILETESTS):
        records.append(_make_record_from_ir(raw, "filetests", cal, name=f"embedded_{i}"))
    for dom in SYNTHETIC_DOMAINS:
        records.extend(generate_synthetic_domain(dom, 20, seed=42, calibration=cal))
    audit = _check_zero_unk_on_corpus(records, "fallback")
    all_ir = "\n".join(str(r["canonical_ir"]) for r in records)
    for probe in (
        "i32x4", "i8x16", "f32x4", "f64x2", "splat", "shuffle", "swizzle",
        "insertlane", "extractlane", "bitselect", "atomic_rmw", "atomic_load",
        "atomic_store", "atomic_cas", "fence", "explicit_slot", "stack_addr",
        "stack_load", "stack_store", "system_v", "fast", "tail", "preserve_all",
        "windows_fastcall", "notrap", "aligned", "readonly", "can_move",
        "volatile", "sadd_overflow", "uadd_overflow", "br_table", "fma",
        "bitcast", "fcvt_from_sint", "fdiv",
    ):
        assert probe in all_ir, f"missing synthetic/embedded probe {probe}"
    print(
        f"[PASS] test_tokenizer_zero_unk_filetests_and_six_domains "
        f"(fallback n={audit['n_functions']}, tokens={audit['total_tokens']}, "
        f"UNK={audit['unk_pct']:.4f}%; dataset absent at {dataset_path})"
    )


# ---------------------------------------------------------------------------
# 2. Real llvm-mca Alder Lake calibration determinism
# ---------------------------------------------------------------------------


def test_llvm_mca_alderlake_calibration() -> None:
    llvm_mca = shutil.which("llvm-mca") or "/usr/bin/llvm-mca"
    assert Path(llvm_mca).exists(), "llvm-mca not installed on host"
    with tempfile.TemporaryDirectory(prefix="mca_test_") as td:
        p1 = Path(td) / "cal1.json"
        p2 = Path(td) / "cal2.json"
        t0 = time.perf_counter()
        cal1 = build_mca_calibration(cache_path=p1, force=True, verbose=False)
        cal2 = build_mca_calibration(cache_path=p2, force=True, verbose=False)
        elapsed = time.perf_counter() - t0
        assert cal1["calibration_source"] == "llvm-mca"
        assert "alderlake" in str(cal1["llvm_version"]).lower()
        assert set(cal1["templates"].keys()) == set(MCA_TEMPLATES.keys())
        assert len(cal1["templates"]) >= 100
        for key in MCA_TEMPLATES:
            r1 = cal1["templates"][key]
            r2 = cal2["templates"][key]
            for field in ("uops", "latency", "rthroughput", "bytes"):
                assert r1[field] == r2[field], f"non-deterministic {key}.{field}"
            # Register-only moves / unconditional jumps can be eliminated by
            # llvm-mca (0 uOps / 0 latency), but all fields are non-negative and
            # encodings always have >0 bytes.
            assert r1["uops"] >= 0 and r1["latency"] >= 0
            assert r1["rthroughput"] >= 0 and r1["bytes"] > 0
        # Sanity-check real Alder Lake P-core throughput/uOp values.
        assert cal1["templates"]["addq"]["uops"] == 1
        assert abs(cal1["templates"]["addq"]["rthroughput"] - 0.2) < 0.11
        assert cal1["templates"]["vfmadd231ps"]["latency"] >= 3
        assert cal1["templates"]["vfmadd231ps"]["rthroughput"] <= 1.0
        assert cal1["templates"]["atomic_rmw"]["uops"] >= 2
        assert cal1["templates"]["idivq"]["latency"] >= 10
        positive_lat = sum(
            1 for r in cal1["templates"].values() if r["latency"] > 0
        )
        assert positive_lat >= 80, f"too few modeled templates: {positive_lat}"
        # Labels derived from the table are deterministic and positive.
        raw = """function %cal_probe(i64, i64) -> i64 system_v {
block0(v0: i64, v1: i64):
    v2 = iadd.i64 v0, v1
    v3 = imul.i64 v2, v0
    v4 = bxor.i64 v3, v1
    return v4
}"""
        canon = canonicalize_clif_v2(raw)
        lab_a = estimate_function_labels(canon, cal1)
        lab_b = estimate_function_labels(canon, cal2)
        assert lab_a == lab_b
        assert lab_a["mca_cycles"] > 0 and lab_a["mca_uops"] > 0
        assert lab_a["est_code_bytes"] > 0
        # Every opcode in the probe maps to a real calibrated template key.
        for blk in canon.blocks:
            for inst in blk.instructions:
                m = estimate_inst_labels(inst, cal1)
                assert m["template_key"] in cal1["templates"]
        print(
            f"[PASS] test_llvm_mca_alderlake_calibration "
            f"(templates={len(cal1['templates'])}, deterministic in {elapsed:.2f}s; "
            f"probe cycles={lab_a['mca_cycles']}, uops={lab_a['mca_uops']})"
        )


# ---------------------------------------------------------------------------
# 3. Zero clif_hash / program leakage
# ---------------------------------------------------------------------------


def test_zero_hash_and_program_leakage() -> None:
    dataset_path = resolve_general_dataset_path()
    cal = load_or_build_mca_calibration(force=False, verbose=False)
    if dataset_path.exists():
        records = load_general_records(dataset_path)
        assert len({r["clif_hash"] for r in records}) == len(records)
        train, held, info = split_general_records(records, seed=42, heldout_frac=0.20)
        train_h = {r["clif_hash"] for r in train}
        held_h = {r["clif_hash"] for r in held}
        assert len(train_h) == len(train) and len(held_h) == len(held)
        assert train_h.isdisjoint(held_h), "General train/held-out hash leakage!"
        assert info["hash_overlap"] == 0
        assert len(held) >= 1000
        assert info["domain_counts"]["filetests"]["heldout_pct"] == 20.0
        for dom in SYNTHETIC_DOMAINS:
            assert info["domain_counts"][dom]["heldout_pct"] == 20.0
        # General raw IR hashes must also be disjoint (defense in depth).
        train_raw = {sha256_clif_hash(r["clif_ir"]) for r in train}
        held_raw = {sha256_clif_hash(r["clif_ir"]) for r in held}
        assert train_raw.isdisjoint(held_raw)
        general_count = len(records)
    else:
        train = []
        held = []
        gen_recs: List[Dict[str, Any]] = []
        for dom in SYNTHETIC_DOMAINS:
            gen_recs.extend(generate_synthetic_domain(dom, 20, seed=42, calibration=cal))
        train, held, info = split_general_records(gen_recs, seed=42, heldout_frac=0.20)
        assert {r["clif_hash"] for r in train}.isdisjoint(
            {r["clif_hash"] for r in held}
        )
        general_count = len(gen_recs)

    # Real Milo LOPO split purity (exact same held-out programs).
    milo_tr, milo_va, milo_info = load_milo_lopo_records(verbose=False)
    tr_progs = set(milo_info["train_programs"])
    va_progs = set(milo_info["held_out_programs"])
    assert tr_progs.isdisjoint(va_progs), "Milo train/held-out program leakage!"
    assert set(milo_info["held_out_programs"]) == {"bzip2_main", "json_fast"}
    tr_h = {r["clif_hash"] for r in milo_tr}
    va_h = {r["clif_hash"] for r in milo_va}
    assert len(tr_h) == len(milo_tr) and len(va_h) == len(milo_va)
    assert tr_h.isdisjoint(va_h), "Milo LOPO clif_hash leakage!"
    assert {r["program"] for r in milo_tr}.isdisjoint(
        {r["program"] for r in milo_va}
    ), "Milo program-field leakage!"
    assert milo_info["train_val_hash_overlap"] == 0
    assert milo_info["train_val_program_overlap"] == 0
    # If the real pilot report exists, verify its split leakage fields too.
    report_path = Path(__file__).resolve().parent.parent / "runs" / "general_clif_pilot_report.json"
    if report_path.exists():
        rep = json.loads(report_path.read_text(encoding="utf-8"))
        gsplit = rep["split"]["general"]
        assert gsplit["hash_overlap_train_heldout"] == 0
        assert gsplit["hash_overlap_general_with_milo"] == 0
        assert gsplit["milo_program_overlap"] == 0
        assert rep["split"]["milo_lopo"]["train_val_hash_overlap"] == 0
        assert rep["split"]["milo_lopo"]["train_val_program_overlap"] == 0
    print(
        f"[PASS] test_zero_hash_and_program_leakage "
        f"(general={general_count}, train={len(train)}, heldout={len(held)}, "
        f"milo train={len(milo_tr)}/{len(tr_progs)}prog, "
        f"val={len(milo_va)}/{len(va_progs)}prog, overlaps=0)"
    )


# ---------------------------------------------------------------------------
# 4. Mini end-to-end 3-arm pilot smoke + checkpoint round-trip
# ---------------------------------------------------------------------------


def test_mini_three_arm_pilot_and_checkpoint_roundtrip() -> None:
    cal = load_or_build_mca_calibration(force=False, verbose=False)
    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="general_clif_smoke_") as td_name:
        td = Path(td_name)
        dataset_path = td / "mini_general.jsonl"
        records: List[Dict[str, Any]] = []
        # Include embedded real filetests + all 6 synthetic domains.
        for i, raw in enumerate(EMBEDDED_REAL_FILETESTS):
            records.append(_make_record_from_ir(raw, "filetests", cal, name=f"embed_{i}"))
        for dom in SYNTHETIC_DOMAINS:
            records.extend(generate_synthetic_domain(dom, 12, seed=17, calibration=cal))
        with dataset_path.open("w", encoding="utf-8") as f:
            for r in records:
                f.write(json.dumps(r, separators=(",", ":")) + "\n")

        report = run_general_clif_pilot(
            general_dataset_path=dataset_path,
            report_out=td / "report.json",
            ckpt_out=td / "clif_g_jepa_general_v5.pt",
            ckpt_arm2_out=td / "clif_g_jepa_general_only_v5.pt",
            seed=7,
            device="cpu",
            steps_milo_only=2,
            steps_general_pretrain=2,
            steps_finetune=2,
            batch_size_milo=4,
            batch_size_general=4,
            batch_size_general_eval=8,
            lr=1e-3,
            d_model=32,
            n_heads=4,
            block_layers=1,
            cfg_layers=1,
            max_block_tokens=64,
            max_blocks=64,
            train_programs=("nbody_main", "json_main"),
            held_out_programs=("nbody_fast",),
            max_train_per_program=4,
            max_val_per_program=3,
            general_heldout_frac=0.20,
            general_train_pool=48,
            general_eval_pool=16,
            calibration=cal,
            verbose=False,
        )
        assert (td / "report.json").exists()
        assert report["split"]["general"]["hash_overlap_train_heldout"] == 0
        assert report["split"]["general"]["hash_overlap_general_with_milo"] == 0
        assert report["split"]["general"]["milo_program_overlap"] == 0
        assert report["split"]["milo_lopo"]["train_val_hash_overlap"] == 0
        assert report["split"]["milo_lopo"]["train_val_program_overlap"] == 0
        for arm in (
            "arm1_milo_only",
            "arm2_general_only",
            "arm3_general_then_milo",
        ):
            assert arm in report["arms"]
            me = report["arms"][arm]["milo_eval"]
            for key in (
                "code_bytes_pairwise_acc_pct",
                "num_branches_pairwise_acc_pct",
                "benefit_high_impact_f1",
                "idm_bit_accuracy",
                "effective_rank",
                "dead_dims_frac",
            ):
                assert key in me, f"missing Milo metric {key} in {arm}"
            ge = report["arms"][arm]["general_eval"]
            for key in (
                "est_code_bytes_pairwise_acc_pct",
                "mca_cycles_pairwise_acc_pct",
                "num_branches_pairwise_acc_pct",
                "num_insts_pairwise_acc_pct",
                "unk_pct",
                "truncation_pct",
                "effective_rank",
                "dead_dims_frac",
            ):
                assert key in ge, f"missing General metric {key} in {arm}"
            assert ge["unk_pct"] == 0.0
            assert ge["truncation_pct"] == 0.0
        assert "verdict" in report["green_light"]
        assert "go_modal_v5" in report["green_light"]
        assert _milo_transfer_score(report["arms"]["arm3_general_then_milo"]["milo_eval"]) >= 0.0

        # Checkpoint round-trip: Arm 2 and Arm 3 load cleanly; re-save matches.
        ckpt3 = td / "clif_g_jepa_general_v5.pt"
        ckpt2 = td / "clif_g_jepa_general_only_v5.pt"
        assert ckpt3.exists() and ckpt2.exists()
        model3, tok3, meta3 = load_clif_g_jepa_checkpoint(ckpt3, device="cpu")
        assert model3.cfg.d_model == 32
        assert isinstance(tok3, ClifTokenizerV2)
        assert meta3["metadata"]["arm"] == "arm3_general_then_milo"
        assert meta3["metadata"]["steps_milo_finetune"] == 2
        assert meta3["metadata"]["steps_milo_only_baseline"] == 2
        model2, _, meta2 = load_clif_g_jepa_checkpoint(ckpt2, device="cpu")
        assert meta2["metadata"]["arm"] == "arm2_general_only"
        # Deterministic round-trip state_dict equivalence.
        rt_path = td / "roundtrip.pt"
        save_clif_g_jepa_checkpoint(rt_path, model3, tok3, metadata={"roundtrip": True})
        model3_rt, _, _ = load_clif_g_jepa_checkpoint(rt_path, device="cpu")
        sd_a = model3.state_dict()
        sd_b = model3_rt.state_dict()
        assert set(sd_a.keys()) == set(sd_b.keys())
        for k in sd_a:
            assert torch.allclose(sd_a[k], sd_b[k]), f"state_dict mismatch {k}"
        # Loaded model actually runs a forward pass on a mini General example.
        rec = records[0]
        canon = canonicalize_clif_v2(rec["clif_ir"])
        graph = preprocess_canonical_graph(canon, tok3)
        ex = {
            "clif_hash": rec["clif_hash"],
            "source_domain": rec["source_domain"],
            "program": f"general/{rec['source_domain']}",
            "graph_orig": graph,
            "cost_target": [0.0, 0.0, 0.0, 0.0],
            "canonical_token_count_v2": rec["canonical_token_count_v2"],
            "token_unk_count": rec["token_unk_count"],
        }
        ev = evaluate_general_clif_jepa(model3_rt, [ex], device="cpu", batch_size=2)
        assert ev["n_val"] == 1
        print(
            f"[PASS] test_mini_three_arm_pilot_and_checkpoint_roundtrip "
            f"(records={len(records)}, elapsed={time.perf_counter()-t0:.1f}s, "
            f"verdict={report['green_light']['verdict']})"
        )


def main() -> int:
    t0 = time.perf_counter()
    test_tokenizer_zero_unk_filetests_and_six_domains()
    test_llvm_mca_alderlake_calibration()
    test_zero_hash_and_program_leakage()
    test_mini_three_arm_pilot_and_checkpoint_roundtrip()
    print(f"\n[ALL PASS] test_general_clif_pilot finished in {time.perf_counter()-t0:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
