"""Tests for the Diverse Arbitrary-CLIF Harvester (v56).

Verifies:
  1. `tools/wasm2clif` builds standalone and lowers a real Wasm module into
     authentic Cranelift 0.139 CLIF with exact x86-64 `code_bytes` (and null
     when `--compile-x86` is not requested), emitting the required JSONL schema.
  2. A real mini-harvest (`rust_bench_crate` at opt-level 0 + existing
     `general_clif.jsonl` + 4 new Cranelift-hard synthetic domains) runs cleanly,
     cleans up `/storage/tmp/diverse_clif_v56`, and yields:
       * real Rust-wasm-derived CLIF functions with exact `code_bytes`,
       * held-out `rust_wasm_crypto_compress` OOD tagging,
       * 0.000% `ClifTokenizerV2` UNK across every domain,
       * strict canonical-hash dedupe (no duplicate `clif_hash`),
       * deterministic schema + audit JSON consistency.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import struct
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, Tuple

from model.harvest_diverse_clif import (
    HARD_SYNTHETIC_DOMAINS,
    OOD_RUST_DOMAIN,
    build_wasm2clif,
    harvest_diverse_clif,
)

# Minimal valid wasm32 module:
#   (module (func (export "add") (param i32 i32) (result i32)
#       local.get 0 local.get 1 i32.add))
TINY_ADD_WASM = bytes.fromhex(
    "0061736d01000000"
    "01070160027f7f017f"
    "03020100"
    "070701036164640000"
    "0a09010700200020016a0b"
)


def _sha16(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def test_wasm2clif_schema_and_real_code_bytes() -> None:
    t0 = time.perf_counter()
    tmp = Path("/storage/tmp/test_wasm2clif_schema")
    if tmp.exists():
        shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True, exist_ok=True)
    try:
        binary = build_wasm2clif(verbose=False)
        assert binary.exists(), f"wasm2clif binary missing: {binary}"
        wasm = tmp / "tiny_add.wasm"
        wasm.write_bytes(TINY_ADD_WASM)

        out_compile = tmp / "out_compile.jsonl"
        proc = subprocess.run(
            [
                str(binary),
                "--out",
                str(out_compile),
                "--domain",
                "tiny_rust",
                "--opt-level",
                "o0",
                "--compile-x86",
                str(wasm),
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        assert proc.returncode == 0, f"wasm2clif failed: {proc.stderr}"
        lines = [l for l in out_compile.read_text().splitlines() if l.strip()]
        assert len(lines) == 1, f"expected 1 function, got {len(lines)}"
        rec = json.loads(lines[0])
        for key in (
            "name",
            "clif_ir",
            "clif_hash",
            "source_domain",
            "opt_level",
            "code_bytes",
            "num_insts",
            "num_blocks",
        ):
            assert key in rec, f"missing raw wasm2clif key: {key}"
        assert rec["source_domain"] == "tiny_rust"
        assert rec["opt_level"] == "o0"
        assert rec["name"] != "", "name should be populated from export/name section"
        assert rec["clif_ir"].startswith("function "), rec["clif_ir"][:120]
        assert "iadd" in rec["clif_ir"], rec["clif_ir"]
        assert isinstance(rec["code_bytes"], int) and rec["code_bytes"] > 0, rec["code_bytes"]
        assert isinstance(rec["num_insts"], int) and rec["num_insts"] >= 2
        assert isinstance(rec["num_blocks"], int) and rec["num_blocks"] >= 1
        assert len(rec["clif_hash"]) == 16
        assert all(c in "0123456789abcdef" for c in rec["clif_hash"])

        # Without --compile-x86 code_bytes must be null, CLIF unchanged.
        out_plain = tmp / "out_plain.jsonl"
        proc2 = subprocess.run(
            [
                str(binary),
                "--out",
                str(out_plain),
                "--domain",
                "tiny_rust",
                "--opt-level",
                "o0",
                str(wasm),
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        assert proc2.returncode == 0, f"wasm2clif failed: {proc2.stderr}"
        rec2 = json.loads(out_plain.read_text().splitlines()[0])
        assert rec2["code_bytes"] is None
        assert rec2["clif_ir"] == rec["clif_ir"]
        print(
            f"[PASS] test_wasm2clif_schema_and_real_code_bytes "
            f"(code_bytes={rec['code_bytes']}, insts={rec['num_insts']}, "
            f"elapsed={time.perf_counter()-t0:.2f}s)"
        )
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_mini_diverse_clif_harvest() -> None:
    t0 = time.perf_counter()
    out_dir = Path("/storage/tmp/test_diverse_clif_v56_out")
    default_tmp = Path("/storage/tmp/diverse_clif_v56")
    if out_dir.exists():
        shutil.rmtree(out_dir, ignore_errors=True)
    try:
        audit = harvest_diverse_clif(
            out_dir=out_dir,
            tmp_dir=default_tmp,
            wasm_opt_levels=("0",),
            synthetic_per_domain=12,
            seed=42,
            workers=4,
            min_total=18000,
            compile_x86=True,
            verbose=False,
        )
        # Temp scratch must be cleaned up in finally.
        assert not default_tmp.exists(), f"tmp dir was not cleaned: {default_tmp}"

        audit_path = out_dir / "harvest_audit.json"
        jsonl_path = out_dir / "diverse_clif.jsonl"
        assert audit_path.exists() and jsonl_path.exists()
        disk_audit = json.loads(audit_path.read_text())
        assert disk_audit["counts"] == audit["counts"]

        counts = disk_audit["counts"]
        assert counts["general_merged"] >= 18000, counts["general_merged"]
        wasm0 = counts["wasm"]["0"]
        assert wasm0["raw_functions"] >= 3000, wasm0
        assert wasm0["compiled_x86"] >= 3000, wasm0
        assert wasm0["compiled_x86"] == wasm0["raw_functions"], wasm0
        assert wasm0["kept_unique"] >= 1000, wasm0

        by_domain = counts["by_domain"]
        for dom in HARD_SYNTHETIC_DOMAINS:
            assert by_domain.get(dom) == 12, (dom, by_domain.get(dom))
            s = counts["synthetic_hard"][dom]
            assert s["requested"] == 12 and s["kept_unique"] == 12, s
        assert by_domain.get("rust_wasm_o0", 0) + by_domain.get(OOD_RUST_DOMAIN, 0) == wasm0["kept_unique"]
        assert by_domain.get(OOD_RUST_DOMAIN, 0) > 0, "expected OOD crypto/compress tags"

        tok_audit = disk_audit["tokenizer_audit"]
        assert tok_audit["unk_tokens"] == 0, tok_audit
        assert tok_audit["unk_pct"] == 0.0, tok_audit
        for dom, bucket in tok_audit["by_domain"].items():
            assert bucket["unk_pct"] == 0.0, (dom, bucket)

        cb = disk_audit["code_bytes"]
        assert cb["exact_code_bytes_functions"] == wasm0["kept_unique"], cb
        assert cb["mean_exact_code_bytes"] and cb["mean_exact_code_bytes"] > 0, cb
        assert cb["estimated_code_bytes_functions"] >= counts["general_merged"], cb

        # Stream-check every line for schema, canonical hash, and strict dedupe.
        seen: set = set()
        n = 0
        domain_actual: Dict[str, int] = {}
        wasm_records = 0
        ood_records = 0
        synthetic_hard_records = 0
        exact_records = 0
        with jsonl_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                n += 1
                for key in (
                    "clif_hash",
                    "source_domain",
                    "source_kind",
                    "name",
                    "clif_ir",
                    "canonical_ir",
                    "num_insts",
                    "num_blocks",
                    "est_code_bytes",
                    "canonical_token_count_v2",
                    "token_unk_count",
                    "code_bytes",
                    "code_bytes_source",
                ):
                    assert key in rec, f"missing output key {key}"
                assert rec["token_unk_count"] == 0, (rec["name"], rec["token_unk_count"])
                h = rec["clif_hash"]
                assert h == _sha16(rec["canonical_ir"]), (
                    rec["name"],
                    h,
                    _sha16(rec["canonical_ir"]),
                )
                assert h not in seen, f"duplicate canonical hash {h}"
                seen.add(h)
                dom = rec["source_domain"]
                domain_actual[dom] = domain_actual.get(dom, 0) + 1
                if rec["source_kind"] == "rust_wasm_cranelift_0139":
                    wasm_records += 1
                    if dom == OOD_RUST_DOMAIN:
                        ood_records += 1
                    for key in (
                        "name",
                        "clif_ir",
                        "clif_hash",
                        "source_domain",
                        "opt_level",
                        "code_bytes",
                        "num_insts",
                        "num_blocks",
                    ):
                        assert key in rec, f"missing wasm key {key}"
                    assert isinstance(rec["code_bytes"], int) and rec["code_bytes"] > 0, rec
                    assert rec["code_bytes_source"] == "cranelift_0.139_x86_64_speed"
                    assert rec["opt_level"] == "o0"
                    assert rec["clif_ir"].startswith("function ")
                    exact_records += 1
                elif rec["source_kind"] == "synthetic_cranelift_hard":
                    synthetic_hard_records += 1
                    assert rec["code_bytes"] is None
                    assert rec["source_domain"] in HARD_SYNTHETIC_DOMAINS
                    assert rec["code_bytes_source"] == "estimated"
                    assert isinstance(rec["est_code_bytes"], int)

        assert n == counts["total_functions"], (n, counts["total_functions"])
        assert len(seen) == n == counts["unique_hashes"]
        assert wasm_records == wasm0["kept_unique"], wasm_records
        assert ood_records > 0, "no rust_wasm_crypto_compress records in output"
        assert synthetic_hard_records == 12 * len(HARD_SYNTHETIC_DOMAINS)
        assert exact_records == cb["exact_code_bytes_functions"]
        assert domain_actual == by_domain, (domain_actual, by_domain)

        print(
            f"[PASS] test_mini_diverse_clif_harvest "
            f"(total={n}, general={counts['general_merged']}, "
            f"wasm_o0={wasm0['kept_unique']}, exact_code_bytes={exact_records}, "
            f"ood={ood_records}, unk={tok_audit['unk_pct']:.6f}%, "
            f"elapsed={time.perf_counter()-t0:.1f}s)"
        )
    finally:
        shutil.rmtree(out_dir, ignore_errors=True)
        shutil.rmtree(default_tmp, ignore_errors=True)


def main() -> int:
    t0 = time.perf_counter()
    test_wasm2clif_schema_and_real_code_bytes()
    test_mini_diverse_clif_harvest()
    print(
        f"\n[ALL PASS] test_harvest_diverse_clif finished in "
        f"{time.perf_counter()-t0:.1f}s"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
