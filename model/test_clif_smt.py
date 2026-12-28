"""End-to-end JSONL RPC tests for the 64-bit Z3 QF_ABV Cranelift CLIF verifier.

Exercises persistent Rust RPC `verify_clif_equiv` over all 5 required cases:
  1. Real `bzip2` `memory.unit` CLIF (srem + 3 brif tree) vs 0-branch branchless CLIF,
     plus buggy unsigned-remainder branchless rewrite (negative inputs -> sat).
  2. Dominated redundant tag-check elimination -> unsat, undominated removal -> sat.
  3. 64-bit memory load/store forwarding -> unsat, wrong-offset forwarding -> sat.
  4. Opaque call soundness: drop / reorder / changed args -> sat; identical -> unsat.
  5. Loop-invariant tag-check hoisting (fast loop + identical cold fallback) -> unsat,
     mutating non-invariant tag hoist -> sat.
"""

from __future__ import annotations

import argparse
import os
import shutil
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from model.verifier_client import (
    DEBUG_VERIFIER_BIN,
    RELEASE_VERIFIER_BIN,
    VerifierClient,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
MAIN_REPO_ROOT = Path("/home/joaogabriel/personal/programming/projects/ast-jepa")


def _resolve_verifier_bin(explicit: Optional[str | Path] = None) -> Path:
    candidates: List[Path] = []
    if explicit is not None:
        candidates.append(Path(explicit))
    if os.environ.get("VERIFIER_BIN"):
        candidates.append(Path(os.environ["VERIFIER_BIN"]))
    candidates.extend(
        [
            RELEASE_VERIFIER_BIN,
            DEBUG_VERIFIER_BIN,
            Path("/storage/cargo-target/ast-jepa/release/verifier"),
            Path("/storage/cargo-target/ast-jepa/debug/verifier"),
        ]
    )
    for p in candidates:
        if p.exists():
            return p
    raise FileNotFoundError(
        f"Verifier binary not found (tried {[str(c) for c in candidates]}). "
        "Run `CARGO_TARGET_DIR=/storage/cargo-target/ast-jepa cargo build --release -p verifier`."
    )


def _resolve_z3_bin() -> Optional[str]:
    if os.environ.get("Z3_BIN") and Path(os.environ["Z3_BIN"]).exists():
        return os.environ["Z3_BIN"]
    for p in (
        REPO_ROOT / ".venv/bin/z3",
        MAIN_REPO_ROOT / ".venv/bin/z3",
    ):
        if p.exists():
            return str(p)
    w = shutil.which("z3")
    return w


def _check(resp: Dict[str, Any], expected_status: str, label: str) -> None:
    assert resp.get("ok") is True, f"{label}: RPC not ok: {resp}"
    assert resp.get("status") == expected_status, f"{label}: expected {expected_status}, got {resp}"
    assert resp.get("smt_proven") is (expected_status == "unsat"), (
        f"{label}: smt_proven mismatch: {resp}"
    )


MEMORY_UNIT_BRANCHLESS = r"""
function u0:6(i64, i64, i64, i64) -> i64, i64 tail {
block0(v0: i64, v1: i64, v2: i64, v3: i64):
    v5 -> v3
    v6 = iconst.i64 4
    v10 = srem.i64 v5, v6
    v11 = iconst.i64 0
    v12 = icmp.i64 eq v10, v11
    v13 = iconst.i64 1
    v14 = iconst.i64 256
    v15 = select v12, v13, v14
    v16 = iconst.i64 2
    v17 = icmp.i64 eq v10, v16
    v18 = iconst.i64 0x0001_0000
    v19 = select v17, v18, v15
    v20 = iconst.i64 3
    v21 = icmp.i64 eq v10, v20
    v22 = iconst.i64 0x0100_0000
    v23 = select v21, v22, v19
    v24 = iconst.i64 1
    return v24, v23
}
"""

MEMORY_UNIT_BUGGY_BRANCHLESS = MEMORY_UNIT_BRANCHLESS.replace(
    "v6 = iconst.i64 4\n    v10 = srem.i64 v5, v6",
    "v6 = iconst.i64 3\n    v10 = band.i64 v5, v6",
)


def test_memory_unit_rpc(client: VerifierClient, z3_bin: Optional[str]) -> None:
    orig = (REPO_ROOT / "verifier/tests/fixtures/bzip2_memory_unit.clif").read_text()
    branchless = client.verify_clif_equiv(
        orig, MEMORY_UNIT_BRANCHLESS, timeout_ms=4000, z3_bin=z3_bin
    )
    _check(branchless, "unsat", "memory.unit branchless")

    buggy = client.verify_clif_equiv(
        orig, MEMORY_UNIT_BUGGY_BRANCHLESS, timeout_ms=4000, z3_bin=z3_bin
    )
    _check(buggy, "sat", "memory.unit buggy branchless")

    guarded = client.verify_clif_equiv(
        orig,
        MEMORY_UNIT_BUGGY_BRANCHLESS,
        guards=[{"param": 3, "op": "ge", "val": 0}],
        timeout_ms=4000,
        z3_bin=z3_bin,
    )
    _check(guarded, "unsat", "memory.unit guarded non-negative")

    mismatch = client.verify_clif_equiv(
        orig, MEMORY_UNIT_BRANCHLESS.replace("(i64, i64, i64, i64)", "(i64, i64, i64)"),
        timeout_ms=2000,
        z3_bin=z3_bin,
    )
    assert mismatch.get("ok") is False and "mismatch" in str(mismatch.get("error", "")).lower(), (
        f"signature mismatch should return clean error: {mismatch}"
    )
    print("[OK] RPC test 1: bzip2 memory.unit branchless/proof + negative bug + param guard")


TEST2_ORIG = r"""
function u0:0(i64) -> i64 tail {
block0(v0: i64):
    v1 = ireduce.i32 v0
    v2 = iconst.i32 1
    v3 = icmp eq v1, v2
    brif v3, block1, block2
block1:
    v4 = ireduce.i32 v0
    v5 = iconst.i32 1
    v6 = icmp eq v4, v5
    brif v6, block3, block4
block2:
    v7 = ireduce.i32 v0
    v8 = iconst.i32 2
    v9 = icmp eq v7, v8
    brif v9, block5, block4
block3:
    return v0
block5:
    v10 = iconst.i64 42
    return v10
block4:
    v11 = iconst.i64 0
    return v11
}
"""

TEST2_VALID = r"""
function u0:0(i64) -> i64 tail {
block0(v0: i64):
    v1 = ireduce.i32 v0
    v2 = iconst.i32 1
    v3 = icmp eq v1, v2
    brif v3, block1, block2
block1:
    jump block3
block2:
    v7 = ireduce.i32 v0
    v8 = iconst.i32 2
    v9 = icmp eq v7, v8
    brif v9, block5, block4
block3:
    return v0
block5:
    v10 = iconst.i64 42
    return v10
block4:
    v11 = iconst.i64 0
    return v11
}
"""

TEST2_BUGGY = r"""
function u0:0(i64) -> i64 tail {
block0(v0: i64):
    v1 = ireduce.i32 v0
    v2 = iconst.i32 1
    v3 = icmp eq v1, v2
    brif v3, block1, block2
block1:
    v4 = ireduce.i32 v0
    v5 = iconst.i32 1
    v6 = icmp eq v4, v5
    brif v6, block3, block4
block2:
    jump block4
block3:
    return v0
block4:
    v11 = iconst.i64 0
    return v11
}
"""


def test_dominated_tag_check_rpc(client: VerifierClient, z3_bin: Optional[str]) -> None:
    valid = client.verify_clif_equiv(
        TEST2_ORIG, TEST2_VALID, timeout_ms=3000, z3_bin=z3_bin
    )
    _check(valid, "unsat", "dominated tag check elimination")
    buggy = client.verify_clif_equiv(
        TEST2_ORIG, TEST2_BUGGY, timeout_ms=3000, z3_bin=z3_bin
    )
    _check(buggy, "sat", "undominated tag check removal")
    print("[OK] RPC test 2: dominated tag-check elimination (unsat) vs undominated removal (sat)")


TEST3_ORIG = r"""
function u0:0(i64, i64) -> i64 tail {
block0(v0: i64, v1: i64):
    store.i64 notrap aligned v1, v0+0
    v2 = load.i64 notrap aligned v0
    return v2
}
"""

TEST3_CAND = r"""
function u0:0(i64, i64) -> i64 tail {
block0(v0: i64, v1: i64):
    store.i64 notrap aligned v1, v0+0
    return v1
}
"""

TEST3_WRONG_OFFSET_ORIG = r"""
function u0:0(i64, i64) -> i64 tail {
block0(v0: i64, v1: i64):
    store.i64 notrap aligned v1, v0+0
    v2 = load.i64 notrap aligned v0+8
    return v2
}
"""


def test_memory_forwarding_rpc(client: VerifierClient, z3_bin: Optional[str]) -> None:
    ok = client.verify_clif_equiv(TEST3_ORIG, TEST3_CAND, timeout_ms=3000, z3_bin=z3_bin)
    _check(ok, "unsat", "store-to-load forwarding")
    bad = client.verify_clif_equiv(
        TEST3_WRONG_OFFSET_ORIG, TEST3_CAND, timeout_ms=3000, z3_bin=z3_bin
    )
    _check(bad, "sat", "wrong-offset forwarding")
    print("[OK] RPC test 3: memory load/store forwarding (unsat) vs wrong-offset (sat)")


TEST4_ORIG = r"""
function u0:0(i64, i64) -> i64 tail {
    sig0 = (i64, i64) -> i64 system_v
    fn0 = u1:1 sig0
block0(v0: i64, v1: i64):
    v2 = call fn0(v0, v1)
    return v1
}
"""

TEST4_DROPPED = r"""
function u0:0(i64, i64) -> i64 tail {
block0(v0: i64, v1: i64):
    return v1
}
"""

TEST4_REORDERED_ORIG = r"""
function u0:0(i64, i64) -> i64 tail {
    sig0 = (i64, i64) -> i64 system_v
    fn0 = u1:1 sig0
    fn1 = u1:2 sig0
block0(v0: i64, v1: i64):
    v2 = call fn0(v0, v1)
    v3 = call fn1(v0, v1)
    return v1
}
"""

TEST4_REORDERED_CAND = r"""
function u0:0(i64, i64) -> i64 tail {
    sig0 = (i64, i64) -> i64 system_v
    fn0 = u1:1 sig0
    fn1 = u1:2 sig0
block0(v0: i64, v1: i64):
    v2 = call fn1(v0, v1)
    v3 = call fn0(v0, v1)
    return v1
}
"""


def test_opaque_call_rpc(client: VerifierClient, z3_bin: Optional[str]) -> None:
    same = client.verify_clif_equiv(
        TEST4_ORIG, TEST4_ORIG.replace("u0:0", "u0:9"), timeout_ms=3000, z3_bin=z3_bin
    )
    _check(same, "unsat", "identical call")
    dropped = client.verify_clif_equiv(
        TEST4_ORIG, TEST4_DROPPED, timeout_ms=3000, z3_bin=z3_bin
    )
    _check(dropped, "sat", "dropped call")
    reordered = client.verify_clif_equiv(
        TEST4_REORDERED_ORIG, TEST4_REORDERED_CAND, timeout_ms=3000, z3_bin=z3_bin
    )
    _check(reordered, "sat", "reordered calls")
    changed = client.verify_clif_equiv(
        TEST4_ORIG,
        TEST4_ORIG.replace("fn0(v0, v1)", "fn0(v1, v0)"),
        timeout_ms=3000,
        z3_bin=z3_bin,
    )
    _check(changed, "sat", "changed call args")
    print("[OK] RPC test 4: opaque call drop/reorder/args all sat; identical unsat")


TEST5_ORIG = r"""
function u0:0(i64, i64) -> i64 tail {
block0(v_tag: i64, v_n: i64):
    v_zero = iconst.i64 0
    jump block1(v_tag, v_zero, v_n)

block1(v_cur_tag: i64, v_i: i64, v_n: i64):
    v_t32 = ireduce.i32 v_cur_tag
    v_one32 = iconst.i32 1
    v_tag_ok = icmp eq v_t32, v_one32
    brif v_tag_ok, block2, block5

block2:
    v_done = icmp sge v_i, v_n
    brif v_done, block4, block3

block3:
    v_one = iconst.i64 1
    v_next = iadd.i64 v_i, v_one
    jump block1(v_cur_tag, v_next, v_n)

block4:
    return v_i

block5:
    v_err = iconst.i64 -1
    return v_err
}
"""

TEST5_CAND = r"""
function u0:0(i64, i64) -> i64 tail {
block0(v_tag: i64, v_n: i64):
    v_zero = iconst.i64 0
    v_t32 = ireduce.i32 v_tag
    v_one32 = iconst.i32 1
    v_tag_ok = icmp eq v_t32, v_one32
    brif v_tag_ok, block2, block6

block2:
    jump block3(v_tag, v_zero, v_n)

block3(v_cur_tag: i64, v_i: i64, v_n: i64):
    v_done = icmp sge v_i, v_n
    brif v_done, block5, block4

block4:
    v_one = iconst.i64 1
    v_next = iadd.i64 v_i, v_one
    jump block3(v_cur_tag, v_next, v_n)

block5:
    return v_i

block6:
    jump block7(v_tag, v_zero, v_n)

block7(v_cur_tag: i64, v_i: i64, v_n: i64):
    v_t32c = ireduce.i32 v_cur_tag
    v_one32c = iconst.i32 1
    v_tag_okc = icmp eq v_t32c, v_one32c
    brif v_tag_okc, block8, block11

block8:
    v_donec = icmp sge v_i, v_n
    brif v_donec, block10, block9

block9:
    v_onec = iconst.i64 1
    v_nextc = iadd.i64 v_i, v_onec
    jump block7(v_cur_tag, v_nextc, v_n)

block10:
    return v_i

block11:
    v_errc = iconst.i64 -1
    return v_errc
}
"""

TEST5_MUT_ORIG = TEST5_ORIG.replace(
    "v_next = iadd.i64 v_i, v_one\n    jump block1(v_cur_tag, v_next, v_n)",
    "v_next = iadd.i64 v_i, v_one\n    v_next_tag = iadd.i64 v_cur_tag, v_one\n    jump block1(v_next_tag, v_next, v_n)",
)

TEST5_MUT_CAND = TEST5_CAND.replace(
    "v_next = iadd.i64 v_i, v_one\n    jump block3(v_cur_tag, v_next, v_n)",
    "v_next = iadd.i64 v_i, v_one\n    v_next_tag = iadd.i64 v_cur_tag, v_one\n    jump block3(v_next_tag, v_next, v_n)",
).replace(
    "v_nextc = iadd.i64 v_i, v_onec\n    jump block7(v_cur_tag, v_nextc, v_n)",
    "v_nextc = iadd.i64 v_i, v_onec\n    v_next_tagc = iadd.i64 v_cur_tag, v_onec\n    jump block7(v_next_tagc, v_nextc, v_n)",
)


def test_loop_invariant_hoisting_rpc(client: VerifierClient, z3_bin: Optional[str]) -> None:
    ok = client.verify_clif_equiv(TEST5_ORIG, TEST5_CAND, timeout_ms=4000, z3_bin=z3_bin)
    _check(ok, "unsat", "loop invariant tag check hoisting")
    bad = client.verify_clif_equiv(
        TEST5_MUT_ORIG, TEST5_MUT_CAND, timeout_ms=4000, z3_bin=z3_bin
    )
    _check(bad, "sat", "non-invariant mutating tag hoist")
    print("[OK] RPC test 5: loop-invariant tag-check hoisting (unsat) vs mutating tag (sat)")



TEST9_SUBWORD_ORIG = r"""
function u0:0(i64, i64) -> i64 tail {
block0(v0: i64, v1: i64):
    v1b = ireduce.i8 v1
    store.i8 notrap v1b, v0+1
    v2 = load.i64 notrap aligned v0
    return v2
}
"""

TEST9_SUBWORD_CAND = r"""
function u0:0(i64, i64) -> i64 tail {
block0(v0: i64, v1: i64):
    v2 = load.i64 notrap aligned v0
    return v2
}
"""

TEST10_LOAD_ORIG = r"""
function u0:0(i64, i64) -> i64 tail {
block0(v0: i64, v1: i64):
    v2 = load.i64 v0
    return v1
}
"""

TEST10_NOTRAP_ORIG = TEST10_LOAD_ORIG.replace("load.i64 v0", "load.i64 notrap v0")

TEST10_CAND = r"""
function u0:0(i64, i64) -> i64 tail {
block0(v0: i64, v1: i64):
    return v1
}
"""

TEST11_CALL_ORIG = r"""
function u0:0(i64, i64) -> i64 tail {
    sig0 = (i64) -> i64 system_v
    fn0 = u1:1 sig0
block0(v0: i64, v1: i64):
    v2 = load.i64 notrap aligned v0
    v3 = call fn0(v1)
    v4 = load.i64 notrap aligned v0
    v5 = iadd.i64 v2, v4
    return v5
}
"""

TEST11_CALL_CAND = r"""
function u0:0(i64, i64) -> i64 tail {
    sig0 = (i64) -> i64 system_v
    fn0 = u1:1 sig0
block0(v0: i64, v1: i64):
    v2 = load.i64 notrap aligned v0
    v3 = call fn0(v1)
    v5 = iadd.i64 v2, v2
    return v5
}
"""

TEST11_NO_CALL_ORIG = r"""
function u0:0(i64, i64) -> i64 tail {
block0(v0: i64, v1: i64):
    v2 = load.i64 notrap aligned v0
    v4 = load.i64 notrap aligned v0
    v5 = iadd.i64 v2, v4
    return v5
}
"""

TEST11_NO_CALL_CAND = r"""
function u0:0(i64, i64) -> i64 tail {
block0(v0: i64, v1: i64):
    v2 = load.i64 notrap aligned v0
    v5 = iadd.i64 v2, v2
    return v5
}
"""


def test_soundness_subword_trapping_call_rpc(
    client: VerifierClient, z3_bin: Optional[str]
) -> None:
    # Soundness A: byte-granular little-endian memory (store.i8 + overlapping load.i64).
    sub = client.verify_clif_equiv(
        TEST9_SUBWORD_ORIG, TEST9_SUBWORD_CAND, timeout_ms=3000, z3_bin=z3_bin
    )
    _check(sub, "sat", "store.i8 overlapping load.i64")

    # Soundness B: non-notrap load/store traps; notrap unused load can be dropped.
    trap_load = client.verify_clif_equiv(
        TEST10_LOAD_ORIG, TEST10_CAND, timeout_ms=3000, z3_bin=z3_bin
    )
    _check(trap_load, "sat", "dropped non-notrap load")
    notrap_load = client.verify_clif_equiv(
        TEST10_NOTRAP_ORIG, TEST10_CAND, timeout_ms=3000, z3_bin=z3_bin
    )
    _check(notrap_load, "unsat", "dropped unused notrap load")

    # Soundness C: opaque call clobbers memory; no-call CSE still proven.
    call_cse = client.verify_clif_equiv(
        TEST11_CALL_ORIG, TEST11_CALL_CAND, timeout_ms=3000, z3_bin=z3_bin
    )
    _check(call_cse, "sat", "load CSE across call")
    no_call_cse = client.verify_clif_equiv(
        TEST11_NO_CALL_ORIG, TEST11_NO_CALL_CAND, timeout_ms=3000, z3_bin=z3_bin
    )
    _check(no_call_cse, "unsat", "load CSE without call")
    print(
        "[OK] RPC soundness: byte memory (sat), trapping loads (sat/unsat), "
        "call memory clobber (sat/unsat)"
    )


def test_local_region_rpc(client: VerifierClient, z3_bin: Optional[str]) -> None:
    orig = (REPO_ROOT / "verifier/tests/fixtures/inflate_fast_go_orig.clif").read_text()
    cand = (REPO_ROOT / "verifier/tests/fixtures/inflate_fast_go_cand.clif").read_text()
    needle = "    v52 = iconst.i64 1\n    v53 = iadd v51, v52  ; v52 = 1"
    assert needle in orig, "block20 pattern missing from inflate_fast_go_orig.clif"
    peephole = orig.replace(
        needle, "    v52 = iconst.i64 -1\n    v53 = isub v51, v52"
    )
    # Best-of-up-to-3 to avoid transient OS scheduler noise; normally ~8ms.
    elapsed = float("inf")
    for _ in range(3):
        t0 = time.perf_counter()
        ok = client.verify_clif_equiv(orig, peephole, timeout_ms=4000, z3_bin=z3_bin)
        elapsed = min(elapsed, time.perf_counter() - t0)
        _check(ok, "unsat", "intra-block peephole in 74-block multi-loop function")
        if elapsed < 0.150:
            break
    assert elapsed < 0.150, f"local-region whole-function proof took {elapsed*1000:.1f} ms"

    region_elapsed = float("inf")
    for _ in range(3):
        t1 = time.perf_counter()
        region = client._rpc(
            {
                "cmd": "verify_clif_region",
                "orig_clif": orig,
                "cand_clif": cand,
                "blocks": [5],
                "timeout_ms": 4000,
                **({"z3_bin": z3_bin} if z3_bin else {}),
            }
        )
        region_elapsed = min(region_elapsed, time.perf_counter() - t1)
        _check(region, "sat", "verify_clif_region block5 dropped check")
        if region_elapsed < 0.150:
            break
    assert region_elapsed < 0.150, (
        f"verify_clif_region block5 took {region_elapsed*1000:.1f} ms"
    )
    print(
        f"[OK] RPC local-region slicing: peephole unsat in {elapsed*1000:.1f} ms, "
        f"block5 sat in {region_elapsed*1000:.1f} ms"
    )

def main(verifier_bin: Optional[str | Path] = None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--verifier-bin", default=None)
    args, _unknown = parser.parse_known_args()
    binary = _resolve_verifier_bin(verifier_bin or args.verifier_bin)
    z3_bin = _resolve_z3_bin()
    with VerifierClient(binary) as client:
        test_memory_unit_rpc(client, z3_bin)
        test_dominated_tag_check_rpc(client, z3_bin)
        test_memory_forwarding_rpc(client, z3_bin)
        test_opaque_call_rpc(client, z3_bin)
        test_loop_invariant_hoisting_rpc(client, z3_bin)
        test_soundness_subword_trapping_call_rpc(client, z3_bin)
        test_local_region_rpc(client, z3_bin)
    print(f"[OK] All CLIF SMT JSONL RPC E2E tests passed using {binary}")


if __name__ == "__main__":
    main()
