use verifier::{
    parse_clif_function, verify_clif_equiv, ClifParamGuard, SmtOutcome,
};

fn z3_bin() -> String {
    if let Ok(bin) = std::env::var("Z3_BIN") {
        if !bin.is_empty() {
            return bin;
        }
    }
    let worktree_z3 = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .join(".venv/bin/z3");
    if worktree_z3.exists() {
        return worktree_z3.to_string_lossy().into_owned();
    }
    let main_z3 = std::path::PathBuf::from(
        "/home/joaogabriel/personal/programming/projects/ast-jepa/.venv/bin/z3",
    );
    if main_z3.exists() {
        return main_z3.to_string_lossy().into_owned();
    }
    "z3".to_string()
}

fn proven(orig: &str, cand: &str, guards: &[ClifParamGuard]) -> bool {
    matches!(
        verify_clif_equiv(orig, cand, &z3_bin(), 4000, guards).unwrap(),
        SmtOutcome::ProvenEquivalent
    )
}

fn disproven(orig: &str, cand: &str, guards: &[ClifParamGuard]) -> bool {
    matches!(
        verify_clif_equiv(orig, cand, &z3_bin(), 4000, guards).unwrap(),
        SmtOutcome::Disproven { .. }
    )
}

#[test]
fn test1_real_bzip2_memory_unit_branchless_equiv_and_negative_bug() {
    let orig = include_str!("fixtures/bzip2_memory_unit.clif");
    let parsed = parse_clif_function(orig).expect("parse real bzip2 memory.unit CLIF");
    assert_eq!(parsed.params.len(), 4);
    assert_eq!(parsed.returns.len(), 2);
    assert!(parsed.block_by_id.contains_key(&10));

    // 0-branch branchless CLIF for memory.unit, exact for all 64-bit signed `v5`.
    let branchless = r#"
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
"#;
    assert!(
        proven(orig, branchless, &[]),
        "real bzip2 memory.unit must be proven equivalent to exact branchless CLIF"
    );

    // Buggy branchless: uses unsigned low bits (`band v5, 3`), ignoring signed negative
    // remainder semantics (`srem(-1, 4) = -1` -> unit 256, while `(-1) & 3 = 3` -> 0x1000000).
    let buggy_branchless = branchless.replace(
        "v6 = iconst.i64 4\n    v10 = srem.i64 v5, v6",
        "v6 = iconst.i64 3\n    v10 = band.i64 v5, v6",
    );
    assert!(buggy_branchless.contains("band.i64"));
    assert!(
        disproven(orig, &buggy_branchless, &[]),
        "buggy unsigned-remainder branchless rewrite must be disproven (sat)"
    );

    // Also validate param guard RPC semantics: under v3 >= 0, the band version is still wrong
    // for e.g. positive? Actually positive values match srem; under v3 >= 0 it IS equivalent!
    let guard = ClifParamGuard {
        param: 3,
        op: "ge".into(),
        val: 0,
    };
    assert!(
        proven(orig, &buggy_branchless, &[guard]),
        "under guard v3 >= 0, srem(v3,4) matches low bits"
    );
}

#[test]
fn test2_dominated_redundant_tag_check_elimination_and_undominated_removal() {
    let orig = r#"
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
"#;
    // Dominated second check in block1 eliminated: block0 check ensures tag == 1.
    let cand_valid = r#"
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
"#;
    assert!(
        proven(orig, cand_valid, &[]),
        "eliminating dominated redundant tag check must be proven"
    );

    // Remove the UNDOMINATED tag==2 check in block2 (always fall through as failure).
    let cand_buggy = r#"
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
"#;
    assert!(
        disproven(orig, cand_buggy, &[]),
        "removing undominated tag==2 check must be disproven (sat)"
    );
}

#[test]
fn test3_memory_load_store_forwarding_and_wrong_offset() {
    let orig = r#"
function u0:0(i64, i64) -> i64 tail {
    sig0 = (i64) -> i64 system_v
block0(v0: i64, v1: i64):
    store.i64 notrap aligned v1, v0+0
    v2 = load.i64 notrap aligned v0
    return v2
}
"#;
    let cand = r#"
function u0:0(i64, i64) -> i64 tail {
block0(v0: i64, v1: i64):
    store.i64 notrap aligned v1, v0+0
    return v1
}
"#;
    assert!(
        proven(orig, cand, &[]),
        "store-to-load forwarding at same address must be proven"
    );

    let orig_wrong_offset = r#"
function u0:0(i64, i64) -> i64 tail {
block0(v0: i64, v1: i64):
    store.i64 notrap aligned v1, v0+0
    v2 = load.i64 notrap aligned v0+8
    return v2
}
"#;
    let cand_wrong_offset = r#"
function u0:0(i64, i64) -> i64 tail {
block0(v0: i64, v1: i64):
    store.i64 notrap aligned v1, v0+0
    return v1
}
"#;
    assert!(
        disproven(orig_wrong_offset, cand_wrong_offset, &[]),
        "wrong-offset store-to-load forwarding must be disproven (sat)"
    );
}

#[test]
fn test4_opaque_call_soundness_drop_reorder_args() {
    let orig = r#"
function u0:0(i64, i64) -> i64 tail {
    sig0 = (i64, i64) -> i64 system_v
    sig1 = (i64, i64) -> i64 system_v
    fn0 = u1:1 sig0
    fn1 = u1:2 sig1
block0(v0: i64, v1: i64):
    v2 = call fn0(v0, v1)
    return v1
}
"#;
    let same = orig.replace("function u0:0", "function u0:9");
    assert!(
        proven(orig, &same, &[]),
        "identical opaque call must be proven equivalent"
    );

    let dropped = r#"
function u0:0(i64, i64) -> i64 tail {
block0(v0: i64, v1: i64):
    return v1
}
"#;
    assert!(
        disproven(orig, dropped, &[]),
        "dropping an opaque call must be disproven (sat)"
    );

    let reordered_orig = r#"
function u0:0(i64, i64) -> i64 tail {
    sig0 = (i64, i64) -> i64 system_v
    fn0 = u1:1 sig0
    fn1 = u1:2 sig0
block0(v0: i64, v1: i64):
    v2 = call fn0(v0, v1)
    v3 = call fn1(v0, v1)
    return v1
}
"#;
    let reordered_cand = r#"
function u0:0(i64, i64) -> i64 tail {
    sig0 = (i64, i64) -> i64 system_v
    fn0 = u1:1 sig0
    fn1 = u1:2 sig0
block0(v0: i64, v1: i64):
    v2 = call fn1(v0, v1)
    v3 = call fn0(v0, v1)
    return v1
}
"#;
    assert!(
        disproven(reordered_orig, reordered_cand, &[]),
        "reordering opaque calls must be disproven (sat)"
    );

    let changed_arg = orig.replace("v2 = call fn0(v0, v1)", "v2 = call fn0(v1, v0)");
    assert!(
        disproven(orig, &changed_arg, &[]),
        "changing opaque call arguments must be disproven (sat)"
    );
}

#[test]
fn test5_loop_invariant_tag_check_hoisting() {
    // `loop7`-style loop: tag is checked at loop header every iteration and preserved
    // unchanged on the back-edge. Candidate hoists the invariant check before the loop
    // into a fast loop + identical slow fallback loop.
    let orig = r#"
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
"#;

    let cand = r#"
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
"#;
    assert!(
        proven(orig, cand, &[]),
        "hoisting a preserved loop-invariant tag check must be proven"
    );

    // Buggy hoist: tag mutates each iteration (becomes 2 after first iteration), yet the
    // hoisted fast loop assumes it stays 1. Original catches tag!=1 on iteration 2 and
    // returns cold (-1); candidate fast loop continues and returns v_n.
    let orig_mut = r#"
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
    v_next_tag = iadd.i64 v_cur_tag, v_one
    jump block1(v_next_tag, v_next, v_n)

block4:
    return v_i

block5:
    v_err = iconst.i64 -1
    return v_err
}
"#;
    let cand_mut = r#"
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
    v_next_tag = iadd.i64 v_cur_tag, v_one
    jump block3(v_next_tag, v_next, v_n)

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
    v_next_tagc = iadd.i64 v_cur_tag, v_onec
    jump block7(v_next_tagc, v_nextc, v_n)

block10:
    return v_i

block11:
    v_errc = iconst.i64 -1
    return v_errc
}
"#;
    assert!(
        disproven(orig_mut, cand_mut, &[]),
        "hoisting a mutating/non-invariant tag check must be disproven (sat)"
    );

    // Sanity: malformed signature mismatch returns clean error.
    let wrong_params = orig.replacen("(i64, i64)", "(i64, i64, i64)", 1);
    assert!(verify_clif_equiv(orig, &wrong_params, &z3_bin(), 1000, &[]).is_err());
}

#[test]
fn test6_inflate_fast_go_multi_loop_crash_regression() {
    // Real Milo `inflate_fast` (`fn_id=139`, `name=go`, 367 insts) multi-loop CFG
    // that previously triggered exponential bounded-path enumeration/OOM and killed
    // the persistent RPC process. Must return cleanly (budgeted Unknown is fine)
    // and must NEVER falsely claim the check-dropping candidate is equivalent.
    let orig = include_str!("fixtures/inflate_fast_go_orig.clif");
    let cand = include_str!("fixtures/inflate_fast_go_cand.clif");
    let parsed_orig = parse_clif_function(orig).expect("parse inflate_fast orig");
    let parsed_cand = parse_clif_function(cand).expect("parse inflate_fast cand");
    assert_eq!(parsed_orig.blocks.len(), 74);
    assert_eq!(parsed_cand.blocks.len(), 74);

    let outcome = verify_clif_equiv(orig, cand, &z3_bin(), 500, &[])
        .expect("multi-loop crash reproducer must return cleanly");
    assert!(
        !matches!(outcome, SmtOutcome::ProvenEquivalent),
        "dropping CFG checks must not be proven equivalent: {outcome:?}"
    );
}

#[test]
fn test7_range_proven_overflow_check_elimination() {
    let bounded_orig = r#"
function u0:0(i64) -> i64 tail {
block0(v0: i64):
    v1 = iconst.i64 256
    v2 = icmp slt v0, v1
    brif v2, block1, block2
block1:
    v3 = iconst.i64 1
    v4, v5 = sadd_overflow.i64 v0, v3
    brif v5, block3, block4
block2:
    v6 = iconst.i64 0
    return v6
block3:
    trap user0
block4:
    return v4
}
"#;
    let bounded_cand = r#"
function u0:0(i64) -> i64 tail {
block0(v0: i64):
    v1 = iconst.i64 256
    v2 = icmp slt v0, v1
    brif v2, block1, block2
block1:
    v3 = iconst.i64 1
    v4 = iadd.i64 v0, v3
    jump block4
block2:
    v6 = iconst.i64 0
    return v6
block4:
    return v4
}
"#;
    assert!(
        proven(bounded_orig, bounded_cand, &[]),
        "overflow check inside v < 256 range must be eliminable (unsat)"
    );

    // Same rewrite on an unbounded value: v = i64::MAX traps in orig but wraps in cand.
    let unbounded_orig = r#"
function u0:0(i64) -> i64 tail {
block0(v0: i64):
    v3 = iconst.i64 1
    v4, v5 = sadd_overflow.i64 v0, v3
    brif v5, block2, block1
block1:
    return v4
block2:
    trap user0
}
"#;
    let unbounded_cand = r#"
function u0:0(i64) -> i64 tail {
block0(v0: i64):
    v3 = iconst.i64 1
    v4 = iadd.i64 v0, v3
    return v4
}
"#;
    assert!(
        disproven(unbounded_orig, unbounded_cand, &[]),
        "removing overflow check on unbounded value must be disproven (sat)"
    );
}

#[test]
fn test8_cross_block_tag_fact_propagation() {
    let tag1_orig = r#"
function u0:0(i64) -> i64 tail {
block0(v_val: i64):
    v_tag = iconst.i64 1
    jump block1(v_tag, v_val)
block1(v_t: i64, v_x: i64):
    v_t32 = ireduce.i32 v_t
    v_one = iconst.i32 1
    v_ok = icmp eq v_t32, v_one
    brif v_ok, block2, block3
block2:
    return v_x
block3:
    v_err = iconst.i64 -1
    return v_err
}
"#;
    // block0 passes constant tag 1 into block1; folding the tag check to `jump block2`
    // is range/tag-proven safe.
    let tag1_cand = r#"
function u0:0(i64) -> i64 tail {
block0(v_val: i64):
    v_tag = iconst.i64 1
    jump block1(v_tag, v_val)
block1(v_t: i64, v_x: i64):
    jump block2
block2:
    return v_x
block3:
    v_err = iconst.i64 -1
    return v_err
}
"#;
    assert!(
        proven(tag1_orig, tag1_cand, &[]),
        "fold tag check when predecessor passes iconst 1 must be proven (unsat)"
    );

    // Same candidate folding, but predecessor now passes constant tag 2: folding is unsound.
    let tag2_orig = tag1_orig.replace("v_tag = iconst.i64 1", "v_tag = iconst.i64 2");
    assert!(
        disproven(&tag2_orig, tag1_cand, &[]),
        "folding tag check when predecessor passes iconst 2 must be disproven (sat)"
    );
}

use std::time::{Duration, Instant};
use verifier::clif_smt::verify_clif_region;

#[test]
fn test9_soundness_subword_byte_granular_memory() {
    let orig = r#"
function u0:0(i64, i64) -> i64 tail {
block0(v0: i64, v1: i64):
    v1b = ireduce.i8 v1
    store.i8 notrap v1b, v0+1
    v2 = load.i64 notrap aligned v0
    return v2
}
"#;
    let cand_dropped_store = r#"
function u0:0(i64, i64) -> i64 tail {
block0(v0: i64, v1: i64):
    v2 = load.i64 notrap aligned v0
    return v2
}
"#;
    assert!(
        disproven(orig, cand_dropped_store, &[]),
        "store.i8 followed by overlapping load.i64 cannot drop the store (must be sat)"
    );

    // Positive byte roundtrip: storing an i8 and loading it back equals the stored low byte.
    let byte_orig = r#"
function u0:0(i64, i64) -> i8 tail {
block0(v0: i64, v1: i64):
    v1b = ireduce.i8 v1
    store.i8 notrap v1b, v0+0
    v2 = load.i8 notrap v0
    return v2
}
"#;
    let byte_cand = r#"
function u0:0(i64, i64) -> i8 tail {
block0(v0: i64, v1: i64):
    v1b = ireduce.i8 v1
    store.i8 notrap v1b, v0+0
    return v1b
}
"#;
    assert!(
        proven(byte_orig, byte_cand, &[]),
        "byte store/load roundtrip must be proven equivalent"
    );
}

#[test]
fn test10_soundness_trapping_memory_ops() {
    let orig_load = r#"
function u0:0(i64, i64) -> i64 tail {
block0(v0: i64, v1: i64):
    v2 = load.i64 v0
    return v1
}
"#;
    let cand_no_load = r#"
function u0:0(i64, i64) -> i64 tail {
block0(v0: i64, v1: i64):
    return v1
}
"#;
    assert!(
        disproven(orig_load, cand_no_load, &[]),
        "dropping a non-notrap load must be disproven (may trap on invalid address)"
    );

    let orig_notrap = orig_load.replace("load.i64 v0", "load.i64 notrap v0");
    assert!(
        proven(&orig_notrap, cand_no_load, &[]),
        "dropping an unused notrap load must be proven equivalent"
    );

    let orig_store = r#"
function u0:0(i64, i64) -> i64 tail {
block0(v0: i64, v1: i64):
    store.i64 v1, v0
    return v1
}
"#;
    assert!(
        disproven(orig_store, cand_no_load, &[]),
        "dropping a non-notrap store must be disproven (may trap on invalid address)"
    );
}

#[test]
fn test11_soundness_call_clobbers_memory() {
    let orig = r#"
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
"#;
    let cand_cse_across_call = r#"
function u0:0(i64, i64) -> i64 tail {
    sig0 = (i64) -> i64 system_v
    fn0 = u1:1 sig0
block0(v0: i64, v1: i64):
    v2 = load.i64 notrap aligned v0
    v3 = call fn0(v1)
    v5 = iadd.i64 v2, v2
    return v5
}
"#;
    assert!(
        disproven(orig, cand_cse_across_call, &[]),
        "CSE-ing a load across an opaque call must be disproven (call clobbers memory)"
    );

    let no_call_orig = r#"
function u0:0(i64, i64) -> i64 tail {
block0(v0: i64, v1: i64):
    v2 = load.i64 notrap aligned v0
    v4 = load.i64 notrap aligned v0
    v5 = iadd.i64 v2, v4
    return v5
}
"#;
    let no_call_cand = r#"
function u0:0(i64, i64) -> i64 tail {
block0(v0: i64, v1: i64):
    v2 = load.i64 notrap aligned v0
    v5 = iadd.i64 v2, v2
    return v5
}
"#;
    assert!(
        proven(no_call_orig, no_call_cand, &[]),
        "CSE of a notrap load without intervening call/store must be proven"
    );

    let call_ret_orig = r#"
function u0:0(i64, i64) -> i64 tail {
    sig0 = (i64, i64) -> i64 system_v
    fn0 = u1:1 sig0
block0(v0: i64, v1: i64):
    v2 = call fn0(v0, v1)
    return v2
}
"#;
    let call_ret_same = call_ret_orig.replace("u0:0", "u0:9");
    assert!(
        proven(call_ret_orig, &call_ret_same, &[]),
        "identical calls with identical (mem, args) must remain proven equivalent"
    );
}

#[test]
fn test12_local_region_slicing_speed_and_block5_disproof() {
    let orig = include_str!("fixtures/inflate_fast_go_orig.clif");
    let cand_dropped = include_str!("fixtures/inflate_fast_go_cand.clif");

    let needle = "    v52 = iconst.i64 1\n    v53 = iadd v51, v52  ; v52 = 1";
    assert!(orig.contains(needle), "block20 pattern missing from fixture");
    let peephole_cand = orig.replace(
        needle,
        "    v52 = iconst.i64 -1\n    v53 = isub v51, v52",
    );
    assert!(peephole_cand.contains("v53 = isub v51, v52"));

    // Best-of-up-to-3 to avoid scheduler noise when cargo runs tests in parallel;
    // normal proof latency is ~10ms.
    let mut best_peephole = Duration::MAX;
    for _ in 0..3 {
        let t0 = Instant::now();
        let outcome =
            verify_clif_equiv(orig, &peephole_cand, &z3_bin(), 4000, &[]).unwrap();
        let elapsed = t0.elapsed();
        assert!(
            matches!(outcome, SmtOutcome::ProvenEquivalent),
            "intra-block peephole rewrite inside 74-block multi-loop function must be proven: {outcome:?}"
        );
        best_peephole = best_peephole.min(elapsed);
        if best_peephole < Duration::from_millis(150) {
            break;
        }
    }
    assert!(
        best_peephole < Duration::from_millis(150),
        "local-region proof should be <150ms, took {best_peephole:?}"
    );

    let mut best_region = Duration::MAX;
    for _ in 0..3 {
        let t1 = Instant::now();
        let region_out =
            verify_clif_region(orig, cand_dropped, &[5], &z3_bin(), 4000, &[]).unwrap();
        let region_elapsed = t1.elapsed();
        assert!(
            matches!(region_out, SmtOutcome::Disproven { .. }),
            "verify_clif_region block5 must disprove dropped check: {region_out:?}"
        );
        best_region = best_region.min(region_elapsed);
        if best_region < Duration::from_millis(150) {
            break;
        }
    }
    assert!(
        best_region < Duration::from_millis(150),
        "verify_clif_region block5 should be <150ms, took {best_region:?}"
    );
}
