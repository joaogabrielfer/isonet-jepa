use serde_json::Value;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::{Mutex, OnceLock};
use std::time::Instant;
use verifier::clif_certs::{
    sample_witness, verify_rewrite_certificate, CertificateRegistry, CertificateStatus,
    RuleTemplateId, RewriteWitness,
};
use verifier::clif_opt::{
    compile_clif_x86_64_code_bytes, rewrite_clif_function, rewrite_clif_jsonl,
    rewrite_clif_jsonl_with_overrides, validate_clif_cranelift, ClifInputRecord, ClifOptConfig,
};
use verifier::{verify_clif_equiv, SmtOutcome};

fn disabled_cfg() -> ClifOptConfig {
    ClifOptConfig {
        select: false,
        tag_prop: false,
        loop_hoist: false,
        pow2: false,
        load_cse: false,
        xblock_load_cse: false,
        licm: false,
        ovf_elim: false,
        dead_prune: false,
        signed_pow2: false,
        superblock: false,
        peephole: false,
        tnum: false,
        sbbv: false,
        max_passes: 4,
    }
}

fn cfg_with(f: impl FnOnce(&mut ClifOptConfig)) -> ClifOptConfig {
    let mut c = disabled_cfg();
    f(&mut c);
    c
}

fn z3_bin() -> String {
    if let Ok(bin) = std::env::var("Z3_BIN") {
        if !bin.is_empty() {
            return bin;
        }
    }
    for cand in [
        "/home/joaogabriel/personal/programming/projects/ast-jepa/.venv/bin/z3",
        "/home/joaogabriel/.t3/worktrees/ast-jepa/ast-jepa/.venv/bin/z3",
    ] {
        if Path::new(cand).exists() {
            return cand.to_string();
        }
    }
    let worktree = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .join(".venv/bin/z3");
    if worktree.exists() {
        return worktree.to_string_lossy().into_owned();
    }
    "z3".to_string()
}

fn assert_equiv_unsat(orig: &str, cand: &str, ctx: &str) {
    let outcome = verify_clif_equiv(orig, cand, &z3_bin(), 20000, &[])
        .unwrap_or_else(|e| panic!("{ctx}: verify_clif_equiv error: {e}"));
    assert!(
        matches!(outcome, SmtOutcome::ProvenEquivalent),
        "{ctx}: expected unsat equivalence, got {outcome:?}\n--- orig ---\n{orig}\n--- cand ---\n{cand}"
    );
}

fn assert_cranelift_valid(cand: &str, ctx: &str) {
    validate_clif_cranelift(cand)
        .unwrap_or_else(|e| panic!("{ctx}: cranelift-reader invalid: {e}\n{cand}"));
}

fn has_kind(out: &verifier::clif_opt::ClifRewriteOutcome, kind: &str) -> bool {
    out.rewrites_applied.iter().any(|a| a.kind == kind)
}

const SELECT_DIAMOND_IR: &str = r#"function u0:1(i64, i64) -> i64, i64 tail {
block0(v0: i64, v1: i64):
    v2 = iconst.i64 1
    v3 = icmp eq v0, v2
    brif v3, block1, block2

block1:
    v4 = iconst.i64 10
    v5 = iconst.i64 1
    return v5, v4

block2:
    v6 = iconst.i64 20
    v7 = iconst.i64 1
    return v7, v6
}"#;

const NESTED_RETURN_TREE_IR: &str = r#"function u0:7(i64, i64) -> i64, i64 tail {
block0(v0: i64, v1: i64):
    v2 = srem.i64 v0, v0
    jump block8

block8:
    v3 = iconst.i64 2
    v4 = icmp slt v1, v3
    brif v4, block2, block5

block2:
    v5 = iconst.i64 0
    v6 = icmp eq v1, v5
    brif v6, block3, block4

block3:
    v7 = iconst.i64 1
    v8 = iconst.i64 1
    return v8, v7

block4:
    v9 = iconst.i64 256
    v10 = iconst.i64 1
    return v10, v9

block5:
    v11 = iconst.i64 2
    v12 = icmp eq v1, v11
    brif v12, block6, block7

block6:
    v13 = iconst.i64 0x0001_0000
    v14 = iconst.i64 1
    return v14, v13

block7:
    v15 = iconst.i64 0x0100_0000
    v16 = iconst.i64 1
    return v16, v15

block9 cold:
    v17 = iconst.i64 255
    v18 = iconst.i64 0
    return v17, v18
}"#;

const DOMINATED_TAG_IR: &str = r#"function u0:2(i64) -> i64 tail {
block0(v0: i64):
    v1 = ireduce.i32 v0
    v2 = iconst.i32 1
    v3 = icmp eq v1, v2
    brif v3, block1, block2

block1:
    v4 = ireduce.i32 v0
    v5 = iconst.i32 1
    v6 = icmp eq v4, v5
    brif v6, block3, block2

block2:
    v7 = iconst.i64 20
    return v7

block3:
    v8 = iconst.i64 10
    return v8
}"#;

const GLOBAL_TAG_IR: &str = r#"function u0:3(i64) -> i64 tail {
block0(v0: i64):
    v1 = ireduce.i32 v0
    v2 = iconst.i32 1
    v3 = icmp eq v1, v2
    brif v3, block1(v0), block2

block1(v4: i64):
    v5 = ireduce.i32 v4
    v6 = iconst.i32 1
    v7 = icmp eq v5, v6
    brif v7, block3, block4

block2:
    v8 = iconst.i64 0
    return v8

block3:
    v9 = iconst.i64 10
    return v9

block4:
    v10 = iconst.i64 20
    return v10
}"#;

const V5_TNUM_MASK_ELIM_IR: &str = r#"function u0:111(i64) -> i64 tail {
block0(v0: i64):
    v1 = iconst.i64 0xffffffff
    v2 = band.i64 v0, v1
    v3 = band.i64 v2, v1
    v4 = iconst.i64 15
    v5 = bor.i64 v0, v4
    v6 = bor.i64 v5, v4
    v7 = iadd.i64 v3, v6
    return v7
}"#;

const V5_TNUM_ICMP_FOLD_IR: &str = r#"function u0:112(i64) -> i64 tail {
block0(v0: i64):
    v1 = iconst.i64 0xffffffff
    v2 = band.i64 v0, v1
    v3 = iconst.i64 0x1ffffffff
    v4 = icmp.i64 eq v2, v3
    brif v4, block1, block2

block1:
    v5 = iconst.i64 1
    return v5

block2:
    v6 = iconst.i64 2
    return v6
}"#;

const V5_TNUM_OVF_IR: &str = r#"function u0:113(i64) -> i64 tail {
block0(v0: i64):
    v1 = iconst.i64 0xffffffff
    v2 = band.i64 v0, v1
    v3, v4 = sadd_overflow v2, v2
    brif v4, block1, block2

block1:
    v5 = iconst.i64 0
    return v5

block2:
    return v3
}"#;

const V5_TNUM_POW2_IR: &str = r#"function u0:114(i64) -> i64 tail {
block0(v0: i64):
    v1 = iconst.i64 0x7fffffffffffffff
    v2 = band.i64 v0, v1
    v3 = bxor.i64 v2, v1
    v4 = iconst.i64 8
    v5 = srem.i64 v3, v4
    return v5
}"#;

const OVF_DIRECT_SADD_IR: &str = r#"function u0:115(i64) -> i64 tail {
block0(v0: i64):
    v1 = iconst.i64 0xffff
    v2 = band.i64 v0, v1
    v3, v4 = sadd_overflow v2, v2
    brif v4, block1, block2

block1:
    v5 = iconst.i64 0
    return v5

block2:
    return v3
}"#;

const OVF_DIRECT_SSUB_IR: &str = r#"function u0:116(i64) -> i64 tail {
block0(v0: i64):
    v1 = iconst.i64 0xffff
    v2 = band.i64 v0, v1
    v3, v4 = ssub_overflow v2, v2
    brif v4, block1, block2

block1:
    v5 = iconst.i64 0
    return v5

block2:
    return v3
}"#;

const OVF_DIRECT_SMUL_IR: &str = r#"function u0:117(i64) -> i64 tail {
block0(v0: i64):
    v1 = iconst.i64 0xffff
    v2 = band.i64 v0, v1
    v3, v4 = smul_overflow v2, v2
    brif v4, block1, block2

block1:
    v5 = iconst.i64 0
    return v5

block2:
    return v3
}"#;

const V4_POW2_NONNEG_FAST_IR: &str = r#"function u0:80(i64) -> i64 tail {
block0(v0: i64):
    v1 = iconst.i64 255
    v2 = band.i64 v0, v1
    v3 = iconst.i64 8
    v4 = sdiv.i64 v2, v3
    return v4
}"#;

const DUP_LOAD_IR: &str = r#"function u0:4(i64) -> i64 tail {
block0(v0: i64):
    v1 = load.i64 notrap aligned v0+8
    v2 = iadd v1, v1
    v3 = load.i64 notrap aligned v0+8
    v4 = iadd v2, v3
    return v4
}"#;

const DUP_LOAD_WITH_STORE_IR: &str = r#"function u0:5(i64) -> i64 tail {
block0(v0: i64):
    v1 = load.i64 notrap aligned v0+8
    v2 = iconst.i64 99
    store notrap aligned v2, v0+8
    v3 = load.i64 notrap aligned v0+8
    v4 = iadd v1, v3
    return v4
}"#;

const V4_TRAMPOLINE_IR: &str = r#"function u0:81(i64, i64) -> i64 tail {
block0(v0: i64, v1: i64):
    v2 = iconst.i64 0
    v3 = icmp slt v0, v2
    brif v3, block1(v0), block2(v1)

block1(v4: i64):
    v5 -> v4
    jump block3(v5)

block2(v6: i64):
    jump block3(v6)

block3(v7: i64):
    v8 = iadd v7, v7
    return v8
}"#;

const V4_SUPERBLOCK_IR: &str = r#"function u0:82(i64) -> i64 tail {
block0(v0: i64):
    jump block1(v0)

block1(v1: i64):
    v2 = load.i64 notrap aligned v1
    v3 = iconst.i64 0
    v4 = iadd v2, v3
    jump block2(v4)

block2(v5: i64):
    v6 = load.i64 notrap aligned v0
    v7 = iadd v5, v6
    return v7
}"#;

const DEAD_PRUNE_IR: &str = r#"function u0:5(i64) -> i64 tail {
block0(v0: i64):
    v1 = iconst.i64 1
    v2 = iconst.i64 2
    v3 = iadd v1, v2
    return v0

block1 cold:
    v4 = iconst.i64 9
    return v4
}"#;

#[test]
fn test_01_select_diamond_and_nested_tree_z3() {
    let cfg = cfg_with(|c| c.select = true);
    for (name, ir, min_br) in [
        ("select_diamond", SELECT_DIAMOND_IR, 1u64),
        ("nested_return_tree", NESTED_RETURN_TREE_IR, 3u64),
    ] {
        let out = rewrite_clif_function(ir, &cfg);
        assert!(has_kind(&out, "select_diamond"), "{name}: {:?}", out.rewrites_applied);
        assert!(
            out.branches_removed >= min_br,
            "{name}: branches_removed {} < {}",
            out.branches_removed,
            min_br
        );
        assert!(out.clif_ir.contains("select"), "{name}: no select emitted");
        assert_cranelift_valid(&out.clif_ir, name);
        assert!(compile_clif_x86_64_code_bytes(&out.clif_ir).unwrap() > 0);
        assert_equiv_unsat(ir, &out.clif_ir, name);
    }
}

#[test]
fn test_02_tag_prop_dominated_and_global_z3() {
    let cfg = cfg_with(|c| c.tag_prop = true);
    let out = rewrite_clif_function(DOMINATED_TAG_IR, &cfg);
    assert!(
        has_kind(&out, "dominated_tag_check"),
        "{:?}",
        out.rewrites_applied
    );
    assert_eq!(out.branches_removed, 1);
    assert_cranelift_valid(&out.clif_ir, "dominated_tag");
    assert_equiv_unsat(DOMINATED_TAG_IR, &out.clif_ir, "dominated_tag");

    let out_g = rewrite_clif_function(GLOBAL_TAG_IR, &cfg);
    assert!(
        has_kind(&out_g, "global_tag_fold"),
        "{:?}",
        out_g.rewrites_applied
    );
    assert!(out_g.clif_ir.contains("jump block3"), "{}", out_g.clif_ir);
    assert_cranelift_valid(&out_g.clif_ir, "global_tag");
    assert_equiv_unsat(GLOBAL_TAG_IR, &out_g.clif_ir, "global_tag");
}

#[test]
fn test_03_tnum_mask_icmp_branch_fold_z3() {
    let cfg = cfg_with(|c| c.tnum = true);
    let out = rewrite_clif_function(V5_TNUM_MASK_ELIM_IR, &cfg);
    assert!(
        has_kind(&out, "tnum_mask_elim"),
        "{:?}",
        out.rewrites_applied
    );
    let mask_count: u64 = out
        .rewrites_applied
        .iter()
        .map(|a| a.tnum_mask_elim)
        .sum();
    assert!(mask_count >= 2, "{mask_count} mask elims");
    assert_cranelift_valid(&out.clif_ir, "tnum_mask");
    assert_equiv_unsat(V5_TNUM_MASK_ELIM_IR, &out.clif_ir, "tnum_mask");

    let out_f = rewrite_clif_function(V5_TNUM_ICMP_FOLD_IR, &cfg);
    assert!(has_kind(&out_f, "tnum_fold"), "{:?}", out_f.rewrites_applied);
    assert!(out_f.clif_ir.contains("jump block2"), "{}", out_f.clif_ir);
    assert_cranelift_valid(&out_f.clif_ir, "tnum_icmp");
    assert_equiv_unsat(V5_TNUM_ICMP_FOLD_IR, &out_f.clif_ir, "tnum_icmp");

    let out_p = rewrite_clif_function(V5_TNUM_POW2_IR, &cfg_with(|c| {
        c.tnum = true;
        c.pow2 = true;
    }));
    assert!(
        has_kind(&out_p, "pow2_div_rem"),
        "{:?}",
        out_p.rewrites_applied
    );
    assert_cranelift_valid(&out_p.clif_ir, "tnum_pow2");
    assert_equiv_unsat(V5_TNUM_POW2_IR, &out_p.clif_ir, "tnum_pow2");
}

#[test]
fn test_04_overflow_elim_sadd_ssub_smul_and_tnum_unlock_z3() {
    let cfg = cfg_with(|c| {
        c.ovf_elim = true;
        c.tnum = true;
    });
    let out = rewrite_clif_function(OVF_DIRECT_SADD_IR, &cfg);
    assert!(
        has_kind(&out, "overflow_check_elimination"),
        "{:?}",
        out.rewrites_applied
    );
    assert!(out.clif_ir.contains("iadd"));
    assert!(!out.clif_ir.contains("sadd_overflow"));
    assert!(out.clif_ir.contains("jump block2"));
    assert_cranelift_valid(&out.clif_ir, "ovf_sadd");
    assert_equiv_unsat(OVF_DIRECT_SADD_IR, &out.clif_ir, "ovf_sadd");

    for (name, ir, repl) in [
        ("ovf_ssub", OVF_DIRECT_SSUB_IR, "isub"),
        ("ovf_smul", OVF_DIRECT_SMUL_IR, "imul"),
    ] {
        let out = rewrite_clif_function(ir, &cfg);
        assert!(
            has_kind(&out, "overflow_check_elimination"),
            "{name}: {:?}",
            out.rewrites_applied
        );
        assert!(out.clif_ir.contains(repl), "{name}: {}", out.clif_ir);
        assert_cranelift_valid(&out.clif_ir, name);
        assert_equiv_unsat(ir, &out.clif_ir, name);
    }

    let out_tn = rewrite_clif_function(V5_TNUM_OVF_IR, &cfg);
    assert!(
        has_kind(&out_tn, "overflow_check_elimination"),
        "{:?}",
        out_tn.rewrites_applied
    );
    assert_cranelift_valid(&out_tn.clif_ir, "tnum_ovf");
    assert_equiv_unsat(V5_TNUM_OVF_IR, &out_tn.clif_ir, "tnum_ovf");
}

#[test]
fn test_05_signed_pow2_exact_all_i64_and_fast_path_z3() {
    let cfg = cfg_with(|c| c.signed_pow2 = true);
    for k in [1u8, 2, 3, 8] {
        let c = 1u64 << k;
        for op in ["sdiv.i64", "srem.i64"] {
            let ir = format!(
                "function u0:100(i64) -> i64 tail {{\nblock0(v0: i64):\n    v1 = iconst.i64 {c}\n    v2 = {op} v0, v1\n    return v2\n}}"
            );
            let out = rewrite_clif_function(&ir, &cfg);
            assert!(
                has_kind(&out, "signed_pow2_div_rem"),
                "{op} k={k}: {:?}",
                out.rewrites_applied
            );
            assert!(!out.clif_ir.contains(op), "{}", out.clif_ir);
            assert_cranelift_valid(&out.clif_ir, &format!("signed_{op}_{k}"));
            assert_equiv_unsat(&ir, &out.clif_ir, &format!("signed_{op}_{k}"));
        }
    }
    let out_f = rewrite_clif_function(V4_POW2_NONNEG_FAST_IR, &cfg);
    assert!(
        has_kind(&out_f, "signed_pow2_div_rem"),
        "{:?}",
        out_f.rewrites_applied
    );
    assert!(out_f.clif_ir.contains("ushr.i64"), "{}", out_f.clif_ir);
    assert_cranelift_valid(&out_f.clif_ir, "signed_nonneg_fast");
    assert_equiv_unsat(V4_POW2_NONNEG_FAST_IR, &out_f.clif_ir, "signed_nonneg_fast");
}

#[test]
fn test_06_load_cse_and_store_barrier_z3() {
    let cfg = cfg_with(|c| c.load_cse = true);
    let out = rewrite_clif_function(DUP_LOAD_IR, &cfg);
    assert!(
        has_kind(&out, "duplicate_load_cse"),
        "{:?}",
        out.rewrites_applied
    );
    assert_eq!(out.loads_removed, 1);
    assert_eq!(out.clif_ir.matches("load.i64").count(), 1);
    assert!(out.clif_ir.contains("v4 = iadd v2, v1"), "{}", out.clif_ir);
    assert_cranelift_valid(&out.clif_ir, "load_cse");
    assert_equiv_unsat(DUP_LOAD_IR, &out.clif_ir, "load_cse");

    let out_b = rewrite_clif_function(DUP_LOAD_WITH_STORE_IR, &cfg);
    assert!(!has_kind(&out_b, "duplicate_load_cse"));
    assert_eq!(out_b.loads_removed, 0);
    assert_eq!(out_b.clif_ir.matches("load.i64").count(), 2);
    assert_equiv_unsat(DUP_LOAD_WITH_STORE_IR, &out_b.clif_ir, "load_store_barrier");
}

#[test]
fn test_07_trampoline_and_superblock_merge_z3() {
    let cfg = cfg_with(|c| c.superblock = true);
    let out = rewrite_clif_function(V4_TRAMPOLINE_IR, &cfg);
    let sb = out
        .rewrites_applied
        .iter()
        .find(|a| a.kind == "superblock_merge")
        .expect("superblock action");
    assert_eq!(sb.trampolines_threaded, 2);
    assert_eq!(sb.superblock_merges, 0);
    assert!(!out.clif_ir.contains("block1"));
    assert!(!out.clif_ir.contains("block2"));
    assert!(out.clif_ir.contains("block3(v0)"), "{}", out.clif_ir);
    assert!(out.clif_ir.contains("block3(v1)"), "{}", out.clif_ir);
    assert_cranelift_valid(&out.clif_ir, "trampoline");
    assert_equiv_unsat(V4_TRAMPOLINE_IR, &out.clif_ir, "trampoline");

    let cfg2 = cfg_with(|c| {
        c.superblock = true;
        c.load_cse = true;
        c.peephole = true;
        c.dead_prune = true;
    });
    let out2 = rewrite_clif_function(V4_SUPERBLOCK_IR, &cfg2);
    let sb2 = out2
        .rewrites_applied
        .iter()
        .find(|a| a.kind == "superblock_merge")
        .expect("superblock action");
    assert_eq!(sb2.superblock_merges, 2);
    assert!(out2.loads_removed >= 1);
    assert_eq!(out2.clif_ir.matches("load.i64").count(), 1);
    assert!(has_kind(&out2, "duplicate_load_cse"));
    assert!(has_kind(&out2, "peephole"));
    assert_cranelift_valid(&out2.clif_ir, "superblock");
    assert_equiv_unsat(V4_SUPERBLOCK_IR, &out2.clif_ir, "superblock");
}

#[test]
fn test_08_peepholes_all_rules_z3() {
    let cases: [(&str, &str); 15] = [
        (
            "iadd_zero",
            "function u0:110(i64) -> i64 tail {\nblock0(v0: i64):\n    v1 = iconst.i64 0\n    v2 = iadd v0, v1\n    return v2\n}",
        ),
        (
            "isub_zero",
            "function u0:111(i64) -> i64 tail {\nblock0(v0: i64):\n    v1 = iconst.i64 0\n    v2 = isub v0, v1\n    return v2\n}",
        ),
        (
            "imul_one",
            "function u0:112(i64) -> i64 tail {\nblock0(v0: i64):\n    v1 = iconst.i64 1\n    v2 = imul v0, v1\n    return v2\n}",
        ),
        (
            "imul_zero",
            "function u0:113(i64) -> i64 tail {\nblock0(v0: i64):\n    v1 = iconst.i64 0\n    v2 = imul v0, v1\n    return v2\n}",
        ),
        (
            "imul_pow2_to_ishl",
            "function u0:114(i64) -> i64 tail {\nblock0(v0: i64):\n    v1 = iconst.i64 8\n    v2 = imul v0, v1\n    return v2\n}",
        ),
        (
            "band_allones",
            "function u0:115(i64) -> i64 tail {\nblock0(v0: i64):\n    v1 = iconst.i64 -1\n    v2 = band v0, v1\n    return v2\n}",
        ),
        (
            "band_zero",
            "function u0:116(i64) -> i64 tail {\nblock0(v0: i64):\n    v1 = iconst.i64 0\n    v2 = band v0, v1\n    return v2\n}",
        ),
        (
            "bor_zero",
            "function u0:117(i64) -> i64 tail {\nblock0(v0: i64):\n    v1 = iconst.i64 0\n    v2 = bor v0, v1\n    return v2\n}",
        ),
        (
            "bxor_zero",
            "function u0:118(i64) -> i64 tail {\nblock0(v0: i64):\n    v1 = iconst.i64 0\n    v2 = bxor v0, v1\n    return v2\n}",
        ),
        (
            "ishl_zero",
            "function u0:119(i64) -> i64 tail {\nblock0(v0: i64):\n    v1 = iconst.i64 0\n    v2 = ishl.i64 v0, v1\n    return v2\n}",
        ),
        (
            "ushr_zero",
            "function u0:120(i64) -> i64 tail {\nblock0(v0: i64):\n    v1 = iconst.i64 0\n    v2 = ushr.i64 v0, v1\n    return v2\n}",
        ),
        (
            "sshr_zero",
            "function u0:121(i64) -> i64 tail {\nblock0(v0: i64):\n    v1 = iconst.i64 0\n    v2 = sshr.i64 v0, v1\n    return v2\n}",
        ),
        (
            "select_same_arm",
            "function u0:122(i64, i8) -> i64 tail {\nblock0(v0: i64, v1: i8):\n    v2 = select v1, v0, v0\n    return v2\n}",
        ),
        (
            "select_const_true",
            "function u0:123(i64, i64) -> i64 tail {\nblock0(v0: i64, v1: i64):\n    v2 = iconst.i8 1\n    v3 = select v2, v0, v1\n    return v3\n}",
        ),
        (
            "select_const_false",
            "function u0:124(i64, i64) -> i64 tail {\nblock0(v0: i64, v1: i64):\n    v2 = iconst.i8 0\n    v3 = select v2, v0, v1\n    return v3\n}",
        ),
    ];
    let cfg = cfg_with(|c| c.peephole = true);
    let mut seen = HashMap::new();
    for (rule, ir) in cases {
        let out = rewrite_clif_function(ir, &cfg);
        let ph = out
            .rewrites_applied
            .iter()
            .find(|a| a.kind == "peephole")
            .unwrap_or_else(|| panic!("{rule}: no peephole action"));
        let counts = ph.extra.get("rule_counts").and_then(|v| v.as_object());
        let count = counts
            .and_then(|m| m.get(rule).and_then(|v| v.as_u64()))
            .unwrap_or(0);
        assert!(count >= 1, "{rule}: rule_counts missing: {:?}", ph.extra);
        assert!(ph.peepholes >= 1);
        seen.insert(rule.to_string(), count);
        assert_cranelift_valid(&out.clif_ir, rule);
        assert_equiv_unsat(ir, &out.clif_ir, rule);
    }
    assert_eq!(seen.len(), 15);
}

#[test]
fn test_09_dead_prune_unreachable_and_dead_pure_z3() {
    let cfg = cfg_with(|c| c.dead_prune = true);
    let out = rewrite_clif_function(DEAD_PRUNE_IR, &cfg);
    assert!(
        has_kind(&out, "dead_block_prune"),
        "{:?}",
        out.rewrites_applied
    );
    assert!(
        has_kind(&out, "dead_instruction_prune"),
        "{:?}",
        out.rewrites_applied
    );
    assert!(out.clif_ir.contains("return v0"));
    assert!(!out.clif_ir.contains("block1"));
    assert!(!out.clif_ir.contains("iadd"));
    assert_cranelift_valid(&out.clif_ir, "dead_prune");
    assert_equiv_unsat(DEAD_PRUNE_IR, &out.clif_ir, "dead_prune");
}

// ---------------------------------------------------------------------------
// Offline Z3 certificates + deterministic <100 us kernel checks
// ---------------------------------------------------------------------------

static HEAVY_TEST_LOCK: Mutex<()> = Mutex::new(());

fn lock_heavy() -> std::sync::MutexGuard<'static, ()> {
    HEAVY_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner())
}

fn global_certs() -> &'static CertificateRegistry {
    static REG: OnceLock<CertificateRegistry> = OnceLock::new();
    REG.get_or_init(|| CertificateRegistry::prove_all().expect("prove all rule templates"))
}

#[test]
fn test_10_offline_certificates_proven_unsat_and_kernel_latency() {
    let _guard = lock_heavy();
    let reg = global_certs();
    let templates = RuleTemplateId::all_templates();
    assert_eq!(reg.len(), templates.len());
    assert_eq!(reg.len(), 257);
    let mut max_avg_us = 0.0f64;
    let mut total_avg_us = 0.0f64;
    for t in &templates {
        let cert = reg.get(*t).unwrap_or_else(|| panic!("missing cert {t}"));
        assert_eq!(cert.status, CertificateStatus::ProvenUnsat, "cert {t}");
        assert_eq!(cert.template, *t);
        assert_eq!(cert.smt_sha256.len(), 64);
        assert!(cert.smt_sha256.bytes().all(|b| b.is_ascii_hexdigit()));
        assert!(cert.prove_ms >= 0.0);
        let w = sample_witness(*t);
        assert!(verify_rewrite_certificate(reg, &w), "sample {t} rejected");
        // Warm and measure deterministic O(1) kernel path (no Z3).
        let iters = 64u32;
        let t0 = Instant::now();
        for _ in 0..iters {
            assert!(verify_rewrite_certificate(reg, &w));
        }
        let avg_us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;
        max_avg_us = max_avg_us.max(avg_us);
        total_avg_us += avg_us;
        assert!(avg_us < 100.0, "{t}: kernel avg {avg_us:.3}us >= 100us");
    }
    assert!(
        max_avg_us < 100.0,
        "max kernel check {max_avg_us:.3}us >= 100us"
    );
    eprintln!(
        "[cert-test] {} templates unsat; max kernel avg={:.3}us total_avg={:.3}us",
        templates.len(),
        max_avg_us,
        total_avg_us / templates.len() as f64
    );
}

#[test]
fn test_11_certificate_kernel_rejects_forged_witnesses() {
    let _guard = lock_heavy();
    let reg = global_certs();
    let reject = |w: RewriteWitness, what: &str| {
        assert!(
            !verify_rewrite_certificate(reg, &w),
            "forged witness accepted: {what}"
        );
    };
    // Empty/unverifiable registry rejects valid-looking witnesses.
    let empty = CertificateRegistry::new();
    assert!(!verify_rewrite_certificate(
        &empty,
        &sample_witness(RuleTemplateId::SignedPow2Sdiv(3))
    ));

    // Wrong template parameter/divisor/shift/range/ops.
    let mut w = sample_witness(RuleTemplateId::SignedPow2Sdiv(3));
    w.divisor = Some(16);
    reject(w, "signed sdiv wrong divisor");
    let mut w = sample_witness(RuleTemplateId::SignedPow2Srem(3));
    w.replacement_ops.push("icmp".into());
    reject(w, "signed srem extra op");
    let mut w = sample_witness(RuleTemplateId::SignedPow2Sdiv(2));
    w.range_a = Some((0, 10));
    reject(w, "signed sdiv claims nonneg template fields");

    let mut w = sample_witness(RuleTemplateId::NonNegPow2Sdiv(3));
    w.range_a = Some((-1, 10));
    reject(w, "nonneg sdiv negative precondition range");
    let mut w = sample_witness(RuleTemplateId::NonNegPow2Srem(3));
    w.range_a = None;
    reject(w, "nonneg srem missing range precondition");
    let mut w = sample_witness(RuleTemplateId::NonNegPow2Srem(3));
    w.replacement_ops = vec!["iconst".into(), "ushr".into()];
    reject(w, "nonneg srem wrong structural ops");

    let mut w = sample_witness(RuleTemplateId::OvfElimSadd);
    w.range_a = Some((i64::MAX - 5, i64::MAX));
    w.range_b = Some((10, 20));
    reject(w, "ovf sadd overflowing ranges");
    let mut w = sample_witness(RuleTemplateId::OvfElimSsub);
    w.range_a = Some((i64::MIN, i64::MIN + 2));
    w.range_b = Some((5, 10));
    reject(w, "ovf ssub overflowing ranges");
    let mut w = sample_witness(RuleTemplateId::OvfElimSmul);
    w.range_a = Some((4_000_000_000, 5_000_000_000));
    w.range_b = Some((4_000_000_000, 5_000_000_000));
    reject(w, "ovf smul overflowing ranges");

    let mut w = sample_witness(RuleTemplateId::TnumRedundantBand);
    w.mask = Some(0x2);
    w.tnum_a = Some((0, 0x3));
    reject(w, "tnum band precondition not satisfied");
    let mut w = sample_witness(RuleTemplateId::TnumDecidedIcmp);
    w.decided = Some(false);
    reject(w, "tnum icmp forged decision");
    let mut w = sample_witness(RuleTemplateId::TnumDecidedIcmp);
    w.cmp_cc = Some("ult".into());
    w.expr_a = Some(verifier::clif_certs::DomainWitness {
        bits: 64,
        value: 0,
        mask: u64::MAX,
        lo: i64::MIN,
        hi: i64::MAX,
    });
    reject(w, "tnum icmp undecided domains");

    let mut w = sample_witness(RuleTemplateId::PeepholeAddZero);
    w.const_a = Some(7);
    reject(w, "peephole add zero with nonzero constant");
    let mut w = sample_witness(RuleTemplateId::PeepholeMulPow2);
    w.shift = Some(4);
    reject(w, "peephole mul pow2 wrong shift");
    let mut w = sample_witness(RuleTemplateId::PeepholeSameArmSelect);
    w.operands[2] = "v999".into();
    reject(w, "peephole select different arms");
    let mut w = sample_witness(RuleTemplateId::IntraBlockNotrapLoadCse);
    w.flags = Some("aligned".into());
    reject(w, "load cse missing notrap flag");
    let mut w = sample_witness(RuleTemplateId::IntraBlockNotrapLoadCse);
    w.barrier_free = Some(false);
    reject(w, "load cse with memory barrier");

    // A real engine-produced witness verifies, but its tampered clone fails.
    let cfg = cfg_with(|c| c.signed_pow2 = true);
    let out = rewrite_clif_function(
        "function u0:100(i64) -> i64 tail {\nblock0(v0: i64):\n    v1 = iconst.i64 8\n    v2 = sdiv.i64 v0, v1\n    return v2\n}",
        &cfg,
    );
    assert_eq!(out.witnesses.len(), 1);
    assert!(verify_rewrite_certificate(reg, &out.witnesses[0]));
    let mut forged = out.witnesses[0].clone();
    forged.divisor = Some(4);
    reject(forged, "engine witness tampered divisor");
}

#[test]
fn test_12_certificate_cache_integrity_and_cli_verify_certs() {
    let _guard = lock_heavy();
    let base = tmp_root();
    let path = base.join(Path::new("cert_cache_test.json"));
    let reg = global_certs();
    reg.save_cache(&path).expect("save cache");
    let loaded = CertificateRegistry::build_or_load(&path).expect("load verified cache");
    assert_eq!(loaded.len(), reg.len());
    assert!(loaded
        .entries
        .values()
        .all(|c| c.status == CertificateStatus::ProvenUnsat));
    // Corrupt one entry's sha -> loader must not trust it; it re-proves cleanly.
    let mut file: Value = serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
    file["entries"][0]["smt_sha256"] = Value::String("0".repeat(64));
    std::fs::write(&path, serde_json::to_string_pretty(&file).unwrap()).unwrap();
    let rebuilt = CertificateRegistry::build_or_load(&path).expect("rebuild corrupt cache");
    assert_eq!(rebuilt.len(), reg.len());
    let check: Value = serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
    assert_ne!(check["entries"][0]["smt_sha256"], Value::String("0".repeat(64)));

    // CLI clif-opt --verify-certs on a small JSONL corpus using verified cache.
    let verifier_bin = find_release_verifier_bin();
    let in_path = base.join("cert_in.jsonl");
    let out_path = base.join("cert_out.jsonl");
    let stats_path = base.join("cert_stats.json");
    let recs = [
        ClifInputRecord {
            fn_id: serde_json::json!(1),
            name: "sdiv_pow2".into(),
            clif_hash: "h1".into(),
            clif_ir: "function u0:100(i64) -> i64 tail {\nblock0(v0: i64):\n    v1 = iconst.i64 8\n    v2 = sdiv.i64 v0, v1\n    return v2\n}".into(),
        },
        ClifInputRecord {
            fn_id: serde_json::json!(2),
            name: "tnum_mask".into(),
            clif_hash: "h2".into(),
            clif_ir: V5_TNUM_MASK_ELIM_IR.into(),
        },
        ClifInputRecord {
            fn_id: serde_json::json!(3),
            name: "load_cse".into(),
            clif_hash: "h3".into(),
            clif_ir: DUP_LOAD_IR.into(),
        },
    ];
    let mut text = String::new();
    for r in &recs {
        text.push_str(&serde_json::to_string(r).unwrap());
        text.push('\n');
    }
    std::fs::write(&in_path, text).unwrap();
    let output = Command::new(&verifier_bin)
        .args([
            "clif-opt",
            "--in",
            in_path.to_str().unwrap(),
            "--out",
            out_path.to_str().unwrap(),
            "--verify-certs",
            "--cert-cache",
            path.to_str().unwrap(),
            "--stats-out",
            stats_path.to_str().unwrap(),
            "--threads",
            "2",
        ])
        .output()
        .expect("run clif-opt --verify-certs");
    assert!(
        output.status.success(),
        "clif-opt --verify-certs failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stats: Value = serde_json::from_str(&std::fs::read_to_string(&stats_path).unwrap()).unwrap();
    let total = stats["cert_witnesses_total"].as_u64().unwrap();
    let verified = stats["cert_witnesses_verified"].as_u64().unwrap();
    assert!(total > 0);
    assert_eq!(total, verified, "all witnesses must verify");
    let out_lines: Vec<_> = std::fs::read_to_string(&out_path)
        .unwrap()
        .lines()
        .map(|l| l.to_string())
        .collect();
    assert_eq!(out_lines.len(), 3);
    for line in &out_lines {
        let v: Value = serde_json::from_str(line).unwrap();
        let ir = v["clif_ir"].as_str().unwrap();
        assert_cranelift_valid(ir, "verify_certs_cli_output");
    }
    cleanup_tmp_dir(&base);
}

// ---------------------------------------------------------------------------
// Real 6-program Milo corpus speed + parity benchmark
// ---------------------------------------------------------------------------

fn repo_data_dir() -> Option<PathBuf> {
    let local = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .join("data");
    let main = PathBuf::from("/home/joaogabriel/personal/programming/projects/ast-jepa/data");
    for base in [local, main] {
        if base.join("milo_clif_3c83887_all12").is_dir()
            || base.join("milo_clif_3c83887").is_dir()
        {
            return Some(base);
        }
    }
    None
}

fn corpus_file(data: &Path, logical: &str) -> Option<PathBuf> {
    let all12 = data.join("milo_clif_3c83887_all12");
    let old = data.join("milo_clif_3c83887");
    let all12_name = match logical {
        "chess_fast" => Some("chess_fast.jsonl"),
        "chess_clear" => Some("chess_main.jsonl"),
        "json_fast" => Some("json_fast.jsonl"),
        "inflate_fast" => Some("inflate_fast.jsonl"),
        "bzip2" => Some("bzip2_main.jsonl"),
        "sqlite" => Some("sqlite_main.jsonl"),
        _ => None,
    };
    if let Some(n) = all12_name {
        let p = all12.join(n);
        if p.exists() {
            return Some(p);
        }
    }
    let p = old.join(format!("{logical}.jsonl"));
    if p.exists() {
        Some(p)
    } else {
        None
    }
}

fn find_release_verifier_bin() -> PathBuf {
    if let Ok(p) = std::env::var("VERIFIER_BIN") {
        let pb = PathBuf::from(p);
        if pb.exists() {
            return pb;
        }
    }
    let mut candidates = Vec::new();
    if let Ok(td) = std::env::var("CARGO_TARGET_DIR") {
        candidates.push(PathBuf::from(td).join("release/verifier"));
    }
    candidates.push(PathBuf::from("/storage/cargo-target/ast-jepa/release/verifier"));
    if let Ok(exe) = std::env::current_exe() {
        let mut p = exe.parent().map(|x| x.to_path_buf());
        while let Some(dir) = p {
            candidates.push(dir.join("release/verifier"));
            candidates.push(dir.join("verifier"));
            p = dir.parent().map(|x| x.to_path_buf());
        }
    }
    candidates.push(
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .unwrap()
            .join("target/release/verifier"),
    );
    for c in &candidates {
        if c.is_file() {
            return c.clone();
        }
    }
    // Fallback for fresh checkouts where only `cargo test` has been run so far.
    let cargo = std::env::var("CARGO").unwrap_or_else(|_| "cargo".to_string());
    let built = Command::new(cargo)
        .args(["build", "--release", "--offline", "-p", "verifier", "--bin", "verifier"])
        .status();
    if matches!(built, Ok(st) if st.success()) {
        for c in &candidates {
            if c.is_file() {
                return c.clone();
            }
        }
    }
    panic!(
        "release verifier binary not found; build with CARGO_TARGET_DIR=/storage/cargo-target/ast-jepa cargo build --release -p verifier --bin verifier (searched {:?})",
        candidates
    );
}

fn tmp_root() -> PathBuf {
    let base = if Path::new("/storage/tmp").exists() {
        PathBuf::from("/storage/tmp/rust_clif_opt_test")
    } else {
        std::env::temp_dir().join("rust_clif_opt_test")
    };
    let _ = std::fs::create_dir_all(&base);
    let uniq = format!(
        "run_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    );
    let dir = base.join(uniq);
    let _ = std::fs::create_dir_all(&dir);
    dir
}

fn cleanup_tmp_dir(dir: &Path) {
    let _ = std::fs::remove_dir_all(dir);
    if let Some(parent) = dir.parent() {
        if parent.file_name().and_then(|s| s.to_str()) == Some("rust_clif_opt_test") {
            // Remove empty base directory too.
            let _ = std::fs::remove_dir(parent);
        }
    }
}

#[test]
fn test_13_real_milo_six_programs_speed_and_parity() {
    let _guard = lock_heavy();
    let data = match repo_data_dir() {
        Some(d) => d,
        None => {
            eprintln!("[SKIP] milo CLIF corpus not available");
            return;
        }
    };
    let milo_bin = PathBuf::from("/home/joaogabriel/.t3/worktrees/milo/superopt/target/release/milo");
    let programs_root = PathBuf::from("/home/joaogabriel/.t3/worktrees/milo/superopt/programs");
    if !milo_bin.exists() || !programs_root.is_dir() {
        eprintln!("[SKIP] milo binary/programs root not available");
        return;
    }
    let verifier_bin = find_release_verifier_bin();
    let base = tmp_root();
    let programs: [(&str, &str); 6] = [
        ("chess_fast", "3-chess/fast.milo"),
        ("chess_clear", "3-chess/main.milo"),
        ("json_fast", "2-json/fast.milo"),
        ("inflate_fast", "4-inflate/fast.milo"),
        ("bzip2", "6-bzip2/main.milo"),
        ("sqlite", "7-sqlite/main.milo"),
    ];
    let mut sqlite_elapsed: Option<f64> = None;
    let mut reports: Vec<(String, Value, f64, bool, bool)> = Vec::new();
    for (name, rel) in programs {
        let Some(corpus) = corpus_file(&data, name) else {
            eprintln!("[SKIP] corpus missing for {name}");
            continue;
        };
        let out_jsonl = base.join(format!("rewrites_{name}.jsonl"));
        let stats_json = base.join(format!("stats_{name}.json"));
        // Warm/measure CLI wall-clock (the sqlite measurement is the headline target).
        let t0 = Instant::now();
        let run = Command::new(&verifier_bin)
            .args([
                "clif-opt",
                "--in",
                corpus.to_str().unwrap(),
                "--out",
                out_jsonl.to_str().unwrap(),
                "--stats-out",
                stats_json.to_str().unwrap(),
            ])
            .output()
            .unwrap_or_else(|e| panic!("{name}: spawn verifier clif-opt failed: {e}"));
        let elapsed = t0.elapsed().as_secs_f64();
        assert!(
            run.status.success(),
            "{name}: verifier clif-opt failed: {}",
            String::from_utf8_lossy(&run.stderr)
        );
        let stats: Value = serde_json::from_str(
            &std::fs::read_to_string(&stats_json).unwrap_or_else(|e| panic!("{name}: {e}")),
        )
        .unwrap();
        if name == "sqlite" {
            sqlite_elapsed = Some(elapsed);
            assert!(
                elapsed < 4.0,
                "sqlite_main.jsonl rewrite took {elapsed:.3}s (target < 4.0s vs 42.7s Python)"
            );
            assert!(
                stats["branches_removed"].as_u64().unwrap() >= 30_000,
                "sqlite branches_removed too low: {}",
                stats["branches_removed"]
            );
            assert!(
                stats["signed_pow2_div_rem"].as_u64().unwrap() >= 3_500,
                "sqlite signed_pow2_div_rem too low: {}",
                stats["signed_pow2_div_rem"]
            );
            assert!(
                stats["superblock_merges"].as_u64().unwrap() >= 50_000,
                "sqlite superblock_merges too low: {}",
                stats["superblock_merges"]
            );
        }
        let records: Vec<Value> = std::fs::read_to_string(&out_jsonl)
            .unwrap()
            .lines()
            .filter(|l| !l.trim().is_empty())
            .map(|l| serde_json::from_str(l).unwrap())
            .collect();
        assert!(!records.is_empty(), "{name}: empty rewrite output");
        // Spot-validate output CLIF syntactically/structurally with Cranelift reader.
        let check_stride = if records.len() > 200 {
            records.len() / 60
        } else {
            1
        };
        for (i, r) in records.iter().enumerate() {
            if i % check_stride == 0 || i == records.len() - 1 {
                let ir = r["clif_ir"].as_str().unwrap();
                validate_clif_cranelift(ir).unwrap_or_else(|e| {
                    panic!(
                        "{name}: cranelift-reader rejected rewrite #{} ({}): {e}",
                        i, r["name"]
                    )
                });
            }
        }
        // Build baseline + rewritten Milo binaries and compare stdout with 0 warnings.
        let src = programs_root.join(rel);
        let cwd = src.parent().unwrap();
        let src_name = src.file_name().unwrap().to_str().unwrap();
        let base_bin = base.join(format!("{name}_base"));
        let opt_bin = base.join(format!("{name}_opt"));
        let b1 = Command::new(&milo_bin)
            .current_dir(cwd)
            .args(["build", src_name, "-o", base_bin.to_str().unwrap()])
            .output()
            .unwrap_or_else(|e| panic!("{name}: baseline milo build spawn failed: {e}"));
        assert_eq!(
            b1.status.code(),
            Some(0),
            "{name}: baseline build failed: {}",
            String::from_utf8_lossy(&b1.stderr)
        );
        let b2 = Command::new(&milo_bin)
            .current_dir(cwd)
            .args([
                "build",
                src_name,
                "--clif-rewrites",
                out_jsonl.to_str().unwrap(),
                "-o",
                opt_bin.to_str().unwrap(),
            ])
            .output()
            .unwrap_or_else(|e| panic!("{name}: rewritten milo build spawn failed: {e}"));
        assert_eq!(
            b2.status.code(),
            Some(0),
            "{name}: rewritten build failed: {}",
            String::from_utf8_lossy(&b2.stderr)
        );
        let warnings = String::from_utf8_lossy(&b2.stderr);
        assert!(
            warnings.trim().is_empty(),
            "{name}: Cranelift warnings with --clif-rewrites:\n{}",
            warnings
        );
        let r1 = Command::new(&base_bin)
            .current_dir(cwd)
            .output()
            .unwrap_or_else(|e| panic!("{name}: baseline run failed: {e}"));
        let r2 = Command::new(&opt_bin)
            .current_dir(cwd)
            .output()
            .unwrap_or_else(|e| panic!("{name}: rewritten run failed: {e}"));
        assert_eq!(r1.status.code(), Some(0), "{name}: baseline rc != 0");
        assert_eq!(r2.status.code(), Some(0), "{name}: rewritten rc != 0");
        assert_eq!(
            r1.stdout, r2.stdout,
            "{name}: stdout differs after --clif-rewrites!"
        );
        let stdout_match = r1.stdout == r2.stdout;
        let zero_warnings = warnings.trim().is_empty();
        eprintln!(
            "[real-parity] {name:<13} fns={} rewritten={} elapsed={elapsed:.3}s br={} ld={} signed_pow2={} superblock={} warnings=0 stdout_identical={}",
            stats["records"],
            stats["functions_rewritten"],
            stats["branches_removed"],
            stats["loads_removed"],
            stats["signed_pow2_div_rem"],
            stats["superblock_merges"],
            stdout_match,
        );
        reports.push((name.to_string(), stats, elapsed, stdout_match, zero_warnings));
    }
    assert_eq!(reports.len(), 6, "expected all 6 real Milo corpora");
    assert!(
        reports
            .iter()
            .all(|(_, _, _, stdout_match, zero_warnings)| *stdout_match && *zero_warnings),
        "all 6 programs must have 0 warnings and identical stdout"
    );
    assert!(
        sqlite_elapsed.expect("sqlite measured") < 4.0,
        "sqlite rewrite target < 4.0s missed: {sqlite_elapsed:?}"
    );
    cleanup_tmp_dir(&base);
}

#[test]
fn test_14_direct_jsonl_driver_matches_cli_semantics() {
    let base = tmp_root();
    let input = base.join("direct_in.jsonl");
    let output = base.join("direct_out.jsonl");
    let recs = [
        ClifInputRecord {
            fn_id: serde_json::json!(7),
            name: "sel".into(),
            clif_hash: "abc".into(),
            clif_ir: SELECT_DIAMOND_IR.into(),
        },
        ClifInputRecord {
            fn_id: serde_json::json!(8),
            name: "unchanged".into(),
            clif_hash: "def".into(),
            clif_ir: "function u0:9(i64) -> i64 tail {\nblock0(v0: i64):\n    return v0\n}".into(),
        },
    ];
    let mut s = String::new();
    for r in &recs {
        s.push_str(&serde_json::to_string(r).unwrap());
        s.push('\n');
    }
    std::fs::write(&input, s).unwrap();
    let cfg = ClifOptConfig::default();
    let stats = rewrite_clif_jsonl(&input, &output, &cfg, Some(2), None).unwrap();
    assert_eq!(stats.records, 2);
    assert_eq!(stats.functions_rewritten, 1);
    let lines: Vec<Value> = std::fs::read_to_string(&output)
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    assert_eq!(lines.len(), 2);
    assert_eq!(lines[0]["name"], "sel");
    assert_eq!(lines[0]["fn_id"], 7);
    assert_eq!(lines[0]["clif_hash"], "abc");
    assert!(lines[0]["rewrites_applied"].is_array());
    assert!(lines[1]["rewrites_applied"].as_array().unwrap().is_empty());
    assert_eq!(
        lines[1]["clif_ir"].as_str().unwrap(),
        recs[1].clif_ir.as_str(),
        "unchanged IR must be returned byte-identically"
    );
    assert!(stats.elapsed_ms >= 0.0);
    assert!(stats.output_bytes > 0);
    // Timeout safety assertion not needed; cleanup.
    cleanup_tmp_dir(&base);
}

#[test]
fn test_15_default_balanced_v5_config_and_all_disabled() {
    let cfg = ClifOptConfig::default();
    assert!(cfg.select && cfg.tag_prop && cfg.loop_hoist && cfg.pow2);
    assert!(cfg.load_cse && !cfg.xblock_load_cse && !cfg.licm);
    assert!(cfg.ovf_elim && cfg.dead_prune && cfg.signed_pow2);
    assert!(cfg.superblock && cfg.peephole && cfg.tnum && cfg.sbbv);
    let all_off = disabled_cfg();
    let out = rewrite_clif_function(SELECT_DIAMOND_IR, &all_off);
    assert!(out.rewrites_applied.is_empty());
    assert_eq!(out.clif_ir, SELECT_DIAMOND_IR);
    // Default BALANCED_V5 pipeline on the nested tree produces select folding.
    let out_default = rewrite_clif_function(NESTED_RETURN_TREE_IR, &cfg);
    assert!(has_kind(&out_default, "select_diamond"));
    assert_cranelift_valid(&out_default.clif_ir, "default_balanced");
}

// ---------------------------------------------------------------------------
// v5.1 parity: bounded SBBV-Lite, loop tag versioning/hoisting, huge functions
// ---------------------------------------------------------------------------

const SBBV_VERSION_IR: &str = r#"function u0:200(i64) -> i64 tail {
block0(v0: i64):
    v1 = iconst.i64 0
    v2 = icmp eq v0, v1
    brif v2, block1, block2

block1:
    v3 = iconst.i64 0
    jump block3(v3)

block2:
    v4 = iconst.i64 1
    jump block3(v4)

block3(v5: i64):
    v6 = iconst.i64 0
    v7 = icmp eq v5, v6
    brif v7, block4, block5

block4:
    v8 = iconst.i64 10
    return v8

block5:
    v9 = iconst.i64 20
    return v9
}"#;

const LOOP_TAG_HOIST_IR: &str = r#"function u0:201(i64) -> i64 tail {
block0(v0: i64):
    v1 = iconst.i64 1
    jump block1(v0, v1)

block1(v2: i64, v3: i64):
    v4 = ireduce.i32 v3
    v5 = iconst.i32 1
    v6 = icmp eq v4, v5
    brif v6, block2, block3

block2:
    v7 = iconst.i64 1
    v8 = isub.i64 v2, v7
    v9 = iconst.i64 0
    v10 = icmp eq v8, v9
    brif v10, block4, block1(v8, v3)

block3 cold:
    v11 = iconst.i64 0
    return v11

block4:
    return v8
}"#;

const LOOP_TAG_VERSION_IR: &str = r#"function u0:202(i64, i64) -> i64 tail {
block0(v0: i64, v1: i64):
    v2 = iconst.i64 1
    jump block1(v0, v2)

block1(v3: i64, v4: i64):
    v5 = ireduce.i32 v4
    v6 = iconst.i32 1
    v7 = icmp eq v5, v6
    v8 = iadd.i64 v3, v3
    brif v7, block2, block3

block2:
    v9 = iconst.i64 1
    v10 = isub.i64 v8, v9
    v11 = iconst.i64 0
    v12 = icmp eq v10, v11
    v13 = iconst.i64 1
    brif v12, block4, block1(v10, v13)

block3 cold:
    v14 = iconst.i64 0
    return v14

block4:
    return v10
}"#;

#[test]
fn test_16_sbbv_lite_and_loop_tag_hoist_versioning_z3() {
    // Bounded SBBV-Lite specializes the merge block for constant-tag preds.
    let cfg = cfg_with(|c| c.sbbv = true);
    let out = rewrite_clif_function(SBBV_VERSION_IR, &cfg);
    assert!(
        has_kind(&out, "sbbv_version"),
        "expected sbbv_version rewrite, got {:?}",
        out.rewrites_applied
    );
    assert_eq!(out.branches_removed, 1);
    assert_eq!(out.clif_ir.matches("sbbv_version").count(), 0);
    assert_cranelift_valid(&out.clif_ir, "sbbv_version");
    assert_equiv_unsat(SBBV_VERSION_IR, &out.clif_ir, "sbbv_version");

    // Legacy loop-header tag-check hoisting (single invariant tag check).
    let cfg_h = cfg_with(|c| c.loop_hoist = true);
    let out_h = rewrite_clif_function(LOOP_TAG_HOIST_IR, &cfg_h);
    assert!(
        has_kind(&out_h, "loop_tag_check_hoist") || has_kind(&out_h, "loop_tag_versioning"),
        "expected loop tag hoist/versioning, got {:?}",
        out_h.rewrites_applied
    );
    assert_cranelift_valid(&out_h.clif_ir, "loop_tag_check_hoist");
    assert_equiv_unsat(LOOP_TAG_HOIST_IR, &out_h.clif_ir, "loop_tag_check_hoist");

    // Generalized multi-param / multi-block loop tag versioning.
    let out_v = rewrite_clif_function(LOOP_TAG_VERSION_IR, &cfg_h);
    assert!(
        has_kind(&out_v, "loop_tag_versioning"),
        "expected loop_tag_versioning rewrite, got {:?}",
        out_v.rewrites_applied
    );
    assert_cranelift_valid(&out_v.clif_ir, "loop_tag_versioning");
    assert_equiv_unsat(LOOP_TAG_VERSION_IR, &out_v.clif_ir, "loop_tag_versioning");
}

#[test]
fn test_17_large_function_over_100kb_is_rewritten() {
    // Build a >100 KiB CLIF function with thousands of dead pure instructions.
    // Before v5.1 this was passed through untouched by the 50 KB skip cap.
    let nblocks = 1600usize;
    let mut ir = String::new();
    ir.push_str("function u0:300(i64) -> i64 tail {\n");
    let mut v = 1u32;
    ir.push_str("block0(v0: i64):\n");
    let mut prev_arg = "v0".to_string();
    let mut prev_block = 0usize;
    for b in 1..nblocks {
        let dead = format!("v{v}");
        v += 1;
        let next_val = format!("v{v}");
        v += 1;
        let _ = next_val;
        let lbl = format!("block{b}");
        let pv = format!("v{v}");
        v += 1;
        ir.push_str(&format!("    {} = iconst.i64 12345\n", dead));
        ir.push_str(&format!("    jump {lbl}({prev_arg})\n\n"));
        ir.push_str(&format!("{lbl}({pv}: i64):\n"));
        prev_arg = pv;
        prev_block = b;
    }
    ir.push_str(&format!("    return {prev_arg}\n}}"));
    assert!(ir.len() > 100_000, "test IR must exceed 100 KiB: {}", ir.len());
    let _ = prev_block;
    let cfg = cfg_with(|c| c.dead_prune = true);
    let out = rewrite_clif_function(&ir, &cfg);
    assert!(
        !out.rewrites_applied.is_empty(),
        "large function must not be skipped"
    );
    assert!(
        out.clif_ir.len() < ir.len() - 10_000,
        "expected dead instructions pruned on huge function: {} -> {}",
        ir.len(),
        out.clif_ir.len()
    );
    assert!(has_kind(&out, "dead_instruction_prune"));
    assert_cranelift_valid(&out.clif_ir, "large_function_rewrite");
}

#[test]
fn test_18_verify_certs_direct_nonzero_and_submicrosecond() {
    let _guard = lock_heavy();
    let reg = global_certs();
    // 32 independent signed power-of-two divisions -> 32 cert witnesses.
    let mut ir = String::from("function u0:400(i64) -> i64 tail {\nblock0(v0: i64):\n");
    let mut last = "v0".to_string();
    let mut vid = 1u32;
    for k in 0..32u32 {
        let p = 1u64 << ((k % 20) + 1);
        let c1 = format!("v{vid}");
        vid += 1;
        let c2 = format!("v{vid}");
        vid += 1;
        ir.push_str(&format!("    {c1} = iconst.i64 {p}\n"));
        ir.push_str(&format!("    {c2} = sdiv.i64 {last}, {c1}\n"));
        last = c2;
    }
    ir.push_str(&format!("    return {last}\n}}"));
    let cfg = cfg_with(|c| c.signed_pow2 = true);
    let out = rewrite_clif_function(&ir, &cfg);
    assert!(out.witnesses.len() >= 32, "witnesses: {}", out.witnesses.len());

    // Live certificate kernel verification must be O(1) (<1 us per witness).
    for w in &out.witnesses {
        assert!(verify_rewrite_certificate(reg, w));
    }
    let iters = 20;
    let t0 = Instant::now();
    for _ in 0..iters {
        for w in &out.witnesses {
            assert!(verify_rewrite_certificate(reg, w));
        }
    }
    let per_us = t0.elapsed().as_secs_f64() * 1e6 / (iters * out.witnesses.len()) as f64;
    eprintln!("[cert-test] live kernel average {per_us:.3}us over {} witnesses", out.witnesses.len());
    let limit_us = if cfg!(debug_assertions) { 10.0 } else { 1.0 };
    assert!(
        per_us < limit_us,
        "cert kernel average {per_us:.3}us >= {limit_us}us"
    );

    // Driver with registry records + verifies all eligible witnesses.
    let base = tmp_root();
    let in_path = base.join("direct_cert_in.jsonl");
    let out_path = base.join("direct_cert_out.jsonl");
    let rec = ClifInputRecord {
        fn_id: serde_json::json!(1),
        name: "pow2_many".into(),
        clif_hash: "hh".into(),
        clif_ir: ir,
    };
    std::fs::write(&in_path, format!("{}\n", serde_json::to_string(&rec).unwrap())).unwrap();
    let stats = rewrite_clif_jsonl(&in_path, &out_path, &cfg, Some(1), Some(reg)).unwrap();
    assert!(stats.cert_witnesses_total >= 32);
    assert_eq!(
        stats.cert_witnesses_verified, stats.cert_witnesses_total,
        "all eligible witnesses must verify"
    );
    cleanup_tmp_dir(&base);
}

#[test]
fn test_19_u2_preserve_all_void_call_barrier() {
    let ir = r#"function u0:500(i64) -> i64, i64 tail {
    ss0 = explicit_slot 8, align = 8
    sig1 = (i64, i64, i64, i64, i64, i64, i64) preserve_all
    fn1 = colocated u2:1 sig1

block0(v0: i64):
    v1 = stack_addr.i64 ss0
    v2 = iconst.i64 0
    store.i64 notrap aligned v2, v1
    v3 = load.i64 notrap aligned v0
    v4 = load.i64 notrap aligned v1
    v5 = iconst.i64 1
    v6 = iconst.i64 2
    v7 = iconst.i64 3
    v8 = iconst.i64 4
    v9 = iconst.i64 5
    call fn1(v5, v6, v7, v8, v9, v0, v1)
    v10 = load.i64 notrap aligned v0
    v11 = load.i64 notrap aligned v1
    v12 = iadd.i64 v3, v4
    v13 = iadd.i64 v12, v10
    v14 = iadd.i64 v13, v11
    return v14, v14
}"#;
    let cfg = cfg_with(|c| {
        c.load_cse = true;
        c.dead_prune = true;
    });
    let out = rewrite_clif_function(ir, &cfg);
    assert!(out.clif_ir.contains("u2:1 sig1"), "{}", out.clif_ir);
    assert!(
        out.clif_ir.contains("preserve_all"),
        "{}",
        out.clif_ir
    );
    assert!(out.clif_ir.contains("call fn1"), "{}", out.clif_ir);
    assert_eq!(
        out.clif_ir.matches("load.i64").count(),
        4,
        "load CSE crossed a void call barrier:\n{}",
        out.clif_ir
    );
    assert_cranelift_valid(&out.clif_ir, "u2_preserve_all_void_call");
    // Default full BALANCED_V5 pipeline must also keep the call and barriers.
    let out_default = rewrite_clif_function(ir, &ClifOptConfig::default());
    assert!(out_default.clif_ir.contains("call fn1"));
    assert_eq!(
        out_default.clif_ir.matches("load.i64").count(),
        4,
        "load CSE crossed a void call barrier (default):\n{}",
        out_default.clif_ir
    );
    assert_cranelift_valid(&out_default.clif_ir, "u2_preserve_all_void_call_default");
}

const MIXED_PER_FN_IR: &str = r#"function u0:600(i64, i64) -> i64 tail {
block0(v0: i64, v1: i64):
    v2 = iconst.i64 8
    v3 = sdiv.i64 v1, v2
    v4 = iconst.i64 0
    v5 = iadd v0, v4
    v6 = iconst.i64 1
    v7 = icmp eq v5, v6
    brif v7, block1, block2

block1:
    v8 = iconst.i64 10
    return v8

block2:
    v9 = iconst.i64 20
    return v9
}"#;

#[test]
fn test_20_per_fn_config_overrides_batch() {
    let base = tmp_root();
    let in_path = base.join("per_fn_in.jsonl");
    let out_path = base.join("per_fn_out.jsonl");
    let recs = vec![
        ClifInputRecord {
            fn_id: serde_json::json!("a"),
            name: "fn_a".into(),
            clif_hash: "hash_a".into(),
            clif_ir: MIXED_PER_FN_IR.into(),
        },
        ClifInputRecord {
            fn_id: serde_json::json!("b"),
            name: "fn_b".into(),
            clif_hash: "hash_b".into(),
            clif_ir: MIXED_PER_FN_IR.into(),
        },
        ClifInputRecord {
            fn_id: serde_json::json!("c"),
            name: "fn_c".into(),
            clif_hash: "hash_c".into(),
            clif_ir: MIXED_PER_FN_IR.into(),
        },
    ];
    let mut text = String::new();
    for r in &recs {
        text.push_str(&serde_json::to_string(r).unwrap());
        text.push('\n');
    }
    std::fs::write(&in_path, text).unwrap();

    let mut overrides: HashMap<String, ClifOptConfig> = HashMap::new();
    overrides.insert("hash_a".into(), ClifOptConfig::default());
    overrides.insert("hash_b".into(), cfg_with(|c| c.max_passes = 0));
    overrides.insert(
        "hash_c".into(),
        cfg_with(|c| {
            c.select = false;
            c.peephole = true;
            c.tnum = true;
            c.signed_pow2 = true;
        }),
    );

    let stats = rewrite_clif_jsonl_with_overrides(
        &in_path,
        &out_path,
        &ClifOptConfig::default(),
        Some(&overrides),
        Some(2),
        None,
    )
    .unwrap();
    assert_eq!(stats.records, 3);
    assert_eq!(stats.functions_rewritten, 2);

    let lines: Vec<Value> = std::fs::read_to_string(&out_path)
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    assert_eq!(lines.len(), 3);

    let kinds = |idx: usize| -> Vec<String> {
        lines[idx]["rewrites_applied"]
            .as_array()
            .unwrap()
            .iter()
            .map(|a| a["kind"].as_str().unwrap().to_string())
            .collect()
    };

    // fn A: full v5 config -> select diamond folding plus signed pow2/peephole.
    let a_kinds = kinds(0);
    assert!(a_kinds.iter().any(|k| k == "select_diamond"), "{a_kinds:?}");
    assert!(a_kinds.iter().any(|k| k == "signed_pow2_div_rem"), "{a_kinds:?}");
    assert_ne!(lines[0]["clif_ir"].as_str().unwrap(), MIXED_PER_FN_IR);

    // fn B: skip -> byte-identical IR and zero applied rewrites.
    assert!(kinds(1).is_empty(), "{:?}", kinds(1));
    assert_eq!(lines[1]["clif_ir"].as_str().unwrap(), MIXED_PER_FN_IR);
    assert_eq!(lines[1]["branches_removed"].as_u64().unwrap(), 0);

    // fn C: select=false -> no select diamond, but peephole/signed_pow2 still apply.
    let c_kinds = kinds(2);
    assert!(!c_kinds.iter().any(|k| k == "select_diamond"), "{c_kinds:?}");
    assert!(c_kinds.iter().any(|k| k == "signed_pow2_div_rem"), "{c_kinds:?}");
    assert!(c_kinds.iter().any(|k| k == "peephole"), "{c_kinds:?}");
    assert_cranelift_valid(lines[2]["clif_ir"].as_str().unwrap(), "per_fn_c");
    cleanup_tmp_dir(&base);
}
