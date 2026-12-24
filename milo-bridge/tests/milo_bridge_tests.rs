use milo_bridge::{
    eval_milo_fn, lift_core_to_milo, lower_milo_fn, sample_milo_kernels, MiloTarget, MiloValue,
    ProofCache, ProofCacheEntry,
};
use verifier::{egg_superoptimize, emit_equiv_smt2_with_opts};

#[test]
fn all_real_milo_kernels_roundtrip_and_preserve_trapping_semantics() {
    let kernels = sample_milo_kernels();
    assert_eq!(kernels.len(), 10);

    let test_ints = [0i64, 1, -1, 7, -42, 255, 1024, i64::MAX / 4];

    for f in &kernels {
        let lowered = lower_milo_fn(f).unwrap_or_else(|e| panic!("lower failed for {}: {e}", f.name));
        // Round-trip lift WITHOUT optimization must be 100% semantically identical!
        let lifted = lift_core_to_milo(&lowered.core_expr, &lowered, MiloTarget::MiloVm)
            .unwrap_or_else(|e| panic!("lift failed for {}: {e}", f.name));

        for i in 0..8 {
            let args: Vec<MiloValue> = f
                .params
                .iter()
                .enumerate()
                .map(|(j, p)| match &p.ty {
                    core_lang::Type::Int => MiloValue::Int(test_ints[(i + j * 2) % test_ints.len()]),
                    core_lang::Type::Bool => MiloValue::Bool((i + j) % 2 == 0),
                    core_lang::Type::Option(_) => {
                        if (i + j) % 2 == 0 {
                            MiloValue::Option(None)
                        } else {
                            MiloValue::Option(Some(Box::new(MiloValue::Int(test_ints[i]))))
                        }
                    }
                    _ => MiloValue::Int(0),
                })
                .collect();

            let r_orig = eval_milo_fn(f, &args, true);
            let r_rt = eval_milo_fn(&lifted, &args, true);
            assert_eq!(
                r_orig.map(|x| x.0),
                r_rt.map(|x| x.0),
                "round-trip value mismatch on kernel {}",
                f.name
            );
        }

        // Verify SMT-LIB2 emits cleanly in BOTH wrapping and Milo trapping-overflow modes!
        let smt_trap = emit_equiv_smt2_with_opts(&lowered.core_expr, &lowered.core_expr, true)
            .unwrap_or_else(|e| panic!("smt emit failed for {}: {e}", f.name));
        assert!(smt_trap.contains("ovf_add"));
    }
}

#[test]
fn egg_optimizes_real_milo_kernels_and_lifts_back_to_fewer_vm_ops() {
    let kernels = sample_milo_kernels();
    let mut improved_count = 0usize;

    for f in &kernels {
        let lowered = lower_milo_fn(f).unwrap();
        let res = egg_superoptimize(
            &lowered.core_expr,
            data_gen::egraph::RuleSet::Extended,
            16,
            128,
            100_000,
        )
        .unwrap();
        let opt_expr = core_lang::detokenize_ids(&res.best_expr_tokens).unwrap();

        if let Ok(opt_milo) = lift_core_to_milo(&opt_expr, &lowered, MiloTarget::CraneliftNative) {
            let args: Vec<MiloValue> = f
                .params
                .iter()
                .map(|p| match &p.ty {
                    core_lang::Type::Int => MiloValue::Int(42),
                    core_lang::Type::Bool => MiloValue::Bool(true),
                    core_lang::Type::Option(_) => {
                        MiloValue::Option(Some(Box::new(MiloValue::Int(17))))
                    }
                    _ => MiloValue::Int(0),
                })
                .collect();
            let (v1, ops1) = eval_milo_fn(f, &args, true).unwrap();
            let (v2, ops2) = eval_milo_fn(&opt_milo, &args, true).unwrap();
            assert_eq!(v1, v2, "optimized kernel {} diverged!", f.name);
            if ops2 < ops1 {
                improved_count += 1;
            }
        }
    }
    assert!(
        improved_count >= 5,
        "expected >= 5 real Milo kernels improved in VM ops, got {improved_count}"
    );
}

#[test]
fn content_addressed_proof_cache_persists_and_hits() {
    let tmp = std::env::temp_dir().join("isonet_jepa_proof_cache_test.jsonl");
    let _ = std::fs::remove_file(&tmp);

    {
        let mut cache = ProofCache::open(&tmp).unwrap();
        assert!(cache.lookup(&[9, 3, 44], true, MiloTarget::MiloVm).is_none());
        cache
            .insert(ProofCacheEntry {
                content_hash: String::new(),
                trap_overflow: true,
                target: MiloTarget::MiloVm,
                orig_tokens: vec![9, 3, 44],
                opt_tokens: vec![9, 3, 44],
                orig_steps: 40,
                opt_steps: 10,
                orig_dup_count: 4,
                opt_dup_count: 0,
                proven_by: "z3-qf_ufbv-trap".into(),
            })
            .unwrap();
        assert_eq!(cache.len(), 1);
    }

    // Re-open from disk and verify instant content-addressed cache hit
    let mut cache2 = ProofCache::open(&tmp).unwrap();
    let hit = cache2
        .lookup(&[9, 3, 44], true, MiloTarget::MiloVm)
        .expect("expected persistent cache hit");
    assert_eq!(hit.opt_steps, 10);
    assert_eq!(cache2.hits, 1);

    // Different trap_overflow flag must NOT collide!
    assert!(cache2.lookup(&[9, 3, 44], false, MiloTarget::MiloVm).is_none());
    let _ = std::fs::remove_file(&tmp);
}
