use core_lang::{check_closed, detokenize_ids, Expr, Type};
use data_gen::{
    canonical_probes, generate_dataset, run_execution_profile, saturate_and_sample, write_jsonl,
    write_parquet, PipelineConfig, RuleSet,
};
use rand::rngs::StdRng;
use rand::SeedableRng;
use std::collections::HashMap;

#[test]
fn egraph_simplifies_milo_core_algebraic_adt_and_simd() {
    let mut rng = StdRng::seed_from_u64(1);

    // 1. λx:Int. (x + 0) + (x - x) ==> λx:Int. x
    let expr = Expr::lam(
        Type::Int,
        Expr::add(
            Expr::add(Expr::Var(0), Expr::Int(0)),
            Expr::sub(Expr::Var(0), Expr::Var(0)),
        ),
    );
    let ty = check_closed(&expr).unwrap();
    let res = saturate_and_sample(&expr, &ty, RuleSet::Core, 80, &mut rng);
    assert_eq!(res.best_expr, Expr::lam(Type::Int, Expr::Var(0)));

    // 2. Strength reduction: λx:Int. x * 8 ==> λx:Int. x << 3
    let mul8 = Expr::lam(Type::Int, Expr::mul(Expr::Var(0), Expr::Int(8)));
    let res_sr = saturate_and_sample(&mul8, &ty, RuleSet::Extended, 80, &mut rng);
    assert_eq!(
        res_sr.best_expr,
        Expr::lam(Type::Int, Expr::shl(Expr::Var(0), Expr::Int(3)))
    );

    // 3. Pair deforestation: λx:Int. λy:Int. fst (pair (x + 1) y) ==> λx. λy. x + 1
    let pair_ty = Type::arrow(Type::Int, Type::arrow(Type::Int, Type::Int));
    let deforest = Expr::lam(
        Type::Int,
        Expr::lam(
            Type::Int,
            Expr::fst(Expr::pair(Expr::add(Expr::Var(1), Expr::Int(1)), Expr::Var(0))),
        ),
    );
    let res_pair = saturate_and_sample(&deforest, &pair_ty, RuleSet::Core, 80, &mut rng);
    assert_eq!(
        res_pair.best_expr,
        Expr::lam(
            Type::Int,
            Expr::lam(Type::Int, Expr::add(Expr::Var(1), Expr::Int(1)))
        )
    );

    // 4. Scalar -> SIMD SLP vectorization:
    //    λu:Vec2. λv:Vec2. vpack (vext0 u + vext0 v) (vext1 u + vext1 v) ==> λu. λv. vadd u v
    let vec_ty = Type::arrow(Type::Vec2, Type::arrow(Type::Vec2, Type::Vec2));
    let scalar_2lane = Expr::lam(
        Type::Vec2,
        Expr::lam(
            Type::Vec2,
            Expr::vpack(
                Expr::add(Expr::vext0(Expr::Var(1)), Expr::vext0(Expr::Var(0))),
                Expr::add(Expr::vext1(Expr::Var(1)), Expr::vext1(Expr::Var(0))),
            ),
        ),
    );
    let res_simd = saturate_and_sample(&scalar_2lane, &vec_ty, RuleSet::Extended, 80, &mut rng);
    assert!(
        res_simd.best_expr.uses_simd(),
        "expected SIMD expression, got {}",
        res_simd.best_expr
    );
    assert_eq!(
        res_simd.best_expr,
        Expr::lam(
            Type::Vec2,
            Expr::lam(Type::Vec2, Expr::vadd(Expr::Var(1), Expr::Var(0)))
        )
    );
}

#[test]
fn pipeline_records_are_sound_and_leak_free() {
    let cfg = PipelineConfig {
        count: 400,
        seed: 12345,
        rule_set: RuleSet::Extended,
        boost_proposals: 0,
        ..PipelineConfig::default()
    };
    let (records, stats) = generate_dataset(&cfg);
    assert_eq!(records.len(), 400);
    assert_eq!(stats.generated, 400);
    assert!(stats.improved_by_egg > 40, "expected nontrivial egg improvements");

    let mut hash_to_split: HashMap<u64, String> = HashMap::new();

    for r in &records {
        if let Some(prev) = hash_to_split.get(&r.behavior_hash) {
            assert_eq!(prev, &r.split, "equivalence class leaked across splits!");
        } else {
            hash_to_split.insert(r.behavior_hash, r.split.clone());
        }

        let anchor = detokenize_ids(&r.anchor_tokens).unwrap();
        let equiv = detokenize_ids(&r.equiv_tokens).unwrap();
        let best = detokenize_ids(&r.best_tokens).unwrap();
        let neg = detokenize_ids(&r.neg_tokens).unwrap();

        assert_ne!(anchor, equiv, "A_eq must be syntactically distinct from A");
        assert_ne!(anchor, neg, "A_neg must be syntactically distinct from A");

        let ty = check_closed(&anchor).unwrap();
        assert_eq!(check_closed(&equiv).unwrap(), ty);
        assert_eq!(check_closed(&best).unwrap(), ty);
        assert_eq!(check_closed(&neg).unwrap(), ty);

        let probes = canonical_probes(&ty, cfg.probes_per_expr);
        let p_a = run_execution_profile(&anchor, &probes, cfg.fuel).unwrap();
        let p_eq = run_execution_profile(&equiv, &probes, cfg.fuel).unwrap();
        let p_best = run_execution_profile(&best, &probes, cfg.fuel).unwrap();
        let p_neg = run_execution_profile(&neg, &probes, cfg.fuel).unwrap();

        assert_eq!(p_a.outputs(), p_eq.outputs(), "A_eq diverged from A!");
        assert_eq!(p_a.outputs(), p_best.outputs(), "best_eq diverged from A!");
        assert_ne!(
            p_a.outputs(),
            p_neg.outputs(),
            "hard negative did not diverge from A!"
        );
        assert!(r.best_trace_steps <= r.anchor_trace_steps);
        assert_eq!(r.trace_outputs_lo.len(), r.trace_outputs_hi.len());
    }

    let tmp = std::env::temp_dir().join("isonet_jepa_datagen_v3_test");
    let jsonl_path = tmp.join("sample.jsonl");
    let parquet_path = tmp.join("sample.parquet");
    write_jsonl(&jsonl_path, &records).unwrap();
    write_parquet(&parquet_path, &records).unwrap();
    assert!(std::fs::metadata(&jsonl_path).unwrap().len() > 0);
    assert!(std::fs::metadata(&parquet_path).unwrap().len() > 0);
    let _ = std::fs::remove_dir_all(&tmp);
}
