use core_lang::{check_closed, detokenize_ids, Expr, Type};
use data_gen::{
    canonical_probes, generate_dataset, run_execution_profile, saturate_and_sample, write_jsonl,
    write_parquet, PipelineConfig, RuleSet,
};
use rand::rngs::StdRng;
use rand::SeedableRng;
use std::collections::HashMap;

#[test]
fn egraph_simplifies_algebraic_and_beta_eta() {
    let mut rng = StdRng::seed_from_u64(1);

    // λx:Int. (x + 0) + (x - x)  ==>  λx:Int. x
    let expr = Expr::lam(
        Type::Int,
        Expr::add(
            Expr::add(Expr::Var(0), Expr::Int(0)),
            Expr::sub(Expr::Var(0), Expr::Var(0)),
        ),
    );
    let ty = check_closed(&expr).unwrap();
    let res = saturate_and_sample(&expr, &ty, RuleSet::Core, 72, &mut rng);
    assert_eq!(res.best_expr, Expr::lam(Type::Int, Expr::Var(0)));

    // (λx:Int. x + 3) 4  ==>  7
    let beta_expr = Expr::app(
        Expr::lam(Type::Int, Expr::add(Expr::Var(0), Expr::Int(3))),
        Expr::Int(4),
    );
    let res2 = saturate_and_sample(&beta_expr, &Type::Int, RuleSet::Core, 72, &mut rng);
    assert_eq!(res2.best_expr, Expr::Int(7));

    // Extended held-out rule: λx:Int. 0 - (0 - x)  ==>  λx:Int. x
    let neg_neg = Expr::lam(
        Type::Int,
        Expr::sub(Expr::Int(0), Expr::sub(Expr::Int(0), Expr::Var(0))),
    );
    let res_ext = saturate_and_sample(&neg_neg, &ty, RuleSet::Extended, 72, &mut rng);
    assert_eq!(res_ext.best_expr, Expr::lam(Type::Int, Expr::Var(0)));
}

#[test]
fn pipeline_records_are_sound_and_leak_free() {
    let cfg = PipelineConfig {
        count: 500,
        seed: 12345,
        ..PipelineConfig::default()
    };
    let (records, stats) = generate_dataset(&cfg);
    assert_eq!(records.len(), 500);
    assert_eq!(stats.generated, 500);
    assert!(stats.improved_by_egg > 50, "expected nontrivial egg improvements");

    // Verify zero semantic leakage across splits: identical behavior_hash => identical split.
    let mut hash_to_split: HashMap<u64, String> = HashMap::new();

    for r in &records {
        if let Some(prev) = hash_to_split.get(&r.behavior_hash) {
            assert_eq!(prev, &r.split, "equivalence class leaked across splits!");
        } else {
            hash_to_split.insert(r.behavior_hash, r.split.clone());
        }

        // Detokenize and re-verify types + semantics on probes.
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
    }

    // Smoke test both exporters into a temporary dir
    let tmp = std::env::temp_dir().join("isonet_jepa_datagen_test");
    let jsonl_path = tmp.join("sample.jsonl");
    let parquet_path = tmp.join("sample.parquet");
    write_jsonl(&jsonl_path, &records).unwrap();
    write_parquet(&parquet_path, &records).unwrap();
    assert!(std::fs::metadata(&jsonl_path).unwrap().len() > 0);
    assert!(std::fs::metadata(&parquet_path).unwrap().len() > 0);
    let _ = std::fs::remove_dir_all(&tmp);
}
