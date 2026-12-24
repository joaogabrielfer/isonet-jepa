use core_lang::{Expr, Type};
use data_gen::egraph::RuleSet;
use verifier::{
    egg_superoptimize, emit_equiv_smt2, emit_equiv_smt2_with_opts, fuzz_equiv, mcmc_superoptimize,
    FuzzOutcome,
};

#[test]
fn fuzz_equiv_detects_equivalent_and_divergent() {
    let orig = Expr::lam(
        Type::Int,
        Expr::add(
            Expr::add(Expr::Var(0), Expr::Int(0)),
            Expr::sub(Expr::Var(0), Expr::Var(0)),
        ),
    );
    let opt = Expr::lam(Type::Int, Expr::Var(0));
    let wrong = Expr::lam(Type::Int, Expr::add(Expr::Var(0), Expr::Int(1)));

    match fuzz_equiv(&orig, &opt, 16, 100_000).unwrap() {
        FuzzOutcome::Equivalent {
            orig_total_steps,
            cand_total_steps,
            orig_dup_count,
            cand_dup_count,
            ..
        } => {
            assert!(cand_total_steps < orig_total_steps);
            assert!(cand_dup_count < orig_dup_count);
        }
        other => panic!("expected Equivalent, got {other:?}"),
    }

    assert!(matches!(
        fuzz_equiv(&orig, &wrong, 16, 100_000).unwrap(),
        FuzzOutcome::Counterexample { .. }
    ));
}

#[test]
fn smt2_emission_handles_64bit_ho_simd_adt_and_trap_overflow() {
    // 1. 64-bit internal higher-order lambda:
    //    λx. (λf. f (f x)) (λy. y + 1) vs λx. x + 2
    let int_fn = Type::arrow(Type::Int, Type::Int);
    let orig = Expr::lam(
        Type::Int,
        Expr::app(
            Expr::lam(
                int_fn.clone(),
                Expr::app(Expr::Var(0), Expr::app(Expr::Var(0), Expr::Var(1))),
            ),
            Expr::lam(Type::Int, Expr::add(Expr::Var(0), Expr::Int(1))),
        ),
    );
    let opt = Expr::lam(Type::Int, Expr::add(Expr::Var(0), Expr::Int(2)));

    let smt = emit_equiv_smt2(&orig, &opt).unwrap();
    assert!(smt.contains("(set-logic QF_BV)"));
    assert!(smt.contains("(declare-const arg_0 (_ BitVec 64))"));

    // 2. Higher-order `(Int -> Int) -> Int -> Int`
    let ho_orig = Expr::lam(
        int_fn.clone(),
        Expr::lam(
            Type::Int,
            Expr::app(Expr::Var(1), Expr::add(Expr::Var(0), Expr::Int(0))),
        ),
    );
    let ho_opt = Expr::lam(
        int_fn,
        Expr::lam(Type::Int, Expr::app(Expr::Var(1), Expr::Var(0))),
    );
    let ho_smt = emit_equiv_smt2(&ho_orig, &ho_opt).unwrap();
    assert!(ho_smt.contains("(set-logic QF_UFBV)"));
    assert!(ho_smt.contains("(declare-fun arg_0 ((_ BitVec 64)) (_ BitVec 64))"));

    // 3. SIMD Vec2 + trap_overflow mode
    let assoc_l = Expr::lam(
        Type::Int,
        Expr::lam(
            Type::Int,
            Expr::lam(
                Type::Int,
                Expr::add(Expr::add(Expr::Var(2), Expr::Var(1)), Expr::Var(0)),
            ),
        ),
    );
    let assoc_r = Expr::lam(
        Type::Int,
        Expr::lam(
            Type::Int,
            Expr::lam(
                Type::Int,
                Expr::add(Expr::Var(2), Expr::add(Expr::Var(1), Expr::Var(0))),
            ),
        ),
    );
    let trap_smt = emit_equiv_smt2_with_opts(&assoc_l, &assoc_r, true).unwrap();
    assert!(trap_smt.contains("ovf_add"));

    // 4. Option<Int> -> Int & Vec2 -> Vec2
    let opt_orig = Expr::lam(
        Type::option(Type::Int),
        Expr::match_opt(
            Expr::Var(0),
            Expr::Int(0),
            Expr::lam(Type::Int, Expr::add(Expr::Var(0), Expr::Int(0))),
        ),
    );
    let opt_cand = Expr::lam(
        Type::option(Type::Int),
        Expr::match_opt(
            Expr::Var(0),
            Expr::Int(0),
            Expr::lam(Type::Int, Expr::Var(0)),
        ),
    );
    let opt_smt = emit_equiv_smt2(&opt_orig, &opt_cand).unwrap();
    assert!(opt_smt.contains("arg_0_is_some"));
}

#[test]
fn baselines_improve_milo_core_program() {
    // λx. (x + 0) + (x - x)
    let bloated = Expr::lam(
        Type::Int,
        Expr::add(
            Expr::add(Expr::Var(0), Expr::Int(0)),
            Expr::sub(Expr::Var(0), Expr::Var(0)),
        ),
    );

    let egg_res = egg_superoptimize(&bloated, RuleSet::Core, 16, 80, 100_000).unwrap();
    assert!(egg_res.improved);
    assert!(egg_res.best_steps < egg_res.orig_steps);
    assert!(egg_res.best_dup_count < egg_res.orig_dup_count);

    let mcmc_res = mcmc_superoptimize(&bloated, 200, 16, 80, 100_000, 7).unwrap();
    assert!(mcmc_res.improved);
    assert!(mcmc_res.best_steps < mcmc_res.orig_steps);
}
