use core_lang::{Expr, Type};
use data_gen::egraph::RuleSet;
use verifier::{egg_superoptimize, emit_equiv_smt2, fuzz_equiv, mcmc_superoptimize, FuzzOutcome};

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
            ..
        } => {
            assert!(cand_total_steps < orig_total_steps);
        }
        other => panic!("expected Equivalent, got {other:?}"),
    }

    assert!(matches!(
        fuzz_equiv(&orig, &wrong, 16, 100_000).unwrap(),
        FuzzOutcome::Counterexample { .. }
    ));
}

#[test]
fn smt2_emission_handles_first_order_and_higher_order_with_internal_lambdas() {
    // First-order with internal higher-order lambda:
    // λx. (λf. f (f x)) (λy. y + 1)  vs  λx. x + 2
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
    assert!(smt.contains("(declare-const arg_0 (_ BitVec 32))"));
    assert!(smt.contains("(bvadd (bvadd arg_0 #x00000001) #x00000001)"));
    assert!(smt.contains("(bvadd arg_0 #x00000002)"));

    // Higher-order signature `(Int -> Int) -> Int -> Int`:
    // λf. λx. f (x + 0)  vs  λf. λx. f x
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
    assert!(ho_smt.contains("(declare-fun arg_0 ((_ BitVec 32)) (_ BitVec 32))"));
    assert!(ho_smt.contains("(arg_0 (bvadd arg_1 #x00000000))"));
    assert!(ho_smt.contains("(arg_0 arg_1)"));
}

#[test]
fn baselines_improve_unoptimized_program() {
    // λx. (x + 0) + (x - x)
    let bloated = Expr::lam(
        Type::Int,
        Expr::add(
            Expr::add(Expr::Var(0), Expr::Int(0)),
            Expr::sub(Expr::Var(0), Expr::Var(0)),
        ),
    );

    let egg_res = egg_superoptimize(&bloated, RuleSet::Core, 16, 72, 100_000).unwrap();
    assert!(egg_res.improved);
    assert!(egg_res.best_steps < egg_res.orig_steps);

    let mcmc_res = mcmc_superoptimize(&bloated, 200, 16, 72, 100_000, 7).unwrap();
    assert!(mcmc_res.improved);
    assert!(mcmc_res.best_steps < mcmc_res.orig_steps);
}
