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

#[test]
fn range_conditioned_z3_and_v4_div_rem_abs_trapping() {
    use verifier::emit_equiv_smt2_with_bounds;

    // 1. `(x + 8) % 4294967296` vs `x + 8` under trap_overflow
    let wrap_u32 = Expr::lam(
        Type::Int,
        Expr::rem(Expr::add(Expr::Var(0), Expr::Int(8)), Expr::Int(4_294_967_296)),
    );
    let no_wrap = Expr::lam(Type::Int, Expr::add(Expr::Var(0), Expr::Int(8)));

    let smt_unbounded = emit_equiv_smt2_with_bounds(&wrap_u32, &no_wrap, true, None).unwrap();
    assert!(!smt_unbounded.contains("bvsge arg_0"));

    let bounds = [Some((0i64, 1_000_000i64))];
    let smt_bounded = emit_equiv_smt2_with_bounds(&wrap_u32, &no_wrap, true, Some(&bounds)).unwrap();
    assert!(smt_bounded.contains("bvsge arg_0"));
    assert!(smt_bounded.contains("bvsle arg_0"));

    // 2. Native `abs(x)` vs `if x < 0 then -x else x` emits valid SMT2 with trap_overflow
    let if_abs = Expr::lam(
        Type::Int,
        Expr::if_expr(Expr::lt(Expr::Var(0), Expr::Int(0)), Expr::neg(Expr::Var(0)), Expr::Var(0)),
    );
    let op_abs = Expr::lam(Type::Int, Expr::abs(Expr::Var(0)));
    let smt_abs = emit_equiv_smt2_with_bounds(&if_abs, &op_abs, true, None).unwrap();
    assert!(smt_abs.contains("#x8000000000000000"));

    // 3. `div` trapping query emits bvsdiv + div-by-zero & INT64_MIN/-1 trap guard
    let div_expr = Expr::lam(Type::Int, Expr::lam(Type::Int, Expr::div(Expr::Var(1), Expr::Var(0))));
    let smt_div = emit_equiv_smt2_with_bounds(&div_expr, &div_expr, true, None).unwrap();
    assert!(smt_div.contains("bvsdiv"));
    assert!(smt_div.contains("#xffffffffffffffff"));
}

#[test]
fn cranelift_cost_oracle_matches_real_x86_behavior() {
    use verifier::compile_clif_cost;

    // 1. Cranelift 0.139 lowers `x % 4 == 0` without srem/idiv; it must NOT look 14x worse than `x & 3 == 0`!
    let rem4 = Expr::lam(
        Type::Int,
        Expr::eq(Expr::rem(Expr::Var(0), Expr::Int(4)), Expr::Int(0)),
    );
    let and3 = Expr::lam(
        Type::Int,
        Expr::eq(Expr::bit_and(Expr::Var(0), Expr::Int(3)), Expr::Int(0)),
    );
    let c_rem4 = compile_clif_cost(&rem4, true).unwrap();
    let c_and3 = compile_clif_cost(&and3, true).unwrap();
    assert!(
        c_rem4.clif_cycles <= 8,
        "Cranelift should optimize const rem4 without 14-cycle srem, got {c_rem4:?}"
    );
    assert!(c_and3.clif_cycles <= c_rem4.clif_cycles);

    // 2. Real win: `word.ctz64` branchy floor-mod -> `x & 0xFFFFFFFF` MUST drop cycles & branches sharply!
    let ctz_orig = Expr::lam(
        Type::Int,
        Expr::app(
            Expr::lam(
                Type::Int,
                Expr::if_expr(
                    Expr::lt(Expr::Var(0), Expr::Int(0)),
                    Expr::add(Expr::Var(0), Expr::Int(4_294_967_296)),
                    Expr::Var(0),
                ),
            ),
            Expr::rem(Expr::Var(0), Expr::Int(4_294_967_296)),
        ),
    );
    let ctz_opt = Expr::lam(Type::Int, Expr::bit_and(Expr::Var(0), Expr::Int(4_294_967_295)));
    let c_ctz0 = compile_clif_cost(&ctz_orig, true).unwrap();
    let c_ctz1 = compile_clif_cost(&ctz_opt, true).unwrap();
    assert!(
        c_ctz1.clif_cycles < c_ctz0.clif_cycles && c_ctz1.clif_branches < c_ctz0.clif_branches,
        "ctz64 opt should strictly reduce Cranelift cycles and branches: {c_ctz0:?} -> {c_ctz1:?}"
    );

    // 3. Heap cell allocation (`Pair`) must cost >= 20 cycles + clif_cells == 1!
    let pair_expr = Expr::lam(
        Type::Int,
        Expr::fst(Expr::pair(Expr::Var(0), Expr::Int(1))),
    );
    let id_expr = Expr::lam(Type::Int, Expr::Var(0));
    let c_pair = compile_clif_cost(&pair_expr, true).unwrap();
    let c_id = compile_clif_cost(&id_expr, true).unwrap();
    assert_eq!(c_pair.clif_cells, 1);
    assert_eq!(c_id.clif_cells, 0);
    assert!(c_pair.clif_cycles >= 20 && c_id.clif_cycles == 0);
}
