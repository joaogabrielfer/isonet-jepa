use core_lang::{check_closed, eval, Expr, Token, Type, TypeMaskDecoder, Value};
use inet_runtime::{eval_inet_metrics, lower_to_inet, reduce_with_metrics, NetValue};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

fn church_num(n: usize, elem_ty: Type) -> Expr {
    let f_ty = Type::arrow(elem_ty.clone(), elem_ty.clone());
    let mut body = Expr::Var(0);
    for _ in 0..n {
        body = Expr::app(Expr::Var(1), body);
    }
    Expr::lam(f_ty, Expr::lam(elem_ty, body))
}

fn inc_fn() -> Expr {
    Expr::lam(Type::Int, Expr::add(Expr::Var(0), Expr::Int(1)))
}

fn values_match(r: &Value, i: &NetValue) -> bool {
    match (r, i) {
        (Value::Int(a), NetValue::Int(b)) => a == b,
        (Value::Bool(a), NetValue::Bool(b)) => a == b,
        (Value::Vec2(a0, a1), NetValue::Vec2(b0, b1)) => a0 == b0 && a1 == b1,
        (Value::Pair(a0, a1), NetValue::Pair(b0, b1)) => values_match(a0, b0) && values_match(a1, b1),
        (Value::Option(None), NetValue::Option(None)) => true,
        (Value::Option(Some(a)), NetValue::Option(Some(b))) => values_match(a, b),
        (Value::Closure { .. }, NetValue::Lam) => true,
        _ => false,
    }
}

fn assert_inet_matches_eval(expr: &Expr) {
    check_closed(expr).expect("test expression must be well-typed");
    let ref_val = eval(expr, 500_000).expect("reference eval failed");
    let mut net = lower_to_inet(expr);
    let m = reduce_with_metrics(&mut net, 500_000).expect("inet reduction failed");
    assert!(
        values_match(&ref_val, &m.value),
        "value mismatch on {expr}: ref={ref_val:?}, inet={:?}",
        m.value
    );
}

#[test]
fn church_numerals_and_simd_and_adts() {
    let int_fn = Type::arrow(Type::Int, Type::Int);
    let ho_fn = Type::arrow(int_fn.clone(), int_fn.clone());

    // two (two two) inc 0 == 16
    let two_two_two = Expr::app(
        Expr::app(
            Expr::app(
                Expr::app(church_num(2, ho_fn), church_num(2, int_fn.clone())),
                church_num(2, Type::Int),
            ),
            inc_fn(),
        ),
        Expr::Int(0),
    );
    assert_inet_matches_eval(&two_two_two);
    assert_eq!(eval_inet_metrics(&two_two_two, 200_000).unwrap().value, NetValue::Int(16));

    // Higher-order Option payload: MatchOpt(Some(λx. x << 1), 0, λf. f 64) == 128
    let ho_opt = Expr::match_opt(
        Expr::some(Expr::lam(Type::Int, Expr::shl(Expr::Var(0), Expr::Int(1)))),
        Expr::Int(0),
        Expr::lam(int_fn, Expr::app(Expr::Var(0), Expr::Int(64))),
    );
    assert_inet_matches_eval(&ho_opt);
    assert_eq!(eval_inet_metrics(&ho_opt, 10_000).unwrap().value, NetValue::Int(128));

    // SIMD cost strictly beats 2x scalar Add + Mul
    let scalar_2 = Expr::vpack(
        Expr::mul(Expr::add(Expr::Int(3), Expr::Int(4)), Expr::Int(5)),
        Expr::mul(Expr::add(Expr::Int(6), Expr::Int(7)), Expr::Int(8)),
    );
    let simd_2 = Expr::vmul(
        Expr::vadd(Expr::vpack(Expr::Int(3), Expr::Int(6)), Expr::vpack(Expr::Int(4), Expr::Int(7))),
        Expr::vpack(Expr::Int(5), Expr::Int(8)),
    );
    let ms = eval_inet_metrics(&scalar_2, 10_000).unwrap();
    let mv = eval_inet_metrics(&simd_2, 10_000).unwrap();
    assert_eq!(ms.value, mv.value);
    assert!(
        mv.steps < ms.steps,
        "SIMD ({} steps) must be strictly cheaper than scalar ({} steps)",
        mv.steps,
        ms.steps
    );

    // Dup count tracks sharing cleanly
    let shared = Expr::app(
        Expr::lam(Type::Int, Expr::add(Expr::Var(0), Expr::Var(0))),
        Expr::Int(7),
    );
    let linear = Expr::shl(Expr::Int(7), Expr::Int(1));
    let m_sh = eval_inet_metrics(&shared, 10_000).unwrap();
    let m_lin = eval_inet_metrics(&linear, 10_000).unwrap();
    assert_eq!(m_sh.value, m_lin.value);
    assert!(m_sh.dup_count > m_lin.dup_count);
    assert_eq!(m_lin.dup_count, 0);
}

fn gen_biased_expr(rng: &mut StdRng, target: Type, max_depth: usize) -> Expr {
    let mut dec = TypeMaskDecoder::new(target, max_depth, 1);
    while !dec.is_done() {
        let valid = dec.valid_tokens();
        let non_lit: Vec<Token> = valid
            .iter()
            .copied()
            .filter(|t| !matches!(t, Token::Int(_) | Token::BoolFalse | Token::BoolTrue))
            .collect();
        let choice = if !non_lit.is_empty() && rng.random_bool(0.75) {
            non_lit[rng.random_range(0..non_lit.len())]
        } else {
            valid[rng.random_range(0..valid.len())]
        };
        dec.step(choice).unwrap();
    }
    dec.finish().unwrap()
}

#[test]
fn property_test_5k_milo_core_programs_exact_agreement() {
    let mut rng = StdRng::seed_from_u64(0x3110_C0DE);
    for i in 0..5_000 {
        let expr = match i % 6 {
            0 => gen_biased_expr(&mut rng, Type::Int, 4),
            1 => gen_biased_expr(&mut rng, Type::Bool, 4),
            2 => gen_biased_expr(&mut rng, Type::Vec2, 4),
            3 => gen_biased_expr(&mut rng, Type::pair(Type::Int, Type::Int), 3),
            4 => gen_biased_expr(&mut rng, Type::option(Type::Int), 3),
            _ => {
                let f = gen_biased_expr(&mut rng, Type::arrow(Type::Int, Type::Int), 4);
                Expr::app(f, Expr::Int(rng.random_range(-16..=16)))
            }
        };
        assert_inet_matches_eval(&expr);
    }
}
