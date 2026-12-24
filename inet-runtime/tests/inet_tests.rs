use core_lang::{check_closed, eval, Expr, Type, TypeMaskDecoder, Value};
use inet_runtime::{eval_inet, lower_to_inet, reduce, NetValue};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

fn church_num(n: usize, elem_ty: Type) -> Expr {
    // λf:(elem_ty -> elem_ty). λx:elem_ty. f (f (... x))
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

fn assert_inet_matches_eval(expr: &Expr) {
    check_closed(expr).expect("test expression must be well-typed");
    let ref_val = eval(expr, 500_000).expect("reference eval failed");
    let mut net = lower_to_inet(expr);
    let (inet_val, _steps) = reduce(&mut net, 500_000).expect("inet reduction failed");

    match (ref_val, inet_val) {
        (Value::Int(a), NetValue::Int(b)) => {
            assert_eq!(a, b, "Int mismatch on expr: {expr}");
            assert_eq!(
                net.live_node_count(),
                1,
                "leaked nodes after Int reduction on expr: {expr} (live={})",
                net.live_node_count()
            );
        }
        (Value::Bool(a), NetValue::Bool(b)) => {
            assert_eq!(a, b, "Bool mismatch on expr: {expr}");
            assert_eq!(
                net.live_node_count(),
                1,
                "leaked nodes after Bool reduction on expr: {expr} (live={})",
                net.live_node_count()
            );
        }
        (Value::Closure { .. }, NetValue::Lam) => {}
        (r, i) => panic!("value kind mismatch on {expr}: ref={r:?}, inet={i:?}"),
    }
}

#[test]
fn church_numerals_higher_order_sharing() {
    let int_fn = Type::arrow(Type::Int, Type::Int);
    let ho_fn = Type::arrow(int_fn.clone(), int_fn.clone());

    // two inc 0 == 2
    let two_inc = Expr::app(Expr::app(church_num(2, Type::Int), inc_fn()), Expr::Int(0));
    assert_inet_matches_eval(&two_inc);
    assert_eq!(eval_inet(&two_inc, 10_000).unwrap().0, NetValue::Int(2));

    // two two inc 0 == 4 (classic higher-order self-clone sharing stress test)
    let two_two = Expr::app(
        Expr::app(
            Expr::app(church_num(2, int_fn.clone()), church_num(2, Type::Int)),
            inc_fn(),
        ),
        Expr::Int(0),
    );
    assert_inet_matches_eval(&two_two);
    assert_eq!(eval_inet(&two_two, 50_000).unwrap().0, NetValue::Int(4));

    // three two inc 0 == 8 (2^3)
    let three_two = Expr::app(
        Expr::app(
            Expr::app(church_num(3, int_fn.clone()), church_num(2, Type::Int)),
            inc_fn(),
        ),
        Expr::Int(0),
    );
    assert_inet_matches_eval(&three_two);
    assert_eq!(eval_inet(&three_two, 50_000).unwrap().0, NetValue::Int(8));

    // two three inc 0 == 9 (3^2)
    let two_three = Expr::app(
        Expr::app(
            Expr::app(church_num(2, int_fn.clone()), church_num(3, Type::Int)),
            inc_fn(),
        ),
        Expr::Int(0),
    );
    assert_inet_matches_eval(&two_three);
    assert_eq!(eval_inet(&two_three, 50_000).unwrap().0, NetValue::Int(9));

    // two (two two) inc 0 == 16 (2^(2^2))
    let two_two_two = Expr::app(
        Expr::app(
            Expr::app(
                Expr::app(church_num(2, ho_fn), church_num(2, int_fn)),
                church_num(2, Type::Int),
            ),
            inc_fn(),
        ),
        Expr::Int(0),
    );
    assert_inet_matches_eval(&two_two_two);
    assert_eq!(eval_inet(&two_two_two, 200_000).unwrap().0, NetValue::Int(16));
}

#[test]
fn captured_free_vars_and_dead_branches() {
    let int_fn = Type::arrow(Type::Int, Type::Int);

    // (λy. (λf. f 1 + f 2) (λx. x + y)) 10 == 23
    let e1 = Expr::app(
        Expr::lam(
            Type::Int,
            Expr::app(
                Expr::lam(
                    int_fn.clone(),
                    Expr::add(
                        Expr::app(Expr::Var(0), Expr::Int(1)),
                        Expr::app(Expr::Var(0), Expr::Int(2)),
                    ),
                ),
                Expr::lam(Type::Int, Expr::add(Expr::Var(0), Expr::Var(1))),
            ),
        ),
        Expr::Int(10),
    );
    assert_inet_matches_eval(&e1);

    // (λy:(Int->Int). (λf. f 1 + f 2) (λx. y x)) (λz. z + 1) == 5
    let e2 = Expr::app(
        Expr::lam(
            int_fn.clone(),
            Expr::app(
                Expr::lam(
                    int_fn.clone(),
                    Expr::add(
                        Expr::app(Expr::Var(0), Expr::Int(1)),
                        Expr::app(Expr::Var(0), Expr::Int(2)),
                    ),
                ),
                Expr::lam(Type::Int, Expr::app(Expr::Var(1), Expr::Var(0))),
            ),
        ),
        inc_fn(),
    );
    assert_inet_matches_eval(&e2);

    // (λy:(Int->Int). (λf. f (f 0)) (λx. y x)) (λz. z + 1) == 2
    let e3 = Expr::app(
        Expr::lam(
            int_fn.clone(),
            Expr::app(
                Expr::lam(
                    int_fn.clone(),
                    Expr::app(Expr::Var(0), Expr::app(Expr::Var(0), Expr::Int(0))),
                ),
                Expr::lam(Type::Int, Expr::app(Expr::Var(1), Expr::Var(0))),
            ),
        ),
        inc_fn(),
    );
    assert_inet_matches_eval(&e3);

    // (λy:(Int->Int). (λf. f 1 + f 2) (λx. (y x) + (y x))) (λz. z + 1) == 10
    let e4 = Expr::app(
        Expr::lam(
            int_fn.clone(),
            Expr::app(
                Expr::lam(
                    int_fn.clone(),
                    Expr::add(
                        Expr::app(Expr::Var(0), Expr::Int(1)),
                        Expr::app(Expr::Var(0), Expr::Int(2)),
                    ),
                ),
                Expr::lam(
                    Type::Int,
                    Expr::add(
                        Expr::app(Expr::Var(1), Expr::Var(0)),
                        Expr::app(Expr::Var(1), Expr::Var(0)),
                    ),
                ),
            ),
        ),
        inc_fn(),
    );
    assert_inet_matches_eval(&e4);

    // (λc:Bool. (λf. f 1 + f 2) (λx. if c then x else 0)) true/false
    for b in [true, false] {
        let e5 = Expr::app(
            Expr::lam(
                Type::Bool,
                Expr::app(
                    Expr::lam(
                        int_fn.clone(),
                        Expr::add(
                            Expr::app(Expr::Var(0), Expr::Int(1)),
                            Expr::app(Expr::Var(0), Expr::Int(2)),
                        ),
                    ),
                    Expr::lam(
                        Type::Int,
                        Expr::if_expr(Expr::Var(1), Expr::Var(0), Expr::Int(0)),
                    ),
                ),
            ),
            Expr::Bool(b),
        );
        assert_inet_matches_eval(&e5);
    }

    // Dead branch & unused argument erasure
    let dead = Expr::if_expr(
        Expr::Bool(true),
        Expr::Int(5),
        Expr::app(
            Expr::lam(Type::Int, Expr::add(Expr::Var(0), Expr::Var(0))),
            Expr::Int(10),
        ),
    );
    assert_inet_matches_eval(&dead);
    let (_, dead_steps) = eval_inet(&dead, 10_000).unwrap();
    let (_, opt_steps) = eval_inet(&Expr::Int(5), 10_000).unwrap();
    assert!(dead_steps > opt_steps);
    assert_eq!(opt_steps, 0);
}

fn gen_random_expr(rng: &mut StdRng, target: Type, max_depth: usize, max_type_depth: usize) -> Expr {
    let mut dec = TypeMaskDecoder::new(target, max_depth, max_type_depth);
    while !dec.is_done() {
        let valid = dec.valid_tokens();
        let choice = valid[rng.random_range(0..valid.len())];
        dec.step(choice).unwrap();
    }
    dec.finish().unwrap()
}

#[test]
fn property_test_10k_random_programs_exact_agreement() {
    let mut rng = StdRng::seed_from_u64(0x1504_E700);
    let int_fn = Type::arrow(Type::Int, Type::Int);

    for i in 0..10_000 {
        let expr = match i % 5 {
            0 => {
                let d = rng.random_range(1..=5);
                gen_random_expr(&mut rng, Type::Int, d, 1)
            }
            1 => {
                let d = rng.random_range(1..=5);
                gen_random_expr(&mut rng, Type::Bool, d, 1)
            }
            2 => {
                let d = rng.random_range(1..=4);
                let f = gen_random_expr(&mut rng, int_fn.clone(), d, 1);
                let arg = Expr::Int(rng.random_range(-16..=16));
                Expr::app(f, arg)
            }
            3 => {
                let d = rng.random_range(1..=4);
                let f = gen_random_expr(
                    &mut rng,
                    Type::arrow(Type::Int, Type::arrow(Type::Int, Type::Int)),
                    d,
                    1,
                );
                let a = Expr::Int(rng.random_range(-16..=16));
                let b = Expr::Int(rng.random_range(-16..=16));
                Expr::app(Expr::app(f, a), b)
            }
            _ => {
                let d1 = rng.random_range(1..=4);
                let ho = gen_random_expr(
                    &mut rng,
                    Type::arrow(int_fn.clone(), Type::arrow(Type::Int, Type::Int)),
                    d1,
                    1,
                );
                let d2 = rng.random_range(1..=3);
                let g = gen_random_expr(&mut rng, int_fn.clone(), d2, 0);
                let x = Expr::Int(rng.random_range(-16..=16));
                Expr::app(Expr::app(ho, g), x)
            }
        };

        assert_inet_matches_eval(&expr);
    }
}

fn gen_deep_biased_expr(
    rng: &mut StdRng,
    target: Type,
    max_depth: usize,
    max_type_depth: usize,
) -> Expr {
    use core_lang::Token;
    let mut dec = TypeMaskDecoder::new(target, max_depth, max_type_depth);
    while !dec.is_done() {
        let valid = dec.valid_tokens();
        // Split into structural/variable tokens vs literal Int/Bool tokens so we build
        // genuinely deep, heavily-shared higher-order ASTs.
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
fn property_test_5k_deep_higher_order_programs_exact_agreement() {
    let mut rng = StdRng::seed_from_u64(0xDEAD_BEEF);
    let int_fn = Type::arrow(Type::Int, Type::Int);
    let mut total_steps: usize = 0;
    let mut max_steps: usize = 0;

    for i in 0..5_000 {
        let expr = match i % 4 {
            0 => gen_deep_biased_expr(&mut rng, Type::Int, 4, 1),
            1 => gen_deep_biased_expr(&mut rng, Type::Bool, 4, 1),
            2 => {
                let f = gen_deep_biased_expr(&mut rng, int_fn.clone(), 4, 1);
                Expr::app(f, Expr::Int(rng.random_range(-16..=16)))
            }
            _ => {
                let ho = gen_deep_biased_expr(
                    &mut rng,
                    Type::arrow(int_fn.clone(), Type::arrow(Type::Int, Type::Int)),
                    4,
                    1,
                );
                let g = gen_deep_biased_expr(&mut rng, int_fn.clone(), 3, 1);
                Expr::app(Expr::app(ho, g), Expr::Int(rng.random_range(-16..=16)))
            }
        };

        assert_inet_matches_eval(&expr);
        let (_, steps) = eval_inet(&expr, 500_000).unwrap();
        total_steps += steps;
        max_steps = max_steps.max(steps);
    }

    assert!(
        total_steps > 50_000 && max_steps > 20,
        "stress test should exercise nontrivial reductions (total={total_steps}, max={max_steps})"
    );
}
