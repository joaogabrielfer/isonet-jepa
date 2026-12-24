use core_lang::{
    check_closed, detokenize, detokenize_ids, eval, tokenize, tokenize_ids, Expr, Token, Type,
    TypeMaskDecoder, Value, VOCAB_SIZE,
};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

#[test]
fn vocab_roundtrip_all_ids() {
    for id in 0..VOCAB_SIZE as u8 {
        let tok = Token::from_id(id).expect("valid token id");
        assert_eq!(tok.to_id(), id);
    }
    assert!(Token::from_id(VOCAB_SIZE as u8).is_none());
}

#[test]
fn spec_example_tokenization() {
    // λx:Int. λy:Int. x + y
    let expr = Expr::lam(
        Type::Int,
        Expr::lam(Type::Int, Expr::add(Expr::Var(1), Expr::Var(0))),
    );
    let ty = check_closed(&expr).unwrap();
    assert_eq!(ty, Type::arrow(Type::Int, Type::arrow(Type::Int, Type::Int)));

    let toks = tokenize(&expr, &[]).unwrap();
    assert_eq!(
        toks,
        vec![
            Token::Lam,
            Token::TInt,
            Token::Lam,
            Token::TInt,
            Token::Add,
            Token::Var(1),
            Token::Var(0),
        ]
    );

    assert_eq!(detokenize(&toks).unwrap(), expr);
    let ids = tokenize_ids(&expr, &[]).unwrap();
    assert_eq!(detokenize_ids(&ids).unwrap(), expr);
}

#[test]
fn type_checker_rejects_invalid_programs() {
    assert!(check_closed(&Expr::Var(0)).is_err());
    assert!(check_closed(&Expr::add(Expr::Int(1), Expr::Bool(true))).is_err());
    assert!(check_closed(&Expr::if_expr(Expr::Int(1), Expr::Int(2), Expr::Int(3))).is_err());
    assert!(check_closed(&Expr::if_expr(
        Expr::Bool(true),
        Expr::Int(1),
        Expr::Bool(false)
    ))
    .is_err());
    assert!(check_closed(&Expr::app(Expr::Int(1), Expr::Int(2))).is_err());
    assert!(check_closed(&Expr::app(
        Expr::lam(Type::Int, Expr::Var(0)),
        Expr::Bool(true)
    ))
    .is_err());
}

#[test]
fn reference_eval_basics() {
    let add_fn = Expr::lam(
        Type::Int,
        Expr::lam(Type::Int, Expr::add(Expr::Var(1), Expr::Var(0))),
    );
    let call = Expr::app(Expr::app(add_fn, Expr::Int(7)), Expr::Int(-3));
    assert_eq!(eval(&call, 1000).unwrap(), Value::Int(4));
}

#[test]
fn random_type_masked_decoding_is_100_percent_sound() {
    let mut rng = StdRng::seed_from_u64(0x5EED_C0DE);
    let target_types = vec![
        Type::Int,
        Type::Bool,
        Type::arrow(Type::Int, Type::Int),
        Type::arrow(Type::Int, Type::Bool),
        Type::arrow(Type::Int, Type::arrow(Type::Int, Type::Int)),
        Type::arrow(
            Type::arrow(Type::Int, Type::Int),
            Type::arrow(Type::Int, Type::Int),
        ),
        Type::arrow(
            Type::arrow(Type::Int, Type::Bool),
            Type::arrow(Type::Int, Type::arrow(Type::Int, Type::Int)),
        ),
    ];

    for i in 0..5_000 {
        let target = target_types[i % target_types.len()].clone();
        let max_depth = rng.random_range(0..=5);
        let max_type_depth = rng.random_range(0..=2);

        let mut dec = TypeMaskDecoder::new(target.clone(), max_depth, max_type_depth);
        let mut steps = 0;
        while !dec.is_done() {
            let valid = dec.valid_tokens();
            assert!(
                !valid.is_empty(),
                "dead-end mask encountered at iteration {i} for type {target}"
            );
            let choice = valid[rng.random_range(0..valid.len())];
            dec.step(choice).unwrap();
            steps += 1;
            assert!(steps < 500, "decoder failed to terminate");
        }

        // EOS must be valid once done.
        assert!(dec.valid_mask()[Token::Eos.to_id() as usize]);
        let expr = dec.finish().expect("masked decoding must always succeed");
        assert!(expr.is_closed());
        assert_eq!(check_closed(&expr).unwrap(), target);

        // Canonical tokenization round-trip.
        let toks = tokenize(&expr, &[]).unwrap();
        assert_eq!(detokenize(&toks).unwrap(), expr);

        // Replaying canonical tokens through a fresh decoder with matching budgets must succeed.
        let mut replay = TypeMaskDecoder::new(target, max_depth, max_type_depth);
        for tok in toks {
            replay.step(tok).unwrap();
        }
        assert!(replay.is_done());
        assert_eq!(replay.finish().unwrap(), expr);
    }
}
