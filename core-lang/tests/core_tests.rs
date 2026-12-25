use core_lang::{
    check_closed, detokenize, detokenize_ids, eval, tokenize, tokenize_ids, Expr, Token, Type,
    TypeMaskDecoder, Value, VOCAB_SIZE,
};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

#[test]
fn vocab_roundtrip_all_defined_ids() {
    let mut defined = 0;
    for id in 0..VOCAB_SIZE as u8 {
        if let Some(tok) = Token::from_id(id) {
            assert_eq!(tok.to_id(), id);
            defined += 1;
        }
    }
    assert_eq!(defined, 128);
    assert!(Token::from_id(VOCAB_SIZE as u8).is_none());
}

#[test]
fn milo_core_simd_and_adt_roundtrip() {
    // λx:Int. λy:Int. vext0(vadd(vpack(x, y), vsplat(1)))
    let simd_fn = Expr::lam(
        Type::Int,
        Expr::lam(
            Type::Int,
            Expr::vext0(Expr::vadd(
                Expr::vpack(Expr::Var(1), Expr::Var(0)),
                Expr::vsplat(Expr::Int(1)),
            )),
        ),
    );
    let ty = check_closed(&simd_fn).unwrap();
    assert_eq!(ty, Type::arrow(Type::Int, Type::arrow(Type::Int, Type::Int)));
    let ids = tokenize_ids(&simd_fn, &[]).unwrap();
    assert_eq!(detokenize_ids(&ids).unwrap(), simd_fn);

    let call = Expr::app(Expr::app(simd_fn, Expr::Int(100)), Expr::Int(255));
    assert_eq!(eval(&call, 1000).unwrap(), Value::Int(101));

    // MatchOpt(Some(64), 0, λx:Int. x << 1) == 128
    let opt_expr = Expr::match_opt(
        Expr::some(Expr::Int(64)),
        Expr::Int(0),
        Expr::lam(Type::Int, Expr::shl(Expr::Var(0), Expr::Int(1))),
    );
    assert_eq!(check_closed(&opt_expr).unwrap(), Type::Int);
    assert_eq!(eval(&opt_expr, 1000).unwrap(), Value::Int(128));
    let toks = tokenize(&opt_expr, &[]).unwrap();
    assert_eq!(detokenize(&toks).unwrap(), opt_expr);
}

#[test]
fn random_milo_core_type_masked_decoding_is_100_percent_sound() {
    let mut rng = StdRng::seed_from_u64(0x5EED_C0DE);
    let target_types = vec![
        Type::Int,
        Type::Bool,
        Type::Vec2,
        Type::pair(Type::Int, Type::Int),
        Type::option(Type::Int),
        Type::arrow(Type::Int, Type::Int),
        Type::arrow(Type::Int, Type::arrow(Type::Int, Type::Int)),
        Type::arrow(Type::Vec2, Type::arrow(Type::Vec2, Type::Vec2)),
        Type::arrow(Type::pair(Type::Int, Type::Int), Type::Int),
        Type::arrow(Type::option(Type::Int), Type::Int),
        Type::arrow(
            Type::arrow(Type::Int, Type::Int),
            Type::arrow(Type::Int, Type::Int),
        ),
    ];

    for i in 0..3_000 {
        let target = target_types[i % target_types.len()].clone();
        let max_depth = rng.random_range(0..=4);
        let max_type_depth = rng.random_range(0..=1);

        let mut dec = TypeMaskDecoder::new(target.clone(), max_depth, max_type_depth);
        let mut steps = 0;
        while !dec.is_done() {
            let valid = dec.valid_tokens();
            assert!(!valid.is_empty(), "dead-end mask at iter {i} for {target}");
            let choice = valid[rng.random_range(0..valid.len())];
            dec.step(choice).unwrap();
            steps += 1;
            assert!(steps < 600, "decoder failed to terminate");
        }

        assert!(dec.valid_mask()[Token::Eos.to_id() as usize]);
        let expr = dec.finish().expect("masked decoding must always succeed");
        assert!(expr.is_closed());
        assert_eq!(check_closed(&expr).unwrap(), target);

        let toks = tokenize(&expr, &[]).unwrap();
        assert_eq!(detokenize(&toks).unwrap(), expr);

        let mut replay = TypeMaskDecoder::new(target, max_depth, max_type_depth);
        for tok in toks {
            replay.step(tok).unwrap();
        }
        assert!(replay.is_done());
        assert_eq!(replay.finish().unwrap(), expr);
    }
}
