//! Realistic hand-written Milo functions (`MiloFn`) for end-to-end `milo-bridge`
//! round-trip testing and `isonet-jepa v3` vs `egg` real-code benchmarking.

use crate::milo_ir::{
    MiloBinOp, MiloBranch, MiloExpr, MiloFn, MiloParam, MiloPat, MiloStmt, MiloUnaryOp, CTOR_NONE,
    CTOR_SOME,
};
use core_lang::Type;

fn p(slot: u16, name: &str, ty: Type) -> MiloParam {
    MiloParam {
        slot,
        name: name.to_string(),
        ty,
    }
}

fn bin(op: MiloBinOp, l: MiloExpr, r: MiloExpr) -> MiloExpr {
    MiloExpr::Binary {
        op,
        lhs: Box::new(l),
        rhs: Box::new(r),
    }
}

fn un(op: MiloUnaryOp, e: MiloExpr) -> MiloExpr {
    MiloExpr::Unary {
        op,
        expr: Box::new(e),
    }
}

fn if_e(c: MiloExpr, t: MiloExpr, e: MiloExpr) -> MiloExpr {
    MiloExpr::If {
        cond: Box::new(c),
        then_branch: Box::new(t),
        else_branch: Box::new(e),
    }
}

/// Curated suite of realistic pure Milo functions representing idioms from real programs:
/// Option/Pair deforestation, let-binding chains, redundant guards, constant-pool lifting,
/// strength reduction, and opaque helper-call preservation.
pub fn sample_milo_kernels() -> Vec<MiloFn> {
    vec![
        // 1. Option map + unwrap_or deforestation:
        //    let opt = Some(x + 0); case opt of None => 0 | Some(v) => (v + 1) - 1
        MiloFn {
            name: "option_deforest_identity".into(),
            is_pure: true,
            params: vec![p(0, "x", Type::Int)],
            ret_ty: Type::Int,
            body: MiloExpr::Block {
                stmts: vec![MiloStmt::StoreLocal {
                    slot: 1,
                    value: MiloExpr::MakeCtor {
                        ctor_id: CTOR_SOME,
                        args: vec![bin(MiloBinOp::Add, MiloExpr::Local(0), MiloExpr::Int(0))],
                        none_inner_ty: None,
                    },
                }],
                result: Box::new(MiloExpr::Case {
                    scrutinee: Box::new(MiloExpr::Local(1)),
                    branches: vec![
                        MiloBranch {
                            pat: MiloPat::Ctor {
                                ctor_id: CTOR_NONE,
                                args: vec![],
                            },
                            body: MiloExpr::Int(0),
                        },
                        MiloBranch {
                            pat: MiloPat::Ctor {
                                ctor_id: CTOR_SOME,
                                args: vec![MiloPat::Bind(2)],
                            },
                            body: bin(
                                MiloBinOp::Sub,
                                bin(MiloBinOp::Add, MiloExpr::Local(2), MiloExpr::Int(1)),
                                MiloExpr::Int(1),
                            ),
                        },
                    ],
                }),
            },
        },
        // 2. Pair swap + project deforestation (zero allocation after superopt):
        //    let p1 = (x, y); let p2 = (p1.1, p1.0); p2.1 + (p2.0 - p2.0)
        MiloFn {
            name: "pair_swap_deforest".into(),
            is_pure: true,
            params: vec![p(0, "x", Type::Int), p(1, "y", Type::Int)],
            ret_ty: Type::Int,
            body: MiloExpr::Block {
                stmts: vec![
                    MiloStmt::StoreLocal {
                        slot: 2,
                        value: MiloExpr::Tuple(vec![MiloExpr::Local(0), MiloExpr::Local(1)]),
                    },
                    MiloStmt::StoreLocal {
                        slot: 3,
                        value: MiloExpr::Tuple(vec![
                            MiloExpr::TupleGet {
                                tuple: Box::new(MiloExpr::Local(2)),
                                index: 1,
                            },
                            MiloExpr::TupleGet {
                                tuple: Box::new(MiloExpr::Local(2)),
                                index: 0,
                            },
                        ]),
                    },
                ],
                result: Box::new(bin(
                    MiloBinOp::Add,
                    MiloExpr::TupleGet {
                        tuple: Box::new(MiloExpr::Local(3)),
                        index: 1,
                    },
                    bin(
                        MiloBinOp::Sub,
                        MiloExpr::TupleGet {
                            tuple: Box::new(MiloExpr::Local(3)),
                            index: 0,
                        },
                        MiloExpr::TupleGet {
                            tuple: Box::new(MiloExpr::Local(3)),
                            index: 0,
                        },
                    ),
                )),
            },
        },
        // 3. Large out-of-vocab constant lifting (e.g. `1_000_000` hash/scale constant):
        //    let big = 1_000_000; if (x == x) then (x + big) - 0 else big
        MiloFn {
            name: "large_const_lifted_guard".into(),
            is_pure: true,
            params: vec![p(0, "x", Type::Int)],
            ret_ty: Type::Int,
            body: MiloExpr::Block {
                stmts: vec![MiloStmt::StoreLocal {
                    slot: 1,
                    value: MiloExpr::Int(1_000_000),
                }],
                result: Box::new(if_e(
                    bin(MiloBinOp::Eq, MiloExpr::Local(0), MiloExpr::Local(0)),
                    bin(
                        MiloBinOp::Sub,
                        bin(MiloBinOp::Add, MiloExpr::Local(0), MiloExpr::Local(1)),
                        MiloExpr::Int(0),
                    ),
                    MiloExpr::Local(1),
                )),
            },
        },
        // 4. Redundant dead-branch guard + double negation:
        //    if !(a < b) then (if (b <= a) then --a else b) else (a + 0)
        MiloFn {
            name: "redundant_guard_double_neg".into(),
            is_pure: true,
            params: vec![p(0, "a", Type::Int), p(1, "b", Type::Int)],
            ret_ty: Type::Int,
            body: if_e(
                un(
                    MiloUnaryOp::Not,
                    bin(MiloBinOp::Lt, MiloExpr::Local(0), MiloExpr::Local(1)),
                ),
                if_e(
                    bin(MiloBinOp::Le, MiloExpr::Local(1), MiloExpr::Local(0)),
                    un(MiloUnaryOp::Neg, un(MiloUnaryOp::Neg, MiloExpr::Local(0))),
                    MiloExpr::Local(1),
                ),
                bin(MiloBinOp::Add, MiloExpr::Local(0), MiloExpr::Int(0)),
            ),
        },
        // 5. Strength reduction candidate (CraneliftNative: `x * 8 + y * 0 -> x << 3`):
        MiloFn {
            name: "scale_by_8_dead_mul".into(),
            is_pure: true,
            params: vec![p(0, "x", Type::Int), p(1, "y", Type::Int)],
            ret_ty: Type::Int,
            body: bin(
                MiloBinOp::Add,
                bin(MiloBinOp::Mul, MiloExpr::Local(0), MiloExpr::Int(8)),
                bin(MiloBinOp::Mul, MiloExpr::Local(1), MiloExpr::Int(0)),
            ),
        },
        // 6. Nested Option fallback pipeline:
        //    case opt of None => (if false then 99 else fallback + 0) | Some(v) => fst((v * 1, fallback))
        MiloFn {
            name: "option_unwrap_or_pipeline".into(),
            is_pure: true,
            params: vec![
                p(0, "opt", Type::option(Type::Int)),
                p(1, "fallback", Type::Int),
            ],
            ret_ty: Type::Int,
            body: MiloExpr::Case {
                scrutinee: Box::new(MiloExpr::Local(0)),
                branches: vec![
                    MiloBranch {
                        pat: MiloPat::Ctor {
                            ctor_id: CTOR_NONE,
                            args: vec![],
                        },
                        body: if_e(
                            MiloExpr::Bool(false),
                            MiloExpr::Int(99),
                            bin(MiloBinOp::Add, MiloExpr::Local(1), MiloExpr::Int(0)),
                        ),
                    },
                    MiloBranch {
                        pat: MiloPat::Ctor {
                            ctor_id: CTOR_SOME,
                            args: vec![MiloPat::Bind(2)],
                        },
                        body: MiloExpr::TupleGet {
                            tuple: Box::new(MiloExpr::Tuple(vec![
                                bin(MiloBinOp::Mul, MiloExpr::Local(2), MiloExpr::Int(1)),
                                MiloExpr::Local(1),
                            ])),
                            index: 0,
                        },
                    },
                ],
            },
        },
        // 7. Opaque recursive helper call preservation (`QF_UFBV` uninterpreted function!):
        //    let r = helper(x + 0); if (true) then r + (y - y) else helper(y)
        MiloFn {
            name: "opaque_helper_call_simplify".into(),
            is_pure: true,
            params: vec![p(0, "x", Type::Int), p(1, "y", Type::Int)],
            ret_ty: Type::Int,
            body: MiloExpr::Block {
                stmts: vec![MiloStmt::StoreLocal {
                    slot: 2,
                    value: MiloExpr::OpaqueCall {
                        callee: "fib".into(),
                        arg: Box::new(bin(MiloBinOp::Add, MiloExpr::Local(0), MiloExpr::Int(0))),
                        ret_ty: Type::Int,
                    },
                }],
                result: Box::new(if_e(
                    MiloExpr::Bool(true),
                    bin(
                        MiloBinOp::Add,
                        MiloExpr::Local(2),
                        bin(MiloBinOp::Sub, MiloExpr::Local(1), MiloExpr::Local(1)),
                    ),
                    MiloExpr::OpaqueCall {
                        callee: "fib".into(),
                        arg: Box::new(MiloExpr::Local(1)),
                        ret_ty: Type::Int,
                    },
                )),
            },
        },
        // 8. Non-associative trapping overflow canary:
        //    ((a + b) + c)  — MUST NOT be rewritten to (a + (b + c)) under `--trap-overflow`!
        MiloFn {
            name: "trap_overflow_assoc_canary".into(),
            is_pure: true,
            params: vec![
                p(0, "a", Type::Int),
                p(1, "b", Type::Int),
                p(2, "c", Type::Int),
            ],
            ret_ty: Type::Int,
            body: bin(
                MiloBinOp::Add,
                bin(MiloBinOp::Add, MiloExpr::Local(0), MiloExpr::Local(1)),
                MiloExpr::Local(2),
            ),
        },
        // 9. Multi-step clamp + redundant branch elimination:
        //    let lo = 0; let hi = 255;
        //    let clamped = if x < lo then lo else if x > hi then hi else x;
        //    if (clamped == clamped) then clamped + 0 else 0
        MiloFn {
            name: "clamp_u8_with_dead_check".into(),
            is_pure: true,
            params: vec![p(0, "x", Type::Int)],
            ret_ty: Type::Int,
            body: MiloExpr::Block {
                stmts: vec![
                    MiloStmt::StoreLocal {
                        slot: 1,
                        value: MiloExpr::Int(0),
                    },
                    MiloStmt::StoreLocal {
                        slot: 2,
                        value: MiloExpr::Int(255),
                    },
                    MiloStmt::StoreLocal {
                        slot: 3,
                        value: if_e(
                            bin(MiloBinOp::Lt, MiloExpr::Local(0), MiloExpr::Local(1)),
                            MiloExpr::Local(1),
                            if_e(
                                bin(MiloBinOp::Gt, MiloExpr::Local(0), MiloExpr::Local(2)),
                                MiloExpr::Local(2),
                                MiloExpr::Local(0),
                            ),
                        ),
                    },
                ],
                result: Box::new(if_e(
                    bin(MiloBinOp::Eq, MiloExpr::Local(3), MiloExpr::Local(3)),
                    bin(MiloBinOp::Add, MiloExpr::Local(3), MiloExpr::Int(0)),
                    MiloExpr::Int(0),
                )),
            },
        },
        // 10. Deep nested Pair + Option + let chain (mimicking real functional compiler pass code):
        MiloFn {
            name: "nested_adt_compiler_pass".into(),
            is_pure: true,
            params: vec![p(0, "x", Type::Int), p(1, "flag", Type::Bool)],
            ret_ty: Type::Int,
            body: MiloExpr::Block {
                stmts: vec![
                    MiloStmt::StoreLocal {
                        slot: 2,
                        value: MiloExpr::Tuple(vec![
                            MiloExpr::MakeCtor {
                                ctor_id: CTOR_SOME,
                                args: vec![bin(MiloBinOp::Add, MiloExpr::Local(0), MiloExpr::Int(4))],
                                none_inner_ty: None,
                            },
                            MiloExpr::Local(1),
                        ]),
                    },
                    MiloStmt::StoreLocal {
                        slot: 3,
                        value: MiloExpr::Case {
                            scrutinee: Box::new(MiloExpr::TupleGet {
                                tuple: Box::new(MiloExpr::Local(2)),
                                index: 0,
                            }),
                            branches: vec![
                                MiloBranch {
                                    pat: MiloPat::Ctor {
                                        ctor_id: CTOR_NONE,
                                        args: vec![],
                                    },
                                    body: MiloExpr::Int(0),
                                },
                                MiloBranch {
                                    pat: MiloPat::Ctor {
                                        ctor_id: CTOR_SOME,
                                        args: vec![MiloPat::Bind(4)],
                                    },
                                    body: bin(MiloBinOp::Sub, MiloExpr::Local(4), MiloExpr::Int(4)),
                                },
                            ],
                        },
                    },
                ],
                result: Box::new(if_e(
                    MiloExpr::TupleGet {
                        tuple: Box::new(MiloExpr::Local(2)),
                        index: 1,
                    },
                    bin(MiloBinOp::Add, MiloExpr::Local(3), MiloExpr::Int(1)),
                    bin(MiloBinOp::Add, MiloExpr::Local(3), MiloExpr::Int(0)),
                )),
            },
        },
    ]
}
