//! Bidirectional, type-preserving translator between `milo-ir` (`MiloFn`) and
//! `Milo-Core v3` (`core_lang::Expr`), with automatic constant-pool and opaque-call lifting.

use crate::milo_ir::{
    MiloBinOp, MiloBranch, MiloExpr, MiloFn, MiloParam, MiloPat, MiloStmt, MiloUnaryOp, CTOR_NONE,
    CTOR_SOME,
};
use core_lang::{ast::int_literal_index, check_closed, tokenize_ids, tokens::tokenize_type, Expr, Token, Type};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use thiserror::Error;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum MiloTarget {
    /// Emits only ops natively supported by today's `milo-vm` (desugars `Min`/`Max`, rejects raw bitwise/SIMD).
    MiloVm,
    /// Preserves bitwise, shift, min/max, and Vec2 ops for Cranelift native codegen.
    CraneliftNative,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum LiftedArg {
    /// Original Milo function parameter slot.
    Param { slot: u16, name: String, ty: Type },
    /// Out-of-vocab 64-bit integer constant lifted into an outer parameter (e.g. `1_000_000`).
    ConstInt(i64),
    /// Opaque pure unary helper function lifted as an uninterpreted `Int -> ret_ty` parameter.
    OpaqueFn { callee: String, ret_ty: Type },
}

impl LiftedArg {
    pub fn core_type(&self) -> Type {
        match self {
            LiftedArg::Param { ty, .. } => ty.clone(),
            LiftedArg::ConstInt(_) => Type::Int,
            LiftedArg::OpaqueFn { ret_ty, .. } => Type::arrow(Type::Int, ret_ty.clone()),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LoweredMilo {
    pub fn_name: String,
    pub original_params: Vec<MiloParam>,
    pub ret_ty: Type,
    /// Outer lambda parameters in outermost-to-innermost order (params + lifted constants + opaque fns).
    pub lifted_args: Vec<LiftedArg>,
    pub core_expr: Expr,
    pub core_type: Type,
    pub core_tokens: Vec<u8>,
    pub type_tokens: Vec<u8>,
}

#[derive(Debug, Error)]
pub enum TranslateError {
    #[error("function '{0}' is not marked pure (awaiting Milo M5 purity pass)")]
    ImpureFunction(String),
    #[error("unbound local slot {0}")]
    UnboundLocal(u16),
    #[error("unsupported Milo IR construct: {0}")]
    Unsupported(&'static str),
    #[error("cannot lift Milo-Core expression to target {target:?}: {reason}")]
    LiftUnsupported { target: MiloTarget, reason: &'static str },
    #[error("core-lang type error: {0}")]
    CoreType(#[from] core_lang::TypeError),
    #[error("core-lang tokenize error: {0}")]
    CoreTokenize(#[from] core_lang::TokenizeError),
}

struct LowerCtx {
    /// Stack of `(Option<milo_slot>, core_type)` from outermost to innermost De Bruijn scope.
    env: Vec<(Option<u16>, Type)>,
    lifted_consts: HashMap<i64, usize>,
    lifted_opaques: HashMap<(String, Type), usize>,
    lifted_args: Vec<LiftedArg>,
}

impl LowerCtx {
    fn new(params: &[MiloParam]) -> Self {
        let mut lifted_args = Vec::new();
        let mut env = Vec::new();
        for p in params {
            lifted_args.push(LiftedArg::Param {
                slot: p.slot,
                name: p.name.clone(),
                ty: p.ty.clone(),
            });
            env.push((Some(p.slot), p.ty.clone()));
        }
        Self {
            env,
            lifted_consts: HashMap::new(),
            lifted_opaques: HashMap::new(),
            lifted_args,
        }
    }

    fn lookup_slot(&self, slot: u16) -> Option<(u8, Type)> {
        for (rev_idx, (s, ty)) in self.env.iter().rev().enumerate() {
            if *s == Some(slot) {
                return Some((rev_idx as u8, ty.clone()));
            }
        }
        None
    }

    fn precollect_lifts(&mut self, expr: &MiloExpr) {
        match expr {
            MiloExpr::Int(n) => {
                if int_literal_index(*n).is_none() && !self.lifted_consts.contains_key(n) {
                    let idx = self.lifted_args.len();
                    self.lifted_args.push(LiftedArg::ConstInt(*n));
                    self.env.push((None, Type::Int));
                    self.lifted_consts.insert(*n, idx);
                }
            }
            MiloExpr::OpaqueCall { callee, arg, ret_ty } => {
                let key = (callee.clone(), ret_ty.clone());
                if !self.lifted_opaques.contains_key(&key) {
                    let idx = self.lifted_args.len();
                    self.lifted_args.push(LiftedArg::OpaqueFn {
                        callee: callee.clone(),
                        ret_ty: ret_ty.clone(),
                    });
                    self.env
                        .push((None, Type::arrow(Type::Int, ret_ty.clone())));
                    self.lifted_opaques.insert(key, idx);
                }
                self.precollect_lifts(arg);
            }
            MiloExpr::Bool(_) | MiloExpr::Local(_) => {}
            MiloExpr::Unary { expr, .. } | MiloExpr::TupleGet { tuple: expr, .. } => {
                self.precollect_lifts(expr);
            }
            MiloExpr::Binary { lhs, rhs, .. } => {
                self.precollect_lifts(lhs);
                self.precollect_lifts(rhs);
            }
            MiloExpr::If {
                cond,
                then_branch,
                else_branch,
            } => {
                self.precollect_lifts(cond);
                self.precollect_lifts(then_branch);
                self.precollect_lifts(else_branch);
            }
            MiloExpr::Tuple(xs) | MiloExpr::MakeCtor { args: xs, .. } => {
                for x in xs {
                    self.precollect_lifts(x);
                }
            }
            MiloExpr::Case {
                scrutinee,
                branches,
            } => {
                self.precollect_lifts(scrutinee);
                for b in branches {
                    self.precollect_lifts(&b.body);
                }
            }
            MiloExpr::Block { stmts, result } => {
                for MiloStmt::StoreLocal { value, .. } in stmts {
                    self.precollect_lifts(value);
                }
                self.precollect_lifts(result);
            }
        }
    }

    fn db_index_for_outer_arg(&self, outer_idx: usize) -> u8 {
        (self.env.len() - 1 - outer_idx) as u8
    }

    fn lower_expr(&mut self, expr: &MiloExpr) -> Result<(Expr, Type), TranslateError> {
        match expr {
            MiloExpr::Int(n) => {
                if int_literal_index(*n).is_some() {
                    Ok((Expr::Int(*n), Type::Int))
                } else {
                    let outer_idx = self.lifted_consts[n];
                    Ok((Expr::Var(self.db_index_for_outer_arg(outer_idx)), Type::Int))
                }
            }
            MiloExpr::Bool(b) => Ok((Expr::Bool(*b), Type::Bool)),
            MiloExpr::Local(slot) => {
                let (idx, ty) = self
                    .lookup_slot(*slot)
                    .ok_or(TranslateError::UnboundLocal(*slot))?;
                Ok((Expr::Var(idx), ty))
            }
            MiloExpr::Unary { op, expr } => {
                let (e, _) = self.lower_expr(expr)?;
                match op {
                    MiloUnaryOp::Neg => Ok((Expr::neg(e), Type::Int)),
                    MiloUnaryOp::Not => Ok((Expr::not_expr(e), Type::Bool)),
                    MiloUnaryOp::Abs => Ok((Expr::abs(e), Type::Int)),
                }
            }
            MiloExpr::Binary { op, lhs, rhs } => {
                let (l, _) = self.lower_expr(lhs)?;
                let (r, _) = self.lower_expr(rhs)?;
                let (e, ty) = match op {
                    MiloBinOp::Add => (Expr::add(l, r), Type::Int),
                    MiloBinOp::Sub => (Expr::sub(l, r), Type::Int),
                    MiloBinOp::Mul => (Expr::mul(l, r), Type::Int),
                    MiloBinOp::Div => (Expr::div(l, r), Type::Int),
                    MiloBinOp::Rem => (Expr::rem(l, r), Type::Int),
                    MiloBinOp::Eq => (Expr::eq(l, r), Type::Bool),
                    MiloBinOp::Ne => (Expr::ne(l, r), Type::Bool),
                    MiloBinOp::Lt => (Expr::lt(l, r), Type::Bool),
                    MiloBinOp::Le => (Expr::le(l, r), Type::Bool),
                    MiloBinOp::Gt => (Expr::lt(r, l), Type::Bool),
                    MiloBinOp::Ge => (Expr::le(r, l), Type::Bool),
                    MiloBinOp::BitAnd => (Expr::bit_and(l, r), Type::Int),
                    MiloBinOp::BitOr => (Expr::bit_or(l, r), Type::Int),
                    MiloBinOp::BitXor => (Expr::bit_xor(l, r), Type::Int),
                    MiloBinOp::Shl => (Expr::shl(l, r), Type::Int),
                    MiloBinOp::Shr => (Expr::shr(l, r), Type::Int),
                    MiloBinOp::Min => (Expr::min_expr(l, r), Type::Int),
                    MiloBinOp::Max => (Expr::max_expr(l, r), Type::Int),
                };
                Ok((e, ty))
            }
            MiloExpr::If {
                cond,
                then_branch,
                else_branch,
            } => {
                let (c, _) = self.lower_expr(cond)?;
                let (t, ty) = self.lower_expr(then_branch)?;
                let (e, _) = self.lower_expr(else_branch)?;
                Ok((Expr::if_expr(c, t, e), ty))
            }
            MiloExpr::Tuple(xs) => {
                if xs.len() < 2 {
                    return Err(TranslateError::Unsupported("tuple must have arity >= 2"));
                }
                // Right-nested Pair representation supports arbitrary N-tuples & multi-field records!
                let (mut acc_e, mut acc_t) = self.lower_expr(xs.last().unwrap())?;
                for x in xs[..xs.len() - 1].iter().rev() {
                    let (xe, xt) = self.lower_expr(x)?;
                    acc_e = Expr::pair(xe, acc_e);
                    acc_t = Type::pair(xt, acc_t);
                }
                Ok((acc_e, acc_t))
            }
            MiloExpr::TupleGet { tuple, index } => {
                let (mut cur_e, mut cur_ty) = self.lower_expr(tuple)?;
                let mut rem = *index;
                while rem > 0 {
                    let Type::Pair(_, tb) = cur_ty else {
                        return Err(TranslateError::Unsupported("TupleGet index out of bounds"));
                    };
                    if rem == 1 && !matches!(*tb, Type::Pair(_, _)) {
                        return Ok((Expr::snd(cur_e), *tb));
                    }
                    cur_e = Expr::snd(cur_e);
                    cur_ty = *tb;
                    rem -= 1;
                }
                match cur_ty {
                    Type::Pair(ta, _) => Ok((Expr::fst(cur_e), *ta)),
                    other => Ok((cur_e, other)),
                }
            }
            MiloExpr::MakeCtor {
                ctor_id,
                args,
                none_inner_ty,
            } => match (*ctor_id, args.as_slice()) {
                (CTOR_NONE, []) => {
                    let inner = none_inner_ty.clone().unwrap_or(Type::Int);
                    Ok((Expr::none(inner.clone()), Type::option(inner)))
                }
                (CTOR_SOME, [x]) => {
                    let (vx, tx) = self.lower_expr(x)?;
                    Ok((Expr::some(vx), Type::option(tx)))
                }
                _ => Err(TranslateError::Unsupported("only Option Some/None ctors supported")),
            },
            MiloExpr::Case {
                scrutinee,
                branches,
            } => {
                let (sc, sc_ty) = self.lower_expr(scrutinee)?;
                let Type::Option(inner_ty) = sc_ty else {
                    return Err(TranslateError::Unsupported("Case on non-Option scrutinee"));
                };
                let mut none_br: Option<&MiloExpr> = None;
                let mut some_br: Option<(Option<u16>, &MiloExpr)> = None;
                for br in branches {
                    match &br.pat {
                        MiloPat::Ctor { ctor_id, args }
                            if *ctor_id == CTOR_NONE && args.is_empty() =>
                        {
                            none_br = Some(&br.body);
                        }
                        MiloPat::Ctor { ctor_id, args }
                            if *ctor_id == CTOR_SOME && args.len() == 1 =>
                        {
                            let slot = match &args[0] {
                                MiloPat::Bind(s) => Some(*s),
                                MiloPat::Wild => None,
                                _ => {
                                    return Err(TranslateError::Unsupported(
                                        "nested pattern inside Some",
                                    ))
                                }
                            };
                            some_br = Some((slot, &br.body));
                        }
                        MiloPat::Wild => {
                            if none_br.is_none() {
                                none_br = Some(&br.body);
                            }
                            if some_br.is_none() {
                                some_br = Some((None, &br.body));
                            }
                        }
                        _ => return Err(TranslateError::Unsupported("unsupported Case pattern")),
                    }
                }
                let (Some(nb), Some((some_slot, sb))) = (none_br, some_br) else {
                    return Err(TranslateError::Unsupported("incomplete Option Case"));
                };
                let (nb_core, ret_ty) = self.lower_expr(nb)?;
                self.env.push((some_slot, (*inner_ty).clone()));
                let (sb_core, _) = self.lower_expr(sb)?;
                self.env.pop();
                let some_fn = Expr::lam(*inner_ty, sb_core);
                Ok((Expr::match_opt(sc, nb_core, some_fn), ret_ty))
            }
            MiloExpr::Block { stmts, result } => self.lower_block(stmts, result),
            MiloExpr::OpaqueCall { callee, arg, ret_ty } => {
                let (a_core, _) = self.lower_expr(arg)?;
                let outer_idx = self.lifted_opaques[&(callee.clone(), ret_ty.clone())];
                let fn_var = Expr::Var(self.db_index_for_outer_arg(outer_idx));
                Ok((Expr::app(fn_var, a_core), ret_ty.clone()))
            }
        }
    }

    fn lower_block(
        &mut self,
        stmts: &[MiloStmt],
        result: &MiloExpr,
    ) -> Result<(Expr, Type), TranslateError> {
        let Some((first, rest)) = stmts.split_first() else {
            return self.lower_expr(result);
        };
        let MiloStmt::StoreLocal { slot, value } = first;
        let (val_core, val_ty) = self.lower_expr(value)?;
        self.env.push((Some(*slot), val_ty.clone()));
        let (body_core, ret_ty) = self.lower_block(rest, result)?;
        self.env.pop();
        Ok((Expr::app(Expr::lam(val_ty, body_core), val_core), ret_ty))
    }
}

/// Lower a pure `MiloFn` into a closed, type-checked `Milo-Core v3` expression + prefix tokens.
pub fn lower_milo_fn(f: &MiloFn) -> Result<LoweredMilo, TranslateError> {
    if !f.is_pure {
        return Err(TranslateError::ImpureFunction(f.name.clone()));
    }
    let mut ctx = LowerCtx::new(&f.params);
    ctx.precollect_lifts(&f.body);
    let (mut core_expr, _body_ty) = ctx.lower_expr(&f.body)?;

    // Wrap outer lambdas from innermost lifted arg out to first parameter
    for arg in ctx.lifted_args.iter().rev() {
        core_expr = Expr::lam(arg.core_type(), core_expr);
    }

    let core_type = check_closed(&core_expr)?;
    let core_tokens = tokenize_ids(&core_expr, &[])?;
    let mut t_toks = Vec::new();
    tokenize_type(&core_type, &mut t_toks);
    let type_tokens = t_toks.into_iter().map(Token::to_id).collect();

    Ok(LoweredMilo {
        fn_name: f.name.clone(),
        original_params: f.params.clone(),
        ret_ty: f.ret_ty.clone(),
        lifted_args: ctx.lifted_args,
        core_expr,
        core_type,
        core_tokens,
        type_tokens,
    })
}

enum LiftBinding {
    LocalSlot(u16),
    ConstInt(i64),
    OpaqueFn { callee: String, ret_ty: Type },
}

struct LiftCtx {
    env: Vec<LiftBinding>,
    next_slot: u16,
    target: MiloTarget,
}

impl LiftCtx {
    fn alloc_slot(&mut self) -> u16 {
        let s = self.next_slot;
        self.next_slot += 1;
        s
    }

    fn lift_expr(&mut self, expr: &Expr) -> Result<MiloExpr, TranslateError> {
        match expr {
            Expr::Var(idx) => {
                let pos = self
                    .env
                    .len()
                    .checked_sub(1 + (*idx as usize))
                    .ok_or(TranslateError::Unsupported("unbound De Bruijn var during lift"))?;
                match &self.env[pos] {
                    LiftBinding::LocalSlot(s) => Ok(MiloExpr::Local(*s)),
                    LiftBinding::ConstInt(n) => Ok(MiloExpr::Int(*n)),
                    LiftBinding::OpaqueFn { .. } => Err(TranslateError::LiftUnsupported {
                        target: self.target,
                        reason: "bare unapplied opaque function value",
                    }),
                }
            }
            Expr::Int(n) => Ok(MiloExpr::Int(*n)),
            Expr::Bool(b) => Ok(MiloExpr::Bool(*b)),
            Expr::Neg(a) => Ok(MiloExpr::Unary {
                op: MiloUnaryOp::Neg,
                expr: Box::new(self.lift_expr(a)?),
            }),
            Expr::Abs(a) => {
                let la = self.lift_expr(a)?;
                if self.target == MiloTarget::CraneliftNative {
                    Ok(MiloExpr::Unary {
                        op: MiloUnaryOp::Abs,
                        expr: Box::new(la),
                    })
                } else {
                    let s0 = self.alloc_slot();
                    Ok(MiloExpr::Block {
                        stmts: vec![MiloStmt::StoreLocal { slot: s0, value: la }],
                        result: Box::new(MiloExpr::If {
                            cond: Box::new(MiloExpr::Binary {
                                op: MiloBinOp::Lt,
                                lhs: Box::new(MiloExpr::Local(s0)),
                                rhs: Box::new(MiloExpr::Int(0)),
                            }),
                            then_branch: Box::new(MiloExpr::Unary {
                                op: MiloUnaryOp::Neg,
                                expr: Box::new(MiloExpr::Local(s0)),
                            }),
                            else_branch: Box::new(MiloExpr::Local(s0)),
                        }),
                    })
                }
            }
            Expr::Not(a) => Ok(MiloExpr::Unary {
                op: MiloUnaryOp::Not,
                expr: Box::new(self.lift_expr(a)?),
            }),
            Expr::Add(a, b) => self.bin(MiloBinOp::Add, a, b),
            Expr::Sub(a, b) => self.bin(MiloBinOp::Sub, a, b),
            Expr::Mul(a, b) => self.bin(MiloBinOp::Mul, a, b),
            Expr::Div(a, b) => self.bin(MiloBinOp::Div, a, b),
            Expr::Rem(a, b) => self.bin(MiloBinOp::Rem, a, b),
            Expr::Eq(a, b) => self.bin(MiloBinOp::Eq, a, b),
            Expr::Ne(a, b) => self.bin(MiloBinOp::Ne, a, b),
            Expr::Lt(a, b) => self.bin(MiloBinOp::Lt, a, b),
            Expr::Le(a, b) => self.bin(MiloBinOp::Le, a, b),
            Expr::BitAnd(a, b) => self.native_bin(MiloBinOp::BitAnd, a, b),
            Expr::BitOr(a, b) => self.native_bin(MiloBinOp::BitOr, a, b),
            Expr::BitXor(a, b) => self.native_bin(MiloBinOp::BitXor, a, b),
            Expr::Shl(a, b) => self.native_bin(MiloBinOp::Shl, a, b),
            Expr::Shr(a, b) => self.native_bin(MiloBinOp::Shr, a, b),
            Expr::Min(a, b) | Expr::Max(a, b) => {
                if self.target == MiloTarget::CraneliftNative {
                    let op = if matches!(expr, Expr::Min(_, _)) {
                        MiloBinOp::Min
                    } else {
                        MiloBinOp::Max
                    };
                    return self.bin(op, a, b);
                }
                let la = self.lift_expr(a)?;
                let lb = self.lift_expr(b)?;
                let s0 = self.alloc_slot();
                let s1 = self.alloc_slot();
                let cmp = if matches!(expr, Expr::Min(_, _)) {
                    MiloBinOp::Le
                } else {
                    MiloBinOp::Ge
                };
                Ok(MiloExpr::Block {
                    stmts: vec![
                        MiloStmt::StoreLocal { slot: s0, value: la },
                        MiloStmt::StoreLocal { slot: s1, value: lb },
                    ],
                    result: Box::new(MiloExpr::If {
                        cond: Box::new(MiloExpr::Binary {
                            op: cmp,
                            lhs: Box::new(MiloExpr::Local(s0)),
                            rhs: Box::new(MiloExpr::Local(s1)),
                        }),
                        then_branch: Box::new(MiloExpr::Local(s0)),
                        else_branch: Box::new(MiloExpr::Local(s1)),
                    }),
                })
            }
            Expr::If(c, t, e) => Ok(MiloExpr::If {
                cond: Box::new(self.lift_expr(c)?),
                then_branch: Box::new(self.lift_expr(t)?),
                else_branch: Box::new(self.lift_expr(e)?),
            }),
            Expr::Pair(a, b) => Ok(MiloExpr::Tuple(vec![self.lift_expr(a)?, self.lift_expr(b)?])),
            Expr::Fst(p) => Ok(MiloExpr::TupleGet {
                tuple: Box::new(self.lift_expr(p)?),
                index: 0,
            }),
            Expr::Snd(p) => Ok(MiloExpr::TupleGet {
                tuple: Box::new(self.lift_expr(p)?),
                index: 1,
            }),
            Expr::None(inner_ty) => Ok(MiloExpr::MakeCtor {
                ctor_id: CTOR_NONE,
                args: vec![],
                none_inner_ty: Some(inner_ty.clone()),
            }),
            Expr::Some(x) => Ok(MiloExpr::MakeCtor {
                ctor_id: CTOR_SOME,
                args: vec![self.lift_expr(x)?],
                none_inner_ty: None,
            }),
            Expr::MatchOpt(opt, none_br, some_fn) => {
                let sc = self.lift_expr(opt)?;
                let nb = self.lift_expr(none_br)?;
                let Expr::Lam(_, some_body) = some_fn.as_ref() else {
                    return Err(TranslateError::LiftUnsupported {
                        target: self.target,
                        reason: "MatchOpt with non-lambda handler",
                    });
                };
                let bind_slot = self.alloc_slot();
                self.env.push(LiftBinding::LocalSlot(bind_slot));
                let sb = self.lift_expr(some_body)?;
                self.env.pop();
                Ok(MiloExpr::Case {
                    scrutinee: Box::new(sc),
                    branches: vec![
                        MiloBranch {
                            pat: MiloPat::Ctor {
                                ctor_id: CTOR_NONE,
                                args: vec![],
                            },
                            body: nb,
                        },
                        MiloBranch {
                            pat: MiloPat::Ctor {
                                ctor_id: CTOR_SOME,
                                args: vec![MiloPat::Bind(bind_slot)],
                            },
                            body: sb,
                        },
                    ],
                })
            }
            Expr::App(func, arg) => match func.as_ref() {
                Expr::Lam(_, body) => {
                    // Direct let-binding: (λx. body) arg  ==>  Block { StoreLocal(s, arg); body }
                    let val = self.lift_expr(arg)?;
                    let slot = self.alloc_slot();
                    self.env.push(LiftBinding::LocalSlot(slot));
                    let res = self.lift_expr(body)?;
                    self.env.pop();
                    Ok(MiloExpr::Block {
                        stmts: vec![MiloStmt::StoreLocal { slot, value: val }],
                        result: Box::new(res),
                    })
                }
                Expr::Var(idx) => {
                    let pos = self
                        .env
                        .len()
                        .checked_sub(1 + (*idx as usize))
                        .ok_or(TranslateError::Unsupported("unbound fn var"))?;
                    if let LiftBinding::OpaqueFn { callee, ret_ty } = &self.env[pos] {
                        let callee = callee.clone();
                        let ret_ty = ret_ty.clone();
                        let a_milo = self.lift_expr(arg)?;
                        Ok(MiloExpr::OpaqueCall {
                            callee,
                            arg: Box::new(a_milo),
                            ret_ty,
                        })
                    } else {
                        Err(TranslateError::LiftUnsupported {
                            target: self.target,
                            reason: "higher-order local call not yet lowered to Milo",
                        })
                    }
                }
                _ => Err(TranslateError::LiftUnsupported {
                    target: self.target,
                    reason: "general indirect App",
                }),
            },
            Expr::Lam(_, _) => Err(TranslateError::LiftUnsupported {
                target: self.target,
                reason: "nested closure literal",
            }),
            Expr::VPack(_, _)
            | Expr::VSplat(_)
            | Expr::VAdd(_, _)
            | Expr::VSub(_, _)
            | Expr::VMul(_, _)
            | Expr::VMin(_, _)
            | Expr::VMax(_, _)
            | Expr::VExt0(_)
            | Expr::VExt1(_) => Err(TranslateError::LiftUnsupported {
                target: self.target,
                reason: "Vec2 SIMD requires Cranelift SIMD lowering",
            }),
        }
    }

    fn bin(&mut self, op: MiloBinOp, a: &Expr, b: &Expr) -> Result<MiloExpr, TranslateError> {
        Ok(MiloExpr::Binary {
            op,
            lhs: Box::new(self.lift_expr(a)?),
            rhs: Box::new(self.lift_expr(b)?),
        })
    }

    fn native_bin(&mut self, op: MiloBinOp, a: &Expr, b: &Expr) -> Result<MiloExpr, TranslateError> {
        if self.target == MiloTarget::MiloVm {
            return Err(TranslateError::LiftUnsupported {
                target: self.target,
                reason: "bitwise/shift op not in milo-vm yet (supported in CraneliftNative)",
            });
        }
        self.bin(op, a, b)
    }
}

/// Lift an optimized `Milo-Core v3` expression back into a valid `MiloFn`.
pub fn lift_core_to_milo(
    core_expr: &Expr,
    lowered: &LoweredMilo,
    target: MiloTarget,
) -> Result<MiloFn, TranslateError> {
    let mut cur = core_expr;
    let mut env = Vec::with_capacity(lowered.lifted_args.len());
    let mut max_slot = 0u16;

    for arg in &lowered.lifted_args {
        let Expr::Lam(_, body) = cur else {
            return Err(TranslateError::LiftUnsupported {
                target,
                reason: "optimized core expr does not preserve outer lambda arity",
            });
        };
        match arg {
            LiftedArg::Param { slot, .. } => {
                max_slot = max_slot.max(*slot + 1);
                env.push(LiftBinding::LocalSlot(*slot));
            }
            LiftedArg::ConstInt(n) => env.push(LiftBinding::ConstInt(*n)),
            LiftedArg::OpaqueFn { callee, ret_ty } => env.push(LiftBinding::OpaqueFn {
                callee: callee.clone(),
                ret_ty: ret_ty.clone(),
            }),
        }
        cur = body;
    }

    let mut ctx = LiftCtx {
        env,
        next_slot: max_slot,
        target,
    };
    let body = ctx.lift_expr(cur)?;
    Ok(MiloFn {
        name: lowered.fn_name.clone(),
        is_pure: true,
        params: lowered.original_params.clone(),
        ret_ty: lowered.ret_ty.clone(),
        body,
    })
}
