//! Serializable mirror of Milo's `milo-ir` (`IrFn`, `IrExpr`, `IrBinOp`, `IrUnaryOp`,
//! `IrStmt`, `Case` on `Some`/`None`, `Tuple`/`TupleGet`) plus an exact trapping-overflow
//! reference evaluator matching `milo-vm` semantics.

use core_lang::Type;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use thiserror::Error;

pub const CTOR_SOME: u32 = 2;
pub const CTOR_NONE: u32 = 3;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum MiloUnaryOp {
    Neg,
    Not,
    /// Native branchless `iabs` (Cranelift `iabs`; desugared to `If` on `MiloVm`).
    Abs,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum MiloBinOp {
    Add,
    Sub,
    Mul,
    Div,
    Rem,
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
    // Cranelift-native extensions (also emitted when targeting CraneliftNative)
    BitAnd,
    BitOr,
    BitXor,
    Shl,
    Shr,
    Min,
    Max,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum MiloStmt {
    StoreLocal { slot: u16, value: MiloExpr },
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum MiloPat {
    Wild,
    Bind(u16),
    Ctor { ctor_id: u32, args: Vec<MiloPat> },
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MiloBranch {
    pub pat: MiloPat,
    pub body: MiloExpr,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum MiloExpr {
    Int(i64),
    Bool(bool),
    Local(u16),
    Unary {
        op: MiloUnaryOp,
        expr: Box<MiloExpr>,
    },
    Binary {
        op: MiloBinOp,
        lhs: Box<MiloExpr>,
        rhs: Box<MiloExpr>,
    },
    If {
        cond: Box<MiloExpr>,
        then_branch: Box<MiloExpr>,
        else_branch: Box<MiloExpr>,
    },
    Tuple(Vec<MiloExpr>),
    TupleGet {
        tuple: Box<MiloExpr>,
        index: u16,
    },
    MakeCtor {
        ctor_id: u32,
        args: Vec<MiloExpr>,
        /// Optional inner type annotation for `None` (`ctor_id == CTOR_NONE`).
        #[serde(default)]
        none_inner_ty: Option<Type>,
    },
    Case {
        scrutinee: Box<MiloExpr>,
        branches: Vec<MiloBranch>,
    },
    Block {
        stmts: Vec<MiloStmt>,
        result: Box<MiloExpr>,
    },
    /// Opaque pure unary call `callee(arg)` (e.g., recursive helper or external pure fn).
    OpaqueCall {
        callee: String,
        arg: Box<MiloExpr>,
        ret_ty: Type,
    },
}

impl MiloExpr {
    pub fn node_count(&self) -> usize {
        match self {
            MiloExpr::Int(_) | MiloExpr::Bool(_) | MiloExpr::Local(_) => 1,
            MiloExpr::Unary { expr, .. }
            | MiloExpr::TupleGet { tuple: expr, .. }
            | MiloExpr::OpaqueCall { arg: expr, .. } => 1 + expr.node_count(),
            MiloExpr::Binary { lhs, rhs, .. } => 1 + lhs.node_count() + rhs.node_count(),
            MiloExpr::If {
                cond,
                then_branch,
                else_branch,
            } => 1 + cond.node_count() + then_branch.node_count() + else_branch.node_count(),
            MiloExpr::Tuple(xs) | MiloExpr::MakeCtor { args: xs, .. } => {
                1 + xs.iter().map(MiloExpr::node_count).sum::<usize>()
            }
            MiloExpr::Case {
                scrutinee,
                branches,
            } => {
                1 + scrutinee.node_count()
                    + branches.iter().map(|b| 1 + b.body.node_count()).sum::<usize>()
            }
            MiloExpr::Block { stmts, result } => {
                1 + stmts
                    .iter()
                    .map(|MiloStmt::StoreLocal { value, .. }| 1 + value.node_count())
                    .sum::<usize>()
                    + result.node_count()
            }
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MiloParam {
    pub slot: u16,
    pub name: String,
    pub ty: Type,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MiloFn {
    pub name: String,
    /// M5 effect/purity flag: only `is_pure == true` functions enter the superoptimizer.
    pub is_pure: bool,
    pub params: Vec<MiloParam>,
    pub ret_ty: Type,
    pub body: MiloExpr,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MiloValue {
    Int(i64),
    Bool(bool),
    Pair(Box<MiloValue>, Box<MiloValue>),
    Option(Option<Box<MiloValue>>),
}

#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum MiloEvalError {
    #[error("signed 64-bit integer overflow trap")]
    OverflowTrap,
    #[error("unbound local slot {0}")]
    UnboundLocal(u16),
    #[error("type mismatch in Milo IR evaluation: {0}")]
    TypeMismatch(&'static str),
    #[error("non-exhaustive case expression")]
    NonExhaustiveCase,
}

/// Evaluate a `MiloFn` with Milo's exact 64-bit trapping-overflow semantics (when `trap_overflow=true`)
/// and return `(value, vm_op_count)` to directly measure `milo-vm` style instruction reduction.
pub fn eval_milo_fn(
    f: &MiloFn,
    args: &[MiloValue],
    trap_overflow: bool,
) -> Result<(MiloValue, usize), MiloEvalError> {
    let mut locals = HashMap::new();
    for (p, v) in f.params.iter().zip(args.iter()) {
        locals.insert(p.slot, v.clone());
    }
    let mut ops = 0usize;
    let val = eval_milo_expr(&f.body, &mut locals, trap_overflow, &mut ops)?;
    Ok((val, ops))
}

fn eval_milo_expr(
    expr: &MiloExpr,
    locals: &mut HashMap<u16, MiloValue>,
    trap: bool,
    ops: &mut usize,
) -> Result<MiloValue, MiloEvalError> {
    *ops += 1;
    match expr {
        MiloExpr::Int(n) => Ok(MiloValue::Int(*n)),
        MiloExpr::Bool(b) => Ok(MiloValue::Bool(*b)),
        MiloExpr::Local(slot) => locals
            .get(slot)
            .cloned()
            .ok_or(MiloEvalError::UnboundLocal(*slot)),
        MiloExpr::Unary { op, expr } => {
            let v = eval_milo_expr(expr, locals, trap, ops)?;
            match (op, v) {
                (MiloUnaryOp::Neg, MiloValue::Int(n)) => {
                    if trap {
                        n.checked_neg()
                            .map(MiloValue::Int)
                            .ok_or(MiloEvalError::OverflowTrap)
                    } else {
                        Ok(MiloValue::Int(n.wrapping_neg()))
                    }
                }
                (MiloUnaryOp::Not, MiloValue::Bool(b)) => Ok(MiloValue::Bool(!b)),
                (MiloUnaryOp::Abs, MiloValue::Int(n)) => {
                    if trap {
                        n.checked_abs()
                            .map(MiloValue::Int)
                            .ok_or(MiloEvalError::OverflowTrap)
                    } else {
                        Ok(MiloValue::Int(n.wrapping_abs()))
                    }
                }
                _ => Err(MiloEvalError::TypeMismatch("unary op")),
            }
        }
        MiloExpr::Binary { op, lhs, rhs } => {
            let l = eval_milo_expr(lhs, locals, trap, ops)?;
            let r = eval_milo_expr(rhs, locals, trap, ops)?;
            let (MiloValue::Int(a), MiloValue::Int(b)) = (l, r) else {
                return Err(MiloEvalError::TypeMismatch("binary op expects Int"));
            };
            let out = match op {
                MiloBinOp::Add => {
                    if trap {
                        MiloValue::Int(a.checked_add(b).ok_or(MiloEvalError::OverflowTrap)?)
                    } else {
                        MiloValue::Int(a.wrapping_add(b))
                    }
                }
                MiloBinOp::Sub => {
                    if trap {
                        MiloValue::Int(a.checked_sub(b).ok_or(MiloEvalError::OverflowTrap)?)
                    } else {
                        MiloValue::Int(a.wrapping_sub(b))
                    }
                }
                MiloBinOp::Mul => {
                    if trap {
                        MiloValue::Int(a.checked_mul(b).ok_or(MiloEvalError::OverflowTrap)?)
                    } else {
                        MiloValue::Int(a.wrapping_mul(b))
                    }
                }
                MiloBinOp::Div => {
                    if trap {
                        MiloValue::Int(a.checked_div(b).ok_or(MiloEvalError::OverflowTrap)?)
                    } else {
                        MiloValue::Int(a.checked_div(b).unwrap_or(0))
                    }
                }
                MiloBinOp::Rem => {
                    if trap {
                        MiloValue::Int(a.checked_rem(b).ok_or(MiloEvalError::OverflowTrap)?)
                    } else {
                        MiloValue::Int(a.checked_rem(b).unwrap_or(0))
                    }
                }
                MiloBinOp::Eq => MiloValue::Bool(a == b),
                MiloBinOp::Ne => MiloValue::Bool(a != b),
                MiloBinOp::Lt => MiloValue::Bool(a < b),
                MiloBinOp::Le => MiloValue::Bool(a <= b),
                MiloBinOp::Gt => MiloValue::Bool(a > b),
                MiloBinOp::Ge => MiloValue::Bool(a >= b),
                MiloBinOp::BitAnd => MiloValue::Int(a & b),
                MiloBinOp::BitOr => MiloValue::Int(a | b),
                MiloBinOp::BitXor => MiloValue::Int(a ^ b),
                MiloBinOp::Shl => MiloValue::Int(a.wrapping_shl((b & 63) as u32)),
                MiloBinOp::Shr => MiloValue::Int(a.wrapping_shr((b & 63) as u32)),
                MiloBinOp::Min => MiloValue::Int(a.min(b)),
                MiloBinOp::Max => MiloValue::Int(a.max(b)),
            };
            Ok(out)
        }
        MiloExpr::If {
            cond,
            then_branch,
            else_branch,
        } => {
            let MiloValue::Bool(c) = eval_milo_expr(cond, locals, trap, ops)? else {
                return Err(MiloEvalError::TypeMismatch("if cond"));
            };
            if c {
                eval_milo_expr(then_branch, locals, trap, ops)
            } else {
                eval_milo_expr(else_branch, locals, trap, ops)
            }
        }
        MiloExpr::Tuple(xs) => {
            if xs.len() != 2 {
                return Err(MiloEvalError::TypeMismatch("only 2-tuples supported"));
            }
            let a = eval_milo_expr(&xs[0], locals, trap, ops)?;
            let b = eval_milo_expr(&xs[1], locals, trap, ops)?;
            Ok(MiloValue::Pair(Box::new(a), Box::new(b)))
        }
        MiloExpr::TupleGet { tuple, index } => {
            let MiloValue::Pair(a, b) = eval_milo_expr(tuple, locals, trap, ops)? else {
                return Err(MiloEvalError::TypeMismatch("tuple_get"));
            };
            match index {
                0 => Ok(*a),
                1 => Ok(*b),
                _ => Err(MiloEvalError::TypeMismatch("tuple_get index > 1")),
            }
        }
        MiloExpr::MakeCtor { ctor_id, args, .. } => match (*ctor_id, args.as_slice()) {
            (CTOR_NONE, []) => Ok(MiloValue::Option(None)),
            (CTOR_SOME, [x]) => {
                let vx = eval_milo_expr(x, locals, trap, ops)?;
                Ok(MiloValue::Option(Some(Box::new(vx))))
            }
            _ => Err(MiloEvalError::TypeMismatch("ctor")),
        },
        MiloExpr::Case {
            scrutinee,
            branches,
        } => {
            let sv = eval_milo_expr(scrutinee, locals, trap, ops)?;
            for br in branches {
                let mut saved = None;
                let matched = match (&br.pat, &sv) {
                    (MiloPat::Wild, _) => true,
                    (MiloPat::Bind(slot), v) => {
                        saved = Some((*slot, locals.insert(*slot, v.clone())));
                        true
                    }
                    (MiloPat::Ctor { ctor_id, args }, MiloValue::Option(None))
                        if *ctor_id == CTOR_NONE && args.is_empty() =>
                    {
                        true
                    }
                    (MiloPat::Ctor { ctor_id, args }, MiloValue::Option(Some(inner)))
                        if *ctor_id == CTOR_SOME && args.len() == 1 =>
                    {
                        match &args[0] {
                            MiloPat::Wild => true,
                            MiloPat::Bind(slot) => {
                                saved = Some((*slot, locals.insert(*slot, (**inner).clone())));
                                true
                            }
                            _ => false,
                        }
                    }
                    _ => false,
                };
                if matched {
                    let res = eval_milo_expr(&br.body, locals, trap, ops);
                    if let Some((slot, prev)) = saved {
                        match prev {
                            Some(p) => {
                                locals.insert(slot, p);
                            }
                            None => {
                                locals.remove(&slot);
                            }
                        }
                    }
                    return res;
                }
            }
            Err(MiloEvalError::NonExhaustiveCase)
        }
        MiloExpr::Block { stmts, result } => {
            let mut saved = Vec::with_capacity(stmts.len());
            for MiloStmt::StoreLocal { slot, value } in stmts {
                let v = eval_milo_expr(value, locals, trap, ops)?;
                saved.push((*slot, locals.insert(*slot, v)));
            }
            let res = eval_milo_expr(result, locals, trap, ops);
            for (slot, prev) in saved.into_iter().rev() {
                match prev {
                    Some(p) => {
                        locals.insert(slot, p);
                    }
                    None => {
                        locals.remove(&slot);
                    }
                }
            }
            res
        }
        MiloExpr::OpaqueCall { callee, arg, ret_ty } => {
            // Deterministic pure test oracle for opaque helper calls in unit tests
            let MiloValue::Int(x) = eval_milo_expr(arg, locals, trap, ops)? else {
                return Err(MiloEvalError::TypeMismatch("opaque call expects Int"));
            };
            *ops += 5; // opaque function call overhead
            let salt = callee.bytes().fold(17i64, |acc, b| acc.wrapping_mul(31).wrapping_add(b as i64));
            let val = x.wrapping_mul(3).wrapping_add(salt & 0xFF);
            match ret_ty {
                Type::Int => Ok(MiloValue::Int(val)),
                Type::Bool => Ok(MiloValue::Bool((val & 1) == 0)),
                _ => Err(MiloEvalError::TypeMismatch("unsupported opaque ret_ty")),
            }
        }
    }
}
