use crate::ast::{Expr, Type};
use std::rc::Rc;
use thiserror::Error;

/// Runtime value produced by the reference environment-based evaluator.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Value {
    Int(i64),
    Bool(bool),
    Vec2(i64, i64),
    Pair(Box<Value>, Box<Value>),
    Option(Option<Box<Value>>),
    Closure {
        env: Rc<Vec<Value>>,
        arg_ty: Type,
        body: Expr,
    },
}

#[derive(Clone, Debug, PartialEq, Eq, Error)]
pub enum EvalError {
    #[error("out of evaluation fuel")]
    OutOfFuel,
    #[error("unbound variable #{0}")]
    UnboundVar(u8),
    #[error("runtime type error: expected {expected}")]
    TypeError { expected: &'static str },
}

/// Reference big-step evaluator with exact 64-bit wrapping / masked-shift semantics
/// matching Milo, Cranelift `I64`/`I64X2`, and Z3 `QF_UFBV`.
pub fn eval(expr: &Expr, fuel: usize) -> Result<Value, EvalError> {
    let mut remaining = fuel;
    let empty_env = Rc::new(Vec::new());
    eval_inner(expr, &empty_env, &mut remaining)
}

pub fn eval_applied(expr: &Expr, args: &[Expr], fuel: usize) -> Result<Value, EvalError> {
    let mut full = expr.clone();
    for arg in args {
        full = Expr::app(full, arg.clone());
    }
    eval(&full, fuel)
}

fn apply_closure(fval: Value, aval: Value, fuel: &mut usize) -> Result<Value, EvalError> {
    match fval {
        Value::Closure {
            env: clo_env,
            body,
            ..
        } => {
            let mut next_env = (*clo_env).clone();
            next_env.push(aval);
            eval_inner(&body, &Rc::new(next_env), fuel)
        }
        _ => Err(EvalError::TypeError {
            expected: "Closure",
        }),
    }
}

fn eval_inner(expr: &Expr, env: &Rc<Vec<Value>>, fuel: &mut usize) -> Result<Value, EvalError> {
    if *fuel == 0 {
        return Err(EvalError::OutOfFuel);
    }
    *fuel -= 1;

    match expr {
        Expr::Var(idx) => {
            let i = *idx as usize;
            if i < env.len() {
                Ok(env[env.len() - 1 - i].clone())
            } else {
                Err(EvalError::UnboundVar(*idx))
            }
        }
        Expr::Int(n) => Ok(Value::Int(*n)),
        Expr::Bool(b) => Ok(Value::Bool(*b)),
        Expr::Lam(arg_ty, body) => Ok(Value::Closure {
            env: Rc::clone(env),
            arg_ty: arg_ty.clone(),
            body: (**body).clone(),
        }),
        Expr::App(func, arg) => {
            let fval = eval_inner(func, env, fuel)?;
            let aval = eval_inner(arg, env, fuel)?;
            apply_closure(fval, aval, fuel)
        }
        Expr::Add(a, b) => {
            let va = expect_int(eval_inner(a, env, fuel)?)?;
            let vb = expect_int(eval_inner(b, env, fuel)?)?;
            Ok(Value::Int(va.wrapping_add(vb)))
        }
        Expr::Sub(a, b) => {
            let va = expect_int(eval_inner(a, env, fuel)?)?;
            let vb = expect_int(eval_inner(b, env, fuel)?)?;
            Ok(Value::Int(va.wrapping_sub(vb)))
        }
        Expr::Mul(a, b) => {
            let va = expect_int(eval_inner(a, env, fuel)?)?;
            let vb = expect_int(eval_inner(b, env, fuel)?)?;
            Ok(Value::Int(va.wrapping_mul(vb)))
        }
        Expr::Div(a, b) => {
            let va = expect_int(eval_inner(a, env, fuel)?)?;
            let vb = expect_int(eval_inner(b, env, fuel)?)?;
            Ok(Value::Int(va.checked_div(vb).unwrap_or(0)))
        }
        Expr::Rem(a, b) => {
            let va = expect_int(eval_inner(a, env, fuel)?)?;
            let vb = expect_int(eval_inner(b, env, fuel)?)?;
            Ok(Value::Int(va.checked_rem(vb).unwrap_or(0)))
        }
        Expr::Neg(a) => {
            let va = expect_int(eval_inner(a, env, fuel)?)?;
            Ok(Value::Int(va.wrapping_neg()))
        }
        Expr::Abs(a) => {
            let va = expect_int(eval_inner(a, env, fuel)?)?;
            Ok(Value::Int(va.wrapping_abs()))
        }
        Expr::BitAnd(a, b) => {
            let va = expect_int(eval_inner(a, env, fuel)?)?;
            let vb = expect_int(eval_inner(b, env, fuel)?)?;
            Ok(Value::Int(va & vb))
        }
        Expr::BitOr(a, b) => {
            let va = expect_int(eval_inner(a, env, fuel)?)?;
            let vb = expect_int(eval_inner(b, env, fuel)?)?;
            Ok(Value::Int(va | vb))
        }
        Expr::BitXor(a, b) => {
            let va = expect_int(eval_inner(a, env, fuel)?)?;
            let vb = expect_int(eval_inner(b, env, fuel)?)?;
            Ok(Value::Int(va ^ vb))
        }
        Expr::Shl(a, b) => {
            let va = expect_int(eval_inner(a, env, fuel)?)?;
            let vb = expect_int(eval_inner(b, env, fuel)?)?;
            Ok(Value::Int(va.wrapping_shl((vb & 63) as u32)))
        }
        Expr::Shr(a, b) => {
            let va = expect_int(eval_inner(a, env, fuel)?)?;
            let vb = expect_int(eval_inner(b, env, fuel)?)?;
            Ok(Value::Int(va.wrapping_shr((vb & 63) as u32)))
        }
        Expr::Min(a, b) => {
            let va = expect_int(eval_inner(a, env, fuel)?)?;
            let vb = expect_int(eval_inner(b, env, fuel)?)?;
            Ok(Value::Int(va.min(vb)))
        }
        Expr::Max(a, b) => {
            let va = expect_int(eval_inner(a, env, fuel)?)?;
            let vb = expect_int(eval_inner(b, env, fuel)?)?;
            Ok(Value::Int(va.max(vb)))
        }
        Expr::Eq(a, b) => {
            let va = expect_int(eval_inner(a, env, fuel)?)?;
            let vb = expect_int(eval_inner(b, env, fuel)?)?;
            Ok(Value::Bool(va == vb))
        }
        Expr::Ne(a, b) => {
            let va = expect_int(eval_inner(a, env, fuel)?)?;
            let vb = expect_int(eval_inner(b, env, fuel)?)?;
            Ok(Value::Bool(va != vb))
        }
        Expr::Lt(a, b) => {
            let va = expect_int(eval_inner(a, env, fuel)?)?;
            let vb = expect_int(eval_inner(b, env, fuel)?)?;
            Ok(Value::Bool(va < vb))
        }
        Expr::Le(a, b) => {
            let va = expect_int(eval_inner(a, env, fuel)?)?;
            let vb = expect_int(eval_inner(b, env, fuel)?)?;
            Ok(Value::Bool(va <= vb))
        }
        Expr::Not(a) => {
            let va = expect_bool(eval_inner(a, env, fuel)?)?;
            Ok(Value::Bool(!va))
        }
        Expr::If(c, t, e) => {
            let vc = expect_bool(eval_inner(c, env, fuel)?)?;
            if vc {
                eval_inner(t, env, fuel)
            } else {
                eval_inner(e, env, fuel)
            }
        }
        Expr::Pair(a, b) => {
            let va = eval_inner(a, env, fuel)?;
            let vb = eval_inner(b, env, fuel)?;
            Ok(Value::Pair(Box::new(va), Box::new(vb)))
        }
        Expr::Fst(p) => match eval_inner(p, env, fuel)? {
            Value::Pair(a, _) => Ok(*a),
            _ => Err(EvalError::TypeError { expected: "Pair" }),
        },
        Expr::Snd(p) => match eval_inner(p, env, fuel)? {
            Value::Pair(_, b) => Ok(*b),
            _ => Err(EvalError::TypeError { expected: "Pair" }),
        },
        Expr::None(_) => Ok(Value::Option(None)),
        Expr::Some(x) => Ok(Value::Option(Some(Box::new(eval_inner(x, env, fuel)?)))),
        Expr::MatchOpt(opt, none_br, some_fn) => match eval_inner(opt, env, fuel)? {
            Value::Option(None) => eval_inner(none_br, env, fuel),
            Value::Option(Some(v)) => {
                let fval = eval_inner(some_fn, env, fuel)?;
                apply_closure(fval, *v, fuel)
            }
            _ => Err(EvalError::TypeError { expected: "Option" }),
        },
        Expr::VPack(a, b) => {
            let va = expect_int(eval_inner(a, env, fuel)?)?;
            let vb = expect_int(eval_inner(b, env, fuel)?)?;
            Ok(Value::Vec2(va, vb))
        }
        Expr::VSplat(a) => {
            let va = expect_int(eval_inner(a, env, fuel)?)?;
            Ok(Value::Vec2(va, va))
        }
        Expr::VAdd(a, b) => {
            let (a0, a1) = expect_vec2(eval_inner(a, env, fuel)?)?;
            let (b0, b1) = expect_vec2(eval_inner(b, env, fuel)?)?;
            Ok(Value::Vec2(a0.wrapping_add(b0), a1.wrapping_add(b1)))
        }
        Expr::VSub(a, b) => {
            let (a0, a1) = expect_vec2(eval_inner(a, env, fuel)?)?;
            let (b0, b1) = expect_vec2(eval_inner(b, env, fuel)?)?;
            Ok(Value::Vec2(a0.wrapping_sub(b0), a1.wrapping_sub(b1)))
        }
        Expr::VMul(a, b) => {
            let (a0, a1) = expect_vec2(eval_inner(a, env, fuel)?)?;
            let (b0, b1) = expect_vec2(eval_inner(b, env, fuel)?)?;
            Ok(Value::Vec2(a0.wrapping_mul(b0), a1.wrapping_mul(b1)))
        }
        Expr::VMin(a, b) => {
            let (a0, a1) = expect_vec2(eval_inner(a, env, fuel)?)?;
            let (b0, b1) = expect_vec2(eval_inner(b, env, fuel)?)?;
            Ok(Value::Vec2(a0.min(b0), a1.min(b1)))
        }
        Expr::VMax(a, b) => {
            let (a0, a1) = expect_vec2(eval_inner(a, env, fuel)?)?;
            let (b0, b1) = expect_vec2(eval_inner(b, env, fuel)?)?;
            Ok(Value::Vec2(a0.max(b0), a1.max(b1)))
        }
        Expr::VExt0(v) => Ok(Value::Int(expect_vec2(eval_inner(v, env, fuel)?)?.0)),
        Expr::VExt1(v) => Ok(Value::Int(expect_vec2(eval_inner(v, env, fuel)?)?.1)),
    }
}

fn expect_int(val: Value) -> Result<i64, EvalError> {
    match val {
        Value::Int(n) => Ok(n),
        _ => Err(EvalError::TypeError { expected: "Int" }),
    }
}

fn expect_bool(val: Value) -> Result<bool, EvalError> {
    match val {
        Value::Bool(b) => Ok(b),
        _ => Err(EvalError::TypeError { expected: "Bool" }),
    }
}

fn expect_vec2(val: Value) -> Result<(i64, i64), EvalError> {
    match val {
        Value::Vec2(a, b) => Ok((a, b)),
        _ => Err(EvalError::TypeError { expected: "Vec2" }),
    }
}
