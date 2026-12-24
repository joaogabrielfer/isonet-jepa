use crate::ast::{Expr, Type};
use std::rc::Rc;
use thiserror::Error;

/// Runtime value produced by the reference environment-based evaluator.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Value {
    Int(i32),
    Bool(bool),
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

/// Reference big-step call-by-value evaluator with 32-bit wrapping arithmetic.
///
/// Serves as the ground-truth operational oracle for verifying the interaction net
/// runtime and synthetic execution traces.
pub fn eval(expr: &Expr, fuel: usize) -> Result<Value, EvalError> {
    let mut remaining = fuel;
    let empty_env = Rc::new(Vec::new());
    eval_inner(expr, &empty_env, &mut remaining)
}

/// Evaluate an expression applied to a sequence of argument expressions.
pub fn eval_applied(expr: &Expr, args: &[Expr], fuel: usize) -> Result<Value, EvalError> {
    let mut full = expr.clone();
    for arg in args {
        full = Expr::app(full, arg.clone());
    }
    eval(&full, fuel)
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
        Expr::Eq(a, b) => {
            let va = expect_int(eval_inner(a, env, fuel)?)?;
            let vb = expect_int(eval_inner(b, env, fuel)?)?;
            Ok(Value::Bool(va == vb))
        }
        Expr::Lt(a, b) => {
            let va = expect_int(eval_inner(a, env, fuel)?)?;
            let vb = expect_int(eval_inner(b, env, fuel)?)?;
            Ok(Value::Bool(va < vb))
        }
        Expr::If(c, t, e) => {
            let vc = expect_bool(eval_inner(c, env, fuel)?)?;
            if vc {
                eval_inner(t, env, fuel)
            } else {
                eval_inner(e, env, fuel)
            }
        }
    }
}

fn expect_int(val: Value) -> Result<i32, EvalError> {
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
