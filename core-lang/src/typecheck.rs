use crate::ast::{Expr, Type};
use thiserror::Error;

#[derive(Clone, Debug, PartialEq, Eq, Error)]
pub enum TypeError {
    #[error("unbound De Bruijn variable #{index} (env len = {env_len})")]
    UnboundVar { index: u8, env_len: usize },

    #[error("expected function type in application, got {found}")]
    NotAFunction { found: Type },

    #[error("type mismatch in {context}: expected {expected}, found {found}")]
    Mismatch {
        context: &'static str,
        expected: Type,
        found: Type,
    },
}

/// Type-check `expr` under typing environment `env`, where `env.last()` is De Bruijn index `0`.
pub fn type_check(expr: &Expr, env: &[Type]) -> Result<Type, TypeError> {
    match expr {
        Expr::Var(idx) => {
            let i = *idx as usize;
            if i < env.len() {
                Ok(env[env.len() - 1 - i].clone())
            } else {
                Err(TypeError::UnboundVar {
                    index: *idx,
                    env_len: env.len(),
                })
            }
        }
        Expr::Lam(arg_ty, body) => {
            let mut next_env = env.to_vec();
            next_env.push(arg_ty.clone());
            let ret_ty = type_check(body, &next_env)?;
            Ok(Type::arrow(arg_ty.clone(), ret_ty))
        }
        Expr::App(func, arg) => {
            let func_ty = type_check(func, env)?;
            let arg_ty = type_check(arg, env)?;
            match func_ty {
                Type::Arrow(expected_arg, ret_ty) => {
                    if *expected_arg == arg_ty {
                        Ok(*ret_ty)
                    } else {
                        Err(TypeError::Mismatch {
                            context: "application argument",
                            expected: *expected_arg,
                            found: arg_ty,
                        })
                    }
                }
                other => Err(TypeError::NotAFunction { found: other }),
            }
        }
        Expr::Int(_) => Ok(Type::Int),
        Expr::Bool(_) => Ok(Type::Bool),
        Expr::Add(a, b) | Expr::Sub(a, b) => {
            expect_type(a, env, &Type::Int, "arithmetic lhs")?;
            expect_type(b, env, &Type::Int, "arithmetic rhs")?;
            Ok(Type::Int)
        }
        Expr::Eq(a, b) | Expr::Lt(a, b) => {
            expect_type(a, env, &Type::Int, "comparison lhs")?;
            expect_type(b, env, &Type::Int, "comparison rhs")?;
            Ok(Type::Bool)
        }
        Expr::If(cond, then_br, else_br) => {
            expect_type(cond, env, &Type::Bool, "if condition")?;
            let then_ty = type_check(then_br, env)?;
            let else_ty = type_check(else_br, env)?;
            if then_ty == else_ty {
                Ok(then_ty)
            } else {
                Err(TypeError::Mismatch {
                    context: "if branches",
                    expected: then_ty,
                    found: else_ty,
                })
            }
        }
    }
}

/// Type-check a closed expression (empty environment).
pub fn check_closed(expr: &Expr) -> Result<Type, TypeError> {
    type_check(expr, &[])
}

fn expect_type(
    expr: &Expr,
    env: &[Type],
    expected: &Type,
    context: &'static str,
) -> Result<(), TypeError> {
    let found = type_check(expr, env)?;
    if &found == expected {
        Ok(())
    } else {
        Err(TypeError::Mismatch {
            context,
            expected: expected.clone(),
            found,
        })
    }
}
