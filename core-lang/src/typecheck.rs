use crate::ast::{Expr, Type};
use thiserror::Error;

#[derive(Clone, Debug, PartialEq, Eq, Error)]
pub enum TypeError {
    #[error("unbound De Bruijn variable #{index} (env len = {env_len})")]
    UnboundVar { index: u8, env_len: usize },

    #[error("expected function type in application, got {found}")]
    NotAFunction { found: Type },

    #[error("expected Pair type in {context}, got {found}")]
    NotAPair { context: &'static str, found: Type },

    #[error("expected Option type in match_opt, got {found}")]
    NotAnOption { found: Type },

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
        Expr::Add(a, b)
        | Expr::Sub(a, b)
        | Expr::Mul(a, b)
        | Expr::Div(a, b)
        | Expr::Rem(a, b)
        | Expr::BitAnd(a, b)
        | Expr::BitOr(a, b)
        | Expr::BitXor(a, b)
        | Expr::Shl(a, b)
        | Expr::Shr(a, b)
        | Expr::Min(a, b)
        | Expr::Max(a, b) => {
            expect_type(a, env, &Type::Int, "int binop lhs")?;
            expect_type(b, env, &Type::Int, "int binop rhs")?;
            Ok(Type::Int)
        }
        Expr::Neg(a) | Expr::Abs(a) => {
            expect_type(a, env, &Type::Int, "int unop operand")?;
            Ok(Type::Int)
        }
        Expr::Eq(a, b) | Expr::Ne(a, b) | Expr::Lt(a, b) | Expr::Le(a, b) => {
            expect_type(a, env, &Type::Int, "comparison lhs")?;
            expect_type(b, env, &Type::Int, "comparison rhs")?;
            Ok(Type::Bool)
        }
        Expr::Not(a) => {
            expect_type(a, env, &Type::Bool, "not operand")?;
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
        Expr::Pair(a, b) => {
            let ta = type_check(a, env)?;
            let tb = type_check(b, env)?;
            Ok(Type::pair(ta, tb))
        }
        Expr::Fst(p) => match type_check(p, env)? {
            Type::Pair(a, _) => Ok(*a),
            other => Err(TypeError::NotAPair {
                context: "fst",
                found: other,
            }),
        },
        Expr::Snd(p) => match type_check(p, env)? {
            Type::Pair(_, b) => Ok(*b),
            other => Err(TypeError::NotAPair {
                context: "snd",
                found: other,
            }),
        },
        Expr::None(inner_ty) => Ok(Type::option(inner_ty.clone())),
        Expr::Some(x) => Ok(Type::option(type_check(x, env)?)),
        Expr::MatchOpt(opt, none_br, some_fn) => {
            let opt_ty = type_check(opt, env)?;
            let Type::Option(inner_ty) = opt_ty else {
                return Err(TypeError::NotAnOption { found: opt_ty });
            };
            let ret_ty = type_check(none_br, env)?;
            let expected_fn = Type::arrow(*inner_ty, ret_ty.clone());
            expect_type(some_fn, env, &expected_fn, "match_opt some handler")?;
            Ok(ret_ty)
        }
        Expr::VPack(a, b) => {
            expect_type(a, env, &Type::Int, "vpack lane 0")?;
            expect_type(b, env, &Type::Int, "vpack lane 1")?;
            Ok(Type::Vec2)
        }
        Expr::VSplat(a) => {
            expect_type(a, env, &Type::Int, "vsplat scalar")?;
            Ok(Type::Vec2)
        }
        Expr::VAdd(a, b)
        | Expr::VSub(a, b)
        | Expr::VMul(a, b)
        | Expr::VMin(a, b)
        | Expr::VMax(a, b) => {
            expect_type(a, env, &Type::Vec2, "vec2 binop lhs")?;
            expect_type(b, env, &Type::Vec2, "vec2 binop rhs")?;
            Ok(Type::Vec2)
        }
        Expr::VExt0(v) | Expr::VExt1(v) => {
            expect_type(v, env, &Type::Vec2, "vext operand")?;
            Ok(Type::Int)
        }
    }
}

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
