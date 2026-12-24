use crate::ast::{Expr, Type, INT_MAX, INT_MIN, MAX_VAR};
use crate::typecheck::{type_check, TypeError};
use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Total size of the fixed prefix token vocabulary (power of 2 for GPU alignment).
pub const VOCAB_SIZE: usize = 64;

const ID_PAD: u8 = 0;
const ID_BOS: u8 = 1;
const ID_EOS: u8 = 2;
const ID_T_INT: u8 = 3;
const ID_T_BOOL: u8 = 4;
const ID_T_ARROW: u8 = 5;
const ID_LAM: u8 = 6;
const ID_APP: u8 = 7;
const ID_ADD: u8 = 8;
const ID_SUB: u8 = 9;
const ID_EQ: u8 = 10;
const ID_LT: u8 = 11;
const ID_IF: u8 = 12;
const ID_BOOL_FALSE: u8 = 13;
const ID_BOOL_TRUE: u8 = 14;
const ID_VAR_BASE: u8 = 15; // 15..=30 (16 vars)
const ID_INT_BASE: u8 = 31; // 31..=63 (33 ints: -16..=16)

#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Token {
    Pad,
    Bos,
    Eos,
    TInt,
    TBool,
    TArrow,
    Lam,
    App,
    Add,
    Sub,
    Eq,
    Lt,
    If,
    BoolFalse,
    BoolTrue,
    Var(u8),
    Int(i32),
}

impl Token {
    pub fn to_id(self) -> u8 {
        match self {
            Token::Pad => ID_PAD,
            Token::Bos => ID_BOS,
            Token::Eos => ID_EOS,
            Token::TInt => ID_T_INT,
            Token::TBool => ID_T_BOOL,
            Token::TArrow => ID_T_ARROW,
            Token::Lam => ID_LAM,
            Token::App => ID_APP,
            Token::Add => ID_ADD,
            Token::Sub => ID_SUB,
            Token::Eq => ID_EQ,
            Token::Lt => ID_LT,
            Token::If => ID_IF,
            Token::BoolFalse => ID_BOOL_FALSE,
            Token::BoolTrue => ID_BOOL_TRUE,
            Token::Var(i) => {
                assert!((i as usize) < MAX_VAR, "Var index out of vocab range: {i}");
                ID_VAR_BASE + i
            }
            Token::Int(n) => {
                assert!(
                    (INT_MIN..=INT_MAX).contains(&n),
                    "Int literal out of vocab range: {n}"
                );
                ID_INT_BASE + (n - INT_MIN) as u8
            }
        }
    }

    pub fn from_id(id: u8) -> Option<Self> {
        match id {
            ID_PAD => Some(Token::Pad),
            ID_BOS => Some(Token::Bos),
            ID_EOS => Some(Token::Eos),
            ID_T_INT => Some(Token::TInt),
            ID_T_BOOL => Some(Token::TBool),
            ID_T_ARROW => Some(Token::TArrow),
            ID_LAM => Some(Token::Lam),
            ID_APP => Some(Token::App),
            ID_ADD => Some(Token::Add),
            ID_SUB => Some(Token::Sub),
            ID_EQ => Some(Token::Eq),
            ID_LT => Some(Token::Lt),
            ID_IF => Some(Token::If),
            ID_BOOL_FALSE => Some(Token::BoolFalse),
            ID_BOOL_TRUE => Some(Token::BoolTrue),
            i if (ID_VAR_BASE..ID_INT_BASE).contains(&i) => Some(Token::Var(i - ID_VAR_BASE)),
            i if (ID_INT_BASE..(VOCAB_SIZE as u8)).contains(&i) => {
                Some(Token::Int(INT_MIN + (i - ID_INT_BASE) as i32))
            }
            _ => None,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Error)]
pub enum TokenizeError {
    #[error("type error during tokenization: {0}")]
    Type(#[from] TypeError),

    #[error("De Bruijn variable #{0} exceeds vocab limit ({MAX_VAR})")]
    VarOutOfRange(u8),

    #[error("integer literal {0} outside vocab range [{INT_MIN}, {INT_MAX}]")]
    IntOutOfRange(i32),

    #[error("unknown token id: {0}")]
    UnknownTokenId(u8),

    #[error("unexpected end of token stream")]
    UnexpectedEof,

    #[error("unexpected token {found:?} while parsing {expected}")]
    UnexpectedToken {
        expected: &'static str,
        found: Token,
    },

    #[error("trailing tokens after complete AST (remaining: {0})")]
    TrailingTokens(usize),
}

pub fn tokenize_type(ty: &Type, out: &mut Vec<Token>) {
    match ty {
        Type::Int => out.push(Token::TInt),
        Type::Bool => out.push(Token::TBool),
        Type::Arrow(a, b) => {
            out.push(Token::TArrow);
            tokenize_type(a, out);
            tokenize_type(b, out);
        }
    }
}

/// Linearize a well-typed AST into its canonical prefix token stream.
///
/// Note: `App(func, arg)` emits `[APP, <type_tokens(arg)>, <tokens(func)>, <tokens(arg)>]`
/// so that top-down type-masked decoding always knows the exact expected types locally.
pub fn tokenize(expr: &Expr, env: &[Type]) -> Result<Vec<Token>, TokenizeError> {
    let mut out = Vec::new();
    let mut env_buf = env.to_vec();
    tokenize_into(expr, &mut env_buf, &mut out)?;
    Ok(out)
}

pub fn tokenize_ids(expr: &Expr, env: &[Type]) -> Result<Vec<u8>, TokenizeError> {
    Ok(tokenize(expr, env)?.into_iter().map(Token::to_id).collect())
}

fn tokenize_into(
    expr: &Expr,
    env: &mut Vec<Type>,
    out: &mut Vec<Token>,
) -> Result<(), TokenizeError> {
    match expr {
        Expr::Var(i) => {
            if (*i as usize) >= MAX_VAR {
                return Err(TokenizeError::VarOutOfRange(*i));
            }
            out.push(Token::Var(*i));
        }
        Expr::Int(n) => {
            if !(INT_MIN..=INT_MAX).contains(n) {
                return Err(TokenizeError::IntOutOfRange(*n));
            }
            out.push(Token::Int(*n));
        }
        Expr::Bool(false) => out.push(Token::BoolFalse),
        Expr::Bool(true) => out.push(Token::BoolTrue),
        Expr::Lam(arg_ty, body) => {
            out.push(Token::Lam);
            tokenize_type(arg_ty, out);
            env.push(arg_ty.clone());
            let res = tokenize_into(body, env, out);
            env.pop();
            res?;
        }
        Expr::App(func, arg) => {
            let arg_ty = type_check(arg, env)?;
            out.push(Token::App);
            tokenize_type(&arg_ty, out);
            tokenize_into(func, env, out)?;
            tokenize_into(arg, env, out)?;
        }
        Expr::Add(a, b) => {
            out.push(Token::Add);
            tokenize_into(a, env, out)?;
            tokenize_into(b, env, out)?;
        }
        Expr::Sub(a, b) => {
            out.push(Token::Sub);
            tokenize_into(a, env, out)?;
            tokenize_into(b, env, out)?;
        }
        Expr::Eq(a, b) => {
            out.push(Token::Eq);
            tokenize_into(a, env, out)?;
            tokenize_into(b, env, out)?;
        }
        Expr::Lt(a, b) => {
            out.push(Token::Lt);
            tokenize_into(a, env, out)?;
            tokenize_into(b, env, out)?;
        }
        Expr::If(c, t, e) => {
            out.push(Token::If);
            tokenize_into(c, env, out)?;
            tokenize_into(t, env, out)?;
            tokenize_into(e, env, out)?;
        }
    }
    Ok(())
}

/// Reconstruct an AST from a canonical prefix token stream (optionally wrapped in BOS/EOS).
pub fn detokenize(tokens: &[Token]) -> Result<Expr, TokenizeError> {
    let mut slice = tokens;
    if slice.first() == Some(&Token::Bos) {
        slice = &slice[1..];
    }
    let mut pos = 0;
    let expr = parse_expr(slice, &mut pos)?;
    if pos < slice.len() && slice[pos] == Token::Eos {
        pos += 1;
    }
    while pos < slice.len() && slice[pos] == Token::Pad {
        pos += 1;
    }
    if pos != slice.len() {
        return Err(TokenizeError::TrailingTokens(slice.len() - pos));
    }
    Ok(expr)
}

pub fn detokenize_ids(ids: &[u8]) -> Result<Expr, TokenizeError> {
    let mut toks = Vec::with_capacity(ids.len());
    for &id in ids {
        toks.push(Token::from_id(id).ok_or(TokenizeError::UnknownTokenId(id))?);
    }
    detokenize(&toks)
}

fn parse_type(tokens: &[Token], pos: &mut usize) -> Result<Type, TokenizeError> {
    let tok = *tokens.get(*pos).ok_or(TokenizeError::UnexpectedEof)?;
    *pos += 1;
    match tok {
        Token::TInt => Ok(Type::Int),
        Token::TBool => Ok(Type::Bool),
        Token::TArrow => {
            let a = parse_type(tokens, pos)?;
            let b = parse_type(tokens, pos)?;
            Ok(Type::arrow(a, b))
        }
        other => Err(TokenizeError::UnexpectedToken {
            expected: "type",
            found: other,
        }),
    }
}

fn parse_expr(tokens: &[Token], pos: &mut usize) -> Result<Expr, TokenizeError> {
    let tok = *tokens.get(*pos).ok_or(TokenizeError::UnexpectedEof)?;
    *pos += 1;
    match tok {
        Token::Var(i) => Ok(Expr::Var(i)),
        Token::Int(n) => Ok(Expr::Int(n)),
        Token::BoolFalse => Ok(Expr::Bool(false)),
        Token::BoolTrue => Ok(Expr::Bool(true)),
        Token::Lam => {
            let arg_ty = parse_type(tokens, pos)?;
            let body = parse_expr(tokens, pos)?;
            Ok(Expr::lam(arg_ty, body))
        }
        Token::App => {
            let _arg_ty = parse_type(tokens, pos)?;
            let func = parse_expr(tokens, pos)?;
            let arg = parse_expr(tokens, pos)?;
            Ok(Expr::app(func, arg))
        }
        Token::Add => {
            let a = parse_expr(tokens, pos)?;
            let b = parse_expr(tokens, pos)?;
            Ok(Expr::add(a, b))
        }
        Token::Sub => {
            let a = parse_expr(tokens, pos)?;
            let b = parse_expr(tokens, pos)?;
            Ok(Expr::sub(a, b))
        }
        Token::Eq => {
            let a = parse_expr(tokens, pos)?;
            let b = parse_expr(tokens, pos)?;
            Ok(Expr::eq(a, b))
        }
        Token::Lt => {
            let a = parse_expr(tokens, pos)?;
            let b = parse_expr(tokens, pos)?;
            Ok(Expr::lt(a, b))
        }
        Token::If => {
            let c = parse_expr(tokens, pos)?;
            let t = parse_expr(tokens, pos)?;
            let e = parse_expr(tokens, pos)?;
            Ok(Expr::if_expr(c, t, e))
        }
        other => Err(TokenizeError::UnexpectedToken {
            expected: "expression",
            found: other,
        }),
    }
}
