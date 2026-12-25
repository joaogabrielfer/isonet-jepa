use crate::ast::{int_literal_index, Expr, Type, INT_LITERALS, INT_LITERALS_V4, MAX_VAR};
use crate::typecheck::{type_check, TypeError};
use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Fixed 128-token vocabulary (power of 2 for GPU alignment) for Milo-Core v3.
pub const VOCAB_SIZE: usize = 128;

const ID_PAD: u8 = 0;
const ID_BOS: u8 = 1;
const ID_EOS: u8 = 2;

// Types (3..=8)
const ID_T_INT: u8 = 3;
const ID_T_BOOL: u8 = 4;
const ID_T_VEC2: u8 = 5;
const ID_T_PAIR: u8 = 6;
const ID_T_OPTION: u8 = 7;
const ID_T_ARROW: u8 = 8;

// Expression constructors (9..=43)
const ID_LAM: u8 = 9;
const ID_APP: u8 = 10;
const ID_BOOL_FALSE: u8 = 11;
const ID_BOOL_TRUE: u8 = 12;
const ID_ADD: u8 = 13;
const ID_SUB: u8 = 14;
const ID_MUL: u8 = 15;
const ID_NEG: u8 = 16;
const ID_BIT_AND: u8 = 17;
const ID_BIT_OR: u8 = 18;
const ID_BIT_XOR: u8 = 19;
const ID_SHL: u8 = 20;
const ID_SHR: u8 = 21;
const ID_MIN: u8 = 22;
const ID_MAX: u8 = 23;
const ID_EQ: u8 = 24;
const ID_LT: u8 = 25;
const ID_LE: u8 = 26;
const ID_NOT: u8 = 27;
const ID_IF: u8 = 28;
const ID_PAIR: u8 = 29;
const ID_FST: u8 = 30;
const ID_SND: u8 = 31;
const ID_NONE: u8 = 32;
const ID_SOME: u8 = 33;
const ID_MATCH_OPT: u8 = 34;
const ID_VPACK: u8 = 35;
const ID_VSPLAT: u8 = 36;
const ID_VADD: u8 = 37;
const ID_VSUB: u8 = 38;
const ID_VMUL: u8 = 39;
const ID_VMIN: u8 = 40;
const ID_VMAX: u8 = 41;
const ID_VEXT0: u8 = 42;
const ID_VEXT1: u8 = 43;

// Variables (44..=59, 16 slots)
const ID_VAR_BASE: u8 = 44;
// Curated v3 i64 literals (60..=107, 48 slots)
const ID_INT_BASE: u8 = 60;
const ID_INT_END: u8 = ID_INT_BASE + INT_LITERALS.len() as u8; // 108

// Milo-Core v4 additive ops (108..=111) & real-Milo literals (112..=127)
// Preserves 100% bit-for-bit token ID compatibility with v3 checkpoints (0..=107)!
const ID_DIV: u8 = 108;
const ID_REM: u8 = 109;
const ID_NE: u8 = 110;
const ID_ABS: u8 = 111;
const ID_INT_V4_BASE: u8 = 112;
const ID_INT_V4_END: u8 = ID_INT_V4_BASE + INT_LITERALS_V4.len() as u8; // 128

#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Token {
    Pad,
    Bos,
    Eos,
    TInt,
    TBool,
    TVec2,
    TPair,
    TOption,
    TArrow,
    Lam,
    App,
    BoolFalse,
    BoolTrue,
    Add,
    Sub,
    Mul,
    Div,
    Rem,
    Neg,
    Abs,
    BitAnd,
    BitOr,
    BitXor,
    Shl,
    Shr,
    Min,
    Max,
    Eq,
    Ne,
    Lt,
    Le,
    Not,
    If,
    Pair,
    Fst,
    Snd,
    None,
    Some,
    MatchOpt,
    VPack,
    VSplat,
    VAdd,
    VSub,
    VMul,
    VMin,
    VMax,
    VExt0,
    VExt1,
    Var(u8),
    Int(i64),
}

impl Token {
    pub fn to_id(self) -> u8 {
        match self {
            Token::Pad => ID_PAD,
            Token::Bos => ID_BOS,
            Token::Eos => ID_EOS,
            Token::TInt => ID_T_INT,
            Token::TBool => ID_T_BOOL,
            Token::TVec2 => ID_T_VEC2,
            Token::TPair => ID_T_PAIR,
            Token::TOption => ID_T_OPTION,
            Token::TArrow => ID_T_ARROW,
            Token::Lam => ID_LAM,
            Token::App => ID_APP,
            Token::BoolFalse => ID_BOOL_FALSE,
            Token::BoolTrue => ID_BOOL_TRUE,
            Token::Add => ID_ADD,
            Token::Sub => ID_SUB,
            Token::Mul => ID_MUL,
            Token::Div => ID_DIV,
            Token::Rem => ID_REM,
            Token::Neg => ID_NEG,
            Token::Abs => ID_ABS,
            Token::BitAnd => ID_BIT_AND,
            Token::BitOr => ID_BIT_OR,
            Token::BitXor => ID_BIT_XOR,
            Token::Shl => ID_SHL,
            Token::Shr => ID_SHR,
            Token::Min => ID_MIN,
            Token::Max => ID_MAX,
            Token::Eq => ID_EQ,
            Token::Ne => ID_NE,
            Token::Lt => ID_LT,
            Token::Le => ID_LE,
            Token::Not => ID_NOT,
            Token::If => ID_IF,
            Token::Pair => ID_PAIR,
            Token::Fst => ID_FST,
            Token::Snd => ID_SND,
            Token::None => ID_NONE,
            Token::Some => ID_SOME,
            Token::MatchOpt => ID_MATCH_OPT,
            Token::VPack => ID_VPACK,
            Token::VSplat => ID_VSPLAT,
            Token::VAdd => ID_VADD,
            Token::VSub => ID_VSUB,
            Token::VMul => ID_VMUL,
            Token::VMin => ID_VMIN,
            Token::VMax => ID_VMAX,
            Token::VExt0 => ID_VEXT0,
            Token::VExt1 => ID_VEXT1,
            Token::Var(i) => {
                assert!((i as usize) < MAX_VAR, "Var index out of range: {i}");
                ID_VAR_BASE + i
            }
            Token::Int(n) => {
                let idx = int_literal_index(n)
                    .unwrap_or_else(|| panic!("Int literal {n} not in curated vocab"));
                if idx < INT_LITERALS.len() {
                    ID_INT_BASE + idx as u8
                } else {
                    ID_INT_V4_BASE + (idx - INT_LITERALS.len()) as u8
                }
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
            ID_T_VEC2 => Some(Token::TVec2),
            ID_T_PAIR => Some(Token::TPair),
            ID_T_OPTION => Some(Token::TOption),
            ID_T_ARROW => Some(Token::TArrow),
            ID_LAM => Some(Token::Lam),
            ID_APP => Some(Token::App),
            ID_BOOL_FALSE => Some(Token::BoolFalse),
            ID_BOOL_TRUE => Some(Token::BoolTrue),
            ID_ADD => Some(Token::Add),
            ID_SUB => Some(Token::Sub),
            ID_MUL => Some(Token::Mul),
            ID_DIV => Some(Token::Div),
            ID_REM => Some(Token::Rem),
            ID_NEG => Some(Token::Neg),
            ID_ABS => Some(Token::Abs),
            ID_BIT_AND => Some(Token::BitAnd),
            ID_BIT_OR => Some(Token::BitOr),
            ID_BIT_XOR => Some(Token::BitXor),
            ID_SHL => Some(Token::Shl),
            ID_SHR => Some(Token::Shr),
            ID_MIN => Some(Token::Min),
            ID_MAX => Some(Token::Max),
            ID_EQ => Some(Token::Eq),
            ID_NE => Some(Token::Ne),
            ID_LT => Some(Token::Lt),
            ID_LE => Some(Token::Le),
            ID_NOT => Some(Token::Not),
            ID_IF => Some(Token::If),
            ID_PAIR => Some(Token::Pair),
            ID_FST => Some(Token::Fst),
            ID_SND => Some(Token::Snd),
            ID_NONE => Some(Token::None),
            ID_SOME => Some(Token::Some),
            ID_MATCH_OPT => Some(Token::MatchOpt),
            ID_VPACK => Some(Token::VPack),
            ID_VSPLAT => Some(Token::VSplat),
            ID_VADD => Some(Token::VAdd),
            ID_VSUB => Some(Token::VSub),
            ID_VMUL => Some(Token::VMul),
            ID_VMIN => Some(Token::VMin),
            ID_VMAX => Some(Token::VMax),
            ID_VEXT0 => Some(Token::VExt0),
            ID_VEXT1 => Some(Token::VExt1),
            i if (ID_VAR_BASE..ID_INT_BASE).contains(&i) => Some(Token::Var(i - ID_VAR_BASE)),
            i if (ID_INT_BASE..ID_INT_END).contains(&i) => {
                Some(Token::Int(INT_LITERALS[(i - ID_INT_BASE) as usize]))
            }
            i if (ID_INT_V4_BASE..ID_INT_V4_END).contains(&i) => {
                Some(Token::Int(INT_LITERALS_V4[(i - ID_INT_V4_BASE) as usize]))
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
    #[error("integer literal {0} not in Milo-Core curated literal table")]
    IntOutOfRange(i64),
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
        Type::Vec2 => out.push(Token::TVec2),
        Type::Pair(a, b) => {
            out.push(Token::TPair);
            tokenize_type(a, out);
            tokenize_type(b, out);
        }
        Type::Option(t) => {
            out.push(Token::TOption);
            tokenize_type(t, out);
        }
        Type::Arrow(a, b) => {
            out.push(Token::TArrow);
            tokenize_type(a, out);
            tokenize_type(b, out);
        }
    }
}

/// Linearize a well-typed Milo-Core AST into its canonical prefix token stream.
///
/// Elimination forms whose child type isn't fixed by the expected output type (`App`, `Fst`,
/// `Snd`, `MatchOpt`) inline the minimal witness type token right after the op so top-down
/// type-masked decoding remains 100% local and unambiguous.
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
            if int_literal_index(*n).is_none() {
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
        Expr::Add(a, b) => tok_bin(Token::Add, a, b, env, out)?,
        Expr::Sub(a, b) => tok_bin(Token::Sub, a, b, env, out)?,
        Expr::Mul(a, b) => tok_bin(Token::Mul, a, b, env, out)?,
        Expr::Div(a, b) => tok_bin(Token::Div, a, b, env, out)?,
        Expr::Rem(a, b) => tok_bin(Token::Rem, a, b, env, out)?,
        Expr::Neg(a) => tok_un(Token::Neg, a, env, out)?,
        Expr::Abs(a) => tok_un(Token::Abs, a, env, out)?,
        Expr::BitAnd(a, b) => tok_bin(Token::BitAnd, a, b, env, out)?,
        Expr::BitOr(a, b) => tok_bin(Token::BitOr, a, b, env, out)?,
        Expr::BitXor(a, b) => tok_bin(Token::BitXor, a, b, env, out)?,
        Expr::Shl(a, b) => tok_bin(Token::Shl, a, b, env, out)?,
        Expr::Shr(a, b) => tok_bin(Token::Shr, a, b, env, out)?,
        Expr::Min(a, b) => tok_bin(Token::Min, a, b, env, out)?,
        Expr::Max(a, b) => tok_bin(Token::Max, a, b, env, out)?,
        Expr::Eq(a, b) => tok_bin(Token::Eq, a, b, env, out)?,
        Expr::Ne(a, b) => tok_bin(Token::Ne, a, b, env, out)?,
        Expr::Lt(a, b) => tok_bin(Token::Lt, a, b, env, out)?,
        Expr::Le(a, b) => tok_bin(Token::Le, a, b, env, out)?,
        Expr::Not(a) => tok_un(Token::Not, a, env, out)?,
        Expr::If(c, t, e) => {
            out.push(Token::If);
            tokenize_into(c, env, out)?;
            tokenize_into(t, env, out)?;
            tokenize_into(e, env, out)?;
        }
        Expr::Pair(a, b) => tok_bin(Token::Pair, a, b, env, out)?,
        Expr::Fst(p) => {
            let Type::Pair(_, snd_ty) = type_check(p, env)? else {
                return Err(TokenizeError::Type(TypeError::NotAPair {
                    context: "fst",
                    found: type_check(p, env)?,
                }));
            };
            out.push(Token::Fst);
            tokenize_type(&snd_ty, out);
            tokenize_into(p, env, out)?;
        }
        Expr::Snd(p) => {
            let Type::Pair(fst_ty, _) = type_check(p, env)? else {
                return Err(TokenizeError::Type(TypeError::NotAPair {
                    context: "snd",
                    found: type_check(p, env)?,
                }));
            };
            out.push(Token::Snd);
            tokenize_type(&fst_ty, out);
            tokenize_into(p, env, out)?;
        }
        Expr::None(inner_ty) => {
            out.push(Token::None);
            tokenize_type(inner_ty, out);
        }
        Expr::Some(x) => tok_un(Token::Some, x, env, out)?,
        Expr::MatchOpt(opt, none_br, some_fn) => {
            let Type::Option(inner_ty) = type_check(opt, env)? else {
                return Err(TokenizeError::Type(TypeError::NotAnOption {
                    found: type_check(opt, env)?,
                }));
            };
            out.push(Token::MatchOpt);
            tokenize_type(&inner_ty, out);
            tokenize_into(opt, env, out)?;
            tokenize_into(none_br, env, out)?;
            tokenize_into(some_fn, env, out)?;
        }
        Expr::VPack(a, b) => tok_bin(Token::VPack, a, b, env, out)?,
        Expr::VSplat(a) => tok_un(Token::VSplat, a, env, out)?,
        Expr::VAdd(a, b) => tok_bin(Token::VAdd, a, b, env, out)?,
        Expr::VSub(a, b) => tok_bin(Token::VSub, a, b, env, out)?,
        Expr::VMul(a, b) => tok_bin(Token::VMul, a, b, env, out)?,
        Expr::VMin(a, b) => tok_bin(Token::VMin, a, b, env, out)?,
        Expr::VMax(a, b) => tok_bin(Token::VMax, a, b, env, out)?,
        Expr::VExt0(a) => tok_un(Token::VExt0, a, env, out)?,
        Expr::VExt1(a) => tok_un(Token::VExt1, a, env, out)?,
    }
    Ok(())
}

fn tok_un(
    tok: Token,
    a: &Expr,
    env: &mut Vec<Type>,
    out: &mut Vec<Token>,
) -> Result<(), TokenizeError> {
    out.push(tok);
    tokenize_into(a, env, out)
}

fn tok_bin(
    tok: Token,
    a: &Expr,
    b: &Expr,
    env: &mut Vec<Type>,
    out: &mut Vec<Token>,
) -> Result<(), TokenizeError> {
    out.push(tok);
    tokenize_into(a, env, out)?;
    tokenize_into(b, env, out)
}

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
        Token::TVec2 => Ok(Type::Vec2),
        Token::TPair => {
            let a = parse_type(tokens, pos)?;
            let b = parse_type(tokens, pos)?;
            Ok(Type::pair(a, b))
        }
        Token::TOption => Ok(Type::option(parse_type(tokens, pos)?)),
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
            let ty = parse_type(tokens, pos)?;
            let body = parse_expr(tokens, pos)?;
            Ok(Expr::lam(ty, body))
        }
        Token::App => {
            let _arg_ty = parse_type(tokens, pos)?;
            let f = parse_expr(tokens, pos)?;
            let a = parse_expr(tokens, pos)?;
            Ok(Expr::app(f, a))
        }
        Token::Add => Ok(Expr::add(parse_expr(tokens, pos)?, parse_expr(tokens, pos)?)),
        Token::Sub => Ok(Expr::sub(parse_expr(tokens, pos)?, parse_expr(tokens, pos)?)),
        Token::Mul => Ok(Expr::mul(parse_expr(tokens, pos)?, parse_expr(tokens, pos)?)),
        Token::Div => Ok(Expr::div(parse_expr(tokens, pos)?, parse_expr(tokens, pos)?)),
        Token::Rem => Ok(Expr::rem(parse_expr(tokens, pos)?, parse_expr(tokens, pos)?)),
        Token::Neg => Ok(Expr::neg(parse_expr(tokens, pos)?)),
        Token::Abs => Ok(Expr::abs(parse_expr(tokens, pos)?)),
        Token::BitAnd => Ok(Expr::bit_and(parse_expr(tokens, pos)?, parse_expr(tokens, pos)?)),
        Token::BitOr => Ok(Expr::bit_or(parse_expr(tokens, pos)?, parse_expr(tokens, pos)?)),
        Token::BitXor => Ok(Expr::bit_xor(parse_expr(tokens, pos)?, parse_expr(tokens, pos)?)),
        Token::Shl => Ok(Expr::shl(parse_expr(tokens, pos)?, parse_expr(tokens, pos)?)),
        Token::Shr => Ok(Expr::shr(parse_expr(tokens, pos)?, parse_expr(tokens, pos)?)),
        Token::Min => Ok(Expr::min_expr(parse_expr(tokens, pos)?, parse_expr(tokens, pos)?)),
        Token::Max => Ok(Expr::max_expr(parse_expr(tokens, pos)?, parse_expr(tokens, pos)?)),
        Token::Eq => Ok(Expr::eq(parse_expr(tokens, pos)?, parse_expr(tokens, pos)?)),
        Token::Ne => Ok(Expr::ne(parse_expr(tokens, pos)?, parse_expr(tokens, pos)?)),
        Token::Lt => Ok(Expr::lt(parse_expr(tokens, pos)?, parse_expr(tokens, pos)?)),
        Token::Le => Ok(Expr::le(parse_expr(tokens, pos)?, parse_expr(tokens, pos)?)),
        Token::Not => Ok(Expr::not_expr(parse_expr(tokens, pos)?)),
        Token::If => Ok(Expr::if_expr(
            parse_expr(tokens, pos)?,
            parse_expr(tokens, pos)?,
            parse_expr(tokens, pos)?,
        )),
        Token::Pair => Ok(Expr::pair(parse_expr(tokens, pos)?, parse_expr(tokens, pos)?)),
        Token::Fst => {
            let _snd_ty = parse_type(tokens, pos)?;
            Ok(Expr::fst(parse_expr(tokens, pos)?))
        }
        Token::Snd => {
            let _fst_ty = parse_type(tokens, pos)?;
            Ok(Expr::snd(parse_expr(tokens, pos)?))
        }
        Token::None => Ok(Expr::none(parse_type(tokens, pos)?)),
        Token::Some => Ok(Expr::some(parse_expr(tokens, pos)?)),
        Token::MatchOpt => {
            let _inner_ty = parse_type(tokens, pos)?;
            let opt = parse_expr(tokens, pos)?;
            let none_br = parse_expr(tokens, pos)?;
            let some_fn = parse_expr(tokens, pos)?;
            Ok(Expr::match_opt(opt, none_br, some_fn))
        }
        Token::VPack => Ok(Expr::vpack(parse_expr(tokens, pos)?, parse_expr(tokens, pos)?)),
        Token::VSplat => Ok(Expr::vsplat(parse_expr(tokens, pos)?)),
        Token::VAdd => Ok(Expr::vadd(parse_expr(tokens, pos)?, parse_expr(tokens, pos)?)),
        Token::VSub => Ok(Expr::vsub(parse_expr(tokens, pos)?, parse_expr(tokens, pos)?)),
        Token::VMul => Ok(Expr::vmul(parse_expr(tokens, pos)?, parse_expr(tokens, pos)?)),
        Token::VMin => Ok(Expr::vmin(parse_expr(tokens, pos)?, parse_expr(tokens, pos)?)),
        Token::VMax => Ok(Expr::vmax(parse_expr(tokens, pos)?, parse_expr(tokens, pos)?)),
        Token::VExt0 => Ok(Expr::vext0(parse_expr(tokens, pos)?)),
        Token::VExt1 => Ok(Expr::vext1(parse_expr(tokens, pos)?)),
        other => Err(TokenizeError::UnexpectedToken {
            expected: "expression",
            found: other,
        }),
    }
}
