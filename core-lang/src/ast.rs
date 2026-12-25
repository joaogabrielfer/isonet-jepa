use serde::{Deserialize, Serialize};
use std::fmt;

/// Maximum De Bruijn index supported in the Milo-Core v3 token vocabulary (`0..MAX_VAR`).
pub const MAX_VAR: usize = 16;

/// Curated 48-element v3 64-bit integer literal vocabulary (token IDs `60..=107`).
pub const INT_LITERALS: [i64; 48] = [
    -16, -15, -14, -13, -12, -11, -10, -9, -8, -7, -6, -5, -4, -3, -2, -1,
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16,
    31, 32, 63, 64, 100, 127, 128, 255, 256, 512, 1000, 1024, 4096, 65535, 65536,
];

/// Additional 16 real-Milo integer literals added in Milo-Core v4 (token IDs `112..=127`),
/// covering >62% of out-of-vocab literals across the 200-program Milo corpus while keeping
/// all v3 token IDs `0..=107` bit-for-bit identical and `VOCAB_SIZE = 128`.
pub const INT_LITERALS_V4: [i64; 16] = [
    24, 48, 57, 65, 90, 97, 122, 2048,
    16384, 32767, 32768, 16_777_216, 2_147_483_647, 2_147_483_648, 4_294_967_295, 4_294_967_296,
];

/// Return the literal table index (`0..48` for v3 literals, `48..64` for v4 literals).
#[inline]
pub fn int_literal_index(n: i64) -> Option<usize> {
    if (-16..=16).contains(&n) {
        Some((n + 16) as usize)
    } else if let Ok(i) = INT_LITERALS[33..].binary_search(&n) {
        Some(i + 33)
    } else {
        INT_LITERALS_V4.binary_search(&n).ok().map(|i| 48 + i)
    }
}

/// Look up an integer literal by its combined table index (`0..64`).
#[inline]
pub fn int_literal_at(idx: usize) -> Option<i64> {
    if idx < INT_LITERALS.len() {
        Some(INT_LITERALS[idx])
    } else {
        INT_LITERALS_V4.get(idx - INT_LITERALS.len()).copied()
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Type {
    /// 64-bit signed two's-complement integer (matches Milo `Int` and Cranelift `I64`).
    Int,
    Bool,
    /// Native 128-bit 2-lane `i64x2` SIMD vector (matches Cranelift `I64X2` on SSE2/NEON).
    Vec2,
    /// Product type (models Milo tuples & 2-field structs).
    Pair(Box<Type>, Box<Type>),
    /// Optional value (models Milo `Option T ::= Some T | None`).
    Option(Box<Type>),
    /// Function type.
    Arrow(Box<Type>, Box<Type>),
}

impl Type {
    pub fn pair(a: Type, b: Type) -> Self {
        Type::Pair(Box::new(a), Box::new(b))
    }

    pub fn option(t: Type) -> Self {
        Type::Option(Box::new(t))
    }

    pub fn arrow(arg: Type, ret: Type) -> Self {
        Type::Arrow(Box::new(arg), Box::new(ret))
    }

    pub fn size(&self) -> usize {
        match self {
            Type::Int | Type::Bool | Type::Vec2 => 1,
            Type::Option(t) => 1 + t.size(),
            Type::Pair(a, b) | Type::Arrow(a, b) => 1 + a.size() + b.size(),
        }
    }

    pub fn depth(&self) -> usize {
        match self {
            Type::Int | Type::Bool | Type::Vec2 => 0,
            Type::Option(t) => 1 + t.depth(),
            Type::Pair(a, b) | Type::Arrow(a, b) => 1 + a.depth().max(b.depth()),
        }
    }

    /// Split a curried function type `A1 -> A2 -> ... -> R` into `(args, ret)`.
    pub fn split_arrows(&self) -> (Vec<Type>, Type) {
        let mut args = Vec::new();
        let mut cur = self;
        while let Type::Arrow(a, b) = cur {
            args.push((**a).clone());
            cur = b;
        }
        (args, cur.clone())
    }
}

impl fmt::Display for Type {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Type::Int => write!(f, "Int"),
            Type::Bool => write!(f, "Bool"),
            Type::Vec2 => write!(f, "Vec2"),
            Type::Pair(a, b) => write!(f, "({a}, {b})"),
            Type::Option(t) => write!(f, "Option<{t}>"),
            Type::Arrow(a, b) => match a.as_ref() {
                Type::Arrow(_, _) => write!(f, "({a}) -> {b}"),
                _ => write!(f, "{a} -> {b}"),
            },
        }
    }
}

/// Milo-Core v3 AST: pure, total, De Bruijn typed lambda calculus with 64-bit arithmetic,
/// bitwise ops, branchless min/max, tuples/Option deforestation, and native `i64x2` SIMD.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Expr {
    // Core lambda calculus
    Var(u8),
    Lam(Type, Box<Expr>),
    App(Box<Expr>, Box<Expr>),

    // Scalars
    Int(i64),
    Bool(bool),

    // 64-bit integer arithmetic & bitwise (wrapping / masked-shift total semantics)
    Add(Box<Expr>, Box<Expr>),
    Sub(Box<Expr>, Box<Expr>),
    Mul(Box<Expr>, Box<Expr>),
    Div(Box<Expr>, Box<Expr>),
    Rem(Box<Expr>, Box<Expr>),
    Neg(Box<Expr>),
    Abs(Box<Expr>),
    BitAnd(Box<Expr>, Box<Expr>),
    BitOr(Box<Expr>, Box<Expr>),
    BitXor(Box<Expr>, Box<Expr>),
    Shl(Box<Expr>, Box<Expr>),
    Shr(Box<Expr>, Box<Expr>),
    Min(Box<Expr>, Box<Expr>),
    Max(Box<Expr>, Box<Expr>),

    // Comparisons & control
    Eq(Box<Expr>, Box<Expr>),
    Ne(Box<Expr>, Box<Expr>),
    Lt(Box<Expr>, Box<Expr>),
    Le(Box<Expr>, Box<Expr>),
    Not(Box<Expr>),
    If(Box<Expr>, Box<Expr>, Box<Expr>),

    // Algebraic data (tuple & Option deforestation)
    Pair(Box<Expr>, Box<Expr>),
    Fst(Box<Expr>),
    Snd(Box<Expr>),
    None(Type),
    Some(Box<Expr>),
    /// `MatchOpt(opt: Option<T>, none_br: R, some_fn: T -> R) -> R`
    MatchOpt(Box<Expr>, Box<Expr>, Box<Expr>),

    // Native 128-bit `i64x2` SIMD
    VPack(Box<Expr>, Box<Expr>),
    VSplat(Box<Expr>),
    VAdd(Box<Expr>, Box<Expr>),
    VSub(Box<Expr>, Box<Expr>),
    VMul(Box<Expr>, Box<Expr>),
    VMin(Box<Expr>, Box<Expr>),
    VMax(Box<Expr>, Box<Expr>),
    VExt0(Box<Expr>),
    VExt1(Box<Expr>),
}

impl Expr {
    pub fn lam(arg_ty: Type, body: Expr) -> Self {
        Expr::Lam(arg_ty, Box::new(body))
    }
    pub fn app(func: Expr, arg: Expr) -> Self {
        Expr::App(Box::new(func), Box::new(arg))
    }
    pub fn add(a: Expr, b: Expr) -> Self {
        Expr::Add(Box::new(a), Box::new(b))
    }
    pub fn sub(a: Expr, b: Expr) -> Self {
        Expr::Sub(Box::new(a), Box::new(b))
    }
    pub fn mul(a: Expr, b: Expr) -> Self {
        Expr::Mul(Box::new(a), Box::new(b))
    }
    pub fn div(a: Expr, b: Expr) -> Self {
        Expr::Div(Box::new(a), Box::new(b))
    }
    pub fn rem(a: Expr, b: Expr) -> Self {
        Expr::Rem(Box::new(a), Box::new(b))
    }
    pub fn neg(a: Expr) -> Self {
        Expr::Neg(Box::new(a))
    }
    pub fn abs(a: Expr) -> Self {
        Expr::Abs(Box::new(a))
    }
    pub fn bit_and(a: Expr, b: Expr) -> Self {
        Expr::BitAnd(Box::new(a), Box::new(b))
    }
    pub fn bit_or(a: Expr, b: Expr) -> Self {
        Expr::BitOr(Box::new(a), Box::new(b))
    }
    pub fn bit_xor(a: Expr, b: Expr) -> Self {
        Expr::BitXor(Box::new(a), Box::new(b))
    }
    pub fn shl(a: Expr, b: Expr) -> Self {
        Expr::Shl(Box::new(a), Box::new(b))
    }
    pub fn shr(a: Expr, b: Expr) -> Self {
        Expr::Shr(Box::new(a), Box::new(b))
    }
    pub fn min_expr(a: Expr, b: Expr) -> Self {
        Expr::Min(Box::new(a), Box::new(b))
    }
    pub fn max_expr(a: Expr, b: Expr) -> Self {
        Expr::Max(Box::new(a), Box::new(b))
    }
    pub fn eq(a: Expr, b: Expr) -> Self {
        Expr::Eq(Box::new(a), Box::new(b))
    }
    pub fn ne(a: Expr, b: Expr) -> Self {
        Expr::Ne(Box::new(a), Box::new(b))
    }
    pub fn lt(a: Expr, b: Expr) -> Self {
        Expr::Lt(Box::new(a), Box::new(b))
    }
    pub fn le(a: Expr, b: Expr) -> Self {
        Expr::Le(Box::new(a), Box::new(b))
    }
    pub fn not_expr(a: Expr) -> Self {
        Expr::Not(Box::new(a))
    }
    pub fn if_expr(c: Expr, t: Expr, e: Expr) -> Self {
        Expr::If(Box::new(c), Box::new(t), Box::new(e))
    }
    pub fn pair(a: Expr, b: Expr) -> Self {
        Expr::Pair(Box::new(a), Box::new(b))
    }
    pub fn fst(p: Expr) -> Self {
        Expr::Fst(Box::new(p))
    }
    pub fn snd(p: Expr) -> Self {
        Expr::Snd(Box::new(p))
    }
    pub fn none(ty: Type) -> Self {
        Expr::None(ty)
    }
    pub fn some(x: Expr) -> Self {
        Expr::Some(Box::new(x))
    }
    pub fn match_opt(opt: Expr, none_br: Expr, some_fn: Expr) -> Self {
        Expr::MatchOpt(Box::new(opt), Box::new(none_br), Box::new(some_fn))
    }
    pub fn vpack(a: Expr, b: Expr) -> Self {
        Expr::VPack(Box::new(a), Box::new(b))
    }
    pub fn vsplat(a: Expr) -> Self {
        Expr::VSplat(Box::new(a))
    }
    pub fn vadd(a: Expr, b: Expr) -> Self {
        Expr::VAdd(Box::new(a), Box::new(b))
    }
    pub fn vsub(a: Expr, b: Expr) -> Self {
        Expr::VSub(Box::new(a), Box::new(b))
    }
    pub fn vmul(a: Expr, b: Expr) -> Self {
        Expr::VMul(Box::new(a), Box::new(b))
    }
    pub fn vmin(a: Expr, b: Expr) -> Self {
        Expr::VMin(Box::new(a), Box::new(b))
    }
    pub fn vmax(a: Expr, b: Expr) -> Self {
        Expr::VMax(Box::new(a), Box::new(b))
    }
    pub fn vext0(v: Expr) -> Self {
        Expr::VExt0(Box::new(v))
    }
    pub fn vext1(v: Expr) -> Self {
        Expr::VExt1(Box::new(v))
    }

    pub fn size(&self) -> usize {
        match self {
            Expr::Var(_) | Expr::Int(_) | Expr::Bool(_) | Expr::None(_) => 1,
            Expr::Lam(_, a)
            | Expr::Neg(a)
            | Expr::Abs(a)
            | Expr::Not(a)
            | Expr::Fst(a)
            | Expr::Snd(a)
            | Expr::Some(a)
            | Expr::VSplat(a)
            | Expr::VExt0(a)
            | Expr::VExt1(a) => 1 + a.size(),
            Expr::App(a, b)
            | Expr::Add(a, b)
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
            | Expr::Max(a, b)
            | Expr::Eq(a, b)
            | Expr::Ne(a, b)
            | Expr::Lt(a, b)
            | Expr::Le(a, b)
            | Expr::Pair(a, b)
            | Expr::VPack(a, b)
            | Expr::VAdd(a, b)
            | Expr::VSub(a, b)
            | Expr::VMul(a, b)
            | Expr::VMin(a, b)
            | Expr::VMax(a, b) => 1 + a.size() + b.size(),
            Expr::If(a, b, c) | Expr::MatchOpt(a, b, c) => 1 + a.size() + b.size() + c.size(),
        }
    }

    pub fn depth(&self) -> usize {
        match self {
            Expr::Var(_) | Expr::Int(_) | Expr::Bool(_) | Expr::None(_) => 0,
            Expr::Lam(_, a)
            | Expr::Neg(a)
            | Expr::Abs(a)
            | Expr::Not(a)
            | Expr::Fst(a)
            | Expr::Snd(a)
            | Expr::Some(a)
            | Expr::VSplat(a)
            | Expr::VExt0(a)
            | Expr::VExt1(a) => 1 + a.depth(),
            Expr::App(a, b)
            | Expr::Add(a, b)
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
            | Expr::Max(a, b)
            | Expr::Eq(a, b)
            | Expr::Ne(a, b)
            | Expr::Lt(a, b)
            | Expr::Le(a, b)
            | Expr::Pair(a, b)
            | Expr::VPack(a, b)
            | Expr::VAdd(a, b)
            | Expr::VSub(a, b)
            | Expr::VMul(a, b)
            | Expr::VMin(a, b)
            | Expr::VMax(a, b) => 1 + a.depth().max(b.depth()),
            Expr::If(a, b, c) | Expr::MatchOpt(a, b, c) => {
                1 + a.depth().max(b.depth()).max(c.depth())
            }
        }
    }

    pub fn is_closed(&self) -> bool {
        self.is_closed_at(0)
    }

    fn is_closed_at(&self, binders: usize) -> bool {
        match self {
            Expr::Var(idx) => (*idx as usize) < binders,
            Expr::Int(_) | Expr::Bool(_) | Expr::None(_) => true,
            Expr::Lam(_, body) => body.is_closed_at(binders + 1),
            Expr::Neg(a)
            | Expr::Abs(a)
            | Expr::Not(a)
            | Expr::Fst(a)
            | Expr::Snd(a)
            | Expr::Some(a)
            | Expr::VSplat(a)
            | Expr::VExt0(a)
            | Expr::VExt1(a) => a.is_closed_at(binders),
            Expr::App(a, b)
            | Expr::Add(a, b)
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
            | Expr::Max(a, b)
            | Expr::Eq(a, b)
            | Expr::Ne(a, b)
            | Expr::Lt(a, b)
            | Expr::Le(a, b)
            | Expr::Pair(a, b)
            | Expr::VPack(a, b)
            | Expr::VAdd(a, b)
            | Expr::VSub(a, b)
            | Expr::VMul(a, b)
            | Expr::VMin(a, b)
            | Expr::VMax(a, b) => a.is_closed_at(binders) && b.is_closed_at(binders),
            Expr::If(a, b, c) | Expr::MatchOpt(a, b, c) => {
                a.is_closed_at(binders) && b.is_closed_at(binders) && c.is_closed_at(binders)
            }
        }
    }

    pub fn shift(&self, delta: isize, cutoff: usize) -> Expr {
        match self {
            Expr::Var(idx) => {
                let i = *idx as usize;
                if i >= cutoff {
                    let shifted = (i as isize + delta)
                        .try_into()
                        .expect("De Bruijn index underflow/overflow during shift");
                    Expr::Var(shifted)
                } else {
                    Expr::Var(*idx)
                }
            }
            Expr::Int(n) => Expr::Int(*n),
            Expr::Bool(b) => Expr::Bool(*b),
            Expr::None(t) => Expr::None(t.clone()),
            Expr::Lam(ty, body) => Expr::lam(ty.clone(), body.shift(delta, cutoff + 1)),
            Expr::App(f, a) => Expr::app(f.shift(delta, cutoff), a.shift(delta, cutoff)),
            Expr::Add(a, b) => Expr::add(a.shift(delta, cutoff), b.shift(delta, cutoff)),
            Expr::Sub(a, b) => Expr::sub(a.shift(delta, cutoff), b.shift(delta, cutoff)),
            Expr::Mul(a, b) => Expr::mul(a.shift(delta, cutoff), b.shift(delta, cutoff)),
            Expr::Div(a, b) => Expr::div(a.shift(delta, cutoff), b.shift(delta, cutoff)),
            Expr::Rem(a, b) => Expr::rem(a.shift(delta, cutoff), b.shift(delta, cutoff)),
            Expr::Neg(a) => Expr::neg(a.shift(delta, cutoff)),
            Expr::Abs(a) => Expr::abs(a.shift(delta, cutoff)),
            Expr::BitAnd(a, b) => Expr::bit_and(a.shift(delta, cutoff), b.shift(delta, cutoff)),
            Expr::BitOr(a, b) => Expr::bit_or(a.shift(delta, cutoff), b.shift(delta, cutoff)),
            Expr::BitXor(a, b) => Expr::bit_xor(a.shift(delta, cutoff), b.shift(delta, cutoff)),
            Expr::Shl(a, b) => Expr::shl(a.shift(delta, cutoff), b.shift(delta, cutoff)),
            Expr::Shr(a, b) => Expr::shr(a.shift(delta, cutoff), b.shift(delta, cutoff)),
            Expr::Min(a, b) => Expr::min_expr(a.shift(delta, cutoff), b.shift(delta, cutoff)),
            Expr::Max(a, b) => Expr::max_expr(a.shift(delta, cutoff), b.shift(delta, cutoff)),
            Expr::Eq(a, b) => Expr::eq(a.shift(delta, cutoff), b.shift(delta, cutoff)),
            Expr::Ne(a, b) => Expr::ne(a.shift(delta, cutoff), b.shift(delta, cutoff)),
            Expr::Lt(a, b) => Expr::lt(a.shift(delta, cutoff), b.shift(delta, cutoff)),
            Expr::Le(a, b) => Expr::le(a.shift(delta, cutoff), b.shift(delta, cutoff)),
            Expr::Not(a) => Expr::not_expr(a.shift(delta, cutoff)),
            Expr::If(c, t, e) => Expr::if_expr(
                c.shift(delta, cutoff),
                t.shift(delta, cutoff),
                e.shift(delta, cutoff),
            ),
            Expr::Pair(a, b) => Expr::pair(a.shift(delta, cutoff), b.shift(delta, cutoff)),
            Expr::Fst(a) => Expr::fst(a.shift(delta, cutoff)),
            Expr::Snd(a) => Expr::snd(a.shift(delta, cutoff)),
            Expr::Some(a) => Expr::some(a.shift(delta, cutoff)),
            Expr::MatchOpt(o, n, s) => Expr::match_opt(
                o.shift(delta, cutoff),
                n.shift(delta, cutoff),
                s.shift(delta, cutoff),
            ),
            Expr::VPack(a, b) => Expr::vpack(a.shift(delta, cutoff), b.shift(delta, cutoff)),
            Expr::VSplat(a) => Expr::vsplat(a.shift(delta, cutoff)),
            Expr::VAdd(a, b) => Expr::vadd(a.shift(delta, cutoff), b.shift(delta, cutoff)),
            Expr::VSub(a, b) => Expr::vsub(a.shift(delta, cutoff), b.shift(delta, cutoff)),
            Expr::VMul(a, b) => Expr::vmul(a.shift(delta, cutoff), b.shift(delta, cutoff)),
            Expr::VMin(a, b) => Expr::vmin(a.shift(delta, cutoff), b.shift(delta, cutoff)),
            Expr::VMax(a, b) => Expr::vmax(a.shift(delta, cutoff), b.shift(delta, cutoff)),
            Expr::VExt0(a) => Expr::vext0(a.shift(delta, cutoff)),
            Expr::VExt1(a) => Expr::vext1(a.shift(delta, cutoff)),
        }
    }

    pub fn subst(&self, target: usize, replacement: &Expr) -> Expr {
        match self {
            Expr::Var(idx) => {
                if (*idx as usize) == target {
                    replacement.clone()
                } else {
                    Expr::Var(*idx)
                }
            }
            Expr::Int(n) => Expr::Int(*n),
            Expr::Bool(b) => Expr::Bool(*b),
            Expr::None(t) => Expr::None(t.clone()),
            Expr::Lam(ty, body) => {
                Expr::lam(ty.clone(), body.subst(target + 1, &replacement.shift(1, 0)))
            }
            Expr::App(f, a) => Expr::app(f.subst(target, replacement), a.subst(target, replacement)),
            Expr::Add(a, b) => Expr::add(a.subst(target, replacement), b.subst(target, replacement)),
            Expr::Sub(a, b) => Expr::sub(a.subst(target, replacement), b.subst(target, replacement)),
            Expr::Mul(a, b) => Expr::mul(a.subst(target, replacement), b.subst(target, replacement)),
            Expr::Div(a, b) => Expr::div(a.subst(target, replacement), b.subst(target, replacement)),
            Expr::Rem(a, b) => Expr::rem(a.subst(target, replacement), b.subst(target, replacement)),
            Expr::Neg(a) => Expr::neg(a.subst(target, replacement)),
            Expr::Abs(a) => Expr::abs(a.subst(target, replacement)),
            Expr::BitAnd(a, b) => Expr::bit_and(a.subst(target, replacement), b.subst(target, replacement)),
            Expr::BitOr(a, b) => Expr::bit_or(a.subst(target, replacement), b.subst(target, replacement)),
            Expr::BitXor(a, b) => Expr::bit_xor(a.subst(target, replacement), b.subst(target, replacement)),
            Expr::Shl(a, b) => Expr::shl(a.subst(target, replacement), b.subst(target, replacement)),
            Expr::Shr(a, b) => Expr::shr(a.subst(target, replacement), b.subst(target, replacement)),
            Expr::Min(a, b) => Expr::min_expr(a.subst(target, replacement), b.subst(target, replacement)),
            Expr::Max(a, b) => Expr::max_expr(a.subst(target, replacement), b.subst(target, replacement)),
            Expr::Eq(a, b) => Expr::eq(a.subst(target, replacement), b.subst(target, replacement)),
            Expr::Ne(a, b) => Expr::ne(a.subst(target, replacement), b.subst(target, replacement)),
            Expr::Lt(a, b) => Expr::lt(a.subst(target, replacement), b.subst(target, replacement)),
            Expr::Le(a, b) => Expr::le(a.subst(target, replacement), b.subst(target, replacement)),
            Expr::Not(a) => Expr::not_expr(a.subst(target, replacement)),
            Expr::If(c, t, e) => Expr::if_expr(
                c.subst(target, replacement),
                t.subst(target, replacement),
                e.subst(target, replacement),
            ),
            Expr::Pair(a, b) => Expr::pair(a.subst(target, replacement), b.subst(target, replacement)),
            Expr::Fst(a) => Expr::fst(a.subst(target, replacement)),
            Expr::Snd(a) => Expr::snd(a.subst(target, replacement)),
            Expr::Some(a) => Expr::some(a.subst(target, replacement)),
            Expr::MatchOpt(o, n, s) => Expr::match_opt(
                o.subst(target, replacement),
                n.subst(target, replacement),
                s.subst(target, replacement),
            ),
            Expr::VPack(a, b) => Expr::vpack(a.subst(target, replacement), b.subst(target, replacement)),
            Expr::VSplat(a) => Expr::vsplat(a.subst(target, replacement)),
            Expr::VAdd(a, b) => Expr::vadd(a.subst(target, replacement), b.subst(target, replacement)),
            Expr::VSub(a, b) => Expr::vsub(a.subst(target, replacement), b.subst(target, replacement)),
            Expr::VMul(a, b) => Expr::vmul(a.subst(target, replacement), b.subst(target, replacement)),
            Expr::VMin(a, b) => Expr::vmin(a.subst(target, replacement), b.subst(target, replacement)),
            Expr::VMax(a, b) => Expr::vmax(a.subst(target, replacement), b.subst(target, replacement)),
            Expr::VExt0(a) => Expr::vext0(a.subst(target, replacement)),
            Expr::VExt1(a) => Expr::vext1(a.subst(target, replacement)),
        }
    }

    pub fn beta_subst(body: &Expr, arg: &Expr) -> Expr {
        body.subst(0, &arg.shift(1, 0)).shift(-1, 0)
    }

    /// True if this expression uses any native `Vec2` SIMD primitive.
    pub fn uses_simd(&self) -> bool {
        match self {
            Expr::VPack(_, _)
            | Expr::VSplat(_)
            | Expr::VAdd(_, _)
            | Expr::VSub(_, _)
            | Expr::VMul(_, _)
            | Expr::VMin(_, _)
            | Expr::VMax(_, _)
            | Expr::VExt0(_)
            | Expr::VExt1(_) => true,
            Expr::Var(_) | Expr::Int(_) | Expr::Bool(_) | Expr::None(_) => false,
            Expr::Lam(_, a)
            | Expr::Neg(a)
            | Expr::Abs(a)
            | Expr::Not(a)
            | Expr::Fst(a)
            | Expr::Snd(a)
            | Expr::Some(a) => a.uses_simd(),
            Expr::App(a, b)
            | Expr::Add(a, b)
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
            | Expr::Max(a, b)
            | Expr::Eq(a, b)
            | Expr::Ne(a, b)
            | Expr::Lt(a, b)
            | Expr::Le(a, b)
            | Expr::Pair(a, b) => a.uses_simd() || b.uses_simd(),
            Expr::If(a, b, c) | Expr::MatchOpt(a, b, c) => {
                a.uses_simd() || b.uses_simd() || c.uses_simd()
            }
        }
    }
}

impl fmt::Display for Expr {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Expr::Var(i) => write!(f, "#{i}"),
            Expr::Lam(ty, body) => write!(f, "(λ:{ty}. {body})"),
            Expr::App(func, arg) => write!(f, "({func} {arg})"),
            Expr::Int(n) => write!(f, "{n}"),
            Expr::Bool(b) => write!(f, "{b}"),
            Expr::Add(a, b) => write!(f, "({a} + {b})"),
            Expr::Sub(a, b) => write!(f, "({a} - {b})"),
            Expr::Mul(a, b) => write!(f, "({a} * {b})"),
            Expr::Div(a, b) => write!(f, "({a} / {b})"),
            Expr::Rem(a, b) => write!(f, "({a} % {b})"),
            Expr::Neg(a) => write!(f, "(-{a})"),
            Expr::Abs(a) => write!(f, "abs({a})"),
            Expr::BitAnd(a, b) => write!(f, "({a} & {b})"),
            Expr::BitOr(a, b) => write!(f, "({a} | {b})"),
            Expr::BitXor(a, b) => write!(f, "({a} ^ {b})"),
            Expr::Shl(a, b) => write!(f, "({a} << {b})"),
            Expr::Shr(a, b) => write!(f, "({a} >> {b})"),
            Expr::Min(a, b) => write!(f, "min({a}, {b})"),
            Expr::Max(a, b) => write!(f, "max({a}, {b})"),
            Expr::Eq(a, b) => write!(f, "({a} == {b})"),
            Expr::Ne(a, b) => write!(f, "({a} != {b})"),
            Expr::Lt(a, b) => write!(f, "({a} < {b})"),
            Expr::Le(a, b) => write!(f, "({a} <= {b})"),
            Expr::Not(a) => write!(f, "(!{a})"),
            Expr::If(c, t, e) => write!(f, "(if {c} then {t} else {e})"),
            Expr::Pair(a, b) => write!(f, "({a}, {b})"),
            Expr::Fst(p) => write!(f, "fst({p})"),
            Expr::Snd(p) => write!(f, "snd({p})"),
            Expr::None(t) => write!(f, "None<{t}>"),
            Expr::Some(x) => write!(f, "Some({x})"),
            Expr::MatchOpt(o, n, s) => write!(f, "(match {o} | None => {n} | Some => {s})"),
            Expr::VPack(a, b) => write!(f, "vpack({a}, {b})"),
            Expr::VSplat(a) => write!(f, "vsplat({a})"),
            Expr::VAdd(a, b) => write!(f, "vadd({a}, {b})"),
            Expr::VSub(a, b) => write!(f, "vsub({a}, {b})"),
            Expr::VMul(a, b) => write!(f, "vmul({a}, {b})"),
            Expr::VMin(a, b) => write!(f, "vmin({a}, {b})"),
            Expr::VMax(a, b) => write!(f, "vmax({a}, {b})"),
            Expr::VExt0(v) => write!(f, "vext0({v})"),
            Expr::VExt1(v) => write!(f, "vext1({v})"),
        }
    }
}
