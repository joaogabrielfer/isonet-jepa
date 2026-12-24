use serde::{Deserialize, Serialize};
use std::fmt;

/// Minimum integer literal representable in the core PoC token vocabulary.
pub const INT_MIN: i32 = -16;
/// Maximum integer literal representable in the core PoC token vocabulary.
pub const INT_MAX: i32 = 16;
/// Maximum De Bruijn index supported in the core PoC token vocabulary (`0..MAX_VAR`).
pub const MAX_VAR: usize = 16;

#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Type {
    Int,
    Bool,
    Arrow(Box<Type>, Box<Type>),
}

impl Type {
    pub fn arrow(arg: Type, ret: Type) -> Self {
        Type::Arrow(Box::new(arg), Box::new(ret))
    }

    /// Number of constructors in this type tree.
    pub fn size(&self) -> usize {
        match self {
            Type::Int | Type::Bool => 1,
            Type::Arrow(a, b) => 1 + a.size() + b.size(),
        }
    }

    /// Nesting depth of arrows (`Int` and `Bool` have depth 0).
    pub fn depth(&self) -> usize {
        match self {
            Type::Int | Type::Bool => 0,
            Type::Arrow(a, b) => 1 + a.depth().max(b.depth()),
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
            Type::Arrow(a, b) => match a.as_ref() {
                Type::Arrow(_, _) => write!(f, "({a}) -> {b}"),
                _ => write!(f, "{a} -> {b}"),
            },
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Expr {
    /// De Bruijn index (`0` = innermost enclosing `Lam`).
    Var(u8),
    /// Lambda abstraction with explicit argument type.
    Lam(Type, Box<Expr>),
    /// Function application.
    App(Box<Expr>, Box<Expr>),
    /// 32-bit signed integer constant (literals in `-16..=16` for PoC tokens).
    Int(i32),
    /// Boolean constant.
    Bool(bool),
    /// Wrapping 32-bit integer addition.
    Add(Box<Expr>, Box<Expr>),
    /// Wrapping 32-bit integer subtraction.
    Sub(Box<Expr>, Box<Expr>),
    /// Integer equality (`Int -> Int -> Bool`).
    Eq(Box<Expr>, Box<Expr>),
    /// Signed 32-bit integer less-than (`Int -> Int -> Bool`).
    Lt(Box<Expr>, Box<Expr>),
    /// Conditional (`Bool -> T -> T -> T`).
    If(Box<Expr>, Box<Expr>, Box<Expr>),
}

impl Expr {
    pub fn lam(arg_ty: Type, body: Expr) -> Self {
        Expr::Lam(arg_ty, Box::new(body))
    }

    pub fn app(func: Expr, arg: Expr) -> Self {
        Expr::App(Box::new(func), Box::new(arg))
    }

    pub fn add(lhs: Expr, rhs: Expr) -> Self {
        Expr::Add(Box::new(lhs), Box::new(rhs))
    }

    pub fn sub(lhs: Expr, rhs: Expr) -> Self {
        Expr::Sub(Box::new(lhs), Box::new(rhs))
    }

    pub fn eq(lhs: Expr, rhs: Expr) -> Self {
        Expr::Eq(Box::new(lhs), Box::new(rhs))
    }

    pub fn lt(lhs: Expr, rhs: Expr) -> Self {
        Expr::Lt(Box::new(lhs), Box::new(rhs))
    }

    pub fn if_expr(cond: Expr, then_br: Expr, else_br: Expr) -> Self {
        Expr::If(Box::new(cond), Box::new(then_br), Box::new(else_br))
    }

    /// Total number of AST expression nodes.
    pub fn size(&self) -> usize {
        match self {
            Expr::Var(_) | Expr::Int(_) | Expr::Bool(_) => 1,
            Expr::Lam(_, body) => 1 + body.size(),
            Expr::App(a, b)
            | Expr::Add(a, b)
            | Expr::Sub(a, b)
            | Expr::Eq(a, b)
            | Expr::Lt(a, b) => 1 + a.size() + b.size(),
            Expr::If(c, t, e) => 1 + c.size() + t.size() + e.size(),
        }
    }

    /// AST depth (leaf nodes have depth 0).
    pub fn depth(&self) -> usize {
        match self {
            Expr::Var(_) | Expr::Int(_) | Expr::Bool(_) => 0,
            Expr::Lam(_, body) => 1 + body.depth(),
            Expr::App(a, b)
            | Expr::Add(a, b)
            | Expr::Sub(a, b)
            | Expr::Eq(a, b)
            | Expr::Lt(a, b) => 1 + a.depth().max(b.depth()),
            Expr::If(c, t, e) => 1 + c.depth().max(t.depth()).max(e.depth()),
        }
    }

    /// Returns true if the expression has no free De Bruijn variables.
    pub fn is_closed(&self) -> bool {
        self.is_closed_at(0)
    }

    fn is_closed_at(&self, binders: usize) -> bool {
        match self {
            Expr::Var(idx) => (*idx as usize) < binders,
            Expr::Int(_) | Expr::Bool(_) => true,
            Expr::Lam(_, body) => body.is_closed_at(binders + 1),
            Expr::App(a, b)
            | Expr::Add(a, b)
            | Expr::Sub(a, b)
            | Expr::Eq(a, b)
            | Expr::Lt(a, b) => a.is_closed_at(binders) && b.is_closed_at(binders),
            Expr::If(c, t, e) => {
                c.is_closed_at(binders) && t.is_closed_at(binders) && e.is_closed_at(binders)
            }
        }
    }

    /// Shift free De Bruijn indices >= `cutoff` by `delta`.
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
            Expr::Lam(ty, body) => Expr::lam(ty.clone(), body.shift(delta, cutoff + 1)),
            Expr::App(f, a) => Expr::app(f.shift(delta, cutoff), a.shift(delta, cutoff)),
            Expr::Add(a, b) => Expr::add(a.shift(delta, cutoff), b.shift(delta, cutoff)),
            Expr::Sub(a, b) => Expr::sub(a.shift(delta, cutoff), b.shift(delta, cutoff)),
            Expr::Eq(a, b) => Expr::eq(a.shift(delta, cutoff), b.shift(delta, cutoff)),
            Expr::Lt(a, b) => Expr::lt(a.shift(delta, cutoff), b.shift(delta, cutoff)),
            Expr::If(c, t, e) => Expr::if_expr(
                c.shift(delta, cutoff),
                t.shift(delta, cutoff),
                e.shift(delta, cutoff),
            ),
        }
    }

    /// Capture-avoiding De Bruijn substitution: replaces `Var(target)` with `replacement`.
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
            Expr::Lam(ty, body) => {
                Expr::lam(ty.clone(), body.subst(target + 1, &replacement.shift(1, 0)))
            }
            Expr::App(f, a) => Expr::app(
                f.subst(target, replacement),
                a.subst(target, replacement),
            ),
            Expr::Add(a, b) => Expr::add(
                a.subst(target, replacement),
                b.subst(target, replacement),
            ),
            Expr::Sub(a, b) => Expr::sub(
                a.subst(target, replacement),
                b.subst(target, replacement),
            ),
            Expr::Eq(a, b) => Expr::eq(
                a.subst(target, replacement),
                b.subst(target, replacement),
            ),
            Expr::Lt(a, b) => Expr::lt(
                a.subst(target, replacement),
                b.subst(target, replacement),
            ),
            Expr::If(c, t, e) => Expr::if_expr(
                c.subst(target, replacement),
                t.subst(target, replacement),
                e.subst(target, replacement),
            ),
        }
    }

    /// Perform beta-substitution `body[0 := arg]` with proper index shifting.
    pub fn beta_subst(body: &Expr, arg: &Expr) -> Expr {
        body.subst(0, &arg.shift(1, 0)).shift(-1, 0)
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
            Expr::Eq(a, b) => write!(f, "({a} == {b})"),
            Expr::Lt(a, b) => write!(f, "({a} < {b})"),
            Expr::If(c, t, e) => write!(f, "(if {c} then {t} else {e})"),
        }
    }
}
