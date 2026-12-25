use core_lang::{check_closed, int_literal_index, tokenize, Expr, Type};
use egg::{
    define_language, rewrite, Analysis, Applier, CostFunction, DidMerge, EGraph, Extractor, Id,
    Language, RecExpr, Rewrite, Runner, Subst, Var,
};
use rand::Rng;
use std::collections::HashSet;
use std::fmt;
use std::str::FromStr;

#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct VarSym(pub u8);

impl fmt::Display for VarSym {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "#{}", self.0)
    }
}

impl FromStr for VarSym {
    type Err = String;
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        let rest = s.strip_prefix('#').ok_or_else(|| format!("expected '#<idx>', got '{s}'"))?;
        Ok(VarSym(rest.parse::<u8>().map_err(|e| e.to_string())?))
    }
}

define_language! {
    pub enum CoreLang {
        "t-int" = TInt,
        "t-bool" = TBool,
        "t-vec2" = TVec2,
        "t-pair" = TPair([Id; 2]),
        "t-opt" = TOption([Id; 1]),
        "t-arrow" = TArrow([Id; 2]),

        Var(VarSym),
        Int(i64),
        Bool(bool),

        "lam" = Lam([Id; 2]),
        "app" = App([Id; 2]),
        "add" = Add([Id; 2]),
        "sub" = Sub([Id; 2]),
        "mul" = Mul([Id; 2]),
        "div" = Div([Id; 2]),
        "rem" = Rem([Id; 2]),
        "neg" = Neg([Id; 1]),
        "abs" = Abs([Id; 1]),
        "band" = BitAnd([Id; 2]),
        "bor" = BitOr([Id; 2]),
        "bxor" = BitXor([Id; 2]),
        "shl" = Shl([Id; 2]),
        "shr" = Shr([Id; 2]),
        "min" = Min([Id; 2]),
        "max" = Max([Id; 2]),
        "eq" = Eq([Id; 2]),
        "ne" = Ne([Id; 2]),
        "lt" = Lt([Id; 2]),
        "le" = Le([Id; 2]),
        "not" = Not([Id; 1]),
        "if" = If([Id; 3]),
        "pair" = Pair([Id; 2]),
        "fst" = Fst([Id; 1]),
        "snd" = Snd([Id; 1]),
        "none" = None([Id; 1]),
        "some" = Some([Id; 1]),
        "match-opt" = MatchOpt([Id; 3]),
        "vpack" = VPack([Id; 2]),
        "vsplat" = VSplat([Id; 1]),
        "vadd" = VAdd([Id; 2]),
        "vsub" = VSub([Id; 2]),
        "vmul" = VMul([Id; 2]),
        "vmin" = VMin([Id; 2]),
        "vmax" = VMax([Id; 2]),
        "vext0" = VExt0([Id; 1]),
        "vext1" = VExt1([Id; 1]),
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum ConstVal {
    Int(i64),
    Bool(bool),
    Vec2(i64, i64),
}

#[derive(Default, Clone)]
pub struct CoreAnalysis;

impl Analysis<CoreLang> for CoreAnalysis {
    type Data = Option<ConstVal>;

    fn make(egraph: &mut EGraph<CoreLang, Self>, enode: &CoreLang) -> Self::Data {
        let x = |id: &Id| egraph[*id].data;
        match enode {
            CoreLang::Int(n) => Some(ConstVal::Int(*n)),
            CoreLang::Bool(b) => Some(ConstVal::Bool(*b)),
            CoreLang::Neg([a]) => match x(a) {
                Some(ConstVal::Int(v)) => Some(ConstVal::Int(v.wrapping_neg())),
                _ => None,
            },
            CoreLang::Abs([a]) => match x(a) {
                Some(ConstVal::Int(v)) => Some(ConstVal::Int(v.wrapping_abs())),
                _ => None,
            },
            CoreLang::Not([a]) => match x(a) {
                Some(ConstVal::Bool(b)) => Some(ConstVal::Bool(!b)),
                _ => None,
            },
            CoreLang::Add([a, b]) => match (x(a), x(b)) {
                (Some(ConstVal::Int(va)), Some(ConstVal::Int(vb))) => Some(ConstVal::Int(va.wrapping_add(vb))),
                _ => None,
            },
            CoreLang::Sub([a, b]) => match (x(a), x(b)) {
                (Some(ConstVal::Int(va)), Some(ConstVal::Int(vb))) => Some(ConstVal::Int(va.wrapping_sub(vb))),
                _ => None,
            },
            CoreLang::Mul([a, b]) => match (x(a), x(b)) {
                (Some(ConstVal::Int(va)), Some(ConstVal::Int(vb))) => Some(ConstVal::Int(va.wrapping_mul(vb))),
                _ => None,
            },
            CoreLang::Div([a, b]) => match (x(a), x(b)) {
                (Some(ConstVal::Int(va)), Some(ConstVal::Int(vb))) => {
                    va.checked_div(vb).map(ConstVal::Int)
                }
                _ => None,
            },
            CoreLang::Rem([a, b]) => match (x(a), x(b)) {
                (Some(ConstVal::Int(va)), Some(ConstVal::Int(vb))) => {
                    va.checked_rem(vb).map(ConstVal::Int)
                }
                _ => None,
            },
            CoreLang::BitAnd([a, b]) => match (x(a), x(b)) {
                (Some(ConstVal::Int(va)), Some(ConstVal::Int(vb))) => Some(ConstVal::Int(va & vb)),
                _ => None,
            },
            CoreLang::BitOr([a, b]) => match (x(a), x(b)) {
                (Some(ConstVal::Int(va)), Some(ConstVal::Int(vb))) => Some(ConstVal::Int(va | vb)),
                _ => None,
            },
            CoreLang::BitXor([a, b]) => match (x(a), x(b)) {
                (Some(ConstVal::Int(va)), Some(ConstVal::Int(vb))) => Some(ConstVal::Int(va ^ vb)),
                _ => None,
            },
            CoreLang::Shl([a, b]) => match (x(a), x(b)) {
                (Some(ConstVal::Int(va)), Some(ConstVal::Int(vb))) => {
                    Some(ConstVal::Int(va.wrapping_shl((vb & 63) as u32)))
                }
                _ => None,
            },
            CoreLang::Shr([a, b]) => match (x(a), x(b)) {
                (Some(ConstVal::Int(va)), Some(ConstVal::Int(vb))) => {
                    Some(ConstVal::Int(va.wrapping_shr((vb & 63) as u32)))
                }
                _ => None,
            },
            CoreLang::Min([a, b]) => match (x(a), x(b)) {
                (Some(ConstVal::Int(va)), Some(ConstVal::Int(vb))) => Some(ConstVal::Int(va.min(vb))),
                _ => None,
            },
            CoreLang::Max([a, b]) => match (x(a), x(b)) {
                (Some(ConstVal::Int(va)), Some(ConstVal::Int(vb))) => Some(ConstVal::Int(va.max(vb))),
                _ => None,
            },
            CoreLang::Eq([a, b]) => match (x(a), x(b)) {
                (Some(ConstVal::Int(va)), Some(ConstVal::Int(vb))) => Some(ConstVal::Bool(va == vb)),
                _ => None,
            },
            CoreLang::Ne([a, b]) => match (x(a), x(b)) {
                (Some(ConstVal::Int(va)), Some(ConstVal::Int(vb))) => Some(ConstVal::Bool(va != vb)),
                _ => None,
            },
            CoreLang::Lt([a, b]) => match (x(a), x(b)) {
                (Some(ConstVal::Int(va)), Some(ConstVal::Int(vb))) => Some(ConstVal::Bool(va < vb)),
                _ => None,
            },
            CoreLang::Le([a, b]) => match (x(a), x(b)) {
                (Some(ConstVal::Int(va)), Some(ConstVal::Int(vb))) => Some(ConstVal::Bool(va <= vb)),
                _ => None,
            },
            CoreLang::If([c, t, e]) => match x(c) {
                Some(ConstVal::Bool(true)) => x(t),
                Some(ConstVal::Bool(false)) => x(e),
                _ => None,
            },
            CoreLang::VPack([a, b]) => match (x(a), x(b)) {
                (Some(ConstVal::Int(va)), Some(ConstVal::Int(vb))) => Some(ConstVal::Vec2(va, vb)),
                _ => None,
            },
            CoreLang::VSplat([a]) => match x(a) {
                Some(ConstVal::Int(va)) => Some(ConstVal::Vec2(va, va)),
                _ => None,
            },
            CoreLang::VAdd([a, b]) => match (x(a), x(b)) {
                (Some(ConstVal::Vec2(a0, a1)), Some(ConstVal::Vec2(b0, b1))) => {
                    Some(ConstVal::Vec2(a0.wrapping_add(b0), a1.wrapping_add(b1)))
                }
                _ => None,
            },
            CoreLang::VSub([a, b]) => match (x(a), x(b)) {
                (Some(ConstVal::Vec2(a0, a1)), Some(ConstVal::Vec2(b0, b1))) => {
                    Some(ConstVal::Vec2(a0.wrapping_sub(b0), a1.wrapping_sub(b1)))
                }
                _ => None,
            },
            CoreLang::VMul([a, b]) => match (x(a), x(b)) {
                (Some(ConstVal::Vec2(a0, a1)), Some(ConstVal::Vec2(b0, b1))) => {
                    Some(ConstVal::Vec2(a0.wrapping_mul(b0), a1.wrapping_mul(b1)))
                }
                _ => None,
            },
            CoreLang::VMin([a, b]) => match (x(a), x(b)) {
                (Some(ConstVal::Vec2(a0, a1)), Some(ConstVal::Vec2(b0, b1))) => {
                    Some(ConstVal::Vec2(a0.min(b0), a1.min(b1)))
                }
                _ => None,
            },
            CoreLang::VMax([a, b]) => match (x(a), x(b)) {
                (Some(ConstVal::Vec2(a0, a1)), Some(ConstVal::Vec2(b0, b1))) => {
                    Some(ConstVal::Vec2(a0.max(b0), a1.max(b1)))
                }
                _ => None,
            },
            CoreLang::VExt0([v]) => match x(v) {
                Some(ConstVal::Vec2(a0, _)) => Some(ConstVal::Int(a0)),
                _ => None,
            },
            CoreLang::VExt1([v]) => match x(v) {
                Some(ConstVal::Vec2(_, a1)) => Some(ConstVal::Int(a1)),
                _ => None,
            },
            _ => None,
        }
    }

    fn merge(&mut self, to: &mut Self::Data, from: Self::Data) -> DidMerge {
        egg::merge_option(to, from, |a, b| {
            debug_assert_eq!(*a, b, "conflicting constant analysis values in e-class");
            DidMerge(false, false)
        })
    }

    fn modify(egraph: &mut EGraph<CoreLang, Self>, id: Id) {
        if let Some(val) = egraph[id].data {
            match val {
                ConstVal::Int(n) if int_literal_index(n).is_some() => {
                    let added = egraph.add(CoreLang::Int(n));
                    egraph.union(id, added);
                }
                ConstVal::Bool(b) => {
                    let added = egraph.add(CoreLang::Bool(b));
                    egraph.union(id, added);
                }
                ConstVal::Vec2(a, b) if a == b && int_literal_index(a).is_some() => {
                    let ia = egraph.add(CoreLang::Int(a));
                    let sp = egraph.add(CoreLang::VSplat([ia]));
                    egraph.union(id, sp);
                }
                ConstVal::Vec2(a, b)
                    if int_literal_index(a).is_some() && int_literal_index(b).is_some() =>
                {
                    let ia = egraph.add(CoreLang::Int(a));
                    let ib = egraph.add(CoreLang::Int(b));
                    let vp = egraph.add(CoreLang::VPack([ia, ib]));
                    egraph.union(id, vp);
                }
                _ => {}
            }
        }
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum RuleSet {
    Core,
    Extended,
}

fn add_type(egraph: &mut EGraph<CoreLang, CoreAnalysis>, ty: &Type) -> Id {
    match ty {
        Type::Int => egraph.add(CoreLang::TInt),
        Type::Bool => egraph.add(CoreLang::TBool),
        Type::Vec2 => egraph.add(CoreLang::TVec2),
        Type::Pair(a, b) => {
            let ia = add_type(egraph, a);
            let ib = add_type(egraph, b);
            egraph.add(CoreLang::TPair([ia, ib]))
        }
        Type::Option(t) => {
            let it = add_type(egraph, t);
            egraph.add(CoreLang::TOption([it]))
        }
        Type::Arrow(a, b) => {
            let ia = add_type(egraph, a);
            let ib = add_type(egraph, b);
            egraph.add(CoreLang::TArrow([ia, ib]))
        }
    }
}

pub fn add_expr(egraph: &mut EGraph<CoreLang, CoreAnalysis>, expr: &Expr) -> Id {
    match expr {
        Expr::Var(i) => egraph.add(CoreLang::Var(VarSym(*i))),
        Expr::Int(n) => egraph.add(CoreLang::Int(*n)),
        Expr::Bool(b) => egraph.add(CoreLang::Bool(*b)),
        Expr::Lam(ty, body) => {
            let it = add_type(egraph, ty);
            let ib = add_expr(egraph, body);
            egraph.add(CoreLang::Lam([it, ib]))
        }
        Expr::App(f, a) => {
            let rf = add_expr(egraph, f);
            let ra = add_expr(egraph, a);
            egraph.add(CoreLang::App([rf, ra]))
        }
        Expr::Add(a, b) => { let (ra, rb) = (add_expr(egraph, a), add_expr(egraph, b)); egraph.add(CoreLang::Add([ra, rb])) }
        Expr::Sub(a, b) => { let (ra, rb) = (add_expr(egraph, a), add_expr(egraph, b)); egraph.add(CoreLang::Sub([ra, rb])) }
        Expr::Mul(a, b) => { let (ra, rb) = (add_expr(egraph, a), add_expr(egraph, b)); egraph.add(CoreLang::Mul([ra, rb])) }
        Expr::Div(a, b) => { let (ra, rb) = (add_expr(egraph, a), add_expr(egraph, b)); egraph.add(CoreLang::Div([ra, rb])) }
        Expr::Rem(a, b) => { let (ra, rb) = (add_expr(egraph, a), add_expr(egraph, b)); egraph.add(CoreLang::Rem([ra, rb])) }
        Expr::Neg(a) => { let ra = add_expr(egraph, a); egraph.add(CoreLang::Neg([ra])) }
        Expr::Abs(a) => { let ra = add_expr(egraph, a); egraph.add(CoreLang::Abs([ra])) }
        Expr::BitAnd(a, b) => { let (ra, rb) = (add_expr(egraph, a), add_expr(egraph, b)); egraph.add(CoreLang::BitAnd([ra, rb])) }
        Expr::BitOr(a, b) => { let (ra, rb) = (add_expr(egraph, a), add_expr(egraph, b)); egraph.add(CoreLang::BitOr([ra, rb])) }
        Expr::BitXor(a, b) => { let (ra, rb) = (add_expr(egraph, a), add_expr(egraph, b)); egraph.add(CoreLang::BitXor([ra, rb])) }
        Expr::Shl(a, b) => { let (ra, rb) = (add_expr(egraph, a), add_expr(egraph, b)); egraph.add(CoreLang::Shl([ra, rb])) }
        Expr::Shr(a, b) => { let (ra, rb) = (add_expr(egraph, a), add_expr(egraph, b)); egraph.add(CoreLang::Shr([ra, rb])) }
        Expr::Min(a, b) => { let (ra, rb) = (add_expr(egraph, a), add_expr(egraph, b)); egraph.add(CoreLang::Min([ra, rb])) }
        Expr::Max(a, b) => { let (ra, rb) = (add_expr(egraph, a), add_expr(egraph, b)); egraph.add(CoreLang::Max([ra, rb])) }
        Expr::Eq(a, b) => { let (ra, rb) = (add_expr(egraph, a), add_expr(egraph, b)); egraph.add(CoreLang::Eq([ra, rb])) }
        Expr::Ne(a, b) => { let (ra, rb) = (add_expr(egraph, a), add_expr(egraph, b)); egraph.add(CoreLang::Ne([ra, rb])) }
        Expr::Lt(a, b) => { let (ra, rb) = (add_expr(egraph, a), add_expr(egraph, b)); egraph.add(CoreLang::Lt([ra, rb])) }
        Expr::Le(a, b) => { let (ra, rb) = (add_expr(egraph, a), add_expr(egraph, b)); egraph.add(CoreLang::Le([ra, rb])) }
        Expr::Not(a) => { let ra = add_expr(egraph, a); egraph.add(CoreLang::Not([ra])) }
        Expr::If(c, t, e) => { let (rc, rt, re) = (add_expr(egraph, c), add_expr(egraph, t), add_expr(egraph, e)); egraph.add(CoreLang::If([rc, rt, re])) }
        Expr::Pair(a, b) => { let (ra, rb) = (add_expr(egraph, a), add_expr(egraph, b)); egraph.add(CoreLang::Pair([ra, rb])) }
        Expr::Fst(p) => { let rp = add_expr(egraph, p); egraph.add(CoreLang::Fst([rp])) }
        Expr::Snd(p) => { let rp = add_expr(egraph, p); egraph.add(CoreLang::Snd([rp])) }
        Expr::None(t) => { let it = add_type(egraph, t); egraph.add(CoreLang::None([it])) }
        Expr::Some(x) => { let rx = add_expr(egraph, x); egraph.add(CoreLang::Some([rx])) }
        Expr::MatchOpt(o, n, s) => { let (ro, rn, rs) = (add_expr(egraph, o), add_expr(egraph, n), add_expr(egraph, s)); egraph.add(CoreLang::MatchOpt([ro, rn, rs])) }
        Expr::VPack(a, b) => { let (ra, rb) = (add_expr(egraph, a), add_expr(egraph, b)); egraph.add(CoreLang::VPack([ra, rb])) }
        Expr::VSplat(a) => { let ra = add_expr(egraph, a); egraph.add(CoreLang::VSplat([ra])) }
        Expr::VAdd(a, b) => { let (ra, rb) = (add_expr(egraph, a), add_expr(egraph, b)); egraph.add(CoreLang::VAdd([ra, rb])) }
        Expr::VSub(a, b) => { let (ra, rb) = (add_expr(egraph, a), add_expr(egraph, b)); egraph.add(CoreLang::VSub([ra, rb])) }
        Expr::VMul(a, b) => { let (ra, rb) = (add_expr(egraph, a), add_expr(egraph, b)); egraph.add(CoreLang::VMul([ra, rb])) }
        Expr::VMin(a, b) => { let (ra, rb) = (add_expr(egraph, a), add_expr(egraph, b)); egraph.add(CoreLang::VMin([ra, rb])) }
        Expr::VMax(a, b) => { let (ra, rb) = (add_expr(egraph, a), add_expr(egraph, b)); egraph.add(CoreLang::VMax([ra, rb])) }
        Expr::VExt0(a) => { let ra = add_expr(egraph, a); egraph.add(CoreLang::VExt0([ra])) }
        Expr::VExt1(a) => { let ra = add_expr(egraph, a); egraph.add(CoreLang::VExt1([ra])) }
    }
}

pub fn expr_to_recexpr(expr: &Expr) -> RecExpr<CoreLang> {
    let mut rec = RecExpr::default();
    push_expr(&mut rec, expr);
    rec
}

fn push_type(rec: &mut RecExpr<CoreLang>, ty: &Type) -> Id {
    match ty {
        Type::Int => rec.add(CoreLang::TInt),
        Type::Bool => rec.add(CoreLang::TBool),
        Type::Vec2 => rec.add(CoreLang::TVec2),
        Type::Pair(a, b) => {
            let ia = push_type(rec, a);
            let ib = push_type(rec, b);
            rec.add(CoreLang::TPair([ia, ib]))
        }
        Type::Option(t) => {
            let it = push_type(rec, t);
            rec.add(CoreLang::TOption([it]))
        }
        Type::Arrow(a, b) => {
            let ia = push_type(rec, a);
            let ib = push_type(rec, b);
            rec.add(CoreLang::TArrow([ia, ib]))
        }
    }
}

fn push_expr(rec: &mut RecExpr<CoreLang>, expr: &Expr) -> Id {
    match expr {
        Expr::Var(i) => rec.add(CoreLang::Var(VarSym(*i))),
        Expr::Int(n) => rec.add(CoreLang::Int(*n)),
        Expr::Bool(b) => rec.add(CoreLang::Bool(*b)),
        Expr::Lam(ty, body) => { let (it, ib) = (push_type(rec, ty), push_expr(rec, body)); rec.add(CoreLang::Lam([it, ib])) }
        Expr::App(f, a) => { let (rf, ra) = (push_expr(rec, f), push_expr(rec, a)); rec.add(CoreLang::App([rf, ra])) }
        Expr::Add(a, b) => { let (ra, rb) = (push_expr(rec, a), push_expr(rec, b)); rec.add(CoreLang::Add([ra, rb])) }
        Expr::Sub(a, b) => { let (ra, rb) = (push_expr(rec, a), push_expr(rec, b)); rec.add(CoreLang::Sub([ra, rb])) }
        Expr::Mul(a, b) => { let (ra, rb) = (push_expr(rec, a), push_expr(rec, b)); rec.add(CoreLang::Mul([ra, rb])) }
        Expr::Div(a, b) => { let (ra, rb) = (push_expr(rec, a), push_expr(rec, b)); rec.add(CoreLang::Div([ra, rb])) }
        Expr::Rem(a, b) => { let (ra, rb) = (push_expr(rec, a), push_expr(rec, b)); rec.add(CoreLang::Rem([ra, rb])) }
        Expr::Neg(a) => { let ra = push_expr(rec, a); rec.add(CoreLang::Neg([ra])) }
        Expr::Abs(a) => { let ra = push_expr(rec, a); rec.add(CoreLang::Abs([ra])) }
        Expr::BitAnd(a, b) => { let (ra, rb) = (push_expr(rec, a), push_expr(rec, b)); rec.add(CoreLang::BitAnd([ra, rb])) }
        Expr::BitOr(a, b) => { let (ra, rb) = (push_expr(rec, a), push_expr(rec, b)); rec.add(CoreLang::BitOr([ra, rb])) }
        Expr::BitXor(a, b) => { let (ra, rb) = (push_expr(rec, a), push_expr(rec, b)); rec.add(CoreLang::BitXor([ra, rb])) }
        Expr::Shl(a, b) => { let (ra, rb) = (push_expr(rec, a), push_expr(rec, b)); rec.add(CoreLang::Shl([ra, rb])) }
        Expr::Shr(a, b) => { let (ra, rb) = (push_expr(rec, a), push_expr(rec, b)); rec.add(CoreLang::Shr([ra, rb])) }
        Expr::Min(a, b) => { let (ra, rb) = (push_expr(rec, a), push_expr(rec, b)); rec.add(CoreLang::Min([ra, rb])) }
        Expr::Max(a, b) => { let (ra, rb) = (push_expr(rec, a), push_expr(rec, b)); rec.add(CoreLang::Max([ra, rb])) }
        Expr::Eq(a, b) => { let (ra, rb) = (push_expr(rec, a), push_expr(rec, b)); rec.add(CoreLang::Eq([ra, rb])) }
        Expr::Ne(a, b) => { let (ra, rb) = (push_expr(rec, a), push_expr(rec, b)); rec.add(CoreLang::Ne([ra, rb])) }
        Expr::Lt(a, b) => { let (ra, rb) = (push_expr(rec, a), push_expr(rec, b)); rec.add(CoreLang::Lt([ra, rb])) }
        Expr::Le(a, b) => { let (ra, rb) = (push_expr(rec, a), push_expr(rec, b)); rec.add(CoreLang::Le([ra, rb])) }
        Expr::Not(a) => { let ra = push_expr(rec, a); rec.add(CoreLang::Not([ra])) }
        Expr::If(c, t, e) => { let (rc, rt, re) = (push_expr(rec, c), push_expr(rec, t), push_expr(rec, e)); rec.add(CoreLang::If([rc, rt, re])) }
        Expr::Pair(a, b) => { let (ra, rb) = (push_expr(rec, a), push_expr(rec, b)); rec.add(CoreLang::Pair([ra, rb])) }
        Expr::Fst(p) => { let rp = push_expr(rec, p); rec.add(CoreLang::Fst([rp])) }
        Expr::Snd(p) => { let rp = push_expr(rec, p); rec.add(CoreLang::Snd([rp])) }
        Expr::None(t) => { let it = push_type(rec, t); rec.add(CoreLang::None([it])) }
        Expr::Some(x) => { let rx = push_expr(rec, x); rec.add(CoreLang::Some([rx])) }
        Expr::MatchOpt(o, n, s) => { let (ro, rn, rs) = (push_expr(rec, o), push_expr(rec, n), push_expr(rec, s)); rec.add(CoreLang::MatchOpt([ro, rn, rs])) }
        Expr::VPack(a, b) => { let (ra, rb) = (push_expr(rec, a), push_expr(rec, b)); rec.add(CoreLang::VPack([ra, rb])) }
        Expr::VSplat(a) => { let ra = push_expr(rec, a); rec.add(CoreLang::VSplat([ra])) }
        Expr::VAdd(a, b) => { let (ra, rb) = (push_expr(rec, a), push_expr(rec, b)); rec.add(CoreLang::VAdd([ra, rb])) }
        Expr::VSub(a, b) => { let (ra, rb) = (push_expr(rec, a), push_expr(rec, b)); rec.add(CoreLang::VSub([ra, rb])) }
        Expr::VMul(a, b) => { let (ra, rb) = (push_expr(rec, a), push_expr(rec, b)); rec.add(CoreLang::VMul([ra, rb])) }
        Expr::VMin(a, b) => { let (ra, rb) = (push_expr(rec, a), push_expr(rec, b)); rec.add(CoreLang::VMin([ra, rb])) }
        Expr::VMax(a, b) => { let (ra, rb) = (push_expr(rec, a), push_expr(rec, b)); rec.add(CoreLang::VMax([ra, rb])) }
        Expr::VExt0(a) => { let ra = push_expr(rec, a); rec.add(CoreLang::VExt0([ra])) }
        Expr::VExt1(a) => { let ra = push_expr(rec, a); rec.add(CoreLang::VExt1([ra])) }
    }
}

fn recexpr_to_type(rec: &RecExpr<CoreLang>, id: Id) -> Option<Type> {
    match &rec[id] {
        CoreLang::TInt => Some(Type::Int),
        CoreLang::TBool => Some(Type::Bool),
        CoreLang::TVec2 => Some(Type::Vec2),
        CoreLang::TPair([a, b]) => Some(Type::pair(recexpr_to_type(rec, *a)?, recexpr_to_type(rec, *b)?)),
        CoreLang::TOption([t]) => Some(Type::option(recexpr_to_type(rec, *t)?)),
        CoreLang::TArrow([a, b]) => Some(Type::arrow(recexpr_to_type(rec, *a)?, recexpr_to_type(rec, *b)?)),
        _ => None,
    }
}

pub fn recexpr_to_expr(rec: &RecExpr<CoreLang>, id: Id) -> Option<Expr> {
    match &rec[id] {
        CoreLang::Var(VarSym(i)) => Some(Expr::Var(*i)),
        CoreLang::Int(n) => Some(Expr::Int(*n)),
        CoreLang::Bool(b) => Some(Expr::Bool(*b)),
        CoreLang::Lam([ty, body]) => Some(Expr::lam(recexpr_to_type(rec, *ty)?, recexpr_to_expr(rec, *body)?)),
        CoreLang::App([f, a]) => Some(Expr::app(recexpr_to_expr(rec, *f)?, recexpr_to_expr(rec, *a)?)),
        CoreLang::Add([a, b]) => Some(Expr::add(recexpr_to_expr(rec, *a)?, recexpr_to_expr(rec, *b)?)),
        CoreLang::Sub([a, b]) => Some(Expr::sub(recexpr_to_expr(rec, *a)?, recexpr_to_expr(rec, *b)?)),
        CoreLang::Mul([a, b]) => Some(Expr::mul(recexpr_to_expr(rec, *a)?, recexpr_to_expr(rec, *b)?)),
        CoreLang::Div([a, b]) => Some(Expr::div(recexpr_to_expr(rec, *a)?, recexpr_to_expr(rec, *b)?)),
        CoreLang::Rem([a, b]) => Some(Expr::rem(recexpr_to_expr(rec, *a)?, recexpr_to_expr(rec, *b)?)),
        CoreLang::Neg([a]) => Some(Expr::neg(recexpr_to_expr(rec, *a)?)),
        CoreLang::Abs([a]) => Some(Expr::abs(recexpr_to_expr(rec, *a)?)),
        CoreLang::BitAnd([a, b]) => Some(Expr::bit_and(recexpr_to_expr(rec, *a)?, recexpr_to_expr(rec, *b)?)),
        CoreLang::BitOr([a, b]) => Some(Expr::bit_or(recexpr_to_expr(rec, *a)?, recexpr_to_expr(rec, *b)?)),
        CoreLang::BitXor([a, b]) => Some(Expr::bit_xor(recexpr_to_expr(rec, *a)?, recexpr_to_expr(rec, *b)?)),
        CoreLang::Shl([a, b]) => Some(Expr::shl(recexpr_to_expr(rec, *a)?, recexpr_to_expr(rec, *b)?)),
        CoreLang::Shr([a, b]) => Some(Expr::shr(recexpr_to_expr(rec, *a)?, recexpr_to_expr(rec, *b)?)),
        CoreLang::Min([a, b]) => Some(Expr::min_expr(recexpr_to_expr(rec, *a)?, recexpr_to_expr(rec, *b)?)),
        CoreLang::Max([a, b]) => Some(Expr::max_expr(recexpr_to_expr(rec, *a)?, recexpr_to_expr(rec, *b)?)),
        CoreLang::Eq([a, b]) => Some(Expr::eq(recexpr_to_expr(rec, *a)?, recexpr_to_expr(rec, *b)?)),
        CoreLang::Ne([a, b]) => Some(Expr::ne(recexpr_to_expr(rec, *a)?, recexpr_to_expr(rec, *b)?)),
        CoreLang::Lt([a, b]) => Some(Expr::lt(recexpr_to_expr(rec, *a)?, recexpr_to_expr(rec, *b)?)),
        CoreLang::Le([a, b]) => Some(Expr::le(recexpr_to_expr(rec, *a)?, recexpr_to_expr(rec, *b)?)),
        CoreLang::Not([a]) => Some(Expr::not_expr(recexpr_to_expr(rec, *a)?)),
        CoreLang::If([c, t, e]) => Some(Expr::if_expr(recexpr_to_expr(rec, *c)?, recexpr_to_expr(rec, *t)?, recexpr_to_expr(rec, *e)?)),
        CoreLang::Pair([a, b]) => Some(Expr::pair(recexpr_to_expr(rec, *a)?, recexpr_to_expr(rec, *b)?)),
        CoreLang::Fst([p]) => Some(Expr::fst(recexpr_to_expr(rec, *p)?)),
        CoreLang::Snd([p]) => Some(Expr::snd(recexpr_to_expr(rec, *p)?)),
        CoreLang::None([t]) => Some(Expr::none(recexpr_to_type(rec, *t)?)),
        CoreLang::Some([x]) => Some(Expr::some(recexpr_to_expr(rec, *x)?)),
        CoreLang::MatchOpt([o, n, s]) => Some(Expr::match_opt(recexpr_to_expr(rec, *o)?, recexpr_to_expr(rec, *n)?, recexpr_to_expr(rec, *s)?)),
        CoreLang::VPack([a, b]) => Some(Expr::vpack(recexpr_to_expr(rec, *a)?, recexpr_to_expr(rec, *b)?)),
        CoreLang::VSplat([a]) => Some(Expr::vsplat(recexpr_to_expr(rec, *a)?)),
        CoreLang::VAdd([a, b]) => Some(Expr::vadd(recexpr_to_expr(rec, *a)?, recexpr_to_expr(rec, *b)?)),
        CoreLang::VSub([a, b]) => Some(Expr::vsub(recexpr_to_expr(rec, *a)?, recexpr_to_expr(rec, *b)?)),
        CoreLang::VMul([a, b]) => Some(Expr::vmul(recexpr_to_expr(rec, *a)?, recexpr_to_expr(rec, *b)?)),
        CoreLang::VMin([a, b]) => Some(Expr::vmin(recexpr_to_expr(rec, *a)?, recexpr_to_expr(rec, *b)?)),
        CoreLang::VMax([a, b]) => Some(Expr::vmax(recexpr_to_expr(rec, *a)?, recexpr_to_expr(rec, *b)?)),
        CoreLang::VExt0([a]) => Some(Expr::vext0(recexpr_to_expr(rec, *a)?)),
        CoreLang::VExt1([a]) => Some(Expr::vext1(recexpr_to_expr(rec, *a)?)),
        _ => None,
    }
}

fn extract_small_expr(
    egraph: &EGraph<CoreLang, CoreAnalysis>,
    id: Id,
    max_depth: usize,
    visiting: &mut HashSet<Id>,
) -> Option<Expr> {
    let cid = egraph.find(id);
    if visiting.contains(&cid) {
        return None;
    }
    visiting.insert(cid);

    let mut best: Option<Expr> = None;
    for node in &egraph[cid].nodes {
        let candidate = match node {
            CoreLang::Var(VarSym(i)) => Some(Expr::Var(*i)),
            CoreLang::Int(n) => Some(Expr::Int(*n)),
            CoreLang::Bool(b) => Some(Expr::Bool(*b)),
            CoreLang::None([t]) => Some(Expr::none(extract_small_type(egraph, *t, max_depth, visiting)?)),
            _ if max_depth == 0 => None,
            CoreLang::Lam([ty, body]) => Some(Expr::lam(
                extract_small_type(egraph, *ty, max_depth, visiting)?,
                extract_small_expr(egraph, *body, max_depth - 1, visiting)?,
            )),
            CoreLang::App([f, a]) => Some(Expr::app(
                extract_small_expr(egraph, *f, max_depth - 1, visiting)?,
                extract_small_expr(egraph, *a, max_depth - 1, visiting)?,
            )),
            CoreLang::Add([a, b]) => Some(Expr::add(extract_small_expr(egraph, *a, max_depth - 1, visiting)?, extract_small_expr(egraph, *b, max_depth - 1, visiting)?)),
            CoreLang::Sub([a, b]) => Some(Expr::sub(extract_small_expr(egraph, *a, max_depth - 1, visiting)?, extract_small_expr(egraph, *b, max_depth - 1, visiting)?)),
            CoreLang::Mul([a, b]) => Some(Expr::mul(extract_small_expr(egraph, *a, max_depth - 1, visiting)?, extract_small_expr(egraph, *b, max_depth - 1, visiting)?)),
            CoreLang::Div([a, b]) => Some(Expr::div(extract_small_expr(egraph, *a, max_depth - 1, visiting)?, extract_small_expr(egraph, *b, max_depth - 1, visiting)?)),
            CoreLang::Rem([a, b]) => Some(Expr::rem(extract_small_expr(egraph, *a, max_depth - 1, visiting)?, extract_small_expr(egraph, *b, max_depth - 1, visiting)?)),
            CoreLang::Neg([a]) => Some(Expr::neg(extract_small_expr(egraph, *a, max_depth - 1, visiting)?)),
            CoreLang::Abs([a]) => Some(Expr::abs(extract_small_expr(egraph, *a, max_depth - 1, visiting)?)),
            CoreLang::BitAnd([a, b]) => Some(Expr::bit_and(extract_small_expr(egraph, *a, max_depth - 1, visiting)?, extract_small_expr(egraph, *b, max_depth - 1, visiting)?)),
            CoreLang::BitOr([a, b]) => Some(Expr::bit_or(extract_small_expr(egraph, *a, max_depth - 1, visiting)?, extract_small_expr(egraph, *b, max_depth - 1, visiting)?)),
            CoreLang::BitXor([a, b]) => Some(Expr::bit_xor(extract_small_expr(egraph, *a, max_depth - 1, visiting)?, extract_small_expr(egraph, *b, max_depth - 1, visiting)?)),
            CoreLang::Shl([a, b]) => Some(Expr::shl(extract_small_expr(egraph, *a, max_depth - 1, visiting)?, extract_small_expr(egraph, *b, max_depth - 1, visiting)?)),
            CoreLang::Shr([a, b]) => Some(Expr::shr(extract_small_expr(egraph, *a, max_depth - 1, visiting)?, extract_small_expr(egraph, *b, max_depth - 1, visiting)?)),
            CoreLang::Min([a, b]) => Some(Expr::min_expr(extract_small_expr(egraph, *a, max_depth - 1, visiting)?, extract_small_expr(egraph, *b, max_depth - 1, visiting)?)),
            CoreLang::Max([a, b]) => Some(Expr::max_expr(extract_small_expr(egraph, *a, max_depth - 1, visiting)?, extract_small_expr(egraph, *b, max_depth - 1, visiting)?)),
            CoreLang::Eq([a, b]) => Some(Expr::eq(extract_small_expr(egraph, *a, max_depth - 1, visiting)?, extract_small_expr(egraph, *b, max_depth - 1, visiting)?)),
            CoreLang::Ne([a, b]) => Some(Expr::ne(extract_small_expr(egraph, *a, max_depth - 1, visiting)?, extract_small_expr(egraph, *b, max_depth - 1, visiting)?)),
            CoreLang::Lt([a, b]) => Some(Expr::lt(extract_small_expr(egraph, *a, max_depth - 1, visiting)?, extract_small_expr(egraph, *b, max_depth - 1, visiting)?)),
            CoreLang::Le([a, b]) => Some(Expr::le(extract_small_expr(egraph, *a, max_depth - 1, visiting)?, extract_small_expr(egraph, *b, max_depth - 1, visiting)?)),
            CoreLang::Not([a]) => Some(Expr::not_expr(extract_small_expr(egraph, *a, max_depth - 1, visiting)?)),
            CoreLang::If([c, t, e]) => Some(Expr::if_expr(
                extract_small_expr(egraph, *c, max_depth - 1, visiting)?,
                extract_small_expr(egraph, *t, max_depth - 1, visiting)?,
                extract_small_expr(egraph, *e, max_depth - 1, visiting)?,
            )),
            CoreLang::Pair([a, b]) => Some(Expr::pair(extract_small_expr(egraph, *a, max_depth - 1, visiting)?, extract_small_expr(egraph, *b, max_depth - 1, visiting)?)),
            CoreLang::Fst([p]) => Some(Expr::fst(extract_small_expr(egraph, *p, max_depth - 1, visiting)?)),
            CoreLang::Snd([p]) => Some(Expr::snd(extract_small_expr(egraph, *p, max_depth - 1, visiting)?)),
            CoreLang::Some([x]) => Some(Expr::some(extract_small_expr(egraph, *x, max_depth - 1, visiting)?)),
            CoreLang::MatchOpt([o, n, s]) => Some(Expr::match_opt(
                extract_small_expr(egraph, *o, max_depth - 1, visiting)?,
                extract_small_expr(egraph, *n, max_depth - 1, visiting)?,
                extract_small_expr(egraph, *s, max_depth - 1, visiting)?,
            )),
            CoreLang::VPack([a, b]) => Some(Expr::vpack(extract_small_expr(egraph, *a, max_depth - 1, visiting)?, extract_small_expr(egraph, *b, max_depth - 1, visiting)?)),
            CoreLang::VSplat([a]) => Some(Expr::vsplat(extract_small_expr(egraph, *a, max_depth - 1, visiting)?)),
            CoreLang::VAdd([a, b]) => Some(Expr::vadd(extract_small_expr(egraph, *a, max_depth - 1, visiting)?, extract_small_expr(egraph, *b, max_depth - 1, visiting)?)),
            CoreLang::VSub([a, b]) => Some(Expr::vsub(extract_small_expr(egraph, *a, max_depth - 1, visiting)?, extract_small_expr(egraph, *b, max_depth - 1, visiting)?)),
            CoreLang::VMul([a, b]) => Some(Expr::vmul(extract_small_expr(egraph, *a, max_depth - 1, visiting)?, extract_small_expr(egraph, *b, max_depth - 1, visiting)?)),
            CoreLang::VMin([a, b]) => Some(Expr::vmin(extract_small_expr(egraph, *a, max_depth - 1, visiting)?, extract_small_expr(egraph, *b, max_depth - 1, visiting)?)),
            CoreLang::VMax([a, b]) => Some(Expr::vmax(extract_small_expr(egraph, *a, max_depth - 1, visiting)?, extract_small_expr(egraph, *b, max_depth - 1, visiting)?)),
            CoreLang::VExt0([a]) => Some(Expr::vext0(extract_small_expr(egraph, *a, max_depth - 1, visiting)?)),
            CoreLang::VExt1([a]) => Some(Expr::vext1(extract_small_expr(egraph, *a, max_depth - 1, visiting)?)),
            _ => None,
        };

        if let Some(expr) = candidate {
            if best.as_ref().is_none_or(|b| expr.size() < b.size()) {
                best = Some(expr);
            }
        }
    }

    visiting.remove(&cid);
    best
}

fn extract_small_type(
    egraph: &EGraph<CoreLang, CoreAnalysis>,
    id: Id,
    max_depth: usize,
    visiting: &mut HashSet<Id>,
) -> Option<Type> {
    let cid = egraph.find(id);
    if visiting.contains(&cid) {
        return None;
    }
    visiting.insert(cid);
    let mut res = None;
    for node in &egraph[cid].nodes {
        res = match node {
            CoreLang::TInt => Some(Type::Int),
            CoreLang::TBool => Some(Type::Bool),
            CoreLang::TVec2 => Some(Type::Vec2),
            CoreLang::TPair([a, b]) if max_depth > 0 => Some(Type::pair(
                extract_small_type(egraph, *a, max_depth - 1, visiting)?,
                extract_small_type(egraph, *b, max_depth - 1, visiting)?,
            )),
            CoreLang::TOption([t]) if max_depth > 0 => {
                Some(Type::option(extract_small_type(egraph, *t, max_depth - 1, visiting)?))
            }
            CoreLang::TArrow([a, b]) if max_depth > 0 => Some(Type::arrow(
                extract_small_type(egraph, *a, max_depth - 1, visiting)?,
                extract_small_type(egraph, *b, max_depth - 1, visiting)?,
            )),
            _ => None,
        };
        if res.is_some() {
            break;
        }
    }
    visiting.remove(&cid);
    res
}

fn has_free_var(expr: &Expr, target: usize) -> bool {
    match expr {
        Expr::Var(i) => (*i as usize) == target,
        Expr::Int(_) | Expr::Bool(_) | Expr::None(_) => false,
        Expr::Lam(_, body) => has_free_var(body, target + 1),
        Expr::Neg(a)
        | Expr::Abs(a)
        | Expr::Not(a)
        | Expr::Fst(a)
        | Expr::Snd(a)
        | Expr::Some(a)
        | Expr::VSplat(a)
        | Expr::VExt0(a)
        | Expr::VExt1(a) => has_free_var(a, target),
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
        | Expr::VMax(a, b) => has_free_var(a, target) || has_free_var(b, target),
        Expr::If(c, t, e) | Expr::MatchOpt(c, t, e) => {
            has_free_var(c, target) || has_free_var(t, target) || has_free_var(e, target)
        }
    }
}

struct BetaApplier {
    body: Var,
    arg: Var,
}

impl Applier<CoreLang, CoreAnalysis> for BetaApplier {
    fn apply_one(
        &self,
        egraph: &mut EGraph<CoreLang, CoreAnalysis>,
        eclass: Id,
        subst: &Subst,
        _searcher_ast: Option<&egg::PatternAst<CoreLang>>,
        _rule_name: egg::Symbol,
    ) -> Vec<Id> {
        let mut visiting = HashSet::new();
        let Some(body_expr) = extract_small_expr(egraph, subst[self.body], 8, &mut visiting) else {
            return vec![];
        };
        visiting.clear();
        let Some(arg_expr) = extract_small_expr(egraph, subst[self.arg], 8, &mut visiting) else {
            return vec![];
        };
        let reduced = Expr::beta_subst(&body_expr, &arg_expr);
        if reduced.size() > 56 {
            return vec![];
        }
        let new_id = add_expr(egraph, &reduced);
        if egraph.union(eclass, new_id) {
            vec![new_id]
        } else {
            vec![]
        }
    }
}

struct EtaApplier {
    func: Var,
}

impl Applier<CoreLang, CoreAnalysis> for EtaApplier {
    fn apply_one(
        &self,
        egraph: &mut EGraph<CoreLang, CoreAnalysis>,
        eclass: Id,
        subst: &Subst,
        _searcher_ast: Option<&egg::PatternAst<CoreLang>>,
        _rule_name: egg::Symbol,
    ) -> Vec<Id> {
        let mut visiting = HashSet::new();
        let Some(f_expr) = extract_small_expr(egraph, subst[self.func], 8, &mut visiting) else {
            return vec![];
        };
        if has_free_var(&f_expr, 0) {
            return vec![];
        }
        let shifted = f_expr.shift(-1, 0);
        let new_id = add_expr(egraph, &shifted);
        if egraph.union(eclass, new_id) {
            vec![new_id]
        } else {
            vec![]
        }
    }
}

pub fn rules(rule_set: RuleSet) -> Vec<Rewrite<CoreLang, CoreAnalysis>> {
    let mut r: Vec<Rewrite<CoreLang, CoreAnalysis>> = vec![
        // Algebraic arithmetic
        rewrite!("add-comm"; "(add ?a ?b)" => "(add ?b ?a)"),
        rewrite!("mul-comm"; "(mul ?a ?b)" => "(mul ?b ?a)"),
        rewrite!("add-assoc-r"; "(add (add ?a ?b) ?c)" => "(add ?a (add ?b ?c))"),
        rewrite!("add-assoc-l"; "(add ?a (add ?b ?c))" => "(add (add ?a ?b) ?c)"),
        rewrite!("add-zero"; "(add ?a 0)" => "?a"),
        rewrite!("sub-zero"; "(sub ?a 0)" => "?a"),
        rewrite!("sub-self"; "(sub ?a ?a)" => "0"),
        rewrite!("sub-add-cancel"; "(sub (add ?a ?b) ?b)" => "?a"),
        rewrite!("add-sub-cancel"; "(add (sub ?a ?b) ?b)" => "?a"),
        rewrite!("mul-zero"; "(mul ?a 0)" => "0"),
        rewrite!("mul-one"; "(mul ?a 1)" => "?a"),
        rewrite!("mul-neg-one"; "(mul ?a -1)" => "(neg ?a)"),
        rewrite!("neg-neg"; "(neg (neg ?a))" => "?a"),
        rewrite!("zero-sub"; "(sub 0 ?a)" => "(neg ?a)"),
        rewrite!("add-neg"; "(add ?a (neg ?b))" => "(sub ?a ?b)"),
        // Strength reduction (Mul -> Shift!)
        rewrite!("mul-2-shl"; "(mul ?a 2)" => "(shl ?a 1)"),
        rewrite!("mul-4-shl"; "(mul ?a 4)" => "(shl ?a 2)"),
        rewrite!("mul-8-shl"; "(mul ?a 8)" => "(shl ?a 3)"),
        rewrite!("mul-16-shl"; "(mul ?a 16)" => "(shl ?a 4)"),
        rewrite!("add-self-shl"; "(add ?a ?a)" => "(shl ?a 1)"),
        // Bitwise identities & bit-tricks
        rewrite!("band-comm"; "(band ?a ?b)" => "(band ?b ?a)"),
        rewrite!("bor-comm"; "(bor ?a ?b)" => "(bor ?b ?a)"),
        rewrite!("bxor-comm"; "(bxor ?a ?b)" => "(bxor ?b ?a)"),
        rewrite!("band-zero"; "(band ?a 0)" => "0"),
        rewrite!("band-neg1"; "(band ?a -1)" => "?a"),
        rewrite!("band-self"; "(band ?a ?a)" => "?a"),
        rewrite!("bor-zero"; "(bor ?a 0)" => "?a"),
        rewrite!("bor-neg1"; "(bor ?a -1)" => "-1"),
        rewrite!("bor-self"; "(bor ?a ?a)" => "?a"),
        rewrite!("bxor-zero"; "(bxor ?a 0)" => "?a"),
        rewrite!("bxor-self"; "(bxor ?a ?a)" => "0"),
        rewrite!("bxor-cancel"; "(bxor (bxor ?a ?b) ?b)" => "?a"),
        rewrite!("shl-zero"; "(shl ?a 0)" => "?a"),
        rewrite!("shr-zero"; "(shr ?a 0)" => "?a"),
        rewrite!("zero-shl"; "(shl 0 ?a)" => "0"),
        rewrite!("zero-shr"; "(shr 0 ?a)" => "0"),
        // Branchless Min / Max & comparisons
        rewrite!("min-comm"; "(min ?a ?b)" => "(min ?b ?a)"),
        rewrite!("max-comm"; "(max ?a ?b)" => "(max ?b ?a)"),
        rewrite!("min-self"; "(min ?a ?a)" => "?a"),
        rewrite!("max-self"; "(max ?a ?a)" => "?a"),
        rewrite!("if-lt-min"; "(if (lt ?a ?b) ?a ?b)" => "(min ?a ?b)"),
        rewrite!("if-le-min"; "(if (le ?a ?b) ?a ?b)" => "(min ?a ?b)"),
        rewrite!("if-lt-max"; "(if (lt ?a ?b) ?b ?a)" => "(max ?a ?b)"),
        rewrite!("if-le-max"; "(if (le ?a ?b) ?b ?a)" => "(max ?a ?b)"),
        rewrite!("eq-comm"; "(eq ?a ?b)" => "(eq ?b ?a)"),
        rewrite!("eq-self"; "(eq ?a ?a)" => "true"),
        rewrite!("ne-comm"; "(ne ?a ?b)" => "(ne ?b ?a)"),
        rewrite!("ne-self"; "(ne ?a ?a)" => "false"),
        rewrite!("not-eq-ne"; "(not (eq ?a ?b))" => "(ne ?a ?b)"),
        rewrite!("not-ne-eq"; "(not (ne ?a ?b))" => "(eq ?a ?b)"),
        rewrite!("if-ne-swap"; "(if (ne ?a ?b) ?t ?e)" => "(if (eq ?a ?b) ?e ?t)"),
        rewrite!("abs-if-lt"; "(if (lt ?a 0) (neg ?a) ?a)" => "(abs ?a)"),
        rewrite!("abs-if-le"; "(if (le 0 ?a) ?a (neg ?a))" => "(abs ?a)"),
        rewrite!("abs-abs"; "(abs (abs ?a))" => "(abs ?a)"),
        rewrite!("abs-neg"; "(abs (neg ?a))" => "(abs ?a)"),
        rewrite!("div-one"; "(div ?a 1)" => "?a"),
        rewrite!("rem-one"; "(rem ?a 1)" => "0"),
        rewrite!("rem-idemp"; "(rem (rem ?a ?k) ?k)" => "(rem ?a ?k)"),
        rewrite!("lt-self"; "(lt ?a ?a)" => "false"),
        rewrite!("le-self"; "(le ?a ?a)" => "true"),
        rewrite!("not-not"; "(not (not ?a))" => "?a"),
        rewrite!("if-not"; "(if (not ?c) ?t ?e)" => "(if ?c ?e ?t)"),
        rewrite!("if-true"; "(if true ?t ?e)" => "?t"),
        rewrite!("if-false"; "(if false ?t ?e)" => "?e"),
        rewrite!("if-same"; "(if ?c ?a ?a)" => "?a"),
        // Pair & Option deforestation (eliminating intermediate heap boxes!)
        rewrite!("fst-pair"; "(fst (pair ?a ?b))" => "?a"),
        rewrite!("snd-pair"; "(snd (pair ?a ?b))" => "?b"),
        rewrite!("pair-eta"; "(pair (fst ?p) (snd ?p))" => "?p"),
        rewrite!("match-none"; "(match-opt (none ?t) ?n ?s)" => "?n"),
        rewrite!("match-some"; "(match-opt (some ?x) ?n ?s)" => "(app ?s ?x)"),
        // SIMD Vector identities & Scalar <-> SIMD vectorization!
        rewrite!("vext0-pack"; "(vext0 (vpack ?a ?b))" => "?a"),
        rewrite!("vext1-pack"; "(vext1 (vpack ?a ?b))" => "?b"),
        rewrite!("vext0-splat"; "(vext0 (vsplat ?a))" => "?a"),
        rewrite!("vext1-splat"; "(vext1 (vsplat ?a))" => "?a"),
        rewrite!("vpack-same"; "(vpack ?a ?a)" => "(vsplat ?a)"),
        rewrite!("vpack-eta"; "(vpack (vext0 ?v) (vext1 ?v))" => "?v"),
        rewrite!("vadd-comm"; "(vadd ?a ?b)" => "(vadd ?b ?a)"),
        rewrite!("vmul-comm"; "(vmul ?a ?b)" => "(vmul ?b ?a)"),
        rewrite!("vmin-comm"; "(vmin ?a ?b)" => "(vmin ?b ?a)"),
        rewrite!("vmax-comm"; "(vmax ?a ?b)" => "(vmax ?b ?a)"),
        rewrite!("vadd-zero"; "(vadd ?a (vsplat 0))" => "?a"),
        rewrite!("vsub-zero"; "(vsub ?a (vsplat 0))" => "?a"),
        rewrite!("vsub-self"; "(vsub ?a ?a)" => "(vsplat 0)"),
        rewrite!("vmul-zero"; "(vmul ?a (vsplat 0))" => "(vsplat 0)"),
        rewrite!("vmul-one"; "(vmul ?a (vsplat 1))" => "?a"),
        rewrite!("vmin-self"; "(vmin ?a ?a)" => "?a"),
        rewrite!("vmax-self"; "(vmax ?a ?a)" => "?a"),
        // Scalar -> SIMD SLP vectorization rewrites!
        rewrite!("vec-add"; "(vpack (add ?a ?b) (add ?c ?d))" => "(vadd (vpack ?a ?c) (vpack ?b ?d))"),
        rewrite!("vec-sub"; "(vpack (sub ?a ?b) (sub ?c ?d))" => "(vsub (vpack ?a ?c) (vpack ?b ?d))"),
        rewrite!("vec-mul"; "(vpack (mul ?a ?b) (mul ?c ?d))" => "(vmul (vpack ?a ?c) (vpack ?b ?d))"),
        rewrite!("vec-min"; "(vpack (min ?a ?b) (min ?c ?d))" => "(vmin (vpack ?a ?c) (vpack ?b ?d))"),
        rewrite!("vec-max"; "(vpack (max ?a ?b) (max ?c ?d))" => "(vmax (vpack ?a ?c) (vpack ?b ?d))"),
        // Beta & Eta
        rewrite!("beta"; "(app (lam ?ty ?body) ?arg)" => {
            BetaApplier {
                body: "?body".parse().unwrap(),
                arg: "?arg".parse().unwrap(),
            }
        }),
        rewrite!("eta"; "(lam ?ty (app ?f #0))" => {
            EtaApplier {
                func: "?f".parse().unwrap(),
            }
        }),
    ];

    if rule_set == RuleSet::Extended {
        r.extend(vec![
            rewrite!("sub-add-l"; "(sub ?a (add ?b ?c))" => "(sub (sub ?a ?b) ?c)"),
            rewrite!("sub-sub-l"; "(sub ?a (sub ?b ?c))" => "(add (sub ?a ?b) ?c)"),
            rewrite!("add-sub-l"; "(add ?a (sub ?b ?c))" => "(sub (add ?a ?b) ?c)"),
            rewrite!("sub-chain"; "(add (sub ?a ?b) (sub ?b ?c))" => "(sub ?a ?c)"),
            rewrite!("sub-diff"; "(sub (sub ?a ?b) (sub ?a ?c))" => "(sub ?c ?b)"),
            rewrite!("mul-dist-add"; "(add (mul ?a ?c) (mul ?b ?c))" => "(mul (add ?a ?b) ?c)"),
            rewrite!("mul-dist-sub"; "(sub (mul ?a ?c) (mul ?b ?c))" => "(mul (sub ?a ?b) ?c)"),
            rewrite!("band-absorb"; "(band ?a (bor ?a ?b))" => "?a"),
            rewrite!("bor-absorb"; "(bor ?a (band ?a ?b))" => "?a"),
            rewrite!("if-nest-then"; "(if ?c (if ?c ?a ?b) ?d)" => "(if ?c ?a ?d)"),
            rewrite!("if-nest-else"; "(if ?c ?a (if ?c ?b ?d))" => "(if ?c ?a ?d)"),
            rewrite!("vadd-splat"; "(vadd (vsplat ?a) (vsplat ?b))" => "(vsplat (add ?a ?b))"),
            rewrite!("vsub-splat"; "(vsub (vsplat ?a) (vsplat ?b))" => "(vsplat (sub ?a ?b))"),
            rewrite!("vmul-splat"; "(vmul (vsplat ?a) (vsplat ?b))" => "(vsplat (mul ?a ?b))"),
            rewrite!("vec-add-rev"; "(vadd (vpack ?a ?c) (vpack ?b ?d))" => "(vpack (add ?a ?b) (add ?c ?d))"),
            rewrite!("vec-mul-rev"; "(vmul (vpack ?a ?c) (vpack ?b ?d))" => "(vpack (mul ?a ?b) (mul ?c ?d))"),
            rewrite!("add-if-l"; "(add (if ?c ?a ?b) ?x)" => "(if ?c (add ?a ?x) (add ?b ?x))"),
            rewrite!("fst-if"; "(fst (if ?c ?a ?b))" => "(if ?c (fst ?a) (fst ?b))"),
            rewrite!("snd-if"; "(snd (if ?c ?a ?b))" => "(if ?c (snd ?a) (snd ?b))"),
        ]);
    }

    r
}

struct CraneliftApproxCost;

impl CostFunction<CoreLang> for CraneliftApproxCost {
    type Cost = usize;

    fn cost<C>(&mut self, enode: &CoreLang, mut costs: C) -> Self::Cost
    where
        C: FnMut(Id) -> Self::Cost,
    {
        let base = match enode {
            CoreLang::TInt
            | CoreLang::TBool
            | CoreLang::TVec2
            | CoreLang::TPair(_)
            | CoreLang::TOption(_)
            | CoreLang::TArrow(_) => 0,
            CoreLang::Int(_) | CoreLang::Bool(_) | CoreLang::Var(_) | CoreLang::None(_) => 1,
            CoreLang::Neg(_)
            | CoreLang::Abs(_)
            | CoreLang::Not(_)
            | CoreLang::BitAnd(_)
            | CoreLang::BitOr(_)
            | CoreLang::BitXor(_)
            | CoreLang::Shl(_)
            | CoreLang::Shr(_)
            | CoreLang::VPack(_)
            | CoreLang::VSplat(_)
            | CoreLang::VAdd(_)
            | CoreLang::VSub(_)
            | CoreLang::VMin(_)
            | CoreLang::VMax(_)
            | CoreLang::VExt0(_)
            | CoreLang::VExt1(_) => 2,
            CoreLang::Add(_)
            | CoreLang::Sub(_)
            | CoreLang::Min(_)
            | CoreLang::Max(_)
            | CoreLang::Eq(_)
            | CoreLang::Ne(_)
            | CoreLang::Lt(_)
            | CoreLang::Le(_)
            | CoreLang::VMul(_)
            | CoreLang::Lam(_) => 3,
            CoreLang::Mul(_)
            | CoreLang::If(_)
            | CoreLang::Pair(_)
            | CoreLang::Fst(_)
            | CoreLang::Snd(_)
            | CoreLang::Some(_)
            | CoreLang::MatchOpt(_) => 5,
            CoreLang::App(_) => 6,
            CoreLang::Div(_) | CoreLang::Rem(_) => 16,
        };
        enode.fold(base, |acc, id| acc.saturating_add(costs(id)))
    }
}

struct RandomCost {
    seed: u64,
}

impl CostFunction<CoreLang> for RandomCost {
    type Cost = usize;

    fn cost<C>(&mut self, enode: &CoreLang, mut costs: C) -> Self::Cost
    where
        C: FnMut(Id) -> Self::Cost,
    {
        use std::collections::hash_map::DefaultHasher;
        use std::hash::{Hash, Hasher};
        let mut h = DefaultHasher::new();
        self.seed.hash(&mut h);
        enode.hash(&mut h);
        let jitter = (h.finish() % 7) as usize + 1;
        enode.fold(jitter, |acc, id| acc.saturating_add(costs(id)))
    }
}

#[derive(Clone, Debug)]
pub struct EGraphResult {
    pub best_expr: Expr,
    pub sampled_equiv: Option<Expr>,
    pub sampled_equiv2: Option<Expr>,
    pub egraph_nodes: usize,
}

pub fn saturate_and_sample<R: Rng>(
    anchor: &Expr,
    expected_type: &Type,
    rule_set: RuleSet,
    max_tokens: usize,
    rng: &mut R,
) -> EGraphResult {
    let rec = expr_to_recexpr(anchor);
    let runner = Runner::<CoreLang, CoreAnalysis>::default()
        .with_expr(&rec)
        .with_iter_limit(7)
        .with_node_limit(1_500)
        .run(&rules(rule_set));

    let root = runner.egraph.find(runner.roots[0]);
    let egraph_nodes = runner.egraph.total_number_of_nodes();

    let best_extractor = Extractor::new(&runner.egraph, CraneliftApproxCost);
    let (_cost, best_rec) = best_extractor.find_best(root);
    let best_expr = recexpr_to_expr(&best_rec, Id::from(best_rec.as_ref().len() - 1))
        .filter(|e| is_valid_candidate(e, expected_type, max_tokens))
        .unwrap_or_else(|| anchor.clone());

    // Collect diverse non-anchor equivalents; strongly prioritize mid-sized forms != best_expr
    // so the JEPA learns true algebraic invariance instead of only "bloated -> canonical".
    let mut non_best: Vec<Expr> = Vec::new();
    for _ in 0..8 {
        let seed: u64 = rng.random();
        let rand_ext = Extractor::new(&runner.egraph, RandomCost { seed });
        let (_c, r) = rand_ext.find_best(root);
        if let Some(expr) = recexpr_to_expr(&r, Id::from(r.as_ref().len() - 1)) {
            if expr != *anchor
                && expr != best_expr
                && !non_best.contains(&expr)
                && is_valid_candidate(&expr, expected_type, max_tokens)
            {
                non_best.push(expr);
            }
        }
    }

    let sampled_equiv = if !non_best.is_empty() {
        Some(non_best.swap_remove(rng.random_range(0..non_best.len())))
    } else if best_expr != *anchor {
        Some(best_expr.clone())
    } else {
        safe_semantic_expand(anchor, expected_type, max_tokens, rng)
    };

    let sampled_equiv2 = if !non_best.is_empty() {
        Some(non_best.swap_remove(rng.random_range(0..non_best.len())))
    } else {
        // Synthesize a distinct semantics-preserving expansion from best_expr or anchor
        let base = if best_expr != *anchor { &best_expr } else { anchor };
        let exp = safe_semantic_expand(base, expected_type, max_tokens, rng)
            .filter(|e| e != anchor && sampled_equiv.as_ref() != Some(e));
        exp.or_else(|| {
            if best_expr != *anchor && sampled_equiv.as_ref() != Some(&best_expr) {
                Some(best_expr.clone())
            } else {
                sampled_equiv.clone()
            }
        })
    };

    EGraphResult {
        best_expr,
        sampled_equiv,
        sampled_equiv2,
        egraph_nodes,
    }
}

fn is_valid_candidate(expr: &Expr, expected_type: &Type, max_tokens: usize) -> bool {
    if check_closed(expr).ok().as_ref() != Some(expected_type) {
        return false;
    }
    match tokenize(expr, &[]) {
        Ok(toks) => toks.len() <= max_tokens,
        Err(_) => false,
    }
}

fn safe_semantic_expand<R: Rng>(
    expr: &Expr,
    ty: &Type,
    max_tokens: usize,
    rng: &mut R,
) -> Option<Expr> {
    let mut options: Vec<Expr> = Vec::new();
    match ty {
        Type::Int => {
            options.push(Expr::add(expr.clone(), Expr::Int(0)));
            options.push(Expr::mul(expr.clone(), Expr::Int(1)));
            options.push(Expr::bit_or(expr.clone(), Expr::Int(0)));
            options.push(Expr::bit_xor(expr.clone(), Expr::Int(0)));
            options.push(Expr::fst(Expr::pair(expr.clone(), Expr::Int(0))));
            options.push(Expr::app(Expr::lam(Type::Int, Expr::Var(0)), expr.clone()));
        }
        Type::Bool => {
            options.push(Expr::not_expr(Expr::not_expr(expr.clone())));
            options.push(Expr::if_expr(Expr::Bool(true), expr.clone(), Expr::Bool(false)));
            options.push(Expr::app(Expr::lam(Type::Bool, Expr::Var(0)), expr.clone()));
        }
        Type::Vec2 => {
            options.push(Expr::vadd(expr.clone(), Expr::vsplat(Expr::Int(0))));
            options.push(Expr::vmul(expr.clone(), Expr::vsplat(Expr::Int(1))));
            options.push(Expr::vpack(Expr::vext0(expr.clone()), Expr::vext1(expr.clone())));
        }
        Type::Pair(_, _) => {
            options.push(Expr::pair(Expr::fst(expr.clone()), Expr::snd(expr.clone())));
        }
        Type::Option(_) => {
            options.push(Expr::if_expr(Expr::Bool(true), expr.clone(), expr.clone()));
        }
        Type::Arrow(arg_ty, ret_ty) => {
            if let Expr::Lam(lty, body) = expr {
                if let Some(body_exp) = safe_expand_open(body, ret_ty, rng) {
                    options.push(Expr::lam(lty.clone(), body_exp));
                }
            }
            options.push(Expr::lam(
                (**arg_ty).clone(),
                Expr::app(expr.shift(1, 0), Expr::Var(0)),
            ));
        }
    }

    let valid: Vec<Expr> = options
        .into_iter()
        .filter(|e| e != expr && is_valid_candidate(e, ty, max_tokens))
        .collect();
    if valid.is_empty() {
        None
    } else {
        Some(valid[rng.random_range(0..valid.len())].clone())
    }
}

fn safe_expand_open<R: Rng>(expr: &Expr, ty: &Type, rng: &mut R) -> Option<Expr> {
    match ty {
        Type::Int => Some(match rng.random_range(0..4) {
            0 => Expr::add(expr.clone(), Expr::Int(0)),
            1 => Expr::bit_xor(expr.clone(), Expr::Int(0)),
            2 => Expr::fst(Expr::pair(expr.clone(), Expr::Int(0))),
            _ => Expr::mul(expr.clone(), Expr::Int(1)),
        }),
        Type::Bool => Some(Expr::not_expr(Expr::not_expr(expr.clone()))),
        Type::Vec2 => Some(Expr::vadd(expr.clone(), Expr::vsplat(Expr::Int(0)))),
        Type::Arrow(_, ret) => {
            if let Expr::Lam(lty, body) = expr {
                safe_expand_open(body, ret, rng).map(|b| Expr::lam(lty.clone(), b))
            } else {
                None
            }
        }
        _ => None,
    }
}
