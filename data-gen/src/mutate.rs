use crate::traces::{run_execution_profile, ExecutionProfile};
use core_lang::{check_closed, int_literal_index, tokenize, Expr, Type};
use rand::seq::SliceRandom;
use rand::Rng;

/// Enumerate 1-node type-preserving mutations of a Milo-Core v3 `Expr`.
pub fn one_node_mutations(expr: &Expr) -> Vec<Expr> {
    let mut out = Vec::new();
    let mut env = Vec::new();
    collect_mutations(expr, &mut env, &mut out);
    out
}

fn collect_mutations(expr: &Expr, env: &mut Vec<Type>, out: &mut Vec<Expr>) {
    match expr {
        Expr::Var(idx) => {
            let i = *idx as usize;
            if i < env.len() {
                let target_ty = &env[env.len() - 1 - i];
                for (other_idx, ty) in env.iter().rev().enumerate() {
                    if other_idx != i && ty == target_ty && other_idx < core_lang::MAX_VAR {
                        out.push(Expr::Var(other_idx as u8));
                    }
                }
            }
        }
        Expr::Int(n) => {
            for delta in [-1, 1, -2, 2, -5, 5] {
                let cand = n.wrapping_add(delta);
                if int_literal_index(cand).is_some() {
                    out.push(Expr::Int(cand));
                }
            }
            if *n != 0 {
                out.push(Expr::Int(0));
            }
            if *n != 1 {
                out.push(Expr::Int(1));
            }
        }
        Expr::Bool(b) => out.push(Expr::Bool(!b)),
        Expr::None(_) => {}
        Expr::Lam(arg_ty, body) => {
            env.push(arg_ty.clone());
            let mut bm = Vec::new();
            collect_mutations(body, env, &mut bm);
            env.pop();
            for m in bm {
                out.push(Expr::lam(arg_ty.clone(), m));
            }
        }
        Expr::App(f, a) => mutate_bin_children(f, a, env, Expr::app, out),
        Expr::Add(a, b) => {
            out.push(Expr::sub((**a).clone(), (**b).clone()));
            out.push(Expr::mul((**a).clone(), (**b).clone()));
            out.push(Expr::bit_xor((**a).clone(), (**b).clone()));
            mutate_bin_children(a, b, env, Expr::add, out);
        }
        Expr::Sub(a, b) => {
            out.push(Expr::add((**a).clone(), (**b).clone()));
            if a != b {
                out.push(Expr::sub((**b).clone(), (**a).clone()));
            }
            mutate_bin_children(a, b, env, Expr::sub, out);
        }
        Expr::Mul(a, b) => {
            out.push(Expr::add((**a).clone(), (**b).clone()));
            out.push(Expr::shl((**a).clone(), (**b).clone()));
            mutate_bin_children(a, b, env, Expr::mul, out);
        }
        Expr::Div(a, b) => {
            out.push(Expr::rem((**a).clone(), (**b).clone()));
            out.push(Expr::shr((**a).clone(), (**b).clone()));
            mutate_bin_children(a, b, env, Expr::div, out);
        }
        Expr::Rem(a, b) => {
            out.push(Expr::div((**a).clone(), (**b).clone()));
            out.push(Expr::bit_and((**a).clone(), (**b).clone()));
            mutate_bin_children(a, b, env, Expr::rem, out);
        }
        Expr::Neg(a) => {
            out.push((**a).clone());
            out.push(Expr::abs((**a).clone()));
            mutate_un_child(a, env, Expr::neg, out);
        }
        Expr::Abs(a) => {
            out.push((**a).clone());
            out.push(Expr::neg((**a).clone()));
            mutate_un_child(a, env, Expr::abs, out);
        }
        Expr::BitAnd(a, b) => {
            out.push(Expr::bit_or((**a).clone(), (**b).clone()));
            out.push(Expr::bit_xor((**a).clone(), (**b).clone()));
            mutate_bin_children(a, b, env, Expr::bit_and, out);
        }
        Expr::BitOr(a, b) => {
            out.push(Expr::bit_and((**a).clone(), (**b).clone()));
            out.push(Expr::bit_xor((**a).clone(), (**b).clone()));
            mutate_bin_children(a, b, env, Expr::bit_or, out);
        }
        Expr::BitXor(a, b) => {
            out.push(Expr::bit_and((**a).clone(), (**b).clone()));
            out.push(Expr::add((**a).clone(), (**b).clone()));
            mutate_bin_children(a, b, env, Expr::bit_xor, out);
        }
        Expr::Shl(a, b) => {
            out.push(Expr::shr((**a).clone(), (**b).clone()));
            out.push(Expr::mul((**a).clone(), (**b).clone()));
            mutate_bin_children(a, b, env, Expr::shl, out);
        }
        Expr::Shr(a, b) => {
            out.push(Expr::shl((**a).clone(), (**b).clone()));
            mutate_bin_children(a, b, env, Expr::shr, out);
        }
        Expr::Min(a, b) => {
            out.push(Expr::max_expr((**a).clone(), (**b).clone()));
            mutate_bin_children(a, b, env, Expr::min_expr, out);
        }
        Expr::Max(a, b) => {
            out.push(Expr::min_expr((**a).clone(), (**b).clone()));
            mutate_bin_children(a, b, env, Expr::max_expr, out);
        }
        Expr::Eq(a, b) => {
            out.push(Expr::ne((**a).clone(), (**b).clone()));
            out.push(Expr::lt((**a).clone(), (**b).clone()));
            out.push(Expr::le((**a).clone(), (**b).clone()));
            mutate_bin_children(a, b, env, Expr::eq, out);
        }
        Expr::Ne(a, b) => {
            out.push(Expr::eq((**a).clone(), (**b).clone()));
            out.push(Expr::lt((**a).clone(), (**b).clone()));
            mutate_bin_children(a, b, env, Expr::ne, out);
        }
        Expr::Lt(a, b) => {
            out.push(Expr::le((**a).clone(), (**b).clone()));
            out.push(Expr::eq((**a).clone(), (**b).clone()));
            if a != b {
                out.push(Expr::lt((**b).clone(), (**a).clone()));
            }
            mutate_bin_children(a, b, env, Expr::lt, out);
        }
        Expr::Le(a, b) => {
            out.push(Expr::lt((**a).clone(), (**b).clone()));
            out.push(Expr::eq((**a).clone(), (**b).clone()));
            if a != b {
                out.push(Expr::le((**b).clone(), (**a).clone()));
            }
            mutate_bin_children(a, b, env, Expr::le, out);
        }
        Expr::Not(a) => {
            out.push((**a).clone());
            mutate_un_child(a, env, Expr::not_expr, out);
        }
        Expr::If(c, t, e) => {
            if t != e {
                out.push(Expr::if_expr((**c).clone(), (**e).clone(), (**t).clone()));
            }
            mutate_tri_children(c, t, e, env, Expr::if_expr, out);
        }
        Expr::Pair(a, b) => mutate_bin_children(a, b, env, Expr::pair, out),
        Expr::Fst(p) => mutate_un_child(p, env, Expr::fst, out),
        Expr::Snd(p) => mutate_un_child(p, env, Expr::snd, out),
        Expr::Some(x) => mutate_un_child(x, env, Expr::some, out),
        Expr::MatchOpt(o, n, s) => mutate_tri_children(o, n, s, env, Expr::match_opt, out),
        Expr::VPack(a, b) => {
            if a != b {
                out.push(Expr::vpack((**b).clone(), (**a).clone()));
            }
            mutate_bin_children(a, b, env, Expr::vpack, out);
        }
        Expr::VSplat(a) => mutate_un_child(a, env, Expr::vsplat, out),
        Expr::VAdd(a, b) => {
            out.push(Expr::vsub((**a).clone(), (**b).clone()));
            out.push(Expr::vmul((**a).clone(), (**b).clone()));
            mutate_bin_children(a, b, env, Expr::vadd, out);
        }
        Expr::VSub(a, b) => {
            out.push(Expr::vadd((**a).clone(), (**b).clone()));
            if a != b {
                out.push(Expr::vsub((**b).clone(), (**a).clone()));
            }
            mutate_bin_children(a, b, env, Expr::vsub, out);
        }
        Expr::VMul(a, b) => {
            out.push(Expr::vadd((**a).clone(), (**b).clone()));
            mutate_bin_children(a, b, env, Expr::vmul, out);
        }
        Expr::VMin(a, b) => {
            out.push(Expr::vmax((**a).clone(), (**b).clone()));
            mutate_bin_children(a, b, env, Expr::vmin, out);
        }
        Expr::VMax(a, b) => {
            out.push(Expr::vmin((**a).clone(), (**b).clone()));
            mutate_bin_children(a, b, env, Expr::vmax, out);
        }
        Expr::VExt0(v) => {
            out.push(Expr::vext1((**v).clone()));
            mutate_un_child(v, env, Expr::vext0, out);
        }
        Expr::VExt1(v) => {
            out.push(Expr::vext0((**v).clone()));
            mutate_un_child(v, env, Expr::vext1, out);
        }
    }
}

fn mutate_un_child(a: &Expr, env: &mut Vec<Type>, ctor: fn(Expr) -> Expr, out: &mut Vec<Expr>) {
    let mut am = Vec::new();
    collect_mutations(a, env, &mut am);
    for m in am {
        out.push(ctor(m));
    }
}

fn mutate_bin_children(
    a: &Expr,
    b: &Expr,
    env: &mut Vec<Type>,
    ctor: fn(Expr, Expr) -> Expr,
    out: &mut Vec<Expr>,
) {
    let mut am = Vec::new();
    collect_mutations(a, env, &mut am);
    for m in am {
        out.push(ctor(m, b.clone()));
    }
    let mut bm = Vec::new();
    collect_mutations(b, env, &mut bm);
    for m in bm {
        out.push(ctor(a.clone(), m));
    }
}

fn mutate_tri_children(
    a: &Expr,
    b: &Expr,
    c: &Expr,
    env: &mut Vec<Type>,
    ctor: fn(Expr, Expr, Expr) -> Expr,
    out: &mut Vec<Expr>,
) {
    let mut am = Vec::new();
    collect_mutations(a, env, &mut am);
    for m in am {
        out.push(ctor(m, b.clone(), c.clone()));
    }
    let mut bm = Vec::new();
    collect_mutations(b, env, &mut bm);
    for m in bm {
        out.push(ctor(a.clone(), m, c.clone()));
    }
    let mut cm = Vec::new();
    collect_mutations(c, env, &mut cm);
    for m in cm {
        out.push(ctor(a.clone(), b.clone(), m));
    }
}

pub fn generate_hard_negative<R: Rng>(
    anchor: &Expr,
    expected_type: &Type,
    anchor_profile: &ExecutionProfile,
    probes: &[Vec<Expr>],
    max_tokens: usize,
    fuel: usize,
    rng: &mut R,
) -> Option<(Expr, ExecutionProfile)> {
    let mut candidates = one_node_mutations(anchor);
    candidates.shuffle(rng);

    let anchor_outputs = anchor_profile.outputs();
    for cand in candidates.into_iter().take(24) {
        if check_closed(&cand).ok().as_ref() != Some(expected_type) {
            continue;
        }
        let Ok(toks) = tokenize(&cand, &[]) else {
            continue;
        };
        if toks.len() > max_tokens {
            continue;
        }
        let Ok(prof) = run_execution_profile(&cand, probes, fuel) else {
            continue;
        };
        if prof.outputs() != anchor_outputs {
            return Some((cand, prof));
        }
    }
    None
}
