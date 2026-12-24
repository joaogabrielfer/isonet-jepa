use crate::traces::{run_execution_profile, ExecutionProfile};
use core_lang::{check_closed, tokenize, Expr, Type, INT_MAX, INT_MIN};
use rand::seq::SliceRandom;
use rand::Rng;

/// Enumerate all 1-node type-preserving mutations of `expr` (keeping literals in vocab bounds).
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
                let cand = n + delta;
                if (INT_MIN..=INT_MAX).contains(&cand) {
                    out.push(Expr::Int(cand));
                }
            }
            if *n != 0 {
                out.push(Expr::Int(0));
            }
        }
        Expr::Bool(b) => {
            out.push(Expr::Bool(!b));
        }
        Expr::Lam(arg_ty, body) => {
            env.push(arg_ty.clone());
            let mut body_muts = Vec::new();
            collect_mutations(body, env, &mut body_muts);
            env.pop();
            for bm in body_muts {
                out.push(Expr::lam(arg_ty.clone(), bm));
            }
        }
        Expr::App(f, a) => {
            let mut f_muts = Vec::new();
            collect_mutations(f, env, &mut f_muts);
            for fm in f_muts {
                out.push(Expr::app(fm, (**a).clone()));
            }
            let mut a_muts = Vec::new();
            collect_mutations(a, env, &mut a_muts);
            for am in a_muts {
                out.push(Expr::app((**f).clone(), am));
            }
        }
        Expr::Add(a, b) => {
            // Op flip: Add -> Sub
            out.push(Expr::sub((**a).clone(), (**b).clone()));
            mutate_bin_children(a, b, env, Expr::add, out);
        }
        Expr::Sub(a, b) => {
            // Op flip: Sub -> Add
            out.push(Expr::add((**a).clone(), (**b).clone()));
            // Operand swap (non-commutative)
            if a != b {
                out.push(Expr::sub((**b).clone(), (**a).clone()));
            }
            mutate_bin_children(a, b, env, Expr::sub, out);
        }
        Expr::Eq(a, b) => {
            // Op flip: Eq -> Lt
            out.push(Expr::lt((**a).clone(), (**b).clone()));
            mutate_bin_children(a, b, env, Expr::eq, out);
        }
        Expr::Lt(a, b) => {
            // Op flip: Lt -> Eq
            out.push(Expr::eq((**a).clone(), (**b).clone()));
            // Operand swap (non-commutative)
            if a != b {
                out.push(Expr::lt((**b).clone(), (**a).clone()));
            }
            mutate_bin_children(a, b, env, Expr::lt, out);
        }
        Expr::If(c, t, e) => {
            // Branch swap
            if t != e {
                out.push(Expr::if_expr((**c).clone(), (**e).clone(), (**t).clone()));
            }
            let mut c_muts = Vec::new();
            collect_mutations(c, env, &mut c_muts);
            for cm in c_muts {
                out.push(Expr::if_expr(cm, (**t).clone(), (**e).clone()));
            }
            let mut t_muts = Vec::new();
            collect_mutations(t, env, &mut t_muts);
            for tm in t_muts {
                out.push(Expr::if_expr((**c).clone(), tm, (**e).clone()));
            }
            let mut e_muts = Vec::new();
            collect_mutations(e, env, &mut e_muts);
            for em in e_muts {
                out.push(Expr::if_expr((**c).clone(), (**t).clone(), em));
            }
        }
    }
}

fn mutate_bin_children(
    a: &Expr,
    b: &Expr,
    env: &mut Vec<Type>,
    ctor: fn(Expr, Expr) -> Expr,
    out: &mut Vec<Expr>,
) {
    let mut a_muts = Vec::new();
    collect_mutations(a, env, &mut a_muts);
    for am in a_muts {
        out.push(ctor(am, b.clone()));
    }
    let mut b_muts = Vec::new();
    collect_mutations(b, env, &mut b_muts);
    for bm in b_muts {
        out.push(ctor(a.clone(), bm));
    }
}

/// Find a 1-node type-preserving mutation of `anchor` verified to diverge behaviorally on `probes`.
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

    // Limit evaluation attempts per anchor for throughput.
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
