use crate::fuzz::{build_fuzz_probes, fuzz_equiv, FuzzOutcome};
use core_lang::{check_closed, tokenize, Expr, Type, TypeMaskDecoder};
use data_gen::egraph::{saturate_and_sample, RuleSet};
use data_gen::mutate::one_node_mutations;
use data_gen::traces::run_execution_profile;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct BaselineResult {
    pub orig_steps: usize,
    pub best_steps: usize,
    pub orig_peak_nodes: usize,
    pub best_peak_nodes: usize,
    pub best_expr_tokens: Vec<u8>,
    pub improved: bool,
    pub proposals_evaluated: usize,
}

/// Equality-saturation baseline (`egg` with either `Core` or `Extended` rules),
/// verified with `fuzz_equiv` and measured in exact Interaction Net steps.
pub fn egg_superoptimize(
    orig: &Expr,
    rule_set: RuleSet,
    num_probes: usize,
    max_tokens: usize,
    fuel: usize,
) -> Option<BaselineResult> {
    let ty = check_closed(orig).ok()?;
    let probes = build_fuzz_probes(&ty, num_probes, 0xE660_BA5E);
    let orig_prof = run_execution_profile(orig, &probes, fuel).ok()?;

    let mut rng = StdRng::seed_from_u64(0xE660_0001);
    let res = saturate_and_sample(orig, &ty, rule_set, max_tokens, &mut rng);

    let mut best_expr = orig.clone();
    let mut best_steps = orig_prof.total_trace_steps;
    let mut best_peak = orig_prof.max_peak_nodes;

    if res.best_expr != *orig {
        if let Ok(FuzzOutcome::Equivalent {
            cand_total_steps,
            cand_peak_nodes,
            ..
        }) = fuzz_equiv(orig, &res.best_expr, num_probes, fuel)
        {
            if cand_total_steps < best_steps
                || (cand_total_steps == best_steps && cand_peak_nodes < best_peak)
            {
                best_steps = cand_total_steps;
                best_peak = cand_peak_nodes;
                best_expr = res.best_expr;
            }
        }
    }

    let best_expr_tokens = core_lang::tokenize_ids(&best_expr, &[]).ok()?;
    Some(BaselineResult {
        orig_steps: orig_prof.total_trace_steps,
        best_steps,
        orig_peak_nodes: orig_prof.max_peak_nodes,
        best_peak_nodes: best_peak,
        best_expr_tokens,
        improved: best_steps < orig_prof.total_trace_steps,
        proposals_evaluated: res.egraph_nodes,
    })
}

/// STOKE-style Metropolis-Hastings MCMC superoptimizer baseline directly over our Core AST.
///
/// Uses a joint energy combining behavioral mismatch count on `probes` (correctness penalty)
/// and exact Interaction Net reduction steps (cost), exploring single-node mutations and
/// typed subtree replacements.
pub fn mcmc_superoptimize(
    orig: &Expr,
    budget_proposals: usize,
    num_probes: usize,
    max_tokens: usize,
    fuel: usize,
    seed: u64,
) -> Option<BaselineResult> {
    let ty = check_closed(orig).ok()?;
    let probes = build_fuzz_probes(&ty, num_probes, 0x570C_E000);
    let orig_prof = run_execution_profile(orig, &probes, fuel).ok()?;
    let target_outputs = orig_prof.outputs();

    let mut rng = StdRng::seed_from_u64(seed);
    let mut current = orig.clone();
    let mut cur_energy = orig_prof.total_trace_steps as f64;

    let mut best_equiv = orig.clone();
    let mut best_steps = orig_prof.total_trace_steps;
    let mut best_peak = orig_prof.max_peak_nodes;

    let beta = 0.25_f64;
    let mismatch_weight = 50.0_f64;

    for _step in 0..budget_proposals {
        let proposal = propose_mcmc_move(&current, &ty, max_tokens, &mut rng);
        let Some(cand) = proposal else { continue };
        if check_closed(&cand).ok().as_ref() != Some(&ty) {
            continue;
        }
        let Ok(toks) = tokenize(&cand, &[]) else {
            continue;
        };
        if toks.len() > max_tokens {
            continue;
        }
        let Ok(prof) = run_execution_profile(&cand, &probes, fuel) else {
            continue;
        };

        let mismatches = prof
            .outputs()
            .iter()
            .zip(target_outputs.iter())
            .filter(|(a, b)| a != b)
            .count();

        let cand_energy = (mismatches as f64) * mismatch_weight + (prof.total_trace_steps as f64);

        if mismatches == 0
            && (prof.total_trace_steps < best_steps
                || (prof.total_trace_steps == best_steps && prof.max_peak_nodes < best_peak))
        {
            // Double-check against a broader fuzz suite before accepting as best equivalent.
            if let Ok(FuzzOutcome::Equivalent { .. }) =
                fuzz_equiv(orig, &cand, num_probes.max(24), fuel)
            {
                best_steps = prof.total_trace_steps;
                best_peak = prof.max_peak_nodes;
                best_equiv = cand.clone();
            }
        }

        let accept = if cand_energy <= cur_energy {
            true
        } else {
            let p = (-beta * (cand_energy - cur_energy)).exp();
            rng.random_bool(p.clamp(0.0, 1.0))
        };

        if accept {
            current = cand;
            cur_energy = cand_energy;
        }
    }

    let best_expr_tokens = core_lang::tokenize_ids(&best_equiv, &[]).ok()?;
    Some(BaselineResult {
        orig_steps: orig_prof.total_trace_steps,
        best_steps,
        orig_peak_nodes: orig_prof.max_peak_nodes,
        best_peak_nodes: best_peak,
        best_expr_tokens,
        improved: best_steps < orig_prof.total_trace_steps,
        proposals_evaluated: budget_proposals,
    })
}

fn propose_mcmc_move<R: Rng>(
    expr: &Expr,
    expected_ty: &Type,
    max_tokens: usize,
    rng: &mut R,
) -> Option<Expr> {
    let r = rng.random_range(0..100);
    if r < 45 {
        // 1-node mutation
        let muts = one_node_mutations(expr);
        if muts.is_empty() {
            return None;
        }
        Some(muts[rng.random_range(0..muts.len())].clone())
    } else if r < 80 {
        // Subtree simplification / contraction (replace a random subexpression with a smaller
        // same-typed child, leaf, or variable in scope)
        let mut env = Vec::new();
        let mut candidates = Vec::new();
        collect_contractions(expr, &mut env, &mut candidates);
        if candidates.is_empty() {
            return None;
        }
        Some(candidates[rng.random_range(0..candidates.len())].clone())
    } else {
        // Fresh small random expression of the same type (global restart move)
        let depth = rng.random_range(0..=3);
        let mut dec = TypeMaskDecoder::new(expected_ty.clone(), depth, 1);
        while !dec.is_done() {
            if dec.tokens().len() >= max_tokens {
                return None;
            }
            let valid = dec.valid_tokens();
            let tok = valid[rng.random_range(0..valid.len())];
            dec.step(tok).ok()?;
        }
        dec.finish().ok()
    }
}

fn collect_contractions(expr: &Expr, env: &mut Vec<Type>, out: &mut Vec<Expr>) {
    let Ok(my_ty) = core_lang::type_check(expr, env) else {
        return;
    };

    // Replace entire subexpression with a matching in-scope variable or small constant
    for (idx, ty) in env.iter().rev().enumerate() {
        if *ty == my_ty && idx < core_lang::MAX_VAR {
            let v = Expr::Var(idx as u8);
            if v != *expr {
                out.push(v);
            }
        }
    }
    match my_ty {
        Type::Int => {
            for c in [0, 1, -1] {
                let lit = Expr::Int(c);
                if lit != *expr {
                    out.push(lit);
                }
            }
        }
        Type::Bool => {
            for b in [true, false] {
                let lit = Expr::Bool(b);
                if lit != *expr {
                    out.push(lit);
                }
            }
        }
        Type::Arrow(_, _) => {}
    }

    // Also allow lifting same-typed immediate children (e.g., `Add(a, b) -> a`, `If(c, t, e) -> t`)
    match expr {
        Expr::Add(a, b) | Expr::Sub(a, b) => {
            out.push((**a).clone());
            out.push((**b).clone());
            let mut a_c = Vec::new();
            collect_contractions(a, env, &mut a_c);
            for ac in a_c {
                out.push(if matches!(expr, Expr::Add(_, _)) {
                    Expr::add(ac, (**b).clone())
                } else {
                    Expr::sub(ac, (**b).clone())
                });
            }
            let mut b_c = Vec::new();
            collect_contractions(b, env, &mut b_c);
            for bc in b_c {
                out.push(if matches!(expr, Expr::Add(_, _)) {
                    Expr::add((**a).clone(), bc)
                } else {
                    Expr::sub((**a).clone(), bc)
                });
            }
        }
        Expr::If(c, t, e) => {
            out.push((**t).clone());
            out.push((**e).clone());
            let mut t_c = Vec::new();
            collect_contractions(t, env, &mut t_c);
            for tc in t_c {
                out.push(Expr::if_expr((**c).clone(), tc, (**e).clone()));
            }
            let mut e_c = Vec::new();
            collect_contractions(e, env, &mut e_c);
            for ec in e_c {
                out.push(Expr::if_expr((**c).clone(), (**t).clone(), ec));
            }
        }
        Expr::Lam(arg_ty, body) => {
            env.push(arg_ty.clone());
            let mut body_c = Vec::new();
            collect_contractions(body, env, &mut body_c);
            env.pop();
            for bc in body_c {
                out.push(Expr::lam(arg_ty.clone(), bc));
            }
        }
        Expr::App(f, a) => {
            if let Expr::Lam(_, body) = f.as_ref() {
                out.push(Expr::beta_subst(body, a));
            }
        }
        _ => {}
    }
}
