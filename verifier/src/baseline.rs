use crate::fuzz::{build_fuzz_probes, fuzz_equiv, FuzzOutcome};
use core_lang::{check_closed, tokenize, Expr, Type, TypeMaskDecoder};
use data_gen::egraph::{saturate_and_sample, RuleSet};
use data_gen::mutate::one_node_mutations;
use data_gen::pipeline::collect_fast_contractions;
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
    pub orig_dup_count: usize,
    pub best_dup_count: usize,
    pub uses_simd: bool,
    pub best_expr_tokens: Vec<u8>,
    pub improved: bool,
    pub proposals_evaluated: usize,
}

/// Extract top-K diverse e-graph expressions (`Omelette` / ML-guided e-graph bridge)
/// so the JEPA `CostHead` + `EquivEnergyHead` + `DiscreteASTFlow` can re-rank & seed
/// neural jumps from multiple structurally distinct e-graph basins in < 1 ms.
pub fn egg_extract_candidates(
    orig: &Expr,
    rule_set: RuleSet,
    max_tokens: usize,
    k: usize,
) -> Option<Vec<Vec<u8>>> {
    let ty = check_closed(orig).ok()?;
    let mut seen = std::collections::HashSet::new();
    let mut out = Vec::new();
    if let Ok(orig_toks) = core_lang::tokenize_ids(orig, &[]) {
        seen.insert(orig_toks.clone());
        out.push(orig_toks);
    }
    let mut rng = StdRng::seed_from_u64(0x0E1E_77E1);
    let rounds = k.clamp(1, 12);
    for _ in 0..rounds {
        let res = saturate_and_sample(orig, &ty, rule_set, max_tokens, &mut rng);
        for cand in [
            Some(res.best_expr),
            res.sampled_equiv,
            res.sampled_equiv2,
        ]
        .into_iter()
        .flatten()
        {
            if let Ok(toks) = core_lang::tokenize_ids(&cand, &[]) {
                if toks.len() <= max_tokens && seen.insert(toks.clone()) {
                    out.push(toks);
                    if out.len() >= k {
                        return Some(out);
                    }
                }
            }
        }
    }
    Some(out)
}

fn is_strictly_better(
    cand_steps: usize,
    cand_peak: usize,
    cand_dup: usize,
    best_steps: usize,
    best_peak: usize,
    best_dup: usize,
) -> bool {
    (cand_steps, cand_peak, cand_dup) < (best_steps, best_peak, best_dup)
}

/// Equality-saturation baseline (`egg` with either `Core` or `Extended` rules),
/// verified with `fuzz_equiv` and measured in exact Interaction Net 3-axis metrics.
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
    let mut best_dup = orig_prof.total_dup_count;

    if res.best_expr != *orig {
        if let Ok(FuzzOutcome::Equivalent {
            cand_total_steps,
            cand_peak_nodes,
            cand_dup_count,
            ..
        }) = fuzz_equiv(orig, &res.best_expr, num_probes, fuel)
        {
            if is_strictly_better(
                cand_total_steps,
                cand_peak_nodes,
                cand_dup_count,
                best_steps,
                best_peak,
                best_dup,
            ) {
                best_steps = cand_total_steps;
                best_peak = cand_peak_nodes;
                best_dup = cand_dup_count;
                best_expr = res.best_expr;
            }
        }
    }

    let uses_simd = best_expr.uses_simd();
    let best_expr_tokens = core_lang::tokenize_ids(&best_expr, &[]).ok()?;
    Some(BaselineResult {
        orig_steps: orig_prof.total_trace_steps,
        best_steps,
        orig_peak_nodes: orig_prof.max_peak_nodes,
        best_peak_nodes: best_peak,
        orig_dup_count: orig_prof.total_dup_count,
        best_dup_count: best_dup,
        uses_simd,
        best_expr_tokens,
        improved: best_steps < orig_prof.total_trace_steps,
        proposals_evaluated: res.egraph_nodes,
    })
}

/// STOKE-style Metropolis-Hastings MCMC superoptimizer baseline directly over Milo-Core v3 AST.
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
    let mut best_dup = orig_prof.total_dup_count;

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
            && is_strictly_better(
                prof.total_trace_steps,
                prof.max_peak_nodes,
                prof.total_dup_count,
                best_steps,
                best_peak,
                best_dup,
            )
        {
            if let Ok(FuzzOutcome::Equivalent { .. }) =
                fuzz_equiv(orig, &cand, num_probes.max(24), fuel)
            {
                best_steps = prof.total_trace_steps;
                best_peak = prof.max_peak_nodes;
                best_dup = prof.total_dup_count;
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

    let uses_simd = best_equiv.uses_simd();
    let best_expr_tokens = core_lang::tokenize_ids(&best_equiv, &[]).ok()?;
    Some(BaselineResult {
        orig_steps: orig_prof.total_trace_steps,
        best_steps,
        orig_peak_nodes: orig_prof.max_peak_nodes,
        best_peak_nodes: best_peak,
        orig_dup_count: orig_prof.total_dup_count,
        best_dup_count: best_dup,
        uses_simd,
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
        let muts = one_node_mutations(expr);
        if muts.is_empty() {
            return None;
        }
        Some(muts[rng.random_range(0..muts.len())].clone())
    } else if r < 80 {
        let mut env = Vec::new();
        let mut candidates = Vec::new();
        collect_fast_contractions(expr, &mut env, &mut candidates);
        if candidates.is_empty() {
            return None;
        }
        Some(candidates[rng.random_range(0..candidates.len())].clone())
    } else {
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
