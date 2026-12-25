use core_lang::{check_closed, Expr, Type};
use data_gen::traces::{canonical_probes, run_execution_profile, GroundOutput};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use serde::{Deserialize, Serialize};
use thiserror::Error;

#[derive(Clone, Debug, PartialEq, Eq, Error)]
pub enum FuzzError {
    #[error("type error: {0}")]
    Type(#[from] core_lang::TypeError),
    #[error("type mismatch between original ({orig}) and candidate ({cand})")]
    TypeMismatch { orig: Type, cand: Type },
    #[error("interaction net reduction failed: {0}")]
    Reduce(#[from] inet_runtime::ReduceError),
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum FuzzOutcome {
    Equivalent {
        num_probes: usize,
        orig_total_steps: usize,
        cand_total_steps: usize,
        orig_peak_nodes: usize,
        cand_peak_nodes: usize,
        orig_dup_count: usize,
        cand_dup_count: usize,
    },
    Counterexample {
        probe_index: usize,
        orig_output: GroundOutput,
        cand_output: GroundOutput,
    },
}

/// Build an extended fuzzing suite combining canonical probes with extra randomized 64-bit edge inputs.
pub fn build_fuzz_probes(ty: &Type, num_probes: usize, seed: u64) -> Vec<Vec<Expr>> {
    let (arg_tys, _) = ty.split_arrows();
    if arg_tys.is_empty() {
        return vec![vec![]];
    }

    let base_k = num_probes.min(8);
    let mut probes = canonical_probes(ty, base_k);
    if num_probes <= base_k {
        return probes;
    }

    let mut rng = StdRng::seed_from_u64(seed);
    let ho_pool = [
        Expr::lam(Type::Int, Expr::Var(0)),
        Expr::lam(Type::Int, Expr::add(Expr::Var(0), Expr::Int(1))),
        Expr::lam(Type::Int, Expr::sub(Expr::Var(0), Expr::Int(3))),
        Expr::lam(Type::Int, Expr::shl(Expr::Var(0), Expr::Int(1))),
        Expr::lam(Type::Int, Expr::neg(Expr::Var(0))),
        Expr::lam(Type::Int, Expr::max_expr(Expr::Var(0), Expr::Int(0))),
        Expr::lam(Type::Int, Expr::bit_xor(Expr::Var(0), Expr::Int(15))),
    ];
    let edge_ints: [i64; 10] = [
        0,
        1,
        -1,
        16,
        -16,
        1024,
        -1024,
        1 << 30,
        -(1 << 30),
        i64::MAX / 4,
    ];

    for i in base_k..num_probes {
        let mut tuple = Vec::with_capacity(arg_tys.len());
        for arg_ty in &arg_tys {
            tuple.push(rand_probe_for_type(arg_ty, i, &edge_ints, &ho_pool, &mut rng));
        }
        probes.push(tuple);
    }

    probes
}

fn rand_probe_for_type(
    ty: &Type,
    i: usize,
    edge_ints: &[i64],
    ho_pool: &[Expr],
    rng: &mut StdRng,
) -> Expr {
    match ty {
        Type::Int => {
            if i % 4 == 0 {
                Expr::Int(edge_ints[rng.random_range(0..edge_ints.len())])
            } else {
                Expr::Int(rng.random_range(-64..=64))
            }
        }
        Type::Bool => Expr::Bool(rng.random_bool(0.5)),
        Type::Vec2 => Expr::vpack(
            rand_probe_for_type(&Type::Int, i, edge_ints, ho_pool, rng),
            rand_probe_for_type(&Type::Int, i + 1, edge_ints, ho_pool, rng),
        ),
        Type::Pair(a, b) => Expr::pair(
            rand_probe_for_type(a, i, edge_ints, ho_pool, rng),
            rand_probe_for_type(b, i + 1, edge_ints, ho_pool, rng),
        ),
        Type::Option(inner) => {
            if rng.random_bool(0.3) {
                Expr::none((**inner).clone())
            } else {
                Expr::some(rand_probe_for_type(inner, i, edge_ints, ho_pool, rng))
            }
        }
        Type::Arrow(a, b) if matches!((a.as_ref(), b.as_ref()), (Type::Int, Type::Int)) => {
            ho_pool[rng.random_range(0..ho_pool.len())].clone()
        }
        Type::Arrow(a, b) if matches!((a.as_ref(), b.as_ref()), (Type::Int, Type::Bool)) => {
            let k = rng.random_range(-8..=8);
            if rng.random_bool(0.5) {
                Expr::lam(Type::Int, Expr::lt(Expr::Var(0), Expr::Int(k)))
            } else {
                Expr::lam(Type::Int, Expr::eq(Expr::Var(0), Expr::Int(k)))
            }
        }
        other => default_val(other),
    }
}

fn default_val(ty: &Type) -> Expr {
    match ty {
        Type::Int => Expr::Int(0),
        Type::Bool => Expr::Bool(false),
        Type::Vec2 => Expr::vsplat(Expr::Int(0)),
        Type::Pair(a, b) => Expr::pair(default_val(a), default_val(b)),
        Type::Option(t) => Expr::none((**t).clone()),
        Type::Arrow(a, b) => Expr::lam((**a).clone(), default_val(b)),
    }
}

/// Clamp any `Type::Int` probe arguments into `param_bounds[i] = Some((lo, hi))` so bounded
/// fuzzing only tests valid in-range inputs while preserving exact step/node profiling.
fn clamp_probes_to_bounds(
    probes: &mut [Vec<Expr>],
    param_bounds: &[Option<(i64, i64)>],
) {
    for (p_idx, tuple) in probes.iter_mut().enumerate() {
        for (i, expr) in tuple.iter_mut().enumerate() {
            if let (Expr::Int(n), Some(Some((lo, hi)))) = (expr, param_bounds.get(i)) {
                if lo <= hi {
                    if p_idx == 0 {
                        *n = *lo;
                    } else if p_idx == 1 {
                        *n = *hi;
                    } else if p_idx == 2 {
                        *n = lo.saturating_add(hi.saturating_sub(*lo) / 2);
                    } else {
                        *n = (*n).clamp(*lo, *hi);
                    }
                }
            }
        }
    }
}

/// Fast bounded equivalence check via `inet-runtime` execution over `num_probes` inputs,
/// optionally restricting integer probe arguments to `param_bounds`.
pub fn fuzz_equiv_with_bounds(
    orig: &Expr,
    cand: &Expr,
    num_probes: usize,
    fuel: usize,
    param_bounds: Option<&[Option<(i64, i64)>]>,
) -> Result<FuzzOutcome, FuzzError> {
    let ty_orig = check_closed(orig)?;
    let ty_cand = check_closed(cand)?;
    if ty_orig != ty_cand {
        return Err(FuzzError::TypeMismatch {
            orig: ty_orig,
            cand: ty_cand,
        });
    }

    let mut probes = build_fuzz_probes(&ty_orig, num_probes, 0xF022_E01F);
    if let Some(bounds) = param_bounds {
        if bounds.iter().any(Option::is_some) {
            clamp_probes_to_bounds(&mut probes, bounds);
        }
    }
    let p_orig = run_execution_profile(orig, &probes, fuel)?;
    let p_cand = run_execution_profile(cand, &probes, fuel)?;

    for (idx, (t1, t2)) in p_orig.traces.iter().zip(p_cand.traces.iter()).enumerate() {
        if t1.output != t2.output {
            return Ok(FuzzOutcome::Counterexample {
                probe_index: idx,
                orig_output: t1.output,
                cand_output: t2.output,
            });
        }
    }

    Ok(FuzzOutcome::Equivalent {
        num_probes: probes.len(),
        orig_total_steps: p_orig.total_trace_steps,
        cand_total_steps: p_cand.total_trace_steps,
        orig_peak_nodes: p_orig.max_peak_nodes,
        cand_peak_nodes: p_cand.max_peak_nodes,
        orig_dup_count: p_orig.total_dup_count,
        cand_dup_count: p_cand.total_dup_count,
    })
}

/// Fast bounded equivalence check via `inet-runtime` execution over `num_probes` inputs.
pub fn fuzz_equiv(
    orig: &Expr,
    cand: &Expr,
    num_probes: usize,
    fuel: usize,
) -> Result<FuzzOutcome, FuzzError> {
    fuzz_equiv_with_bounds(orig, cand, num_probes, fuel, None)
}
