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
    },
    Counterexample {
        probe_index: usize,
        orig_output: GroundOutput,
        cand_output: GroundOutput,
    },
}

/// Build an extended fuzzing suite combining canonical probes with extra randomized edge inputs.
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
        Expr::lam(Type::Int, Expr::add(Expr::Var(0), Expr::Var(0))),
        Expr::lam(Type::Int, Expr::sub(Expr::Int(7), Expr::Var(0))),
        Expr::lam(
            Type::Int,
            Expr::if_expr(
                Expr::lt(Expr::Var(0), Expr::Int(2)),
                Expr::Int(-5),
                Expr::add(Expr::Var(0), Expr::Int(4)),
            ),
        ),
    ];
    let edge_ints: [i32; 8] = [0, 1, -1, 16, -16, 100, -100, i32::MAX / 2];

    for i in base_k..num_probes {
        let mut tuple = Vec::with_capacity(arg_tys.len());
        for arg_ty in &arg_tys {
            let expr = match arg_ty {
                Type::Int => {
                    if i % 4 == 0 {
                        Expr::Int(edge_ints[rng.random_range(0..edge_ints.len())])
                    } else {
                        Expr::Int(rng.random_range(-64..=64))
                    }
                }
                Type::Bool => Expr::Bool(rng.random_bool(0.5)),
                Type::Arrow(a, b) if matches!((a.as_ref(), b.as_ref()), (Type::Int, Type::Int)) => {
                    ho_pool[rng.random_range(0..ho_pool.len())].clone()
                }
                Type::Arrow(a, b)
                    if matches!((a.as_ref(), b.as_ref()), (Type::Int, Type::Bool)) =>
                {
                    let k = rng.random_range(-8..=8);
                    if rng.random_bool(0.5) {
                        Expr::lam(Type::Int, Expr::lt(Expr::Var(0), Expr::Int(k)))
                    } else {
                        Expr::lam(Type::Int, Expr::eq(Expr::Var(0), Expr::Int(k)))
                    }
                }
                other => default_val(other),
            };
            tuple.push(expr);
        }
        probes.push(tuple);
    }

    probes
}

fn default_val(ty: &Type) -> Expr {
    match ty {
        Type::Int => Expr::Int(0),
        Type::Bool => Expr::Bool(false),
        Type::Arrow(a, b) => Expr::lam((**a).clone(), default_val(b)),
    }
}

/// Fast bounded equivalence check via `inet-runtime` execution over `num_probes` inputs.
pub fn fuzz_equiv(
    orig: &Expr,
    cand: &Expr,
    num_probes: usize,
    fuel: usize,
) -> Result<FuzzOutcome, FuzzError> {
    let ty_orig = check_closed(orig)?;
    let ty_cand = check_closed(cand)?;
    if ty_orig != ty_cand {
        return Err(FuzzError::TypeMismatch {
            orig: ty_orig,
            cand: ty_cand,
        });
    }

    let probes = build_fuzz_probes(&ty_orig, num_probes, 0xF022_E01F);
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
    })
}
