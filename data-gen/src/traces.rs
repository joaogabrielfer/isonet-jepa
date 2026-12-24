use core_lang::{tokenize_ids, Expr, Type};
use inet_runtime::{eval_inet_applied_metrics, eval_inet_metrics, NetValue, ReduceError};
use serde::{Deserialize, Serialize};
use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};

/// Concrete ground output of an execution trace.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum GroundOutput {
    Int(i32),
    Bool(bool),
}

impl GroundOutput {
    pub fn from_net_value(v: NetValue) -> Option<Self> {
        match v {
            NetValue::Int(n) => Some(GroundOutput::Int(n)),
            NetValue::Bool(b) => Some(GroundOutput::Bool(b)),
            NetValue::Lam => None,
        }
    }

    pub fn is_bool(self) -> bool {
        matches!(self, GroundOutput::Bool(_))
    }

    /// Canonical integer encoding (exact `i32` for `Int`, `0/1` for `Bool`).
    pub fn as_i32(self) -> i32 {
        match self {
            GroundOutput::Int(n) => n,
            GroundOutput::Bool(b) => i32::from(b),
        }
    }
}

/// A single `(s_in, s_out, steps)` execution trace entry.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TraceEntry {
    /// Prefix token IDs for each input argument expression (empty for ground expressions).
    pub input_tokens: Vec<Vec<u8>>,
    /// Ground output value.
    pub output: GroundOutput,
    /// Exact Interaction Net reduction step count for this input.
    pub steps: usize,
    /// Peak simultaneously live Interaction Net nodes during reduction (space cost).
    pub peak_live_nodes: usize,
}

/// Complete execution profile of a program over a canonical probe suite.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExecutionProfile {
    pub traces: Vec<TraceEntry>,
    /// Exact static interaction steps when lowering and reducing `expr` without arguments.
    pub static_steps: usize,
    /// Sum of interaction steps across all probes (for ground expressions, equals `static_steps`).
    pub total_trace_steps: usize,
    /// Peak live Interaction Net nodes observed across all probes (exact space cost).
    pub max_peak_nodes: usize,
}

impl ExecutionProfile {
    /// Mean interaction steps per trace (exact cost metric used by the superoptimizer).
    pub fn mean_steps(&self) -> f64 {
        if self.traces.is_empty() {
            self.static_steps as f64
        } else {
            self.total_trace_steps as f64 / self.traces.len() as f64
        }
    }

    /// Outputs vector for fast behavioral comparison.
    pub fn outputs(&self) -> Vec<GroundOutput> {
        self.traces.iter().map(|t| t.output).collect()
    }

    /// Deterministic hash of `(type_signature, canonical_outputs)` used to group
    /// semantically equivalent programs into the exact same train/val/test split.
    pub fn behavior_hash(&self, ty: &Type) -> u64 {
        let mut h = DefaultHasher::new();
        ty.hash(&mut h);
        for t in &self.traces {
            t.output.hash(&mut h);
        }
        h.finish()
    }
}

/// Canonical pool of closed `Int -> Int` functions used as probe arguments for higher-order types.
fn ho_int_fn_pool() -> Vec<Expr> {
    vec![
        // λx. x
        Expr::lam(Type::Int, Expr::Var(0)),
        // λx. x + 1
        Expr::lam(Type::Int, Expr::add(Expr::Var(0), Expr::Int(1))),
        // λx. x - 1
        Expr::lam(Type::Int, Expr::sub(Expr::Var(0), Expr::Int(1))),
        // λx. x + x
        Expr::lam(Type::Int, Expr::add(Expr::Var(0), Expr::Var(0))),
        // λx. 0 - x
        Expr::lam(Type::Int, Expr::sub(Expr::Int(0), Expr::Var(0))),
        // λx. 5
        Expr::lam(Type::Int, Expr::Int(5)),
        // λx. if x < 0 then 0 else x
        Expr::lam(
            Type::Int,
            Expr::if_expr(
                Expr::lt(Expr::Var(0), Expr::Int(0)),
                Expr::Int(0),
                Expr::Var(0),
            ),
        ),
        // λx. (x + x) + 1
        Expr::lam(
            Type::Int,
            Expr::add(Expr::add(Expr::Var(0), Expr::Var(0)), Expr::Int(1)),
        ),
    ]
}

const INT_PROBES: [i32; 8] = [0, 1, -1, 2, -3, 5, -7, 13];
const INT_PROBES_2: [i32; 8] = [0, -1, 2, 2, 4, -5, -7, 6];
const INT_PROBES_3: [i32; 8] = [1, 0, -2, 3, -4, 5, 0, -6];

/// Build `k` deterministic well-typed probe input tuples for `ty`.
///
/// For ground types (`Int`, `Bool`), returns a single empty argument tuple `[vec![]]`.
pub fn canonical_probes(ty: &Type, k: usize) -> Vec<Vec<Expr>> {
    let (arg_tys, _ret) = ty.split_arrows();
    if arg_tys.is_empty() {
        return vec![vec![]];
    }

    let ho_pool = ho_int_fn_pool();
    let mut probes = Vec::with_capacity(k);
    for i in 0..k {
        let mut tuple = Vec::with_capacity(arg_tys.len());
        for (arg_idx, arg_ty) in arg_tys.iter().enumerate() {
            let expr = match arg_ty {
                Type::Int => {
                    let val = match arg_idx % 3 {
                        0 => INT_PROBES[i % INT_PROBES.len()],
                        1 => INT_PROBES_2[(i + arg_idx) % INT_PROBES_2.len()],
                        _ => INT_PROBES_3[(i + arg_idx) % INT_PROBES_3.len()],
                    };
                    Expr::Int(val)
                }
                Type::Bool => Expr::Bool(((i + arg_idx) % 2) == 0),
                Type::Arrow(a, b) if matches!((a.as_ref(), b.as_ref()), (Type::Int, Type::Int)) => {
                    ho_pool[(i + arg_idx) % ho_pool.len()].clone()
                }
                Type::Arrow(a, b)
                    if matches!((a.as_ref(), b.as_ref()), (Type::Int, Type::Bool)) =>
                {
                    if i % 2 == 0 {
                        Expr::lam(Type::Int, Expr::lt(Expr::Var(0), Expr::Int(0)))
                    } else {
                        Expr::lam(Type::Int, Expr::eq(Expr::Var(0), Expr::Int(0)))
                    }
                }
                other => default_inhabitant(other),
            };
            tuple.push(expr);
        }
        probes.push(tuple);
    }
    probes
}

fn default_inhabitant(ty: &Type) -> Expr {
    match ty {
        Type::Int => Expr::Int(0),
        Type::Bool => Expr::Bool(false),
        Type::Arrow(a, b) => Expr::lam((**a).clone(), default_inhabitant(b)),
    }
}

/// Evaluate `expr` through `inet-runtime` across `probes`, recording exact traces & step counts.
pub fn run_execution_profile(
    expr: &Expr,
    probes: &[Vec<Expr>],
    fuel: usize,
) -> Result<ExecutionProfile, ReduceError> {
    let static_m = eval_inet_metrics(expr, fuel)?;
    let static_val = static_m.value;
    let static_steps = static_m.steps;
    let mut max_peak_nodes = static_m.peak_live_nodes;

    // Ground expression (no arguments): single trace entry directly from static evaluation.
    if probes.len() == 1 && probes[0].is_empty() {
        let out = GroundOutput::from_net_value(static_val).ok_or(ReduceError::NonValueRoot {
            agent: inet_runtime::Agent::Lam { level: 0 },
        })?;
        return Ok(ExecutionProfile {
            traces: vec![TraceEntry {
                input_tokens: vec![],
                output: out,
                steps: static_steps,
                peak_live_nodes: max_peak_nodes,
            }],
            static_steps,
            total_trace_steps: static_steps,
            max_peak_nodes,
        });
    }

    let mut traces = Vec::with_capacity(probes.len());
    let mut total_trace_steps = 0usize;

    for args in probes {
        let m = eval_inet_applied_metrics(expr, args, fuel)?;
        let out = GroundOutput::from_net_value(m.value).ok_or(ReduceError::NonValueRoot {
            agent: inet_runtime::Agent::Lam { level: 0 },
        })?;
        let input_tokens = args
            .iter()
            .map(|a| tokenize_ids(a, &[]).unwrap_or_default())
            .collect();
        total_trace_steps += m.steps;
        if m.peak_live_nodes > max_peak_nodes {
            max_peak_nodes = m.peak_live_nodes;
        }
        traces.push(TraceEntry {
            input_tokens,
            output: out,
            steps: m.steps,
            peak_live_nodes: m.peak_live_nodes,
        });
    }

    Ok(ExecutionProfile {
        traces,
        static_steps,
        total_trace_steps,
        max_peak_nodes,
    })
}
