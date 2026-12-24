use core_lang::{tokenize_ids, Expr, Type};
use inet_runtime::{eval_inet_applied_metrics, eval_inet_metrics, NetValue, ReduceError};
use serde::{Deserialize, Serialize};
use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};

/// Concrete ground output of a Milo-Core v3 execution trace (`Int(i64)`, `Bool`, or `Vec2`).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum GroundOutput {
    Int(i64),
    Bool(bool),
    Vec2(i64, i64),
}

impl GroundOutput {
    pub fn from_net_value(v: NetValue) -> Option<Self> {
        match v {
            NetValue::Int(n) => Some(GroundOutput::Int(n)),
            NetValue::Bool(b) => Some(GroundOutput::Bool(b)),
            NetValue::Vec2(a, b) => Some(GroundOutput::Vec2(a, b)),
            _ => None,
        }
    }

    /// Output kind tag: `0 = Int`, `1 = Bool`, `2 = Vec2`.
    pub fn kind_id(self) -> u8 {
        match self {
            GroundOutput::Int(_) => 0,
            GroundOutput::Bool(_) => 1,
            GroundOutput::Vec2(_, _) => 2,
        }
    }

    pub fn lo_hi(self) -> (i64, i64) {
        match self {
            GroundOutput::Int(n) => (n, 0),
            GroundOutput::Bool(b) => (i64::from(b), 0),
            GroundOutput::Vec2(a, b) => (a, b),
        }
    }
}

/// A single `(s_in, s_out, steps, peak_live_nodes, dup_count)` execution trace entry.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TraceEntry {
    pub input_tokens: Vec<Vec<u8>>,
    pub output: GroundOutput,
    pub steps: usize,
    pub peak_live_nodes: usize,
    pub dup_count: usize,
}

/// Complete 3-axis execution profile (time, peak space, linearity/dup_count) over canonical probes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExecutionProfile {
    pub traces: Vec<TraceEntry>,
    pub static_steps: usize,
    pub total_trace_steps: usize,
    pub max_peak_nodes: usize,
    pub total_dup_count: usize,
}

impl ExecutionProfile {
    pub fn outputs(&self) -> Vec<GroundOutput> {
        self.traces.iter().map(|t| t.output).collect()
    }

    /// Strong SplitMix64-mixed hash of `(type_signature, canonical_outputs)` for zero-leakage splits.
    pub fn behavior_hash(&self, ty: &Type) -> u64 {
        let mut h = DefaultHasher::new();
        ty.hash(&mut h);
        for t in &self.traces {
            t.output.hash(&mut h);
        }
        let mut z = h.finish().wrapping_add(0x9E37_79B9_7F4A_7C15);
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
}

fn ho_int_fn_pool() -> Vec<Expr> {
    vec![
        Expr::lam(Type::Int, Expr::Var(0)),
        Expr::lam(Type::Int, Expr::add(Expr::Var(0), Expr::Int(1))),
        Expr::lam(Type::Int, Expr::sub(Expr::Var(0), Expr::Int(1))),
        Expr::lam(Type::Int, Expr::shl(Expr::Var(0), Expr::Int(1))),
        Expr::lam(Type::Int, Expr::neg(Expr::Var(0))),
        Expr::lam(Type::Int, Expr::Int(5)),
        Expr::lam(Type::Int, Expr::max_expr(Expr::Var(0), Expr::Int(0))),
        Expr::lam(Type::Int, Expr::bit_xor(Expr::Var(0), Expr::Int(15))),
    ]
}

const INT_PROBES: [i64; 8] = [0, 1, -1, 5, -17, 64, -257, 1025];
const INT_PROBES_2: [i64; 8] = [0, -1, 3, -8, 32, -128, 256, -1024];
const INT_PROBES_3: [i64; 8] = [1, 0, -2, 7, -33, 127, -512, 2048];
const INT_PROBES_4: [i64; 8] = [-2, 4, 0, -1, 16, -65, 512, -4096];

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
            let expr = probe_expr_for_type(arg_ty, i, arg_idx, &ho_pool);
            tuple.push(expr);
        }
        probes.push(tuple);
    }
    probes
}

fn probe_int(i: usize, salt: usize) -> i64 {
    match salt % 4 {
        0 => INT_PROBES[i % INT_PROBES.len()],
        1 => INT_PROBES_2[(i + salt) % INT_PROBES_2.len()],
        2 => INT_PROBES_3[(i + salt) % INT_PROBES_3.len()],
        _ => INT_PROBES_4[(i + salt) % INT_PROBES_4.len()],
    }
}

fn probe_expr_for_type(ty: &Type, i: usize, salt: usize, ho_pool: &[Expr]) -> Expr {
    match ty {
        Type::Int => Expr::Int(probe_int(i, salt)),
        Type::Bool => Expr::Bool(((i + salt) % 2) == 0),
        Type::Vec2 => Expr::vpack(
            Expr::Int(probe_int(i, salt)),
            Expr::Int(probe_int(i + 3, salt + 1)),
        ),
        Type::Pair(a, b) => Expr::pair(
            probe_expr_for_type(a, i, salt, ho_pool),
            probe_expr_for_type(b, i + 2, salt + 1, ho_pool),
        ),
        Type::Option(inner) => {
            if (i + salt) % 3 == 0 {
                Expr::none((**inner).clone())
            } else {
                Expr::some(probe_expr_for_type(inner, i, salt, ho_pool))
            }
        }
        Type::Arrow(a, b) if matches!((a.as_ref(), b.as_ref()), (Type::Int, Type::Int)) => {
            ho_pool[(i + salt) % ho_pool.len()].clone()
        }
        Type::Arrow(a, b) if matches!((a.as_ref(), b.as_ref()), (Type::Int, Type::Bool)) => {
            if i % 2 == 0 {
                Expr::lam(Type::Int, Expr::lt(Expr::Var(0), Expr::Int(0)))
            } else {
                Expr::lam(Type::Int, Expr::eq(Expr::Var(0), Expr::Int(0)))
            }
        }
        other => default_inhabitant(other),
    }
}

fn default_inhabitant(ty: &Type) -> Expr {
    match ty {
        Type::Int => Expr::Int(0),
        Type::Bool => Expr::Bool(false),
        Type::Vec2 => Expr::vsplat(Expr::Int(0)),
        Type::Pair(a, b) => Expr::pair(default_inhabitant(a), default_inhabitant(b)),
        Type::Option(t) => Expr::none((**t).clone()),
        Type::Arrow(a, b) => Expr::lam((**a).clone(), default_inhabitant(b)),
    }
}

pub fn run_execution_profile(
    expr: &Expr,
    probes: &[Vec<Expr>],
    fuel: usize,
) -> Result<ExecutionProfile, ReduceError> {
    let static_m = eval_inet_metrics(expr, fuel)?;
    let static_steps = static_m.steps;
    let mut max_peak_nodes = static_m.peak_live_nodes;

    if probes.len() == 1 && probes[0].is_empty() {
        let out = GroundOutput::from_net_value(static_m.value).ok_or(ReduceError::NonValueRoot {
            agent: inet_runtime::Agent::Lam { level: 0 },
        })?;
        return Ok(ExecutionProfile {
            traces: vec![TraceEntry {
                input_tokens: vec![],
                output: out,
                steps: static_steps,
                peak_live_nodes: max_peak_nodes,
                dup_count: static_m.dup_count,
            }],
            static_steps,
            total_trace_steps: static_steps,
            max_peak_nodes,
            total_dup_count: static_m.dup_count,
        });
    }

    let mut traces = Vec::with_capacity(probes.len());
    let mut total_trace_steps = 0usize;
    let mut total_dup_count = 0usize;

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
        total_dup_count += m.dup_count;
        if m.peak_live_nodes > max_peak_nodes {
            max_peak_nodes = m.peak_live_nodes;
        }
        traces.push(TraceEntry {
            input_tokens,
            output: out,
            steps: m.steps,
            peak_live_nodes: m.peak_live_nodes,
            dup_count: m.dup_count,
        });
    }

    Ok(ExecutionProfile {
        traces,
        static_steps,
        total_trace_steps,
        max_peak_nodes,
        total_dup_count,
    })
}
