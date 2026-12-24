use crate::egraph::{saturate_and_sample, RuleSet};
use crate::export::{ExportError, ParquetStreamWriter};
use crate::mutate::{generate_hard_negative, one_node_mutations};
use crate::synth::{generate_expr, sample_signature, GenConfig};
use crate::traces::{canonical_probes, run_execution_profile};
use core_lang::{check_closed, tokenize, tokenize_ids, tokens::tokenize_type, Expr, Token, Type};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};

/// One complete verified training tuple exported by `data-gen`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DataRecord {
    pub id: u64,
    /// `"train"`, `"val"`, or `"test"`, grouped by `behavior_hash` (zero semantic leakage).
    pub split: String,
    pub behavior_hash: u64,
    /// Prefix token IDs of the target `Type`.
    pub type_tokens: Vec<u8>,

    /// Anchor AST (`A`).
    pub anchor_tokens: Vec<u8>,
    pub anchor_size: u32,
    pub anchor_depth: u32,
    pub anchor_static_steps: u32,
    pub anchor_trace_steps: u32,
    pub anchor_peak_nodes: u32,

    /// Distinct semantics-preserving equivalent AST (`A_eq != A`).
    pub equiv_tokens: Vec<u8>,
    pub equiv_size: u32,
    pub equiv_trace_steps: u32,
    pub equiv_peak_nodes: u32,

    /// Lowest-cost equivalent AST extracted by `egg` (and optional stochastic booster).
    pub best_tokens: Vec<u8>,
    pub best_size: u32,
    pub best_trace_steps: u32,
    pub best_peak_nodes: u32,

    /// Verified 1-node semantically divergent hard negative (`A_neg`).
    pub neg_tokens: Vec<u8>,
    pub neg_size: u32,
    pub neg_trace_steps: u32,
    pub neg_peak_nodes: u32,

    /// Execution trace inputs: one `Vec<u8>` per probe (multiple args separated by `Token::Eos`).
    pub trace_input_tokens: Vec<Vec<u8>>,
    /// True if trace outputs are `Bool` (`0`/`1`), false if `Int` (`i32`).
    pub trace_output_is_bool: bool,
    /// Exact output value for each probe (`i32`, or `0`/`1` for `Bool`).
    pub trace_outputs: Vec<i32>,
}

#[derive(Clone, Debug)]
pub struct PipelineConfig {
    pub count: usize,
    pub seed: u64,
    pub probes_per_expr: usize,
    pub fuel: usize,
    pub rule_set: RuleSet,
    /// Optional fast stochastic contraction budget per anchor (0 disables).
    pub boost_proposals: usize,
    /// Optional fixed split override (e.g. `Some("test")` for OOD benchmarks).
    pub force_split: Option<String>,
    pub synth: GenConfig,
}

impl Default for PipelineConfig {
    fn default() -> Self {
        Self {
            count: 100_000,
            seed: 42,
            probes_per_expr: 8,
            fuel: 100_000,
            rule_set: RuleSet::Core,
            boost_proposals: 0,
            force_split: None,
            synth: GenConfig::default(),
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct PipelineStats {
    pub generated: usize,
    pub improved_by_egg: usize,
    pub boosted_beyond_egg: usize,
    pub train_count: usize,
    pub val_count: usize,
    pub test_count: usize,
}

fn assign_split(behavior_hash: u64) -> &'static str {
    match behavior_hash % 100 {
        0..=89 => "train",
        90..=94 => "val",
        _ => "test",
    }
}

fn encode_type_ids(ty: &Type) -> Vec<u8> {
    let mut toks = Vec::new();
    tokenize_type(ty, &mut toks);
    toks.into_iter().map(Token::to_id).collect()
}

/// Generate `cfg.count` verified `DataRecord`s in memory (good for tests and <= 100k sets).
pub fn generate_dataset(cfg: &PipelineConfig) -> (Vec<DataRecord>, PipelineStats) {
    let chunk_size = 256;
    let num_chunks = cfg.count.div_ceil(chunk_size);
    let progress = AtomicUsize::new(0);
    let boosted = AtomicUsize::new(0);

    let mut chunks: Vec<Vec<DataRecord>> = (0..num_chunks)
        .into_par_iter()
        .map(|chunk_idx| {
            let start = chunk_idx * chunk_size;
            let want = (cfg.count - start).min(chunk_size);
            generate_chunk(cfg, chunk_idx as u64, want, &progress, &boosted)
        })
        .collect();

    let mut records = Vec::with_capacity(cfg.count);
    let mut stats = PipelineStats {
        boosted_beyond_egg: boosted.load(Ordering::Relaxed),
        ..PipelineStats::default()
    };
    let mut next_id = 0u64;

    for chunk in chunks.drain(..) {
        for mut rec in chunk {
            rec.id = next_id;
            next_id += 1;
            if rec.best_trace_steps < rec.anchor_trace_steps {
                stats.improved_by_egg += 1;
            }
            match rec.split.as_str() {
                "train" => stats.train_count += 1,
                "val" => stats.val_count += 1,
                _ => stats.test_count += 1,
            }
            records.push(rec);
        }
    }
    stats.generated = records.len();
    (records, stats)
}

/// Generate up to millions of verified `DataRecord`s streaming directly into Parquet
/// in bounded row-group waves (~150 MB peak RAM even for 1M+ tuples).
pub fn generate_dataset_to_parquet(
    cfg: &PipelineConfig,
    path: &Path,
) -> Result<PipelineStats, ExportError> {
    let mut writer = ParquetStreamWriter::try_new(path)?;
    let wave_size = 32_768usize;
    let chunk_size = 256usize;
    let progress = AtomicUsize::new(0);
    let boosted = AtomicUsize::new(0);

    let mut stats = PipelineStats::default();
    let mut next_id = 0u64;
    let mut global_chunk_idx = 0u64;

    while stats.generated < cfg.count {
        let wave_target = (cfg.count - stats.generated).min(wave_size);
        let num_chunks = wave_target.div_ceil(chunk_size);
        let base_chunk = global_chunk_idx;
        global_chunk_idx += num_chunks as u64;

        let chunks: Vec<Vec<DataRecord>> = (0..num_chunks)
            .into_par_iter()
            .map(|i| {
                let start = i * chunk_size;
                let want = (wave_target - start).min(chunk_size);
                generate_chunk(cfg, base_chunk + i as u64, want, &progress, &boosted)
            })
            .collect();

        let mut wave_records = Vec::with_capacity(wave_target);
        for chunk in chunks {
            for mut rec in chunk {
                rec.id = next_id;
                next_id += 1;
                if rec.best_trace_steps < rec.anchor_trace_steps {
                    stats.improved_by_egg += 1;
                }
                match rec.split.as_str() {
                    "train" => stats.train_count += 1,
                    "val" => stats.val_count += 1,
                    _ => stats.test_count += 1,
                }
                wave_records.push(rec);
            }
        }
        stats.generated += wave_records.len();
        writer.write_records(&wave_records)?;
        if wave_records.is_empty() {
            break;
        }
    }

    stats.boosted_beyond_egg = boosted.load(Ordering::Relaxed);
    writer.close()?;
    Ok(stats)
}

fn generate_chunk(
    cfg: &PipelineConfig,
    chunk_idx: u64,
    want: usize,
    progress: &AtomicUsize,
    boosted: &AtomicUsize,
) -> Vec<DataRecord> {
    let mut rng = StdRng::seed_from_u64(
        cfg.seed
            .wrapping_add(chunk_idx.wrapping_mul(0x9E37_79B9_7F4A_7C15)),
    );
    let mut out = Vec::with_capacity(want);
    let mut attempts = 0usize;
    let max_attempts = want * 30;

    while out.len() < want && attempts < max_attempts {
        attempts += 1;
        if let Some((rec, did_boost)) = generate_one(cfg, &mut rng) {
            if did_boost {
                boosted.fetch_add(1, Ordering::Relaxed);
            }
            out.push(rec);
        }
    }

    let done = progress.fetch_add(out.len(), Ordering::Relaxed) + out.len();
    if cfg.count >= 5_000 && (done % 50_000 < want || done >= cfg.count) {
        eprintln!("[data-gen] generated {done}/{} records...", cfg.count);
    }
    out
}

fn generate_one(cfg: &PipelineConfig, rng: &mut StdRng) -> Option<(DataRecord, bool)> {
    let ty = sample_signature(rng);
    let anchor = generate_expr(rng, &ty, &cfg.synth)?;
    let probes = canonical_probes(&ty, cfg.probes_per_expr);

    // 1. Run anchor through Interaction Net reducer
    let anchor_prof = run_execution_profile(&anchor, &probes, cfg.fuel).ok()?;
    let anchor_outputs = anchor_prof.outputs();

    // 2. Saturate with `egg` and sample a distinct equivalent `A_eq != A`
    let eg = saturate_and_sample(&anchor, &ty, cfg.rule_set, cfg.synth.max_tokens, rng);
    let equiv = eg.sampled_equiv?;

    // Belt-and-suspenders verification: `equiv` and `best_expr` MUST agree on every probe.
    let equiv_prof = run_execution_profile(&equiv, &probes, cfg.fuel).ok()?;
    if equiv_prof.outputs() != anchor_outputs {
        return None;
    }

    let (best_expr, best_prof) = if eg.best_expr == anchor {
        (anchor.clone(), anchor_prof.clone())
    } else if eg.best_expr == equiv {
        (equiv.clone(), equiv_prof.clone())
    } else {
        match run_execution_profile(&eg.best_expr, &probes, cfg.fuel) {
            Ok(p) if p.outputs() == anchor_outputs => (eg.best_expr, p),
            _ => (anchor.clone(), anchor_prof.clone()),
        }
    };

    let (best_expr, best_prof) = if equiv_prof.total_trace_steps < best_prof.total_trace_steps {
        (equiv.clone(), equiv_prof.clone())
    } else {
        (best_expr, best_prof)
    };
    let (mut best_expr, mut best_prof) =
        if anchor_prof.total_trace_steps < best_prof.total_trace_steps {
            (anchor.clone(), anchor_prof.clone())
        } else {
            (best_expr, best_prof)
        };

    // 2b. Optional fast stochastic contraction booster (discovers simplifications beyond `egg`)
    let mut did_boost = false;
    if cfg.boost_proposals > 0 && best_prof.total_trace_steps > 0 && best_expr.size() > 2 {
        let verify_probes = canonical_probes(&ty, cfg.probes_per_expr.max(16));
        if let Ok(anchor_wide) = run_execution_profile(&anchor, &verify_probes, cfg.fuel) {
            let wide_outputs = anchor_wide.outputs();
            if let Some((boosted_expr, boosted_prof)) = fast_stochastic_boost(
                &best_expr,
                &ty,
                best_prof.total_trace_steps,
                &probes,
                &anchor_outputs,
                &verify_probes,
                &wide_outputs,
                cfg.boost_proposals,
                cfg.synth.max_tokens,
                cfg.fuel,
                rng,
            ) {
                best_expr = boosted_expr;
                best_prof = boosted_prof;
                did_boost = true;
            }
        }
    }

    // 3. Verified 1-node hard negative (`A_neg`)
    let (neg, neg_prof) = generate_hard_negative(
        &anchor,
        &ty,
        &anchor_prof,
        &probes,
        cfg.synth.max_tokens,
        cfg.fuel,
        rng,
    )?;

    // 4. Tokenize all ASTs
    let anchor_tokens = tokenize_ids(&anchor, &[]).ok()?;
    let equiv_tokens = tokenize_ids(&equiv, &[]).ok()?;
    let best_tokens = tokenize_ids(&best_expr, &[]).ok()?;
    let neg_tokens = tokenize_ids(&neg, &[]).ok()?;
    let type_tokens = encode_type_ids(&ty);

    let eos_id = Token::Eos.to_id();
    let trace_input_tokens: Vec<Vec<u8>> = anchor_prof
        .traces
        .iter()
        .map(|t| {
            let mut flat = Vec::new();
            for (idx, arg_toks) in t.input_tokens.iter().enumerate() {
                if idx > 0 {
                    flat.push(eos_id);
                }
                flat.extend_from_slice(arg_toks);
            }
            flat
        })
        .collect();

    let trace_output_is_bool = anchor_prof
        .traces
        .first()
        .is_some_and(|t| t.output.is_bool());
    let trace_outputs: Vec<i32> = anchor_prof
        .traces
        .iter()
        .map(|t| t.output.as_i32())
        .collect();

    let behavior_hash = anchor_prof.behavior_hash(&ty);
    let split = cfg
        .force_split
        .clone()
        .unwrap_or_else(|| assign_split(behavior_hash).to_string());

    Some((
        DataRecord {
            id: 0,
            split,
            behavior_hash,
            type_tokens,
            anchor_tokens,
            anchor_size: anchor.size() as u32,
            anchor_depth: anchor.depth() as u32,
            anchor_static_steps: anchor_prof.static_steps as u32,
            anchor_trace_steps: anchor_prof.total_trace_steps as u32,
            anchor_peak_nodes: anchor_prof.max_peak_nodes as u32,
            equiv_tokens,
            equiv_size: equiv.size() as u32,
            equiv_trace_steps: equiv_prof.total_trace_steps as u32,
            equiv_peak_nodes: equiv_prof.max_peak_nodes as u32,
            best_tokens,
            best_size: best_expr.size() as u32,
            best_trace_steps: best_prof.total_trace_steps as u32,
            best_peak_nodes: best_prof.max_peak_nodes as u32,
            neg_tokens,
            neg_size: neg.size() as u32,
            neg_trace_steps: neg_prof.total_trace_steps as u32,
            neg_peak_nodes: neg_prof.max_peak_nodes as u32,
            trace_input_tokens,
            trace_output_is_bool,
            trace_outputs,
        },
        did_boost,
    ))
}

#[allow(clippy::too_many_arguments)]
fn fast_stochastic_boost(
    start: &Expr,
    expected_ty: &Type,
    start_steps: usize,
    probes: &[Vec<Expr>],
    target_outputs: &[crate::traces::GroundOutput],
    verify_probes: &[Vec<Expr>],
    wide_outputs: &[crate::traces::GroundOutput],
    budget: usize,
    max_tokens: usize,
    fuel: usize,
    rng: &mut StdRng,
) -> Option<(Expr, crate::traces::ExecutionProfile)> {
    let mut best_expr = start.clone();
    let mut best_steps = start_steps;
    let mut best_prof: Option<crate::traces::ExecutionProfile> = None;

    for _ in 0..budget {
        let mut cands = Vec::new();
        let mut env = Vec::new();
        collect_fast_contractions(&best_expr, &mut env, &mut cands);
        if rng.random_bool(0.25) {
            cands.extend(one_node_mutations(&best_expr));
        }
        if cands.is_empty() {
            break;
        }
        let cand = cands.swap_remove(rng.random_range(0..cands.len()));
        if cand.size() > best_expr.size() + 2 {
            continue;
        }
        if check_closed(&cand).ok().as_ref() != Some(expected_ty) {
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
        if prof.total_trace_steps < best_steps && prof.outputs() == target_outputs {
            if let Ok(wide_p) = run_execution_profile(&cand, verify_probes, fuel) {
                if wide_p.outputs() == wide_outputs {
                    best_steps = prof.total_trace_steps;
                    best_expr = cand;
                    best_prof = Some(prof);
                }
            }
        }
    }

    best_prof.map(|p| (best_expr, p))
}

fn collect_fast_contractions(expr: &Expr, env: &mut Vec<Type>, out: &mut Vec<Expr>) {
    let Ok(my_ty) = core_lang::type_check(expr, env) else {
        return;
    };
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
                if *expr != Expr::Int(c) {
                    out.push(Expr::Int(c));
                }
            }
        }
        Type::Bool => {
            for b in [true, false] {
                if *expr != Expr::Bool(b) {
                    out.push(Expr::Bool(b));
                }
            }
        }
        Type::Arrow(_, _) => {}
    }

    match expr {
        Expr::Add(a, b) | Expr::Sub(a, b) => {
            out.push((**a).clone());
            out.push((**b).clone());
            let mut sub_a = Vec::new();
            collect_fast_contractions(a, env, &mut sub_a);
            for sa in sub_a {
                out.push(if matches!(expr, Expr::Add(_, _)) {
                    Expr::add(sa, (**b).clone())
                } else {
                    Expr::sub(sa, (**b).clone())
                });
            }
            let mut sub_b = Vec::new();
            collect_fast_contractions(b, env, &mut sub_b);
            for sb in sub_b {
                out.push(if matches!(expr, Expr::Add(_, _)) {
                    Expr::add((**a).clone(), sb)
                } else {
                    Expr::sub((**a).clone(), sb)
                });
            }
        }
        Expr::If(c, t, e) => {
            out.push((**t).clone());
            out.push((**e).clone());
            let mut sub_t = Vec::new();
            collect_fast_contractions(t, env, &mut sub_t);
            for st in sub_t {
                out.push(Expr::if_expr((**c).clone(), st, (**e).clone()));
            }
            let mut sub_e = Vec::new();
            collect_fast_contractions(e, env, &mut sub_e);
            for se in sub_e {
                out.push(Expr::if_expr((**c).clone(), (**t).clone(), se));
            }
        }
        Expr::Lam(arg_ty, body) => {
            env.push(arg_ty.clone());
            let mut sub_b = Vec::new();
            collect_fast_contractions(body, env, &mut sub_b);
            env.pop();
            for sb in sub_b {
                out.push(Expr::lam(arg_ty.clone(), sb));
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
