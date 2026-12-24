use crate::egraph::{saturate_and_sample, RuleSet};
use crate::synth::{generate_expr, sample_signature, GenConfig};
use crate::mutate::generate_hard_negative;
use crate::traces::{canonical_probes, run_execution_profile};
use core_lang::{tokens::tokenize_type, tokenize_ids, Token, Type};
use rand::rngs::StdRng;
use rand::SeedableRng;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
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

    /// Distinct semantics-preserving equivalent AST (`A_eq != A`).
    pub equiv_tokens: Vec<u8>,
    pub equiv_size: u32,
    pub equiv_trace_steps: u32,

    /// Lowest-cost equivalent AST extracted by `egg`.
    pub best_tokens: Vec<u8>,
    pub best_size: u32,
    pub best_trace_steps: u32,

    /// Verified 1-node semantically divergent hard negative (`A_neg`).
    pub neg_tokens: Vec<u8>,
    pub neg_size: u32,
    pub neg_trace_steps: u32,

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
            synth: GenConfig::default(),
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct PipelineStats {
    pub generated: usize,
    pub improved_by_egg: usize,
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

/// Generate `cfg.count` verified `DataRecord`s in parallel across all CPU threads.
pub fn generate_dataset(cfg: &PipelineConfig) -> (Vec<DataRecord>, PipelineStats) {
    let chunk_size = 256;
    let num_chunks = cfg.count.div_ceil(chunk_size);
    let progress = AtomicUsize::new(0);

    let mut chunks: Vec<Vec<DataRecord>> = (0..num_chunks)
        .into_par_iter()
        .map(|chunk_idx| {
            let start = chunk_idx * chunk_size;
            let want = (cfg.count - start).min(chunk_size);
            let mut rng = StdRng::seed_from_u64(
                cfg.seed
                    .wrapping_add((chunk_idx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)),
            );
            let mut out = Vec::with_capacity(want);
            let mut attempts = 0usize;
            let max_attempts = want * 25;

            while out.len() < want && attempts < max_attempts {
                attempts += 1;
                if let Some(rec) = generate_one(cfg, &mut rng) {
                    out.push(rec);
                }
            }

            let done = progress.fetch_add(out.len(), Ordering::Relaxed) + out.len();
            if cfg.count >= 5_000 && (done % 10_000 < chunk_size || done >= cfg.count) {
                eprintln!("[data-gen] generated {done}/{} records...", cfg.count);
            }
            out
        })
        .collect();

    let mut records = Vec::with_capacity(cfg.count);
    let mut stats = PipelineStats::default();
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

fn generate_one(cfg: &PipelineConfig, rng: &mut StdRng) -> Option<DataRecord> {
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

    // If `equiv` happens to be cheaper than `best_expr` in actual interaction steps, prefer it as `best`.
    let (best_expr, best_prof) = if equiv_prof.total_trace_steps < best_prof.total_trace_steps {
        (equiv.clone(), equiv_prof.clone())
    } else {
        (best_expr, best_prof)
    };
    let (best_expr, best_prof) = if anchor_prof.total_trace_steps < best_prof.total_trace_steps {
        (anchor.clone(), anchor_prof.clone())
    } else {
        (best_expr, best_prof)
    };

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

    // Flatten each probe's multi-argument input tokens separated by `Token::Eos`.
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
    let split = assign_split(behavior_hash).to_string();

    Some(DataRecord {
        id: 0,
        split,
        behavior_hash,
        type_tokens,
        anchor_tokens,
        anchor_size: anchor.size() as u32,
        anchor_depth: anchor.depth() as u32,
        anchor_static_steps: anchor_prof.static_steps as u32,
        anchor_trace_steps: anchor_prof.total_trace_steps as u32,
        equiv_tokens,
        equiv_size: equiv.size() as u32,
        equiv_trace_steps: equiv_prof.total_trace_steps as u32,
        best_tokens,
        best_size: best_expr.size() as u32,
        best_trace_steps: best_prof.total_trace_steps as u32,
        neg_tokens,
        neg_size: neg.size() as u32,
        neg_trace_steps: neg_prof.total_trace_steps as u32,
        trace_input_tokens,
        trace_output_is_bool,
        trace_outputs,
    })
}
