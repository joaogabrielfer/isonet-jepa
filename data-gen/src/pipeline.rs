use crate::egraph::{saturate_and_sample, RuleSet};
use crate::export::{ExportError, ParquetStreamWriter};
use crate::mutate::{generate_hard_negative, one_node_mutations};
use crate::synth::{generate_expr, sample_signature, GenConfig};
use crate::traces::{canonical_probes, run_execution_profile};
use core_lang::{
    check_closed, detokenize_ids, tokenize, tokenize_ids, tokens::tokenize_type, Expr, Token, Type,
};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

/// One complete verified Milo-Core v3 training tuple exported by `data-gen`.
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
    pub anchor_dup_count: u32,

    /// Distinct semantics-preserving equivalent AST #1 (`A_eq1 != A`, biased away from `best`).
    pub equiv_tokens: Vec<u8>,
    pub equiv_size: u32,
    pub equiv_trace_steps: u32,
    pub equiv_peak_nodes: u32,
    pub equiv_dup_count: u32,

    /// Second distinct semantics-preserving equivalent AST (`A_eq2`) for multi-positive basin training.
    pub equiv2_tokens: Vec<u8>,
    pub equiv2_size: u32,
    pub equiv2_trace_steps: u32,
    pub equiv2_peak_nodes: u32,
    pub equiv2_dup_count: u32,

    /// Lowest-cost equivalent AST extracted by `egg` (and optional stochastic booster).
    pub best_tokens: Vec<u8>,
    pub best_size: u32,
    pub best_trace_steps: u32,
    pub best_peak_nodes: u32,
    pub best_dup_count: u32,

    /// Verified 1-node semantically divergent hard negative (`A_neg`).
    pub neg_tokens: Vec<u8>,
    pub neg_size: u32,
    pub neg_trace_steps: u32,
    pub neg_peak_nodes: u32,
    pub neg_dup_count: u32,

    /// Execution trace inputs: one `Vec<u8>` per probe (multiple args separated by `Token::Eos`).
    pub trace_input_tokens: Vec<Vec<u8>>,
    /// Output kind tag: `0 = Int(i64)`, `1 = Bool`, `2 = Vec2(i64, i64)`.
    pub trace_output_kind: u8,
    /// Lane 0 (or Int/Bool value) for each probe.
    pub trace_outputs_lo: Vec<i64>,
    /// Lane 1 for `Vec2` (0 for `Int`/`Bool`) for each probe.
    pub trace_outputs_hi: Vec<i64>,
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
    /// Mix 70% standard depth 3..6 with 30% harder depth 6..8 (`max_tokens=112`) for v4 OOD strength.
    pub mixed_depth: bool,
    /// Optional verified self-play ledger (`data/selfplay_ledger.jsonl`) to fold into generation.
    pub replay_ledger: Option<PathBuf>,
    /// Optional lowered Milo IR JSON dump (`milo-bridge dump-kernels` / `milo --dump-pure-ir`).
    pub milo_kernels: Option<PathBuf>,
    /// Optional Z3-proven optimization pairs JSON (`llvm.pairs.json` / `pairs_v4.json`).
    pub pairs_json: Option<PathBuf>,
    /// Number of times to sample each external Milo/LLVM seed with fresh e-graph & hard-neg draws.
    pub external_repeat: usize,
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
            mixed_depth: false,
            replay_ledger: None,
            milo_kernels: None,
            pairs_json: None,
            external_repeat: 1,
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
    match behavior_hash % 1000 {
        0..=949 => "train",
        950..=974 => "val",
        _ => "test",
    }
}

fn encode_type_ids(ty: &Type) -> Vec<u8> {
    let mut toks = Vec::new();
    tokenize_type(ty, &mut toks);
    toks.into_iter().map(Token::to_id).collect()
}

fn is_better_profile(
    cand: &crate::traces::ExecutionProfile,
    cur: &crate::traces::ExecutionProfile,
) -> bool {
    (
        cand.total_trace_steps,
        cand.max_peak_nodes,
        cand.total_dup_count,
    ) < (
        cur.total_trace_steps,
        cur.max_peak_nodes,
        cur.total_dup_count,
    )
}

/// Load external seed `(anchor, optional_known_opt)` pairs from `--replay-ledger` (JSONL),
/// `--milo-kernels` (JSON), and `--pairs-json` (`llvm.pairs.json` / `pairs_v4.json`, Z3-proven only).
fn load_external_anchors(cfg: &PipelineConfig) -> Vec<(Expr, Option<Expr>)> {
    let mut out = Vec::new();
    let parse_toks = |val: &serde_json::Value, key: &str| -> Option<Expr> {
        let arr = val.get(key)?.as_array()?;
        let ids: Vec<u8> = arr
            .iter()
            .filter_map(|n| n.as_u64().map(|u| u as u8))
            .collect();
        detokenize_ids(&ids).ok()
    };
    if let Some(path) = &cfg.replay_ledger {
        if let Ok(file) = File::open(path) {
            for line in BufReader::new(file).lines().map_while(Result::ok) {
                if let Ok(v) = serde_json::from_str::<serde_json::Value>(&line) {
                    if let Some(orig) = parse_toks(&v, "orig_tokens") {
                        let opt = parse_toks(&v, "opt_tokens");
                        out.push((orig, opt));
                    }
                }
            }
        }
    }
    if let Some(path) = &cfg.pairs_json {
        if let Ok(text) = std::fs::read_to_string(path) {
            if let Ok(arr) = serde_json::from_str::<Vec<serde_json::Value>>(&text) {
                for item in arr {
                    // Only ingest Z3-proven pairs when a `proven` flag is present
                    if item.get("proven").and_then(|x| x.as_bool()) == Some(false) {
                        continue;
                    }
                    if let (Some(before), Some(after)) =
                        (parse_toks(&item, "before"), parse_toks(&item, "after"))
                    {
                        out.push((before, Some(after)));
                    }
                }
            }
        }
    }
    if let Some(path) = &cfg.milo_kernels {
        if let Ok(text) = std::fs::read_to_string(path) {
            if let Ok(arr) = serde_json::from_str::<Vec<serde_json::Value>>(&text) {
                for item in arr {
                    if let Some(expr) = parse_toks(&item, "core_tokens") {
                        out.push((expr, None));
                    }
                }
            }
        }
    }
    out
}

/// Generate `cfg.count` verified `DataRecord`s in memory (good for tests and <= 100k sets).
pub fn generate_dataset(cfg: &PipelineConfig) -> (Vec<DataRecord>, PipelineStats) {
    let ext_anchors = load_external_anchors(cfg);
    let mut records = Vec::with_capacity(cfg.count);
    let mut stats = PipelineStats::default();
    let mut next_id = 0u64;

    if !ext_anchors.is_empty() {
        let mut rng = StdRng::seed_from_u64(cfg.seed ^ 0x5E1F_B1A5);
        for (anchor, known_opt) in &ext_anchors {
            if records.len() >= cfg.count {
                break;
            }
            if let Ok(ty) = check_closed(anchor) {
                if let Some((mut rec, did_boost)) =
                    build_record_from_anchor(cfg, anchor.clone(), ty, known_opt.clone(), &mut rng)
                {
                    rec.id = next_id;
                    next_id += 1;
                    if did_boost {
                        stats.boosted_beyond_egg += 1;
                    }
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
        }
    }

    let remaining = cfg.count.saturating_sub(records.len());
    let chunk_size = 256;
    let num_chunks = remaining.div_ceil(chunk_size);
    let progress = AtomicUsize::new(records.len());
    let boosted = AtomicUsize::new(stats.boosted_beyond_egg);

    let mut chunks: Vec<Vec<DataRecord>> = (0..num_chunks)
        .into_par_iter()
        .map(|chunk_idx| {
            let start = chunk_idx * chunk_size;
            let want = (remaining - start).min(chunk_size);
            generate_chunk(cfg, chunk_idx as u64, want, &progress, &boosted)
        })
        .collect();

    stats.boosted_beyond_egg = boosted.load(Ordering::Relaxed);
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
/// in bounded row-group waves (~150 MB peak RAM even for 2M+ tuples).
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

    let ext_anchors = load_external_anchors(cfg);
    if !ext_anchors.is_empty() {
        let reps = cfg.external_repeat.max(1);
        let max_ext = cfg.count;
        let mut expanded: Vec<(usize, &(Expr, Option<Expr>))> =
            Vec::with_capacity((ext_anchors.len() * reps).min(max_ext));
        'outer: for r in 0..reps {
            for item in &ext_anchors {
                expanded.push((r, item));
                if expanded.len() >= max_ext {
                    break 'outer;
                }
            }
        }
        // Process external real Milo/LLVM seeds in parallel across all CPU cores!
        let ext_records: Vec<(DataRecord, bool)> = expanded
            .into_par_iter()
            .enumerate()
            .filter_map(|(i, (rep, (anchor, known_opt)))| {
                let ty = check_closed(anchor).ok()?;
                let mut rng = StdRng::seed_from_u64(
                    cfg.seed ^ 0x5E1F_B1A5 ^ ((i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)) ^ (rep as u64),
                );
                build_record_from_anchor(cfg, anchor.clone(), ty, known_opt.clone(), &mut rng)
            })
            .collect();

        let mut ready = Vec::with_capacity(ext_records.len());
        for (mut rec, did_boost) in ext_records {
            if stats.generated + ready.len() >= cfg.count {
                break;
            }
            rec.id = next_id;
            next_id += 1;
            if did_boost {
                boosted.fetch_add(1, Ordering::Relaxed);
            }
            if rec.best_trace_steps < rec.anchor_trace_steps {
                stats.improved_by_egg += 1;
            }
            match rec.split.as_str() {
                "train" => stats.train_count += 1,
                "val" => stats.val_count += 1,
                _ => stats.test_count += 1,
            }
            ready.push(rec);
        }
        if !ready.is_empty() {
            eprintln!(
                "[data-gen] ingested {} external replay/Milo-IR/LLVM-pair records (x{} repeat, leak-free split by behavior_hash)",
                ready.len(),
                reps,
            );
            progress.fetch_add(ready.len(), Ordering::Relaxed);
            stats.generated += ready.len();
            for chunk in ready.chunks(wave_size) {
                writer.write_records(chunk)?;
            }
        }
    }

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
    let max_attempts = want * 35;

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
    if cfg.count >= 5_000 && (done % 100_000 < want || done >= cfg.count) {
        eprintln!("[data-gen] generated {done}/{} records...", cfg.count);
    }
    out
}

fn generate_one(cfg: &PipelineConfig, rng: &mut StdRng) -> Option<(DataRecord, bool)> {
    let ty = sample_signature(rng);
    let synth_cfg = if cfg.mixed_depth && rng.random_bool(0.30) {
        GenConfig {
            min_depth: 6,
            max_depth: 8,
            min_size: 16,
            max_size: 68,
            max_tokens: cfg.synth.max_tokens.max(112),
            max_type_depth: cfg.synth.max_type_depth,
        }
    } else {
        cfg.synth.clone()
    };
    let anchor = generate_expr(rng, &ty, &synth_cfg)?;
    build_record_from_anchor(cfg, anchor, ty, None, rng)
}

fn build_record_from_anchor(
    cfg: &PipelineConfig,
    anchor: Expr,
    ty: Type,
    known_opt: Option<Expr>,
    rng: &mut StdRng,
) -> Option<(DataRecord, bool)> {
    let max_toks = if cfg.mixed_depth {
        cfg.synth.max_tokens.max(112)
    } else {
        cfg.synth.max_tokens
    };
    let probes = canonical_probes(&ty, cfg.probes_per_expr);

    // 1. Run anchor through Interaction Net reducer
    let anchor_prof = run_execution_profile(&anchor, &probes, cfg.fuel).ok()?;
    let anchor_outputs = anchor_prof.outputs();

    // 2. Saturate with `egg` and sample two distinct equivalents `A_eq1`, `A_eq2`
    let eg = saturate_and_sample(&anchor, &ty, cfg.rule_set, max_toks, rng);
    let mut equiv = eg.sampled_equiv?;
    let mut equiv2 = eg.sampled_equiv2.unwrap_or_else(|| equiv.clone());

    // If we have an external Z3-proven pair (e.g. LLVM -O0 -> -O2), verify on probes & fold it in
    let verified_known = known_opt.and_then(|cand| {
        if check_closed(&cand).ok().as_ref() != Some(&ty) {
            return None;
        }
        let prof = run_execution_profile(&cand, &probes, cfg.fuel).ok()?;
        (prof.outputs() == anchor_outputs).then_some((cand, prof))
    });
    if let Some((ref k_expr, _)) = verified_known {
        if *k_expr != anchor {
            equiv2 = equiv;
            equiv = k_expr.clone();
        }
    }

    // Belt-and-suspenders verification: `equiv`, `equiv2`, and `best_expr` MUST agree on every probe.
    let equiv_prof = run_execution_profile(&equiv, &probes, cfg.fuel).ok()?;
    if equiv_prof.outputs() != anchor_outputs {
        return None;
    }
    let (equiv2, equiv2_prof) = if equiv2 == equiv {
        (equiv.clone(), equiv_prof.clone())
    } else {
        match run_execution_profile(&equiv2, &probes, cfg.fuel) {
            Ok(p) if p.outputs() == anchor_outputs => (equiv2, p),
            _ => (equiv.clone(), equiv_prof.clone()),
        }
    };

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

    let (best_expr, best_prof) = if let Some((k_expr, k_prof)) = verified_known {
        if is_better_profile(&k_prof, &best_prof) {
            (k_expr, k_prof)
        } else {
            (best_expr, best_prof)
        }
    } else {
        (best_expr, best_prof)
    };

    let (best_expr, best_prof) = if is_better_profile(&equiv_prof, &best_prof) {
        (equiv.clone(), equiv_prof.clone())
    } else {
        (best_expr, best_prof)
    };
    let (best_expr, best_prof) = if is_better_profile(&equiv2_prof, &best_prof) {
        (equiv2.clone(), equiv2_prof.clone())
    } else {
        (best_expr, best_prof)
    };
    let (mut best_expr, mut best_prof) = if is_better_profile(&anchor_prof, &best_prof) {
        (anchor.clone(), anchor_prof.clone())
    } else {
        (best_expr, best_prof)
    };

    // 2b. Optional fast stochastic contraction booster (disabled by default for 100% soundness)
    let mut did_boost = false;
    if cfg.boost_proposals > 0 && best_prof.total_trace_steps > 0 && best_expr.size() > 2 {
        let verify_probes = canonical_probes(&ty, cfg.probes_per_expr.max(16));
        if let Ok(anchor_wide) = run_execution_profile(&anchor, &verify_probes, cfg.fuel) {
            let wide_outputs = anchor_wide.outputs();
            if let Some((boosted_expr, boosted_prof)) = fast_stochastic_boost(
                &best_expr,
                &ty,
                &best_prof,
                &probes,
                &anchor_outputs,
                &verify_probes,
                &wide_outputs,
                cfg.boost_proposals,
                max_toks,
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
        max_toks,
        cfg.fuel,
        rng,
    )?;

    // 4. Tokenize all ASTs
    let anchor_tokens = tokenize_ids(&anchor, &[]).ok()?;
    let equiv_tokens = tokenize_ids(&equiv, &[]).ok()?;
    let equiv2_tokens = tokenize_ids(&equiv2, &[]).ok()?;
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

    let trace_output_kind = anchor_prof
        .traces
        .first()
        .map_or(0, |t| t.output.kind_id());
    let mut trace_outputs_lo = Vec::with_capacity(anchor_prof.traces.len());
    let mut trace_outputs_hi = Vec::with_capacity(anchor_prof.traces.len());
    for t in &anchor_prof.traces {
        let (lo, hi) = t.output.lo_hi();
        trace_outputs_lo.push(lo);
        trace_outputs_hi.push(hi);
    }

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
            anchor_dup_count: anchor_prof.total_dup_count as u32,
            equiv_tokens,
            equiv_size: equiv.size() as u32,
            equiv_trace_steps: equiv_prof.total_trace_steps as u32,
            equiv_peak_nodes: equiv_prof.max_peak_nodes as u32,
            equiv_dup_count: equiv_prof.total_dup_count as u32,
            equiv2_tokens,
            equiv2_size: equiv2.size() as u32,
            equiv2_trace_steps: equiv2_prof.total_trace_steps as u32,
            equiv2_peak_nodes: equiv2_prof.max_peak_nodes as u32,
            equiv2_dup_count: equiv2_prof.total_dup_count as u32,
            best_tokens,
            best_size: best_expr.size() as u32,
            best_trace_steps: best_prof.total_trace_steps as u32,
            best_peak_nodes: best_prof.max_peak_nodes as u32,
            best_dup_count: best_prof.total_dup_count as u32,
            neg_tokens,
            neg_size: neg.size() as u32,
            neg_trace_steps: neg_prof.total_trace_steps as u32,
            neg_peak_nodes: neg_prof.max_peak_nodes as u32,
            neg_dup_count: neg_prof.total_dup_count as u32,
            trace_input_tokens,
            trace_output_kind,
            trace_outputs_lo,
            trace_outputs_hi,
        },
        did_boost,
    ))
}

#[allow(clippy::too_many_arguments)]
fn fast_stochastic_boost(
    start: &Expr,
    expected_ty: &Type,
    start_prof: &crate::traces::ExecutionProfile,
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
    let mut best_prof = start_prof.clone();
    let mut improved = false;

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
        if is_better_profile(&prof, &best_prof) && prof.outputs() == target_outputs {
            if let Ok(wide_p) = run_execution_profile(&cand, verify_probes, fuel) {
                if wide_p.outputs() == wide_outputs {
                    best_expr = cand;
                    best_prof = prof;
                    improved = true;
                }
            }
        }
    }

    if improved {
        Some((best_expr, best_prof))
    } else {
        None
    }
}

pub fn collect_fast_contractions(expr: &Expr, env: &mut Vec<Type>, out: &mut Vec<Expr>) {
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
    match &my_ty {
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
        Type::Vec2 => {
            let z = Expr::vsplat(Expr::Int(0));
            if *expr != z {
                out.push(z);
            }
        }
        Type::Option(inner) => {
            let n = Expr::none((**inner).clone());
            if *expr != n {
                out.push(n);
            }
        }
        Type::Pair(_, _) | Type::Arrow(_, _) => {}
    }

    match expr {
        Expr::Add(a, b)
        | Expr::Sub(a, b)
        | Expr::Mul(a, b)
        | Expr::Div(a, b)
        | Expr::Rem(a, b)
        | Expr::BitAnd(a, b)
        | Expr::BitOr(a, b)
        | Expr::BitXor(a, b)
        | Expr::Shl(a, b)
        | Expr::Shr(a, b)
        | Expr::Min(a, b)
        | Expr::Max(a, b)
        | Expr::VAdd(a, b)
        | Expr::VSub(a, b)
        | Expr::VMul(a, b)
        | Expr::VMin(a, b)
        | Expr::VMax(a, b) => {
            out.push((**a).clone());
            out.push((**b).clone());
            let mut sub_a = Vec::new();
            collect_fast_contractions(a, env, &mut sub_a);
            for sa in sub_a {
                out.push(rebuild_bin(expr, sa, (**b).clone()));
            }
            let mut sub_b = Vec::new();
            collect_fast_contractions(b, env, &mut sub_b);
            for sb in sub_b {
                out.push(rebuild_bin(expr, (**a).clone(), sb));
            }
        }
        Expr::Neg(a) => {
            out.push((**a).clone());
            if let Expr::Neg(inner) = a.as_ref() {
                out.push((**inner).clone());
            }
        }
        Expr::Abs(a) => {
            out.push((**a).clone());
            if let Expr::Abs(inner) = a.as_ref() {
                out.push((**inner).clone());
            }
        }
        Expr::Not(a) => {
            out.push((**a).clone());
            if let Expr::Not(inner) = a.as_ref() {
                out.push((**inner).clone());
            }
        }
        Expr::Fst(p) => {
            if let Expr::Pair(a, _) = p.as_ref() {
                out.push((**a).clone());
            }
        }
        Expr::Snd(p) => {
            if let Expr::Pair(_, b) = p.as_ref() {
                out.push((**b).clone());
            }
        }
        Expr::VExt0(v) => match v.as_ref() {
            Expr::VPack(a, _) => out.push((**a).clone()),
            Expr::VSplat(x) => out.push((**x).clone()),
            _ => {}
        },
        Expr::VExt1(v) => match v.as_ref() {
            Expr::VPack(_, b) => out.push((**b).clone()),
            Expr::VSplat(x) => out.push((**x).clone()),
            _ => {}
        },
        Expr::MatchOpt(opt, on_none, some_fn) => {
            out.push((**on_none).clone());
            match opt.as_ref() {
                Expr::None(_) => out.push((**on_none).clone()),
                Expr::Some(x) => {
                    if let Expr::Lam(_, body) = some_fn.as_ref() {
                        out.push(Expr::beta_subst(body, x));
                    } else {
                        out.push(Expr::app((**some_fn).clone(), (**x).clone()));
                    }
                }
                _ => {}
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

fn rebuild_bin(template: &Expr, a: Expr, b: Expr) -> Expr {
    match template {
        Expr::Add(_, _) => Expr::add(a, b),
        Expr::Sub(_, _) => Expr::sub(a, b),
        Expr::Mul(_, _) => Expr::mul(a, b),
        Expr::Div(_, _) => Expr::div(a, b),
        Expr::Rem(_, _) => Expr::rem(a, b),
        Expr::BitAnd(_, _) => Expr::bit_and(a, b),
        Expr::BitOr(_, _) => Expr::bit_or(a, b),
        Expr::BitXor(_, _) => Expr::bit_xor(a, b),
        Expr::Shl(_, _) => Expr::shl(a, b),
        Expr::Shr(_, _) => Expr::shr(a, b),
        Expr::Min(_, _) => Expr::min_expr(a, b),
        Expr::Max(_, _) => Expr::max_expr(a, b),
        Expr::VAdd(_, _) => Expr::vadd(a, b),
        Expr::VSub(_, _) => Expr::vsub(a, b),
        Expr::VMul(_, _) => Expr::vmul(a, b),
        Expr::VMin(_, _) => Expr::vmin(a, b),
        Expr::VMax(_, _) => Expr::vmax(a, b),
        _ => unreachable!(),
    }
}
