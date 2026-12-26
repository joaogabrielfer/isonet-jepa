use clap::{Parser, ValueEnum};
use data_gen::{
    generate_dataset, generate_dataset_to_parquet, write_jsonl, GenConfig, PipelineConfig, RuleSet,
};
use std::path::PathBuf;
use std::time::Instant;

#[derive(Copy, Clone, Debug, ValueEnum)]
enum OutputFormat {
    Parquet,
    Jsonl,
}

#[derive(Copy, Clone, Debug, ValueEnum)]
enum CliRuleSet {
    Core,
    Extended,
}

#[derive(Parser, Debug)]
#[command(
    name = "data-gen",
    about = "Procedural synthetic dataset generator for isonet-jepa"
)]
struct Args {
    /// Number of verified training tuples to generate.
    #[arg(short, long, default_value_t = 100_000)]
    count: usize,

    /// Output file path (.parquet or .jsonl).
    #[arg(short, long, default_value = "data/dataset_100k.parquet")]
    output: PathBuf,

    /// Export format.
    #[arg(short, long, value_enum, default_value_t = OutputFormat::Parquet)]
    format: OutputFormat,

    /// Deterministic RNG seed.
    #[arg(short, long, default_value_t = 42)]
    seed: u64,

    /// Minimum AST depth.
    #[arg(long, default_value_t = 3)]
    min_depth: usize,

    /// Maximum AST depth.
    #[arg(long, default_value_t = 6)]
    max_depth: usize,

    /// Minimum AST node size.
    #[arg(long, default_value_t = 5)]
    min_size: usize,

    /// Maximum AST node size.
    #[arg(long, default_value_t = 40)]
    max_size: usize,

    /// Maximum prefix token length.
    #[arg(long, default_value_t = 80)]
    max_tokens: usize,

    /// Number of execution probes per function expression.
    #[arg(long, default_value_t = 8)]
    probes: usize,

    /// E-graph rewrite rule set (`core` or `extended`).
    #[arg(long, value_enum, default_value_t = CliRuleSet::Core)]
    rules: CliRuleSet,

    /// Optional fast stochastic contraction proposals per anchor to discover targets beyond `egg`.
    #[arg(long, default_value_t = 0)]
    boost_proposals: usize,

    /// Optional fixed split label override (e.g. `test` for OOD benchmarks).
    #[arg(long)]
    force_split: Option<String>,

    /// Mix 70% standard depth 3..6 with 30% deeper depth 6..8 (`max_tokens=112`) for v4 OOD training.
    #[arg(long, default_value_t = false)]
    mixed_depth: bool,

    /// Optional verified self-play ledger JSONL (`data/selfplay_ledger.jsonl`) to fold into generation.
    #[arg(long)]
    replay_ledger: Option<PathBuf>,

    /// Optional lowered Milo IR JSON dump (`milo-bridge dump-kernels` / `milo --dump-pure-ir`).
    #[arg(long)]
    milo_kernels: Option<PathBuf>,

    /// Optional Z3-proven optimization pairs JSON (`llvm.pairs.json` / `pairs_v4.json`).
    #[arg(long)]
    pairs_json: Option<PathBuf>,

    /// Number of times to sample each external Milo/LLVM seed with fresh e-graph & hard-neg draws.
    #[arg(long, default_value_t = 1)]
    external_repeat: usize,
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args = Args::parse();
    let cfg = PipelineConfig {
        count: args.count,
        seed: args.seed,
        probes_per_expr: args.probes,
        rule_set: match args.rules {
            CliRuleSet::Core => RuleSet::Core,
            CliRuleSet::Extended => RuleSet::Extended,
        },
        boost_proposals: args.boost_proposals,
        force_split: args.force_split,
        mixed_depth: args.mixed_depth,
        replay_ledger: args.replay_ledger,
        milo_kernels: args.milo_kernels,
        pairs_json: args.pairs_json,
        external_repeat: args.external_repeat,
        synth: GenConfig {
            min_depth: args.min_depth,
            max_depth: args.max_depth,
            min_size: args.min_size,
            max_size: args.max_size,
            max_tokens: args.max_tokens,
            ..GenConfig::default()
        },
        ..PipelineConfig::default()
    };

    let t0 = Instant::now();
    let stats = match args.format {
        OutputFormat::Parquet => generate_dataset_to_parquet(&cfg, &args.output)?,
        OutputFormat::Jsonl => {
            let (records, s) = generate_dataset(&cfg);
            write_jsonl(&args.output, &records)?;
            s
        }
    };
    let total_secs = t0.elapsed().as_secs_f64();

    let pct_improved = if stats.generated > 0 {
        100.0 * (stats.improved_by_egg as f64) / (stats.generated as f64)
    } else {
        0.0
    };

    println!(
        "Generated {} records in {:.2}s ({:.0} rec/s) -> {}",
        stats.generated,
        total_secs,
        stats.generated as f64 / total_secs.max(1e-6),
        args.output.display(),
    );
    println!(
        "Splits: train={}, val={}, test={} | improved {:.1}% ({}/{}) | boosted beyond egg: {}",
        stats.train_count,
        stats.val_count,
        stats.test_count,
        pct_improved,
        stats.improved_by_egg,
        stats.generated,
        stats.boosted_beyond_egg,
    );
    Ok(())
}
