use clap::{Parser, ValueEnum};
use data_gen::{
    generate_dataset, write_jsonl, write_parquet, GenConfig, PipelineConfig, RuleSet,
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

    /// Maximum prefix token length.
    #[arg(long, default_value_t = 72)]
    max_tokens: usize,

    /// Number of execution probes per function expression.
    #[arg(long, default_value_t = 8)]
    probes: usize,

    /// E-graph rewrite rule set (`core` for training, `extended` for held-out benchmarks).
    #[arg(long, value_enum, default_value_t = CliRuleSet::Core)]
    rules: CliRuleSet,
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
        synth: GenConfig {
            min_depth: args.min_depth,
            max_depth: args.max_depth,
            max_tokens: args.max_tokens,
            ..GenConfig::default()
        },
        ..PipelineConfig::default()
    };

    let t0 = Instant::now();
    let (records, stats) = generate_dataset(&cfg);
    let gen_secs = t0.elapsed().as_secs_f64();

    let t1 = Instant::now();
    match args.format {
        OutputFormat::Parquet => write_parquet(&args.output, &records)?,
        OutputFormat::Jsonl => write_jsonl(&args.output, &records)?,
    }
    let write_secs = t1.elapsed().as_secs_f64();

    let pct_improved = if stats.generated > 0 {
        100.0 * (stats.improved_by_egg as f64) / (stats.generated as f64)
    } else {
        0.0
    };

    println!(
        "Generated {} records in {:.2}s ({:.0} rec/s) -> {} ({:.2}s write)",
        stats.generated,
        gen_secs,
        stats.generated as f64 / gen_secs.max(1e-6),
        args.output.display(),
        write_secs
    );
    println!(
        "Splits: train={}, val={}, test={} | egg improved {:.1}% ({}/{})",
        stats.train_count,
        stats.val_count,
        stats.test_count,
        pct_improved,
        stats.improved_by_egg,
        stats.generated
    );
    Ok(())
}
