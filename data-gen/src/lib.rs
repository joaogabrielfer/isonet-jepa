pub mod egraph;
pub mod export;
pub mod mutate;
pub mod pipeline;
pub mod synth;
pub mod traces;

pub use egraph::{saturate_and_sample, EGraphResult, RuleSet};
pub use export::{write_jsonl, write_parquet, ExportError, ParquetStreamWriter};
pub use mutate::{generate_hard_negative, one_node_mutations};
pub use pipeline::{
    generate_dataset, generate_dataset_to_parquet, DataRecord, PipelineConfig, PipelineStats,
};
pub use synth::{default_signatures, generate_expr, sample_signature, GenConfig};
pub use traces::{canonical_probes, run_execution_profile, ExecutionProfile, GroundOutput, TraceEntry};
