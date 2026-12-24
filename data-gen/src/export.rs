use crate::pipeline::DataRecord;
use arrow_array::builder::{
    Int64Builder, ListBuilder, StringBuilder, UInt32Builder, UInt64Builder, UInt8Builder,
};
use arrow_array::{ArrayRef, RecordBatch};
use arrow_schema::{DataType, Field, Schema};
use parquet::arrow::ArrowWriter;
use parquet::basic::Compression;
use parquet::file::properties::WriterProperties;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;
use std::sync::Arc;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum ExportError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("JSON serialization error: {0}")]
    Json(#[from] serde_json::Error),
    #[error("Arrow error: {0}")]
    Arrow(#[from] arrow_schema::ArrowError),
    #[error("Parquet error: {0}")]
    Parquet(#[from] parquet::errors::ParquetError),
}

/// Export records as newline-delimited JSON (`.jsonl`).
pub fn write_jsonl(path: &Path, records: &[DataRecord]) -> Result<(), ExportError> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }
    let file = File::create(path)?;
    let mut writer = BufWriter::new(file);
    for rec in records {
        serde_json::to_writer(&mut writer, rec)?;
        writer.write_all(b"\n")?;
    }
    writer.flush()?;
    Ok(())
}

fn parquet_schema() -> Arc<Schema> {
    let u8_item = Arc::new(Field::new("item", DataType::UInt8, true));
    let i64_item = Arc::new(Field::new("item", DataType::Int64, true));
    let u8_list_type = DataType::List(u8_item.clone());
    let u8_list_list_type = DataType::List(Arc::new(Field::new("item", u8_list_type.clone(), true)));

    Arc::new(Schema::new(vec![
        Field::new("id", DataType::UInt64, false),
        Field::new("split", DataType::Utf8, false),
        Field::new("behavior_hash", DataType::UInt64, false),
        Field::new("type_tokens", u8_list_type.clone(), false),
        Field::new("anchor_tokens", u8_list_type.clone(), false),
        Field::new("anchor_size", DataType::UInt32, false),
        Field::new("anchor_depth", DataType::UInt32, false),
        Field::new("anchor_static_steps", DataType::UInt32, false),
        Field::new("anchor_trace_steps", DataType::UInt32, false),
        Field::new("anchor_peak_nodes", DataType::UInt32, false),
        Field::new("anchor_dup_count", DataType::UInt32, false),
        Field::new("equiv_tokens", u8_list_type.clone(), false),
        Field::new("equiv_size", DataType::UInt32, false),
        Field::new("equiv_trace_steps", DataType::UInt32, false),
        Field::new("equiv_peak_nodes", DataType::UInt32, false),
        Field::new("equiv_dup_count", DataType::UInt32, false),
        Field::new("equiv2_tokens", u8_list_type.clone(), false),
        Field::new("equiv2_size", DataType::UInt32, false),
        Field::new("equiv2_trace_steps", DataType::UInt32, false),
        Field::new("equiv2_peak_nodes", DataType::UInt32, false),
        Field::new("equiv2_dup_count", DataType::UInt32, false),
        Field::new("best_tokens", u8_list_type.clone(), false),
        Field::new("best_size", DataType::UInt32, false),
        Field::new("best_trace_steps", DataType::UInt32, false),
        Field::new("best_peak_nodes", DataType::UInt32, false),
        Field::new("best_dup_count", DataType::UInt32, false),
        Field::new("neg_tokens", u8_list_type, false),
        Field::new("neg_size", DataType::UInt32, false),
        Field::new("neg_trace_steps", DataType::UInt32, false),
        Field::new("neg_peak_nodes", DataType::UInt32, false),
        Field::new("neg_dup_count", DataType::UInt32, false),
        Field::new("trace_input_tokens", u8_list_list_type, false),
        Field::new("trace_output_kind", DataType::UInt8, false),
        Field::new("trace_outputs_lo", DataType::List(i64_item.clone()), false),
        Field::new("trace_outputs_hi", DataType::List(i64_item), false),
    ]))
}

/// Streaming Snappy Parquet writer so 2M+ records never exceed ~150 MB RAM.
pub struct ParquetStreamWriter {
    schema: Arc<Schema>,
    writer: ArrowWriter<File>,
}

impl ParquetStreamWriter {
    pub fn try_new(path: &Path) -> Result<Self, ExportError> {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)?;
            }
        }
        let schema = parquet_schema();
        let file = File::create(path)?;
        let props = WriterProperties::builder()
            .set_compression(Compression::SNAPPY)
            .build();
        let writer = ArrowWriter::try_new(file, schema.clone(), Some(props))?;
        Ok(Self { schema, writer })
    }

    pub fn write_records(&mut self, records: &[DataRecord]) -> Result<(), ExportError> {
        const BATCH_SIZE: usize = 16_384;
        for chunk in records.chunks(BATCH_SIZE) {
            let batch = build_record_batch(self.schema.clone(), chunk)?;
            self.writer.write(&batch)?;
        }
        Ok(())
    }

    pub fn close(self) -> Result<(), ExportError> {
        self.writer.close()?;
        Ok(())
    }
}

/// Export records as Snappy-compressed Apache Parquet (`.parquet`).
pub fn write_parquet(path: &Path, records: &[DataRecord]) -> Result<(), ExportError> {
    let mut writer = ParquetStreamWriter::try_new(path)?;
    writer.write_records(records)?;
    writer.close()
}

fn build_record_batch(
    schema: Arc<Schema>,
    chunk: &[DataRecord],
) -> Result<RecordBatch, ExportError> {
    let n = chunk.len();
    let mut id = UInt64Builder::with_capacity(n);
    let mut split = StringBuilder::with_capacity(n, n * 6);
    let mut behavior_hash = UInt64Builder::with_capacity(n);
    let mut type_tokens = ListBuilder::new(UInt8Builder::new());
    let mut anchor_tokens = ListBuilder::new(UInt8Builder::new());
    let mut anchor_size = UInt32Builder::with_capacity(n);
    let mut anchor_depth = UInt32Builder::with_capacity(n);
    let mut anchor_static_steps = UInt32Builder::with_capacity(n);
    let mut anchor_trace_steps = UInt32Builder::with_capacity(n);
    let mut anchor_peak_nodes = UInt32Builder::with_capacity(n);
    let mut anchor_dup_count = UInt32Builder::with_capacity(n);
    let mut equiv_tokens = ListBuilder::new(UInt8Builder::new());
    let mut equiv_size = UInt32Builder::with_capacity(n);
    let mut equiv_trace_steps = UInt32Builder::with_capacity(n);
    let mut equiv_peak_nodes = UInt32Builder::with_capacity(n);
    let mut equiv_dup_count = UInt32Builder::with_capacity(n);
    let mut equiv2_tokens = ListBuilder::new(UInt8Builder::new());
    let mut equiv2_size = UInt32Builder::with_capacity(n);
    let mut equiv2_trace_steps = UInt32Builder::with_capacity(n);
    let mut equiv2_peak_nodes = UInt32Builder::with_capacity(n);
    let mut equiv2_dup_count = UInt32Builder::with_capacity(n);
    let mut best_tokens = ListBuilder::new(UInt8Builder::new());
    let mut best_size = UInt32Builder::with_capacity(n);
    let mut best_trace_steps = UInt32Builder::with_capacity(n);
    let mut best_peak_nodes = UInt32Builder::with_capacity(n);
    let mut best_dup_count = UInt32Builder::with_capacity(n);
    let mut neg_tokens = ListBuilder::new(UInt8Builder::new());
    let mut neg_size = UInt32Builder::with_capacity(n);
    let mut neg_trace_steps = UInt32Builder::with_capacity(n);
    let mut neg_peak_nodes = UInt32Builder::with_capacity(n);
    let mut neg_dup_count = UInt32Builder::with_capacity(n);
    let mut trace_input_tokens = ListBuilder::new(ListBuilder::new(UInt8Builder::new()));
    let mut trace_output_kind = UInt8Builder::with_capacity(n);
    let mut trace_outputs_lo = ListBuilder::new(Int64Builder::new());
    let mut trace_outputs_hi = ListBuilder::new(Int64Builder::new());

    for r in chunk {
        id.append_value(r.id);
        split.append_value(&r.split);
        behavior_hash.append_value(r.behavior_hash);

        append_u8_slice(&mut type_tokens, &r.type_tokens);
        append_u8_slice(&mut anchor_tokens, &r.anchor_tokens);
        anchor_size.append_value(r.anchor_size);
        anchor_depth.append_value(r.anchor_depth);
        anchor_static_steps.append_value(r.anchor_static_steps);
        anchor_trace_steps.append_value(r.anchor_trace_steps);
        anchor_peak_nodes.append_value(r.anchor_peak_nodes);
        anchor_dup_count.append_value(r.anchor_dup_count);

        append_u8_slice(&mut equiv_tokens, &r.equiv_tokens);
        equiv_size.append_value(r.equiv_size);
        equiv_trace_steps.append_value(r.equiv_trace_steps);
        equiv_peak_nodes.append_value(r.equiv_peak_nodes);
        equiv_dup_count.append_value(r.equiv_dup_count);

        append_u8_slice(&mut equiv2_tokens, &r.equiv2_tokens);
        equiv2_size.append_value(r.equiv2_size);
        equiv2_trace_steps.append_value(r.equiv2_trace_steps);
        equiv2_peak_nodes.append_value(r.equiv2_peak_nodes);
        equiv2_dup_count.append_value(r.equiv2_dup_count);

        append_u8_slice(&mut best_tokens, &r.best_tokens);
        best_size.append_value(r.best_size);
        best_trace_steps.append_value(r.best_trace_steps);
        best_peak_nodes.append_value(r.best_peak_nodes);
        best_dup_count.append_value(r.best_dup_count);

        append_u8_slice(&mut neg_tokens, &r.neg_tokens);
        neg_size.append_value(r.neg_size);
        neg_trace_steps.append_value(r.neg_trace_steps);
        neg_peak_nodes.append_value(r.neg_peak_nodes);
        neg_dup_count.append_value(r.neg_dup_count);

        for probe_toks in &r.trace_input_tokens {
            append_u8_slice(trace_input_tokens.values(), probe_toks);
        }
        trace_input_tokens.append(true);

        trace_output_kind.append_value(r.trace_output_kind);

        for &v in &r.trace_outputs_lo {
            trace_outputs_lo.values().append_value(v);
        }
        trace_outputs_lo.append(true);

        for &v in &r.trace_outputs_hi {
            trace_outputs_hi.values().append_value(v);
        }
        trace_outputs_hi.append(true);
    }

    let columns: Vec<ArrayRef> = vec![
        Arc::new(id.finish()),
        Arc::new(split.finish()),
        Arc::new(behavior_hash.finish()),
        Arc::new(type_tokens.finish()),
        Arc::new(anchor_tokens.finish()),
        Arc::new(anchor_size.finish()),
        Arc::new(anchor_depth.finish()),
        Arc::new(anchor_static_steps.finish()),
        Arc::new(anchor_trace_steps.finish()),
        Arc::new(anchor_peak_nodes.finish()),
        Arc::new(anchor_dup_count.finish()),
        Arc::new(equiv_tokens.finish()),
        Arc::new(equiv_size.finish()),
        Arc::new(equiv_trace_steps.finish()),
        Arc::new(equiv_peak_nodes.finish()),
        Arc::new(equiv_dup_count.finish()),
        Arc::new(equiv2_tokens.finish()),
        Arc::new(equiv2_size.finish()),
        Arc::new(equiv2_trace_steps.finish()),
        Arc::new(equiv2_peak_nodes.finish()),
        Arc::new(equiv2_dup_count.finish()),
        Arc::new(best_tokens.finish()),
        Arc::new(best_size.finish()),
        Arc::new(best_trace_steps.finish()),
        Arc::new(best_peak_nodes.finish()),
        Arc::new(best_dup_count.finish()),
        Arc::new(neg_tokens.finish()),
        Arc::new(neg_size.finish()),
        Arc::new(neg_trace_steps.finish()),
        Arc::new(neg_peak_nodes.finish()),
        Arc::new(neg_dup_count.finish()),
        Arc::new(trace_input_tokens.finish()),
        Arc::new(trace_output_kind.finish()),
        Arc::new(trace_outputs_lo.finish()),
        Arc::new(trace_outputs_hi.finish()),
    ];

    Ok(RecordBatch::try_new(schema, columns)?)
}

fn append_u8_slice(builder: &mut ListBuilder<UInt8Builder>, slice: &[u8]) {
    for &b in slice {
        builder.values().append_value(b);
    }
    builder.append(true);
}
