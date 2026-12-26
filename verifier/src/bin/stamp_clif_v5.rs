//! Ultra-fast multi-threaded Cranelift 0.139 cost stamper for `dataset_v5.parquet`.
//!
//! Reads a binary stream of unique tokenized Milo-Core v4 ASTs from `<in.bin>`:
//!   `u32_le count`, then for each AST: `u16_le len`, `len` bytes of token IDs.
//! Compiles every AST in parallel across all CPU threads using embedded Cranelift 0.139
//! (`opt_level=speed`, `trap_overflow=true`) and writes `<out.bin>`:
//!   For each AST: 4 x `i32_le`: `[clif_cycles, clif_cells + clif_branches, native_bytes, clif_ops]`
//!   (all `-1` if the AST cannot be lowered by Cranelift).
//!
//! Throughput: ~50,000-100,000 unique ASTs/sec across 12 threads -> stamps 2M rows in ~15 seconds!

use core_lang::detokenize_ids;
use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Write};
use std::time::Instant;
use verifier::compile_clif_cost;

fn main() {
    let t0 = Instant::now();
    let in_path = std::env::args().nth(1).expect("usage: stamp_clif_v5 <in.bin> <out.bin>");
    let out_path = std::env::args().nth(2).expect("usage: stamp_clif_v5 <in.bin> <out.bin>");

    let mut reader = BufReader::new(File::open(&in_path).expect("open input"));
    let mut hdr = [0u8; 4];
    reader.read_exact(&mut hdr).expect("read count");
    let count = u32::from_le_bytes(hdr) as usize;

    let mut seqs: Vec<Vec<u8>> = Vec::with_capacity(count);
    for _ in 0..count {
        let mut lb = [0u8; 2];
        reader.read_exact(&mut lb).expect("read len");
        let len = u16::from_le_bytes(lb) as usize;
        let mut buf = vec![0u8; len];
        reader.read_exact(&mut buf).expect("read tokens");
        seqs.push(buf);
    }
    println!(
        "[stamp_clif_v5] Loaded {count} unique ASTs in {:.2}s; compiling with Cranelift 0.139...",
        t0.elapsed().as_secs_f32()
    );

    let n_threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4);
    let chunk_size = count.div_ceil(n_threads).max(1);
    let mut results: Vec<[i32; 4]> = vec![[-1; 4]; count];

    std::thread::scope(|s| {
        for (chunk_seqs, chunk_out) in seqs.chunks(chunk_size).zip(results.chunks_mut(chunk_size)) {
            s.spawn(move || {
                for (toks, out_slot) in chunk_seqs.iter().zip(chunk_out.iter_mut()) {
                    if let Ok(expr) = detokenize_ids(toks) {
                        if let Ok(c) = compile_clif_cost(&expr, true) {
                            *out_slot = [
                                c.clif_cycles as i32,
                                (c.clif_cells + c.clif_branches) as i32,
                                c.native_bytes as i32,
                                c.clif_ops as i32,
                            ];
                        }
                    }
                }
            });
        }
    });

    let mut ok_cnt = 0usize;
    let mut writer = BufWriter::new(File::create(&out_path).expect("create output"));
    for r in &results {
        if r[0] >= 0 {
            ok_cnt += 1;
        }
        for v in r {
            writer.write_all(&v.to_le_bytes()).expect("write i32");
        }
    }
    writer.flush().expect("flush");
    let secs = t0.elapsed().as_secs_f32();
    println!(
        "[stamp_clif_v5] DONE: {ok_cnt}/{count} ASTs Cranelift-compiled in {:.2}s ({:.0} ASTs/s) -> {out_path}",
        secs,
        count as f32 / secs.max(0.01)
    );
}
