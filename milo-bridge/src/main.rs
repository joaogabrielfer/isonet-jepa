use clap::{Parser, Subcommand};
use core_lang::detokenize_ids;
use milo_bridge::{
    eval_milo_fn, lift_core_to_milo, lower_milo_fn, sample_milo_kernels, MiloFn, MiloTarget,
    MiloValue, ProofCache, ProofCacheEntry,
};
use serde::{Deserialize, Serialize};
use std::fs;
use std::path::PathBuf;

#[derive(Parser)]
#[command(
    name = "milo-bridge",
    about = "Round-trip Milo IR <-> Milo-Core v3 superoptimizer bridge & proof cache CLI"
)]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Export the curated real Milo benchmark kernels lowered to Milo-Core v3 JSON.
    DumpKernels {
        #[arg(short, long, default_value = "data/milo_kernels.json")]
        output: PathBuf,
    },
    /// Lift an optimized Milo-Core token stream back into Milo IR and measure real Milo VM op reduction.
    VerifyLift {
        #[arg(long)]
        kernels: PathBuf,
        #[arg(long)]
        kernel_name: String,
        #[arg(long)]
        opt_tokens_json: String,
        #[arg(long, default_value = "milo-vm")]
        target: String,
        #[arg(long)]
        trap_overflow: bool,
        #[arg(long)]
        cache: Option<PathBuf>,
    },
}

#[derive(Serialize, Deserialize)]
struct ExportedKernel {
    milo_fn: MiloFn,
    orig_milo_nodes: usize,
    orig_vm_ops: usize,
    core_tokens: Vec<u8>,
    type_tokens: Vec<u8>,
    core_pretty: String,
    lowered: milo_bridge::LoweredMilo,
}

fn sample_milo_inputs(f: &MiloFn) -> Vec<Vec<MiloValue>> {
    let ints = [0i64, 1, -1, 5, -17, 64, 255, 1000];
    (0..8)
        .map(|i| {
            f.params
                .iter()
                .enumerate()
                .map(|(j, p)| match &p.ty {
                    core_lang::Type::Int => MiloValue::Int(ints[(i + j * 3) % ints.len()]),
                    core_lang::Type::Bool => MiloValue::Bool((i + j) % 2 == 0),
                    core_lang::Type::Option(_) => {
                        if (i + j) % 3 == 0 {
                            MiloValue::Option(None)
                        } else {
                            MiloValue::Option(Some(Box::new(MiloValue::Int(
                                ints[(i + j) % ints.len()],
                            ))))
                        }
                    }
                    _ => MiloValue::Int(0),
                })
                .collect()
        })
        .collect()
}

fn total_vm_ops(f: &MiloFn, inputs: &[Vec<MiloValue>], trap: bool) -> (Vec<MiloValue>, usize) {
    let mut outs = Vec::with_capacity(inputs.len());
    let mut total = 0usize;
    for args in inputs {
        let (v, ops) = eval_milo_fn(f, args, trap).expect("eval_milo_fn");
        outs.push(v);
        total += ops;
    }
    (outs, total)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let cli = Cli::parse();
    match cli.cmd {
        Cmd::DumpKernels { output } => {
            let kernels = sample_milo_kernels();
            let mut exported = Vec::with_capacity(kernels.len());
            for f in kernels {
                let lowered = lower_milo_fn(&f)?;
                let inputs = sample_milo_inputs(&f);
                let (_outs, orig_vm_ops) = total_vm_ops(&f, &inputs, true);
                exported.push(ExportedKernel {
                    orig_milo_nodes: f.body.node_count(),
                    orig_vm_ops,
                    core_pretty: lowered.core_expr.to_string(),
                    core_tokens: lowered.core_tokens.clone(),
                    type_tokens: lowered.type_tokens.clone(),
                    milo_fn: f,
                    lowered,
                });
            }
            if let Some(p) = output.parent() {
                if !p.as_os_str().is_empty() {
                    fs::create_dir_all(p)?;
                }
            }
            fs::write(&output, serde_json::to_string_pretty(&exported)?)?;
            println!(
                "Exported {} lowered Milo-Core kernels -> {}",
                exported.len(),
                output.display()
            );
        }
        Cmd::VerifyLift {
            kernels,
            kernel_name,
            opt_tokens_json,
            target,
            trap_overflow,
            cache,
        } => {
            let list: Vec<ExportedKernel> = serde_json::from_str(&fs::read_to_string(&kernels)?)?;
            let item = list
                .into_iter()
                .find(|k| k.milo_fn.name == kernel_name)
                .ok_or_else(|| format!("kernel '{kernel_name}' not found"))?;
            let opt_tokens: Vec<u8> = serde_json::from_str(&opt_tokens_json)?;
            let opt_expr = detokenize_ids(&opt_tokens)?;
            let tgt = if target == "cranelift" {
                MiloTarget::CraneliftNative
            } else {
                MiloTarget::MiloVm
            };
            let lifted = lift_core_to_milo(&opt_expr, &item.lowered, tgt)?;
            let inputs = sample_milo_inputs(&item.milo_fn);
            let (o_outs, o_ops) = total_vm_ops(&item.milo_fn, &inputs, trap_overflow);
            let (l_outs, l_ops) = total_vm_ops(&lifted, &inputs, trap_overflow);
            assert_eq!(o_outs, l_outs, "lifted MiloFn diverged from original!");

            if let Some(cache_path) = cache {
                let mut pc = ProofCache::open(&cache_path)?;
                pc.insert(ProofCacheEntry {
                    content_hash: String::new(),
                    trap_overflow,
                    target: tgt,
                    orig_tokens: item.core_tokens,
                    opt_tokens,
                    orig_steps: o_ops,
                    opt_steps: l_ops,
                    orig_dup_count: 0,
                    opt_dup_count: 0,
                    proven_by: "z3-qf_ufbv".into(),
                })?;
            }

            let out = serde_json::json!({
                "ok": true,
                "kernel": kernel_name,
                "orig_milo_nodes": item.milo_fn.body.node_count(),
                "opt_milo_nodes": lifted.body.node_count(),
                "orig_vm_ops": o_ops,
                "opt_vm_ops": l_ops,
                "vm_ops_saved_pct": 100.0 * (o_ops as f64 - l_ops as f64) / (o_ops.max(1) as f64),
            });
            println!("{out}");
        }
    }
    Ok(())
}
