use core_lang::{check_closed, detokenize_ids, verify_fn_memory_plan, FnMemoryPlan, MemoryOp};
use data_gen::egraph::RuleSet;
use data_gen::traces::{canonical_probes, run_execution_profile};
use serde::{Deserialize, Serialize};
use std::io::{self, BufRead, BufWriter, Write};
use verifier::clif_smt::verify_clif_region;
use verifier::{
    check_equiv_z3_with_bounds, compile_clif_cost, egg_extract_candidates, egg_superoptimize,
    emit_equiv_smt2_with_bounds, fuzz_equiv_with_bounds, mcmc_superoptimize,
    verify_clif_equiv, verify_guarded_array_equiv_with_opts, verify_loop_bisim, ArrExpr, ArrGuard,
    BaselineResult, ClifCost, ClifParamGuard, FuzzOutcome, LoopBisimulationSpec, LoopSpec,
    SmtOutcome, V5BoolExpr,
};

#[derive(Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
enum Request {
    Verify {
        orig_tokens: Vec<u8>,
        cand_tokens: Vec<u8>,
        #[serde(default = "default_probes")]
        probes: usize,
        #[serde(default = "default_fuel")]
        fuel: usize,
        #[serde(default)]
        emit_smt2: bool,
        #[serde(default)]
        trap_overflow: bool,
        #[serde(default)]
        param_bounds: Option<Vec<Option<(i64, i64)>>>,
        #[serde(default)]
        z3_bin: Option<String>,
    },
    Cost {
        tokens: Vec<u8>,
        #[serde(default = "default_probes_small")]
        probes: usize,
        #[serde(default = "default_fuel")]
        fuel: usize,
        #[serde(default = "default_trap_true")]
        trap_overflow: bool,
        #[serde(default)]
        include_traces: bool,
    },
    ClifCostBatch {
        tokens_list: Vec<Vec<u8>>,
        #[serde(default = "default_trap_true")]
        trap_overflow: bool,
    },
    Egg {
        tokens: Vec<u8>,
        #[serde(default)]
        extended: bool,
        #[serde(default = "default_probes")]
        probes: usize,
        #[serde(default = "default_max_tokens")]
        max_tokens: usize,
        #[serde(default = "default_fuel")]
        fuel: usize,
    },
    EggCands {
        tokens: Vec<u8>,
        #[serde(default)]
        extended: bool,
        #[serde(default = "default_max_tokens")]
        max_tokens: usize,
        #[serde(default = "default_egg_k")]
        k: usize,
    },
    Mcmc {
        tokens: Vec<u8>,
        #[serde(default = "default_budget")]
        budget: usize,
        #[serde(default = "default_probes")]
        probes: usize,
        #[serde(default = "default_max_tokens")]
        max_tokens: usize,
        #[serde(default = "default_fuel")]
        fuel: usize,
        #[serde(default = "default_seed")]
        seed: u64,
    },
    VerifyMemoryPlan {
        num_params: usize,
        ops: Vec<MemoryOp>,
        plan: FnMemoryPlan,
    },
    VerifyArrayEquiv {
        orig: ArrExpr,
        cand: ArrExpr,
        #[serde(default)]
        guards: Vec<ArrGuard>,
        #[serde(default = "default_timeout_ms")]
        timeout_ms: u64,
        #[serde(default = "default_trap_true")]
        trap_overflow: bool,
        #[serde(default)]
        z3_bin: Option<String>,
    },
    VerifyLoopBisim {
        #[serde(default)]
        spec: Option<LoopBisimulationSpec>,
        #[serde(default)]
        params: Vec<String>,
        #[serde(default)]
        guards: Vec<V5BoolExpr>,
        #[serde(default, alias = "orig_loop")]
        orig: Option<LoopSpec>,
        #[serde(default, alias = "cand_loop")]
        cand: Option<LoopSpec>,
        #[serde(default)]
        invariant: Option<V5BoolExpr>,
        #[serde(default = "default_timeout_ms")]
        timeout_ms: u64,
        #[serde(default = "default_trap_true")]
        trap_overflow: bool,
        #[serde(default)]
        z3_bin: Option<String>,
    },
    VerifyClifEquiv {
        orig_clif: String,
        cand_clif: String,
        #[serde(default)]
        guards: Vec<ClifParamGuard>,
        #[serde(default)]
        slice_blocks: Vec<u32>,
        #[serde(default = "default_clif_timeout_ms")]
        timeout_ms: u64,
        #[serde(default)]
        z3_bin: Option<String>,
    },
    VerifyClifRegion {
        orig_clif: String,
        cand_clif: String,
        #[serde(default, alias = "block_ids", alias = "slice_blocks")]
        blocks: Vec<u32>,
        #[serde(default)]
        block: Option<u32>,
        #[serde(default)]
        guards: Vec<ClifParamGuard>,
        #[serde(default = "default_clif_timeout_ms")]
        timeout_ms: u64,
        #[serde(default)]
        z3_bin: Option<String>,
    },
}

fn default_probes() -> usize {
    16
}
fn default_probes_small() -> usize {
    8
}
fn default_fuel() -> usize {
    100_000
}
fn default_max_tokens() -> usize {
    80
}
fn default_egg_k() -> usize {
    8
}
fn default_budget() -> usize {
    200
}
fn default_seed() -> u64 {
    42
}
fn default_trap_true() -> bool {
    true
}
fn default_timeout_ms() -> u64 {
    1500
}
fn default_clif_timeout_ms() -> u64 {
    2000
}

#[derive(Serialize)]
struct TraceWire {
    input_tokens: Vec<Vec<u8>>,
    out_lo: i64,
    out_hi: i64,
    out_kind: u8,
}

#[derive(Serialize)]
#[serde(tag = "status", rename_all = "snake_case")]
enum Response {
    VerifyOk {
        fuzz_equiv: bool,
        orig_steps: Option<usize>,
        cand_steps: Option<usize>,
        orig_peak_nodes: Option<usize>,
        cand_peak_nodes: Option<usize>,
        orig_dup_count: Option<usize>,
        cand_dup_count: Option<usize>,
        orig_clif: Option<ClifCost>,
        cand_clif: Option<ClifCost>,
        cand_uses_simd: bool,
        smt2: Option<String>,
        smt_outcome: Option<SmtOutcome>,
        orig_pretty: String,
        cand_pretty: String,
    },
    CostOk {
        static_steps: usize,
        total_trace_steps: usize,
        peak_nodes: usize,
        dup_count: usize,
        clif: Option<ClifCost>,
        #[serde(skip_serializing_if = "Option::is_none")]
        traces: Option<Vec<TraceWire>>,
        uses_simd: bool,
        size: usize,
        depth: usize,
        pretty: String,
    },
    ClifCostBatchOk {
        costs: Vec<Option<ClifCost>>,
    },
    BaselineOk {
        result: BaselineResult,
    },
    EggCandsOk {
        candidates: Vec<Vec<u8>>,
    },
    Error {
        message: String,
    },
}

#[derive(Serialize)]
#[serde(untagged)]
enum WireResponse {
    Legacy(Response),
    VerifyMemoryPlan {
        ok: bool,
        safe: bool,
        #[serde(skip_serializing_if = "Option::is_none")]
        error: Option<String>,
    },
    VerifyArrayEquiv {
        ok: bool,
        smt_proven: bool,
        status: String,
        #[serde(skip_serializing_if = "Option::is_none")]
        error: Option<String>,
    },
    VerifyLoopBisim {
        ok: bool,
        smt_proven: bool,
        base_ok: bool,
        step_ok: bool,
        exit_ok: bool,
        #[serde(skip_serializing_if = "Option::is_none")]
        error: Option<String>,
    },
    VerifyClifEquiv {
        ok: bool,
        smt_proven: bool,
        status: String,
        #[serde(skip_serializing_if = "Option::is_none")]
        error: Option<String>,
    },
}

fn legacy_error(message: impl Into<String>) -> WireResponse {
    WireResponse::Legacy(Response::Error {
        message: message.into(),
    })
}

fn resolve_z3_bin(z3_bin: Option<String>) -> String {
    if let Some(bin) = z3_bin {
        if !bin.is_empty() {
            return bin;
        }
    }
    if let Ok(bin) = std::env::var("Z3_BIN") {
        if !bin.is_empty() {
            return bin;
        }
    }
    let venv_z3 = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .map(|p| p.join(".venv/bin/z3"));
    if let Some(path) = venv_z3 {
        if path.exists() {
            return path.to_string_lossy().into_owned();
        }
    }
    let main_repo_z3 = std::path::PathBuf::from(
        "/home/joaogabriel/personal/programming/projects/ast-jepa/.venv/bin/z3",
    );
    if main_repo_z3.exists() {
        return main_repo_z3.to_string_lossy().into_owned();
    }
    "z3".to_string()
}

fn parse_request_line(line: &str) -> Result<Request, serde_json::Error> {
    // Fast path preserves exact legacy `"op"` behavior (including numeric map keys).
    let first_err = match serde_json::from_str::<Request>(line) {
        Ok(req) => return Ok(req),
        Err(err) => err,
    };
    let mut value: serde_json::Value = match serde_json::from_str(line) {
        Ok(value) => value,
        Err(_) => return Err(first_err),
    };
    let Some(obj) = value.as_object_mut() else {
        return Err(first_err);
    };
    if obj.contains_key("op") {
        return Err(first_err);
    }
    let Some(cmd) = obj.remove("cmd") else {
        return Err(first_err);
    };
    obj.insert("op".to_string(), cmd);
    let mapped = serde_json::to_string(&value)?;
    serde_json::from_str::<Request>(&mapped)
}

fn handle_request(req: Request) -> WireResponse {
    match req {
        Request::Verify {
            orig_tokens,
            cand_tokens,
            probes,
            fuel,
            emit_smt2,
            trap_overflow,
            param_bounds,
            z3_bin,
        } => {
            let orig = match detokenize_ids(&orig_tokens) {
                Ok(e) => e,
                Err(e) => return legacy_error(format!("orig detokenize: {e}")),
            };
            let cand = match detokenize_ids(&cand_tokens) {
                Ok(e) => e,
                Err(e) => return legacy_error(format!("cand detokenize: {e}")),
            };
            let cand_uses_simd = cand.uses_simd();
            let bounds_slice = param_bounds.as_deref();

            let fuzz = match fuzz_equiv_with_bounds(&orig, &cand, probes, fuel, bounds_slice) {
                Ok(f) => f,
                Err(e) => return legacy_error(format!("fuzz_equiv: {e}")),
            };

            match fuzz {
                FuzzOutcome::Counterexample { .. } => WireResponse::Legacy(Response::VerifyOk {
                    fuzz_equiv: false,
                    orig_steps: None,
                    cand_steps: None,
                    orig_peak_nodes: None,
                    cand_peak_nodes: None,
                    orig_dup_count: None,
                    cand_dup_count: None,
                    orig_clif: None,
                    cand_clif: None,
                    cand_uses_simd,
                    smt2: None,
                    smt_outcome: None,
                    orig_pretty: orig.to_string(),
                    cand_pretty: cand.to_string(),
                }),
                FuzzOutcome::Equivalent {
                    orig_total_steps,
                    cand_total_steps,
                    orig_peak_nodes,
                    cand_peak_nodes,
                    orig_dup_count,
                    cand_dup_count,
                    ..
                } => {
                    let orig_clif = compile_clif_cost(&orig, trap_overflow).ok();
                    let cand_clif = compile_clif_cost(&cand, trap_overflow).ok();
                    let smt2 = if emit_smt2 {
                        emit_equiv_smt2_with_bounds(&orig, &cand, trap_overflow, bounds_slice).ok()
                    } else {
                        None
                    };
                    let smt_outcome = if let Some(bin) = z3_bin {
                        check_equiv_z3_with_bounds(
                            &orig,
                            &cand,
                            &bin,
                            2000,
                            trap_overflow,
                            bounds_slice,
                        )
                        .ok()
                    } else {
                        None
                    };
                    WireResponse::Legacy(Response::VerifyOk {
                        fuzz_equiv: true,
                        orig_steps: Some(orig_total_steps),
                        cand_steps: Some(cand_total_steps),
                        orig_peak_nodes: Some(orig_peak_nodes),
                        cand_peak_nodes: Some(cand_peak_nodes),
                        orig_dup_count: Some(orig_dup_count),
                        cand_dup_count: Some(cand_dup_count),
                        orig_clif,
                        cand_clif,
                        cand_uses_simd,
                        smt2,
                        smt_outcome,
                        orig_pretty: orig.to_string(),
                        cand_pretty: cand.to_string(),
                    })
                }
            }
        }
        Request::Cost {
            tokens,
            probes,
            fuel,
            trap_overflow,
            include_traces,
        } => {
            let expr = match detokenize_ids(&tokens) {
                Ok(e) => e,
                Err(e) => return legacy_error(format!("detokenize: {e}")),
            };
            let ty = match check_closed(&expr) {
                Ok(t) => t,
                Err(e) => return legacy_error(format!("type_check: {e}")),
            };
            let clif = compile_clif_cost(&expr, trap_overflow).ok();
            let probe_list = canonical_probes(&ty, probes);
            match run_execution_profile(&expr, &probe_list, fuel) {
                Ok(prof) => {
                    let traces = if include_traces {
                        Some(
                            prof.traces
                                .iter()
                                .map(|tr| {
                                    let (lo, hi) = tr.output.lo_hi();
                                    TraceWire {
                                        input_tokens: tr.input_tokens.clone(),
                                        out_lo: lo,
                                        out_hi: hi,
                                        out_kind: tr.output.kind_id(),
                                    }
                                })
                                .collect(),
                        )
                    } else {
                        None
                    };
                    WireResponse::Legacy(Response::CostOk {
                        static_steps: prof.static_steps,
                        total_trace_steps: prof.total_trace_steps,
                        peak_nodes: prof.max_peak_nodes,
                        dup_count: prof.total_dup_count,
                        clif,
                        traces,
                        uses_simd: expr.uses_simd(),
                        size: expr.size(),
                        depth: expr.depth(),
                        pretty: expr.to_string(),
                    })
                }
                Err(e) => legacy_error(format!("eval: {e}")),
            }
        }
        Request::ClifCostBatch {
            tokens_list,
            trap_overflow,
        } => {
            let costs = tokens_list
                .iter()
                .map(|toks| {
                    let expr = detokenize_ids(toks).ok()?;
                    compile_clif_cost(&expr, trap_overflow).ok()
                })
                .collect();
            WireResponse::Legacy(Response::ClifCostBatchOk { costs })
        }
        Request::Egg {
            tokens,
            extended,
            probes,
            max_tokens,
            fuel,
        } => {
            let expr = match detokenize_ids(&tokens) {
                Ok(e) => e,
                Err(e) => return legacy_error(format!("detokenize: {e}")),
            };
            let rule_set = if extended {
                RuleSet::Extended
            } else {
                RuleSet::Core
            };
            match egg_superoptimize(&expr, rule_set, probes, max_tokens, fuel) {
                Some(result) => WireResponse::Legacy(Response::BaselineOk { result }),
                None => legacy_error("egg_superoptimize failed"),
            }
        }
        Request::EggCands {
            tokens,
            extended,
            max_tokens,
            k,
        } => {
            let expr = match detokenize_ids(&tokens) {
                Ok(e) => e,
                Err(e) => return legacy_error(format!("detokenize: {e}")),
            };
            let rule_set = if extended {
                RuleSet::Extended
            } else {
                RuleSet::Core
            };
            match egg_extract_candidates(&expr, rule_set, max_tokens, k) {
                Some(candidates) => WireResponse::Legacy(Response::EggCandsOk { candidates }),
                None => legacy_error("egg_extract_candidates failed"),
            }
        }
        Request::Mcmc {
            tokens,
            budget,
            probes,
            max_tokens,
            fuel,
            seed,
        } => {
            let expr = match detokenize_ids(&tokens) {
                Ok(e) => e,
                Err(e) => return legacy_error(format!("detokenize: {e}")),
            };
            match mcmc_superoptimize(&expr, budget, probes, max_tokens, fuel, seed) {
                Some(result) => WireResponse::Legacy(Response::BaselineOk { result }),
                None => legacy_error("mcmc_superoptimize failed"),
            }
        }
        Request::VerifyMemoryPlan {
            num_params,
            ops,
            plan,
        } => match verify_fn_memory_plan(num_params, &ops, &plan) {
            Ok(()) => WireResponse::VerifyMemoryPlan {
                ok: true,
                safe: true,
                error: None,
            },
            Err(error) => WireResponse::VerifyMemoryPlan {
                ok: true,
                safe: false,
                error: Some(error),
            },
        },
        Request::VerifyArrayEquiv {
            orig,
            cand,
            guards,
            timeout_ms,
            trap_overflow,
            z3_bin,
        } => {
            let z3 = resolve_z3_bin(z3_bin);
            let timeout_ms = timeout_ms.min(u32::MAX as u64) as u32;
            match verify_guarded_array_equiv_with_opts(
                &orig,
                &cand,
                &guards,
                &z3,
                timeout_ms,
                trap_overflow,
            ) {
                Ok(outcome) => WireResponse::VerifyArrayEquiv {
                    ok: true,
                    smt_proven: outcome.is_proven(),
                    status: outcome.status_str().to_string(),
                    error: None,
                },
                Err(e) => WireResponse::VerifyArrayEquiv {
                    ok: false,
                    smt_proven: false,
                    status: "unknown".to_string(),
                    error: Some(e.to_string()),
                },
            }
        }
        Request::VerifyClifEquiv {
            orig_clif,
            cand_clif,
            guards,
            slice_blocks,
            timeout_ms,
            z3_bin,
        } => {
            let z3 = resolve_z3_bin(z3_bin);
            let timeout_ms = timeout_ms.min(u32::MAX as u64) as u32;
            let result = if slice_blocks.is_empty() {
                verify_clif_equiv(&orig_clif, &cand_clif, &z3, timeout_ms, &guards)
            } else {
                verify_clif_region(
                    &orig_clif,
                    &cand_clif,
                    &slice_blocks,
                    &z3,
                    timeout_ms,
                    &guards,
                )
            };
            match result {
                Ok(outcome) => WireResponse::VerifyClifEquiv {
                    ok: true,
                    smt_proven: outcome.is_proven(),
                    status: outcome.status_str().to_string(),
                    error: None,
                },
                Err(e) => WireResponse::VerifyClifEquiv {
                    ok: false,
                    smt_proven: false,
                    status: "unknown".to_string(),
                    error: Some(e.to_string()),
                },
            }
        }
        Request::VerifyClifRegion {
            orig_clif,
            cand_clif,
            blocks,
            block,
            guards,
            timeout_ms,
            z3_bin,
        } => {
            let z3 = resolve_z3_bin(z3_bin);
            let timeout_ms = timeout_ms.min(u32::MAX as u64) as u32;
            let mut region_blocks = blocks;
            if region_blocks.is_empty() {
                if let Some(b) = block {
                    region_blocks.push(b);
                }
            }
            match verify_clif_region(
                &orig_clif,
                &cand_clif,
                &region_blocks,
                &z3,
                timeout_ms,
                &guards,
            ) {
                Ok(outcome) => WireResponse::VerifyClifEquiv {
                    ok: true,
                    smt_proven: outcome.is_proven(),
                    status: outcome.status_str().to_string(),
                    error: None,
                },
                Err(e) => WireResponse::VerifyClifEquiv {
                    ok: false,
                    smt_proven: false,
                    status: "unknown".to_string(),
                    error: Some(e.to_string()),
                },
            }
        }
        Request::VerifyLoopBisim {
            spec,
            params,
            guards,
            orig,
            cand,
            invariant,
            timeout_ms,
            trap_overflow,
            z3_bin,
        } => {
            let spec = match spec {
                Some(spec) => spec,
                None => match (orig, cand, invariant) {
                    (Some(orig), Some(cand), Some(invariant)) => LoopBisimulationSpec {
                        params,
                        guards,
                        orig,
                        cand,
                        invariant,
                    },
                    _ => {
                        return WireResponse::VerifyLoopBisim {
                            ok: false,
                            smt_proven: false,
                            base_ok: false,
                            step_ok: false,
                            exit_ok: false,
                            error: Some(
                                "verify_loop_bisim requires `spec` or `orig`/`cand`/`invariant`"
                                    .to_string(),
                            ),
                        };
                    }
                },
            };
            let z3 = resolve_z3_bin(z3_bin);
            let timeout_ms = timeout_ms.min(u32::MAX as u64) as u32;
            match verify_loop_bisim(&spec, &z3, timeout_ms, trap_overflow) {
                Ok(proof) => WireResponse::VerifyLoopBisim {
                    ok: true,
                    smt_proven: proof.proven,
                    base_ok: matches!(proof.base, SmtOutcome::ProvenEquivalent),
                    step_ok: matches!(proof.step, SmtOutcome::ProvenEquivalent),
                    exit_ok: matches!(proof.exit, SmtOutcome::ProvenEquivalent),
                    error: None,
                },
                Err(e) => WireResponse::VerifyLoopBisim {
                    ok: false,
                    smt_proven: false,
                    base_ok: false,
                    step_ok: false,
                    exit_ok: false,
                    error: Some(e.to_string()),
                },
            }
        }
    }
}

fn main() -> io::Result<()> {
    let stdin = io::stdin();
    let stdout = io::stdout();
    let mut out = BufWriter::new(stdout.lock());

    for line in stdin.lock().lines() {
        let line = line?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let resp = match parse_request_line(trimmed) {
            Ok(req) => match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                handle_request(req)
            })) {
                Ok(resp) => resp,
                Err(payload) => {
                    let panic_msg = if let Some(s) = payload.downcast_ref::<&str>() {
                        (*s).to_string()
                    } else if let Some(s) = payload.downcast_ref::<String>() {
                        s.clone()
                    } else {
                        "unknown panic payload".to_string()
                    };
                    legacy_error(format!("internal panic while handling request: {panic_msg}"))
                }
            },
            Err(e) => legacy_error(format!("invalid JSON request: {e}")),
        };
        serde_json::to_writer(&mut out, &resp)?;
        out.write_all(b"\n")?;
        out.flush()?;
    }

    Ok(())
}
