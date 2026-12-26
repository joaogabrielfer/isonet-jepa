use core_lang::{check_closed, detokenize_ids};
use data_gen::egraph::RuleSet;
use data_gen::traces::{canonical_probes, run_execution_profile};
use serde::{Deserialize, Serialize};
use std::io::{self, BufRead, BufWriter, Write};
use verifier::{
    check_equiv_z3_with_bounds, compile_clif_cost, egg_extract_candidates, egg_superoptimize,
    emit_equiv_smt2_with_bounds, fuzz_equiv_with_bounds, mcmc_superoptimize, BaselineResult,
    ClifCost, FuzzOutcome, SmtOutcome,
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

fn handle_request(req: Request) -> Response {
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
                Err(e) => return Response::Error { message: format!("orig detokenize: {e}") },
            };
            let cand = match detokenize_ids(&cand_tokens) {
                Ok(e) => e,
                Err(e) => return Response::Error { message: format!("cand detokenize: {e}") },
            };
            let cand_uses_simd = cand.uses_simd();
            let bounds_slice = param_bounds.as_deref();

            let fuzz = match fuzz_equiv_with_bounds(&orig, &cand, probes, fuel, bounds_slice) {
                Ok(f) => f,
                Err(e) => return Response::Error { message: format!("fuzz_equiv: {e}") },
            };

            match fuzz {
                FuzzOutcome::Counterexample { .. } => Response::VerifyOk {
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
                },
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
                    Response::VerifyOk {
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
                    }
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
                Err(e) => return Response::Error { message: format!("detokenize: {e}") },
            };
            let ty = match check_closed(&expr) {
                Ok(t) => t,
                Err(e) => return Response::Error { message: format!("type_check: {e}") },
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
                    Response::CostOk {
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
                    }
                }
                Err(e) => Response::Error { message: format!("eval: {e}") },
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
            Response::ClifCostBatchOk { costs }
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
                Err(e) => return Response::Error { message: format!("detokenize: {e}") },
            };
            let rule_set = if extended {
                RuleSet::Extended
            } else {
                RuleSet::Core
            };
            match egg_superoptimize(&expr, rule_set, probes, max_tokens, fuel) {
                Some(result) => Response::BaselineOk { result },
                None => Response::Error {
                    message: "egg_superoptimize failed".to_string(),
                },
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
                Err(e) => return Response::Error { message: format!("detokenize: {e}") },
            };
            let rule_set = if extended {
                RuleSet::Extended
            } else {
                RuleSet::Core
            };
            match egg_extract_candidates(&expr, rule_set, max_tokens, k) {
                Some(candidates) => Response::EggCandsOk { candidates },
                None => Response::Error {
                    message: "egg_extract_candidates failed".to_string(),
                },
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
                Err(e) => return Response::Error { message: format!("detokenize: {e}") },
            };
            match mcmc_superoptimize(&expr, budget, probes, max_tokens, fuel, seed) {
                Some(result) => Response::BaselineOk { result },
                None => Response::Error {
                    message: "mcmc_superoptimize failed".to_string(),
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
        let resp = match serde_json::from_str::<Request>(trimmed) {
            Ok(req) => handle_request(req),
            Err(e) => Response::Error {
                message: format!("invalid JSON request: {e}"),
            },
        };
        serde_json::to_writer(&mut out, &resp)?;
        out.write_all(b"\n")?;
        out.flush()?;
    }

    Ok(())
}
