use core_lang::{check_closed, detokenize_ids};
use data_gen::egraph::RuleSet;
use data_gen::traces::{canonical_probes, run_execution_profile};
use serde::{Deserialize, Serialize};
use std::io::{self, BufRead, BufWriter, Write};
use verifier::{
    check_equiv_z3, egg_superoptimize, emit_equiv_smt2, fuzz_equiv, mcmc_superoptimize,
    BaselineResult, FuzzOutcome, SmtOutcome,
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
        z3_bin: Option<String>,
    },
    Cost {
        tokens: Vec<u8>,
        #[serde(default = "default_probes_small")]
        probes: usize,
        #[serde(default = "default_fuel")]
        fuel: usize,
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
    72
}
fn default_budget() -> usize {
    200
}
fn default_seed() -> u64 {
    42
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
        smt2: Option<String>,
        smt_outcome: Option<SmtOutcome>,
        orig_pretty: String,
        cand_pretty: String,
    },
    CostOk {
        static_steps: usize,
        total_trace_steps: usize,
        peak_nodes: usize,
        size: usize,
        depth: usize,
        pretty: String,
    },
    BaselineOk {
        result: BaselineResult,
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

            let fuzz = match fuzz_equiv(&orig, &cand, probes, fuel) {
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
                    ..
                } => {
                    let smt2 = if emit_smt2 {
                        emit_equiv_smt2(&orig, &cand).ok()
                    } else {
                        None
                    };
                    let smt_outcome = if let Some(bin) = z3_bin {
                        check_equiv_z3(&orig, &cand, &bin, 2000).ok()
                    } else {
                        None
                    };
                    Response::VerifyOk {
                        fuzz_equiv: true,
                        orig_steps: Some(orig_total_steps),
                        cand_steps: Some(cand_total_steps),
                        orig_peak_nodes: Some(orig_peak_nodes),
                        cand_peak_nodes: Some(cand_peak_nodes),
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
        } => {
            let expr = match detokenize_ids(&tokens) {
                Ok(e) => e,
                Err(e) => return Response::Error { message: format!("detokenize: {e}") },
            };
            let ty = match check_closed(&expr) {
                Ok(t) => t,
                Err(e) => return Response::Error { message: format!("type_check: {e}") },
            };
            let probe_list = canonical_probes(&ty, probes);
            match run_execution_profile(&expr, &probe_list, fuel) {
                Ok(prof) => Response::CostOk {
                    static_steps: prof.static_steps,
                    total_trace_steps: prof.total_trace_steps,
                    peak_nodes: prof.max_peak_nodes,
                    size: expr.size(),
                    depth: expr.depth(),
                    pretty: expr.to_string(),
                },
                Err(e) => Response::Error { message: format!("eval: {e}") },
            }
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
