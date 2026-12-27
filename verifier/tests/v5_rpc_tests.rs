use serde_json::{json, Value};
use std::io::{BufRead, BufReader, Write};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
use verifier::{LoopBisimulationSpec, LoopSpec, V5BoolExpr, V5IntExpr};

struct Rpc {
    child: Child,
    stdin: ChildStdin,
    reader: BufReader<ChildStdout>,
}

impl Rpc {
    fn spawn() -> Self {
        let mut child = Command::new(env!("CARGO_BIN_EXE_verifier"))
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit())
            .spawn()
            .expect("spawn verifier binary");
        let stdin = child.stdin.take().expect("verifier stdin");
        let stdout = child.stdout.take().expect("verifier stdout");
        Self {
            child,
            stdin,
            reader: BufReader::new(stdout),
        }
    }

    fn call(&mut self, req: &Value) -> Value {
        writeln!(self.stdin, "{}", serde_json::to_string(req).unwrap()).unwrap();
        self.stdin.flush().unwrap();
        let mut line = String::new();
        let read = self.reader.read_line(&mut line).unwrap();
        assert!(read > 0, "verifier process closed stdout unexpectedly");
        serde_json::from_str(&line).unwrap()
    }
}

impl Drop for Rpc {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

fn loop_bisim_spec(buggy_step: bool) -> LoopBisimulationSpec {
    let orig = LoopSpec {
        state_ints: vec!["i_o".into(), "acc_o".into()],
        init_ints: vec![V5IntExpr::Int(0), V5IntExpr::Int(0)],
        cond: V5BoolExpr::lt(V5IntExpr::var("i_o"), V5IntExpr::var("n")),
        step_ints: vec![
            V5IntExpr::add(V5IntExpr::var("i_o"), V5IntExpr::Int(1)),
            V5IntExpr::add(
                V5IntExpr::var("acc_o"),
                V5IntExpr::mul(V5IntExpr::var("i_o"), V5IntExpr::Int(8)),
            ),
        ],
        exit_val: V5IntExpr::var("acc_o"),
    };
    let cand = LoopSpec {
        state_ints: vec!["i_c".into(), "acc_c".into(), "str_c".into()],
        init_ints: vec![
            V5IntExpr::Int(0),
            V5IntExpr::Int(0),
            V5IntExpr::Int(0),
        ],
        cond: V5BoolExpr::lt(V5IntExpr::var("i_c"), V5IntExpr::var("n")),
        step_ints: vec![
            V5IntExpr::add(V5IntExpr::var("i_c"), V5IntExpr::Int(1)),
            V5IntExpr::add(V5IntExpr::var("acc_c"), V5IntExpr::var("str_c")),
            V5IntExpr::add(
                V5IntExpr::var("str_c"),
                V5IntExpr::Int(if buggy_step { 4 } else { 8 }),
            ),
        ],
        exit_val: V5IntExpr::var("acc_c"),
    };
    let invariant = V5BoolExpr::and(
        V5BoolExpr::and(
            V5BoolExpr::eq(V5IntExpr::var("i_o"), V5IntExpr::var("i_c")),
            V5BoolExpr::eq(V5IntExpr::var("acc_o"), V5IntExpr::var("acc_c")),
        ),
        V5BoolExpr::and(
            V5BoolExpr::and(
                V5BoolExpr::le(V5IntExpr::Int(0), V5IntExpr::var("i_o")),
                V5BoolExpr::le(V5IntExpr::var("i_o"), V5IntExpr::var("n")),
            ),
            V5BoolExpr::eq(
                V5IntExpr::var("str_c"),
                V5IntExpr::mul(V5IntExpr::var("i_o"), V5IntExpr::Int(8)),
            ),
        ),
    );
    LoopBisimulationSpec {
        params: vec!["n".into()],
        guards: vec![
            V5BoolExpr::le(V5IntExpr::Int(0), V5IntExpr::var("n")),
            V5BoolExpr::le(V5IntExpr::var("n"), V5IntExpr::Int(1_000_000)),
        ],
        orig,
        cand,
        invariant,
    }
}

#[test]
fn v5_jsonl_rpc_end_to_end_phase_b_and_c() {
    let mut rpc = Rpc::spawn();

    // --- Existing command (`op` tag) remains 100% backwards-compatible. ---
    let legacy = rpc.call(&json!({"op": "clif_cost_batch", "tokens_list": []}));
    assert_eq!(legacy["status"], "clif_cost_batch_ok");
    assert_eq!(legacy["costs"], json!([]));

    // --- verify_memory_plan: valid Borrowed + Stack + Arena + Perceus Reuse plan. ---
    let valid_plan = rpc.call(&json!({
        "cmd": "verify_memory_plan",
        "num_params": 2,
        "ops": [
            {"op": "alloc", "local": 2},
            {"op": "alloc", "local": 3},
            {"op": "use", "local": 0},
            {"op": "read", "local": 0},
            {"op": "use", "local": 1},
            {"op": "use", "local": 2},
            {"op": "alloc", "local": 4},
            {"op": "use", "local": 3},
            {"op": "return", "local": 4}
        ],
        "plan": {
            "param_modes": ["borrowed", "owned"],
            "alloc_modes": {
                "2": {"kind": "stack"},
                "3": {"kind": "arena", "region_id": 9},
                "4": {"kind": "reuse", "source_local": 1}
            },
            "unbox_return": true,
            "drop_points": {"2": 5, "3": 7}
        }
    }));
    assert_eq!(valid_plan, json!({"ok": true, "safe": true}));

    // Reject use-after-reuse.
    let uar = rpc.call(&json!({
        "cmd": "verify_memory_plan",
        "num_params": 1,
        "ops": [
            {"op": "alloc", "local": 1},
            {"op": "use", "local": 0}
        ],
        "plan": {
            "param_modes": ["owned"],
            "alloc_modes": {"1": {"kind": "reuse", "source_local": 0}}
        }
    }));
    assert_eq!(uar["ok"], true);
    assert_eq!(uar["safe"], false);
    assert!(uar["error"]
        .as_str()
        .unwrap()
        .contains("use-after-reuse of local 0"));

    // Reject escaping stack allocation.
    let escaping_stack = rpc.call(&json!({
        "cmd": "verify_memory_plan",
        "num_params": 0,
        "ops": [
            {"op": "alloc", "local": 0},
            {"op": "return", "local": 0}
        ],
        "plan": {"alloc_modes": {"0": {"kind": "stack"}}}
    }));
    assert_eq!(escaping_stack["ok"], true);
    assert_eq!(escaping_stack["safe"], false);
    assert!(escaping_stack["error"]
        .as_str()
        .unwrap()
        .contains("stack/arena local 0 cannot escape via return"));

    // --- verify_array_equiv: real Z3 QF_ABV proofs. ---
    // Store-to-load forwarding: Load(Store(m, i, v), i) == v -> unsat.
    let forwarding = rpc.call(&json!({
        "cmd": "verify_array_equiv",
        "orig": {
            "sort": "int",
            "expr": {
                "Load": {
                    "mem": {"Store": {"mem": {"Var": "m"}, "idx": {"Var": "i"}, "val": {"Var": "v"}}},
                    "idx": {"Var": "i"}
                }
            }
        },
        "cand": {"sort": "int", "expr": {"Var": "v"}},
        "timeout_ms": 3000
    }));
    assert_eq!(forwarding, json!({"ok": true, "smt_proven": true, "status": "unsat"}));

    // Unsound array index swap: Load(Store(m, i, v), j) vs Load(Store(m, j, v), i) -> sat.
    let swapped = rpc.call(&json!({
        "cmd": "verify_array_equiv",
        "orig": {
            "sort": "int",
            "expr": {
                "Load": {
                    "mem": {"Store": {"mem": {"Var": "m"}, "idx": {"Var": "i"}, "val": {"Var": "v"}}},
                    "idx": {"Var": "j"}
                }
            }
        },
        "cand": {
            "sort": "int",
            "expr": {
                "Load": {
                    "mem": {"Store": {"mem": {"Var": "m"}, "idx": {"Var": "j"}, "val": {"Var": "v"}}},
                    "idx": {"Var": "i"}
                }
            }
        },
        "timeout_ms": 3000
    }));
    assert_eq!(swapped["ok"], true);
    assert_eq!(swapped["smt_proven"], false);
    assert_eq!(swapped["status"], "sat");

    // Guarded non-alias load hoisting: guard i != j makes it provably equivalent.
    let guarded = rpc.call(&json!({
        "cmd": "verify_array_equiv",
        "orig": {
            "sort": "int",
            "expr": {
                "Load": {
                    "mem": {"Store": {"mem": {"Var": "m"}, "idx": {"Var": "i"}, "val": {"Var": "v"}}},
                    "idx": {"Var": "j"}
                }
            }
        },
        "cand": {"sort": "int", "expr": {"Load": {"mem": {"Var": "m"}, "idx": {"Var": "j"}}}},
        "guards": [{"guard": "ne", "a": {"Var": "i"}, "b": {"Var": "j"}}],
        "timeout_ms": 3000
    }));
    assert_eq!(guarded, json!({"ok": true, "smt_proven": true, "status": "unsat"}));

    // --- verify_loop_bisim: valid strength reduction + buggy step. ---
    let valid_spec = loop_bisim_spec(false);
    let valid_loop = rpc.call(&json!({
        "cmd": "verify_loop_bisim",
        "spec": serde_json::to_value(&valid_spec).unwrap(),
        "timeout_ms": 3000
    }));
    assert_eq!(valid_loop["ok"], true);
    assert_eq!(valid_loop["smt_proven"], true);
    assert_eq!(valid_loop["base_ok"], true);
    assert_eq!(valid_loop["step_ok"], true);
    assert_eq!(valid_loop["exit_ok"], true);

    let buggy_spec = loop_bisim_spec(true);
    let buggy_loop = rpc.call(&json!({
        "cmd": "verify_loop_bisim",
        "params": buggy_spec.params,
        "guards": serde_json::to_value(&buggy_spec.guards).unwrap(),
        "orig_loop": serde_json::to_value(&buggy_spec.orig).unwrap(),
        "cand_loop": serde_json::to_value(&buggy_spec.cand).unwrap(),
        "invariant": serde_json::to_value(&buggy_spec.invariant).unwrap(),
        "timeout_ms": 3000
    }));
    assert_eq!(buggy_loop["ok"], true);
    assert_eq!(buggy_loop["smt_proven"], false);
    assert_eq!(buggy_loop["base_ok"], true);
    assert_eq!(buggy_loop["step_ok"], false);
    assert_eq!(buggy_loop["exit_ok"], true);
}
