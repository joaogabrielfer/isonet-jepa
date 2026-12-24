use core_lang::{check_closed, Expr, Type};
use serde::{Deserialize, Serialize};
use std::io::Write;
use std::process::{Command, Stdio};
use std::rc::Rc;
use thiserror::Error;

#[derive(Clone, Debug, PartialEq, Eq, Error)]
pub enum SmtError {
    #[error("type error: {0}")]
    Type(#[from] core_lang::TypeError),
    #[error("type mismatch between original ({orig}) and candidate ({cand})")]
    TypeMismatch { orig: Type, cand: Type },
    #[error("unsupported higher-order signature for QF_UFBV SMT encoding: {0}")]
    UnsupportedSignature(Type),
    #[error("symbolic normalization exceeded step budget")]
    SymEvalBudgetExceeded,
    #[error("internal symbolic evaluation error: {0}")]
    SymEvalInternal(&'static str),
    #[error("Z3 invocation error: {0}")]
    SolverIo(String),
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum SmtOutcome {
    /// Z3 proved `unsat` on `(not (= lhs rhs))`: 100% mathematically equivalent across all inputs.
    ProvenEquivalent,
    /// Z3 found a counterexample (`sat`).
    Disproven { model: String },
    /// Solver returned `unknown` or timed out.
    Unknown { detail: String },
}

#[derive(Clone, Debug)]
enum SymVal {
    /// An SMT-LIB2 `(_ BitVec 32)` term.
    Bv32(String),
    /// An SMT-LIB2 `Bool` term.
    Bool(String),
    /// A lambda closure captured during symbolic beta-normalization.
    Closure { env: Rc<Vec<SymVal>>, body: Expr },
    /// An uninterpreted first-order function symbol (e.g. for `Int -> Int` arguments).
    UninterpFn { name: String, ret_is_bool: bool },
    /// Conditional over function values (`if cond then f1 else f2`).
    IteFn {
        cond: String,
        then_fn: Box<SymVal>,
        else_fn: Box<SymVal>,
    },
}

fn bv32_lit(n: i32) -> String {
    format!("#x{:08x}", n as u32)
}

fn sym_ite(cond: &str, t: SymVal, e: SymVal) -> Result<SymVal, SmtError> {
    match (t, e) {
        (SymVal::Bv32(a), SymVal::Bv32(b)) => Ok(SymVal::Bv32(format!("(ite {cond} {a} {b})"))),
        (SymVal::Bool(a), SymVal::Bool(b)) => Ok(SymVal::Bool(format!("(ite {cond} {a} {b})"))),
        (tf, ef) => Ok(SymVal::IteFn {
            cond: cond.to_string(),
            then_fn: Box::new(tf),
            else_fn: Box::new(ef),
        }),
    }
}

fn sym_apply(func: SymVal, arg: SymVal, budget: &mut usize) -> Result<SymVal, SmtError> {
    if *budget == 0 {
        return Err(SmtError::SymEvalBudgetExceeded);
    }
    *budget -= 1;

    match func {
        SymVal::Closure { env, body } => {
            let mut next_env = (*env).clone();
            next_env.push(arg);
            sym_eval(&body, &Rc::new(next_env), budget)
        }
        SymVal::UninterpFn { name, ret_is_bool } => {
            let arg_term = match arg {
                SymVal::Bv32(s) | SymVal::Bool(s) => s,
                _ => return Err(SmtError::SymEvalInternal("non-ground arg to uninterpreted fn")),
            };
            let call = format!("({name} {arg_term})");
            if ret_is_bool {
                Ok(SymVal::Bool(call))
            } else {
                Ok(SymVal::Bv32(call))
            }
        }
        SymVal::IteFn {
            cond,
            then_fn,
            else_fn,
        } => {
            let tv = sym_apply(*then_fn, arg.clone(), budget)?;
            let ev = sym_apply(*else_fn, arg, budget)?;
            sym_ite(&cond, tv, ev)
        }
        _ => Err(SmtError::SymEvalInternal("applied non-function")),
    }
}

fn sym_eval(expr: &Expr, env: &Rc<Vec<SymVal>>, budget: &mut usize) -> Result<SymVal, SmtError> {
    if *budget == 0 {
        return Err(SmtError::SymEvalBudgetExceeded);
    }
    *budget -= 1;

    match expr {
        Expr::Var(idx) => {
            let i = *idx as usize;
            if i < env.len() {
                Ok(env[env.len() - 1 - i].clone())
            } else {
                Err(SmtError::SymEvalInternal("unbound var"))
            }
        }
        Expr::Int(n) => Ok(SymVal::Bv32(bv32_lit(*n))),
        Expr::Bool(b) => Ok(SymVal::Bool(if *b { "true" } else { "false" }.to_string())),
        Expr::Lam(_, body) => Ok(SymVal::Closure {
            env: Rc::clone(env),
            body: (**body).clone(),
        }),
        Expr::App(f, a) => {
            let fv = sym_eval(f, env, budget)?;
            let av = sym_eval(a, env, budget)?;
            sym_apply(fv, av, budget)
        }
        Expr::Add(a, b) => {
            let SymVal::Bv32(sa) = sym_eval(a, env, budget)? else {
                return Err(SmtError::SymEvalInternal("expected Bv32"));
            };
            let SymVal::Bv32(sb) = sym_eval(b, env, budget)? else {
                return Err(SmtError::SymEvalInternal("expected Bv32"));
            };
            Ok(SymVal::Bv32(format!("(bvadd {sa} {sb})")))
        }
        Expr::Sub(a, b) => {
            let SymVal::Bv32(sa) = sym_eval(a, env, budget)? else {
                return Err(SmtError::SymEvalInternal("expected Bv32"));
            };
            let SymVal::Bv32(sb) = sym_eval(b, env, budget)? else {
                return Err(SmtError::SymEvalInternal("expected Bv32"));
            };
            Ok(SymVal::Bv32(format!("(bvsub {sa} {sb})")))
        }
        Expr::Eq(a, b) => {
            let SymVal::Bv32(sa) = sym_eval(a, env, budget)? else {
                return Err(SmtError::SymEvalInternal("expected Bv32"));
            };
            let SymVal::Bv32(sb) = sym_eval(b, env, budget)? else {
                return Err(SmtError::SymEvalInternal("expected Bv32"));
            };
            Ok(SymVal::Bool(format!("(= {sa} {sb})")))
        }
        Expr::Lt(a, b) => {
            let SymVal::Bv32(sa) = sym_eval(a, env, budget)? else {
                return Err(SmtError::SymEvalInternal("expected Bv32"));
            };
            let SymVal::Bv32(sb) = sym_eval(b, env, budget)? else {
                return Err(SmtError::SymEvalInternal("expected Bv32"));
            };
            Ok(SymVal::Bool(format!("(bvslt {sa} {sb})")))
        }
        Expr::If(c, t, e) => {
            let SymVal::Bool(sc) = sym_eval(c, env, budget)? else {
                return Err(SmtError::SymEvalInternal("expected Bool condition"));
            };
            let tv = sym_eval(t, env, budget)?;
            let ev = sym_eval(e, env, budget)?;
            sym_ite(&sc, tv, ev)
        }
    }
}

fn smt_sort(ty: &Type) -> Option<&'static str> {
    match ty {
        Type::Int => Some("(_ BitVec 32)"),
        Type::Bool => Some("Bool"),
        Type::Arrow(_, _) => None,
    }
}

/// Emit a complete `QF_UFBV` SMT-LIB2 query checking whether `orig` and `cand` are
/// mathematically equivalent on ALL 32-bit inputs (and all uninterpreted unary functions).
///
/// The query asserts `(not (= lhs rhs))` so `unsat` proves exact equivalence.
pub fn emit_equiv_smt2(orig: &Expr, cand: &Expr) -> Result<String, SmtError> {
    let ty_orig = check_closed(orig)?;
    let ty_cand = check_closed(cand)?;
    if ty_orig != ty_cand {
        return Err(SmtError::TypeMismatch {
            orig: ty_orig,
            cand: ty_cand,
        });
    }

    let (arg_tys, ret_ty) = ty_orig.split_arrows();
    if smt_sort(&ret_ty).is_none() {
        return Err(SmtError::UnsupportedSignature(ty_orig));
    }

    let mut script = String::new();
    let mut has_uf = false;
    let mut sym_args = Vec::with_capacity(arg_tys.len());

    let mut decls = String::new();
    for (i, arg_ty) in arg_tys.iter().enumerate() {
        let name = format!("arg_{i}");
        match arg_ty {
            Type::Int => {
                decls.push_str(&format!("(declare-const {name} (_ BitVec 32))\n"));
                sym_args.push(SymVal::Bv32(name));
            }
            Type::Bool => {
                decls.push_str(&format!("(declare-const {name} Bool)\n"));
                sym_args.push(SymVal::Bool(name));
            }
            Type::Arrow(a, b) => {
                let (Some(sa), Some(sb)) = (smt_sort(a), smt_sort(b)) else {
                    return Err(SmtError::UnsupportedSignature(ty_orig));
                };
                has_uf = true;
                decls.push_str(&format!("(declare-fun {name} ({sa}) {sb})\n"));
                sym_args.push(SymVal::UninterpFn {
                    name,
                    ret_is_bool: matches!(b.as_ref(), Type::Bool),
                });
            }
        }
    }

    script.push_str(if has_uf {
        "(set-logic QF_UFBV)\n"
    } else {
        "(set-logic QF_BV)\n"
    });
    script.push_str(&decls);

    let mut budget = 50_000usize;
    let empty = Rc::new(Vec::new());
    let mut lhs_val = sym_eval(orig, &empty, &mut budget)?;
    let mut rhs_val = sym_eval(cand, &empty, &mut budget)?;
    for arg in &sym_args {
        lhs_val = sym_apply(lhs_val, arg.clone(), &mut budget)?;
        rhs_val = sym_apply(rhs_val, arg.clone(), &mut budget)?;
    }

    let (lhs_term, rhs_term) = match (lhs_val, rhs_val) {
        (SymVal::Bv32(l), SymVal::Bv32(r)) | (SymVal::Bool(l), SymVal::Bool(r)) => (l, r),
        _ => return Err(SmtError::SymEvalInternal("mismatched symbolic result sorts")),
    };

    script.push_str(&format!("(assert (not (= {lhs_term} {rhs_term})))\n"));
    script.push_str("(check-sat)\n");
    Ok(script)
}

/// Run an external Z3 binary (e.g. `"z3"` or `".venv/bin/z3"`) on the generated `QF_UFBV` query.
pub fn check_equiv_z3(
    orig: &Expr,
    cand: &Expr,
    z3_bin: &str,
    timeout_ms: u32,
) -> Result<SmtOutcome, SmtError> {
    let smt2 = emit_equiv_smt2(orig, cand)?;
    let timeout_arg = format!("-T:{}", (timeout_ms.div_ceil(1000)).max(1));

    let mut child = Command::new(z3_bin)
        .args(["-in", "-smt2", &timeout_arg])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| SmtError::SolverIo(format!("failed to spawn '{z3_bin}': {e}")))?;

    if let Some(mut stdin) = child.stdin.take() {
        stdin
            .write_all(smt2.as_bytes())
            .map_err(|e| SmtError::SolverIo(e.to_string()))?;
    }

    let output = child
        .wait_with_output()
        .map_err(|e| SmtError::SolverIo(e.to_string()))?;
    let stdout = String::from_utf8_lossy(&output.stdout).trim().to_string();
    let stderr = String::from_utf8_lossy(&output.stderr).trim().to_string();

    if stdout.starts_with("unsat") {
        Ok(SmtOutcome::ProvenEquivalent)
    } else if stdout.starts_with("sat") {
        Ok(SmtOutcome::Disproven { model: stdout })
    } else {
        Ok(SmtOutcome::Unknown {
            detail: if stderr.is_empty() { stdout } else { stderr },
        })
    }
}
