use core_lang::{check_closed, Expr, Type};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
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
    #[error("sort mismatch between original ({orig}) and candidate ({cand})")]
    SortMismatch { orig: String, cand: String },
    #[error("unsupported higher-order signature for QF_UFBV SMT encoding: {0}")]
    UnsupportedSignature(Type),
    #[error("symbolic normalization exceeded step budget")]
    SymEvalBudgetExceeded,
    #[error("internal symbolic evaluation error: {0}")]
    SymEvalInternal(&'static str),
    #[error("CLIF error: {0}")]
    Clif(String),
    #[error("Z3 invocation error: {0}")]
    SolverIo(String),
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum SmtOutcome {
    /// Z3 proved `unsat` on `(not equiv)`: 100% mathematically equivalent across all 64-bit inputs.
    ProvenEquivalent,
    /// Z3 found a counterexample (`sat`).
    Disproven { model: String },
    /// Solver returned `unknown` or timed out.
    Unknown { detail: String },
}

impl SmtOutcome {
    /// Whether Z3 discharged the query as `unsat` (equivalence proven).
    pub fn is_proven(&self) -> bool {
        matches!(self, Self::ProvenEquivalent)
    }

    /// Canonical SMT-LIB2 solver status label (`"unsat"`, `"sat"`, or `"unknown"`).
    pub fn status_str(&self) -> &'static str {
        match self {
            Self::ProvenEquivalent => "unsat",
            Self::Disproven { .. } => "sat",
            Self::Unknown { .. } => "unknown",
        }
    }
}

#[derive(Clone, Debug)]
enum SymVal {
    /// An SMT-LIB2 `(_ BitVec 64)` term.
    Bv64(String),
    /// An SMT-LIB2 `Bool` term.
    Bool(String),
    /// A 128-bit SIMD vector represented as two 64-bit bitvector terms `(lo, hi)`.
    Vec2(String, String),
    /// Structural pair of symbolic values.
    Pair(Box<SymVal>, Box<SymVal>),
    /// Structural Option represented as `(is_some: Bool, payload: SymVal)`.
    Opt {
        is_some: String,
        payload: Box<SymVal>,
    },
    /// A lambda closure captured during symbolic beta-normalization.
    Closure { env: Rc<Vec<SymVal>>, body: Expr },
    /// An uninterpreted first-order function symbol (for `Int -> Int` / `Int -> Bool` args).
    UninterpFn { name: String, ret_is_bool: bool },
    /// Conditional over function values (`if cond then f1 else f2`).
    IteFn {
        cond: String,
        then_fn: Box<SymVal>,
        else_fn: Box<SymVal>,
    },
}

/// Result of symbolic evaluation: the value plus an optional `trapped: Bool` SMT term
/// (always `"false"` when `trap_overflow == false`).
#[derive(Clone, Debug)]
struct SymEvalRes {
    val: SymVal,
    trapped: String,
}

struct SmtCtx {
    trap_overflow: bool,
    next_id: usize,
    defs: String,
    budget: usize,
    bv_cache: HashMap<String, String>,
    bool_cache: HashMap<String, String>,
}

impl SmtCtx {
    fn new(trap_overflow: bool, budget: usize) -> Self {
        Self {
            trap_overflow,
            next_id: 0,
            defs: String::new(),
            budget,
            bv_cache: HashMap::new(),
            bool_cache: HashMap::new(),
        }
    }

    fn bind_bv64(&mut self, expr: String) -> String {
        if let Some(existing) = self.bv_cache.get(&expr) {
            return existing.clone();
        }
        let name = format!("t_{}", self.next_id);
        self.next_id += 1;
        self.defs
            .push_str(&format!("(define-fun {name} () (_ BitVec 64) {expr})\n"));
        self.bv_cache.insert(expr, name.clone());
        name
    }

    fn bind_bool(&mut self, expr: String) -> String {
        if expr == "false" || expr == "true" {
            return expr;
        }
        if let Some(existing) = self.bool_cache.get(&expr) {
            return existing.clone();
        }
        let name = format!("b_{}", self.next_id);
        self.next_id += 1;
        self.defs
            .push_str(&format!("(define-fun {name} () Bool {expr})\n"));
        self.bool_cache.insert(expr, name.clone());
        name
    }

    fn or_bool(&mut self, a: &str, b: &str) -> String {
        if a == "false" {
            return b.to_string();
        }
        if b == "false" {
            return a.to_string();
        }
        if a == "true" || b == "true" {
            return "true".to_string();
        }
        if a == b {
            return a.to_string();
        }
        let (x, y) = if a <= b { (a, b) } else { (b, a) };
        self.bind_bool(format!("(or {x} {y})"))
    }

    fn ite_bool(&mut self, c: &str, t: &str, e: &str) -> String {
        if t == e {
            return t.to_string();
        }
        if c == "true" {
            return t.to_string();
        }
        if c == "false" {
            return e.to_string();
        }
        self.bind_bool(format!("(ite {c} {t} {e})"))
    }

    fn sym_ite(&mut self, cond: &str, t: SymVal, e: SymVal) -> Result<SymVal, SmtError> {
        match (t, e) {
            (SymVal::Bv64(a), SymVal::Bv64(b)) => {
                if a == b {
                    Ok(SymVal::Bv64(a))
                } else {
                    Ok(SymVal::Bv64(self.bind_bv64(format!("(ite {cond} {a} {b})"))))
                }
            }
            (SymVal::Bool(a), SymVal::Bool(b)) => Ok(SymVal::Bool(self.ite_bool(cond, &a, &b))),
            (SymVal::Vec2(a0, a1), SymVal::Vec2(b0, b1)) => {
                let r0 = if a0 == b0 {
                    a0
                } else {
                    self.bind_bv64(format!("(ite {cond} {a0} {b0})"))
                };
                let r1 = if a1 == b1 {
                    a1
                } else {
                    self.bind_bv64(format!("(ite {cond} {a1} {b1})"))
                };
                Ok(SymVal::Vec2(r0, r1))
            }
            (SymVal::Pair(a0, a1), SymVal::Pair(b0, b1)) => {
                let p0 = self.sym_ite(cond, *a0, *b0)?;
                let p1 = self.sym_ite(cond, *a1, *b1)?;
                Ok(SymVal::Pair(Box::new(p0), Box::new(p1)))
            }
            (
                SymVal::Opt {
                    is_some: s1,
                    payload: p1,
                },
                SymVal::Opt {
                    is_some: s2,
                    payload: p2,
                },
            ) => {
                let is_some = self.ite_bool(cond, &s1, &s2);
                let payload = self.sym_ite(cond, *p1, *p2)?;
                Ok(SymVal::Opt {
                    is_some,
                    payload: Box::new(payload),
                })
            }
            (tf, ef) => Ok(SymVal::IteFn {
                cond: cond.to_string(),
                then_fn: Box::new(tf),
                else_fn: Box::new(ef),
            }),
        }
    }

    fn apply(&mut self, func: SymVal, arg: SymVal) -> Result<SymEvalRes, SmtError> {
        if self.budget == 0 {
            return Err(SmtError::SymEvalBudgetExceeded);
        }
        self.budget -= 1;

        match func {
            SymVal::Closure { env, body } => {
                let mut next_env = (*env).clone();
                next_env.push(arg);
                self.eval(&body, &Rc::new(next_env))
            }
            SymVal::UninterpFn { name, ret_is_bool } => {
                let arg_term = match arg {
                    SymVal::Bv64(s) | SymVal::Bool(s) => s,
                    _ => {
                        return Err(SmtError::SymEvalInternal(
                            "non-ground arg to uninterpreted fn",
                        ))
                    }
                };
                let call = format!("({name} {arg_term})");
                let val = if ret_is_bool {
                    SymVal::Bool(self.bind_bool(call))
                } else {
                    SymVal::Bv64(self.bind_bv64(call))
                };
                Ok(SymEvalRes {
                    val,
                    trapped: "false".to_string(),
                })
            }
            SymVal::IteFn {
                cond,
                then_fn,
                else_fn,
            } => {
                let tv = self.apply(*then_fn, arg.clone())?;
                let ev = self.apply(*else_fn, arg)?;
                let val = self.sym_ite(&cond, tv.val, ev.val)?;
                let trapped = self.ite_bool(&cond, &tv.trapped, &ev.trapped);
                Ok(SymEvalRes { val, trapped })
            }
            _ => Err(SmtError::SymEvalInternal("applied non-function")),
        }
    }

    fn bv64_add(&mut self, a: &str, b: &str) -> (String, String) {
        let res = self.bind_bv64(format!("(bvadd {a} {b})"));
        let trap = if self.trap_overflow {
            self.bind_bool(format!("(ovf_add {a} {b})"))
        } else {
            "false".to_string()
        };
        (res, trap)
    }

    fn bv64_sub(&mut self, a: &str, b: &str) -> (String, String) {
        let res = self.bind_bv64(format!("(bvsub {a} {b})"));
        let trap = if self.trap_overflow {
            self.bind_bool(format!("(ovf_sub {a} {b})"))
        } else {
            "false".to_string()
        };
        (res, trap)
    }

    fn bv64_mul(&mut self, a: &str, b: &str) -> (String, String) {
        let res = self.bind_bv64(format!("(bvmul {a} {b})"));
        let trap = if self.trap_overflow {
            self.bind_bool(format!("(ovf_mul {a} {b})"))
        } else {
            "false".to_string()
        };
        (res, trap)
    }

    fn bv64_neg(&mut self, a: &str) -> (String, String) {
        let res = self.bind_bv64(format!("(bvneg {a})"));
        let trap = if self.trap_overflow {
            self.bind_bool(format!("(= {a} #x8000000000000000)"))
        } else {
            "false".to_string()
        };
        (res, trap)
    }

    fn eval(&mut self, expr: &Expr, env: &Rc<Vec<SymVal>>) -> Result<SymEvalRes, SmtError> {
        if self.budget == 0 {
            return Err(SmtError::SymEvalBudgetExceeded);
        }
        self.budget -= 1;

        match expr {
            Expr::Var(idx) => {
                let i = *idx as usize;
                if i < env.len() {
                    Ok(SymEvalRes {
                        val: env[env.len() - 1 - i].clone(),
                        trapped: "false".to_string(),
                    })
                } else {
                    Err(SmtError::SymEvalInternal("unbound var"))
                }
            }
            Expr::Int(n) => Ok(SymEvalRes {
                val: SymVal::Bv64(bv64_lit(*n)),
                trapped: "false".to_string(),
            }),
            Expr::Bool(b) => Ok(SymEvalRes {
                val: SymVal::Bool(if *b { "true" } else { "false" }.to_string()),
                trapped: "false".to_string(),
            }),
            Expr::Lam(_, body) => Ok(SymEvalRes {
                val: SymVal::Closure {
                    env: Rc::clone(env),
                    body: (**body).clone(),
                },
                trapped: "false".to_string(),
            }),
            Expr::App(f, a) => {
                let fr = self.eval(f, env)?;
                let ar = self.eval(a, env)?;
                let app_r = self.apply(fr.val, ar.val)?;
                let t1 = self.or_bool(&fr.trapped, &ar.trapped);
                let trapped = self.or_bool(&t1, &app_r.trapped);
                Ok(SymEvalRes {
                    val: app_r.val,
                    trapped,
                })
            }
            Expr::Add(a, b) => {
                let ra = self.eval(a, env)?;
                let rb = self.eval(b, env)?;
                let (SymVal::Bv64(sa), SymVal::Bv64(sb)) = (ra.val, rb.val) else {
                    return Err(SmtError::SymEvalInternal("expected Bv64"));
                };
                let (sa, sb) = if sa <= sb { (sa, sb) } else { (sb, sa) };
                let (v, op_trap) = self.bv64_add(&sa, &sb);
                let t1 = self.or_bool(&ra.trapped, &rb.trapped);
                let trapped = self.or_bool(&t1, &op_trap);
                Ok(SymEvalRes {
                    val: SymVal::Bv64(v),
                    trapped,
                })
            }
            Expr::Sub(a, b) => {
                let ra = self.eval(a, env)?;
                let rb = self.eval(b, env)?;
                let (SymVal::Bv64(sa), SymVal::Bv64(sb)) = (ra.val, rb.val) else {
                    return Err(SmtError::SymEvalInternal("expected Bv64"));
                };
                let (v, op_trap) = self.bv64_sub(&sa, &sb);
                let t1 = self.or_bool(&ra.trapped, &rb.trapped);
                let trapped = self.or_bool(&t1, &op_trap);
                Ok(SymEvalRes {
                    val: SymVal::Bv64(v),
                    trapped,
                })
            }
            Expr::Mul(a, b) => {
                let ra = self.eval(a, env)?;
                let rb = self.eval(b, env)?;
                let (SymVal::Bv64(sa), SymVal::Bv64(sb)) = (ra.val, rb.val) else {
                    return Err(SmtError::SymEvalInternal("expected Bv64"));
                };
                let (sa, sb) = if sa <= sb { (sa, sb) } else { (sb, sa) };
                let (v, op_trap) = self.bv64_mul(&sa, &sb);
                let t1 = self.or_bool(&ra.trapped, &rb.trapped);
                let trapped = self.or_bool(&t1, &op_trap);
                Ok(SymEvalRes {
                    val: SymVal::Bv64(v),
                    trapped,
                })
            }
            Expr::Div(a, b) | Expr::Rem(a, b) => {
                let ra = self.eval(a, env)?;
                let rb = self.eval(b, env)?;
                let (SymVal::Bv64(sa), SymVal::Bv64(sb)) = (ra.val, rb.val) else {
                    return Err(SmtError::SymEvalInternal("expected Bv64"));
                };
                let div_trap = self.bind_bool(format!(
                    "(or (= {sb} #x0000000000000000) (and (= {sa} #x8000000000000000) (= {sb} #xffffffffffffffff)))"
                ));
                let op = if matches!(expr, Expr::Div(_, _)) {
                    "bvsdiv"
                } else {
                    "bvsrem"
                };
                let v = self.bind_bv64(format!(
                    "(ite {div_trap} #x0000000000000000 ({op} {sa} {sb}))"
                ));
                let op_trap = if self.trap_overflow {
                    div_trap
                } else {
                    "false".to_string()
                };
                let t1 = self.or_bool(&ra.trapped, &rb.trapped);
                let trapped = self.or_bool(&t1, &op_trap);
                Ok(SymEvalRes {
                    val: SymVal::Bv64(v),
                    trapped,
                })
            }
            Expr::Neg(a) => {
                let ra = self.eval(a, env)?;
                let SymVal::Bv64(sa) = ra.val else {
                    return Err(SmtError::SymEvalInternal("expected Bv64"));
                };
                let (v, op_trap) = self.bv64_neg(&sa);
                let trapped = self.or_bool(&ra.trapped, &op_trap);
                Ok(SymEvalRes {
                    val: SymVal::Bv64(v),
                    trapped,
                })
            }
            Expr::Abs(a) => {
                let ra = self.eval(a, env)?;
                let SymVal::Bv64(sa) = ra.val else {
                    return Err(SmtError::SymEvalInternal("expected Bv64"));
                };
                let v = self.bind_bv64(format!(
                    "(ite (bvslt {sa} #x0000000000000000) (bvneg {sa}) {sa})"
                ));
                let op_trap = if self.trap_overflow {
                    self.bind_bool(format!("(= {sa} #x8000000000000000)"))
                } else {
                    "false".to_string()
                };
                let trapped = self.or_bool(&ra.trapped, &op_trap);
                Ok(SymEvalRes {
                    val: SymVal::Bv64(v),
                    trapped,
                })
            }
            Expr::BitAnd(a, b) | Expr::BitOr(a, b) | Expr::BitXor(a, b) => {
                let ra = self.eval(a, env)?;
                let rb = self.eval(b, env)?;
                let (SymVal::Bv64(sa), SymVal::Bv64(sb)) = (ra.val, rb.val) else {
                    return Err(SmtError::SymEvalInternal("expected Bv64"));
                };
                let (sa, sb) = if sa <= sb { (sa, sb) } else { (sb, sa) };
                let op = match expr {
                    Expr::BitAnd(_, _) => "bvand",
                    Expr::BitOr(_, _) => "bvor",
                    _ => "bvxor",
                };
                let v = self.bind_bv64(format!("({op} {sa} {sb})"));
                let trapped = self.or_bool(&ra.trapped, &rb.trapped);
                Ok(SymEvalRes {
                    val: SymVal::Bv64(v),
                    trapped,
                })
            }
            Expr::Shl(a, b) | Expr::Shr(a, b) => {
                let ra = self.eval(a, env)?;
                let rb = self.eval(b, env)?;
                let (SymVal::Bv64(sa), SymVal::Bv64(sb)) = (ra.val, rb.val) else {
                    return Err(SmtError::SymEvalInternal("expected Bv64"));
                };
                let op = if matches!(expr, Expr::Shl(_, _)) {
                    "bvshl"
                } else {
                    "bvashr"
                };
                let v = self.bind_bv64(format!("({op} {sa} (bvand {sb} #x000000000000003f))"));
                let trapped = self.or_bool(&ra.trapped, &rb.trapped);
                Ok(SymEvalRes {
                    val: SymVal::Bv64(v),
                    trapped,
                })
            }
            Expr::Min(a, b) | Expr::Max(a, b) => {
                let ra = self.eval(a, env)?;
                let rb = self.eval(b, env)?;
                let (SymVal::Bv64(sa), SymVal::Bv64(sb)) = (ra.val, rb.val) else {
                    return Err(SmtError::SymEvalInternal("expected Bv64"));
                };
                let (sa, sb) = if sa <= sb { (sa, sb) } else { (sb, sa) };
                let cmp = if matches!(expr, Expr::Min(_, _)) {
                    "bvsle"
                } else {
                    "bvsge"
                };
                let v = self.bind_bv64(format!("(ite ({cmp} {sa} {sb}) {sa} {sb})"));
                let trapped = self.or_bool(&ra.trapped, &rb.trapped);
                Ok(SymEvalRes {
                    val: SymVal::Bv64(v),
                    trapped,
                })
            }
            Expr::Eq(a, b) | Expr::Ne(a, b) | Expr::Lt(a, b) | Expr::Le(a, b) => {
                let ra = self.eval(a, env)?;
                let rb = self.eval(b, env)?;
                let (SymVal::Bv64(sa), SymVal::Bv64(sb)) = (ra.val, rb.val) else {
                    return Err(SmtError::SymEvalInternal("expected Bv64"));
                };
                let expr_str = match expr {
                    Expr::Eq(_, _) => {
                        let (x, y) = if sa <= sb { (&sa, &sb) } else { (&sb, &sa) };
                        format!("(= {x} {y})")
                    }
                    Expr::Ne(_, _) => {
                        let (x, y) = if sa <= sb { (&sa, &sb) } else { (&sb, &sa) };
                        format!("(not (= {x} {y}))")
                    }
                    Expr::Lt(_, _) => format!("(bvslt {sa} {sb})"),
                    _ => format!("(bvsle {sa} {sb})"),
                };
                let v = self.bind_bool(expr_str);
                let trapped = self.or_bool(&ra.trapped, &rb.trapped);
                Ok(SymEvalRes {
                    val: SymVal::Bool(v),
                    trapped,
                })
            }
            Expr::Not(a) => {
                let ra = self.eval(a, env)?;
                let SymVal::Bool(sa) = ra.val else {
                    return Err(SmtError::SymEvalInternal("expected Bool"));
                };
                let v = self.bind_bool(format!("(not {sa})"));
                Ok(SymEvalRes {
                    val: SymVal::Bool(v),
                    trapped: ra.trapped,
                })
            }
            Expr::If(c, t, e) => {
                let rc = self.eval(c, env)?;
                let SymVal::Bool(sc) = rc.val else {
                    return Err(SmtError::SymEvalInternal("expected Bool condition"));
                };
                let rt = self.eval(t, env)?;
                let re = self.eval(e, env)?;
                let val = self.sym_ite(&sc, rt.val, re.val)?;
                let branch_trap = self.ite_bool(&sc, &rt.trapped, &re.trapped);
                let trapped = self.or_bool(&rc.trapped, &branch_trap);
                Ok(SymEvalRes { val, trapped })
            }
            Expr::Pair(a, b) => {
                let ra = self.eval(a, env)?;
                let rb = self.eval(b, env)?;
                let trapped = self.or_bool(&ra.trapped, &rb.trapped);
                Ok(SymEvalRes {
                    val: SymVal::Pair(Box::new(ra.val), Box::new(rb.val)),
                    trapped,
                })
            }
            Expr::Fst(p) => {
                let rp = self.eval(p, env)?;
                let SymVal::Pair(a, _) = rp.val else {
                    return Err(SmtError::SymEvalInternal("expected Pair"));
                };
                Ok(SymEvalRes {
                    val: *a,
                    trapped: rp.trapped,
                })
            }
            Expr::Snd(p) => {
                let rp = self.eval(p, env)?;
                let SymVal::Pair(_, b) = rp.val else {
                    return Err(SmtError::SymEvalInternal("expected Pair"));
                };
                Ok(SymEvalRes {
                    val: *b,
                    trapped: rp.trapped,
                })
            }
            Expr::None(inner_ty) => Ok(SymEvalRes {
                val: SymVal::Opt {
                    is_some: "false".to_string(),
                    payload: Box::new(default_sym_val(inner_ty)?),
                },
                trapped: "false".to_string(),
            }),
            Expr::Some(x) => {
                let rx = self.eval(x, env)?;
                Ok(SymEvalRes {
                    val: SymVal::Opt {
                        is_some: "true".to_string(),
                        payload: Box::new(rx.val),
                    },
                    trapped: rx.trapped,
                })
            }
            Expr::MatchOpt(opt, on_none, some_fn) => {
                let ro = self.eval(opt, env)?;
                let SymVal::Opt { is_some, payload } = ro.val else {
                    return Err(SmtError::SymEvalInternal("expected Option"));
                };
                let rn = self.eval(on_none, env)?;
                let rf = self.eval(some_fn, env)?;
                let rs = self.apply(rf.val, *payload)?;
                let some_trap = self.or_bool(&rf.trapped, &rs.trapped);
                let val = self.sym_ite(&is_some, rs.val, rn.val)?;
                let branch_trap = self.ite_bool(&is_some, &some_trap, &rn.trapped);
                let trapped = self.or_bool(&ro.trapped, &branch_trap);
                Ok(SymEvalRes { val, trapped })
            }
            Expr::VPack(a, b) => {
                let ra = self.eval(a, env)?;
                let rb = self.eval(b, env)?;
                let (SymVal::Bv64(sa), SymVal::Bv64(sb)) = (ra.val, rb.val) else {
                    return Err(SmtError::SymEvalInternal("expected Bv64"));
                };
                let trapped = self.or_bool(&ra.trapped, &rb.trapped);
                Ok(SymEvalRes {
                    val: SymVal::Vec2(sa, sb),
                    trapped,
                })
            }
            Expr::VSplat(a) => {
                let ra = self.eval(a, env)?;
                let SymVal::Bv64(sa) = ra.val else {
                    return Err(SmtError::SymEvalInternal("expected Bv64"));
                };
                Ok(SymEvalRes {
                    val: SymVal::Vec2(sa.clone(), sa),
                    trapped: ra.trapped,
                })
            }
            Expr::VAdd(a, b) | Expr::VSub(a, b) | Expr::VMul(a, b) => {
                let ra = self.eval(a, env)?;
                let rb = self.eval(b, env)?;
                let (SymVal::Vec2(a0, a1), SymVal::Vec2(b0, b1)) = (ra.val, rb.val) else {
                    return Err(SmtError::SymEvalInternal("expected Vec2"));
                };
                let ((r0, tr0), (r1, tr1)) = match expr {
                    Expr::VAdd(_, _) => (self.bv64_add(&a0, &b0), self.bv64_add(&a1, &b1)),
                    Expr::VSub(_, _) => (self.bv64_sub(&a0, &b0), self.bv64_sub(&a1, &b1)),
                    _ => (self.bv64_mul(&a0, &b0), self.bv64_mul(&a1, &b1)),
                };
                let t_in = self.or_bool(&ra.trapped, &rb.trapped);
                let t_op = self.or_bool(&tr0, &tr1);
                let trapped = self.or_bool(&t_in, &t_op);
                Ok(SymEvalRes {
                    val: SymVal::Vec2(r0, r1),
                    trapped,
                })
            }
            Expr::VMin(a, b) | Expr::VMax(a, b) => {
                let ra = self.eval(a, env)?;
                let rb = self.eval(b, env)?;
                let (SymVal::Vec2(a0, a1), SymVal::Vec2(b0, b1)) = (ra.val, rb.val) else {
                    return Err(SmtError::SymEvalInternal("expected Vec2"));
                };
                let cmp = if matches!(expr, Expr::VMin(_, _)) {
                    "bvsle"
                } else {
                    "bvsge"
                };
                let r0 = self.bind_bv64(format!("(ite ({cmp} {a0} {b0}) {a0} {b0})"));
                let r1 = self.bind_bv64(format!("(ite ({cmp} {a1} {b1}) {a1} {b1})"));
                let trapped = self.or_bool(&ra.trapped, &rb.trapped);
                Ok(SymEvalRes {
                    val: SymVal::Vec2(r0, r1),
                    trapped,
                })
            }
            Expr::VExt0(v) => {
                let rv = self.eval(v, env)?;
                let SymVal::Vec2(a0, _) = rv.val else {
                    return Err(SmtError::SymEvalInternal("expected Vec2"));
                };
                Ok(SymEvalRes {
                    val: SymVal::Bv64(a0),
                    trapped: rv.trapped,
                })
            }
            Expr::VExt1(v) => {
                let rv = self.eval(v, env)?;
                let SymVal::Vec2(_, a1) = rv.val else {
                    return Err(SmtError::SymEvalInternal("expected Vec2"));
                };
                Ok(SymEvalRes {
                    val: SymVal::Bv64(a1),
                    trapped: rv.trapped,
                })
            }
        }
    }
}

fn bv64_lit(n: i64) -> String {
    format!("#x{:016x}", n as u64)
}

fn default_sym_val(ty: &Type) -> Result<SymVal, SmtError> {
    match ty {
        Type::Int => Ok(SymVal::Bv64("#x0000000000000000".to_string())),
        Type::Bool => Ok(SymVal::Bool("false".to_string())),
        Type::Vec2 => Ok(SymVal::Vec2(
            "#x0000000000000000".to_string(),
            "#x0000000000000000".to_string(),
        )),
        Type::Pair(a, b) => Ok(SymVal::Pair(
            Box::new(default_sym_val(a)?),
            Box::new(default_sym_val(b)?),
        )),
        Type::Option(t) => Ok(SymVal::Opt {
            is_some: "false".to_string(),
            payload: Box::new(default_sym_val(t)?),
        }),
        Type::Arrow(a, b) => Ok(SymVal::Closure {
            env: Rc::new(Vec::new()),
            body: default_expr_for_type(b, a),
        }),
    }
}

fn default_expr_for_type(ret: &Type, _arg: &Type) -> Expr {
    match ret {
        Type::Int => Expr::Int(0),
        Type::Bool => Expr::Bool(false),
        Type::Vec2 => Expr::vsplat(Expr::Int(0)),
        Type::Pair(a, b) => Expr::pair(
            default_expr_for_type(a, _arg),
            default_expr_for_type(b, _arg),
        ),
        Type::Option(t) => Expr::none((**t).clone()),
        Type::Arrow(a, b) => Expr::lam((**a).clone(), default_expr_for_type(b, a)),
    }
}

fn scalar_smt_sort(ty: &Type) -> Option<&'static str> {
    match ty {
        Type::Int => Some("(_ BitVec 64)"),
        Type::Bool => Some("Bool"),
        _ => None,
    }
}

fn declare_arg(
    prefix: &str,
    ty: &Type,
    decls: &mut String,
    has_uf: &mut bool,
    full_ty: &Type,
) -> Result<SymVal, SmtError> {
    match ty {
        Type::Int => {
            decls.push_str(&format!("(declare-const {prefix} (_ BitVec 64))\n"));
            Ok(SymVal::Bv64(prefix.to_string()))
        }
        Type::Bool => {
            decls.push_str(&format!("(declare-const {prefix} Bool)\n"));
            Ok(SymVal::Bool(prefix.to_string()))
        }
        Type::Vec2 => {
            let lo = format!("{prefix}_0");
            let hi = format!("{prefix}_1");
            decls.push_str(&format!("(declare-const {lo} (_ BitVec 64))\n"));
            decls.push_str(&format!("(declare-const {hi} (_ BitVec 64))\n"));
            Ok(SymVal::Vec2(lo, hi))
        }
        Type::Pair(a, b) => {
            let va = declare_arg(&format!("{prefix}_fst"), a, decls, has_uf, full_ty)?;
            let vb = declare_arg(&format!("{prefix}_snd"), b, decls, has_uf, full_ty)?;
            Ok(SymVal::Pair(Box::new(va), Box::new(vb)))
        }
        Type::Option(inner) => {
            let tag = format!("{prefix}_is_some");
            decls.push_str(&format!("(declare-const {tag} Bool)\n"));
            let payload = declare_arg(&format!("{prefix}_val"), inner, decls, has_uf, full_ty)?;
            Ok(SymVal::Opt {
                is_some: tag,
                payload: Box::new(payload),
            })
        }
        Type::Arrow(a, b) => {
            let (Some(sa), Some(sb)) = (scalar_smt_sort(a), scalar_smt_sort(b)) else {
                return Err(SmtError::UnsupportedSignature(full_ty.clone()));
            };
            *has_uf = true;
            decls.push_str(&format!("(declare-fun {prefix} ({sa}) {sb})\n"));
            Ok(SymVal::UninterpFn {
                name: prefix.to_string(),
                ret_is_bool: matches!(b.as_ref(), Type::Bool),
            })
        }
    }
}

fn sym_eq(lhs: &SymVal, rhs: &SymVal) -> Result<String, SmtError> {
    match (lhs, rhs) {
        (SymVal::Bv64(l), SymVal::Bv64(r)) | (SymVal::Bool(l), SymVal::Bool(r)) => {
            Ok(format!("(= {l} {r})"))
        }
        (SymVal::Vec2(l0, l1), SymVal::Vec2(r0, r1)) => {
            Ok(format!("(and (= {l0} {r0}) (= {l1} {r1}))"))
        }
        (SymVal::Pair(l0, l1), SymVal::Pair(r0, r1)) => {
            let e0 = sym_eq(l0, r0)?;
            let e1 = sym_eq(l1, r1)?;
            Ok(format!("(and {e0} {e1})"))
        }
        (
            SymVal::Opt {
                is_some: ls,
                payload: lp,
            },
            SymVal::Opt {
                is_some: rs,
                payload: rp,
            },
        ) => {
            let ep = sym_eq(lp, rp)?;
            Ok(format!("(and (= {ls} {rs}) (=> {ls} {ep}))"))
        }
        _ => Err(SmtError::SymEvalInternal("mismatched symbolic result sorts")),
    }
}

fn can_emit_ret(ty: &Type) -> bool {
    match ty {
        Type::Int | Type::Bool | Type::Vec2 => true,
        Type::Pair(a, b) => can_emit_ret(a) && can_emit_ret(b),
        Type::Option(t) => can_emit_ret(t),
        Type::Arrow(_, _) => false,
    }
}

const OVERFLOW_HELPERS_SMT2: &str = "\
(define-fun ovf_add ((a (_ BitVec 64)) (b (_ BitVec 64))) Bool
  (let ((s (bvadd ((_ sign_extend 1) a) ((_ sign_extend 1) b))))
    (not (= ((_ extract 64 64) s) ((_ extract 63 63) s)))))
(define-fun ovf_sub ((a (_ BitVec 64)) (b (_ BitVec 64))) Bool
  (let ((s (bvsub ((_ sign_extend 1) a) ((_ sign_extend 1) b))))
    (not (= ((_ extract 64 64) s) ((_ extract 63 63) s)))))
(define-fun ovf_mul ((a (_ BitVec 64)) (b (_ BitVec 64))) Bool
  (let ((p (bvmul ((_ sign_extend 64) a) ((_ sign_extend 64) b))))
    (not (= p ((_ sign_extend 64) ((_ extract 63 0) p))))))
";

/// Emit a complete 64-bit `QF_BV` / `QF_UFBV` SMT-LIB2 equivalence query with optional
/// signed 64-bit integer range preconditions (`param_bounds[i] = Some((lo, hi))`).
///
/// When `trap_overflow` is `true`, signed overflow on `Add`/`Sub`/`Mul`/`Neg`/`Abs` and
/// division/remainder by zero or `INT64_MIN / -1` on `Div`/`Rem` are modeled as trapping
/// (matching Milo's runtime semantics): `orig` and `cand` are equivalent iff they trap on
/// the exact same in-range inputs AND produce identical outputs on all non-trapping in-range inputs.
pub fn emit_equiv_smt2_with_bounds(
    orig: &Expr,
    cand: &Expr,
    trap_overflow: bool,
    param_bounds: Option<&[Option<(i64, i64)>]>,
) -> Result<String, SmtError> {
    let ty_orig = check_closed(orig)?;
    let ty_cand = check_closed(cand)?;
    if ty_orig != ty_cand {
        return Err(SmtError::TypeMismatch {
            orig: ty_orig,
            cand: ty_cand,
        });
    }

    let (arg_tys, ret_ty) = ty_orig.split_arrows();
    if !can_emit_ret(&ret_ty) {
        return Err(SmtError::UnsupportedSignature(ty_orig));
    }

    let mut has_uf = false;
    let mut decls = String::new();
    let mut sym_args = Vec::with_capacity(arg_tys.len());
    for (i, arg_ty) in arg_tys.iter().enumerate() {
        let val = declare_arg(&format!("arg_{i}"), arg_ty, &mut decls, &mut has_uf, &ty_orig)?;
        sym_args.push(val);
    }

    let mut ctx = SmtCtx::new(trap_overflow, 60_000);
    let empty = Rc::new(Vec::new());
    let mut lhs = ctx.eval(orig, &empty)?;
    let mut rhs = ctx.eval(cand, &empty)?;
    for arg in &sym_args {
        let next_l = ctx.apply(lhs.val, arg.clone())?;
        lhs.trapped = ctx.or_bool(&lhs.trapped, &next_l.trapped);
        lhs.val = next_l.val;

        let next_r = ctx.apply(rhs.val, arg.clone())?;
        rhs.trapped = ctx.or_bool(&rhs.trapped, &next_r.trapped);
        rhs.val = next_r.val;
    }

    let val_eq = sym_eq(&lhs.val, &rhs.val)?;

    let mut script = String::new();
    script.push_str(if has_uf {
        "(set-logic QF_UFBV)\n"
    } else {
        "(set-logic QF_BV)\n"
    });
    if trap_overflow {
        script.push_str(OVERFLOW_HELPERS_SMT2);
    }
    script.push_str(&decls);
    if let Some(bounds) = param_bounds {
        for (i, bound) in bounds.iter().enumerate() {
            if let (Some((lo, hi)), Some(SymVal::Bv64(name))) = (bound, sym_args.get(i)) {
                script.push_str(&format!(
                    "(assert (and (bvsge {name} {}) (bvsle {name} {})))\n",
                    bv64_lit(*lo),
                    bv64_lit(*hi),
                ));
            }
        }
    }
    script.push_str(&ctx.defs);

    if trap_overflow {
        let lt = &lhs.trapped;
        let rt = &rhs.trapped;
        script.push_str(&format!(
            "(declare-const __orig_trapped Bool)\n(assert (= __orig_trapped {lt}))\n"
        ));
        script.push_str(&format!(
            "(declare-const __cand_trapped Bool)\n(assert (= __cand_trapped {rt}))\n"
        ));
        script.push_str(&format!(
            "(assert (not (and (= {lt} {rt}) (=> (not {lt}) {val_eq}))))\n"
        ));
    } else {
        script.push_str("(declare-const __orig_trapped Bool)\n(assert (= __orig_trapped false))\n");
        script.push_str("(declare-const __cand_trapped Bool)\n(assert (= __cand_trapped false))\n");
        script.push_str(&format!("(assert (not {val_eq}))\n"));
    }
    match (&lhs.val, &rhs.val) {
        (SymVal::Bv64(lv), SymVal::Bv64(rv)) => {
            script.push_str(&format!(
                "(declare-const __orig_val (_ BitVec 64))\n(assert (= __orig_val {lv}))\n"
            ));
            script.push_str(&format!(
                "(declare-const __cand_val (_ BitVec 64))\n(assert (= __cand_val {rv}))\n"
            ));
        }
        (SymVal::Bool(lv), SymVal::Bool(rv)) => {
            script.push_str(&format!(
                "(declare-const __orig_val Bool)\n(assert (= __orig_val {lv}))\n"
            ));
            script.push_str(&format!(
                "(declare-const __cand_val Bool)\n(assert (= __cand_val {rv}))\n"
            ));
        }
        _ => {}
    }
    script.push_str("(check-sat)\n");
    Ok(script)
}

/// Emit a complete 64-bit `QF_BV` / `QF_UFBV` SMT-LIB2 equivalence query.
pub fn emit_equiv_smt2_with_opts(
    orig: &Expr,
    cand: &Expr,
    trap_overflow: bool,
) -> Result<String, SmtError> {
    emit_equiv_smt2_with_bounds(orig, cand, trap_overflow, None)
}

/// Emit a 64-bit wrapping `QF_UFBV` equivalence query.
pub fn emit_equiv_smt2(orig: &Expr, cand: &Expr) -> Result<String, SmtError> {
    emit_equiv_smt2_with_bounds(orig, cand, false, None)
}

/// Run an external Z3 binary on the generated 64-bit `QF_UFBV` query with optional range preconditions.
pub fn check_equiv_z3_with_bounds(
    orig: &Expr,
    cand: &Expr,
    z3_bin: &str,
    timeout_ms: u32,
    trap_overflow: bool,
    param_bounds: Option<&[Option<(i64, i64)>]>,
) -> Result<SmtOutcome, SmtError> {
    let smt2 = emit_equiv_smt2_with_bounds(orig, cand, trap_overflow, param_bounds)?;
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

/// Run an external Z3 binary on the generated 64-bit `QF_UFBV` query with configurable overflow semantics.
pub fn check_equiv_z3_with_opts(
    orig: &Expr,
    cand: &Expr,
    z3_bin: &str,
    timeout_ms: u32,
    trap_overflow: bool,
) -> Result<SmtOutcome, SmtError> {
    check_equiv_z3_with_bounds(orig, cand, z3_bin, timeout_ms, trap_overflow, None)
}

/// Run an external Z3 binary on the 64-bit wrapping `QF_UFBV` query.
pub fn check_equiv_z3(
    orig: &Expr,
    cand: &Expr,
    z3_bin: &str,
    timeout_ms: u32,
) -> Result<SmtOutcome, SmtError> {
    check_equiv_z3_with_opts(orig, cand, z3_bin, timeout_ms, false)
}
