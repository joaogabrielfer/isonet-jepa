//! Phase 0 / v5 Formal Verification Engine:
//! - **V5-1 (`QF_ABV`):** Symbolic 64-bit arrays (`Load`, `Store`, `CheckedLoad`, `CheckedStore`)
//!   with extensional memory equality and trapping overflow/bounds-check semantics.
//! - **Guarded / Speculative Equivalence:** Proves `P(inputs) => (orig == cand)` so the compiler
//!   can emit a single fast runtime guard outside a hot loop (`NoAlias`, `InBounds`, `UniqueRef`).
//! - **V5-2 (Unbounded Loop Bisimulation / Induction):** Proves two unbounded loops equivalent for
//!   ALL trip counts via three fast loop-free Z3 obligations (`Base`, `Step`, `Exit`).

use crate::smt::{SmtError, SmtOutcome};
use serde::{Deserialize, Serialize};
use std::io::Write;
use std::process::{Command, Stdio};

const V5_OVERFLOW_HELPERS_SMT2: &str = "\
(define-fun ovf_add ((a (_ BitVec 64)) (b (_ BitVec 64))) Bool
  (let ((s (bvadd a b)))
    (or (and (bvslt a #x0000000000000000) (bvslt b #x0000000000000000) (bvsge s #x0000000000000000))
        (and (bvsge a #x0000000000000000) (bvsge b #x0000000000000000) (bvslt s #x0000000000000000)))))
(define-fun ovf_sub ((a (_ BitVec 64)) (b (_ BitVec 64))) Bool
  (let ((d (bvsub a b)))
    (or (and (bvslt a #x0000000000000000) (bvsge b #x0000000000000000) (bvsge d #x0000000000000000))
        (and (bvsge a #x0000000000000000) (bvslt b #x0000000000000000) (bvslt d #x0000000000000000)))))
(define-fun ovf_mul ((a (_ BitVec 64)) (b (_ BitVec 64))) Bool
  (let ((p (bvmul ((_ sign_extend 64) a) ((_ sign_extend 64) b))))
    (not (= p ((_ sign_extend 64) ((_ extract 63 0) p))))))
";

fn bv64_lit(v: i64) -> String {
    format!("#x{:016x}", v as u64)
}

/// Symbolic 64-bit integer expression with array loads and optional bounds checking.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum V5IntExpr {
    Var(String),
    Int(i64),
    Add(Box<V5IntExpr>, Box<V5IntExpr>),
    Sub(Box<V5IntExpr>, Box<V5IntExpr>),
    Mul(Box<V5IntExpr>, Box<V5IntExpr>),
    BitAnd(Box<V5IntExpr>, Box<V5IntExpr>),
    BitOr(Box<V5IntExpr>, Box<V5IntExpr>),
    BitXor(Box<V5IntExpr>, Box<V5IntExpr>),
    Shl(Box<V5IntExpr>, Box<V5IntExpr>),
    Shr(Box<V5IntExpr>, Box<V5IntExpr>),
    Ite(Box<V5BoolExpr>, Box<V5IntExpr>, Box<V5IntExpr>),
    /// Unchecked array read: `mem[idx]`.
    Load {
        mem: Box<V5MemExpr>,
        idx: Box<V5IntExpr>,
    },
    /// Bounds-checked array read: traps if `idx < 0 || idx >= len`, else `mem[idx]`.
    CheckedLoad {
        mem: Box<V5MemExpr>,
        len: Box<V5IntExpr>,
        idx: Box<V5IntExpr>,
    },
}

/// Symbolic memory array `(Array (_ BitVec 64) (_ BitVec 64))` expression.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum V5MemExpr {
    Var(String),
    /// Unchecked functional array update: `store(mem, idx, val)`.
    Store {
        mem: Box<V5MemExpr>,
        idx: Box<V5IntExpr>,
        val: Box<V5IntExpr>,
    },
    /// Bounds-checked functional array update: traps if `idx < 0 || idx >= len`.
    CheckedStore {
        mem: Box<V5MemExpr>,
        len: Box<V5IntExpr>,
        idx: Box<V5IntExpr>,
        val: Box<V5IntExpr>,
    },
    Ite(Box<V5BoolExpr>, Box<V5MemExpr>, Box<V5MemExpr>),
}

/// Boolean formula for guards, branch conditions, and loop invariants.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum V5BoolExpr {
    Bool(bool),
    Eq(Box<V5IntExpr>, Box<V5IntExpr>),
    Ne(Box<V5IntExpr>, Box<V5IntExpr>),
    Lt(Box<V5IntExpr>, Box<V5IntExpr>),
    Le(Box<V5IntExpr>, Box<V5IntExpr>),
    MemEq(Box<V5MemExpr>, Box<V5MemExpr>),
    And(Box<V5BoolExpr>, Box<V5BoolExpr>),
    Or(Box<V5BoolExpr>, Box<V5BoolExpr>),
    Not(Box<V5BoolExpr>),
    /// Convenience runtime guard: `0 <= idx && idx < len`.
    InBounds {
        idx: Box<V5IntExpr>,
        len: Box<V5IntExpr>,
    },
    /// Convenience runtime guard: disjoint slices `[base_a, base_a + len_a)` and `[base_b, base_b + len_b)`.
    NoAlias {
        base_a: Box<V5IntExpr>,
        len_a: Box<V5IntExpr>,
        base_b: Box<V5IntExpr>,
        len_b: Box<V5IntExpr>,
    },
}

impl V5IntExpr {
    pub fn var(s: impl Into<String>) -> Self {
        Self::Var(s.into())
    }
    pub fn add(a: Self, b: Self) -> Self {
        Self::Add(Box::new(a), Box::new(b))
    }
    pub fn sub(a: Self, b: Self) -> Self {
        Self::Sub(Box::new(a), Box::new(b))
    }
    pub fn mul(a: Self, b: Self) -> Self {
        Self::Mul(Box::new(a), Box::new(b))
    }
    pub fn load(mem: V5MemExpr, idx: Self) -> Self {
        Self::Load {
            mem: Box::new(mem),
            idx: Box::new(idx),
        }
    }
    pub fn checked_load(mem: V5MemExpr, len: Self, idx: Self) -> Self {
        Self::CheckedLoad {
            mem: Box::new(mem),
            len: Box::new(len),
            idx: Box::new(idx),
        }
    }
}

impl V5MemExpr {
    pub fn var(s: impl Into<String>) -> Self {
        Self::Var(s.into())
    }
    pub fn store(mem: Self, idx: V5IntExpr, val: V5IntExpr) -> Self {
        Self::Store {
            mem: Box::new(mem),
            idx: Box::new(idx),
            val: Box::new(val),
        }
    }
    pub fn checked_store(mem: Self, len: V5IntExpr, idx: V5IntExpr, val: V5IntExpr) -> Self {
        Self::CheckedStore {
            mem: Box::new(mem),
            len: Box::new(len),
            idx: Box::new(idx),
            val: Box::new(val),
        }
    }
}

impl V5BoolExpr {
    pub fn eq(a: V5IntExpr, b: V5IntExpr) -> Self {
        Self::Eq(Box::new(a), Box::new(b))
    }
    pub fn ne(a: V5IntExpr, b: V5IntExpr) -> Self {
        Self::Ne(Box::new(a), Box::new(b))
    }
    pub fn lt(a: V5IntExpr, b: V5IntExpr) -> Self {
        Self::Lt(Box::new(a), Box::new(b))
    }
    pub fn le(a: V5IntExpr, b: V5IntExpr) -> Self {
        Self::Le(Box::new(a), Box::new(b))
    }
    pub fn and(a: Self, b: Self) -> Self {
        Self::And(Box::new(a), Box::new(b))
    }
    pub fn or(a: Self, b: Self) -> Self {
        Self::Or(Box::new(a), Box::new(b))
    }
    pub fn not(a: Self) -> Self {
        Self::Not(Box::new(a))
    }
    pub fn in_bounds(idx: V5IntExpr, len: V5IntExpr) -> Self {
        Self::InBounds {
            idx: Box::new(idx),
            len: Box::new(len),
        }
    }
}

/// Complete stateful v5 program fragment (scalar return and/or final memory state).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct V5Program {
    pub int_params: Vec<String>,
    pub mem_params: Vec<String>,
    /// Optional runtime guards `P(inputs)` under which equivalence must hold.
    pub guards: Vec<V5BoolExpr>,
    pub ret_int: Option<V5IntExpr>,
    pub ret_mem: Option<V5MemExpr>,
}

struct AbvCtx {
    trap_overflow: bool,
    next_id: usize,
    defs: String,
}

impl AbvCtx {
    fn new(trap_overflow: bool) -> Self {
        Self {
            trap_overflow,
            next_id: 0,
            defs: String::new(),
        }
    }

    fn bind_bv(&mut self, expr: String) -> String {
        let name = format!("v_{}", self.next_id);
        self.next_id += 1;
        self.defs
            .push_str(&format!("(define-fun {name} () (_ BitVec 64) {expr})\n"));
        name
    }

    fn bind_bool(&mut self, expr: String) -> String {
        if expr == "true" || expr == "false" {
            return expr;
        }
        let name = format!("p_{}", self.next_id);
        self.next_id += 1;
        self.defs
            .push_str(&format!("(define-fun {name} () Bool {expr})\n"));
        name
    }

    fn bind_mem(&mut self, expr: String) -> String {
        let name = format!("m_{}", self.next_id);
        self.next_id += 1;
        self.defs.push_str(&format!(
            "(define-fun {name} () (Array (_ BitVec 64) (_ BitVec 64)) {expr})\n"
        ));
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
        self.bind_bool(format!("(or {a} {b})"))
    }

    fn ite_bool(&mut self, c: &str, t: &str, e: &str) -> String {
        if t == e {
            return t.to_string();
        }
        self.bind_bool(format!("(ite {c} {t} {e})"))
    }

    fn eval_int(&mut self, e: &V5IntExpr) -> (String, String) {
        match e {
            V5IntExpr::Var(v) => (v.clone(), "false".to_string()),
            V5IntExpr::Int(n) => (bv64_lit(*n), "false".to_string()),
            V5IntExpr::Add(a, b) => {
                let (va, ta) = self.eval_int(a);
                let (vb, tb) = self.eval_int(b);
                let res = self.bind_bv(format!("(bvadd {va} {vb})"));
                let ovf = if self.trap_overflow {
                    self.bind_bool(format!("(ovf_add {va} {vb})"))
                } else {
                    "false".to_string()
                };
                let t1 = self.or_bool(&ta, &tb);
                let trap = self.or_bool(&t1, &ovf);
                (res, trap)
            }
            V5IntExpr::Sub(a, b) => {
                let (va, ta) = self.eval_int(a);
                let (vb, tb) = self.eval_int(b);
                let res = self.bind_bv(format!("(bvsub {va} {vb})"));
                let ovf = if self.trap_overflow {
                    self.bind_bool(format!("(ovf_sub {va} {vb})"))
                } else {
                    "false".to_string()
                };
                let t1 = self.or_bool(&ta, &tb);
                let trap = self.or_bool(&t1, &ovf);
                (res, trap)
            }
            V5IntExpr::Mul(a, b) => {
                let (va, ta) = self.eval_int(a);
                let (vb, tb) = self.eval_int(b);
                let res = self.bind_bv(format!("(bvmul {va} {vb})"));
                let ovf = if self.trap_overflow {
                    self.bind_bool(format!("(ovf_mul {va} {vb})"))
                } else {
                    "false".to_string()
                };
                let t1 = self.or_bool(&ta, &tb);
                let trap = self.or_bool(&t1, &ovf);
                (res, trap)
            }
            V5IntExpr::BitAnd(a, b) => {
                let (va, ta) = self.eval_int(a);
                let (vb, tb) = self.eval_int(b);
                (self.bind_bv(format!("(bvand {va} {vb})")), self.or_bool(&ta, &tb))
            }
            V5IntExpr::BitOr(a, b) => {
                let (va, ta) = self.eval_int(a);
                let (vb, tb) = self.eval_int(b);
                (self.bind_bv(format!("(bvor {va} {vb})")), self.or_bool(&ta, &tb))
            }
            V5IntExpr::BitXor(a, b) => {
                let (va, ta) = self.eval_int(a);
                let (vb, tb) = self.eval_int(b);
                (self.bind_bv(format!("(bvxor {va} {vb})")), self.or_bool(&ta, &tb))
            }
            V5IntExpr::Shl(a, b) => {
                let (va, ta) = self.eval_int(a);
                let (vb, tb) = self.eval_int(b);
                let mask = self.bind_bv(format!("(bvand {vb} #x000000000000003f)"));
                (self.bind_bv(format!("(bvshl {va} {mask})")), self.or_bool(&ta, &tb))
            }
            V5IntExpr::Shr(a, b) => {
                let (va, ta) = self.eval_int(a);
                let (vb, tb) = self.eval_int(b);
                let mask = self.bind_bv(format!("(bvand {vb} #x000000000000003f)"));
                (self.bind_bv(format!("(bvashr {va} {mask})")), self.or_bool(&ta, &tb))
            }
            V5IntExpr::Ite(c, t, f) => {
                let (vc, tc) = self.eval_bool(c);
                let (vt, tt) = self.eval_int(t);
                let (vf, tf) = self.eval_int(f);
                let val = self.bind_bv(format!("(ite {vc} {vt} {vf})"));
                let branch_trap = self.ite_bool(&vc, &tt, &tf);
                let trap = self.or_bool(&tc, &branch_trap);
                (val, trap)
            }
            V5IntExpr::Load { mem, idx } => {
                let (vm, tm) = self.eval_mem(mem);
                let (vi, ti) = self.eval_int(idx);
                let val = self.bind_bv(format!("(select {vm} {vi})"));
                (val, self.or_bool(&tm, &ti))
            }
            V5IntExpr::CheckedLoad { mem, len, idx } => {
                let (vm, tm) = self.eval_mem(mem);
                let (vl, tl) = self.eval_int(len);
                let (vi, ti) = self.eval_int(idx);
                let oob = self.bind_bool(format!(
                    "(or (bvslt {vi} #x0000000000000000) (bvsge {vi} {vl}))"
                ));
                let val = self.bind_bv(format!("(select {vm} {vi})"));
                let t1 = self.or_bool(&tm, &tl);
                let t2 = self.or_bool(&t1, &ti);
                (val, self.or_bool(&t2, &oob))
            }
        }
    }

    fn eval_mem(&mut self, e: &V5MemExpr) -> (String, String) {
        match e {
            V5MemExpr::Var(m) => (m.clone(), "false".to_string()),
            V5MemExpr::Store { mem, idx, val } => {
                let (vm, tm) = self.eval_mem(mem);
                let (vi, ti) = self.eval_int(idx);
                let (vv, tv) = self.eval_int(val);
                let nm = self.bind_mem(format!("(store {vm} {vi} {vv})"));
                let t1 = self.or_bool(&tm, &ti);
                (nm, self.or_bool(&t1, &tv))
            }
            V5MemExpr::CheckedStore { mem, len, idx, val } => {
                let (vm, tm) = self.eval_mem(mem);
                let (vl, tl) = self.eval_int(len);
                let (vi, ti) = self.eval_int(idx);
                let (vv, tv) = self.eval_int(val);
                let oob = self.bind_bool(format!(
                    "(or (bvslt {vi} #x0000000000000000) (bvsge {vi} {vl}))"
                ));
                let nm = self.bind_mem(format!("(store {vm} {vi} {vv})"));
                let t1 = self.or_bool(&tm, &tl);
                let t2 = self.or_bool(&t1, &ti);
                let t3 = self.or_bool(&t2, &tv);
                (nm, self.or_bool(&t3, &oob))
            }
            V5MemExpr::Ite(c, t, f) => {
                let (vc, tc) = self.eval_bool(c);
                let (vt, tt) = self.eval_mem(t);
                let (vf, tf) = self.eval_mem(f);
                let nm = self.bind_mem(format!("(ite {vc} {vt} {vf})"));
                let bt = self.ite_bool(&vc, &tt, &tf);
                (nm, self.or_bool(&tc, &bt))
            }
        }
    }

    fn eval_bool(&mut self, e: &V5BoolExpr) -> (String, String) {
        match e {
            V5BoolExpr::Bool(b) => (if *b { "true" } else { "false" }.to_string(), "false".to_string()),
            V5BoolExpr::Eq(a, b) => {
                let (va, ta) = self.eval_int(a);
                let (vb, tb) = self.eval_int(b);
                (self.bind_bool(format!("(= {va} {vb})")), self.or_bool(&ta, &tb))
            }
            V5BoolExpr::Ne(a, b) => {
                let (va, ta) = self.eval_int(a);
                let (vb, tb) = self.eval_int(b);
                (
                    self.bind_bool(format!("(not (= {va} {vb}))")),
                    self.or_bool(&ta, &tb),
                )
            }
            V5BoolExpr::Lt(a, b) => {
                let (va, ta) = self.eval_int(a);
                let (vb, tb) = self.eval_int(b);
                (
                    self.bind_bool(format!("(bvslt {va} {vb})")),
                    self.or_bool(&ta, &tb),
                )
            }
            V5BoolExpr::Le(a, b) => {
                let (va, ta) = self.eval_int(a);
                let (vb, tb) = self.eval_int(b);
                (
                    self.bind_bool(format!("(bvsle {va} {vb})")),
                    self.or_bool(&ta, &tb),
                )
            }
            V5BoolExpr::MemEq(a, b) => {
                let (va, ta) = self.eval_mem(a);
                let (vb, tb) = self.eval_mem(b);
                (self.bind_bool(format!("(= {va} {vb})")), self.or_bool(&ta, &tb))
            }
            V5BoolExpr::And(a, b) => {
                let (va, ta) = self.eval_bool(a);
                let (vb, tb) = self.eval_bool(b);
                (self.bind_bool(format!("(and {va} {vb})")), self.or_bool(&ta, &tb))
            }
            V5BoolExpr::Or(a, b) => {
                let (va, ta) = self.eval_bool(a);
                let (vb, tb) = self.eval_bool(b);
                (self.bind_bool(format!("(or {va} {vb})")), self.or_bool(&ta, &tb))
            }
            V5BoolExpr::Not(a) => {
                let (va, ta) = self.eval_bool(a);
                (self.bind_bool(format!("(not {va})")), ta)
            }
            V5BoolExpr::InBounds { idx, len } => {
                let (vi, ti) = self.eval_int(idx);
                let (vl, tl) = self.eval_int(len);
                let cond = self.bind_bool(format!(
                    "(and (bvsge {vi} #x0000000000000000) (bvslt {vi} {vl}))"
                ));
                (cond, self.or_bool(&ti, &tl))
            }
            V5BoolExpr::NoAlias {
                base_a,
                len_a,
                base_b,
                len_b,
            } => {
                let (ba, t1) = self.eval_int(base_a);
                let (la, t2) = self.eval_int(len_a);
                let (bb, t3) = self.eval_int(base_b);
                let (lb, t4) = self.eval_int(len_b);
                let end_a = self.bind_bv(format!("(bvadd {ba} {la})"));
                let end_b = self.bind_bv(format!("(bvadd {bb} {lb})"));
                let cond = self.bind_bool(format!(
                    "(and (bvsge {la} #x0000000000000000) (bvsge {lb} #x0000000000000000) \
                          (not (ovf_add {ba} {la})) (not (ovf_add {bb} {lb})) \
                          (or (bvsle {end_a} {bb}) (bvsle {end_b} {ba})))"
                ));
                let ta = self.or_bool(&t1, &t2);
                let tb = self.or_bool(&t3, &t4);
                (cond, self.or_bool(&ta, &tb))
            }
        }
    }
}

fn run_z3_smt2(smt2: &str, z3_bin: &str, timeout_ms: u32) -> Result<SmtOutcome, SmtError> {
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

/// Emit a 64-bit `QF_ABV` guarded equivalence query for two stateful memory+scalar programs.
pub fn emit_v5_abv_smt2(orig: &V5Program, cand: &V5Program, trap_overflow: bool) -> String {
    let mut script = String::from("(set-logic QF_ABV)\n");
    script.push_str(V5_OVERFLOW_HELPERS_SMT2);

    let mut seen_ints = std::collections::BTreeSet::new();
    for p in orig.int_params.iter().chain(cand.int_params.iter()) {
        if seen_ints.insert(p.clone()) {
            script.push_str(&format!("(declare-const {p} (_ BitVec 64))\n"));
        }
    }
    let mut seen_mems = std::collections::BTreeSet::new();
    for m in orig.mem_params.iter().chain(cand.mem_params.iter()) {
        if seen_mems.insert(m.clone()) {
            script.push_str(&format!(
                "(declare-const {m} (Array (_ BitVec 64) (_ BitVec 64)))\n"
            ));
        }
    }

    let mut ctx = AbvCtx::new(trap_overflow);
    let mut guard_terms = Vec::new();
    for g in orig.guards.iter().chain(cand.guards.iter()) {
        let (vg, _) = ctx.eval_bool(g);
        guard_terms.push(vg);
    }

    let mut orig_trap = "false".to_string();
    let mut cand_trap = "false".to_string();
    let mut eq_terms = Vec::new();

    if let (Some(oi), Some(ci)) = (&orig.ret_int, &cand.ret_int) {
        let (vo, to) = ctx.eval_int(oi);
        let (vc, tc) = ctx.eval_int(ci);
        orig_trap = ctx.or_bool(&orig_trap, &to);
        cand_trap = ctx.or_bool(&cand_trap, &tc);
        eq_terms.push(format!("(= {vo} {vc})"));
    }
    if let (Some(om), Some(cm)) = (&orig.ret_mem, &cand.ret_mem) {
        let (vo, to) = ctx.eval_mem(om);
        let (vc, tc) = ctx.eval_mem(cm);
        orig_trap = ctx.or_bool(&orig_trap, &to);
        cand_trap = ctx.or_bool(&cand_trap, &tc);
        eq_terms.push(format!("(= {vo} {vc})"));
    }

    let val_eq = if eq_terms.is_empty() {
        "true".to_string()
    } else if eq_terms.len() == 1 {
        eq_terms.remove(0)
    } else {
        format!("(and {})", eq_terms.join(" "))
    };

    script.push_str(&ctx.defs);
    for g in guard_terms {
        script.push_str(&format!("(assert {g})\n"));
    }
    script.push_str(&format!(
        "(assert (not (and (= {orig_trap} {cand_trap}) (=> (not {orig_trap}) {val_eq}))))\n"
    ));
    script.push_str("(check-sat)\n");
    script
}

/// Prove two stateful `V5Program`s equivalent under their guards using Z3 `QF_ABV`.
pub fn check_v5_abv_z3(
    orig: &V5Program,
    cand: &V5Program,
    z3_bin: &str,
    timeout_ms: u32,
    trap_overflow: bool,
) -> Result<SmtOutcome, SmtError> {
    let smt2 = emit_v5_abv_smt2(orig, cand, trap_overflow);
    run_z3_smt2(&smt2, z3_bin, timeout_ms)
}

/// Specification of a single loop `(state_vars, init, cond, step, exit_val)` for lock-step induction.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct LoopSpec {
    pub state_ints: Vec<String>,
    pub init_ints: Vec<V5IntExpr>,
    pub cond: V5BoolExpr,
    pub step_ints: Vec<V5IntExpr>,
    pub exit_val: V5IntExpr,
}

/// Specification for proving two unbounded loops equivalent via a lock-step invariant `inv`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct LoopBisimulationSpec {
    /// Loop-invariant read-only parameters (e.g., trip count `n`).
    pub params: Vec<String>,
    /// Runtime guards on `params` (e.g., `0 <= n && n <= 1_000_000`).
    pub guards: Vec<V5BoolExpr>,
    pub orig: LoopSpec,
    pub cand: LoopSpec,
    /// Proposed lock-step invariant `I(orig_state, cand_state, params)`.
    pub invariant: V5BoolExpr,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct LoopProofResult {
    pub base: SmtOutcome,
    pub step: SmtOutcome,
    pub exit: SmtOutcome,
    pub proven: bool,
}

fn subst_int_vars(expr: &V5IntExpr, map: &std::collections::HashMap<String, V5IntExpr>) -> V5IntExpr {
    match expr {
        V5IntExpr::Var(v) => map.get(v).cloned().unwrap_or_else(|| expr.clone()),
        V5IntExpr::Int(_) => expr.clone(),
        V5IntExpr::Add(a, b) => V5IntExpr::add(subst_int_vars(a, map), subst_int_vars(b, map)),
        V5IntExpr::Sub(a, b) => V5IntExpr::sub(subst_int_vars(a, map), subst_int_vars(b, map)),
        V5IntExpr::Mul(a, b) => V5IntExpr::mul(subst_int_vars(a, map), subst_int_vars(b, map)),
        V5IntExpr::BitAnd(a, b) => {
            V5IntExpr::BitAnd(Box::new(subst_int_vars(a, map)), Box::new(subst_int_vars(b, map)))
        }
        V5IntExpr::BitOr(a, b) => {
            V5IntExpr::BitOr(Box::new(subst_int_vars(a, map)), Box::new(subst_int_vars(b, map)))
        }
        V5IntExpr::BitXor(a, b) => {
            V5IntExpr::BitXor(Box::new(subst_int_vars(a, map)), Box::new(subst_int_vars(b, map)))
        }
        V5IntExpr::Shl(a, b) => {
            V5IntExpr::Shl(Box::new(subst_int_vars(a, map)), Box::new(subst_int_vars(b, map)))
        }
        V5IntExpr::Shr(a, b) => {
            V5IntExpr::Shr(Box::new(subst_int_vars(a, map)), Box::new(subst_int_vars(b, map)))
        }
        V5IntExpr::Ite(c, t, f) => V5IntExpr::Ite(
            Box::new(subst_bool_vars(c, map)),
            Box::new(subst_int_vars(t, map)),
            Box::new(subst_int_vars(f, map)),
        ),
        V5IntExpr::Load { mem, idx } => V5IntExpr::Load {
            mem: Box::new(subst_mem_vars(mem, map)),
            idx: Box::new(subst_int_vars(idx, map)),
        },
        V5IntExpr::CheckedLoad { mem, len, idx } => V5IntExpr::CheckedLoad {
            mem: Box::new(subst_mem_vars(mem, map)),
            len: Box::new(subst_int_vars(len, map)),
            idx: Box::new(subst_int_vars(idx, map)),
        },
    }
}

fn subst_mem_vars(expr: &V5MemExpr, map: &std::collections::HashMap<String, V5IntExpr>) -> V5MemExpr {
    match expr {
        V5MemExpr::Var(_) => expr.clone(),
        V5MemExpr::Store { mem, idx, val } => V5MemExpr::Store {
            mem: Box::new(subst_mem_vars(mem, map)),
            idx: Box::new(subst_int_vars(idx, map)),
            val: Box::new(subst_int_vars(val, map)),
        },
        V5MemExpr::CheckedStore { mem, len, idx, val } => V5MemExpr::CheckedStore {
            mem: Box::new(subst_mem_vars(mem, map)),
            len: Box::new(subst_int_vars(len, map)),
            idx: Box::new(subst_int_vars(idx, map)),
            val: Box::new(subst_int_vars(val, map)),
        },
        V5MemExpr::Ite(c, t, f) => V5MemExpr::Ite(
            Box::new(subst_bool_vars(c, map)),
            Box::new(subst_mem_vars(t, map)),
            Box::new(subst_mem_vars(f, map)),
        ),
    }
}

fn subst_bool_vars(expr: &V5BoolExpr, map: &std::collections::HashMap<String, V5IntExpr>) -> V5BoolExpr {
    match expr {
        V5BoolExpr::Bool(_) => expr.clone(),
        V5BoolExpr::Eq(a, b) => V5BoolExpr::eq(subst_int_vars(a, map), subst_int_vars(b, map)),
        V5BoolExpr::Ne(a, b) => V5BoolExpr::ne(subst_int_vars(a, map), subst_int_vars(b, map)),
        V5BoolExpr::Lt(a, b) => V5BoolExpr::lt(subst_int_vars(a, map), subst_int_vars(b, map)),
        V5BoolExpr::Le(a, b) => V5BoolExpr::le(subst_int_vars(a, map), subst_int_vars(b, map)),
        V5BoolExpr::MemEq(a, b) => {
            V5BoolExpr::MemEq(Box::new(subst_mem_vars(a, map)), Box::new(subst_mem_vars(b, map)))
        }
        V5BoolExpr::And(a, b) => V5BoolExpr::and(subst_bool_vars(a, map), subst_bool_vars(b, map)),
        V5BoolExpr::Or(a, b) => V5BoolExpr::or(subst_bool_vars(a, map), subst_bool_vars(b, map)),
        V5BoolExpr::Not(a) => V5BoolExpr::not(subst_bool_vars(a, map)),
        V5BoolExpr::InBounds { idx, len } => V5BoolExpr::InBounds {
            idx: Box::new(subst_int_vars(idx, map)),
            len: Box::new(subst_int_vars(len, map)),
        },
        V5BoolExpr::NoAlias {
            base_a,
            len_a,
            base_b,
            len_b,
        } => V5BoolExpr::NoAlias {
            base_a: Box::new(subst_int_vars(base_a, map)),
            len_a: Box::new(subst_int_vars(len_a, map)),
            base_b: Box::new(subst_int_vars(base_b, map)),
            len_b: Box::new(subst_int_vars(len_b, map)),
        },
    }
}

/// Prove two unbounded loops equivalent by discharging 3 loop-free Z3 `QF_ABV` obligations:
/// 1. **Base:** `guards => inv(init_orig, init_cand)`
/// 2. **Step:** `guards && inv(s_o, s_c) => (cond_o == cond_c) && (cond_o => (trap_o == trap_c && (!trap_o => inv(step_o, step_c))))`
/// 3. **Exit:** `guards && inv(s_o, s_c) && !cond_o => (exit_o == exit_c)`
pub fn check_loop_bisimulation_z3(
    spec: &LoopBisimulationSpec,
    z3_bin: &str,
    timeout_ms: u32,
    trap_overflow: bool,
) -> Result<LoopProofResult, SmtError> {
    let mut decls = String::from("(set-logic QF_ABV)\n");
    decls.push_str(V5_OVERFLOW_HELPERS_SMT2);
    let mut all_vars = std::collections::BTreeSet::new();
    for v in spec
        .params
        .iter()
        .chain(spec.orig.state_ints.iter())
        .chain(spec.cand.state_ints.iter())
    {
        if all_vars.insert(v.clone()) {
            decls.push_str(&format!("(declare-const {v} (_ BitVec 64))\n"));
        }
    }

    // 1. Base case: guards => inv(init_orig, init_cand)
    let mut init_map = std::collections::HashMap::new();
    for (v, e) in spec.orig.state_ints.iter().zip(spec.orig.init_ints.iter()) {
        init_map.insert(v.clone(), e.clone());
    }
    for (v, e) in spec.cand.state_ints.iter().zip(spec.cand.init_ints.iter()) {
        init_map.insert(v.clone(), e.clone());
    }
    let inv_init = subst_bool_vars(&spec.invariant, &init_map);
    let mut base_ctx = AbvCtx::new(trap_overflow);
    let mut base_guards = Vec::new();
    for g in &spec.guards {
        base_guards.push(base_ctx.eval_bool(g).0);
    }
    let (v_inv_init, t_inv_init) = base_ctx.eval_bool(&inv_init);
    let mut base_smt = decls.clone();
    base_smt.push_str(&base_ctx.defs);
    for g in &base_guards {
        base_smt.push_str(&format!("(assert {g})\n"));
    }
    base_smt.push_str(&format!(
        "(assert (not (and (not {t_inv_init}) {v_inv_init})))\n(check-sat)\n"
    ));
    let base = run_z3_smt2(&base_smt, z3_bin, timeout_ms)?;

    // 2. Inductive lock-step: guards && inv => (cond_o == cond_c) && (cond_o => (trap_o == trap_c && (!trap_o => inv_next)))
    let mut step_map = std::collections::HashMap::new();
    let mut step_ctx = AbvCtx::new(trap_overflow);
    let mut step_guards = Vec::new();
    for g in &spec.guards {
        step_guards.push(step_ctx.eval_bool(g).0);
    }
    let (v_inv, _) = step_ctx.eval_bool(&spec.invariant);
    let (v_co, t_co) = step_ctx.eval_bool(&spec.orig.cond);
    let (v_cc, t_cc) = step_ctx.eval_bool(&spec.cand.cond);

    let mut orig_step_trap = t_co;
    for (v, e) in spec.orig.state_ints.iter().zip(spec.orig.step_ints.iter()) {
        let (val, tr) = step_ctx.eval_int(e);
        orig_step_trap = step_ctx.or_bool(&orig_step_trap, &tr);
        step_map.insert(v.clone(), V5IntExpr::Var(val));
    }
    let mut cand_step_trap = t_cc;
    for (v, e) in spec.cand.state_ints.iter().zip(spec.cand.step_ints.iter()) {
        let (val, tr) = step_ctx.eval_int(e);
        cand_step_trap = step_ctx.or_bool(&cand_step_trap, &tr);
        step_map.insert(v.clone(), V5IntExpr::Var(val));
    }
    let inv_next = subst_bool_vars(&spec.invariant, &step_map);
    let (v_inv_next, _) = step_ctx.eval_bool(&inv_next);

    let mut step_smt = decls.clone();
    step_smt.push_str(&step_ctx.defs);
    for g in &step_guards {
        step_smt.push_str(&format!("(assert {g})\n"));
    }
    step_smt.push_str(&format!("(assert {v_inv})\n"));
    step_smt.push_str(&format!(
        "(assert (not (and (= {v_co} {v_cc}) \
            (=> {v_co} (and (= {orig_step_trap} {cand_step_trap}) \
                            (=> (not {orig_step_trap}) {v_inv_next}))))))\n(check-sat)\n"
    ));
    let step = run_z3_smt2(&step_smt, z3_bin, timeout_ms)?;

    // 3. Exit case: guards && inv && !cond_o => (exit_o == exit_c && trap_o == trap_c)
    let mut exit_ctx = AbvCtx::new(trap_overflow);
    let mut exit_guards = Vec::new();
    for g in &spec.guards {
        exit_guards.push(exit_ctx.eval_bool(g).0);
    }
    let (e_inv, _) = exit_ctx.eval_bool(&spec.invariant);
    let (e_co, _) = exit_ctx.eval_bool(&spec.orig.cond);
    let (v_eo, t_eo) = exit_ctx.eval_int(&spec.orig.exit_val);
    let (v_ec, t_ec) = exit_ctx.eval_int(&spec.cand.exit_val);
    let mut exit_smt = decls;
    exit_smt.push_str(&exit_ctx.defs);
    for g in &exit_guards {
        exit_smt.push_str(&format!("(assert {g})\n"));
    }
    exit_smt.push_str(&format!("(assert {e_inv})\n(assert (not {e_co}))\n"));
    exit_smt.push_str(&format!(
        "(assert (not (and (= {t_eo} {t_ec}) (=> (not {t_eo}) (= {v_eo} {v_ec})))))\n(check-sat)\n"
    ));
    let exit = run_z3_smt2(&exit_smt, z3_bin, timeout_ms)?;

    let proven = matches!(base, SmtOutcome::ProvenEquivalent)
        && matches!(step, SmtOutcome::ProvenEquivalent)
        && matches!(exit, SmtOutcome::ProvenEquivalent);

    Ok(LoopProofResult {
        base,
        step,
        exit,
        proven,
    })
}

/// Prove two unbounded loops equivalent via a lock-step invariant ([`verify_loop_bisim`] alias
/// over [`check_loop_bisimulation_z3`] with the same `base`/`step`/`exit` obligations).
pub fn verify_loop_bisim(
    spec: &LoopBisimulationSpec,
    z3_bin: &str,
    timeout_ms: u32,
    trap_overflow: bool,
) -> Result<LoopProofResult, SmtError> {
    check_loop_bisimulation_z3(spec, z3_bin, timeout_ms, trap_overflow)
}

/// Symbolic array-equivalence expression: either a 64-bit integer term (which may load from
/// arrays) or a 64-bit array term (which may store into arrays).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "sort", rename_all = "snake_case")]
pub enum ArrExpr {
    Int { expr: V5IntExpr },
    Mem { expr: V5MemExpr },
}

impl ArrExpr {
    pub fn int(expr: V5IntExpr) -> Self {
        Self::Int { expr }
    }

    pub fn mem(expr: V5MemExpr) -> Self {
        Self::Mem { expr }
    }

    pub fn sort_name(&self) -> &'static str {
        match self {
            Self::Int { .. } => "int",
            Self::Mem { .. } => "mem",
        }
    }
}

impl From<V5IntExpr> for ArrExpr {
    fn from(expr: V5IntExpr) -> Self {
        Self::int(expr)
    }
}

impl From<V5MemExpr> for ArrExpr {
    fn from(expr: V5MemExpr) -> Self {
        Self::mem(expr)
    }
}

/// Runtime guard `P(inputs)` for guarded array equivalence (`P => orig == cand`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "guard", rename_all = "snake_case")]
pub enum ArrGuard {
    Eq { a: V5IntExpr, b: V5IntExpr },
    Ne { a: V5IntExpr, b: V5IntExpr },
    Lt { a: V5IntExpr, b: V5IntExpr },
    Le { a: V5IntExpr, b: V5IntExpr },
    InBounds { idx: V5IntExpr, len: V5IntExpr },
    NoAlias {
        base_a: V5IntExpr,
        len_a: V5IntExpr,
        base_b: V5IntExpr,
        len_b: V5IntExpr,
    },
    MemEq { a: V5MemExpr, b: V5MemExpr },
    /// Arbitrary boolean predicate escape hatch.
    Bool { expr: V5BoolExpr },
}

impl From<ArrGuard> for V5BoolExpr {
    fn from(guard: ArrGuard) -> Self {
        match guard {
            ArrGuard::Eq { a, b } => V5BoolExpr::eq(a, b),
            ArrGuard::Ne { a, b } => V5BoolExpr::ne(a, b),
            ArrGuard::Lt { a, b } => V5BoolExpr::lt(a, b),
            ArrGuard::Le { a, b } => V5BoolExpr::le(a, b),
            ArrGuard::InBounds { idx, len } => V5BoolExpr::in_bounds(idx, len),
            ArrGuard::NoAlias {
                base_a,
                len_a,
                base_b,
                len_b,
            } => V5BoolExpr::NoAlias {
                base_a: Box::new(base_a),
                len_a: Box::new(len_a),
                base_b: Box::new(base_b),
                len_b: Box::new(len_b),
            },
            ArrGuard::MemEq { a, b } => V5BoolExpr::MemEq(Box::new(a), Box::new(b)),
            ArrGuard::Bool { expr } => expr,
        }
    }
}

impl From<V5BoolExpr> for ArrGuard {
    fn from(expr: V5BoolExpr) -> Self {
        Self::Bool { expr }
    }
}

fn collect_int_vars(
    expr: &V5IntExpr,
    int_vars: &mut std::collections::BTreeSet<String>,
    mem_vars: &mut std::collections::BTreeSet<String>,
) {
    match expr {
        V5IntExpr::Var(v) => {
            int_vars.insert(v.clone());
        }
        V5IntExpr::Int(_) => {}
        V5IntExpr::Add(a, b)
        | V5IntExpr::Sub(a, b)
        | V5IntExpr::Mul(a, b)
        | V5IntExpr::BitAnd(a, b)
        | V5IntExpr::BitOr(a, b)
        | V5IntExpr::BitXor(a, b)
        | V5IntExpr::Shl(a, b)
        | V5IntExpr::Shr(a, b) => {
            collect_int_vars(a, int_vars, mem_vars);
            collect_int_vars(b, int_vars, mem_vars);
        }
        V5IntExpr::Ite(c, t, f) => {
            collect_bool_vars(c, int_vars, mem_vars);
            collect_int_vars(t, int_vars, mem_vars);
            collect_int_vars(f, int_vars, mem_vars);
        }
        V5IntExpr::Load { mem, idx } => {
            collect_mem_vars(mem, int_vars, mem_vars);
            collect_int_vars(idx, int_vars, mem_vars);
        }
        V5IntExpr::CheckedLoad { mem, len, idx } => {
            collect_mem_vars(mem, int_vars, mem_vars);
            collect_int_vars(len, int_vars, mem_vars);
            collect_int_vars(idx, int_vars, mem_vars);
        }
    }
}

fn collect_mem_vars(
    expr: &V5MemExpr,
    int_vars: &mut std::collections::BTreeSet<String>,
    mem_vars: &mut std::collections::BTreeSet<String>,
) {
    match expr {
        V5MemExpr::Var(m) => {
            mem_vars.insert(m.clone());
        }
        V5MemExpr::Store { mem, idx, val } => {
            collect_mem_vars(mem, int_vars, mem_vars);
            collect_int_vars(idx, int_vars, mem_vars);
            collect_int_vars(val, int_vars, mem_vars);
        }
        V5MemExpr::CheckedStore { mem, len, idx, val } => {
            collect_mem_vars(mem, int_vars, mem_vars);
            collect_int_vars(len, int_vars, mem_vars);
            collect_int_vars(idx, int_vars, mem_vars);
            collect_int_vars(val, int_vars, mem_vars);
        }
        V5MemExpr::Ite(c, t, f) => {
            collect_bool_vars(c, int_vars, mem_vars);
            collect_mem_vars(t, int_vars, mem_vars);
            collect_mem_vars(f, int_vars, mem_vars);
        }
    }
}

fn collect_bool_vars(
    expr: &V5BoolExpr,
    int_vars: &mut std::collections::BTreeSet<String>,
    mem_vars: &mut std::collections::BTreeSet<String>,
) {
    match expr {
        V5BoolExpr::Bool(_) => {}
        V5BoolExpr::Eq(a, b)
        | V5BoolExpr::Ne(a, b)
        | V5BoolExpr::Lt(a, b)
        | V5BoolExpr::Le(a, b) => {
            collect_int_vars(a, int_vars, mem_vars);
            collect_int_vars(b, int_vars, mem_vars);
        }
        V5BoolExpr::MemEq(a, b) => {
            collect_mem_vars(a, int_vars, mem_vars);
            collect_mem_vars(b, int_vars, mem_vars);
        }
        V5BoolExpr::And(a, b) | V5BoolExpr::Or(a, b) => {
            collect_bool_vars(a, int_vars, mem_vars);
            collect_bool_vars(b, int_vars, mem_vars);
        }
        V5BoolExpr::Not(a) => collect_bool_vars(a, int_vars, mem_vars),
        V5BoolExpr::InBounds { idx, len } => {
            collect_int_vars(idx, int_vars, mem_vars);
            collect_int_vars(len, int_vars, mem_vars);
        }
        V5BoolExpr::NoAlias {
            base_a,
            len_a,
            base_b,
            len_b,
        } => {
            collect_int_vars(base_a, int_vars, mem_vars);
            collect_int_vars(len_a, int_vars, mem_vars);
            collect_int_vars(base_b, int_vars, mem_vars);
            collect_int_vars(len_b, int_vars, mem_vars);
        }
    }
}

fn arr_expr_to_v5_program(expr: &ArrExpr, guards: &[V5BoolExpr]) -> V5Program {
    let mut int_vars = std::collections::BTreeSet::new();
    let mut mem_vars = std::collections::BTreeSet::new();
    let (ret_int, ret_mem) = match expr {
        ArrExpr::Int { expr } => {
            collect_int_vars(expr, &mut int_vars, &mut mem_vars);
            (Some(expr.clone()), None)
        }
        ArrExpr::Mem { expr } => {
            collect_mem_vars(expr, &mut int_vars, &mut mem_vars);
            (None, Some(expr.clone()))
        }
    };
    for guard in guards {
        collect_bool_vars(guard, &mut int_vars, &mut mem_vars);
    }
    V5Program {
        int_params: int_vars.into_iter().collect(),
        mem_params: mem_vars.into_iter().collect(),
        guards: guards.to_vec(),
        ret_int,
        ret_mem,
    }
}

/// Prove `orig == cand` for two symbolic array/scalar expressions under Z3 `QF_ABV`,
/// with optional trapping-overflow semantics (defaults to `true` via [`verify_array_equiv`]).
pub fn verify_guarded_array_equiv_with_opts(
    orig: &ArrExpr,
    cand: &ArrExpr,
    guards: &[ArrGuard],
    z3_bin: &str,
    timeout_ms: u32,
    trap_overflow: bool,
) -> Result<SmtOutcome, SmtError> {
    if orig.sort_name() != cand.sort_name() {
        return Err(SmtError::SortMismatch {
            orig: orig.sort_name().to_string(),
            cand: cand.sort_name().to_string(),
        });
    }
    let bool_guards: Vec<V5BoolExpr> = guards.iter().cloned().map(V5BoolExpr::from).collect();
    let orig_prog = arr_expr_to_v5_program(orig, &bool_guards);
    let cand_prog = arr_expr_to_v5_program(cand, &[]);
    let smt2 = emit_v5_abv_smt2(&orig_prog, &cand_prog, trap_overflow);
    run_z3_smt2(&smt2, z3_bin, timeout_ms)
}

/// Prove guarded array equivalence `P(guards) => (orig == cand)` with Z3 `QF_ABV`.
pub fn verify_guarded_array_equiv(
    orig: &ArrExpr,
    cand: &ArrExpr,
    guards: &[ArrGuard],
    z3_bin: &str,
    timeout_ms: u32,
) -> Result<SmtOutcome, SmtError> {
    verify_guarded_array_equiv_with_opts(orig, cand, guards, z3_bin, timeout_ms, true)
}

/// Prove unguarded array equivalence `orig == cand` with Z3 `QF_ABV`.
pub fn verify_array_equiv(
    orig: &ArrExpr,
    cand: &ArrExpr,
    z3_bin: &str,
    timeout_ms: u32,
) -> Result<SmtOutcome, SmtError> {
    verify_guarded_array_equiv(orig, cand, &[], z3_bin, timeout_ms)
}
