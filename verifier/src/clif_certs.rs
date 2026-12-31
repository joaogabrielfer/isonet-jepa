//! VeriISLE-style / ITV-style offline Z3 rewrite-rule certificates for CLIF v5.
//!
//! Every rule template is proven once as a universal 64-bit SMT obligation over
//! symbolic inputs and preconditions (`QF_ABV`).  The resulting certificate stores
//! the exact SMT theorem digest (`smt_sha256`).  At rewrite time, no Z3 solver is
//! ever invoked: `verify_rewrite_certificate` is a deterministic O(1) structural /
//! range / tnum kernel check against a loaded `CertificateRegistry`.

use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::fmt;
use std::io::Write;
use std::path::Path;
use std::process::{Command, Stdio};
use std::time::Instant;

// ---------------------------------------------------------------------------
// Template identifiers
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum RuleTemplateId {
    SignedPow2Sdiv(u8),
    SignedPow2Srem(u8),
    NonNegPow2Sdiv(u8),
    NonNegPow2Srem(u8),
    #[default]
    OvfElimSadd,
    OvfElimSsub,
    OvfElimSmul,
    TnumRedundantBand,
    TnumDecidedIcmp,
    PeepholeAddZero,
    PeepholeMulPow2,
    PeepholeSameArmSelect,
    IntraBlockNotrapLoadCse,
}

impl fmt::Display for RuleTemplateId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            RuleTemplateId::SignedPow2Sdiv(k) => write!(f, "SignedPow2Sdiv({k})"),
            RuleTemplateId::SignedPow2Srem(k) => write!(f, "SignedPow2Srem({k})"),
            RuleTemplateId::NonNegPow2Sdiv(k) => write!(f, "NonNegPow2Sdiv({k})"),
            RuleTemplateId::NonNegPow2Srem(k) => write!(f, "NonNegPow2Srem({k})"),
            RuleTemplateId::OvfElimSadd => write!(f, "OvfElimSadd"),
            RuleTemplateId::OvfElimSsub => write!(f, "OvfElimSsub"),
            RuleTemplateId::OvfElimSmul => write!(f, "OvfElimSmul"),
            RuleTemplateId::TnumRedundantBand => write!(f, "TnumRedundantBand"),
            RuleTemplateId::TnumDecidedIcmp => write!(f, "TnumDecidedIcmp"),
            RuleTemplateId::PeepholeAddZero => write!(f, "PeepholeAddZero"),
            RuleTemplateId::PeepholeMulPow2 => write!(f, "PeepholeMulPow2"),
            RuleTemplateId::PeepholeSameArmSelect => write!(f, "PeepholeSameArmSelect"),
            RuleTemplateId::IntraBlockNotrapLoadCse => write!(f, "IntraBlockNotrapLoadCse"),
        }
    }
}

impl RuleTemplateId {
    /// All parametric instances: k in 1..=62 for the four pow2 templates, plus
    /// the nine non-parametric templates.
    pub fn all_templates() -> Vec<RuleTemplateId> {
        let mut out = Vec::with_capacity(4 * 62 + 9);
        for k in 1..=62u8 {
            out.push(RuleTemplateId::SignedPow2Sdiv(k));
            out.push(RuleTemplateId::SignedPow2Srem(k));
            out.push(RuleTemplateId::NonNegPow2Sdiv(k));
            out.push(RuleTemplateId::NonNegPow2Srem(k));
        }
        out.extend([
            RuleTemplateId::OvfElimSadd,
            RuleTemplateId::OvfElimSsub,
            RuleTemplateId::OvfElimSmul,
            RuleTemplateId::TnumRedundantBand,
            RuleTemplateId::TnumDecidedIcmp,
            RuleTemplateId::PeepholeAddZero,
            RuleTemplateId::PeepholeMulPow2,
            RuleTemplateId::PeepholeSameArmSelect,
            RuleTemplateId::IntraBlockNotrapLoadCse,
        ]);
        out
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum CertificateStatus {
    ProvenUnsat,
    Failed,
    Unknown,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RuleCertificate {
    pub template: RuleTemplateId,
    pub smt_sha256: String,
    pub status: CertificateStatus,
    pub prove_ms: f64,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct CertificateRegistry {
    pub entries: HashMap<RuleTemplateId, RuleCertificate>,
    #[serde(skip)]
    pub fast_entries: Vec<Option<RuleCertificate>>,
}

#[inline(always)]
fn template_index(t: RuleTemplateId) -> Option<usize> {
    let (idx, ok) = match t {
        RuleTemplateId::SignedPow2Sdiv(k) => ((k as usize).checked_sub(1)? * 4, (1..=62).contains(&k)),
        RuleTemplateId::SignedPow2Srem(k) => (
            (k as usize).checked_sub(1)? * 4 + 1,
            (1..=62).contains(&k),
        ),
        RuleTemplateId::NonNegPow2Sdiv(k) => (
            (k as usize).checked_sub(1)? * 4 + 2,
            (1..=62).contains(&k),
        ),
        RuleTemplateId::NonNegPow2Srem(k) => (
            (k as usize).checked_sub(1)? * 4 + 3,
            (1..=62).contains(&k),
        ),
        RuleTemplateId::OvfElimSadd => (248, true),
        RuleTemplateId::OvfElimSsub => (249, true),
        RuleTemplateId::OvfElimSmul => (250, true),
        RuleTemplateId::TnumRedundantBand => (251, true),
        RuleTemplateId::TnumDecidedIcmp => (252, true),
        RuleTemplateId::PeepholeAddZero => (253, true),
        RuleTemplateId::PeepholeMulPow2 => (254, true),
        RuleTemplateId::PeepholeSameArmSelect => (255, true),
        RuleTemplateId::IntraBlockNotrapLoadCse => (256, true),
    };
    if ok { Some(idx) } else { None }
}

#[derive(Serialize, Deserialize)]
struct RegistryFile {
    version: u32,
    entries: Vec<RuleCertificate>,
}

const REGISTRY_VERSION: u32 = 1;

// ---------------------------------------------------------------------------
// Tiny standalone SHA-256 (avoids any new crate dependency)
// ---------------------------------------------------------------------------

pub fn sha256_hex(data: &[u8]) -> String {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
        0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
        0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
        0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
        0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
        0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
        0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
        0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
        0xc67178f2,
    ];
    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
        0x5be0cd19,
    ];
    let bit_len = (data.len() as u64).wrapping_mul(8);
    let mut msg = Vec::with_capacity(data.len() + 72);
    msg.extend_from_slice(data);
    msg.push(0x80);
    while msg.len() % 64 != 56 {
        msg.push(0);
    }
    msg.extend_from_slice(&bit_len.to_be_bytes());
    for chunk in msg.chunks_exact(64) {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([
                chunk[4 * i],
                chunk[4 * i + 1],
                chunk[4 * i + 2],
                chunk[4 * i + 3],
            ]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let t1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }
        h[0] = h[0].wrapping_add(a);
        h[1] = h[1].wrapping_add(b);
        h[2] = h[2].wrapping_add(c);
        h[3] = h[3].wrapping_add(d);
        h[4] = h[4].wrapping_add(e);
        h[5] = h[5].wrapping_add(f);
        h[6] = h[6].wrapping_add(g);
        h[7] = h[7].wrapping_add(hh);
    }
    let mut out = String::with_capacity(64);
    for v in h {
        use std::fmt::Write as _;
        let _ = write!(out, "{v:08x}");
    }
    out
}

// ---------------------------------------------------------------------------
// SMT-LIB2 universal obligations per template
// ---------------------------------------------------------------------------

fn bv64(c: u64) -> String {
    format!("(_ bv{c} 64)")
}

fn signed_pow2_expr(k: u8) -> String {
    if k == 1 {
        format!(
            "(bvashr (bvadd a (bvlshr a {})) {})",
            bv64(63),
            bv64(1)
        )
    } else {
        format!(
            "(let ((s (bvashr a {}))) (bvashr (bvadd a (bvlshr s {})) {}))",
            bv64(63),
            bv64((64 - k) as u64),
            bv64(k as u64)
        )
    }
}

fn signed_pow2_srem_expr(k: u8) -> String {
    let q = signed_pow2_expr(k);
    format!(
        "(let ((q {q})) (bvsub a (bvshl q {})))",
        bv64(k as u64)
    )
}

fn smt_header(logic: &str) -> String {
    format!("(set-logic {logic})\n")
}

fn smt_signed_pow2_div(k: u8) -> String {
    let c = 1u64 << k;
    format!(
        "{} (declare-const a (_ BitVec 64))\n(assert (not (= {} (bvsdiv a {}))))\n(check-sat)\n",
        smt_header("QF_ABV"),
        signed_pow2_expr(k),
        bv64(c)
    )
}

fn smt_signed_pow2_rem(k: u8) -> String {
    let c = 1u64 << k;
    format!(
        "{} (declare-const a (_ BitVec 64))\n(assert (not (= {} (bvsrem a {}))))\n(check-sat)\n",
        smt_header("QF_ABV"),
        signed_pow2_srem_expr(k),
        bv64(c)
    )
}

fn smt_nonneg_pow2_div(k: u8) -> String {
    let c = 1u64 << k;
    format!(
        "{} (declare-const a (_ BitVec 64))\n(assert (and (bvsge a {}) (not (= (bvlshr a {}) (bvsdiv a {})))))\n(check-sat)\n",
        smt_header("QF_ABV"),
        bv64(0),
        bv64(k as u64),
        bv64(c)
    )
}

fn smt_nonneg_pow2_rem(k: u8) -> String {
    let c = 1u64 << k;
    format!(
        "{} (declare-const a (_ BitVec 64))\n(assert (and (bvsge a {}) (not (= (bvand a {}) (bvsrem a {})))))\n(check-sat)\n",
        smt_header("QF_ABV"),
        bv64(0),
        bv64(c - 1),
        bv64(c)
    )
}

fn smt_ovf_sadd() -> String {
    format!(
        "{} (declare-const a (_ BitVec 64))\n(declare-const b (_ BitVec 64))\n\
(define-fun a65 () (_ BitVec 65) ((_ sign_extend 1) a))\n\
(define-fun b65 () (_ BitVec 65) ((_ sign_extend 1) b))\n\
(define-fun s65 () (_ BitVec 65) (bvadd a65 b65))\n\
(define-fun lo () (_ BitVec 64) ((_ extract 63 0) s65))\n\
(define-fun ovf () Bool (not (= s65 ((_ sign_extend 1) lo))))\n\
(assert (not (=> (not ovf) (and (= lo (bvadd a b)) (= (ite ovf (_ bv1 8) (_ bv0 8)) (_ bv0 8))))))\n\
(check-sat)\n",
        smt_header("QF_ABV")
    )
}

fn smt_ovf_ssub() -> String {
    format!(
        "{} (declare-const a (_ BitVec 64))\n(declare-const b (_ BitVec 64))\n\
(define-fun a65 () (_ BitVec 65) ((_ sign_extend 1) a))\n\
(define-fun b65 () (_ BitVec 65) ((_ sign_extend 1) b))\n\
(define-fun d65 () (_ BitVec 65) (bvsub a65 b65))\n\
(define-fun lo () (_ BitVec 64) ((_ extract 63 0) d65))\n\
(define-fun ovf () Bool (not (= d65 ((_ sign_extend 1) lo))))\n\
(assert (not (=> (not ovf) (and (= lo (bvsub a b)) (= (ite ovf (_ bv1 8) (_ bv0 8)) (_ bv0 8))))))\n\
(check-sat)\n",
        smt_header("QF_ABV")
    )
}

fn smt_ovf_smul() -> String {
    format!(
        "{} (declare-const a (_ BitVec 64))\n(declare-const b (_ BitVec 64))\n\
(define-fun a128 () (_ BitVec 128) ((_ sign_extend 64) a))\n\
(define-fun b128 () (_ BitVec 128) ((_ sign_extend 64) b))\n\
(define-fun p () (_ BitVec 128) (bvmul a128 b128))\n\
(define-fun lo () (_ BitVec 64) ((_ extract 63 0) p))\n\
(define-fun hi () (_ BitVec 64) ((_ extract 127 64) p))\n\
(define-fun sgn () (_ BitVec 64) ((_ sign_extend 63) ((_ extract 63 63) lo)))\n\
(define-fun ovf () Bool (not (= hi sgn)))\n\
(assert (not (=> (not ovf) (and (= lo (bvmul a b)) (= (ite ovf (_ bv1 8) (_ bv0 8)) (_ bv0 8))))))\n\
(check-sat)\n",
        smt_header("QF_ABV")
    )
}

fn smt_tnum_redundant_band() -> String {
    format!(
        "{} (declare-const x (_ BitVec 64))\n(declare-const tv (_ BitVec 64))\n\
(declare-const tm (_ BitVec 64))\n(declare-const m (_ BitVec 64))\n\
(assert (not (and\n\
  (=> (and (= (bvand tv tm) {z}) (= (bvand x (bvnot tm)) tv)\n\
           (= (bvand (bvor tv tm) (bvnot m)) {z})) (= (bvand x m) x))\n\
  (=> (and (= (bvand tv tm) {z}) (= (bvand x (bvnot tm)) tv)\n\
           (= (bvand m (bvnot tv)) {z})) (= (bvor x m) x)))))\n(check-sat)\n",
        smt_header("QF_ABV"),
        z = bv64(0)
    )
}

fn smt_tnum_decided_icmp() -> String {
    let z = bv64(0);
    let contain = "(and (= (bvand tva tma) (_ bv0 64)) (= (bvand x (bvnot tma)) tva) (= (bvand tvb tmb) (_ bv0 64)) (= (bvand y (bvnot tmb)) tvb))";
    let srange_a = "(and (bvsle la x) (bvsle x ha))";
    let srange_b = "(and (bvsle lb y) (bvsle y hb))";
    let urange_a = "(and (bvule ula x) (bvule x uha))";
    let urange_b = "(and (bvule ulb y) (bvule y uhb))";
    let mut rules: Vec<String> = Vec::new();
    // eq/ne fixed-bit conflicts + must-equal.
    rules.push(format!(
        "(=> (and {contain} (not (= (bvand (bvxor tva tvb) (bvnot (bvor tma tmb))) {z}))) (not (= x y)))"
    ));
    rules.push(format!(
        "(=> (and {contain} (= tma {z}) (= tmb {z}) (= tva tvb)) (= x y))"
    ));
    rules.push(format!(
        "(=> (and {srange_a} {srange_b} (or (bvslt ha lb) (bvslt hb la))) (not (= x y)))"
    ));
    // Signed ordering sufficient conditions.
    rules.push(format!(
        "(=> (and {srange_a} {srange_b} (bvslt ha lb)) (and (bvslt x y) (bvsle x y) (not (bvsgt x y)) (not (bvsge x y))))"
    ));
    rules.push(format!(
        "(=> (and {srange_a} {srange_b} (bvsge la hb)) (and (not (bvslt x y)) (bvsge x y)))"
    ));
    rules.push(format!(
        "(=> (and {srange_a} {srange_b} (bvsle ha lb)) (and (bvsle x y) (not (bvsgt x y))))"
    ));
    rules.push(format!(
        "(=> (and {srange_a} {srange_b} (bvsgt la hb)) (and (not (bvslt x y)) (not (bvsle x y)) (bvsgt x y)))"
    ));
    rules.push(format!(
        "(=> (and {srange_a} {srange_b} (bvsge la hb)) (and (bvsge x y) (not (bvslt x y))))"
    ));
    rules.push(format!(
        "(=> (and {srange_a} {srange_b} (bvslt ha lb)) (and (not (bvsgt x y)) (not (bvsge x y))))"
    ));
    // Unsigned ordering sufficient conditions.
    rules.push(format!(
        "(=> (and {urange_a} {urange_b} (bvult uha ulb)) (and (bvult x y) (bvule x y) (not (bvugt x y)) (not (bvuge x y))))"
    ));
    rules.push(format!(
        "(=> (and {urange_a} {urange_b} (bvuge ula uhb)) (and (not (bvult x y)) (bvuge x y)))"
    ));
    rules.push(format!(
        "(=> (and {urange_a} {urange_b} (bvule uha ulb)) (and (bvule x y) (not (bvugt x y))))"
    ));
    rules.push(format!(
        "(=> (and {urange_a} {urange_b} (bvugt ula uhb)) (and (not (bvult x y)) (not (bvule x y)) (bvugt x y)))"
    ));
    rules.push(format!(
        "(=> (and {urange_a} {urange_b} (bvuge ula uhb)) (and (bvuge x y) (not (bvult x y))))"
    ));
    rules.push(format!(
        "(=> (and {urange_a} {urange_b} (bvult uha ulb)) (and (not (bvugt x y)) (not (bvuge x y))))"
    ));
    let body = rules.join("\n         ");
    format!(
        "{} (declare-const x (_ BitVec 64))\n(declare-const y (_ BitVec 64))\n\
(declare-const tva (_ BitVec 64))\n(declare-const tma (_ BitVec 64))\n\
(declare-const tvb (_ BitVec 64))\n(declare-const tmb (_ BitVec 64))\n\
(declare-const la (_ BitVec 64))\n(declare-const ha (_ BitVec 64))\n\
(declare-const lb (_ BitVec 64))\n(declare-const hb (_ BitVec 64))\n\
(declare-const ula (_ BitVec 64))\n(declare-const uha (_ BitVec 64))\n\
(declare-const ulb (_ BitVec 64))\n(declare-const uhb (_ BitVec 64))\n\
(assert (not (and\n         {body})))\n(check-sat)\n",
        smt_header("QF_ABV")
    )
}

fn smt_peephole_add_zero() -> String {
    format!(
        "{} (declare-const x (_ BitVec 64))\n(assert (not (and (= (bvadd x {z}) x) (= (bvsub x {z}) x))))\n(check-sat)\n",
        smt_header("QF_ABV"),
        z = bv64(0)
    )
}

fn smt_peephole_mul_pow2() -> String {
    format!(
        "{} (declare-const x (_ BitVec 64))\n(declare-const k (_ BitVec 64))\n\
(assert (and (bvuge k {one}) (bvule k {maxk}) (not (= (bvmul x (bvshl {one} k)) (bvshl x k)))))\n\
(check-sat)\n",
        smt_header("QF_ABV"),
        one = bv64(1),
        maxk = bv64(62)
    )
}

fn smt_peephole_same_arm_select() -> String {
    format!(
        "{} (declare-const c (_ BitVec 8))\n(declare-const x (_ BitVec 64))\n\
(assert (not (= (ite (= c (_ bv0 8)) x x) x)))\n(check-sat)\n",
        smt_header("QF_ABV")
    )
}

fn smt_intra_block_notrap_load_cse() -> String {
    format!(
        "{} (declare-const mem (Array (_ BitVec 64) (_ BitVec 64)))\n(declare-const addr (_ BitVec 64))\n\
(assert (not (= (select mem addr) (select mem addr))))\n(check-sat)\n",
        smt_header("QF_ABV")
    )
}

/// Generate the exact deterministic SMT-LIB2 theorem for a rule template.
pub fn template_smt2(template: RuleTemplateId) -> String {
    match template {
        RuleTemplateId::SignedPow2Sdiv(k) => smt_signed_pow2_div(k),
        RuleTemplateId::SignedPow2Srem(k) => smt_signed_pow2_rem(k),
        RuleTemplateId::NonNegPow2Sdiv(k) => smt_nonneg_pow2_div(k),
        RuleTemplateId::NonNegPow2Srem(k) => smt_nonneg_pow2_rem(k),
        RuleTemplateId::OvfElimSadd => smt_ovf_sadd(),
        RuleTemplateId::OvfElimSsub => smt_ovf_ssub(),
        RuleTemplateId::OvfElimSmul => smt_ovf_smul(),
        RuleTemplateId::TnumRedundantBand => smt_tnum_redundant_band(),
        RuleTemplateId::TnumDecidedIcmp => smt_tnum_decided_icmp(),
        RuleTemplateId::PeepholeAddZero => smt_peephole_add_zero(),
        RuleTemplateId::PeepholeMulPow2 => smt_peephole_mul_pow2(),
        RuleTemplateId::PeepholeSameArmSelect => smt_peephole_same_arm_select(),
        RuleTemplateId::IntraBlockNotrapLoadCse => smt_intra_block_notrap_load_cse(),
    }
}

pub fn template_smt_sha256(template: RuleTemplateId) -> String {
    sha256_hex(template_smt2(template).as_bytes())
}

/// Resolve the Z3 binary: `Z3_BIN`, worktree `.venv/bin/z3`, main repo fallback.
pub fn resolve_z3_bin() -> String {
    if let Ok(bin) = std::env::var("Z3_BIN") {
        if !bin.is_empty() {
            return bin;
        }
    }
    for cand in [
        "/home/joaogabriel/personal/programming/projects/ast-jepa/.venv/bin/z3",
        "/home/joaogabriel/.t3/worktrees/ast-jepa/ast-jepa/.venv/bin/z3",
    ] {
        if Path::new(cand).exists() {
            return cand.to_string();
        }
    }
    let manifest_venv = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .map(|p| p.join(".venv/bin/z3"));
    if let Some(p) = manifest_venv {
        if p.exists() {
            return p.to_string_lossy().into_owned();
        }
    }
    "z3".to_string()
}

fn run_z3_unsat(smt2: &str) -> Result<(), String> {
    let z3 = resolve_z3_bin();
    let mut child = Command::new(&z3)
        .args(["-in", "-smt2"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| format!("failed to spawn z3 '{z3}': {e}"))?;
    if let Some(mut stdin) = child.stdin.take() {
        stdin
            .write_all(smt2.as_bytes())
            .map_err(|e| format!("z3 stdin: {e}"))?;
    }
    let output = child
        .wait_with_output()
        .map_err(|e| format!("z3 wait: {e}"))?;
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    let status = stdout.lines().next().unwrap_or("").trim();
    if status == "unsat" {
        Ok(())
    } else {
        Err(format!(
            "z3 did not prove unsat: status='{status}' stderr={} stdout={}",
            stderr.trim(),
            stdout.trim()
        ))
    }
}

/// Prove one parametric rule template over all 64-bit bitvectors via Z3 once.
pub fn prove_rule_template_with_z3(template: RuleTemplateId) -> Result<RuleCertificate, String> {
    let smt2 = template_smt2(template);
    let smt_sha256 = sha256_hex(smt2.as_bytes());
    let t0 = Instant::now();
    run_z3_unsat(&smt2).map_err(|e| format!("prove {template}: {e}"))?;
    let prove_ms = t0.elapsed().as_secs_f64() * 1000.0;
    Ok(RuleCertificate {
        template,
        smt_sha256,
        status: CertificateStatus::ProvenUnsat,
        prove_ms,
    })
}

impl CertificateRegistry {
    pub fn new() -> Self {
        Self::default()
    }

    /// Proves all templates (in parallel across CPU cores) and returns a registry.
    pub fn prove_all() -> Result<Self, String> {
        let templates = RuleTemplateId::all_templates();
        let results: Vec<Result<RuleCertificate, String>> = templates
            .par_iter()
            .copied()
            .map(prove_rule_template_with_z3)
            .collect();
        let mut entries = HashMap::with_capacity(templates.len());
        for res in results {
            let cert = res?;
            entries.insert(cert.template, cert);
        }
        let mut reg = Self {
            entries,
            fast_entries: Vec::new(),
        };
        reg.rebuild_fast();
        Ok(reg)
    }

    pub fn rebuild_fast(&mut self) {
        let templates = RuleTemplateId::all_templates();
        self.fast_entries = templates
            .iter()
            .map(|t| self.entries.get(t).cloned())
            .collect();
    }

    /// Build all certificates once, or load a cache only if *every* entry's
    /// template sha256 and status verify.  A corrupt/mismatched cache triggers a
    /// clean re-proof and rewrite.
    pub fn build_or_load(cache_path: impl AsRef<Path>) -> Result<Self, String> {
        let path = cache_path.as_ref();
        if let Ok(text) = std::fs::read_to_string(path) {
            if let Ok(file) = serde_json::from_str::<RegistryFile>(&text) {
                if file.version == REGISTRY_VERSION {
                    let mut entries = HashMap::with_capacity(file.entries.len());
                    let mut all_ok = true;
                    for cert in file.entries {
                        if cert.status != CertificateStatus::ProvenUnsat {
                            all_ok = false;
                            break;
                        }
                        let expected_sha = template_smt_sha256(cert.template);
                        if cert.smt_sha256 != expected_sha || cert.smt_sha256.len() != 64 {
                            all_ok = false;
                            break;
                        }
                        if entries.insert(cert.template, cert).is_some() {
                            all_ok = false;
                            break;
                        }
                    }
                    if all_ok && entries.len() == RuleTemplateId::all_templates().len() {
                        let mut reg = Self {
                            entries,
                            fast_entries: Vec::new(),
                        };
                        reg.rebuild_fast();
                        return Ok(reg);
                    }
                }
            }
        }
        let reg = Self::prove_all()?;
        reg.save_cache(path)?;
        Ok(reg)
    }

    pub fn save_cache(&self, cache_path: impl AsRef<Path>) -> Result<(), String> {
        let path = cache_path.as_ref();
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent).map_err(|e| format!("mkdir cache: {e}"))?;
            }
        }
        let mut entries: Vec<RuleCertificate> = self.entries.values().cloned().collect();
        entries.sort_by(|a, b| a.template.cmp(&b.template));
        let file = RegistryFile {
            version: REGISTRY_VERSION,
            entries,
        };
        let json = serde_json::to_string_pretty(&file).map_err(|e| format!("encode cache: {e}"))?;
        std::fs::write(path, json).map_err(|e| format!("write cache: {e}"))?;
        Ok(())
    }

    pub fn get(&self, template: RuleTemplateId) -> Option<&RuleCertificate> {
        self.entries.get(&template)
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
}

// ---------------------------------------------------------------------------
// Runtime kernel witnesses / O(1) deterministic checker (<100 us)
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DomainWitness {
    pub bits: u8,
    pub value: u64,
    pub mask: u64,
    pub lo: i64,
    pub hi: i64,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct RewriteWitness {
    pub template: RuleTemplateId,
    pub block: String,
    pub op: String,
    pub operands: Vec<String>,
    pub result: Option<String>,
    pub divisor: Option<u64>,
    pub shift: Option<u8>,
    pub range_a: Option<(i64, i64)>,
    pub range_b: Option<(i64, i64)>,
    pub tnum_a: Option<(u64, u64)>,
    pub mask: Option<u64>,
    pub bits: Option<u8>,
    pub replacement_ops: Vec<String>,
    pub peephole_rule: Option<String>,
    pub const_a: Option<i64>,
    pub const_b: Option<i64>,
    pub expr_a: Option<DomainWitness>,
    pub expr_b: Option<DomainWitness>,
    pub cmp_cc: Option<String>,
    pub decided: Option<bool>,
    pub canonical: Option<String>,
    pub duplicate: Option<String>,
    pub flags: Option<String>,
    pub same_key: Option<bool>,
    pub barrier_free: Option<bool>,
    pub same_block: Option<bool>,
}

impl RewriteWitness {
    pub fn new(template: RuleTemplateId) -> Self {
        Self {
            template,
            ..Default::default()
        }
    }
}

#[inline(always)]
fn op_base(op: &str) -> &str {
    op.split('.').next().unwrap_or(op)
}

#[inline(always)]
fn is_64bit_op(op: &str) -> bool {
    match op.rsplit_once('.') {
        Some((_, suf)) => suf == "i64",
        None => true,
    }
}

#[inline(always)]
fn expected_signed_div_ops(k: u8) -> &'static [&'static str] {
    if k == 1 {
        &["iconst", "iconst", "ushr", "iadd", "sshr"]
    } else {
        &["iconst", "sshr", "iconst", "ushr", "iconst", "iadd", "sshr"]
    }
}

#[inline(always)]
fn expected_signed_rem_ops(k: u8) -> &'static [&'static str] {
    if k == 1 {
        &["iconst", "iconst", "ushr", "iadd", "sshr", "ishl", "isub"]
    } else {
        &[
            "iconst", "sshr", "iconst", "ushr", "iconst", "iadd", "sshr", "ishl", "isub",
        ]
    }
}

#[inline(always)]
fn ops_eq(w: &RewriteWitness, expected: &[&str]) -> bool {
    w.replacement_ops.len() == expected.len()
        && w.replacement_ops
            .iter()
            .zip(expected)
            .all(|(a, b)| a.as_str() == *b)
}

#[inline(always)]
fn valid_domain(d: &DomainWitness) -> bool {
    (d.bits == 32 || d.bits == 64)
        && (d.value & d.mask) == 0
        && d.lo <= d.hi
        && if d.bits == 32 {
            let wmask = u32::MAX as u64;
            (d.value & !wmask) == 0 && (d.mask & !wmask) == 0
        } else {
            true
        }
}

fn tnum_signed_range_bits(value: u64, mask: u64, bits: u8) -> (i64, i64) {
    if bits == 64 {
        let umin = value;
        let umax = value | mask;
        let sign = 1u64 << 63;
        if (mask & sign) != 0 {
            (i64::MIN, i64::MAX)
        } else if (value & sign) != 0 {
            (
                (umin as i128 - (1i128 << 64)) as i64,
                (umax as i128 - (1i128 << 64)) as i64,
            )
        } else {
            (umin as i64, umax as i64)
        }
    } else {
        let m = if bits >= 64 { u64::MAX } else { (1u64 << bits) - 1 };
        let v = value & m;
        let mk = mask & m;
        let lo_u = v;
        let hi_u = v | mk;
        let sign = 1u64 << (bits - 1);
        if (mk & sign) != 0 {
            (-(1i64 << (bits - 1)), (1i64 << (bits - 1)) - 1)
        } else if (v & sign) != 0 {
            (
                (lo_u as i128 - (1i128 << bits)) as i64,
                (hi_u as i128 - (1i128 << bits)) as i64,
            )
        } else {
            (lo_u as i64, hi_u as i64)
        }
    }
}

fn dom_signed_range_bits(d: &DomainWitness) -> (i64, i64) {
    if d.bits == 64 {
        (d.lo, d.hi)
    } else {
        tnum_signed_range_bits(d.value, d.mask, d.bits)
    }
}

fn dom_unsigned_range_bits(d: &DomainWitness) -> (u64, u64) {
    let m = if d.bits >= 64 {
        u64::MAX
    } else {
        (1u64 << d.bits) - 1
    };
    let t_lo = d.value & m;
    let t_hi = (d.value | d.mask) & m;
    if d.bits == 64 {
        let (r_lo, r_hi) = if d.lo >= 0 {
            (d.lo as u64, d.hi as u64)
        } else if d.hi < 0 {
            (d.lo as u64, d.hi as u64)
        } else {
            (0u64, u64::MAX)
        };
        (t_lo.max(r_lo), t_hi.min(r_hi))
    } else {
        (t_lo, t_hi)
    }
}

/// Deterministic 64-bit tnum+range compare decision matching the proven Z3 theorem.
fn kernel_prove_cmp(da: &DomainWitness, db: &DomainWitness, cc: &str) -> Option<bool> {
    let bits = da.bits;
    if bits != db.bits {
        return None;
    }
    let wmask = if bits >= 64 {
        u64::MAX
    } else {
        (1u64 << bits) - 1
    };
    let ta_v = da.value & wmask;
    let ta_m = da.mask & wmask;
    let tb_v = db.value & wmask;
    let tb_m = db.mask & wmask;
    if cc == "eq" || cc == "ne" {
        let mut conflict = ((ta_v ^ tb_v) & !(ta_m | tb_m) & wmask) != 0;
        let must_equal = ta_m == 0 && tb_m == 0 && ta_v == tb_v;
        if !conflict {
            if bits == 64 {
                if da.hi < db.lo || db.hi < da.lo {
                    conflict = true;
                }
            } else {
                let (a_lo, a_hi) = tnum_signed_range_bits(ta_v, ta_m, bits);
                let (b_lo, b_hi) = tnum_signed_range_bits(tb_v, tb_m, bits);
                if a_hi < b_lo || b_hi < a_lo {
                    conflict = true;
                }
            }
        }
        let res = if must_equal {
            true
        } else if conflict {
            false
        } else {
            return None;
        };
        return Some(if cc == "eq" { res } else { !res });
    }
    if cc.starts_with('s') {
        let (a_lo, a_hi) = dom_signed_range_bits(da);
        let (b_lo, b_hi) = dom_signed_range_bits(db);
        if a_hi < b_lo {
            return Some(matches!(cc, "slt" | "sle"));
        }
        if a_lo > b_hi {
            return Some(!matches!(cc, "slt" | "sle"));
        }
        let out = match cc {
            "slt" => {
                if a_hi < b_lo {
                    Some(true)
                } else if a_lo >= b_hi {
                    Some(false)
                } else {
                    None
                }
            }
            "sle" => {
                if a_hi <= b_lo {
                    Some(true)
                } else if a_lo > b_hi {
                    Some(false)
                } else {
                    None
                }
            }
            "sgt" => {
                if a_lo > b_hi {
                    Some(true)
                } else if a_hi <= b_lo {
                    Some(false)
                } else {
                    None
                }
            }
            "sge" => {
                if a_lo >= b_hi {
                    Some(true)
                } else if a_hi < b_lo {
                    Some(false)
                } else {
                    None
                }
            }
            _ => None,
        };
        return out;
    }
    if cc.starts_with('u') {
        let (a_lo, a_hi) = dom_unsigned_range_bits(da);
        let (b_lo, b_hi) = dom_unsigned_range_bits(db);
        if a_lo > a_hi || b_lo > b_hi {
            return None;
        }
        let out = match cc {
            "ult" => {
                if a_hi < b_lo {
                    Some(true)
                } else if a_lo >= b_hi {
                    Some(false)
                } else {
                    None
                }
            }
            "ule" => {
                if a_hi <= b_lo {
                    Some(true)
                } else if a_lo > b_hi {
                    Some(false)
                } else {
                    None
                }
            }
            "ugt" => {
                if a_lo > b_hi {
                    Some(true)
                } else if a_hi <= b_lo {
                    Some(false)
                } else {
                    None
                }
            }
            "uge" => {
                if a_lo >= b_hi {
                    Some(true)
                } else if a_hi < b_lo {
                    Some(false)
                } else {
                    None
                }
            }
            _ => None,
        };
        return out;
    }
    None
}

/// Deterministic `<100 us` certificate kernel: no Z3, no hashing, O(1).
#[inline(always)]
pub fn verify_rewrite_certificate(registry: &CertificateRegistry, witness: &RewriteWitness) -> bool {
    let fast_lookup = match template_index(witness.template) {
        Some(idx) => registry.fast_entries.get(idx),
        None => return false,
    };
    let cert = match fast_lookup {
        Some(Some(c)) => c,
        Some(None) => return false,
        None => match registry.entries.get(&witness.template) {
            Some(c) => c,
            None => return false,
        },
    };
    if cert.status != CertificateStatus::ProvenUnsat
        || cert.template != witness.template
        || cert.smt_sha256.len() != 64
        || !cert.smt_sha256.bytes().all(|b| b.is_ascii_hexdigit())
    {
        return false;
    }
    let base = op_base(&witness.op);
    match witness.template {
        RuleTemplateId::SignedPow2Sdiv(k) => {
            k >= 1
                && k <= 62
                && is_64bit_op(&witness.op)
                && base == "sdiv"
                && witness.divisor == Some(1u64 << k)
                && witness.shift == Some(k)
                && witness.range_a.is_none()
                && ops_eq(witness, expected_signed_div_ops(k))
                && witness.operands.len() == 1
                && !witness.operands[0].is_empty()
        }
        RuleTemplateId::SignedPow2Srem(k) => {
            k >= 1
                && k <= 62
                && is_64bit_op(&witness.op)
                && base == "srem"
                && witness.divisor == Some(1u64 << k)
                && witness.shift == Some(k)
                && witness.range_a.is_none()
                && ops_eq(witness, expected_signed_rem_ops(k))
                && witness.operands.len() == 1
                && !witness.operands[0].is_empty()
        }
        RuleTemplateId::NonNegPow2Sdiv(k) => {
            let range_ok = witness
                .range_a
                .map(|(lo, hi)| lo >= 0 && lo <= hi)
                .unwrap_or(false);
            k >= 1
                && k <= 62
                && is_64bit_op(&witness.op)
                && base == "sdiv"
                && witness.divisor == Some(1u64 << k)
                && witness.shift == Some(k)
                && range_ok
                && ops_eq(witness, &["iconst", "ushr"])
                && witness.operands.len() == 1
                && !witness.operands[0].is_empty()
        }
        RuleTemplateId::NonNegPow2Srem(k) => {
            let range_ok = witness
                .range_a
                .map(|(lo, hi)| lo >= 0 && lo <= hi)
                .unwrap_or(false);
            k >= 1
                && k <= 62
                && is_64bit_op(&witness.op)
                && base == "srem"
                && witness.divisor == Some(1u64 << k)
                && witness.shift == Some(k)
                && range_ok
                && ops_eq(witness, &["iconst", "band"])
                && witness.operands.len() == 1
                && !witness.operands[0].is_empty()
        }
        RuleTemplateId::OvfElimSadd => {
            let Some((la, ha)) = witness.range_a else {
                return false;
            };
            let Some((lb, hb)) = witness.range_b else {
                return false;
            };
            let lo = la as i128 + lb as i128;
            let hi = ha as i128 + hb as i128;
            base == "sadd_overflow"
                && is_64bit_op(&witness.op)
                && witness.operands.len() == 2
                && lo >= i64::MIN as i128
                && hi <= i64::MAX as i128
                && ops_eq(witness, &["iadd", "iconst"])
        }
        RuleTemplateId::OvfElimSsub => {
            let Some((la, ha)) = witness.range_a else {
                return false;
            };
            let Some((lb, hb)) = witness.range_b else {
                return false;
            };
            let lo = la as i128 - hb as i128;
            let hi = ha as i128 - lb as i128;
            base == "ssub_overflow"
                && is_64bit_op(&witness.op)
                && witness.operands.len() == 2
                && lo >= i64::MIN as i128
                && hi <= i64::MAX as i128
                && ops_eq(witness, &["isub", "iconst"])
        }
        RuleTemplateId::OvfElimSmul => {
            let Some((la, ha)) = witness.range_a else {
                return false;
            };
            let Some((lb, hb)) = witness.range_b else {
                return false;
            };
            let p1 = la as i128 * lb as i128;
            let p2 = la as i128 * hb as i128;
            let p3 = ha as i128 * lb as i128;
            let p4 = ha as i128 * hb as i128;
            let lo = p1.min(p2).min(p3).min(p4);
            let hi = p1.max(p2).max(p3).max(p4);
            base == "smul_overflow"
                && is_64bit_op(&witness.op)
                && witness.operands.len() == 2
                && lo >= i64::MIN as i128
                && hi <= i64::MAX as i128
                && ops_eq(witness, &["imul", "iconst"])
        }
        RuleTemplateId::TnumRedundantBand => {
            let bits = witness.bits.unwrap_or(64);
            if bits != 32 && bits != 64 {
                return false;
            }
            let wmask = if bits == 32 { u32::MAX as u64 } else { u64::MAX };
            let Some((tv, tm)) = witness.tnum_a else {
                return false;
            };
            let Some(m) = witness.mask else {
                return false;
            };
            let op_ok = match base {
                "band" => ((tv | tm) & (!m & wmask)) == 0,
                "bor" => (m & !tv & wmask) == 0,
                _ => false,
            };
            (base == "band" || base == "bor")
                && witness.operands.len() == 2
                && (tv & tm) == 0
                && (tv & !wmask) == 0
                && (tm & !wmask) == 0
                && m != 0
                && (m & !wmask) == 0
                && m != wmask
                && op_ok
                && ops_eq(witness, &["alias"])
        }
        RuleTemplateId::TnumDecidedIcmp => {
            let (Some(da), Some(db)) = (witness.expr_a, witness.expr_b) else {
                return false;
            };
            if da.bits != 64 || db.bits != 64 || !valid_domain(&da) || !valid_domain(&db) {
                return false;
            }
            let Some(cc) = witness.cmp_cc.as_deref() else {
                return false;
            };
            let Some(decided) = witness.decided else {
                return false;
            };
            if !matches!(
                cc,
                "eq" | "ne" | "slt" | "sle" | "sgt" | "sge" | "ult" | "ule" | "ugt" | "uge"
            ) {
                return false;
            }
            let is_icmp_or_brif = base == "icmp" || base == "brif";
            if !is_icmp_or_brif {
                return false;
            }
            if !(ops_eq(witness, &["iconst"]) || ops_eq(witness, &["jump"])) {
                return false;
            }
            kernel_prove_cmp(&da, &db, cc) == Some(decided)
        }
        RuleTemplateId::PeepholeAddZero => {
            let rule_ok = match (base, witness.peephole_rule.as_deref()) {
                ("iadd", Some("iadd_zero")) => {
                    witness.const_a == Some(0) || witness.const_b == Some(0)
                }
                ("isub", Some("isub_zero")) => witness.const_b == Some(0),
                _ => false,
            };
            rule_ok
                && witness.operands.len() == 2
                && ops_eq(witness, &["alias"])
        }
        RuleTemplateId::PeepholeMulPow2 => {
            let bits = witness.bits.unwrap_or(64);
            if bits != 32 && bits != 64 {
                return false;
            }
            let max_k = if bits == 32 { 30 } else { 62 };
            let Some(k) = witness.shift else {
                return false;
            };
            if k < 1 || k > max_k || base != "imul" {
                return false;
            }
            let c = 1i64 << k;
            let const_ok = witness.const_a == Some(c) || witness.const_b == Some(c);
            const_ok
                && witness.peephole_rule.as_deref() == Some("imul_pow2_to_ishl")
                && ops_eq(witness, &["iconst", "ishl"])
                && witness.operands.len() == 2
        }
        RuleTemplateId::PeepholeSameArmSelect => {
            base == "select"
                && witness.peephole_rule.as_deref() == Some("select_same_arm")
                && witness.operands.len() == 3
                && !witness.operands[1].is_empty()
                && witness.operands[1] == witness.operands[2]
                && ops_eq(witness, &["alias"])
        }
        RuleTemplateId::IntraBlockNotrapLoadCse => {
            let op_ok = base == "load" || base == "uload32" || base == "uload16" || base == "uload8";
            let flags_ok = witness
                .flags
                .as_deref()
                .map(|f| f.split_whitespace().any(|t| t == "notrap"))
                .unwrap_or(false);
            let Some(canon) = witness.canonical.as_deref() else {
                return false;
            };
            let Some(dup) = witness.duplicate.as_deref() else {
                return false;
            };
            op_ok
                && flags_ok
                && !canon.is_empty()
                && !dup.is_empty()
                && canon != dup
                && witness.same_key == Some(true)
                && witness.barrier_free == Some(true)
                && witness.same_block == Some(true)
                && ops_eq(witness, &["replace_uses"])
        }
    }
}

/// Detailed wrapper returning a diagnostic message on rejection.
pub fn check_rewrite_certificate(
    registry: &CertificateRegistry,
    witness: &RewriteWitness,
) -> Result<(), String> {
    if verify_rewrite_certificate(registry, witness) {
        Ok(())
    } else {
        Err(format!(
            "invalid or forged rewrite witness for {}",
            witness.template
        ))
    }
}

/// A canonical valid sample witness per template, used by `prove-certs` to
/// benchmark the `<100 us` kernel check.
pub fn sample_witness(template: RuleTemplateId) -> RewriteWitness {
    let mut w = RewriteWitness::new(template);
    w.block = "block0".into();
    w.operands = vec!["v0".into()];
    w.result = Some("v1".into());
    match template {
        RuleTemplateId::SignedPow2Sdiv(k) => {
            w.op = "sdiv.i64".into();
            w.operands = vec!["v0".into()];
            w.divisor = Some(1u64 << k);
            w.shift = Some(k);
            w.replacement_ops = expected_signed_div_ops(k)
                .iter()
                .map(|s| s.to_string())
                .collect();
        }
        RuleTemplateId::SignedPow2Srem(k) => {
            w.op = "srem.i64".into();
            w.operands = vec!["v0".into()];
            w.divisor = Some(1u64 << k);
            w.shift = Some(k);
            w.replacement_ops = expected_signed_rem_ops(k)
                .iter()
                .map(|s| s.to_string())
                .collect();
        }
        RuleTemplateId::NonNegPow2Sdiv(k) => {
            w.op = "sdiv.i64".into();
            w.operands = vec!["v0".into()];
            w.divisor = Some(1u64 << k);
            w.shift = Some(k);
            w.range_a = Some((0, 1024));
            w.replacement_ops = vec!["iconst".into(), "ushr".into()];
        }
        RuleTemplateId::NonNegPow2Srem(k) => {
            w.op = "srem.i64".into();
            w.operands = vec!["v0".into()];
            w.divisor = Some(1u64 << k);
            w.shift = Some(k);
            w.range_a = Some((0, 1024));
            w.replacement_ops = vec!["iconst".into(), "band".into()];
        }
        RuleTemplateId::OvfElimSadd => {
            w.op = "sadd_overflow.i64".into();
            w.operands = vec!["v0".into(), "v1".into()];
            w.range_a = Some((0, 100));
            w.range_b = Some((0, 100));
            w.replacement_ops = vec!["iadd".into(), "iconst".into()];
        }
        RuleTemplateId::OvfElimSsub => {
            w.op = "ssub_overflow.i64".into();
            w.operands = vec!["v0".into(), "v1".into()];
            w.range_a = Some((0, 100));
            w.range_b = Some((0, 100));
            w.replacement_ops = vec!["isub".into(), "iconst".into()];
        }
        RuleTemplateId::OvfElimSmul => {
            w.op = "smul_overflow.i64".into();
            w.operands = vec!["v0".into(), "v1".into()];
            w.range_a = Some((0, 100));
            w.range_b = Some((0, 100));
            w.replacement_ops = vec!["imul".into(), "iconst".into()];
        }
        RuleTemplateId::TnumRedundantBand => {
            w.op = "band.i64".into();
            w.operands = vec!["v0".into(), "v1".into()];
            w.tnum_a = Some((0, 0xffff_ffff));
            w.mask = Some(0xffff_ffff);
            w.bits = Some(64);
            w.replacement_ops = vec!["alias".into()];
        }
        RuleTemplateId::TnumDecidedIcmp => {
            w.op = "icmp".into();
            w.operands = vec!["v0".into(), "v1".into()];
            w.expr_a = Some(DomainWitness {
                bits: 64,
                value: 0,
                mask: 0xff,
                lo: 0,
                hi: 255,
            });
            w.expr_b = Some(DomainWitness {
                bits: 64,
                value: 1000,
                mask: 0,
                lo: 1000,
                hi: 1000,
            });
            w.cmp_cc = Some("slt".into());
            w.decided = Some(true);
            w.replacement_ops = vec!["iconst".into()];
        }
        RuleTemplateId::PeepholeAddZero => {
            w.op = "iadd.i64".into();
            w.operands = vec!["v0".into(), "v1".into()];
            w.peephole_rule = Some("iadd_zero".into());
            w.const_a = Some(0);
            w.replacement_ops = vec!["alias".into()];
        }
        RuleTemplateId::PeepholeMulPow2 => {
            w.op = "imul.i64".into();
            w.operands = vec!["v0".into(), "v1".into()];
            w.peephole_rule = Some("imul_pow2_to_ishl".into());
            w.const_b = Some(8);
            w.shift = Some(3);
            w.bits = Some(64);
            w.replacement_ops = vec!["iconst".into(), "ishl".into()];
        }
        RuleTemplateId::PeepholeSameArmSelect => {
            w.op = "select".into();
            w.operands = vec!["v0".into(), "v1".into(), "v1".into()];
            w.peephole_rule = Some("select_same_arm".into());
            w.replacement_ops = vec!["alias".into()];
        }
        RuleTemplateId::IntraBlockNotrapLoadCse => {
            w.op = "load.i64".into();
            w.operands = vec!["v0".into()];
            w.canonical = Some("v1".into());
            w.duplicate = Some("v3".into());
            w.flags = Some("notrap aligned".into());
            w.same_key = Some(true);
            w.barrier_free = Some(true);
            w.same_block = Some(true);
            w.replacement_ops = vec!["replace_uses".into()];
        }
    }
    w
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sha256_known_vector() {
        assert_eq!(
            sha256_hex(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
    }
}
