//! Fast parallel Rust-native Cranelift CLIF v5 superoptimizer.
//!
//! Implements the high-value zero-regression `BALANCED_V5` pass pipeline:
//! select diamond folding, dominated/global tag propagation, Linux eBPF tnum +
//! signed Range analysis, range-proven overflow elimination, exact 64-bit signed
//! power-of-two div/rem replacement, intra-block notrap load CSE, trampoline
//! threading + superblock merging, algebraic peepholes and dead pruning.
//!
//! The batch JSONL driver is parallelised with a dynamic work-stealing queue
//! over `std::thread` workers.

use crate::clif_certs::{DomainWitness, RewriteWitness, RuleTemplateId};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::io::{BufWriter, Write};
use std::path::Path;
use std::time::Instant;

// ---------------------------------------------------------------------------
// Configuration / JSONL records / stats
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct ClifOptConfig {
    pub select: bool,
    pub tag_prop: bool,
    pub loop_hoist: bool,
    pub pow2: bool,
    pub load_cse: bool,
    pub xblock_load_cse: bool,
    pub licm: bool,
    pub ovf_elim: bool,
    pub dead_prune: bool,
    pub signed_pow2: bool,
    pub superblock: bool,
    pub peephole: bool,
    pub tnum: bool,
    pub sbbv: bool,
    pub max_passes: usize,
}

impl Default for ClifOptConfig {
    fn default() -> Self {
        // BALANCED_V5: licm=false, xblock_load_cse=false, everything else true.
        Self {
            select: true,
            tag_prop: true,
            loop_hoist: true,
            pow2: true,
            load_cse: true,
            xblock_load_cse: false,
            licm: false,
            ovf_elim: true,
            dead_prune: true,
            signed_pow2: true,
            superblock: true,
            peephole: true,
            tnum: true,
            sbbv: true,
            max_passes: 4,
        }
    }
}

impl ClifOptConfig {
    pub fn all_disabled(&self) -> bool {
        !(self.select
            || self.tag_prop
            || self.loop_hoist
            || self.pow2
            || self.load_cse
            || self.xblock_load_cse
            || self.licm
            || self.ovf_elim
            || self.dead_prune
            || self.signed_pow2
            || self.superblock
            || self.peephole
            || self.tnum
            || self.sbbv)
    }
}

fn is_zero_u64(v: &u64) -> bool {
    *v == 0
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct RewriteAction {
    pub kind: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub rule: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub block: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    #[serde(default, skip_serializing_if = "is_zero_u64")]
    pub branches_removed: u64,
    #[serde(default, skip_serializing_if = "is_zero_u64")]
    pub loads_removed: u64,
    #[serde(default, skip_serializing_if = "is_zero_u64")]
    pub tag_checks_removed: u64,
    #[serde(default, skip_serializing_if = "is_zero_u64")]
    pub overflow_checks_eliminated: u64,
    #[serde(default, skip_serializing_if = "is_zero_u64")]
    pub pow2_div_rem: u64,
    #[serde(default, skip_serializing_if = "is_zero_u64")]
    pub signed_pow2_div_rem: u64,
    #[serde(default, skip_serializing_if = "is_zero_u64")]
    pub superblock_merges: u64,
    #[serde(default, skip_serializing_if = "is_zero_u64")]
    pub trampolines_threaded: u64,
    #[serde(default, skip_serializing_if = "is_zero_u64")]
    pub peepholes: u64,
    #[serde(default, skip_serializing_if = "is_zero_u64")]
    pub tnum_folds: u64,
    #[serde(default, skip_serializing_if = "is_zero_u64")]
    pub tnum_mask_elim: u64,
    #[serde(default, skip_serializing_if = "is_zero_u64")]
    pub dead_instructions_removed: u64,
    #[serde(default, skip_serializing_if = "is_zero_u64")]
    pub cold_blocks_removed: u64,
    #[serde(default, skip_serializing_if = "is_zero_u64")]
    pub blocks_removed: u64,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub extra: BTreeMap<String, serde_json::Value>,
}

impl RewriteAction {
    pub fn new(kind: &str) -> Self {
        Self {
            kind: kind.to_string(),
            ..Default::default()
        }
    }
    pub fn rule(mut self, rule: &str) -> Self {
        self.rule = Some(rule.to_string());
        self
    }
    pub fn block(mut self, block: &str) -> Self {
        self.block = Some(block.to_string());
        self
    }
    pub fn description(mut self, desc: impl Into<String>) -> Self {
        self.description = Some(desc.into());
        self
    }
    pub fn extra(mut self, key: &str, value: serde_json::Value) -> Self {
        self.extra.insert(key.to_string(), value);
        self
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ClifInputRecord {
    #[serde(default)]
    pub fn_id: serde_json::Value,
    #[serde(default)]
    pub name: String,
    #[serde(default)]
    pub clif_hash: String,
    pub clif_ir: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ClifRewriteRecord {
    pub fn_id: serde_json::Value,
    pub name: String,
    pub clif_hash: String,
    pub clif_ir: String,
    pub rewrites_applied: Vec<RewriteAction>,
    pub branches_removed: u64,
    pub loads_removed: u64,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct ClifRewriteOutcome {
    pub clif_ir: String,
    pub rewrites_applied: Vec<RewriteAction>,
    pub branches_removed: u64,
    pub loads_removed: u64,
    #[serde(default)]
    pub witnesses: Vec<RewriteWitness>,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct ClifRewriteStats {
    pub records: u64,
    pub functions_rewritten: u64,
    pub branches_removed: u64,
    pub loads_removed: u64,
    pub rewrites_total: u64,
    #[serde(default)]
    pub kind_counts: BTreeMap<String, u64>,
    #[serde(default)]
    pub tag_checks_removed: u64,
    #[serde(default)]
    pub overflow_checks_eliminated: u64,
    #[serde(default)]
    pub pow2_div_rem: u64,
    #[serde(default)]
    pub signed_pow2_div_rem: u64,
    #[serde(default)]
    pub superblock_merges: u64,
    #[serde(default)]
    pub trampolines_threaded: u64,
    #[serde(default)]
    pub peepholes: u64,
    #[serde(default)]
    pub tnum_folds: u64,
    #[serde(default)]
    pub tnum_mask_elim: u64,
    #[serde(default)]
    pub dead_instructions_removed: u64,
    #[serde(default)]
    pub cold_blocks_removed: u64,
    #[serde(default)]
    pub blocks_removed: u64,
    #[serde(default)]
    pub cert_witnesses_total: u64,
    #[serde(default)]
    pub cert_witnesses_verified: u64,
    #[serde(default)]
    pub elapsed_ms: f64,
    #[serde(default)]
    pub input_bytes: u64,
    #[serde(default)]
    pub output_bytes: u64,
}

impl ClifRewriteStats {
    pub fn add_action(&mut self, a: &RewriteAction) {
        *self.kind_counts.entry(a.kind.clone()).or_insert(0) += 1;
        self.rewrites_total += 1;
        self.branches_removed += a.branches_removed;
        self.loads_removed += a.loads_removed;
        self.tag_checks_removed += a.tag_checks_removed;
        self.overflow_checks_eliminated += a.overflow_checks_eliminated;
        self.pow2_div_rem += a.pow2_div_rem;
        self.signed_pow2_div_rem += a.signed_pow2_div_rem;
        self.superblock_merges += a.superblock_merges;
        self.trampolines_threaded += a.trampolines_threaded;
        self.peepholes += a.peepholes;
        self.tnum_folds += a.tnum_folds;
        self.tnum_mask_elim += a.tnum_mask_elim;
        self.dead_instructions_removed += a.dead_instructions_removed;
        self.cold_blocks_removed += a.cold_blocks_removed;
        self.blocks_removed += a.blocks_removed;
    }
}

// ---------------------------------------------------------------------------
// Token / integer helpers (no regex anywhere)
// ---------------------------------------------------------------------------

#[inline]
fn is_ident_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

#[inline]
fn is_value_token_raw(s: &str) -> bool {
    let b = s.as_bytes();
    b.len() > 1 && b[0] == b'v' && b[1..].iter().all(|c| c.is_ascii_digit())
}

#[inline]
fn is_value_token_full(s: &str) -> bool {
    is_value_token_raw(s.trim())
}

#[inline]
pub fn parse_v_id(s: &str) -> Option<u32> {
    let b = s.trim().as_bytes();
    if b.len() < 2 || b[0] != b'v' {
        return None;
    }
    let mut v: u32 = 0;
    for &c in &b[1..] {
        if !c.is_ascii_digit() {
            return None;
        }
        v = v.checked_mul(10)?.checked_add((c - b'0') as u32)?;
    }
    Some(v)
}

fn for_each_value_token<F: FnMut(&str)>(text: &str, mut f: F) {
    let bytes = text.as_bytes();
    let n = bytes.len();
    let mut i = 0;
    while i < n {
        if bytes[i] == b'v' {
            let prev_ok = i == 0 || !is_ident_byte(bytes[i - 1]);
            if prev_ok {
                let mut j = i + 1;
                while j < n && bytes[j].is_ascii_digit() {
                    j += 1;
                }
                let after_ok = j >= n || !is_ident_byte(bytes[j]);
                if j > i + 1 && after_ok {
                    f(&text[i..j]);
                    i = j;
                    continue;
                }
            }
        }
        i += 1;
    }
}

fn value_tokens(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    for_each_value_token(text, |t| out.push(t.to_string()));
    out
}

fn replace_value_tokens(text: &str, mapping: &HashMap<String, String>) -> String {
    if mapping.is_empty() || !text.contains('v') {
        return text.to_string();
    }
    let bytes = text.as_bytes();
    let n = bytes.len();
    let mut out = Vec::with_capacity(n);
    let mut i = 0;
    while i < n {
        if bytes[i] == b'v' {
            let prev_ok = i == 0 || !is_ident_byte(bytes[i - 1]);
            if prev_ok {
                let mut j = i + 1;
                while j < n && bytes[j].is_ascii_digit() {
                    j += 1;
                }
                let after_ok = j >= n || !is_ident_byte(bytes[j]);
                if j > i + 1 && after_ok {
                    let tok = &text[i..j];
                    if let Some(rep) = mapping.get(tok) {
                        out.extend_from_slice(rep.as_bytes());
                    } else {
                        out.extend_from_slice(tok.as_bytes());
                    }
                    i = j;
                    continue;
                }
            }
        }
        out.push(bytes[i]);
        i += 1;
    }
    String::from_utf8(out).unwrap_or_else(|_| text.to_string())
}

fn replace_value_tokens_if_changed(
    text: &str,
    mapping: &HashMap<String, String>,
) -> Option<String> {
    if mapping.is_empty() || !text.contains('v') {
        return None;
    }
    let bytes = text.as_bytes();
    let n = bytes.len();
    let mut out: Option<String> = None;
    let mut copied = 0usize;
    let mut i = 0usize;
    while i < n {
        if bytes[i] == b'v' {
            let prev_ok = i == 0 || !is_ident_byte(bytes[i - 1]);
            if prev_ok {
                let mut j = i + 1;
                while j < n && bytes[j].is_ascii_digit() {
                    j += 1;
                }
                let after_ok = j >= n || !is_ident_byte(bytes[j]);
                if j > i + 1 && after_ok {
                    let tok = &text[i..j];
                    if let Some(rep) = mapping.get(tok) {
                        let buf = out.get_or_insert_with(|| String::with_capacity(n + 16));
                        buf.push_str(&text[copied..i]);
                        buf.push_str(rep);
                        copied = j;
                    }
                    i = j;
                    continue;
                }
            }
        }
        i += 1;
    }
    if let Some(mut buf) = out {
        buf.push_str(&text[copied..]);
        Some(buf)
    } else {
        None
    }
}

fn maybe_replace_values_in_raw(
    raw: &str,
    mapping: &HashMap<String, String>,
) -> Option<String> {
    if mapping.is_empty() || !raw.contains('v') {
        return None;
    }
    if mapping.len() <= 8 && !mapping.keys().any(|k| raw.contains(k.as_str())) {
        return None;
    }
    if let Some(pos) = raw.find(';') {
        let code_new = replace_value_tokens_if_changed(&raw[..pos], mapping)?;
        let mut out = code_new;
        out.push_str(&raw[pos..]);
        Some(out)
    } else {
        replace_value_tokens_if_changed(raw, mapping)
    }
}

fn replace_values_in_raw(raw: &str, mapping: &HashMap<String, String>) -> String {
    if mapping.is_empty() || !raw.contains('v') {
        return raw.to_string();
    }
    if let Some(pos) = raw.find(';') {
        let mut out = replace_value_tokens(&raw[..pos], mapping);
        out.push_str(&raw[pos..]);
        out
    } else {
        replace_value_tokens(raw, mapping)
    }
}

fn code_comment_split(raw: &str) -> (&str, &str) {
    if let Some(pos) = raw.find(';') {
        (&raw[..pos], &raw[pos..])
    } else {
        (raw, "")
    }
}

fn parse_int_imm(raw: &str) -> Option<i128> {
    let trimmed = raw.trim();
    let cleaned: String;
    let t: &str = if trimmed.contains('_') {
        cleaned = trimmed.chars().filter(|&c| c != '_').collect();
        cleaned.as_str()
    } else {
        trimmed
    };
    if t.is_empty() {
        return None;
    }
    let (neg, body) = if let Some(r) = t.strip_prefix('-') {
        (true, r)
    } else if let Some(r) = t.strip_prefix('+') {
        (false, r)
    } else {
        (false, t)
    };
    if body.is_empty() {
        return None;
    }
    let val = if let Some(h) = body.strip_prefix("0x").or_else(|| body.strip_prefix("0X")) {
        u128::from_str_radix(h, 16).ok()?
    } else if let Some(b) = body.strip_prefix("0b").or_else(|| body.strip_prefix("0B")) {
        u128::from_str_radix(b, 2).ok()?
    } else if let Some(o) = body.strip_prefix("0o").or_else(|| body.strip_prefix("0O")) {
        u128::from_str_radix(o, 8).ok()?
    } else {
        body.parse::<u128>().ok()?
    };
    let v = val as i128;
    Some(if neg { -v } else { v })
}

#[inline]
fn to_signed64(x: i128) -> i64 {
    (x as u128 as u64) as i64
}

fn split_top_level(text: &str, sep: char) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut depth: i32 = 0;
    for ch in text.chars() {
        match ch {
            '(' | '[' | '{' => {
                depth += 1;
                cur.push(ch);
            }
            ')' | ']' | '}' => {
                depth -= 1;
                cur.push(ch);
            }
            c if c == sep && depth == 0 => {
                out.push(cur.trim().to_string());
                cur.clear();
            }
            c => cur.push(c),
        }
    }
    out.push(cur.trim().to_string());
    out.retain(|s| !s.is_empty());
    out
}

fn parse_block_spec(spec: &str) -> (String, Vec<String>) {
    let s = spec.trim();
    if let Some(p) = s.find('(') {
        let label = s[..p].trim().to_string();
        let end = s.rfind(')').unwrap_or(s.len());
        let inner = if p + 1 <= end { &s[p + 1..end] } else { "" };
        if inner.trim().is_empty() {
            (label, Vec::new())
        } else {
            (label, split_top_level(inner, ','))
        }
    } else {
        (s.to_string(), Vec::new())
    }
}

// ---------------------------------------------------------------------------
// CLIF AST / exact text parser & serializer
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
pub struct ClifInst {
    pub raw: String,
    pub results: Vec<String>,
    pub opcode: String,
    pub operands: String,
    pub alias_target: Option<String>,
    pub is_alias: bool,
}

impl ClifInst {
    #[inline]
    pub fn op_base(&self) -> &str {
        match self.opcode.find('.') {
            Some(p) => &self.opcode[..p],
            None => &self.opcode,
        }
    }

    pub fn parse(raw_in: &str) -> Self {
        let raw = raw_in.to_string();
        let trimmed = raw_in.trim();
        if trimmed.is_empty() || trimmed.starts_with(';') {
            return Self::empty(raw);
        }
        let (code_part, _comment) = code_comment_split(trimmed);
        let code = code_part.trim_end();
        let mut results: Vec<String> = Vec::new();
        let mut rhs = code;
        // Value-result/alias instructions always start with `v`; terminators
        // and comments skip the `->` and `=` scans entirely.
        if code.as_bytes().first() == Some(&b'v') {
            if let Some(eq) = code.find('=') {
                let lhs = code[..eq].trim();
                if !lhs.is_empty() && lhs.starts_with('v') {
                    if lhs.contains(',') {
                        let parts: Vec<String> =
                            lhs.split(',').map(|t| t.trim().to_string()).collect();
                        if !parts.is_empty() && parts.iter().all(|t| is_value_token_full(t)) {
                            results = parts;
                            rhs = code[eq + 1..].trim();
                        }
                    } else if is_value_token_raw(lhs) {
                        results = vec![lhs.to_string()];
                        rhs = code[eq + 1..].trim();
                    }
                }
            }
            if results.is_empty() {
                // Alias line: `v12 -> v7`
                if let Some(apos) = code.find("->") {
                    let left = code[..apos].trim();
                    let right = code[apos + 2..].trim();
                    if is_value_token_full(left) && is_value_token_full(right) {
                        return Self {
                            raw,
                            results: vec![left.to_string()],
                            opcode: "alias".to_string(),
                            operands: String::new(),
                            alias_target: Some(right.to_string()),
                            is_alias: true,
                        };
                    }
                }
            }
        }
        if rhs.is_empty() {
            return Self {
                raw,
                results,
                opcode: String::new(),
                operands: String::new(),
                alias_target: None,
                is_alias: false,
            };
        }
        let (opcode, operands) = match rhs
            .as_bytes()
            .iter()
            .position(|b| b.is_ascii_whitespace())
        {
            Some(sp) => (rhs[..sp].to_string(), rhs[sp..].trim().to_string()),
            None => (rhs.to_string(), String::new()),
        };
        Self {
            raw,
            results,
            opcode,
            operands,
            alias_target: None,
            is_alias: false,
        }
    }

    fn empty(raw: String) -> Self {
        Self {
            raw,
            results: Vec::new(),
            opcode: String::new(),
            operands: String::new(),
            alias_target: None,
            is_alias: false,
        }
    }

    pub fn uses_values(&self) -> Vec<String> {
        if self.is_alias {
            return match &self.alias_target {
                Some(t) => vec![t.clone()],
                None => Vec::new(),
            };
        }
        if !self.operands.contains('v') {
            return Vec::new();
        }
        value_tokens(&self.operands)
    }

    pub fn comment(&self) -> &str {
        let raw = self.raw.as_str();
        if raw.starts_with(';') {
            return raw;
        }
        match raw.find(';') {
            Some(p) => &raw[p..],
            None => "",
        }
    }

    pub fn code(&self) -> &str {
        let raw = self.raw.as_str();
        if raw.starts_with(';') {
            return "";
        }
        match raw.find(';') {
            Some(p) => raw[..p].trim_end(),
            None => raw.trim_end(),
        }
    }

    pub fn with_code(&self, new_code: &str) -> Self {
        let mut raw = new_code.to_string();
        let c = self.comment();
        if !c.is_empty() {
            raw.push_str(c);
        }
        Self::parse(&raw)
    }
}

#[derive(Clone, Debug)]
pub struct ClifBlock {
    pub label: String,
    pub params: Vec<(String, String)>,
    pub cold: bool,
    pub header_raw: String,
    pub insts: Vec<ClifInst>,
}

impl ClifBlock {
    pub fn code_insts(&self) -> impl Iterator<Item = &ClifInst> {
        self.insts
            .iter()
            .filter(|i| !i.is_alias && !i.opcode.is_empty())
    }
    pub fn code_indices(&self) -> Vec<usize> {
        self.insts
            .iter()
            .enumerate()
            .filter(|(_, i)| !i.is_alias && !i.opcode.is_empty())
            .map(|(idx, _)| idx)
            .collect()
    }
    pub fn terminator_idx(&self) -> Option<usize> {
        for i in (0..self.insts.len()).rev() {
            let inst = &self.insts[i];
            if !inst.is_alias && !inst.opcode.is_empty() {
                return Some(i);
            }
        }
        None
    }
    pub fn terminator(&self) -> Option<&ClifInst> {
        self.terminator_idx().map(|i| &self.insts[i])
    }
    pub fn alias_insts(&self) -> impl Iterator<Item = &ClifInst> {
        self.insts.iter().filter(|i| i.is_alias)
    }
    pub fn param_names(&self) -> Vec<String> {
        self.params.iter().map(|(v, _)| v.clone()).collect()
    }
}

#[derive(Clone, Debug)]
pub struct ClifFunction {
    pub header_raw: String,
    pub preamble: Vec<String>,
    pub blocks: Vec<ClifBlock>,
    pub max_v: u32,
    pub versioned_headers: HashSet<String>,
}

impl ClifFunction {
    pub fn parse(clif_ir: &str) -> Result<Self, String> {
        let normalized;
        let text: &str = if clif_ir.contains("\r\n") {
            normalized = clif_ir.replace("\r\n", "\n");
            &normalized
        } else {
            clif_ir
        };
        let mut lines: Vec<&str> = text.split('\n').collect();
        while !lines.is_empty() && lines[0].trim().is_empty() {
            lines.remove(0);
        }
        while !lines.is_empty() && lines[lines.len() - 1].trim().is_empty() {
            lines.pop();
        }
        if lines.is_empty() {
            return Err("Empty CLIF IR".to_string());
        }
        let header = lines[0].trim();
        if !header.starts_with("function ") {
            return Err(format!(
                "CLIF IR does not start with function header: {header:?}"
            ));
        }
        let last = lines.len() - 1;
        if lines[last].trim() != "}" {
            return Err("CLIF IR missing closing `}`".to_string());
        }
        let mut preamble = Vec::new();
        let mut blocks: Vec<ClifBlock> = Vec::new();
        let mut cur: Option<usize> = None;
        let mut max_v = 0u32;
        for &raw_line in &lines[1..last] {
            if raw_line.is_empty() {
                continue;
            }
            let s: &str = if raw_line.starts_with(' ') {
                let bytes = raw_line.as_bytes();
                let last_b = *bytes.last().unwrap();
                if raw_line.starts_with("    ") && last_b != b' ' && last_b != b'\t' && last_b != b'\r'
                {
                    &raw_line[4..]
                } else {
                    raw_line.trim()
                }
            } else if raw_line.ends_with(' ') || raw_line.ends_with('\t') || raw_line.ends_with('\r') {
                raw_line.trim_end()
            } else {
                raw_line
            };
            if s.is_empty() {
                continue;
            }
            if s.starts_with("block") {
                if let Some((label, params, cold, hdr)) = parse_block_header(s) {
                    for (pv, _) in &params {
                        if let Some(id) = parse_v_id(pv) {
                            max_v = max_v.max(id);
                        }
                    }
                    blocks.push(ClifBlock {
                        label,
                        params,
                        cold,
                        header_raw: hdr,
                        insts: Vec::new(),
                    });
                    cur = Some(blocks.len() - 1);
                    continue;
                }
            }
            let Some(ci) = cur else {
                preamble.push(s.to_string());
                continue;
            };
            let inst = ClifInst::parse(s);
            for r in &inst.results {
                if let Some(id) = parse_v_id(r) {
                    max_v = max_v.max(id);
                }
            }
            if let Some(t) = &inst.alias_target {
                if let Some(id) = parse_v_id(t) {
                    max_v = max_v.max(id);
                }
            }
            blocks[ci].insts.push(inst);
        }
        Ok(Self {
            header_raw: header.to_string(),
            preamble,
            blocks,
            max_v,
            versioned_headers: HashSet::new(),
        })
    }

    pub fn block_index(&self, label: &str) -> Option<usize> {
        self.blocks.iter().position(|b| b.label == label)
    }

    pub fn block_map(&self) -> HashMap<String, usize> {
        let mut m = HashMap::with_capacity(self.blocks.len());
        for (i, b) in self.blocks.iter().enumerate() {
            m.insert(b.label.clone(), i);
        }
        m
    }

    pub fn to_clif_ir(&self) -> String {
        let mut out = String::new();
        out.push_str(self.header_raw.trim_end());
        if !self.preamble.is_empty() {
            out.push('\n');
            for p in &self.preamble {
                let p = p.trim();
                if !p.is_empty() {
                    out.push_str("    ");
                    out.push_str(p);
                    out.push('\n');
                }
            }
            out.push('\n');
        }
        for (bi, blk) in self.blocks.iter().enumerate() {
            if bi == 0 {
                if self.preamble.is_empty() {
                    out.push('\n');
                }
            } else {
                out.push('\n');
            }
            out.push_str(&blk.header_raw);
            out.push('\n');
            for inst in &blk.insts {
                if inst.raw.is_empty() {
                    continue;
                }
                out.push_str("    ");
                out.push_str(&inst.raw);
                out.push('\n');
            }
        }
        out.push('}');
        out
    }
}

fn parse_block_header(line: &str) -> Option<(String, Vec<(String, String)>, bool, String)> {
    let s = line.trim();
    if !s.starts_with("block") {
        return None;
    }
    let colon = s.rfind(':')?;
    if !s[colon + 1..].trim().is_empty() {
        return None;
    }
    let mut head = s[..colon].trim_end();
    let mut cold = false;
    if let Some(h) = head.strip_suffix(" cold") {
        cold = true;
        head = h.trim_end();
    }
    let (label, params) = if let Some(p) = head.find('(') {
        if !head.ends_with(')') {
            return None;
        }
        let label = head[..p].to_string();
        let inner = &head[p + 1..head.len() - 1];
        let mut params = Vec::new();
        if !inner.trim().is_empty() {
            for part in inner.split(',') {
                let part = part.trim();
                if let Some((v, ty)) = part.split_once(':') {
                    params.push((v.trim().to_string(), ty.trim().to_string()));
                } else if !part.is_empty() {
                    params.push((part.to_string(), String::new()));
                }
            }
        }
        (label, params)
    } else {
        (head.to_string(), Vec::new())
    };
    let rest = label.strip_prefix("block")?;
    if rest.is_empty() || !rest.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    Some((label, params, cold, s.to_string()))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EdgeKind {
    Jump,
    True,
    False,
    Other,
}

#[derive(Clone, Debug)]
pub struct TermEdge {
    pub dst: String,
    pub kind: EdgeKind,
    pub target_spec: String,
    pub args: Vec<String>,
    pub cond: Option<String>,
}

fn scan_block_specs(operands: &str) -> Vec<String> {
    let bytes = operands.as_bytes();
    let n = bytes.len();
    let mut out = Vec::new();
    let mut i = 0;
    while i + 5 < n {
        if &bytes[i..i + 5] == b"block" && (i == 0 || !is_ident_byte(bytes[i - 1])) {
            let mut j = i + 5;
            while j < n && bytes[j].is_ascii_digit() {
                j += 1;
            }
            if j == i + 5 || (j < n && is_ident_byte(bytes[j])) {
                i += 1;
                continue;
            }
            if j < n && bytes[j] == b'(' {
                let mut depth = 1;
                let mut k = j + 1;
                while k < n && depth > 0 {
                    match bytes[k] {
                        b'(' => depth += 1,
                        b')' => depth -= 1,
                        _ => {}
                    }
                    k += 1;
                }
                if depth == 0 {
                    out.push(operands[i..k].to_string());
                    i = k;
                    continue;
                }
            }
            out.push(operands[i..j].to_string());
            i = j;
            continue;
        }
        i += 1;
    }
    out
}

fn term_edges(term: &ClifInst) -> Vec<TermEdge> {
    let op = term.op_base();
    match op {
        "jump" => {
            let spec = term.operands.trim().to_string();
            let (label, args) = parse_block_spec(&spec);
            vec![TermEdge {
                dst: label,
                kind: EdgeKind::Jump,
                target_spec: spec,
                args,
                cond: None,
            }]
        }
        "brif" => {
            let parts = split_top_level(&term.operands, ',');
            if parts.len() < 3 {
                return Vec::new();
            }
            let cond = parts[0].trim().to_string();
            let tspec = parts[1].trim().to_string();
            let fspec = parts[2].trim().to_string();
            let (tl, targs) = parse_block_spec(&tspec);
            let (fl, fargs) = parse_block_spec(&fspec);
            vec![
                TermEdge {
                    dst: tl,
                    kind: EdgeKind::True,
                    target_spec: tspec,
                    args: targs,
                    cond: Some(cond.clone()),
                },
                TermEdge {
                    dst: fl,
                    kind: EdgeKind::False,
                    target_spec: fspec,
                    args: fargs,
                    cond: Some(cond),
                },
            ]
        }
        "return" | "return_call" | "return_call_indirect" | "trap" | "trapz" => Vec::new(),
        _ => {
            let mut out = Vec::new();
            for spec in scan_block_specs(&term.operands) {
                let (label, args) = parse_block_spec(&spec);
                out.push(TermEdge {
                    dst: label,
                    kind: EdgeKind::Other,
                    target_spec: spec,
                    args,
                    cond: None,
                });
            }
            out
        }
    }
}

fn block_edges(blk: &ClifBlock) -> Vec<TermEdge> {
    match blk.terminator() {
        Some(t) => term_edges(t),
        None => Vec::new(),
    }
}

fn parse_icmp(inst: &ClifInst) -> Option<(String, String, String)> {
    if inst.op_base() != "icmp" {
        return None;
    }
    let ops = &inst.operands;
    let c = ops.find(',')?;
    let left = ops[..c].split_whitespace().collect::<Vec<_>>();
    if left.len() < 2 {
        return None;
    }
    Some((
        left[0].to_string(),
        left[1].to_string(),
        ops[c + 1..].trim().to_string(),
    ))
}

fn is_pure_instance(inst: &ClifInst) -> bool {
    if inst.is_alias || inst.opcode.is_empty() {
        return true;
    }
    let op = inst.op_base();
    if matches!(
        op,
        "store"
            | "load"
            | "uload8"
            | "uload16"
            | "uload32"
            | "sload8"
            | "sload16"
            | "sload32"
            | "stack_load"
            | "stack_store"
            | "stack_addr"
            | "atomic_load"
            | "atomic_rmw"
            | "atomic_cas"
            | "fence"
            | "call"
            | "return_call"
            | "call_indirect"
            | "return_call_indirect"
            | "trap"
            | "trapz"
            | "brif"
            | "jump"
            | "br_table"
            | "return"
            | "sdiv"
            | "srem"
            | "udiv"
            | "urem"
            | "fcvt_to_sint"
            | "fcvt_to_uint"
            | "fcvt_to_sint_sat"
            | "fcvt_to_uint_sat"
            | "sdiv_opt"
    ) {
        return false;
    }
    if op.starts_with("load")
        || op.starts_with("uload")
        || op.starts_with("sload")
        || op.starts_with("store")
        || op.starts_with("call")
        || op.starts_with("return_call")
        || op.starts_with("atomic")
        || op.starts_with("trap")
    {
        return false;
    }
    true
}

// ---------------------------------------------------------------------------
// Value facts (aliases / producers / constants)
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, Default)]
pub struct BrifInfo {
    pub bi: usize,
    pub cc: String,
    pub a: String,
    pub b: String,
    pub true_label: String,
    pub false_label: String,
}

#[derive(Clone, Debug, Default)]
pub struct ValueFacts {
    pub producer: Vec<Option<(u32, u32)>>,
    pub alias_next: Vec<u32>,
    pub resolved_id: Vec<u32>,
    pub canon_strings: HashMap<u32, String>,
    pub const_cache: std::cell::RefCell<HashMap<String, Option<i128>>>,
    pub param_info: HashMap<String, (usize, usize)>,
    pub param_types: HashMap<String, String>,
    pub max_v: u32,
    pub brif_infos: Vec<BrifInfo>,
}

impl ValueFacts {
    pub fn build(fn_: &ClifFunction) -> Self {
        let max_v = fn_.max_v;
        let len = max_v as usize + 1;
        let mut nparams = 0usize;
        for b in &fn_.blocks {
            nparams += b.params.len();
        }
        let mut f = Self {
            producer: vec![None; len],
            alias_next: vec![u32::MAX; len],
            resolved_id: vec![0; len],
            param_info: HashMap::with_capacity(nparams),
            param_types: HashMap::with_capacity(nparams),
            max_v,
            ..Default::default()
        };
        for (bi, blk) in fn_.blocks.iter().enumerate() {
            for (pi, (pv, ty)) in blk.params.iter().enumerate() {
                f.param_info.insert(pv.clone(), (bi, pi));
                f.param_types.insert(pv.clone(), ty.clone());
            }
            for (ii, inst) in blk.insts.iter().enumerate() {
                if inst.is_alias {
                    if let (Some(r), Some(t)) =
                        (inst.results.first(), inst.alias_target.as_ref())
                    {
                        if let (Some(a), Some(b)) = (parse_v_id(r), parse_v_id(t)) {
                            if (a as usize) < len && (b as usize) < len {
                                f.alias_next[a as usize] = b;
                            }
                        }
                    }
                } else if !inst.opcode.is_empty() {
                    for r in &inst.results {
                        if let Some(id) = parse_v_id(r) {
                            if (id as usize) < len {
                                f.producer[id as usize] = Some((bi as u32, ii as u32));
                            }
                        }
                    }
                }
            }
        }
        for i in 0..len {
            if f.alias_next[i] == u32::MAX {
                f.resolved_id[i] = i as u32;
            } else {
                f.resolved_id[i] = u32::MAX;
            }
        }
        // Resolve alias chains with path compression (chains are usually length 1-2).
        for i in 0..len {
            if f.alias_next[i] == u32::MAX || f.resolved_id[i] != u32::MAX {
                continue;
            }
            let mut path: Vec<u32> = vec![i as u32];
            let mut cur = f.alias_next[i];
            let mut steps = 0usize;
            while (cur as usize) < len
                && f.alias_next[cur as usize] != u32::MAX
                && f.resolved_id[cur as usize] == u32::MAX
                && steps < 512
            {
                if path.contains(&cur) {
                    break;
                }
                path.push(cur);
                cur = f.alias_next[cur as usize];
                steps += 1;
            }
            let target = if (cur as usize) < len {
                if f.alias_next[cur as usize] == u32::MAX {
                    cur
                } else if f.resolved_id[cur as usize] != u32::MAX {
                    f.resolved_id[cur as usize]
                } else {
                    cur
                }
            } else {
                i as u32
            };
            for p in path {
                f.resolved_id[p as usize] = target;
            }
        }
        for i in 0..len {
            if f.alias_next[i] != u32::MAX {
                let cid = f.resolved_id[i];
                if cid != i as u32 && !f.canon_strings.contains_key(&cid) {
                    f.canon_strings.insert(cid, format!("v{cid}"));
                }
            }
        }
        let mut brif_infos: Vec<BrifInfo> = Vec::new();
        for (bi, blk) in fn_.blocks.iter().enumerate() {
            let Some(term) = blk.terminator() else {
                continue;
            };
            if term.op_base() != "brif" {
                continue;
            }
            let Some(cpos) = term.operands.find(',') else {
                continue;
            };
            let cond = term.operands[..cpos].trim();
            let cond_leaf = f.resolve(cond);
            let Some((pbi, pii)) = f
                .producer_entry(cond_leaf)
                .or_else(|| f.producer_entry(cond))
            else {
                continue;
            };
            let Some(cinst) = fn_.blocks.get(pbi).and_then(|b| b.insts.get(pii)) else {
                continue;
            };
            if cinst.op_base() != "icmp" {
                continue;
            }
            let Some((cc, a, b)) = parse_icmp(cinst) else {
                continue;
            };
            let Some((ts, fs)) = brif_target_slices(&term.operands) else {
                continue;
            };
            brif_infos.push(BrifInfo {
                bi,
                cc,
                a,
                b,
                true_label: parse_block_spec_ref(ts).0.to_string(),
                false_label: parse_block_spec_ref(fs).0.to_string(),
            });
        }
        f.brif_infos = brif_infos;
        f
    }

    #[inline]
    pub fn resolve<'a>(&'a self, v: &'a str) -> &'a str {
        let t = v.trim();
        let Some(id) = parse_v_id(t) else {
            return t;
        };
        let idx = id as usize;
        if idx >= self.resolved_id.len() {
            return t;
        }
        let cid = self.resolved_id[idx];
        if cid == id {
            return t;
        }
        self.canon_strings
            .get(&cid)
            .map(|s| s.as_str())
            .unwrap_or(t)
    }

    #[inline]
    pub fn producer_entry(&self, v: &str) -> Option<(usize, usize)> {
        let r = self.resolve(v);
        let id = parse_v_id(r)?;
        let p = (*self.producer.get(id as usize)?)?;
        Some((p.0 as usize, p.1 as usize))
    }

    pub fn producer_block(&self, v: &str) -> Option<usize> {
        self.producer_entry(v).map(|(b, _)| b)
    }

    pub fn get_const_with<'a>(
        &self,
        v: &str,
        fn_: &'a ClifFunction,
    ) -> Option<i128> {
        let key = v.trim();
        if let Some(cached) = self.const_cache.borrow().get(key) {
            return *cached;
        }
        let rv = self.resolve(key);
        let val = if let Some(inst) = self.producer_inst(fn_, rv) {
            if inst.op_base() == "iconst" {
                parse_int_imm(&inst.operands)
            } else {
                None
            }
        } else {
            None
        };
        self.const_cache.borrow_mut().insert(key.to_string(), val);
        val
    }

    pub fn producer_inst<'a>(&self, fn_: &'a ClifFunction, v: &str) -> Option<&'a ClifInst> {
        let (bi, ii) = self.producer_entry(v)?;
        fn_.blocks.get(bi)?.insts.get(ii)
    }

    pub fn const_of_facts(&self, fn_: &ClifFunction, v: &str) -> Option<i128> {
        self.get_const_with(v, fn_)
    }
}

// ---------------------------------------------------------------------------
// CFG + Cooper-Harvey-Kennedy dominators + Euler interval dominance
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
pub struct CfgEdge {
    pub src: usize,
    pub dst: usize,
    pub kind: EdgeKind,
    pub args: Vec<String>,
}

fn parse_block_spec_ref(spec: &str) -> (&str, Vec<String>) {
    let s = spec.trim();
    if let Some(p) = s.find('(') {
        let label = s[..p].trim();
        let end = s.rfind(')').unwrap_or(s.len());
        let inner = if p + 1 <= end { &s[p + 1..end] } else { "" };
        let args = if inner.trim().is_empty() {
            Vec::new()
        } else {
            split_top_level(inner, ',')
        };
        (label, args)
    } else {
        (s, Vec::new())
    }
}

fn brif_target_slices(operands: &str) -> Option<(&str, &str)> {
    let bytes = operands.as_bytes();
    let mut depth: i32 = 0;
    let mut first: Option<usize> = None;
    let mut second: Option<usize> = None;
    for (i, &b) in bytes.iter().enumerate() {
        match b {
            b'(' | b'[' | b'{' => depth += 1,
            b')' | b']' | b'}' => depth -= 1,
            b',' if depth == 0 => {
                if first.is_none() {
                    first = Some(i);
                } else {
                    second = Some(i);
                    break;
                }
            }
            _ => {}
        }
    }
    let f = first?;
    let s = second?;
    Some((operands[f + 1..s].trim(), operands[s + 1..].trim()))
}

fn brif_target_labels<'a>(term: &'a ClifInst) -> Option<(&'a str, &'a str)> {
    let (ts, fs) = brif_target_slices(&term.operands)?;
    let t = ts.trim();
    let tl = match t.find('(') {
        Some(p) => t[..p].trim(),
        None => t,
    };
    let f = fs.trim();
    let fl = match f.find('(') {
        Some(p) => f[..p].trim(),
        None => f,
    };
    Some((tl, fl))
}

#[derive(Clone, Debug)]
pub struct Cfg {
    pub n: usize,
    pub labels: Vec<String>,
    pub idx: HashMap<String, usize>,
    pub entry: usize,
    pub reachable: Vec<bool>,
    pub rpo_pos: Vec<i32>,
    pub idom: Vec<i32>,
    pub tin: Vec<i32>,
    pub tout: Vec<i32>,
    pub edges: Vec<CfgEdge>,
    pub out_edges: Vec<Vec<usize>>,
    pub in_edges: Vec<Vec<usize>>,
}

impl Cfg {
    pub fn build(fn_: &ClifFunction) -> Self {
        let n = fn_.blocks.len();
        let mut labels: Vec<String> = Vec::with_capacity(n);
        let mut idx = HashMap::with_capacity(n);
        for (i, b) in fn_.blocks.iter().enumerate() {
            labels.push(b.label.clone());
            idx.insert(b.label.clone(), i);
        }
        let mut edges = Vec::with_capacity(n * 2);
        let mut out_edges = vec![Vec::new(); n];
        let mut in_edges = vec![Vec::new(); n];
        if n == 0 {
            return Self {
                n,
                labels,
                idx,
                entry: 0,
                reachable: Vec::new(),
                rpo_pos: Vec::new(),
                idom: Vec::new(),
                tin: Vec::new(),
                tout: Vec::new(),
                edges,
                out_edges,
                in_edges,
            };
        }
        for (bi, blk) in fn_.blocks.iter().enumerate() {
            let Some(term) = blk.terminator() else {
                continue;
            };
            let mut push_edge = |kind: EdgeKind, dst_label: &str, args: Vec<String>| {
                if let Some(&j) = idx.get(dst_label) {
                    let ei = edges.len();
                    edges.push(CfgEdge {
                        src: bi,
                        dst: j,
                        kind,
                        args,
                    });
                    out_edges[bi].push(ei);
                    in_edges[j].push(ei);
                }
            };
            match term.op_base() {
                "jump" => {
                    let (label, args) = parse_block_spec_ref(&term.operands);
                    push_edge(EdgeKind::Jump, label, args);
                }
                "brif" => {
                    if let Some((tspec, fspec)) = brif_target_slices(&term.operands) {
                        let (tl, ta) = parse_block_spec_ref(tspec);
                        push_edge(EdgeKind::True, tl, ta);
                        let (fl, fa) = parse_block_spec_ref(fspec);
                        push_edge(EdgeKind::False, fl, fa);
                    }
                }
                "return" | "return_call" | "return_call_indirect" | "trap" | "trapz" => {}
                _ => {
                    for spec in scan_block_specs(&term.operands) {
                        let (label, args) = parse_block_spec_ref(&spec);
                        push_edge(EdgeKind::Other, label, args);
                    }
                }
            }
        }
        let entry = idx.get("block0").copied().unwrap_or(0);
        // Iterative DFS postorder -> RPO.
        let mut visited = vec![false; n];
        let mut post = Vec::with_capacity(n);
        if entry < n {
            visited[entry] = true;
            let mut stack_v = vec![entry];
            let mut stack_i = vec![0usize];
            while let Some(&v) = stack_v.last() {
                let si = *stack_i.last().unwrap();
                if si < out_edges[v].len() {
                    *stack_i.last_mut().unwrap() = si + 1;
                    let w = edges[out_edges[v][si]].dst;
                    if !visited[w] {
                        visited[w] = true;
                        stack_v.push(w);
                        stack_i.push(0);
                    }
                } else {
                    stack_v.pop();
                    stack_i.pop();
                    post.push(v);
                }
            }
        }
        post.reverse();
        let rpo = post;
        let mut rpo_pos = vec![-1i32; n];
        for (i, &b) in rpo.iter().enumerate() {
            rpo_pos[b] = i as i32;
        }
        let mut idom = vec![-1i32; n];
        if entry < n {
            idom[entry] = entry as i32;
            let mut changed = true;
            let mut it = 0;
            while changed && it < 1000 {
                changed = false;
                it += 1;
                for &b in &rpo[1..] {
                    let mut new: i32 = -1;
                    for &ei in &in_edges[b] {
                        let p = edges[ei].src;
                        if idom[p] == -1 {
                            continue;
                        }
                        if new == -1 {
                            new = p as i32;
                        } else {
                            let mut f1 = p as i32;
                            let mut f2 = new;
                            let mut guard = 0usize;
                            while f1 != f2 && guard < n + 2 {
                                guard += 1;
                                let r1 = rpo_pos[f1 as usize];
                                let r2 = rpo_pos[f2 as usize];
                                if r1 > r2 {
                                    f1 = idom[f1 as usize];
                                    if f1 == -1 {
                                        break;
                                    }
                                } else if r2 > r1 {
                                    f2 = idom[f2 as usize];
                                    if f2 == -1 {
                                        break;
                                    }
                                } else {
                                    break;
                                }
                            }
                            if f1 != -1 && f2 != -1 {
                                new = f1;
                            }
                        }
                    }
                    if new != -1 && idom[b] != new {
                        idom[b] = new;
                        changed = true;
                    }
                }
            }
        }
        // Dominator tree Euler intervals.
        let mut first_child = vec![-1i32; n];
        let mut next_sib = vec![-1i32; n];
        for &b in rpo[1..].iter().rev() {
            let p = idom[b];
            if p != -1 {
                next_sib[b] = first_child[p as usize];
                first_child[p as usize] = b as i32;
            }
        }
        let mut tin = vec![-1i32; n];
        let mut tout = vec![-1i32; n];
        if entry < n && visited[entry] {
            tin[entry] = 0;
            let mut timer = 1i32;
            let mut estack = vec![entry];
            let mut ecursor = vec![first_child[entry]];
            while let Some(&v) = estack.last() {
                let c = *ecursor.last().unwrap();
                if c != -1 {
                    *ecursor.last_mut().unwrap() = next_sib[c as usize];
                    tin[c as usize] = timer;
                    timer += 1;
                    estack.push(c as usize);
                    ecursor.push(first_child[c as usize]);
                } else {
                    tout[v] = timer - 1;
                    estack.pop();
                    ecursor.pop();
                }
            }
        }
        Self {
            n,
            labels,
            idx,
            entry,
            reachable: visited,
            rpo_pos,
            idom,
            tin,
            tout,
            edges,
            out_edges,
            in_edges,
        }
    }

    #[inline]
    pub fn dom_i(&self, a: usize, b: usize) -> bool {
        a < self.n
            && b < self.n
            && self.tin[a] != -1
            && self.tin[b] != -1
            && self.tin[a] <= self.tin[b]
            && self.tout[b] <= self.tout[a]
    }

    pub fn dominates_label(&self, a: &str, b: &str) -> bool {
        match (self.idx.get(a), self.idx.get(b)) {
            (Some(&ia), Some(&ib)) => self.dom_i(ia, ib),
            _ => false,
        }
    }

    pub fn backedges_into(&self, header: usize) -> Vec<usize> {
        if header >= self.n || self.tin[header] == -1 {
            return Vec::new();
        }
        let mut out = Vec::new();
        for &ei in &self.in_edges[header] {
            let src = self.edges[ei].src;
            if self.dom_i(header, src) {
                out.push(ei);
            }
        }
        out
    }

    pub fn loop_nodes(&self, header: usize) -> Vec<bool> {
        let mut body = vec![false; self.n];
        if header >= self.n || self.tin[header] == -1 {
            return body;
        }
        body[header] = true;
        for &ei in &self.in_edges[header] {
            let p = self.edges[ei].src;
            if !self.dom_i(header, p) {
                continue;
            }
            let mut stack = vec![p];
            while let Some(cur) = stack.pop() {
                if body[cur] || !self.dom_i(header, cur) {
                    continue;
                }
                body[cur] = true;
                for &pei in &self.in_edges[cur] {
                    let q = self.edges[pei].src;
                    if !body[q] && self.dom_i(header, q) {
                        stack.push(q);
                    }
                }
            }
        }
        body
    }
}

struct FreshBlockIds {
    next: u32,
}

impl FreshBlockIds {
    fn new(fn_: &ClifFunction) -> Self {
        let mut max_id = 0u32;
        for b in &fn_.blocks {
            if let Some(rest) = b.label.strip_prefix("block") {
                if !rest.is_empty() && rest.bytes().all(|c| c.is_ascii_digit()) {
                    if let Ok(n) = rest.parse::<u32>() {
                        max_id = max_id.max(n);
                    }
                }
            }
        }
        Self { next: max_id + 1 }
    }
    fn new_label(&mut self) -> String {
        let l = format!("block{}", self.next);
        self.next += 1;
        l
    }
}

fn replace_block_tokens(text: &str, mapping: &HashMap<String, String>) -> String {
    if mapping.is_empty() || !text.contains("block") {
        return text.to_string();
    }
    let bytes = text.as_bytes();
    let n = bytes.len();
    let mut out: Vec<u8> = Vec::with_capacity(n + 16);
    let mut i = 0usize;
    while i < n {
        if i + 5 <= n && &bytes[i..i + 5] == b"block" && (i == 0 || !is_ident_byte(bytes[i - 1]))
        {
            let mut j = i + 5;
            while j < n && bytes[j].is_ascii_digit() {
                j += 1;
            }
            if j > i + 5 && (j >= n || !is_ident_byte(bytes[j])) {
                let tok = &text[i..j];
                if let Some(rep) = mapping.get(tok) {
                    out.extend_from_slice(rep.as_bytes());
                } else {
                    out.extend_from_slice(tok.as_bytes());
                }
                i = j;
                continue;
            }
        }
        out.push(bytes[i]);
        i += 1;
    }
    String::from_utf8(out).unwrap_or_else(|_| text.to_string())
}

fn replace_inst_tokens(
    inst: &ClifInst,
    val_map: Option<&HashMap<String, String>>,
    label_map: Option<&HashMap<String, String>>,
) -> ClifInst {
    let raw = inst.raw.as_str();
    let (code_raw, comment) = match raw.find(';') {
        Some(p) => (&raw[..p], &raw[p..]),
        None => (raw, ""),
    };
    let mut code = code_raw.to_string();
    if let Some(vm) = val_map {
        if !vm.is_empty() && code.contains('v') {
            code = replace_value_tokens(&code, vm);
        }
    }
    if let Some(lm) = label_map {
        if !lm.is_empty() && code.contains("block") {
            code = replace_block_tokens(&code, lm);
        }
    }
    let mut full = code;
    full.push_str(comment);
    ClifInst::parse(&full)
}

fn reachable_avoiding(
    fn_: &ClifFunction,
    block_map: &HashMap<String, usize>,
    start: &str,
    avoid: &HashSet<&str>,
) -> HashSet<String> {
    let mut out: HashSet<String> = HashSet::new();
    let mut stack: Vec<String> = vec![start.to_string()];
    while let Some(lab) = stack.pop() {
        if out.contains(&lab) || avoid.contains(lab.as_str()) {
            continue;
        }
        let Some(&bi) = block_map.get(&lab) else {
            continue;
        };
        out.insert(lab);
        for e in block_edges(&fn_.blocks[bi]) {
            if !out.contains(&e.dst) && !avoid.contains(e.dst.as_str()) {
                stack.push(e.dst);
            }
        }
    }
    out
}

struct FreshIds {
    next: u32,
}

impl FreshIds {
    fn new(max_v: u32) -> Self {
        Self { next: max_v + 1 }
    }
    fn new_v(&mut self) -> String {
        let v = format!("v{}", self.next);
        self.next += 1;
        v
    }
}

// ---------------------------------------------------------------------------
// Pass A+G: branch-diamond / constant-return tree -> branchless select
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SelectKind {
    Return,
    Jump,
}

struct SelectSummary {
    kind: SelectKind,
    exprs: Vec<String>,
    merge: Option<String>,
    code_lines: Vec<String>,
    nodes: HashSet<String>,
    branch_nodes: u64,
}

fn select_eligible(
    fn_: &ClifFunction,
    bmap: &HashMap<String, usize>,
    pred_count: &HashMap<String, usize>,
    label: &str,
    is_root: bool,
    memo: &mut HashMap<String, Option<(SelectKind, u64)>>,
    stack_set: &mut HashSet<String>,
) -> Option<(SelectKind, u64)> {
    if !is_root {
        if let Some(cached) = memo.get(label) {
            return *cached;
        }
    }
    if stack_set.contains(label) {
        return None;
    }
    let bi = *bmap.get(label)?;
    let blk = &fn_.blocks[bi];
    let term = blk.terminator()?;
    if !is_root {
        if blk.cold {
            memo.insert(label.to_string(), None);
            return None;
        }
        if pred_count.get(label).copied().unwrap_or(0) != 1 {
            memo.insert(label.to_string(), None);
            return None;
        }
        let code_count = blk.code_insts().count();
        if code_count.saturating_sub(1) > 3 {
            memo.insert(label.to_string(), None);
            return None;
        }
        let mut ncode = 0usize;
        for inst in blk.code_insts() {
            if std::ptr::eq(inst, term) {
                continue;
            }
            ncode += 1;
            if !is_pure_instance(inst) {
                memo.insert(label.to_string(), None);
                return None;
            }
        }
        if ncode > 3 {
            memo.insert(label.to_string(), None);
            return None;
        }
    }
    let res = match term.op_base() {
        "return" => Some((SelectKind::Return, 0u64)),
        "jump" => Some((SelectKind::Jump, 0u64)),
        "brif" => {
            if let Some((tl, fl)) = brif_target_labels(term) {
                stack_set.insert(label.to_string());
                let rt = select_eligible(fn_, bmap, pred_count, tl, false, memo, stack_set);
                let rf = select_eligible(fn_, bmap, pred_count, fl, false, memo, stack_set);
                stack_set.remove(label);
                match (rt, rf) {
                    (Some((kt, bt)), Some((kf, bf))) if kt == kf => match kt {
                        SelectKind::Return => Some((SelectKind::Return, 1 + bt + bf)),
                        SelectKind::Jump => {
                            let tterm = bmap
                                .get(tl)
                                .and_then(|&b| fn_.blocks[b].terminator());
                            let fterm = bmap
                                .get(fl)
                                .and_then(|&b| fn_.blocks[b].terminator());
                            let both_jump = match (tterm, fterm) {
                                (Some(tt), Some(ft)) => {
                                    tt.op_base() == "jump" && ft.op_base() == "jump"
                                }
                                _ => false,
                            };
                            if both_jump {
                                let (tm, ta) = parse_block_spec_ref(&tterm.unwrap().operands);
                                let (fm, fa) = parse_block_spec_ref(&fterm.unwrap().operands);
                                if tm == fm && ta.len() == fa.len() {
                                    Some((SelectKind::Jump, 1 + bt + bf))
                                } else {
                                    None
                                }
                            } else {
                                None
                            }
                        }
                    },
                    _ => None,
                }
            } else {
                None
            }
        }
        _ => None,
    };
    if !is_root {
        memo.insert(label.to_string(), res);
    }
    res
}

#[allow(clippy::too_many_arguments)]
fn summarize_select_block(
    fn_: &ClifFunction,
    bmap: &HashMap<String, usize>,
    label: &str,
    incoming_args: Option<&[String]>,
    is_root: bool,
    ancestors: &mut HashSet<String>,
    fresh: &mut FreshIds,
) -> Option<SelectSummary> {
    if ancestors.contains(label) {
        return None;
    }
    let bi = *bmap.get(label)?;
    let blk = &fn_.blocks[bi];
    if !is_root && blk.cold {
        return None;
    }
    let term_idx = blk.terminator_idx()?;
    let term = &blk.insts[term_idx];
    let mut mapping: HashMap<String, String> = HashMap::new();
    if !is_root {
        let args = incoming_args.unwrap_or(&[]);
        if blk.params.len() != args.len() {
            if !blk.params.is_empty() {
                return None;
            }
        } else {
            for ((pv, _ty), arg) in blk.params.iter().zip(args.iter()) {
                mapping.insert(pv.clone(), arg.trim().to_string());
            }
        }
        if blk.params.iter().any(|(pv, _)| !mapping.contains_key(pv)) {
            return None;
        }
    }
    let mut prefix_lines: Vec<String> = Vec::new();
    let mut n_code = 0usize;
    for i in 0..term_idx {
        let inst = &blk.insts[i];
        if inst.opcode.is_empty() {
            continue;
        }
        if !is_root && !inst.is_alias {
            if !is_pure_instance(inst) {
                return None;
            }
            n_code += 1;
        }
        prefix_lines.push(replace_values_in_raw(&inst.raw, &mapping));
    }
    if !is_root && n_code > 3 {
        return None;
    }
    let term_code = replace_values_in_raw(&term.raw, &mapping);
    let term_mapped = ClifInst::parse(&term_code);
    let map_expr = |e: &str| -> String { replace_value_tokens(e.trim(), &mapping) };
    match term_mapped.op_base() {
        "return" => {
            let exprs = split_top_level(&term_mapped.operands, ',')
                .into_iter()
                .map(|x| map_expr(&x))
                .collect();
            Some(SelectSummary {
                kind: SelectKind::Return,
                exprs,
                merge: None,
                code_lines: prefix_lines,
                nodes: HashSet::from([label.to_string()]),
                branch_nodes: 0,
            })
        }
        "jump" => {
            let (ml, margs) = parse_block_spec(&term_mapped.operands);
            let exprs = margs.iter().map(|x| map_expr(x)).collect();
            Some(SelectSummary {
                kind: SelectKind::Jump,
                exprs,
                merge: Some(ml),
                code_lines: prefix_lines,
                nodes: HashSet::from([label.to_string()]),
                branch_nodes: 0,
            })
        }
        "brif" => {
            let parts = split_top_level(&term_mapped.operands, ',');
            if parts.len() != 3 {
                return None;
            }
            let cond = map_expr(&parts[0]);
            let (tl, targs_raw) = parse_block_spec(&parts[1]);
            let (fl, fargs_raw) = parse_block_spec(&parts[2]);
            let targs: Vec<String> = targs_raw.iter().map(|x| map_expr(x)).collect();
            let fargs: Vec<String> = fargs_raw.iter().map(|x| map_expr(x)).collect();
            if ancestors.contains(&tl)
                || ancestors.contains(&fl)
                || tl == label
                || fl == label
            {
                return None;
            }
            ancestors.insert(label.to_string());
            let t_sum =
                summarize_select_block(fn_, bmap, &tl, Some(&targs), false, ancestors, fresh);
            let f_sum =
                summarize_select_block(fn_, bmap, &fl, Some(&fargs), false, ancestors, fresh);
            ancestors.remove(label);
            let (t_sum, f_sum) = (t_sum?, f_sum?);
            if t_sum.kind != f_sum.kind || t_sum.exprs.len() != f_sum.exprs.len() {
                return None;
            }
            if t_sum.kind == SelectKind::Jump && t_sum.merge != f_sum.merge {
                return None;
            }
            if !t_sum.nodes.is_disjoint(&f_sum.nodes) {
                return None;
            }
            let mut select_lines = Vec::new();
            let mut out_exprs = Vec::new();
            for (te, fe) in t_sum.exprs.iter().zip(f_sum.exprs.iter()) {
                if te == fe {
                    out_exprs.push(te.clone());
                } else {
                    let nv = fresh.new_v();
                    select_lines.push(format!("{nv} = select {cond}, {te}, {fe}"));
                    out_exprs.push(nv);
                }
            }
            let mut code = prefix_lines;
            code.extend(t_sum.code_lines);
            code.extend(f_sum.code_lines);
            code.extend(select_lines);
            let mut nodes = HashSet::from([label.to_string()]);
            nodes.extend(t_sum.nodes);
            nodes.extend(f_sum.nodes);
            Some(SelectSummary {
                kind: t_sum.kind,
                exprs: out_exprs,
                merge: t_sum.merge,
                code_lines: code,
                nodes,
                branch_nodes: 1 + t_sum.branch_nodes + f_sum.branch_nodes,
            })
        }
        _ => None,
    }
}

fn compute_max_v(fn_: &ClifFunction) -> u32 {
    fn_.max_v
}

fn pass_select_diamonds(fn_: &mut ClifFunction) -> Vec<RewriteAction> {
    let mut actions = Vec::new();
    let bmap = fn_.block_map();
    let mut pred_count: HashMap<String, usize> = HashMap::new();
    for blk in &fn_.blocks {
        pred_count.insert(blk.label.clone(), 0);
    }
    let bump_target = |pred_count: &mut HashMap<String, usize>, label: &str| {
        if let Some(v) = pred_count.get_mut(label) {
            *v += 1;
        }
    };
    for blk in &fn_.blocks {
        let Some(term) = blk.terminator() else {
            continue;
        };
        match term.op_base() {
            "jump" => {
                let (lab, _) = parse_block_spec_ref(&term.operands);
                bump_target(&mut pred_count, lab);
            }
            "brif" => {
                if let Some((tl, fl)) = brif_target_labels(term) {
                    bump_target(&mut pred_count, tl);
                    bump_target(&mut pred_count, fl);
                }
            }
            "return" | "return_call" | "return_call_indirect" | "trap" | "trapz" => {}
            _ => {
                for spec in scan_block_specs(&term.operands) {
                    let (lab, _) = parse_block_spec_ref(&spec);
                    bump_target(&mut pred_count, lab);
                }
            }
        }
    }
    let mut memo: HashMap<String, Option<(SelectKind, u64)>> = HashMap::new();
    let mut stack_set = HashSet::new();
    let brif_labels: Vec<String> = fn_
        .blocks
        .iter()
        .filter(|b| {
            b.terminator()
                .map(|t| t.op_base() == "brif")
                .unwrap_or(false)
        })
        .map(|b| b.label.clone())
        .collect();
    if brif_labels.is_empty() {
        return actions;
    }
    let quick_child_ok = |lab: &str| -> bool {
        let Some(&bi) = bmap.get(lab) else {
            return false;
        };
        let blk = &fn_.blocks[bi];
        if blk.cold || pred_count.get(lab).copied().unwrap_or(0) != 1 {
            return false;
        }
        let Some(term) = blk.terminator() else {
            return false;
        };
        let _ = term;
        blk.code_insts().count().saturating_sub(1) <= 3
    };
    let mut all_labels: Vec<String> = Vec::new();
    for lab in &brif_labels {
        let Some(&bi) = bmap.get(lab) else {
            continue;
        };
        let blk = &fn_.blocks[bi];
        let Some(term) = blk.terminator() else {
            continue;
        };
        if let Some((tl, fl)) = brif_target_labels(term) {
            if !(quick_child_ok(tl) && quick_child_ok(fl)) {
                continue;
            }
        }
        if select_eligible(
            fn_,
            &bmap,
            &pred_count,
            lab,
            true,
            &mut memo,
            &mut stack_set,
        )
        .is_some()
        {
            all_labels.push(lab.clone());
        }
    }
    let mut child_set: HashSet<String> = HashSet::new();
    fn gather_children(
        fn_: &ClifFunction,
        bmap: &HashMap<String, usize>,
        label: &str,
        children: &mut HashSet<String>,
    ) {
        let Some(&bi) = bmap.get(label) else {
            return;
        };
        let Some(term) = fn_.blocks[bi].terminator() else {
            return;
        };
        if term.op_base() != "brif" {
            return;
        }
        let Some((tl, fl)) = brif_target_labels(term) else {
            return;
        };
        for c in [tl, fl] {
            if !children.contains(c) {
                children.insert(c.to_string());
                gather_children(fn_, bmap, c, children);
            }
        }
    }
    for lab in &all_labels {
        gather_children(fn_, &bmap, lab, &mut child_set);
    }
    let mut roots: Vec<String> = all_labels
        .into_iter()
        .filter(|lab| !child_set.contains(lab))
        .filter(|lab| {
            bmap.get(lab)
                .map(|&bi| !fn_.blocks[bi].cold)
                .unwrap_or(false)
        })
        .collect();
    let order: HashMap<String, usize> = bmap.clone();
    roots.sort_by_key(|l| order.get(l).copied().unwrap_or(usize::MAX));
    if roots.is_empty() {
        return actions;
    }
    let mut fresh = FreshIds::new(compute_max_v(fn_));
    let mut removed: HashSet<String> = HashSet::new();
    for root in roots {
        if removed.contains(&root) {
            continue;
        }
        let Some(&rbi) = bmap.get(&root) else {
            continue;
        };
        let mut ancestors = HashSet::new();
        let Some(summary) = summarize_select_block(
            fn_,
            &bmap,
            &root,
            None,
            true,
            &mut ancestors,
            &mut fresh,
        ) else {
            continue;
        };
        if summary.branch_nodes == 0 {
            continue;
        }
        let children: HashSet<String> = summary
            .nodes
            .iter()
            .filter(|n| *n != &root)
            .cloned()
            .collect();
        // Safety: every non-root node in the collapsed tree was verified to have
        // exactly one incoming edge (pred_count == 1), so no outside block can
        // branch into a child.  Checked in O(1) via the precomputed counts
        // instead of rescanning all blocks per root (was O(roots * N)).
        let term_text = match summary.kind {
            SelectKind::Return => {
                if summary.exprs.is_empty() {
                    "return".to_string()
                } else {
                    format!("return {}", summary.exprs.join(", "))
                }
            }
            SelectKind::Jump => {
                let merge = summary.merge.as_deref().unwrap_or("block0");
                if summary.exprs.is_empty() {
                    format!("jump {merge}")
                } else {
                    format!("jump {merge}({})", summary.exprs.join(", "))
                }
            }
        };
        let mut new_lines = summary.code_lines.clone();
        new_lines.push(term_text);
        let new_insts: Vec<ClifInst> = new_lines
            .iter()
            .filter(|s| !s.trim().is_empty())
            .map(|s| ClifInst::parse(s))
            .collect();
        fn_.blocks[rbi].insts = new_insts;
        let child_count = children.len();
        for c in &children {
            removed.insert(c.clone());
        }
        let mut act = RewriteAction::new("select_diamond")
            .rule("branch_diamond_to_select")
            .block(&root)
            .description(format!(
                "collapsed {} brif diamond(s) rooted at {} into {} branchless select(s)",
                summary.branch_nodes,
                root,
                summary.exprs.len()
            ));
        act.branches_removed = summary.branch_nodes;
        act.blocks_removed = child_count as u64;
        actions.push(act);
    }
    if !removed.is_empty() {
        fn_.blocks.retain(|b| !removed.contains(&b.label));
    }
    if fresh.next > 1 {
        fn_.max_v = fn_.max_v.max(fresh.next - 1);
    }
    actions
}

// ---------------------------------------------------------------------------
// Pass B/E: dominated duplicate checks + global block-param KnownTag
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
struct CheckInfo {
    block: String,
    cond: String,
    cc: String,
    base: String,
    const_val: i64,
    is_tag: bool,
    key: (String, String, i64),
    true_spec: String,
    false_spec: String,
    true_label: String,
    false_label: String,
}

impl CheckInfo {
    fn key_str(&self) -> String {
        format!("{}:{}=={}", self.key.0, self.key.1, self.key.2)
    }
}

fn value_is_i32(v: &str, facts: &ValueFacts, fn_: &ClifFunction) -> bool {
    if let Some(ty) = facts.param_types.get(v) {
        return ty == "i32";
    }
    let Some(inst) = facts.producer_inst(fn_, v) else {
        return false;
    };
    let op = &inst.opcode;
    if op.ends_with(".i32") {
        return true;
    }
    if op.starts_with("icmp") {
        return op.ends_with(".i32");
    }
    false
}

fn inst_is_ireduce_i32(inst: &ClifInst) -> bool {
    inst.op_base() == "ireduce" && (inst.opcode == "ireduce.i32" || inst.opcode == "ireduce")
}

fn extract_checks(fn_: &ClifFunction, facts: &ValueFacts) -> Vec<CheckInfo> {
    let mut checks = Vec::new();
    for (bi, blk) in fn_.blocks.iter().enumerate() {
        let Some(term) = blk.terminator() else {
            continue;
        };
        if term.op_base() != "brif" {
            continue;
        }
        let Some(c1) = term.operands.find(',') else {
            continue;
        };
        let cond = term.operands[..c1].trim().to_string();
        let cond_leaf = facts.resolve(&cond).to_string();
        let def_inst = facts
            .producer_inst(fn_, &cond_leaf)
            .or_else(|| facts.producer_inst(fn_, &cond));
        let Some(def_inst) = def_inst else {
            continue;
        };
        if def_inst.op_base() != "icmp" {
            continue;
        }
        if facts.producer_block(&cond_leaf) != Some(bi) {
            continue;
        }
        let Some((cc, a, b)) = parse_icmp(def_inst) else {
            continue;
        };
        if cc != "eq" && cc != "ne" {
            continue;
        }
        let ca = facts.const_of_facts(fn_, &a);
        let cb = facts.const_of_facts(fn_, &b);
        let (const_val, var) = match (ca, cb) {
            (None, Some(c)) => (c, a.clone()),
            (Some(c), None) => (c, b.clone()),
            // Match the reference semantics for const==const: use rhs const
            // so distinct checks cannot collide in the duplicate key.
            (Some(_), Some(cb_)) if cc == "eq" => (cb_, a.clone()),
            _ => continue,
        };
        let Some((t_spec, f_spec)) = brif_target_slices(&term.operands) else {
            continue;
        };
        let (t_label, _) = parse_block_spec_ref(t_spec);
        let (f_label, _) = parse_block_spec_ref(f_spec);
        let rvar = facts.resolve(&var).to_string();
        let mut is_tag = false;
        let mut base = rvar.clone();
        if let Some(vinst) = facts.producer_inst(fn_, &rvar) {
            let opb = vinst.op_base();
            if opb == "ireduce" || opb == "uextend" || opb == "sextend" {
                let arg = vinst.operands.trim();
                base = facts.resolve(arg).to_string();
                is_tag = opb == "ireduce"
                    && (vinst.opcode == "ireduce.i32" || vinst.opcode == "ireduce");
            }
        }
        let cv = to_signed64(const_val) as i64;
        checks.push(CheckInfo {
            block: blk.label.clone(),
            cond,
            cc: cc.clone(),
            base: base.clone(),
            const_val: cv,
            is_tag,
            key: (
                if is_tag { "tag".to_string() } else { "value".to_string() },
                base,
                cv,
            ),
            true_spec: t_spec.to_string(),
            false_spec: f_spec.to_string(),
            true_label: t_label.to_string(),
            false_label: f_label.to_string(),
        });
    }
    checks
}

fn dominated_check_truths(checks: &[CheckInfo], cfg: &Cfg) -> HashMap<String, bool> {
    let mut out = HashMap::new();
    if checks.is_empty() || cfg.n == 0 {
        return out;
    }
    let mut by_block: HashMap<&str, &CheckInfo> = HashMap::new();
    for ch in checks {
        by_block.insert(ch.block.as_str(), ch);
    }
    #[derive(Clone)]
    struct Event {
        key: u32,
        truth: bool,
    }
    let mut key_ids: HashMap<(&str, &str, i64, &str), u32> = HashMap::new();
    let mut block_key_id: HashMap<usize, u32> = HashMap::new();
    let mut starts: HashMap<usize, Vec<Event>> = HashMap::new();
    let mut ends: HashMap<usize, Vec<Event>> = HashMap::new();
    let mut any = false;
    let mut next_id = 0u32;
    for ch in checks {
        let Some(&bi) = cfg.idx.get(&ch.block) else {
            continue;
        };
        if cfg.tin[bi] == -1 {
            continue;
        }
        let k2 = (
            ch.key.0.as_str(),
            ch.key.1.as_str(),
            ch.key.2,
            ch.cc.as_str(),
        );
        let key_id = if let Some(&id) = key_ids.get(&k2) {
            id
        } else {
            let id = next_id;
            next_id += 1;
            key_ids.insert(k2, id);
            id
        };
        block_key_id.insert(bi, key_id);
        for (target_label, truth) in [
            (&ch.true_label, ch.cc == "eq"),
            (&ch.false_label, ch.cc != "eq"),
        ] {
            let Some(&ti) = cfg.idx.get(target_label) else {
                continue;
            };
            if cfg.tin[ti] == -1 || ti == bi {
                continue;
            }
            let mut unique = true;
            for &pei in &cfg.in_edges[ti] {
                let q = cfg.edges[pei].src;
                if q != bi && !cfg.dom_i(ti, q) {
                    unique = false;
                    break;
                }
            }
            if !unique {
                continue;
            }
            let lpos = cfg.tin[ti] as usize;
            let rpos = (cfg.tout[ti] + 1) as usize;
            starts
                .entry(lpos)
                .or_default()
                .push(Event { key: key_id, truth });
            ends.entry(rpos)
                .or_default()
                .push(Event { key: key_id, truth });
            any = true;
        }
    }
    if !any {
        return out;
    }
    let mut order: Vec<Option<&str>> = vec![None; cfg.n];
    for (i, lab) in cfg.labels.iter().enumerate() {
        let t = cfg.tin[i];
        if t >= 0 && (t as usize) < cfg.n {
            order[t as usize] = Some(lab.as_str());
        }
    }
    let mut active_t: HashMap<u32, i32> = HashMap::new();
    let mut active_f: HashMap<u32, i32> = HashMap::new();
    for pos in 0..cfg.n {
        if let Some(ev) = ends.get(&pos) {
            for e in ev {
                let d = if e.truth { &mut active_t } else { &mut active_f };
                let c = d.get(&e.key).copied().unwrap_or(0) - 1;
                if c > 0 {
                    d.insert(e.key, c);
                } else {
                    d.remove(&e.key);
                }
            }
        }
        if let Some(ev) = starts.get(&pos) {
            for e in ev {
                let d = if e.truth { &mut active_t } else { &mut active_f };
                *d.entry(e.key).or_insert(0) += 1;
            }
        }
        let Some(Some(lab)) = order.get(pos) else {
            continue;
        };
        let Some(ch) = by_block.get(lab) else {
            continue;
        };
        let Some(&bi) = cfg.idx.get(&ch.block) else {
            continue;
        };
        let Some(&key_id) = block_key_id.get(&bi) else {
            continue;
        };
        let ct = active_t.get(&key_id).copied().unwrap_or(0);
        let cf = active_f.get(&key_id).copied().unwrap_or(0);
        if ct > 0 && cf == 0 {
            out.insert(lab.to_string(), true);
        } else if cf > 0 && ct == 0 {
            out.insert(lab.to_string(), false);
        }
    }
    out
}

fn pass_dominated_duplicate_checks(
    fn_: &mut ClifFunction,
    _facts: &ValueFacts,
    cfg: &Cfg,
    checks: &[CheckInfo],
) -> Vec<RewriteAction> {
    let mut actions = Vec::new();
    if checks.len() < 2 {
        return actions;
    }
    let truths = dominated_check_truths(checks, cfg);
    if truths.is_empty() {
        return actions;
    }
    let mut folded_blocks: HashSet<String> = HashSet::new();
    for ch in checks {
        let Some(found_key_truth) = truths.get(&ch.block) else {
            continue;
        };
        let cond_true_means_key = ch.cc == "eq";
        let cond_is_true = if cond_true_means_key {
            *found_key_truth
        } else {
            !*found_key_truth
        };
        let target_spec = if cond_is_true {
            &ch.true_spec
        } else {
            &ch.false_spec
        };
        let target_label = if cond_is_true {
            &ch.true_label
        } else {
            &ch.false_label
        };
        let Some(&bi) = cfg.idx.get(&ch.block) else {
            continue;
        };
        let Some(ti) = fn_.blocks[bi].terminator_idx() else {
            continue;
        };
        if fn_.blocks[bi].insts[ti].op_base() != "brif" {
            continue;
        }
        let new_term = ClifInst::parse(&format!("jump {target_spec}"));
        fn_.blocks[bi].insts[ti] = new_term;
        folded_blocks.insert(ch.block.clone());
        let mut act = RewriteAction::new("dominated_tag_check")
            .rule("dominated_duplicate_tag_check_elimination")
            .block(&ch.block)
            .description(format!(
                "folded dominated duplicate check {} in {} directly to {}",
                ch.key_str(),
                ch.block,
                target_label
            ));
        act.branches_removed = 1;
        if ch.is_tag {
            act.tag_checks_removed = 1;
        }
        actions.push(act);
    }
    actions
}

const TAG_UNINIT: i32 = -1;
const TAG_TOP: i32 = -2;
const TAG_CONFLICT: i32 = -3;

fn tag_join(a: i32, b: i32) -> i32 {
    if a == TAG_UNINIT {
        return b;
    }
    if b == TAG_UNINIT {
        return a;
    }
    if a < 0 || b < 0 {
        return TAG_TOP;
    }
    if a == b {
        a
    } else {
        TAG_TOP
    }
}

fn tag_refine(a: i32, k: i32) -> i32 {
    if a == TAG_UNINIT || a == TAG_TOP {
        return k;
    }
    if a < 0 {
        return a;
    }
    if a == k {
        k
    } else {
        TAG_CONFLICT
    }
}

struct TagAnalysis<'a> {
    fn_: &'a ClifFunction,
    facts: &'a ValueFacts,
    cfg: &'a Cfg,
    ref_constraints: HashMap<String, Vec<(usize, i32)>>,
    edge_refine: HashMap<usize, (String, i32, bool)>,
    leaf_cache: HashMap<String, String>,
}

impl<'a> TagAnalysis<'a> {
    fn leaf_of(&mut self, v: &str) -> String {
        let vv = v.trim();
        if let Some(c) = self.leaf_cache.get(vv) {
            return c.clone();
        }
        let mut cur = self.facts.resolve(vv).to_string();
        let mut seen = 0;
        loop {
            if self.facts.param_info.contains_key(&cur)
                || self.facts.get_const_with(&cur, self.fn_).is_some()
            {
                break;
            }
            let Some(inst) = self.facts.producer_inst(self.fn_, &cur) else {
                break;
            };
            if inst.op_base() == "iconst" {
                break;
            }
            if inst_is_ireduce_i32(inst) {
                let args = split_top_level(&inst.operands, ',');
                if args.len() == 1 {
                    let nxt = self.facts.resolve(&args[0]).to_string();
                    if nxt != cur {
                        cur = nxt;
                        seen += 1;
                        if seen < 64 {
                            continue;
                        }
                    }
                }
            }
            break;
        }
        self.leaf_cache.insert(vv.to_string(), cur.clone());
        cur
    }
    fn const_of_leaf(&self, leaf: &str) -> Option<i128> {
        if let Some(c) = self.facts.get_const_with(leaf, self.fn_) {
            return Some(c);
        }
        self.facts.producer_inst(self.fn_, leaf).and_then(|inst| {
            if inst.op_base() == "iconst" {
                parse_int_imm(&inst.operands)
            } else {
                None
            }
        })
    }
    fn fact_at_leaf(&self, leaf: &str, block_idx: usize, param_fact: &HashMap<String, i32>) -> i32 {
        let mut f = if let Some(&(pb, _)) = self.facts.param_info.get(leaf) {
            if pb == block_idx || self.cfg.dom_i(pb, block_idx) {
                param_fact.get(leaf).copied().unwrap_or(TAG_UNINIT)
            } else {
                TAG_TOP
            }
        } else if let Some(c) = self.const_of_leaf(leaf) {
            if (0..=255).contains(&c) {
                c as i32
            } else {
                TAG_TOP
            }
        } else {
            TAG_TOP
        };
        if let Some(cons) = self.ref_constraints.get(leaf) {
            for &(target_idx, k) in cons {
                if target_idx == block_idx || self.cfg.dom_i(target_idx, block_idx) {
                    f = tag_refine(f, k);
                }
            }
        }
        f
    }
    fn edge_arg_fact(
        &mut self,
        arg: &str,
        pred_idx: usize,
        edge: &CfgEdge,
        param_fact: &HashMap<String, i32>,
    ) -> i32 {
        let leaf = self.leaf_of(arg);
        let mut f = self.fact_at_leaf(&leaf, pred_idx, param_fact);
        if let Some((base_leaf, k, want_true)) = self.edge_refine.get(&pred_idx) {
            let is_true = edge.kind == EdgeKind::True;
            if *base_leaf == leaf && is_true == *want_true {
                f = tag_refine(f, *k);
            }
        }
        f
    }
    fn eval_param(&mut self, pv: &str, param_fact: &HashMap<String, i32>) -> i32 {
        let Some(&(pblock, pidx)) = self.facts.param_info.get(pv) else {
            return TAG_TOP;
        };
        let Some(&bi) = self.cfg.idx.get(&self.fn_.blocks[pblock].label) else {
            return TAG_TOP;
        };
        if !self.cfg.reachable[bi] || bi == self.cfg.entry {
            return TAG_TOP;
        }
        let cfg_ref = self.cfg;
        let mut f = TAG_UNINIT;
        for &ei in &cfg_ref.in_edges[bi] {
            let edge = &cfg_ref.edges[ei];
            if !cfg_ref.reachable[edge.src] {
                continue;
            }
            let ff = if pidx < edge.args.len() {
                let arg = edge.args[pidx].as_str();
                self.edge_arg_fact(arg, edge.src, edge, param_fact)
            } else {
                TAG_TOP
            };
            f = tag_join(f, ff);
        }
        if f == TAG_UNINIT {
            TAG_TOP
        } else {
            f
        }
    }
}

fn tag_leaf_token(v: &str, fn_: &ClifFunction, facts: &ValueFacts) -> String {
    let mut cur = facts.resolve(v.trim()).to_string();
    let mut seen = 0;
    loop {
        if facts.param_info.contains_key(&cur) || facts.get_const_with(&cur, fn_).is_some() {
            break;
        }
        let Some(inst) = facts.producer_inst(fn_, &cur) else {
            break;
        };
        if inst.op_base() == "iconst" {
            break;
        }
        if inst_is_ireduce_i32(inst) {
            let args = split_top_level(&inst.operands, ',');
            if args.len() == 1 {
                let nxt = facts.resolve(&args[0]).to_string();
                if nxt != cur {
                    cur = nxt;
                    seen += 1;
                    if seen < 64 {
                        continue;
                    }
                }
            }
        }
        break;
    }
    cur
}

fn needs_global_tag_propagation(
    fn_: &ClifFunction,
    facts: &ValueFacts,
    checks: &[CheckInfo],
) -> bool {
    for ch in checks {
        let leaf = tag_leaf_token(&ch.base, fn_, facts);
        if facts.get_const_with(&leaf, fn_).is_some() {
            return true;
        }
        if let Some(&(pb, _)) = facts.param_info.get(&leaf) {
            if fn_.blocks.get(pb).map(|b| b.label.as_str()) != Some("block0") {
                return true;
            }
        }
    }
    false
}

fn pass_global_tag_propagation(
    fn_: &mut ClifFunction,
    facts: &ValueFacts,
    cfg: &Cfg,
    checks: &[CheckInfo],
) -> Vec<RewriteAction> {
    let mut actions = Vec::new();
    if checks.is_empty() || cfg.n == 0 {
        return actions;
    }
    struct TagFold {
        block: String,
        target_spec: String,
        target_label: String,
        base: String,
        key_str: String,
        const_val: i64,
        is_tag: bool,
        fact: i32,
    }
    let folds: Vec<TagFold> = {
        let mut ta = TagAnalysis {
            fn_,
            facts,
            cfg,
            ref_constraints: HashMap::new(),
            edge_refine: HashMap::new(),
            leaf_cache: HashMap::new(),
        };
        struct Eligible {
            idx: usize,
            leaf: String,
            bi: usize,
        }
        let mut eligible: Vec<Eligible> = Vec::new();
        for (ci, ch) in checks.iter().enumerate() {
            let Some(&bi) = cfg.idx.get(&ch.block) else {
                continue;
            };
            if !cfg.reachable[bi] {
                continue;
            }
            if !(ch.is_tag || value_is_i32(&ch.base, facts, fn_)) {
                continue;
            }
            let leaf = ta.leaf_of(&ch.base);
            eligible.push(Eligible {
                idx: ci,
                leaf,
                bi,
            });
        }
        if eligible.is_empty() {
            return actions;
        }
        let mut relevant: HashSet<String> = HashSet::new();
        let mut queue: VecDeque<String> = VecDeque::new();
        let mut rev_deps: HashMap<String, Vec<String>> = HashMap::new();
        for e in &eligible {
            if facts.param_info.contains_key(&e.leaf) && relevant.insert(e.leaf.clone()) {
                queue.push_back(e.leaf.clone());
            }
        }
        while let Some(pv) = queue.pop_front() {
            let Some(&(pblock, pidx)) = facts.param_info.get(&pv) else {
                continue;
            };
            let Some(&bi) = cfg.idx.get(&fn_.blocks[pblock].label) else {
                continue;
            };
            let edge_ids = cfg.in_edges[bi].clone();
            let mut seen_leaf: HashSet<String> = HashSet::new();
            for ei in edge_ids {
                let edge = &cfg.edges[ei];
                let pi = edge.src;
                if !cfg.reachable[pi] {
                    continue;
                }
                if pidx < edge.args.len() {
                    let arg_leaf = ta.leaf_of(&edge.args[pidx]);
                    if facts.param_info.contains_key(&arg_leaf)
                        && seen_leaf.insert(arg_leaf.clone())
                    {
                        if relevant.insert(arg_leaf.clone()) {
                            queue.push_back(arg_leaf.clone());
                        }
                        rev_deps.entry(arg_leaf).or_default().push(pv.clone());
                    }
                }
            }
        }
        for e in &eligible {
            if !(0..=255).contains(&checks[e.idx].const_val) {
                continue;
            }
            let k = checks[e.idx].const_val as i32;
            let src_idx = e.bi;
            let (target_label, want_true) = if checks[e.idx].cc == "eq" {
                (&checks[e.idx].true_label, true)
            } else {
                (&checks[e.idx].false_label, false)
            };
            if let Some(&target_idx) = cfg.idx.get(target_label) {
                if cfg.reachable[target_idx] && target_idx != src_idx {
                    let mut unique = true;
                    for &pei in &cfg.in_edges[target_idx] {
                        let q = cfg.edges[pei].src;
                        if q != src_idx && !cfg.dom_i(target_idx, q) {
                            unique = false;
                            break;
                        }
                    }
                    if unique {
                        ta.ref_constraints
                            .entry(e.leaf.clone())
                            .or_default()
                            .push((target_idx, k));
                    }
                }
            }
            ta.edge_refine
                .insert(src_idx, (e.leaf.clone(), k, want_true));
        }
        let mut param_fact: HashMap<String, i32> = relevant
            .iter()
            .map(|pv| (pv.clone(), TAG_UNINIT))
            .collect();
        let mut work: VecDeque<String> = relevant.iter().cloned().collect();
        let mut in_work: HashSet<String> = relevant.clone();
        let mut updates = 0usize;
        let cap = 2000usize.max(relevant.len() * 8);
        let mut exceeded = false;
        while let Some(pv) = work.pop_front() {
            in_work.remove(&pv);
            updates += 1;
            if updates > cap {
                exceeded = true;
                break;
            }
            let new = ta.eval_param(&pv, &param_fact);
            if new != *param_fact.get(&pv).unwrap_or(&TAG_UNINIT) {
                param_fact.insert(pv.clone(), new);
                if let Some(deps) = rev_deps.get(&pv) {
                    for dep in deps {
                        if in_work.insert(dep.clone()) {
                            work.push_back(dep.clone());
                        }
                    }
                }
            }
        }
        if exceeded {
            for pv in &relevant {
                param_fact.insert(pv.clone(), TAG_TOP);
            }
        }
        let mut folds = Vec::new();
        let mut folded_blocks: HashSet<String> = HashSet::new();
        for e in &eligible {
            if folded_blocks.contains(&checks[e.idx].block) {
                continue;
            }
            let fact = ta.fact_at_leaf(&e.leaf, e.bi, &param_fact);
            if fact < 0 {
                continue;
            }
            let cond_true = if checks[e.idx].cc == "eq" {
                fact == checks[e.idx].const_val as i32
            } else {
                fact != checks[e.idx].const_val as i32
            };
            let target_spec = if cond_true {
                checks[e.idx].true_spec.clone()
            } else {
                checks[e.idx].false_spec.clone()
            };
            let target_label = if cond_true {
                checks[e.idx].true_label.clone()
            } else {
                checks[e.idx].false_label.clone()
            };
            folded_blocks.insert(checks[e.idx].block.clone());
            folds.push(TagFold {
                block: checks[e.idx].block.clone(),
                target_spec,
                target_label,
                base: checks[e.idx].base.clone(),
                key_str: checks[e.idx].key_str(),
                const_val: checks[e.idx].const_val,
                is_tag: checks[e.idx].is_tag,
                fact,
            });
        }
        folds
    };
    for f in folds {
        let Some(&bi) = cfg.idx.get(&f.block) else {
            continue;
        };
        let Some(ti) = fn_.blocks[bi].terminator_idx() else {
            continue;
        };
        if fn_.blocks[bi].insts[ti].op_base() != "brif" {
            continue;
        }
        fn_.blocks[bi].insts[ti] = ClifInst::parse(&format!("jump {}", f.target_spec));
        let mut act = RewriteAction::new("global_tag_fold")
            .rule("global_block_param_tag_propagation")
            .block(&f.block)
            .description(format!(
                "propagated KnownTag({}) to {} in {}; folded tag check {} to {}",
                f.fact, f.base, f.block, f.key_str, f.target_label
            ));
        act.branches_removed = 1;
        if f.is_tag {
            act.tag_checks_removed = 1;
        }
        let _ = f.const_val;
        actions.push(act);
    }
    actions
}

// ---------------------------------------------------------------------------
// Pass I/L: bounded loop tag check hoisting + multi-param tag versioning
// ---------------------------------------------------------------------------

struct KnownTagProver<'a> {
    fn_: &'a ClifFunction,
    facts: &'a ValueFacts,
    cfg: &'a Cfg,
    memo: HashMap<String, Option<u32>>,
    in_prog: HashSet<String>,
}

impl<'a> KnownTagProver<'a> {
    fn known(&mut self, v: &str) -> Option<u32> {
        let rv = self.facts.resolve(v.trim()).to_string();
        if let Some(&m) = self.memo.get(&rv) {
            return m;
        }
        if self.in_prog.contains(&rv) {
            return None;
        }
        if let Some(c) = self.facts.get_const_with(&rv, self.fn_) {
            let res = (c as u64 & 0xffff_ffff) as u32;
            self.memo.insert(rv, Some(res));
            return Some(res);
        }
        if let Some(&(pblock, pidx)) = self.facts.param_info.get(&rv) {
            if pblock >= self.cfg.n || !self.cfg.reachable[pblock] || pblock == self.cfg.entry
            {
                self.memo.insert(rv, None);
                return None;
            }
            let mut edge_info: Vec<(usize, Option<String>)> = Vec::new();
            for &ei in &self.cfg.in_edges[pblock] {
                let e = &self.cfg.edges[ei];
                if !self.cfg.reachable[e.src] {
                    continue;
                }
                let arg = if pidx < e.args.len() {
                    Some(e.args[pidx].trim().to_string())
                } else {
                    None
                };
                edge_info.push((e.src, arg));
            }
            self.in_prog.insert(rv.clone());
            let mut common: Option<u32> = None;
            let mut ok = true;
            for (src, arg_opt) in edge_info {
                let Some(arg) = arg_opt else {
                    ok = false;
                    break;
                };
                if src == pblock && self.facts.resolve(&arg) == rv.as_str() {
                    continue;
                }
                if self.facts.resolve(&arg) == rv.as_str() {
                    continue;
                }
                match self.known(&arg) {
                    Some(t) => {
                        if let Some(c) = common {
                            if c != t {
                                ok = false;
                                break;
                            }
                        } else {
                            common = Some(t);
                        }
                    }
                    None => {
                        ok = false;
                        break;
                    }
                }
            }
            self.in_prog.remove(&rv);
            let res = if ok && common.is_some() { common } else { None };
            self.memo.insert(rv, res);
            return res;
        }
        let fn_ref = self.fn_;
        let Some(inst) = self.facts.producer_inst(fn_ref, &rv) else {
            self.memo.insert(rv, None);
            return None;
        };
        let opb = inst.op_base().to_string();
        self.in_prog.insert(rv.clone());
        let mut res: Option<u32> = None;
        if opb == "iconst" {
            if let Some(c) = parse_int_imm(&inst.operands) {
                res = Some((c as u64 & 0xffff_ffff) as u32);
            }
        } else if opb == "ireduce" && (inst.opcode == "ireduce.i32" || inst.opcode == "ireduce")
        {
            let parts = split_top_level(&inst.operands, ',');
            if parts.len() == 1 {
                if let Some(t) = self.known(parts[0].trim()) {
                    res = Some(t & 0xffff_ffff);
                }
            }
        } else if opb == "select" {
            let parts = split_top_level(&inst.operands, ',');
            if parts.len() == 3 {
                let t1 = self.known(parts[1].trim());
                let t2 = self.known(parts[2].trim());
                if let (Some(a), Some(b)) = (t1, t2) {
                    if a == b {
                        res = Some(a);
                    }
                }
            }
        }
        self.in_prog.remove(&rv);
        self.memo.insert(rv, res);
        res
    }
}

fn prove_known_tag_value(facts: &ValueFacts, cfg: &Cfg, fn_: &ClifFunction, v: &str) -> Option<u32> {
    let mut p = KnownTagProver {
        fn_,
        facts,
        cfg,
        memo: HashMap::new(),
        in_prog: HashSet::new(),
    };
    p.known(v)
}

fn find_header_param_index(
    val: &str,
    val_to_hidx: &HashMap<String, usize>,
    facts: &ValueFacts,
    fn_: &ClifFunction,
) -> Option<usize> {
    let raw = val.trim();
    if let Some(&h) = val_to_hidx.get(raw) {
        return Some(h);
    }
    let mut cur = facts.resolve(raw).to_string();
    let mut seen: HashSet<String> = HashSet::new();
    while !cur.is_empty() && seen.insert(cur.clone()) {
        if let Some(&hidx) = val_to_hidx.get(&cur) {
            return Some(hidx);
        }
        let Some(inst) = facts.producer_inst(fn_, &cur) else {
            break;
        };
        let opb = inst.op_base();
        if matches!(opb, "ireduce" | "uextend" | "sextend") {
            let parts = split_top_level(&inst.operands, ',');
            if parts.len() != 1 {
                break;
            }
            cur = facts.resolve(parts[0].trim()).to_string();
            continue;
        }
        break;
    }
    None
}

fn def_block_idx(facts: &ValueFacts, v: &str) -> Option<usize> {
    let rv = facts.resolve(v.trim());
    if let Some(&(pb, _)) = facts.param_info.get(rv) {
        return Some(pb);
    }
    facts.producer_block(rv)
}

/// Bounded loop-node discovery for a back-edge header: abort as soon as more
/// than `max_nodes` nodes are discovered (keeps huge-function scanning O(1)).
fn loop_nodes_bounded(cfg: &Cfg, header: usize, max_nodes: usize) -> Option<Vec<usize>> {
    if header >= cfg.n || cfg.tin[header] == -1 {
        return None;
    }
    let mut body: Vec<usize> = vec![header];
    let mut in_body: HashSet<usize> = HashSet::new();
    in_body.insert(header);
    let in_edges: Vec<usize> = cfg.in_edges[header].clone();
    for ei in in_edges {
        let p = cfg.edges[ei].src;
        if !cfg.dom_i(header, p) {
            continue;
        }
        let mut stack = vec![p];
        while let Some(cur) = stack.pop() {
            if in_body.contains(&cur) || !cfg.dom_i(header, cur) {
                continue;
            }
            in_body.insert(cur);
            body.push(cur);
            if body.len() > max_nodes {
                return None;
            }
            for &pei in &cfg.in_edges[cur] {
                let q = cfg.edges[pei].src;
                if !in_body.contains(&q) && cfg.dom_i(header, q) {
                    stack.push(q);
                }
            }
        }
    }
    Some(body)
}

fn loop_code_inst_count(fn_: &ClifFunction, nodes: &[usize]) -> usize {
    let mut n = 0usize;
    for &bi in nodes {
        if let Some(b) = fn_.blocks.get(bi) {
            n += b.code_insts().count();
        }
    }
    n
}

fn pass_loop_tag_hoist(
    fn_: &mut ClifFunction,
    facts: &ValueFacts,
    cfg: &Cfg,
    checks: &[CheckInfo],
) -> Vec<RewriteAction> {
    let mut actions = Vec::new();
    let bmap = &cfg.idx;
    let entry_label = cfg.labels.get(cfg.entry).cloned().unwrap_or_default();
    let check_blocks: HashSet<&str> = checks
        .iter()
        .filter(|c| c.is_tag)
        .map(|c| c.block.as_str())
        .collect();
    let candidates: Vec<&CheckInfo> = checks
        .iter()
        .filter(|ch| {
            ch.is_tag
                && ch.const_val == 1
                && ch.cc == "eq"
                && !check_blocks.contains(ch.true_label.as_str())
                && bmap.contains_key(&ch.block)
                && bmap
                    .get(&ch.false_label)
                    .map(|&bi| fn_.blocks[bi].cold)
                    .unwrap_or(false)
        })
        .collect();
    if candidates.is_empty() {
        return actions;
    }
    for ch in candidates {
        if ch.block == entry_label || fn_.versioned_headers.contains(&ch.block) {
            continue;
        }
        let Some(&hi) = bmap.get(&ch.block) else {
            continue;
        };
        let bedges = cfg.backedges_into(hi);
        if bedges.is_empty() {
            continue;
        }
        let h_params: Vec<(String, String)> = fn_.blocks[hi].params.clone();
        let param_idx = h_params.iter().position(|(pv, _)| {
            facts.resolve(pv) == ch.base.as_str()
                || pv == &ch.base
                || facts.resolve(&ch.base) == facts.resolve(pv)
        });
        let Some(param_idx) = param_idx else { continue };
        let mut ok_all = true;
        for &be in &bedges {
            let e = &cfg.edges[be];
            if param_idx >= e.args.len() {
                ok_all = false;
                break;
            }
            let arg = e.args[param_idx].trim();
            let cval = facts.get_const_with(arg, fn_);
            let rarg = facts.resolve(arg);
            let same = rarg == ch.base.as_str() || rarg == facts.resolve(&ch.base);
            if !(cval == Some(1) || same) {
                ok_all = false;
                break;
            }
        }
        if !ok_all {
            continue;
        }
        let orig_insts: Vec<ClifInst> = fn_.blocks[hi].insts.clone();
        let Some(term_idx) = fn_.blocks[hi].terminator_idx() else {
            continue;
        };
        let term = &orig_insts[term_idx];
        if term.op_base() != "brif" || term.opcode != "brif" {
            continue;
        }
        let mut chain_inst_ids: HashSet<usize> = HashSet::new();
        let mut res_to_idx: HashMap<String, usize> = HashMap::new();
        for (idx, inst) in orig_insts.iter().enumerate() {
            for r in &inst.results {
                res_to_idx.insert(r.clone(), idx);
            }
        }
        let mut work: Vec<String> = vec![ch.cond.clone()];
        while let Some(val) = work.pop() {
            let rv = facts.resolve(&val).to_string();
            for cand_v in [val, rv] {
                if cand_v.is_empty() {
                    continue;
                }
                if let Some(&idx) = res_to_idx.get(&cand_v) {
                    if chain_inst_ids.insert(idx) {
                        for u in orig_insts[idx].uses_values() {
                            work.push(u);
                        }
                    }
                }
            }
        }
        let alias_indices: Vec<usize> = orig_insts
            .iter()
            .enumerate()
            .filter(|(_, i)| i.is_alias && !i.opcode.is_empty())
            .map(|(i, _)| i)
            .collect();
        let mut safe_header = true;
        for (idx, inst) in orig_insts.iter().enumerate() {
            if inst.opcode.is_empty() || idx == term_idx {
                continue;
            }
            if inst.is_alias || chain_inst_ids.contains(&idx) {
                continue;
            }
            if !matches!(
                inst.op_base(),
                "iconst" | "f32const" | "f64const" | "bconst" | "null" | "true" | "false"
            ) {
                safe_header = false;
                break;
            }
        }
        if !safe_header {
            continue;
        }
        let parts = split_top_level(&term.operands, ',');
        if parts.len() != 3 {
            continue;
        }
        let true_spec = parts[1].trim().to_string();
        let false_spec = parts[2].trim().to_string();
        let (true_label, true_args) = parse_block_spec(&true_spec);
        if true_label == ch.block {
            continue;
        }
        let Some(loop_nodes) = loop_nodes_bounded(cfg, hi, 25) else {
            continue;
        };
        if loop_nodes.len() <= 1 || loop_nodes.len() > 25 {
            continue;
        }
        if loop_code_inst_count(fn_, &loop_nodes) > 250 {
            continue;
        }
        let mut avoid: HashSet<&str> = HashSet::new();
        avoid.insert(ch.block.as_str());
        let rename_blocks = reachable_avoiding(fn_, bmap, &true_label, &avoid);
        let false_reach = reachable_avoiding(fn_, bmap, &ch.false_label, &avoid);
        let old_params: Vec<String> = h_params.iter().map(|(v, _)| v.clone()).collect();
        let old_aliases: Vec<String> = alias_indices
            .iter()
            .filter_map(|&i| orig_insts[i].results.first().cloned())
            .collect();
        let old_names: HashSet<String> = old_params
            .iter()
            .chain(old_aliases.iter())
            .cloned()
            .collect();
        let shared: HashSet<&String> = rename_blocks.intersection(&false_reach).collect();
        let mut ambiguous = false;
        for blk in &fn_.blocks {
            if !shared.contains(&blk.label) {
                continue;
            }
            for inst in &blk.insts {
                if inst
                    .uses_values()
                    .iter()
                    .any(|v| old_names.contains(v))
                {
                    ambiguous = true;
                    break;
                }
            }
            if ambiguous {
                break;
            }
        }
        if ambiguous {
            continue;
        }
        let mut bad_use = false;
        for blk in &fn_.blocks {
            if blk.label == ch.block
                || rename_blocks.contains(&blk.label)
                || false_reach.contains(&blk.label)
            {
                continue;
            }
            for inst in &blk.insts {
                if inst
                    .uses_values()
                    .iter()
                    .any(|v| old_names.contains(v))
                {
                    bad_use = true;
                    break;
                }
            }
            if bad_use {
                break;
            }
        }
        if bad_use {
            continue;
        }
        let mut fblocks = FreshBlockIds::new(fn_);
        let fast_label = fblocks.new_label();
        let mut fresh = FreshIds::new(facts.max_v);
        let new_params: Vec<(String, String)> = h_params
            .iter()
            .map(|(_, ty)| (fresh.new_v(), ty.clone()))
            .collect();
        let fresh_alias_names: Vec<String> =
            old_aliases.iter().map(|_| fresh.new_v()).collect();
        let mut rename_map: HashMap<String, String> = HashMap::new();
        for ((pv, _), (np, _)) in h_params.iter().zip(new_params.iter()) {
            rename_map.insert(pv.clone(), np.clone());
        }
        for (old_a, new_a) in old_aliases.iter().zip(fresh_alias_names.iter()) {
            rename_map.insert(old_a.clone(), new_a.clone());
        }
        let mut guard_insts: Vec<ClifInst> = Vec::new();
        for (idx, inst) in orig_insts.iter().enumerate() {
            if inst.opcode.is_empty() || idx == term_idx {
                continue;
            }
            guard_insts.push(ClifInst::parse(&inst.raw));
        }
        let old_param_arg_str = old_params.join(", ");
        let new_true_spec = if old_param_arg_str.is_empty() {
            fast_label.clone()
        } else {
            format!("{fast_label}({old_param_arg_str})")
        };
        guard_insts.push(ClifInst::parse(&format!(
            "brif {}, {}, {}",
            ch.cond, new_true_spec, false_spec
        )));
        let mut fast_lines: Vec<String> = Vec::new();
        for (old_a, new_a) in old_aliases.iter().zip(fresh_alias_names.iter()) {
            let mut target = facts.resolve(old_a).to_string();
            if target == *old_a {
                for &i in &alias_indices {
                    if orig_insts[i].results.first().map(|s| s.as_str()) == Some(old_a.as_str())
                    {
                        if let Some(t) = orig_insts[i].alias_target.as_ref() {
                            target = t.clone();
                        }
                        break;
                    }
                }
            }
            let mapped_target = rename_map.get(&target).cloned().unwrap_or(target);
            fast_lines.push(format!("{new_a} -> {mapped_target}"));
        }
        if fast_lines.is_empty() && !old_aliases.is_empty() {
            continue;
        }
        let mapped_true_args: Vec<String> = true_args
            .iter()
            .map(|a| replace_value_tokens(a.trim(), &rename_map))
            .collect();
        let mapped_true_spec = if mapped_true_args.is_empty() {
            true_label.clone()
        } else {
            format!("{true_label}({})", mapped_true_args.join(", "))
        };
        fast_lines.push(format!("jump {mapped_true_spec}"));
        let fast_header = format!(
            "{fast_label}({}):",
            new_params
                .iter()
                .map(|(np, ty)| format!("{np}: {ty}"))
                .collect::<Vec<_>>()
                .join(", ")
        );
        let fast_blk = ClifBlock {
            label: fast_label.clone(),
            params: new_params.clone(),
            cold: false,
            header_raw: fast_header,
            insts: fast_lines.iter().map(|l| ClifInst::parse(l)).collect(),
        };
        // Apply renames/backedge retargeting in true-reachable region.
        for bi in 0..fn_.blocks.len() {
            if !rename_blocks.contains(&fn_.blocks[bi].label) {
                continue;
            }
            let n_insts = fn_.blocks[bi].insts.len();
            for ii in 0..n_insts {
                let inst = &fn_.blocks[bi].insts[ii];
                if inst.opcode.is_empty() {
                    continue;
                }
                if inst.uses_values().iter().any(|v| rename_map.contains_key(v)) {
                    let ni = replace_inst_tokens(inst, Some(&rename_map), None);
                    fn_.blocks[bi].insts[ii] = ni;
                }
            }
            let term_edges_cur = block_edges(&fn_.blocks[bi]);
            if term_edges_cur.iter().any(|e| e.dst == ch.block) {
                if let Some(ti) = fn_.blocks[bi].terminator_idx() {
                    let mut lm: HashMap<String, String> = HashMap::new();
                    lm.insert(ch.block.clone(), fast_label.clone());
                    let raw_new = replace_block_tokens(&fn_.blocks[bi].insts[ti].raw, &lm);
                    fn_.blocks[bi].insts[ti] = ClifInst::parse(&raw_new);
                }
            }
        }
        // Guard keeps original header label/params/aliases/check chain.
        fn_.blocks[hi].insts = guard_insts;
        fn_.blocks.insert(hi + 1, fast_blk);
        fn_.versioned_headers.insert(ch.block.clone());
        if fresh.next > 1 {
            fn_.max_v = fn_.max_v.max(fresh.next - 1);
        }
        let mut act = RewriteAction::new("loop_tag_check_hoist")
            .rule("loop_invariant_tag_check_hoisting")
            .block(&ch.block)
            .description(format!(
                "hoisted loop-invariant tag check {} in {} into pre-header guard; fast header {} has 0 tag checks on loop back-edges",
                ch.key_str(), ch.block, fast_label
            ))
            .extra("fast_header", serde_json::json!(fast_label))
            .extra("check", serde_json::json!(ch.key_str()))
            .extra("tag_checks_hoisted", serde_json::json!(1));
        act.tag_checks_removed = 0;
        actions.push(act);
        return actions;
    }
    actions
}

struct UsesIndex {
    uses: Vec<Vec<(u32, u32)>>,
}

impl UsesIndex {
    fn build(fn_: &ClifFunction) -> Self {
        let len = fn_.max_v as usize + 1;
        let mut uses: Vec<Vec<(u32, u32)>> = vec![Vec::new(); len];
        for (bi, blk) in fn_.blocks.iter().enumerate() {
            for (ii, inst) in blk.insts.iter().enumerate() {
                if inst.opcode.is_empty() {
                    continue;
                }
                for u in inst.uses_values() {
                    if let Some(id) = parse_v_id(&u) {
                        if (id as usize) < len {
                            uses[id as usize].push((bi as u32, ii as u32));
                        }
                    }
                }
            }
        }
        Self { uses }
    }
    fn get(&self, v: &str) -> &[(u32, u32)] {
        parse_v_id(v)
            .and_then(|id| self.uses.get(id as usize).map(|v| v.as_slice()))
            .unwrap_or(&[])
    }
}

struct ChainRec {
    block: String,
    ch: CheckInfo,
    hidx: usize,
    k: i64,
}

#[allow(clippy::too_many_arguments)]
fn try_version_loop_tag(
    fn_: &mut ClifFunction,
    facts: &ValueFacts,
    cfg: &Cfg,
    checks_by_block: &HashMap<&str, &CheckInfo>,
    header_label: &str,
    bedges: &[usize],
    actions: &mut Vec<RewriteAction>,
    uses_idx: &UsesIndex,
) -> bool {
    let bmap = &cfg.idx;
    let Some(&hi) = bmap.get(header_label) else {
        return false;
    };
    let h_params: Vec<(String, String)> = fn_.blocks[hi].params.clone();
    if h_params.is_empty() || hi == cfg.entry {
        return false;
    }
    // Quick necessary-condition prefilter: header (or its unconditional jump
    // target) must contain a tag-eq check, otherwise chain_records is empty.
    let header_has_check = checks_by_block
        .get(header_label)
        .map(|c| c.is_tag && c.cc == "eq")
        .unwrap_or(false);
    if !header_has_check {
        let term = fn_.blocks[hi].terminator();
        let mut ok = false;
        if let Some(t) = term {
            if t.op_base() == "jump" {
                let (nxt, _) = parse_block_spec_ref(&t.operands);
                if let Some(&ni) = bmap.get(nxt) {
                    if checks_by_block
                        .get(nxt)
                        .map(|c| c.is_tag && c.cc == "eq")
                        .unwrap_or(false)
                    {
                        let preds: Vec<usize> = cfg.in_edges[ni]
                            .iter()
                            .map(|&e| cfg.edges[e].src)
                            .filter(|&s| cfg.reachable[s])
                            .collect();
                        ok = preds.len() == 1 && preds[0] == hi;
                    }
                }
            }
        }
        if !ok {
            return false;
        }
    }
    let Some(loop_nodes_vec) = loop_nodes_bounded(cfg, hi, 25) else {
        return false;
    };
    if loop_nodes_vec.len() <= 1 || loop_nodes_vec.len() > 25 {
        return false;
    }
    if loop_code_inst_count(fn_, &loop_nodes_vec) > 250 {
        return false;
    }
    let loop_nodes: HashSet<usize> = loop_nodes_vec.iter().copied().collect();
    let nparams = h_params.len();
    let pre_edges: Vec<usize> = cfg.in_edges[hi]
        .iter()
        .copied()
        .filter(|&ei| {
            let e = &cfg.edges[ei];
            !loop_nodes.contains(&e.src) && cfg.reachable[e.src]
        })
        .collect();
    if pre_edges.is_empty() {
        return false;
    }
    for &ei in &pre_edges {
        if cfg.edges[ei].args.len() != nparams {
            return false;
        }
    }

    let mut block_maps: HashMap<String, HashMap<String, usize>> = HashMap::new();
    let mut cur_map: HashMap<String, usize> = h_params
        .iter()
        .enumerate()
        .map(|(i, (pv, _))| (pv.clone(), i))
        .collect();
    block_maps.insert(header_label.to_string(), cur_map.clone());
    let mut chain_records: Vec<ChainRec> = Vec::new();
    let mut cur = header_label.to_string();
    let mut seen_chain: HashSet<String> = HashSet::new();
    seen_chain.insert(header_label.to_string());
    let mut guard_source_blocks: Vec<String> = vec![header_label.to_string()];

    loop {
        let Some(&ci) = bmap.get(&cur) else {
            break;
        };
        let ch_opt = checks_by_block.get(cur.as_str()).copied();
        let mut check_ok = false;
        if let Some(ch) = ch_opt {
            if ch.is_tag && ch.cc == "eq" {
                let false_is_cold = bmap
                    .get(&ch.false_label)
                    .map(|&bi| fn_.blocks[bi].cold)
                    .unwrap_or(false)
                    || !bmap
                        .get(&ch.false_label)
                        .map(|&bi| loop_nodes.contains(&bi))
                        .unwrap_or(false);
                if false_is_cold {
                    if let Some(hidx) = find_header_param_index(&ch.base, &cur_map, facts, fn_) {
                        if hidx < nparams {
                            check_ok = true;
                        }
                    }
                }
            }
        }
        if check_ok {
            let ch = ch_opt.unwrap();
            let Some(term) = fn_.blocks[ci].terminator() else {
                return false;
            };
            if term.op_base() != "brif" {
                return false;
            }
            block_maps.insert(cur.clone(), cur_map.clone());
            let hidx = find_header_param_index(&ch.base, &cur_map, facts, fn_).unwrap();
            chain_records.push(ChainRec {
                block: cur.clone(),
                ch: ch.clone(),
                hidx,
                k: ch.const_val,
            });
            if !guard_source_blocks.iter().any(|s| s == &cur) {
                guard_source_blocks.push(cur.clone());
            }
            let (fast_label, fast_args) = parse_block_spec(&ch.true_spec);
            let cont = loop_nodes.contains(&bmap_fast_opt(bmap, &fast_label).unwrap_or(usize::MAX))
                && checks_by_block
                    .get(fast_label.as_str())
                    .map(|c| c.is_tag && c.cc == "eq")
                    .unwrap_or(false)
                && !seen_chain.contains(&fast_label)
                && fast_label != header_label;
            if cont {
                let ni = bmap.get(&fast_label).copied();
                let preds: Vec<usize> = match ni {
                    Some(ni) => cfg.in_edges[ni]
                        .iter()
                        .map(|&e| cfg.edges[e].src)
                        .filter(|&s| cfg.reachable[s])
                        .collect(),
                    None => Vec::new(),
                };
                if preds.len() == 1 && cfg.labels[preds[0]] == cur {
                    let fb_ok = bmap
                        .get(&fast_label)
                        .map(|&bi| fn_.blocks[bi].params.len() == fast_args.len())
                        .unwrap_or(false);
                    if fb_ok {
                        let fi = bmap[&fast_label];
                        let fb_params: Vec<String> = fn_.blocks[fi]
                            .params
                            .iter()
                            .map(|(pv, _)| pv.clone())
                            .collect();
                        let mut next_map = cur_map.clone();
                        for (pv, arg) in fb_params.iter().zip(fast_args.iter()) {
                            if let Some(h_arg) =
                                find_header_param_index(arg, &cur_map, facts, fn_)
                            {
                                next_map.insert(pv.clone(), h_arg);
                            }
                        }
                        seen_chain.insert(fast_label.clone());
                        cur = fast_label;
                        cur_map = next_map;
                        continue;
                    }
                }
            }
            break;
        } else if cur == header_label && chain_records.is_empty() {
            let term = fn_.blocks[ci].terminator();
            let mut advanced = false;
            if let Some(t) = term {
                if t.op_base() == "jump" {
                    let (nxt, nargs) = parse_block_spec_ref(&t.operands);
                    let nxt_s = nxt.to_string();
                    if bmap
                        .get(&nxt_s)
                        .map(|&ni| loop_nodes.contains(&ni))
                        .unwrap_or(false)
                        && nxt_s != header_label
                        && checks_by_block
                            .get(nxt_s.as_str())
                            .map(|c| c.is_tag && c.cc == "eq")
                            .unwrap_or(false)
                    {
                        if let Some(&ni) = bmap.get(&nxt_s) {
                            let preds: Vec<usize> = cfg.in_edges[ni]
                                .iter()
                                .map(|&e| cfg.edges[e].src)
                                .filter(|&s| cfg.reachable[s])
                                .collect();
                            if preds.len() == 1
                                && cfg.labels[preds[0]] == cur
                                && fn_.blocks[ni].params.len() == nargs.len()
                            {
                                let nb_params: Vec<String> = fn_.blocks[ni]
                                    .params
                                    .iter()
                                    .map(|(pv, _)| pv.clone())
                                    .collect();
                                let mut next_map = cur_map.clone();
                                for (pv, arg) in nb_params.iter().zip(nargs.iter()) {
                                    if let Some(h_arg) =
                                        find_header_param_index(arg, &cur_map, facts, fn_)
                                    {
                                        next_map.insert(pv.clone(), h_arg);
                                    }
                                }
                                block_maps.insert(nxt_s.clone(), next_map.clone());
                                cur = nxt_s.clone();
                                cur_map = next_map;
                                guard_source_blocks.push(nxt_s);
                                advanced = true;
                            }
                        }
                    }
                }
            }
            if advanced {
                continue;
            }
            break;
        } else {
            break;
        }
    }
    if chain_records.is_empty() {
        return false;
    }
    // Every backedge into the header must preserve every checked tag invariant.
    for crec in &chain_records {
        let pi = crec.hidx;
        let k = crec.k;
        if pi >= nparams {
            return false;
        }
        let pv = h_params[pi].0.clone();
        let rpv = facts.resolve(&pv).to_string();
        for &be in bedges {
            let e = &cfg.edges[be];
            if pi >= e.args.len() {
                return false;
            }
            let arg = e.args[pi].trim();
            let rarg = facts.resolve(arg);
            let preserved = rarg == rpv || arg == pv;
            if !preserved {
                match prove_known_tag_value(facts, cfg, fn_, arg) {
                    Some(t) if (t as i64 & 0xffff_ffff) == (k & 0xffff_ffff) => {}
                    _ => return false,
                }
            }
        }
    }
    // Backward-close check-chain instruction dependencies.
    let mut def_map: HashMap<String, (usize, usize)> = HashMap::new();
    for lab in &guard_source_blocks {
        let Some(&bi) = bmap.get(lab) else { continue };
        for (ii, inst) in fn_.blocks[bi].insts.iter().enumerate() {
            if inst.opcode.is_empty() {
                continue;
            }
            for r in &inst.results {
                def_map.insert(r.clone(), (bi, ii));
            }
        }
    }
    let mut global_chain_ids: HashSet<(usize, usize)> = HashSet::new();
    for crec in &chain_records {
        let mut ids_here: HashSet<(usize, usize)> = HashSet::new();
        let mut work: Vec<String> = vec![crec.ch.cond.clone()];
        while let Some(tok) = work.pop() {
            let rt = facts.resolve(&tok).to_string();
            for cv in [tok, rt] {
                if cv.is_empty() {
                    continue;
                }
                let Some(&(bi, ii)) = def_map.get(&cv) else {
                    continue;
                };
                if ids_here.contains(&(bi, ii)) {
                    continue;
                }
                let inst = &fn_.blocks[bi].insts[ii];
                if !is_pure_instance(inst) {
                    return false;
                }
                ids_here.insert((bi, ii));
                global_chain_ids.insert((bi, ii));
                for u in inst.uses_values() {
                    work.push(u);
                }
            }
        }
    }
    // Map check-terminator locations -> true/false target specs.
    let mut check_terms: HashMap<(usize, usize), (String, String)> = HashMap::new();
    for crec in &chain_records {
        let Some(&bi) = bmap.get(&crec.block) else { continue };
        if let Some(ti) = fn_.blocks[bi].terminator_idx() {
            let term = &fn_.blocks[bi].insts[ti];
            let parts = split_top_level(&term.operands, ',');
            if parts.len() >= 3 {
                check_terms.insert(
                    (bi, ti),
                    (parts[1].trim().to_string(), parts[2].trim().to_string()),
                );
            }
        }
    }
    let mut droppable_ids: HashSet<(usize, usize)> = global_chain_ids.clone();
    let mut changed_drop = true;
    while changed_drop {
        changed_drop = false;
        let current: Vec<(usize, usize)> = droppable_ids.iter().copied().collect();
        for oid in current {
            if !droppable_ids.contains(&oid) {
                continue;
            }
            let inst = &fn_.blocks[oid.0].insts[oid.1];
            let mut keep = false;
            for r in &inst.results {
                for &(ub, uii) in uses_idx.get(r) {
                    let uid = (ub as usize, uii as usize);
                    if let Some((tspec, _)) = check_terms.get(&uid) {
                        if tspec.contains('v')
                            && value_tokens(tspec).iter().any(|t| t == r)
                        {
                            keep = true;
                            break;
                        }
                        continue;
                    }
                    if global_chain_ids.contains(&uid) {
                        if !droppable_ids.contains(&uid) {
                            keep = true;
                            break;
                        }
                        continue;
                    }
                    keep = true;
                    break;
                }
                if keep {
                    break;
                }
            }
            if keep {
                droppable_ids.remove(&oid);
                changed_drop = true;
            }
        }
    }
    // Taint closure for fast-reachable exit blocks touching loop values.
    let mut loop_def_vals: HashSet<String> = HashSet::new();
    for &bi in &loop_nodes {
        for (pv, _) in &fn_.blocks[bi].params {
            loop_def_vals.insert(pv.clone());
        }
        for inst in &fn_.blocks[bi].insts {
            for r in &inst.results {
                loop_def_vals.insert(r.clone());
            }
        }
    }
    let check_block_set: HashSet<String> =
        chain_records.iter().map(|c| c.block.clone()).collect();
    let mut out_stack: Vec<String> = Vec::new();
    for &bi in &loop_nodes {
        let edges = block_edges(&fn_.blocks[bi]);
        let edges_eff: Vec<TermEdge> = if check_block_set.contains(&fn_.blocks[bi].label) {
            edges.into_iter().take(1).collect()
        } else {
            edges
        };
        for e in edges_eff {
            if let Some(&dst_i) = bmap.get(&e.dst) {
                if !loop_nodes.contains(&dst_i) {
                    out_stack.push(e.dst);
                }
            }
        }
    }
    let mut fast_out: HashSet<String> = HashSet::new();
    while let Some(x) = out_stack.pop() {
        if fast_out.contains(&x) {
            continue;
        }
        let Some(&xi) = bmap.get(&x) else {
            continue;
        };
        if loop_nodes.contains(&xi) {
            continue;
        }
        fast_out.insert(x.clone());
        for e in block_edges(&fn_.blocks[xi]) {
            if let Some(&di) = bmap.get(&e.dst) {
                if loop_nodes.contains(&di) {
                    return false;
                }
                if !fast_out.contains(&e.dst) && !loop_nodes.contains(&di) {
                    out_stack.push(e.dst);
                }
            }
        }
    }
    let mut tainted_set: HashSet<String> = HashSet::new();
    let mut tainted_list: Vec<String> = Vec::new();
    let mut fast_out_sorted: Vec<String> = fast_out.iter().cloned().collect();
    fast_out_sorted.sort();
    for x in &fast_out_sorted {
        let Some(&xi) = bmap.get(x) else { continue };
        let mut used = false;
        for inst in &fn_.blocks[xi].insts {
            if inst.is_alias && inst.opcode.is_empty() {
                continue;
            }
            if inst.opcode.is_empty() {
                continue;
            }
            if inst
                .uses_values()
                .iter()
                .any(|v| loop_def_vals.contains(v))
            {
                used = true;
                break;
            }
        }
        if used && tainted_set.insert(x.clone()) {
            tainted_list.push(x.clone());
        }
    }
    let mut qi = 0usize;
    while qi < tainted_list.len() {
        let xlab = tainted_list[qi].clone();
        qi += 1;
        let Some(&xi) = bmap.get(&xlab) else {
            continue;
        };
        for &pei in &cfg.in_edges[xi] {
            let plab = &cfg.labels[cfg.edges[pei].src];
            if fast_out.contains(plab)
                && !loop_nodes.contains(&cfg.edges[pei].src)
                && !tainted_set.contains(plab)
            {
                tainted_set.insert(plab.clone());
                tainted_list.push(plab.clone());
            }
        }
        let mut xvals: Vec<String> = fn_.blocks[xi]
            .params
            .iter()
            .map(|(pv, _)| pv.clone())
            .collect();
        for inst in &fn_.blocks[xi].insts {
            for r in &inst.results {
                xvals.push(r.clone());
            }
        }
        for v in xvals {
            for &(ub, _uii) in uses_idx.get(&v) {
                let ulab = &cfg.labels[ub as usize];
                if fast_out.contains(ulab)
                    && !loop_nodes.contains(&(ub as usize))
                    && !tainted_set.contains(ulab)
                {
                    tainted_set.insert(ulab.clone());
                    tainted_list.push(ulab.clone());
                }
            }
        }
        if tainted_set.len() > 25 {
            return false;
        }
    }
    let mut clone_region: Vec<String> = Vec::new();
    let mut loop_nodes_sorted: Vec<usize> = loop_nodes_vec.clone();
    loop_nodes_sorted.sort_unstable();
    for &bi in &loop_nodes_sorted {
        clone_region.push(fn_.blocks[bi].label.clone());
    }
    for lab in &tainted_list {
        if !clone_region.contains(lab) {
            clone_region.push(lab.clone());
        }
    }
    if clone_region.len() > 25 {
        return false;
    }
    let mut total_clone_insts = 0usize;
    for lab in &clone_region {
        if let Some(&bi) = bmap.get(lab) {
            total_clone_insts += fn_.blocks[bi].code_insts().count();
        }
    }
    if total_clone_insts > 250 {
        return false;
    }

    let mut fresh = FreshIds::new(facts.max_v.max(fn_.max_v));
    let gparams: Vec<String> = (0..nparams).map(|_| fresh.new_v()).collect();
    let mut guard_val_map: HashMap<String, String> = h_params
        .iter()
        .enumerate()
        .map(|(i, (pv, _))| (pv.clone(), gparams[i].clone()))
        .collect();
    let mut guard_insts: Vec<ClifInst> = Vec::new();
    for lab in &guard_source_blocks {
        let Some(&bi) = bmap.get(lab) else { continue };
        if let Some(bmap_here) = block_maps.get(lab) {
            let params_here: Vec<String> = fn_.blocks[bi]
                .params
                .iter()
                .map(|(pv, _)| pv.clone())
                .collect();
            for pv in params_here {
                if let Some(&pidx) = bmap_here.get(&pv) {
                    guard_val_map.insert(pv, gparams[pidx].clone());
                }
            }
        }
        let n_insts = fn_.blocks[bi].insts.len();
        for ii in 0..n_insts {
            if !global_chain_ids.contains(&(bi, ii)) {
                continue;
            }
            let inst = fn_.blocks[bi].insts[ii].clone();
            for u in inst.uses_values() {
                if guard_val_map.contains_key(&u) {
                    continue;
                }
                let ru = facts.resolve(&u).to_string();
                if let Some(mapped) = guard_val_map.get(&ru).cloned() {
                    guard_val_map.insert(u, mapped);
                    continue;
                }
                let db = def_block_idx(facts, &ru).or_else(|| def_block_idx(facts, &u));
                let Some(db) = db else {
                    return false;
                };
                if loop_nodes.contains(&db) {
                    return false;
                }
                for &pei in &pre_edges {
                    let psrc = cfg.edges[pei].src;
                    if !cfg.dom_i(db, psrc) {
                        return false;
                    }
                }
                guard_val_map.insert(u.clone(), u);
            }
            let mut local_map = guard_val_map.clone();
            let mut new_results: Vec<String> = Vec::new();
            for r in &inst.results {
                let nr = fresh.new_v();
                new_results.push(nr.clone());
                local_map.insert(r.clone(), nr);
            }
            let new_inst = replace_inst_tokens(&inst, Some(&local_map), None);
            guard_insts.push(new_inst);
            for (r, nr) in inst.results.iter().zip(new_results.iter()) {
                guard_val_map.insert(r.clone(), nr.clone());
            }
        }
    }
    let mut cond_tokens: Vec<String> = Vec::new();
    for crec in &chain_records {
        let cond = &crec.ch.cond;
        let mapped = guard_val_map.get(cond).cloned().or_else(|| {
            guard_val_map
                .get(facts.resolve(cond))
                .cloned()
        });
        let Some(m) = mapped else {
            return false;
        };
        cond_tokens.push(m);
    }
    let mut fblocks = FreshBlockIds::new(fn_);
    let guard_labels: Vec<String> = (0..chain_records.len())
        .map(|_| fblocks.new_label())
        .collect();
    let mut clone_label_map: HashMap<String, String> = HashMap::new();
    for lab in &clone_region {
        if bmap.contains_key(lab) {
            clone_label_map.insert(lab.clone(), fblocks.new_label());
        }
    }
    let Some(fast_h) = clone_label_map.get(header_label).cloned() else {
        return false;
    };
    let mut fast_val_map: HashMap<String, String> = HashMap::new();
    for lab in &clone_region {
        let Some(&bi) = bmap.get(lab) else { continue };
        for (pv, _) in &fn_.blocks[bi].params {
            fast_val_map.insert(pv.clone(), fresh.new_v());
        }
        for inst in &fn_.blocks[bi].insts {
            for r in &inst.results {
                fast_val_map.insert(r.clone(), fresh.new_v());
            }
        }
    }
    let gparams_spec = gparams.join(", ");
    let fast_arg_spec = if gparams.is_empty() {
        fast_h.clone()
    } else {
        format!("{fast_h}({gparams_spec})")
    };
    let fallback_spec = if gparams.is_empty() {
        header_label.to_string()
    } else {
        format!("{header_label}({gparams_spec})")
    };
    let mut guard_blocks: Vec<ClifBlock> = Vec::new();
    for k in 0..guard_labels.len() {
        let glabel = &guard_labels[k];
        let true_spec = if k + 1 < guard_labels.len() {
            guard_labels[k + 1].clone()
        } else {
            fast_arg_spec.clone()
        };
        let br = ClifInst::parse(&format!(
            "brif {}, {}, {}",
            cond_tokens[k], true_spec, fallback_spec
        ));
        if k == 0 {
            let raw_params: Vec<String> = gparams
                .iter()
                .enumerate()
                .map(|(i, gp)| format!("{gp}: {}", h_params[i].1))
                .collect();
            let hdr = if gparams.is_empty() {
                format!("{glabel}:")
            } else {
                format!("{glabel}({}):", raw_params.join(", "))
            };
            let mut ginsts = guard_insts.clone();
            ginsts.push(br);
            let gparams_list: Vec<(String, String)> = gparams
                .iter()
                .enumerate()
                .map(|(i, gp)| (gp.clone(), h_params[i].1.clone()))
                .collect();
            guard_blocks.push(ClifBlock {
                label: glabel.clone(),
                params: gparams_list,
                cold: false,
                header_raw: hdr,
                insts: ginsts,
            });
        } else {
            guard_blocks.push(ClifBlock {
                label: glabel.clone(),
                params: Vec::new(),
                cold: false,
                header_raw: format!("{glabel}:"),
                insts: vec![br],
            });
        }
    }
    let mut crec_by_block: HashMap<String, usize> = HashMap::new();
    for (i, cr) in chain_records.iter().enumerate() {
        crec_by_block.insert(cr.block.clone(), i);
    }
    let order_pos: HashMap<String, usize> = fn_
        .blocks
        .iter()
        .enumerate()
        .map(|(i, b)| (b.label.clone(), i))
        .collect();
    let mut ordered_clone_region = clone_region.clone();
    ordered_clone_region.sort_by_key(|lab| {
        let tin = bmap
            .get(lab)
            .map(|&i| cfg.tin[i])
            .unwrap_or(-1);
        if tin != -1 {
            (tin as i64, 0usize)
        } else {
            (1i64 << 30, order_pos.get(lab).copied().unwrap_or(1 << 20))
        }
    });
    let mut clone_blocks: Vec<ClifBlock> = Vec::new();
    for old_lab in &ordered_clone_region {
        let Some(&bi) = bmap.get(old_lab) else {
            continue;
        };
        let new_lab = clone_label_map[old_lab].clone();
        let new_params: Vec<(String, String)> = fn_.blocks[bi]
            .params
            .iter()
            .map(|(pv, ty)| (fast_val_map[pv].clone(), ty.clone()))
            .collect();
        let hdr = if new_params.is_empty() {
            format!("{new_lab}:")
        } else {
            format!(
                "{new_lab}({}):",
                new_params
                    .iter()
                    .map(|(pv, ty)| format!("{pv}: {ty}"))
                    .collect::<Vec<_>>()
                    .join(", ")
            )
        };
        let term_idx = fn_.blocks[bi].terminator_idx();
        let mut new_insts: Vec<ClifInst> = Vec::new();
        for (ii, inst) in fn_.blocks[bi].insts.iter().enumerate() {
            if Some(ii) == term_idx {
                continue;
            }
            if inst.opcode.is_empty() {
                continue;
            }
            if droppable_ids.contains(&(bi, ii)) {
                continue;
            }
            new_insts.push(replace_inst_tokens(
                inst,
                Some(&fast_val_map),
                Some(&clone_label_map),
            ));
        }
        if let Some(ti) = term_idx {
            let term = &fn_.blocks[bi].insts[ti];
            if let Some(&cr_i) = crec_by_block.get(old_lab) {
                let ch = &chain_records[cr_i].ch;
                let (tlab, targs) = parse_block_spec(&ch.true_spec);
                let mapped_lab = clone_label_map
                    .get(&tlab)
                    .cloned()
                    .unwrap_or(tlab);
                let mapped_args: Vec<String> = targs
                    .iter()
                    .map(|a| replace_value_tokens(a, &fast_val_map))
                    .collect();
                let raw = if mapped_args.is_empty() {
                    format!("jump {mapped_lab}")
                } else {
                    format!("jump {mapped_lab}({})", mapped_args.join(", "))
                };
                new_insts.push(ClifInst::parse(&raw));
            } else {
                new_insts.push(replace_inst_tokens(
                    term,
                    Some(&fast_val_map),
                    Some(&clone_label_map),
                ));
            }
        }
        clone_blocks.push(ClifBlock {
            label: new_lab,
            params: new_params,
            cold: false,
            header_raw: hdr,
            insts: new_insts,
        });
    }
    // Retarget non-backedge (pre-header) edges into H to the new guard block.
    let mut pre_src: Vec<usize> = pre_edges
        .iter()
        .map(|&ei| cfg.edges[ei].src)
        .collect();
    pre_src.sort_unstable();
    pre_src.dedup();
    let mut guard0_map: HashMap<String, String> = HashMap::new();
    guard0_map.insert(header_label.to_string(), guard_labels[0].clone());
    let mut pre_updates: Vec<(usize, usize, ClifInst)> = Vec::new();
    for &src_bi in &pre_src {
        let Some(ti) = fn_.blocks[src_bi].terminator_idx() else {
            return false;
        };
        let term = &fn_.blocks[src_bi].insts[ti];
        if !matches!(term.op_base(), "jump" | "brif") {
            return false;
        }
        let new_term = replace_inst_tokens(term, None, Some(&guard0_map));
        pre_updates.push((src_bi, ti, new_term));
    }
    for (src_bi, ti, new_term) in pre_updates {
        fn_.blocks[src_bi].insts[ti] = new_term;
    }
    let h_pos = fn_
        .blocks
        .iter()
        .position(|b| b.label == header_label)
        .unwrap_or(fn_.blocks.len());
    fn_.blocks.splice(h_pos..h_pos, guard_blocks);
    fn_.blocks.extend(clone_blocks);
    if fresh.next > 1 {
        fn_.max_v = fn_.max_v.max(fresh.next - 1);
    }
    let checks_json: Vec<serde_json::Value> = chain_records
        .iter()
        .map(|cr| {
            serde_json::json!({
                "block": cr.block,
                "check": cr.ch.key_str(),
                "param_index": cr.hidx,
                "tag": cr.k,
            })
        })
        .collect();
    let mut act = RewriteAction::new("loop_tag_versioning")
        .rule("multi_param_loop_header_tag_versioning")
        .block(header_label)
        .description(format!(
            "versioned loop header {} for {} invariant tag check(s); guard {} -> fast loop {} (fallback {})",
            header_label,
            chain_records.len(),
            guard_labels[0],
            fast_h,
            header_label
        ))
        .extra("header", serde_json::json!(header_label))
        .extra("fast_header", serde_json::json!(fast_h))
        .extra("guard_blocks", serde_json::json!(guard_labels))
        .extra("checks", serde_json::Value::Array(checks_json))
        .extra("tag_checks_hoisted", serde_json::json!(chain_records.len()))
        .extra("loop_blocks", serde_json::json!(loop_nodes.len()))
        .extra("cloned_blocks", serde_json::json!(clone_region.len()))
        .extra("cloned_exit_blocks", serde_json::json!(tainted_set))
        .extra("loop_versions", serde_json::json!(1));
    act.tag_checks_removed = 0;
    actions.push(act);
    true
}

fn bmap_fast_opt(bmap: &HashMap<String, usize>, label: &str) -> Option<usize> {
    bmap.get(label).copied()
}

fn pass_loop_tag_versioning(
    fn_: &mut ClifFunction,
    facts: &ValueFacts,
    cfg: &Cfg,
    checks: &[CheckInfo],
    actions: &mut Vec<RewriteAction>,
) -> bool {
    if checks.is_empty() {
        return false;
    }
    let checks_by_block: HashMap<&str, &CheckInfo> =
        checks.iter().map(|c| (c.block.as_str(), c)).collect();
    // Cheap prefilter before building the O(N) uses index: only tag-eq check
    // blocks and their unique jump predecessors can be loop versioning headers.
    let mut header_idxs: Vec<usize> = Vec::new();
    let mut seen_headers: HashSet<usize> = HashSet::new();
    for ch in checks {
        if !ch.is_tag || ch.cc != "eq" {
            continue;
        }
        if let Some(&bi) = cfg.idx.get(ch.block.as_str()) {
            if seen_headers.insert(bi) {
                header_idxs.push(bi);
            }
        }
        if let Some(&ci) = cfg.idx.get(ch.block.as_str()) {
            let preds: Vec<usize> = cfg.in_edges[ci]
                .iter()
                .map(|&e| cfg.edges[e].src)
                .filter(|&s| cfg.reachable[s])
                .collect();
            if preds.len() == 1 {
                let hi = preds[0];
                if let Some(t) = fn_.blocks.get(hi).and_then(|b| b.terminator()) {
                    if t.op_base() == "jump" {
                        let (nxt, _) = parse_block_spec_ref(&t.operands);
                        if nxt == ch.block.as_str() && seen_headers.insert(hi) {
                            header_idxs.push(hi);
                        }
                    }
                }
            }
        }
    }
    let mut candidates: Vec<(String, Vec<usize>)> = Vec::new();
    for bi in header_idxs {
        if bi >= cfg.n || !cfg.reachable.get(bi).copied().unwrap_or(false) {
            continue;
        }
        let h = cfg.labels[bi].clone();
        if fn_.versioned_headers.contains(&h) {
            continue;
        }
        if fn_.blocks[bi].params.is_empty() || bi == cfg.entry {
            continue;
        }
        let bedges = cfg.backedges_into(bi);
        if bedges.is_empty() {
            continue;
        }
        candidates.push((h, bedges));
    }
    if candidates.is_empty() {
        return false;
    }
    let uses_idx = UsesIndex::build(fn_);
    for (h, bedges) in candidates {
        if try_version_loop_tag(
            fn_,
            facts,
            cfg,
            &checks_by_block,
            &h,
            &bedges,
            actions,
            &uses_idx,
        ) {
            fn_.versioned_headers.insert(h);
            return true;
        }
    }
    false
}

// ---------------------------------------------------------------------------
// Linux eBPF tnum + coupled signed/unsigned Range domain
// ---------------------------------------------------------------------------

const U64MAX: u64 = u64::MAX;
const U32MAX: u64 = 0xffff_ffff;
const TNUM_SIGN64: u64 = 1u64 << 63;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Tnum {
    pub value: u64,
    pub mask: u64,
}

impl Tnum {
    #[inline]
    pub fn new(value: u64, mask: u64) -> Self {
        let mask = mask & U64MAX;
        Self {
            value: value & !mask & U64MAX,
            mask,
        }
    }
    #[inline]
    pub fn const_(c: u64) -> Self {
        Self {
            value: c & U64MAX,
            mask: 0,
        }
    }
    #[inline]
    pub fn full() -> Self {
        Self {
            value: 0,
            mask: U64MAX,
        }
    }
}

fn tnum_and(a: Tnum, b: Tnum) -> Tnum {
    let alpha = a.value | a.mask;
    let beta = b.value | b.mask;
    let v = a.value & b.value;
    Tnum::new(v, alpha & beta & !v)
}
fn tnum_or(a: Tnum, b: Tnum) -> Tnum {
    let v = a.value | b.value;
    Tnum::new(v, (a.mask | b.mask) & !v)
}
fn tnum_xor(a: Tnum, b: Tnum) -> Tnum {
    let mu = a.mask | b.mask;
    let v = a.value ^ b.value;
    Tnum::new(v & !mu, mu)
}
fn tnum_add(a: Tnum, b: Tnum) -> Tnum {
    let sm = a.mask.wrapping_add(b.mask);
    let sv = a.value.wrapping_add(b.value);
    let sigma = sm.wrapping_add(sv);
    let chi = sigma ^ sv;
    let mu = chi | a.mask | b.mask;
    Tnum::new(sv & !mu, mu)
}
fn tnum_sub(a: Tnum, b: Tnum) -> Tnum {
    let dv = a.value.wrapping_sub(b.value);
    let alpha = dv.wrapping_add(a.mask);
    let beta = dv.wrapping_sub(b.mask);
    let chi = alpha ^ beta;
    let mu = chi | a.mask | b.mask;
    Tnum::new(dv & !mu, mu)
}
fn tnum_lshift(a: Tnum, k: i32) -> Tnum {
    if !(0..=63).contains(&k) {
        return Tnum::full();
    }
    if k == 0 {
        return Tnum::new(a.value, a.mask);
    }
    Tnum::new(a.value << k, a.mask << k)
}
fn tnum_rshift(a: Tnum, k: i32) -> Tnum {
    if !(0..=63).contains(&k) {
        return Tnum::full();
    }
    if k == 0 {
        return Tnum::new(a.value, a.mask);
    }
    Tnum::new(a.value >> k, a.mask >> k)
}
fn tnum_arshift(a: Tnum, k: i32) -> Tnum {
    if !(0..=63).contains(&k) {
        return Tnum::full();
    }
    if k == 0 {
        return Tnum::new(a.value, a.mask);
    }
    if (a.mask & TNUM_SIGN64) == 0 {
        let val = if (a.value & TNUM_SIGN64) != 0 {
            let sign_fill = U64MAX << (64 - k);
            (a.value >> k) | sign_fill
        } else {
            a.value >> k
        };
        Tnum::new(val, a.mask >> k)
    } else {
        let top = ((U64MAX >> (64 - k)) << (64 - k)) & U64MAX;
        Tnum::new(a.value >> k, (a.mask >> k) | top)
    }
}
fn tnum_reduce_32(a: Tnum) -> Tnum {
    Tnum::new(a.value & U32MAX, a.mask & U32MAX)
}
fn tnum_uextend_32(a: Tnum) -> Tnum {
    Tnum::new(a.value & U32MAX, a.mask & U32MAX)
}
fn tnum_sextend_32(a: Tnum) -> Tnum {
    let lo_v = a.value & U32MAX;
    let lo_m = a.mask & U32MAX;
    let sign = 1u64 << 31;
    if (lo_m & sign) != 0 {
        Tnum::new(lo_v, lo_m | (U32MAX << 32))
    } else if (lo_v & sign) != 0 {
        Tnum::new(lo_v | (U32MAX << 32), lo_m)
    } else {
        Tnum::new(lo_v, lo_m)
    }
}
fn tnum_join(a: Tnum, b: Tnum) -> Tnum {
    let mu = a.mask | b.mask | (a.value ^ b.value);
    let val = a.value & b.value & !mu;
    Tnum::new(val, mu)
}
fn tnum_meet(a: Tnum, b: Tnum) -> Option<Tnum> {
    let conflict = (a.value ^ b.value) & !(a.mask | b.mask);
    if conflict != 0 {
        return None;
    }
    let mask = a.mask & b.mask;
    let val = (a.value | b.value) & !mask;
    Some(Tnum::new(val, mask))
}
fn tnum_to_unsigned_range(t: Tnum) -> (u64, u64) {
    (t.value, (t.value | t.mask) & U64MAX)
}
fn tnum_to_signed_range(t: Tnum) -> (i64, i64) {
    let (umin, umax) = tnum_to_unsigned_range(t);
    if (t.mask & TNUM_SIGN64) != 0 {
        (i64::MIN, i64::MAX)
    } else if (t.value & TNUM_SIGN64) != 0 {
        (
            (umin as i128 - (1i128 << 64)) as i64,
            (umax as i128 - (1i128 << 64)) as i64,
        )
    } else {
        (umin as i64, umax as i64)
    }
}
fn unsigned_range_to_signed_hull(ulo: u64, uhi: u64) -> (i64, i64) {
    if ulo > uhi {
        return (i64::MIN, i64::MAX);
    }
    if ulo == 0 && uhi == U64MAX {
        return (i64::MIN, i64::MAX);
    }
    if uhi <= i64::MAX as u64 {
        return (ulo as i64, uhi as i64);
    }
    if ulo >= (1u64 << 63) {
        return (
            (ulo as i128 - (1i128 << 64)) as i64,
            (uhi as i128 - (1i128 << 64)) as i64,
        );
    }
    (i64::MIN, i64::MAX)
}
fn range_to_tnum(lo: i64, hi: i64) -> Tnum {
    if lo > hi {
        return Tnum::full();
    }
    if lo == hi {
        return Tnum::const_(lo as u64);
    }
    if lo >= 0 && hi <= i64::MAX {
        let bits = 64 - (hi as u64).leading_zeros();
        let mask = if bits >= 64 {
            U64MAX
        } else {
            (1u64 << bits) - 1
        };
        return Tnum::new(0, mask);
    }
    if hi < 0 {
        return Tnum::new(1u64 << 63, (1u64 << 63) - 1);
    }
    Tnum::full()
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TnumDom {
    pub t: Tnum,
    pub lo: i64,
    pub hi: i64,
}

fn dom_top() -> TnumDom {
    TnumDom {
        t: Tnum::full(),
        lo: i64::MIN,
        hi: i64::MAX,
    }
}
fn dom_top_bool() -> TnumDom {
    TnumDom {
        t: Tnum::new(0, 1),
        lo: 0,
        hi: 1,
    }
}
fn dom_const_pattern(pattern: u64, bits: u8) -> TnumDom {
    if bits < 64 {
        let m = (1u64 << bits) - 1;
        let p = pattern & m;
        TnumDom {
            t: Tnum::const_(p),
            lo: p as i64,
            hi: p as i64,
        }
    } else {
        let s = to_signed64(pattern as i128);
        TnumDom {
            t: Tnum::const_(pattern),
            lo: s,
            hi: s,
        }
    }
}
fn dom_from_tnum(t: Tnum) -> TnumDom {
    let (lo, hi) = tnum_to_signed_range(t);
    TnumDom { t, lo, hi }
}
fn dom_normalize(t: Tnum, mut lo: i64, mut hi: i64) -> Option<TnumDom> {
    if lo > hi {
        return None;
    }
    let (s_lo, s_hi) = tnum_to_signed_range(t);
    lo = lo.max(s_lo);
    hi = hi.min(s_hi);
    if lo > hi {
        return None;
    }
    let t2 = tnum_meet(t, range_to_tnum(lo, hi))?;
    let (s2_lo, s2_hi) = tnum_to_signed_range(t2);
    lo = lo.max(s2_lo);
    hi = hi.min(s2_hi);
    if lo > hi {
        return None;
    }
    Some(TnumDom { t: t2, lo, hi })
}
fn dom_meet(a: TnumDom, b: TnumDom) -> Option<TnumDom> {
    let t = tnum_meet(a.t, b.t)?;
    let lo = a.lo.max(b.lo);
    let hi = a.hi.min(b.hi);
    if lo > hi {
        return None;
    }
    dom_normalize(t, lo, hi)
}
fn dom_join(a: TnumDom, b: TnumDom) -> TnumDom {
    let t = tnum_join(a.t, b.t);
    let lo = a.lo.min(b.lo);
    let hi = a.hi.max(b.hi);
    dom_normalize(t, lo, hi).unwrap_or_else(dom_top)
}
fn dom_restrict_range(a: TnumDom, lo: i64, hi: i64) -> Option<TnumDom> {
    let lo = a.lo.max(lo);
    let hi = a.hi.min(hi);
    if lo > hi {
        return None;
    }
    dom_normalize(a.t, lo, hi)
}
fn tnum_width(t: Tnum, bits: u8) -> Tnum {
    if bits >= 64 {
        Tnum::new(t.value, t.mask)
    } else {
        let m = (1u64 << bits) - 1;
        Tnum::new(t.value & m, t.mask & m)
    }
}
fn tnum_signed_range_bits(t: Tnum, bits: u8) -> (i64, i64) {
    if bits >= 64 {
        return tnum_to_signed_range(t);
    }
    let t = tnum_width(t, bits);
    let m = (1u64 << bits) - 1;
    let umin = t.value & m;
    let umax = (t.value | t.mask) & m;
    let sign = 1u64 << (bits - 1);
    if (t.mask & sign) != 0 {
        (-(1i64 << (bits - 1)), (1i64 << (bits - 1)) - 1)
    } else if (t.value & sign) != 0 {
        (
            (umin as i128 - (1i128 << bits)) as i64,
            (umax as i128 - (1i128 << bits)) as i64,
        )
    } else {
        (umin as i64, umax as i64)
    }
}
fn tnum_unsigned_range_bits(t: Tnum, bits: u8) -> (u64, u64) {
    let t = tnum_width(t, bits);
    let m = if bits >= 64 {
        U64MAX
    } else {
        (1u64 << bits) - 1
    };
    (t.value & m, (t.value | t.mask) & m)
}
fn dom_unsigned_range_bits(d: TnumDom, bits: u8) -> (u64, u64) {
    let (t_lo, t_hi) = tnum_unsigned_range_bits(d.t, bits);
    if bits == 64 {
        let (r_lo, r_hi) = if d.lo >= 0 {
            (d.lo as u64, d.hi as u64)
        } else if d.hi < 0 {
            (d.lo as u64, d.hi as u64)
        } else {
            (0u64, U64MAX)
        };
        (t_lo.max(r_lo), t_hi.min(r_hi))
    } else {
        (t_lo, t_hi)
    }
}
fn dom_signed_range_bits(d: TnumDom, bits: u8) -> (i64, i64) {
    if bits == 64 {
        (d.lo, d.hi)
    } else {
        tnum_signed_range_bits(d.t, bits)
    }
}

fn cmp_arm_signed_range(cc: &str, c: i64) -> (Option<(i64, i64)>, Option<(i64, i64)>) {
    match cc {
        "slt" => (
            if c > i64::MIN { Some((i64::MIN, c - 1)) } else { None },
            Some((c, i64::MAX)),
        ),
        "sle" => (
            Some((i64::MIN, c)),
            if c < i64::MAX { Some((c + 1, i64::MAX)) } else { None },
        ),
        "sgt" => (
            if c < i64::MAX { Some((c + 1, i64::MAX)) } else { None },
            Some((i64::MIN, c)),
        ),
        "sge" => (
            Some((c, i64::MAX)),
            if c > i64::MIN { Some((i64::MIN, c - 1)) } else { None },
        ),
        "eq" => (Some((c, c)), None),
        "ne" => (None, Some((c, c))),
        _ => (None, None),
    }
}

fn cmp_arm_unsigned_range(cc: &str, c: u64) -> (Option<(u64, u64)>, Option<(u64, u64)>) {
    match cc {
        "ult" => (
            if c > 0 { Some((0, c - 1)) } else { None },
            Some((c, U64MAX)),
        ),
        "ule" => (
            Some((0, c)),
            if c < U64MAX { Some((c + 1, U64MAX)) } else { None },
        ),
        "ugt" => (
            if c < U64MAX { Some((c + 1, U64MAX)) } else { None },
            Some((0, c)),
        ),
        "uge" => (
            Some((c, U64MAX)),
            if c > 0 { Some((0, c - 1)) } else { None },
        ),
        "eq" => (Some((c, c)), None),
        "ne" => (None, Some((c, c))),
        _ => (None, None),
    }
}

fn tnum_prove_cmp(da: TnumDom, db: TnumDom, cc: &str, bits: u8) -> Option<bool> {
    let ta = tnum_width(da.t, bits);
    let tb = tnum_width(db.t, bits);
    let wmask = if bits < 64 {
        (1u64 << bits) - 1
    } else {
        U64MAX
    };
    if cc == "eq" || cc == "ne" {
        let mut fixed_conflict =
            ((ta.value ^ tb.value) & !(ta.mask | tb.mask) & wmask) != 0;
        let must_equal = (ta.mask & wmask) == 0
            && (tb.mask & wmask) == 0
            && (ta.value & wmask) == (tb.value & wmask);
        if !fixed_conflict {
            if bits == 64 {
                if da.hi < db.lo || db.hi < da.lo {
                    fixed_conflict = true;
                }
            } else {
                let (a_lo, a_hi) = tnum_signed_range_bits(ta, bits);
                let (b_lo, b_hi) = tnum_signed_range_bits(tb, bits);
                if a_hi < b_lo || b_hi < a_lo {
                    fixed_conflict = true;
                }
            }
        }
        let res = if must_equal {
            true
        } else if fixed_conflict {
            false
        } else {
            return None;
        };
        return Some(if cc == "eq" { res } else { !res });
    }
    if matches!(cc, "slt" | "sle" | "sgt" | "sge") {
        let (a_lo, a_hi) = dom_signed_range_bits(da, bits);
        let (b_lo, b_hi) = dom_signed_range_bits(db, bits);
        if a_hi < b_lo {
            return Some(cc == "slt" || cc == "sle");
        }
        if a_lo > b_hi {
            return Some(!(cc == "slt" || cc == "sle"));
        }
        return match cc {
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
    }
    if matches!(cc, "ult" | "ule" | "ugt" | "uge") {
        let (a_lo, a_hi) = dom_unsigned_range_bits(da, bits);
        let (b_lo, b_hi) = dom_unsigned_range_bits(db, bits);
        if a_lo > a_hi || b_lo > b_hi {
            return None;
        }
        return match cc {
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
    }
    None
}

fn dom_apply_cmp(dom: TnumDom, cc: &str, c_pattern: u64, bits: u8) -> Option<TnumDom> {
    let wmask = if bits < 64 {
        (1u64 << bits) - 1
    } else {
        U64MAX
    };
    let c = c_pattern & wmask;
    if cc == "eq" {
        let dc = dom_const_pattern(c, bits);
        return dom_meet(dom, dc);
    }
    if cc == "ne" {
        let exact = if bits == 64 {
            dom.t.mask == 0 && (dom.t.value & U64MAX) == c
        } else {
            dom.t.mask == 0 && dom.t.value == c && (dom.t.value & !wmask) == 0
        };
        if exact {
            return None;
        }
        if bits == 64 {
            let cs = to_signed64(c as i128);
            if dom.lo == cs && dom.hi > cs && dom.lo < dom.hi {
                return dom_restrict_range(dom, cs.saturating_add(1), dom.hi);
            }
            if dom.hi == cs && dom.lo < cs {
                return dom_restrict_range(dom, dom.lo, cs.saturating_sub(1));
            }
        }
        return Some(dom);
    }
    if bits != 64 {
        if cc.starts_with('u') {
            let (t_iv, _) = cmp_arm_unsigned_range(cc, c);
            if let Some((lo, hi)) = t_iv {
                if lo <= hi && hi <= wmask {
                    return dom_restrict_range(dom, lo as i64, hi as i64);
                }
            }
        }
        return Some(dom);
    }
    let arm = if matches!(cc, "slt" | "sle" | "sgt" | "sge") {
        cmp_arm_signed_range(cc, to_signed64(c as i128)).0
    } else if matches!(cc, "ult" | "ule" | "ugt" | "uge") {
        let (ut, _) = cmp_arm_unsigned_range(cc, c);
        ut.map(|(a, b)| unsigned_range_to_signed_hull(a, b))
    } else {
        None
    };
    match arm {
        Some((lo, hi)) => dom_restrict_range(dom, lo, hi),
        None => Some(dom),
    }
}

fn dom_apply_band(dom: TnumDom, mask: u64, value: u64, bits: u8) -> Option<TnumDom> {
    let wmask = if bits < 64 {
        (1u64 << bits) - 1
    } else {
        U64MAX
    };
    let m = mask & wmask;
    let k = value & wmask;
    if (k & (!m & wmask)) != 0 {
        return None;
    }
    let t = tnum_width(dom.t, bits);
    let fixed = !t.mask & m & wmask;
    if ((t.value ^ k) & fixed) != 0 {
        return None;
    }
    let new_val = ((t.value & !m) | (k & m)) & U64MAX;
    let new_mask = (t.mask & !m & wmask) | (t.mask & !wmask & U64MAX);
    let nt = Tnum::new(new_val, new_mask);
    dom_normalize(nt, dom.lo, dom.hi)
}

// ---------------------------------------------------------------------------
// Interval helpers
// ---------------------------------------------------------------------------

const IV_FULL: (i64, i64) = (i64::MIN, i64::MAX);

#[inline]
fn iv_meet(a: (i64, i64), b: (i64, i64)) -> (i64, i64) {
    let lo = a.0.max(b.0);
    let hi = a.1.min(b.1);
    if lo > hi {
        IV_FULL
    } else {
        (lo, hi)
    }
}
#[inline]
fn iv_hull(a: (i64, i64), b: (i64, i64)) -> (i64, i64) {
    if a == IV_FULL || b == IV_FULL {
        IV_FULL
    } else {
        (a.0.min(b.0), a.1.max(b.1))
    }
}
fn iv_add(a: (i64, i64), b: (i64, i64)) -> (i64, i64) {
    let lo = a.0 as i128 + b.0 as i128;
    let hi = a.1 as i128 + b.1 as i128;
    if lo >= i64::MIN as i128 && hi <= i64::MAX as i128 {
        (lo as i64, hi as i64)
    } else {
        IV_FULL
    }
}
fn iv_sub(a: (i64, i64), b: (i64, i64)) -> (i64, i64) {
    let lo = a.0 as i128 - b.1 as i128;
    let hi = a.1 as i128 - b.0 as i128;
    if lo >= i64::MIN as i128 && hi <= i64::MAX as i128 {
        (lo as i64, hi as i64)
    } else {
        IV_FULL
    }
}
fn iv_mul(a: (i64, i64), b: (i64, i64)) -> (i64, i64) {
    let p1 = a.0 as i128 * b.0 as i128;
    let p2 = a.0 as i128 * b.1 as i128;
    let p3 = a.1 as i128 * b.0 as i128;
    let p4 = a.1 as i128 * b.1 as i128;
    let lo = p1.min(p2).min(p3).min(p4);
    let hi = p1.max(p2).max(p3).max(p4);
    if lo >= i64::MIN as i128 && hi <= i64::MAX as i128 {
        (lo as i64, hi as i64)
    } else {
        IV_FULL
    }
}
fn rel_arm_bounds(cc: &str, raw_c: i64) -> (Option<(i64, i64)>, Option<(i64, i64)>) {
    let c = to_signed64(raw_c as i128);
    match cc {
        "slt" => (
            if c > i64::MIN { Some((i64::MIN, c - 1)) } else { None },
            if c <= i64::MAX { Some((c, i64::MAX)) } else { None },
        ),
        "sle" => (
            Some((i64::MIN, c)),
            if c < i64::MAX { Some((c + 1, i64::MAX)) } else { None },
        ),
        "sgt" => (
            if c < i64::MAX { Some((c + 1, i64::MAX)) } else { None },
            Some((i64::MIN, c)),
        ),
        "sge" => (
            Some((c, i64::MAX)),
            if c > i64::MIN { Some((i64::MIN, c - 1)) } else { None },
        ),
        _ => {
            if c > 0 && c <= i64::MAX {
                match cc {
                    "ult" => (Some(iv_meet(IV_FULL, (0, c - 1))), None),
                    "ule" => (Some(iv_meet(IV_FULL, (0, c))), None),
                    "ugt" => (None, Some(iv_meet(IV_FULL, (0, c)))),
                    "uge" => (None, Some(iv_meet(IV_FULL, (0, c - 1)))),
                    _ => (None, None),
                }
            } else {
                (None, None)
            }
        }
    }
}

fn swap_cc(cc: &str) -> &str {
    match cc {
        "slt" => "sgt",
        "sle" => "sge",
        "sgt" => "slt",
        "sge" => "sle",
        "ult" => "ugt",
        "ule" => "uge",
        "ugt" => "ult",
        "uge" => "ule",
        _ => cc,
    }
}
fn negate_cc(cc: &str) -> &str {
    match cc {
        "eq" => "ne",
        "ne" => "eq",
        "slt" => "sge",
        "sle" => "sgt",
        "sgt" => "sle",
        "sge" => "slt",
        "ult" => "uge",
        "ule" => "ugt",
        "ugt" => "ule",
        "uge" => "ult",
        _ => cc,
    }
}

// ---------------------------------------------------------------------------
// Sparse tnum + coupled interval analysis (branch-edge refinement)
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
enum TnumConstraint {
    Cmp { cc: String, cpat: u64, bits: u8 },
    Band { mask: u64, val: u64, bits: u8 },
}

#[derive(Clone, Debug)]
enum EdgeCond {
    Cmp {
        leaf: String,
        cc: String,
        cpat: u64,
        bits: u8,
    },
    Band {
        leaf: String,
        mask: u64,
        val: u64,
        bits: u8,
        eq_on_true: bool,
    },
}

fn brif_cond_and_loc(
    fn_: &ClifFunction,
    facts: &ValueFacts,
    bi: usize,
) -> Option<(String, usize, usize)> {
    let term = fn_.blocks.get(bi)?.terminator()?;
    if term.op_base() != "brif" {
        return None;
    }
    let cpos = term.operands.find(',')?;
    let cond = term.operands[..cpos].trim().to_string();
    let cond_leaf = facts.resolve(&cond);
    let loc = facts
        .producer_entry(cond_leaf)
        .or_else(|| facts.producer_entry(&cond))?;
    Some((cond, loc.0, loc.1))
}

struct TnumAnalysis<'a> {
    fn_: &'a ClifFunction,
    facts: &'a ValueFacts,
    cfg: &'a Cfg,
    bits_memo: HashMap<String, u8>,
    const_cache: HashMap<String, Option<i128>>,
    param_dom: HashMap<String, TnumDom>,
    ref_constraints: HashMap<String, Vec<(usize, TnumConstraint)>>,
    edge_conds: HashMap<usize, EdgeCond>,
    seen_vals: HashSet<String>,
    relevant_params: HashSet<String>,
    cache: HashMap<usize, HashMap<String, TnumDom>>,
    cache_enabled: bool,
}

impl<'a> TnumAnalysis<'a> {
    fn new(
        fn_: &'a ClifFunction,
        facts: &'a ValueFacts,
        cfg: &'a Cfg,
        seeds: &[String],
    ) -> Self {
        let mut s = Self {
            fn_,
            facts,
            cfg,
            bits_memo: HashMap::new(),
            const_cache: HashMap::new(),
            param_dom: HashMap::new(),
            ref_constraints: HashMap::new(),
            edge_conds: HashMap::new(),
            seen_vals: HashSet::new(),
            relevant_params: HashSet::new(),
            cache: HashMap::new(),
            cache_enabled: false,
        };
        s.build(seeds);
        s
    }

    fn const_of_token(&mut self, tok: &str) -> Option<i128> {
        let t = tok.trim();
        if let Some(c) = self.const_cache.get(t) {
            return *c;
        }
        let val = self
            .facts
            .get_const_with(t, self.fn_)
            .or_else(|| parse_int_imm(t));
        self.const_cache.insert(t.to_string(), val);
        val
    }

    fn const_pattern(&mut self, tok: &str, bits: u8) -> Option<u64> {
        let c = self.const_of_token(tok)?;
        let m = if bits < 64 {
            (1u64 << bits) - 1
        } else {
            U64MAX
        };
        Some((c as u64) & m)
    }

    fn value_type_bits(&mut self, tok: &str) -> u8 {
        let t = tok.trim();
        if t.is_empty() || !is_value_token_full(t) {
            return 0;
        }
        let facts_ref = self.facts;
        let rv_ref = facts_ref.resolve(t);
        if let Some(&b) = self.bits_memo.get(rv_ref) {
            return b;
        }
        let rv = rv_ref.to_string();
        let bits: u8;
        if let Some(ty) = self.facts.param_types.get(&rv) {
            bits = match ty.as_str() {
                "i64" => 64,
                "i32" => 32,
                _ => 0,
            };
            self.bits_memo.insert(rv, bits);
            return bits;
        }
        let fn_ref = self.fn_;
        let Some(inst) = self.facts.producer_inst(fn_ref, &rv) else {
            self.bits_memo.insert(rv, 64);
            return 64;
        };
        let opb = inst.op_base();
        if opb == "icmp" {
            bits = 8;
        } else if matches!(
            opb,
            "sadd_overflow"
                | "uadd_overflow"
                | "ssub_overflow"
                | "usub_overflow"
                | "smul_overflow"
                | "umul_overflow"
        ) {
            bits = 64;
        } else if inst.opcode.contains('.') {
            let suf = inst.opcode.rsplit('.').next().unwrap_or("");
            bits = match suf {
                "i64" => 64,
                "i32" => 32,
                _ => 0,
            };
        } else if opb == "select" {
            let mut b = 64;
            let parts = split_top_level(&inst.operands, ',');
            if parts.len() >= 3 && is_value_token_full(&parts[1]) {
                self.bits_memo.insert(rv.clone(), 64);
                let ub = self.value_type_bits(&parts[1]);
                if ub != 0 {
                    b = ub;
                }
            }
            bits = b;
        } else if opb == "ireduce" {
            bits = 32;
        } else if opb == "uextend" || opb == "sextend" {
            bits = 64;
        } else if matches!(
            opb,
            "load"
                | "uload32"
                | "uload16"
                | "uload8"
                | "sload32"
                | "sload16"
                | "sload8"
        ) {
            bits = 64;
        } else {
            self.bits_memo.insert(rv.clone(), 64);
            let mut b = 64;
            for u in inst.uses_values() {
                if is_value_token_full(&u) {
                    let ub = self.value_type_bits(&u);
                    if ub != 0 {
                        b = ub;
                    }
                    break;
                }
            }
            bits = b;
        }
        self.bits_memo.insert(rv, bits);
        bits
    }

    fn inst_result_bits(&mut self, inst: &ClifInst) -> u8 {
        let opb = inst.op_base();
        if opb == "icmp" {
            return 8;
        }
        if matches!(
            opb,
            "sadd_overflow"
                | "uadd_overflow"
                | "ssub_overflow"
                | "usub_overflow"
                | "smul_overflow"
                | "umul_overflow"
        ) {
            if inst.opcode == opb || inst.opcode.ends_with(".i64") {
                return 64;
            }
            if inst.opcode.ends_with(".i32") {
                return 32;
            }
            return 0;
        }
        if inst.opcode.contains('.') {
            let suf = inst.opcode.rsplit('.').next().unwrap_or("");
            return match suf {
                "i64" => 64,
                "i32" => 32,
                _ => 0,
            };
        }
        if opb == "select" {
            let parts = split_top_level(&inst.operands, ',');
            if parts.len() >= 3 && is_value_token_full(&parts[1]) {
                let b = self.value_type_bits(&parts[1]);
                if b != 0 {
                    return b;
                }
            }
            return 64;
        }
        if opb == "ireduce" {
            return 32;
        }
        if opb == "uextend" || opb == "sextend" {
            return 64;
        }
        for u in inst.uses_values() {
            if is_value_token_full(&u) {
                let b = self.value_type_bits(&u);
                return b;
            }
        }
        64
    }

    fn safe_lookup(
        &mut self,
        tok: &str,
        bi: usize,
        local: &mut HashMap<String, TnumDom>,
        deps: &mut HashSet<String>,
        depth: usize,
    ) -> TnumDom {
        let tt = tok.trim();
        if is_value_token_full(tt) {
            self.tnum_of(tt, bi, local, deps, depth + 1)
        } else if let Some(imm) = parse_int_imm(tt) {
            dom_const_pattern((imm as u64) & U64MAX, 64)
        } else {
            dom_top()
        }
    }

    fn apply_constraints(&self, leaf: &str, block_idx: usize, mut dom: TnumDom) -> TnumDom {
        let Some(cons) = self.ref_constraints.get(leaf) else {
            return dom;
        };
        for (target_idx, con) in cons {
            if *target_idx == block_idx || self.cfg.dom_i(*target_idx, block_idx) {
                let nxt = match con {
                    TnumConstraint::Cmp { cc, cpat, bits } => {
                        dom_apply_cmp(dom, cc, *cpat, *bits)
                    }
                    TnumConstraint::Band { mask, val, bits } => {
                        dom_apply_band(dom, *mask, *val, *bits)
                    }
                };
                match nxt {
                    Some(d) => dom = d,
                    None => return dom_top(),
                }
            }
        }
        dom
    }

    #[allow(clippy::too_many_arguments)]
    fn tnum_of(
        &mut self,
        v: &str,
        block_idx: usize,
        local: &mut HashMap<String, TnumDom>,
        deps: &mut HashSet<String>,
        depth: usize,
    ) -> TnumDom {
        let tok = v.trim();
        if tok.is_empty() {
            return dom_top();
        }
        let facts_ref = self.facts;
        let rv_ref = facts_ref.resolve(tok);
        if self.cache_enabled {
            if let Some(m) = self.cache.get(&block_idx) {
                if let Some(d) = m.get(rv_ref) {
                    return *d;
                }
            }
        } else if let Some(d) = local.get(rv_ref) {
            return *d;
        }
        if depth > 24 {
            return dom_top();
        }
        let rv = rv_ref.to_string();
        if let Some(&(pblock, _pidx)) = self.facts.param_info.get(&rv) {
            let mut d = if !self.relevant_params.contains(&rv) {
                dom_top()
            } else {
                deps.insert(rv.clone());
                match self.cfg.idx.get(&self.fn_.blocks[pblock].label) {
                    Some(&pbi)
                        if pbi == block_idx || self.cfg.dom_i(pbi, block_idx) =>
                    {
                        self.param_dom.get(&rv).copied().unwrap_or_else(dom_top)
                    }
                    _ => dom_top(),
                }
            };
            d = self.apply_constraints(&rv, block_idx, d);
            if self.cache_enabled {
                self.cache.entry(block_idx).or_default().insert(rv, d);
            } else {
                local.insert(rv, d);
            }
            return d;
        }
        let fn_ref = self.fn_;
        let Some(inst) = self.facts.producer_inst(fn_ref, &rv) else {
            let d = if let Some(imm) = parse_int_imm(tok) {
                dom_const_pattern((imm as u64) & U64MAX, 64)
            } else {
                dom_top()
            };
            let d = self.apply_constraints(&rv, block_idx, d);
            if self.cache_enabled {
                self.cache.entry(block_idx).or_default().insert(rv, d);
            } else {
                local.insert(rv, d);
            }
            return d;
        };
        let opb = inst.op_base();
        let results = &inst.results;
        let is_first = results.first().map(|s| s.as_str()) == Some(rv.as_str());
        let bits = self.inst_result_bits(inst);
        let first_dom: TnumDom;
        if bits == 0 {
            first_dom = dom_top();
        } else {
            match opb {
                "iconst" => {
                    let top = dom_top();
                    let d = match parse_int_imm(&inst.operands) {
                        Some(imm) => dom_const_pattern((imm as u64) & U64MAX, bits),
                        None => top,
                    };
                    first_dom = d;
                }
                "icmp" => {
                    let d = if let Some((cc, a, b)) = parse_icmp(&inst) {
                        let cbits = {
                            let ba = self.value_type_bits(&a);
                            let bb = self.value_type_bits(&b);
                            if bb == 32 || bb == 64 {
                                bb
                            } else {
                                ba
                            }
                        };
                        if cbits == 32 || cbits == 64 {
                            let da = self.safe_lookup(&a, block_idx, local, deps, depth);
                            let db = self.safe_lookup(&b, block_idx, local, deps, depth);
                            match tnum_prove_cmp(da, db, &cc, cbits) {
                                Some(true) => dom_const_pattern(1, 64),
                                Some(false) => dom_const_pattern(0, 64),
                                None => dom_top_bool(),
                            }
                        } else {
                            dom_top_bool()
                        }
                    } else {
                        dom_top_bool()
                    };
                    first_dom = d;
                }
                "band" | "bor" | "bxor" | "iadd" | "isub" | "imul" | "ishl" | "ushr"
                | "sshr" => {
                    let top = dom_top();
                    let parts = split_top_level(&inst.operands, ',');
                    let d = if parts.len() != 2 {
                        top
                    } else {
                        let a_tok = parts[0].trim().to_string();
                        let b_tok = parts[1].trim().to_string();
                        let da = self.safe_lookup(&a_tok, block_idx, local, deps, depth);
                        let db = self.safe_lookup(&b_tok, block_idx, local, deps, depth);
                        let (wa, wb) = if bits < 64 {
                            (bits, bits)
                        } else {
                            let va = self.value_type_bits(&a_tok);
                            let vb = self.value_type_bits(&b_tok);
                            (
                                if va != 0 { va } else { bits },
                                if vb != 0 { vb } else { bits },
                            )
                        };
                        let mut ta = tnum_width(da.t, wa);
                        let mut tb = tnum_width(db.t, wb);
                        if bits < 64 {
                            ta = tnum_width(da.t, bits);
                            tb = tnum_width(db.t, bits);
                        }
                        let t = match opb {
                            "band" => tnum_and(ta, tb),
                            "bor" => tnum_or(ta, tb),
                            "bxor" => tnum_xor(ta, tb),
                            "iadd" => tnum_add(ta, tb),
                            "isub" => tnum_sub(ta, tb),
                            "imul" => {
                                let ca = self.const_of_token(&a_tok);
                                let cb = self.const_of_token(&b_tok);
                                let ua = ca.map(|x| (x as u64) & U64MAX);
                                let ub = cb.map(|x| (x as u64) & U64MAX);
                                if ca == Some(0) || cb == Some(0) {
                                    Tnum::const_(0)
                                } else if let Some(u) = ua.filter(|&u| u != 0 && (u & (u - 1)) == 0)
                                {
                                    let k = 63 - u.leading_zeros() as i32;
                                    if k < 64 {
                                        tnum_lshift(tb, k)
                                    } else {
                                        Tnum::full()
                                    }
                                } else if let Some(u) =
                                    ub.filter(|&u| u != 0 && (u & (u - 1)) == 0)
                                {
                                    let k = 63 - u.leading_zeros() as i32;
                                    if k < 64 {
                                        tnum_lshift(ta, k)
                                    } else {
                                        Tnum::full()
                                    }
                                } else {
                                    Tnum::full()
                                }
                            }
                            "ishl" | "ushr" | "sshr" => {
                                let kb = self.const_of_token(&b_tok);
                                if let Some(raw) = kb {
                                    if raw < 0 || raw >= bits as i128 {
                                        if bits < 64 {
                                            Tnum::new(0, (1u64 << bits) - 1)
                                        } else {
                                            Tnum::full()
                                        }
                                    } else {
                                        let k = (raw as u64 & 63) as i32;
                                        match opb {
                                            "ishl" => tnum_lshift(ta, k),
                                            "ushr" => tnum_rshift(ta, k),
                                            _ => {
                                                if bits == 32 {
                                                    tnum_reduce_32(tnum_arshift(
                                                        tnum_sextend_32(tnum_width(ta, 32)),
                                                        k,
                                                    ))
                                                } else {
                                                    tnum_arshift(ta, k)
                                                }
                                            }
                                        }
                                    }
                                } else if bits < 64 {
                                    Tnum::new(0, (1u64 << bits) - 1)
                                } else {
                                    Tnum::full()
                                }
                            }
                            _ => Tnum::full(),
                        };
                        let t = if bits < 64 { tnum_width(t, bits) } else { t };
                        let mut d = dom_from_tnum(t);
                        let mut base_ranges: Vec<(i64, i64)> = Vec::new();
                        if bits == 64 && opb == "iadd" {
                            base_ranges.push(iv_add((da.lo, da.hi), (db.lo, db.hi)));
                        } else if bits == 64 && opb == "isub" {
                            base_ranges.push(iv_sub((da.lo, da.hi), (db.lo, db.hi)));
                        }
                        for r in base_ranges {
                            let lo = d.lo.max(r.0);
                            let hi = d.hi.min(r.1);
                            if lo <= hi {
                                if let Some(dn) = dom_normalize(d.t, lo, hi) {
                                    d = dn;
                                }
                            }
                        }
                        d
                    };
                    first_dom = d;
                }
                "ireduce" => {
                    let top = dom_top();
                    let parts = split_top_level(&inst.operands, ',');
                    let d = if parts.len() == 1 {
                        let da = self.safe_lookup(&parts[0], block_idx, local, deps, depth);
                        if bits == 32 {
                            dom_from_tnum(tnum_reduce_32(da.t))
                        } else {
                            top
                        }
                    } else {
                        top
                    };
                    first_dom = d;
                }
                "uextend" => {
                    let top = dom_top();
                    let parts = split_top_level(&inst.operands, ',');
                    let d = if parts.len() == 1 {
                        let da = self.safe_lookup(&parts[0], block_idx, local, deps, depth);
                        if bits == 64 {
                            dom_from_tnum(tnum_uextend_32(da.t))
                        } else if bits == 32 {
                            dom_from_tnum(tnum_width(da.t, 32))
                        } else {
                            top
                        }
                    } else {
                        top
                    };
                    first_dom = d;
                }
                "sextend" => {
                    let top = dom_top();
                    let parts = split_top_level(&inst.operands, ',');
                    let d = if parts.len() == 1 {
                        let da = self.safe_lookup(&parts[0], block_idx, local, deps, depth);
                        if bits == 64 {
                            dom_from_tnum(tnum_sextend_32(da.t))
                        } else {
                            top
                        }
                    } else {
                        top
                    };
                    first_dom = d;
                }
                "select" => {
                    let top = dom_top();
                    let parts = split_top_level(&inst.operands, ',');
                    let d = if parts.len() == 3 {
                        let dc = self.safe_lookup(&parts[0], block_idx, local, deps, depth);
                        let dt = self.safe_lookup(&parts[1], block_idx, local, deps, depth);
                        let df = self.safe_lookup(&parts[2], block_idx, local, deps, depth);
                        let mut d = if dc.t.mask == 0 && (dc.t.value == 0 || dc.t.value == 1) {
                            if dc.t.value == 1 {
                                dt
                            } else {
                                df
                            }
                        } else {
                            dom_join(dt, df)
                        };
                        if bits < 64 {
                            d = dom_from_tnum(tnum_width(d.t, bits));
                        }
                        d
                    } else {
                        top
                    };
                    first_dom = d;
                }
                _ => {
                    first_dom = dom_top();
                }
            }
        }
        let d = if is_first { first_dom } else { dom_top() };
        let d = self.apply_constraints(&rv, block_idx, d);
        if self.cache_enabled {
            self.cache.entry(block_idx).or_default().insert(rv, d);
        } else {
            local.insert(rv, d);
        }
        d
    }

    fn refine_edge(&self, mut dom: TnumDom, pred_idx: usize, arg: &str, kind: EdgeKind) -> TnumDom {
        if kind != EdgeKind::True && kind != EdgeKind::False {
            return dom;
        }
        let Some(ec) = self.edge_conds.get(&pred_idx) else {
            return dom;
        };
        let arg_leaf = self.facts.resolve(arg).to_string();
        match ec {
            EdgeCond::Cmp {
                leaf,
                cc,
                cpat,
                bits,
            } if *leaf == arg_leaf => {
                let ecc = if kind == EdgeKind::True {
                    cc.as_str()
                } else {
                    negate_cc(cc)
                };
                if let Some(d2) = dom_apply_cmp(dom, ecc, *cpat, *bits) {
                    dom = d2;
                }
            }
            EdgeCond::Band {
                leaf,
                mask,
                val,
                bits,
                eq_on_true,
            } if *leaf == arg_leaf => {
                let is_eq = if *eq_on_true {
                    kind == EdgeKind::True
                } else {
                    kind == EdgeKind::False
                };
                if is_eq {
                    if let Some(d2) = dom_apply_band(dom, *mask, *val, *bits) {
                        dom = d2;
                    }
                }
            }
            _ => {}
        }
        dom
    }

    fn eval_param(
        &mut self,
        pv: &str,
        deps: &mut HashSet<String>,
    ) -> TnumDom {
        let fn_ref = self.fn_;
        let facts_ref = self.facts;
        let cfg_ref = self.cfg;
        let Some(&(pblock, pidx)) = facts_ref.param_info.get(pv) else {
            return dom_top();
        };
        let Some(&pbi) = cfg_ref.idx.get(&fn_ref.blocks[pblock].label) else {
            return dom_top();
        };
        if !cfg_ref.reachable[pbi] || pbi == cfg_ref.entry {
            return dom_top();
        }
        let mut hull: Option<TnumDom> = None;
        for &ei in &cfg_ref.in_edges[pbi] {
            let edge = &cfg_ref.edges[ei];
            let pi = edge.src;
            if !cfg_ref.reachable[pi] {
                continue;
            }
            let d = if pidx < edge.args.len() {
                let arg = edge.args[pidx].trim();
                let arg_leaf = facts_ref.resolve(arg);
                if arg_leaf == pv {
                    continue;
                }
                let mut local = HashMap::new();
                let d = self.tnum_of(arg, pi, &mut local, deps, 0);
                self.refine_edge(d, pi, arg, edge.kind)
            } else {
                dom_top()
            };
            hull = Some(match hull {
                None => d,
                Some(h) => dom_join(h, d),
            });
        }
        hull.unwrap_or_else(dom_top)
    }

    fn build(&mut self, seeds: &[String]) {
        // Backward seed collection.
        let mut stack: Vec<String> = seeds
            .iter()
            .map(|s| self.facts.resolve(s.trim()).to_string())
            .filter(|s| !s.is_empty())
            .collect();
        while let Some(rv) = stack.pop() {
            if !self.seen_vals.insert(rv.clone()) {
                continue;
            }
            if let Some(&(pblock, pidx)) = self.facts.param_info.get(&rv) {
                self.relevant_params.insert(rv.clone());
                if let Some(&pbi) = self.cfg.idx.get(&self.fn_.blocks[pblock].label) {
                    for &ei in &self.cfg.in_edges[pbi] {
                        let edge = &self.cfg.edges[ei];
                        if !self.cfg.reachable[edge.src] {
                            continue;
                        }
                        if pidx < edge.args.len() {
                            let rarg = self.facts.resolve(&edge.args[pidx]).to_string();
                            if !rarg.is_empty() && rarg != rv && !self.seen_vals.contains(&rarg) {
                                stack.push(rarg);
                            }
                        }
                    }
                }
                continue;
            }
            if let Some(inst) = self.facts.producer_inst(self.fn_, &rv) {
                for u in inst.uses_values() {
                    let ru = self.facts.resolve(&u).to_string();
                    if !ru.is_empty() && !self.seen_vals.contains(&ru) {
                        stack.push(ru);
                    }
                }
            }
        }
        // Branch edge conditions + unique-entry constraints.
        let facts_ref = self.facts;
        for info in &facts_ref.brif_infos {
            let bi = info.bi;
            if !self.cfg.reachable.get(bi).copied().unwrap_or(false) {
                continue;
            }
            let mut cc = info.cc.clone();
            if !matches!(
                cc.as_str(),
                "eq" | "ne" | "slt" | "sle" | "sgt" | "sge" | "ult" | "ule" | "ugt" | "uge"
            ) {
                continue;
            }
            let a = &info.a;
            let b = &info.b;
            let ra_seen = self.facts.resolve(a).to_string();
            let rb_seen = self.facts.resolve(b).to_string();
            if !self.seen_vals.contains(&ra_seen) && !self.seen_vals.contains(&rb_seen) {
                continue;
            }
            let cbits_a = self.value_type_bits(a);
            let cbits_b = self.value_type_bits(b);
            let cbits = if cbits_b == 32 || cbits_b == 64 {
                cbits_b
            } else {
                cbits_a
            };
            if cbits != 32 && cbits != 64 {
                continue;
            }
            let ca = self.const_pattern(a, cbits);
            let cb = self.const_pattern(b, cbits);
            let (var_tok, cpat) = match (ca, cb) {
                (None, Some(cb_)) => (a.clone(), cb_),
                (Some(ca_), None) => {
                    cc = swap_cc(&cc).to_string();
                    (b.clone(), ca_)
                }
                _ => continue,
            };
            let true_label = &info.true_label;
            let false_label = &info.false_label;
            let var_leaf = self.facts.resolve(&var_tok).to_string();
            let mut band_spec: Option<(String, u64, u64)> = None;
            if let Some(vprod) = self.facts.producer_inst(self.fn_, &var_leaf) {
                if vprod.op_base() == "band" {
                    let parts = split_top_level(&vprod.operands, ',');
                    if parts.len() == 2 {
                        let ma = self.const_pattern(&parts[0], cbits);
                        let mb = self.const_pattern(&parts[1], cbits);
                        if let (None, Some(mask)) = (ma, mb) {
                            let base_leaf = self.facts.resolve(&parts[0]).to_string();
                            if self.seen_vals.contains(&base_leaf) {
                                band_spec = Some((base_leaf, mask, cpat));
                            }
                        } else if let (Some(mask), None) = (ma, mb) {
                            let base_leaf = self.facts.resolve(&parts[1]).to_string();
                            if self.seen_vals.contains(&base_leaf) {
                                band_spec = Some((base_leaf, mask, cpat));
                            }
                        }
                    }
                }
            }
            if let Some((base_leaf, mask, val)) = band_spec {
                if cc == "eq" || cc == "ne" {
                    let eq_on_true = cc == "eq";
                    self.edge_conds.insert(
                        bi,
                        EdgeCond::Band {
                            leaf: base_leaf.clone(),
                            mask,
                            val,
                            bits: cbits,
                            eq_on_true,
                        },
                    );
                    for (target_label, is_true) in [
                        (true_label.as_str(), true),
                        (false_label.as_str(), false),
                    ] {
                        if true_label == false_label {
                            continue;
                        }
                        if is_true != eq_on_true {
                            continue;
                        }
                        let Some(&target_idx) = self.cfg.idx.get(target_label) else {
                            continue;
                        };
                        if !self.cfg.reachable[target_idx] || target_idx == bi {
                            continue;
                        }
                        let mut unique = true;
                        for &pei in &self.cfg.in_edges[target_idx] {
                            let q = self.cfg.edges[pei].src;
                            if q != bi && !self.cfg.dom_i(target_idx, q) {
                                unique = false;
                                break;
                            }
                        }
                        if unique {
                            self.ref_constraints
                                .entry(base_leaf.clone())
                                .or_default()
                                .push((
                                    target_idx,
                                    TnumConstraint::Band {
                                        mask,
                                        val,
                                        bits: cbits,
                                    },
                                ));
                        }
                    }
                    continue;
                }
            }
            if !self.seen_vals.contains(&var_leaf) {
                continue;
            }
            self.edge_conds.insert(
                bi,
                EdgeCond::Cmp {
                    leaf: var_leaf.clone(),
                    cc: cc.clone(),
                    cpat,
                    bits: cbits,
                },
            );
            for (target_label, is_true) in
                [(true_label.as_str(), true), (false_label.as_str(), false)]
            {
                if true_label == false_label {
                    continue;
                }
                let edge_cc = if is_true {
                    cc.clone()
                } else {
                    negate_cc(&cc).to_string()
                };
                let Some(&target_idx) = self.cfg.idx.get(target_label) else {
                    continue;
                };
                if !self.cfg.reachable[target_idx] || target_idx == bi {
                    continue;
                }
                let mut unique = true;
                for &pei in &self.cfg.in_edges[target_idx] {
                    let q = self.cfg.edges[pei].src;
                    if q != bi && !self.cfg.dom_i(target_idx, q) {
                        unique = false;
                        break;
                    }
                }
                if unique {
                    self.ref_constraints
                        .entry(var_leaf.clone())
                        .or_default()
                        .push((
                            target_idx,
                            TnumConstraint::Cmp {
                                cc: edge_cc,
                                cpat,
                                bits: cbits,
                            },
                        ));
                }
            }
        }
        // Param domain fixed point.
        for pv in &self.relevant_params {
            self.param_dom.insert(pv.clone(), dom_top());
        }
        if !self.relevant_params.is_empty() {
            let mut work: VecDeque<String> = self.relevant_params.iter().cloned().collect();
            let mut in_work: HashSet<String> = self.relevant_params.clone();
            let mut rev_deps: HashMap<String, Vec<String>> = HashMap::new();
            let mut rev_seen: HashMap<String, HashSet<String>> = HashMap::new();
            let mut updates = 0usize;
            let cap = 2000usize.max(self.relevant_params.len() * 8);
            let mut exceeded = false;
            while let Some(pv) = work.pop_front() {
                if updates >= cap {
                    exceeded = true;
                    break;
                }
                in_work.remove(&pv);
                let mut deps: HashSet<String> = HashSet::new();
                let new = self.eval_param(&pv, &mut deps);
                for d in deps {
                    if d != pv {
                        let rs = rev_seen.entry(d.clone()).or_default();
                        if rs.insert(pv.clone()) {
                            rev_deps.entry(d).or_default().push(pv.clone());
                        }
                    }
                }
                let old = self.param_dom.get(&pv).copied().unwrap_or_else(dom_top);
                if new != old {
                    self.param_dom.insert(pv.clone(), new);
                    updates += 1;
                    if let Some(deps_list) = rev_deps.get(&pv).cloned() {
                        for dep in deps_list {
                            if in_work.insert(dep.clone()) {
                                work.push_back(dep);
                            }
                        }
                    }
                }
                if updates >= cap && !work.is_empty() {
                    exceeded = true;
                    break;
                }
            }
            if exceeded {
                for pv in &self.relevant_params {
                    self.param_dom.insert(pv.clone(), dom_top());
                }
            }
        }
        self.cache_enabled = true;
    }

    fn domain_of(&mut self, v: &str, block_idx: usize) -> TnumDom {
        let mut local = HashMap::new();
        let mut deps = HashSet::new();
        self.tnum_of(v, block_idx, &mut local, &mut deps, 0)
    }

    fn domain_of_with_overrides(
        &mut self,
        v: &str,
        block_idx: usize,
        overrides: &HashMap<String, TnumDom>,
    ) -> TnumDom {
        let old_cache = self.cache_enabled;
        self.cache_enabled = false;
        let mut local: HashMap<String, TnumDom> = HashMap::with_capacity(overrides.len() + 8);
        for (k, d) in overrides {
            local.insert(self.facts.resolve(k).to_string(), *d);
        }
        let mut deps = HashSet::new();
        let d = self.tnum_of(v, block_idx, &mut local, &mut deps, 0);
        self.cache_enabled = old_cache;
        d
    }
}

// ---------------------------------------------------------------------------
// Interval prover with tnum coupling
// ---------------------------------------------------------------------------

struct IntervalAnalysis<'a> {
    fn_: &'a ClifFunction,
    facts: &'a ValueFacts,
    cfg: &'a Cfg,
    param_iv: HashMap<String, (i64, i64)>,
    ref_constraints: HashMap<String, Vec<(usize, (i64, i64))>>,
    edge_cons: HashMap<usize, (String, Option<(i64, i64)>, Option<(i64, i64)>)>,
    seen_vals: HashSet<String>,
    relevant_params: HashSet<String>,
    cache: HashMap<usize, HashMap<String, (i64, i64)>>,
    cache_enabled: bool,
}

impl<'a> IntervalAnalysis<'a> {
    fn new(
        fn_: &'a ClifFunction,
        facts: &'a ValueFacts,
        cfg: &'a Cfg,
        seeds: &[String],
    ) -> Self {
        let mut s = Self {
            fn_,
            facts,
            cfg,
            param_iv: HashMap::new(),
            ref_constraints: HashMap::new(),
            edge_cons: HashMap::new(),
            seen_vals: HashSet::new(),
            relevant_params: HashSet::new(),
            cache: HashMap::new(),
            cache_enabled: false,
        };
        s.build(seeds);
        s
    }

    fn const_token(&mut self, tok: &str) -> Option<i128> {
        self.facts
            .get_const_with(tok, self.fn_)
            .or_else(|| parse_int_imm(tok))
    }

    fn apply_constraints(&self, leaf: &str, block_idx: usize, mut iv: (i64, i64)) -> (i64, i64) {
        if let Some(cons) = self.ref_constraints.get(leaf) {
            for (target_idx, arm_iv) in cons {
                if *target_idx == block_idx || self.cfg.dom_i(*target_idx, block_idx) {
                    iv = iv_meet(iv, *arm_iv);
                }
            }
        }
        iv
    }

    #[allow(clippy::too_many_arguments)]
    fn interval_of(
        &mut self,
        v: &str,
        block_idx: usize,
        local: &mut HashMap<String, (i64, i64)>,
        deps: &mut HashSet<String>,
        depth: usize,
    ) -> (i64, i64) {
        let tok = v.trim();
        if tok.is_empty() {
            return IV_FULL;
        }
        let facts_ref = self.facts;
        let rv_ref = facts_ref.resolve(tok);
        if self.cache_enabled {
            if let Some(m) = self.cache.get(&block_idx) {
                if let Some(iv) = m.get(rv_ref) {
                    return *iv;
                }
            }
        } else if let Some(iv) = local.get(rv_ref) {
            return *iv;
        }
        if depth > 24 {
            return IV_FULL;
        }
        let rv = rv_ref.to_string();
        if let Some(&(pblock, _pidx)) = self.facts.param_info.get(&rv) {
            if !self.relevant_params.contains(&rv) {
                return IV_FULL;
            }
            deps.insert(rv.clone());
            let Some(&pbi) = self.cfg.idx.get(&self.fn_.blocks[pblock].label) else {
                return IV_FULL;
            };
            let iv = if pbi == block_idx || self.cfg.dom_i(pbi, block_idx) {
                self.param_iv.get(&rv).copied().unwrap_or(IV_FULL)
            } else {
                IV_FULL
            };
            let iv = self.apply_constraints(&rv, block_idx, iv);
            if self.cache_enabled {
                self.cache.entry(block_idx).or_default().insert(rv, iv);
            } else {
                local.insert(rv, iv);
            }
            return iv;
        }
        let mut iv = IV_FULL;
        if let Some(inst) = self.facts.producer_inst(self.fn_, &rv) {
            let opb = inst.op_base();
            match opb {
                "iconst" => {
                    if let Some(c) = parse_int_imm(&inst.operands) {
                        let s = to_signed64(c);
                        iv = (s, s);
                    }
                }
                "band" => {
                    if let Some(eq) = inst.operands.find(',') {
                        let mask_tok = inst.operands[eq + 1..].trim().to_string();
                        if let Some(mask) = self.const_token(&mask_tok) {
                            if (0..=0x7fff_ffff).contains(&mask) {
                                iv = (0, mask as i64);
                            }
                        }
                    }
                }
                "ushr" => {
                    if let Some(eq) = inst.operands.find(',') {
                        let sh_tok = inst.operands[eq + 1..].trim().to_string();
                        if let Some(sh) = self.const_token(&sh_tok) {
                            if (1..=63).contains(&sh) {
                                let maxv = (1i128 << (64 - sh)) - 1;
                                iv = (0, maxv as i64);
                            }
                        }
                    }
                }
                "iadd" | "isub" | "imul" => {
                    if let Some(eq) = inst.operands.find(',') {
                        let a = inst.operands[..eq].trim().to_string();
                        let b = inst.operands[eq + 1..].trim().to_string();
                        let ia = self.interval_of(&a, block_idx, local, deps, depth + 1);
                        let ib = self.interval_of(&b, block_idx, local, deps, depth + 1);
                        iv = match opb {
                            "iadd" => iv_add(ia, ib),
                            "isub" => iv_sub(ia, ib),
                            _ => iv_mul(ia, ib),
                        };
                    }
                }
                "uextend" => {
                    if inst.opcode == "uextend.i64" || inst.opcode == "uextend" {
                        iv = (0, U32MAX as i64);
                    }
                }
                "select" => {
                    let parts = split_top_level(&inst.operands, ',');
                    if parts.len() == 3 {
                        let ia = self.interval_of(&parts[1], block_idx, local, deps, depth + 1);
                        let ib = self.interval_of(&parts[2], block_idx, local, deps, depth + 1);
                        iv = iv_hull(ia, ib);
                    }
                }
                _ => {}
            }
        } else if let Some(c) = parse_int_imm(tok) {
            let s = to_signed64(c);
            iv = (s, s);
        }
        let iv = self.apply_constraints(&rv, block_idx, iv);
        if self.cache_enabled {
            self.cache.entry(block_idx).or_default().insert(rv, iv);
        } else {
            local.insert(rv, iv);
        }
        iv
    }

    fn eval_param(&mut self, pv: &str, deps: &mut HashSet<String>) -> (i64, i64) {
        let fn_ref = self.fn_;
        let facts_ref = self.facts;
        let cfg_ref = self.cfg;
        let Some(&(pblock, pidx)) = facts_ref.param_info.get(pv) else {
            return IV_FULL;
        };
        let Some(&pbi) = cfg_ref.idx.get(&fn_ref.blocks[pblock].label) else {
            return IV_FULL;
        };
        if !cfg_ref.reachable[pbi] || pbi == cfg_ref.entry {
            return IV_FULL;
        }
        let mut hull: Option<(i64, i64)> = None;
        for &ei in &cfg_ref.in_edges[pbi] {
            let edge = &cfg_ref.edges[ei];
            let pi = edge.src;
            if !cfg_ref.reachable[pi] {
                continue;
            }
            let mut iv = if pidx < edge.args.len() {
                let arg = edge.args[pidx].trim();
                let arg_leaf = facts_ref.resolve(arg);
                if arg_leaf == pv {
                    continue;
                }
                let mut local = HashMap::new();
                let mut iv = self.interval_of(arg, pi, &mut local, deps, 0);
                if let Some((var_leaf, true_iv, false_iv)) = self.edge_cons.get(&pi) {
                    let arm = match edge.kind {
                        EdgeKind::True => *true_iv,
                        EdgeKind::False => *false_iv,
                        _ => None,
                    };
                    if var_leaf == arg_leaf {
                        if let Some(arm) = arm {
                            iv = iv_meet(iv, arm);
                        }
                    }
                }
                iv
            } else {
                IV_FULL
            };
            if hull.is_none() {
                hull = Some(iv);
            } else {
                let h = hull.unwrap();
                if h == IV_FULL || iv == IV_FULL {
                    iv = IV_FULL;
                } else {
                    iv = (h.0.min(iv.0), h.1.max(iv.1));
                }
                hull = Some(iv);
            }
        }
        hull.unwrap_or(IV_FULL)
    }

    fn build(&mut self, seeds: &[String]) {
        let mut stack_vals: Vec<String> = seeds
            .iter()
            .map(|s| self.facts.resolve(s.trim()).to_string())
            .filter(|s| !s.is_empty())
            .collect();
        while let Some(v) = stack_vals.pop() {
            if v.is_empty() || !self.seen_vals.insert(v.clone()) {
                continue;
            }
            if let Some(&(pblock, pidx)) = self.facts.param_info.get(&v) {
                self.relevant_params.insert(v.clone());
                if let Some(&pbi) = self.cfg.idx.get(&self.fn_.blocks[pblock].label) {
                    for &ei in &self.cfg.in_edges[pbi] {
                        let edge = &self.cfg.edges[ei];
                        if pidx < edge.args.len() {
                            let arg = edge.args[pidx].trim().to_string();
                            if !arg.is_empty() && self.facts.resolve(&arg) != v {
                                stack_vals.push(arg);
                            }
                        }
                    }
                }
                continue;
            }
            if let Some(inst) = self.facts.producer_inst(self.fn_, &v) {
                let opb = inst.op_base();
                if matches!(opb, "band" | "ushr" | "uextend" | "iconst") {
                    continue;
                }
                if matches!(opb, "iadd" | "isub" | "imul") {
                    let parts: Vec<&str> = inst.operands.split(',').collect();
                    if parts.len() == 2 {
                        stack_vals.push(parts[0].trim().to_string());
                        stack_vals.push(parts[1].trim().to_string());
                    }
                } else if opb == "select" {
                    let parts: Vec<&str> = inst.operands.split(',').collect();
                    if parts.len() == 3 {
                        stack_vals.push(parts[1].trim().to_string());
                        stack_vals.push(parts[2].trim().to_string());
                    }
                }
            }
        }
        let facts_ref = self.facts;
        for info in &facts_ref.brif_infos {
            let bi = info.bi;
            if !self.cfg.reachable.get(bi).copied().unwrap_or(false) {
                continue;
            }
            let mut cc = info.cc.clone();
            let a = &info.a;
            let b = &info.b;
            let ra = self.facts.resolve(a).to_string();
            let rb = self.facts.resolve(b).to_string();
            if !self.seen_vals.contains(&ra) && !self.seen_vals.contains(&rb) {
                continue;
            }
            let ca = self.const_token(a);
            let cb = self.const_token(b);
            let (var_tok, ch_const) = match (ca, cb) {
                (None, Some(cb_)) => (a.clone(), cb_),
                (Some(ca_), None) => {
                    cc = swap_cc(&cc).to_string();
                    (b.clone(), ca_)
                }
                _ => continue,
            };
            let var_leaf = self.facts.resolve(&var_tok).to_string();
            if !self.seen_vals.contains(&var_leaf) {
                continue;
            }
            let (true_iv, false_iv) = rel_arm_bounds(&cc, to_signed64(ch_const));
            if true_iv.is_none() && false_iv.is_none() {
                continue;
            }
            let true_label = &info.true_label;
            let false_label = &info.false_label;
            self.edge_cons
                .insert(bi, (var_leaf.clone(), true_iv, false_iv));
            for (target_label, arm_iv) in
                [(true_label, true_iv), (false_label, false_iv)]
            {
                let Some(arm_iv) = arm_iv else {
                    continue;
                };
                let Some(&target_idx) = self.cfg.idx.get(target_label.as_str()) else {
                    continue;
                };
                if !self.cfg.reachable[target_idx] || target_idx == bi {
                    continue;
                }
                let mut unique = true;
                for &pei in &self.cfg.in_edges[target_idx] {
                    let q = self.cfg.edges[pei].src;
                    if q != bi && !self.cfg.dom_i(target_idx, q) {
                        unique = false;
                        break;
                    }
                }
                if unique {
                    self.ref_constraints
                        .entry(var_leaf.clone())
                        .or_default()
                        .push((target_idx, arm_iv));
                }
            }
        }
        for pv in &self.relevant_params {
            self.param_iv.insert(pv.clone(), IV_FULL);
        }
        if !self.relevant_params.is_empty() {
            let mut work: VecDeque<String> = self.relevant_params.iter().cloned().collect();
            let mut in_work: HashSet<String> = self.relevant_params.clone();
            let mut rev_deps: HashMap<String, Vec<String>> = HashMap::new();
            let mut rev_seen: HashMap<String, HashSet<String>> = HashMap::new();
            let mut updates = 0usize;
            let cap = 2000usize.max(self.relevant_params.len() * 8);
            let mut exceeded = false;
            while let Some(pv) = work.pop_front() {
                if updates >= cap {
                    exceeded = true;
                    break;
                }
                in_work.remove(&pv);
                let mut deps: HashSet<String> = HashSet::new();
                let new = self.eval_param(&pv, &mut deps);
                for d in deps {
                    if d != pv {
                        let rs = rev_seen.entry(d.clone()).or_default();
                        if rs.insert(pv.clone()) {
                            rev_deps.entry(d).or_default().push(pv.clone());
                        }
                    }
                }
                let old = self.param_iv.get(&pv).copied().unwrap_or(IV_FULL);
                if new != old {
                    self.param_iv.insert(pv.clone(), new);
                    updates += 1;
                    if let Some(list) = rev_deps.get(&pv).cloned() {
                        for dep in list {
                            if in_work.insert(dep.clone()) {
                                work.push_back(dep);
                            }
                        }
                    }
                }
                if updates >= cap && !work.is_empty() {
                    exceeded = true;
                    break;
                }
            }
            if exceeded {
                for pv in &self.relevant_params {
                    self.param_iv.insert(pv.clone(), IV_FULL);
                }
            }
        }
        self.cache_enabled = true;
    }

    fn interval_of_query(&mut self, v: &str, block_idx: usize) -> (i64, i64) {
        let mut local = HashMap::new();
        let mut deps = HashSet::new();
        self.interval_of(v, block_idx, &mut local, &mut deps, 0)
    }
}

fn tnum_value_interesting(
    tok: &str,
    fn_: &ClifFunction,
    facts: &ValueFacts,
    memo: &mut HashMap<String, bool>,
    visiting: &mut HashSet<String>,
    depth: usize,
) -> bool {
    if depth > 20 {
        return false;
    }
    let t = tok.trim();
    if t.is_empty() {
        return false;
    }
    if !is_value_token_full(t) {
        return parse_int_imm(t).is_some();
    }
    let rv_ref = facts.resolve(t);
    if let Some(&b) = memo.get(rv_ref) {
        return b;
    }
    let rv = rv_ref.to_string();
    let Some(inst) = facts.producer_inst(fn_, &rv) else {
        // Raw block params carry no known bits by themselves; treating them as
        // uninteresting avoids seeding sparse analyses on every param compare.
        memo.insert(rv, false);
        return false;
    };
    if facts.const_of_facts(fn_, &rv).is_some() {
        memo.insert(rv, true);
        return true;
    }
    if !visiting.insert(rv.clone()) {
        return false;
    }
    let opb = inst.op_base();
    let res = match opb {
        "iconst" | "bconst" => true,
        "band" | "bor" | "bxor" => {
            let parts = split_top_level(&inst.operands, ',');
            parts.len() == 2
                && (tnum_value_interesting(
                    &parts[0],
                    fn_,
                    facts,
                    memo,
                    visiting,
                    depth + 1,
                ) || tnum_value_interesting(
                    &parts[1],
                    fn_,
                    facts,
                    memo,
                    visiting,
                    depth + 1,
                ))
        }
        "iadd" | "isub" => {
            let parts = split_top_level(&inst.operands, ',');
            parts.len() == 2
                && tnum_value_interesting(&parts[0], fn_, facts, memo, visiting, depth + 1)
                && tnum_value_interesting(&parts[1], fn_, facts, memo, visiting, depth + 1)
        }
        "imul" => {
            let parts = split_top_level(&inst.operands, ',');
            if parts.len() != 2 {
                false
            } else {
                let c0 = facts.const_of_facts(fn_, &parts[0]);
                let c1 = facts.const_of_facts(fn_, &parts[1]);
                let mut special = false;
                for cv in [c0, c1].into_iter().flatten() {
                    let u = (cv as u64) & U64MAX;
                    if u == 0 || (u & (u - 1)) == 0 {
                        special = true;
                    }
                }
                special
                    || (tnum_value_interesting(
                        &parts[0],
                        fn_,
                        facts,
                        memo,
                        visiting,
                        depth + 1,
                    ) && tnum_value_interesting(
                        &parts[1],
                        fn_,
                        facts,
                        memo,
                        visiting,
                        depth + 1,
                    ))
            }
        }
        "ishl" | "ushr" | "sshr" => {
            let parts = split_top_level(&inst.operands, ',');
            if parts.len() != 2 {
                false
            } else {
                let kb = facts.const_of_facts(fn_, &parts[1]);
                match kb {
                    None => false,
                    Some(0) => tnum_value_interesting(
                        &parts[0],
                        fn_,
                        facts,
                        memo,
                        visiting,
                        depth + 1,
                    ),
                    Some(_) => {
                        if opb == "ishl" || opb == "ushr" {
                            true
                        } else {
                            tnum_value_interesting(
                                &parts[0],
                                fn_,
                                facts,
                                memo,
                                visiting,
                                depth + 1,
                            )
                        }
                    }
                }
            }
        }
        "ireduce" => {
            let parts = split_top_level(&inst.operands, ',');
            parts.len() == 1
                && tnum_value_interesting(&parts[0], fn_, facts, memo, visiting, depth + 1)
        }
        "uextend" => true,
        "sextend" => {
            let parts = split_top_level(&inst.operands, ',');
            parts.len() == 1
                && tnum_value_interesting(&parts[0], fn_, facts, memo, visiting, depth + 1)
        }
        "select" => {
            let parts = split_top_level(&inst.operands, ',');
            if parts.len() != 3 {
                false
            } else {
                let dc = tnum_value_interesting(
                    &parts[0],
                    fn_,
                    facts,
                    memo,
                    visiting,
                    depth + 1,
                );
                let dt = tnum_value_interesting(
                    &parts[1],
                    fn_,
                    facts,
                    memo,
                    visiting,
                    depth + 1,
                );
                let df = tnum_value_interesting(
                    &parts[2],
                    fn_,
                    facts,
                    memo,
                    visiting,
                    depth + 1,
                );
                dc && (dt || df)
            }
        }
        "icmp" => {
            if let Some((_cc, a, b)) = parse_icmp(&inst) {
                tnum_value_interesting(&a, fn_, facts, memo, visiting, depth + 1)
                    && tnum_value_interesting(&b, fn_, facts, memo, visiting, depth + 1)
            } else {
                false
            }
        }
        _ => false,
    };
    visiting.remove(&rv);
    memo.insert(rv, res);
    res
}

fn domain_to_witness(d: TnumDom) -> DomainWitness {
    DomainWitness {
        bits: 64,
        value: d.t.value,
        mask: d.t.mask,
        lo: d.lo,
        hi: d.hi,
    }
}

fn literal_domain(tok: &str, bits: u8) -> TnumDom {
    if is_value_token_full(tok) {
        return dom_top();
    }
    if let Some(imm) = parse_int_imm(tok) {
        let m = if bits < 64 {
            (1u64 << bits) - 1
        } else {
            U64MAX
        };
        return dom_const_pattern((imm as u64) & m, bits);
    }
    dom_top()
}

struct BranchFold {
    block_idx: usize,
    cond: String,
    parsed: Option<(String, String, String)>,
}

struct MaskCandidate {
    block_idx: usize,
    inst_idx: usize,
    x_tok: String,
    other_tok: String,
}

fn pass_tnum(
    fn_: &mut ClifFunction,
    facts: &ValueFacts,
    cfg: &Cfg,
    witnesses: &mut Vec<RewriteWitness>,
) -> Vec<RewriteAction> {
    let mut actions = Vec::new();
    let mut interest_memo: HashMap<String, bool> = HashMap::new();
    let mut branch_folds: Vec<BranchFold> = Vec::new();
    let mut mask_candidates: Vec<MaskCandidate> = Vec::new();
    let mut icmp_locs: Vec<(usize, usize)> = Vec::new();
    let mut seeds: Vec<String> = Vec::new();
    for (bi, blk) in fn_.blocks.iter().enumerate() {
        if !cfg.reachable.get(bi).copied().unwrap_or(false) {
            continue;
        }
        if let Some((cond, cbi, cii)) = brif_cond_and_loc(fn_, facts, bi) {
            let cond_inst = &fn_.blocks[cbi].insts[cii];
            if cond_inst.op_base() == "icmp" {
                if let Some((_cc, a, b)) = parse_icmp(cond_inst) {
                    let mut visiting = HashSet::new();
                    let ia = tnum_value_interesting(
                        &a,
                        fn_,
                        facts,
                        &mut interest_memo,
                        &mut visiting,
                        0,
                    );
                    let ib = tnum_value_interesting(
                        &b,
                        fn_,
                        facts,
                        &mut interest_memo,
                        &mut visiting,
                        0,
                    );
                    if ia && ib {
                        seeds.push(cond.clone());
                        branch_folds.push(BranchFold {
                            block_idx: bi,
                            cond,
                            parsed: Some(parse_icmp(cond_inst).unwrap()),
                        });
                    }
                }
            } else {
                let mut visiting = HashSet::new();
                if tnum_value_interesting(
                    &cond,
                    fn_,
                    facts,
                    &mut interest_memo,
                    &mut visiting,
                    0,
                ) {
                    seeds.push(cond.clone());
                    branch_folds.push(BranchFold {
                        block_idx: bi,
                        cond,
                        parsed: None,
                    });
                }
            }
        }
        for (ii, inst) in blk.insts.iter().enumerate() {
            if inst.is_alias || inst.code().is_empty() {
                continue;
            }
            let opb = inst.op_base();
            if opb == "icmp" && inst.results.len() == 1 {
                icmp_locs.push((bi, ii));
                continue;
            }
            if (opb == "band" || opb == "bor" || opb == "bxor") && inst.results.len() == 1 {
                let parts = split_top_level(&inst.operands, ',');
                if parts.len() == 2 {
                    let a = parts[0].trim().to_string();
                    let b = parts[1].trim().to_string();
                    let ca = facts.const_of_facts(fn_, &a);
                    let cb = facts.const_of_facts(fn_, &b);
                    let (x_tok, other_tok) = match (ca, cb) {
                        (None, Some(_)) => (a, b),
                        (Some(_), None) => (b, a),
                        _ => continue,
                    };
                    let mut visiting = HashSet::new();
                    if !tnum_value_interesting(
                        &x_tok,
                        fn_,
                        facts,
                        &mut interest_memo,
                        &mut visiting,
                        0,
                    ) {
                        continue;
                    }
                    mask_candidates.push(MaskCandidate {
                        block_idx: bi,
                        inst_idx: ii,
                        x_tok: x_tok.clone(),
                        other_tok,
                    });
                    seeds.push(x_tok);
                }
            }
        }
    }
    if seeds.is_empty() {
        return actions;
    }
    let mut analysis = TnumAnalysis::new(fn_, facts, cfg, &seeds);
    struct BranchDecision {
        block_idx: usize,
        term_idx: usize,
        new_inst: ClifInst,
    }
    let mut branch_decisions: Vec<BranchDecision> = Vec::new();
    for bf in &branch_folds {
        let Some(blk) = fn_.blocks.get(bf.block_idx) else {
            continue;
        };
        let Some(ti) = blk.terminator_idx() else {
            continue;
        };
        if blk.insts[ti].op_base() != "brif" {
            continue;
        }
        let term = blk.insts[ti].clone();
        let edges = term_edges(&term);
        if edges.len() < 2 {
            continue;
        }
        let truth: Option<bool>;
        let mut witness_meta: Option<(String, String, String, TnumDom, TnumDom)> = None;
        if let Some((cc, a, b)) = &bf.parsed {
            let ba = analysis.value_type_bits(a);
            let bb = analysis.value_type_bits(b);
            let cbits = if bb == 32 || bb == 64 { bb } else { ba };
            if cbits != 32 && cbits != 64 {
                truth = None;
            } else {
                let da = if is_value_token_full(a) {
                    analysis.domain_of(a, bf.block_idx)
                } else {
                    literal_domain(a, cbits)
                };
                let db = if is_value_token_full(b) {
                    analysis.domain_of(b, bf.block_idx)
                } else {
                    literal_domain(b, cbits)
                };
                truth = tnum_prove_cmp(da, db, cc, cbits);
                if cbits == 64 && truth.is_some() {
                    witness_meta = Some((cc.clone(), a.clone(), b.clone(), da, db));
                }
            }
        } else {
            let cdom = analysis.domain_of(&bf.cond, bf.block_idx);
            truth = if cdom.t.mask == 0 {
                let val = cdom.t.value;
                if val == 0 || val == 1 {
                    Some(val == 1)
                } else if cdom.lo == cdom.hi {
                    Some(val != 0)
                } else {
                    None
                }
            } else {
                None
            };
        }
        let Some(truth) = truth else {
            continue;
        };
        let chosen = if truth { &edges[0] } else { &edges[1] };
        let block_label = fn_.blocks[bf.block_idx].label.clone();
        let comment = term.comment().to_string();
        let mut raw = format!("jump {}", chosen.target_spec);
        if !comment.is_empty() {
            raw.push_str(&comment);
        }
        branch_decisions.push(BranchDecision {
            block_idx: bf.block_idx,
            term_idx: ti,
            new_inst: ClifInst::parse(&raw),
        });
        let mut act = RewriteAction::new("tnum_fold")
            .rule("tnum_known_bits_branch_fold")
            .block(&block_label)
            .description(format!(
                "tnum proved brif {} in {} is statically {}; folded to jump {}",
                bf.cond, block_label, truth as u8, chosen.dst
            ));
        act.branches_removed = 1;
        act.tnum_folds = 1;
        actions.push(act);
        if let Some((cc, a, b, da, db)) = witness_meta {
            let mut w = RewriteWitness::new(RuleTemplateId::TnumDecidedIcmp);
            w.block = block_label;
            w.op = "brif".to_string();
            w.operands = vec![a, b];
            w.result = Some(bf.cond.clone());
            w.expr_a = Some(domain_to_witness(da));
            w.expr_b = Some(domain_to_witness(db));
            w.cmp_cc = Some(cc);
            w.decided = Some(truth);
            w.replacement_ops = vec!["jump".to_string()];
            witnesses.push(w);
        }
    }
    // 2) Fold decided icmp instructions.
    struct IcmpDecision {
        block_idx: usize,
        inst_idx: usize,
        new_inst: ClifInst,
    }
    let mut icmp_decisions: Vec<IcmpDecision> = Vec::new();
    for (bi, ii) in icmp_locs {
        if !cfg.reachable.get(bi).copied().unwrap_or(false) {
            continue;
        }
        let block_label = fn_.blocks[bi].label.clone();
        let inst = &fn_.blocks[bi].insts[ii];
        let Some((cc, a, b)) = parse_icmp(inst) else {
            continue;
        };
        let ba = analysis.value_type_bits(&a);
        let bb = analysis.value_type_bits(&b);
        let cbits = if bb == 32 || bb == 64 { bb } else { ba };
        if cbits != 32 && cbits != 64 {
            continue;
        }
        let mut visiting = HashSet::new();
        if !tnum_value_interesting(&a, fn_, facts, &mut interest_memo, &mut visiting, 0)
            || !tnum_value_interesting(&b, fn_, facts, &mut interest_memo, &mut visiting, 0)
        {
            continue;
        }
        let da = if is_value_token_full(&a) {
            analysis.domain_of(&a, bi)
        } else {
            literal_domain(&a, cbits)
        };
        let db = if is_value_token_full(&b) {
            analysis.domain_of(&b, bi)
        } else {
            literal_domain(&b, cbits)
        };
        let Some(truth) = tnum_prove_cmp(da, db, &cc, cbits) else {
            continue;
        };
        let res = inst.results[0].clone();
        let comment = inst.comment().to_string();
        let mut raw = format!("{} = iconst.i8 {}", res, truth as u8);
        if !comment.is_empty() {
            raw.push_str(&comment);
        }
        icmp_decisions.push(IcmpDecision {
            block_idx: bi,
            inst_idx: ii,
            new_inst: ClifInst::parse(&raw),
        });
            let mut act = RewriteAction::new("tnum_fold")
                .rule("tnum_known_bits_icmp_fold")
                .block(&block_label)
                .description(format!(
                    "tnum proved icmp {} always {}; replaced with iconst.i8",
                    inst.operands, truth as u8
                ));
            act.tnum_folds = 1;
            actions.push(act);
            if cbits == 64 {
                let mut w = RewriteWitness::new(RuleTemplateId::TnumDecidedIcmp);
                w.block = block_label.clone();
                w.op = "icmp".to_string();
                w.operands = vec![a, b];
                w.result = Some(res);
                w.expr_a = Some(domain_to_witness(da));
                w.expr_b = Some(domain_to_witness(db));
                w.cmp_cc = Some(cc);
                w.decided = Some(truth);
                w.replacement_ops = vec!["iconst".to_string()];
                witnesses.push(w);
            }
        }
    // 3) Redundant mask elimination / zero folds.
    struct MaskDecision {
        block_idx: usize,
        inst_idx: usize,
        new_inst: ClifInst,
    }
    let mut mask_decisions: Vec<MaskDecision> = Vec::new();
    for cand in &mask_candidates {
        let Some(blk) = fn_.blocks.get(cand.block_idx) else {
            continue;
        };
        let Some(inst) = blk.insts.get(cand.inst_idx).cloned() else {
            continue;
        };
        if inst.is_alias || inst.results.len() != 1 {
            continue;
        }
        let opb = inst.op_base().to_string();
        if !matches!(opb.as_str(), "band" | "bor" | "bxor") {
            continue;
        }
        let x_tok = cand.x_tok.trim().to_string();
        if !is_value_token_full(&x_tok) {
            continue;
        }
        let bits = analysis.inst_result_bits(&inst);
        if bits != 32 && bits != 64 {
            continue;
        }
        let xbits = analysis.value_type_bits(&x_tok);
        if (xbits != 32 && xbits != 64) || xbits != bits {
            continue;
        }
        let wmask = if bits < 64 {
            (1u64 << bits) - 1
        } else {
            U64MAX
        };
        let Some(mask_val) = analysis.const_of_token(&cand.other_tok) else {
            continue;
        };
        let m = ((mask_val as u64) & U64MAX) & wmask;
        if m == 0 || m == wmask {
            continue;
        }
        let dom = analysis.domain_of(&x_tok, cand.block_idx);
        let t = tnum_width(dom.t, bits);
        let res = inst.results[0].clone();
        let mut redundant = false;
        let mut always_zero = false;
        if opb == "band" {
            if ((t.value | t.mask) & (!m & wmask)) == 0 {
                redundant = true;
            } else if ((t.value | t.mask) & m & wmask) == 0 {
                always_zero = true;
            }
        } else if opb == "bor" {
            if (m & !t.value & wmask) == 0 {
                redundant = true;
            }
        } else if opb == "bxor" {
            let known_zero_bits = (!(t.value | t.mask)) & wmask;
            if (m & !known_zero_bits & wmask) == 0 {
                redundant = true;
            }
        }
        let block_label = fn_.blocks[cand.block_idx].label.clone();
        if redundant {
            let target = facts.resolve(&x_tok).to_string();
            let comment = inst.comment().to_string();
            let mut raw = format!("{res} -> {target}");
            if !comment.is_empty() {
                raw.push_str(&comment);
            }
            mask_decisions.push(MaskDecision {
                block_idx: cand.block_idx,
                inst_idx: cand.inst_idx,
                new_inst: ClifInst::parse(&raw),
            });
            let mut act = RewriteAction::new("tnum_mask_elim")
                .rule("tnum_redundant_mask_elimination")
                .block(&block_label)
                .description(format!(
                    "tnum proved {} {}, 0x{:x} is redundant; replaced with alias {}",
                    inst.opcode, x_tok, m, target
                ));
            act.tnum_mask_elim = 1;
            actions.push(act);
            let mut w = RewriteWitness::new(RuleTemplateId::TnumRedundantBand);
            w.block = block_label;
            w.op = inst.opcode.clone();
            w.operands = vec![x_tok.clone(), cand.other_tok.clone()];
            w.result = Some(res);
            w.tnum_a = Some((t.value, t.mask));
            w.mask = Some(m);
            w.bits = Some(bits);
            w.replacement_ops = vec!["alias".to_string()];
            witnesses.push(w);
        } else if always_zero {
            let mut ty = if bits == 64 { "i64" } else { "i32" };
            if let Some((_, suf)) = inst.opcode.rsplit_once('.') {
                if suf == "i64" || suf == "i32" {
                    ty = suf;
                }
            }
            let comment = inst.comment().to_string();
            let mut raw = format!("{res} = iconst.{ty} 0");
            if !comment.is_empty() {
                raw.push_str(&comment);
            }
            mask_decisions.push(MaskDecision {
                block_idx: cand.block_idx,
                inst_idx: cand.inst_idx,
                new_inst: ClifInst::parse(&raw),
            });
            let mut act = RewriteAction::new("tnum_mask_elim")
                .rule("tnum_known_zero_mask_fold")
                .block(&block_label)
                .description(format!(
                    "tnum proved {} {}, 0x{:x} == 0",
                    inst.opcode, x_tok, m
                ));
            act.tnum_folds = 1;
            act.tnum_mask_elim = 1;
            actions.push(act);
        }
    }
    drop(analysis);
    for d in branch_decisions {
        fn_.blocks[d.block_idx].insts[d.term_idx] = d.new_inst;
    }
    for d in icmp_decisions {
        fn_.blocks[d.block_idx].insts[d.inst_idx] = d.new_inst;
    }
    for d in mask_decisions {
        fn_.blocks[d.block_idx].insts[d.inst_idx] = d.new_inst;
    }
    actions
}

fn is_64bit_divrem(op: &str, c_tok: &str, fn_: &ClifFunction, facts: &ValueFacts) -> bool {
    if matches!(op, "sdiv.i64" | "srem.i64" | "udiv.i64" | "urem.i64") {
        return true;
    }
    if !matches!(op, "sdiv" | "srem" | "udiv" | "urem") {
        return false;
    }
    if let Some(prod) = facts.producer_inst(fn_, facts.resolve(c_tok)) {
        if prod.op_base() == "iconst" {
            if prod.opcode.ends_with(".i32") {
                return false;
            }
            if prod.opcode.ends_with(".i64") {
                return true;
            }
        }
    }
    !(op.ends_with(".i32") || op.ends_with(".i16") || op.ends_with(".i8"))
}

struct Pow2Cand {
    block_idx: usize,
    inst_idx: usize,
    a_tok: String,
    opcode: String,
    op_base: String,
    result: String,
    c: u64,
    k: u8,
}

fn collect_pow2_candidates(
    fn_: &ClifFunction,
    facts: &ValueFacts,
) -> Vec<Pow2Cand> {
    let mut out = Vec::new();
    for (bi, blk) in fn_.blocks.iter().enumerate() {
        for (ii, inst) in blk.insts.iter().enumerate() {
            if inst.is_alias || inst.opcode.is_empty() {
                continue;
            }
            if !matches!(inst.opcode.as_str(), "srem" | "srem.i64" | "sdiv" | "sdiv.i64") {
                continue;
            }
            if inst.results.len() != 1 {
                continue;
            }
            let parts = split_top_level(&inst.operands, ',');
            if parts.len() != 2 {
                continue;
            }
            let a_tok = parts[0].trim().to_string();
            let c_tok = parts[1].trim().to_string();
            let Some(c_val) = facts
                .get_const_with(&c_tok, fn_)
                .or_else(|| parse_int_imm(&c_tok))
            else {
                continue;
            };
            if !is_64bit_divrem(&inst.opcode, &c_tok, fn_, facts) {
                continue;
            }
            let c_signed = to_signed64(c_val);
            if c_signed <= 0 {
                continue;
            }
            let u = c_signed as u64;
            if (u & (u - 1)) != 0 {
                continue;
            }
            let k = (63 - u.leading_zeros()) as u8;
            if !(1..=62).contains(&k) {
                continue;
            }
            out.push(Pow2Cand {
                block_idx: bi,
                inst_idx: ii,
                a_tok,
                opcode: inst.opcode.clone(),
                op_base: inst.op_base().to_string(),
                result: inst.results[0].clone(),
                c: u,
                k,
            });
        }
    }
    out
}

fn any_tnum_relevant(
    tokens: &[String],
    fn_: &ClifFunction,
    facts: &ValueFacts,
) -> bool {
    let mut memo: HashMap<String, bool> = HashMap::new();
    for t in tokens {
        let mut visiting = HashSet::new();
        if tnum_value_interesting(t, fn_, facts, &mut memo, &mut visiting, 0) {
            return true;
        }
    }
    false
}

fn all_const_tokens(seeds: &[String], fn_: &ClifFunction, facts: &ValueFacts) -> bool {
    !seeds.is_empty()
        && seeds
            .iter()
            .all(|t| parse_int_imm(t).is_some() || facts.get_const_with(t, fn_).is_some())
}

fn pass_pow2_nonneg(
    fn_: &mut ClifFunction,
    facts: &ValueFacts,
    cfg: &Cfg,
    use_tnum: bool,
    witnesses: &mut Vec<RewriteWitness>,
) -> Vec<RewriteAction> {
    let mut actions = Vec::new();
    let cands = collect_pow2_candidates(fn_, facts);
    if cands.is_empty() {
        return actions;
    }
    let seeds: Vec<String> = cands.iter().map(|c| c.a_tok.clone()).collect();
    let mut iv_prov = IntervalAnalysis::new(fn_, facts, cfg, &seeds);
    let mut intervals: HashMap<(usize, usize), (i64, i64)> = HashMap::new();
    let mut need_tnum = false;
    for c in &cands {
        let iv = iv_prov.interval_of_query(&c.a_tok, c.block_idx);
        if iv.0 < 0 {
            need_tnum = true;
        }
        intervals.insert((c.block_idx, c.inst_idx), iv);
    }
    if need_tnum && use_tnum && !all_const_tokens(&seeds, fn_, facts) && any_tnum_relevant(&seeds, fn_, facts)
    {
        let mut tn = TnumAnalysis::new(fn_, facts, cfg, &seeds);
        for c in &cands {
            let key = (c.block_idx, c.inst_idx);
            let iv = *intervals.get(&key).unwrap();
            if iv.0 < 0 {
                let td = tn.domain_of(&c.a_tok, c.block_idx);
                intervals.insert(key, iv_meet(iv, (td.lo, td.hi)));
            }
        }
    }
    let decisions: HashMap<(usize, usize), Option<(i64, i64)>> = intervals
        .into_iter()
        .map(|(k, iv)| (k, if iv.0 >= 0 { Some(iv) } else { None }))
        .collect();
    drop(iv_prov);
    let mut fresh = FreshIds::new(facts.max_v);
    let mut by_block: HashMap<usize, HashMap<usize, usize>> = HashMap::new();
    for (ci, c) in cands.iter().enumerate() {
        by_block
            .entry(c.block_idx)
            .or_default()
            .insert(c.inst_idx, ci);
    }
    for bi in 0..fn_.blocks.len() {
        let Some(bmap) = by_block.get(&bi) else {
            continue;
        };
        let old_insts = std::mem::take(&mut fn_.blocks[bi].insts);
        let block_label = fn_.blocks[bi].label.clone();
        let mut new_insts = Vec::with_capacity(old_insts.len());
        for (ii, inst) in old_insts.into_iter().enumerate() {
            let Some(&ci) = bmap.get(&ii) else {
                new_insts.push(inst);
                continue;
            };
            let cand = &cands[ci];
            let Some(Some(iv)) = decisions.get(&(bi, ii)) else {
                new_insts.push(inst);
                continue;
            };
            let is_rem = cand.op_base == "srem";
            let (lines, repl_ops, repl_desc, tmpl) = if is_rem {
                let maskv = fresh.new_v();
                (
                    vec![
                        format!("{maskv} = iconst.i64 {}", cand.c - 1),
                        format!("{} = band.i64 {}, {maskv}", cand.result, cand.a_tok),
                    ],
                    vec!["iconst".to_string(), "band".to_string()],
                    format!("band.i64 {}, {}", cand.a_tok, cand.c - 1),
                    RuleTemplateId::NonNegPow2Srem(cand.k),
                )
            } else {
                let shiftv = fresh.new_v();
                (
                    vec![
                        format!("{shiftv} = iconst.i64 {}", cand.k),
                        format!("{} = ushr.i64 {}, {shiftv}", cand.result, cand.a_tok),
                    ],
                    vec!["iconst".to_string(), "ushr".to_string()],
                    format!("ushr.i64 {}, {}", cand.a_tok, cand.k),
                    RuleTemplateId::NonNegPow2Sdiv(cand.k),
                )
            };
            for line in lines {
                new_insts.push(ClifInst::parse(&line));
            }
            let mut act = RewriteAction::new("pow2_div_rem")
                .rule("nonnegative_pow2_division_strength_reduction")
                .block(&block_label)
                .description(format!(
                    "proved {} in [{},{}] (>=0); replaced {} {} with {}",
                    cand.a_tok, iv.0, iv.1, cand.opcode, cand.result, repl_desc
                ));
            act.pow2_div_rem = 1;
            actions.push(act);
            let mut w = RewriteWitness::new(tmpl);
            w.block = block_label.clone();
            w.op = cand.opcode.clone();
            w.operands = vec![cand.a_tok.clone()];
            w.result = Some(cand.result.clone());
            w.divisor = Some(cand.c);
            w.shift = Some(cand.k);
            w.range_a = Some(*iv);
            w.replacement_ops = repl_ops;
            witnesses.push(w);
        }
        fn_.blocks[bi].insts = new_insts;
    }
    if fresh.next > 1 {
        fn_.max_v = fn_.max_v.max(fresh.next - 1);
    }
    actions
}

fn signed_pow2_ops(k: u8, is_rem: bool) -> Vec<String> {
    let mut v: Vec<&str> = if k == 1 {
        vec!["iconst", "iconst", "ushr", "iadd", "sshr"]
    } else {
        vec!["iconst", "sshr", "iconst", "ushr", "iconst", "iadd", "sshr"]
    };
    if is_rem {
        v.push("ishl");
        v.push("isub");
    }
    v.into_iter().map(String::from).collect()
}

fn signed_pow2_lines(
    a_tok: &str,
    res: &str,
    is_rem: bool,
    k: u8,
    fresh: &mut FreshIds,
) -> Vec<String> {
    let mut lines = Vec::new();
    if k == 1 {
        let v63 = fresh.new_v();
        let v1 = fresh.new_v();
        let vbias = fresh.new_v();
        let vadj = fresh.new_v();
        lines.push(format!("{v63} = iconst.i64 63"));
        lines.push(format!("{v1} = iconst.i64 1"));
        lines.push(format!("{vbias} = ushr.i64 {a_tok}, {v63}"));
        lines.push(format!("{vadj} = iadd.i64 {a_tok}, {vbias}"));
        if !is_rem {
            lines.push(format!("{res} = sshr.i64 {vadj}, {v1}"));
        } else {
            let vq = fresh.new_v();
            let vmul = fresh.new_v();
            lines.push(format!("{vq} = sshr.i64 {vadj}, {v1}"));
            lines.push(format!("{vmul} = ishl.i64 {vq}, {v1}"));
            lines.push(format!("{res} = isub.i64 {a_tok}, {vmul}"));
        }
    } else {
        let v63 = fresh.new_v();
        let vsign = fresh.new_v();
        let v64mk = fresh.new_v();
        let vbias = fresh.new_v();
        let vk = fresh.new_v();
        let vadj = fresh.new_v();
        lines.push(format!("{v63} = iconst.i64 63"));
        lines.push(format!("{vsign} = sshr.i64 {a_tok}, {v63}"));
        lines.push(format!("{v64mk} = iconst.i64 {}", 64 - k));
        lines.push(format!("{vbias} = ushr.i64 {vsign}, {v64mk}"));
        lines.push(format!("{vk} = iconst.i64 {k}"));
        lines.push(format!("{vadj} = iadd.i64 {a_tok}, {vbias}"));
        if !is_rem {
            lines.push(format!("{res} = sshr.i64 {vadj}, {vk}"));
        } else {
            let vq = fresh.new_v();
            let vmul = fresh.new_v();
            lines.push(format!("{vq} = sshr.i64 {vadj}, {vk}"));
            lines.push(format!("{vmul} = ishl.i64 {vq}, {vk}"));
            lines.push(format!("{res} = isub.i64 {a_tok}, {vmul}"));
        }
    }
    lines
}

fn pass_signed_pow2(
    fn_: &mut ClifFunction,
    facts: &ValueFacts,
    cfg: &Cfg,
    use_tnum: bool,
    witnesses: &mut Vec<RewriteWitness>,
) -> Vec<RewriteAction> {
    let mut actions = Vec::new();
    let cands = collect_pow2_candidates(fn_, facts);
    if cands.is_empty() {
        return actions;
    }
    let seeds: Vec<String> = cands.iter().map(|c| c.a_tok.clone()).collect();
    let mut iv_prov = IntervalAnalysis::new(fn_, facts, cfg, &seeds);
    let mut intervals: HashMap<(usize, usize), (i64, i64)> = HashMap::new();
    let mut need_tnum = false;
    for c in &cands {
        let iv = iv_prov.interval_of_query(&c.a_tok, c.block_idx);
        if iv.0 < 0 {
            need_tnum = true;
        }
        intervals.insert((c.block_idx, c.inst_idx), iv);
    }
    if need_tnum && use_tnum && !all_const_tokens(&seeds, fn_, facts) && any_tnum_relevant(&seeds, fn_, facts)
    {
        let mut tn = TnumAnalysis::new(fn_, facts, cfg, &seeds);
        for c in &cands {
            let key = (c.block_idx, c.inst_idx);
            let iv = *intervals.get(&key).unwrap();
            if iv.0 < 0 {
                let td = tn.domain_of(&c.a_tok, c.block_idx);
                intervals.insert(key, iv_meet(iv, (td.lo, td.hi)));
            }
        }
    }
    let decisions: HashMap<(usize, usize), Option<(i64, i64)>> = intervals
        .into_iter()
        .map(|(k, iv)| (k, if iv.0 >= 0 { Some(iv) } else { None }))
        .collect();
    drop(iv_prov);
    let mut fresh = FreshIds::new(facts.max_v);
    let mut by_block: HashMap<usize, HashMap<usize, usize>> = HashMap::new();
    for (ci, c) in cands.iter().enumerate() {
        by_block
            .entry(c.block_idx)
            .or_default()
            .insert(c.inst_idx, ci);
    }
    for bi in 0..fn_.blocks.len() {
        let Some(bmap) = by_block.get(&bi) else {
            continue;
        };
        let old_insts = std::mem::take(&mut fn_.blocks[bi].insts);
        let block_label = fn_.blocks[bi].label.clone();
        let mut new_insts = Vec::with_capacity(old_insts.len());
        let mut changed = false;
        for (ii, inst) in old_insts.into_iter().enumerate() {
            let Some(&ci) = bmap.get(&ii) else {
                new_insts.push(inst);
                continue;
            };
            let cand = &cands[ci];
            let iv_opt = decisions.get(&(bi, ii)).copied().flatten();
            let is_rem = cand.op_base == "srem";
            let lines: Vec<String>;
            let repl_ops: Vec<String>;
            let rule: &str;
            let tmpl: RuleTemplateId;
            let mut range_nonneg = None;
            if let Some(iv) = iv_opt {
                range_nonneg = Some(iv);
                if is_rem {
                    let maskv = fresh.new_v();
                    lines = vec![
                        format!("{maskv} = iconst.i64 {}", cand.c - 1),
                        format!("{} = band.i64 {}, {maskv}", cand.result, cand.a_tok),
                    ];
                    repl_ops = vec!["iconst".into(), "band".into()];
                    tmpl = RuleTemplateId::NonNegPow2Srem(cand.k);
                } else {
                    let shiftv = fresh.new_v();
                    lines = vec![
                        format!("{shiftv} = iconst.i64 {}", cand.k),
                        format!("{} = ushr.i64 {}, {shiftv}", cand.result, cand.a_tok),
                    ];
                    repl_ops = vec!["iconst".into(), "ushr".into()];
                    tmpl = RuleTemplateId::NonNegPow2Sdiv(cand.k);
                }
                rule = "signed_pow2_division_strength_reduction_nonneg_fast";
            } else {
                lines = signed_pow2_lines(&cand.a_tok, &cand.result, is_rem, cand.k, &mut fresh);
                repl_ops = signed_pow2_ops(cand.k, is_rem);
                tmpl = if is_rem {
                    RuleTemplateId::SignedPow2Srem(cand.k)
                } else {
                    RuleTemplateId::SignedPow2Sdiv(cand.k)
                };
                rule = "signed_pow2_division_strength_reduction";
            }
            for line in lines {
                new_insts.push(ClifInst::parse(&line));
            }
            changed = true;
            let mut act = RewriteAction::new("signed_pow2_div_rem")
                .rule(rule)
                .block(&block_label)
                .description(format!(
                    "replaced signed {} {} by 2^{} ({}) exact 64-bit sequence",
                    cand.opcode, cand.result, cand.k, rule
                ));
            act.signed_pow2_div_rem = 1;
            if let Some(iv) = range_nonneg {
                act = act
                    .extra("operand_range", serde_json::json!([iv.0, iv.1]))
                    .extra("signed_unbounded", serde_json::json!(false));
            } else {
                act = act.extra("signed_unbounded", serde_json::json!(true));
            }
            actions.push(act);
            let mut w = RewriteWitness::new(tmpl);
            w.block = block_label.clone();
            w.op = cand.opcode.clone();
            w.operands = vec![cand.a_tok.clone()];
            w.result = Some(cand.result.clone());
            w.divisor = Some(cand.c);
            w.shift = Some(cand.k);
            w.range_a = range_nonneg;
            w.replacement_ops = repl_ops;
            witnesses.push(w);
        }
        fn_.blocks[bi].insts = new_insts;
        let _ = changed;
    }
    if fresh.next > 1 {
        fn_.max_v = fn_.max_v.max(fresh.next - 1);
    }
    actions
}

struct OvfCand {
    block_idx: usize,
    inst_idx: usize,
    a_tok: String,
    b_tok: String,
    op_base: String,
    opcode: String,
    result: String,
    ovf_result: String,
}

fn ovf_ranges_safe(op_base: &str, ia: (i64, i64), ib: (i64, i64)) -> bool {
    let (lo, hi): (i128, i128) = match op_base {
        "sadd_overflow" => (ia.0 as i128 + ib.0 as i128, ia.1 as i128 + ib.1 as i128),
        "ssub_overflow" => (ia.0 as i128 - ib.1 as i128, ia.1 as i128 - ib.0 as i128),
        _ => {
            let p1 = ia.0 as i128 * ib.0 as i128;
            let p2 = ia.0 as i128 * ib.1 as i128;
            let p3 = ia.1 as i128 * ib.0 as i128;
            let p4 = ia.1 as i128 * ib.1 as i128;
            (
                p1.min(p2).min(p3).min(p4),
                p1.max(p2).max(p3).max(p4),
            )
        }
    };
    lo >= i64::MIN as i128 && hi <= i64::MAX as i128
}

fn pass_overflow_elim(
    fn_: &mut ClifFunction,
    facts: &ValueFacts,
    cfg: &Cfg,
    use_tnum: bool,
    witnesses: &mut Vec<RewriteWitness>,
) -> Vec<RewriteAction> {
    let mut actions = Vec::new();
    let mut cands = Vec::new();
    let mut seeds = Vec::new();
    for (bi, blk) in fn_.blocks.iter().enumerate() {
        for (ii, inst) in blk.insts.iter().enumerate() {
            if inst.is_alias || inst.opcode.is_empty() {
                continue;
            }
            let opb = inst.op_base();
            if !matches!(opb, "sadd_overflow" | "ssub_overflow" | "smul_overflow") {
                continue;
            }
            if !(inst.opcode == opb || inst.opcode == format!("{opb}.i64")) {
                continue;
            }
            if inst.results.len() != 2 {
                continue;
            }
            let Some((a, b)) = inst.operands.split_once(',') else {
                continue;
            };
            let a_tok = a.trim().to_string();
            let b_tok = b.trim().to_string();
            seeds.push(a_tok.clone());
            seeds.push(b_tok.clone());
            cands.push(OvfCand {
                block_idx: bi,
                inst_idx: ii,
                a_tok,
                b_tok,
                op_base: opb.to_string(),
                opcode: inst.opcode.clone(),
                result: inst.results[0].clone(),
                ovf_result: inst.results[1].clone(),
            });
        }
    }
    if cands.is_empty() {
        return actions;
    }
    let mut iv_prov = IntervalAnalysis::new(fn_, facts, cfg, &seeds);
    struct OvfDecision {
        ia: (i64, i64),
        ib: (i64, i64),
    }
    let mut intervals: Vec<((i64, i64), (i64, i64))> = Vec::with_capacity(cands.len());
    let mut need_tnum = false;
    for c in &cands {
        let ia = iv_prov.interval_of_query(&c.a_tok, c.block_idx);
        let ib = iv_prov.interval_of_query(&c.b_tok, c.block_idx);
        if !ovf_ranges_safe(&c.op_base, ia, ib) {
            need_tnum = true;
        }
        intervals.push((ia, ib));
    }
    if need_tnum && use_tnum && !all_const_tokens(&seeds, fn_, facts) && any_tnum_relevant(&seeds, fn_, facts)
    {
        let mut tn = TnumAnalysis::new(fn_, facts, cfg, &seeds);
        for (ci, c) in cands.iter().enumerate() {
            let (ia0, ib0) = intervals[ci];
            if ovf_ranges_safe(&c.op_base, ia0, ib0) {
                continue;
            }
            let ta = tn.domain_of(&c.a_tok, c.block_idx);
            let tb = tn.domain_of(&c.b_tok, c.block_idx);
            let ia = iv_meet(ia0, (ta.lo, ta.hi));
            let ib = iv_meet(ib0, (tb.lo, tb.hi));
            intervals[ci] = (ia, ib);
        }
    }
    let mut decisions: HashMap<(usize, usize), Option<OvfDecision>> = HashMap::new();
    for (ci, c) in cands.iter().enumerate() {
        let (ia, ib) = intervals[ci];
        let ok = ovf_ranges_safe(&c.op_base, ia, ib);
        decisions.insert(
            (c.block_idx, c.inst_idx),
            if ok {
                Some(OvfDecision { ia, ib })
            } else {
                None
            },
        );
    }
    drop(iv_prov);
    let mut known_zero: HashSet<String> = HashSet::new();
    let mut by_block: HashMap<usize, HashMap<usize, usize>> = HashMap::new();
    for (ci, c) in cands.iter().enumerate() {
        by_block
            .entry(c.block_idx)
            .or_default()
            .insert(c.inst_idx, ci);
    }
    for bi in 0..fn_.blocks.len() {
        let Some(bmap) = by_block.get(&bi) else {
            continue;
        };
        let old_insts = std::mem::take(&mut fn_.blocks[bi].insts);
        let block_label = fn_.blocks[bi].label.clone();
        let mut new_insts = Vec::with_capacity(old_insts.len());
        for (ii, inst) in old_insts.into_iter().enumerate() {
            let Some(&ci) = bmap.get(&ii) else {
                new_insts.push(inst);
                continue;
            };
            let cand = &cands[ci];
            let Some(Some(dec)) = decisions.get(&(bi, ii)) else {
                new_insts.push(inst);
                continue;
            };
            let (repl_op, tmpl) = match cand.op_base.as_str() {
                "sadd_overflow" => ("iadd.i64", RuleTemplateId::OvfElimSadd),
                "ssub_overflow" => ("isub.i64", RuleTemplateId::OvfElimSsub),
                _ => ("imul.i64", RuleTemplateId::OvfElimSmul),
            };
            let repl_op = if cand.opcode.contains('.') {
                repl_op.to_string()
            } else {
                repl_op.split('.').next().unwrap().to_string()
            };
            new_insts.push(ClifInst::parse(&format!(
                "{} = {} {}, {}",
                cand.result, repl_op, cand.a_tok, cand.b_tok
            )));
            new_insts.push(ClifInst::parse(&format!(
                "{} = iconst.i8 0",
                cand.ovf_result
            )));
            known_zero.insert(cand.ovf_result.clone());
            let mut act = RewriteAction::new("overflow_check_elimination")
                .rule("range_proven_overflow_check_elimination")
                .block(&block_label)
                .description(format!(
                    "proved [{},{}] and [{},{}] cannot overflow {}; replaced {} {} with {}",
                    dec.ia.0, dec.ia.1, dec.ib.0, dec.ib.1, cand.op_base, cand.opcode, cand.result, repl_op
                ));
            act.overflow_checks_eliminated = 1;
            act = act.extra(
                "operand_a_range",
                serde_json::json!([dec.ia.0, dec.ia.1]),
            );
            act = act.extra(
                "operand_b_range",
                serde_json::json!([dec.ib.0, dec.ib.1]),
            );
            actions.push(act);
            let mut w = RewriteWitness::new(tmpl);
            w.block = block_label.clone();
            w.op = cand.opcode.clone();
            w.operands = vec![cand.a_tok.clone(), cand.b_tok.clone()];
            w.result = Some(cand.result.clone());
            w.range_a = Some(dec.ia);
            w.range_b = Some(dec.ib);
            w.replacement_ops = vec![
                repl_op.split('.').next().unwrap_or("iadd").to_string(),
                "iconst".to_string(),
            ];
            witnesses.push(w);
        }
        fn_.blocks[bi].insts = new_insts;
        // Fold brif on a proven-zero overflow flag to the false (ok) arm.
        if !known_zero.is_empty() {
            let term_idx = fn_.blocks[bi].terminator_idx();
            if let Some(ti) = term_idx {
                let term = fn_.blocks[bi].insts[ti].clone();
                if term.op_base() == "brif" {
                    let edges = term_edges(&term);
                    if edges.len() >= 2 {
                        let cond = edges[0].cond.clone().unwrap_or_default();
                        let rc = facts.resolve(&cond).to_string();
                        if known_zero.contains(cond.trim()) || known_zero.contains(&rc) {
                            let comment = term.comment().to_string();
                            let mut raw = format!("jump {}", edges[1].target_spec);
                            if !comment.is_empty() {
                                raw.push_str(&comment);
                            }
                            fn_.blocks[bi].insts[ti] = ClifInst::parse(&raw);
                            let mut act = RewriteAction::new("overflow_branch_fold")
                                .rule("range_proven_overflow_check_elimination")
                                .block(&block_label)
                                .description(format!(
                                    "folded overflow brif on constant-zero {} in {} to {}",
                                    cond, block_label, edges[1].dst
                                ));
                            act.branches_removed = 1;
                            actions.push(act);
                        }
                    }
                }
            }
        }
    }
    actions
}

#[derive(Clone, Debug)]
struct AliasResolver {
    resolved_id: Vec<u32>,
    canon_strings: HashMap<u32, String>,
    pairs: Vec<(u32, u32)>,
    len: usize,
}

impl AliasResolver {
    fn build(fn_: &ClifFunction) -> Self {
        let mut pairs: Vec<(u32, u32)> = Vec::new();
        for blk in &fn_.blocks {
            for inst in &blk.insts {
                if inst.is_alias {
                    if let (Some(r), Some(t)) =
                        (inst.results.first(), inst.alias_target.as_ref())
                    {
                        if let (Some(a), Some(b)) = (parse_v_id(r), parse_v_id(t)) {
                            pairs.push((a, b));
                        }
                    }
                }
            }
        }
        let len = fn_.max_v as usize + 1;
        let mut r = Self {
            resolved_id: Vec::new(),
            canon_strings: HashMap::new(),
            pairs,
            len,
        };
        r.rebuild();
        r
    }

    fn add_pairs_from_blocks(&mut self, fn_: &ClifFunction, blocks: &HashSet<String>) {
        let len = fn_.max_v as usize + 1;
        if len > self.len {
            self.len = len;
        }
        let mut added = false;
        for blk in &fn_.blocks {
            if !blocks.contains(&blk.label) {
                continue;
            }
            for inst in &blk.insts {
                if inst.is_alias {
                    if let (Some(r), Some(t)) =
                        (inst.results.first(), inst.alias_target.as_ref())
                    {
                        if let (Some(a), Some(b)) = (parse_v_id(r), parse_v_id(t)) {
                            self.pairs.push((a, b));
                            added = true;
                        }
                    }
                }
            }
        }
        if added {
            self.rebuild();
        }
    }

    fn rebuild(&mut self) {
        let pairs = std::mem::take(&mut self.pairs);
        let len = self.len;
        if pairs.is_empty() {
            self.resolved_id.clear();
            self.canon_strings.clear();
            self.pairs = pairs;
            return;
        }
        let mut next = vec![u32::MAX; len];
        for &(a, b) in &pairs {
            if (a as usize) < len && (b as usize) < len {
                next[a as usize] = b;
            }
        }
        let mut resolved_id: Vec<u32> = vec![0; len];
        for i in 0..len {
            resolved_id[i] = if next[i] == u32::MAX { i as u32 } else { u32::MAX };
        }
        for &(a, _) in &pairs {
            let i = a as usize;
            if i >= len || next[i] == u32::MAX || resolved_id[i] != u32::MAX {
                continue;
            }
            let mut path: Vec<u32> = vec![i as u32];
            let mut cur = next[i];
            let mut steps = 0usize;
            while (cur as usize) < len
                && next[cur as usize] != u32::MAX
                && resolved_id[cur as usize] == u32::MAX
                && steps < 512
            {
                if path.contains(&cur) {
                    break;
                }
                path.push(cur);
                cur = next[cur as usize];
                steps += 1;
            }
            let target = if (cur as usize) < len {
                if next[cur as usize] == u32::MAX {
                    cur
                } else if resolved_id[cur as usize] != u32::MAX {
                    resolved_id[cur as usize]
                } else {
                    cur
                }
            } else {
                i as u32
            };
            for p in path {
                resolved_id[p as usize] = target;
            }
        }
        let mut canon_strings: HashMap<u32, String> = HashMap::new();
        for &(a, _) in &pairs {
            let i = a as usize;
            if i < len && resolved_id[i] != i as u32 {
                let cid = resolved_id[i];
                if !canon_strings.contains_key(&cid) {
                    canon_strings.insert(cid, format!("v{cid}"));
                }
            }
        }
        self.resolved_id = resolved_id;
        self.canon_strings = canon_strings;
        self.pairs = pairs;
    }

    #[inline]
    fn resolve<'a>(&'a self, v: &'a str) -> &'a str {
        let t = v.trim();
        let Some(id) = parse_v_id(t) else {
            return t;
        };
        let idx = id as usize;
        if idx >= self.resolved_id.len() {
            return t;
        }
        let cid = self.resolved_id[idx];
        if cid == id {
            return t;
        }
        self.canon_strings
            .get(&cid)
            .map(|s| s.as_str())
            .unwrap_or(t)
    }
}

fn parse_load_addr_ref<'a>(
    operands: &'a str,
    aliases: &'a AliasResolver,
) -> Option<(&'a str, &'a str, i64)> {
    let ops = operands.trim();
    let (flags, addr_tok) = match ops.rfind(char::is_whitespace) {
        Some(sp) => (&ops[..sp], ops[sp + 1..].trim()),
        None => ("", ops),
    };
    if !addr_tok.starts_with('v') {
        return None;
    }
    let plus = addr_tok.find('+').filter(|&p| p > 0);
    let minus = addr_tok.find('-').filter(|&p| p > 0);
    let (base_tok, off) = if let Some(p) = plus {
        let off = parse_int_imm(&addr_tok[p + 1..]).unwrap_or(0) as i64;
        (&addr_tok[..p], off)
    } else if let Some(p) = minus {
        let off = -(parse_int_imm(&addr_tok[p + 1..]).unwrap_or(0) as i64);
        (&addr_tok[..p], off)
    } else {
        (addr_tok, 0)
    };
    if !base_tok.starts_with('v') {
        return None;
    }
    Some((flags.trim(), aliases.resolve(base_tok), off))
}

fn pass_load_cse(
    fn_: &mut ClifFunction,
    witnesses: &mut Vec<RewriteWitness>,
    only_blocks: Option<&HashSet<String>>,
    cached_aliases: Option<&AliasResolver>,
) -> (Vec<RewriteAction>, bool, Option<AliasResolver>) {
    let mut actions = Vec::new();
    let mut term_changed = false;
    struct LoadChange {
        canonical: String,
        duplicate: String,
        opcode: String,
        flags: String,
        block_label: String,
    }
    // Avoid building full ValueFacts: only aliases are needed for base resolution.
    // Built lazily on the first eligible notrap load; keys own their base token
    // so no borrow of the lazy resolver escapes the current iteration.
    let mut aliases_opt: Option<AliasResolver> = None;
    let mut mapping: HashMap<String, String> = HashMap::new();
    let mut removals: HashSet<(usize, usize)> = HashSet::new();
    let mut changes: Vec<LoadChange> = Vec::new();
    for (bi, blk) in fn_.blocks.iter().enumerate() {
        if let Some(filt) = only_blocks {
            if !filt.contains(&blk.label) {
                continue;
            }
        }
        // Walk in memory order, clearing at store/call/atomic/fence barriers.
        let mut avail: HashMap<(String, String, String, i64), &str> = HashMap::new();
        for (ii, inst) in blk.insts.iter().enumerate() {
            if inst.is_alias || inst.opcode.is_empty() {
                continue;
            }
            let opb = inst.op_base();
            let b0 = opb.as_bytes().first().copied().unwrap_or(0);
            if b0 == b's' || b0 == b'c' || b0 == b'a' || opb.starts_with("return_call") || opb == "fence" {
                if opb.starts_with("store")
                    || opb.starts_with("stack_store")
                    || opb.starts_with("call")
                    || opb.starts_with("return_call")
                    || opb.starts_with("atomic")
                    || opb == "fence"
                {
                    avail.clear();
                }
                continue;
            }
            if !(opb.starts_with("load") || opb.starts_with("uload")) {
                continue;
            }
            if inst.results.is_empty() {
                continue;
            }
            if !inst.operands.contains("notrap") {
                continue;
            }
            if aliases_opt.is_none() && cached_aliases.is_none() {
                aliases_opt = Some(AliasResolver::build(fn_));
            }
            let resolver = aliases_opt.as_ref().or(cached_aliases).unwrap();
            let (flags_s, base_s, off) = {
                let Some((flags, base, off)) = parse_load_addr_ref(&inst.operands, resolver) else {
                    continue;
                };
                (flags.to_string(), base.to_string(), off)
            };
            if !flags_s.split_whitespace().any(|f| f == "notrap") {
                continue;
            }
            let rv = inst.results[0].as_str();
            let key = (
                inst.opcode.clone(),
                flags_s.clone(),
                base_s,
                off,
            );
            if let Some(&canon) = avail.get(&key) {
                if canon != rv {
                    mapping.insert(rv.to_string(), canon.to_string());
                    removals.insert((bi, ii));
                    changes.push(LoadChange {
                        canonical: canon.to_string(),
                        duplicate: rv.to_string(),
                        opcode: inst.opcode.clone(),
                        flags: flags_s,
                        block_label: blk.label.clone(),
                    });
                    continue;
                }
            }
            avail.insert(key, rv);
        }
    }
    if changes.is_empty() {
        return (actions, false, aliases_opt);
    }
    if !mapping.is_empty() {
        let keys: Vec<String> = mapping.keys().cloned().collect();
        for k in keys {
            let mut cur = mapping.get(&k).cloned().unwrap_or_default();
            let mut seen = 0;
            while mapping.contains_key(&cur) {
                if seen > 64 {
                    break;
                }
                seen += 1;
                cur = mapping.get(&cur).cloned().unwrap_or(cur);
            }
            mapping.insert(k, cur);
        }
        for blk in &mut fn_.blocks {
            let term_idx = blk.terminator_idx();
            for (ii, inst) in blk.insts.iter_mut().enumerate() {
                if let Some(nr) = maybe_replace_values_in_raw(&inst.raw, &mapping) {
                    *inst = ClifInst::parse(&nr);
                    if Some(ii) == term_idx {
                        term_changed = true;
                    }
                }
            }
        }
    }
    let mut removals_by_block: HashMap<usize, HashSet<usize>> = HashMap::new();
    for &(bi, ii) in &removals {
        removals_by_block.entry(bi).or_default().insert(ii);
    }
    for (blk_idx, rset) in removals_by_block {
        let old = std::mem::take(&mut fn_.blocks[blk_idx].insts);
        let mut new_insts = Vec::with_capacity(old.len());
        for (ii, inst) in old.into_iter().enumerate() {
            if rset.contains(&ii) {
                continue;
            }
            new_insts.push(inst);
        }
        fn_.blocks[blk_idx].insts = new_insts;
    }
    for ch in changes {
        let mut act = RewriteAction::new("duplicate_load_cse")
            .rule("intra_block_duplicate_load_cse")
            .block(&ch.block_label)
            .description(format!(
                "replaced duplicate load {} with {} in {}",
                ch.duplicate, ch.canonical, ch.block_label
            ));
        act.loads_removed = 1;
        actions.push(act);
        let mut w = RewriteWitness::new(RuleTemplateId::IntraBlockNotrapLoadCse);
        w.block = ch.block_label;
        w.op = ch.opcode;
        w.canonical = Some(ch.canonical);
        w.duplicate = Some(ch.duplicate);
        w.flags = Some(ch.flags);
        w.same_key = Some(true);
        w.barrier_free = Some(true);
        w.same_block = Some(true);
        w.replacement_ops = vec!["replace_uses".to_string()];
        witnesses.push(w);
    }
    (actions, term_changed, aliases_opt)
}

// ---------------------------------------------------------------------------
// Pass N1: algebraic CLIF peepholes
// ---------------------------------------------------------------------------

fn peeph_canon(
    tok: &str,
    local_alias: &HashMap<String, String>,
    local_const: &HashMap<String, i128>,
    facts: &ValueFacts,
) -> String {
    let mut t = tok.trim().to_string();
    let mut seen = 0;
    while let Some(nt) = local_alias.get(&t) {
        if nt == &t || seen >= 32 {
            break;
        }
        t = nt.clone();
        seen += 1;
    }
    if local_const.contains_key(&t) {
        return t;
    }
    facts.resolve(&t).to_string()
}

fn peeph_const_of(
    tok: &str,
    fn_: &ClifFunction,
    facts: &ValueFacts,
    local_alias: &HashMap<String, String>,
    local_const: &mut HashMap<String, i128>,
) -> Option<i128> {
    let t = tok.trim();
    if let Some(c) = local_const.get(t) {
        return Some(*c);
    }
    let ct = peeph_canon(t, local_alias, local_const, facts);
    if let Some(&c) = local_const.get(&ct) {
        local_const.insert(t.to_string(), c);
        return Some(c);
    }
    if let Some(c) = facts.get_const_with(&ct, fn_) {
        local_const.insert(ct.clone(), c);
        return Some(c);
    }
    if let Some(c) = facts.get_const_with(t, fn_) {
        local_const.insert(t.to_string(), c);
        return Some(c);
    }
    parse_int_imm(t)
}

fn peephole_type_of(
    inst: &ClifInst,
    parts: &[String],
    fn_: &ClifFunction,
    facts: &ValueFacts,
) -> String {
    if let Some((_, suf)) = inst.opcode.split_once('.') {
        return suf.to_string();
    }
    for tok in parts {
        let tv = tok.trim();
        if !is_value_token_full(tv) {
            continue;
        }
        let rv = facts.resolve(tv);
        if let Some(prod) = facts.producer_inst(fn_, rv) {
            if let Some((_, suf)) = prod.opcode.split_once('.') {
                return suf.to_string();
            }
        }
        if let Some(ty) = facts.param_types.get(rv) {
            return ty.clone();
        }
    }
    "i64".to_string()
}

fn peeph_set_forward(
    alias_target: &mut Option<String>,
    alias_rule: &mut String,
    alias_const: &mut Option<i128>,
    target_tok: &str,
    rule: &str,
    cval: Option<i128>,
) {
    if !is_value_token_full(target_tok) {
        return;
    }
    *alias_target = Some(target_tok.trim().to_string());
    *alias_rule = rule.to_string();
    if let Some(c) = cval {
        *alias_const = Some(c);
    }
}

fn peeph_zero_forward(
    alias_target: &mut Option<String>,
    alias_rule: &mut String,
    alias_const: &mut Option<i128>,
    zero_new: &mut Option<String>,
    hint: Option<&str>,
    rule: &str,
    fresh: &mut FreshIds,
) {
    if let Some(h) = hint {
        if is_value_token_full(h) {
            peeph_set_forward(alias_target, alias_rule, alias_const, h, rule, Some(0));
            return;
        }
    }
    let z = fresh.new_v();
    *zero_new = Some(z.clone());
    peeph_set_forward(alias_target, alias_rule, alias_const, &z, rule, Some(0));
}

fn split_two_operands(ops: &str) -> Option<(&str, &str)> {
    let c = ops.find(',')?;
    Some((ops[..c].trim(), ops[c + 1..].trim()))
}

fn split_three_operands(ops: &str) -> Option<(&str, &str, &str)> {
    let c1 = ops.find(',')?;
    let rest = &ops[c1 + 1..];
    let c2 = rest.find(',')?;
    Some((
        ops[..c1].trim(),
        rest[..c2].trim(),
        rest[c2 + 1..].trim(),
    ))
}

fn pass_peepholes(
    fn_: &mut ClifFunction,
    facts: &ValueFacts,
    witnesses: &mut Vec<RewriteWitness>,
) -> Vec<RewriteAction> {
    let mut actions = Vec::new();
    let mut total = 0u64;
    let mut rule_counts: BTreeMap<String, u64> = BTreeMap::new();
    let mut fresh = FreshIds::new(facts.max_v);
    let cand_ops = [
        "iadd", "isub", "imul", "band", "bor", "bxor", "ishl", "ushr", "sshr", "select",
    ];
    let mut pending_updates: Vec<(usize, Vec<ClifInst>)> = Vec::new();
    for bi in 0..fn_.blocks.len() {
        let cand_indices: Vec<usize> = fn_.blocks[bi]
            .insts
            .iter()
            .enumerate()
            .filter(|(_, inst)| {
                !inst.is_alias
                    && !inst.opcode.is_empty()
                    && inst.results.len() == 1
                    && !inst.operands.is_empty()
                    && cand_ops.contains(&inst.op_base())
            })
            .map(|(ii, _)| ii)
            .collect();
        if cand_indices.is_empty() {
            continue;
        }
        let mut local_alias: HashMap<String, String> = HashMap::new();
        let mut local_const: HashMap<String, i128> = HashMap::new();
        let block_label = fn_.blocks[bi].label.clone();
        let mut edits: Vec<(usize, Vec<ClifInst>)> = Vec::new();
        for ii in cand_indices {
            let inst = &fn_.blocks[bi].insts[ii];
            let opb = inst.op_base();
            // Fast eligibility prefilter: avoid splitting/cloning operands for the
            // overwhelmingly common non-reducible instructions.
            let ops_str = inst.operands.trim();
            let eligible = match opb {
                "iadd" | "isub" | "imul" | "band" | "bor" | "bxor" => {
                    if let Some((a, b)) = split_two_operands(ops_str) {
                        let ca = peeph_const_of(a, fn_, facts, &local_alias, &mut local_const);
                        let cb = peeph_const_of(b, fn_, facts, &local_alias, &mut local_const);
                        match opb {
                            "iadd" => ca == Some(0) || cb == Some(0),
                            "isub" => cb == Some(0),
                            "imul" => ca.is_some() || cb.is_some(),
                            "band" => {
                                ca.map(to_signed64) == Some(-1)
                                    || cb.map(to_signed64) == Some(-1)
                                    || ca == Some(0)
                                    || cb == Some(0)
                            }
                            _ => ca == Some(0) || cb == Some(0),
                        }
                    } else {
                        false
                    }
                }
                "ishl" | "ushr" | "sshr" => split_two_operands(ops_str)
                    .map(|(_, b)| {
                        peeph_const_of(b, fn_, facts, &local_alias, &mut local_const)
                            == Some(0)
                    })
                    .unwrap_or(false),
                "select" => split_three_operands(ops_str)
                    .map(|(c, t, f)| {
                        peeph_canon(t, &local_alias, &local_const, facts)
                            == peeph_canon(f, &local_alias, &local_const, facts)
                            || matches!(
                                peeph_const_of(c, fn_, facts, &local_alias, &mut local_const),
                                Some(0) | Some(1)
                            )
                    })
                    .unwrap_or(false),
                _ => false,
            };
            if !eligible {
                continue;
            }
            let res = inst.results[0].clone();
            let parts = split_top_level(&inst.operands, ',');
            let ty = peephole_type_of(inst, &parts, fn_, facts);
            let mut alias_target: Option<String> = None;
            let mut alias_rule = String::new();
            let mut alias_const: Option<i128> = None;
            let mut zero_new: Option<String> = None;
            let mut repl_lines: Option<(Vec<String>, String)> = None;
            match opb {
                "iadd" | "isub" | "imul" | "band" | "bor" | "bxor" => {
                    if parts.len() == 2 {
                        let a = parts[0].trim().to_string();
                        let b = parts[1].trim().to_string();
                        let ca = peeph_const_of(
                            &a,
                            fn_,
                            facts,
                            &local_alias,
                            &mut local_const,
                        );
                        let cb = peeph_const_of(
                            &b,
                            fn_,
                            facts,
                            &local_alias,
                            &mut local_const,
                        );
                        match opb {
                            "iadd" => {
                                if cb == Some(0) {
                                    peeph_set_forward(
                                        &mut alias_target,
                                        &mut alias_rule,
                                        &mut alias_const,
                                        &a,
                                        "iadd_zero",
                                        None,
                                    );
                                } else if ca == Some(0) {
                                    peeph_set_forward(
                                        &mut alias_target,
                                        &mut alias_rule,
                                        &mut alias_const,
                                        &b,
                                        "iadd_zero",
                                        None,
                                    );
                                }
                            }
                            "isub" => {
                                if cb == Some(0) {
                                    peeph_set_forward(
                                        &mut alias_target,
                                        &mut alias_rule,
                                        &mut alias_const,
                                        &a,
                                        "isub_zero",
                                        None,
                                    );
                                }
                            }
                            "imul" => {
                                if ca == Some(0) {
                                    peeph_zero_forward(
                                        &mut alias_target,
                                        &mut alias_rule,
                                        &mut alias_const,
                                        &mut zero_new,
                                        Some(&a),
                                        "imul_zero",
                                        &mut fresh,
                                    );
                                } else if cb == Some(0) {
                                    peeph_zero_forward(
                                        &mut alias_target,
                                        &mut alias_rule,
                                        &mut alias_const,
                                        &mut zero_new,
                                        Some(&b),
                                        "imul_zero",
                                        &mut fresh,
                                    );
                                } else if ca == Some(1) {
                                    peeph_set_forward(
                                        &mut alias_target,
                                        &mut alias_rule,
                                        &mut alias_const,
                                        &b,
                                        "imul_one",
                                        None,
                                    );
                                } else if cb == Some(1) {
                                    peeph_set_forward(
                                        &mut alias_target,
                                        &mut alias_rule,
                                        &mut alias_const,
                                        &a,
                                        "imul_one",
                                        None,
                                    );
                                } else {
                                    let mut cnc: Option<i64> = None;
                                    let mut xc: Option<String> = None;
                                    if let Some(ca_) = ca {
                                        cnc = Some(to_signed64(ca_));
                                        xc = Some(b.clone());
                                    } else if let Some(cb_) = cb {
                                        cnc = Some(to_signed64(cb_));
                                        xc = Some(a.clone());
                                    }
                                    if let (Some(cn), Some(xc_)) = (cnc, xc) {
                                        if cn > 1
                                            && ((cn as u64) & ((cn as u64) - 1)) == 0
                                            && is_value_token_full(&xc_)
                                        {
                                            let k = 63 - (cn as u64).leading_zeros();
                                            let max_k = if ty == "i32" { 30 } else { 62 };
                                            if k >= 1 && k <= max_k {
                                                let fk = fresh.new_v();
                                                let lines = vec![
                                                    format!("{fk} = iconst.{ty} {k}"),
                                                    format!(
                                                        "{res} = ishl.{ty} {}, {fk}",
                                                        xc_.trim()
                                                    ),
                                                ];
                                                repl_lines = Some((
                                                    lines,
                                                    "imul_pow2_to_ishl".to_string(),
                                                ));
                                            }
                                        }
                                    }
                                }
                            }
                            "band" => {
                                if ca.map(to_signed64) == Some(-1) {
                                    peeph_set_forward(
                                        &mut alias_target,
                                        &mut alias_rule,
                                        &mut alias_const,
                                        &b,
                                        "band_allones",
                                        None,
                                    );
                                } else if cb.map(to_signed64) == Some(-1) {
                                    peeph_set_forward(
                                        &mut alias_target,
                                        &mut alias_rule,
                                        &mut alias_const,
                                        &a,
                                        "band_allones",
                                        None,
                                    );
                                } else if ca == Some(0) {
                                    peeph_zero_forward(
                                        &mut alias_target,
                                        &mut alias_rule,
                                        &mut alias_const,
                                        &mut zero_new,
                                        Some(&a),
                                        "band_zero",
                                        &mut fresh,
                                    );
                                } else if cb == Some(0) {
                                    peeph_zero_forward(
                                        &mut alias_target,
                                        &mut alias_rule,
                                        &mut alias_const,
                                        &mut zero_new,
                                        Some(&b),
                                        "band_zero",
                                        &mut fresh,
                                    );
                                }
                            }
                            "bor" | "bxor" => {
                                if cb == Some(0) {
                                    peeph_set_forward(
                                        &mut alias_target,
                                        &mut alias_rule,
                                        &mut alias_const,
                                        &a,
                                        &format!("{opb}_zero"),
                                        None,
                                    );
                                } else if ca == Some(0) {
                                    peeph_set_forward(
                                        &mut alias_target,
                                        &mut alias_rule,
                                        &mut alias_const,
                                        &b,
                                        &format!("{opb}_zero"),
                                        None,
                                    );
                                }
                            }
                            _ => {}
                        }
                    }
                }
                "ishl" | "ushr" | "sshr" => {
                    if parts.len() == 2 {
                        let a = parts[0].trim().to_string();
                        let b = parts[1].trim().to_string();
                        if peeph_const_of(
                            &b,
                            fn_,
                            facts,
                            &local_alias,
                            &mut local_const,
                        ) == Some(0)
                        {
                            peeph_set_forward(
                                &mut alias_target,
                                &mut alias_rule,
                                &mut alias_const,
                                &a,
                                &format!("{opb}_zero"),
                                None,
                            );
                        }
                    }
                }
                "select" => {
                    if parts.len() == 3 {
                        let c = parts[0].trim().to_string();
                        let t = parts[1].trim().to_string();
                        let f = parts[2].trim().to_string();
                        let ct = peeph_canon(&t, &local_alias, &local_const, facts);
                        let cf = peeph_canon(&f, &local_alias, &local_const, facts);
                        if ct == cf {
                            peeph_set_forward(
                                &mut alias_target,
                                &mut alias_rule,
                                &mut alias_const,
                                &t,
                                "select_same_arm",
                                None,
                            );
                        } else {
                            let cc = peeph_const_of(
                                &c,
                                fn_,
                                facts,
                                &local_alias,
                                &mut local_const,
                            );
                            if cc == Some(1) {
                                peeph_set_forward(
                                    &mut alias_target,
                                    &mut alias_rule,
                                    &mut alias_const,
                                    &t,
                                    "select_const_true",
                                    None,
                                );
                            } else if cc == Some(0) {
                                peeph_set_forward(
                                    &mut alias_target,
                                    &mut alias_rule,
                                    &mut alias_const,
                                    &f,
                                    "select_const_false",
                                    None,
                                );
                            }
                        }
                    }
                }
                _ => {}
            }
            if let Some((lines, rule)) = repl_lines {
                let repl: Vec<ClifInst> =
                    lines.into_iter().map(|line| ClifInst::parse(&line)).collect();
                edits.push((ii, repl));
                *rule_counts.entry(rule.clone()).or_insert(0) += 1;
                total += 1;
                if rule == "imul_pow2_to_ishl" && parts.len() == 2 {
                    let a = parts[0].trim().to_string();
                    let b = parts[1].trim().to_string();
                    let ca = facts.get_const_with(&a, fn_).or_else(|| parse_int_imm(&a));
                    let cb = facts.get_const_with(&b, fn_).or_else(|| parse_int_imm(&b));
                    let (const_a, const_b, cn) = match (ca, cb) {
                        (Some(x), None) => (Some(to_signed64(x) as i64), None, to_signed64(x)),
                        (None, Some(y)) => (None, Some(to_signed64(y) as i64), to_signed64(y)),
                        _ => (None, None, 0),
                    };
                    if cn > 1 && ((cn as u64) & ((cn as u64) - 1)) == 0 {
                        let k = (63 - (cn as u64).leading_zeros()) as u8;
                        let mut w = RewriteWitness::new(RuleTemplateId::PeepholeMulPow2);
                        w.block = block_label.clone();
                        w.op = inst.opcode.clone();
                        w.operands = vec![a, b];
                        w.result = Some(res.clone());
                        w.peephole_rule = Some("imul_pow2_to_ishl".to_string());
                        w.const_a = const_a;
                        w.const_b = const_b;
                        w.shift = Some(k);
                        w.bits = Some(if ty == "i32" { 32 } else { 64 });
                        w.replacement_ops = vec!["iconst".to_string(), "ishl".to_string()];
                        witnesses.push(w);
                    }
                }
                continue;
            }
            if let Some(target) = alias_target {
                let mut repl: Vec<ClifInst> = Vec::new();
                if let Some(z) = &zero_new {
                    repl.push(ClifInst::parse(&format!("{z} = iconst.{ty} 0")));
                }
                let final_const = alias_const.or_else(|| {
                    peeph_const_of(
                        &target,
                        fn_,
                        facts,
                        &local_alias,
                        &mut local_const,
                    )
                });
                let comment = inst.comment().to_string();
                let mut raw = format!("{res} -> {target}");
                if !comment.is_empty() {
                    raw.push_str(&comment);
                }
                repl.push(ClifInst::parse(&raw));
                edits.push((ii, repl));
                local_alias.insert(res.clone(), target.clone());
                if let Some(c) = final_const {
                    local_const.insert(res.clone(), c);
                    local_const.insert(target.clone(), c);
                    if let Some(z) = &zero_new {
                        local_const.insert(z.clone(), 0);
                    }
                }
                *rule_counts.entry(alias_rule.clone()).or_insert(0) += 1;
                total += 1;
                match alias_rule.as_str() {
                    "iadd_zero" | "isub_zero" if parts.len() == 2 => {
                        let a = parts[0].trim().to_string();
                        let b = parts[1].trim().to_string();
                        let ca = facts.get_const_with(&a, fn_).or_else(|| parse_int_imm(&a));
                        let cb = facts.get_const_with(&b, fn_).or_else(|| parse_int_imm(&b));
                        let mut w = RewriteWitness::new(RuleTemplateId::PeepholeAddZero);
                        w.block = block_label.clone();
                        w.op = inst.opcode.clone();
                        w.operands = vec![a, b];
                        w.result = Some(res.clone());
                        w.peephole_rule = Some(alias_rule.clone());
                        w.const_a = ca.map(|x| to_signed64(x) as i64);
                        w.const_b = cb.map(|x| to_signed64(x) as i64);
                        w.replacement_ops = vec!["alias".to_string()];
                        witnesses.push(w);
                    }
                    "select_same_arm" if parts.len() == 3 => {
                        let c = parts[0].trim().to_string();
                        let t = parts[1].trim().to_string();
                        let ct = peeph_canon(&t, &local_alias, &local_const, facts);
                        let f = parts[2].trim().to_string();
                        let cf = peeph_canon(&f, &local_alias, &local_const, facts);
                        if ct == cf {
                            let mut w =
                                RewriteWitness::new(RuleTemplateId::PeepholeSameArmSelect);
                            w.block = block_label.clone();
                            w.op = "select".to_string();
                            w.operands = vec![c, ct.clone(), cf];
                            w.result = Some(res.clone());
                            w.peephole_rule = Some("select_same_arm".to_string());
                            w.replacement_ops = vec!["alias".to_string()];
                            witnesses.push(w);
                        }
                    }
                    _ => {}
                }
                continue;
            }
        }
        if !edits.is_empty() {
            let mut new_insts: Vec<ClifInst> =
                Vec::with_capacity(fn_.blocks[bi].insts.len() + edits.len());
            let mut ep = 0usize;
            for (ii, inst) in fn_.blocks[bi].insts.iter().enumerate() {
                if ep < edits.len() && edits[ep].0 == ii {
                    new_insts.extend(edits[ep].1.iter().cloned());
                    ep += 1;
                } else {
                    new_insts.push(inst.clone());
                }
            }
            pending_updates.push((bi, new_insts));
        }
    }
    for (bi, new_insts) in pending_updates {
        fn_.blocks[bi].insts = new_insts;
    }
    if fresh.next > 1 {
        fn_.max_v = fn_.max_v.max(fresh.next - 1);
    }
    if total == 0 {
        return actions;
    }
    let mut rc_map = serde_json::Map::new();
    for (k, v) in &rule_counts {
        rc_map.insert(k.clone(), serde_json::json!(v));
    }
    let desc_parts: Vec<String> = rule_counts
        .iter()
        .map(|(k, v)| format!("{k}={v}"))
        .collect();
    let mut act = RewriteAction::new("peephole")
        .rule("algebraic_clif_peephole")
        .description(format!(
            "applied {} algebraic CLIF peephole(s): {}",
            total,
            desc_parts.join(", ")
        ))
        .extra("rule_counts", serde_json::Value::Object(rc_map));
    act.peepholes = total;
    actions.push(act);
    actions
}

// ---------------------------------------------------------------------------
// Pass P: Bounded SBBV-Lite (Static Basic Block Versioning)
// ---------------------------------------------------------------------------

fn sbbv_retarget_target_spec(spec: &str, old_label: &str, new_label: &str) -> String {
    let s = spec.trim();
    if s == old_label {
        return new_label.to_string();
    }
    if s.starts_with(old_label)
        && s.len() > old_label.len()
        && s.as_bytes()[old_label.len()] == b'('
    {
        return format!("{}{}", new_label, &s[old_label.len()..]);
    }
    s.to_string()
}

fn sbbv_redirect_edge_to_label(
    fn_: &mut ClifFunction,
    pred_bi: usize,
    old_label: &str,
    edge_kind: EdgeKind,
    new_label: &str,
) -> bool {
    let Some(ti) = fn_.blocks.get(pred_bi).and_then(|b| b.terminator_idx()) else {
        return false;
    };
    let term = fn_.blocks[pred_bi].insts[ti].clone();
    let comment = term.comment().to_string();
    let raw = match term.op_base() {
        "jump" => {
            let edges = term_edges(&term);
            if edges.is_empty() || edges[0].dst != old_label {
                return false;
            }
            let spec = term.operands.trim().to_string();
            let new_spec = sbbv_retarget_target_spec(&spec, old_label, new_label);
            let mut r = format!("{} {}", term.opcode, new_spec);
            if !comment.is_empty() {
                r.push_str(&comment);
            }
            r
        }
        "brif" => {
            let parts = split_top_level(&term.operands, ',');
            if parts.len() != 3 {
                return false;
            }
            let cond = parts[0].trim().to_string();
            let mut tspec = parts[1].trim().to_string();
            let mut fspec = parts[2].trim().to_string();
            match edge_kind {
                EdgeKind::True => {
                    if parse_block_spec_ref(&tspec).0 != old_label {
                        return false;
                    }
                    tspec = sbbv_retarget_target_spec(&tspec, old_label, new_label);
                }
                EdgeKind::False => {
                    if parse_block_spec_ref(&fspec).0 != old_label {
                        return false;
                    }
                    fspec = sbbv_retarget_target_spec(&fspec, old_label, new_label);
                }
                _ => return false,
            }
            let mut r = format!("{} {}, {}, {}", term.opcode, cond, tspec, fspec);
            if !comment.is_empty() {
                r.push_str(&comment);
            }
            r
        }
        _ => return false,
    };
    fn_.blocks[pred_bi].insts[ti] = ClifInst::parse(&raw);
    true
}

fn sbbv_local_dce(blk: &mut ClifBlock, defined_results: &HashSet<String>) -> u64 {
    let mut removed = 0u64;
    let mut changed = true;
    while changed {
        changed = false;
        let mut uses: HashSet<String> = HashSet::new();
        for inst in &blk.insts {
            if inst.opcode.is_empty() {
                continue;
            }
            for u in inst.uses_values() {
                uses.insert(u);
            }
        }
        let mut keep: Vec<ClifInst> = Vec::with_capacity(blk.insts.len());
        for inst in blk.insts.drain(..) {
            if inst.opcode.is_empty() {
                keep.push(inst);
                continue;
            }
            if inst.is_alias {
                if let Some(r) = inst.results.first() {
                    if defined_results.contains(r) && !uses.contains(r) {
                        removed += 1;
                        changed = true;
                        continue;
                    }
                }
                keep.push(inst);
                continue;
            }
            if !inst.results.is_empty()
                && inst
                    .results
                    .iter()
                    .all(|r| defined_results.contains(r) && !uses.contains(r))
                && is_pure_instance(&inst)
            {
                removed += 1;
                changed = true;
                continue;
            }
            keep.push(inst);
        }
        blk.insts = keep;
    }
    removed
}

fn sbbv_trace_used_params(
    tok: &str,
    depth: usize,
    seen: &mut HashSet<String>,
    pnames: &HashSet<String>,
    used_params: &mut Vec<String>,
    facts: &ValueFacts,
    fn_: &ClifFunction,
) {
    if depth > 8 {
        return;
    }
    let rv = facts.resolve(tok.trim()).to_string();
    if pnames.contains(&rv) {
        if !used_params.contains(&rv) {
            used_params.push(rv);
        }
        return;
    }
    if rv.is_empty() || !seen.insert(rv.clone()) {
        return;
    }
    let Some(p) = facts.producer_inst(fn_, &rv) else {
        return;
    };
    if matches!(
        p.op_base(),
        "ireduce" | "uextend" | "sextend" | "band" | "bor" | "bxor"
    ) {
        let uses = p.uses_values();
        for u in uses {
            sbbv_trace_used_params(&u, depth + 1, seen, pnames, used_params, facts, fn_);
        }
    }
}

fn sbbv_trace_tok_local(
    tok: &str,
    defs: &HashMap<&str, &ClifInst>,
    params: &HashSet<&str>,
    depth: usize,
) -> bool {
    if depth > 8 {
        return false;
    }
    let t = tok.trim();
    if t.is_empty() {
        return false;
    }
    if params.contains(t) {
        return true;
    }
    let Some(inst) = defs.get(t) else {
        return false;
    };
    if inst.is_alias {
        return inst
            .alias_target
            .as_deref()
            .map(|x| sbbv_trace_tok_local(x, defs, params, depth + 1))
            .unwrap_or(false);
    }
    if matches!(
        inst.op_base(),
        "ireduce" | "uextend" | "sextend" | "band" | "bor" | "bxor"
    ) {
        for u in inst.uses_values() {
            if sbbv_trace_tok_local(&u, defs, params, depth + 1) {
                return true;
            }
        }
    }
    false
}

fn sbbv_quick_precheck(fn_: &ClifFunction) -> bool {
    let mut cand_map: HashMap<&str, usize> = HashMap::new();
    let mut cand_bis: Vec<usize> = Vec::new();
    for (bi, blk) in fn_.blocks.iter().enumerate() {
        if blk.params.is_empty() || blk.insts.len() > 16 {
            continue;
        }
        let mut code_count = 0usize;
        let mut has_icmp = false;
        let mut bad = false;
        for inst in &blk.insts {
            if inst.is_alias || inst.opcode.is_empty() {
                continue;
            }
            code_count += 1;
            let ob = inst.op_base();
            if ob == "br_table" {
                bad = true;
                break;
            }
            if ob == "icmp" {
                has_icmp = true;
            }
        }
        if bad || code_count > 14 || !has_icmp {
            continue;
        }
        let Some(term) = blk.terminator() else {
            continue;
        };
        if term.op_base() != "brif" {
            continue;
        }
        if cand_map.insert(blk.label.as_str(), cand_bis.len()).is_none() {
            cand_bis.push(bi);
        }
    }
    if cand_bis.is_empty() {
        return false;
    }
    let mut pred_srcs: Vec<Vec<usize>> = vec![Vec::new(); cand_bis.len()];
    for (src, blk) in fn_.blocks.iter().enumerate() {
        let Some(term) = blk.terminator() else {
            continue;
        };
        let mut push_tgt = |lab: &str| {
            if let Some(&ci) = cand_map.get(lab) {
                let v = &mut pred_srcs[ci];
                if !v.contains(&src) {
                    v.push(src);
                }
            }
        };
        match term.op_base() {
            "jump" => {
                let (lab, _) = parse_block_spec_ref(&term.operands);
                push_tgt(lab);
            }
            "brif" => {
                if let Some((tl, fl)) = brif_target_labels(term) {
                    push_tgt(tl);
                    push_tgt(fl);
                }
            }
            "return" | "return_call" | "return_call_indirect" | "trap" | "trapz" => {}
            _ => {
                for spec in scan_block_specs(&term.operands) {
                    let (lab, _) = parse_block_spec_ref(&spec);
                    push_tgt(lab);
                }
            }
        }
    }
    // Local cond-param trace + strict SSA external-use gate.
    let max_v = fn_.max_v as usize;
    let mut total_uses: Vec<u32> = vec![0; max_v + 1];
    let mut any_pred_ok = false;
    for (ci, _) in cand_bis.iter().enumerate() {
        if pred_srcs[ci].len() >= 2 {
            any_pred_ok = true;
        }
    }
    if !any_pred_ok {
        return false;
    }
    for blk in &fn_.blocks {
        for inst in &blk.insts {
            if inst.opcode.is_empty() {
                continue;
            }
            for u in inst.uses_values() {
                if let Some(id) = parse_v_id(&u) {
                    if (id as usize) <= max_v {
                        total_uses[id as usize] += 1;
                    }
                }
            }
        }
    }
    for (ci, &bi) in cand_bis.iter().enumerate() {
        if pred_srcs[ci].len() < 2 {
            continue;
        }
        let blk = &fn_.blocks[bi];
        let params: HashSet<&str> =
            blk.params.iter().map(|(pv, _)| pv.as_str()).collect();
        let mut defs: HashMap<&str, &ClifInst> = HashMap::new();
        for inst in &blk.insts {
            if inst.opcode.is_empty() {
                continue;
            }
            for r in &inst.results {
                defs.insert(r.as_str(), inst);
            }
        }
        let cond = blk
            .terminator()
            .and_then(|t| {
                let cpos = t.operands.find(',')?;
                Some(t.operands[..cpos].trim().to_string())
            })
            .unwrap_or_default();
        let cond_inst = defs.get(cond.as_str()).copied().or_else(|| {
            let mut cur = cond.as_str();
            for _ in 0..8 {
                let Some(i) = defs.get(cur) else { return None };
                if !i.is_alias {
                    return Some(*i);
                }
                cur = i.alias_target.as_deref()?.trim();
            }
            None
        });
        let Some(cond_inst) = cond_inst else { continue };
        if cond_inst.op_base() != "icmp" {
            continue;
        }
        let Some((_cc, a, b)) = parse_icmp(cond_inst) else {
            continue;
        };
        if !(sbbv_trace_tok_local(&a, &defs, &params, 0)
            || sbbv_trace_tok_local(&b, &defs, &params, 0))
        {
            continue;
        }
        let mut defined: HashSet<&str> = params.clone();
        for inst in &blk.insts {
            if inst.opcode.is_empty() {
                continue;
            }
            for r in &inst.results {
                defined.insert(r.as_str());
            }
        }
        let mut local_uses: HashMap<String, u32> = HashMap::new();
        for inst in &blk.insts {
            if inst.opcode.is_empty() {
                continue;
            }
            for u in inst.uses_values() {
                if defined.contains(u.as_str()) {
                    *local_uses.entry(u).or_insert(0) += 1;
                }
            }
        }
        let mut ssa_ok = true;
        for nm in &defined {
            let total = parse_v_id(nm)
                .and_then(|id| total_uses.get(id as usize).copied())
                .unwrap_or(0);
            if total > local_uses.get(*nm).copied().unwrap_or(0) {
                ssa_ok = false;
                break;
            }
        }
        if ssa_ok {
            return true;
        }
    }
    false
}

fn pass_sbbv(
    fn_: &mut ClifFunction,
    actions: &mut Vec<RewriteAction>,
    mut cached_facts: Option<&ValueFacts>,
    mut cached_cfg: Option<&Cfg>,
) -> bool {
    if !sbbv_quick_precheck(fn_) {
        return false;
    }
    const MAX_VERSIONS: usize = 4;
    let mut versions_done = 0usize;
    let mut any_changed = false;
    while versions_done < MAX_VERSIONS {
        let owned_facts = if cached_facts.is_none() {
            Some(ValueFacts::build(fn_))
        } else {
            None
        };
        let owned_cfg = if cached_cfg.is_none() {
            Some(Cfg::build(fn_))
        } else {
            None
        };
        let facts: &ValueFacts = match cached_facts.take() {
            Some(f) => f,
            None => owned_facts.as_ref().unwrap(),
        };
        let cfg: &Cfg = match cached_cfg.take() {
            Some(c) => c,
            None => owned_cfg.as_ref().unwrap(),
        };
        let reachable = &cfg.reachable;
        struct SbbvCand {
            bi: usize,
            pedges: [usize; 2],
            bp: String,
        }
        let mut pre_candidates: Vec<SbbvCand> = Vec::new();
        let mut seeds: Vec<String> = Vec::new();
        for bi in 0..fn_.blocks.len() {
            if !reachable.get(bi).copied().unwrap_or(false) {
                continue;
            }
            let blk = &fn_.blocks[bi];
            let code_count = blk.code_insts().count();
            if code_count > 14 || blk.insts.len() > 16 {
                continue;
            }
            if blk.params.is_empty() {
                continue;
            }
            if blk.code_insts().any(|i| i.op_base() == "br_table") {
                continue;
            }
            let pedges: Vec<usize> = cfg.in_edges[bi]
                .iter()
                .copied()
                .filter(|&ei| reachable.get(cfg.edges[ei].src).copied().unwrap_or(false))
                .collect();
            if pedges.len() != 2 || cfg.edges[pedges[0]].src == cfg.edges[pedges[1]].src {
                continue;
            }
            if pedges.iter().any(|&ei| cfg.dom_i(bi, cfg.edges[ei].src)) {
                continue;
            }
            if pedges.iter().any(|&ei| cfg.edges[ei].dst != bi) {
                continue;
            }
            let Some(term) = blk.terminator() else {
                continue;
            };
            if term.op_base() != "brif" {
                continue;
            }
            let edges = term_edges(term);
            if edges.len() < 2 {
                continue;
            }
            let cond = edges[0].cond.clone().unwrap_or_default();
            let cond_leaf = facts.resolve(&cond).to_string();
            let Some(cond_inst) = facts.producer_inst(fn_, &cond_leaf) else {
                continue;
            };
            if cond_inst.op_base() != "icmp" {
                continue;
            }
            if facts.producer_block(&cond_leaf) != Some(bi) {
                continue;
            }
            let Some((_cc, a, b)) = parse_icmp(cond_inst) else {
                continue;
            };
            let pnames_vec: Vec<String> = blk
                .params
                .iter()
                .map(|(pv, _)| pv.clone())
                .collect();
            let pnames: HashSet<String> = pnames_vec.iter().cloned().collect();
            let mut used_params: Vec<String> = Vec::new();
            for tok in [a, b] {
                let mut seen_trace = HashSet::new();
                sbbv_trace_used_params(
                    &tok,
                    0,
                    &mut seen_trace,
                    &pnames,
                    &mut used_params,
                    &facts,
                    fn_,
                );
            }
            if used_params.is_empty() {
                continue;
            }
            // Strict SSA external-use rule: all values defined in B must be
            // used only inside B (checked later with total use counts).
            let mut arg_seeds: Vec<String> = Vec::new();
            let mut interesting_memo: HashMap<String, bool> = HashMap::new();
            let mut any_interesting_arg = false;
            for &pei in &pedges {
                let e = &cfg.edges[pei];
                for pv in &used_params {
                    if let Some(pidx) = pnames_vec.iter().position(|p| p == pv) {
                        if pidx < e.args.len() {
                            let tok = e.args[pidx].trim().to_string();
                            let mut visiting = HashSet::new();
                            if tnum_value_interesting(
                                &tok,
                                fn_,
                                &facts,
                                &mut interesting_memo,
                                &mut visiting,
                                0,
                            ) {
                                any_interesting_arg = true;
                            }
                            arg_seeds.push(tok);
                        }
                    }
                }
            }
            if arg_seeds.is_empty() || !any_interesting_arg {
                continue;
            }
            for tok in &arg_seeds {
                seeds.push(tok.clone());
            }
            for inst in &blk.insts {
                if inst.opcode.is_empty() {
                    continue;
                }
                for u in inst.uses_values() {
                    if is_value_token_full(&u) {
                        seeds.push(u);
                    }
                }
            }
            pre_candidates.push(SbbvCand {
                bi,
                pedges: [pedges[0], pedges[1]],
                bp: used_params[0].clone(),
            });
        }
        if pre_candidates.is_empty() {
            break;
        }
        // Global use counts for the strict SSA external-use rule.
        let max_v = facts.max_v as usize;
        let mut total_uses: Vec<u32> = vec![0; max_v + 1];
        for blk in &fn_.blocks {
            for inst in &blk.insts {
                if inst.opcode.is_empty() {
                    continue;
                }
                for u in inst.uses_values() {
                    if let Some(id) = parse_v_id(&u) {
                        if (id as usize) <= max_v {
                            total_uses[id as usize] += 1;
                        }
                    }
                }
            }
        }
        let mut candidates: Vec<SbbvCand> = Vec::new();
        for cand in pre_candidates {
            let blk = &fn_.blocks[cand.bi];
            let mut defined: HashSet<String> = blk
                .params
                .iter()
                .map(|(pv, _)| pv.clone())
                .collect();
            for inst in &blk.insts {
                if inst.opcode.is_empty() {
                    continue;
                }
                for r in &inst.results {
                    defined.insert(r.clone());
                }
            }
            let mut local_uses: HashMap<String, u32> = HashMap::new();
            for inst in &blk.insts {
                if inst.opcode.is_empty() {
                    continue;
                }
                for u in inst.uses_values() {
                    if defined.contains(&u) {
                        *local_uses.entry(u).or_insert(0) += 1;
                    }
                }
            }
            let mut ok = true;
            for nm in &defined {
                let total = parse_v_id(nm)
                    .and_then(|id| total_uses.get(id as usize).copied())
                    .unwrap_or(0);
                if total > local_uses.get(nm).copied().unwrap_or(0) {
                    ok = false;
                    break;
                }
            }
            if ok {
                candidates.push(cand);
            }
        }
        if candidates.is_empty() {
            break;
        }
        let mut prov = Some(TnumAnalysis::new(fn_, facts, cfg, &seeds));
        let mut applied_this_round = false;
        for cand in &candidates {
            if versions_done >= MAX_VERSIONS {
                break;
            }
            let bi = cand.bi;
            let blk_params: Vec<(String, String)> = fn_.blocks[bi].params.clone();
            let pnames_vec: Vec<String> = blk_params.iter().map(|(pv, _)| pv.clone()).collect();
            let Some(bp_idx) = pnames_vec.iter().position(|p| p == &cand.bp) else {
                continue;
            };
            let mut pred_doms: Vec<Option<TnumDom>> = Vec::with_capacity(2);
            for &pei in &cand.pedges {
                let e = &cfg.edges[pei];
                if bp_idx >= e.args.len() {
                    pred_doms.push(None);
                    continue;
                }
                let arg = e.args[bp_idx].trim();
                if is_value_token_full(arg) {
                    let d = prov.as_mut().unwrap().domain_of(arg, e.src);
                    let d = prov.as_mut().unwrap().refine_edge(d, e.src, arg, e.kind);
                    pred_doms.push(Some(d));
                } else if let Some(imm) = parse_int_imm(arg) {
                    pred_doms.push(Some(dom_const_pattern((imm as u64) & U64MAX, 64)));
                } else {
                    pred_doms.push(None);
                }
            }
            if pred_doms[0].is_none() || pred_doms[1].is_none() {
                continue;
            }
            if pred_doms[0] == pred_doms[1] {
                continue;
            }
            let mut chosen: Option<(usize, usize, bool, TnumDom)> = None;
            for pi in 0..2usize {
                let pei = cand.pedges[pi];
                let pe_src = cfg.edges[pei].src;
                let mut penv: HashMap<String, TnumDom> = HashMap::new();
                let blk_cur = &fn_.blocks[bi];
                let term = match blk_cur.terminator() {
                    Some(t) => t,
                    None => continue,
                };
                let edges_cur = term_edges(term);
                if edges_cur.len() < 2 {
                    continue;
                }
                let cond = edges_cur[0].cond.clone().unwrap_or_default();
                let e = &cfg.edges[pei];
                for (k, (pv, _)) in blk_cur.params.iter().enumerate() {
                    if k >= e.args.len() {
                        continue;
                    }
                    let arg = e.args[k].trim();
                    let d_arg = if is_value_token_full(arg) {
                        let d = prov.as_mut().unwrap().domain_of(arg, pe_src);
                        Some(prov.as_mut().unwrap().refine_edge(d, pe_src, arg, e.kind))
                    } else {
                        parse_int_imm(arg)
                            .map(|imm| dom_const_pattern((imm as u64) & U64MAX, 64))
                    };
                    if let Some(da) = d_arg {
                        penv.insert(pv.clone(), da);
                    }
                }
                let cdom = prov.as_mut().unwrap().domain_of_with_overrides(&cond, pe_src, &penv);
                let truth = if cdom.t.mask == 0 {
                    let val = cdom.t.value;
                    if val == 0 || val == 1 {
                        Some(val == 1)
                    } else if cdom.lo == cdom.hi {
                        Some(val != 0)
                    } else {
                        None
                    }
                } else {
                    None
                };
                if let Some(truth) = truth {
                    chosen = Some((pi, pei, truth, pred_doms[pi].unwrap()));
                    break;
                }
            }
            let Some((_pi, pei, truth, _chosen_dom)) = chosen else {
                continue;
            };
            // Clone block with fresh label + value names.
            let mut fblocks = FreshBlockIds::new(fn_);
            let new_label = fblocks.new_label();
            let mut fvals = FreshIds::new(facts.max_v.max(fn_.max_v));
            let blk = &fn_.blocks[bi];
            let old_label = blk.label.clone();
            let codes = blk.code_insts().count();
            let mut val_map: HashMap<String, String> = HashMap::new();
            for (pv, _) in &blk.params {
                val_map.insert(pv.clone(), fvals.new_v());
            }
            for inst in &blk.insts {
                if inst.opcode.is_empty() {
                    continue;
                }
                for r in &inst.results {
                    if !val_map.contains_key(r) {
                        val_map.insert(r.clone(), fvals.new_v());
                    }
                }
            }
            let defined_names: HashSet<String> = val_map.keys().cloned().collect();
            let mut ssa_ok = true;
            let mut local_uses2: HashMap<String, u32> = HashMap::new();
            for inst in &blk.insts {
                if inst.opcode.is_empty() {
                    continue;
                }
                for u in inst.uses_values() {
                    if defined_names.contains(&u) {
                        *local_uses2.entry(u).or_insert(0) += 1;
                    }
                }
            }
            for nm in &defined_names {
                let total = parse_v_id(nm)
                    .and_then(|id| total_uses.get(id as usize).copied())
                    .unwrap_or(0);
                if total > local_uses2.get(nm).copied().unwrap_or(0) {
                    ssa_ok = false;
                    break;
                }
            }
            if !ssa_ok {
                continue;
            }
            let new_params: Vec<(String, String)> = blk
                .params
                .iter()
                .map(|(pv, ty)| (val_map[pv].clone(), ty.clone()))
                .collect();
            let hdr = if new_params.is_empty() {
                format!("{new_label}:")
            } else {
                format!(
                    "{new_label}({}){}:",
                    new_params
                        .iter()
                        .map(|(pv, ty)| format!("{pv}: {ty}"))
                        .collect::<Vec<_>>()
                        .join(", "),
                    if blk.cold { " cold" } else { "" }
                )
            };
            let mut new_insts: Vec<ClifInst> = Vec::with_capacity(blk.insts.len());
            for inst in &blk.insts {
                if inst.opcode.is_empty() {
                    if !inst.raw.is_empty() {
                        new_insts.push(ClifInst::parse(&inst.raw));
                    }
                    continue;
                }
                new_insts.push(replace_inst_tokens(inst, Some(&val_map), None));
            }
            let mut new_blk = ClifBlock {
                label: new_label.clone(),
                params: new_params,
                cold: blk.cold,
                header_raw: hdr,
                insts: new_insts,
            };
            // Fold the clone's branch using the proven truth.
            let Some(nti) = new_blk.terminator_idx() else {
                continue;
            };
            let nterm = new_blk.insts[nti].clone();
            if nterm.op_base() != "brif" {
                continue;
            }
            let nedges = term_edges(&nterm);
            if nedges.len() < 2 {
                continue;
            }
            let chosen_edge = if truth { &nedges[0] } else { &nedges[1] };
            let mut fold_raw = format!("jump {}", chosen_edge.target_spec);
            let c = nterm.comment();
            if !c.is_empty() {
                fold_raw.push_str(c);
            }
            new_blk.insts[nti] = ClifInst::parse(&fold_raw);
            let defined_results: HashSet<String> = val_map.values().cloned().collect();
            let dead_removed = sbbv_local_dce(&mut new_blk, &defined_results);
            let pe_src = cfg.edges[pei].src;
            let pe_kind = cfg.edges[pei].kind;
            let fold_to = chosen_edge.dst.clone();
            let bp = cand.bp.clone();
            prov = None;
            if !sbbv_redirect_edge_to_label(fn_, pe_src, &old_label, pe_kind, &new_label) {
                continue;
            }
            fn_.blocks.push(new_blk);
            if fvals.next > 1 {
                fn_.max_v = fn_.max_v.max(fvals.next - 1);
            }
            versions_done += 1;
            any_changed = true;
            applied_this_round = true;
            let pred_label = cfg.labels[pe_src].clone();
            let mut act = RewriteAction::new("sbbv_version")
                .rule("bounded_static_basic_block_versioning")
                .block(&old_label)
                .description(format!(
                    "SBBV-Lite specialized merge {} for pred {} (param {} tnum/range known); cloned as {}, folded check to jump {}",
                    old_label, pred_label, bp, new_label, fold_to
                ))
                .extra("versioned_block", serde_json::json!(new_label))
                .extra("predecessor", serde_json::json!(pred_label))
                .extra("param", serde_json::json!(bp))
                .extra("fold_to", serde_json::json!(fold_to))
                .extra("sbbv_versions", serde_json::json!(1))
                .extra("cloned_instructions", serde_json::json!(codes))
                .extra("dead_instructions_removed", serde_json::json!(dead_removed));
            act.branches_removed = 1;
            act.dead_instructions_removed = dead_removed;
            actions.push(act);
            break;
        }
        if !applied_this_round {
            break;
        }
    }
    any_changed
}

// ---------------------------------------------------------------------------
// Pass N2/N3: empty trampoline threading + single-predecessor superblocks
// ---------------------------------------------------------------------------

fn subst_value_tokens(text: &str, mapping: &HashMap<String, String>) -> String {
    if mapping.is_empty() || !text.contains('v') {
        return text.to_string();
    }
    let mut cur = text.to_string();
    for _ in 0..32 {
        let nxt = replace_value_tokens(&cur, mapping);
        if nxt == cur {
            break;
        }
        cur = nxt;
    }
    cur
}

fn block_term_edges_idx(
    fn_: &ClifFunction,
    bi: usize,
    label_map: &HashMap<&str, usize>,
) -> Vec<(usize, Vec<String>)> {
    let Some(blk) = fn_.blocks.get(bi) else {
        return Vec::new();
    };
    let Some(term) = blk.terminator() else {
        return Vec::new();
    };
    let mut out = Vec::new();
    match term.op_base() {
        "jump" => {
            let (label, args) = parse_block_spec_ref(&term.operands);
            if let Some(&j) = label_map.get(label) {
                out.push((j, args));
            }
        }
        "brif" => {
            if let Some((tspec, fspec)) = brif_target_slices(&term.operands) {
                let (tl, ta) = parse_block_spec_ref(tspec);
                if let Some(&j) = label_map.get(tl) {
                    out.push((j, ta));
                }
                let (fl, fa) = parse_block_spec_ref(fspec);
                if let Some(&j) = label_map.get(fl) {
                    out.push((j, fa));
                }
            }
        }
        "return" | "return_call" | "return_call_indirect" | "trap" | "trapz" => {}
        _ => {
            for spec in scan_block_specs(&term.operands) {
                let (label, args) = parse_block_spec_ref(&spec);
                if let Some(&j) = label_map.get(label) {
                    out.push((j, args));
                }
            }
        }
    }
    out
}

fn block_term_targets_idx(
    fn_: &ClifFunction,
    bi: usize,
    label_map: &HashMap<&str, usize>,
) -> Vec<usize> {
    let Some(blk) = fn_.blocks.get(bi) else {
        return Vec::new();
    };
    let Some(term) = blk.terminator() else {
        return Vec::new();
    };
    let mut out = Vec::with_capacity(2);
    match term.op_base() {
        "jump" => {
            let (label, _) = parse_block_spec_ref(&term.operands);
            if let Some(&j) = label_map.get(label) {
                out.push(j);
            }
        }
        "brif" => {
            if let Some((tl, fl)) = brif_target_labels(term) {
                if let Some(&j) = label_map.get(tl) {
                    out.push(j);
                }
                if let Some(&j) = label_map.get(fl) {
                    out.push(j);
                }
            }
        }
        "return" | "return_call" | "return_call_indirect" | "trap" | "trapz" => {}
        _ => {
            for spec in scan_block_specs(&term.operands) {
                let (label, _) = parse_block_spec_ref(&spec);
                if let Some(&j) = label_map.get(label) {
                    out.push(j);
                }
            }
        }
    }
    out
}

fn remove_one<T: PartialEq>(lst: &mut Vec<T>, item: &T) {
    if let Some(pos) = lst.iter().position(|x| x == item) {
        lst.remove(pos);
    }
}

fn pass_superblock_merge(fn_: &mut ClifFunction) -> (Vec<RewriteAction>, HashSet<String>) {
    let mut actions = Vec::new();
    let mut merged_blocks: HashSet<String> = HashSet::new();
    let n0 = fn_.blocks.len();
    if n0 == 0 {
        return (actions, merged_blocks);
    }
    let labels: Vec<String> = fn_.blocks.iter().map(|b| b.label.clone()).collect();
    let mut label_map: HashMap<&str, usize> = HashMap::with_capacity(n0);
    for (i, l) in labels.iter().enumerate() {
        label_map.insert(l.as_str(), i);
    }
    let entry_idx = label_map.get("block0").copied().unwrap_or(0);
    let mut alive = vec![true; n0];
    let mut out_targets: Vec<Vec<usize>> = vec![Vec::new(); n0];
    let mut preds: Vec<Vec<usize>> = vec![Vec::new(); n0];
    for bi in 0..n0 {
        for dst in block_term_targets_idx(fn_, bi, &label_map) {
            out_targets[bi].push(dst);
            preds[dst].push(bi);
        }
    }
    let max_v = compute_max_v(fn_);
    let mut use_count: Vec<i64> = vec![0; max_v as usize + 1];
    let count_inst_uses = |inst: &ClifInst, delta: i64, uc: &mut Vec<i64>| {
        if !inst.is_alias && inst.opcode.is_empty() {
            return;
        }
        if inst.is_alias {
            if let Some(t) = &inst.alias_target {
                if let Some(id) = parse_v_id(t) {
                    let idx = id as usize;
                    if idx >= uc.len() {
                        uc.resize(idx + 1, 0);
                    }
                    uc[idx] = (uc[idx] + delta).max(0);
                }
            }
            return;
        }
        for_each_value_token(&inst.operands, |tok| {
            if let Some(id) = parse_v_id(tok) {
                let idx = id as usize;
                if idx >= uc.len() {
                    uc.resize(idx + 1, 0);
                }
                uc[idx] = (uc[idx] + delta).max(0);
            }
        });
    };
    for blk in &fn_.blocks {
        for inst in &blk.insts {
            count_inst_uses(inst, 1, &mut use_count);
        }
    }
    let mut trampolines_threaded = 0u64;
    let mut trampoline_edges = 0u64;
    let mut superblock_merges = 0u64;
    // Phase 1: empty trampoline jump-threading.
    let mut work: VecDeque<usize> = (0..n0).collect();
    let mut in_queue = vec![true; n0];
    macro_rules! push_work {
        ($work:expr, $in_queue:expr, $alive:expr, $idx:expr) => {{
            let idx = $idx;
            if $alive[idx] && !$in_queue[idx] {
                $in_queue[idx] = true;
                $work.push_back(idx);
            }
        }};
    }
    while let Some(b_idx) = work.pop_front() {
        in_queue[b_idx] = false;
        if !alive[b_idx] {
            continue;
        }
        if b_idx == entry_idx || labels[b_idx] == "block0" {
            continue;
        }
        let blk_b = &fn_.blocks[b_idx];
        let mut code_count = 0usize;
        for inst in blk_b.code_insts() {
            let _ = inst;
            code_count += 1;
        }
        if code_count != 1 {
            continue;
        }
        let Some(b_term_idx) = blk_b.terminator_idx() else {
            continue;
        };
        let term_b = &blk_b.insts[b_term_idx];
        if term_b.op_base() != "jump" {
            continue;
        }
        let b_edges_all = block_term_edges_idx(fn_, b_idx, &label_map);
        if b_edges_all.len() != 1 {
            continue;
        }
        let (c_idx, b_tgt_args) = b_edges_all.into_iter().next().unwrap();
        if c_idx == b_idx || !alive[c_idx] {
            continue;
        }
        // Defined values may not be used outside B.
        let mut defined: HashSet<u32> = HashSet::new();
        for (pv, _) in &blk_b.params {
            if let Some(id) = parse_v_id(pv) {
                defined.insert(id);
            }
        }
        for inst in &blk_b.insts {
            if inst.is_alias {
                if let Some(r) = inst.results.first() {
                    if let Some(id) = parse_v_id(r) {
                        defined.insert(id);
                    }
                }
            }
        }
        let mut local_uses: HashMap<u32, i64> = HashMap::new();
        for inst in &blk_b.insts {
            if !inst.is_alias && inst.opcode.is_empty() {
                continue;
            }
            if inst.is_alias {
                if let Some(t) = &inst.alias_target {
                    if let Some(id) = parse_v_id(t) {
                        if defined.contains(&id) {
                            *local_uses.entry(id).or_insert(0) += 1;
                        }
                    }
                }
            } else {
                for_each_value_token(&inst.operands, |tok| {
                    if let Some(id) = parse_v_id(tok) {
                        if defined.contains(&id) {
                            *local_uses.entry(id).or_insert(0) += 1;
                        }
                    }
                });
            }
        }
        let mut bad = false;
        for id in &defined {
            let total = use_count.get(*id as usize).copied().unwrap_or(0);
            if total > local_uses.get(id).copied().unwrap_or(0) {
                bad = true;
                break;
            }
        }
        if bad {
            continue;
        }
        // Unique alive predecessors.
        let mut plist: Vec<usize> = Vec::new();
        let mut seen_p: HashSet<usize> = HashSet::new();
        for &p in &preds[b_idx] {
            if alive[p] && seen_p.insert(p) {
                plist.push(p);
            }
        }
        if plist.is_empty() {
            continue;
        }
        for &p in &plist {
            let Some(pblk) = fn_.blocks.get(p) else {
                bad = true;
                break;
            };
            let Some(pterm) = pblk.terminator() else {
                bad = true;
                break;
            };
            if !matches!(pterm.op_base(), "jump" | "brif") {
                bad = true;
                break;
            }
            for e in term_edges(pterm) {
                if label_map.get(e.dst.as_str()) == Some(&b_idx) && e.args.len() != blk_b.params.len() {
                    bad = true;
                    break;
                }
            }
            if bad {
                break;
            }
        }
        if bad {
            continue;
        }
        let c_label = labels[c_idx].clone();
        let alias_raw: Vec<(String, String)> = blk_b
            .insts
            .iter()
            .filter(|i| i.is_alias)
            .filter_map(|i| {
                match (i.results.first().cloned(), i.alias_target.clone()) {
                    (Some(r), Some(t)) => Some((r, t)),
                    _ => None,
                }
            })
            .collect();
        let compute_new_spec = |edge_args: &[String]| -> Option<String> {
            let mut mapping: HashMap<String, String> = HashMap::new();
            for (i, (pv, _ty)) in blk_b.params.iter().enumerate() {
                mapping.insert(pv.clone(), edge_args.get(i)?.trim().to_string());
            }
            for (a_res, a_tgt) in &alias_raw {
                mapping.insert(a_res.clone(), a_tgt.trim().to_string());
            }
            let new_args: Vec<String> = b_tgt_args
                .iter()
                .map(|a| subst_value_tokens(a.trim(), &mapping))
                .collect();
            Some(if new_args.is_empty() {
                c_label.clone()
            } else {
                format!("{c_label}({})", new_args.join(", "))
            })
        };
        struct PlanItem {
            pred: usize,
            new_term: ClifInst,
            old_targets: Vec<usize>,
            redirected: u64,
        }
        let mut planned: Vec<PlanItem> = Vec::new();
        let mut plan_bad = false;
        for &p in &plist {
            let pblk = &fn_.blocks[p];
            let Some(pterm) = pblk.terminator() else {
                plan_bad = true;
                break;
            };
            let op = pterm.op_base();
            let mut redirected = 0u64;
            let new_code = if op == "jump" {
                let spec = pterm.operands.trim().to_string();
                let (lab, args) = parse_block_spec(&spec);
                if lab != labels[b_idx] {
                    plan_bad = true;
                    break;
                }
                if args.len() != blk_b.params.len() {
                    plan_bad = true;
                    break;
                }
                let Some(ns) = compute_new_spec(&args) else {
                    plan_bad = true;
                    break;
                };
                if ns == spec {
                    plan_bad = true;
                    break;
                }
                redirected = 1;
                format!("{} {ns}", pterm.opcode)
            } else {
                let parts = split_top_level(&pterm.operands, ',');
                if parts.len() != 3 {
                    plan_bad = true;
                    break;
                }
                let cond = parts[0].trim().to_string();
                let mut new_specs: Vec<String> = Vec::new();
                for sp in [parts[1].trim(), parts[2].trim()] {
                    let (lab, args) = parse_block_spec(sp);
                    if lab != labels[b_idx] {
                        new_specs.push(sp.to_string());
                        continue;
                    }
                    if args.len() != blk_b.params.len() {
                        plan_bad = true;
                        break;
                    }
                    let Some(ns) = compute_new_spec(&args) else {
                        plan_bad = true;
                        break;
                    };
                    new_specs.push(ns);
                    redirected += 1;
                }
                if plan_bad {
                    break;
                }
                if redirected == 0 {
                    plan_bad = true;
                    break;
                }
                format!(
                    "{} {}, {}, {}",
                    pterm.opcode, cond, new_specs[0], new_specs[1]
                )
            };
            let mut code_with_comment = new_code;
            let c = pterm.comment();
            if !c.is_empty() {
                code_with_comment.push_str(c);
            }
            planned.push(PlanItem {
                pred: p,
                new_term: ClifInst::parse(&code_with_comment),
                old_targets: out_targets[p].clone(),
                redirected,
            });
        }
        if plan_bad {
            continue;
        }
        for item in planned {
            let p = item.pred;
            let ti = fn_.blocks[p].terminator_idx();
            if let Some(ti) = ti {
                let old_term = fn_.blocks[p].insts[ti].clone();
                count_inst_uses(&old_term, -1, &mut use_count);
                fn_.blocks[p].insts[ti] = item.new_term.clone();
                count_inst_uses(&item.new_term, 1, &mut use_count);
            }
            for t in &item.old_targets {
                remove_one(&mut preds[*t], &p);
            }
            let new_targets: Vec<usize> = block_term_targets_idx(fn_, p, &label_map);
            out_targets[p] = new_targets.clone();
            for t in new_targets {
                preds[t].push(p);
            }
            trampoline_edges += item.redirected;
            push_work!(work, in_queue, alive, p);
        }
        for inst in &fn_.blocks[b_idx].insts {
            count_inst_uses(inst, -1, &mut use_count);
        }
        for t in out_targets[b_idx].clone() {
            remove_one(&mut preds[t], &b_idx);
        }
        out_targets[b_idx].clear();
        preds[b_idx].clear();
        alive[b_idx] = false;
        trampolines_threaded += 1;
        push_work!(work, in_queue, alive, c_idx);
    }
    // Phase 2: single-predecessor superblock merging.
    let mut work: VecDeque<usize> = (0..n0).collect();
    let mut in_queue = vec![true; n0];
    while let Some(b_idx) = work.pop_front() {
        in_queue[b_idx] = false;
        if !alive[b_idx] {
            continue;
        }
        if b_idx == entry_idx || labels[b_idx] == "block0" {
            continue;
        }
        if preds[b_idx].len() != 1 {
            continue;
        }
        let a_idx = preds[b_idx][0];
        if a_idx == b_idx || !alive[a_idx] {
            continue;
        }
        let a_term_idx = match fn_.blocks[a_idx].terminator_idx() {
            Some(i) => i,
            None => continue,
        };
        if fn_.blocks[a_idx].insts[a_term_idx].op_base() != "jump" {
            continue;
        }
        let a_edges = block_term_edges_idx(fn_, a_idx, &label_map);
        if a_edges.len() != 1 || a_edges[0].0 != b_idx {
            continue;
        }
        let aargs = a_edges.into_iter().next().unwrap().1;
        if aargs.len() != fn_.blocks[b_idx].params.len() {
            continue;
        }
        if aargs.iter().any(|a| !is_value_token_full(a)) {
            continue;
        }
        if fn_.blocks[b_idx].terminator().is_none() {
            continue;
        }
        // Inline B into A with param aliases.
        let b_insts = std::mem::take(&mut fn_.blocks[b_idx].insts);
        let b_params = fn_.blocks[b_idx].params.clone();
        let trailing = if a_term_idx + 1 < fn_.blocks[a_idx].insts.len() {
            fn_.blocks[a_idx].insts.split_off(a_term_idx + 1)
        } else {
            Vec::new()
        };
        fn_.blocks[a_idx].insts.truncate(a_term_idx);
        for ((pv, _ty), arg) in b_params.iter().zip(aargs.iter()) {
            fn_.blocks[a_idx]
                .insts
                .push(ClifInst::parse(&format!("{pv} -> {}", arg.trim())));
        }
        fn_.blocks[a_idx].insts.extend(b_insts);
        fn_.blocks[a_idx].insts.extend(trailing);
        let b_targets = out_targets[b_idx].clone();
        remove_one(&mut preds[b_idx], &a_idx);
        for t in &b_targets {
            let lst = &mut preds[*t];
            if let Some(pos) = lst.iter().position(|x| *x == b_idx) {
                lst[pos] = a_idx;
            }
        }
        let new_targets: Vec<usize> = block_term_targets_idx(fn_, a_idx, &label_map);
        if b_targets.is_empty() && !new_targets.is_empty() {
            for t in &new_targets {
                preds[*t].push(a_idx);
            }
        }
        out_targets[a_idx] = new_targets.clone();
        out_targets[b_idx].clear();
        preds[b_idx].clear();
        alive[b_idx] = false;
        superblock_merges += 1;
        merged_blocks.insert(labels[a_idx].clone());
        push_work!(work, in_queue, alive, a_idx);
        for t in new_targets {
            push_work!(work, in_queue, alive, t);
        }
    }
    if superblock_merges == 0 && trampolines_threaded == 0 {
        return (actions, merged_blocks);
    }
    let old_blocks = std::mem::take(&mut fn_.blocks);
    fn_.blocks = old_blocks
        .into_iter()
        .enumerate()
        .filter(|(i, _)| alive[*i])
        .map(|(_, b)| b)
        .collect();
    let mut act = RewriteAction::new("superblock_merge")
        .rule("trampoline_threading_and_single_pred_superblock_merge")
        .description(format!(
            "threaded {} empty trampoline block(s) ({} edge(s)) and inlined {} single-predecessor superblock(s)",
            trampolines_threaded, trampoline_edges, superblock_merges
        ));
    act.superblock_merges = superblock_merges;
    act.trampolines_threaded = trampolines_threaded;
    act.blocks_removed = superblock_merges + trampolines_threaded;
    act = act.extra(
        "trampoline_edges_redirected",
        serde_json::json!(trampoline_edges),
    );
    actions.push(act);
    (actions, merged_blocks)
}

// ---------------------------------------------------------------------------
// Pass H: unreachable block + dead pure instruction pruning
// ---------------------------------------------------------------------------

fn pass_prune_unreachable_blocks(fn_: &mut ClifFunction) -> Vec<RewriteAction> {
    let mut actions = Vec::new();
    if fn_.blocks.is_empty() {
        return actions;
    }
    let mut label_to_idx: HashMap<&str, usize> = HashMap::with_capacity(fn_.blocks.len());
    for (i, b) in fn_.blocks.iter().enumerate() {
        label_to_idx.insert(b.label.as_str(), i);
    }
    let entry_label = if label_to_idx.contains_key("block0") {
        "block0".to_string()
    } else {
        fn_.blocks[0].label.clone()
    };
    let entry_idx = label_to_idx.get(entry_label.as_str()).copied().unwrap_or(0);
    let mut reachable = vec![false; fn_.blocks.len()];
    let mut stack = vec![entry_idx];
    reachable[entry_idx] = true;
    while let Some(bi) = stack.pop() {
        let Some(term) = fn_.blocks[bi].terminator() else {
            continue;
        };
        let mut visit_target = |label: &str| {
            if let Some(&j) = label_to_idx.get(label) {
                if !reachable[j] {
                    reachable[j] = true;
                    stack.push(j);
                }
            }
        };
        match term.op_base() {
            "jump" => {
                let (lab, _) = parse_block_spec_ref(&term.operands);
                visit_target(lab);
            }
            "brif" => {
                if let Some((tl, fl)) = brif_target_labels(term) {
                    visit_target(tl);
                    visit_target(fl);
                }
            }
            "return" | "return_call" | "return_call_indirect" | "trap" | "trapz" => {}
            _ => {
                for spec in scan_block_specs(&term.operands) {
                    let (lab, _) = parse_block_spec_ref(&spec);
                    visit_target(lab);
                }
            }
        }
    }
    let dead_count = reachable.iter().filter(|r| !**r).count();
    if dead_count == 0 {
        return actions;
    }
    let mut cold_removed = 0u64;
    let mut dead_branches = 0u64;
    let mut dead_loads = 0u64;
    for (i, b) in fn_.blocks.iter().enumerate() {
        if reachable[i] {
            continue;
        }
        if b.cold {
            cold_removed += 1;
        }
        for inst in b.code_insts() {
            let opb = inst.op_base();
            if opb == "brif" {
                dead_branches += 1;
            } else if opb.starts_with("load") || opb.starts_with("uload") {
                dead_loads += 1;
            }
        }
        let _ = i;
    }
    let old_blocks = std::mem::take(&mut fn_.blocks);
    fn_.blocks = old_blocks
        .into_iter()
        .enumerate()
        .filter(|(i, _)| reachable[*i])
        .map(|(_, b)| b)
        .collect();
    // dead_count as computed above can include stale indexing; recount via removed blocks count
    let dead_removed = dead_count as u64;
    let mut act = RewriteAction::new("dead_block_prune")
        .rule("dead_unreachable_block_pruning")
        .description(format!(
            "pruned {} unreachable block(s) ({} cold) from {} CFG",
            dead_removed, cold_removed, entry_label
        ));
    act.blocks_removed = dead_removed;
    act.cold_blocks_removed = cold_removed;
    act.branches_removed = dead_branches;
    act.loads_removed = dead_loads;
    act = act.extra("dead_cold_blocks_removed", serde_json::json!(cold_removed));
    act = act.extra(
        "dead_blocks_removed",
        serde_json::json!(dead_removed - cold_removed),
    );
    actions.push(act);
    actions
}

fn pass_dead_instruction_prune(fn_: &mut ClifFunction) -> Vec<RewriteAction> {
    let mut actions = Vec::new();
    if fn_.blocks.is_empty() {
        return actions;
    }
    let max_v = compute_max_v(fn_);
    let mut use_count: Vec<i64> = vec![0; max_v as usize + 1];
    let mut producer: Vec<Option<(usize, usize)>> = vec![None; max_v as usize + 1];
    for (bi, blk) in fn_.blocks.iter().enumerate() {
        for (ii, inst) in blk.insts.iter().enumerate() {
            if inst.opcode.is_empty() {
                continue;
            }
            if inst.is_alias {
                if let Some(t) = &inst.alias_target {
                    if let Some(id) = parse_v_id(t) {
                        if (id as usize) <= max_v as usize {
                            use_count[id as usize] += 1;
                        }
                    }
                }
                continue;
            }
            for_each_value_token(&inst.operands, |tok| {
                if let Some(id) = parse_v_id(tok) {
                    if (id as usize) <= max_v as usize {
                        use_count[id as usize] += 1;
                    }
                }
            });
            for r in &inst.results {
                if let Some(id) = parse_v_id(r) {
                    if (id as usize) <= max_v as usize {
                        producer[id as usize] = Some((bi, ii));
                    }
                }
            }
        }
    }
    let results_all_zero = |inst: &ClifInst, uc: &Vec<i64>| -> bool {
        inst.results.iter().all(|r| {
            parse_v_id(r)
                .map(|id| uc.get(id as usize).copied().unwrap_or(0) == 0)
                .unwrap_or(true)
        })
    };
    let mut queue: VecDeque<(usize, usize)> = VecDeque::new();
    let mut in_queue_flags: Vec<Vec<bool>> = fn_
        .blocks
        .iter()
        .map(|b| vec![false; b.insts.len()])
        .collect();
    let mut removed_flags: Vec<Vec<bool>> = fn_
        .blocks
        .iter()
        .map(|b| vec![false; b.insts.len()])
        .collect();
    let mut changed_blocks: Vec<bool> = vec![false; fn_.blocks.len()];
    for (bi, blk) in fn_.blocks.iter().enumerate() {
        for (ii, inst) in blk.insts.iter().enumerate() {
            if inst.is_alias || inst.opcode.is_empty() || inst.results.is_empty() {
                continue;
            }
            if !is_pure_instance(inst) {
                continue;
            }
            if results_all_zero(inst, &use_count) {
                in_queue_flags[bi][ii] = true;
                queue.push_back((bi, ii));
            }
        }
    }
    let mut removed_count: u64 = 0;
    while let Some((bi, ii)) = queue.pop_front() {
        in_queue_flags[bi][ii] = false;
        if removed_flags[bi][ii] {
            continue;
        }
        {
            let inst = &fn_.blocks[bi].insts[ii];
            if inst.is_alias || inst.opcode.is_empty() || inst.results.is_empty() {
                continue;
            }
            if !is_pure_instance(inst) || !results_all_zero(inst, &use_count) {
                continue;
            }
            removed_flags[bi][ii] = true;
            changed_blocks[bi] = true;
            removed_count += 1;
            for_each_value_token(&inst.operands, |tok| {
                let Some(id) = parse_v_id(tok) else {
                    return;
                };
                let idx = id as usize;
                let cur = use_count.get(idx).copied().unwrap_or(0);
                if cur <= 0 {
                    return;
                }
                let newc = cur - 1;
                if newc > 0 {
                    use_count[idx] = newc;
                    return;
                }
                use_count[idx] = 0;
                let Some((pbi, pii)) = producer.get(idx).copied().flatten() else {
                    return;
                };
                if removed_flags[pbi][pii] || in_queue_flags[pbi][pii] {
                    return;
                }
                let pinst = &fn_.blocks[pbi].insts[pii];
                if pinst.is_alias || pinst.opcode.is_empty() || pinst.results.is_empty() {
                    return;
                }
                if !is_pure_instance(pinst) {
                    return;
                }
                if results_all_zero(pinst, &use_count) {
                    in_queue_flags[pbi][pii] = true;
                    queue.push_back((pbi, pii));
                }
            });
        }
    }
    if removed_count == 0 {
        return actions;
    }
    for (bi, blk) in fn_.blocks.iter_mut().enumerate() {
        if !changed_blocks[bi] || blk.insts.is_empty() {
            continue;
        }
        let old = std::mem::take(&mut blk.insts);
        let flags = &removed_flags[bi];
        blk.insts = old
            .into_iter()
            .enumerate()
            .filter(|(ii, _)| !flags[*ii])
            .map(|(_, inst)| inst)
            .collect();
    }
    let mut act = RewriteAction::new("dead_instruction_prune")
        .rule("dead_pure_instruction_pruning")
        .description(format!(
            "removed {} dead pure instruction(s)",
            removed_count
        ));
    act.dead_instructions_removed = removed_count;
    actions.push(act);
    actions
}

// ---------------------------------------------------------------------------
// Rewrite pipeline driver
// ---------------------------------------------------------------------------

pub fn rewrite_clif_function(clif_ir: &str, config: &ClifOptConfig) -> ClifRewriteOutcome {
    let orig_text = clif_ir.trim_matches('\n').to_string();
    if config.max_passes == 0 || config.all_disabled() {
        return ClifRewriteOutcome {
            clif_ir: orig_text,
            ..Default::default()
        };
    }
    // Generous safety valve only for pathological inputs (> 64 MiB of CLIF text):
    // all real Milo functions (including multi-MB hot loops) are fully rewritten.
    if orig_text.len() > 64 * 1024 * 1024 {
        return ClifRewriteOutcome {
            clif_ir: orig_text,
            ..Default::default()
        };
    }
    let Ok(mut fn_) = ClifFunction::parse(&orig_text) else {
        return ClifRewriteOutcome {
            clif_ir: orig_text,
            ..Default::default()
        };
    };
    let mut actions: Vec<RewriteAction> = Vec::new();
    let mut witnesses: Vec<RewriteWitness> = Vec::new();
    let max_passes = config.max_passes;
    let mut facts_cache: Option<ValueFacts> = None;
    let mut cfg_cache: Option<Cfg> = None;
    let mut checks_cache: Option<Vec<CheckInfo>> = None;
    let mut alias_cache: Option<AliasResolver> = None;
    // Full v5 parity on ALL functions: every pass is O(N)/O(N log N) and runs
    // on every function (including multi-MB hot loops).
    let full_dataflow_budget = true;
    let structural_budget = true;

    if config.dead_prune && max_passes > 0 {
        let acts = pass_prune_unreachable_blocks(&mut fn_);
        if !acts.is_empty() {
            facts_cache = None;
            cfg_cache = None;
            actions.extend(acts);
        }
    }
    if config.select && max_passes > 0 && structural_budget {
        let acts = pass_select_diamonds(&mut fn_);
        if !acts.is_empty() {
            facts_cache = None;
            cfg_cache = None;
            actions.extend(acts);
        }
    }
    if config.tag_prop && max_passes > 0 && full_dataflow_budget {
        if facts_cache.is_none() {
            facts_cache = Some(ValueFacts::build(&fn_));
        }
        if cfg_cache.is_none() {
            cfg_cache = Some(Cfg::build(&fn_));
        }
        if checks_cache.is_none() {
            checks_cache = Some(extract_checks(&fn_, facts_cache.as_ref().unwrap()));
        }
        let checks = checks_cache.as_ref().unwrap();
        let mut tag_changed = false;
        if checks.len() >= 2 {
            let facts = facts_cache.as_ref().unwrap();
            let cfg = cfg_cache.as_ref().unwrap();
            let acts = pass_dominated_duplicate_checks(&mut fn_, facts, cfg, &checks);
            if !acts.is_empty() {
                tag_changed = true;
                actions.extend(acts);
            }
        }
        if !checks.is_empty()
            && needs_global_tag_propagation(
                &fn_,
                facts_cache.as_ref().unwrap(),
                &checks,
            )
        {
            let facts = facts_cache.as_ref().unwrap();
            let cfg = cfg_cache.as_ref().unwrap();
            let acts = pass_global_tag_propagation(&mut fn_, facts, cfg, &checks);
            if !acts.is_empty() {
                tag_changed = true;
                actions.extend(acts);
            }
            if tag_changed {
                cfg_cache = None;
                for _ in 1..max_passes {
                    if cfg_cache.is_none() {
                        cfg_cache = Some(Cfg::build(&fn_));
                    }
                    let facts = facts_cache.as_ref().unwrap();
                    let cfg = cfg_cache.as_ref().unwrap();
                    let more_checks = extract_checks(&fn_, facts);
                    if more_checks.is_empty() {
                        break;
                    }
                    let more = pass_global_tag_propagation(&mut fn_, facts, cfg, &more_checks);
                    if more.is_empty() {
                        break;
                    }
                    actions.extend(more);
                    cfg_cache = None;
                }
            }
        } else if tag_changed {
            cfg_cache = None;
        }
        if tag_changed {
            checks_cache = None;
        }
    }
    // Loop-header invariant tag-check hoisting + multi-param loop-tag versioning.
    if config.loop_hoist && max_passes > 0 {
        let loop_iters = std::cmp::max(8, max_passes * 4);
        for _ in 0..loop_iters {
            if facts_cache.is_none() {
                facts_cache = Some(ValueFacts::build(&fn_));
            }
            if checks_cache.is_none() {
                checks_cache = Some({
                    let facts = facts_cache.as_ref().unwrap();
                    extract_checks(&fn_, facts)
                });
            }
            let checks_empty = checks_cache.as_ref().unwrap().is_empty();
            if checks_empty {
                break;
            }
            if cfg_cache.is_none() {
                cfg_cache = Some(Cfg::build(&fn_));
            }
            let mut did = false;
            let hoist_acts = {
                let facts = facts_cache.as_ref().unwrap();
                let cfg = cfg_cache.as_ref().unwrap();
                let checks = checks_cache.as_ref().unwrap();
                pass_loop_tag_hoist(&mut fn_, facts, cfg, checks)
            };
            if !hoist_acts.is_empty() {
                actions.extend(hoist_acts);
                did = true;
            } else {
                let mut ver_acts: Vec<RewriteAction> = Vec::new();
                let changed = {
                    let facts = facts_cache.as_ref().unwrap();
                    let cfg = cfg_cache.as_ref().unwrap();
                    let checks = checks_cache.as_ref().unwrap();
                    pass_loop_tag_versioning(&mut fn_, facts, cfg, checks, &mut ver_acts)
                };
                if changed {
                    actions.extend(ver_acts);
                    did = true;
                }
            }
            if !did {
                break;
            }
            facts_cache = None;
            cfg_cache = None;
            checks_cache = None;
        }
    }
    if config.load_cse && max_passes > 0 && structural_budget {
        let (acts, cfg_changed, aliases) =
            pass_load_cse(&mut fn_, &mut witnesses, None, None);
        if aliases.is_some() {
            alias_cache = aliases;
        }
        if !acts.is_empty() {
            facts_cache = None;
            if cfg_changed {
                cfg_cache = None;
            }
            actions.extend(acts);
        }
    }
    // xblock_load_cse is intentionally disabled by default (ablation: hurts x86-64).
    if config.tnum && max_passes > 0 && full_dataflow_budget {
        if facts_cache.is_none() {
            facts_cache = Some(ValueFacts::build(&fn_));
        }
        if cfg_cache.is_none() {
            cfg_cache = Some(Cfg::build(&fn_));
        }
        let facts = facts_cache.as_ref().unwrap();
        let cfg = cfg_cache.as_ref().unwrap();
        let acts = pass_tnum(&mut fn_, facts, cfg, &mut witnesses);
        if !acts.is_empty() {
            let mask_elim = acts.iter().any(|a| a.tnum_mask_elim > 0);
            cfg_cache = None;
            if mask_elim {
                facts_cache = None;
            }
            actions.extend(acts);
        }
    }
    let has_divrem = |fn_: &ClifFunction| -> bool {
        fn_.blocks.iter().any(|b| {
            b.code_insts()
                .any(|i| matches!(i.op_base(), "sdiv" | "srem"))
        })
    };
    if config.pow2 && !config.signed_pow2 && max_passes > 0 && full_dataflow_budget && has_divrem(&fn_) {
        if facts_cache.is_none() {
            facts_cache = Some(ValueFacts::build(&fn_));
        }
        if cfg_cache.is_none() {
            cfg_cache = Some(Cfg::build(&fn_));
        }
        let acts = {
            let facts = facts_cache.as_ref().unwrap();
            let cfg = cfg_cache.as_ref().unwrap();
            pass_pow2_nonneg(&mut fn_, facts, cfg, config.tnum, &mut witnesses)
        };
        if !acts.is_empty() {
            facts_cache = None;
            actions.extend(acts);
        }
    }
    if config.signed_pow2 && max_passes > 0 && full_dataflow_budget && has_divrem(&fn_) {
        if facts_cache.is_none() {
            facts_cache = Some(ValueFacts::build(&fn_));
        }
        if cfg_cache.is_none() {
            cfg_cache = Some(Cfg::build(&fn_));
        }
        let acts = {
            let facts = facts_cache.as_ref().unwrap();
            let cfg = cfg_cache.as_ref().unwrap();
            pass_signed_pow2(&mut fn_, facts, cfg, config.tnum, &mut witnesses)
        };
        if !acts.is_empty() {
            facts_cache = None;
            actions.extend(acts);
        }
    }
    if config.ovf_elim && max_passes > 0 && full_dataflow_budget {
        let has_overflow = fn_
            .blocks
            .iter()
            .any(|b| b.code_insts().any(|i| i.opcode.contains("overflow")));
        if has_overflow {
            if facts_cache.is_none() {
                facts_cache = Some(ValueFacts::build(&fn_));
            }
            if cfg_cache.is_none() {
                cfg_cache = Some(Cfg::build(&fn_));
            }
            let acts = {
                let facts = facts_cache.as_ref().unwrap();
                let cfg = cfg_cache.as_ref().unwrap();
                pass_overflow_elim(&mut fn_, facts, cfg, config.tnum, &mut witnesses)
            };
            if !acts.is_empty() {
                let branch_folded = acts
                    .iter()
                    .any(|a| a.kind == "overflow_branch_fold");
                facts_cache = None;
                if branch_folded {
                    cfg_cache = None;
                }
                actions.extend(acts);
            }
        }
    }
    if config.sbbv && max_passes > 0 {
        let mut sb_acts: Vec<RewriteAction> = Vec::new();
        let cached_f = facts_cache.as_ref();
        let cached_c = cfg_cache.as_ref();
        if pass_sbbv(&mut fn_, &mut sb_acts, cached_f, cached_c) {
            actions.extend(sb_acts);
            facts_cache = None;
            cfg_cache = None;
        }
    }
    if config.superblock && max_passes > 0 && structural_budget {
        let (sb_actions, merged_blocks) = pass_superblock_merge(&mut fn_);
        if !sb_actions.is_empty() {
            facts_cache = None;
            cfg_cache = None;
            actions.extend(sb_actions);
            if config.load_cse && !merged_blocks.is_empty() {
                if let Some(am) = alias_cache.as_mut() {
                    am.add_pairs_from_blocks(&fn_, &merged_blocks);
                }
                let (merge_load_acts, _, _) = pass_load_cse(
                    &mut fn_,
                    &mut witnesses,
                    Some(&merged_blocks),
                    alias_cache.as_ref(),
                );
                if !merge_load_acts.is_empty() {
                    actions.extend(merge_load_acts);
                }
            }
        }
    }
    if config.peephole && max_passes > 0 && structural_budget {
        if facts_cache.is_none() {
            facts_cache = Some(ValueFacts::build(&fn_));
        }
        let acts = {
            let facts = facts_cache.as_ref().unwrap();
            pass_peepholes(&mut fn_, facts, &mut witnesses)
        };
        if !acts.is_empty() {
            facts_cache = None;
            actions.extend(acts);
        }
    }
    if config.dead_prune && max_passes > 0 {
        actions.extend(pass_prune_unreachable_blocks(&mut fn_));
        if structural_budget {
            actions.extend(pass_dead_instruction_prune(&mut fn_));
        }
    }
    let _ = (&facts_cache, &cfg_cache);
    let branches_removed: u64 = actions.iter().map(|a| a.branches_removed).sum();
    let loads_removed: u64 = actions.iter().map(|a| a.loads_removed).sum();
    let clif_ir = if actions.is_empty() {
        orig_text
    } else {
        fn_.to_clif_ir()
    };
    ClifRewriteOutcome {
        clif_ir,
        rewrites_applied: actions,
        branches_removed,
        loads_removed,
        witnesses,
    }
}

pub fn rewrite_clif_text(clif_ir: &str, config: &ClifOptConfig) -> String {
    rewrite_clif_function(clif_ir, config).clif_ir
}

// ---------------------------------------------------------------------------
// Optional in-process Cranelift 0.139 validation & x86-64 code_bytes oracle
// ---------------------------------------------------------------------------

pub fn validate_clif_cranelift(clif_ir: &str) -> Result<(), String> {
    let funcs = cranelift_reader::parse_functions(clif_ir)
        .map_err(|e| format!("cranelift-reader parse error: {e}"))?;
    if funcs.is_empty() {
        return Err("cranelift-reader parsed zero functions".to_string());
    }
    Ok(())
}

pub fn compile_clif_x86_64_code_bytes(clif_ir: &str) -> Result<usize, String> {
    use cranelift_codegen::control::ControlPlane;
    use cranelift_codegen::settings::{self, Configurable};
    let funcs = cranelift_reader::parse_functions(clif_ir)
        .map_err(|e| format!("cranelift-reader parse error: {e}"))?;
    let func = funcs
        .into_iter()
        .next()
        .ok_or_else(|| "cranelift-reader parsed zero functions".to_string())?;
    let mut flag_builder = settings::builder();
    flag_builder
        .set("opt_level", "speed")
        .map_err(|e| format!("opt_level: {e}"))?;
    let isa = cranelift_native::builder()
        .map_err(|e| format!("host isa builder: {e}"))?
        .finish(settings::Flags::new(flag_builder))
        .map_err(|e| format!("host isa finish: {e}"))?;
    let mut ctx = cranelift_codegen::Context::for_function(func);
    let compiled = ctx
        .compile(isa.as_ref(), &mut ControlPlane::default())
        .map_err(|e| format!("cranelift compile: {e:?}"))?;
    Ok(compiled.code_buffer().len())
}

// ---------------------------------------------------------------------------
// JSONL batch driver (rayon parallel over records)
// ---------------------------------------------------------------------------

pub fn build_rewrite_record(
    rec: &ClifInputRecord,
    config: &ClifOptConfig,
) -> (ClifRewriteRecord, ClifRewriteOutcome) {
    let outcome = rewrite_clif_function(&rec.clif_ir, config);
    let hash = if rec.clif_hash.is_empty() {
        let h = crate::clif_certs::sha256_hex(rec.clif_ir.trim_matches('\n').as_bytes());
        h[..16].to_string()
    } else {
        rec.clif_hash.clone()
    };
    let out = ClifRewriteRecord {
        fn_id: rec.fn_id.clone(),
        name: rec.name.clone(),
        clif_hash: hash,
        clif_ir: outcome.clif_ir.clone(),
        rewrites_applied: outcome.rewrites_applied.clone(),
        branches_removed: outcome.branches_removed,
        loads_removed: outcome.loads_removed,
    };
    (out, outcome)
}

fn merge_stats(into: &mut ClifRewriteStats, from: ClifRewriteStats) {
    into.records += from.records;
    into.functions_rewritten += from.functions_rewritten;
    into.branches_removed += from.branches_removed;
    into.loads_removed += from.loads_removed;
    into.rewrites_total += from.rewrites_total;
    for (k, v) in from.kind_counts {
        *into.kind_counts.entry(k).or_insert(0) += v;
    }
    into.tag_checks_removed += from.tag_checks_removed;
    into.overflow_checks_eliminated += from.overflow_checks_eliminated;
    into.pow2_div_rem += from.pow2_div_rem;
    into.signed_pow2_div_rem += from.signed_pow2_div_rem;
    into.superblock_merges += from.superblock_merges;
    into.trampolines_threaded += from.trampolines_threaded;
    into.peepholes += from.peepholes;
    into.tnum_folds += from.tnum_folds;
    into.tnum_mask_elim += from.tnum_mask_elim;
    into.dead_instructions_removed += from.dead_instructions_removed;
    into.cold_blocks_removed += from.cold_blocks_removed;
    into.blocks_removed += from.blocks_removed;
    into.cert_witnesses_total += from.cert_witnesses_total;
    into.cert_witnesses_verified += from.cert_witnesses_verified;
}

fn process_record_line(
    line: &[u8],
    default_config: &ClifOptConfig,
    per_fn_overrides: Option<&HashMap<String, ClifOptConfig>>,
    registry: Option<&crate::clif_certs::CertificateRegistry>,
) -> Result<(String, ClifRewriteStats), String> {
    let rec: ClifInputRecord =
        serde_json::from_slice(line).map_err(|e| format!("invalid JSONL record: {e}"))?;
    let resolved_cfg: Option<&ClifOptConfig> = per_fn_overrides
        .and_then(|m| m.get(&rec.clif_hash).or_else(|| m.get(&rec.name)));
    let config = resolved_cfg.unwrap_or(default_config);
    let outcome = if config.all_disabled() || config.max_passes == 0 {
        // Zero-edit short-circuit: preserve `clif_ir` byte-identically.
        ClifRewriteOutcome {
            clif_ir: rec.clif_ir.clone(),
            ..Default::default()
        }
    } else {
        rewrite_clif_function(&rec.clif_ir, config)
    };
    let ClifRewriteOutcome {
        clif_ir: new_ir,
        rewrites_applied: actions,
        branches_removed,
        loads_removed,
        witnesses,
    } = outcome;
    if let Some(reg) = registry {
        for w in &witnesses {
            if !crate::clif_certs::verify_rewrite_certificate(reg, w) {
                return Err(format!(
                    "certificate verification failed for {} in {} (template {})",
                    rec.name, rec.clif_hash, w.template
                ));
            }
        }
    }
    let mut frag = ClifRewriteStats::default();
    frag.records = 1;
    if !actions.is_empty() {
        frag.functions_rewritten = 1;
    }
    for a in &actions {
        frag.add_action(a);
    }
    if registry.is_some() {
        frag.cert_witnesses_total = witnesses.len() as u64;
        frag.cert_witnesses_verified = witnesses.len() as u64;
    }
    let hash = if rec.clif_hash.is_empty() {
        let h = crate::clif_certs::sha256_hex(rec.clif_ir.trim_matches('\n').as_bytes());
        h[..16].to_string()
    } else {
        rec.clif_hash.clone()
    };
    let out = ClifRewriteRecord {
        fn_id: rec.fn_id,
        name: rec.name,
        clif_hash: hash,
        clif_ir: new_ir,
        rewrites_applied: actions,
        branches_removed,
        loads_removed,
    };
    let serialized =
        serde_json::to_string(&out).map_err(|e| format!("JSON encode error: {e}"))?;
    Ok((serialized, frag))
}

fn process_jsonl_all(
    line_slices: &[&[u8]],
    writer: &mut BufWriter<std::fs::File>,
    config: &ClifOptConfig,
    per_fn_overrides: Option<&HashMap<String, ClifOptConfig>>,
    registry: Option<&crate::clif_certs::CertificateRegistry>,
    nthreads: usize,
) -> Result<(ClifRewriteStats, u64), String> {
    // Process largest records first, but hand records to workers one at a time
    // through a shared atomic cursor: a single huge function can never pin one
    // worker while the others idle, and output stays in input order.
    let mut order: Vec<usize> = (0..line_slices.len()).collect();
    order.sort_unstable_by(|&a, &b| line_slices[b].len().cmp(&line_slices[a].len()));
    let mut items: Vec<(usize, Result<(String, ClifRewriteStats), String>)> =
        Vec::with_capacity(order.len());
    let nworkers = nthreads.max(1);
    if nworkers <= 1 || order.len() <= 1 {
        for &i in &order {
            items.push((
                i,
                process_record_line(line_slices[i], config, per_fn_overrides, registry),
            ));
        }
    } else {
        let next = std::sync::atomic::AtomicUsize::new(0);
        let per_thread: Vec<Vec<(usize, Result<(String, ClifRewriteStats), String>)>> =
            std::thread::scope(|scope| {
                let mut handles = Vec::with_capacity(nworkers);
                for _ in 0..nworkers {
                    let order_ref = &order;
                    let next_ref = &next;
                    handles.push(scope.spawn(move || {
                        let mut local = Vec::new();
                        loop {
                            let pos = next_ref
                                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                            if pos >= order_ref.len() {
                                break;
                            }
                            let i = order_ref[pos];
                            local.push((
                                i,
                                process_record_line(
                                    line_slices[i],
                                    config,
                                    per_fn_overrides,
                                    registry,
                                ),
                            ));
                        }
                        local
                    }));
                }
                handles
                    .into_iter()
                    .map(|h| h.join().unwrap_or_else(|_| panic!("clif-opt worker panicked")))
                    .collect()
            });
        for local in per_thread {
            items.extend(local);
        }
    }
    items.sort_unstable_by_key(|(i, _)| *i);
    let mut stats = ClifRewriteStats::default();
    let mut output_bytes: u64 = 0;
    for (_, res) in items {
        let (serialized, frag) = res?;
        writer
            .write_all(serialized.as_bytes())
            .map_err(|e| format!("write error: {e}"))?;
        writer
            .write_all(b"\n")
            .map_err(|e| format!("write error: {e}"))?;
        output_bytes += serialized.len() as u64 + 1;
        merge_stats(&mut stats, frag);
    }
    Ok((stats, output_bytes))
}

pub fn rewrite_clif_jsonl(
    input_path: &Path,
    output_path: &Path,
    config: &ClifOptConfig,
    threads: Option<usize>,
    registry: Option<&crate::clif_certs::CertificateRegistry>,
) -> Result<ClifRewriteStats, String> {
    rewrite_clif_jsonl_with_overrides(
        input_path,
        output_path,
        config,
        None,
        threads,
        registry,
    )
}

pub fn rewrite_clif_jsonl_with_overrides(
    input_path: &Path,
    output_path: &Path,
    default_config: &ClifOptConfig,
    per_fn_overrides: Option<&HashMap<String, ClifOptConfig>>,
    threads: Option<usize>,
    registry: Option<&crate::clif_certs::CertificateRegistry>,
) -> Result<ClifRewriteStats, String> {
    let t0 = Instant::now();
    let input = std::fs::read(input_path)
        .map_err(|e| format!("read {}: {e}", input_path.display()))?;
    let input_bytes = input.len() as u64;
    let line_slices: Vec<&[u8]> = input
        .split(|&b| b == b'\n')
        .filter(|l| !l.iter().all(|b| b.is_ascii_whitespace()))
        .collect();
    if let Some(parent) = output_path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent).map_err(|e| format!("mkdir: {e}"))?;
        }
    }
    let out_file = std::fs::File::create(output_path)
        .map_err(|e| format!("create {}: {e}", output_path.display()))?;
    let mut writer = BufWriter::with_capacity(1 << 20, out_file);
    let nthreads = threads.unwrap_or_else(|| {
        std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
    });
    let (mut stats, output_bytes) = process_jsonl_all(
        &line_slices,
        &mut writer,
        default_config,
        per_fn_overrides,
        registry,
        nthreads,
    )?;
    writer.flush().map_err(|e| format!("flush error: {e}"))?;
    stats.elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    stats.input_bytes = input_bytes;
    stats.output_bytes = output_bytes;
    Ok(stats)
}
