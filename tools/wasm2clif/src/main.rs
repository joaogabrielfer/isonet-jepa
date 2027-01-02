//! wasm2clif — compile WebAssembly functions into authentic Cranelift 0.139 CLIF.
//!
//! Pipeline:
//!   1. `cranelift-wasm` decodes and translates each defined Wasm function into
//!      Cranelift IR using a minimal x86-64 `DummyEnvironment` (i64 pointers).
//!   2. The 0.111-era CLIF text is mechanically upgraded to 0.139 syntax
//!      (removed immediate opcodes, global_value materialization, removed
//!      memflags/trap codes).
//!   3. `cranelift-reader` 0.139 parses the function into a real 0.139
//!      `ir::Function`; rendering it with `Display` produces authentic 0.139
//!      CLIF. Optionally compile on the host x86-64 ISA with
//!      `opt_level=speed` to record exact `code_bytes`.
//!
//! Usage:
//!   wasm2clif --out <out.jsonl> --domain <domain_tag> [--opt-level <tag>]
//!             [--compile-x86] <file1.wasm> [file2.wasm ...]


use std::collections::HashMap;
use std::env;
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use cranelift_codegen::isa::TargetIsa;
use cranelift_codegen::settings::{self, Configurable};
use cranelift_codegen::Context;
use cranelift_codegen_111::isa::{
    CallConv as CallConv111, TargetFrontendConfig as TFC111,
};
use cranelift_reader::parse_functions;
use cranelift_wasm::{translate_module, FuncIndex};
use rayon::prelude::*;
use serde::Serialize;
use sha2::{Digest, Sha256};
use target_lexicon_111::PointerWidth;

// ---------------------------------------------------------------------------
// Record schema
// ---------------------------------------------------------------------------

#[derive(Debug, Serialize)]
struct Record {
    name: String,
    clif_ir: String,
    clif_hash: String,
    source_domain: String,
    opt_level: String,
    code_bytes: Option<usize>,
    num_insts: usize,
    num_blocks: usize,
}

// ---------------------------------------------------------------------------
// Small string helpers (no regex dependency)
// ---------------------------------------------------------------------------

fn is_value_name(s: &str) -> bool {
    let mut chars = s.chars();
    match chars.next() {
        Some('v') => {}
        _ => return false,
    }
    let rest: String = chars.collect();
    !rest.is_empty() && rest.chars().all(|c| c.is_ascii_digit())
}

fn parse_digits_prefix(s: &str) -> Option<(u32, &str)> {
    let mut end = 0;
    for (i, c) in s.char_indices() {
        if c.is_ascii_digit() {
            end = i + c.len_utf8();
        } else {
            break;
        }
    }
    if end == 0 {
        return None;
    }
    let n: u32 = s[..end].parse().ok()?;
    Some((n, &s[end..]))
}

fn strip_comment_trim(line: &str) -> String {
    let code = line.split(';').next().unwrap_or("");
    let mut s = code.trim();
    if s.starts_with('@') {
        // Drop the source-location token (`@00c7`); the 0.139 reader does not
        // need source locations for CLIF harvesting.
        if let Some(idx) = s.find(char::is_whitespace) {
            s = s[idx..].trim_start();
        } else {
            return String::new();
        }
    }
    s.to_string()
}

fn split_op(op: &str) -> (&str, Option<&str>) {
    match op.find('.') {
        Some(i) => (&op[..i], Some(&op[i + 1..])),
        None => (op, None),
    }
}

/// Find the first `vNNN` token in `s`, respecting word boundaries.
fn first_value_token(s: &str) -> Option<String> {
    let bytes = s.as_bytes();
    let len = bytes.len();
    let mut i = 0;
    while i < len {
        if bytes[i] == b'v'
            && (i == 0
                || !(bytes[i - 1].is_ascii_alphanumeric() || bytes[i - 1] == b'_'))
            && i + 1 < len
            && bytes[i + 1].is_ascii_digit()
        {
            let mut j = i + 1;
            while j < len && bytes[j].is_ascii_digit() {
                j += 1;
            }
            if j == len || !(bytes[j].is_ascii_alphanumeric() || bytes[j] == b'_') {
                return Some(s[i..j].to_string());
            }
        }
        i += 1;
    }
    None
}

fn max_value_number(s: &str) -> u32 {
    let bytes = s.as_bytes();
    let len = bytes.len();
    let mut i = 0;
    let mut best = 0u32;
    while i + 1 < len {
        if bytes[i] == b'v'
            && (i == 0
                || !(bytes[i - 1].is_ascii_alphanumeric() || bytes[i - 1] == b'_'))
            && bytes[i + 1].is_ascii_digit()
        {
            let mut j = i + 1;
            while j < len && bytes[j].is_ascii_digit() {
                j += 1;
            }
            if j == len || !(bytes[j].is_ascii_alphanumeric() || bytes[j] == b'_') {
                if let Ok(n) = s[i + 1..j].parse::<u32>() {
                    if n > best {
                        best = n;
                    }
                }
            }
            i = j;
        } else {
            i += 1;
        }
    }
    best
}

fn split_once_token(s: &str) -> (&str, &str) {
    let s = s.trim();
    match s.find(char::is_whitespace) {
        Some(i) => (&s[..i], s[i..].trim()),
        None => (s, ""),
    }
}

// ---------------------------------------------------------------------------
// Preamble parsing
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
enum GvKind {
    Vmctx,
    Load {
        ty: String,
        flags: String,
        base: u32,
        off: String,
    },
    IAddImm {
        ty: String,
        base: u32,
        imm: String,
    },
    Other(String),
}

struct PreambleInfo {
    gvs: HashMap<u32, GvKind>,
    sig_ret: HashMap<u32, Option<String>>,
    fn_sig: HashMap<u32, u32>,
}

fn parse_gv_decl(decl: &str) -> GvKind {
    let d = decl.trim();
    if d == "vmctx" || d.starts_with("vmctx ") {
        return GvKind::Vmctx;
    }
    if let Some(rest) = d.strip_prefix("load.") {
        let (ty, after_ty) = split_once_token(rest);
        let tokens: Vec<&str> = after_ty.split_whitespace().collect();
        if let Some(base_tok) = tokens.last() {
            if let Some(pos) = base_tok.find("gv") {
                let digits_part = &base_tok[pos + 2..];
                if let Some((base, off)) = parse_digits_prefix(digits_part) {
                    let flags = tokens[..tokens.len() - 1].join(" ");
                    return GvKind::Load {
                        ty: ty.to_string(),
                        flags,
                        base,
                        off: off.to_string(),
                    };
                }
            }
        }
        return GvKind::Other(d.to_string());
    }
    if let Some(rest) = d.strip_prefix("iadd_imm.") {
        let (ty, after_ty) = split_once_token(rest);
        let after_ty = after_ty.trim_start_matches("gv");
        if let Some((base, after_base)) = parse_digits_prefix(after_ty) {
            let imm = after_base.trim_start_matches(',').trim().to_string();
            return GvKind::IAddImm {
                ty: ty.to_string(),
                base,
                imm,
            };
        }
        return GvKind::Other(d.to_string());
    }
    GvKind::Other(d.to_string())
}

fn parse_sig_returns(decl: &str) -> Option<String> {
    // decl: "(i32, i64 vmctx) -> i32 fast"
    let rp = decl.find(')')?;
    let after = decl[rp + 1..].trim();
    let rest = after.strip_prefix("->")?.trim();
    let ret_part = match rest.rsplit_once(' ') {
        Some((a, _conv)) => a.trim(),
        None => rest,
    };
    let ret = if ret_part.starts_with('(') {
        ret_part
            .trim_matches(|c| c == '(' || c == ')')
            .split(',')
            .next()
            .unwrap_or("")
            .trim()
            .to_string()
    } else {
        ret_part.to_string()
    };
    if ret.is_empty() {
        None
    } else {
        Some(ret)
    }
}

fn parse_single_assignment(code: &str) -> Option<(String, String, String)> {
    let eq = code.find('=')?;
    let left = code[..eq].trim();
    if !is_value_name(left) {
        return None;
    }
    let right = code[eq + 1..].trim();
    if right.is_empty() {
        return None;
    }
    let (op, args) = split_once_token(right);
    Some((left.to_string(), op.to_string(), args.to_string()))
}

fn parse_block_params(
    header: &str,
    types: &mut HashMap<String, String>,
    mut ordered: Option<&mut Vec<String>>,
) {
    let lp = match header.find('(') {
        Some(i) => i,
        None => return,
    };
    let rp = match header[lp + 1..].find(')') {
        Some(i) => lp + 1 + i,
        None => return,
    };
    let inside = &header[lp + 1..rp];
    for part in inside.split(',') {
        let p = part.trim();
        if p.is_empty() {
            continue;
        }
        if let Some((name, ty)) = p.split_once(':') {
            let name = name.trim();
            let ty = ty.trim().split_whitespace().next().unwrap_or("");
            if is_value_name(name) && !ty.is_empty() {
                types.insert(name.to_string(), ty.to_string());
                if let Some(ref mut o) = ordered {
                    o.push(name.to_string());
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Type inference for 0.111 CLIF text (needed to lower immediate opcodes)
// ---------------------------------------------------------------------------

fn infer_type(
    op: &str,
    args: &str,
    types: &HashMap<String, String>,
    pre: &PreambleInfo,
) -> Option<String> {
    let (base, suffix) = split_op(op);
    const SUFFIX_RESULT_OPS: &[&str] = &[
        "iconst",
        "f16const",
        "f32const",
        "f64const",
        "f128const",
        "vconst",
        "trueconst",
        "null",
        "load",
        "sload8",
        "sload16",
        "sload32",
        "uload8",
        "uload16",
        "uload32",
        "uload8x8",
        "uload16x4",
        "uload32x2",
        "sload8x8",
        "sload16x4",
        "sload32x2",
        "atomic_load",
        "uextend",
        "sextend",
        "ireduce",
        "bitcast",
        "fpromote",
        "fdemote",
        "fcvt_from_sint",
        "fcvt_from_uint",
        "fcvt_to_sint",
        "fcvt_to_sint_sat",
        "fcvt_to_uint",
        "fcvt_to_uint_sat",
        "uwiden_low",
        "uwiden_high",
        "swiden_low",
        "swiden_high",
        "snarrow",
        "unarrow",
        "uunarrow",
        "bitrev",
        "bswap",
        "global_value",
    ];
    if SUFFIX_RESULT_OPS.contains(&base) {
        return suffix.map(|s| s.to_string());
    }
    if base == "call_indirect" {
        let a = args.trim_start();
        if let Some(rest) = a.strip_prefix("sig") {
            if let Some((n, _)) = parse_digits_prefix(rest) {
                return pre.sig_ret.get(&n).cloned().flatten();
            }
        }
        return None;
    }
    if base == "call" {
        let a = args.trim_start();
        if let Some(rest) = a.strip_prefix("fn") {
            if let Some((n, _)) = parse_digits_prefix(rest) {
                if let Some(sig) = pre.fn_sig.get(&n) {
                    return pre.sig_ret.get(sig).cloned().flatten();
                }
            }
        }
        return None;
    }
    if base == "icmp" || base == "fcmp" || base == "brif" || base == "br_table" {
        return Some("b1".to_string());
    }
    if base == "select" {
        let parts: Vec<&str> = args.split(',').collect();
        if parts.len() >= 2 {
            if let Some(v) = first_value_token(parts[1]) {
                return types.get(&v).cloned();
            }
        }
        return None;
    }
    if let Some(s) = suffix {
        return Some(s.to_string());
    }
    if let Some(v) = first_value_token(args) {
        return types.get(&v).cloned();
    }
    None
}

// ---------------------------------------------------------------------------
// Global-value expansion + 0.111 -> 0.139 text transformation
// ---------------------------------------------------------------------------

fn sanitize_gv_flags(flags: &str) -> String {
    flags
        .split_whitespace()
        .filter(|t| *t != "table" && *t != "heap")
        .collect::<Vec<_>>()
        .join(" ")
}

fn expand_gv(
    gvid: u32,
    dest: &str,
    pre: &PreambleInfo,
    vmctx_val: Option<&str>,
    nextv: &mut u32,
) -> Vec<String> {
    let decl = match pre.gvs.get(&gvid) {
        Some(d) => d.clone(),
        None => return vec![format!("{} = iconst.i64 0", dest)],
    };
    match decl {
        GvKind::Vmctx => match vmctx_val {
            Some(v) => vec![format!("{} -> {}", dest, v)],
            None => vec![format!("{} = iconst.i64 0", dest)],
        },
        GvKind::Load {
            ty,
            flags,
            base,
            off,
        } => {
            let mut out = Vec::new();
            let base_val = match pre.gvs.get(&base) {
                Some(GvKind::Vmctx) => match vmctx_val {
                    Some(v) => v.to_string(),
                    None => {
                        out.push(format!("{} = iconst.i64 0", dest));
                        return out;
                    }
                },
                Some(_) => {
                    let tmp = format!("v{}", *nextv);
                    *nextv += 1;
                    let mut pre_lines = expand_gv(base, &tmp, pre, vmctx_val, nextv);
                    out.append(&mut pre_lines);
                    tmp
                }
                None => {
                    out.push(format!("{} = iconst.i64 0", dest));
                    return out;
                }
            };
            let flags = sanitize_gv_flags(&flags);
            if flags.is_empty() {
                out.push(format!("{} = load.{} {}{}", dest, ty, base_val, off));
            } else {
                out.push(format!(
                    "{} = load.{} {} {}{}",
                    dest, ty, flags, base_val, off
                ));
            }
            out
        }
        GvKind::IAddImm { ty, base, imm } => {
            let mut out = Vec::new();
            let base_val = match pre.gvs.get(&base) {
                Some(GvKind::Vmctx) => match vmctx_val {
                    Some(v) => v.to_string(),
                    None => {
                        out.push(format!("{} = iconst.i64 0", dest));
                        return out;
                    }
                },
                Some(_) => {
                    let tmp = format!("v{}", *nextv);
                    *nextv += 1;
                    let mut pre_lines = expand_gv(base, &tmp, pre, vmctx_val, nextv);
                    out.append(&mut pre_lines);
                    tmp
                }
                None => {
                    out.push(format!("{} = iconst.i64 0", dest));
                    return out;
                }
            };
            let ctmp = format!("v{}", *nextv);
            *nextv += 1;
            out.push(format!("{} = iconst.{} {}", ctmp, ty, imm));
            out.push(format!("{} = iadd.{} {}, {}", dest, ty, base_val, ctmp));
            out
        }
        GvKind::Other(_) => vec![format!("{} = iconst.i64 0", dest)],
    }
}

fn cleanup_body_line(line: &str) -> String {
    const TRAP_REMAP: &[&str] = &[
        "unreachable",
        "null_reference",
        "null_i31ref",
        "interrupt",
        "table_oob",
        "icall_null",
        "bad_sig",
        "heap_misaligned",
        "user0",
    ];
    let mut toks = Vec::new();
    for tok in line.split_whitespace() {
        if tok == "table" || tok == "heap" {
            continue;
        }
        if TRAP_REMAP.contains(&tok) {
            toks.push("user1".to_string());
        } else {
            toks.push(tok.to_string());
        }
    }
    toks.join(" ")
}

fn transform_clif_111_to_139(text: &str) -> String {
    let lines: Vec<String> = text
        .lines()
        .map(strip_comment_trim)
        .filter(|l| !l.is_empty())
        .collect();
    if lines.is_empty() {
        return String::new();
    }

    // Find first block line; everything before it is function header+preamble.
    let first_block = lines
        .iter()
        .position(|l| l.starts_with("block") && l.contains(':'))
        .unwrap_or(lines.len());

    let header = lines.first().cloned().unwrap_or_default();
    // Parse function parameter list to locate the hidden `vmctx` argument.
    let mut vmctx_idx: Option<usize> = None;
    if let Some(lp) = header.find('(') {
        if let Some(rp) = header[lp + 1..].find(')') {
            let inside = &header[lp + 1..lp + 1 + rp];
            for (idx, part) in inside.split(',').enumerate() {
                if part.split_whitespace().any(|t| t == "vmctx") {
                    vmctx_idx = Some(idx);
                }
            }
        }
    }

    let mut pre = PreambleInfo {
        gvs: HashMap::new(),
        sig_ret: HashMap::new(),
        fn_sig: HashMap::new(),
    };
    for line in &lines[..first_block.min(lines.len())] {
        if line.starts_with("function ") || line == "}" {
            continue;
        }
        if let Some(rest) = line.strip_prefix("gv") {
            if let Some((id, after)) = parse_digits_prefix(rest) {
                let after = after.trim_start();
                if let Some(decl) = after.strip_prefix('=') {
                    pre.gvs.insert(id, parse_gv_decl(decl.trim()));
                }
            }
        } else if let Some(rest) = line.strip_prefix("sig") {
            if let Some((id, after)) = parse_digits_prefix(rest) {
                let after = after.trim_start();
                if let Some(decl) = after.strip_prefix('=') {
                    pre.sig_ret.insert(id, parse_sig_returns(decl.trim()));
                }
            }
        } else if let Some(rest) = line.strip_prefix("fn") {
            if let Some((id, after)) = parse_digits_prefix(rest) {
                let after = after.trim_start();
                if let Some(decl) = after.strip_prefix('=') {
                    let toks: Vec<&str> = decl.split_whitespace().collect();
                    if let Some(last) = toks.last() {
                        if let Some(sig_rest) = last.strip_prefix("sig") {
                            if let Some((sig_id, _)) = parse_digits_prefix(sig_rest) {
                                pre.fn_sig.insert(id, sig_id);
                            }
                        }
                    }
                }
            }
        }
    }

    // First pass over body: collect block params, aliases, instructions.
    let mut types: HashMap<String, String> = HashMap::new();
    let mut block0_params: Vec<String> = Vec::new();
    let mut aliases: Vec<(String, String)> = Vec::new();
    let mut insts: Vec<(String, String, String)> = Vec::new();
    for (idx, line) in lines.iter().enumerate() {
        if idx < first_block {
            continue;
        }
        if line.starts_with("block") && line.contains(':') {
            let is_block0 = line.starts_with("block0");
            if is_block0 {
                parse_block_params(line, &mut types, Some(&mut block0_params));
            } else {
                parse_block_params(line, &mut types, None);
            }
            continue;
        }
        if let Some((lhs, rhs)) = line.split_once("->") {
            let l = lhs.trim();
            let r = rhs.trim();
            if is_value_name(l) && is_value_name(r) {
                aliases.push((l.to_string(), r.to_string()));
                continue;
            }
        }
        if let Some((dest, op, args)) = parse_single_assignment(line) {
            insts.push((dest, op, args));
        }
    }
    let vmctx_val: Option<String> = match vmctx_idx {
        Some(i) if i < block0_params.len() => Some(block0_params[i].clone()),
        Some(_) if !block0_params.is_empty() => block0_params.last().cloned(),
        _ => block0_params.last().cloned(),
    };

    // Iterative alias + instruction type inference.
    for _ in 0..10 {
        let mut changed = false;
        for (a, b) in &aliases {
            if !types.contains_key(a) {
                if let Some(t) = types.get(b).cloned() {
                    types.insert(a.clone(), t);
                    changed = true;
                }
            }
            if !types.contains_key(b) {
                if let Some(t) = types.get(a).cloned() {
                    types.insert(b.clone(), t);
                    changed = true;
                }
            }
        }
        for (dest, op, args) in &insts {
            if types.contains_key(dest) {
                continue;
            }
            if let Some(t) = infer_type(op, args, &types, &pre) {
                types.insert(dest.clone(), t);
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }

    let max_v = lines.iter().map(|l| max_value_number(l)).max().unwrap_or(0);
    let mut nextv = max_v.saturating_add(1);

    let mut out: Vec<String> = Vec::new();
    for (idx, line) in lines.iter().enumerate() {
        if idx < first_block {
            out.push(line.clone());
            continue;
        }
        if line.starts_with("block") || line == "{" || line == "}" || line.starts_with("function ")
        {
            out.push(line.clone());
            continue;
        }
        if line.contains("->") {
            out.push(line.clone());
            continue;
        }
        if let Some((dest, op, args)) = parse_single_assignment(line) {
            let (op_base, suffix) = split_op(&op);
            if op_base == "global_value" {
                let a = args.trim();
                let gvid = if let Some(rest) = a.strip_prefix("gv") {
                    parse_digits_prefix(rest).map(|(n, _)| n).unwrap_or(0)
                } else {
                    0
                };
                let sub = expand_gv(gvid, &dest, &pre, vmctx_val.as_deref(), &mut nextv);
                out.extend(sub);
                continue;
            }
            if op_base == "icmp_imm" {
                let (cc, rest) = split_once_token(&args);
                if let Some((x, imm)) = rest.split_once(',') {
                    let x = x.trim();
                    let imm = imm.trim();
                    let ty = suffix
                        .map(|s| s.to_string())
                        .or_else(|| types.get(x).cloned())
                        .unwrap_or_else(|| "i32".to_string());
                    let tmp = format!("v{}", nextv);
                    nextv += 1;
                    out.push(format!("{} = iconst.{} {}", tmp, ty, imm));
                    out.push(format!(
                        "{} = icmp.{} {} {}, {}",
                        dest, ty, cc, x, tmp
                    ));
                    continue;
                }
            } else if let Some(stripped) = op_base.strip_suffix("_imm") {
                if let Some((x, imm)) = args.split_once(',') {
                    let x = x.trim();
                    let imm = imm.trim();
                    let ty = suffix
                        .map(|s| s.to_string())
                        .or_else(|| types.get(x).cloned())
                        .unwrap_or_else(|| "i32".to_string());
                    let suffix_str = suffix
                        .map(|s| format!(".{}", s))
                        .unwrap_or_default();
                    let tmp = format!("v{}", nextv);
                    nextv += 1;
                    out.push(format!("{} = iconst.{} {}", tmp, ty, imm));
                    out.push(format!(
                        "{} = {}{} {}, {}",
                        dest, stripped, suffix_str, x, tmp
                    ));
                    continue;
                }
            } else if let Some(stripped) =
                op_base.strip_suffix("_not").filter(|b| {
                    *b == "band" || *b == "bor" || *b == "bxor"
                })
            {
                if let Some((x, y)) = args.split_once(',') {
                    let x = x.trim();
                    let y = y.trim();
                    let suffix_str = suffix
                        .map(|s| format!(".{}", s))
                        .unwrap_or_default();
                    let tmp = format!("v{}", nextv);
                    nextv += 1;
                    out.push(format!("{} = bnot{} {}", tmp, suffix_str, y));
                    out.push(format!(
                        "{} = {}{} {}, {}",
                        dest, stripped, suffix_str, x, tmp
                    ));
                    continue;
                }
            }
        }
        out.push(cleanup_body_line(line));
    }
    out.join("\n")
}

// ---------------------------------------------------------------------------
// Translation + 0.139 compilation
// ---------------------------------------------------------------------------

static SKIP_LOG: AtomicUsize = AtomicUsize::new(0);

fn log_skip(msg: impl AsRef<str>) {
    if SKIP_LOG.fetch_add(1, Ordering::Relaxed) < 24 {
        eprintln!("[wasm2clif] skip: {}", msg.as_ref());
    }
}

fn hex16_sha256(text: &str) -> String {
    let mut hasher = Sha256::new();
    hasher.update(text.as_bytes());
    let digest = hasher.finalize();
    let mut out = String::with_capacity(16);
    for b in &digest[..8] {
        out.push_str(&format!("{:02x}", b));
    }
    out
}

fn process_function(
    name: &str,
    text111: &str,
    domain: &str,
    opt_level: &str,
    compile_x86: bool,
    isa: &Arc<dyn TargetIsa>,
) -> Option<Record> {
    let text139_src = transform_clif_111_to_139(text111);
    if text139_src.trim().is_empty() {
        log_skip(format!("{}: empty transform", name));
        return None;
    }
    let mut funcs = match parse_functions(&text139_src) {
        Ok(fs) if !fs.is_empty() => fs,
        Ok(_) => {
            log_skip(format!("{}: no function parsed", name));
            return None;
        }
        Err(e) => {
            log_skip(format!("{}: parse error: {}", name, e));
            return None;
        }
    };
    let func = funcs.remove(0);
    let num_insts = func.dfg.num_insts();
    let num_blocks = func.dfg.num_blocks();
    let clif_ir = format!("{}\n", func.display());
    let clif_hash = hex16_sha256(&clif_ir);

    let code_bytes = if compile_x86 {
        let mut ctx = Context::for_function(func);
        match ctx.compile(
            isa.as_ref(),
            &mut cranelift_codegen::control::ControlPlane::default(),
        ) {
            Ok(cc) => Some(cc.code_buffer().len()),
            Err(_) => None,
        }
    } else {
        None
    };

    Some(Record {
        name: name.to_string(),
        clif_ir,
        clif_hash,
        source_domain: domain.to_string(),
        opt_level: opt_level.to_string(),
        code_bytes,
        num_insts,
        num_blocks,
    })
}

fn process_wasm_file(
    path: &Path,
    domain: &str,
    opt_level: &str,
    compile_x86: bool,
    isa: &Arc<dyn TargetIsa>,
) -> Vec<Record> {
    let data = match fs::read(path) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("[wasm2clif] read error {}: {}", path.display(), e);
            return Vec::new();
        }
    };
    let stem = path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("wasm")
        .to_string();
    let config = TFC111 {
        default_call_conv: CallConv111::Fast,
        pointer_width: PointerWidth::U64,
        page_size_align_log2: 16,
    };
    let mut env = dummy::DummyEnvironment::new(config);
    if let Err(e) = translate_module(&data, &mut env) {
        eprintln!("[wasm2clif] translate error {}: {}", path.display(), e);
        return Vec::new();
    }
    let nimp = env.get_num_func_imports();
    let mut jobs: Vec<(String, String)> = Vec::new();
    for (i, func) in env.info.function_bodies.values().enumerate() {
        let fi = FuncIndex::from_u32((i + nimp) as u32);
        if env.is_failed(fi) {
            log_skip(format!("{}: translation failed for func {}", stem, i + nimp));
            continue;
        }
        let name = env
            .get_func_name(fi)
            .map(|s| s.to_string())
            .or_else(|| {
                env.info
                    .functions
                    .get(fi)
                    .and_then(|e| e.export_names.first().cloned())
            })
            .unwrap_or_else(|| format!("{}_func{}", stem, i + nimp));
        let text111 = func.display().to_string();
        jobs.push((name, text111));
    }
    jobs.par_iter()
        .filter_map(|(name, text111)| {
            process_function(name, text111, domain, opt_level, compile_x86, isa)
        })
        .collect()
}

// ---------------------------------------------------------------------------
// CLI
// ---------------------------------------------------------------------------

struct Args {
    out: PathBuf,
    domain: String,
    opt_level: String,
    compile_x86: bool,
    files: Vec<PathBuf>,
}

fn usage() -> &'static str {
    "usage: wasm2clif --out <out.jsonl> --domain <domain_tag> \
     [--opt-level <tag>] [--compile-x86] <file1.wasm> [file2.wasm ...]"
}

fn parse_args() -> Result<Args, String> {
    let mut out: Option<PathBuf> = None;
    let mut domain: Option<String> = None;
    let mut opt_level = "default".to_string();
    let mut compile_x86 = false;
    let mut files: Vec<PathBuf> = Vec::new();
    let mut args = env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--out" => {
                let v = args.next().ok_or("--out requires a path")?;
                out = Some(PathBuf::from(v));
            }
            "--domain" => {
                let v = args.next().ok_or("--domain requires a tag")?;
                domain = Some(v);
            }
            "--opt-level" => {
                opt_level = args.next().ok_or("--opt-level requires a tag")?;
            }
            "--compile-x86" => {
                compile_x86 = true;
            }
            "-h" | "--help" => {
                println!("{}", usage());
                std::process::exit(0);
            }
            other if other.starts_with('-') => {
                return Err(format!("unknown flag: {}", other));
            }
            other => files.push(PathBuf::from(other)),
        }
    }
    let out = out.ok_or("missing --out")?;
    let domain = domain.ok_or("missing --domain")?;
    if files.is_empty() {
        return Err("no input .wasm files given".to_string());
    }
    Ok(Args {
        out,
        domain,
        opt_level,
        compile_x86,
        files,
    })
}

fn main() {
    let args = match parse_args() {
        Ok(a) => a,
        Err(e) => {
            eprintln!("wasm2clif: {}\n{}", e, usage());
            std::process::exit(2);
        }
    };

    // Build the host x86-64 ISA once with opt_level=speed.
    let mut flag_builder = settings::builder();
    if let Err(e) = flag_builder.set("opt_level", "speed") {
        eprintln!("[wasm2clif] settings error: {}", e);
        std::process::exit(1);
    }
    let flags = settings::Flags::new(flag_builder);
    let isa_inner = match cranelift_native::builder() {
        Ok(b) => match b.finish(flags) {
            Ok(isa) => isa,
            Err(e) => {
                eprintln!("[wasm2clif] ISA error: {}", e);
                std::process::exit(1);
            }
        },
        Err(e) => {
            eprintln!("[wasm2clif] native ISA unavailable: {}", e);
            std::process::exit(1);
        }
    };
    let isa: Arc<dyn TargetIsa> = Arc::from(isa_inner);

    // Process files in parallel, preserving input file order.
    let per_file: Vec<Vec<Record>> = args
        .files
        .par_iter()
        .map(|p| process_wasm_file(p, &args.domain, &args.opt_level, args.compile_x86, &isa))
        .collect();
    let records: Vec<Record> = per_file.into_iter().flatten().collect();

    if let Some(parent) = args.out.parent() {
        if !parent.as_os_str().is_empty() {
            if let Err(e) = fs::create_dir_all(parent) {
                eprintln!("[wasm2clif] mkdir error {}: {}", parent.display(), e);
                std::process::exit(1);
            }
        }
    }
    let file = match fs::File::create(&args.out) {
        Ok(f) => f,
        Err(e) => {
            eprintln!("[wasm2clif] create error {}: {}", args.out.display(), e);
            std::process::exit(1);
        }
    };
    let mut writer = std::io::BufWriter::new(file);
    for rec in &records {
        match serde_json::to_string(rec) {
            Ok(line) => {
                if let Err(e) = writeln!(writer, "{}", line) {
                    eprintln!("[wasm2clif] write error: {}", e);
                    std::process::exit(1);
                }
            }
            Err(e) => {
                eprintln!("[wasm2clif] serialize error: {}", e);
                std::process::exit(1);
            }
        }
    }
    if let Err(e) = writer.flush() {
        eprintln!("[wasm2clif] flush error: {}", e);
        std::process::exit(1);
    }
    let compiled = records.iter().filter(|r| r.code_bytes.is_some()).count();
    eprintln!(
        "[wasm2clif] {} functions from {} wasm files (compiled_x86={}, skipped={}) -> {}",
        records.len(),
        args.files.len(),
        compiled,
        SKIP_LOG.load(Ordering::Relaxed),
        args.out.display()
    );
}

mod dummy {
macro_rules! wasm_unsupported {
    ($($arg:tt)*) => { cranelift_wasm::WasmError::Unsupported(format!($($arg)*)) }
}
// "Dummy" implementations of `ModuleEnvironment` and `FuncEnvironment` for testing
// wasm translation. For complete implementations of `ModuleEnvironment` and
// `FuncEnvironment`, see [wasmtime-environ] in [Wasmtime].
//
// [wasmtime-environ]: https://crates.io/crates/wasmtime-environ
// [Wasmtime]: https://github.com/bytecodealliance/wasmtime

use cranelift_wasm::{FuncEnvironment, GlobalVariable, ModuleEnvironment, TargetEnvironment};
use cranelift_wasm::FuncTranslator;
use cranelift_wasm::{
    ConstExpr, DataIndex, DefinedFuncIndex, ElemIndex, FuncIndex, Global, GlobalIndex, Heap,
    HeapData, HeapStyle, Memory, MemoryIndex, Table, TableIndex, TableSize, TypeConvert, TypeIndex,
    WasmFuncType, WasmHeapType, WasmResult,
};
use cranelift_wasm::{TableData, WasmValType};
use cranelift_codegen_111::cursor::FuncCursor;
use cranelift_codegen_111::ir::immediates::Offset32;
use cranelift_codegen_111::ir::{self, InstBuilder};
use cranelift_codegen_111::ir::{types::*, UserFuncName};
use cranelift_codegen_111::isa::{CallConv, TargetFrontendConfig};
use cranelift_entity_111::{EntityRef, PrimaryMap, SecondaryMap};
use cranelift_frontend_111::FunctionBuilder;
use std::boxed::Box;
use std::string::String;
use std::vec::Vec;
use wasmparser::{FuncValidator, FunctionBody, ValidatorResources, WasmFeatures};

/// A collection of names under which a given entity is exported.
pub struct Exportable<T> {
    /// A wasm entity.
    pub entity: T,

    /// Names under which the entity is exported.
    pub export_names: Vec<String>,
}

impl<T> Exportable<T> {
    pub fn new(entity: T) -> Self {
        Self {
            entity,
            export_names: Vec::new(),
        }
    }
}

/// The main state belonging to a `DummyEnvironment`. This is split out from
/// `DummyEnvironment` to allow it to be borrowed separately from the
/// `FuncTranslator` field.
pub struct DummyModuleInfo {
    /// Target description relevant to frontends producing Cranelift IR.
    config: TargetFrontendConfig,

    /// Signatures as provided by `declare_signature`.
    pub signatures: PrimaryMap<TypeIndex, ir::Signature>,

    /// Module and field names of imported functions as provided by `declare_func_import`.
    pub imported_funcs: Vec<(String, String)>,

    /// Module and field names of imported globals as provided by `declare_global_import`.
    pub imported_globals: Vec<(String, String)>,

    /// Module and field names of imported tables as provided by `declare_table_import`.
    pub imported_tables: Vec<(String, String)>,

    /// Module and field names of imported memories as provided by `declare_memory_import`.
    pub imported_memories: Vec<(String, String)>,

    /// Functions, imported and local.
    pub functions: PrimaryMap<FuncIndex, Exportable<TypeIndex>>,

    /// Function bodies.
    pub function_bodies: PrimaryMap<DefinedFuncIndex, ir::Function>,

    /// Tables as provided by `declare_table`.
    pub tables: PrimaryMap<TableIndex, Exportable<Table>>,

    /// Memories as provided by `declare_memory`.
    pub memories: PrimaryMap<MemoryIndex, Exportable<Memory>>,

    /// Globals as provided by `declare_global`.
    pub globals: PrimaryMap<GlobalIndex, Exportable<Global>>,

    /// The start function.
    pub start_func: Option<FuncIndex>,
}

impl DummyModuleInfo {
    /// Creates a new `DummyModuleInfo` instance.
    pub fn new(config: TargetFrontendConfig) -> Self {
        Self {
            config,
            signatures: PrimaryMap::new(),
            imported_funcs: Vec::new(),
            imported_globals: Vec::new(),
            imported_tables: Vec::new(),
            imported_memories: Vec::new(),
            functions: PrimaryMap::new(),
            function_bodies: PrimaryMap::new(),
            tables: PrimaryMap::new(),
            memories: PrimaryMap::new(),
            globals: PrimaryMap::new(),
            start_func: None,
        }
    }
}

/// This `ModuleEnvironment` implementation is a "naïve" one, doing essentially nothing and
/// emitting placeholders when forced to. Don't try to execute code translated for this
/// environment, essentially here for translation debug purposes.
pub struct DummyEnvironment {
    /// Module information.
    pub info: DummyModuleInfo,

    /// Function translation.
    pub trans: FuncTranslator,

    /// Vector of wasm bytecode size for each function.
    pub func_bytecode_sizes: Vec<usize>,

    /// Name of the module from the wasm file.
    pub module_name: Option<String>,

    /// Function names.
    function_names: SecondaryMap<FuncIndex, String>,

    /// Functions that failed translation/validation and were skipped.
    pub failed_funcs: Vec<FuncIndex>,
}

impl DummyEnvironment {
    /// Creates a new `DummyEnvironment` instance.
    pub fn new(config: TargetFrontendConfig) -> Self {
        Self {
            info: DummyModuleInfo::new(config),
            trans: FuncTranslator::new(),
            func_bytecode_sizes: Vec::new(),
            module_name: None,
            function_names: SecondaryMap::new(),
            failed_funcs: Vec::new(),
        }
    }

    /// Returns true if the given function index failed to translate.
    pub fn is_failed(&self, fi: FuncIndex) -> bool {
        self.failed_funcs.contains(&fi)
    }

    /// Return a `DummyFuncEnvironment` for translating functions within this
    /// `DummyEnvironment`.
    pub fn func_env(&self) -> DummyFuncEnvironment {
        DummyFuncEnvironment::new(&self.info)
    }

    /// Get the type for the function at the given index.
    pub fn get_func_type(&self, func_index: FuncIndex) -> TypeIndex {
        self.info.functions[func_index].entity
    }

    /// Return the number of imported functions within this `DummyEnvironment`.
    pub fn get_num_func_imports(&self) -> usize {
        self.info.imported_funcs.len()
    }

    /// Return the name of the function, if a name for the function with
    /// the corresponding index exists.
    pub fn get_func_name(&self, func_index: FuncIndex) -> Option<&str> {
        self.function_names.get(func_index).map(String::as_ref)
    }
}

/// The `FuncEnvironment` implementation for use by the `DummyEnvironment`.
pub struct DummyFuncEnvironment<'dummy_environment> {
    /// This function environment's module info.
    pub mod_info: &'dummy_environment DummyModuleInfo,

    /// Heaps we have created to implement Wasm linear memories.
    pub heaps: PrimaryMap<Heap, HeapData>,

    /// Cranelift tables we have created to implement Wasm tables.
    tables: SecondaryMap<TableIndex, Option<TableData>>,
}

impl<'dummy_environment> DummyFuncEnvironment<'dummy_environment> {
    /// Construct a new `DummyFuncEnvironment`.
    pub fn new(mod_info: &'dummy_environment DummyModuleInfo) -> Self {
        Self {
            mod_info,
            heaps: Default::default(),
            tables: Default::default(),
        }
    }

    /// Create a signature for `sigidx` amended with a `vmctx` argument after
    /// the standard wasm arguments.
    pub fn vmctx_sig(&self, sigidx: TypeIndex) -> ir::Signature {
        let mut sig = self.mod_info.signatures[sigidx].clone();
        sig.params.push(ir::AbiParam::special(
            self.pointer_type(),
            ir::ArgumentPurpose::VMContext,
        ));
        sig
    }

    fn reference_type(&self) -> ir::Type {
        match self.pointer_type() {
            ir::types::I32 => ir::types::R32,
            ir::types::I64 => ir::types::R64,
            _ => panic!("unsupported pointer type"),
        }
    }

    fn ensure_table_exists(&mut self, func: &mut ir::Function, index: TableIndex) {
        if self.tables[index].is_some() {
            return;
        }

        // Create a table whose base address is stored at `vmctx+0`.
        let vmctx = func.create_global_value(ir::GlobalValueData::VMContext);
        let base_gv = func.create_global_value(ir::GlobalValueData::Load {
            base: vmctx,
            offset: Offset32::new(0),
            global_type: self.pointer_type(),
            // When tables in wasm become "growable", revisit whether this can be readonly or not.
            flags: ir::MemFlags::trusted().with_readonly(),
        });

        let table = &self.mod_info.tables[index].entity;

        let bound = if Some(table.minimum) == table.maximum {
            TableSize::Static {
                bound: table.minimum,
            }
        } else {
            TableSize::Dynamic {
                bound_gv: func.create_global_value(ir::GlobalValueData::Load {
                    base: vmctx,
                    offset: Offset32::new(0),
                    global_type: I32,
                    flags: ir::MemFlags::trusted().with_readonly(),
                }),
            }
        };

        self.tables[index] = Some(TableData {
            base_gv,
            bound,
            element_size: u32::from(self.pointer_bytes()) * 2,
        });
    }
}

impl<'dummy_environment> TypeConvert for DummyFuncEnvironment<'dummy_environment> {
    fn lookup_heap_type(&self, _index: wasmparser::UnpackedIndex) -> WasmHeapType {
        unimplemented!()
    }
    fn lookup_type_index(&self, _index: wasmparser::UnpackedIndex) -> wasmtime_types::EngineOrModuleTypeIndex {
        unimplemented!()
    }
}

impl<'dummy_environment> TargetEnvironment for DummyFuncEnvironment<'dummy_environment> {
    fn target_config(&self) -> TargetFrontendConfig {
        self.mod_info.config
    }

    fn heap_access_spectre_mitigation(&self) -> bool {
        false
    }

    fn proof_carrying_code(&self) -> bool {
        false
    }
}

impl<'dummy_environment> FuncEnvironment for DummyFuncEnvironment<'dummy_environment> {
    fn make_global(
        &mut self,
        func: &mut ir::Function,
        index: GlobalIndex,
    ) -> WasmResult<GlobalVariable> {
        // Just create a dummy `vmctx` global.
        let offset = i32::try_from((index.index() * 8) + 8).unwrap().into();
        let vmctx = func.create_global_value(ir::GlobalValueData::VMContext {});
        Ok(GlobalVariable::Memory {
            gv: vmctx,
            offset,
            ty: match self.mod_info.globals[index].entity.wasm_ty {
                WasmValType::I32 => ir::types::I32,
                WasmValType::I64 => ir::types::I64,
                WasmValType::F32 => ir::types::F32,
                WasmValType::F64 => ir::types::F64,
                WasmValType::V128 => ir::types::I8X16,
                WasmValType::Ref(_) => ir::types::R64,
            },
        })
    }

    fn heaps(&self) -> &PrimaryMap<Heap, HeapData> {
        &self.heaps
    }

    fn make_heap(&mut self, func: &mut ir::Function, _index: MemoryIndex) -> WasmResult<Heap> {
        // Create a static heap whose base address is stored at `vmctx+0`.
        let addr = func.create_global_value(ir::GlobalValueData::VMContext);
        let gv = func.create_global_value(ir::GlobalValueData::Load {
            base: addr,
            offset: Offset32::new(0),
            global_type: self.pointer_type(),
            flags: ir::MemFlags::trusted().with_readonly(),
        });

        Ok(self.heaps.push(HeapData {
            base: gv,
            min_size: 0,
            max_size: None,
            offset_guard_size: 0x8000_0000,
            style: HeapStyle::Static {
                bound: 0x1_0000_0000,
            },
            index_type: I32,
            memory_type: None,
            page_size_log2: 16,
        }))
    }

    fn make_indirect_sig(
        &mut self,
        func: &mut ir::Function,
        index: TypeIndex,
    ) -> WasmResult<ir::SigRef> {
        // A real implementation would probably change the calling convention and add `vmctx` and
        // signature index arguments.
        Ok(func.import_signature(self.vmctx_sig(index)))
    }

    fn make_direct_func(
        &mut self,
        func: &mut ir::Function,
        index: FuncIndex,
    ) -> WasmResult<ir::FuncRef> {
        let sigidx = self.mod_info.functions[index].entity;
        // A real implementation would probably add a `vmctx` argument.
        // And maybe attempt some signature de-duplication.
        let signature = func.import_signature(self.vmctx_sig(sigidx));
        let name =
            ir::ExternalName::User(func.declare_imported_user_function(ir::UserExternalName {
                namespace: 0,
                index: index.as_u32(),
            }));
        Ok(func.import_function(ir::ExtFuncData {
            name,
            signature,
            colocated: false,
        }))
    }

    fn translate_call_indirect(
        &mut self,
        builder: &mut FunctionBuilder,
        _table_index: TableIndex,
        _sig_index: TypeIndex,
        sig_ref: ir::SigRef,
        callee: ir::Value,
        call_args: &[ir::Value],
    ) -> WasmResult<Option<ir::Inst>> {
        // Pass the current function's vmctx parameter on to the callee.
        let vmctx = builder
            .func
            .special_param(ir::ArgumentPurpose::VMContext)
            .expect("Missing vmctx parameter");

        // The `callee` value is an index into a table of function pointers.
        // Apparently, that table is stored at absolute address 0 in this dummy environment.
        // TODO: Generate bounds checking code.
        let ptr = self.pointer_type();
        let callee_offset = if ptr == I32 {
            builder.ins().imul_imm(callee, 4)
        } else {
            let ext = builder.ins().uextend(I64, callee);
            builder.ins().imul_imm(ext, 4)
        };
        let mflags = ir::MemFlags::trusted();
        let func_ptr = builder.ins().load(ptr, mflags, callee_offset, 0);

        // Build a value list for the indirect call instruction containing the callee, call_args,
        // and the vmctx parameter.
        let mut args = ir::ValueList::default();
        args.push(func_ptr, &mut builder.func.dfg.value_lists);
        args.extend(call_args.iter().cloned(), &mut builder.func.dfg.value_lists);
        args.push(vmctx, &mut builder.func.dfg.value_lists);

        Ok(Some(
            builder
                .ins()
                .CallIndirect(ir::Opcode::CallIndirect, INVALID, sig_ref, args)
                .0,
        ))
    }

    fn translate_return_call_indirect(
        &mut self,
        _builder: &mut FunctionBuilder,
        _table_index: TableIndex,
        _sig_index: TypeIndex,
        _sig_ref: ir::SigRef,
        _callee: ir::Value,
        _call_args: &[ir::Value],
    ) -> WasmResult<()> {
        unimplemented!()
    }

    fn translate_return_call_ref(
        &mut self,
        _builder: &mut FunctionBuilder,
        _sig_ref: ir::SigRef,
        _callee: ir::Value,
        _call_args: &[ir::Value],
    ) -> WasmResult<()> {
        unimplemented!()
    }

    fn translate_call(
        &mut self,
        builder: &mut FunctionBuilder,
        _callee_index: FuncIndex,
        callee: ir::FuncRef,
        call_args: &[ir::Value],
    ) -> WasmResult<ir::Inst> {
        // Pass the current function's vmctx parameter on to the callee.
        let vmctx = builder
            .func
            .special_param(ir::ArgumentPurpose::VMContext)
            .expect("Missing vmctx parameter");

        // Build a value list for the call instruction containing the call_args and the vmctx
        // parameter.
        let mut args = ir::ValueList::default();
        args.extend(call_args.iter().cloned(), &mut builder.func.dfg.value_lists);
        args.push(vmctx, &mut builder.func.dfg.value_lists);

        Ok(builder
            .ins()
            .Call(ir::Opcode::Call, INVALID, callee, args)
            .0)
    }

    fn translate_call_ref(
        &mut self,
        _builder: &mut FunctionBuilder,
        _sig_ref: ir::SigRef,
        _callee: ir::Value,
        _call_args: &[ir::Value],
    ) -> WasmResult<ir::Inst> {
        todo!("Implement dummy translate_call_ref")
    }

    fn translate_memory_grow(
        &mut self,
        mut pos: FuncCursor,
        _index: MemoryIndex,
        _heap: Heap,
        _val: ir::Value,
    ) -> WasmResult<ir::Value> {
        Ok(pos.ins().iconst(I32, -1i32 as u32 as i64))
    }

    fn translate_memory_size(
        &mut self,
        mut pos: FuncCursor,
        _index: MemoryIndex,
        _heap: Heap,
    ) -> WasmResult<ir::Value> {
        Ok(pos.ins().iconst(I32, -1i32 as u32 as i64))
    }

    fn translate_memory_copy(
        &mut self,
        _pos: FuncCursor,
        _src_index: MemoryIndex,
        _src_heap: Heap,
        _dst_index: MemoryIndex,
        _dst_heap: Heap,
        _dst: ir::Value,
        _src: ir::Value,
        _len: ir::Value,
    ) -> WasmResult<()> {
        Ok(())
    }

    fn translate_memory_fill(
        &mut self,
        _pos: FuncCursor,
        _index: MemoryIndex,
        _heap: Heap,
        _dst: ir::Value,
        _val: ir::Value,
        _len: ir::Value,
    ) -> WasmResult<()> {
        Ok(())
    }

    fn translate_memory_init(
        &mut self,
        _pos: FuncCursor,
        _index: MemoryIndex,
        _heap: Heap,
        _seg_index: u32,
        _dst: ir::Value,
        _src: ir::Value,
        _len: ir::Value,
    ) -> WasmResult<()> {
        Ok(())
    }

    fn translate_data_drop(&mut self, _pos: FuncCursor, _seg_index: u32) -> WasmResult<()> {
        Ok(())
    }

    fn translate_table_size(
        &mut self,
        mut pos: FuncCursor,
        _index: TableIndex,
    ) -> WasmResult<ir::Value> {
        Ok(pos.ins().iconst(I32, -1i32 as u32 as i64))
    }

    fn translate_table_grow(
        &mut self,
        mut pos: FuncCursor,
        _table_index: TableIndex,
        _delta: ir::Value,
        _init_value: ir::Value,
    ) -> WasmResult<ir::Value> {
        Ok(pos.ins().iconst(I32, -1i32 as u32 as i64))
    }

    fn translate_table_get(
        &mut self,
        builder: &mut FunctionBuilder,
        table_index: TableIndex,
        index: ir::Value,
    ) -> WasmResult<ir::Value> {
        let pointer_type = self.pointer_type();
        self.ensure_table_exists(builder.func, table_index);
        let table = self.tables[table_index].as_ref().unwrap();
        let (table_entry_addr, flags) =
            table.prepare_table_addr(builder, index, pointer_type, true);
        let value = builder
            .ins()
            .load(self.reference_type(), flags, table_entry_addr, 0);
        Ok(value)
    }

    fn translate_table_set(
        &mut self,
        builder: &mut FunctionBuilder,
        table_index: TableIndex,
        value: ir::Value,
        index: ir::Value,
    ) -> WasmResult<()> {
        let pointer_type = self.pointer_type();
        self.ensure_table_exists(builder.func, table_index);
        let table = self.tables[table_index].as_ref().unwrap();
        let (table_entry_addr, flags) =
            table.prepare_table_addr(builder, index, pointer_type, true);
        builder.ins().store(flags, value, table_entry_addr, 0);
        Ok(())
    }

    fn translate_table_copy(
        &mut self,
        _pos: FuncCursor,
        _dst_index: TableIndex,
        _src_index: TableIndex,
        _dst: ir::Value,
        _src: ir::Value,
        _len: ir::Value,
    ) -> WasmResult<()> {
        Ok(())
    }

    fn translate_table_fill(
        &mut self,
        _pos: FuncCursor,
        _table_index: TableIndex,
        _dst: ir::Value,
        _val: ir::Value,
        _len: ir::Value,
    ) -> WasmResult<()> {
        Ok(())
    }

    fn translate_table_init(
        &mut self,
        _pos: FuncCursor,
        _seg_index: u32,
        _table_index: TableIndex,
        _dst: ir::Value,
        _src: ir::Value,
        _len: ir::Value,
    ) -> WasmResult<()> {
        Ok(())
    }

    fn translate_elem_drop(&mut self, _pos: FuncCursor, _seg_index: u32) -> WasmResult<()> {
        Ok(())
    }

    fn translate_ref_func(
        &mut self,
        mut pos: FuncCursor,
        _func_index: FuncIndex,
    ) -> WasmResult<ir::Value> {
        Ok(pos.ins().null(self.reference_type()))
    }

    fn translate_custom_global_get(
        &mut self,
        mut pos: FuncCursor,
        _global_index: GlobalIndex,
    ) -> WasmResult<ir::Value> {
        Ok(pos.ins().iconst(I32, -1i32 as u32 as i64))
    }

    fn translate_custom_global_set(
        &mut self,
        _pos: FuncCursor,
        _global_index: GlobalIndex,
        _val: ir::Value,
    ) -> WasmResult<()> {
        Ok(())
    }

    fn translate_atomic_wait(
        &mut self,
        mut pos: FuncCursor,
        _index: MemoryIndex,
        _heap: Heap,
        _addr: ir::Value,
        _expected: ir::Value,
        _timeout: ir::Value,
    ) -> WasmResult<ir::Value> {
        Ok(pos.ins().iconst(I32, -1i32 as u32 as i64))
    }

    fn translate_atomic_notify(
        &mut self,
        mut pos: FuncCursor,
        _index: MemoryIndex,
        _heap: Heap,
        _addr: ir::Value,
        _count: ir::Value,
    ) -> WasmResult<ir::Value> {
        Ok(pos.ins().iconst(I32, 0))
    }

    fn translate_ref_i31(&mut self, _pos: FuncCursor, _val: ir::Value) -> WasmResult<ir::Value> {
        Err(wasm_unsupported!("ref.i31"))
    }

    fn translate_i31_get_s(
        &mut self,
        _pos: FuncCursor,
        _i31ref: ir::Value,
    ) -> WasmResult<ir::Value> {
        Err(wasm_unsupported!("i31.get_s"))
    }

    fn translate_i31_get_u(
        &mut self,
        _pos: FuncCursor,
        _i31ref: ir::Value,
    ) -> WasmResult<ir::Value> {
        Err(wasm_unsupported!("i31.get_u"))
    }
}

impl TypeConvert for DummyEnvironment {
    fn lookup_heap_type(&self, _index: wasmparser::UnpackedIndex) -> WasmHeapType {
        unimplemented!()
    }
    fn lookup_type_index(&self, _index: wasmparser::UnpackedIndex) -> wasmtime_types::EngineOrModuleTypeIndex {
        unimplemented!()
    }
}

impl TargetEnvironment for DummyEnvironment {
    fn target_config(&self) -> TargetFrontendConfig {
        self.info.config
    }

    fn heap_access_spectre_mitigation(&self) -> bool {
        false
    }

    fn proof_carrying_code(&self) -> bool {
        false
    }
}

impl<'data> ModuleEnvironment<'data> for DummyEnvironment {
    fn declare_type_func(&mut self, wasm: WasmFuncType) -> WasmResult<()> {
        let mut sig = ir::Signature::new(CallConv::Fast);
        let mut cvt = |ty: &WasmValType| {
            let reference_type = match self.pointer_type() {
                ir::types::I32 => ir::types::R32,
                ir::types::I64 => ir::types::R64,
                _ => panic!("unsupported pointer type"),
            };
            ir::AbiParam::new(match ty {
                WasmValType::I32 => ir::types::I32,
                WasmValType::I64 => ir::types::I64,
                WasmValType::F32 => ir::types::F32,
                WasmValType::F64 => ir::types::F64,
                WasmValType::V128 => ir::types::I8X16,
                WasmValType::Ref(_) => reference_type,
            })
        };
        sig.params.extend(wasm.params().iter().map(&mut cvt));
        sig.returns.extend(wasm.returns().iter().map(&mut cvt));
        self.info.signatures.push(sig);
        Ok(())
    }

    fn declare_func_import(
        &mut self,
        index: TypeIndex,
        module: &'data str,
        field: &'data str,
    ) -> WasmResult<()> {
        assert_eq!(
            self.info.functions.len(),
            self.info.imported_funcs.len(),
            "Imported functions must be declared first"
        );
        self.info.functions.push(Exportable::new(index));
        self.info
            .imported_funcs
            .push((String::from(module), String::from(field)));
        Ok(())
    }

    fn declare_func_type(&mut self, index: TypeIndex) -> WasmResult<()> {
        self.info.functions.push(Exportable::new(index));
        Ok(())
    }

    fn declare_global(&mut self, global: Global, _init: ConstExpr) -> WasmResult<()> {
        self.info.globals.push(Exportable::new(global));
        Ok(())
    }

    fn declare_global_import(
        &mut self,
        global: Global,
        module: &'data str,
        field: &'data str,
    ) -> WasmResult<()> {
        self.info.globals.push(Exportable::new(global));
        self.info
            .imported_globals
            .push((String::from(module), String::from(field)));
        Ok(())
    }

    fn declare_table(&mut self, table: Table) -> WasmResult<()> {
        self.info.tables.push(Exportable::new(table));
        Ok(())
    }

    fn declare_table_import(
        &mut self,
        table: Table,
        module: &'data str,
        field: &'data str,
    ) -> WasmResult<()> {
        self.info.tables.push(Exportable::new(table));
        self.info
            .imported_tables
            .push((String::from(module), String::from(field)));
        Ok(())
    }

    fn declare_table_elements(
        &mut self,
        _table_index: TableIndex,
        _base: Option<GlobalIndex>,
        _offset: u32,
        _elements: Box<[FuncIndex]>,
    ) -> WasmResult<()> {
        // We do nothing
        Ok(())
    }

    fn declare_passive_element(
        &mut self,
        _elem_index: ElemIndex,
        _segments: Box<[FuncIndex]>,
    ) -> WasmResult<()> {
        Ok(())
    }

    fn declare_passive_data(
        &mut self,
        _elem_index: DataIndex,
        _segments: &'data [u8],
    ) -> WasmResult<()> {
        Ok(())
    }

    fn declare_memory(&mut self, memory: Memory) -> WasmResult<()> {
        self.info.memories.push(Exportable::new(memory));
        Ok(())
    }

    fn declare_memory_import(
        &mut self,
        memory: Memory,
        module: &'data str,
        field: &'data str,
    ) -> WasmResult<()> {
        self.info.memories.push(Exportable::new(memory));
        self.info
            .imported_memories
            .push((String::from(module), String::from(field)));
        Ok(())
    }

    fn declare_data_initialization(
        &mut self,
        _memory_index: MemoryIndex,
        _base: Option<GlobalIndex>,
        _offset: u64,
        _data: &'data [u8],
    ) -> WasmResult<()> {
        // We do nothing
        Ok(())
    }

    fn declare_func_export(&mut self, func_index: FuncIndex, name: &'data str) -> WasmResult<()> {
        self.info.functions[func_index]
            .export_names
            .push(String::from(name));
        Ok(())
    }

    fn declare_table_export(
        &mut self,
        table_index: TableIndex,
        name: &'data str,
    ) -> WasmResult<()> {
        self.info.tables[table_index]
            .export_names
            .push(String::from(name));
        Ok(())
    }

    fn declare_memory_export(
        &mut self,
        memory_index: MemoryIndex,
        name: &'data str,
    ) -> WasmResult<()> {
        self.info.memories[memory_index]
            .export_names
            .push(String::from(name));
        Ok(())
    }

    fn declare_global_export(
        &mut self,
        global_index: GlobalIndex,
        name: &'data str,
    ) -> WasmResult<()> {
        self.info.globals[global_index]
            .export_names
            .push(String::from(name));
        Ok(())
    }

    fn declare_start_func(&mut self, func_index: FuncIndex) -> WasmResult<()> {
        debug_assert!(self.info.start_func.is_none());
        self.info.start_func = Some(func_index);
        Ok(())
    }

    fn define_function_body(
        &mut self,
        mut validator: FuncValidator<ValidatorResources>,
        body: FunctionBody<'data>,
    ) -> WasmResult<()> {
        self.func_bytecode_sizes
            .push(body.get_binary_reader().bytes_remaining());
        let func = {
            let mut func_environ = DummyFuncEnvironment::new(&self.info);
            let func_index =
                FuncIndex::new(self.get_num_func_imports() + self.info.function_bodies.len());

            let sig = func_environ.vmctx_sig(self.get_func_type(func_index));
            let mut func =
                ir::Function::with_name_signature(UserFuncName::user(0, func_index.as_u32()), sig);

            match self
                .trans
                .translate_body(&mut validator, body, &mut func, &mut func_environ)
            {
                Ok(()) => func,
                Err(_) => {
                    self.failed_funcs.push(func_index);
                    let empty_sig = self.info.signatures[self.get_func_type(func_index)].clone();
                    ir::Function::with_name_signature(
                        UserFuncName::user(0, func_index.as_u32()),
                        empty_sig,
                    )
                }
            }
        };
        self.info.function_bodies.push(func);
        Ok(())
    }

    fn declare_module_name(&mut self, name: &'data str) {
        self.module_name = Some(String::from(name));
    }

    fn declare_func_name(&mut self, func_index: FuncIndex, name: &'data str) {
        self.function_names[func_index] = String::from(name);
    }

    fn custom_section(&mut self, name: &'data str, data: &'data [u8]) -> WasmResult<()> {
        if name == "name" {
            let reader =
                wasmparser::BinaryReader::new(data, 0, WasmFeatures::default());
            let names = wasmparser::NameSectionReader::new(reader);
            for sub in names {
                if let Ok(wasmparser::Name::Function(map)) = sub {
                    for naming in map {
                        if let Ok(n) = naming {
                            self.declare_func_name(
                                FuncIndex::from_u32(n.index),
                                n.name,
                            );
                        }
                    }
                }
            }
        }
        Ok(())
    }

    fn wasm_features(&self) -> WasmFeatures {
        WasmFeatures::default()
    }
}

}

