//! 64-bit Z3 (`QF_ABV`/`QF_AUFBV`) Cranelift CLIF SSA equivalence verifier.
//!
//! Parses Cranelift `clif` textual IR emitted by Milo (`MILO_CLIF=1`), symbolically
//! executes both original and candidate functions with path-merged SSA state, and
//! discharges equivalence with Z3:
//! - Acyclic CFGs (single blocks, branch trees, DAGs) are checked *exactly*.
//! - Memory is modeled as a symbolic 64-bit word array `(Array (_ BitVec 64) (_ BitVec 64))`
//!   using `select`/`store` and merged across branches with `ite`.
//! - Opaque calls are modeled as shared uninterpreted functions plus an exact ordered
//!   effect log (sequence arrays), so dropping/reordering/changing call arguments is `sat`.
//! - Natural loops are proven with an inductive lockstep relation (`entry`, `step` with
//!   inferred invariant predicate) supporting loop-invariant guard hoisting; unsupported
//!   loops return `SmtOutcome::Unknown` (never a false `unsat`).

use crate::smt::{SmtError, SmtOutcome};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::io::Write;
use std::process::{Command, Stdio};

// ---------------------------------------------------------------------------
// Hard resource budgets (prevents OOM / stack-overflow / symbolic blowup)
// ---------------------------------------------------------------------------

const MAX_CFG_BLOCKS: usize = 8192;
const MAX_CFG_ANALYSIS_WORK: usize = 200_000;
const MAX_ALIAS_CHAIN: usize = 4096;
const MAX_SMT_NODES: usize = 200_000;
const MAX_SMT_DEF_BYTES: usize = 32 * 1024 * 1024;
const MAX_SMT_SCRIPT_BYTES: usize = 64 * 1024 * 1024;
const MAX_BOUNDED_STEPS: usize = 4_096;
const MAX_BOUNDED_STACK: usize = 256;
const MAX_BOUNDED_DEPTH: usize = 256;
const MAX_BOUNDED_PATHS: usize = 512;
const MAX_BOUNDED_PAIRS: usize = 16_384;

fn budget_err(detail: impl Into<String>) -> SmtError {
    SmtError::Clif(format!("resource budget exceeded: {}", detail.into()))
}

fn is_budget_err(err: &SmtError) -> bool {
    matches!(err, SmtError::Clif(msg) if msg.starts_with("resource budget exceeded:"))
}

// ---------------------------------------------------------------------------
// Public data structures
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ValType {
    pub width: u32,
}

impl ValType {
    pub fn i8() -> Self {
        Self { width: 8 }
    }
    pub fn i64() -> Self {
        Self { width: 64 }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ClifParamGuard {
    pub param: usize,
    pub op: String,
    pub val: i64,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ClifSig {
    pub params: Vec<ValType>,
    pub returns: Vec<ValType>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ClifFnDecl {
    pub key: String,
    pub sig: Option<String>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ClifTarget {
    pub block: u32,
    pub args: Vec<String>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ClifTerm {
    Jump {
        target: ClifTarget,
    },
    Brif {
        cond: String,
        then_t: ClifTarget,
        else_t: ClifTarget,
    },
    Return {
        vals: Vec<String>,
    },
    Trap {
        raw: String,
    },
    ReturnCall {
        callee: String,
        args: Vec<String>,
        known: bool,
    },
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ClifInstr {
    pub dests: Vec<String>,
    pub op: String,
    pub ty: Option<ValType>,
    pub cc: Option<String>,
    pub operands: Vec<String>,
    pub imm: Option<String>,
    pub callee: Option<String>,
    pub flags: Vec<String>,
    pub mem_addr: Option<String>,
    pub store_val: Option<String>,
    pub raw: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ClifBlock {
    pub id: u32,
    pub cold: bool,
    pub params: Vec<(String, ValType)>,
    pub instrs: Vec<ClifInstr>,
    pub term: Option<ClifTerm>,
}

#[derive(Clone, Debug)]
pub struct ClifFunction {
    pub name: String,
    pub params: Vec<ValType>,
    pub returns: Vec<ValType>,
    pub blocks: Vec<ClifBlock>,
    pub block_by_id: HashMap<u32, usize>,
    pub entry_block: u32,
    pub aliases: HashMap<String, String>,
    pub globals: HashMap<String, String>,
    pub sigs: HashMap<String, ClifSig>,
    pub fns: HashMap<String, ClifFnDecl>,
}

// ---------------------------------------------------------------------------
// Parsing helpers
// ---------------------------------------------------------------------------

fn strip_comment(line: &str) -> &str {
    match line.find(';') {
        Some(i) => &line[..i],
        None => line,
    }
}

fn parse_val_type(s: &str) -> Result<ValType, String> {
    let t = s.trim();
    let width = match t {
        "i1" | "b1" => 1,
        "i8" | "b8" => 8,
        "i16" => 16,
        "i32" => 32,
        "i64" => 64,
        "i128" => 128,
        _ => return Err(format!("unsupported CLIF value type '{t}'")),
    };
    Ok(ValType { width })
}

fn is_type_like(tok: &str) -> bool {
    let t = tok.trim();
    parse_val_type(t).is_ok()
        || t.starts_with("f32")
        || t.starts_with("f64")
        || t.starts_with('f')
        || t.starts_with('v')
}

fn parse_int_literal(raw: &str) -> Result<i128, String> {
    let s = raw.trim().replace('_', "");
    if s.is_empty() {
        return Err("empty integer literal".into());
    }
    let (neg, body) = if let Some(rest) = s.strip_prefix('-') {
        (true, rest)
    } else if let Some(rest) = s.strip_prefix('+') {
        (false, rest)
    } else {
        (false, s.as_str())
    };
    let val = if let Some(hex) = body.strip_prefix("0x").or_else(|| body.strip_prefix("0X")) {
        u128::from_str_radix(hex, 16).map_err(|e| format!("bad hex literal '{raw}': {e}"))?
    } else if let Some(bin) = body.strip_prefix("0b").or_else(|| body.strip_prefix("0B")) {
        u128::from_str_radix(bin, 2).map_err(|e| format!("bad binary literal '{raw}': {e}"))?
    } else {
        body.parse::<u128>()
            .map_err(|e| format!("bad integer literal '{raw}': {e}"))?
    };
    if neg {
        Ok(-(val as i128))
    } else {
        Ok(val as i128)
    }
}

fn split_top_level(s: &str, sep: char) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut depth = 0i32;
    for ch in s.chars() {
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
    if !cur.trim().is_empty() || !out.is_empty() {
        out.push(cur.trim().to_string());
    }
    out
}

fn split_ws_top_level(s: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut depth = 0i32;
    for ch in s.chars() {
        match ch {
            '(' | '[' | '{' => {
                depth += 1;
                cur.push(ch);
            }
            ')' | ']' | '}' => {
                depth -= 1;
                cur.push(ch);
            }
            c if c.is_whitespace() && depth == 0 => {
                if !cur.is_empty() {
                    out.push(std::mem::take(&mut cur));
                }
            }
            c => cur.push(c),
        }
    }
    if !cur.is_empty() {
        out.push(cur);
    }
    out
}

fn parse_block_target(raw: &str) -> Result<ClifTarget, String> {
    let s = raw.trim();
    let (head, args) = if let Some(open) = s.find('(') {
        let close = s[open + 1..]
            .find(')')
            .map(|i| open + 1 + i)
            .ok_or_else(|| format!("missing ')' in block target '{s}'"))?;
        let inside = &s[open + 1..close];
        if !s[close + 1..].trim().is_empty() {
            return Err(format!("trailing tokens in block target '{s}'"));
        }
        let args = split_top_level(inside, ',')
            .into_iter()
            .filter(|a| !a.is_empty())
            .collect::<Vec<_>>();
        (&s[..open], args)
    } else {
        (s, Vec::new())
    };
    let head = head.trim();
    let digits: String = head.chars().filter(|c| c.is_ascii_digit()).collect();
    let block: u32 = digits
        .parse()
        .map_err(|_| format!("bad block target '{raw}'"))?;
    Ok(ClifTarget { block, args })
}

fn parse_call_expr(raw: &str) -> Result<(String, Vec<String>), String> {
    let s = raw.trim();
    let open = s
        .find('(')
        .ok_or_else(|| format!("malformed call expression '{raw}'"))?;
    let close = s[open + 1..]
        .find(')')
        .map(|i| open + 1 + i)
        .ok_or_else(|| format!("missing ')' in call expression '{raw}'"))?;
    let callee = s[..open].trim().to_string();
    let inside = &s[open + 1..close];
    let args = split_top_level(inside, ',')
        .into_iter()
        .map(|a| a.trim().to_string())
        .filter(|a| !a.is_empty())
        .collect();
    Ok((callee, args))
}

fn parse_block_header(line: &str) -> Result<(u32, bool, Vec<(String, ValType)>), String> {
    let s = line.trim();
    let after = s
        .strip_prefix("block")
        .ok_or_else(|| format!("invalid block header '{line}'"))?;
    let digits: String = after.chars().take_while(|c| c.is_ascii_digit()).collect();
    let id: u32 = digits
        .parse()
        .map_err(|_| format!("invalid block id in '{line}'"))?;
    let rest = after[digits.len()..].trim();
    let cold = rest
        .split(|c: char| c.is_whitespace() || c == '(' || c == ':')
        .any(|w| w == "cold");
    let mut params = Vec::new();
    if let Some(open) = rest.find('(') {
        let close = rest[open + 1..]
            .find(')')
            .map(|i| open + 1 + i)
            .ok_or_else(|| format!("missing ')' in block header '{line}'"))?;
        let inside = &rest[open + 1..close];
        if !inside.trim().is_empty() {
            for part in split_top_level(inside, ',') {
                if part.trim().is_empty() {
                    continue;
                }
                let (name, ty) = part
                    .split_once(':')
                    .ok_or_else(|| format!("bad block param '{part}' in '{line}'"))?;
                params.push((name.trim().to_string(), parse_val_type(ty)?));
            }
        }
    }
    Ok((id, cold, params))
}

fn parse_rhs_instr(dests: Vec<String>, rhs: &str, raw: &str) -> Result<ClifInstr, String> {
    let rhs = rhs.trim();
    if rhs.is_empty() {
        return Err(format!("empty instruction '{raw}'"));
    }
    let ws = split_ws_top_level(rhs);
    let op_tok = ws
        .first()
        .ok_or_else(|| format!("bad instruction '{raw}'"))?
        .clone();
    let rest = rhs[op_tok.len()..].trim();
    let (base_op, suffix) = match op_tok.find('.') {
        Some(idx) => (
            op_tok[..idx].to_string(),
            Some(op_tok[idx + 1..].to_string()),
        ),
        None => (op_tok.clone(), None),
    };
    let ty = match suffix {
        Some(s) if !s.is_empty() => Some(parse_val_type(&s)?),
        _ => None,
    };
    let mut instr = ClifInstr {
        dests,
        op: base_op.clone(),
        ty,
        cc: None,
        operands: Vec::new(),
        imm: None,
        callee: None,
        flags: Vec::new(),
        mem_addr: None,
        store_val: None,
        raw: raw.to_string(),
    };
    match base_op.as_str() {
        "iconst" | "bconst" | "f32const" | "f64const" => {
            instr.imm = Some(rest.to_string());
        }
        "icmp" | "fcmp" => {
            let parts = split_ws_top_level(rest);
            if parts.is_empty() {
                return Err(format!("missing icmp condition in '{raw}'"));
            }
            instr.cc = Some(parts[0].to_lowercase());
            let arg_str = rest[parts[0].len()..].trim();
            instr.operands = split_top_level(arg_str, ',')
                .into_iter()
                .map(|x| x.trim().to_string())
                .filter(|x| !x.is_empty())
                .collect();
        }
        "select" | "select_spectre_guard" => {
            instr.operands = split_top_level(rest, ',')
                .into_iter()
                .map(|x| x.trim().to_string())
                .filter(|x| !x.is_empty())
                .collect();
        }
        "load" | "uload8" | "uload16" | "uload32" | "sload8" | "sload16" | "sload32" => {
            let toks = split_ws_top_level(rest);
            let Some(addr) = toks.last().cloned() else {
                return Err(format!("missing load operand in '{raw}'"));
            };
            instr.mem_addr = Some(addr);
            instr.flags = toks[..toks.len() - 1].to_vec();
            if instr.ty.is_none() {
                if let Some(w) = base_op
                    .strip_prefix("uload")
                    .or_else(|| base_op.strip_prefix("sload"))
                {
                    if let Ok(n) = w.parse::<u32>() {
                        instr.ty = Some(ValType { width: n });
                    }
                }
            }
        }
        "store" | "istore8" | "istore16" | "istore32" | "istore64" => {
            let parts = split_top_level(rest, ',');
            if parts.len() < 2 {
                return Err(format!("store requires value, address: '{raw}'"));
            }
            let lhs_toks = split_ws_top_level(&parts[0]);
            let Some(val_tok) = lhs_toks.last().cloned() else {
                return Err(format!("store missing value: '{raw}'"));
            };
            instr.flags = lhs_toks[..lhs_toks.len() - 1].to_vec();
            instr.store_val = Some(val_tok);
            instr.mem_addr = Some(parts[1..].join(",").trim().to_string());
            if instr.ty.is_none() {
                let bits = match base_op.as_str() {
                    "istore8" => Some(8),
                    "istore16" => Some(16),
                    "istore32" => Some(32),
                    "istore64" => Some(64),
                    _ => None,
                };
                if let Some(w) = bits {
                    instr.ty = Some(ValType { width: w });
                }
            }
        }
        "call" => {
            let (callee, args) = parse_call_expr(rest)?;
            instr.callee = Some(callee);
            instr.operands = args;
        }
        "symbol_value" => {
            instr.operands = vec![rest.to_string()];
        }
        "get_stack_pointer" => {}
        "stack_addr" => {
            instr.operands = vec![rest.to_string()];
        }
        _ => {
            if rest.is_empty() {
                instr.operands = Vec::new();
            } else if rest.contains(',') {
                instr.operands = split_top_level(rest, ',')
                    .into_iter()
                    .map(|x| x.trim().to_string())
                    .filter(|x| !x.is_empty())
                    .collect();
            } else {
                instr.operands = split_ws_top_level(rest);
            }
        }
    }
    Ok(instr)
}

fn parse_term_line(line: &str) -> Result<ClifTerm, String> {
    let ws = split_ws_top_level(line);
    let op_tok = ws
        .first()
        .ok_or_else(|| format!("empty terminator '{line}'"))?
        .clone();
    let (base, _suffix) = match op_tok.find('.') {
        Some(i) => (&op_tok[..i], Some(&op_tok[i + 1..])),
        None => (op_tok.as_str(), None),
    };
    let rest = line[op_tok.len()..].trim();
    match base {
        "jump" => {
            let target = parse_block_target(rest)?;
            Ok(ClifTerm::Jump { target })
        }
        "brif" => {
            let parts = split_top_level(rest, ',');
            if parts.len() != 3 {
                return Err(format!("brif expects cond, then, else: '{line}'"));
            }
            let cond = parts[0].trim().to_string();
            let then_t = parse_block_target(&parts[1])?;
            let else_t = parse_block_target(&parts[2])?;
            Ok(ClifTerm::Brif {
                cond,
                then_t,
                else_t,
            })
        }
        "return" => {
            let vals = split_top_level(rest, ',')
                .into_iter()
                .map(|x| x.trim().to_string())
                .filter(|x| !x.is_empty())
                .collect();
            Ok(ClifTerm::Return { vals })
        }
        "trap" => Ok(ClifTerm::Trap {
            raw: rest.to_string(),
        }),
        "return_call" | "return_call_known" => {
            let (callee, args) = parse_call_expr(rest)?;
            Ok(ClifTerm::ReturnCall {
                callee,
                args,
                known: base == "return_call_known",
            })
        }
        "return_call_indirect" | "return_call_unknown" => Err(format!(
            "unsupported indirect tail call in '{line}'"
        )),
        _ => Err(format!("unsupported terminator '{line}'")),
    }
}

fn is_terminator_line(line: &str) -> bool {
    let first = line.split_whitespace().next().unwrap_or("");
    let base = first.split('.').next().unwrap_or(first);
    matches!(
        base,
        "jump"
            | "brif"
            | "return"
            | "trap"
            | "return_call"
            | "return_call_known"
            | "return_call_indirect"
            | "return_call_unknown"
    )
}

/// Parse a single Cranelift CLIF function (as emitted by Milo `MILO_CLIF=1`).
pub fn parse_clif_function(src: &str) -> Result<ClifFunction, String> {
    let lines: Vec<String> = src
        .lines()
        .map(|l| strip_comment(l).trim().to_string())
        .collect();

    let mut func = ClifFunction {
        name: String::new(),
        params: Vec::new(),
        returns: Vec::new(),
        blocks: Vec::new(),
        block_by_id: HashMap::new(),
        entry_block: 0,
        aliases: HashMap::new(),
        globals: HashMap::new(),
        sigs: HashMap::new(),
        fns: HashMap::new(),
    };

    let mut idx = 0usize;
    while idx < lines.len() && lines[idx].is_empty() {
        idx += 1;
    }
    if idx >= lines.len() {
        return Err("empty CLIF input".into());
    }
    let header_line = lines[idx].clone();
    idx += 1;
    if !header_line.starts_with("function ") {
        return Err(format!("expected 'function ...' header, got '{header_line}'"));
    }
    let h = header_line["function ".len()..].trim();
    let open = h
        .find('(')
        .ok_or_else(|| "function header missing '('/signature".to_string())?;
    let close = h[open + 1..]
        .find(')')
        .map(|i| open + 1 + i)
        .ok_or_else(|| "function header missing ')'".to_string())?;
    func.name = h[..open].trim().to_string();
    let params_inside = &h[open + 1..close];
    if !params_inside.trim().is_empty() {
        for p in split_top_level(params_inside, ',') {
            func.params.push(parse_val_type(&p)?);
        }
    }
    let after_paren = &h[close + 1..];
    if let Some(arrow) = after_paren.find("->") {
        let mut ret_str = &after_paren[arrow + 2..];
        if let Some(brace) = ret_str.find('{') {
            ret_str = &ret_str[..brace];
        }
        for tok in ret_str.split(|c: char| c == ',' || c.is_whitespace()) {
            let t = tok.trim();
            if t.is_empty() {
                continue;
            }
            match parse_val_type(t) {
                Ok(vt) => func.returns.push(vt),
                Err(e) => {
                    if is_type_like(t) {
                        return Err(e);
                    }
                    break;
                }
            }
        }
    }

    let mut cur_block: Option<usize> = None;
    let mut closed = false;
    while idx < lines.len() {
        let line = lines[idx].trim().to_string();
        idx += 1;
        if line.is_empty() {
            continue;
        }
        if line == "}" {
            closed = true;
            break;
        }
        if line.starts_with("block") {
            let (id, cold, params) = parse_block_header(&line)?;
            if func.block_by_id.contains_key(&id) {
                return Err(format!("duplicate block{id}"));
            }
            if func.blocks.len() >= MAX_CFG_BLOCKS {
                return Err(format!(
                    "resource budget exceeded: function has more than {MAX_CFG_BLOCKS} blocks"
                ));
            }
            let pos = func.blocks.len();
            func.block_by_id.insert(id, pos);
            func.blocks.push(ClifBlock {
                id,
                cold,
                params,
                instrs: Vec::new(),
                term: None,
            });
            cur_block = Some(pos);
            continue;
        }
        if cur_block.is_none() {
            if let Some((lhs, rhs)) = line.split_once('=') {
                let lhs = lhs.trim();
                let rhs = rhs.trim();
                if lhs.starts_with("gv") {
                    if let Some(sym) = rhs.strip_prefix("symbol ") {
                        func.globals.insert(lhs.to_string(), sym.trim().to_string());
                    }
                    continue;
                }
                if lhs.starts_with("sig") {
                    let expr = rhs.trim_end_matches('{').trim();
                    let (pstr, rstr) = if let Some(open) = expr.find('(') {
                        if let Some(rel_close) = expr[open + 1..].find(')') {
                            let close = open + 1 + rel_close;
                            let p = &expr[open + 1..close];
                            let rest = expr[close + 1..].trim();
                            let r = rest.strip_prefix("->").unwrap_or("").trim();
                            (p, r)
                        } else {
                            ("", "")
                        }
                    } else {
                        ("", "")
                    };
                    let mut sig = ClifSig::default();
                    if !pstr.trim().is_empty() {
                        for t in split_top_level(pstr, ',') {
                            sig.params.push(parse_val_type(&t)?);
                        }
                    }
                    for tok in rstr.split(|c: char| c == ',' || c.is_whitespace()) {
                        let t = tok.trim();
                        if t.is_empty() {
                            continue;
                        }
                        match parse_val_type(t) {
                            Ok(vt) => sig.returns.push(vt),
                            Err(_) => break,
                        }
                    }
                    func.sigs.insert(lhs.to_string(), sig);
                    continue;
                }
                if lhs.starts_with("fn") {
                    let mut toks = split_ws_top_level(rhs);
                    if !toks.is_empty() && toks[0] == "colocated" {
                        toks.remove(0);
                    }
                    if toks.is_empty() {
                        continue;
                    }
                    let key = toks[0].trim().to_string();
                    let sig = toks
                        .iter()
                        .skip(1)
                        .find(|t| t.starts_with("sig"))
                        .cloned();
                    func.fns.insert(lhs.to_string(), ClifFnDecl { key, sig });
                    continue;
                }
                continue;
            }
            continue;
        }
        let Some(bpos) = cur_block else {
            continue;
        };
        if line.contains("->") && !line.contains('=') {
            let (dst, src) = line
                .split_once("->")
                .ok_or_else(|| format!("bad value alias '{line}'"))?;
            if func.blocks[bpos].term.is_some() {
                return Err(format!(
                    "alias after terminator in block{}",
                    func.blocks[bpos].id
                ));
            }
            func.aliases
                .insert(dst.trim().to_string(), src.trim().to_string());
            continue;
        }
        if func.blocks[bpos].term.is_some() {
            return Err(format!(
                "instruction after terminator in block{}: '{line}'",
                func.blocks[bpos].id
            ));
        }
        if is_terminator_line(&line) {
            let t = parse_term_line(&line)?;
            func.blocks[bpos].term = Some(t);
            continue;
        }
        let (dests, rhs) = if let Some((lhs, rhs)) = line.split_once('=') {
            let dests: Vec<String> = split_top_level(lhs, ',')
                .into_iter()
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
                .collect();
            (dests, rhs.trim().to_string())
        } else {
            (Vec::new(), line.clone())
        };
        let instr = parse_rhs_instr(dests, &rhs, &line)?;
        func.blocks[bpos].instrs.push(instr);
    }
    if !closed && cur_block.is_none() {
        return Err("unterminated CLIF function".into());
    }
    if func.blocks.is_empty() {
        return Err("CLIF function has no blocks".into());
    }
    func.entry_block = if func.block_by_id.contains_key(&0) {
        0
    } else {
        func.blocks[0].id
    };
    for b in &func.blocks {
        if b.term.is_none() {
            return Err(format!("block{} has no terminator", b.id));
        }
    }
    Ok(func)
}

// ---------------------------------------------------------------------------
// SMT context and symbolic values
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
struct SymVal {
    width: u32,
    term: String,
}

impl SymVal {
    fn new(width: u32, term: impl Into<String>) -> Self {
        Self {
            width,
            term: term.into(),
        }
    }
}

#[derive(Clone, Debug, Default)]
struct CallMeta {
    callee_ids: BTreeMap<String, u64>,
    max_arity: usize,
    has_calls: bool,
}

const MEM_SORT: &str = "(Array (_ BitVec 64) (_ BitVec 8))";
const MEM_ZERO: &str = "((as const (Array (_ BitVec 64) (_ BitVec 8))) (_ bv0 8))";
const TRACE_SORT: &str = "(Array (_ BitVec 64) (_ BitVec 64))";
const TRACE_ZERO: &str = "((as const (Array (_ BitVec 64) (_ BitVec 64))) (_ bv0 64))";
const TRACE_MEM_SORT: &str =
    "(Array (_ BitVec 64) (Array (_ BitVec 64) (_ BitVec 8)))";
const TRACE_MEM_ZERO: &str =
    "((as const (Array (_ BitVec 64) (Array (_ BitVec 64) (_ BitVec 8)))) ((as const (Array (_ BitVec 64) (_ BitVec 8))) (_ bv0 8)))";

#[derive(Clone, Debug)]
struct TraceState {
    len: String,
    ops: String,
    args: Vec<String>,
    mems: String,
}

struct SmtCtx {
    next_id: usize,
    defs: String,
    extra_decls: Vec<String>,
    decl_set: HashSet<String>,
    bv_cache: HashMap<(u32, String), String>,
    bool_cache: HashMap<String, String>,
    arr_cache: HashMap<(String, String), String>,
    callee_ids: BTreeMap<String, u64>,
    call_uf_decls: HashMap<String, String>,
    call_mem_uf_decls: HashMap<String, String>,
    max_arity: usize,
    uses_uf: bool,
    budget_hit: bool,
}

impl SmtCtx {
    fn new(meta: &CallMeta) -> Self {
        Self {
            next_id: 0,
            defs: String::new(),
            extra_decls: Vec::new(),
            decl_set: HashSet::new(),
            bv_cache: HashMap::new(),
            bool_cache: HashMap::new(),
            arr_cache: HashMap::new(),
            callee_ids: meta.callee_ids.clone(),
            call_uf_decls: HashMap::new(),
            call_mem_uf_decls: HashMap::new(),
            max_arity: meta.max_arity,
            uses_uf: meta.has_calls,
            budget_hit: false,
        }
    }

    fn budget_exhausted(&self) -> bool {
        self.budget_hit
            || self.next_id >= MAX_SMT_NODES
            || self.extra_decls.len() >= MAX_SMT_NODES
            || self.defs.len() >= MAX_SMT_DEF_BYTES
    }

    fn ensure_budget(&self) -> Result<(), SmtError> {
        if self.budget_exhausted() {
            Err(budget_err(format!(
                "SMT context exceeded node/byte budget (nodes={}, defs_bytes={})",
                self.next_id + self.extra_decls.len(),
                self.defs.len()
            )))
        } else {
            Ok(())
        }
    }

    fn note_budget_hit(&mut self) {
        self.budget_hit = true;
    }

    fn fresh(&mut self, prefix: &str) -> String {
        let n = format!("{prefix}{}", self.next_id);
        if self.budget_exhausted() {
            self.note_budget_hit();
        } else {
            self.next_id += 1;
        }
        n
    }

    fn declare(&mut self, name: &str, sort: &str) {
        if self.budget_exhausted() {
            self.note_budget_hit();
            return;
        }
        if self.decl_set.insert(name.to_string()) {
            self.extra_decls
                .push(format!("(declare-const {name} {sort})"));
        }
    }

    fn declare_bv(&mut self, name: &str, width: u32) -> String {
        self.declare(name, &format!("(_ BitVec {width})"));
        name.to_string()
    }

    fn declare_arr_sort(&mut self, name: &str, sort: &str) -> String {
        self.declare(name, sort);
        name.to_string()
    }

    fn declare_mem_arr(&mut self, name: &str) -> String {
        self.declare_arr_sort(name, MEM_SORT)
    }

    fn declare_uf(&mut self, name: &str, arg_sorts: &[String], ret_sort: &str) {
        self.uses_uf = true;
        if self.budget_exhausted() {
            self.note_budget_hit();
            return;
        }
        if self.decl_set.insert(name.to_string()) {
            self.extra_decls.push(format!(
                "(declare-fun {name} ({}) {ret_sort})",
                arg_sorts.join(" ")
            ));
        }
    }

    fn fresh_bv_const(&mut self, prefix: &str, width: u32) -> String {
        if self.budget_exhausted() {
            self.note_budget_hit();
            return self.bv_lit(0, width);
        }
        let name = self.fresh(prefix);
        self.declare_bv(&name, width);
        name
    }

    fn fresh_arr_const_sort(&mut self, prefix: &str, sort: &str, zero: &str) -> String {
        if self.budget_exhausted() {
            self.note_budget_hit();
            return zero.to_string();
        }
        let name = self.fresh(prefix);
        self.declare_arr_sort(&name, sort);
        name
    }

    fn fresh_mem_arr_const(&mut self, prefix: &str) -> String {
        self.fresh_arr_const_sort(prefix, MEM_SORT, MEM_ZERO)
    }

    fn fresh_trace_arr_const(&mut self, prefix: &str) -> String {
        self.fresh_arr_const_sort(prefix, TRACE_SORT, TRACE_ZERO)
    }

    fn bind_bv(&mut self, width: u32, expr: String) -> String {
        let e = expr.trim().to_string();
        if e == "true" || e == "false" {
            return self.bv_lit(if e == "true" { 1 } else { 0 }, width);
        }
        if is_atomic_term(&e)
            || e.starts_with("(_ bv")
            || e.starts_with("#x")
            || e.starts_with("#b")
        {
            return e;
        }
        let key = (width, e.clone());
        if let Some(v) = self.bv_cache.get(&key) {
            return v.clone();
        }
        if self.budget_exhausted() {
            self.note_budget_hit();
            return self.bv_lit(0, width);
        }
        let name = self.fresh("t");
        self.defs
            .push_str(&format!("(define-fun {name} () (_ BitVec {width}) {e})\n"));
        self.bv_cache.insert(key, name.clone());
        name
    }

    fn bind_bool(&mut self, expr: String) -> String {
        let e = expr.trim().to_string();
        if e == "true" || e == "false" {
            return e;
        }
        if is_atomic_term(&e) {
            return e;
        }
        if let Some(v) = self.bool_cache.get(&e) {
            return v.clone();
        }
        if self.budget_exhausted() {
            self.note_budget_hit();
            return "false".to_string();
        }
        let name = self.fresh("p");
        self.defs
            .push_str(&format!("(define-fun {name} () Bool {e})\n"));
        self.bool_cache.insert(e, name.clone());
        name
    }

    fn bind_arr_sort(&mut self, sort: &str, zero: &str, expr: String) -> String {
        let e = expr.trim().to_string();
        if is_atomic_term(&e) || e.starts_with("((as const") {
            return e;
        }
        let key = (sort.to_string(), e.clone());
        if let Some(v) = self.arr_cache.get(&key) {
            return v.clone();
        }
        if self.budget_exhausted() {
            self.note_budget_hit();
            return zero.to_string();
        }
        let name = self.fresh("a");
        self.defs
            .push_str(&format!("(define-fun {name} () {sort} {e})\n"));
        self.arr_cache.insert(key, name.clone());
        name
    }

    fn bind_mem_arr(&mut self, expr: String) -> String {
        self.bind_arr_sort(MEM_SORT, MEM_ZERO, expr)
    }

    fn bind_trace_arr(&mut self, expr: String) -> String {
        self.bind_arr_sort(TRACE_SORT, TRACE_ZERO, expr)
    }

    fn not_bool(&mut self, a: &str) -> String {
        match a {
            "true" => "false".into(),
            "false" => "true".into(),
            _ => self.bind_bool(format!("(not {a})")),
        }
    }

    fn and_bool(&mut self, a: &str, b: &str) -> String {
        if a == "false" || b == "false" {
            return "false".into();
        }
        if a == "true" {
            return b.to_string();
        }
        if b == "true" || a == b {
            return a.to_string();
        }
        self.bind_bool(format!("(and {a} {b})"))
    }

    fn or_bool(&mut self, a: &str, b: &str) -> String {
        if a == "true" || b == "true" {
            return "true".into();
        }
        if a == "false" {
            return b.to_string();
        }
        if b == "false" || a == b {
            return a.to_string();
        }
        self.bind_bool(format!("(or {a} {b})"))
    }

    fn or_many(&mut self, terms: &[String]) -> String {
        let mut acc = "false".to_string();
        for t in terms {
            acc = self.or_bool(&acc, t);
        }
        acc
    }

    fn and_many(&mut self, terms: &[String]) -> String {
        let mut acc = "true".to_string();
        for t in terms {
            acc = self.and_bool(&acc, t);
        }
        acc
    }

    fn ite_bv(&mut self, width: u32, c: &str, t: &str, e: &str) -> String {
        if t == e {
            return t.to_string();
        }
        if c == "true" {
            return t.to_string();
        }
        if c == "false" {
            return e.to_string();
        }
        self.bind_bv(width, format!("(ite {c} {t} {e})"))
    }

    fn ite_arr_sort(&mut self, sort: &str, zero: &str, c: &str, t: &str, e: &str) -> String {
        if t == e {
            return t.to_string();
        }
        if c == "true" {
            return t.to_string();
        }
        if c == "false" {
            return e.to_string();
        }
        self.bind_arr_sort(sort, zero, format!("(ite {c} {t} {e})"))
    }

    fn bv_lit(&self, val: u128, width: u32) -> String {
        format!("(_ bv{} {width})", mask_width(val, width))
    }

    fn bv_lit_i128(&self, val: i128, width: u32) -> String {
        self.bv_lit(val as u128, width)
    }

    fn truthy(&mut self, v: &SymVal) -> String {
        if v.width == 1 {
            self.bind_bool(format!("(not (= {} #b0))", v.term))
        } else {
            let zero = self.bv_lit(0, v.width);
            self.bind_bool(format!("(not (= {} {zero}))", v.term))
        }
    }

    fn assert_trace_eq_terms(&mut self, a: &TraceState, b: &TraceState, out: &mut Vec<String>) {
        if a.len != b.len {
            out.push(self.bind_bool(format!("(not (= {} {}))", a.len, b.len)));
        }
        if a.ops != b.ops {
            out.push(self.bind_bool(format!("(not (= {} {}))", a.ops, b.ops)));
        }
        let n = a.args.len().max(b.args.len());
        for i in 0..n {
            let sa = a.args.get(i).cloned().unwrap_or_else(|| a.ops.clone());
            let sb = b.args.get(i).cloned().unwrap_or_else(|| b.ops.clone());
            if sa != sb {
                out.push(self.bind_bool(format!("(not (= {sa} {sb}))")));
            }
        }
        if a.mems != b.mems {
            out.push(self.bind_bool(format!("(not (= {} {}))", a.mems, b.mems)));
        }
    }

    fn script(&self, assertions: &[String]) -> String {
        let logic = if self.uses_uf {
            "QF_AUFBV"
        } else {
            "QF_ABV"
        };
        let mut s = String::new();
        s.push_str(&format!("(set-logic {logic})\n"));
        for d in &self.extra_decls {
            s.push_str(d);
            s.push('\n');
        }
        s.push_str(&self.defs);
        for a in assertions {
            s.push_str(&format!("(assert {a})\n"));
        }
        s.push_str("(check-sat)\n");
        s
    }

    fn empty_trace(&mut self) -> TraceState {
        let ops = self.bind_trace_arr(TRACE_ZERO.to_string());
        let mut args = Vec::new();
        for _ in 0..self.max_arity {
            args.push(self.bind_trace_arr(TRACE_ZERO.to_string()));
        }
        let mems = self.bind_arr_sort(
            TRACE_MEM_SORT,
            TRACE_MEM_ZERO,
            TRACE_MEM_ZERO.to_string(),
        );
        TraceState {
            len: self.bv_lit(0, 64),
            ops,
            args,
            mems,
        }
    }

    fn fresh_trace_consts(&mut self, prefix: &str) -> TraceState {
        let len = self.fresh_bv_const(&format!("{prefix}len"), 64);
        let ops = self.fresh_trace_arr_const(&format!("{prefix}ops"));
        let mut args = Vec::new();
        for _ in 0..self.max_arity {
            args.push(self.fresh_trace_arr_const(&format!("{prefix}arg")));
        }
        let mems =
            self.fresh_arr_const_sort(&format!("{prefix}mem"), TRACE_MEM_SORT, TRACE_MEM_ZERO);
        TraceState {
            len,
            ops,
            args,
            mems,
        }
    }
}

fn is_atomic_term(s: &str) -> bool {
    !s.is_empty()
        && s.chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == ':' || c == '.')
        && !s.starts_with("(_ ")
}

fn sanitize(name: &str) -> String {
    name.chars()
        .map(|c| if c.is_ascii_alphanumeric() { c } else { '_' })
        .collect()
}

fn mask_width(v: u128, w: u32) -> u128 {
    if w >= 128 {
        v
    } else {
        v & ((1u128 << w) - 1)
    }
}

fn bv_const_value(term: &str, _w: u32) -> Option<u128> {
    let t = term.trim();
    if let Some(rest) = t.strip_prefix("(_ bv") {
        if let Some(val_str) = rest.split_whitespace().next() {
            if let Ok(v) = val_str.parse::<u128>() {
                return Some(v);
            }
        }
    }
    None
}

// ---------------------------------------------------------------------------
// Call metadata pre-scan
// ---------------------------------------------------------------------------

fn callee_key(func: &ClifFunction, callee: &str) -> String {
    if let Some(decl) = func.fns.get(callee) {
        format!("{}:{}", decl.key, decl.sig.clone().unwrap_or_default())
    } else {
        callee.to_string()
    }
}

fn collect_call_meta(orig: &ClifFunction, cand: &ClifFunction) -> CallMeta {
    let mut keys = BTreeSet::new();
    let mut max_arity = 0usize;
    let mut has_calls = false;
    for f in [orig, cand] {
        for b in &f.blocks {
            for ins in &b.instrs {
                if ins.op == "call" {
                    has_calls = true;
                    if let Some(c) = &ins.callee {
                        keys.insert(callee_key(f, c));
                    }
                    max_arity = max_arity.max(ins.operands.len());
                }
            }
            if let Some(ClifTerm::ReturnCall { callee, args, .. }) = &b.term {
                has_calls = true;
                keys.insert(callee_key(f, callee));
                max_arity = max_arity.max(args.len());
            }
        }
    }
    let mut callee_ids = BTreeMap::new();
    for (i, k) in keys.into_iter().enumerate() {
        callee_ids.insert(k, (i + 1) as u64);
    }
    CallMeta {
        callee_ids,
        max_arity,
        has_calls,
    }
}

// ---------------------------------------------------------------------------
// Symbolic instruction evaluation
// ---------------------------------------------------------------------------

fn resolve_val(
    name: &str,
    env: &HashMap<String, SymVal>,
    aliases: &HashMap<String, String>,
) -> Result<SymVal, SmtError> {
    let mut cur = name.trim().to_string();
    let mut seen = HashSet::new();
    while !env.contains_key(&cur) {
        if seen.len() >= MAX_ALIAS_CHAIN {
            return Err(budget_err(format!(
                "value alias chain for '{name}' exceeds {MAX_ALIAS_CHAIN} steps"
            )));
        }
        if !seen.insert(cur.clone()) {
            return Err(SmtError::Clif(format!("cyclic value alias '{name}'")));
        }
        if let Some(next) = aliases.get(&cur) {
            cur = next.clone();
        } else {
            return Err(SmtError::Clif(format!("unbound SSA value '{name}'")));
        }
    }
    env.get(&cur)
        .cloned()
        .ok_or_else(|| SmtError::Clif(format!("unbound SSA value '{name}'")))
}

fn parse_addr_expr(raw: &str) -> Result<(String, i128), String> {
    let s = raw.trim();
    if s.is_empty() {
        return Err("empty address expression".into());
    }
    let mut split_at = None;
    for (i, ch) in s.char_indices().skip(1) {
        if ch == '+' || ch == '-' {
            split_at = Some(i);
            break;
        }
    }
    if let Some(i) = split_at {
        let base = s[..i].trim().to_string();
        let off = parse_int_literal(&s[i..])?;
        Ok((base, off))
    } else {
        Ok((s.to_string(), 0))
    }
}

fn eval_addr(
    ctx: &mut SmtCtx,
    raw: &str,
    env: &HashMap<String, SymVal>,
    aliases: &HashMap<String, String>,
) -> Result<String, SmtError> {
    let (base, off) = parse_addr_expr(raw).map_err(SmtError::Clif)?;
    let bv = resolve_val(&base, env, aliases)?;
    if bv.width != 64 {
        return Err(SmtError::Clif(format!(
            "memory address must be i64 (got i{})",
            bv.width
        )));
    }
    if off == 0 {
        Ok(bv.term)
    } else {
        let lit = ctx.bv_lit(off as u128, 64);
        Ok(ctx.bind_bv(64, format!("(bvadd {} {lit})", bv.term)))
    }
}

fn pad_bv_to_64(ctx: &mut SmtCtx, v: &SymVal) -> String {
    if v.width == 64 {
        v.term.clone()
    } else if v.width < 64 {
        ctx.bind_bv(
            64,
            format!("((_ zero_extend {}) {})", 64 - v.width, v.term),
        )
    } else {
        ctx.bind_bv(64, format!("((_ extract 63 0) {})", v.term))
    }
}

fn emit_call_with_trace(
    ctx: &mut SmtCtx,
    func: &ClifFunction,
    callee: &str,
    arg_vals: &[SymVal],
    ret_types: &[ValType],
    mem: &mut String,
    trace: &mut TraceState,
) -> Result<Vec<SymVal>, SmtError> {
    let key = callee_key(func, callee);
    let callee_id = *ctx
        .callee_ids
        .get(&key)
        .ok_or_else(|| SmtError::Clif(format!("unregistered callee '{key}'")))?;
    let pre_mem = mem.clone();

    // 1. Append ordered trace event (including the pre-call memory state).
    let old_len = trace.len.clone();
    let id_lit = ctx.bv_lit(callee_id as u128, 64);
    let new_ops = ctx.bind_trace_arr(format!("(store {} {old_len} {id_lit})", trace.ops));
    let new_len = ctx.bind_bv(64, format!("(bvadd {old_len} {})", ctx.bv_lit(1, 64)));
    let mut new_args = Vec::new();
    for j in 0..ctx.max_arity {
        let av = if j < arg_vals.len() {
            pad_bv_to_64(ctx, &arg_vals[j])
        } else {
            ctx.bv_lit(0, 64)
        };
        let old_arr = trace
            .args
            .get(j)
            .cloned()
            .unwrap_or_else(|| trace.ops.clone());
        new_args.push(ctx.bind_trace_arr(format!("(store {old_arr} {old_len} {av})")));
    }
    let new_mems = ctx.bind_arr_sort(
        TRACE_MEM_SORT,
        TRACE_MEM_ZERO,
        format!("(store {} {old_len} {pre_mem})", trace.mems),
    );
    trace.len = new_len;
    trace.ops = new_ops;
    trace.args = new_args;
    trace.mems = new_mems;

    // 2. Uninterpreted function results for this callee, parameterized by the
    //    pre-call memory state as well as the explicit arguments.
    let mut out = Vec::new();
    let sort_key: String = arg_vals
        .iter()
        .map(|a| a.width.to_string())
        .collect::<Vec<_>>()
        .join("x");
    let mut mem_arg_sorts: Vec<String> = vec![MEM_SORT.to_string()];
    for a in arg_vals {
        mem_arg_sorts.push(format!("(_ BitVec {})", a.width));
    }
    for (ri, rt) in ret_types.iter().enumerate() {
        let uf_key = format!("{}:{}:{}:{}", sanitize(&key), ri, sort_key, rt.width);
        let uf_name = if let Some(n) = ctx.call_uf_decls.get(&uf_key) {
            n.clone()
        } else {
            let name = format!(
                "uf_call_{}_{}_{}_{}",
                sanitize(&key),
                ri,
                sort_key,
                rt.width
            );
            ctx.declare_uf(&name, &mem_arg_sorts, &format!("(_ BitVec {})", rt.width));
            ctx.call_uf_decls.insert(uf_key, name.clone());
            name
        };
        let mut app_args: Vec<&str> = vec![pre_mem.as_str()];
        app_args.extend(arg_vals.iter().map(|a| a.term.as_str()));
        let term = format!("({} {})", uf_name, app_args.join(" "));
        out.push(SymVal::new(rt.width, term));
    }

    // 3. Uninterpreted memory transition: arbitrary opaque calls may read and
    //    mutate arbitrary memory bytes.
    let mem_key = format!("{}:{}", sanitize(&key), sort_key);
    let mem_uf = if let Some(n) = ctx.call_mem_uf_decls.get(&mem_key) {
        n.clone()
    } else {
        let name = format!("call_mem_{}_{}", sanitize(&key), sort_key);
        ctx.declare_uf(&name, &mem_arg_sorts, MEM_SORT);
        ctx.call_mem_uf_decls.insert(mem_key, name.clone());
        name
    };
    let mut mem_app_args: Vec<&str> = vec![pre_mem.as_str()];
    mem_app_args.extend(arg_vals.iter().map(|a| a.term.as_str()));
    *mem = ctx.bind_mem_arr(format!("({} {})", mem_uf, mem_app_args.join(" ")));

    Ok(out)
}

fn clz_expr(term: &str, w: u32, lits: &dyn Fn(u128) -> String) -> String {
    let mut expr = lits(w as u128);
    for i in 0..w {
        let bit = format!("((_ extract {i} {i}) {term})");
        let count = lits((w - 1 - i) as u128);
        expr = format!("(ite (= {bit} #b1) {count} {expr})");
    }
    expr
}

fn ctz_expr(term: &str, w: u32, lits: &dyn Fn(u128) -> String) -> String {
    let mut expr = lits(w as u128);
    for i in (0..w).rev() {
        let bit = format!("((_ extract {i} {i}) {term})");
        let count = lits(i as u128);
        expr = format!("(ite (= {bit} #b1) {count} {expr})");
    }
    expr
}

fn popcnt_expr(ctx: &mut SmtCtx, term: &str, w: u32) -> String {
    let mut acc: Option<String> = None;
    let one = ctx.bv_lit(1, w);
    let zero = ctx.bv_lit(0, w);
    for i in 0..w {
        let bit = format!("((_ extract {i} {i}) {term})");
        let bit_bv = ctx.bind_bv(w, format!("(ite (= {bit} #b1) {one} {zero})"));
        acc = Some(match acc {
            None => bit_bv,
            Some(prev) => ctx.bind_bv(w, format!("(bvadd {prev} {bit_bv})")),
        });
    }
    acc.unwrap_or(zero)
}

fn signed_div_trap(ctx: &mut SmtCtx, a: &SymVal, b: &SymVal, _is_rem: bool) -> Option<String> {
    let w = b.width;
    if let Some(bc) = bv_const_value(&b.term, w) {
        if bc == 0 {
            return Some("true".into());
        }
        if bc != mask_width(u128::MAX, w) {
            return Some("false".into());
        }
        let min_val = ctx.bv_lit(1u128 << (w - 1), w);
        let cond = ctx.bind_bool(format!("(= {} {min_val})", a.term));
        return Some(cond);
    }
    let zero = ctx.bv_lit(0, w);
    let minus_one = ctx.bv_lit(u128::MAX, w);
    let min_val = ctx.bv_lit(1u128 << (w - 1), w);
    let b_zero = ctx.bind_bool(format!("(= {} {zero})", b.term));
    let b_neg1 = ctx.bind_bool(format!("(= {} {minus_one})", b.term));
    let a_min = ctx.bind_bool(format!("(= {} {min_val})", a.term));
    let ovf = ctx.and_bool(&a_min, &b_neg1);
    Some(ctx.or_bool(&b_zero, &ovf))
}

fn mem_byte_addr(ctx: &mut SmtCtx, addr: &str, offset: usize) -> String {
    if offset == 0 {
        addr.to_string()
    } else {
        let lit = ctx.bv_lit(offset as u128, 64);
        ctx.bind_bv(64, format!("(bvadd {addr} {lit})"))
    }
}

fn mem_access_valid(ctx: &mut SmtCtx, pred: &str, byte_addrs: &[String]) -> String {
    ctx.declare_uf(pred, &["(_ BitVec 64)".to_string()], "Bool");
    let mut terms = Vec::new();
    for a in byte_addrs {
        terms.push(ctx.bind_bool(format!("({pred} {a})")));
    }
    ctx.and_many(&terms)
}

fn mem_store_bytes(
    ctx: &mut SmtCtx,
    mem_old: &str,
    byte_addrs: &[String],
    value_term: &str,
    value_width: u32,
) -> Result<String, SmtError> {
    let total_bits = byte_addrs.len() as u32 * 8;
    if value_width != total_bits {
        return Err(SmtError::Clif(format!(
            "store value width {value_width} does not match {} bytes",
            byte_addrs.len()
        )));
    }
    let mut cur = mem_old.to_string();
    for (i, addr) in byte_addrs.iter().enumerate() {
        let byte = if value_width == 8 {
            value_term.to_string()
        } else {
            format!("((_ extract {} {}) {value_term})", 8 * i + 7, 8 * i)
        };
        cur = ctx.bind_mem_arr(format!("(store {cur} {addr} {byte})"));
    }
    Ok(cur)
}

fn mem_load_bytes(
    ctx: &mut SmtCtx,
    mem: &str,
    byte_addrs: &[String],
    result_width: u32,
    signed: bool,
) -> String {
    let total_bits = byte_addrs.len() as u32 * 8;
    let mut bytes = Vec::new();
    for addr in byte_addrs {
        let b = ctx.bind_bv(8, format!("(select {mem} {addr})"));
        bytes.push(b);
    }
    let raw = if bytes.len() == 1 {
        bytes[0].clone()
    } else {
        let mut expr = bytes[0].clone();
        for b in bytes.iter().skip(1) {
            expr = format!("(concat {b} {expr})");
        }
        ctx.bind_bv(total_bits, expr)
    };
    if result_width == total_bits {
        raw
    } else if result_width > total_bits {
        let ext = result_width - total_bits;
        let op = if signed {
            "sign_extend"
        } else {
            "zero_extend"
        };
        ctx.bind_bv(result_width, format!("((_ {op} {ext}) {raw})"))
    } else {
        ctx.bind_bv(
            result_width,
            format!("((_ extract {} 0) {raw})", result_width - 1),
        )
    }
}

fn memory_width_bytes(op: &str, ty_width: u32) -> Result<(u32, bool), String> {
    match op {
        "uload8" => Ok((1, false)),
        "sload8" => Ok((1, true)),
        "uload16" => Ok((2, false)),
        "sload16" => Ok((2, true)),
        "uload32" => Ok((4, false)),
        "sload32" => Ok((4, true)),
        "load" => {
            if ty_width == 0 || ty_width % 8 != 0 || ty_width > 128 {
                Err(format!("unsupported load width i{ty_width}"))
            } else {
                Ok((ty_width / 8, false))
            }
        }
        _ => Err(format!("unsupported memory op '{op}'")),
    }
}

fn eval_instr(
    ctx: &mut SmtCtx,
    func: &ClifFunction,
    env: &mut HashMap<String, SymVal>,
    aliases: &HashMap<String, String>,
    mem: &mut String,
    trace: &mut TraceState,
    instr: &ClifInstr,
) -> Result<Option<String>, SmtError> {
    let op = instr.op.as_str();
    let get = |name: &str, env: &HashMap<String, SymVal>| -> Result<SymVal, SmtError> {
        resolve_val(name, env, aliases)
    };
    match op {
        "iconst" | "bconst" => {
            let width = instr.ty.map(|t| t.width).unwrap_or(64);
            let imm = instr.imm.as_deref().unwrap_or("0").trim();
            let val: i128 = if op == "bconst" {
                match imm {
                    "true" | "1" => 1,
                    "false" | "0" => 0,
                    _ => parse_int_literal(imm).map_err(SmtError::Clif)?,
                }
            } else {
                parse_int_literal(imm).map_err(SmtError::Clif)?
            };
            let v = ctx.bv_lit_i128(val, width);
            if let Some(d) = instr.dests.first() {
                env.insert(d.clone(), SymVal::new(width, v));
            }
            Ok(None)
        }
        "iadd" | "isub" | "imul" | "band" | "bor" | "bxor" | "sdiv" | "udiv" | "srem"
        | "urem" | "ishl" | "ushr" | "sshr" => {
            if instr.operands.len() < 2 {
                return Err(SmtError::Clif(format!(
                    "operator {op} expects 2 operands: {}",
                    instr.raw
                )));
            }
            let a = get(&instr.operands[0], env)?;
            let b = get(&instr.operands[1], env)?;
            let w = instr.ty.map(|t| t.width).unwrap_or(a.width);
            if a.width != w || b.width != w {
                return Err(SmtError::Clif(format!(
                    "width mismatch in {op}: {}/{}/{} ({})",
                    a.width, b.width, w, instr.raw
                )));
            }
            let dest = instr.dests.first().cloned();
            let term = match op {
                "iadd" => ctx.bind_bv(w, format!("(bvadd {} {})", a.term, b.term)),
                "isub" => ctx.bind_bv(w, format!("(bvsub {} {})", a.term, b.term)),
                "imul" => ctx.bind_bv(w, format!("(bvmul {} {})", a.term, b.term)),
                "band" => ctx.bind_bv(w, format!("(bvand {} {})", a.term, b.term)),
                "bor" => ctx.bind_bv(w, format!("(bvor {} {})", a.term, b.term)),
                "bxor" => ctx.bind_bv(w, format!("(bvxor {} {})", a.term, b.term)),
                "ishl" | "ushr" | "sshr" => {
                    let mask = ctx.bv_lit((w - 1) as u128, w);
                    let sh = ctx.bind_bv(w, format!("(bvand {} {mask})", b.term));
                    match op {
                        "ishl" => ctx.bind_bv(w, format!("(bvshl {} {sh})", a.term)),
                        "ushr" => ctx.bind_bv(w, format!("(bvlshr {} {sh})", a.term)),
                        _ => ctx.bind_bv(w, format!("(bvashr {} {sh})", a.term)),
                    }
                }
                "sdiv" => {
                    let res = ctx.bind_bv(w, format!("(bvsdiv {} {})", a.term, b.term));
                    if let Some(d) = dest {
                        env.insert(d, SymVal::new(w, res));
                    }
                    return Ok(signed_div_trap(ctx, &a, &b, false));
                }
                "srem" => {
                    let res = ctx.bind_bv(w, format!("(bvsrem {} {})", a.term, b.term));
                    if let Some(d) = dest {
                        env.insert(d, SymVal::new(w, res));
                    }
                    return Ok(signed_div_trap(ctx, &a, &b, true));
                }
                "udiv" | "urem" => {
                    let expr = if op == "udiv" {
                        format!("(bvudiv {} {})", a.term, b.term)
                    } else {
                        format!("(bvurem {} {})", a.term, b.term)
                    };
                    let res = ctx.bind_bv(w, expr);
                    if let Some(d) = dest {
                        env.insert(d, SymVal::new(w, res));
                    }
                    let zero = ctx.bv_lit(0, w);
                    let tc = if bv_const_value(&b.term, w) == Some(0) {
                        "true".to_string()
                    } else if bv_const_value(&b.term, w).is_some() {
                        "false".to_string()
                    } else {
                        ctx.bind_bool(format!("(= {} {zero})", b.term))
                    };
                    return Ok(Some(tc));
                }
                _ => {
                    return Err(SmtError::Clif(format!(
                        "unsupported CLIF instruction '{op}': {}",
                        instr.raw
                    )))
                }
            };
            if let Some(d) = dest {
                env.insert(d, SymVal::new(w, term));
            }
            Ok(None)
        }
        "ineg" | "bnot" | "clz" | "ctz" | "popcnt" => {
            let a = get(
                instr.operands.first().ok_or_else(|| {
                    SmtError::Clif(format!("{op} missing operand: {}", instr.raw))
                })?,
                env,
            )?;
            let w = instr.ty.map(|t| t.width).unwrap_or(a.width);
            if a.width != w {
                return Err(SmtError::Clif(format!(
                    "width mismatch in {op}: {} vs {} ({})",
                    a.width, w, instr.raw
                )));
            }
            let term = match op {
                "ineg" => ctx.bind_bv(w, format!("(bvneg {})", a.term)),
                "bnot" => ctx.bind_bv(w, format!("(bvnot {})", a.term)),
                "clz" => {
                    let lits = |v: u128| ctx.bv_lit(v, w);
                    let expr = clz_expr(&a.term, w, &lits);
                    ctx.bind_bv(w, expr)
                }
                "ctz" => {
                    let lits = |v: u128| ctx.bv_lit(v, w);
                    let expr = ctz_expr(&a.term, w, &lits);
                    ctx.bind_bv(w, expr)
                }
                "popcnt" => popcnt_expr(ctx, &a.term, w),
                _ => {
                    return Err(SmtError::Clif(format!(
                        "unsupported CLIF instruction '{op}': {}",
                        instr.raw
                    )))
                }
            };
            if let Some(d) = instr.dests.first() {
                env.insert(d.clone(), SymVal::new(w, term));
            }
            Ok(None)
        }
        "ireduce" | "uextend" | "sextend" | "bitcast" => {
            let a = get(
                instr.operands.first().ok_or_else(|| {
                    SmtError::Clif(format!("{op} missing operand: {}", instr.raw))
                })?,
                env,
            )?;
            let w = instr.ty.map(|t| t.width).unwrap_or(a.width);
            let term = match op {
                "ireduce" => {
                    if a.width <= w {
                        a.term.clone()
                    } else {
                        ctx.bind_bv(w, format!("((_ extract {} 0) {})", w - 1, a.term))
                    }
                }
                "uextend" => {
                    if a.width < w {
                        ctx.bind_bv(
                            w,
                            format!("((_ zero_extend {}) {})", w - a.width, a.term),
                        )
                    } else if a.width == w {
                        a.term.clone()
                    } else {
                        ctx.bind_bv(w, format!("((_ extract {} 0) {})", w - 1, a.term))
                    }
                }
                "sextend" => {
                    if a.width < w {
                        ctx.bind_bv(
                            w,
                            format!("((_ sign_extend {}) {})", w - a.width, a.term),
                        )
                    } else if a.width == w {
                        a.term.clone()
                    } else {
                        ctx.bind_bv(w, format!("((_ extract {} 0) {})", w - 1, a.term))
                    }
                }
                "bitcast" => {
                    if a.width != w {
                        return Err(SmtError::Clif(format!(
                            "bitcast width mismatch {} -> {} ({})",
                            a.width, w, instr.raw
                        )));
                    }
                    a.term.clone()
                }
                _ => {
                    return Err(SmtError::Clif(format!(
                        "unsupported CLIF instruction '{op}': {}",
                        instr.raw
                    )))
                }
            };
            if let Some(d) = instr.dests.first() {
                env.insert(d.clone(), SymVal::new(w, term));
            }
            Ok(None)
        }
        "icmp" => {
            if instr.operands.len() != 2 {
                return Err(SmtError::Clif(format!(
                    "icmp expects 2 operands: {}",
                    instr.raw
                )));
            }
            let a = get(&instr.operands[0], env)?;
            let b = get(&instr.operands[1], env)?;
            let w = instr.ty.map(|t| t.width).unwrap_or(a.width);
            if a.width != w || b.width != w {
                return Err(SmtError::Clif(format!(
                    "icmp width mismatch {}/{}/{} ({})",
                    a.width, b.width, w, instr.raw
                )));
            }
            let cc = instr.cc.as_deref().unwrap_or("eq");
            let cond_expr = match cc {
                "eq" => format!("(= {} {})", a.term, b.term),
                "ne" => format!("(not (= {} {}))", a.term, b.term),
                "slt" => format!("(bvslt {} {})", a.term, b.term),
                "sle" => format!("(bvsle {} {})", a.term, b.term),
                "sgt" => format!("(bvsgt {} {})", a.term, b.term),
                "sge" => format!("(bvsge {} {})", a.term, b.term),
                "ult" => format!("(bvult {} {})", a.term, b.term),
                "ule" => format!("(bvule {} {})", a.term, b.term),
                "ugt" => format!("(bvugt {} {})", a.term, b.term),
                "uge" => format!("(bvuge {} {})", a.term, b.term),
                _ => {
                    return Err(SmtError::Clif(format!(
                        "unsupported icmp condition '{cc}' in {}",
                        instr.raw
                    )))
                }
            };
            let cond = ctx.bind_bool(cond_expr);
            let one = ctx.bv_lit(1, 8);
            let zero = ctx.bv_lit(0, 8);
            let res = ctx.bind_bv(8, format!("(ite {cond} {one} {zero})"));
            if let Some(d) = instr.dests.first() {
                env.insert(d.clone(), SymVal::new(8, res));
            }
            Ok(None)
        }
        "select" | "select_spectre_guard" => {
            if instr.operands.len() < 3 {
                return Err(SmtError::Clif(format!(
                    "select expects 3 operands: {}",
                    instr.raw
                )));
            }
            let c = get(&instr.operands[0], env)?;
            let t = get(&instr.operands[1], env)?;
            let e = get(&instr.operands[2], env)?;
            if t.width != e.width {
                return Err(SmtError::Clif(format!(
                    "select branch type mismatch {}/{} ({})",
                    t.width, e.width, instr.raw
                )));
            }
            let cbool = ctx.truthy(&c);
            let res = ctx.ite_bv(t.width, &cbool, &t.term, &e.term);
            if let Some(d) = instr.dests.first() {
                env.insert(d.clone(), SymVal::new(t.width, res));
            }
            Ok(None)
        }
        "sadd_overflow" | "ssub_overflow" | "smul_overflow" | "uadd_overflow"
        | "usub_overflow" | "umul_overflow" => {
            if instr.operands.len() != 2 {
                return Err(SmtError::Clif(format!(
                    "{op} expects 2 operands: {}",
                    instr.raw
                )));
            }
            let a = get(&instr.operands[0], env)?;
            let b = get(&instr.operands[1], env)?;
            let w = instr.ty.map(|t| t.width).unwrap_or(a.width);
            if a.width != w || b.width != w {
                return Err(SmtError::Clif(format!(
                    "{op} width mismatch {}/{}/{} ({})",
                    a.width, b.width, w, instr.raw
                )));
            }
            let (res_expr, ovf_expr) = match op {
                "sadd_overflow" => {
                    let r = ctx.bind_bv(w, format!("(bvadd {} {})", a.term, b.term));
                    let zero = ctx.bv_lit(0, w);
                    let ovf = format!(
                        "(or (and (bvslt {} {zero}) (bvslt {} {zero}) (bvsge {r} {zero})) \
                              (and (bvsge {} {zero}) (bvsge {} {zero}) (bvslt {r} {zero})))",
                        a.term, b.term, a.term, b.term
                    );
                    (r, ovf)
                }
                "ssub_overflow" => {
                    let r = ctx.bind_bv(w, format!("(bvsub {} {})", a.term, b.term));
                    let zero = ctx.bv_lit(0, w);
                    let ovf = format!(
                        "(or (and (bvslt {} {zero}) (bvsge {} {zero}) (bvsge {r} {zero})) \
                              (and (bvsge {} {zero}) (bvslt {} {zero}) (bvslt {r} {zero})))",
                        a.term, b.term, a.term, b.term
                    );
                    (r, ovf)
                }
                "smul_overflow" => {
                    let r = ctx.bind_bv(w, format!("(bvmul {} {})", a.term, b.term));
                    let wide = format!(
                        "(bvmul ((_ sign_extend {w}) {}) ((_ sign_extend {w}) {}))",
                        a.term, b.term
                    );
                    let wide = ctx.bind_bv(2 * w, wide);
                    let back = ctx.bind_bv(2 * w, format!("((_ sign_extend {w}) {r})"));
                    let ovf = format!("(not (= {wide} {back}))");
                    (r, ovf)
                }
                "uadd_overflow" => {
                    let r = ctx.bind_bv(w, format!("(bvadd {} {})", a.term, b.term));
                    let wide = ctx.bind_bv(
                        2 * w,
                        format!(
                            "(bvadd ((_ zero_extend {w}) {}) ((_ zero_extend {w}) {}))",
                            a.term, b.term
                        ),
                    );
                    let back = ctx.bind_bv(2 * w, format!("((_ zero_extend {w}) {r})"));
                    let ovf = format!("(not (= {wide} {back}))");
                    (r, ovf)
                }
                "usub_overflow" => {
                    let r = ctx.bind_bv(w, format!("(bvsub {} {})", a.term, b.term));
                    let ovf = format!("(bvult {} {})", a.term, b.term);
                    (r, ovf)
                }
                "umul_overflow" => {
                    let r = ctx.bind_bv(w, format!("(bvmul {} {})", a.term, b.term));
                    let wide = ctx.bind_bv(
                        2 * w,
                        format!(
                            "(bvmul ((_ zero_extend {w}) {}) ((_ zero_extend {w}) {}))",
                            a.term, b.term
                        ),
                    );
                    let back = ctx.bind_bv(2 * w, format!("((_ zero_extend {w}) {r})"));
                    let ovf = format!("(not (= {wide} {back}))");
                    (r, ovf)
                }
                _ => {
                    return Err(SmtError::Clif(format!(
                        "unsupported CLIF instruction '{op}': {}",
                        instr.raw
                    )))
                }
            };
            let ovf_bool = ctx.bind_bool(ovf_expr);
            let one = ctx.bv_lit(1, 8);
            let zero = ctx.bv_lit(0, 8);
            let ovf_bv = ctx.bind_bv(8, format!("(ite {ovf_bool} {one} {zero})"));
            if let Some(d) = instr.dests.first() {
                env.insert(d.clone(), SymVal::new(w, res_expr));
            }
            if let Some(d) = instr.dests.get(1) {
                env.insert(d.clone(), SymVal::new(8, ovf_bv));
            }
            Ok(None)
        }
        "load" | "uload8" | "uload16" | "uload32" | "sload8" | "sload16" | "sload32" => {
            let result_w = instr
                .ty
                .map(|t| t.width)
                .ok_or_else(|| SmtError::Clif(format!("load missing width: {}", instr.raw)))?;
            let raw_addr = instr
                .mem_addr
                .as_deref()
                .ok_or_else(|| SmtError::Clif(format!("load missing address: {}", instr.raw)))?;
            let (byte_w, signed) = memory_width_bytes(op, result_w).map_err(SmtError::Clif)?;
            let addr = eval_addr(ctx, raw_addr, env, aliases)?;
            let byte_addrs: Vec<String> = (0..byte_w as usize)
                .map(|i| mem_byte_addr(ctx, &addr, i))
                .collect();
            let mem_cur = mem.clone();
            let val = mem_load_bytes(ctx, &mem_cur, &byte_addrs, result_w, signed);
            if let Some(d) = instr.dests.first() {
                env.insert(d.clone(), SymVal::new(result_w, val));
            }
            if instr.flags.iter().any(|f| f == "notrap") {
                Ok(None)
            } else {
                let valid = mem_access_valid(ctx, "mem_valid_read", &byte_addrs);
                Ok(Some(ctx.not_bool(&valid)))
            }
        }
        "store" | "istore8" | "istore16" | "istore32" | "istore64" => {
            let val_name = instr
                .store_val
                .as_deref()
                .ok_or_else(|| SmtError::Clif(format!("store missing value: {}", instr.raw)))?;
            let raw_addr = instr
                .mem_addr
                .as_deref()
                .ok_or_else(|| SmtError::Clif(format!("store missing address: {}", instr.raw)))?;
            let v = get(val_name, env)?;
            let byte_w = match instr.ty {
                Some(t) => {
                    if t.width == 0 || t.width % 8 != 0 || t.width > 128 {
                        return Err(SmtError::Clif(format!(
                            "unsupported store width i{} in {}",
                            t.width, instr.raw
                        )));
                    }
                    t.width / 8
                }
                None => {
                    if v.width == 0 || v.width % 8 != 0 || v.width > 128 {
                        return Err(SmtError::Clif(format!(
                            "unsupported store value width i{} in {}",
                            v.width, instr.raw
                        )));
                    }
                    v.width / 8
                }
            };
            let total_bits = byte_w * 8;
            let value_term = if v.width == total_bits {
                v.term.clone()
            } else if v.width > total_bits {
                ctx.bind_bv(
                    total_bits,
                    format!("((_ extract {} 0) {})", total_bits - 1, v.term),
                )
            } else {
                ctx.bind_bv(
                    total_bits,
                    format!("((_ zero_extend {}) {})", total_bits - v.width, v.term),
                )
            };
            let addr = eval_addr(ctx, raw_addr, env, aliases)?;
            let byte_addrs: Vec<String> = (0..byte_w as usize)
                .map(|i| mem_byte_addr(ctx, &addr, i))
                .collect();
            let mem_old = mem.clone();
            let stored = mem_store_bytes(ctx, &mem_old, &byte_addrs, &value_term, total_bits)?;
            if instr.flags.iter().any(|f| f == "notrap") {
                *mem = stored;
                Ok(None)
            } else {
                let valid = mem_access_valid(ctx, "mem_valid_write", &byte_addrs);
                let new_mem = if valid == "true" {
                    stored
                } else if valid == "false" {
                    mem_old
                } else {
                    ctx.bind_mem_arr(format!("(ite {valid} {stored} {mem_old})"))
                };
                *mem = new_mem;
                Ok(Some(ctx.not_bool(&valid)))
            }
        }
        "call" => {
            let callee = instr
                .callee
                .as_deref()
                .ok_or_else(|| SmtError::Clif(format!("call missing callee: {}", instr.raw)))?;
            let mut arg_vals = Vec::new();
            for a in &instr.operands {
                arg_vals.push(get(a, env)?);
            }
            let ret_types = call_return_types(func, callee, instr.dests.len())?;
            if ret_types.len() != instr.dests.len() {
                return Err(SmtError::Clif(format!(
                    "call return count mismatch in {} (sig has {}, dests {})",
                    instr.raw,
                    ret_types.len(),
                    instr.dests.len()
                )));
            }
            let results =
                emit_call_with_trace(ctx, func, callee, &arg_vals, &ret_types, mem, trace)?;
            for (i, rv) in results.into_iter().enumerate() {
                if let Some(d) = instr.dests.get(i) {
                    env.insert(d.clone(), rv);
                }
            }
            Ok(None)
        }
        "symbol_value" => {
            let gv = instr
                .operands
                .first()
                .cloned()
                .unwrap_or_else(|| "gv0".to_string());
            let sym = func
                .globals
                .get(&gv)
                .cloned()
                .unwrap_or_else(|| gv.clone());
            let width = instr.ty.map(|t| t.width).unwrap_or(64);
            let name = format!("clif_glob_{}", sanitize(&sym));
            ctx.declare_bv(&name, width);
            if let Some(d) = instr.dests.first() {
                env.insert(d.clone(), SymVal::new(width, name));
            }
            Ok(None)
        }
        "get_stack_pointer" => {
            let width = instr.ty.map(|t| t.width).unwrap_or(64);
            let name = format!("clif_stack_ptr_{width}");
            ctx.declare_bv(&name, width);
            if let Some(d) = instr.dests.first() {
                env.insert(d.clone(), SymVal::new(width, name));
            }
            Ok(None)
        }
        "stack_addr" => {
            let raw = instr
                .operands
                .first()
                .cloned()
                .unwrap_or_else(|| "ss0".to_string());
            let (base, off) = parse_addr_expr(&raw).map_err(SmtError::Clif)?;
            let width = instr.ty.map(|t| t.width).unwrap_or(64);
            let base_name = format!("clif_stack_slot_{}", sanitize(&base));
            ctx.declare_bv(&base_name, width);
            let term = if off == 0 {
                base_name
            } else {
                let lit = ctx.bv_lit(off as u128, width);
                ctx.bind_bv(width, format!("(bvadd {base_name} {lit})"))
            };
            if let Some(d) = instr.dests.first() {
                env.insert(d.clone(), SymVal::new(width, term));
            }
            Ok(None)
        }
        _ => Err(SmtError::Clif(format!(
            "unsupported CLIF instruction '{op}': {}",
            instr.raw
        ))),
    }
}

fn call_return_types(
    func: &ClifFunction,
    callee: &str,
    dest_count: usize,
) -> Result<Vec<ValType>, SmtError> {
    if let Some(decl) = func.fns.get(callee) {
        if let Some(sig_name) = &decl.sig {
            if let Some(sig) = func.sigs.get(sig_name) {
                return Ok(sig.returns.clone());
            }
        }
    }
    if dest_count == 0 {
        Ok(Vec::new())
    } else {
        Ok(vec![ValType::i64(); dest_count])
    }
}

fn function_call_return_types(
    func: &ClifFunction,
    callee: &str,
) -> Result<Vec<ValType>, SmtError> {
    if let Some(decl) = func.fns.get(callee) {
        if let Some(sig_name) = &decl.sig {
            if let Some(sig) = func.sigs.get(sig_name) {
                if sig.returns.len() == func.returns.len() {
                    return Ok(sig.returns.clone());
                }
            }
        }
    }
    Ok(func.returns.clone())
}

// ---------------------------------------------------------------------------
// CFG analysis and path-merged symbolic execution
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
struct CfgAnalysis {
    reachable: HashSet<u32>,
    headers: HashSet<u32>,
    has_cycle: bool,
}

fn terminator_targets(t: &ClifTerm) -> Vec<u32> {
    match t {
        ClifTerm::Jump { target } => vec![target.block],
        ClifTerm::Brif { then_t, else_t, .. } => vec![then_t.block, else_t.block],
        _ => Vec::new(),
    }
}

fn block_successors(func: &ClifFunction, block_id: u32) -> Result<Vec<u32>, SmtError> {
    let pos = *func
        .block_by_id
        .get(&block_id)
        .ok_or_else(|| SmtError::Clif(format!("unknown block{block_id}")))?;
    let mut succ = Vec::new();
    if let Some(t) = &func.blocks[pos].term {
        for v in terminator_targets(t) {
            if func.block_by_id.contains_key(&v) {
                succ.push(v);
            }
        }
    }
    Ok(succ)
}

/// Iterative DFS (explicit work stack) with hard work/node budgets.
fn analyze_cfg(func: &ClifFunction) -> Result<CfgAnalysis, SmtError> {
    let mut headers = HashSet::new();
    let mut reachable = HashSet::new();
    let mut state: HashMap<u32, u8> = HashMap::new();
    if !func.block_by_id.contains_key(&func.entry_block) {
        return Err(SmtError::Clif(format!(
            "missing entry block{}",
            func.entry_block
        )));
    }
    let entry = func.entry_block;
    state.insert(entry, 1);
    reachable.insert(entry);
    let mut stack: Vec<(u32, Vec<u32>, usize)> = Vec::new();
    stack.push((entry, block_successors(func, entry)?, 0));
    let mut work = 0usize;
    while let Some((u, succ, idx)) = stack.last_mut() {
        work = work.saturating_add(1);
        if work > MAX_CFG_ANALYSIS_WORK {
            return Err(budget_err(format!(
                "CFG analysis exceeded {MAX_CFG_ANALYSIS_WORK} work units"
            )));
        }
        let u = *u;
        if *idx < succ.len() {
            let v = succ[*idx];
            *idx += 1;
            match state.get(&v).copied().unwrap_or(0) {
                0 => {
                    if reachable.len() >= MAX_CFG_BLOCKS {
                        return Err(budget_err(format!(
                            "CFG analysis exceeds {MAX_CFG_BLOCKS} reachable blocks"
                        )));
                    }
                    state.insert(v, 1);
                    reachable.insert(v);
                    let next = block_successors(func, v)?;
                    stack.push((v, next, 0));
                }
                1 => {
                    headers.insert(v);
                }
                _ => {}
            }
        } else {
            state.insert(u, 2);
            stack.pop();
        }
    }
    let has_cycle = !headers.is_empty();
    Ok(CfgAnalysis {
        reachable,
        headers,
        has_cycle,
    })
}

#[derive(Clone, Debug)]
struct EdgeOutcome {
    target: u32,
    cond: String,
    params: Vec<SymVal>,
    mem: String,
    trace: TraceState,
}

#[derive(Clone, Debug)]
struct TermPath {
    cond: String,
    trapped: bool,
    ret_vals: Vec<SymVal>,
    mem: String,
    trace: TraceState,
}

#[derive(Clone, Debug, Default)]
struct RunOutcome {
    edges: Vec<EdgeOutcome>,
    terms: Vec<TermPath>,
}

#[derive(Clone)]
struct IncomingEdge {
    cond: String,
    params: Vec<SymVal>,
    mem: String,
    trace: TraceState,
}

fn zero_ret_vals(ctx: &SmtCtx, rets: &[ValType]) -> Vec<SymVal> {
    rets.iter()
        .map(|t| SymVal::new(t.width, ctx.bv_lit(0, t.width)))
        .collect()
}

fn merge_bv_pairs(
    ctx: &mut SmtCtx,
    width: u32,
    pairs: &[(String, SymVal)],
) -> Result<SymVal, SmtError> {
    let active: Vec<(String, SymVal)> = pairs
        .iter()
        .filter(|(c, _)| c != "false")
        .cloned()
        .collect();
    let Some((_, last)) = active.last() else {
        return Ok(SymVal::new(width, ctx.bv_lit(0, width)));
    };
    let mut res = last.clone();
    for (c, v) in active[..active.len() - 1].iter().rev() {
        if v.width != width || res.width != width {
            return Err(SmtError::Clif(format!(
                "merge width mismatch: {} / {} / expected {}",
                v.width, res.width, width
            )));
        }
        let term = ctx.ite_bv(width, c, &v.term, &res.term);
        res = SymVal::new(width, term);
    }
    if res.width != width {
        return Err(SmtError::Clif(format!(
            "merge width mismatch: {} / expected {}",
            res.width, width
        )));
    }
    Ok(res)
}

fn merge_arr_pairs_sort(
    ctx: &mut SmtCtx,
    sort: &str,
    zero: &str,
    pairs: &[(String, String)],
) -> String {
    let active: Vec<(String, String)> = pairs
        .iter()
        .filter(|(c, _)| c != "false")
        .cloned()
        .collect();
    let Some((_, last)) = active.last() else {
        return ctx.bind_arr_sort(sort, zero, zero.to_string());
    };
    let mut res = last.clone();
    for (c, v) in active[..active.len() - 1].iter().rev() {
        res = ctx.ite_arr_sort(sort, zero, c, v, &res);
    }
    res
}

fn merge_mem_arr_pairs(ctx: &mut SmtCtx, pairs: &[(String, String)]) -> String {
    merge_arr_pairs_sort(ctx, MEM_SORT, MEM_ZERO, pairs)
}

fn merge_trace_arr_pairs(ctx: &mut SmtCtx, pairs: &[(String, String)]) -> String {
    merge_arr_pairs_sort(ctx, TRACE_SORT, TRACE_ZERO, pairs)
}

fn merge_traces(ctx: &mut SmtCtx, pairs: &[(String, TraceState)]) -> TraceState {
    let active: Vec<(String, TraceState)> = pairs
        .iter()
        .filter(|(c, _)| c != "false")
        .cloned()
        .collect();
    if active.is_empty() {
        return ctx.empty_trace();
    }
    let len_pairs: Vec<(String, SymVal)> = active
        .iter()
        .map(|(c, t)| (c.clone(), SymVal::new(64, t.len.clone())))
        .collect();
    let len = merge_bv_pairs(ctx, 64, &len_pairs)
        .map(|v| v.term)
        .unwrap_or_else(|_| ctx.bv_lit(0, 64));
    let ops_pairs: Vec<(String, String)> = active
        .iter()
        .map(|(c, t)| (c.clone(), t.ops.clone()))
        .collect();
    let ops = merge_trace_arr_pairs(ctx, &ops_pairs);
    let nargs = active
        .last()
        .map(|(_, t)| t.args.len())
        .unwrap_or(0);
    let mut args = Vec::new();
    for j in 0..nargs {
        let ap: Vec<(String, String)> = active
            .iter()
            .map(|(c, t)| {
                (
                    c.clone(),
                    t.args.get(j).cloned().unwrap_or_else(|| t.ops.clone()),
                )
            })
            .collect();
        args.push(merge_trace_arr_pairs(ctx, &ap));
    }
    let mems_pairs: Vec<(String, String)> = active
        .iter()
        .map(|(c, t)| (c.clone(), t.mems.clone()))
        .collect();
    let mems = merge_arr_pairs_sort(ctx, TRACE_MEM_SORT, TRACE_MEM_ZERO, &mems_pairs);
    TraceState {
        len,
        ops,
        args,
        mems,
    }
}

fn topo_order_with_cutpoints(
    func: &ClifFunction,
    start: u32,
    cutpoints: &HashSet<u32>,
) -> Result<Vec<u32>, SmtError> {
    if !func.block_by_id.contains_key(&start) {
        return Err(SmtError::Clif(format!("edge to unknown block{start}")));
    }
    let filter_succ = |u: u32| -> Result<Vec<u32>, SmtError> {
        block_successors(func, u).map(|succ| {
            succ.into_iter()
                .filter(|v| !cutpoints.contains(v))
                .collect()
        })
    };
    let mut state: HashMap<u32, u8> = HashMap::new();
    let mut order = Vec::new();
    let mut stack: Vec<(u32, Vec<u32>, usize)> = Vec::new();
    state.insert(start, 1);
    stack.push((start, filter_succ(start)?, 0));
    let mut work = 0usize;
    while let Some((u, succ, idx)) = stack.last_mut() {
        work = work.saturating_add(1);
        if work > MAX_CFG_ANALYSIS_WORK {
            return Err(budget_err(format!(
                "topological sort exceeded {MAX_CFG_ANALYSIS_WORK} work units"
            )));
        }
        let u = *u;
        if *idx < succ.len() {
            let v = succ[*idx];
            *idx += 1;
            match state.get(&v).copied().unwrap_or(0) {
                1 => {
                    return Err(SmtError::Clif(
                        "cycle remains after cutpoint removal (unsupported nested/complex loop)"
                            .into(),
                    ))
                }
                2 => {}
                _ => {
                    if order.len() + stack.len() >= MAX_CFG_BLOCKS {
                        return Err(budget_err(format!(
                            "topological sort exceeds {MAX_CFG_BLOCKS} blocks"
                        )));
                    }
                    state.insert(v, 1);
                    let next = filter_succ(v)?;
                    stack.push((v, next, 0));
                }
            }
        } else {
            state.insert(u, 2);
            order.push(u);
            stack.pop();
        }
    }
    order.reverse();
    Ok(order)
}

#[allow(clippy::too_many_arguments)]
fn run_cfg(
    ctx: &mut SmtCtx,
    func: &ClifFunction,
    start_block: u32,
    initial_params: Vec<SymVal>,
    initial_cond: String,
    initial_mem: String,
    initial_trace: TraceState,
    cutpoints: &HashSet<u32>,
    extra_seed: &HashMap<String, SymVal>,
    stop_at_start_cutpoint: bool,
) -> Result<RunOutcome, SmtError> {
    let mut outcome = RunOutcome::default();
    let mut topo = topo_order_with_cutpoints(func, start_block, cutpoints)?;
    if stop_at_start_cutpoint && cutpoints.contains(&start_block) {
        outcome.edges.push(EdgeOutcome {
            target: start_block,
            cond: initial_cond,
            params: initial_params,
            mem: initial_mem,
            trace: initial_trace,
        });
        return Ok(outcome);
    }
    if let Some(pos) = topo.iter().position(|&b| b == start_block) {
        if pos != 0 {
            topo.remove(pos);
            topo.insert(0, start_block);
        }
    }
    let mut incoming: HashMap<u32, Vec<IncomingEdge>> = HashMap::new();
    incoming.insert(
        start_block,
        vec![IncomingEdge {
            cond: if initial_cond.is_empty() {
                "true".into()
            } else {
                initial_cond
            },
            params: initial_params,
            mem: initial_mem,
            trace: initial_trace,
        }],
    );

    let mut env: HashMap<String, SymVal> = HashMap::new();
    for (k, v) in extra_seed {
        env.insert(k.clone(), v.clone());
    }

    for block_id in topo {
        ctx.ensure_budget()?;
        let pos = *func
            .block_by_id
            .get(&block_id)
            .ok_or_else(|| SmtError::Clif(format!("unknown block{block_id}")))?;
        let block = &func.blocks[pos];
        let Some(edges_in) = incoming.remove(&block_id) else {
            continue;
        };
        if edges_in.is_empty() {
            continue;
        }
        let conds: Vec<String> = edges_in.iter().map(|e| e.cond.clone()).collect();
        let live0 = ctx.or_many(&conds);
        if live0 == "false" {
            continue;
        }
        for (pi, (pname, pty)) in block.params.iter().enumerate() {
            let mut pairs = Vec::new();
            for e in &edges_in {
                if e.cond == "false" {
                    continue;
                }
                let v = e.params.get(pi).cloned().ok_or_else(|| {
                    SmtError::Clif(format!(
                        "block{} edge passed {} params, expected {}",
                        block_id,
                        e.params.len(),
                        block.params.len()
                    ))
                })?;
                pairs.push((e.cond.clone(), v));
            }
            let merged = merge_bv_pairs(ctx, pty.width, &pairs)?;
            env.insert(pname.clone(), merged);
        }
        let mem_pairs: Vec<(String, String)> = edges_in
            .iter()
            .filter(|e| e.cond != "false")
            .map(|e| (e.cond.clone(), e.mem.clone()))
            .collect();
        let mut mem = merge_mem_arr_pairs(ctx, &mem_pairs);
        let trace_pairs: Vec<(String, TraceState)> = edges_in
            .iter()
            .filter(|e| e.cond != "false")
            .map(|e| (e.cond.clone(), e.trace.clone()))
            .collect();
        let mut trace = merge_traces(ctx, &trace_pairs);
        let mut live = live0;

        for instr in &block.instrs {
            if live == "false" {
                break;
            }
            ctx.ensure_budget()?;
            let trap = eval_instr(
                ctx,
                func,
                &mut env,
                &func.aliases,
                &mut mem,
                &mut trace,
                instr,
            )?;
            if let Some(tc) = trap {
                if tc != "false" {
                    let trap_cond = ctx.and_bool(&live, &tc);
                    if trap_cond != "false" {
                        outcome.terms.push(TermPath {
                            cond: trap_cond,
                            trapped: true,
                            ret_vals: zero_ret_vals(ctx, &func.returns),
                            mem: mem.clone(),
                            trace: trace.clone(),
                        });
                    }
                    let ntc = ctx.not_bool(&tc);
                    live = ctx.and_bool(&live, &ntc);
                }
            }
        }
        if live == "false" {
            continue;
        }
        let term = block
            .term
            .as_ref()
            .ok_or_else(|| SmtError::Clif(format!("block{block_id} has no terminator")))?;
        match term {
            ClifTerm::Jump { target } => {
                let params = eval_target_args(ctx, func, &env, &func.aliases, target)?;
                if cutpoints.contains(&target.block) {
                    outcome.edges.push(EdgeOutcome {
                        target: target.block,
                        cond: live,
                        params,
                        mem,
                        trace,
                    });
                } else {
                    incoming.entry(target.block).or_default().push(IncomingEdge {
                        cond: live,
                        params,
                        mem,
                        trace,
                    });
                }
            }
            ClifTerm::Brif {
                cond,
                then_t,
                else_t,
            } => {
                let cv = resolve_val(cond, &env, &func.aliases)?;
                let truthy = ctx.truthy(&cv);
                let not_truthy = ctx.not_bool(&truthy);
                let then_cond = ctx.and_bool(&live, &truthy);
                let else_cond = ctx.and_bool(&live, &not_truthy);
                if then_cond != "false" {
                    let params = eval_target_args(ctx, func, &env, &func.aliases, then_t)?;
                    if cutpoints.contains(&then_t.block) {
                        outcome.edges.push(EdgeOutcome {
                            target: then_t.block,
                            cond: then_cond,
                            params,
                            mem: mem.clone(),
                            trace: trace.clone(),
                        });
                    } else {
                        incoming.entry(then_t.block).or_default().push(IncomingEdge {
                            cond: then_cond,
                            params,
                            mem: mem.clone(),
                            trace: trace.clone(),
                        });
                    }
                }
                if else_cond != "false" {
                    let params = eval_target_args(ctx, func, &env, &func.aliases, else_t)?;
                    if cutpoints.contains(&else_t.block) {
                        outcome.edges.push(EdgeOutcome {
                            target: else_t.block,
                            cond: else_cond,
                            params,
                            mem,
                            trace,
                        });
                    } else {
                        incoming.entry(else_t.block).or_default().push(IncomingEdge {
                            cond: else_cond,
                            params,
                            mem,
                            trace,
                        });
                    }
                }
            }
            ClifTerm::Return { vals } => {
                if vals.len() != func.returns.len() {
                    return Err(SmtError::Clif(format!(
                        "block{block_id} returns {} values, signature has {}",
                        vals.len(),
                        func.returns.len()
                    )));
                }
                let mut ret_vals = Vec::new();
                for (i, vn) in vals.iter().enumerate() {
                    let v = resolve_val(vn, &env, &func.aliases)?;
                    let expected = func.returns[i].width;
                    if v.width != expected {
                        return Err(SmtError::Clif(format!(
                            "return value {vn} width {} != expected {}",
                            v.width, expected
                        )));
                    }
                    ret_vals.push(v);
                }
                outcome.terms.push(TermPath {
                    cond: live,
                    trapped: false,
                    ret_vals,
                    mem,
                    trace,
                });
            }
            ClifTerm::Trap { .. } => {
                outcome.terms.push(TermPath {
                    cond: live,
                    trapped: true,
                    ret_vals: zero_ret_vals(ctx, &func.returns),
                    mem,
                    trace,
                });
            }
            ClifTerm::ReturnCall { callee, args, .. } => {
                let mut arg_vals = Vec::new();
                for a in args {
                    arg_vals.push(resolve_val(a, &env, &func.aliases)?);
                }
                let ret_types = function_call_return_types(func, callee)?;
                let results = emit_call_with_trace(
                    ctx,
                    func,
                    callee,
                    &arg_vals,
                    &ret_types,
                    &mut mem,
                    &mut trace,
                )?;
                if results.len() != func.returns.len() {
                    return Err(SmtError::Clif(format!(
                        "return_call results count {} != function returns {}",
                        results.len(),
                        func.returns.len()
                    )));
                }
                let mut ret_vals = Vec::new();
                for (i, rv) in results.into_iter().enumerate() {
                    let expected = func.returns[i].width;
                    if rv.width != expected {
                        return Err(SmtError::Clif(format!(
                            "return_call result width {} != expected {}",
                            rv.width, expected
                        )));
                    }
                    ret_vals.push(rv);
                }
                outcome.terms.push(TermPath {
                    cond: live,
                    trapped: false,
                    ret_vals,
                    mem,
                    trace,
                });
            }
        }
    }
    Ok(outcome)
}

fn eval_target_args(
    _ctx: &mut SmtCtx,
    func: &ClifFunction,
    env: &HashMap<String, SymVal>,
    aliases: &HashMap<String, String>,
    target: &ClifTarget,
) -> Result<Vec<SymVal>, SmtError> {
    let pos = func
        .block_by_id
        .get(&target.block)
        .ok_or_else(|| SmtError::Clif(format!("unknown target block{}", target.block)))?;
    let expected = func.blocks[*pos].params.len();
    if target.args.len() != expected {
        return Err(SmtError::Clif(format!(
            "block{} expects {} params, edge passes {}",
            target.block,
            expected,
            target.args.len()
        )));
    }
    let mut out = Vec::new();
    for (i, a) in target.args.iter().enumerate() {
        let v = resolve_val(a, env, aliases)?;
        let w = func.blocks[*pos].params[i].1.width;
        if v.width != w {
            return Err(SmtError::Clif(format!(
                "edge to block{} arg {i} width {} != expected {}",
                target.block, v.width, w
            )));
        }
        out.push(v);
    }
    Ok(out)
}

#[derive(Clone, Debug)]
struct Summary {
    trap_cond: String,
    normal_cond: String,
    ret_vals: Vec<SymVal>,
    mem: String,
    trace: TraceState,
}

fn summarize_terms(
    ctx: &mut SmtCtx,
    func: &ClifFunction,
    terms: &[TermPath],
) -> Result<Summary, SmtError> {
    let active: Vec<&TermPath> = terms.iter().filter(|t| t.cond != "false").collect();
    if active.is_empty() {
        return Err(SmtError::Clif(
            "symbolic execution produced no terminal paths".into(),
        ));
    }
    let trap_conds: Vec<String> = active
        .iter()
        .filter(|t| t.trapped)
        .map(|t| t.cond.clone())
        .collect();
    let normal_conds: Vec<String> = active
        .iter()
        .filter(|t| !t.trapped)
        .map(|t| t.cond.clone())
        .collect();
    let trap_cond = ctx.or_many(&trap_conds);
    let normal_cond = ctx.or_many(&normal_conds);

    let mut ret_vals = Vec::new();
    for j in 0..func.returns.len() {
        let w = func.returns[j].width;
        let pairs: Vec<(String, SymVal)> = active
            .iter()
            .map(|t| (t.cond.clone(), t.ret_vals[j].clone()))
            .collect();
        ret_vals.push(merge_bv_pairs(ctx, w, &pairs)?);
    }
    let mem_pairs: Vec<(String, String)> = active
        .iter()
        .map(|t| (t.cond.clone(), t.mem.clone()))
        .collect();
    let mem = merge_mem_arr_pairs(ctx, &mem_pairs);
    let trace_pairs: Vec<(String, TraceState)> = active
        .iter()
        .map(|t| (t.cond.clone(), t.trace.clone()))
        .collect();
    let trace = merge_traces(ctx, &trace_pairs);
    Ok(Summary {
        trap_cond,
        normal_cond,
        ret_vals,
        mem,
        trace,
    })
}

// ---------------------------------------------------------------------------
// Z3 runner
// ---------------------------------------------------------------------------

fn run_z3_raw(smt2: &str, z3_bin: &str, timeout_ms: u32) -> Result<(String, String), SmtError> {
    if smt2.len() > MAX_SMT_SCRIPT_BYTES {
        return Err(budget_err(format!(
            "SMT script size {} bytes exceeds {MAX_SMT_SCRIPT_BYTES}",
            smt2.len()
        )));
    }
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
    let status = stdout.lines().next().unwrap_or("").trim().to_string();
    Ok((
        status,
        if stderr.is_empty() {
            stdout
        } else {
            format!("{stdout}\n{stderr}")
        },
    ))
}

fn outcome_from_z3(status: &str, detail: String) -> SmtOutcome {
    if status.starts_with("unsat") {
        SmtOutcome::ProvenEquivalent
    } else if status.starts_with("sat") {
        SmtOutcome::Disproven { model: detail }
    } else {
        SmtOutcome::Unknown { detail }
    }
}

fn check_script(
    ctx: &SmtCtx,
    assertions: &[String],
    z3_bin: &str,
    timeout_ms: u32,
) -> Result<SmtOutcome, SmtError> {
    ctx.ensure_budget()?;
    let script = ctx.script(assertions);
    let (status, detail) = run_z3_raw(&script, z3_bin, timeout_ms)?;
    Ok(outcome_from_z3(&status, detail))
}

fn check_raw_sat(
    ctx: &SmtCtx,
    assertions: &[String],
    z3_bin: &str,
    timeout_ms: u32,
) -> Result<bool, SmtError> {
    ctx.ensure_budget()?;
    let script = ctx.script(assertions);
    let (status, _detail) = run_z3_raw(&script, z3_bin, timeout_ms)?;
    Ok(status.starts_with("sat"))
}

// ---------------------------------------------------------------------------
// Guards, shared setup, validation
// ---------------------------------------------------------------------------

fn validate_signatures(orig: &ClifFunction, cand: &ClifFunction) -> Result<(), SmtError> {
    if orig.params.len() != cand.params.len() {
        return Err(SmtError::Clif(format!(
            "parameter count mismatch: orig has {}, cand has {}",
            orig.params.len(),
            cand.params.len()
        )));
    }
    for (i, (a, b)) in orig.params.iter().zip(cand.params.iter()).enumerate() {
        if a.width != b.width {
            return Err(SmtError::Clif(format!(
                "parameter {i} type mismatch: orig {} bits, cand {} bits",
                a.width, b.width
            )));
        }
    }
    if orig.returns.len() != cand.returns.len() {
        return Err(SmtError::Clif(format!(
            "return count mismatch: orig has {}, cand has {}",
            orig.returns.len(),
            cand.returns.len()
        )));
    }
    for (i, (a, b)) in orig.returns.iter().zip(cand.returns.iter()).enumerate() {
        if a.width != b.width {
            return Err(SmtError::Clif(format!(
                "return {i} type mismatch: orig {} bits, cand {} bits",
                a.width, b.width
            )));
        }
    }
    Ok(())
}

fn declare_shared_inputs(
    ctx: &mut SmtCtx,
    orig: &ClifFunction,
) -> (Vec<SymVal>, String, TraceState) {
    let mut args = Vec::new();
    for (i, t) in orig.params.iter().enumerate() {
        let name = format!("clif_arg_{i}");
        ctx.declare_bv(&name, t.width);
        args.push(SymVal::new(t.width, name));
    }
    ctx.declare_mem_arr("clif_mem0");
    let mem0 = "clif_mem0".to_string();
    let trace0 = ctx.empty_trace();
    (args, mem0, trace0)
}

fn build_guards_terms(
    ctx: &mut SmtCtx,
    _func: &ClifFunction,
    args: &[SymVal],
    guards: &[ClifParamGuard],
) -> Result<String, SmtError> {
    let mut terms = Vec::new();
    for g in guards {
        if g.param >= args.len() {
            return Err(SmtError::Clif(format!(
                "param guard refers to param {} but function has {} params",
                g.param,
                args.len()
            )));
        }
        let a = &args[g.param];
        let w = a.width;
        let lit = ctx.bv_lit_i128(g.val as i128, w);
        let op = g.op.to_ascii_lowercase();
        let cond = match op.as_str() {
            "eq" => format!("(= {} {lit})", a.term),
            "ne" => format!("(not (= {} {lit}))", a.term),
            "lt" | "slt" => format!("(bvslt {} {lit})", a.term),
            "le" | "sle" => format!("(bvsle {} {lit})", a.term),
            "gt" | "sgt" => format!("(bvsgt {} {lit})", a.term),
            "ge" | "sge" => format!("(bvsge {} {lit})", a.term),
            "ult" => format!("(bvult {} {lit})", a.term),
            "ule" => format!("(bvule {} {lit})", a.term),
            "ugt" => format!("(bvugt {} {lit})", a.term),
            "uge" => format!("(bvuge {} {lit})", a.term),
            _ => {
                return Err(SmtError::Clif(format!(
                    "unsupported param guard op '{}'",
                    g.op
                )))
            }
        };
        terms.push(ctx.bind_bool(cond));
    }
    Ok(ctx.and_many(&terms))
}

fn entry_block_seed(
    _ctx: &mut SmtCtx,
    func: &ClifFunction,
    args: &[SymVal],
) -> Result<Vec<SymVal>, SmtError> {
    let pos = *func
        .block_by_id
        .get(&func.entry_block)
        .ok_or_else(|| SmtError::Clif("missing entry block".into()))?;
    let block = &func.blocks[pos];
    if block.params.len() == args.len() {
        for (i, (_, ty)) in block.params.iter().enumerate() {
            if ty.width != args[i].width {
                return Err(SmtError::Clif(format!(
                    "entry block param {i} width {} != function param {}",
                    ty.width, args[i].width
                )));
            }
        }
        Ok(args.to_vec())
    } else if block.params.is_empty() && args.is_empty() {
        Ok(Vec::new())
    } else {
        Err(SmtError::Clif(format!(
            "entry block{} has {} params but function has {} params",
            block.id,
            block.params.len(),
            args.len()
        )))
    }
}

// ---------------------------------------------------------------------------
// Acyclic exact verification
// ---------------------------------------------------------------------------

fn verify_acyclic(
    orig: &ClifFunction,
    cand: &ClifFunction,
    meta: &CallMeta,
    guards: &[ClifParamGuard],
    z3_bin: &str,
    timeout_ms: u32,
) -> Result<SmtOutcome, SmtError> {
    let mut ctx = SmtCtx::new(meta);
    let (args, mem0, trace0) = declare_shared_inputs(&mut ctx, orig);
    let guard_term = build_guards_terms(&mut ctx, orig, &args, guards)?;
    let no_cut: HashSet<u32> = HashSet::new();
    let empty_seed = HashMap::new();

    let orig_entry_params = entry_block_seed(&mut ctx, orig, &args)?;
    let cand_entry_params = entry_block_seed(&mut ctx, cand, &args)?;
    let orig_out = run_cfg(
        &mut ctx,
        orig,
        orig.entry_block,
        orig_entry_params,
        "true".into(),
        mem0.clone(),
        trace0.clone(),
        &no_cut,
        &empty_seed,
        false,
    )?;
    let cand_out = run_cfg(
        &mut ctx,
        cand,
        cand.entry_block,
        cand_entry_params,
        "true".into(),
        mem0,
        trace0,
        &no_cut,
        &empty_seed,
        false,
    )?;
    if !orig_out.edges.is_empty() || !cand_out.edges.is_empty() {
        return Err(SmtError::Clif(
            "internal: unexpected cutpoint edge in acyclic execution".into(),
        ));
    }
    let osum = summarize_terms(&mut ctx, orig, &orig_out.terms)?;
    let csum = summarize_terms(&mut ctx, cand, &cand_out.terms)?;

    let mut violations = Vec::new();
    violations.push(ctx.bind_bool(format!(
        "(not (= {} {}))",
        osum.trap_cond, csum.trap_cond
    )));
    if osum.ret_vals.len() != csum.ret_vals.len() {
        return Err(SmtError::Clif("return arity mismatch".into()));
    }
    for (a, b) in osum.ret_vals.iter().zip(csum.ret_vals.iter()) {
        if a.width != b.width {
            return Err(SmtError::Clif("return width mismatch".into()));
        }
        violations.push(ctx.bind_bool(format!("(not (= {} {}))", a.term, b.term)));
    }
    if osum.mem != csum.mem {
        violations.push(ctx.bind_bool(format!("(not (= {} {}))", osum.mem, csum.mem)));
    }
    ctx.assert_trace_eq_terms(&osum.trace, &csum.trace, &mut violations);
    let violation = ctx.or_many(&violations);
    let mut asserts = Vec::new();
    if guard_term != "true" {
        asserts.push(guard_term);
    }
    asserts.push(violation);
    check_script(&ctx, &asserts, z3_bin, timeout_ms)
}

// ---------------------------------------------------------------------------
// Loop verification (inductive lockstep + bounded disproof)
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
enum InvariantDesc {
    True,
    BlockCond { block_id: u32, negate: bool },
}

fn eval_block_term_cond(
    ctx: &mut SmtCtx,
    func: &ClifFunction,
    block_id: u32,
    param_values: &HashMap<String, SymVal>,
    extra_env: &HashMap<String, SymVal>,
    mem: &str,
    trace: &TraceState,
) -> Result<String, SmtError> {
    let pos = *func
        .block_by_id
        .get(&block_id)
        .ok_or_else(|| SmtError::Clif(format!("unknown block{block_id}")))?;
    let block = &func.blocks[pos];
    let mut env: HashMap<String, SymVal> = extra_env.clone();
    for (pname, _pty) in &block.params {
        if let Some(v) = param_values.get(pname) {
            env.insert(pname.clone(), v.clone());
        } else {
            return Err(SmtError::Clif(format!(
                "missing seed for block{block_id} param {pname}"
            )));
        }
    }
    let mut mem2 = mem.to_string();
    let mut trace2 = trace.clone();
    for instr in &block.instrs {
        ctx.ensure_budget()?;
        let _ = eval_instr(
            ctx,
            func,
            &mut env,
            &func.aliases,
            &mut mem2,
            &mut trace2,
            instr,
        )?;
    }
    match &block.term {
        Some(ClifTerm::Brif { cond, .. }) => {
            let cv = resolve_val(cond, &env, &func.aliases)?;
            Ok(ctx.truthy(&cv))
        }
        _ => Err(SmtError::Clif(format!(
            "invariant source block{block_id} has no brif terminator"
        ))),
    }
}

#[allow(clippy::too_many_arguments)]
fn eval_invariant(
    ctx: &mut SmtCtx,
    desc: &InvariantDesc,
    orig: &ClifFunction,
    cand: &ClifFunction,
    _orig_header_id: u32,
    _cand_header_id: u32,
    orig_header_params: &HashMap<String, SymVal>,
    cand_header_params: &HashMap<String, SymVal>,
    extra_env: &HashMap<String, SymVal>,
    mem: &str,
    trace: &TraceState,
) -> Result<String, SmtError> {
    match desc {
        InvariantDesc::True => Ok("true".into()),
        InvariantDesc::BlockCond { block_id, negate } => {
            let _ = (cand, cand_header_params);
            let mut term = eval_block_term_cond(
                ctx,
                orig,
                *block_id,
                orig_header_params,
                extra_env,
                mem,
                trace,
            )?;
            if *negate {
                term = ctx.not_bool(&term);
            }
            Ok(term)
        }
    }
}

fn invariant_pool(
    orig: &ClifFunction,
    analysis: &CfgAnalysis,
    orig_header: u32,
) -> Vec<InvariantDesc> {
    let mut pool = vec![InvariantDesc::True];
    let mut block_ids: Vec<u32> = vec![orig_header];
    let mut others: Vec<u32> = analysis
        .reachable
        .iter()
        .copied()
        .filter(|b| *b != orig_header)
        .collect();
    others.sort_unstable();
    block_ids.extend(others);
    let mut count = 0usize;
    for bid in block_ids {
        if let Some(&pos) = orig.block_by_id.get(&bid) {
            if matches!(orig.blocks[pos].term, Some(ClifTerm::Brif { .. })) {
                pool.push(InvariantDesc::BlockCond {
                    block_id: bid,
                    negate: false,
                });
                pool.push(InvariantDesc::BlockCond {
                    block_id: bid,
                    negate: true,
                });
                count += 1;
                if count >= 8 {
                    break;
                }
            }
        }
    }
    pool
}

fn map_header_params(
    func: &ClifFunction,
    header_id: u32,
    values: &[SymVal],
) -> Result<HashMap<String, SymVal>, SmtError> {
    let pos = *func
        .block_by_id
        .get(&header_id)
        .ok_or_else(|| SmtError::Clif(format!("unknown header block{header_id}")))?;
    let block = &func.blocks[pos];
    if block.params.len() != values.len() {
        return Err(SmtError::Clif(format!(
            "header block{header_id} has {} params, got {} values",
            block.params.len(),
            values.len()
        )));
    }
    let mut map = HashMap::new();
    for (i, (name, ty)) in block.params.iter().enumerate() {
        if ty.width != values[i].width {
            return Err(SmtError::Clif(format!(
                "header block{header_id} param {i} width {} != value width {}",
                ty.width, values[i].width
            )));
        }
        map.insert(name.clone(), values[i].clone());
    }
    Ok(map)
}

fn function_entry_seed_map(
    func: &ClifFunction,
    shared: &[SymVal],
) -> Result<HashMap<String, SymVal>, SmtError> {
    let pos = *func
        .block_by_id
        .get(&func.entry_block)
        .ok_or_else(|| SmtError::Clif("missing entry block".into()))?;
    let block = &func.blocks[pos];
    let mut map = HashMap::new();
    if block.params.len() == shared.len() {
        for (i, (name, ty)) in block.params.iter().enumerate() {
            if ty.width != shared[i].width {
                return Err(SmtError::Clif(format!(
                    "entry param {i} width mismatch for seed"
                )));
            }
            map.insert(name.clone(), shared[i].clone());
        }
    }
    Ok(map)
}

fn merge_edges_next(
    ctx: &mut SmtCtx,
    func: &ClifFunction,
    edges: &[EdgeOutcome],
    header_id: u32,
    fallback_mem: &str,
    fallback_trace: &TraceState,
) -> Result<(String, Vec<SymVal>, String, TraceState), SmtError> {
    let active: Vec<&EdgeOutcome> = edges.iter().filter(|e| e.cond != "false").collect();
    if active.is_empty() {
        let pos = *func
            .block_by_id
            .get(&header_id)
            .ok_or_else(|| SmtError::Clif(format!("unknown header block{header_id}")))?;
        let zeros = func.blocks[pos]
            .params
            .iter()
            .map(|(_, ty)| SymVal::new(ty.width, ctx.bv_lit(0, ty.width)))
            .collect();
        return Ok((
            "false".into(),
            zeros,
            fallback_mem.to_string(),
            fallback_trace.clone(),
        ));
    }
    let conds: Vec<String> = active.iter().map(|e| e.cond.clone()).collect();
    let back_cond = ctx.or_many(&conds);
    let pos = *func
        .block_by_id
        .get(&header_id)
        .ok_or_else(|| SmtError::Clif(format!("unknown header block{header_id}")))?;
    let nparams = func.blocks[pos].params.len();
    let mut params = Vec::new();
    for j in 0..nparams {
        let w = func.blocks[pos].params[j].1.width;
        let pairs: Vec<(String, SymVal)> = active
            .iter()
            .map(|e| {
                (
                    e.cond.clone(),
                    e.params
                        .get(j)
                        .cloned()
                        .unwrap_or_else(|| SymVal::new(w, ctx.bv_lit(0, w))),
                )
            })
            .collect();
        params.push(merge_bv_pairs(ctx, w, &pairs)?);
    }
    let mem_pairs: Vec<(String, String)> = active
        .iter()
        .map(|e| (e.cond.clone(), e.mem.clone()))
        .collect();
    let mem = merge_mem_arr_pairs(ctx, &mem_pairs);
    let trace_pairs: Vec<(String, TraceState)> = active
        .iter()
        .map(|e| (e.cond.clone(), e.trace.clone()))
        .collect();
    let trace = merge_traces(ctx, &trace_pairs);
    Ok((back_cond, params, mem, trace))
}

#[derive(Clone, Debug)]
struct StepProofResult {
    proven: bool,
    detail: String,
}

#[allow(clippy::too_many_arguments)]
fn prove_step_for_invariant(
    orig: &ClifFunction,
    cand: &ClifFunction,
    meta: &CallMeta,
    orig_headers: &HashSet<u32>,
    cand_headers: &HashSet<u32>,
    orig_header: u32,
    cand_header: u32,
    desc: &InvariantDesc,
    z3_bin: &str,
    timeout_ms: u32,
) -> Result<StepProofResult, SmtError> {
    let mut ctx = SmtCtx::new(meta);
    let orig_hpos = *orig
        .block_by_id
        .get(&orig_header)
        .ok_or_else(|| SmtError::Clif(format!("unknown orig header block{orig_header}")))?;
    let cand_hpos = *cand
        .block_by_id
        .get(&cand_header)
        .ok_or_else(|| SmtError::Clif(format!("unknown cand header block{cand_header}")))?;
    let oparams_decl = &orig.blocks[orig_hpos].params;
    let cparams_decl = &cand.blocks[cand_hpos].params;
    if oparams_decl.len() != cparams_decl.len() {
        return Ok(StepProofResult {
            proven: false,
            detail: format!(
                "loop header param count mismatch: orig block{orig_header} has {}, cand block{cand_header} has {}",
                oparams_decl.len(),
                cparams_decl.len()
            ),
        });
    }
    for (i, ((_, ot), (_, ct))) in oparams_decl
        .iter()
        .zip(cparams_decl.iter())
        .enumerate()
    {
        if ot.width != ct.width {
            return Ok(StepProofResult {
                proven: false,
                detail: format!(
                    "loop header param {i} type mismatch: {} vs {} bits",
                    ot.width, ct.width
                ),
            });
        }
    }
    let mut shared_header_vals = Vec::new();
    for (i, (_, ty)) in oparams_decl.iter().enumerate() {
        let name = ctx.fresh_bv_const(&format!("hs{i}_"), ty.width);
        shared_header_vals.push(SymVal::new(ty.width, name));
    }
    let mut shared_entry_vals = Vec::new();
    for (i, ty) in orig.params.iter().enumerate() {
        let name = ctx.fresh_bv_const(&format!("fs{i}_"), ty.width);
        shared_entry_vals.push(SymVal::new(ty.width, name));
    }
    let shared_mem = ctx.fresh_mem_arr_const("smem_");
    let shared_trace = ctx.fresh_trace_consts("strace_");

    let orig_header_map = map_header_params(orig, orig_header, &shared_header_vals)?;
    let cand_header_map = map_header_params(cand, cand_header, &shared_header_vals)?;
    let orig_seed = function_entry_seed_map(orig, &shared_entry_vals)?;
    let cand_seed = function_entry_seed_map(cand, &shared_entry_vals)?;

    let orig_iter = run_cfg(
        &mut ctx,
        orig,
        orig_header,
        shared_header_vals.clone(),
        "true".into(),
        shared_mem.clone(),
        shared_trace.clone(),
        orig_headers,
        &orig_seed,
        false,
    )?;
    let cand_iter = run_cfg(
        &mut ctx,
        cand,
        cand_header,
        shared_header_vals.clone(),
        "true".into(),
        shared_mem.clone(),
        shared_trace.clone(),
        cand_headers,
        &cand_seed,
        false,
    )?;

    for e in &orig_iter.edges {
        if e.cond != "false" && e.target != orig_header {
            return Ok(StepProofResult {
                proven: false,
                detail: format!(
                    "orig loop iteration jumps to different header block{} (unsupported nested/multi-loop)",
                    e.target
                ),
            });
        }
    }
    for e in &cand_iter.edges {
        if e.cond != "false" && e.target != cand_header {
            return Ok(StepProofResult {
                proven: false,
                detail: format!(
                    "cand loop iteration jumps to different header block{} (unsupported nested/multi-loop)",
                    e.target
                ),
            });
        }
    }

    let inv_cur = eval_invariant(
        &mut ctx,
        desc,
        orig,
        cand,
        orig_header,
        cand_header,
        &orig_header_map,
        &cand_header_map,
        &orig_seed,
        &shared_mem,
        &shared_trace,
    )?;

    let (o_back, o_next_params, o_next_mem, o_next_trace) = merge_edges_next(
        &mut ctx,
        orig,
        &orig_iter.edges,
        orig_header,
        &shared_mem,
        &shared_trace,
    )?;
    let (c_back, c_next_params, c_next_mem, c_next_trace) = merge_edges_next(
        &mut ctx,
        cand,
        &cand_iter.edges,
        cand_header,
        &shared_mem,
        &shared_trace,
    )?;
    let o_sum = summarize_terms(&mut ctx, orig, &orig_iter.terms)?;
    let c_sum = summarize_terms(&mut ctx, cand, &cand_iter.terms)?;

    let inv_next = if o_back != "false" {
        let next_orig_map = map_header_params(orig, orig_header, &o_next_params)?;
        let next_cand_map = map_header_params(cand, cand_header, &c_next_params)?;
        eval_invariant(
            &mut ctx,
            desc,
            orig,
            cand,
            orig_header,
            cand_header,
            &next_orig_map,
            &next_cand_map,
            &orig_seed,
            &o_next_mem,
            &o_next_trace,
        )?
    } else {
        "true".into()
    };

    let mut violations = Vec::new();
    violations.push(ctx.bind_bool(format!(
        "(not (= {} {}))",
        o_sum.trap_cond, c_sum.trap_cond
    )));
    violations.push(ctx.bind_bool(format!(
        "(not (= {} {}))",
        o_sum.normal_cond, c_sum.normal_cond
    )));
    violations.push(ctx.bind_bool(format!("(not (= {o_back} {c_back}))")));
    let o_cov = ctx.or_many(&[
        o_back.clone(),
        o_sum.trap_cond.clone(),
        o_sum.normal_cond.clone(),
    ]);
    let c_cov = ctx.or_many(&[
        c_back.clone(),
        c_sum.trap_cond.clone(),
        c_sum.normal_cond.clone(),
    ]);
    violations.push(ctx.not_bool(&o_cov));
    violations.push(ctx.not_bool(&c_cov));

    if o_sum.normal_cond != "false" && c_sum.normal_cond != "false" {
        let both_norm = ctx.and_bool(&o_sum.normal_cond, &c_sum.normal_cond);
        if o_sum.ret_vals.len() != c_sum.ret_vals.len() {
            return Ok(StepProofResult {
                proven: false,
                detail: "return arity mismatch in loop step".into(),
            });
        }
        let mut diffs = Vec::new();
        for (a, b) in o_sum.ret_vals.iter().zip(c_sum.ret_vals.iter()) {
            if a.width != b.width {
                return Ok(StepProofResult {
                    proven: false,
                    detail: "return width mismatch in loop step".into(),
                });
            }
            diffs.push(ctx.bind_bool(format!("(not (= {} {}))", a.term, b.term)));
        }
        if o_sum.mem != c_sum.mem {
            diffs.push(ctx.bind_bool(format!("(not (= {} {}))", o_sum.mem, c_sum.mem)));
        }
        ctx.assert_trace_eq_terms(&o_sum.trace, &c_sum.trace, &mut diffs);
        let diff = ctx.or_many(&diffs);
        violations.push(ctx.and_bool(&both_norm, &diff));
    } else if o_sum.normal_cond != c_sum.normal_cond {
        violations.push(ctx.bind_bool(format!(
            "(not (= {} {}))",
            o_sum.normal_cond, c_sum.normal_cond
        )));
    }

    if o_sum.trap_cond != "false" && c_sum.trap_cond != "false" {
        let both_trap = ctx.and_bool(&o_sum.trap_cond, &c_sum.trap_cond);
        let mut diffs = Vec::new();
        if o_sum.mem != c_sum.mem {
            diffs.push(ctx.bind_bool(format!("(not (= {} {}))", o_sum.mem, c_sum.mem)));
        }
        ctx.assert_trace_eq_terms(&o_sum.trace, &c_sum.trace, &mut diffs);
        let diff = ctx.or_many(&diffs);
        violations.push(ctx.and_bool(&both_trap, &diff));
    }

    if o_back != "false" && c_back != "false" {
        let both_back = ctx.and_bool(&o_back, &c_back);
        let mut diffs = Vec::new();
        for (a, b) in o_next_params.iter().zip(c_next_params.iter()) {
            if a.width != b.width {
                return Ok(StepProofResult {
                    proven: false,
                    detail: "next header param width mismatch in loop step".into(),
                });
            }
            diffs.push(ctx.bind_bool(format!("(not (= {} {}))", a.term, b.term)));
        }
        if o_next_mem != c_next_mem {
            diffs.push(ctx.bind_bool(format!(
                "(not (= {} {}))",
                o_next_mem, c_next_mem
            )));
        }
        ctx.assert_trace_eq_terms(&o_next_trace, &c_next_trace, &mut diffs);
        let inv_bad = ctx.not_bool(&inv_next);
        diffs.push(inv_bad);
        let diff = ctx.or_many(&diffs);
        violations.push(ctx.and_bool(&both_back, &diff));
    }

    let violation = ctx.or_many(&violations);
    let asserts = vec![inv_cur, violation];
    let outcome = check_script(&ctx, &asserts, z3_bin, timeout_ms)?;
    match outcome {
        SmtOutcome::ProvenEquivalent => Ok(StepProofResult {
            proven: true,
            detail: "unsat".into(),
        }),
        SmtOutcome::Disproven { model } => Ok(StepProofResult {
            proven: false,
            detail: format!("step counterexample/model: {model}"),
        }),
        SmtOutcome::Unknown { detail } => Ok(StepProofResult {
            proven: false,
            detail: format!("step solver unknown: {detail}"),
        }),
    }
}

struct BoundedOutcome {
    cond: String,
    trapped: bool,
    ret_vals: Vec<SymVal>,
    mem: String,
    trace: TraceState,
}

#[allow(clippy::too_many_arguments)]
fn enumerate_bounded_paths(
    ctx: &mut SmtCtx,
    func: &ClifFunction,
    start_params: Vec<SymVal>,
    mem0: String,
    trace0: TraceState,
    headers: &HashSet<u32>,
    max_iters: usize,
    path_budget: usize,
) -> Result<Vec<BoundedOutcome>, SmtError> {
    struct Frame {
        block_id: u32,
        env: HashMap<String, SymVal>,
        mem: String,
        trace: TraceState,
        live: String,
        visits: HashMap<u32, usize>,
        depth: usize,
    }
    let max_outcomes = path_budget.clamp(1, MAX_BOUNDED_PATHS);
    let max_steps = path_budget
        .saturating_mul(8)
        .clamp(256, MAX_BOUNDED_STEPS);
    let mut out = Vec::new();
    let mut stack = Vec::new();
    let entry_pos = *func
        .block_by_id
        .get(&func.entry_block)
        .ok_or_else(|| SmtError::Clif("missing entry block".into()))?;
    let entry_block = &func.blocks[entry_pos];
    if entry_block.params.len() != start_params.len() {
        return Err(SmtError::Clif(
            "bounded unroll: entry param count mismatch".into(),
        ));
    }
    let mut env = HashMap::new();
    for (i, (name, _ty)) in entry_block.params.iter().enumerate() {
        env.insert(name.clone(), start_params[i].clone());
    }
    stack.push(Frame {
        block_id: func.entry_block,
        env,
        mem: mem0,
        trace: trace0,
        live: "true".into(),
        visits: HashMap::new(),
        depth: 0,
    });
    let mut steps = 0usize;
    while let Some(mut frame) = stack.pop() {
        ctx.ensure_budget()?;
        steps = steps.saturating_add(1);
        if steps > max_steps {
            return Err(budget_err(format!(
                "bounded unroll step budget {max_steps} exceeded"
            )));
        }
        if frame.depth > MAX_BOUNDED_DEPTH {
            return Err(budget_err(format!(
                "bounded unroll depth budget {MAX_BOUNDED_DEPTH} exceeded"
            )));
        }
        let pos = *func
            .block_by_id
            .get(&frame.block_id)
            .ok_or_else(|| SmtError::Clif("bounded unroll: unknown block".into()))?;
        let block = &func.blocks[pos];
        if headers.contains(&frame.block_id) {
            let c = frame.visits.entry(frame.block_id).or_insert(0);
            *c += 1;
            if *c > max_iters {
                continue;
            }
        }
        let mut forked_traps = Vec::new();
        let mut instr_error: Option<SmtError> = None;
        for instr in &block.instrs {
            if frame.live == "false" {
                break;
            }
            ctx.ensure_budget()?;
            match eval_instr(
                ctx,
                func,
                &mut frame.env,
                &func.aliases,
                &mut frame.mem,
                &mut frame.trace,
                instr,
            ) {
                Ok(Some(tc)) if tc != "false" => {
                    let trap_cond = ctx.and_bool(&frame.live, &tc);
                    if trap_cond != "false" {
                        if forked_traps.len() >= max_outcomes {
                            return Err(budget_err(format!(
                                "bounded unroll trap outcome budget {max_outcomes} exceeded"
                            )));
                        }
                        forked_traps.push(BoundedOutcome {
                            cond: trap_cond,
                            trapped: true,
                            ret_vals: zero_ret_vals(ctx, &func.returns),
                            mem: frame.mem.clone(),
                            trace: frame.trace.clone(),
                        });
                    }
                    let ntc = ctx.not_bool(&tc);
                    frame.live = ctx.and_bool(&frame.live, &ntc);
                }
                Ok(_) => {}
                Err(e) => {
                    instr_error = Some(e);
                    break;
                }
            }
        }
        if let Some(e) = instr_error {
            return Err(e);
        }
        out.extend(forked_traps);
        if frame.live == "false" {
            continue;
        }
        if out.len() > max_outcomes {
            return Err(budget_err(format!(
                "bounded unroll outcome budget {max_outcomes} exceeded"
            )));
        }
        let term = block
            .term
            .as_ref()
            .ok_or_else(|| SmtError::Clif("bounded unroll: block without term".into()))?;
        match term {
            ClifTerm::Jump { target } => {
                let params =
                    eval_target_args(ctx, func, &frame.env, &func.aliases, target)?;
                let tpos = *func
                    .block_by_id
                    .get(&target.block)
                    .ok_or_else(|| SmtError::Clif("bounded unroll: bad target".into()))?;
                if stack.len() >= MAX_BOUNDED_STACK {
                    return Err(budget_err(format!(
                        "bounded unroll stack budget {MAX_BOUNDED_STACK} exceeded"
                    )));
                }
                let mut env2 = frame.env.clone();
                for (i, (pname, _ty)) in func.blocks[tpos].params.iter().enumerate() {
                    env2.insert(pname.clone(), params[i].clone());
                }
                stack.push(Frame {
                    block_id: target.block,
                    env: env2,
                    mem: frame.mem,
                    trace: frame.trace,
                    live: frame.live,
                    visits: frame.visits,
                    depth: frame.depth.saturating_add(1),
                });
            }
            ClifTerm::Brif {
                cond,
                then_t,
                else_t,
            } => {
                let cv = resolve_val(cond, &frame.env, &func.aliases)?;
                let truthy = ctx.truthy(&cv);
                let not_truthy = ctx.not_bool(&truthy);
                let then_cond = ctx.and_bool(&frame.live, &truthy);
                let else_cond = ctx.and_bool(&frame.live, &not_truthy);
                for (target, cond_t) in [(then_t, then_cond), (else_t, else_cond)] {
                    if cond_t == "false" {
                        continue;
                    }
                    if stack.len() >= MAX_BOUNDED_STACK {
                        return Err(budget_err(format!(
                            "bounded unroll stack budget {MAX_BOUNDED_STACK} exceeded"
                        )));
                    }
                    let params =
                        eval_target_args(ctx, func, &frame.env, &func.aliases, target)?;
                    let tpos = *func
                        .block_by_id
                        .get(&target.block)
                        .ok_or_else(|| SmtError::Clif("bounded unroll: bad target".into()))?;
                    let mut env2 = frame.env.clone();
                    for (i, (pname, _ty)) in func.blocks[tpos].params.iter().enumerate() {
                        env2.insert(pname.clone(), params[i].clone());
                    }
                    stack.push(Frame {
                        block_id: target.block,
                        env: env2,
                        mem: frame.mem.clone(),
                        trace: frame.trace.clone(),
                        live: cond_t,
                        visits: frame.visits.clone(),
                        depth: frame.depth.saturating_add(1),
                    });
                }
            }
            ClifTerm::Return { vals } => {
                if vals.len() != func.returns.len() {
                    return Err(SmtError::Clif(
                        "bounded unroll: return arity mismatch".into(),
                    ));
                }
                let mut ret = Vec::new();
                for (i, vn) in vals.iter().enumerate() {
                    let v = resolve_val(vn, &frame.env, &func.aliases)?;
                    if v.width != func.returns[i].width {
                        return Err(SmtError::Clif(
                            "bounded unroll: return width mismatch".into(),
                        ));
                    }
                    ret.push(v);
                }
                if out.len() >= max_outcomes {
                    return Err(budget_err(format!(
                        "bounded unroll outcome budget {max_outcomes} exceeded"
                    )));
                }
                out.push(BoundedOutcome {
                    cond: frame.live,
                    trapped: false,
                    ret_vals: ret,
                    mem: frame.mem,
                    trace: frame.trace,
                });
            }
            ClifTerm::Trap { .. } => {
                if out.len() >= max_outcomes {
                    return Err(budget_err(format!(
                        "bounded unroll outcome budget {max_outcomes} exceeded"
                    )));
                }
                out.push(BoundedOutcome {
                    cond: frame.live,
                    trapped: true,
                    ret_vals: zero_ret_vals(ctx, &func.returns),
                    mem: frame.mem,
                    trace: frame.trace,
                });
            }
            ClifTerm::ReturnCall { callee, args, .. } => {
                let mut arg_vals = Vec::new();
                for a in args {
                    arg_vals.push(resolve_val(a, &frame.env, &func.aliases)?);
                }
                let ret_types = function_call_return_types(func, callee)?;
                let results = emit_call_with_trace(
                    ctx,
                    func,
                    callee,
                    &arg_vals,
                    &ret_types,
                    &mut frame.mem,
                    &mut frame.trace,
                )?;
                let mut ret = Vec::new();
                for (i, rv) in results.into_iter().enumerate() {
                    let expected = func
                        .returns
                        .get(i)
                        .map(|t| t.width)
                        .ok_or_else(|| {
                            SmtError::Clif("bounded unroll: return_call arity mismatch".into())
                        })?;
                    if rv.width != expected {
                        return Err(SmtError::Clif(
                            "bounded unroll: return_call width mismatch".into(),
                        ));
                    }
                    ret.push(rv);
                }
                if ret.len() != func.returns.len() {
                    return Err(SmtError::Clif(
                        "bounded unroll: return_call arity mismatch".into(),
                    ));
                }
                if out.len() >= max_outcomes {
                    return Err(budget_err(format!(
                        "bounded unroll outcome budget {max_outcomes} exceeded"
                    )));
                }
                out.push(BoundedOutcome {
                    cond: frame.live,
                    trapped: false,
                    ret_vals: ret,
                    mem: frame.mem,
                    trace: frame.trace,
                });
            }
        }
    }
    Ok(out)
}

#[allow(clippy::too_many_arguments)]
fn bounded_disproof(
    orig: &ClifFunction,
    cand: &ClifFunction,
    meta: &CallMeta,
    guards: &[ClifParamGuard],
    z3_bin: &str,
    timeout_ms: u32,
    max_iters: usize,
) -> Result<Option<String>, SmtError> {
    let mut ctx = SmtCtx::new(meta);
    let (args, mem0, trace0) = declare_shared_inputs(&mut ctx, orig);
    let guard_term = build_guards_terms(&mut ctx, orig, &args, guards)?;
    let orig_an = analyze_cfg(orig)?;
    let cand_an = analyze_cfg(cand)?;
    let orig_params = entry_block_seed(&mut ctx, orig, &args)?;
    let cand_params = entry_block_seed(&mut ctx, cand, &args)?;
    let opaths = match enumerate_bounded_paths(
        &mut ctx,
        orig,
        orig_params,
        mem0.clone(),
        trace0.clone(),
        &orig_an.headers,
        max_iters,
        MAX_BOUNDED_PATHS,
    ) {
        Ok(v) => v,
        Err(_) => return Ok(None),
    };
    let cpaths = match enumerate_bounded_paths(
        &mut ctx,
        cand,
        cand_params,
        mem0,
        trace0,
        &cand_an.headers,
        max_iters,
        MAX_BOUNDED_PATHS,
    ) {
        Ok(v) => v,
        Err(_) => return Ok(None),
    };
    let mut violations = Vec::new();
    let mut pair_count = 0usize;
    for op in &opaths {
        if op.cond == "false" {
            continue;
        }
        for cp in &cpaths {
            if cp.cond == "false" {
                continue;
            }
            pair_count = pair_count.saturating_add(1);
            if pair_count > MAX_BOUNDED_PAIRS {
                return Ok(None);
            }
            ctx.ensure_budget()?;
            let overlap = ctx.and_bool(&op.cond, &cp.cond);
            if overlap == "false" {
                continue;
            }
            let mut diffs = Vec::new();
            let mut force_diff = false;
            if op.trapped != cp.trapped {
                force_diff = true;
            } else {
                if !op.trapped {
                    if op.ret_vals.len() != cp.ret_vals.len() {
                        force_diff = true;
                    } else {
                        for (a, b) in op.ret_vals.iter().zip(cp.ret_vals.iter()) {
                            if a.width != b.width {
                                force_diff = true;
                            } else {
                                diffs.push(ctx.bind_bool(format!(
                                    "(not (= {} {}))",
                                    a.term, b.term
                                )));
                            }
                        }
                    }
                }
                if op.mem != cp.mem {
                    diffs.push(ctx.bind_bool(format!("(not (= {} {}))", op.mem, cp.mem)));
                }
                ctx.assert_trace_eq_terms(&op.trace, &cp.trace, &mut diffs);
            }
            if force_diff {
                violations.push(overlap);
                continue;
            }
            if diffs.is_empty() {
                continue;
            }
            let diff = ctx.or_many(&diffs);
            violations.push(ctx.and_bool(&overlap, &diff));
        }
    }
    if violations.is_empty() {
        return Ok(None);
    }
    let violation = ctx.or_many(&violations);
    let mut asserts = Vec::new();
    if guard_term != "true" {
        asserts.push(guard_term);
    }
    asserts.push(violation);
    ctx.ensure_budget()?;
    let script = ctx.script(&asserts);
    let (status, detail) = run_z3_raw(&script, z3_bin, timeout_ms)?;
    if status.starts_with("sat") {
        Ok(Some(detail))
    } else {
        Ok(None)
    }
}

fn pre_edge_violation_params(
    ctx: &mut SmtCtx,
    o: &EdgeOutcome,
    c: &EdgeOutcome,
) -> Result<Vec<String>, SmtError> {
    let mut diffs = Vec::new();
    let mut force_true = false;
    if o.params.len() != c.params.len() {
        force_true = true;
    } else {
        for (a, b) in o.params.iter().zip(c.params.iter()) {
            if a.width != b.width {
                force_true = true;
            } else {
                diffs.push(ctx.bind_bool(format!("(not (= {} {}))", a.term, b.term)));
            }
        }
    }
    if o.mem != c.mem {
        diffs.push(ctx.bind_bool(format!("(not (= {} {}))", o.mem, c.mem)));
    }
    ctx.assert_trace_eq_terms(&o.trace, &c.trace, &mut diffs);
    if force_true {
        return Ok(vec!["true".to_string()]);
    }
    Ok(diffs)
}

fn verify_loops(
    orig: &ClifFunction,
    cand: &ClifFunction,
    meta: &CallMeta,
    guards: &[ClifParamGuard],
    z3_bin: &str,
    timeout_ms: u32,
) -> Result<SmtOutcome, SmtError> {
    let orig_an = analyze_cfg(orig)?;
    let cand_an = analyze_cfg(cand)?;

    // --- 1. Pre-entry execution up to loop headers -------------------------
    let mut entry_ctx = SmtCtx::new(meta);
    let (args, mem0, trace0) = declare_shared_inputs(&mut entry_ctx, orig);
    let guard_term = build_guards_terms(&mut entry_ctx, orig, &args, guards)?;
    let orig_entry_params = entry_block_seed(&mut entry_ctx, orig, &args)?;
    let cand_entry_params = entry_block_seed(&mut entry_ctx, cand, &args)?;
    let empty_seed = HashMap::new();

    let orig_pre = run_cfg(
        &mut entry_ctx,
        orig,
        orig.entry_block,
        orig_entry_params,
        "true".into(),
        mem0.clone(),
        trace0.clone(),
        &orig_an.headers,
        &empty_seed,
        true,
    )?;
    let cand_pre = run_cfg(
        &mut entry_ctx,
        cand,
        cand.entry_block,
        cand_entry_params,
        "true".into(),
        mem0,
        trace0,
        &cand_an.headers,
        &empty_seed,
        true,
    )?;

    let guard_assert = if guard_term != "true" {
        Some(guard_term.clone())
    } else {
        None
    };

    enum PreOut<'a> {
        Edge(&'a EdgeOutcome),
        Term(&'a TermPath),
    }
    let mut orig_outcomes: Vec<PreOut> = Vec::new();
    for e in &orig_pre.edges {
        if e.cond != "false" {
            orig_outcomes.push(PreOut::Edge(e));
        }
    }
    for t in &orig_pre.terms {
        if t.cond != "false" {
            orig_outcomes.push(PreOut::Term(t));
        }
    }
    let mut cand_outcomes: Vec<PreOut> = Vec::new();
    for e in &cand_pre.edges {
        if e.cond != "false" {
            cand_outcomes.push(PreOut::Edge(e));
        }
    }
    for t in &cand_pre.terms {
        if t.cond != "false" {
            cand_outcomes.push(PreOut::Term(t));
        }
    }
    if orig_outcomes.is_empty() || cand_outcomes.is_empty() {
        return Err(SmtError::Clif(
            "loop pre-entry produced no outcomes".into(),
        ));
    }

    let mut header_pairs: Vec<(u32, u32)> = Vec::new();
    for oo in &orig_outcomes {
        if let PreOut::Edge(oe) = oo {
            for co in &cand_outcomes {
                if let PreOut::Edge(ce) = co {
                    let overlap = entry_ctx.and_bool(&oe.cond, &ce.cond);
                    if overlap == "false" {
                        continue;
                    }
                    let mut q = Vec::new();
                    if let Some(g) = &guard_assert {
                        q.push(g.clone());
                    }
                    q.push(overlap);
                    let sat = check_raw_sat(&entry_ctx, &q, z3_bin, timeout_ms).unwrap_or(false);
                    if sat && !header_pairs.contains(&(oe.target, ce.target)) {
                        header_pairs.push((oe.target, ce.target));
                    }
                }
            }
        }
    }

    let mut chosen_invariants: HashMap<(u32, u32), InvariantDesc> = HashMap::new();
    let mut proof_failure_detail = String::new();

    for &(oh, ch) in &header_pairs {
        let pool = invariant_pool(orig, &orig_an, oh);
        let mut found = None;
        let mut last_detail = String::new();
        for desc in &pool {
            match prove_step_for_invariant(
                orig,
                cand,
                meta,
                &orig_an.headers,
                &cand_an.headers,
                oh,
                ch,
                desc,
                z3_bin,
                timeout_ms,
            ) {
                Ok(res) if res.proven => {
                    let mut entry_viols = Vec::new();
                    let mut eval_failed = false;
                    for oo in &orig_outcomes {
                        if let PreOut::Edge(oe) = oo {
                            if oe.target != oh {
                                continue;
                            }
                            for co in &cand_outcomes {
                                if let PreOut::Edge(ce) = co {
                                    if ce.target != ch {
                                        continue;
                                    }
                                    let overlap = entry_ctx.and_bool(&oe.cond, &ce.cond);
                                    if overlap == "false" {
                                        continue;
                                    }
                                    let o_params = map_header_params(orig, oh, &oe.params)?;
                                    let c_params = map_header_params(cand, ch, &ce.params)?;
                                    let orig_seed = function_entry_seed_map(orig, &args)?;
                                    let inv_term = match eval_invariant(
                                        &mut entry_ctx,
                                        desc,
                                        orig,
                                        cand,
                                        oh,
                                        ch,
                                        &o_params,
                                        &c_params,
                                        &orig_seed,
                                        &oe.mem,
                                        &oe.trace,
                                    ) {
                                        Ok(t) => t,
                                        Err(e) => {
                                            last_detail = format!("invariant eval failed: {e}");
                                            eval_failed = true;
                                            break;
                                        }
                                    };
                                    let nope = entry_ctx.not_bool(&inv_term);
                                    let viol = entry_ctx.and_bool(&overlap, &nope);
                                    entry_viols.push(viol);
                                }
                            }
                        }
                        if eval_failed {
                            break;
                        }
                    }
                    if eval_failed {
                        continue;
                    }
                    if entry_viols.is_empty() {
                        found = Some(desc.clone());
                        break;
                    }
                    let viol = entry_ctx.or_many(&entry_viols);
                    let mut q = Vec::new();
                    if let Some(g) = &guard_assert {
                        q.push(g.clone());
                    }
                    q.push(viol);
                    let bad =
                        check_raw_sat(&entry_ctx, &q, z3_bin, timeout_ms).unwrap_or(true);
                    if !bad {
                        found = Some(desc.clone());
                        break;
                    }
                    last_detail = "entry invariant establishment failed".into();
                }
                Ok(res) => {
                    last_detail = res.detail;
                }
                Err(e) => {
                    last_detail = e.to_string();
                }
            }
        }
        match found {
            Some(desc) => {
                chosen_invariants.insert((oh, ch), desc);
            }
            None => {
                proof_failure_detail = if last_detail.is_empty() {
                    format!("no inductive invariant found for loop pair block{oh} <-> block{ch}")
                } else {
                    format!(
                        "no inductive invariant found for loop pair block{oh} <-> block{ch}: {last_detail}"
                    )
                };
                break;
            }
        }
    }

    if proof_failure_detail.is_empty() {
        let mut entry_violations: Vec<String> = Vec::new();
        'outer: for oo in &orig_outcomes {
            for co in &cand_outcomes {
                match (oo, co) {
                    (PreOut::Edge(oe), PreOut::Edge(ce)) => {
                        let overlap = entry_ctx.and_bool(&oe.cond, &ce.cond);
                        if overlap == "false" {
                            continue;
                        }
                        let mut q = Vec::new();
                        if let Some(g) = &guard_assert {
                            q.push(g.clone());
                        }
                        q.push(overlap.clone());
                        let sat =
                            check_raw_sat(&entry_ctx, &q, z3_bin, timeout_ms).unwrap_or(false);
                        if !sat {
                            continue;
                        }
                        let mut diffs = pre_edge_violation_params(&mut entry_ctx, oe, ce)?;
                        if let Some(desc) = chosen_invariants.get(&(oe.target, ce.target)) {
                            let o_params = match map_header_params(orig, oe.target, &oe.params) {
                                Ok(v) => v,
                                Err(e) => {
                                    proof_failure_detail = e.to_string();
                                    break 'outer;
                                }
                            };
                            let c_params = match map_header_params(cand, ce.target, &ce.params) {
                                Ok(v) => v,
                                Err(e) => {
                                    proof_failure_detail = e.to_string();
                                    break 'outer;
                                }
                            };
                            let orig_seed = function_entry_seed_map(orig, &args)?;
                            let inv_term = match eval_invariant(
                                &mut entry_ctx,
                                desc,
                                orig,
                                cand,
                                oe.target,
                                ce.target,
                                &o_params,
                                &c_params,
                                &orig_seed,
                                &oe.mem,
                                &oe.trace,
                            ) {
                                Ok(t) => t,
                                Err(e) => {
                                    proof_failure_detail =
                                        format!("entry invariant eval failed: {e}");
                                    break 'outer;
                                }
                            };
                            let inv_bad = entry_ctx.not_bool(&inv_term);
                            diffs.push(inv_bad);
                        }
                        let diff = if diffs.iter().any(|d| d == "true") {
                            "true".to_string()
                        } else if diffs.is_empty() {
                            "false".to_string()
                        } else {
                            entry_ctx.or_many(&diffs)
                        };
                        let viol = entry_ctx.and_bool(&overlap, &diff);
                        entry_violations.push(viol);
                    }
                    (PreOut::Term(ot), PreOut::Term(ct)) => {
                        let overlap = entry_ctx.and_bool(&ot.cond, &ct.cond);
                        if overlap == "false" {
                            continue;
                        }
                        let mut q = Vec::new();
                        if let Some(g) = &guard_assert {
                            q.push(g.clone());
                        }
                        q.push(overlap.clone());
                        let sat =
                            check_raw_sat(&entry_ctx, &q, z3_bin, timeout_ms).unwrap_or(false);
                        if !sat {
                            continue;
                        }
                        let mut diffs = Vec::new();
                        if ot.trapped != ct.trapped {
                            diffs.push("true".to_string());
                        } else if !ot.trapped {
                            for (a, b) in ot.ret_vals.iter().zip(ct.ret_vals.iter()) {
                                if a.width != b.width {
                                    diffs.push("true".to_string());
                                } else {
                                    diffs.push(entry_ctx.bind_bool(format!(
                                        "(not (= {} {}))",
                                        a.term, b.term
                                    )));
                                }
                            }
                        }
                        if ot.mem != ct.mem {
                            diffs.push(entry_ctx.bind_bool(format!(
                                "(not (= {} {}))",
                                ot.mem, ct.mem
                            )));
                        }
                        entry_ctx.assert_trace_eq_terms(&ot.trace, &ct.trace, &mut diffs);
                        let diff = if diffs.iter().any(|d| d == "true") {
                            "true".to_string()
                        } else if diffs.is_empty() {
                            "false".to_string()
                        } else {
                            entry_ctx.or_many(&diffs)
                        };
                        let viol = entry_ctx.and_bool(&overlap, &diff);
                        entry_violations.push(viol);
                    }
                    (PreOut::Edge(oe), PreOut::Term(ct)) => {
                        let overlap = entry_ctx.and_bool(&oe.cond, &ct.cond);
                        if overlap == "false" {
                            continue;
                        }
                        let mut q = Vec::new();
                        if let Some(g) = &guard_assert {
                            q.push(g.clone());
                        }
                        q.push(overlap.clone());
                        let sat =
                            check_raw_sat(&entry_ctx, &q, z3_bin, timeout_ms).unwrap_or(false);
                        if !sat {
                            continue;
                        }
                        let o_seed = function_entry_seed_map(orig, &args)?;
                        let iter = match run_cfg(
                            &mut entry_ctx,
                            orig,
                            oe.target,
                            oe.params.clone(),
                            overlap.clone(),
                            oe.mem.clone(),
                            oe.trace.clone(),
                            &orig_an.headers,
                            &o_seed,
                            false,
                        ) {
                            Ok(v) => v,
                            Err(e) => {
                                proof_failure_detail = e.to_string();
                                break 'outer;
                            }
                        };
                        for e in &iter.edges {
                            if e.cond != "false" {
                                entry_violations.push(e.cond.clone());
                            }
                        }
                        if !iter.terms.is_empty() {
                            let sum = match summarize_terms(&mut entry_ctx, orig, &iter.terms) {
                                Ok(v) => v,
                                Err(e) => {
                                    proof_failure_detail = e.to_string();
                                    break 'outer;
                                }
                            };
                            let mut diffs = Vec::new();
                            let trap_const = if ct.trapped { "true" } else { "false" };
                            diffs.push(entry_ctx.bind_bool(format!(
                                "(not (= {} {trap_const}))",
                                sum.trap_cond
                            )));
                            if !ct.trapped {
                                for (a, b) in sum.ret_vals.iter().zip(ct.ret_vals.iter()) {
                                    if a.width != b.width {
                                        diffs.push("true".to_string());
                                    } else {
                                        diffs.push(entry_ctx.bind_bool(format!(
                                            "(not (= {} {}))",
                                            a.term, b.term
                                        )));
                                    }
                                }
                            }
                            if sum.mem != ct.mem {
                                diffs.push(entry_ctx.bind_bool(format!(
                                    "(not (= {} {}))",
                                    sum.mem, ct.mem
                                )));
                            }
                            entry_ctx.assert_trace_eq_terms(
                                &sum.trace,
                                &ct.trace,
                                &mut diffs,
                            );
                            let diff = if diffs.iter().any(|d| d == "true") {
                                "true".to_string()
                            } else if diffs.is_empty() {
                                "false".to_string()
                            } else {
                                entry_ctx.or_many(&diffs)
                            };
                            let viol = entry_ctx.and_bool(&overlap, &diff);
                            entry_violations.push(viol);
                        }
                    }
                    (PreOut::Term(ot), PreOut::Edge(ce)) => {
                        let overlap = entry_ctx.and_bool(&ot.cond, &ce.cond);
                        if overlap == "false" {
                            continue;
                        }
                        let mut q = Vec::new();
                        if let Some(g) = &guard_assert {
                            q.push(g.clone());
                        }
                        q.push(overlap.clone());
                        let sat =
                            check_raw_sat(&entry_ctx, &q, z3_bin, timeout_ms).unwrap_or(false);
                        if !sat {
                            continue;
                        }
                        let c_seed = function_entry_seed_map(cand, &args)?;
                        let iter = match run_cfg(
                            &mut entry_ctx,
                            cand,
                            ce.target,
                            ce.params.clone(),
                            overlap.clone(),
                            ce.mem.clone(),
                            ce.trace.clone(),
                            &cand_an.headers,
                            &c_seed,
                            false,
                        ) {
                            Ok(v) => v,
                            Err(e) => {
                                proof_failure_detail = e.to_string();
                                break 'outer;
                            }
                        };
                        for e in &iter.edges {
                            if e.cond != "false" {
                                entry_violations.push(e.cond.clone());
                            }
                        }
                        if !iter.terms.is_empty() {
                            let sum = match summarize_terms(&mut entry_ctx, cand, &iter.terms) {
                                Ok(v) => v,
                                Err(e) => {
                                    proof_failure_detail = e.to_string();
                                    break 'outer;
                                }
                            };
                            let mut diffs = Vec::new();
                            let trap_const = if ot.trapped { "true" } else { "false" };
                            diffs.push(entry_ctx.bind_bool(format!(
                                "(not (= {} {trap_const}))",
                                sum.trap_cond
                            )));
                            if !ot.trapped {
                                for (a, b) in ot.ret_vals.iter().zip(sum.ret_vals.iter()) {
                                    if a.width != b.width {
                                        diffs.push("true".to_string());
                                    } else {
                                        diffs.push(entry_ctx.bind_bool(format!(
                                            "(not (= {} {}))",
                                            a.term, b.term
                                        )));
                                    }
                                }
                            }
                            if ot.mem != sum.mem {
                                diffs.push(entry_ctx.bind_bool(format!(
                                    "(not (= {} {}))",
                                    ot.mem, sum.mem
                                )));
                            }
                            entry_ctx.assert_trace_eq_terms(
                                &ot.trace,
                                &sum.trace,
                                &mut diffs,
                            );
                            let diff = if diffs.iter().any(|d| d == "true") {
                                "true".to_string()
                            } else if diffs.is_empty() {
                                "false".to_string()
                            } else {
                                entry_ctx.or_many(&diffs)
                            };
                            let viol = entry_ctx.and_bool(&overlap, &diff);
                            entry_violations.push(viol);
                        }
                    }
                }
            }
        }

        if proof_failure_detail.is_empty() {
            let mut asserts = Vec::new();
            if let Some(g) = &guard_assert {
                asserts.push(g.clone());
            }
            if !entry_violations.is_empty() {
                let viol = entry_ctx.or_many(&entry_violations);
                asserts.push(viol);
            } else {
                asserts.push("false".into());
            }
            let entry_res = check_script(&entry_ctx, &asserts, z3_bin, timeout_ms)?;
            match entry_res {
                SmtOutcome::ProvenEquivalent => return Ok(SmtOutcome::ProvenEquivalent),
                SmtOutcome::Unknown { detail } => {
                    proof_failure_detail = format!("entry proof unknown: {detail}");
                }
                SmtOutcome::Disproven { model } => {
                    proof_failure_detail = format!("entry proof failed: {model}");
                }
            }
        }
    }

    if let Ok(Some(model)) = bounded_disproof(orig, cand, meta, guards, z3_bin, timeout_ms, 8) {
        return Ok(SmtOutcome::Disproven { model });
    }
    Ok(SmtOutcome::Unknown {
        detail: if proof_failure_detail.is_empty() {
            "unsupported loop structure".into()
        } else {
            proof_failure_detail
        },
    })
}

// ---------------------------------------------------------------------------
// Local-region translation validation (changed-block fast path)
// ---------------------------------------------------------------------------

const MAX_LOCAL_REGION_BLOCKS: usize = 6;

#[derive(Clone, Debug)]
struct RegionEdgeOutcome {
    target: u32,
    cond: String,
    params: Vec<SymVal>,
    live_outs: Vec<SymVal>,
    mem: String,
    trace: TraceState,
}

#[derive(Clone, Debug)]
struct RegionTermPath {
    cond: String,
    trapped: bool,
    ret_vals: Vec<SymVal>,
    mem: String,
    trace: TraceState,
}

#[derive(Clone, Debug, Default)]
struct RegionRunOutcome {
    edges: Vec<RegionEdgeOutcome>,
    terms: Vec<RegionTermPath>,
}

fn function_tables_equal(a: &ClifFunction, b: &ClifFunction) -> bool {
    a.aliases == b.aliases
        && a.globals == b.globals
        && a.sigs == b.sigs
        && a.fns == b.fns
        && a.entry_block == b.entry_block
}

fn collect_known_defs(func: &ClifFunction) -> HashSet<String> {
    let mut set = HashSet::new();
    for b in &func.blocks {
        for (p, _) in &b.params {
            set.insert(p.clone());
        }
        for ins in &b.instrs {
            for d in &ins.dests {
                set.insert(d.clone());
            }
        }
    }
    set
}

fn canonical_value_name(
    func: &ClifFunction,
    known_defs: &HashSet<String>,
    raw: &str,
) -> Option<String> {
    let mut cur = raw.trim();
    if cur.is_empty() {
        return None;
    }
    let mut seen = HashSet::new();
    loop {
        if known_defs.contains(cur) {
            return Some(cur.to_string());
        }
        if !seen.insert(cur.to_string()) {
            return None;
        }
        match func.aliases.get(cur) {
            Some(next) => cur = next.trim(),
            None => return None,
        }
    }
}

fn is_probable_ssa_name(tok: &str) -> bool {
    tok.starts_with('v')
        && tok.len() > 1
        && tok[1..].chars().all(|c| c.is_ascii_digit())
}

fn extract_ident_tokens(s: &str, out: &mut Vec<String>) {
    let mut cur = String::new();
    for ch in s.chars() {
        if ch.is_ascii_alphanumeric() || ch == '_' {
            cur.push(ch);
        } else if !cur.is_empty() {
            out.push(std::mem::take(&mut cur));
        }
    }
    if !cur.is_empty() {
        out.push(cur);
    }
}

fn collect_instr_ref_tokens(instr: &ClifInstr, out: &mut Vec<String>) {
    for s in &instr.operands {
        extract_ident_tokens(s, out);
    }
    if let Some(s) = &instr.store_val {
        extract_ident_tokens(s, out);
    }
    if let Some(s) = &instr.mem_addr {
        extract_ident_tokens(s, out);
    }
}

fn collect_term_ref_tokens(term: &ClifTerm, out: &mut Vec<String>) {
    match term {
        ClifTerm::Jump { target } => {
            for a in &target.args {
                extract_ident_tokens(a, out);
            }
        }
        ClifTerm::Brif {
            cond,
            then_t,
            else_t,
        } => {
            extract_ident_tokens(cond, out);
            for a in &then_t.args {
                extract_ident_tokens(a, out);
            }
            for a in &else_t.args {
                extract_ident_tokens(a, out);
            }
        }
        ClifTerm::Return { vals } => {
            for v in vals {
                extract_ident_tokens(v, out);
            }
        }
        ClifTerm::Trap { .. } => {}
        ClifTerm::ReturnCall { args, .. } => {
            for a in args {
                extract_ident_tokens(a, out);
            }
        }
    }
}

fn collect_canonical_refs<'a>(
    func: &ClifFunction,
    blocks: impl Iterator<Item = &'a ClifBlock>,
    known_defs: &HashSet<String>,
) -> Result<BTreeSet<String>, SmtError> {
    let mut tokens = Vec::new();
    for b in blocks {
        for ins in &b.instrs {
            collect_instr_ref_tokens(ins, &mut tokens);
        }
        if let Some(t) = &b.term {
            collect_term_ref_tokens(t, &mut tokens);
        }
    }
    let mut refs = BTreeSet::new();
    let mut seen = HashSet::new();
    for tok in tokens {
        if !seen.insert(tok.clone()) {
            continue;
        }
        if tok.chars().next().map(|c| c.is_ascii_digit()).unwrap_or(true) {
            continue;
        }
        if let Some(canon) = canonical_value_name(func, known_defs, &tok) {
            refs.insert(canon);
        } else if func.aliases.contains_key(&tok) || is_probable_ssa_name(&tok) {
            return Err(SmtError::Clif(format!(
                "unbound SSA value '{tok}' in CLIF region"
            )));
        }
    }
    Ok(refs)
}

fn region_defined_names(func: &ClifFunction, region: &HashSet<u32>) -> HashSet<String> {
    let mut set = HashSet::new();
    for bid in region {
        if let Some(&pos) = func.block_by_id.get(bid) {
            let b = &func.blocks[pos];
            for (p, _) in &b.params {
                set.insert(p.clone());
            }
            for ins in &b.instrs {
                for d in &ins.dests {
                    set.insert(d.clone());
                }
            }
        }
    }
    set
}

fn analyze_region_io(
    func: &ClifFunction,
    region: &HashSet<u32>,
    known_defs: &HashSet<String>,
) -> Result<(HashSet<String>, HashSet<String>), SmtError> {
    let defined = region_defined_names(func, region);
    let region_refs = collect_canonical_refs(
        func,
        func.blocks.iter().filter(|b| region.contains(&b.id)),
        known_defs,
    )?;
    let mut live_ins = HashSet::new();
    for r in region_refs {
        if !defined.contains(&r) {
            live_ins.insert(r);
        }
    }
    let outside_refs = collect_canonical_refs(
        func,
        func.blocks.iter().filter(|b| !region.contains(&b.id)),
        known_defs,
    )?;
    let live_outs = outside_refs
        .into_iter()
        .filter(|r| defined.contains(r))
        .collect::<HashSet<_>>();
    Ok((live_ins, live_outs))
}

fn infer_instr_dest_width(
    func: &ClifFunction,
    known_defs: &HashSet<String>,
    instr: &ClifInstr,
    dest_idx: usize,
    depth: u32,
) -> Option<u32> {
    if depth > 16 {
        return None;
    }
    match instr.op.as_str() {
        "icmp" => Some(8),
        "sadd_overflow"
        | "ssub_overflow"
        | "smul_overflow"
        | "uadd_overflow"
        | "usub_overflow"
        | "umul_overflow" => {
            if dest_idx == 1 {
                Some(8)
            } else {
                instr.ty.map(|t| t.width).or_else(|| {
                    instr
                        .operands
                        .first()
                        .and_then(|o| infer_value_width(func, known_defs, o, depth + 1))
                })
            }
        }
        "call" => {
            let callee = instr.callee.as_deref()?;
            let rets = call_return_types(func, callee, instr.dests.len()).ok()?;
            rets.get(dest_idx).map(|t| t.width)
        }
        "select" | "select_spectre_guard" => {
            if let Some(t) = instr.ty {
                Some(t.width)
            } else {
                instr.operands.get(1).and_then(|o| {
                    infer_value_width(func, known_defs, o, depth + 1).or_else(|| {
                        instr
                            .operands
                            .get(2)
                            .and_then(|o2| infer_value_width(func, known_defs, o2, depth + 1))
                    })
                })
            }
        }
        "iconst" | "bconst" | "f32const" | "f64const" | "load" | "uload8" | "uload16"
        | "uload32" | "sload8" | "sload16" | "sload32" | "ireduce" | "uextend" | "sextend"
        | "bitcast" => instr.ty.map(|t| t.width).or_else(|| {
            instr
                .operands
                .first()
                .and_then(|o| infer_value_width(func, known_defs, o, depth + 1))
        }),
        "symbol_value" | "get_stack_pointer" | "stack_addr" => {
            Some(instr.ty.map(|t| t.width).unwrap_or(64))
        }
        "iadd" | "isub" | "imul" | "band" | "bor" | "bxor" | "sdiv" | "udiv" | "srem"
        | "urem" | "ishl" | "ushr" | "sshr" | "ineg" | "bnot" | "clz" | "ctz" | "popcnt" => {
            instr.ty.map(|t| t.width).or_else(|| {
                instr
                    .operands
                    .first()
                    .and_then(|o| infer_value_width(func, known_defs, o, depth + 1))
                    .or_else(|| {
                        instr
                            .operands
                            .get(1)
                            .and_then(|o| infer_value_width(func, known_defs, o, depth + 1))
                    })
            })
        }
        _ => instr.ty.map(|t| t.width).or_else(|| {
            instr
                .operands
                .first()
                .and_then(|o| infer_value_width(func, known_defs, o, depth + 1))
        }),
    }
}

fn infer_value_width(
    func: &ClifFunction,
    known_defs: &HashSet<String>,
    raw: &str,
    depth: u32,
) -> Option<u32> {
    if depth > 16 {
        return None;
    }
    let (base, _off) = parse_addr_expr(raw).ok()?;
    let canon = canonical_value_name(func, known_defs, &base)?;
    for b in &func.blocks {
        for (p, ty) in &b.params {
            if p == &canon {
                return Some(ty.width);
            }
        }
    }
    for b in &func.blocks {
        for ins in &b.instrs {
            if let Some(i) = ins.dests.iter().position(|d| d == &canon) {
                if let Some(w) = infer_instr_dest_width(func, known_defs, ins, i, depth + 1) {
                    return Some(w);
                }
            }
        }
    }
    None
}

fn region_entry_and_topo_check(
    func: &ClifFunction,
    region: &HashSet<u32>,
) -> Result<u32, SmtError> {
    let mut has_internal_pred: HashSet<u32> = HashSet::new();
    for bid in region {
        let pos = *func
            .block_by_id
            .get(bid)
            .ok_or_else(|| SmtError::Clif(format!("unknown region block{bid}")))?;
        let term = func.blocks[pos]
            .term
            .as_ref()
            .ok_or_else(|| SmtError::Clif(format!("block{bid} has no terminator")))?;
        for t in terminator_targets(term) {
            if region.contains(&t) {
                has_internal_pred.insert(t);
            }
        }
    }
    let mut entries: Vec<u32> = region
        .iter()
        .copied()
        .filter(|b| !has_internal_pred.contains(b))
        .collect();
    entries.sort_unstable();
    if entries.len() != 1 {
        return Err(SmtError::Clif(format!(
            "local region must be single-entry (found {} entry blocks)",
            entries.len()
        )));
    }
    Ok(entries[0])
}

fn capture_live_outs(
    env: &HashMap<String, SymVal>,
    aliases: &HashMap<String, String>,
    live_out_names: &[String],
    live_out_widths: &HashMap<String, u32>,
) -> Result<Vec<SymVal>, SmtError> {
    let mut out = Vec::with_capacity(live_out_names.len());
    for name in live_out_names {
        match resolve_val(name, env, aliases) {
            Ok(v) => out.push(v),
            Err(_) => {
                let w = *live_out_widths.get(name).ok_or_else(|| {
                    SmtError::Clif(format!(
                        "cannot determine width of live-out value '{name}'"
                    ))
                })?;
                out.push(SymVal::new(w, format!("(_ bv0 {w})")));
            }
        }
    }
    Ok(out)
}

#[allow(clippy::too_many_arguments)]
fn run_region_cfg(
    ctx: &mut SmtCtx,
    func: &ClifFunction,
    region: &HashSet<u32>,
    entry_block: u32,
    initial_params: Vec<SymVal>,
    initial_mem: String,
    initial_trace: TraceState,
    seed_env: &HashMap<String, SymVal>,
    live_out_names: &[String],
    live_out_widths: &HashMap<String, u32>,
) -> Result<RegionRunOutcome, SmtError> {
    let mut outcome = RegionRunOutcome::default();
    let cutpoints: HashSet<u32> = func
        .blocks
        .iter()
        .map(|b| b.id)
        .filter(|id| !region.contains(id))
        .collect();
    let topo = topo_order_with_cutpoints(func, entry_block, &cutpoints)?;
    if topo.len() != region.len() {
        return Err(SmtError::Clif(format!(
            "local region has {} blocks but only {} reachable from block{entry_block}",
            region.len(),
            topo.len()
        )));
    }
    let mut incoming: HashMap<u32, Vec<IncomingEdge>> = HashMap::new();
    incoming.insert(
        entry_block,
        vec![IncomingEdge {
            cond: "true".into(),
            params: initial_params,
            mem: initial_mem,
            trace: initial_trace,
        }],
    );
    let mut env: HashMap<String, SymVal> = seed_env.clone();

    for block_id in topo {
        ctx.ensure_budget()?;
        let pos = *func
            .block_by_id
            .get(&block_id)
            .ok_or_else(|| SmtError::Clif(format!("unknown block{block_id}")))?;
        let block = &func.blocks[pos];
        let Some(edges_in) = incoming.remove(&block_id) else {
            continue;
        };
        if edges_in.is_empty() {
            continue;
        }
        let conds: Vec<String> = edges_in.iter().map(|e| e.cond.clone()).collect();
        let live0 = ctx.or_many(&conds);
        if live0 == "false" {
            continue;
        }
        for (pi, (pname, pty)) in block.params.iter().enumerate() {
            let mut pairs = Vec::new();
            for e in &edges_in {
                if e.cond == "false" {
                    continue;
                }
                let v = e.params.get(pi).cloned().ok_or_else(|| {
                    SmtError::Clif(format!(
                        "block{block_id} edge passed {} params, expected {}",
                        e.params.len(),
                        block.params.len()
                    ))
                })?;
                pairs.push((e.cond.clone(), v));
            }
            let merged = merge_bv_pairs(ctx, pty.width, &pairs)?;
            env.insert(pname.clone(), merged);
        }
        let mem_pairs: Vec<(String, String)> = edges_in
            .iter()
            .filter(|e| e.cond != "false")
            .map(|e| (e.cond.clone(), e.mem.clone()))
            .collect();
        let mut mem = merge_mem_arr_pairs(ctx, &mem_pairs);
        let trace_pairs: Vec<(String, TraceState)> = edges_in
            .iter()
            .filter(|e| e.cond != "false")
            .map(|e| (e.cond.clone(), e.trace.clone()))
            .collect();
        let mut trace = merge_traces(ctx, &trace_pairs);
        let mut live = live0;

        for instr in &block.instrs {
            if live == "false" {
                break;
            }
            ctx.ensure_budget()?;
            let trap = eval_instr(
                ctx,
                func,
                &mut env,
                &func.aliases,
                &mut mem,
                &mut trace,
                instr,
            )?;
            if let Some(tc) = trap {
                if tc != "false" {
                    let trap_cond = ctx.and_bool(&live, &tc);
                    if trap_cond != "false" {
                        outcome.terms.push(RegionTermPath {
                            cond: trap_cond,
                            trapped: true,
                            ret_vals: zero_ret_vals(ctx, &func.returns),
                            mem: mem.clone(),
                            trace: trace.clone(),
                        });
                    }
                    let ntc = ctx.not_bool(&tc);
                    live = ctx.and_bool(&live, &ntc);
                }
            }
        }
        if live == "false" {
            continue;
        }
        let term = block
            .term
            .as_ref()
            .ok_or_else(|| SmtError::Clif(format!("block{block_id} has no terminator")))?;
        match term {
            ClifTerm::Jump { target } => {
                let params = eval_target_args(ctx, func, &env, &func.aliases, target)?;
                if cutpoints.contains(&target.block) {
                    let live_outs = capture_live_outs(
                        &env,
                        &func.aliases,
                        live_out_names,
                        live_out_widths,
                    )?;
                    outcome.edges.push(RegionEdgeOutcome {
                        target: target.block,
                        cond: live,
                        params,
                        live_outs,
                        mem,
                        trace,
                    });
                } else {
                    incoming.entry(target.block).or_default().push(IncomingEdge {
                        cond: live,
                        params,
                        mem,
                        trace,
                    });
                }
            }
            ClifTerm::Brif {
                cond,
                then_t,
                else_t,
            } => {
                let cv = resolve_val(cond, &env, &func.aliases)?;
                let truthy = ctx.truthy(&cv);
                let not_truthy = ctx.not_bool(&truthy);
                let then_cond = ctx.and_bool(&live, &truthy);
                let else_cond = ctx.and_bool(&live, &not_truthy);
                for (target, cond_t) in [(then_t, then_cond), (else_t, else_cond)] {
                    if cond_t == "false" {
                        continue;
                    }
                    let params = eval_target_args(ctx, func, &env, &func.aliases, target)?;
                    if cutpoints.contains(&target.block) {
                        let live_outs = capture_live_outs(
                            &env,
                            &func.aliases,
                            live_out_names,
                            live_out_widths,
                        )?;
                        outcome.edges.push(RegionEdgeOutcome {
                            target: target.block,
                            cond: cond_t,
                            params,
                            live_outs,
                            mem: mem.clone(),
                            trace: trace.clone(),
                        });
                    } else {
                        incoming.entry(target.block).or_default().push(IncomingEdge {
                            cond: cond_t,
                            params,
                            mem: mem.clone(),
                            trace: trace.clone(),
                        });
                    }
                }
            }
            ClifTerm::Return { vals } => {
                if vals.len() != func.returns.len() {
                    return Err(SmtError::Clif(format!(
                        "block{block_id} returns {} values, signature has {}",
                        vals.len(),
                        func.returns.len()
                    )));
                }
                let mut ret_vals = Vec::new();
                for (i, vn) in vals.iter().enumerate() {
                    let v = resolve_val(vn, &env, &func.aliases)?;
                    let expected = func.returns[i].width;
                    if v.width != expected {
                        return Err(SmtError::Clif(format!(
                            "return value {vn} width {} != expected {}",
                            v.width, expected
                        )));
                    }
                    ret_vals.push(v);
                }
                outcome.terms.push(RegionTermPath {
                    cond: live,
                    trapped: false,
                    ret_vals,
                    mem,
                    trace,
                });
            }
            ClifTerm::Trap { .. } => {
                outcome.terms.push(RegionTermPath {
                    cond: live,
                    trapped: true,
                    ret_vals: zero_ret_vals(ctx, &func.returns),
                    mem,
                    trace,
                });
            }
            ClifTerm::ReturnCall { callee, args, .. } => {
                let mut arg_vals = Vec::new();
                for a in args {
                    arg_vals.push(resolve_val(a, &env, &func.aliases)?);
                }
                let ret_types = function_call_return_types(func, callee)?;
                let results = emit_call_with_trace(
                    ctx,
                    func,
                    callee,
                    &arg_vals,
                    &ret_types,
                    &mut mem,
                    &mut trace,
                )?;
                if results.len() != func.returns.len() {
                    return Err(SmtError::Clif(format!(
                        "return_call results count {} != function returns {}",
                        results.len(),
                        func.returns.len()
                    )));
                }
                let mut ret_vals = Vec::new();
                for (i, rv) in results.into_iter().enumerate() {
                    let expected = func.returns[i].width;
                    if rv.width != expected {
                        return Err(SmtError::Clif(format!(
                            "return_call result width {} != expected {}",
                            rv.width, expected
                        )));
                    }
                    ret_vals.push(rv);
                }
                outcome.terms.push(RegionTermPath {
                    cond: live,
                    trapped: false,
                    ret_vals,
                    mem,
                    trace,
                });
            }
        }
    }
    Ok(outcome)
}

#[derive(Clone, Debug)]
struct RegionEdgeSummary {
    cond: String,
    params: Vec<SymVal>,
    live_outs: Vec<SymVal>,
    mem: String,
    trace: TraceState,
}

fn summarize_region_target(
    ctx: &mut SmtCtx,
    edges: &[RegionEdgeOutcome],
    target: u32,
) -> Result<Option<RegionEdgeSummary>, SmtError> {
    let active: Vec<&RegionEdgeOutcome> = edges
        .iter()
        .filter(|e| e.target == target && e.cond != "false")
        .collect();
    if active.is_empty() {
        return Ok(None);
    }
    let conds: Vec<String> = active.iter().map(|e| e.cond.clone()).collect();
    let cond = ctx.or_many(&conds);
    let nparams = active.last().unwrap().params.len();
    let mut params = Vec::new();
    for j in 0..nparams {
        let w = active.last().unwrap().params[j].width;
        let mut pairs = Vec::new();
        for e in &active {
            let v = e.params.get(j).cloned().ok_or_else(|| {
                SmtError::Clif(format!(
                    "inconsistent params arity on edge to block{target}"
                ))
            })?;
            if v.width != w {
                return Err(SmtError::Clif(format!(
                    "inconsistent param width on edge to block{target}"
                )));
            }
            pairs.push((e.cond.clone(), v));
        }
        params.push(merge_bv_pairs(ctx, w, &pairs)?);
    }
    let nlive = active.last().unwrap().live_outs.len();
    let mut live_outs = Vec::new();
    for j in 0..nlive {
        let w = active.last().unwrap().live_outs[j].width;
        let mut pairs = Vec::new();
        for e in &active {
            let v = e.live_outs.get(j).cloned().ok_or_else(|| {
                SmtError::Clif("inconsistent live-out arity on region edge".into())
            })?;
            if v.width != w {
                return Err(SmtError::Clif(
                    "inconsistent live-out width on region edge".into(),
                ));
            }
            pairs.push((e.cond.clone(), v));
        }
        live_outs.push(merge_bv_pairs(ctx, w, &pairs)?);
    }
    let mem_pairs: Vec<(String, String)> = active
        .iter()
        .map(|e| (e.cond.clone(), e.mem.clone()))
        .collect();
    let mem = merge_mem_arr_pairs(ctx, &mem_pairs);
    let trace_pairs: Vec<(String, TraceState)> = active
        .iter()
        .map(|e| (e.cond.clone(), e.trace.clone()))
        .collect();
    let trace = merge_traces(ctx, &trace_pairs);
    Ok(Some(RegionEdgeSummary {
        cond,
        params,
        live_outs,
        mem,
        trace,
    }))
}

#[derive(Clone, Debug)]
struct RegionTermSummary {
    trap_cond: String,
    normal_cond: String,
    ret_vals: Vec<SymVal>,
    mem: String,
    trace: TraceState,
}

fn summarize_region_terms(
    ctx: &mut SmtCtx,
    func: &ClifFunction,
    terms: &[RegionTermPath],
) -> Result<Option<RegionTermSummary>, SmtError> {
    let active: Vec<&RegionTermPath> = terms.iter().filter(|t| t.cond != "false").collect();
    if active.is_empty() {
        return Ok(None);
    }
    let trap_conds: Vec<String> = active
        .iter()
        .filter(|t| t.trapped)
        .map(|t| t.cond.clone())
        .collect();
    let normal_conds: Vec<String> = active
        .iter()
        .filter(|t| !t.trapped)
        .map(|t| t.cond.clone())
        .collect();
    let trap_cond = ctx.or_many(&trap_conds);
    let normal_cond = ctx.or_many(&normal_conds);
    let mut ret_vals = Vec::new();
    for j in 0..func.returns.len() {
        let w = func.returns[j].width;
        let mut pairs = Vec::new();
        for t in &active {
            let v = t.ret_vals.get(j).cloned().ok_or_else(|| {
                SmtError::Clif("inconsistent return arity in region terminal path".into())
            })?;
            if v.width != w {
                return Err(SmtError::Clif(
                    "inconsistent return width in region terminal path".into(),
                ));
            }
            pairs.push((t.cond.clone(), v));
        }
        ret_vals.push(merge_bv_pairs(ctx, w, &pairs)?);
    }
    let mem_pairs: Vec<(String, String)> = active
        .iter()
        .map(|t| (t.cond.clone(), t.mem.clone()))
        .collect();
    let mem = merge_mem_arr_pairs(ctx, &mem_pairs);
    let trace_pairs: Vec<(String, TraceState)> = active
        .iter()
        .map(|t| (t.cond.clone(), t.trace.clone()))
        .collect();
    let trace = merge_traces(ctx, &trace_pairs);
    Ok(Some(RegionTermSummary {
        trap_cond,
        normal_cond,
        ret_vals,
        mem,
        trace,
    }))
}

fn push_bool_neq(ctx: &mut SmtCtx, a: &str, b: &str, out: &mut Vec<String>) {
    if a == b {
        return;
    }
    if a == "false" {
        out.push(b.to_string());
        return;
    }
    if b == "false" {
        out.push(a.to_string());
        return;
    }
    out.push(ctx.bind_bool(format!("(not (= {a} {b}))")));
}

fn push_symval_vec_diffs(ctx: &mut SmtCtx, a: &[SymVal], b: &[SymVal], diffs: &mut Vec<String>) {
    if a.len() != b.len() {
        diffs.push("true".into());
        return;
    }
    for (x, y) in a.iter().zip(b.iter()) {
        if x.width != y.width {
            diffs.push("true".into());
        } else if x.term != y.term {
            diffs.push(ctx.bind_bool(format!("(not (= {} {}))", x.term, y.term)));
        }
    }
}

fn region_equiv_violation(
    ctx: &mut SmtCtx,
    orig: &ClifFunction,
    cand: &ClifFunction,
    orig_run: &RegionRunOutcome,
    cand_run: &RegionRunOutcome,
) -> Result<String, SmtError> {
    let mut violations: Vec<String> = Vec::new();

    // Exit-edge equivalence per outside target block.
    let mut targets: BTreeSet<u32> = BTreeSet::new();
    for e in &orig_run.edges {
        targets.insert(e.target);
    }
    for e in &cand_run.edges {
        targets.insert(e.target);
    }
    for t in targets {
        let o_sum = summarize_region_target(ctx, &orig_run.edges, t)?;
        let c_sum = summarize_region_target(ctx, &cand_run.edges, t)?;
        let o_cond = o_sum
            .as_ref()
            .map(|s| s.cond.clone())
            .unwrap_or_else(|| "false".into());
        let c_cond = c_sum
            .as_ref()
            .map(|s| s.cond.clone())
            .unwrap_or_else(|| "false".into());
        push_bool_neq(ctx, &o_cond, &c_cond, &mut violations);
        if let (Some(os), Some(cs)) = (o_sum, c_sum) {
            let both = ctx.and_bool(&os.cond, &cs.cond);
            if both == "false" {
                continue;
            }
            let mut diffs = Vec::new();
            push_symval_vec_diffs(ctx, &os.params, &cs.params, &mut diffs);
            push_symval_vec_diffs(ctx, &os.live_outs, &cs.live_outs, &mut diffs);
            if os.mem != cs.mem {
                diffs.push(ctx.bind_bool(format!("(not (= {} {}))", os.mem, cs.mem)));
            }
            ctx.assert_trace_eq_terms(&os.trace, &cs.trace, &mut diffs);
            if !diffs.is_empty() {
                let diff = ctx.or_many(&diffs);
                violations.push(ctx.and_bool(&both, &diff));
            }
        }
    }

    // Terminal (return / trap / tail-call) equivalence within the region.
    let o_term = summarize_region_terms(ctx, orig, &orig_run.terms)?;
    let c_term = summarize_region_terms(ctx, cand, &cand_run.terms)?;
    match (o_term, c_term) {
        (None, None) => {}
        (Some(os), Some(cs)) => {
            push_bool_neq(ctx, &os.trap_cond, &cs.trap_cond, &mut violations);
            push_bool_neq(ctx, &os.normal_cond, &cs.normal_cond, &mut violations);
            if os.ret_vals.len() != cs.ret_vals.len() {
                violations.push("true".into());
            } else {
                let mut diffs = Vec::new();
                push_symval_vec_diffs(ctx, &os.ret_vals, &cs.ret_vals, &mut diffs);
                if !diffs.is_empty() {
                    let both_norm = ctx.and_bool(&os.normal_cond, &cs.normal_cond);
                    if both_norm != "false" {
                        let d = ctx.or_many(&diffs);
                        violations.push(ctx.and_bool(&both_norm, &d));
                    }
                }
            }
            if os.mem != cs.mem {
                violations.push(ctx.bind_bool(format!("(not (= {} {}))", os.mem, cs.mem)));
            }
            ctx.assert_trace_eq_terms(&os.trace, &cs.trace, &mut violations);
        }
        (Some(os), None) => {
            push_bool_neq(ctx, &os.trap_cond, "false", &mut violations);
            push_bool_neq(ctx, &os.normal_cond, "false", &mut violations);
        }
        (None, Some(cs)) => {
            push_bool_neq(ctx, "false", &cs.trap_cond, &mut violations);
            push_bool_neq(ctx, "false", &cs.normal_cond, &mut violations);
        }
    }

    if violations.is_empty() {
        Ok("false".into())
    } else {
        Ok(ctx.or_many(&violations))
    }
}

#[allow(clippy::too_many_arguments)]
fn verify_region_blocks(
    orig: &ClifFunction,
    cand: &ClifFunction,
    region_slice: &[u32],
    meta: &CallMeta,
    guards: &[ClifParamGuard],
    z3_bin: &str,
    timeout_ms: u32,
) -> Result<SmtOutcome, SmtError> {
    if region_slice.is_empty() {
        return Err(SmtError::Clif("verify_clif_region requires at least one block".into()));
    }
    validate_signatures(orig, cand)?;
    if !function_tables_equal(orig, cand) {
        return Err(SmtError::Clif(
            "local region verification requires identical alias/global/sig/fn tables and entry block"
                .into(),
        ));
    }
    let mut region: HashSet<u32> = HashSet::new();
    for id in region_slice {
        if !region.insert(*id) {
            return Err(SmtError::Clif(format!(
                "duplicate block{id} in region block list"
            )));
        }
        if !orig.block_by_id.contains_key(id) || !cand.block_by_id.contains_key(id) {
            return Err(SmtError::Clif(format!(
                "region block{id} missing from orig or cand function"
            )));
        }
    }

    let orig_entry = region_entry_and_topo_check(orig, &region)?;
    let cand_entry = region_entry_and_topo_check(cand, &region)?;
    if orig_entry != cand_entry {
        return Err(SmtError::Clif(format!(
            "region entry block mismatch: orig block{orig_entry} vs cand block{cand_entry}"
        )));
    }
    let entry_block = orig_entry;

    let orig_known = collect_known_defs(orig);
    let cand_known = collect_known_defs(cand);
    let (orig_ins, orig_outs) = analyze_region_io(orig, &region, &orig_known)?;
    let (_cand_ins, cand_outs) = analyze_region_io(cand, &region, &cand_known)?;

    let mut live_in_names: BTreeSet<String> = orig_ins.union(&_cand_ins).cloned().collect();
    let live_out_names: Vec<String> = orig_outs.union(&cand_outs).cloned().collect();
    let _ = &mut live_in_names;

    // Every live-out observed outside must be produced inside the region in both
    // functions (otherwise the slice boundary is not a valid compositional frame).
    let orig_defs_region = region_defined_names(orig, &region);
    let cand_defs_region = region_defined_names(cand, &region);
    for name in &live_out_names {
        if !orig_defs_region.contains(name) || !cand_defs_region.contains(name) {
            return Err(SmtError::Clif(format!(
                "live-out value '{name}' is not defined inside the region for both functions"
            )));
        }
    }

    let mut live_in_widths: HashMap<String, u32> = HashMap::new();
    for name in &live_in_names {
        let wo = infer_value_width(orig, &orig_known, name, 0).ok_or_else(|| {
            SmtError::Clif(format!("cannot infer width of live-in value '{name}'"))
        })?;
        let wc = infer_value_width(cand, &cand_known, name, 0).ok_or_else(|| {
            SmtError::Clif(format!("cannot infer width of live-in value '{name}'"))
        })?;
        if wo != wc {
            return Err(SmtError::Clif(format!(
                "live-in value '{name}' width mismatch: orig i{wo}, cand i{wc}"
            )));
        }
        live_in_widths.insert(name.clone(), wo);
    }
    let mut live_out_widths: HashMap<String, u32> = HashMap::new();
    for name in &live_out_names {
        let wo = infer_value_width(orig, &orig_known, name, 0).ok_or_else(|| {
            SmtError::Clif(format!("cannot infer width of live-out value '{name}'"))
        })?;
        let wc = infer_value_width(cand, &cand_known, name, 0).ok_or_else(|| {
            SmtError::Clif(format!("cannot infer width of live-out value '{name}'"))
        })?;
        if wo != wc {
            return Err(SmtError::Clif(format!(
                "live-out value '{name}' width mismatch: orig i{wo}, cand i{wc}"
            )));
        }
        live_out_widths.insert(name.clone(), wo);
    }

    // Entry params of the region are shared symbolic inputs.
    let orig_entry_pos = orig.block_by_id[&entry_block];
    let cand_entry_pos = cand.block_by_id[&entry_block];
    let orig_entry_params_decl = &orig.blocks[orig_entry_pos].params;
    let cand_entry_params_decl = &cand.blocks[cand_entry_pos].params;
    if orig_entry_params_decl.len() != cand_entry_params_decl.len() {
        return Err(SmtError::Clif(
            "region entry block param count mismatch between orig and cand".into(),
        ));
    }
    for (i, ((_, ot), (_, ct))) in orig_entry_params_decl
        .iter()
        .zip(cand_entry_params_decl.iter())
        .enumerate()
    {
        if ot.width != ct.width {
            return Err(SmtError::Clif(format!(
                "region entry param {i} type mismatch: {} vs {} bits",
                ot.width, ct.width
            )));
        }
    }

    let mut ctx = SmtCtx::new(meta);
    let (args, mem0, trace0) = declare_shared_inputs(&mut ctx, orig);
    let guard_term = build_guards_terms(&mut ctx, orig, &args, guards)?;

    let is_func_entry =
        entry_block == orig.entry_block && entry_block == cand.entry_block;
    let initial_params: Vec<SymVal> = if is_func_entry {
        if orig_entry_params_decl.len() != args.len() {
            return Err(SmtError::Clif(format!(
                "entry block{entry_block} has {} params but function has {} params",
                orig_entry_params_decl.len(),
                args.len()
            )));
        }
        for (i, (_, ty)) in orig_entry_params_decl.iter().enumerate() {
            if ty.width != args[i].width {
                return Err(SmtError::Clif(format!(
                    "entry block param {i} width {} != function param {}",
                    ty.width, args[i].width
                )));
            }
        }
        args.clone()
    } else {
        let mut v = Vec::new();
        for (i, (_, ty)) in orig_entry_params_decl.iter().enumerate() {
            let name = ctx.fresh_bv_const(&format!("reg_p{i}_"), ty.width);
            v.push(SymVal::new(ty.width, name));
        }
        v
    };

    let mut entry_param_index_orig: HashMap<String, usize> = HashMap::new();
    if let Some(&pos) = orig.block_by_id.get(&orig.entry_block) {
        let b = &orig.blocks[pos];
        if b.params.len() == args.len() {
            for (i, (n, _)) in b.params.iter().enumerate() {
                entry_param_index_orig.insert(n.clone(), i);
            }
        }
    }
    let mut entry_param_index_cand: HashMap<String, usize> = HashMap::new();
    if let Some(&pos) = cand.block_by_id.get(&cand.entry_block) {
        let b = &cand.blocks[pos];
        if b.params.len() == args.len() {
            for (i, (n, _)) in b.params.iter().enumerate() {
                entry_param_index_cand.insert(n.clone(), i);
            }
        }
    }

    let mut seed_env: HashMap<String, SymVal> = HashMap::new();
    for name in &live_in_names {
        let w = live_in_widths[name];
        if let Some(&i) = entry_param_index_orig.get(name) {
            if i < args.len() && args[i].width == w {
                seed_env.insert(name.clone(), args[i].clone());
                continue;
            }
        }
        if let Some(&i) = entry_param_index_cand.get(name) {
            if i < args.len() && args[i].width == w {
                seed_env.insert(name.clone(), args[i].clone());
                continue;
            }
        }
        let nm = ctx.fresh_bv_const(&format!("reg_in_{}_", sanitize(name)), w);
        seed_env.insert(name.clone(), SymVal::new(w, nm));
    }

    let orig_run = run_region_cfg(
        &mut ctx,
        orig,
        &region,
        entry_block,
        initial_params.clone(),
        mem0.clone(),
        trace0.clone(),
        &seed_env,
        &live_out_names,
        &live_out_widths,
    )?;
    let cand_run = run_region_cfg(
        &mut ctx,
        cand,
        &region,
        entry_block,
        initial_params,
        mem0,
        trace0,
        &seed_env,
        &live_out_names,
        &live_out_widths,
    )?;
    if orig_run.edges.is_empty()
        && orig_run.terms.is_empty()
        && cand_run.edges.is_empty()
        && cand_run.terms.is_empty()
    {
        return Err(SmtError::Clif(
            "local region produced no boundary outcomes".into(),
        ));
    }

    let violation = region_equiv_violation(&mut ctx, orig, cand, &orig_run, &cand_run)?;
    let mut asserts = Vec::new();
    if guard_term != "true" {
        asserts.push(guard_term);
    }
    asserts.push(violation);
    check_script(&ctx, &asserts, z3_bin, timeout_ms)
}

/// Explicitly check a local block region (`region_slice` block ids) for
/// equivalence. This is a diagnostic/local-slice query: it slices only the
/// requested blocks with fresh symbolic live-ins, symbolic initial memory, and
/// checks exact exit-target/args/live-outs/memory/trap/trace equivalence.
pub fn verify_clif_region(
    orig_clif: &str,
    cand_clif: &str,
    region_slice: &[u32],
    z3_bin: &str,
    timeout_ms: u32,
    param_guards: &[ClifParamGuard],
) -> Result<SmtOutcome, SmtError> {
    match verify_clif_region_inner(
        orig_clif,
        cand_clif,
        region_slice,
        z3_bin,
        timeout_ms,
        param_guards,
    ) {
        Ok(outcome) => Ok(outcome),
        Err(err) if is_budget_err(&err) => Ok(SmtOutcome::Unknown {
            detail: err.to_string(),
        }),
        Err(err) => Err(err),
    }
}

fn verify_clif_region_inner(
    orig_clif: &str,
    cand_clif: &str,
    region_slice: &[u32],
    z3_bin: &str,
    timeout_ms: u32,
    param_guards: &[ClifParamGuard],
) -> Result<SmtOutcome, SmtError> {
    let orig = parse_clif_function(orig_clif).map_err(SmtError::Clif)?;
    let cand = parse_clif_function(cand_clif).map_err(SmtError::Clif)?;
    validate_signatures(&orig, &cand)?;
    let meta = collect_call_meta(&orig, &cand);
    verify_region_blocks(
        &orig,
        &cand,
        region_slice,
        &meta,
        param_guards,
        z3_bin,
        timeout_ms,
    )
}

fn changed_block_components(
    orig: &ClifFunction,
    cand: &ClifFunction,
    changed: &HashSet<u32>,
) -> Vec<Vec<u32>> {
    let mut undirected: HashMap<u32, HashSet<u32>> = HashMap::new();
    for id in changed {
        undirected.insert(*id, HashSet::new());
    }
    for f in [orig, cand] {
        for bid in changed {
            if let Some(&pos) = f.block_by_id.get(bid) {
                if let Some(t) = &f.blocks[pos].term {
                    for target in terminator_targets(t) {
                        if changed.contains(&target) && target != *bid {
                            undirected.entry(*bid).or_default().insert(target);
                            undirected.entry(target).or_default().insert(*bid);
                        }
                    }
                }
            }
        }
    }
    let mut seen = HashSet::new();
    let mut comps = Vec::new();
    let mut sorted: Vec<u32> = changed.iter().copied().collect();
    sorted.sort_unstable();
    for start in sorted {
        if !seen.insert(start) {
            continue;
        }
        let mut stack = vec![start];
        let mut comp = Vec::new();
        while let Some(u) = stack.pop() {
            comp.push(u);
            if let Some(nbrs) = undirected.get(&u) {
                for v in nbrs {
                    if seen.insert(*v) {
                        stack.push(*v);
                    }
                }
            }
        }
        comp.sort_unstable();
        comps.push(comp);
    }
    comps
}

fn try_local_region_fast_path(
    orig: &ClifFunction,
    cand: &ClifFunction,
    meta: &CallMeta,
    guards: &[ClifParamGuard],
    z3_bin: &str,
    timeout_ms: u32,
) -> Result<Option<SmtOutcome>, SmtError> {
    if !function_tables_equal(orig, cand) {
        return Ok(None);
    }
    if orig.blocks.len() != cand.blocks.len() {
        return Ok(None);
    }
    let orig_ids: HashSet<u32> = orig.blocks.iter().map(|b| b.id).collect();
    let cand_ids: HashSet<u32> = cand.blocks.iter().map(|b| b.id).collect();
    if orig_ids != cand_ids {
        return Ok(None);
    }
    let mut changed: HashSet<u32> = HashSet::new();
    for ob in &orig.blocks {
        let cpos = *cand
            .block_by_id
            .get(&ob.id)
            .ok_or_else(|| SmtError::Clif(format!("missing block{} in cand", ob.id)))?;
        if ob != &cand.blocks[cpos] {
            changed.insert(ob.id);
        }
    }
    if changed.is_empty() {
        return Ok(Some(SmtOutcome::ProvenEquivalent));
    }
    let comps = changed_block_components(orig, cand, &changed);
    if comps.iter().any(|c| c.len() > MAX_LOCAL_REGION_BLOCKS) {
        return Ok(None);
    }
    for comp in comps {
        match verify_region_blocks(orig, cand, &comp, meta, guards, z3_bin, timeout_ms) {
            Ok(SmtOutcome::ProvenEquivalent) => {}
            Ok(SmtOutcome::Disproven { model }) => {
                // A local slice counterexample is only a true whole-function
                // counterexample when the region starts at the function entry
                // (no dominating path preconditions).
                let is_entry_region = comp.contains(&orig.entry_block)
                    && comp.contains(&cand.entry_block)
                    && orig.entry_block == cand.entry_block;
                if is_entry_region {
                    return Ok(Some(SmtOutcome::Disproven { model }));
                }
                return Ok(None);
            }
            Ok(SmtOutcome::Unknown { .. }) | Err(_) => return Ok(None),
        }
    }
    Ok(Some(SmtOutcome::ProvenEquivalent))
}

// ---------------------------------------------------------------------------
// Public entry point
// ---------------------------------------------------------------------------

/// Prove two Cranelift CLIF functions behaviorally equivalent (including traps, final
/// 64-bit memory array, and ordered opaque call trace) using Z3 `QF_ABV` (and
/// `QF_AUFBV` when opaque calls are present).
pub fn verify_clif_equiv(
    orig_clif: &str,
    cand_clif: &str,
    z3_bin: &str,
    timeout_ms: u32,
    param_guards: &[ClifParamGuard],
) -> Result<SmtOutcome, SmtError> {
    match verify_clif_equiv_inner(orig_clif, cand_clif, z3_bin, timeout_ms, param_guards) {
        Ok(outcome) => Ok(outcome),
        Err(err) if is_budget_err(&err) => Ok(SmtOutcome::Unknown {
            detail: err.to_string(),
        }),
        Err(err) => Err(err),
    }
}

fn verify_clif_equiv_inner(
    orig_clif: &str,
    cand_clif: &str,
    z3_bin: &str,
    timeout_ms: u32,
    param_guards: &[ClifParamGuard],
) -> Result<SmtOutcome, SmtError> {
    let orig = parse_clif_function(orig_clif).map_err(SmtError::Clif)?;
    let cand = parse_clif_function(cand_clif).map_err(SmtError::Clif)?;
    validate_signatures(&orig, &cand)?;
    let meta = collect_call_meta(&orig, &cand);
    if let Some(outcome) =
        try_local_region_fast_path(&orig, &cand, &meta, param_guards, z3_bin, timeout_ms)?
    {
        return Ok(outcome);
    }
    let orig_an = analyze_cfg(&orig)?;
    let cand_an = analyze_cfg(&cand)?;
    if !orig_an.has_cycle && !cand_an.has_cycle {
        verify_acyclic(&orig, &cand, &meta, param_guards, z3_bin, timeout_ms)
    } else {
        verify_loops(&orig, &cand, &meta, param_guards, z3_bin, timeout_ms)
    }
}
