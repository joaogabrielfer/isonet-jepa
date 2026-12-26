//! Bottom-Up Enumerative "Alien Identity" Miner (Step A7).
//!
//! Automatically discovers non-obvious, 100% 64-bit Z3 `--trap-overflow`-proven,
//! real Cranelift 0.139-faster identities that `egg(Extended)` FAILS to find:
//!   1. Enumerates compact fast target ASTs (size 1..=4) per signature, hashing by
//!      exact 16-probe `(outputs, trap_mask_u16)` so overflow-trap behavior matches before Z3!
//!   2. Streams rich branchy/arithmetic/bitwise ASTs + real Milo regions into the table.
//!   3. Verifies every strictly-cheaper-Cranelift collision with Z3 `--trap-overflow` and
//!      retains ONLY pairs that strictly beat `egg(Extended)` in compiled Cranelift 0.139!

use core_lang::{detokenize_ids, tokenize_ids, Expr, Type};
use data_gen::egraph::RuleSet;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use serde_json::{json, Value as Json};
use std::collections::{HashMap, HashSet};
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::time::Instant;
use verifier::{
    check_equiv_z3_with_bounds, compile_clif_cost, egg_superoptimize, ClifCost, SmtOutcome,
};

const PROBES_A: [i64; 16] = [
    0, 1, -1, 2, -2, 3, 7, -8, 15, 32, -33, 64, 255, -257, 1024, 65535,
];
const PROBES_B: [i64; 16] = [
    1, 0, -1, 3, 2, -5, 7, 8, -16, 31, 63, -64, 128, 255, -1024, 4,
];
// Extra 64-bit corner-case & overflow stress probes checked BEFORE spawning Z3!
const STRESS_A: [i64; 12] = [
    i64::MIN, i64::MAX, i64::MIN + 1, i64::MAX - 1, -4_294_967_296, 4_294_967_296,
    2_147_483_647, -2_147_483_648, 0x5555_5555_5555_5555, -0x5555_5555_5555_5555,
    1_000_000_007, -999_999_937,
];
const STRESS_B: [i64; 12] = [
    i64::MAX, i64::MIN, -1, 1, 2, -2, 2_147_483_648, -2_147_483_647,
    -0x2AAA_AAAA_AAAA_AAAA, 0x1234_5678_9ABC_DEF0, 0, 17,
];

fn stress_equiv(a: &Expr, b: &Expr, arity: usize) -> bool {
    for i in 0..STRESS_A.len() {
        let env: &[EvalRes] = if arity == 1 {
            &[EvalRes::Int(STRESS_A[i])]
        } else {
            &[EvalRes::Int(STRESS_A[i]), EvalRes::Int(STRESS_B[i])]
        };
        if eval_trap(a, env) != eval_trap(b, env) {
            return false;
        }
    }
    true
}

#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
enum EvalRes {
    Int(i64),
    Bool(bool),
    Trap,
}

/// Ultra-fast direct 64-bit trapping evaluator (matching Milo `--trap-overflow` 1-to-1).
fn eval_trap(e: &Expr, env: &[EvalRes]) -> EvalRes {
    match e {
        Expr::Int(n) => EvalRes::Int(*n),
        Expr::Bool(b) => EvalRes::Bool(*b),
        Expr::Var(idx) => {
            let pos = match env.len().checked_sub(1 + (*idx as usize)) {
                Some(p) => p,
                None => return EvalRes::Trap,
            };
            env[pos]
        }
        Expr::Neg(a) => match eval_trap(a, env) {
            EvalRes::Int(v) => v.checked_neg().map_or(EvalRes::Trap, EvalRes::Int),
            _ => EvalRes::Trap,
        },
        Expr::Abs(a) => match eval_trap(a, env) {
            EvalRes::Int(v) => v.checked_abs().map_or(EvalRes::Trap, EvalRes::Int),
            _ => EvalRes::Trap,
        },
        Expr::Not(a) => match eval_trap(a, env) {
            EvalRes::Bool(b) => EvalRes::Bool(!b),
            _ => EvalRes::Trap,
        },
        Expr::Add(a, b) => match (eval_trap(a, env), eval_trap(b, env)) {
            (EvalRes::Int(x), EvalRes::Int(y)) => x.checked_add(y).map_or(EvalRes::Trap, EvalRes::Int),
            _ => EvalRes::Trap,
        },
        Expr::Sub(a, b) => match (eval_trap(a, env), eval_trap(b, env)) {
            (EvalRes::Int(x), EvalRes::Int(y)) => x.checked_sub(y).map_or(EvalRes::Trap, EvalRes::Int),
            _ => EvalRes::Trap,
        },
        Expr::Mul(a, b) => match (eval_trap(a, env), eval_trap(b, env)) {
            (EvalRes::Int(x), EvalRes::Int(y)) => x.checked_mul(y).map_or(EvalRes::Trap, EvalRes::Int),
            _ => EvalRes::Trap,
        },
        Expr::Div(a, b) => match (eval_trap(a, env), eval_trap(b, env)) {
            (EvalRes::Int(x), EvalRes::Int(y)) => x.checked_div(y).map_or(EvalRes::Trap, EvalRes::Int),
            _ => EvalRes::Trap,
        },
        Expr::Rem(a, b) => match (eval_trap(a, env), eval_trap(b, env)) {
            (EvalRes::Int(x), EvalRes::Int(y)) => x.checked_rem(y).map_or(EvalRes::Trap, EvalRes::Int),
            _ => EvalRes::Trap,
        },
        Expr::BitAnd(a, b) => match (eval_trap(a, env), eval_trap(b, env)) {
            (EvalRes::Int(x), EvalRes::Int(y)) => EvalRes::Int(x & y),
            _ => EvalRes::Trap,
        },
        Expr::BitOr(a, b) => match (eval_trap(a, env), eval_trap(b, env)) {
            (EvalRes::Int(x), EvalRes::Int(y)) => EvalRes::Int(x | y),
            _ => EvalRes::Trap,
        },
        Expr::BitXor(a, b) => match (eval_trap(a, env), eval_trap(b, env)) {
            (EvalRes::Int(x), EvalRes::Int(y)) => EvalRes::Int(x ^ y),
            _ => EvalRes::Trap,
        },
        Expr::Shl(a, b) => match (eval_trap(a, env), eval_trap(b, env)) {
            (EvalRes::Int(x), EvalRes::Int(y)) => EvalRes::Int(x.wrapping_shl((y & 63) as u32)),
            _ => EvalRes::Trap,
        },
        Expr::Shr(a, b) => match (eval_trap(a, env), eval_trap(b, env)) {
            (EvalRes::Int(x), EvalRes::Int(y)) => EvalRes::Int(x.wrapping_shr((y & 63) as u32)),
            _ => EvalRes::Trap,
        },
        Expr::Min(a, b) => match (eval_trap(a, env), eval_trap(b, env)) {
            (EvalRes::Int(x), EvalRes::Int(y)) => EvalRes::Int(x.min(y)),
            _ => EvalRes::Trap,
        },
        Expr::Max(a, b) => match (eval_trap(a, env), eval_trap(b, env)) {
            (EvalRes::Int(x), EvalRes::Int(y)) => EvalRes::Int(x.max(y)),
            _ => EvalRes::Trap,
        },
        Expr::Eq(a, b) => match (eval_trap(a, env), eval_trap(b, env)) {
            (EvalRes::Int(x), EvalRes::Int(y)) => EvalRes::Bool(x == y),
            _ => EvalRes::Trap,
        },
        Expr::Ne(a, b) => match (eval_trap(a, env), eval_trap(b, env)) {
            (EvalRes::Int(x), EvalRes::Int(y)) => EvalRes::Bool(x != y),
            _ => EvalRes::Trap,
        },
        Expr::Lt(a, b) => match (eval_trap(a, env), eval_trap(b, env)) {
            (EvalRes::Int(x), EvalRes::Int(y)) => EvalRes::Bool(x < y),
            _ => EvalRes::Trap,
        },
        Expr::Le(a, b) => match (eval_trap(a, env), eval_trap(b, env)) {
            (EvalRes::Int(x), EvalRes::Int(y)) => EvalRes::Bool(x <= y),
            _ => EvalRes::Trap,
        },
        Expr::If(c, t, f) => match eval_trap(c, env) {
            EvalRes::Bool(true) => eval_trap(t, env),
            EvalRes::Bool(false) => eval_trap(f, env),
            _ => EvalRes::Trap,
        },
        Expr::App(fn_e, arg_e) => {
            if let Expr::Lam(_, body) = fn_e.as_ref() {
                let av = eval_trap(arg_e, env);
                if matches!(av, EvalRes::Trap) {
                    return EvalRes::Trap;
                }
                let mut next = env.to_vec();
                next.push(av);
                eval_trap(body, &next)
            } else {
                EvalRes::Trap
            }
        }
        _ => EvalRes::Trap,
    }
}

type SigKey = [EvalRes; 16];

fn eval_sig(body: &Expr, arity: usize) -> SigKey {
    let mut out = [EvalRes::Trap; 16];
    for i in 0..16 {
        out[i] = if arity == 1 {
            eval_trap(body, &[EvalRes::Int(PROBES_A[i])])
        } else {
            eval_trap(body, &[EvalRes::Int(PROBES_A[i]), EvalRes::Int(PROBES_B[i])])
        };
    }
    out
}

fn clif_key(c: ClifCost) -> (u32, u32, u32, u32, u32) {
    (
        c.clif_cycles + 2 * c.clif_branches,
        c.clif_cells,
        c.clif_cycles,
        c.native_bytes,
        c.clif_ops,
    )
}

fn wrap_fn(body: Expr, arity: usize) -> Expr {
    if arity == 1 {
        Expr::lam(Type::Int, body)
    } else {
        Expr::lam(Type::Int, Expr::lam(Type::Int, body))
    }
}

fn fn_type_ids(arity: usize, ret_bool: bool) -> Vec<u8> {
    let ret = if ret_bool { 4u8 } else { 3u8 }; // ID_T_BOOL=4, ID_T_INT=3, ID_T_ARROW=8
    if arity == 1 {
        vec![8, 3, ret]
    } else {
        vec![8, 3, 8, 3, ret]
    }
}

fn fn_type(arity: usize, ret_bool: bool) -> Type {
    let ret = if ret_bool { Type::Bool } else { Type::Int };
    if arity == 1 {
        Type::arrow(Type::Int, ret)
    } else {
        Type::arrow(Type::Int, Type::arrow(Type::Int, ret))
    }
}

/// Enumerate compact branchless target expressions (depth <= 2, size <= 5) for fast hash lookup.
fn enumerate_fast_targets(arity: usize, ret_bool: bool) -> HashMap<SigKey, (Expr, ClifCost)> {
    let mut ints: Vec<Expr> = Vec::new();
    for v in 0..arity {
        ints.push(Expr::Var(v as u8));
    }
    let consts = [-1, 0, 1, 2, 3, 4, 7, 8, 15, 16, 31, 63, 255];
    for &c in &consts {
        ints.push(Expr::Int(c));
    }

    // Level 1: unary + binary over atoms
    let atoms = ints.clone();
    let mut level1_int: Vec<Expr> = Vec::new();
    let mut seen_int_sig: HashSet<SigKey> = HashSet::new();
    for e in &atoms {
        let s = eval_sig(e, arity);
        if seen_int_sig.insert(s) {
            level1_int.push(e.clone());
        }
    }
    for a in &atoms {
        for cand in [Expr::neg(a.clone()), Expr::abs(a.clone())] {
            let s = eval_sig(&cand, arity);
            if seen_int_sig.insert(s) {
                level1_int.push(cand);
            }
        }
    }
    for (i, a) in atoms.iter().enumerate() {
        for (j, b) in atoms.iter().enumerate() {
            // Commutative ops only need i <= j
            if i <= j {
                for cand in [
                    Expr::add(a.clone(), b.clone()),
                    Expr::bit_and(a.clone(), b.clone()),
                    Expr::bit_or(a.clone(), b.clone()),
                    Expr::bit_xor(a.clone(), b.clone()),
                    Expr::min_expr(a.clone(), b.clone()),
                    Expr::max_expr(a.clone(), b.clone()),
                ] {
                    let s = eval_sig(&cand, arity);
                    if seen_int_sig.insert(s) {
                        level1_int.push(cand);
                    }
                }
            }
            for cand in [
                Expr::sub(a.clone(), b.clone()),
                Expr::shl(a.clone(), b.clone()),
                Expr::shr(a.clone(), b.clone()),
            ] {
                let s = eval_sig(&cand, arity);
                if seen_int_sig.insert(s) {
                    level1_int.push(cand);
                }
            }
        }
    }

    let mut table: HashMap<SigKey, (Expr, ClifCost)> = HashMap::new();
    let mut consider = |body: Expr| {
        let sig = eval_sig(&body, arity);
        // Reject all-trap degenerate functions
        if sig.iter().all(|x| matches!(x, EvalRes::Trap)) {
            return;
        }
        let full = wrap_fn(body, arity);
        let Ok(cost) = compile_clif_cost(&full, true) else {
            return;
        };
        match table.get(&sig) {
            Some((_, prev_c)) if clif_key(*prev_c) <= clif_key(cost) => {}
            _ => {
                table.insert(sig, (full, cost));
            }
        }
    };

    if !ret_bool {
        for e in &level1_int {
            consider(e.clone());
        }
        // Level 2: combine a subset of rich level1_int with atoms (bit-hacks, clamps, shifts!)
        let small_atoms: Vec<Expr> = (0..arity)
            .map(|v| Expr::Var(v as u8))
            .chain([-1, 0, 1, 2, 3, 7, 15, 31, 63, 255].into_iter().map(Expr::Int))
            .collect();
        for a in level1_int.iter().take(450) {
            for b in &small_atoms {
                for cand in [
                    Expr::bit_and(a.clone(), b.clone()),
                    Expr::bit_or(a.clone(), b.clone()),
                    Expr::bit_xor(a.clone(), b.clone()),
                    Expr::min_expr(a.clone(), b.clone()),
                    Expr::max_expr(a.clone(), b.clone()),
                    Expr::shl(a.clone(), b.clone()),
                    Expr::shr(a.clone(), b.clone()),
                    Expr::add(a.clone(), b.clone()),
                    Expr::sub(a.clone(), b.clone()),
                ] {
                    consider(cand);
                }
            }
        }
    } else {
        consider(Expr::Bool(false));
        consider(Expr::Bool(true));
        let cmp_rhs: Vec<Expr> = (0..arity)
            .map(|v| Expr::Var(v as u8))
            .chain([0, 1, -1, 2, 3, 7, 8, 15, 31, 63, 255].into_iter().map(Expr::Int))
            .collect();
        for a in level1_int.iter().take(500) {
            for b in &cmp_rhs {
                for cand in [
                    Expr::eq(a.clone(), b.clone()),
                    Expr::ne(a.clone(), b.clone()),
                    Expr::lt(a.clone(), b.clone()),
                    Expr::le(a.clone(), b.clone()),
                ] {
                    consider(cand);
                }
            }
        }
    }
    table
}

fn gen_rich_int(arity: usize, depth: usize, rng: &mut StdRng) -> Expr {
    let lits = [-1, 0, 1, 2, 3, 4, 7, 8, 15, 16, 31, 32, 63, 64, 127, 255];
    if depth == 0 || rng.random_bool(0.28) {
        if rng.random_bool(0.68) {
            return Expr::Var(rng.random_range(0..arity) as u8);
        }
        return Expr::Int(lits[rng.random_range(0..lits.len())]);
    }
    match rng.random_range(0..15) {
        0 => Expr::add(gen_rich_int(arity, depth - 1, rng), gen_rich_int(arity, depth - 1, rng)),
        1 => Expr::sub(gen_rich_int(arity, depth - 1, rng), gen_rich_int(arity, depth - 1, rng)),
        2 => Expr::mul(gen_rich_int(arity, depth - 1, rng), gen_rich_int(arity, depth - 1, rng)),
        3 => Expr::div(gen_rich_int(arity, depth - 1, rng), Expr::Int([2, 4, 8, 16, 32][rng.random_range(0..5)])),
        4 => Expr::rem(gen_rich_int(arity, depth - 1, rng), Expr::Int([2, 4, 8, 16, 32, 64][rng.random_range(0..6)])),
        5 => Expr::bit_and(gen_rich_int(arity, depth - 1, rng), gen_rich_int(arity, depth - 1, rng)),
        6 => Expr::bit_or(gen_rich_int(arity, depth - 1, rng), gen_rich_int(arity, depth - 1, rng)),
        7 => Expr::bit_xor(gen_rich_int(arity, depth - 1, rng), gen_rich_int(arity, depth - 1, rng)),
        8 => Expr::shl(gen_rich_int(arity, depth - 1, rng), Expr::Int([1, 2, 3, 4, 8][rng.random_range(0..5)])),
        9 => Expr::shr(gen_rich_int(arity, depth - 1, rng), Expr::Int([1, 2, 3, 4, 8, 31][rng.random_range(0..6)])),
        10 => Expr::min_expr(gen_rich_int(arity, depth - 1, rng), gen_rich_int(arity, depth - 1, rng)),
        11 => Expr::max_expr(gen_rich_int(arity, depth - 1, rng), gen_rich_int(arity, depth - 1, rng)),
        12 => Expr::neg(gen_rich_int(arity, depth - 1, rng)),
        13 => Expr::abs(gen_rich_int(arity, depth - 1, rng)),
        _ => Expr::if_expr(
            gen_rich_bool(arity, depth - 1, rng),
            gen_rich_int(arity, depth - 1, rng),
            gen_rich_int(arity, depth - 1, rng),
        ),
    }
}

fn gen_rich_bool(arity: usize, depth: usize, rng: &mut StdRng) -> Expr {
    if depth == 0 {
        let a = gen_rich_int(arity, 1, rng);
        let b = gen_rich_int(arity, 0, rng);
        return match rng.random_range(0..4) {
            0 => Expr::eq(a, b),
            1 => Expr::ne(a, b),
            2 => Expr::lt(a, b),
            _ => Expr::le(a, b),
        };
    }
    match rng.random_range(0..6) {
        0 => Expr::not_expr(gen_rich_bool(arity, depth - 1, rng)),
        1 | 2 => Expr::if_expr(
            gen_rich_bool(arity, depth - 1, rng),
            gen_rich_bool(arity, depth - 1, rng),
            gen_rich_bool(arity, depth - 1, rng),
        ),
        3 => Expr::lt(gen_rich_int(arity, depth - 1, rng), gen_rich_int(arity, depth - 1, rng)),
        4 => Expr::le(gen_rich_int(arity, depth - 1, rng), gen_rich_int(arity, depth - 1, rng)),
        _ => Expr::eq(gen_rich_int(arity, depth - 1, rng), gen_rich_int(arity, depth - 1, rng)),
    }
}

fn main() {
    let t0 = Instant::now();
    let out_path = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "data/alien_identities_v4.jsonl".to_string());
    let samples_per_sig: usize = std::env::args()
        .nth(2)
        .and_then(|s| s.parse().ok())
        .unwrap_or(60_000);
    let max_per_sig: usize = std::env::args()
        .nth(3)
        .and_then(|s| s.parse().ok())
        .unwrap_or(180);

    // Load real Milo programs (excluding top 150 hottest so holdout remains 100% leak-free!)
    let mut milo_exprs: Vec<Expr> = Vec::new();
    if let Ok(text) = fs::read_to_string("data/milo_programs_v4.json") {
        if let Ok(Json::Array(arr)) = serde_json::from_str::<Json>(&text) {
            let mut hot: Vec<(u64, Vec<u8>)> = arr
                .iter()
                .filter_map(|r| {
                    let toks: Vec<u8> = r["core_tokens"]
                        .as_array()?
                        .iter()
                        .filter_map(|x| x.as_u64().map(|v| v as u8))
                        .collect();
                    let runs = r["runs"].as_u64().unwrap_or(0);
                    Some((runs, toks))
                })
                .collect();
            hot.sort_by(|a, b| b.0.cmp(&a.0));
            let holdout: HashSet<Vec<u8>> = hot.iter().take(150).map(|x| x.1.clone()).collect();
            for (_, toks) in hot.into_iter().skip(150) {
                if !holdout.contains(&toks) {
                    if let Ok(e) = detokenize_ids(&toks) {
                        milo_exprs.push(e);
                    }
                }
            }
        }
    }
    println!(
        "[mine-aliens] Loaded {} leak-free real Milo regions (excluded top 150 hot)",
        milo_exprs.len()
    );

    let out_file = File::create(&out_path).expect("create output jsonl");
    let mut writer = BufWriter::new(out_file);
    let mut rng = StdRng::seed_from_u64(0xA11E_4501);
    let mut total_found = 0usize;

    for (arity, ret_bool, label) in [
        (1usize, false, "Int->Int"),
        (2usize, false, "Int->Int->Int"),
        (1usize, true, "Int->Bool"),
        (2usize, true, "Int->Int->Bool"),
    ] {
        let ts = Instant::now();
        let table = enumerate_fast_targets(arity, ret_bool);
        println!(
            "[mine-aliens] {label}: indexed {} unique fast Cranelift targets in {:.1}s",
            table.len(),
            ts.elapsed().as_secs_f32()
        );

        let ty = fn_type(arity, ret_bool);
        let ty_toks = fn_type_ids(arity, ret_bool);
        let mut seen_orig: HashSet<Vec<u8>> = HashSet::new();
        let mut seen_pair_shape: HashSet<(Vec<u8>, Vec<u8>)> = HashSet::new();
        let mut found_sig = 0usize;
        let mut z3_checked = 0usize;

        // Collect candidate bodies: real Milo bodies matching signature + rich procedural generator
        let mut cands: Vec<Expr> = Vec::with_capacity(samples_per_sig + 512);
        for me in &milo_exprs {
            if core_lang::check_closed(me).ok().as_ref() == Some(&ty) {
                let body = match (arity, me) {
                    (1, Expr::Lam(_, b)) => (**b).clone(),
                    (2, Expr::Lam(_, inner)) => match inner.as_ref() {
                        Expr::Lam(_, b) => (**b).clone(),
                        _ => continue,
                    },
                    _ => continue,
                };
                cands.push(body);
            }
        }
        for _ in 0..samples_per_sig {
            let d = rng.random_range(2..=4);
            let b = if ret_bool {
                gen_rich_bool(arity, d, &mut rng)
            } else {
                gen_rich_int(arity, d, &mut rng)
            };
            cands.push(b);
        }

        for body in cands {
            if found_sig >= max_per_sig {
                break;
            }
            let sig = eval_sig(&body, arity);
            let Some((fast_fn, fast_cost)) = table.get(&sig) else {
                continue;
            };
            // Extract body of fast_fn and check 12 corner-case 64-bit overflow stress probes in 100ns!
            let fast_body = match (arity, fast_fn) {
                (1, Expr::Lam(_, b)) => b.as_ref(),
                (2, Expr::Lam(_, inner)) => match inner.as_ref() {
                    Expr::Lam(_, b) => b.as_ref(),
                    _ => continue,
                },
                _ => continue,
            };
            if !stress_equiv(&body, fast_body, arity) {
                continue;
            }
            let slow_fn = wrap_fn(body, arity);
            if slow_fn == *fast_fn {
                continue;
            }
            let Ok(slow_toks) = tokenize_ids(&slow_fn, &[]) else {
                continue;
            };
            if slow_toks.len() > 96 || !seen_orig.insert(slow_toks.clone()) {
                continue;
            }
            let Ok(slow_cost) = compile_clif_cost(&slow_fn, true) else {
                continue;
            };
            if clif_key(*fast_cost) >= clif_key(slow_cost) {
                continue;
            }

            // Check egg(Extended) FIRST (fast, <1ms) — only Z3-verify when `fast_fn` strictly beats `egg`!
            let mut egg_cost = slow_cost;
            if let Some(er) = egg_superoptimize(&slow_fn, RuleSet::Extended, 16, 112, 80_000) {
                if let Ok(ee) = detokenize_ids(&er.best_expr_tokens) {
                    if let Ok(ec) = compile_clif_cost(&ee, true) {
                        if clif_key(ec) < clif_key(egg_cost) {
                            egg_cost = ec;
                        }
                    }
                }
            }
            if clif_key(*fast_cost) >= clif_key(egg_cost) {
                continue;
            }

            // Formally prove 100% 64-bit `--trap-overflow` equivalence via Z3!
            z3_checked += 1;
            let Ok(SmtOutcome::ProvenEquivalent) =
                check_equiv_z3_with_bounds(&slow_fn, fast_fn, "z3", 800, true, None)
            else {
                continue;
            };
            let Ok(fast_toks) = tokenize_ids(fast_fn, &[]) else {
                continue;
            };
            if !seen_pair_shape.insert((slow_toks.clone(), fast_toks.clone())) {
                continue;
            }

            let rec = json!({
                "family": format!("alien_enum_{label}"),
                "name": format!("alien_{}_{}", label.replace("->", "_"), found_sig),
                "type_tokens": ty_toks,
                "orig_tokens": slow_toks,
                "opt_tokens": fast_toks,
                "orig_pretty": slow_fn.to_string(),
                "opt_pretty": fast_fn.to_string(),
                "orig_clif": slow_cost,
                "opt_clif": fast_cost,
                "egg_clif": egg_cost,
                "beats_egg_ext": true,
                "trap_overflow": true,
            });
            writeln!(writer, "{}", rec).expect("write record");
            found_sig += 1;
            total_found += 1;
        }
        println!(
            "[mine-aliens] {label}: discovered {found_sig} Z3-proven Cranelift-faster ALIEN identities (z3_checked={z3_checked})"
        );
    }
    writer.flush().expect("flush");
    println!(
        "[mine-aliens] DONE: {total_found} novel egg-beating alien identities -> {out_path} in {:.1}s",
        t0.elapsed().as_secs_f32()
    );
}
