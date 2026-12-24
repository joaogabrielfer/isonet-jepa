use core_lang::{Expr, Token, Type, TypeMaskDecoder};
use rand::Rng;

/// Configuration for weighted type-directed AST synthesis.
#[derive(Clone, Debug)]
pub struct GenConfig {
    pub min_depth: usize,
    pub max_depth: usize,
    pub min_size: usize,
    pub max_size: usize,
    pub max_tokens: usize,
    pub max_type_depth: usize,
}

impl Default for GenConfig {
    fn default() -> Self {
        Self {
            min_depth: 3,
            max_depth: 6,
            min_size: 5,
            max_size: 40,
            max_tokens: 72,
            max_type_depth: 1,
        }
    }
}

/// Curated signature pool covering ground expressions, first-order functions
/// (matching Souper/SyGuS LIA benchmarks), and higher-order functions.
pub fn default_signatures() -> Vec<Type> {
    let int_to_int = Type::arrow(Type::Int, Type::Int);
    vec![
        Type::Int,
        Type::Bool,
        int_to_int.clone(),
        Type::arrow(Type::Int, Type::Bool),
        Type::arrow(Type::Int, Type::arrow(Type::Int, Type::Int)),
        Type::arrow(Type::Int, Type::arrow(Type::Int, Type::Bool)),
        Type::arrow(
            Type::Bool,
            Type::arrow(Type::Int, Type::arrow(Type::Int, Type::Int)),
        ),
        Type::arrow(int_to_int, Type::arrow(Type::Int, Type::Int)),
    ]
}

/// Sample a signature with higher weight on first-order and higher-order functions
/// (more semantically diverse than closed constant expressions).
pub fn sample_signature<R: Rng>(rng: &mut R) -> Type {
    let sigs = default_signatures();
    // Weights correspond to `default_signatures()` order:
    // Int: 10, Bool: 6, Int->Int: 24, Int->Bool: 12,
    // Int->Int->Int: 22, Int->Int->Bool: 8, Bool->Int->Int->Int: 8, (Int->Int)->Int->Int: 10
    const WEIGHTS: [u32; 8] = [10, 6, 24, 12, 22, 8, 8, 10];
    let total: u32 = WEIGHTS.iter().sum();
    let mut pick = rng.random_range(0..total);
    for (i, &w) in WEIGHTS.iter().enumerate() {
        if pick < w {
            return sigs[i].clone();
        }
        pick -= w;
    }
    sigs[0].clone()
}

/// Generate a single closed well-typed AST of `target_type` using category-weighted
/// sampling over `TypeMaskDecoder` so trees are structurally rich rather than literal-heavy.
pub fn generate_expr<R: Rng>(rng: &mut R, target_type: &Type, cfg: &GenConfig) -> Option<Expr> {
    for _attempt in 0..32 {
        let depth_budget = rng.random_range(cfg.min_depth..=cfg.max_depth);
        let mut dec = TypeMaskDecoder::new(target_type.clone(), depth_budget, cfg.max_type_depth);

        let mut aborted = false;
        while !dec.is_done() {
            if dec.tokens().len() >= cfg.max_tokens {
                aborted = true;
                break;
            }
            let valid = dec.valid_tokens();
            let tok = sample_weighted_token(rng, &valid);
            dec.step(tok).ok()?;
        }

        if aborted {
            continue;
        }
        let expr = dec.finish().ok()?;
        let d = expr.depth();
        let s = expr.size();
        let tok_len = core_lang::tokenize(&expr, &[]).ok()?.len();
        if d >= cfg.min_depth
            && d <= cfg.max_depth + target_type.depth() + 1
            && s >= cfg.min_size
            && s <= cfg.max_size
            && tok_len <= cfg.max_tokens
        {
            return Some(expr);
        }
    }
    None
}

/// Category-balanced sampling over valid tokens from `TypeMaskDecoder`:
/// prevents the 33 integer literal tokens from drowning out structural constructors and variables.
fn sample_weighted_token<R: Rng>(rng: &mut R, valid: &[Token]) -> Token {
    if valid.len() == 1 {
        return valid[0];
    }

    // Type-token state (TInt / TBool / TArrow)
    if valid.iter().all(|t| matches!(t, Token::TInt | Token::TBool | Token::TArrow)) {
        // Favor simple base types over nested arrows for `App` arguments.
        let mut weighted: Vec<(Token, u32)> = Vec::with_capacity(valid.len());
        for &t in valid {
            let w = match t {
                Token::TInt => 60,
                Token::TBool => 25,
                Token::TArrow => 15,
                _ => 1,
            };
            weighted.push((t, w));
        }
        return pick_weighted(rng, &weighted);
    }

    let mut vars = Vec::new();
    let mut ops = Vec::new();
    let mut lits = Vec::new();
    let mut has_if = false;
    let mut has_app = false;
    let mut has_lam = false;

    for &t in valid {
        match t {
            Token::Var(_) => vars.push(t),
            Token::Add | Token::Sub | Token::Eq | Token::Lt => ops.push(t),
            Token::Int(_) | Token::BoolFalse | Token::BoolTrue => lits.push(t),
            Token::If => has_if = true,
            Token::App => has_app = true,
            Token::Lam => has_lam = true,
            _ => {}
        }
    }

    // Category weights (chosen to produce balanced depth 3-6 expressions with
    // plenty of variables, arithmetic, conditionals, and occasional beta-redexes).
    let mut cats: Vec<(u8, u32)> = Vec::with_capacity(6);
    if has_lam {
        cats.push((0, 45));
    }
    if !ops.is_empty() {
        cats.push((1, 42));
    }
    if has_if {
        cats.push((2, 16));
    }
    if has_app {
        cats.push((3, 18));
    }
    if !vars.is_empty() {
        cats.push((4, 34));
    }
    if !lits.is_empty() {
        cats.push((5, 20));
    }

    let cat = pick_weighted(rng, &cats);
    match cat {
        0 => Token::Lam,
        1 => ops[rng.random_range(0..ops.len())],
        2 => Token::If,
        3 => Token::App,
        4 => vars[rng.random_range(0..vars.len())],
        5 => {
            // Bias slightly toward small useful constants (-2..=2) alongside the full -16..=16 range.
            if lits.len() > 5 && rng.random_bool(0.35) {
                let small: Vec<Token> = lits
                    .iter()
                    .copied()
                    .filter(|t| matches!(t, Token::Int(n) if (-2..=2).contains(n)))
                    .collect();
                if !small.is_empty() {
                    return small[rng.random_range(0..small.len())];
                }
            }
            lits[rng.random_range(0..lits.len())]
        }
        _ => valid[rng.random_range(0..valid.len())],
    }
}

fn pick_weighted<R: Rng, T: Copy>(rng: &mut R, items: &[(T, u32)]) -> T {
    let total: u32 = items.iter().map(|(_, w)| *w).sum();
    let mut pick = rng.random_range(0..total);
    for &(item, w) in items {
        if pick < w {
            return item;
        }
        pick -= w;
    }
    items[0].0
}
