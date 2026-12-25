use core_lang::{Expr, Token, Type, TypeMaskDecoder};
use rand::Rng;

/// Configuration for weighted type-directed Milo-Core v3 AST synthesis.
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
            max_tokens: 80,
            max_type_depth: 1,
        }
    }
}

/// Curated Milo-Core v3 signature pool covering 64-bit scalars, bit-tricks,
/// native `Vec2` SIMD, scalar->SIMD packing, `Pair`/`Option` deforestation, and higher-order fns.
pub fn default_signatures() -> Vec<Type> {
    let int_fn = Type::arrow(Type::Int, Type::Int);
    vec![
        Type::Int,                                                               // 0
        Type::Bool,                                                              // 1
        Type::Vec2,                                                              // 2
        int_fn.clone(),                                                          // 3: Int -> Int
        Type::arrow(Type::Int, Type::Bool),                                      // 4: Int -> Bool
        Type::arrow(Type::Int, Type::arrow(Type::Int, Type::Int)),               // 5: Int -> Int -> Int
        Type::arrow(Type::Int, Type::arrow(Type::Int, Type::Bool)),              // 6: Int -> Int -> Bool
        Type::arrow(
            Type::Bool,
            Type::arrow(Type::Int, Type::arrow(Type::Int, Type::Int)),
        ),                                                                       // 7: Bool -> Int -> Int -> Int
        Type::arrow(Type::Vec2, Type::arrow(Type::Vec2, Type::Vec2)),            // 8: Vec2 -> Vec2 -> Vec2 (SIMD!)
        Type::arrow(
            Type::Int,
            Type::arrow(
                Type::Int,
                Type::arrow(Type::Int, Type::arrow(Type::Int, Type::Vec2)),
            ),
        ),                                                                       // 9: 4x Int -> Vec2 (Scalar->SIMD!)
        Type::arrow(Type::pair(Type::Int, Type::Int), Type::Int),                // 10: (Int, Int) -> Int
        Type::arrow(Type::option(Type::Int), Type::Int),                         // 11: Option<Int> -> Int
        Type::arrow(int_fn, Type::arrow(Type::Int, Type::Int)),                  // 12: (Int -> Int) -> Int -> Int
    ]
}

pub fn sample_signature<R: Rng>(rng: &mut R) -> Type {
    let sigs = default_signatures();
    const WEIGHTS: [u32; 13] = [6, 4, 6, 16, 7, 16, 6, 6, 10, 8, 5, 5, 5];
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

/// Generate a closed well-typed Milo-Core v3 AST using category-balanced sampling over `TypeMaskDecoder`.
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
            && d <= cfg.max_depth + target_type.depth() + 2
            && s >= cfg.min_size
            && s <= cfg.max_size
            && tok_len <= cfg.max_tokens
        {
            return Some(expr);
        }
    }
    None
}

fn sample_weighted_token<R: Rng>(rng: &mut R, valid: &[Token]) -> Token {
    if valid.len() == 1 {
        return valid[0];
    }

    // Type-token state
    if valid.iter().all(|t| {
        matches!(
            t,
            Token::TInt
                | Token::TBool
                | Token::TVec2
                | Token::TPair
                | Token::TOption
                | Token::TArrow
        )
    }) {
        let mut weighted: Vec<(Token, u32)> = Vec::with_capacity(valid.len());
        for &t in valid {
            let w = match t {
                Token::TInt => 50,
                Token::TBool => 18,
                Token::TVec2 => 14,
                Token::TPair => 7,
                Token::TOption => 6,
                Token::TArrow => 5,
                _ => 1,
            };
            weighted.push((t, w));
        }
        return pick_weighted(rng, &weighted);
    }

    let mut vars = Vec::new();
    let mut scalar_ops = Vec::new();
    let mut simd_ops = Vec::new();
    let mut adt_ops = Vec::new();
    let mut lits = Vec::new();
    let mut has_if = false;
    let mut has_app = false;
    let mut has_lam = false;

    for &t in valid {
        match t {
            Token::Var(_) => vars.push(t),
            Token::Add
            | Token::Sub
            | Token::Mul
            | Token::Div
            | Token::Rem
            | Token::Neg
            | Token::Abs
            | Token::BitAnd
            | Token::BitOr
            | Token::BitXor
            | Token::Shl
            | Token::Shr
            | Token::Min
            | Token::Max
            | Token::Eq
            | Token::Ne
            | Token::Lt
            | Token::Le
            | Token::Not => scalar_ops.push(t),
            Token::VPack
            | Token::VSplat
            | Token::VAdd
            | Token::VSub
            | Token::VMul
            | Token::VMin
            | Token::VMax
            | Token::VExt0
            | Token::VExt1 => simd_ops.push(t),
            Token::Pair
            | Token::Fst
            | Token::Snd
            | Token::None
            | Token::Some
            | Token::MatchOpt => adt_ops.push(t),
            Token::Int(_) | Token::BoolFalse | Token::BoolTrue => lits.push(t),
            Token::If => has_if = true,
            Token::App => has_app = true,
            Token::Lam => has_lam = true,
            _ => {}
        }
    }

    let mut cats: Vec<(u8, u32)> = Vec::with_capacity(8);
    if has_lam {
        cats.push((0, 48));
    }
    if !scalar_ops.is_empty() {
        cats.push((1, 38));
    }
    if !simd_ops.is_empty() {
        // Higher weight when expected type is Vec2 (scalar_ops empty), modest when Int
        cats.push((2, if scalar_ops.is_empty() { 45 } else { 10 }));
    }
    if !adt_ops.is_empty() {
        cats.push((3, if scalar_ops.is_empty() && simd_ops.is_empty() { 40 } else { 10 }));
    }
    if has_if {
        cats.push((4, 14));
    }
    if has_app {
        cats.push((5, 14));
    }
    if !vars.is_empty() {
        cats.push((6, 36));
    }
    if !lits.is_empty() {
        cats.push((7, 18));
    }

    let cat = pick_weighted(rng, &cats);
    match cat {
        0 => Token::Lam,
        1 => scalar_ops[rng.random_range(0..scalar_ops.len())],
        2 => simd_ops[rng.random_range(0..simd_ops.len())],
        3 => adt_ops[rng.random_range(0..adt_ops.len())],
        4 => Token::If,
        5 => Token::App,
        6 => vars[rng.random_range(0..vars.len())],
        7 => {
            // Favor small useful constants (-2..=4) and powers of 2 (1, 2, 4, 8, 16, 63, 255)
            if lits.len() > 8 && rng.random_bool(0.45) {
                let useful: Vec<Token> = lits
                    .iter()
                    .copied()
                    .filter(|t| {
                        matches!(
                            t,
                            Token::Int(
                                -1 | 0 | 1 | 2 | 3 | 4 | 8 | 16 | 31 | 48 | 57 | 63 | 97 | 122
                                | 255 | 32767 | 32768 | 2_147_483_648 | 4_294_967_296
                            )
                        )
                    })
                    .collect();
                if !useful.is_empty() {
                    return useful[rng.random_range(0..useful.len())];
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
