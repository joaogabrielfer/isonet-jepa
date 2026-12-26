"""Expert-Curated Context-Aware & "Hacker's Delight" Superoptimization Generator.

Generates high-intelligence, non-obvious human compiler optimizations across 11 conceptual families
(path-sensitive guard substitution, implied dead-branch pruning, branchless clamp/abs/min/max,
unsigned power-of-2 modulo collapsing, overflow-safe masked strength reduction, Hacker's Delight
bitwise identities, comparison fusion, branch hoisting, Pair/Option cell deforestation, and
Vec2 SIMD fusion) — every single pair strictly verified by:
  1. 64-bit Z3 `QF_UFBV --trap-overflow` (`smt_proven == True`, zero miscompilations)
  2. Real compiled Cranelift 0.139 (`opt_level=speed`) strict improvement (`clif_cost_key(opt) < clif_cost_key(orig)`)
  3. Head-to-head tag against `egg(Extended)` (`beats_egg_ext`)

Output JSONL (`data/expert_rewrites_v4.jsonl`) can be upweighted in SFT, `clif_heads`, GRPO,
and v5 pretraining so the model learns to optimize like a careful human compiler engineer.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from model import vocab as v
from model.superopt import clif_cost_key
from model.verifier_client import VerifierClient

INT_LITERALS_V3 = [
    -16, -15, -14, -13, -12, -11, -10, -9, -8, -7, -6, -5, -4, -3, -2, -1,
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16,
    31, 32, 63, 64, 100, 127, 128, 255, 256, 512, 1000, 1024, 4096, 65535, 65536,
]
INT_LITERALS_V4 = [
    24, 48, 57, 65, 90, 97, 122, 2048,
    16384, 32767, 32768, 16_777_216, 2_147_483_647, 2_147_483_648, 4_294_967_295, 4_294_967_296,
]
LIT_TO_TOK: Dict[int, int] = {n: v.ID_INT_BASE + i for i, n in enumerate(INT_LITERALS_V3)}
LIT_TO_TOK.update({n: v.ID_INT_V4_BASE + i for i, n in enumerate(INT_LITERALS_V4)})

# --- Clean prefix-token AST builders matching core-lang/src/tokens.rs 1-to-1 ---
def lit(n: int) -> List[int]:
    return [LIT_TO_TOK[n]]

def var(i: int) -> List[int]:
    return [v.ID_VAR_BASE + i]

def bconst(b: bool) -> List[int]:
    return [v.ID_BOOL_TRUE if b else v.ID_BOOL_FALSE]

def lam(arg_ty: List[int], body: List[int]) -> List[int]:
    return [v.ID_LAM] + arg_ty + body

def app(arg_ty: List[int], fn: List[int], arg: List[int]) -> List[int]:
    return [v.ID_APP] + arg_ty + fn + arg

def let_in(arg_ty: List[int], rhs: List[int], body: List[int]) -> List[int]:
    return app(arg_ty, lam(arg_ty, body), rhs)

def binop(op: int, a: List[int], b: List[int]) -> List[int]:
    return [op] + a + b

def unop(op: int, a: List[int]) -> List[int]:
    return [op] + a

def ite(c: List[int], t: List[int], e: List[int]) -> List[int]:
    return [v.ID_IF] + c + t + e

def pair(a: List[int], b: List[int]) -> List[int]:
    return [v.ID_PAIR] + a + b

def fst(snd_ty: List[int], p: List[int]) -> List[int]:
    return [v.ID_FST] + snd_ty + p

def snd(fst_ty: List[int], p: List[int]) -> List[int]:
    return [v.ID_SND] + fst_ty + p

def some(a: List[int]) -> List[int]:
    return [v.ID_SOME] + a

def none(inner_ty: List[int]) -> List[int]:
    return [v.ID_NONE] + inner_ty

def match_opt(inner_ty: List[int], scrut: List[int], none_arm: List[int], some_fn: List[int]) -> List[int]:
    return [v.ID_MATCH_OPT] + inner_ty + scrut + none_arm + some_fn

def t_int() -> List[int]: return [v.ID_T_INT]
def t_bool() -> List[int]: return [v.ID_T_BOOL]
def t_vec2() -> List[int]: return [v.ID_T_VEC2]
def t_pair(a: List[int], b: List[int]) -> List[int]: return [v.ID_T_PAIR] + a + b
def t_opt(a: List[int]) -> List[int]: return [v.ID_T_OPTION] + a
def t_arrow(a: List[int], b: List[int]) -> List[int]: return [v.ID_T_ARROW] + a + b

def fn1_i(body: List[int], ret_ty: Optional[List[int]] = None) -> Tuple[List[int], List[int]]:
    return lam(t_int(), body), t_arrow(t_int(), ret_ty or t_int())

def fn2_ii(body: List[int], ret_ty: Optional[List[int]] = None) -> Tuple[List[int], List[int]]:
    return lam(t_int(), lam(t_int(), body)), t_arrow(t_int(), t_arrow(t_int(), ret_ty or t_int()))

def fn3_iii(body: List[int], ret_ty: Optional[List[int]] = None) -> Tuple[List[int], List[int]]:
    return (
        lam(t_int(), lam(t_int(), lam(t_int(), body))),
        t_arrow(t_int(), t_arrow(t_int(), t_arrow(t_int(), ret_ty or t_int()))),
    )

def fn1_b_ii(body: List[int], ret_ty: Optional[List[int]] = None) -> Tuple[List[int], List[int]]:
    return (
        lam(t_bool(), lam(t_int(), lam(t_int(), body))),
        t_arrow(t_bool(), t_arrow(t_int(), t_arrow(t_int(), ret_ty or t_int()))),
    )

def fn2_vv(body: List[int], ret_ty: Optional[List[int]] = None) -> Tuple[List[int], List[int]]:
    return lam(t_vec2(), lam(t_vec2(), body)), t_arrow(t_vec2(), t_arrow(t_vec2(), ret_ty or t_vec2()))

# Shorthand operators
add = lambda a, b: binop(v.ID_ADD, a, b)
sub = lambda a, b: binop(v.ID_SUB, a, b)
mul = lambda a, b: binop(v.ID_MUL, a, b)
div = lambda a, b: binop(v.ID_DIV, a, b)
rem = lambda a, b: binop(v.ID_REM, a, b)
band = lambda a, b: binop(v.ID_BIT_AND, a, b)
bor = lambda a, b: binop(v.ID_BIT_OR, a, b)
bxor = lambda a, b: binop(v.ID_BIT_XOR, a, b)
shl = lambda a, b: binop(v.ID_SHL, a, b)
shr = lambda a, b: binop(v.ID_SHR, a, b)
imin = lambda a, b: binop(v.ID_MIN, a, b)
imax = lambda a, b: binop(v.ID_MAX, a, b)
eq = lambda a, b: binop(v.ID_EQ, a, b)
ne = lambda a, b: binop(v.ID_NE, a, b)
lt = lambda a, b: binop(v.ID_LT, a, b)
le = lambda a, b: binop(v.ID_LE, a, b)
neg = lambda a: unop(v.ID_NEG, a)
iabs = lambda a: unop(v.ID_ABS, a)
lnot = lambda a: unop(v.ID_NOT, a)
bnot = lambda a: bxor(a, lit(-1))
vpack = lambda a, b: binop(v.ID_VPACK, a, b)
vsplat = lambda a: unop(v.ID_VSPLAT, a)
vext0 = lambda a: unop(v.ID_VEXT0, a)
vext1 = lambda a: unop(v.ID_VEXT1, a)


def generate_candidate_families() -> List[Dict]:
    """Generate parameterized expert compiler rewrite families."""
    items: List[Dict] = []

    def add_item(family: str, name: str, orig: List[int], opt: List[int], ty: List[int], note: str = ""):
        items.append({"family": family, "name": name, "orig": orig, "opt": opt, "ty": ty, "note": note})

    x, y, z = var(0), var(1), var(2)  # inside fn2_ii: arg0=var(1), arg1=var(0)

    # =========================================================================
    # FAMILY 1: Path-Sensitive Context Substitution under Equality Guards
    # =========================================================================
    for k in [0, 1, 2, 4, 8, 16, 32, 64, 255]:
        # if x == 0 then (x * y) + z else (x + y) -> if x == 0 then z else (x + y)
        if k == 0:
            o, ty = fn3_iii(ite(eq(var(2), lit(0)), add(mul(var(2), var(1)), var(0)), add(var(2), var(1))))
            p, _ = fn3_iii(ite(eq(var(2), lit(0)), var(0), add(var(2), var(1))))
            add_item("path_sensitive_subst", "eq0_mul_add_collapse", o, p, ty, "substitute x=0 into then-branch")

            o, ty = fn2_ii(ite(eq(var(1), lit(0)), bor(var(0), var(1)), band(var(0), var(1))))
            p, _ = fn2_ii(ite(eq(var(1), lit(0)), var(0), band(var(0), var(1))))
            add_item("path_sensitive_subst", "eq0_or_collapse", o, p, ty)

            o, ty = fn2_ii(ite(eq(var(1), lit(0)), bxor(var(0), var(1)), add(var(0), var(1))))
            p, _ = fn2_ii(ite(eq(var(1), lit(0)), var(0), add(var(0), var(1))))
            add_item("path_sensitive_subst", "eq0_xor_collapse", o, p, ty)

            o, ty = fn2_ii(ite(eq(var(1), lit(0)), add(var(0), var(1)), sub(var(0), var(1))))
            p, _ = fn2_ii(ite(eq(var(1), lit(0)), var(0), sub(var(0), var(1))))
            add_item("path_sensitive_subst", "eq0_add_collapse", o, p, ty)

            o, ty = fn2_ii(ite(eq(var(1), lit(0)), shl(var(0), var(1)), shr(var(0), var(1))))
            p, _ = fn2_ii(ite(eq(var(1), lit(0)), var(0), shr(var(0), var(1))))
            add_item("path_sensitive_subst", "eq0_shl_collapse", o, p, ty)

        if k == 1:
            o, ty = fn2_ii(ite(eq(var(1), lit(1)), mul(var(0), var(1)), add(var(0), var(1))))
            p, _ = fn2_ii(ite(eq(var(1), lit(1)), var(0), add(var(0), var(1))))
            add_item("path_sensitive_subst", "eq1_mul_collapse", o, p, ty)

            o, ty = fn2_ii(ite(eq(var(1), lit(1)), div(var(0), var(1)), mul(var(0), var(1))))
            p, _ = fn2_ii(ite(eq(var(1), lit(1)), var(0), mul(var(0), var(1))))
            add_item("path_sensitive_subst", "eq1_div_collapse", o, p, ty)

        # if x == k then (x - k) + y else (x ^ y) -> if x == k then y else (x ^ y)
        o, ty = fn2_ii(ite(eq(var(1), lit(k)), add(sub(var(1), lit(k)), var(0)), bxor(var(1), var(0))))
        p, _ = fn2_ii(ite(eq(var(1), lit(k)), var(0), bxor(var(1), var(0))))
        add_item("path_sensitive_subst", f"eq{k}_sub_cancel", o, p, ty)

        # if x == k then (x ^ k) | y else (x & y) -> if x == k then y else (x & y)
        o, ty = fn2_ii(ite(eq(var(1), lit(k)), bor(bxor(var(1), lit(k)), var(0)), band(var(1), var(0))))
        p, _ = fn2_ii(ite(eq(var(1), lit(k)), var(0), band(var(1), var(0))))
        add_item("path_sensitive_subst", f"eq{k}_xor_cancel", o, p, ty)

    # =========================================================================
    # FAMILY 2: Implied Nested-Guard Elimination (Domination & Impossible Arms)
    # =========================================================================
    for a, b in [(-16, 0), (-8, 8), (0, 8), (0, 32), (0, 255), (8, 64), (16, 128), (48, 57), (65, 90), (97, 122)]:
        # if x < a then (if x < b then y else z) else (y ^ z) -> if x < a then y else (y ^ z)
        o, ty = fn3_iii(ite(lt(var(2), lit(a)), ite(lt(var(2), lit(b)), var(1), var(0)), bxor(var(1), var(0))))
        p, _ = fn3_iii(ite(lt(var(2), lit(a)), var(1), bxor(var(1), var(0))))
        add_item("implied_guard_prune", f"lt_{a}_implies_lt_{b}", o, p, ty)

        # if x < a then (if b <= x then y else z) else y -> if x < a then z else y (impossible inner!)
        o, ty = fn3_iii(ite(lt(var(2), lit(a)), ite(le(lit(b), var(2)), var(1), var(0)), var(1)))
        p, _ = fn3_iii(ite(lt(var(2), lit(a)), var(0), var(1)))
        add_item("implied_guard_prune", f"lt_{a}_refutes_ge_{b}", o, p, ty)

        # if b <= x then (if x < a then y else z) else y -> if b <= x then z else y
        o, ty = fn3_iii(ite(le(lit(b), var(2)), ite(lt(var(2), lit(a)), var(1), var(0)), var(1)))
        p, _ = fn3_iii(ite(le(lit(b), var(2)), var(0), var(1)))
        add_item("implied_guard_prune", f"ge_{b}_refutes_lt_{a}", o, p, ty)

        # if x <= a then (if x <= b then y else z) else z -> if x <= a then y else z
        o, ty = fn3_iii(ite(le(var(2), lit(a)), ite(le(var(2), lit(b)), var(1), var(0)), var(0)))
        p, _ = fn3_iii(ite(le(var(2), lit(a)), var(1), var(0)))
        add_item("implied_guard_prune", f"le_{a}_implies_le_{b}", o, p, ty)

    # Bitmask non-negativity implies `< 0` is always false!
    for m in [1, 3, 7, 15, 31, 63, 127, 255, 65535, 32767, 2_147_483_647, 4_294_967_295]:
        # let t = x & m in if t < 0 then t + c else t -> x & m
        o, ty = fn1_i(let_in(t_int(), band(var(0), lit(m)), ite(lt(var(0), lit(0)), add(var(0), lit(16)), var(0))))
        p, _ = fn1_i(band(var(0), lit(m)))
        add_item("implied_guard_prune", f"mask_{m}_nonneg_guard", o, p, ty)

        # if (x & m) < 0 then y else (x & m) ^ y -> (x & m) ^ y
        o, ty = fn2_ii(ite(lt(band(var(1), lit(m)), lit(0)), var(0), bxor(band(var(1), lit(m)), var(0))))
        p, _ = fn2_ii(bxor(band(var(1), lit(m)), var(0)))
        add_item("implied_guard_prune", f"mask_{m}_nonneg_branch", o, p, ty)

    # =========================================================================
    # FAMILY 3: Branchless Clamp / Abs / Min / Max Synthesis
    # =========================================================================
    # abs(x)
    o, ty = fn1_i(ite(lt(var(0), lit(0)), neg(var(0)), var(0)))
    p, _ = fn1_i(iabs(var(0)))
    add_item("branchless_select", "if_abs_lt0", o, p, ty)

    o, ty = fn1_i(ite(le(lit(0), var(0)), var(0), neg(var(0))))
    p, _ = fn1_i(iabs(var(0)))
    add_item("branchless_select", "if_abs_ge0", o, p, ty)

    # min / max from if
    o, ty = fn2_ii(ite(lt(var(1), var(0)), var(1), var(0)))
    p, _ = fn2_ii(imin(var(1), var(0)))
    add_item("branchless_select", "if_to_min_lt", o, p, ty)

    o, ty = fn2_ii(ite(le(var(1), var(0)), var(1), var(0)))
    p, _ = fn2_ii(imin(var(1), var(0)))
    add_item("branchless_select", "if_to_min_le", o, p, ty)

    o, ty = fn2_ii(ite(lt(var(1), var(0)), var(0), var(1)))
    p, _ = fn2_ii(imax(var(1), var(0)))
    add_item("branchless_select", "if_to_max_lt", o, p, ty)

    o, ty = fn2_ii(ite(le(var(1), var(0)), var(0), var(1)))
    p, _ = fn2_ii(imax(var(1), var(0)))
    add_item("branchless_select", "if_to_max_le", o, p, ty)

    # Clamps [lo, hi] -> min(max(x, lo), hi) (eliminates 2 branches!)
    for lo, hi in [(0, 7), (0, 15), (0, 31), (0, 63), (0, 100), (0, 127), (0, 255), (0, 1024), (-16, 16), (-1, 1), (48, 57), (65, 90), (0, 65535), (0, 32767)]:
        o, ty = fn1_i(ite(lt(var(0), lit(lo)), lit(lo), ite(lt(lit(hi), var(0)), lit(hi), var(0))))
        p, _ = fn1_i(imin(imax(var(0), lit(lo)), lit(hi)))
        add_item("branchless_select", f"clamp_{lo}_{hi}_a", o, p, ty)

        o, ty = fn1_i(ite(lt(lit(hi), var(0)), lit(hi), ite(lt(var(0), lit(lo)), lit(lo), var(0))))
        p, _ = fn1_i(imax(imin(var(0), lit(hi)), lit(lo)))
        add_item("branchless_select", f"clamp_{lo}_{hi}_b", o, p, ty)

        # Single-sided saturating clamp
        o, ty = fn1_i(ite(lt(var(0), lit(lo)), lit(lo), var(0)))
        p, _ = fn1_i(imax(var(0), lit(lo)))
        add_item("branchless_select", f"relu_ge_{lo}", o, p, ty)

        o, ty = fn1_i(ite(lt(lit(hi), var(0)), lit(hi), var(0)))
        p, _ = fn1_i(imin(var(0), lit(hi)))
        add_item("branchless_select", f"cap_le_{hi}", o, p, ty)

    # 3-arg variable clamp: if x < lo then lo else if hi < x then hi else x (when lo <= hi is ensured via min/max)
    # Branchless median-of-3: min(max(a, b), max(min(a, b), c)) from nested ifs!
    o, ty = fn3_iii(ite(lt(var(2), var(1)), ite(lt(var(1), var(0)), var(1), imax(var(2), var(0))), ite(lt(var(2), var(0)), var(2), imax(var(1), var(0)))))
    p, _ = fn3_iii(imax(imin(var(2), var(1)), imin(imax(var(2), var(1)), var(0))))
    add_item("branchless_select", "median_of_3_branchless", o, p, ty)

    # =========================================================================
    # FAMILY 4: Unsigned Modulo / Floor-Div-by-2^k Collapsing (word.ctz64 / shl64!)
    # =========================================================================
    pow2_masks = [
        (2, 1, 1), (4, 3, 2), (8, 7, 3), (16, 15, 4), (32, 31, 5), (64, 63, 6),
        (128, 127, 7), (256, 255, 8), (32768, 32767, 15), (65536, 65535, 16),
        (2_147_483_648, 2_147_483_647, 31), (4_294_967_296, 4_294_967_295, 32),
    ]
    for p2, mask, shift in pow2_masks:
        # Euclidean mod: let r = x % p2 in if r < 0 then r + p2 else r -> x & mask
        o, ty = fn1_i(let_in(t_int(), rem(var(0), lit(p2)), ite(lt(var(0), lit(0)), add(var(0), lit(p2)), var(0))))
        p, _ = fn1_i(band(var(0), lit(mask)))
        add_item("unsigned_mod_bitmask", f"euclid_mod_{p2}", o, p, ty)

        # Inline (without let) version
        o, ty = fn1_i(ite(lt(rem(var(0), lit(p2)), lit(0)), add(rem(var(0), lit(p2)), lit(p2)), rem(var(0), lit(p2))))
        p, _ = fn1_i(band(var(0), lit(mask)))
        add_item("unsigned_mod_bitmask", f"euclid_mod_inline_{p2}", o, p, ty)

        # Masked rem by smaller pow2: (x & mask) % p2_small -> x & mask_small
        for p2s, masks, shifts in pow2_masks:
            if shifts < shift:
                o, ty = fn1_i(rem(band(var(0), lit(mask)), lit(p2s)))
                p, _ = fn1_i(band(var(0), lit(masks)))
                add_item("unsigned_mod_bitmask", f"masked_{mask}_rem_{p2s}", o, p, ty)

                # Chained Euclidean mod then rem (exact word.shl64 pattern!)
                o, ty = fn1_i(
                    rem(
                        let_in(t_int(), rem(var(0), lit(p2)), ite(lt(var(0), lit(0)), add(var(0), lit(p2)), var(0))),
                        lit(p2s),
                    )
                )
                p, _ = fn1_i(band(var(0), lit(masks)))
                add_item("unsigned_mod_bitmask", f"euclid_{p2}_then_rem_{p2s}", o, p, ty)

                # Masked div by smaller pow2 -> (x & mask) >> shifts (non-negative bitmask!)
                if shifts in LIT_TO_TOK:
                    o, ty = fn1_i(div(band(var(0), lit(mask)), lit(p2s)))
                    p, _ = fn1_i(shr(band(var(0), lit(mask)), lit(shifts)))
                    add_item("unsigned_mod_bitmask", f"masked_{mask}_div_{p2s}", o, p, ty)

    # High 32-bit word floor-division extraction (exact word.ctz64 high-word!)
    o, ty = fn1_i(
        let_in(
            t_int(),
            div(var(0), lit(4_294_967_296)),
            let_in(
                t_int(),
                ite(lt(rem(var(1), lit(4_294_967_296)), lit(0)), sub(var(0), lit(1)), var(0)),
                ite(lt(var(0), lit(0)), add(var(0), lit(4_294_967_296)), var(0)),
            ),
        )
    )
    p, _ = fn1_i(band(shr(var(0), lit(32)), lit(4_294_967_295)))
    add_item("unsigned_mod_bitmask", "floor_div_high_u32", o, p, ty)

    # Same for 16-bit & 8-bit floor-div extraction!
    for p2, mask, shift in [(256, 255, 8), (65536, 65535, 16)]:
        o, ty = fn1_i(
            let_in(
                t_int(),
                div(var(0), lit(p2)),
                let_in(
                    t_int(),
                    ite(lt(rem(var(1), lit(p2)), lit(0)), sub(var(0), lit(1)), var(0)),
                    ite(lt(var(0), lit(0)), add(var(0), lit(p2)), var(0)),
                ),
            )
        )
        p, _ = fn1_i(band(shr(var(0), lit(shift)), lit(mask)))
        add_item("unsigned_mod_bitmask", f"floor_div_high_u{shift}", o, p, ty)

    # =========================================================================
    # FAMILY 5: Overflow-Safe Strength Reduction Under Context Bounds (crc.step!)
    # =========================================================================
    for p2, shift in [(2, 1), (4, 2), (8, 3), (16, 4), (32, 5), (64, 6), (128, 7), (256, 8), (4096, 12), (65536, 16), (16_777_216, 24)]:
        if shift in LIT_TO_TOK:
            # (x / 2^k) * 2^k -> (x / 2^k) << k  (overflow-free proven!)
            o, ty = fn1_i(mul(div(var(0), lit(p2)), lit(p2)))
            p, _ = fn1_i(shl(div(var(0), lit(p2)), lit(shift)))
            add_item("overflow_safe_strength_red", f"div_{p2}_mul_{p2}_to_shl", o, p, ty)

            # (x & mask) * 2^k -> (x & mask) << k (safe for small masks!)
            for mask in [7, 15, 31, 63, 127, 255, 65535]:
                o, ty = fn1_i(mul(band(var(0), lit(mask)), lit(p2)))
                p, _ = fn1_i(shl(band(var(0), lit(mask)), lit(shift)))
                add_item("overflow_safe_strength_red", f"mask_{mask}_mul_{p2}_to_shl", o, p, ty)

            # (x >> k) * 2^k -> (x >> k) << k (signed shift right by k shrinks magnitude so << k cannot overflow!)
            o, ty = fn1_i(mul(shr(var(0), lit(shift)), lit(p2)))
            p, _ = fn1_i(shl(shr(var(0), lit(shift)), lit(shift)))
            add_item("overflow_safe_strength_red", f"shr_{shift}_mul_{p2}_to_shl", o, p, ty)

    # =========================================================================
    # FAMILY 6: Hacker's Delight Bitwise & Two's-Complement Identities
    # =========================================================================
    # (x & ~y) | (~x & y) -> x ^ y
    o, ty = fn2_ii(bor(band(var(1), bnot(var(0))), band(bnot(var(1)), var(0))))
    p, _ = fn2_ii(bxor(var(1), var(0)))
    add_item("hackers_delight_bits", "xor_from_and_or_not", o, p, ty)

    # (x | y) & ~(x & y) -> x ^ y
    o, ty = fn2_ii(band(bor(var(1), var(0)), bnot(band(var(1), var(0)))))
    p, _ = fn2_ii(bxor(var(1), var(0)))
    add_item("hackers_delight_bits", "xor_from_or_nand", o, p, ty)

    # De Morgan: ~(~x & ~y) -> x | y and ~(~x | ~y) -> x & y
    o, ty = fn2_ii(bnot(band(bnot(var(1)), bnot(var(0)))))
    p, _ = fn2_ii(bor(var(1), var(0)))
    add_item("hackers_delight_bits", "demorgan_or", o, p, ty)

    o, ty = fn2_ii(bnot(bor(bnot(var(1)), bnot(var(0)))))
    p, _ = fn2_ii(band(var(1), var(0)))
    add_item("hackers_delight_bits", "demorgan_and", o, p, ty)

    # (x & y) + (x | y) -> x + y (overflow-safe!)
    o, ty = fn2_ii(add(band(var(1), var(0)), bor(var(1), var(0))))
    p, _ = fn2_ii(add(var(1), var(0)))
    add_item("hackers_delight_bits", "and_plus_or_is_add", o, p, ty)

    # (x | y) - (x & y) -> x ^ y
    o, ty = fn2_ii(sub(bor(var(1), var(0)), band(var(1), var(0))))
    p, _ = fn2_ii(bxor(var(1), var(0)))
    add_item("hackers_delight_bits", "or_minus_and_is_xor", o, p, ty)

    # (x & y) | (x & ~y) -> x  and  (x | y) & (x | ~y) -> x
    o, ty = fn2_ii(bor(band(var(1), var(0)), band(var(1), bnot(var(0)))))
    p, _ = fn2_ii(var(1))
    add_item("hackers_delight_bits", "and_or_complement_cancel", o, p, ty)

    o, ty = fn2_ii(band(bor(var(1), var(0)), bor(var(1), bnot(var(0)))))
    p, _ = fn2_ii(var(1))
    add_item("hackers_delight_bits", "or_and_complement_cancel", o, p, ty)

    # Branchless bit-merge / mux: (x & m) | (y & ~m) -> ((x ^ y) & m) ^ y (saves a NOT and an AND!)
    o, ty = fn3_iii(bor(band(var(2), var(0)), band(var(1), bnot(var(0)))))
    p, _ = fn3_iii(bxor(band(bxor(var(2), var(1)), var(0)), var(1)))
    add_item("hackers_delight_bits", "branchless_bit_mux", o, p, ty)

    # Bit-absorption with constants
    for m in [1, 3, 7, 15, 31, 63, 127, 255, 65535, 4_294_967_295]:
        o, ty = fn1_i(band(bor(var(0), lit(m)), lit(m)))
        p, _ = fn1_i(lit(m))
        add_item("hackers_delight_bits", f"absorb_or_and_{m}", o, p, ty)

        o, ty = fn1_i(bor(band(var(0), lit(m)), lit(m)))
        p, _ = fn1_i(lit(m))
        add_item("hackers_delight_bits", f"absorb_and_or_{m}", o, p, ty)

        # (x ^ m) ^ m -> x
        o, ty = fn1_i(bxor(bxor(var(0), lit(m)), lit(m)))
        p, _ = fn1_i(var(0))
        add_item("hackers_delight_bits", f"double_xor_{m}", o, p, ty)

    # =========================================================================
    # FAMILY 7: Comparison & Boolean Branch Fusion (Multi-Branch -> Single CMP!)
    # =========================================================================
    # if (a == b) then true else (a < b) -> a <= b
    o, ty = fn2_ii(ite(eq(var(1), var(0)), bconst(True), lt(var(1), var(0))), t_bool())
    p, _ = fn2_ii(le(var(1), var(0)), t_bool())
    add_item("cmp_branch_fusion", "eq_or_lt_to_le", o, p, ty)

    o, ty = fn2_ii(ite(lt(var(1), var(0)), bconst(True), eq(var(1), var(0))), t_bool())
    p, _ = fn2_ii(le(var(1), var(0)), t_bool())
    add_item("cmp_branch_fusion", "lt_or_eq_to_le", o, p, ty)

    # if (a <= b) then (a != b) else false -> a < b
    o, ty = fn2_ii(ite(le(var(1), var(0)), ne(var(1), var(0)), bconst(False)), t_bool())
    p, _ = fn2_ii(lt(var(1), var(0)), t_bool())
    add_item("cmp_branch_fusion", "le_and_ne_to_lt", o, p, ty)

    # if (a <= b) then (b <= a) else false -> a == b
    o, ty = fn2_ii(ite(le(var(1), var(0)), le(var(0), var(1)), bconst(False)), t_bool())
    p, _ = fn2_ii(eq(var(1), var(0)), t_bool())
    add_item("cmp_branch_fusion", "le_and_ge_to_eq", o, p, ty)

    # if (a < b) then true else (b < a) -> a != b
    o, ty = fn2_ii(ite(lt(var(1), var(0)), bconst(True), lt(var(0), var(1))), t_bool())
    p, _ = fn2_ii(ne(var(1), var(0)), t_bool())
    add_item("cmp_branch_fusion", "lt_or_gt_to_ne", o, p, ty)

    # Negated comparisons -> direct op
    o, ty = fn2_ii(lnot(eq(var(1), var(0))), t_bool())
    p, _ = fn2_ii(ne(var(1), var(0)), t_bool())
    add_item("cmp_branch_fusion", "not_eq_to_ne", o, p, ty)

    o, ty = fn2_ii(lnot(ne(var(1), var(0))), t_bool())
    p, _ = fn2_ii(eq(var(1), var(0)), t_bool())
    add_item("cmp_branch_fusion", "not_ne_to_eq", o, p, ty)

    o, ty = fn2_ii(lnot(lt(var(1), var(0))), t_bool())
    p, _ = fn2_ii(le(var(0), var(1)), t_bool())
    add_item("cmp_branch_fusion", "not_lt_to_ge", o, p, ty)

    o, ty = fn2_ii(lnot(le(var(1), var(0))), t_bool())
    p, _ = fn2_ii(lt(var(0), var(1)), t_bool())
    add_item("cmp_branch_fusion", "not_le_to_gt", o, p, ty)

    # Range check fusion: if (lo <= x) then (x <= hi) else false -> (x == min(max(x, lo), hi))!
    # Branchless range check using min/max! (1 branch -> 0 branches!)
    for lo, hi in [(0, 7), (0, 15), (0, 31), (0, 63), (0, 255), (48, 57), (65, 90), (97, 122), (-8, 8), (0, 100)]:
        o, ty = fn1_i(ite(le(lit(lo), var(0)), le(var(0), lit(hi)), bconst(False)), t_bool())
        p, _ = fn1_i(eq(var(0), imin(imax(var(0), lit(lo)), lit(hi))), t_bool())
        add_item("cmp_branch_fusion", f"range_branchless_{lo}_{hi}", o, p, ty, "branchless range check via clamp eq!")

        # Out-of-range check: if x < lo then true else hi < x -> (x != min(max(x, lo), hi))!
        o, ty = fn1_i(ite(lt(var(0), lit(lo)), bconst(True), lt(lit(hi), var(0))), t_bool())
        p, _ = fn1_i(ne(var(0), imin(imax(var(0), lit(lo)), lit(hi))), t_bool())
        add_item("cmp_branch_fusion", f"out_of_range_branchless_{lo}_{hi}", o, p, ty, "exact moves.ray_attacks pattern!")

    # =========================================================================
    # FAMILY 8: Common-Op Branch Hoisting (Code Motion Out of Branches)
    # =========================================================================
    for op_id, op_name in [(v.ID_BIT_AND, "and"), (v.ID_BIT_OR, "or"), (v.ID_BIT_XOR, "xor"), (v.ID_SHL, "shl"), (v.ID_SHR, "shr"), (v.ID_MIN, "min"), (v.ID_MAX, "max")]:
        for k in [1, 3, 7, 8, 15, 255]:
            o, ty = fn1_b_ii(ite(var(2), binop(op_id, var(1), lit(k)), binop(op_id, var(0), lit(k))))
            p, _ = fn1_b_ii(binop(op_id, ite(var(2), var(1), var(0)), lit(k)))
            add_item("branch_hoisting", f"hoist_{op_name}_{k}", o, p, ty)

    # =========================================================================
    # FAMILY 9: Heap-Cell & ADT Deforestation (Pair / Option — -20+ Cycles!)
    # =========================================================================
    # fst(if c then pair(a, b) else pair(d, e)) -> if c then a else d
    o, ty = fn1_b_ii(fst(t_int(), ite(var(2), pair(var(1), lit(1)), pair(var(0), lit(2)))))
    p, _ = fn1_b_ii(ite(var(2), var(1), var(0)))
    add_item("adt_cell_deforest", "fst_if_pair_deforest", o, p, ty)

    o, ty = fn1_b_ii(snd(t_int(), ite(var(2), pair(lit(1), var(1)), pair(lit(2), var(0)))))
    p, _ = fn1_b_ii(ite(var(2), var(1), var(0)))
    add_item("adt_cell_deforest", "snd_if_pair_deforest", o, p, ty)

    # pair swap & extract
    o, ty = fn2_ii(add(fst(t_int(), pair(var(1), var(0))), snd(t_int(), pair(var(1), var(0)))))
    p, _ = fn2_ii(add(var(1), var(0)))
    add_item("adt_cell_deforest", "pair_fst_plus_snd", o, p, ty)

    # match_opt(if c then some(a) else some(b), 0, lam v. v ^ 15) -> (if c then a else b) ^ 15
    for op_id, op_name, k in [(v.ID_BIT_XOR, "xor", 15), (v.ID_BIT_AND, "and", 255), (v.ID_ADD, "add", 1), (v.ID_SHL, "shl", 2)]:
        o, ty = fn1_b_ii(
            match_opt(t_int(), ite(var(2), some(var(1)), some(var(0))), lit(0), lam(t_int(), binop(op_id, var(0), lit(k))))
        )
        p, _ = fn1_b_ii(binop(op_id, ite(var(2), var(1), var(0)), lit(k)))
        add_item("adt_cell_deforest", f"match_if_some_{op_name}_{k}", o, p, ty)

        # match_opt(some(x), d, lam v. v op k) -> x op k
        o, ty = fn2_ii(match_opt(t_int(), some(var(1)), var(0), lam(t_int(), binop(op_id, var(0), lit(k)))))
        p, _ = fn2_ii(binop(op_id, var(1), lit(k)))
        add_item("adt_cell_deforest", f"match_some_{op_name}_{k}", o, p, ty)

    # =========================================================================
    # FAMILY 10: Vec2 SIMD Vector Fusion (Scalarized Lanes -> 1 SIMD Op!)
    # =========================================================================
    for s_op, v_op, name in [
        (v.ID_ADD, v.ID_VADD, "vadd"),
        (v.ID_SUB, v.ID_VSUB, "vsub"),
        (v.ID_MUL, v.ID_VMUL, "vmul"),
        (v.ID_MIN, v.ID_VMIN, "vmin"),
        (v.ID_MAX, v.ID_VMAX, "vmax"),
    ]:
        # Wait: VAdd/VSub/VMul are wrapping in SIMD vs trapping in scalar; VMin/VMax are 100% trap-free!
        # Let Z3 --trap-overflow decide automatically which ones are sound!
        o, ty = fn2_vv(vpack(binop(s_op, vext0(var(1)), vext0(var(0))), binop(s_op, vext1(var(1)), vext1(var(0)))))
        p, _ = fn2_vv(binop(v_op, var(1), var(0)))
        add_item("simd_vec2_fusion", f"scalar_lanes_to_{name}", o, p, ty)

    # vpack(x, x) -> vsplat(x)
    o, ty = fn1_i(vpack(var(0), var(0)), t_vec2())
    p, _ = fn1_i(vsplat(var(0)), t_vec2())
    add_item("simd_vec2_fusion", "pack_dup_to_splat", o, p, ty)

    # =========================================================================
    # FAMILY 11: Context-Wrapped Variants (Embedding Smart Rewrites Inside Real Code!)
    # =========================================================================
    # Take key 1-arg int->int rewrites and wrap them inside realistic surrounding contexts:
    #   (a) `let t = <expr(x)> in (t ^ y)`
    #   (b) `if y < 0 then <expr(x)> else (x & 255)`
    #   (c) `<expr(x)> | (y & 255)`
    base_1arg = [it for it in items if it["ty"] == t_arrow(t_int(), t_int())]
    for it in base_1arg[:60]:
        # Strip outer `lam(t_int(), ...)` = first 2 tokens `[ID_LAM, ID_T_INT]`
        orig_body = it["orig"][2:]
        opt_body = it["opt"][2:]
        # Inside fn2_ii, arg0=var(1), arg1=var(0); here we evaluate `<expr(arg1)>` = `<expr(var(0))>`!
        o_ctx1, ty2 = fn2_ii(bxor(orig_body, var(1)))
        p_ctx1, _ = fn2_ii(bxor(opt_body, var(1)))
        add_item("context_wrapped", f"ctx_xor_{it['name']}", o_ctx1, p_ctx1, ty2)

        o_ctx2, _ = fn2_ii(ite(lt(var(1), lit(0)), orig_body, band(var(0), lit(255))))
        p_ctx2, _ = fn2_ii(ite(lt(var(1), lit(0)), opt_body, band(var(0), lit(255))))
        add_item("context_wrapped", f"ctx_branch_{it['name']}", o_ctx2, p_ctx2, ty2)

    return items


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Z3 + Cranelift 0.139 verified expert rewrite dataset")
    parser.add_argument("--out", type=str, default="data/expert_rewrites_v4.jsonl")
    parser.add_argument("--allow-non-egg-only", action="store_true", help="Keep only pairs that strictly beat egg(Extended)")
    args = parser.parse_args()

    t0 = time.perf_counter()
    cands = generate_candidate_families()
    print(f"[expert-gen] Generated {len(cands)} candidate expert rewrites; verifying with 64-bit Z3 --trap-overflow + Cranelift 0.139...", flush=True)

    kept = []
    stats_by_family: Dict[str, Dict[str, int]] = {}
    seen = set()

    with VerifierClient() as verifier:
        for it in cands:
            fam = it["family"]
            st = stats_by_family.setdefault(fam, {"total": 0, "z3_ok": 0, "clif_win": 0, "beats_egg": 0})
            st["total"] += 1

            orig, opt, ty = it["orig"], it["opt"], it["ty"]
            if len(orig) > 120 or len(opt) > 120 or orig == opt:
                continue
            key = (tuple(orig), tuple(opt))
            if key in seen:
                continue
            seen.add(key)

            ver = verifier.verify(orig, opt, probes=16, smt_prove=True, smt_timeout_ms=1500, trap_overflow=True)
            if not (ver.get("ok") and ver.get("smt_proven") and ver.get("orig_clif") and ver.get("cand_clif")):
                continue
            st["z3_ok"] += 1

            oc, cc = ver["orig_clif"], ver["cand_clif"]
            if not (clif_cost_key(cc) < clif_cost_key(oc)):
                continue
            st["clif_win"] += 1

            # Check whether egg(Extended) + Z3 can already achieve `clif_cost_key(cc)`!
            egg_raw = verifier.egg_baseline(orig, extended=True, probes=16, max_tokens=min(128, max(84, len(orig) + 8)))
            egg_clif = oc
            if "result" in egg_raw:
                etoks = egg_raw["result"]["best_expr_tokens"]
                if etoks != orig:
                    ev = verifier.verify(orig, etoks, probes=16, smt_prove=True, smt_timeout_ms=1000, trap_overflow=True)
                    if ev.get("ok") and ev.get("smt_proven") and ev.get("cand_clif"):
                        if clif_cost_key(ev["cand_clif"]) < clif_cost_key(egg_clif):
                            egg_clif = ev["cand_clif"]
            beats_egg = clif_cost_key(cc) < clif_cost_key(egg_clif)
            if beats_egg:
                st["beats_egg"] += 1
            if args.allow_non_egg_only and not beats_egg:
                continue

            kept.append(
                {
                    "family": fam,
                    "name": it["name"],
                    "note": it["note"],
                    "type_tokens": ty,
                    "orig_tokens": orig,
                    "opt_tokens": opt,
                    "orig_pretty": ver.get("orig_pretty", ""),
                    "opt_pretty": ver.get("cand_pretty", ""),
                    "orig_clif": oc,
                    "opt_clif": cc,
                    "egg_clif": egg_clif,
                    "beats_egg_ext": beats_egg,
                    "trap_overflow": True,
                }
            )

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    with out_p.open("w") as f:
        for row in kept:
            f.write(json.dumps(row) + "\n")

    print(f"\n[expert-gen] Verified {len(kept)}/{len(cands)} Z3+Cranelift expert rewrites in {time.perf_counter() - t0:.1f}s -> {out_p}")
    print(f"{'Family':<28} | {'Cand':>4} | {'Z3 OK':>5} | {'ClifWin':>7} | {'BeatsEgg':>8}")
    print("-" * 64)
    tot_b = 0
    for fam, st in sorted(stats_by_family.items()):
        tot_b += st["beats_egg"]
        print(f"{fam:<28} | {st['total']:>4} | {st['z3_ok']:>5} | {st['clif_win']:>7} | {st['beats_egg']:>8}")
    print(f"TOTAL strictly beating egg(Extended) in REAL Cranelift 0.139: {tot_b}/{len(kept)}")


if __name__ == "__main__":
    main()
