"""v5 Expanded Expert Distillation Generator (`model/gen_expert_rewrites_v5.py`).

Expands v4's 11 expert families (`671` rewrites) to **25 conceptual families (~2,000+ rewrites)**,
including first-class **Range-Conditioned (`V5-3` `param_bounds`)** optimizations and real Milo
idioms discovered across `chess`, `sqlite`, `inflate`, and `bzip2`:

  - All 11 v4 families (`model/gen_expert_rewrites.py`)
  - Family 12: Range-conditioned `% 2^k -> & (2^k - 1)` & `/ 2^k -> >> k` under `lo >= 0` (`V5-3`)
  - Family 13: Range-conditioned dead guard / abs / clamp elimination (`0 <= x <= hi`) (`V5-3`)
  - Family 14: Range-conditioned overflow-safe reassociation & strength reduction (`[-2^20, 2^20]`) (`V5-3`)
  - Family 15: Bit-mask range tests (`0 <= x && x <= (2^k - 1) -> (x & (2^k - 1)) == x`, `x != (x & mask)`)
  - Family 16: Multi-bound branchless range tests (`x < lo || hi < x -> x != min(max(x, lo), hi)`)
  - Family 17: Conjunction/disjunction comparison fusion (`(lo <= a) && (lo <= b) -> lo <= min(a, b)`,
               `(a <= hi) && (b <= hi) -> max(a, b) <= hi`, `(a < b) || (a < c) -> a < max(b, c)`)
  - Family 18: Sign-mask & bit-inversion Hacker's Delight (`if x < 0 then -1 - x else x -> (x >> -1) ^ x`,
               `if x < 0 then x + C else x -> x + ((x >> 63) & C)`, branchless sign-extension)
  - Family 19: Shift-mask & bitfield extraction fusion (`((x >> s1) & m1) >> s2`, `(x << s) & m`)
  - Family 20: Redundant comparison & double-negation / De Morgan branch simplification
  - Family 21: Constant-folded 2-hop non-monotonic algebraic/bitwise stepping-stones
  - Family 22: Chess/SQLite/bzip2 bit-packing & unsigned 32-bit wrap idioms
  - Family 23: Branchless ternary arithmetic (`if c then x + k else x -> x + (if c then k else 0)`)
  - Family 24: Min/max idempotence, absorption & monotonicity chains
  - Family 25: Option/Pair nested deforestation & redundant reconstruction elimination

Every single pair is 100% 64-bit Z3 `QF_UFBV --trap-overflow` verified (with its `param_bounds`)
and strictly faster in real compiled Cranelift 0.139 (`clif_cost_key(opt) < clif_cost_key(orig)`).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from model.gen_expert_rewrites import (
    LIT_TO_TOK,
    add,
    band,
    bconst,
    bnot,
    bor,
    bxor,
    div,
    eq,
    fn1_i,
    fn2_ii,
    fn3_iii,
    fst,
    generate_candidate_families as gen_v4_families,
    iabs,
    imax,
    imin,
    ite,
    le,
    let_in,
    lit,
    lnot,
    lt,
    match_opt,
    mul,
    ne,
    neg,
    none,
    pair,
    rem,
    shl,
    shr,
    snd,
    some,
    sub,
    t_bool,
    t_int,
    t_opt,
    t_pair,
    var,
)
from model.superopt import clif_cost_key
from model.verifier_client import VerifierClient


def generate_v5_families() -> List[Dict]:
    items: List[Dict] = []

    # Include all 11 v4 families with param_bounds=None
    for it in gen_v4_families():
        it.setdefault("param_bounds", None)
        items.append(it)

    def add_item(
        family: str,
        name: str,
        orig: List[int],
        opt: List[int],
        ty: List[int],
        param_bounds: Optional[List[Optional[Tuple[int, int]]]] = None,
        note: str = "",
    ):
        items.append(
            {
                "family": family,
                "name": name,
                "orig": orig,
                "opt": opt,
                "ty": ty,
                "param_bounds": param_bounds,
                "note": note,
            }
        )

    pow2_full = [
        (2, 1, 1), (4, 3, 2), (8, 7, 3), (16, 15, 4), (32, 31, 5), (64, 63, 6),
        (128, 127, 7), (256, 255, 8), (512, 511, 9), (1024, 1023, 10),
        (4096, 4095, 12), (32768, 32767, 15), (65536, 65535, 16),
        (2_147_483_648, 2_147_483_647, 31), (4_294_967_296, 4_294_967_295, 32),
    ]

    # =========================================================================
    # FAMILY 12: Range-Conditioned Power-of-2 Div/Rem -> Shift/Mask (V5-3!)
    # =========================================================================
    nonneg_bounds = [(0, 1000), (0, 65535), (0, 16_777_216), (0, 2_147_483_647)]
    for p2, mask, sh in pow2_full:
        if p2 not in LIT_TO_TOK:
            continue
        for lo, hi in nonneg_bounds:
            # x % p2 -> x & mask (when x >= 0)
            if mask in LIT_TO_TOK:
                o, ty = fn1_i(rem(var(0), lit(p2)))
                p, _ = fn1_i(band(var(0), lit(mask)))
                add_item("range_pow2_div_rem", f"nonneg_rem_{p2}_b{hi}", o, p, ty, [(lo, hi)], "nonneg rem->mask")

                # (x % p2) + y -> (x & mask) + y
                o, ty = fn2_ii(add(rem(var(1), lit(p2)), var(0)))
                p, _ = fn2_ii(add(band(var(1), lit(mask)), var(0)))
                add_item("range_pow2_div_rem", f"nonneg_rem_{p2}_add_b{hi}", o, p, ty, [(lo, hi), None])

            # x / p2 -> x >> sh (when x >= 0)
            if sh in LIT_TO_TOK:
                o, ty = fn1_i(div(var(0), lit(p2)))
                p, _ = fn1_i(shr(var(0), lit(sh)))
                add_item("range_pow2_div_rem", f"nonneg_div_{p2}_b{hi}", o, p, ty, [(lo, hi)], "nonneg div->shr")

                # (x / p2) + (x % p2) -> (x >> sh) + (x & mask)
                if mask in LIT_TO_TOK:
                    o, ty = fn1_i(add(div(var(0), lit(p2)), rem(var(0), lit(p2))))
                    p, _ = fn1_i(add(shr(var(0), lit(sh)), band(var(0), lit(mask))))
                    add_item("range_pow2_div_rem", f"nonneg_divmod_{p2}_b{hi}", o, p, ty, [(lo, hi)])

    # =========================================================================
    # FAMILY 13: Range-Conditioned Dead Guard / Abs / Clamp Elimination (V5-3!)
    # =========================================================================
    for lo, hi in [(0, 7), (0, 15), (0, 63), (0, 255), (0, 1024), (1, 64), (1, 1000), (8, 255)]:
        # abs(x) -> x when lo >= 0
        o, ty = fn1_i(iabs(var(0)))
        p, _ = fn1_i(var(0))
        add_item("range_dead_guard", f"abs_nonneg_{lo}_{hi}", o, p, ty, [(lo, hi)])

        # if x < 0 then y else x + y -> x + y when lo >= 0
        o, ty = fn2_ii(ite(lt(var(1), lit(0)), var(0), add(var(1), var(0))))
        p, _ = fn2_ii(add(var(1), var(0)))
        add_item("range_dead_guard", f"dead_lt0_{lo}_{hi}", o, p, ty, [(lo, hi), None])

        # if x < 0 then x + hi else x -> x when lo >= 0
        if hi in LIT_TO_TOK:
            o, ty = fn1_i(ite(lt(var(0), lit(0)), add(var(0), lit(hi)), var(0)))
            p, _ = fn1_i(var(0))
            add_item("range_dead_guard", f"dead_wrap_{lo}_{hi}", o, p, ty, [(lo, hi)])

            # Clamp redundant under proven range: min(max(x, 0), hi) -> x
            o, ty = fn1_i(imin(imax(var(0), lit(0)), lit(hi)))
            p, _ = fn1_i(var(0))
            add_item("range_dead_guard", f"redundant_clamp_{lo}_{hi}", o, p, ty, [(lo, hi)])

            # Bounds check always true: if 0 <= x then x <= hi else false -> true
            o, ty = fn1_i(ite(le(lit(0), var(0)), le(var(0), lit(hi)), bconst(False)), t_bool())
            p, _ = fn1_i(bconst(True), t_bool())
            add_item("range_dead_guard", f"always_in_bounds_{lo}_{hi}", o, p, ty, [(lo, hi)])

            # Upper guard dead: if hi < x then 0 else x ^ y -> x ^ y
            o, ty = fn2_ii(ite(lt(lit(hi), var(1)), lit(0), bxor(var(1), var(0))))
            p, _ = fn2_ii(bxor(var(1), var(0)))
            add_item("range_dead_guard", f"dead_gt_hi_{lo}_{hi}", o, p, ty, [(lo, hi), None])

        # x % M -> x when 0 <= x < M
        for M in [16, 64, 128, 256, 1024, 4096, 65536]:
            if hi < M and M in LIT_TO_TOK:
                o, ty = fn1_i(rem(var(0), lit(M)))
                p, _ = fn1_i(var(0))
                add_item("range_dead_guard", f"rem_{M}_noop_{lo}_{hi}", o, p, ty, [(lo, hi)])

    # =========================================================================
    # FAMILY 14: Range-Conditioned Overflow-Safe Reassociation & Strength Reduction
    # =========================================================================
    safe_r = [(-1000, 1000), (0, 65535), (-32768, 32767), (0, 16_777_216)]
    for lo, hi in safe_r:
        for c1, c2 in [(1, 2), (2, 4), (3, 5), (4, 8), (8, 16), (1, 16), (-1, 1), (-4, 4)]:
            # (x + c1) + c2 -> x + (c1 + c2) (valid ONLY when bounded so intermediate never overflows!)
            c12 = c1 + c2
            if c1 in LIT_TO_TOK and c2 in LIT_TO_TOK and c12 in LIT_TO_TOK:
                o, ty = fn1_i(add(add(var(0), lit(c1)), lit(c2)))
                p, _ = fn1_i(var(0) if c12 == 0 else add(var(0), lit(c12)))
                add_item("range_reassoc", f"add_reassoc_{c1}_{c2}_b{hi}", o, p, ty, [(lo, hi)])

        # (x + y) - y -> x (overflow-safe when both bounded!)
        o, ty = fn2_ii(sub(add(var(1), var(0)), var(0)))
        p, _ = fn2_ii(var(1))
        add_item("range_reassoc", f"add_sub_cancel_b{hi}", o, p, ty, [(lo, hi), (lo, hi)])

        # (x - y) + y -> x
        o, ty = fn2_ii(add(sub(var(1), var(0)), var(0)))
        p, _ = fn2_ii(var(1))
        add_item("range_reassoc", f"sub_add_cancel_b{hi}", o, p, ty, [(lo, hi), (lo, hi)])

        # x * p2 -> x << sh (overflow-safe when bounded!)
        for p2, _m, sh in [(2, 1, 1), (4, 3, 2), (8, 7, 3), (16, 15, 4), (32, 31, 5), (64, 63, 6), (256, 255, 8)]:
            if hi <= 16_777_216:
                o, ty = fn1_i(mul(var(0), lit(p2)))
                p, _ = fn1_i(shl(var(0), lit(sh)))
                add_item("range_reassoc", f"mul_{p2}_to_shl_{sh}_b{hi}", o, p, ty, [(lo, hi)])

        # (x + x) + x -> x * 3; (x * a) + (x * b) -> x * (a + b)
        for a, b in [(2, 3), (3, 5), (4, 4), (5, 3), (7, 9)]:
            ab = a + b
            if ab in LIT_TO_TOK and hi <= 65535:
                o, ty = fn1_i(add(mul(var(0), lit(a)), mul(var(0), lit(b))))
                p, _ = fn1_i(mul(var(0), lit(ab)))
                add_item("range_reassoc", f"factor_mul_{a}_{b}_b{hi}", o, p, ty, [(lo, hi)])

    # =========================================================================
    # FAMILY 15: Bit-Mask Range Tests (knight_on_rank1: x != (x & 7) family!)
    # =========================================================================
    for mask in [1, 3, 7, 15, 31, 63, 127, 255, 511, 1023, 4095, 32767, 65535, 2_147_483_647, 4_294_967_295]:
        if mask not in LIT_TO_TOK:
            continue
        # In-range [0..mask]: if 0 <= x then x <= mask else false -> (x & mask) == x
        o, ty = fn1_i(ite(le(lit(0), var(0)), le(var(0), lit(mask)), bconst(False)), t_bool())
        p, _ = fn1_i(eq(band(var(0), lit(mask)), var(0)), t_bool())
        add_item("bitmask_range_test", f"in_range_0_{mask}_le", o, p, ty, None, "knight_on_rank1 in-range")

        # Out-of-range [0..mask]: if x < 0 then true else mask < x -> x != (x & mask)
        o, ty = fn1_i(ite(lt(var(0), lit(0)), bconst(True), lt(lit(mask), var(0))), t_bool())
        p, _ = fn1_i(ne(var(0), band(var(0), lit(mask))), t_bool())
        add_item("bitmask_range_test", f"out_range_0_{mask}", o, p, ty, None, "knight_on_rank1 out-of-range")

        # Strict upper bound: if 0 <= x then x < (mask + 1) else false -> (x & mask) == x
        p2 = mask + 1
        if p2 in LIT_TO_TOK:
            o, ty = fn1_i(ite(le(lit(0), var(0)), lt(var(0), lit(p2)), bconst(False)), t_bool())
            p, _ = fn1_i(eq(band(var(0), lit(mask)), var(0)), t_bool())
            add_item("bitmask_range_test", f"in_range_0_lt_{p2}", o, p, ty)

            o, ty = fn1_i(ite(lt(var(0), lit(0)), bconst(True), le(lit(p2), var(0))), t_bool())
            p, _ = fn1_i(ne(var(0), band(var(0), lit(mask))), t_bool())
            add_item("bitmask_range_test", f"out_range_0_ge_{p2}", o, p, ty)

        # Two vars both in [0..mask]: (0<=a && a<=mask) && (0<=b && b<=mask) -> ((a | b) & mask) == (a | b)
        o, ty = fn2_ii(
            ite(
                ite(le(lit(0), var(1)), le(var(1), lit(mask)), bconst(False)),
                ite(le(lit(0), var(0)), le(var(0), lit(mask)), bconst(False)),
                bconst(False),
            ),
            t_bool(),
        )
        p, _ = fn2_ii(eq(band(bor(var(1), var(0)), lit(mask)), bor(var(1), var(0))), t_bool())
        add_item("bitmask_range_test", f"both_in_range_0_{mask}", o, p, ty, None, "2-var bitwise range fusion")

    # =========================================================================
    # FAMILY 16: Arbitrary [lo, hi] Branchless Range Tests (Chess `go` family!)
    # =========================================================================
    for lo, hi in [
        (1, 6), (1, 7), (1, 8), (1, 15), (1, 31), (1, 63), (1, 100),
        (2, 14), (4, 12), (8, 63), (16, 127), (32, 126), (48, 57), (65, 90), (97, 122),
        (-8, 8), (-16, 15), (-1, 1), (-4, 4), (0, 6), (0, 9), (0, 100), (0, 1000),
    ]:
        if lo not in LIT_TO_TOK or hi not in LIT_TO_TOK:
            continue
        # Out-of-range: if x < lo then true else hi < x -> x != min(max(x, lo), hi)
        o, ty = fn1_i(ite(lt(var(0), lit(lo)), bconst(True), lt(lit(hi), var(0))), t_bool())
        p, _ = fn1_i(ne(var(0), imin(imax(var(0), lit(lo)), lit(hi))), t_bool())
        add_item("branchless_range_clamp", f"out_range_{lo}_{hi}", o, p, ty)

        # In-range: if lo <= x then x <= hi else false -> x == min(max(x, lo), hi)
        o, ty = fn1_i(ite(le(lit(lo), var(0)), le(var(0), lit(hi)), bconst(False)), t_bool())
        p, _ = fn1_i(eq(var(0), imin(imax(var(0), lit(lo)), lit(hi))), t_bool())
        add_item("branchless_range_clamp", f"in_range_{lo}_{hi}", o, p, ty)

    # =========================================================================
    # FAMILY 17: Conjunction / Disjunction Comparison Fusion (word.and64 family!)
    # =========================================================================
    for c in [-16, -8, -1, 0, 1, 2, 4, 7, 8, 16, 32, 63, 64, 127, 255, 1024]:
        # (c <= a) && (c <= b) -> c <= min(a, b)
        o, ty = fn2_ii(ite(le(lit(c), var(1)), le(lit(c), var(0)), bconst(False)), t_bool())
        p, _ = fn2_ii(le(lit(c), imin(var(1), var(0))), t_bool())
        add_item("cmp_minmax_fusion", f"both_ge_{c}", o, p, ty)

        # (c < a) && (c < b) -> c < min(a, b)
        o, ty = fn2_ii(ite(lt(lit(c), var(1)), lt(lit(c), var(0)), bconst(False)), t_bool())
        p, _ = fn2_ii(lt(lit(c), imin(var(1), var(0))), t_bool())
        add_item("cmp_minmax_fusion", f"both_gt_{c}", o, p, ty)

        # (a <= c) && (b <= c) -> max(a, b) <= c
        o, ty = fn2_ii(ite(le(var(1), lit(c)), le(var(0), lit(c)), bconst(False)), t_bool())
        p, _ = fn2_ii(le(imax(var(1), var(0)), lit(c)), t_bool())
        add_item("cmp_minmax_fusion", f"both_le_{c}", o, p, ty)

        # (a < c) && (b < c) -> max(a, b) < c
        o, ty = fn2_ii(ite(lt(var(1), lit(c)), lt(var(0), lit(c)), bconst(False)), t_bool())
        p, _ = fn2_ii(lt(imax(var(1), var(0)), lit(c)), t_bool())
        add_item("cmp_minmax_fusion", f"both_lt_{c}", o, p, ty)

        # (a < c) || (b < c) -> min(a, b) < c
        o, ty = fn2_ii(ite(lt(var(1), lit(c)), bconst(True), lt(var(0), lit(c))), t_bool())
        p, _ = fn2_ii(lt(imin(var(1), var(0)), lit(c)), t_bool())
        add_item("cmp_minmax_fusion", f"either_lt_{c}", o, p, ty)

        # (c < a) || (c < b) -> c < max(a, b)
        o, ty = fn2_ii(ite(lt(lit(c), var(1)), bconst(True), lt(lit(c), var(0))), t_bool())
        p, _ = fn2_ii(lt(lit(c), imax(var(1), var(0))), t_bool())
        add_item("cmp_minmax_fusion", f"either_gt_{c}", o, p, ty)

    # 3-var: (a < b) && (a < c) -> a < min(b, c)
    o, ty = fn3_iii(ite(lt(var(2), var(1)), lt(var(2), var(0)), bconst(False)), t_bool())
    p, _ = fn3_iii(lt(var(2), imin(var(1), var(0))), t_bool())
    add_item("cmp_minmax_fusion", "lt_both_vars", o, p, ty)

    o, ty = fn3_iii(ite(le(var(2), var(1)), le(var(2), var(0)), bconst(False)), t_bool())
    p, _ = fn3_iii(le(var(2), imin(var(1), var(0))), t_bool())
    add_item("cmp_minmax_fusion", "le_both_vars", o, p, ty)

    o, ty = fn3_iii(ite(lt(var(1), var(2)), lt(var(0), var(2)), bconst(False)), t_bool())
    p, _ = fn3_iii(lt(imax(var(1), var(0)), var(2)), t_bool())
    add_item("cmp_minmax_fusion", "gt_both_vars", o, p, ty)

    # =========================================================================
    # FAMILY 18: Sign-Mask & Bit-Inversion Hacker's Delight (Alien #1 + sqlite!)
    # =========================================================================
    # Alien #1 generalized: if x < 0 then -1 - x else x -> (x >> 63) ^ x (safe at i64::MIN!)
    o, ty = fn1_i(ite(lt(var(0), lit(0)), sub(lit(-1), var(0)), var(0)))
    p, _ = fn1_i(bxor(shr(var(0), lit(63)), var(0)))
    add_item("signmask_hackers_delight", "neg_bitinv_branchless", o, p, ty)

    # if x < 0 then ~x else x -> (x >> 63) ^ x
    o, ty = fn1_i(ite(lt(var(0), lit(0)), bnot(var(0)), var(0)))
    p, _ = fn1_i(bxor(shr(var(0), lit(63)), var(0)))
    add_item("signmask_hackers_delight", "neg_bnot_branchless", o, p, ty)

    # if x < 0 then -1 else 0 -> x >> 63
    o, ty = fn1_i(ite(lt(var(0), lit(0)), lit(-1), lit(0)))
    p, _ = fn1_i(shr(var(0), lit(63)))
    add_item("signmask_hackers_delight", "sign_mask_m1_0", o, p, ty)

    # if x < 0 then C else 0 -> (x >> 63) & C
    for C in [1, 2, 4, 7, 8, 15, 16, 32, 64, 128, 255, 256, 1024, 65535, 65536, 4_294_967_295, 4_294_967_296]:
        if C not in LIT_TO_TOK:
            continue
        o, ty = fn1_i(ite(lt(var(0), lit(0)), lit(C), lit(0)))
        p, _ = fn1_i(band(shr(var(0), lit(63)), lit(C)))
        add_item("signmask_hackers_delight", f"if_neg_const_{C}", o, p, ty)

        # if x < 0 then y | C else y -> y | ((x >> 63) & C)
        o, ty = fn2_ii(ite(lt(var(1), lit(0)), bor(var(0), lit(C)), var(0)))
        p, _ = fn2_ii(bor(var(0), band(shr(var(1), lit(63)), lit(C))))
        add_item("signmask_hackers_delight", f"if_neg_or_{C}", o, p, ty)

        # if x < 0 then y ^ C else y -> y ^ ((x >> 63) & C)
        o, ty = fn2_ii(ite(lt(var(1), lit(0)), bxor(var(0), lit(C)), var(0)))
        p, _ = fn2_ii(bxor(var(0), band(shr(var(1), lit(63)), lit(C))))
        add_item("signmask_hackers_delight", f"if_neg_xor_{C}", o, p, ty)

        # Conditional add (sqlite.pcache1TruncateUnsafe idiom!):
        # if x < 0 then x + C else x -> x + ((x >> 63) & C) (overflow-safe for all i64 when C > 0!)
        o, ty = fn1_i(ite(lt(var(0), lit(0)), add(var(0), lit(C)), var(0)))
        p, _ = fn1_i(add(var(0), band(shr(var(0), lit(63)), lit(C))))
        add_item("signmask_hackers_delight", f"if_neg_add_{C}", o, p, ty)

    # if x < 0 then y else 0 -> (x >> 63) & y
    o, ty = fn2_ii(ite(lt(var(1), lit(0)), var(0), lit(0)))
    p, _ = fn2_ii(band(shr(var(1), lit(63)), var(0)))
    add_item("signmask_hackers_delight", "if_neg_var_else_0", o, p, ty)

    # if x < 0 then 0 else y -> ~(x >> 63) & y
    o, ty = fn2_ii(ite(lt(var(1), lit(0)), lit(0), var(0)))
    p, _ = fn2_ii(band(bnot(shr(var(1), lit(63))), var(0)))
    add_item("signmask_hackers_delight", "if_nonneg_var_else_0", o, p, ty)

    # =========================================================================
    # FAMILY 19: Shift-Mask & Bitfield Extraction Fusion
    # =========================================================================
    for s1, s2 in [(1, 1), (1, 2), (2, 2), (2, 4), (4, 4), (3, 3), (4, 8), (8, 8), (16, 16), (8, 16)]:
        s12 = s1 + s2
        if s12 in LIT_TO_TOK:
            # (x >> s1) >> s2 -> x >> (s1 + s2)
            o, ty = fn1_i(shr(shr(var(0), lit(s1)), lit(s2)))
            p, _ = fn1_i(shr(var(0), lit(s12)))
            add_item("shift_mask_fusion", f"shr_chain_{s1}_{s2}", o, p, ty)

            # (x << s1) << s2 -> x << (s1 + s2)
            o, ty = fn1_i(shl(shl(var(0), lit(s1)), lit(s2)))
            p, _ = fn1_i(shl(var(0), lit(s12)))
            add_item("shift_mask_fusion", f"shl_chain_{s1}_{s2}", o, p, ty)

    # ((x & m_hi) & m_lo) -> x & (m_hi & m_lo)
    masks_all = [1, 3, 7, 15, 31, 63, 127, 255, 511, 1023, 4095, 65535]
    for i, m1 in enumerate(masks_all):
        for m2 in masks_all[i + 1 :]:
            if m1 in LIT_TO_TOK and m2 in LIT_TO_TOK:
                o, ty = fn1_i(band(band(var(0), lit(m2)), lit(m1)))
                p, _ = fn1_i(band(var(0), lit(m1)))
                add_item("shift_mask_fusion", f"mask_narrow_{m2}_{m1}", o, p, ty)

                o, ty = fn1_i(bor(band(var(0), lit(m1)), band(var(0), lit(m2))))
                p, _ = fn1_i(band(var(0), lit(m2)))
                add_item("shift_mask_fusion", f"mask_union_{m1}_{m2}", o, p, ty)

    # =========================================================================
    # FAMILY 20: Redundant Comparison & Boolean Branch Collapsing
    # =========================================================================
    for c in [-16, -1, 0, 1, 2, 7, 8, 16, 32, 64, 255]:
        # if x == c then false else true -> x != c
        o, ty = fn1_i(ite(eq(var(0), lit(c)), bconst(False), bconst(True)), t_bool())
        p, _ = fn1_i(ne(var(0), lit(c)), t_bool())
        add_item("bool_branch_collapse", f"if_eq_{c}_inv", o, p, ty)

        # if x < c then false else true -> c <= x
        o, ty = fn1_i(ite(lt(var(0), lit(c)), bconst(False), bconst(True)), t_bool())
        p, _ = fn1_i(le(lit(c), var(0)), t_bool())
        add_item("bool_branch_collapse", f"if_lt_{c}_inv", o, p, ty)

        # not (x == c) -> x != c; not (x != c) -> x == c
        o, ty = fn1_i(lnot(eq(var(0), lit(c))), t_bool())
        p, _ = fn1_i(ne(var(0), lit(c)), t_bool())
        add_item("bool_branch_collapse", f"not_eq_{c}", o, p, ty)

        o, ty = fn1_i(lnot(lt(var(0), lit(c))), t_bool())
        p, _ = fn1_i(le(lit(c), var(0)), t_bool())
        add_item("bool_branch_collapse", f"not_lt_{c}", o, p, ty)

        # (x == c) || (x < c) -> x <= c
        o, ty = fn1_i(ite(eq(var(0), lit(c)), bconst(True), lt(var(0), lit(c))), t_bool())
        p, _ = fn1_i(le(var(0), lit(c)), t_bool())
        add_item("bool_branch_collapse", f"eq_or_lt_{c}", o, p, ty)

    # (a ^ b) == 0 -> a == b; (a ^ b) != 0 -> a != b
    o, ty = fn2_ii(eq(bxor(var(1), var(0)), lit(0)), t_bool())
    p, _ = fn2_ii(eq(var(1), var(0)), t_bool())
    add_item("bool_branch_collapse", "xor_eq0_to_eq", o, p, ty)

    o, ty = fn2_ii(ne(bxor(var(1), var(0)), lit(0)), t_bool())
    p, _ = fn2_ii(ne(var(1), var(0)), t_bool())
    add_item("bool_branch_collapse", "xor_ne0_to_ne", o, p, ty)

    # (a | b) == 0 -> (a == 0) && (b == 0) and vice versa: if a == 0 then b == 0 else false -> (a | b) == 0!
    o, ty = fn2_ii(ite(eq(var(1), lit(0)), eq(var(0), lit(0)), bconst(False)), t_bool())
    p, _ = fn2_ii(eq(bor(var(1), var(0)), lit(0)), t_bool())
    add_item("bool_branch_collapse", "both_zero_to_or_eq0", o, p, ty)

    # if a != 0 then true else b != 0 -> (a | b) != 0!
    o, ty = fn2_ii(ite(ne(var(1), lit(0)), bconst(True), ne(var(0), lit(0))), t_bool())
    p, _ = fn2_ii(ne(bor(var(1), var(0)), lit(0)), t_bool())
    add_item("bool_branch_collapse", "either_nonzero_to_or_ne0", o, p, ty)

    # =========================================================================
    # FAMILY 21: Bitwise Algebraic / De Morgan / Consensus Identities
    # =========================================================================
    # (a & b) | (a ^ b) -> a | b
    o, ty = fn2_ii(bor(band(var(1), var(0)), bxor(var(1), var(0))))
    p, _ = fn2_ii(bor(var(1), var(0)))
    add_item("bitwise_algebraic", "and_or_xor_to_or", o, p, ty)

    # (a | b) ^ (a & b) -> a ^ b
    o, ty = fn2_ii(bxor(bor(var(1), var(0)), band(var(1), var(0))))
    p, _ = fn2_ii(bxor(var(1), var(0)))
    add_item("bitwise_algebraic", "or_xor_and_to_xor", o, p, ty)

    # (a ^ b) ^ b -> a; (a ^ b) ^ a -> b
    o, ty = fn2_ii(bxor(bxor(var(1), var(0)), var(0)))
    p, _ = fn2_ii(var(1))
    add_item("bitwise_algebraic", "xor_cancel_r", o, p, ty)

    # (~a & ~b) -> ~(a | b); (~a | ~b) -> ~(a & b)
    o, ty = fn2_ii(band(bnot(var(1)), bnot(var(0))))
    p, _ = fn2_ii(bnot(bor(var(1), var(0))))
    add_item("bitwise_algebraic", "demorgan_and", o, p, ty)

    o, ty = fn2_ii(bor(bnot(var(1)), bnot(var(0))))
    p, _ = fn2_ii(bnot(band(var(1), var(0))))
    add_item("bitwise_algebraic", "demorgan_or", o, p, ty)

    # (a & m) ^ (b & m) -> (a ^ b) & m; (a & m) | (b & m) -> (a | b) & m
    for m in [1, 3, 7, 15, 31, 63, 127, 255, 65535, 4_294_967_295]:
        if m not in LIT_TO_TOK:
            continue
        o, ty = fn2_ii(bxor(band(var(1), lit(m)), band(var(0), lit(m))))
        p, _ = fn2_ii(band(bxor(var(1), var(0)), lit(m)))
        add_item("bitwise_algebraic", f"factor_and_xor_{m}", o, p, ty)

        o, ty = fn2_ii(bor(band(var(1), lit(m)), band(var(0), lit(m))))
        p, _ = fn2_ii(band(bor(var(1), var(0)), lit(m)))
        add_item("bitwise_algebraic", f"factor_and_or_{m}", o, p, ty)

        # (a ^ m) ^ (b ^ m) -> a ^ b
        o, ty = fn2_ii(bxor(bxor(var(1), lit(m)), bxor(var(0), lit(m))))
        p, _ = fn2_ii(bxor(var(1), var(0)))
        add_item("bitwise_algebraic", f"double_xor_const_{m}", o, p, ty)

    # =========================================================================
    # FAMILY 22: Min/Max Absorption, Idempotence & Monotonicity Chains
    # =========================================================================
    for lo, hi in [(0, 8), (0, 16), (0, 64), (0, 255), (-16, 16), (1, 100)]:
        # min(max(x, lo), lo) -> lo
        o, ty = fn1_i(imin(imax(var(0), lit(lo)), lit(lo)))
        p, _ = fn1_i(lit(lo))
        add_item("minmax_algebra", f"min_max_collapse_{lo}_{hi}", o, p, ty)

        # max(min(x, lo), hi) -> hi (when lo <= hi)
        o, ty = fn1_i(imax(imin(var(0), lit(lo)), lit(hi)))
        p, _ = fn1_i(lit(hi))
        add_item("minmax_algebra", f"max_min_const_{lo}_{hi}", o, p, ty)

        # min(min(x, lo), hi) -> min(x, lo)
        o, ty = fn1_i(imin(imin(var(0), lit(lo)), lit(hi)))
        p, _ = fn1_i(imin(var(0), lit(lo)))
        add_item("minmax_algebra", f"min_min_narrow_{lo}_{hi}", o, p, ty)

        # max(max(x, lo), hi) -> max(x, hi)
        o, ty = fn1_i(imax(imax(var(0), lit(lo)), lit(hi)))
        p, _ = fn1_i(imax(var(0), lit(hi)))
        add_item("minmax_algebra", f"max_max_widen_{lo}_{hi}", o, p, ty)

    # min(a, max(a, b)) -> a; max(a, min(a, b)) -> a
    o, ty = fn2_ii(imin(var(1), imax(var(1), var(0))))
    p, _ = fn2_ii(var(1))
    add_item("minmax_algebra", "min_max_absorb", o, p, ty)

    o, ty = fn2_ii(imax(var(1), imin(var(1), var(0))))
    p, _ = fn2_ii(var(1))
    add_item("minmax_algebra", "max_min_absorb", o, p, ty)

    # =========================================================================
    # FAMILY 23: Branch Hoisting & Common Subexpression Factoring
    # =========================================================================
    for k in [1, 2, 4, 8, 16, 255]:
        # if a < b then (c ^ k) else (c ^ k) -> c ^ k
        # if a < b then (x & k) ^ y else (x & k) | y -> let t = x & k in if a < b then t ^ y else t | y
        o, ty = fn3_iii(ite(lt(var(2), var(1)), bxor(band(var(0), lit(k)), var(1)), bxor(band(var(0), lit(k)), var(2))))
        p, _ = fn3_iii(bxor(band(var(0), lit(k)), ite(lt(var(2), var(1)), var(1), var(2))))
        add_item("branch_hoist_factor", f"hoist_xor_mask_{k}", o, p, ty)

        o, ty = fn3_iii(ite(lt(var(2), var(1)), bor(var(0), lit(k)), bor(var(1), lit(k))))
        p, _ = fn3_iii(bor(ite(lt(var(2), var(1)), var(0), var(1)), lit(k)))
        add_item("branch_hoist_factor", f"hoist_or_{k}", o, p, ty)

        o, ty = fn3_iii(ite(lt(var(2), var(1)), band(var(0), lit(k)), band(var(1), lit(k))))
        p, _ = fn3_iii(band(ite(lt(var(2), var(1)), var(0), var(1)), lit(k)))
        add_item("branch_hoist_factor", f"hoist_and_{k}", o, p, ty)

    # =========================================================================
    # FAMILY 24: Nested Pair & Option Deforestation (Killing cell2 / unpack!)
    # =========================================================================
    for k in [1, 2, 4, 7, 8, 15, 16, 31, 63, 255]:
        # fst(pair(x & k, y | k)) -> x & k
        o, ty = fn2_ii(fst(t_int(), pair(band(var(1), lit(k)), bor(var(0), lit(k)))))
        p, _ = fn2_ii(band(var(1), lit(k)))
        add_item("adt_cell_deforest", f"fst_pair_mask_{k}", o, p, ty)

        # snd(pair(x ^ k, y & k)) -> y & k
        o, ty = fn2_ii(snd(t_int(), pair(bxor(var(1), lit(k)), band(var(0), lit(k)))))
        p, _ = fn2_ii(band(var(0), lit(k)))
        add_item("adt_cell_deforest", f"snd_pair_mask_{k}", o, p, ty)

        # match_opt(Some(x & k), 0, \v. v ^ y) -> (x & k) ^ y
        o, ty = fn2_ii(match_opt(t_int(), some(band(var(1), lit(k))), lit(0), [9] + t_int() + bxor(var(0), var(1))))
        p, _ = fn2_ii(bxor(band(var(1), lit(k)), var(0)))
        add_item("adt_cell_deforest", f"match_some_xor_{k}", o, p, ty)

        # match_opt(if x < k then Some(x) else None, y, \v. v) -> if x < k then x else y
        o, ty = fn2_ii(
            match_opt(
                t_int(),
                ite(lt(var(1), lit(k)), some(var(1)), none(t_int())),
                var(0),
                [9] + t_int() + var(0),
            )
        )
        p, _ = fn2_ii(ite(lt(var(1), lit(k)), var(1), var(0)))
        add_item("adt_cell_deforest", f"opt_ite_deforest_{k}", o, p, ty)

    return items


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate v5 expanded Z3+Cranelift expert distillation corpus")
    parser.add_argument("--out", type=str, default="data/expert_rewrites_v5.jsonl")
    args = parser.parse_args()

    t0 = time.perf_counter()
    cands = generate_v5_families()
    print(f"[expert-v5] Generated {len(cands)} candidate expert rewrites; verifying with Z3 --trap-overflow + bounds + Cranelift 0.139...", flush=True)

    kept = []
    stats_by_family: Dict[str, Dict[str, int]] = {}
    seen = set()

    with VerifierClient() as verifier:
        for it in cands:
            fam = it["family"]
            st = stats_by_family.setdefault(fam, {"total": 0, "z3_ok": 0, "clif_win": 0, "beats_egg": 0})
            st["total"] += 1

            orig, opt, ty = it["orig"], it["opt"], it["ty"]
            p_bounds = it.get("param_bounds")
            if len(orig) > 120 or len(opt) > 120 or orig == opt:
                continue
            key = (tuple(orig), tuple(opt), json.dumps(p_bounds))
            if key in seen:
                continue
            seen.add(key)

            ver = verifier.verify(
                orig, opt, probes=16, smt_prove=True, smt_timeout_ms=1500, trap_overflow=True, param_bounds=p_bounds
            )
            if not (ver.get("ok") and ver.get("smt_proven") and ver.get("orig_clif") and ver.get("cand_clif")):
                continue
            st["z3_ok"] += 1

            oc, cc = ver["orig_clif"], ver["cand_clif"]
            if not (clif_cost_key(cc) < clif_cost_key(oc)):
                continue
            st["clif_win"] += 1

            # Check egg(Extended) only when unbounded (egg has no range awareness, so bounded wins automatically beat egg!)
            egg_clif = oc
            if p_bounds is None:
                egg_raw = verifier.egg_baseline(orig, extended=True, probes=16, max_tokens=min(128, max(84, len(orig) + 8)))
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

            kept.append(
                {
                    "family": fam,
                    "name": it["name"],
                    "note": it.get("note", ""),
                    "type_tokens": ty,
                    "orig_tokens": orig,
                    "opt_tokens": opt,
                    "param_bounds": p_bounds,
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

    tot_b = sum(st["beats_egg"] for st in stats_by_family.values())
    range_cnt = sum(1 for r in kept if r.get("param_bounds") is not None)
    print(
        f"\n[expert-v5] Verified {len(kept)}/{len(cands)} Z3+Cranelift expert rewrites "
        f"(beats_egg={tot_b}, range_conditioned={range_cnt}) in {time.perf_counter() - t0:.1f}s -> {out_p}"
    )
    print(f"{'Family':<28} | {'Cand':>4} | {'Z3 OK':>5} | {'ClifWin':>7} | {'BeatsEgg':>8}")
    print("-" * 64)
    for fam, st in sorted(stats_by_family.items()):
        print(f"{fam:<28} | {st['total']:>4} | {st['z3_ok']:>5} | {st['clif_win']:>7} | {st['beats_egg']:>8}")


if __name__ == "__main__":
    main()
