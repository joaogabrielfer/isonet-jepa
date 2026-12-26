"""Cross-verification tests for Milo-Core v3 Python stack:
  1. 100% Python <-> Rust TypeMaskDecoder parity on smoke_v3 + bench_v3_big + random rollouts.
  2. Exact KV-cache numerical equivalence (`decode_step_kv` vs `decode_from_memory`).
  3. 64-bit Z3 QF_UFBV proofs on equivalent pairs & hard negatives.
  4. Milo-exact `trap_overflow=True` vs wrapping `trap_overflow=False` Z3 proof verification!
"""

from __future__ import annotations

import random

import torch

from model.architecture import ASTDecoder, ASTJepaBackbone, CostHead, ModelConfig
from model.dataset import ASTJepaDataset
from model.discrete_flow import DiscreteASTFlow
from model.guided_egraph import select_neural_egraph_seeds
from model.verifier_client import VerifierClient
from model.vocab import (
    ID_ABS,
    ID_ADD,
    ID_BOS,
    ID_DIV,
    ID_EOS,
    ID_IF,
    ID_INT_BASE,
    ID_INT_V4_BASE,
    ID_LAM,
    ID_LT,
    ID_NEG,
    ID_PAD,
    ID_REM,
    ID_T_INT,
    ID_VAR_BASE,
    TypeMaskDecoder,
    parse_type_tokens,
)


def test_python_mask_kv_cache_and_z3_v3() -> None:
    ds = ASTJepaDataset("data/smoke_v3.parquet", split=None, limit=300, keep_raw=True)
    ds_big = ASTJepaDataset("data/bench_v3_big.parquet", split=None, max_ast_len=136, limit=100, keep_raw=True)
    assert len(ds) == 300 and len(ds_big) == 100

    # 1. Replay 300 standard + 100 big OOD Rust-generated Milo-Core ASTs through Python TypeMaskDecoder
    for name, cur_ds, max_d in [("smoke_v3", ds, 10), ("bench_v3_big", ds_big, 12)]:
        for i in range(len(cur_ds)):
            ty = parse_type_tokens(cur_ds.type_tokens_raw[i])
            dec = TypeMaskDecoder(ty, max_expr_depth=max_d, max_type_depth=2)
            for tok in cur_ds.anchor_tokens_raw[i]:
                dec.step(tok)
            assert dec.is_done(), f"{name}: Decoder not done after anchor {i}"
            assert dec.valid_mask()[ID_EOS]

    # 2. Verify KV-cached decode_step_kv matches full-sequence decode_from_memory to < 1e-4
    torch.manual_seed(0)
    cfg = ModelConfig(d_model=64, enc_layers=2, enc_heads=4, enc_ff=128, dec_d_model=64, dec_layers=2, dec_heads=4, dec_ff=128)
    backbone = ASTJepaBackbone(cfg).eval()
    decoder = ASTDecoder(cfg).eval()
    with torch.no_grad():
        a_t = ds.anchor_tokens[:4].long()
        z = backbone.encode(a_t, dynamic_halt=True)
        assert z.shape == (4, 64)
        ty_t = ds.type_tokens[:4].long()
        cost_t = torch.rand(4, 3)
        seq = a_t[:, :12]
        full_logits = decoder(z, ty_t, seq, target_cost=cost_t)

        mem, mem_mask = decoder.build_memory(z, ty_t, target_cost=cost_t)
        cross_kv = decoder.precompute_cross_kv(mem)
        cache = None
        step_logits = []
        for t in range(seq.shape[1]):
            lg, cache = decoder.decode_step_kv(seq[:, t], t, cross_kv, mem_mask, cache)
            step_logits.append(lg)
        kv_logits = torch.stack(step_logits, dim=1)
        max_diff = (full_logits - kv_logits).abs().max().item()
        assert max_diff < 1e-4, f"KV cache mismatch: max_diff={max_diff}"

    # 3. Random Python rollouts verified by Rust verifier + 64-bit Z3 proofs + trap_overflow test!
    rng = random.Random(123)
    with VerifierClient() as client:
        for i in range(60):
            ty = parse_type_tokens(ds.type_tokens_raw[i])
            dec = TypeMaskDecoder(ty, max_expr_depth=4, max_type_depth=1)
            while not dec.is_done():
                mask = dec.valid_mask()
                valid = [tid for tid, ok in enumerate(mask) if ok]
                assert valid
                dec.step(rng.choice(valid))
            c = client.cost(dec.tokens, probes=8)
            assert c["status"] == "cost_ok", f"Rust rejected Python-decoded AST: {c}"

        z3_proven = 0
        for i in range(60):
            res = client.verify(
                ds.anchor_tokens_raw[i],
                ds.best_tokens_raw[i],
                probes=16,
                smt_prove=True,
                trap_overflow=False,
            )
            assert res["ok"] and res["fuzz_equiv"], f"Equiv failed on {i}: {res}"
            assert res["smt_proven"], f"Z3 failed to prove equiv on {i}: {res}"
            z3_proven += 1

        for i in range(10):
            res = client.verify(
                ds.anchor_tokens_raw[i],
                ds.neg_tokens_raw[i],
                probes=16,
                smt_prove=True,
            )
            assert res["ok"] and not res["fuzz_equiv"], f"Hard neg was not caught on {i}: {res}"

        # 4. Milo caveat #1 test: (a + b) + c == a + (b + c)
        #    Wrapping mode: PROVEN (unsat). Trapping overflow mode: DISPROVEN (sat)!
        #    Meanwhile, a + b == b + a: PROVEN (unsat) in BOTH modes!
        assoc_l = [
            ID_LAM, ID_T_INT, ID_LAM, ID_T_INT, ID_LAM, ID_T_INT,
            ID_ADD, ID_ADD, ID_VAR_BASE + 2, ID_VAR_BASE + 1, ID_VAR_BASE + 0,
        ]
        assoc_r = [
            ID_LAM, ID_T_INT, ID_LAM, ID_T_INT, ID_LAM, ID_T_INT,
            ID_ADD, ID_VAR_BASE + 2, ID_ADD, ID_VAR_BASE + 1, ID_VAR_BASE + 0,
        ]
        r_wrap = client.verify(assoc_l, assoc_r, probes=8, smt_prove=True, trap_overflow=False)
        r_trap = client.verify(assoc_l, assoc_r, probes=8, smt_prove=True, trap_overflow=True)
        assert r_wrap["smt_proven"] is True, f"Expected assoc proven in wrapping mode: {r_wrap}"
        assert r_trap["smt_status"] == "sat" and not r_trap["smt_proven"], (
            f"Expected assoc DISPROVEN in trap_overflow mode: {r_trap}"
        )

        comm_l = [ID_LAM, ID_T_INT, ID_LAM, ID_T_INT, ID_ADD, ID_VAR_BASE + 1, ID_VAR_BASE + 0]
        comm_r = [ID_LAM, ID_T_INT, ID_LAM, ID_T_INT, ID_ADD, ID_VAR_BASE + 0, ID_VAR_BASE + 1]
        c_trap = client.verify(comm_l, comm_r, probes=8, smt_prove=True, trap_overflow=True)
        assert c_trap["smt_proven"] is True, f"Expected commutativity proven in trap_overflow mode: {c_trap}"

        # 5. Milo-Core v4 range-conditioned Z3 proof test:
        #    (a + b) + c == a + (b + c) under trap_overflow=True with bounds [-1000, 1000] -> PROVEN!
        r_bounded_assoc = client.verify(
            assoc_l,
            assoc_r,
            probes=8,
            smt_prove=True,
            trap_overflow=True,
            param_bounds=[(-1000, 1000), (-1000, 1000), (-1000, 1000)],
        )
        assert r_bounded_assoc["smt_proven"] is True, (
            f"Expected bounded assoc proven under trap_overflow: {r_bounded_assoc}"
        )

        # 6. Real bzip2 u32 wrap elimination under range precondition:
        #    `(x + 8) % 4294967296` vs `x + 8` (ID_INT_V4_BASE + 15 == 4294967296, ID_INT_BASE + 24 == 8)
        wrap_u32 = [ID_LAM, ID_T_INT, ID_REM, ID_ADD, ID_VAR_BASE, ID_INT_BASE + 24, ID_INT_V4_BASE + 15]
        no_wrap = [ID_LAM, ID_T_INT, ID_ADD, ID_VAR_BASE, ID_INT_BASE + 24]
        r_u32_unbounded = client.verify(wrap_u32, no_wrap, probes=8, smt_prove=True, trap_overflow=True)
        assert not r_u32_unbounded["smt_proven"], f"Unbounded u32 wrap removal must be rejected: {r_u32_unbounded}"
        r_u32_bounded = client.verify(
            wrap_u32,
            no_wrap,
            probes=8,
            smt_prove=True,
            trap_overflow=True,
            param_bounds=[(0, 1_000_000)],
        )
        assert r_u32_bounded["smt_proven"] is True, (
            f"Bounded u32 wrap removal must be proven by Z3: {r_u32_bounded}"
        )

        # 7. Native `abs(x)` == `if x < 0 then -x else x` under trap_overflow=True (both trap at i64::MIN!)
        if_abs = [ID_LAM, ID_T_INT, ID_IF, ID_LT, ID_VAR_BASE, ID_INT_BASE + 16, ID_NEG, ID_VAR_BASE, ID_VAR_BASE]
        op_abs = [ID_LAM, ID_T_INT, ID_ABS, ID_VAR_BASE]
        r_abs = client.verify(if_abs, op_abs, probes=8, smt_prove=True, trap_overflow=True)
        assert r_abs["smt_proven"] is True, f"Expected Abs == if-abs under trap_overflow: {r_abs}"

        # 8. v4 Frontier Smoke Tests: AC-JEPA + H-JEPA, ASTRAL DiscreteASTFlow, & ML-Guided E-Graph
        v4_cfg = ModelConfig(
            d_model=64,
            enc_layers=2,
            enc_heads=4,
            enc_ff=128,
            dec_d_model=64,
            dec_layers=2,
            dec_heads=4,
            dec_ff=128,
            tree_pos=True,
            vocab_version=4,
            ac_jepa_trace=True,
            hier_pool=True,
        )
        v4_bb = ASTJepaBackbone(v4_cfg).eval()
        v4_cost = CostHead(64, hidden=64, cost_dims=3).eval()
        with torch.no_grad():
            z_v4 = v4_bb.encode(a_t, dynamic_halt=True)
            assert z_v4.shape == (4, 64)
            assert v4_bb.trace_encoder is not None
            z_tr = v4_bb.trace_encoder(torch.randn(4, 2, 64), torch.randn(4, 2, 64))
            l_ac = v4_bb.trace_encoder.cross_modal_loss(z_v4, z_tr)
            assert torch.isfinite(l_ac)

        dflow = DiscreteASTFlow(latent_dim=64, d_model=64, layers=2, heads=4, ff=128, vocab_version=4)
        df_loss, df_met = dflow.compute_loss(
            a_t[:, :24], ds.type_tokens[:4].long(), z_v4.detach(), torch.rand(4, 3)
        )
        assert torch.isfinite(df_loss) and df_met["dflow_loss"] > 0.0
        dflow.eval()
        df_cands = dflow.sample_shaped(
            z_v4[:2],
            ds.type_tokens_raw[0],
            torch.zeros(2, 3),
            orig_tokens=ds.anchor_tokens_raw[0],
            max_steps=40,
            flow_steps=4,
        )
        assert len(df_cands) >= 1, "DiscreteASTFlow should produce >=1 valid candidate"
        for toks_df, _sc in df_cands:
            c_df = client.cost(toks_df, probes=4)
            assert c_df["status"] == "cost_ok", f"Rust rejected DiscreteASTFlow AST: {c_df}"

        eg_toks, eg_z = select_neural_egraph_seeds(
            v4_bb, v4_cost, client, ds.anchor_tokens_raw[0], torch.device("cpu"), k_extract=6, top_m=2
        )
        assert len(eg_toks) >= 1 and eg_z.shape[0] == len(eg_toks) and eg_z.shape[1] == 64

    print(
        f"[OK] Milo-Core v4 + Frontier Python stack verified: 400 dataset ASTs + 60 random v4 rollouts "
        f"matched Rust 100%, KV-cache max_diff={max_diff:.2e}, Z3 proved {z3_proven}/60 equiv + "
        f"caught 10/10 hard negs, trap_overflow + param_bounds + AC-JEPA/H-JEPA + ASTRAL DiscreteFlow "
        f"+ ML-Guided E-Graph all verified!"
    )


if __name__ == "__main__":
    test_python_mask_kv_cache_and_z3_v3()
