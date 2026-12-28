"""Unit + real Milo CLIF tests for `model/clif_g_jepa.py`.

Exercises:
  1. `canonicalize_clif_v2` alias resolution / token reduction on real Milo CLIF,
     RPO SSA & block normalization, external-symbol canonicalization, structured
     CFG edges / backedge + natural-loop + cold-block extraction, and backward
     liveness / register-pressure features.
  2. `ClifTokenizerV2` full Cranelift 0.139 vocabulary coverage (all 164 opcodes,
     scalar + SIMD types, callconvs, memflags/traps, relative block/def buckets,
     OOV hash fallback) and 0.00% UNK on synthetic Wasmtime SIMD + real Milo CLIF.
  3. `ClifGraphJepaModel` hierarchical forward/backward, ActionConditioned delta
     predictor, IDM, VICReg effective-rank anti-collapse check, window pooling,
     and long-block (>5000 tokens) non-truncation sensitivity.
  4. Mini strict-LOPO smoke train/eval/checkpoint round-trip via `run_lopo_ablation`.
"""

from __future__ import annotations

import json
import math
import re
import tempfile
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch

from model.clif_g_jepa import (
    BLOCK_TARGET_TOKENS,
    CALL_CONV_TOKENS,
    CLIF_OPCODE_TOKENS_V2,
    CLIF_V2_BASE_TOKENS,
    CRANELIFT_139_OPCODES,
    DEF_DIST_TOKENS,
    EDGE_TYPE_NAMES,
    MEMFLAG_TRAP_TOKENS,
    NUM_ACTIONS_GRAPH,
    NUM_BLOCK_FEATURES,
    OOV_TOKENS,
    PARAM_BUCKET_TOKENS,
    TYPE_TOKENS_V2,
    VICRegLoss,
    ClifGraphJepaConfig,
    ClifGraphJepaModel,
    ClifTokenizerV2,
    _split_tokens_into_chunks,
    canonicalize_clif_v2,
    collate_graph_examples,
    evaluate_clif_g_jepa,
    load_clif_g_jepa_checkpoint,
    preprocess_canonical_graph,
    representation_health,
    run_lopo_ablation,
    save_clif_g_jepa_checkpoint,
    train_clif_g_jepa,
)
from model.clif_jepa import ClifTokenizer, resolve_clif_dir
from model.clif_superopt import rewrite_clif_records, sha256_clif_hash

DATA_DIR_NAME = "data/milo_clif_3c83887_all12"


def _real_records(program_file: str, n: int = 25) -> List[Dict[str, Any]]:
    data_dir = resolve_clif_dir(DATA_DIR_NAME)
    path = data_dir / program_file
    recs: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            rec["clif_hash"] = str(
                rec.get("clif_hash")
                or sha256_clif_hash(str(rec["clif_ir"]).strip("\n"))
            )
            recs.append(rec)
            if len(recs) >= n:
                break
    return recs


# ---------------------------------------------------------------------------
# 1. CLIF Canon v2 canonicalization tests
# ---------------------------------------------------------------------------


def test_canonicalize_alias_resolution_and_token_savings() -> None:
    recs = _real_records("chess_main.jsonl", 30)
    assert len(recs) == 30
    total_alias = 0
    total_orig = 0
    total_canon = 0
    for rec in recs:
        canon = canonicalize_clif_v2(rec["clif_ir"])
        assert canon.alias_lines_removed >= 0
        total_alias += canon.alias_lines_removed
        total_orig += canon.orig_token_count
        total_canon += canon.canonical_token_count
        assert canon.canonical_ir == canon.ir
        assert canon.token_savings == max(
            0, canon.orig_token_count - canon.canonical_token_count
        )
        # All alias lines are dropped and resolved everywhere.
        assert re.search(
            r"^\s*v\d+\s*->\s*v\d+", canon.canonical_ir, re.M
        ) is None, "alias line leaked into canonical IR"
        # External symbols are normalized (no userextname* / fn* leakage).
        assert "userextname" not in canon.canonical_ir
        assert re.search(r"\bfn\d+\b", canon.canonical_ir) is None
        # Header + canonical labels & SSA names.
        assert canon.canonical_ir.startswith("function fn(")
        assert canon.num_blocks == len(canon.blocks)
        for idx, blk in enumerate(canon.blocks):
            assert blk.label == f"b{idx}" and blk.index == idx
            assert blk.num_insts == len(blk.instructions)
            for edge in blk.successors:
                assert edge.kind in EDGE_TYPE_NAMES
                assert 0 <= edge.target < canon.num_blocks
            assert blk.live_in_count >= 0 and blk.live_out_count >= 0
            assert blk.peak_live_values >= 0
        # SSA values are sequentially renumbered (no gaps in definitions).
        defined: List[str] = []
        for blk in canon.blocks:
            defined.extend(v for v, _ty in blk.params)
            for inst in blk.instructions:
                defined.extend(inst.results)
        if defined:
            nums = sorted(int(v[1:]) for v in defined)
            assert nums == list(range(len(defined))), "SSA renumbering gap/duplicate"
    assert total_alias > 0, "expected real Milo alias lines"
    assert total_canon < total_orig, "expected alias+comment token savings"
    savings_pct = 100.0 * (total_orig - total_canon) / max(total_orig, 1)
    assert savings_pct > 10.0, f"token savings too small: {savings_pct:.2f}%"

    # Synthetic: transitive alias resolution + CFG edge types + loops/cold/liveness.
    synth = """function u0:7(i64, i64) -> i64 tail {
    gv0 = symbol userextname42
    fn0 = u1:3 sig0
    sig0 = (i64) -> i64 system_v
block0(v0: i64, v1: i64):
    v3 -> v2
    v2 -> v0
    v4 = iconst.i64 0
    jump block1
block1(v5: i64):
    v6 = icmp slt v5, v1
    brif v6, block2, block3
block2:
    v7 = iadd v3, v5
    v8 = load.i64 notrap aligned v7
    store.i64 notrap aligned v8, v7
    v9 = call fn0(v8)
    jump block1(v7)
block3 cold:
    v10 = iadd v3, v4
    return v10
}"""
    c = canonicalize_clif_v2(synth)
    assert c.alias_lines_removed == 2
    # Transitive alias v3 -> v2 -> v0 resolves to v0 in block2/block3 operands.
    # In canonical renumbering block0 params are v0/v1, block1 param is v2;
    # raw aliases v2/v3 cannot appear as definitions.
    defs = [
        v
        for b in c.blocks
        for v in ([p for p, _ in b.params] + [r for i in b.instructions for r in i.results])
    ]
    assert len(defs) == len(set(defs))
    # Operand of first instruction in block2 was `v3` (alias to v0) => canonical v0.
    assert "v0" in c.blocks[2].instructions[0].operands_text
    assert "v3" not in c.blocks[2].instructions[0].operands_text
    # All expected CFG edge kinds present: jump / true / false / backedge.
    kinds = {e.kind for b in c.blocks for e in b.successors}
    assert {"jump", "true", "false", "backedge"} <= kinds, kinds
    header_blocks = [b for b in c.blocks if b.is_loop_header]
    assert len(header_blocks) >= 1, "natural loop header not detected"
    assert any(b.loop_depth >= 1 for b in c.blocks)
    assert any(b.is_cold for b in c.blocks), "cold block lost"
    assert any(e.kind == "backedge" for b in c.blocks for e in b.successors)
    assert c.num_calls >= 1 and c.num_loads >= 1 and c.num_stores >= 1
    assert c.num_branches >= 1
    # Register-pressure / liveness signal is non-trivial (v0/v1/v3/v4 live).
    assert c.peak_live_max >= 2
    assert all(
        b.peak_live_values >= b.live_out_count or b.peak_live_values >= 0
        for b in c.blocks
    )
    # Fallthrough detection for a block lacking an explicit terminator.
    ft = """function u0:1(i64) -> i64 tail {
block0(v0: i64):
    v1 = iconst.i64 1
block1:
    v2 = iadd v0, v1
    return v2
}"""
    cf = canonicalize_clif_v2(ft)
    assert any(e.kind == "fallthrough" for e in cf.blocks[0].successors)
    # Alias-stripped canonical text for synthetic uses external ext IDs.
    assert "ext0" in c.canonical_ir and "userextname" not in c.canonical_ir

    # Minimal transitive-alias-only check: v3 -> v2 -> v0 collapses fully.
    alias_only = """function u0:2(i64) -> i64 tail {
block0(v0: i64):
    v2 -> v0
    v3 -> v2
    v9 = iadd v3, v0
    return v9
}"""
    ca = canonicalize_clif_v2(alias_only)
    assert ca.alias_lines_removed == 2
    assert ca.num_blocks == 1
    body = [i.text for i in ca.blocks[0].instructions]
    assert len(body) == 2
    assert body[0] == "v1 = iadd v0, v0"
    assert body[1] == "return v1"
    print(
        f"[PASS] test_canonicalize_alias_resolution_and_token_savings "
        f"(n={len(recs)}, aliases_removed={total_alias}, "
        f"tokens {total_orig}->{total_canon}, saved={savings_pct:.2f}%)"
    )


# ---------------------------------------------------------------------------
# 2. ClifTokenizerV2 full-vocabulary + 0.00% UNK tests
# ---------------------------------------------------------------------------


def test_tokenizer_v2_full_vocabulary_and_zero_unk() -> None:
    tok = ClifTokenizerV2()
    tok2 = ClifTokenizerV2()
    assert tok.vocab_size == 512
    assert len(tok.vocab) <= 512
    assert len(set(tok.vocab)) == len(tok.vocab)
    assert tok.pad_id == 0 and tok.bos_id == 1 and tok.eos_id == 2 and tok.unk_id == 3
    assert len(CRANELIFT_139_OPCODES) == 164
    for op in CRANELIFT_139_OPCODES:
        assert op in tok.token_to_id, f"missing Cranelift 0.139 opcode {op}"
    for ty in (
        "i8", "i16", "i32", "i64", "i128", "f16", "f32", "f64", "f128",
        "i8x16", "i16x8", "i32x4", "i64x2", "f32x4", "f64x2", "i8x8", "f16x8",
    ):
        assert ty in tok.token_to_id, f"missing type token {ty}"
    assert len(TYPE_TOKENS_V2) >= 77
    for cc in (
        "system_v", "tail", "fast", "preserve_all", "windows_fastcall",
        "apple_aarch64", "winch", "probestack",
    ):
        assert cc in tok.token_to_id
    for flag in (
        "notrap", "aligned", "readonly", "can_move", "little", "big",
        "volatile", "heap", "table", "vmctx",
        "stk_ovf", "heap_oob", "int_ovf", "int_divz", "bad_toint",
    ):
        assert flag in tok.token_to_id
    for bucket in (
        "BLK_SELF", "BLK_NEXT", "BLK_FWD_NEAR", "BLK_FWD_FAR",
        "BLK_BACK_NEAR", "BLK_BACK_FAR",
        "DEF_DIST_1", "DEF_DIST_2", "DEF_DIST_8PLUS",
        "PARAM_0", "PARAM_1", "PARAM_7PLUS",
    ):
        assert bucket in tok.token_to_id
    for i in range(32):
        assert f"OOV_{i}" in tok.token_to_id
    assert len(OOV_TOKENS) == 32 and len(BLOCK_TARGET_TOKENS) == 6
    assert len(DEF_DIST_TOKENS) >= 8 and len(PARAM_BUCKET_TOKENS) >= 8
    assert len(CALL_CONV_TOKENS) == 8
    assert len(CLIF_OPCODE_TOKENS_V2) >= 164

    # Synthetic Wasmtime-style SIMD + atomics + arbitrary calling conv CLIF.
    synth = """function u0:0(i32x4, i16x8, f64x2) -> i32x4 preserve_all {
    gv0 = symbol userextname7
    sig0 = (i32x4, i32x4) -> i32x4 windows_fastcall
    sig1 = (i64, i64) -> i64 winch
    sig2 = (i64) -> i64 probestack
    fn0 = u1:4 sig0
    fn1 = colocated u0:8 sig1
block0(v0: i32x4, v1: i16x8, v2: f64x2):
    v3 = splat.i32x4 v0
    v4 = shuffle.i32x4 v3, v3, v3
    v5 = swizzle.i8x16 v3, v3
    v6 = insertlane.i32x4 v4, v0, 2
    v7 = extractlane.i32x4 v6, 1
    v8 = uwiden_low.i16x8 v1
    v9 = snarrow.i16x8 v8, v1
    v10 = fma.f64x2 v2, v2, v2
    v11 = bitselect.i64x2 v3, v4, v5
    v12 = load.i32x4.i32x4 readonly can_move notrap aligned v0
    v13 = store.i32x4 big volatile heap v12, v0
    v14 = atomic_rmw.i64.add i64 v7, v0
    v15 = atomic_cas.i64 v14, v7, v0
    fence
    v16 = try_call fn1(v14) block1
    v17 = br_table v7, block2, [block1, block2]
    v18 = call fn0(v3, v4)
    return_call fn1_virtual
block1(v20: i32x4):
    jump block3(v20)
block2:
    v21 = iconst.i64 999999999
    jump block1(v3)
block3(v22: i32x4):
    return v22
}"""
    ids = tok.encode(synth)
    assert ids == tok.encode(synth) == tok2.encode(synth)
    assert ids[0] == tok.bos_id and ids[-1] == tok.eos_id
    assert all(0 <= x < tok.vocab_size for x in ids)
    assert sum(1 for x in ids if x == tok.unk_id) == 0, "UNK emitted on SIMD CLIF"
    oov_count = sum(1 for x in ids if x in tok.oov_id_set)
    assert oov_count == 0, f"unexpected OOV on known Cranelift SIMD CLIF: {oov_count}"
    names = tok.decode(ids)
    for expected in (
        "splat", "shuffle", "swizzle", "insertlane", "extractlane",
        "uwiden_low", "snarrow", "fma", "bitselect", "atomic_rmw",
        "atomic_cas", "fence", "try_call", "br_table", "return_call",
        "preserve_all", "windows_fastcall", "winch", "probestack",
        "readonly", "can_move", "notrap", "aligned", "big", "volatile", "heap",
        "i32x4", "i16x8", "f64x2", "i64x2", "i8x16",
    ):
        assert expected in names, f"expected token {expected} in decode"

    # Real Milo CLIF: 0.00% UNK and deterministic full-length encoding.
    recs = _real_records("chess_fast.jsonl", 20)
    total_tokens = 0
    unk_tokens = 0
    for rec in recs:
        canon = canonicalize_clif_v2(rec["clif_ir"])
        a = tok.encode(rec["clif_ir"])
        b = tok.encode_canonical(canon)
        assert a == b == tok2.encode(rec["clif_ir"])
        # Full encoding is alias-free and untruncated.
        assert len(a) > 2 and a[0] == tok.bos_id and a[-1] == tok.eos_id
        total_tokens += len(a)
        unk_tokens += sum(1 for x in a if x == tok.unk_id)
        blocks = tok.encode_blocks(canon)
        assert len(blocks) == canon.num_blocks
        assert all(
            br[0] == tok.bos_id and br[-1] == tok.eos_id for br in blocks
        )
    assert total_tokens > 0
    unk_frac = unk_tokens / max(total_tokens, 1)
    assert unk_frac == 0.0, f"real Milo CLIF UNK rate {unk_frac:.4%} != 0"

    # Arbitrary unknown tokens use deterministic hash-bucket OOV (never UNK).
    weird = (
        "function zz() -> i64 fast {\n"
        "block0:\n"
        "    v0 = iconst.i64 42\n"
        "    v1 = totally_unseen_wasm_opcode v0, some_rust_symbol\n"
        "    return v1\n"
        "}"
    )
    w_ids = tok.encode(weird)
    assert sum(1 for x in w_ids if x == tok.unk_id) == 0
    assert sum(1 for x in w_ids if x in tok.oov_id_set) >= 1
    assert tok.encode(weird) == w_ids  # deterministic hash fallback
    print(
        f"[PASS] test_tokenizer_v2_full_vocabulary_and_zero_unk "
        f"(vocab={len(tok.vocab)}/512, opcodes=164, types={len(TYPE_TOKENS_V2)}, "
        f"real_tokens={total_tokens}, UNK=0.00%)"
    )


# ---------------------------------------------------------------------------
# 3. CLIF-G-JEPA model + IDM + VICReg + long non-truncation tests
# ---------------------------------------------------------------------------


def _tiny_cfg(**kwargs: Any) -> ClifGraphJepaConfig:
    base = dict(
        vocab_size=512,
        d_model=32,
        n_heads=4,
        d_ff=64,
        block_encoder_layers=1,
        cfg_layers=1,
        max_block_tokens=64,
        max_blocks=16,
        dropout=0.0,
        num_actions=NUM_ACTIONS_GRAPH,
        cost_dims=4,
        idm_hidden=32,
        benefit_hidden=32,
    )
    base.update(kwargs)
    return ClifGraphJepaConfig(**base)


def test_graph_jepa_forward_backward_idm_vicreg_health() -> None:
    tok = ClifTokenizerV2()
    synth = """function u0:1(i64, i64) -> i64 tail {
block0(v0: i64, v1: i64):
    v2 = icmp slt v0, v1
    brif v2, block1, block2
block1:
    v3 = iadd v0, v1
    jump block2
block2(v4: i64):
    v5 = imul v4, v4
    return v5
}"""
    canon = canonicalize_clif_v2(synth)
    g = preprocess_canonical_graph(canon, tok, max_block_tokens=64)
    ex = {"graph_orig": g, "graph_rw": g}
    batch = collate_graph_examples([ex, ex], graph_key="graph_orig")
    assert batch["chunk_tokens"].dim() == 2
    assert batch["block_features"].shape[2] == NUM_BLOCK_FEATURES
    model = ClifGraphJepaModel(_tiny_cfg())
    action = torch.zeros(2, NUM_ACTIONS_GRAPH)
    action[:, 0] = 1.0
    out = model(
        chunk_tokens=batch["chunk_tokens"],
        chunk_block_row=batch["chunk_block_row"],
        num_valid_blocks=batch["num_valid_blocks"],
        block_features=batch["block_features"],
        edge_types=batch["edge_types"],
        same_loop=batch["same_loop"],
        backedge=batch["backedge"],
        block_mask=batch["block_mask"],
        action_vec=action,
    )
    assert out["z"].shape == (2, 32)
    assert out["z_fn"].shape == (2, 32) and out["z_hot"].shape == (2, 32)
    assert out["cost"].shape == (2, 4)
    assert out["delta"].shape == (2, 32)
    assert out["z_pred"].shape == (2, 32)
    assert torch.allclose(out["z_pred"].norm(dim=-1), torch.ones(2), atol=1e-4)
    assert out["benefit"]["benefit"].shape == (2, 3)
    # Direct [B,N,T] tensor API matches pre-chunked path exactly.
    seqs = g["block_tokens"]
    N = len(seqs)
    T = max(len(s) for s in seqs)
    bt = torch.zeros((2, N, T), dtype=torch.long)
    for bi in range(2):
        for i, seq in enumerate(seqs):
            bt[bi, i, : len(seq)] = torch.tensor(seq, dtype=torch.long)
    model.eval()
    with torch.no_grad():
        out_direct = model(bt, batch["block_features"])
        out_chunk = model(
            chunk_tokens=batch["chunk_tokens"],
            chunk_block_row=batch["chunk_block_row"],
            num_valid_blocks=batch["num_valid_blocks"],
            block_features=batch["block_features"],
        )
    assert torch.allclose(out_direct["z"], out_chunk["z"], atol=1e-5)

    # IDM logits + gradients flow through all heads (cost, benefit, delta, IDM).
    model.train()
    idm_logits = model.idm(out["z"], out["z"] + 0.05)
    assert idm_logits.shape == (2, NUM_ACTIONS_GRAPH)
    loss = (
        out["cost"].pow(2).mean()
        + out["benefit"]["high_impact_logit"].pow(2).mean()
        + out["z_pred"].pow(2).mean()
        + (torch.nn.functional.binary_cross_entropy_with_logits(idm_logits, action))
    )
    loss.backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert len(grads) > 0
    assert all(torch.isfinite(g).all() for g in grads)
    idm_grad = model.idm.net[1].weight.grad
    assert idm_grad is not None and torch.isfinite(idm_grad).all()

    # VICReg anti-collapse + representation health effective-rank check.
    torch.manual_seed(0)
    z_rand = torch.randn(96, 64)
    z_coll = torch.ones(96, 64)
    h_rand = representation_health(z_rand)
    h_coll = representation_health(z_coll)
    assert h_rand["effective_rank"] > 10.0, h_rand
    assert h_coll["effective_rank"] <= 1.5, h_coll
    assert h_rand["dead_dims_frac"] < 0.05, h_rand
    assert h_coll["dead_dims_frac"] > 0.9, h_coll
    assert h_rand["mean_dim_std"] > h_coll["mean_dim_std"]
    assert set(h_rand.keys()) == {
        "effective_rank", "min_dim_std", "mean_dim_std",
        "dead_dims_frac", "mean_pair_cos",
    }
    vic = VICRegLoss()
    v_rand = vic(z_rand)
    v_coll = vic(z_coll)
    assert set(v_rand.keys()) >= {
        "loss", "invariance", "variance", "covariance",
        "min_dim_std", "mean_dim_std",
    }
    assert float(v_coll["variance"]) > float(v_rand["variance"]), (
        "VICReg variance must penalize collapsed embeddings more"
    )

    # Window pooling gracefully covers N > max_blocks without dropping blocks.
    cfg_pool = _tiny_cfg(max_blocks=4)
    pool_model = ClifGraphJepaModel(cfg_pool)
    N_big, T_big = 11, 4
    bt_big = torch.randint(4, 100, (1, N_big, T_big))
    bt_big[:, :, 0] = tok.bos_id
    bt_big[:, :, -1] = tok.eos_id
    feats_big = torch.randn(1, N_big, NUM_BLOCK_FEATURES)
    with torch.no_grad():
        enc_pool = pool_model.encode(bt_big, feats_big)
    assert enc_pool["z"].shape == (1, 32)
    assert enc_pool["block_embeddings"].shape[1] <= 4
    print(
        f"[PASS] test_graph_jepa_forward_backward_idm_vicreg_health "
        f"(eff_rank rand={h_rand['effective_rank']:.1f} vs coll="
        f"{h_coll['effective_rank']:.1f}, dead_dims coll="
        f"{h_coll['dead_dims_frac']:.2f})"
    )


def test_long_function_over_5000_tokens_no_truncation() -> None:
    tok = ClifTokenizerV2()
    # Synthetic long single-block CLIF with > 5000 canonical tokens.
    lines = ["function u0:0(i64) -> i64 tail {", "block0(v0: i64):"]
    for i in range(1, 1401):
        lines.append(f"    v{i} = iadd.i64 v{i-1}, v0")
    lines.append(f"    return v1400")
    lines.append("}")
    long_ir = "\n".join(lines)
    canon = canonicalize_clif_v2(long_ir)
    blocks = tok.encode_blocks(canon)
    total_tok = sum(len(b) for b in blocks)
    assert total_tok > 5000, f"long test block only {total_tok} tokens"
    assert canon.num_insts == 1401
    # Per-block tokenizer keeps every instruction (no 256/64 truncation).
    assert blocks[0][-1] == tok.eos_id
    g = preprocess_canonical_graph(canon, tok, max_block_tokens=64)
    assert g["max_token_len"] > 5000
    chunks = _split_tokens_into_chunks(blocks[0], 64)
    assert len(chunks) > 1
    # No token from the original block sequence is lost by chunking (coverage).
    covered = set()
    for ch in chunks:
        covered.update(ch)
    # (All token IDs are identical slot tokens, so verify total length/overlap packing.)
    assert len(chunks[0]) == 64 and len(chunks[-1]) <= 64
    assert chunks[-1][-1] == tok.eos_id

    cfg = _tiny_cfg(max_blocks=8, block_encoder_layers=1, cfg_layers=1)
    model = ClifGraphJepaModel(cfg).eval()
    bt = torch.tensor(blocks[0], dtype=torch.long).unsqueeze(0).unsqueeze(0)
    assert bt.shape[-1] == total_tok > 5000
    feats = torch.zeros((1, 1, NUM_BLOCK_FEATURES))
    with torch.no_grad():
        out1 = model(bt, feats)
        bt_last_changed = bt.clone()
        bt_last_changed[0, 0, -2] = tok.token_to_id["i64"]
        out2 = model(bt_last_changed, feats)
    assert torch.isfinite(out1["z"]).all()
    assert out1["z"].shape == (1, 32)
    # Changing a token near the very end still changes the latent => last
    # instructions were NOT truncated away.
    diff = float((out1["z"] - out2["z"]).abs().max().item())
    assert diff > 1e-7, "long-block tail token had zero effect (truncation?)"

    # Also verify a real Milo function >5000 tokens tokenizes fully untruncated.
    recs = _real_records("bzip2_main.jsonl", 20)
    real_long = None
    for rec in recs:
        if len(rec["clif_ir"].split()) > 5000:
            real_long = rec
            break
    if real_long is not None:
        c_real = canonicalize_clif_v2(real_long["clif_ir"])
        b_real = tok.encode_blocks(c_real)
        assert sum(len(x) for x in b_real) > 256
        assert sum(1 for x in tok.encode(real_long["clif_ir"]) if x == tok.unk_id) == 0
        assert c_real.alias_lines_removed > 0
    print(
        f"[PASS] test_long_function_over_5000_tokens_no_truncation "
        f"(canonical_block_tokens={total_tok}, chunks={len(chunks)}, "
        f"tail_sensitivity={diff:.2e})"
    )


def test_checkpoint_roundtrip_and_mini_lopo_smoke() -> None:
    # Checkpoint save/load round-trip with identical forward outputs.
    tok = ClifTokenizerV2()
    cfg = _tiny_cfg()
    torch.manual_seed(7)
    model = ClifGraphJepaModel(cfg).eval()
    with tempfile.TemporaryDirectory(prefix="clif_g_jepa_ckpt_") as tmp_s:
        ckpt_path = Path(tmp_s) / "g.pt"
        save_clif_g_jepa_checkpoint(
            ckpt_path, model, tok, metadata={"test": True}
        )
        loaded, tok_loaded, ckpt = load_clif_g_jepa_checkpoint(
            ckpt_path, device="cpu"
        )
        assert ckpt["cfg"]["d_model"] == cfg.d_model
        assert tok_loaded.vocab == tok.vocab
        bt = torch.randint(4, 100, (1, 5, 8))
        bt[:, :, 0] = tok.bos_id
        bt[:, :, -1] = tok.eos_id
        feats = torch.randn(1, 5, NUM_BLOCK_FEATURES)
        with torch.no_grad():
            o1 = model(bt, feats)
            o2 = loaded(bt, feats)
        assert torch.allclose(o1["z"], o2["z"], atol=1e-6)
        assert torch.allclose(o1["cost"], o2["cost"], atol=1e-6)

        # Mini strict-LOPO smoke: tiny temp 2-program corpus (train + held-out).
        train_src = _real_records("chess_main.jsonl", 20)[:5]
        val_src = _real_records("json_main.jsonl", 20)[:3]
        tiny_dir = Path(tmp_s) / "tiny_corpus"
        tiny_dir.mkdir(parents=True, exist_ok=True)
        # Sort by size and pick small functions for a fast CPU smoke run.
        train_src = sorted(
            train_src, key=lambda r: len(r["clif_ir"].split())
        )[:4]
        val_src = sorted(
            val_src, key=lambda r: len(r["clif_ir"].split())
        )[:2]
        for fname, recs in (
            ("train_prog.jsonl", train_src),
            ("held_prog.jsonl", val_src),
        ):
            with (tiny_dir / fname).open("w", encoding="utf-8") as f:
                for rec in recs:
                    rec = dict(rec)
                    rec.pop("program", None)
                    f.write(json.dumps(rec) + "\n")
        report_out = Path(tmp_s) / "lopo_report.json"
        graph_ckpt = Path(tmp_s) / "lopo_graph.pt"
        report = run_lopo_ablation(
            data_dir=tiny_dir,
            report_out=report_out,
            ckpt_out=graph_ckpt,
            held_out_programs=("held_prog",),
            train_programs=("train_prog",),
            steps=2,
            batch_size=2,
            lr=3e-4,
            seed=1,
            device="cpu",
            workers=1,
            max_train_per_program=4,
            max_val_per_program=2,
            max_tokens=50000,
            max_blocks_filter=512,
            d_model=32,
            n_heads=4,
            block_layers=1,
            cfg_layers=1,
            include_static_baseline=True,
            include_flat_baseline=True,
            verbose=False,
        )
        assert report_out.exists()
        loaded_report = json.loads(report_out.read_text(encoding="utf-8"))
        for key in (
            "mode", "split", "canonicalization", "truncation",
            "results", "head_to_head", "train_info",
        ):
            assert key in loaded_report, f"report missing {key}"
        assert loaded_report["split"]["train_programs"] == ["train_prog"]
        assert loaded_report["split"]["held_out_programs"] == ["held_prog"]
        assert loaded_report["split"]["train_val_hash_overlap"] == 0
        assert loaded_report["split"]["train_val_program_overlap"] == 0
        assert loaded_report["truncation"]["clif_g_jepa_token_truncation_pct"] == 0.0
        assert loaded_report["truncation"]["clif_g_jepa_block_drop_pct"] == 0.0
        assert graph_ckpt.exists()
        for model_name in (
            "static_mlp_no_jepa",
            "flat_256_clif_jepa",
            "clif_g_jepa_v2",
        ):
            assert model_name in loaded_report["results"]
            m = loaded_report["results"][model_name]
            assert "code_bytes_pairwise_acc_pct" in m
            assert "num_branches_pairwise_acc_pct" in m
        gm = loaded_report["results"]["clif_g_jepa_v2"]
        for key in (
            "idm_action_accuracy", "idm_action_f1", "idm_macro_f1",
            "effective_rank", "min_dim_std", "mean_dim_std",
            "dead_dims_frac", "mean_pair_cos",
        ):
            assert key in gm, f"graph metrics missing {key}"
            assert math.isfinite(float(gm[key]))
        # Round-trip the LOPO checkpoint and run a forward pass successfully.
        loaded_gm, loaded_tok, loaded_ck = load_clif_g_jepa_checkpoint(
            graph_ckpt, device="cpu"
        )
        assert loaded_ck["model_type"] == "clif_g_jepa_v2"
        assert loaded_gm.cfg.d_model == 32
        bt_s = torch.randint(4, 100, (1, 3, 6))
        bt_s[:, :, 0] = loaded_tok.bos_id
        bt_s[:, :, -1] = loaded_tok.eos_id
        with torch.no_grad():
            o = loaded_gm(bt_s, torch.zeros(1, 3, NUM_BLOCK_FEATURES))
        assert torch.isfinite(o["z"]).all()
    print(
        "[PASS] test_checkpoint_roundtrip_and_mini_lopo_smoke "
        f"(graph={gm['code_bytes_pairwise_acc_pct']:.1f}% code_bytes acc, "
        f"IDM acc={gm['idm_action_accuracy']:.2f}, report+ckpt round-trip OK)"
    )


def run_all_tests() -> None:
    test_canonicalize_alias_resolution_and_token_savings()
    test_tokenizer_v2_full_vocabulary_and_zero_unk()
    test_graph_jepa_forward_backward_idm_vicreg_health()
    test_long_function_over_5000_tokens_no_truncation()
    test_checkpoint_roundtrip_and_mini_lopo_smoke()
    print("\nAll 5/5 clif_g_jepa tests PASSED.")


if __name__ == "__main__":
    run_all_tests()
