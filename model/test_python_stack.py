"""Cross-verification tests for Python TypeMaskDecoder, Parquet loader, Rust verifier RPC, and Z3."""

from __future__ import annotations

import random

from model.dataset import ASTJepaDataset
from model.verifier_client import VerifierClient
from model.vocab import (
    ID_EOS,
    TypeMaskDecoder,
    parse_type_tokens,
)


def test_python_mask_replays_rust_dataset_and_verifies_with_z3() -> None:
    ds = ASTJepaDataset("data/dataset_100k.parquet", split="val", limit=200)
    assert len(ds) == 200

    # 1. Replay 200 Rust-generated ASTs through Python TypeMaskDecoder (must accept 100%)
    for i in range(len(ds)):
        ty = parse_type_tokens(ds.type_tokens_raw[i])
        dec = TypeMaskDecoder(ty, max_expr_depth=10, max_type_depth=2)
        for tok in ds.anchor_tokens_raw[i]:
            dec.step(tok)
        assert dec.is_done(), f"Decoder not done after anchor {i}"
        assert dec.valid_mask()[ID_EOS]

    # 2. Random rollouts from Python TypeMaskDecoder must be accepted by Rust verifier
    rng = random.Random(123)
    with VerifierClient() as client:
        for i in range(50):
            ty = parse_type_tokens(ds.type_tokens_raw[i])
            dec = TypeMaskDecoder(ty, max_expr_depth=4, max_type_depth=1)
            while not dec.is_done():
                mask = dec.valid_mask()
                valid = [tid for tid, ok in enumerate(mask) if ok]
                assert valid
                dec.step(rng.choice(valid))
            c = client.cost(dec.tokens, probes=8)
            assert c["status"] == "cost_ok", f"Rust rejected Python-decoded AST: {c}"

        # 3. Verify 20 (anchor, best) pairs with Z3 QF_UFBV exact equivalence
        z3_proven = 0
        for i in range(20):
            res = client.verify(
                ds.anchor_tokens_raw[i],
                ds.best_tokens_raw[i],
                probes=16,
                smt_prove=True,
            )
            assert res["ok"] and res["fuzz_equiv"], f"Equiv failed on {i}: {res}"
            assert res["smt_proven"], f"Z3 failed to prove equiv on {i}: {res}"
            z3_proven += 1

        # 4. Verify 10 hard negatives are caught by fuzzing/Z3
        for i in range(10):
            res = client.verify(
                ds.anchor_tokens_raw[i],
                ds.neg_tokens_raw[i],
                probes=16,
                smt_prove=True,
            )
            assert res["ok"] and not res["fuzz_equiv"], f"Hard neg was not caught on {i}: {res}"

    print(
        f"[OK] Python TypeMaskDecoder 100% matched Rust on 200 dataset ASTs + 50 random rollouts; "
        f"Z3 QF_UFBV proved {z3_proven}/20 equiv pairs and caught 10/10 hard negatives."
    )


if __name__ == "__main__":
    test_python_mask_replays_rust_dataset_and_verifies_with_z3()
