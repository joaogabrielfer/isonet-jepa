# AGENTS.md — `isonet-jepa` Repository Guide

This repository implements **isonet-jepa**, a Semantic AST-JEPA + Interaction Net + 64-bit Z3 (`QF_UFBV`) Superoptimizer designed to integrate as an opt-in `--superopt` pass for the **Milo** compiler (`/home/joaogabriel/personal/programming/projects/milo`).

> **If you are a Milo compiler agent:** Read [docs/MILO_INTEGRATION.md](docs/MILO_INTEGRATION.md) first — it has the exact IR contract, purity rules (both pre-M5 and post-M5), `--trap-overflow` Z3 verification guarantees, CLI commands, and real-IR data-harvesting format.

---

## Repository Layout

| Path | Language | Role |
| :--- | :--- | :--- |
| `core-lang/` | Rust | Milo-Core v3 AST (35 ops, `i64`, `Vec2` SIMD, `Pair`/`Option`), De Bruijn type checker, 128-token prefix tokenizer, `TypeMaskDecoder` |
| `inet-runtime/` | Rust | 1-to-1 AST-to-Interaction-Net lowering & reducer measuring 3 axes: `steps` (Cranelift-weighted), `peak_live_nodes`, `dup_count` (linearity proxy) |
| `data-gen/` | Rust | Parallel procedural AST generator, `egg` e-graph multi-equiv sampler, 1-node hard-negative mutator, ledger/Milo-IR replay, Snappy Parquet exporter |
| `verifier/` | Rust | Extended fuzzing + 64-bit `QF_BV`/`QF_UFBV` Z3 SMT-LIB2 emitter with `--trap-overflow` mode + `egg`/`MCMC` baselines + persistent JSONL RPC CLI |
| `milo-bridge/` | Rust | Bidirectional `milo-ir ↔ Milo-Core v3` translator (with constant-pool & opaque-call lifting), trapping reference evaluator, content-addressed `ProofCache` |
| `model/` | Python / PyTorch | Autonomous Dynamic Looped `ASTEncoder` (Huginn-style + tree-aware pos encoding), 3-axis `CostHead`, KV-cached `ASTDecoder`, batched beam search, `superopt.py`, `superopt_milo.py`, `train_seq2seq.py` |
| `checkpoints/MANIFEST.json` | JSON | Versioned metadata & SHA-256 hashes of trained model checkpoints (binary `.pt` weights are `.gitignore`d; stored locally + on Modal Volume `isonet-jepa-v3-vol`) |
| `docs/MILO_INTEGRATION.md` | Markdown | Live integration contract & handoff guide for Milo compiler agents |
| `docs/FUTURE_NOTES.md` | Markdown | Long-term architecture notes (Unison content-addressing, v4+ upgrades, tandem compiler co-design) |

---

## Essential Commands

```bash
# 1. Build & verify all 5 Rust crates
cargo test --workspace
cargo build --release -p data-gen -p verifier -p milo-bridge

# 2. Verify Python <-> Rust TypeMaskDecoder parity, KV-cache, and Z3 trap_overflow proofs
.venv/bin/python -m model.test_python_stack

# 3. Run end-to-end real Milo kernel benchmark (100% Z3 --trap-overflow verified)
.venv/bin/python -m model.superopt_milo --target cranelift --trap-overflow

# 4. Run full v3/v4 superoptimizer benchmark (auto-logs Z3 wins to data/selfplay_ledger.jsonl)
.venv/bin/python -m model.superopt \
  --data data/bench_v3_big.parquet --split test \
  --jepa-ckpt checkpoints/v3/jepa_v3.pt --dec-ckpt checkpoints/v3/decoder_v3.pt \
  --trap-overflow --num-programs 150
```

---

## Non-Negotiable Invariants

1. **Zero miscompilations:** Every candidate rewrite emitted for Milo MUST pass `verifier` with **`trap_overflow = true`** (`Z3 QF_UFBV unsat`), guaranteeing identical trapping behavior on 64-bit signed `Add`/`Sub`/`Mul`/`Neg` overflow as well as identical return values.
2. **Zero semantic leakage in splits:** All dataset train/val/test splits are grouped strictly by `behavior_hash` (never random row splits).
3. **100% Python ↔ Rust `TypeMaskDecoder` parity:** Any change to `core-lang/src/tokens.rs` or `core-lang/src/mask.rs` MUST be mirrored in `model/vocab.py` and verified by `model.test_python_stack`.
4. **Never commit raw `.pt`/`.parquet` binaries or Modal tokens:** Record new released checkpoints in `checkpoints/MANIFEST.json` with SHA-256 hashes and Modal Volume paths.
