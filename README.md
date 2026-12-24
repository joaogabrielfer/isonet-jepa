# isonet-jepa

Semantic **AST-JEPA** operating over a pure, minimal, De Bruijn typed Core AST backed by a confluent **Interaction Net** compiler/runtime and formal **Z3 (`QF_UFBV`)** verification.

## Architecture

- **`core-lang/`** (Rust): 10-node typed De Bruijn AST, local type checker, reference evaluator (32-bit wrapping semantics), 64-token prefix vocabulary, and `TypeMaskDecoder` guaranteeing 100% finite, syntactically and type-valid decoding.
- **`inet-runtime/`** (Rust): Deterministic AST → Interaction Net lowering (automatic `Era`, balanced `Dup` trees, and Lamping/Asperti level-indexed `Bracket`/`Croissant` delimiters) + confluent active-pair reducer with exact interaction-step counting.
- **`data-gen/`** (Rust): Multi-threaded (`rayon`) procedural dataset generator using `egg` e-graphs (`Core` & held-out `Extended` rewrite sets), Interaction Net execution traces, verified 1-node hard negatives, equivalence-class-grouped splits, and Snappy Parquet / JSONL export.
- **`verifier/`** (Rust): Bounded fuzzing equivalence checker, symbolic normalizer → `QF_UFBV` SMT-LIB2 emitter for exact Z3 proofs, `egg` & STOKE-style MCMC baselines, and a persistent JSON-over-stdio RPC bridge.
- **`model/`** (Python / PyTorch): LeJEPA backbone (`E_theta`, `P_phi`, `E_out`), frozen-backbone lightweight type-masked decoder (`D_psi`), Cost Head (`C_omega`), and Phase 4 Latent-Space Superoptimizer + benchmark harness.

## Quickstart

```bash
# 1. Run Rust unit & property tests
cargo test --workspace
cargo build --release -p verifier

# 2. Generate 100k verified tuples (Parquet)
cargo run --release -p data-gen -- --count 100000 --output data/dataset_100k.parquet

# 3. Train LeJEPA backbone, frozen-backbone decoder + cost head, and benchmark superoptimizer
.venv/bin/python -m model.train_jepa --data data/dataset_100k.parquet
.venv/bin/python -m model.train_decoder --data data/dataset_100k.parquet
.venv/bin/python -m model.superopt --data data/dataset_100k.parquet --split test
```
