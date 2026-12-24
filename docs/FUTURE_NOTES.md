# Future Architecture & Research Notes (`isonet-jepa`)

## 1. Content-Addressed Codebases (Unison / Blood Style)

In **Unison** (and **Blood**), the canonical, nameless (De Bruijn), content-addressed AST is the **de-facto source of truth** rather than text files. Pairing this paradigm with `isonet-jepa` unlocks several properties that traditional file-based compilers cannot easily express:

1. **Zero Syntax / Binding Friction:**
   - `isonet-jepa` already operates directly on canonical De Bruijn ASTs.
   - Variable names and surface formatting become pure editor/UI metadata; the abstract form *is* both the stored program and the JEPA input.

2. **Two-Level Addressing (`syntax_hash` + Verified `semantic_basin`):**
   - Standard content-addressing hashes exact AST structure (`#ast_hash`), so refactoring `x + 0` → `x` changes the hash.
   - Pairing content-addressing with `isonet-jepa + Z3` enables **verified equivalence sets** linking multiple provably identical implementations (`readable_source`, `min_time`, `min_space`, `target_arch`) under one semantic equivalence class — letting compilers pick the optimal verified variant per target (VM, Cranelift native, Wasm, GPU) without breaking callers.

3. **Permanent, Globally Shareable Superoptimization Ledger:**
   - Because every pure definition is immutable and content-addressed, a Z3-proven optimization `(#orig_hash → #opt_hash, proof_cert, cost_profile)` is **permanently valid forever**.
   - Cold superoptimization runs once (offline/CI/background); every subsequent build or teammate hits the verified cache in `< 0.01 ms`.

4. **Semantic Code Search, Deduplication & Synthesis:**
   - Every definition in the codebase automatically carries a semantic embedding $z = E_\theta(\text{AST})$, enabling instant semantic deduplication ("two functions written differently that compute the same thing") and latent-space synthesis directly inside the codebase store.

---

## 2. Milo Compiler Integration Roadmap (`v3`)

- Define a compact ~18–20 node **`Milo-Core`** De Bruijn AST (`i64` + `Const(0..7)` constant pool, `Mul`/`Div`/`Rem`/`Neg`/`Le`, `Pair`/`Fst`/`Snd`, tagged `Ctor`/`Match`).
- Round-trip `milo-ir → Milo-Core → isonet-jepa + egg + Z3 → milo-ir` on pure functions and pure sub-DAGs (with opaque lifting for effectful/unsupported ops), feeding both `milo-vm` and future Cranelift / Wasm backends.
- Train a **Dynamic Autonomous Looped Transformer** (no finite `step_emb`, randomized `T ~ Uniform(2, 12)` + Truncated BPTT, dynamic fixed-point halting `||h_t − h_{t-1}|| < ε`) on Modal `L40S`, then export weights (~12M fp16) to pure Rust (`candle`/`ort`) for an opt-in `milo build --superopt` tier.
