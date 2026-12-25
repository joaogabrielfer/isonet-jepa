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

### Milo Agent Caveats Tracked & Addressed
1. **64-bit Trapping Overflow (`bvsaddo`/`bvssubo`/`bvsmulo`):** `Milo-Core` v3 uses 64-bit `i64`, and `verifier` supports a `--trap-overflow` Z3 mode checking exact `(trapped_lhs == trapped_rhs) && (!trapped => val_lhs == val_rhs)` equivalence so associative rewrites like `(a + b) + c -> a + (b + c)` are rejected whenever overflow behavior can differ.
2. **Cost-model alignment:** v3 uses Cranelift-calibrated op weights + `peak_live_nodes` + `dup_count`; once Milo has VM/Cranelift timing hooks, swap only the tiny `CostHead` $C_\omega(z)$ on real measured VM/native costs while keeping $E_\theta$ frozen.
3. **Scope & purity:** Recursive calls stay opaque (`QF_UFBV`), translator gets dedicated round-trip tests, and purity boundary hooks into Milo M5.
4. **Shipping bar:** Always benchmark against `egg + Z3` alone on real Milo programs (including future self-hosted Milo compiler IR).

---

## 3. Self-Play Data Flywheel & Tandem Compiler Co-Design (v3+ / Long-Term Scaling)

### A. Continuous Verified Self-Play Ledger (Starting Now!)
Every time `isonet-jepa` + `verifier` discovers a Z3-proven optimization `orig → opt` (especially ones beating `egg(Extended)` or discovered on OOD depth 6–9 / real Milo functions), append it to a permanent **Verified Optimization Ledger** (`data/selfplay_ledger.jsonl` / Parquet):
- Record `(orig_tokens, opt_tokens, type_tokens, cost_before, cost_after, trap_overflow_proven, source_tag)`.
- Periodically fold ledger discoveries back into training (replay buffer + harder mutated/expanded variants of winning programs) so every generation of JEPA strictly surpasses the last.
- Because every entry is **Z3-proven**, the self-play loop has **zero model-collapse / hallucination drift** (unlike LLM synthetic self-training).

### B. Designing the Milo Compiler to Generate Elite Training Data
1. **IR Dump Hook (`milo build --dump-pure-ir`):** Export every pure function & pure expression sub-DAG from real Milo programs (stdlib, benchmarks, and eventually the self-hosted Milo compiler!) as normalized `Milo-Core` tuples + type signatures + live execution traces from `milo test`.
2. **Real Execution Profiles as `CostHead` Labels:** Capture actual `milo-vm` opcode counts / Cranelift native cycle counts + heap allocation counts per pure sub-DAG to train hardware-accurate `CostHead`s on the frozen semantic JEPA.
3. **Pass-Trace Equivalence Mining:** Whenever Milo's own deterministic passes (constant folding, CSE, inlining, dead-code elimination, Perceus reuse analysis) rewrite `IR_before → IR_after`, log `(IR_before, IR_after)` as free, real-world equivalence pairs!
4. **Long-Term Tandem Compiler Optimizations (50M–500M Scale):**
   - **Patch/Block-Level JEPA:** Move from single-vector pooling to per-basic-block / per-subtree latents ($z_1, \dots, z_K$) to optimize 2k–8k token functions without compression bottlenecks.
   - **Proof-Carrying Optimization (Witness Emission):** Beyond Z3's loop-free `QF_UFBV` horizon, have JEPA emit compact rewrite witnesses / pass schedules that Milo's compiler verifies in microseconds.
   - **Joint Cross-Abstraction Jumps:** Combine ADT deforestation + Perceus/FBIP in-place reuse (`dup_count → 0`) + branchless lowering + SIMD vectorization in a single latent search, overcoming traditional compiler phase-ordering limits.
   - **Paper / Benchmark Milestone:** Benchmark matched-parameter Seq2Seq vs. JEPA+latent search on real Milo → Cranelift native binaries and public Souper/LLVM bitvector corpora.

### C. v4 Representation Quality Upgrades (Closing Train–Val `dist_eq` Gap)
1. **Multi-Equivalent E-Class Sampling:** Sample 2–3 distinct mid-sized equivalents per e-class (avoiding 84% `equiv == best` overlap) and train symmetric basin attraction across all pairs (`anchor ↔ mid_1 ↔ mid_2 ↔ best`).
2. **Tree-Aware AST Positional Encoding / Relative Tree Attention:** Replace flat 1D prefix positions with `(ast_depth, child_slot, subtree_span)` or relative tree-distance attention bias so associative/commuted subtrees align cleanly regardless of prefix offset.
3. **Mixed-Depth Training Distribution (Depth 3–8):** Include harder depth 7–8 programs directly in training (alongside real Milo IR & verified self-play ledger entries) so deeper OOD generalization starts from a much stronger base.
4. **Balanced Basin/Cliff Schedule:** Anneal `lam_equiv` vs `lam_cliff` so equivalence basins stay tight (`val dist_eq → < 0.30`) while preserving sharp hard-negative separation (`val dist_neg > 1.0`).

---

## 4. Novel Architectural Upgrades from 2025–2026 Research Frontier (v4+ / v5)

Synthesized from recent literature on *Latent Program Networks (LPN)*, *LoopFormer / Adaptive Looped Transformers*, *Compiler-JEPA*, and *Fixed-Point Reasoning Models*:

1. **Learned Semantic-Basin Energy Barrier ($E_{\text{equiv}}(z_0, z^*)$):**
   - Today's latent GD/CEM relies on a crude isotropic L2 ball $\alpha \Vert z - z_0 \Vert_2^2$ to stay inside the original semantic equivalence basin.
   - Train a tiny bilinear/MLP energy discriminator $E_{\text{equiv}}(z_0, z) \in [0, 1]$ on our exact `(anchor, equiv1/equiv2/best)` positives vs `(anchor, 1-node hard_neg)` negatives, and add it directly to the latent search objective: $\min_z C_\omega(z) + \alpha \Vert z - z_0 \Vert_2^2 + \beta E_{\text{equiv}}(z_0, z)$.
   - This lets latent search move **farther along the true curved equivalence manifold** (larger structural leaps!) without crossing a 1-node semantic cliff.

2. **Elastic-Depth Shortcut Consistency (LoopFormer 2026):**
   - Supervise **two** loop depths on the same batch (`T_fast = 3` and `T_deep = 6`) with a lightweight consistency loss $\Vert \text{sg}(z_{\text{deep}}) - z_{\text{fast}} \Vert_2^2$ so deeper unrolling monotonically refines representations instead of drifting — making dynamic test-time unrolling (`T = 3 → 16+`) strictly monotonic.

3. **Latent Flow Matching ($z_{\text{anchor}} \to z_{\text{best}}$):**
   - Instead of only single-step prediction or gradient descent on a scalar cost surrogate, train a tiny **Conditional Flow Matching velocity field** $v_\theta(z_t, t, \text{cost\_target})$ inside the frozen JEPA latent space.
   - Transports $z_0 \to z^*$ along an optimal-transport trajectory in 4 ODE steps (`< 2 ms`), capturing **multi-modal optimization leaps** (e.g., either SIMD vectorize OR algebraic cancel) that MSE predictors blur together.

4. **Action-Conditioned Compiler Pass JEPA ($P_\phi(z, a)$):**
   - Condition the predictor on discrete semantic optimization actions (`0 = deforest ADTs`, `1 = scalar→SIMD`, `2 = eliminate DUPs / linearize`, `3 = algebraic simplify`, `4 = branchless`).
   - Enables compositional latent planning (`z_0 → deforest → linearize → vectorize`) before decoding a single token.

5. **Hierarchical / Subtree Patch-Level JEPA (H-JEPA for 500–4,000 Token Functions):**
   - Replace single-vector global pooling with per-subtree / per-basic-block latent patches $(z_1, \dots, z_K)$ so whole compiler passes and multi-block loops optimize without information-bottleneck compression loss.

---

## 5. Additional 2025–2026 Frontier Directions for v4+ / v5

5. **AST-Anchored Discrete Flow Matching / Typed-Hole Shaped Generation (`ASTRAL`, `BiG-Flow`, 2025–2026):**
   - Treat masked AST nodes as **typed holes** and apply discrete flow matching directly over AST token transitions shaped by our exact `TypeMaskDecoder` grammar constraints — enabling non-autoregressive bidirectional infilling, localized sub-tree repair inside large regions, and multi-hop structural edits without left-to-right exposure bias.
6. **ML-Guided Equality Saturation (`Omelette` / EGRAPHS 2025–2026, `EqiForge` 2026):**
   - Use our frozen JEPA `CostHead` + `EquivEnergyHead` (and Cranelift CLIF cost model) to **schedule e-graph rewrites and guide extraction** inside `egg`, combining high-level algebraic/ADT rules and low-level Cranelift/SIMD ops in one unified e-graph without combinatorial blowup.
7. **Cross-Modal Execution-Trace Grounding (`AC-JEPA`, `H-JEPA`, 2025–2026):**
   - Jointly anchor JEPA's symbolic AST latent against **real runtime `(input, output)` behavioral sample embeddings** harvested from Milo's `programs.json` (up to 32 real dynamic samples per region), plus hierarchical macro-region (allocation/control-flow) vs micro-expression (arithmetic/SIMD) latent scales.
