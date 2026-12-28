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

---

## 6. Proof-Carrying Neural Compilation & Dynamic → Manual Memory Management (`v5+`)

Real x86-64 `perf` profiling across 6 native Milo binaries (`docs/RESEARCH_LOG.md` Entry 11) proved that **33%–73% of all CPU cycles** sit inside `milo_native::runtime::unpack`, `tuple_get`, `Value::clone`, `value::free`, `drop_glue`, and heap `cells`/`malloc`/`cfree` — while pure scalar leaf expressions are already saturated (`+2.6%–3.2%` on `chess_fast`).

To unlock **2×–5× whole-program speedups** without ever weakening our **Zero Miscompilations** invariant, we shift from *"AI invents raw AST tokens → Z3 proves end-to-end equivalence from scratch"* to **Proof-Carrying Neural Compilation**: *AI searches over structured transformations, invariants, guards, or memory plans, and a fast deterministic checker (Z3, type checker, or linear/region verifier) certifies 100% safety.*

### A. Optimizing Beyond Monolithic Z3 Equivalence
1. **Sound-by-Construction Rewrite Schedules / Tactics *(100% Sound — Highest Scale)***
   - Train AST-JEPA policy heads to emit a **sequence of individually verified compiler passes/tactics** (e.g., `unbox(arg0) → worker_wrapper → inline(f) → fuse_loop → drop_rc(x) → vectorize(4)`). Because each primitive pass is proven sound once in the compiler, arbitrary multi-pass schedules over entire functions/modules are 100% sound by construction without end-to-end monolithic SMT proofs.
2. **Neural Loop Invariants & Lock-Step Bisimulation *(100% Sound for Unbounded Loops)***
   - The model proposes **both** the rewritten loop **and** a lock-step simulation invariant $I$ tying original and rewritten loop state together. Z3 only checks two fast loop-free obligations: **Base Case** ($i=0$) and **Inductive Step** ($I_k \implies I_{k+1}$).
3. **Guarded / Speculative Optimization with Runtime Deoptimization *(100% Sound via 1 Check)***
   - When a rewrite is valid under precondition $P$ (non-aliasing buffers, `rc == 1`, non-overflowing loop trip count `n < 2^30`, finite non-NaN floats), Z3 proves `P(inputs) => (orig == cand)`. The compiler emits a single fast guard outside the hot loop (`if P { fast_path() } else { fallback() }`).
4. **Domain-Relaxed Equivalence Contracts *(Opt-In Soundness)***
   - Explicit compiler/effect flags (`--fast-math`, M5 `!Panics` pure regions allowing reorder without preserving exact panic order) widen legal rewrites cleanly under user-declared contracts.
5. **Bounded Model Checking (`k <= 16`) + Differential Fuzzing *(Advisory / Opt-In Only)***
   - Never enabled silently under sound `--superopt`; reserved for `--superopt-suggest` human-reviewable refactors or offline research discovery.

### B. Turning Dynamic Memory Management (RC) Into Static / Manual Memory Management
Deciding optimal global memory layout, borrowing, reuse, and arena boundaries across a call graph is an **NP-hard optimization problem** (ideal for AST-JEPA + `perf` hardware rewards), whereas **verifying** memory safety of a proposed plan is a fast, deterministic $O(N)$ check:

1. **Tier 1 — Neural Borrow / Ownership & Reuse Inference (Perceus++: Killing `Value::clone` & `value::free`):**
   - AST-JEPA proposes per-parameter borrow/own and cell-reuse annotations across functions to minimize measured RC traffic (`17%–36%` of CPU in `chess_fast`/`bzip2`/`sqlite`).
   - Milo's deterministic linear/ownership checker verifies zero use-after-free, zero double-free, and zero leaks before accepting.
2. **Tier 2 — Learned Escape Analysis & Scoped Arena / Stack Promotion (`malloc`/`cfree` → Stack / Bump Arena):**
   - Groups short-lived allocations (`cells::make_other`, `realloc`, `cfree`) into stack frames or scoped bump arenas (1-instruction pointer-bump allocation, zero per-object RC, 1-instruction bulk free at scope exit — integrating directly with Milo's `experiments/memory/examples/arena_types.milo`).
   - Verified by a deterministic region/lifetime type checker (MLKit / Rust-style lifetimes) proving zero escaping pointers.
3. **Tier 3 — Guarded In-Place Mutation (Functional Update → Imperative Loop):**
   - Hoists a single `if is_unique(buf)` check outside hot functional update loops (`array.put`, board/tree updates), clones once only if shared, then runs raw unboxed in-place mutation with zero RC overhead inside the loop.
4. **Tier 4 — Learned Representation Unboxing (Killing `milo_native::runtime::unpack` & `tuple_get` — `35%–49.5%` CPU):**
   - Treats boxed `milo_vm::Value` vs. flat unboxed registers/structs/typed-arrays as an ML-guided worker-wrapper / layout optimization certified by Milo's own type checker — directly targeting the largest single runtime cost measured in Entry 11.

---

## 7. v6 Training Blueprint & Recorded Speedup Strategies (Wait for Milo Phase B/C Before Cloud Spend!)

**Hard rule before launching v6 cloud training:** Do **not** spend cloud GPU budget training a bigger scalar-only model — Entry 18–20 proved scalar leaves are saturated (`4.19× egg`, `+3.16%` on `chess_fast`) and `inline`/`specialize` alone caps at `~2–3%`. Launch v6 **only after Milo lands Phase B Ownership/Perceus Reuse (`--memory-plan`) and/or Phase C Unboxed Loops & Flat Arrays**!

### Recorded Proven Strategies to Carry Forward into v6
1. **2-Step ("Sandwich") Optimization Pipeline (`Entry 20`):**
   - Train a unified v6 backbone that emits **Step 1 compiler annotations** (`--pass-plan`: per-function + callsite `inline_calls`, `--memory-plan`: `@borrow`/`@own`/`@reuse`/`@stack`/`@unbox`, `-O2` vs `-Oz` conditioning token) **AND** executes **Step 3 post-pass superoptimization** over the newly exposed post-inline/post-unbox IR regions (harvested via `milo-superopt --dump-v4 --pass-plan`).
   - Entry 20 proved Step 1+2 exposes **`+200` brand-new post-inline regions** across 4 programs and multiplies rewritten sites **`4.3×`** on `bzip2` (`150 → 648` places).
2. **Closed-Loop Real-Hardware Reward Dataset (`runs/m5_oracle_plan_*.json`, `runs/m5_annotator_and_oz_report.json`):**
   - Never rely solely on passive imitation of Milo's default pass dumps (`pass_pairs.jsonl`). Collect real compiled native `(wall_clock_ms, elf_bytes)` rewards via interleaved `milo build --pass-plan` / `--memory-plan` rollouts and fine-tune via Verified DPO / ReST-EM (matching Entry 18's `ce=0.1945`, `pref_acc=74.9%`).
   - Always pass **identical static + optional PGO (`num_calls`) features** into the JEPA annotator head (fixing the Entry 20 LOPO confound) and keep a dedicated fine-tuned policy head on top of the frozen JEPA backbone so JEPA's `+1.01 pp` hardware accuracy (`95.0%` bytes, `89.9%` `ns/call`) pairs with `>=88%` pass-policy accuracy!
3. **Dual-Objective `-O2` (Speed) & `-Oz` (Binary Size) Conditioning:**
   - Condition both the annotator and rewriter on a target mode `[speed_weight, size_weight]`.
   - Entry 20–21 `-Oz` lesson (Milo `644d2b7` `specialize -> fuse -> unbox`): **never** deny `specialize` in `-Oz` (blocking `specialize` breaks downstream `fuse` & `unbox`, making `chess_clear` `-353%` slower AND `+58 KiB` larger). Instead, cut binary size cleanly via `inline_limit=0` (except `<=48B` wrappers) + callsite `inline_calls=false`, which shrinks **and** speeds up large binaries (`sqlite` **`-923 KiB` / `+10.3%` faster**, `bzip2` **`-151 KiB` / `+5.7%` faster**, `chess_clear` **`-4.5 KiB`**).
   - For `-O2` callsite `inline_calls`, only emit explicit denials (`false`) for truly massive low-probability callees (`>=768B`, `p_inl < 0.25`) in large callers (`>=640B`) — never blanket-deny based on missing PGO `num_calls == 0`. That eliminated all regressions across all 6 Milo `644d2b7` programs (`+3.79%` `chess_fast`, `+2.34%` `chess_clear`, `+3.51%` `json_fast`, `+0.90%` `inflate_fast`, `+6.95%` `sqlite`).
4. **JEPA Architecture Winners Confirmed by Controlled Ablations (`Entry 17–20`):**
   - Keep `d_model=512` LoopFormer Elastic-Depth (`T~U(4,8)`, `T-BPTT=4`) + TreePos + AC-JEPA + H-JEPA + Cranelift-0.139-stamped targets (`--use-clif-costs`) + Residual `ActionConditionedPassJEPA` (`predict_residual_edit`, `+0.0494` over identity) + `CegisRepairHead` (`52%` standalone / `74%` union Z3 recovery) — **proven `+40.9%` dyn cycles & `+65%` wins over matched genius-trained No-JEPA `Seq2Seq`!**
   - Keep per-epoch atomic `.latest.pt` + `vol.commit()` + `--resume` + `--grad-accum` in `modal_train_v6.py` (proved zero lost epochs under Modal spot preemption!).
5. **Phase B & C Formal Verifiers & Compiler Alignment Ready for v6:**
   - `core-lang/src/tactics.rs` (`verify_memory_plan`, $O(N)$ borrow/reuse/arena safety checker) + `model/m5_memory_advisor.py` + `checkpoints/v5/m5_memory_head_v5.pt` (proved frozen 6-pass JEPA hits `0.981–0.982` AUROC on formal memory/escape/reuse properties without ever training the backbone on ownership labels!).
   - `verifier/src/v5_smt.rs` (`QF_ABV` symbolic array + guarded aliasing + unbounded loop bisimulation Z3 verifier) + `model/v5_phase_c_mine.py` (`data/phase_c_verified.jsonl`: `1,200` 100% Z3-proven records at `44.5` proofs/sec).
   - **Milo `3c83887` 100%-Code CLIF Superoptimization Frontier (Entry 23):** Milo now exposes `--dump-clif`, `--clif-rewrites`, and `--cpu native` right before Cranelift codegen, covering **`100%` of every compiled program (`6,041` fns / `4.80M` CLIF insts across 6 benchmarks, pure AND impure)**! Our budgeted 64-bit Z3 `QF_AUFBV` verifier (`verifier/src/clif_smt.rs`) + CLIF Superoptimizer v2 (`model/clif_superopt.py`) already rewrote **`98.8%` of all functions** with `0` warnings, cutting **`-18.2%` branch misses & `-12.1%` L1 I-cache misses & `-195 KiB` on `bzip2` (`+4.27%` stacked wall-clock)**, **`-16.2%` branch misses & `-16.5%` I-cache misses on `chess_clear`**, and **`-14.1%` branch misses & `-1.55 MiB` on `sqlite`**. **For v6 cloud training, adding a CLIF-JEPA head/pretraining corpus over real Cranelift CLIF SSA blocks & loops (rewarded by P-core `perf stat` counters + Z3 `verify_clif_equiv`) is now our highest-leverage path to `15%–40%+` whole-program speedups alongside Milo's upcoming builtin flat `Array`/`Bytes`!**
   - `milo-bridge` + `verifier` (`--trap-overflow` 64-bit `QF_UFBV` + `param_bounds`)
