# `isonet-jepa` Pre-v5 Validation vs. v5 Leap Roadmap

> **Goal:** Exhaust every **cheap, local (`$0`), high-signal** pretraining-reuse, post-training, and search-time experiment on `v4` — validated strictly on real Cranelift 0.139 metrics and running native Milo binaries — **before** launching the big **v5** training run so v5 is our largest real-world leap yet.

---

## Part A — What We Can Build, Test & Validate **BEFORE v5** *(Zero Backbone Retrain, `$0` Local GPU, Running-Code Validated)*

Everything here reuses our already-trained `checkpoints/v4/jepa_v4.pt` (`8.03M`) and `decoder_v4.pt` (`2.9M`) without changing the 128-token v4 vocabulary:

| # | Experiment / Technique | Status | What It Tests / Proves | Validation Metric |
| :--- | :--- | :---: | :--- | :--- |
| **A1** | **Embedded Cranelift 0.139 Oracle + `clif_heads_v4.pt`** (`CostHead` + `LatentFlowHead` fine-tuned on real `clif_cycles` + `cells` + `branches` + `native_bytes`) | **Done (`7d94ec5`)** | Replaces `inet` proxy illusions with real x86-64 compiled cost; **`19–0` clean sweep** over old `inet` v4 (`3.19×` `egg` dyn cycles, `-4.26%` native bytes) | Real Cranelift 0.139 on 144 hot Milo regions |
| **A2** | **Naive On-Policy GRPO RLVR** (`model/posttrain_grpo.py`, 1,200 leak-free regions, 5,840 rollouts) | **Done (Negative Ablation)** | Proved sparse-reward GRPO (`4.1%` win rate, `91%` Z3 fail) drifts toward identity (`KL=1.11`, `3–10` vs SFT), *while* still mining **187** real Cranelift wins + **5,315** Z3 hard negatives | Held-out 144 hot Milo regions |
| **A3** | **Upweighted Expert + Self-Play ReST-EM (`model/gen_expert_rewrites.py` + `train_creative_posttrain.py`)** | **Done (Breakthrough!)** | 665 curated human-expert rewrites (**552** beating `egg`) + 77 unbounded self-play wins given **35% batch share** (`89.7s` on RTX 3050). Standalone beat even `Hybrid Phase 1` (`8.10M` vs `8.03M` dyn cycles, `-3.02%` unwtd, `16` branches) and **emergently invented** `0 <= min(a, b)` in `word.and64` & `t + ((t >> 31) & 2^32)` in `sqlite`! Union ensemble hits `8.77M` (`3.48× egg`) / `-4.60%` bytes / `25` branches! | Held-out 144 hot Milo regions (`runs/milo_clif_creative_rest_ab.json`) |
| **A4** | **DPO / Preference Post-Training on Verified Pairs** *(Better RL than naive GRPO!)* | **Done (`882268d` + `decoder_v4_dpo.pt`)** | Verified DPO (`y_win ≻ orig/hard_neg`, `pref_acc=73.4%`, `kl=0.3387`) + 35% stratified ReST-EM (`665` expert + `1,000` Alien Identities + `187` self-play wins) in `158s` on RTX 3050. **New all-time standalone record: `8.31M` dyn cycles (`3.30× egg`), `-3.38%` unwtd, `-3.98%` bytes, `18` branches, `9–6` vs SFT!** | Held-out 144 hot Milo regions (`runs/milo_clif_dpo_aliens_ab.json`) |
| **A5** | **Syntax-Blind AC-JEPA `TraceSignatureEncoder` Synthesis** *(Reuses already-trained `jepa_v4.pt`!)* | **Done (`882268d`)** | Exposed `include_traces` in `Cost` RPC and added `_compute_trace_latent()` feeding `jepa_v4.pt`'s `TraceSignatureEncoder` for zero-syntax behavioral seeds | Held-out 144 hot Milo regions (`runs/milo_clif_full_beast_ab.json`) |
| **A6** | **Diversity Stepping-Stone Search (Quality-Diversity / MAP-Elites)** *(Pure Inference)* | **Done (`882268d`)** | `--creative-search` 4-paradigm QD archive (`branchless_bit`, `branchless_sel`, `branchless_arith`, `branched`) + exploratory `T=1.05` rollouts. Discovered unique win no other model found: `knight_on_rank1` (`69.4k` runs, `Chess, fast`) → **`x != (x & 7)`** (`3→2` cyc, `35→22` B, `1→0` br)! | Held-out 144 hot Milo regions (`runs/milo_clif_full_beast_ab.json`) |
| **A7** | **Rust Bottom-Up Enumerative "Alien Identity" Miner** (`verifier/src/bin/mine_aliens.rs`) | **Done (`882268d`)** | Enumerated tiny fast targets with 12 overflow stress probes + Cranelift 0.139 + Z3 `--trap-overflow` + `egg(Extended)` filter. Mined **`1,000` novel `egg`-beating Cranelift identities in `28.8s`** (`data/alien_identities_v4.jsonl`), incl. `(if x < 0 then -1 - x else x) → (x >> -1) ^ x`! | `1,000` verified identities + standalone DPO lift to `8.31M` |
| **A8** | **Z3 Commutative Canonicalization + Hash-Consing** (`verifier/src/smt.rs`) | **Done (`882268d`)** | Sorted commutative operands + `bv_cache`/`bool_cache` hash-consing. Proved **ALL `31/31` (`100%`) Milo `unproven_v4.json` timeouts `unsat` in `34.1 ms` total (`1.1 ms`/proof)** → **`864/864` (`100%`) verified, 0 miscompilations**! | `31/31` `unsat` on `milo:superopt/data/unproven_v4.json` |
| **A9** | **ML-Guided Compiler Profitability Head (Inlining / Unboxing)** *(Reuses frozen `jepa_v4.pt`!)* | **Queued (Milo Co-Design)** | Train a tiny classifier/regressor on frozen `ASTEncoder(fn)` embeddings predicting **real native wall-clock delta** of leaf-inlining/unboxing (fixing Milo's `-12%` regression on `fast chess` vs `+2%` gain on `clear chess`!) | Real native `milo build` wall-clock timings across 11 programs |
| **A10** | **Running-Code Validation Export (`runs/found_v4_beast.jsonl.gz`)** | **Done** | Exported **`399` regions (`423` strictly-scalar, 100% Z3 `--trap-overflow` verified, Cranelift-faster rewrites; `354` brand-new regions vs Milo's `155`)** via `model/export_milo_found.py` and handed off for native `Chess, fast` (`3×101` rounds) timing | Real x86-64 wall-clock ms (`3 × 101` rounds) |

### Stopping Criterion ("When Are We Ready to Launch v5?")
> **Hardware Ceiling Gate (Established `2026-12-26`, `milo` commit `c0b5fe4`):** Pure scalar leaf-expression superoptimization on current Milo IR is **empirically saturated** (`+2.6% / +3.2% / +1.7%` on `Chess, fast`, matching LLVM; Full Beast's extra `+1.5M` cycles = `~0.4 ms` across `10 s` = noise). **We MUST NOT train a scalar-only v5.**

We only launch **v5** when **all three** conditions hold:
1. **Whole-Program Flamegraph (`perf`) Profile (`tools/profile_milo.py`)** identifies exact hot loops, branch-miss sites, memory/bounds-check bottlenecks, and RC/inlining hotspots responsible for **`>= 5–50%`** of real native runtime (and serves as hardware-true `CostHead`/DPO feedback + **A9** inlining/unboxing profitability labels).
2. **Milo's Compiler Thread (`M5` effects + loop/memory/RC-reuse IR hooks)** exposes those non-scalar regions with an estimated **`>= 1%` whole-program runtime ceiling** per target program.
3. **Proven Pre-v5 Recipe Carried Directly Into v5:** Cranelift + real `perf` hardware cost alignment + 35%-weighted expert/alien ReST-EM + Verified DPO + Trace/QD search (all empirically validated on `v4`!).

---

## M5 Landing Tracker (Observed `2026-12-26` in `milo` `origin/main` at `3d098a1`)

| Milo Commit | What Landed | How It Directly Unlocks `isonet-jepa` A9 & v5 |
| :--- | :--- | :--- |
| **`073af35` + `100def4`** | **Full M5 Effects (`Writes`, `Panics`, `Reads`, `Args`, `Clock`, `Entropy`, `IoError`)** | Complete effect tracking across all I/O and trapping ops |
| **`24ea4cf` + `75dc635`** | **`Pure` type-level purity + IR `Effects` bitmask (`is_pure()`, `is_total()`)** | **Unlocks V5-6!** `1,261` functions already tagged `total_pure` (`effects: []`) in our first M5 harvest |
| **`9da59c7` + `5303101`** | **Specialization / Monomorphization (`specialize.rs`) + `Eq`/`Ord`/`Showable`** | Generic & higher-order functions lower to concrete IR functions |
| **`0012f17`, `40e26da`, `b2b1935`** | **Direct native tuple/ctor unpacking, in-place updates, direct cell fills** | **Eliminated Entry 11 `unpack`/`tuple_get` wall!** `chess_fast` jumped `56.8 → 37.3 ms` (`1.52×`), `>90%` pure JIT user code |
| **`9f302d4` + `a437258`** | **`milo dump pure-ir` + `milo dump costs` (native x86-64 `ns/call` + `machine_code` bytes)** | **Built-in v5 data & hardware-cost oracle!** Harvested `2,035` pure fns + `2,699` native `ns/call` timings in `4.0 s` |
| **`75dc635`** | **`milo dump passes` + `--without <pass,...>` toggleable passes** | Harvested `1,501` unique real compiler rewrite pairs + ran first `A9` pass-toggle sweep |
| **Still Pending for Full v5 Launch** | Porting `bzip2`/`sqlite`/`inflate`/`json`/`chess_clear` benchmarks to M5 `{P: Panics}` + per-function inline/unbox policy hook | Needed to harvest all 6 large corpus benchmarks post-unboxing and verify the `>= 1%` whole-program ceiling |

---

## Parked Pre-v5 / v5-Bridge Engineering Backlog *(Preserved Across Sessions)*

1. **Flamegraph & `perf` Bottleneck Profiler (`tools/profile_milo.py`) — DONE (`94b48ab`)!** Installed `perf-7.4-1` (`perf_event_paranoid = 1`) and profiled all 6 native Milo binaries (`RESEARCH_LOG.md` Entry 11), proving `33%–73%` of CPU is `unpack`/`tuple_get`/RC and `inflate_fast` has `2.93%` branch misses (`25.8M` misses).
2. **A9: Learned Compiler Profitability Head (MLGO-Style Inlining / Unboxing)** — Reuse frozen `jepa_v4.pt` embeddings + tiny MLP trained on interleaved A/B native timing deltas (`tools/profile_milo.py --ab-a/--ab-b`) to fix Milo's `-12%` `fast chess` inlining regression while keeping `+2%` `clear chess` wins (**CAN LAND BEFORE FULL M5** once Milo exposes per-function inline/unbox flags!).
3. **V5-4 Foundation: Z3 Concrete Counterexample Extraction (`verifier/src/smt.rs` + `model/verifier_client.py`) — BUILT (`54c3e8a`)!** Emits `__orig_trapped`, `__cand_trapped`, `__orig_val`, `__cand_val` and extracts signed 64-bit counterexample `args` on `sat` with zero `unsat` overhead. Next: build `CounterexampleEncoder` + Neural CEGIS repair loop (**CAN LAND BEFORE M5**).
4. **V5-1 & V5-2 Verifier Prototype (`QF_ABV` Arrays + Loop Bisimulation/Induction + Guarded Preconditions)** — Prototype `Load`/`Store`/bounds-check SMT-LIB2 `QF_ABV` emission, loop-invariant induction checks, and `P(inputs) => equiv` guarded proofs in `verifier/` (**CAN LAND BEFORE M5** so memory/loop Alien Identity mining starts on Day 1 of full M5!).
5. **Fast Compiler-Grade Inference (`torch.compile` / FP16 / ONNX Runtime + Module Batching)** — Cut `--superopt` compile-time latency 5×–10× (**CAN LAND BEFORE M5**).
6. **Paper Draft Preparation** — Complete 11-entry reproducible ablation + real x86-64 hardware `perf` trail already logged in `docs/RESEARCH_LOG.md` (**CAN START ANYTIME**).

---

## Master Execution Timeline: Before M5 → During/After M5 → Full v5 Training → Post-v5

### Phase 0 — Right Now (**BEFORE Full M5 Finishes** · `$0` Local GPU/CPU) — **COMPLETE!**
Things that have **zero dependency** on M5's remaining memory/loop IR hooks and either deliver native speedups immediately or de-risk v5:
- **0.1 (`A9`) Learned Inlining & Unboxing Profitability Head — BUILT (`model/profitability_a9.py`):** Self-tested on 600 real Milo functions (`87.5%` inline / `96.7%` unbox acc, `0.0015 ms/fn`), ready to train on real `perf` A/B JSONL (`tools/profile_milo.py`) the instant Milo exposes per-function inline/unbox flags.
- **0.2 (`V5-1`/`V5-2` Verifier Engine) — DONE (`verifier/src/v5_smt.rs` + `v5_smt_tests.rs`):** 3/3 real-Z3 tests passing (`0.14 s`): `QF_ABV` store-to-load forwarding & dead-store extensional equality, guarded `InBounds`/`NoAlias` hoisting, and unbounded loop strength-reduction bisimulation (`Base` + `Step` + `Exit`).
- **0.3 (`V5-4` Neural CEGIS Repair Prototype) — DONE (`model/cegis.py`):** Evaluated on 58 hot Milo regions (`6` regions w/ `39` Z3-`sat` near-misses: `1` trap, `38` value); zero-shot latent repulsion recovered `0/6`, proving `V5-4` needs a trained `CounterexampleEncoder` in v5.
- **0.4 Fast Inference Pipeline — DONE (`model/fast_infer.py`):** Batched FP16 (`B=32`) hits **`7.06×` speedup** (`11.17 → 1.58 ms/region`) with **`0.999998` min cosine parity** across 128 real Milo regions.
- **0.5 Sound-by-Construction Tactic Schedule & Memory-Annotation Checker — DONE (`core-lang/src/tactics.rs` + `tactics_tests.rs`):** JSON-serializable `V5Tactic` enum + deterministic $O(N)$ `verify_memory_plan` checker (3/3 tests passing: accepts borrow/reuse/arena plans; rejects UAF, double-free, leaks, and escaping arena pointers).

### Phase 1 — **M5 + Milo Unboxing/RC Landing Gate** — **COMPLETE (`Entry 14`)!**
- **1.1 Full M5 Effects & Pure-Call Lifting (`V5-6`) — DONE:** `milo dump costs` + `tools/harvest_milo_m5.py` ingested `2,029` `total_pure` fns + `15,003` pure sub-pieces across all `34/34` M5 files (`2eb8c25`, `0` errors).
- **1.2 Native Hardware Cost & Pass-Trace Harvesting — DONE (`data/milo_m5_corpus/`):** Harvested **`19,169` pure fns/sub-pieces (`9,713` unique)**, **`17,893` with x86-64 `machine_code_bytes`**, **`9,556` native x86-64 `ns/call` timings**, and **`5,447` unique compiler pass-rewrite pairs** in `42.63 s`.
- **1.3 Post-Unboxing `perf` Re-Profile Across ALL 6 Native Binaries — DONE:** `bzip2` `4.97×` (`3,754→755 ms`), `sqlite` `3.27×` (`2,115→647 ms`), `chess_clear` `2.75×` (`1,047→380 ms`), `chess_fast` `1.52×` (`56.8→37.3 ms`), `inflate_fast` `1.37×` (`560→408 ms`, `4.32%` branch misses!), `json_fast` `1.11×` (`244→220 ms`). Compiled JIT user code now dominates **`65%–90%+`** of every benchmark!
- **1.4 Hard Launch Gate Check — PASSED!** Real hot targets (`90–399 KB` loops/decision trees, `21.3M` branch-miss `inflate` loop, `530–757 ns` memory loops, and remaining `11%–27%` `value::free` RC overhead) clearly exceed the `>= 1%` whole-program ceiling. **Cleared to begin Phase 2 (Full v5 Architecture & Modal Training)!**

### Phase 2 — **Full v5 Training Run on Modal (`L40S` / `A100`, Est. ~$8–$15 of Free Tier — Pre-Modal Verification PASSED `Entry 15`, Ready to Launch!)**
> **Pre-Modal Local Verification Gate (`model/verify_v5_local.py`, `Entry 15`):** Verified locally on RTX 3050 (`$0`) before touching Modal: `HardwareCostHeadV5` hits **`92.8%` x86 bytes** & **`88.7%` native x86 `ns/call`** pairwise acc on unseen M5 fns; `LoopFormer` Elastic-Depth hits **`0.987` `T=6→12` extrapolation cosine**; `TacticPolicyHead` hits **`80.1%`** on unseen M5 pass pairs; trained `CegisRepairHead` jumps **`+0.151` cosine** (`0.702→0.853`) and **`12.0%` end-to-end Z3 recovery** vs `0%` zero-shot; **`4,000`** v5 Alien Identities mined (`data/alien_identities_v5.jsonl`); ephemeral runner ready at `modal_train_v5.py`.

Combines **every** empirically proven v4 lesson (Entries 01–15) + the widened v5 IR/verifier:
1. **v5 IR & Vocabulary (`256` tokens):** Milo-Core v4 scalar/SIMD ops + `QF_ABV` memory (`Load`/`Store`/`Alloc`/`Len`) + loop-step / unrolled SIMD (`LoopStep`, `I64X2`/`I64X4`) + M5 pure UF calls + **Proof-Carrying Tactic / Memory Annotations** (`Borrow`, `Own`, `Reuse`, `Arena`, `Unbox`, `GuardUnique`).
2. **v5 Dataset (`3M–4M` Rows, Strict `behavior_hash` Zero-Leakage Splits):**
   - Synthetic v5 memory/loop/SIMD/scalar programs with 64-bit Z3 `QF_ABV` + induction proofs.
   - Real harvested M5 + specialized Milo functions (`programs_v5.json`) weighted by `perf` flamegraph CPU% and `branch-misses`.
   - **Rust Enumerative Alien Identity Miner v5 (`A7` scaled up):** Mine `10,000+` novel scalar, SIMD, loop-step, and memory-forwarding identities that `egg` misses.
   - Curated human-expert creative rewrites (branchless, bit-hacks, loop fusion, bounds-check elimination, arena/borrow plans) + verified self-play ledger.
3. **v5 Backbone Architecture (`30M–60M` Params):**
   - **Dynamic Looped AST-JEPA (`T ~ U(4, 12)` + Elastic-Depth Shortcut Consistency + Auto-Halting)** with H-JEPA hierarchical subtree/block patches (scales to 500–4,000 token functions).
   - **First-Class `ParamRangeEncoder` (`V5-3`):** Encodes `proven_ranges`, M5 effect flags (`!Panics`, `!Writes`), and `perf` branch-miss hints directly into backbone & decoder.
   - **AC-JEPA `TraceSignatureEncoder` (`A5`)** + **`CounterexampleEncoder` (`V5-4`)** for multi-step Neural CEGIS repair.
   - **Multi-Axis Hardware CostHead (`V5-5`):** Predicts `[clif_cycles, hw_perf_cycles, unpack_rc_ops, branch_misses, native_bytes]` from Epoch 1 (zero `inet` proxy distortion!).
   - **Dual Heads:** (a) Typed-hole `DiscreteASTFlow` + KV-cached `ASTDecoder` for verified IR rewrites; (b) **Proof-Carrying Tactic / Memory Policy Head** outputting sound compiler pass schedules, borrow/arena annotations, and guarded optimizations.
4. **v5 Post-Training Recipe *(Directly Proven in Entries 07–09)*:**
   - **Stage 1 (Pretrain):** Backbone JEPA + H-JEPA + Trace/Range encoders + Multi-Axis Hardware CostHead + Flow/Energy heads on full `3M–4M` corpus.
   - **Stage 2 (Stratified 35% Creative ReST-EM):** Upweight curated expert rewrites + `10K` Rust Alien Identities + verified self-play wins to 35% of every batch (`KL <= 0.15`).
   - **Stage 3 (Hardware-Grounded Verified DPO — NO naive GRPO!):** Train on exact verified pairs `(y_hw_faster ≻ orig / Cranelift no-op / Z3 hard-neg)` with controlled KL (`~0.3`), plus CEGIS repair rollouts.
5. **v5 Inference & Verification:**
   - 100% Zero-Miscompilation: Z3 `QF_ABV` `--trap-overflow` / loop induction / guarded `P => equiv` for IR rewrites; Milo deterministic type/ownership/region checkers for unboxing, borrow/reuse, and arena promotion.
   - Quality-Diversity stepping-stone search (`A6`) + Trace seeds (`A5`) + 2-round CEGIS repair (`V5-4`), triggered only on top `perf`-hot functions.

### Phase 3 — **Post-v5 Frontier (Full Dynamic → Manual Memory & Unison-Style Codebase)**
- **Continuous Verified Self-Play Flywheel:** Auto-ingest every verified hardware win from real Milo builds (content-addressed proof cache, permanent zero-cost reuse).
- **Full Dynamic RC → Static/Manual Memory Lowering:** End-to-end AST-JEPA borrow inference + arena promotion + guarded in-place mutation verified by Milo's region/ownership checker (`experiments/memory`), targeting **2×–5× real native wall-clock speedups** on `bzip2`, `sqlite`, `chess_clear`, and `inflate_fast`.
- **Research Paper Submission (PLDI / OOPSLA / ASPLOS / NeurIPS):** Publish full ablation suite + real native x86-64 hardware validation.

---

## Part B — What **MUST** Live in **v5** *(Architecture / IR / Verifier / Pretraining Leap)*

These changes alter the IR vocabulary, encoder inputs, verifier SMT logic, or backbone weights — so they belong cleanly in the **big v5 training run** (combining every validated lesson from Part A!):

| # | v5 Architectural Leap | Why It Cannot Be Done on v4 | Expected Real Native Impact |
| :--- | :--- | :--- | :--- |
| **V5-1** | **Symbolic Memory & Stateful IR (`QF_ABV` Z3 Arrays)** | v4 IR has no `Load`/`Store`/`Array` ops and `verifier` only emits `QF_UFBV` (no array theory) | Unlocks formal verification & superoptimization of stateful hot loops (`bzip2`, `SQLite`, `JSON`, `inflate`: load coalescing, store-to-load forwarding, dead-store & bounds-check elimination) |
| **V5-2** | **Loop-Step & 2×/4× Unrolled SIMD IR + Z3 Induction** | v4 only models single non-looping expressions; cannot optimize across iterations or collapse recursive bit-loops (`word.and_from`) | Direct 2×–10× native speedups on hot loops + auto-SIMD `I64X2` vectorization (which Cranelift lacks!) |
| **V5-3** | **First-Class `ParamRangeEncoder` (Range-Conditioned Backbone + Decoder)** | v4's encoder & decoder are blind to `proven_ranges` (`param_bounds` only reaches Z3 at verify time) | Model actively uses `x < 2^20`, `0 <= i < len`, `divisor != 0` to eliminate `% 2^32`, overflow checks, and bounds checks |
| **V5-4** | **Neural CEGIS (`CounterexampleEncoder` Repair Loop)** | v4 throws away Z3 `sat` counterexamples instead of feeding `(x_ce, orig(x_ce), cand(x_ce))` back into the decoder | Turns 1-shot guessing into multi-step mathematical repair of near-miss genius rewrites |
| **V5-5** | **True Full-Pipeline Cost Target (`[clif_cycles, rc_alloc_reuse, branches, native_bytes]`) from Pretraining Day 1** | v4 pretrained on `inet-runtime` steps (12× proxy inflation); Phase 1 only adapted the heads | Entire JEPA manifold, `DiscreteASTFlow`, `ASTDecoder`, and `CostHead` aligned to true Cranelift + Milo RC/reuse cost from epoch 1 |
| **V5-6** | **M5 Effect-Pure Call Lifting (`TotalPure` / `ReadOnly` UF Nodes)** | Pre-M5, Milo had to exclude calls from regions; v5 can lift M5-proven pure calls as sound `QF_UFBV` uninterpreted functions | Exposes much wider multi-statement regions across real Milo codebases |
| **V5-7** | **Multi-Step Chain-of-Rewrites + Larger Looped Backbone (`30M–60M` params, `T=4..16` dynamic loops)** | v4 (`8M` backbone) only jumps 1 hop (`orig → opt`); v5 trains on non-monotonic stepping-stone trajectories + stratified 20% expert/alien-identity/self-play curriculum | Deep multi-hop algebraic, bit-hack, memory, and SIMD reasoning beyond both `egg` and LLVM `-O2` |
