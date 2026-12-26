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

## M5 Landing Tracker (Observed `2026-12-26` in `milo` `origin/main` / `compiler-performance`)

| Milo Commit | What Landed | How It Directly Unlocks `isonet-jepa` A9 & v5 |
| :--- | :--- | :--- |
| **`073af35`** | **Effects (`Writes`, `Panics`) & root capability (M5)** — `println` requires `Writes $out`, `panic`/`!!` require `Panics`, inferred functions propagate effects | **Directly unlocks V5-6!** Any function without `Writes`/`Panics` (or IO/State) is now compiler-proven total & pure: safe to lift as `QF_UFBV` uninterpreted functions and safe to reorder/eliminate without panic barriers |
| **`9da59c7`** | **Specialization / Monomorphization (`crates/milo-opt/src/specialize.rs`)** — specializes polymorphic functions & higher-order lambdas (`larger`, `map xs (\x => ...)`) into direct concrete IR | **Massive v5 & A9 boost!** Previously hidden generic/higher-order loops & `Eq`/`Ord` calls now lower to concrete specialized IR functions we can extract, optimize, and score for **A9** inlining/unboxing |
| **`5303101`** | **`Eq`, `Ord`, `Showable` instances (M5)** | Standardized comparison/equality dispatch that monomorphizes cleanly under `9da59c7` |
| **Still Pending in M5** | Stateful memory/array effects + loop-step / RC-reuse IR hooks | Needed before launching v5 pretraining so v5 covers the `~97%` non-scalar runtime |

---

## Parked Pre-v5 / v5-Bridge Engineering Backlog *(Preserved Across Sessions)*

1. **Flamegraph & `perf` Bottleneck Profiler (`tools/profile_milo.py` — Built!)** — Needs `sudo pacman -S perf && sudo sysctl -w kernel.perf_event_paranoid=1` on host to capture `cycles:pp`, `branch-misses`, and folded stacks on compiled Milo binaries (`Chess`, `SQLite`, `bzip2`, `JSON`, `inflate`) for exact "where the 97% goes" breakdown.
2. **A9: Learned Compiler Profitability Head (MLGO-Style Inlining / Unboxing)** — Reuse frozen `jepa_v4.pt` embeddings + tiny MLP trained on interleaved A/B native timing deltas (`tools/profile_milo.py --ab-a/--ab-b`) to fix Milo's `-12%` `fast chess` inlining regression while keeping `+2%` `clear chess` wins (multi-percent native gain possible *before* v5!).
3. **V5-4 Foundation: Z3 Concrete Counterexample Extraction (`verifier/src/smt.rs` + `model/verifier_client.py` — Built!)** — Now emits `__orig_trapped`, `__cand_trapped`, `__orig_val`, `__cand_val` and extracts signed 64-bit counterexample `args` on `sat` with zero `unsat` overhead. Next step: build `CounterexampleEncoder` + Neural CEGIS repair loop to turn ~98% Z3 near-misses into valid proofs.
4. **V5-1 & V5-2 Verifier Prototype (`QF_ABV` Arrays + Loop Induction)** — Prototype `Load`/`Store`/bounds-check SMT-LIB2 `QF_ABV` emission and loop-step induction in `verifier/` so we can start mining memory/loop Alien Identities on day 1 of full M5.
5. **Fast Compiler-Grade Inference (`torch.compile` / FP16 / ONNX Runtime + Module Batching)** — Cut `--superopt` compile-time latency 5×–10× so it runs fast as a native compiler flag.
6. **Paper Draft Preparation** — Complete 10-entry reproducible ablation trail already logged in `docs/RESEARCH_LOG.md` (including Cranelift `19–0` sweep, naive GRPO `KL=1.11` negative ablation, 35% Creative ReST-EM, Rust Alien Miner, Verified DPO `3.80× egg`, `864/864` soundness, and honest Amdahl's Law hardware saturation).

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
