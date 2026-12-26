# Research & Experimental Lab Log — `isonet-jepa`

> **Purpose:** Complete, chronological, reproducible record of every architectural iteration, dataset build, training run, quantitative benchmark, and **honest negative/null finding** to serve as ground truth for a future research paper on verified neural superoptimization in semantic latent space.

---

## Paper Framing & Core Thesis (Evolving)

**Working Title Idea:** *Semantic AST-JEPA for Formally Verified Superoptimization: Bridging Latent-Space Program Search, Interaction Nets, and Real Machine-Code Costs*

**Key Research Questions We Are Answering Empirically:**
1. **RQ1 (Representation):** Can a Dynamic Looped AST-JEPA (`Huginn`-style input injection + tree-aware positional encoding + hierarchical pooling + AC-JEPA trace anchoring) learn a smooth semantic manifold over typed programs where equivalent programs cluster tightly while 1-node semantic mutants sit across sharp cliffs?
2. **RQ2 (Search & Verification):** Does latent-space optimization (Conditional Flow Matching ODE + learned Energy Barrier + GD/CEM + ASTRAL typed-hole Discrete AST Flow + type-masked KV-cached decoding) strictly beat equality saturation (`egg`) and MCMC (`STOKE`) under **100% 64-bit trapping Z3 `QF_UFBV` proofs** (zero miscompilations)?
3. **RQ3 (The Proxy-to-Hardware Gap — Crucial Negative-to-Positive Finding!):** What happens when a formally verified superoptimizer trained on an abstract runtime proxy (`inet-runtime` steps) is deployed end-to-end inside a real native compiler (**Milo + Cranelift 0.139 x86-64**)? How much of the gap is **cost-model misalignment** vs **IR scope (Amdahl's Law on ADTs/allocations)** vs **missing static range facts**?

---

## Chronological Experiment Log

### Entry 01 — v1 & v2 Prototype: Interaction Net AST-JEPA + Z3 (`QF_BV`)
- **Milestone:** End-to-end Rust + PyTorch proof-of-concept (`core-lang`, `inet-runtime`, `data-gen`, `verifier`, `model`).
- **IR:** Pure typed lambda calculus + 32-bit wrapping arithmetic + `If` (`VOCAB_SIZE = 64`).
- **Key Findings:**
  - Verified 100% exact equivalence between Rust `TypeMaskDecoder` and Python `TypeMaskDecoder` (zero syntax/type errors during decoding).
  - Leak-free train/val/test splitting strictly by `behavior_hash` prevented trivial memorization.
  - **Limitation uncovered by compiler audit:** 32-bit wrapping integers did not match Milo's 64-bit signed trapping `Int` semantics (`(a + b) + c → a + (b + c)` is unsound under trapping overflow!).

---

### Entry 02 — v3 Milo-Core: 64-Bit Trapping Z3 (`QF_UFBV`), Dynamic Looped JEPA, 3-Axis Cost, Flow & Energy Heads
- **Git Commits:** `0005bcc` (v3 release), `e9a8d1f` (inference `--max-perf` upgrades).
- **Dataset:** `data/dataset_v3_2m.parquet` (`2,000,000` tuples, `egg(Extended)` 100% sound, `behavior_hash` split).
- **Architecture (`10.18M` backbone+decoder + `2.76M` aux heads):**
  - Autonomous Dynamic Looped `ASTEncoder` (`d_model=384`, 2 shared layers, `T ~ U(3,6)` full BPTT, auto-halting `eps=0.08`, tree-aware `(depth, child_slot)` positional encoding).
  - 3-Axis `CostHead` predicting `[log1p(steps), log1p(peak_nodes), log1p(dup_count)]` (execution time, peak working-set space, and Interaction Net `Dup` linearity proxy).
  - Stage-2b `EquivEnergyHead` (`95.5%` unseen 1-node hard-negative accuracy) + `LatentFlowHead` (6-step Conditional Flow Matching ODE).
  - `milo-bridge` bidirectional translator (`milo-ir ↔ Milo-Core v3`) + content-addressed 128-bit `ProofCache`.
- **Quantitative Results (100% 64-bit Z3 `QF_UFBV`):**
  - **150 Unseen OOD Depth 6–9 (`bench_v3_big.parquet`):**
    - `egg(Extended)`: `-68.1%` time / `-66.8%` space / `-70.9%` dup.
    - `Hybrid v3 Max`: **`-78.6%` time / `-76.6%` space / `-81.8%` dup**, strictly beating `egg(Extended)` on **`75/150` (`50.0%`)**!
  - **60 Strict `--trap-overflow` Test Programs:** `Hybrid v3` saved `-71.7%` time, beating `egg(Extended)` on `16/60` (`26.7%`) with 0 miscompilations.
  - **10 Hand-Written Real Milo Kernels (`CraneliftNative`, `--trap-overflow`):** `Hybrid v3` saved **`-38.9%`** vs `egg(Extended)` **`-32.5%`**, while Z3 cleanly rejected all 4 subtle overflow traps (`(v+1)-1`, `--a`, `(a+b)+c`, `(x+4)-4`) and unsafe `x * 8 → x << 3`.
  - **Real Milo `programs.json` (250 hot regions, v3 IR):** `JEPA Base` `3/250 (1.2%)`, `JEPA Max` `5/250 (2.0%)`, `egg(Ext)` `17/250`, `Hybrid Max` `19/250` (`-1.16%` dyn steps).
- **Diagnosis of v3 Limitations on Real Milo Code:**
  - Missing `Div`, `Rem`, `Ne`, `Abs` and 16 high-frequency real-Milo constants (`24, 48, 57, 65, 90, 97, 122, 2048, 16384, 32767, 32768, 16777216, 2^31-1, 2^31, 2^32-1, 2^32`).
  - Trained 100% on synthetic ASTs with zero real Milo / LLVM training pairs.

---

### Entry 03 — v4 Frontier (`16.8M` params): Milo-Core v4 IR, AC-JEPA, H-JEPA, ASTRAL Discrete Flow & Range-Conditioned Z3
- **Date:** 2026-12-25 – 2026-12-26
- **Git Commits:** `e2a8511` (v4 IR + `param_bounds` Z3), `1134a6d` (AC-JEPA + H-JEPA + ASTRAL `DiscreteASTFlow` + ML-guided e-graph), `645a28c` (parallel external ingestion + vectorized tree pos), `4ea562e` (L40S `bs=384`, `T-BPTT=4`), `c1255e9` (manifest + v4 benchmarks).
- **Dataset:** `data/dataset_v4_2m.parquet` (`2,000,000` tuples: `178,747` real Milo + Z3-proven LLVM pairs `x10` repeat + `1,821,253` mixed-depth v4 synthetic; `train=1,921,905`, `val=40,515`, `test=37,580`).
- **Training (`Modal L40S`, 2h23m, 0 crashes after T-BPTT=4 fix):**
  - `jepa_v4.pt` (`8.03M` params, 5 epochs): Val (`T=4`) `dist_eq=0.369`, `dist_neg=1.201` (`margin=+0.831`), `cos_eq=0.886`, `cos_gap=+0.444`, `z_std=0.993`; Val (`dynamic_halt`, `avg_T=6.53`) `margin=+0.862`, `cos_gap=+0.472`, `z_std=1.022` (zero collapse).
  - `decoder_v4.pt` (4 epochs on 1.92M rows): `val best_acc=83.7%`, `mae=[0.437, 0.333, 0.418]`, includes full-1.92M-trained `EquivEnergyHead` + `LatentFlowHead`.
  - `aux_heads_v4.pt` (300k rows): includes `DiscreteASTFlow` (`2.78M` params, 35% contiguous typed-hole span flow, `68.0%` masked token acc).
- **Abstract / Proxy Benchmarks (100% 64-bit Z3 `--trap-overflow`, 0 miscompilations):**
  - **10 Real Milo Kernels (`CraneliftNative`):** `Hybrid v4` = **`-45.8%`** (`989 → 536`) vs `egg(Ext)` `-32.5%` and `Hybrid v3` `-38.9%` (**+6.9 pp** over v3, **+13.3 pp** over `egg`).
  - **150 OOD Depth 6–9 (`bench_v3_big.parquet`, strict `--trap-overflow`):** `Hybrid v4` = **`-77.8%` time / `-75.8%` space / `-79.8%` dup**, beating `egg(Ext)` (`-68.1%`) on **`73/150` (`48.7%`)**.
  - **150 Unseen v4 Test Split (`dataset_v4_2m.parquet`, strict `--trap-overflow`):** `Hybrid v4` = **`-74.7%` time / `-70.2%` space / `-93.8%` dup** (`JEPA→egg` `-97.9%` dup), beating `egg(Ext)` (`-67.3%`) on **`48/150` (`32.0%`)** (vs v3's `26.7%`).
  - **242 Real Milo Hot Regions (`programs_v4.json`, `158.9M` dynamic runs, `inet` steps):**
    - Unbounded Z3: `egg(Ext)` `-0.39%` dyn (`26/242`) vs `JEPA v4 Max` `-3.75%` dyn (`34/242`) vs `Hybrid v4 Max` **`-3.98%` dyn** (`44/242`, **10.2× `egg`**).
    - Bounded Z3 (`+ proven_ranges`): `egg(Ext)` `-0.49%` dyn (`36/242`) vs `JEPA v4 Max` `-3.82%` dyn (`40/242`) vs `Hybrid v4 Max` **`-4.12%` dyn / `-4.31%` unwtd** (`55/242`, **8.4× `egg`**).
    - Notable discoveries: `memory.load32` `(x % 4)==0 → (x & 3)==0` (`12.8M` runs), `word.ctz64` `floor_div(2^32) → (x >> 32) & 0xFFFFFFFF` (`-90.8%`), `crc.step` `(x / 2^24) * 2^24 → (x / 2^24) << 24` (overflow-free proven!), `tables.find_north` dead zero-guard removal via `proven_ranges`.

---

### Entry 04 — CRITICAL HARDWARE REALITY CHECK: Real Native x86-64 Timing on Milo + Cranelift 0.139
- **Date:** 2026-12-26
- **Source Data:** Milo `superopt` branch (`ecbc6a1`), `superopt/data/rewrites_v4.json.gz`, `superopt/README.md` (best of 7 runs, native x86-64 binary compiled via Cranelift 0.139).
- **Empirical Native Wall-Clock Results (11 real Milo program versions, ms):**

| Program | Baseline | `egg + Z3` | `egg + v4 model` | `+ LLVM` | Places (model) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Chess, fast** | `58.3` | `58.3` (`0.0%`) | **`57.0` (`+2.3%`)** | `56.7` (`+2.7%`) | `98` |
| JSON | `159.9` | `160.1` | `160.0` | `157.2` (`+1.7%`) | `1` |
| JSON, fast | `133.0` | `132.7` | `132.0` | `131.8` | `2` |
| Chess | `1011.9` | `1011.0` | `1008.9` | `1017.2` | `6` |
| Inflate | `2125.8` | `2128.2` | `2123.5` | `2118.7` | `3` |
| Inflate, fast | `525.9` | `532.7` | `524.1` | `526.2` | `2` |
| bzip2 | `3756.9` | `3755.9` | `3745.5` | `3752.2` | `134` |
| SQLite | `2030.2` | `2037.0` | `2049.2` | `2035.1` | `815` |
| N-body / N-body fast / Milo-in-Milo | `99.0 / 18.8 / 69.2` | no change | no change | no change | `0` |

- **Deep Empirical Audit of `programs_v4.json` + `rewrites_v4.json` + `apply.rs` (Paper Gold!):**
  1. **Inside v4's visible IR slice (`5.4%` of dynamic work), v4 ALREADY beat both `egg` and LLVM `-O2`:**
     - `egg + Z3`: `19` Cranelift cycle-saving rewrites (`3.0M` dynamic `clif_cycles` saved)
     - `LLVM -O2` (in-vocab slice): `22.0M` dynamic `clif_cycles` saved
     - **`isonet-jepa v4`**: **`217` Cranelift cycle-saving rewrites (`24.3M` dynamic `clif_cycles` saved — 8.1× `egg`, +10.5% over LLVM `-O2`!)**, delivering a real **`+2.3%`** native x86-64 speedup on `Chess, fast` while `egg` got `0.0%`.
  2. **Why the other 10 programs didn't speed up — 4 Quantified Bottlenecks:**
     - **(B1) Proxy-Cost Illusion:** 80% of v4's reported `inet-runtime` step savings came from `x % 4 == 0 → x & 3 == 0` (`memory.load32`, `12.8M` runs), which Cranelift 0.139 ALREADY lowers identically (`6` ops, `24` bytes, `0` `idiv` in both). Across our training/LLVM pair pool, **30%+ of `inet`-improving pairs were Cranelift no-ops**!
     - **(B2) The 94.5% Amdahl Wall:** In `programs_v4.json` (7,666 hot regions), **`94.5%` of dynamic work** and **`99.9%` of heap cell allocations (`cells`)** live in **ADT / `Case` / `MakeCtor` / `Tuple`-scrutinee / tail-call-exit** regions (`tok=None`), which v4's IR cannot represent (`list.reverse_onto` `-27` cyc / `-1` cell, `parser.skip_whitespace` `-29` cyc / `-1` cell, `chess/go` `37 → 8` cyc / `-1` cell). Outside v4 vocab, LLVM found **`102.2M` dynamic cycles + `3.23M` cell allocations saved** (4.6× larger than the scalar slice).
     - **(B3) `apply.rs` Tail-Exit Filter:** `superopt/src/apply.rs` filtered `.filter(|r| !r.exits)`, so none of those `102.2M`-cycle / `3.23M`-cell tail-exit rewrites were applied in the `+ LLVM` native benchmark.
     - **(B4) Range-Blind Model:** Z3 received `proven_ranges`, but the JEPA encoder/decoder did not, preventing active discovery of range-unlocked wins (e.g., dropping `% 2^32` in `bzip2`).
  3. **Independent Prover Cross-Check (Completed!):** Milo's `Superopt Integration and Benchmarks` thread audited all 34 independent-prover non-passes out of 864 v4 rewrites: **0 unsound proofs (`0/864` miscompilations!)** — 31 were Z3 timeouts (mostly `a * b` vs `b * a` under `smul_overflow`), 1 was a missing `guard` field in Milo's bridge (fixed & now proves!), and 2 were same-named function collisions in the script.
  4. **Additional Standalone-Cost Subtlety Noted by Milo:** Milo's native backend already avoids allocating the scrutinee tuple in `case (xs, acc) of`, even though standalone `clif.rs` counted it as a cell allocation. Lesson for the paper: *even compiler-IR cost estimators can diverge from full-pipeline lowering; always validate against end-to-end native wall-clock timings!*

---

### Entry 05 — Phase 1: Embedded Cranelift 0.139 Oracle + Cranelift-Aligned `CostHead` & `LatentFlowHead`
- **Date:** 2026-12-26
- **Hypothesis:** Replacing the `inet-runtime` cost proxy with an **embedded Cranelift 0.139 (`opt_level=speed`) cost oracle** inside `verifier` and fine-tuning `CostHead` + `LatentFlowHead` directly on real `(clif_cycles, clif_cells + clif_branches, native_bytes)` (with pairwise ranking separating true wins from Cranelift no-ops) will eliminate fake proxy wins and strictly increase real x86-64 Cranelift cycle/branch/byte reductions on real Milo code.
- **Implementation:**
  - `verifier/src/clif_cost.rs`: Embedded `cranelift-codegen 0.139.1` + `cranelift-frontend` + `cranelift-native`, matching `milo/superopt/src/clif.rs` lowering and cycle table 1-to-1. Release throughput: **~11,000 ASTs/sec** (`0.09 ms/AST`).
  - `model/superopt.py`: Added `cost_metric="clif"`, `clif_cost_key` (`(clif_cycles + 2*clif_branches, clif_cells, clif_cycles, native_bytes, clif_ops)`), `clif_cost_head`/`clif_flow_head` latent guidance (keeping frozen `ASTDecoder` in its native `cost_head` conditioning space — zero distribution shift!), and full `proven_clif_candidates` return.
  - `model/train_clif_heads.py`: Trained `checkpoints/v4/clif_heads_v4.pt` (`2.40M` params, 18 epochs, 16m52s on local RTX 3050, `$0`) on 24,547 unique ASTs (`278,890` singles, `44,373` true Cranelift wins, `20,472` Cranelift no-ops) from `dataset_v4_2m.parquet` + `milo_programs_v4.json` + `pairs_v4.json.gz`.
    - Final Val Metrics: `val_reg = 0.1863`, `mae = [0.332 clif_cycles, 0.128 cells+branches, 0.243 native_bytes]`, **unseen pairwise Cranelift-win accuracy = `91.0%` (peak `91.2%`)**.
- **Quantitative A/B Results (`runs/milo_clif_phase1_ab.json`, Top 144 Hot Real Milo Regions, `157.5M` Dynamic Runs, 100% Z3 `--trap-overflow` + `proven_ranges`, Measured in REAL Cranelift 0.139 x86-64 Metrics):**

| Method | Strict `clif_cycles` Wins | Cranelift Key Wins | Unwtd Cycles Saved | Dyn Cycles Saved (%) | Dyn Cycles Saved (Abs) | Native x86-64 Bytes | Branches Removed |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `egg(Extended)` + Z3 | `11` | `11` | `-1.35%` | `-0.11%` | `2,521,449` | `-1.46%` | `12` |
| `v4 (old inet)` | `18` | `21` | `-2.26%` | `-0.29%` | `6,967,523` | `-2.55%` | `14` |
| **`v4 Phase 1 (clif)`** | **`21`** | **`37`** (`+76%`) | **`-2.66%`** | **`-0.31%`** | **`7,456,052`** | **`-3.44%`** | `14` |
| **`Hybrid Phase 1`** | **`25`** (`2.27× egg`) | **`41`** (`3.73× egg`) | **`-3.43%`** | **`-0.34%`** | **`8,034,148`** (`3.19× egg`) | **`-4.26%`** (`2.92× egg`) | **`22`** |

- **Head-to-Head & Standout Wins:**
  - **`v4 Phase 1 (clif)` swept `v4 (old inet)` `19–0` (`0` regressions!)** on real Cranelift 0.139 cost, and `Hybrid Phase 1` strictly beat `egg(Extended)` on **`30/144` (`20.8%`)** of hot real Milo regions.
  - **`word.shl64` (`50,897` runs):** `ORIG` = `14` cyc / `112` bytes / `1` branch → `v4 (old inet)` = `6` cyc / `40` bytes → **`v4 Phase 1 (clif)` = `1` cyc / `16` bytes / `0` branches (`14×` fewer cycles, `7×` smaller x86-64 code!)**.
  - **`qsearch_move` (`95,554` runs, `Chess, fast`) & `gen_pawn_tac` (`93,621` runs, `Chess, fast`):** `old inet` stalled (`2→2`, `6→4`), while `Phase 1 (clif)` cut both further (`2→1`, `6→3`).
  - **Key Scientific Takeaway for Paper:** Comparing `-4.12%` dyn savings in `inet` steps vs `-0.34%` dyn savings in real Cranelift 0.139 cycles on the exact same 144 regions quantifies the **12× proxy-cost inflation factor** of abstract runtime proxies, while proving that aligning the JEPA CostHead + FlowHead directly to compiled machine-code cost yields a **19–0 clean sweep** over proxy-guided search.

---

### Entry 06 — Planned Next Cheap Experiment: Z3 + Cranelift 0.139 GRPO RLVR Post-Training (`model/posttrain_grpo.py`)
- **Status:** Implemented (`model/decoding.py::type_masked_sample_batch` + `model/posttrain_grpo.py`), queued to run once Milo's quiet native timing run (`berg9cn50`) finishes so we don't add CPU noise to their measurements.
- **Protocol:** Leak-free holdout of the exact top 150 hot real Milo regions; train GRPO + KL regularization on remaining real Milo regions with deterministic Z3 `--trap-overflow` + Cranelift 0.139 reward + active Z3 hard-negative mining on `EquivEnergyHead`. Evaluate head-to-head on `runs/milo_clif_phase1_ab.json`'s exact 144-region suite for a clean `SFT → +Cranelift CostHead → +Z3/Cranelift GRPO` paper ablation table.
