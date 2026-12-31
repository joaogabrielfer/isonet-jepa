# 10-Agent DeepSeek Swarm Synthesis — Breaking Past +6% Speedup & Building Generalized Arbitrary-CLIF `CLIF-JEPA` (v5 Master Plan)

**Date:** 2026-12-28  
**Swarm:** 10 parallel read-only `DeepSeek V4.1 Flash (high)` researchers (~400 KB of code-audited, population-enumerated, contrary-evidence-checked primary research across all 7,227 Milo CLIF functions / 5.12M instructions / 29.60 MB generated x86-64 code + `milo-native`, `milo-opt`, `cranelift-codegen 0.139.0`, `ast-jepa`, and 2020–2026 compiler/ML literature).

---

## 1. The Single Most Important Discovery (Why We Hit a 4–6% Ceiling)

Across the entire 10-agent swarm, **four independent investigations converged on the exact same root truth**:

1. **Microarchitecture TMAM on our i5-12400F (Swarm #7):**
   - **Backend / Arithmetic Bound is ONLY `3.5%–10.9%`** of CPU cycles (`chess_fast` is **`3.5%` backend**!).
   - **Frontend Bound (I-cache / DSB uOp-cache / decode / code bloat / 1B alignment)** is **`24%–48%`** (`chess_fast` **`~48%`**, `inflate_fast` **`31%`**, `sqlite` **`30%`**, `bzip2` **`24%`**).
   - **Bad Speculation** is **`27%`** on `inflate_fast` and **`11%`** on `sqlite`.
   - **Runtime / Allocator / RC (`milo-runtime` + `libc`)** is **`30%–50%`** of total cycles (`sqlite` **50%**, `bzip2` **32%**, `inflate_fast` **30%**).
2. **Superoptimizer Literature Reality Check (Swarm #4):**
   - Souper, STOKE, Minotaur, and Cranelift's own `aegraph` ALL top out at **1–3% whole-program speedup** on scalar peepholes due to Amdahl's law + shared-use graphs + backend profitability.
   - Our CLIF v3/v4 passes (`+4–6%`, `-1.54 MiB` `sqlite`) already beat typical scalar superoptimizers — **the next `15%–40%` lives in Frontend/Code-Size/ABI/Cold-Splitting + RC/Runtime/Tagged-Value elimination + working ML pass/callsite planning.**

---

## 2. Four Critical Bugs Found Inside `ast-jepa` (Fix Immediately Before Modal v5)

| # | Bug / Finding | Source | Impact & Immediate Fix |
|---|---|---|---|
| **B1** | **3 reproduced soundness holes in `verifier/src/clif_smt.rs`** (false `unsat` reproduced on live release binary): (1) sub-word `store.i8` + `load.i64` treated as 64-bit word ops; (2) dropped non-`notrap` loads ignored; (3) `call` never clobbers `mem`. | Swarm #9 | **BLOCKING** for zero-miscompilation invariant. Fix byte-level memory / non-`notrap` / call memory-clobber semantics + add regression suite. Pair with **local-region slicing** (disproved `inflate_fast::go` block 5 in **29 ms** vs **5.78 s `Unknown`** — **200× speedup!**) + offline **VeriISLE/ITV rule certificates** (`<100 µs` check). |
| **B2** | **91.6% truncation + selector wiring bug in `clif_jepa.py` → `clif_superopt.py`:** `max_len=256` truncates **6,618 / 7,227 (91.6%)** functions (cutting off hottest loops like `bzip2::loop7`, `sqlite::loop`, `inflate::go`) and **poisons `rewrite_jepa`** (`z_orig == z_rewritten` whenever a rewrite happens past token 254). Also `score_clif_functions` omits `enable_pow2`/`enable_licm`, so they silently default to `True` even in `"skip"`, `max_passes` is ignored, v3/v4 action kinds are dropped, and `return_dual_depth`/elastic shortcut loss is never called. | Swarm #6, #10 | Fix `pass_config` wiring + action map immediately; strip/resolve the **4.55M alias lines (42% of nonblank CLIF lines!)** (-12.6% to -43% tokens immediately); upgrade to **Hierarchical Block→CFG `CLIF-G-JEPA`** (zero truncation!) + **Inverse Dynamics Model (IDM)** + VICReg/PolarReg anti-collapse. |
| **B3** | **`m5_advisor.py` `-O2` pass plans are ~99% inert:** `cost_head` was trained on original `z`, not action-edited `z_after`, causing distribution shift (`delta_log_ns < 0` ~89% of the time). Across all **9,672 functions**, `specialize`/`fuse`/`unbox` denials fired **0.00%**, and `inline_calls = true` fired **0.16%** (`22 / 13,580` edges). | Swarm #3 | Replace broken 3-way counterfactual AND gates with calibrated callsite-context features (caller+callee sizes, constant args, loop depth, single-use, SCC height) + **Google BC-Max / MLGO offline imitation & ranking**. |
| **B4** | **Profiling & noisy-host measurement bugs:** `tools/profile_milo.py` drops empty-stack JIT headers (hiding 87% of `chess_fast` JIT samples); 3-repeat raw cycle ranking in `clif_autotune.py` swings ±16% under host load. | Swarm #7 | Fix `profile_milo.py` JIT sample retention; use interleaved paired A/B (`>=15` rounds on quiet core) + `perf stat -M TopdownL1` + deterministic `llvm-mca -mcpu=alderlake` / `Facile` auxiliary pretraining rewards. |

---

## 3. High-ROI Compiler-Side Opportunities for Milo (Ranked — Pending User Approval Before Pinging Milo Thread)

Every item below was verified directly against `/home/joaogabriel/.t3/worktrees/milo/superopt/crates/milo-native` & `milo-opt` + all 7,227 compiled functions:

### Tier 0 — Massive Size + Frontend Wins (Low Risk, Localized Patches)
1. **Share `check_depth()` cold stub per function (`emit.rs:867-883`):** Currently emits **51,681 duplicate `too_deep` cold blocks** (~87% of all dead error blocks). Caching `deep: Option<Block>` per function (~10 lines, zero semantic risk) removes **`~0.9–1.4 MB` (`3–5%`)** of pure dead code! *(Swarm #5)*
2. **Direct-call helper trampolines (`colocated: true` + ≤43 stubs in `loader.rs`):** **`231,713 / 281,406` (82%)** of ALL call sites are runtime helpers emitted `colocated: false` (`movabs + call *reg` = 13B vs 5B `call rel32`). Switching to in-image trampolines saves **`~1.6 MB` (`~5.5%`) code size** AND turns indirect calls into direct calls! *(Swarm #1)*
3. **Pin `Runtime` pointer in `R15` (`enable_pinned_reg`) + Runtime-relative `StackEnd`/`Entries`:** Eliminates most of the **`202,044` `symbol_value` `movabs` loads (`2.02 MB / 6.8%` of code)**, including `53,766` hot-path `StackEnd` loads. *(Swarm #5)*
4. **Emit `/tmp/perf-<pid>.map` in `Native::start` (`loader.rs`) + 32B alignment for hot functions (`Code.alignment`) + hot/cold chunk ordering in `loader.rs`:** Unlocks real JIT symbol profiling (required for PGO / BOLT-equivalent layout!) and attacks the **24–48% Frontend Bound** directly (currently functions are 1-byte aligned in IR chunk order with 14% cold blocks interleaved!). *(Swarm #1, #5, #7)*
5. **Shrink `milo-runtime` release stub (`panic=abort`, fat LTO, `strip`, `--gc-sections`, `--icf=safe`):** Largest total binary-size win on small/medium programs (`chess`, `json`, `inflate`). *(Swarm #5)*

### Tier 1 — Huge Speed Wins (Attacking Register Spills, Cranelift Purity, and 30–50% Runtime/RC)
6. **`CallConv::PreserveAll` wrappers for cold `rejoin_call` slow paths (`arithmetic`/`compare`):** **`60,576` cold rejoin calls (`9.9%` of code)** average **`20.4` live SSA values across each call** (`93.1%` have `>4` live values!). Cranelift 0.139 supports `CallConv::PreserveAll` (`NO_CLOBBERS`). *(Empirical result on Milo `132e1e6`: landed strictly for Float-bearing functions where slow paths are rare — `1-nbody/fast` jumped `24 -> 16 ms` (`-33.3%`!); on integer-only functions it increased instructions up to `+2.6%`, so static live-value count overestimated integer gain and float-gating was essential.)*
7. **Set `readonly + notrap + can_move` (and `AliasRegion`s) on immutable loads (`emit.rs`):** Currently **0 of 346,197 loads** have `readonly`/`can_move`, so Cranelift's egraph GVN & LICM cannot optimize a single load! Safe immediate targets: `Address::Global`, `Address::Entries`, closure `fn_id`/`captures`, const/field/module metadata. *(Landed on Milo `18ad83b` alongside Tier 0 #1-#4 -> `-4%` to `-10%` across programs and `-4.14 MiB` on `sqlite`.)*
8. **~~Fix `TryFn` borrow inference & unboxed returns (`borrow.rs:88-95`, `unbox_ret.rs:89-92`)~~ [CORRECTION / RETRACTED]:** Swarm #8 misattributed the `loop` functions in `bzip2` and `sqlite` to `fuse.rs`/`Attempt`/`TryFn`. Direct inspection of `milo dump optimized-ir` shows **0 `attempt` / `TryFn` occurrences across all 12 benchmark programs** (those `loop` functions are ordinary loops from the C translation). On a synthetic fused-pipeline-only benchmark, the `TryFn` patch gave `-0.6%` instructions and `+4%` cycles and was rightfully not merged. *Lesson: always count actual IR occurrences in `milo dump optimized-ir` before sizing compiler-pass ROI.*
9. **Cheaper `Value::free` + remaining runtime items:** Cheaper `milo-vm` `free` landed on Milo `132e1e6` (`sqlite -12.3%`, `bzip2 -12.0%`, `inflate -8.5%`, `milo -8.0%` on top of `18ad83b`!). Remaining optional items: `Native::new` `LONG=5000` Fastalloc fallback, `Tuple4` unboxed returns, single-allocation closures.
10. **Harden `--clif-rewrites` import/signature check (`parallel.rs:136-191`) + expose helper metadata in `--dump-clif`:** Closes a subtle ABI validation gap and unlocks safe CLIF-level RC/helper-aware optimization. *(Swarm #1, #8)*

---

## 4. Pure-CLIF & Generalized Arbitrary-CLIF Upgrades (Works on Milo AND Any Cranelift Frontend!)

1. **Static Basic Block Versioning (SBBV-lite, ECOOP 2024) + Linux eBPF `tnum` (known-bits + signed/unsigned range) in `clif_superopt.py`:** Propagates known tag bits and bit-ranges across block splits/merges without breaking exact semantics — eliminates cascading `TupleGet`/`GetField`/loop tag checks and overflow traps purely at CLIF level! *(Swarm #2)*
2. **CLIF Tokenizer V2 + `CLIF Canon v2` (alias-free, full Cranelift 0.139):** Expands from 94 → **all 164 Cranelift 0.139 opcodes + 77 types (incl. SIMD vectors) + calling conventions + memflags + canonical RPO SSA names + block-target tokens**, resolving the 4.55M alias lines! *(Swarm #10)*
3. **Hierarchical Block→CFG `CLIF-G-JEPA` + `CLIF-WM` (World Model):** Two-level encoder (per-block instruction encoder + Graphormer/FAIR CFG+DFG+loop-depth+register-pressure block transformer) with **zero truncation**, **Inverse Dynamics Model (IDM)**, **VICReg/PolarReg**, deterministic `llvm-mca` / compiled-bytes auxiliary supervision, and hardware-verified **DPO / BC-Max** post-training! *(Swarm #6, #7)*
4. **Generalized Multi-Compiler Corpus + Modal v5 Blueprint:**
   - **Pretrain (Stage A — General CLIF Foundation):** 100k–500k functions from **Wasmtime** (`wasmtime compile --emit-clif` on real Wasm benchmarks), **`rustc_codegen_cranelift`** (`.unopt.clif` on real Rust crates), **Cranelift `filetests`**, and **`cranelift-fuzzgen`** (minority synthetic).
   - **Adapt (Stage B — Milo Specialist):** Cheap LoRA/head fine-tuning on Milo's CLIF + M5 pass-plan/callsite data + real hardware P-core DPO pairs.
   - **Green-light gate before spending Modal GPU credits:** Run `$0` local RTX 3050 ablation proving `CLIF Canon v2` + `CLIF-G-JEPA` + general pretrain beats Milo-only flat 256-token `CLIF-JEPA` on held-out **programs** (strict LOPO, never random hash splits!). *(Swarm #6, #10)*

---

## 5. Full Report Archive (Scratch)

All 10 full researcher reports (~400 KB) are preserved in this conversation's scratch directory:
`r01_cranelift_milo_native.md` · `r02_tagged_value_sbbv.md` · `r03_mlgo_pass_plan.md` · `r04_superopt_egglog.md` · `r05_fast_small_binaries.md` · `r06_jepa_world_models.md` · `r07_microarch_tmam.md` · `r08_rc_memory_perceus.md` · `r09_scalable_verification.md` · `r10_generalized_clif_modal.md`
