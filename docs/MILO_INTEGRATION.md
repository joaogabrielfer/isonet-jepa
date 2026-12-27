# Milo Compiler ↔ `isonet-jepa` Integration Status & Contract

> **Audience:** Milo compiler agents (`milo` repo at `/home/joaogabriel/personal/programming/projects/milo`).  
> **Last Updated:** **v4 Frontier (`16.8M` params) trained & benchmarked** — AC-JEPA + H-JEPA + ASTRAL `DiscreteASTFlow` + Range-Conditioned Z3 (`param_bounds`) + full Milo-Core v4 (`Div`/`Rem`/`Ne`/`Abs` + 16 real-Milo constants), 100% backwards-compatible with v3 token IDs `0..=107`.

---

## 1. Current Status Snapshot

| Component | Status | Location / Notes |
| :--- | :--- | :--- |
| **Milo-Core v4 IR & Runtime** | **Ready** | Backwards-compatible 128-token vocab: v3 IDs `0..=107` unchanged; v4 adds `Div` (`108`), `Rem` (`109`), `Ne` (`110`), `Abs` (`111`), and 16 real-Milo constants (`112..=127`: `24, 48, 57, 65, 90, 97, 122, 2048, 16384, 32767, 32768, 16777216, 2^31-1, 2^31, 2^32-1, 2^32`) |
| **Range-Conditioned 64-bit Z3 Verifier + Cranelift 0.139 Oracle** | **Ready** | `target/release/verifier` JSONL RPC supports `trap_overflow: true`, optional `param_bounds`, **AND** embedded `cranelift-codegen 0.139.1` (`opt_level=speed`, ~11k ASTs/sec) returning exact `clif_cycles`, `clif_ops`, `native_bytes`, `clif_cells`, `clif_branches` |
| **Trained v4 Frontier Model (`16.8M` params) + Phase 1 `clif_heads_v4.pt`** | **Ready** | `checkpoints/v4/{jepa_v4.pt, decoder_v4.pt, aux_heads_v4.pt, clif_heads_v4.pt}`. Pass `cost_metric="clif", clif_cost_head=..., clif_flow_head=...` to `superoptimize_program(...)` (sweeps old `inet`-guided v4 **19–0** in real Cranelift 0.139 cost; `Hybrid Phase 1` saves **3.19×** `egg`'s dynamic Cranelift cycles and **2.92×** `egg`'s native bytes). |
| **Bidirectional `milo-bridge` Crate** | **Ready** | `milo-bridge/`: supports `Div`, `Rem`, `Ne`, `Abs`, `Min`, `Max` (native on `CraneliftNative`), arbitrary N-tuples (`>=2` via nested `Pair`), constant-pool lifting, and opaque-call lifting |
| **Real-Data & LLVM-Pair Ingestion (`data-gen`)** | **Ready** | `target/release/data-gen --milo-kernels <programs.json> --pairs-json <pairs_v4.json> --external-repeat 10 --replay-ledger data/selfplay_ledger.jsonl` |
| **Content-Addressed Proof Cache** | **Ready** | `milo-bridge/src/cache.rs`: 128-bit hash keyed by `(orig_tokens, trap_overflow, target)` → `< 0.01 ms` on repeat builds |

### Proven v4 Frontier Benchmark Numbers (100% 64-bit Z3 `QF_UFBV --trap-overflow`, 0 Miscompilations)

| Benchmark Suite | `egg(Extended)` + Z3 | **JEPA v4 Standalone** | **Hybrid v4 Max** | Highlight |
| :--- | :---: | :---: | :---: | :--- |
| **Real Milo `programs_v4.json` (242 hot regions, `158.9M` runs, unbounded Z3)** | `-0.39%` dyn (`26/242`) | **`-3.75%` dyn** (`34/242`) | **`-3.98%` dyn** (`44/242`) | **10.2× `egg`** in dynamic-run steps! |
| **Real Milo `programs_v4.json` (242 hot regions, `+ proven_ranges` bounded Z3)** | `-0.49%` dyn (`36/242`) | **`-3.82%` dyn** (`40/242`) | **`-4.12%` dyn / `-4.31%` unwtd** (`55/242`) | `bzip2 -6.29%`, `sqlite -6.18%`, `chess/fast -3.45%` |
| **10 Real Milo Kernels (`CraneliftNative`)** | `-32.5%` | — | **`-45.8%`** (`989 → 536`) | **+13.3 pp** over `egg(Ext)`, **+6.9 pp** over v3 |
| **150 Unseen OOD Depth 6–9 (`bench_v3_big.parquet`)** | `-68.1%` time | `-51.7%` time | **`-77.8%` time / `-75.8%` space / `-79.8%` dup** | Strictly beats `egg(Ext)` on **`73/150 (48.7%)`** |
| **150 Unseen v4 Test Split (`dataset_v4_2m.parquet`)** | `-67.3%` time | `-57.8%` time (`90.7%` imp) | **`-74.7%` time / `-70.2%` space / `-93.8%` dup** | Strictly beats `egg(Ext)` on **`48/150 (32.0%)`** |

Notable real-Milo Z3-proven discoveries that `egg(Extended)` missed:
- `memory.load32` (`12.8M` runs, `bzip2`/`sqlite`, unbounded): `(x % 4) == 0` → **`(x & 3) == 0`** (`-68.2%`, eliminates 64-bit `idiv`)
- `word.ctz64` (`143k` runs, unbounded): `(let r = x % 2^32 in if r < 0 then r + 2^32 else r)` → **`x & 0xFFFFFFFF`** (`-85.3%`)
- `word.ctz64` high-word (`54k` runs, unbounded): 1040-step floor-div by `2^32` → **`(x >> 32) & 0xFFFFFFFF`** (`-90.8%`)
- `crc.step` (`442k` runs, `inflate`, unbounded): `(x / 2^24) * 2^24` → **`(x / 2^24) << 24`** (overflow-free proven!)
- `tables.find_north` (`94k` runs, `chess/fast`, `proven_ranges`): `if y == 0 then 0 else ((y / x) % 16)` → **`(y / x) % 16`** (`-14.9%`, non-zero divisor proven!)

### Switching Milo's `superopt/optimize.py` to v4 Checkpoints

Load `checkpoints/v4/` instead of `checkpoints/v3/` (preferring `dec`'s 1.92M-trained `energy_head_state_dict`/`flow_head_state_dict` and optionally enabling `DiscreteASTFlow` + `param_bounds=proven_ranges`):

```python
enc = torch.load(HOME / "checkpoints/v4/jepa_v4.pt", map_location=device, weights_only=False)
dec = torch.load(HOME / "checkpoints/v4/decoder_v4.pt", map_location=device, weights_only=False)
aux = torch.load(HOME / "checkpoints/v4/aux_heads_v4.pt", map_location=device, weights_only=False)
# Energy + Flow from `dec` (trained on all 1.92M rows); DiscreteASTFlow from `aux`:
energy.load_state_dict(dec["energy_head_state_dict"])
flow.load_state_dict(dec["flow_head_state_dict"])
discrete_flow = DiscreteASTFlow(
    latent_dim=enc_cfg.d_model, d_model=256, layers=3, heads=4, ff=768,
    max_seq_len=max(144, enc_cfg.max_seq_len), cost_dims=dec_cfg.cost_dims,
    vocab_version=getattr(enc_cfg, "vocab_version", 4),
).to(device).eval()
discrete_flow.load_state_dict(aux["discrete_flow_state_dict"])
# Pass `discrete_flow=discrete_flow, param_bounds=proven_ranges` to `superoptimize_program(...)`!
```

---

## 2. How to Plug In **Right Now** (Before M5 Effect System Completes)

Milo does **not** need to wait for full M5 to hook into `--superopt` and start benchmarking + harvesting real training data:

1. **Conservative Pre-M5 Purity Filter (~15 lines in `milo`):**
   Mark an `IrFn` as `is_pure: true` whenever its body contains **no** `Builtin(Println | Eprintln | Panic | Show)`, **no** `Todo`, **no** `EarlyReturn`, **no** `For`/`Range`/`ConcatAll`/`MakeModule`, and only supported pure ops (`Int`, `Bool`, `Local`, `Unary(Neg|Not)`, `Binary(Add|Sub|Mul|Eq|Ne|Lt|Le|Gt|Ge)`, `If`, 2-element `Tuple`/`TupleGet`, `MakeCtor(CTOR_SOME=2 | CTOR_NONE=3)`, `Case` on `Some`/`None`, `Block(StoreLocal)`, or calls to known pure/recursive helpers exported as `OpaqueCall`).
   - When M5 lands, simply replace this syntactic filter with M5's real effect-system `is_pure` bit.
2. **Serialization Contract (`MiloFn` JSON):**
   Export pure functions matching `milo-bridge/src/milo_ir.rs`:
   - `name: String`, `is_pure: bool`, `params: [{ slot, name, ty }]`, `ret_ty: Type`, `body: MiloExpr`
   - `CTOR_SOME = 2`, `CTOR_NONE = 3` (matches `milo-ir/src/lib.rs` prelude IDs exactly!)
   - Target selector:
     - `MiloTarget::MiloVm` — emits strictly `milo-vm`-native ops (desugars `Min`/`Max`, rejects raw bitwise/SIMD).
     - `MiloTarget::CraneliftNative` — preserves bitwise, shift, min/max, and future `Vec2` SIMD ops.
3. **Important Milo Semantic Guardrails (Already Enforced):**
   - **64-bit signed trapping overflow & division (`Div`/`Rem`/`Abs`):** ALWAYS pass `--trap-overflow` to `verifier` / `model.superopt_milo` (and optionally `param_bounds` from Milo's static range pass). `Milo-Core v4` natively includes `Div` (`108`), `Rem` (`109`), `Ne` (`110`), and `Abs` (`111`) with exact Z3 trapping semantics for division-by-zero, `i64::MIN / -1`, `i64::MIN % -1`, and `abs(i64::MIN)`.
   - **Opaque recursive calls:** Export recursive calls as `MiloExpr::OpaqueCall { callee, arg, ret_ty }` — `milo-bridge` lifts them as uninterpreted functions in Z3 `QF_UFBV` so outer algebraic/ADT cleanup is still 100% sound.

---

## 3. Data-Harvesting Hook for v4 (`--dump-pure-ir`)

To make v4 train on **real Milo programs** (and eventually the self-hosted Milo compiler):
1. Add a `--dump-pure-ir <dir/file.json>` flag in `milo-cli` that serializes every pure `IrFn` (matching `milo-bridge`'s `MiloFn` JSON) + optional measured `milo-vm` / Cranelift cycle counts.
2. Feed that JSON straight into `data-gen`:
   ```bash
   target/release/data-gen --milo-kernels path/to/dumped_milo.json \
     --replay-ledger data/selfplay_ledger.jsonl --mixed-depth --count 2500000 \
     --output data/dataset_v4.parquet
   ```
3. **Shipping Bar (Always Checked):** Every superoptimizer release is benchmarked head-to-head against `egg + Z3 --trap-overflow` alone on real Milo VM / Cranelift execution time. Only ship the neural Hybrid pass where it beats `egg + Z3` meaningfully.

---

## 4. v5 & M5 Whole-Function Compiler Integration (Where the 10%–40%+ Speedups Live)

### Why Scalar Peepholes Alone Are Saturated (Empirically Proven in Entry 18)
On the legacy `milo-superopt native` scalar-only harness (`programs_v4.json`, pure `Int`/`Bool` leaves only), **v5 (`25.6M` params)** cleanly beat both `egg` and v4:
- **144 Held-Out Hot Real Milo Regions (Cranelift 0.139, `100%` Z3 `--trap-overflow`):** `v5 DPO` standalone = **`8.60M` dyn cycles (`3.41× egg`)**; `v5 Pure Ensemble` = **`9.51M` (`3.77× egg`)**; `v5+v4 Combined` = **`10.57M` (`4.19× egg`, `54` wins, `46` beating `egg`)**.
- **Real Compiled Native x86-64 Timing (`milo-superopt native`, M5 `c4ae132`):** Fast Chess gained **`+2.83%` median (`+3.1%` min)** with pure v5 (`~7× egg`'s `+0.46%`) and **`+3.16%`** combined (`41.71 → 40.39 ms`, 51 rounds); Clear Chess gained **`+0.97%`**; `bzip2`/`sqlite`/`json`/`inflate`/`nbody`/`milo` were flat within noise because ~95%+ of their runtime sits **outside** pure scalar leaves (`specialize`/`inline` decisions, `value::free`/`drop_glue` = `11%–27%` of CPU, array bounds checks, and loops).

### Ready-to-Wire M5 Bridge #1 — Per-Function `--pass-plan` for `crates/milo-opt` (Zero Soundness Risk!)
We trained **`checkpoints/v5/m5_hardware_v5.pt`** (`2.59M` params, `ElasticLoopedV5Backbone` + `HardwareCostHeadV5` + residual `ActionConditionedPassJEPA` + `TacticPolicyHead`) on all `10,749` unique M5 functions (`c4ae132`, strict leak-free `body_hash` split):
- **Real x86-64 `machine_code_bytes` (`1,935` unseen fns):** **`95.0%` pairwise acc** (`log-MAE = 0.214`)
- **Real native x86-64 `ns/call` (`310` unseen fns):** **`89.9%` pairwise acc** (`log-MAE = 0.806`)
- **`TacticPolicyHead` (`1,307` unseen pairs):** **`83.24%` accuracy**
- **Residual `ActionConditionedPassJEPA`:** **`0.8894` pred cos vs `0.8400` identity (`+0.0494` lift)**

Generate a per-function `pass_plan.json` directly from Milo's M5 dump in milliseconds:
```bash
.venv/bin/python -m model.m5_advisor \
  --input data/milo_m5_c4ae132/pure_costs.jsonl \
  --ckpt checkpoints/v5/m5_hardware_v5.pt \
  --program 3-chess/fast.milo \
  --out runs/m5_pass_plan_chess_fast.json
```

#### Minimal Hook Needed in Milo (`~60` lines in `crates/milo-opt` & `crates/milo-cli`)
1. **CLI flag:** `milo build <file> --pass-plan <plan.json>` (parsed into `milo_opt::PassPlan` inside `Passes`).
2. **`crates/milo-opt/src/inline.rs`:** Replace hardcoded `const SMALL: usize = 12` per-function with `plan.inline_limit(f.body_hash, &f.name).unwrap_or(SMALL)` (allows lifting `SMALL` up to `36–48` for compact hot helpers while denying bloated callees).
3. **`crates/milo-opt/src/specialize.rs`:** Before cloning a specialized copy of `f`, check `plan.allow_specialize(f.body_hash, &f.name).unwrap_or(true)` (preserves `chess_clear`'s `+136%` polymorphic specialization wins while preventing `-1.2%` I-cache bloat regressions on `chess_fast`/`bzip2`).
4. **Zero soundness risk:** `inline` and `specialize` are already semantics-preserving passes checked by `milo_opt::check`.

### Ready-to-Wire M5 Bridge #2 — Allocation / Borrow Elision & `QF_ABV` Array/Loop Passes
Once `--pass-plan` is live and timed on all 6 big benchmarks, the next two biggest `perf`-identified bottlenecks (`11%–27%` `value::free`/`drop_glue` + array/loop bounds checks) already have verified Rust checkers waiting in `isonet-jepa`:
- **Proof-Carrying Borrow / Scoped-Arena Plan Checker:** `core-lang/src/tactics.rs` (`V5Tactic` + $O(N)$ `verify_memory_plan`, 3/3 tests passing) — needs Milo to expose local escape/ownership sites (`MakeTuple`/`MakeCtor` + drop points) or accept a `borrow_plan.json` marking non-escaping locals for stack/arena lowering.
- **Symbolic Array + Loop Bisimulation Verifier (`QF_ABV`):** `verifier/src/v5_smt.rs` (`verify_array_equiv`, `verify_guarded_array_equiv`, `verify_loop_bisim`, 3/3 real Z3 tests passing) — ready to verify bounds-check hoisting, store-to-load forwarding, and loop strength reduction once Milo exposes pure array/loop IR regions.
