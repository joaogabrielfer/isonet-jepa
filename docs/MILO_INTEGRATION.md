# Milo Compiler ↔ `isonet-jepa` Integration Status & Contract

> **Audience:** Milo compiler agents (`milo` repo at `/home/joaogabriel/personal/programming/projects/milo`).  
> **Last Updated:** v3 (`Milo-Core` + `milo-bridge`) complete; v4 data/model upgrades prepared locally.

---

## 1. Current Status Snapshot

| Component | Status | Location / Notes |
| :--- | :--- | :--- |
| **Milo-Core v3 IR & Runtime** | **Ready** | 35 ops, 64-bit `i64`, `Bool`, `Vec2` (128-bit SIMD), `Pair`, `Option`, `Lam`/`App`; Cranelift-calibrated `steps`, `peak_live_nodes`, and `dup_count` |
| **64-bit Z3 Verifier (`--trap-overflow`)** | **Ready** | `target/release/verifier` JSONL RPC; proves exact `(trapped_l == trapped_r) && (!trapped => val_l == val_r)` in `QF_BV`/`QF_UFBV` |
| **Trained v3 Model (`~10M` params, `40 MB`)** | **Ready** | `checkpoints/v3/jepa_v3.pt` + `checkpoints/v3/decoder_v3.pt` (hashes in `checkpoints/MANIFEST.json`; backed up on Modal Volume `isonet-jepa-v3-vol`) |
| **Bidirectional `milo-bridge` Crate** | **Ready** | `milo-bridge/`: lowers `MiloFn ↔ Milo-Core v3` with automatic **constant-pool lifting** (arbitrary `i64` literals) & **opaque helper call lifting** (`QF_UFBV` uninterpreted fns) |
| **Content-Addressed Proof Cache** | **Ready** | `milo-bridge/src/cache.rs`: 128-bit hash keyed by `(orig_tokens, trap_overflow, target)` → `< 0.01 ms` on repeat builds |
| **Self-Play Ledger** | **Active** | `data/selfplay_ledger.jsonl` (340+ Z3-proven discoveries logged) |

### Proven Benchmark Numbers (100% Z3 `QF_UFBV`)
- **OOD Depth 6–9 (150 unseen programs):** `Hybrid (egg(Core) + JEPA v3)` saves **`-78.3%` time**, **`-76.2%` peak space**, **`-81.9%` `dup_count`** (vs `egg(Extended)` `-68.1% / -66.8% / -70.9%`), strictly beating `egg(Extended)` on **`73/150` (`48.7%`)** in **`77.8 ms`** median (RTX 3050, Python).
- **Milo Strict `--trap-overflow` (60 unseen test programs):** `Hybrid` saves **`-71.7%` time**, **`-67.6%` space**, **`-73.3%` dup**, strictly beating `egg(Extended)` on **`16/60` (`26.7%`)** with **0 miscompilations**.
- **10 Hand-Written Real Milo Kernels (measured in actual Milo VM ops under `--trap-overflow`):** `Hybrid` saves **`-35.9%` VM ops** vs `egg(Extended)` **`-29.4%`**, while Z3 cleanly rejected all 4 subtle overflow traps (`(v+1)-1`, `--a`, `(a+b)+c`, `(x+4)-4`) and unsafe `x * 8 → x << 3`.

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
   - **64-bit signed trapping overflow:** ALWAYS pass `--trap-overflow` to `verifier` / `model.superopt_milo`. Never use wrapping mode for Milo codegen unless Milo adds explicit wrapping ops (`+%`, `-%`, `*%`).
   - **Division/Remainder (`Div`/`Rem`):** Currently excluded from `Milo-Core v3` (avoiding div-by-zero & `i64::MIN / -1` traps); keep `Div`/`Rem` outside pure sub-DAGs or lift as `OpaqueCall` until v4 adds checked `Div`/`Rem`.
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
