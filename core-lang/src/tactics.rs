//! Phase 0 / v5 Proof-Carrying Compiler Tactics & Deterministic Ownership/Region Safety Checker.
//!
//! Instead of relying solely on monolithic end-to-end SMT proofs for huge functions, loops, or
//! heap memory transformations, v5's Policy Head can emit structured `V5Tactic` schedules and
//! memory-management plans (`Borrow`, `ReuseCell`, `PromoteArena`, `GuardUnique`, `UnboxParam`)
//! that a fast deterministic checker certifies 100% safe before compilation.

use serde::{Deserialize, Deserializer, Serialize};
use std::collections::{BTreeMap, HashMap, HashSet};
use thiserror::Error;

/// Sound-by-construction compiler transformations emitted by v5's Proof-Carrying Policy Head.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "tactic", rename_all = "snake_case")]
pub enum V5Tactic {
    /// Unbox a function parameter from `milo_vm::Value` into flat scalar/struct registers.
    UnboxParam { fn_id: u32, param_idx: u16 },
    /// Worker-wrapper split: unbox hot inner loop body while keeping boxed ABI wrapper.
    WorkerWrapper { fn_id: u32, unbox_params: Vec<u16> },
    /// Inline a specific call site (guided by A9 ProfitabilityHead).
    InlineCall { caller_fn: u32, call_site: u32, callee_fn: u32 },
    /// Pass parameter as borrowed (zero `Value::clone`, zero `value::free`).
    BorrowParam { fn_id: u32, param_idx: u16 },
    /// Reuse a dead linear cell in-place instead of `free` + `malloc` (Perceus++).
    ReuseCell { dead_var: String, alloc_site: u32 },
    /// Promote non-escaping heap allocations to a scoped bump arena (1-inst bulk free).
    PromoteArena { region_id: u32, alloc_vars: Vec<String> },
    /// Emit a single `if is_unique(var)` guard outside a loop to unlock raw in-place mutation.
    GuardUnique { var: String, loop_id: u32 },
    /// Unroll & vectorize a pure loop body by `width` lanes (`I64X2` / `I64X4`).
    VectorizeLoop { loop_id: u32, width: u8 },
}

/// Memory lifetime kind assigned to a binding by a proposed memory-lowering plan.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum AllocKind {
    /// Linearly owned heap allocation (must be moved/freed/returned exactly once).
    LinearOwned,
    /// Borrowed reference valid within caller scope (zero RC traffic; cannot be freed or moved).
    Borrowed,
    /// Scoped bump-arena allocation bound to `region_id` (freed automatically on `ExitRegion`).
    Arena { region_id: u32 },
}

/// Abstract memory-lifecycle instruction used by the deterministic Ownership & Region Verifier.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum MemOp {
    EnterRegion { region_id: u32 },
    ExitRegion { region_id: u32 },
    Alloc { dst: String, kind: AllocKind },
    /// Read-only access (valid on live `LinearOwned`, `Borrowed`, or live `Arena`).
    Read { var: String },
    /// Borrowed call passing `var` without transferring ownership.
    BorrowCall { var: String },
    /// Ownership transfer (`src` becomes moved/dead; `dst` receives its `AllocKind`).
    Move { src: String, dst: String },
    /// Perceus in-place reuse: consumes `dead_var` (`LinearOwned`) and produces `dst` with zero malloc!
    Reuse { dead_var: String, dst: String },
    /// Store pointer `val` into container `target` (target's region must not outlive `val`'s region!).
    StoreRef { target: String, val: String },
    /// Explicit manual deallocation (only legal on live `LinearOwned`).
    Free { var: String },
    /// Function return (cannot return an `Arena` pointer from an inner closed region!).
    Return { var: String },
}

#[derive(Clone, Debug, PartialEq, Eq, Error)]
pub enum MemoryCheckError {
    #[error("use-after-free or use-after-move of variable '{0}'")]
    UseAfterFreeOrMove(String),
    #[error("double-free or freeing non-owned variable '{0}'")]
    InvalidFree(String),
    #[error("cannot move borrowed variable '{0}'")]
    MoveOfBorrowed(String),
    #[error("cannot reuse non-owned or dead variable '{0}'")]
    InvalidReuse(String),
    #[error("escaping arena pointer '{var}' allocated in region {region_id} outlives its scope")]
    EscapingArenaPointer { var: String, region_id: u32 },
    #[error("memory leak: linear owned variable '{0}' was never freed, moved, or returned")]
    MemoryLeak(String),
    #[error("mismatched region exit for region {0}")]
    MismatchedRegion(u32),
    #[error("variable '{0}' is undefined")]
    UndefinedVar(String),
}

#[derive(Clone, Copy, Debug)]
struct VarState {
    kind: AllocKind,
    live: bool,
    /// Region nesting depth at which this variable's backing storage lives (`0` = function/caller).
    region_depth: usize,
}

/// Deterministic $O(N)$ Ownership & Scoped-Region Soundness Verifier.
///
/// Certifies that a proposed Dynamic-RC → Manual/Borrowed/Arena memory lowering plan has:
///   - Zero use-after-free & zero use-after-move
///   - Zero double-free & zero illegal frees of borrowed/arena values
///   - Zero escaping arena pointers (checked on both `StoreRef` and `Return`)
///   - Zero leaks of `LinearOwned` allocations
pub fn verify_memory_plan(
    params: &[(String, AllocKind)],
    ops: &[MemOp],
) -> Result<(), MemoryCheckError> {
    let mut env: HashMap<String, VarState> = HashMap::new();
    let mut region_stack: Vec<u32> = Vec::new();
    let mut region_depth_map: HashMap<u32, usize> = HashMap::new();

    for (name, kind) in params {
        env.insert(
            name.clone(),
            VarState {
                kind: *kind,
                live: true,
                region_depth: 0,
            },
        );
    }

    let mut active_regions: HashSet<u32> = HashSet::new();

    for op in ops {
        match op {
            MemOp::EnterRegion { region_id } => {
                region_stack.push(*region_id);
                let depth = region_stack.len();
                region_depth_map.insert(*region_id, depth);
                active_regions.insert(*region_id);
            }
            MemOp::ExitRegion { region_id } => {
                if region_stack.pop() != Some(*region_id) {
                    return Err(MemoryCheckError::MismatchedRegion(*region_id));
                }
                active_regions.remove(region_id);
                // Bulk-free all Arena variables belonging to this exited region!
                for st in env.values_mut() {
                    if st.kind == (AllocKind::Arena { region_id: *region_id }) {
                        st.live = false;
                    }
                }
            }
            MemOp::Alloc { dst, kind } => {
                let depth = match kind {
                    AllocKind::Arena { region_id } => {
                        if !active_regions.contains(region_id) {
                            return Err(MemoryCheckError::MismatchedRegion(*region_id));
                        }
                        region_depth_map[region_id]
                    }
                    AllocKind::LinearOwned | AllocKind::Borrowed => 0,
                };
                env.insert(
                    dst.clone(),
                    VarState {
                        kind: *kind,
                        live: true,
                        region_depth: depth,
                    },
                );
            }
            MemOp::Read { var } | MemOp::BorrowCall { var } => {
                let st = env
                    .get(var)
                    .ok_or_else(|| MemoryCheckError::UndefinedVar(var.clone()))?;
                if !st.live {
                    return Err(MemoryCheckError::UseAfterFreeOrMove(var.clone()));
                }
            }
            MemOp::Move { src, dst } => {
                let st = *env
                    .get(src)
                    .ok_or_else(|| MemoryCheckError::UndefinedVar(src.clone()))?;
                if !st.live {
                    return Err(MemoryCheckError::UseAfterFreeOrMove(src.clone()));
                }
                if st.kind == AllocKind::Borrowed {
                    return Err(MemoryCheckError::MoveOfBorrowed(src.clone()));
                }
                env.get_mut(src).unwrap().live = false;
                env.insert(dst.clone(), st);
            }
            MemOp::Reuse { dead_var, dst } => {
                let st = *env
                    .get(dead_var)
                    .ok_or_else(|| MemoryCheckError::UndefinedVar(dead_var.clone()))?;
                if !st.live || st.kind != AllocKind::LinearOwned {
                    return Err(MemoryCheckError::InvalidReuse(dead_var.clone()));
                }
                env.get_mut(dead_var).unwrap().live = false;
                env.insert(
                    dst.clone(),
                    VarState {
                        kind: AllocKind::LinearOwned,
                        live: true,
                        region_depth: 0,
                    },
                );
            }
            MemOp::StoreRef { target, val } => {
                let ts = *env
                    .get(target)
                    .ok_or_else(|| MemoryCheckError::UndefinedVar(target.clone()))?;
                let vs = *env
                    .get(val)
                    .ok_or_else(|| MemoryCheckError::UndefinedVar(val.clone()))?;
                if !ts.live {
                    return Err(MemoryCheckError::UseAfterFreeOrMove(target.clone()));
                }
                if !vs.live {
                    return Err(MemoryCheckError::UseAfterFreeOrMove(val.clone()));
                }
                // A shorter-lived inner arena pointer cannot be stored into an outer-lived target!
                if let AllocKind::Arena { region_id } = vs.kind {
                    if vs.region_depth > ts.region_depth {
                        return Err(MemoryCheckError::EscapingArenaPointer {
                            var: val.clone(),
                            region_id,
                        });
                    }
                }
            }
            MemOp::Free { var } => {
                let st = env
                    .get_mut(var)
                    .ok_or_else(|| MemoryCheckError::UndefinedVar(var.clone()))?;
                if !st.live || st.kind != AllocKind::LinearOwned {
                    return Err(MemoryCheckError::InvalidFree(var.clone()));
                }
                st.live = false;
            }
            MemOp::Return { var } => {
                let st = *env
                    .get(var)
                    .ok_or_else(|| MemoryCheckError::UndefinedVar(var.clone()))?;
                if !st.live {
                    return Err(MemoryCheckError::UseAfterFreeOrMove(var.clone()));
                }
                if let AllocKind::Arena { region_id } = st.kind {
                    return Err(MemoryCheckError::EscapingArenaPointer {
                        var: var.clone(),
                        region_id,
                    });
                }
                if st.kind == AllocKind::LinearOwned {
                    env.get_mut(var).unwrap().live = false;
                }
            }
        }
    }

    if let Some(unclosed) = region_stack.pop() {
        return Err(MemoryCheckError::MismatchedRegion(unclosed));
    }

    // Ensure zero leaks of LinearOwned allocations
    for (name, st) in &env {
        if st.live && st.kind == AllocKind::LinearOwned {
            return Err(MemoryCheckError::MemoryLeak(name.clone()));
        }
    }
    Ok(())
}

// ---- Phase B: Per-function MemoryPlan JSON schema + Ownership/Perceus-Reuse Verifier ----

fn default_schema_version() -> u32 {
    1
}

fn deserialize_schema_version<'de, D>(deserializer: D) -> Result<u32, D::Error>
where
    D: Deserializer<'de>,
{
    Ok(Option::<u32>::deserialize(deserializer)?.unwrap_or_else(default_schema_version))
}

fn deserialize_null_default<'de, D, T>(deserializer: D) -> Result<T, D::Error>
where
    D: Deserializer<'de>,
    T: Default + Deserialize<'de>,
{
    Ok(Option::<T>::deserialize(deserializer)?.unwrap_or_default())
}

/// Local-index map key accepting both JSON integer keys and stringified integer keys
/// (serde's internally-tagged enum buffering represents numeric map keys as strings).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct UsizeMapKey(usize);

impl<'de> Deserialize<'de> for UsizeMapKey {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        struct KeyVisitor;
        impl<'de> serde::de::Visitor<'de> for KeyVisitor {
            type Value = UsizeMapKey;

            fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                write!(f, "a local index (integer or stringified integer)")
            }

            fn visit_u64<E: serde::de::Error>(self, v: u64) -> Result<Self::Value, E> {
                usize::try_from(v)
                    .map(UsizeMapKey)
                    .map_err(|_| E::custom("local index out of range"))
            }

            fn visit_i64<E: serde::de::Error>(self, v: i64) -> Result<Self::Value, E> {
                usize::try_from(v)
                    .map(UsizeMapKey)
                    .map_err(|_| E::custom("local index out of range"))
            }

            fn visit_str<E: serde::de::Error>(self, s: &str) -> Result<Self::Value, E> {
                s.parse::<usize>()
                    .map(UsizeMapKey)
                    .map_err(|_| E::custom(format!("invalid local index '{s}'")))
            }

            fn visit_string<E: serde::de::Error>(self, s: String) -> Result<Self::Value, E> {
                self.visit_str(&s)
            }
        }
        deserializer.deserialize_any(KeyVisitor)
    }
}

fn deserialize_usize_keyed_map<'de, D, V>(
    deserializer: D,
) -> Result<BTreeMap<usize, V>, D::Error>
where
    D: Deserializer<'de>,
    V: Deserialize<'de>,
{
    let raw: Option<BTreeMap<UsizeMapKey, V>> = Option::deserialize(deserializer)?;
    Ok(raw
        .map(|map| map.into_iter().map(|(key, val)| (key.0, val)).collect())
        .unwrap_or_default())
}

/// Ownership convention for a function parameter in a [`FnMemoryPlan`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ParamMode {
    /// Caller transfers ownership to the callee (callee must drop/move/return it).
    Owned,
    /// Caller retains ownership; callee may only read/borrow, never move, drop, reuse, or return it.
    Borrowed,
}

/// Allocation/storage lowering strategy for a function local in a [`FnMemoryPlan`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum AllocMode {
    /// Regular linear heap allocation.
    Heap,
    /// Non-escaping stack promotion (must not escape via return or heap/global capture).
    Stack,
    /// Scoped bump-arena allocation bound to `region_id` (must not escape).
    Arena { region_id: u32 },
    /// Perceus in-place cell reuse consuming `source_local` (must be owned, alive, and not used again).
    Reuse { source_local: usize },
}

/// Per-function memory/ownership plan, keyed by canonical body hash or function name.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct FnMemoryPlan {
    /// Ownership mode for each parameter, in parameter order (empty = all `Owned`).
    #[serde(default)]
    pub param_modes: Vec<ParamMode>,
    /// Storage/allocation strategy for each allocated local (`Heap` if omitted).
    #[serde(default, deserialize_with = "deserialize_usize_keyed_map")]
    pub alloc_modes: BTreeMap<usize, AllocMode>,
    /// Whether the return value should be unboxed to flat registers.
    #[serde(default)]
    pub unbox_return: Option<bool>,
    /// Mapping `local -> drop_after_stmt` (drop the local after executing that op index).
    #[serde(default, deserialize_with = "deserialize_usize_keyed_map")]
    pub drop_points: BTreeMap<usize, usize>,
}

/// Whole-program memory plan document (`memory_plan.json`), matching Milo's `PassPlan` conventions.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct MemoryPlan {
    #[serde(default = "default_schema_version", deserialize_with = "deserialize_schema_version")]
    pub schema_version: u32,
    #[serde(default, deserialize_with = "deserialize_null_default")]
    pub by_hash: BTreeMap<String, FnMemoryPlan>,
    #[serde(default, deserialize_with = "deserialize_null_default")]
    pub by_name: BTreeMap<String, FnMemoryPlan>,
}

impl Default for MemoryPlan {
    fn default() -> Self {
        Self {
            schema_version: default_schema_version(),
            by_hash: BTreeMap::new(),
            by_name: BTreeMap::new(),
        }
    }
}

impl MemoryPlan {
    /// Parses a `memory_plan.json` document.
    pub fn from_json(text: &str) -> Result<Self, String> {
        serde_json::from_str(text).map_err(|e| format!("invalid memory plan: {e}"))
    }

    /// Looks up the plan entry for a function, preferring `by_hash` over `by_name`.
    pub fn entry_for(&self, body_hash: &str, fn_name: &str) -> Option<&FnMemoryPlan> {
        if !body_hash.is_empty() {
            if let Some(entry) = self.by_hash.get(body_hash) {
                return Some(entry);
            }
        }
        if !fn_name.is_empty() {
            if let Some(entry) = self.by_name.get(fn_name) {
                return Some(entry);
            }
        }
        None
    }
}

/// Abstract statement-level memory operation for Phase B ownership verification.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum MemoryOp {
    /// Allocate `local`; its storage class comes from `FnMemoryPlan::alloc_modes` (default `Heap`).
    Alloc { local: usize },
    /// Read/borrow a live local without transferring ownership.
    Use { local: usize },
    /// Alias for [`MemoryOp::Use`] mirroring the legacy `MemOp::Read` spelling.
    Read { local: usize },
    /// Transfer ownership from `src` to `dst`; `src` becomes dead (use-after-move).
    Move { src: usize, dst: usize },
    /// Store reference `val` into container `target` (checks borrow/stack/arena escape).
    StoreRef { target: usize, val: usize },
    /// Alias for [`MemoryOp::StoreRef`] using a `value` field name.
    Store { target: usize, value: usize },
    /// Explicitly drop an owned local (rejects borrowed locals and double-drops).
    Drop { local: usize },
    /// Return/escape a local from the function (rejects borrowed and stack/arena locals).
    Return { local: usize },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum MemoryStorage {
    Heap,
    Stack,
    Arena(u32),
    Borrowed,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DeadReason {
    Moved,
    Reused,
    Dropped,
    Returned,
}

#[derive(Clone, Copy, Debug)]
struct LocalMemoryState {
    storage: MemoryStorage,
    alive: bool,
    dead_reason: Option<DeadReason>,
}

fn require_alive_local(
    env: &HashMap<usize, LocalMemoryState>,
    local: usize,
) -> Result<LocalMemoryState, String> {
    match env.get(&local) {
        None => Err(format!("local {local} is undefined")),
        Some(st) if !st.alive => {
            let what = match st.dead_reason {
                Some(DeadReason::Moved) => "use-after-move",
                Some(DeadReason::Reused) => "use-after-reuse",
                Some(DeadReason::Dropped) => "use-after-drop",
                Some(DeadReason::Returned) => "use-after-return",
                None => "use of dead local",
            };
            Err(format!("{what} of local {local}"))
        }
        Some(st) => Ok(*st),
    }
}

fn drop_local(env: &mut HashMap<usize, LocalMemoryState>, local: usize) -> Result<(), String> {
    match env.get_mut(&local) {
        None => Err(format!("local {local} is undefined")),
        Some(st) if !st.alive => {
            if st.dead_reason == Some(DeadReason::Dropped) {
                Err(format!("double-drop of local {local}"))
            } else {
                Err(format!("cannot drop dead local {local}"))
            }
        }
        Some(st) => {
            if st.storage == MemoryStorage::Borrowed {
                return Err(format!("cannot drop borrowed parameter local {local}"));
            }
            st.alive = false;
            st.dead_reason = Some(DeadReason::Dropped);
            Ok(())
        }
    }
}

fn store_reference(
    env: &HashMap<usize, LocalMemoryState>,
    target: usize,
    val: usize,
) -> Result<(), String> {
    let ts = require_alive_local(env, target)?;
    let vs = require_alive_local(env, val)?;
    let target_escapes = matches!(ts.storage, MemoryStorage::Heap | MemoryStorage::Borrowed);
    match vs.storage {
        MemoryStorage::Borrowed => {
            if target_escapes {
                return Err(format!(
                    "borrowed parameter local {val} cannot escape into container local {target}"
                ));
            }
        }
        MemoryStorage::Stack | MemoryStorage::Arena(_) => {
            if target_escapes {
                return Err(format!(
                    "stack/arena local {val} cannot escape into heap/global container local {target}"
                ));
            }
        }
        MemoryStorage::Heap => {}
    }
    Ok(())
}

/// Deterministic $O(N)$ verifier for Phase B per-function memory/ownership plans.
///
/// Checks, in one pass over `ops`:
///   - Parameter count matches `plan.param_modes.len()` when non-empty.
///   - `Borrowed` parameters are never moved, dropped, reused, returned, or captured into
///     escaping heap/global containers.
///   - Perceus `Reuse { source_local }` consumes a live owned local at its allocation site;
///     later use, double-reuse, or reuse+drop are rejected.
///   - `Stack` and `Arena` locals never escape via `Return` or heap/global capture.
///   - `drop_points` and explicit `Drop` enforce no use-after-drop and no double-drop.
pub fn verify_fn_memory_plan(
    num_params: usize,
    ops: &[MemoryOp],
    plan: &FnMemoryPlan,
) -> Result<(), String> {
    if !plan.param_modes.is_empty() && plan.param_modes.len() != num_params {
        return Err(format!(
            "parameter count mismatch: function has {num_params} params but plan specifies {} param_modes",
            plan.param_modes.len()
        ));
    }

    let mut env: HashMap<usize, LocalMemoryState> = HashMap::with_capacity(num_params + ops.len());
    for local in 0..num_params {
        let mode = plan
            .param_modes
            .get(local)
            .copied()
            .unwrap_or(ParamMode::Owned);
        let storage = match mode {
            ParamMode::Owned => MemoryStorage::Heap,
            ParamMode::Borrowed => MemoryStorage::Borrowed,
        };
        env.insert(
            local,
            LocalMemoryState {
                storage,
                alive: true,
                dead_reason: None,
            },
        );
    }

    // Bucket drop points by statement index for a single linear pass.
    let mut drops_after: Vec<Vec<usize>> = vec![Vec::new(); ops.len() + 1];
    for (&local, &stmt) in &plan.drop_points {
        if stmt > ops.len() {
            return Err(format!(
                "drop point for local {local} refers to statement {stmt}, but function has {} statements",
                ops.len()
            ));
        }
        drops_after[stmt].push(local);
    }

    for (stmt, op) in ops.iter().enumerate() {
        match op {
            MemoryOp::Alloc { local } => {
                if env.contains_key(local) {
                    return Err(format!("local {local} is defined more than once"));
                }
                let mode = plan
                    .alloc_modes
                    .get(local)
                    .copied()
                    .unwrap_or(AllocMode::Heap);
                let storage = match mode {
                    AllocMode::Heap => MemoryStorage::Heap,
                    AllocMode::Stack => MemoryStorage::Stack,
                    AllocMode::Arena { region_id } => MemoryStorage::Arena(region_id),
                    AllocMode::Reuse { source_local } => {
                        if source_local == *local {
                            return Err(format!("local {local} cannot reuse itself"));
                        }
                        let Some(src) = env.get(&source_local).copied() else {
                            return Err(format!("reuse source local {source_local} is undefined"));
                        };
                        if !src.alive {
                            if src.dead_reason == Some(DeadReason::Reused) {
                                return Err(format!(
                                    "double-reuse of source local {source_local}"
                                ));
                            }
                            let what = match src.dead_reason {
                                Some(DeadReason::Moved) => "moved",
                                Some(DeadReason::Dropped) => "dropped",
                                Some(DeadReason::Returned) => "returned",
                                _ => "dead",
                            };
                            return Err(format!(
                                "cannot reuse {what} source local {source_local}"
                            ));
                        }
                        if src.storage == MemoryStorage::Borrowed {
                            return Err(format!(
                                "cannot reuse borrowed parameter local {source_local}"
                            ));
                        }
                        let src_mut = env.get_mut(&source_local).unwrap();
                        src_mut.alive = false;
                        src_mut.dead_reason = Some(DeadReason::Reused);
                        src.storage
                    }
                };
                env.insert(
                    *local,
                    LocalMemoryState {
                        storage,
                        alive: true,
                        dead_reason: None,
                    },
                );
            }
            MemoryOp::Use { local } | MemoryOp::Read { local } => {
                require_alive_local(&env, *local)?;
            }
            MemoryOp::Move { src, dst } => {
                if env.contains_key(dst) {
                    return Err(format!("move destination local {dst} is already defined"));
                }
                let st = require_alive_local(&env, *src)?;
                if st.storage == MemoryStorage::Borrowed {
                    return Err(format!("cannot move borrowed parameter local {src}"));
                }
                let src_mut = env.get_mut(src).unwrap();
                src_mut.alive = false;
                src_mut.dead_reason = Some(DeadReason::Moved);
                env.insert(
                    *dst,
                    LocalMemoryState {
                        storage: st.storage,
                        alive: true,
                        dead_reason: None,
                    },
                );
            }
            MemoryOp::StoreRef { target, val } => {
                store_reference(&env, *target, *val)?;
            }
            MemoryOp::Store { target, value } => {
                store_reference(&env, *target, *value)?;
            }
            MemoryOp::Drop { local } => {
                drop_local(&mut env, *local)?;
            }
            MemoryOp::Return { local } => {
                let st = require_alive_local(&env, *local)?;
                if st.storage == MemoryStorage::Borrowed {
                    return Err(format!(
                        "borrowed parameter local {local} cannot escape via return"
                    ));
                }
                if matches!(st.storage, MemoryStorage::Stack | MemoryStorage::Arena(_)) {
                    return Err(format!(
                        "stack/arena local {local} cannot escape via return"
                    ));
                }
                let st_mut = env.get_mut(local).unwrap();
                st_mut.alive = false;
                st_mut.dead_reason = Some(DeadReason::Returned);
            }
        }

        for &local in &drops_after[stmt] {
            drop_local(&mut env, local)?;
        }
    }

    for &local in &drops_after[ops.len()] {
        drop_local(&mut env, local)?;
    }

    Ok(())
}
