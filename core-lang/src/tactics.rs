//! Phase 0 / v5 Proof-Carrying Compiler Tactics & Deterministic Ownership/Region Safety Checker.
//!
//! Instead of relying solely on monolithic end-to-end SMT proofs for huge functions, loops, or
//! heap memory transformations, v5's Policy Head can emit structured `V5Tactic` schedules and
//! memory-management plans (`Borrow`, `ReuseCell`, `PromoteArena`, `GuardUnique`, `UnboxParam`)
//! that a fast deterministic checker certifies 100% safe before compilation.

use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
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
