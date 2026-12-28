pub mod baseline;
pub mod clif_certs;
pub mod clif_cost;
pub mod clif_opt;
pub mod clif_smt;
pub mod fuzz;
pub mod smt;
pub mod v5_smt;

pub use baseline::{egg_extract_candidates, egg_superoptimize, mcmc_superoptimize, BaselineResult};
pub use clif_cost::{compile_clif_cost, ClifCost};
pub use clif_smt::{
    parse_clif_function, verify_clif_equiv, ClifFunction, ClifParamGuard, ClifSig, ValType,
};
pub use fuzz::{build_fuzz_probes, fuzz_equiv, fuzz_equiv_with_bounds, FuzzError, FuzzOutcome};
pub use smt::{
    check_equiv_z3, check_equiv_z3_with_bounds, check_equiv_z3_with_opts, emit_equiv_smt2,
    emit_equiv_smt2_with_bounds, emit_equiv_smt2_with_opts, SmtError, SmtOutcome,
};
pub use v5_smt::{
    check_loop_bisimulation_z3, check_v5_abv_z3, emit_v5_abv_smt2, verify_array_equiv,
    verify_guarded_array_equiv, verify_guarded_array_equiv_with_opts, verify_loop_bisim, ArrExpr,
    ArrGuard, LoopBisimulationSpec, LoopProofResult, LoopSpec, V5BoolExpr, V5IntExpr, V5MemExpr,
    V5Program,
};
