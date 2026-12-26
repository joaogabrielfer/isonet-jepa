pub mod baseline;
pub mod clif_cost;
pub mod fuzz;
pub mod smt;

pub use baseline::{egg_extract_candidates, egg_superoptimize, mcmc_superoptimize, BaselineResult};
pub use clif_cost::{compile_clif_cost, ClifCost};
pub use fuzz::{build_fuzz_probes, fuzz_equiv, fuzz_equiv_with_bounds, FuzzError, FuzzOutcome};
pub use smt::{
    check_equiv_z3, check_equiv_z3_with_bounds, check_equiv_z3_with_opts, emit_equiv_smt2,
    emit_equiv_smt2_with_bounds, emit_equiv_smt2_with_opts, SmtError, SmtOutcome,
};
