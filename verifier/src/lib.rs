pub mod baseline;
pub mod fuzz;
pub mod smt;

pub use baseline::{egg_superoptimize, mcmc_superoptimize, BaselineResult};
pub use fuzz::{build_fuzz_probes, fuzz_equiv, FuzzError, FuzzOutcome};
pub use smt::{check_equiv_z3, emit_equiv_smt2, SmtError, SmtOutcome};
