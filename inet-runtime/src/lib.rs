pub mod lower;
pub mod net;
pub mod reduce;

pub use lower::lower_to_inet;
pub use net::{Agent, BinOpKind, Net, NodeId, Port};
pub use reduce::{eval_inet, eval_inet_applied, reduce, NetValue, ReduceError};
