pub mod lower;
pub mod net;
pub mod reduce;

pub use lower::lower_to_inet;
pub use net::{Agent, BinOpKind, Net, NodeId, Port, UnOpKind};
pub use reduce::{
    eval_inet, eval_inet_applied, eval_inet_applied_metrics, eval_inet_metrics, reduce,
    reduce_with_metrics, NetValue, ReduceError, ReduceMetrics,
};
