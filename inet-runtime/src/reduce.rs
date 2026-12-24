use crate::lower::lower_to_inet;
use crate::net::{Agent, Net, NodeId, Port};
use core_lang::Expr;
use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Observable normal form value at the root of a reduced Interaction Net.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum NetValue {
    Int(i32),
    Bool(bool),
    /// The reduced net is a function value (unapplied `Lam` at the root).
    Lam,
}

#[derive(Clone, Debug, PartialEq, Eq, Error)]
pub enum ReduceError {
    #[error("out of interaction fuel after {steps} steps")]
    OutOfFuel { steps: usize },

    #[error("unexpected active pair ({left:?}, {right:?}) — ill-typed or corrupted net")]
    InvalidActivePair { left: Agent, right: Agent },

    #[error("non-value agent {agent:?} left at root after normal-form reduction")]
    NonValueRoot { agent: Agent },
}

/// Full execution metrics from Interaction Net reduction (value, time steps, peak space).
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ReduceMetrics {
    pub value: NetValue,
    pub steps: usize,
    pub peak_live_nodes: usize,
}

/// Reduce `net` to normal form, counting exact interaction steps and peak live nodes.
pub fn reduce_with_metrics(net: &mut Net, fuel: usize) -> Result<ReduceMetrics, ReduceError> {
    let mut steps = 0;

    while let Some((a, b)) = net.active_pairs.pop_front() {
        if !net.is_alive(a) || !net.is_alive(b) {
            continue;
        }
        if steps >= fuel {
            return Err(ReduceError::OutOfFuel { steps });
        }
        steps += 1;
        interact(net, a, b)?;
    }

    let root_port = net.root_target();
    let root_agent = net.agent(root_port.node);
    let value = match root_agent {
        Agent::IntVal(n) => NetValue::Int(n),
        Agent::BoolVal(b) => NetValue::Bool(b),
        Agent::Lam { .. } => NetValue::Lam,
        other => return Err(ReduceError::NonValueRoot { agent: other }),
    };

    Ok(ReduceMetrics {
        value,
        steps,
        peak_live_nodes: net.peak_live_node_count(),
    })
}

/// Reduce `net` to normal form, counting exact interaction steps.
///
/// Each active-pair rewrite consumes 1 step and 1 unit of `fuel`.
pub fn reduce(net: &mut Net, fuel: usize) -> Result<(NetValue, usize), ReduceError> {
    let m = reduce_with_metrics(net, fuel)?;
    Ok((m.value, m.steps))
}

/// Lower and reduce a closed expression, returning `(value, interaction_steps)`.
pub fn eval_inet(expr: &Expr, fuel: usize) -> Result<(NetValue, usize), ReduceError> {
    let mut net = lower_to_inet(expr);
    reduce(&mut net, fuel)
}

/// Lower and reduce a closed expression, returning full time + space metrics.
pub fn eval_inet_metrics(expr: &Expr, fuel: usize) -> Result<ReduceMetrics, ReduceError> {
    let mut net = lower_to_inet(expr);
    reduce_with_metrics(&mut net, fuel)
}

/// Apply `expr` to `args`, lower to an Interaction Net, and reduce to normal form.
pub fn eval_inet_applied(
    expr: &Expr,
    args: &[Expr],
    fuel: usize,
) -> Result<(NetValue, usize), ReduceError> {
    let m = eval_inet_applied_metrics(expr, args, fuel)?;
    Ok((m.value, m.steps))
}

/// Apply `expr` to `args`, lower to an Interaction Net, and return full time + space metrics.
pub fn eval_inet_applied_metrics(
    expr: &Expr,
    args: &[Expr],
    fuel: usize,
) -> Result<ReduceMetrics, ReduceError> {
    let mut full = expr.clone();
    for arg in args {
        full = Expr::app(full, arg.clone());
    }
    eval_inet_metrics(&full, fuel)
}

fn interact(net: &mut Net, a: NodeId, b: NodeId) -> Result<(), ReduceError> {
    let ag_a = net.agent(a);
    let ag_b = net.agent(b);

    // 1. Era vs anything
    if matches!(ag_a, Agent::Era) {
        return interact_era(net, a, b, ag_b);
    }
    if matches!(ag_b, Agent::Era) {
        return interact_era(net, b, a, ag_a);
    }

    // 2. Computational active pairs
    match (ag_a, ag_b) {
        (Agent::Lam { level: l1 }, Agent::App { level: l2 }) => {
            debug_assert_eq!(l1, l2, "Lam/App level mismatch: {l1} vs {l2}");
            interact_lam_app(net, a, b);
            return Ok(());
        }
        (Agent::App { level: l2 }, Agent::Lam { level: l1 }) => {
            debug_assert_eq!(l1, l2, "Lam/App level mismatch: {l1} vs {l2}");
            interact_lam_app(net, b, a);
            return Ok(());
        }
        (Agent::IntVal(lhs), Agent::BinOp { op, level }) => {
            interact_int_binop(net, a, b, lhs, op, level);
            return Ok(());
        }
        (Agent::BinOp { op, level }, Agent::IntVal(lhs)) => {
            interact_int_binop(net, b, a, lhs, op, level);
            return Ok(());
        }
        (Agent::IntVal(rhs), Agent::BinOpRhs { op, lhs, .. }) => {
            interact_int_binop_rhs(net, a, b, lhs, rhs, op);
            return Ok(());
        }
        (Agent::BinOpRhs { op, lhs, .. }, Agent::IntVal(rhs)) => {
            interact_int_binop_rhs(net, b, a, lhs, rhs, op);
            return Ok(());
        }
        (Agent::BoolVal(cond), Agent::If { .. }) => {
            interact_bool_if(net, a, b, cond);
            return Ok(());
        }
        (Agent::If { .. }, Agent::BoolVal(cond)) => {
            interact_bool_if(net, b, a, cond);
            return Ok(());
        }
        _ => {}
    }

    // 3. Delimiters (Bracket / Croissant)
    match (ag_a, ag_b) {
        (Agent::Bracket { level: b1 }, Agent::Bracket { level: b2 }) => {
            interact_bracket_bracket(net, a, b, b1, b2);
            return Ok(());
        }
        (Agent::Croissant { level: c1 }, Agent::Croissant { level: c2 }) => {
            interact_croissant_croissant(net, a, b, c1, c2);
            return Ok(());
        }
        (Agent::Bracket { level: b_lvl }, Agent::Croissant { level: c_lvl }) => {
            interact_bracket_croissant(net, a, b, b_lvl, c_lvl);
            return Ok(());
        }
        (Agent::Croissant { level: c_lvl }, Agent::Bracket { level: b_lvl }) => {
            interact_bracket_croissant(net, b, a, b_lvl, c_lvl);
            return Ok(());
        }
        (Agent::Bracket { level: b_lvl }, other) => {
            interact_bracket_other(net, a, b, b_lvl, other);
            return Ok(());
        }
        (other, Agent::Bracket { level: b_lvl }) => {
            interact_bracket_other(net, b, a, b_lvl, other);
            return Ok(());
        }
        (Agent::Croissant { level: c_lvl }, other) => {
            interact_croissant_other(net, a, b, c_lvl, other);
            return Ok(());
        }
        (other, Agent::Croissant { level: c_lvl }) => {
            interact_croissant_other(net, b, a, c_lvl, other);
            return Ok(());
        }
        _ => {}
    }

    // 4. Duplicators (Dup)
    match (ag_a, ag_b) {
        (Agent::Dup { level: d1 }, Agent::Dup { level: d2 }) => {
            interact_dup_dup(net, a, b, d1, d2);
            Ok(())
        }
        (Agent::Dup { level: d_lvl }, other) => {
            interact_dup_other(net, a, b, d_lvl, other);
            Ok(())
        }
        (other, Agent::Dup { level: d_lvl }) => {
            interact_dup_other(net, b, a, d_lvl, other);
            Ok(())
        }
        _ => Err(ReduceError::InvalidActivePair {
            left: ag_a,
            right: ag_b,
        }),
    }
}

fn interact_era(net: &mut Net, era_id: NodeId, other_id: NodeId, other: Agent) -> Result<(), ReduceError> {
    let arity = other.arity();
    let mut nbs = [Port::new(0, 0); 3];
    for s in 0..arity {
        nbs[s as usize] = net.neighbor(Port::new(other_id, s + 1));
    }
    net.free(era_id);
    net.free(other_id);
    for s in 0..arity {
        let e = net.alloc(Agent::Era);
        net.connect(Port::principal(e), nbs[s as usize]);
    }
    Ok(())
}

fn interact_lam_app(net: &mut Net, lam_id: NodeId, app_id: NodeId) {
    let param = net.neighbor(Port::new(lam_id, 1));
    let body = net.neighbor(Port::new(lam_id, 2));
    let arg = net.neighbor(Port::new(app_id, 1));
    let res = net.neighbor(Port::new(app_id, 2));
    net.free(lam_id);
    net.free(app_id);
    net.connect(param, arg);
    net.connect(body, res);
}

fn interact_int_binop(
    net: &mut Net,
    int_id: NodeId,
    binop_id: NodeId,
    lhs: i32,
    op: crate::net::BinOpKind,
    level: i32,
) {
    let rhs = net.neighbor(Port::new(binop_id, 1));
    let res = net.neighbor(Port::new(binop_id, 2));
    net.free(int_id);
    net.free(binop_id);
    let r = net.alloc(Agent::BinOpRhs { op, lhs, level });
    net.connect(Port::principal(r), rhs);
    net.connect(Port::new(r, 1), res);
}

fn interact_int_binop_rhs(
    net: &mut Net,
    int_id: NodeId,
    rhs_id: NodeId,
    lhs: i32,
    rhs: i32,
    op: crate::net::BinOpKind,
) {
    let res = net.neighbor(Port::new(rhs_id, 1));
    net.free(int_id);
    net.free(rhs_id);
    let out = net.alloc(op.apply(lhs, rhs));
    net.connect(Port::principal(out), res);
}

fn interact_bool_if(net: &mut Net, bool_id: NodeId, if_id: NodeId, cond: bool) {
    let then_p = net.neighbor(Port::new(if_id, 1));
    let else_p = net.neighbor(Port::new(if_id, 2));
    let res_p = net.neighbor(Port::new(if_id, 3));
    net.free(bool_id);
    net.free(if_id);
    let era = net.alloc(Agent::Era);
    if cond {
        net.connect(then_p, res_p);
        net.connect(Port::principal(era), else_p);
    } else {
        net.connect(else_p, res_p);
        net.connect(Port::principal(era), then_p);
    }
}

fn interact_bracket_bracket(net: &mut Net, a: NodeId, b: NodeId, b1: i32, b2: i32) {
    let nb1 = net.neighbor(Port::new(a, 1));
    let nb2 = net.neighbor(Port::new(b, 1));
    net.free(a);
    net.free(b);
    if b1 == b2 {
        net.connect(nb1, nb2);
    } else {
        let new_b1 = if b1 >= b2 { b1 + 1 } else { b1 };
        let new_b2 = if b2 >= b1 { b2 + 1 } else { b2 };
        let n1 = net.alloc(Agent::Bracket { level: new_b2 });
        let n2 = net.alloc(Agent::Bracket { level: new_b1 });
        net.connect(Port::principal(n1), nb1);
        net.connect(Port::principal(n2), nb2);
        net.connect(Port::new(n1, 1), Port::new(n2, 1));
    }
}

fn interact_croissant_croissant(net: &mut Net, a: NodeId, b: NodeId, c1: i32, c2: i32) {
    let nb1 = net.neighbor(Port::new(a, 1));
    let nb2 = net.neighbor(Port::new(b, 1));
    net.free(a);
    net.free(b);
    if c1 == c2 {
        net.connect(nb1, nb2);
    } else {
        let new_c1 = if c1 > c2 { c1 - 1 } else { c1 };
        let new_c2 = if c2 > c1 { c2 - 1 } else { c2 };
        let n1 = net.alloc(Agent::Croissant { level: new_c2 });
        let n2 = net.alloc(Agent::Croissant { level: new_c1 });
        net.connect(Port::principal(n1), nb1);
        net.connect(Port::principal(n2), nb2);
        net.connect(Port::new(n1, 1), Port::new(n2, 1));
    }
}

fn interact_bracket_croissant(
    net: &mut Net,
    b_id: NodeId,
    c_id: NodeId,
    b_lvl: i32,
    c_lvl: i32,
) {
    let nb_b = net.neighbor(Port::new(b_id, 1));
    let nb_c = net.neighbor(Port::new(c_id, 1));
    net.free(b_id);
    net.free(c_id);
    if b_lvl == c_lvl {
        net.connect(nb_b, nb_c);
    } else {
        let new_c = if c_lvl >= b_lvl { c_lvl + 1 } else { c_lvl };
        let new_b = if b_lvl > c_lvl { b_lvl - 1 } else { b_lvl };
        let nc = net.alloc(Agent::Croissant { level: new_c });
        let nb = net.alloc(Agent::Bracket { level: new_b });
        net.connect(Port::principal(nc), nb_b);
        net.connect(Port::principal(nb), nb_c);
        net.connect(Port::new(nc, 1), Port::new(nb, 1));
    }
}

fn interact_bracket_other(
    net: &mut Net,
    b_id: NodeId,
    x_id: NodeId,
    b_lvl: i32,
    other: Agent,
) {
    let nb_b = net.neighbor(Port::new(b_id, 1));
    let arity = other.arity();
    let mut x_nbs = [Port::new(0, 0); 3];
    for s in 0..arity {
        x_nbs[s as usize] = net.neighbor(Port::new(x_id, s + 1));
    }
    net.free(b_id);
    net.free(x_id);

    let nx = net.alloc(other.shift_bracket(b_lvl));
    net.connect(Port::principal(nx), nb_b);
    for s in 0..arity {
        let nb = net.alloc(Agent::Bracket { level: b_lvl });
        net.connect(Port::principal(nb), x_nbs[s as usize]);
        net.connect(Port::new(nb, 1), Port::new(nx, s + 1));
    }
}

fn interact_croissant_other(
    net: &mut Net,
    c_id: NodeId,
    x_id: NodeId,
    c_lvl: i32,
    other: Agent,
) {
    let nb_c = net.neighbor(Port::new(c_id, 1));
    let arity = other.arity();
    let mut x_nbs = [Port::new(0, 0); 3];
    for s in 0..arity {
        x_nbs[s as usize] = net.neighbor(Port::new(x_id, s + 1));
    }
    net.free(c_id);
    net.free(x_id);

    let nx = net.alloc(other.shift_croissant(c_lvl));
    net.connect(Port::principal(nx), nb_c);
    for s in 0..arity {
        let nc = net.alloc(Agent::Croissant { level: c_lvl });
        net.connect(Port::principal(nc), x_nbs[s as usize]);
        net.connect(Port::new(nc, 1), Port::new(nx, s + 1));
    }
}

fn interact_dup_dup(net: &mut Net, a: NodeId, b: NodeId, d1: i32, d2: i32) {
    let a1 = net.neighbor(Port::new(a, 1));
    let a2 = net.neighbor(Port::new(a, 2));
    let b1 = net.neighbor(Port::new(b, 1));
    let b2 = net.neighbor(Port::new(b, 2));
    net.free(a);
    net.free(b);
    if d1 == d2 {
        net.connect(a1, b1);
        net.connect(a2, b2);
    } else {
        let c1 = net.alloc(Agent::Dup { level: d2 });
        let c2 = net.alloc(Agent::Dup { level: d2 });
        let e1 = net.alloc(Agent::Dup { level: d1 });
        let e2 = net.alloc(Agent::Dup { level: d1 });
        net.connect(Port::principal(c1), a1);
        net.connect(Port::principal(c2), a2);
        net.connect(Port::principal(e1), b1);
        net.connect(Port::principal(e2), b2);
        net.connect(Port::new(c1, 1), Port::new(e1, 1));
        net.connect(Port::new(c1, 2), Port::new(e2, 1));
        net.connect(Port::new(c2, 1), Port::new(e1, 2));
        net.connect(Port::new(c2, 2), Port::new(e2, 2));
    }
}

fn interact_dup_other(net: &mut Net, dup_id: NodeId, x_id: NodeId, d_lvl: i32, other: Agent) {
    let d1 = net.neighbor(Port::new(dup_id, 1));
    let d2 = net.neighbor(Port::new(dup_id, 2));
    let arity = other.arity();
    let mut x_nbs = [Port::new(0, 0); 3];
    for s in 0..arity {
        x_nbs[s as usize] = net.neighbor(Port::new(x_id, s + 1));
    }
    net.free(dup_id);
    net.free(x_id);

    let x1 = net.alloc(other);
    let x2 = net.alloc(other);
    net.connect(Port::principal(x1), d1);
    net.connect(Port::principal(x2), d2);

    for s in 0..arity {
        let nd = net.alloc(Agent::Dup { level: d_lvl });
        net.connect(Port::principal(nd), x_nbs[s as usize]);
        net.connect(Port::new(nd, 1), Port::new(x1, s + 1));
        net.connect(Port::new(nd, 2), Port::new(x2, s + 1));
    }
}
