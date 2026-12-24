use crate::lower::lower_to_inet;
use crate::net::{Agent, BinOpKind, Net, NodeId, Port, UnOpKind};
use core_lang::Expr;
use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Observable normal form value at the root of a reduced Milo-Core Interaction Net.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum NetValue {
    Int(i64),
    Bool(bool),
    Vec2(i64, i64),
    Pair(Box<NetValue>, Box<NetValue>),
    Option(Option<Box<NetValue>>),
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

/// 3-axis execution metrics from Interaction Net reduction:
///   - `steps`: Cranelift-calibrated weighted execution cost (time; SIMD=1, Add=2, Mul=4)
///   - `peak_live_nodes`: Peak simultaneously live net nodes (working-set space)
///   - `dup_count`: Exact number of `Dup` interactions executed (copy/linearity cost for manual memory!)
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ReduceMetrics {
    pub value: NetValue,
    pub steps: usize,
    pub raw_interactions: usize,
    pub peak_live_nodes: usize,
    pub dup_count: usize,
}

pub fn reduce_with_metrics(net: &mut Net, fuel: usize) -> Result<ReduceMetrics, ReduceError> {
    let mut raw_interactions = 0usize;
    let mut weighted_steps = 0usize;
    let mut dup_count = 0usize;

    while let Some((a, b)) = net.active_pairs.pop_front() {
        if !net.is_alive(a) || !net.is_alive(b) {
            continue;
        }
        if raw_interactions >= fuel {
            return Err(ReduceError::OutOfFuel {
                steps: raw_interactions,
            });
        }
        raw_interactions += 1;
        let (cost, is_dup) = interact(net, a, b)?;
        weighted_steps += cost;
        if is_dup {
            dup_count += 1;
        }
    }

    let value = read_value(net, net.root_target())?;
    Ok(ReduceMetrics {
        value,
        steps: weighted_steps,
        raw_interactions,
        peak_live_nodes: net.peak_live_node_count(),
        dup_count,
    })
}

fn read_value(net: &Net, port: Port) -> Result<NetValue, ReduceError> {
    let id = port.node;
    match net.agent(id) {
        Agent::IntVal(n) => Ok(NetValue::Int(n)),
        Agent::BoolVal(b) => Ok(NetValue::Bool(b)),
        Agent::Vec2Val(a, b) => Ok(NetValue::Vec2(a, b)),
        Agent::NoneVal => Ok(NetValue::Option(None)),
        Agent::Some { .. } => {
            let inner = read_value(net, net.neighbor(Port::new(id, 1)))?;
            Ok(NetValue::Option(Some(Box::new(inner))))
        }
        Agent::Pair { .. } => {
            let a = read_value(net, net.neighbor(Port::new(id, 1)))?;
            let b = read_value(net, net.neighbor(Port::new(id, 2)))?;
            Ok(NetValue::Pair(Box::new(a), Box::new(b)))
        }
        Agent::Lam { .. } => Ok(NetValue::Lam),
        other => Err(ReduceError::NonValueRoot { agent: other }),
    }
}

pub fn reduce(net: &mut Net, fuel: usize) -> Result<(NetValue, usize), ReduceError> {
    let m = reduce_with_metrics(net, fuel)?;
    Ok((m.value, m.steps))
}

pub fn eval_inet(expr: &Expr, fuel: usize) -> Result<(NetValue, usize), ReduceError> {
    let mut net = lower_to_inet(expr);
    reduce(&mut net, fuel)
}

pub fn eval_inet_metrics(expr: &Expr, fuel: usize) -> Result<ReduceMetrics, ReduceError> {
    let mut net = lower_to_inet(expr);
    reduce_with_metrics(&mut net, fuel)
}

pub fn eval_inet_applied(
    expr: &Expr,
    args: &[Expr],
    fuel: usize,
) -> Result<(NetValue, usize), ReduceError> {
    let m = eval_inet_applied_metrics(expr, args, fuel)?;
    Ok((m.value, m.steps))
}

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

/// Execute one active pair, returning `(weighted_cost, was_dup_interaction)`.
fn interact(net: &mut Net, a: NodeId, b: NodeId) -> Result<(usize, bool), ReduceError> {
    let ag_a = net.agent(a);
    let ag_b = net.agent(b);

    // 1. Era vs anything (cost 1)
    if matches!(ag_a, Agent::Era) {
        interact_era(net, a, b, ag_b);
        return Ok((1, false));
    }
    if matches!(ag_b, Agent::Era) {
        interact_era(net, b, a, ag_a);
        return Ok((1, false));
    }

    // 2. Computational active pairs
    match (ag_a, ag_b) {
        (Agent::Lam { level: l1 }, Agent::App { level: l2 }) => {
            debug_assert_eq!(l1, l2, "Lam/App level mismatch: {l1} vs {l2}");
            interact_lam_app(net, a, b);
            return Ok((3, false));
        }
        (Agent::App { level: l2 }, Agent::Lam { level: l1 }) => {
            debug_assert_eq!(l1, l2, "Lam/App level mismatch: {l1} vs {l2}");
            interact_lam_app(net, b, a);
            return Ok((3, false));
        }
        (Agent::UnOp { op, .. }, val @ (Agent::IntVal(_) | Agent::BoolVal(_) | Agent::Vec2Val(_, _))) => {
            let cost = interact_unop(net, a, b, op, val)?;
            return Ok((cost, false));
        }
        (val @ (Agent::IntVal(_) | Agent::BoolVal(_) | Agent::Vec2Val(_, _)), Agent::UnOp { op, .. }) => {
            let cost = interact_unop(net, b, a, op, val)?;
            return Ok((cost, false));
        }
        (Agent::IntVal(lhs), Agent::BinOp { op, level }) => {
            interact_int_binop(net, a, b, lhs, op, level);
            return Ok((0, false)); // charge full Cranelift-calibrated op weight on completion
        }
        (Agent::BinOp { op, level }, Agent::IntVal(lhs)) => {
            interact_int_binop(net, b, a, lhs, op, level);
            return Ok((0, false));
        }
        (Agent::Vec2Val(l0, l1), Agent::BinOp { op, level }) => {
            interact_vec2_binop(net, a, b, (l0, l1), op, level);
            return Ok((0, false));
        }
        (Agent::BinOp { op, level }, Agent::Vec2Val(l0, l1)) => {
            interact_vec2_binop(net, b, a, (l0, l1), op, level);
            return Ok((0, false));
        }
        (Agent::IntVal(rhs), Agent::BinOpIntRhs { op, lhs, .. }) => {
            let cost = interact_int_binop_rhs(net, a, b, lhs, rhs, op)?;
            return Ok((cost, false));
        }
        (Agent::BinOpIntRhs { op, lhs, .. }, Agent::IntVal(rhs)) => {
            let cost = interact_int_binop_rhs(net, b, a, lhs, rhs, op)?;
            return Ok((cost, false));
        }
        (Agent::Vec2Val(r0, r1), Agent::BinOpVec2Rhs { op, lhs, .. }) => {
            let cost = interact_vec2_binop_rhs(net, a, b, lhs, (r0, r1), op)?;
            return Ok((cost, false));
        }
        (Agent::BinOpVec2Rhs { op, lhs, .. }, Agent::Vec2Val(r0, r1)) => {
            let cost = interact_vec2_binop_rhs(net, b, a, lhs, (r0, r1), op)?;
            return Ok((cost, false));
        }
        (Agent::BoolVal(cond), Agent::If { .. }) => {
            interact_bool_if(net, a, b, cond);
            return Ok((2, false));
        }
        (Agent::If { .. }, Agent::BoolVal(cond)) => {
            interact_bool_if(net, b, a, cond);
            return Ok((2, false));
        }
        // Algebraic data: Pair <-> Proj
        (Agent::Pair { .. }, Agent::Proj { take_snd, .. }) => {
            interact_pair_proj(net, a, b, take_snd);
            return Ok((2, false));
        }
        (Agent::Proj { take_snd, .. }, Agent::Pair { .. }) => {
            interact_pair_proj(net, b, a, take_snd);
            return Ok((2, false));
        }
        // Algebraic data: None / Some <-> MatchOpt
        (Agent::NoneVal, Agent::MatchOpt { .. }) => {
            interact_none_match(net, a, b);
            return Ok((2, false));
        }
        (Agent::MatchOpt { .. }, Agent::NoneVal) => {
            interact_none_match(net, b, a);
            return Ok((2, false));
        }
        (Agent::Some { .. }, Agent::MatchOpt { level }) => {
            interact_some_match(net, a, b, level);
            return Ok((3, false));
        }
        (Agent::MatchOpt { level }, Agent::Some { .. }) => {
            interact_some_match(net, b, a, level);
            return Ok((3, false));
        }
        _ => {}
    }

    // 3. Delimiters (Bracket / Croissant — structural bookkeeping cost 1)
    match (ag_a, ag_b) {
        (Agent::Bracket { level: b1 }, Agent::Bracket { level: b2 }) => {
            interact_bracket_bracket(net, a, b, b1, b2);
            return Ok((1, false));
        }
        (Agent::Croissant { level: c1 }, Agent::Croissant { level: c2 }) => {
            interact_croissant_croissant(net, a, b, c1, c2);
            return Ok((1, false));
        }
        (Agent::Bracket { level: b_lvl }, Agent::Croissant { level: c_lvl }) => {
            interact_bracket_croissant(net, a, b, b_lvl, c_lvl);
            return Ok((1, false));
        }
        (Agent::Croissant { level: c_lvl }, Agent::Bracket { level: b_lvl }) => {
            interact_bracket_croissant(net, b, a, b_lvl, c_lvl);
            return Ok((1, false));
        }
        (Agent::Bracket { level: b_lvl }, other) => {
            interact_bracket_other(net, a, b, b_lvl, other);
            return Ok((1, false));
        }
        (other, Agent::Bracket { level: b_lvl }) => {
            interact_bracket_other(net, b, a, b_lvl, other);
            return Ok((1, false));
        }
        (Agent::Croissant { level: c_lvl }, other) => {
            interact_croissant_other(net, a, b, c_lvl, other);
            return Ok((1, false));
        }
        (other, Agent::Croissant { level: c_lvl }) => {
            interact_croissant_other(net, b, a, c_lvl, other);
            return Ok((1, false));
        }
        _ => {}
    }

    // 4. Duplicators (Dup — tracked in `dup_count` for linearity / manual-memory optimization!)
    match (ag_a, ag_b) {
        (Agent::Dup { level: d1 }, Agent::Dup { level: d2 }) => {
            interact_dup_dup(net, a, b, d1, d2);
            Ok((1, true))
        }
        (Agent::Dup { level: d_lvl }, other) => {
            interact_dup_other(net, a, b, d_lvl, other);
            Ok((1, true))
        }
        (other, Agent::Dup { level: d_lvl }) => {
            interact_dup_other(net, b, a, d_lvl, other);
            Ok((1, true))
        }
        _ => Err(ReduceError::InvalidActivePair {
            left: ag_a,
            right: ag_b,
        }),
    }
}

fn interact_era(net: &mut Net, era_id: NodeId, other_id: NodeId, other: Agent) {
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

fn interact_unop(
    net: &mut Net,
    unop_id: NodeId,
    val_id: NodeId,
    op: UnOpKind,
    val: Agent,
) -> Result<usize, ReduceError> {
    let out_ag = op.apply(val).ok_or(ReduceError::InvalidActivePair {
        left: Agent::UnOp { op, level: 0 },
        right: val,
    })?;
    let res = net.neighbor(Port::new(unop_id, 1));
    net.free(unop_id);
    net.free(val_id);
    let out = net.alloc(out_ag);
    net.connect(Port::principal(out), res);
    Ok(op.cost_weight())
}

fn interact_int_binop(
    net: &mut Net,
    int_id: NodeId,
    binop_id: NodeId,
    lhs: i64,
    op: BinOpKind,
    level: i32,
) {
    let rhs = net.neighbor(Port::new(binop_id, 1));
    let res = net.neighbor(Port::new(binop_id, 2));
    net.free(int_id);
    net.free(binop_id);
    let r = net.alloc(Agent::BinOpIntRhs { op, lhs, level });
    net.connect(Port::principal(r), rhs);
    net.connect(Port::new(r, 1), res);
}

fn interact_vec2_binop(
    net: &mut Net,
    vec_id: NodeId,
    binop_id: NodeId,
    lhs: (i64, i64),
    op: BinOpKind,
    level: i32,
) {
    let rhs = net.neighbor(Port::new(binop_id, 1));
    let res = net.neighbor(Port::new(binop_id, 2));
    net.free(vec_id);
    net.free(binop_id);
    let r = net.alloc(Agent::BinOpVec2Rhs { op, lhs, level });
    net.connect(Port::principal(r), rhs);
    net.connect(Port::new(r, 1), res);
}

fn interact_int_binop_rhs(
    net: &mut Net,
    int_id: NodeId,
    rhs_id: NodeId,
    lhs: i64,
    rhs: i64,
    op: BinOpKind,
) -> Result<usize, ReduceError> {
    let out_ag = op.apply_int(lhs, rhs).ok_or(ReduceError::InvalidActivePair {
        left: Agent::IntVal(rhs),
        right: Agent::BinOpIntRhs { op, lhs, level: 0 },
    })?;
    let res = net.neighbor(Port::new(rhs_id, 1));
    net.free(int_id);
    net.free(rhs_id);
    let out = net.alloc(out_ag);
    net.connect(Port::principal(out), res);
    Ok(op.cost_weight())
}

fn interact_vec2_binop_rhs(
    net: &mut Net,
    vec_id: NodeId,
    rhs_id: NodeId,
    lhs: (i64, i64),
    rhs: (i64, i64),
    op: BinOpKind,
) -> Result<usize, ReduceError> {
    let out_ag = op.apply_vec2(lhs, rhs).ok_or(ReduceError::InvalidActivePair {
        left: Agent::Vec2Val(rhs.0, rhs.1),
        right: Agent::BinOpVec2Rhs { op, lhs, level: 0 },
    })?;
    let res = net.neighbor(Port::new(rhs_id, 1));
    net.free(vec_id);
    net.free(rhs_id);
    let out = net.alloc(out_ag);
    net.connect(Port::principal(out), res);
    Ok(op.cost_weight())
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

fn interact_pair_proj(net: &mut Net, pair_id: NodeId, proj_id: NodeId, take_snd: bool) {
    let fst_p = net.neighbor(Port::new(pair_id, 1));
    let snd_p = net.neighbor(Port::new(pair_id, 2));
    let res_p = net.neighbor(Port::new(proj_id, 1));
    net.free(pair_id);
    net.free(proj_id);
    let era = net.alloc(Agent::Era);
    if take_snd {
        net.connect(snd_p, res_p);
        net.connect(Port::principal(era), fst_p);
    } else {
        net.connect(fst_p, res_p);
        net.connect(Port::principal(era), snd_p);
    }
}

fn interact_none_match(net: &mut Net, none_id: NodeId, match_id: NodeId) {
    let none_br = net.neighbor(Port::new(match_id, 1));
    let some_fn = net.neighbor(Port::new(match_id, 2));
    let res_p = net.neighbor(Port::new(match_id, 3));
    net.free(none_id);
    net.free(match_id);
    let era = net.alloc(Agent::Era);
    net.connect(none_br, res_p);
    net.connect(Port::principal(era), some_fn);
}

fn interact_some_match(net: &mut Net, some_id: NodeId, match_id: NodeId, level: i32) {
    let payload = net.neighbor(Port::new(some_id, 1));
    let none_br = net.neighbor(Port::new(match_id, 1));
    let some_fn = net.neighbor(Port::new(match_id, 2));
    let res_p = net.neighbor(Port::new(match_id, 3));
    net.free(some_id);
    net.free(match_id);

    // Erase unused none branch
    let era = net.alloc(Agent::Era);
    net.connect(Port::principal(era), none_br);

    // Promote payload by +1 via `Bracket(level)` so it enters `App(level)`'s arg box soundly
    let brk = net.alloc(Agent::Bracket { level });
    let app = net.alloc(Agent::App { level });
    net.connect(Port::principal(brk), payload);
    net.connect(Port::new(brk, 1), Port::new(app, 1));
    net.connect(Port::principal(app), some_fn);
    net.connect(Port::new(app, 2), res_p);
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
