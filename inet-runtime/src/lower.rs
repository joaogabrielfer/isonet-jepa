use crate::net::{Agent, BinOpKind, Net, Port};
use core_lang::Expr;

/// A recorded usage site of a De Bruijn variable during AST lowering.
struct VarUse {
    consumer_port: Port,
    use_level: i32,
}

/// Deterministically lower a closed `core_lang::Expr` into an Interaction Net.
///
/// Automatically inserts `Era` for unused variables, balanced `Dup` trees for shared
/// variables, and Lamping/Asperti `Croissant`/`Bracket` level delimiters so higher-order
/// sharing reduces soundly and confluently.
pub fn lower_to_inet(expr: &Expr) -> Net {
    let mut net = Net::new();
    let mut env: Vec<Vec<VarUse>> = Vec::new();
    lower_into(&mut net, expr, 0, Net::ROOT_PORT, &mut env);
    net
}

/// Lower `expr` at box depth `level`, wiring its output value port directly to `target`.
fn lower_into(
    net: &mut Net,
    expr: &Expr,
    level: i32,
    target: Port,
    env: &mut Vec<Vec<VarUse>>,
) {
    match expr {
        Expr::Var(idx) => {
            let slot = env
                .len()
                .checked_sub(1 + (*idx as usize))
                .expect("cannot lower open expression with unbound De Bruijn variable");
            env[slot].push(VarUse {
                consumer_port: target,
                use_level: level,
            });
        }
        Expr::Int(n) => {
            let id = net.alloc(Agent::IntVal(*n));
            net.connect(Port::principal(id), target);
        }
        Expr::Bool(b) => {
            let id = net.alloc(Agent::BoolVal(*b));
            net.connect(Port::principal(id), target);
        }
        Expr::Lam(_, body) => {
            let lam = net.alloc(Agent::Lam { level });
            net.connect(Port::principal(lam), target);

            env.push(Vec::new());
            lower_into(net, body, level, Port::new(lam, 2), env);
            let uses = env.pop().expect("balanced env stack");

            wire_binder_uses(net, Port::new(lam, 1), level, uses);
        }
        Expr::App(func, arg) => {
            let app = net.alloc(Agent::App { level });
            // Result wire of App connects to `target`.
            net.connect(Port::new(app, 2), target);
            // Function expression connects to App.p0 (at same box level).
            lower_into(net, func, level, Port::principal(app), env);
            // Argument expression enters a new `!`-box (`level + 1`) and connects to App.aux1.
            lower_into(net, arg, level + 1, Port::new(app, 1), env);
        }
        Expr::Add(a, b) => lower_binop(net, BinOpKind::Add, a, b, level, target, env),
        Expr::Sub(a, b) => lower_binop(net, BinOpKind::Sub, a, b, level, target, env),
        Expr::Eq(a, b) => lower_binop(net, BinOpKind::Eq, a, b, level, target, env),
        Expr::Lt(a, b) => lower_binop(net, BinOpKind::Lt, a, b, level, target, env),
        Expr::If(cond, then_br, else_br) => {
            let node = net.alloc(Agent::If { level });
            net.connect(Port::new(node, 3), target);
            lower_into(net, cond, level, Port::principal(node), env);
            lower_into(net, then_br, level, Port::new(node, 1), env);
            lower_into(net, else_br, level, Port::new(node, 2), env);
        }
    }
}

fn lower_binop(
    net: &mut Net,
    op: BinOpKind,
    lhs: &Expr,
    rhs: &Expr,
    level: i32,
    target: Port,
    env: &mut Vec<Vec<VarUse>>,
) {
    let node = net.alloc(Agent::BinOp { op, level });
    net.connect(Port::new(node, 2), target);
    lower_into(net, lhs, level, Port::principal(node), env);
    lower_into(net, rhs, level, Port::new(node, 1), env);
}

/// Wire a `Lam` parameter port (`bind_port`) at `bind_level` to all recorded variable uses.
///
/// The argument arriving at `bind_port` is inside an `App` argument box at `bind_level + 1`:
/// - If `use_level == bind_level`, insert 1 `Croissant(bind_level)` to shift `> bind_level` by `-1`.
/// - If `use_level == bind_level + 1`, wire directly (already at `use_level`).
/// - If `use_level > bind_level + 1`, insert `(use_level - bind_level - 1)` `Bracket(bind_level)`s.
fn wire_binder_uses(net: &mut Net, bind_port: Port, bind_level: i32, uses: Vec<VarUse>) {
    if uses.is_empty() {
        let era = net.alloc(Agent::Era);
        net.connect(bind_port, Port::principal(era));
        return;
    }

    // Wrap each use site with its exact level-alignment delimiter chain, returning the
    // upstream port facing `bind_port`.
    let mut endpoints: Vec<Port> = uses
        .into_iter()
        .map(|u| wrap_delimiters(net, bind_level, u.use_level, u.consumer_port))
        .collect();

    // Build a balanced binary tree of `Dup { level: bind_level }` nodes over `endpoints`.
    while endpoints.len() > 1 {
        let mut next = Vec::with_capacity(endpoints.len().div_ceil(2));
        let mut iter = endpoints.into_iter();
        while let Some(left) = iter.next() {
            if let Some(right) = iter.next() {
                let dup = net.alloc(Agent::Dup { level: bind_level });
                net.connect(Port::new(dup, 1), left);
                net.connect(Port::new(dup, 2), right);
                next.push(Port::principal(dup));
            } else {
                next.push(left);
            }
        }
        endpoints = next;
    }

    net.connect(bind_port, endpoints[0]);
}

fn wrap_delimiters(net: &mut Net, bind_level: i32, use_level: i32, consumer: Port) -> Port {
    debug_assert!(use_level >= bind_level);
    let delta = use_level - (bind_level + 1);
    if delta == -1 {
        let c = net.alloc(Agent::Croissant { level: bind_level });
        net.connect(Port::new(c, 1), consumer);
        Port::principal(c)
    } else if delta == 0 {
        consumer
    } else {
        let mut upstream = consumer;
        for _ in 0..delta {
            let b = net.alloc(Agent::Bracket { level: bind_level });
            net.connect(Port::new(b, 1), upstream);
            upstream = Port::principal(b);
        }
        upstream
    }
}
