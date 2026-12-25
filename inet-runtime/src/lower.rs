use crate::net::{Agent, BinOpKind, Net, Port, UnOpKind};
use core_lang::Expr;

struct VarUse {
    consumer_port: Port,
    use_level: i32,
}

/// Deterministically lower a closed Milo-Core v3 `Expr` into an Interaction Net.
pub fn lower_to_inet(expr: &Expr) -> Net {
    let mut net = Net::new();
    let mut env: Vec<Vec<VarUse>> = Vec::new();
    lower_into(&mut net, expr, 0, Net::ROOT_PORT, &mut env);
    net
}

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
        Expr::None(_) => {
            let id = net.alloc(Agent::NoneVal);
            net.connect(Port::principal(id), target);
        }
        Expr::Some(x) => {
            let id = net.alloc(Agent::Some { level });
            net.connect(Port::principal(id), target);
            lower_into(net, x, level, Port::new(id, 1), env);
        }
        Expr::Pair(a, b) => {
            let id = net.alloc(Agent::Pair { level });
            net.connect(Port::principal(id), target);
            lower_into(net, a, level, Port::new(id, 1), env);
            lower_into(net, b, level, Port::new(id, 2), env);
        }
        Expr::Fst(p) => {
            let id = net.alloc(Agent::Proj {
                take_snd: false,
                level,
            });
            net.connect(Port::new(id, 1), target);
            lower_into(net, p, level, Port::principal(id), env);
        }
        Expr::Snd(p) => {
            let id = net.alloc(Agent::Proj {
                take_snd: true,
                level,
            });
            net.connect(Port::new(id, 1), target);
            lower_into(net, p, level, Port::principal(id), env);
        }
        Expr::MatchOpt(opt, none_br, some_fn) => {
            let id = net.alloc(Agent::MatchOpt { level });
            net.connect(Port::new(id, 3), target);
            lower_into(net, opt, level, Port::principal(id), env);
            lower_into(net, none_br, level, Port::new(id, 1), env);
            lower_into(net, some_fn, level, Port::new(id, 2), env);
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
            net.connect(Port::new(app, 2), target);
            lower_into(net, func, level, Port::principal(app), env);
            lower_into(net, arg, level + 1, Port::new(app, 1), env);
        }
        Expr::Neg(a) => lower_unop(net, UnOpKind::Neg, a, level, target, env),
        Expr::Abs(a) => lower_unop(net, UnOpKind::Abs, a, level, target, env),
        Expr::Not(a) => lower_unop(net, UnOpKind::Not, a, level, target, env),
        Expr::VSplat(a) => lower_unop(net, UnOpKind::VSplat, a, level, target, env),
        Expr::VExt0(a) => lower_unop(net, UnOpKind::VExt0, a, level, target, env),
        Expr::VExt1(a) => lower_unop(net, UnOpKind::VExt1, a, level, target, env),
        Expr::Add(a, b) => lower_binop(net, BinOpKind::Add, a, b, level, target, env),
        Expr::Sub(a, b) => lower_binop(net, BinOpKind::Sub, a, b, level, target, env),
        Expr::Mul(a, b) => lower_binop(net, BinOpKind::Mul, a, b, level, target, env),
        Expr::Div(a, b) => lower_binop(net, BinOpKind::Div, a, b, level, target, env),
        Expr::Rem(a, b) => lower_binop(net, BinOpKind::Rem, a, b, level, target, env),
        Expr::BitAnd(a, b) => lower_binop(net, BinOpKind::BitAnd, a, b, level, target, env),
        Expr::BitOr(a, b) => lower_binop(net, BinOpKind::BitOr, a, b, level, target, env),
        Expr::BitXor(a, b) => lower_binop(net, BinOpKind::BitXor, a, b, level, target, env),
        Expr::Shl(a, b) => lower_binop(net, BinOpKind::Shl, a, b, level, target, env),
        Expr::Shr(a, b) => lower_binop(net, BinOpKind::Shr, a, b, level, target, env),
        Expr::Min(a, b) => lower_binop(net, BinOpKind::Min, a, b, level, target, env),
        Expr::Max(a, b) => lower_binop(net, BinOpKind::Max, a, b, level, target, env),
        Expr::Eq(a, b) => lower_binop(net, BinOpKind::Eq, a, b, level, target, env),
        Expr::Ne(a, b) => lower_binop(net, BinOpKind::Ne, a, b, level, target, env),
        Expr::Lt(a, b) => lower_binop(net, BinOpKind::Lt, a, b, level, target, env),
        Expr::Le(a, b) => lower_binop(net, BinOpKind::Le, a, b, level, target, env),
        Expr::VPack(a, b) => lower_binop(net, BinOpKind::VPack, a, b, level, target, env),
        Expr::VAdd(a, b) => lower_binop(net, BinOpKind::VAdd, a, b, level, target, env),
        Expr::VSub(a, b) => lower_binop(net, BinOpKind::VSub, a, b, level, target, env),
        Expr::VMul(a, b) => lower_binop(net, BinOpKind::VMul, a, b, level, target, env),
        Expr::VMin(a, b) => lower_binop(net, BinOpKind::VMin, a, b, level, target, env),
        Expr::VMax(a, b) => lower_binop(net, BinOpKind::VMax, a, b, level, target, env),
        Expr::If(cond, then_br, else_br) => {
            let node = net.alloc(Agent::If { level });
            net.connect(Port::new(node, 3), target);
            lower_into(net, cond, level, Port::principal(node), env);
            lower_into(net, then_br, level, Port::new(node, 1), env);
            lower_into(net, else_br, level, Port::new(node, 2), env);
        }
    }
}

fn lower_unop(
    net: &mut Net,
    op: UnOpKind,
    arg: &Expr,
    level: i32,
    target: Port,
    env: &mut Vec<Vec<VarUse>>,
) {
    let node = net.alloc(Agent::UnOp { op, level });
    net.connect(Port::new(node, 1), target);
    lower_into(net, arg, level, Port::principal(node), env);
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

fn wire_binder_uses(net: &mut Net, bind_port: Port, bind_level: i32, uses: Vec<VarUse>) {
    if uses.is_empty() {
        let era = net.alloc(Agent::Era);
        net.connect(bind_port, Port::principal(era));
        return;
    }

    let mut endpoints: Vec<Port> = uses
        .into_iter()
        .map(|u| wrap_delimiters(net, bind_level, u.use_level, u.consumer_port))
        .collect();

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
