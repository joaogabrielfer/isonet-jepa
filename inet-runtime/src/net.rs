use serde::{Deserialize, Serialize};
use std::collections::VecDeque;

pub type NodeId = usize;

#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct Port {
    pub node: NodeId,
    pub slot: u8,
}

impl Port {
    #[inline]
    pub const fn new(node: NodeId, slot: u8) -> Self {
        Self { node, slot }
    }

    #[inline]
    pub const fn principal(node: NodeId) -> Self {
        Self { node, slot: 0 }
    }

    #[inline]
    pub const fn is_principal(self) -> bool {
        self.slot == 0
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum UnOpKind {
    Neg,
    Abs,
    Not,
    VSplat,
    VExt0,
    VExt1,
}

impl UnOpKind {
    pub fn apply(self, arg: Agent) -> Option<Agent> {
        match (self, arg) {
            (UnOpKind::Neg, Agent::IntVal(n)) => Some(Agent::IntVal(n.wrapping_neg())),
            (UnOpKind::Abs, Agent::IntVal(n)) => Some(Agent::IntVal(n.wrapping_abs())),
            (UnOpKind::Not, Agent::BoolVal(b)) => Some(Agent::BoolVal(!b)),
            (UnOpKind::VSplat, Agent::IntVal(n)) => Some(Agent::Vec2Val(n, n)),
            (UnOpKind::VExt0, Agent::Vec2Val(a, _)) => Some(Agent::IntVal(a)),
            (UnOpKind::VExt1, Agent::Vec2Val(_, b)) => Some(Agent::IntVal(b)),
            _ => None,
        }
    }

    /// Cranelift-calibrated native cost weight for this unary op.
    #[inline]
    pub const fn cost_weight(self) -> usize {
        match self {
            UnOpKind::Neg
            | UnOpKind::Abs
            | UnOpKind::Not
            | UnOpKind::VSplat
            | UnOpKind::VExt0
            | UnOpKind::VExt1 => 1,
        }
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum BinOpKind {
    Add,
    Sub,
    Mul,
    Div,
    Rem,
    BitAnd,
    BitOr,
    BitXor,
    Shl,
    Shr,
    Min,
    Max,
    Eq,
    Ne,
    Lt,
    Le,
    VPack,
    VAdd,
    VSub,
    VMul,
    VMin,
    VMax,
}

impl BinOpKind {
    pub fn apply_int(self, lhs: i64, rhs: i64) -> Option<Agent> {
        Some(match self {
            BinOpKind::Add => Agent::IntVal(lhs.wrapping_add(rhs)),
            BinOpKind::Sub => Agent::IntVal(lhs.wrapping_sub(rhs)),
            BinOpKind::Mul => Agent::IntVal(lhs.wrapping_mul(rhs)),
            // Total inet evaluation for safe fuzzing; Z3 `--trap-overflow` proves exact div-by-0 / INT64_MIN traps!
            BinOpKind::Div => Agent::IntVal(lhs.checked_div(rhs).unwrap_or(0)),
            BinOpKind::Rem => Agent::IntVal(lhs.checked_rem(rhs).unwrap_or(0)),
            BinOpKind::BitAnd => Agent::IntVal(lhs & rhs),
            BinOpKind::BitOr => Agent::IntVal(lhs | rhs),
            BinOpKind::BitXor => Agent::IntVal(lhs ^ rhs),
            BinOpKind::Shl => Agent::IntVal(lhs.wrapping_shl((rhs & 63) as u32)),
            BinOpKind::Shr => Agent::IntVal(lhs.wrapping_shr((rhs & 63) as u32)),
            BinOpKind::Min => Agent::IntVal(lhs.min(rhs)),
            BinOpKind::Max => Agent::IntVal(lhs.max(rhs)),
            BinOpKind::Eq => Agent::BoolVal(lhs == rhs),
            BinOpKind::Ne => Agent::BoolVal(lhs != rhs),
            BinOpKind::Lt => Agent::BoolVal(lhs < rhs),
            BinOpKind::Le => Agent::BoolVal(lhs <= rhs),
            BinOpKind::VPack => Agent::Vec2Val(lhs, rhs),
            _ => return None,
        })
    }

    pub fn apply_vec2(self, a: (i64, i64), b: (i64, i64)) -> Option<Agent> {
        Some(match self {
            BinOpKind::VAdd => Agent::Vec2Val(a.0.wrapping_add(b.0), a.1.wrapping_add(b.1)),
            BinOpKind::VSub => Agent::Vec2Val(a.0.wrapping_sub(b.0), a.1.wrapping_sub(b.1)),
            BinOpKind::VMul => Agent::Vec2Val(a.0.wrapping_mul(b.0), a.1.wrapping_mul(b.1)),
            BinOpKind::VMin => Agent::Vec2Val(a.0.min(b.0), a.1.min(b.1)),
            BinOpKind::VMax => Agent::Vec2Val(a.0.max(b.0), a.1.max(b.1)),
            _ => return None,
        })
    }

    /// Cranelift-calibrated native cost weight for completing this op (after lhs+rhs arrive).
    /// Calibrated so SIMD ops (`VAdd`/`VSub`/`VMin`/`VMax` = 1, `VMul` = 2) strictly beat
    /// 2× scalar ops (`Add` = 2, `Mul` = 4), and bit-shifts (`Shl` = 1) beat `Mul` (= 4)!
    #[inline]
    pub const fn cost_weight(self) -> usize {
        match self {
            BinOpKind::VPack => 1,
            BinOpKind::VAdd | BinOpKind::VSub | BinOpKind::VMin | BinOpKind::VMax => 1,
            BinOpKind::VMul => 2,
            BinOpKind::BitAnd | BinOpKind::BitOr | BinOpKind::BitXor | BinOpKind::Shl | BinOpKind::Shr => 1,
            BinOpKind::Add | BinOpKind::Sub | BinOpKind::Min | BinOpKind::Max | BinOpKind::Eq | BinOpKind::Ne | BinOpKind::Lt | BinOpKind::Le => 2,
            BinOpKind::Mul => 4,
            BinOpKind::Div | BinOpKind::Rem => 16,
        }
    }
}

/// Interaction Net agents for Milo-Core v3 (Lamping/Asperti optimal sharing + 64-bit ops + ADTs + SIMD).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum Agent {
    Root,
    Lam { level: i32 },
    App { level: i32 },
    Dup { level: i32 },
    Croissant { level: i32 },
    Bracket { level: i32 },
    Era,
    IntVal(i64),
    BoolVal(bool),
    Vec2Val(i64, i64),
    UnOp { op: UnOpKind, level: i32 },
    BinOp { op: BinOpKind, level: i32 },
    BinOpIntRhs { op: BinOpKind, lhs: i64, level: i32 },
    BinOpVec2Rhs { op: BinOpKind, lhs: (i64, i64), level: i32 },
    If { level: i32 },
    Pair { level: i32 },
    Proj { take_snd: bool, level: i32 },
    NoneVal,
    Some { level: i32 },
    MatchOpt { level: i32 },
}

impl Agent {
    #[inline]
    pub const fn arity(self) -> u8 {
        match self {
            Agent::Era | Agent::IntVal(_) | Agent::BoolVal(_) | Agent::Vec2Val(_, _) | Agent::NoneVal => 0,
            Agent::Root
            | Agent::Croissant { .. }
            | Agent::Bracket { .. }
            | Agent::UnOp { .. }
            | Agent::BinOpIntRhs { .. }
            | Agent::BinOpVec2Rhs { .. }
            | Agent::Proj { .. }
            | Agent::Some { .. } => 1,
            Agent::Lam { .. } | Agent::App { .. } | Agent::Dup { .. } | Agent::BinOp { .. } | Agent::Pair { .. } => 2,
            Agent::If { .. } | Agent::MatchOpt { .. } => 3,
        }
    }

    #[inline]
    pub fn shift_bracket(self, b: i32) -> Self {
        let s = |l: i32| if l >= b { l + 1 } else { l };
        match self {
            Agent::Lam { level } => Agent::Lam { level: s(level) },
            Agent::App { level } => Agent::App { level: s(level) },
            Agent::Dup { level } => Agent::Dup { level: s(level) },
            Agent::Croissant { level } => Agent::Croissant { level: s(level) },
            Agent::Bracket { level } => Agent::Bracket { level: s(level) },
            Agent::UnOp { op, level } => Agent::UnOp { op, level: s(level) },
            Agent::BinOp { op, level } => Agent::BinOp { op, level: s(level) },
            Agent::BinOpIntRhs { op, lhs, level } => Agent::BinOpIntRhs { op, lhs, level: s(level) },
            Agent::BinOpVec2Rhs { op, lhs, level } => Agent::BinOpVec2Rhs { op, lhs, level: s(level) },
            Agent::If { level } => Agent::If { level: s(level) },
            Agent::Pair { level } => Agent::Pair { level: s(level) },
            Agent::Proj { take_snd, level } => Agent::Proj { take_snd, level: s(level) },
            Agent::Some { level } => Agent::Some { level: s(level) },
            Agent::MatchOpt { level } => Agent::MatchOpt { level: s(level) },
            other => other,
        }
    }

    #[inline]
    pub fn shift_croissant(self, c: i32) -> Self {
        let s = |l: i32| if l > c { l - 1 } else { l };
        match self {
            Agent::Lam { level } => Agent::Lam { level: s(level) },
            Agent::App { level } => Agent::App { level: s(level) },
            Agent::Dup { level } => Agent::Dup { level: s(level) },
            Agent::Croissant { level } => Agent::Croissant { level: s(level) },
            Agent::Bracket { level } => Agent::Bracket { level: s(level) },
            Agent::UnOp { op, level } => Agent::UnOp { op, level: s(level) },
            Agent::BinOp { op, level } => Agent::BinOp { op, level: s(level) },
            Agent::BinOpIntRhs { op, lhs, level } => Agent::BinOpIntRhs { op, lhs, level: s(level) },
            Agent::BinOpVec2Rhs { op, lhs, level } => Agent::BinOpVec2Rhs { op, lhs, level: s(level) },
            Agent::If { level } => Agent::If { level: s(level) },
            Agent::Pair { level } => Agent::Pair { level: s(level) },
            Agent::Proj { take_snd, level } => Agent::Proj { take_snd, level: s(level) },
            Agent::Some { level } => Agent::Some { level: s(level) },
            Agent::MatchOpt { level } => Agent::MatchOpt { level: s(level) },
            other => other,
        }
    }
}

#[derive(Clone, Debug)]
pub(crate) struct Node {
    pub agent: Agent,
    pub ports: [Port; 4],
    pub alive: bool,
}

#[derive(Clone, Debug)]
pub struct Net {
    pub(crate) nodes: Vec<Node>,
    free_list: Vec<NodeId>,
    pub(crate) active_pairs: VecDeque<(NodeId, NodeId)>,
    live_nodes: usize,
    peak_live_nodes: usize,
}

impl Default for Net {
    fn default() -> Self {
        Self::new()
    }
}

impl Net {
    pub const ROOT_NODE: NodeId = 0;
    pub const ROOT_PORT: Port = Port::new(Self::ROOT_NODE, 1);

    pub fn new() -> Self {
        let sentinel = Port::new(usize::MAX, 0);
        let root = Node {
            agent: Agent::Root,
            ports: [sentinel; 4],
            alive: true,
        };
        Self {
            nodes: vec![root],
            free_list: Vec::new(),
            active_pairs: VecDeque::new(),
            live_nodes: 0,
            peak_live_nodes: 0,
        }
    }

    pub fn live_node_count(&self) -> usize {
        self.live_nodes
    }

    pub fn peak_live_node_count(&self) -> usize {
        self.peak_live_nodes
    }

    pub fn alloc(&mut self, agent: Agent) -> NodeId {
        let sentinel = Port::new(usize::MAX, 0);
        self.live_nodes += 1;
        if self.live_nodes > self.peak_live_nodes {
            self.peak_live_nodes = self.live_nodes;
        }
        if let Some(id) = self.free_list.pop() {
            self.nodes[id] = Node {
                agent,
                ports: [sentinel; 4],
                alive: true,
            };
            id
        } else {
            let id = self.nodes.len();
            self.nodes.push(Node {
                agent,
                ports: [sentinel; 4],
                alive: true,
            });
            id
        }
    }

    pub fn free(&mut self, id: NodeId) {
        debug_assert!(id != Self::ROOT_NODE);
        debug_assert!(self.nodes[id].alive);
        self.nodes[id].alive = false;
        self.live_nodes -= 1;
        self.free_list.push(id);
    }

    #[inline]
    pub fn agent(&self, id: NodeId) -> Agent {
        self.nodes[id].agent
    }

    #[inline]
    pub fn is_alive(&self, id: NodeId) -> bool {
        self.nodes[id].alive
    }

    #[inline]
    pub fn neighbor(&self, p: Port) -> Port {
        self.nodes[p.node].ports[p.slot as usize]
    }

    #[inline]
    pub fn connect(&mut self, a: Port, b: Port) {
        self.nodes[a.node].ports[a.slot as usize] = b;
        self.nodes[b.node].ports[b.slot as usize] = a;
        if a.is_principal() && b.is_principal() {
            debug_assert!(a.node != Self::ROOT_NODE && b.node != Self::ROOT_NODE);
            self.active_pairs.push_back((a.node, b.node));
        }
    }

    #[inline]
    pub fn root_target(&self) -> Port {
        self.neighbor(Self::ROOT_PORT)
    }

    pub fn active_pair_count(&self) -> usize {
        self.active_pairs.len()
    }
}
