use serde::{Deserialize, Serialize};
use std::collections::VecDeque;

/// Unique identifier for a node in an Interaction Net.
pub type NodeId = usize;

/// A specific port on a node (`slot == 0` is the principal port; `slot >= 1` are auxiliary ports).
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
pub enum BinOpKind {
    Add,
    Sub,
    Eq,
    Lt,
}

impl BinOpKind {
    pub fn apply(self, lhs: i32, rhs: i32) -> Agent {
        match self {
            BinOpKind::Add => Agent::IntVal(lhs.wrapping_add(rhs)),
            BinOpKind::Sub => Agent::IntVal(lhs.wrapping_sub(rhs)),
            BinOpKind::Eq => Agent::BoolVal(lhs == rhs),
            BinOpKind::Lt => Agent::BoolVal(lhs < rhs),
        }
    }
}

/// Interaction Net agents (Lafont + Lamping/Asperti level-indexed optimal sharing + primitives).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum Agent {
    /// Sentinel root interface node (`NodeId(0)`). Only uses auxiliary port `slot = 1`.
    Root,
    /// Lambda abstraction (`p0`: function value, `aux1`: param, `aux2`: body).
    Lam { level: i32 },
    /// Application (`p0`: function, `aux1`: arg, `aux2`: result).
    App { level: i32 },
    /// Duplicator / Fan (`p0`: input, `aux1`: copy1, `aux2`: copy2).
    Dup { level: i32 },
    /// Dereliction delimiter (`p0`: input, `aux1`: output); shifts levels `> level` by `-1`.
    Croissant { level: i32 },
    /// Promotion/digging delimiter (`p0`: input, `aux1`: output); shifts levels `>= level` by `+1`.
    Bracket { level: i32 },
    /// Eraser (`p0`: value to discard).
    Era,
    /// 32-bit signed integer value (`p0`: value).
    IntVal(i32),
    /// Boolean value (`p0`: value).
    BoolVal(bool),
    /// Binary integer op (`p0`: lhs, `aux1`: rhs, `aux2`: result).
    BinOp { op: BinOpKind, level: i32 },
    /// Partially applied binary op waiting for rhs (`p0`: rhs, `aux1`: result).
    BinOpRhs {
        op: BinOpKind,
        lhs: i32,
        level: i32,
    },
    /// Conditional (`p0`: cond, `aux1`: then, `aux2`: else, `aux3`: result).
    If { level: i32 },
}

impl Agent {
    /// Number of auxiliary ports (`0..=3`).
    #[inline]
    pub const fn arity(self) -> u8 {
        match self {
            Agent::Era | Agent::IntVal(_) | Agent::BoolVal(_) => 0,
            Agent::Root | Agent::Croissant { .. } | Agent::Bracket { .. } | Agent::BinOpRhs { .. } => 1,
            Agent::Lam { .. } | Agent::App { .. } | Agent::Dup { .. } | Agent::BinOp { .. } => 2,
            Agent::If { .. } => 3,
        }
    }

    #[inline]
    pub const fn shift_bracket(self, b: i32) -> Self {
        match self {
            Agent::Lam { level } => Agent::Lam {
                level: if level >= b { level + 1 } else { level },
            },
            Agent::App { level } => Agent::App {
                level: if level >= b { level + 1 } else { level },
            },
            Agent::Dup { level } => Agent::Dup {
                level: if level >= b { level + 1 } else { level },
            },
            Agent::Croissant { level } => Agent::Croissant {
                level: if level >= b { level + 1 } else { level },
            },
            Agent::Bracket { level } => Agent::Bracket {
                level: if level >= b { level + 1 } else { level },
            },
            Agent::BinOp { op, level } => Agent::BinOp {
                op,
                level: if level >= b { level + 1 } else { level },
            },
            Agent::BinOpRhs { op, lhs, level } => Agent::BinOpRhs {
                op,
                lhs,
                level: if level >= b { level + 1 } else { level },
            },
            Agent::If { level } => Agent::If {
                level: if level >= b { level + 1 } else { level },
            },
            other => other,
        }
    }

    #[inline]
    pub const fn shift_croissant(self, c: i32) -> Self {
        match self {
            Agent::Lam { level } => Agent::Lam {
                level: if level > c { level - 1 } else { level },
            },
            Agent::App { level } => Agent::App {
                level: if level > c { level - 1 } else { level },
            },
            Agent::Dup { level } => Agent::Dup {
                level: if level > c { level - 1 } else { level },
            },
            Agent::Croissant { level } => Agent::Croissant {
                level: if level > c { level - 1 } else { level },
            },
            Agent::Bracket { level } => Agent::Bracket {
                level: if level > c { level - 1 } else { level },
            },
            Agent::BinOp { op, level } => Agent::BinOp {
                op,
                level: if level > c { level - 1 } else { level },
            },
            Agent::BinOpRhs { op, lhs, level } => Agent::BinOpRhs {
                op,
                lhs,
                level: if level > c { level - 1 } else { level },
            },
            Agent::If { level } => Agent::If {
                level: if level > c { level - 1 } else { level },
            },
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

/// An Interaction Net with O(1) node allocation, rewiring, and active-pair queueing.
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

    /// Number of currently live non-root agents in the net.
    pub fn live_node_count(&self) -> usize {
        self.live_nodes
    }

    /// Peak number of simultaneously live non-root agents observed (exact space cost).
    pub fn peak_live_node_count(&self) -> usize {
        self.peak_live_nodes
    }

    /// Allocate a fresh node with the given agent.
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

    /// Free a node after its ports have been rewired.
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

    /// Wire two ports together symmetrically. If both are principal ports (`slot == 0`),
    /// push `(a.node, b.node)` onto the active pair queue.
    #[inline]
    pub fn connect(&mut self, a: Port, b: Port) {
        self.nodes[a.node].ports[a.slot as usize] = b;
        self.nodes[b.node].ports[b.slot as usize] = a;
        if a.is_principal() && b.is_principal() {
            debug_assert!(a.node != Self::ROOT_NODE && b.node != Self::ROOT_NODE);
            self.active_pairs.push_back((a.node, b.node));
        }
    }

    /// Port connected to the sentinel root output.
    #[inline]
    pub fn root_target(&self) -> Port {
        self.neighbor(Self::ROOT_PORT)
    }

    pub fn active_pair_count(&self) -> usize {
        self.active_pairs.len()
    }
}
