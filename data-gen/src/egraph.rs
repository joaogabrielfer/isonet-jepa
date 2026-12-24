use core_lang::{check_closed, tokenize, Expr, Type, INT_MAX, INT_MIN};
use egg::{
    define_language, rewrite, Analysis, Applier, CostFunction, DidMerge, EGraph, Extractor, Id,
    Language, RecExpr, Rewrite, Runner, Subst, Var,
};
use rand::Rng;
use std::collections::HashSet;
use std::fmt;
use std::str::FromStr;

/// De Bruijn variable leaf symbol (`#0`, `#1`, ...), syntactically disjoint from `i32` and `bool`.
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct VarSym(pub u8);

impl fmt::Display for VarSym {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "#{}", self.0)
    }
}

impl FromStr for VarSym {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        let rest = s
            .strip_prefix('#')
            .ok_or_else(|| format!("expected '#<idx>', got '{s}'"))?;
        let idx = rest
            .parse::<u8>()
            .map_err(|e| format!("invalid var index '{s}': {e}"))?;
        Ok(VarSym(idx))
    }
}

define_language! {
    pub enum CoreLang {
        "t-int" = TInt,
        "t-bool" = TBool,
        "t-arrow" = TArrow([Id; 2]),

        Var(VarSym),
        Int(i32),
        Bool(bool),

        "lam" = Lam([Id; 2]),
        "app" = App([Id; 2]),
        "add" = Add([Id; 2]),
        "sub" = Sub([Id; 2]),
        "eq" = Eq([Id; 2]),
        "lt" = Lt([Id; 2]),
        "if" = If([Id; 3]),
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum ConstVal {
    Int(i32),
    Bool(bool),
}

#[derive(Default, Clone)]
pub struct CoreAnalysis;

impl Analysis<CoreLang> for CoreAnalysis {
    type Data = Option<ConstVal>;

    fn make(egraph: &mut EGraph<CoreLang, Self>, enode: &CoreLang) -> Self::Data {
        let x = |id: &Id| egraph[*id].data;
        match enode {
            CoreLang::Int(n) => Some(ConstVal::Int(*n)),
            CoreLang::Bool(b) => Some(ConstVal::Bool(*b)),
            CoreLang::Add([a, b]) => match (x(a), x(b)) {
                (Some(ConstVal::Int(va)), Some(ConstVal::Int(vb))) => {
                    Some(ConstVal::Int(va.wrapping_add(vb)))
                }
                _ => None,
            },
            CoreLang::Sub([a, b]) => match (x(a), x(b)) {
                (Some(ConstVal::Int(va)), Some(ConstVal::Int(vb))) => {
                    Some(ConstVal::Int(va.wrapping_sub(vb)))
                }
                _ => None,
            },
            CoreLang::Eq([a, b]) => match (x(a), x(b)) {
                (Some(ConstVal::Int(va)), Some(ConstVal::Int(vb))) => Some(ConstVal::Bool(va == vb)),
                _ => None,
            },
            CoreLang::Lt([a, b]) => match (x(a), x(b)) {
                (Some(ConstVal::Int(va)), Some(ConstVal::Int(vb))) => Some(ConstVal::Bool(va < vb)),
                _ => None,
            },
            CoreLang::If([c, t, e]) => match x(c) {
                Some(ConstVal::Bool(true)) => x(t),
                Some(ConstVal::Bool(false)) => x(e),
                _ => None,
            },
            _ => None,
        }
    }

    fn merge(&mut self, to: &mut Self::Data, from: Self::Data) -> DidMerge {
        egg::merge_option(to, from, |a, b| {
            debug_assert_eq!(*a, b, "conflicting constant analysis values in e-class");
            DidMerge(false, false)
        })
    }

    fn modify(egraph: &mut EGraph<CoreLang, Self>, id: Id) {
        if let Some(val) = egraph[id].data {
            match val {
                ConstVal::Int(n) if (INT_MIN..=INT_MAX).contains(&n) => {
                    let added = egraph.add(CoreLang::Int(n));
                    egraph.union(id, added);
                }
                ConstVal::Bool(b) => {
                    let added = egraph.add(CoreLang::Bool(b));
                    egraph.union(id, added);
                }
                _ => {}
            }
        }
    }
}

/// Rewrite rule set selection (allows training on `Core` and benchmarking generalization on `Extended`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum RuleSet {
    Core,
    Extended,
}

/// Convert `core_lang::Type` into an `egg` `Id`.
fn add_type(egraph: &mut EGraph<CoreLang, CoreAnalysis>, ty: &Type) -> Id {
    match ty {
        Type::Int => egraph.add(CoreLang::TInt),
        Type::Bool => egraph.add(CoreLang::TBool),
        Type::Arrow(a, b) => {
            let ia = add_type(egraph, a);
            let ib = add_type(egraph, b);
            egraph.add(CoreLang::TArrow([ia, ib]))
        }
    }
}

/// Convert `core_lang::Expr` into an `egg` `Id`.
pub fn add_expr(egraph: &mut EGraph<CoreLang, CoreAnalysis>, expr: &Expr) -> Id {
    match expr {
        Expr::Var(i) => egraph.add(CoreLang::Var(VarSym(*i))),
        Expr::Int(n) => egraph.add(CoreLang::Int(*n)),
        Expr::Bool(b) => egraph.add(CoreLang::Bool(*b)),
        Expr::Lam(ty, body) => {
            let it = add_type(egraph, ty);
            let ib = add_expr(egraph, body);
            egraph.add(CoreLang::Lam([it, ib]))
        }
        Expr::App(f, a) => {
            let rf = add_expr(egraph, f);
            let ra = add_expr(egraph, a);
            egraph.add(CoreLang::App([rf, ra]))
        }
        Expr::Add(a, b) => {
            let ra = add_expr(egraph, a);
            let rb = add_expr(egraph, b);
            egraph.add(CoreLang::Add([ra, rb]))
        }
        Expr::Sub(a, b) => {
            let ra = add_expr(egraph, a);
            let rb = add_expr(egraph, b);
            egraph.add(CoreLang::Sub([ra, rb]))
        }
        Expr::Eq(a, b) => {
            let ra = add_expr(egraph, a);
            let rb = add_expr(egraph, b);
            egraph.add(CoreLang::Eq([ra, rb]))
        }
        Expr::Lt(a, b) => {
            let ra = add_expr(egraph, a);
            let rb = add_expr(egraph, b);
            egraph.add(CoreLang::Lt([ra, rb]))
        }
        Expr::If(c, t, e) => {
            let rc = add_expr(egraph, c);
            let rt = add_expr(egraph, t);
            let re = add_expr(egraph, e);
            egraph.add(CoreLang::If([rc, rt, re]))
        }
    }
}

pub fn expr_to_recexpr(expr: &Expr) -> RecExpr<CoreLang> {
    let mut rec = RecExpr::default();
    push_expr(&mut rec, expr);
    rec
}

fn push_type(rec: &mut RecExpr<CoreLang>, ty: &Type) -> Id {
    match ty {
        Type::Int => rec.add(CoreLang::TInt),
        Type::Bool => rec.add(CoreLang::TBool),
        Type::Arrow(a, b) => {
            let ia = push_type(rec, a);
            let ib = push_type(rec, b);
            rec.add(CoreLang::TArrow([ia, ib]))
        }
    }
}

fn push_expr(rec: &mut RecExpr<CoreLang>, expr: &Expr) -> Id {
    match expr {
        Expr::Var(i) => rec.add(CoreLang::Var(VarSym(*i))),
        Expr::Int(n) => rec.add(CoreLang::Int(*n)),
        Expr::Bool(b) => rec.add(CoreLang::Bool(*b)),
        Expr::Lam(ty, body) => {
            let it = push_type(rec, ty);
            let ib = push_expr(rec, body);
            rec.add(CoreLang::Lam([it, ib]))
        }
        Expr::App(f, a) => {
            let rf = push_expr(rec, f);
            let ra = push_expr(rec, a);
            rec.add(CoreLang::App([rf, ra]))
        }
        Expr::Add(a, b) => {
            let ra = push_expr(rec, a);
            let rb = push_expr(rec, b);
            rec.add(CoreLang::Add([ra, rb]))
        }
        Expr::Sub(a, b) => {
            let ra = push_expr(rec, a);
            let rb = push_expr(rec, b);
            rec.add(CoreLang::Sub([ra, rb]))
        }
        Expr::Eq(a, b) => {
            let ra = push_expr(rec, a);
            let rb = push_expr(rec, b);
            rec.add(CoreLang::Eq([ra, rb]))
        }
        Expr::Lt(a, b) => {
            let ra = push_expr(rec, a);
            let rb = push_expr(rec, b);
            rec.add(CoreLang::Lt([ra, rb]))
        }
        Expr::If(c, t, e) => {
            let rc = push_expr(rec, c);
            let rt = push_expr(rec, t);
            let re = push_expr(rec, e);
            rec.add(CoreLang::If([rc, rt, re]))
        }
    }
}

fn recexpr_to_type(rec: &RecExpr<CoreLang>, id: Id) -> Option<Type> {
    match &rec[id] {
        CoreLang::TInt => Some(Type::Int),
        CoreLang::TBool => Some(Type::Bool),
        CoreLang::TArrow([a, b]) => Some(Type::arrow(
            recexpr_to_type(rec, *a)?,
            recexpr_to_type(rec, *b)?,
        )),
        _ => None,
    }
}

pub fn recexpr_to_expr(rec: &RecExpr<CoreLang>, id: Id) -> Option<Expr> {
    match &rec[id] {
        CoreLang::Var(VarSym(i)) => Some(Expr::Var(*i)),
        CoreLang::Int(n) => Some(Expr::Int(*n)),
        CoreLang::Bool(b) => Some(Expr::Bool(*b)),
        CoreLang::Lam([ty, body]) => Some(Expr::lam(
            recexpr_to_type(rec, *ty)?,
            recexpr_to_expr(rec, *body)?,
        )),
        CoreLang::App([f, a]) => Some(Expr::app(
            recexpr_to_expr(rec, *f)?,
            recexpr_to_expr(rec, *a)?,
        )),
        CoreLang::Add([a, b]) => Some(Expr::add(
            recexpr_to_expr(rec, *a)?,
            recexpr_to_expr(rec, *b)?,
        )),
        CoreLang::Sub([a, b]) => Some(Expr::sub(
            recexpr_to_expr(rec, *a)?,
            recexpr_to_expr(rec, *b)?,
        )),
        CoreLang::Eq([a, b]) => Some(Expr::eq(
            recexpr_to_expr(rec, *a)?,
            recexpr_to_expr(rec, *b)?,
        )),
        CoreLang::Lt([a, b]) => Some(Expr::lt(
            recexpr_to_expr(rec, *a)?,
            recexpr_to_expr(rec, *b)?,
        )),
        CoreLang::If([c, t, e]) => Some(Expr::if_expr(
            recexpr_to_expr(rec, *c)?,
            recexpr_to_expr(rec, *t)?,
            recexpr_to_expr(rec, *e)?,
        )),
        _ => None,
    }
}

/// Extract a small finite `Expr` from `egraph` starting at `id` with cycle protection.
fn extract_small_expr(
    egraph: &EGraph<CoreLang, CoreAnalysis>,
    id: Id,
    max_depth: usize,
    visiting: &mut HashSet<Id>,
) -> Option<Expr> {
    let cid = egraph.find(id);
    if visiting.contains(&cid) {
        return None;
    }
    visiting.insert(cid);

    let mut best: Option<Expr> = None;
    for node in &egraph[cid].nodes {
        let candidate = match node {
            CoreLang::Var(VarSym(i)) => Some(Expr::Var(*i)),
            CoreLang::Int(n) => Some(Expr::Int(*n)),
            CoreLang::Bool(b) => Some(Expr::Bool(*b)),
            _ if max_depth == 0 => None,
            CoreLang::Lam([ty, body]) => {
                let t = extract_small_type(egraph, *ty, max_depth, visiting)?;
                let b = extract_small_expr(egraph, *body, max_depth - 1, visiting)?;
                Some(Expr::lam(t, b))
            }
            CoreLang::App([f, a]) => Some(Expr::app(
                extract_small_expr(egraph, *f, max_depth - 1, visiting)?,
                extract_small_expr(egraph, *a, max_depth - 1, visiting)?,
            )),
            CoreLang::Add([a, b]) => Some(Expr::add(
                extract_small_expr(egraph, *a, max_depth - 1, visiting)?,
                extract_small_expr(egraph, *b, max_depth - 1, visiting)?,
            )),
            CoreLang::Sub([a, b]) => Some(Expr::sub(
                extract_small_expr(egraph, *a, max_depth - 1, visiting)?,
                extract_small_expr(egraph, *b, max_depth - 1, visiting)?,
            )),
            CoreLang::Eq([a, b]) => Some(Expr::eq(
                extract_small_expr(egraph, *a, max_depth - 1, visiting)?,
                extract_small_expr(egraph, *b, max_depth - 1, visiting)?,
            )),
            CoreLang::Lt([a, b]) => Some(Expr::lt(
                extract_small_expr(egraph, *a, max_depth - 1, visiting)?,
                extract_small_expr(egraph, *b, max_depth - 1, visiting)?,
            )),
            CoreLang::If([c, t, e]) => Some(Expr::if_expr(
                extract_small_expr(egraph, *c, max_depth - 1, visiting)?,
                extract_small_expr(egraph, *t, max_depth - 1, visiting)?,
                extract_small_expr(egraph, *e, max_depth - 1, visiting)?,
            )),
            _ => None,
        };

        if let Some(expr) = candidate {
            let replace = best.as_ref().is_none_or(|b| expr.size() < b.size());
            if replace {
                best = Some(expr);
            }
        }
    }

    visiting.remove(&cid);
    best
}

fn extract_small_type(
    egraph: &EGraph<CoreLang, CoreAnalysis>,
    id: Id,
    max_depth: usize,
    visiting: &mut HashSet<Id>,
) -> Option<Type> {
    let cid = egraph.find(id);
    if visiting.contains(&cid) {
        return None;
    }
    visiting.insert(cid);
    let mut res = None;
    for node in &egraph[cid].nodes {
        res = match node {
            CoreLang::TInt => Some(Type::Int),
            CoreLang::TBool => Some(Type::Bool),
            CoreLang::TArrow([a, b]) if max_depth > 0 => Some(Type::arrow(
                extract_small_type(egraph, *a, max_depth - 1, visiting)?,
                extract_small_type(egraph, *b, max_depth - 1, visiting)?,
            )),
            _ => None,
        };
        if res.is_some() {
            break;
        }
    }
    visiting.remove(&cid);
    res
}

fn has_free_var(expr: &Expr, target: usize) -> bool {
    match expr {
        Expr::Var(i) => (*i as usize) == target,
        Expr::Int(_) | Expr::Bool(_) => false,
        Expr::Lam(_, body) => has_free_var(body, target + 1),
        Expr::App(a, b)
        | Expr::Add(a, b)
        | Expr::Sub(a, b)
        | Expr::Eq(a, b)
        | Expr::Lt(a, b) => has_free_var(a, target) || has_free_var(b, target),
        Expr::If(c, t, e) => {
            has_free_var(c, target) || has_free_var(t, target) || has_free_var(e, target)
        }
    }
}

/// Sound De Bruijn beta-reduction applier: `(app (lam ?ty ?body) ?arg) => body[0 := arg]`.
struct BetaApplier {
    body: Var,
    arg: Var,
}

impl Applier<CoreLang, CoreAnalysis> for BetaApplier {
    fn apply_one(
        &self,
        egraph: &mut EGraph<CoreLang, CoreAnalysis>,
        eclass: Id,
        subst: &Subst,
        _searcher_ast: Option<&egg::PatternAst<CoreLang>>,
        _rule_name: egg::Symbol,
    ) -> Vec<Id> {
        let mut visiting = HashSet::new();
        let Some(body_expr) = extract_small_expr(egraph, subst[self.body], 8, &mut visiting) else {
            return vec![];
        };
        visiting.clear();
        let Some(arg_expr) = extract_small_expr(egraph, subst[self.arg], 8, &mut visiting) else {
            return vec![];
        };

        let reduced = Expr::beta_subst(&body_expr, &arg_expr);
        if reduced.size() > 48 {
            return vec![];
        }
        let new_id = add_expr(egraph, &reduced);
        if egraph.union(eclass, new_id) {
            vec![new_id]
        } else {
            vec![]
        }
    }
}

/// Sound De Bruijn eta-reduction applier: `(lam ?ty (app ?f #0)) => shift(-1, ?f)` when `#0` not free in `?f`.
struct EtaApplier {
    func: Var,
}

impl Applier<CoreLang, CoreAnalysis> for EtaApplier {
    fn apply_one(
        &self,
        egraph: &mut EGraph<CoreLang, CoreAnalysis>,
        eclass: Id,
        subst: &Subst,
        _searcher_ast: Option<&egg::PatternAst<CoreLang>>,
        _rule_name: egg::Symbol,
    ) -> Vec<Id> {
        let mut visiting = HashSet::new();
        let Some(f_expr) = extract_small_expr(egraph, subst[self.func], 8, &mut visiting) else {
            return vec![];
        };
        if has_free_var(&f_expr, 0) {
            return vec![];
        }
        let shifted = f_expr.shift(-1, 0);
        let new_id = add_expr(egraph, &shifted);
        if egraph.union(eclass, new_id) {
            vec![new_id]
        } else {
            vec![]
        }
    }
}

pub fn rules(rule_set: RuleSet) -> Vec<Rewrite<CoreLang, CoreAnalysis>> {
    let mut r: Vec<Rewrite<CoreLang, CoreAnalysis>> = vec![
        // Commutativity
        rewrite!("add-comm"; "(add ?a ?b)" => "(add ?b ?a)"),
        rewrite!("eq-comm"; "(eq ?a ?b)" => "(eq ?b ?a)"),
        // Associativity
        rewrite!("add-assoc-r"; "(add (add ?a ?b) ?c)" => "(add ?a (add ?b ?c))"),
        rewrite!("add-assoc-l"; "(add ?a (add ?b ?c))" => "(add (add ?a ?b) ?c)"),
        // Additive / subtractive identities & cancellation
        rewrite!("add-zero"; "(add ?a 0)" => "?a"),
        rewrite!("sub-zero"; "(sub ?a 0)" => "?a"),
        rewrite!("sub-self"; "(sub ?a ?a)" => "0"),
        rewrite!("sub-add-cancel"; "(sub (add ?a ?b) ?b)" => "?a"),
        rewrite!("add-sub-cancel"; "(add (sub ?a ?b) ?b)" => "?a"),
        rewrite!("sub-add-l"; "(sub ?a (add ?b ?c))" => "(sub (sub ?a ?b) ?c)"),
        rewrite!("sub-add-r"; "(sub (sub ?a ?b) ?c)" => "(sub ?a (add ?b ?c))"),
        rewrite!("add-sub-l"; "(add ?a (sub ?b ?c))" => "(sub (add ?a ?b) ?c)"),
        rewrite!("add-sub-r"; "(sub (add ?a ?b) ?c)" => "(add ?a (sub ?b ?c))"),
        // Comparisons
        rewrite!("eq-self"; "(eq ?a ?a)" => "true"),
        rewrite!("lt-self"; "(lt ?a ?a)" => "false"),
        // Conditionals
        rewrite!("if-true"; "(if true ?t ?e)" => "?t"),
        rewrite!("if-false"; "(if false ?t ?e)" => "?e"),
        rewrite!("if-same"; "(if ?c ?a ?a)" => "?a"),
        rewrite!("if-nest-then"; "(if ?c (if ?c ?a ?b) ?d)" => "(if ?c ?a ?d)"),
        rewrite!("if-nest-else"; "(if ?c ?a (if ?c ?b ?d))" => "(if ?c ?a ?d)"),
        // Lambda calculus beta & eta
        rewrite!("beta"; "(app (lam ?ty ?body) ?arg)" => {
            BetaApplier {
                body: "?body".parse().unwrap(),
                arg: "?arg".parse().unwrap(),
            }
        }),
        rewrite!("eta"; "(lam ?ty (app ?f #0))" => {
            EtaApplier {
                func: "?f".parse().unwrap(),
            }
        }),
    ];

    if rule_set == RuleSet::Extended {
        r.extend(vec![
            rewrite!("sub-sub-l"; "(sub ?a (sub ?b ?c))" => "(add (sub ?a ?b) ?c)"),
            rewrite!("sub-sub-r"; "(add (sub ?a ?b) ?c)" => "(sub ?a (sub ?b ?c))"),
            rewrite!("neg-neg"; "(sub 0 (sub 0 ?a))" => "?a"),
            rewrite!("sub-chain"; "(add (sub ?a ?b) (sub ?b ?c))" => "(sub ?a ?c)"),
            rewrite!("sub-diff"; "(sub (sub ?a ?b) (sub ?a ?c))" => "(sub ?c ?b)"),
            rewrite!("eq-sub-zero-l"; "(eq (sub ?a ?b) 0)" => "(eq ?a ?b)"),
            rewrite!("eq-sub-zero-r"; "(eq ?a ?b)" => "(eq (sub ?a ?b) 0)"),
            rewrite!("add-if-l"; "(add (if ?c ?a ?b) ?x)" => "(if ?c (add ?a ?x) (add ?b ?x))"),
            rewrite!("add-if-r"; "(if ?c (add ?a ?x) (add ?b ?x))" => "(add (if ?c ?a ?b) ?x)"),
            rewrite!("sub-if-l"; "(sub (if ?c ?a ?b) ?x)" => "(if ?c (sub ?a ?x) (sub ?b ?x))"),
            rewrite!("sub-if-r"; "(if ?c (sub ?a ?x) (sub ?b ?x))" => "(sub (if ?c ?a ?b) ?x)"),
            rewrite!("eq-if-l"; "(eq (if ?c ?a ?b) ?x)" => "(if ?c (eq ?a ?x) (eq ?b ?x))"),
            rewrite!("lt-if-l"; "(lt (if ?c ?a ?b) ?x)" => "(if ?c (lt ?a ?x) (lt ?b ?x))"),
            rewrite!("if-eq-sub"; "(if (eq ?a ?b) (sub ?a ?b) ?e)" => "(if (eq ?a ?b) 0 ?e)"),
        ]);
    }

    r
}

/// Cost function approximating Interaction Net execution steps for `egg::Extractor`.
struct InetApproxCost;

impl CostFunction<CoreLang> for InetApproxCost {
    type Cost = usize;

    fn cost<C>(&mut self, enode: &CoreLang, mut costs: C) -> Self::Cost
    where
        C: FnMut(Id) -> Self::Cost,
    {
        let base = match enode {
            CoreLang::TInt | CoreLang::TBool | CoreLang::TArrow(_) => 0,
            CoreLang::Int(_) | CoreLang::Bool(_) | CoreLang::Var(_) => 1,
            CoreLang::Add(_) | CoreLang::Sub(_) | CoreLang::Eq(_) | CoreLang::Lt(_) => 4,
            CoreLang::If(_) => 5,
            CoreLang::Lam(_) => 2,
            CoreLang::App(_) => 6,
        };
        enode.fold(base, |acc, id| acc.saturating_add(costs(id)))
    }
}

/// Randomized cost function to sample diverse structurally valid equivalents from an e-class.
struct RandomCost {
    seed: u64,
}

impl CostFunction<CoreLang> for RandomCost {
    type Cost = usize;

    fn cost<C>(&mut self, enode: &CoreLang, mut costs: C) -> Self::Cost
    where
        C: FnMut(Id) -> Self::Cost,
    {
        use std::collections::hash_map::DefaultHasher;
        use std::hash::{Hash, Hasher};
        let mut h = DefaultHasher::new();
        self.seed.hash(&mut h);
        enode.hash(&mut h);
        let jitter = (h.finish() % 7) as usize + 1;
        enode.fold(jitter, |acc, id| acc.saturating_add(costs(id)))
    }
}

#[derive(Clone, Debug)]
pub struct EGraphResult {
    /// Best (lowest approximate cost) valid equivalent AST extracted from the e-class.
    pub best_expr: Expr,
    /// Distinct valid equivalent AST (`!= anchor`) sampled from the e-class, if found.
    pub sampled_equiv: Option<Expr>,
    /// Number of e-nodes explored during saturation.
    pub egraph_nodes: usize,
}

/// Saturate `anchor` with `rule_set`, extracting both the optimal equivalent and a diverse
/// distinct equivalent `A_eq != anchor`.
pub fn saturate_and_sample<R: Rng>(
    anchor: &Expr,
    expected_type: &Type,
    rule_set: RuleSet,
    max_tokens: usize,
    rng: &mut R,
) -> EGraphResult {
    let rec = expr_to_recexpr(anchor);
    let runner = Runner::<CoreLang, CoreAnalysis>::default()
        .with_expr(&rec)
        .with_iter_limit(8)
        .with_node_limit(1_500)
        .run(&rules(rule_set));

    let root = runner.egraph.find(runner.roots[0]);
    let egraph_nodes = runner.egraph.total_number_of_nodes();

    // 1. Optimal extraction
    let best_extractor = Extractor::new(&runner.egraph, InetApproxCost);
    let (_cost, best_rec) = best_extractor.find_best(root);
    let best_expr = recexpr_to_expr(&best_rec, Id::from(best_rec.as_ref().len() - 1))
        .filter(|e| is_valid_candidate(e, expected_type, max_tokens))
        .unwrap_or_else(|| anchor.clone());

    // 2. Sample diverse distinct equivalent from the e-class
    let mut sampled_equiv: Option<Expr> = None;
    let mut candidates: Vec<Expr> = Vec::new();
    if best_expr != *anchor {
        candidates.push(best_expr.clone());
    }

    for _ in 0..4 {
        let seed: u64 = rng.random();
        let rand_ext = Extractor::new(&runner.egraph, RandomCost { seed });
        let (_c, r) = rand_ext.find_best(root);
        if let Some(expr) = recexpr_to_expr(&r, Id::from(r.as_ref().len() - 1)) {
            if expr != *anchor
                && !candidates.contains(&expr)
                && is_valid_candidate(&expr, expected_type, max_tokens)
            {
                candidates.push(expr);
            }
        }
    }

    if !candidates.is_empty() {
        sampled_equiv = Some(candidates.swap_remove(rng.random_range(0..candidates.len())));
    } else if let Some(expanded) = safe_semantic_expand(anchor, expected_type, max_tokens, rng) {
        // Fallback when the anchor is already canonical under non-expanding e-graph rules:
        // apply a guaranteed semantics-preserving structural wrapper so the JEPA still sees
        // a valid equivalence pair (e.g. `e -> e + 0` or `e -> (λx. x) e`).
        sampled_equiv = Some(expanded);
    }

    EGraphResult {
        best_expr,
        sampled_equiv,
        egraph_nodes,
    }
}

fn is_valid_candidate(expr: &Expr, expected_type: &Type, max_tokens: usize) -> bool {
    if check_closed(expr).ok().as_ref() != Some(expected_type) {
        return false;
    }
    match tokenize(expr, &[]) {
        Ok(toks) => toks.len() <= max_tokens,
        Err(_) => false,
    }
}

/// Apply one guaranteed semantics-preserving expansion to `expr` (e.g., `+ 0`, `- 0`,
/// `if true then e else e`, or `(λx. x) e`) when `egg`'s e-class has size 1.
fn safe_semantic_expand<R: Rng>(
    expr: &Expr,
    ty: &Type,
    max_tokens: usize,
    rng: &mut R,
) -> Option<Expr> {
    let mut options: Vec<Expr> = Vec::new();
    match ty {
        Type::Int => {
            options.push(Expr::add(expr.clone(), Expr::Int(0)));
            options.push(Expr::add(Expr::Int(0), expr.clone()));
            options.push(Expr::sub(expr.clone(), Expr::Int(0)));
            options.push(Expr::app(Expr::lam(Type::Int, Expr::Var(0)), expr.clone()));
            options.push(Expr::if_expr(Expr::Bool(true), expr.clone(), Expr::Int(0)));
        }
        Type::Bool => {
            options.push(Expr::app(Expr::lam(Type::Bool, Expr::Var(0)), expr.clone()));
            options.push(Expr::if_expr(Expr::Bool(true), expr.clone(), Expr::Bool(false)));
            options.push(Expr::if_expr(Expr::Bool(false), Expr::Bool(true), expr.clone()));
        }
        Type::Arrow(arg_ty, ret_ty) => {
            // Wrap lambda body with a safe expansion if `expr` is a `Lam`, or beta-expand outer term.
            if let Expr::Lam(lty, body) = expr {
                if let Some(body_exp) = safe_expand_open(body, ret_ty, rng) {
                    options.push(Expr::lam(lty.clone(), body_exp));
                }
            }
            // Eta-expansion: `λx:A. (shift(+1, expr) #0)`
            options.push(Expr::lam(
                (**arg_ty).clone(),
                Expr::app(expr.shift(1, 0), Expr::Var(0)),
            ));
        }
    }

    let valid: Vec<Expr> = options
        .into_iter()
        .filter(|e| e != expr && is_valid_candidate(e, ty, max_tokens))
        .collect();
    if valid.is_empty() {
        None
    } else {
        Some(valid[rng.random_range(0..valid.len())].clone())
    }
}

fn safe_expand_open<R: Rng>(expr: &Expr, ty: &Type, rng: &mut R) -> Option<Expr> {
    match ty {
        Type::Int => {
            let choice = rng.random_range(0..3);
            Some(match choice {
                0 => Expr::add(expr.clone(), Expr::Int(0)),
                1 => Expr::sub(expr.clone(), Expr::Int(0)),
                _ => Expr::if_expr(Expr::Bool(true), expr.clone(), Expr::Int(0)),
            })
        }
        Type::Bool => Some(Expr::if_expr(
            Expr::Bool(true),
            expr.clone(),
            Expr::Bool(false),
        )),
        Type::Arrow(_, ret) => {
            if let Expr::Lam(lty, body) = expr {
                safe_expand_open(body, ret, rng).map(|b| Expr::lam(lty.clone(), b))
            } else {
                None
            }
        }
    }
}
