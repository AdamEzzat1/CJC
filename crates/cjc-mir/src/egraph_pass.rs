//! The e-graph pass (DAPP Phase 4 step 3; ADR-0062).
//!
//! For each maximal tree of literals, `Binary` and `Unary` in a function, build an
//! e-graph, saturate it with the rule table [`rules`] (ADR-0062 D7, R1-R15: the union of
//! the two strength-reduction copies), and extract the cheapest equal tree.
//!
//! Everything else (variables, calls, fields, indexing, blocks) is an **opaque leaf**
//! with its own id per occurrence: the e-graph never merges, reorders or duplicates it.
//! The pass recurses into opaque leaves separately, with the same traversal as strength
//! reduction (`optimize.rs`).
//!
//! Side conditions are properties of an e-class: static kind, "cannot fail", "trivial to
//! duplicate". They are sound for a class because every rule is exact (ADR-0062 D1): all
//! members of a class have the same type, the same error and the same effects.
//!
//! Not in the default pass sequence: it runs only when a plan names `"egraph"` (owner
//! decision Q4, `docs/program/PHASE4-DESIGN.md`).

use std::collections::BTreeSet;

use cjc_ast::{BinOp, UnaryOp};
use cjc_egraph::{extract, saturate, Cost, EGraph, Id, Limits, Node, Pattern, RecExpr, Rewrite, Subst};

use crate::kinds::{self, Kind, Slots};
use crate::{MirBody, MirExpr, MirExprKind, MirFunction, MirStmt};

const BINOPS: [BinOp; 21] = [
    BinOp::Add, BinOp::Sub, BinOp::Mul, BinOp::Div, BinOp::Mod, BinOp::Pow, BinOp::Eq, BinOp::Ne,
    BinOp::Lt, BinOp::Gt, BinOp::Le, BinOp::Ge, BinOp::And, BinOp::Or, BinOp::Match, BinOp::NotMatch,
    BinOp::BitAnd, BinOp::BitOr, BinOp::BitXor, BinOp::Shl, BinOp::Shr,
];
const UNOPS: [UnaryOp; 3] = [UnaryOp::Neg, UnaryOp::Not, UnaryOp::BitNot];

fn bin_code(op: BinOp) -> u8 {
    BINOPS.iter().position(|&o| o == op).expect("every BinOp is listed") as u8
}
fn un_code(op: UnaryOp) -> u8 {
    UNOPS.iter().position(|&o| o == op).expect("every UnaryOp is listed") as u8
}

/// What an opaque leaf is, for the "trivial to duplicate" condition.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
pub enum Leaf {
    /// A variable read: reading it twice is the same as once.
    Var,
    /// Anything else (call, field, index, block, ...): never duplicated or dropped.
    Other,
}

/// The e-graph's operators. Floats are keyed by their bits, so `-0.0` and `+0.0` (and
/// every NaN) are different literals.
#[derive(Clone, PartialEq, Eq, PartialOrd, Ord, Debug)]
pub enum MOp {
    Int(i64),
    Float(u64),
    Bool(bool),
    Bin(u8),
    Un(u8),
    Opaque(u32, Leaf, Kind),
}

/// The static kind of a class: the first known kind among its nodes (all members have
/// the same type, D1). `path` guards against cycles; it is per path, so `x + x` sees
/// `x` twice.
fn class_kind(eg: &EGraph<MOp>, id: Id, path: &mut BTreeSet<Id>) -> Kind {
    let id = eg.find(id);
    if !path.insert(id) {
        return Kind::Unknown;
    }
    let mut found = Kind::Unknown;
    for node in &eg.class(id).nodes {
        let k = node_kind(eg, node, path);
        if k != Kind::Unknown {
            found = k;
            break;
        }
    }
    path.remove(&id);
    found
}

/// The rules are `kinds::binary` and `kinds::unary`, on the kinds of the children's classes.
fn node_kind(eg: &EGraph<MOp>, node: &Node<MOp>, path: &mut BTreeSet<Id>) -> Kind {
    match &node.op {
        MOp::Int(_) => Kind::Int,
        MOp::Float(_) => Kind::Float,
        MOp::Bool(_) => Kind::Bool,
        MOp::Opaque(_, _, kind) => *kind,
        MOp::Un(c) => kinds::unary(UNOPS[*c as usize], class_kind(eg, node.children[0], path)),
        MOp::Bin(c) => {
            let l = class_kind(eg, node.children[0], path);
            let r = class_kind(eg, node.children[1], path);
            kinds::binary(BINOPS[*c as usize], l, r)
        }
    }
}

/// `optimize::is_int_total` over classes: some member is an Int literal, a variable
/// that only holds an `Int`, or `+ - *` or unary `-` of literals whose result fits.
fn class_total(eg: &EGraph<MOp>, id: Id) -> bool {
    let literal = |id: Id| {
        let nodes = &eg.class(eg.find(id)).nodes;
        nodes.iter().find_map(|n| if let MOp::Int(v) = n.op { Some(v) } else { None })
    };
    eg.class(eg.find(id)).nodes.iter().any(|n| match &n.op {
        MOp::Int(_) | MOp::Opaque(_, Leaf::Var, Kind::Int) => true,
        MOp::Bin(c) => match (literal(n.children[0]), literal(n.children[1])) {
            (Some(a), Some(b)) => crate::optimize::literals_fit(BINOPS[*c as usize], a, b),
            _ => false,
        },
        MOp::Un(c) => UNOPS[*c as usize] == UnaryOp::Neg && literal(n.children[0]).is_some_and(|a| a != i64::MIN),
        _ => false,
    })
}

/// `optimize::is_trivial_operand` over classes: some member is an Int or Float literal
/// or a variable read.
fn class_trivial(eg: &EGraph<MOp>, id: Id) -> bool {
    eg.class(id).nodes.iter().any(|n| matches!(n.op, MOp::Int(_) | MOp::Float(_) | MOp::Opaque(_, Leaf::Var, _)))
}

fn kind_of(eg: &EGraph<MOp>, s: &Subst, v: &str) -> Kind {
    class_kind(eg, s[v], &mut BTreeSet::new())
}

// ----- the rule table ---------------------------------------------------------------------

fn v(name: &str) -> Pattern<MOp> {
    Pattern::var(name)
}
fn int(n: i64) -> Pattern<MOp> {
    Pattern::Node(MOp::Int(n), vec![])
}
fn float(x: f64) -> Pattern<MOp> {
    Pattern::Node(MOp::Float(x.to_bits()), vec![])
}
fn boolean(b: bool) -> Pattern<MOp> {
    Pattern::Node(MOp::Bool(b), vec![])
}
fn bin(op: BinOp, l: Pattern<MOp>, r: Pattern<MOp>) -> Pattern<MOp> {
    Pattern::Node(MOp::Bin(bin_code(op)), vec![l, r])
}
fn un(op: UnaryOp, x: Pattern<MOp>) -> Pattern<MOp> {
    Pattern::Node(MOp::Un(un_code(op)), vec![x])
}

fn is_int(eg: &EGraph<MOp>, s: &Subst) -> bool {
    kind_of(eg, s, "x") == Kind::Int
}
fn is_float(eg: &EGraph<MOp>, s: &Subst) -> bool {
    kind_of(eg, s, "x") == Kind::Float
}
fn is_numeric(eg: &EGraph<MOp>, s: &Subst) -> bool {
    kind_of(eg, s, "x").is_numeric()
}
fn is_bool(eg: &EGraph<MOp>, s: &Subst) -> bool {
    kind_of(eg, s, "x") == Kind::Bool
}

/// ADR-0062 D7, rules R1-R15. Each name is the rule id plus its form; the certificate
/// for each comes in Phase 4 step 4.
pub fn rules() -> Vec<Rewrite<MOp>> {
    use BinOp::*;
    let x = || v("x");
    vec![
        Rewrite::new("R1 x+0", bin(Add, x(), int(0)), x()).when(is_int),
        Rewrite::new("R1 0+x", bin(Add, int(0), x()), x()).when(is_int),
        Rewrite::new("R2 x-0", bin(Sub, x(), int(0)), x()).when(is_numeric),
        Rewrite::new("R3 x-0.0", bin(Sub, x(), float(0.0)), x()).when(is_float),
        Rewrite::new("R4 x*1", bin(Mul, x(), int(1)), x()).when(is_numeric),
        Rewrite::new("R4 1*x", bin(Mul, int(1), x()), x()).when(is_numeric),
        Rewrite::new("R5 x*1.0", bin(Mul, x(), float(1.0)), x()).when(is_float),
        Rewrite::new("R5 1.0*x", bin(Mul, float(1.0), x()), x()).when(is_float),
        Rewrite::new("R6 x/1", bin(Div, x(), int(1)), x()).when(is_numeric),
        Rewrite::new("R7 x/1.0", bin(Div, x(), float(1.0)), x()).when(is_float),
        Rewrite::new("R8 x*0", bin(Mul, x(), int(0)), int(0))
            .when(|eg, s| class_total(eg, s["x"])),
        Rewrite::new("R8 0*x", bin(Mul, int(0), x()), int(0))
            .when(|eg, s| class_total(eg, s["x"])),
        Rewrite::new("R9 x*2", bin(Mul, x(), int(2)), bin(Add, x(), x()))
            .when(|eg, s| is_numeric(eg, s) && class_trivial(eg, s["x"])),
        Rewrite::new("R10 true&&x", bin(And, boolean(true), x()), x()).when(is_bool),
        Rewrite::new("R10 x&&true", bin(And, x(), boolean(true)), x()).when(is_bool),
        Rewrite::new("R11 false&&x", bin(And, boolean(false), x()), boolean(false)),
        Rewrite::new("R12 false||x", bin(Or, boolean(false), x()), x()).when(is_bool),
        Rewrite::new("R12 x||false", bin(Or, x(), boolean(false)), x()).when(is_bool),
        Rewrite::new("R13 true||x", bin(Or, boolean(true), x()), boolean(true)),
        Rewrite::new("R14 --x", un(UnaryOp::Neg, un(UnaryOp::Neg, x())), x()).when(is_float),
        Rewrite::new("R15 !!x", un(UnaryOp::Not, un(UnaryOp::Not, x())), x()).when(is_bool),
    ]
}

/// Node count, with multiply, divide, remainder and power at 2: so `x * 2 → x + x` is
/// taken, as strength reduction does.
pub struct MirCost;

impl Cost<MOp> for MirCost {
    fn cost(&self, op: &MOp, children: &[u64]) -> u64 {
        let own = match op {
            MOp::Bin(c) if matches!(BINOPS[*c as usize], BinOp::Mul | BinOp::Div | BinOp::Mod | BinOp::Pow) => 2,
            _ => 1,
        };
        children.iter().fold(own, |a, &c| a.saturating_add(c))
    }
}

// ----- MIR to e-graph and back ------------------------------------------------------------

fn is_arith(e: &MirExpr) -> bool {
    matches!(
        e.kind,
        MirExprKind::IntLit(_)
            | MirExprKind::FloatLit(_)
            | MirExprKind::BoolLit(_)
            | MirExprKind::Binary { .. }
            | MirExprKind::Unary { .. }
    )
}

fn add_tree(eg: &mut EGraph<MOp>, e: &MirExpr, leaves: &mut Vec<MirExpr>, slots: &Slots) -> Id {
    match &e.kind {
        MirExprKind::IntLit(n) => eg.add(Node::leaf(MOp::Int(*n))),
        MirExprKind::FloatLit(x) => eg.add(Node::leaf(MOp::Float(x.to_bits()))),
        MirExprKind::BoolLit(b) => eg.add(Node::leaf(MOp::Bool(*b))),
        MirExprKind::Binary { op, left, right } => {
            let (l, r) = (add_tree(eg, left, leaves, slots), add_tree(eg, right, leaves, slots));
            eg.add(Node::new(MOp::Bin(bin_code(*op)), vec![l, r]))
        }
        MirExprKind::Unary { op, operand } => {
            let x = add_tree(eg, operand, leaves, slots);
            eg.add(Node::new(MOp::Un(un_code(*op)), vec![x]))
        }
        _ => {
            let leaf = if matches!(e.kind, MirExprKind::Var(_) | MirExprKind::VarLocal { .. }) {
                Leaf::Var
            } else {
                Leaf::Other
            };
            leaves.push(e.clone());
            eg.add(Node::leaf(MOp::Opaque(leaves.len() as u32 - 1, leaf, kinds::of_expr(e, slots))))
        }
    }
}

/// The extracted tree as MIR, or `None` if turning the DAG into a tree would evaluate a
/// non-pure subterm (one with an `Other` leaf) more than once.
fn to_mir(rec: &RecExpr<MOp>, leaves: &[MirExpr]) -> Option<MirExpr> {
    let n = rec.nodes.len();
    let mut uses = vec![0usize; n];
    uses[n - 1] = 1;
    for node in &rec.nodes {
        for c in &node.children {
            uses[c.0 as usize] += 1;
        }
    }
    let mut pure = vec![true; n];
    for (i, node) in rec.nodes.iter().enumerate() {
        pure[i] = !matches!(node.op, MOp::Opaque(_, Leaf::Other, _)) && node.children.iter().all(|c| pure[c.0 as usize]);
        if uses[i] > 1 && !pure[i] {
            return None;
        }
    }
    fn build(rec: &RecExpr<MOp>, i: usize, leaves: &[MirExpr]) -> MirExpr {
        let node = &rec.nodes[i];
        let kid = |k: usize| Box::new(build(rec, node.children[k].0 as usize, leaves));
        let kind = match &node.op {
            MOp::Int(v) => MirExprKind::IntLit(*v),
            MOp::Float(b) => MirExprKind::FloatLit(f64::from_bits(*b)),
            MOp::Bool(b) => MirExprKind::BoolLit(*b),
            MOp::Bin(c) => MirExprKind::Binary { op: BINOPS[*c as usize], left: kid(0), right: kid(1) },
            MOp::Un(c) => MirExprKind::Unary { op: UNOPS[*c as usize], operand: kid(0) },
            MOp::Opaque(k, ..) => return leaves[*k as usize].clone(),
        };
        MirExpr { kind }
    }
    Some(build(rec, n - 1, leaves))
}

/// Rewrite one maximal arithmetic tree in place. Returns the number of rule unions that
/// merged classes (0: the tree is left untouched).
fn optimize_root(e: &mut MirExpr, slots: &Slots) -> usize {
    let mut eg = EGraph::new();
    let mut leaves = Vec::new();
    let root = add_tree(&mut eg, e, &mut leaves, slots);
    let report = saturate(&mut eg, &rules(), Limits::default());
    let unions: usize = report.rule_unions.iter().sum();
    if unions == 0 {
        return 0;
    }
    let (_, best) = extract(&eg, root, &MirCost);
    match to_mir(&best, &leaves) {
        Some(new) => {
            *e = new;
            unions
        }
        None => 0,
    }
}

// ----- traversal (the same places strength reduction visits) ------------------------------

fn visit_body(body: &mut MirBody, slots: &Slots) -> usize {
    let mut n = 0;
    for stmt in &mut body.stmts {
        n += visit_stmt(stmt, slots);
    }
    if let Some(e) = &mut body.result {
        n += visit(e, slots);
    }
    n
}

fn visit_stmt(stmt: &mut MirStmt, slots: &Slots) -> usize {
    match stmt {
        MirStmt::Let { init, .. } => visit(init, slots),
        MirStmt::Expr(e) => visit(e, slots),
        MirStmt::If { cond, then_body, else_body } => {
            visit(cond, slots) + visit_body(then_body, slots) + else_body.as_mut().map_or(0, |b| visit_body(b, slots))
        }
        MirStmt::While { cond, body } => visit(cond, slots) + visit_body(body, slots),
        MirStmt::Return(e) => e.as_mut().map_or(0, |e| visit(e, slots)),
        MirStmt::Break | MirStmt::Continue => 0,
        MirStmt::NoGcBlock(body) => visit_body(body, slots),
    }
}

/// Visit an expression: an arithmetic tree is optimized as a whole, after its opaque
/// leaves; anything else has its children visited.
fn visit(e: &mut MirExpr, slots: &Slots) -> usize {
    if is_arith(e) {
        visit_leaves(e, slots) + optimize_root(e, slots)
    } else {
        visit_children(e, slots)
    }
}

fn visit_leaves(e: &mut MirExpr, slots: &Slots) -> usize {
    match &mut e.kind {
        MirExprKind::Binary { left, right, .. } => visit_leaves(left, slots) + visit_leaves(right, slots),
        MirExprKind::Unary { operand, .. } => visit_leaves(operand, slots),
        MirExprKind::IntLit(_) | MirExprKind::FloatLit(_) | MirExprKind::BoolLit(_) => 0,
        _ => visit_children(e, slots),
    }
}

fn visit_children(e: &mut MirExpr, slots: &Slots) -> usize {
    match &mut e.kind {
        MirExprKind::DeclaredFloat { operand, .. } => visit(operand, slots),
        MirExprKind::Call { callee, args } => visit(callee, slots) + args.iter_mut().map(|a| visit(a, slots)).sum::<usize>(),
        MirExprKind::Block(body) => visit_body(body, slots),
        MirExprKind::If { cond, then_body, else_body } => {
            visit(cond, slots) + visit_body(then_body, slots) + else_body.as_mut().map_or(0, |b| visit_body(b, slots))
        }
        // The body runs in the frame of whoever calls the lambda.
        MirExprKind::Lambda { body, .. } => visit(body, &Slots::UNKNOWN),
        _ => 0,
    }
}

/// The `"egraph"` pass over one function. Returns the number of rule unions applied.
pub fn egraph_fn(func: &mut MirFunction) -> usize {
    let slots = kinds::of_function(func);
    visit_body(&mut func.body, &slots)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `oracles/rule_cert_egraph.txt` is what CI proves with Z3. It must say what `rules()` says:
    /// the same two sides, each kind of `x` that the condition admits, and `pure` only where the
    /// condition refuses an operand that may print or fail.
    #[test]
    fn the_rules_that_z3_proves_are_these_rules() {
        fn text(p: &Pattern<MOp>, kind: char) -> String {
            match p {
                Pattern::Var(v) => format!("{v}{kind}"),
                Pattern::Node(MOp::Int(n), _) => n.to_string(),
                Pattern::Node(MOp::Float(b), _) => format!("{:?}", f64::from_bits(*b)),
                Pattern::Node(MOp::Bool(b), _) => b.to_string(),
                Pattern::Node(MOp::Un(c), a) => {
                    let op = match UNOPS[*c as usize] {
                        UnaryOp::Neg => "-",
                        UnaryOp::Not => "!",
                        UnaryOp::BitNot => "~",
                    };
                    format!("({op}{})", text(&a[0], kind))
                }
                Pattern::Node(MOp::Bin(c), a) => {
                    let op = match BINOPS[*c as usize] {
                        BinOp::Add => "+",
                        BinOp::Sub => "-",
                        BinOp::Mul => "*",
                        BinOp::Div => "/",
                        BinOp::And => "&&",
                        BinOp::Or => "||",
                        other => panic!("write {other:?} as rule_cert.py reads it"),
                    };
                    format!("({} {op} {})", text(&a[0], kind), text(&a[1], kind))
                }
                Pattern::Node(MOp::Opaque(..), _) => panic!("a rule has no opaque leaf"),
            }
        }
        let mut want = Vec::new();
        for r in rules() {
            want.push(format!("# {}", r.name));
            for (kind, letter) in [(Kind::Int, 'i'), (Kind::Float, 'f'), (Kind::Bool, 'b')] {
                let admits = |leaf: Leaf| {
                    let mut eg = EGraph::new();
                    let x = eg.add(Node::new(MOp::Opaque(0, leaf, kind), vec![]));
                    let s = Subst::from([("x".to_string(), x)]);
                    r.condition.as_ref().map_or(true, |c| c(&eg, &s))
                };
                if admits(Leaf::Var) {
                    let pure = if admits(Leaf::Other) { String::new() } else { format!(" | pure x{letter}") };
                    want.push(format!("{} -> {}{pure}", text(&r.lhs, letter), text(&r.rhs, letter)));
                }
            }
        }
        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../../oracles/rule_cert_egraph.txt");
        let file = std::fs::read_to_string(path).unwrap();
        let got: Vec<&str> = file.lines().skip_while(|l| !l.starts_with("# R1 ")).collect();
        assert_eq!(got, want);
    }

    fn lit_i(n: i64) -> MirExpr {
        MirExpr { kind: MirExprKind::IntLit(n) }
    }
    fn lit_f(x: f64) -> MirExpr {
        MirExpr { kind: MirExprKind::FloatLit(x) }
    }
    fn var(n: &str) -> MirExpr {
        MirExpr { kind: MirExprKind::Var(n.into()) }
    }
    fn call(n: &str) -> MirExpr {
        MirExpr { kind: MirExprKind::Call { callee: Box::new(var(n)), args: vec![] } }
    }
    fn b(op: BinOp, l: MirExpr, r: MirExpr) -> MirExpr {
        MirExpr { kind: MirExprKind::Binary { op, left: Box::new(l), right: Box::new(r) } }
    }
    fn u(op: UnaryOp, x: MirExpr) -> MirExpr {
        MirExpr { kind: MirExprKind::Unary { op, operand: Box::new(x) } }
    }
    fn run(mut e: MirExpr) -> (usize, String) {
        let n = visit(&mut e, &Slots::UNKNOWN);
        (n, format!("{:?}", e.kind))
    }

    #[test]
    fn every_operator_round_trips() {
        for op in BINOPS {
            assert_eq!(BINOPS[bin_code(op) as usize], op);
        }
        for op in UNOPS {
            assert_eq!(UNOPS[un_code(op) as usize], op);
        }
    }

    #[test]
    fn identities_on_typed_literal_trees_fire() {
        let five = b(BinOp::Add, lit_i(2), lit_i(3));
        let (n, got) = run(b(BinOp::Mul, five.clone(), lit_i(1)));
        assert!(n > 0);
        assert_eq!(got, format!("{:?}", five.kind));
    }

    #[test]
    fn no_identity_fires_on_an_unknown_variable() {
        // `x * 1` with `x` untyped could be `"a" * 1`, an error the rewrite would erase.
        let (n, _) = run(b(BinOp::Mul, var("x"), lit_i(1)));
        assert_eq!(n, 0);
    }

    #[test]
    fn float_add_zero_never_fires() {
        // `-0.0 + 0` is `+0.0`: R1 is Int only.
        let (n, _) = run(b(BinOp::Add, lit_f(-0.0), lit_i(0)));
        assert_eq!(n, 0);
    }

    #[test]
    fn sub_minus_zero_float_never_fires() {
        // `x - (-0.0)` is not `x` for `x = -0.0`; only `+0.0` qualifies (R3).
        let (n, _) = run(b(BinOp::Sub, lit_f(1.5), lit_f(-0.0)));
        assert_eq!(n, 0);
    }

    #[test]
    fn a_call_is_never_dropped_or_duplicated() {
        // `f() * 0` must still call f; `f() * 2` must not become `f() + f()`.
        assert_eq!(run(b(BinOp::Mul, call("f"), lit_i(0))).0, 0);
        assert_eq!(run(b(BinOp::Mul, call("f"), lit_i(2))).0, 0);
    }

    #[test]
    fn times_two_becomes_a_sum_of_a_trivial_operand() {
        let (n, got) = run(b(BinOp::Mul, lit_f(1.5), lit_i(2)));
        assert!(n > 0);
        assert_eq!(got, format!("{:?}", b(BinOp::Add, lit_f(1.5), lit_f(1.5)).kind));
    }

    #[test]
    fn double_negation_and_boolean_identities() {
        let (_, got) = run(u(UnaryOp::Neg, u(UnaryOp::Neg, lit_f(-0.0))));
        assert_eq!(got, format!("{:?}", lit_f(-0.0).kind));
        // `-` is an error for the smallest Int.
        assert_eq!(run(u(UnaryOp::Neg, u(UnaryOp::Neg, lit_i(7)))).0, 0);
        let t = MirExpr { kind: MirExprKind::BoolLit(true) };
        let cmp = b(BinOp::Lt, lit_i(1), lit_i(2));
        let (_, got) = run(b(BinOp::And, t, cmp.clone()));
        assert_eq!(got, format!("{:?}", cmp.kind));
        // `false && f()` is `false` without calling f, as at runtime.
        let f = MirExpr { kind: MirExprKind::BoolLit(false) };
        let (_, got) = run(b(BinOp::And, f.clone(), call("g")));
        assert_eq!(got, format!("{:?}", f.kind));
    }

    #[test]
    fn calls_inside_are_visited() {
        // The argument `(2 + 3) * 1` sits under a call; it is still rewritten.
        let five = b(BinOp::Add, lit_i(2), lit_i(3));
        let mut e = MirExpr {
            kind: MirExprKind::Call { callee: Box::new(var("print")), args: vec![b(BinOp::Mul, five.clone(), lit_i(1))] },
        };
        assert!(visit(&mut e, &Slots::UNKNOWN) > 0);
        let MirExprKind::Call { args, .. } = &e.kind else { unreachable!() };
        assert_eq!(format!("{:?}", args[0].kind), format!("{:?}", five.kind));
    }
}

/// DAPP Phase 4 step 5: "a rule match implies its side conditions", planned as a Kani
/// harness (owner decision Q3: Kani does not run here), as a seeded property test.
///
/// A rule's condition asks an e-class for its kind, "cannot fail" and "trivial". Those
/// answers must be strength reduction's own (`optimize::static_kind`, `is_int_total`,
/// `is_trivial_operand`) on the subtree the class came from, before saturation and after.
#[cfg(test)]
mod properties {
    use super::*;
    use cjc_egraph::Why;
    use crate::optimize::{is_int_total, is_trivial_operand};

    /// SplitMix64, as in `cjc-repro`.
    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        }
        fn below(&mut self, n: usize) -> usize {
            (self.next() % n as u64) as usize
        }
    }

    const INTS: [i64; 7] = [0, 1, 2, -1, 7, i64::MIN, i64::MAX];
    const FLOATS: [f64; 8] = [0.0, -0.0, 1.0, 2.0, 1.5, f64::NAN, f64::INFINITY, f64::MIN_POSITIVE / 4.0];

    fn gen(rng: &mut Rng, depth: u32, calls: &mut u32) -> MirExpr {
        let leaf = depth == 0 || rng.below(4) == 0;
        let kind = if leaf {
            match rng.below(6) {
                0 | 1 => MirExprKind::IntLit(INTS[rng.below(INTS.len())]),
                2 => MirExprKind::FloatLit(FLOATS[rng.below(FLOATS.len())]),
                3 => MirExprKind::BoolLit(rng.below(2) == 0),
                4 => match rng.below(5) {
                    0 => MirExprKind::Var("x".into()),
                    s => MirExprKind::VarLocal { name: format!("s{s}"), slot: s as u32 - 1 },
                },
                _ => {
                    *calls += 1;
                    let callee = MirExpr { kind: MirExprKind::Var(format!("f{calls}")) };
                    MirExprKind::Call { callee: Box::new(callee), args: vec![] }
                }
            }
        } else if rng.below(5) == 0 {
            let op = UNOPS[rng.below(UNOPS.len())];
            MirExprKind::Unary { op, operand: Box::new(gen(rng, depth - 1, calls)) }
        } else {
            // Bias towards the operators the rules use.
            let op = if rng.below(2) == 0 {
                [BinOp::Add, BinOp::Sub, BinOp::Mul, BinOp::Div, BinOp::And, BinOp::Or][rng.below(6)]
            } else {
                BINOPS[rng.below(BINOPS.len())]
            };
            let (mut l, mut r) = (gen(rng, depth - 1, calls), gen(rng, depth - 1, calls));
            // A third of the time, one side is a literal the rules match on.
            if rng.below(3) == 0 {
                const UNITS: [MirExprKind; 7] = [
                    MirExprKind::IntLit(0),
                    MirExprKind::IntLit(1),
                    MirExprKind::IntLit(2),
                    MirExprKind::FloatLit(0.0),
                    MirExprKind::FloatLit(1.0),
                    MirExprKind::BoolLit(true),
                    MirExprKind::BoolLit(false),
                ];
                let unit = MirExpr { kind: UNITS[rng.below(UNITS.len())].clone() };
                if rng.below(2) == 0 { l = unit } else { r = unit }
            }
            MirExprKind::Binary { op, left: Box::new(l), right: Box::new(r) }
        };
        MirExpr { kind }
    }

    /// The class id of every subtree, found by walking in `add_tree`'s order and looking
    /// each node up (opaque leaves are numbered left to right).
    fn subtree_ids<'a>(eg: &EGraph<MOp>, e: &'a MirExpr, next_leaf: &mut u32, out: &mut Vec<(&'a MirExpr, Id)>, slots: &Slots) -> Id {
        let node = match &e.kind {
            MirExprKind::IntLit(n) => Node::leaf(MOp::Int(*n)),
            MirExprKind::FloatLit(x) => Node::leaf(MOp::Float(x.to_bits())),
            MirExprKind::BoolLit(b) => Node::leaf(MOp::Bool(*b)),
            MirExprKind::Binary { op, left, right } => {
                let l = subtree_ids(eg, left, next_leaf, out, slots);
                let r = subtree_ids(eg, right, next_leaf, out, slots);
                Node::new(MOp::Bin(bin_code(*op)), vec![l, r])
            }
            MirExprKind::Unary { op, operand } => {
                let x = subtree_ids(eg, operand, next_leaf, out, slots);
                Node::new(MOp::Un(un_code(*op)), vec![x])
            }
            k => {
                let leaf = if matches!(k, MirExprKind::Var(_) | MirExprKind::VarLocal { .. }) { Leaf::Var } else { Leaf::Other };
                *next_leaf += 1;
                Node::leaf(MOp::Opaque(*next_leaf - 1, leaf, kinds::of_expr(e, slots)))
            }
        };
        let id = eg.lookup(&node).expect("every subtree is in the e-graph");
        out.push((e, id));
        id
    }

    fn calls_in(e: &MirExpr, out: &mut Vec<String>) {
        match &e.kind {
            MirExprKind::Call { callee, .. } => out.push(format!("{:?}", callee.kind)),
            MirExprKind::Binary { left, right, .. } => {
                calls_in(left, out);
                calls_in(right, out);
            }
            MirExprKind::Unary { operand, .. } => calls_in(operand, out),
            _ => {}
        }
    }

    fn has_short_circuit(e: &MirExpr) -> bool {
        match &e.kind {
            MirExprKind::Binary { op, left, right } => {
                matches!(op, BinOp::And | BinOp::Or) || has_short_circuit(left) || has_short_circuit(right)
            }
            MirExprKind::Unary { operand, .. } => has_short_circuit(operand),
            _ => false,
        }
    }

    #[test]
    fn class_analyses_are_strength_reductions_before_and_after_saturation() {
        let mut rng = Rng(20261222);
        let slots = Slots::of(&[Kind::Int, Kind::Float, Kind::Bool, Kind::Unknown]);
        let names: Vec<String> = rules().iter().map(|r| r.name.clone()).collect();
        let (mut per_rule, mut checked) = (vec![0usize; names.len()], 0usize);
        for case in 0..10_000 {
            let mut calls = 0;
            let tree = gen(&mut rng, 4, &mut calls);
            let mut eg = EGraph::new();
            let mut leaves = Vec::new();
            let root = add_tree(&mut eg, &tree, &mut leaves, &slots);
            let mut subs = Vec::new();
            let found = subtree_ids(&eg, &tree, &mut 0, &mut subs, &slots);
            assert_eq!(eg.find(found), eg.find(root), "case {case}");

            // Before saturation: each class answers exactly as strength reduction does.
            for &(t, id) in &subs {
                assert_eq!(class_kind(&eg, id, &mut BTreeSet::new()), kinds::of_expr(t, &slots), "case {case}: kind of {t:?}");
                assert_eq!(class_total(&eg, id), is_int_total(t, &slots), "case {case}: total {t:?}");
                assert_eq!(class_trivial(&eg, id), is_trivial_operand(t), "case {case}: trivial {t:?}");
                checked += 1;
            }

            // A match the condition accepts satisfies strength reduction's own predicate for
            // that rule on the subtree `x` came from (the design's Kani property).
            let table = rules();
            for (i, rule) in table.iter().enumerate() {
                for (_, subst) in rule.lhs.search(&eg) {
                    if !rule.condition.as_ref().map_or(true, |c| c(&eg, &subst)) {
                        continue;
                    }
                    per_rule[i] += 1;
                    let x = eg.find(subst["x"]);
                    let ts: Vec<&MirExpr> = subs.iter().filter(|(_, id)| eg.find(*id) == x).map(|(t, _)| *t).collect();
                    let sr = |t: &MirExpr| -> bool {
                        let k = kinds::of_expr(t, &slots);
                        match rule.name.split(' ').next().unwrap() {
                            "R1" => k == Kind::Int,
                            "R2" | "R4" | "R6" => k.is_numeric(),
                            "R3" | "R5" | "R7" | "R14" => k == Kind::Float,
                            "R8" => is_int_total(t, &slots),
                            "R9" => k.is_numeric() && is_trivial_operand(t),
                            "R10" | "R12" | "R15" => k == Kind::Bool,
                            "R11" | "R13" => true,
                            other => panic!("rule {other} has no predicate here"),
                        }
                    };
                    assert!(!ts.is_empty() && ts.iter().all(|t| sr(t)), "case {case}: {} on {ts:?}", rule.name);
                }
            }

            saturate(&mut eg, &table, Limits::default());

            // After: no class holds nodes of two different known kinds (so "the first known
            // kind" is the kind), known facts survive, and nothing new becomes total.
            for (id, class) in eg.classes() {
                let kinds: BTreeSet<String> = class
                    .nodes
                    .iter()
                    .map(|n| node_kind(&eg, n, &mut BTreeSet::new()))
                    .filter(|&k| k != Kind::Unknown)
                    .map(|k| format!("{k:?}"))
                    .collect();
                assert!(kinds.len() <= 1, "case {case}: class {id:?} has kinds {kinds:?}");
            }
            for &(t, id) in &subs {
                let k = kinds::of_expr(t, &slots);
                if k != Kind::Unknown {
                    assert_eq!(class_kind(&eg, id, &mut BTreeSet::new()), k, "case {case}: {t:?}");
                }
                if is_int_total(t, &slots) {
                    assert!(class_total(&eg, id), "case {case}: {t:?}");
                }
            }

            // The whole pass: the kind is kept, and calls are never added, duplicated or
            // reordered; one may be dropped only behind `&&`/`||` (R11, R13), where the
            // runtime would not have evaluated it either.
            let mut out = tree.clone();
            visit(&mut out, &slots);
            let k = kinds::of_expr(&tree, &slots);
            if k != Kind::Unknown {
                assert_eq!(kinds::of_expr(&out, &slots), k, "case {case}");
            }
            let (mut before, mut after) = (Vec::new(), Vec::new());
            calls_in(&tree, &mut before);
            calls_in(&out, &mut after);
            if has_short_circuit(&tree) {
                let mut it = before.iter();
                assert!(after.iter().all(|c| it.any(|b| b == c)), "case {case}: {before:?} -> {after:?}");
            } else {
                assert_eq!(before, after, "case {case}");
            }
        }
        // Guard against a property that holds because nothing happened: every rule form
        // fires somewhere in the 10,000 trees.
        let never: Vec<&String> = names.iter().zip(&per_rule).filter(|(_, &n)| n == 0).map(|(r, _)| r).collect();
        eprintln!("accepted matches per rule {per_rule:?}, subtrees checked {checked}");
        assert!(never.is_empty() && checked > 20_000, "rules that never fired: {never:?}");
    }

    /// Saturate `e`'s e-graph; returns it with the root and the extracted tree.
    fn saturated(e: &MirExpr) -> (EGraph<MOp>, Id, RecExpr<MOp>) {
        let mut eg = EGraph::new();
        let root = add_tree(&mut eg, e, &mut Vec::new(), &Slots::UNKNOWN);
        saturate(&mut eg, &rules(), Limits::default());
        let (_, best) = extract(&eg, root, &MirCost);
        (eg, root, best)
    }

    /// The node as text, by its children as first added.
    fn show(eg: &EGraph<MOp>, id: Id) -> String {
        let n = eg.node(id);
        let kid = |i: usize| show(eg, n.children[i]);
        match &n.op {
            MOp::Int(v) => v.to_string(),
            MOp::Float(b) => format!("{:?}", f64::from_bits(*b)),
            MOp::Bool(b) => b.to_string(),
            MOp::Opaque(k, ..) => format!("leaf{k}"),
            MOp::Un(c) => format!("{:?}({})", UNOPS[*c as usize], kid(0)),
            MOp::Bin(c) => format!("{:?}({}, {})", BINOPS[*c as usize], kid(0), kid(1)),
        }
    }

    /// Check the proof that `a = b` and write it to `out`, indented by `depth`. A rule step
    /// must be an instance of that rule, in one direction, with its condition true; a
    /// congruence step must join equal operators whose children are proved equal in turn.
    /// Returns the number of rule steps.
    fn replay(eg: &EGraph<MOp>, table: &[Rewrite<MOp>], a: Id, b: Id, depth: usize, out: &mut Vec<String>) -> usize {
        let steps = eg.explain(a, b).expect("equal nodes have an explanation");
        let (mut at, mut used) = (a, 0);
        for s in &steps {
            assert_eq!(s.from, at, "the chain is connected");
            at = s.to;
            let line = |why: &str| format!("{}{} = {}  [{why}]", "  ".repeat(depth), show(eg, s.from), show(eg, s.to));
            match &s.why {
                Why::Rule(name) => {
                    let r = table.iter().find(|r| &r.name == name).expect("a rule of the pass");
                    let instance = |l: Id, rhs: Id| {
                        r.lhs.match_node(eg, eg.node(l), &Subst::new()).iter().any(|sub| {
                            let mut probe = eg.clone();
                            let made = r.rhs.instantiate(&mut probe, sub);
                            let same_op = match &r.rhs {
                                Pattern::Node(op, _) => *op == eg.node(rhs).op,
                                Pattern::Var(_) => true,
                            };
                            r.condition.as_ref().map_or(true, |c| c(eg, sub)) && same_op && probe.find(made) == probe.find(rhs)
                        })
                    };
                    assert!(instance(s.from, s.to) || instance(s.to, s.from), "not an instance: {}", line(name));
                    out.push(line(name));
                    used += 1;
                }
                Why::Congruence => {
                    let (p, q) = (eg.node(s.from).clone(), eg.node(s.to).clone());
                    assert_eq!((&p.op, p.children.len()), (&q.op, q.children.len()), "{}", line("congruence"));
                    out.push(line("congruence"));
                    for (&x, &y) in p.children.iter().zip(&q.children) {
                        used += replay(eg, table, x, y, depth + 1, out);
                    }
                }
                Why::Given(g) => panic!("the pass states no facts of its own: {g}"),
            }
        }
        assert_eq!(at, b, "the chain ends at the result");
        used
    }

    /// Check the proof that node `a`, read as the term it was added as, equals entry `t` of
    /// the extracted tree. `explain` alone is not enough: `x * 1 < 7` and `x < 7` are one
    /// node once `x * 1 = x`, so their chain is empty and the rewrite is in the children.
    fn prove(eg: &EGraph<MOp>, table: &[Rewrite<MOp>], a: Id, best: &RecExpr<MOp>, t: usize, depth: usize, out: &mut Vec<String>) -> usize {
        fn class_of(eg: &EGraph<MOp>, best: &RecExpr<MOp>, t: usize) -> Id {
            let kids = best.nodes[t].children.iter().map(|c| class_of(eg, best, c.0 as usize)).collect();
            eg.lookup(&Node::new(best.nodes[t].op.clone(), kids)).expect("the extracted tree is in the e-graph")
        }
        let at = class_of(eg, best, t);
        let mut used = replay(eg, table, a, at, depth, out);
        assert_eq!(eg.node(at).op, best.nodes[t].op);
        for (&x, c) in eg.node(at).children.iter().zip(&best.nodes[t].children) {
            used += prove(eg, table, x, best, c.0 as usize, depth + 1, out);
        }
        used
    }

    fn show_tree(best: &RecExpr<MOp>, t: usize) -> String {
        let mut plain = EGraph::new();
        let mut ids: Vec<Id> = Vec::new();
        for n in &best.nodes[..=t] {
            ids.push(plain.add(Node::new(n.op.clone(), n.children.iter().map(|c| ids[c.0 as usize]).collect())));
        }
        show(&plain, ids[t])
    }

    /// The proof chain journal 0055 cites.
    #[test]
    fn the_cited_explanation() {
        let bin = |op, l, r| MirExpr { kind: MirExprKind::Binary { op, left: Box::new(l), right: Box::new(r) } };
        let int = |n| MirExpr { kind: MirExprKind::IntLit(n) };
        // ((2 + 3) * 1 - 0) < 7
        let e = bin(BinOp::Mul, bin(BinOp::Add, int(2), int(3)), int(1));
        let e = bin(BinOp::Lt, bin(BinOp::Sub, e, int(0)), int(7));
        let (eg, root, best) = saturated(&e);
        let mut out = Vec::new();
        prove(&eg, &rules(), root, &best, best.nodes.len() - 1, 0, &mut out);
        assert_eq!(show_tree(&best, best.nodes.len() - 1), "Lt(Add(2, 3), 7)");
        assert_eq!(
            out,
            [
                "  Sub(Mul(Add(2, 3), 1), 0) = Mul(Add(2, 3), 1)  [R2 x-0]",
                "  Mul(Add(2, 3), 1) = Add(2, 3)  [R4 x*1]",
            ]
        );
    }

    #[test]
    fn every_rewrite_the_pass_makes_has_a_replayable_proof() {
        let (table, mut rng) = (rules(), Rng(20261222));
        let (mut changed, mut steps) = (0usize, 0usize);
        for _ in 0..10_000 {
            let tree = gen(&mut rng, 4, &mut 0);
            let (eg, root, best) = saturated(&tree);
            let last = best.nodes.len() - 1;
            let used = prove(&eg, &table, root, &best, last, 0, &mut Vec::new());
            // The tree changed exactly when the proof uses a rule.
            assert_eq!(show(&eg, root) != show_tree(&best, last), used > 0, "{tree:?}");
            changed += usize::from(used > 0);
            steps += used;
        }
        eprintln!("{changed} rewritten trees, {steps} rule steps replayed");
        assert!(changed > 500, "only {changed} trees changed");
    }
}
