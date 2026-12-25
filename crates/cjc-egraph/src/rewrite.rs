//! Patterns, rewrite rules and bounded equality saturation.

use std::collections::BTreeMap;
use std::fmt::Debug;

use crate::egraph::{EGraph, Id, Node, Why};

/// A pattern: a variable, or an operator applied to sub-patterns.
#[derive(Clone, PartialEq, Eq, PartialOrd, Ord, Debug)]
pub enum Pattern<O> {
    Var(String),
    Node(O, Vec<Pattern<O>>),
}

/// A substitution from pattern variables to class representatives.
pub type Subst = BTreeMap<String, Id>;

impl<O: Clone + Ord + Debug> Pattern<O> {
    pub fn var(name: &str) -> Self {
        Pattern::Var(name.to_string())
    }

    /// Every way this pattern matches some node of class `class`, extending `subst`.
    fn match_class(&self, eg: &EGraph<O>, class: Id, subst: &Subst) -> Vec<Subst> {
        let class = eg.find(class);
        match self {
            Pattern::Var(v) => match subst.get(v) {
                Some(&bound) if eg.find(bound) == class => vec![subst.clone()],
                Some(_) => vec![],
                None => {
                    let mut s = subst.clone();
                    s.insert(v.clone(), class);
                    vec![s]
                }
            },
            Pattern::Node(..) => {
                let mut out = Vec::new();
                for node in &eg.class(class).nodes {
                    out.extend(self.match_node(eg, node, subst));
                }
                out
            }
        }
    }

    /// Every way this pattern matches `node` itself (not other nodes of its class),
    /// extending `subst`. Used by searching and by explanation checkers.
    pub fn match_node(&self, eg: &EGraph<O>, node: &Node<O>, subst: &Subst) -> Vec<Subst> {
        match self {
            Pattern::Var(_) => unreachable!("a variable matches a class, not a node"),
            Pattern::Node(op, kids) => {
                if *op != node.op || kids.len() != node.children.len() {
                    return vec![];
                }
                let mut partial = vec![subst.clone()];
                for (kid, &child) in kids.iter().zip(&node.children) {
                    partial = partial.iter().flat_map(|s| kid.match_class(eg, child, s)).collect();
                    if partial.is_empty() {
                        break;
                    }
                }
                partial
            }
        }
    }

    /// Every match in the graph, by class in ascending id order. `eg` must be rebuilt.
    pub fn search(&self, eg: &EGraph<O>) -> Vec<(Id, Subst)> {
        let mut out = Vec::new();
        for (id, _) in eg.classes() {
            let mut found = self.match_class(eg, id, &Subst::new());
            found.sort();
            found.dedup();
            out.extend(found.into_iter().map(|s| (id, s)));
        }
        out
    }

    /// Add the pattern's term under `subst`; returns its node id.
    pub fn instantiate(&self, eg: &mut EGraph<O>, subst: &Subst) -> Id {
        match self {
            Pattern::Var(v) => *subst.get(v).unwrap_or_else(|| panic!("unbound pattern variable `{v}`")),
            Pattern::Node(op, kids) => {
                let children = kids.iter().map(|k| k.instantiate(eg, subst)).collect();
                eg.add(Node::new(op.clone(), children))
            }
        }
    }
}

/// A side condition: given the graph and a match, may the rule fire here?
pub type Condition<O> = Box<dyn Fn(&EGraph<O>, &Subst) -> bool>;

/// A rewrite rule `lhs → rhs`, optionally guarded. In an e-graph a rule adds the
/// equality `lhs = rhs`; it never removes `lhs`.
pub struct Rewrite<O> {
    pub name: String,
    pub lhs: Pattern<O>,
    pub rhs: Pattern<O>,
    pub condition: Option<Condition<O>>,
}

impl<O: Clone + Ord + Debug> Rewrite<O> {
    pub fn new(name: &str, lhs: Pattern<O>, rhs: Pattern<O>) -> Self {
        Rewrite { name: name.to_string(), lhs, rhs, condition: None }
    }

    pub fn when(mut self, condition: impl Fn(&EGraph<O>, &Subst) -> bool + 'static) -> Self {
        self.condition = Some(Box::new(condition));
        self
    }
}

/// Limits for [`saturate`]. Counts only: a time limit would make the result depend on
/// the machine.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Limits {
    pub iterations: usize,
    pub nodes: usize,
}

impl Default for Limits {
    fn default() -> Self {
        Limits { iterations: 30, nodes: 10_000 }
    }
}

/// Why saturation stopped.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stop {
    /// An iteration found nothing new: every rule's consequences are present.
    Saturated,
    IterationLimit,
    NodeLimit,
}

/// What [`saturate`] did.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Report {
    pub stop: Stop,
    pub iterations: usize,
    /// Rule unions that merged two classes, per iteration.
    pub rule_unions: Vec<usize>,
    /// Congruence unions performed by rebuild, per iteration.
    pub congruence_unions: Vec<usize>,
}

/// Apply `rules` until nothing changes or a limit is hit.
///
/// Each iteration: (1) search every rule on the rebuilt graph, in rule order, keeping the
/// matches whose condition holds; (2) add every right-hand side (adds never change
/// classes, so the left-hand sides are found as they were); (3) union each pair, recording
/// the rule; (4) rebuild. Searching before applying makes the result independent of the
/// order matches are applied in.
pub fn saturate<O: Clone + Ord + Debug>(eg: &mut EGraph<O>, rules: &[Rewrite<O>], limits: Limits) -> Report {
    let mut report = Report { stop: Stop::IterationLimit, iterations: 0, rule_unions: vec![], congruence_unions: vec![] };
    eg.rebuild();
    for _ in 0..limits.iterations {
        report.iterations += 1;
        let mut matches = Vec::new();
        for rule in rules {
            for (_, subst) in rule.lhs.search(eg) {
                if rule.condition.as_ref().is_none_or(|c| c(eg, &subst)) {
                    matches.push((rule, subst));
                }
            }
        }
        let nodes_before = eg.node_count();
        let mut pairs = Vec::with_capacity(matches.len());
        for (rule, subst) in &matches {
            let l = rule.lhs.instantiate(eg, subst);
            let r = rule.rhs.instantiate(eg, subst);
            pairs.push((l, r, rule.name.clone()));
        }
        let mut unions = 0;
        for (l, r, name) in pairs {
            if eg.union(l, r, Why::Rule(name)) {
                unions += 1;
            }
        }
        report.rule_unions.push(unions);
        report.congruence_unions.push(eg.rebuild());
        if eg.node_count() > limits.nodes {
            report.stop = Stop::NodeLimit;
            return report;
        }
        if unions == 0 && eg.node_count() == nodes_before {
            report.stop = Stop::Saturated;
            return report;
        }
    }
    report
}
