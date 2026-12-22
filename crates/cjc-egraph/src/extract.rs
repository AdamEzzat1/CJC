//! Cost-based extraction: the cheapest expression equal to a class.

use std::collections::BTreeMap;
use std::fmt::Debug;

use crate::egraph::{EGraph, Id, Node};

/// A cost model: the cost of `op` given its children's costs. Must be at least 1 per node
/// and monotone in the children, so cheapest-first converges.
pub trait Cost<O> {
    fn cost(&self, op: &O, children: &[u64]) -> u64;
}

/// Counts nodes.
pub struct AstSize;

impl<O> Cost<O> for AstSize {
    fn cost(&self, _: &O, children: &[u64]) -> u64 {
        children.iter().fold(1u64, |a, &c| a.saturating_add(c))
    }
}

/// An extracted expression: nodes in post-order, children pointing at earlier entries
/// (`Id(i)` is entry `i`). Shared subterms appear once. The last entry is the root.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct RecExpr<O> {
    pub nodes: Vec<Node<O>>,
}

/// The cheapest expression in `root`'s class under `cost`, and its cost.
///
/// Bottom-up fixed point: repeat over classes in ascending id order, giving each class the
/// cheapest node whose children all have a cost; ties go to the smaller node in `Node`'s
/// order. A class is improved only by a strictly better (cost, node) pair, so the loop
/// ends. `eg` must be rebuilt.
pub fn extract<O: Clone + Ord + Debug>(eg: &EGraph<O>, root: Id, cost: &impl Cost<O>) -> (u64, RecExpr<O>) {
    assert!(eg.is_clean(), "extract needs a rebuilt e-graph");
    let mut best: BTreeMap<Id, (u64, Node<O>)> = BTreeMap::new();
    loop {
        let mut changed = false;
        for (id, class) in eg.classes() {
            for node in &class.nodes {
                let kids: Option<Vec<u64>> = node.children.iter().map(|c| best.get(&eg.find(*c)).map(|b| b.0)).collect();
                let Some(kids) = kids else { continue };
                let c = cost.cost(&node.op, &kids);
                let better = match best.get(&id) {
                    None => true,
                    Some((bc, bn)) => c < *bc || (c == *bc && node < bn),
                };
                if better {
                    best.insert(id, (c, node.clone()));
                    changed = true;
                }
            }
        }
        if !changed {
            break;
        }
    }
    let root = eg.find(root);
    let total = best.get(&root).expect("root class has a finite-cost node").0;
    let mut out = RecExpr { nodes: Vec::new() };
    let mut placed: BTreeMap<Id, Id> = BTreeMap::new();
    emit(eg, &best, root, &mut out, &mut placed);
    (total, out)
}

fn emit<O: Clone + Ord + Debug>(
    eg: &EGraph<O>,
    best: &BTreeMap<Id, (u64, Node<O>)>,
    class: Id,
    out: &mut RecExpr<O>,
    placed: &mut BTreeMap<Id, Id>,
) -> Id {
    if let Some(&at) = placed.get(&class) {
        return at;
    }
    let node = &best[&class].1;
    let children = node.children.iter().map(|&c| emit(eg, best, eg.find(c), out, placed)).collect();
    let at = Id(out.nodes.len() as u32);
    out.nodes.push(Node::new(node.op.clone(), children));
    placed.insert(class, at);
    at
}
