//! DAPP Phase 4 step 5: the properties the design planned as Kani harnesses, as property
//! tests (owner decision Q3: Kani does not run on Windows; recorded as not run).
//!
//! - union-find: `find` is idempotent, and every class's representative is its smallest id;
//! - hash-consing: after `rebuild`, no two classes hold the same canonical node, every
//!   canonical node is in the memo under its class, and equal-looking terms are one class;
//! - monotonicity: once two ids are equal they stay equal.
//!
//! The third design property (a rule match implies its side conditions) needs the pass's
//! private analyses; it is in `crates/cjc-mir/src/egraph_pass.rs`, module `properties`.

use std::collections::{BTreeMap, BTreeSet};

use cjc_egraph::{EGraph, Id, Node, Why};
use proptest::prelude::*;

/// Operators: leaves 0..4, a unary 10, binaries 20 and 21.
type Op = u8;

#[derive(Clone, Debug)]
enum Action {
    /// Add `f(children)` where children index previously returned ids.
    Add(Op, Vec<usize>),
    /// Union two previously returned ids.
    Union(usize, usize),
    Rebuild,
}

fn action() -> impl Strategy<Value = Action> {
    prop_oneof![
        3 => (0u8..4).prop_map(|op| Action::Add(op, vec![])),
        3 => (any::<usize>()).prop_map(|a| Action::Add(10, vec![a])),
        4 => (prop_oneof![Just(20u8), Just(21u8)], any::<usize>(), any::<usize>())
            .prop_map(|(op, a, b)| Action::Add(op, vec![a, b])),
        3 => (any::<usize>(), any::<usize>()).prop_map(|(a, b)| Action::Union(a, b)),
        1 => Just(Action::Rebuild),
    ]
}

/// Run `actions`; every id ever returned, and the pairs that were merged.
fn run(actions: &[Action]) -> (EGraph<Op>, Vec<Id>, Vec<(Id, Id)>) {
    let mut eg = EGraph::new();
    let mut ids: Vec<Id> = Vec::new();
    let mut merged = Vec::new();
    for a in actions {
        match a {
            Action::Add(op, kids) => {
                // Children must exist; a node with missing children becomes a leaf.
                if !kids.is_empty() && ids.is_empty() {
                    ids.push(eg.add(Node::leaf(*op % 4)));
                    continue;
                }
                let children = kids.iter().map(|k| ids[k % ids.len()]).collect();
                ids.push(eg.add(Node::new(*op, children)));
            }
            Action::Union(a, b) if !ids.is_empty() => {
                let (x, y) = (ids[a % ids.len()], ids[b % ids.len()]);
                let before = (eg.find(x), eg.find(y));
                eg.union(x, y, Why::Given("test".into()));
                // The smaller representative survives a union.
                assert_eq!(eg.find(x), before.0.min(before.1));
                merged.push((x, y));
            }
            Action::Union(..) => {}
            Action::Rebuild => {
                eg.rebuild();
            }
        }
    }
    eg.rebuild();
    (eg, ids, merged)
}

proptest! {
    #![proptest_config(ProptestConfig { cases: 512, ..ProptestConfig::default() })]

    #[test]
    fn find_is_idempotent_and_the_representative_is_the_smallest_id(actions in prop::collection::vec(action(), 1..60)) {
        let (eg, ids, _) = run(&actions);
        let mut members: BTreeMap<Id, Vec<Id>> = BTreeMap::new();
        for &id in &ids {
            let r = eg.find(id);
            prop_assert_eq!(eg.find(r), r);
            members.entry(r).or_default().push(id);
        }
        for (rep, ms) in &members {
            prop_assert_eq!(rep, ms.iter().min().unwrap());
        }
    }

    #[test]
    fn after_rebuild_hash_consing_holds(actions in prop::collection::vec(action(), 1..60)) {
        let (eg, ids, _) = run(&actions);
        prop_assert!(eg.is_clean());
        let mut seen: BTreeMap<Node<Op>, Id> = BTreeMap::new();
        for (id, class) in eg.classes() {
            prop_assert_eq!(eg.find(id), id);
            for n in &class.nodes {
                let c = eg.canonicalize(n);
                prop_assert_eq!(&c, n, "class nodes are canonical after rebuild");
                // `lookup`, like `add`, returns a node id (the id the node was added under),
                // which may not be the representative: `a = g(a)` keeps `g(a)` under id 1.
                prop_assert_eq!(eg.lookup(&c).map(|n| eg.find(n)), Some(id));
                if let Some(other) = seen.insert(c.clone(), id) {
                    prop_assert_eq!(other, id, "node {:?} in two classes", c);
                }
            }
        }
        // Congruence: two ids whose nodes have the same operator and equal children are equal.
        for &a in &ids {
            for &b in &ids {
                let (na, nb) = (eg.canonicalize(eg.node(a)), eg.canonicalize(eg.node(b)));
                if na == nb {
                    prop_assert_eq!(eg.find(a), eg.find(b));
                }
            }
        }
    }

    #[test]
    fn equality_is_monotone(actions in prop::collection::vec(action(), 1..60)) {
        // Every prefix's equalities hold in every longer prefix.
        let mut prev: BTreeSet<(Id, Id)> = BTreeSet::new();
        for k in 1..=actions.len() {
            let (eg, ids, merged) = run(&actions[..k]);
            for &(a, b) in &merged {
                prop_assert_eq!(eg.find(a), eg.find(b));
            }
            for &(a, b) in &prev {
                prop_assert_eq!(eg.find(a), eg.find(b), "{:?} = {:?} was lost", a, b);
            }
            prev = ids.iter().flat_map(|&a| ids.iter().map(move |&b| (a, b)))
                .filter(|&(a, b)| a < b && eg.find(a) == eg.find(b)).collect();
        }
    }
}
