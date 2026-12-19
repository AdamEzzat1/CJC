//! The CJC side of tier E. PyTorch, JAX and the high-precision reference run from
//! `oracles/grad.py`, since tests may not depend on Python.

use std::collections::BTreeSet;

use cjc_difffuzz::grad;

/// Both backward passes, a repeated pass, `reforward` and the script builtins
/// agree to the bit, apart from the gaps that wait for a decision.
#[test]
fn gradients_agree_with_themselves() {
    for seed in 0..1500 {
        let Some(g) = grad::generate(seed) else { continue };
        let r = g.run().unwrap_or_else(|e| panic!("seed {seed}: {e}\n{g:?}"));
        for d in g.check(&r) {
            assert!(grad::known(&d, &g).is_some(), "seed {seed}: {d}\n{g:?}");
        }
    }
}

/// An operation that stops being generated would look clean forever.
#[test]
fn every_operation_is_generated_alone_and_in_graphs() {
    let (mut alone, mut within, mut scripts) = (BTreeSet::new(), BTreeSet::new(), 0);
    for g in (0..4000).filter_map(grad::generate) {
        (if g.nodes.len() == 1 { &mut alone } else { &mut within }).extend(g.ops());
        scripts += usize::from(g.source().is_some());
    }
    let all: BTreeSet<_> = grad::op_names().collect();
    assert_eq!(alone, all);
    assert_eq!(within, all);
    assert!(scripts > 1000, "{scripts}");
}

#[test]
fn one_seed_always_means_one_graph() {
    let case = |s| grad::generate(s).map(|g| g.case(&g.run().unwrap()));
    for seed in 0..50 {
        assert_eq!(case(seed), case(seed));
    }
}
