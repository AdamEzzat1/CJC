//! Tiers B (schedules) and C (rewrites): clean on a fixed corpus, and really
//! exercising what they claim to check.

use std::collections::BTreeMap;

use cjc_difffuzz::ast::{Expr, Func, Op, Program, Ty};
use cjc_difffuzz::meta::{self, Relation};
use cjc_difffuzz::{gen, run, stats};

#[test]
fn rewrites_agree_on_the_fixed_corpus() {
    for profile in gen::PROFILES.iter().chain([&gen::STATS]) {
        let mut rewrites = 0;
        for seed in 0..400 {
            let p = gen::generate(seed, profile, true);
            let r = run::check(&p, true).expect("programs and rewrites parse");
            assert_eq!(r.found, None, "profile {}, seed {seed}:\n{}", profile.name, p.source());
            rewrites += r.rewrites;
        }
        assert!(profile.name == "scalar" || rewrites > if profile.name == "stats" { 150 } else { 400 }, "{}: only {rewrites} rewrites", profile.name);
    }
}

#[test]
fn schedules_agree_on_the_fixed_corpus() {
    let mut ops: BTreeMap<String, usize> = BTreeMap::new();
    for seed in 0..12 {
        let p = gen::generate(seed, &gen::PARALLEL, true);
        assert!(p.is_large());
        p.visit(&mut |e| {
            if let Some(n) = e.name() {
                *ops.entry(n).or_default() += 1;
            }
        });
        let r = run::check(&p, true).expect("generated programs parse");
        assert!(r.ran && r.schedules == 7, "seed {seed}: {r:?}");
        assert_eq!(r.found, None, "seed {seed}:\n{}", p.source());
    }
    // The three kernels that run in parallel.
    assert!(ops[".matmul"] > 0 && ops[".bmm"] > 0 && ops.keys().any(|k| k.ends_with(" tensor")), "{ops:?}");
}

/// A rewrite that stops applying to an operation makes a clean run meaningless.
#[test]
fn every_rewrite_still_applies() {
    let all: Vec<Program> = (0..600).map(|s| gen::generate(s, &gen::PROFILES[2], false)).collect();
    let applies = |r, name: &str| all.iter().filter(|p| meta::rewrite(p, r, Some(name), false).is_some()).count();
    for name in [
        "+ tensor", "- tensor", "* tensor", "/ tensor", "tensor / scalar", "scalar - tensor", "neg tensor",
        ".add", ".sub", ".mul", ".scalar_mul", ".neg", ".abs", ".transpose", ".transpose_last_two",
        ".reshape", ".view_reshape", ".set", "tensor_slice()", ".mean_axis", ".matmul", "matmul()", ".bmm",
    ] {
        assert!(applies(Relation::Scalar, name) >= 3, "Scalar no longer applies to {name}");
    }
    for name in [".softmax", ".gelu", ".relu", ".matmul", "matmul()", ".bmm"] {
        assert!(applies(Relation::Row, name) >= 3, "Row no longer applies to {name}");
    }
    for name in [".transpose", "tensor_slice()"] {
        assert!(applies(Relation::Copy, name) >= 3, "Copy no longer applies to {name}");
    }
    let all: Vec<Program> = (0..600).map(|s| gen::generate(s, &gen::STATS, false)).collect();
    let applies = |r, name: &str| all.iter().filter(|p| meta::rewrite(p, r, Some(name), false).is_some()).count();
    for s in stats::NUMBERS {
        let n = applies(Relation::Reorder, &format!("{}()", s.name));
        assert!(if s.order_free { n >= 3 } else { n == 0 }, "Reorder applies {n} times to {}", s.name);
    }
}

/// A rewritten operation is computed by its helper and by nothing else.
#[test]
fn a_rewrite_replaces_the_operation() {
    let t = |op, args| Expr::new(op, args, Ty::Tensor(vec![2, 2]));
    let a = t(Op::Tensor(vec![1.0, 2.0, 3.0, 4.0]), vec![]);
    let product = t(Op::Method("matmul"), vec![a.clone(), a]);
    let p = Program {
        helpers: vec![],
        body: vec![],
        outputs: vec![product],
        top_level: false,
        schedule_seed: 0,
    };
    let q = meta::rewrite(&p, Relation::Scalar, None, true).expect("matmul has a scalar form");
    assert_eq!(q.helpers.len(), 1);
    assert!(!q.source().contains("matmul"), "{}", q.source());
    let want = run::run_mir("fn main() -> Any { [Tensor.from_vec([7.0, 10.0, 15.0, 22.0], [2, 2])] }").unwrap();
    assert_eq!(run::run_mir(&p.source()).unwrap(), want);
    assert_eq!(run::run_mir(&q.source()).unwrap(), want);
    // A wrong helper must show.
    let mut wrong = q;
    let Func { body, .. } = &mut wrong.helpers[0];
    body.visit_mut(&mut |e| {
        if e.op == Op::Get(vec![0, 1]) {
            e.op = Op::Get(vec![1, 0]);
        }
    });
    assert_ne!(run::run_mir(&wrong.source()).unwrap(), want);
}
