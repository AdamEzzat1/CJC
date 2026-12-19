//! The fuzzer tests itself: programs are valid, replayable and varied, the
//! executors agree on a fixed corpus, and shrinking keeps the failure.

use std::collections::BTreeMap;

use cjc_difffuzz::ast::{Expr, Op, Program, Stmt, Ty};
use cjc_difffuzz::run::{self, Outcome};
use cjc_difffuzz::{gen, shrink};

const SEEDS: u64 = 1500;

fn op_name(e: &Expr) -> Option<String> {
    let tensor = e.args.iter().any(|a| matches!(a.ty, Ty::Tensor(_)));
    let name = match &e.op {
        Op::Bin(op) => format!("{op}{}", if tensor { " tensor" } else { "" }),
        Op::Neg if tensor => "neg tensor".into(),
        Op::Method(m) | Op::Reshape(m) => format!(".{m}"),
        Op::Get(_) => ".get".into(),
        Op::Set(_) => ".set".into(),
        Op::If => "if-expression".into(),
        Op::Index => "index".into(),
        // Helpers are named f0, f1, ...
        Op::Call(f) if f[1..].chars().all(|c| c.is_ascii_digit()) => "helper call".into(),
        Op::Call(f) => format!("{f}()"),
        _ => return None,
    };
    Some(name)
}

#[test]
fn one_seed_always_means_one_program() {
    let p = &gen::PROFILES[0];
    for seed in 0..50 {
        assert_eq!(gen::generate(seed, p, true).source(), gen::generate(seed, p, true).source());
    }
    assert_ne!(gen::generate(1, p, true).source(), gen::generate(2, p, true).source());
}

/// Catches a generator that quietly stops producing something, or produces
/// programs that mostly fail: both make a clean run meaningless.
#[test]
fn every_operation_is_generated_and_most_programs_run() {
    let mut seen: BTreeMap<String, usize> = BTreeMap::new();
    let mut ran = 0;
    for seed in 0..SEEDS {
        let p = gen::generate(seed, &gen::PROFILES[0], false);
        p.visit(&mut |e| {
            if let Some(n) = op_name(e) {
                *seen.entry(n).or_default() += 1;
            }
        });
        let outcomes = run::run_all(&p.source()).expect("generated programs parse");
        ran += usize::from(matches!(outcomes[0], Outcome::Value(_)));
    }
    for name in [
        "+", "-", "*", "/", "%", "**", "<", "<=", "==", "!=", ">", ">=", "&&", "||",
        "+ tensor", "- tensor", "* tensor", "/ tensor", "neg tensor",
        "len()", "float()", "to_string()", "array_push()", "matmul()",
        "sqrt()", "abs()", "floor()", "exp()", "tanh()",
        ".sum", ".mean", ".max", ".min", ".var", ".std", ".binned_sum", ".len", ".to_vec",
        ".sum_axis", ".mean_axis", ".max_axis", ".min_axis",
        ".relu", ".abs", ".gelu", ".softmax", ".neg", ".scalar_mul", ".add", ".sub", ".mul",
        ".matmul", ".transpose", ".transpose_last_two", ".reshape", ".view_reshape", ".get", ".set",
        "index", "if-expression", "helper call",
    ] {
        assert!(seen.get(name).copied().unwrap_or(0) >= 5, "{name} is hardly ever generated: {seen:?}");
    }
    assert!(ran * 10 >= SEEDS as usize * 7, "only {ran} of {SEEDS} programs ran to a value");
}

/// Regression corpus: a fixed range of seeds that must stay free of
/// disagreements. Longer campaigns run from the command line.
#[test]
fn the_executors_agree_on_the_fixed_corpus() {
    for profile in &gen::PROFILES {
        for seed in 0..500 {
            let src = gen::generate(seed, profile, true).source();
            let found = run::check(&src).expect("generated programs parse");
            assert_eq!(found, None, "profile {}, seed {seed}:\n{src}", profile.name);
        }
    }
}

/// Shrinking against a made-up failure, so the test does not need a bug.
#[test]
fn shrinking_keeps_the_failure_and_gets_small() {
    let has_matmul = |p: &Program| {
        let mut found = false;
        p.visit(&mut |e| found |= e.op == Op::Method("matmul"));
        found
    };
    let mut shrunk = 0;
    for seed in 0..400 {
        let p = gen::generate(seed, &gen::PROFILES[2], true);
        if !has_matmul(&p) {
            continue;
        }
        let min = shrink::shrink(p, |c| {
            run::run_all(&c.source()).expect("shrunk programs parse");
            has_matmul(c)
        });
        assert!(has_matmul(&min));
        assert!(min.size() <= 5, "seed {seed} stops at size {}:\n{}", min.size(), min.source());
        shrunk += 1;
    }
    assert!(shrunk >= 20, "only {shrunk} programs had a matmul");
}

/// Removing a binding must not leave reads of it behind.
#[test]
fn shrunk_programs_never_read_an_unbound_name() {
    fn check(b: &[Stmt], scope: &mut Vec<String>) {
        let mark = scope.len();
        for s in b {
            match s {
                Stmt::Let(n, e) => {
                    bound(e, scope);
                    scope.push(n.clone());
                }
                Stmt::Assign(n, e) | Stmt::AssignIndex(n, _, e) => {
                    assert!(scope.contains(n), "write to unbound {n}");
                    bound(e, scope);
                }
                Stmt::If(c, t, e) => {
                    bound(c, scope);
                    check(t, scope);
                    check(e, scope);
                }
                Stmt::Loop(_, v, _, b) => {
                    scope.push(v.clone());
                    check(b, scope);
                    scope.pop();
                }
            }
        }
        if mark > 0 {
            scope.truncate(mark);
        }
    }
    fn bound(e: &Expr, scope: &[String]) {
        e.visit(&mut |x| {
            if let Op::Var(v) = &x.op {
                assert!(scope.contains(v), "read of unbound {v}");
            }
        });
    }
    for seed in 0..60 {
        let p = gen::generate(seed, &gen::PROFILES[1], true);
        shrink::shrink(p, |c| {
            let mut scope = vec![];
            check(&c.body, &mut scope);
            c.outputs.iter().for_each(|e| bound(e, &scope));
            // Accept about half, so shrinking walks through many shapes.
            c.size() % 2 == 0
        });
    }
}
