//! The evolving search: children are valid programs, kinds say what a program does, a seed repeats
//! its search, and the search survives a program that ends its process.

use std::process::Command;

use cjc_difffuzz::ast::{Expr, Form, Func, Op, Program, Stmt, Ty};
use cjc_difffuzz::evolve::{kinds, Guide, Search};
use cjc_difffuzz::gen::{self, concats_in, CONCAT_BUDGET};
use cjc_difffuzz::mutate;
use cjc_difffuzz::rng::Rng;
use cjc_difffuzz::run::{self, Report};

fn int(i: i64) -> Expr {
    Expr::new(Op::Int(i), vec![], Ty::Int)
}

fn var(n: &str, ty: Ty) -> Expr {
    Expr::new(Op::Var(n.into()), vec![], ty)
}

fn times(n: &str, by: i64) -> Expr {
    Expr::new(Op::Bin("*"), vec![var(n, Ty::Int), int(by)], Ty::Int)
}

fn program(body: Vec<Stmt>, outputs: &[&str]) -> Program {
    let outputs = outputs.iter().map(|n| var(n, Ty::Int)).collect();
    Program { helpers: vec![], body, outputs, top_level: true, schedule_seed: 0 }
}

fn names(p: &Program) -> String {
    kinds(p, None).into_iter().map(|(g, k)| format!("{g} {k}\n")).collect()
}

#[test]
fn children_are_valid_and_agree() {
    let mut rng = Rng::new(1);
    let (mut made, mut ran, mut loops_with_text) = (0, 0, 0);
    // Children of children, so that a mistake of the repair would add up.
    let mut family: Vec<Program> = (0..40).map(|s| gen::generate(s, &gen::PROFILES[s as usize % 3], true)).collect();
    // About a third of the attempts are small enough.
    for i in 0..1800 {
        let (a, b) = (rng.pick(&family).clone(), rng.pick(&family).clone());
        let Some(c) = mutate::child(&a, &b, &mut rng, true) else { continue };
        made += 1;
        let r = run::check(&c, true).unwrap_or_else(|e| panic!("child {i} does not parse: {e}\n{}", c.source()));
        assert_eq!(r.found, None, "{}", c.source());
        ran += usize::from(r.ran);
        let mut concats = 0;
        c.clone().roots_mut(&mut |e| concats += concats_in(e, &c.helpers));
        assert!(concats <= CONCAT_BUDGET);
        c.visit(&mut |e| assert_eq!(gen::known_gap(e), None));
        for s in &c.body {
            if let Stmt::Loop(_, _, _, b) = s {
                for s in b {
                    if let Stmt::Let(_, e) | Stmt::Assign(_, e) = s {
                        loops_with_text += concats_in(e, &c.helpers);
                    }
                }
            }
        }
        if r.ran {
            let at = rng.below(family.len());
            family[at] = c;
        }
    }
    assert!(made > 450, "enough children: {made}");
    assert!(ran * 10 > made * 8, "most children run: {ran} of {made}");
    assert_eq!(loops_with_text, 0, "strings do not grow in loops");
}

#[test]
fn repair_gives_every_name_a_meaning() {
    let mut p = program(
        vec![
            Stmt::Let("v1".into(), times("v9", 2)),
            Stmt::Assign("v8".into(), int(1)),
            Stmt::Assign("k3".into(), int(1)),
            Stmt::AssignIndex("v1".into(), 0, int(1)),
            Stmt::BreakIf(Expr::new(Op::Bool(true), vec![], Ty::Bool)),
            Stmt::Loop(Form::While, "k2".into(), 1, vec![Stmt::Let("v4".into(), int(3))]),
            Stmt::Let("v5".into(), Expr::new(Op::Call("f7".into()), vec![int(1)], Ty::Int)),
        ],
        &["v1", "v4", "v5"],
    );
    mutate::repair(&mut p, &mut Rng::new(3), true);
    let src = p.source();
    for gone in ["v9", "v8", "k3", "v1[0]", "break", "f7", "= v4;"] {
        assert!(!src.contains(gone), "{gone} in\n{src}");
    }
    assert!(matches!(run::run_all(&src).unwrap()[0], run::Outcome::Value(_)), "{src}");
}

#[test]
fn repair_checks_types_lengths_and_counters() {
    let text = Expr::new(Op::Str("s".into()), vec![], Ty::Str);
    let list = Expr::new(Op::Array, vec![int(1), int(2)], Ty::Array(Box::new(Ty::Int), 2));
    let mut p = program(
        vec![
            Stmt::Let("v0".into(), int(7)),
            Stmt::Let("v1".into(), list),
            Stmt::Assign("v0".into(), text.clone()),
            Stmt::AssignIndex("v1".into(), 2, int(8)),
            Stmt::AssignIndex("v1".into(), 0, text),
            Stmt::Loop(Form::Range, "k2".into(), 1, vec![Stmt::Assign("k2".into(), int(9))]),
            // These are right and stay.
            Stmt::Assign("v0".into(), int(4)),
            Stmt::AssignIndex("v1".into(), 1, int(5)),
        ],
        &["v0"],
    );
    mutate::repair(&mut p, &mut Rng::new(3), true);
    let left: Vec<&Stmt> = p.body.iter().filter(|s| matches!(s, Stmt::Assign(..) | Stmt::AssignIndex(..))).collect();
    assert_eq!(left, [&Stmt::Assign("v0".into(), int(4)), &Stmt::AssignIndex("v1".into(), 1, int(5))]);
    assert!(p.body.contains(&Stmt::Loop(Form::Range, "k2".into(), 1, vec![])), "{}", p.source());
}

#[test]
fn a_call_counts_the_concatenations_of_its_helper() {
    let join = |a, b| Expr::new(Op::Bin("+"), vec![a, b], Ty::Str);
    let s = || Expr::new(Op::Str("s".into()), vec![], Ty::Str);
    let call = |f: &str| Expr::new(Op::Call(f.into()), vec![], Ty::Str);
    let helper = |name: &str, body| Func { name: name.into(), params: vec![], body };
    let helpers = [helper("f0", join(s(), join(s(), s()))), helper("f1", join(call("f0"), call("f0")))];
    // f0 has 2, f1 has 1 and calls f0 twice.
    assert_eq!(concats_in(&join(call("f1"), s()), &helpers), 6);
}

#[test]
fn an_expression_computed_again_after_a_write_is_its_own_kind() {
    let stmts = |between: Vec<Stmt>| {
        let mut b = vec![Stmt::Let("v0".into(), int(1)), Stmt::Let("v1".into(), times("v0", 3))];
        b.extend(between);
        b.push(Stmt::Let("v2".into(), times("v0", 3)));
        b
    };
    let same = names(&program(stmts(vec![]), &["v1", "v2"]));
    let write = vec![Stmt::Assign("v0".into(), int(2))];
    let stale = names(&program(stmts(write.clone()), &["v1", "v2"]));
    assert!(same.contains("same: computed") && !same.contains("changed"), "{same}");
    assert!(stale.contains("changed: computed") && !stale.contains("same: "), "{stale}");
    // The second value goes nowhere, so nothing could notice that it is wrong.
    let unseen = names(&program(stmts(write), &["v1"]));
    assert!(!unseen.contains("changed: "), "{unseen}");
    // The optimizer merges the equal ones only.
    assert!(same.contains("top level cse 1") && !stale.contains("cse"), "{same}{stale}");
}

#[test]
fn the_end_of_a_loop_meets_its_start() {
    let body = vec![
        Stmt::Assign("v1".into(), times("v0", 2)),
        Stmt::Assign("v0".into(), int(5)),
    ];
    let of = |form, n| {
        let b = vec![
            Stmt::Let("v0".into(), int(1)),
            Stmt::Let("v1".into(), int(1)),
            Stmt::Loop(form, "k2".into(), n, body.clone()),
        ];
        names(&program(b, &["v1"]))
    };
    assert!(of(Form::While, 2).contains("while again: write , read by a write"), "{}", of(Form::While, 2));
    assert!(of(Form::Range, 2).contains("for again: "));
    assert!(!of(Form::While, 1).contains(" again: "), "one pass has no next one");
    assert!(of(Form::While, 0).contains("empty loop"));
}

#[test]
fn special_values_and_operand_pairs_are_kinds() {
    let t = Ty::Tensor(vec![2]);
    let zero = Expr::new(Op::Tensor(vec![-0.0, 1.0]), vec![], t.clone());
    let neg = Expr::new(Op::Neg, vec![Expr::new(Op::Method("relu"), vec![zero], t.clone())], t);
    let mut p = program(vec![], &[]);
    p.outputs = vec![neg];
    let r = run::check(&p, true).unwrap();
    let k: Vec<String> = kinds(&p, r.outcome.as_ref()).into_iter().map(|(_, k)| k).collect();
    assert!(k.contains(&"neg tensor 0 .relu".into()), "{k:?}");
    assert!(k.contains(&"tensor of rank 1 -0.0".into()), "{k:?}");
    assert!(k.contains(&"tensor of rank 1 normal".into()), "{k:?}");
}

/// Everything a search makes, without running it.
fn programs(seed: u64, guide: Option<Guide>, n: usize) -> Vec<Program> {
    let mut s = Search::new(seed, guide, true);
    let made = |s: &mut Search| {
        let p = s.next();
        s.learn(p.clone(), &Report { ran: true, ..Report::default() });
        p
    };
    (0..n).map(|_| made(&mut s)).collect()
}

#[test]
fn a_seed_repeats_its_search() {
    let a = programs(7, Some(Guide::Rare), 200);
    assert_eq!(a, programs(7, Some(Guide::Rare), 200));
    assert_ne!(a, programs(8, Some(Guide::Rare), 200));
    let fresh = a.iter().enumerate().filter(|(i, p)| **p == gen::generate(7 + *i as u64, &gen::ALL, true)).count();
    assert!((20..100).contains(&fresh), "some programs come from the generator: {fresh}");
    // Every 50th seed has large tensors, as in the profile `all`.
    assert!(a.iter().enumerate().all(|(i, p)| p.is_large() == ((7 + i) % 50 == 49)));
    let only: Vec<Program> = (0..60).map(|i| gen::generate(7 + i, &gen::ALL, true)).collect();
    assert_eq!(programs(7, None, 60), only, "without a guide it is the generator");
}

#[test]
fn a_failing_program_is_no_parent() {
    let mut s = Search::new(1, Some(Guide::Rare), true);
    let p = s.next();
    s.learn(p.clone(), &Report { ran: false, ..Report::default() });
    s.learn(p.clone(), &Report { ran: true, found: Some("bug".into()), ..Report::default() });
    assert_eq!(s.found(), [0; 5]);
    s.learn(p, &Report { ran: true, ..Report::default() });
    assert!(s.found()[0] == 1 && s.found()[3] > 0);
}

/// `evolve` with a program that ends or stops the child, as a stack overflow or an endless loop would.
fn evolve(args: &[&str], fault: Option<(&str, &str)>) -> (Option<i32>, String) {
    let mut c = Command::new(env!("CARGO_BIN_EXE_cjc-difffuzz"));
    c.args(["evolve", "--seed", "5", "--count", "40"]).args(args);
    if let Some((name, value)) = fault {
        c.env(name, value);
    }
    let out = c.output().expect("the fuzzer starts");
    (out.status.code(), String::from_utf8_lossy(&out.stdout).into_owned())
}

#[test]
fn a_crash_and_a_hang_are_reported_and_the_search_goes_on() {
    let (code, clean) = evolve(&[], None);
    assert_eq!(code, Some(0), "{clean}");
    assert!(clean.contains("@done") && !clean.contains("@found"), "{clean}");

    let (code, out) = evolve(&[], Some(("DIFFFUZZ_CRASH", "11,20")));
    assert_eq!(code, Some(1), "{out}");
    assert_eq!(out.matches("@found").count(), 2, "{out}");
    assert!(out.contains("@found 11 x1 | the process died") && out.contains("@found 20 x1"), "{out}");
    assert!(out.contains("@done"), "the search ends: {out}");
    // Each with its program, and only that one.
    assert!(out.split("@found").skip(1).all(|t| t.matches("fn main()").count() == 1), "{out}");

    let (code, out) = evolve(&["--limit", "20"], Some(("DIFFFUZZ_HANG", "3")));
    assert_eq!(code, Some(1), "{out}");
    assert!(out.contains("@found 3 x1 | no answer within 20 s") && out.contains("@done"), "{out}");

    let (code, out) = evolve(&["--first"], Some(("DIFFFUZZ_CRASH", "11")));
    assert_eq!(code, Some(1), "{out}");
    assert!(out.contains("@found 11 x1") && !out.contains("@done"), "{out}");
}
