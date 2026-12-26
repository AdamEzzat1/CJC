//! The fuzzer tests itself: programs are valid, replayable and varied, the
//! executors agree on a fixed corpus, and shrinking keeps the failure.

use std::collections::BTreeMap;

use cjc_difffuzz::ast::{Expr, Op, Program, Stmt};
use cjc_difffuzz::run::{self, Outcome};
use cjc_difffuzz::{gen, shrink, stats};

const SEEDS: u64 = 1500;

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
            if let Some(n) = e.name() {
                *seen.entry(n).or_default() += 1;
            }
        });
        let outcomes = run::run_all(&p.source()).expect("generated programs parse");
        ran += usize::from(matches!(outcomes[0], Outcome::Value(_)));
    }
    for name in [
        "+", "-", "*", "/", "%", "**", "<", "<=", "==", "!=", ">", ">=", "&&", "||",
        "+ tensor", "- tensor", "* tensor", "/ tensor", "neg tensor",
        "tensor + scalar", "tensor - scalar", "tensor * scalar", "tensor / scalar",
        "scalar + tensor", "scalar - tensor", "scalar * tensor", "scalar / tensor",
        "len()", "float()", "to_string()", "array_push()", "matmul()",
        "sqrt()", "abs()", "floor()", "exp()", "tanh()",
        ".sum", ".mean", ".max", ".min", ".var", ".std", ".binned_sum", ".len", ".to_vec",
        ".sum_axis", ".mean_axis", ".max_axis", ".min_axis",
        ".relu", ".abs", ".gelu", ".softmax", ".neg", ".scalar_mul", ".add", ".sub", ".mul",
        ".matmul", ".bmm", ".transpose", ".transpose_last_two", ".reshape", ".view_reshape", ".get", ".set", "tensor_slice()",
        "index", "if-expression", "helper call",
    ] {
        assert!(seen.get(name).copied().unwrap_or(0) >= 5, "{name} is hardly ever generated: {seen:?}");
    }
    assert!(ran * 10 >= SEEDS as usize * 7, "only {ran} of {SEEDS} programs ran to a value");
}

/// Every statistics function in the tables exists in both executors, takes what the table says and
/// gives numbers: a wrong entry would only add programs that fail.
#[test]
fn the_table_of_statistics_functions_is_right() {
    use cjc_difffuzz::run::Canon;
    use stats::Arg;
    let number = |c: &Canon| matches!(c, Canon::Float(_));
    for (s, array) in stats::NUMBERS.iter().map(|s| (s, false)).chain(stats::ARRAYS.iter().map(|s| (s, true))) {
        for n in stats::LENGTHS.into_iter().filter(|&n| n >= s.min) {
            let list = |f: &dyn Fn(usize) -> f64| format!("{:?}", (0..n).map(f).collect::<Vec<_>>());
            let mut shift = 0.0;
            let args: Vec<String> = s
                .args
                .iter()
                .map(|a| {
                    shift += 0.75;
                    match a {
                        Arg::X | Arg::Size => "2.5".into(),
                        Arg::P => "0.3".into(),
                        Arg::K => "2".into(),
                        Arg::Trim => "0.25".into(),
                        Arg::Data | Arg::Positive => list(&|i| (i * i % 7) as f64 * shift + 1.0),
                        Arg::Other => "[2.0, 5.0, 4.5, 1.0, 9.0]".into(),
                        Arg::Labels => list(&|i| (i % 2) as f64),
                        Arg::Len => n.to_string(),
                        Arg::Int(v) => v.to_string(),
                    }
                })
                .collect();
            for part in s.parts {
                let src = format!("fn main() -> Any {{ {}({}){part} }}", s.name, args.join(", "));
                let outcomes = run::run_all(&src).expect("it parses");
                assert_eq!(run::disagreement(&outcomes), None, "{src}");
                let ok = match &outcomes[0] {
                    Outcome::Value(Canon::Array(v)) => array && v.len() == n && v.iter().all(number),
                    Outcome::Value(v) => !array && number(v),
                    _ => false,
                };
                assert!(ok, "{src}\n{:?}", outcomes[0]);
            }
        }
    }
}

#[test]
fn every_statistics_function_is_generated() {
    let mut seen: BTreeMap<String, usize> = BTreeMap::new();
    let mut ran = 0;
    for seed in 0..SEEDS {
        let p = gen::generate(seed, &gen::STATS, true);
        p.visit(&mut |e| {
            if let Op::Stat(f, _) = e.op {
                *seen.entry(f.into()).or_default() += 1;
            }
        });
        let outcomes = run::run_all(&p.source()).expect("generated programs parse");
        assert_eq!(run::disagreement(&outcomes), None, "seed {seed}:\n{}", p.source());
        ran += usize::from(matches!(outcomes[0], Outcome::Value(_)));
    }
    for s in stats::NUMBERS.iter().chain(stats::ARRAYS) {
        assert!(seen.get(s.name).copied().unwrap_or(0) >= 20, "{} is hardly ever generated: {seen:?}", s.name);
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
            let found = run::disagreement(&run::run_all(&src).expect("generated programs parse"));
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
                Stmt::BreakIf(c) => bound(c, scope),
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

/// `a op= b` has code of its own in the AST executor, so programs must contain both forms.
#[test]
fn programs_contain_compound_assignments() {
    let (mut short, mut long) = (0, 0);
    for seed in 0..3_000 {
        let text = gen::generate(seed, &gen::PROFILES[0], true).source();
        for line in text.lines().map(str::trim_start) {
            let mut words = line.split(' ');
            let (Some(name), Some(sign)) = (words.next(), words.next()) else { continue };
            short += usize::from(["+=", "-=", "*=", "/=", "%=", "**="].contains(&sign));
            // The counter of a `while` loop, `k = k + 1`, is always written out.
            long += usize::from(sign == "=" && !name.starts_with('k') && line.starts_with(&format!("{name} = ({name} ")));
        }
    }
    assert!(short > 20 && long > 20, "{short} compound, {long} written out");
}

/// Register code against the interpreters, on functions that are all compiled.
#[test]
fn compiled_functions_agree() {
    use cjc_difffuzz::numeric::{check, generate, generate_values, Report};
    cjc_runtime::call_stack::with_deep_stack(|| {
        for (generate, seeds) in [(generate as fn(u64) -> _, 0..60), (generate_values, 0..200)] {
            let mut r = Report::default();
            for seed in seeds {
                check(&generate(seed), &mut r).unwrap();
                assert!(r.found.is_none(), "seed {seed}\n{}", r.found.unwrap());
                assert!(r.missed.is_none(), "seed {seed}: not compiled: {}", r.missed.unwrap());
            }
            assert!(r.functions > 80 && r.values > r.runs / 2, "{r:?}");
        }
    });
}
