//! The formula crate: reading, evaluating, rewriting and scoring.

use std::collections::BTreeSet;

use cjc_evolve::{Mutator, Rng};
use cjc_formula::expr::Tape;
use cjc_formula::fraction::as_fraction;
use cjc_formula::rules::{directed, fold, rewrite, IDENTITIES};
use cjc_formula::search::{evolve, random, Budget, Rewriter};
use cjc_formula::target::{lost_bits, points, regions, score, ulps, Point, TARGETS};
use cjc_formula::Formula;

const REFS: &str = include_str!("../refs/search.txt");

fn f(text: &str) -> Formula {
    text.parse().unwrap_or_else(|e| panic!("{text}: {e}"))
}

#[test]
fn text_and_formula_round_trip() {
    for t in TARGETS {
        for text in [t.today, t.known] {
            let g = f(text);
            assert_eq!(f(&g.to_string()), g, "{text}");
        }
    }
    for bad in ["", "(", "x x", "(exp)", "(exp x x)", "(+ x)", "(pow x x)", "a", "inf", "NaN", "(if-negative x)", "(if-negative x x x)", "(if-negative x x", "(exp x"] {
        assert!(bad.parse::<Formula>().is_err(), "{bad} was read");
    }
    let nested = |n: usize| format!("{}x{}", "(neg ".repeat(n), ")".repeat(n)).parse::<Formula>();
    assert!(nested(30).is_ok());
    assert!(nested(45).unwrap_err().contains("deep"), "within the size limit, but too deep");
    // The limits: 60 different nodes in a branch, and 1000 in all.
    let doubled = |n: usize| (0..n).fold("(+ x x)".to_string(), |t, _| format!("(+ {t} {t})")).parse::<Formula>();
    assert_eq!(doubled(7).unwrap().size(), (511, 9));
    assert!(doubled(8).unwrap_err().contains("1023 nodes"));
    let sum = |n: usize| (2..n).fold("(+ x 1)".to_string(), |t, i| format!("(+ {i} {t})"));
    let sum = |n: usize| if n < 30 { sum(n) } else { format!("(* {} {})", sum(n / 2), sum(n / 2 + 1)) };
    let two = |n: usize| format!("(if-negative {} {})", sum(n), sum(n)).parse::<Formula>();
    assert!(two(28).unwrap().size().1 <= 60, "each branch has its own limit");
    assert!(two(60).unwrap_err().contains("different nodes in a branch"));
}

#[test]
fn a_branch_is_for_negative_x_only() {
    let g = f("(if-negative 1 2)");
    assert_eq!([-1.0, -0.0, 0.0, 1.0].map(|x| g.eval(x)), [1.0, 2.0, 2.0, 2.0]);
}

#[test]
fn cost_counts_a_repeated_operation_once() {
    assert_eq!(f("x").cost(), 0.0);
    assert_eq!(f("(+ (exp x) (exp x))").cost(), 21.0);
    assert_eq!(f("(* (/ 1 3) x)").cost(), 1.0);
    assert_eq!(f("(if-negative (exp x) (neg x))").cost(), 11.5);
}

#[test]
fn only_exact_arithmetic_is_folded() {
    let folded = |t: &str| fold(&f(t).neg).to_string();
    for (from, to) in [("(- 3 1)", "2"), ("(- 1 1)", "0"), ("(/ 1 2)", "0.5"), ("(neg 2)", "-2"), ("(+ x (* 2 0.5))", "(+ x 1)")] {
        assert_eq!(folded(from), to, "{from}");
    }
    for same in ["(/ 1 3)", "(* 2 0.044715)", "(/ 1 0)", "(* 63 63)"] {
        assert_eq!(folded(same), same);
    }
}

/// Each rule is an identity: both sides agree at high precision at several points. f64 is
/// enough to tell an identity from a mistake, so the tolerance is wide.
#[test]
fn every_rule_is_an_identity() {
    let value = |p: &str, abc: [f64; 4]| {
        let mut t = p.to_string();
        for (h, v) in ["a", "b", "c", "d"].iter().zip(abc) {
            t = t.replace(&format!("({h}"), &format!("({v}"));
            t = t.split(' ').map(|w| {
                let core = w.trim_end_matches(')');
                if core == *h { w.replacen(h, &v.to_string(), 1) } else { w.to_string() }
            }).collect::<Vec<_>>().join(" ");
        }
        f(&t).eval(0.0)
    };
    for (l, r) in IDENTITIES {
        for abc in [[0.7, 1.3, 2.1, 0.4], [1.9, 0.6, 0.8, 1.1], [0.2, 2.4, 1.7, 0.9]] {
            let (p, q) = (value(l, abc), value(r, abc));
            assert!((p - q).abs() <= 1e-12 * p.abs().max(1.0), "{l} = {r}: {p} and {q} at {abc:?}");
        }
    }
}

/// Long chains of rewrites keep the value where the formula is well behaved.
#[test]
fn rewrites_keep_the_value() {
    let mut rng = Rng::new(5);
    let mut seen = BTreeSet::new();
    for t in TARGETS {
        let start = f(t.today);
        for _ in 0..200 {
            let mut g = start.clone();
            for _ in 0..6 {
                g.neg = rewrite(&g.neg, &mut rng);
            }
            for x in [0.3, 1.0, 1.7] {
                let (a, b) = (start.eval(x), g.eval(x));
                assert!((a - b).abs() < 1e-9, "{g}: {b}, not {a}, at {x}");
            }
            seen.insert(g);
        }
    }
    assert!(seen.len() > 500, "only {} different formulas", seen.len());
    assert!(directed().len() > 60);
}

#[test]
fn a_tape_gives_the_same_bits() {
    let mut rng = Rng::new(9);
    for t in TARGETS {
        let mut e = f(t.today).neg;
        for _ in 0..100 {
            let next = rewrite(&e, &mut rng);
            e = if next.size() < 60 { next } else { f(t.today).neg };
            let mut tape = Tape::new(&e);
            for x in [-800.0, -3.25, -1e-200, 0.0, 0.1, 7.5, 900.0] {
                let (a, b) = (e.eval(x), tape.eval(x));
                assert!(a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan()), "{e} at {x}: {a} and {b}");
            }
        }
    }
}

#[test]
fn errors_are_in_ulps_of_the_reference() {
    let p = |hi: f64, lo: f64, condition: f64| Point { region: 0, x: 1.0, hi, lo, condition };
    let up = |x: f64| f64::from_bits(x.to_bits() + 1);
    assert_eq!(ulps(1.0, &p(1.0, 0.0, 1.0)), 0.0);
    assert_eq!(ulps(up(1.0), &p(1.0, 0.0, 1.0)), 1.0);
    assert_eq!(ulps(1.0, &p(1.0, f64::EPSILON / 4.0, 1.0)), 0.25, "the low part counts");
    assert_eq!(ulps(f64::NAN, &p(1.0, 0.0, 1.0)), f64::INFINITY);
    assert_eq!(lost_bits(up(1.0), &p(1.0, 0.0, 1.0)), 1.0);
    assert_eq!(lost_bits(up(up(up(1.0))), &p(1.0, 0.0, 3.0)), 1.0, "3 ulp at condition number 3");
    assert_eq!(lost_bits(f64::NAN, &p(1.0, 0.0, 1.0)), 64.0);
}

/// The score puts today's weak spots where they are known to be, and the formulas that people
/// found above today's.
#[test]
fn the_score_knows_the_known_answers() {
    for t in TARGETS {
        let points = points(REFS, t.name).expect("points");
        let (today, known) = (score(&f(t.today), &points).unwrap(), score(&f(t.known), &points).unwrap());
        match t.name {
            "gelu" => assert!(today.objectives[0] > 40.0 && known.objectives[0] < 2.0),
            "silu_slope" => {
                let (a, b) = (regions(&f(t.today), &points)[8], regions(&f(t.known), &points)[8]);
                assert!(a > 3.0 && b < 1.0, "6 to 40: {a} and {b}");
            }
            // NaN beyond 1e154, and no digits below -8.
            "gelu_slope" => {
                let lost = regions(&f(t.today), &points);
                assert!(lost[0] > 40.0 && lost[9] > 40.0 && known.objectives[0] < 2.0, "{lost:?} {:?}", known.objectives);
            }
            _ => assert!(known.objectives[1] < today.objectives[1] / 1.5 && known.objectives[0] < 2.0),
        }
    }
    assert!(points(REFS, "nothing").is_err());
    assert!(points("gelu 0 3ff0000000000000", "gelu").is_err());
    let mut large = f(TARGETS[2].known);
    large.pos = Some(large.neg.clone());
    while large.size().1 <= 60 {
        large.neg = cjc_formula::Expr::Un(cjc_formula::expr::Un::Neg, Box::new(large.neg));
    }
    assert_eq!(score(&large, &points(REFS, "mish").unwrap()).unwrap_err().tier, 1);
}

#[test]
fn like_terms_are_collected() {
    let simple = |t: &str| as_fraction(&f(t).neg).map(|e| e.to_string());
    for (from, to) in [
        ("(- (+ x 1) x)", "1"),
        ("(* 0.5 (+ x x))", "x"),
        ("(/ x (+ x (* x x)))", "(/ 1 (+ 1 x))"),
        ("(+ 1 (/ (- (exp x) 1) (+ (exp x) 1)))", "(/ (* (exp x) 2) (+ 1 (exp x)))"),
        ("(/ 2 (+ 2 (* 2 x)))", "(/ 1 (+ 1 x))"),
        ("(neg (neg x))", "x"),
        ("(- 0 x)", "(* x (neg 1))"),
    ] {
        assert_eq!(simple(from).as_deref(), Some(to), "{from}");
    }
    assert_eq!(simple("(/ 1 (- x x))"), None, "division by zero");
    let power = (0..3).fold("(+ 1 (+ x (exp x)))".to_string(), |t, _| format!("(* {t} (+ 1 (+ x (exp x))))"));
    assert_eq!(simple(&power), None, "too many terms");
}

/// The same seed gives the same search at any thread count, and different seeds do not.
#[test]
fn a_search_repeats() {
    let points: Vec<Point> = points(REFS, "gelu").unwrap().into_iter().step_by(8).collect();
    let run = |seed, threads| {
        let b = Budget { islands: 4, generations: 12, size: 30, threads };
        let start = f(TARGETS[0].today);
        let (e, r) = (evolve(&start, &points, seed, b), random(&start, &points, seed, b));
        assert_eq!((e.log.len(), r.log.len()), (4 * 12 * 30, 4 * 12 * 30 + 2), "both spend the same");
        // Both halves of the second stage start from what the first one found, not from today's
        // formula. One side: 4 * 3 * 30 in the first stage, then 2 * 3 * 30 for each half.
        for at in [360, 540] {
            assert!(e.log[at..][..30].iter().filter(|e| e.genome == start.to_string()).count() < 15);
        }
        let first = format!("{:?}", &e.log[..4 * 3 * 30]);
        [format!("{:?} {:?}", e.front, e.log), format!("{:?} {:?}", r.front, r.log), first]
    };
    let one = run(1, 1);
    assert!(one == run(1, 3) && one == run(1, 8));
    let two = run(2, 1);
    assert!((0..3).all(|i| one[i] != two[i]), "each stage follows the seed");
}

/// Numbering equal parts finds the same parts as comparing them, with all their places.
#[test]
fn parts_are_the_different_nodes() {
    let mut rng = Rng::new(3);
    for t in TARGETS {
        let mut e = f(t.today).neg;
        for _ in 0..50 {
            e = rewrite(&e, &mut rng);
            let parts = e.parts();
            let different: BTreeSet<_> = parts.list.iter().map(|p| p.expr).collect();
            assert_eq!(different.len(), parts.list.len(), "none twice");
            let mut places: Vec<usize> = parts.list.iter().flat_map(|p| p.places.clone()).collect();
            places.sort();
            assert_eq!(places, (0..e.size()).collect::<Vec<_>>());
            for p in &parts.list {
                assert!(p.places.iter().all(|&i| e.with(i, p.expr) == e), "{} is not at {:?} in {e}", p.expr, p.places);
            }
            if e.size() > 200 {
                e = f(t.today).neg;
            }
        }
    }
}

/// The accurate branch for each sign of x is found by its own search, and paired afterwards.
#[test]
fn branches_are_searched_apart() {
    let points = points(REFS, "gelu").unwrap();
    let start = f(TARGETS[0].today);
    let b = Budget { islands: 2, generations: 20, size: 30, threads: 4 };
    for o in [evolve(&start, &points, 1, b), random(&start, &points, 1, b)] {
        assert!(o.log.iter().all(|e| !e.genome.contains("if-negative")), "no branches inside a search");
        assert!(o.front.iter().any(|s| s.genome.pos.is_some()), "the front has pairs");
        assert!(o.front.iter().any(|s| s.genome.pos.is_none()), "and a single formula, which needs no branch");
        // Region 0 is negative and region 7 positive: each side scores one of them only.
        let cases = |e: &cjc_evolve::Entry| e.outcome.as_ref().ok().map(|f| (f.cases[0], f.cases[7]));
        let (neg, pos) = o.log.split_at(o.log.len() / 2);
        assert!(neg.iter().filter_map(cases).all(|c| c.1 == 0.0) && neg.iter().filter_map(cases).any(|c| c.0 > 0.0));
        assert!(pos.iter().filter_map(cases).all(|c| c.0 == 0.0) && pos.iter().filter_map(cases).any(|c| c.1 > 0.0));
        for s in &o.front {
            assert_eq!(s.fitness, score(&s.genome, &points).unwrap(), "scored on all points");
        }
    }
}

/// A leap starts from today's formula, a step from the parent.
#[test]
fn a_leap_starts_from_today() {
    let (start, parent) = (f("(tanh x)"), f("(exp x)"));
    let mut rng = Rng::new(4);
    for (leaps, want) in [(0, 0.5f64.exp()), (100, 0.5f64.tanh())] {
        let mut m = Rewriter { start: start.clone(), most: 5, leaps };
        for _ in 0..50 {
            let got = m.propose(&[&parent], &mut rng).unwrap().unwrap().eval(0.5);
            assert!((got - want).abs() < 1e-12, "{got}, not {want}");
        }
    }
}

/// A part that occurs twice changes at both places or at one.
#[test]
fn a_repeated_part_changes_once_or_everywhere() {
    let e = f("(+ (tanh x) (exp (tanh x)))").neg;
    let mut rng = Rng::new(6);
    let left: BTreeSet<usize> = (0..500).map(|_| rewrite(&e, &mut rng).to_string().matches("tanh").count()).collect();
    assert!(left.is_superset(&BTreeSet::from([0, 1, 2])), "{left:?}");
}

/// GELU's cancellation for negative x is found, with the budget of a test.
#[test]
fn a_search_repairs_gelu() {
    let points = points(REFS, "gelu").unwrap();
    let start = f(TARGETS[0].today);
    let b = Budget { islands: 4, generations: 60, size: 60, threads: 4 };
    let front = evolve(&start, &points, 7, b).front;
    assert!(front[0].fitness.objectives[0] < 2.0, "{} bits: {}", front[0].fitness.objectives[0], front[0].genome);
    for pair in front.windows(2) {
        assert!(pair[0].fitness.objectives[0] < pair[1].fitness.objectives[0]);
        assert!(pair[0].fitness.objectives[1] > pair[1].fitness.objectives[1]);
    }
}
