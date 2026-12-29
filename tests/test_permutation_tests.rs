//! `permutation_test_mean` and `permutation_test_corr` of Bastion count ties (journal 0101).
//!
//! The same seed gives the same random orders, so data as whole numbers and the same data scaled or
//! moved must give the same p-value. Whole numbers of this size are added without rounding.

use std::path::Path;

/// The two numbers that each call returns; the same in `cjc-eval`, MIR and `--mir-opt`.
fn run(calls: &[String]) -> Vec<[f64; 2]> {
    let library = Path::new(env!("CARGO_MANIFEST_DIR")).join("lib/bastion/resampling.cjcl");
    let prints: String = calls.iter().map(|c| format!("print({c});\n")).collect();
    let src = format!("{}\n{prints}", std::fs::read_to_string(library).unwrap());
    let (program, diags) = cjc_parser::parse_source(&src);
    assert!(!diags.has_errors(), "{:?}", diags.diagnostics);
    let mut eval = cjc_eval::Interpreter::new(1);
    eval.exec(&program).unwrap();
    let mir = cjc_mir_exec::run_program_with_executor(&program, 1).unwrap().1.output;
    let opt = cjc_mir_exec::run_program_optimized_with_executor(&program, 1).unwrap().1.output;
    assert_eq!((&eval.output, &eval.output), (&mir, &opt));
    let numbers = |line: &String| {
        let mut parts = line.trim_matches(['[', ']']).split(", ").map(|p| p.parse().unwrap());
        [parts.next().unwrap(), parts.next().unwrap()]
    };
    eval.output.iter().map(numbers).collect()
}

fn call(name: &str, xs: &[f64], ys: &[f64], b: u32, seed: u64) -> String {
    format!("permutation_test_{name}({xs:?}, {ys:?}, {b}, {seed})")
}

struct Rng(u64);

impl Rng {
    fn below(&mut self, n: u64) -> u64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (self.0 >> 33) % n
    }

    fn whole(&mut self, len: u64, top: u64) -> Vec<f64> {
        (0..len).map(|_| self.below(top + 1) as f64).collect()
    }
}

/// `v / scale + offset`: the same values up to rounding, in other units.
const UNITS: [(f64, f64); 9] =
    [(10.0, 0.0), (100.0, 0.0), (3.0, 0.0), (7.0, 0.0), (1e-3, 0.0), (10.0, 1e3), (10.0, -1e5), (10.0, 1e8), (3e200, 0.0)];

fn in_units(v: &[f64], (scale, offset): (f64, f64)) -> Vec<f64> {
    v.iter().map(|x| x / scale + offset).collect()
}

/// The p-values in every unit, next to that of the whole numbers.
fn compare(name: &str, data: &[(Vec<f64>, Vec<f64>)], units: &[(f64, f64)]) {
    let mut calls = Vec::new();
    for (i, (xs, ys)) in data.iter().enumerate() {
        calls.push(call(name, xs, ys, 60, i as u64));
        calls.extend(units.iter().map(|u| call(name, &in_units(xs, *u), &in_units(ys, *u), 60, i as u64)));
    }
    let results = run(&calls);
    for (row, calls) in results.chunks(units.len() + 1).zip(calls.chunks(units.len() + 1)) {
        for (got, call) in row.iter().zip(calls) {
            assert_eq!(got[1], row[0][1], "{call}\nwhole numbers: {}", calls[0]);
        }
    }
}

#[test]
fn the_unit_does_not_change_the_p_value_of_a_mean() {
    let mut rng = Rng(5);
    let data: Vec<_> = (0..40)
        .map(|_| {
            let top = [6, 20, 100][rng.below(3) as usize];
            let (nx, ny) = (2 + rng.below(8), 2 + rng.below(8));
            (rng.whole(nx, top), rng.whole(ny, top))
        })
        .collect();
    compare("mean", &data, &UNITS);
}

#[test]
fn the_unit_does_not_change_the_p_value_of_a_correlation() {
    let mut rng = Rng(6);
    let mut data = Vec::new();
    while data.len() < 40 {
        let n = 3 + rng.below(7);
        let (xs, ys) = (rng.whole(n, 20), rng.whole(n, 9));
        if [&xs, &ys].iter().all(|v| v.iter().any(|x| *x != v[0])) {
            data.push((xs, ys));
        }
    }
    // Not 1e8: there the spread is a few thousand rounding steps, and not 3e200: its squares are 0.
    compare("corr", &data, &UNITS[..7]);
}

/// The share of all orders, counted by hand.
#[test]
fn p_values_are_near_the_exact_ones() {
    let v = |a: &[i32], s: f64| a.iter().map(|x| *x as f64 / s).collect::<Vec<_>>();
    let results = run(&[
        call("mean", &v(&[1, 2, 3], 10.0), &v(&[4, 5, 6], 10.0), 3000, 1),
        call("mean", &v(&[4, 5, 6], 10.0), &v(&[1, 2, 3], 10.0), 3000, 1),
        call("corr", &v(&[1, 2, 3, 4], 10.0), &v(&[1, 2, 3, 4], 10.0), 3000, 1),
        call("corr", &v(&[1, 2, 3, 4], 10.0), &v(&[4, 3, 2, 1], 10.0), 3000, 1),
        call("mean", &v(&[2, 2], 1.0), &v(&[2, 2, 2], 1.0), 50, 1),
    ]);
    for (got, want) in results.iter().zip([0.1, 0.1, 2.0 / 24.0, 2.0 / 24.0, 1.0]) {
        assert!((got[1] - want).abs() < 0.02, "{got:?}, exact {want}");
    }
}

/// The tolerance must not swallow a difference that is really there.
#[test]
fn small_true_differences_still_count() {
    let e = 1e-12;
    let results = run(&[
        // Two of six groups reach the observed difference.
        call("mean", &[1.0, 1.0], &[2.0, 2.0 + e], 3000, 1),
        // One pair differs by 1e-12 only; all orders are different.
        call("mean", &[0.0, 1.0], &[1.0 + e, 2.0], 3000, 1),
        call("mean", &[0.0, 1.0], &[1.0, 2.0], 3000, 1),
        call("corr", &[0.0, 1.0, 2.0], &[0.0, 1.0, 2.0 + 1e-9], 3000, 1),
        // The observed order and its mirror image; two others are smaller by 1e-9.
        call("corr", &[0.0, 1.0, 1.0 + 1e-9], &[0.0, 1.0, 2.0], 3000, 1),
    ]);
    for (i, want) in [2.0 / 6.0, 2.0 / 6.0, 4.0 / 6.0, 2.0 / 6.0, 2.0 / 6.0].iter().enumerate() {
        assert!((results[i][1] - want).abs() < 0.04, "case {i}: {:?}, exact {want}", results[i]);
    }
}

/// No order can be compared with such data; 0 would say "certainly different".
#[test]
fn data_that_is_not_finite_has_no_p_value() {
    let bad = [f64::NAN, f64::INFINITY, f64::NEG_INFINITY];
    let text = |v: f64| if v.is_nan() { "0.0 / 0.0" } else if v > 0.0 { "1.0 / 0.0" } else { "-1.0 / 0.0" };
    let mut calls = Vec::new();
    for v in bad {
        calls.push(format!("permutation_test_mean([1.0, {}], [2.0, 3.0], 20, 1)", text(v)));
        calls.push(format!("permutation_test_mean([1.0, 2.0], [{}, 3.0], 20, 1)", text(v)));
        calls.push(format!("permutation_test_corr([1.0, {}, 2.0], [2.0, 3.0, 1.0], 20, 1)", text(v)));
    }
    for (call, got) in calls.iter().zip(run(&calls)) {
        assert!(got[1].is_nan(), "{call}: {got:?}");
    }
}
