//! Quantiles far out, near the middle and out of the old search range (docs/journal/0039).

use cjc_runtime::distributions as d;
use std::f64::consts::PI;

fn t_ppf(p: f64, df: f64) -> f64 {
    d::t_ppf(p, df).unwrap()
}

fn chi2_ppf(p: f64, df: f64) -> f64 {
    d::chi2_ppf(p, df).unwrap()
}

fn f_ppf(p: f64, df1: f64, df2: f64) -> f64 {
    d::f_ppf(p, df1, df2).unwrap()
}

/// Solved in 50 digits with `difference` of `oracles/quantiles.py`.
#[test]
fn answers_in_high_precision() {
    for (i, (got, want)) in [
        (t_ppf(1e-12, 1.0), -318309886183.79065),
        (t_ppf(0.9999999999999, 30.0), 12.499475163959918),
        (t_ppf(0.500000001, 10.0), 2.5699779622465496e-09),
        (t_ppf(0.4999, 3.0), -0.00027206990911047337),
        (t_ppf(0.999999, 2.0), 707.1057205157671),
        (t_ppf(1e-100, 2.0), -7.071067811865475e+49),
        (t_ppf(1e-200, 1.0), -3.183098861837907e+199),
        (chi2_ppf(1e-12, 0.5), 1.349939578622346e-48),
        (chi2_ppf(0.9999999999999, 1.0), 55.36641369262503),
        (chi2_ppf(0.01, 0.1), 1.1689264114573063e-40),
        (chi2_ppf(0.999999999999999, 40.0), 156.66007681937748),
        (f_ppf(0.99, 1.0, 1.0), 4052.1806954768217),
        (f_ppf(1e-12, 1.0, 5.0), 1.7348913986289886e-24),
        (f_ppf(0.999999, 6.0, 1.0), 585937499965.9131),
        (f_ppf(0.999, 3.0, 0.5), 285604395827.4146),
        (f_ppf(0.9999999999999, 4.0, 20.0), 121.32937020217719),
    ].into_iter().enumerate() {
        assert!((got / want - 1.0).abs() < 1e-11, "{i}: {got:e}, expected {want:e}");
    }
}

/// With 1 and 2 degrees of freedom there are formulas.
#[test]
fn formulas() {
    for p in [1e-300, 1e-30, 1e-5, 0.003, 0.2] {
        let t1 = -1.0 / (PI * p).tan();
        let t2 = (2.0 * p - 1.0) / (2.0 * p * (1.0 - p)).sqrt();
        let chi2 = -2.0 * (-p).ln_1p();
        for (got, want) in [(t_ppf(p, 1.0), t1), (t_ppf(p, 2.0), t2), (chi2_ppf(p, 2.0), chi2)] {
            assert!((got / want - 1.0).abs() < 1e-11, "p {p}: {got:e}, expected {want:e}");
        }
    }
}

#[test]
fn middle_and_symmetry() {
    for df in [0.3, 1.0, 7.0, 1e4, f64::INFINITY] {
        assert_eq!(t_ppf(0.5, df), 0.0);
        for p in [0.25, 0.4921875, 0.0009765625] {
            let (low, high) = (t_ppf(p, df), t_ppf(1.0 - p, df));
            assert!(low < 0.0 && (low / high + 1.0).abs() < 1e-9, "df {df}, p {p}: {low}, {high}");
        }
    }
}

/// Larger p, larger quantile, also where the search changes its method.
#[test]
fn increasing() {
    let ps = [1e-9, 0.0009, 0.489999, 0.490001, 0.499, 0.5, 0.501, 0.509999, 0.510001, 0.9, 0.998999, 0.999001, 1.0 - 1e-9];
    for df in [0.4, 3.0, 90.0, 5000.0] {
        for w in ps.windows(2) {
            assert!(t_ppf(w[0], df) < t_ppf(w[1], df), "t, df {df}, {w:?}");
            assert!(chi2_ppf(w[0], df) < chi2_ppf(w[1], df), "chi2, df {df}, {w:?}");
            assert!(f_ppf(w[0], df, 2.0) < f_ppf(w[1], df, 2.0), "F, df {df}, {w:?}");
        }
    }
}

/// Too small or too large for a 64-bit number, no answer, and parameters that make no sense.
#[test]
fn edges() {
    assert_eq!([t_ppf(1e-300, 0.5), t_ppf(1.0 - 1e-15, 0.01)], [f64::NEG_INFINITY, f64::INFINITY]);
    assert_eq!([chi2_ppf(1e-300, 0.5), f_ppf(1e-300, 0.5, 3.0), chi2_ppf(0.3, f64::INFINITY)], [0.0, 0.0, f64::INFINITY]);
    // chi2_cdf has no answer here, see journal 0038.
    assert!(chi2_ppf(0.5, 1e13).is_nan());
    for df in [0.0, -1.0] {
        assert!(t_ppf(0.3, df).is_nan() && chi2_ppf(0.3, df).is_nan());
        assert!(f_ppf(0.3, df, 3.0).is_nan() && f_ppf(0.3, 3.0, df).is_nan());
    }
}

#[test]
fn both_executors() {
    let src = "print(t_ppf(0.000001, 1.0), t_ppf(0.5, 10.0), chi2_ppf(0.01, 0.1), f_ppf(0.99, 1.0, 1.0));\n";
    let (program, diags) = cjc_parser::parse_source(src);
    assert!(!diags.has_errors());
    let mut eval = cjc_eval::Interpreter::new(1);
    eval.exec(&program).unwrap();
    let (_, mir) = cjc_mir_exec::run_program_with_executor(&program, 1).unwrap();
    assert_eq!(eval.output, mir.output);
}
