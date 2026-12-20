//! Very small p-values keep their digits (docs/journal/0042).
//! The expected values are computed from the data with mpmath, in 60 digits.

use cjc_runtime::distributions::{chi2_sf, f_sf};
use cjc_runtime::hypothesis::*;

const A: [f64; 8] = [1.0, 1.5, 0.5, 1.25, 0.75, 2.0, 1.75, 0.25];
const B: [f64; 8] = [31.0, 31.5, 30.25, 31.25, 30.75, 32.0, 31.5, 30.5];
const WIDE: [f64; 8] = [1.0, 200.0, 3000.0, 5.0, 1.0, 9000.0, 2.0, 1.0];

#[track_caller]
fn close(got: f64, want: f64) {
    assert!((got / want - 1.0).abs() < 1e-12, "{got:e}, expected {want:e}");
}

#[test]
fn t_tests() {
    close(t_test(&B, 0.0).unwrap().p_value, 1.4581635504020598e-13);
    close(t_test_two_sample(&A, &B).unwrap().p_value, 2.3074202017191335e-21);
    close(t_test_paired(&A, &B).unwrap().p_value, 2.2762263545868181e-17);
}

#[test]
fn variances() {
    close(anova_oneway(&[&A, &B]).unwrap().p_value, 2.0769453606416162e-21);
    close(bartlett_test(&[&A, &WIDE]).unwrap().1, 3.7344592099195987e-24);
    // Either group may have the larger variance.
    close(f_test(&A, &WIDE).unwrap().1, 3.5485797305808656e-25);
    close(f_test(&WIDE, &A).unwrap().1, 3.5485797305808656e-25);
    assert!(f_test(&A, &A).unwrap().1 <= 1.0);
}

#[test]
fn counts_and_ranks() {
    close(chi_squared_test(&[1000.0, 10.0], &[505.0, 505.0]).unwrap().p_value, 4.8887353444342696e-213);
    let low: Vec<f64> = (0..40).map(f64::from).collect();
    let high: Vec<f64> = (40..80).map(f64::from).collect();
    close(kruskal_wallis(&[&low, &high]).unwrap().p_value, 1.3820849047603637e-14);
    // With two groups it is the same test as Mann-Whitney without the continuity correction.
    close(mann_whitney(&low, &high).unwrap().p_value, 1.3820849047603637e-14);
}

#[test]
fn regression() {
    let y = [30.25, 44.75, 15.5, 37.0, 22.5, 60.25, 52.25, 7.5];
    let r = lm(&A, &y, 8, 1).unwrap();
    close(r.p_values[1], 7.60059244095045e-12);
    close(r.f_p_value, 7.60059244095045e-12);
}

/// Also for large degrees of freedom, where another method is used. Expected: the density integrated in 60 digits.
#[test]
fn upper_tails() {
    for (x, df, want) in [
        (1000.0, 3.0, 1.7994208765314477e-216),
        (1400.0, 1000.0, 7.0321456418285895e-16),
        (1010000.0, 1e6, 9.0685288232620769e-13),
        (1000014200000.0, 1e12, 5.0391047127687023e-24),
    ] {
        let got = chi2_sf(x, df);
        assert!((got / want - 1.0).abs() < 1e-10, "chi2_sf({x}, {df}) = {got:e}, expected {want:e}");
    }
    for (x, df1, df2, want) in [
        (500.0, 3.0, 40.0, 9.9157605754057099e-32),
        (50.0, 200.0, 90.0, 1.2177967450248539e-55),
        (1.1, 20000.0, 30000.0, 6.5253538183009136e-14),
        (1.02, 1e6, 2e6, 1.2347805710034186e-30),
        (30.0, 2.0, 1e9, 9.3576313907042995e-14),
    ] {
        let got = f_sf(x, df1, df2);
        assert!((got / want - 1.0).abs() < 1e-10, "f_sf({x}, {df1}, {df2}) = {got:e}, expected {want:e}");
    }
}

/// The smaller of two tiny p-values stays the smaller one.
#[test]
fn ordered() {
    let p: Vec<f64> = (1..6).map(|k| t_test_two_sample(&A, &B.map(|v| v + 10f64.powi(k))).unwrap().p_value).collect();
    assert!(p.windows(2).all(|w| w[0] > w[1]) && p[4] > 0.0, "{p:?}");
    let tukey = |shift: f64| tukey_hsd(&[&A, &A.map(|v| v + shift)]).unwrap()[0].p_value;
    assert!(tukey(5.0) > tukey(6.0) && tukey(6.0) > 0.0);
}

/// One value ten standard deviations out. The upper tail used to be cut at 1e-15.
#[test]
fn anderson_darling_with_an_outlier() {
    let mut data = [0.0, 0.1, -0.1, 0.2, -0.2, 0.3, -0.3, 0.4, -0.4, 0.5].repeat(10);
    data.push(1000.0);
    close(anderson_darling(&data).unwrap().statistic, 38.655959790112316);
}

/// Both executors print the same digits.
#[test]
fn both_executors() {
    let source = format!("print(t_test_two_sample({A:?}, {B:?}));\nprint(f_test({A:?}, {WIDE:?}));\nprint(anderson_darling({WIDE:?}));\n");
    let (program, diags) = cjc_parser::parse_source(&source);
    assert!(!diags.has_errors());
    let mut eval = cjc_eval::Interpreter::new(1);
    eval.exec(&program).unwrap();
    let (_, mir) = cjc_mir_exec::run_program_with_executor(&program, 1).unwrap();
    assert_eq!(eval.output.len(), 3);
    assert_eq!(eval.output, mir.output);
}
