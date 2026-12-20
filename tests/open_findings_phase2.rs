//! Four findings of Phase 2 that were left open, fixed together (journal 0044): `argmax` of an
//! empty tensor, NaN in `cut`, `chi2_sf` and `f_sf` in scripts, and the p-value of `tukey_hsd`.
//! The `cross_entropy` gradient has its tests in `crates/cjc-ad/tests/fuzzer_findings.rs`.

use cjc_runtime::distributions::t_cdf;
use cjc_runtime::hypothesis::{studentized_range_sf, tukey_hsd};

/// The printed value of `expr` in both executors, which must agree; "error" for an error.
fn run(expr: &str) -> String {
    let src = format!("print({expr});\n");
    let (program, diags) = cjc_parser::parse_source(&src);
    assert!(!diags.has_errors(), "{src}");
    let mut eval = cjc_eval::Interpreter::new(1);
    let a = eval.exec(&program).map(|_| eval.output.join("\n")).unwrap_or("error".into());
    let b = cjc_mir_exec::run_program_with_executor(&program, 1).map(|(_, m)| m.output.join("\n"));
    assert_eq!(a, b.unwrap_or("error".into()), "{src}");
    a
}

#[test]
fn argmax_of_an_empty_tensor_is_an_error() {
    for f in ["argmax", "argmin"] {
        assert_eq!(run(&format!("{f}(Tensor.from_vec([], [0]))")), "error");
        assert_eq!(run(&format!("{f}(Tensor.from_vec([2.0], [1]))")), "0");
    }
}

#[test]
fn cut_leaves_nan_missing() {
    let nan = "0.0 / 0.0";
    let got = run(&format!("cut([1.0, {nan}, 5.0, -{nan}], [0.0, 2.0])"));
    assert_eq!(got, "[(0,2], NA, (2,inf), NA]");
    assert_eq!(run(&format!("cut([1.0], [0.0, {nan}])")), "error");
}

#[test]
fn scripts_get_the_upper_tails() {
    // From mpmath at 40 digits. `1.0 - chi2_cdf(..)` is exactly 0 for both.
    for (expr, want) in [("chi2_sf(1000.0, 10)", 1.8702907209159498e-208), ("f_sf(200.0, 3, 50)", 7.808783947397446e-28)] {
        let got: f64 = run(expr).parse().unwrap();
        assert!((got / want - 1.0).abs() < 1e-10, "{expr} = {got:e}, expected {want:e}");
    }
    assert_eq!(run("1.0 - chi2_cdf(1000.0, 10)"), "0");
    assert_eq!(run("chi2_sf(3.0, 4) + chi2_cdf(3.0, 4) - 1.0").parse::<f64>().unwrap().abs() < 1e-15, true);
    assert_eq!(run("f_sf(1.0, 2)"), "error");
}

/// For two means the studentized range is sqrt 2 times |t|, so the upper tail is 2 P(t < -q/sqrt 2).
#[test]
fn two_means_give_the_t_distribution() {
    for df in [1.0, 2.0, 5.0, 30.0, 1000.0, 1e5] {
        for q in [0.1, 1.0, 3.0, 8.0, 20.0, 50.0] {
            let want = 2.0 * t_cdf(-q / std::f64::consts::SQRT_2, df);
            let got = studentized_range_sf(q, 2.0, df);
            assert!((got / want - 1.0).abs() < 1e-8, "q {q}, df {df}: {got:e}, expected {want:e}");
        }
    }
}

/// More than two means, against mpmath at 30 digits (`oracles/tukey.py`). R's `ptukey` is wrong
/// for the last two by up to 60%, SciPy's `studentized_range.sf` agrees with these.
#[test]
fn more_means_against_mpmath() {
    for (q, k, df, want) in [
        (3.0, 3.0, 5.0, 0.1798922618265652),
        (6.0, 3.0, 10.0, 0.0044204153423150908),
        (10.0, 5.0, 10.0, 0.00025566823667282247),
        (20.0, 3.0, 30.0, 2.4767420537504677e-14),
        (30.0, 5.0, 2.0, 0.0068049752704077704),
        (50.0, 5.0, 2.0, 0.00245799603369825),
        (15.0, 20.0, 5.0, 0.00348378479179716),
    ] {
        let got = studentized_range_sf(q, k, df);
        assert!((got / want - 1.0).abs() < 1e-8, "q {q}, k {k}, df {df}: {got:e}, expected {want:e}");
    }
}

#[test]
fn edges_of_the_studentized_range() {
    assert_eq!(studentized_range_sf(0.0, 3.0, 5.0), 1.0);
    assert_eq!(studentized_range_sf(f64::INFINITY, 3.0, 5.0), 0.0);
    for (q, k, df) in [(f64::NAN, 3.0, 5.0), (1.0, 1.0, 5.0), (1.0, 3.0, 0.5), (1.0, 3.0, f64::NAN)] {
        assert!(studentized_range_sf(q, k, df).is_nan(), "{q} {k} {df}");
    }
    let p: Vec<f64> = (1..40).map(|q| studentized_range_sf(q as f64, 4.0, 12.0)).collect();
    assert!(p.windows(2).all(|w| w[0] > w[1]) && p[38] > 0.0, "{p:?}");
}

/// The test reports the exact tail for its own q and degrees of freedom, in both executors.
#[test]
fn tukey_hsd_uses_the_exact_tail() {
    let groups: [&[f64]; 3] = [&[4.1, 5.0, 4.6, 5.2], &[6.3, 6.9, 7.4, 6.0], &[5.1, 4.9, 5.6, 5.3]];
    for pair in tukey_hsd(&groups).unwrap() {
        assert_eq!(pair.p_value.to_bits(), studentized_range_sf(pair.q_statistic, 3.0, 9.0).to_bits());
    }
    let script = run("tukey_hsd([4.1, 5.0, 4.6, 5.2], [6.3, 6.9, 7.4, 6.0], [5.1, 4.9, 5.6, 5.3])[0].p_value");
    assert_eq!(script.parse::<f64>().unwrap(), tukey_hsd(&groups).unwrap()[0].p_value);
}
