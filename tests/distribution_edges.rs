//! Distribution functions at infinity, at NaN and for certain events (docs/journal/0037).

use cjc_runtime::distributions::*;

const INF: f64 = f64::INFINITY;
const NAN: f64 = f64::NAN;

/// Every cdf goes from 0 to 1, and every density ends at 0.
#[test]
fn infinity() {
    for shape in [0.5, 1.0, 3.0] {
        for x in [1e300, f64::MAX, INF] {
            for (i, cdf) in [
                normal_cdf(x), t_cdf(x, shape), chi2_cdf(x, shape), f_cdf(x, shape, 2.0), beta_cdf(x, shape, 2.0),
                gamma_cdf(x, shape, 0.5), exp_cdf(x, shape), weibull_cdf(x, shape, 0.5),
            ].into_iter().enumerate() {
                assert_eq!(cdf, 1.0, "cdf {i} of {x}, shape {shape}");
            }
            for (i, pdf) in [
                normal_pdf(x), beta_pdf(x, shape, 2.0), gamma_pdf(x, shape, 0.5), exp_pdf(x, shape), weibull_pdf(x, shape, 0.5),
            ].into_iter().enumerate() {
                assert_eq!(pdf, 0.0, "density {i} of {x}, shape {shape}");
            }
        }
        for cdf in [normal_cdf(-INF), t_cdf(-INF, shape), chi2_cdf(-INF, shape), f_cdf(-INF, shape, 2.0), gamma_cdf(-INF, shape, 0.5)] {
            assert_eq!(cdf, 0.0);
        }
    }
}

#[test]
fn nan() {
    for v in [
        normal_cdf(NAN), t_cdf(NAN, 3.0), chi2_cdf(NAN, 3.0), f_cdf(NAN, 3.0, 4.0), beta_cdf(NAN, 1.0, 1.0), gamma_cdf(NAN, 1.0, 1.0),
        exp_cdf(NAN, 1.0), weibull_cdf(NAN, 1.0, 1.0), beta_pdf(NAN, 1.0, 1.0), gamma_pdf(NAN, 1.0, 1.0), weibull_pdf(NAN, 1.0, 1.0),
        chi2_cdf(INF, NAN), f_cdf(INF, 3.0, NAN), gamma_cdf(INF, NAN, 1.0), gamma_pdf(INF, 2.0, NAN),
        binomial_pmf(3, 10, NAN), binomial_pmf(12, 10, NAN), binomial_cdf(12, 10, NAN), poisson_pmf(0, NAN), poisson_cdf(3, NAN),
        normal_ppf(NAN).unwrap(), t_ppf(NAN, 3.0).unwrap(), t_ppf(0.5, NAN).unwrap(), chi2_ppf(NAN, 3.0).unwrap(),
        chi2_ppf(0.5, NAN).unwrap(), f_ppf(NAN, 3.0, 4.0).unwrap(), f_ppf(0.5, NAN, 4.0).unwrap(), f_ppf(0.5, 3.0, NAN).unwrap(),
    ].into_iter().enumerate() {
        assert!(v.1.is_nan(), "{v:?}");
    }
    // Outside 0 to 1 stays an error.
    for p in [-0.5, 0.0, 1.0, INF] {
        assert!(t_ppf(p, 3.0).is_err() && chi2_ppf(p, 3.0).is_err() && f_ppf(p, 3.0, 4.0).is_err());
    }
}

/// What surely or never happens, and the ends of the beta density.
#[test]
fn zero_times_the_logarithm_of_zero() {
    for k in 0..=12 {
        for (got, want) in [
            (binomial_pmf(k, 10, 0.0), k == 0),
            (binomial_cdf(k, 10, 0.0), true),
            (binomial_pmf(k, 10, 1.0), k == 10),
            (binomial_cdf(k, 10, 1.0), k >= 10),
            (poisson_pmf(k, 0.0), k == 0),
            (poisson_cdf(k, 0.0), true),
        ] {
            assert!((got - f64::from(want)).abs() < 1e-12, "k = {k}: {got}");
        }
    }
    for (got, want) in [
        (beta_pdf(0.0, 1.0, 1.0), 1.0), (beta_pdf(1.0, 1.0, 1.0), 1.0), (beta_pdf(0.0, 1.0, 3.0), 3.0), (beta_pdf(1.0, 3.0, 1.0), 3.0),
        (beta_pdf(0.0, 3.0, 1.0), 0.0), (beta_pdf(1.0, 1.0, 3.0), 0.0),
    ] {
        assert!((got - want).abs() < 1e-12, "{got}, expected {want}");
    }
}

#[test]
fn both_executors() {
    let src = "let inf = 1.0 / 0.0;\nprint(chi2_cdf(inf, 3.0), gamma_cdf(inf, 3.0, 1.0), gamma_pdf(inf, 3.0, 1.0));\n\
               print(t_ppf(0.0 / 0.0, 3.0), binomial_pmf(0, 10, 0.0), f_ppf(0.0 / 0.0, 3.0, 4.0));\n";
    let (program, diags) = cjc_parser::parse_source(src);
    assert!(!diags.has_errors());
    let mut eval = cjc_eval::Interpreter::new(1);
    eval.exec(&program).unwrap();
    let (_, mir) = cjc_mir_exec::run_program_with_executor(&program, 1).unwrap();
    assert_eq!(eval.output, mir.output);
    assert_eq!(eval.output, ["1 1 0", "NaN 1 NaN"]);
}
