//! Distribution functions with large parameters (docs/journal/0038).

use cjc_runtime::distributions::*;

/// Integrals in 40 digits, from `oracles/large_parameters.py`.
#[test]
fn answers_of_integrals() {
    for (i, (got, want)) in [
        (chi2_cdf(5296.352, 5453.0), 0.06575003487850911),
        (chi2_cdf(15434.118, 15364.0), 0.6565983473813858),
        (chi2_cdf(1739117.409, 1739677.0), 0.38221258536078884),
        (chi2_cdf(15868312.054, 15857049.0), 0.9772306941125503),
        (chi2_cdf(1524658177.0, 1524658177.0), 0.5000048163447443),
        (chi2_cdf(106863895215.204, 106864588678.0), 0.06680696772672927),
        (chi2_cdf(1224565525332.833, 1224564899345.0), 0.6554218732553628),
        (t_cdf(-1.5, 5453.0), 0.06683614750223746),
        (t_cdf(0.4, 15364.0), 0.655418961153408),
        (t_cdf(-1.5, 1728585.0), 0.0668072925860635),
        (t_cdf(0.4, 16575704.0), 0.6554217390330982),
        (t_cdf(-1.5, 1020686340.0), 0.06680720142350849),
        (t_cdf(0.4, 13239788832.0), 0.6554217416070975),
        (t_cdf(-1.5, 1473458287345.0), 0.0668072012689652),
        (t_cdf(4.0, 1106693447783.0), 0.9999683287581648),
        (f_cdf(0.9535268530310065, 5453.0, 3372.0), 0.06164272211325955),
        (f_cdf(1.8, 3.0, 15268.0), 0.8552079461949956),
        (f_cdf(1.0021773538278511, 141876.0, 128753.0), 0.6552263071839571),
        (f_cdf(3.5, 3.0, 1030159.0), 0.9852387744288096),
        (f_cdf(0.9999504314003363, 174307038.0, 126370281.0), 0.3820822426203853),
        (f_cdf(1.5, 3.0, 1941245019.0), 0.7877097122780206),
        (f_cdf(1.000034121591184, 11690692084.0, 16667433946.0), 0.9772481874304996),
    ].into_iter().enumerate() {
        assert!((got - want).abs() < 1e-9, "{i}: {got}, expected {want}");
    }
}

/// Nothing jumps where the code changes to the forms for large parameters.
#[test]
fn no_step_at_the_limit() {
    for z in [-2.0, -0.5, 0.0, 0.5, 2.0] {
        let chi2 = |df: f64| chi2_cdf(df + z * (2.0 * df).sqrt(), df);
        let t = |df: f64| t_cdf(z, df);
        let f = |df: f64| f_cdf(1.0 + z * (2.0 / df + 2.0 / 300.0).sqrt(), df, 300.0);
        let functions: [&dyn Fn(f64) -> f64; 3] = [&chi2, &t, &f];
        for (i, cdf) in functions.into_iter().enumerate() {
            let values = [1998.0, 1999.0, 2000.0, 2001.0, 2002.0].map(cdf);
            for w in values.windows(3) {
                assert!((w[0] - 2.0 * w[1] + w[2]).abs() < 2e-9, "function {i}, z = {z}: {values:?}");
            }
        }
    }
}

#[test]
fn quantiles_go_back() {
    for df in [3e3, 1e5, 1e7] {
        for p in [0.001, 0.3, 0.5, 0.9] {
            assert!((chi2_cdf(chi2_ppf(p, df).unwrap(), df) - p).abs() < 1e-9, "df {df}, p {p}");
        }
    }
}

/// More degrees of freedom than the series can handle: no answer, not a wrong one.
#[test]
fn no_wrong_answer_without_convergence() {
    assert!(chi2_cdf(1e16, 1e16).is_nan());
    // Far from the middle it still converges.
    assert_eq!(chi2_cdf(2e16, 1e16), 1.0);
}

/// The limits are the normal and the chi-squared distribution.
#[test]
fn infinite_degrees_of_freedom() {
    let inf = f64::INFINITY;
    for x in [0.2, 0.9, 1.0, 1.7, 5.0] {
        assert_eq!([t_cdf(x, inf), t_cdf(-x, inf)], [normal_cdf(x), normal_cdf(-x)]);
        for (limit, near) in [
            (t_cdf(x, inf), t_cdf(x, 1e12)),
            (f_cdf(x, 3.0, inf), f_cdf(x, 3.0, 1e12)),
            (f_cdf(x, inf, 3.0), f_cdf(x, 1e12, 3.0)),
        ] {
            assert!((limit - near).abs() < 1e-11, "x = {x}: {limit}, {near}");
        }
    }
    assert_eq!([f_cdf(0.5, inf, inf), f_cdf(2.0, inf, inf), f_cdf(inf, inf, 3.0)], [0.0, 1.0, 1.0]);
    assert!(t_cdf(f64::NAN, inf).is_nan() && f_cdf(f64::NAN, inf, inf).is_nan() && f_cdf(1.0, f64::NAN, inf).is_nan());
}

#[test]
fn both_executors() {
    let src = "print(chi2_cdf(100000.0, 100000.0), t_cdf(1.0, 1.0e9), f_cdf(1.0, 50000.0, 70000.0));\n";
    let (program, diags) = cjc_parser::parse_source(src);
    assert!(!diags.has_errors());
    let mut eval = cjc_eval::Interpreter::new(1);
    eval.exec(&program).unwrap();
    let (_, mir) = cjc_mir_exec::run_program_with_executor(&program, 1).unwrap();
    assert_eq!(eval.output, mir.output);
}
