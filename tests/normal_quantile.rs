//! `normal_ppf` to the last digits (docs/journal/0040).

use cjc_runtime::distributions::{normal_cdf, normal_ppf};
use cjc_runtime::stats::cor_ci;

/// Solved by bisection in 60 digits with mpmath.
const ANSWERS: [(f64, f64); 12] = [
    (1e-300, -37.0470962993612),
    (1e-12, -7.034483825301132),
    (0.001, -3.0902323061678136),
    (0.02425, -1.972961051311885),
    (0.1, -1.2815515655446004),
    (0.3, -0.5244005127080408),
    (0.49999, -2.5066282748960008e-05),
    (0.500000001, 2.5066282037387115e-09),
    (0.6, 0.2533471031357997),
    (0.975, 1.9599639845400538),
    (0.995, 2.5758293035489004),
    (0.9999999999999, 7.3487545403000425),
];

#[test]
fn answers_in_high_precision() {
    for (p, want) in ANSWERS {
        let got = normal_ppf(p).unwrap();
        assert!((got / want - 1.0).abs() < 4e-15, "p = {p:e}: {got:e}, expected {want:e}");
    }
}

#[test]
fn goes_back() {
    for i in 1..1000 {
        let p = i as f64 / 1000.0;
        assert!((normal_cdf(normal_ppf(p).unwrap()) - p).abs() < 4e-16, "p = {p}");
    }
}

/// p and 1 - p that are both exact have opposite quantiles, and 0.5 has 0.
#[test]
fn symmetric() {
    for k in 2..50 {
        let p = 0.5f64.powi(k);
        assert_eq!(normal_ppf(p).unwrap(), -normal_ppf(1.0 - p).unwrap(), "p = 2^-{k}");
        assert_eq!(normal_ppf(0.5 - p / 2.0).unwrap(), -normal_ppf(0.5 + p / 2.0).unwrap(), "p = 0.5 - 2^-{}", k + 1);
    }
    assert_eq!(normal_ppf(0.5).unwrap(), 0.0);
}

/// Larger p, larger quantile, across the places where the method changes and for the smallest numbers.
#[test]
fn increasing() {
    for middle in [1e-307, 0.02425, 0.25, 0.5, 0.75, 0.97575] {
        let x = [0.999999, 0.99999999, 1.0, 1.00000001, 1.000001].map(|f| normal_ppf(middle * f).unwrap());
        assert!(x.windows(2).all(|w| w[0] < w[1]), "near {middle}: {x:?}");
    }
    let smallest = normal_ppf(5e-324).unwrap();
    assert!((smallest / -38.467405617144344 - 1.0).abs() < 2e-9, "{smallest}");
}

/// The interval uses a normal quantile. Expected: SciPy's `pearsonr(x, y).confidence_interval()`.
#[test]
fn correlation_interval() {
    let x = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
    let y = [2.0, 1.0, 4.0, 3.0, 7.0, 5.0, 8.0, 6.0];
    for (alpha, want) in [(0.05, (0.31169805718344, 0.968989208891987)), (0.01, (0.04696717118529558, 0.9820052986163242))] {
        let got = cor_ci(&x, &y, alpha).unwrap();
        assert!((got.0 - want.0).abs() < 2e-14 && (got.1 - want.1).abs() < 2e-14, "{got:?}, expected {want:?}");
    }
}

#[test]
fn both_executors() {
    let src = "print(normal_ppf(0.975), normal_ppf(0.3), normal_ppf(0.000001));\n";
    let (program, diags) = cjc_parser::parse_source(src);
    assert!(!diags.has_errors());
    let mut eval = cjc_eval::Interpreter::new(1);
    eval.exec(&program).unwrap();
    let (_, mir) = cjc_mir_exec::run_program_with_executor(&program, 1).unwrap();
    assert_eq!(eval.output, mir.output);
}
