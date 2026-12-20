//! The F-test for equal variances against R (docs/journal/0036).

use cjc_repro::Rng;
use cjc_runtime::distributions::f_cdf;
use cjc_runtime::hypothesis::f_test;

const A: [f64; 8] = [1.0, 3.5, 3.0, 4.5, 2.0, 7.0, 5.5, 6.0];

/// The answers of `var.test` in R 4.4.0. In the first three the old p-value was above 1.
#[test]
fn answers_of_r() {
    let cases: [(&[f64], f64, f64); 4] = [
        (&[1.0, 3.0, 5.0], 1.0613839285714286, 0.86833310677671272),
        (&[1.0, 3.0, 5.1], 1.0100402175144445, 0.83634561711117583),
        (&[1.0, 4.0, 4.5, 0.5], 1.0189285714285714, 0.90856902990533706),
        (&[1.0, 5.2], 0.48135325558794945, 0.38536872302975667),
    ];
    for (b, f, p) in cases {
        for (got, want) in [(f_test(&A, b).unwrap(), f), (f_test(b, &A).unwrap(), 1.0 / f)] {
            assert!((got.0 - want).abs() < 1e-12 && (got.1 - p).abs() < 1e-12, "{b:?}: {got:?}");
        }
    }
}

#[test]
fn no_variance() {
    let flat = [1.0, 1.0, 1.0];
    assert_eq!(f_test(&A, &flat).unwrap(), (f64::INFINITY, 0.0));
    assert_eq!(f_test(&flat, &A).unwrap(), (0.0, 0.0));
    let (f, p) = f_test(&flat, &flat).unwrap();
    assert!(f.is_nan() && p.is_nan());
    // The product with the degrees of freedom is infinite too.
    assert_eq!([f_cdf(f64::INFINITY, 3.0, 4.0), f_cdf(1e308, 3.0, 4.0)], [1.0, 1.0]);
    assert!(f_cdf(f64::NAN, 3.0, 4.0).is_nan());
}

/// A p-value is a probability, and the order of the groups does not matter.
#[test]
fn symmetric() {
    let mut rng = Rng::seeded(36);
    for _ in 0..5000 {
        let mut group = || (0..2 + rng.next_u64() % 14).map(|_| (rng.next_u64() % 50) as f64).collect::<Vec<_>>();
        let (a, b) = (group(), group());
        let (p, q) = (f_test(&a, &b).unwrap().1, f_test(&b, &a).unwrap().1);
        if p.is_nan() && q.is_nan() {
            continue;
        }
        assert!((0.0..=1.0).contains(&p) && (p - q).abs() < 1e-10, "{a:?} {b:?}: {p} {q}");
    }
}

#[test]
fn both_executors() {
    let src = "print(f_test([1.0, 3.0, 5.0], [1.0, 3.5, 3.0, 4.5, 2.0, 7.0, 5.5, 6.0]));\nprint(f_cdf(1.0 / 0.0, 3.0, 4.0));\n";
    let (program, diags) = cjc_parser::parse_source(src);
    assert!(!diags.has_errors());
    let mut eval = cjc_eval::Interpreter::new(1);
    eval.exec(&program).unwrap();
    let (_, mir) = cjc_mir_exec::run_program_with_executor(&program, 1).unwrap();
    assert_eq!(eval.output, mir.output);
    assert!(eval.output[0].contains("p_value: 0.8683331067767") && eval.output[1] == "1", "{:?}", eval.output);
}
