//! Bartlett's test against R and SciPy (docs/journal/0035).

use cjc_repro::Rng;
use cjc_runtime::hypothesis::bartlett_test;

fn close(got: (f64, f64), want: (f64, f64)) {
    for (g, w) in [(got.0, want.0), (got.1, want.1)] {
        assert!((g - w).abs() <= 1e-12 * w.abs().max(1.0), "{got:?}, expected {want:?}");
    }
}

/// The answers of `bartlett.test` in R 4.4.0.
#[test]
fn answers_of_r() {
    // The data set InsectSprays.
    let sprays: [&[f64]; 6] = [
        &[10.0, 7.0, 20.0, 14.0, 14.0, 12.0, 10.0, 23.0, 17.0, 20.0, 14.0, 13.0],
        &[11.0, 17.0, 21.0, 11.0, 16.0, 14.0, 17.0, 17.0, 19.0, 21.0, 7.0, 13.0],
        &[0.0, 1.0, 7.0, 2.0, 3.0, 1.0, 2.0, 1.0, 3.0, 0.0, 1.0, 4.0],
        &[3.0, 5.0, 12.0, 6.0, 4.0, 3.0, 5.0, 5.0, 5.0, 5.0, 2.0, 4.0],
        &[3.0, 5.0, 3.0, 5.0, 3.0, 6.0, 1.0, 1.0, 3.0, 2.0, 6.0, 4.0],
        &[11.0, 9.0, 15.0, 22.0, 15.0, 16.0, 13.0, 10.0, 26.0, 26.0, 24.0, 13.0],
    ];
    close(bartlett_test(&sprays).unwrap(), (25.959825320368687, 9.0851223329453131e-05));
    let unequal: [&[f64]; 2] = [&[1.0, 3.5, 3.0, 4.5, 2.0, 7.0, 5.5, 6.0], &[2.0, 1.0, 5.0, 4.0, 7.0, 3.0, 9.0]];
    close(bartlett_test(&unequal).unwrap(), (0.59035712798683981, 0.44228105276422081));
}

#[test]
fn edges() {
    // Equal variances.
    assert_eq!(bartlett_test(&[&[1.0, 2.0, 4.0], &[11.0, 12.0, 14.0]]).unwrap(), (0.0, 1.0));
    // One group without variance, in each place.
    let (flat, wide): (&[f64], &[f64]) = (&[1.0, 1.0, 1.0], &[2.0, 1.0, 5.0]);
    for groups in [[flat, wide, wide], [wide, flat, wide], [wide, flat, flat]] {
        assert_eq!(bartlett_test(&groups).unwrap(), (f64::INFINITY, 0.0));
    }
    assert!(bartlett_test(&[flat, flat]).is_err());
    let (statistic, p) = bartlett_test(&[flat, wide, &[1.0, f64::NAN]]).unwrap();
    assert!(statistic.is_nan() && p.is_nan());
}

/// The unit of the data and its zero do not matter, and a p-value is a probability.
#[test]
fn independent_of_the_unit() {
    let mut rng = Rng::seeded(35);
    for _ in 0..2000 {
        let groups: Vec<Vec<f64>> = (0..2 + rng.next_u64() % 4)
            .map(|_| (0..2 + rng.next_u64() % 12).map(|_| (rng.next_u64() % 100) as f64).collect())
            .collect();
        let test = |change: fn(f64) -> f64| {
            let data: Vec<Vec<f64>> = groups.iter().map(|g| g.iter().map(|&v| change(v)).collect()).collect();
            bartlett_test(&data.iter().map(|g| g.as_slice()).collect::<Vec<_>>())
        };
        let Ok((statistic, p)) = test(|v| v) else { continue };
        assert!(statistic >= 0.0 && (0.0..=1.0).contains(&p), "{groups:?}: {statistic}, {p}");
        // A power of two is exact.
        assert_eq!(test(|v| v * 1024.0).unwrap(), (statistic, p));
        assert_eq!(test(|v| v / 4096.0).unwrap(), (statistic, p));
    }
}

#[test]
fn both_executors() {
    let (program, diags) = cjc_parser::parse_source("print(bartlett_test([1.0, 2.0, 4.0], [1.0, 3.0, 9.0], [5.0, 4.0]));\n");
    assert!(!diags.has_errors());
    let mut eval = cjc_eval::Interpreter::new(1);
    eval.exec(&program).unwrap();
    let (_, mir) = cjc_mir_exec::run_program_with_executor(&program, 1).unwrap();
    assert_eq!(eval.output, mir.output);
}
