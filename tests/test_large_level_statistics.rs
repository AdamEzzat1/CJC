//! Statistics of values that are large compared with their spread (journal 0116). Adding a whole
//! number to whole numbers changes no moment, so the exact result comes from the small ones.

use cjc_runtime::{spread, stats};

/// Σ(n x - Σx)ᵏ for k = 2, 3, 4, which is n^(k+1) times the central moment, without rounding.
fn moments(x: &[i64]) -> [i128; 3] {
    let n = x.len() as i128;
    let total: i128 = x.iter().map(|v| *v as i128).sum();
    [2, 3, 4].map(|k| x.iter().map(|v| (n * *v as i128 - total).pow(k)).sum::<i128>())
}

fn cross(x: &[i64], y: &[i64]) -> f64 {
    let n = x.len() as i128;
    let sum = |v: &[i64]| -> i128 { v.iter().map(|v| *v as i128).sum() };
    let products: i128 = x.iter().zip(y).map(|(a, b)| *a as i128 * *b as i128).sum();
    (n * products - sum(x) * sum(y)) as f64 / n as f64
}

fn numbers(seed: u64, n: usize) -> Vec<i64> {
    let mut state = seed;
    (0..n)
        .map(|_| {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let u = (state >> 40) as i64 % 41;
            u * u / 100 // 0 to 16, more small ones than large ones
        })
        .collect()
}

#[test]
fn the_level_does_not_matter() {
    for n in [4, 5, 10, 37, 300, 5000] {
        let (x, y) = (numbers(n as u64, n), numbers(99 + n as u64, n));
        let size = n as f64;
        let exact = {
            let [a, b, c] = moments(&x).map(|m| m as f64);
            let m2 = a / size.powi(3);
            [m2, b / size.powi(4) / m2.powf(1.5), c / size.powi(5) / (m2 * m2) - 3.0]
        };
        let mean = x.iter().sum::<i64>() as f64 / size;
        for level in [0i64, 1, -1_000, 100_000_000, 1_000_000_000_000, -1_000_000_000_000_000] {
            let at = |v: &[i64]| -> Vec<f64> { v.iter().map(|v| (v + level) as f64).collect() };
            let (a, b) = (at(&x), at(&y));
            let close = |what: &str, got: f64, want: f64, scale: f64| {
                assert!((got - want).abs() <= 3e-14 * scale, "{what}, n {n}, level {level}: {got}, not {want}");
            };
            let m2 = exact[0];
            close("pop_variance", stats::pop_variance(&a).unwrap(), m2, m2);
            close("variance", stats::variance(&a).unwrap(), m2 * size / (size - 1.0), m2);
            close("pop_sd", stats::pop_sd(&a).unwrap(), m2.sqrt(), m2.sqrt());
            close("sd", stats::sd(&a).unwrap(), (m2 * size / (size - 1.0)).sqrt(), m2.sqrt());
            close("skewness", stats::skewness(&a).unwrap(), exact[1], 1.0 + exact[1].abs());
            close("kurtosis", stats::kurtosis(&a).unwrap(), exact[2], 3.0 + exact[2].abs());
            close("t.var()", spread::variance(&a, spread::plain), m2, m2 * size.sqrt());
            let sd = (m2 * size / (size - 1.0)).sqrt();
            for (z, v) in stats::z_score(&a).unwrap().iter().zip(&x) {
                close("z_score", *z, (*v as f64 - mean) / sd, 1.0 + z.abs());
            }
            let (xy, xx, yy) = (cross(&x, &y), cross(&x, &x), cross(&y, &y));
            let scale = (xx * yy).sqrt();
            close("cov", stats::cov(&a, &b).unwrap() * size, xy, scale);
            close("sample_cov", stats::sample_cov(&a, &b).unwrap() * (size - 1.0), xy, scale);
            close("cor", stats::cor(&a, &b).unwrap(), xy / scale, 1.0);
        }
    }
}

#[test]
fn the_order_of_the_data_changes_no_bit() {
    let x: Vec<f64> = numbers(5, 500).iter().map(|v| *v as f64 * 0.1 + 1e9 / 3.0).collect();
    let all = |x: &[f64]| [stats::variance(x), stats::pop_sd(x), stats::skewness(x), stats::kurtosis(x)].map(|v| v.unwrap().to_bits());
    let want = all(&x);
    for turn in [1, 7, 250, 499] {
        let mut other = x.clone();
        other.rotate_left(turn);
        assert_eq!(all(&other), want);
        other.reverse();
        assert_eq!(all(&other), want);
    }
}

#[test]
fn equal_values_have_no_spread() {
    for value in [0.1, 1e12 + 0.1, -1.0 / 3.0, 1e300] {
        for n in (4..60).chain([4_999, 100_001]) {
            let x = vec![value; n];
            assert_eq!(stats::variance(&x), Ok(0.0), "{value} {n}");
            assert_eq!(stats::sd(&x), Ok(0.0), "{value} {n}");
            assert!(stats::z_score(&x).unwrap_err().contains("zero standard deviation"), "{value} {n}");
            if value == 1e300 {
                continue; // The others have no protection against overflow: NaN for some n.
            }
            assert!(stats::skewness(&x).unwrap_err().contains("zero variance"), "{value} {n}");
            assert!(stats::kurtosis(&x).unwrap_err().contains("zero variance"), "{value} {n}");
            assert!(stats::cor(&x, &x).unwrap_err().contains("zero variance"), "{value} {n}");
        }
    }
}

#[test]
fn nan_and_infinity_stay_visible() {
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let x = [1.0, 2.0, bad, 4.0, 9.0];
        for v in [stats::variance(&x), stats::pop_sd(&x), stats::skewness(&x), stats::kurtosis(&x)] {
            assert!(v.unwrap().is_nan(), "{bad}");
        }
        assert!(spread::variance(&x, spread::plain).is_nan(), "{bad}");
    }
}

/// Huge values whose mean is rounded: the correction overflows too, and inf - inf would be NaN.
#[test]
fn an_overflow_stays_an_overflow() {
    let x = [1e300, 2e300, 2e300, 3e300, 5e300, 5e300, 1e300];
    assert_eq!(stats::cov(&x, &x), Ok(f64::INFINITY));
    assert_eq!(stats::sample_cov(&x, &x), Ok(f64::INFINITY));
    assert!(stats::sd(&x).unwrap().is_finite());
    // The sum overflows, so the mean is infinite.
    let y = [1e308, 1.5e308, 1.2e308, 0.0];
    assert_eq!(stats::z_score(&y).unwrap(), [f64::NEG_INFINITY; 4]);
}

/// With plain sums, the two halves of the formula are rounded differently. The difference for equal
/// values can be below 0, as in the last case, and its root would be NaN.
#[test]
fn a_tensor_of_equal_values_has_a_real_deviation() {
    for value in [0.1, 1.0 / 3.0, 1e12 + 0.1] {
        for n in (1..400).chain([5_000, 30_000, 100_001]) {
            let sd = spread::std(&vec![value; n], spread::plain);
            assert!((0.0..=1e-11 * value).contains(&sd), "{value} {n}: {sd}");
        }
    }
    assert_eq!(spread::std(&vec![1.2241059625; 987_741], spread::plain), 0.0);
}

/// The builtins, in both executors. The five numbers at level 0 have exact results.
#[test]
fn scripts_get_the_same_statistics_at_every_level() {
    let run = |level: &str| {
        let src = format!(
            "let x = [{level} + 0.0, {level} + 1.0, {level} + 3.0, {level} + 4.0, {level} + 7.0];
             let y = [{level} + 2.0, {level} + 0.0, {level} + 5.0, {level} + 1.0, {level} + 7.0];
             let t = Tensor.from_vec(x, [5]);
             print(variance(x)); print(sd(x)); print(se(x)); print(sample_variance(x)); print(sample_sd(x));
             print(skewness(x)); print(kurtosis(x)); print(z_score(x));
             print(cov(x, y)); print(sample_cov(x, y)); print(cor(x, y));
             print(t.var()); print(t.std()); print(tensor_var_axis(Tensor.from_vec(x, [1, 5]), 1).get([0]));"
        );
        let (program, diags) = cjc_parser::parse_source(&src);
        assert!(!diags.has_errors(), "{src}");
        let mut eval = cjc_eval::Interpreter::new(0);
        eval.exec(&program).unwrap();
        let (_, mir) = cjc_mir_exec::run_program_with_executor(&program, 0).unwrap();
        assert_eq!(eval.output, mir.output);
        eval.output
    };
    let want = run("0.0");
    assert_eq!(want[0], "7.5");
    for level in ["1000.0", "1e9", "-1e12", "1e15"] {
        assert_eq!(run(level), want, "{level}");
    }
}
