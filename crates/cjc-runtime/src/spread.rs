//! Variance and standard deviation without a needless overflow.
//!
//! Squares leave the range of f64 for deviations above 1e154, so a standard deviation
//! of 1e200 came out as infinity. Results that were finite keep their bits: the data is
//! shifted and scaled only when finite data gives a result that is not finite.

/// Scaling by a power of two is exact, and the squares of `x * DOWN` stay in range.
const DOWN: f64 = f64::from_bits((1023 - 600) << 52);
const UP: f64 = f64::from_bits((1023 + 600) << 52);

/// `(v, s)`: the variance is `v * s * s`, the standard deviation `sqrt(v) * s`.
fn scaled(data: &[f64], formula: impl Fn(&[f64]) -> f64) -> (f64, f64) {
    let v = formula(data);
    if v.is_finite() || !data.iter().all(|x| x.is_finite()) {
        return (v, 1.0);
    }
    // Subtracting the first element makes equal elements exactly zero. Near 1e300 a
    // mean that is off by one rounding would overflow again when squared.
    let shifted: Vec<f64> = data.iter().map(|x| x * DOWN - data[0] * DOWN).collect();
    (formula(&shifted), UP)
}

/// The variance that `formula` computes, infinite only if it exceeds f64.
pub fn variance(data: &[f64], formula: impl Fn(&[f64]) -> f64) -> f64 {
    let (v, s) = scaled(data, formula);
    v * s * s
}

/// The square root of the variance that `formula` computes.
pub fn std(data: &[f64], formula: impl Fn(&[f64]) -> f64) -> f64 {
    let (v, s) = scaled(data, formula);
    v.sqrt() * s
}

/// The formula of `t.var()` and `t.std()`: population variance with plain sums. The deviations
/// share the error of the mean, which is large for values near 1e12. Its square is taken out.
pub fn plain(data: &[f64]) -> f64 {
    let n = data.len() as f64;
    let mean = data.iter().sum::<f64>() / n;
    let squares = data.iter().map(|x| (x - mean) * (x - mean)).sum::<f64>() / n;
    let rest = data.iter().map(|x| x - mean).sum::<f64>() / n;
    let v = squares - rest * rest;
    // Below 0 only by rounding. NaN stays.
    if v < 0.0 { 0.0 } else { v }
}
