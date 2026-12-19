//! The one rule for `max`, `min` and `relu`: NaN in gives NaN out.
//!
//! `f64::max` and `f64::min` skip NaN, so a broken value could disappear. On
//! numbers these functions return the same bits as the standard ones.

/// The larger value, or NaN if either is NaN.
#[inline]
pub fn max(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() { f64::NAN } else { a.max(b) }
}

/// The smaller value, or NaN if either is NaN.
#[inline]
pub fn min(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() { f64::NAN } else { a.min(b) }
}

/// `max(x, 0)`. Both zeros give `0.0`. NaN fails the comparison and stays.
#[inline]
pub fn relu(x: f64) -> f64 {
    if x <= 0.0 { 0.0 } else { x }
}
