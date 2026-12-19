//! The one rule for `max`, `min`, `relu`, `clamp` and what is built on them (`argmax`,
//! running and sliding extrema): NaN in gives NaN out.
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

/// `x` inside `[lo, hi]`, or NaN if any of them is NaN.
#[inline]
pub fn clamp(x: f64, lo: f64, hi: f64) -> f64 {
    min(max(x, lo), hi)
}

/// Whether `x` replaces `best` in a search for the maximum. The first NaN wins, and
/// the first of equal values.
#[inline]
pub fn above(x: f64, best: f64) -> bool {
    x > best || (x.is_nan() && !best.is_nan())
}

/// The same in a search for the minimum.
#[inline]
pub fn below(x: f64, best: f64) -> bool {
    x < best || (x.is_nan() && !best.is_nan())
}

/// `max(x, 0)`. Both zeros give `0.0`. NaN fails the comparison and stays.
#[inline]
pub fn relu(x: f64) -> f64 {
    if x <= 0.0 { 0.0 } else { x }
}
