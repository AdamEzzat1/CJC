//! Equality of two values: the rule behind `==`, `!=` and `assert_eq`.
//!
//! Arrays, tuples, structs and enums are equal if they have the same shape and
//! equal parts. Numbers compare as numbers (`1 == 1.0`, `0.0 == -0.0`), and
//! NaN and NA are equal to nothing, not even to themselves. Parts of different
//! types are not equal.
//!
//! Tensors, maps, functions and the other types cannot be compared: asking
//! whether two of them are equal is an error, also when they are parts of
//! something else. The comparison goes from left to right and stops at the
//! first difference, so a later part is not looked at.

use crate::value::Value;

/// Whether `a` and `b` are equal.
///
/// # Errors
///
/// Both are of one type that cannot be compared, or contain such parts.
pub fn equal(a: &Value, b: &Value) -> Result<bool, String> {
    use Value::*;
    Ok(match (a, b) {
        (Na, _) | (_, Na) => false,
        (Int(x), Int(y)) => x == y,
        (Float(x), Float(y)) => x == y,
        (Int(x), Float(y)) | (Float(y), Int(x)) => *x as f64 == *y,
        (Bool(x), Bool(y)) => x == y,
        (String(x), String(y)) => x == y,
        (F16(x), F16(y)) => x.to_f64() == y.to_f64(),
        (Complex(x), Complex(y)) => x.re == y.re && x.im == y.im,
        (Void, Void) => true,
        (Array(x), Array(y)) | (Tuple(x), Tuple(y)) => parts(x.iter(), y.iter())?,
        (Struct { name: n, fields: x }, Struct { name: m, fields: y }) => {
            n == m && x.keys().eq(y.keys()) && parts(x.values(), y.values())?
        }
        (
            Enum { enum_name: n, variant: v, fields: x },
            Enum { enum_name: m, variant: w, fields: y },
        ) => n == m && v == w && parts(x.iter(), y.iter())?,
        _ if std::mem::discriminant(a) == std::mem::discriminant(b) => {
            return Err(format!("cannot compare two values of type {}", a.type_name()));
        }
        _ => false,
    })
}

fn parts<'a>(
    a: impl ExactSizeIterator<Item = &'a Value>,
    b: impl ExactSizeIterator<Item = &'a Value>,
) -> Result<bool, String> {
    if a.len() != b.len() {
        return Ok(false);
    }
    for (x, y) in a.zip(b) {
        if !equal(x, y)? {
            return Ok(false);
        }
    }
    Ok(true)
}
