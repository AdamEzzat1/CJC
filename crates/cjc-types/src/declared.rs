//! A whole number where the program declares `f64`.
//!
//! Without a check it stays a whole number, and `x / 2` divides whole numbers: `7 / 2` is 3. So it
//! is an error in both executors. It is not converted, because beyond 2^53 that can change it.
//!
//! No other declared type is checked when a program runs. The callers look at the value first, so a
//! float costs one comparison.

/// `ty`, if it is a type of floats. At run time there is only one kind of them.
pub fn float_type(ty: &str) -> Option<FloatType> {
    match ty {
        "f64" => Some(FloatType::F64),
        "f32" => Some(FloatType::F32),
        _ => None,
    }
}

/// A type of floats. One byte, because every variable that is found by name holds one.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FloatType {
    F64,
    F32,
}

impl std::fmt::Display for FloatType {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            FloatType::F64 => "f64",
            FloatType::F32 => "f32",
        })
    }
}

/// The error for the whole number `n`. `what` says where it was put; see the functions below.
#[cold]
pub fn not_a_float(n: i64, what: &str) -> String {
    let advice = if (n as f64) as i128 == n as i128 {
        format!("write `{n}.0`, or convert a calculated value with `float(..)`")
    } else {
        "a float cannot hold it exactly; `float(..)` rounds it".to_string()
    };
    format!("{what}, but got the whole number {n}: {advice}")
}

pub fn variable(name: &str, ty: FloatType) -> String {
    format!("`{name}` is declared `{ty}`")
}

pub fn parameter(function: &str, name: &str, ty: FloatType) -> String {
    format!("parameter `{name}` of `{}` is declared `{ty}`", function)
}

pub fn result(function: &str, ty: FloatType) -> String {
    format!("`{}` is declared to return `{ty}`", function)
}

pub fn field(owner: &str, name: &str, ty: FloatType) -> String {
    format!("field `{name}` of `{owner}` is declared `{ty}`")
}
