//! What a value is at run time, and what each builtin returns (MIR types step 2,
//! `docs/program/MIR-TYPES-DESIGN.md`).
//!
//! A kind is a fact about a value that exists: "if this succeeds, the result is an `Int`". An
//! expression that fails has no value, so no kind can be wrong for it.

/// What a value is at run time. `NA`, structs, maps and everything else without a kind of its
/// own are `Unknown`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Kind {
    Int,
    Float,
    Bool,
    Str,
    Tensor,
    Array,
    Unknown,
}

impl Kind {
    pub fn is_numeric(self) -> bool {
        matches!(self, Kind::Int | Kind::Float)
    }

    /// The kind of a value that comes from either of two places.
    pub fn join(self, other: Kind) -> Kind {
        if self == other { self } else { Kind::Unknown }
    }

    /// The kind that the annotation `ty` promises. Nothing enforces an annotation.
    pub fn of_annotation(ty: &str) -> Kind {
        match ty {
            "i64" => Kind::Int,
            "f64" | "f32" => Kind::Float,
            "bool" => Kind::Bool,
            "String" | "str" => Kind::Str,
            _ if ty == "Tensor" || ty.starts_with("Tensor<") => Kind::Tensor,
            _ => Kind::Unknown,
        }
    }
}

/// How the kind of a result follows from the arguments.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Returns {
    /// The same kind for all arguments that are accepted.
    Always(Kind),
    /// A number of the same kind as the only argument: `abs(-1)` is an `Int`.
    SameNumber,
    /// A `Float` for a number, a `Tensor` for a tensor.
    FloatOrTensor,
}

use Kind::{Array, Bool, Float, Int, Str, Tensor};
use Returns::{Always, FloatOrTensor, SameNumber};

/// Builtins whose result has a known kind, sorted by name. Every other builtin is `Unknown`.
/// `tests/test_mir_kinds.rs` calls each one with every combination of sample values. A builtin
/// that can return `NA` must not be here.
pub const BUILTIN_RETURNS: &[(&str, Returns)] = &[
    ("Tensor.arange", Always(Tensor)),
    ("Tensor.diag", Always(Tensor)),
    ("Tensor.eye", Always(Tensor)),
    ("Tensor.from_vec", Always(Tensor)),
    ("Tensor.full", Always(Tensor)),
    ("Tensor.linspace", Always(Tensor)),
    ("Tensor.ones", Always(Tensor)),
    ("Tensor.zeros", Always(Tensor)),
    ("abs", SameNumber),
    ("acos", Always(Float)),
    ("array_len", Always(Int)),
    ("array_push", Always(Array)),
    ("as String", Always(Str)),
    ("as bool", Always(Bool)),
    ("as f64", Always(Float)),
    ("as i64", Always(Int)),
    ("asin", Always(Float)),
    ("atan", Always(Float)),
    ("atan2", Always(Float)),
    ("ceil", SameNumber),
    ("cos", Always(Float)),
    ("cosh", Always(Float)),
    ("dot", Always(Float)),
    ("exp", Always(Float)),
    ("expm1", Always(Float)),
    ("float", Always(Float)),
    ("floor", SameNumber),
    ("for len", Always(Int)),
    ("hypot", Always(Float)),
    ("int", Always(Int)),
    ("isinf", Always(Bool)),
    ("isnan", Always(Bool)),
    ("len", Always(Int)),
    ("log", Always(Float)),
    ("log10", Always(Float)),
    ("log1p", Always(Float)),
    ("log2", Always(Float)),
    ("matmul", Always(Tensor)),
    ("max", Always(Float)),
    ("min", Always(Float)),
    ("norm", Always(Float)),
    ("pow", Always(Float)),
    ("push", Always(Array)),
    ("round", SameNumber),
    ("sign", Always(Float)),
    ("sin", Always(Float)),
    ("sinh", Always(Float)),
    ("sqrt", Always(Float)),
    ("tan", Always(Float)),
    ("tanh", FloatOrTensor),
    ("to_string", Always(Str)),
    ("wrapping_add", Always(Int)),
    ("wrapping_mul", Always(Int)),
    ("wrapping_sub", Always(Int)),
];

/// The kind of `name(args)`, if the call succeeds and `name` is not a user function.
pub fn builtin_result(name: &str, args: &[Kind]) -> Kind {
    let Ok(i) = BUILTIN_RETURNS.binary_search_by(|(n, _)| (*n).cmp(name)) else {
        return Kind::Unknown;
    };
    match (BUILTIN_RETURNS[i].1, args) {
        (Always(k), _) => k,
        (SameNumber, [k @ (Int | Float)]) => *k,
        (FloatOrTensor, [Int | Float]) => Float,
        (FloatOrTensor, [Tensor]) => Tensor,
        _ => Kind::Unknown,
    }
}
