//! `x as T`, for both executors.
//!
//! `cjc-eval` calls [`cast`]. In MIR a cast is a call of a builtin named `as T`: the space keeps
//! the name apart from every function that a program can define. `cjc-hir` makes these names.

use std::rc::Rc;

use crate::value::Value;

/// What the name of the builtin starts with.
pub const PREFIX: &str = "as ";

/// Convert `value` to the type `target`.
pub fn cast(target: &str, value: &Value) -> Result<Value, String> {
    let (converted, name) = match target {
        "f64" | "float" | "Float" => (
            match value {
                Value::Float(x) => Some(Value::Float(*x)),
                Value::Int(x) => Some(Value::Float(*x as f64)),
                Value::Bool(x) => Some(Value::Float(if *x { 1.0 } else { 0.0 })),
                _ => None,
            },
            "f64",
        ),
        "i64" | "int" | "Int" => (
            match value {
                Value::Int(x) => Some(Value::Int(*x)),
                Value::Float(x) => Some(Value::Int(*x as i64)),
                Value::Bool(x) => Some(Value::Int(*x as i64)),
                _ => None,
            },
            "i64",
        ),
        "bool" | "Bool" => (
            match value {
                Value::Bool(x) => Some(Value::Bool(*x)),
                Value::Int(x) => Some(Value::Bool(*x != 0)),
                Value::Float(x) => Some(Value::Bool(*x != 0.0)),
                _ => None,
            },
            "bool",
        ),
        "String" | "string" => (Some(Value::String(Rc::new(value.to_string()))), "String"),
        other => return Err(format!("unknown cast target type: {other}")),
    };
    converted.ok_or_else(|| format!("cannot cast {} to {name}", value.type_name()))
}
