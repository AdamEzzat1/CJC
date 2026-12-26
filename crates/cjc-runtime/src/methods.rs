//! Methods of options, results, strings and arrays that both executors share.

use std::rc::Rc;

use crate::value::Value;

fn option(value: Option<&Value>) -> Value {
    Value::Enum {
        enum_name: "Option".into(),
        variant: if value.is_some() { "Some" } else { "None" }.into(),
        fields: value.cloned().into_iter().collect(),
    }
}

/// Call `receiver.method(args)`, or `None` if it is not one of these methods.
///
/// `fail` makes the error of the executor from a message, and `call` calls a function of the
/// program by its name.
pub fn dispatch<E>(
    receiver: &Value,
    method: &str,
    args: &[Value],
    fail: fn(String) -> E,
    call: impl FnOnce(&str, &[Value]) -> Result<Value, E>,
) -> Option<Result<Value, E>> {
    Some(match receiver {
        Value::Enum { enum_name, variant, fields } => {
            return on_enum(enum_name, variant, fields, method, args, fail, call)
        }
        Value::String(s) => match method {
            "to_upper" | "to_uppercase" => Ok(Value::String(Rc::new(s.to_uppercase()))),
            "to_lower" | "to_lowercase" => Ok(Value::String(Rc::new(s.to_lowercase()))),
            "trim" => Ok(Value::String(Rc::new(s.trim().to_string()))),
            "contains" | "starts_with" | "ends_with" | "split" => match args.first() {
                Some(Value::String(x)) => Ok(match method {
                    "contains" => Value::Bool(s.contains(x.as_str())),
                    "starts_with" => Value::Bool(s.starts_with(x.as_str())),
                    "ends_with" => Value::Bool(s.ends_with(x.as_str())),
                    _ => Value::Array(Rc::new(
                        s.split(x.as_str()).map(|part| Value::String(Rc::new(part.to_string()))).collect(),
                    )),
                }),
                // One byte, as a character
                Some(Value::Int(x)) if method == "contains" => Ok(Value::Bool(s.contains((*x as u8) as char))),
                _ => Err(fail(format!("{method} requires a string argument"))),
            },
            _ => return None,
        },
        Value::Array(items) => match method {
            "is_empty" => Ok(Value::Bool(items.is_empty())),
            "first" => Ok(option(items.first())),
            "last" => Ok(option(items.last())),
            _ => return None,
        },
        _ => return None,
    })
}

fn on_enum<E>(
    enum_name: &str,
    variant: &str,
    fields: &[Value],
    method: &str,
    args: &[Value],
    fail: fn(String) -> E,
    call: impl FnOnce(&str, &[Value]) -> Result<Value, E>,
) -> Option<Result<Value, E>> {
    // `Some` and `Ok` hold a value; `None` and `Err` do not. Any other enum has no value to use.
    let holds = match (enum_name, variant) {
        ("Option", "Some") | ("Result", "Ok") => Some(true),
        ("Option", "None") | ("Result", "Err") => Some(false),
        _ => None,
    };
    let inner = || fields.first().cloned().unwrap_or(Value::Void);
    let is = |of: &str, name: &str| (enum_name == of).then(|| Ok(Value::Bool(variant == name)));
    match method {
        "is_some" => return is("Option", "Some"),
        "is_none" => return is("Option", "None"),
        "is_ok" => return is("Result", "Ok"),
        "is_err" => return is("Result", "Err"),
        "unwrap" | "unwrap_or" | "map" | "and_then" => {}
        _ => return None,
    }
    let Some(holds) = holds else {
        return Some(Err(fail(format!("{method} not supported on {enum_name}::{variant}"))));
    };
    Some(match method {
        "unwrap" if holds => Ok(inner()),
        "unwrap" if enum_name == "Option" => Err(fail("called `unwrap` on a `None` value".into())),
        "unwrap" => Err(fail(format!(
            "called `unwrap` on an `Err` value: {}",
            fields.first().map(|v| v.to_string()).unwrap_or_default()
        ))),
        "unwrap_or" if holds => Ok(inner()),
        "unwrap_or" => Ok(args.first().cloned().unwrap_or(Value::Void)),
        // `map` or `and_then`
        _ if !holds => Ok(Value::Enum {
            enum_name: enum_name.into(),
            variant: variant.into(),
            fields: fields.to_vec(),
        }),
        _ => {
            let result = match args.first() {
                Some(Value::Fn(f)) => call(&f.name, &[inner()]),
                Some(Value::Closure { fn_name, env, .. }) => {
                    let mut all = env.clone();
                    all.push(inner());
                    call(fn_name, &all)
                }
                _ => Err(fail(format!("{method}: argument must be a function"))),
            };
            if method == "and_then" {
                return Some(result);
            }
            result.map(|value| Value::Enum {
                enum_name: enum_name.into(),
                variant: variant.into(),
                fields: vec![value],
            })
        }
    })
}
