//! Assignment to a part of a value: `m[i][j] = v`, `s.items[0] = v`, `a[0].x = v`.
//!
//! [`assign`] looks at the whole path before it writes, so a failed assignment changes nothing.
//! A level is copied only if another handle to it exists.

use crate::value::Value;
use std::rc::Rc;

/// One step from a value to a part of it.
#[derive(Debug, Clone, Copy)]
pub enum Step<'a> {
    Index(usize),
    Field(&'a str),
}

/// The steps to a part. Up to four need no allocation, because every `a[i] = v` makes one of these.
pub struct Path<'a> {
    few: [Step<'a>; 4],
    len: usize,
    many: Vec<Step<'a>>,
}

impl<'a> Path<'a> {
    pub fn new() -> Self {
        Path { few: [Step::Index(0); 4], len: 0, many: Vec::new() }
    }

    pub fn push(&mut self, step: Step<'a>) {
        if self.len < self.few.len() {
            self.few[self.len] = step;
        } else {
            if self.many.is_empty() {
                self.many.extend(self.few);
            }
            self.many.push(step);
        }
        self.len += 1;
    }

    pub fn steps(&self) -> &[Step<'a>] {
        if self.many.is_empty() { &self.few[..self.len] } else { &self.many }
    }
}

#[derive(Debug)]
pub enum PlaceError {
    OutOfBounds(String),
    Other(String),
}

/// Write `value` to the part of `root` that `path` leads to.
pub fn assign(root: &mut Value, path: &Path, value: Value, is_record: impl Fn(&str) -> bool) -> Result<(), PlaceError> {
    assign_declared(root, path, value, is_record, |_, _, _| None)
}

/// [`assign`] for a program that declares types. `refuse(struct, field, value)` is the error if
/// that field cannot take a whole number; it is asked only about those.
pub fn assign_declared(
    root: &mut Value,
    path: &Path,
    value: Value,
    is_record: impl Fn(&str) -> bool,
    refuse: impl Fn(&str, &str, i64) -> Option<String>,
) -> Result<(), PlaceError> {
    // `a[i] = v`, by far the most common: one step, one look at the length.
    if let ([Step::Index(i)], Value::Array(items)) = (path.steps(), &mut *root) {
        if *i < items.len() {
            Rc::make_mut(items)[*i] = value;
            return Ok(());
        }
    }
    check(root, path.steps(), &value, is_record, refuse)?;
    set(root, path.steps(), value);
    Ok(())
}

fn check(
    root: &Value,
    steps: &[Step],
    new: &Value,
    is_record: impl Fn(&str) -> bool,
    refuse: impl Fn(&str, &str, i64) -> Option<String>,
) -> Result<(), PlaceError> {
    let mut at = root;
    for (k, step) in steps.iter().enumerate() {
        at = match (step, at) {
            (Step::Index(i), Value::Array(items)) => items.get(*i).ok_or_else(|| {
                PlaceError::OutOfBounds(format!("index {i} out of bounds for array of length {}", items.len()))
            })?,
            (Step::Index(_), other) => {
                return Err(PlaceError::Other(format!("cannot index-assign on {}", other.type_name())));
            }
            (Step::Field(field), Value::Struct { name, fields }) => {
                if is_record(name) {
                    return Err(PlaceError::Other(format!(
                        "cannot assign to field `{field}` of record `{name}`: records are immutable"
                    )));
                }
                if let (true, Value::Int(n)) = (k + 1 == steps.len(), new) {
                    if let Some(error) = refuse(name, field, *n) {
                        return Err(PlaceError::Other(error));
                    }
                }
                match fields.get(*field) {
                    Some(value) => value,
                    // Assigning a field that does not exist adds it.
                    None if k + 1 == steps.len() => return Ok(()),
                    None => return Err(PlaceError::Other(format!("no field `{field}` on struct `{name}`"))),
                }
            }
            (Step::Field(_), other) => {
                return Err(PlaceError::Other(format!("cannot assign field on {}", other.type_name())));
            }
        };
    }
    Ok(())
}

/// [`check`] must have accepted `root` and `steps`.
fn set(root: &mut Value, steps: &[Step], value: Value) {
    let Some((step, rest)) = steps.split_first() else {
        *root = value;
        return;
    };
    match (step, root) {
        (Step::Index(i), Value::Array(items)) => set(&mut Rc::make_mut(items)[*i], rest, value),
        (Step::Field(field), Value::Struct { fields, .. }) => match fields.get_mut(*field) {
            Some(part) => set(part, rest, value),
            None => {
                fields.insert(field.to_string(), value);
            }
        },
        _ => unreachable!("`place::check` accepts only arrays and structs"),
    }
}
