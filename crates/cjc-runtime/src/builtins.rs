//! Shared builtin function implementations for CJC eval and MIR-exec.
//!
//! These are pure (or nearly pure) dispatchers that return
//! `Result<Value, String>`. Each caller wraps the `String` into its own
//! error type (e.g. `EvalError::Runtime` or `MirExecError::Runtime`).
//!
//! **Contract:** Functions in this module must NOT depend on interpreter
//! state. Anything that needs `&mut self` on an interpreter (print, gc_*,
//! clock, Tensor.randn) stays in each executor.

use cjc_repro::dmath::{DetMath, INT_OVERFLOW};
use std::cell::RefCell;
use std::rc::Rc;

use cjc_regex;
use crate::accumulator::BinnedAccumulatorF64;
use crate::complex::ComplexF64;
use crate::scratchpad::Scratchpad;
use crate::paged_kv::PagedKvCache;
use crate::tensor::Tensor;
use crate::tensor_simd::UnaryOp;
use crate::value::{Bf16, Value};

// ---------------------------------------------------------------------------
// Value conversion helpers
// ---------------------------------------------------------------------------

/// Convert a `Value::Array` of ints into a `Vec<usize>` (shape).
pub fn value_to_shape(val: &Value) -> Result<Vec<usize>, String> {
    match val {
        Value::Array(arr) => {
            let mut shape = Vec::with_capacity(arr.len());
            for v in arr.iter() {
                shape.push(value_to_usize(v)?);
            }
            Ok(shape)
        }
        _ => Err(format!("expected Array for shape, got {}", val.type_name())),
    }
}

/// A Philox key argument: an `Int` produced by `rng_key`, `rng_split` or
/// `rng_fold_in` (any `Int` is a valid key).
fn philox_key_arg(op: &str, val: &Value) -> Result<cjc_repro::philox::Key, String> {
    match val {
        Value::Int(i) => Ok(cjc_repro::philox::Key::from_i64(*i)),
        v => Err(format!("{op}: key must be Int (from rng_key), got {}", v.type_name())),
    }
}

/// Convert a `Value::Int` to `usize`, rejecting negatives.
pub fn value_to_usize(val: &Value) -> Result<usize, String> {
    match val {
        Value::Int(i) => {
            if *i < 0 {
                Err(format!("expected non-negative integer, got {i}"))
            } else {
                Ok(*i as usize)
            }
        }
        _ => Err(format!("expected Int, got {}", val.type_name())),
    }
}

/// Convert a `Value::Array` of floats/ints to `Vec<f64>`.
pub fn value_to_f64_vec(val: &Value) -> Result<Vec<f64>, String> {
    match val {
        Value::Array(arr) => {
            let mut data = Vec::with_capacity(arr.len());
            for v in arr.iter() {
                match v {
                    Value::Float(f) => data.push(*f),
                    Value::Int(i) => data.push(*i as f64),
                    // NA values are silently skipped in aggregations (na_rm=true default)
                    Value::Na => {}
                    _ => {
                        return Err(format!(
                            "expected numeric values in array, got {}",
                            v.type_name()
                        ));
                    }
                }
            }
            Ok(data)
        }
        _ => Err(format!("expected Array, got {}", val.type_name())),
    }
}

/// Convert a `Value::Array` of complex tuples (re, im) to `Vec<(f64, f64)>`.
pub fn value_to_complex_vec(val: &Value) -> Result<Vec<(f64, f64)>, String> {
    match val {
        Value::Array(arr) => {
            let mut data = Vec::with_capacity(arr.len());
            for v in arr.iter() {
                match v {
                    Value::Tuple(t) if t.len() == 2 => {
                        let re = match &t[0] { Value::Float(f) => *f, Value::Int(i) => *i as f64, _ => return Err("complex tuple element must be numeric".into()) };
                        let im = match &t[1] { Value::Float(f) => *f, Value::Int(i) => *i as f64, _ => return Err("complex tuple element must be numeric".into()) };
                        data.push((re, im));
                    }
                    _ => return Err("expected array of (re, im) tuples".into()),
                }
            }
            Ok(data)
        }
        _ => Err(format!("expected Array of complex tuples, got {}", val.type_name())),
    }
}

/// Convert a `Value::Array` of ints to `Vec<usize>`.
pub fn value_to_usize_vec(val: &Value) -> Result<Vec<usize>, String> {
    match val {
        Value::Array(arr) => {
            let mut indices = Vec::with_capacity(arr.len());
            for v in arr.iter() {
                indices.push(value_to_usize(v)?);
            }
            Ok(indices)
        }
        _ => Err(format!("expected Array for indices, got {}", val.type_name())),
    }
}

/// Extract a `&Tensor` from a `Value::Tensor`.
pub fn value_to_tensor(val: &Value) -> Result<&Tensor, String> {
    match val {
        Value::Tensor(t) => Ok(t),
        _ => Err(format!("expected Tensor, got {}", val.type_name())),
    }
}

/// Convert a `Value::Float` or `Value::Int` to `f64`.
pub fn value_to_f64(val: &Value) -> Result<f64, String> {
    match val {
        Value::Float(v) => Ok(*v),
        Value::Int(v) => Ok(*v as f64),
        _ => Err(format!("expected Float or Int, got {}", val.type_name())),
    }
}

/// Extract bytes from a `ByteSlice`, `Bytes`, or `String` value.
pub fn value_to_bytes(val: &Value) -> Result<Vec<u8>, String> {
    match val {
        Value::ByteSlice(b) => Ok(b.as_ref().clone()),
        Value::Bytes(b) => Ok(b.borrow().clone()),
        Value::String(s) => Ok(s.as_bytes().to_vec()),
        _ => Err(format!("expected ByteSlice or Bytes, got {}", val.type_name())),
    }
}

/// The sum of an array or a tensor.
///
/// Only Ints give an Int, and an error if the total does not fit in one; a partial sum may be too
/// large, so the order does not matter here either. An empty array gives `0`.
/// Otherwise the sum is exact until it is rounded once, as in [`Tensor::sum`], and does
/// not depend on the order. NA values are skipped, as in `mean`.
fn sum(value: &Value) -> Result<Value, String> {
    let items = match value {
        Value::Tensor(t) => return Ok(Value::Float(t.sum())),
        Value::Array(items) => items,
        _ => return Err(format!("expected Array or Tensor, got {}", value.type_name())),
    };
    if items.iter().all(|v| matches!(v, Value::Int(_) | Value::Na)) {
        // An `i128` holds the sum of 2^64 Ints.
        let total: i128 = items.iter().map(|v| if let Value::Int(i) = v { i128::from(*i) } else { 0 }).sum();
        return i64::try_from(total).map(Value::Int).map_err(|_| INT_OVERFLOW.into());
    }
    Ok(Value::Float(crate::accumulator::binned_sum_f64(&value_to_f64_vec(value)?)))
}

// ---------------------------------------------------------------------------
// Deterministic categorical sampling (needs external RNG)
// ---------------------------------------------------------------------------

/// Sample an index from a 1-D probability tensor using the given uniform
/// random value `u` in [0, 1). Returns the selected index (0-based).
/// This is a general-purpose RL primitive, not domain-specific.
pub fn categorical_sample_with_u(probs: &Tensor, u: f64) -> Result<i64, String> {
    if probs.ndim() == 0 {
        return Err("categorical_sample requires at least a 1-D tensor".into());
    }
    let data = probs.to_vec();
    if data.is_empty() {
        return Err("categorical_sample: empty probability tensor".into());
    }
    let mut cumsum = 0.0;
    for (i, &p) in data.iter().enumerate() {
        cumsum += p;
        if u < cumsum {
            return Ok(i as i64);
        }
    }
    // Numerical safety: return last valid index
    Ok((data.len() - 1) as i64)
}

// ---------------------------------------------------------------------------
// Owned-argument dispatch (move-on-last-use, ADR-0048)
// ---------------------------------------------------------------------------

/// Builtins that have an ownership-taking fast path in
/// [`dispatch_builtin_owned`].
///
/// Both executors consult this list to decide whether
/// `x = f(..., x, ...)` may move `x` out of its binding before the call
/// (ADR-0048). Every name here must satisfy two properties:
///
/// 1. It is dispatched by the shared stateless table (no executor-stateful
///    arm intercepts it, and it never calls back into user code), so no
///    user code can run while the binding holds a placeholder.
/// 2. Its `dispatch_builtin_owned` arm leaves `args` untouched whenever it
///    returns `Err`, so the executor can restore the binding on failure.
pub const OWNED_ARG_BUILTINS: &[&str] = &["array_push", "array_pop", "array_reverse", "push"];

/// Whether `name` has an ownership-taking fast path. See [`OWNED_ARG_BUILTINS`].
pub fn is_owned_arg_builtin(name: &str) -> bool {
    OWNED_ARG_BUILTINS.contains(&name)
}

/// Whether `a` and `b` are handles on the same array allocation.
///
/// While both exist, copy-on-write forbids writing that allocation, so `true`
/// also means neither has changed since one was cloned from the other.
pub fn is_same_array(a: &Value, b: &Value) -> bool {
    matches!((a, b), (Value::Array(a), Value::Array(b)) if Rc::ptr_eq(a, b))
}

/// Dispatch a stateless builtin that may take ownership of its arguments.
///
/// Same results and error messages as [`dispatch_builtin`], but the COW
/// builtins in [`OWNED_ARG_BUILTINS`] move their array argument out of
/// `args` (leaving `Value::Void`) instead of cloning the `Rc`. When the
/// executor moved the caller's binding into `args` (ADR-0048), the
/// refcount is 1 and `Rc::make_mut` mutates in place: O(1) amortized for
/// `array_push`/`array_pop`, no allocation for `array_reverse`. When
/// the value is still shared, `Rc::make_mut` copies, exactly as before,
/// so aliasing semantics are unchanged.
///
/// **Contract:** when this returns `Err`, `args` is unmodified; every arm
/// validates before it takes. Names outside [`OWNED_ARG_BUILTINS`] are
/// forwarded to [`dispatch_builtin`] and never modify `args`.
pub fn dispatch_builtin_owned(name: &str, args: &mut [Value]) -> Result<Option<Value>, String> {
    match name {
        "array_push" => {
            check_array_push(args)?;
            let arr = take_array(&mut args[0]);
            let val = std::mem::replace(&mut args[1], Value::Void);
            Ok(Some(array_push_rc(arr, val)))
        }
        "push" => {
            check_push(args)?;
            let arr = take_array(&mut args[0]);
            let val = std::mem::replace(&mut args[1], Value::Void);
            Ok(Some(array_push_rc(arr, val)))
        }
        "array_pop" => {
            check_array_pop(args)?;
            Ok(Some(array_pop_rc(take_array(&mut args[0]))))
        }
        "array_reverse" => {
            check_array_reverse(args)?;
            Ok(Some(array_reverse_rc(take_array(&mut args[0]))))
        }
        _ => dispatch_builtin(name, args),
    }
}

/// Move a validated `Value::Array` out of `slot`, leaving `Value::Void`.
fn take_array(slot: &mut Value) -> Rc<Vec<Value>> {
    match std::mem::replace(slot, Value::Void) {
        Value::Array(a) => a,
        _ => unreachable!("take_array: caller validated the argument as Array"),
    }
}

fn check_array_push(args: &[Value]) -> Result<&Rc<Vec<Value>>, String> {
    if args.len() != 2 { return Err("array_push requires 2 args: array, value".into()); }
    match &args[0] { Value::Array(a) => Ok(a), _ => Err("array_push: first arg must be Array".into()) }
}

// `push` is `array_push` with other error messages.
fn check_push(args: &[Value]) -> Result<&Rc<Vec<Value>>, String> {
    if args.len() != 2 { return Err("push requires 2 arguments: array and value".into()); }
    match &args[0] { Value::Array(a) => Ok(a), _ => Err("push requires an Array as first argument".into()) }
}

fn check_array_pop(args: &[Value]) -> Result<&Rc<Vec<Value>>, String> {
    if args.len() != 1 { return Err("array_pop requires 1 arg: array".into()); }
    let arr = match &args[0] { Value::Array(a) => a, _ => return Err("array_pop: expected Array".into()) };
    if arr.is_empty() { return Err("array_pop: empty array".into()); }
    Ok(arr)
}

fn check_array_reverse(args: &[Value]) -> Result<&Rc<Vec<Value>>, String> {
    if args.len() != 1 { return Err("array_reverse requires 1 arg: array".into()); }
    match &args[0] { Value::Array(a) => Ok(a), _ => Err("array_reverse: expected Array".into()) }
}

// `Rc::make_mut` mutates in place iff `arr` is the only reference;
// otherwise it clones the Vec first (copy-on-write).
fn array_push_rc(mut arr: Rc<Vec<Value>>, val: Value) -> Value {
    Rc::make_mut(&mut arr).push(val);
    Value::Array(arr)
}

fn array_pop_rc(mut arr: Rc<Vec<Value>>) -> Value {
    let last = Rc::make_mut(&mut arr).pop().expect("array_pop: caller checked non-empty");
    Value::Tuple(Rc::new(vec![last, Value::Array(arr)]))
}

fn array_reverse_rc(mut arr: Rc<Vec<Value>>) -> Value {
    Rc::make_mut(&mut arr).reverse();
    Value::Array(arr)
}

#[cfg(test)]
mod owned_dispatch_tests {
    use super::*;

    fn ints(v: &[i64]) -> Rc<Vec<Value>> {
        Rc::new(v.iter().map(|&i| Value::Int(i)).collect())
    }

    fn as_array(v: &Value) -> &Rc<Vec<Value>> {
        match v {
            Value::Array(a) => a,
            other => panic!("expected Array, got {}", other.type_name()),
        }
    }

    #[test]
    fn unique_array_is_mutated_in_place() {
        let arr = ints(&[1, 2, 3]);
        let ptr = Rc::as_ptr(&arr);
        let mut args = vec![Value::Array(arr)];
        let out = dispatch_builtin_owned("array_reverse", &mut args).unwrap().unwrap();
        assert_eq!(Rc::as_ptr(as_array(&out)), ptr, "unique Rc must not be copied");
        assert!(matches!(args[0], Value::Void), "argument was moved out");
        assert_eq!(format!("{out}"), "[3, 2, 1]");
    }

    #[test]
    fn unique_push_reuses_the_allocation() {
        let mut v = Vec::with_capacity(8);
        v.extend([Value::Int(1)]);
        let arr = Rc::new(v);
        let ptr = Rc::as_ptr(&arr);
        let mut args = vec![Value::Array(arr), Value::Int(2)];
        let out = dispatch_builtin_owned("array_push", &mut args).unwrap().unwrap();
        assert_eq!(Rc::as_ptr(as_array(&out)), ptr);
        assert_eq!(format!("{out}"), "[1, 2]");
    }

    #[test]
    fn shared_array_is_copied_and_alias_unchanged() {
        let arr = ints(&[1, 2]);
        let alias = Rc::clone(&arr);
        let mut args = vec![Value::Array(arr), Value::Int(3)];
        let out = dispatch_builtin_owned("array_push", &mut args).unwrap().unwrap();
        assert_ne!(Rc::as_ptr(as_array(&out)), Rc::as_ptr(&alias));
        assert_eq!(alias.len(), 2);
        assert_eq!(format!("{out}"), "[1, 2, 3]");
    }

    #[test]
    fn borrowed_path_always_copies() {
        let arr = ints(&[1, 2]);
        let args = vec![Value::Array(Rc::clone(&arr))];
        let out = dispatch_builtin("array_reverse", &args).unwrap().unwrap();
        assert_ne!(Rc::as_ptr(as_array(&out)), Rc::as_ptr(&arr));
        assert_eq!(format!("{}", args[0]), "[1, 2]");
    }

    #[test]
    fn err_leaves_args_untouched() {
        let cases: Vec<(&str, Vec<Value>)> = vec![
            ("array_push", vec![Value::Array(ints(&[1]))]),
            ("array_push", vec![Value::Int(1), Value::Int(2)]),
            ("push", vec![Value::Array(ints(&[1]))]),
            ("push", vec![Value::Int(1), Value::Int(2)]),
            ("array_pop", vec![Value::Array(ints(&[]))]),
            ("array_pop", vec![Value::Array(ints(&[1])), Value::Int(0)]),
            ("array_reverse", vec![Value::Float(1.0)]),
        ];
        for (name, mut args) in cases {
            let before: Vec<String> = args.iter().map(|v| format!("{v}")).collect();
            let owned = dispatch_builtin_owned(name, &mut args).unwrap_err();
            let borrowed = dispatch_builtin(name, &args).unwrap_err();
            let after: Vec<String> = args.iter().map(|v| format!("{v}")).collect();
            assert_eq!(before, after, "{name}: args modified on Err");
            assert_eq!(owned, borrowed, "{name}: error messages diverge");
        }
    }

    #[test]
    fn owned_and_borrowed_results_agree() {
        for name in OWNED_ARG_BUILTINS {
            let mut owned_args = vec![Value::Array(ints(&[4, 5, 6]))];
            if matches!(*name, "array_push" | "push") {
                owned_args.push(Value::Int(7));
            }
            let borrowed_args = owned_args.clone();
            let a = dispatch_builtin_owned(name, &mut owned_args).unwrap().unwrap();
            let b = dispatch_builtin(name, &borrowed_args).unwrap().unwrap();
            assert_eq!(format!("{a}"), format!("{b}"), "{name}");
        }
    }

    #[test]
    fn non_owned_names_forward_without_touching_args() {
        let mut args = vec![Value::Array(ints(&[1, 2, 3]))];
        let out = dispatch_builtin_owned("array_len", &mut args).unwrap().unwrap();
        assert_eq!(format!("{out}"), "3");
        assert!(matches!(args[0], Value::Array(_)));
        assert_eq!(dispatch_builtin_owned("no_such_builtin", &mut args).unwrap().map(|_| ()), None);
    }
}

// ---------------------------------------------------------------------------
// Stateless builtin functions
// ---------------------------------------------------------------------------

/// Compile the pattern that the builtin `caller` got. The error names the builtin.
pub fn compile_regex(caller: &str, pattern: &str, flags: &str) -> Result<cjc_regex::Regex, String> {
    cjc_regex::Regex::new(pattern, flags).map_err(|e| format!("{caller}: {e}"))
}

/// How often `for x in value` runs; both executors ask this. Arrays and tensors with one dimension
/// can be looped over.
pub fn for_len(value: &Value) -> Result<usize, String> {
    let got = match value {
        Value::Array(arr) => return Ok(arr.len()),
        Value::Tensor(t) if t.ndim() == 1 => return Ok(t.len()),
        Value::Tensor(t) => format!("a Tensor with {} dimensions", t.ndim()),
        other => other.type_name().to_string(),
    };
    Err(format!("for-in expression must be an Array or a Tensor with one dimension, got {got}"))
}

/// Dispatch a stateless builtin function by name.
/// Returns `Ok(Some(value))` if handled, `Ok(None)` if not a known builtin.
pub fn dispatch_builtin(name: &str, args: &[Value]) -> Result<Option<Value>, String> {
    match name {
        "Complex" => {
            let re = match args.get(0) {
                Some(Value::Float(v)) => *v,
                Some(Value::Int(v)) => *v as f64,
                _ => return Err("Complex() requires numeric re argument".into()),
            };
            let im = match args.get(1) {
                Some(Value::Float(v)) => *v,
                Some(Value::Int(v)) => *v as f64,
                None => 0.0,
                _ => return Err("Complex() requires numeric im argument".into()),
            };
            Ok(Some(Value::Complex(ComplexF64::new(re, im))))
        }
        // f16 conversion builtins
        "f16_to_f64" => match &args[0] {
            Value::F16(v) => Ok(Some(Value::Float(v.to_f64()))),
            _ => Err("f16_to_f64 expects f16".into()),
        },
        "f64_to_f16" => match &args[0] {
            Value::Float(v) => Ok(Some(Value::F16(crate::f16::F16::from_f64(*v)))),
            Value::Int(v) => Ok(Some(Value::F16(crate::f16::F16::from_f64(*v as f64)))),
            _ => Err("f64_to_f16 expects f64".into()),
        },
        "f16_to_f32" => match &args[0] {
            Value::F16(v) => Ok(Some(Value::Float(v.to_f32() as f64))),
            _ => Err("f16_to_f32 expects f16".into()),
        },
        "f32_to_f16" => match &args[0] {
            Value::Float(v) => Ok(Some(Value::F16(crate::f16::F16::from_f32(*v as f32)))),
            _ => Err("f32_to_f16 expects f32".into()),
        },
        // bf16 conversion builtins
        "bf16_to_f32" => match &args[0] {
            Value::Bf16(v) => Ok(Some(Value::Float(v.to_f32() as f64))),
            _ => Err("bf16_to_f32 expects bf16".into()),
        },
        "f32_to_bf16" => match &args[0] {
            Value::Float(v) => Ok(Some(Value::Bf16(Bf16::from_f32(*v as f32)))),
            _ => Err("f32_to_bf16 expects f32".into()),
        },
        // Tensor constructors (stateless ones)
        "Tensor.zeros" => {
            let shape = value_to_shape(&args[0])?;
            Ok(Some(Value::Tensor(Tensor::zeros(&shape))))
        }
        "Tensor.ones" => {
            let shape = value_to_shape(&args[0])?;
            Ok(Some(Value::Tensor(Tensor::ones(&shape))))
        }
        "Tensor.from_vec" => {
            if args.len() != 2 {
                return Err("Tensor.from_vec requires 2 arguments: data and shape".into());
            }
            let data = value_to_f64_vec(&args[0])?;
            let shape = value_to_shape(&args[1])?;
            let t = Tensor::from_vec(data, &shape).map_err(|e| format!("{e}"))?;
            Ok(Some(Value::Tensor(t)))
        }
        "matmul" => {
            if args.len() != 2 {
                return Err("matmul requires 2 Tensor arguments".into());
            }
            let a = value_to_tensor(&args[0])?;
            let b = value_to_tensor(&args[1])?;
            Ok(Some(Value::Tensor(a.matmul(b).map_err(|e| format!("{e}"))?)))
        }
        "attention" => {
            if args.len() != 3 {
                return Err("attention requires 3 Tensor arguments: queries, keys, values".into());
            }
            let q = value_to_tensor(&args[0])?;
            let k = value_to_tensor(&args[1])?;
            let v = value_to_tensor(&args[2])?;
            Ok(Some(Value::Tensor(
                Tensor::scaled_dot_product_attention(q, k, v).map_err(|e| format!("{e}"))?,
            )))
        }
        "Buffer.alloc" => {
            if args.is_empty() {
                return Err("Buffer.alloc requires a length argument".into());
            }
            let len = value_to_usize(&args[0])?;
            Ok(Some(Value::Tensor(Tensor::zeros(&[len]))))
        }
        "Tensor.from_bytes" => {
            if args.len() < 2 || args.len() > 3 {
                return Err(
                    "Tensor.from_bytes requires 2-3 arguments: bytes, shape, [dtype='f64']".into(),
                );
            }
            let bytes = match &args[0] {
                Value::ByteSlice(b) => b.clone(),
                Value::Bytes(b) => Rc::new(b.borrow().clone()),
                _ => {
                    return Err(
                        "Tensor.from_bytes: first argument must be ByteSlice or Bytes".into(),
                    )
                }
            };
            let shape = value_to_shape(&args[1])?;
            let dtype = if args.len() == 3 {
                match &args[2] {
                    Value::String(s) => s.as_str().to_string(),
                    _ => return Err("Tensor.from_bytes: dtype must be a string".into()),
                }
            } else {
                "f64".to_string()
            };
            Ok(Some(Value::Tensor(
                Tensor::from_bytes(&bytes, &shape, &dtype).map_err(|e| format!("{e}"))?,
            )))
        }
        "Scratchpad.new" => {
            if args.len() != 2 {
                return Err("Scratchpad.new requires 2 arguments: max_seq_len, dim".into());
            }
            let max_seq_len = value_to_usize(&args[0])?;
            let dim = value_to_usize(&args[1])?;
            Ok(Some(Value::Scratchpad(Rc::new(RefCell::new(
                Scratchpad::new(max_seq_len, dim),
            )))))
        }
        "PagedKvCache.new" => {
            if args.len() != 2 {
                return Err("PagedKvCache.new requires 2 arguments: max_tokens, dim".into());
            }
            let max_tokens = value_to_usize(&args[0])?;
            let dim = value_to_usize(&args[1])?;
            Ok(Some(Value::PagedKvCache(Rc::new(RefCell::new(
                PagedKvCache::new(max_tokens, dim),
            )))))
        }
        "AlignedByteSlice.from_bytes" => {
            if args.len() != 1 {
                return Err("AlignedByteSlice.from_bytes requires 1 argument: bytes".into());
            }
            let bytes = match &args[0] {
                Value::ByteSlice(b) => b.clone(),
                Value::Bytes(b) => Rc::new(b.borrow().clone()),
                _ => {
                    return Err(
                        "AlignedByteSlice.from_bytes: argument must be ByteSlice or Bytes".into(),
                    )
                }
            };
            Ok(Some(Value::AlignedBytes(
                crate::aligned_pool::AlignedByteSlice::from_bytes(bytes),
            )))
        }
        name if name.starts_with(crate::cast::PREFIX) => match args {
            [value] => crate::cast::cast(&name[crate::cast::PREFIX.len()..], value).map(Some),
            _ => Err(format!("`{name}` requires exactly 1 argument")),
        },
        "to_string" => {
            if args.len() != 1 {
                return Err("to_string requires exactly 1 argument".into());
            }
            Ok(Some(Value::String(Rc::new(format!("{}", args[0])))))
        }

        // ── String manipulation builtins ────────────────────────────────
        "str_upper" => {
            if args.len() != 1 { return Err("str_upper requires 1 argument".into()); }
            match &args[0] {
                Value::String(s) => Ok(Some(Value::String(Rc::new(s.to_uppercase())))),
                _ => Err("str_upper: argument must be a string".into()),
            }
        }
        "str_lower" => {
            if args.len() != 1 { return Err("str_lower requires 1 argument".into()); }
            match &args[0] {
                Value::String(s) => Ok(Some(Value::String(Rc::new(s.to_lowercase())))),
                _ => Err("str_lower: argument must be a string".into()),
            }
        }
        "str_trim" => {
            if args.len() != 1 { return Err("str_trim requires 1 argument".into()); }
            match &args[0] {
                Value::String(s) => Ok(Some(Value::String(Rc::new(s.trim().to_string())))),
                _ => Err("str_trim: argument must be a string".into()),
            }
        }
        "str_contains" => {
            if args.len() != 2 { return Err("str_contains requires 2 arguments".into()); }
            match (&args[0], &args[1]) {
                (Value::String(haystack), Value::String(needle)) => {
                    Ok(Some(Value::Bool(haystack.contains(needle.as_str()))))
                }
                _ => Err("str_contains: both arguments must be strings".into()),
            }
        }
        "str_replace" => {
            if args.len() != 3 { return Err("str_replace requires 3 arguments (str, from, to)".into()); }
            match (&args[0], &args[1], &args[2]) {
                (Value::String(s), Value::String(from), Value::String(to)) => {
                    // Replace first occurrence only (matches tidy/stringr semantics).
                    // Use str_replace_all for global replacement.
                    Ok(Some(Value::String(Rc::new(s.replacen(from.as_str(), to.as_str(), 1)))))
                }
                _ => Err("str_replace: all arguments must be strings".into()),
            }
        }
        "str_split" => {
            if args.len() != 2 { return Err("str_split requires 2 arguments (str, delimiter)".into()); }
            match (&args[0], &args[1]) {
                (Value::String(s), Value::String(delim)) => {
                    let parts: Vec<Value> = s.split(delim.as_str())
                        .map(|p| Value::String(Rc::new(p.to_string())))
                        .collect();
                    Ok(Some(Value::Array(Rc::new(parts))))
                }
                _ => Err("str_split: both arguments must be strings".into()),
            }
        }
        "str_join" => {
            if args.len() != 2 { return Err("str_join requires 2 arguments (array, delimiter)".into()); }
            match (&args[0], &args[1]) {
                (Value::Array(arr), Value::String(delim)) => {
                    let parts: Vec<String> = arr.iter()
                        .map(|v| format!("{}", v))
                        .collect();
                    Ok(Some(Value::String(Rc::new(parts.join(delim.as_str())))))
                }
                _ => Err("str_join: first arg must be array, second must be string".into()),
            }
        }
        "str_starts_with" => {
            if args.len() != 2 { return Err("str_starts_with requires 2 arguments".into()); }
            match (&args[0], &args[1]) {
                (Value::String(s), Value::String(prefix)) => {
                    Ok(Some(Value::Bool(s.starts_with(prefix.as_str()))))
                }
                _ => Err("str_starts_with: both arguments must be strings".into()),
            }
        }
        "str_ends_with" => {
            if args.len() != 2 { return Err("str_ends_with requires 2 arguments".into()); }
            match (&args[0], &args[1]) {
                (Value::String(s), Value::String(suffix)) => {
                    Ok(Some(Value::Bool(s.ends_with(suffix.as_str()))))
                }
                _ => Err("str_ends_with: both arguments must be strings".into()),
            }
        }
        // ── Regex composition helpers ───────────────────────────────────────
        // These operate purely on pattern strings; the composed string is then
        // passed to the normal cjc_regex engine by the caller.
        "regex_or" => {
            // regex_or(p1, p2, ...) → "(?:p1)|(?:p2)|..."
            // Combines two or more patterns with alternation.
            if args.is_empty() { return Err("regex_or requires at least 1 argument".into()); }
            let mut parts = Vec::with_capacity(args.len());
            for (i, arg) in args.iter().enumerate() {
                match arg {
                    Value::String(s) => parts.push(format!("(?:{})", s)),
                    _ => return Err(format!("regex_or: argument {} must be a string pattern", i)),
                }
            }
            Ok(Some(Value::String(Rc::new(parts.join("|")))))
        }
        "regex_seq" => {
            // regex_seq(p1, p2, ...) → "(?:p1)(?:p2)..."
            // Concatenates patterns in sequence.
            if args.is_empty() { return Err("regex_seq requires at least 1 argument".into()); }
            let mut result = String::new();
            for (i, arg) in args.iter().enumerate() {
                match arg {
                    Value::String(s) => result.push_str(&format!("(?:{})", s)),
                    _ => return Err(format!("regex_seq: argument {} must be a string pattern", i)),
                }
            }
            Ok(Some(Value::String(Rc::new(result))))
        }
        "regex_explain" => {
            // regex_explain(pattern, flags?) → human-readable NFA description string
            if args.is_empty() || args.len() > 2 {
                return Err("regex_explain requires 1 or 2 arguments (pattern, flags?)".into());
            }
            let pattern = match &args[0] {
                Value::String(s) => s.as_str(),
                _ => return Err("regex_explain: first argument must be a string".into()),
            };
            let flags = if args.len() == 2 {
                match &args[1] {
                    Value::String(s) => s.as_str().to_string(),
                    _ => return Err("regex_explain: second argument must be a string".into()),
                }
            } else {
                String::new()
            };
            match cjc_regex::regex_explain(pattern, &flags) {
                Ok(desc) => Ok(Some(Value::String(Rc::new(desc)))),
                Err(e) => Err(format!("regex_explain: {}", e)),
            }
        }
        // ── Regex capture builtins ────────────────────────────────────────
        "regex_captures" => {
            // regex_captures(pattern, flags, text) -> Array of strings
            // Index 0 = full match, 1..n = capture groups. Unmatched -> "". No match -> [].
            if args.len() != 3 {
                return Err("regex_captures requires 3 arguments (pattern, flags, text)".into());
            }
            let pattern = match &args[0] {
                Value::String(s) => s.as_str().to_string(),
                _ => return Err("regex_captures: first argument must be a string".into()),
            };
            let flags = match &args[1] {
                Value::String(s) => s.as_str().to_string(),
                _ => return Err("regex_captures: second argument must be a string".into()),
            };
            let text = match &args[2] {
                Value::String(s) => s.as_str().to_string(),
                _ => return Err("regex_captures: third argument must be a string".into()),
            };
            match compile_regex(name, &pattern, &flags)?.find_captures(text.as_bytes()) {
                Some(cr) => {
                    let mut result = Vec::with_capacity(cr.groups.len());
                    for group in &cr.groups {
                        match group {
                            Some(cap) => {
                                let s = cap.extract_str(text.as_bytes())
                                    .unwrap_or("")
                                    .to_string();
                                result.push(Value::String(Rc::new(s)));
                            }
                            None => result.push(Value::String(Rc::new(String::new()))),
                        }
                    }
                    Ok(Some(Value::Array(Rc::new(result))))
                }
                None => Ok(Some(Value::Array(Rc::new(Vec::new())))),
            }
        }
        "regex_named_capture" => {
            // regex_named_capture(pattern, flags, text, name) -> String
            // Returns matched text for named group, or "" if no match.
            if args.len() != 4 {
                return Err("regex_named_capture requires 4 arguments (pattern, flags, text, name)".into());
            }
            let pattern = match &args[0] {
                Value::String(s) => s.as_str().to_string(),
                _ => return Err("regex_named_capture: first argument must be a string".into()),
            };
            let flags = match &args[1] {
                Value::String(s) => s.as_str().to_string(),
                _ => return Err("regex_named_capture: second argument must be a string".into()),
            };
            let text = match &args[2] {
                Value::String(s) => s.as_str().to_string(),
                _ => return Err("regex_named_capture: third argument must be a string".into()),
            };
            let name = match &args[3] {
                Value::String(s) => s.as_str().to_string(),
                _ => return Err("regex_named_capture: fourth argument must be a string".into()),
            };
            match compile_regex("regex_named_capture", &pattern, &flags)?.find_captures(text.as_bytes()) {
                Some(cr) => {
                    match cr.get_named(&name) {
                        Some(cap) => {
                            let s = cap.extract_str(text.as_bytes())
                                .unwrap_or("")
                                .to_string();
                            Ok(Some(Value::String(Rc::new(s))))
                        }
                        None => Ok(Some(Value::String(Rc::new(String::new())))),
                    }
                }
                None => Ok(Some(Value::String(Rc::new(String::new())))),
            }
        }
        "regex_capture_count" => {
            // regex_capture_count(pattern, flags) -> i64
            // Returns number of capture groups (0 if none).
            if args.len() != 2 {
                return Err("regex_capture_count requires 2 arguments (pattern, flags)".into());
            }
            let pattern = match &args[0] {
                Value::String(s) => s.as_str().to_string(),
                _ => return Err("regex_capture_count: first argument must be a string".into()),
            };
            let flags = match &args[1] {
                Value::String(s) => s.as_str().to_string(),
                _ => return Err("regex_capture_count: second argument must be a string".into()),
            };
            let count = compile_regex(name, &pattern, &flags)?.capture_count() as i64;
            Ok(Some(Value::Int(count)))
        }
        // ── End regex composition helpers ───────────────────────────────────
        "str_repeat" => {
            if args.len() != 2 { return Err("str_repeat requires 2 arguments (str, count)".into()); }
            match (&args[0], &args[1]) {
                (Value::String(s), Value::Int(n)) => {
                    if *n < 0 { return Err("str_repeat: count must be non-negative".into()); }
                    Ok(Some(Value::String(Rc::new(s.repeat(*n as usize)))))
                }
                _ => Err("str_repeat: first arg must be string, second must be integer".into()),
            }
        }
        "str_chars" => {
            if args.len() != 1 { return Err("str_chars requires 1 argument".into()); }
            match &args[0] {
                Value::String(s) => {
                    let chars: Vec<Value> = s.chars()
                        .map(|c| Value::String(Rc::new(c.to_string())))
                        .collect();
                    Ok(Some(Value::Array(Rc::new(chars))))
                }
                _ => Err("str_chars: argument must be a string".into()),
            }
        }
        "str_substr" => {
            if args.len() != 3 { return Err("str_substr requires 3 arguments (str, start, len)".into()); }
            match (&args[0], &args[1], &args[2]) {
                (Value::String(s), Value::Int(start), Value::Int(len)) => {
                    let start = (*start).max(0) as usize;
                    let len = (*len).max(0) as usize;
                    let result: String = s.chars().skip(start).take(len).collect();
                    Ok(Some(Value::String(Rc::new(result))))
                }
                _ => Err("str_substr: (str, int, int) expected".into()),
            }
        }

        "len" => {
            if args.len() != 1 {
                return Err("len requires exactly 1 argument".into());
            }
            match &args[0] {
                Value::Array(arr) => Ok(Some(Value::Int(arr.len() as i64))),
                Value::String(s) => Ok(Some(Value::Int(s.len() as i64))),
                Value::Tensor(t) => Ok(Some(Value::Int(t.len() as i64))),
                Value::Tuple(t) => Ok(Some(Value::Int(t.len() as i64))),
                other => Err(format!("len not supported for {}", other.type_name())),
            }
        }
        // How often `for x in value` runs. `cjc-hir` makes this call; the space keeps the name apart
        // from every function that a program can define.
        "for len" => match args {
            [value] => for_len(value).map(|n| Some(Value::Int(n as i64))),
            _ => Err("`for len` requires exactly 1 argument".into()),
        },
        "push" => {
            let arr = check_push(args)?;
            Ok(Some(array_push_rc(Rc::clone(arr), args[1].clone())))
        }
        "sort" => {
            if args.len() != 1 {
                return Err("sort requires exactly 1 argument".into());
            }
            match &args[0] {
                Value::Array(arr) => {
                    let mut sorted: Vec<Value> = (**arr).clone();
                    sorted.sort_by(|a, b| {
                        let fa = match a {
                            Value::Float(f) => *f,
                            Value::Int(i) => *i as f64,
                            _ => f64::NAN,
                        };
                        let fb = match b {
                            Value::Float(f) => *f,
                            Value::Int(i) => *i as f64,
                            _ => f64::NAN,
                        };
                        crate::stats::order(&fa, &fb)
                    });
                    Ok(Some(Value::Array(Rc::new(sorted))))
                }
                _ => Err(format!("sort requires an Array, got {}", args[0].type_name())),
            }
        }
        "sqrt" => {
            if args.len() != 1 {
                return Err("sqrt requires exactly 1 argument".into());
            }
            match &args[0] {
                Value::Float(f) => Ok(Some(Value::Float(f.sqrt()))),
                Value::Int(i) => Ok(Some(Value::Float((*i as f64).sqrt()))),
                _ => Err(format!("sqrt requires a number, got {}", args[0].type_name())),
            }
        }
        "log" => {
            if args.len() != 1 {
                return Err("log requires exactly 1 argument".into());
            }
            match &args[0] {
                Value::Float(f) => Ok(Some(Value::Float(f.det_ln()))),
                Value::Int(i) => Ok(Some(Value::Float((*i as f64).det_ln()))),
                _ => Err(format!("log requires a number, got {}", args[0].type_name())),
            }
        }
        "exp" => {
            if args.len() != 1 {
                return Err("exp requires exactly 1 argument".into());
            }
            match &args[0] {
                Value::Float(f) => Ok(Some(Value::Float(f.det_exp()))),
                Value::Int(i) => Ok(Some(Value::Float((*i as f64).det_exp()))),
                _ => Err(format!("exp requires a number, got {}", args[0].type_name())),
            }
        }
        // ---- Mathematics Hardening Phase: Trigonometric ----
        "sin" => {
            if args.len() != 1 { return Err("sin requires exactly 1 argument".into()); }
            match &args[0] {
                Value::Float(f) => Ok(Some(Value::Float(f.det_sin()))),
                Value::Int(i) => Ok(Some(Value::Float((*i as f64).det_sin()))),
                _ => Err(format!("sin requires a number, got {}", args[0].type_name())),
            }
        }
        "cos" => {
            if args.len() != 1 { return Err("cos requires exactly 1 argument".into()); }
            match &args[0] {
                Value::Float(f) => Ok(Some(Value::Float(f.det_cos()))),
                Value::Int(i) => Ok(Some(Value::Float((*i as f64).det_cos()))),
                _ => Err(format!("cos requires a number, got {}", args[0].type_name())),
            }
        }
        "tan" => {
            if args.len() != 1 { return Err("tan requires exactly 1 argument".into()); }
            match &args[0] {
                Value::Float(f) => Ok(Some(Value::Float(f.det_tan()))),
                Value::Int(i) => Ok(Some(Value::Float((*i as f64).det_tan()))),
                _ => Err(format!("tan requires a number, got {}", args[0].type_name())),
            }
        }
        "asin" => {
            if args.len() != 1 { return Err("asin requires exactly 1 argument".into()); }
            match &args[0] {
                Value::Float(f) => Ok(Some(Value::Float(f.det_asin()))),
                Value::Int(i) => Ok(Some(Value::Float((*i as f64).det_asin()))),
                _ => Err(format!("asin requires a number, got {}", args[0].type_name())),
            }
        }
        "acos" => {
            if args.len() != 1 { return Err("acos requires exactly 1 argument".into()); }
            match &args[0] {
                Value::Float(f) => Ok(Some(Value::Float(f.det_acos()))),
                Value::Int(i) => Ok(Some(Value::Float((*i as f64).det_acos()))),
                _ => Err(format!("acos requires a number, got {}", args[0].type_name())),
            }
        }
        "atan" => {
            if args.len() != 1 { return Err("atan requires exactly 1 argument".into()); }
            match &args[0] {
                Value::Float(f) => Ok(Some(Value::Float(f.det_atan()))),
                Value::Int(i) => Ok(Some(Value::Float((*i as f64).det_atan()))),
                _ => Err(format!("atan requires a number, got {}", args[0].type_name())),
            }
        }
        "atan2" => {
            if args.len() != 2 { return Err("atan2 requires exactly 2 arguments".into()); }
            let y = match &args[0] {
                Value::Float(f) => *f,
                Value::Int(i) => *i as f64,
                _ => return Err(format!("atan2 requires numbers, got {}", args[0].type_name())),
            };
            let x = match &args[1] {
                Value::Float(f) => *f,
                Value::Int(i) => *i as f64,
                _ => return Err(format!("atan2 requires numbers, got {}", args[1].type_name())),
            };
            Ok(Some(Value::Float(y.det_atan2(x))))
        }
        // ---- Mathematics Hardening Phase: Hyperbolic ----
        "sinh" => {
            if args.len() != 1 { return Err("sinh requires exactly 1 argument".into()); }
            match &args[0] {
                Value::Float(f) => Ok(Some(Value::Float(f.det_sinh()))),
                Value::Int(i) => Ok(Some(Value::Float((*i as f64).det_sinh()))),
                _ => Err(format!("sinh requires a number, got {}", args[0].type_name())),
            }
        }
        "cosh" => {
            if args.len() != 1 { return Err("cosh requires exactly 1 argument".into()); }
            match &args[0] {
                Value::Float(f) => Ok(Some(Value::Float(f.det_cosh()))),
                Value::Int(i) => Ok(Some(Value::Float((*i as f64).det_cosh()))),
                _ => Err(format!("cosh requires a number, got {}", args[0].type_name())),
            }
        }
        "tanh" | "tanh_scalar" => {
            if args.len() != 1 { return Err("tanh requires exactly 1 argument".into()); }
            match &args[0] {
                Value::Float(f) => Ok(Some(Value::Float(f.det_tanh()))),
                Value::Int(i) => Ok(Some(Value::Float((*i as f64).det_tanh()))),
                Value::Tensor(t) => Ok(Some(Value::Tensor(t.tanh_activation()))),
                _ => Err(format!("tanh requires a number or Tensor, got {}", args[0].type_name())),
            }
        }
        // ---- Mathematics Hardening Phase: Exponentiation & Logarithms ----
        "pow" => {
            if args.len() != 2 { return Err("pow requires exactly 2 arguments".into()); }
            let base = match &args[0] {
                Value::Float(f) => *f,
                Value::Int(i) => *i as f64,
                _ => return Err(format!("pow requires numbers, got {}", args[0].type_name())),
            };
            let exp = match &args[1] {
                Value::Float(f) => *f,
                Value::Int(i) => *i as f64,
                _ => return Err(format!("pow requires numbers, got {}", args[1].type_name())),
            };
            Ok(Some(Value::Float(base.det_powf(exp))))
        }
        "log2" => {
            if args.len() != 1 { return Err("log2 requires exactly 1 argument".into()); }
            match &args[0] {
                Value::Float(f) => Ok(Some(Value::Float(f.det_log2()))),
                Value::Int(i) => Ok(Some(Value::Float((*i as f64).det_log2()))),
                _ => Err(format!("log2 requires a number, got {}", args[0].type_name())),
            }
        }
        "log10" => {
            if args.len() != 1 { return Err("log10 requires exactly 1 argument".into()); }
            match &args[0] {
                Value::Float(f) => Ok(Some(Value::Float(f.det_log10()))),
                Value::Int(i) => Ok(Some(Value::Float((*i as f64).det_log10()))),
                _ => Err(format!("log10 requires a number, got {}", args[0].type_name())),
            }
        }
        "log1p" => {
            if args.len() != 1 { return Err("log1p requires exactly 1 argument".into()); }
            match &args[0] {
                Value::Float(f) => Ok(Some(Value::Float(f.det_ln_1p()))),
                Value::Int(i) => Ok(Some(Value::Float((*i as f64).det_ln_1p()))),
                _ => Err(format!("log1p requires a number, got {}", args[0].type_name())),
            }
        }
        "expm1" => {
            if args.len() != 1 { return Err("expm1 requires exactly 1 argument".into()); }
            match &args[0] {
                Value::Float(f) => Ok(Some(Value::Float(f.det_exp_m1()))),
                Value::Int(i) => Ok(Some(Value::Float((*i as f64).det_exp_m1()))),
                _ => Err(format!("expm1 requires a number, got {}", args[0].type_name())),
            }
        }
        // ---- Mathematics Hardening Phase: Rounding ----
        "ceil" => {
            if args.len() != 1 { return Err("ceil requires exactly 1 argument".into()); }
            match &args[0] {
                Value::Float(f) => Ok(Some(Value::Float(f.ceil()))),
                Value::Int(i) => Ok(Some(Value::Int(*i))),
                _ => Err(format!("ceil requires a number, got {}", args[0].type_name())),
            }
        }
        "round" => {
            if args.len() != 1 { return Err("round requires exactly 1 argument".into()); }
            match &args[0] {
                Value::Float(f) => Ok(Some(Value::Float(f.round()))),
                Value::Int(i) => Ok(Some(Value::Int(*i))),
                _ => Err(format!("round requires a number, got {}", args[0].type_name())),
            }
        }
        "floor" => {
            if args.len() != 1 {
                return Err("floor requires exactly 1 argument".into());
            }
            match &args[0] {
                Value::Float(f) => Ok(Some(Value::Float(f.floor()))),
                Value::Int(i) => Ok(Some(Value::Int(*i))),
                _ => Err(format!("floor requires a number, got {}", args[0].type_name())),
            }
        }
        "int" => {
            if args.len() != 1 {
                return Err("int requires exactly 1 argument".into());
            }
            match &args[0] {
                Value::Float(f) => Ok(Some(Value::Int(*f as i64))),
                Value::Int(i) => Ok(Some(Value::Int(*i))),
                Value::Bool(b) => Ok(Some(Value::Int(if *b { 1 } else { 0 }))),
                _ => Err(format!("int requires a number, got {}", args[0].type_name())),
            }
        }
        "float" => {
            if args.len() != 1 {
                return Err("float requires exactly 1 argument".into());
            }
            match &args[0] {
                Value::Int(i) => Ok(Some(Value::Float(*i as f64))),
                Value::Float(f) => Ok(Some(Value::Float(*f))),
                Value::Bool(b) => Ok(Some(Value::Float(if *b { 1.0 } else { 0.0 }))),
                _ => Err(format!("float requires a number, got {}", args[0].type_name())),
            }
        }
        "isnan" => {
            if args.len() != 1 {
                return Err("isnan requires exactly 1 argument".into());
            }
            match &args[0] {
                Value::Float(f) => Ok(Some(Value::Bool(f.is_nan()))),
                Value::Int(_) => Ok(Some(Value::Bool(false))),
                _ => Err(format!("isnan requires a number, got {}", args[0].type_name())),
            }
        }
        "isinf" => {
            if args.len() != 1 {
                return Err("isinf requires exactly 1 argument".into());
            }
            match &args[0] {
                Value::Float(f) => Ok(Some(Value::Bool(f.is_infinite()))),
                Value::Int(_) => Ok(Some(Value::Bool(false))),
                _ => Err(format!("isinf requires a number, got {}", args[0].type_name())),
            }
        }
        "abs" => {
            if args.len() != 1 {
                return Err("abs requires exactly 1 argument".into());
            }
            match &args[0] {
                Value::Float(f) => Ok(Some(Value::Float(f.abs()))),
                Value::Int(i) => Ok(Some(Value::Int(i.checked_abs().ok_or(INT_OVERFLOW)?))),
                _ => Err(format!("abs requires a number, got {}", args[0].type_name())),
            }
        }
        // ---- Mathematics Hardening Phase: Comparison & Sign ----
        "min" => {
            if args.len() != 2 { return Err("min requires exactly 2 arguments".into()); }
            let a = match &args[0] {
                Value::Float(f) => *f,
                Value::Int(i) => *i as f64,
                _ => return Err(format!("min requires numbers, got {}", args[0].type_name())),
            };
            let b = match &args[1] {
                Value::Float(f) => *f,
                Value::Int(i) => *i as f64,
                _ => return Err(format!("min requires numbers, got {}", args[1].type_name())),
            };
            Ok(Some(Value::Float(crate::extremum::min(a, b))))
        }
        "max" => {
            if args.len() != 2 { return Err("max requires exactly 2 arguments".into()); }
            let a = match &args[0] {
                Value::Float(f) => *f,
                Value::Int(i) => *i as f64,
                _ => return Err(format!("max requires numbers, got {}", args[0].type_name())),
            };
            let b = match &args[1] {
                Value::Float(f) => *f,
                Value::Int(i) => *i as f64,
                _ => return Err(format!("max requires numbers, got {}", args[1].type_name())),
            };
            Ok(Some(Value::Float(crate::extremum::max(a, b))))
        }
        "sign" => {
            if args.len() != 1 { return Err("sign requires exactly 1 argument".into()); }
            match &args[0] {
                Value::Float(f) => Ok(Some(Value::Float(f.signum()))),
                Value::Int(i) => Ok(Some(Value::Float((*i as f64).signum()))),
                _ => Err(format!("sign requires a number, got {}", args[0].type_name())),
            }
        }
        // ---- Mathematics Hardening Phase: Precision Helpers ----
        "hypot" => {
            if args.len() != 2 { return Err("hypot requires exactly 2 arguments".into()); }
            let x = match &args[0] {
                Value::Float(f) => *f,
                Value::Int(i) => *i as f64,
                _ => return Err(format!("hypot requires numbers, got {}", args[0].type_name())),
            };
            let y = match &args[1] {
                Value::Float(f) => *f,
                Value::Int(i) => *i as f64,
                _ => return Err(format!("hypot requires numbers, got {}", args[1].type_name())),
            };
            Ok(Some(Value::Float(x.det_hypot(y))))
        }
        // ---- Mathematics Hardening Phase: Constants ----
        "PI" => {
            if !args.is_empty() { return Err("PI takes no arguments".into()); }
            Ok(Some(Value::Float(std::f64::consts::PI)))
        }
        "E" => {
            if !args.is_empty() { return Err("E takes no arguments".into()); }
            Ok(Some(Value::Float(std::f64::consts::E)))
        }
        "TAU" => {
            if !args.is_empty() { return Err("TAU takes no arguments".into()); }
            Ok(Some(Value::Float(std::f64::consts::TAU)))
        }
        "INF" => {
            if !args.is_empty() { return Err("INF takes no arguments".into()); }
            Ok(Some(Value::Float(f64::INFINITY)))
        }
        "NAN_VAL" => {
            if !args.is_empty() { return Err("NAN_VAL takes no arguments".into()); }
            Ok(Some(Value::Float(f64::NAN)))
        }
        // ---- Mathematics Hardening Phase: Vector Operations ----
        "dot" => {
            if args.len() != 2 { return Err("dot requires exactly 2 arguments".into()); }
            let a = match &args[0] {
                Value::Tensor(t) => t,
                _ => return Err(format!("dot requires tensors, got {}", args[0].type_name())),
            };
            let b = match &args[1] {
                Value::Tensor(t) => t,
                _ => return Err(format!("dot requires tensors, got {}", args[1].type_name())),
            };
            if a.ndim() != 1 || b.ndim() != 1 {
                return Err("dot requires 1D tensors".into());
            }
            if a.len() != b.len() {
                return Err(format!("dot: length mismatch ({} vs {})", a.len(), b.len()));
            }
            let sum = a.with_slice(|a| b.with_slice(|b| crate::accumulator::binned_dot_f64(a, b)));
            Ok(Some(Value::Float(sum)))
        }
        // ---- Sparse matrix times vector, for `spmv` of lib/blas ----
        // Matrix times vector: the bits of `matmul` with a matrix of one column.
        "matvec" => {
            let [a, x] = args else {
                return Err("matvec requires 2 arguments: a matrix and a vector".into());
            };
            let (a, x) = (value_to_tensor(a)?, value_to_tensor(x)?);
            let (&[m, k], &[n]) = (a.shape(), x.shape()) else {
                return Err("matvec requires a tensor with two dimensions and one with one".into());
            };
            if k != n {
                return Err(format!("matvec: the matrix has {k} columns, but the vector has length {n}"));
            }
            let y = a.with_slice(|a| x.with_slice(|x| crate::fixed_tree::matmul_fixed_tree(a, x, m, 1, k)));
            Ok(Some(Value::Tensor(Tensor::from_vec(y, &[m]).map_err(|e| format!("{e}"))?)))
        }
        // Whole numbers from 0 to 2^32 - 1 in 4 bytes each, for `csr_matvec`.
        "pack_positions" => {
            let [Value::Array(a)] = args else {
                return Err("pack_positions requires an array".into());
            };
            let mut bytes = Vec::with_capacity(4 * a.len());
            for v in a.iter() {
                match v {
                    Value::Int(i) if u32::try_from(*i).is_ok() => bytes.extend((*i as u32).to_le_bytes()),
                    _ => return Err("pack_positions: every position must be a whole number from 0 to 4294967295".into()),
                }
            }
            Ok(Some(Value::Bytes(Rc::new(std::cell::RefCell::new(bytes)))))
        }
        "csr_matvec" => {
            // Positions come as an array, or packed by `pack_positions`.
            fn listed(v: &Value) -> Option<usize> {
                match v {
                    Value::Int(i) => usize::try_from(*i).ok(),
                    _ => None,
                }
            }
            fn packed(p: &[u8; 4]) -> Option<usize> {
                usize::try_from(u32::from_le_bytes(*p)).ok()
            }
            let [values, columns, starts, x] = args else {
                return Err("csr_matvec requires 4 arguments: values, columns, row starts, x".into());
            };
            let vector = |v: &Value, name: &str| match v {
                Value::Tensor(t) if t.ndim() == 1 => Ok(t.clone()),
                _ => Err(format!("csr_matvec: {name} must be a tensor with one dimension")),
            };
            let (values, x) = (vector(values, "values")?, vector(x, "x")?);
            let starts: Option<Vec<usize>> = match starts {
                Value::Array(a) => a.iter().map(listed).collect(),
                Value::Bytes(b) => match b.borrow().as_chunks() {
                    (places, []) => places.iter().map(packed).collect(),
                    _ => None,
                },
                _ => None,
            };
            let starts = starts.ok_or("csr_matvec: row starts must be whole numbers from 0")?;
            let y = values.with_slice(|v| {
                x.with_slice(|x| match columns {
                    Value::Array(c) => crate::sparse::csr_matvec(v, c, listed, &starts, x),
                    Value::Bytes(c) => match c.borrow().as_chunks() {
                        (c, []) => crate::sparse::csr_matvec(v, c, packed, &starts, x),
                        _ => Err("csr_matvec: packed columns take 4 bytes each".into()),
                    },
                    _ => Err("csr_matvec: columns must be an array or the result of pack_positions".into()),
                })
            })?;
            let n = y.len();
            Ok(Some(Value::Tensor(Tensor::from_vec(y, &[n]).map_err(|e| format!("{e}"))?)))
        }
        // ---- CANA Phase 3.5a: fused matmul+dot ----
        // Computes the quadratic-form scalar aᵀ W v in a single pass, eliminating
        // the intermediate [N] tensor that `matmul(a_as_row, w)` would allocate.
        // Math is bit-identical to the sequential-matmul + dot chain.
        // See docs/cana/CANA_PHASE_3_5_FUSION_CODEGEN_DESIGN.md §3.
        "fused_matmul_dot" => {
            if args.len() != 3 {
                return Err(
                    "fused_matmul_dot requires 3 arguments: a (1D), w (2D), v (1D)".into(),
                );
            }
            let a = match &args[0] {
                Value::Tensor(t) => t,
                _ => return Err(format!(
                    "fused_matmul_dot requires tensors, got {}",
                    args[0].type_name()
                )),
            };
            let w = match &args[1] {
                Value::Tensor(t) => t,
                _ => return Err(format!(
                    "fused_matmul_dot requires tensors, got {}",
                    args[1].type_name()
                )),
            };
            let v = match &args[2] {
                Value::Tensor(t) => t,
                _ => return Err(format!(
                    "fused_matmul_dot requires tensors, got {}",
                    args[2].type_name()
                )),
            };
            if a.ndim() != 1 {
                return Err(format!(
                    "fused_matmul_dot: a must be 1D, got {}D",
                    a.ndim()
                ));
            }
            if w.ndim() != 2 {
                return Err(format!(
                    "fused_matmul_dot: w must be 2D, got {}D",
                    w.ndim()
                ));
            }
            if v.ndim() != 1 {
                return Err(format!(
                    "fused_matmul_dot: v must be 1D, got {}D",
                    v.ndim()
                ));
            }
            let m = a.len();
            let m_w = w.shape()[0];
            let n = w.shape()[1];
            let n_v = v.len();
            if m != m_w {
                return Err(format!(
                    "fused_matmul_dot: a length {m} != w rows {m_w}"
                ));
            }
            if n != n_v {
                return Err(format!(
                    "fused_matmul_dot: w cols {n} != v length {n_v}"
                ));
            }
            let av = a.to_vec();
            let wv = w.to_vec();
            let vv = v.to_vec();
            let sum = crate::accumulator::fused_matmul_dot_kernel(&av, &wv, &vv, m, n);
            Ok(Some(Value::Float(sum)))
        }
        // ---- CANA Phase 3.5a-prime: fused matmul+norm ----
        // Computes ||A @ W||_p in a single pass, eliminating the intermediate
        // [M, N] tensor. Bit-identical to `norm(matmul(A, W), ord)` on the
        // sequential matmul path. See docs/cana/CANA_PHASE_3_5_FUSION_CODEGEN_DESIGN.md.
        "fused_matmul_norm" => {
            if args.len() < 2 || args.len() > 3 {
                return Err(
                    "fused_matmul_norm requires 2-3 arguments: a (2D), w (2D), [ord=2]".into(),
                );
            }
            let a = match &args[0] {
                Value::Tensor(t) => t,
                _ => return Err(format!(
                    "fused_matmul_norm requires tensors, got {}",
                    args[0].type_name()
                )),
            };
            let w = match &args[1] {
                Value::Tensor(t) => t,
                _ => return Err(format!(
                    "fused_matmul_norm requires tensors, got {}",
                    args[1].type_name()
                )),
            };
            let ord: i64 = if args.len() == 3 {
                match &args[2] {
                    Value::Int(i) => *i,
                    Value::Float(f) => *f as i64,
                    _ => return Err("fused_matmul_norm: ord must be an integer".into()),
                }
            } else {
                2
            };
            if a.ndim() != 2 {
                return Err(format!(
                    "fused_matmul_norm: a must be 2D, got {}D",
                    a.ndim()
                ));
            }
            if w.ndim() != 2 {
                return Err(format!(
                    "fused_matmul_norm: w must be 2D, got {}D",
                    w.ndim()
                ));
            }
            let m = a.shape()[0];
            let k = a.shape()[1];
            let k_w = w.shape()[0];
            let n = w.shape()[1];
            if k != k_w {
                return Err(format!(
                    "fused_matmul_norm: a cols {k} != w rows {k_w}"
                ));
            }
            let av = a.to_vec();
            let wv = w.to_vec();
            let result = crate::accumulator::fused_matmul_norm_kernel(&av, &wv, ord, m, k, n);
            Ok(Some(Value::Float(result)))
        }
        // ---- CANA Phase 3.5d: fused matmul+matmul ----
        // Computes (A @ B) @ C in a single pass, eliminating the intermediate
        // [M, K] Tensor wrapper. Bit-identical to the unfused chain on the
        // sequential matmul path. Math is left-associative.
        "fused_matmul_matmul" => {
            if args.len() != 3 {
                return Err(
                    "fused_matmul_matmul requires 3 arguments: a (2D), b (2D), c (2D)".into(),
                );
            }
            let a = match &args[0] {
                Value::Tensor(t) => t,
                _ => return Err(format!(
                    "fused_matmul_matmul requires tensors, got {}",
                    args[0].type_name()
                )),
            };
            let b = match &args[1] {
                Value::Tensor(t) => t,
                _ => return Err(format!(
                    "fused_matmul_matmul requires tensors, got {}",
                    args[1].type_name()
                )),
            };
            let c = match &args[2] {
                Value::Tensor(t) => t,
                _ => return Err(format!(
                    "fused_matmul_matmul requires tensors, got {}",
                    args[2].type_name()
                )),
            };
            if a.ndim() != 2 {
                return Err(format!("fused_matmul_matmul: a must be 2D, got {}D", a.ndim()));
            }
            if b.ndim() != 2 {
                return Err(format!("fused_matmul_matmul: b must be 2D, got {}D", b.ndim()));
            }
            if c.ndim() != 2 {
                return Err(format!("fused_matmul_matmul: c must be 2D, got {}D", c.ndim()));
            }
            let m = a.shape()[0];
            let n_a = a.shape()[1];
            let n_b = b.shape()[0];
            let k_b = b.shape()[1];
            let k_c = c.shape()[0];
            let p = c.shape()[1];
            if n_a != n_b {
                return Err(format!(
                    "fused_matmul_matmul: a cols {n_a} != b rows {n_b}"
                ));
            }
            if k_b != k_c {
                return Err(format!(
                    "fused_matmul_matmul: b cols {k_b} != c rows {k_c}"
                ));
            }
            let av = a.to_vec();
            let bv = b.to_vec();
            let cv = c.to_vec();
            let data = crate::accumulator::fused_matmul_matmul_kernel(
                &av, &bv, &cv, m, n_a, k_b, p,
            );
            Ok(Some(Value::Tensor(
                Tensor::from_vec(data, &[m, p]).map_err(|e| format!("{e}"))?,
            )))
        }
        "outer" => {
            if args.len() != 2 { return Err("outer requires exactly 2 arguments".into()); }
            let a = match &args[0] {
                Value::Tensor(t) => t,
                _ => return Err(format!("outer requires tensors, got {}", args[0].type_name())),
            };
            let b = match &args[1] {
                Value::Tensor(t) => t,
                _ => return Err(format!("outer requires tensors, got {}", args[1].type_name())),
            };
            if a.ndim() != 1 || b.ndim() != 1 {
                return Err("outer requires 1D tensors".into());
            }
            let av = a.to_vec();
            let bv = b.to_vec();
            let m = av.len();
            let n = bv.len();
            let mut data = Vec::with_capacity(m * n);
            for ai in &av {
                for bj in &bv {
                    data.push(ai * bj);
                }
            }
            Ok(Some(Value::Tensor(Tensor::from_vec(data, &[m, n]).map_err(|e| format!("{e}"))?)))
        }
        "cross" => {
            if args.len() != 2 { return Err("cross requires exactly 2 arguments".into()); }
            let a = match &args[0] {
                Value::Tensor(t) => t,
                _ => return Err(format!("cross requires tensors, got {}", args[0].type_name())),
            };
            let b = match &args[1] {
                Value::Tensor(t) => t,
                _ => return Err(format!("cross requires tensors, got {}", args[1].type_name())),
            };
            if a.ndim() != 1 || b.ndim() != 1 || a.len() != 3 || b.len() != 3 {
                return Err("cross requires two 3-element 1D tensors".into());
            }
            let av = a.to_vec();
            let bv = b.to_vec();
            let result = vec![
                av[1] * bv[2] - av[2] * bv[1],
                av[2] * bv[0] - av[0] * bv[2],
                av[0] * bv[1] - av[1] * bv[0],
            ];
            Ok(Some(Value::Tensor(Tensor::from_vec(result, &[3]).map_err(|e| format!("{e}"))?)))
        }
        "norm" => {
            if args.len() < 1 || args.len() > 2 { return Err("norm requires 1-2 arguments".into()); }
            let t = match &args[0] {
                Value::Tensor(t) => t,
                _ => return Err(format!("norm requires a tensor, got {}", args[0].type_name())),
            };
            let ord = if args.len() == 2 {
                match &args[1] {
                    Value::Int(i) => *i,
                    Value::Float(f) => *f as i64,
                    _ => return Err("norm: ord must be an integer".into()),
                }
            } else {
                2 // default: L2 norm
            };
            let data = t.to_vec();
            let result = match ord {
                1 => {
                    let abs_vals: Vec<f64> = data.iter().map(|x| x.abs()).collect();
                    crate::accumulator::binned_sum_f64(&abs_vals)
                }
                2 => {
                    let sq_vals: Vec<f64> = data.iter().map(|x| x * x).collect();
                    crate::accumulator::binned_sum_f64(&sq_vals).sqrt()
                }
                _ => {
                    let p = ord as f64;
                    let pow_vals: Vec<f64> = data.iter().map(|x| x.abs().det_powf(p)).collect();
                    crate::accumulator::binned_sum_f64(&pow_vals).det_powf(1.0 / p)
                }
            };
            Ok(Some(Value::Float(result)))
        }
        // ---- Mathematics Hardening Phase: Tensor Constructors ----
        "Tensor.linspace" => {
            if args.len() != 3 { return Err("Tensor.linspace requires 3 arguments (start, end, n)".into()); }
            let start = match &args[0] {
                Value::Float(f) => *f,
                Value::Int(i) => *i as f64,
                _ => return Err("Tensor.linspace: start must be a number".into()),
            };
            let end = match &args[1] {
                Value::Float(f) => *f,
                Value::Int(i) => *i as f64,
                _ => return Err("Tensor.linspace: end must be a number".into()),
            };
            let n = match &args[2] {
                Value::Int(i) => *i as usize,
                _ => return Err("Tensor.linspace: n must be an integer".into()),
            };
            if n == 0 {
                return Ok(Some(Value::Tensor(Tensor::from_vec(vec![], &[0]).map_err(|e| format!("{e}"))?)));
            }
            if n == 1 {
                return Ok(Some(Value::Tensor(Tensor::from_vec(vec![start], &[1]).map_err(|e| format!("{e}"))?)));
            }
            let step = (end - start) / (n as f64 - 1.0);
            let data: Vec<f64> = (0..n).map(|i| start + step * i as f64).collect();
            Ok(Some(Value::Tensor(Tensor::from_vec(data, &[n]).map_err(|e| format!("{e}"))?)))
        }
        "Tensor.arange" => {
            if args.len() < 2 || args.len() > 3 { return Err("Tensor.arange requires 2-3 arguments (start, end, step?)".into()); }
            let start = match &args[0] {
                Value::Float(f) => *f,
                Value::Int(i) => *i as f64,
                _ => return Err("Tensor.arange: start must be a number".into()),
            };
            let end = match &args[1] {
                Value::Float(f) => *f,
                Value::Int(i) => *i as f64,
                _ => return Err("Tensor.arange: end must be a number".into()),
            };
            let step = if args.len() == 3 {
                match &args[2] {
                    Value::Float(f) => *f,
                    Value::Int(i) => *i as f64,
                    _ => return Err("Tensor.arange: step must be a number".into()),
                }
            } else {
                1.0
            };
            if step == 0.0 { return Err("Tensor.arange: step cannot be zero".into()); }
            let mut data = Vec::new();
            let mut val = start;
            if step > 0.0 {
                while val < end { data.push(val); val += step; }
            } else {
                while val > end { data.push(val); val += step; }
            }
            let n = data.len();
            Ok(Some(Value::Tensor(Tensor::from_vec(data, &[n]).map_err(|e| format!("{e}"))?)))
        }
        "Tensor.eye" => {
            if args.len() != 1 { return Err("Tensor.eye requires 1 argument (n)".into()); }
            let n = match &args[0] {
                Value::Int(i) => *i as usize,
                _ => return Err("Tensor.eye: n must be an integer".into()),
            };
            let mut data = vec![0.0; n * n];
            for i in 0..n {
                data[i * n + i] = 1.0;
            }
            Ok(Some(Value::Tensor(Tensor::from_vec(data, &[n, n]).map_err(|e| format!("{e}"))?)))
        }
        "Tensor.full" => {
            if args.len() != 2 { return Err("Tensor.full requires 2 arguments (shape, value)".into()); }
            let shape = match &args[0] {
                Value::Array(arr) => {
                    let mut s = Vec::new();
                    for v in arr.iter() {
                        match v {
                            Value::Int(i) => s.push(*i as usize),
                            _ => return Err("Tensor.full: shape must be an array of ints".into()),
                        }
                    }
                    s
                }
                _ => return Err("Tensor.full: shape must be an array".into()),
            };
            let fill_val = match &args[1] {
                Value::Float(f) => *f,
                Value::Int(i) => *i as f64,
                _ => return Err("Tensor.full: value must be a number".into()),
            };
            let total: usize = shape.iter().product();
            let data = vec![fill_val; total];
            Ok(Some(Value::Tensor(Tensor::from_vec(data, &shape).map_err(|e| format!("{e}"))?)))
        }
        "Tensor.diag" => {
            if args.len() != 1 { return Err("Tensor.diag requires 1 argument".into()); }
            let t = match &args[0] {
                Value::Tensor(t) => t,
                _ => return Err("Tensor.diag requires a tensor".into()),
            };
            match t.ndim() {
                1 => {
                    // 1D -> 2D diagonal matrix
                    let data = t.to_vec();
                    let n = data.len();
                    let mut out = vec![0.0; n * n];
                    for i in 0..n {
                        out[i * n + i] = data[i];
                    }
                    Ok(Some(Value::Tensor(Tensor::from_vec(out, &[n, n]).map_err(|e| format!("{e}"))?)))
                }
                2 => {
                    // 2D -> 1D diagonal extraction
                    let rows = t.shape()[0];
                    let cols = t.shape()[1];
                    let n = rows.min(cols);
                    let mut data = Vec::with_capacity(n);
                    for i in 0..n {
                        data.push(t.get(&[i, i]).map_err(|e| format!("{e}"))?);
                    }
                    Ok(Some(Value::Tensor(Tensor::from_vec(data, &[n]).map_err(|e| format!("{e}"))?)))
                }
                _ => Err("Tensor.diag requires a 1D or 2D tensor".into()),
            }
        }
        "assert" => {
            if args.len() != 1 {
                return Err("assert requires exactly 1 argument".into());
            }
            match &args[0] {
                Value::Bool(true) => Ok(Some(Value::Void)),
                Value::Bool(false) => Err("assertion failed".into()),
                other => Err(format!("assert requires Bool, got {}", other.type_name())),
            }
        }
        "assert_eq" => {
            if args.len() != 2 {
                return Err("assert_eq requires exactly 2 arguments".into());
            }
            if crate::equality::equal(&args[0], &args[1]).map_err(|e| format!("assert_eq: {e}"))? {
                Ok(Some(Value::Void))
            } else {
                Err(format!("assertion failed: `{}` != `{}`", args[0], args[1]))
            }
        }
        // ── JSON builtins ──────────────────────────────────────────
        "json_parse" => {
            if args.len() != 1 {
                return Err("json_parse requires exactly 1 argument".into());
            }
            let s = match &args[0] {
                Value::String(s) => s.as_str(),
                _ => return Err(format!("json_parse requires String, got {}", args[0].type_name())),
            };
            crate::json::json_parse(s).map(Some)
        }
        "json_stringify" => {
            if args.len() != 1 {
                return Err("json_stringify requires exactly 1 argument".into());
            }
            crate::json::json_stringify(&args[0]).map(|s| Some(Value::String(Rc::new(s))))
        }

        // ── DateTime builtins (pure arithmetic, except datetime_now) ──
        "datetime_from_epoch" => {
            if args.len() != 1 {
                return Err("datetime_from_epoch requires exactly 1 argument".into());
            }
            match &args[0] {
                Value::Int(n) => Ok(Some(Value::Int(crate::datetime::datetime_from_epoch(*n)))),
                _ => Err(format!("datetime_from_epoch requires Int, got {}", args[0].type_name())),
            }
        }
        "datetime_from_parts" => {
            if args.len() != 6 {
                return Err("datetime_from_parts requires 6 arguments (year, month, day, hour, min, sec)".into());
            }
            let mut vals = [0i64; 6];
            for (i, arg) in args.iter().enumerate() {
                match arg {
                    Value::Int(n) => vals[i] = *n,
                    _ => return Err(format!("datetime_from_parts arg {} must be Int", i)),
                }
            }
            Ok(Some(Value::Int(crate::datetime::datetime_from_parts(
                vals[0], vals[1], vals[2], vals[3], vals[4], vals[5],
            ))))
        }
        "datetime_year" => {
            if args.len() != 1 { return Err("datetime_year requires 1 argument".into()); }
            match &args[0] {
                Value::Int(n) => Ok(Some(Value::Int(crate::datetime::datetime_year(*n)))),
                _ => Err(format!("datetime_year requires Int, got {}", args[0].type_name())),
            }
        }
        "datetime_month" => {
            if args.len() != 1 { return Err("datetime_month requires 1 argument".into()); }
            match &args[0] {
                Value::Int(n) => Ok(Some(Value::Int(crate::datetime::datetime_month(*n)))),
                _ => Err(format!("datetime_month requires Int, got {}", args[0].type_name())),
            }
        }
        "datetime_day" => {
            if args.len() != 1 { return Err("datetime_day requires 1 argument".into()); }
            match &args[0] {
                Value::Int(n) => Ok(Some(Value::Int(crate::datetime::datetime_day(*n)))),
                _ => Err(format!("datetime_day requires Int, got {}", args[0].type_name())),
            }
        }
        "datetime_hour" => {
            if args.len() != 1 { return Err("datetime_hour requires 1 argument".into()); }
            match &args[0] {
                Value::Int(n) => Ok(Some(Value::Int(crate::datetime::datetime_hour(*n)))),
                _ => Err(format!("datetime_hour requires Int, got {}", args[0].type_name())),
            }
        }
        "datetime_minute" => {
            if args.len() != 1 { return Err("datetime_minute requires 1 argument".into()); }
            match &args[0] {
                Value::Int(n) => Ok(Some(Value::Int(crate::datetime::datetime_minute(*n)))),
                _ => Err(format!("datetime_minute requires Int, got {}", args[0].type_name())),
            }
        }
        "datetime_second" => {
            if args.len() != 1 { return Err("datetime_second requires 1 argument".into()); }
            match &args[0] {
                Value::Int(n) => Ok(Some(Value::Int(crate::datetime::datetime_second(*n)))),
                _ => Err(format!("datetime_second requires Int, got {}", args[0].type_name())),
            }
        }
        "datetime_diff" => {
            if args.len() != 2 { return Err("datetime_diff requires 2 arguments".into()); }
            match (&args[0], &args[1]) {
                (Value::Int(a), Value::Int(b)) => Ok(Some(Value::Int(crate::datetime::datetime_diff(*a, *b)))),
                _ => Err("datetime_diff requires two Int arguments".into()),
            }
        }
        "datetime_add_millis" => {
            if args.len() != 2 { return Err("datetime_add_millis requires 2 arguments".into()); }
            match (&args[0], &args[1]) {
                (Value::Int(a), Value::Int(b)) => Ok(Some(Value::Int(crate::datetime::datetime_add_millis(*a, *b)))),
                _ => Err("datetime_add_millis requires two Int arguments".into()),
            }
        }
        "datetime_format" => {
            if args.len() != 1 { return Err("datetime_format requires 1 argument".into()); }
            match &args[0] {
                Value::Int(n) => Ok(Some(Value::String(Rc::new(crate::datetime::datetime_format(*n))))),
                _ => Err(format!("datetime_format requires Int, got {}", args[0].type_name())),
            }
        }

        // ── File I/O builtins ─────────────────────────────────────────
        "file_read" => {
            if args.len() != 1 { return Err("file_read requires 1 argument".into()); }
            match &args[0] {
                Value::String(path) => {
                    let content = std::fs::read_to_string(path.as_str())
                        .map_err(|e| format!("file_read error: {}", e))?;
                    Ok(Some(Value::String(Rc::new(content))))
                }
                _ => Err(format!("file_read requires String path, got {}", args[0].type_name())),
            }
        }
        "file_write" => {
            if args.len() != 2 { return Err("file_write requires 2 arguments (path, content)".into()); }
            match (&args[0], &args[1]) {
                (Value::String(path), Value::String(content)) => {
                    std::fs::write(path.as_str(), content.as_str())
                        .map_err(|e| format!("file_write error: {}", e))?;
                    Ok(Some(Value::Void))
                }
                _ => Err("file_write requires (String, String) arguments".into()),
            }
        }
        "file_append" => {
            if args.len() != 2 { return Err("file_append requires 2 arguments (path, content)".into()); }
            match (&args[0], &args[1]) {
                (Value::String(path), Value::String(content)) => {
                    use std::io::Write;
                    let mut f = std::fs::OpenOptions::new()
                        .create(true)
                        .append(true)
                        .open(path.as_str())
                        .map_err(|e| format!("file_append error: {}", e))?;
                    f.write_all(content.as_bytes())
                        .map_err(|e| format!("file_append error: {}", e))?;
                    Ok(Some(Value::Void))
                }
                _ => Err("file_append requires (String, String) arguments".into()),
            }
        }
        "file_exists" => {
            if args.len() != 1 { return Err("file_exists requires 1 argument".into()); }
            match &args[0] {
                Value::String(path) => Ok(Some(Value::Bool(std::path::Path::new(path.as_str()).exists()))),
                _ => Err(format!("file_exists requires String path, got {}", args[0].type_name())),
            }
        }
        "file_lines" => {
            if args.len() != 1 { return Err("file_lines requires 1 argument".into()); }
            match &args[0] {
                Value::String(path) => {
                    let content = std::fs::read_to_string(path.as_str())
                        .map_err(|e| format!("file_lines error: {}", e))?;
                    let lines: Vec<Value> = content
                        .lines()
                        .map(|l| Value::String(Rc::new(l.to_string())))
                        .collect();
                    Ok(Some(Value::Array(Rc::new(lines))))
                }
                _ => Err(format!("file_lines requires String path, got {}", args[0].type_name())),
            }
        }

        // ── Profile counters (Tier 2, Chess RL v2.3) ─────────────────
        // Thread-local write-only sink. The handle returned by
        // profile_zone_start is an opaque token for profile_zone_stop;
        // program logic must not branch on its integer value. See
        // `docs/chess_rl_v2/PROFILE_DESIGN.md` for the full determinism
        // story.
        "profile_zone_start" => {
            if args.len() != 1 {
                return Err("profile_zone_start requires 1 argument (name: String)".into());
            }
            match &args[0] {
                Value::String(name) => {
                    let h = crate::profile::zone_start(name.as_str());
                    Ok(Some(Value::Int(h)))
                }
                _ => Err(format!(
                    "profile_zone_start requires String name, got {}",
                    args[0].type_name()
                )),
            }
        }
        "profile_zone_stop" => {
            if args.len() != 1 {
                return Err("profile_zone_stop requires 1 argument (handle: Int)".into());
            }
            match &args[0] {
                Value::Int(h) => {
                    let elapsed = crate::profile::zone_stop(*h);
                    Ok(Some(Value::Float(elapsed)))
                }
                _ => Err(format!(
                    "profile_zone_stop requires Int handle, got {}",
                    args[0].type_name()
                )),
            }
        }
        "profile_dump" => {
            if args.len() != 1 {
                return Err("profile_dump requires 1 argument (path: String)".into());
            }
            match &args[0] {
                Value::String(path) => {
                    let rows = crate::profile::dump_to_path(path.as_str())?;
                    Ok(Some(Value::Int(rows)))
                }
                _ => Err(format!(
                    "profile_dump requires String path, got {}",
                    args[0].type_name()
                )),
            }
        }

        // ── Runtime Policy Layer (green compute) ──────────────────────
        // Deterministic, thermally-bounded execution policy. The thread cap
        // and thermal mode move only the performance/heat axis — numeric
        // results are unchanged because the parallel reductions use a fixed
        // chunk order with Kahan/binned summation. Energy is estimated from
        // workload counts, never wall-clock time, so the estimate is
        // bit-identical across runs. See `crate::runtime_policy` for the full
        // determinism story.
        //
        // OBSERVABILITY CONTRACT: the policy-query builtins that depend on
        // detected core count (`runtime_policy_threads`, `runtime_policy_summary`)
        // return environment-dependent values. Like the profiler handles, these
        // must NOT feed into program logic, RNG draws, tensor math, or control
        // flow that affects output — doing so would make output machine-dependent
        // and break cross-platform determinism. The `energy_estimate*` builtins
        // ARE deterministic (pure functions of explicit args) and are safe to
        // use in program logic.
        "runtime_policy_thermal_mode" => {
            if !args.is_empty() {
                return Err("runtime_policy_thermal_mode takes no arguments".into());
            }
            Ok(Some(Value::String(Rc::new(
                crate::runtime_policy::get().thermal_mode.as_str().to_string(),
            ))))
        }
        "runtime_policy_set_thermal_mode" => {
            if args.len() != 1 {
                return Err(
                    "runtime_policy_set_thermal_mode requires 1 argument (mode: String)".into(),
                );
            }
            match &args[0] {
                Value::String(s) => match crate::runtime_policy::ThermalMode::from_str(s.as_str()) {
                    Some(mode) => {
                        crate::runtime_policy::set_thermal_mode(mode);
                        Ok(Some(Value::String(Rc::new(mode.as_str().to_string()))))
                    }
                    None => Err(format!(
                        "unknown thermal mode `{}` (expected cool, balanced, or max-perf)",
                        s
                    )),
                },
                _ => Err(format!(
                    "runtime_policy_set_thermal_mode requires String mode, got {}",
                    args[0].type_name()
                )),
            }
        }
        "runtime_policy_threads" => {
            if !args.is_empty() {
                return Err("runtime_policy_threads takes no arguments".into());
            }
            Ok(Some(Value::Int(
                crate::runtime_policy::current_effective_threads() as i64,
            )))
        }
        "runtime_policy_set_threads" => {
            if args.len() != 1 {
                return Err("runtime_policy_set_threads requires 1 argument (n: Int)".into());
            }
            match &args[0] {
                Value::Int(n) => {
                    crate::runtime_policy::set_threads((*n).max(0) as usize);
                    Ok(Some(Value::Int(
                        crate::runtime_policy::current_effective_threads() as i64,
                    )))
                }
                _ => Err(format!(
                    "runtime_policy_set_threads requires Int, got {}",
                    args[0].type_name()
                )),
            }
        }
        "runtime_policy_batch_size" => {
            if !args.is_empty() {
                return Err("runtime_policy_batch_size takes no arguments".into());
            }
            Ok(Some(Value::Int(
                crate::runtime_policy::get().batch_size as i64,
            )))
        }
        "runtime_policy_set_batch_size" => {
            if args.len() != 1 {
                return Err("runtime_policy_set_batch_size requires 1 argument (n: Int)".into());
            }
            match &args[0] {
                Value::Int(n) => {
                    let n = (*n).max(0) as usize;
                    crate::runtime_policy::set_batch_size(n);
                    Ok(Some(Value::Int(n as i64)))
                }
                _ => Err(format!(
                    "runtime_policy_set_batch_size requires Int, got {}",
                    args[0].type_name()
                )),
            }
        }
        "runtime_policy_audit_mode" => {
            if !args.is_empty() {
                return Err("runtime_policy_audit_mode takes no arguments".into());
            }
            Ok(Some(Value::String(Rc::new(
                crate::runtime_policy::get().audit_mode.as_str().to_string(),
            ))))
        }
        "runtime_policy_set_audit_mode" => {
            if args.len() != 1 {
                return Err(
                    "runtime_policy_set_audit_mode requires 1 argument (mode: String)".into(),
                );
            }
            match &args[0] {
                Value::String(s) => match crate::runtime_policy::AuditMode::from_str(s.as_str()) {
                    Some(mode) => {
                        crate::runtime_policy::set_audit_mode(mode);
                        Ok(Some(Value::String(Rc::new(mode.as_str().to_string()))))
                    }
                    None => Err(format!(
                        "unknown audit mode `{}` (expected summary, full, or forensic)",
                        s
                    )),
                },
                _ => Err(format!(
                    "runtime_policy_set_audit_mode requires String mode, got {}",
                    args[0].type_name()
                )),
            }
        }
        "runtime_policy_numeric_mode" => {
            if !args.is_empty() {
                return Err("runtime_policy_numeric_mode takes no arguments".into());
            }
            Ok(Some(Value::String(Rc::new(
                crate::runtime_policy::get().numeric_mode.as_str().to_string(),
            ))))
        }
        "runtime_policy_set_numeric_mode" => {
            if args.len() != 1 {
                return Err(
                    "runtime_policy_set_numeric_mode requires 1 argument (mode: String)".into(),
                );
            }
            match &args[0] {
                Value::String(s) => match crate::runtime_policy::NumericMode::from_str(s.as_str()) {
                    Some(mode) => {
                        crate::runtime_policy::set_numeric_mode(mode);
                        Ok(Some(Value::String(Rc::new(mode.as_str().to_string()))))
                    }
                    None => Err(format!(
                        "unknown numeric mode `{}` (expected kahan, binned, or fixed-tree)",
                        s
                    )),
                },
                _ => Err(format!(
                    "runtime_policy_set_numeric_mode requires String mode, got {}",
                    args[0].type_name()
                )),
            }
        }
        "runtime_policy_adaptive" => {
            if !args.is_empty() {
                return Err("runtime_policy_adaptive takes no arguments".into());
            }
            Ok(Some(Value::Bool(crate::runtime_policy::get().adaptive)))
        }
        "runtime_policy_set_adaptive" => {
            if args.len() != 1 {
                return Err("runtime_policy_set_adaptive requires 1 argument (on: Bool)".into());
            }
            match &args[0] {
                Value::Bool(on) => {
                    crate::runtime_policy::set_adaptive(*on);
                    Ok(Some(Value::Bool(*on)))
                }
                _ => Err(format!(
                    "runtime_policy_set_adaptive requires Bool, got {}",
                    args[0].type_name()
                )),
            }
        }
        "runtime_policy_reset" => {
            if !args.is_empty() {
                return Err("runtime_policy_reset takes no arguments".into());
            }
            crate::runtime_policy::reset();
            Ok(Some(Value::Int(0)))
        }
        "runtime_policy_summary" => {
            if !args.is_empty() {
                return Err("runtime_policy_summary takes no arguments".into());
            }
            Ok(Some(Value::String(Rc::new(
                crate::runtime_policy::get().summary(),
            ))))
        }
        "energy_estimate" => {
            if args.len() != 2 {
                return Err(
                    "energy_estimate requires 2 arguments (flops: Int, bytes: Int)".into(),
                );
            }
            let to_i64 = |v: &Value, which: &str| -> Result<i64, String> {
                match v {
                    Value::Int(n) => Ok(*n),
                    Value::Float(f) => Ok(*f as i64),
                    other => Err(format!(
                        "energy_estimate {which} must be Int or Float, got {}",
                        other.type_name()
                    )),
                }
            };
            let flops = to_i64(&args[0], "flops")?;
            let bytes = to_i64(&args[1], "bytes")?;
            Ok(Some(Value::Float(
                crate::runtime_policy::energy_estimate_joules(flops, bytes),
            )))
        }
        "energy_per_flop" => {
            if !args.is_empty() {
                return Err("energy_per_flop takes no arguments".into());
            }
            Ok(Some(Value::Float(
                crate::runtime_policy::ENERGY_PER_FLOP_JOULES,
            )))
        }
        "energy_per_byte" => {
            if !args.is_empty() {
                return Err("energy_per_byte takes no arguments".into());
            }
            Ok(Some(Value::Float(
                crate::runtime_policy::ENERGY_PER_BYTE_JOULES,
            )))
        }

        // ── Chess RL v2.3 native hot-path kernels (Tier 3) ────────────
        // These replace O(n²) CJC-Lang loops with tight Rust implementations.
        // They must produce **bit-identical** output to the pure-CJC-Lang
        // equivalents for every legal chess position.

        // encode_state_fast(board, side, castling, ep_sq, halfmove) -> Tensor[1,774]
        //
        // Native replacement for the CJC-Lang `encode_state` function.
        // The pure-CJC version calls `arr_set` ~38 times, each copying the
        // entire 774-element array (quadratic). This version fills a
        // pre-allocated buffer in a single pass: O(774).
        //
        // Determinism story: pure arithmetic on integer inputs. No RNG, no
        // FMA, no iteration-order dependence. The output is a fresh tensor
        // with exactly the same f64 values that the CJC-Lang version would
        // produce. Tested via bit-identical parity on ≥100 random boards.
        "encode_state_fast" => {
            if args.len() != 5 {
                return Err(
                    "encode_state_fast requires 5 arguments: board(Array[64]), side(Int), castling(Array[4]), ep_sq(Int), halfmove(Int)"
                        .into(),
                );
            }
            let board = match &args[0] {
                Value::Array(arr) => {
                    if arr.len() != 64 {
                        return Err(format!(
                            "encode_state_fast: board must have 64 elements, got {}",
                            arr.len()
                        ));
                    }
                    let mut b = [0i64; 64];
                    for (i, v) in arr.iter().enumerate() {
                        b[i] = match v {
                            Value::Int(n) => *n,
                            _ => {
                                return Err(format!(
                                    "encode_state_fast: board[{i}] must be Int, got {}",
                                    v.type_name()
                                ))
                            }
                        };
                    }
                    b
                }
                _ => {
                    return Err(format!(
                        "encode_state_fast: board must be Array, got {}",
                        args[0].type_name()
                    ))
                }
            };
            let side = match &args[1] {
                Value::Int(n) => *n,
                _ => {
                    return Err(format!(
                        "encode_state_fast: side must be Int, got {}",
                        args[1].type_name()
                    ))
                }
            };
            let castling = match &args[2] {
                Value::Array(arr) => {
                    if arr.len() != 4 {
                        return Err(format!(
                            "encode_state_fast: castling must have 4 elements, got {}",
                            arr.len()
                        ));
                    }
                    let mut c = [0i64; 4];
                    for (i, v) in arr.iter().enumerate() {
                        c[i] = match v {
                            Value::Int(n) => *n,
                            _ => {
                                return Err(format!(
                                    "encode_state_fast: castling[{i}] must be Int, got {}",
                                    v.type_name()
                                ))
                            }
                        };
                    }
                    c
                }
                _ => {
                    return Err(format!(
                        "encode_state_fast: castling must be Array, got {}",
                        args[2].type_name()
                    ))
                }
            };
            let ep_sq = match &args[3] {
                Value::Int(n) => *n,
                _ => {
                    return Err(format!(
                        "encode_state_fast: ep_sq must be Int, got {}",
                        args[3].type_name()
                    ))
                }
            };
            let halfmove = match &args[4] {
                Value::Int(n) => *n,
                _ => {
                    return Err(format!(
                        "encode_state_fast: halfmove must be Int, got {}",
                        args[4].type_name()
                    ))
                }
            };

            // --- Compute the 774-dim feature vector ---
            let mut data = vec![0.0f64; 774];

            // Helper: feat_sq — flip for black.
            let feat_sq = |sq: i64, s: i64| -> usize {
                if s == 1 {
                    sq as usize
                } else {
                    let r = sq / 8;
                    let f = sq % 8;
                    ((7 - r) * 8 + f) as usize
                }
            };

            // Fill piece planes.
            for i in 0..64 {
                let p = board[i];
                if p != 0 {
                    let abs_p = p.unsigned_abs() as i64;
                    if abs_p < 1 || abs_p > 6 {
                        return Err(format!(
                            "encode_state_fast: invalid piece value {} at square {}",
                            p, i
                        ));
                    }
                    let piece_idx = abs_p - 1; // 0..5
                    let owner = if p > 0 { 1i64 } else { -1i64 };
                    let plane = if owner == side {
                        piece_idx
                    } else {
                        piece_idx + 6
                    };
                    let mapped = feat_sq(i as i64, side);
                    let idx = (plane as usize) * 64 + mapped;
                    data[idx] = 1.0;
                }
            }

            // Castling rights (flipped if black to move).
            let (my_k, my_q, op_k, op_q) = if side == 1 {
                (castling[0], castling[1], castling[2], castling[3])
            } else {
                (castling[2], castling[3], castling[0], castling[1])
            };
            data[768] = my_k as f64;
            data[769] = my_q as f64;
            data[770] = op_k as f64;
            data[771] = op_q as f64;

            // Halfmove clock fraction.
            data[772] = (halfmove as f64) / 100.0;

            // Has en passant target.
            data[773] = if ep_sq >= 0 { 1.0 } else { 0.0 };

            let tensor = Tensor::from_vec(data, &[1, 774]).map_err(|e| format!("{e}"))?;
            Ok(Some(Value::Tensor(tensor)))
        }

        // score_moves_batch(weights_list, feature, legal_move_pairs) -> [scores_tensor, value]
        //
        // Native replacement for the CJC-Lang `score_moves` function.
        // The pure-CJC version loops over legal moves, doing per-move
        // `tensor.get()` + `array_push()` (O(num_moves²) due to COW copies).
        // This version does a single forward pass and gathers scores from
        // the logit tensors by index.
        //
        // Arguments:
        //   weights_list: Array of 11 values [W1, b1, W2, b2, _, Wpf, bpf, Wpt, bpt, Wv, bv]
        //   feature:      Tensor [1, 774]
        //   legal_move_pairs: Array of [from_sq, to_sq, from_sq, to_sq, ...] (flat i64 pairs)
        //   side: Int (1 for white, -1 for black)
        //
        // Returns: Array [scores_tensor([num_moves]), value_f64]
        //
        // Determinism story: uses the same matmul + element-wise ops already
        // in cjc-runtime (Kahan-accumulated, no FMA). The only change is
        // replacing the per-move interpreter loop with a Rust loop over
        // the legal move indices + direct f64 reads from the logit tensors.
        "score_moves_batch" => {
            if args.len() != 4 {
                return Err(
                    "score_moves_batch requires 4 arguments: weights(Array[11]), feature(Tensor[1,774]), legal_moves(Array), side(Int)"
                        .into(),
                );
            }
            // Parse weights.
            let weights = match &args[0] {
                Value::Array(arr) => {
                    if arr.len() < 11 {
                        return Err(format!(
                            "score_moves_batch: weights must have ≥11 elements, got {}",
                            arr.len()
                        ));
                    }
                    arr.clone()
                }
                _ => {
                    return Err(format!(
                        "score_moves_batch: weights must be Array, got {}",
                        args[0].type_name()
                    ))
                }
            };
            let feature = value_to_tensor(&args[1])?;
            let moves = match &args[2] {
                Value::Array(arr) => {
                    let mut mv = Vec::with_capacity(arr.len());
                    for (i, v) in arr.iter().enumerate() {
                        mv.push(match v {
                            Value::Int(n) => *n,
                            _ => {
                                return Err(format!(
                                    "score_moves_batch: legal_moves[{i}] must be Int, got {}",
                                    v.type_name()
                                ))
                            }
                        });
                    }
                    mv
                }
                _ => {
                    return Err(format!(
                        "score_moves_batch: legal_moves must be Array, got {}",
                        args[2].type_name()
                    ))
                }
            };
            let side = match &args[3] {
                Value::Int(n) => *n,
                _ => {
                    return Err(format!(
                        "score_moves_batch: side must be Int, got {}",
                        args[3].type_name()
                    ))
                }
            };

            let num_moves = moves.len() / 2;

            // Extract weight tensors.
            let w1 = value_to_tensor(&weights[0])?;
            let b1 = value_to_tensor(&weights[1])?;
            let w2 = value_to_tensor(&weights[2])?;
            let b2 = value_to_tensor(&weights[3])?;
            // weights[4] is reserved (placeholder 0)
            let wpf = value_to_tensor(&weights[5])?;
            let bpf = value_to_tensor(&weights[6])?;
            let wpt = value_to_tensor(&weights[7])?;
            let bpt = value_to_tensor(&weights[8])?;
            let wv = value_to_tensor(&weights[9])?;
            let bv = value_to_tensor(&weights[10])?;

            // Forward pass: identical to forward_eager in the CJC-Lang PRELUDE.
            // z1 = feature @ W1 + b1
            let z1 = feature.matmul(&w1).map_err(|e| format!("{e}"))?
                .add(&b1).map_err(|e| format!("{e}"))?;
            let h1 = z1.relu();
            // z2 = h1 @ W2 + b2
            let z2 = h1.matmul(&w2).map_err(|e| format!("{e}"))?
                .add(&b2).map_err(|e| format!("{e}"))?;
            let h2 = z2.relu();
            // from_logits = h2 @ Wpf + bpf  [1, 64]
            let from_logits = h2.matmul(&wpf).map_err(|e| format!("{e}"))?
                .add(&bpf).map_err(|e| format!("{e}"))?;
            // to_logits = h2 @ Wpt + bpt  [1, 64]
            let to_logits = h2.matmul(&wpt).map_err(|e| format!("{e}"))?
                .add(&bpt).map_err(|e| format!("{e}"))?;
            // value = tanh(h2 @ Wv + bv)[0, 0]
            let v_pre = h2.matmul(&wv).map_err(|e| format!("{e}"))?
                .add(&bv).map_err(|e| format!("{e}"))?;
            let v_tanh = v_pre.tanh_activation();
            let value = v_tanh.get(&[0, 0]).map_err(|e| format!("{e}"))?;

            // Gather scores for legal moves.
            // feat_sq: flip for black.
            let feat_sq = |sq: i64, s: i64| -> usize {
                if s == 1 {
                    sq as usize
                } else {
                    let r = sq / 8;
                    let f = sq % 8;
                    ((7 - r) * 8 + f) as usize
                }
            };

            let mut scores = Vec::with_capacity(num_moves);
            for i in 0..num_moves {
                let from_sq = moves[i * 2];
                let to_sq = moves[i * 2 + 1];
                let from_mapped = feat_sq(from_sq, side);
                let to_mapped = feat_sq(to_sq, side);
                let fs = from_logits.get(&[0, from_mapped]).map_err(|e| format!("{e}"))?;
                let ts = to_logits.get(&[0, to_mapped]).map_err(|e| format!("{e}"))?;
                scores.push(fs + ts);
            }

            let scores_tensor = Tensor::from_vec(scores, &[num_moves]).map_err(|e| format!("{e}"))?;
            let result = vec![
                Value::Tensor(scores_tensor),
                Value::Float(value),
            ];
            Ok(Some(Value::Array(Rc::new(result))))
        }

        // ── Tensor snap (deterministic binary serialization) ─────────
        "tensor_save" => {
            if args.len() != 2 {
                return Err("tensor_save requires 2 arguments: path, tensor".into());
            }
            let path = match &args[0] {
                Value::String(p) => p.as_str().to_string(),
                _ => return Err("tensor_save: first argument must be String path".into()),
            };
            let tensor = value_to_tensor(&args[1])?;
            let bytes = crate::tensor_snap::encode_one(tensor);
            std::fs::write(&path, &bytes)
                .map_err(|e| format!("tensor_save error: {}", e))?;
            Ok(Some(Value::Void))
        }
        "tensor_load" => {
            if args.len() != 1 {
                return Err("tensor_load requires 1 argument: path".into());
            }
            let path = match &args[0] {
                Value::String(p) => p.as_str().to_string(),
                _ => return Err("tensor_load: argument must be String path".into()),
            };
            let bytes = std::fs::read(&path)
                .map_err(|e| format!("tensor_load error: {}", e))?;
            let tensor = crate::tensor_snap::decode_one(&bytes)
                .map_err(|e| format!("tensor_load error: {}", e))?;
            Ok(Some(Value::Tensor(tensor)))
        }
        "tensor_list_save" => {
            if args.len() != 2 {
                return Err("tensor_list_save requires 2 arguments: path, [tensors]".into());
            }
            let path = match &args[0] {
                Value::String(p) => p.as_str().to_string(),
                _ => return Err("tensor_list_save: first argument must be String path".into()),
            };
            let tensors = match &args[1] {
                Value::Array(arr) => {
                    let mut out = Vec::with_capacity(arr.len());
                    for v in arr.iter() {
                        out.push(value_to_tensor(v)?.clone());
                    }
                    out
                }
                _ => return Err("tensor_list_save: second argument must be Array of Tensors".into()),
            };
            let bytes = crate::tensor_snap::encode_list(&tensors);
            std::fs::write(&path, &bytes)
                .map_err(|e| format!("tensor_list_save error: {}", e))?;
            Ok(Some(Value::Void))
        }
        "tensor_list_load" => {
            if args.len() != 1 {
                return Err("tensor_list_load requires 1 argument: path".into());
            }
            let path = match &args[0] {
                Value::String(p) => p.as_str().to_string(),
                _ => return Err("tensor_list_load: argument must be String path".into()),
            };
            let bytes = std::fs::read(&path)
                .map_err(|e| format!("tensor_list_load error: {}", e))?;
            let tensors = crate::tensor_snap::decode_list(&bytes)
                .map_err(|e| format!("tensor_list_load error: {}", e))?;
            let arr: Vec<Value> = tensors.into_iter().map(Value::Tensor).collect();
            Ok(Some(Value::Array(Rc::new(arr))))
        }
        "tensor_list_hash" => {
            if args.len() != 1 {
                return Err("tensor_list_hash requires 1 argument: [tensors]".into());
            }
            let tensors = match &args[0] {
                Value::Array(arr) => {
                    let mut out = Vec::with_capacity(arr.len());
                    for v in arr.iter() {
                        out.push(value_to_tensor(v)?.clone());
                    }
                    out
                }
                _ => return Err("tensor_list_hash: argument must be Array of Tensors".into()),
            };
            let h = crate::tensor_snap::hash_list(&tensors);
            // Return as a signed i64 so CJC-Lang code can print/compare it
            // without unsigned support. Cast via `as` preserves bit pattern.
            Ok(Some(Value::Int(h as i64)))
        }
        // ── Adam optimizer fused step (Phase B1) ─────────────────────
        // Signature: adam_step(w, g, m, v, lr, b1, b2, eps, t) -> [new_w, new_m, new_v]
        // Applies one bias-corrected Adam update across the whole tensor in
        // native code. Present in cjc-runtime so both cjc-eval and
        // cjc-mir-exec dispatch through the same deterministic path —
        // byte-identical by construction.
        "adam_step" => {
            if args.len() != 9 {
                return Err("adam_step requires 9 arguments: w, g, m, v, lr, b1, b2, eps, t".into());
            }
            let w = value_to_tensor(&args[0])?;
            let g = value_to_tensor(&args[1])?;
            let m = value_to_tensor(&args[2])?;
            let v = value_to_tensor(&args[3])?;
            let lr = match &args[4] {
                Value::Float(f) => *f,
                Value::Int(i) => *i as f64,
                _ => return Err(format!("adam_step lr must be number, got {}", args[4].type_name())),
            };
            let b1 = match &args[5] {
                Value::Float(f) => *f,
                Value::Int(i) => *i as f64,
                _ => return Err(format!("adam_step b1 must be number, got {}", args[5].type_name())),
            };
            let b2 = match &args[6] {
                Value::Float(f) => *f,
                Value::Int(i) => *i as f64,
                _ => return Err(format!("adam_step b2 must be number, got {}", args[6].type_name())),
            };
            let eps = match &args[7] {
                Value::Float(f) => *f,
                Value::Int(i) => *i as f64,
                _ => return Err(format!("adam_step eps must be number, got {}", args[7].type_name())),
            };
            let t = match &args[8] {
                Value::Int(i) => *i,
                Value::Float(f) => *f as i64,
                _ => return Err(format!("adam_step t must be integer, got {}", args[8].type_name())),
            };
            if t < 1 {
                return Err(format!("adam_step t must be >= 1, got {}", t));
            }
            let shape = w.shape();
            if g.shape() != shape || m.shape() != shape || v.shape() != shape {
                return Err(format!(
                    "adam_step: w/g/m/v shapes must match; got w={:?} g={:?} m={:?} v={:?}",
                    shape, g.shape(), m.shape(), v.shape()
                ));
            }
            let shape_vec: Vec<usize> = shape.to_vec();
            let w_flat = w.to_vec();
            let g_flat = g.to_vec();
            let m_flat = m.to_vec();
            let v_flat = v.to_vec();
            let n = w_flat.len();
            // Bias correction computed once.
            let bc1 = 1.0 - b1.det_powf(t as f64);
            let bc2 = 1.0 - b2.det_powf(t as f64);
            let inv_b1 = 1.0 - b1;
            let inv_b2 = 1.0 - b2;
            let mut new_w = Vec::with_capacity(n);
            let mut new_m = Vec::with_capacity(n);
            let mut new_v = Vec::with_capacity(n);
            for i in 0..n {
                let gi = g_flat[i];
                let new_mi = b1 * m_flat[i] + inv_b1 * gi;
                let new_vi = b2 * v_flat[i] + inv_b2 * gi * gi;
                let m_hat = new_mi / bc1;
                let v_hat = new_vi / bc2;
                let new_wi = w_flat[i] - lr * m_hat / (v_hat.sqrt() + eps);
                new_w.push(new_wi);
                new_m.push(new_mi);
                new_v.push(new_vi);
            }
            let new_w_t = Tensor::from_vec(new_w, &shape_vec)
                .map_err(|e| format!("adam_step: {}", e))?;
            let new_m_t = Tensor::from_vec(new_m, &shape_vec)
                .map_err(|e| format!("adam_step: {}", e))?;
            let new_v_t = Tensor::from_vec(new_v, &shape_vec)
                .map_err(|e| format!("adam_step: {}", e))?;
            Ok(Some(Value::Array(Rc::new(vec![
                Value::Tensor(new_w_t),
                Value::Tensor(new_m_t),
                Value::Tensor(new_v_t),
            ]))))
        }
        // ── TidyView Phase 1: Data I/O builtins ──────────────────────
        "dir_list" => {
            if args.len() != 1 { return Err("dir_list requires 1 argument (path)".into()); }
            match &args[0] {
                Value::String(path) => {
                    let entries = std::fs::read_dir(path.as_str())
                        .map_err(|e| format!("dir_list error: {}", e))?;
                    // Collect into BTreeSet for deterministic ordering
                    let mut sorted = std::collections::BTreeSet::new();
                    for entry in entries {
                        let entry = entry.map_err(|e| format!("dir_list error: {}", e))?;
                        let name = entry.file_name().to_string_lossy().to_string();
                        sorted.insert(name);
                    }
                    let values: Vec<Value> = sorted
                        .into_iter()
                        .map(|s| Value::String(Rc::new(s)))
                        .collect();
                    Ok(Some(Value::Array(Rc::new(values))))
                }
                _ => Err(format!("dir_list requires String path, got {}", args[0].type_name())),
            }
        }
        "path_join" => {
            if args.len() != 2 { return Err("path_join requires 2 arguments (base, segment)".into()); }
            match (&args[0], &args[1]) {
                (Value::String(a), Value::String(b)) => {
                    let joined = std::path::Path::new(a.as_str())
                        .join(b.as_str())
                        .to_string_lossy()
                        .to_string();
                    Ok(Some(Value::String(Rc::new(joined))))
                }
                _ => Err(format!(
                    "path_join requires (String, String) arguments, got ({}, {})",
                    args[0].type_name(), args[1].type_name()
                )),
            }
        }

        // ── Window function builtins ──────────────────────────────────
        "window_sum" | "window_mean" | "window_min" | "window_max" => {
            if args.len() != 2 {
                return Err(format!("{name} requires 2 arguments (array, window_size)"));
            }
            let data = value_to_f64_vec(&args[0])?;
            let ws = match &args[1] {
                Value::Int(i) => {
                    if *i < 0 {
                        return Err(format!("{name}: window_size must be non-negative, got {i}"));
                    }
                    *i as usize
                }
                _ => return Err(format!("{name} requires Int window_size, got {}", args[1].type_name())),
            };
            let result = match name {
                "window_sum" => crate::window::window_sum(&data, ws),
                "window_mean" => crate::window::window_mean(&data, ws),
                "window_min" => crate::window::window_min(&data, ws),
                "window_max" => crate::window::window_max(&data, ws),
                _ => unreachable!(),
            };
            let values: Vec<Value> = result.into_iter().map(Value::Float).collect();
            Ok(Some(Value::Array(Rc::new(values))))
        }

        // ── Stats builtins ───────────────────────────────────────────
        "mean" => {
            if args.len() != 1 { return Err("mean requires 1 argument".into()); }
            let data = value_to_f64_vec(&args[0])?;
            if data.is_empty() { return Err("mean: empty data".into()); }
            Ok(Some(Value::Float(crate::accumulator::binned_sum_f64(&data) / data.len() as f64)))
        }
        "sum" => {
            if args.len() != 1 { return Err("sum requires 1 argument".into()); }
            Ok(Some(sum(&args[0]).map_err(|e| format!("sum: {e}"))?))
        }
        "variance" => {
            if args.len() != 1 { return Err("variance requires 1 argument".into()); }
            let data = value_to_f64_vec(&args[0])?;
            Ok(Some(Value::Float(crate::stats::variance(&data)?)))
        }
        "sd" => {
            if args.len() != 1 { return Err("sd requires 1 argument".into()); }
            let data = value_to_f64_vec(&args[0])?;
            Ok(Some(Value::Float(crate::stats::sd(&data)?)))
        }
        "se" => {
            if args.len() != 1 { return Err("se requires 1 argument".into()); }
            let data = value_to_f64_vec(&args[0])?;
            Ok(Some(Value::Float(crate::stats::se(&data)?)))
        }
        "median" => {
            if args.len() != 1 { return Err("median requires 1 argument".into()); }
            let data = value_to_f64_vec(&args[0])?;
            Ok(Some(Value::Float(crate::stats::median(&data)?)))
        }
        "quantile" => {
            if args.len() != 2 { return Err("quantile requires 2 arguments".into()); }
            let data = value_to_f64_vec(&args[0])?;
            let p = match &args[1] {
                Value::Float(f) => *f,
                Value::Int(i) => *i as f64,
                _ => return Err("quantile: p must be a number".into()),
            };
            Ok(Some(Value::Float(crate::stats::quantile(&data, p)?)))
        }
        // ── Bastion primitives ──────────────────────────────────────
        "nth_element" => {
            if args.len() != 2 { return Err("nth_element requires 2 arguments: data, k".into()); }
            let data = value_to_f64_vec(&args[0])?;
            let k = value_to_usize(&args[1])?;
            Ok(Some(Value::Float(crate::stats::nth_element_copy(&data, k)?)))
        }
        "median_fast" => {
            if args.len() != 1 { return Err("median_fast requires 1 argument".into()); }
            let data = value_to_f64_vec(&args[0])?;
            Ok(Some(Value::Float(crate::stats::median_fast(&data)?)))
        }
        "quantile_fast" => {
            if args.len() != 2 { return Err("quantile_fast requires 2 arguments: data, p".into()); }
            let data = value_to_f64_vec(&args[0])?;
            let p = match &args[1] {
                Value::Float(f) => *f,
                Value::Int(i) => *i as f64,
                _ => return Err("quantile_fast: p must be a number".into()),
            };
            Ok(Some(Value::Float(crate::stats::quantile_fast(&data, p)?)))
        }
        "filter_mask" => {
            if args.len() != 2 { return Err("filter_mask requires 2 arguments: data, mask".into()); }
            let data = value_to_f64_vec(&args[0])?;
            let mask: Vec<bool> = match &args[1] {
                Value::Array(arr) => arr.iter().map(|v| match v {
                    Value::Bool(b) => Ok(*b),
                    Value::Int(i) => Ok(*i != 0),
                    _ => Err("filter_mask: mask must be array of bools".to_string()),
                }).collect::<Result<Vec<_>, _>>()?,
                _ => return Err("filter_mask: mask must be an array".into()),
            };
            let result = crate::stats::filter_mask(&data, &mask)?;
            let values: Vec<Value> = result.into_iter().map(Value::Float).collect();
            Ok(Some(Value::Array(Rc::new(values))))
        }
        "erf" => {
            if args.len() != 1 { return Err("erf requires 1 argument".into()); }
            let x = match &args[0] {
                Value::Float(f) => *f,
                Value::Int(i) => *i as f64,
                _ => return Err("erf requires a number".into()),
            };
            Ok(Some(Value::Float(crate::distributions::erf(x))))
        }
        "erfc" => {
            if args.len() != 1 { return Err("erfc requires 1 argument".into()); }
            let x = match &args[0] {
                Value::Float(f) => *f,
                Value::Int(i) => *i as f64,
                _ => return Err("erfc requires a number".into()),
            };
            Ok(Some(Value::Float(crate::distributions::erfc(x))))
        }
        "iqr" => {
            if args.len() != 1 { return Err("iqr requires 1 argument".into()); }
            let data = value_to_f64_vec(&args[0])?;
            Ok(Some(Value::Float(crate::stats::iqr(&data)?)))
        }
        "skewness" => {
            if args.len() != 1 { return Err("skewness requires 1 argument".into()); }
            let data = value_to_f64_vec(&args[0])?;
            Ok(Some(Value::Float(crate::stats::skewness(&data)?)))
        }
        "kurtosis" => {
            if args.len() != 1 { return Err("kurtosis requires 1 argument".into()); }
            let data = value_to_f64_vec(&args[0])?;
            Ok(Some(Value::Float(crate::stats::kurtosis(&data)?)))
        }
        "z_score" => {
            if args.len() != 1 { return Err("z_score requires 1 argument".into()); }
            let data = value_to_f64_vec(&args[0])?;
            let result = crate::stats::z_score(&data)?;
            let values: Vec<Value> = result.into_iter().map(Value::Float).collect();
            Ok(Some(Value::Array(Rc::new(values))))
        }
        "standardize" => {
            if args.len() != 1 { return Err("standardize requires 1 argument".into()); }
            let data = value_to_f64_vec(&args[0])?;
            let result = crate::stats::standardize(&data)?;
            let values: Vec<Value> = result.into_iter().map(Value::Float).collect();
            Ok(Some(Value::Array(Rc::new(values))))
        }
        "n_distinct" => {
            if args.len() != 1 { return Err("n_distinct requires 1 argument".into()); }
            let data = value_to_f64_vec(&args[0])?;
            Ok(Some(Value::Int(crate::stats::n_distinct(&data) as i64)))
        }
        // ── Correlation builtins ─────────────────────────────────────
        "cor" => {
            if args.len() != 2 { return Err("cor requires 2 arguments".into()); }
            let x = value_to_f64_vec(&args[0])?;
            let y = value_to_f64_vec(&args[1])?;
            Ok(Some(Value::Float(crate::stats::cor(&x, &y)?)))
        }
        "cov" => {
            if args.len() != 2 { return Err("cov requires 2 arguments".into()); }
            let x = value_to_f64_vec(&args[0])?;
            let y = value_to_f64_vec(&args[1])?;
            Ok(Some(Value::Float(crate::stats::cov(&x, &y)?)))
        }
        // ── Philox keys (Phase 1 step 5) ────────────────────────────
        // Counter-based randomness with explicit keys: every result is a
        // pure function of the arguments, so these need no executor state
        // and give the same bits in any order or on any worker. A key is
        // an Int (two 32-bit words, see `cjc_repro::philox::Key::to_i64`).
        "rng_key" => {
            if args.len() != 1 { return Err("rng_key requires 1 argument: seed".into()); }
            let seed = match &args[0] {
                Value::Int(i) => *i as u64,
                v => return Err(format!("rng_key: seed must be Int, got {}", v.type_name())),
            };
            Ok(Some(Value::Int(cjc_repro::philox::Key::from_seed(seed).to_i64())))
        }
        "rng_split" => {
            if args.len() != 2 { return Err("rng_split requires 2 arguments: key, n".into()); }
            let key = philox_key_arg("rng_split", &args[0])?;
            let n = value_to_usize(&args[1])?;
            let keys: Vec<Value> = key.split(n).into_iter().map(|k| Value::Int(k.to_i64())).collect();
            Ok(Some(Value::Array(Rc::new(keys))))
        }
        "rng_fold_in" => {
            if args.len() != 2 { return Err("rng_fold_in requires 2 arguments: key, data".into()); }
            let key = philox_key_arg("rng_fold_in", &args[0])?;
            let data = match &args[1] {
                Value::Int(i) => *i as u64,
                v => return Err(format!("rng_fold_in: data must be Int, got {}", v.type_name())),
            };
            Ok(Some(Value::Int(key.fold_in(data).to_i64())))
        }
        "rng_uniform" | "rng_normal" => {
            if args.len() != 2 { return Err(format!("{name} requires 2 arguments: key, shape")); }
            let key = philox_key_arg(name, &args[0])?;
            let shape = value_to_shape(&args[1])?;
            let total = shape
                .iter()
                .try_fold(1usize, |a, &d| a.checked_mul(d))
                .ok_or_else(|| format!("{name}: shape {shape:?} overflows"))?;
            let mut data = vec![0.0; total];
            if name == "rng_uniform" {
                key.fill_uniform_f64(0, &mut data);
            } else {
                key.fill_normal_f64(0, &mut data);
            }
            Ok(Some(Value::Tensor(Tensor::from_vec(data, &shape).map_err(|e| format!("{name}: {e}"))?)))
        }
        // ── Distribution builtins ────────────────────────────────────
        "normal_cdf" => {
            if args.len() != 1 { return Err("normal_cdf requires 1 argument".into()); }
            let x = match &args[0] {
                Value::Float(f) => *f,
                Value::Int(i) => *i as f64,
                _ => return Err("normal_cdf requires a number".into()),
            };
            Ok(Some(Value::Float(crate::distributions::normal_cdf(x))))
        }
        "normal_pdf" => {
            if args.len() != 1 { return Err("normal_pdf requires 1 argument".into()); }
            let x = match &args[0] {
                Value::Float(f) => *f,
                Value::Int(i) => *i as f64,
                _ => return Err("normal_pdf requires a number".into()),
            };
            Ok(Some(Value::Float(crate::distributions::normal_pdf(x))))
        }
        "normal_ppf" => {
            if args.len() != 1 { return Err("normal_ppf requires 1 argument".into()); }
            let p = match &args[0] {
                Value::Float(f) => *f,
                Value::Int(i) => *i as f64,
                _ => return Err("normal_ppf requires a number".into()),
            };
            Ok(Some(Value::Float(crate::distributions::normal_ppf(p)?)))
        }
        "t_cdf" => {
            if args.len() != 2 { return Err("t_cdf requires 2 arguments (x, df)".into()); }
            let x = match &args[0] { Value::Float(f) => *f, Value::Int(i) => *i as f64, _ => return Err("t_cdf: x must be a number".into()) };
            let df = match &args[1] { Value::Float(f) => *f, Value::Int(i) => *i as f64, _ => return Err("t_cdf: df must be a number".into()) };
            Ok(Some(Value::Float(crate::distributions::t_cdf(x, df))))
        }
        "chi2_cdf" => {
            if args.len() != 2 { return Err("chi2_cdf requires 2 arguments (x, df)".into()); }
            let x = match &args[0] { Value::Float(f) => *f, Value::Int(i) => *i as f64, _ => return Err("chi2_cdf: x must be a number".into()) };
            let df = match &args[1] { Value::Float(f) => *f, Value::Int(i) => *i as f64, _ => return Err("chi2_cdf: df must be a number".into()) };
            Ok(Some(Value::Float(crate::distributions::chi2_cdf(x, df))))
        }
        "f_cdf" => {
            if args.len() != 3 { return Err("f_cdf requires 3 arguments (x, df1, df2)".into()); }
            let x = match &args[0] { Value::Float(f) => *f, Value::Int(i) => *i as f64, _ => return Err("f_cdf: x must be a number".into()) };
            let df1 = match &args[1] { Value::Float(f) => *f, Value::Int(i) => *i as f64, _ => return Err("f_cdf: df1 must be a number".into()) };
            let df2 = match &args[2] { Value::Float(f) => *f, Value::Int(i) => *i as f64, _ => return Err("f_cdf: df2 must be a number".into()) };
            Ok(Some(Value::Float(crate::distributions::f_cdf(x, df1, df2))))
        }
        // Upper tails, accurate where `1.0 - chi2_cdf(..)` would round to 0 (journal 0042).
        "chi2_sf" => {
            if args.len() != 2 { return Err("chi2_sf requires 2 arguments (x, df)".into()); }
            let x = match &args[0] { Value::Float(f) => *f, Value::Int(i) => *i as f64, _ => return Err("chi2_sf: x must be a number".into()) };
            let df = match &args[1] { Value::Float(f) => *f, Value::Int(i) => *i as f64, _ => return Err("chi2_sf: df must be a number".into()) };
            Ok(Some(Value::Float(crate::distributions::chi2_sf(x, df))))
        }
        "f_sf" => {
            if args.len() != 3 { return Err("f_sf requires 3 arguments (x, df1, df2)".into()); }
            let x = match &args[0] { Value::Float(f) => *f, Value::Int(i) => *i as f64, _ => return Err("f_sf: x must be a number".into()) };
            let df1 = match &args[1] { Value::Float(f) => *f, Value::Int(i) => *i as f64, _ => return Err("f_sf: df1 must be a number".into()) };
            let df2 = match &args[2] { Value::Float(f) => *f, Value::Int(i) => *i as f64, _ => return Err("f_sf: df2 must be a number".into()) };
            Ok(Some(Value::Float(crate::distributions::f_sf(x, df1, df2))))
        }
        // ── Hypothesis test builtins ─────────────────────────────────
        "t_test" => {
            if args.len() != 2 { return Err("t_test requires 2 arguments (data, mu)".into()); }
            let data = value_to_f64_vec(&args[0])?;
            let mu = match &args[1] { Value::Float(f) => *f, Value::Int(i) => *i as f64, _ => return Err("t_test: mu must be a number".into()) };
            let r = crate::hypothesis::t_test(&data, mu)?;
            let mut fields = std::collections::BTreeMap::new();
            fields.insert("t_statistic".into(), Value::Float(r.t_statistic));
            fields.insert("p_value".into(), Value::Float(r.p_value));
            fields.insert("df".into(), Value::Float(r.df));
            fields.insert("mean".into(), Value::Float(r.mean));
            fields.insert("se".into(), Value::Float(r.se));
            Ok(Some(Value::Struct { name: "TTestResult".into(), fields }))
        }
        "t_test_two_sample" => {
            if args.len() != 2 { return Err("t_test_two_sample requires 2 arguments".into()); }
            let x = value_to_f64_vec(&args[0])?;
            let y = value_to_f64_vec(&args[1])?;
            let r = crate::hypothesis::t_test_two_sample(&x, &y)?;
            let mut fields = std::collections::BTreeMap::new();
            fields.insert("t_statistic".into(), Value::Float(r.t_statistic));
            fields.insert("p_value".into(), Value::Float(r.p_value));
            fields.insert("df".into(), Value::Float(r.df));
            Ok(Some(Value::Struct { name: "TTestResult".into(), fields }))
        }
        "chi_squared_test" => {
            if args.len() != 2 { return Err("chi_squared_test requires 2 arguments".into()); }
            let obs = value_to_f64_vec(&args[0])?;
            let exp = value_to_f64_vec(&args[1])?;
            let r = crate::hypothesis::chi_squared_test(&obs, &exp)?;
            let mut fields = std::collections::BTreeMap::new();
            fields.insert("chi2".into(), Value::Float(r.chi2));
            fields.insert("p_value".into(), Value::Float(r.p_value));
            fields.insert("df".into(), Value::Float(r.df));
            Ok(Some(Value::Struct { name: "ChiSquaredResult".into(), fields }))
        }
        // ── Linalg builtins ──────────────────────────────────────────
        "det" => {
            if args.len() != 1 { return Err("det requires 1 Tensor argument".into()); }
            let t = value_to_tensor(&args[0])?;
            Ok(Some(Value::Float(t.det().map_err(|e| format!("{e}"))?)))
        }
        "solve" => {
            if args.len() != 2 { return Err("solve requires 2 Tensor arguments".into()); }
            let a = value_to_tensor(&args[0])?;
            let b = value_to_tensor(&args[1])?;
            Ok(Some(Value::Tensor(a.solve(b).map_err(|e| format!("{e}"))?)))
        }
        "lstsq" => {
            if args.len() != 2 { return Err("lstsq requires 2 Tensor arguments".into()); }
            let a = value_to_tensor(&args[0])?;
            let b = value_to_tensor(&args[1])?;
            Ok(Some(Value::Tensor(a.lstsq(b).map_err(|e| format!("{e}"))?)))
        }
        "trace" => {
            if args.len() != 1 { return Err("trace requires 1 Tensor argument".into()); }
            let t = value_to_tensor(&args[0])?;
            Ok(Some(Value::Float(t.trace().map_err(|e| format!("{e}"))?)))
        }
        "norm_frobenius" => {
            if args.len() != 1 { return Err("norm_frobenius requires 1 Tensor argument".into()); }
            let t = value_to_tensor(&args[0])?;
            Ok(Some(Value::Float(t.norm_frobenius().map_err(|e| format!("{e}"))?)))
        }
        "eigh" => {
            if args.len() != 1 { return Err("eigh requires 1 Tensor argument".into()); }
            let t = value_to_tensor(&args[0])?;
            let (vals, vecs) = t.eigh().map_err(|e| format!("{e}"))?;
            let val_values: Vec<Value> = vals.into_iter().map(Value::Float).collect();
            Ok(Some(Value::Tuple(Rc::new(vec![
                Value::Array(Rc::new(val_values)),
                Value::Tensor(vecs),
            ]))))
        }
        "matrix_rank" => {
            if args.len() != 1 { return Err("matrix_rank requires 1 Tensor argument".into()); }
            let t = value_to_tensor(&args[0])?;
            Ok(Some(Value::Int(t.matrix_rank().map_err(|e| format!("{e}"))? as i64)))
        }
        "kron" => {
            if args.len() != 2 { return Err("kron requires 2 Tensor arguments".into()); }
            let a = value_to_tensor(&args[0])?;
            let b = value_to_tensor(&args[1])?;
            Ok(Some(Value::Tensor(a.kron(b).map_err(|e| format!("{e}"))?)))
        }
        // ── ML builtins ──────────────────────────────────────────────
        "mse_loss" => {
            if args.len() != 2 { return Err("mse_loss requires 2 arguments".into()); }
            let pred = value_to_f64_vec(&args[0])?;
            let target = value_to_f64_vec(&args[1])?;
            Ok(Some(Value::Float(crate::ml::mse_loss(&pred, &target)?)))
        }
        "cross_entropy_loss" => {
            if args.len() != 2 { return Err("cross_entropy_loss requires 2 arguments".into()); }
            let pred = value_to_f64_vec(&args[0])?;
            let target = value_to_f64_vec(&args[1])?;
            Ok(Some(Value::Float(crate::ml::cross_entropy_loss(&pred, &target)?)))
        }
        "huber_loss" => {
            if args.len() != 3 { return Err("huber_loss requires 3 arguments".into()); }
            let pred = value_to_f64_vec(&args[0])?;
            let target = value_to_f64_vec(&args[1])?;
            let delta = match &args[2] { Value::Float(f) => *f, Value::Int(i) => *i as f64, _ => return Err("huber_loss: delta must be a number".into()) };
            Ok(Some(Value::Float(crate::ml::huber_loss(&pred, &target, delta)?)))
        }
        // ── Cumulative builtins ──────────────────────────────────────
        "cumsum" => {
            if args.len() != 1 { return Err("cumsum requires 1 argument".into()); }
            let data = value_to_f64_vec(&args[0])?;
            let result = crate::stats::cumsum(&data);
            let values: Vec<Value> = result.into_iter().map(Value::Float).collect();
            Ok(Some(Value::Array(Rc::new(values))))
        }
        "cumprod" => {
            if args.len() != 1 { return Err("cumprod requires 1 argument".into()); }
            let data = value_to_f64_vec(&args[0])?;
            let result = crate::stats::cumprod(&data);
            let values: Vec<Value> = result.into_iter().map(Value::Float).collect();
            Ok(Some(Value::Array(Rc::new(values))))
        }
        "cummax" => {
            if args.len() != 1 { return Err("cummax requires 1 argument".into()); }
            let data = value_to_f64_vec(&args[0])?;
            let result = crate::stats::cummax(&data);
            let values: Vec<Value> = result.into_iter().map(Value::Float).collect();
            Ok(Some(Value::Array(Rc::new(values))))
        }
        "cummin" => {
            if args.len() != 1 { return Err("cummin requires 1 argument".into()); }
            let data = value_to_f64_vec(&args[0])?;
            let result = crate::stats::cummin(&data);
            let values: Vec<Value> = result.into_iter().map(Value::Float).collect();
            Ok(Some(Value::Array(Rc::new(values))))
        }
        "lag" => {
            if args.len() != 2 { return Err("lag requires 2 arguments".into()); }
            let data = value_to_f64_vec(&args[0])?;
            let n = value_to_usize(&args[1])?;
            let result = crate::stats::lag(&data, n);
            let values: Vec<Value> = result.into_iter().map(Value::Float).collect();
            Ok(Some(Value::Array(Rc::new(values))))
        }
        "lead" => {
            if args.len() != 2 { return Err("lead requires 2 arguments".into()); }
            let data = value_to_f64_vec(&args[0])?;
            let n = value_to_usize(&args[1])?;
            let result = crate::stats::lead(&data, n);
            let values: Vec<Value> = result.into_iter().map(Value::Float).collect();
            Ok(Some(Value::Array(Rc::new(values))))
        }
        "rank" => {
            if args.len() != 1 { return Err("rank requires 1 argument".into()); }
            let data = value_to_f64_vec(&args[0])?;
            let result = crate::stats::rank(&data);
            let values: Vec<Value> = result.into_iter().map(Value::Float).collect();
            Ok(Some(Value::Array(Rc::new(values))))
        }
        "dense_rank" => {
            if args.len() != 1 { return Err("dense_rank requires 1 argument".into()); }
            let data = value_to_f64_vec(&args[0])?;
            let result = crate::stats::dense_rank(&data);
            let values: Vec<Value> = result.into_iter().map(Value::Float).collect();
            Ok(Some(Value::Array(Rc::new(values))))
        }
        "histogram" => {
            if args.len() != 2 { return Err("histogram requires 2 arguments".into()); }
            let data = value_to_f64_vec(&args[0])?;
            let n_bins = value_to_usize(&args[1])?;
            let (edges, counts) = crate::stats::histogram(&data, n_bins)?;
            let edge_values: Vec<Value> = edges.into_iter().map(Value::Float).collect();
            let count_values: Vec<Value> = counts.into_iter().map(|c| Value::Int(c as i64)).collect();
            Ok(Some(Value::Tuple(Rc::new(vec![
                Value::Array(Rc::new(edge_values)),
                Value::Array(Rc::new(count_values)),
            ]))))
        }
        // ── Additional stats builtins ───────────────────────────────
        "sample_variance" => {
            if args.len() != 1 { return Err("sample_variance requires 1 argument".into()); }
            let data = value_to_f64_vec(&args[0])?;
            Ok(Some(Value::Float(crate::stats::sample_variance(&data)?)))
        }
        "sample_sd" => {
            if args.len() != 1 { return Err("sample_sd requires 1 argument".into()); }
            let data = value_to_f64_vec(&args[0])?;
            Ok(Some(Value::Float(crate::stats::sample_sd(&data)?)))
        }
        "sample_cov" => {
            if args.len() != 2 { return Err("sample_cov requires 2 arguments".into()); }
            let x = value_to_f64_vec(&args[0])?;
            let y = value_to_f64_vec(&args[1])?;
            Ok(Some(Value::Float(crate::stats::sample_cov(&x, &y)?)))
        }
        "row_number" => {
            if args.len() != 1 { return Err("row_number requires 1 argument".into()); }
            let data = value_to_f64_vec(&args[0])?;
            let result = crate::stats::row_number(&data);
            let values: Vec<Value> = result.into_iter().map(Value::Float).collect();
            Ok(Some(Value::Array(Rc::new(values))))
        }
        // ── Distribution PPF builtins ───────────────────────────────
        "t_ppf" => {
            if args.len() != 2 { return Err("t_ppf requires 2 arguments (p, df)".into()); }
            let p = match &args[0] { Value::Float(f) => *f, Value::Int(i) => *i as f64, _ => return Err("t_ppf: p must be a number".into()) };
            let df = match &args[1] { Value::Float(f) => *f, Value::Int(i) => *i as f64, _ => return Err("t_ppf: df must be a number".into()) };
            Ok(Some(Value::Float(crate::distributions::t_ppf(p, df)?)))
        }
        "chi2_ppf" => {
            if args.len() != 2 { return Err("chi2_ppf requires 2 arguments (p, df)".into()); }
            let p = match &args[0] { Value::Float(f) => *f, Value::Int(i) => *i as f64, _ => return Err("chi2_ppf: p must be a number".into()) };
            let df = match &args[1] { Value::Float(f) => *f, Value::Int(i) => *i as f64, _ => return Err("chi2_ppf: df must be a number".into()) };
            Ok(Some(Value::Float(crate::distributions::chi2_ppf(p, df)?)))
        }
        "f_ppf" => {
            if args.len() != 3 { return Err("f_ppf requires 3 arguments (p, df1, df2)".into()); }
            let p = match &args[0] { Value::Float(f) => *f, Value::Int(i) => *i as f64, _ => return Err("f_ppf: p must be a number".into()) };
            let df1 = match &args[1] { Value::Float(f) => *f, Value::Int(i) => *i as f64, _ => return Err("f_ppf: df1 must be a number".into()) };
            let df2 = match &args[2] { Value::Float(f) => *f, Value::Int(i) => *i as f64, _ => return Err("f_ppf: df2 must be a number".into()) };
            Ok(Some(Value::Float(crate::distributions::f_ppf(p, df1, df2)?)))
        }
        // ── Discrete distribution builtins ──────────────────────────
        "binomial_pmf" => {
            if args.len() != 3 { return Err("binomial_pmf requires 3 arguments (k, n, p)".into()); }
            let k = value_to_usize(&args[0])? as u64;
            let n = value_to_usize(&args[1])? as u64;
            let p = match &args[2] { Value::Float(f) => *f, Value::Int(i) => *i as f64, _ => return Err("binomial_pmf: p must be a number".into()) };
            Ok(Some(Value::Float(crate::distributions::binomial_pmf(k, n, p))))
        }
        "binomial_cdf" => {
            if args.len() != 3 { return Err("binomial_cdf requires 3 arguments (k, n, p)".into()); }
            let k = value_to_usize(&args[0])? as u64;
            let n = value_to_usize(&args[1])? as u64;
            let p = match &args[2] { Value::Float(f) => *f, Value::Int(i) => *i as f64, _ => return Err("binomial_cdf: p must be a number".into()) };
            Ok(Some(Value::Float(crate::distributions::binomial_cdf(k, n, p))))
        }
        "poisson_pmf" => {
            if args.len() != 2 { return Err("poisson_pmf requires 2 arguments (k, lambda)".into()); }
            let k = value_to_usize(&args[0])? as u64;
            let lambda = match &args[1] { Value::Float(f) => *f, Value::Int(i) => *i as f64, _ => return Err("poisson_pmf: lambda must be a number".into()) };
            Ok(Some(Value::Float(crate::distributions::poisson_pmf(k, lambda))))
        }
        "poisson_cdf" => {
            if args.len() != 2 { return Err("poisson_cdf requires 2 arguments (k, lambda)".into()); }
            let k = value_to_usize(&args[0])? as u64;
            let lambda = match &args[1] { Value::Float(f) => *f, Value::Int(i) => *i as f64, _ => return Err("poisson_cdf: lambda must be a number".into()) };
            Ok(Some(Value::Float(crate::distributions::poisson_cdf(k, lambda))))
        }
        // ── Hypothesis test builtins (additional) ───────────────────
        "t_test_paired" => {
            if args.len() != 2 { return Err("t_test_paired requires 2 arguments".into()); }
            let x = value_to_f64_vec(&args[0])?;
            let y = value_to_f64_vec(&args[1])?;
            let r = crate::hypothesis::t_test_paired(&x, &y)?;
            let mut fields = std::collections::BTreeMap::new();
            fields.insert("t_statistic".into(), Value::Float(r.t_statistic));
            fields.insert("p_value".into(), Value::Float(r.p_value));
            fields.insert("df".into(), Value::Float(r.df));
            Ok(Some(Value::Struct { name: "TTestResult".into(), fields }))
        }
        "anova_oneway" => {
            if args.len() < 2 { return Err("anova_oneway requires at least 2 group arguments".into()); }
            let mut groups = Vec::new();
            let mut group_vecs = Vec::new();
            for a in args.iter() {
                group_vecs.push(value_to_f64_vec(a)?);
            }
            for gv in &group_vecs {
                groups.push(gv.as_slice());
            }
            let r = crate::hypothesis::anova_oneway(&groups)?;
            let mut fields = std::collections::BTreeMap::new();
            fields.insert("f_statistic".into(), Value::Float(r.f_statistic));
            fields.insert("p_value".into(), Value::Float(r.p_value));
            fields.insert("df_between".into(), Value::Float(r.df_between));
            fields.insert("df_within".into(), Value::Float(r.df_within));
            fields.insert("ss_between".into(), Value::Float(r.ss_between));
            fields.insert("ss_within".into(), Value::Float(r.ss_within));
            Ok(Some(Value::Struct { name: "AnovaResult".into(), fields }))
        }
        "f_test" => {
            if args.len() != 2 { return Err("f_test requires 2 arguments".into()); }
            let x = value_to_f64_vec(&args[0])?;
            let y = value_to_f64_vec(&args[1])?;
            let (f_stat, p_val) = crate::hypothesis::f_test(&x, &y)?;
            let mut fields = std::collections::BTreeMap::new();
            fields.insert("f_statistic".into(), Value::Float(f_stat));
            fields.insert("p_value".into(), Value::Float(p_val));
            Ok(Some(Value::Struct { name: "FTestResult".into(), fields }))
        }
        "lm" => {
            // lm(X, y, n, p) — linear model
            if args.len() != 4 { return Err("lm requires 4 arguments (X_flat, y, n, p)".into()); }
            let x_flat = value_to_f64_vec(&args[0])?;
            let y = value_to_f64_vec(&args[1])?;
            let n = value_to_usize(&args[2])?;
            let p = value_to_usize(&args[3])?;
            let r = crate::hypothesis::lm(&x_flat, &y, n, p)?;
            let coef_values: Vec<Value> = r.coefficients.into_iter().map(Value::Float).collect();
            let se_values: Vec<Value> = r.std_errors.into_iter().map(Value::Float).collect();
            let t_values: Vec<Value> = r.t_values.into_iter().map(Value::Float).collect();
            let p_values: Vec<Value> = r.p_values.into_iter().map(Value::Float).collect();
            let resid_values: Vec<Value> = r.residuals.into_iter().map(Value::Float).collect();
            let mut fields = std::collections::BTreeMap::new();
            fields.insert("coefficients".into(), Value::Array(Rc::new(coef_values)));
            fields.insert("std_errors".into(), Value::Array(Rc::new(se_values)));
            fields.insert("t_values".into(), Value::Array(Rc::new(t_values)));
            fields.insert("p_values".into(), Value::Array(Rc::new(p_values)));
            fields.insert("r_squared".into(), Value::Float(r.r_squared));
            fields.insert("adj_r_squared".into(), Value::Float(r.adj_r_squared));
            fields.insert("residuals".into(), Value::Array(Rc::new(resid_values)));
            fields.insert("f_statistic".into(), Value::Float(r.f_statistic));
            Ok(Some(Value::Struct { name: "LmResult".into(), fields }))
        }
        // ── ML builtins (additional) ────────────────────────────────
        "binary_cross_entropy" => {
            if args.len() != 2 { return Err("binary_cross_entropy requires 2 arguments".into()); }
            let pred = value_to_f64_vec(&args[0])?;
            let target = value_to_f64_vec(&args[1])?;
            Ok(Some(Value::Float(crate::ml::binary_cross_entropy(&pred, &target)?)))
        }
        "hinge_loss" => {
            if args.len() != 2 { return Err("hinge_loss requires 2 arguments".into()); }
            let pred = value_to_f64_vec(&args[0])?;
            let target = value_to_f64_vec(&args[1])?;
            Ok(Some(Value::Float(crate::ml::hinge_loss(&pred, &target)?)))
        }
        "confusion_matrix" => {
            if args.len() != 2 { return Err("confusion_matrix requires 2 arguments".into()); }
            let pred = value_to_f64_vec(&args[0])?;
            let actual = value_to_f64_vec(&args[1])?;
            let pred_bool: Vec<bool> = pred.iter().map(|&x| x > 0.5).collect();
            let actual_bool: Vec<bool> = actual.iter().map(|&x| x > 0.5).collect();
            let cm = crate::ml::confusion_matrix(&pred_bool, &actual_bool);
            let mut fields = std::collections::BTreeMap::new();
            fields.insert("tp".into(), Value::Int(cm.tp as i64));
            fields.insert("fp".into(), Value::Int(cm.fp as i64));
            fields.insert("tn".into(), Value::Int(cm.tn as i64));
            fields.insert("fn_count".into(), Value::Int(cm.fn_count as i64));
            fields.insert("precision".into(), Value::Float(crate::ml::precision(&cm)));
            fields.insert("recall".into(), Value::Float(crate::ml::recall(&cm)));
            fields.insert("f1_score".into(), Value::Float(crate::ml::f1_score(&cm)));
            fields.insert("accuracy".into(), Value::Float(crate::ml::accuracy(&cm)));
            Ok(Some(Value::Struct { name: "ConfusionMatrix".into(), fields }))
        }
        "auc_roc" => {
            if args.len() != 2 { return Err("auc_roc requires 2 arguments (scores, labels)".into()); }
            let scores = value_to_f64_vec(&args[0])?;
            let labels_f = value_to_f64_vec(&args[1])?;
            let labels: Vec<bool> = labels_f.iter().map(|&x| x > 0.5).collect();
            Ok(Some(Value::Float(crate::ml::auc_roc(&scores, &labels)?)))
        }
        // ── Embedding layer ─────────────────────────────────────────
        "embedding" => {
            if args.len() != 2 { return Err("embedding requires 2 arguments (weight, indices)".into()); }
            let weight = value_to_tensor(&args[0])?;
            let indices: Vec<i64> = match &args[1] {
                Value::Array(arr) => arr.iter().map(|v| match v {
                    Value::Int(i) => Ok(*i),
                    _ => Err("embedding: indices must be integers".to_string()),
                }).collect::<Result<Vec<_>, _>>()?,
                Value::Tensor(t) => t.to_vec().iter().map(|f| Ok::<i64, String>(*f as i64)).collect::<Result<Vec<_>, _>>()?,
                _ => return Err("embedding: indices must be an array or tensor".into()),
            };
            let result = crate::ml::embedding(weight, &indices)?;
            Ok(Some(Value::Tensor(result)))
        }
        // ── Deterministic batch indices ─────────────────────────────
        "batch_indices" => {
            if args.len() != 3 { return Err("batch_indices requires 3 arguments (dataset_size, batch_size, seed)".into()); }
            let ds = match &args[0] { Value::Int(i) => *i as usize, _ => return Err("batch_indices: dataset_size must be int".into()) };
            let bs = match &args[1] { Value::Int(i) => *i as usize, _ => return Err("batch_indices: batch_size must be int".into()) };
            let seed = match &args[2] { Value::Int(i) => *i as u64, _ => return Err("batch_indices: seed must be int".into()) };
            let result = crate::ml::batch_indices(ds, bs, seed);
            let arr: Vec<Value> = result.into_iter().map(|(s, e)| {
                Value::Array(Rc::new(vec![Value::Int(s as i64), Value::Int(e as i64)]))
            }).collect();
            Ok(Some(Value::Array(Rc::new(arr))))
        }
        // ── Tensor activation builtins ──────────────────────────────
        "sigmoid" => {
            if args.len() != 1 { return Err("sigmoid requires 1 argument".into()); }
            let t = value_to_tensor(&args[0])?;
            Ok(Some(Value::Tensor(t.sigmoid())))
        }
        "tanh_activation" => {
            if args.len() != 1 { return Err("tanh_activation requires 1 argument".into()); }
            let t = value_to_tensor(&args[0])?;
            Ok(Some(Value::Tensor(t.tanh_activation())))
        }
        "leaky_relu" => {
            if args.len() != 2 { return Err("leaky_relu requires 2 arguments (tensor, alpha)".into()); }
            let t = value_to_tensor(&args[0])?;
            let alpha = match &args[1] { Value::Float(f) => *f, Value::Int(i) => *i as f64, _ => return Err("leaky_relu: alpha must be a number".into()) };
            Ok(Some(Value::Tensor(t.leaky_relu(alpha))))
        }
        "silu" => {
            if args.len() != 1 { return Err("silu requires 1 argument".into()); }
            let t = value_to_tensor(&args[0])?;
            Ok(Some(Value::Tensor(t.silu())))
        }
        "mish" => {
            if args.len() != 1 { return Err("mish requires 1 argument".into()); }
            let t = value_to_tensor(&args[0])?;
            Ok(Some(Value::Tensor(t.mish())))
        }
        // ── relu: scalar + tensor unified ──────────────────────────────
        "relu" => {
            if args.len() != 1 { return Err("relu requires 1 argument".into()); }
            match &args[0] {
                Value::Float(f) => Ok(Some(Value::Float(crate::extremum::relu(*f)))),
                Value::Int(i) => Ok(Some(Value::Int((*i).max(0)))),
                Value::Tensor(t) => Ok(Some(Value::Tensor(t.relu()))),
                _ => Err(format!("relu requires a number or Tensor, got {}", args[0].type_name())),
            }
        }
        // ── reshape: reshape a tensor ──────────────────────────────────
        "reshape" => {
            if args.len() != 2 { return Err("reshape requires 2 arguments (tensor, shape)".into()); }
            let t = value_to_tensor(&args[0])?;
            let shape = value_to_shape(&args[1])?;
            let result = t.reshape(&shape).map_err(|e| format!("{e}"))?;
            Ok(Some(Value::Tensor(result)))
        }
        // ── tensor_slice: slice a tensor along all dims ────────────────
        "tensor_slice" => {
            if args.len() != 3 { return Err("tensor_slice requires 3 arguments (tensor, starts, ends)".into()); }
            let t = value_to_tensor(&args[0])?;
            let starts = value_to_usize_vec(&args[1])?;
            let ends = value_to_usize_vec(&args[2])?;
            if starts.len() != ends.len() {
                return Err("tensor_slice: starts and ends must have same length".into());
            }
            let ranges: Vec<(usize, usize)> = starts.into_iter().zip(ends).collect();
            let result = t.slice(&ranges).map_err(|e| format!("{e}"))?;
            Ok(Some(Value::Tensor(result)))
        }
        // ── slice: slice tensor along one dim ──────────────────────────
        "slice" => {
            if args.len() != 4 { return Err("slice requires 4 arguments (tensor, dim, start, end)".into()); }
            let t = value_to_tensor(&args[0])?;
            let dim = match &args[1] { Value::Int(i) => *i as usize, _ => return Err("slice: dim must be an integer".into()) };
            let start = match &args[2] { Value::Int(i) => *i as usize, _ => return Err("slice: start must be an integer".into()) };
            let end = match &args[3] { Value::Int(i) => *i as usize, _ => return Err("slice: end must be an integer".into()) };
            if dim >= t.ndim() {
                return Err(format!("slice: dim {} out of bounds for tensor with {} dimensions", dim, t.ndim()));
            }
            let mut ranges: Vec<(usize, usize)> = t.shape().iter().map(|&s| (0, s)).collect();
            ranges[dim] = (start, end);
            let result = t.slice(&ranges).map_err(|e| format!("{e}"))?;
            Ok(Some(Value::Tensor(result)))
        }
        "argmax" => {
            if args.len() != 1 { return Err("argmax requires 1 argument".into()); }
            let t = value_to_tensor(&args[0])?;
            if t.len() == 0 { return Err("argmax: the tensor is empty, so it has no largest element".into()); }
            Ok(Some(Value::Int(t.argmax() as i64)))
        }
        "argmin" => {
            if args.len() != 1 { return Err("argmin requires 1 argument".into()); }
            let t = value_to_tensor(&args[0])?;
            if t.len() == 0 { return Err("argmin: the tensor is empty, so it has no smallest element".into()); }
            Ok(Some(Value::Int(t.argmin() as i64)))
        }
        "clamp" => {
            if args.len() != 3 { return Err("clamp requires 3 arguments (tensor, min, max)".into()); }
            let t = value_to_tensor(&args[0])?;
            let min_v = match &args[1] { Value::Float(f) => *f, Value::Int(i) => *i as f64, _ => return Err("clamp: min must be a number".into()) };
            let max_v = match &args[2] { Value::Float(f) => *f, Value::Int(i) => *i as f64, _ => return Err("clamp: max must be a number".into()) };
            Ok(Some(Value::Tensor(t.clamp(min_v, max_v))))
        }
        "one_hot" => {
            if args.len() != 2 { return Err("one_hot requires 2 arguments (indices, depth)".into()); }
            let indices = value_to_usize_vec(&args[0])?;
            let depth = value_to_usize(&args[1])?;
            Ok(Some(Value::Tensor(Tensor::one_hot(&indices, depth).map_err(|e| format!("{e}"))?)))
        }
        // ── FFT builtins ────────────────────────────────────────────
        "rfft" => {
            if args.len() != 1 { return Err("rfft requires 1 argument".into()); }
            let data = value_to_f64_vec(&args[0])?;
            let result = crate::fft::rfft(&data);
            let pairs: Vec<Value> = result.iter().map(|&(re, im)| {
                Value::Tuple(Rc::new(vec![Value::Float(re), Value::Float(im)]))
            }).collect();
            Ok(Some(Value::Array(Rc::new(pairs))))
        }
        "psd" => {
            if args.len() != 1 { return Err("psd requires 1 argument".into()); }
            let data = value_to_f64_vec(&args[0])?;
            let result = crate::fft::psd(&data);
            let values: Vec<Value> = result.into_iter().map(Value::Float).collect();
            Ok(Some(Value::Array(Rc::new(values))))
        }

        // ── B1: Weighted & robust statistics ──────────────────────────
        "weighted_mean" => {
            if args.len() != 2 { return Err("weighted_mean requires 2 arguments".into()); }
            let data = value_to_f64_vec(&args[0])?;
            let weights = value_to_f64_vec(&args[1])?;
            Ok(Some(Value::Float(crate::stats::weighted_mean(&data, &weights)?)))
        }
        "weighted_var" => {
            if args.len() != 2 { return Err("weighted_var requires 2 arguments".into()); }
            let data = value_to_f64_vec(&args[0])?;
            let weights = value_to_f64_vec(&args[1])?;
            Ok(Some(Value::Float(crate::stats::weighted_var(&data, &weights)?)))
        }
        "trimmed_mean" => {
            if args.len() != 2 { return Err("trimmed_mean requires 2 arguments".into()); }
            let data = value_to_f64_vec(&args[0])?;
            let prop = match &args[1] { Value::Float(f) => *f, Value::Int(i) => *i as f64, _ => return Err("trimmed_mean: proportion must be a number".into()) };
            Ok(Some(Value::Float(crate::stats::trimmed_mean(&data, prop)?)))
        }
        "winsorize" => {
            if args.len() != 2 { return Err("winsorize requires 2 arguments".into()); }
            let data = value_to_f64_vec(&args[0])?;
            let prop = match &args[1] { Value::Float(f) => *f, Value::Int(i) => *i as f64, _ => return Err("winsorize: proportion must be a number".into()) };
            let result = crate::stats::winsorize(&data, prop)?;
            let values: Vec<Value> = result.into_iter().map(Value::Float).collect();
            Ok(Some(Value::Array(Rc::new(values))))
        }
        "mad" => {
            if args.len() != 1 { return Err("mad requires 1 argument".into()); }
            let data = value_to_f64_vec(&args[0])?;
            Ok(Some(Value::Float(crate::stats::mad(&data)?)))
        }
        "mode" => {
            if args.len() != 1 { return Err("mode requires 1 argument".into()); }
            let data = value_to_f64_vec(&args[0])?;
            Ok(Some(Value::Float(crate::stats::mode(&data)?)))
        }
        "percentile_rank" => {
            if args.len() != 2 { return Err("percentile_rank requires 2 arguments".into()); }
            let data = value_to_f64_vec(&args[0])?;
            let value = match &args[1] { Value::Float(f) => *f, Value::Int(i) => *i as f64, _ => return Err("percentile_rank: value must be a number".into()) };
            Ok(Some(Value::Float(crate::stats::percentile_rank(&data, value)?)))
        }

        // ── B4: ML training extensions ─────────────────────────────────
        "cat" => {
            if args.len() != 2 { return Err("cat requires 2 arguments (array of tensors, axis)".into()); }
            let tensors_arr = match &args[0] {
                Value::Array(arr) => arr.iter().map(|v| match v {
                    Value::Tensor(t) => Ok(t),
                    _ => Err("cat: first argument must be array of tensors".to_string()),
                }).collect::<Result<Vec<&Tensor>, String>>()?,
                _ => return Err("cat: first argument must be array of tensors".into()),
            };
            let axis = value_to_usize(&args[1])?;
            let refs: Vec<&Tensor> = tensors_arr;
            Ok(Some(Value::Tensor(Tensor::cat(&refs, axis).map_err(|e| format!("{e}"))?)))
        }
        "stack" => {
            if args.len() != 2 { return Err("stack requires 2 arguments (array of tensors, axis)".into()); }
            let tensors_arr = match &args[0] {
                Value::Array(arr) => arr.iter().map(|v| match v {
                    Value::Tensor(t) => Ok(t),
                    _ => Err("stack: first argument must be array of tensors".to_string()),
                }).collect::<Result<Vec<&Tensor>, String>>()?,
                _ => return Err("stack: first argument must be array of tensors".into()),
            };
            let axis = value_to_usize(&args[1])?;
            Ok(Some(Value::Tensor(Tensor::stack(&tensors_arr, axis).map_err(|e| format!("{e}"))?)))
        }
        "topk" => {
            if args.len() != 2 { return Err("topk requires 2 arguments (tensor, k)".into()); }
            let t = value_to_tensor(&args[0])?;
            let k = value_to_usize(&args[1])?;
            let (vals, idxs) = t.topk(k).map_err(|e| format!("{e}"))?;
            let idx_values: Vec<Value> = idxs.into_iter().map(|i| Value::Int(i as i64)).collect();
            Ok(Some(Value::Tuple(Rc::new(vec![Value::Tensor(vals), Value::Array(Rc::new(idx_values))]))))
        }
        "batch_norm" => {
            if args.len() != 6 { return Err("batch_norm requires 6 arguments".into()); }
            let x = value_to_f64_vec(&args[0])?;
            let mean = value_to_f64_vec(&args[1])?;
            let var = value_to_f64_vec(&args[2])?;
            let gamma = value_to_f64_vec(&args[3])?;
            let beta = value_to_f64_vec(&args[4])?;
            let eps = match &args[5] { Value::Float(f) => *f, Value::Int(i) => *i as f64, _ => return Err("batch_norm: eps must be a number".into()) };
            let result = crate::ml::batch_norm(&x, &mean, &var, &gamma, &beta, eps)?;
            let values: Vec<Value> = result.into_iter().map(Value::Float).collect();
            Ok(Some(Value::Array(Rc::new(values))))
        }
        "dropout_mask" => {
            if args.len() != 3 { return Err("dropout_mask requires 3 arguments (n, prob, seed)".into()); }
            let n = value_to_usize(&args[0])?;
            let prob = match &args[1] { Value::Float(f) => *f, Value::Int(i) => *i as f64, _ => return Err("dropout_mask: prob must be a number".into()) };
            let seed = match &args[2] { Value::Int(i) => *i as u64, _ => return Err("dropout_mask: seed must be an integer".into()) };
            let mask = crate::ml::dropout_mask(n, prob, seed);
            let values: Vec<Value> = mask.into_iter().map(Value::Float).collect();
            Ok(Some(Value::Array(Rc::new(values))))
        }
        "lr_step_decay" => {
            if args.len() != 4 { return Err("lr_step_decay requires 4 arguments".into()); }
            let lr = match &args[0] { Value::Float(f) => *f, Value::Int(i) => *i as f64, _ => return Err("lr_step_decay: lr must be a number".into()) };
            let rate = match &args[1] { Value::Float(f) => *f, Value::Int(i) => *i as f64, _ => return Err("lr_step_decay: rate must be a number".into()) };
            let epoch = value_to_usize(&args[2])?;
            let step = value_to_usize(&args[3])?;
            Ok(Some(Value::Float(crate::ml::lr_step_decay(lr, rate, epoch, step))))
        }
        "lr_cosine" => {
            if args.len() != 4 { return Err("lr_cosine requires 4 arguments".into()); }
            let max_lr = match &args[0] { Value::Float(f) => *f, Value::Int(i) => *i as f64, _ => return Err("lr_cosine: max_lr must be a number".into()) };
            let min_lr = match &args[1] { Value::Float(f) => *f, Value::Int(i) => *i as f64, _ => return Err("lr_cosine: min_lr must be a number".into()) };
            let epoch = value_to_usize(&args[2])?;
            let total = value_to_usize(&args[3])?;
            Ok(Some(Value::Float(crate::ml::lr_cosine(max_lr, min_lr, epoch, total))))
        }
        "lr_linear_warmup" => {
            if args.len() != 3 { return Err("lr_linear_warmup requires 3 arguments".into()); }
            let lr = match &args[0] { Value::Float(f) => *f, Value::Int(i) => *i as f64, _ => return Err("lr_linear_warmup: lr must be a number".into()) };
            let epoch = value_to_usize(&args[1])?;
            let warmup = value_to_usize(&args[2])?;
            Ok(Some(Value::Float(crate::ml::lr_linear_warmup(lr, epoch, warmup))))
        }
        "l1_penalty" => {
            if args.len() != 2 { return Err("l1_penalty requires 2 arguments".into()); }
            let params = value_to_f64_vec(&args[0])?;
            let lambda = match &args[1] { Value::Float(f) => *f, Value::Int(i) => *i as f64, _ => return Err("l1_penalty: lambda must be a number".into()) };
            Ok(Some(Value::Float(crate::ml::l1_penalty(&params, lambda))))
        }
        "l2_penalty" => {
            if args.len() != 2 { return Err("l2_penalty requires 2 arguments".into()); }
            let params = value_to_f64_vec(&args[0])?;
            let lambda = match &args[1] { Value::Float(f) => *f, Value::Int(i) => *i as f64, _ => return Err("l2_penalty: lambda must be a number".into()) };
            Ok(Some(Value::Float(crate::ml::l2_penalty(&params, lambda))))
        }

        // ── B3: Linear algebra extensions ─────────────────────────────
        "cond" => {
            if args.len() != 1 { return Err("cond requires 1 Tensor argument".into()); }
            let t = value_to_tensor(&args[0])?;
            Ok(Some(Value::Float(t.cond().map_err(|e| format!("{e}"))?)))
        }
        "norm_1" => {
            if args.len() != 1 { return Err("norm_1 requires 1 Tensor argument".into()); }
            let t = value_to_tensor(&args[0])?;
            Ok(Some(Value::Float(t.norm_1().map_err(|e| format!("{e}"))?)))
        }
        "norm_inf" => {
            if args.len() != 1 { return Err("norm_inf requires 1 Tensor argument".into()); }
            let t = value_to_tensor(&args[0])?;
            Ok(Some(Value::Float(t.norm_inf().map_err(|e| format!("{e}"))?)))
        }
        "schur" => {
            if args.len() != 1 { return Err("schur requires 1 Tensor argument".into()); }
            let t = value_to_tensor(&args[0])?;
            let (q, t_mat) = t.schur().map_err(|e| format!("{e}"))?;
            Ok(Some(Value::Tuple(Rc::new(vec![Value::Tensor(q), Value::Tensor(t_mat)]))))
        }
        "matrix_exp" => {
            if args.len() != 1 { return Err("matrix_exp requires 1 Tensor argument".into()); }
            let t = value_to_tensor(&args[0])?;
            Ok(Some(Value::Tensor(t.matrix_exp().map_err(|e| format!("{e}"))?)))
        }

        // ── B2: Rank correlations & partial correlation ────────────────
        "spearman_cor" => {
            if args.len() != 2 { return Err("spearman_cor requires 2 arguments".into()); }
            let x = value_to_f64_vec(&args[0])?;
            let y = value_to_f64_vec(&args[1])?;
            Ok(Some(Value::Float(crate::stats::spearman_cor(&x, &y)?)))
        }
        "kendall_cor" => {
            if args.len() != 2 { return Err("kendall_cor requires 2 arguments".into()); }
            let x = value_to_f64_vec(&args[0])?;
            let y = value_to_f64_vec(&args[1])?;
            Ok(Some(Value::Float(crate::stats::kendall_cor(&x, &y)?)))
        }
        "partial_cor" => {
            if args.len() != 3 { return Err("partial_cor requires 3 arguments".into()); }
            let x = value_to_f64_vec(&args[0])?;
            let y = value_to_f64_vec(&args[1])?;
            let z = value_to_f64_vec(&args[2])?;
            Ok(Some(Value::Float(crate::stats::partial_cor(&x, &y, &z)?)))
        }
        "cor_ci" => {
            if args.len() != 3 { return Err("cor_ci requires 3 arguments".into()); }
            let x = value_to_f64_vec(&args[0])?;
            let y = value_to_f64_vec(&args[1])?;
            let alpha = match &args[2] { Value::Float(f) => *f, Value::Int(i) => *i as f64, _ => return Err("cor_ci: alpha must be a number".into()) };
            let (lo, hi) = crate::stats::cor_ci(&x, &y, alpha)?;
            Ok(Some(Value::Tuple(Rc::new(vec![Value::Float(lo), Value::Float(hi)]))))
        }

        // ── B6: Advanced FFT & Distributions ─────────────────────────
        "hann" => {
            if args.len() != 1 { return Err("hann requires 1 argument (n)".into()); }
            let n = match &args[0] { Value::Int(i) => *i as usize, _ => return Err("hann: n must be an integer".into()) };
            let w = crate::fft::hann_window(n);
            Ok(Some(Value::Array(Rc::new(w.into_iter().map(Value::Float).collect()))))
        }
        "hamming" => {
            if args.len() != 1 { return Err("hamming requires 1 argument (n)".into()); }
            let n = match &args[0] { Value::Int(i) => *i as usize, _ => return Err("hamming: n must be an integer".into()) };
            let w = crate::fft::hamming_window(n);
            Ok(Some(Value::Array(Rc::new(w.into_iter().map(Value::Float).collect()))))
        }
        "blackman" => {
            if args.len() != 1 { return Err("blackman requires 1 argument (n)".into()); }
            let n = match &args[0] { Value::Int(i) => *i as usize, _ => return Err("blackman: n must be an integer".into()) };
            let w = crate::fft::blackman_window(n);
            Ok(Some(Value::Array(Rc::new(w.into_iter().map(Value::Float).collect()))))
        }
        "fft_arbitrary" => {
            if args.len() != 1 { return Err("fft_arbitrary requires 1 argument (complex array)".into()); }
            let data = value_to_complex_vec(&args[0])?;
            let result = crate::fft::fft_arbitrary(&data);
            let pairs: Vec<Value> = result.iter().map(|&(re, im)| {
                Value::Tuple(Rc::new(vec![Value::Float(re), Value::Float(im)]))
            }).collect();
            Ok(Some(Value::Array(Rc::new(pairs))))
        }
        "fft_2d" => {
            if args.len() != 3 { return Err("fft_2d requires 3 arguments (data, rows, cols)".into()); }
            let data = value_to_complex_vec(&args[0])?;
            let rows = match &args[1] { Value::Int(i) => *i as usize, _ => return Err("fft_2d: rows must be an integer".into()) };
            let cols = match &args[2] { Value::Int(i) => *i as usize, _ => return Err("fft_2d: cols must be an integer".into()) };
            let result = crate::fft::fft_2d(&data, rows, cols)?;
            let pairs: Vec<Value> = result.iter().map(|&(re, im)| {
                Value::Tuple(Rc::new(vec![Value::Float(re), Value::Float(im)]))
            }).collect();
            Ok(Some(Value::Array(Rc::new(pairs))))
        }
        "ifft_2d" => {
            if args.len() != 3 { return Err("ifft_2d requires 3 arguments (data, rows, cols)".into()); }
            let data = value_to_complex_vec(&args[0])?;
            let rows = match &args[1] { Value::Int(i) => *i as usize, _ => return Err("ifft_2d: rows must be an integer".into()) };
            let cols = match &args[2] { Value::Int(i) => *i as usize, _ => return Err("ifft_2d: cols must be an integer".into()) };
            let result = crate::fft::ifft_2d(&data, rows, cols)?;
            let pairs: Vec<Value> = result.iter().map(|&(re, im)| {
                Value::Tuple(Rc::new(vec![Value::Float(re), Value::Float(im)]))
            }).collect();
            Ok(Some(Value::Array(Rc::new(pairs))))
        }
        "beta_pdf" => {
            if args.len() != 3 { return Err("beta_pdf requires 3 arguments (x, a, b)".into()); }
            let x = match &args[0] { Value::Float(f) => *f, Value::Int(i) => *i as f64, _ => return Err("beta_pdf: x must be a number".into()) };
            let a = match &args[1] { Value::Float(f) => *f, Value::Int(i) => *i as f64, _ => return Err("beta_pdf: a must be a number".into()) };
            let b = match &args[2] { Value::Float(f) => *f, Value::Int(i) => *i as f64, _ => return Err("beta_pdf: b must be a number".into()) };
            Ok(Some(Value::Float(crate::distributions::beta_pdf(x, a, b))))
        }
        "beta_cdf" => {
            if args.len() != 3 { return Err("beta_cdf requires 3 arguments (x, a, b)".into()); }
            let x = match &args[0] { Value::Float(f) => *f, Value::Int(i) => *i as f64, _ => return Err("beta_cdf: x must be a number".into()) };
            let a = match &args[1] { Value::Float(f) => *f, Value::Int(i) => *i as f64, _ => return Err("beta_cdf: a must be a number".into()) };
            let b = match &args[2] { Value::Float(f) => *f, Value::Int(i) => *i as f64, _ => return Err("beta_cdf: b must be a number".into()) };
            Ok(Some(Value::Float(crate::distributions::beta_cdf(x, a, b))))
        }
        "gamma_pdf" => {
            if args.len() != 3 { return Err("gamma_pdf requires 3 arguments (x, k, theta)".into()); }
            let x = match &args[0] { Value::Float(f) => *f, Value::Int(i) => *i as f64, _ => return Err("gamma_pdf: x must be a number".into()) };
            let k = match &args[1] { Value::Float(f) => *f, Value::Int(i) => *i as f64, _ => return Err("gamma_pdf: k must be a number".into()) };
            let theta = match &args[2] { Value::Float(f) => *f, Value::Int(i) => *i as f64, _ => return Err("gamma_pdf: theta must be a number".into()) };
            Ok(Some(Value::Float(crate::distributions::gamma_pdf(x, k, theta))))
        }
        "gamma_cdf" => {
            if args.len() != 3 { return Err("gamma_cdf requires 3 arguments (x, k, theta)".into()); }
            let x = match &args[0] { Value::Float(f) => *f, Value::Int(i) => *i as f64, _ => return Err("gamma_cdf: x must be a number".into()) };
            let k = match &args[1] { Value::Float(f) => *f, Value::Int(i) => *i as f64, _ => return Err("gamma_cdf: k must be a number".into()) };
            let theta = match &args[2] { Value::Float(f) => *f, Value::Int(i) => *i as f64, _ => return Err("gamma_cdf: theta must be a number".into()) };
            Ok(Some(Value::Float(crate::distributions::gamma_cdf(x, k, theta))))
        }
        "exp_pdf" => {
            if args.len() != 2 { return Err("exp_pdf requires 2 arguments (x, lambda)".into()); }
            let x = match &args[0] { Value::Float(f) => *f, Value::Int(i) => *i as f64, _ => return Err("exp_pdf: x must be a number".into()) };
            let lambda = match &args[1] { Value::Float(f) => *f, Value::Int(i) => *i as f64, _ => return Err("exp_pdf: lambda must be a number".into()) };
            Ok(Some(Value::Float(crate::distributions::exp_pdf(x, lambda))))
        }
        "exp_cdf" => {
            if args.len() != 2 { return Err("exp_cdf requires 2 arguments (x, lambda)".into()); }
            let x = match &args[0] { Value::Float(f) => *f, Value::Int(i) => *i as f64, _ => return Err("exp_cdf: x must be a number".into()) };
            let lambda = match &args[1] { Value::Float(f) => *f, Value::Int(i) => *i as f64, _ => return Err("exp_cdf: lambda must be a number".into()) };
            Ok(Some(Value::Float(crate::distributions::exp_cdf(x, lambda))))
        }
        "weibull_pdf" => {
            if args.len() != 3 { return Err("weibull_pdf requires 3 arguments (x, k, lambda)".into()); }
            let x = match &args[0] { Value::Float(f) => *f, Value::Int(i) => *i as f64, _ => return Err("weibull_pdf: x must be a number".into()) };
            let k = match &args[1] { Value::Float(f) => *f, Value::Int(i) => *i as f64, _ => return Err("weibull_pdf: k must be a number".into()) };
            let lambda = match &args[2] { Value::Float(f) => *f, Value::Int(i) => *i as f64, _ => return Err("weibull_pdf: lambda must be a number".into()) };
            Ok(Some(Value::Float(crate::distributions::weibull_pdf(x, k, lambda))))
        }
        "weibull_cdf" => {
            if args.len() != 3 { return Err("weibull_cdf requires 3 arguments (x, k, lambda)".into()); }
            let x = match &args[0] { Value::Float(f) => *f, Value::Int(i) => *i as f64, _ => return Err("weibull_cdf: x must be a number".into()) };
            let k = match &args[1] { Value::Float(f) => *f, Value::Int(i) => *i as f64, _ => return Err("weibull_cdf: k must be a number".into()) };
            let lambda = match &args[2] { Value::Float(f) => *f, Value::Int(i) => *i as f64, _ => return Err("weibull_cdf: lambda must be a number".into()) };
            Ok(Some(Value::Float(crate::distributions::weibull_cdf(x, k, lambda))))
        }

        // ── B5: Analyst QoL extensions ─────────────────────────────
        "case_when" => {
            if args.len() != 3 { return Err("case_when requires 3 arguments (conditions, values, default)".into()); }
            let conditions = match &args[0] {
                Value::Array(arr) => arr.iter().map(|v| match v {
                    Value::Bool(b) => Ok(*b),
                    _ => Err("case_when conditions must be booleans".into()),
                }).collect::<Result<Vec<bool>, String>>()?,
                _ => return Err("case_when conditions must be an array".into()),
            };
            let values = match &args[1] {
                Value::Array(arr) => arr.as_ref().clone(),
                _ => return Err("case_when values must be an array".into()),
            };
            if conditions.len() != values.len() {
                return Err("case_when conditions and values must have same length".into());
            }
            for (i, &cond) in conditions.iter().enumerate() {
                if cond { return Ok(Some(values[i].clone())); }
            }
            Ok(Some(args[2].clone())) // default
        }
        "ntile" => {
            if args.len() != 2 { return Err("ntile requires 2 arguments (data, n)".into()); }
            let data = value_to_f64_vec(&args[0])?;
            let n = match &args[1] { Value::Int(i) => *i as usize, _ => return Err("ntile: n must be an integer".into()) };
            let result = crate::stats::ntile(&data, n)?;
            Ok(Some(Value::Array(Rc::new(result.into_iter().map(Value::Float).collect()))))
        }
        "percent_rank" => {
            if args.len() != 1 { return Err("percent_rank requires 1 argument".into()); }
            let data = value_to_f64_vec(&args[0])?;
            let result = crate::stats::percent_rank_fn(&data)?;
            Ok(Some(Value::Array(Rc::new(result.into_iter().map(Value::Float).collect()))))
        }
        "cume_dist" => {
            if args.len() != 1 { return Err("cume_dist requires 1 argument".into()); }
            let data = value_to_f64_vec(&args[0])?;
            let result = crate::stats::cume_dist(&data)?;
            Ok(Some(Value::Array(Rc::new(result.into_iter().map(Value::Float).collect()))))
        }
        "wls" => {
            if args.len() != 5 { return Err("wls requires 5 arguments (X, y, weights, n, p)".into()); }
            let x = value_to_f64_vec(&args[0])?;
            let y = value_to_f64_vec(&args[1])?;
            let w = value_to_f64_vec(&args[2])?;
            let n = match &args[3] { Value::Int(i) => *i as usize, _ => return Err("wls: n must be an integer".into()) };
            let p = match &args[4] { Value::Int(i) => *i as usize, _ => return Err("wls: p must be an integer".into()) };
            let r = crate::hypothesis::wls(&x, &y, &w, n, p)?;
            let fields = std::collections::BTreeMap::from([
                ("coefficients".to_string(), Value::Array(Rc::new(r.coefficients.into_iter().map(Value::Float).collect()))),
                ("r_squared".to_string(), Value::Float(r.r_squared)),
                ("residuals".to_string(), Value::Array(Rc::new(r.residuals.into_iter().map(Value::Float).collect()))),
            ]);
            Ok(Some(Value::Struct { name: "LmResult".to_string(), fields }))
        }

        // ── B7: Non-parametric tests & multiple comparisons ────────
        "tukey_hsd" => {
            let groups: Vec<Vec<f64>> = args.iter()
                .map(|a| value_to_f64_vec(a))
                .collect::<Result<Vec<_>, _>>()?;
            let group_refs: Vec<&[f64]> = groups.iter().map(|g| g.as_slice()).collect();
            let results = crate::hypothesis::tukey_hsd(&group_refs)?;
            let result_values: Vec<Value> = results.iter().map(|pair| {
                let mut fields = std::collections::BTreeMap::new();
                fields.insert("group_i".into(), Value::Int(pair.group_i as i64));
                fields.insert("group_j".into(), Value::Int(pair.group_j as i64));
                fields.insert("mean_diff".into(), Value::Float(pair.mean_diff));
                fields.insert("q_statistic".into(), Value::Float(pair.q_statistic));
                fields.insert("p_value".into(), Value::Float(pair.p_value));
                Value::Struct { name: "TukeyHsdPair".into(), fields }
            }).collect();
            Ok(Some(Value::Array(Rc::new(result_values))))
        }
        "mann_whitney" => {
            if args.len() != 2 { return Err("mann_whitney requires 2 arguments".into()); }
            let x = value_to_f64_vec(&args[0])?;
            let y = value_to_f64_vec(&args[1])?;
            let r = crate::hypothesis::mann_whitney(&x, &y)?;
            let mut fields = std::collections::BTreeMap::new();
            fields.insert("u_statistic".into(), Value::Float(r.u_statistic));
            fields.insert("z_score".into(), Value::Float(r.z_score));
            fields.insert("p_value".into(), Value::Float(r.p_value));
            Ok(Some(Value::Struct { name: "MannWhitneyResult".into(), fields }))
        }
        "kruskal_wallis" => {
            let groups: Vec<Vec<f64>> = args.iter()
                .map(|a| value_to_f64_vec(a))
                .collect::<Result<Vec<_>, _>>()?;
            let group_refs: Vec<&[f64]> = groups.iter().map(|g| g.as_slice()).collect();
            let r = crate::hypothesis::kruskal_wallis(&group_refs)?;
            let mut fields = std::collections::BTreeMap::new();
            fields.insert("h_statistic".into(), Value::Float(r.h_statistic));
            fields.insert("p_value".into(), Value::Float(r.p_value));
            fields.insert("df".into(), Value::Float(r.df));
            Ok(Some(Value::Struct { name: "KruskalWallisResult".into(), fields }))
        }
        "wilcoxon_signed_rank" => {
            if args.len() != 2 { return Err("wilcoxon_signed_rank requires 2 arguments".into()); }
            let x = value_to_f64_vec(&args[0])?;
            let y = value_to_f64_vec(&args[1])?;
            let r = crate::hypothesis::wilcoxon_signed_rank(&x, &y)?;
            let mut fields = std::collections::BTreeMap::new();
            fields.insert("w_statistic".into(), Value::Float(r.w_statistic));
            fields.insert("z_score".into(), Value::Float(r.z_score));
            fields.insert("p_value".into(), Value::Float(r.p_value));
            Ok(Some(Value::Struct { name: "WilcoxonResult".into(), fields }))
        }
        "bonferroni" => {
            if args.len() != 1 { return Err("bonferroni requires 1 argument (p_values array)".into()); }
            let pvals = value_to_f64_vec(&args[0])?;
            let adj = crate::hypothesis::bonferroni(&pvals);
            Ok(Some(Value::Array(Rc::new(adj.into_iter().map(Value::Float).collect()))))
        }
        "fdr_bh" => {
            if args.len() != 1 { return Err("fdr_bh requires 1 argument (p_values array)".into()); }
            let pvals = value_to_f64_vec(&args[0])?;
            let adj = crate::hypothesis::fdr_bh(&pvals);
            Ok(Some(Value::Array(Rc::new(adj.into_iter().map(Value::Float).collect()))))
        }
        "logistic_regression" => {
            if args.len() != 4 { return Err("logistic_regression requires 4 arguments (X, y, n, p)".into()); }
            let x = value_to_f64_vec(&args[0])?;
            let y = value_to_f64_vec(&args[1])?;
            let n = match &args[2] { Value::Int(i) => *i as usize, _ => return Err("logistic_regression: n must be an integer".into()) };
            let p = match &args[3] { Value::Int(i) => *i as usize, _ => return Err("logistic_regression: p must be an integer".into()) };
            let r = crate::hypothesis::logistic_regression(&x, &y, n, p)?;
            let mut fields = std::collections::BTreeMap::new();
            fields.insert("coefficients".into(), Value::Array(Rc::new(r.coefficients.into_iter().map(Value::Float).collect())));
            fields.insert("std_errors".into(), Value::Array(Rc::new(r.std_errors.into_iter().map(Value::Float).collect())));
            fields.insert("z_values".into(), Value::Array(Rc::new(r.z_values.into_iter().map(Value::Float).collect())));
            fields.insert("p_values".into(), Value::Array(Rc::new(r.p_values.into_iter().map(Value::Float).collect())));
            fields.insert("log_likelihood".into(), Value::Float(r.log_likelihood));
            fields.insert("aic".into(), Value::Float(r.aic));
            fields.insert("iterations".into(), Value::Int(r.iterations as i64));
            Ok(Some(Value::Struct { name: "LogisticResult".into(), fields }))
        }

        // ── Stationarity tests ────────────────────────────────────────
        "adf_test" => {
            if args.len() != 1 { return Err("adf_test requires 1 argument: data".into()); }
            let data = value_to_f64_vec(&args[0])?;
            let (t_stat, p_val) = crate::stationarity::adf_test(&data)?;
            let mut fields = std::collections::BTreeMap::new();
            fields.insert("statistic".into(), Value::Float(t_stat));
            fields.insert("p_value".into(), Value::Float(p_val));
            Ok(Some(Value::Struct { name: "AdfResult".into(), fields }))
        }
        "kpss_test" => {
            if args.len() != 1 { return Err("kpss_test requires 1 argument: data".into()); }
            let data = value_to_f64_vec(&args[0])?;
            let (stat, p_val) = crate::stationarity::kpss_test(&data)?;
            let mut fields = std::collections::BTreeMap::new();
            fields.insert("statistic".into(), Value::Float(stat));
            fields.insert("p_value".into(), Value::Float(p_val));
            Ok(Some(Value::Struct { name: "KpssResult".into(), fields }))
        }
        "pp_test" => {
            if args.len() != 1 { return Err("pp_test requires 1 argument: data".into()); }
            let data = value_to_f64_vec(&args[0])?;
            let (z_t, p_val) = crate::stationarity::pp_test(&data)?;
            let mut fields = std::collections::BTreeMap::new();
            fields.insert("statistic".into(), Value::Float(z_t));
            fields.insert("p_value".into(), Value::Float(p_val));
            Ok(Some(Value::Struct { name: "PpResult".into(), fields }))
        }

        // Phase C4: Sorting & Tensor Indexing
        "argsort" => {
            if args.len() != 1 { return Err("argsort requires 1 arg: Tensor".into()); }
            let t = value_to_tensor(&args[0])?;
            Ok(Some(Value::Tensor(t.argsort())))
        }
        "gather" => {
            if args.len() != 3 { return Err("gather requires 3 args: tensor, dim, indices".into()); }
            let t = value_to_tensor(&args[0])?;
            let dim = value_to_usize(&args[1])?;
            let indices = value_to_tensor(&args[2])?;
            Ok(Some(Value::Tensor(t.gather(dim, &indices).map_err(|e| format!("{e}"))?)))
        }
        "scatter" => {
            if args.len() != 4 { return Err("scatter requires 4 args: tensor, dim, indices, src".into()); }
            let t = value_to_tensor(&args[0])?;
            let dim = value_to_usize(&args[1])?;
            let indices = value_to_tensor(&args[2])?;
            let src = value_to_tensor(&args[3])?;
            Ok(Some(Value::Tensor(t.scatter(dim, &indices, &src).map_err(|e| format!("{e}"))?)))
        }
        "index_select" => {
            if args.len() != 3 { return Err("index_select requires 3 args: tensor, dim, indices".into()); }
            let t = value_to_tensor(&args[0])?;
            let dim = value_to_usize(&args[1])?;
            let indices = value_to_tensor(&args[2])?;
            Ok(Some(Value::Tensor(t.index_select(dim, &indices).map_err(|e| format!("{e}"))?)))
        }

        // Phase C6: Collection utilities
        // COW collection builtins. Borrowed-args path: `args` is `&[Value]`,
        // so the array is reached through `Rc::clone` and `Rc::make_mut`
        // ALWAYS copies here (the caller's slice still holds a reference,
        // so the count is >= 2). This path is O(n) per call. The zero-copy
        // path is `dispatch_builtin_owned`, which the executors take for
        // `x = array_push(x, v)` under move-on-last-use (ADR-0048).
        "array_push" => {
            let arr = check_array_push(args)?;
            Ok(Some(array_push_rc(Rc::clone(arr), args[1].clone())))
        }
        "array_pop" => {
            let arr = check_array_pop(args)?;
            Ok(Some(array_pop_rc(Rc::clone(arr))))
        }
        "array_contains" => {
            if args.len() != 2 { return Err("array_contains requires 2 args: array, value".into()); }
            let arr = match &args[0] { Value::Array(a) => a, _ => return Err("array_contains: first arg must be Array".into()) };
            let needle = &args[1];
            let found = arr.iter().any(|v| format!("{v}") == format!("{needle}"));
            Ok(Some(Value::Bool(found)))
        }
        "array_reverse" => {
            let arr = check_array_reverse(args)?;
            Ok(Some(array_reverse_rc(Rc::clone(arr))))
        }
        "array_flatten" => {
            if args.len() != 1 { return Err("array_flatten requires 1 arg: array".into()); }
            let arr = match &args[0] { Value::Array(a) => a.clone(), _ => return Err("array_flatten: expected Array".into()) };
            let mut result = Vec::new();
            fn flatten_recursive(arr: &[Value], result: &mut Vec<Value>) {
                for v in arr {
                    match v {
                        Value::Array(inner) => flatten_recursive(inner, result),
                        _ => result.push(v.clone()),
                    }
                }
            }
            flatten_recursive(&arr, &mut result);
            Ok(Some(Value::Array(Rc::new(result))))
        }
        "array_len" => {
            if args.len() != 1 { return Err("array_len requires 1 arg: array".into()); }
            match &args[0] {
                Value::Array(a) => Ok(Some(Value::Int(a.len() as i64))),
                _ => Err("array_len: expected Array".into()),
            }
        }
        "array_slice" => {
            if args.len() != 3 { return Err("array_slice requires 3 args: array, start, end".into()); }
            let arr = match &args[0] { Value::Array(a) => a, _ => return Err("array_slice: expected Array".into()) };
            let start = match &args[1] { Value::Int(i) => *i as usize, _ => return Err("array_slice: start must be Int".into()) };
            let end = match &args[2] { Value::Int(i) => *i as usize, _ => return Err("array_slice: end must be Int".into()) };
            if start > end || end > arr.len() {
                return Err(format!("array_slice: bounds [{start}, {end}) out of range for len {}", arr.len()));
            }
            Ok(Some(Value::Array(Rc::new(arr[start..end].to_vec()))))
        }

        // Phase C5: Map & Set constructors
        "Map.new" => {
            if !args.is_empty() { return Err("Map.new takes 0 arguments".into()); }
            Ok(Some(Value::Map(Rc::new(RefCell::new(crate::det_map::DetMap::new())))))
        }
        "Set.new" => {
            if !args.is_empty() { return Err("Set.new takes 0 arguments".into()); }
            Ok(Some(Value::Map(Rc::new(RefCell::new(crate::det_map::DetMap::new())))))
        }

        // Phase C3: Bitwise operations
        "bit_and" => {
            if args.len() != 2 { return Err("bit_and requires 2 Int args".into()); }
            let a = match &args[0] { Value::Int(i) => *i, _ => return Err("bit_and: expected Int".into()) };
            let b = match &args[1] { Value::Int(i) => *i, _ => return Err("bit_and: expected Int".into()) };
            Ok(Some(Value::Int(a & b)))
        }
        "bit_or" => {
            if args.len() != 2 { return Err("bit_or requires 2 Int args".into()); }
            let a = match &args[0] { Value::Int(i) => *i, _ => return Err("bit_or: expected Int".into()) };
            let b = match &args[1] { Value::Int(i) => *i, _ => return Err("bit_or: expected Int".into()) };
            Ok(Some(Value::Int(a | b)))
        }
        "bit_xor" => {
            if args.len() != 2 { return Err("bit_xor requires 2 Int args".into()); }
            let a = match &args[0] { Value::Int(i) => *i, _ => return Err("bit_xor: expected Int".into()) };
            let b = match &args[1] { Value::Int(i) => *i, _ => return Err("bit_xor: expected Int".into()) };
            Ok(Some(Value::Int(a ^ b)))
        }
        "wrapping_add" | "wrapping_sub" | "wrapping_mul" => {
            let [Value::Int(a), Value::Int(b)] = args else {
                let got: Vec<&str> = args.iter().map(Value::type_name).collect();
                return Err(format!("{name} requires 2 Int arguments, got ({})", got.join(", ")));
            };
            Ok(Some(Value::Int(match name {
                "wrapping_add" => a.wrapping_add(*b),
                "wrapping_sub" => a.wrapping_sub(*b),
                _ => a.wrapping_mul(*b),
            })))
        }
        "bit_not" => {
            if args.len() != 1 { return Err("bit_not requires 1 Int arg".into()); }
            let a = match &args[0] { Value::Int(i) => *i, _ => return Err("bit_not: expected Int".into()) };
            Ok(Some(Value::Int(!a)))
        }
        "bit_shl" => {
            if args.len() != 2 { return Err("bit_shl requires 2 Int args".into()); }
            let a = match &args[0] { Value::Int(i) => *i, _ => return Err("bit_shl: expected Int".into()) };
            let n = match &args[1] { Value::Int(i) => *i, _ => return Err("bit_shl: expected Int".into()) };
            if n < 0 || n > 63 { return Err("bit_shl: shift amount must be 0-63".into()); }
            Ok(Some(Value::Int(((a as u64) << n) as i64)))
        }
        "bit_shr" => {
            if args.len() != 2 { return Err("bit_shr requires 2 Int args".into()); }
            let a = match &args[0] { Value::Int(i) => *i, _ => return Err("bit_shr: expected Int".into()) };
            let n = match &args[1] { Value::Int(i) => *i, _ => return Err("bit_shr: expected Int".into()) };
            if n < 0 || n > 63 { return Err("bit_shr: shift amount must be 0-63".into()); }
            Ok(Some(Value::Int(((a as u64) >> n) as i64)))
        }
        "popcount" => {
            if args.len() != 1 { return Err("popcount requires 1 Int arg".into()); }
            let a = match &args[0] { Value::Int(i) => *i, _ => return Err("popcount: expected Int".into()) };
            Ok(Some(Value::Int((a as u64).count_ones() as i64)))
        }

        // Phase C2: Optimizer constructors
        "Adam.new" => {
            if args.len() < 2 || args.len() > 4 {
                return Err("Adam.new requires 2-4 args: n_params, lr, [beta1], [beta2]".into());
            }
            let n = match &args[0] { Value::Int(i) => *i as usize, _ => return Err("Adam.new: n_params must be Int".into()) };
            let lr = match &args[1] { Value::Float(f) => *f, Value::Int(i) => *i as f64, _ => return Err("Adam.new: lr must be Float".into()) };
            let beta1 = if args.len() > 2 {
                match &args[2] { Value::Float(f) => *f, Value::Int(i) => *i as f64, _ => return Err("Adam.new: beta1 must be Float".into()) }
            } else { 0.9 };
            let beta2 = if args.len() > 3 {
                match &args[3] { Value::Float(f) => *f, Value::Int(i) => *i as f64, _ => return Err("Adam.new: beta2 must be Float".into()) }
            } else { 0.999 };
            let mut state = crate::ml::AdamState::new(n, lr);
            state.beta1 = beta1;
            state.beta2 = beta2;
            let erased: Rc<RefCell<dyn std::any::Any>> = Rc::new(RefCell::new(state));
            Ok(Some(Value::OptimizerState(erased)))
        }
        "Sgd.new" => {
            if args.len() < 2 || args.len() > 3 {
                return Err("Sgd.new requires 2-3 args: n_params, lr, [momentum]".into());
            }
            let n = match &args[0] { Value::Int(i) => *i as usize, _ => return Err("Sgd.new: n_params must be Int".into()) };
            let lr = match &args[1] { Value::Float(f) => *f, Value::Int(i) => *i as f64, _ => return Err("Sgd.new: lr must be Float".into()) };
            let momentum = if args.len() > 2 {
                match &args[2] { Value::Float(f) => *f, Value::Int(i) => *i as f64, _ => return Err("Sgd.new: momentum must be Float".into()) }
            } else { 0.0 };
            let state = crate::ml::SgdState::new(n, lr, momentum);
            let erased: Rc<RefCell<dyn std::any::Any>> = Rc::new(RefCell::new(state));
            Ok(Some(Value::OptimizerState(erased)))
        }

        // ---- ML Autodiff Builtins ----
        // stop_gradient: returns x unchanged; in AD context, gradients don't flow through
        "stop_gradient" => {
            if args.len() != 1 { return Err("stop_gradient requires exactly 1 argument".into()); }
            Ok(Some(args[0].clone()))
        }
        // grad_checkpoint: returns x unchanged; semantic marker for memory checkpointing
        "grad_checkpoint" => {
            if args.len() != 1 { return Err("grad_checkpoint requires exactly 1 argument".into()); }
            Ok(Some(args[0].clone()))
        }
        // clip_grad: clips a gradient value to [min_val, max_val] range
        "clip_grad" => {
            if args.len() != 3 { return Err("clip_grad requires 3 arguments (value, min, max)".into()); }
            let val = match &args[0] {
                Value::Float(f) => *f,
                Value::Int(i) => *i as f64,
                _ => return Err("clip_grad requires numeric arguments".into()),
            };
            let min_val = match &args[1] { Value::Float(f) => *f, Value::Int(i) => *i as f64, _ => return Err("clip_grad min must be numeric".into()) };
            let max_val = match &args[2] { Value::Float(f) => *f, Value::Int(i) => *i as f64, _ => return Err("clip_grad max must be numeric".into()) };
            Ok(Some(Value::Float(crate::extremum::clamp(val, min_val, max_val))))
        }
        // grad_scale: scales a gradient value by a scalar factor
        "grad_scale" => {
            if args.len() != 2 { return Err("grad_scale requires 2 arguments (value, scale)".into()); }
            let val = match &args[0] { Value::Float(f) => *f, Value::Int(i) => *i as f64, _ => return Err("grad_scale requires numeric first arg".into()) };
            let scale = match &args[1] { Value::Float(f) => *f, Value::Int(i) => *i as f64, _ => return Err("grad_scale requires numeric scale".into()) };
            Ok(Some(Value::Float(val * scale)))
        }

        // ── v0.1 Broadcasting builtins ──────────────────────────────

        "broadcast" => {
            if args.len() != 2 {
                return Err("broadcast requires 2 arguments (fn_name, tensor)".into());
            }
            let fn_name = match &args[0] {
                Value::String(s) => s.clone(),
                _ => return Err("broadcast: first argument must be a function name string".into()),
            };
            let t = value_to_tensor(&args[1])?;

            // SIMD-accelerated path for known unary operations that can be
            // vectorized with AVX2 (bit-identical to scalar).
            match fn_name.as_str() {
                "sqrt" => return Ok(Some(Value::Tensor(t.map_simd(UnaryOp::Sqrt)))),
                "abs"  => return Ok(Some(Value::Tensor(t.map_simd(UnaryOp::Abs)))),
                "neg"  => return Ok(Some(Value::Tensor(t.map_simd(UnaryOp::Neg)))),
                "relu" => return Ok(Some(Value::Tensor(t.map_simd(UnaryOp::Relu)))),
                _ => {} // fall through to scalar path
            }

            // Scalar path for transcendental functions (sin, cos, exp, etc.)
            // These cannot be trivially SIMD-vectorized while preserving
            // bit-identical results with libm scalar implementations.
            let f: Box<dyn Fn(f64) -> f64> = match fn_name.as_str() {
                "sin"     => Box::new(|x: f64| x.det_sin()),
                "cos"     => Box::new(|x: f64| x.det_cos()),
                "tan"     => Box::new(|x: f64| x.det_tan()),
                "asin"    => Box::new(|x: f64| x.det_asin()),
                "acos"    => Box::new(|x: f64| x.det_acos()),
                "atan"    => Box::new(|x: f64| x.det_atan()),
                "exp"     => Box::new(|x: f64| x.det_exp()),
                "ln"      => Box::new(|x: f64| x.det_ln()),
                "log"     => Box::new(|x: f64| x.det_ln()),
                "log2"    => Box::new(|x: f64| x.det_log2()),
                "log10"   => Box::new(|x: f64| x.det_log10()),
                "log1p"   => Box::new(|x: f64| x.det_ln_1p()),
                "expm1"   => Box::new(|x: f64| x.det_exp_m1()),
                "floor"   => Box::new(|x: f64| x.floor()),
                "ceil"    => Box::new(|x: f64| x.ceil()),
                "round"   => Box::new(|x: f64| x.round()),
                "sigmoid" => Box::new(|x: f64| 1.0 / (1.0 + (-x).det_exp())),
                "tanh"    => Box::new(|x: f64| x.det_tanh()),
                "sign"    => Box::new(|x: f64| {
                    if x > 0.0 { 1.0 } else if x < 0.0 { -1.0 } else { 0.0 }
                }),
                _ => return Err(format!("broadcast: unknown unary function '{fn_name}'")),
            };
            Ok(Some(Value::Tensor(t.map(f))))
        }

        "broadcast2" => {
            if args.len() != 3 {
                return Err("broadcast2 requires 3 arguments (fn_name, tensor1, tensor2)".into());
            }
            let fn_name = match &args[0] {
                Value::String(s) => s.clone(),
                _ => return Err("broadcast2: first argument must be a function name string".into()),
            };
            let t1 = value_to_tensor(&args[1])?;
            let t2 = value_to_tensor(&args[2])?;
            let result = match fn_name.as_str() {
                "add"   => t1.add(&t2),
                "sub"   => t1.sub(&t2),
                "mul"   => t1.mul_elem(&t2),
                "div"   => t1.div_elem(&t2),
                "pow"   => t1.elem_pow(&t2),
                "min"   => t1.elem_min(&t2),
                "max"   => t1.elem_max(&t2),
                "atan2" => t1.elem_atan2(&t2),
                "hypot" => t1.elem_hypot(&t2),
                _ => return Err(format!("broadcast2: unknown binary function '{fn_name}'")),
            };
            match result {
                Ok(t) => Ok(Some(Value::Tensor(t))),
                Err(e) => Err(format!("broadcast2: {e}")),
            }
        }

        // ── Peak RSS memory tracking ─────────────────────────────────
        "peak_rss" => {
            Ok(Some(Value::Int(peak_rss_kb() as i64)))
        }

        // ── Fused broadcast operations (eliminate intermediate tensors) ──
        "broadcast_fma" => {
            // broadcast_fma(a, b, c) = a * b + c element-wise in one pass.
            // Eliminates the intermediate tensor that broadcast2("mul") would create.
            if args.len() != 3 {
                return Err("broadcast_fma requires 3 arguments (a, b, c)".into());
            }
            let a = value_to_tensor(&args[0])?;
            let b = value_to_tensor(&args[1])?;
            let c = value_to_tensor(&args[2])?;
            let result = a.fused_mul_add(&b, &c)
                .map_err(|e| format!("broadcast_fma: {e}"))?;
            Ok(Some(Value::Tensor(result)))
        }
        "fused_axpy" => {
            // fused_axpy(alpha, x, y) = alpha * x + y, scalar alpha, one pass.
            // Eliminates the intermediate from scalar_mul + add (BLAS axpy).
            if args.len() != 3 {
                return Err(
                    "fused_axpy requires 3 arguments (alpha: Float, x: Tensor, y: Tensor)".into(),
                );
            }
            let alpha = match &args[0] {
                Value::Float(v) => *v,
                Value::Int(v) => *v as f64,
                other => {
                    return Err(format!(
                        "fused_axpy alpha must be Float or Int, got {}",
                        other.type_name()
                    ))
                }
            };
            let x = value_to_tensor(&args[1])?;
            let y = value_to_tensor(&args[2])?;
            let result = x.fused_axpy(alpha, &y).map_err(|e| format!("fused_axpy: {e}"))?;
            Ok(Some(Value::Tensor(result)))
        }
        "fused_mul_sub" => {
            // fused_mul_sub(a, b, c) = a * b - c, one pass.
            if args.len() != 3 {
                return Err("fused_mul_sub requires 3 arguments (a, b, c)".into());
            }
            let a = value_to_tensor(&args[0])?;
            let b = value_to_tensor(&args[1])?;
            let c = value_to_tensor(&args[2])?;
            let result = a.fused_mul_sub(&b, &c).map_err(|e| format!("fused_mul_sub: {e}"))?;
            Ok(Some(Value::Tensor(result)))
        }
        "fused_sub_sq" => {
            // fused_sub_sq(a, b) = (a - b)^2, one pass (MSE/variance/distance).
            if args.len() != 2 {
                return Err("fused_sub_sq requires 2 arguments (a, b)".into());
            }
            let a = value_to_tensor(&args[0])?;
            let b = value_to_tensor(&args[1])?;
            let result = a.fused_sub_sq(&b).map_err(|e| format!("fused_sub_sq: {e}"))?;
            Ok(Some(Value::Tensor(result)))
        }

        // -- Phase 2: Tensor boolean/masking ops --------------------------------
        "tensor_where" => {
            let a = value_to_tensor(&args[0])?;
            let cond = value_to_tensor(&args[1])?;
            let other = value_to_tensor(&args[2])?;
            Ok(Some(Value::Tensor(a.tensor_where(cond, other).map_err(|e| format!("{e}"))?)))
        }
        "tensor_any" => {
            let t = value_to_tensor(&args[0])?;
            Ok(Some(Value::Bool(t.any())))
        }
        "tensor_all" => {
            let t = value_to_tensor(&args[0])?;
            Ok(Some(Value::Bool(t.all())))
        }
        "tensor_nonzero" => {
            let t = value_to_tensor(&args[0])?;
            Ok(Some(Value::Tensor(t.nonzero())))
        }
        "tensor_masked_fill" => {
            let t = value_to_tensor(&args[0])?;
            let mask = value_to_tensor(&args[1])?;
            let val = value_to_f64(&args[2])?;
            Ok(Some(Value::Tensor(t.masked_fill(mask, val).map_err(|e| format!("{e}"))?)))
        }
        // -- Phase 2: Axis reductions ------------------------------------------
        "tensor_mean_axis" => {
            let t = value_to_tensor(&args[0])?;
            let axis = value_to_usize(&args[1])?;
            let keepdim = matches!(args.get(2), Some(Value::Bool(true)));
            Ok(Some(Value::Tensor(t.mean_axis(axis, keepdim).map_err(|e| format!("{e}"))?)))
        }
        "tensor_var_axis" => {
            let t = value_to_tensor(&args[0])?;
            let axis = value_to_usize(&args[1])?;
            let keepdim = matches!(args.get(2), Some(Value::Bool(true)));
            Ok(Some(Value::Tensor(t.var_axis(axis, keepdim).map_err(|e| format!("{e}"))?)))
        }
        "tensor_std_axis" => {
            let t = value_to_tensor(&args[0])?;
            let axis = value_to_usize(&args[1])?;
            let keepdim = matches!(args.get(2), Some(Value::Bool(true)));
            Ok(Some(Value::Tensor(t.std_axis(axis, keepdim).map_err(|e| format!("{e}"))?)))
        }
        "tensor_prod_axis" => {
            let t = value_to_tensor(&args[0])?;
            let axis = value_to_usize(&args[1])?;
            let keepdim = matches!(args.get(2), Some(Value::Bool(true)));
            Ok(Some(Value::Tensor(t.prod_axis(axis, keepdim).map_err(|e| format!("{e}"))?)))
        }
        // -- Phase 2: Sort ops -------------------------------------------------
        "tensor_sort" => {
            let t = value_to_tensor(&args[0])?;
            let axis = value_to_usize(&args[1])?;
            let desc = matches!(args.get(2), Some(Value::Bool(true)));
            Ok(Some(Value::Tensor(t.sort_axis(axis, desc).map_err(|e| format!("{e}"))?)))
        }
        "tensor_argsort_axis" => {
            let t = value_to_tensor(&args[0])?;
            let axis = value_to_usize(&args[1])?;
            let desc = matches!(args.get(2), Some(Value::Bool(true)));
            Ok(Some(Value::Tensor(t.argsort_axis(axis, desc).map_err(|e| format!("{e}"))?)))
        }
        // -- Phase 2: Einsum ---------------------------------------------------
        "einsum" => {
            let notation = match &args[0] {
                Value::String(s) => s.as_str().to_string(),
                _ => return Err("einsum: first arg must be notation string".into()),
            };
            let tensors: Vec<&Tensor> = args[1..].iter()
                .map(value_to_tensor)
                .collect::<Result<_, _>>()?;
            let result = Tensor::einsum(&notation, &tensors).map_err(|e| format!("{e}"))?;
            Ok(Some(Value::Tensor(result)))
        }
        // -- Phase 2: Reshape enhancements -------------------------------------
        "tensor_unsqueeze" => {
            let t = value_to_tensor(&args[0])?;
            let dim = value_to_usize(&args[1])?;
            Ok(Some(Value::Tensor(t.unsqueeze(dim).map_err(|e| format!("{e}"))?)))
        }
        "tensor_squeeze" => {
            let t = value_to_tensor(&args[0])?;
            let dim = args.get(1).map(|v| value_to_usize(v)).transpose()?;
            Ok(Some(Value::Tensor(t.squeeze(dim).map_err(|e| format!("{e}"))?)))
        }
        "tensor_flatten" => {
            let t = value_to_tensor(&args[0])?;
            let start = value_to_usize(&args[1])?;
            let end = value_to_usize(&args[2])?;
            Ok(Some(Value::Tensor(t.flatten(start, end).map_err(|e| format!("{e}"))?)))
        }
        "tensor_chunk" => {
            let t = value_to_tensor(&args[0])?;
            let n = value_to_usize(&args[1])?;
            let dim = value_to_usize(&args[2])?;
            let chunks = t.chunk(n, dim).map_err(|e| format!("{e}"))?;
            Ok(Some(Value::Array(Rc::new(chunks.into_iter().map(Value::Tensor).collect()))))
        }
        // -- Phase 3: SVD, PCA, Pseudoinverse ----------------------------------
        "svd" => {
            let t = value_to_tensor(&args[0])?;
            let (u, s, vt) = t.svd().map_err(|e| format!("{e}"))?;
            let s_tensor = Tensor::from_vec(s, &[u.shape()[1]]).map_err(|e| format!("{e}"))?;
            Ok(Some(Value::Tuple(Rc::new(vec![
                Value::Tensor(u),
                Value::Tensor(s_tensor),
                Value::Tensor(vt),
            ]))))
        }
        "pinv" => {
            let t = value_to_tensor(&args[0])?;
            Ok(Some(Value::Tensor(t.pinv().map_err(|e| format!("{e}"))?)))
        }
        "pca" => {
            let t = value_to_tensor(&args[0])?;
            let n_components = value_to_usize(&args[1])?;
            let (transformed, components, variance) = crate::ml::pca(&t, n_components).map_err(|e| format!("{e}"))?;
            let vlen = variance.len();
            let var_tensor = Tensor::from_vec(variance, &[vlen]).map_err(|e| format!("{e}"))?;
            Ok(Some(Value::Tuple(Rc::new(vec![
                Value::Tensor(transformed),
                Value::Tensor(components),
                Value::Tensor(var_tensor),
            ]))))
        }
        // -- Phase 7: Sparse operations ----------------------------------------
        "sparse_add" => {
            let a = value_to_sparse(&args[0])?;
            let b = value_to_sparse(&args[1])?;
            Ok(Some(Value::SparseTensor(Box::new(crate::sparse::sparse_add(a, b).map_err(|e| e)?))))
        }
        "sparse_sub" => {
            let a = value_to_sparse(&args[0])?;
            let b = value_to_sparse(&args[1])?;
            Ok(Some(Value::SparseTensor(Box::new(crate::sparse::sparse_sub(a, b).map_err(|e| e)?))))
        }
        "sparse_matmul" => {
            let a = value_to_sparse(&args[0])?;
            let b = value_to_sparse(&args[1])?;
            Ok(Some(Value::SparseTensor(Box::new(crate::sparse::sparse_matmul(a, b).map_err(|e| e)?))))
        }
        "sparse_transpose" => {
            let a = value_to_sparse(&args[0])?;
            Ok(Some(Value::SparseTensor(Box::new(crate::sparse::sparse_transpose(a)))))
        }
        // -- §4.4 Sparse eigenvalue solvers ------------------------------------
        //
        // Wraps the existing implementations in `crate::sparse_eigen`.
        // Both use Kahan-summed reductions and a deterministic starting
        // vector (Lanczos: uniform 1/√n; Arnoldi: standard basis e_0), so
        // the same input matrix produces the same eigenvalue sequence
        // bit-for-bit on every run (witnessed by
        // `sparse_eigen::tests::test_lanczos_deterministic`).
        //
        // Note: both currently return eigenvalues only. Eigenvector
        // recovery is deferred — `LanczosResult.eigenvectors` is empty.
        // A future revision can extend the return shape to a tuple once
        // eigenvector extraction lands in sparse_eigen.rs.
        "sparse_lanczos" => {
            if args.len() < 2 {
                return Err(format!(
                    "sparse_lanczos requires at least 2 arguments \
                     (sparse_matrix, k); got {}",
                    args.len()
                ));
            }
            let matrix = value_to_sparse(&args[0])?;
            let k = value_to_usize(&args[1])?;
            // max_iter is optional — default to 10*k (rule of thumb for
            // Lanczos convergence on well-conditioned spectra).
            let max_iter = if args.len() >= 3 {
                value_to_usize(&args[2])?
            } else {
                k.saturating_mul(10).max(20)
            };
            if k == 0 {
                return Err("sparse_lanczos: k must be >= 1".into());
            }
            if k > matrix.nrows {
                return Err(format!(
                    "sparse_lanczos: k ({k}) cannot exceed matrix dimension ({})",
                    matrix.nrows
                ));
            }
            let result = crate::sparse_eigen::lanczos_eigsh(matrix, k, max_iter);
            let vals: Vec<Value> = result
                .eigenvalues
                .into_iter()
                .map(Value::Float)
                .collect();
            Ok(Some(Value::Array(Rc::new(vals))))
        }
        // -- §3.2 Vectorize slice 1: explicit-named SIMD tensor ops ----------
        //
        // CJC-Lang already gets SIMD automatically when the user writes
        // `a + b` for tensors `a, b` of matching shape — `Tensor::add`
        // routes through `tensor_simd::simd_binop` with AVX2 acceleration
        // (scalar fallback otherwise). These builtins expose the SAME
        // SIMD path under explicit names so library code can call them
        // directly without going through operator dispatch.
        //
        // The shipped `vectorize` MIR pass is still a no-op scaffold —
        // the loop-rewrite work that detects `for i { c[i] = a[i] + b[i] }`
        // and replaces it with a tensor binary op call is the remaining
        // piece. See `docs/cana/PASS_IMPLEMENTATION_DESIGNS.md` §4 for
        // the slice 3 plan.
        //
        // Why this is in the §4.4-adjacent batch: the existing
        // `Tensor::add` SIMD path returns errors that we want to
        // surface cleanly here, AND adding explicit names makes the
        // SIMD primitives discoverable in CJC-Lang code without users
        // having to grep the operator-dispatch table.
        "tensor_elementwise_add" => {
            if args.len() != 2 {
                return Err(format!(
                    "tensor_elementwise_add requires 2 arguments (a, b); got {}",
                    args.len()
                ));
            }
            let a = match &args[0] {
                Value::Tensor(t) => t,
                v => return Err(format!("tensor_elementwise_add: first arg must be Tensor, got {}", v.type_name())),
            };
            let b = match &args[1] {
                Value::Tensor(t) => t,
                v => return Err(format!("tensor_elementwise_add: second arg must be Tensor, got {}", v.type_name())),
            };
            Ok(Some(Value::Tensor(a.add(b).map_err(|e| format!("{e}"))?)))
        }
        "tensor_elementwise_sub" => {
            if args.len() != 2 {
                return Err(format!(
                    "tensor_elementwise_sub requires 2 arguments (a, b); got {}",
                    args.len()
                ));
            }
            let a = match &args[0] {
                Value::Tensor(t) => t,
                v => return Err(format!("tensor_elementwise_sub: first arg must be Tensor, got {}", v.type_name())),
            };
            let b = match &args[1] {
                Value::Tensor(t) => t,
                v => return Err(format!("tensor_elementwise_sub: second arg must be Tensor, got {}", v.type_name())),
            };
            Ok(Some(Value::Tensor(a.sub(b).map_err(|e| format!("{e}"))?)))
        }
        "tensor_elementwise_mul" => {
            if args.len() != 2 {
                return Err(format!(
                    "tensor_elementwise_mul requires 2 arguments (a, b); got {}",
                    args.len()
                ));
            }
            let a = match &args[0] {
                Value::Tensor(t) => t,
                v => return Err(format!("tensor_elementwise_mul: first arg must be Tensor, got {}", v.type_name())),
            };
            let b = match &args[1] {
                Value::Tensor(t) => t,
                v => return Err(format!("tensor_elementwise_mul: second arg must be Tensor, got {}", v.type_name())),
            };
            Ok(Some(Value::Tensor(a.mul_elem(b).map_err(|e| format!("{e}"))?)))
        }
        "tensor_elementwise_div" => {
            if args.len() != 2 {
                return Err(format!(
                    "tensor_elementwise_div requires 2 arguments (a, b); got {}",
                    args.len()
                ));
            }
            let a = match &args[0] {
                Value::Tensor(t) => t,
                v => return Err(format!("tensor_elementwise_div: first arg must be Tensor, got {}", v.type_name())),
            };
            let b = match &args[1] {
                Value::Tensor(t) => t,
                v => return Err(format!("tensor_elementwise_div: second arg must be Tensor, got {}", v.type_name())),
            };
            Ok(Some(Value::Tensor(a.div_elem(b).map_err(|e| format!("{e}"))?)))
        }
        // Unary SIMD: wrap Tensor::map_simd with explicit names. Sqrt,
        // Abs, Neg, Relu are the four AVX2-accelerated kernels in
        // tensor_simd::simd_unary.
        "tensor_elementwise_sqrt" => {
            if args.len() != 1 {
                return Err(format!(
                    "tensor_elementwise_sqrt requires 1 argument (tensor); got {}",
                    args.len()
                ));
            }
            let t = match &args[0] {
                Value::Tensor(t) => t,
                v => return Err(format!("tensor_elementwise_sqrt: arg must be Tensor, got {}", v.type_name())),
            };
            Ok(Some(Value::Tensor(t.map_simd(crate::tensor_simd::UnaryOp::Sqrt))))
        }
        "tensor_elementwise_abs" => {
            if args.len() != 1 {
                return Err(format!(
                    "tensor_elementwise_abs requires 1 argument (tensor); got {}",
                    args.len()
                ));
            }
            let t = match &args[0] {
                Value::Tensor(t) => t,
                v => return Err(format!("tensor_elementwise_abs: arg must be Tensor, got {}", v.type_name())),
            };
            Ok(Some(Value::Tensor(t.map_simd(crate::tensor_simd::UnaryOp::Abs))))
        }
        "tensor_elementwise_neg" => {
            if args.len() != 1 {
                return Err(format!(
                    "tensor_elementwise_neg requires 1 argument (tensor); got {}",
                    args.len()
                ));
            }
            let t = match &args[0] {
                Value::Tensor(t) => t,
                v => return Err(format!("tensor_elementwise_neg: arg must be Tensor, got {}", v.type_name())),
            };
            Ok(Some(Value::Tensor(t.map_simd(crate::tensor_simd::UnaryOp::Neg))))
        }
        "tensor_elementwise_relu" => {
            if args.len() != 1 {
                return Err(format!(
                    "tensor_elementwise_relu requires 1 argument (tensor); got {}",
                    args.len()
                ));
            }
            let t = match &args[0] {
                Value::Tensor(t) => t,
                v => return Err(format!("tensor_elementwise_relu: arg must be Tensor, got {}", v.type_name())),
            };
            Ok(Some(Value::Tensor(t.map_simd(crate::tensor_simd::UnaryOp::Relu))))
        }
        "sparse_lanczos_with_vectors" => {
            // Same shape as `sparse_lanczos` but additionally returns
            // approximate eigenvectors. Output is a tuple
            //   (eigenvalues: Array<Float>, eigenvectors: Tensor<k×n>)
            // where row i of the tensor is the eigenvector for
            // eigenvalues[i].
            //
            // Memory cost: O(n × max_iter) for the Lanczos basis (vs
            // O(n) for the eigenvalue-only path). Use this variant
            // only when eigenvectors are actually needed.
            if args.len() < 2 {
                return Err(format!(
                    "sparse_lanczos_with_vectors requires at least 2 arguments \
                     (sparse_matrix, k); got {}",
                    args.len()
                ));
            }
            let matrix = value_to_sparse(&args[0])?;
            let k = value_to_usize(&args[1])?;
            let max_iter = if args.len() >= 3 {
                value_to_usize(&args[2])?
            } else {
                k.saturating_mul(10).max(20)
            };
            if k == 0 {
                return Err("sparse_lanczos_with_vectors: k must be >= 1".into());
            }
            if k > matrix.nrows {
                return Err(format!(
                    "sparse_lanczos_with_vectors: k ({k}) cannot exceed \
                     matrix dimension ({})",
                    matrix.nrows
                ));
            }
            let result = crate::sparse_eigen::lanczos_eigsh_with_vectors(
                matrix, k, max_iter,
            );
            let n = matrix.nrows;
            let actual_k = result.eigenvalues.len();
            let vals: Vec<Value> = result
                .eigenvalues
                .into_iter()
                .map(Value::Float)
                .collect();
            // Flatten eigenvectors row-by-row into a k×n Tensor.
            let mut flat = Vec::with_capacity(actual_k * n);
            for v in &result.eigenvectors {
                flat.extend_from_slice(v);
            }
            let evec_tensor = if actual_k > 0 {
                Tensor::from_vec(flat, &[actual_k, n])
                    .map_err(|e| format!("eigenvector tensor build: {e}"))?
            } else {
                // Empty result — zero-row tensor.
                Tensor::from_vec(vec![], &[0, n])
                    .map_err(|e| format!("empty eigenvector tensor build: {e}"))?
            };
            Ok(Some(Value::Tuple(Rc::new(vec![
                Value::Array(Rc::new(vals)),
                Value::Tensor(evec_tensor),
            ]))))
        }
        "sparse_arnoldi" => {
            if args.len() < 2 {
                return Err(format!(
                    "sparse_arnoldi requires at least 2 arguments \
                     (sparse_matrix, k); got {}",
                    args.len()
                ));
            }
            let matrix = value_to_sparse(&args[0])?;
            let k = value_to_usize(&args[1])?;
            if k == 0 {
                return Err("sparse_arnoldi: k must be >= 1".into());
            }
            if k > matrix.nrows {
                return Err(format!(
                    "sparse_arnoldi: k ({k}) cannot exceed matrix dimension ({})",
                    matrix.nrows
                ));
            }
            let result = crate::sparse_eigen::arnoldi_eigs(matrix, k);
            // Return a tuple (real_parts, imag_parts) so the caller can
            // tell apart real eigenvalues from complex-conjugate pairs.
            // Real-only matrices have imag_parts all zeros.
            let real: Vec<Value> = result
                .eigenvalues_real
                .into_iter()
                .map(Value::Float)
                .collect();
            let imag: Vec<Value> = result
                .eigenvalues_imag
                .into_iter()
                .map(Value::Float)
                .collect();
            Ok(Some(Value::Tuple(Rc::new(vec![
                Value::Array(Rc::new(real)),
                Value::Array(Rc::new(imag)),
            ]))))
        }
        // -- Phase 9: Clustering -----------------------------------------------
        "kmeans" => {
            let data = value_to_f64_vec(&args[0])?;
            let n_samples = value_to_usize(&args[1])?;
            let n_features = value_to_usize(&args[2])?;
            let k = value_to_usize(&args[3])?;
            let max_iter = value_to_usize(&args[4])?;
            let seed = match &args[5] { Value::Int(v) => *v as u64, _ => 42 };
            let (centroids, labels, inertia) = crate::clustering::kmeans(&data, n_samples, n_features, k, max_iter, seed);
            let label_vals: Vec<Value> = labels.iter().map(|&l| Value::Int(l as i64)).collect();
            let centroid_t = Tensor::from_vec(centroids, &[k, n_features]).map_err(|e| format!("{e}"))?;
            Ok(Some(Value::Tuple(Rc::new(vec![
                Value::Tensor(centroid_t),
                Value::Array(Rc::new(label_vals)),
                Value::Float(inertia),
            ]))))
        }
        "dbscan" => {
            let data = value_to_f64_vec(&args[0])?;
            let n_samples = value_to_usize(&args[1])?;
            let n_features = value_to_usize(&args[2])?;
            let eps = value_to_f64(&args[3])?;
            let min_samples = value_to_usize(&args[4])?;
            let labels = crate::clustering::dbscan(&data, n_samples, n_features, eps, min_samples);
            let label_vals: Vec<Value> = labels.iter().map(|&l| Value::Int(l)).collect();
            Ok(Some(Value::Array(Rc::new(label_vals))))
        }
        // -- Phase 10: Categorical encoding ------------------------------------
        "label_encode" => {
            // label_encode: convert array of strings to (sorted_levels, codes)
            // Uses BTreeSet for deterministic sorted order
            let strs: Vec<String> = match &args[0] {
                Value::Array(arr) => arr.iter().map(|v| match v {
                    Value::String(s) => Ok(s.as_str().to_string()),
                    _ => Err("label_encode: expected array of strings".to_string()),
                }).collect::<Result<_, _>>()?,
                _ => return Err("label_encode: expected array".into()),
            };
            let mut level_set = std::collections::BTreeSet::new();
            for s in &strs { level_set.insert(s.clone()); }
            let levels: Vec<String> = level_set.into_iter().collect();
            let level_map: std::collections::BTreeMap<&str, u32> = levels.iter().enumerate()
                .map(|(i, s)| (s.as_str(), i as u32)).collect();
            let codes: Vec<u32> = strs.iter().map(|s| level_map[s.as_str()]).collect();
            let level_vals: Vec<Value> = levels.iter().map(|s| Value::String(Rc::new(s.clone()))).collect();
            let code_vals: Vec<Value> = codes.iter().map(|&c| Value::Int(c as i64)).collect();
            Ok(Some(Value::Tuple(Rc::new(vec![
                Value::Array(Rc::new(level_vals)),
                Value::Array(Rc::new(code_vals)),
            ]))))
        }
        // -- Phase 11: Time series ---------------------------------------------
        "acf" => {
            let data = value_to_f64_vec(&args[0])?;
            let max_lag = value_to_usize(&args[1])?;
            let result = crate::timeseries::acf(&data, max_lag);
            Ok(Some(Value::Array(Rc::new(result.into_iter().map(Value::Float).collect()))))
        }
        "ewma" => {
            let data = value_to_f64_vec(&args[0])?;
            let alpha = value_to_f64(&args[1])?;
            let result = crate::timeseries::ewma(&data, alpha);
            Ok(Some(Value::Array(Rc::new(result.into_iter().map(Value::Float).collect()))))
        }
        "diff" => {
            let data = value_to_f64_vec(&args[0])?;
            let periods = value_to_usize(&args[1])?;
            let result = crate::timeseries::diff(&data, periods);
            Ok(Some(Value::Array(Rc::new(result.into_iter().map(Value::Float).collect()))))
        }
        // -- Phase 5: Optimization root finding --------------------------------
        "bisect" => {
            // bisect expects a closure as first arg — handled by executor, not here
            Ok(None)
        }
        // -- Phase 6: Interpolation --------------------------------------------
        "polyfit" => {
            let x = value_to_f64_vec(&args[0])?;
            let y = value_to_f64_vec(&args[1])?;
            let degree = value_to_usize(&args[2])?;
            let coeffs = crate::interpolate::polyfit(&x, &y, degree).map_err(|e| e)?;
            Ok(Some(Value::Array(Rc::new(coeffs.into_iter().map(Value::Float).collect()))))
        }
        "polyval" => {
            let coeffs = value_to_f64_vec(&args[0])?;
            let x = value_to_f64_vec(&args[1])?;
            let result = crate::interpolate::polyval(&coeffs, &x);
            Ok(Some(Value::Array(Rc::new(result.into_iter().map(Value::Float).collect()))))
        }

        // ── Phase 2 Beta Hardening: getenv ──────────────────────────────
        "getenv" => {
            if args.len() != 1 { return Err("getenv requires 1 argument (name)".into()); }
            let name = match &args[0] {
                Value::String(s) => s.as_str().to_string(),
                _ => return Err("getenv: argument must be String".into()),
            };
            let val = std::env::var(&name).unwrap_or_default();
            Ok(Some(Value::String(Rc::new(val))))
        }

        // ── Phase 2 Beta Hardening: Functional map builtins ─────────────
        "map_new" => {
            if !args.is_empty() { return Err("map_new takes 0 arguments".into()); }
            Ok(Some(Value::Map(Rc::new(RefCell::new(crate::det_map::DetMap::new())))))
        }
        "map_set" => {
            if args.len() != 3 { return Err("map_set requires 3 args: map, key, value".into()); }
            let m = match &args[0] {
                Value::Map(m) => m,
                _ => return Err("map_set: first argument must be Map".into()),
            };
            let mut new_map = m.borrow().clone();
            new_map.insert(args[1].clone(), args[2].clone());
            Ok(Some(Value::Map(Rc::new(RefCell::new(new_map)))))
        }
        "map_get" => {
            if args.len() != 2 { return Err("map_get requires 2 args: map, key".into()); }
            let m = match &args[0] {
                Value::Map(m) => m,
                _ => return Err("map_get: first argument must be Map".into()),
            };
            match m.borrow().get(&args[1]) {
                Some(v) => Ok(Some(v.clone())),
                None => Ok(Some(Value::Void)),
            }
        }
        "map_keys" => {
            if args.len() != 1 { return Err("map_keys requires 1 arg: map".into()); }
            let m = match &args[0] {
                Value::Map(m) => m,
                _ => return Err("map_keys: argument must be Map".into()),
            };
            Ok(Some(Value::Array(Rc::new(m.borrow().keys()))))
        }
        "map_values" => {
            if args.len() != 1 { return Err("map_values requires 1 arg: map".into()); }
            let m = match &args[0] {
                Value::Map(m) => m,
                _ => return Err("map_values: argument must be Map".into()),
            };
            Ok(Some(Value::Array(Rc::new(m.borrow().values_vec()))))
        }
        "map_contains" => {
            if args.len() != 2 { return Err("map_contains requires 2 args: map, key".into()); }
            let m = match &args[0] {
                Value::Map(m) => m,
                _ => return Err("map_contains: first argument must be Map".into()),
            };
            Ok(Some(Value::Bool(m.borrow().contains_key(&args[1]))))
        }

        // -- Phase 3: Numerical integration ------------------------------------
        "trapezoid" | "trapz" => {
            if args.len() != 2 {
                return Err("trapezoid requires 2 arguments (xs, ys)".into());
            }
            let xs = value_to_f64_vec(&args[0])?;
            let ys = value_to_f64_vec(&args[1])?;
            let result = crate::integrate::trapezoid(&xs, &ys)?;
            Ok(Some(Value::Float(result)))
        }
        "simpson" | "simps" => {
            if args.len() != 2 {
                return Err("simpson requires 2 arguments (xs, ys)".into());
            }
            let xs = value_to_f64_vec(&args[0])?;
            let ys = value_to_f64_vec(&args[1])?;
            let result = crate::integrate::simpson(&xs, &ys)?;
            Ok(Some(Value::Float(result)))
        }
        "cumtrapz" => {
            if args.len() != 2 {
                return Err("cumtrapz requires 2 arguments (xs, ys)".into());
            }
            let xs = value_to_f64_vec(&args[0])?;
            let ys = value_to_f64_vec(&args[1])?;
            let result = crate::integrate::cumtrapz(&xs, &ys)?;
            Ok(Some(Value::Array(Rc::new(
                result.into_iter().map(Value::Float).collect(),
            ))))
        }
        // -- Phase 3: Numerical differentiation --------------------------------
        "diff_central" => {
            if args.len() != 2 {
                return Err("diff_central requires 2 arguments (xs, ys)".into());
            }
            let xs = value_to_f64_vec(&args[0])?;
            let ys = value_to_f64_vec(&args[1])?;
            let result = crate::differentiate::diff_central(&xs, &ys)?;
            Ok(Some(Value::Array(Rc::new(
                result.into_iter().map(Value::Float).collect(),
            ))))
        }
        "diff_forward" => {
            if args.len() != 2 {
                return Err("diff_forward requires 2 arguments (xs, ys)".into());
            }
            let xs = value_to_f64_vec(&args[0])?;
            let ys = value_to_f64_vec(&args[1])?;
            let result = crate::differentiate::diff_forward(&xs, &ys)?;
            Ok(Some(Value::Array(Rc::new(
                result.into_iter().map(Value::Float).collect(),
            ))))
        }
        "gradient_1d" => {
            if args.len() != 2 {
                return Err("gradient_1d requires 2 arguments (ys, dx)".into());
            }
            let ys = value_to_f64_vec(&args[0])?;
            let dx = value_to_f64(&args[1])?;
            let result = crate::differentiate::gradient_1d(&ys, dx);
            Ok(Some(Value::Array(Rc::new(
                result.into_iter().map(Value::Float).collect(),
            ))))
        }
        // -- Phase 3: Constrained optimization ---------------------------------
        "penalty_objective" => {
            if args.len() != 3 {
                return Err(
                    "penalty_objective requires 3 arguments (f_val, constraint_violations, penalty)"
                        .into(),
                );
            }
            let f_val = value_to_f64(&args[0])?;
            let violations = value_to_f64_vec(&args[1])?;
            let penalty = value_to_f64(&args[2])?;
            let result = crate::optimize::penalty_objective(f_val, &violations, penalty);
            Ok(Some(Value::Float(result)))
        }
        "project_box" => {
            if args.len() != 3 {
                return Err("project_box requires 3 arguments (x, lower, upper)".into());
            }
            let x = value_to_f64_vec(&args[0])?;
            let lower = value_to_f64_vec(&args[1])?;
            let upper = value_to_f64_vec(&args[2])?;
            let result = crate::optimize::project_box(&x, &lower, &upper)?;
            Ok(Some(Value::Array(Rc::new(
                result.into_iter().map(Value::Float).collect(),
            ))))
        }
        "projected_gd_step" => {
            if args.len() != 5 {
                return Err(
                    "projected_gd_step requires 5 arguments (x, grad, lr, lower, upper)".into(),
                );
            }
            let x = value_to_f64_vec(&args[0])?;
            let grad = value_to_f64_vec(&args[1])?;
            let lr = value_to_f64(&args[2])?;
            let lower = value_to_f64_vec(&args[3])?;
            let upper = value_to_f64_vec(&args[4])?;
            let result = crate::optimize::projected_gd_step(&x, &grad, lr, &lower, &upper)?;
            Ok(Some(Value::Array(Rc::new(
                result.into_iter().map(Value::Float).collect(),
            ))))
        }

        // ── LSTM cell ───────────────────────────────────────────────
        "lstm_cell" => {
            if args.len() != 7 {
                return Err("lstm_cell requires 7 Tensor arguments: x, h_prev, c_prev, w_ih, w_hh, b_ih, b_hh".into());
            }
            let x = value_to_tensor(&args[0])?;
            let h_prev = value_to_tensor(&args[1])?;
            let c_prev = value_to_tensor(&args[2])?;
            let w_ih = value_to_tensor(&args[3])?;
            let w_hh = value_to_tensor(&args[4])?;
            let b_ih = value_to_tensor(&args[5])?;
            let b_hh = value_to_tensor(&args[6])?;
            let (h_new, c_new) = crate::ml::lstm_cell(x, h_prev, c_prev, w_ih, w_hh, b_ih, b_hh)?;
            Ok(Some(Value::Tuple(Rc::new(vec![
                Value::Tensor(h_new),
                Value::Tensor(c_new),
            ]))))
        }

        // ── GRU cell ────────────────────────────────────────────────
        "gru_cell" => {
            if args.len() != 6 {
                return Err("gru_cell requires 6 Tensor arguments: x, h_prev, w_ih, w_hh, b_ih, b_hh".into());
            }
            let x = value_to_tensor(&args[0])?;
            let h_prev = value_to_tensor(&args[1])?;
            let w_ih = value_to_tensor(&args[2])?;
            let w_hh = value_to_tensor(&args[3])?;
            let b_ih = value_to_tensor(&args[4])?;
            let b_hh = value_to_tensor(&args[5])?;
            let h_new = crate::ml::gru_cell(x, h_prev, w_ih, w_hh, b_ih, b_hh)?;
            Ok(Some(Value::Tensor(h_new)))
        }

        // ── Multi-Head Attention ────────────────────────────────────
        "multi_head_attention" => {
            if args.len() != 12 {
                return Err("multi_head_attention requires 12 arguments: q, k, v, w_q, w_k, w_v, w_o, b_q, b_k, b_v, b_o, num_heads".into());
            }
            let q = value_to_tensor(&args[0])?;
            let k = value_to_tensor(&args[1])?;
            let v = value_to_tensor(&args[2])?;
            let w_q = value_to_tensor(&args[3])?;
            let w_k = value_to_tensor(&args[4])?;
            let w_v = value_to_tensor(&args[5])?;
            let w_o = value_to_tensor(&args[6])?;
            let b_q = value_to_tensor(&args[7])?;
            let b_k = value_to_tensor(&args[8])?;
            let b_v = value_to_tensor(&args[9])?;
            let b_o = value_to_tensor(&args[10])?;
            let num_heads = value_to_usize(&args[11])?;
            let out = crate::ml::multi_head_attention(
                q, k, v, w_q, w_k, w_v, w_o, b_q, b_k, b_v, b_o, num_heads,
            )?;
            Ok(Some(Value::Tensor(out)))
        }

        // ── AR fit (Yule-Walker) ────────────────────────────────────
        "ar_fit" => {
            if args.len() != 2 {
                return Err("ar_fit requires 2 arguments: data (array), p (int)".into());
            }
            let data = value_to_f64_vec(&args[0])?;
            let p = value_to_usize(&args[1])?;
            let coeffs = crate::timeseries::ar_fit(&data, p)?;
            Ok(Some(Value::Array(Rc::new(
                coeffs.into_iter().map(Value::Float).collect(),
            ))))
        }

        // ── ARIMA differencing ──────────────────────────────────────
        "arima_diff" => {
            if args.len() != 2 {
                return Err("arima_diff requires 2 arguments: data (array), d (int)".into());
            }
            let data = value_to_f64_vec(&args[0])?;
            let d = value_to_usize(&args[1])?;
            let result = crate::timeseries::arima_diff(&data, d);
            Ok(Some(Value::Array(Rc::new(
                result.into_iter().map(Value::Float).collect(),
            ))))
        }

        // ── AR forecast ─────────────────────────────────────────────
        "ar_forecast" => {
            if args.len() != 3 {
                return Err("ar_forecast requires 3 arguments: coeffs (array), history (array), steps (int)".into());
            }
            let coeffs = value_to_f64_vec(&args[0])?;
            let history = value_to_f64_vec(&args[1])?;
            let steps = value_to_usize(&args[2])?;
            let result = crate::timeseries::ar_forecast(&coeffs, &history, steps)?;
            Ok(Some(Value::Array(Rc::new(
                result.into_iter().map(Value::Float).collect(),
            ))))
        }

        // ── Phase 5: Preprocessing builtins ─────────────────────────────
        "fillna" => {
            if args.len() != 2 { return Err("fillna requires 2 arguments (array, fill_value)".into()); }
            let arr = match &args[0] {
                Value::Array(a) => a.as_ref().clone(),
                _ => return Err(format!("fillna: first argument must be Array, got {}", args[0].type_name())),
            };
            let fill = &args[1];
            let result: Vec<Value> = arr.iter().map(|v| {
                match v {
                    Value::Na => fill.clone(),
                    Value::Void => fill.clone(),
                    Value::Float(f) if f.is_nan() => fill.clone(),
                    other => other.clone(),
                }
            }).collect();
            Ok(Some(Value::Array(Rc::new(result))))
        }

        "is_na" => {
            if args.len() != 1 { return Err("is_na requires 1 argument".into()); }
            let result = matches!(&args[0], Value::Na);
            Ok(Some(Value::Bool(result)))
        }

        "is_not_null" => {
            if args.len() != 1 { return Err("is_not_null requires 1 argument".into()); }
            let result = match &args[0] {
                Value::Na => false,
                Value::Void => false,
                Value::Float(f) => !f.is_nan(),
                _ => true,
            };
            Ok(Some(Value::Bool(result)))
        }

        "drop_na" => {
            if args.len() != 1 { return Err("drop_na requires 1 argument (array)".into()); }
            let arr = match &args[0] {
                Value::Array(a) => a.as_ref().clone(),
                _ => return Err(format!("drop_na: first argument must be Array, got {}", args[0].type_name())),
            };
            let result: Vec<Value> = arr.into_iter().filter(|v| !matches!(v, Value::Na)).collect();
            Ok(Some(Value::Array(Rc::new(result))))
        }

        "interpolate_linear" => {
            if args.len() != 1 { return Err("interpolate_linear requires 1 argument (array of f64)".into()); }
            let data = value_to_f64_vec(&args[0])?;
            let n = data.len();
            if n == 0 {
                return Ok(Some(Value::Array(Rc::new(vec![]))));
            }
            let mut result = data.clone();

            // Find first and last non-NaN for edge fill
            let first_valid = result.iter().position(|x| !x.is_nan());
            let last_valid = result.iter().rposition(|x| !x.is_nan());

            if let (Some(fv), Some(lv)) = (first_valid, last_valid) {
                // Backward-fill leading NaNs
                for i in 0..fv {
                    result[i] = result[fv];
                }
                // Forward-fill trailing NaNs
                for i in (lv + 1)..n {
                    result[i] = result[lv];
                }
                // Linearly interpolate interior NaNs
                let mut i = fv + 1;
                while i < lv {
                    if result[i].is_nan() {
                        // Find the next non-NaN
                        let start = i - 1;
                        let mut end = i + 1;
                        while end < n && result[end].is_nan() {
                            end += 1;
                        }
                        let v0 = result[start];
                        let v1 = result[end];
                        let span = (end - start) as f64;
                        for j in (start + 1)..end {
                            let t = (j - start) as f64 / span;
                            // Linear interpolation: v0 + t * (v1 - v0)
                            // Using Kahan-style: compute as v0*(1-t) + v1*t
                            use cjc_repro::KahanAccumulatorF64;
                            let mut acc = KahanAccumulatorF64::new();
                            acc.add(v0 * (1.0 - t));
                            acc.add(v1 * t);
                            result[j] = acc.finalize();
                        }
                        i = end + 1;
                    } else {
                        i += 1;
                    }
                }
            }
            // If no valid values, result stays all NaN

            Ok(Some(Value::Array(Rc::new(
                result.into_iter().map(Value::Float).collect(),
            ))))
        }

        "coalesce" => {
            if args.is_empty() { return Err("coalesce requires at least 1 argument".into()); }
            // Scalar mode: coalesce(val1, val2, ...) → first non-NA/non-Void
            let first_is_array = matches!(&args[0], Value::Array(_));
            if args.len() == 2 && first_is_array {
                // Array mode: coalesce(array_a, array_b) → element-wise
                let a = match &args[0] {
                    Value::Array(a) => a.as_ref().clone(),
                    _ => unreachable!(),
                };
                let b = match &args[1] {
                    Value::Array(b) => b.as_ref().clone(),
                    _ => return Err(format!("coalesce: second argument must be Array, got {}", args[1].type_name())),
                };
                if a.len() != b.len() {
                    return Err(format!("coalesce: arrays must have equal length, got {} and {}", a.len(), b.len()));
                }
                let result: Vec<Value> = a.iter().zip(b.iter()).map(|(va, vb)| {
                    let is_null_a = matches!(va, Value::Na) || matches!(va, Value::Void) || matches!(va, Value::Float(f) if f.is_nan());
                    if is_null_a { vb.clone() } else { va.clone() }
                }).collect();
                Ok(Some(Value::Array(Rc::new(result))))
            } else {
                // Scalar mode: return first non-NA, non-Void value
                for arg in args {
                    let is_null = matches!(arg, Value::Na) || matches!(arg, Value::Void) || matches!(arg, Value::Float(f) if f.is_nan());
                    if !is_null { return Ok(Some(arg.clone())); }
                }
                // All null → return last arg (or NA)
                Ok(Some(args.last().cloned().unwrap_or(Value::Na)))
            }
        }

        "cut" => {
            if args.len() != 2 { return Err("cut requires 2 arguments (array, breaks)".into()); }
            let data = value_to_f64_vec(&args[0])?;
            let breaks = value_to_f64_vec(&args[1])?;
            if breaks.is_empty() {
                return Err("cut: breaks array must not be empty".into());
            }
            if crate::stats::has_nan(&breaks) {
                return Err("cut: a break is NaN".into());
            }
            let mut sorted_breaks = breaks.clone();
            sorted_breaks.sort_by(crate::stats::order);
            let labels: Vec<Value> = data.iter().map(|&x| {
                // NaN belongs to no bin: it is missing, as in R and pandas.
                if x.is_nan() {
                    return Value::Na;
                }
                // Find the bin
                let label = if x <= sorted_breaks[0] {
                    format!("(-inf,{}]", sorted_breaks[0])
                } else if x > sorted_breaks[sorted_breaks.len() - 1] {
                    format!("({},inf)", sorted_breaks[sorted_breaks.len() - 1])
                } else {
                    let mut found = String::new();
                    for i in 1..sorted_breaks.len() {
                        if x <= sorted_breaks[i] {
                            found = format!("({},{}]", sorted_breaks[i - 1], sorted_breaks[i]);
                            break;
                        }
                    }
                    if found.is_empty() {
                        // x is exactly at the last break
                        format!("({},inf)", sorted_breaks[sorted_breaks.len() - 1])
                    } else {
                        found
                    }
                };
                Value::String(Rc::new(label))
            }).collect();
            Ok(Some(Value::Array(Rc::new(labels))))
        }

        "qcut" => {
            if args.len() != 2 { return Err("qcut requires 2 arguments (array, n_bins)".into()); }
            let data = value_to_f64_vec(&args[0])?;
            let n = value_to_usize(&args[1])?;
            if n == 0 {
                return Err("qcut: n_bins must be > 0".into());
            }
            if crate::stats::has_nan(&data) {
                return Err("qcut: the data holds a NaN, so it has no quantiles".into());
            }
            // Compute quantile break points
            let mut breaks = Vec::with_capacity(n - 1);
            for i in 1..n {
                let p = i as f64 / n as f64;
                let q = crate::stats::quantile(&data, p)?;
                breaks.push(q);
            }
            // Deduplicate breaks (can happen with repeated values)
            breaks.dedup_by(|a, b| *a == *b);

            // Re-dispatch to cut logic
            let mut sorted_breaks = breaks.clone();
            sorted_breaks.sort_by(crate::stats::order);
            let labels: Vec<Value> = data.iter().map(|&x| {
                let label = if sorted_breaks.is_empty() || x <= sorted_breaks[0] {
                    format!("(-inf,{}]", sorted_breaks.first().copied().unwrap_or(x))
                } else if x > sorted_breaks[sorted_breaks.len() - 1] {
                    format!("({},inf)", sorted_breaks[sorted_breaks.len() - 1])
                } else {
                    let mut found = String::new();
                    for i in 1..sorted_breaks.len() {
                        if x <= sorted_breaks[i] {
                            found = format!("({},{}]", sorted_breaks[i - 1], sorted_breaks[i]);
                            break;
                        }
                    }
                    if found.is_empty() {
                        format!("({},inf)", sorted_breaks[sorted_breaks.len() - 1])
                    } else {
                        found
                    }
                };
                Value::String(Rc::new(label))
            }).collect();
            Ok(Some(Value::Array(Rc::new(labels))))
        }

        "min_max_scale" => {
            if args.len() != 3 { return Err("min_max_scale requires 3 arguments (array, low, high)".into()); }
            let data = value_to_f64_vec(&args[0])?;
            let low = value_to_f64(&args[1])?;
            let high = value_to_f64(&args[2])?;
            if data.is_empty() {
                return Ok(Some(Value::Array(Rc::new(vec![]))));
            }
            let mut min_val = f64::INFINITY;
            let mut max_val = f64::NEG_INFINITY;
            for &x in &data {
                if x < min_val { min_val = x; }
                if x > max_val { max_val = x; }
            }
            let range = max_val - min_val;
            let result: Vec<Value> = if range == 0.0 {
                // All values are the same — map to midpoint
                let mid = (low + high) / 2.0;
                data.iter().map(|_| Value::Float(mid)).collect()
            } else {
                data.iter().map(|&x| {
                    use cjc_repro::KahanAccumulatorF64;
                    let t = (x - min_val) / range;
                    let mut acc = KahanAccumulatorF64::new();
                    acc.add(low * (1.0 - t));
                    acc.add(high * t);
                    Value::Float(acc.finalize())
                }).collect()
            };
            Ok(Some(Value::Array(Rc::new(result))))
        }

        "robust_scale" => {
            if args.len() != 1 { return Err("robust_scale requires 1 argument (array)".into()); }
            let data = value_to_f64_vec(&args[0])?;
            if data.is_empty() {
                return Ok(Some(Value::Array(Rc::new(vec![]))));
            }
            let med = crate::stats::median(&data)?;
            let iqr_val = crate::stats::iqr(&data)?;
            let result: Vec<Value> = if iqr_val == 0.0 {
                data.iter().map(|&x| Value::Float(x - med)).collect()
            } else {
                data.iter().map(|&x| Value::Float((x - med) / iqr_val)).collect()
            };
            Ok(Some(Value::Array(Rc::new(result))))
        }

        // ── Categorical / Factor builtins ───────────────────────────────────
        "as_factor" => {
            // Convert a string array to a Factor struct: { levels: [String], codes: [Int] }
            if args.len() != 1 { return Err("as_factor requires 1 argument (string array)".into()); }
            let arr = match &args[0] {
                Value::Array(a) => a.as_ref().clone(),
                _ => return Err("as_factor: argument must be Array of strings".into()),
            };
            // Build levels in order of first appearance (deterministic)
            let mut levels: Vec<String> = Vec::new();
            let mut level_index = std::collections::BTreeMap::new();
            let mut codes: Vec<Value> = Vec::with_capacity(arr.len());
            for item in &arr {
                let s = match item {
                    Value::String(s) => s.as_str().to_string(),
                    _ => format!("{}", item),
                };
                let idx = if let Some(&idx) = level_index.get(&s) {
                    idx
                } else {
                    let idx = levels.len() as i64;
                    level_index.insert(s.clone(), idx);
                    levels.push(s);
                    idx
                };
                codes.push(Value::Int(idx));
            }
            let level_values: Vec<Value> = levels.into_iter()
                .map(|s| Value::String(Rc::new(s)))
                .collect();
            let mut fields = std::collections::BTreeMap::new();
            fields.insert("__type".to_string(), Value::String(Rc::new("Factor".to_string())));
            fields.insert("levels".to_string(), Value::Array(Rc::new(level_values)));
            fields.insert("codes".to_string(), Value::Array(Rc::new(codes)));
            Ok(Some(Value::Struct { name: "Factor".to_string(), fields }))
        }

        "factor_levels" => {
            // Extract the levels array from a Factor struct
            if args.len() != 1 { return Err("factor_levels requires 1 argument (Factor)".into()); }
            match &args[0] {
                Value::Struct { name, fields } if name == "Factor" => {
                    match fields.get("levels") {
                        Some(v) => Ok(Some(v.clone())),
                        None => Err("factor_levels: Factor missing 'levels' field".into()),
                    }
                }
                _ => Err("factor_levels: argument must be a Factor".into()),
            }
        }

        "factor_codes" => {
            // Extract the codes array from a Factor struct
            if args.len() != 1 { return Err("factor_codes requires 1 argument (Factor)".into()); }
            match &args[0] {
                Value::Struct { name, fields } if name == "Factor" => {
                    match fields.get("codes") {
                        Some(v) => Ok(Some(v.clone())),
                        None => Err("factor_codes: Factor missing 'codes' field".into()),
                    }
                }
                _ => Err("factor_codes: argument must be a Factor".into()),
            }
        }

        "fct_relevel" => {
            // Reorder factor levels: fct_relevel(factor, new_order_array)
            if args.len() != 2 { return Err("fct_relevel requires 2 arguments (Factor, new_level_order)".into()); }
            let (old_levels, old_codes) = match &args[0] {
                Value::Struct { name, fields } if name == "Factor" => {
                    let levels = match fields.get("levels") {
                        Some(Value::Array(a)) => a.as_ref().clone(),
                        _ => return Err("fct_relevel: Factor missing 'levels'".into()),
                    };
                    let codes = match fields.get("codes") {
                        Some(Value::Array(a)) => a.as_ref().clone(),
                        _ => return Err("fct_relevel: Factor missing 'codes'".into()),
                    };
                    (levels, codes)
                }
                _ => return Err("fct_relevel: first argument must be a Factor".into()),
            };
            let new_order = match &args[1] {
                Value::Array(a) => a.as_ref().clone(),
                _ => return Err("fct_relevel: second argument must be array of level strings".into()),
            };
            // Build old level strings
            let old_strs: Vec<String> = old_levels.iter().map(|v| match v {
                Value::String(s) => s.as_str().to_string(),
                _ => format!("{}", v),
            }).collect();
            // Build new order strings
            let new_strs: Vec<String> = new_order.iter().map(|v| match v {
                Value::String(s) => s.as_str().to_string(),
                _ => format!("{}", v),
            }).collect();
            // Build mapping: old_index → new_index
            let mut remap = std::collections::BTreeMap::new();
            for (old_idx, s) in old_strs.iter().enumerate() {
                if let Some(new_idx) = new_strs.iter().position(|ns| ns == s) {
                    remap.insert(old_idx as i64, new_idx as i64);
                }
            }
            // Recode
            let new_codes: Vec<Value> = old_codes.iter().map(|v| {
                if let Value::Int(c) = v {
                    Value::Int(remap.get(c).copied().unwrap_or(*c))
                } else { v.clone() }
            }).collect();
            let new_level_values: Vec<Value> = new_strs.into_iter()
                .map(|s| Value::String(Rc::new(s)))
                .collect();
            let mut fields = std::collections::BTreeMap::new();
            fields.insert("__type".to_string(), Value::String(Rc::new("Factor".to_string())));
            fields.insert("levels".to_string(), Value::Array(Rc::new(new_level_values)));
            fields.insert("codes".to_string(), Value::Array(Rc::new(new_codes)));
            Ok(Some(Value::Struct { name: "Factor".to_string(), fields }))
        }

        "fct_lump" => {
            // Lump rare factor levels into "Other": fct_lump(factor, n)
            // Keeps the top `n` most frequent levels, lumps rest into "Other"
            if args.len() != 2 { return Err("fct_lump requires 2 arguments (Factor, n)".into()); }
            let (old_levels, old_codes) = match &args[0] {
                Value::Struct { name, fields } if name == "Factor" => {
                    let levels = match fields.get("levels") {
                        Some(Value::Array(a)) => a.as_ref().clone(),
                        _ => return Err("fct_lump: Factor missing 'levels'".into()),
                    };
                    let codes = match fields.get("codes") {
                        Some(Value::Array(a)) => a.as_ref().clone(),
                        _ => return Err("fct_lump: Factor missing 'codes'".into()),
                    };
                    (levels, codes)
                }
                _ => return Err("fct_lump: first argument must be a Factor".into()),
            };
            let n = match &args[1] {
                Value::Int(n) => *n as usize,
                _ => return Err("fct_lump: second argument must be Int".into()),
            };
            // Count frequency of each code
            let mut freq = std::collections::BTreeMap::new();
            for v in &old_codes {
                if let Value::Int(c) = v { *freq.entry(*c).or_insert(0usize) += 1; }
            }
            // Sort by frequency descending (then by code for determinism)
            let mut freq_vec: Vec<(i64, usize)> = freq.into_iter().collect();
            freq_vec.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
            // Top n codes to keep
            let keep_codes: std::collections::BTreeSet<i64> = freq_vec.iter().take(n).map(|(c, _)| *c).collect();
            // Build new levels: kept levels + "Other"
            let old_strs: Vec<String> = old_levels.iter().map(|v| match v {
                Value::String(s) => s.as_str().to_string(),
                _ => format!("{}", v),
            }).collect();
            let mut new_levels: Vec<String> = Vec::new();
            let mut code_remap = std::collections::BTreeMap::new();
            for (old_idx, s) in old_strs.iter().enumerate() {
                if keep_codes.contains(&(old_idx as i64)) {
                    let new_idx = new_levels.len() as i64;
                    code_remap.insert(old_idx as i64, new_idx);
                    new_levels.push(s.clone());
                }
            }
            let other_idx = new_levels.len() as i64;
            new_levels.push("Other".to_string());
            // Recode
            let new_codes: Vec<Value> = old_codes.iter().map(|v| {
                if let Value::Int(c) = v {
                    Value::Int(*code_remap.get(c).unwrap_or(&other_idx))
                } else { v.clone() }
            }).collect();
            let new_level_values: Vec<Value> = new_levels.into_iter()
                .map(|s| Value::String(Rc::new(s)))
                .collect();
            let mut fields = std::collections::BTreeMap::new();
            fields.insert("__type".to_string(), Value::String(Rc::new("Factor".to_string())));
            fields.insert("levels".to_string(), Value::Array(Rc::new(new_level_values)));
            fields.insert("codes".to_string(), Value::Array(Rc::new(new_codes)));
            Ok(Some(Value::Struct { name: "Factor".to_string(), fields }))
        }

        "fct_count" => {
            // Count observations per level: returns array of (level, count) tuples
            if args.len() != 1 { return Err("fct_count requires 1 argument (Factor)".into()); }
            let (levels, codes) = match &args[0] {
                Value::Struct { name, fields } if name == "Factor" => {
                    let levels = match fields.get("levels") {
                        Some(Value::Array(a)) => a.as_ref().clone(),
                        _ => return Err("fct_count: Factor missing 'levels'".into()),
                    };
                    let codes = match fields.get("codes") {
                        Some(Value::Array(a)) => a.as_ref().clone(),
                        _ => return Err("fct_count: Factor missing 'codes'".into()),
                    };
                    (levels, codes)
                }
                _ => return Err("fct_count: argument must be a Factor".into()),
            };
            let mut freq = std::collections::BTreeMap::new();
            for v in &codes {
                if let Value::Int(c) = v { *freq.entry(*c).or_insert(0i64) += 1; }
            }
            let result: Vec<Value> = levels.iter().enumerate().map(|(i, lev)| {
                let count = freq.get(&(i as i64)).copied().unwrap_or(0);
                Value::Tuple(Rc::new(vec![lev.clone(), Value::Int(count)]))
            }).collect();
            Ok(Some(Value::Array(Rc::new(result))))
        }

        // ── Normality Tests ──────────────────────────────────────────────────
        "jarque_bera" => {
            if args.len() != 1 { return Err("jarque_bera requires 1 argument (data array)".into()); }
            let data = value_to_f64_vec(&args[0])?;
            let r = crate::hypothesis::jarque_bera(&data)?;
            let mut fields = std::collections::BTreeMap::new();
            fields.insert("statistic".to_string(), Value::Float(r.statistic));
            fields.insert("p_value".to_string(), Value::Float(r.p_value));
            Ok(Some(Value::Struct { name: "JarqueBeraResult".to_string(), fields }))
        }

        "anderson_darling" => {
            if args.len() != 1 { return Err("anderson_darling requires 1 argument (data array)".into()); }
            let data = value_to_f64_vec(&args[0])?;
            let r = crate::hypothesis::anderson_darling(&data)?;
            let mut fields = std::collections::BTreeMap::new();
            fields.insert("statistic".to_string(), Value::Float(r.statistic));
            fields.insert("p_value".to_string(), Value::Float(r.p_value));
            Ok(Some(Value::Struct { name: "AndersonDarlingResult".to_string(), fields }))
        }

        "ks_test" => {
            if args.len() != 1 { return Err("ks_test requires 1 argument (data array)".into()); }
            let data = value_to_f64_vec(&args[0])?;
            let r = crate::hypothesis::ks_test_normal(&data)?;
            let mut fields = std::collections::BTreeMap::new();
            fields.insert("statistic".to_string(), Value::Float(r.statistic));
            fields.insert("p_value".to_string(), Value::Float(r.p_value));
            Ok(Some(Value::Struct { name: "KSResult".to_string(), fields }))
        }

        // ── Effect Sizes ────────────────────────────────────────────────────
        "cohens_d" => {
            if args.len() != 2 { return Err("cohens_d requires 2 arguments (x, y)".into()); }
            let x = value_to_f64_vec(&args[0])?;
            let y = value_to_f64_vec(&args[1])?;
            let d = crate::hypothesis::cohens_d(&x, &y)?;
            Ok(Some(Value::Float(d)))
        }

        "eta_squared" => {
            if args.len() < 2 { return Err("eta_squared requires at least 2 group arguments".into()); }
            let groups: Vec<Vec<f64>> = args.iter().map(|a| value_to_f64_vec(a)).collect::<Result<Vec<_>, _>>()?;
            let refs: Vec<&[f64]> = groups.iter().map(|g| g.as_slice()).collect();
            let es = crate::hypothesis::eta_squared(&refs)?;
            Ok(Some(Value::Float(es)))
        }

        "cramers_v" => {
            // cramers_v(table_flat, nrows, ncols)
            if args.len() != 3 { return Err("cramers_v requires 3 arguments (table, nrows, ncols)".into()); }
            let table = value_to_f64_vec(&args[0])?;
            let nrows = match &args[1] { Value::Int(n) => *n as usize, _ => return Err("cramers_v: nrows must be Int".into()) };
            let ncols = match &args[2] { Value::Int(n) => *n as usize, _ => return Err("cramers_v: ncols must be Int".into()) };
            let v = crate::hypothesis::cramers_v(&table, nrows, ncols)?;
            Ok(Some(Value::Float(v)))
        }

        // ── Variance Tests ──────────────────────────────────────────────────
        "levene_test" => {
            if args.len() < 2 { return Err("levene_test requires at least 2 group arguments".into()); }
            let groups: Vec<Vec<f64>> = args.iter().map(|a| value_to_f64_vec(a)).collect::<Result<Vec<_>, _>>()?;
            let refs: Vec<&[f64]> = groups.iter().map(|g| g.as_slice()).collect();
            let (w, p) = crate::hypothesis::levene_test(&refs)?;
            let mut fields = std::collections::BTreeMap::new();
            fields.insert("statistic".to_string(), Value::Float(w));
            fields.insert("p_value".to_string(), Value::Float(p));
            Ok(Some(Value::Struct { name: "LeveneResult".to_string(), fields }))
        }

        "bartlett_test" => {
            if args.len() < 2 { return Err("bartlett_test requires at least 2 group arguments".into()); }
            let groups: Vec<Vec<f64>> = args.iter().map(|a| value_to_f64_vec(a)).collect::<Result<Vec<_>, _>>()?;
            let refs: Vec<&[f64]> = groups.iter().map(|g| g.as_slice()).collect();
            let (t, p) = crate::hypothesis::bartlett_test(&refs)?;
            let mut fields = std::collections::BTreeMap::new();
            fields.insert("statistic".to_string(), Value::Float(t));
            fields.insert("p_value".to_string(), Value::Float(p));
            Ok(Some(Value::Struct { name: "BartlettResult".to_string(), fields }))
        }

        // ── Sampling & Cross-Validation builtins ────────────────────────────
        "latin_hypercube" => {
            // latin_hypercube(n, dims, seed) → Tensor [n, dims]
            if args.len() != 3 { return Err("latin_hypercube requires 3 arguments (n, dims, seed)".into()); }
            let n = match &args[0] { Value::Int(n) => *n as usize, _ => return Err("latin_hypercube: n must be Int".into()) };
            let dims = match &args[1] { Value::Int(d) => *d as usize, _ => return Err("latin_hypercube: dims must be Int".into()) };
            let seed = match &args[2] { Value::Int(s) => *s as u64, _ => return Err("latin_hypercube: seed must be Int".into()) };
            let t = crate::distributions::latin_hypercube_sample(n, dims, seed);
            Ok(Some(Value::Tensor(t)))
        }

        "sobol_sequence" => {
            // sobol_sequence(n, dims) → Tensor [n, dims]
            if args.len() != 2 { return Err("sobol_sequence requires 2 arguments (n, dims)".into()); }
            let n = match &args[0] { Value::Int(n) => *n as usize, _ => return Err("sobol_sequence: n must be Int".into()) };
            let dims = match &args[1] { Value::Int(d) => *d as usize, _ => return Err("sobol_sequence: dims must be Int".into()) };
            let t = crate::distributions::sobol_sequence(n, dims);
            Ok(Some(Value::Tensor(t)))
        }

        "train_test_split" => {
            // train_test_split(n, test_fraction, seed) → (train_indices, test_indices)
            if args.len() != 3 { return Err("train_test_split requires 3 arguments (n, test_fraction, seed)".into()); }
            let n = match &args[0] { Value::Int(n) => *n as usize, _ => return Err("train_test_split: n must be Int".into()) };
            let frac = match &args[1] { Value::Float(f) => *f, Value::Int(i) => *i as f64, _ => return Err("train_test_split: test_fraction must be Float".into()) };
            let seed = match &args[2] { Value::Int(s) => *s as u64, _ => return Err("train_test_split: seed must be Int".into()) };
            let (train, test) = crate::ml::train_test_split(n, frac, seed);
            let train_vals: Vec<Value> = train.into_iter().map(|i| Value::Int(i as i64)).collect();
            let test_vals: Vec<Value> = test.into_iter().map(|i| Value::Int(i as i64)).collect();
            Ok(Some(Value::Tuple(Rc::new(vec![
                Value::Array(Rc::new(train_vals)),
                Value::Array(Rc::new(test_vals)),
            ]))))
        }

        "kfold_indices" => {
            // kfold_indices(n, k, seed) → array of (train_indices, test_indices) tuples
            if args.len() != 3 { return Err("kfold_indices requires 3 arguments (n, k, seed)".into()); }
            let n = match &args[0] { Value::Int(n) => *n as usize, _ => return Err("kfold_indices: n must be Int".into()) };
            let k = match &args[1] { Value::Int(k) => *k as usize, _ => return Err("kfold_indices: k must be Int".into()) };
            let seed = match &args[2] { Value::Int(s) => *s as u64, _ => return Err("kfold_indices: seed must be Int".into()) };
            let folds = crate::ml::kfold_indices(n, k, seed);
            let result: Vec<Value> = folds.into_iter().map(|(train, test)| {
                let train_vals: Vec<Value> = train.into_iter().map(|i| Value::Int(i as i64)).collect();
                let test_vals: Vec<Value> = test.into_iter().map(|i| Value::Int(i as i64)).collect();
                Value::Tuple(Rc::new(vec![
                    Value::Array(Rc::new(train_vals)),
                    Value::Array(Rc::new(test_vals)),
                ]))
            }).collect();
            Ok(Some(Value::Array(Rc::new(result))))
        }

        "bootstrap" => {
            // bootstrap(data, n_resamples, stat_fn, seed) → Struct { point, ci_lower, ci_upper, se }
            // stat_fn: 0=mean, 1=median
            if args.len() != 4 { return Err("bootstrap requires 4 arguments (data, n_resamples, stat_fn, seed)".into()); }
            let data = match &args[0] {
                Value::Array(a) => {
                    let mut v = Vec::with_capacity(a.len());
                    for val in a.iter() {
                        match val {
                            Value::Float(f) => v.push(*f),
                            Value::Int(i) => v.push(*i as f64),
                            _ => return Err("bootstrap: data elements must be numeric".into()),
                        }
                    }
                    v
                }
                _ => return Err("bootstrap: data must be an array".into()),
            };
            let n_resamples = match &args[1] { Value::Int(n) => *n as usize, _ => return Err("bootstrap: n_resamples must be Int".into()) };
            let stat_fn = match &args[2] { Value::Int(s) => *s as usize, _ => return Err("bootstrap: stat_fn must be Int (0=mean, 1=median)".into()) };
            let seed = match &args[3] { Value::Int(s) => *s as u64, _ => return Err("bootstrap: seed must be Int".into()) };
            let (point, ci_lower, ci_upper, se) = crate::ml::bootstrap(&data, n_resamples, stat_fn, seed)?;
            let mut fields = std::collections::BTreeMap::new();
            fields.insert("point".to_string(), Value::Float(point));
            fields.insert("ci_lower".to_string(), Value::Float(ci_lower));
            fields.insert("ci_upper".to_string(), Value::Float(ci_upper));
            fields.insert("se".to_string(), Value::Float(se));
            Ok(Some(Value::Struct {
                name: "BootstrapResult".into(),
                fields,
            }))
        }
        "permutation_test" => {
            // permutation_test(x, y, n_perms, seed) → Struct { observed_diff, p_value }
            if args.len() != 4 { return Err("permutation_test requires 4 arguments (x, y, n_perms, seed)".into()); }
            let extract_floats = |val: &Value, name: &str| -> Result<Vec<f64>, String> {
                match val {
                    Value::Array(a) => {
                        let mut v = Vec::with_capacity(a.len());
                        for el in a.iter() {
                            match el {
                                Value::Float(f) => v.push(*f),
                                Value::Int(i) => v.push(*i as f64),
                                _ => return Err(format!("permutation_test: {} elements must be numeric", name)),
                            }
                        }
                        Ok(v)
                    }
                    _ => Err(format!("permutation_test: {} must be an array", name)),
                }
            };
            let x = extract_floats(&args[0], "x")?;
            let y = extract_floats(&args[1], "y")?;
            let n_perms = match &args[2] { Value::Int(n) => *n as usize, _ => return Err("permutation_test: n_perms must be Int".into()) };
            let seed = match &args[3] { Value::Int(s) => *s as u64, _ => return Err("permutation_test: seed must be Int".into()) };
            let (observed, p_value) = crate::ml::permutation_test(&x, &y, n_perms, seed)?;
            let mut fields = std::collections::BTreeMap::new();
            fields.insert("observed_diff".to_string(), Value::Float(observed));
            fields.insert("p_value".to_string(), Value::Float(p_value));
            Ok(Some(Value::Struct {
                name: "PermutationResult".into(),
                fields,
            }))
        }

        "stratified_split" => {
            // stratified_split(labels, test_fraction, seed) → (train_indices, test_indices)
            if args.len() != 3 { return Err("stratified_split requires 3 arguments (labels, test_fraction, seed)".into()); }
            let labels = match &args[0] {
                Value::Array(a) => {
                    let mut v = Vec::with_capacity(a.len());
                    for val in a.iter() {
                        match val {
                            Value::Int(i) => v.push(*i),
                            _ => return Err("stratified_split: labels must be integer array".into()),
                        }
                    }
                    v
                }
                _ => return Err("stratified_split: labels must be an array".into()),
            };
            let frac = match &args[1] { Value::Float(f) => *f, Value::Int(i) => *i as f64, _ => return Err("stratified_split: test_fraction must be Float".into()) };
            let seed = match &args[2] { Value::Int(s) => *s as u64, _ => return Err("stratified_split: seed must be Int".into()) };
            let (train, test) = crate::ml::stratified_split(&labels, frac, seed);
            let train_vals: Vec<Value> = train.into_iter().map(|i| Value::Int(i as i64)).collect();
            let test_vals: Vec<Value> = test.into_iter().map(|i| Value::Int(i as i64)).collect();
            Ok(Some(Value::Tuple(Rc::new(vec![
                Value::Array(Rc::new(train_vals)),
                Value::Array(Rc::new(test_vals)),
            ]))))
        }

        // ── Extended Date/Time builtins ────────────────────────────────
        "parse_date" => {
            if args.len() != 2 { return Err("parse_date requires 2 arguments (string, format)".into()); }
            let s = match &args[0] { Value::String(s) => s.as_str().to_string(), _ => return Err("parse_date: first arg must be String".into()) };
            let fmt = match &args[1] { Value::String(s) => s.as_str().to_string(), _ => return Err("parse_date: second arg must be String".into()) };
            Ok(Some(Value::Int(crate::datetime::parse_date(&s, &fmt))))
        }
        "date_format" => {
            if args.len() != 2 { return Err("date_format requires 2 arguments (timestamp, format)".into()); }
            let ts = match &args[0] { Value::Int(v) => *v, Value::Float(v) => *v as i64, _ => return Err("date_format: first arg must be numeric".into()) };
            let fmt = match &args[1] { Value::String(s) => s.as_str().to_string(), _ => return Err("date_format: second arg must be String".into()) };
            Ok(Some(Value::String(Rc::new(crate::datetime::date_format_custom(ts, &fmt)))))
        }
        "year" => {
            if args.len() != 1 { return Err("year requires 1 argument (timestamp)".into()); }
            let ts = match &args[0] { Value::Int(v) => *v, Value::Float(v) => *v as i64, _ => return Err("year: arg must be numeric".into()) };
            Ok(Some(Value::Int(crate::datetime::datetime_year(ts))))
        }
        "month" => {
            if args.len() != 1 { return Err("month requires 1 argument (timestamp)".into()); }
            let ts = match &args[0] { Value::Int(v) => *v, Value::Float(v) => *v as i64, _ => return Err("month: arg must be numeric".into()) };
            Ok(Some(Value::Int(crate::datetime::datetime_month(ts))))
        }
        "day" => {
            if args.len() != 1 { return Err("day requires 1 argument (timestamp)".into()); }
            let ts = match &args[0] { Value::Int(v) => *v, Value::Float(v) => *v as i64, _ => return Err("day: arg must be numeric".into()) };
            Ok(Some(Value::Int(crate::datetime::datetime_day(ts))))
        }
        "hour" => {
            if args.len() != 1 { return Err("hour requires 1 argument (timestamp)".into()); }
            let ts = match &args[0] { Value::Int(v) => *v, Value::Float(v) => *v as i64, _ => return Err("hour: arg must be numeric".into()) };
            Ok(Some(Value::Int(crate::datetime::datetime_hour(ts))))
        }
        "minute" => {
            if args.len() != 1 { return Err("minute requires 1 argument (timestamp)".into()); }
            let ts = match &args[0] { Value::Int(v) => *v, Value::Float(v) => *v as i64, _ => return Err("minute: arg must be numeric".into()) };
            Ok(Some(Value::Int(crate::datetime::datetime_minute(ts))))
        }
        "second" => {
            if args.len() != 1 { return Err("second requires 1 argument (timestamp)".into()); }
            let ts = match &args[0] { Value::Int(v) => *v, Value::Float(v) => *v as i64, _ => return Err("second: arg must be numeric".into()) };
            Ok(Some(Value::Int(crate::datetime::datetime_second(ts))))
        }
        "date_diff" => {
            if args.len() != 3 { return Err("date_diff requires 3 arguments (ts1, ts2, unit)".into()); }
            let ts1 = match &args[0] { Value::Int(v) => *v, Value::Float(v) => *v as i64, _ => return Err("date_diff: first arg must be numeric".into()) };
            let ts2 = match &args[1] { Value::Int(v) => *v, Value::Float(v) => *v as i64, _ => return Err("date_diff: second arg must be numeric".into()) };
            let unit = match &args[2] { Value::String(s) => s.as_str().to_string(), _ => return Err("date_diff: third arg must be String".into()) };
            match crate::datetime::date_diff_units(ts1, ts2, &unit) {
                Ok(v) => Ok(Some(Value::Int(v))),
                Err(e) => Err(e),
            }
        }
        "date_add" => {
            if args.len() != 3 { return Err("date_add requires 3 arguments (ts, amount, unit)".into()); }
            let ts = match &args[0] { Value::Int(v) => *v, Value::Float(v) => *v as i64, _ => return Err("date_add: first arg must be numeric".into()) };
            let amount = match &args[1] { Value::Int(v) => *v, Value::Float(v) => *v as i64, _ => return Err("date_add: second arg must be numeric".into()) };
            let unit = match &args[2] { Value::String(s) => s.as_str().to_string(), _ => return Err("date_add: third arg must be String".into()) };
            match crate::datetime::date_add_units(ts, amount, &unit) {
                Ok(v) => Ok(Some(Value::Int(v))),
                Err(e) => Err(e),
            }
        }
        "fill_na" => {
            // Alias for fillna
            if args.len() != 2 { return Err("fill_na requires 2 arguments (array, fill_value)".into()); }
            let arr = match &args[0] {
                Value::Array(a) => a.as_ref().clone(),
                _ => return Err("fill_na: first arg must be Array".into()),
            };
            let fill = &args[1];
            let result: Vec<Value> = arr.iter().map(|v| {
                if matches!(v, Value::Na) { fill.clone() } else { v.clone() }
            }).collect();
            Ok(Some(Value::Array(Rc::new(result))))
        }

        // ── Regularized regression builtins ──────────────────────────────
        "ridge_regression" => {
            dispatch_ridge_regression(&args)
        }
        "lasso_regression" => {
            dispatch_lasso_regression(&args)
        }
        "elastic_net" => {
            dispatch_elastic_net(&args)
        }

        // ── Numerical solver infrastructure stubs (CLAUDE.md §3) ─────────
        //
        // These three builtins claim the name in dispatch so that higher-
        // level libraries (Bastion, etc.) can write call sites against a
        // stable surface today. Each stub validates the minimum reasonable
        // arity, then returns a clear "not yet implemented" error rather
        // than silently producing wrong results.
        //
        // Cross-reference: `crates/cjc-runtime/src/ode.rs` already provides
        // primitive-level Rust functions (`ode_step_euler`, `ode_step_rk4`,
        // `pde_step_diffusion`, `ode_solve_rk4/rk45`, `SymExpr::differentiate`)
        // that the future high-level wrappers can call. The vault note
        // `ODE Integration.md` documents this split. Wiring the existing
        // primitives directly into dispatch is left for the next pass —
        // the function-as-argument plumbing (closures called back into the
        // interpreter from a builtin) needs design first.
        //
        // The argument shapes here are intentionally minimal — future
        // implementations are free to extend the surface (additional
        // optional args, method selectors, etc.) without breaking the
        // current "always-errors" contract.
        //
        // Visibility note: every name added here is automatically reachable
        // from both cjc-eval and cjc-mir-exec via their `Try shared
        // (stateless) builtins` fallback — no per-executor wiring needed.
        "ode_step" => {
            // Conceptual surface: ode_step(state, dt) -> next_state
            // Future impl: ode_step(state, dt, method?, tol?) for adaptive
            // Runge-Kutta etc. Library code builds closures around this.
            if args.len() < 2 {
                return Err(format!(
                    "ode_step requires at least 2 arguments (state, dt); got {}",
                    args.len()
                ));
            }
            Err(
                "ode_step is reserved numerical-solver infrastructure (CLAUDE.md \
                 §3); not yet implemented. Track in the cjc-lang issue tracker."
                    .into(),
            )
        }
        "pde_step" => {
            // Conceptual surface: pde_step(state, dx, dt) -> next_state
            // Future impl: explicit/implicit method selectors, boundary
            // conditions, multi-dimensional grids.
            if args.len() < 3 {
                return Err(format!(
                    "pde_step requires at least 3 arguments (state, dx, dt); got {}",
                    args.len()
                ));
            }
            Err(
                "pde_step is reserved numerical-solver infrastructure (CLAUDE.md \
                 §3); not yet implemented. Track in the cjc-lang issue tracker."
                    .into(),
            )
        }
        "symbolic_derivative" => {
            // Conceptual surface: symbolic_derivative(expr, var) -> derivative
            // Future impl: parse expr string (or accept an AST node), produce
            // the symbolic derivative w.r.t. var. Distinct from cjc-ad's
            // autodiff (which operates on runtime values, not symbolic
            // expressions).
            if args.len() < 2 {
                return Err(format!(
                    "symbolic_derivative requires at least 2 arguments \
                     (expr, var); got {}",
                    args.len()
                ));
            }
            Err(
                "symbolic_derivative is reserved numerical-solver infrastructure \
                 (CLAUDE.md §3); not yet implemented. Track in the cjc-lang \
                 issue tracker."
                    .into(),
            )
        }

        // State-space-model primitives (ADR-0020/0021) live in their own
        // module; it returns Ok(None) for names it does not own.
        _ => crate::state_space::dispatch_state_space(name, args),
    }
}

/// Extract a SparseCsr reference from a Value.
fn value_to_sparse(val: &Value) -> Result<&crate::sparse::SparseCsr, String> {
    match val {
        Value::SparseTensor(s) => Ok(&**s),
        _ => Err(format!("expected SparseTensor, got {}", val.type_name())),
    }
}

// ---------------------------------------------------------------------------
// Peak RSS memory tracking (platform-specific)
// ---------------------------------------------------------------------------

/// Returns peak resident set size in kilobytes.
///
/// Platform support:
/// - **Windows**: `GetProcessMemoryInfo` → `PeakWorkingSetSize`
/// - **Linux**: Reads `/proc/self/status` → `VmHWM`
/// - **macOS**: `getrusage(RUSAGE_SELF)` → `ru_maxrss` (in bytes on macOS)
/// - **Other**: Returns 0
pub fn peak_rss_kb() -> u64 {
    #[cfg(target_os = "windows")]
    {
        peak_rss_windows()
    }
    #[cfg(target_os = "linux")]
    {
        peak_rss_linux()
    }
    #[cfg(target_os = "macos")]
    {
        peak_rss_macos()
    }
    #[cfg(not(any(target_os = "windows", target_os = "linux", target_os = "macos")))]
    {
        0
    }
}

#[cfg(target_os = "windows")]
fn peak_rss_windows() -> u64 {
    use std::mem::{size_of, MaybeUninit};

    #[repr(C)]
    #[allow(non_snake_case)]
    struct ProcessMemoryCounters {
        cb: u32,
        PageFaultCount: u32,
        PeakWorkingSetSize: usize,
        WorkingSetSize: usize,
        QuotaPeakPagedPoolUsage: usize,
        QuotaPagedPoolUsage: usize,
        QuotaPeakNonPagedPoolUsage: usize,
        QuotaNonPagedPoolUsage: usize,
        PagefileUsage: usize,
        PeakPagefileUsage: usize,
    }

    extern "system" {
        fn GetCurrentProcess() -> isize;
        fn K32GetProcessMemoryInfo(
            hProcess: isize,
            ppsmemCounters: *mut ProcessMemoryCounters,
            cb: u32,
        ) -> i32;
    }

    unsafe {
        let mut pmc = MaybeUninit::<ProcessMemoryCounters>::zeroed();
        let pmc_ref = pmc.as_mut_ptr();
        (*pmc_ref).cb = size_of::<ProcessMemoryCounters>() as u32;
        let handle = GetCurrentProcess();
        if K32GetProcessMemoryInfo(handle, pmc_ref, (*pmc_ref).cb) != 0 {
            let pmc = pmc.assume_init();
            (pmc.PeakWorkingSetSize / 1024) as u64
        } else {
            0
        }
    }
}

#[cfg(target_os = "linux")]
fn peak_rss_linux() -> u64 {
    // Read VmHWM from /proc/self/status (peak resident set size in kB).
    if let Ok(contents) = std::fs::read_to_string("/proc/self/status") {
        for line in contents.lines() {
            if line.starts_with("VmHWM:") {
                let parts: Vec<&str> = line.split_whitespace().collect();
                if parts.len() >= 2 {
                    if let Ok(kb) = parts[1].parse::<u64>() {
                        return kb;
                    }
                }
            }
        }
    }
    0
}

#[cfg(target_os = "macos")]
fn peak_rss_macos() -> u64 {
    #[repr(C)]
    struct Rusage {
        ru_utime: [i64; 2],  // timeval (tv_sec, tv_usec)
        ru_stime: [i64; 2],  // timeval
        ru_maxrss: i64,      // max resident set size (bytes on macOS)
        // ... remaining fields omitted (we only need maxrss)
        _padding: [i64; 11],
    }

    extern "C" {
        fn getrusage(who: i32, usage: *mut Rusage) -> i32;
    }

    unsafe {
        let mut usage = std::mem::MaybeUninit::<Rusage>::zeroed();
        if getrusage(0 /* RUSAGE_SELF */, usage.as_mut_ptr()) == 0 {
            let usage = usage.assume_init();
            // macOS reports in bytes, convert to KB
            (usage.ru_maxrss as u64) / 1024
        } else {
            0
        }
    }
}

// ---------------------------------------------------------------------------
// Regularized regression (ridge, lasso, elastic_net)
// ---------------------------------------------------------------------------

/// Extract a 2D tensor (n_samples x n_features) from a Value.
fn regression_extract_x(val: &Value) -> Result<(Vec<f64>, usize, usize), String> {
    let t = value_to_tensor(val)?;
    let shape = t.shape();
    if shape.len() != 2 {
        return Err(format!("regression: X must be a 2D tensor, got {}D", shape.len()));
    }
    let n = shape[0];
    let p = shape[1];
    Ok((t.to_vec(), n, p))
}

/// Extract a 1D tensor (n_samples) from a Value.
fn regression_extract_y(val: &Value) -> Result<Vec<f64>, String> {
    let t = value_to_tensor(val)?;
    let shape = t.shape();
    if shape.len() != 1 {
        return Err(format!("regression: y must be a 1D tensor, got {}D", shape.len()));
    }
    Ok(t.to_vec())
}

/// Standardize X columns: return (standardized_data, means, stds).
/// Columns with std=0 get std=1 (no scaling).
fn standardize_x(data: &[f64], n: usize, p: usize) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let mut means = vec![0.0; p];
    let mut stds = vec![0.0; p];

    // Compute column means
    for j in 0..p {
        let mut acc = cjc_repro::KahanAccumulatorF64::new();
        for i in 0..n {
            acc.add(data[i * p + j]);
        }
        means[j] = acc.finalize() / n as f64;
    }

    // Compute column stds
    for j in 0..p {
        let mut acc = cjc_repro::KahanAccumulatorF64::new();
        for i in 0..n {
            let d = data[i * p + j] - means[j];
            acc.add(d * d);
        }
        let variance = acc.finalize() / n as f64;
        stds[j] = if variance > 0.0 { variance.sqrt() } else { 1.0 };
    }

    // Standardize
    let mut standardized = vec![0.0; n * p];
    for i in 0..n {
        for j in 0..p {
            standardized[i * p + j] = (data[i * p + j] - means[j]) / stds[j];
        }
    }

    (standardized, means, stds)
}

/// Compute R-squared given y and predictions.
fn compute_r_squared(y: &[f64], predictions: &[f64]) -> f64 {
    let n = y.len();
    let mut y_acc = cjc_repro::KahanAccumulatorF64::new();
    for &v in y { y_acc.add(v); }
    let y_mean = y_acc.finalize() / n as f64;

    let mut ss_res = cjc_repro::KahanAccumulatorF64::new();
    let mut ss_tot = cjc_repro::KahanAccumulatorF64::new();
    for i in 0..n {
        let r = y[i] - predictions[i];
        ss_res.add(r * r);
        let t = y[i] - y_mean;
        ss_tot.add(t * t);
    }
    if ss_tot.finalize() == 0.0 { 1.0 } else { 1.0 - ss_res.finalize() / ss_tot.finalize() }
}

/// Build the result struct for regression.
fn regression_result_struct(
    name: &str,
    coefficients: Vec<f64>,
    intercept: f64,
    r_squared: f64,
    alpha: f64,
    n_iter: Option<i64>,
    converged: Option<bool>,
) -> Value {
    let p = coefficients.len();
    let coef_tensor = Tensor::from_vec(coefficients, &[p]).unwrap();
    let mut fields = std::collections::BTreeMap::new();
    fields.insert("coefficients".into(), Value::Tensor(coef_tensor));
    fields.insert("intercept".into(), Value::Float(intercept));
    fields.insert("r_squared".into(), Value::Float(r_squared));
    fields.insert("alpha".into(), Value::Float(alpha));
    if let Some(ni) = n_iter {
        fields.insert("n_iter".into(), Value::Int(ni));
    }
    if let Some(conv) = converged {
        fields.insert("converged".into(), Value::Bool(conv));
    }
    Value::Struct { name: name.to_string(), fields }
}

/// Ridge regression: closed-form (XtX + alpha*I)^-1 Xt y.
fn dispatch_ridge_regression(args: &[Value]) -> Result<Option<Value>, String> {
    if args.len() != 3 {
        return Err("ridge_regression requires 3 arguments (X, y, alpha)".into());
    }
    let (x_data, n, p) = regression_extract_x(&args[0])?;
    let y = regression_extract_y(&args[1])?;
    if y.len() != n {
        return Err(format!("ridge_regression: X has {} rows but y has {} elements", n, y.len()));
    }
    let alpha = match &args[2] {
        Value::Float(v) => *v,
        Value::Int(v) => *v as f64,
        _ => return Err("ridge_regression: alpha must be numeric".into()),
    };

    // Standardize X
    let (xs, means, stds) = standardize_x(&x_data, n, p);

    // Compute y_mean and center y
    let mut y_acc = cjc_repro::KahanAccumulatorF64::new();
    for &v in &y { y_acc.add(v); }
    let y_mean = y_acc.finalize() / n as f64;
    let yc: Vec<f64> = y.iter().map(|v| v - y_mean).collect();

    // Compute XtX + alpha*I (p x p)
    let mut xtx = vec![0.0; p * p];
    for j1 in 0..p {
        for j2 in j1..p {
            let mut acc = cjc_repro::KahanAccumulatorF64::new();
            for i in 0..n {
                acc.add(xs[i * p + j1] * xs[i * p + j2]);
            }
            xtx[j1 * p + j2] = acc.finalize();
            xtx[j2 * p + j1] = acc.finalize();
        }
        xtx[j1 * p + j1] += alpha;
    }

    // Compute Xt * yc (p x 1)
    let mut xty = vec![0.0; p];
    for j in 0..p {
        let mut acc = cjc_repro::KahanAccumulatorF64::new();
        for i in 0..n {
            acc.add(xs[i * p + j] * yc[i]);
        }
        xty[j] = acc.finalize();
    }

    // Solve (XtX + alpha*I) * beta = Xty via Cholesky or direct solve
    let beta_std = solve_linear_system(&xtx, &xty, p)?;

    // Convert back to original scale
    let mut coefficients = vec![0.0; p];
    let mut intercept = y_mean;
    for j in 0..p {
        coefficients[j] = beta_std[j] / stds[j];
        intercept -= coefficients[j] * means[j];
    }

    // Compute predictions and R-squared
    let mut predictions = vec![0.0; n];
    for i in 0..n {
        let mut acc = cjc_repro::KahanAccumulatorF64::new();
        acc.add(intercept);
        for j in 0..p {
            acc.add(coefficients[j] * x_data[i * p + j]);
        }
        predictions[i] = acc.finalize();
    }
    let r_squared = compute_r_squared(&y, &predictions);

    Ok(Some(regression_result_struct("RidgeResult", coefficients, intercept, r_squared, alpha, None, None)))
}

/// Lasso regression via coordinate descent.
fn dispatch_lasso_regression(args: &[Value]) -> Result<Option<Value>, String> {
    if args.len() < 3 || args.len() > 5 {
        return Err("lasso_regression requires 3-5 arguments (X, y, alpha, [max_iter], [tol])".into());
    }
    let (x_data, n, p) = regression_extract_x(&args[0])?;
    let y = regression_extract_y(&args[1])?;
    if y.len() != n {
        return Err(format!("lasso_regression: X has {} rows but y has {} elements", n, y.len()));
    }
    let alpha = match &args[2] {
        Value::Float(v) => *v,
        Value::Int(v) => *v as f64,
        _ => return Err("lasso_regression: alpha must be numeric".into()),
    };
    let max_iter = if args.len() > 3 {
        match &args[3] { Value::Int(v) => *v as usize, Value::Float(v) => *v as usize, _ => 1000 }
    } else { 1000 };
    let tol = if args.len() > 4 {
        match &args[4] { Value::Float(v) => *v, Value::Int(v) => *v as f64, _ => 1e-4 }
    } else { 1e-4 };

    let (coefficients, intercept, n_iter, converged) =
        coordinate_descent(&x_data, &y, n, p, alpha, 1.0, max_iter, tol);

    // Compute predictions and R-squared
    let mut predictions = vec![0.0; n];
    for i in 0..n {
        let mut acc = cjc_repro::KahanAccumulatorF64::new();
        acc.add(intercept);
        for j in 0..p {
            acc.add(coefficients[j] * x_data[i * p + j]);
        }
        predictions[i] = acc.finalize();
    }
    let r_squared = compute_r_squared(&y, &predictions);

    Ok(Some(regression_result_struct("LassoResult", coefficients, intercept, r_squared, alpha, Some(n_iter as i64), Some(converged))))
}

/// ElasticNet regression via coordinate descent.
fn dispatch_elastic_net(args: &[Value]) -> Result<Option<Value>, String> {
    if args.len() < 4 || args.len() > 6 {
        return Err("elastic_net requires 4-6 arguments (X, y, alpha, l1_ratio, [max_iter], [tol])".into());
    }
    let (x_data, n, p) = regression_extract_x(&args[0])?;
    let y = regression_extract_y(&args[1])?;
    if y.len() != n {
        return Err(format!("elastic_net: X has {} rows but y has {} elements", n, y.len()));
    }
    let alpha = match &args[2] {
        Value::Float(v) => *v,
        Value::Int(v) => *v as f64,
        _ => return Err("elastic_net: alpha must be numeric".into()),
    };
    let l1_ratio = match &args[3] {
        Value::Float(v) => *v,
        Value::Int(v) => *v as f64,
        _ => return Err("elastic_net: l1_ratio must be numeric".into()),
    };
    let max_iter = if args.len() > 4 {
        match &args[4] { Value::Int(v) => *v as usize, Value::Float(v) => *v as usize, _ => 1000 }
    } else { 1000 };
    let tol = if args.len() > 5 {
        match &args[5] { Value::Float(v) => *v, Value::Int(v) => *v as f64, _ => 1e-4 }
    } else { 1e-4 };

    let (coefficients, intercept, n_iter, converged) =
        coordinate_descent(&x_data, &y, n, p, alpha, l1_ratio, max_iter, tol);

    // Compute predictions and R-squared
    let mut predictions = vec![0.0; n];
    for i in 0..n {
        let mut acc = cjc_repro::KahanAccumulatorF64::new();
        acc.add(intercept);
        for j in 0..p {
            acc.add(coefficients[j] * x_data[i * p + j]);
        }
        predictions[i] = acc.finalize();
    }
    let r_squared = compute_r_squared(&y, &predictions);

    let mut fields = std::collections::BTreeMap::new();
    fields.insert("coefficients".into(), Value::Tensor(Tensor::from_vec(coefficients, &[p]).unwrap()));
    fields.insert("intercept".into(), Value::Float(intercept));
    fields.insert("r_squared".into(), Value::Float(r_squared));
    fields.insert("alpha".into(), Value::Float(alpha));
    fields.insert("l1_ratio".into(), Value::Float(l1_ratio));
    fields.insert("n_iter".into(), Value::Int(n_iter as i64));
    fields.insert("converged".into(), Value::Bool(converged));

    Ok(Some(Value::Struct { name: "ElasticNetResult".to_string(), fields }))
}

/// Coordinate descent for Lasso / ElasticNet.
///
/// Minimizes: 0.5/n * ||y - Xb - b0||^2 + alpha * l1_ratio * ||b||_1
///          + 0.5 * alpha * (1-l1_ratio) * ||b||_2^2
///
/// Returns (coefficients_in_original_scale, intercept, n_iter, converged).
fn coordinate_descent(
    x_data: &[f64], y: &[f64], n: usize, p: usize,
    alpha: f64, l1_ratio: f64, max_iter: usize, tol: f64,
) -> (Vec<f64>, f64, usize, bool) {
    // Standardize X
    let (xs, means, stds) = standardize_x(x_data, n, p);

    // Center y
    let mut y_acc = cjc_repro::KahanAccumulatorF64::new();
    for &v in y { y_acc.add(v); }
    let y_mean = y_acc.finalize() / n as f64;
    let yc: Vec<f64> = y.iter().map(|v| v - y_mean).collect();

    // Precompute X^T columns norms (each is n because standardized)
    // but we still compute for correctness with numerical precision
    let mut col_norms_sq = vec![0.0; p];
    for j in 0..p {
        let mut acc = cjc_repro::KahanAccumulatorF64::new();
        for i in 0..n {
            let v = xs[i * p + j];
            acc.add(v * v);
        }
        col_norms_sq[j] = acc.finalize();
    }

    let l1_pen = alpha * l1_ratio * n as f64;
    let l2_pen = alpha * (1.0 - l1_ratio) * n as f64;

    let mut beta = vec![0.0; p];
    let mut residual = yc.clone();
    let mut converged = false;
    let mut n_iter = 0usize;

    for iter in 0..max_iter {
        let mut max_delta: f64 = 0.0;
        for j in 0..p {
            let old_beta = beta[j];

            // Compute partial residual correlation
            let mut acc = cjc_repro::KahanAccumulatorF64::new();
            for i in 0..n {
                acc.add(xs[i * p + j] * residual[i]);
            }
            let rho = acc.finalize() + col_norms_sq[j] * old_beta;

            // Soft-thresholding
            let new_beta = soft_threshold(rho, l1_pen) / (col_norms_sq[j] + l2_pen);

            // Update residual
            let delta = new_beta - old_beta;
            if delta != 0.0 {
                for i in 0..n {
                    residual[i] -= xs[i * p + j] * delta;
                }
            }
            beta[j] = new_beta;
            let abs_delta = delta.abs();
            if abs_delta > max_delta { max_delta = abs_delta; }
        }
        n_iter = iter + 1;
        if max_delta < tol {
            converged = true;
            break;
        }
    }

    // Convert back to original scale
    let mut coefficients = vec![0.0; p];
    let mut intercept = y_mean;
    for j in 0..p {
        coefficients[j] = beta[j] / stds[j];
        intercept -= coefficients[j] * means[j];
    }

    (coefficients, intercept, n_iter, converged)
}

/// Soft-thresholding operator for Lasso/ElasticNet.
fn soft_threshold(rho: f64, lambda: f64) -> f64 {
    if rho > lambda {
        rho - lambda
    } else if rho < -lambda {
        rho + lambda
    } else {
        0.0
    }
}

/// Solve a positive-definite linear system A*x = b via Cholesky decomposition.
/// A is p x p stored row-major, b is p x 1.
fn solve_linear_system(a: &[f64], b: &[f64], p: usize) -> Result<Vec<f64>, String> {
    // Cholesky decomposition: A = L * L^T
    let mut l = vec![0.0; p * p];
    for j in 0..p {
        let mut sum = cjc_repro::KahanAccumulatorF64::new();
        for k in 0..j {
            sum.add(l[j * p + k] * l[j * p + k]);
        }
        let diag = a[j * p + j] - sum.finalize();
        if diag <= 0.0 {
            return Err("ridge_regression: matrix not positive definite (try increasing alpha)".into());
        }
        l[j * p + j] = diag.sqrt();
        for i in (j + 1)..p {
            let mut sum2 = cjc_repro::KahanAccumulatorF64::new();
            for k in 0..j {
                sum2.add(l[i * p + k] * l[j * p + k]);
            }
            l[i * p + j] = (a[i * p + j] - sum2.finalize()) / l[j * p + j];
        }
    }

    // Forward substitution: L * z = b
    let mut z = vec![0.0; p];
    for i in 0..p {
        let mut acc = cjc_repro::KahanAccumulatorF64::new();
        for k in 0..i {
            acc.add(l[i * p + k] * z[k]);
        }
        z[i] = (b[i] - acc.finalize()) / l[i * p + i];
    }

    // Back substitution: L^T * x = z
    let mut x = vec![0.0; p];
    for i in (0..p).rev() {
        let mut acc = cjc_repro::KahanAccumulatorF64::new();
        for k in (i + 1)..p {
            acc.add(l[k * p + i] * x[k]);
        }
        x[i] = (z[i] - acc.finalize()) / l[i * p + i];
    }

    Ok(x)
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_peak_rss_returns_nonzero() {
        let rss = peak_rss_kb();
        // On any platform we support, peak RSS should be > 0 for a running process.
        assert!(rss > 0, "peak_rss_kb() should return non-zero, got {rss}");
    }

    #[test]
    fn test_peak_rss_builtin_dispatch() {
        let result = dispatch_builtin("peak_rss", &[]);
        match result {
            Ok(Some(Value::Int(kb))) => {
                assert!(kb > 0, "peak_rss should return positive value, got {kb}");
            }
            other => panic!("Expected Ok(Some(Int)), got: {other:?}"),
        }
    }

    #[test]
    fn test_complex_constructor() {
        let result = dispatch_builtin("Complex", &[Value::Float(3.0), Value::Float(4.0)]);
        match result {
            Ok(Some(Value::Complex(c))) => {
                assert_eq!(c.re, 3.0);
                assert_eq!(c.im, 4.0);
            }
            _ => panic!("expected Complex value"),
        }
    }

    #[test]
    fn test_complex_constructor_from_ints() {
        let result = dispatch_builtin("Complex", &[Value::Int(1), Value::Int(-2)]);
        match result {
            Ok(Some(Value::Complex(c))) => {
                assert_eq!(c.re, 1.0);
                assert_eq!(c.im, -2.0);
            }
            _ => panic!("expected Complex value"),
        }
    }

    #[test]
    fn test_complex_real_only() {
        let result = dispatch_builtin("Complex", &[Value::Float(5.0)]);
        match result {
            Ok(Some(Value::Complex(c))) => {
                assert_eq!(c.re, 5.0);
                assert_eq!(c.im, 0.0);
            }
            _ => panic!("expected Complex value"),
        }
    }

    #[test]
    fn test_to_string() {
        let result = dispatch_builtin("to_string", &[Value::Int(42)]);
        match result {
            Ok(Some(Value::String(s))) => assert_eq!(s.as_str(), "42"),
            _ => panic!("expected String value"),
        }
    }

    #[test]
    fn test_len_array() {
        let arr = Value::Array(Rc::new(vec![Value::Int(1), Value::Int(2), Value::Int(3)]));
        let result = dispatch_builtin("len", &[arr]);
        assert!(matches!(result, Ok(Some(Value::Int(3)))));
    }

    #[test]
    fn test_len_string() {
        let s = Value::String(Rc::new("hello".to_string()));
        let result = dispatch_builtin("len", &[s]);
        assert!(matches!(result, Ok(Some(Value::Int(5)))));
    }

    #[test]
    fn test_assert_pass() {
        let result = dispatch_builtin("assert", &[Value::Bool(true)]);
        assert!(matches!(result, Ok(Some(Value::Void))));
    }

    #[test]
    fn test_assert_fail() {
        let result = dispatch_builtin("assert", &[Value::Bool(false)]);
        assert!(result.is_err());
    }

    #[test]
    fn test_assert_eq_pass() {
        let result = dispatch_builtin("assert_eq", &[Value::Int(42), Value::Int(42)]);
        assert!(matches!(result, Ok(Some(Value::Void))));
    }

    #[test]
    fn test_assert_eq_fail() {
        let result = dispatch_builtin("assert_eq", &[Value::Int(1), Value::Int(2)]);
        assert!(result.is_err());
    }

    #[test]
    fn test_sqrt() {
        let result = dispatch_builtin("sqrt", &[Value::Float(4.0)]);
        match result {
            Ok(Some(Value::Float(v))) => assert_eq!(v, 2.0),
            _ => panic!("expected Float"),
        }
    }

    #[test]
    fn test_abs_float() {
        let result = dispatch_builtin("abs", &[Value::Float(-3.14)]);
        match result {
            Ok(Some(Value::Float(v))) => assert_eq!(v, 3.14),
            _ => panic!("expected Float"),
        }
    }

    #[test]
    fn test_abs_int() {
        let result = dispatch_builtin("abs", &[Value::Int(-42)]);
        assert!(matches!(result, Ok(Some(Value::Int(42)))));
    }

    #[test]
    fn test_floor() {
        let result = dispatch_builtin("floor", &[Value::Float(3.7)]);
        match result {
            Ok(Some(Value::Float(v))) => assert_eq!(v, 3.0),
            _ => panic!("expected Float"),
        }
    }

    #[test]
    fn test_int_conversion() {
        let result = dispatch_builtin("int", &[Value::Float(3.9)]);
        assert!(matches!(result, Ok(Some(Value::Int(3)))));
    }

    #[test]
    fn test_float_conversion() {
        let result = dispatch_builtin("float", &[Value::Int(42)]);
        match result {
            Ok(Some(Value::Float(v))) => assert_eq!(v, 42.0),
            _ => panic!("expected Float"),
        }
    }

    #[test]
    fn test_isnan() {
        let result = dispatch_builtin("isnan", &[Value::Float(f64::NAN)]);
        assert!(matches!(result, Ok(Some(Value::Bool(true)))));

        let result = dispatch_builtin("isnan", &[Value::Float(1.0)]);
        assert!(matches!(result, Ok(Some(Value::Bool(false)))));

        let result = dispatch_builtin("isnan", &[Value::Int(0)]);
        assert!(matches!(result, Ok(Some(Value::Bool(false)))));
    }

    #[test]
    fn test_isinf() {
        let result = dispatch_builtin("isinf", &[Value::Float(f64::INFINITY)]);
        assert!(matches!(result, Ok(Some(Value::Bool(true)))));

        let result = dispatch_builtin("isinf", &[Value::Float(1.0)]);
        assert!(matches!(result, Ok(Some(Value::Bool(false)))));
    }

    #[test]
    fn test_push() {
        let arr = Value::Array(Rc::new(vec![Value::Int(1)]));
        let result = dispatch_builtin("push", &[arr, Value::Int(2)]);
        match result {
            Ok(Some(Value::Array(a))) => {
                assert_eq!(a.len(), 2);
                assert!(matches!(&a[1], Value::Int(2)));
            }
            _ => panic!("expected Array"),
        }
    }

    #[test]
    fn test_sort() {
        let arr = Value::Array(Rc::new(vec![
            Value::Float(3.0),
            Value::Float(1.0),
            Value::Float(2.0),
        ]));
        let result = dispatch_builtin("sort", &[arr]);
        match result {
            Ok(Some(Value::Array(a))) => {
                assert!(matches!(&a[0], Value::Float(v) if *v == 1.0));
                assert!(matches!(&a[1], Value::Float(v) if *v == 2.0));
                assert!(matches!(&a[2], Value::Float(v) if *v == 3.0));
            }
            _ => panic!("expected sorted Array"),
        }
    }

    #[test]
    fn test_unknown_builtin_returns_none() {
        let result = dispatch_builtin("unknown_function", &[]);
        assert!(matches!(result, Ok(None)));
    }

    #[test]
    fn test_tensor_zeros() {
        let shape = Value::Array(Rc::new(vec![Value::Int(2), Value::Int(3)]));
        let result = dispatch_builtin("Tensor.zeros", &[shape]);
        match result {
            Ok(Some(Value::Tensor(t))) => {
                assert_eq!(t.shape(), &[2, 3]);
            }
            _ => panic!("expected Tensor"),
        }
    }

    #[test]
    fn test_values_equal() {
        let values_equal = |a, b| crate::equality::equal(a, b).unwrap();
        assert!(values_equal(&Value::Int(42), &Value::Int(42)));
        assert!(!values_equal(&Value::Int(1), &Value::Int(2)));
        assert!(values_equal(&Value::Float(3.14), &Value::Float(3.14)));
        assert!(values_equal(&Value::Bool(true), &Value::Bool(true)));
        assert!(values_equal(&Value::Void, &Value::Void));
        assert!(values_equal(&Value::Int(1), &Value::Float(1.0))); // as `1 == 1.0`
    }

    #[test]
    fn test_value_to_shape() {
        let arr = Value::Array(Rc::new(vec![Value::Int(2), Value::Int(3), Value::Int(4)]));
        assert_eq!(value_to_shape(&arr).unwrap(), vec![2, 3, 4]);
    }

    #[test]
    fn test_value_to_shape_negative_rejected() {
        let arr = Value::Array(Rc::new(vec![Value::Int(-1)]));
        assert!(value_to_shape(&arr).is_err());
    }

    #[test]
    fn test_value_to_f64_vec() {
        let arr = Value::Array(Rc::new(vec![
            Value::Float(1.0),
            Value::Int(2),
            Value::Float(3.5),
        ]));
        assert_eq!(value_to_f64_vec(&arr).unwrap(), vec![1.0, 2.0, 3.5]);
    }

    #[test]
    fn test_log_float() {
        let result = dispatch_builtin("log", &[Value::Float(1.0)]);
        match result {
            Ok(Some(Value::Float(v))) => assert!((v - 0.0).abs() < 1e-15),
            _ => panic!("expected Float"),
        }
    }

    #[test]
    fn test_log_e() {
        let result = dispatch_builtin("log", &[Value::Float(std::f64::consts::E)]);
        match result {
            Ok(Some(Value::Float(v))) => assert!((v - 1.0).abs() < 1e-15),
            _ => panic!("expected Float"),
        }
    }

    #[test]
    fn test_exp_float() {
        let result = dispatch_builtin("exp", &[Value::Float(0.0)]);
        match result {
            Ok(Some(Value::Float(v))) => assert!((v - 1.0).abs() < 1e-15),
            _ => panic!("expected Float"),
        }
    }

    #[test]
    fn test_exp_one() {
        let result = dispatch_builtin("exp", &[Value::Float(1.0)]);
        match result {
            Ok(Some(Value::Float(v))) => assert!((v - std::f64::consts::E).abs() < 1e-15),
            _ => panic!("expected Float"),
        }
    }

    #[test]
    fn test_categorical_sample_deterministic() {
        let probs = Tensor::from_vec(vec![0.0, 0.0, 1.0], &[3]).unwrap();
        // u=0.5, cumsum: 0.0, 0.0, 1.0 → picks index 2
        assert_eq!(categorical_sample_with_u(&probs, 0.5).unwrap(), 2);
    }

    #[test]
    fn test_categorical_sample_first() {
        let probs = Tensor::from_vec(vec![0.5, 0.3, 0.2], &[3]).unwrap();
        // u=0.1 → picks index 0 (cumsum 0.5 > 0.1)
        assert_eq!(categorical_sample_with_u(&probs, 0.1).unwrap(), 0);
    }

    #[test]
    fn test_categorical_sample_middle() {
        let probs = Tensor::from_vec(vec![0.2, 0.5, 0.3], &[3]).unwrap();
        // u=0.6 → cumsum 0.2, 0.7 → picks index 1
        assert_eq!(categorical_sample_with_u(&probs, 0.6).unwrap(), 1);
    }

    #[test]
    fn test_categorical_sample_last() {
        let probs = Tensor::from_vec(vec![0.2, 0.3, 0.5], &[3]).unwrap();
        // u=0.99 → cumsum 0.2, 0.5, 1.0 → picks index 2
        assert_eq!(categorical_sample_with_u(&probs, 0.99).unwrap(), 2);
    }

    // ── Numerical solver infrastructure stubs (CLAUDE.md §3) ─────────────
    //
    // These tests assert that the stubs claim their name in dispatch and
    // produce a clear "not yet implemented" error rather than dispatching
    // to a wrong builtin or silently returning None.

    #[test]
    fn ode_step_stub_is_dispatched_and_errors() {
        // The dispatch arm must return Err (not Ok(None)) — that's how a
        // caller knows the name IS reserved infrastructure rather than a
        // typo for some other builtin.
        let args = vec![Value::Float(0.0), Value::Float(0.01)];
        let result = dispatch_builtin("ode_step", &args);
        let msg = result.unwrap_err();
        assert!(
            msg.contains("not yet implemented"),
            "ode_step stub should mention not-yet-implemented; got: {msg}"
        );
        assert!(
            msg.contains("CLAUDE.md"),
            "stub error should point at CLAUDE.md so users find the rationale; got: {msg}"
        );
    }

    #[test]
    fn ode_step_stub_validates_arity() {
        // Calling with too few args must produce an arity error, not the
        // "not yet implemented" error. This lets library authors distinguish
        // "I called it wrong" from "the feature isn't built yet."
        let args = vec![Value::Float(0.0)];
        let msg = dispatch_builtin("ode_step", &args).unwrap_err();
        assert!(msg.contains("at least 2"), "expected arity error; got: {msg}");
        assert!(!msg.contains("not yet implemented"));
    }

    #[test]
    fn pde_step_stub_is_dispatched_and_errors() {
        let args = vec![Value::Float(0.0), Value::Float(0.1), Value::Float(0.01)];
        let msg = dispatch_builtin("pde_step", &args).unwrap_err();
        assert!(msg.contains("not yet implemented"));
        assert!(msg.contains("CLAUDE.md"));
    }

    #[test]
    fn pde_step_stub_validates_arity() {
        // pde_step requires 3 args (state, dx, dt) — fewer should fail arity.
        let args = vec![Value::Float(0.0), Value::Float(0.1)];
        let msg = dispatch_builtin("pde_step", &args).unwrap_err();
        assert!(msg.contains("at least 3"), "expected arity error; got: {msg}");
        assert!(!msg.contains("not yet implemented"));
    }

    #[test]
    fn symbolic_derivative_stub_is_dispatched_and_errors() {
        let args = vec![
            Value::String(Rc::new("x^2 + 2*x".to_string())),
            Value::String(Rc::new("x".to_string())),
        ];
        let msg = dispatch_builtin("symbolic_derivative", &args).unwrap_err();
        assert!(msg.contains("not yet implemented"));
        assert!(msg.contains("CLAUDE.md"));
    }

    #[test]
    fn symbolic_derivative_stub_validates_arity() {
        let args = vec![Value::String(Rc::new("x".to_string()))];
        let msg = dispatch_builtin("symbolic_derivative", &args).unwrap_err();
        assert!(msg.contains("at least 2"), "expected arity error; got: {msg}");
        assert!(!msg.contains("not yet implemented"));
    }

    #[test]
    fn solver_stubs_are_distinct_from_unknown_builtins() {
        // The fallback `_ => Ok(None)` arm fires for actually-unknown
        // names. The stubs MUST NOT fall through that arm — they must
        // return Err immediately so callers see "reserved infrastructure"
        // rather than "this dispatcher doesn't know that name."
        let unknown = dispatch_builtin("definitely_not_a_real_builtin", &[]).unwrap();
        assert!(unknown.is_none(), "truly unknown names produce Ok(None)");

        // All three solver stubs produce Err, never Ok(None).
        for name in &["ode_step", "pde_step", "symbolic_derivative"] {
            let many_args = vec![
                Value::Float(0.0),
                Value::Float(0.0),
                Value::Float(0.0),
            ];
            let result = dispatch_builtin(name, &many_args);
            assert!(
                result.is_err(),
                "stub `{name}` must Err (claimed name), not Ok(None) (fallthrough)"
            );
        }
    }

    // ── §4.4 Sparse eigenvalue solvers ────────────────────────────────────
    //
    // The underlying algorithms have their own unit tests in
    // crates/cjc-runtime/src/sparse_eigen.rs. These tests verify the
    // *dispatch wiring* — argument validation, type conversion, return
    // shape, and that two calls produce bit-identical Value outputs
    // (proving determinism survives the Value boundary).

    fn diagonal_sparse(diag: &[f64]) -> Value {
        use crate::sparse::{SparseCoo, SparseCsr};
        let n = diag.len();
        let mut values = Vec::with_capacity(n);
        let mut rows = Vec::with_capacity(n);
        let mut cols = Vec::with_capacity(n);
        for (i, &d) in diag.iter().enumerate() {
            values.push(d);
            rows.push(i);
            cols.push(i);
        }
        let coo = SparseCoo::new(values, rows, cols, n, n);
        Value::SparseTensor(Box::new(SparseCsr::from_coo(&coo)))
    }

    #[test]
    fn sparse_lanczos_dispatched_and_returns_eigenvalues_array() {
        // 5x5 diagonal matrix with eigenvalues 1,2,3,4,5 — top 2 are 4,5.
        let mat = diagonal_sparse(&[1.0, 2.0, 3.0, 4.0, 5.0]);
        let result = dispatch_builtin("sparse_lanczos", &[mat, Value::Int(2)])
            .unwrap()
            .unwrap();
        let evs = match result {
            Value::Array(a) => a,
            other => panic!("expected Array, got {}", other.type_name()),
        };
        assert!(evs.len() >= 2, "should return at least k=2 eigenvalues");
        // Last eigenvalue (largest) should be close to 5.0.
        if let Value::Float(top) = &evs[evs.len() - 1] {
            assert!(
                (top - 5.0).abs() < 1e-8,
                "largest eigenvalue should be 5.0, got {top}"
            );
        } else {
            panic!("expected Float eigenvalue");
        }
    }

    #[test]
    fn sparse_lanczos_uses_default_max_iter_when_omitted() {
        // 2-arg form: only matrix + k, max_iter defaults to 10*k.
        let mat = diagonal_sparse(&[2.0, 4.0, 6.0]);
        let result = dispatch_builtin("sparse_lanczos", &[mat, Value::Int(1)])
            .unwrap()
            .unwrap();
        match result {
            Value::Array(a) => assert!(!a.is_empty()),
            other => panic!("expected Array, got {}", other.type_name()),
        }
    }

    #[test]
    fn sparse_lanczos_validates_arity() {
        let mat = diagonal_sparse(&[1.0, 2.0]);
        // Only 1 arg (missing k) → arity error.
        let msg = dispatch_builtin("sparse_lanczos", &[mat]).unwrap_err();
        assert!(msg.contains("at least 2"), "expected arity error; got: {msg}");
    }

    #[test]
    fn sparse_lanczos_rejects_invalid_k() {
        // k=0 → invalid.
        let mat = diagonal_sparse(&[1.0, 2.0, 3.0]);
        let msg =
            dispatch_builtin("sparse_lanczos", &[mat.clone(), Value::Int(0)]).unwrap_err();
        assert!(msg.contains("k must be >= 1"), "got: {msg}");

        // k > n → invalid.
        let msg2 = dispatch_builtin("sparse_lanczos", &[mat, Value::Int(99)]).unwrap_err();
        assert!(msg2.contains("cannot exceed"), "got: {msg2}");
    }

    #[test]
    fn sparse_arnoldi_dispatched_and_returns_tuple() {
        let mat = diagonal_sparse(&[1.0, 2.0, 3.0, 4.0]);
        let result = dispatch_builtin("sparse_arnoldi", &[mat, Value::Int(4)])
            .unwrap()
            .unwrap();
        // Arnoldi returns (real_parts, imag_parts) tuple.
        let parts = match result {
            Value::Tuple(t) => t,
            other => panic!("expected Tuple(real, imag), got {}", other.type_name()),
        };
        assert_eq!(parts.len(), 2, "expected (real_parts, imag_parts)");
        let imag = match &parts[1] {
            Value::Array(a) => a,
            _ => panic!("imag_parts must be Array"),
        };
        // Real-only diagonal matrix → all imag parts should be 0.
        for v in imag.iter() {
            if let Value::Float(im) = v {
                assert_eq!(im.to_bits(), 0.0_f64.to_bits(), "real matrix → 0 imag");
            }
        }
    }

    #[test]
    fn sparse_arnoldi_validates_arity_and_k() {
        let mat = diagonal_sparse(&[1.0, 2.0]);
        let msg = dispatch_builtin("sparse_arnoldi", &[mat.clone()]).unwrap_err();
        assert!(msg.contains("at least 2"));
        let msg2 = dispatch_builtin("sparse_arnoldi", &[mat, Value::Int(0)]).unwrap_err();
        assert!(msg2.contains("k must be >= 1"));
    }

    #[test]
    fn sparse_lanczos_value_level_determinism() {
        // Two consecutive dispatch calls on the same matrix must
        // produce bit-identical Value::Float entries. This is the
        // dispatch-layer witness for determinism — the underlying
        // sparse_eigen test verifies the algorithm itself.
        let mat = diagonal_sparse(&[1.0, 3.0, 5.0, 7.0, 9.0]);
        let r1 = dispatch_builtin("sparse_lanczos", &[mat.clone(), Value::Int(3)])
            .unwrap()
            .unwrap();
        let r2 = dispatch_builtin("sparse_lanczos", &[mat, Value::Int(3)])
            .unwrap()
            .unwrap();
        let (a1, a2) = match (r1, r2) {
            (Value::Array(a), Value::Array(b)) => (a, b),
            _ => panic!("both should be Array"),
        };
        assert_eq!(a1.len(), a2.len());
        for (x, y) in a1.iter().zip(a2.iter()) {
            if let (Value::Float(fx), Value::Float(fy)) = (x, y) {
                assert_eq!(
                    fx.to_bits(),
                    fy.to_bits(),
                    "dispatch-layer non-determinism: {fx} vs {fy}",
                );
            } else {
                panic!("expected Float pair");
            }
        }
    }

    #[test]
    fn sparse_arnoldi_value_level_determinism() {
        let mat = diagonal_sparse(&[2.0, 4.0, 6.0, 8.0]);
        let r1 = dispatch_builtin("sparse_arnoldi", &[mat.clone(), Value::Int(3)])
            .unwrap()
            .unwrap();
        let r2 = dispatch_builtin("sparse_arnoldi", &[mat, Value::Int(3)])
            .unwrap()
            .unwrap();
        // Both must be byte-identical Tuples.
        assert_eq!(format!("{r1:?}"), format!("{r2:?}"));
    }

    // -- §4.4 follow-up: Lanczos with eigenvector recovery dispatch --

    #[test]
    fn sparse_lanczos_with_vectors_returns_tuple_with_tensor() {
        let mat = diagonal_sparse(&[1.0, 2.0, 3.0, 4.0]);
        let result = dispatch_builtin("sparse_lanczos_with_vectors", &[mat, Value::Int(2)])
            .unwrap()
            .unwrap();
        // Tuple of (Array<Float> eigenvalues, Tensor k×n eigenvectors).
        let parts = match result {
            Value::Tuple(t) => t,
            other => panic!("expected Tuple, got {}", other.type_name()),
        };
        assert_eq!(parts.len(), 2, "expected (eigenvalues, eigenvectors)");
        // First element: eigenvalues array.
        let evals = match &parts[0] {
            Value::Array(a) => a,
            _ => panic!("eigenvalues must be Array"),
        };
        assert!(evals.len() >= 2);
        // Second element: eigenvectors tensor with rows = k, cols = n.
        let evec_tensor = match &parts[1] {
            Value::Tensor(t) => t,
            _ => panic!("eigenvectors must be Tensor"),
        };
        let shape = evec_tensor.shape.clone();
        assert_eq!(shape.len(), 2, "expected 2-D tensor; got shape {shape:?}");
        assert_eq!(shape[0], evals.len(), "rows must equal k");
        assert_eq!(shape[1], 4, "cols must equal matrix dim");
    }

    #[test]
    fn sparse_lanczos_with_vectors_validates_arity_and_k() {
        let mat = diagonal_sparse(&[1.0, 2.0]);
        let msg = dispatch_builtin("sparse_lanczos_with_vectors", &[mat.clone()]).unwrap_err();
        assert!(msg.contains("at least 2"));
        let msg2 = dispatch_builtin(
            "sparse_lanczos_with_vectors",
            &[mat.clone(), Value::Int(0)],
        )
        .unwrap_err();
        assert!(msg2.contains("k must be >= 1"));
        let msg3 = dispatch_builtin(
            "sparse_lanczos_with_vectors",
            &[mat, Value::Int(99)],
        )
        .unwrap_err();
        assert!(msg3.contains("cannot exceed"));
    }

    #[test]
    fn sparse_lanczos_with_vectors_dispatch_determinism() {
        // Two consecutive dispatch calls must produce bit-identical
        // tuple output. Witnesses determinism across Value boundary.
        let mat = diagonal_sparse(&[2.0, 4.0, 6.0, 8.0]);
        let r1 = dispatch_builtin(
            "sparse_lanczos_with_vectors",
            &[mat.clone(), Value::Int(2)],
        )
        .unwrap()
        .unwrap();
        let r2 = dispatch_builtin(
            "sparse_lanczos_with_vectors",
            &[mat, Value::Int(2)],
        )
        .unwrap()
        .unwrap();
        assert_eq!(format!("{r1:?}"), format!("{r2:?}"));
    }

    // -- §3.2 Vectorize slice 1: explicit-named SIMD tensor op dispatch --

    fn float_tensor(data: Vec<f64>, shape: &[usize]) -> Value {
        Value::Tensor(Tensor::from_vec(data, shape).unwrap())
    }

    #[test]
    fn tensor_elementwise_add_matches_operator_dispatch() {
        let a = float_tensor(vec![1.0, 2.0, 3.0, 4.0], &[2, 2]);
        let b = float_tensor(vec![10.0, 20.0, 30.0, 40.0], &[2, 2]);
        let via_builtin = dispatch_builtin("tensor_elementwise_add", &[a.clone(), b.clone()])
            .unwrap()
            .unwrap();
        // The result through the explicit name must equal a SIMD path
        // result called directly on Tensor::add.
        let (at, bt) = match (a, b) {
            (Value::Tensor(at), Value::Tensor(bt)) => (at, bt),
            _ => unreachable!(),
        };
        let direct = at.add(&bt).unwrap();
        match via_builtin {
            Value::Tensor(t) => {
                assert_eq!(t.shape, direct.shape);
                assert_eq!(
                    t.buffer.borrow_data().to_vec(),
                    direct.buffer.borrow_data().to_vec(),
                );
            }
            _ => panic!("expected Tensor"),
        }
    }

    #[test]
    fn tensor_elementwise_all_binops_dispatched() {
        let a = float_tensor(vec![6.0, 12.0, 18.0, 24.0], &[4]);
        let b = float_tensor(vec![2.0, 3.0, 6.0, 4.0], &[4]);
        for name in &[
            "tensor_elementwise_add",
            "tensor_elementwise_sub",
            "tensor_elementwise_mul",
            "tensor_elementwise_div",
        ] {
            let result = dispatch_builtin(name, &[a.clone(), b.clone()])
                .unwrap_or_else(|e| panic!("{name} dispatch failed: {e}"))
                .unwrap_or_else(|| panic!("{name} returned None (fell through to fallback?)"));
            assert!(
                matches!(result, Value::Tensor(_)),
                "{name} must return Value::Tensor"
            );
        }
    }

    #[test]
    fn tensor_elementwise_all_unary_dispatched() {
        let t = float_tensor(vec![-4.0, -1.0, 0.5, 9.0], &[4]);
        for name in &[
            "tensor_elementwise_sqrt",
            "tensor_elementwise_abs",
            "tensor_elementwise_neg",
            "tensor_elementwise_relu",
        ] {
            let result = dispatch_builtin(name, &[t.clone()])
                .unwrap_or_else(|e| panic!("{name} dispatch failed: {e}"))
                .unwrap_or_else(|| panic!("{name} fell through"));
            assert!(matches!(result, Value::Tensor(_)), "{name} returns Tensor");
        }
    }

    #[test]
    fn tensor_elementwise_validates_arity() {
        let t = float_tensor(vec![1.0, 2.0], &[2]);
        // Binary ops require exactly 2 args.
        let msg = dispatch_builtin("tensor_elementwise_add", &[t.clone()]).unwrap_err();
        assert!(msg.contains("2 arguments"));
        let msg2 = dispatch_builtin(
            "tensor_elementwise_add",
            &[t.clone(), t.clone(), t.clone()],
        )
        .unwrap_err();
        assert!(msg2.contains("2 arguments"));
        // Unary ops require exactly 1 arg.
        let msg3 = dispatch_builtin("tensor_elementwise_sqrt", &[t.clone(), t.clone()])
            .unwrap_err();
        assert!(msg3.contains("1 argument"));
    }

    #[test]
    fn tensor_elementwise_rejects_non_tensor_args() {
        let int = Value::Int(42);
        let t = float_tensor(vec![1.0, 2.0], &[2]);
        let msg = dispatch_builtin("tensor_elementwise_add", &[int.clone(), t.clone()])
            .unwrap_err();
        assert!(msg.contains("must be Tensor"));
        let msg2 = dispatch_builtin("tensor_elementwise_sqrt", &[int]).unwrap_err();
        assert!(msg2.contains("must be Tensor"));
    }

    #[test]
    fn tensor_elementwise_dispatch_determinism() {
        // Same input → byte-identical result across runs.
        let a = float_tensor(vec![1.5, 2.5, 3.5, 4.5], &[2, 2]);
        let b = float_tensor(vec![0.1, 0.2, 0.3, 0.4], &[2, 2]);
        let r1 = dispatch_builtin("tensor_elementwise_mul", &[a.clone(), b.clone()])
            .unwrap()
            .unwrap();
        let r2 = dispatch_builtin("tensor_elementwise_mul", &[a, b])
            .unwrap()
            .unwrap();
        match (r1, r2) {
            (Value::Tensor(t1), Value::Tensor(t2)) => {
                let d1 = t1.buffer.borrow_data();
                let d2 = t2.buffer.borrow_data();
                assert_eq!(d1.len(), d2.len());
                for (x, y) in d1.iter().zip(d2.iter()) {
                    assert_eq!(
                        x.to_bits(),
                        y.to_bits(),
                        "non-deterministic tensor_elementwise_mul: {x} vs {y}",
                    );
                }
            }
            _ => panic!("expected Tensor pair"),
        }
    }
}
