//! `+ - * /` on tensors, for both executors.
//!
//! An expression such as `a * b + c` makes a tensor for `a * b` that nothing else can see. The next
//! operation writes its result into that tensor instead of allocating another. Which buffer
//! receives a result is part of the schedule (ADR-0060): it never changes a bit of the result.

use crate::error::RuntimeError;
use crate::tensor::Tensor;
use crate::tensor_simd::{binop_assign, number_assign, BinOp};
use crate::value::Value;

/// One side of an operator.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Side {
    Left,
    Right,
}

/// Whether an operation may write its result into `t`.
///
/// "No" is always correct and costs an allocation. A wrong "yes" changes a tensor that the program
/// still uses.
fn may_overwrite(t: &Tensor) -> bool {
    // A variable, an array or a view that shares the elements is a second reference.
    t.buffer.refcount() == 1
        // A transposed or broadcast tensor keeps element `i` somewhere other than position `i`.
        && t.is_contiguous()
        // A slice of a large tensor would keep the whole buffer alive.
        && t.buffer.len() == t.len()
}

/// The operand of `a op b` that may receive the result, if any. The kernel then writes
/// element `i` of the result to position `i` of that operand's buffer, and reads element `i` of
/// the other operand from position `i` of its buffer.
fn reuse_operand(a: &Tensor, b: &Tensor) -> Option<Side> {
    if a.shape() != b.shape() {
        return None; // broadcasting, or an error
    }
    if may_overwrite(a) && b.is_contiguous() {
        Some(Side::Left)
    } else if may_overwrite(b) && a.is_contiguous() {
        Some(Side::Right)
    } else {
        None
    }
}

/// `a op b`, with broadcasting.
pub fn tensors(a: Tensor, b: Tensor, op: BinOp) -> Result<Tensor, RuntimeError> {
    let (out, other, side) = match reuse_operand(&a, &b) {
        Some(Side::Left) => (a, b, Side::Left),
        Some(Side::Right) => (b, a, Side::Right),
        None => {
            return match op {
                BinOp::Add => a.add(&b),
                BinOp::Sub => a.sub(&b),
                BinOp::Mul => a.mul_elem(&b),
                BinOp::Div => a.div_elem(&b),
            }
        }
    };
    let n = out.len();
    binop_assign(&mut out.buffer.borrow_data_mut()[..n], &other.buffer.borrow_data()[..n], op, side);
    Ok(out)
}

/// `t op s`, or `s op t` when the number is on the left.
pub fn number(t: Tensor, s: f64, op: BinOp, number_side: Side) -> Tensor {
    if may_overwrite(&t) {
        number_assign(&mut t.buffer.borrow_data_mut(), s, op, number_side);
        return t;
    }
    match (op, number_side) {
        (BinOp::Add, _) => t.map(|x| x + s),
        (BinOp::Mul, _) => t.map(|x| x * s),
        (BinOp::Sub, Side::Right) => t.map(|x| x - s),
        (BinOp::Sub, Side::Left) => t.map(|x| s - x),
        (BinOp::Div, Side::Right) => t.map(|x| x / s),
        (BinOp::Div, Side::Left) => t.map(|x| s / x),
    }
}

/// `l op r` when one operand is a tensor and the other a tensor or a number. Gives the operands
/// back when they are anything else.
pub fn values(l: Value, r: Value, op: BinOp) -> Result<Result<Tensor, RuntimeError>, (Value, Value)> {
    Ok(match (l, r) {
        (Value::Tensor(a), Value::Tensor(b)) => tensors(a, b, op),
        (Value::Tensor(t), Value::Float(s)) => Ok(number(t, s, op, Side::Right)),
        (Value::Tensor(t), Value::Int(s)) => Ok(number(t, s as f64, op, Side::Right)),
        (Value::Float(s), Value::Tensor(t)) => Ok(number(t, s, op, Side::Left)),
        (Value::Int(s), Value::Tensor(t)) => Ok(number(t, s as f64, op, Side::Left)),
        other => return Err(other),
    })
}
