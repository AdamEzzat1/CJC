//! Tensor operations that only one executor accepted before Phase 2 step 1
//! (`docs/program/PHASE2-DESIGN.md` §1). Both must accept all of them, and
//! agree to the bit.

use cjc_runtime::{Tensor, Value};

/// Evaluate `expr`, with `a = [1.5, -2.0, 0.1]`, in every executor.
fn run(expr: &str) -> [Result<Value, String>; 3] {
    let src = format!(
        "fn main() -> Any {{\n let a = Tensor.from_vec([1.5, -2.0, 0.1], [3]);\n {expr}\n}}\n"
    );
    let (program, diags) = cjc_parser::parse_source(&src);
    assert!(!diags.has_errors(), "{src}");
    [
        cjc_eval::Interpreter::new(42).exec(&program).map_err(|e| e.to_string()),
        cjc_mir_exec::run_program(&program, 42).map_err(|e| e.to_string()),
        cjc_mir_exec::run_program_optimized(&program, 42).map_err(|e| e.to_string()),
    ]
}

fn bits(t: &Tensor) -> (Vec<usize>, Vec<u64>) {
    (t.shape().to_vec(), t.to_vec().iter().map(|v| v.to_bits()).collect())
}

fn assert_tensor(expr: &str, shape: &[usize], want: &[f64]) {
    let want = bits(&Tensor::from_vec(want.to_vec(), shape).unwrap());
    for got in run(expr) {
        match got {
            Ok(Value::Tensor(t)) => assert_eq!(bits(&t), want, "{expr}"),
            other => panic!("{expr}: {other:?}"),
        }
    }
}

#[test]
fn int_and_tensor_arithmetic() {
    assert_tensor("a + 3", &[3], &[1.5 + 3.0, -2.0 + 3.0, 0.1 + 3.0]);
    assert_tensor("3 + a", &[3], &[3.0 + 1.5, 3.0 + -2.0, 3.0 + 0.1]);
    assert_tensor("a - 3", &[3], &[1.5 - 3.0, -2.0 - 3.0, 0.1 - 3.0]);
    assert_tensor("3 - a", &[3], &[3.0 - 1.5, 3.0 - -2.0, 3.0 - 0.1]);
    assert_tensor("3 / a", &[3], &[3.0 / 1.5, 3.0 / -2.0, 3.0 / 0.1]);
}

/// Was computed as `t * (1 / s)`, two roundings instead of one (found by
/// `cjc-difffuzz`, journal 0010).
#[test]
fn dividing_a_tensor_by_a_scalar_rounds_once() {
    let t = |x: f64| format!("Tensor.from_vec([{x:?}], [1])");
    assert_tensor(&format!("{} / 49", t(49.0)), &[1], &[1.0]);
    assert_tensor(&format!("{} / 3.0", t(5.0)), &[1], &[5.0 / 3.0]);
    assert_tensor("a / 3", &[3], &[1.5 / 3.0, -2.0 / 3.0, 0.1 / 3.0]);
    // Here `1 / s` overflows to infinity, so `t * (1 / s)` gave NaN and infinity.
    assert_tensor("Tensor.from_vec([0.0, 1.0], [2]) / 1e-310", &[2], &[0.0, 1.0 / 1e-310]);
    assert_tensor("Tensor.from_vec([1e-310], [1]) / 1e-310", &[1], &[1.0]);
    // Dividing by zero is unchanged.
    assert_tensor("Tensor.from_vec([1.0, -1.0], [2]) / 0", &[2], &[f64::INFINITY, f64::NEG_INFINITY]);
}

/// Had the same two roundings, as `sum * (1 / n)`.
#[test]
fn mean_axis_rounds_once() {
    // 49 ones: 49 * (1 / 49) is 0.9999999999999999.
    assert_tensor("Tensor.ones([49, 1]).mean_axis(0)", &[1, 1], &[1.0]);
    assert_tensor("Tensor.from_vec([1.0, 1.0, 3.0], [1, 3]).mean_axis(1)", &[1, 1], &[5.0 / 3.0]);
}

#[test]
fn tensor_methods() {
    assert_tensor("a.neg()", &[3], &[-1.5, 2.0, -0.1]);
    assert_tensor("a.mul(a)", &[3], &[1.5 * 1.5, 4.0, 0.1 * 0.1]);
    assert_tensor("a.scalar_mul(0.1)", &[3], &[1.5 * 0.1, -2.0 * 0.1, 0.1 * 0.1]);
    assert_tensor("a.scalar_mul(3)", &[3], &[1.5 * 3.0, -2.0 * 3.0, 0.1 * 3.0]);
    assert_tensor("a.reshape([1, 3]).sum_axis(0)", &[1, 3], &[1.5, -2.0, 0.1]);
    assert_tensor("a.set([1], 7.0)", &[3], &[1.5, 7.0, 0.1]);
}

#[test]
fn set_returns_a_copy() {
    assert_tensor("let b = a.set([1], 7.0);\n a", &[3], &[1.5, -2.0, 0.1]);
}

#[test]
fn bad_arguments_give_the_same_error_everywhere() {
    for expr in ["a.sum_axis(5)", "a.sum_axis(-1)", "a.sum_axis()", "a.set([9], 1.0)", "a.set([0], true)",
                 "a.scalar_mul(a)", "a.mul()", "a.mul(Tensor.from_vec([1.0, 2.0], [2]))"] {
        let [eval, mir, opt] = run(expr).map(|r| r.expect_err(expr));
        assert_eq!(eval, mir, "{expr}");
        assert_eq!(mir, opt, "{expr}");
    }
}
