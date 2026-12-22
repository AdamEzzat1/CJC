//! Edge cases found by the step 4 cross-check of every rule against ChainRules,
//! JAX and a 60-digit reference (`oracles/rules.py`, journal 0049).

use cjc_ad::GradGraph;
use cjc_runtime::Tensor;

fn t(d: &[f64]) -> Tensor {
    Tensor::from_vec_unchecked(d.to_vec(), &[d.len()])
}

/// (value, first derivative, second derivative) of `op` at one point.
fn at(x: f64, op: impl Fn(&mut GradGraph, usize) -> usize) -> (f64, f64, f64) {
    let mut g = GradGraph::new();
    let p = g.parameter(t(&[x]));
    let y = op(&mut g, p);
    let loss = g.sum(y);
    let value = g.tensor(y).to_vec()[0];
    let (d, h) = g.gradient_and_hvp(loss, p, &t(&[1.0])).unwrap();
    (value, d.to_vec()[0], h.to_vec()[0])
}

/// elu and selu use expm1: `e^x - 1` was 6.5 million ulp off at x = -1e-8 and
/// gave +0 for tiny negative x. References from mpmath at 50 digits.
#[test]
fn elu_and_selu_keep_their_digits_near_zero() {
    let elu = |x| at(x, |g, p| g.elu(p)).0;
    let selu = |x| at(x, |g, p| g.selu(p)).0;
    assert_eq!(elu(-1e-8), -9.999999950000001e-09);
    assert_eq!(selu(-1e-8), -1.7580993320568802e-08);
    assert_eq!(elu(-0.5), -0.3934693402873666);
    // The sign survives: e^x - 1 rounded these to +0.
    assert_eq!(elu(-1e-310), -1e-310);
    assert!(elu(-0.0) == 0.0 && elu(-0.0).is_sign_negative());
    assert!(selu(-5e-324) < 0.0);
    // Their slopes did not move: e^x on the negative side.
    assert_eq!(at(-1e-8, |g, p| g.elu(p)).1, 0.9999999900000001);
}

/// Where the second derivative is ±inf or finite but a zero tangent meets an
/// infinite value, the answer is that value, not NaN (strong zeros; JAX agrees).
#[test]
fn a_zero_tangent_does_not_turn_an_infinity_into_nan() {
    assert_eq!(at(710.0, |g, p| g.exp(p)).2, f64::INFINITY);
    assert_eq!(at(f64::INFINITY, |g, p| g.mul(p, p)).2, 2.0);
    assert_eq!(at(5e-324, |g, p| g.pow(p, -1.0)).2, f64::INFINITY);
    assert_eq!(at(-5e-324, |g, p| g.pow(p, -1.0)).2, f64::NEG_INFINITY);
    assert_eq!(at(1e300, |g, p| g.pow(p, 3.0)).2, 6e300);
    assert_eq!(at(5e-324, |g, p| g.log2(p)).2, f64::NEG_INFINITY);
    let recip = |x| at(x, |g, p| { let one = g.input(t(&[1.0])); g.div(one, p) }).2;
    assert_eq!(recip(1e-310), f64::INFINITY);
    // Not a mask for real NaN: sqrt of a negative number stays NaN.
    assert!(at(-1.0, |g, p| g.sqrt(p)).2.is_nan());
}

/// The same inside a matmul: W has an infinite entry and x is a constant, so
/// the term W x' is W times a zero tangent. f = Σ W x is linear in W: H v = 0.
#[test]
fn matmul_tangents_keep_strong_zeros() {
    let mut g = GradGraph::new();
    let w = g.parameter(Tensor::from_vec_unchecked(vec![f64::INFINITY, 1.0, 2.0, 3.0], &[2, 2]));
    let x = g.input(Tensor::from_vec_unchecked(vec![1.0, 1.0], &[2, 1]));
    let y = g.matmul(w, x);
    let loss = g.sum(y);
    let v = Tensor::from_vec_unchecked(vec![1.0, -1.0, 0.5, 2.0], &[2, 2]);
    let (grad, hv) = g.gradient_and_hvp(loss, w, &v).unwrap();
    assert_eq!(grad.to_vec(), vec![1.0; 4]);
    assert_eq!(hv.to_vec(), vec![0.0; 4]);
}
