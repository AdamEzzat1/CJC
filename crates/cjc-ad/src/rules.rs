//! One copy of each elementwise derivative rule (Scholium job 0003).
//!
//! Every elementwise op of the reverse-mode graph has its forward value and
//! its pullback written once, here. The op constructors, `reforward`, the
//! backward pass and the fused MLP layers all call these functions, so they
//! cannot drift apart (they did: journal 0041 found the two backward passes
//! disagreeing in the sign of zero).
//!
//! The rules are generic over [`Scalar`], which `f64` and [`Dual`] implement.
//! On `f64` each rule is the exact expression the copies used before, in the
//! same order, so it keeps their bits. On `Dual` the same code carries a
//! tangent, which is how exact second derivatives are computed later
//! (forward-over-reverse, Scholium job 0002).
//!
//! A pullback is a function of `(x, y, g)`: the input, the forward output and
//! the incoming gradient. Some rules are cheaper or more accurate from `y`
//! (`exp`, `sqrt`), and `ln` divides `g` by `x` instead of multiplying by
//! `1 / x`, which would round twice.
//!
//! Branches (`relu`, `abs`, `elu`, `selu`, `clamp`) test the primal value
//! only, so the tangent of a kink is the tangent of the side taken; at the
//! kink itself the slope is 0, as in JAX.

use std::ops::{Add, Div, Mul, Neg, Sub};

use cjc_repro::dmath::DetMath;
use cjc_repro::KahanAccumulatorF64;
use cjc_runtime::Tensor;

use crate::pinn::Activation;
use crate::Dual;

/// SELU's λ and α (Klambauer et al. 2017).
pub const SELU_LAMBDA: f64 = 1.0507009873554804934193349852946;
pub const SELU_ALPHA: f64 = 1.6732632423543772848170429916717;
/// GELU's tanh approximation: `0.5 x (1 + tanh(√(2/π) (x + 0.044715 x³)))`.
pub const GELU_CUBIC: f64 = 0.044715;

/// `|x|`, branching on the primal value. Used only in even functions, whose
/// derivative at 0 is 0 either way.
#[inline]
fn abs<S: Scalar>(x: S) -> S {
    if x.value() < 0.0 { -x } else { x }
}

/// `√(2/π)`, computed the way every copy computed it.
#[inline]
fn gelu_scale() -> f64 {
    (2.0_f64 / std::f64::consts::PI).sqrt()
}

/// The numbers a rule can run on: `f64`, or `Dual` to carry a tangent.
///
/// Arithmetic is plain IEEE arithmetic in the order written; the transcendental
/// functions are CJC's deterministic `dmath` ones.
pub trait Scalar:
    Copy
    + Add<Output = Self>
    + Sub<Output = Self>
    + Mul<Output = Self>
    + Div<Output = Self>
    + Neg<Output = Self>
{
    /// Kahan's compensated sum of this type. On `Dual` each part is summed on
    /// its own, so a tangent sum is compensated exactly as the value is.
    type Sum: KahanSum<Self>;
    /// A constant (zero tangent).
    fn cst(c: f64) -> Self;
    /// The primal value; branches test this only.
    fn value(self) -> f64;
    fn det_exp(self) -> Self;
    /// `e^x - 1` without cancellation near 0 (journal 0049).
    fn det_exp_m1(self) -> Self;
    fn det_ln(self) -> Self;
    fn det_log2(self) -> Self;
    fn det_sin(self) -> Self;
    fn det_cos(self) -> Self;
    fn det_tanh(self) -> Self;
    fn sqrt(self) -> Self;
    fn det_powf(self, n: f64) -> Self;

    /// `f(self)` for a scalar function with `f(v) = value` and
    /// `f'(v) = slope()`, `v` the primal value: on `Dual` the tangent is
    /// `slope() * deriv`. A rule uses it where its expression for the value,
    /// differentiated, would lose its digits or overflow to NaN (journal
    /// 0048). On `f64` it is `value`, and `slope` is not called.
    fn lift(self, value: f64, slope: impl FnOnce() -> f64) -> Self;

    /// `self`'s value with `other()`'s tangent, for two expressions of the
    /// same function: one keeps the value's digits, the other the tangent's.
    /// On `f64` it is `self`, and `other` is not called.
    fn with_tangent_of(self, other: impl FnOnce() -> Self) -> Self;
}

impl Scalar for f64 {
    type Sum = KahanAccumulatorF64;
    #[inline] fn cst(c: f64) -> Self { c }
    #[inline] fn value(self) -> f64 { self }
    #[inline] fn det_exp(self) -> Self { DetMath::det_exp(self) }
    #[inline] fn det_exp_m1(self) -> Self { DetMath::det_exp_m1(self) }
    #[inline] fn det_ln(self) -> Self { DetMath::det_ln(self) }
    #[inline] fn det_log2(self) -> Self { DetMath::det_log2(self) }
    #[inline] fn det_sin(self) -> Self { DetMath::det_sin(self) }
    #[inline] fn det_cos(self) -> Self { DetMath::det_cos(self) }
    #[inline] fn det_tanh(self) -> Self { DetMath::det_tanh(self) }
    #[inline] fn sqrt(self) -> Self { f64::sqrt(self) }
    #[inline] fn det_powf(self, n: f64) -> Self { DetMath::det_powf(self, n) }
    #[inline] fn lift(self, value: f64, _slope: impl FnOnce() -> f64) -> Self { value }
    #[inline] fn with_tangent_of(self, _other: impl FnOnce() -> Self) -> Self { self }
}

impl Scalar for Dual {
    type Sum = DualSum;
    #[inline] fn cst(c: f64) -> Self { Dual::constant(c) }
    #[inline] fn value(self) -> f64 { self.value }
    #[inline] fn det_exp(self) -> Self { Dual::exp(self) }
    #[inline]
    fn det_exp_m1(self) -> Self {
        let d = self.deriv;
        Dual::new(DetMath::det_exp_m1(self.value), strong(d, d * DetMath::det_exp(self.value)))
    }
    #[inline] fn det_ln(self) -> Self { Dual::ln(self) }
    #[inline]
    fn det_log2(self) -> Self {
        let d = self.deriv;
        Dual::new(DetMath::det_log2(self.value), strong(d, d / (self.value * std::f64::consts::LN_2)))
    }
    #[inline] fn det_sin(self) -> Self { Dual::sin(self) }
    #[inline] fn det_cos(self) -> Self { Dual::cos(self) }
    #[inline]
    fn det_tanh(self) -> Self {
        // tanh' = 1 / cosh², which keeps its digits in the tails where
        // `1 - tanh²` is 0 (Scholium job 0001).
        let c = self.value.det_cosh();
        Dual::new(DetMath::det_tanh(self.value), strong(self.deriv, self.deriv / (c * c)))
    }
    #[inline] fn sqrt(self) -> Self { Dual::sqrt(self) }
    #[inline] fn det_powf(self, n: f64) -> Self { Dual::pow(self, n) }
    #[inline]
    fn lift(self, value: f64, slope: impl FnOnce() -> f64) -> Self {
        Dual::new(value, strong(self.deriv, slope() * self.deriv))
    }
    #[inline] fn with_tangent_of(self, other: impl FnOnce() -> Self) -> Self { Dual::new(self.value, other().deriv) }
}

/// A tangent's contribution `r`, computed from the tangent `t`: a tangent that
/// is exactly zero contributes exactly zero, so `0 * inf` and `0 / 0` in a
/// chain rule do not become NaN (journal 0049). JAX gets the same answer from
/// its symbolic zeros. `r` is kept unless it is NaN, so no other bit moves.
#[inline(always)]
pub fn strong(t: f64, r: f64) -> f64 {
    if t == 0.0 && r.is_nan() { t } else { r }
}

/// A running compensated sum, added to in a fixed order.
pub trait KahanSum<S> {
    fn start() -> Self;
    fn push(&mut self, v: S);
    fn total(&self) -> S;
}

impl KahanSum<f64> for KahanAccumulatorF64 {
    #[inline] fn start() -> Self { KahanAccumulatorF64::new() }
    #[inline] fn push(&mut self, v: f64) { self.add(v) }
    #[inline] fn total(&self) -> f64 { self.finalize() }
}

/// Kahan sums of a `Dual`'s value and tangent, side by side.
#[derive(Debug, Clone, Copy)]
pub struct DualSum {
    value: KahanAccumulatorF64,
    deriv: KahanAccumulatorF64,
}

impl KahanSum<Dual> for DualSum {
    #[inline]
    fn start() -> Self {
        DualSum { value: KahanAccumulatorF64::new(), deriv: KahanAccumulatorF64::new() }
    }
    #[inline]
    fn push(&mut self, v: Dual) {
        self.value.add(v.value);
        self.deriv.add(v.deriv);
    }
    #[inline]
    fn total(&self) -> Dual { Dual::new(self.value.finalize(), self.deriv.finalize()) }
}

/// The elementwise ops of the graph.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Elementwise {
    Exp,
    Ln,
    Log2,
    Sin,
    Cos,
    Sqrt,
    Pow(f64),
    Abs,
    Sigmoid,
    Relu,
    Tanh,
    Gelu,
    Silu,
    Elu,
    Selu,
    Clamp { min: f64, max: f64 },
}

/// Chooses the op once per tensor, not once per element: each arm calls the
/// loop with a known variant, so after inlining the rule's own `match` folds
/// away. The arithmetic is the same either way; only the speed differs.
macro_rules! per_op {
    ($e:expr, $op:ident => $call:expr) => {
        match $e {
            Elementwise::Exp => { let $op = Elementwise::Exp; $call }
            Elementwise::Ln => { let $op = Elementwise::Ln; $call }
            Elementwise::Log2 => { let $op = Elementwise::Log2; $call }
            Elementwise::Sin => { let $op = Elementwise::Sin; $call }
            Elementwise::Cos => { let $op = Elementwise::Cos; $call }
            Elementwise::Sqrt => { let $op = Elementwise::Sqrt; $call }
            Elementwise::Pow(n) => { let $op = Elementwise::Pow(n); $call }
            Elementwise::Abs => { let $op = Elementwise::Abs; $call }
            Elementwise::Sigmoid => { let $op = Elementwise::Sigmoid; $call }
            Elementwise::Relu => { let $op = Elementwise::Relu; $call }
            Elementwise::Tanh => { let $op = Elementwise::Tanh; $call }
            Elementwise::Gelu => { let $op = Elementwise::Gelu; $call }
            Elementwise::Silu => { let $op = Elementwise::Silu; $call }
            Elementwise::Elu => { let $op = Elementwise::Elu; $call }
            Elementwise::Selu => { let $op = Elementwise::Selu; $call }
            Elementwise::Clamp { min, max } => { let $op = Elementwise::Clamp { min, max }; $call }
        }
    };
}

impl Elementwise {
    /// The rule a fused MLP activation uses; `None` for the identity.
    pub fn of_activation(act: Activation) -> Option<Elementwise> {
        match act {
            Activation::Tanh => Some(Elementwise::Tanh),
            Activation::Sigmoid => Some(Elementwise::Sigmoid),
            Activation::Relu => Some(Elementwise::Relu),
            Activation::None => None,
            Activation::Gelu => Some(Elementwise::Gelu),
            Activation::Silu => Some(Elementwise::Silu),
            Activation::Elu => Some(Elementwise::Elu),
            Activation::Selu => Some(Elementwise::Selu),
            Activation::SinAct => Some(Elementwise::Sin),
        }
    }

    /// The forward value `y = f(x)`.
    #[inline]
    pub fn fwd<S: Scalar>(self, x: S) -> S {
        let one = S::cst(1.0);
        match self {
            Elementwise::Exp => x.det_exp(),
            Elementwise::Ln => x.det_ln(),
            Elementwise::Log2 => x.det_log2(),
            Elementwise::Sin => x.det_sin(),
            Elementwise::Cos => x.det_cos(),
            Elementwise::Sqrt => x.sqrt(),
            Elementwise::Pow(n) => x.det_powf(n),
            Elementwise::Abs => {
                let v = x.value();
                if v < 0.0 { -x } else if v > 0.0 { x } else { S::cst(v.abs()) }
            }
            Elementwise::Sigmoid => one / (one + (-x).det_exp()),
            Elementwise::Relu => {
                // As `extremum::relu`: NaN stays NaN, -0.0 becomes 0.0.
                if x.value() <= 0.0 { S::cst(0.0) } else { x }
            }
            Elementwise::Tanh => x.det_tanh(),
            Elementwise::Gelu => {
                // `lift`: the `exp` in it overflows below x = -24, and a `Dual` would be NaN.
                let v = x.value();
                x.lift(cjc_runtime::kernel::gelu(v), || self.pullback(v, 0.0, 1.0))
            }
            Elementwise::Silu => x / (one + (-x).det_exp()),
            Elementwise::Elu => {
                // expm1: `e^x - 1` lost every digit near 0 and gave +0 for
                // x in (-1.1e-16, 0) (journal 0049).
                if x.value() > 0.0 { x } else { x.det_exp_m1() }
            }
            Elementwise::Selu => {
                if x.value() > 0.0 {
                    S::cst(SELU_LAMBDA) * x
                } else {
                    S::cst(SELU_LAMBDA) * S::cst(SELU_ALPHA) * x.det_exp_m1()
                }
            }
            Elementwise::Clamp { min, max } => {
                let v = x.value();
                let c = cjc_runtime::extremum::clamp(v, min, max);
                // Inside the bounds the value passes through with its tangent.
                if c.to_bits() == v.to_bits() { x } else { S::cst(c) }
            }
        }
    }

    /// The pullback: the gradient with respect to `x`, given the input `x`,
    /// the output `y = f(x)` and the incoming gradient `g`.
    #[inline]
    pub fn pullback<S: Scalar>(self, x: S, y: S, g: S) -> S {
        let one = S::cst(1.0);
        let zero = S::cst(0.0);
        match self {
            Elementwise::Exp => g * y,
            // One division; `g * (1 / x)` rounds twice.
            Elementwise::Ln => g / x,
            Elementwise::Log2 => g * (one / (x * S::cst(std::f64::consts::LN_2))),
            Elementwise::Sin => g * x.det_cos(),
            Elementwise::Cos => g * -x.det_sin(),
            Elementwise::Sqrt => g * (S::cst(0.5) / y),
            Elementwise::Pow(n) => {
                let slope = if n == 0.0 { zero } else { S::cst(n) * x.det_powf(n - 1.0) };
                g * slope
            }
            Elementwise::Abs => {
                let v = x.value();
                g * if v > 0.0 { one } else if v < 0.0 { -one } else { zero }
            }
            // σ'(x) = σ(x)σ(-x) = s / (1 + s)², s = e^-|x| (Scholium job 0001).
            // From the input: `y (1 - y)` is 0 once y rounds to 1 (x > 37).
            // Its own slope, σ'' = -σ' tanh(x/2), on `Dual` (journal 0048):
            // differentiating `s / (1 + s)²` cancels near 0.
            Elementwise::Sigmoid => {
                let v = x.value();
                let s = DetMath::det_exp(-abs(v));
                let d = 1.0 + s;
                let slope = s / (d * d);
                g * x.lift(slope, || -slope * DetMath::det_tanh(0.5 * v))
            }
            Elementwise::Relu => g * if x.value() > 0.0 { one } else { zero },
            // tanh'(x) = sech²(x) = 4s / (1 + s)², s = e^-2|x| (Scholium job 0001).
            // From the input: `1 - y²` is 0 once |y| rounds to 1 (|x| > 19).
            // Its own slope, tanh'' = -2 tanh tanh', on `Dual` (journal 0048).
            Elementwise::Tanh => {
                let v = x.value();
                let s = DetMath::det_exp(-2.0 * abs(v));
                let d = 1.0 + s;
                let slope = 4.0 * s / (d * d);
                g * x.lift(slope, || -2.0 * DetMath::det_tanh(v) * slope)
            }
            Elementwise::Gelu => {
                let c = S::cst(gelu_scale());
                let (q, q3, two) = (S::cst(GELU_CUBIC), S::cst(3.0 * GELU_CUBIC), S::cst(2.0));
                // With e = e^-2|k|: `1 + tanh k` and `1 - tanh² k` cancel, and `e * (x * x)`
                // would be 0 * inf for a large x, so x is multiplied in one at a time.
                g * if x.value() < 0.0 {
                    let c2 = two * c;
                    let e = (x * c2 + c2 * (x * (x * (x * q)))).det_exp();
                    let (a, ee, e3) = (c * (two * x), e * e, S::cst(3.0) * e);
                    let first = e * ((one + a + a * e + ee + two * e) / (one + (e3 + e3 * e) + ee * e));
                    first + (x * (x * (q3 * c) * e)) * ((two / (one + ee + two * e)) * x)
                } else {
                    let xc = x * c;
                    let e = (xc * (S::cst(-2.0) * (one + x * x * q))).det_exp();
                    let t = (e + e) * xc / ((e + e) + (one + e * e));
                    (t + t * (x * q3) * x) + one / (e + one)
                }
            }
            // Its own slope, silu'' = σ'(x) (2 - x tanh(x/2)), on `Dual`
            // (journal 0048): `1 / (1 + e^-x)` overflows to a NaN tangent at
            // x < -709.
            Elementwise::Silu => {
                let v = x.value();
                let e = DetMath::det_exp(-abs(v));
                let d = 1.0 + e;
                let slope = if v < 0.0 {
                    let s = e / d;
                    s * (1.0 + (v - v * s))
                } else {
                    (d + v * e) / (d + e * d)
                };
                g * x.lift(slope, || {
                    let e = DetMath::det_exp(-abs(v));
                    let d = 1.0 + e;
                    e / (d * d) * (2.0 - v * DetMath::det_tanh(0.5 * v))
                })
            }
            Elementwise::Elu => g * if x.value() > 0.0 { one } else { x.det_exp() },
            Elementwise::Selu => {
                let lambda = S::cst(SELU_LAMBDA);
                g * if x.value() > 0.0 { lambda } else { lambda * S::cst(SELU_ALPHA) * x.det_exp() }
            }
            Elementwise::Clamp { min, max } => {
                let v = x.value();
                g * if v >= min && v <= max { one } else { zero }
            }
        }
    }

    /// `fwd` on every element of a tensor.
    pub fn fwd_tensor(self, x: &Tensor) -> Tensor {
        let data = x.with_slice(|xs| per_op!(self, op => fwd_loop(op, xs)));
        Tensor::from_vec_unchecked(data, x.shape())
    }

    /// `pullback` on every element; `x`, `y` and `g` have the same shape.
    pub fn pullback_tensor(self, x: &Tensor, y: &Tensor, g: &Tensor) -> Tensor {
        let data = x.with_slice(|xs| {
            y.with_slice(|ys| g.with_slice(|gs| per_op!(self, op => pullback_loop(op, xs, ys, gs))))
        });
        Tensor::from_vec_unchecked(data, g.shape())
    }
}


#[inline(always)]
fn fwd_loop(op: Elementwise, xs: &[f64]) -> Vec<f64> {
    xs.iter().map(|&x| op.fwd(x)).collect()
}

#[inline(always)]
fn pullback_loop(op: Elementwise, xs: &[f64], ys: &[f64], gs: &[f64]) -> Vec<f64> {
    xs.iter().zip(ys).zip(gs).map(|((&x, &y), &g)| op.pullback(x, y, g)).collect()
}
