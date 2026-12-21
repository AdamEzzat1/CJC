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
use cjc_runtime::Tensor;

use crate::pinn::Activation;
use crate::Dual;

/// SELU's λ and α (Klambauer et al. 2017).
pub const SELU_LAMBDA: f64 = 1.0507009873554804934193349852946;
pub const SELU_ALPHA: f64 = 1.6732632423543772848170429916717;
/// GELU's tanh approximation: `0.5 x (1 + tanh(√(2/π) (x + 0.044715 x³)))`.
pub const GELU_CUBIC: f64 = 0.044715;

/// `√(2/π)`, computed the way every copy computed it.
/// `|x|`, branching on the primal value. Used only in even functions, whose
/// derivative at 0 is 0 either way.
#[inline]
fn abs<S: Scalar>(x: S) -> S {
    if x.value() < 0.0 { -x } else { x }
}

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
    /// A constant (zero tangent).
    fn cst(c: f64) -> Self;
    /// The primal value; branches test this only.
    fn value(self) -> f64;
    fn det_exp(self) -> Self;
    fn det_ln(self) -> Self;
    fn det_log2(self) -> Self;
    fn det_sin(self) -> Self;
    fn det_cos(self) -> Self;
    fn det_tanh(self) -> Self;
    fn sqrt(self) -> Self;
    fn det_powf(self, n: f64) -> Self;
}

impl Scalar for f64 {
    #[inline] fn cst(c: f64) -> Self { c }
    #[inline] fn value(self) -> f64 { self }
    #[inline] fn det_exp(self) -> Self { DetMath::det_exp(self) }
    #[inline] fn det_ln(self) -> Self { DetMath::det_ln(self) }
    #[inline] fn det_log2(self) -> Self { DetMath::det_log2(self) }
    #[inline] fn det_sin(self) -> Self { DetMath::det_sin(self) }
    #[inline] fn det_cos(self) -> Self { DetMath::det_cos(self) }
    #[inline] fn det_tanh(self) -> Self { DetMath::det_tanh(self) }
    #[inline] fn sqrt(self) -> Self { f64::sqrt(self) }
    #[inline] fn det_powf(self, n: f64) -> Self { DetMath::det_powf(self, n) }
}

impl Scalar for Dual {
    #[inline] fn cst(c: f64) -> Self { Dual::constant(c) }
    #[inline] fn value(self) -> f64 { self.value }
    #[inline] fn det_exp(self) -> Self { Dual::exp(self) }
    #[inline] fn det_ln(self) -> Self { Dual::ln(self) }
    #[inline]
    fn det_log2(self) -> Self {
        Dual::new(DetMath::det_log2(self.value), self.deriv / (self.value * std::f64::consts::LN_2))
    }
    #[inline] fn det_sin(self) -> Self { Dual::sin(self) }
    #[inline] fn det_cos(self) -> Self { Dual::cos(self) }
    #[inline]
    fn det_tanh(self) -> Self {
        // tanh' = 1 / cosh², which keeps its digits in the tails where
        // `1 - tanh²` is 0 (Scholium job 0001).
        let c = self.value.det_cosh();
        Dual::new(DetMath::det_tanh(self.value), self.deriv / (c * c))
    }
    #[inline] fn sqrt(self) -> Self { Dual::sqrt(self) }
    #[inline] fn det_powf(self, n: f64) -> Self { Dual::pow(self, n) }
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
                let c = S::cst(GELU_CUBIC);
                let inner = S::cst(gelu_scale()) * (x + c * x * x * x);
                S::cst(0.5) * x * (one + inner.det_tanh())
            }
            Elementwise::Silu => x / (one + (-x).det_exp()),
            Elementwise::Elu => {
                if x.value() > 0.0 { x } else { x.det_exp() - one }
            }
            Elementwise::Selu => {
                if x.value() > 0.0 {
                    S::cst(SELU_LAMBDA) * x
                } else {
                    S::cst(SELU_LAMBDA) * S::cst(SELU_ALPHA) * (x.det_exp() - one)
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
            Elementwise::Sigmoid => {
                let s = (-abs(x)).det_exp();
                let d = one + s;
                g * (s / (d * d))
            }
            Elementwise::Relu => g * if x.value() > 0.0 { one } else { zero },
            // tanh'(x) = sech²(x) = 4s / (1 + s)², s = e^-2|x| (Scholium job 0001).
            // From the input: `1 - y²` is 0 once |y| rounds to 1 (|x| > 19).
            Elementwise::Tanh => {
                let s = (S::cst(-2.0) * abs(x)).det_exp();
                let d = one + s;
                g * (S::cst(4.0) * s / (d * d))
            }
            Elementwise::Gelu => {
                let c = S::cst(gelu_scale());
                let k = c * (x + S::cst(GELU_CUBIC) * x * x * x);
                let tanh_k = k.det_tanh();
                let dk = c * (one + S::cst(3.0 * GELU_CUBIC) * x * x);
                let half = S::cst(0.5);
                g * (half * (one + tanh_k) + half * x * (one - tanh_k * tanh_k) * dk)
            }
            Elementwise::Silu => {
                let s = one / (one + (-x).det_exp());
                g * (s * (one + x * (one - s)))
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

/// A fused layer's activation on a tensor: the identity for `None`.
pub fn activation_fwd(act: Activation, z: &Tensor) -> Tensor {
    match Elementwise::of_activation(act) {
        Some(op) => op.fwd_tensor(z),
        None => z.clone(),
    }
}

/// A fused layer's activation pullback: `g` itself for `None`.
pub fn activation_pullback(act: Activation, z: &Tensor, h: &Tensor, g: &Tensor) -> Tensor {
    match Elementwise::of_activation(act) {
        Some(op) => op.pullback_tensor(z, h, g),
        None => g.clone(),
    }
}
