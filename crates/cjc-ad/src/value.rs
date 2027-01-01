//! The values the graph's passes run on (Scholium job 0002, journal 0048).
//!
//! `reforward` and the backward pass are written once, generic over
//! [`GradValue`]. On [`Tensor`] they are the passes of first-order AD, with the
//! bits they always had. On [`DualTensor`], a tensor of values with a tensor of
//! tangents beside it, the same code carries a directional derivative through
//! every step, forward and backward: that is forward-over-reverse, and the
//! tangent of a parameter's gradient is an exact Hessian-vector product.
//!
//! On `DualTensor` each operation keeps the value part exactly as `Tensor`
//! computes it, so the value part of a forward-over-reverse pass is the
//! ordinary forward and backward pass, to the bit. The tangent part follows
//! the product and quotient rules in the order `Dual` uses
//! (`a b' + a' b`, `(a' b - a b') / b²`); an elementwise op's tangent is its
//! own pullback of the tangent.

use cjc_runtime::Tensor;

use cjc_runtime::fixed_tree::tree_dot_strided;

use crate::rules::{strong, Elementwise, Scalar};
use crate::Dual;

/// A tensor of [`Scalar`]s, as the graph's passes need it.
pub(crate) trait GradValue: Clone {
    type S: Scalar;

    fn shape(&self) -> &[usize];
    /// The elements in row-major order.
    fn scalars(&self) -> Vec<Self::S>;
    fn from_scalars(data: Vec<Self::S>, shape: &[usize]) -> Self;

    /// Elementwise, broadcasting, as `Tensor::add` and the others.
    fn add(&self, o: &Self) -> Self;
    fn sub(&self, o: &Self) -> Self;
    fn mul_elem(&self, o: &Self) -> Self;
    fn div_elem(&self, o: &Self) -> Self;
    fn neg(&self) -> Self;
    fn scalar_mul(&self, s: f64) -> Self;
    fn matmul(&self, o: &Self) -> Self;
    fn transpose(&self) -> Self;
    fn reshape(&self, shape: &[usize]) -> Self;
    /// `self += o`, same shapes.
    fn add_assign(&mut self, o: &Self);
    /// The sum and the mean of every element, as `Tensor::sum` and `Tensor::mean`.
    fn sum_all(&self) -> Self::S;
    fn mean_all(&self) -> Self::S;

    fn elementwise_fwd(&self, rule: Elementwise) -> Self;
    /// `rule`'s pullback with `self` the input, `y` the output, `g` the
    /// incoming gradient.
    fn elementwise_pullback(&self, rule: Elementwise, y: &Self, g: &Self) -> Self;

    /// `f(args)` for an `f` that is linear in each argument separately: an
    /// `einsum`, or the gradient of one with respect to an operand (ADR-0056
    /// C3). On [`Tensor`] it is `f(args)`, bits unchanged. On [`DualTensor`]
    /// the value is `f` of the values and the tangent is
    /// `Σ_j f(v_0, .., t_j, .., v_n)`, summed in argument order; an argument
    /// whose tangent is all zero contributes nothing (a whole-tensor
    /// [`strong`] zero).
    fn multilinear(
        args: &[&Self],
        f: &dyn Fn(&[&Tensor]) -> Result<Tensor, String>,
    ) -> Result<Self, String>;
}

impl GradValue for Tensor {
    type S = f64;

    fn shape(&self) -> &[usize] { Tensor::shape(self) }
    fn scalars(&self) -> Vec<f64> { self.to_vec() }
    fn from_scalars(data: Vec<f64>, shape: &[usize]) -> Self { Tensor::from_vec_unchecked(data, shape) }
    fn add(&self, o: &Self) -> Self { self.add_unchecked(o) }
    fn sub(&self, o: &Self) -> Self { self.sub_unchecked(o) }
    fn mul_elem(&self, o: &Self) -> Self { self.mul_elem_unchecked(o) }
    fn div_elem(&self, o: &Self) -> Self { self.div_elem_unchecked(o) }
    fn neg(&self) -> Self { Tensor::neg(self) }
    fn scalar_mul(&self, s: f64) -> Self { Tensor::scalar_mul(self, s) }
    fn matmul(&self, o: &Self) -> Self { self.matmul_unchecked(o) }
    fn transpose(&self) -> Self { Tensor::transpose(self) }
    fn reshape(&self, shape: &[usize]) -> Self {
        Tensor::reshape(self, shape).expect("reshape: shape mismatch")
    }
    fn add_assign(&mut self, o: &Self) { self.add_assign_unchecked(o) }
    fn sum_all(&self) -> f64 { self.sum() }
    fn mean_all(&self) -> f64 { self.mean() }
    fn elementwise_fwd(&self, rule: Elementwise) -> Self { rule.fwd_tensor(self) }
    fn elementwise_pullback(&self, rule: Elementwise, y: &Self, g: &Self) -> Self {
        rule.pullback_tensor(self, y, g)
    }
    fn multilinear(
        args: &[&Self],
        f: &dyn Fn(&[&Tensor]) -> Result<Tensor, String>,
    ) -> Result<Self, String> {
        f(args)
    }
}

/// A tensor of `Dual`s, stored as a tensor of values and a tensor of
/// tangents of the same shape.
#[derive(Debug, Clone)]
pub(crate) struct DualTensor {
    pub(crate) value: Tensor,
    pub(crate) tangent: Tensor,
}

impl DualTensor {
    pub(crate) fn new(value: Tensor, tangent: Tensor) -> Self {
        debug_assert_eq!(value.shape(), tangent.shape());
        DualTensor { value, tangent }
    }

    /// A constant: tangent zero.
    pub(crate) fn constant(value: Tensor) -> Self {
        let tangent = Tensor::zeros(value.shape());
        DualTensor { value, tangent }
    }

}

impl GradValue for DualTensor {
    type S = Dual;

    fn shape(&self) -> &[usize] { self.value.shape() }

    fn scalars(&self) -> Vec<Dual> {
        let (v, t) = (self.value.to_vec(), self.tangent.to_vec());
        v.into_iter().zip(t).map(|(v, t)| Dual::new(v, t)).collect()
    }

    fn from_scalars(data: Vec<Dual>, shape: &[usize]) -> Self {
        let value = data.iter().map(|d| d.value).collect();
        let tangent = data.iter().map(|d| d.deriv).collect();
        DualTensor::new(Tensor::from_vec_unchecked(value, shape), Tensor::from_vec_unchecked(tangent, shape))
    }

    fn add(&self, o: &Self) -> Self {
        DualTensor::new(self.value.add_unchecked(&o.value), self.tangent.add_unchecked(&o.tangent))
    }

    fn sub(&self, o: &Self) -> Self {
        DualTensor::new(self.value.sub_unchecked(&o.value), self.tangent.sub_unchecked(&o.tangent))
    }

    /// `(ab)' = a b' + a' b`. A zero tangent contributes zero ([`strong`]).
    fn mul_elem(&self, o: &Self) -> Self {
        let tangent = strong_map(&o.tangent, self.value.mul_elem_unchecked(&o.tangent))
            .add_unchecked(&strong_map(&self.tangent, self.tangent.mul_elem_unchecked(&o.value)));
        DualTensor::new(self.value.mul_elem_unchecked(&o.value), tangent)
    }

    /// `(a/b)' = (a' b - a b') / (b b)`.
    fn div_elem(&self, o: &Self) -> Self {
        let num = strong_map(&self.tangent, self.tangent.mul_elem_unchecked(&o.value))
            .sub_unchecked(&strong_map(&o.tangent, self.value.mul_elem_unchecked(&o.tangent)));
        let tangent = strong_map(&num, num.div_elem_unchecked(&o.value.mul_elem_unchecked(&o.value)));
        DualTensor::new(self.value.div_elem_unchecked(&o.value), tangent)
    }

    fn neg(&self) -> Self { DualTensor::new(self.value.neg(), self.tangent.neg()) }

    fn scalar_mul(&self, s: f64) -> Self {
        DualTensor::new(self.value.scalar_mul(s), strong_map(&self.tangent, self.tangent.scalar_mul(s)))
    }

    /// `(AB)' = A B' + A' B`, each product on the matmul's fixed reduction tree.
    fn matmul(&self, o: &Self) -> Self {
        let tangent = strong_matmul(&self.value, &o.tangent, false)
            .add_unchecked(&strong_matmul(&self.tangent, &o.value, true));
        DualTensor::new(self.value.matmul_unchecked(&o.value), tangent)
    }

    fn transpose(&self) -> Self { DualTensor::new(self.value.transpose(), self.tangent.transpose()) }

    fn reshape(&self, shape: &[usize]) -> Self {
        DualTensor::new(GradValue::reshape(&self.value, shape), GradValue::reshape(&self.tangent, shape))
    }

    fn add_assign(&mut self, o: &Self) {
        self.value.add_assign_unchecked(&o.value);
        self.tangent.add_assign_unchecked(&o.tangent);
    }

    fn sum_all(&self) -> Dual { Dual::new(self.value.sum(), self.tangent.sum()) }

    fn mean_all(&self) -> Dual { Dual::new(self.value.mean(), self.tangent.mean()) }

    /// The value as on `Tensor`, to the bit. The tangent is the rule's own
    /// pullback of the tangent: for a function of one variable that is the
    /// tangent map. Differentiating the value's expression instead would give
    /// NaN where it overflows (`1 / (1 + e^906)` for sigmoid at -906).
    fn elementwise_fwd(&self, rule: Elementwise) -> Self {
        let value = rule.fwd_tensor(&self.value);
        let tangent = strong_map(&self.tangent, rule.pullback_tensor(&self.value, &value, &self.tangent));
        DualTensor::new(value, tangent)
    }

    fn elementwise_pullback(&self, rule: Elementwise, y: &Self, g: &Self) -> Self {
        let (xs, ys, gs) = (self.scalars(), y.scalars(), g.scalars());
        let out = xs.into_iter().zip(ys).zip(gs).map(|((x, y), g)| rule.pullback(x, y, g)).collect();
        Self::from_scalars(out, self.shape())
    }
    fn multilinear(
        args: &[&Self],
        f: &dyn Fn(&[&Tensor]) -> Result<Tensor, String>,
    ) -> Result<Self, String> {
        let values: Vec<&Tensor> = args.iter().map(|a| &a.value).collect();
        let value = f(&values)?;
        let mut tangent: Option<Tensor> = None;
        for (j, a) in args.iter().enumerate() {
            if a.tangent.with_slice(|t| t.iter().all(|&x| x == 0.0)) {
                continue;
            }
            let mut with_t = values.clone();
            with_t[j] = &a.tangent;
            let term = f(&with_t)?;
            tangent = Some(match tangent {
                None => term,
                Some(acc) => acc.add_unchecked(&term),
            });
        }
        let tangent = tangent.unwrap_or_else(|| Tensor::zeros(value.shape()));
        Ok(DualTensor::new(value, tangent))
    }
}

/// [`strong`] element by element: `r`, with every NaN whose tangent `t` is
/// exactly zero replaced by that zero. `r` itself when it has no NaN.
fn strong_map(t: &Tensor, r: Tensor) -> Tensor {
    if !r.with_slice(|v| v.iter().any(|x| x.is_nan())) {
        return r;
    }
    let out: Vec<f64> = t.to_vec().into_iter().zip(r.to_vec()).map(|(t, r)| strong(t, r)).collect();
    Tensor::from_vec_unchecked(out, r.shape())
}

/// `a b` on the matmul's fixed tree, with [`strong`] on each product; the
/// tangent is `a` when `tangent_left`, else `b`. Only entries that come out
/// NaN are recomputed: their products, summed through `tree_dot_strided`
/// against ones (exact), keep the D-2 order of ADR-0059.
fn strong_matmul(a: &Tensor, b: &Tensor, tangent_left: bool) -> Tensor {
    let r = a.matmul_unchecked(b);
    if !r.with_slice(|v| v.iter().any(|x| x.is_nan())) {
        return r;
    }
    let (m, k, n) = (a.shape()[0], a.shape()[1], b.shape()[1]);
    let (av, bv, mut out) = (a.to_vec(), b.to_vec(), r.to_vec());
    for i in 0..m {
        for j in 0..n {
            if !out[i * n + j].is_nan() {
                continue;
            }
            let p: Vec<f64> = (0..k)
                .map(|q| {
                    let (x, y) = (av[i * k + q], bv[q * n + j]);
                    strong(if tangent_left { x } else { y }, x * y)
                })
                .collect();
            out[i * n + j] = tree_dot_strided(&p, 0, 1, &[1.0], 0, 0, k);
        }
    }
    Tensor::from_vec_unchecked(out, r.shape())
}
