//! Phase 3 learning gate: forward-over-reverse through `DualTensor::mul_elem`
//! (`crates/cjc-ad/src/value.rs`). Each test reaches `mul_elem` through the
//! public API: `Mul` in the forward pass carries a tangent, and the backward
//! pass of `Mul` multiplies dual tensors.
//!
//!   cargo test -p cjc-ad --test gate_mul_elem

use cjc_ad::GradGraph;
use cjc_runtime::Tensor;

fn t(d: &[f64]) -> Tensor {
    Tensor::from_vec_unchecked(d.to_vec(), &[d.len()])
}

/// f = Σ x⊙x has H = 2I, so H v = 2v, exactly: no rounding anywhere.
#[test]
fn square_has_hessian_two() {
    let mut g = GradGraph::new();
    let x = g.parameter(t(&[0.3, -1.7, 2.5, 1e-300, -4e150]));
    let y = g.mul(x, x);
    let loss = g.sum(y);
    let v = t(&[1.0, -0.5, 3.0, 7.0, 1e-200]);
    let hv = g.hvp(loss, x, &v).unwrap().to_vec();
    let want: Vec<f64> = v.to_vec().iter().map(|a| 2.0 * a).collect();
    assert_eq!(hv, want);
}

/// f = Σ x⊙c with c a constant input: linear in x, so H v = 0 everywhere.
#[test]
fn product_with_a_constant_has_no_curvature() {
    let mut g = GradGraph::new();
    let x = g.parameter(t(&[0.3, -1.7, 2.5]));
    let c = g.input(t(&[4.0, -0.25, 1e10]));
    let y = g.mul(x, c);
    let loss = g.sum(y);
    let hv = g.hvp(loss, x, &t(&[1.0, 2.0, -3.0])).unwrap().to_vec();
    assert!(hv.iter().all(|&h| h == 0.0), "{hv:?}");
}

/// f = Σ (x⊙w)⊙(x⊙w) with w a parameter too. d²f/dx² = 2 w², so
/// H v = 2 w² v; and the mixed term reaches w's gradient. Checked against the
/// closed form to rounding, and the gradient part against `backward` to the bit.
#[test]
fn two_products_in_a_row() {
    let xs = [0.5, -1.25, 3.0];
    let ws = [2.0, 0.75, -1.5];
    let vs = [1.0, -2.0, 0.5];
    let mut g = GradGraph::new();
    let x = g.parameter(t(&xs));
    let w = g.parameter(t(&ws));
    let a = g.mul(x, w);
    let b = g.mul(a, a);
    let loss = g.sum(b);
    let (grad, hv) = g.gradient_and_hvp(loss, x, &t(&vs)).unwrap();
    for i in 0..3 {
        let want = 2.0 * ws[i] * ws[i] * vs[i];
        assert!((hv.to_vec()[i] - want).abs() <= 4.0 * f64::EPSILON * want.abs(), "{i}: {hv:?}");
    }
    g.backward(loss);
    assert_eq!(grad.to_vec(), g.grad(x).unwrap().to_vec(), "the value part is the plain backward pass");
}

/// The bits of the committed version (`15d911d`) on a graph that mixes `Mul`
/// with other ops. A formula that is right but groups the sums differently
/// (for example `(a + a')(b + b') - a b - a' b'`) fails here: the bits are the
/// contract, not only the value.
#[test]
fn bits_are_those_of_the_reference() {
    let mut g = GradGraph::new();
    let x = g.parameter(t(&[0.3, -1.2, 2.5, 4.0]));
    let s = g.sin(x);
    let p = g.mul(s, x);
    let e = g.exp(p);
    let q = g.mul(e, s);
    let loss = g.sum(q);
    let v = t(&[1.0, -0.5, 0.25, 2.0]);
    let hv: Vec<u64> = g.hvp(loss, x, &v).unwrap().to_vec().iter().map(|h| h.to_bits()).collect();
    assert_eq!(hv, PINNED, "got {:?}", hv.iter().map(|b| format!("{b:#018x}")).collect::<Vec<_>>());
}

const PINNED: [u64; 4] = [0x3ff9718bbc7a8b5e, 0x40018a285d5343d1, 0x3ff1762c1c9cc63c, 0xbfdd647900a2b2d8];
