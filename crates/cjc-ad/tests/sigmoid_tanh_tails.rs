//! Scholium job 0001: the gradients of sigmoid and tanh keep their digits in
//! the tails (journal 0047).
//!
//! `y (1 - y)` and `1 - y²` are 0 once the output rounds to ±1 (sigmoid at
//! x > 37, tanh at |x| > 19), where the slope is a small normal number. The
//! rules now work from the input. References: mpmath at 50 digits
//! (`oracles/act_grad.py`), rounded to f64.

use cjc_ad::pinn::Activation;
use cjc_ad::rules::Elementwise;
use cjc_ad::GradGraph;
use cjc_runtime::Tensor;

/// (x, sigmoid'(x), tanh'(x)), the f64 nearest the 50-digit slope.
const REFERENCE: &[(f64, f64, f64)] = &[
    (-745.0, 5e-324, 0.0),
    (-100.0, 3.720075976020836e-44, 5.53558610694695e-87),
    (-40.0, 4.248354255291589e-18, 7.219405551381661e-35),
    (-20.0, 2.061153613941849e-09, 1.6993417021166355e-17),
    (-1e-10, 0.25, 1.0),
    (0.0, 0.25, 1.0),
    (1e-10, 0.25, 1.0),
    (0.5, 0.2350037122015945, 0.7864477329659274),
    (1.0, 0.19661193324148185, 0.4199743416140261),
    (5.0, 0.006648056670790155, 0.0001815832309438067),
    (17.38, 2.831143482112333e-08, 3.2061497296056444e-15),
    (20.0, 2.061153613941849e-09, 1.6993417021166355e-17),
    (37.0, 8.533047625744065e-17, 2.9125160713286574e-32),
    (40.0, 4.248354255291589e-18, 7.219405551381661e-35),
    (100.0, 3.720075976020836e-44, 5.53558610694695e-87),
    (700.0, 9.85967654375977e-305, 0.0),
];

/// Units in the last place of `r` (the subnormal spacing at 0).
fn ulp(r: f64) -> f64 {
    let r = r.abs();
    if r < f64::MIN_POSITIVE {
        return f64::from_bits(1);
    }
    f64::from_bits(r.to_bits() + 1) - r
}

fn within(got: f64, want: f64, ulps: f64) -> bool {
    (got - want).abs() <= ulps * ulp(want)
}

fn slope(op: Elementwise, x: f64) -> f64 {
    op.pullback(x, op.fwd(x), 1.0)
}

#[test]
fn slopes_match_mpmath_in_the_tails() {
    // `oracles/act_grad.py` measures at most 3.15 ulp on 12,045 inputs.
    for &(x, sig, th) in REFERENCE {
        let (s, t) = (slope(Elementwise::Sigmoid, x), slope(Elementwise::Tanh, x));
        assert!(within(s, sig, 4.0), "sigmoid' at {x}: {s:e}, want {sig:e}");
        assert!(within(t, th, 4.0), "tanh' at {x}: {t:e}, want {th:e}");
    }
}

#[test]
fn slopes_at_the_edges() {
    for op in [Elementwise::Sigmoid, Elementwise::Tanh] {
        assert_eq!(slope(op, f64::INFINITY), 0.0);
        assert_eq!(slope(op, f64::NEG_INFINITY), 0.0);
        assert!(slope(op, f64::NAN).is_nan());
        // Even functions: the same bits on both sides.
        for x in [1e-300, 0.3, 7.0, 25.0, 300.0] {
            assert_eq!(slope(op, x).to_bits(), slope(op, -x).to_bits(), "{op:?} at ±{x}");
        }
    }
}

#[test]
fn a_graph_gets_the_tail_gradient() {
    let mut g = GradGraph::new();
    let x = g.parameter(Tensor::from_vec_unchecked(vec![40.0, -20.0, 20.0], &[3]));
    let s = g.sigmoid(x);
    let ls = g.sum(s);
    g.backward(ls);
    let gs = g.grad(x).unwrap().to_vec();
    assert!(within(gs[0], 4.248354255291589e-18, 4.0), "{gs:?}");
    assert!(within(gs[1], 2.061153613941849e-09, 4.0), "{gs:?}");

    let mut g = GradGraph::new();
    let x = g.parameter(Tensor::from_vec_unchecked(vec![20.0, -25.0], &[2]));
    let t = g.tanh_act(x);
    let lt = g.sum(t);
    g.backward(lt);
    let gt = g.grad(x).unwrap().to_vec();
    assert!(within(gt[0], 1.6993417021166355e-17, 4.0), "{gt:?}");
    assert!(gt[1] > 0.0, "{gt:?}");
}

/// The fused layers use the same rule: a saturated unit still passes a
/// gradient to its weights.
#[test]
fn a_saturated_fused_layer_passes_a_gradient() {
    for act in [Activation::Tanh, Activation::Sigmoid] {
        let mut g = GradGraph::new();
        let input = g.input(Tensor::from_vec_unchecked(vec![1.0], &[1, 1]));
        let w = g.parameter(Tensor::from_vec_unchecked(vec![40.0], &[1, 1]));
        let b = g.parameter(Tensor::from_vec_unchecked(vec![0.0], &[1]));
        let out = g.mlp_layer(input, w, b, act);
        let loss = g.sum(out);
        g.backward(loss);
        let dw = g.grad(w).unwrap().to_vec()[0];
        let want = match act { Activation::Tanh => 7.219405551381661e-35, _ => 4.248354255291589e-18 };
        assert!(within(dw, want, 4.0), "{act:?}: {dw:e}");
    }
}
