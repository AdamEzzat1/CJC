//! Scholium job 0003: one copy of each derivative rule (journal 0046).
//!
//! - The shared rules keep the bits of the formulas they replaced.
//! - `backward` and `backward_with_seed(ones)` agree to the bit, the sign of
//!   zero included.
//! - A fused MLP layer has the gradients of the same layer built from
//!   separate ops, to the bit.
//! - On `Dual`, each rule's tangent agrees with its pullback.

use cjc_ad::pinn::Activation;
use cjc_ad::rules::{Elementwise, SELU_ALPHA, SELU_LAMBDA};
use cjc_ad::{Dual, GradGraph};
use cjc_repro::dmath::DetMath;
use cjc_runtime::Tensor;

fn t(data: &[f64], shape: &[usize]) -> Tensor {
    Tensor::from_vec_unchecked(data.to_vec(), shape)
}

fn bits(t: &Tensor) -> Vec<u64> {
    t.to_vec().iter().map(|x| x.to_bits()).collect()
}

/// Inputs with the edges: signed zeros, tails, infinities, NaN.
fn inputs() -> Vec<f64> {
    let mut v = vec![
        0.0, -0.0, 1e-300, -1e-300, 1e-8, -1e-8, 0.5, -0.5, 1.0, -1.0, 2.5, -2.5, 20.0, -20.0,
        40.0, -40.0, 700.0, -700.0, 1e300, -1e300,
        f64::INFINITY, f64::NEG_INFINITY, f64::NAN,
    ];
    // A deterministic spread (SplitMix64).
    let mut s: u64 = 0x5eed_0046;
    for _ in 0..400 {
        s = s.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = s;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        let u = (z >> 11) as f64 / (1u64 << 53) as f64;
        v.push((u - 0.5) * 24.0);
    }
    v
}

const OPS: &[Elementwise] = &[
    Elementwise::Exp, Elementwise::Ln, Elementwise::Log2, Elementwise::Sin, Elementwise::Cos,
    Elementwise::Sqrt, Elementwise::Pow(3.0), Elementwise::Pow(0.0), Elementwise::Pow(-1.5),
    Elementwise::Abs, Elementwise::Sigmoid, Elementwise::Relu, Elementwise::Tanh,
    Elementwise::Gelu, Elementwise::Silu, Elementwise::Elu, Elementwise::Selu,
    Elementwise::Clamp { min: -1.0, max: 2.0 },
];

/// The formulas as they were written before (`2f38c75`), copied by hand.
fn old_fwd(op: Elementwise, x: f64) -> f64 {
    match op {
        Elementwise::Exp => x.det_exp(),
        Elementwise::Ln => x.det_ln(),
        Elementwise::Log2 => x.det_log2(),
        Elementwise::Sin => x.det_sin(),
        Elementwise::Cos => x.det_cos(),
        Elementwise::Sqrt => x.sqrt(),
        Elementwise::Pow(n) => x.det_powf(n),
        Elementwise::Abs => x.abs(),
        Elementwise::Sigmoid => 1.0 / (1.0 + (-x).det_exp()),
        Elementwise::Relu => cjc_runtime::extremum::relu(x),
        Elementwise::Tanh => x.det_tanh(),
        Elementwise::Gelu => {
            let inner = (2.0_f64 / std::f64::consts::PI).sqrt() * (x + 0.044715 * x * x * x);
            0.5 * x * (1.0 + inner.det_tanh())
        }
        Elementwise::Silu => x / (1.0 + (-x).det_exp()),
        Elementwise::Elu => if x > 0.0 { x } else { x.det_exp() - 1.0 },
        Elementwise::Selu => {
            if x > 0.0 { SELU_LAMBDA * x } else { SELU_LAMBDA * SELU_ALPHA * (x.det_exp() - 1.0) }
        }
        Elementwise::Clamp { min, max } => cjc_runtime::extremum::clamp(x, min, max),
    }
}

/// The old unfused backward: `g * local`, except `ln` (`g / x`) and `exp` (`g * y`).
fn old_pullback(op: Elementwise, x: f64, y: f64, g: f64) -> f64 {
    let local = match op {
        Elementwise::Exp => return g * y,
        Elementwise::Ln => return g / x,
        Elementwise::Log2 => 1.0 / (x * std::f64::consts::LN_2),
        Elementwise::Sin => x.det_cos(),
        Elementwise::Cos => -x.det_sin(),
        Elementwise::Sqrt => 0.5 / y,
        Elementwise::Pow(n) => if n == 0.0 { 0.0 } else { n * x.det_powf(n - 1.0) },
        Elementwise::Abs => if x > 0.0 { 1.0 } else if x < 0.0 { -1.0 } else { 0.0 },
        Elementwise::Sigmoid => y * (1.0 - y),
        Elementwise::Relu => if x > 0.0 { 1.0 } else { 0.0 },
        Elementwise::Tanh => 1.0 - y * y,
        Elementwise::Gelu => {
            let c = (2.0_f64 / std::f64::consts::PI).sqrt();
            let k = c * (x + 0.044715 * x * x * x);
            let tanh_k = k.det_tanh();
            let dk = c * (1.0 + 3.0 * 0.044715 * x * x);
            0.5 * (1.0 + tanh_k) + 0.5 * x * (1.0 - tanh_k * tanh_k) * dk
        }
        Elementwise::Silu => {
            let s = 1.0 / (1.0 + (-x).det_exp());
            s * (1.0 + x * (1.0 - s))
        }
        Elementwise::Elu => if x > 0.0 { 1.0 } else { x.det_exp() },
        Elementwise::Selu => {
            if x > 0.0 { SELU_LAMBDA } else { SELU_LAMBDA * SELU_ALPHA * x.det_exp() }
        }
        Elementwise::Clamp { min, max } => if x >= min && x <= max { 1.0 } else { 0.0 },
    };
    g * local
}

fn same_bits(a: f64, b: f64) -> bool {
    a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan())
}

#[test]
fn shared_rules_keep_the_old_bits() {
    let gs = [1.0, -1.0, 0.0, -0.0, 3.7, -1e-200, f64::INFINITY];
    for &op in OPS {
        // Changed on purpose in journal 0047 (Scholium job 0001): the slopes
        // of sigmoid and tanh come from the input now, see
        // `sigmoid_tanh_tails.rs`. Their forward values keep their bits.
        // Changed on purpose in journal 0075 (ADR-0067): GELU, and the slopes of
        // GELU and SiLU, see `gelu_silu_formulas.rs`.
        let slope_changed = matches!(
            op,
            Elementwise::Sigmoid | Elementwise::Tanh | Elementwise::Gelu | Elementwise::Silu
        );
        // Changed on purpose in journal 0049: elu and selu take expm1 instead
        // of `e^x - 1`, see `edge_rules.rs`. Their slopes keep their bits.
        let fwd_changed = matches!(op, Elementwise::Elu | Elementwise::Selu | Elementwise::Gelu);
        for &x in &inputs() {
            let y = op.fwd(x);
            if !fwd_changed {
                assert!(same_bits(y, old_fwd(op, x)), "{op:?} fwd at {x:e}: {y:e}");
            }
            if slope_changed {
                continue;
            }
            for &g in &gs {
                let (got, want) = (op.pullback(x, y, g), old_pullback(op, x, y, g));
                assert!(same_bits(got, want), "{op:?} pullback at x={x:e} g={g:e}: {got:e} against {want:e}");
            }
        }
    }
}

/// A graph whose parameter gradient is -0.0: relu of a negative number,
/// times a negative weight. The old `backward` added it to +0.0 and gave +0.0.
fn negative_zero_graph() -> (GradGraph, usize, usize, usize) {
    let mut g = GradGraph::new();
    let x = g.parameter(t(&[-1.0, 2.0], &[2]));
    let w = g.input(t(&[-3.0, 0.5], &[2]));
    let r = g.relu(x);
    let out = g.mul(r, w);
    let loss = g.sum(out);
    (g, x, out, loss)
}

#[test]
fn backward_keeps_a_negative_zero() {
    let (mut g, x, _, loss) = negative_zero_graph();
    g.backward(loss);
    let grad = g.grad(x).expect("a parameter has a gradient");
    assert_eq!(bits(&grad), vec![(-0.0f64).to_bits(), 0.5f64.to_bits()]);
}

#[test]
fn backward_is_backward_with_seed_of_ones() {
    let (mut a, x, out, loss) = negative_zero_graph();
    a.backward(loss);
    let (mut b, _, _, _) = negative_zero_graph();
    b.backward_with_seed(out, &t(&[1.0, 1.0], &[2]));
    assert_eq!(bits(&a.grad(x).unwrap()), bits(&b.grad(x).unwrap()));
}

#[test]
fn a_second_backward_adds_and_keeps_signs() {
    let (mut g, x, _, loss) = negative_zero_graph();
    g.backward(loss);
    g.backward(loss);
    assert_eq!(bits(&g.grad(x).unwrap()), vec![(-0.0f64).to_bits(), 1.0f64.to_bits()]);
    g.zero_grad();
    g.backward(loss);
    assert_eq!(bits(&g.grad(x).unwrap()), vec![(-0.0f64).to_bits(), 0.5f64.to_bits()]);
}

const ACTS: &[Activation] = &[
    Activation::Tanh, Activation::Sigmoid, Activation::Relu, Activation::None, Activation::Gelu,
    Activation::Silu, Activation::Elu, Activation::Selu, Activation::SinAct,
];

fn act_node(g: &mut GradGraph, act: Activation, z: usize) -> usize {
    match act {
        Activation::Tanh => g.tanh_act(z),
        Activation::Sigmoid => g.sigmoid(z),
        Activation::Relu => g.relu(z),
        Activation::None => z,
        Activation::Gelu => g.gelu(z),
        Activation::Silu => g.silu(z),
        Activation::Elu => g.elu(z),
        Activation::Selu => g.selu(z),
        Activation::SinAct => g.sin(z),
    }
}

fn layer_data() -> (Tensor, Tensor, Tensor, Tensor, Tensor) {
    let input = t(&[0.3, -1.2, 2.0, 0.7, -0.4, 1.1, -2.5, 0.05, 1.9, -0.6, 0.0, 3.0], &[4, 3]);
    let w1 = t(&[0.5, -0.25, 1.5, -1.0, 0.75, 0.1], &[2, 3]);
    let b1 = t(&[0.2, -0.3], &[2]);
    let w2 = t(&[1.25, -0.5, 0.3, -2.0, 0.6, 0.9], &[2, 3]);
    let seed = t(&[1.0, -2.0, 0.5, 0.25, -1.5, 3.0, -0.75, 1.0, 2.0, -1.0, 0.1, 0.4], &[4, 3]);
    (input, w1, b1, w2, seed)
}

/// Gradients of `input`, `w1`, `b1`, `w2` for one layer, fused or not.
fn layer_grads(act: Activation, fused: bool, matmul: bool) -> Vec<Vec<u64>> {
    let (input, w1, b1, w2, seed) = layer_data();
    let mut g = GradGraph::new();
    let i = g.parameter(input);
    let a = g.parameter(w1);
    let b = g.parameter(b1);
    let c = g.parameter(w2);
    let out = match (fused, matmul) {
        (true, false) => g.mlp_layer(i, a, b, act),
        (true, true) => g.mlp_layer_matmul(i, a, b, act, c),
        (false, _) => {
            let at = g.transpose_op(a);
            let z = g.matmul(i, at);
            let z = g.add(z, b);
            let h = act_node(&mut g, act, z);
            if matmul { g.matmul(h, c) } else { h }
        }
    };
    let seed = if matmul { seed } else { t(&seed.to_vec()[..8], &[4, 2]) };
    g.backward_with_seed(out, &seed);
    let leaves = if matmul { vec![i, a, b, c] } else { vec![i, a, b] };
    leaves.into_iter().map(|k| bits(&g.grad(k).unwrap())).collect()
}

#[test]
fn fused_layers_have_the_gradients_of_their_parts() {
    for &act in ACTS {
        assert_eq!(layer_grads(act, true, false), layer_grads(act, false, false), "mlp_layer {act:?}");
        assert_eq!(layer_grads(act, true, true), layer_grads(act, false, true), "mlp_layer_matmul {act:?}");
    }
}

/// Forward tangent against reverse pullback: `fwd(x + ε).deriv` is the slope
/// that `pullback(x, y, 1)` gives, up to rounding. Sigmoid and tanh are
/// checked on all of [-15, 15] since journal 0047.
#[test]
fn dual_tangent_agrees_with_the_pullback() {
    for &op in OPS {
        for &x in &inputs() {
            if !x.is_finite() || x.abs() > 15.0 || x == 0.0 {
                continue;
            }
            // Silu and GELU still compute `1 - s` and `1 - tanh²` (journal 0047).
            let tail = matches!(op, Elementwise::Silu | Elementwise::Gelu);
            if tail && x.abs() > 3.0 {
                continue;
            }
            if matches!(op, Elementwise::Ln | Elementwise::Log2 | Elementwise::Sqrt | Elementwise::Pow(_)) && x <= 0.0 {
                continue;
            }
            if let Elementwise::Clamp { min, max } = op {
                if x == min || x == max { continue; }
            }
            let y = op.fwd(x);
            let reverse = op.pullback(x, y, 1.0);
            let forward = op.fwd(Dual::variable(x)).deriv;
            let err = (forward - reverse).abs();
            let scale = forward.abs().max(reverse.abs()).max(1e-300);
            // The floor covers slopes that are a cancellation of O(1) terms
            // (GELU's slope is 0 near x = -0.75).
            assert!(forward == reverse || err <= 1e-12 * scale + 1e-15, "{op:?} at {x:e}: forward {forward:e}, reverse {reverse:e}");
        }
    }
}

/// The runtime's `gelu` builtin and the AD rule compute the same bits.
#[test]
fn runtime_gelu_is_the_rule() {
    let xs = inputs();
    let got = bits(&t(&xs, &[xs.len()]).gelu());
    let want: Vec<u64> = xs.iter().map(|&x| Elementwise::Gelu.fwd(x).to_bits()).collect();
    for (i, (g, w)) in got.iter().zip(&want).enumerate() {
        assert!(g == w || (f64::from_bits(*g).is_nan() && f64::from_bits(*w).is_nan()), "gelu at {:e}", xs[i]);
    }
}

#[test]
fn reforward_reproduces_every_elementwise_op() {
    for &op in OPS {
        let mut g = GradGraph::new();
        let x = g.parameter(t(&[0.3, -1.7, 2.2], &[3]));
        let y = match op {
            Elementwise::Exp => g.exp(x),
            Elementwise::Ln => g.ln(x),
            Elementwise::Log2 => g.log2(x),
            Elementwise::Sin => g.sin(x),
            Elementwise::Cos => g.cos(x),
            Elementwise::Sqrt => g.sqrt(x),
            Elementwise::Pow(n) => g.pow(x, n),
            Elementwise::Abs => g.abs(x),
            Elementwise::Sigmoid => g.sigmoid(x),
            Elementwise::Relu => g.relu(x),
            Elementwise::Tanh => g.tanh_act(x),
            Elementwise::Gelu => g.gelu(x),
            Elementwise::Silu => g.silu(x),
            Elementwise::Elu => g.elu(x),
            Elementwise::Selu => g.selu(x),
            Elementwise::Clamp { min, max } => g.clamp(x, min, max),
        };
        let fresh = bits(&g.tensor(y));
        g.set_tensor(x, t(&[0.3, -1.7, 2.2], &[3]));
        g.reforward(y, y).unwrap();
        assert_eq!(bits(&g.tensor(y)), fresh, "{op:?}");
        let want: Vec<u64> = [0.3, -1.7, 2.2].iter().map(|&v| op.fwd(v).to_bits()).collect();
        assert_eq!(fresh, want, "{op:?}");
    }
}
