//! Wrong gradients found by `cjc-difffuzz grad` (docs/journal/0013-gradients.md).

use cjc_ad::{Dual, GradGraph, GradOp};
use cjc_runtime::Tensor;

fn t(data: &[f64], shape: &[usize]) -> Tensor {
    Tensor::from_vec(data.to_vec(), shape).unwrap()
}

/// The gradient of `sum(node * seed)` by both backward passes.
fn both(g: &mut GradGraph, node: usize, seed: &Tensor, param: usize) -> [Vec<f64>; 2] {
    g.zero_grad();
    g.backward_with_seed(node, seed);
    let seeded = g.grad(param).unwrap().to_vec();
    g.zero_grad();
    let s = g.input(seed.clone());
    let scaled = g.mul(node, s);
    let loss = g.sum(scaled);
    g.backward(loss);
    [g.grad(param).unwrap().to_vec(), seeded]
}

/// `x^T x`: one gradient arrives as a transposed view. Adding it read the
/// buffer in storage order.
#[test]
fn a_matrix_used_directly_and_transposed() {
    let mut g = GradGraph::new();
    let x = g.parameter(t(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3]));
    let xt = g.transpose_op(x);
    let y = g.matmul(xt, x);
    let seed = t(&[1.0, 2.0, 0.0, 0.0, 1.0, 0.0, 3.0, 0.0, 1.0], &[3, 3]);
    // d/dx sum(S * x^T x) = x (S + S^T).
    let want = vec![15.0, 6.0, 9.0, 36.0, 18.0, 24.0];
    assert_eq!(both(&mut g, y, &seed, x), [want.clone(), want]);
}

#[test]
fn add_assign_reads_views_in_order() {
    let m = t(&[1.0, 2.0, 3.0, 4.0], &[2, 2]);
    let zero = t(&[0.0; 4], &[2, 2]);
    let mut a = zero.clone();
    a.add_assign_unchecked(&m.transpose());
    assert_eq!(a.to_vec(), [1.0, 3.0, 2.0, 4.0]);
    let mut b = m.transpose();
    b.add_assign_unchecked(&m);
    assert_eq!(b.to_vec(), [2.0, 5.0, 5.0, 8.0]);
    assert_eq!(m.to_vec(), [1.0, 2.0, 3.0, 4.0], "the shared buffer is untouched");
    let row = t(&[9.0, 9.0, 5.0, 6.0], &[2, 2]).slice(&[(1, 2), (0, 2)]).unwrap();
    let mut c = t(&[1.0, 1.0], &[1, 2]);
    c.add_assign_unchecked(&row);
    assert_eq!(c.to_vec(), [6.0, 7.0]);
}

/// Only the field that was read gets a gradient. `backward` gave it to every
/// field, or panicked.
#[test]
fn a_field_gets_only_its_own_gradient() {
    for (parent_is, size) in [("struct", 2), ("map", 2), ("struct", 1)] {
        let mut g = GradGraph::new();
        let data: Vec<f64> = (0..3 * size).map(|i| i as f64).collect();
        let parent = g.parameter(t(&data, &[3 * size]));
        let op = if parent_is == "struct" {
            GradOp::StructField { parent, field_index: 1, total_fields: 3 }
        } else {
            GradOp::MapLookup { map_node: parent, key_index: 1, total_keys: 3 }
        };
        let field = g.push_node(op, t(&data[size..2 * size], &[size]), None);
        let seed: Vec<f64> = (0..size).map(|i| i as f64 + 5.0).collect();
        let mut want = vec![0.0; 3 * size];
        want[size..2 * size].copy_from_slice(&seed);
        assert_eq!(both(&mut g, field, &t(&seed, &[size]), parent), [want.clone(), want]);
    }
}

/// In 3-D, only axis 0 was right: values and gradients came out in the wrong order.
#[test]
fn cat_works_on_every_axis() {
    for axis in 0..3 {
        let mut g = GradGraph::new();
        let mut shapes = [[2, 2, 2]; 2];
        shapes[1][axis] = 1;
        let a = g.parameter(t(&(0..8).map(f64::from).collect::<Vec<_>>(), &shapes[0]));
        let b = g.parameter(t(&[10.0, 11.0, 12.0, 13.0], &shapes[1]));
        let y = g.cat(&[a, b], axis);
        let out = g.tensor(y);
        // An element's gradient is the seed at the place where the element went.
        let seed = t(&(0..12).map(|i| f64::from(i) + 0.5).collect::<Vec<_>>(), out.shape());
        let [ga, gb] = [a, b].map(|p| both(&mut g, y, &seed, p));
        let mut i = [0; 3];
        for at in 0..12 {
            (i[0], i[1], i[2]) = (at / (out.shape()[1] * out.shape()[2]), at / out.shape()[2] % out.shape()[1], at % out.shape()[2]);
            let (first, mut j, s) = (i[axis] < 2, i, if i[axis] < 2 { shapes[0] } else { shapes[1] });
            if !first {
                j[axis] -= 2;
            }
            let k = (j[0] * s[1] + j[1]) * s[2] + j[2];
            assert_eq!(out.get(&i).unwrap(), if first { k as f64 } else { 10.0 + k as f64 });
            for pass in if first { &ga } else { &gb } {
                assert_eq!(pass[k], at as f64 + 0.5, "axis {axis}, {i:?}");
            }
        }
    }
}

/// The rule was `softmax - targets`, right only when a row of targets sums to 1.
/// Equal logits make the softmax exactly 1/2.
#[test]
fn cross_entropy_accepts_targets_with_any_sum() {
    let mut g = GradGraph::new();
    let x = g.parameter(t(&[0.0; 8], &[4, 2]));
    // Weighted, one-hot, masked, and with a negative entry.
    let targets = g.input(t(&[3.0, 1.0, 1.0, 0.0, 0.0, 0.0, -1.0, 2.0], &[4, 2]));
    let loss = g.cross_entropy(x, targets);
    let want = vec![-1.0, 1.0, -0.5, 0.5, 0.0, 0.0, 1.5, -1.5];
    assert_eq!(both(&mut g, loss, &t(&[1.0], &[1]), x), [want.clone(), want]);
}

/// One-hot targets are the common case. The other elements keep the bits of the softmax, and the
/// hot one is `-(1 - softmax)` to the last digits: `softmax - 1` lost them for a confident
/// prediction (journal 0044; before it, this test pinned the bits of `softmax - targets`).
#[test]
fn cross_entropy_with_one_hot_targets_keeps_its_digits() {
    let mut g = GradGraph::new();
    let x = g.parameter(t(&[30.0, 0.0, -1.5], &[1, 3]));
    let targets = g.input(t(&[1.0, 0.0, 0.0], &[1, 3]));
    let loss = g.cross_entropy(x, targets);
    let s = g.softmax(x);
    let soft = g.tensor(s).to_vec();
    g.backward(loss);
    let got = g.grad(x).unwrap().to_vec();
    assert_eq!(bits(&got[1..]), bits(&soft[1..]));
    // -(e^-30 + e^-31.5) / (1 + e^-30 + e^-31.5), from mpmath at 50 digits.
    let exact = -1.1445590880484798e-13;
    assert!(((got[0] - exact) / exact).abs() < 4.0 * f64::EPSILON, "{}", got[0]);
    assert!(((soft[0] - 1.0 - exact) / exact).abs() > 1e-4, "the old rule lost these digits");
}

fn bits(v: &[f64]) -> Vec<u64> {
    v.iter().map(|x| x.to_bits()).collect()
}

/// `backward_with_seed` computed `g * (1 / x)`, which rounds twice, and is
/// infinite when only `1 / x` overflows.
#[test]
fn ln_gradient_divides_once_in_both_passes() {
    let xs: Vec<f64> = (1..400).map(|i| i as f64 * 0.37).chain([1e-310]).collect();
    let gs: Vec<f64> = (1..400).map(|i| 5.0 - i as f64 * 0.11).chain([1e-10]).collect();
    let n = xs.len();
    let mut g = GradGraph::new();
    let x = g.parameter(t(&xs, &[n]));
    let y = g.ln(x);
    let [plain, seeded] = both(&mut g, y, &t(&gs, &[n]), x);
    let want: Vec<f64> = gs.iter().zip(&xs).map(|(g, x)| g / x).collect();
    assert!(want.iter().all(|v| v.is_finite()));
    assert_eq!(bits(&plain), bits(&want));
    assert_eq!(bits(&seeded), bits(&want));
}

/// The first pass computed `x * (1 / (1 + exp(-x)))`, `reforward` and
/// `Tensor::silu` divided once.
#[test]
fn silu_has_one_value_on_every_path() {
    let xs: Vec<f64> = (-400..400).map(|i| i as f64 * 0.0371).chain([-800.0, -0.0, 800.0]).collect();
    let input = t(&xs, &[xs.len()]);
    let mut g = GradGraph::new();
    let x = g.parameter(input.clone());
    let y = g.silu(x);
    let first = bits(&g.tensor(y).to_vec());
    assert_eq!(first, bits(&input.silu().to_vec()));
    g.reforward(x, y).unwrap();
    assert_eq!(first, bits(&g.tensor(y).to_vec()));
}

/// The slope was `0 * x^-1`: NaN at 0, and wherever `1 / x` overflows.
#[test]
fn a_power_of_zero_has_slope_zero() {
    let xs = [0.0, -0.0, 1e-310, -2.0, 3.0, f64::INFINITY];
    for n in [0.0, -0.0] {
        let mut g = GradGraph::new();
        let x = g.parameter(t(&xs, &[6]));
        let y = g.pow(x, n);
        assert_eq!(g.tensor(y).to_vec(), [1.0; 6]);
        assert_eq!(both(&mut g, y, &t(&[2.0; 6], &[6]), x), [vec![0.0; 6], vec![0.0; 6]]);
        for v in xs {
            assert_eq!(Dual::variable(v).pow(n).deriv, 0.0, "{v}");
        }
    }
}

/// Other exponents keep their slope at 0, also where it is infinite.
#[test]
fn other_powers_keep_their_slope_at_zero() {
    for (n, want) in [(1.0, 1.0), (2.0, 0.0), (3.0, 0.0), (0.5, f64::INFINITY)] {
        let mut g = GradGraph::new();
        let x = g.parameter(t(&[0.0], &[1]));
        let y = g.pow(x, n);
        assert_eq!(both(&mut g, y, &t(&[1.0], &[1]), x), [vec![want], vec![want]], "{n}");
    }
}

/// It normalised the whole tensor. Each feature must equal the same feature alone,
/// in the value, after `reforward` and in both gradients.
#[test]
fn batch_norm_normalises_each_feature_on_its_own() {
    let (rows, cols) = (4, 6);
    let x: Vec<f64> = (0..rows * cols).map(|i| ((i * 7 % 24) as f64 - 9.0) * 10f64.powi((i % cols) as i32 - 2)).collect();
    let s: Vec<f64> = (0..rows * cols).map(|i| (i * 5 % 11) as f64 - 4.5).collect();
    let column = |v: &[f64], c: usize| v.iter().skip(c).step_by(cols).copied().collect::<Vec<_>>();
    let run = |x: &[f64], s: &[f64], shape: &[usize]| {
        let mut g = GradGraph::new();
        let p = g.parameter(t(x, shape));
        let y = g.batch_norm(p);
        let value = g.tensor(y).to_vec();
        g.reforward(p, y).unwrap();
        assert_eq!(bits(&g.tensor(y).to_vec()), bits(&value));
        let [plain, seeded] = both(&mut g, y, &t(s, shape), p);
        [value, plain, seeded]
    };
    for shape in [&[4, 6][..], &[4, 2, 3]] {
        let whole = run(&x, &s, shape);
        for c in 0..cols {
            let alone = run(&column(&x, c), &column(&s, c), &[rows]);
            for (w, a) in whole.iter().zip(&alone) {
                assert_eq!(bits(&column(w, c)), bits(a), "{shape:?}, feature {c}");
            }
        }
    }
}

/// One feature is the case that was right. It keeps the bits of `layer_norm`.
#[test]
fn batch_norm_of_one_feature_is_layer_norm() {
    let x = t(&[0.3, -1.7, 2.9, 1e-3, 40.0], &[5]);
    let mut g = GradGraph::new();
    let p = g.input(x);
    let (b, l) = (g.batch_norm(p), g.layer_norm(p));
    assert_eq!(bits(&g.tensor(b).to_vec()), bits(&g.tensor(l).to_vec()));
    let one_row = g.input(t(&[1.0, 2.0, 3.0], &[1, 3]));
    let b = g.batch_norm(one_row);
    assert_eq!(g.tensor(b).to_vec(), [0.0; 3]);
}
