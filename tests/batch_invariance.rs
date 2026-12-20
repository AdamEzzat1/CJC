//! Batch invariance, "vmap as the spec" (Phase 1 step 4, decision D6;
//! `docs/program/PHASE1-STEP4-DESIGN.md`).
//!
//! JAX's `vmap` defines a batched op as the op mapped over rows, and vLLM's
//! batch-invariant mode demands the same of kernels. The check here is the
//! bitwise form of that: for every batched op, row `i` of `op(batch)` has the
//! same bits as `op` applied to row `i` alone, for several batch sizes, and
//! also when row `i` is passed as a zero-copy slice of the batch (a view,
//! which is where reductions used to read the wrong elements: H-12).
//!
//! Forward and backward. The autodiff softmax, layer norm and cross-entropy
//! used to normalise over the whole flattened tensor (findings B1–B3), so
//! row 0 of a batch depended on every other row.

use cjc_ad::GradGraph;
use cjc_runtime::Tensor;

const BATCHES: &[usize] = &[1, 2, 7, 64];
const WIDTH: usize = 13;

/// Deterministic, varied inputs (SplitMix64), wide dynamic range so that
/// whole-tensor normalisation would show up immediately.
fn batch(rows: usize, cols: usize, seed: u64) -> Tensor {
    let mut s = seed;
    let data: Vec<f64> = (0..rows * cols)
        .map(|k| {
            s = s.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = s;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^= z >> 31;
            let u = (z >> 11) as f64 / (1u64 << 53) as f64;
            // Row r gets an offset of 10·r so rows differ in scale.
            (u - 0.5) * 4.0 + 10.0 * (k / cols) as f64
        })
        .collect();
    Tensor::from_vec(data, &[rows, cols]).unwrap()
}

fn bits(v: &[f64]) -> Vec<u64> {
    v.iter().map(|x| x.to_bits()).collect()
}

fn row(t: &Tensor, i: usize) -> Vec<f64> {
    let c = t.shape()[1];
    t.to_vec()[i * c..(i + 1) * c].to_vec()
}

fn row_alone(t: &Tensor, i: usize) -> Tensor {
    Tensor::from_vec(row(t, i), &[1, t.shape()[1]]).unwrap()
}

fn row_view(t: &Tensor, i: usize) -> Tensor {
    t.slice(&[(i, i + 1), (0, t.shape()[1])]).unwrap()
}

/// `op(batch)` row `i` == `op(row i alone)` == `op(row i as a view)`,
/// bitwise, for every batch size and a spread of rows.
fn check_rowwise(name: &str, op: impl Fn(&Tensor) -> Tensor) {
    for &b in BATCHES {
        let x = batch(b, WIDTH, 0xC0FFEE + b as u64);
        let full = op(&x);
        let out_cols = full.shape()[1];
        for i in [0, b / 2, b - 1] {
            let want = bits(&full.to_vec()[i * out_cols..(i + 1) * out_cols]);
            assert_eq!(bits(&op(&row_alone(&x, i)).to_vec()), want, "{name}: batch {b}, row {i} alone");
            assert_eq!(bits(&op(&row_view(&x, i)).to_vec()), want, "{name}: batch {b}, row {i} as a view");
        }
    }
}

// ── Runtime ops ───────────────────────────────────────────────────────

#[test]
fn runtime_softmax_is_batch_invariant() {
    check_rowwise("Tensor::softmax", |x| x.softmax().unwrap());
}

#[test]
fn runtime_layer_norm_is_batch_invariant() {
    let gamma = Tensor::from_vec(vec![1.5; WIDTH], &[WIDTH]).unwrap();
    let beta = Tensor::from_vec(vec![-0.25; WIDTH], &[WIDTH]).unwrap();
    check_rowwise("Tensor::layer_norm", |x| x.layer_norm(&gamma, &beta, 1e-5).unwrap());
}

#[test]
fn runtime_axis_reductions_are_batch_invariant() {
    check_rowwise("sum_axis", |x| x.sum_axis(1).unwrap());
    check_rowwise("mean_axis", |x| x.mean_axis(1, true).unwrap());
    check_rowwise("var_axis", |x| x.var_axis(1, true).unwrap());
    check_rowwise("std_axis", |x| x.std_axis(1, true).unwrap());
    check_rowwise("max_axis", |x| x.max_axis(1, true).unwrap().0);
    check_rowwise("min_axis", |x| x.min_axis(1, true).unwrap().0);
    check_rowwise("sort_axis", |x| x.sort_axis(1, false).unwrap());
}

#[test]
fn runtime_matmul_and_linear_are_batch_invariant() {
    let w = batch(WIDTH, 9, 7); // [13, 9]
    check_rowwise("matmul", |x| x.matmul(&w).unwrap());
    let wl = batch(5, WIDTH, 11); // [out 5, in 13]
    let bias = Tensor::from_vec(vec![0.125; 5], &[5]).unwrap();
    check_rowwise("linear", |x| x.linear(&wl, &bias).unwrap());
}

// ── Autodiff ops: forward and gradient ────────────────────────────────

/// Forward value and input gradient of `loss = Σ op(x) ⊙ w`, where `w`
/// differs per element so every output element gets its own upstream
/// gradient.
fn ad_value_and_grad(x: &Tensor, op: fn(&mut GradGraph, usize) -> usize) -> (Vec<f64>, Vec<f64>) {
    let mut g = GradGraph::new();
    let xi = g.parameter(x.clone());
    let y = op(&mut g, xi);
    let w = g.input(batch(x.shape()[0], x.shape()[1], 99).map(|v| v.sin()));
    let yw = g.mul(y, w);
    let loss = g.sum(yw);
    g.backward(loss);
    (g.tensor(y).to_vec(), g.grad(xi).expect("x is a parameter").to_vec())
}

fn check_ad_rowwise(name: &str, op: fn(&mut GradGraph, usize) -> usize) {
    for &b in BATCHES {
        let x = batch(b, WIDTH, 0xBEEF + b as u64);
        let (val, grad) = ad_value_and_grad(&x, op);
        for i in [0, b / 2, b - 1] {
            // The upstream weights for row i alone must be row i of the
            // batch's weights: build them the same way and slice.
            let mut g = GradGraph::new();
            let xi = g.parameter(row_alone(&x, i));
            let y = op(&mut g, xi);
            let w_full = batch(b, WIDTH, 99).map(|v| v.sin());
            let w = g.input(row_alone(&w_full, i));
            let yw = g.mul(y, w);
            let loss = g.sum(yw);
            g.backward(loss);
            let r = i * WIDTH..(i + 1) * WIDTH;
            assert_eq!(bits(&g.tensor(y).to_vec()), bits(&val[r.clone()]), "{name} forward: batch {b}, row {i}");
            assert_eq!(
                bits(&g.grad(xi).unwrap().to_vec()),
                bits(&grad[r]),
                "{name} backward: batch {b}, row {i}"
            );
        }
    }
}

#[test]
fn ad_softmax_is_batch_invariant() {
    check_ad_rowwise("GradGraph::softmax", |g, a| g.softmax(a));
}

#[test]
fn ad_layer_norm_is_batch_invariant() {
    check_ad_rowwise("GradGraph::layer_norm", |g, a| g.layer_norm(a));
}

#[test]
fn ad_softmax_matches_runtime_softmax_bitwise() {
    // One formula, two layers: the AD forward and Tensor::softmax agree.
    for &b in BATCHES {
        let x = batch(b, WIDTH, 5);
        let mut g = GradGraph::new();
        let xi = g.input(x.clone());
        let y = g.softmax(xi);
        assert_eq!(bits(&g.tensor(y).to_vec()), bits(&x.softmax().unwrap().to_vec()), "batch {b}");
    }
}

#[test]
fn ad_cross_entropy_gradient_is_batch_invariant() {
    for &b in BATCHES {
        let logits = batch(b, WIDTH, 0xCE + b as u64);
        // One-hot targets, class (3·row) mod WIDTH.
        let mut t = vec![0.0; b * WIDTH];
        for r in 0..b {
            t[r * WIDTH + (3 * r) % WIDTH] = 1.0;
        }
        let targets = Tensor::from_vec(t, &[b, WIDTH]).unwrap();

        let mut g = GradGraph::new();
        let li = g.parameter(logits.clone());
        let ti = g.input(targets.clone());
        let loss = g.cross_entropy(li, ti);
        g.backward(loss);
        let grad = g.grad(li).unwrap().to_vec();

        let mut per_row_loss = 0.0;
        for i in 0..b {
            let mut g1 = GradGraph::new();
            let l1 = g1.parameter(row_alone(&logits, i));
            let t1 = g1.input(row_alone(&targets, i));
            let loss1 = g1.cross_entropy(l1, t1);
            g1.backward(loss1);
            per_row_loss += g1.tensor(loss1).to_vec()[0];
            assert_eq!(
                bits(&g1.grad(l1).unwrap().to_vec()),
                bits(&grad[i * WIDTH..(i + 1) * WIDTH]),
                "cross_entropy grad: batch {b}, row {i}"
            );
        }
        // The batch loss is the sum of row losses (up to summation order).
        let batch_loss = g.tensor(loss).to_vec()[0];
        assert!(
            (batch_loss - per_row_loss).abs() <= 1e-12 * per_row_loss.abs().max(1.0),
            "batch loss {batch_loss} vs sum of row losses {per_row_loss}"
        );
    }
}

#[test]
fn ad_ops_on_one_row_are_unchanged_from_the_whole_tensor_rule() {
    // For a 1-D input the row is the whole tensor, so the per-row rule must
    // reproduce the old whole-tensor numbers exactly. Pinned values were
    // computed with the pre-step-4 kernels (`eaf6af9`).
    let x = Tensor::from_vec(vec![0.0, 1.0], &[2]).unwrap();
    let mut g = GradGraph::new();
    let xi = g.input(x);
    let y = g.softmax(xi);
    assert_eq!(g.tensor(y).to_vec(), vec![0.2689414213699951, 0.7310585786300049]);
    let x = Tensor::from_vec(vec![1.0, 2.0, 3.0], &[3]).unwrap();
    let mut g = GradGraph::new();
    let xi = g.input(x);
    let y = g.layer_norm(xi);
    assert_eq!(g.tensor(y).to_vec(), vec![-1.2247356859083902, 0.0, 1.2247356859083902]);
}

// ── Autodiff gather on any axis ───────────────────────────────────────

#[test]
fn ad_gather_axis_1_selects_columns_and_scatters_back() {
    let x = Tensor::from_vec((0..12).map(|v| v as f64).collect(), &[3, 4]).unwrap();
    let mut g = GradGraph::new();
    let xi = g.parameter(x);
    let y = g.gather(xi, &[3, 0, 3], 1);
    assert_eq!(g.tensor(y).shape(), &[3, 3]);
    assert_eq!(g.tensor(y).to_vec(), vec![3.0, 0.0, 3.0, 7.0, 4.0, 7.0, 11.0, 8.0, 11.0]);
    let loss = g.sum(y);
    g.backward(loss);
    // Column 3 was taken twice, column 0 once, columns 1 and 2 never.
    assert_eq!(
        g.grad(xi).unwrap().to_vec(),
        vec![1.0, 0.0, 0.0, 2.0, 1.0, 0.0, 0.0, 2.0, 1.0, 0.0, 0.0, 2.0]
    );
}

#[test]
fn ad_gather_axis_1_of_3d_matches_manual_selection() {
    let x = Tensor::from_vec((0..24).map(|v| v as f64).collect(), &[2, 3, 4]).unwrap();
    let mut g = GradGraph::new();
    let xi = g.input(x.clone());
    let y = g.gather(xi, &[2, 0], 1);
    assert_eq!(g.tensor(y).shape(), &[2, 2, 4]);
    let d = x.to_vec();
    let mut want = Vec::new();
    for o in 0..2 {
        for &i in &[2usize, 0] {
            want.extend_from_slice(&d[(o * 3 + i) * 4..(o * 3 + i + 1) * 4]);
        }
    }
    assert_eq!(g.tensor(y).to_vec(), want);
}

// ── Views (H-12, Scholium patch 0003) ─────────────────────────────────

#[test]
fn reductions_on_a_transposed_view_read_the_view() {
    let t = Tensor::from_vec(vec![1.0, 2.0, 3.0, 4.0], &[2, 2]).unwrap().transpose();
    // [[1,3],[2,4]]: column sums 3 and 7 (was [4, 6]).
    assert_eq!(t.sum_axis(0).unwrap().to_vec(), vec![3.0, 7.0]);
    let q = Tensor::from_vec(vec![3.0, 1.0, 2.0, 4.0], &[2, 2]).unwrap().transpose();
    // [[3,2],[1,4]] sorted along axis 1 (was [1,3,2,4]).
    assert_eq!(q.sort_axis(1, false).unwrap().to_vec(), vec![2.0, 3.0, 1.0, 4.0]);
}

#[test]
fn reductions_on_a_row_slice_do_not_panic() {
    let big = Tensor::from_vec((0..6).map(|v| v as f64).collect(), &[3, 2]).unwrap();
    let s = big.slice(&[(1, 2), (0, 2)]).unwrap();
    assert_eq!(s.sum_axis(1).unwrap().to_vec(), vec![5.0]);
    assert_eq!(s.sum(), 5.0);
}

// ── Index validation (decision D4) ────────────────────────────────────

#[test]
fn gather_scatter_index_select_reject_non_integer_indices() {
    let x = Tensor::from_vec(vec![10.0, 20.0, 30.0], &[3]).unwrap();
    for bad in [-1.0, f64::NAN, 1.5, f64::INFINITY, 3.0] {
        let idx = Tensor::from_vec(vec![bad], &[1]).unwrap();
        assert!(x.gather(0, &idx).is_err(), "gather accepted index {bad}");
        assert!(x.index_select(0, &idx).is_err(), "index_select accepted index {bad}");
        let src = Tensor::from_vec(vec![1.0], &[1]).unwrap();
        assert!(x.scatter(0, &idx, &src).is_err(), "scatter accepted index {bad}");
    }
    // Valid integer-valued indices (including -0.0) still work.
    let idx = Tensor::from_vec(vec![2.0, -0.0], &[2]).unwrap();
    assert_eq!(x.gather(0, &idx).unwrap().to_vec(), vec![30.0, 10.0]);
}

#[test]
fn gather_2d_rejects_index_tensor_wider_than_input() {
    let x = Tensor::from_vec(vec![1.0, 2.0, 3.0, 4.0], &[2, 2]).unwrap();
    // dim 0 with 3 index columns on a 2-column input used to read past the row.
    let idx = Tensor::from_vec(vec![0.0, 1.0, 0.0], &[1, 3]).unwrap();
    assert!(x.gather(0, &idx).is_err());
    assert!(x.gather(2, &Tensor::from_vec(vec![0.0], &[1, 1]).unwrap()).is_err(), "dim 2 on 2-D");
    let src = Tensor::from_vec(vec![9.0], &[1]).unwrap();
    let idx11 = Tensor::from_vec(vec![0.0], &[1, 1]).unwrap();
    assert!(x.scatter(0, &idx11, &src).is_err(), "src shape must equal index shape");
}
