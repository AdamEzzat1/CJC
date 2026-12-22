//! Scholium job 0002: exact second derivatives by forward-over-reverse
//! (journal 0048).
//!
//! `hvp`, `hessian`, `hessian_diag` and `double_backward` used central
//! differences with a step of 1e-5: relative error 3.5e-11 on Scholium's
//! check, and a result that changed with the step. They now run the backward
//! pass on dual numbers. References: closed forms, rounded from mpmath at 50
//! digits.

use cjc_ad::pinn::Activation;
use cjc_ad::GradGraph;
use cjc_runtime::Tensor;

fn t(data: &[f64], shape: &[usize]) -> Tensor {
    Tensor::from_vec_unchecked(data.to_vec(), shape)
}

fn rel(got: f64, want: f64) -> f64 {
    (got - want).abs() / want.abs().max(f64::MIN_POSITIVE)
}

/// Scholium's `second_order_exact:*`: f(x) = Σ sin(x)·x, H = diag(2cos x - x sin x).
fn scholium_graph() -> (GradGraph, usize, usize) {
    let mut g = GradGraph::new();
    let x = g.parameter(t(&[0.3, -1.2, 2.5, 4.0], &[4]));
    let s = g.sin(x);
    let p = g.mul(s, x);
    let loss = g.sum(p);
    (g, loss, x)
}

const SCHOLIUM_DIAG: [f64; 4] = [1.8220169162528101, -0.39373139420732434, -3.0984675913537587, 1.7199227395044892];

#[test]
fn scholium_second_order_exact_within_1e_13() {
    let (g, loss, x) = scholium_graph();
    let h = g.hessian(loss, x).unwrap().to_vec();
    let d = g.hessian_diag(loss, x).unwrap().to_vec();
    let db = g.double_backward(loss, x).unwrap().to_vec();
    for i in 0..4 {
        for j in 0..4 {
            let got = h[i * 4 + j];
            if i == j {
                assert!(rel(got, SCHOLIUM_DIAG[i]) <= 1e-13, "H[{i}][{i}] = {got:e}");
            } else {
                assert_eq!(got, 0.0, "H[{i}][{j}]");
            }
        }
        assert!(rel(d[i], SCHOLIUM_DIAG[i]) <= 1e-13, "hessian_diag[{i}] = {:e}", d[i]);
        assert_eq!(d[i].to_bits(), db[i].to_bits(), "double_backward is hessian_diag");
    }
}

/// `-Σ t log softmax(z)` with `Σ t = 1` has Hessian `diag(p) - p pᵀ`.
#[test]
fn cross_entropy_hessian_is_diag_p_minus_p_p() {
    let mut g = GradGraph::new();
    let z = g.parameter(t(&[0.5, -1.0, 2.0], &[3]));
    let tg = g.input(t(&[0.2, 0.5, 0.3], &[3]));
    let loss = g.cross_entropy(z, tg);
    let h = g.hessian(loss, z).unwrap().to_vec();
    let want = [
        0.14456367056342886, -0.006856058306224721, -0.13770761225720413,
        -0.006856058306224721, 0.03758277988283256, -0.030726721576607836,
        -0.13770761225720413, -0.030726721576607836, 0.16843433383381196,
    ];
    for k in 0..9 {
        assert!((h[k] - want[k]).abs() <= 4e-16, "H[{}][{}] = {:e}, want {:e}", k / 3, k % 3, h[k], want[k]);
    }
}

/// Graphs that touch every kind of op the second-order pass carries: a
/// name, and a builder giving the graph, its loss and the parameter.
type Build = fn(usize) -> (GradGraph, usize, usize);

fn graphs() -> Vec<(&'static str, Build, usize)> {
    vec![
        ("mlp, w", mlp, 0),
        ("mlp, w2", mlp, 1),
        ("rowwise", rowwise, 0),
        ("elementwise", elementwise, 0),
        ("structure", structure, 0),
        ("mlp_layer_matmul, w1", fused, 0),
        ("mlp_layer_matmul, b1", fused, 1),
    ]
}

/// Fused layer, bias broadcast, matmul, tanh, mean.
fn mlp(which: usize) -> (GradGraph, usize, usize) {
    let mut g = GradGraph::new();
    let x = g.input(t(&[0.5, -1.0, 0.25, 2.0, -0.75, 1.5], &[2, 3]));
    let w = g.parameter(t(&[0.1, -0.2, 0.3, 0.4, -0.5, 0.6, -0.7, 0.8, 0.9, 1.0, -1.1, 1.2], &[4, 3]));
    let b = g.parameter(t(&[0.05, -0.1, 0.15, -0.2], &[4]));
    let h = g.mlp_layer(x, w, b, Activation::Tanh);
    let w2 = g.parameter(t(&[0.3, -0.6, 0.9, -1.2], &[4, 1]));
    let o = g.matmul(h, w2);
    let sq = g.mul(o, o);
    let loss = g.mean(sq);
    (g, loss, [w, w2][which])
}

/// Softmax, layer_norm, batch_norm, cross_entropy.
fn rowwise(_: usize) -> (GradGraph, usize, usize) {
    let mut g = GradGraph::new();
    let z = g.parameter(t(&[0.3, -0.2, 1.1, 0.7, -1.4, 0.05], &[2, 3]));
    let ln = g.layer_norm(z);
    let sm = g.softmax(ln);
    let bn = g.batch_norm(z);
    let s = g.add(sm, bn);
    let tg = g.input(t(&[0.0, 1.0, 0.0, 0.5, 0.25, 0.25], &[2, 3]));
    let loss = g.cross_entropy(s, tg);
    (g, loss, z)
}

/// Broadcasting div, pow, exp, ln, sqrt, sigmoid, mul, add.
fn elementwise(_: usize) -> (GradGraph, usize, usize) {
    let mut g = GradGraph::new();
    let a = g.parameter(t(&[0.8, 1.7, 0.4], &[3]));
    let m = g.input(t(&[1.0, 2.0, 3.0, -1.0, 0.5, 4.0], &[2, 3]));
    let q = g.div(m, a);
    let p = g.pow(a, 2.5);
    let e = g.exp(q);
    let l = g.ln(p);
    let r = g.sqrt(a);
    let sg = g.sigmoid(e);
    let u = g.mul(sg, l);
    let v = g.add(u, r);
    let loss = g.sum(v);
    (g, loss, a)
}

/// Transpose, reshape, cat, gather, where, sin, cos, scalar_mul, sub, neg.
fn structure(_: usize) -> (GradGraph, usize, usize) {
    let mut g = GradGraph::new();
    let a = g.parameter(t(&[0.2, -0.4, 0.6, 0.8, -1.0, 1.2], &[2, 3]));
    let tr = g.transpose_op(a);
    let rs = g.reshape(tr, &[6]);
    let flat = g.reshape(a, &[6]);
    let c = g.cat(&[rs, flat], 0);
    let ga = g.gather(c, &[0, 3, 3, 11, 7], 0);
    let cond = g.input(t(&[1.0, 0.0, 1.0, 1.0, 0.0], &[5]));
    let sn = g.sin(ga);
    let cs = g.cos(ga);
    let wh = g.where_cond(cond, sn, cs);
    let sm = g.scalar_mul(wh, -1.5);
    let ng = g.neg(ga);
    let d = g.sub(sm, ng);
    let d2 = g.mul(d, ga);
    let loss = g.sum(d2);
    (g, loss, a)
}

/// The fused layer with a projection, GELU.
fn fused(which: usize) -> (GradGraph, usize, usize) {
    let mut g = GradGraph::new();
    let x = g.input(t(&[0.5, -1.0, 0.25, 2.0], &[2, 2]));
    let w1 = g.parameter(t(&[0.3, -0.7, 1.1, 0.2, -0.4, 0.9], &[3, 2]));
    let b1 = g.parameter(t(&[0.1, 0.0, -0.1], &[3]));
    let w2 = g.parameter(t(&[0.5, -0.5, 1.0, 0.25, -1.0, 0.75], &[3, 2]));
    let o = g.mlp_layer_matmul(x, w1, b1, Activation::Gelu, w2);
    let sq = g.mul(o, o);
    let loss = g.sum(sq);
    (g, loss, [w1, b1][which])
}

/// Deterministic directions.
fn direction(n: usize, k: u64) -> Tensor {
    let mut s = 0x9E37_79B9_7F4A_7C15u64.wrapping_mul(k + 1);
    let v: Vec<f64> = (0..n)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (s >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0
        })
        .collect();
    Tensor::from_vec_unchecked(v, &[n])
}

fn shaped(v: &Tensor, like: &Tensor) -> Tensor {
    Tensor::from_vec_unchecked(v.to_vec(), like.shape())
}

#[test]
fn hessian_vector_products_are_symmetric() {
    // ⟨u, Hv⟩ = ⟨Hu, v⟩ in exact arithmetic; here to rounding.
    for (name, build, which) in graphs() {
        let (g, loss, p) = build(which);
        let shape_of = g.tensor(p);
        let n = shape_of.to_vec().len();
        for k in 0..3 {
            let u = shaped(&direction(n, 2 * k), &shape_of);
            let v = shaped(&direction(n, 2 * k + 1), &shape_of);
            let (hu, hv) = (g.hvp(loss, p, &u).unwrap().to_vec(), g.hvp(loss, p, &v).unwrap().to_vec());
            let (u, v) = (u.to_vec(), v.to_vec());
            let uhv: f64 = u.iter().zip(&hv).map(|(a, b)| a * b).sum();
            let huv: f64 = hu.iter().zip(&v).map(|(a, b)| a * b).sum();
            let scale: f64 = u.iter().zip(&hv).map(|(a, b)| (a * b).abs()).sum::<f64>()
                + hu.iter().zip(&v).map(|(a, b)| (a * b).abs()).sum::<f64>();
            assert!((uhv - huv).abs() <= 1e-13 * scale, "{name}: <u,Hv> = {uhv:e}, <Hu,v> = {huv:e}");
        }
    }
}

#[test]
fn the_gradient_part_is_backward_to_the_bit() {
    for (name, build, which) in graphs() {
        let (g, loss, p) = build(which);
        let (mut g2, _, _) = build(which);
        g2.backward(loss);
        let want = g2.grad(p).unwrap().to_vec();
        let v = shaped(&direction(want.len(), 7), &g.tensor(p));
        let (grad, _) = g.gradient_and_hvp(loss, p, &v).unwrap();
        let got = grad.to_vec();
        for (i, (a, b)) in got.iter().zip(&want).enumerate() {
            assert_eq!(a.to_bits(), b.to_bits(), "{name}: element {i}: {a:e} against {b:e}");
        }
    }
}

#[test]
fn hvp_is_linear_to_the_bit_under_doubling() {
    // Every step is linear in the tangent, and doubling is exact.
    for (name, build, which) in graphs() {
        let (g, loss, p) = build(which);
        let like = g.tensor(p);
        let v = shaped(&direction(like.to_vec().len(), 3), &like);
        let hv = g.hvp(loss, p, &v).unwrap().to_vec();
        let h2v = g.hvp(loss, p, &v.scalar_mul(2.0)).unwrap().to_vec();
        for (i, (a, b)) in hv.iter().zip(&h2v).enumerate() {
            assert_eq!((2.0 * a).to_bits(), b.to_bits(), "{name}: element {i}");
        }
    }
}

#[test]
fn the_hessian_is_deterministic_and_leaves_the_graph_alone() {
    for (name, build, which) in graphs() {
        let (g, loss, p) = build(which);
        let before: Vec<Vec<u64>> = (0..g.len()).map(|i| g.tensor(i).to_vec().iter().map(|x| x.to_bits()).collect()).collect();
        let h1 = g.hessian(loss, p).unwrap().to_vec();
        let h2 = g.hessian(loss, p).unwrap().to_vec();
        assert!(h1.iter().zip(&h2).all(|(a, b)| a.to_bits() == b.to_bits()), "{name}");
        let after: Vec<Vec<u64>> = (0..g.len()).map(|i| g.tensor(i).to_vec().iter().map(|x| x.to_bits()).collect()).collect();
        assert_eq!(before, after, "{name}: a node's value changed");
        assert!(g.grad(p).unwrap().to_vec().iter().all(|&x| x == 0.0), "{name}: a gradient slot was written");
    }
}

#[test]
fn kinks_have_no_curvature() {
    // At and away from a kink the second derivative of relu, abs and clamp is
    // 0, as in JAX: the side the value takes is differentiated.
    let mut g = GradGraph::new();
    let x = g.parameter(t(&[-1.0, 0.0, -0.0, 0.5, 2.0], &[5]));
    let r = g.relu(x);
    let a = g.abs(x);
    let c = g.clamp(x, 0.0, 1.0);
    let s1 = g.add(r, a);
    let s2 = g.add(s1, c);
    let loss = g.sum(s2);
    let h = g.hessian(loss, x).unwrap().to_vec();
    assert!(h.iter().all(|&v| v == 0.0), "{h:?}");
}

#[test]
fn a_value_from_outside_the_graph_is_an_error() {
    let mut g = GradGraph::new();
    let p = g.parameter(t(&[2.0], &[1]));
    let sf = g.push_node(
        cjc_ad::GradOp::StructField { parent: p, field_index: 0, total_fields: 1 },
        t(&[2.0], &[1]),
        None,
    );
    let y = g.mul(sf, sf);
    let loss = g.sum(y);
    assert!(g.hvp(loss, p, &t(&[1.0], &[1])).is_err());
    assert!(g.hvp(loss, p, &t(&[1.0, 2.0], &[2])).is_err(), "a direction of the wrong shape");
}
