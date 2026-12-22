//! Differentiable `einsum` in `cjc-ad` (ADR-0056, phase C3).
//!
//! Oracles never come from the code under test:
//! * finite differences of an independent naive einsum in this file (every
//!   label assignment at once, exact `BinnedAccumulatorF64` sums);
//! * closed-form gradients `G·Bᵀ`, `Aᵀ·G` for the matmul case;
//! * the `attention` builtin (`Tensor::scaled_dot_product_attention`) for
//!   the `.cjcl` attention example.

use cjc_ad::GradGraph;
use cjc_runtime::accumulator::BinnedAccumulatorF64;
use cjc_runtime::tensor::Tensor;
use std::collections::BTreeMap;

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

/// Deterministic values in [-1, 1], distinct per `k`.
fn gen(k: u64, n: usize) -> Vec<f64> {
    (0..n as u64)
        .map(|i| {
            let v = (i.wrapping_mul(2654435761) + k * 40503 + 12345) % 2001;
            (v as i64 - 1000) as f64 / 997.0
        })
        .collect()
}

fn numel(s: &[usize]) -> usize {
    s.iter().product()
}

fn strides(sh: &[usize]) -> Vec<usize> {
    let mut st = vec![1usize; sh.len()];
    for d in (0..sh.len().saturating_sub(1)).rev() {
        st[d] = st[d + 1] * sh[d + 1];
    }
    st
}

/// `L = Σ_assignments W[out] · Π_k X_k[s_k]` — i.e. `sum(W ⊙ einsum(...))` —
/// with every label assignment enumerated at once and one exact sum. With
/// `abs`, every factor is replaced by its absolute value (the scale used to
/// bound rounding error).
fn naive_loss(notation: &str, xs: &[&[f64]], shapes: &[Vec<usize>], w: &[f64], abs: bool) -> f64 {
    let (lhs, out) = notation.split_once("->").unwrap();
    let specs: Vec<Vec<char>> = lhs.split(',').map(|s| s.chars().collect()).collect();
    let out: Vec<char> = out.chars().collect();
    let mut size = BTreeMap::new();
    for (s, sh) in specs.iter().zip(shapes) {
        for (c, &n) in s.iter().zip(sh) {
            size.insert(*c, n);
        }
    }
    let labels: Vec<char> = size.keys().copied().collect();
    let total: usize = labels.iter().map(|c| size[c]).product();
    let st: Vec<Vec<usize>> = shapes.iter().map(|s| strides(s)).collect();
    let out_shape: Vec<usize> = out.iter().map(|c| size[c]).collect();
    let out_st = strides(&out_shape);
    let f = |x: f64| if abs { x.abs() } else { x };
    let mut acc = BinnedAccumulatorF64::new();
    let mut val: BTreeMap<char, usize> = BTreeMap::new();
    for a in 0..total {
        let mut r = a;
        for c in labels.iter().rev() {
            val.insert(*c, r % size[c]);
            r /= size[c];
        }
        let o: usize = out.iter().enumerate().map(|(d, c)| val[c] * out_st[d]).sum();
        let mut p = f(w[o]);
        for (k, sp) in specs.iter().enumerate() {
            let off: usize = sp.iter().enumerate().map(|(d, c)| val[c] * st[k][d]).sum();
            p *= f(xs[k][off]);
        }
        acc.add(p);
    }
    acc.finalize()
}

/// One gradient case: notation, operand shapes, and which parameter feeds
/// each operand (a parameter may feed several operands).
struct Case {
    notation: &'static str,
    shapes: Vec<Vec<usize>>,
    map: Vec<usize>,
}

fn case(notation: &'static str, shapes: &[&[usize]]) -> Case {
    Case {
        notation,
        shapes: shapes.iter().map(|s| s.to_vec()).collect(),
        map: (0..shapes.len()).collect(),
    }
}

fn case_shared(notation: &'static str, shapes: &[&[usize]], map: &[usize]) -> Case {
    Case {
        notation,
        shapes: shapes.iter().map(|s| s.to_vec()).collect(),
        map: map.to_vec(),
    }
}

impl Case {
    fn n_params(&self) -> usize {
        self.map.iter().max().unwrap() + 1
    }
    fn param_shape(&self, p: usize) -> Vec<usize> {
        self.shapes[self.map.iter().position(|&m| m == p).unwrap()].clone()
    }
    fn params(&self) -> Vec<Vec<f64>> {
        (0..self.n_params())
            .map(|p| gen(p as u64 + 1, numel(&self.param_shape(p))))
            .collect()
    }
    fn out_numel(&self) -> usize {
        let (lhs, out) = self.notation.split_once("->").unwrap();
        let mut size = BTreeMap::new();
        for (s, sh) in lhs.split(',').zip(&self.shapes) {
            for (c, &n) in s.chars().zip(sh) {
                size.insert(c, n);
            }
        }
        out.chars().map(|c| size[&c]).product()
    }
    fn weights(&self) -> Vec<f64> {
        gen(99, self.out_numel())
    }
    fn loss(&self, params: &[Vec<f64>], abs: bool) -> f64 {
        let xs: Vec<&[f64]> = self.map.iter().map(|&p| params[p].as_slice()).collect();
        naive_loss(self.notation, &xs, &self.shapes, &self.weights(), abs)
    }

    /// Gradients of `sum(W ⊙ einsum(...))` from the graph, per parameter.
    fn graph_grads(&self, params: &[Vec<f64>]) -> Vec<Vec<f64>> {
        let mut g = GradGraph::new();
        let pids: Vec<usize> = (0..self.n_params())
            .map(|p| {
                g.parameter(Tensor::from_vec(params[p].clone(), &self.param_shape(p)).unwrap())
            })
            .collect();
        let ins: Vec<usize> = self.map.iter().map(|&p| pids[p]).collect();
        let o = g.einsum(self.notation, &ins);
        let oshape = g.tensor(o).shape().to_vec();
        let w = g.input(Tensor::from_vec(self.weights(), &oshape).unwrap());
        let m = g.mul(o, w);
        let loss = g.sum(m);
        g.backward(loss);
        pids.iter().map(|&p| g.grad(p).unwrap().to_vec()).collect()
    }
}

/// Check every gradient element against a central difference.
///
/// The loss is a polynomial of degree ≤ 2 in any single element (an
/// operand is used at most twice), so the central difference has no
/// truncation error: only rounding remains. Each loss evaluation is one
/// exact sum of products of at most `n+1` rounded factors, so its error is
/// ≤ (n+1)·ε·L_abs, where L_abs is the loss on absolute values. The
/// difference quotient divides two such errors by 2h, and perturbing
/// x ± h rounds once more; the graph's own gradient adds a few ε·L_abs.
/// The bound below covers all of these with a factor 4.
fn check_fd(c: &Case) {
    let params = c.params();
    let got = c.graph_grads(&params);
    let h = 1.0 / 1024.0;
    let l_abs = c.loss(&params, true);
    let nf = c.shapes.len() as f64 + 2.0;
    let tol = 4.0 * nf * f64::EPSILON * (l_abs / h + l_abs);
    for p in 0..c.n_params() {
        assert_eq!(got[p].len(), params[p].len(), "{}: grad len", c.notation);
        for i in 0..params[p].len() {
            let mut plus = params.to_vec();
            plus[p][i] += h;
            let mut minus = params.to_vec();
            minus[p][i] -= h;
            let fd = (c.loss(&plus, false) - c.loss(&minus, false)) / (2.0 * h);
            let err = (got[p][i] - fd).abs();
            assert!(
                err <= tol,
                "{} param {p} elem {i}: graph {} vs fd {fd} (err {err:e}, tol {tol:e})",
                c.notation,
                got[p][i]
            );
        }
    }
    // Keep the bound honest: it must not be vacuous for this case.
    assert!(tol < 1e-9, "{}: tolerance {tol:e} too loose", c.notation);
}

fn bits(v: &[f64]) -> Vec<u64> {
    v.iter().map(|x| x.to_bits()).collect()
}

// ---------------------------------------------------------------------------
// Gradients vs central finite differences
// ---------------------------------------------------------------------------

#[test]
fn fd_matmul() {
    check_fd(&case("ij,jk->ik", &[&[3, 4], &[4, 2]]));
}

#[test]
fn fd_batched_matmul() {
    check_fd(&case("bij,bjk->bik", &[&[2, 3, 4], &[2, 4, 3]]));
}

#[test]
fn fd_attention_shaped() {
    check_fd(&case("bqd,bkd->bqk", &[&[2, 3, 4], &[2, 5, 4]]));
    check_fd(&case("bqk,bkd->bqd", &[&[2, 3, 5], &[2, 5, 4]]));
    check_fd(&case("bhqd,bhkd->bhqk", &[&[1, 2, 3, 2], &[1, 2, 4, 2]]));
}

#[test]
fn fd_bilinear() {
    check_fd(&case("bi,ij,bj->b", &[&[3, 4], &[4, 5], &[3, 5]]));
}

#[test]
fn fd_trace() {
    check_fd(&case("ii->", &[&[4, 4]]));
}

#[test]
fn fd_diagonal() {
    check_fd(&case("ii->i", &[&[4, 4]]));
    // Repeated label that also reaches another operand.
    check_fd(&case("iij,jk->ik", &[&[3, 3, 4], &[4, 2]]));
    // Repeated label summed on one side only.
    check_fd(&case("iij->j", &[&[3, 3, 4]]));
}

#[test]
fn fd_one_sided_sums() {
    check_fd(&case("ij->i", &[&[3, 4]]));
    check_fd(&case("ij->j", &[&[3, 4]]));
    check_fd(&case("ij->", &[&[3, 4]]));
    check_fd(&case("ij,jk->k", &[&[3, 4], &[4, 2]]));
    check_fd(&case("ij,kl->ik", &[&[2, 3], &[4, 5]]));
}

#[test]
fn fd_outer_and_transpose() {
    check_fd(&case("i,j->ij", &[&[3], &[4]]));
    check_fd(&case("ij->ji", &[&[3, 4]]));
}

#[test]
fn fd_scalar_output_two_operands() {
    check_fd(&case("ij,ij->", &[&[3, 4], &[3, 4]]));
}

#[test]
fn fd_three_and_four_operand_chains() {
    check_fd(&case("ij,jk,kl->il", &[&[2, 3], &[3, 4], &[4, 2]]));
    check_fd(&case("ij,jk,kl,lm->im", &[&[2, 3], &[3, 2], &[2, 4], &[4, 3]]));
    check_fd(&case("abc,cd,bd->a", &[&[2, 3, 4], &[4, 5], &[3, 5]]));
}

#[test]
fn fd_node_used_twice() {
    // Same node in both slots of A·A: the two gradients accumulate.
    check_fd(&case_shared("ij,jk->ik", &[&[3, 3], &[3, 3]], &[0, 0]));
    // Sum of squares.
    check_fd(&case_shared("ij,ij->", &[&[3, 4], &[3, 4]], &[0, 0]));
    // A·B·A with A reused around B.
    check_fd(&case_shared("ij,jk,kl->il", &[&[3, 3], &[3, 3], &[3, 3]], &[0, 1, 0]));
}

// ---------------------------------------------------------------------------
// Matmul: closed form and agreement with the MatMul op
// ---------------------------------------------------------------------------

/// `(Σ_k x_k·y_k)` accumulated exactly and rounded once.
fn exact_dot(x: impl Iterator<Item = f64>, y: impl Iterator<Item = f64>) -> f64 {
    let mut acc = BinnedAccumulatorF64::new();
    for (a, b) in x.zip(y) {
        acc.add(a * b);
    }
    acc.finalize()
}

#[test]
fn matmul_gradients_match_closed_form_and_matmul_op() {
    let (m, k, n) = (5, 7, 4);
    let a = gen(1, m * k);
    let b = gen(2, k * n);
    let gs = gen(3, m * n);
    let seed = Tensor::from_vec(gs.clone(), &[m, n]).unwrap();

    let run = |use_einsum: bool| {
        let mut g = GradGraph::new();
        let pa = g.parameter(Tensor::from_vec(a.clone(), &[m, k]).unwrap());
        let pb = g.parameter(Tensor::from_vec(b.clone(), &[k, n]).unwrap());
        let o = if use_einsum { g.einsum("ij,jk->ik", &[pa, pb]) } else { g.matmul(pa, pb) };
        g.zero_grad();
        g.backward_with_seed(o, &seed);
        (g.tensor(o).to_vec(), g.grad(pa).unwrap().to_vec(), g.grad(pb).unwrap().to_vec())
    };
    let (oe, ga, gb) = run(true);
    let (om, ma, mb) = run(false);

    // Closed form: dA = G·Bᵀ, dB = Aᵀ·G, each an exact dot rounded once.
    let want_a: Vec<f64> = (0..m * k)
        .map(|e| {
            let (i, p) = (e / k, e % k);
            exact_dot((0..n).map(|j| gs[i * n + j]), (0..n).map(|j| b[p * n + j]))
        })
        .collect();
    let want_b: Vec<f64> = (0..k * n)
        .map(|e| {
            let (p, j) = (e / n, e % n);
            exact_dot((0..m).map(|i| a[i * k + p]), (0..m).map(|i| gs[i * n + j]))
        })
        .collect();
    // Two-operand einsum steps are one exact sum rounded once, so the
    // gradients are the correctly rounded closed form: bit-identical.
    assert_eq!(bits(&ga), bits(&want_a), "dA vs G·Bᵀ");
    assert_eq!(bits(&gb), bits(&want_b), "dB vs Aᵀ·G");

    // The MatMul op rounds its own way; agree to rounding: each element is
    // a sum of n (or m) rounded products, so |diff| ≤ 2·n·ε·Σ|terms|.
    let close = |x: &[f64], y: &[f64], scale: &[f64], terms: usize| {
        for i in 0..x.len() {
            let tol = 2.0 * terms as f64 * f64::EPSILON * scale[i];
            assert!((x[i] - y[i]).abs() <= tol, "elem {i}: {} vs {} (tol {tol:e})", x[i], y[i]);
        }
    };
    let abs_a: Vec<f64> = (0..m * k)
        .map(|e| {
            let (i, p) = (e / k, e % k);
            (0..n).map(|j| (gs[i * n + j] * b[p * n + j]).abs()).sum()
        })
        .collect();
    let abs_b: Vec<f64> = (0..k * n)
        .map(|e| {
            let (p, j) = (e / n, e % n);
            (0..m).map(|i| (a[i * k + p] * gs[i * n + j]).abs()).sum()
        })
        .collect();
    let abs_o: Vec<f64> = (0..m * n)
        .map(|e| {
            let (i, j) = (e / n, e % n);
            (0..k).map(|p| (a[i * k + p] * b[p * n + j]).abs()).sum()
        })
        .collect();
    close(&oe, &om, &abs_o, k);
    close(&ga, &ma, &abs_a, n);
    close(&gb, &mb, &abs_b, m);
}

// ---------------------------------------------------------------------------
// Determinism and graph machinery
// ---------------------------------------------------------------------------

#[test]
fn same_graph_twice_is_bit_identical() {
    let c = case("bi,ij,jk,bk->b", &[&[3, 4], &[4, 5], &[5, 2], &[3, 2]]);
    let params = c.params();
    let g1 = c.graph_grads(&params);
    let g2 = c.graph_grads(&params);
    for p in 0..g1.len() {
        assert_eq!(bits(&g1[p]), bits(&g2[p]), "param {p}");
    }
    // Also across threads (fresh thread-local caches).
    let params2 = params.clone();
    let g3 = std::thread::spawn(move || {
        case("bi,ij,jk,bk->b", &[&[3, 4], &[4, 5], &[5, 2], &[3, 2]]).graph_grads(&params2)
    })
    .join()
    .unwrap();
    for p in 0..g1.len() {
        assert_eq!(bits(&g1[p]), bits(&g3[p]), "param {p} (thread)");
    }
}

#[test]
fn reforward_and_hessian_diag_see_einsum() {
    // loss = sum(einsum("i,i->i", p, p)) = Σ p_i², Hessian diag = 2.
    let mut g = GradGraph::new();
    let p = g.parameter(Tensor::from_vec(vec![0.5, -1.25, 2.0], &[3]).unwrap());
    let sq = g.einsum("i,i->i", &[p, p]);
    let loss = g.sum(sq);
    g.backward(loss);
    assert_eq!(g.grad(p).unwrap().to_vec(), vec![1.0, -2.5, 4.0]);
    let hd = g.hessian_diag(loss, p).unwrap().to_vec();
    for v in hd {
        // Exact: the loss is quadratic and every value is a dyadic rational.
        assert_eq!(v, 2.0);
    }
    // reforward recomputes the einsum node after a parameter change.
    g.set_tensor(p, Tensor::from_vec(vec![1.0, 2.0, 3.0], &[3]).unwrap());
    g.reforward(p + 1, loss).unwrap();
    assert_eq!(g.tensor(sq).to_vec(), vec![1.0, 4.0, 9.0]);
    assert_eq!(g.value(loss), 14.0);
}

#[test]
fn hvp_through_einsum_matches_closed_form() {
    // f(W) = Σ einsum("ij,jk,lk->il", X, W, W), X constant: W fills two
    // operand slots, so the forward-over-reverse tangent sums two non-zero
    // terms and skips X's zero one. With c_j = Σ_i X_ij, s_k(W) = Σ_l W_lk,
    // u_k(W) = Σ_j c_j W_jk: f = Σ_k u_k s_k, so
    //   ∇f[a,b] = c_a s_b(W) + u_b(W),  (H·V)[a,b] = c_a s_b(V) + u_b(V).
    // Integer inputs: every value is exact, so the bits must match.
    let x = [1.0, -2.0, 3.0, 0.0, 4.0, -1.0]; // 2 x 3
    let w = [2.0, -1.0, 0.0, 3.0, 1.0, 1.0]; // 3 x 2
    let v = [1.0, 0.0, -2.0, 1.0, 3.0, -1.0]; // 3 x 2
    let c: Vec<f64> = (0..3).map(|j| x[j] + x[3 + j]).collect();
    let s = |m: &[f64; 6], k: usize| m[k] + m[2 + k] + m[4 + k];
    let u = |m: &[f64; 6], k: usize| c[0] * m[k] + c[1] * m[2 + k] + c[2] * m[4 + k];
    let want_grad: Vec<f64> = (0..6).map(|i| c[i / 2] * s(&w, i % 2) + u(&w, i % 2)).collect();
    let want_hvp: Vec<f64> = (0..6).map(|i| c[i / 2] * s(&v, i % 2) + u(&v, i % 2)).collect();

    let mut g = GradGraph::new();
    let xi = g.input(Tensor::from_vec(x.to_vec(), &[2, 3]).unwrap());
    let wi = g.parameter(Tensor::from_vec(w.to_vec(), &[3, 2]).unwrap());
    let e = g.einsum("ij,jk,lk->il", &[xi, wi, wi]);
    let loss = g.sum(e);
    g.backward(loss);
    assert_eq!(bits(&g.grad(wi).unwrap().to_vec()), bits(&want_grad));
    let hv = g.hvp(loss, wi, &Tensor::from_vec(v.to_vec(), &[3, 2]).unwrap()).unwrap();
    assert_eq!(bits(&hv.to_vec()), bits(&want_hvp));
}

#[test]
fn hvp_sums_every_tangent_term_of_an_einsum() {
    // e = einsum("i,i->", w, w) = |w|^2, loss = e * e = |w|^4. The loss is
    // non-linear in e, so e's forward tangent 2 w.v matters, and the
    // backward einsum sees two non-zero tangents (upstream 2e and w):
    //   grad = 4|w|^2 w,  H.v = 4|w|^2 v + 8 (w.v) w.  Exact on integers.
    let w = [1.0, -2.0, 3.0];
    let v = [2.0, 1.0, -1.0];
    let n2: f64 = w.iter().map(|x| x * x).sum();
    let wv: f64 = w.iter().zip(&v).map(|(a, b)| a * b).sum();
    let want_grad: Vec<f64> = w.iter().map(|x| 4.0 * n2 * x).collect();
    let want_hvp: Vec<f64> = (0..3).map(|i| 4.0 * n2 * v[i] + 8.0 * wv * w[i]).collect();

    let mut g = GradGraph::new();
    let wi = g.parameter(Tensor::from_vec(w.to_vec(), &[3]).unwrap());
    let e = g.einsum("i,i->", &[wi, wi]);
    let sq = g.mul(e, e);
    let loss = g.sum(sq);
    g.backward(loss);
    assert_eq!(bits(&g.grad(wi).unwrap().to_vec()), bits(&want_grad));
    let hv = g.hvp(loss, wi, &Tensor::from_vec(v.to_vec(), &[3]).unwrap()).unwrap();
    assert_eq!(bits(&hv.to_vec()), bits(&want_hvp));
}

#[test]
fn jacobian_through_einsum() {
    // y = A·x; Jacobian wrt x is A.
    let a = gen(5, 12);
    let mut g = GradGraph::new();
    let pa = g.input(Tensor::from_vec(a.clone(), &[3, 4]).unwrap());
    let x = g.parameter(Tensor::from_vec(gen(6, 4), &[4]).unwrap());
    let y = g.einsum("ij,j->i", &[pa, x]);
    let jac = g.jacobian(y, x);
    assert_eq!(jac.shape(), &[3, 4]);
    assert_eq!(bits(&jac.to_vec()), bits(&a));
}

#[test]
fn invalid_einsum_is_rejected_when_built() {
    let mut g = GradGraph::new();
    let a = g.parameter(Tensor::from_vec(gen(1, 6), &[2, 3]).unwrap());
    let b = g.parameter(Tensor::from_vec(gen(2, 6), &[2, 3]).unwrap());
    let n = g.len();
    assert!(g.try_einsum("ij,jk->ik", &[a, b]).is_err(), "size mismatch");
    assert!(g.try_einsum("ij->ik", &[a]).is_err(), "unknown output label");
    assert!(g.try_einsum("ij,jk->ik", &[a]).is_err(), "operand count");
    assert!(g.try_einsum("ijk->i", &[a]).is_err(), "rank mismatch");
    assert!(g.try_einsum("ij", &[a]).is_err(), "no arrow");
    assert!(g.try_einsum("ij->i", &[a, 99]).is_err(), "bad node index");
    assert_eq!(g.len(), n, "graph unchanged after errors");
}

// ---------------------------------------------------------------------------
// .cjcl: both executors
// ---------------------------------------------------------------------------

fn run_eval(src: &str) -> Vec<String> {
    let (program, diag) = cjc_parser::parse_source(src);
    assert!(!diag.has_errors(), "parse errors: {:?}", diag.diagnostics);
    let mut interp = cjc_eval::Interpreter::new(42);
    interp
        .exec(&program)
        .unwrap_or_else(|e| panic!("eval failed: {e:?}\nsource:\n{src}"));
    interp.output
}

fn run_mir(src: &str) -> Vec<String> {
    let (program, _diag) = cjc_parser::parse_source(src);
    let (_, ex) = cjc_mir_exec::run_program_with_executor(&program, 42)
        .unwrap_or_else(|e| panic!("MIR-exec failed: {e}\nsource:\n{src}"));
    ex.output
}

fn parity(src: &str) -> Vec<String> {
    let e = run_eval(src);
    let m = run_mir(src);
    assert_eq!(e, m, "executor parity");
    e
}

fn lit(v: &[f64]) -> String {
    let parts: Vec<String> = v.iter().map(|x| format!("{x:?}")).collect();
    format!("[{}]", parts.join(", "))
}

fn shape_lit(s: &[usize]) -> String {
    let parts: Vec<String> = s.iter().map(|x| x.to_string()).collect();
    format!("[{}]", parts.join(", "))
}

const DUMP: &str = r#"
fn dump(t: Any) {
    let v = t.to_vec();
    let i = 0;
    while i < len(v) {
        print(v[i]);
        i = i + 1;
    }
}
"#;

/// The `.cjcl` program for a case: same loss as `Case::graph_grads`, via
/// the `grad_graph_*` builtins; prints every parameter's gradient.
fn cjcl_case(c: &Case) -> String {
    let params = c.params();
    let mut body = String::from("    grad_graph_new();\n");
    for p in 0..c.n_params() {
        body += &format!(
            "    let p{p} = grad_graph_param(Tensor.from_vec({}, {}));\n",
            lit(&params[p]),
            shape_lit(&c.param_shape(p))
        );
    }
    let ins: Vec<String> = c.map.iter().map(|p| format!("p{p}")).collect();
    body += &format!(
        "    let o = grad_graph_einsum(\"{}\", [{}]);\n",
        c.notation,
        ins.join(", ")
    );
    body += &format!(
        "    let w = grad_graph_input(Tensor.from_vec({}, grad_graph_forward(o).shape()));\n",
        lit(&c.weights())
    );
    body += "    let m = grad_graph_mul(o, w);\n    let loss = grad_graph_sum(m);\n    grad_graph_backward(loss);\n";
    for p in 0..c.n_params() {
        body += &format!("    dump(grad_graph_param_grad(p{p}));\n");
    }
    format!("{DUMP}\nfn main() {{\n{body}}}\n")
}

#[test]
fn cjcl_gradients_match_rust_api_in_both_executors() {
    let cases = [
        case("ij,jk->ik", &[&[3, 4], &[4, 2]]),
        case("bqd,bkd->bqk", &[&[2, 3, 4], &[2, 5, 4]]),
        case("bi,ij,bj->b", &[&[3, 4], &[4, 5], &[3, 5]]),
        case("ii->", &[&[3, 3]]),
        case("ii->i", &[&[3, 3]]),
        case("ij,jk->k", &[&[3, 4], &[4, 2]]),
        case_shared("ij,jk,kl->il", &[&[3, 3], &[3, 3], &[3, 3]], &[0, 1, 0]),
    ];
    for c in &cases {
        let out = parity(&cjcl_case(c));
        let got: Vec<f64> = out.iter().map(|s| s.parse().unwrap()).collect();
        let want: Vec<f64> = c.graph_grads(&c.params()).concat();
        assert_eq!(bits(&got), bits(&want), "{}", c.notation);
    }
}

#[test]
fn cjcl_bad_notation_is_an_error_in_both_executors() {
    let src = "fn main() {\n    grad_graph_new();\n    let a = grad_graph_param(Tensor.from_vec([1.0, 2.0], [2]));\n    let o = grad_graph_einsum(\"ij->i\", [a]);\n}\n";
    let (program, _) = cjc_parser::parse_source(src);
    let mut interp = cjc_eval::Interpreter::new(1);
    assert!(interp.exec(&program).is_err());
    assert!(cjc_mir_exec::run_program_with_executor(&program, 1).is_err());
}

// ---------------------------------------------------------------------------
// Attention built from einsum
// ---------------------------------------------------------------------------

const ATTN_EXAMPLE: &str = include_str!("../examples/einsum_attention.cjcl");

/// Parse `label: v` lines printed by the example into (label, value).
fn labelled(out: &[String]) -> Vec<(String, f64)> {
    out.iter()
        .filter_map(|l| {
            let (k, v) = l.split_once(':')?;
            Some((k.trim().to_string(), v.trim().parse().ok()?))
        })
        .collect()
}

#[test]
fn attention_example_matches_builtin_in_both_executors() {
    let out = parity(ATTN_EXAMPLE);
    let vals = labelled(&out);
    let get = |name: &str| -> Vec<f64> {
        vals.iter().filter(|(k, _)| k == name).map(|(_, v)| *v).collect()
    };
    let ours = get("einsum_attn");
    let builtin = get("builtin_attn");
    assert_eq!(ours.len(), 2 * 3 * 4, "{out:?}");
    assert_eq!(ours.len(), builtin.len());
    // Each output is Σ_k p_k v_k with Σ p_k = 1. The two softmaxes differ
    // only in rounding (max-shift, exp, Kahan vs exact sums): a few ulp
    // relative in each p_k, so |diff| ≤ c·ε·max|V| with c = 16.
    let v_max = get("v_max")[0];
    let tol = 16.0 * f64::EPSILON * v_max;
    for (i, (a, b)) in ours.iter().zip(&builtin).enumerate() {
        assert!((a - b).abs() <= tol, "elem {i}: {a} vs {b} (tol {tol:e})");
    }
    // Gradients flowed back to Q, K and V through the einsum graph.
    for name in ["grad_q_abs_sum", "grad_k_abs_sum", "grad_v_abs_sum"] {
        let g = get(name);
        assert_eq!(g.len(), 1, "{name}");
        assert!(g[0].is_finite() && g[0] > 0.0, "{name} = {}", g[0]);
    }
}

/// Independent f64 attention loss: Σ W ⊙ softmax(Q·Kᵀ·s)·V.
fn attention_loss(q: &[f64], k: &[f64], v: &[f64], w: &[f64], b: usize, t: usize, s: usize, d: usize) -> f64 {
    let scale = 1.0 / (d as f64).sqrt();
    let mut total = 0.0;
    for bi in 0..b {
        for i in 0..t {
            let scores: Vec<f64> = (0..s)
                .map(|j| (0..d).map(|x| q[(bi * t + i) * d + x] * k[(bi * s + j) * d + x]).sum::<f64>() * scale)
                .collect();
            let mx = scores.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
            let e: Vec<f64> = scores.iter().map(|x| (x - mx).exp()).collect();
            let z: f64 = e.iter().sum();
            for x in 0..d {
                let o: f64 = (0..s).map(|j| e[j] / z * v[(bi * s + j) * d + x]).sum();
                total += w[(bi * t + i) * d + x] * o;
            }
        }
    }
    total
}

#[test]
fn attention_graph_gradients_match_finite_differences() {
    let (b, t, s, d) = (2, 3, 4, 2);
    let q = gen(11, b * t * d);
    let k = gen(12, b * s * d);
    let v = gen(13, b * s * d);
    let w = gen(14, b * t * d);
    let scale = 1.0 / (d as f64).sqrt();

    let mut g = GradGraph::new();
    let pq = g.parameter(Tensor::from_vec(q.clone(), &[b, t, d]).unwrap());
    let pk = g.parameter(Tensor::from_vec(k.clone(), &[b, s, d]).unwrap());
    let pv = g.parameter(Tensor::from_vec(v.clone(), &[b, s, d]).unwrap());
    let scores = g.einsum("bqd,bkd->bqk", &[pq, pk]);
    let scaled = g.scalar_mul(scores, scale);
    let e = g.exp(scaled);
    let z = g.einsum("bqk->bq", &[e]);
    let z3 = g.reshape(z, &[b, t, 1]);
    let p = g.div(e, z3);
    let o = g.einsum("bqk,bkd->bqd", &[p, pv]);
    let wn = g.input(Tensor::from_vec(w.clone(), &[b, t, d]).unwrap());
    let m = g.mul(o, wn);
    let loss = g.sum(m);
    g.backward(loss);

    // Forward agrees with the builtin to rounding.
    let qt = Tensor::from_vec(q.clone(), &[b, t, d]).unwrap();
    let kt = Tensor::from_vec(k.clone(), &[b, s, d]).unwrap();
    let vt = Tensor::from_vec(v.clone(), &[b, s, d]).unwrap();
    let builtin = Tensor::scaled_dot_product_attention(&qt, &kt, &vt).unwrap().to_vec();
    let ours = g.tensor(o).to_vec();
    for i in 0..ours.len() {
        assert!((ours[i] - builtin[i]).abs() <= 16.0 * f64::EPSILON, "fwd {i}");
    }

    // Central differences on a smooth (non-polynomial) loss: truncation
    // ≈ h²·|L'''|/6 and rounding ≈ ε·Σ|terms|/h. With h = 2⁻¹⁷ (≈7.6e-6),
    // |L'''| = O(10) and Σ|terms| = O(10), both are ≈1e-10, so 1e-8 is a
    // ~100× margin.
    let h = 1.0 / 131072.0;
    let tol = 1e-8;
    let grads = [g.grad(pq).unwrap().to_vec(), g.grad(pk).unwrap().to_vec(), g.grad(pv).unwrap().to_vec()];
    let base = [q, k, v];
    for which in 0..3 {
        for i in 0..base[which].len() {
            let mut plus = base.clone();
            plus[which][i] += h;
            let mut minus = base.clone();
            minus[which][i] -= h;
            let lp = attention_loss(&plus[0], &plus[1], &plus[2], &w, b, t, s, d);
            let lm = attention_loss(&minus[0], &minus[1], &minus[2], &w, b, t, s, d);
            let fd = (lp - lm) / (2.0 * h);
            let got = grads[which][i];
            assert!((got - fd).abs() <= tol, "operand {which} elem {i}: {got} vs {fd}");
        }
    }
}
