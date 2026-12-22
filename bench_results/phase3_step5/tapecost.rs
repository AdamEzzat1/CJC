//! Step 5: what does the runtime tape cost, against code a compiler transform could emit?
//! Same function as bench.rs `small`: 100 rounds of sin, mul, add, tanh|sigmoid on scalars.
use std::hint::black_box;
use std::time::Instant;
use cjc_ad::{Dual, GradGraph};
use cjc_repro::dmath::DetMath;
use cjc_runtime::Tensor;

fn med<F: FnMut() -> f64>(n: usize, mut f: F) -> f64 {
    let mut v = vec![];
    for _ in 0..15 { let t = Instant::now(); let mut a = 0.0; for _ in 0..n { a += f(); } black_box(a); v.push(t.elapsed().as_secs_f64() / n as f64 * 1e6); }
    v.sort_by(|a, b| a.partial_cmp(b).unwrap()); v[7]
}
fn sig(x: f64) -> f64 { 1.0 / (1.0 + (-x).det_exp()) }

/// The tape (GradGraph), as `.cjcl` uses it through grad_graph_* (minus the interpreter).
fn tape(p0: f64, q0: f64) -> [f64; 2] {
    let mut g = GradGraph::new();
    let p = g.parameter(Tensor::from_vec_unchecked(vec![p0], &[1]));
    let q = g.parameter(Tensor::from_vec_unchecked(vec![q0], &[1]));
    let mut cur = p;
    for k in 0..100 {
        let s = g.sin(cur); let m = g.mul(s, q); let a = g.add(m, p);
        cur = if k % 2 == 0 { g.tanh_act(a) } else { g.sigmoid(a) };
    }
    let loss = g.sum(cur);
    g.backward(loss);
    [g.grad(p).unwrap().to_vec()[0], g.grad(q).unwrap().to_vec()[0]]
}

/// What a source transform emits: straight-line forward that saves what it needs, then the adjoint.
fn transformed(p: f64, q: f64) -> [f64; 2] {
    let mut saved = [(0.0f64, 0.0f64, 0.0f64); 100]; // (cur, a, y)
    let mut cur = p;
    for k in 0..100 {
        let a = cur.det_sin() * q + p;
        let y = if k % 2 == 0 { a.det_tanh() } else { sig(a) };
        saved[k] = (cur, a, y); cur = y;
    }
    let (mut gp, mut gq, mut gc) = (0.0, 0.0, 1.0);
    for k in (0..100).rev() {
        let (c, a, _y) = saved[k];
        let ga = if k % 2 == 0 { let e = (2.0 * a).det_exp(); gc * 4.0 * e / ((1.0 + e) * (1.0 + e)) } else { gc * sig(a) * sig(-a) };
        gq += ga * c.det_sin(); gp += ga; gc = ga * q * c.det_cos();
    }
    [gp + gc, gq]
}

/// Forward mode, one pass per parameter (Dual).
fn dual(p0: f64, q0: f64) -> [f64; 2] {
    use cjc_ad::rules::Scalar;
    let run = |dp: f64, dq: f64| {
        let (p, q) = (Dual::new(p0, dp), Dual::new(q0, dq));
        let mut cur = p;
        for k in 0..100 {
            let a = cur.sin() * q + p;
            cur = if k % 2 == 0 { a.det_tanh() } else { let one = Dual::constant(1.0); one / (one + (-a).exp()) };
        }
        cur.deriv
    };
    [run(1.0, 0.0), run(0.0, 1.0)]
}

fn main() {
    let (a, b, c) = (tape(0.3, -0.7), transformed(0.3, -0.7), dual(0.3, -0.7));
    println!("grads tape {a:?}\n      transformed {b:?}\n      dual {c:?}");
    let t = med(400, || tape(black_box(0.3), black_box(-0.7))[0]);
    let s = med(20000, || transformed(black_box(0.3), black_box(-0.7))[0]);
    let d = med(20000, || dual(black_box(0.3), black_box(-0.7))[0]);
    let f = med(20000, || { let (p, q) = (black_box(0.3f64), black_box(-0.7f64)); let mut c = p; for k in 0..100 { let a = c.det_sin() * q + p; c = if k % 2 == 0 { a.det_tanh() } else { sig(a) }; } c });
    println!("per call: forward only {f:.2}us  transformed {s:.2}us  dual x2 {d:.2}us  tape {t:.2}us  tape/transformed {:.1}x", t / s);
}
