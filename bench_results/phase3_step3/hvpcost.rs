// Cost of one H·v against one backward pass, same graph, same build.
// Usage: hvpcost  ->  "<case> <backward> <gradient_and_hvp> <ratio>" (median thread cycles per call, /1e9)
#![allow(dead_code)]
use std::hint::black_box;

use cjc_ad::pinn::Activation;
use cjc_ad::GradGraph;
use cjc_runtime::Tensor;

fn data(n: usize, seed: u64) -> Vec<f64> {
    let mut s = seed;
    (0..n)
        .map(|_| {
            s = s.wrapping_add(0x9E3779B97F4A7C15);
            let mut z = s;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
            z ^= z >> 31;
            (z >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0
        })
        .collect()
}

fn hash(v: &[f64]) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for x in v {
        for b in x.to_bits().to_le_bytes() {
            h ^= b as u64;
            h = h.wrapping_mul(0x100000001b3);
        }
    }
    h
}

#[link(name = "kernel32")]
extern "system" {
    fn GetCurrentThread() -> isize;
    fn QueryThreadCycleTime(thread: isize, cycles: *mut u64) -> i32;
}

/// This thread's CPU cycles: other processes' load does not count.
fn cycles() -> u64 {
    let mut c = 0u64;
    unsafe { QueryThreadCycleTime(GetCurrentThread(), &mut c) };
    c
}

/// Median over 9 batches of thread cycles per call (reported as "seconds" at 1 GHz).
fn time<F: FnMut() -> f64>(iters: usize, mut f: F) -> f64 {
    let mut v = Vec::with_capacity(9);
    for _ in 0..9 {
        let t = cycles();
        let mut acc = 0.0;
        for _ in 0..iters {
            acc += f();
        }
        black_box(acc);
        v.push((cycles() - t) as f64 * 1e-9 / iters as f64);
    }
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[4]
}

fn t(d: Vec<f64>, s: &[usize]) -> Tensor {
    Tensor::from_vec_unchecked(d, s)
}


fn graph_mlp(act: Activation, fused: bool) -> (GradGraph, usize, usize) {
    let mut g = GradGraph::new();
    let x = g.input(t(data(64 * 32, 1), &[64, 32]));
    let w1 = g.parameter(t(data(64 * 32, 2), &[64, 32]));
    let b1 = g.parameter(t(data(64, 3), &[64]));
    let w2 = g.parameter(t(data(64 * 16, 4), &[64, 16]));
    let out = if fused { g.mlp_layer_matmul(x, w1, b1, act, w2) } else { let h = g.mlp_layer(x, w1, b1, act); g.matmul(h, w2) };
    let loss = g.sum(out);
    (g, loss, w1)
}

fn graph_chain() -> (GradGraph, usize, usize) {
    let mut g = GradGraph::new();
    let x = g.parameter(t(data(20_000, 5), &[20_000]));
    let a = g.tanh_act(x); let b = g.gelu(a); let c = g.sigmoid(b); let d = g.silu(c);
    let e = g.exp(d); let f = g.ln(e); let h = g.sin(f); let i = g.selu(h);
    let loss = g.sum(i);
    (g, loss, x)
}

fn main() {
    let cases: Vec<(&str, fn() -> (GradGraph, usize, usize), usize)> = vec![
        ("mlp_tanh", || graph_mlp(Activation::Tanh, false), 200),
        ("mlp_tanh_fused", || graph_mlp(Activation::Tanh, true), 200),
        ("chain", graph_chain, 100),
    ];
    for (name, build, iters) in cases {
        let (mut g, loss, p) = build();
        let n: usize = g.tensor(p).shape().iter().product();
        let v = t(data(n, 9), g.tensor(p).shape());
        let back = time(iters, || { g.zero_grad(); g.backward(loss); g.grad(p).unwrap().to_vec()[0] });
        let hvp = time(iters, || g.gradient_and_hvp(loss, p, &v).unwrap().1.to_vec()[0]);
        println!("{name} {back:.3e} {hvp:.3e} {:.2}", hvp / back);
    }
}
