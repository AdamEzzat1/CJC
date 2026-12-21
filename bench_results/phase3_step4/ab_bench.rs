// Phase 3 step 1 A/B: one backward pass and shared rules, against ec57142.
// Usage: <exe> <case>  ->  "<seconds_per_call> <hash>"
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

/// Two fused layers, [64,32] -> 64 -> 16, then backward. Returns all grads.
fn mlp(act: Activation, fused: bool) -> Vec<f64> {
    let mut g = GradGraph::new();
    let x = g.input(t(data(64 * 32, 1), &[64, 32]));
    let w1 = g.parameter(t(data(64 * 32, 2), &[64, 32]));
    let b1 = g.parameter(t(data(64, 3), &[64]));
    let w2 = g.parameter(t(data(64 * 16, 4), &[64, 16]));
    let out = if fused {
        g.mlp_layer_matmul(x, w1, b1, act, w2)
    } else {
        let h = g.mlp_layer(x, w1, b1, act);
        g.matmul(h, w2)
    };
    let loss = g.sum(out);
    g.backward(loss);
    [w1, b1, w2].iter().flat_map(|&p| g.grad(p).unwrap().to_vec()).collect()
}

/// A chain of elementwise ops on 20,000 values, then backward.
fn chain() -> Vec<f64> { chain_k(true, 99) }
fn chain_fwd() -> Vec<f64> { chain_k(false, 99) }
/// One op only (k selects it), forward or forward + backward.
fn chain_k(back: bool, k: usize) -> Vec<f64> {
    let mut g = GradGraph::new();
    let x = g.parameter(t(data(20_000, 5), &[20_000]));
    if k < 99 {
        let y = match k { 0 => g.tanh_act(x), 1 => g.gelu(x), 2 => g.exp(x), _ => g.sigmoid(x) };
        let loss = g.sum(y);
        if back { g.backward(loss); return g.grad(x).unwrap().to_vec(); }
        return g.tensor(y).to_vec();
    }
    let a = g.tanh_act(x);
    let b = g.gelu(a);
    let c = g.sigmoid(b);
    let d = g.silu(c);
    let e = g.exp(d);
    let f = g.ln(e);
    let h = g.sin(f);
    let i = g.selu(h);
    let loss = g.sum(i);
    if !back { return g.tensor(i).to_vec(); }
    g.backward(loss);
    g.grad(x).unwrap().to_vec()
}

/// KahanAccumulatorF64 over 1,000,000 values, one add at a time (step 4: a branch per add).
fn kahan() -> Vec<f64> {
    let v = data(1_000_000, 7);
    let mut k = cjc_repro::KahanAccumulatorF64::new();
    for &x in black_box(&v) { k.add(x); }
    vec![k.finalize()]
}

/// elu on 20,000 values, forward and backward (step 4: expm1).
fn chain_elu() -> Vec<f64> {
    let mut g = GradGraph::new();
    let x = g.parameter(t(data(20_000, 5), &[20_000]));
    let y = g.elu(x);
    let loss = g.sum(y);
    g.backward(loss);
    g.grad(x).unwrap().to_vec()
}

/// One H·v (journal 0048) of the unfused tanh MLP with respect to w1.
fn hvp_mlp() -> Vec<f64> {
    let mut g = GradGraph::new();
    let x = g.input(t(data(64 * 32, 1), &[64, 32]));
    let w1 = g.parameter(t(data(64 * 32, 2), &[64, 32]));
    let b1 = g.parameter(t(data(64, 3), &[64]));
    let w2 = g.parameter(t(data(64 * 16, 4), &[64, 16]));
    let h = g.mlp_layer(x, w1, b1, Activation::Tanh);
    let out = g.matmul(h, w2);
    let loss = g.sum(out);
    g.hvp(loss, w1, &t(data(64 * 32, 9), &[64, 32])).unwrap().to_vec()
}

/// One H·v of the eight-op elementwise chain.
fn hvp_chain() -> Vec<f64> {
    let mut g = GradGraph::new();
    let x = g.parameter(t(data(20_000, 5), &[20_000]));
    let a = g.tanh_act(x); let b = g.gelu(a); let c = g.sigmoid(b); let d = g.silu(c);
    let e = g.exp(d); let f = g.ln(e); let h = g.sin(f); let i = g.selu(h);
    let loss = g.sum(i);
    g.hvp(loss, x, &t(data(20_000, 9), &[20_000])).unwrap().to_vec()
}

/// 400 scalar nodes: per-node overhead dominates.
fn small() -> Vec<f64> {
    let mut g = GradGraph::new();
    let p = g.parameter(t(vec![0.3], &[1]));
    let q = g.parameter(t(vec![-0.7], &[1]));
    let mut cur = p;
    for k in 0..100 {
        let s = g.sin(cur);
        let m = g.mul(s, q);
        let a = g.add(m, p);
        cur = if k % 2 == 0 { g.tanh_act(a) } else { g.sigmoid(a) };
    }
    let loss = g.sum(cur);
    g.backward(loss);
    [p, q].iter().flat_map(|&k| g.grad(k).unwrap().to_vec()).collect()
}

fn main() {
    let case = std::env::args().nth(1).expect("case name");
    let (secs, out): (f64, Vec<f64>) = match case.as_str() {
        "mlp_tanh" => (time(60, || black_box(mlp(Activation::Tanh, true))[0]), mlp(Activation::Tanh, true)),
        "mlp_sigmoid" => (time(60, || black_box(mlp(Activation::Sigmoid, true))[0]), mlp(Activation::Sigmoid, true)),
        "mlp_gelu" => (time(60, || black_box(mlp(Activation::Gelu, true))[0]), mlp(Activation::Gelu, true)),
        "layer_tanh" => (time(60, || black_box(mlp(Activation::Tanh, false))[0]), mlp(Activation::Tanh, false)),
        "chain" => (time(40, || black_box(chain())[0]), chain()),
        "chain_fwd" => (time(40, || black_box(chain_fwd())[0]), chain_fwd()),
        "tanh_f" => (time(100, || black_box(chain_k(false, 0))[0]), chain_k(false, 0)),
        "tanh_fb" => (time(100, || black_box(chain_k(true, 0))[0]), chain_k(true, 0)),
        "gelu_fb" => (time(100, || black_box(chain_k(true, 1))[0]), chain_k(true, 1)),
        "exp_fb" => (time(100, || black_box(chain_k(true, 2))[0]), chain_k(true, 2)),
        "small" => (time(400, || black_box(small())[0]), small()),
        "kahan" => (time(20, || black_box(kahan())[0]), kahan()),
        "elu_fb" => (time(200, || black_box(chain_elu())[0]), chain_elu()),
        "hvp_mlp" => (time(100, || black_box(hvp_mlp())[0]), hvp_mlp()),
        "hvp_chain" => (time(20, || black_box(hvp_chain())[0]), hvp_chain()),
        _ => panic!("unknown case {case}"),
    };
    println!("{secs:e} {:016x}", hash(&out));
}
