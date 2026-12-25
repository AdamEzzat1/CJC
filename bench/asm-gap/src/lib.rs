//! Assembly gap analysis, DAPP Phase 0 step 6b.
//!
//! Each `cjc_*` function wraps one CJC kernel exactly as the runtime calls it; each
//! `teacher_*` function is the idiomatic Rust a programmer would write for the same job.
//! All are `#[no_mangle] #[inline(never)]` so they survive as named symbols in the `.s`
//! file, and all are compiled in one crate with one set of flags (release, lto,
//! codegen-units = 1, x86-64 baseline target): any difference in the asm comes from the
//! source, not the build.
//!
//! Emit (see docs/ASM-GAP-ANALYSIS.md):
//!   cargo rustc --release --lib -- --emit=asm

use cjc_repro::dmath::DetMath;
use cjc_runtime::accumulator::BinnedAccumulatorF64;
use cjc_runtime::TiledMatmul;

// ---- 1. Sum ---------------------------------------------------------------

#[no_mangle]
#[inline(never)]
pub fn cjc_binned_sum(v: &[f64]) -> f64 {
    cjc_runtime::accumulator::binned_sum_f64(v)
}

#[no_mangle]
#[inline(never)]
pub fn cjc_binned_add_one(acc: &mut BinnedAccumulatorF64, x: f64) {
    acc.add(x)
}

#[no_mangle]
#[inline(never)]
pub fn teacher_sum(v: &[f64]) -> f64 {
    v.iter().sum()
}

/// Kahan as written by hand: what CJC's matmul_sequential calls per product.
#[no_mangle]
#[inline(never)]
pub fn cjc_kahan_sum(v: &[f64]) -> f64 {
    let mut acc = cjc_repro::KahanAccumulatorF64::new();
    for &x in v {
        acc.add(x);
    }
    acc.finalize()
}

// ---- 2. Dot ---------------------------------------------------------------

/// The `dot` builtin body (builtins.rs:1194-1197) minus the Value plumbing.
#[no_mangle]
#[inline(never)]
pub fn cjc_dot(a: &[f64], b: &[f64]) -> f64 {
    let av = a.to_vec();
    let bv = b.to_vec();
    let products: Vec<f64> = av.iter().zip(bv.iter()).map(|(x, y)| x * y).collect();
    cjc_runtime::accumulator::binned_sum_f64(&products)
}

/// Same exact result, no allocation: products fed straight into the accumulator.
/// (Not CJC code; the obvious fix for audit A-15, measured here for its codegen only.)
#[no_mangle]
#[inline(never)]
pub fn fused_dot_binned(a: &[f64], b: &[f64]) -> f64 {
    let mut acc = BinnedAccumulatorF64::new();
    for (x, y) in a.iter().zip(b) {
        acc.add(x * y);
    }
    acc.finalize()
}

/// The `dot` builtin's kernel since Phase 1 step 1 (`cjc_dot` above is the Phase 0 body).
#[no_mangle]
#[inline(never)]
pub fn cjc_dot_now(a: &[f64], b: &[f64]) -> f64 {
    cjc_runtime::accumulator::binned_dot_f64(a, b)
}

#[no_mangle]
#[inline(never)]
pub fn teacher_dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

// ---- 3. Matmul ------------------------------------------------------------

#[no_mangle]
#[inline(never)]
pub fn cjc_matmul_tiled(a: &[f64], b: &[f64], m: usize, k: usize, n: usize) -> Vec<f64> {
    TiledMatmul::new().matmul(a, m, k, b, n)
}

#[no_mangle]
#[inline(never)]
pub fn cjc_axpy(c: &mut [f64], b: &[f64], s: f64, len: usize) {
    cjc_runtime::tensor_simd::simd_axpy(c, b, s, len)
}

#[no_mangle]
#[inline(never)]
pub fn teacher_matmul_ikj(a: &[f64], b: &[f64], m: usize, k: usize, n: usize) -> Vec<f64> {
    let mut c = vec![0.0; m * n];
    for i in 0..m {
        for p in 0..k {
            let s = a[i * k + p];
            let row = &b[p * n..(p + 1) * n];
            for (cj, bj) in c[i * n..(i + 1) * n].iter_mut().zip(row) {
                *cj += s * bj;
            }
        }
    }
    c
}

// ---- 4. exp ---------------------------------------------------------------

#[no_mangle]
#[inline(never)]
pub fn cjc_exp_map(v: &[f64], out: &mut [f64]) {
    for (o, x) in out.iter_mut().zip(v) {
        *o = x.det_exp();
    }
}

#[no_mangle]
#[inline(never)]
pub fn teacher_exp_map(v: &[f64], out: &mut [f64]) {
    for (o, x) in out.iter_mut().zip(v) {
        *o = x.exp();
    }
}

// ---- 5. Element-wise chain (Phase 5) --------------------------------------

/// `a * b + c - d` as the interpreter runs it: one kernel call and one new buffer per operator.
#[no_mangle]
#[inline(never)]
pub fn cjc_chain(a: &[f64], b: &[f64], c: &[f64], d: &[f64]) -> Vec<f64> {
    use cjc_runtime::tensor_simd::{simd_binop, BinOp};
    let t = simd_binop(a, b, BinOp::Mul);
    let t = simd_binop(&t, c, BinOp::Add);
    simd_binop(&t, d, BinOp::Sub)
}

#[no_mangle]
#[inline(never)]
pub fn teacher_chain(a: &[f64], b: &[f64], c: &[f64], d: &[f64]) -> Vec<f64> {
    a.iter().zip(b).zip(c).zip(d).map(|(((a, b), c), d)| a * b + c - d).collect()
}
