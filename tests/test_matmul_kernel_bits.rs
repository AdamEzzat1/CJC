//! Bit-identity gate for the tiled matmul kernel (roadmap phase C5).
//!
//! The tiled matmul (`TiledMatmul::matmul`) has a fixed per-element
//! contract:
//!
//! ```text
//! c[i][j] = +0.0
//! for p in 0..k (ascending):
//!     c[i][j] = c[i][j] + (a[i][p] * b[p][j])   // product rounded, then sum rounded; never FMA
//! ```
//!
//! Any kernel that keeps exactly that per-element operation sequence is
//! bit-identical, whatever its blocking, packing or register allocation.
//! These tests pin that contract with a plain reference loop written here,
//! over many shapes (including every remainder against 4/8-wide blocking and
//! the 64-wide tile) and adversarial inputs: signed zeros, subnormals,
//! huge/tiny magnitudes, infinities and NaN.
//!
//! The reference was checked against the pre-C5 `TiledMatmul` (simd_axpy
//! kernel) before the register-blocked kernel replaced it, so passing here
//! means "same bits as the old kernel".
//!
//! NaN note: against the reference loop, non-NaN results are compared with
//! `to_bits()` and NaN results only for NaN-ness. Rust does not define which
//! NaN (payload, sign) `x + y` returns when both are NaN, and the pre-C5
//! SIMD kernel already differed from a scalar loop there (0xfff8... default
//! NaN from `inf * 0` vs 0x7ff8... `f64::NAN`). The new kernel is compared
//! with a verbatim copy of the old kernel with *exact* bits, NaN included.

use cjc_runtime::fixed_tree::{fixed_tree_reduce, K_CHUNK};
use cjc_runtime::tensor::Tensor;
use cjc_runtime::TiledMatmul;

/// The contract, written as plainly as possible.
fn reference_matmul(a: &[f64], m: usize, k: usize, b: &[f64], n: usize) -> Vec<f64> {
    let mut c = vec![0.0f64; m * n];
    for i in 0..m {
        for j in 0..n {
            let mut acc = 0.0f64;
            for p in 0..k {
                let prod = a[i * k + p] * b[p * n + j];
                acc = acc + prod;
            }
            c[i * n + j] = acc;
        }
    }
    c
}

/// `Tensor::matmul`'s contract since ADR-0059 (fixed-tree matmul
/// reduction): each entry is plain sums of consecutive `K_CHUNK`-product
/// chunks, combined by the public `fixed_tree_reduce`. For `k <= K_CHUNK`
/// there is one chunk and this equals [`reference_matmul`]. Written
/// independently of the kernel's streaming implementation, as in
/// `tests/test_phase1_matmul_tree.rs`; these tests add the adversarial
/// inputs (signed zeros, subnormals, ±Inf, NaN) and the parallel band path.
fn reference_tree_matmul(a: &[f64], m: usize, k: usize, b: &[f64], n: usize) -> Vec<f64> {
    let mut c = vec![0.0f64; m * n];
    for i in 0..m {
        for j in 0..n {
            let chunks: Vec<f64> = (0..k)
                .step_by(K_CHUNK)
                .map(|p0| {
                    let mut s = 0.0f64;
                    for p in p0..(p0 + K_CHUNK).min(k) {
                        s = s + a[i * k + p] * b[p * n + j];
                    }
                    s
                })
                .collect();
            c[i * n + j] = fixed_tree_reduce(&chunks, &|x: &f64, y: &f64| x + y).unwrap_or(0.0);
        }
    }
    c
}

/// Verbatim copy of the pre-C5 `TiledMatmul::matmul` loop (64-wide tiles over
/// i, j, p; `simd_axpy` per (i, p) row segment). Kept here so the new kernel
/// can be compared against the old one bit-for-bit, NaN bits included.
fn old_tiled_matmul(a: &[f64], m: usize, k: usize, b: &[f64], n: usize, ts: usize) -> Vec<f64> {
    let mut c = vec![0.0f64; m * n];
    let mut ii = 0;
    while ii < m {
        let i_end = (ii + ts).min(m);
        let mut jj = 0;
        while jj < n {
            let j_end = (jj + ts).min(n);
            let mut pp = 0;
            while pp < k {
                let p_end = (pp + ts).min(k);
                let j_len = j_end - jj;
                for i in ii..i_end {
                    for p in pp..p_end {
                        let a_ip = a[i * k + p];
                        let c_slice = &mut c[i * n + jj..i * n + j_end];
                        let b_slice = &b[p * n + jj..p * n + j_end];
                        cjc_runtime::tensor_simd::simd_axpy(c_slice, b_slice, a_ip, j_len);
                    }
                }
                pp += ts;
            }
            jj += ts;
        }
        ii += ts;
    }
    c
}

/// SplitMix64, local to the test so it has no dependency on runtime RNG code.
struct Rng(u64);
impl Rng {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    /// Uniform in [-1, 1).
    fn unit(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / (1u64 << 53) as f64) * 2.0 - 1.0
    }
    fn below(&mut self, n: u64) -> u64 {
        self.next_u64() % n
    }
}

#[derive(Clone, Copy, Debug)]
enum Flavor {
    /// Uniform [-1, 1): ordinary rounding behaviour.
    Normal,
    /// Lots of +0.0 / -0.0, so many products are -0.0 and the
    /// `+0.0 + (-0.0) = +0.0` start of each accumulation matters.
    SignedZeros,
    /// Subnormals, huge and tiny magnitudes: overflow to inf, underflow to
    /// zero/subnormal, catastrophic cancellation.
    Extremes,
    /// Sparse inf / -inf / NaN mixed into normal values.
    NonFinite,
}

const FLAVORS: [Flavor; 4] = [
    Flavor::Normal,
    Flavor::SignedZeros,
    Flavor::Extremes,
    Flavor::NonFinite,
];

fn gen(rng: &mut Rng, len: usize, flavor: Flavor) -> Vec<f64> {
    (0..len)
        .map(|_| {
            let u = rng.unit();
            match flavor {
                Flavor::Normal => u,
                Flavor::SignedZeros => match rng.below(4) {
                    0 => 0.0,
                    1 => -0.0,
                    _ => u,
                },
                Flavor::Extremes => match rng.below(8) {
                    0 => u * f64::MIN_POSITIVE, // subnormal (or zero)
                    1 => u * 5e-324 * (rng.below(1000) as f64),
                    2 => u * 1e300,
                    3 => u * 1e-300,
                    4 => u * f64::MAX,
                    5 => -0.0,
                    6 => u * 1e154,
                    _ => u,
                },
                Flavor::NonFinite => match rng.below(64) {
                    0 => f64::INFINITY,
                    1 => f64::NEG_INFINITY,
                    2 => f64::NAN,
                    3 => -0.0,
                    _ => u,
                },
            }
        })
        .collect()
}

/// Exact bit equality, except that any NaN equals any NaN. Used against the
/// plain reference loop: Rust/LLVM do not define which NaN payload/sign an
/// IEEE add or mul returns when both operands are NaN (x86 returns the first
/// operand and LLVM may commute operands), so the reference loop and the old
/// SIMD kernel already disagreed on NaN sign before C5. Exact NaN bits are
/// checked against the old kernel itself in `assert_bits_eq_strict`.
fn assert_bits_eq(got: &[f64], want: &[f64], what: &str) {
    assert_eq!(got.len(), want.len(), "{what}: length");
    for (idx, (g, w)) in got.iter().zip(want.iter()).enumerate() {
        assert!(
            g.to_bits() == w.to_bits() || (g.is_nan() && w.is_nan()),
            "{what}: element {idx}: got {g:e} ({:#018x}), want {w:e} ({:#018x})",
            g.to_bits(),
            w.to_bits()
        );
    }
}

/// Exact bit equality including NaN payload and sign.
fn assert_bits_eq_strict(got: &[f64], want: &[f64], what: &str) {
    assert_eq!(got.len(), want.len(), "{what}: length");
    for (idx, (g, w)) in got.iter().zip(want.iter()).enumerate() {
        assert!(
            g.to_bits() == w.to_bits(),
            "{what}: element {idx}: got {g:e} ({:#018x}), want {w:e} ({:#018x})",
            g.to_bits(),
            w.to_bits()
        );
    }
}

const DIMS: [usize; 14] = [1, 2, 3, 7, 8, 9, 15, 16, 17, 63, 64, 65, 100, 130];

/// Shapes: all (m, n) pairs from DIMS with a rotating k, plus every k for a
/// few (m, n). Keeps the debug-build runtime to a few seconds.
fn shapes() -> Vec<(usize, usize, usize)> {
    let mut out = Vec::new();
    for (mi, &m) in DIMS.iter().enumerate() {
        for (ni, &n) in DIMS.iter().enumerate() {
            let k = DIMS[(mi * 5 + ni * 3) % DIMS.len()];
            out.push((m, n, k));
        }
    }
    for &k in DIMS.iter() {
        for &(m, n) in &[(1, 1), (5, 9), (9, 5), (17, 130), (65, 63)] {
            out.push((m, n, k));
        }
    }
    out
}

#[test]
fn tiled_matmul_matches_reference_bit_for_bit() {
    let engine = TiledMatmul::new();
    let mut rng = Rng(0xC5C5_0001);
    let mut checked = 0usize;
    for (m, n, k) in shapes() {
        for &flavor in FLAVORS.iter() {
            let a = gen(&mut rng, m * k, flavor);
            let b = gen(&mut rng, k * n, flavor);
            let got = engine.matmul(&a, m, k, &b, n);
            let want = reference_matmul(&a, m, k, &b, n);
            assert_bits_eq(&got, &want, &format!("tiled {m}x{k}·{k}x{n} {flavor:?}"));
            checked += 1;
        }
    }
    assert!(checked > 800);
}

#[test]
fn tiled_matmul_matches_old_kernel_including_nan_bits() {
    let engine = TiledMatmul::new();
    let mut rng = Rng(0xC5C5_0006);
    for (m, n, k) in shapes() {
        for &flavor in FLAVORS.iter() {
            let a = gen(&mut rng, m * k, flavor);
            let b = gen(&mut rng, k * n, flavor);
            let got = engine.matmul(&a, m, k, &b, n);
            let want = old_tiled_matmul(&a, m, k, &b, n, 64);
            assert_bits_eq_strict(&got, &want, &format!("old-vs-new {m}x{k}·{k}x{n} {flavor:?}"));
        }
    }
}

#[test]
fn tiled_matmul_custom_tile_sizes_match_reference() {
    // The tile size must not change bits either.
    let mut rng = Rng(0xC5C5_0002);
    for &ts in &[1usize, 2, 3, 5, 8, 13, 64, 100] {
        let engine = TiledMatmul::with_tile_size(ts);
        for &(m, n, k) in &[(7, 9, 11), (16, 17, 15), (65, 33, 70), (3, 130, 2)] {
            for &flavor in FLAVORS.iter() {
                let a = gen(&mut rng, m * k, flavor);
                let b = gen(&mut rng, k * n, flavor);
                let got = engine.matmul(&a, m, k, &b, n);
                let want = reference_matmul(&a, m, k, &b, n);
                assert_bits_eq(&got, &want, &format!("ts={ts} {m}x{k}·{k}x{n} {flavor:?}"));
            }
        }
    }
}

#[test]
fn all_negative_zero_products_give_positive_zero() {
    // Every product is -0.0; the accumulation starts at +0.0 so the result
    // must be +0.0 (0x0), not -0.0.
    let engine = TiledMatmul::new();
    for &(m, n, k) in &[(1, 1, 1), (4, 8, 3), (9, 17, 65), (64, 64, 64)] {
        let a = vec![-0.0f64; m * k];
        let b = vec![1.0f64; k * n];
        let got = engine.matmul(&a, m, k, &b, n);
        for v in &got {
            assert_eq!(v.to_bits(), 0u64, "{m}x{k}·{k}x{n}: expected +0.0");
        }
        // k == 0 is not reachable through Tensor, but TiledMatmul allows it.
    }
    let got = engine.matmul(&[], 3, 0, &[], 5);
    assert!(got.iter().all(|v| v.to_bits() == 0));
}

#[test]
fn tensor_matmul_tiled_path_matches_reference() {
    // Shapes that took the tiled path before ADR-0059 (some dim >= 64,
    // all dims < 256); k > 64 in several, so the tree has more than one leaf.
    let mut rng = Rng(0xC5C5_0003);
    for &(m, n, k) in &[(64, 64, 64), (65, 7, 100), (3, 130, 64), (100, 100, 9), (130, 65, 130)] {
        for &flavor in FLAVORS.iter() {
            let a = gen(&mut rng, m * k, flavor);
            let b = gen(&mut rng, k * n, flavor);
            let ta = Tensor::from_vec(a.clone(), &[m, k]).unwrap();
            let tb = Tensor::from_vec(b.clone(), &[k, n]).unwrap();
            let got = ta.matmul(&tb).unwrap().to_vec();
            let want = reference_tree_matmul(&a, m, k, &b, n);
            assert_bits_eq(&got, &want, &format!("Tensor {m}x{k}·{k}x{n} {flavor:?}"));
        }
    }
}

#[test]
fn tensor_matmul_parallel_band_path_matches_reference() {
    // m, n >= 512: large enough for the parallel path (feature `parallel`).
    // Bits must not depend on it (ADR-0059 contract D-1).
    let mut rng = Rng(0xC5C5_0004);
    for &(m, n, k) in &[(512, 515, 13), (530, 512, 70)] {
        for &flavor in &[Flavor::Normal, Flavor::NonFinite] {
            let a = gen(&mut rng, m * k, flavor);
            let b = gen(&mut rng, k * n, flavor);
            let ta = Tensor::from_vec(a.clone(), &[m, k]).unwrap();
            let tb = Tensor::from_vec(b.clone(), &[k, n]).unwrap();
            let got = ta.matmul(&tb).unwrap().to_vec();
            let want = reference_tree_matmul(&a, m, k, &b, n);
            assert_bits_eq(&got, &want, &format!("Tensor band {m}x{k}·{k}x{n} {flavor:?}"));
        }
    }
}

#[test]
fn bmm_tiled_path_matches_reference() {
    let mut rng = Rng(0xC5C5_0005);
    let (batch, m, k, n) = (3usize, 65usize, 17usize, 66usize);
    let a = gen(&mut rng, batch * m * k, Flavor::Extremes);
    let b = gen(&mut rng, batch * k * n, Flavor::Extremes);
    let ta = Tensor::from_vec(a.clone(), &[batch, m, k]).unwrap();
    let tb = Tensor::from_vec(b.clone(), &[batch, k, n]).unwrap();
    let got = ta.bmm(&tb).unwrap().to_vec();
    for bi in 0..batch {
        let want = reference_matmul(
            &a[bi * m * k..(bi + 1) * m * k],
            m,
            k,
            &b[bi * k * n..(bi + 1) * k * n],
            n,
        );
        assert_bits_eq(&got[bi * m * n..(bi + 1) * m * n], &want, &format!("bmm batch {bi}"));
    }
}
