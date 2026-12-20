//! DAPP Phase 1 step 2: matmul on the fixed reduction tree
//! (`docs/program/PHASE1-STEP2-DESIGN.md`, Scholium job 0005, audit A-05).
//!
//! Contract D-1: `C[i,j]` depends only on row i of A, column j of B and k.
//! Every test compares output *bits*.

use cjc_runtime::accumulator::{binned_dot_f64, BinnedAccumulatorF64};
use cjc_runtime::fixed_tree::{fixed_tree_reduce, K_CHUNK};
use cjc_runtime::runtime_policy::{self, ThermalMode};
use cjc_runtime::Tensor;

struct SplitMix64(u64);
impl SplitMix64 {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    /// Values in [-1, 1) with a spread of magnitudes, so grouping shows in the bits.
    fn val(&mut self) -> f64 {
        let u = (self.next() >> 11) as f64 / (1u64 << 53) as f64;
        let scale = [1.0, 1e-3, 1e3, 1e-8][(self.next() % 4) as usize];
        (2.0 * u - 1.0) * scale
    }
    fn vec(&mut self, n: usize) -> Vec<f64> {
        (0..n).map(|_| self.val()).collect()
    }
}

/// Independent reference for one entry: chunk sums collected into a Vec, then the
/// public `fixed_tree_reduce` (not the kernel's streaming stack).
fn reference_entry(a: &[f64], b: &[f64], i: usize, j: usize, n: usize, k: usize) -> f64 {
    let chunks: Vec<f64> = (0..k)
        .step_by(K_CHUNK)
        .map(|p0| {
            let mut s = 0.0f64;
            for p in p0..(p0 + K_CHUNK).min(k) {
                s += a[i * k + p] * b[p * n + j];
            }
            s
        })
        .collect();
    fixed_tree_reduce(&chunks, &|x: &f64, y: &f64| x + y).unwrap_or(0.0)
}

fn matmul(a: &[f64], b: &[f64], m: usize, n: usize, k: usize) -> Vec<f64> {
    let ta = Tensor::from_vec(a.to_vec(), &[m, k]).unwrap();
    let tb = Tensor::from_vec(b.to_vec(), &[k, n]).unwrap();
    ta.matmul(&tb).unwrap().to_vec()
}

fn bits(v: &[f64]) -> Vec<u64> {
    v.iter().map(|x| x.to_bits()).collect()
}

#[test]
fn matmul_matches_reference_tree_every_entry() {
    let mut rng = SplitMix64(1);
    // Shapes cross every old path threshold (64, 256, 512) and the parallel cut-off.
    let shapes = [
        (1, 1, 1), (3, 5, 0), (7, 9, 63), (7, 9, 64), (7, 9, 65), (5, 3, 129),
        (65, 70, 128), (63, 300, 320), (300, 70, 129), (130, 66, 1000), (520, 513, 9),
    ];
    for &(m, n, k) in &shapes {
        let a = rng.vec(m * k);
        let b = rng.vec(k * n);
        let c = matmul(&a, &b, m, n, k);
        for i in 0..m {
            for j in 0..n {
                let want = reference_entry(&a, &b, i, j, n, k);
                assert_eq!(
                    c[i * n + j].to_bits(), want.to_bits(),
                    "shape ({m},{n},{k}) entry ({i},{j}): {} vs {want}", c[i * n + j]
                );
            }
        }
    }
}

#[test]
fn row_bits_independent_of_batch_size() {
    // M3 list. The probe row goes last, so its band position changes with m too.
    let (n, k) = (80, 200);
    let mut rng = SplitMix64(2);
    let row = rng.vec(k);
    let b = rng.vec(k * n);
    let mut first: Option<Vec<u64>> = None;
    for m in [1usize, 8, 63, 64, 65, 256, 1000] {
        let mut a = rng.vec((m - 1) * k);
        a.extend_from_slice(&row);
        let c = matmul(&a, &b, m, n, k);
        let got = bits(&c[(m - 1) * n..m * n]);
        match &first {
            None => first = Some(got),
            Some(f) => assert_eq!(&got, f, "row bits changed at m = {m}"),
        }
    }
}

#[test]
fn column_bits_independent_of_width() {
    let (m, k) = (40, 150);
    let mut rng = SplitMix64(3);
    let a = rng.vec(m * k);
    let col = rng.vec(k);
    let mut first: Option<Vec<u64>> = None;
    for n in [1usize, 63, 64, 65, 300] {
        // Column 0 of B is the probe; the rest is fresh noise each time.
        let mut b = rng.vec(k * n);
        for p in 0..k {
            b[p * n] = col[p];
        }
        let c = matmul(&a, &b, m, n, k);
        let got: Vec<u64> = (0..m).map(|i| c[i * n].to_bits()).collect();
        match &first {
            None => first = Some(got),
            Some(f) => assert_eq!(&got, f, "column bits changed at n = {n}"),
        }
    }
}

#[test]
fn bits_independent_of_threads_and_thermal_mode() {
    // Big enough for the parallel band path when the `parallel` feature is on.
    let (m, n, k) = (700, 90, 260);
    let mut rng = SplitMix64(4);
    let a = rng.vec(m * k);
    let b = rng.vec(k * n);
    runtime_policy::reset();
    let base = bits(&matmul(&a, &b, m, n, k));
    for (mode, threads) in [
        (ThermalMode::Cool, 1usize),
        (ThermalMode::Balanced, 2),
        (ThermalMode::MaxPerf, 0),
        (ThermalMode::MaxPerf, 3),
    ] {
        runtime_policy::set_thermal_mode(mode);
        runtime_policy::set_threads(threads);
        assert_eq!(bits(&matmul(&a, &b, m, n, k)), base, "{mode:?}, threads = {threads}");
    }
    runtime_policy::reset();
}

#[test]
fn bmm_equals_matmul_per_batch() {
    let (bs, m, k, n) = (3, 70, 130, 50);
    let mut rng = SplitMix64(5);
    let a = rng.vec(bs * m * k);
    let b = rng.vec(bs * k * n);
    let ta = Tensor::from_vec(a.clone(), &[bs, m, k]).unwrap();
    let tb = Tensor::from_vec(b.clone(), &[bs, k, n]).unwrap();
    let c = ta.bmm(&tb).unwrap().to_vec();
    for t in 0..bs {
        let want = matmul(&a[t * m * k..(t + 1) * m * k], &b[t * k * n..(t + 1) * k * n], m, n, k);
        assert_eq!(bits(&c[t * m * n..(t + 1) * m * n]), bits(&want), "batch {t}");
    }
}

#[test]
fn fused_kernels_equal_unfused_for_large_shapes() {
    use cjc_runtime::accumulator::{
        fused_matmul_dot_kernel, fused_matmul_matmul_kernel, fused_matmul_norm_kernel,
    };
    let mut rng = SplitMix64(6);

    // matmul(matmul(A, B), C), every dim above the old 64 cut-off.
    let (m, n, k, p) = (66, 130, 70, 65);
    let (a, b, c) = (rng.vec(m * n), rng.vec(n * k), rng.vec(k * p));
    let fused = fused_matmul_matmul_kernel(&a, &b, &c, m, n, k, p);
    let ab = matmul(&a, &b, m, k, n);
    assert_eq!(bits(&fused), bits(&matmul(&ab, &c, m, p, k)));

    // norm(matmul(A, W), 2).
    let (m, k, n) = (65, 129, 70);
    let (a, w) = (rng.vec(m * k), rng.vec(k * n));
    let h = matmul(&a, &w, m, n, k);
    let mut acc = BinnedAccumulatorF64::new();
    for x in &h {
        acc.add(x * x);
    }
    let want = acc.finalize().sqrt();
    assert_eq!(fused_matmul_norm_kernel(&a, &w, 2, m, k, n).to_bits(), want.to_bits());

    // dot(matmul(a_row, W).flatten(), v).
    let (m, n) = (300, 70);
    let (a, w, v) = (rng.vec(m), rng.vec(m * n), rng.vec(n));
    let h = matmul(&a, &w, 1, n, m);
    assert_eq!(fused_matmul_dot_kernel(&a, &w, &v, m, n).to_bits(), binned_dot_f64(&h, &v).to_bits());
}

#[test]
fn matmul_builtin_parity_both_executors() {
    let src = r#"
fn main() {
    let a = Tensor.from_vec([1.5, -2.25, 3.0, 0.125, 4.0, -1.0], [2, 3]);
    let b = Tensor.from_vec([2.0, 0.5, -1.0, 3.0, 0.25, -4.0], [3, 2]);
    let c = matmul(a, b);
    print(c);
}
"#;
    let (program, diags) = cjc_parser::parse_source(src);
    assert!(!diags.has_errors(), "parse errors");
    let mut interp = cjc_eval::Interpreter::new(42);
    interp.exec(&program).expect("eval");
    let (_, exec) = cjc_mir_exec::run_program_with_executor(&program, 42).expect("mir");
    assert_eq!(interp.output, exec.output);
}

/// Oracle (design note, Verification plan): every entry's error against the exact
/// sum of the same rounded products stays inside the D-2 worst-case bound.
///
/// Both sides round each product `a*b` identically (no FMA), so the only difference is
/// the summation. `binned_dot_f64` sums those products exactly and rounds once (error
/// ≤ u·|S|). The fixed-tree sum sends each product through at most
/// h = (min(k, 64) − 1) + ⌈log₂ chunks⌉ roundings, so |C − S| ≤ γ_h · Σ|p|
/// (Higham, Accuracy and Stability, §4.2). Together: |C − ref| ≤ γ_{h+2} · Σ|p|,
/// where the extra two roundings cover the reference and the computed Σ|p|.
#[test]
fn error_within_d2_bound_against_exact_sum() {
    let u = f64::EPSILON / 2.0;
    let gamma = |n: usize| (n as f64 * u) / (1.0 - n as f64 * u);
    let mut rng = SplitMix64(77);
    let mut worst = 0.0f64;
    for &(m, n, k) in &[(5, 7, 1), (9, 11, 64), (8, 9, 65), (6, 5, 1000), (4, 3, 4097)] {
        let a = rng.vec(m * k);
        let b = rng.vec(k * n);
        let c = matmul(&a, &b, m, n, k);
        let chunks = k.div_ceil(K_CHUNK);
        let depth = (usize::BITS - (chunks - 1).leading_zeros()) as usize; // ⌈log₂ chunks⌉
        let h = k.min(K_CHUNK) - 1 + depth;
        for i in 0..m {
            for j in 0..n {
                let row = &a[i * k..(i + 1) * k];
                let col: Vec<f64> = (0..k).map(|p| b[p * n + j]).collect();
                let exact = binned_dot_f64(row, &col);
                let mut abs = BinnedAccumulatorF64::new();
                for p in 0..k {
                    abs.add((row[p] * col[p]).abs());
                }
                let bound = gamma(h + 2) * abs.finalize();
                let err = (c[i * n + j] - exact).abs();
                assert!(
                    err <= bound,
                    "({m},{n},{k}) entry ({i},{j}): |C - exact| = {err:e} > bound {bound:e}"
                );
                if bound > 0.0 {
                    worst = worst.max(err / bound);
                }
            }
        }
    }
    eprintln!("worst error / D-2 bound = {worst:.3e}");
}
