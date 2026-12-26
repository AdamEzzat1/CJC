//! Tensor Tiling — L2-friendly tiled matrix multiplication.
//!
//! Provides a tiled matmul implementation that operates on tiles that fit
//! within the L2 cache, improving locality for large matrices.
//!
//! # Determinism
//!
//! - Tile iteration order is deterministic (row-major over tiles).
//! - The summation within each tile uses the same accumulation order.
//! - Same inputs → bit-identical outputs on the same platform.
//!
//! # Tile Size
//!
//! Default tile size is 64×64 (32 KB per tile at f64, fits in most L2 caches).
//! Configurable via `TiledMatmul::with_tile_size()`.

use crate::tensor_simd;

/// Default tile dimension. 64×64 doubles = 32 KB per tile.
const DEFAULT_TILE_SIZE: usize = 64;

/// Tiled matrix multiplication engine.
pub struct TiledMatmul {
    /// Tile dimension (square tiles).
    pub tile_size: usize,
}

impl TiledMatmul {
    /// Create with default tile size (64).
    pub fn new() -> Self {
        TiledMatmul {
            tile_size: DEFAULT_TILE_SIZE,
        }
    }

    /// Create with a custom tile size.
    pub fn with_tile_size(tile_size: usize) -> Self {
        let ts = if tile_size == 0 { DEFAULT_TILE_SIZE } else { tile_size };
        TiledMatmul { tile_size: ts }
    }

    /// Compute C = A × B.
    ///
    /// - `a`: row-major matrix [m × k]
    /// - `b`: row-major matrix [k × n]
    /// - Returns: row-major matrix [m × n]
    ///
    /// Panics if inner dimensions don't match.
    ///
    /// # Per-element contract (bit-exact)
    ///
    /// Every output element is computed as
    ///
    /// ```text
    /// c = +0.0
    /// for p in 0..k (ascending): c = c + (a[i][p] * b[p][j])   // mul rounded, then add rounded
    /// ```
    ///
    /// with a separate multiply and add (never FMA). Starting at `+0.0` and
    /// adding (rather than starting from the first product) is part of the
    /// contract: it maps a `-0.0` first product to `+0.0`.
    ///
    /// The implementation is a register-blocked GEMM (see [`gemm_blocked`]):
    /// B is packed into `NR`-column panels, and an `MR × NR` block of C is
    /// held in registers across a `KC`-long run of `p` (with AVX2, the last
    /// `n % 4` columns keep using `simd_axpy` so even NaN payloads match the
    /// old kernel; see the comment in `gemm_blocked_with`). Blocking only changes
    /// *when* each element's operations happen, never their order, so the
    /// result is bit-identical to the previous `simd_axpy` tiled loop and
    /// independent of `tile_size` (which no longer affects this method; it is
    /// kept for API compatibility and still drives `matmul_transposed_b`).
    pub fn matmul(
        &self,
        a: &[f64],
        m: usize,
        k: usize,
        b: &[f64],
        n: usize,
    ) -> Vec<f64> {
        assert_eq!(a.len(), m * k, "a dimensions mismatch");
        assert_eq!(b.len(), k * n, "b dimensions mismatch");

        let mut c = vec![0.0f64; m * n];
        gemm_blocked(a, m, k, b, n, &mut c);
        c
    }

    /// Compute C = A × B^T using tiled iteration (useful when B is stored
    /// in row-major but you need A × B^T).
    ///
    /// - `a`: row-major matrix [m × k]
    /// - `b`: row-major matrix [n × k] (transposed: each row of b is a column of B)
    /// - Returns: row-major matrix [m × n]
    pub fn matmul_transposed_b(
        &self,
        a: &[f64],
        m: usize,
        k: usize,
        b: &[f64],
        n: usize,
    ) -> Vec<f64> {
        assert_eq!(a.len(), m * k, "a dimensions mismatch");
        assert_eq!(b.len(), n * k, "b dimensions mismatch (n × k expected)");

        let mut c = vec![0.0f64; m * n];
        let ts = self.tile_size;

        let mut ii = 0;
        while ii < m {
            let i_end = (ii + ts).min(m);
            let mut jj = 0;
            while jj < n {
                let j_end = (jj + ts).min(n);

                for i in ii..i_end {
                    for j in jj..j_end {
                        let mut sum = 0.0f64;
                        for p in 0..k {
                            sum += a[i * k + p] * b[j * k + p];
                        }
                        c[i * n + j] = sum;
                    }
                }

                jj += ts;
            }
            ii += ts;
        }

        c
    }
}

impl Default for TiledMatmul {
    fn default() -> Self {
        Self::new()
    }
}

// ---------------------------------------------------------------------------
// Register-blocked GEMM kernel (roadmap phase C5)
// ---------------------------------------------------------------------------
//
// Loop nest (all orders fixed, nothing depends on thread count or timing):
//
//   for jc in 0..n step NC                      (column block of B / C)
//     for pc in 0..k step KC                    (depth block, ascending)
//       pack B[pc..pc+kc, jc..jc+nc] into NR-wide panels (zero-padded)
//       for ir in 0..m step MR                  (row block of A / C)
//         for jr in 0..nc step NR               (one packed B panel)
//           micro-kernel: load the MR×NR block of C, then for p in 0..kc
//             c[r][j] = c[r][j] + (a[ir+r][pc+p] * bpanel[p][j])
//           store the block back
//
// For a fixed (i, j) the depth blocks are visited in ascending `pc` order and
// each block walks `p` ascending, so the element sees exactly the sequence
// `+0.0, +a0*b0, +a1*b1, ...` — the same sequence the scalar reference and the
// old `simd_axpy` tiled loop produce. Storing C to memory between depth blocks
// is exact (f64 round-trips through memory unchanged). Zero-padded lanes of a
// partial panel, and duplicated A rows of a partial row block, compute values
// that are never written back.
//
// No FMA: the AVX2 path uses `_mm256_mul_pd` then `_mm256_add_pd`, with the
// same operand order as the old kernel (`mul(a_bcast, b)`, `add(c, prod)`);
// the scalar fallback writes `c + a * b`, which Rust never contracts.

/// Rows of C held in registers by the micro-kernel.
const MR: usize = 4;
/// Columns of C held in registers by the micro-kernel (two AVX2 vectors).
const NR: usize = 8;
/// Depth (p) block: one packed B panel is `KC × NR` f64 = 16 KB.
const KC: usize = 256;
/// Column block of B packed at a time: `KC × NC` f64 = 512 KB at most.
const NC: usize = 256;

/// `c[m × n] += a[m × k] · b[k × n]` with the per-element contract described
/// on [`TiledMatmul::matmul`]. `c` must be zero-initialised by the caller for
/// a plain product.
fn gemm_blocked(a: &[f64], m: usize, k: usize, b: &[f64], n: usize, c: &mut [f64]) {
    gemm_blocked_with(a, m, k, b, n, c, tensor_simd::has_avx2());
}

/// [`gemm_blocked`] with an explicit kernel choice, so tests can run the
/// portable kernel on AVX2 machines too.
fn gemm_blocked_with(
    a: &[f64],
    m: usize,
    k: usize,
    b: &[f64],
    n: usize,
    c: &mut [f64],
    use_avx2: bool,
) {
    debug_assert_eq!(a.len(), m * k);
    debug_assert_eq!(b.len(), k * n);
    debug_assert_eq!(c.len(), m * n);
    if m == 0 || n == 0 || k == 0 {
        return;
    }

    // NaN-bit fidelity with the pre-C5 kernel. That kernel ran
    // `simd_axpy` over 64-wide column tiles; with AVX2, `simd_axpy` handles
    // the first `4 * floor(len / 4)` columns of a tile in vector lanes and
    // the rest in its scalar tail. Since 64 is a multiple of 4, that scalar
    // tail is exactly the last `n % 4` columns of C. Values are identical
    // either way; only the NaN chosen when *both* operands of an add are NaN
    // (default NaN vs input NaN) can depend on the compiled instruction
    // sequence. So with AVX2 those columns still go through `simd_axpy`
    // itself (same compiled code as before, `p` ascending), and the blocked
    // kernel covers the rest. Without AVX2 the old kernel was all scalar and
    // so is the blocked kernel.
    let n_main = if use_avx2 { n - n % 4 } else { n };
    if n_main < n {
        let tail = n - n_main;
        for i in 0..m {
            let c_row = &mut c[i * n + n_main..i * n + n];
            for p in 0..k {
                let b_row = &b[p * n + n_main..p * n + n];
                tensor_simd::simd_axpy(c_row, b_row, a[i * k + p], tail);
            }
        }
    }
    if n_main == 0 {
        return;
    }

    let kc_max = KC.min(k);
    let nc_max = NC.min(n_main);
    let panels_max = (nc_max + NR - 1) / NR;
    let mut bpack = vec![0.0f64; panels_max * kc_max * NR];

    let mut jc = 0;
    while jc < n_main {
        let nc = NC.min(n_main - jc);
        let panels = (nc + NR - 1) / NR;
        let mut pc = 0;
        while pc < k {
            let kc = KC.min(k - pc);
            pack_b(b, n, pc, kc, jc, nc, &mut bpack);

            let mut ir = 0;
            while ir < m {
                let mr = MR.min(m - ir);
                // Row offsets of A for this row block; rows past `m` reuse
                // the first row (their results are discarded).
                let mut a_off = [0usize; MR];
                for r in 0..MR {
                    let row = if r < mr { ir + r } else { ir };
                    a_off[r] = row * k + pc;
                }

                for panel in 0..panels {
                    let j0 = jc + panel * NR;
                    let nr = NR.min(n_main - j0);
                    let bp = &bpack[panel * kc * NR..(panel + 1) * kc * NR];

                    if mr == MR && nr == NR {
                        micro_kernel(use_avx2, kc, a, &a_off, bp, c, ir * n + j0, n);
                    } else {
                        // Partial block: run the full kernel on a local tile.
                        let mut tile = [0.0f64; MR * NR];
                        for r in 0..mr {
                            let src = (ir + r) * n + j0;
                            tile[r * NR..r * NR + nr].copy_from_slice(&c[src..src + nr]);
                        }
                        micro_kernel(use_avx2, kc, a, &a_off, bp, &mut tile, 0, NR);
                        for r in 0..mr {
                            let dst = (ir + r) * n + j0;
                            c[dst..dst + nr].copy_from_slice(&tile[r * NR..r * NR + nr]);
                        }
                    }
                }
                ir += MR;
            }
            pc += KC;
        }
        jc += NC;
    }
}

/// Pack `b[pc..pc+kc, jc..jc+nc]` into `ceil(nc / NR)` panels, each `kc × NR`
/// row-major, zero-padding the last panel's missing columns.
fn pack_b(b: &[f64], n: usize, pc: usize, kc: usize, jc: usize, nc: usize, bpack: &mut [f64]) {
    let panels = (nc + NR - 1) / NR;
    for panel in 0..panels {
        let j0 = jc + panel * NR;
        let nr = NR.min(jc + nc - j0);
        let dst_panel = &mut bpack[panel * kc * NR..(panel + 1) * kc * NR];
        for p in 0..kc {
            let src = (pc + p) * n + j0;
            let dst = &mut dst_panel[p * NR..(p + 1) * NR];
            dst[..nr].copy_from_slice(&b[src..src + nr]);
            for v in &mut dst[nr..] {
                *v = 0.0;
            }
        }
    }
}

/// `MR × NR` block update: `c[r][j] = c[r][j] + a[r][p] * bp[p][j]` for
/// `p in 0..kc`, rows of C at `c[c_off + r * ldc ..]`.
#[inline]
#[allow(clippy::too_many_arguments)]
fn micro_kernel(
    use_avx2: bool,
    kc: usize,
    a: &[f64],
    a_off: &[usize; MR],
    bp: &[f64],
    c: &mut [f64],
    c_off: usize,
    ldc: usize,
) {
    // Bounds are established once here so both kernels can index freely.
    for &off in a_off.iter() {
        assert!(off + kc <= a.len());
    }
    assert!(bp.len() >= kc * NR);
    assert!(c_off + (MR - 1) * ldc + NR <= c.len());

    #[cfg(target_arch = "x86_64")]
    {
        if use_avx2 {
            // SAFETY: AVX2 support was checked at runtime by the caller
            // (`tensor_simd::has_avx2`), and every pointer offset used by the
            // kernel is within the bounds asserted above.
            unsafe { micro_kernel_avx2(kc, a, a_off, bp, c, c_off, ldc) };
            return;
        }
    }
    let _ = use_avx2;
    micro_kernel_scalar(kc, a, a_off, bp, c, c_off, ldc);
}

/// Portable micro-kernel. Same per-element operation order as the AVX2 one.
#[inline]
fn micro_kernel_scalar(
    kc: usize,
    a: &[f64],
    a_off: &[usize; MR],
    bp: &[f64],
    c: &mut [f64],
    c_off: usize,
    ldc: usize,
) {
    let mut acc = [[0.0f64; NR]; MR];
    for r in 0..MR {
        let row = c_off + r * ldc;
        acc[r].copy_from_slice(&c[row..row + NR]);
    }
    for p in 0..kc {
        let b_row = &bp[p * NR..(p + 1) * NR];
        for r in 0..MR {
            let a_rp = a[a_off[r] + p];
            for j in 0..NR {
                // Separate mul + add; Rust never fuses these into an FMA.
                // Same expression shape as the old `simd_axpy` scalar
                // fallback (`c[j] += scalar * b[j]`).
                acc[r][j] += a_rp * b_row[j];
            }
        }
    }
    for r in 0..MR {
        let row = c_off + r * ldc;
        c[row..row + NR].copy_from_slice(&acc[r]);
    }
}

/// AVX2 micro-kernel: a 4 × 8 block of C lives in eight `__m256d` registers
/// for the whole depth block. Multiply and add are separate instructions
/// (`vmulpd`, `vaddpd`) — never `vfmadd*` — so each lane rounds exactly like
/// the scalar `c + a * b`.
///
/// # Safety
///
/// The CPU must support AVX2, and the bounds asserted in [`micro_kernel`]
/// must hold.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn micro_kernel_avx2(
    kc: usize,
    a: &[f64],
    a_off: &[usize; MR],
    bp: &[f64],
    c: &mut [f64],
    c_off: usize,
    ldc: usize,
) {
    use std::arch::x86_64::*;
    const _: () = assert!(MR == 4 && NR == 8);

    let cp = c.as_mut_ptr().add(c_off);
    let a0 = a.as_ptr().add(a_off[0]);
    let a1 = a.as_ptr().add(a_off[1]);
    let a2 = a.as_ptr().add(a_off[2]);
    let a3 = a.as_ptr().add(a_off[3]);
    let bptr = bp.as_ptr();

    let mut c00 = _mm256_loadu_pd(cp);
    let mut c01 = _mm256_loadu_pd(cp.add(4));
    let mut c10 = _mm256_loadu_pd(cp.add(ldc));
    let mut c11 = _mm256_loadu_pd(cp.add(ldc + 4));
    let mut c20 = _mm256_loadu_pd(cp.add(2 * ldc));
    let mut c21 = _mm256_loadu_pd(cp.add(2 * ldc + 4));
    let mut c30 = _mm256_loadu_pd(cp.add(3 * ldc));
    let mut c31 = _mm256_loadu_pd(cp.add(3 * ldc + 4));

    for p in 0..kc {
        let b0 = _mm256_loadu_pd(bptr.add(p * NR));
        let b1 = _mm256_loadu_pd(bptr.add(p * NR + 4));

        let av = _mm256_set1_pd(*a0.add(p));
        c00 = _mm256_add_pd(c00, _mm256_mul_pd(av, b0));
        c01 = _mm256_add_pd(c01, _mm256_mul_pd(av, b1));
        let av = _mm256_set1_pd(*a1.add(p));
        c10 = _mm256_add_pd(c10, _mm256_mul_pd(av, b0));
        c11 = _mm256_add_pd(c11, _mm256_mul_pd(av, b1));
        let av = _mm256_set1_pd(*a2.add(p));
        c20 = _mm256_add_pd(c20, _mm256_mul_pd(av, b0));
        c21 = _mm256_add_pd(c21, _mm256_mul_pd(av, b1));
        let av = _mm256_set1_pd(*a3.add(p));
        c30 = _mm256_add_pd(c30, _mm256_mul_pd(av, b0));
        c31 = _mm256_add_pd(c31, _mm256_mul_pd(av, b1));
    }

    _mm256_storeu_pd(cp, c00);
    _mm256_storeu_pd(cp.add(4), c01);
    _mm256_storeu_pd(cp.add(ldc), c10);
    _mm256_storeu_pd(cp.add(ldc + 4), c11);
    _mm256_storeu_pd(cp.add(2 * ldc), c20);
    _mm256_storeu_pd(cp.add(2 * ldc + 4), c21);
    _mm256_storeu_pd(cp.add(3 * ldc), c30);
    _mm256_storeu_pd(cp.add(3 * ldc + 4), c31);
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_tiled_matmul_2x2() {
        let engine = TiledMatmul::new();
        // [1 2] × [5 6] = [19 22]
        // [3 4]   [7 8]   [43 50]
        let a = vec![1.0, 2.0, 3.0, 4.0];
        let b = vec![5.0, 6.0, 7.0, 8.0];
        let c = engine.matmul(&a, 2, 2, &b, 2);
        assert_eq!(c, vec![19.0, 22.0, 43.0, 50.0]);
    }

    #[test]
    fn test_tiled_matmul_nonsquare() {
        let engine = TiledMatmul::new();
        // [2 3] × [1 0] = [2+12 0+15]   = [14 15]
        //         [4 5]
        let a = vec![2.0, 3.0];
        let b = vec![1.0, 0.0, 4.0, 5.0];
        let c = engine.matmul(&a, 1, 2, &b, 2);
        assert_eq!(c, vec![14.0, 15.0]);
    }

    #[test]
    fn test_tiled_matmul_identity() {
        let engine = TiledMatmul::new();
        let a = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0];
        let eye = vec![1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
        let c = engine.matmul(&a, 3, 3, &eye, 3);
        assert_eq!(c, a);
    }

    #[test]
    fn test_tiled_with_small_tile() {
        // Use tile_size=2 to force tiling on a 4×4 matrix.
        let engine = TiledMatmul::with_tile_size(2);
        let a = vec![
            1.0, 2.0, 3.0, 4.0,
            5.0, 6.0, 7.0, 8.0,
            9.0, 10.0, 11.0, 12.0,
            13.0, 14.0, 15.0, 16.0,
        ];
        let b = vec![
            1.0, 0.0, 0.0, 0.0,
            0.0, 1.0, 0.0, 0.0,
            0.0, 0.0, 1.0, 0.0,
            0.0, 0.0, 0.0, 1.0,
        ];
        let c = engine.matmul(&a, 4, 4, &b, 4);
        assert_eq!(c, a, "A × I = A with tiling");
    }

    #[test]
    fn test_tiled_deterministic() {
        let e1 = TiledMatmul::with_tile_size(3);
        let e2 = TiledMatmul::with_tile_size(3);

        let a: Vec<f64> = (0..25).map(|i| i as f64 * 0.1).collect();
        let b: Vec<f64> = (0..25).map(|i| (25 - i) as f64 * 0.1).collect();

        let c1 = e1.matmul(&a, 5, 5, &b, 5);
        let c2 = e2.matmul(&a, 5, 5, &b, 5);

        assert_eq!(c1, c2, "deterministic tiled matmul");
    }

    #[test]
    fn test_tiled_matches_naive() {
        let engine = TiledMatmul::with_tile_size(2);
        let a = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        let b = vec![7.0, 8.0, 9.0, 10.0, 11.0, 12.0];

        let tiled = engine.matmul(&a, 2, 3, &b, 2);

        // Naive computation.
        let expected = naive_matmul(&a, 2, 3, &b, 2);

        for (i, (t, e)) in tiled.iter().zip(expected.iter()).enumerate() {
            assert!(
                (t - e).abs() < 1e-12,
                "mismatch at index {i}: tiled={t}, naive={e}"
            );
        }
    }

    #[test]
    fn test_transposed_b_matmul() {
        let engine = TiledMatmul::new();
        // A = [1 2]   B^T stored as [5 7] (row 0 of B^T = col 0 of B)
        //     [3 4]                  [6 8] (row 1 of B^T = col 1 of B)
        // A × B = A × (B^T)^T
        // where B^T is [5 7; 6 8], so B = [5 6; 7 8]
        // A × B = [1*5+2*7  1*6+2*8] = [19 22]
        //         [3*5+4*7  3*6+4*8]   [43 50]
        let a = vec![1.0, 2.0, 3.0, 4.0];
        let bt = vec![5.0, 7.0, 6.0, 8.0]; // B transposed, stored [n × k]
        let c = engine.matmul_transposed_b(&a, 2, 2, &bt, 2);
        assert_eq!(c, vec![19.0, 22.0, 43.0, 50.0]);
    }

    #[test]
    fn test_large_tiled_correctness() {
        // 32×32 matrix multiplication with tile_size=8.
        let engine = TiledMatmul::with_tile_size(8);
        let n = 32;
        let a: Vec<f64> = (0..n * n).map(|i| (i as f64) * 0.01).collect();
        let b: Vec<f64> = (0..n * n).map(|i| ((n * n - i) as f64) * 0.01).collect();

        let tiled = engine.matmul(&a, n, n, &b, n);
        let naive = naive_matmul(&a, n, n, &b, n);

        for (i, (t, e)) in tiled.iter().zip(naive.iter()).enumerate() {
            assert!(
                (t - e).abs() < 1e-8,
                "mismatch at [{}, {}]: tiled={t}, naive={e}",
                i / n,
                i % n
            );
        }
    }

    /// The C5 per-element contract: +0.0 start, p ascending, mul then add.
    fn contract_matmul(a: &[f64], m: usize, k: usize, b: &[f64], n: usize) -> Vec<f64> {
        let mut c = vec![0.0f64; m * n];
        for i in 0..m {
            for j in 0..n {
                let mut acc = 0.0f64;
                for p in 0..k {
                    acc = acc + a[i * k + p] * b[p * n + j];
                }
                c[i * n + j] = acc;
            }
        }
        c
    }

    #[test]
    fn test_scalar_and_avx2_kernels_match_contract() {
        // Exercises both kernels regardless of the host CPU (the AVX2 one
        // only when the CPU has it), over shapes that hit full blocks,
        // partial row/column blocks and several depth (KC) and column (NC)
        // blocks. Non-NaN bits must match exactly; inputs avoid NaN/inf here
        // (those are covered in tests/test_matmul_kernel_bits.rs).
        let mut s = 0x1234_5678_9abc_def0u64;
        let mut next = move || {
            s = s.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = s;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^= z >> 31;
            match z % 16 {
                0 => -0.0,
                1 => 0.0,
                2 => ((z >> 11) as f64) * 1e-320,
                _ => ((z >> 11) as f64) / (1u64 << 52) as f64 - 1.0,
            }
        };
        let shapes = [
            (1, 1, 1),
            (4, 8, 1),
            (5, 9, 3),
            (3, 7, 300),   // two depth blocks
            (9, 270, 17),  // two column blocks, partial panel
            (13, 16, 513), // three depth blocks
            (8, 264, 260),
        ];
        let kernels: &[bool] = if tensor_simd::has_avx2() { &[false, true] } else { &[false] };
        for &(m, n, k) in shapes.iter() {
            let a: Vec<f64> = (0..m * k).map(|_| next()).collect();
            let b: Vec<f64> = (0..k * n).map(|_| next()).collect();
            let want = contract_matmul(&a, m, k, &b, n);
            for &avx in kernels {
                let mut c = vec![0.0f64; m * n];
                gemm_blocked_with(&a, m, k, &b, n, &mut c, avx);
                for (idx, (g, w)) in c.iter().zip(want.iter()).enumerate() {
                    assert_eq!(
                        g.to_bits(),
                        w.to_bits(),
                        "avx2={avx} {m}x{k}·{k}x{n} element {idx}: {g:e} vs {w:e}"
                    );
                }
            }
        }
    }

    /// Naive O(n³) matmul for verification.
    fn naive_matmul(a: &[f64], m: usize, k: usize, b: &[f64], n: usize) -> Vec<f64> {
        let mut c = vec![0.0f64; m * n];
        for i in 0..m {
            for j in 0..n {
                let mut sum = 0.0;
                for p in 0..k {
                    sum += a[i * k + p] * b[p * n + j];
                }
                c[i * n + j] = sum;
            }
        }
        c
    }
}
