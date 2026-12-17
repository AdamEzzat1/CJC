//! Kernel population. `c0` is the library champion; everything else must give its bits.
//! `c0copy` is a verbatim copy of the library kernel (5d90c7c) and the parent of mutations.
#![allow(clippy::too_many_arguments, dead_code)]
use cjc_runtime::fixed_tree::{self, K_CHUNK};

pub type Kernel = fn(&[f64], &[f64], usize, usize, usize) -> Vec<f64>;

/// (name, serial kernel, band rows for threaded cases)
pub static VARIANTS: &[(&str, Kernel, usize)] = &[
    ("c0", fixed_tree::matmul_fixed_tree, 32),
    // A/A control: the champion again. Always run; a non-noise verdict voids the case.
    ("c0-aa", fixed_tree::matmul_fixed_tree, 32),
    ("c0copy", c0copy, 32),
    // generation 1: kernel genes (single thread)
    ("g1-unroll2", g1_unroll2, 32),
    ("g2-z8x8", g2_z8x8, 32),
    ("g3-resident", g3_resident::<true>, 32),
    ("g4-res-nopk", g3_resident::<false>, 32),
    // generation 1: thread genes (library kernel, other band heights)
    ("c0-b16", fixed_tree::matmul_fixed_tree, 16),
    ("c0-b64", fixed_tree::matmul_fixed_tree, 64),
    // generation 2: tree merges fused into the 4x16 kernel epilogue
    ("g5-fused", g5_fused, 32),
    // generation 3: shape-gated hybrid -- resident kernel for 2..=4 chunks, c0 otherwise;
    // ragged strips through the library kernel (exact: rows and columns are independent)
    ("h1-hybrid", h1_hybrid, 32),
    // gate-width genes for h1: MAXC chunks (B panel MAXC * 8 KB; L1d here is 48 KB)
    ("h1-c3", h1_gated::<3>, 32),
    ("h1-c8", h1_gated::<8>, 32),
    // probe (not a candidate): the library call wrapped like Tensor::matmul + the bench:
    // copy both inputs, call, copy the result out. Measures the API's copy/alloc cost.
    ("api-sim", api_sim, 32),
    // generation 4: masked AVX-512 edges (column remainder) + 1..3-row kernels (row remainder)
    ("g6-masked", g6_masked, 32),
    // generation 5: crossover h1 x g6 -- resident interior for 2..=4 chunks, g6 elsewhere and for strips
    ("h2-h1xg6", h2_cross, 32),
];

const TILE: usize = 64;
const MAX_LEVELS: usize = usize::BITS as usize + 1;

// ============================================================ c0copy (verbatim)
type Chunk = unsafe fn(&[f64], usize, usize, usize, usize, usize, &[f64], usize, usize, Dst<'_>, usize);

fn c0copy(a: &[f64], b: &[f64], m: usize, n: usize, k: usize) -> Vec<f64> {
    let mut c = vec![0.0f64; m * n];
    if m == 0 || n == 0 || k == 0 { return c; }
    matmul_band(a, b, &mut c, 0, m, n, k, Isa::detect());
    c
}

fn g1_unroll2(a: &[f64], b: &[f64], m: usize, n: usize, k: usize) -> Vec<f64> {
    with_chunk(a, b, m, n, k, x86::chunk_4x16_u2)
}
fn g2_z8x8(a: &[f64], b: &[f64], m: usize, n: usize, k: usize) -> Vec<f64> {
    with_chunk(a, b, m, n, k, x86::chunk_8x8)
}

/// The c0 driver with a fixed chunk kernel (AVX-512 machines only; the gate checks bits).
fn with_chunk(a: &[f64], b: &[f64], m: usize, n: usize, k: usize, f: Chunk) -> Vec<f64> {
    let mut c = vec![0.0f64; m * n];
    if m == 0 || n == 0 || k == 0 { return c; }
    band_generic(a, b, &mut c, 0, m, n, k, f);
    c
}

/// Vector instruction set used for chunk sums. Chosen once per call.
#[derive(Clone, Copy)]
enum Isa {
    Scalar,
    #[cfg(target_arch = "x86_64")]
    Avx2,
    #[cfg(target_arch = "x86_64")]
    Avx512,
}

impl Isa {
    fn detect() -> Isa {
        #[cfg(target_arch = "x86_64")]
        {
            if std::is_x86_feature_detected!("avx512f") && std::is_x86_feature_detected!("avx2") {
                return Isa::Avx512;
            }
            if std::is_x86_feature_detected!("avx2") {
                return Isa::Avx2;
            }
        }
        Isa::Scalar
    }
}

/// Where a chunk's sums go: `buf[off + r*stride + j]` for row r, column j.
struct Dst<'a> {
    buf: &'a mut [f64],
    off: usize,
    stride: usize,
}

/// Fill `c_band` (`rows × n`) with rows `i0 .. i0 + rows` of `A × B`.
#[allow(clippy::too_many_arguments)]
fn matmul_band(
    a: &[f64], b: &[f64], c_band: &mut [f64],
    i0: usize, rows: usize, n: usize, k: usize, isa: Isa,
) {
    let chunks = k.div_ceil(K_CHUNK);
    // One chunk: its sum is the entry, so write straight into C (already 0.0).
    let direct = chunks == 1;
    let levels = (usize::BITS - chunks.leading_zeros()) as usize + 1;
    let (tr, tc) = (TILE.min(rows), TILE.min(n));
    // Stack level l, row r, column j lives at (l*tr + r)*tc + j. Every row of a
    // tile walks the same chunk sequence, so one stack length serves the tile.
    let mut stacks = if direct { Vec::new() } else { vec![0.0f64; levels * tr * tc] };
    let mut sizes = [0usize; MAX_LEVELS];

    let mut ii = 0;
    while ii < rows {
        let ie = (ii + TILE).min(rows);
        let tile_rows = ie - ii;
        let mut jj = 0;
        while jj < n {
            let je = (jj + TILE).min(n);
            let w = je - jj;
            let mut len = 0usize;
            for ch in 0..chunks {
                let p0 = ch * K_CHUNK;
                let p1 = (p0 + K_CHUNK).min(k);
                let dst = if direct {
                    Dst { buf: &mut *c_band, off: ii * n + jj, stride: n }
                } else {
                    Dst { buf: &mut stacks, off: len * tr * tc, stride: tc }
                };
                chunk_sums(isa, a, k, i0 + ii, tile_rows, p0, p1, b, p0 * n + jj, n, dst, w);
                if direct {
                    continue;
                }
                sizes[len] = 1;
                len += 1;
                // Merge the top two while they hold equal-sized blocks.
                while len >= 2 && sizes[len - 1] == sizes[len - 2] {
                    add_level(&mut stacks, len - 2, tr, tc, tile_rows, w);
                    sizes[len - 2] *= 2;
                    len -= 1;
                }
            }
            if !direct {
                // Fold from the top: level[idx] = level[idx] + (everything above it).
                for idx in (0..len - 1).rev() {
                    add_level(&mut stacks, idx, tr, tc, tile_rows, w);
                }
                for r in 0..tile_rows {
                    c_band[(ii + r) * n + jj..(ii + r) * n + je]
                        .copy_from_slice(&stacks[r * tc..r * tc + w]);
                }
            }
            jj += TILE;
        }
        ii += TILE;
    }
}

/// `level[lo] += level[lo + 1]` for the tile's `rows × w` entries.
#[inline]
fn add_level(stacks: &mut [f64], lo: usize, tr: usize, tc: usize, rows: usize, w: usize) {
    let (low, high) = stacks.split_at_mut((lo + 1) * tr * tc);
    let low = &mut low[lo * tr * tc..];
    for r in 0..rows {
        for (d, s) in low[r * tc..r * tc + w].iter_mut().zip(&high[r * tc..r * tc + w]) {
            *d += *s;
        }
    }
}

/// One chunk for a `rows × w` block: `dst[r][j] = Σ_{p0≤p<p1} a[i0+r, p] * b[p, j]`,
/// p ascending, from `0.0`, separate multiply and add. `b` element (p, j) is at
/// `boff + (p - p0) * bs + j`.
#[allow(clippy::too_many_arguments)]
#[inline]
fn chunk_sums(
    isa: Isa, a: &[f64], k: usize, i0: usize, rows: usize, p0: usize, p1: usize,
    b: &[f64], boff: usize, bs: usize, dst: Dst<'_>, w: usize,
) {
    match isa {
        Isa::Scalar => chunk_scalar(a, k, i0, rows, p0, p1, b, boff, bs, dst, w),
        // SAFETY: the variant was chosen by runtime feature detection.
        #[cfg(target_arch = "x86_64")]
        Isa::Avx2 => unsafe { x86::chunk_4x8(a, k, i0, rows, p0, p1, b, boff, bs, dst, w) },
        #[cfg(target_arch = "x86_64")]
        Isa::Avx512 => unsafe { x86::chunk_4x16(a, k, i0, rows, p0, p1, b, boff, bs, dst, w) },
    }
}

#[allow(clippy::too_many_arguments)]
fn chunk_scalar(
    a: &[f64], k: usize, i0: usize, rows: usize, p0: usize, p1: usize,
    b: &[f64], boff: usize, bs: usize, dst: Dst<'_>, w: usize,
) {
    for r in 0..rows {
        let row = &mut dst.buf[dst.off + r * dst.stride..dst.off + r * dst.stride + w];
        row.fill(0.0);
        for p in p0..p1 {
            let s = a[(i0 + r) * k + p];
            let br = &b[boff + (p - p0) * bs..boff + (p - p0) * bs + w];
            for (d, x) in row.iter_mut().zip(br) {
                *d += s * *x;
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
mod x86 {
    //! Register-blocked chunk kernels. A block of C stays in vector registers for
    //! the whole chunk, so each product costs one broadcast-multiply and one add,
    //! with no load or store of C. Accumulators start at `setzero` (not at the
    //! first product), so `0.0 + (-0.0) = +0.0` exactly as in the scalar loop.
    use super::{chunk_scalar, Dst};
    #[allow(unused_imports)]
    use super::K_CHUNK;
    use std::arch::x86_64::*;

    /// AVX2: 4 rows × 8 columns (8 ymm accumulators). Leftover rows and columns
    /// go to the scalar loop.
    #[target_feature(enable = "avx2")]
    #[allow(clippy::too_many_arguments)]
    pub(super) unsafe fn chunk_4x8(
        a: &[f64], k: usize, i0: usize, rows: usize, p0: usize, p1: usize,
        b: &[f64], boff: usize, bs: usize, dst: Dst<'_>, w: usize,
    ) {
        let rd = rows - rows % 4;
        let cd = w - w % 8;
        debug_assert!(dst.buf.len() >= dst.off + (rows.max(1) - 1) * dst.stride + w);
        let (ap, bp, dp) = (a.as_ptr(), b.as_ptr(), dst.buf.as_mut_ptr());
        let mut r = 0;
        while r < rd {
            let mut j = 0;
            while j < cd {
                let mut acc = [[_mm256_setzero_pd(); 2]; 4];
                for p in p0..p1 {
                    let bq = bp.add(boff + (p - p0) * bs + j);
                    let b0 = _mm256_loadu_pd(bq);
                    let b1 = _mm256_loadu_pd(bq.add(4));
                    for (rr, acc_r) in acc.iter_mut().enumerate() {
                        let x = _mm256_set1_pd(*ap.add((i0 + r + rr) * k + p));
                        acc_r[0] = _mm256_add_pd(acc_r[0], _mm256_mul_pd(x, b0));
                        acc_r[1] = _mm256_add_pd(acc_r[1], _mm256_mul_pd(x, b1));
                    }
                }
                for (rr, acc_r) in acc.iter().enumerate() {
                    let d = dp.add(dst.off + (r + rr) * dst.stride + j);
                    _mm256_storeu_pd(d, acc_r[0]);
                    _mm256_storeu_pd(d.add(4), acc_r[1]);
                }
                j += 8;
            }
            r += 4;
        }
        edges(a, k, i0, rows, p0, p1, b, boff, bs, dst, w, rd, cd);
    }

    /// AVX-512: 4 rows × 16 columns (8 zmm accumulators). Leftover columns and
    /// rows go to the AVX2 kernel (which hands its own leftovers to scalar).
    #[target_feature(enable = "avx512f,avx2")]
    #[allow(clippy::too_many_arguments)]
    pub(super) unsafe fn chunk_4x16(
        a: &[f64], k: usize, i0: usize, rows: usize, p0: usize, p1: usize,
        b: &[f64], boff: usize, bs: usize, dst: Dst<'_>, w: usize,
    ) {
        let rd = rows - rows % 4;
        let cd = w - w % 16;
        debug_assert!(dst.buf.len() >= dst.off + (rows.max(1) - 1) * dst.stride + w);
        let (ap, bp, dp) = (a.as_ptr(), b.as_ptr(), dst.buf.as_mut_ptr());
        let mut r = 0;
        while r < rd {
            let mut j = 0;
            while j < cd {
                let mut acc = [[_mm512_setzero_pd(); 2]; 4];
                for p in p0..p1 {
                    let bq = bp.add(boff + (p - p0) * bs + j);
                    let b0 = _mm512_loadu_pd(bq);
                    let b1 = _mm512_loadu_pd(bq.add(8));
                    for (rr, acc_r) in acc.iter_mut().enumerate() {
                        let x = _mm512_set1_pd(*ap.add((i0 + r + rr) * k + p));
                        acc_r[0] = _mm512_add_pd(acc_r[0], _mm512_mul_pd(x, b0));
                        acc_r[1] = _mm512_add_pd(acc_r[1], _mm512_mul_pd(x, b1));
                    }
                }
                for (rr, acc_r) in acc.iter().enumerate() {
                    let d = dp.add(dst.off + (r + rr) * dst.stride + j);
                    _mm512_storeu_pd(d, acc_r[0]);
                    _mm512_storeu_pd(d.add(8), acc_r[1]);
                }
                j += 16;
            }
            r += 4;
        }
        // Right strip of the blocked rows, then the leftover rows, through AVX2.
        if cd < w && rd > 0 {
            let strip = Dst { buf: &mut *dst.buf, off: dst.off + cd, stride: dst.stride };
            chunk_4x8(a, k, i0, rd, p0, p1, b, boff + cd, bs, strip, w - cd);
        }
        if rd < rows {
            let rest = Dst { buf: dst.buf, off: dst.off + rd * dst.stride, stride: dst.stride };
            chunk_4x8(a, k, i0 + rd, rows - rd, p0, p1, b, boff, bs, rest, w);
        }
    }

    /// Scalar edges of the 4×8 kernel: columns `cd..w` of rows `0..rd`, then rows
    /// `rd..rows` in full.
    #[allow(clippy::too_many_arguments)]
    unsafe fn edges(
        a: &[f64], k: usize, i0: usize, rows: usize, p0: usize, p1: usize,
        b: &[f64], boff: usize, bs: usize, dst: Dst<'_>, w: usize, rd: usize, cd: usize,
    ) {
        if cd < w && rd > 0 {
            let strip = Dst { buf: &mut *dst.buf, off: dst.off + cd, stride: dst.stride };
            chunk_scalar(a, k, i0, rd, p0, p1, b, boff + cd, bs, strip, w - cd);
        }
        if rd < rows {
            let rest = Dst { buf: dst.buf, off: dst.off + rd * dst.stride, stride: dst.stride };
            chunk_scalar(a, k, i0 + rd, rows - rd, p0, p1, b, boff, bs, rest, w);
        }
    }
    /// g1: chunk_4x16 with the p loop unrolled by 2 (same per-accumulator order).
    #[target_feature(enable = "avx512f,avx2")]
    pub(super) unsafe fn chunk_4x16_u2(
        a: &[f64], k: usize, i0: usize, rows: usize, p0: usize, p1: usize,
        b: &[f64], boff: usize, bs: usize, dst: Dst<'_>, w: usize,
    ) {
        let rd = rows - rows % 4;
        let cd = w - w % 16;
        let (ap, bp, dp) = (a.as_ptr(), b.as_ptr(), dst.buf.as_mut_ptr());
        let mut r = 0;
        while r < rd {
            let mut j = 0;
            while j < cd {
                let mut acc = [[_mm512_setzero_pd(); 2]; 4];
                let mut p = p0;
                while p + 2 <= p1 {
                    for q in [p, p + 1] {
                        let bq = bp.add(boff + (q - p0) * bs + j);
                        let b0 = _mm512_loadu_pd(bq);
                        let b1 = _mm512_loadu_pd(bq.add(8));
                        for (rr, acc_r) in acc.iter_mut().enumerate() {
                            let x = _mm512_set1_pd(*ap.add((i0 + r + rr) * k + q));
                            acc_r[0] = _mm512_add_pd(acc_r[0], _mm512_mul_pd(x, b0));
                            acc_r[1] = _mm512_add_pd(acc_r[1], _mm512_mul_pd(x, b1));
                        }
                    }
                    p += 2;
                }
                if p < p1 {
                    let bq = bp.add(boff + (p - p0) * bs + j);
                    let b0 = _mm512_loadu_pd(bq);
                    let b1 = _mm512_loadu_pd(bq.add(8));
                    for (rr, acc_r) in acc.iter_mut().enumerate() {
                        let x = _mm512_set1_pd(*ap.add((i0 + r + rr) * k + p));
                        acc_r[0] = _mm512_add_pd(acc_r[0], _mm512_mul_pd(x, b0));
                        acc_r[1] = _mm512_add_pd(acc_r[1], _mm512_mul_pd(x, b1));
                    }
                }
                for (rr, acc_r) in acc.iter().enumerate() {
                    let d = dp.add(dst.off + (r + rr) * dst.stride + j);
                    _mm512_storeu_pd(d, acc_r[0]);
                    _mm512_storeu_pd(d.add(8), acc_r[1]);
                }
                j += 16;
            }
            r += 4;
        }
        if cd < w && rd > 0 {
            let strip = Dst { buf: &mut *dst.buf, off: dst.off + cd, stride: dst.stride };
            chunk_4x8(a, k, i0, rd, p0, p1, b, boff + cd, bs, strip, w - cd);
        }
        if rd < rows {
            let rest = Dst { buf: dst.buf, off: dst.off + rd * dst.stride, stride: dst.stride };
            chunk_4x8(a, k, i0 + rd, rows - rd, p0, p1, b, boff, bs, rest, w);
        }
    }

    /// g2: 8 rows x 8 columns (one zmm per row): 1 B load, 8 broadcasts per p.
    #[target_feature(enable = "avx512f,avx2")]
    pub(super) unsafe fn chunk_8x8(
        a: &[f64], k: usize, i0: usize, rows: usize, p0: usize, p1: usize,
        b: &[f64], boff: usize, bs: usize, dst: Dst<'_>, w: usize,
    ) {
        let rd = rows - rows % 8;
        let cd = w - w % 8;
        let (ap, bp, dp) = (a.as_ptr(), b.as_ptr(), dst.buf.as_mut_ptr());
        let mut r = 0;
        while r < rd {
            let mut j = 0;
            while j < cd {
                let mut acc = [_mm512_setzero_pd(); 8];
                for p in p0..p1 {
                    let b0 = _mm512_loadu_pd(bp.add(boff + (p - p0) * bs + j));
                    for (rr, acc_r) in acc.iter_mut().enumerate() {
                        let x = _mm512_set1_pd(*ap.add((i0 + r + rr) * k + p));
                        *acc_r = _mm512_add_pd(*acc_r, _mm512_mul_pd(x, b0));
                    }
                }
                for (rr, acc_r) in acc.iter().enumerate() {
                    _mm512_storeu_pd(dp.add(dst.off + (r + rr) * dst.stride + j), *acc_r);
                }
                j += 8;
            }
            r += 8;
        }
        if cd < w && rd > 0 {
            let strip = Dst { buf: &mut *dst.buf, off: dst.off + cd, stride: dst.stride };
            chunk_4x8(a, k, i0, rd, p0, p1, b, boff + cd, bs, strip, w - cd);
        }
        if rd < rows {
            let rest = Dst { buf: dst.buf, off: dst.off + rd * dst.stride, stride: dst.stride };
            chunk_4x8(a, k, i0 + rd, rows - rd, p0, p1, b, boff, bs, rest, w);
        }
    }

    /// g3: one 4x16 block of C over ALL chunks of k, with its own binary-counter
    /// stack (levels x 64 doubles, L1) merged as chunks arrive; result stored to C.
    /// Element (p, j) of B is at bp[boff + p*bs + j].
    #[target_feature(enable = "avx512f,avx2")]
    pub(super) unsafe fn resident_4x16(
        a: &[f64], k: usize, r: usize, b: &[f64], boff: usize, bs: usize,
        stack: &mut [f64], c: &mut [f64], coff: usize, cs: usize,
    ) {
        let (ap, bp, sp) = (a.as_ptr(), b.as_ptr(), stack.as_mut_ptr());
        let chunks = k.div_ceil(K_CHUNK);
        let mut sizes = [0usize; 66];
        let mut len = 0usize;
        for ch in 0..chunks {
            let p0 = ch * K_CHUNK;
            let p1 = (p0 + K_CHUNK).min(k);
            let mut acc = [[_mm512_setzero_pd(); 2]; 4];
            for p in p0..p1 {
                let bq = bp.add(boff + p * bs);
                let b0 = _mm512_loadu_pd(bq);
                let b1 = _mm512_loadu_pd(bq.add(8));
                for (rr, acc_r) in acc.iter_mut().enumerate() {
                    let x = _mm512_set1_pd(*ap.add((r + rr) * k + p));
                    acc_r[0] = _mm512_add_pd(acc_r[0], _mm512_mul_pd(x, b0));
                    acc_r[1] = _mm512_add_pd(acc_r[1], _mm512_mul_pd(x, b1));
                }
            }
            let lv = sp.add(len * 64);
            for (rr, acc_r) in acc.iter().enumerate() {
                _mm512_storeu_pd(lv.add(rr * 16), acc_r[0]);
                _mm512_storeu_pd(lv.add(rr * 16 + 8), acc_r[1]);
            }
            sizes[len] = 1;
            len += 1;
            while len >= 2 && sizes[len - 1] == sizes[len - 2] {
                let lo = sp.add((len - 2) * 64);
                let hi = sp.add((len - 1) * 64);
                for q in 0..8 {
                    _mm512_storeu_pd(lo.add(q * 8), _mm512_add_pd(_mm512_loadu_pd(lo.add(q * 8)), _mm512_loadu_pd(hi.add(q * 8))));
                }
                sizes[len - 2] *= 2;
                len -= 1;
            }
        }
        for idx in (0..len - 1).rev() {
            let lo = sp.add(idx * 64);
            let hi = sp.add((idx + 1) * 64);
            for q in 0..8 {
                _mm512_storeu_pd(lo.add(q * 8), _mm512_add_pd(_mm512_loadu_pd(lo.add(q * 8)), _mm512_loadu_pd(hi.add(q * 8))));
            }
        }
        let cp = c.as_mut_ptr();
        for rr in 0..4 {
            for q in 0..2 {
                _mm512_storeu_pd(cp.add(coff + rr * cs + q * 8), _mm512_loadu_pd(sp.add(rr * 16 + q * 8)));
            }
        }
    }

    /// g5: one chunk of a 4x16 block, then the binary-counter merges in registers:
    /// `acc = level[t] + acc` for the `merges` top levels (t = top, top-1, ...), then
    /// either store to stack level `store_lv`, or (last chunk) fold every remaining
    /// level `acc = level[idx] + acc` and store to C. Same ops, same order as c0.
    #[target_feature(enable = "avx512f,avx2")]
    pub(super) unsafe fn fused_4x16(
        ap: *const f64, k: usize, bq0: *const f64, bs: usize, kc: usize,
        sp: *mut f64, lvl_stride: usize, row_stride: usize,
        top: usize, merges: usize, last: bool, cp: *mut f64, cs: usize,
    ) {
        let mut acc = [[_mm512_setzero_pd(); 2]; 4];
        for p in 0..kc {
            let bq = bq0.add(p * bs);
            let b0 = _mm512_loadu_pd(bq);
            let b1 = _mm512_loadu_pd(bq.add(8));
            for (rr, acc_r) in acc.iter_mut().enumerate() {
                let x = _mm512_set1_pd(*ap.add(rr * k + p));
                acc_r[0] = _mm512_add_pd(acc_r[0], _mm512_mul_pd(x, b0));
                acc_r[1] = _mm512_add_pd(acc_r[1], _mm512_mul_pd(x, b1));
            }
        }
        // `top` = number of levels on the stack before this chunk.
        let mut len = top;
        let mut m = merges;
        let mut fold = |acc: &mut [[__m512d; 2]; 4], lv: usize| {
            let base = sp.add(lv * lvl_stride);
            for (rr, acc_r) in acc.iter_mut().enumerate() {
                let q = base.add(rr * row_stride);
                acc_r[0] = _mm512_add_pd(_mm512_loadu_pd(q), acc_r[0]);
                acc_r[1] = _mm512_add_pd(_mm512_loadu_pd(q.add(8)), acc_r[1]);
            }
        };
        while m > 0 {
            len -= 1;
            fold(&mut acc, len);
            m -= 1;
        }
        if last {
            while len > 0 {
                len -= 1;
                fold(&mut acc, len);
            }
            for (rr, acc_r) in acc.iter().enumerate() {
                let d = cp.add(rr * cs);
                _mm512_storeu_pd(d, acc_r[0]);
                _mm512_storeu_pd(d.add(8), acc_r[1]);
            }
        } else {
            let base = sp.add(len * lvl_stride);
            for (rr, acc_r) in acc.iter().enumerate() {
                let q = base.add(rr * row_stride);
                _mm512_storeu_pd(q, acc_r[0]);
                _mm512_storeu_pd(q.add(8), acc_r[1]);
            }
        }
    }

    /// Peak probe: the 4x16 inner loop over a 64x16 B block and 4x64 A block that
    /// stay in L1, `reps` times. Returns a checksum so nothing is optimised away.
    #[target_feature(enable = "avx512f,avx2")]
    pub(super) unsafe fn peak_4x16(a: &[f64], b: &[f64], reps: usize) -> f64 {
        let (ap, bp) = (a.as_ptr(), b.as_ptr());
        let mut acc = [[_mm512_setzero_pd(); 2]; 4];
        for _ in 0..reps {
            for p in 0..64 {
                let bq = bp.add(p * 16);
                let b0 = _mm512_loadu_pd(bq);
                let b1 = _mm512_loadu_pd(bq.add(8));
                for (rr, acc_r) in acc.iter_mut().enumerate() {
                    let x = _mm512_set1_pd(*ap.add(rr * 64 + p));
                    acc_r[0] = _mm512_add_pd(acc_r[0], _mm512_mul_pd(x, b0));
                    acc_r[1] = _mm512_add_pd(acc_r[1], _mm512_mul_pd(x, b1));
                }
            }
        }
        let mut s = 0.0;
        for acc_r in acc.iter() {
            s += _mm512_reduce_add_pd(_mm512_add_pd(acc_r[0], acc_r[1]));
        }
        s
    }

    /// g6: MR rows of a chunk over all `w` columns: full 16-wide blocks, then one masked
    /// block for the 1..15 leftover columns. Masked-off lanes are never loaded or stored;
    /// active lanes do exactly the scalar loop's 0.0 + a*b + ... in p order.
    #[target_feature(enable = "avx512f,avx2")]
    unsafe fn rows_masked<const MR: usize>(
        ap: *const f64, k: usize, p0: usize, p1: usize,
        bp: *const f64, boff: usize, bs: usize, dp: *mut f64, doff: usize, ds: usize, w: usize,
    ) {
        let cd = w - w % 16;
        let mut j = 0;
        while j < w {
            let rem = (w - j).min(16);
            let full = j < cd;
            let m0: __mmask8 = if full || rem >= 8 { 0xFF } else { ((1u16 << rem) - 1) as u8 };
            let m1: __mmask8 = if full { 0xFF } else if rem > 8 { ((1u16 << (rem - 8)) - 1) as u8 } else { 0 };
            let mut acc = [[_mm512_setzero_pd(); 2]; MR];
            for p in p0..p1 {
                let bq = bp.add(boff + (p - p0) * bs + j);
                let (b0, b1) = if full {
                    (_mm512_loadu_pd(bq), _mm512_loadu_pd(bq.add(8)))
                } else {
                    (_mm512_maskz_loadu_pd(m0, bq), _mm512_maskz_loadu_pd(m1, bq.add(8)))
                };
                for (rr, acc_r) in acc.iter_mut().enumerate() {
                    let x = _mm512_set1_pd(*ap.add(rr * k + p));
                    acc_r[0] = _mm512_add_pd(acc_r[0], _mm512_mul_pd(x, b0));
                    acc_r[1] = _mm512_add_pd(acc_r[1], _mm512_mul_pd(x, b1));
                }
            }
            for (rr, acc_r) in acc.iter().enumerate() {
                let d = dp.add(doff + rr * ds + j);
                if full {
                    _mm512_storeu_pd(d, acc_r[0]);
                    _mm512_storeu_pd(d.add(8), acc_r[1]);
                } else {
                    _mm512_mask_storeu_pd(d, m0, acc_r[0]);
                    _mm512_mask_storeu_pd(d.add(8), m1, acc_r[1]);
                }
            }
            j += 16;
        }
    }

    /// g6 chunk kernel: 4-row groups, then a 1..3-row group, all through rows_masked.
    #[target_feature(enable = "avx512f,avx2")]
    pub(super) unsafe fn chunk_masked(
        a: &[f64], k: usize, i0: usize, rows: usize, p0: usize, p1: usize,
        b: &[f64], boff: usize, bs: usize, dst: Dst<'_>, w: usize,
    ) {
        let (ap, bp, dp) = (a.as_ptr(), b.as_ptr(), dst.buf.as_mut_ptr());
        let mut r = 0;
        while r + 4 <= rows {
            rows_masked::<4>(ap.add((i0 + r) * k), k, p0, p1, bp, boff, bs, dp, dst.off + r * dst.stride, dst.stride, w);
            r += 4;
        }
        let a_r = ap.add((i0 + r) * k);
        let d_r = dst.off + r * dst.stride;
        match rows - r {
            1 => rows_masked::<1>(a_r, k, p0, p1, bp, boff, bs, dp, d_r, dst.stride, w),
            2 => rows_masked::<2>(a_r, k, p0, p1, bp, boff, bs, dp, d_r, dst.stride, w),
            3 => rows_masked::<3>(a_r, k, p0, p1, bp, boff, bs, dp, d_r, dst.stride, w),
            _ => {}
        }
    }
}

// ============================================================ generic driver
/// Fill `c_band` (`rows × n`) with rows `i0 .. i0 + rows` of `A × B`.
#[allow(clippy::too_many_arguments)]
fn band_generic(
    a: &[f64], b: &[f64], c_band: &mut [f64],
    i0: usize, rows: usize, n: usize, k: usize, f: Chunk,
) {
    let chunks = k.div_ceil(K_CHUNK);
    // One chunk: its sum is the entry, so write straight into C (already 0.0).
    let direct = chunks == 1;
    let levels = (usize::BITS - chunks.leading_zeros()) as usize + 1;
    let (tr, tc) = (TILE.min(rows), TILE.min(n));
    // Stack level l, row r, column j lives at (l*tr + r)*tc + j. Every row of a
    // tile walks the same chunk sequence, so one stack length serves the tile.
    let mut stacks = if direct { Vec::new() } else { vec![0.0f64; levels * tr * tc] };
    let mut sizes = [0usize; MAX_LEVELS];

    let mut ii = 0;
    while ii < rows {
        let ie = (ii + TILE).min(rows);
        let tile_rows = ie - ii;
        let mut jj = 0;
        while jj < n {
            let je = (jj + TILE).min(n);
            let w = je - jj;
            let mut len = 0usize;
            for ch in 0..chunks {
                let p0 = ch * K_CHUNK;
                let p1 = (p0 + K_CHUNK).min(k);
                let dst = if direct {
                    Dst { buf: &mut *c_band, off: ii * n + jj, stride: n }
                } else {
                    Dst { buf: &mut stacks, off: len * tr * tc, stride: tc }
                };
                unsafe { f(a, k, i0 + ii, tile_rows, p0, p1, b, p0 * n + jj, n, dst, w) };
                if direct {
                    continue;
                }
                sizes[len] = 1;
                len += 1;
                // Merge the top two while they hold equal-sized blocks.
                while len >= 2 && sizes[len - 1] == sizes[len - 2] {
                    add_level(&mut stacks, len - 2, tr, tc, tile_rows, w);
                    sizes[len - 2] *= 2;
                    len -= 1;
                }
            }
            if !direct {
                // Fold from the top: level[idx] = level[idx] + (everything above it).
                for idx in (0..len - 1).rev() {
                    add_level(&mut stacks, idx, tr, tc, tile_rows, w);
                }
                for r in 0..tile_rows {
                    c_band[(ii + r) * n + jj..(ii + r) * n + je]
                        .copy_from_slice(&stacks[r * tc..r * tc + w]);
                }
            }
            jj += TILE;
        }
        ii += TILE;
    }
}


// ============================================================ g3/g4: resident tree
fn g3_resident<const PACK: bool>(a: &[f64], b: &[f64], m: usize, n: usize, k: usize) -> Vec<f64> {
    if !(std::is_x86_feature_detected!("avx512f") && std::is_x86_feature_detected!("avx2")) {
        return c0copy(a, b, m, n, k);
    }
    let mut c = vec![0.0f64; m * n];
    if m == 0 || n == 0 || k == 0 { return c; }
    let chunks = k.div_ceil(K_CHUNK);
    let levels = (usize::BITS - chunks.leading_zeros()) as usize + 1;
    let mut stack = vec![0.0f64; levels * 64];
    let mut pk = if PACK { vec![0.0f64; k * 16] } else { Vec::new() };
    let (rd, cd) = (m - m % 4, n - n % 16);
    let mut ii = 0;
    while ii < rd {
        let ie = (ii + TILE).min(rd);
        let mut j0 = 0;
        while j0 < cd {
            if PACK {
                for p in 0..k {
                    pk[p * 16..p * 16 + 16].copy_from_slice(&b[p * n + j0..p * n + j0 + 16]);
                }
            }
            let (bs_, boff, bs) = if PACK { (&pk[..], 0, 16) } else { (b, j0, n) };
            let mut r = ii;
            while r < ie {
                unsafe { x86::resident_4x16(a, k, r, bs_, boff, bs, &mut stack, &mut c, r * n + j0, n) };
                r += 4;
            }
            j0 += 16;
        }
        ii = ie;
    }
    // edges: per entry through the library's scalar tree (same bits, slow, small)
    for i in 0..m {
        let j_start = if i < rd { cd } else { 0 };
        for j in j_start..n {
            c[i * n + j] = fixed_tree::tree_dot_strided(a, i * k, 1, b, j, n, k);
        }
    }
    c
}

// ============================================================ g5: fused tree epilogue
fn g5_fused(a: &[f64], b: &[f64], m: usize, n: usize, k: usize) -> Vec<f64> {
    if !(std::is_x86_feature_detected!("avx512f") && std::is_x86_feature_detected!("avx2")) {
        return c0copy(a, b, m, n, k);
    }
    let mut c = vec![0.0f64; m * n];
    if m == 0 || n == 0 || k == 0 { return c; }
    let chunks = k.div_ceil(K_CHUNK);
    let levels = (usize::BITS - chunks.leading_zeros()) as usize + 1;
    // per tile: levels x 64 rows x 64 cols
    let mut stack = vec![0.0f64; levels * TILE * TILE];
    let (rd, cd) = (m - m % 4, n - n % 16);
    let sp = stack.as_mut_ptr();
    let cp = c.as_mut_ptr();
    let mut ii = 0;
    while ii < rd {
        let ie = (ii + TILE).min(rd);
        let mut jj = 0;
        while jj < cd {
            let je = (jj + TILE).min(cd);
            for ch in 0..chunks {
                let p0 = ch * K_CHUNK;
                let kc = (p0 + K_CHUNK).min(k) - p0;
                let top = ch.count_ones() as usize; // levels on the stack before this chunk
                let merges = (ch + 1).trailing_zeros() as usize;
                let last = ch + 1 == chunks;
                let mut r = ii;
                while r < ie {
                    let mut j = jj;
                    while j < je {
                        unsafe {
                            x86::fused_4x16(
                                a.as_ptr().add(r * k + p0), k, b.as_ptr().add(p0 * n + j), n, kc,
                                sp.add((r - ii) * TILE + (j - jj)), TILE * TILE, TILE,
                                top, merges, last, cp.add(r * n + j), n,
                            )
                        };
                        j += 16;
                    }
                    r += 4;
                }
            }
            jj = je;
        }
        ii = ie;
    }
    for i in 0..m {
        let j_start = if i < rd { cd } else { 0 };
        for j in j_start..n {
            c[i * n + j] = fixed_tree::tree_dot_strided(a, i * k, 1, b, j, n, k);
        }
    }
    c
}

/// GFLOP/s of the 4x16 inner loop on L1-resident data (no memory traffic, no tree).
pub fn peak() -> f64 {
    let a: Vec<f64> = (0..4 * 64).map(|i| (i % 7) as f64 * 1e-3).collect();
    let b: Vec<f64> = (0..64 * 16).map(|i| (i % 5) as f64 * 1e-3).collect();
    let reps = 200_000;
    let mut best = f64::INFINITY;
    for _ in 0..7 {
        let t = std::time::Instant::now();
        let (aa, bb, rr) = (std::hint::black_box(&a), std::hint::black_box(&b), std::hint::black_box(reps));
        std::hint::black_box(unsafe { x86::peak_4x16(aa, bb, rr) });
        best = best.min(t.elapsed().as_secs_f64());
    }
    (reps * 64 * 4 * 16 * 2) as f64 / best / 1e9
}

// ============================================================ h1: shape-gated hybrid
fn h1_hybrid(a: &[f64], b: &[f64], m: usize, n: usize, k: usize) -> Vec<f64> {
    h1_gated::<4>(a, b, m, n, k)
}

/// Resident kernel when 2 <= chunks <= MAXC (B panel k x 16 doubles = MAXC * 8 KB), else library.
fn h1_gated<const MAXC: usize>(a: &[f64], b: &[f64], m: usize, n: usize, k: usize) -> Vec<f64> {
    let chunks = k.div_ceil(K_CHUNK);
    let avx512 = std::is_x86_feature_detected!("avx512f") && std::is_x86_feature_detected!("avx2");
    let (rd, cd) = (m - m % 4, n - n % 16);
    if !(2..=MAXC).contains(&chunks) || !avx512 || rd == 0 || cd == 0 {
        return fixed_tree::matmul_fixed_tree(a, b, m, n, k);
    }
    let mut c = vec![0.0f64; m * n];
    let levels = (usize::BITS - chunks.leading_zeros()) as usize + 1;
    let mut stack = vec![0.0f64; levels * 64];
    let mut ii = 0;
    while ii < rd {
        let ie = (ii + TILE).min(rd);
        let mut j0 = 0;
        while j0 < cd {
            let mut r = ii;
            while r < ie {
                unsafe { x86::resident_4x16(a, k, r, b, j0, n, &mut stack, &mut c, r * n + j0, n) };
                r += 4;
            }
            j0 += 16;
        }
        ii = ie;
    }
    // right strip: rows 0..rd, columns cd..n
    if cd < n {
        let w = n - cd;
        let mut bs = vec![0.0f64; k * w];
        for p in 0..k {
            bs[p * w..(p + 1) * w].copy_from_slice(&b[p * n + cd..(p + 1) * n]);
        }
        let strip = fixed_tree::matmul_fixed_tree(&a[..rd * k], &bs, rd, w, k);
        for i in 0..rd {
            c[i * n + cd..(i + 1) * n].copy_from_slice(&strip[i * w..(i + 1) * w]);
        }
    }
    // bottom rows rd..m, all columns
    if rd < m {
        let bottom = fixed_tree::matmul_fixed_tree(&a[rd * k..], b, m - rd, n, k);
        c[rd * n..].copy_from_slice(&bottom);
    }
    c
}

// ============================================================ g6: masked edges
fn g6_masked(a: &[f64], b: &[f64], m: usize, n: usize, k: usize) -> Vec<f64> {
    if !(std::is_x86_feature_detected!("avx512f") && std::is_x86_feature_detected!("avx2")) {
        return c0copy(a, b, m, n, k);
    }
    with_chunk(a, b, m, n, k, x86::chunk_masked)
}

// ============================================================ h2: h1 x g6
fn h2_cross(a: &[f64], b: &[f64], m: usize, n: usize, k: usize) -> Vec<f64> {
    let chunks = k.div_ceil(K_CHUNK);
    let avx512 = std::is_x86_feature_detected!("avx512f") && std::is_x86_feature_detected!("avx2");
    let (rd, cd) = (m - m % 4, n - n % 16);
    if !(2..=4).contains(&chunks) || !avx512 || rd == 0 || cd == 0 {
        return g6_masked(a, b, m, n, k);
    }
    let mut c = vec![0.0f64; m * n];
    let levels = (usize::BITS - chunks.leading_zeros()) as usize + 1;
    let mut stack = vec![0.0f64; levels * 64];
    let mut ii = 0;
    while ii < rd {
        let ie = (ii + TILE).min(rd);
        let mut j0 = 0;
        while j0 < cd {
            let mut r = ii;
            while r < ie {
                unsafe { x86::resident_4x16(a, k, r, b, j0, n, &mut stack, &mut c, r * n + j0, n) };
                r += 4;
            }
            j0 += 16;
        }
        ii = ie;
    }
    // right strip: rows 0..rd, columns cd..n
    if cd < n {
        let w = n - cd;
        let mut bs = vec![0.0f64; k * w];
        for p in 0..k {
            bs[p * w..(p + 1) * w].copy_from_slice(&b[p * n + cd..(p + 1) * n]);
        }
        let strip = g6_masked(&a[..rd * k], &bs, rd, w, k);
        for i in 0..rd {
            c[i * n + cd..(i + 1) * n].copy_from_slice(&strip[i * w..(i + 1) * w]);
        }
    }
    // bottom rows rd..m, all columns
    if rd < m {
        let bottom = g6_masked(&a[rd * k..], b, m - rd, n, k);
        c[rd * n..].copy_from_slice(&bottom);
    }
    c
}

// ============================================================ probe: API-path copies
fn api_sim(a: &[f64], b: &[f64], m: usize, n: usize, k: usize) -> Vec<f64> {
    let (a2, b2) = (std::hint::black_box(a.to_vec()), std::hint::black_box(b.to_vec()));
    let c = fixed_tree::matmul_fixed_tree(&a2, &b2, m, n, k);
    std::hint::black_box(c.to_vec())
}
