//! Fixed-tree reduction (DAPP Phase 1 step 2, `docs/program/PHASE1-STEP2-DESIGN.md`).
//!
//! A reduction is deterministic when its *combine tree* is fixed: every leaf is
//! combined with the same neighbours in the same grouping, whoever evaluates it and
//! whenever. Floating-point `+` is not associative, so grouping is part of the
//! result. This module owns the one tree shape CJC uses. It is a pure function of
//! the number of leaves, and of nothing else: not values, thread count, thermal
//! state or build features.
//!
//! Executors (serial, tiled, rayon) may evaluate subtrees in any order and on any
//! thread, because each subtree's value depends only on its own leaves. They must
//! never choose the tree.

/// Combine `leaves` in CJC's fixed tree.
///
/// - Returns `None` for no leaves, and a clone of the leaf for one leaf.
/// - Leaves keep their order: the combine sees `(left, right)` with every left leaf
///   before every right leaf. No commutativity is assumed.
/// - No associativity is assumed either. The grouping is fixed by `leaves.len()` alone.
/// - The tree is balanced: depth at most `ceil(log2(len))`.
///
/// # Tree shape
///
/// **Decided 2026-12-14 (Adam): power-of-two split.** For reference, the two shapes
/// that satisfy the contract:
///
/// * **Midpoint split**: `left = leaves[..n/2]`, `right = leaves[n/2..]`. This is the
///   most balanced shape and the natural recursive one. A producer that sees chunks
///   one at a time (k-tiles in matmul) can still match it with a depth-bounded stack,
///   but only if it knows n up front and walks the same precomputed shape. It can't
///   when n is unknown, as in appended or online data.
/// * **Power-of-two split**: `left` = the largest power of two strictly below n,
///   `right` = the rest. Every left subtree is a perfect tree. That is exactly what a
///   binary-counter stack produces when combining as chunks arrive, so a streaming
///   kernel can match this function bit for bit with O(log n) memory. It is less
///   balanced for some n (n = 5 splits 4 | 1).
///
/// Whichever you choose becomes the contract that step 7's Lean theorem proves, and
/// that matmul's k-tiling must reproduce.
pub fn fixed_tree_reduce<T: Clone>(leaves: &[T], combine: &impl Fn(&T, &T) -> T) -> Option<T> {
    // Phase 1 learning-gate function (shape chosen by Adam, 2026-12-14).
    //   - handle 0 and 1 leaves;
    //   - split at the largest power of two strictly below n (decided);
    //   - recurse on both halves and combine them as (left, right).
    // About 8 lines. `power_of_two_golden_shapes` pins the exact shape.
    let n = leaves.len();

    // 1. Base cases.
    if n == 0 {
        return None;
    }
    if n == 1 {
        return Some(leaves[0].clone());
    }

    // 2. Split point: the largest power of two STRICTLY below n.
    //    n = 2 -> 1, n = 3 -> 2, n = 4 -> 2, n = 5 -> 4, n = 9 -> 8.
    //    next_power_of_two(n) is the smallest power of two >= n; halving it gives the
    //    largest power of two < n (for n = 4: 4 / 2 = 2, so a power of two never
    //    splits at itself).
    let split = n.next_power_of_two() / 2;

    // 3. Recurse on each side, then combine as (left, right).
    let left = fixed_tree_reduce(&leaves[..split], combine)?;
    let right = fixed_tree_reduce(&leaves[split..], combine)?;
    Some(combine(&left, &right))
}

// ── Matmul on the fixed tree (design D-2) ───────────────────────────────────

/// Products per chunk. Each chunk is summed with plain f64 adds, left to right,
/// from `0.0`; chunk sums are then combined with [`fixed_tree_reduce`]'s tree.
/// Changing this constant changes output bits: it is part of the contract.
pub const K_CHUNK: usize = 64;

/// Row and column tile of the matmul kernel. This is an execution choice only:
/// entries are independent, so the tile size never changes bits.
const TILE: usize = 64;

/// Largest number of chunk sums alive at once in a binary-counter stack: one per
/// bit of the chunk count, plus the one just pushed.
const MAX_LEVELS: usize = usize::BITS as usize + 1;

/// One dot product under the D-2 structure:
/// `Σ_{p<k} a[a_off + p*a_stride] * b[b_off + p*b_stride]`.
///
/// The chunks of [`K_CHUNK`] products are combined in exactly the tree of
/// [`fixed_tree_reduce`]. It streams them through a binary-counter stack (merge
/// the top two while they hold equal-sized blocks, then fold the rest from the
/// top), which is the power-of-two split evaluated left to right. No allocation.
/// `k = 0` gives `0.0`.
#[inline]
pub fn tree_dot_strided(
    a: &[f64], a_off: usize, a_stride: usize,
    b: &[f64], b_off: usize, b_stride: usize,
    k: usize,
) -> f64 {
    tree_sum(k, |p| a[a_off + p * a_stride] * b[b_off + p * b_stride])
}

/// The sum of `term(0)` to `term(k - 1)`, each asked for once and in order, added as
/// [`tree_dot_strided`] says.
#[inline(always)]
pub(crate) fn tree_sum(k: usize, mut term: impl FnMut(usize) -> f64) -> f64 {
    if k <= K_CHUNK {
        // One chunk, no tree.
        let mut s = 0.0f64;
        for p in 0..k {
            s += term(p);
        }
        return s;
    }
    let mut stack = [0.0f64; MAX_LEVELS];
    let mut sizes = [0usize; MAX_LEVELS];
    let mut len = 0usize;
    let mut p0 = 0usize;
    while p0 < k {
        let p1 = (p0 + K_CHUNK).min(k);
        let mut s = 0.0f64;
        for p in p0..p1 {
            s += term(p);
        }
        stack[len] = s;
        sizes[len] = 1;
        len += 1;
        while len >= 2 && sizes[len - 1] == sizes[len - 2] {
            stack[len - 2] += stack[len - 1];
            sizes[len - 2] *= 2;
            len -= 1;
        }
        p0 = p1;
    }
    let mut acc = stack[len - 1];
    for idx in (0..len - 1).rev() {
        acc = stack[idx] + acc;
    }
    acc
}

/// `C = A × B` (A is `m×k`, B is `k×n`, both row-major) under design D-1/D-2:
/// `C[i,j]` depends only on row i of A, column j of B and k. It never depends on
/// m, n, thread count, thermal state, build features or the CPU's vector width.
///
/// Bit-identical to `tree_dot_strided(a, i*k, 1, b, j, n, k)` for every entry.
/// Execution choices that cannot change bits (ADR-0059 amendment, 2026-12-15):
/// - 64×64 tiles; with the `parallel` feature and `m·n·k ≥ 2²⁴`, fixed bands of
///   [`BAND`] rows over threads;
/// - the chunk kernel is picked from the CPU: AVX-512 4×16 register blocks, AVX2
///   4×8 blocks, or scalar rows. Every lane does the same IEEE mul then add, in the
///   same p order, from `0.0`, so all three give the same bits (never FMA);
/// - when `k ≤ K_CHUNK` there is one chunk and no tree: results go straight to C.
pub fn matmul_fixed_tree(a: &[f64], b: &[f64], m: usize, n: usize, k: usize) -> Vec<f64> {
    debug_assert_eq!(a.len(), m * k);
    debug_assert_eq!(b.len(), k * n);
    let mut c = vec![0.0f64; m * n];
    if m == 0 || n == 0 || k == 0 {
        return c;
    }
    let isa = Isa::detect();

    #[cfg(feature = "parallel")]
    {
        // Bands are a fixed BAND rows, never sized by the thread count, and each
        // entry is computed inside one band, so threads change nothing. Below
        // 2^24 multiply-adds (n = 256 square) threads cost more than they save
        // (Phase 1 step 2 A/B, journal 0002).
        if m > BAND && m.saturating_mul(n).saturating_mul(k) >= (1 << 24) {
            let bands = crate::schedule::Partition::new(m * n, BAND * n);
            crate::schedule::for_each_unit(&bands, &mut c, |bi, band| {
                let rows = band.len() / n;
                matmul_band(a, b, band, bi * BAND, rows, n, k, isa);
            });
            return c;
        }
    }

    matmul_band(a, b, &mut c, 0, m, n, k, isa);
    c
}

/// Rows per thread band in the parallel path. An execution choice only.
#[cfg_attr(not(feature = "parallel"), allow(dead_code))]
const BAND: usize = 32;

/// Vector instruction set used for chunk sums. Chosen once per call.
#[derive(Clone, Copy, PartialEq, Eq)]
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

/// Largest chunk count for the block-resident AVX-512 path: its B panel is
/// k × 16 doubles = 8 KB per chunk, so 4 chunks (32 KB) still fit a 48 KB L1d.
#[cfg(target_arch = "x86_64")]
const RESIDENT_MAX_CHUNKS: usize = 4;

/// Fill `c_band` (`rows × n`) with rows `i0 .. i0 + rows` of `A × B`.
///
/// Execution choice only (same bits either way): with AVX-512 and 2..=4 chunks,
/// the 4-row × 16-column interior runs block-resident (each block walks all its
/// chunks with its own 2 KB tree stack); the ragged right strip and bottom rows
/// take the tiled path. Otherwise everything takes the tiled path.
#[allow(clippy::too_many_arguments)]
fn matmul_band(
    a: &[f64], b: &[f64], c_band: &mut [f64],
    i0: usize, rows: usize, n: usize, k: usize, isa: Isa,
) {
    if n == 1 {
        return matvec_band(&a[i0 * k..(i0 + rows) * k], b, c_band, k, isa);
    }
    #[cfg(target_arch = "x86_64")]
    if isa == Isa::Avx512 {
        let chunks = k.div_ceil(K_CHUNK);
        let (rd, cd) = (rows - rows % 4, n - n % 16);
        if (2..=RESIDENT_MAX_CHUNKS).contains(&chunks) && rd > 0 && cd > 0 {
            // SAFETY: AVX-512 was detected at run time; indices are within a, b, c_band.
            unsafe { x86::resident_band(a, k, i0, rd, b, n, cd, c_band) };
            if cd < n {
                matmul_tiled(a, b, c_band, i0, rd, n, k, isa, cd);
            }
            if rd < rows {
                matmul_tiled(a, b, &mut c_band[rd * n..], i0 + rd, rows - rd, n, k, isa, 0);
            }
            return;
        }
    }
    matmul_tiled(a, b, c_band, i0, rows, n, k, isa, 0);
}

/// `y = A x`, where A has `y.len()` rows of `k > 0` values.
///
/// An addition must wait for the one before it in its row, but not for other rows. So 16 rows go side
/// by side with AVX2, or eight, each in its own order, and have the bits of [`tree_dot_strided`].
fn matvec_band(a: &[f64], x: &[f64], y: &mut [f64], k: usize, isa: Isa) {
    const ROWS: usize = 8;
    let (mut a, mut y) = (a, y);
    #[cfg(target_arch = "x86_64")]
    if isa != Isa::Scalar {
        while y.len() >= 16 {
            let (rows, rest) = a.split_at(16 * k);
            let (out, left) = y.split_at_mut(16);
            // SAFETY: both other kinds have AVX2; the function checks the lengths.
            unsafe { x86::matvec_rows_avx2(rows, x, out, k) };
            (a, y) = (rest, left);
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = isa;
    while y.len() >= ROWS {
        let (rows, rest) = a.split_at(ROWS * k);
        let (out, left) = y.split_at_mut(ROWS);
        matvec_rows::<ROWS>(rows, x, out, k);
        (a, y) = (rest, left);
    }
    for (row, out) in a.chunks_exact(k).zip(y) {
        *out = tree_dot_strided(row, 0, 1, x, 0, 1, k);
    }
}

#[inline]
fn matvec_rows<const R: usize>(a: &[f64], x: &[f64], y: &mut [f64], k: usize) {
    let mut stack = [[0.0f64; R]; MAX_LEVELS];
    let mut sizes = [0usize; MAX_LEVELS];
    let mut len = 0usize;
    for (chunk, x) in x.chunks(K_CHUNK).enumerate() {
        let part: [&[f64]; R] = std::array::from_fn(|r| &a[r * k + chunk * K_CHUNK..][..x.len()]);
        let mut s = [0.0f64; R];
        for (p, xp) in x.iter().enumerate() {
            for r in 0..R {
                s[r] += part[r][p] * xp;
            }
        }
        stack[len] = s;
        sizes[len] = 1;
        len += 1;
        // Merge the top two while they hold equal-sized blocks.
        while len >= 2 && sizes[len - 1] == sizes[len - 2] {
            let high = stack[len - 1];
            for r in 0..R {
                stack[len - 2][r] += high[r];
            }
            sizes[len - 2] *= 2;
            len -= 1;
        }
    }
    for idx in (0..len - 1).rev() {
        let high = stack[idx + 1];
        for r in 0..R {
            stack[idx][r] += high[r];
        }
    }
    y.copy_from_slice(&stack[0]);
}

/// Tiled path for columns `j_lo .. n` of the band: 64×64 tiles, one tree stack
/// per tile, chunk sums by `isa`.
#[allow(clippy::too_many_arguments)]
fn matmul_tiled(
    a: &[f64], b: &[f64], c_band: &mut [f64],
    i0: usize, rows: usize, n: usize, k: usize, isa: Isa, j_lo: usize,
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
        let mut jj = j_lo;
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
    use super::{chunk_scalar, Dst, K_CHUNK, MAX_LEVELS, TILE};
    use std::arch::x86_64::*;

    /// [`super::matvec_rows`] for 16 rows, in four registers of four rows. Four columns are read at a
    /// time and turned, so that each register holds one column; each row still adds in its own order.
    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn matvec_rows_avx2(a: &[f64], x: &[f64], y: &mut [f64], k: usize) {
        assert!(k > 0 && a.len() == 16 * k && x.len() == k && y.len() == 16);
        let a = a.as_ptr();
        let zero = [_mm256_setzero_pd(); 4];
        let mut stack = [zero; MAX_LEVELS];
        let mut sizes = [0usize; MAX_LEVELS];
        let mut len = 0usize;
        for p0 in (0..k).step_by(K_CHUNK) {
            let p1 = (p0 + K_CHUNK).min(k);
            let mut s = zero;
            let mut p = p0;
            while p + 4 <= p1 {
                let xs: [__m256d; 4] = std::array::from_fn(|j| _mm256_set1_pd(x[p + j]));
                for (g, s) in s.iter_mut().enumerate() {
                    // Columns p..p + 4 of the rows 4g..4g + 4: inside `a`, because p + 4 <= k.
                    let q = a.add(4 * g * k + p);
                    let pair = |r: usize, c: usize| {
                        let low = _mm256_castpd128_pd256(_mm_loadu_pd(q.add(r * k + c)));
                        _mm256_insertf128_pd::<1>(low, _mm_loadu_pd(q.add((r + 2) * k + c)))
                    };
                    let (l0, l1, h0, h1) = (pair(0, 0), pair(1, 0), pair(0, 2), pair(1, 2));
                    let columns = [
                        _mm256_unpacklo_pd(l0, l1), _mm256_unpackhi_pd(l0, l1),
                        _mm256_unpacklo_pd(h0, h1), _mm256_unpackhi_pd(h0, h1),
                    ];
                    for (c, x) in columns.into_iter().zip(xs) {
                        *s = _mm256_add_pd(*s, _mm256_mul_pd(c, x));
                    }
                }
                p += 4;
            }
            for p in p..p1 {
                let xp = _mm256_set1_pd(x[p]);
                for (g, s) in s.iter_mut().enumerate() {
                    let q = a.add(4 * g * k + p);
                    let column = _mm256_set_pd(*q.add(3 * k), *q.add(2 * k), *q.add(k), *q);
                    *s = _mm256_add_pd(*s, _mm256_mul_pd(column, xp));
                }
            }
            stack[len] = s;
            sizes[len] = 1;
            len += 1;
            // Merge the top two while they hold equal-sized blocks.
            while len >= 2 && sizes[len - 1] == sizes[len - 2] {
                for g in 0..4 {
                    stack[len - 2][g] = _mm256_add_pd(stack[len - 2][g], stack[len - 1][g]);
                }
                sizes[len - 2] *= 2;
                len -= 1;
            }
        }
        for i in (0..len - 1).rev() {
            for g in 0..4 {
                stack[i][g] = _mm256_add_pd(stack[i][g], stack[i + 1][g]);
            }
        }
        for (out, s) in y.chunks_exact_mut(4).zip(stack[0]) {
            _mm256_storeu_pd(out.as_mut_ptr(), s);
        }
    }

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

    /// AVX-512: blocks of 4 rows × 16 columns (8 zmm accumulators), then one block
    /// of the 1..3 leftover rows. A ragged right edge (1..15 columns) runs the same
    /// loop under a lane mask: masked-off lanes are never loaded or stored, and each
    /// active lane does exactly the scalar loop's `0.0 + a·b + …` in p order.
    #[target_feature(enable = "avx512f,avx2")]
    #[allow(clippy::too_many_arguments)]
    pub(super) unsafe fn chunk_4x16(
        a: &[f64], k: usize, i0: usize, rows: usize, p0: usize, p1: usize,
        b: &[f64], boff: usize, bs: usize, dst: Dst<'_>, w: usize,
    ) {
        debug_assert!(dst.buf.len() >= dst.off + (rows.max(1) - 1) * dst.stride + w);
        let (ap, bp, dp) = (a.as_ptr(), b.as_ptr(), dst.buf.as_mut_ptr());
        let mut r = 0;
        while r + 4 <= rows {
            rows_x16::<4>(ap.add((i0 + r) * k), k, p0, p1, bp, boff, bs, dp, dst.off + r * dst.stride, dst.stride, w);
            r += 4;
        }
        let (ar, dr) = (ap.add((i0 + r) * k), dst.off + r * dst.stride);
        match rows - r {
            1 => rows_x16::<1>(ar, k, p0, p1, bp, boff, bs, dp, dr, dst.stride, w),
            2 => rows_x16::<2>(ar, k, p0, p1, bp, boff, bs, dp, dr, dst.stride, w),
            3 => rows_x16::<3>(ar, k, p0, p1, bp, boff, bs, dp, dr, dst.stride, w),
            _ => {}
        }
    }

    /// `MR` rows (A row r at `ap + r*k`) over all `w` columns, 16 at a time; the
    /// last 1..15 columns under a mask.
    #[target_feature(enable = "avx512f,avx2")]
    #[allow(clippy::too_many_arguments)]
    unsafe fn rows_x16<const MR: usize>(
        ap: *const f64, k: usize, p0: usize, p1: usize,
        bp: *const f64, boff: usize, bs: usize, dp: *mut f64, doff: usize, ds: usize, w: usize,
    ) {
        let mut j = 0;
        while j < w {
            let rem = (w - j).min(16);
            let full = rem == 16;
            let m0: __mmask8 = if rem >= 8 { 0xFF } else { ((1u16 << rem) - 1) as u8 };
            let m1: __mmask8 = if rem >= 16 { 0xFF } else if rem > 8 { ((1u16 << (rem - 8)) - 1) as u8 } else { 0 };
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

    /// Block-resident path over rows `i0 .. i0 + rd` (rd a multiple of 4) and columns
    /// `0 .. cd` (cd a multiple of 16): 64-row tiles, then 16-column panels, then
    /// 4-row blocks. Each block walks every chunk in order, holding its sums in
    /// registers and its tree levels in a 2 KB stack, with exactly the merges and
    /// final fold of the tiled path; results go straight to `c` (stride n).
    #[target_feature(enable = "avx512f,avx2")]
    #[allow(clippy::too_many_arguments)]
    pub(super) unsafe fn resident_band(
        a: &[f64], k: usize, i0: usize, rd: usize, b: &[f64], n: usize, cd: usize, c: &mut [f64],
    ) {
        debug_assert!(rd % 4 == 0 && cd % 16 == 0 && cd <= n);
        debug_assert!(a.len() >= (i0 + rd) * k && b.len() >= k * n && c.len() >= rd * n);
        let chunks = k.div_ceil(K_CHUNK);
        let levels = (usize::BITS - chunks.leading_zeros()) as usize + 1;
        let mut stack = [_mm512_setzero_pd(); 8 * (super::RESIDENT_MAX_CHUNKS.ilog2() as usize + 2)];
        debug_assert!(levels * 8 <= stack.len());
        let (ap, bp, cp, sp) = (a.as_ptr(), b.as_ptr(), c.as_mut_ptr(), stack.as_mut_ptr());
        let mut ii = 0;
        while ii < rd {
            let ie = (ii + TILE).min(rd);
            let mut j0 = 0;
            while j0 < cd {
                let mut r = ii;
                while r < ie {
                    let arow = ap.add((i0 + r) * k);
                    let mut sizes = [0usize; MAX_LEVELS];
                    let mut len = 0usize;
                    for ch in 0..chunks {
                        let p0 = ch * K_CHUNK;
                        let p1 = (p0 + K_CHUNK).min(k);
                        let mut acc = [[_mm512_setzero_pd(); 2]; 4];
                        for p in p0..p1 {
                            let bq = bp.add(p * n + j0);
                            let b0 = _mm512_loadu_pd(bq);
                            let b1 = _mm512_loadu_pd(bq.add(8));
                            for (rr, acc_r) in acc.iter_mut().enumerate() {
                                let x = _mm512_set1_pd(*arow.add(rr * k + p));
                                acc_r[0] = _mm512_add_pd(acc_r[0], _mm512_mul_pd(x, b0));
                                acc_r[1] = _mm512_add_pd(acc_r[1], _mm512_mul_pd(x, b1));
                            }
                        }
                        let lv = sp.add(len * 8);
                        for (rr, acc_r) in acc.iter().enumerate() {
                            *lv.add(rr * 2) = acc_r[0];
                            *lv.add(rr * 2 + 1) = acc_r[1];
                        }
                        sizes[len] = 1;
                        len += 1;
                        // Merge the top two while they hold equal-sized blocks.
                        while len >= 2 && sizes[len - 1] == sizes[len - 2] {
                            let (lo, hi) = (sp.add((len - 2) * 8), sp.add((len - 1) * 8));
                            for q in 0..8 {
                                *lo.add(q) = _mm512_add_pd(*lo.add(q), *hi.add(q));
                            }
                            sizes[len - 2] *= 2;
                            len -= 1;
                        }
                    }
                    // Fold from the top: level[idx] = level[idx] + (everything above it).
                    for idx in (0..len - 1).rev() {
                        let (lo, hi) = (sp.add(idx * 8), sp.add((idx + 1) * 8));
                        for q in 0..8 {
                            *lo.add(q) = _mm512_add_pd(*lo.add(q), *hi.add(q));
                        }
                    }
                    for rr in 0..4 {
                        let d = cp.add((r + rr) * n + j0);
                        _mm512_storeu_pd(d, *sp.add(rr * 2));
                        _mm512_storeu_pd(d.add(8), *sp.add(rr * 2 + 1));
                    }
                    r += 4;
                }
                j0 += 16;
            }
            ii = ie;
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
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bits(state: &mut u64) -> u64 {
        *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let z = (*state ^ (*state >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB) >> 1 ^ z
    }

    /// Similar sizes, very different sizes, products below the normal range, many ties, any bits,
    /// and now and then a special value.
    fn number(state: &mut u64, kind: usize) -> f64 {
        let near = (bits(state) >> 11) as f64 / (1u64 << 52) as f64 - 1.0;
        match kind {
            0 => near,
            1 => near * 2f64.powi((bits(state) % 600) as i32 - 300),
            2 => near * 1e-160,
            3 => ((bits(state) % 9) as f64 - 4.0) * 0.5,
            4 => f64::from_bits(bits(state)),
            _ if bits(state) % 50 > 0 => near,
            _ => [0.0, -0.0, f64::MAX, f64::MIN_POSITIVE, f64::INFINITY, f64::NAN, 5e-324][(bits(state) % 7) as usize],
        }
    }

    /// Threads take bands of rows; a band starts at the right row.
    #[test]
    fn a_band_of_matrix_times_vector_is_a_part_of_the_whole() {
        let s = &mut 6;
        let (m, k) = (40, 100);
        let (a, x): (Vec<f64>, Vec<f64>) = ((0..m * k).map(|_| number(s, 0)).collect(), (0..k).map(|_| number(s, 0)).collect());
        let whole = matmul_fixed_tree(&a, &x, m, 1, k);
        for (from, rows) in [(0, 40), (1, 9), (8, 16), (33, 7)] {
            let mut band = vec![0.0; rows];
            matmul_band(&a, &x, &mut band, from, rows, 1, k, Isa::detect());
            assert_eq!(band, whole[from..from + rows], "rows from {from}");
        }
    }

    #[test]
    fn matrix_times_vector_has_the_bits_of_one_row_at_a_time() {
        let s = &mut 5;
        for case in 0..1200 {
            let m = (bits(s) % 40) as usize;
            let k = [0, 1, 63, 64, 65, 128, 129, 449, (bits(s) % 1000) as usize][case % 9];
            let mut numbers = |n: usize| (0..n).map(|_| number(s, case % 6)).collect::<Vec<_>>();
            let (a, x) = (numbers(m * k), numbers(k));
            let y = matmul_fixed_tree(&a, &x, m, 1, k);
            assert_eq!(y.len(), m);
            for (i, got) in y.iter().enumerate() {
                // The definition, not the kernel: blocks, then the tree.
                let p: Vec<f64> = (0..k).map(|p| a[i * k + p] * x[p]).collect();
                let blocks: Vec<f64> = p.chunks(K_CHUNK).map(|c| c.iter().fold(0.0, |s, p| s + p)).collect();
                let want = fixed_tree_reduce(&blocks, &|l, r| l + r).unwrap_or(0.0);
                assert!(got.to_bits() == want.to_bits() || got.is_nan() && want.is_nan(), "{m} x {k}, row {i}");
            }
        }
    }

    /// A non-associative, non-commutative combine that records the tree:
    /// leaves "0", "1", ... become "(0 1)", "((0 1) 2)", and so on.
    fn shape(n: usize) -> Option<String> {
        let leaves: Vec<String> = (0..n).map(|i| i.to_string()).collect();
        fixed_tree_reduce(&leaves, &|l: &String, r: &String| format!("({l} {r})"))
    }

    fn depth(s: &str) -> usize {
        let mut d = 0usize;
        let mut max = 0usize;
        for c in s.chars() {
            match c {
                '(' => { d += 1; max = max.max(d); }
                ')' => d -= 1,
                _ => {}
            }
        }
        max
    }

    #[test]
    fn empty_and_single() {
        assert_eq!(shape(0), None);
        assert_eq!(shape(1).as_deref(), Some("0"));
    }

    #[test]
    fn leaves_in_order_each_used_once() {
        for n in 1..=200 {
            let s = shape(n).unwrap();
            let flat: Vec<String> = s
                .replace(['(', ')'], " ")
                .split_whitespace()
                .map(str::to_string)
                .collect();
            let want: Vec<String> = (0..n).map(|i| i.to_string()).collect();
            assert_eq!(flat, want, "n = {n}: {s}");
        }
    }

    #[test]
    fn balanced_depth() {
        for n in 1..=1025usize {
            let s = shape(n).unwrap();
            let bound = (usize::BITS - (n - 1).leading_zeros()) as usize; // ceil(log2 n)
            assert!(depth(&s) <= bound, "n = {n}: depth {} > {bound}", depth(&s));
        }
    }

    #[test]
    fn shape_depends_only_on_len() {
        // Different values, same length: the grouping must be identical.
        for n in 1..=64usize {
            let a: Vec<String> = (0..n).map(|i| format!("a{i}")).collect();
            let b: Vec<String> = (0..n).map(|i| format!("b{i}")).collect();
            let f = |l: &String, r: &String| format!("({l} {r})");
            let sa = fixed_tree_reduce(&a, &f).unwrap().replace('a', "");
            let sb = fixed_tree_reduce(&b, &f).unwrap().replace('b', "");
            assert_eq!(sa, sb, "n = {n}");
        }
    }

    #[test]
    fn power_of_two_golden_shapes() {
        // Split = largest power of two strictly below n.
        let want = [
            (2, "(0 1)"),
            (3, "((0 1) 2)"),
            (4, "((0 1) (2 3))"),
            (5, "(((0 1) (2 3)) 4)"),
            (6, "(((0 1) (2 3)) (4 5))"),
            (7, "(((0 1) (2 3)) ((4 5) 6))"),
            (8, "(((0 1) (2 3)) ((4 5) (6 7)))"),
            (9, "((((0 1) (2 3)) ((4 5) (6 7))) 8)"),
        ];
        for (n, s) in want {
            assert_eq!(shape(n).as_deref(), Some(s), "n = {n}");
        }
    }

    #[test]
    fn prefix_stable_complete_blocks() {
        // Prefix stability: the first 2^j leaves form the same perfect subtree for
        // every n > 2^j. This is what lets a binary-counter stack stream the tree.
        for j in 1..=5u32 {
            let block = shape(1 << j).unwrap();
            for n in (1usize << j) + 1..=(1usize << (j + 1)) {
                let s = shape(n).unwrap();
                assert!(s.starts_with(&format!("({block} ")), "n = {n}: {s}");
            }
        }
    }

    fn det_data(n: usize, seed: u64) -> Vec<f64> {
        let mut x = seed;
        (0..n)
            .map(|_| {
                x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                let u = (x >> 11) as f64 / (1u64 << 53) as f64;
                (2.0 * u - 1.0) * [1.0, 1e-3, 1e3][(x % 3) as usize]
            })
            .collect()
    }

    fn fnv(v: &[f64]) -> u64 {
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        for x in v {
            for byte in x.to_bits().to_le_bytes() {
                h = (h ^ byte as u64).wrapping_mul(0x0100_0000_01b3);
            }
        }
        h
    }

    #[test]
    fn kernel_equals_scalar_entry() {
        for &(m, n, k) in &[(3, 4, 0), (70, 65, 333), (130, 9, 64), (2, 200, 1025)] {
            let a = det_data(m * k, 1);
            let b = det_data(k * n, 2);
            let c = matmul_fixed_tree(&a, &b, m, n, k);
            for i in 0..m {
                for j in 0..n {
                    let e = tree_dot_strided(&a, i * k, 1, &b, j, n, k);
                    assert_eq!(c[i * n + j].to_bits(), e.to_bits(), "({m},{n},{k}) at ({i},{j})");
                }
            }
        }
    }

    /// Every chunk kernel the CPU offers (scalar, AVX2 4x8, AVX-512 4x16) gives the
    /// same bits as `tree_dot_strided`, including ragged edges (rows not a multiple
    /// of 4, columns not a multiple of 8 or 16, k = 1, k on and off a chunk boundary).
    /// The dispatcher picks only one of them, so each is forced here.
    #[test]
    fn every_isa_kernel_gives_the_same_bits() {
        let mut isas = vec![("scalar", Isa::Scalar)];
        #[cfg(target_arch = "x86_64")]
        {
            if std::is_x86_feature_detected!("avx2") {
                isas.push(("avx2", Isa::Avx2));
            }
            if std::is_x86_feature_detected!("avx512f") && std::is_x86_feature_detected!("avx2") {
                isas.push(("avx512", Isa::Avx512));
            }
        }
        eprintln!("kernels tested: {:?}", isas.iter().map(|x| x.0).collect::<Vec<_>>());
        for &(m, n, k) in &[(1, 1, 1), (5, 7, 3), (67, 70, 64), (13, 37, 65), (66, 129, 200), (4, 16, 1000)] {
            let a = det_data(m * k, 11);
            let b = det_data(k * n, 12);
            for &(name, isa) in &isas {
                let mut c = vec![0.0; m * n];
                matmul_band(&a, &b, &mut c, 0, m, n, k, isa);
                for i in 0..m {
                    for j in 0..n {
                        let e = tree_dot_strided(&a, i * k, 1, &b, j, n, k);
                        assert_eq!(c[i * n + j].to_bits(), e.to_bits(), "{name} ({m},{n},{k}) at ({i},{j})");
                    }
                }
            }
        }
    }

    /// Above the 2^24 threshold the `parallel` build splits 32-row bands over
    /// threads; the result must equal one serial band over all rows.
    #[test]
    fn parallel_bands_equal_serial() {
        let (m, n, k) = (300, 260, 260); // 20.3 M multiply-adds >= 2^24
        assert!(m * n * k >= 1 << 24);
        let a = det_data(m * k, 5);
        let b = det_data(k * n, 6);
        let par = matmul_fixed_tree(&a, &b, m, n, k);
        let mut ser = vec![0.0; m * n];
        matmul_band(&a, &b, &mut ser, 0, m, n, k, Isa::detect());
        assert_eq!(fnv(&par), fnv(&ser));
    }

    /// k = 256 (4 chunks) takes the block-resident AVX-512 path where available,
    /// inside threaded bands (i0 != 0), with a ragged right strip (n = 260) and a
    /// 2-row last band. Every entry must equal the scalar tree dot product.
    #[test]
    fn resident_path_in_bands_equals_entry() {
        let (m, n, k) = (322, 260, 256); // 21.4 M multiply-adds >= 2^24
        assert!(m * n * k >= 1 << 24);
        let a = det_data(m * k, 7);
        let b = det_data(k * n, 8);
        let c = matmul_fixed_tree(&a, &b, m, n, k);
        for i in 0..m {
            for j in 0..n {
                let e = tree_dot_strided(&a, i * k, 1, &b, j, n, k);
                assert_eq!(c[i * n + j].to_bits(), e.to_bits(), "({i},{j})");
            }
        }
    }

    /// Same constant with and without the `parallel` feature (audit M3:
    /// `--no-default-features` gives identical bits). Run both:
    /// `cargo test -p cjc-runtime --lib fixed_tree` and the same with
    /// `--no-default-features`. Since the 2^24 threshold (2026-12-15) this shape
    /// runs serially in both builds; `parallel_bands_equal_serial` covers bands.
    #[test]
    fn golden_hash_same_in_every_build() {
        let (m, n, k) = (300, 90, 260);
        let c = matmul_fixed_tree(&det_data(m * k, 3), &det_data(k * n, 4), m, n, k);
        let h = fnv(&c);
        eprintln!("golden matmul hash = {h:#018x}");
        assert_eq!(h, GOLDEN_MATMUL_HASH);
    }

    const GOLDEN_MATMUL_HASH: u64 = 0x1f74_89ba_5f5d_518b;

    #[test]
    fn f64_sum_is_repeatable_and_grouping_matters() {
        // The grouping is visible in f64: these leaves give different sums under
        // different trees, so a fixed tree is what makes the result reproducible.
        let x = [1e16, 1.0, -1e16, 1.0, 1.0, 1e-3, 3.0];
        let add = |a: &f64, b: &f64| a + b;
        let r1 = fixed_tree_reduce(&x, &add).unwrap();
        let r2 = fixed_tree_reduce(&x, &add).unwrap();
        assert_eq!(r1.to_bits(), r2.to_bits());
        let left_to_right = x.iter().fold(0.0, |a, b| a + b);
        // Not asserted unequal (it depends on the chosen shape); printed for the journal.
        eprintln!("fixed tree = {r1:e}, left-to-right = {left_to_right:e}");
    }
}
