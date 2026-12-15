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
    let mut stack = [0.0f64; MAX_LEVELS];
    let mut sizes = [0usize; MAX_LEVELS];
    let mut len = 0usize;
    let mut p0 = 0usize;
    while p0 < k {
        let p1 = (p0 + K_CHUNK).min(k);
        let mut s = 0.0f64;
        for p in p0..p1 {
            s += a[a_off + p * a_stride] * b[b_off + p * b_stride];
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
    if len == 0 {
        return 0.0;
    }
    let mut acc = stack[len - 1];
    for idx in (0..len - 1).rev() {
        acc = stack[idx] + acc;
    }
    acc
}

/// `C = A × B` (A is `m×k`, B is `k×n`, both row-major) under design D-1/D-2:
/// `C[i,j]` depends only on row i of A, column j of B and k. It never depends on
/// m, n, thread count, thermal state or build features.
///
/// Bit-identical to `tree_dot_strided(a, i*k, 1, b, j, n, k)` for every entry.
/// The kernel tiles rows and columns (and, with the `parallel` feature,
/// splits fixed bands of [`TILE`] rows over threads), but each entry's
/// chunks and tree are the same.
pub fn matmul_fixed_tree(a: &[f64], b: &[f64], m: usize, n: usize, k: usize) -> Vec<f64> {
    debug_assert_eq!(a.len(), m * k);
    debug_assert_eq!(b.len(), k * n);
    let mut c = vec![0.0f64; m * n];
    if m == 0 || n == 0 || k == 0 {
        return c;
    }

    #[cfg(feature = "parallel")]
    {
        // Bands are a fixed TILE rows, never sized by the thread count, and
        // each entry is computed inside one band, so threads change nothing.
        if m > TILE && m.saturating_mul(n).saturating_mul(k) >= (1 << 21) {
            use rayon::prelude::*;
            crate::runtime_policy::run_parallel(|| {
                c.par_chunks_mut(TILE * n).enumerate().for_each(|(bi, band)| {
                    let rows = band.len() / n;
                    matmul_band(a, b, band, bi * TILE, rows, n, k);
                });
            });
            return c;
        }
    }

    matmul_band(a, b, &mut c, 0, m, n, k);
    c
}

/// Fill `c_band` (`rows × n`) with rows `i0 .. i0 + rows` of `A × B`.
fn matmul_band(
    a: &[f64], b: &[f64], c_band: &mut [f64],
    i0: usize, rows: usize, n: usize, k: usize,
) {
    let chunks = k.div_ceil(K_CHUNK);
    let levels = (usize::BITS - chunks.leading_zeros()) as usize + 1;
    // Per row of the tile: `levels` stack slots of TILE partial sums each.
    let mut stacks = vec![0.0f64; TILE * levels * TILE];
    let mut sizes = vec![0usize; TILE * levels];
    let mut lens = [0usize; TILE];

    let mut ii = 0;
    while ii < rows {
        let ie = (ii + TILE).min(rows);
        let mut jj = 0;
        while jj < n {
            let je = (jj + TILE).min(n);
            let w = je - jj;
            lens.fill(0);

            for ch in 0..chunks {
                let p0 = ch * K_CHUNK;
                let p1 = (p0 + K_CHUNK).min(k);
                for i in ii..ie {
                    let r = i - ii;
                    let mut len = lens[r];
                    let slot = (r * levels + len) * TILE;
                    let buf = &mut stacks[slot..slot + w];
                    buf.fill(0.0);
                    let arow = (i0 + i) * k;
                    for p in p0..p1 {
                        // Separate mul + add (no FMA): same bits as the scalar loop.
                        crate::tensor_simd::simd_axpy(buf, &b[p * n + jj..p * n + je], a[arow + p], w);
                    }
                    sizes[r * levels + len] = 1;
                    len += 1;
                    while len >= 2 && sizes[r * levels + len - 1] == sizes[r * levels + len - 2] {
                        add_slot(&mut stacks, (r * levels + len - 2) * TILE, (r * levels + len - 1) * TILE, w);
                        sizes[r * levels + len - 2] *= 2;
                        len -= 1;
                    }
                    lens[r] = len;
                }
            }

            for i in ii..ie {
                let r = i - ii;
                let len = lens[r];
                // Fold from the top: slot[idx] = slot[idx] + (everything above it).
                for idx in (0..len - 1).rev() {
                    add_slot(&mut stacks, (r * levels + idx) * TILE, (r * levels + idx + 1) * TILE, w);
                }
                let base = (r * levels) * TILE;
                c_band[i * n + jj..i * n + je].copy_from_slice(&stacks[base..base + w]);
            }
            jj += TILE;
        }
        ii += TILE;
    }
}

/// `stacks[dst..dst+w] += stacks[src..src+w]`, with `dst < src` (non-overlapping).
#[inline]
fn add_slot(stacks: &mut [f64], dst: usize, src: usize, w: usize) {
    debug_assert!(dst + w <= src);
    let (lo, hi) = stacks.split_at_mut(src);
    for (d, s) in lo[dst..dst + w].iter_mut().zip(&hi[..w]) {
        *d += *s;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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

    /// Same constant with and without the `parallel` feature (audit M3:
    /// `--no-default-features` gives identical bits). Run both:
    /// `cargo test -p cjc-runtime --lib fixed_tree` and the same with
    /// `--no-default-features`. 300 x 260 x 90 takes the parallel band path when
    /// the feature is on.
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
