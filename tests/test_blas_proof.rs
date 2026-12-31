//! The link between the Lean model of `lib/blas/certs/bounds.lean` and the Rust kernels (journal 0112).
//!
//! The error bounds are proved for a model. Here the results of both are compared; that is a test, not
//! a proof. `scripts/check_lean.ps1` checks that the table is what Lean prints today.

use cjc_runtime::accumulator::binned_dot_f64;
use cjc_runtime::fixed_tree::{fixed_tree_reduce, matmul_fixed_tree, tree_dot_strided};

const TABLE: &str = include_str!("refs/lean_blas.txt");

fn bits(word: &str) -> f64 {
    f64::from_bits(u64::from_str_radix(word, 16).unwrap())
}

/// The generator of `proofs/lean/BlasBits.lean`.
fn float(kind: u64, s: &mut u64) -> f64 {
    let mut next = || {
        *s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        *s >> 32
    };
    let (x, y, z) = (next(), next(), next());
    let any = ((x << 20) + (y >> 12)) % (1 << 52);
    let (e, m) = match kind {
        0 => (1015 + z % 17, any),
        1 => (873 + z % 301, any),
        2 => (483 + z % 12, any),
        _ => (1023 + z % 2 * 27, x % 4 * if y % 3 == 0 { 1 } else { 1 << 50 }),
    };
    f64::from_bits(z >> 31 << 63 | e << 52 | m)
}

/// The list grows at the front.
fn floats(kind: u64, n: usize, s: &mut u64) -> Vec<f64> {
    let mut l: Vec<f64> = (0..n).map(|_| float(kind, s)).collect();
    l.reverse();
    l
}

#[test]
fn the_kernels_give_what_the_model_gives() {
    let rows: Vec<Vec<&str>> =
        TABLE.lines().filter(|l| l.starts_with("dot ")).map(|l| l.split(' ').collect()).collect();
    assert_eq!(rows.len(), 76);
    for row in rows {
        let (kind, k) = (row[1].parse::<u64>().unwrap(), row[2].parse::<usize>().unwrap());
        let (entry, vdot) = (bits(row[3]), bits(row[4]));
        let mut s = 1000 * kind + k as u64;
        let (x, y) = (floats(kind, k, &mut s), floats(kind, k, &mut s));
        assert_eq!(tree_dot_strided(&x, 0, 1, &y, 0, 1, k).to_bits(), entry.to_bits(), "{row:?}");
        assert_eq!(binned_dot_f64(&x, &y).to_bits(), vdot.to_bits(), "{row:?}");
        // Every entry of a product of equal rows and equal columns: 5 rows and 21 columns reach the blocks
        // of the vector kernels and what is left over beside and below them.
        let (m, n) = (5, 21);
        let a = x.repeat(m);
        let b: Vec<f64> = y.iter().flat_map(|&y| vec![y; n]).collect();
        let c = matmul_fixed_tree(&a, &b, m, n, k);
        assert!(c.len() == m * n && c.iter().all(|c| c.to_bits() == entry.to_bits()), "matmul: {row:?}");
    }
}

/// The smallest float is 2^-1074, about 4.9e-324. Below the normal range the error of one product is
/// at most half of that, which is the last term of the bounds.
#[test]
fn one_tiny_product_gives_what_the_model_gives() {
    let rows: Vec<Vec<f64>> =
        TABLE.lines().filter_map(|l| l.strip_prefix("one ")).map(|l| l.split(' ').map(bits).collect()).collect();
    assert_eq!(rows.len(), 10);
    for row in &rows {
        let (entry, vdot, a, b) = (row[0], row[1], row[2], row[3]);
        // `==`: the model has one zero only.
        assert!(matmul_fixed_tree(&[a], &[b], 1, 1, 1)[0] == entry, "{row:?}");
        assert!(tree_dot_strided(&[a], 0, 1, &[b], 0, 1, 1) == entry, "{row:?}");
        assert!(binned_dot_f64(&[a], &[b]) == vdot, "{row:?}");
    }
    // Everything is lost, and then nearly a tenth: 3e-162 squared is 9e-324, and the result 2 * 2^-1074.
    assert_eq!((rows[0][2], rows[0][0]), (1e-200, 0.0));
    assert_eq!((rows[1][2], rows[1][0].to_bits()), (3e-162, 2));
}

/// The model has no largest float, so its bounds say nothing here. The code gives no finite number.
#[test]
fn an_overflow_is_never_a_finite_result() {
    assert_eq!(matmul_fixed_tree(&[1e200], &[1e200], 1, 1, 1), [f64::INFINITY]);
    // The sum is 0, but on the way there is an infinity.
    let (x, y) = ([1e308, 1e308, -1e308, -1e308], [1.0; 4]);
    assert_eq!(matmul_fixed_tree(&x, &y, 1, 1, 4), [f64::INFINITY]);
    assert_eq!(binned_dot_f64(&x, &y), 0.0);
    // In the first block an infinity, in the second one the other: NaN.
    let mut x = vec![0.0; 128];
    (x[0], x[1], x[64], x[65]) = (1e308, 1e308, -1e308, -1e308);
    assert!(matmul_fixed_tree(&x, &[1.0; 128], 1, 1, 128)[0].is_nan());
}

/// The model joins the blocks with the tree of `fixed_tree_reduce`; `matmul_fixed_tree` does not call it,
/// but streams them through a stack. Every number of blocks up to 200.
#[test]
fn the_stack_of_matmul_is_the_tree_of_the_model() {
    let mut s = 7;
    let (x, y) = (floats(0, 12_800, &mut s), floats(0, 12_800, &mut s));
    let mut differs = 0;
    for blocks in 1..=200 {
        let k = 64 * blocks;
        let sums: Vec<f64> = (0..blocks)
            .map(|b| (64 * b..64 * (b + 1)).fold(0.0, |s, p| s + x[p] * y[p]))
            .collect();
        let want = fixed_tree_reduce(&sums, &|l: &f64, r: &f64| l + r).unwrap();
        assert_eq!(matmul_fixed_tree(&x[..k], &y[..k], 1, 1, k)[0].to_bits(), want.to_bits(), "{blocks} blocks");
        differs += usize::from(sums.iter().fold(0.0, |s, x| s + x) != want);
    }
    assert!(differs > 100, "the data can tell another order: {differs}");
}

#[test]
fn a_product_and_a_sum_give_what_the_model_gives() {
    let rows: Vec<Vec<f64>> =
        TABLE.lines().filter_map(|l| l.strip_prefix("axpy ")).map(|l| l.split(' ').map(bits).collect()).collect();
    assert_eq!(rows.len(), 96);
    for row in rows {
        // `==`: the model has one zero only.
        assert!(row[1] * row[2] + row[3] == row[0], "{row:?}");
    }
}
