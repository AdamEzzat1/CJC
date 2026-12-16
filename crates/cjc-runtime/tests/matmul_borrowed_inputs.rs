//! `Tensor::matmul` reads contiguous inputs in place and copies only views.
//! Whichever way the inputs arrive, the result must have the same bits as the
//! fixed-tree kernel run on row-major copies of them (ADR-0059).

use cjc_runtime::fixed_tree::matmul_fixed_tree;
use cjc_runtime::tensor::Tensor;

fn splitmix(seed: u64, n: usize) -> Vec<f64> {
    let mut s = seed;
    (0..n)
        .map(|_| {
            s = s.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = s;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^= z >> 31;
            (z >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0
        })
        .collect()
}

fn bits(v: &[f64]) -> Vec<u64> {
    v.iter().map(|x| x.to_bits()).collect()
}

/// Compare `a.matmul(b)` with the kernel on `to_vec` copies.
fn check(a: &Tensor, b: &Tensor, what: &str) {
    let (m, k, n) = (a.shape()[0], a.shape()[1], b.shape()[1]);
    let want = matmul_fixed_tree(&a.to_vec(), &b.to_vec(), m, n, k);
    let got = a.matmul(b).unwrap();
    assert_eq!(got.shape(), &[m, n], "{what}: shape");
    assert_eq!(bits(&got.to_vec()), bits(&want), "{what}: bits");
}

#[test]
fn contiguous_inputs() {
    for &(m, k, n) in &[(1, 1, 1), (3, 7, 5), (65, 129, 63), (70, 200, 130)] {
        let a = Tensor::from_vec(splitmix(1, m * k), &[m, k]).unwrap();
        let b = Tensor::from_vec(splitmix(2, k * n), &[k, n]).unwrap();
        check(&a, &b, &format!("{m}x{k}x{n}"));
    }
}

#[test]
fn views_are_copied_not_misread() {
    // Transposed views: strides are not row-major.
    let a = Tensor::from_vec(splitmix(3, 40 * 30), &[40, 30]).unwrap();
    let b = Tensor::from_vec(splitmix(4, 50 * 40), &[50, 40]).unwrap();
    check(&a.transpose(), &b.transpose(), "both transposed");
    check(&a.transpose(), &a, "transposed times plain, same buffer");

    // A column slice: row-major strides of the parent, so not contiguous.
    let wide = Tensor::from_vec(splitmix(5, 20 * 90), &[20, 90]).unwrap();
    let cols = wide.slice(&[(0, 20), (10, 74)]).unwrap();
    let b = Tensor::from_vec(splitmix(6, 64 * 33), &[64, 33]).unwrap();
    check(&cols, &b, "column slice");

    // A row slice that starts past row 0: non-zero offset.
    let tall = Tensor::from_vec(splitmix(7, 90 * 64), &[90, 64]).unwrap();
    check(&tall.slice(&[(5, 37), (0, 64)]).unwrap(), &b, "row slice with offset");
}

#[test]
fn buffer_longer_than_tensor() {
    // The first rows of a tensor: offset 0 and row-major strides, so it is
    // contiguous, but the buffer holds more elements than the tensor.
    let tall = Tensor::from_vec(splitmix(8, 90 * 64), &[90, 64]).unwrap();
    let top = tall.slice(&[(0, 33), (0, 64)]).unwrap();
    assert!(top.is_contiguous());
    let b = Tensor::from_vec(splitmix(9, 64 * 17), &[64, 17]).unwrap();
    check(&top, &b, "top rows");
}

#[test]
fn same_tensor_on_both_sides() {
    let a = Tensor::from_vec(splitmix(10, 48 * 48), &[48, 48]).unwrap();
    check(&a, &a, "a times a");
}

#[test]
fn threaded_size() {
    // 260^3 = 17.6 M multiply-adds >= 2^24: the banded (rayon) path when
    // the parallel feature is on.
    let n = 260;
    let a = Tensor::from_vec(splitmix(11, n * n), &[n, n]).unwrap();
    let b = Tensor::from_vec(splitmix(12, n * n), &[n, n]).unwrap();
    check(&a, &b, "260 cubed");
}
