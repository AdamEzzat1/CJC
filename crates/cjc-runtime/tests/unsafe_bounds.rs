//! Safe functions must not let a bad argument reach the raw-pointer kernels
//! (docs/journal/0014-coverage-archive-memory.md). The checks were
//! `debug_assert`s, which release builds drop.

use std::panic::catch_unwind;

use cjc_runtime::tensor_simd::{simd_axpy, simd_binop, BinOp};

#[test]
fn simd_kernels_reject_short_slices() {
    let (long, short) = (vec![1.0; 64], vec![1.0; 4]);
    for op in [BinOp::Add, BinOp::Sub, BinOp::Mul, BinOp::Div] {
        assert!(catch_unwind(|| simd_binop(&long, &short, op)).is_err());
        assert!(catch_unwind(|| simd_binop(&short, &long, op)).is_err());
    }
    assert!(catch_unwind(|| simd_axpy(&mut vec![0.0; 64], &short, 2.0, 64)).is_err());
    assert!(catch_unwind(|| simd_axpy(&mut vec![0.0; 4], &long, 2.0, 64)).is_err());
}
