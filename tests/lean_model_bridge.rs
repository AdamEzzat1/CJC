//! Bridge between the Lean model of the fixed tree and the Rust code (DAPP Phase 1 step 7,
//! `docs/program/PHASE1-STEP7-DESIGN.md` D4).
//!
//! `proofs/lean/CJCProofs/FixedTree.lean` proves that a reduction on the fixed tree does
//! not depend on the scheduler, but it proves it about the Lean definitions `splitPoint`
//! and `tree`, not about the Rust code (there is no Aeneas extraction). These tests close
//! that gap by checking, not proving, that the Rust code builds the same tree:
//!
//! 1. Lean's `splitPoint` loop, transcribed literally, equals Rust's
//!    `n.next_power_of_two() / 2` for every n in 2..=2^16 and near large powers of two.
//! 2. `fixed_tree_reduce` with a string-building combine prints exactly the shapes that
//!    Lean's `tree` printed (`tests/refs/lean_tree_shapes.txt`, from `proofs/lean/Shapes.lean`).

use cjc_runtime::fixed_tree::fixed_tree_reduce;

/// Literal transcription of the Lean definitions:
/// `pow2Go n 0 p = p`, `pow2Go n (fuel+1) p = if 2*p < n then pow2Go n fuel (2*p) else p`,
/// `splitPoint n = pow2Go n n 1`.
fn lean_split_point(n: u128) -> u128 {
    let mut p: u128 = 1;
    let mut fuel = n;
    while fuel > 0 {
        if 2 * p < n {
            p *= 2;
            fuel -= 1;
        } else {
            break;
        }
    }
    p
}

/// The split point `fixed_tree_reduce` uses (`crates/cjc-runtime/src/fixed_tree.rs`).
fn rust_split_point(n: usize) -> usize {
    n.next_power_of_two() / 2
}

#[test]
fn split_point_matches_lean_for_all_small_n() {
    for n in 2..=(1usize << 16) {
        assert_eq!(rust_split_point(n) as u128, lean_split_point(n as u128), "n = {n}");
    }
}

#[test]
fn split_point_matches_lean_near_large_powers_of_two() {
    for k in 17..=40u32 {
        let p = 1usize << k;
        for n in [p - 1, p, p + 1, p + p / 2] {
            assert_eq!(rust_split_point(n) as u128, lean_split_point(n as u128), "n = {n}");
        }
    }
}

#[test]
fn fixed_tree_shapes_match_lean_table() {
    let table = include_str!("refs/lean_tree_shapes.txt");
    let mut checked = 0;
    for line in table.lines().map(str::trim).filter(|l| !l.is_empty()) {
        let (n, lean_shape) = line.split_once(' ').expect("line is `<n> <shape>`");
        let n: usize = n.parse().expect("n is a number");
        let leaves: Vec<String> = (0..n).map(|i| i.to_string()).collect();
        let rust_shape =
            fixed_tree_reduce(&leaves, &|a: &String, b: &String| format!("({a} {b})")).unwrap();
        assert_eq!(rust_shape, lean_shape, "n = {n}");
        checked += 1;
    }
    assert_eq!(checked, 64, "table covers n = 1..=64");
}

#[test]
fn empty_input_is_none_in_both() {
    // Lean: `tree combine leaf lo 0 = none`.
    let leaves: Vec<String> = Vec::new();
    assert!(fixed_tree_reduce(&leaves, &|a: &String, b: &String| format!("({a} {b})")).is_none());
}
