//! DAPP Phase 1 step 1: `binned_dot_f64` and the accumulator codegen changes
//! (docs/program/PHASE1-STEP1-DESIGN.md, docs/ASM-GAP-ANALYSIS.md G-1..G-3).
//!
//! The contract is "no output bit changes": every test compares against the
//! pre-change formula, re-implemented here as `reference_*` exactly as it was
//! written in `builtins.rs` / `optimize.rs` / `sparse_solvers.rs` before.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

use cjc_runtime::accumulator::{binned_dot_f64, binned_sum_f64, BinnedAccumulatorF64};

// ---------------------------------------------------------------------------
// Per-thread allocation counter (tests run on parallel threads).
// ---------------------------------------------------------------------------

struct CountingAlloc;

thread_local! {
    static ALLOCS: Cell<u64> = const { Cell::new(0) };
}

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let _ = ALLOCS.try_with(|c| c.set(c.get() + 1));
        System.alloc(layout)
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        System.dealloc(ptr, layout)
    }
}

#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

fn allocs() -> u64 {
    ALLOCS.with(|c| c.get())
}

// ---------------------------------------------------------------------------
// Inputs: SplitMix64, so every run sees the same values.
// ---------------------------------------------------------------------------

struct SplitMix64(u64);

impl SplitMix64 {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    /// Uniform in [-1, 1).
    fn unit(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0
    }
    /// Any finite or special f64 bit pattern, biased toward hard cases.
    fn wild(&mut self) -> f64 {
        const SPECIAL: [f64; 12] = [
            0.0,
            -0.0,
            f64::MIN_POSITIVE,
            -f64::MIN_POSITIVE,
            5e-324,
            -5e-324,
            f64::MAX,
            -f64::MAX,
            1e300,
            -1e-300,
            1.0,
            -1.0,
        ];
        let r = self.next_u64();
        match r % 8 {
            0 => SPECIAL[(r >> 8) as usize % SPECIAL.len()],
            1 => f64::from_bits(self.next_u64()), // any pattern, incl. NaN/Inf
            _ => self.unit() * 2f64.powi(((r >> 16) % 600) as i32 - 300),
        }
    }
}

fn reference_dot(a: &[f64], b: &[f64]) -> f64 {
    let products: Vec<f64> = a.iter().zip(b.iter()).map(|(x, y)| x * y).collect();
    binned_sum_f64(&products)
}

/// The old `BinnedAccumulatorF64::add` loop, kept as the model for `add_slice`.
fn reference_sum_by_add(values: &[f64]) -> f64 {
    let mut acc = BinnedAccumulatorF64::new();
    for &v in values {
        acc.add(v);
    }
    acc.finalize()
}

fn same_bits(x: f64, y: f64) -> bool {
    // NaN payloads are not part of the contract: finalize returns f64::NAN.
    (x.is_nan() && y.is_nan()) || x.to_bits() == y.to_bits()
}

// ---------------------------------------------------------------------------
// Unit: bit identity with the old formula.
// ---------------------------------------------------------------------------

#[test]
fn dot_matches_old_formula_uniform() {
    let mut rng = SplitMix64(0x5EED_0001);
    for &n in &[0usize, 1, 2, 7, 64, 1000, 100_000] {
        let a: Vec<f64> = (0..n).map(|_| rng.unit()).collect();
        let b: Vec<f64> = (0..n).map(|_| rng.unit()).collect();
        let new = binned_dot_f64(&a, &b);
        let old = reference_dot(&a, &b);
        assert!(same_bits(new, old), "n={n}: new {new:e} old {old:e}");
    }
}

#[test]
fn dot_matches_old_formula_wild_values() {
    let mut rng = SplitMix64(0x5EED_0002);
    for trial in 0..2000 {
        let n = (rng.next_u64() % 40) as usize;
        let a: Vec<f64> = (0..n).map(|_| rng.wild()).collect();
        let b: Vec<f64> = (0..n).map(|_| rng.wild()).collect();
        let new = binned_dot_f64(&a, &b);
        let old = reference_dot(&a, &b);
        assert!(same_bits(new, old), "trial {trial}: new {new:e} old {old:e}\na={a:?}\nb={b:?}");
    }
}

#[test]
fn dot_special_values() {
    let inf = f64::INFINITY;
    let cases: [(&[f64], &[f64], f64); 6] = [
        (&[], &[], 0.0),
        (&[-0.0], &[1.0], 0.0),           // exact zero sum is +0.0
        (&[inf], &[1.0], inf),
        (&[inf, -inf], &[1.0, 1.0], f64::NAN),
        (&[0.0], &[inf], f64::NAN),       // 0 · inf = NaN
        (&[1e308, 1e308, -1e308], &[10.0, 1.0, 10.0], f64::NAN), // products round to +inf, -inf
    ];
    for (a, b, want) in cases {
        let got = binned_dot_f64(a, b);
        assert!(same_bits(got, reference_dot(a, b)), "{a:?}·{b:?}");
        assert!(same_bits(got, want), "{a:?}·{b:?} = {got:e}, want {want:e}");
    }
}

#[test]
fn dot_exact_cancellation() {
    // Rounded products 1e16, 1, -1e16: exact sum 1. Naive left-to-right gives 0.
    let a = [1e16, 1.0, -1e16];
    let b = [1.0, 1.0, 1.0];
    assert_eq!(binned_dot_f64(&a, &b), 1.0);
}

#[test]
fn dot_uses_shorter_length_like_zip() {
    let a = [1.0, 2.0, 3.0];
    let b = [4.0, 5.0];
    assert_eq!(binned_dot_f64(&a, &b), 14.0);
    assert!(same_bits(binned_dot_f64(&a, &b), reference_dot(&a, &b)));
}

#[test]
fn add_slice_matches_add_loop() {
    let mut rng = SplitMix64(0x5EED_0003);
    for trial in 0..2000 {
        let n = (rng.next_u64() % 64) as usize;
        let v: Vec<f64> = (0..n).map(|_| rng.wild()).collect();
        let a = binned_sum_f64(&v);
        let b = reference_sum_by_add(&v);
        assert!(same_bits(a, b), "trial {trial}: {a:e} vs {b:e} on {v:?}");
    }
}

#[test]
fn add_slice_then_merge_matches_single_pass() {
    // Chunked add_slice + merge must equal one pass (pending bookkeeping moved
    // into locals by G-1; merge reads it).
    let mut rng = SplitMix64(0x5EED_0004);
    let v: Vec<f64> = (0..10_007).map(|_| rng.wild()).filter(|x| x.is_finite()).collect();
    let whole = binned_sum_f64(&v);
    for chunk in [1usize, 3, 64, 1000] {
        let mut acc = BinnedAccumulatorF64::new();
        for c in v.chunks(chunk) {
            let mut part = BinnedAccumulatorF64::new();
            part.add_slice(c);
            acc.merge(&part);
        }
        assert!(same_bits(acc.finalize(), whole), "chunk {chunk}");
    }
}

// ---------------------------------------------------------------------------
// Determinism: repeat and permutation.
// ---------------------------------------------------------------------------

#[test]
fn dot_is_repeatable_and_order_invariant() {
    let mut rng = SplitMix64(0x5EED_0005);
    let n = 4096;
    let a: Vec<f64> = (0..n).map(|_| rng.wild()).filter(|x| x.is_finite()).take(n / 2).collect();
    let b: Vec<f64> = (0..a.len()).map(|_| rng.unit() * 1e10).collect();
    let first = binned_dot_f64(&a, &b);
    assert!(same_bits(first, binned_dot_f64(&a, &b)));
    // Deterministic Fisher-Yates permutation of the pairs.
    let mut idx: Vec<usize> = (0..a.len()).collect();
    for i in (1..idx.len()).rev() {
        let j = (rng.next_u64() % (i as u64 + 1)) as usize;
        idx.swap(i, j);
    }
    let pa: Vec<f64> = idx.iter().map(|&i| a[i]).collect();
    let pb: Vec<f64> = idx.iter().map(|&i| b[i]).collect();
    assert!(same_bits(first, binned_dot_f64(&pa, &pb)));
}

// ---------------------------------------------------------------------------
// Allocation: the point of G-3.
// ---------------------------------------------------------------------------

#[test]
fn dot_allocates_nothing() {
    let a: Vec<f64> = (0..10_000).map(|i| i as f64 * 0.5).collect();
    let b: Vec<f64> = (0..10_000).map(|i| 1.0 / (i as f64 + 1.0)).collect();
    let before = allocs();
    let r = binned_dot_f64(&a, &b);
    let after = allocs();
    assert_eq!(after - before, 0, "binned_dot_f64 allocated");
    // And the old formula did allocate (keeps this test honest).
    let before = allocs();
    let old = reference_dot(&a, &b);
    assert!(allocs() - before >= 1);
    assert!(same_bits(r, old));
}

// ---------------------------------------------------------------------------
// Integration + parity: the `dot` builtin in both executors.
// ---------------------------------------------------------------------------

fn run_eval(src: &str) -> Vec<String> {
    let (program, diags) = cjc_parser::parse_source(src);
    assert!(!diags.has_errors(), "parse errors");
    let mut interp = cjc_eval::Interpreter::new(42);
    interp.exec(&program).expect("eval failed");
    interp.output
}

fn run_mir(src: &str) -> Vec<String> {
    let (program, _) = cjc_parser::parse_source(src);
    let (_, ex) = cjc_mir_exec::run_program_with_executor(&program, 42).expect("mir failed");
    ex.output
}

fn fmt_list(v: &[f64]) -> String {
    v.iter().map(|x| format!("{x:?}")).collect::<Vec<_>>().join(", ")
}

#[test]
fn dot_builtin_parity_and_bits() {
    let mut rng = SplitMix64(0x5EED_0006);
    for &n in &[1usize, 5, 33, 257] {
        let a: Vec<f64> = (0..n).map(|_| rng.unit() * 1e8).collect();
        let b: Vec<f64> = (0..n).map(|_| rng.unit()).collect();
        let src = format!(
            "let a = Tensor.from_vec([{}], [{n}]);\nlet b = Tensor.from_vec([{}], [{n}]);\nprint(dot(a, b));\n",
            fmt_list(&a),
            fmt_list(&b)
        );
        let e = run_eval(&src);
        let m = run_mir(&src);
        assert_eq!(e, m, "executor parity, n={n}");
        let printed: f64 = e[0].trim().parse().expect("float output");
        assert!(same_bits(printed, reference_dot(&a, &b)), "n={n}: printed {printed:e}");
    }
}

#[test]
fn dot_builtin_cancellation_both_executors() {
    let src = "let a = Tensor.from_vec([1e16, 1.0, -1e16], [3]);\n\
               let b = Tensor.from_vec([1.0, 1.0, 1.0], [3]);\n\
               print(dot(a, b));\n";
    let e = run_eval(src);
    assert_eq!(e, run_mir(src));
    assert_eq!(e[0].trim().parse::<f64>().unwrap(), 1.0);
}
