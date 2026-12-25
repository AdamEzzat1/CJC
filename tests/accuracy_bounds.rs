//! The error bounds of `docs/spec/ACCURACY-BOUNDS.md`, against exact references
//! (`tests/refs/accuracy_bounds.py`, Python fractions and mpmath).

use cjc_repro::dmath;
use cjc_runtime::accumulator::binned_dot_f64;
use cjc_runtime::fixed_tree::{fixed_tree_reduce, K_CHUNK};
use cjc_runtime::tensor::Tensor;

const REFS: &str = include_str!("refs/accuracy_bounds.txt");
/// Half the gap between 1 and the next double: the largest relative error of one rounding.
const U: f64 = f64::EPSILON / 2.0;
/// Proved by `oracles/exp_bound.py` for normal and subnormal results.
const EXP_BOUND_ULP: f64 = 1.0216;

fn parse(line: &str) -> Vec<&str> {
    line.split(' ').collect()
}

fn double(hex: &str) -> f64 {
    f64::from_bits(u64::from_str_radix(hex, 16).unwrap())
}

// -- The inputs, as in accuracy_bounds.py ------------------------------------

struct SplitMix64(u64);

impl SplitMix64 {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    fn unit(&mut self) -> f64 {
        0.5 + (self.next() >> 12) as f64 * 2f64.powi(-53)
    }
    fn signed(&mut self, exponents: i32) -> f64 {
        let r = self.next();
        let sign = if r & 1 == 1 { -1.0 } else { 1.0 };
        let exponent = ((r >> 8) % (2 * exponents as u64 + 1)) as i32 - exponents;
        self.unit() * sign * 2f64.powi(exponent)
    }
}

const KINDS: [&str; 5] = ["positive", "mixed", "cancel", "subnormal", "lost"];

fn inputs(kind: &str, k: usize) -> (Vec<f64>, Vec<f64>) {
    let number = KINDS.iter().position(|x| *x == kind).unwrap();
    let mut g = SplitMix64((k * 10 + number) as u64);
    // A tuple evaluates its left element first, as in Python.
    let pairs: Vec<(f64, f64)> = match kind {
        "positive" => (0..k).map(|_| (g.unit(), g.unit())).collect(),
        "mixed" => (0..k).map(|_| (g.signed(30), g.signed(30))).collect(),
        "cancel" => {
            let mut pairs: Vec<_> = (0..k / 2).map(|_| (g.signed(10), g.unit())).collect();
            let undo: Vec<_> = pairs.iter().map(|(a, b)| (-a, b * (1.0 + 2f64.powi(-40)))).collect();
            pairs.extend(undo);
            pairs.extend(vec![(2f64.powi(-30), 1.0); k % 2]);
            pairs
        }
        "subnormal" => {
            (0..k).map(|_| (g.signed(3) * 2f64.powi(-540), g.signed(3) * 2f64.powi(-530))).collect()
        }
        _ => (0..k).map(|i| (if i == 0 { 1.0 } else { 2f64.powi(-53) }, 1.0)).collect(),
    };
    pairs.into_iter().unzip()
}

// -- The bounds --------------------------------------------------------------

/// The most roundings that one product of a `matmul` entry of inner length `k` goes through.
fn roundings(k: usize) -> usize {
    // One for the product. In its chunk the first add, to 0, is exact, so 63 more at most.
    let in_chunk = k.min(K_CHUNK);
    // Then one for each level of the tree above the chunks.
    let chunks = k.div_ceil(K_CHUNK).max(1);
    in_chunk + chunks.next_power_of_two().trailing_zeros() as usize
}

/// What `k` products may lose below the normal range: half the smallest double each. The reference
/// is itself rounded there, which counts as one more. Rounded up to a double.
fn lost_below_normal(k: usize) -> f64 {
    (k + 1).div_ceil(2) as f64 * f64::from_bits(1)
}

/// The error of one entry, given an upper bound of the sum of |a b|.
fn matmul_bound(k: usize, size: f64) -> f64 {
    let m = roundings(k) as f64 * U;
    let gamma = m / (1.0 - m);
    // The last factor covers the roundings made here.
    (gamma * size + lost_below_normal(k) * (1.0 + gamma)) * (1.0 + 8.0 * U)
}

/// |computed - (high + low)|. The difference of near values is exact.
fn error(computed: f64, high: f64, low: f64) -> f64 {
    ((computed - high) - low).abs()
}

fn dot_lines() -> impl Iterator<Item = (&'static str, usize, [f64; 5])> {
    REFS.lines().filter(|l| l.starts_with("dot ")).map(|line| {
        let f = parse(line);
        (f[1], f[2].parse().unwrap(), [3, 4, 5, 6, 7].map(|i| double(f[i])))
    })
}

#[test]
fn the_formula_counts_the_roundings_of_the_tree() {
    for k in 1..=5000 {
        let chunks: Vec<usize> = (0..k).step_by(K_CHUNK).map(|p| (k - p).min(K_CHUNK)).collect();
        let deepest = fixed_tree_reduce(&chunks, &|l, r| l.max(r) + 1).unwrap();
        assert_eq!(roundings(k), deepest, "k = {k}");
    }
    assert_eq!([1, 64, 65, 4096].map(roundings), [1, 64, 65, 70]);
}

#[test]
fn matmul_is_within_its_bound() {
    let mut cases = 0;
    let mut worst: (f64, String) = (0.0, String::new());
    for (kind, k, [high, low, size, ..]) in dot_lines() {
        let (a, b) = inputs(kind, k);
        // The same entry nine by seventeen times, so that every kernel and its edges compute it.
        let left = Tensor::from_vec(a.repeat(9), &[9, k]).unwrap();
        let right = Tensor::from_vec(b.iter().flat_map(|&x| [x; 17]).collect(), &[k, 17]).unwrap();
        for entry in left.matmul(&right).unwrap().to_vec() {
            let (e, bound) = (error(entry, high, low), matmul_bound(k, size));
            assert!(e <= bound, "{kind} k = {k}: error {e:e}, bound {bound:e}");
            if e / bound > worst.0 {
                worst = (e / bound, format!("{kind} k = {k}"));
            }
        }
        cases += 1;
    }
    println!("matmul: worst error / bound {:.4} at {}", worst.0, worst.1);
    assert_eq!(cases, 80);
}

#[test]
fn a_plain_loop_exceeds_the_bound_of_the_tree() {
    // So the bound says something about the tree, and `lost` is a hard input.
    let (a, b) = inputs("lost", 4096);
    let plain: f64 = a.iter().zip(&b).map(|(x, y)| x * y).sum();
    let [high, low, size, ..] = dot_lines().find(|c| (c.0, c.1) == ("lost", 4096)).unwrap().2;
    assert!(error(plain, high, low) > 50.0 * matmul_bound(4096, size));
}

#[test]
fn dot_and_sum_round_once() {
    for (kind, k, [high, low, size, rounded, total]) in dot_lines() {
        let (a, b) = inputs(kind, k);
        let dot = binned_dot_f64(&a, &b);
        assert_eq!(dot.to_bits(), rounded.to_bits(), "dot {kind} k = {k}");
        // Against the exact products: half an ulp of the result, and one rounding for each product.
        let ulp = f64::from_bits(dot.abs().to_bits() + 1) - dot.abs();
        let bound = (ulp / 2.0 + U * size + lost_below_normal(k)) * (1.0 + 8.0 * U);
        assert!(error(dot, high, low) <= bound, "dot {kind} k = {k}");
        let sum = Tensor::from_vec(a, &[k]).unwrap().sum();
        assert_eq!(sum.to_bits(), total.to_bits(), "sum {kind} k = {k}");
    }
}

#[test]
fn exp_is_within_its_bound() {
    let mut worst = 0.0f64;
    let mut cases = 0;
    for line in REFS.lines().filter(|l| l.starts_with("exp ")) {
        let f = parse(line);
        let (x, high, low) = (double(f[1]), double(f[2]), double(f[3]));
        // The ulp of the exact value: of the double below it, when it lies just below a power of two.
        let below = if low < 0.0 { f64::from_bits(high.to_bits() - 1) } else { high };
        let ulp = f64::from_bits(below.to_bits() + 1) - below;
        let e = error(dmath::exp(x), high, low) / ulp;
        assert!(e <= EXP_BOUND_ULP, "exp({x:e}): {e} ulp");
        worst = worst.max(e);
        cases += 1;
    }
    println!("exp: worst {worst:.4} ulp");
    assert_eq!(cases, 21);
    // The first case was found by search. If this fails, `exp` or the reference changed.
    assert!((worst - 0.895).abs() < 0.001, "{worst}");
}

#[test]
fn exp_beyond_its_range() {
    // The largest argument with a finite result; its value is among the references.
    assert!(dmath::exp(709.782712893384).is_finite());
    assert_eq!(dmath::exp(709.7827128933841), f64::INFINITY);
    assert_eq!(dmath::exp(-745.1332191019412).to_bits(), 0);
    assert_eq!(dmath::exp(-745.1332191019411).to_bits(), 1);
}
