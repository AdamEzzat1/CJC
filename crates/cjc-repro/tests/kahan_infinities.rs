//! Kahan summation with infinities (Phase 3 step 4, journal 0049). Adding an
//! infinity used to set the compensation to `inf - inf = NaN`, and the next
//! addition carried it into the sum: [inf, 1] summed to NaN.

use cjc_repro::{
    kahan_sum_f32, kahan_sum_f64, KahanAccumulatorF32, KahanAccumulatorF64, KahanAccumulatorF64x4,
    KahanAccumulatorF64x8,
};

const INF: f64 = f64::INFINITY;

/// Inputs whose plain left-to-right sum is ±inf or NaN; Kahan must agree.
fn cases() -> Vec<Vec<f64>> {
    vec![
        vec![INF, 1.0],
        vec![1.0, INF],
        vec![INF, INF],
        vec![-INF, 2.0, 3.0],
        vec![INF, -INF],
        vec![1.0, f64::NAN, 2.0],
        // The running sum overflows and stays there, as plain summation does.
        vec![1e308, 1e308, -1e308],
        vec![1e308, 1e308, 1.0, 2.0, 3.0],
        vec![INF, 1.0, INF, 2.0, 1.0, 1.0, 1.0, 1.0, 5.0],
    ]
}

fn same(a: f64, b: f64) -> bool {
    (a.is_nan() && b.is_nan()) || a == b
}

#[test]
fn every_accumulator_keeps_infinities() {
    for v in cases() {
        let want = v.iter().fold(0.0, |a, &b| a + b);
        let mut k = KahanAccumulatorF64::new();
        v.iter().for_each(|&x| k.add(x));
        let mut k4 = KahanAccumulatorF64x4::new();
        k4.add_slice(&v);
        let mut k8 = KahanAccumulatorF64x8::new();
        k8.add_slice(&v);
        for (name, got) in [("f64", k.finalize()), ("sum", kahan_sum_f64(&v)), ("x4", k4.finalize()), ("x8", k8.finalize())] {
            assert!(same(got, want), "{name} {v:?}: {got}, want {want}");
        }
        let v32: Vec<f32> = v.iter().map(|&x| x as f32).collect();
        let want32 = v32.iter().fold(0.0f32, |a, &b| a + b);
        let mut k32 = KahanAccumulatorF32::new();
        v32.iter().for_each(|&x| k32.add(x));
        for (name, got) in [("f32", k32.finalize()), ("sum32", kahan_sum_f32(&v32))] {
            assert!(same(got as f64, want32 as f64), "{name} {v32:?}: {got}, want {want32}");
        }
    }
}

#[test]
fn finite_sums_keep_their_bits() {
    // The compensation is the textbook one whenever the sum is finite.
    let v: Vec<f64> = (0..1000).map(|i| ((i * 7919) % 1000) as f64 * 1e-3 - 0.4999).collect();
    let mut k = KahanAccumulatorF64::new();
    let (mut s, mut c) = (0.0f64, 0.0f64);
    for &x in &v {
        k.add(x);
        if x != 0.0 {
            let y = x - c;
            let t = s + y;
            c = (t - s) - y;
            s = t;
        }
    }
    assert_eq!(k.finalize().to_bits(), s.to_bits());
    assert_eq!(k.compensation_bits(), c.to_bits());
}
