//! The formulas of GELU and SiLU's slope that DAPP Phase 6 found (ADR-0067, journal 0075).
//!
//! `1 + tanh k` cancelled for negative x: GELU was -0.0 below about -7.2, and its slope was 0 there
//! and NaN for a huge x. SiLU's slope lost digits as x grew.

use cjc_ad::pinn::Activation;
use cjc_ad::rules::Elementwise;
use cjc_ad::{Dual, GradGraph};
use cjc_runtime::Tensor;

/// `(x, value, slope, second derivative)`: bits of the f64 nearest to mpmath 1.3.0 at 60 digits
/// (400 for the differences), of `x / (1 + e^(-2 sqrt(2/pi) (x + 0.044715 x^3)))`.
#[rustfmt::skip]
const GELU: &[(f64, u64, u64, u64)] = &[
    (-20.0, 0x89da927dc6157d82, 0x8a4218af673aa281, 0x8aa89edc9dcd7086),
    (-15.0, 0xa84eb41c8376807f, 0xa8a7d71508247617, 0xa902767b931e1549),
    (-10.0, 0xb8447c8fd5284ffe, 0xb88d53013e7e859e, 0xb8d4d0c34a149d24),
    (-7.5, 0xbc528592962f8578, 0xbc8f4383ae8f5abb, 0xbcc9eb24775761f9),
    (-7.0, 0xbce4db0bddce48ff, 0xbd1f21e87bed5837, 0xbd56beb817185343),
    (-5.0, 0xbe8ec28d40db845c, 0xbeb9f192fc6d4ea0, 0xbee4d558bc957bfb),
    (-3.0, 0xbf6dcc2a011612b9, 0xbf87b97086a6c480, 0xbfa043d9bff8ebe2),
    (-2.0, 0xbfa73ef8961cab36, 0xbfb60a99d36889c7, 0xbfbb9db3847179f6),
    (-1.25, 0xbfc0eebdb1fc3513, 0xbfbf5bad598360cc, 0x3fb4c846d551b7f1),
    (-0.5, 0xbfc3bfa4b104180f, 0x3fc0fa05e3645b4f, 0x3fe3b23b841f8a81),
    (-0.125, 0xbfacd1196e78f266, 0x3fd9a6746cd15f80, 0x3fe9223edaf3ca89),
    (-1e-08, 0xbe35798edf50a110, 0x3fdffffff76ecaa8, 0x3fe9884533d43650),
    (1e-08, 0x3e35798ee5107764, 0x3fe0000004489aac, 0x3fe9884533d43650),
    (0.125, 0x3fb1977348c386cd, 0x3fe32cc5c9975040, 0x3fe9223edaf3ca89),
    (0.5, 0x3fd6202da77df3f9, 0x3febc17e8726e92c, 0x3fe3b23b841f8a81),
    (1.25, 0x3ff1e22849c0795e, 0x3ff1f5bad598360d, 0x3fb4c846d551b7f1),
    (2.0, 0x3fff46083b4f1aa6, 0x3ff160a99d36889c, 0xbfbb9db3847179f6),
    (3.0, 0x4007f88cf57fba7b, 0x3ff02f72e10d4d89, 0xbfa043d9bff8ebe2),
    (5.0, 0x4013fffff09eb960, 0x3ff000019f192fc7, 0xbee4d558bc957bfb),
    (7.0, 0x401bfffffffffffd, 0x3ff000000000007d, 0xbd56beb817185343),
    (10.0, 0x4024000000000000, 0x3ff0000000000000, 0xb8d4d0c34a149d24),
    (20.0, 0x4034000000000000, 0x3ff0000000000000, 0x8aa89edc9dcd7086),
];

/// The same for `x / (1 + e^-x)`.
#[rustfmt::skip]
const SILU: &[(f64, u64, u64, u64)] = &[
    (-700.0, 0x8167aa3cdf7f304e, 0x8167a19549f753b5, 0x816798edb46f771d),
    (-300.0, 0xa5656950bb144eae, 0xa565570b57781464, 0xa56544c5f3dbda1a),
    (-100.0, 0xb754bd7848511900, 0xb75488600a2753a2, 0xb7545347cbfd8e43),
    (-40.0, 0xbca87d76dc01e0ad, 0xbca7e0ba49b507dc, 0xbca743fdb7682f0b),
    (-20.0, 0xbe6621a7eaac634a, 0xbe65065f84930c36, 0xbe63eb171dc960fd),
    (-10.0, 0xbf3dc07f9d254fb8, 0xbf3ac680bc10a72b, 0xbf37cc3b0c96c4b5),
    (-5.0, 0xbfa1223a0e5e39b9, 0xbf9b2f4008500fb7, 0xbf93f79adf1baaeb),
    (-2.0, 0xbfce84152bac31af, 0xbfb73da2f385e6db, 0x3fa9a1bfa29f071e),
    (-1.5, 0xbfd1834a280394c4, 0xbfa52481e4762afe, 0x3fc3fe484f90f81a),
    (-0.5, 0xbfc829a0565978df, 0x3fd0a479d50e732e, 0x3fdc3d18ac3a6222),
    (-1e-08, 0xbe35798ee0636111, 0x3fdffffffaa19c47, 0x3fe0000000000000),
    (1e-08, 0x3e35798ee3fdb763, 0x3fe0000002af31dc, 0x3fe0000000000000),
    (0.5, 0x3fd3eb2fd4d34391, 0x3fe7adc31578c669, 0x3fdc3d18ac3a6222),
    (1.5, 0x3ff39f2d75ff1acf, 0x3ff0a9240f23b158, 0x3fc3fe484f90f81a),
    (2.0, 0x3ffc2f7d5a8a79ca, 0x3ff173da2f385e6e, 0x3fa9a1bfa29f071e),
    (5.0, 0x4013ddbb8be3438d, 0x3ff06cbd0021403f, 0xbf93f79adf1baaeb),
    (10.0, 0x4023ffc47f00c5b5, 0x3ff001ac680bc10a, 0xbf37cc3b0c96c4b5),
    (20.0, 0x4033ffffff4ef2c1, 0x3ff000000a832fc2, 0xbe63eb171dc960fd),
    (36.0, 0x4041ffffffffffff, 0x3ff0000000000025, 0xbd01c22feadbbe65),
    (40.0, 0x4044000000000000, 0x3ff0000000000001, 0xbca743fdb7682f0b),
    (100.0, 0x4059000000000000, 0x3ff0000000000000, 0xb7545347cbfd8e43),
    (700.0, 0x4085e00000000000, 0x3ff0000000000000, 0x816798edb46f771d),
];

/// Distance in representable numbers. A wrong sign or a NaN is infinitely far.
fn ulps(got: f64, want: f64) -> f64 {
    if got.is_nan() || got.is_sign_negative() != want.is_sign_negative() {
        return f64::INFINITY;
    }
    got.to_bits().abs_diff(want.to_bits()) as f64
}

fn slope(op: Elementwise, x: f64) -> f64 {
    op.pullback(x, op.fwd(x), 1.0)
}

/// `f''`, as the forward-over-reverse Hessian computes it.
fn second(op: Elementwise, x: f64) -> f64 {
    let x = Dual::new(x, 1.0);
    op.pullback(x, op.fwd(x), Dual::new(1.0, 0.0)).deriv
}

#[test]
fn gelu_matches_the_reference() {
    for &(x, y, d, h) in GELU {
        // 4, 8 and 32 ulp for |x| <= 2. Beyond, `e^2k` counts. `2k` has four roundings: the constant,
        // the cubic term, the sum and the last product. Each moves `e^2k` by at most |2k| ulp.
        let two_k = 1.6 * (x.abs() + 0.044715 * x.abs().powi(3));
        let tail = if x.abs() > 2.0 { 4.0 * two_k } else { 0.0 };
        let left = if x < 0.0 { tail } else { 0.0 };
        for (name, got, want, limit) in [
            ("value", Elementwise::Gelu.fwd(x), y, 4.0 + left),
            ("slope", slope(Elementwise::Gelu, x), d, 8.0 + left),
            ("second", second(Elementwise::Gelu, x), h, 32.0 + tail),
        ] {
            let want = f64::from_bits(want);
            let off = ulps(got, want);
            assert!(off <= limit, "GELU {name} at {x}: {got:e}, want {want:e}, off by {off} ulp of {limit}");
        }
    }
}

#[test]
fn silu_matches_the_reference() {
    for &(x, y, d, h) in SILU {
        for (name, got, want, limit) in [
            ("value", Elementwise::Silu.fwd(x), y, 3.0),
            ("slope", slope(Elementwise::Silu, x), d, 4.0),
            ("second", second(Elementwise::Silu, x), h, 8.0),
        ] {
            let want = f64::from_bits(want);
            let off = ulps(got, want);
            assert!(off <= limit, "SiLU {name} at {x}: {got:e}, want {want:e}, off by {off} ulp of {limit}");
        }
    }
}

/// Between the points of the table: GELU and its slope change sign only where they should, and
/// `gelu(x) - gelu(-x) = x`, `slope(x) + slope(-x) = 1`.
#[test]
fn the_two_halves_fit_together() {
    for i in 1..6000 {
        let x = i as f64 * 0.003;
        let (p, n) = (Elementwise::Gelu.fwd(x), Elementwise::Gelu.fwd(-x));
        assert!(n < 0.0 && (p - n - x).abs() <= 4.0 * f64::EPSILON * x, "gelu at {x}: {p:e}, {n:e}");
        for op in [Elementwise::Gelu, Elementwise::Silu] {
            let (p, n) = (slope(op, x), slope(op, -x));
            assert!((p + n - 1.0).abs() <= 6.0 * f64::EPSILON, "{op:?} slope at {x}: {p:e}, {n:e}");
        }
    }
}

#[test]
fn special_values() {
    let op = Elementwise::Gelu;
    for (x, y, d) in [
        (0.0, 0.0, 0.5),
        (-0.0, -0.0, 0.5),
        (40.0, 40.0, 1.0),
        (1e155, 1e155, 1.0),
        (1e300, 1e300, 1.0),
    ] {
        assert_eq!((op.fwd(x).to_bits(), slope(op, x)), (f64::to_bits(y), d), "gelu at {x:e}");
    }
    // The slope was NaN beyond about 1e154.
    for x in [-40.0, -1e155, -1e300] {
        assert_eq!((op.fwd(x).to_bits(), slope(op, x)), ((-0.0f64).to_bits(), 0.0), "gelu at {x:e}");
    }
    assert_eq!(op.fwd(f64::INFINITY), f64::INFINITY);
    assert!(op.fwd(f64::NAN).is_nan() && slope(op, f64::NAN).is_nan());
    for (x, d) in [(0.0, 0.5), (-0.0, 0.5), (1e300, 1.0), (-1e300, 0.0)] {
        assert_eq!(slope(Elementwise::Silu, x), d, "silu slope at {x:e}");
    }
}

/// The value is computed in two crates and on `Dual`, and `e^-2k` overflows below x = -24.
#[test]
fn gelu_has_one_value_on_every_path() {
    let xs: Vec<f64> = (-300..300).map(|i| i as f64 * 0.11).chain([-1e300, 1e300]).collect();
    let input = Tensor::from_vec_unchecked(xs.clone(), &[xs.len()]);
    let mut g = GradGraph::new();
    let x = g.parameter(input.clone());
    let y = g.gelu(x);
    let first = g.tensor(y).to_vec();
    g.reforward(x, y).unwrap();
    let (runtime, again) = (input.gelu().to_vec(), g.tensor(y).to_vec());
    let loss = g.sum(y);
    g.backward(loss);
    let grad = g.grad(x).unwrap().to_vec();
    let layer = Elementwise::of_activation(Activation::Gelu).unwrap();
    for (i, &x) in xs.iter().enumerate() {
        let dual = layer.fwd(Dual::new(x, 1.0));
        for v in [first[i], again[i], runtime[i], dual.value] {
            assert_eq!(v.to_bits(), Elementwise::Gelu.fwd(x).to_bits(), "gelu at {x:e}");
        }
        assert_eq!(grad[i].to_bits(), slope(Elementwise::Gelu, x).to_bits(), "slope at {x:e}");
        assert_eq!(dual.deriv, grad[i], "forward and reverse slope at {x:e}");
    }
}
