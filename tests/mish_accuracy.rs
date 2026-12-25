//! `mish` against a 60-digit reference (journal 0069, claim C-90).
//!
//! `ln(1 + e^x)` lost digits for negative x and all of them below x = -37, where
//! `1 + e^x` is 1: `mish(-37)` was -0.0.

use cjc_eval::Interpreter;
use cjc_runtime::tensor::Tensor;

/// `(x, bits of mish(x))`, rounded to f64 from mpmath 1.3.0 at 60 digits:
/// `x * tanh(log1p(exp(x)))`.
#[rustfmt::skip]
const REFERENCE: [(f64, u64); 35] = [
    (-700.0, 0x8167aa3cdf7f304e),
    (-300.0, 0xa5656950bb144eae),
    (-100.0, 0xb754bd7848511900),
    (-60.0, 0xbae4533788efc2d5),
    (-40.0, 0xbca87d76dc01e0ad),
    (-37.0, 0xbcec70123cc1ff62),
    (-36.5, 0xbcf7204dd9421e55),
    (-30.0, 0xbd88b172b681b638),
    (-20.0, 0xbe6621a7eb0e5925),
    (-14.471875, 0xbedf7ca1d7508ce1),
    (-10.0, 0xbf3dc0abdf6dc5a5),
    (-7.25, 0xbf7514f420c9c8f3),
    (-5.0, 0xbfa130e795f2916e),
    (-3.0, 0xbfc2a49375764d4d),
    (-2.0, 0xbfd028fbfa97a731),
    (-1.1923828125, 0xbfd3c4172949aae4),
    (-1.0, 0xbfd36aedf68a4413),
    (-0.5, 0xbfcc4154fe765f00),
    (-0.1, 0xbfad136462a6b59e),
    (-0.001, 0xbf43a67af5b39411),
    (-1e-10, 0xbdd07e1fe917444c),
    (1e-10, 0x3dd07e1fe91ed294),
    (0.001, 0x3f43abd9595f372a),
    (0.1, 0x3fb02c86bbe801e2),
    (0.5, 0x3fd804047da23fa3),
    (1.0, 0x3febaee2d0adc5e7),
    (1.5, 0x3ff6743cc4e164f5),
    (2.0, 0x3fff1a74b5bf6f63),
    (3.0, 0x4007e46c76f59296),
    (5.0, 0x4013ff8a946e8cf5),
    (10.0, 0x4023fffffe9dedbc),
    (20.0, 0x4034000000000000),
    (36.5, 0x4042400000000000),
    (40.0, 0x4044000000000000),
    (700.0, 0x4085e00000000000),
];

fn mish(xs: &[f64]) -> Vec<f64> {
    Tensor::from_vec(xs.to_vec(), &[xs.len()]).unwrap().mish().to_vec()
}

/// Distance in representable numbers; both have the same sign.
fn ulps(a: f64, b: f64) -> u64 {
    assert_eq!(a.is_sign_negative(), b.is_sign_negative(), "{a:e} and {b:e}");
    a.to_bits().abs_diff(b.to_bits())
}

#[test]
fn mish_is_within_4_ulp_of_the_reference() {
    let xs = REFERENCE.map(|(x, _)| x);
    for ((x, want), got) in REFERENCE.into_iter().zip(mish(&xs)) {
        let want = f64::from_bits(want);
        assert!(ulps(got, want) <= 4, "mish({x}) = {got:e}, reference {want:e}");
    }
}

/// For very negative x, `tanh(ln(1 + e))` is `e` to the last bit or so, on every point and not
/// only on those of the table.
#[test]
fn the_left_tail_is_x_times_exp_x() {
    let xs: Vec<f64> = (0..5000).map(|i| -40.0 - i as f64 * 0.13).collect();
    for (&x, got) in xs.iter().zip(mish(&xs)) {
        let want = x * cjc_repro::dmath::exp(x);
        assert!(got < 0.0 && ulps(got, want) <= 3, "mish({x}) = {got:e}, want {want:e}");
    }
}

/// Unchanged by the fix: signed zeros, large x, infinities and NaN.
#[test]
fn special_values() {
    let y = mish(&[0.0, -0.0, 40.0, 710.0, 1e300, f64::INFINITY, -746.0, -1e300]);
    let want = [0.0, -0.0, 40.0, 710.0, 1e300, f64::INFINITY, -0.0, -0.0];
    for (got, want) in y.into_iter().zip(want) {
        assert_eq!(got.to_bits(), f64::to_bits(want), "{got} and {want}");
    }
    // `-inf * 0`, as `silu` does. The limit is 0.
    assert!(mish(&[f64::NEG_INFINITY, f64::NAN]).iter().all(|y| y.is_nan()));
}

/// Both executors print what the tensor method computes.
#[test]
fn the_builtin_is_the_same_in_both_executors() {
    let src = "fn main() {\n    print(mish(Tensor.from_vec([-37.0, -30.0, -1.0, 2.0], [4])));\n}\n";
    let want = vec![format!("{}", Tensor::from_vec(mish(&[-37.0, -30.0, -1.0, 2.0]), &[4]).unwrap())];
    let (program, diags) = cjc_parser::parse_source(src);
    assert!(!diags.has_errors());
    let mut eval = Interpreter::new(1);
    eval.exec(&program).unwrap();
    assert_eq!(eval.output, want);
    let (_, mir) = cjc_mir_exec::run_program_with_executor(&program, 1).unwrap();
    assert_eq!(mir.output, want);
}
