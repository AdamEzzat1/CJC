//! `mean` of an array is the exact sum divided by the number of values, and the counters of the
//! accumulators never go back to zero (journal 0107).

use cjc_runtime::accumulator::{BinnedAccumulatorF32, BinnedAccumulatorF64};

/// The printed lines; the same in `cjc-eval`, MIR and `--mir-opt`.
fn run(src: &str) -> Vec<String> {
    let (program, diags) = cjc_parser::parse_source(src);
    assert!(!diags.has_errors(), "{:?}", diags.diagnostics);
    let mut eval = cjc_eval::Interpreter::new(1);
    eval.exec(&program).unwrap();
    let mir = cjc_mir_exec::run_program_with_executor(&program, 1).unwrap().1.output;
    let opt = cjc_mir_exec::run_program_optimized_with_executor(&program, 1).unwrap().1.output;
    assert_eq!((&eval.output, &eval.output), (&mir, &opt));
    eval.output
}

fn list(xs: &[f64]) -> String {
    format!("{xs:?}")
}

#[test]
fn mean_and_sum_have_the_bits_of_math_fsum() {
    let cases: Vec<Vec<f64>> = include_str!("refs/exact_mean.txt")
        .lines()
        .map(|l| l.split(' ').map(|b| f64::from_bits(u64::from_str_radix(b, 16).unwrap())).collect())
        .collect();
    assert_eq!(cases.len(), 200);
    let src: String = cases
        .iter()
        .map(|c| {
            let (xs, n) = (list(&c[2..]), c.len() - 2);
            format!("print(mean({xs}));\nprint(sum({xs}));\nprint(Tensor.from_vec({xs}, [{n}]).mean());\n")
        })
        .collect();
    let printed: Vec<u64> = run(&src).iter().map(|l| l.parse::<f64>().unwrap().to_bits()).collect();
    for (case, got) in cases.iter().zip(printed.chunks(3)) {
        let (sum, mean) = (case[0].to_bits(), case[1].to_bits());
        assert_eq!(got, [mean, sum, mean], "{:?}", &case[2..]);
    }
}

#[test]
fn mean_does_not_depend_on_the_order() {
    let mut xs = vec![1.0, 1e100, 1.0, -1e100, 1e-9, 0.1, 3e16];
    let want = run(&format!("print(mean({}));", list(&xs)));
    for k in 0..xs.len() {
        xs.rotate_left(k);
        assert_eq!(run(&format!("print(mean({}));", list(&xs))), want);
    }
    assert_eq!(run("print(mean([1.0, 1e100, 1.0, -1e100]));"), ["0.5"]);
}

#[test]
fn mean_of_special_values() {
    let src = "let inf = 1e308 * 10.0;\n\
               print(mean([inf, 1.0]), mean([1.0, -inf, 2.0]), mean([inf, -inf]), mean([inf - inf, 1.0]));\n\
               print(mean([1e308, 1e308, 1e308]), mean([1e308, 1e308, -1e308]));\n\
               print(mean([-0.0, -0.0]), mean([1, 2]), mean([7]));";
    assert_eq!(run(src), ["inf -inf NaN NaN", &format!("inf {}", 1e308 / 3.0), "0 1.5 7"]);
}

/// `n` doublings of an accumulator that has seen `x` once.
macro_rules! doubled {
    ($acc:ty, $x:expr, $n:expr) => {{
        let mut a = <$acc>::new();
        a.add($x);
        for _ in 0..$n {
            let copy = a.clone();
            a.merge(&copy);
        }
        a
    }};
}

#[test]
fn an_infinity_stays_after_2_to_the_32_of_them() {
    for n in [31, 32, 33, 64, 65] {
        for x in [f64::INFINITY, f64::NEG_INFINITY] {
            assert_eq!(doubled!(BinnedAccumulatorF64, x, n).finalize(), x, "{n} doublings");
            assert_eq!(doubled!(BinnedAccumulatorF32, x as f32, n).finalize(), x as f32, "{n} doublings");
        }
        for x in [f32::INFINITY, f32::NEG_INFINITY] {
            let mut a = doubled!(BinnedAccumulatorF32, x, n);
            a.add(x);
            assert_eq!(a.finalize(), x);
        }
        // One more infinity must not start the count again.
        let mut a = doubled!(BinnedAccumulatorF64, f64::INFINITY, n);
        a.add(f64::INFINITY);
        a.add(1.0);
        assert_eq!(a.finalize(), f64::INFINITY);
        a.add(f64::NEG_INFINITY);
        assert!(a.finalize().is_nan());
        let mut a = doubled!(BinnedAccumulatorF64, f64::NEG_INFINITY, n);
        a.add(f64::NEG_INFINITY);
        assert_eq!(a.finalize(), f64::NEG_INFINITY);
    }
}

#[test]
fn a_full_f32_bin_is_not_skipped() {
    for n in [31, 32, 33, 64, 65] {
        let mut a = doubled!(BinnedAccumulatorF32, 1.0f32, n);
        assert_eq!(a.finalize(), 2f32.powi(n));
        assert_eq!(a.count(), if n < 64 { 1 << n } else { u64::MAX });
        a.add(1.0);
        assert_eq!(a.finalize(), 2f32.powi(n));
        assert_eq!(a.count(), if n < 64 { (1 << n) + 1 } else { u64::MAX });
    }
}

#[test]
fn the_number_of_values_stops_at_the_maximum() {
    for n in [63, 64, 65, 80] {
        let mut a = doubled!(BinnedAccumulatorF64, 1.5, n);
        assert_eq!(a.finalize(), 1.5 * 2f64.powi(n));
        a.add(1.5);
        a.add_slice(&[1.5, 1.5]);
        assert_eq!(a.count(), if n < 64 { (1 << n) + 3 } else { u64::MAX });
    }
}

#[test]
fn the_limbs_have_room_for_2_to_the_100_values() {
    // A debug build stops if a limb overflows.
    let mut a = doubled!(BinnedAccumulatorF64, f64::MAX, 100);
    assert_eq!(a.finalize(), f64::INFINITY);
    a.add(1.0);
    a.merge(&doubled!(BinnedAccumulatorF64, -f64::MAX, 100));
    assert_eq!(a.finalize(), 1.0);
}
