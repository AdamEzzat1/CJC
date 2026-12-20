//! `var` and `std` of large values (owner decision T4, docs/journal/0021).

use cjc_runtime::{accumulator::BinnedAccumulatorF64, stats, tensor::Tensor};

/// What both executors print. They must agree.
fn run(src: &str) -> Vec<f64> {
    let (program, diags) = cjc_parser::parse_source(src);
    assert!(!diags.has_errors(), "{src}");
    let mut eval = cjc_eval::Interpreter::new(0);
    eval.exec(&program).unwrap();
    let (_, mir) = cjc_mir_exec::run_program_with_executor(&program, 0).unwrap();
    assert_eq!(eval.output, mir.output);
    eval.output.iter().map(|x| x.parse().unwrap()).collect()
}

fn close(got: f64, want: f64) {
    assert!(got == want || (got / want - 1.0).abs() < 1e-15, "{got:e}, exact {want:e}");
}

#[test]
fn scripts_get_the_finite_result() {
    let out = run(r#"
let a = [1e200, -1e200];
let t = Tensor.from_vec(a, [2]);
print(t.std()); print(sd(a)); print(sample_sd(a)); print(se(a));
print(tensor_std_axis(Tensor.from_vec(a, [1, 2]), 1).get([0]));
let b = [1.2e154, -1.2e154];
let u = Tensor.from_vec(b, [2]);
print(u.var()); print(tensor_var_axis(Tensor.from_vec(b, [1, 2]), 1).get([0]));
let c = [8e300, 8e300, 8e300, 8e300, 8e300, 8e300, 8e300, 8e300, 8e300, 8e300];
let w = Tensor.from_vec(c, [10]);
print(w.var()); print(w.std()); print(variance(c)); print(sd(c));
"#);
    let r2 = 2f64.sqrt();
    let want = [1e200, r2 * 1e200, r2 * 1e200, 1e200, 1e200, 1.44e308, 1.44e308, 0.0, 0.0, 0.0, 0.0];
    assert_eq!(out.len(), want.len());
    for (got, want) in out.iter().zip(want) {
        close(*got, want);
    }
    close(stats::pop_sd(&[1e200, -1e200]).unwrap(), 1e200);
    close(stats::pop_variance(&[1.2e154, -1.2e154]).unwrap(), 1.44e308);
}

#[test]
fn a_true_overflow_is_infinite_and_bad_input_stays_bad() {
    let inf = f64::INFINITY;
    assert_eq!(stats::pop_variance(&[1e200, -1e200]).unwrap(), inf);
    assert_eq!(stats::sd(&[1.7e308, -1.7e308]).unwrap(), inf);
    assert_eq!(run("let t = Tensor.from_vec([1e200, -1e200], [2]); print(t.var());"), [inf]);
    for bad in [inf, -inf, f64::NAN] {
        assert!(stats::pop_sd(&[bad, 1.0]).unwrap().is_nan());
    }
    assert!(run("let t = Tensor.from_vec([1.0 / 0.0, 1.0], [2]); print(t.std());")[0].is_nan());
}

/// Results that were finite keep their bits, written out here as they were computed before.
#[test]
fn ordinary_data_keeps_its_bits() {
    let binned = |x: &mut dyn Iterator<Item = f64>| {
        let mut acc = BinnedAccumulatorF64::new();
        x.for_each(|v| acc.add(v));
        acc.finalize()
    };
    let mut state = 7u64;
    for round in 0..200 {
        let (rows, cols) = (1 + round % 5, 1 + round % 9);
        let x: Vec<f64> = (0..rows * cols)
            .map(|_| {
                state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                ((state >> 11) as f64 / 2f64.powi(53) - 0.4) * 10f64.powi((state % 280) as i32 - 140)
            })
            .collect();
        let old = |v: &[f64], less: usize| {
            let mean = binned(&mut v.iter().copied()) / v.len() as f64;
            binned(&mut v.iter().map(|x| (x - mean) * (x - mean))) / (v.len() - less) as f64
        };
        let t = Tensor::from_vec(x.clone(), &[rows, cols]).unwrap();
        let (var, std) = (t.var_axis(0, false).unwrap().to_vec(), t.std_axis(0, false).unwrap().to_vec());
        for c in 0..cols {
            let column: Vec<f64> = x.iter().skip(c).step_by(cols).copied().collect();
            assert_eq!(var[c].to_bits(), old(&column, 0).to_bits());
            assert_eq!(std[c].to_bits(), old(&column, 0).sqrt().to_bits());
        }
        assert_eq!(stats::pop_variance(&x).unwrap().to_bits(), old(&x, 0).to_bits());
        if x.len() > 1 {
            assert_eq!(stats::sd(&x).unwrap().to_bits(), old(&x, 1).sqrt().to_bits());
        }
    }
}
