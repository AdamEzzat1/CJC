//! The link between the Lean models of `lib/reduce/certs` and the code (journal 0109).
//!
//! The proofs are about models. Here the results of both are compared; that is a test, not a proof.
//! `scripts/check_lean.ps1` checks that the tables are what Lean prints today.

use std::path::Path;

use cjc_cli::pkg::attest::{agree, outputs_of};
use cjc_runtime::accumulator::{binned_sum_f64, BinnedAccumulatorF64};

/// Each line: how often the accumulator was merged with itself, the bits of the result, the values.
fn table() -> Vec<(u32, u64, Vec<f64>)> {
    let bits = |s: &str| u64::from_str_radix(s, 16).unwrap();
    include_str!("refs/lean_exact_sum.txt")
        .lines()
        .map(|line| {
            let mut words = line.split(' ');
            let doubled = words.next().unwrap().parse().unwrap();
            (doubled, bits(words.next().unwrap()), words.map(|w| f64::from_bits(bits(w))).collect())
        })
        .collect()
}

fn accumulate(values: &[f64]) -> BinnedAccumulatorF64 {
    let mut a = BinnedAccumulatorF64::new();
    values.iter().for_each(|&x| a.add(x));
    a
}

#[test]
fn the_accumulator_gives_what_the_model_gives() {
    let table = table();
    assert_eq!(table.len(), 344);
    for (doubled, want, values) in table {
        let mut a = accumulate(&values);
        for _ in 0..doubled {
            let copy = a.clone();
            a.merge(&copy);
        }
        assert_eq!(a.finalize().to_bits(), want, "{doubled} times doubled: {values:?}");
        if doubled > 0 {
            continue;
        }
        assert_eq!(binned_sum_f64(&values).to_bits(), want, "add_slice: {values:?}");
        // Two parts, merged in both orders.
        let (left, right) = values.split_at(values.len() / 3);
        for (first, second) in [(left, right), (right, left)] {
            let mut a = accumulate(first);
            a.merge(&accumulate(second));
            assert_eq!(a.finalize().to_bits(), want, "merged: {values:?}");
        }
    }
}

/// The values go through `lib/reduce`, the executors and `Tensor.sum`, which the proof leaves out.
#[test]
fn sum_exact_gives_what_the_model_gives() {
    let table: Vec<_> = table().into_iter().filter(|(doubled, ..)| *doubled == 0).collect();
    let literal = |x: &f64| match x {
        x if x.is_nan() => "0.0 / 0.0".to_string(),
        x if x.is_infinite() => format!("{}1.0 / 0.0", if *x < 0.0 { "-" } else { "" }),
        x => format!("{x:?}"),
    };
    let mut program = "import reduce\n".to_string();
    for (_, _, values) in &table {
        program += &format!("print(sum_exact([{}]));\n", values.iter().map(literal).collect::<Vec<_>>().join(", "));
    }
    let library = Path::new(env!("CARGO_MANIFEST_DIR")).join("lib/reduce");
    let lines = agree(outputs_of(&library, "test", &program).unwrap().runs).unwrap();
    assert_eq!(lines.len(), table.len());
    for (line, (_, want, values)) in lines.iter().zip(&table) {
        let got: f64 = line.parse().unwrap();
        let want = f64::from_bits(*want);
        assert!(got.to_bits() == want.to_bits() || got.is_nan() && want.is_nan(), "{got} for {want}: {values:?}");
    }
}
