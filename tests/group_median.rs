//! The grouped median, quantile and IQR of a data frame with NaN cells (docs/journal/0031).
//! `MEDIAN_OUT=<file>` writes the random cases for `oracles/medians.py`, `MEDIAN_CASES` sets how many.

use cjc_data::agg_kernels::{agg_median_f64, agg_quantile_f64};
use cjc_data::{Column, DataFrame, TidyAgg, TidyView};
use cjc_repro::Rng;
use std::fmt::Write;

/// Median, quantile at `p` and IQR of one group, from `summarise`.
fn summary(values: &[f64], p: f64) -> [f64; 3] {
    let v = TidyView::from_df(
        DataFrame::from_columns(vec![
            ("g".into(), Column::Int(vec![0; values.len()])),
            ("v".into(), Column::Float(values.to_vec())),
        ])
        .unwrap(),
    );
    let aggs = [
        ("m", TidyAgg::Median("v".into())),
        ("q", TidyAgg::Quantile("v".into(), p)),
        ("i", TidyAgg::Iqr("v".into())),
    ];
    let out = v.group_by(&["g"]).unwrap().summarise(&aggs).unwrap().view().materialize().unwrap();
    ["m", "q", "i"].map(|name| match out.get_column(name).unwrap() {
        Column::Float(v) => v[0],
        other => panic!("{}", other.type_name()),
    })
}

fn kernels(values: &[f64], p: f64) -> [f64; 2] {
    let all = [(0, values.len())];
    [agg_median_f64(values, &all)[0], agg_quantile_f64(values, p, &all)[0]]
}

fn bits<const N: usize>(v: [f64; N]) -> [u64; N] {
    v.map(f64::to_bits)
}

#[test]
fn a_nan_in_the_group_gives_nan() {
    for nan in [f64::NAN, -f64::NAN] {
        for values in [vec![nan], vec![nan, 1.0, 2.0], vec![1.0, nan, 2.0], vec![1.0, 2.0, 3.0, nan]] {
            assert!(summary(&values, 0.0).iter().all(|x| x.is_nan()), "{values:?}");
            assert!(kernels(&values, 0.0).iter().all(|x| x.is_nan()), "{values:?}");
        }
    }
}

#[test]
fn a_nan_stays_in_its_group() {
    let data = [1.0, f64::NAN, 3.0, 4.0, 8.0];
    let m = agg_median_f64(&data, &[(0, 2), (2, 5)]);
    assert!(m[0].is_nan());
    assert_eq!(m[1], 4.0);
}

#[test]
fn the_order_of_rows_does_not_matter() {
    let cases = std::env::var("MEDIAN_CASES").map_or(2000, |n| n.parse().unwrap());
    let mut file = String::new();
    let mut moved = 0;
    let mut rng = Rng::seeded(31);
    let mut below = |n: u64| rng.next_u64() % n;
    for _ in 0..cases {
        let n = 1 + below(60);
        let percent = [0, 0, 5, 40][below(4) as usize];
        let mut values: Vec<f64> = (0..n)
            .map(|_| match below(100) < percent {
                true => [f64::NAN, -f64::NAN][below(2) as usize],
                false => [(below(13) as f64 - 6.0) / 2.0, -0.0, below(1 << 40) as f64 / 7.0][below(3) as usize],
            })
            .collect();
        let p = below(101) as f64 / 100.0;
        let run = |v: &[f64]| std::panic::catch_unwind(|| (summary(v, p), kernels(v, p))).ok();
        let before = values.clone();
        let first = run(&values);
        for i in (1..values.len()).rev() {
            values.swap(i, below(i as u64 + 1) as usize);
        }
        let second = run(&values);
        let key = |r: &Option<([f64; 3], [f64; 2])>| r.map(|(s, k)| (bits(s), bits(k)));
        moved += (first.is_none() || key(&first) != key(&second)) as usize;
        writeln!(file, "{before:?}|{p:?}|{first:?}").unwrap();
    }
    if let Ok(path) = std::env::var("MEDIAN_OUT") {
        std::fs::write(path, file).unwrap();
    }
    assert_eq!(moved, 0, "of {cases} groups depend on the order of rows, or panic");
}
