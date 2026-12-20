//! -0 and 0 are tied in ranks, and data-frame ranks end on NaN (docs/journal/0027).

use cjc_data::{Column, DExpr, DataFrame, TidyView};
use cjc_runtime::{hypothesis as h, stats as s};

const X: [f64; 4] = [0.0, -0.0, 2.5, -1.0];
const PLAIN: [f64; 4] = [0.0, 0.0, 2.5, -1.0];

#[test]
fn both_zeros_are_tied() {
    assert_eq!(s::rank(&X), [2.5, 2.5, 4.0, 1.0]);
    assert_eq!(s::dense_rank(&X), [2.0, 2.0, 3.0, 1.0]);
    assert_eq!(s::cume_dist(&X).unwrap(), [0.75, 0.75, 1.0, 0.25]);
    assert_eq!(s::percent_rank_fn(&X).unwrap(), s::percent_rank_fn(&PLAIN).unwrap());
    assert_eq!(s::percentile_rank(&X, -0.0).unwrap(), 0.5);
    // Tied values keep the order they came in.
    assert_eq!(s::row_number(&X), [2.0, 3.0, 4.0, 1.0]);
    assert_eq!(s::ntile(&X, 4).unwrap(), [2.0, 3.0, 4.0, 1.0]);
}

#[test]
fn mode_counts_both_zeros() {
    let m = s::mode(&[0.0, -0.0, -0.0, 2.5, 2.5]).unwrap();
    assert_eq!(m.to_bits(), 0.0f64.to_bits());
    // Split, each zero appears once and 2.5 would win.
    assert_eq!(s::mode(&[0.0, -0.0, 0.0, -0.0, 2.5, 2.5, 2.5]).unwrap(), 0.0);
}

#[test]
fn correlations_and_tests_do_not_see_the_sign() {
    let y = [1.0, 2.0, 3.0, 0.5];
    assert_eq!(s::spearman_cor(&X, &y).unwrap(), s::spearman_cor(&PLAIN, &y).unwrap());
    assert_eq!(s::kendall_cor(&X, &y).unwrap(), s::kendall_cor(&PLAIN, &y).unwrap());
    assert_eq!(s::kendall_cor(&y, &X).unwrap(), s::kendall_cor(&y, &PLAIN).unwrap());
    let (a, b) = (h::mann_whitney(&[-0.0, 1.0], &[0.0, 2.0]).unwrap(), h::mann_whitney(&[0.0, 1.0], &[0.0, 2.0]).unwrap());
    assert_eq!((a.u_statistic, a.p_value), (b.u_statistic, b.p_value));
    let (a, b) = (h::kruskal_wallis(&[&[-0.0, 1.0], &[0.0, 2.0]]).unwrap(), h::kruskal_wallis(&[&[0.0, 1.0], &[0.0, 2.0]]).unwrap());
    assert_eq!((a.h_statistic, a.p_value), (b.h_statistic, b.p_value));
}

#[test]
fn other_neighbours_stay_apart() {
    assert_eq!(s::dense_rank(&[5e-324, -5e-324, -0.0, f64::INFINITY, f64::NEG_INFINITY]), [4.0, 2.0, 3.0, 5.0, 1.0]);
}

#[test]
fn data_frame_ranks_end_on_nan() {
    let (tx, rx) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        let x = Column::Float(vec![2.0, f64::NAN, -0.0, 0.0, f64::NAN]);
        let v = TidyView::from_df(DataFrame::from_columns(vec![("x".into(), x)]).unwrap());
        let col = || Box::new(DExpr::Col("x".into()));
        let out = v.mutate(&[("r", DExpr::Rank(col())), ("d", DExpr::DenseRank(col()))]).unwrap().view().materialize().unwrap();
        tx.send(format!("{:?} {:?}", out.get_column("r").unwrap(), out.get_column("d").unwrap())).unwrap();
    });
    let got = rx.recv_timeout(std::time::Duration::from_secs(30)).expect("rank did not end");
    assert_eq!(got, "Float([3.0, 4.5, 1.5, 1.5, 4.5]) Int([2, 3, 1, 1, 3])");
}
