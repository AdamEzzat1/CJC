//! Equal scores count as half a win in `auc_roc` (docs/journal/0028).

use cjc_runtime::ml::auc_roc;

/// The share of (positive, negative) pairs that the positive wins, with a tie as half.
fn by_pairs(scores: &[f64], labels: &[bool]) -> f64 {
    let (mut halves, mut pairs) = (0, 0);
    for (a, _) in scores.iter().zip(labels).filter(|p| *p.1) {
        for (b, _) in scores.iter().zip(labels).filter(|p| !*p.1) {
            halves += if a > b { 2 } else { i32::from(a == b) };
            pairs += 2;
        }
    }
    halves as f64 / pairs as f64
}

#[test]
fn a_tie_is_half_a_win_in_any_order() {
    assert_eq!(auc_roc(&[0.5, 0.5], &[true, false]).unwrap(), 0.5);
    assert_eq!(auc_roc(&[0.5, 0.5], &[false, true]).unwrap(), 0.5);
    assert_eq!(auc_roc(&[-0.0, 0.0], &[true, false]).unwrap(), 0.5);
    assert_eq!(auc_roc(&[0.9, 0.5, 0.5, 0.1], &[true, false, true, false]).unwrap(), 0.875);
}

#[test]
fn it_equals_the_count_of_pairs_and_ignores_row_order() {
    let mut rng = cjc_repro::Rng::seeded(1);
    let mut tried = 0;
    for _ in 0..500 {
        let n = 2 + (rng.next_u64() % 30) as usize;
        let mut rows: Vec<(f64, bool)> =
            (0..n).map(|_| ((rng.next_u64() % 6) as f64 / 4.0, rng.next_u64() % 2 == 0)).collect();
        if rows.iter().all(|r| r.1) || rows.iter().all(|r| !r.1) {
            continue;
        }
        tried += 1;
        let auc = |rows: &[(f64, bool)]| {
            let (s, l): (Vec<f64>, Vec<bool>) = rows.iter().copied().unzip();
            (auc_roc(&s, &l).unwrap(), by_pairs(&s, &l))
        };
        let (got, want) = auc(&rows);
        assert!((got - want).abs() < 1e-12, "{rows:?}: {got}, not {want}");
        rows.reverse();
        assert_eq!(auc(&rows).0.to_bits(), got.to_bits());
    }
    assert!(tried > 400);
}

#[test]
fn scores_without_ties_keep_their_bits() {
    let scores = [0.9, 0.8, 0.7, 0.6, 0.55, 0.4, 0.3];
    let auc = auc_roc(&scores, &[true, true, false, true, false, true, false]).unwrap();
    assert_eq!(auc.to_bits(), BITS);
}

/// From the code before journal 0028.
const BITS: u64 = 4604930618986332160;
