//! The learning gate of Phase 6 step 1: `dominates` and `first_front`.

use cjc_evolve::{crowding, dominates, first_front, fronts};

#[test]
fn dominates_on_small_examples() {
    assert!(dominates(&[1.0, 2.0], &[2.0, 2.0]), "better in one, equal in the other");
    assert!(dominates(&[1.0, 1.0], &[2.0, 2.0]), "better in both");
    assert!(!dominates(&[1.0, 3.0], &[2.0, 2.0]), "a trade-off");
    assert!(!dominates(&[2.0, 2.0], &[1.0, 3.0]), "a trade-off, the other way");
    assert!(!dominates(&[2.0, 2.0], &[2.0, 2.0]), "equal points do not dominate each other");
    assert!(dominates(&[1.0], &[f64::INFINITY]));
    assert!(!dominates(&[0.0], &[-0.0]), "0.0 and -0.0 are equal");
}

#[test]
fn first_front_on_small_examples() {
    let points: [&[f64]; 5] = [&[3.0, 3.0], &[1.0, 4.0], &[2.0, 2.0], &[4.0, 1.0], &[2.0, 2.0]];
    assert_eq!(first_front(&points), [1, 2, 3, 4], "both copies of (2, 2) stay; (3, 3) is out");
    assert_eq!(first_front(&[]), []);
    assert_eq!(first_front(&[&[7.0]]), [0]);
}

/// Every set of 4 points on a 3 x 3 grid, against the definition written out by counting.
#[test]
fn all_small_point_sets() {
    let grid: Vec<[f64; 2]> = (0..9).map(|i| [(i / 3) as f64, (i % 3) as f64]).collect();
    for code in 0..9usize.pow(4) {
        let points: Vec<&[f64]> = (0..4u32).map(|k| &grid[code / 9usize.pow(k) % 9][..]).collect();
        let beaten = |i: usize| {
            points.iter().any(|q| {
                let worse = (0..2).filter(|&k| q[k] > points[i][k]).count();
                let better = (0..2).filter(|&k| q[k] < points[i][k]).count();
                worse == 0 && better > 0
            })
        };
        let want: Vec<usize> = (0..4).filter(|&i| !beaten(i)).collect();
        assert_eq!(first_front(&points), want, "{points:?}");
        let mut all: Vec<usize> = fronts(&points, 4).concat();
        all.sort();
        assert_eq!(all, [0, 1, 2, 3], "every point is in exactly one front");
    }
}

#[test]
fn fronts_are_peeled_one_after_another() {
    let points: [&[f64]; 4] = [&[3.0, 3.0], &[1.0, 1.0], &[2.0, 3.0], &[3.0, 2.0]];
    assert_eq!(fronts(&points, 4), [vec![1], vec![2, 3], vec![0]]);
    assert_eq!(fronts(&points, 2), [vec![1], vec![2, 3]], "whole fronts, until there are enough");
}

#[test]
fn crowding_by_hand() {
    // First objective: span 4, the middle points' neighbours are 3 and 3 apart; second: span 8.
    let front: [&[f64]; 4] = [&[0.0, 8.0], &[1.0, 5.0], &[3.0, 4.0], &[4.0, 0.0]];
    let d = crowding(&front);
    assert_eq!(d, [f64::INFINITY, 3.0 / 4.0 + 4.0 / 8.0, 3.0 / 4.0 + 5.0 / 8.0, f64::INFINITY]);
    assert!(crowding(&[&[1.0], &[1.0], &[1.0]]).iter().all(|x| !x.is_nan()), "a span of 0");
}
