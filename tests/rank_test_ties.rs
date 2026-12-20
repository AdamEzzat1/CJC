//! p-values of the rank tests are corrected for ties (docs/journal/0029).
//! Reference values: SciPy 1.16.1, normal approximation, no continuity correction.

use cjc_runtime::hypothesis::{kruskal_wallis, mann_whitney, wilcoxon_signed_rank};

fn close(got: f64, want: f64) {
    assert!((got - want).abs() < 1e-12, "{got}, not {want}");
}

#[test]
fn tied_values_match_scipy() {
    let a = [1.0, 2.0, 2.0, 3.0, 3.0, 3.0];
    let b = [2.0, 3.0, 3.0, 4.0, 4.0, 4.0];
    close(mann_whitney(&a, &b).unwrap().p_value, 0.06366356629297226);
    let k = kruskal_wallis(&[&a, &b, &[1.0, 1.0, 2.0, 2.0]]).unwrap();
    close(k.h_statistic, 7.8006329113924044);
    close(k.p_value, 0.02023550679107353);
    let w = wilcoxon_signed_rank(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2.0, 3.0, 4.0, 5.0, 4.0, 8.0]).unwrap();
    assert_eq!(w.w_statistic, 3.0);
    close(w.p_value, 0.0955807045456294);
}

#[test]
fn equal_values_show_no_difference() {
    for n in 1..60 {
        let x = vec![0.1; n];
        let m = mann_whitney(&x, &[0.1, 0.1]).unwrap();
        assert_eq!((m.z_score, m.p_value), (0.0, 1.0));
        let k = kruskal_wallis(&[&x, &[0.1, 0.1]]).unwrap();
        assert_eq!((k.h_statistic, k.p_value), (0.0, 1.0));
    }
    assert_eq!(wilcoxon_signed_rank(&[1.0, 2.0], &[1.0, 2.0]).unwrap().p_value, 1.0);
}

#[test]
fn results_without_ties_keep_their_bits() {
    let (a, b) = ([1.5, 2.25, 7.0, 4.0], [3.0, 8.5, 9.5, 6.0, 11.0]);
    let m = mann_whitney(&a, &b).unwrap();
    let k = kruskal_wallis(&[&a, &b]).unwrap();
    let w = wilcoxon_signed_rank(&a, &b[..4]).unwrap();
    let bits = [m.z_score, m.p_value, k.h_statistic, k.p_value, w.z_score, w.p_value].map(f64::to_bits);
    assert_eq!(bits, BITS);
}

/// From the code before journal 0029. Journal 0042 moved the last p-value by two units in the last place.
const BITS: [u64; 6] =
    [13833772920792415041, 4590890970180303600, 4613802710252252032, 4590890970180303584, 13834273266380364991, 4589556349823776626];
