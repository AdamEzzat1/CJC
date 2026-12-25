//! Pareto fronts. Smaller is better in every objective.

/// Is `a` better than `b`: nowhere worse, and somewhere strictly better?
///
/// Equal points do not dominate each other. Both have the same length and no NaN.
pub fn dominates(a: &[f64], b: &[f64]) -> bool {
    debug_assert_eq!(a.len(), b.len());
    let pairs = || a.iter().zip(b);
    pairs().all(|(x, y)| x <= y) && pairs().any(|(x, y)| x < y)
}

/// The positions in `points`, increasing, of the points that no other point dominates.
pub fn first_front(points: &[&[f64]]) -> Vec<usize> {
    (0..points.len()).filter(|&i| !points.iter().any(|q| dominates(q, points[i]))).collect()
}

/// The first front, then the first of what is left, and so on, until they hold `enough` points
/// or all of them. No position is in two.
pub fn fronts(points: &[&[f64]], enough: usize) -> Vec<Vec<usize>> {
    let mut left: Vec<usize> = (0..points.len()).collect();
    let mut out = Vec::new();
    while !left.is_empty() && points.len() - left.len() < enough {
        let rest: Vec<&[f64]> = left.iter().map(|&i| points[i]).collect();
        let front: Vec<usize> = first_front(&rest).into_iter().map(|k| left[k]).collect();
        assert!(!front.is_empty(), "some point is always undominated");
        left.retain(|i| !front.contains(i));
        out.push(front);
    }
    out
}

/// NSGA-II's crowding distance of each point of one front: how far apart its neighbours are,
/// summed over the objectives. The ends of an objective are infinitely far, so they are kept.
pub fn crowding(front: &[&[f64]]) -> Vec<f64> {
    let mut d = vec![0.0; front.len()];
    let Some(first) = front.first() else { return d };
    for k in 0..first.len() {
        let mut order: Vec<usize> = (0..front.len()).collect();
        order.sort_by(|&i, &j| front[i][k].total_cmp(&front[j][k]).then(i.cmp(&j)));
        let (lo, hi) = (order[0], order[order.len() - 1]);
        let span = front[hi][k] - front[lo][k];
        (d[lo], d[hi]) = (f64::INFINITY, f64::INFINITY);
        // An infinite span says nothing about the points between.
        if span > 0.0 && span.is_finite() {
            for w in order.windows(3) {
                d[w[1]] += (front[w[2]][k] - front[w[0]][k]) / span;
            }
        }
    }
    d
}
