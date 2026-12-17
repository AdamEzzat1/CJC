//! Partition and schedule: the thermal-layer contract (DAPP Phase 1 step 3,
//! `docs/program/PHASE1-STEP3-DESIGN.md`).
//!
//! **Partition is a function of the problem. Schedule is a function of the
//! machine.** A kernel splits its work into units whose boundaries depend only
//! on shapes and constants ([`Partition`] has no constructor that takes a
//! thread count). Thermal policy (`runtime_policy`: thermal mode, `--threads`,
//! the burst/sustain throttle) decides only how many units run at once and on
//! which threads. Units are combined, if at all, in unit order on the fixed
//! power-of-two tree ([`reduce_units`]).
//!
//! This module and `runtime_policy` are the only places that may touch rayon or
//! read the thread count; `tests/thermal_contract.rs` scans the sources for it.

use std::ops::Range;

/// Work of `len` items split into consecutive units of `unit_len` items (the
/// last unit may be shorter). Built from shapes and constants only.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Partition {
    len: usize,
    unit_len: usize,
}

impl Partition {
    /// Split `len` items into units of `unit_len`. Panics if `unit_len == 0`.
    pub const fn new(len: usize, unit_len: usize) -> Self {
        assert!(unit_len > 0, "Partition unit_len must be positive");
        Partition { len, unit_len }
    }

    /// Total number of items.
    pub fn len(&self) -> usize {
        self.len
    }

    /// Whether there are no items.
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Items per unit (the last unit may hold fewer).
    pub fn unit_len(&self) -> usize {
        self.unit_len
    }

    /// Number of units.
    pub fn units(&self) -> usize {
        self.len.div_ceil(self.unit_len)
    }

    /// The items of unit `unit`. Panics if `unit >= self.units()`.
    pub fn range(&self, unit: usize) -> Range<usize> {
        assert!(unit < self.units(), "unit {unit} out of {} units", self.units());
        let start = unit * self.unit_len;
        start..(start + self.unit_len).min(self.len)
    }
}

/// Run `body(unit, slice)` once for every unit, where `slice` is that unit's
/// part of `out` (`out[p.range(unit)]`). Units may run concurrently and in any
/// order; each writes only its own slice. The thermal policy chooses the pool
/// and the concurrency, never the slices.
///
/// Panics if `out.len() != p.len()`.
pub fn for_each_unit<T, F>(p: &Partition, out: &mut [T], body: F)
where
    T: Send,
    F: Fn(usize, &mut [T]) + Sync + Send,
{
    assert_eq!(out.len(), p.len(), "for_each_unit: output length differs from the partition");
    if out.is_empty() {
        return;
    }
    #[cfg(feature = "parallel")]
    {
        use rayon::prelude::*;
        crate::runtime_policy::run_parallel(|| {
            out.par_chunks_mut(p.unit_len())
                .enumerate()
                .for_each(|(unit, slice)| body(unit, slice));
        });
    }
    #[cfg(not(feature = "parallel"))]
    for (unit, slice) in out.chunks_mut(p.unit_len()).enumerate() {
        body(unit, slice);
    }
}

/// Map every unit to a value, then combine the values **in unit order** on
/// the fixed power-of-two tree ([`crate::fixed_tree::fixed_tree_reduce`]). The
/// only sanctioned way to reduce across units: the result is the same for every
/// thread count, throttle decision and completion order, even when `combine`
/// is not associative (floating-point addition).
///
/// Returns `None` when the partition has no units.
pub fn reduce_units<R, M, C>(p: &Partition, map: M, combine: C) -> Option<R>
where
    R: Send + Clone,
    M: Fn(usize) -> R + Sync + Send,
    C: Fn(&R, &R) -> R,
{
    let n = p.units();

    // 1. One value per unit, in unit order: `collect` places unit u at index u
    //    whichever thread finishes first.
    #[cfg(feature = "parallel")]
    let values: Vec<R> = crate::runtime_policy::run_parallel(|| {
        use rayon::prelude::*;
        (0..n).into_par_iter().map(&map).collect()
    });
    #[cfg(not(feature = "parallel"))]
    let values: Vec<R> = (0..n).map(&map).collect();

    // 2. The tree, not the threads, decides the parentheses.
    crate::fixed_tree::fixed_tree_reduce(&values, &combine)
}

/// How many units may run at once under the current thermal policy. For
/// crates that run their own threads (`cjc-quantum` uses `std::thread::scope`).
/// Use it to limit concurrency, never to size a unit.
pub fn max_concurrency() -> usize {
    crate::runtime_policy::current_effective_threads().max(1)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn partition_ranges_cover_items_once_in_order() {
        for (len, unit) in [(0, 1), (1, 1), (10, 3), (12, 4), (4096, 4096), (4097, 4096)] {
            let p = Partition::new(len, unit);
            let mut next = 0;
            for u in 0..p.units() {
                let r = p.range(u);
                assert_eq!(r.start, next, "len {len} unit {unit}");
                assert!(r.end > r.start && r.end - r.start <= unit);
                next = r.end;
            }
            assert_eq!(next, len);
        }
    }

    #[test]
    #[should_panic(expected = "unit_len must be positive")]
    fn zero_unit_is_rejected() {
        let _ = Partition::new(5, 0);
    }

    #[test]
    fn for_each_unit_writes_each_slice_with_its_unit() {
        let p = Partition::new(1000, 64);
        let mut out = vec![usize::MAX; 1000];
        for_each_unit(&p, &mut out, |unit, slice| {
            assert_eq!(slice.len(), p.range(unit).len());
            for (i, x) in slice.iter_mut().enumerate() {
                *x = p.range(unit).start + i;
            }
        });
        assert!(out.iter().enumerate().all(|(i, &x)| i == x));
    }
}
