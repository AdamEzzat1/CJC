//! Linear-scan register allocation (Poletto and Sarkar, 1999).
//!
//! Input: the live interval of each value of one function. Output: a register or a spill slot for
//! each. The caller computes the intervals; this file knows nothing about instructions.

use std::collections::BTreeSet;

/// The positions at which a value is live, both ends included.
///
/// Instruction `i` reads its operands at position `2 * i` and writes its result at `2 * i + 1`. So
/// in `x = y + 1`, where `y` is not used again, `y` ends one position before `x` starts and both
/// may use the same register.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Interval {
    pub start: u32,
    /// `end >= start`. A value that is never read has `end == start`: it is still written.
    pub end: u32,
}

/// Where a value lives for its whole interval.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Loc {
    Reg(usize),
    Spill(usize),
}

/// Assign a location to each interval; `result[i]` belongs to `intervals[i]`.
///
/// Contract:
/// 1. Every `Reg(r)` has `r < registers`.
/// 2. Two intervals that share a position never share a location.
/// 3. As few intervals as possible are spilled. In particular, none is if at most `registers`
///    are live at every position.
/// 4. The same input gives the same output. The input is in any order; `registers` may be 0.
pub fn linear_scan(intervals: &[Interval], registers: usize) -> Vec<Loc> {
    // Visit the intervals by increasing start. The index breaks ties, so the order is fixed.
    let mut order: Vec<usize> = (0..intervals.len()).collect();
    order.sort_by_key(|&i| (intervals[i].start, i));

    let mut free: BTreeSet<usize> = (0..registers).collect();
    // The intervals that hold a register now, as (end, index): the first ends soonest.
    let mut active: BTreeSet<(u32, usize)> = BTreeSet::new();
    let mut spills = 0;
    let mut locs = vec![Loc::Spill(usize::MAX); intervals.len()];

    for i in order {
        // Return the registers of the intervals that ended before `i` starts.
        while let Some(&(end, j)) = active.first() {
            if end >= intervals[i].start {
                break;
            }
            active.pop_first();
            if let Loc::Reg(r) = locs[j] {
                free.insert(r);
            }
        }
        if let Some(r) = free.pop_first() {
            locs[i] = Loc::Reg(r);
            active.insert((intervals[i].end, i));
            continue;
        }
        // Spill the interval that ends last: it would block a register for longest.
        match active.last().copied() {
            Some((end, j)) if end > intervals[i].end => {
                active.pop_last();
                locs[i] = locs[j];
                active.insert((intervals[i].end, i));
                locs[j] = Loc::Spill(spills);
            }
            _ => locs[i] = Loc::Spill(spills),
        }
        spills += 1;
    }
    locs
}
