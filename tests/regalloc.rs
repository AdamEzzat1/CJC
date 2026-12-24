//! The contract of `cjc_mir::regalloc::linear_scan`, checked against brute force.

use cjc_mir::regalloc::{linear_scan, Interval, Loc};
use proptest::prelude::*;

fn iv(start: u32, end: u32) -> Interval {
    Interval { start, end }
}

fn overlap(a: Interval, b: Interval) -> bool {
    a.start <= b.end && b.start <= a.end
}

/// Rules 1 and 2 of the contract. Returns the number of spills.
fn check(ivs: &[Interval], k: usize, locs: &[Loc]) -> Result<usize, String> {
    if locs.len() != ivs.len() {
        return Err(format!("{} intervals but {} locations", ivs.len(), locs.len()));
    }
    for (i, a) in locs.iter().enumerate() {
        match a {
            Loc::Reg(r) if *r >= k => return Err(format!("interval {i} is in register {r} of {k}")),
            Loc::Spill(usize::MAX) => return Err(format!("interval {i} was never placed")),
            _ => {}
        }
        for j in 0..i {
            if locs[j] == *a && overlap(ivs[i], ivs[j]) {
                return Err(format!("intervals {j} {:?} and {i} {:?} are both in {a:?}", ivs[j], ivs[i]));
            }
        }
    }
    Ok(locs.iter().filter(|l| matches!(l, Loc::Spill(_))).count())
}

/// The fewest spills possible: tries every set of intervals to keep. A set fits in `k` registers
/// if and only if no position has more than `k` of them live, and the most crowded position is
/// always the start of some interval.
fn fewest_spills(ivs: &[Interval], k: usize) -> usize {
    let n = ivs.len();
    (0u32..1 << n)
        .filter(|keep| {
            let kept = |i: &usize| keep >> i & 1 == 1;
            (0..n).filter(kept).all(|i| {
                let at = ivs[i].start;
                (0..n).filter(kept).filter(|&j| ivs[j].start <= at && at <= ivs[j].end).count() <= k
            })
        })
        .map(|keep| n - keep.count_ones() as usize)
        .min()
        .unwrap()
}

fn verify(ivs: &[Interval], k: usize) -> Result<(), String> {
    let locs = linear_scan(ivs, k);
    let spills = check(ivs, k, &locs).map_err(|e| format!("{e}\n  {ivs:?}, {k} registers: {locs:?}"))?;
    let best = fewest_spills(ivs, k);
    if spills != best {
        return Err(format!("{spills} spills, but {best} is possible\n  {ivs:?}, {k} registers: {locs:?}"));
    }
    Ok(())
}

// ---- The checker itself -------------------------------------------------------------------------

#[test]
fn checker_rejects_wrong_allocations() {
    let ivs = [iv(0, 4), iv(4, 6)];
    assert!(check(&ivs, 1, &[Loc::Reg(0), Loc::Reg(0)]).is_err(), "both are live at 4");
    assert!(check(&ivs, 1, &[Loc::Reg(0), Loc::Reg(1)]).is_err(), "there is no register 1");
    assert!(check(&ivs, 1, &[Loc::Spill(0), Loc::Spill(0)]).is_err(), "slots clash too");
    assert!(check(&ivs, 1, &[Loc::Reg(0)]).is_err(), "one location is missing");
    assert_eq!(check(&ivs, 1, &[Loc::Reg(0), Loc::Spill(0)]), Ok(1));
    assert_eq!(check(&[iv(0, 3), iv(4, 6)], 1, &[Loc::Reg(0), Loc::Reg(0)]), Ok(0));
}

#[test]
fn checker_knows_the_fewest_spills() {
    let ivs = [iv(0, 9), iv(1, 2), iv(3, 4), iv(5, 6)];
    assert_eq!(fewest_spills(&ivs, 2), 0);
    assert_eq!(fewest_spills(&ivs, 1), 1, "spill the long one, keep three short ones");
    assert_eq!(fewest_spills(&ivs, 0), 4);
    assert_eq!(fewest_spills(&[], 0), 0);
}

// ---- The allocator: start with these ------------------------------------------------------------

#[test]
fn a_no_intervals() {
    assert_eq!(linear_scan(&[], 4), vec![]);
}

#[test]
fn b_a_register_is_reused_after_its_interval_ends() {
    // `y` is last read at 4, `x` is written at 5.
    assert_eq!(linear_scan(&[iv(1, 4), iv(5, 8)], 1), vec![Loc::Reg(0), Loc::Reg(0)]);
}

#[test]
fn c_an_interval_is_live_at_its_last_position() {
    verify(&[iv(1, 4), iv(4, 8)], 2).unwrap();
    verify(&[iv(1, 4), iv(4, 8)], 1).unwrap();
}

#[test]
fn d_the_long_interval_is_spilled() {
    verify(&[iv(0, 9), iv(1, 2), iv(3, 4), iv(5, 6)], 1).unwrap();
}

#[test]
fn e_the_new_interval_may_be_the_long_one() {
    verify(&[iv(0, 2), iv(1, 9), iv(3, 4)], 1).unwrap();
}

#[test]
fn f_values_that_are_never_read() {
    // Written while another value is live, so they still need their own location.
    verify(&[iv(0, 9), iv(3, 3), iv(3, 3), iv(5, 5)], 3).unwrap();
}

#[test]
fn g_no_registers() {
    verify(&[iv(0, 2), iv(1, 3)], 0).unwrap();
}

#[test]
fn h_input_in_any_order() {
    verify(&[iv(5, 6), iv(0, 9), iv(3, 4), iv(1, 2)], 2).unwrap();
}

#[test]
fn i_which_active_interval_is_spilled_matters() {
    // One spill is enough. Keeping the wrong interval at 1 costs a second one at 6.
    verify(&[iv(0, 3), iv(0, 9), iv(1, 5), iv(6, 8), iv(6, 8)], 2).unwrap();
}

// ---- Then everything ----------------------------------------------------------------------------

/// Every list of up to four intervals with positions 0 to 4, with 0 to 3 registers.
#[test]
fn y_every_small_input() {
    let all: Vec<Interval> = (0..5).flat_map(|s| (s..5).map(move |e| iv(s, e))).collect();
    for len in 0..=4u32 {
        for code in 0..all.len().pow(len) {
            let ivs: Vec<Interval> = (0..len).map(|d| all[code / all.len().pow(d) % all.len()]).collect();
            for k in 0..=3 {
                if let Err(e) = verify(&ivs, k) {
                    panic!("{e}");
                }
            }
        }
    }
}

proptest! {
    #[test]
    fn z_random_inputs(raw in prop::collection::vec((0u32..30, 0u32..15), 0..11), k in 0usize..6) {
        let ivs: Vec<Interval> = raw.iter().map(|&(s, len)| iv(s, s + len)).collect();
        prop_assert_eq!(verify(&ivs, k), Ok(()));
        prop_assert_eq!(linear_scan(&ivs, k), linear_scan(&ivs, k));
    }
}
