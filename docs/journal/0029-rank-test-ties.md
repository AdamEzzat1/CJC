# 0029: p-values of the rank tests are corrected for ties

- **Date:** 2026-12-19
- **Phase / step:** Phase 2, open point of journals 0027 and 0028
- **Claims:** C-47
- **Owner decision (2026-12-19):** "Commit, then p-values"
- **Commit(s):** the commit that adds this file (on `bd04f32`, branch `claude/dapp-phase2-fuzzer`)
- **Status:** workspace suite 12,725 passed, 0 failed, 125 ignored (364 binaries; 3 new tests)

## The problem

Tied values get the same average rank, so ranks with ties vary less. `mann_whitney`, `kruskal_wallis` and `wilcoxon_signed_rank` used
the spread of ranks without ties. Their p-values were too large, and a real difference could be missed. For `[1, 2, 2, 3, 3, 3]` against
`[2, 3, 3, 4, 4, 4]` Mann-Whitney gave p = 0.078, where 0.064 is right.

## What changed

`ranks_and_ties` in `crates/cjc-runtime/src/hypothesis.rs` replaces three copies of the rank loop. It also returns T, the sum of t^3 - t over
all groups of t tied values. With n values in all:

- Mann-Whitney: the variance of U is n1 n2 / 12 * ((n + 1) - T / (n (n - 1))).
- Kruskal-Wallis: H is divided by 1 - T / (n^3 - n). If all values are equal, H is 0 and p is 1.
- Wilcoxon: the variance of W is smaller by T / 48.

## Which results move

Only results with ties: `z_score` and `p_value`, and for Kruskal-Wallis also `h_statistic`. U and W stay. Without ties T is 0 and
the bits are the same: 6,000 random tests printed the same results before and after.

## Checks

- Three tests in `tests/rank_test_ties.rs`: values from SciPy, all values equal, and the bits of results without ties. The first two fail on
  the old code.
- `oracles/ranks.py` now judges the p-values and the corrected H, also with three groups: SciPy 1.16.1. Old code: 27,018 of 111,838
  calls differ, all of them p-values or H. New code: 0.
- dplyr on 10,000 chains: no difference.
- 12,000 programs and their rewrites, schedules included: no disagreement.
- Scholium `sweep`: the same 138 of 141.

Evidence: `bench_results/phase2_rank_tests/`.

## Limits

- The p-values are approximations for large samples. SciPy computes exact ones for small samples without ties, and corrects Mann-Whitney
  for continuity by default. CJC does neither, as before. The judge switches both off.
- Very small p-values lose digits, because they are computed as 1 minus a number close to 1. Below about 1e-16 they are 0.
  Fixed in journal 0042.
- The sign of a NaN decides whether it ranks first or last (audit A-02, open).
- The speed was not measured.
