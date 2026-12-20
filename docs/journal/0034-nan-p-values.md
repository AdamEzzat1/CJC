# 0034: an unknown p-value stays NaN

- **Date:** 2026-12-20
- **Phase / step:** Phase 2, open point of journal 0032 (audit A-02)
- **Claims:** C-52
- **Owner decision (2026-12-20):** "Commit, then p-values"
- **Commit(s):** the commit that adds this file (on `c60fd5e`, branch `claude/dapp-phase2-fuzzer`)
- **Status:** workspace suite 12,751 passed, 0 failed, 125 ignored (369 binaries; 3 new tests)

## The problem

Data with a NaN has no p-value. Six functions printed a number all the same, and it read as "not significant":

| Function | Gave | Now |
|---|---|---|
| `fdr_bh`, `bonferroni` | 1 for a NaN, and counted it as a test, so the other p-values became too large | NaN, not counted |
| `tukey_hsd` | 1 | NaN |
| `lm` | 1, with t and F of 0 (and R squared of 0 for a NaN in y) | NaN |
| `logistic_regression` | 1, with standard errors of 0 (NaN in x) | NaN |
| `adf_test` | 0.5 | NaN |

The causes are `min` and `max`, which return the other number if one is NaN, and tests such as `if se > 0.0 { .. } else { 0.0 }`, where NaN
takes the second way.

## The rule

- A test of data with a NaN gives NaN, as the other tests already did.
- The corrections leave a NaN where it is and do not count it. This is what `p.adjust` in R does.

## Which results move

Results with a NaN. 36,000 random calls without NaN, constant data included, print the same as before: 34,071 results and
1,929 errors.

## Checks

- Three tests in `tests/p_values.rs`: 14 tests of two groups and 6 of one series with a NaN at every position. All
  three fail on the old code.
- `p.adjust` in R 4.4.0, 20,000 random lists. Of the 11,779 with a NaN, both functions differed from R on every one before, and on none
  now. The other 8,221 agreed before and agree now.
- `tests/nan_order.rs` expected the old answer of `fdr_bh` for a NaN. That line now expects R's answer.
- The program fuzzer and Scholium were not rerun.

Evidence: `bench_results/phase2_p_values/`. Judge: `oracles/p_adjust.py`.

## Limits

- **`bartlett_test` is wrong for ordinary data.** It differs from SciPy in all of 2,000 random calls, and 1,367 of its p-values are
  outside 0 to 1. Fixed in journal 0035.
- `t_ppf`, `chi2_ppf` and `f_ppf` give a number for a NaN (`t_ppf(NaN, 3)` is -1000). Fixed in journal 0037.
- The p-value of `tukey_hsd` is a rough approximation, as its comment says. Fixed in journal 0044: exact.
