# 0039: quantiles far out and near the middle

- **Date:** 2026-12-20
- **Phase / step:** Phase 2, found in journal 0037
- **Claims:** C-57
- **Owner decision (2026-12-20):** "Commit, then quantiles"
- **Commit(s):** the commit that adds this file (on `0775c5d`, branch `claude/dapp-phase2-fuzzer`)
- **Status:** done; full suite 12,775 passed, 0 failed, 125 ignored (374 binaries)

## The problem

`t_ppf`, `chi2_ppf` and `f_ppf` invert the cdf by bisection: 100 halvings of a fixed range. Five things went wrong:

| Cause | Example | Old | Right |
|---|---|---|---|
| The range ends at 1000 | `t_ppf(1e-12, 1)` | -1000 | -3.18e11 |
| 100 halvings do not reach tiny answers | `chi2_ppf(0.01, 0.1)` | 4e-29 | 1.17e-40 |
| `1 - small` has few digits far up | `t_ppf(1 - 1e-13, 30)` | 12.49920 | 12.49948 |
| `0.5 + small` has few digits near 0 | `t_ppf(0.500000001, 10)` | 3e-8 | 2.57e-9 |
| NaN from the cdf counted as "too high" | `chi2_ppf(0.5, 1e13)` | 9999991562862 | no answer |

`f_ppf(0.99, 1, 1)`, which is in printed tables as 4052, gave 1000.

## The change

In `crates/cjc-runtime/src/distributions.rs`, one function `quantile` does the search for all three:

- The range doubles until the answer is inside. The search ends when the two ends are neighbours, not after 100 halvings.
- NaN from the cdf gives NaN. Degrees of freedom of 0 or less give NaN too. Before, they gave some number.
- Above p = 0.999 the search uses the upper tail: `t(p) = -t(1-p)`, `F(p, a, b) = 1 / F(1-p, b, a)`, and `1 - cdf` computed directly for
  chi-squared. F also does this for p > 0.5 if the answer is above 1000.
- Within 0.01 of p = 0.5, `t_ppf` searches with P(-x < T < x). `t_ppf(0.5, df)` is exactly 0.
- Beyond 1e100 (t) and below 1e-200 (F), the tail is a power of x, and the answer comes from a formula.

Only a wider range would have been a smaller change, but it fixes one of the five.

## Accuracy

1,080 calls for p from 1e-300 to 1 - 1e-15 and 0.5 to 5,000 degrees of freedom, checked with 50-digit tail probabilities:
357 were wrong by more than 1e-9 (relative), now none is. The largest error is 1e-12.

SciPy 1.16.1 is not the judge for far quantiles: it stops `t.ppf` at -1e100, and its `f.ppf(1e-12, 1, 1)` is wrong in the fifth digit. The
exact value is (pi/2 * 1e-12)^2.

## Which results move

- Answers the old search could not reach, p above 0.999, and `t_ppf` within 0.01 of p = 0.5.
- In 32,700 calls with usual and large parameters and p from 0.001 to 0.999, 27 moved. All are `t_ppf` near 0.5, and the largest relative change
  is 2.5e-10.

## Speed

Usual calls are faster, because the search stops when it is done: median ratios of new to old time are 0.61 to 0.76 in four cases (9 pairs
each, single pairs 0.50 to 1.13). Tiny answers take longer, because they need more halvings: 73 us instead of 22 us for `chi2_ppf` with 0.1
degrees of freedom and p below 1e-6. This is a second run. During the first, the machine was busy, and its ratios were 0.63 to 0.84.

## Checks

- Six tests in `tests/quantiles.rs`. Five fail on the old code, the sixth compares both executors.
- The program fuzzer and Scholium were not rerun.

Evidence: `bench_results/phase2_quantiles/`. Judges: `oracles/quantiles.py` (mpmath) and `oracles/distributions.py` (SciPy).

## Limits

- `normal_ppf` is still an approximation with a relative error near 1e-9. Fixed in journal 0040.
- `t_cdf`, `chi2_cdf` and `f_cdf` still accept 0 or negative degrees of freedom, and return a number for some of them.
- `chi2_ppf` near the middle has no answer from 1e13 degrees of freedom, like `chi2_cdf` (journal 0038).
