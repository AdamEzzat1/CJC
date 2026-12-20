# 0035: Bartlett's test

- **Date:** 2026-12-20
- **Phase / step:** Phase 2, found in journal 0034
- **Claims:** C-53
- **Owner decision (2026-12-20):** "Commit, then Bartlett"
- **Commit(s):** the commit that adds this file (on `f20243a`, branch `claude/dapp-phase2-fuzzer`)
- **Status:** workspace suite 12,755 passed, 0 failed, 125 ignored (370 binaries; 4 new tests)

## The problem

`bartlett_test` was wrong for all data.

- **The statistic** counted the pooled variance twice: `nk ln(sp2)` was added to a sum that already divides each variance by `sp2`. So the
  result depended on the unit of the data.
- **The p-value** came from a second copy of the incomplete gamma function in `hypothesis.rs`. Its continued fraction started with `1e-30`
  where the method needs `1 / 1e-30`. It gave values such as -4.4e18.

The only test asked for a positive statistic and a p-value below 0.05. A p-value of -4.4e18 passes.

## The change

In `crates/cjc-runtime/src/hypothesis.rs`:

- The statistic is `-sum (n_i - 1) ln(s_i^2 / s_p^2)`, divided by the usual correction. It is at least 0.
- The p-value comes from `chi2_cdf`, as in the other tests. The second copy of the gamma function is gone.
- A group without variance beside one with variance gives a statistic of infinity and a p-value of 0, as in R and SciPy.

## Which results move

Every result of `bartlett_test`. Nothing else used the removed code.

## Checks

- Four tests in `tests/bartlett.rs`: two answers of R, the edges, 2,000 random data sets in three units, and both executors. The first
  three fail on the old code.
- SciPy 1.16.1, 2,000 random calls: all differed before, none does now (1e-10). Eleven other tests and effect sizes agree with SciPy on
  2,000 calls each, before and now.
- The program fuzzer and Scholium were not rerun.

Evidence: `bench_results/phase2_bartlett/scipy.txt`. Judge: `oracles/tests_scipy.py`.

## Limits

- `f_test` gives a p-value above 1 in some cases (14 of 2,000, for example 1.0077 for 0.9923). It picks the tail by `f > 1`, but the median
  of F is not 1 for groups of different size. Fixed in journal 0036.
- `chi2_cdf` and `gamma_cdf` of infinity give NaN. The answer is 1. Fixed in journal 0037.
- The p-value is `1 - cdf`, so a very small one loses digits, as in the other tests. Fixed in journal 0042.
