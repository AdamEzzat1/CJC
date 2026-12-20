# 0042: very small p-values keep their digits

- **Date:** 2026-12-20
- **Phase / step:** Phase 2, found in journal 0029
- **Claims:** C-59
- **Owner decision (2026-12-20):** "Commit, then p-values"
- **Commit(s):** the commit that adds this file (on `05ffe25`, branch `claude/dapp-phase2-fuzzer`)
- **Status:** done; full suite 12,789 passed, 1 failed, 125 ignored (376 binaries). The failure was a pinned value that this change moves, see below.
  With the new value that test passes; the suite was not run again

## The problem

A p-value is the area of a tail. The tests computed it as `1 - cdf`. For a strong effect the cdf is close to 1, so few digits are left, and
below about 1e-16 the p-value was 0. Two strong effects could not be ranked, and a correction for many tests had nothing to work with.

The Anderson-Darling test had the same fault in its statistic. It also cut both tails at 1e-15, so an outlier more than 8 standard deviations
out counted too little.

## The change

In `crates/cjc-runtime/src/`:

- `distributions.rs` has `chi2_sf` and `f_sf`, which compute the upper tail directly.
- `hypothesis.rs` uses them. For t and the normal distribution it uses symmetry: the area above `|t|` is `t_cdf(-|t|)`.
- `f_test` takes the smaller of the two tails, each computed directly. The p-value is at most 1.
- Anderson-Darling computes each tail directly, and the limit is now the smallest normal number, about 38 standard deviations out.

## Accuracy

300 random data sets per test, from no effect to a huge one, against 50 digits. Wrong means a relative error above 1e-9.

| Test | Values | Wrong, old | 0 for a p-value that is not 0, old | Wrong, new | Largest error, new |
|---|---|---|---|---|---|
| `t_test` | 300 | 111 | 96 | 0 | 5.5e-14 |
| `t_test_two_sample` | 300 | 109 | 94 | 0 | 1.4e-12 |
| `t_test_paired` | 300 | 108 | 92 | 0 | 6.8e-14 |
| `lm` | 600 | 107 | 87 | 0 | 3.1e-13 |
| `anova_oneway` | 300 | 114 | 106 | 0 | 1.6e-13 |
| `levene_test` | 300 | 109 | 3 | 0 | 6.4e-14 |
| `f_test` | 300 | 128 | 99 | 0 | 5.7e-14 |
| `chi_squared_test` | 300 | 35 | 27 | 0 | 5.1e-14 |
| `kruskal_wallis` | 300 | 102 | 47 | 0 | 9.4e-15 |
| `bartlett_test` | 300 | 250 | 203 | 0 | 2.4e-14 |
| `mann_whitney` | 300 | 76 | 0 | 0 | 9.3e-15 |
| `wilcoxon_signed_rank` | 300 | 33 | 0 | 0 | 4.7e-15 |
| `logistic_regression` | 600 | 0 | 0 | 0 | 3.2e-15 |
| `tukey_hsd`, its own formula | 937 | 116 | 99 | 0 | 3.7e-13 |
| `anderson_darling`, the statistic | 300 | 88 | - | 0 | 1.1e-13 |

Two more seeds also give 0 wrong. The judge takes the statistic that CJC prints, so it checks the step from the statistic to p. The tests in
`tests/small_p_values.rs` check the whole way from the data. `oracles/tests_scipy.py` still agrees with SciPy on 14,000 calls.

## Which results move

Many p-values move in the last digits, by at most 1e-15. No decision at a usual limit changes, except for a p-value within 1e-15 of it.
The Anderson-Darling statistic moves by up to 1.3% for data with a far outlier. No other field moves.

One pinned value changed: in `tests/rank_test_ties.rs`, the Wilcoxon p-value 0.0679 moves by two units in the last place. That test shows that
the correction for ties leaves results without ties alone, which is still so. Against 50 digits, computed from the data, the old value is off
by 1.4 units and the new one by 0.6. Computed from the rounded z-score it is 0.4 and 1.6. Both are rounding.

## Speed

No difference that can be measured. A call takes 3 to 5 us with its loop, and the median ratios of new to old time for six tests are 0.96 to
1.10 (21 pairs each). Single pairs vary from 0.65 to 1.63, so a difference of about 10% could go unseen.

## Checks

- Eight tests in `tests/small_p_values.rs`. Of the seven that can run on the old code, six fail there; the other compares the two executors.
  The eighth checks `chi2_sf` and `f_sf` up to 1e12 degrees of freedom.
- One unit test: both tails together are 1, and the edges (0, infinity, NaN) are right.
- The program fuzzer generates no statistics functions, and Scholium covers none, so neither was rerun.

## Limits

- `tukey_hsd` is still an approximation that uses the normal distribution. Only its arithmetic is better. Fixed in journal 0044.
- The p-value of `anderson_darling` comes from a short table and is 0 for anything below 0.005.
- A script cannot call `chi2_sf` or `f_sf`. `1.0 - chi2_cdf(x, df)` in a script still loses digits. Fixed in journal 0044: both are builtins.
- Below about 1e-308 a p-value is 0 or has few digits, because a 64-bit number is.

Evidence: `bench_results/phase2_small_p/`. Judge: `oracles/small_p.py`.
