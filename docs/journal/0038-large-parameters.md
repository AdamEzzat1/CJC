# 0038: distribution functions for large parameters

- **Date:** 2026-12-20
- **Phase / step:** Phase 2, found in journal 0037
- **Claims:** C-56
- **Owner decision (2026-12-20):** "Commit, then large df"
- **Commit(s):** the commit that adds this file (on `e462cf5`, branch `claude/dapp-phase2-fuzzer`)
- **Status:** done; full suite 12,769 passed, 0 failed, 125 ignored (373 binaries)

## The problem

`chi2_cdf`, `gamma_cdf`, `f_cdf` and `beta_cdf` gave plausible but wrong numbers for large parameters, and so did the p-values and quantiles
that use them. `t_cdf` was less accurate than it could be. There were three causes:

1. **Too few steps.** The series and continued fractions stopped after 200 steps and returned what they had. They need up to about 10 sqrt(a).
2. **Large terms that cancel.** `x^a e^-x / Gamma(a)` was computed from logarithms near `a ln(a)`. For 1e10 degrees of freedom the relative
   error was 2e-5.
3. **Differences of nearly equal numbers.** `t_cdf` computed `1 - x` for x near 1, and the fraction for the beta function starts with
   `1 - (a+b)x/(a+1)`.

## The change

In `crates/cjc-runtime/src/distributions.rs`:

- The limit is 10,000,000 steps. If that is not enough, the answer is NaN, not a wrong number.
- Above a parameter of 1000 (2,000 degrees of freedom), the factor in front uses `ratio - 1 - ln(ratio)` and the error of Stirling's formula,
  as R does. The beta function uses the continued fraction of Didonato and Morris (1992), as Boost does, and gets `1 - x` from its caller.
- Infinite degrees of freedom give the limits: the normal distribution for `t_cdf`, and chi-squared for `f_cdf`. Before, `t_cdf(1, inf)` was
  NaN and `f_cdf(1, 3, inf)` was 0.

More steps alone would have been simpler, but they leave the second and third error.

## Accuracy

280 calls against integrals in 40 digits, largest absolute error:

| Degrees of freedom from | `chi2_cdf` old | new | `t_cdf` old | new | `f_cdf` old | new |
|---|---|---|---|---|---|---|
| 3e3 | 5e-5 | 3e-14 | 4e-10 | 4e-16 | 5e-12 | 2e-15 |
| 1e5 | 0.21 | 2e-13 | 4e-10 | 3e-16 | 1e-10 | 1e-14 |
| 1e7 | 0.47 | 2e-12 | 1e-8 | 3e-16 | 0.07 | 2e-13 |
| 1e9 | 0.50 | 2e-11 | 5e-7 | 7e-16 | 2.4 | 4e-13 |
| 1e12 | 0.50 | 6e-10 | 6e-4 | 2e-16 | 96 | 4e-11 |

SciPy 1.16.1 is not the judge here, because it is wrong itself: its `f_cdf` is off by 0.006 at 1e7 and by 0.5 at 1e12. mpmath decides.
For 500 to 1,000,000 degrees of freedom, where SciPy is good, all 800 calls agree with it. Before, 143 did not.

## Which results move

Results with more than 2,000 degrees of freedom, and a few between 1,000 and 2,000 where 200 steps were not enough. 31,500 calls with usual
parameters, 4,500 far quantiles and 680 edges print the same as before.

## Speed

Usual parameters: ratio of new to old between 0.93 and 1.05 in five cases (9 pairs each, single pairs 0.77 to 1.21). Large parameters need more
steps: near the middle, `chi2_cdf` takes 14 us at 100,000 degrees of freedom and 0.6 ms at 1e9. `t_cdf` takes 1.3 us at 1e9.

## Checks

- Six tests in `tests/large_parameters.rs`. Four fail on the old code. The other two compare both executors, and look for a jump at the
  limit between the old and the new form.
- The program fuzzer and Scholium were not rerun.

Evidence: `bench_results/phase2_large_parameters/`. Judges: `oracles/large_parameters.py` (mpmath) and `oracles/distributions.py` (SciPy).

## Limits

- `chi2_cdf` near the middle gives NaN if the steps are not enough: it still has an answer at 5e12 degrees of freedom, and none at 1e13.
  It also gives NaN for infinite degrees of freedom.
- `chi2_ppf` calls `chi2_cdf` 100 times, so it takes about 0.06 s at 1e9.
- `t_ppf` and `f_ppf` still search only up to 1000. Fixed in journal 0039.
- The p-value is `1 - cdf`, so a very small one loses digits. Fixed in journal 0042.
