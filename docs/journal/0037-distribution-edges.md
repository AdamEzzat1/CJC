# 0037: distribution functions at their edges

- **Date:** 2026-12-20
- **Phase / step:** Phase 2, found in journals 0034 and 0035
- **Claims:** C-55
- **Owner decision (2026-12-20):** "Commit, then cdf edges"
- **Commit(s):** the commit that adds this file (on `870ac73`, branch `claude/dapp-phase2-fuzzer`)
- **Status:** workspace suite 12,763 passed, 0 failed, 125 ignored (372 binaries; 4 new tests)

## The problem

The known cases were `chi2_cdf` and `gamma_cdf` at infinity, and the quantiles of NaN. A comparison of all 21 functions with SciPy at their
edges found 59 wrong answers in 680 calls:

| Function | Call | Gave | Now |
|---|---|---|---|
| `chi2_cdf`, `gamma_cdf` | infinity | NaN | 1 |
| `gamma_pdf`, `weibull_pdf` | infinity | NaN | 0 |
| `beta_pdf` | `(1, 3, 1)`, where a parameter is 1 | NaN | 3 |
| `binomial_pmf`, `binomial_cdf` | a probability of 0 or 1 | NaN | 0 or 1 |
| `poisson_pmf`, `poisson_cdf` | a rate of 0 | NaN | 0 or 1 |
| `binomial_pmf` | `(12, 10, NaN)` | 0 | NaN |
| `t_ppf`, `chi2_ppf`, `f_ppf` | NaN | a number, such as -1000 | NaN |

## The change

In `crates/cjc-runtime/src/distributions.rs`. The helper `times_ln(a, x)` is `a ln(x)`, and 0 if both are 0, because x to the power of 0 is 1.
The other changes are checks for infinity and NaN.

## Which results move

The edges in the table. 37,200 random calls at other values, far quantiles and large parameters among them, print the same as before.

## Checks

- Four tests in `tests/distribution_edges.rs`. All fail on the old code.
- SciPy 1.16.1: 59 of 680 edge calls differed before, none does now. SciPy has no answer itself at a few infinite points. There the judge uses
  the limit: 1 for a cdf, 0 for a density.
- The program fuzzer and Scholium were not rerun.

Evidence: `bench_results/phase2_distributions/`. Judge: `oracles/distributions.py`.

## Limits

The same comparison found wrong answers for ordinary input. They are not changed here, because results of ordinary input would move.
The large parameters are fixed in journal 0038, the quantiles in journal 0039, and `normal_ppf` in journal 0040:

- **Large parameters.** `chi2_cdf` and `gamma_cdf` stop after 200 steps, which is too early. `chi2_cdf` was wrong in 51 of 100 calls with 500 to
  1,000,000 degrees of freedom, for example 0.094 for 0.318. The error is below 1e-9 up to 2,000 degrees of freedom, 4e-5 at
  5,000, 0.002 at 10,000 and 0.18 at 100,000. This also affects the p-values of tests with that many degrees of freedom.
  `chi2_ppf` was wrong in 38 of 100.
- **Far quantiles.** `t_ppf` and `f_ppf` search only up to 1000. `t_ppf(1e-12, 1)` is -3.2e11, and CJC gives -1000.
- **Small errors.** `normal_ppf` is an approximation with a relative error near 1e-9. `f_cdf` and `beta_cdf` are off by up to 3e-9 for
  parameters above 100,000.
- `ln_gamma(1)` is -9e-16, so `poisson_pmf(0, 0)` is 1.0000000000000009.
- A NaN parameter at a value below the range still gives 0, for example `chi2_cdf(-1, NaN)`.
