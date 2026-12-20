# 0040: the normal quantile to the last digits

- **Date:** 2026-12-20
- **Phase / step:** Phase 2, found in journal 0037
- **Claims:** C-58
- **Owner decision (2026-12-20):** "Commit, then normal_ppf"
- **Commit(s):** the commit that adds this file (on `63fbe65`, branch `claude/dapp-phase2-fuzzer`)
- **Status:** done; full suite 12,781 passed, 0 failed, 125 ignored (375 binaries)

## The problem

`normal_ppf` was a rational approximation with a relative error of up to 1.1e-9, for every p. `normal_cdf`, its inverse, is accurate to about
1e-14 for x from -8 to 8. So `normal_cdf(normal_ppf(p))` did not give p back, and `cor_ci`, which uses the quantile, was off in the same digits.

## The change

In `crates/cjc-runtime/src/distributions.rs`:

- The approximation stays, and one Newton step follows. The step squares the error, so 1e-9 becomes less than the last digit.
- For p from 0.25 to 0.75 the step uses `erf(x / sqrt(2)) / 2 - (p - 0.5)`. Near the middle, `normal_cdf(x) - p` has too few digits.
- Above 0.75 the answer is `-normal_ppf(1 - p)`. `1 - p` is exact there.
- Below p = 1e-307 there is no step, because the cdf has too few digits there. The error stays below 2e-9.

A better approximation, such as Wichura's AS 241, would also work. It needs about 45 new constants, and this needs none.

## Accuracy

Largest relative error of 1,000 random p per row, against 60 digits:

| p | Old | New | SciPy 1.16.1 |
|---|---|---|---|
| 1e-307 to 1e-10 | 1.1e-9 | 8.0e-16 | 2.9e-16 |
| 1e-10 to 0.001 | 1.1e-9 | 2.4e-16 | 2.8e-16 |
| 0.001 to 0.999 | 1.1e-9 | 3.1e-16 | 5.4e-16 |
| within 0.01 of 0.5 | 1.1e-9 | 2.9e-16 | 2.4e-16 |
| 1 - 0.001 to 1 - 1e-16 | 1.1e-9 | 2.3e-16 | 2.6e-16 |
| below 1e-307 | 1.5e-9 | 1.5e-9 | 2.9e-16 |

## Which results move

Nearly every result of `normal_ppf` and `cor_ci`, from about the ninth digit on. In the comparison of old and new with 37,880 calls
of 21 functions, all 1,500 calls of `normal_ppf` moved and no other call did.

## Speed

No difference that can be measured: a call takes about 1.5 us with its loop, and the median ratios of new to old time are 0.98 and 1.01 (9 pairs
each, single pairs 0.75 to 1.41). `normal_cdf`, which did not change, had 1.12 in the same run, so differences of that size are noise.

## Checks

- Six tests in `tests/normal_quantile.rs`. Three fail on the old code. The others check symmetry, order and both executors.
- The program fuzzer and Scholium were not rerun.

Evidence: `bench_results/phase2_normal_ppf/`. Judges: `oracles/normal.py` (mpmath) and `oracles/distributions.py` (SciPy).
