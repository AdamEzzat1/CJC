# 0036: the F-test picks the right tail

- **Date:** 2026-12-20
- **Phase / step:** Phase 2, found in journal 0035
- **Claims:** C-54
- **Owner decision (2026-12-20):** "Commit, then F-test"
- **Commit(s):** the commit that adds this file (on `e996795`, branch `claude/dapp-phase2-fuzzer`)
- **Status:** workspace suite 12,758 passed, 1 failed, 125 ignored (371 binaries). The failure was one of the 4 new tests, which compared
  too many printed digits. It was corrected, and its file passes when run again (4 of 4). The full suite was not repeated.

## The problem

- **`f_test` gave p-values above 1.** A two-sided p-value is twice the smaller tail. The code chose the tail by `f > 1`, but the median of F is
  1 only if both groups have the same size. Near 1 it took the larger tail: 1.13 where R gives 0.868.
- **`f_test(a, b)` gave NaN if `b` has no variance**, while `f_test(b, a)` gave 0. `f_cdf` computed infinity divided by infinity.

## The change

- `f_test` in `crates/cjc-runtime/src/hypothesis.rs` takes twice the smaller of the two tails.
- `f_cdf` in `crates/cjc-runtime/src/distributions.rs` gives 1 if `df1 * x` is infinite.

## Which results move

The p-values of `f_test` that were above 1 or NaN. Of 1,500 random pairs, constant data included, 21 moved: 11 were above 1 and 10 were NaN.
12,000 other calls (ANOVA, Levene, Bartlett, Tukey and regressions) print the same as before.

## Checks

- Four tests in `tests/f_test.rs`: answers of R, groups without variance, 5,000 random pairs in both orders, and both executors. All
  four fail on the old code.
- SciPy 1.16.1: 185 of 4,000 random calls of `f_test` differed before, none does now (1e-10). Twelve other functions agree on 2,000 calls
  each.
- The program fuzzer and Scholium were not rerun.

Evidence: `bench_results/phase2_f_test/`. Judge: `oracles/tests_scipy.py`, now also with a first group of three.

## Limits

- `chi2_cdf` and `gamma_cdf` of infinity still give NaN. Fixed in journal 0037.
- A very small p-value loses digits, as in the other tests. Fixed in journal 0042.
