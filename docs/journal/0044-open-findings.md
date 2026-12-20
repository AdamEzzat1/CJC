# 0044: four open findings of Phase 2, fixed

- **Date:** 2026-12-20
- **Phase / step:** Phase 2, open findings of journals 0022, 0032, 0034, 0041 and 0042
- **Claims:** C-61
- **Owner decision (2026-12-20):** "do all of these" (the `cross_entropy` gradient, `chi2_sf` and `f_sf` for scripts, `tukey_hsd`
  and `argmax`, `cut`), after being told that the gradient change moves result bits
- **Commit(s):** the commit that adds this file (on `11a356c`, branch `claude/dapp-phase2-fuzzer`)
- **Status:** workspace suite 12,773 passed, 0 failed, 125 ignored (369 binaries, without the fuzzer crate)

## What changed

| Finding | Before | Now | Where |
|---|---|---|---|
| `argmax` / `argmin` of an empty tensor | 0, an index that does not exist | an error, as NumPy | `builtins.rs` |
| `cut` with a NaN value | the highest bin | `NA`, as R and pandas; a NaN break is an error | `builtins.rs` |
| upper tails in scripts | only `1.0 - chi2_cdf(..)`, which is 0 for a small tail | builtins `chi2_sf(x, df)` and `f_sf(x, df1, df2)` | three places and the effect registry |
| p-value of `tukey_hsd` | `k (k - 1) Phi(-q / sqrt 2)`, a rough bound | the exact studentized range tail | `hypothesis.rs` |
| `cross_entropy` gradient | `softmax * total - target` | `(e_j * sum of other targets - t_j * sum of other e) / Z` | `crates/cjc-ad/src/lib.rs` |

### The studentized range

`studentized_range_sf(q, k, df)` is new and public. It integrates the definition twice with 16-point Gauss-Legendre panels:
the upper tail of the range of k normal values, averaged over s = sqrt(chi2(df) / df). It works with the upper tail itself,
`c^m - d^m = -c^m expm1(m ln1p(-gap / c))`, so a p-value of 1e-270 keeps its digits; `1 - ptukey` would give 0 below 1e-16.

Two things made it both fast and right:

- **The window.** An upper bound of the integrand, `k (k - 1) Phi(-q s / sqrt 2)` times the density, is log-concave. A
  golden-section search finds its peak and bisection the two points where it is e^-45 lower. A fixed window around s = 1
  wasted most panels when the peak is narrow, and gave 1% errors with 12 panels.
- **The strip.** Just above t = w/2 the inner integrand rises like 1 - e^(-w (t - w/2)). The first 8/w of the interval gets
  its own panels. Without it, w = 50 had an error of 1.7e-5.

Accuracy and cost: `bench_results/phase2_open_findings/tukey_checks.md`. Against the exact identity for k = 2 (the tail of t)
the largest relative error is 4.9e-9, at p = 4e-272; against mpmath for k > 2, 2.5e-15. About 3.5 ms per p-value, as R's
`ptukey` needs about as many normal evaluations.

**The teachers disagree with each other here.** SciPy's `studentized_range.sf` is within 1e-9 only for p > 1e-5: near
p = 1e-9 it is 1e-5 off, and at df = 1e5 0.27% for every k. R's `ptukey` gives 0.00102 for (q 50, k 5, df 2), where mpmath
and SciPy give 0.002458. Both were settled with mpmath or the k = 2 identity, never by a vote.

**Alternative rejected:** porting R's `ptukey`. It is the lower tail, so it cannot give a small p-value, and it is wrong in
heavy tails, as above.

### The `cross_entropy` gradient

For one row, with e = exp(x - max) and Z = sum of e, the gradient is `s_j T - t_j`. It is now computed as
`(e_j * sum_{i != j} t_i - t_j * sum_{i != j} e_i) / Z`, the two "others" sums from a prefix and a suffix sum. No term is added
and then taken away.

- **Which results move:** every element with a target that is not 0. For one-hot rows that is the hot element: before
  `s - 1`, now `-(Z - e_j) / Z`. It moves by about an ulp in ordinary rows, and keeps its digits for a confident
  prediction: logits `[30, 0, -1.5]` gave -1.14353e-13 and now give -1.14456e-13, the exact value (an error of 9e-4 before).
  **Training with cross entropy changes in the last bits.** The other elements keep their bits.
- The golden matmul hash does not depend on it.

**Purposeful test change:** `cross_entropy_with_one_hot_targets_keeps_its_bits` in `crates/cjc-ad/tests/fuzzer_findings.rs`
pinned the old bits. It became `cross_entropy_with_one_hot_targets_keeps_its_digits`: the other elements keep the bits of the
softmax, and the hot one is within 4 ulp of mpmath, where the old rule is 1e-4 off.

## Checks

- `tests/open_findings_phase2.rs`, 7 tests: all fail or do not compile on the old code. `cjc-ad` 12 + 86 + more tests pass.
- Gradients, the 3,982 graphs of journal 0041 (seeds from 940,000,000), judged by PyTorch, JAX and the 80-digit reference:
  the two `cross_entropy` failures (seed 940001381, "CJC wrong", and one "accuracy lost in a tail") are gone. Nothing else
  changed. Evidence: `grad_old_rule.md`, `grad_new_rule.md`.
- p-values, `oracles/small_p.py` (seed 1, 300 programs): 606 `tukey_hsd` values judged, none wrong, largest error 6.1e-10,
  down to p = 7e-194. 331 values with k > 2 and p <= 1e-5 are not judged there: only `oracles/tukey.py` can, in seconds each,
  and the test has such cases. The judge for `tukey_hsd` is now `oracles/tukey.py`.
- Workspace suite without `cjc-difffuzz`: 12,773 passed, 0 failed, 125 ignored (369 binaries). The fuzzer crate is left out, because `same_outcome` is Adam's and is a `todo!()` now.
  To measure the gradients, a scratch copy of the fuzzer used the stand-in of commit `11a356c`.

## Limits

- The program fuzzer does not generate `chi2_sf` and `f_sf` yet, and it cannot run until `same_outcome` is written.
- `tukey_hsd` costs about 3.5 ms per pair of groups, many times more than before.
- `studentized_range_sf` is not a builtin. It returns NaN for df < 1, k < 2 or NaN.
- Scholium has no case for these functions.
