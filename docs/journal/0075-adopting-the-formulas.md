# 0075: adopting the formulas the search found

- **Date:** 2026-12-25
- **Phase:** DAPP Phase 6, Tier 4 of step 2, on the owner's decision
- **Claims:** C-97; C-63, C-65, C-90, C-93 and C-94 updated
- **Decision record:** ADR-0067
- **Tests:** `crates/cjc-ad/tests/gelu_silu_formulas.rs`, `tests/mish_accuracy.rs`
- **Evidence:** `bench_results/phase6_adopt/`

## Problem

Journals 0071 and 0072 found better formulas for GELU, GELU's slope, SiLU's slope and `mish`, and left them in a patch. GELU was `-0.0` for x below about -7.2, where the true value is small but not zero,
and its slope was NaN for a huge x.

## The change

`adopt.patch` of `bench_results/phase6_slope/`, unchanged except for two comments. The bits are those that were checked on held-out points.

**Result bits that change:** GELU and `mish`, and the gradients of GELU and SiLU, in both executors. SiLU's value keeps its bits.

## Old and new

12,000 points between -12 and 12, error in ulp, mean / worst (`compare.txt`):

| | x | old | new |
|---|---|---|---|
| GELU | -12 to -7 | all digits lost | 38 / 257 |
| | -5 to -2 | 9.4e4 / 4.6e6 | 4.9 / 31 |
| | 2 to 5 | 0.32 / 1.11 | 0.42 / 1.34 |
| GELU's slope | -12 to -7 | all digits lost | 47 / 330 |
| | 2 to 5 | 1.10 / 5.99 | 0.35 / 1.14 |
| | 5 to 12 | 1.31 / 11.5 | 0.12 / 1.04 |
| SiLU's slope | 5 to 12 | 2.05 / 7.85 | 0.40 / 1.44 |

The new GELU is slightly worse for positive x, by about 0.1 ulp at most on average. What remains in the left tail is the rounding of `k`, which `e^2k` amplifies. Next to a zero of the slope both formulas are
hundreds of ulp off, because the input's own rounding is amplified there.

**A gain nobody asked for:** GELU's second derivative at x = 20 was wrong in the third digit, and is now right to 13.

## Tests changed on purpose

- `shared_rules_keep_the_old_bits` compares each rule with the formula it replaced. It now leaves out GELU, and the slopes of GELU and SiLU.
- `oracles/rules.py` had accepted any error of GELU. It now accepts it only for |x| >= 20: the tail at -20, and the second derivative at 1e300.

## What went wrong on the way

My limit for the tail was too tight twice, and once I explained it with a wrong exponent. The limit in the test is now derived: four roundings in `2k`, each worth at most |2k| ulp. At x = -5, where the first limits failed, 60% of it is used.

## Checks

- 13 planted mistakes, all caught (`planted_mistakes.txt`), the old GELU, the old slope of SiLU and an older `mish` among them.
- Scholium: the stability check of GELU failed for value and slope before, and passes now. Sweeps at four seeds as before, the four known-bad specs still caught (`scholium.txt`).
- Fuzzer in five modes: no disagreement (`fuzz.txt`).
- Full suite: 13,048 passed, 0 failed, 125 ignored.

## Limits

- GELU's second derivative at 1e300 and the slopes at infinity are still NaN.
- Measured, not proved.
- This is GELU's tanh approximation, as before. It differs from the exact GELU by up to 0.0005, far more than any rounding here.
- The Scholium records named in `docs/AUTODIFF-SPEC.md` are of the old formulas. New ones need a pull request there.

## Interview version

**60 seconds.** "My language's GELU returned zero for inputs below minus seven, and its gradient was NaN for huge ones. JAX loses the same digits, so comparing with it did not show it. A search tool I had built found better formulas,
and this step put them into the product. That took longer than it sounds: the new bits had to be the ones I had checked, one test that pinned the old bits had to change on purpose, and an independent checker that used to fail now passes. GELU
is also a quarter faster, and mish three times."

**Does a value of 1e-15 matter in training?** As a value, rarely. But a gradient of exactly zero teaches nothing, and a NaN spreads through the whole model.

**How do you know the new code is right and not just different?** Three outside checks: a 60-digit reference, identities such as `gelu(x) - gelu(-x) = x`, and a separate verification tool with its own references. And I put the old formula back in to see the tests fail.

**Isn't it risky to use code a search produced?** The search only proposes. Nothing about it is trusted: the formula was judged on points it had never seen, and I read every line that landed.
