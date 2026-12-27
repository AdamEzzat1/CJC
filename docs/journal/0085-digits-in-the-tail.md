# 0085: Digits in the tail of the normal distribution

- **Date:** 2026-12-27
- **Work:** Run 2 ecosystem prompt, Phase 0, BAS-3
- **Claims:** C-107
- **Code:** `lib/bastion/dist.cjcl`
- **Tests:** `tests/test_bastion_library.rs`, `tests/refs/bastion.py`
- **Evidence:** `bench_results/bas3_tails/`

## Problem

`norm_sf(x)` is the probability of a value above `x`. It was computed as `1 - normal_cdf(x)`. For a large `x` the cdf is almost 1, and the subtraction leaves only rounding errors. From about x = 8.3 the answer was exactly 0.

Two more functions of the file subtract from 1. `norm_logsf` had the same fault. `exp_ppf` had it at the other end: `1 - q` is exactly 1 for a tiny `q`.

## The change

| Function | Before | Now |
|---|---|---|
| `norm_sf(x)` | `1 - normal_cdf(x)` | `normal_cdf(-x)`, equal by symmetry |
| `norm_logsf`, z below 0 | `log(1 - normal_cdf(z))` | `log1p(-normal_cdf(z))` |
| `norm_logsf`, z from 0 to 30 | the same | `log(normal_cdf(-z))` |
| `norm_logsf`, z from 30 | the same; minus infinity from about 38 | the asymptotic series, four terms |
| `exp_ppf(q, rate)` | `-log(1 - q) / rate` | `-log1p(-q) / rate` |

## Result

Largest relative error on 6,000 random points for each function, against arithmetic with 60 digits:

| Function | Range | Before | Now |
|---|---|---|---|
| `norm_sf` | 2 to 5 | 1.5e-10 | 3.1e-15 |
| | 5 to 8 | 0.066 | 9.4e-15 |
| | 8 to 30 | 1 (no digits) | 1.4e-13 |
| `norm_logsf` | -12 to -5 | 1 | 2.4e-14 |
| | 5 to 8 | 1.2e-3 | 3.5e-16 |
| | above 38 | infinite | 3.2e-16 |
| `exp_ppf` | q below 1e-8 | 1 | 9.5e-17 |

Above x = 37.5, `norm_sf` is smaller than the smallest normal `f64`. Fewer bits are left there: the error reaches 8e-9 before x = 38. Use `norm_logsf` for such values.

## Checks

- 38 new calls in the reference table with exact values, compared relative to their size. The table compared small numbers with an absolute tolerance until now, so it accepted 0 for 7.6e-24.
- The audit probe `bas3_norm_sf_keeps_upper_tail` is a permanent test.
- 93 planted mistakes in the file, 79 caught. The other 14 change no result, or less than the tolerance: for example the limit 30 can be 30.3, because both formulas are accurate there.
- Infinities and NaN give the same as before.
- Full suite: 13,117 passed, 0 failed, 125 ignored.

## Changed results

All three functions, in the last digits also outside the tails.

## Interview version

"A library function for tail probabilities computed one minus the cdf. Ten standard deviations out it returned zero instead of 7.6e-24. The fix was to use the symmetry of the normal distribution, so nothing is subtracted. I looked for the same pattern in the rest of the file and found two more. The existing test compared with an absolute tolerance, and there zero is as good as 1e-24, so I made the tail tests relative."

**Q: Why does it matter if a p-value is 0 or 1e-24?**
A: Corrections for many tests multiply it, and rankings compare it. Zeros cannot be ranked, and the logarithm of 0 is minus infinity.

**Q: Why not always use the logarithm of `normal_cdf(-z)`?**
A: Near z = 38 the probability is below the smallest number that a double can hold. The logarithm, about -726, is an ordinary number, so it needs a formula that never computes the probability.

**Q: Why the limit 30?**
A: The series gets better with a larger z, the direct formula fails at 38. At 30 both are accurate to about 15 digits.
