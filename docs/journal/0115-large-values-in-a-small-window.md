# 0115: Large values in a small window

- **Date:** 2026-12-31
- **Work:** fixes of wrong numbers before the rest of the Run 2 prompt, part 3; closes BAS-2
- **Claims:** C-139 (new), C-105 (updated)
- **Code:** `lib/bastion/rolling.cjcl`
- **Tests:** `tests/test_bastion_rolling.rs`, `tests/refs/bastion.py`

## Problem

`rolling_var([1e8, 1e8+1, 1e8+3, 1e8+2], 3)` gave `[2, 0]` instead of `[1.556, 0.667]`. It was computed as E[X²] - E[X]². Near 1e8 the squares are about 1e16, where neighbouring floats are 2 apart, so the difference of the two terms has no digits left. `rolling_std`, `rolling_zscore`, `rolling_cov`, `rolling_corr` and `rolling_beta` had the same fault. The tests passed, because their data were small (known since Phase 0 as BAS-2; Adam handed the fix over on 2026-12-31).

## The change

- **Every w-th value is an origin.** Each window contains exactly one of them. The window is calculated from the differences to it, and these are not larger than the range of the window.
- **Two running sums.** One goes backwards from the origin, one forwards. A window is the end of the first plus the start of the second. So each value is read twice, whatever w is; `window_mean` read it w times.
- No sum ever subtracts a value that leaves the window. So an outlier, a `NaN` or an infinity has no effect on windows that do not contain it.

## Checks

- **Against exact arithmetic:** 36 combinations of level (0, 1e8, 1e12), length and window, with a jump, outliers and a constant part. All six functions agree to 2e-13, in `cjc-eval`, MIR and optimized MIR.
- **Against fractions in Python:** random walks of 400 values at levels up to 1e12. The worst relative error of the variance is 3e-15; before, it was 1e4 at 1e8 and 4e12 at 1e12, both with w = 2.
- **12 new reference values** at 1e8 and 1e12 belong to the certificate `tests` of Bastion.
- **Planted mistakes:** 29, of which 26 are noticed. In the first run two more were missed, and the test data got a jump in the level. The last three change no result: two zeros that become floats one step later, and the guard against a negative variance. Rounding would need a window of about 1e8 values to reach that guard; it stays because it costs nothing.
- **One existing test changed:** `bastion_does_not_claim_too_much` required that the six functions name BAS-2 as a known fault. Now it requires that none does.
- Full suite: 13,315 passed, 0 failed, 125 ignored.

## Cost

Release build, `cjcl run --multi-file` (MIR), 10,000 values, 5 alternating rounds, median, noisy machine. New / old time:

| w | `rolling_var` | `rolling_corr` | `rolling_zscore` |
|---|---|---|---|
| 3 | **1.31** | **1.59** | **1.53** |
| 20 | **1.50** | **1.23** | **1.32** |
| 100 | 0.60 | 0.69 | 0.84 |
| 500 | 0.16 | 0.20 | 0.22 |

The time per value does not depend on w any more: about 1 µs for the variance. A first version that kept `window_mean` was 1.4 to 8 times slower than the old one and not used.

## Behaviour that changed

- Results differ in the last digits also for small values.
- `rolling_cov` with a `ys` that is too short was an error even if w is larger than the number of values. That case gives `[]` now, as with a `ys` that is long enough.
- A 1-D tensor works as `xs`; it was an error.

## Interview version

"Rolling variance was computed as the mean of the squares minus the square of the mean. With values near 100 million, those two numbers agree in all their digits, and the result was noise. I subtract a value from the window first, and split the windows so that two running sums are enough. It is exact to about 15 digits, and for large windows five times faster."

**Q: Why not update the variance as the window slides?**
A: Then you subtract the value that leaves. After an outlier, the rounding error of the large number stays in the sum forever. Here nothing is ever subtracted.

**Q: How do you know that the differences are small enough?**
A: The origin lies in the window. So no difference is larger than the range of the window, and the range is at most about sqrt(2w) standard deviations.

**Q: Why did the tests not find it?**
A: They compared with NumPy, but only on small values. A reference is only as good as its inputs.
