# 0101: Ties lost by rounding

- **Date:** 2026-12-28
- **Work:** Run 2 ecosystem prompt; found while writing Bastion's manifest (journal 0100)
- **Claim:** C-126
- **Code:** `permutation_test_mean`, `permutation_test_corr` in `lib/bastion/resampling.cjcl`
- **Tests:** `tests/test_permutation_tests.rs`

## Problem

A permutation test puts the data into many random orders and counts how often the difference is at least as large as the observed one. The share is the p-value.

`[0.1, 0.2, 0.3]` against `[0.4, 0.5, 0.6]` gave 0.035. The exact value is 2 of 20 orders, 0.10. The same data times 10 gave 0.101.

**The reason:** many orders give exactly the observed difference. On paper these are ties and count. In the computer 0.1 + 0.2 + 0.3 depends on the order of adding, so some ties came out one rounding step smaller and were not counted. The p-value was too small, and a small p-value means "significant".

**It was common.** Random data as whole numbers and the same data as decimals must give the same p-value, because the same seed gives the same orders. For the mean 152 of 300 pairs differed, for the correlation 61 of 260.

**NaN gave p = 0.** Every comparison with NaN is false, so nothing was counted.

## The change

An order counts if its difference is at least the observed one *minus a tolerance*. The tolerance is just larger than all roundings together:

- mean: `eps * (n + 4) * largest value`
- correlation: `eps * 12 * (largest x / sd(x) + largest y / sd(y))`

If the difference or correlation is not a finite number, the p-value is NaN.

**Not chosen:**
- *SciPy's way*, a tolerance of 100 eps relative to the observed difference. Rounding errors grow with the values, not with their difference. Data such as 1e8 + 0.1 would still lose ties.
- *Exact sums.* They do not help: 0.1 + 0.5 and 0.2 + 0.4 are different numbers already in binary.

**Changes for programs:** p-values stay the same or become larger. Whole numbers of normal size give the same as before.

**The error is on the safe side now.** An order that is truly smaller by less than the tolerance is counted, which makes the p-value a little too large.

## Checks

- 40 random data sets per function, each in several units (divided by 3, 7, 10, 100, moved by 1000, -100000, 1e8, ...): the same p-value as for whole numbers.
- Exact values for small cases. A true difference of 1e-12 between values near 2 is still seen.
- `cjc-eval`, MIR and `--mir-opt` agree.
- 8 planted mistakes, all caught, among them a tolerance that is too large.
- Full suite: 13209 passed, 0 failed, 125 ignored.

## Found, not changed

- The p-value can still be 0, when none of the random orders reaches the observed difference. Many authors count the observed order too: (count + 1) / (b + 1). That would change every p-value, so it is a decision.

## Interview version

"Our permutation test gave p = 0.035 where 0.10 was right. It compared floating-point sums with `>=`. Sums that are equal on paper differ by a rounding step, depending on the order, so ties were lost. Now it allows a tolerance that comes from the size of the possible rounding errors."

**Q: How did you test it without knowing the right answers?**
A: With pairs. The data in tenths and the same data as whole numbers must give the same p-value, and whole numbers are added without rounding.

**Q: How do you choose the tolerance?**
A: By counting the roundings. Each one is at most half an eps times the largest value, and there are about n of them. It must be larger than that, and not much larger: a test with a true difference of 1e-12 checks the other side.

**Q: Why did the old test not find it?**
A: Its reference data were whole and half numbers. There nothing is rounded.
