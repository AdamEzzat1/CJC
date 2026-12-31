# 0107: The mean of an array is exact until the division

- **Date:** 2026-12-30
- **Work:** Run 2 ecosystem prompt, Phase B, library 1, step R1 (`docs/program/REDUCE-DESIGN.md`)
- **Claim:** C-132
- **Code:** `crates/cjc-runtime/src/accumulator.rs`, `mean` in `crates/cjc-runtime/src/builtins.rs`
- **Tests:** `tests/test_exact_mean.rs`, references in `tests/refs/exact_mean.py`
- **Decision record:** ADR-0049, section of 2026-12-30

## Problem

The new library `reduce` will promise an exact sum for every list. Reading the code for that showed two faults.

**`mean` of an array could be badly wrong.** For `[1.0, 1e100, 1.0, -1e100]` it gave 0. The sum is 2, and the mean of a tensor gave 0.5. For `[1e308, 1e308, -1e308]` it gave `inf`, because the sum overflowed on the way. The cause was compensated summation, which helps with small errors but not when large numbers cancel.

**A counter could go back to zero.** The accumulators count infinities, and the f32 one also the values in each bin, with 32 bits. After 2^32 of them the count was 0 again. An infinite sum became a finite one. In the f32 accumulator a bin with count 0 is skipped, so 2^32 ordinary values, 16 GB, would have been left out of the sum. A debug build stops with an error; a release build goes on.

## The change

- `mean` of an array uses the exact sum, then divides once. So for Floats `mean(xs)` is `sum(xs) / n`, and the mean of a tensor with the same values.
- The counters stop at their maximum.

**Result bits change** for `mean` of an array, in both executors. No other builtin changes. Against the old build, 300 lists each:

| Data | Lists with another mean | Largest relative change |
|---|---|---|
| normal, 10 values | 93 | 3.2e-15 |
| normal, 1,000 values | 131 | 1.4e-14 |
| near 1,000, 100 values | 0 | 0 |
| sizes 1e-8 to 1e8, 20 values | 86 | 4.6e-15 |

The new value was `math.fsum(xs) / n` in all 1,200 cases.

The 147 recorded lines of Bastion stayed the same. Its certificates were renewed, because they name the runtime.

## Checks

- 200 lists that are hard to add, against Python's `math.fsum`, bit for bit: `mean`, `sum` and `Tensor.mean`, in `cjc-eval`, MIR and optimized MIR. All tests except the next one were run on the old code too, and failed there.
- The sum of 2^100 copies of the largest float and of its negative cancels to the last digit.
- 20 planted mistakes, all caught: each of the 15 counters going back to zero again, and five wrong ways to divide or add in `mean`.
- Full suite: 13281 passed, 0 failed, 125 ignored. The run was interrupted once; the programs that had not finished were run afterwards on the same code.

## Limits

- Two roundings, one in the sum and one in the division. So the result is not always the float nearest to the true mean.
- The sum itself can still be too large for a float: `mean([1e308, 1e308])` is `inf`.
- `mean` in data frames (`summarise`, `group_by`) and the pieces of `variance` elsewhere still use compensated sums.
- Speed was measured for the sums alone, in a short run: 4.4 ns per value exact, 4.6 ns compensated.

## Interview version

"Our `mean` said that the average of 1, 1e100, 1 and -1e100 is 0. It is 0.5. The sum already had an exact method, so now the mean uses it. On normal data the last digits can move a little."

**Q: Why was compensated summation not enough?**
A: It remembers one rounding error. When 1e100 comes, the error to remember is itself lost, because a float has only 16 digits.

**Q: How can a sum be exact?**
A: Every float is a whole number times 2^-1074. The code adds one very long whole number and rounds at the end.

**Q: Why fix a counter that needs four billion infinities?**
A: The next step is a proof for every input. It would be false for that one.
