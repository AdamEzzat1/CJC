# 0116: The error that every deviation shares

- **Date:** 2026-12-31
- **Work:** fixes of wrong numbers before the rest of the Run 2 prompt, part 4
- **Claims:** C-140 (new)
- **Code:** `crates/cjc-runtime/src/stats.rs`, `crates/cjc-runtime/src/spread.rs`
- **Tests:** `tests/test_large_level_statistics.rs`

## Problem

For 40 values between 0 and 16 plus 1e12, `skewness` was wrong by 2e-4, `z_score` by 2e-4, `kurtosis` by 3e-6, `cor` and `sample_cov` by 3e-10 and `variance` by 4e-11 (relative). The result should not depend on the 1e12 at all.

The sums were exact. The fault is the mean: near 1e12 neighbouring floats are 1.2e-4 apart, so the mean is rounded to that. Every deviation `x - mean` has the same error c, and equal errors do not cancel. The variance gets c² too much, the skewness about 3c/σ.

## The change

- **The error is known exactly.** The accumulator still holds the exact sum. Without n · mean, what is left is n · c. That takes four additions, whatever n is. The product must be exact too, and the program allows no fused multiply-add, so the mean is split into two halves of 26 and 27 bits.
- **It is taken out of the moments at the end:** E[(d - c)²] = E[d²] - c², and the same for the third and fourth moment and for covariances. `z_score` subtracts c from every value.
- Changed: `variance`, `sd`, `se`, `sample_variance`, `sample_sd`, `skewness`, `kurtosis`, `z_score`, `cov`, `sample_cov`, `cor`, `cor_matrix`, `cov_matrix`, `t.var()`, `t.std()`, `tensor_var_axis`, `tensor_std_axis`, and what calls them, such as `f_test` and `cor_ci`.

- `t.var()` uses plain sums and has no exact sum. There c is the plain mean of the deviations, in a second loop.

**Not used:**

- **Summing the deviations exactly.** The first version. As exact, but `cor` took 1.6 to 1.9 times as long.
- **Subtracting the first value first.** Just as exact, but the bits would depend on the order of the data. These functions promise that they do not.
- **Subtracting c from every deviation of the variance.** Tried first. It changed the last bit of 8% of ordinary variances, and not for the better: of those, 530 came closer to the exact value and 1,104 moved away. `tests/spread_overflow.rs`, which requires that ordinary results keep their bits, failed. With the correction at the end, c² is far below the last digit and the test passes unchanged.

## What changes for ordinary data

400 random data sets per function, old and new program:

| level | variance, sd, se, cov, sample_cov, cor, t.var, t.std | skewness, kurtosis, z_score |
|---|---|---|
| 0 | none changed | 300, 57 and 314 changed, by at most 2e-13 |
| 1e6 | 1 to 17 changed, by at most 7e-16 | 368 changed, by up to 4e-6: the old error |
| 1e9 | 186 to 256 changed, by up to 8e-10 | 376 changed, by up to 2e-3: the old error |

## Checks

- **Against exact integers:** n from 4 to 5,000, six levels from 0 to ±1e15, both signs. All functions agree to 3e-14 (`t.var()`, with plain sums, to 3e-14 √n).
- **Order:** rotating and reversing the data changes no bit.
- **Equal values** still have the variance 0 and the same errors. NaN and infinity stay visible.
- **Both executors** print the same text at levels 0, 1e3, 1e9, -1e12 and 1e15.
- **Guards:** `cov` of values near 1e300 stays infinite and does not become NaN. `t.std()` of 987,741 equal values is 0; without the guard the variance there is -2e-32, and its root NaN.
- **Planted mistakes:** 29, of which 27 are noticed; the other two change no result. The first rounds missed the guards and the product for counts above 2^26, which have tests now.
- Full suite: 13,323 passed, 0 failed, 125 ignored.

## Cost

Release build, `cjcl run`, interleaved, 7 rounds, two runs, noisy machine (single rounds range from 0.5 to 2). Median of new / old time:

| | n = 20 | n = 10,000 |
|---|---|---|
| `variance`, `sd` | 1.08 to 1.14 | 0.84 to 1.19 |
| `skewness` | 1.03, 1.14 | 0.90, 0.98 |
| `kurtosis` | **1.41, 1.39** | **1.44, 1.27** |
| `z_score` | 1.10, 1.16 | 1.23, 0.99 |
| `sample_cov` | 1.27, 1.17 | 1.12, 1.05 |
| `cor` | 1.09, 1.19 | 0.99, 1.07 |
| `t.var()` | 0.90, 1.13 | 2.44, 1.44 |

- About 0.1 to 0.2 µs more per call for short arrays. For long ones there is no clear difference, with two exceptions.
- `kurtosis` needs the third moment as well, so it has one more exact sum.
- `t.var()` has a second loop. Its times vary so much (0.6 to 3.6) that these numbers are only a rough guide.

## Left open

The same fault, measured with the same data at 1e12, is still in functions that calculate their own mean: `t_test_two_sample` and `anova_oneway` (1e-4), `jarque_bera`, `cohens_d`, `acf` and `ks_test` (2e-5), `anderson_darling` and `t_test` (3e-6 to 7e-6), `bartlett_test` (1e-10). Some of them also subtract two rounded means, which this formula does not repair. In data frames, `summarise`, its streaming form and the rolling variance are three more algorithms; I have read them, not measured them. The rolling one removes old values from a running sum, as Bastion did.

## Interview version

**60 seconds:** "Our variance used exact summation and still lost digits for values near 1e12. The sum was exact, but the mean has to fit in a float, and near 1e12 floats are a ten-thousandth apart. So every deviation was wrong by the same small amount. Random errors average out, this one does not, and the skewness was off in the fourth digit. The nice part is that the error is known: the exact sum minus n times the mean is what rounding took away. I subtract its effect at the end. For ordinary data the correction is below the last digit, so the variances people already have keep their bits."

**Q: Why not subtract the first value, as everyone does?**
It is as exact, but then the result depends on which value comes first. These functions give the same bits for every order of the data, and a test holds them to it.

**Q: Is this a known method?**
For the variance, yes: it is the corrected two-pass algorithm (Chan, Golub and LeVeque). The textbook version corrects for the rounding of a plain sum. Here the sum is exact, only the rounding of the mean is left, and it is read from the sum without another pass.

**Q: How do you know the new results are right?**
Adding a whole number to whole numbers changes no central moment. So the test calculates the moments of the small numbers with 128-bit integers, without rounding, and compares them at every level.
