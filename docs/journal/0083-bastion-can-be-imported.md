# 0083: Bastion can be imported

- **Date:** 2026-12-26
- **Work:** Run 2 ecosystem prompt, Phase 0, BAS-1 (`docs/program/LIBRARY-IMPORTS-DESIGN.md`, PR 1)
- **Claims:** C-105
- **Code:** `lib/bastion/*.cjcl`
- **Tests:** `tests/test_bastion_library.rs`, with `tests/refs/bastion.py` and `.txt`
- **Evidence:** `bench_results/bas1_importable/`

## Problem

Every function of the statistics library was private, so no program could import one. The 21 tests did not notice: each contained its own copy of the function that it tested.

## The change

- **56 functions are `pub`.**
- **Six are removed:** `acf`, `cohens_d`, `diff`, `ewma`, `jarque_bera` and `robust_scale`. They are also builtins, and an imported function wins over a builtin. An import would have changed what those names compute; `robust_scale` of data with NaN gave zeros.
- **`norm_logpdf` and `lognorm_pdf` work.** They used `PI`, but the builtin is the function `PI()`. Both had failed on every call since they were written.
- **The tests use the shipped files.** The 21 tests import the library now. New: 104 calls with values from numpy, scipy and statsmodels, both executors on the same calls, no private function, no function without a reference, no name of a builtin, and the probe `bas1_bastion_is_importable`.

## Result

2,240 random calls of the old and the new library, half of them with NaN, infinities or very short arrays: 50 of 56 functions print the same bits. The other six:

| Function | Change |
|---|---|
| `pacf`, `acf_with_ci`, `rolling_autocorr` | last digits; they use the builtin `acf` |
| `hedges_g` | the builtin `cohens_d`: last digits can differ; an error, not NaN, if a group has fewer than two values |
| `norm_logpdf`, `lognorm_pdf` | a result, not an error |

## Found, not changed

**`fractional_diff` is wrong.** The weights of (1-B)^d alternate through a minus sign, and the code lacks it. With d = 1 it adds neighbours: `[1, 2, 4, 7, 11]` gives `[3, 6, 11, 18]`, not `[1, 2, 3, 4]`. The old test only asked for more than zero values. The correction is one character and gives the reference values. It changes results, so it waits for Adam. The test lists the function as known wrong and fails when it is corrected, so that the entry is removed.

**Corrected afterwards, in its own commit (Adam's decision).** `fractional_diff` now uses `-w[k-1]`. The example above gives `[1, 2, 3, 4]`. It agrees with the reference for d = 0, 0.4, 0.7, 1 and 2, also with all weights and no threshold. The list of known-wrong functions is gone from the test. With the four new calls, 639 of 736 planted mistakes are caught; in this function 1 is left, which only matters if a weight equals the threshold exactly. No other code uses the function, so only the 26 tests of the library ran again, not the full suite.

## What the checks found

- **My reference table was too weak.** I changed each operator and constant of the library in turn. The first table caught 566 of 736. My sample spectrum had a geometric mean of exactly 1, which hid mistakes in `spectral_flatness`, and most special cases were never reached. With 43 more calls it catches 626. Most of the other 110 change no result, or lie in the random resampling, which is checked only within 0.03 to 0.05.
- **Three mistakes in the structure** are caught: a private function, a function with the name of a builtin, a corrected `fractional_diff` that is still listed as wrong.
- Full suite: 13,096 passed, 0 failed, 125 ignored. It ran with the first 61 reference calls; the 43 later ones were tested on their own.

## Interview version

"Our statistics library had 21 passing tests, and nobody could import it. The tests contained copies of the functions, so they never touched the shipped files. I made the tests import the real library and compared all functions with scipy and statsmodels. Making it importable was one keyword per function, but it also exposed six functions that would have silently replaced better builtins, two that had never worked, and one with a wrong sign."

**Q: Why remove functions instead of letting the import win?**
A: The same name would then mean two things. One version turned missing data into zeros, which looks like a valid result.

**Q: How did a wrong sign survive a test?**
A: The test asked whether the output had any values. A test should compare with a value from an independent source.

**Q: How do you know that your new tests are good enough?**
A: I planted 736 mistakes. The first round missed 170, and that showed me which inputs were missing.
