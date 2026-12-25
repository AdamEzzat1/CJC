# 0069: `mish` was zero where it should be small

- **Date:** 2026-12-24
- **Phase:** found while probing targets for the DAPP Phase 6 design; fixed first, on the owner's decision
- **Claim:** C-90
- **Tests:** `tests/mish_accuracy.rs`
- **Evidence:** `bench_results/mish_tail/`

## Problem

`mish(x) = x tanh(ln(1 + e^x))`. For negative x it lost digits, and below about x = -37 it lost all of them:

| x | before | now | 60-digit reference |
|---|---|---|---|
| -5 to -0.5 | up to 78 ulp off | up to 3.1 ulp off | |
| -30 | -2.8044e-12 | -2.8073e-12 | -2.8073e-12 |
| -37 | -0.0 | -3.1572e-15 | -3.1572e-15 |

Both executors gave the same wrong value, because both call `Tensor::mish`. So no comparison between them could see it, and the only test was `mish(0)`.

## Cause and change

`1 + e^x` is rounded before the logarithm sees it. When e^x is below 1.1e-16, the sum is exactly 1 and its logarithm 0. `ln_1p(e^x)` takes e^x itself. One line changes:
`(1.0 + x.det_exp()).det_ln()` becomes `x.det_exp().det_ln_1p()`.

**Result bits that change:** `mish` of most negative and many small positive inputs. Nothing else in the repository calls `mish`; no golden changes.

## Alternatives

Errors in ulp, mean / worst, 6,000 random points per region:

| Region | before | `ln_1p` (chosen) | without `ln` and `tanh` |
|---|---|---|---|
| -700 to -40 | all digits lost | 0.36 / 1.38 | 0.36 / 1.38 |
| -40 to -5 | up to all digits | 0.53 / 3.23 | 0.69 / 3.55 |
| -5 to -0.5 | 11.15 / 77.7 | 0.57 / 3.08 | 0.61 / 3.11 |
| -0.5 to 0.5 | 0.60 / 3.08 | 0.52 / 2.84 | 0.50 / 2.90 |
| 0.5 to 5 | 0.31 / 1.83 | 0.31 / 1.49 | 0.42 / 1.78 |
| 5 to 40 | 0.12 / 0.93 | 0.12 / 0.93 | 0.18 / 1.66 |

The third form uses `tanh(ln u) = (u² - 1) / (u² + 1)`. It is as accurate and took roughly a third of the time in a rough timing, but needs two branches. I kept the
one that reads like the definition. The faster one is a known answer for the Phase 6 search to find.

## Checks

- 35 reference points within 4 ulp; 5,000 points of the left tail against `x e^x`; signed zeros, large x, infinities, NaN; both executors.
- Four planted mistakes, the old formula among them: all caught.
- Scholium's sweeps at two seeds: no change. Scholium does not check `mish`.
- Full suite: 12,987 passed, 0 failed, 125 ignored (`bench_results/mish_tail/suite.txt`).

## Found, not changed

- `mish(-inf)` is NaN (`-inf * 0`), as before; the limit is 0.
- Below x = -708 e^x is subnormal, so digits are lost, and below about -745 the result is -0.0. `silu` does the same (journal 0049).
- Related open cases: GELU's tail (Scholium job 0007) and SiLU's slope (Phase 3 report).

## Interview version

**60 seconds.** "I was choosing targets for a search that improves formulas, and compared a few functions with a 60-digit reference. `mish` returned zero below -37, where the true value is
small but not zero. The formula adds 1 to e^x and takes the logarithm. When e^x is tiny, the 1 swallows it. `log1p` takes the small number directly. The fix is one line; the interesting part is that my two
executors agreed on the wrong answer, so only an outside reference could find it."

**Does an error of 1e-15 matter?** Not to most networks as a value. But the relative error is 100%, and a unit whose output is exactly zero passes nothing on.

**Why did the differential fuzzer miss it?** Both sides call the same function. Differential testing finds disagreements, not shared mistakes. That needs a reference.

**Why 4 ulp and not 0.5?** Three rounded functions and a product follow each other. The worst of 42,000 random points was 3.23.
