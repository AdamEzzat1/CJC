# 0067: how wrong can `matmul`, `dot`, `sum` and `exp` be?

- **Date:** 2026-12-24
- **Phase:** DAPP Phase 5 step 7 (accuracy bounds)
- **Claim:** C-88; C-04, C-16 and C-19 updated
- **Document:** `docs/spec/ACCURACY-BOUNDS.md`
- **Tests:** `tests/accuracy_bounds.rs`, references `tests/refs/accuracy_bounds.py`
- **Evidence:** `bench_results/phase5_step7/`

## Problem

We had measured errors but no bounds. A measurement says how wrong a function was on some inputs, a bound says how wrong it can be. For `exp`
the code said "< 1 ulp", and nothing proved it.

## What came out

| Function | Bound | Largest error found |
|---|---|---|
| `matmul`, inner length k | m roundings, m = min(k, 64) + ceil(log2(ceil(k / 64))) | 0.98 of the bound |
| `sum` | 0.5 ulp | correctly rounded each time |
| `dot` | 0.5 ulp + one rounding for each product | as the bound says |
| `exp` | 1.0216 ulp | 0.895 ulp |

**Behaviour that changes:** none. Comments and documents only.

- The fixed tree of `matmul` was built for determinism. It also makes the bound 58 times smaller than a plain loop's at k = 4,096.
- For `exp` the analysis is below 1 ulp on 99.6% of the reduced range, and above in a sliver at its lower end. The comment now says what is proved.
- That sliver is where a search found 0.895 ulp. The largest on record was 0.83, from 60,000 random points.

## Wrong on the way

- A first, simple analysis of `exp` gave 1.17 ulp: it counted the error of the reduced argument twice.
- I had allowed the reduced argument 2^-40 beyond ln2 / 2. A check in the script failed: the code compares only the high word of x, so it is up to
  about 1e-9. The range is wider now.
- I first listed three of our own oracle figures as Scholium's. The table now has Scholium's own, from its reports.

## Checks

- The formula for m against a count on the real tree, for every k up to 5,000.
- 80 inputs with exact references, through all matmul kernels at once. A plain loop breaks the bound more than 50 times on one of them.
- 1,000,000 points of `exp`: none above the bound of its slice.
- Eight planted mistakes: all caught.
- Full suite: 12,977 passed, 0 failed, 125 ignored.

## Interview version

**60 seconds.** "Our docs said exp is accurate to one unit in the last place. I asked who proved it, and nobody had. So I went through
the code line by line, bounding each rounding, by script over a thousand slices of the input range. It proves 1.02, not 1. The analysis also showed where the worst
inputs must be, and a search there found an error larger than any random test had. So the comment now says 1.02 proved, 0.9 observed. For matrix
products the bound was a present: the summation tree we chose for reproducibility cuts it 58 times at length 4,096."

**Why not say 'below 1'?** Because it is probably true and not proved. The two are different claims, and the gap is written down.

**How do you test a bound?** From both sides. Exact references must stay inside, and a hard input must come close, otherwise the bound could be loose by any
factor. Ours reaches 98%. A deliberately worse algorithm must break it.

**Does a small bound mean an accurate product?** No. It is relative to the sum of the absolute products. When they cancel, the result can lose every
digit and still be inside the bound.
