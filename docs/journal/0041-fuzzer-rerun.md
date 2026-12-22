# 0041: the fuzzer and Scholium again, after journals 0033 to 0040

- **Date:** 2026-12-20
- **Phase / step:** Phase 2, check of eight commits
- **Claims:** none new
- **Owner decision (2026-12-20):** "Commit, then fuzzer"
- **Commit(s):** checked `80aec92`; the commit that adds this file changes no code
- **Status:** done; no fault from the eight commits

## Why

The charts, p-values and distribution functions changed in journals 0033 to 0040 without a new run of the program fuzzer or Scholium.

## Results

All seeds are new.

| Check | Amount | Result |
|---|---|---|
| Programs: executors, schedules, rewrites | 20,000 programs, 2,800 schedules, 24,508 rewrites | no disagreement |
| Operations against NumPy, Julia and exact results | 60,783 cases | nothing new |
| Data frames against dplyr | 5,000 chains | nothing new |
| Gradients against themselves | 19,908 graphs, 8,047 also as scripts | no disagreement |
| Gradients against PyTorch, JAX and 80 digits | 3,982 graphs | one new finding, see below |
| Scholium `sweep` | 141 | 138 pass, the same 3 fail |
| Scholium `tensor-sweep` | 409 | 408 pass, the same 1 fails |
| Scholium on the operations of the 3,982 graphs | 800 | 32 fail, explained below |

Apart from the revision, both sweep reports are identical to the earlier ones.

## What this does not cover

The program fuzzer generates no statistics functions: no tests, p-values, distributions or charts. So this run shows that the eight commits
broke nothing else. The new statistics code is checked by its own tests and by SciPy, R and mpmath (journals 0034 to 0040).

## Findings

Neither comes from the eight commits. A build from journal 0022 gives the same 3,982 graphs and gradients, bit for bit.

1. **`cross_entropy` loses digits when the targets have a large sum** (seed 940001381). The gradient is `softmax * total - target`. With a total
   of 788 and softmax near 1, two numbers near 787 are subtracted, and the error is 1.0e-13 on 4.76. The judge calls it "CJC wrong", because
   its rule for lost digits looks at the incoming gradient only, not at the targets. In 2,000 similar cases the largest error is 2.6 units for
   CJC's formula and 3.8 for PyTorch (unit: total * 2^-53). Leaving the target's own term out of the sum gives 0.57, and a median 40 times
   smaller. It belongs to Scholium job 0001 (Phase 3). The judge is not changed. Fixed in journal 0044 with that formula.
2. **Scholium reports a wrong `clamp` gradient where CJC is right.** For `clamp(414.374, 415.263)` at x = 415.332, the gradient is 0. Scholium's
   finite difference uses a step of 0.001 * |x| = 0.415, but keeps a fixed distance from the edges, so the step crosses the edge 0.069 away.
   This is for the owner: the Scholium repository is read-only here.

The 32 failures are that `clamp` (2, one per backward pass) and 30 signed zeros: `backward` and `backward_with_seed` differ in the sign of zero
for `clamp`, `relu` and `pow`, as in journal 0013. Fixed in journal 0046.

Evidence: `bench_results/phase2_rerun/`.
