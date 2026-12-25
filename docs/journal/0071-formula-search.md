# 0071: a search that finds the formulas people found

- **Date:** 2026-12-25
- **Phase:** DAPP Phase 6, step 2 (`docs/program/PHASE6-DESIGN.md`)
- **Claims:** C-92, C-93
- **Tests:** `tools/cjc-formula/tests/formula.rs`
- **Evidence:** `bench_results/phase6_step2/`

## Problem

Three formulas in CJC have room to improve, and a person already knows how: GELU returns `-0.0` for x below about -7.2, SiLU's slope is about 15 ulp off for large x, `mish` is accurate but slow.
A search that cannot find these answers would not be worth using on harder functions. CJC itself is **not changed** in this step.

## The change

New dev-only crate `tools/cjc-formula` on top of `cjc-evolve`.

- **A candidate** is an expression, or one for x < 0 and one for the rest, run with CJC's own math functions.
- **Changes** come from 40 identities such as `exp(a + b) = exp(a) exp(b)`, and from a step that writes a formula as one fraction and cancels like terms. None of them names a target.
- **Error** is measured against mpmath (`oracles/formula_refs.py`), divided by the condition number, per region of x. A region counts with its worst quarter, a formula with its worst region.
- **Cost** counts operations. Repeated ones count once.
- **Two stages:** lexicase and MAP-Elites first, then NSGA-II from what both found.

## Results

Eight seeds that were not used while tuning; random search has the same rules and the same 120,000 proposals. Cost of the cheapest formula with at most 1.2 lost bits everywhere:

| target | today | evolved, 8 seeds | random, 8 seeds |
|---|---|---|---|
| GELU | 28, but 45 bits lost | 29 to 30 | 30.5 to 31 |
| SiLU's slope | 30, but 12 bits lost | 29.5 to 32 | 32 to 32.5 |
| `mish` | 61 | 30 to 61; below 61 on 5 of 8 | 61 on all |

On held-out points, whose seed is the hash of the frozen finalists, one finalist failed (SiLU at cost 29.5: 1.20 became 1.40 bits). The picks:

| | formula | lost bits, held out | time, new / today |
|---|---|---|---|
| GELU | `x / (1 + exp(-2k))` | 45.0 to 1.0 | 0.74 |
| SiLU's slope | by sign of x, from `e = exp(-abs x)` | 15.6 to 1.05 | 1.01, no difference |
| `mish` | by sign of x, one `exp`, no `ln` or `tanh` | 1.10 to 1.05 | 0.34 |

`mish` is, up to writing `e + e` for `2e`, the formula a person had found before. Time: 41 interleaved rounds, medians; A/A 1.01, 1.00, 1.00 (single rounds are noisy, `speed.txt`).

**Tried in a scratch clone** (`adopt.patch`, not applied here): the Rust code gives the bits of the finalists at all 32,768 held-out points. Scholium: 141 of 141 gradient checks at four seeds, 408 of 409
tensor checks (the known empty argmax). Its four known-bad specs were still rejected afterwards; they were not run before. One CJC test fails on purpose, `shared_rules_keep_the_old_bits`.

## What went wrong on the way

- **GELU and `mish` were not found at first.** Replacing `tanh` pays off only about eight steps later. A rule `1 + tanh a = 2 / (1 + exp(-2a))` would have been the answer in disguise; collecting like terms is general.
- **The cost of the dearer branch** gave no credit for improving one branch. It is now the mean.
- **The points missed |x| > 700,** where SiLU's slope is 0 although the true value is not. Found while checking which inputs overflow.
- The rewriting step took 35 times longer than needed, more than the scoring.
- `exp` overflows in the new GELU for x < about -24. The value is right, but a `Dual` would be NaN, so the patch gives it an explicit slope.

## Limits

- The engine was tuned on these three targets, with other seeds. A fourth target would be the fair test of whether it generalises.
- For GELU and SiLU, random search with the same steps also finds accurate formulas. There the rules do most of the work, and selection only makes them a little cheaper.
- `mish` needs about 120,000 proposals and still fails on 3 of 8 seeds.
- **GELU's slope** has the same cancellation (Scholium fails it) and was not a target. Adopting only the value would leave a right value with a wrong slope for x below about -7.
- Full suite: 13,015 passed, 0 failed, 125 ignored (`bench_results/phase6_step2/suite.txt`).

## Checks

26 planted mistakes, all caught (`planted_mistakes.txt`). Nine were not at first: eight tests were missing, and one check turned out to be redundant and was removed.

## Interview version

**60 seconds.** "I wrote a small tool that searches for better floating-point formulas. It starts from the formula in my compiler, applies algebraic identities at random, and scores each result
against a 60-digit reference and by the number of operations. I tested it where I knew the answer. It turned a GELU that loses all its digits for negative inputs into one that is right to about an ulp and a quarter faster, and it
found by itself the version of mish without tanh, three times faster. Then I checked the winners on inputs that could not have been known during the search, and one of them failed there."

**How is this different from Herbie?** Same idea, much smaller. Mine uses the exact math functions my language ships, so the measured error is the real one, and it repeats bit for bit.

**Why divide by the condition number?** Near a root, any formula has a large relative error, because the input itself is rounded. Without that, the search would chase errors nobody can remove.

**Did evolution matter?** For mish, yes: random search never improved on the old formula. For the other two, only a little, and I say so.
