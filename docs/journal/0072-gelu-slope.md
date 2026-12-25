# 0072: GELU's slope, a target without a known answer

- **Date:** 2026-12-25
- **Phase:** DAPP Phase 6, between steps 2 and 3 (`docs/program/PHASE6-DESIGN.md`)
- **Claims:** C-94; C-92 has a new limit
- **Tests:** `tools/cjc-formula/tests/formula.rs`
- **Evidence:** `bench_results/phase6_slope/`

## Problem

The search of journal 0071 was tuned on three functions whose good formula was known. GELU's slope (`crates/cjc-ad/src/rules.rs`) was the fair test, and it is broken in three ways:

- for x below about -7 it cancels, and all digits are lost;
- for |x| above about 1e154 it is NaN, because `x * x` overflows and is multiplied by 0;
- for x from 1 to 6 it is a few ulp off, because `1 - tanh²` cancels.

Before searching I wrote down an answer of my own: 1.40 lost bits at cost 43. The searches never see it. CJC itself is **not changed**.

## The engine of step 2 failed

With only its size limit raised, it found nothing accurate on 8 of 8 seeds; the best formula lost 45.85 bits. What it took, tried on seeds 0 to 3:

| change | effect on the slope |
|---|---|
| the size limit counts a repeated part once | needed, but not enough: 42.65 bits |
| a repeated part is **one** place to rewrite, not five | 2.10 bits |
| `tanh a = (1 - e^-2a) / (1 + e^-2a)`, the mirror image of an identity already there | 1.95 bits |
| up to 5 rewrites in one proposal, not 3; lexicase in stage two as well | 1.25 to 1.95 bits |
| the branches for x < 0 and x >= 0 are **searched apart** and paired afterwards | 3 of 4 seeds at 1.2 or better |
| a quarter of stage one are long walks from today's formula | 4 of 4 seeds, and `mish` finds its fast form |

None of them names the target. Random search gets the same rules, the same split by sign and the same number of proposals.

## Results

Eight seeds not used while tuning. Cost of the cheapest formula with at most 1.2 lost bits everywhere:

| target | today | evolved | random |
|---|---|---|---|
| GELU's slope | 37, but NaN | 46 to 51 | none; at best 39 bits lost |
| GELU | 28, but 45 bits lost | 29 to 29.5 | 30 |
| SiLU's slope | 30, but 12 bits lost | 29.5 to 31 | 30.5 to 31 |
| `mish` | 61 | 30 to 35 | 46.5 to 50.5 |

Evolution is cheaper on 31 of 32 seeds and equal on one (SiLU's slope, seed 27).

**Held-out points** (1,024 per region, seeded by the hash of the finalists): the cheapest slope formula, cost 46, went from 1.05 to 1.35 bits and is out. The pick is the next one, cost 52.5: 1.15 bits, against
64 today and 1.45 for mine. The other two hold as well (1.20). For x >= 0 it is, with `e = exp(-2k)`, `Q = 0.134145` and `c = sqrt(2/pi)`:

    t = 2 e x c / (1 + e)²
    slope = t + t * (x Q) * x + 1 / (1 + e)

The order `t * (x Q) * x` matters: `t` is 0 for a large x, so nothing overflows.

**Tried in a scratch clone** (`adopt.patch`, with the three formulas of journal 0071; not applied here). The Rust code gives the bits of the formula at all 10,240 held-out points.
Scholium: the stability check of GELU's slope, which failed before, passes; 141 of 141 gradient checks at four seeds; 408 of 409 tensor checks (the known empty argmax); its four known-bad specs were caught before and after.
In `cjc-ad` and `cjc-runtime`, 996 tests pass and `shared_rules_keep_the_old_bits` fails, as it must.

**Speed:** 0.89 of today's time (41 interleaved rounds, medians; A/A 1.00; single rounds are noisy, `speed.txt`), although its counted cost is higher: `tanh` counts as much as `exp`, but takes longer.

## What went wrong on the way

- **My first explanation was wrong.** I blamed the size limit for the last 2 bits and gave each branch its own. Nothing changed. Walking the repair by hand showed the cause: its first step makes the formula worse before the second makes it better.
- **Random search beat evolution on `mish`** in the first full experiment. Hence the long walks; the experiment was then repeated on new seeds.
- **The first run of the planted mistakes was worthless.** The copy did not build, and "does not build" counted as caught. The script now needs the unchanged copy to pass first.

## Limits

- The engine is now tuned on four targets. A fifth would again be the fair test.
- The pick was chosen among four finalists with the help of the held-out points, so its 1.15 bits are slightly optimistic.
- The branch for x < 0 is long. A person might prefer a formula that is easier to read.
- The slope at plus and minus infinity is NaN, as today.
- Adopting changes the bits of GELU's value and slope, and is a separate decision.
- Full suite: 13,019 passed, 0 failed, 125 ignored (`suite.txt`).

## Checks

45 planted mistakes, 44 caught (`planted_mistakes.txt`). Seven of them only after I added checks. The last one keeps the long walks going in stage two: a tuning choice, not an error.

## Interview version

**60 seconds.** "My formula search had only been tested on functions where I knew the answer. So I gave it one where I didn't: the derivative of GELU, which in my compiler loses all its digits for negative inputs and is NaN for huge ones.
It failed, on eight out of eight seeds. The most useful fix was structural: a formula with one branch for negative and one for positive x is really two problems, so I search them separately and pair the results. Now it works on eight out of eight
fresh seeds, random search on none, and the winner is a bit more accurate than what I had written by hand."

**Why did it fail at first?** The repair takes several steps, and the first ones make the formula worse. A search that keeps only what is better right now throws them away.

**How do you know you didn't fool yourself by tuning?** I tuned on four seeds and measured on eight others. When I changed the engine after seeing those, I took eight new ones. The final formulas are judged on inputs generated from their own hash.

**Is it faster?** Slightly, about 10%. I was after accuracy; the operation count even predicted it would be slower, because it treats `tanh` and `exp` as equally dear.
