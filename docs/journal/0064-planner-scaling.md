# 0064: the optimizer's planner no longer grows with the fourth power of the program

- **Date:** 2026-12-24
- **Phase:** found while measuring DAPP Phase 5 step 4; older than Phase 5
- **Claim:** C-85
- **Tests:** `tests/planner_scaling.rs`

## Problem

`cjcl run --mir-opt` chooses the optimizer passes with a thermal-aware planner. Planning 80 small functions took 4.5 s, and
each doubling 15 to 24 times as long. A file with 300 did not finish in 60 s. In the chess demo, with 32 functions, it was half of
the run time.

Three causes multiplied:

1. The cost model asks for the heat of one function at a time, and each question predicted the heat of the whole program.
2. One prediction built the history of the simulated system, one state per 16 events, and only the last state was read.
3. Each state held an entry for every *pair* of functions, because the model connects them all.

## The change

- `cjc_nss::final_pressures` computes the last pressures directly. The sums and the formulas are one piece of code that the
  full history uses too, so the two cannot drift apart.
- `cjc_cana::pressure::PredictOnce` keeps the prediction for one program. A question about another program goes through.
- `rank_thermal_aware` puts them together; the executor and the test both call it.
- The legality gate built a set of all function names for each question about one function. It now looks through them. The
  ranker collects the fusion candidates once.

**Behaviour that changes:** none. The plans are the same.

## Measured

Planning alone, release, Windows 11, medians of 5, the lower of two runs:

| Functions | Before | After |
|---|---|---|
| 10 | 0.37 ms | 0.05 ms |
| 20 | 4.5 ms | 0.09 ms |
| 40 | 59 ms | 0.25 ms |
| 60 | 211 ms | not measured |
| 300 | not finished | 1.9 ms |
| 2,400 | not tried | 36 ms |

`cjcl run --mir-opt`, 31 interleaved rounds, old against itself 0.98 to 1.00:

| Program | Old | New | new/old |
|---|---|---|---|
| chess demo | 66 ms | 31 ms | 0.47 |
| 40 small functions | 94 ms | 23 ms | 0.24 |
| MLP benchmark, small | 51 ms | 49 ms | 0.98 |
| gradient demo | 17 ms | 17 ms | 0.98 |
| 300 small functions | over 60 s | 0.06 s | |

## Verification

- Old and new planner, 1,720 comparisons, byte-identical: the ranking with all its numbers, the pass plan, and the three
  pressure maps. The programs are every `.cjcl` file in the repo that parses, 1,500 generated ones and four synthetic ones. Files
  with more than 32 functions were compared in groups of 32, because the old planner is too slow for more.
- 600 random traces: the direct computation gives the bits and the errors of the full history.
- One test counts predictions: 1 for 30 functions, where it was one per function. Another plans 1,000 functions.
- Seven planted mistakes, among them no cache, a cache that ignores the program, and no check for gaps in the trace: each is
  caught by a test.
- Full suite: 12,954 passed, 0 failed, 125 ignored.

## Limits

- The gate still looks through all names for each question, so the work is quadratic with a small constant. At 2,400 functions
  it does not dominate.
- The model's predictions are as they were: only functions in the last 16 events get a pressure, and synthetic traces carry
  no heat, so for these plans the thermal model changes nothing. That is a question about the model, not about its speed.

## Interview version

**60 seconds.** "My compiler's optimizer took a minute to plan a file with 300 small functions. The planner asked a simulator about
one function at a time, the simulator recomputed the whole program for each question, and it kept the full history with an
entry for every pair of functions, to read one number at the end. Each part looked harmless alone; together they grew with
about the fourth power. I computed the last state directly, kept the answer per program, and showed that old and new plans are
byte-identical on 1,720 comparisons."

**Why was it not noticed?** Most programs in the repo have a few functions, where it costs under a millisecond.

**How do you test for speed without a flaky timer?** Count the work. The test counts how often the predictor runs, which does
not depend on the machine.

**How do you know the shortcut is right?** Both routes share the arithmetic, and a test compares them by bits on random traces,
including the ones that end in an error.
