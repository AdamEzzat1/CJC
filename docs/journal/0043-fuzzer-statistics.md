# 0043: the fuzzer generates statistics functions

- **Date:** 2026-12-20
- **Phase / step:** Phase 2, limit found in journal 0041
- **Claims:** C-60
- **Owner decision (2026-12-20):** "Commit, then fuzzer"
- **Commit(s):** the commit that adds this file (on `9faf4ed`, branch `claude/dapp-phase2-fuzzer`)
- **Status:** done; no fault found in 60,000 programs. Only the fuzzer changed, so its own tests were run and not the full suite

## The problem

The program fuzzer generated no statistics functions. A clean run said nothing about them, although journals 0034 to 0040 and 0042 all changed them.

## The change

In `fuzz/difffuzz/`:

- `src/stats.rs` lists 83 functions with their arguments: distributions, quantiles, summaries, ranks, tests and regressions. A new function
  needs one line.
- The profile `stats` puts them into programs with loops, branches, helpers and computed arrays. In some programs arguments are out of range,
  so errors are compared too.
- A new rewrite, `Reorder`, gives 11 functions that sort or rank the same data in another order. Not one bit may change. Both executors share
  the statistics code, so comparing them cannot find a wrong formula. This check does not depend on them.

The profile is separate, and `--profile all` leaves it out. So every old seed still gives the same program, and the recorded baselines stay valid:
1,200 programs, an archive of 3,000 and 9,929 teacher cases are identical to those of the old fuzzer.

## Results

| Check | Amount | Result |
|---|---|---|
| Programs, seeds 950000000 to 950059999 | 60,000, of which 51,946 ran to a value | no disagreement |
| `Reorder` | 30,458 programs | no disagreement |

Lines reached by 2,000 programs of each profile:

| File in `cjc-runtime` | Before | Now |
|---|---|---|
| `hypothesis.rs` | 0% | 97% |
| `distributions.rs` | 0% | 65% |
| `stats.rs` | 0% | 66% |
| the whole crate | 9% | 21% |

A line that is reached is not a line that is right: see the last fault below. Most of what is not reached in these files draws random samples.

## Does it find faults?

Six faults were planted in a scratch copy, one at a time, with 3,000 programs each:

| Fault | Found by | First at seed |
|---|---|---|
| MIR does not know `bartlett_test` | executors | 16 |
| MIR swaps the arguments of `f_test` from the second call on | executors | 102 |
| sorting leaves out the last of 8 values | `Reorder` | 201 |
| `mode` counts without sorting | `Reorder` | 87 |
| `kendall_cor` skips the pair of the first and the last value | `Reorder` | 253 |
| `quantile` uses the formula of another type | not found | - |

- The last one is wrong in the same way in both executors and for every order. Only another implementation shows it: `oracles/` has the judges
  for that.
- `Reorder` first reversed the data, and missed the `kendall_cor` fault, because a reversed list has the same first and last pair. It now uses an
  order that separates them.

## Limits

- The teachers (NumPy, Julia, R) do not get these functions. SciPy, R and mpmath check them in separate scripts, with their own data.
- A test result is read through one field. No program keeps the whole result in a variable.
- Not covered: random samples, `cor_ci`, `histogram`, the stationarity tests and the grouped statistics of data frames.
- Degrees of freedom are literals up to 1e6, because a huge one takes seconds.

Evidence: `bench_results/phase2_fuzz_stats/`.
