# 0015: The baseline an evolved search must beat

- **Date:** 2026-12-19
- **Phase / step:** Phase 2, step 6
- **Claims:** C-45
- **Commit(s):** the commit that adds this file (on `d2bbd75`, branch `claude/dapp-phase2-fuzzer`)
- **Status:** workspace suite 12,684 passed, 0 failed, 125 ignored (355 binaries)

The numbers and what they mean are in `docs/program/PHASE2-REPORT.md` §3. This entry says how they were made.

## What changed

- `cjc-difffuzz run` has `--first` (stop at the first disagreement), `--no-shrink`, and the profile `all`
  (the three fast profiles in turn, one large parallel program in 50).
- `fuzz/difffuzz/baseline.py` counts programs until a planted fault is found, from 20 separate starts, and
  with `--cost` measures CPU time.

No shipped crate changed.

## Why count programs, not seconds

The count depends only on the seeds. It is the same on a busy machine, on another machine, and next year.
CPU time is reported too, but from one laptop.

A search that fails within 4,000 programs counts as "over 4,000". The median stays right as long as more
than half of the searches succeed. Leaving the failures out would make the hardest faults look easy.

## Planted and real

- **Planted:** the 15 faults of step 2, `bench_results/phase2_step2/plant_mutants.py`, on `d2bbd75`.
- **Real:** today's fuzzer, built on the crates of eight commits from `ce35d09` to `87359bb`
  (`trace_fixes.py`). A program belongs to the last fix before it passes for good. If a program shows two bugs,
  only the later fix gets it.

The two agree on the main point: most bugs show up within a few hundred programs, and a few need luck.

## Limits

- The generator was built while the real bugs were being found. On new kinds of bugs it will do worse.
- The planted faults of steps 3 and 4 (teachers, gradients) are not in this baseline: they need Python, Julia or
  R for each batch.
- CPU times are single runs, and the build has no LTO.
- `licm` was not found in 80,000 programs here or 80,000 in step 2. Step 1 saw it once in 300,000.
