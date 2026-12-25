# 0070: a search engine that gives the same run twice

- **Date:** 2026-12-25
- **Phase:** DAPP Phase 6, step 1 (`docs/program/PHASE6-DESIGN.md`)
- **Claim:** C-91
- **Tests:** `tools/cjc-evolve/tests/`
- **Evidence:** `bench_results/phase6_step1/`

## Problem

Phase 6 searches for better formulas and better fuzz programs. CJC had a hand-run evolution of `matmul` kernels and a fuzz archive that measures but does not
steer. Neither can be reused, and a search whose result cannot be repeated cannot be checked.

## The change

New crate `tools/cjc-evolve`: dev-only, no dependencies, nothing about CJC in it.

- `Genome`, `Mutator`, `Evaluator`, `Selector`. An evaluator returns a score or a reject with its tier and reason. Every candidate is logged, whatever happened to it.
- Selectors: NSGA-II (trade-offs), MAP-Elites (one elite per kind of behaviour, rare kinds become parents more often), lexicase (specialists for single test cases).
- `islands`: several searches that pass their best members on.
- `Proposals`: candidates from a text file, for an LLM. The text is only parsed. A line that does not parse is a logged reject.

**Why it repeats:** candidates are made one after another from one seeded generator. Only scoring runs in parallel, and its results are put back in the order of
the candidates. Survivors are chosen after sorting by genome, so arrival does not matter.

## Alternatives

- **A crate from crates.io:** the rule is no new dependencies, and the repeatability would have to be proved for someone else's code.
- **Asynchronous evolution** (a thread takes the next parent as soon as it is free): uses the processor better, but the result depends on timing.
- **One score, such as error + 0.1 x cost:** needs an exchange rate that nobody knows. A Pareto front does not.
- **CMA-ES:** left out. No approved target has real-valued parameters.

## Checks

- **Known answers:** NSGA-II finds all 17 best trade-offs of a 16-bit problem on 5 seeds; random search with the same number of proposals finds at most 3. A second genome, a tour of ten cities on a
  circle, is solved with the same engine. MAP-Elites fills at least 20 cells more than random search on 5 seeds.
- **Same run** at 1, 2, 3, 8 and 64 threads for each selector, with islands: log and survivors are equal.
- **Dominance:** all 6,561 lists of four points on a 3 x 3 grid against the definition.
- **17 planted mistakes, all caught.** Two were not at first and got a test each: islands taking a member twice, and NSGA-II keeping the most crowded points.
- **Found by its test:** lexicase, used to choose survivors, could drop the best candidate for a case. Now the best on each case survives first.
- Full suite: 13,003 passed, 0 failed, 125 ignored (`bench_results/phase6_step1/suite.txt`).

## Limits

- A candidate runs inside the engine's process. A panic is caught; a stack overflow or an endless loop is not. Step 3 needs a child process with a time limit for programs.
- A score that includes time would break "same run". No approved target uses one.

## Learning gate

`dominates` and `first_front`, prepared with a contract and tests. You asked for the answer, so **it was not passed as a gate**. To revisit: why equal points must not
dominate each other (both would vanish, and the front could be empty), and why "nowhere worse" alone is not enough.

## Interview version

**60 seconds.** "I built a small evolutionary search engine for my compiler project. The hard requirement was that the same seed gives the same run on any number of threads. So
proposals are made one by one, only scoring is parallel, and results are put back in order. It keeps a Pareto front instead of one score, because nobody can say how much speed one digit of accuracy is
worth. I tested it on problems whose best answers are known, and against random search, because a search that does not beat random search is only a slow random search."

**Why not let free threads take new parents at once?** Then the parents depend on which thread finishes first. I give up some speed for a run that I can repeat and debug.

**What does an LLM do in it?** It writes lines in a file. They are parsed like any input and scored like any candidate. It cannot run code or mark something as passed.

**Why several selectors?** They keep different things: trade-offs, variety, or specialists. An average over test cases hides a candidate that is the best on the hard ones.
