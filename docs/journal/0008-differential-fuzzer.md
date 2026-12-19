# 0008: A differential fuzzer for the executors, and the bugs it found

- **Date:** 2026-12-18
- **Phase / step:** Phase 2 step 1 (design: `docs/program/PHASE2-DESIGN.md`)
- **Findings addressed:** H-15 (M3 for dead-code elimination, M5 confirmed), the ten divergent
  tensor operations in the design's §1; claims C-36, C-37
- **Owner decision (2026-12-18):** "Approve recommended" (Q1–Q6 of the design)
- **Commit(s):** `cc85285` (B1, B2), `0ac30d0` (B3 to B5), and the commit that adds this file
  (branch `claude/dapp-phase2-fuzzer`)
- **Status:** workspace suite 12,646 passed, 0 failed; five bugs fixed, B6 open. `same_outcome`
  awaits Adam.

## The problem

The existing program fuzzers draw scalar programs from bytes and cannot build a well-shaped tensor
expression. So nothing compared the executors on tensor programs, and five binary operations and
five methods worked in only one of them.

## What changed

- `fuzz/difffuzz` (crate `cjc-difffuzz`, not published, no new dependencies): typed programs,
  generator, shrinker, `run` / `show` / `probe`. See its README.
- Each program runs in `cjc-eval`, MIR, `--mir-opt` and `--mir-mono`, and results compare by bits.
- `run::same_outcome` is a **stand-in**: Adam writes the comparison rule (Q5). Four unit tests
  state what it must do.

## Bugs found

| # | Bug | Effect | State |
|---|---|---|---|
| B1 | `cjc-eval` rejected Tensor `+ -` Int and Int `+ - /` Tensor | error in one executor | fixed |
| B2 | MIR lacked `sum_axis`, `mul`, `neg`, `scalar_mul`, `set` on tensors | error in one executor | fixed |
| B3 | DCE deleted a top-level `let` read only by functions: `let k = 3; fn f() -> i64 { k }` | "undefined variable" under `--mir-opt` | fixed |
| B4 | DCE inlined a constant `if` without its scope, so a `let` inside overwrote an outer variable | **silent wrong result** under `--mir-opt` | fixed |
| B5 | A constant `if` in last position lost its value: `fn f() -> i64 { if true { 3 } else { 4 } }` | **silent wrong result** (`void`) under `--mir-opt` | fixed |
| B6 | DCE deletes an unused operation that would fail; LICM hoists one out of a loop that runs zero times | an error disappears, or a **correct program fails**, under `--mir-opt` | **open, owner decision** |

B4 is Phase 1's M3, which step 4 recorded as "not reproduced". It does reproduce: the condition
has to be the literal `true` or `false` when DCE runs.

B1 to B5 were found by generated programs, except that B5 was first seen while probing by hand, and
the LICM half of B6 was found by hand while measuring the DCE half. B3 to B5 have regression tests in
`tests/mir_opt_miscompile.rs`, B1 and B2 in `tests/tensor_op_parity.rs`.

**B6 in detail.** `is_pure_expr` counts arithmetic as removable and movable, but `1 / z`, a shape
mismatch and `"a" - 1` can all fail. Parameter annotations are not enforced at run time
(`fn f(n: i64)` accepts a string), so the optimizer cannot use them to prove an operation safe. Until
it is decided, B6 is the one entry in the fuzzer's known-gap list (`--with-gaps` includes it).

## Does the fuzzer work? (D6)

Each mutant was planted in a scratch copy. Three profiles, 20,000 programs each. Round 1 used seeds
0 to 19,999 and round 2 fresh seeds 1,000,000 to 1,019,999, after the changes below.

| Mutant | Where | Round 1 | Round 2 |
|---|---|---|---|
| none (control) | | clean | clean |
| `unroll`: loop copies share one scope (H-15 M3) | optimizer | found | found |
| `cse`: merge across a reassignment (H-15 M1) | optimizer | **missed** | found (3 programs) |
| `licm`: an index or field write is not a write (H-15 M2) | optimizer | **missed** | **missed** (1 in 300,000 later) |
| `mod`: Int `%` is Euclidean in MIR | one executor | found | found |
| `zero`: `s - t` computed as `-(t - s)` in eval; differs only in the sign of zero | one executor | found | found |
| `stride`: reversed broadcast strides | shared kernel | missed | missed |
| `view`: `sum` ignores the view | shared kernel | missed | missed |
| `matmul`: swapped index | shared kernel | missed | missed |

The last three rows are misses by design of tier A: both executors call the same runtime kernel, so
they are wrong together. Step 2 (metamorphic checks) and step 3 (teachers) must find them.

**Blind spots in the harness itself.** Fixed before round 1:

- A top-level program evaluates to `Void`, so 40% of programs compared nothing. They now return their
  results through `main`. This change exposed B3 and B4.
- Every `let` was printed `let mut`, which CSE skips.
- Counted loops were all `for`, which LICM and unrolling never enter. Half are now `while`.

Found because round 1 missed `cse` and `licm`, and fixed before round 2:

- `--mir-opt` runs only the passes CANA picks, so a skipped pass was never tested. `--mir-mono`, which
  runs the full default sequence, is now a fourth executor.
- Outputs sat in one array literal, where CSE never rewrites a variable. Each now has its own `let`.
- Assignments now often target a variable that was just read. This is general, but it was added knowing
  which mutants had been missed, so round 2 is weaker evidence for `cse` than a first-time find.

`licm` was still missed in round 2. The generator was not tuned again; instead 300,000 more programs
(seeds from 2,000,000) measured how rare the trigger is: found once, at seed 2,279,382. Its original
form, a field write, cannot be generated at all, because there are no structs yet.

## Results

- Final campaign on the code as it stands: 60,000 programs (seeds from 1,000,000), no disagreement;
  84% ran to a value. With the known gap included (60,000 more, seeds from 3,000,000), every
  disagreement is B6. Output: `bench_results/phase2_step1/final_*.txt`.
- Before the fixes, with top-level results visible, 10,000 `mixed` programs hit B3 999 times and B4
  twice (`before_fixes_mixed.txt`). `known_gaps_tensor_5000.txt` shows all ten operations of B1 and B2
  found without being told where to look.
- Workspace `cargo test --workspace --release --no-fail-fast`: **12,646 passed, 0 failed, 125
  ignored** (346 binaries): Phase 1's 12,625 and 21 new tests. Built with LTO off and 16 codegen units,
  unlike Phase 1: with full LTO the build had finished about 30 binaries after 25 minutes.
- The first suite run caught a mistake in the B3 fix: it kept every top-level `let`, and two tests in
  `tests/milestone_2_4/optimizer` rightly failed. The fix now keeps only globals that a function reads.
  No existing test was changed.
- The mutant rounds ran before that correction; the mutated lines are not in the corrected code.

## Deviations from the design

- The shrinker does not shrink tensor shapes.
- Known gaps live in `gen.rs`, not in a separate file, because there is one.
- The `loop` subcommand is not built; `run --count` covers it.
- Programs depend only on the seed, profile and `--with-gaps`. Changing the generator changes what a
  seed means, so saved failures are kept as programs, not seeds.

## Sharp edge

A clean run means little on its own. In round 1, 60,000 programs agreed for each of two planted
optimizer bugs.
