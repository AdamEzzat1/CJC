# 0008: A differential fuzzer for the executors, and the bugs it found

- **Date:** 2026-12-18
- **Phase / step:** Phase 2 step 1 (design: `docs/program/PHASE2-DESIGN.md`)
- **Findings addressed:** H-15 (M3 for dead-code elimination, M5 confirmed), the ten divergent
  tensor operations in the design's §1; claims C-36, C-37
- **Owner decision (2026-12-18):** "Approve recommended" (Q1–Q6 of the design)
- **Commit(s):** `cc85285` (B1, B2), `0ac30d0` (B3 to B5), `a586df4` (the fuzzer), `fc6c6c0` (B6)
  (branch `claude/dapp-phase2-fuzzer`)
- **Status:** workspace suite 12,651 passed, 0 failed; B1 to B5 fixed, B6 fixed for division by zero. `same_outcome`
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
  state what it must do. Written in journal 0045, by Claude at Adam's request.

## Bugs found

| # | Bug | Effect | State |
|---|---|---|---|
| B1 | `cjc-eval` rejected Tensor `+ -` Int and Int `+ - /` Tensor | error in one executor | fixed |
| B2 | MIR lacked `sum_axis`, `mul`, `neg`, `scalar_mul`, `set` on tensors | error in one executor | fixed |
| B3 | DCE deleted a top-level `let` read only by functions: `let k = 3; fn f() -> i64 { k }` | "undefined variable" under `--mir-opt` | fixed |
| B4 | DCE inlined a constant `if` without its scope, so a `let` inside overwrote an outer variable | **silent wrong result** under `--mir-opt` | fixed |
| B5 | A constant `if` in last position lost its value: `fn f() -> i64 { if true { 3 } else { 4 } }` | **silent wrong result** (`void`) under `--mir-opt` | fixed |
| B6 | DCE deletes an unused operation that would fail; LICM hoists one out of a loop that runs zero times | an error disappears, or a **correct program fails**, under `--mir-opt` | fixed for division by zero; the rest accepted (below) |

B4 is Phase 1's M3, which step 4 recorded as "not reproduced". It does reproduce: the condition
has to be the literal `true` or `false` when DCE runs.

B1 to B5 were found by generated programs, except that B5 was first seen while probing by hand, and
the LICM half of B6 was found by hand while measuring the DCE half. B3 to B5 have regression tests in
`tests/mir_opt_miscompile.rs`, B1 and B2 in `tests/tensor_op_parity.rs`.

**B6 in detail.** `is_pure_expr` counts arithmetic as removable and movable, but `1 / z`, a shape
mismatch and `"a" - 1` can all fail. Parameter annotations are not enforced at run time
(`fn f(n: i64)` accepts a string), so the optimizer cannot use them to prove an operation safe. Until
it was decided (see "B6: the narrow rule"), B6 was the one entry in the fuzzer's known-gap list (`--with-gaps` included it).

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

## B6: the narrow rule (2026-12-19)

**Owner decision:** "Narrow rule". The optimizer may not delete or hoist a `/` or `%` that could be an
integer division by zero. It may still lose or move a type or shape error.

- *Rejected, strict rule (protect everything that can fail):* exact, but MIR has no types, so almost
  any arithmetic on a variable can fail and hoisting would nearly stop.
- `is_removable_expr` in `crates/cjc-mir/src/optimize.rs` now guards DCE and LICM. A division is safe if
  its divisor is a nonzero integer literal, or if either operand contains a float literal. CSE is
  unchanged: it only reuses a value that was already computed.
- **Cost:** `x / y` on float variables is no longer hoisted or removed either, since MIR cannot tell it
  from an integer division. Measured below.
- **Measured cost before guarded hoisting, below** (2026-12-19; `a586df4` against this change; 9 interleaved rounds of 7 runs; release
  build with LTO; i7-11390H, not idle; `--mir-mono` / `--mir-opt`; outputs identical):

  | `while` loop whose body has | new / old time |
  |---|---|
  | `let q = x / y` and one addition | 1.27 / 1.29 |
  | the same division and about ten other operations | 1.08 / 1.09 |
  | an unused `x / y` | 1.25 / 1.27 |
  | a 4,096-element tensor divided by a variable | 5.0 / 4.9 |
  | controls: `x / 7.0`, `x * y` | 0.98 to 1.02 |

  That is about 47 ns per pass for a float division. Only 3 of the 500 functions in the repository's 177
  `.cjcl` files (176 parse) optimize differently, and in each the division runs once, outside any loop.
  Two were timed: no clear change, but at 0.5 to 2 ms they are too short to resolve a small one. The
  third was not timed.
  Evidence: `bench_results/phase2_step1/narrow_rule/speed/`.
- Tests: three in `tests/mir_opt_miscompile.rs` (two more with guarded hoisting). The fuzzer's known gap now covers only shape errors, so
  division by zero is part of every run.

- 180,000 programs (seeds from 4,000,000, and from 5,000,000 with `--with-gaps`), no disagreement:
  `bench_results/phase2_step1/narrow_rule/`. The remaining gap is real but was not hit there; a probe
  shows it (`let u = a + b` with shapes `[2]` and `[3]`).
- Workspace suite: 12,649 passed, 0 failed, 125 ignored (346 binaries).

### Guarded hoisting (owner: "Reduce the cost first", 2026-12-19)

LICM now turns `while c { let q = x / y; .. }` into `if c { let q = x / y; while c { .. } }`. A loop that
runs zero times still never divides, and no types are needed.

- **Only when exact:** `c` is pure, because it is evaluated once more, and every statement before the
  `let` is a `let` or variable assignment with a pure right-hand side. A `break`, `return`, `print`
  or any call first (even `sqrt`) keeps the division in the loop, at the cost measured above.
- *Rejected:* trusting declared types such as `x: f64`. They are not enforced at run time.
- **Cost now,** against `a586df4`: float cases 0.96 to 1.03, controls 0.91 to 1.03 (9 rounds, noisier
  than before), tensor case 0.98 to 1.02 (31 rounds; one 9-round run gave 1.17). No slowdown left that
  this benchmark can see.
- DCE is unchanged: an unused division that may fail stays, once per loop if it was hoisted.
- In a nested loop the division moves out of the inner loop only.
- Suite: 12,651 passed, 0 failed, 125 ignored. Fuzzer: 180,000 new programs (seeds from 6,000,000 and
  7,000,000), no disagreement.
- **The fuzzer does not test this change well.** Two planted faults (no guard; ignoring the statements
  before the division) are caught by the unit tests, but by neither 60,000-program fuzz run. The
  generator rarely puts a loop-invariant division by a possible zero in a loop. To fix in step 2.
- Evidence: `bench_results/phase2_step1/narrow_rule/guarded/`.

## Deviations from the design

- The shrinker does not shrink tensor shapes.
- Known gaps live in `gen.rs`, not in a separate file, because there is one.
- The `loop` subcommand is not built; `run --count` covers it.
- Programs depend only on the seed, profile and `--with-gaps`. Changing the generator changes what a
  seed means, so saved failures are kept as programs, not seeds.

## Sharp edge

A clean run means little on its own. In round 1, 60,000 programs agreed for each of two planted
optimizer bugs.
