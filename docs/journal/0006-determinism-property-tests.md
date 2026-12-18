# 0006: Determinism property tests, a forced-schedule hook and a check Scholium can call

- **Date:** 2026-12-17
- **Phase / step:** Phase 1 step 6 (design and audit: `docs/program/PHASE1-STEP6-DESIGN.md`)
- **Findings addressed:** H-8 (now property-tested); claims C-33, C-34 (`docs/CLAIMS.md`)
- **Owner decision (2026-12-17):** "Approve recommended" (Q1–Q4 as in the design: hook always
  compiled; fixed proptest seed; standalone `cjc-detcheck`; Claude writes the executor)
- **Commit(s):** uncommitted (on `09fbe11`, branch `claude/dapp-phase1-determinism`)
- **Status:** Workspace `cargo test --workspace --release --no-fail-fast` 2026-12-18: 12,625 passed, 0 failed, 125 ignored (340 test binaries; step 5 baseline 12,619 + 6 new: 1 schedule unit test, 5 `determinism_props`). Mutations 6/6 caught.

## The problem

The program asks for "bitwise identity across thread counts, injected throttling schedules,
repeated runs and random worker assignments", as checks Scholium can call. Step 3 already
varied thread count and five fixed throttle patterns, but:

- each kernel was tested on **one fixed input**, so odd shapes (a ragged last unit, a size just
  over a parallel threshold) were never searched;
- **no test could choose which worker runs which unit, or in what order units finish.** The
  doc comment of `for_each_unit` says units "may run in any order"; rayon decided, and nothing
  forced a bad order;
- Scholium's own `determinism` check reruns an op in one process and never varies threads or
  schedules, and CJC had no entry point it could run.

## Alternatives rejected

- *A small custom rayon pool to stand in for "random assignment"*: changes the thread count,
  not the order; rayon's work stealing would still choose.
- *The hook behind a cargo feature*: zero cost in shipped builds, but two configurations of
  `cjc-runtime`, unlike step 3's always-compiled throttle hook. Owner chose the step 3 shape.
- *A `cjcl determinism` subcommand*: puts a test harness in the shipped CLI.
- *Changing Scholium to call it*: Scholium is read-only here; wiring it into `scholium sweep`
  is a Scholium PR for Adam.

## What changed

- `crates/cjc-runtime/src/schedule.rs`: `ForcedSchedule { workers, seed, max_delay_us }` and
  `force_schedule(Option<_>)` (thread-local, `#[doc(hidden)]`). When set, `for_each_unit` and
  `reduce_units` skip rayon: units are shuffled (Fisher–Yates on a local SplitMix64), dealt to
  `workers` scoped threads, and each waits a seeded busy-wait before running. Results still land
  at unit index `u` and combine on the fixed tree. New unit test: the hook really reorders units
  (one worker, non-identity order) and really spreads them (4 distinct threads).
- `tools/cjc-detcheck` (new, `publish = false`, a dev-dependency of the root package only;
  `cargo tree -i cjc-detcheck` shows no shipped crate depends on it):
  - library: 13 kernels (matmul banded and serial, bmm, SIMD add, `reduce_units` with float `+`,
    with a non-associative string combine and with binned-accumulator merges, Philox uniform and
    normal fills by unit, quantum kernels, and three `.cjcl` programs run in eval, MIR and
    `--mir-opt`), `Case` (kernel, data seed, three size knobs mapped into each kernel's range),
    `Schedule` (thermal policy or forced), `run_under`, `check_case`;
  - binary: `cjc-detcheck [--seed N] [--cases N] [--kernel K] [--property P] [--json]`, one JSON
    object per property in Scholium's `CheckResult` shape, exit 0 / 1 / 2 like Scholium's CLI.
- `tests/prop_tests/determinism_props.rs`: P1 thread count, P2 throttle, P3 worker assignment,
  P4 repeated runs, plus `every_kernel_runs`. Fixed seed (`RngSeed::Fixed(0x6_5eed)`);
  `CJC_PROPTEST_RANDOM=1` explores; 64 cases per property in release, 12 in debug.
- Root `Cargo.toml`: workspace member `tools/cjc-detcheck`; dev-dependency on it.

Some checks are stronger than "same bits as the reference": the string combine must equal the
serial fixed tree's shape; merged binned accumulators must equal the serial `binned_sum_f64`; a
Philox fill done unit by unit must equal the one-call stream.

## Verification

- `determinism_props`: 5 passed (release, 3.5 s). `cjc-detcheck` default run (8 cases × 13
  kernels × 4 properties, 1,872 runs): all pass, 14 s, stdout is exactly four JSON lines,
  digest `0x2f575f278c6477b3`.
- Mutation checks (`bench_results/phase1_step6/mutations.py`; logs `mutations_run1.txt`,
  `mutations_run2.txt`), each must fail a property:

| Mutation | Where | Proptest fails | `cjc-detcheck` fails |
|---|---|---|---|
| M1 `reduce_units` collects in completion order | rayon branch | P1, P2 | thread_count, throttle (`reduce_float`) |
| M2 left fold when `max_concurrency() > 1` | `reduce_units` | P1, P2 | thread_count, throttle (`reduce_float`) |
| M3 `for_each_unit` numbers units in start order | rayon branch | P1, P2 | thread_count, throttle (`matmul_banded`) |
| M4 matmul band offset from start order | kernel body | P1–P4 | all four (`matmul_banded`) |
| M5 binned merge rounds early | accumulator | P1–P4 | all four (`reduce_binned`) |
| M6 Philox fill ignores `start` | `cjc-repro` | P1–P4 | all four (`philox_uniform`) |

  Run 1 had two harness faults, fixed in run 2: M2 did not apply (CRLF file, `\n` anchor) and
  was silently skipped; M3 and M4 used out-of-range unit indices and crashed the process with an
  out-of-bounds SIMD read (0xC0000005) instead of failing an assertion. Run 2 keeps the wrong
  index in range and the same length. Every mutated file was restored (byte compare, and
  `git diff` clean for the committed ones).
- **What the pattern shows:** P3 catches bugs in kernel bodies (M4) and P1/P2 catch bugs in the
  rayon branch (M1–M3), because the forced schedule replaces that branch. Neither alone covers
  both; together they do.
- No existing test or golden value was changed.

## Measurements

Not measured. The only production change is one thread-local `Cell` read at the start of each
`for_each_unit` / `reduce_units` call; the parallel calls it guards take tens of microseconds
or more (SIMD add ≥ 100,001 elements, matmul ≥ 2^24 multiply-adds). No speed claim is made.

## Trade-off

The hook is test machinery compiled into the runtime, as step 3's throttle hook is. The forced
path is a second executor: it proves kernels do not care about order, worker or timing, but it
cannot prove anything about rayon's own branch, which is why P1/P2 stay.

## Open

- Quantum kernels run their own threads (`schedule::max_concurrency`), so the hook does not reach
  them; they are covered by P1/P2 only.
- `tensor_simd` kernel bodies trust their unit index: a wrong index reads out of bounds rather
  than panicking (seen in mutation run 1). Nothing produces a wrong index today.
- Scholium wiring (`scholium sweep` calling `cjc-detcheck`) is a Scholium PR, not done.

## Interview version

**60 seconds:** CJC promises the same bits whatever the machine does: thread count, thermal
throttling, which worker runs which piece. Step 3 split every parallel kernel into units fixed by
the problem's shape and combined them on a fixed tree. This step tries hard to break that. A test
hook takes scheduling away from rayon: it shuffles the units, deals them to up to 16 threads and
delays each one at random. Property tests generate random shapes and data and require the output
bits to equal a one-thread reference. To show the tests have teeth, six planted bugs, such as
combining in completion order or computing a band's offset from start order, are each caught.
The same checks ship as a small binary that prints JSON in our verification tool's format.

**Q: Why not just run with 1 to 16 threads?** Rayon's work stealing still picks the order, and
on a quiet machine it usually picks the same one, so an order bug can hide. The hook makes the
order adversarial and reproducible from a seed.

**Q: Your forced schedule bypasses rayon. Doesn't that test the wrong code?** It tests the
kernels' half of the contract (a unit's work may not depend on when or where it runs). Rayon's
half is tested by the thread-count and throttle properties. The mutations show the split: bugs
in rayon's branch fail P1/P2 only, bugs in a kernel body fail P3 as well.

**Q: Why a fixed proptest seed? Isn't randomness the point?** CI must be reproducible like the
rest of CJC: a red build must be red again on rerun. Exploration with fresh seeds is one
environment variable away, and anything it finds is committed as a regression case.
