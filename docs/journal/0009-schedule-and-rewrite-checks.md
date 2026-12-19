# 0009: The fuzzer checks CJC against itself: schedules and rewrites

- **Date:** 2026-12-19
- **Phase / step:** Phase 2 step 2 (design: `docs/program/PHASE2-DESIGN.md`, tiers B and C)
- **Claims:** C-38, C-39
- **Commit(s):** the commit that adds this file (on `fc6c6c0`, branch `claude/dapp-phase2-fuzzer`)
- **Status:** workspace suite 12,655 passed, 0 failed. One bug found, not fixed: tensor / scalar rounding (owner decision).

## The problem

Step 1 compares four executors that share their tensor kernels. A wrong kernel makes all four agree on
a wrong answer: three planted kernel faults were invisible. The last fix of step 1 (guarded hoisting)
also had two planted faults that 60,000 programs each did not show.

## What changed

- **Loops that must not be hoisted from** (`Gen::division_loop`): a division by a possible zero in a
  loop that runs zero times, or that leaves first. `if c { break; }` is a new statement.
- **Tier B, schedules** (`run::check`): plain MIR again under 7 schedules: one thread, two thread
  counts, two throttle patterns, two forced unit orders, all from `cjc-detcheck`. Only tensors of
  about 100,000 elements reach the parallel kernels, so this has its own profile, `parallel`
  (320x320, 25x64x64 and 102,400 elements), at about half a second per program.
- **Tier C, rewrites** (`src/meta.rs`): each tensor operation becomes a call to a generated helper that
  computes the same value another way, and the result must keep its bits.

  | Relation | Rewrites | Finds |
  |---|---|---|
  | `Copy` | any tensor to a fresh copy of its elements | kernels that ignore a view's strides or offset |
  | `Scalar` | element-wise operations, `matmul`, `bmm`, transpose, reshape, slice, `set` to scalar code | wrong element, wrong rounding |
  | `Row` | `matmul`, `bmm`, `softmax`, `gelu`, `relu` to one row or matrix at a time | results that depend on the batch (D-1) |

- The generator also makes `bmm` and `tensor_slice`. The slice is the only operation in reach that
  makes a view with an offset. It was added after the `view` fault was missed once.
- The shrinker tries grandchildren and drops unused helpers. Two programs had stalled it.
- `cjc-detcheck`: `with_schedule` split out of `run_under`. Same behaviour.

## Bug found

**Tensor / scalar is computed as `t * (1/s)`**, in every executor. Tier C (`Scalar`) finds it with
`--with-gaps` and no hint, within 120 programs. The design expected it only from the teachers in step 3.
It stays a known gap: fixing it changes output bits (Q6).

## Does the fuzzer work?

Same seeds for every fault (from 20,000,000): 10,000 `mixed` and 10,000 `scalar`, or 5,000 `tensor`, or
60 `parallel`. Script: `bench_results/phase2_step2/plant_mutants.py`; output: `mutants/` next to it.

| Fault | Found | By |
|---|---|---|
| none (control), all four profiles | clean | |
| `early`, `noguard`: the guarded-hoisting faults | yes | tier A |
| `unroll`, `mod`, `zero` | yes | tier A |
| `cse` | not in 20,000; 6 times in 60,000 more | tier A |
| `licm` | **missed**, 80,000 programs | |
| `stride`, `matmul`: missed in step 1 | yes | tier C |
| `view`: missed in step 1 | yes, after slices were added | tier C |
| `batch`: `matmul` sums in another order unless it has one row | yes | tier C |
| `softview`: `softmax` reads a view's raw buffer | yes | tier C |
| `sched_k`: partial sums per thread | yes | tier B |
| `sched_div`: a reciprocal, only when one thread runs | yes | tier B |
| `sched_order`: rows written in the order units start | yes | tier A, since rayon already reorders |

`licm` (an index or field write not seen as a write) needs a whole array copied in a loop that then
writes the original. The generator was not tuned for it. Its regression tests are in
`tests/mir_opt_miscompile.rs`.

## Results

- Campaign (seeds from 30,000,000; `parallel` from 31,000,000), no disagreement: 90,000 programs with
  113,181 rewrites, and 400 large programs under 2,800 schedules. Output: `campaign_*.txt`.
- Workspace suite: 12,655 passed, 0 failed, 125 ignored (347 binaries; 4 new tests).

## Limits

- Tier C runs only programs that reach a value, and only on small tensors: `Scalar` says nothing about
  `matmul` beyond 64 products per entry, where the contract is the tree and not the plain sum.
- Not rewritten: `sum`, `mean`, `var`, `std` and the axis reductions (exact or compensated, so scalar
  code is not the same contract), and the scalar form of `gelu`, `softmax` and `relu`. `Copy` covers
  their views. Wrong values there are for the teachers in step 3.
- A changed generator changes what a seed means, so step 1's seeds replay only at its commits.

## Sharp edge

"View against copy" looked covered while the only view the generator could make was a transpose. A sum
does not depend on order, so a `sum` that ignored views still gave the right answer.
