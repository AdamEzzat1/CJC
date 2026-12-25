# 0059: performance measured again, and the gap list refreshed

- **Date:** 2026-12-23
- **Phase:** DAPP Phase 5, step 1 (`docs/program/PHASE5-DESIGN.md`)
- **Claims:** C-77, C-78; updates C-21, C-22, C-23
- **Code changed:** benchmarks only. No crate changed, so no result changed.

## Problem

Phase 0's ratios against Rust and Julia were taken before Phases 1 to 4 and had a noise floor of 52%. The harness
counted allocations but not bytes, so it could not see a copy, and it did not fix the thread count.

## The change

`bench/baseline` now fixes the threads on both sides, counts bytes and peak live bytes, saves each finished row (the
first run was lost to an app restart), and has five new cases: array writes, tensor writes, an element-wise chain,
recursive calls and the tape. `bench/asm-gap` gained today's `dot` kernel and the chain.

## Measurements

CJC time / teacher time, 1 thread, 7 interleaved rounds, noise floor 17.9%, commit `dc7ef1c`.
Raw data: `bench_results/baseline/2026-12-23_datawolf/`. Phase 0's column is from another day and a noisier machine.

| Case | n | vs Rust | Phase 0 | vs Julia | Phase 0 |
|---|---|---|---|---|---|
| `sum` | 1e6 | 3.25 | 5.46 | 13.4 | 31.8 |
| `dot` | 1e6 | 7.32 | 9.59 | 11.6 | 13.9 |
| `matmul` | 32 | 0.06 | 2.25 | 0.28 | 8.08 |
| `matmul` | 128 | 0.10 | 0.31 | 1.05 (noise) | 3.88 |
| `matmul` | 256 | 0.07 | 0.44 | 1.49 | 7.72 |
| `matmul` | 512 | not run | not run | 1.59; 1.11 at 4 threads (noise) | not run |
| `exp` | 1e6 | 1.42 | 1.83 (noise) | 1.48 | 1.50 (noise) |
| scalar loop, MIR | 1e5 | 317 | 268 | 301 | 266 |
| scalar loop, eval | 1e5 | 638 | 511 | not run | not run |
| `fib`, MIR | 18 | 537 | new | 208 | new |
| `fib`, eval | 18 | 4,081 | new | not run | new |
| `a[i] = v`, MIR | 4,000 | 36,078 | new | 3,247 | new |
| `t = t.set(..)`, MIR | 4,000 | 2,310 | new | not run | new |
| `a*b + c - d` | 1e6 | 2.88 | new | 2.86 | new |

Bytes allocated by one call. These are exact counts:

| Case | n = 1,000 | 2,000 | 4,000 | Meaning |
|---|---|---|---|---|
| `a[i] = v`, n writes | 72.4 MB | 288.7 MB | 1,153 MB | n x n x 72 bytes: one full copy per write |
| `t = t.set(..)`, n writes | 8.6 MB | 33.2 MB | 130.4 MB | n x n x 8 bytes: one full copy per write |

`dot` on 1e6 elements allocates 16 MB: it copies both inputs. The tape of 100 `tanh` nodes of 1e5 elements peaks at
83 MB. The Julia chain at n = 1,000 is slower than CJC's (CJC 0.44-0.62x) for a reason not found; typing the inputs
did not change it. No conclusion is drawn from that row.

## What it means for the plan

- **Step 2 grows by one small item.** `dot` reads its inputs in place, as `matmul` has since `e090d00` (same bits).
- **An array element is 72 bytes**, the size of `Value`. Step 2 removes the copies, not the size. Arrays of plain
  numbers would be a separate change and are not in the plan.
- **Calls cost more than loops, relative to Rust.** `fib(18)` makes 8,361 calls: about 0.6 us each in MIR and 5 us in
  eval, with 29 allocations per call in eval. Step 3 must cover calls between numeric functions, not only loops.
- **Fusion is worth doing** (step 5): 2.9x against both teachers on a large chain, with the same bits as Rust.

## Corrections to earlier notes

- Phase 0 wrote that Kahan's zero test changes no result (G-4). It does: without it, 138 of 200,000 random 8-term sums
  differ in the last bit. The test stays.
- Phase 1 closed G-3 for the kernel only. The builtin still copies.

## Tradeoff

One laptop, not isolated, and the loop ratios are higher than in Phase 0. No code comparison was run, so whether the
interpreter got slower or the machine differed is **not known**.

## Interview version

**60 seconds.** "Before optimising my language I re-measured it against Rust and Julia. Matrix multiply had gone from
8 times slower than Julia to between 0.3 and 1.6 times, so more kernel work was not the best use of time. The surprise
came from counting bytes instead of seconds: writing one element of an array allocated the whole array again. Four
thousand writes allocated over a gigabyte. The bytes grew with the square of the length, at exactly 72 bytes per
element, which is the size of my dynamic value type. That gave me both the bug and the cause without a profiler."

**Why count bytes and not just time it?** Times on that laptop vary by about 18% between identical runs. The same
program allocates the same bytes every run, so one run proves the copy.

**Why does the write copy when nobody shares the array?** The interpreter clones the variable's handle and then asks
whether the handle is unique. The variable still holds the first one, so the count is 2 and copy-on-write copies.

**Why not make `sum` as fast as Julia's?** Julia's `sum` reassociates to use SIMD, so its result depends on the block
layout. CJC's is exact and does not depend on order. The 3x against a plain Rust loop buys that.
