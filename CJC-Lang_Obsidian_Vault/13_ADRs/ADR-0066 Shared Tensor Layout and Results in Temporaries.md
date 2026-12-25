---
title: "ADR-0066: Shared Tensor Layout and Results in Temporaries"
tags: [adr, runtime, perf, determinism, memory]
status: Accepted
date: 2026-12-24
---

# ADR-0066: Shared Tensor Layout and Results in Temporaries

- **Status:** Accepted (2026-12-24); options chosen by Adam ("Approve recommended")
- **Crates:** `cjc-runtime` (`src/tensor.rs`: `shape`, `strides`, `with_data`; `src/tensor_arith.rs`; `src/tensor_simd.rs`:
  `binop_assign`, `number_assign`), `cjc-eval`, `cjc-mir-exec` (`eval_binary` calls `tensor_arith::values`)
- **Amends:** [[ADR-0060 Thermal-Layer Contract (Partition vs Schedule)]] with D3 below
- **Plan:** `docs/program/PHASE5-DESIGN.md` step 5; design `docs/program/PHASE5-STEP5-DESIGN.md`; journal
  `docs/journal/0065-cheap-tensor-operations.md`
- **Related:** [[ADR-0048 Move on Last Use]], [[ADR-0062 Rewrite Contract and Quiet NaNs]]
- **Tests:** `tests/tensor_in_place.rs`

## Context

`r = a * b + c - d` on tensors allocated 26 times, and 3 of these held elements that were needed for a moment only. The rest was
mostly shape and strides: two lists copied to read a variable, two built by each operation only to test `is_contiguous`, two for
every result.

## Options considered

1. **Fusion** of element-wise chains into one pass, as planned. It does not touch the cost of variables or of single operations,
   and it needs the compiler to recognise chains.
2. **A small inline array** for shape and strides. No allocation, but `Value` would grow beyond its limit of 72 bytes.
3. **Shared lists, and results written into temporaries** (chosen).

## Decision

### D1: shape and strides are shared

Both are `Rc<[usize]>`. A clone copies two pointers. A result with the shape of a contiguous operand points to the operand's lists.

### D2: an operation may write its result into a temporary

`+ - * /` between tensors of one shape, or a tensor and a number, write into an operand if its buffer has one reference, it is
contiguous, and the buffer has exactly the tensor's length. The other tensor must be contiguous too. The left operand is tried
first. In every other case the operation allocates, as before.

### D3: which buffer receives a result is schedule

ADR-0060 separates what depends on the problem from what depends on the machine. For element-wise operations:

| Schedule: never changes a bit | Algorithm: part of the result |
|---|---|
| threads, unit size, order of units, which buffer receives the result, whether a chain is fused | the operations on each element and their order; the tree of a reduction |

### D4: the cost model keeps its price

A recorded trace still counts 8 bytes per element for each operation as allocated, so CANA's inputs and plans do not move. It is
the price of the operation, not a measurement.

## Measured cost

`cjcl run --mir-opt`, interleaved, release, Windows 11, i7-11390H, 2026-12-24. New time / old time (`749a2c9`):

| Program | New / old | Noise (old / old) |
|---|---|---|
| chain, 4 elements | 0.39 | 0.97 |
| chain, 64 | 0.40 | 1.00 |
| chain, 1,000 | 0.51 | 1.03 |
| chain, 100,000 | 0.23 | 1.00 |
| chain, 1,000,000 | 0.64 | 0.98 |
| XOR network | 0.72 | 0.99 |
| physics-informed ML | 0.81 | 0.97 |
| quantum ground state | 0.89 | 1.03 |
| small MLP benchmark | 0.95 | 0.96 |
| chess demo | 0.96 | 0.95 |

The last two gain nothing measurable. The chain is `a * b + c - d` in a loop.

Allocations per iteration, exact, both executors: `a` 2 to 0, `a * b` 10 to 2, `a * b + c - d` 26 to 2.

## Consequences

- `Tensor` is 48 bytes, was 64. `Value` stays at 72.
- Code that keeps a tensor must hold a reference to its buffer. A raw pointer into the buffer of a temporary was never valid and
  now fails sooner.
- Compound assignment in the AST executor (`t += u`), unary minus and methods such as `t.add(u)` still allocate.
- Named tensors that are used for the last time are not reused. That is step 6.
- **Fusion is open, not built.** Against this code, one fused pass over tensors of 100,000 to 3,000,000 elements takes 0.58 to 0.80
  of the time for three operations and 0.31 to 0.57 for eight. Up to 10,000 elements it gains nothing for three. No program in
  the repo has long chains on tensors of that size, so it waits for one that does.

## Verification

- `tests/tensor_in_place.rs` (7): bits of every operator, side and size against scalar code, with special values; tensors that are
  still held; nine kinds of view against each other; schedules; programs in both executors; exact allocation counts.
- Ten planted mistakes, each caught by at least one test besides the allocation count: other owners ignored, views allowed, longer
  buffer allowed, shapes ignored, a view as the other operand (left, right), sides swapped, two kernels reversed, wrong unit.
- Fuzzer: 10,000 mixed programs, no disagreement between the executors.
- Full suite: 12,961 passed, 0 failed, 125 ignored.
