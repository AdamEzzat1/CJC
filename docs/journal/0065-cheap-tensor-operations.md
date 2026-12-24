# 0065: a tensor operation allocates twice, not ten times

- **Date:** 2026-12-24
- **Phase:** DAPP Phase 5 step 5 (fusion and schedules)
- **Claim:** C-86
- **ADR:** 0066
- **Tests:** `tests/tensor_in_place.rs`
- **Evidence:** `bench_results/phase5_step5/`

## Problem

The plan was to fuse chains such as `a * b + c - d` into one pass, because temporaries looked expensive. Counting allocations showed
something else: of the 26 for that line, most were copies of shapes and strides, some only to read a variable.

## The change

- Tensors share their shape and strides. Reading a variable allocates nothing.
- The result of `a * b` in `a * b + c` is visible to nobody else, so `+ c` writes into it. The rule: one reference, contiguous,
  buffer of the exact length, both operands of one shape.
- Both executors call one function for tensor arithmetic. Before, each had its own copy of the cases.
- ADR-0060 now says that the choice of the buffer is schedule, like the choice of threads.

**Behaviour that changes:** none.

## Measured

| Per iteration | Allocations before | After |
|---|---|---|
| `r = a` | 2 | 0 |
| `r = a * b` | 10 | 2 |
| `r = a * b + c - d` | 26 | 2 |

`cjcl run --mir-opt`, interleaved, new time / old time:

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

## Fusion

Measured again, one fused pass against the new code (kernels alone, two runs):

| Elements | 3 operations | 8 operations |
|---|---|---|
| 10,000 | 0.97 to 0.98 | 0.62 to 0.74 |
| 100,000 | 0.72 to 0.75 | 0.42 to 0.45 |
| 1,000,000 | 0.63 | 0.40 to 0.41 |
| 3,000,000 | 0.58 to 0.62 | 0.31 to 0.32 |

So fusion is still worth up to 3 times on long chains of large tensors. That is more than the design said (about 2). It is left open and
not built: no program in the repo has such chains.

## Verification

- Ten planted mistakes, all caught, each by at least one test that checks values.
- Fuzzer: 10,000 mixed programs, no disagreement between the executors.
- Full suite: 12,961 passed, 0 failed, 125 ignored.

## Found, not changed

- `t += 2` on a tensor is `cannot apply + to Tensor and Int` in the AST executor, whose compound assignment has no case
  for a tensor and an integer. MIR gives the sum. The executors must agree, so one of them is wrong.
- Ten pictures in `gallery/` have broken dashes in their titles. The current version draws them correctly; they need to be
  generated again.

## Interview version

**60 seconds.** "I planned to fuse tensor expressions into one loop, the way Julia does. Before writing it I counted allocations: one line
with three operations made 26, and most held no data. They were copies of the tensor's shape. So I shared the shapes, and let an
operation write into its operand when the reference count says nobody else can see it. That took 26 allocations down to 2, sped
up small expressions about 2.5 times. Fusion would still help long chains on very large tensors, but none of our programs has
them. I had planned the wrong optimization first, and a counter told me."

**How do you know overwriting is safe?** The reference count. A variable, an array or a view that shares the elements holds a second
reference, so only a value that nobody named can have a count of one. "No" is always a correct answer; it costs an allocation.

**Then why check more than the count?** A transposed tensor keeps its elements in another order. Nobody would notice the write, but
the numbers would land in the wrong places. That applies to the operand I only read as well.

**When would you still fuse?** For long chains on tensors larger than the cache, where one pass loads each element once.
