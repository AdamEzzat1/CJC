# 0066: fewer small allocations, and three memory ideas not built

- **Date:** 2026-12-24
- **Phase:** DAPP Phase 5 step 6 (memory)
- **Claim:** C-87
- **ADR:** 0048, amended
- **Tests:** `tests/small_allocations.rs`, `tests/test_move_on_last_use.rs`
- **Evidence:** `bench_results/phase5_step6/`
- **Design:** `docs/program/PHASE5-STEP6-DESIGN.md`, `docs/program/PHASE5-STEP6-MEMORY-EVALUATION.md`

## Problem

The plan was to reuse memory: named tensors at their last use, gradient buffers, pools, recomputing forward values. Ten real programs need at most 1.5 MB at once, so there was little to reuse. But they make up to 5 million allocations, most of 128 bytes or less.
Call stacks showed where.

## The change

- `a = push(a, x)` moves `a` into the call, as `array_push` does since ADR-0048. It copied the whole array each time.
- Broadcasting reads both operands with strides kept on the stack. It built two views and several lists.
- The name `object.method`, built at each method call to look for a function of that name, goes into one buffer.
- The strides of a new tensor are written once, not built as a list and copied.

**Behaviour that changes:** none.

## Measured

Allocations, `--mir-opt`, and the time of `cjcl run`, new / old, interleaved. Old against old gave 0.95 to 1.04.

| Program | Allocations before | After | Time, `--mir-opt` | Time, default executor |
|---|---|---|---|---|
| MLP benchmark | 115,401 | 62,960 | 0.69 | 0.69 |
| XOR network | 505,521 | 371,453 | 0.87 | 0.87 |
| RNN benchmark | 557,222 | 425,096 | 0.89 | 0.91 |
| PINN, heat equation | 4,968,110 | 3,660,536 | 0.94 | 0.92 |
| physics-informed ML | 204,574 | 167,658 | 0.96 | 0.96 |
| reinforcement learning | 153,031 | 134,830 | 0.97 | 0.98 |
| chess demo | 72,504 | 66,798 | 0.98 | 1.01 |

The last three are within the noise. The MLP allocates 11 MB in total, was 104 MB: that is `push`.

**The design promised more** (0.61, 0.77 and 0.82 for the MLP, XOR and PINN). Those times came from a program that counts each allocation, which
makes an allocation dearer than it is. The table above is from the real command.

## Tried and left out

Reusing the list of arguments between calls saves up to 17% of the allocations and no time that shows above the noise
(`argument_lists.txt`). It would add a pool to both executors, so it stays out.

## Checks

- Broadcasting against the old method (a view of each operand, read index by index): every pair of shapes up to rank 3 with sizes 0 to 3, and
  up to rank 4 with sizes 1 and 2; views; ranks 7 to 10; the messages of errors.
- Every program of the ADR-0048 tests also runs with `push` in place of `array_push`, in the three ways to execute.
- Allocation counts for broadcasting, `push` and method calls. Method calls that nest or fail.
- Fourteen planted mistakes, all caught. Fuzzer: 9,000 programs, no disagreement.
- Full suite: 12,971 passed, 0 failed, 125 ignored.

## Interview version

**60 seconds.** "The plan said: reuse memory. I measured first, and our programs never hold more than 1.5 megabytes, so there was nothing to
reuse. What they do is allocate: up to five million times in a run, mostly tiny blocks. I sampled call stacks to see who asks. One builtin copied a whole
array to add one element. Adding tensors of different shapes built two temporary views. Each method call built a string to look up a name.
Fixing those made one training benchmark 30% faster and others 6 to 13%. Three ideas from the plan I wrote down with the size at which they
start to pay, and did not build."

**Why did your first timings promise more?** I timed with the profiler on. It counts every allocation, so it slows down exactly what I was
removing. Counts from a profiler are right; times are not.

**Why keep the strides on the stack?** A tensor rarely has more than a few dimensions, so eight fit in a fixed array and cost nothing. Above eight
the code uses one heap list, and the tests cross that line.

**When would recomputing forward values pay?** When they fill the memory. A dense network keeps about 24 bytes times batch, width and
layers, so a gigabyte needs, say, batch 256, width 1024 and 160 layers.
