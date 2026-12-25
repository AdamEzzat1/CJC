# Phase 5 step 5 design: cheap tensor operations first, fusion only if it still pays

- **Status:** APPROVED 2026-12-24 with the recommended answers: Q1 (a), Q2 (a).
- **Result:** journal 0065, claim C-86, ADR-0066. Fusion is left open: up to 3 times on long chains of large tensors.
- **Parent:** `docs/program/PHASE5-DESIGN.md`, step 5
- **Evidence:** `bench_results/phase5_step5/`


## 1. What I found first

The plan was to run chains such as `a * b + c - d` in one pass, to avoid temporary tensors. Three measurements say that this is
not where the time goes.

**Most allocations hold no data.** One operation with a variable operand allocates 8 times: 2 copies of shape and strides to read
the variable, 2 lists that `is_contiguous` builds only to compare them, and 4 for the result, of which one is the data.

| `r = a * b + c - d` | Allocations |
|---|---|
| Today | 26 |
| Shape and strides shared | 6 |
| Shared, and temporaries updated in place | 2 |

**Fusion adds little on top of in-place updates.** The kernel alone, ns per element:

| Chain | Elements | Today | In place | Fused, blocks of 512 |
|---|---|---|---|---|
| 3 operations | 64 | 31 | 3.0 | 3.4 |
| 3 operations | 1,000,000 | 7.3 to 8.3 | 4.8 to 5.4 | 5.8 to 6.0 |
| 8 operations | 64 | 48 | 1.9 | 2.3 |
| 8 operations | 1,000,000 | 15 | 10.5 | 6.5 |

Fusion wins clearly only for long chains from 100,000 elements, up to about 2 times.

**Long chains on large tensors are rare here.** Of the 191 programs in the repo without the fuzzer's, 22 do tensor arithmetic, most
of them on small tensors. 9% of the operations continue a chain; 20% have an operand that may be a reusable temporary. One
transformer benchmark did not finish in 40 s and is not counted.

## 2. Prototype on whole programs

`cjcl run --mir-opt`, new time / old time, 9 to 40 interleaved rounds:

| Program | Shared | Shared + in place | Noise (old / old) |
|---|---|---|---|
| chain, 4 elements | 0.53 | 0.36 | 1.04 |
| chain, 64 | 0.57 | 0.43 | 1.02 |
| chain, 1,000 | 0.65 | 0.53 | 1.00 |
| chain, 100,000 | 1.14 | 0.36 | 1.11 |
| chain, 1,000,000 | 0.92 | 0.84 | 0.94 |
| XOR network | 0.82 | 0.83 | 1.01 |
| physics-informed ML | 0.92 | 0.85 | 0.97 |
| quantum ground state | 1.04 | 0.89 | 1.00 |
| small MLP benchmark | 0.98 | 1.01 | 1.00 |
| chess demo | 1.01 | 1.02 | 0.94 |

The last two gain nothing measurable. All outputs are equal, except the MLP's, which prints its own timings.

## 3. What I would build

1. **Shared layout.** `shape` and `strides` become `Rc<[usize]>`. A result with the shape of its operand points to the same lists.
   `is_contiguous` compares without building a list. Both fields are private to `cjc-runtime`, so no other crate changes.
2. **In-place temporaries.** `+ - * /` between tensors of one shape, or a tensor and a number, write into an operand when nobody
   else can see it: reference count 1, contiguous, and the buffer has exactly the tensor's length. Otherwise as today.
   One function in `cjc-runtime`, called by both executors.
3. **Schedule contract**, an extension of ADR-0060: block size, thread count and *which buffer receives the result* are schedule and
   never change a bit; the reduction tree is algorithm. The large in-place kernel runs on the existing fixed units.
4. **Fusion: measured again after 1 and 2**, then recorded as open or declined.

**Behaviour that changes:** none intended. Every element sees the same operations in the same order. NaN bits are not observable
(ADR-0062).

## 4. Checks

- In place against today by bits: every operator, both operand sides, numbers on both sides, NaN, -0.0, infinities.
- Sharing: variables, views, transposes, slices, broadcasts, `a + a`, tensors held by arrays, closures and the gradient tape must
  keep their values after any operation.
- A test counts allocations per operation, so the cost cannot return unnoticed.
- The schedule property tests get the in-place kernel. The fuzzer compares both executors.
- Planted mistakes, the full suite, and interleaved timing of the table above.

## 5. Questions for the owner

- **Q1, what to build.** (a) Shared layout and in-place temporaries, then measure whether fusion still pays. (b) The same, and
  fusion in any case. (c) Fusion as planned, without the other two. *Recommended: (a). It is less code, and it speeds up single
  operations and variable reads too, which fusion does not.*
- **Q2, the cost model.** When a trace is recorded for CANA, the executor counts 8 bytes per element for each operation as
  allocated. After this change some allocate nothing. (a) Keep the count as the price of the operation, so recorded traces and pass plans stay as they
  are. (b) Count what is really allocated; recorded traces change. *Recommended: (a).*

## 6. Your part, if you want it

The rule in 3.2 is about ten lines: given two operands and an operator, decide which one may receive the result. It is where a mistake
would silently change someone else's tensor.
