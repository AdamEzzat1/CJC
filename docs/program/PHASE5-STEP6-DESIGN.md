# Phase 5 step 6 design: fewer small allocations

- **Status:** APPROVED 2026-12-24 with the recommended answers: Q1 (a), Q2 (a).
- **Parent:** `docs/program/PHASE5-DESIGN.md`, step 6
- **Evidence:** `bench_results/phase5_step6/`
- **Free numbers:** journal 0066, claim C-87, ADR-0067

## 1. What I found first

Ten real programs, `--mir-opt`, on `3e8ef57`:

- **Peak memory is small:** 0.1 to 1.5 MB. The memory benchmark reaches 10 MB.
- **The number of allocations is not:** up to 5 million. Between 48% and 93% are of 128 bytes or less in the longer programs, and the allocator takes
  roughly 15 to 58% of the time (an estimate: counts times the price of one allocation).

Who makes them, from sampled call stacks:

| Source | Share of all allocations |
|---|---|
| `push(a, x)` copies the whole array; only `array_push` was fixed by ADR-0048 | about 40% in the MLP benchmark, and most of its bytes |
| `a + b` with broadcasting builds two views and several lists | at least 25% in the PINN |
| the list of arguments, one for each call | 7 to 22% in six of seven; 38% more in reinforcement learning, for `x = array_push(x, v)` |
| the text `object.method`, built for each method call to look for a function of that name | 2 to 16% |
| strides of a new tensor, built as a list and then copied | 4 to 10% |

## 2. The ideas in the plan, against these numbers

| Idea | Finding |
|---|---|
| 1. Reuse named tensors at their last use | At most 2 allocations for each such operation. Upper bound: 4% of the allocations in the programs measured. It needs a liveness analysis that both executors trust. In the quantum demo it could save up to 30% of the bytes |
| 2. Add gradients in place | Already so inside the backward pass (`accumulate_grad`). What is left is one tensor for each parameter and step, when a graph is differentiated twice without `zero_grad` |
| 3. Recompute forward values to save memory | Nothing to save at 1.5 MB |
| 4. `TensorPool` | Not used by any code today. It keeps data buffers, and most allocations are not data |
| 5. Zig, vLLM | Written evaluation, as planned |

## 3. Prototype

The first, second, fourth and fifth source above, in about 60 lines. Outputs are equal, except for two programs that print timings.

| Program | Allocations, new / old | Time, new / old | Noise |
|---|---|---|---|
| XOR network | 0.73 | 0.77 | 1.01 |
| small RNN (1 ms) | 0.98 | 0.97 | 1.11 |
| attention (3 ms) | 0.98 | 1.11 | 1.36 |
| reinforcement learning | 0.88 | 0.94 | 0.95 |
| physics-informed ML | 0.82 | 1.00 | 1.05 |
| PINN, heat equation | 0.74 | 0.82 | 1.01 |
| small MLP benchmark | 0.55 | 0.61 | 0.90 |
| RNN benchmark | 0.76 | 0.89 | 1.02 |
| quantum ground state | 0.94 | 1.09 | 1.17 |
| chess demo | 0.92 | 0.87 | 0.89 |

The machine was noisy in this run, so only the XOR network, the PINN and the MLP gain clearly. An earlier run gave 0.74, 0.75 and
0.57 for them, and 0.79 for physics-informed ML, which shows nothing here. The allocation counts are exact.

**Correction, after building:** these times are too good, because the measuring program counts each allocation. Through `cjcl run` the final code
gives 0.69 (MLP), 0.87 (XOR), 0.89 (RNN) and 0.94 (PINN). See journal 0066.

## 4. What I would build

1. **`push` moves its array** like `array_push`: one more name in the list of ADR-0048, for both executors.
2. **Broadcasting without views:** one loop with strides on the stack. Same elements, same order, same errors.
3. **Method calls build the name in a reused buffer.** Both executors.
4. **Strides are written once**, straight into the shared list.
5. **Argument lists are reused** between calls. Not in the prototype; kept only if it measures better. **It did not, so it is not built.**
6. **Evaluation in writing:** explicit allocators (Zig), shared KV-cache blocks (vLLM), and when ideas 1, 3 and 4 become worth building.

**Behaviour that changes:** none intended.

## 5. Checks

- `push` against the old one: aliased arrays, arrays in structs and closures, errors that must leave the variable intact, a user function
  named `push`.
- Broadcasting against the old code, kept in the test as the reference: all shapes up to rank 4 with sizes 0 to 3, views, transposes, errors.
- Allocation counts in tests: `push` in a loop allocates in proportion to its length, not to its square.
- Fuzzer, planted mistakes, the full suite, and the table above with the final code.

## 6. Questions for the owner

- **Q1, what to build.** (a) The list in section 4. (b) The same, and reuse of named tensors. (c) The plan's order as written.
  *Recommended: (a). (b) costs an analysis whose mistakes change values, for at most 4%.*
- **Q2, recomputing forward values.** (a) Not now; write down the size of network from which it pays. (b) Build it as an option, to
  learn the technique. *Recommended: (a).*

## 7. Your part, if you want it

The rule of broadcasting, about eight lines: given a tensor's shape and strides and the shape of the result, the stride to use in each
dimension of the result.
