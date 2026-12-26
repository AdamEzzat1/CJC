# 0079: register code for functions with arrays

- **Date:** 2026-12-26
- **Work:** types in MIR, step 3, a prototype with a gate (`docs/program/MIR-TYPES-DESIGN.md`)
- **Claims:** C-101
- **Evidence and code:** `bench_results/mir_types_step3/`; the code is `prototype.patch.txt`, on `3d67ada`. It is not in the product.

## Question

Register code runs numeric functions fast, but one array or `Any` in a function excludes all of it. Is it worth extending? The gate, set before: at least 3 times faster on the PINN example and no slowdown on a tensor program.

## Answer

**Yes: 6.7 times faster.**

| Release build without LTO, interleaved, ratio old to new | before | after | ratio (range) | control |
|---|---|---|---|---|
| `08_pinn_heat_equation` | 1578 ms | 248 ms | **6.67** (5.82 to 7.70) | 1.01 |
| `bench_transformer_throughput` (tensors) | 2397 ms | 2419 ms | 0.99 (0.88 to 1.09) | 0.99 |
| `01_mlp_xor`, `05_transformer_attention`, `06_reinforcement_learning`, `07_physics_informed_ml`, `bench_nn_deep` | 20 to 50 ms | 20 to 51 ms | 0.96 to 1.04 | 0.97 to 1.03 |

The small programs mostly measure starting up. They show that compiling costs nothing visible, not that they get faster.

In the repository's programs, 270 of 757 functions are compiled instead of 57.

## How it works

- Step 2 says beforehand what each variable holds. A number, or a boolean, goes to a raw 64-bit register, as today. Everything else goes to a second set of registers that hold ordinary `Value`s.
- An operation on a `Value` calls the interpreter's own function. Only float with float is done in place. So there is one definition of what `+` means.
- Calls, `print` and builtins go through the interpreter's normal dispatch, with the same call depth and the same tail calls.
- At entry the arguments are checked against the annotations. If one does not match, the interpreter runs the call.

## Checks

- 219 programs of the repository: 202 with the same output, errors and exit code; 17 print timings and differ from themselves. 5 slow PINN programs, which spend their time in one builtin, were left out.
- 45 edge cases, chosen for what can go wrong: order of evaluation, shared arrays, errors, `NA`, wrong arguments, 9,000 nested calls, 200,000 tail calls.
- 3,600 generated programs: no disagreement.
- 5 planted mistakes. The first 44 cases caught four; the fifth needed a case in which `array_push(a, ..)` assigns `a` in its own argument.

## Limits

- Not compiled: `match`, structs, closures made inside a function, `a[i] = x`, methods, globals, `&&` on values of unknown kind.
- The full suite did not run on the prototype.
- 9,000 nested calls were tested in a release build only. A debug build uses more stack.
- `cjcl run` without `--mir-opt` gains nothing.

## What a real version needs

- One instruction set instead of two copies of the same loop.
- Tests in the repository, the fuzzer writing functions with arrays, and the check that a function really was compiled.
- A decision on what to add first. Measured since: method calls, not `a[i] = x` or structs (`docs/program/MIXED-CODE-DESIGN.md`, M-2).

## Interview version

**60 seconds.** "My compiler had a fast path for functions that only use numbers. Real programs mix numbers with arrays, so their hot loops were interpreted. I set a gate first: at least three times faster on a real physics program, or I drop the idea.
Then I built a prototype with two kinds of registers, raw numbers and general values. Anything that is not plain arithmetic calls the interpreter's own code, so the two cannot disagree on semantics. It was 6.7 times faster."

**Why a gate?** A second execution path must match the first in every detail, forever. That cost is only worth paying for a large gain, and it is easier to be honest about the limit before seeing the number.

**Where does the speed come from?** Not from faster arithmetic. The interpreter walks a tree and creates a scope for every loop iteration; the prototype runs a flat list of instructions.

**How do you know it is right?** Same output on every program I have, on generated programs, and on cases written for the risky parts. Then I broke it on purpose in five ways, to see whether those cases notice.
