# Phase 5 step 3 design: typed register code for numeric functions

- **Status:** APPROVED 2026-12-24 with the recommended answers: Q1 (a), Q2 (a).
- **Result:** journal 0063, claim C-84, ADR-0065.
- **Parent:** `docs/program/PHASE5-DESIGN.md`, step 3 (approved, Q3 (a)).
- **Free numbers:** journal 0063, claim C-84, ADR-0065.

## 1. What I found first

| Finding | Evidence |
|---|---|
| **The existing SSA builder does not see function locals.** For `while i < n { s = s + i; i = i + 1; }` it inserts 0 phi nodes and one version per variable | `ssa.rs` and `cfg.rs` match `Var` only; locals have been `VarLocal` since ADR-0024. Probed on that loop |
| **Annotations are not enforced at run time.** `fn f(x: f64)` called with `3` returns the integer `3`; `x / 2` in it gives `1` | both executors, `cjcl run` |
| **Recursion crashes early.** `1 + down(n - 1)` overflows the native stack beyond 111 calls in eval and 105 in MIR (release `cjc.exe`, Windows) | both executors; the process aborts |

## 2. Which functions qualify

A function is compiled when all of this holds; otherwise it runs in today's interpreter, unchanged.

- Every parameter is annotated `i64`, `f64` or `bool`. No default, variadic or type parameter, and no decorator.
- Every local has one type, inferred from its initial value, and every assignment keeps it.
- Every `return` and the final value have one type. For a recursive function the return annotation is assumed first and
  then checked.
- The body uses only literals, locals, scalar operators, `if`, `while`, `break`, `continue`, `return`, blocks, and calls
  to functions that qualify, with argument types equal to the parameter types.

The compiled code runs only if the actual arguments have the annotated types, because annotations are not enforced. It
never runs when tracing is on, so CANA's inputs do not move. `__main` does not qualify: its variables are visible to
other functions.

## 3. How it works

1. **Infer and check.** Failure at any point means "does not qualify", never an error.
2. **Lower** the tree to a flat list of instructions with jumps. Each instruction has one type (`AddI`, `AddF`), so
   nothing is tested at run time. An `i64` with an `f64` is converted first, as the interpreter does.
3. **Live intervals.** Backwards liveness over the instructions; a value live around a loop covers the whole loop.
4. **Allocate** with `cjc_mir::regalloc::linear_scan` (learning gate).
5. **Run** on a `Vec<u64>`: one window of registers per call. No `Value`, no allocation per instruction, no `unsafe`.

Reused from the interpreter so they cannot drift: `int_pow`, `det_powf`, and the error codes and texts for division and
modulo by zero. A tail call to a qualifying function reuses its window.

In the register loop a "register" is an array entry, so 256 are available and spills will be rare. Spilling matters for
step 4, where x86-64 has 16.

## 4. Checks

- Every operator on edge values (`i64::MIN / -1`, shifts of 64 and more, NaN, -0.0) against the interpreter, by bits.
- Each reason for not qualifying, one test each, comparing the output with the interpreter's.
- The fuzzer runs the compiled path as another executor, and reports how many functions qualified. If few do, the
  generator needs numeric functions, or its agreement means little.
- Mutants of the lowering and the liveness, full suite, and interleaved timing of `loop` and `fib`.

## 5. Questions for the owner

- **Q1, SSA.** The approved plan says "lower to SSA, then to registers". (a) Lower directly from the tree. Slots already
  give each `let` its own number, and linear scan only needs live intervals. (b) Repair the SSA builder first; useful
  for later optimizations, but nothing in step 3 needs it. *Recommended: (a). The broken builder is recorded as a finding.*
- **Q2, deep recursion.** Compiled calls do not use the native stack, so they can go deeper than the interpreter, which
  crashes. (a) Allow 10,000 nested calls, then stop with an ordinary error. (b) Stop near 100 to imitate the
  interpreter. *Recommended: (a). A crash is not a result worth matching, but it does mean that a deep recursion can work
  under `--mir-opt` and crash in eval.*
