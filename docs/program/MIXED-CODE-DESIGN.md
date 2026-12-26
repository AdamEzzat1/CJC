# Design: register code for functions with arrays, tensors and strings

- **Status:** APPROVED 2026-12-26 with the recommended answers (section 6). Every step ends with a stop.
- **Base:** `master` at `4f2f32d`. This is step 4 of `MIR-TYPES-DESIGN.md`, whose prototype passed its gate (journal 0079).
- **Free numbers:** journal 0080, claim C-102, ADR-0069.
- **Evidence:** `bench_results/mir_types_step4_design/` and `bench_results/mir_types_step3/`.

*Step* below, in a count, means one expression evaluated by the tree interpreter. It is an exact count, not a time, and leaves out the work inside builtins.

## 1. Summary

Extend today's register code with a second kind of register, one that holds any `Value`. Two parts, each with a stop:

1. **4a: the prototype's features, built properly:** one instruction set, one loop, direct calls, tests in the repository.
2. **4b: method calls** such as `t.sum()` and `t = t.set(i, x)`. They are the largest obstacle that is left.

Then measure again before adding anything else.

## 2. What the measurements say

**M-1. The prototype already removes most of the interpreter's work.** Over 217 programs of the repository, 387 million steps become 43 million (-89%). Two large PINN programs hold most of the total, so programs that use other features gain less.

**M-2. Method calls are next, not `a[i] = x` or structs.** I had named those two in journal 0079 without measuring. What the remaining functions contain:

| Obstacle | Functions with it, top-level code included | Share of today's steps freed by adding it to those above |
|---|---|---|
| method calls `x.m(..)` | 94 | 4.8% |
| a function used as a value | 6 | 4.6% |
| `match` | 19 | below 0.1% |
| field reads `x.f` | 13 | below 0.1% |
| `a[i] = x` | 6 | 0.3% |

Methods and function values together free 9.4 of the 11.0 percentage points that are left; both are needed for one benchmark, run in two sizes, that holds 4.6. For 55 functions a method call is the only obstacle. Code at the top level of a file, outside any function, holds the other 1.4.

**M-3. One loop can serve both.** A numeric loop run by the prototype's loop took 1.08 times as long as in today's (0.73 to 1.41; control 0.99, 0.71 to 1.11). The difference is within the noise.

**M-4. Calls need care.** The prototype sends every call through the interpreter's dispatch. A loop that calls a small numeric function is 3.3 times slower that way than with today's direct calls. So the real version needs direct calls between compiled functions.

**M-5. Compiling must become cheaper.** Usually it takes 0.07 ms per program. But the PINN example needs 2 to 3 ms, nearly all of it to find out where each register is still in use, for one function of 361 instructions. That is a search over sets that grows faster than the function.

**M-6. Deep recursion is safe.** 9,000 nested calls work in a debug build too, and the limit of 10,000 gives the same error.

## 3. Design

### D1. One instruction set, one loop
`regcode.rs` and `regexec.rs` are extended; the prototype's copies are not used. A function of numbers compiles to the same instructions as today.
- *Rejected: two loops.* Each operator would exist three times (interpreter, numbers, mixed), and M-3 shows no gain to pay for it.

### D2. Two kinds of registers
Raw registers hold an `i64`, `f64` or `bool` in 64 bits. `Value` registers hold anything. The inferred kind (ADR-0068, the *checked* view) decides which one a variable gets, once for the whole function.

### D3. The interpreter defines what an operation on a `Value` means
Its operator, index and dispatch functions are split off, as in the prototype, and both paths call them. Done in place are only: float with float, and reading one element of an array or a 1-D tensor.

### D4. The check at entry
The arguments must match the annotated kinds, or the interpreter runs the call. Unchanged from ADR-0065; an `Any` parameter accepts everything.

### D5. Direct calls
A call goes straight to the callee's code if the kinds known at compile time already satisfy its check. Otherwise it goes through the normal dispatch, which checks at run time. Depth, tail calls and errors stay the same.

### D6. Order and sharing
- An operand is read in place, unless something evaluated later assigns it. Then it is copied first.
- A temporary is read once, and is moved. A local is cloned, as in the interpreter.
- `a = array_push(a, x)` and `t = t.set(i, x)` give the array away and get it back (ADR-0048), so they stay O(1).

### D7. A wrong kind stops the program
If a value does not have the kind that was inferred, the program ends with an internal error. It never continues with a wrong number.

### D8. Methods (4b)
In the interpreter's order: arguments, then the receiver, then `dispatch_method`. If `x.m` is also the name of a function or builtin, the function is left to the interpreter.

### What stays in the interpreter
Top-level code, `match`, structs, creating closures, `a[i] = x`, functions as values, decorators, default and variadic parameters, and every run with tracing on. `cjc-eval` does not change. No result, error or output changes.

## 4. Steps

Each ends with a stop, a journal entry, planted mistakes that the tests must catch, and the full suite.

### 4a: one register code
**Done 2026-12-26** (journal 0080, ADR-0069): PINN example 8.6 times faster. The rule for a direct call already existed in `kinds.rs`, so there was nothing to write for the learning gate.

- Move the prototype's features into `regcode.rs` and `regexec.rs`; add direct calls (D5); find live registers with bit sets, in time close to the size of the function (M-5).
- **Tests:** the 45 edge cases as a test in the repository. `cjc-difffuzz` gets functions with arrays, tensors, strings and `Any`, and **fails if one is not compiled**.
- **Learning gate: you write the rule for a direct call,** about 10 lines: which argument kinds let a call skip the check at entry. The interesting cases are `Any` on either side, and an integer passed for an `f64`.
- **Gate:** at least 5 times faster on the PINN example. No slowdown beyond noise on the numeric loop, on `fib`, and on the tensor programs. Compiling takes under 1 ms for the PINN example.

### 4b: method calls
**Done 2026-12-26** (journal 0081): `06_reinforcement_learning.cjcl` 1.7 times faster than after 4a, 308 of 571 functions compiled. Added to the design: `&&`, `||` and several indices with values of unknown kind.

- D8, with the in-place `t = t.set(..)`.
- **Gate:** the 55 functions that only method calls hold back are compiled; `t.set` in a loop stays O(1) per write; a clear speed-up on `06_reinforcement_learning.cjcl` (938,000 steps in one function). If that program does not gain, say so and keep 4b only if nothing gets slower.

### Then
Repeat the count of M-2 and decide with it. Function values are the candidate today.

## 5. Risks

- **Two paths must agree forever.** The defence is D3, the fuzzer and D7.
- **Short programs.** Each program is compiled before it runs. M-5 keeps that small, but a program that runs once gains nothing.
- **Memory.** A temporary can keep a large array alive a little longer than in the interpreter. Results cannot change; the peak can. 4a measures it.
- **The programs measured are this repository's:** many tests and demos, few large programs.
- **Only `--mir-opt` profits,** as long as `cjcl run` uses `cjc-eval`.

## 6. Questions for the owner

**Answered 2026-12-26: "approve recommended".** Q1 (a), Q2 yes, Q3 yes, Q4 yes.

- **Q1, scope.** (a) 4a and 4b, with a stop after each. (b) Only 4a. *Recommended: (a). 4a holds nearly all of the gain, but methods are common in tensor code: they alone hold back 55 functions.*
- **Q2, one loop.** Extend today's register code and not add a second one? *Recommended: yes (M-3).*
- **Q3, top-level code.** Leave it in the interpreter? Compiling it means that global variables, which closures and other functions can change, need registers. *Recommended: yes, leave it. It holds 1.4% of the steps, and moving a loop into a function solves it for the user.*
- **Q4, MIR as the default.** Decide when 4b is done? *Recommended: yes. Then there are numbers for what users would gain, and the new code has been tested for longer.*
