# Design: static kinds in MIR

- **Status:** APPROVED 2026-12-26 with the recommended answers (section 6). Step 1 is done. Every step ends with a stop.
- **Base:** `master` at `d8c28cb`. The program has no Phase 7; this is new work that follows Phase 6.
- **Free numbers:** journal 0076, claim C-98, ADR-0068.
- **Evidence:** `bench_results/mir_types_design/`, from a throwaway prototype in a scratch clone.

A *kind* here is what a value is at run time: `Int`, `Float`, `Bool`, `String`, `Tensor`, `Array`, or unknown.

## 1. Summary

Types alone make almost nothing faster. Their value is that they let more code become register code, which ran the hot loop we measured 22 times faster.
So I propose three small steps and one stop where you decide on the large one:

1. Fix a trap that keeps common numeric functions out of register code.
2. Infer kinds, and check them against real values.
3. Prototype register code for functions that also use arrays, on one real program. **Continue only if it is at least 3 times faster.**

## 2. What exists today

| Piece | What the code has | Where |
|---|---|---|
| Annotations | parameters, returns and struct fields carry type *names* as text | `crates/cjc-mir/src/lib.rs`, `MirParam::ty_name` |
| Expressions | no type at all | same file, `MirExpr` |
| A small guess | `static_kind`: literals and operators on them. Every variable is unknown | `crates/cjc-mir/src/optimize.rs:1350` |
| The same, again | the kind of an e-class | `crates/cjc-mir/src/egraph_pass.rs:79` |
| Real typing | register code types whole functions of `i64`, `f64` and `bool`, and checks the arguments at entry | `crates/cjc-mir/src/regcode.rs`, ADR-0065 |
| The type checker | works on the syntax tree, before MIR. Its types are not passed on | `crates/cjc-types/src/lib.rs`, `TypeChecker` |

## 3. Findings

**T-1. An annotation is not a fact.** With `fn f(x: f64)`, `f(7) / f(2)` prints `3`: both values stay integers, in both executors. A function declared
`x: i64` accepts a string. A pass that trusted annotations would change results.

**T-2. In practice they hold.** In 970,521 calls to interpreted functions in the repository's programs, no argument contradicted an annotation of a kind we track. So a check at entry
would almost never fail.

**T-3. The type checker cannot be the source.** `cjcl check` rejects 38 of 41 example programs, for instance because it does not know `len`.

**T-4. Inference works.** Three levels, each including the one before. Operators whose two operands are both known numbers or booleans:

| Level | In the source | Executed | Executed, mean over 94 programs |
|---|---|---|---|
| locals | 27% | 23% | 39% |
| + parameters checked at entry, and returns | 37% | 64% | 46% |
| + results of builtins (an estimate) | 58% | 68% | 56% |
| both operands really were scalars | | 99.7% | 70% |

Every inferred kind was compared with the real value: 0 wrong in 210 million checks. With one rule broken on purpose, 3,666 were wrong, so the check can fail.
The "Executed" column is mostly two PINN programs, which hold 89% of all operators executed; the last column gives every program the same weight.
The estimate is optimistic: its table of builtins was learned from the same programs.

**T-5. Rewrite rules are a poor reason to do this.** They would apply in at most 28 places instead of 2 (journal 0074).

**T-6. Walking the tree is the cost.** The inner loop of a PINN forward pass, per iteration:

| | ns |
|---|---|
| interpreted, with array reads | 394 |
| interpreted, the same arithmetic without array reads | 381 |
| register code, without array reads | 17 |

Of the 27 programs that ran longer than 5 ms, half spend at least 43% of their time outside builtins and register code; for the two PINN programs it is about 95%.
So register code is worth up to about 22x there, and array reads are not the obstacle in themselves. The 17 ns leave them out, so a version with arrays will be slower than that.

**T-7. Few functions qualify.** 43 of 325 functions in the corpus become register code. One array, `print`, string or `Any` parameter excludes the whole function.
Both PINN functions take their weights as `Any` and index them, so the float arithmetic there cannot be typed: the elements of an array are unknown.
**This is why kinds are not enough, and the code must also handle values of unknown kind.**

**T-8. A trap.** `let i = k * 3;` makes a function about 19 times slower (71 against 3.7 ms, median of three runs). Escape analysis does not know that `i` is an integer, labels it `Arena`,
and register code refuses a function with that label (`regcode.rs`, `Lower::stmt`). It refuses because the interpreter counts those labels. That count is read
only to build trace events, and register code never runs while tracing.
Removing the refusal in the scratch clone gave the full speed back. **In this repository's programs it frees only one more function** (44 instead of 43): the others have
more than one obstacle. It matters for new numeric code, where such a line is natural.

## 4. Design

### Where kinds are stored
Not in every expression. Each function gets one small table: the kind of each local slot and of its result. The kind of an expression is computed from it on
demand, by today's `static_kind` with the table as a second argument.

- *Rejected: a field in `MirExpr`.* Every pass that changes an expression would have to keep the field right. One stale kind is a wrong result.
- *Rejected: a table by expression.* Expressions have no identity, and passes move them.

### How kinds are found
Start every slot at "nothing yet" and join the kinds of everything stored in it, until nothing changes. Two different kinds join to "unknown". The analysis
ignores order, so a variable that holds an integer and later a string is simply unknown.

### Two tables, because of T-1
- **Unchecked:** parameters are unknown. True for every call. Rewrites may only use this one.
- **Checked:** parameters have their annotated kinds. True only after the check at entry. Register code has that check already; a call that fails it runs in the interpreter, as today.

A global can be assigned from an unchecked call, so globals always use the unchecked table.

### Results of builtins
A table next to the effect registry, `crates/cjc-types/src/effect_registry.rs`. A builtin that is missing is unknown, so the table can grow slowly. An entry needs a test that calls the
builtin. A builtin that can return `NA` or fail softly must say unknown.

### What does not change
Results, errors, output, the language and `cjc-eval`. Kinds only decide which code runs.

## 5. Steps

Each step ends with a stop, a journal entry, planted mistakes that the tests must catch, and the full suite.

### Step 1: remove the trap (T-8)
- Let register code accept an `Arena` label on a value it has itself proved to be a number.
- The counter `arena_alloc_count` is a public field, and would be lower after an untraced run. Nothing outside `cjc-mir-exec` reads it.
- Find out why the fuzzer did not notice: it reported that all 16,044 of its numeric functions were compiled.
- **Done 2026-12-26 (journal 0076).** 17 times faster on the example. The fuzzer and the tests had left out the labels that `cjcl` adds; they add them now.

### Step 2: kinds
- New file `crates/cjc-mir/src/kinds.rs`; `static_kind` takes the table; the builtin table with its tests.
- **The main test is the prototype's check:** a test mode compares every inferred kind with the real value, over the corpus and the fuzzer's programs.
- Let the ordinary rewrites use the unchecked table. Expected gain: close to none; it removes the reason for "unknown".
- **Learning gate: you write the kind of `a op b`,** about 10 lines. The interesting part is what must stay unknown.
- **Done 2026-12-26 (journal 0078, ADR-0068).** 0 wrong kinds in 2.2 billion comparisons. The rewrites use a third, smaller view: one function alone, without the results of calls, because a pass may be given a
  function without its program. The two tables above exist and are checked, but nothing uses them before step 3.
- **Found on the way:** capture-free lambdas gave wrong results with `--mir-opt` (journal 0077). Fixed, because the analysis depends on it.

### Step 3: prototype mixed register code, then decide
- A register holds either a raw number, as today, or a `Value` of unknown kind. Known kinds use today's instructions. Unknown ones call the interpreter's own
  operator functions, so there is one definition of the semantics.
- Scope: array reads, `array_push`, scalar math builtins, and `Any` parameters. In the scratch clone only.
- **Gate:** the PINN `forward` function from `examples/08_pinn_heat_equation.cjcl` and one tensor program, interleaved against today with an A/A control. Below 3x on the first, or any
  slowdown beyond noise on the second: stop, and keep steps 1 and 2.
- I do not know what it will give. 22x is the ceiling for pure arithmetic, and arithmetic on array elements will take the slower generic path.

- **Done 2026-12-26 (journal 0079). The gate is passed: 6.7x** (5.8 to 7.7) on the PINN program; no measurable change on six others. The prototype is in `bench_results/mir_types_step3/prototype.patch.txt`, not in the product. Step 4 has its own design: `docs/program/MIXED-CODE-DESIGN.md`.

### Step 4, only if step 3 passes: build it
A separate design, because it is the largest change here: order of evaluation, errors, call depth, and moving a value on its last use (ADR-0048) must all match the interpreter.

## 6. Questions for the owner

**Answered 2026-12-26: "approve recommended".** Q1 (a), Q2 (a), Q3 yes.

**Changed in part 2026-12-31: "Yes, build it".** A whole number where `f64` or `f32` is declared is an error (journal 0114). All other
declared types stay hints, so Q1 (a) holds for them, and T-1 no longer holds for `f(7) / f(2)`.

- **Q1, annotations.** (a) They stay hints, and are checked at entry where speed needs them. (b) Enforce them: a wrong argument becomes an error. T-2 says that this would break none of the programs
  measured, but it changes the language, and `f(1)` for an `f64` parameter would need a rule. *Recommended: (a). (b) can be decided later and is not needed for speed.*
- **Q2, scope.** (a) Steps 1 to 3, then you decide. (b) Step 1 only: small and cheap. (c) Steps 1 and 2. *Recommended: (a). Kinds without step 3 bring little.*
- **Q3, the gate.** Is 3x on the PINN program the right bar? *Recommended: yes. Less would not pay for a second path that must match the interpreter exactly.*

## 7. Risks

- **A wrong kind is a wrong result,** without an error message. The defence is the check against real values, the fuzzer, and "unknown" as the default.
- **More rewrites can fire,** so an old bug in a rule may show for the first time.
- **`cjcl run` gains nothing by default,** because it uses `cjc-eval`. Only `--mir-opt` profits until you make MIR the default, which is still open.
- **The corpus is this repository:** many tests and demos, few large programs.

## 8. Found on the way, not part of this work

- `cjcl check` does not check the arguments of a call inside `print(...)`: `print(g("hello"))` passes, `let y = g("hello")` is rejected.
- Its message swaps the two types: "expected `String`, found `i64`" when a string was passed for an `i64`.
- It rejects `let a: Any = 4`.
