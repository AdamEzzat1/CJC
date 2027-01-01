# 0114: A whole number is not an `f64`

- **Date:** 2026-12-31
- **Work:** fixes of wrong numbers before the rest of the Run 2 prompt, part 2
- **Claims:** C-138 (new)
- **Decision:** amends ADR-0068 (declared types are hints)
- **Code:** `crates/cjc-types/src/declared.rs`; `check_float` in `cjc-eval` and `cjc-mir-exec`; `MirExprKind::DeclaredFloat`; `Op::NotInt`
- **Tests:** `tests/test_declared_float.rs`

## Problem

`fn half(x: f64) -> f64 { x / 2 }` gave 3 for `half(7)`. No declared type is checked when a program runs, so 7 stayed a whole number, and the division was one of whole numbers. The same happened with `let y: f64 = 7`, a default value, a struct field and a return value. Nothing warned about it.

## Decision

It is an error, and the message says to write `7.0` or `float(..)`. Adam decided this on 2026-12-31. The alternative was to convert 7 to 7.0. That breaks fewer programs, but a whole number beyond 2^53 can change in the conversion, without a message.

**How much it breaks,** counted before the change with a logger in `cjc-eval`: of 237 programs in the repository, 3 probes that show the old behaviour; in the test suite, one file, `fuzz/difffuzz/tests/tier_a.rs`. The logger did not see tests that run only in MIR, and 23 programs were stopped after 12 seconds.

## The change

- **Checked:** parameters (of lambdas and methods too, default values, `...xs: f64`), return values, `let`, `const`, later assignments, struct fields. `f32` is treated the same.
- **The value is looked at first.** Only for a whole number does the executor ask what is declared.
- **Tail calls.** If `f` returns `g(n)` as its last step, the result of `g` is that of `f`. The executors remember the first function in such a chain that promised a float.
- **MIR** has an expression for a checked value, because a `let` in MIR has no type. It is left out where a whole number is impossible: arithmetic gives one only if both sides are. So `s = s + a[i]` keeps the form that the reduction analysis knows.
- **It counts as something that can fail.** Otherwise the optimizer would delete the check of an unused variable, and the optimized program would go on where the other stops.

## Checks

- 29 programs that are refused and 18 that must stay as they were, plus tail calls and unused variables; the same in `cjc-eval`, MIR, specialized MIR and optimized MIR.
- **19 planted mistakes.** At first four went unnoticed. One was a line without effect, which is gone. The other three showed programs that the tests lacked: a whole number out of an array, a compiled function that always returns one, and a compiled function that ends in a call of one that is not compiled. All are noticed now, one of them by the Rust compiler.
- The certificates of `bastion` and `reduce` are renewed; no recorded result changed. The proofs of `reduce` still describe the code: neither the accumulator nor the tree changed.
- **Four existing tests changed.** They passed a whole number for `f64` on purpose, to see what happens to a value of another type. Three files use `i64` with a float instead (`tests/regcode.rs`, `tests/regcode_values.rs`, `tests/test_mir_kinds.rs`); the expected results are the same. The old case in `regcode.rs` stays, and expects the error.
- **The first full run found two side effects.** The cost features of CANA counted the check as a calculation, so its feature hashes changed; the check is not counted now. And every variable that is found by name had grown by 16 or 24 bytes; it is one byte (8 with padding) now.
- Full suite: 13,311 passed, 0 failed, 125 ignored.

## Cost

Release build, Windows 11, 2026-12-31, `ec84488` against this change, alternating runs, same output. The machine was noisy: single rounds differ by up to 40%, so only the medians mean something.

| Program | `cjc-eval` | MIR, `--mir-opt` |
|---|---|---|
| Calls with `f64` or `i64` parameters, loop at the top level | 1.05 to 1.06 | 0.68 to 0.69 |
| Sum over an array at the top level | 0.71 | 0.62 |
| Loop in a function with `let x: f64 = xs[i]` in every step | 1.03 | 1.00 (old / old: 0.96) |
| Loop that calls a function `-> f64` which reads an array | 0.91 | 0.90 (old / old: 0.93) |

Medians of 5 rounds of wall time; the last two in MIR are 9 rounds of CPU time. An earlier build gave 0.85 to 0.87 for the calls in `cjc-eval`, and 1.10 (21 rounds, old / old 1.03) for the loop with `let` in MIR. So differences below about 15% are not shown here, in either direction.

- **Faster:** assigning a variable that is found by name used to store the name again each time.
- **The first version cost 39%** in the loop with `let` in MIR, because the new instruction was missing in the quick path of the register code (`regexec::quick`).

## Limits

- **Not checked:** the elements of an array (`[f64; 3]`), the fields of an enum variant, generic types, a variable that a lambda captured and assigns, a field of a struct from an imported file.
- `i64` still accepts 2.5, and `f64` a text. Only the case that changes numbers silently is checked.
- `cjcl check` does not report a later assignment, or a wrong argument of a lambda.

## Interview version

"A function declared to take a float accepted the integer 7, and dividing by 2 gave 3. I made that an error with a hint. Before changing it I counted how many existing programs relied on it: almost none. Then I made sure that both executors and the optimizer agree, and that the optimizer cannot delete the check."

**Q: Why an error and not a conversion?**
A: Large integers do not fit into a float exactly, so the conversion could change a number silently. That is the kind of bug I was removing.

**Q: How do you keep it cheap?**
A: The value's own tag is tested first, so floats cost one comparison. And the compiler leaves the check out where arithmetic with a float makes an integer impossible.

**Q: What is hard about tail calls here?**
A: The caller is gone when the result arrives. So its promise to return a float has to be carried along the chain.
