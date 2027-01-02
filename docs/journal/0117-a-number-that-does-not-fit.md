# 0117: A number that does not fit is an error

- **Date:** 2027-01-01
- **Work:** fixes of wrong numbers before the rest of the Run 2 prompt, part 5, decided by Adam ("Yes, an error")
- **Claims:** C-141 (new), C-73 and C-117 (changed)
- **Code:** `binop_int` in `crates/cjc-eval/src/lib.rs` and `crates/cjc-mir-exec/src/lib.rs`, `crates/cjc-mir-exec/src/regexec.rs`, `crates/cjc-mir/src/optimize.rs`, `egraph_pass.rs`, `ssa_optimize.rs`, `crates/cjc-data/src/lib.rs`
- **Tests:** `tests/test_integer_overflow.rs`

## Problem

`9223372036854775807 + 1` gave -9223372036854775808, and `65536 ** 5` gave 0. The program went on with a number that has nothing to do with the right one.

## The change

- **Error E8006, "integer overflow",** for `+`, `-`, `*`, `**`, `-x` and `/` on whole numbers, `abs`, `sum`, and `+ - * /` on whole-number columns of data frames.
- **`wrapping_add`, `wrapping_sub`, `wrapping_mul`** for programs that want to wrap, such as hash functions.
- **`sum` fails only if the total does not fit.** It adds with 128 bits, so a partial sum may be too large, and the order of the numbers still does not matter.
- `0 ** -1` has no value and gave the largest whole number. It is the same error now.
- Unchanged: shifts drop the bits that leave the number, and `i64::MIN % -1` is 0, which is right.

## The optimizer was the larger part

Arithmetic that cannot fail may be moved, dropped or calculated early. That held for whole-number `+`, `-` and `*`, and no longer does:

| where | before | now |
|---|---|---|
| constant folding (two copies) | calculated the wrapped number | leaves an overflow in the program, so it fails when it runs |
| `x * 0 -> 0` | x could be a sum | x is a variable or a literal, or literals whose result fits |
| `-(-x) -> x` | whole numbers and floats | floats only: `-x` fails for the smallest whole number |
| unused `let y = a + b` | deleted | kept, unless one side is known not to be a whole number |
| unused `let p = (i, i * 2)` | deleted | the tuple is deleted, `i * 2` stays |
| `let k = a + b` in a loop | moved before the loop | moved, but only calculated if the loop runs |

The row about the loop matters most: without it, `--mir-opt` would report an overflow for a loop that never runs.

`x * 2 -> x + x` may stay, because both overflow for the same x. But then the message must not name the operator, so it is the same for all.

**The rules are proved again.** The Z3 model in `oracles/rule_cert.py` has the new error. It proves the 30 remaining forms of the `egraph` rules and refutes 31 wrong ones, five of them new. I ran the rule search of journal 0074 again with the new arithmetic. Of its 181 proved rules exactly two are gone: `-(-x) -> x` and `x << 1 -> x + x`.

## What it costs

Old and new program, alternating; ratio of the times, above 1 is slower:

| program | `cjc-eval` | MIR | `--mir-opt` |
|---|---|---|---|
| whole-number loop | 0.91 | 1.08 | |
| counting primes | 1.01 | 1.00 | 0.96 |
| loop at the top level | 1.02 | 1.08 | |
| float loop | | 1.00 | 0.97 |
| `sum` of 100,000 Ints | | 1.20 | |

The times scatter by 20 to 40%. So I measured the rows with 1.08 and 1.20 again with processor time, 15 pairs each: 0.93, 1.00 and 0.97. **No slowdown that I can measure** in these.

Columns of data frames: the first version checked every row and took 3 times as long for the arithmetic alone. Now there is one flag for the whole column, and the failing row is only looked for if it is set: 2.1 instead of 1.9 ms for a million rows.

**One kind of program does get slower:** loops with unused arrays or tuples, when every pass runs (`--mir-mono`). My first version kept the whole line, and such a loop took 0.99 s instead of 0.055 s, 18 times as long. None of my speed programs had one; a test of CANA found it. Now only the arithmetic stays, and it takes 0.066 s, a fifth more than before. `--mir-opt` does not pick that pass for this loop and takes 1 s before and after.

## What needed the wrapping

The suite and a run of all 206 `.cjcl` files found these. Everything else prints the same as before, except measured times.

- **Three programs wrapped on purpose** and use `wrapping_*` now: the hash in `demos/state_space_chess/demo.cjcl` and the random numbers in `examples/08_pinn_heat_equation.cjcl` and `jupyter/examples/pinn_burgers.cjcl`. Their output is the same as before, byte for byte. No test runs the two examples, so only the run of all files showed it. `docs/audit/repros/fold_vs_runtime.cjcl` records the old behaviour and stays as it is.
- **The six "selector wins" of CANA are gone** (`docs/cana/PHASE_D_DIAGNOSTICS.md`). They came from deleting unused `i + 1` and `i * 2`. The model counts statements, and its ratio goes from 0.499 to 0.992. I left the recorded data and the heads trained on it as they are.
- **The program generator** of the differential fuzzer uses very large numbers. 11 to 15% of its programs now stop at an overflow. The executors are still compared on them, but what comes after the overflow is not tested. I wrote the saved programs again with the documented command: 245 kinds, as before, and no disagreement in 12,000 programs.

## Tests that changed

Besides the two in the section above (the CANA win, and the teachers' cases, which skip programs that overflow), six tests required the old behaviour and now require the new one: two for `i64::MIN / -1` and one for `-i64::MIN` in `test_int_arith_edge_parity.rs`, `cf_wrapping_overflow` in the optimizer tests, one row in `test_equality_and_sum.rs`, and the edge cases of data-frame columns. In `owner_decisions.rs` the power tests lost their wrapped values and compare with checked multiplication. The record of Scholium for the whole-number form of `-(-x)` is taken out of `tests/refs/rewrite_certificates.jsonl`, since its model wraps. The tests of the `egraph` rules and of the rule search follow the changed rules.

## Checks

35 planted mistakes, all caught. At first 10 were not. Two of them because `--mir-opt` follows a cost model that skips passes for small functions, and my programs never reached the code. The test now also runs every pass alone, and after constant folding.

Full suite: 13,335 passed, 0 failed, 125 ignored.

## Left open

- `int(1e300)` gives the largest whole number and `int(NaN)` gives 0, without an error. That is a conversion and not arithmetic, so it was not part of this decision.
- With `--mir-opt`, if a loop has two calculations that both fail, the other one may be reported.
- `agg_sum_i64` in `cjc-data` still wraps. Nothing calls it.

## Interview version

**60 seconds:** "Whole numbers in my language wrapped around: the largest plus one was the smallest. Making that an error takes three lines in the interpreter. The work was in the optimizer. It had learned that addition cannot fail, so it deleted unused sums, moved them out of loops and turned x times zero into zero. Once addition can fail, each of these can hide an error, or report one the program does not have. I went through every rule, gave the solver that checks them the new error, and ran my rule search again. It lost exactly the two rules that only hold with wrapping."

**Q: Why not just wrap, like Java?**
The language is for numerical work that can be checked. A wrapped number looks like any other number. Rust stops in debug builds and wraps in release builds; here there is only one behaviour. If you need wrapping, `wrapping_mul` says so in the program.

**Q: Why is `sum([largest, 1, -1])` not an error?**
Because the total fits. If a partial sum could fail, the result would depend on the order, and `sum` promises that it does not.

**Q: What does the check cost?**
In ordinary loops, nothing I could measure. The processor sets a flag when an addition overflows, and the branch on it is always predicted. In the column loop it did matter, because a loop that can stop at every row cannot be vectorized.
