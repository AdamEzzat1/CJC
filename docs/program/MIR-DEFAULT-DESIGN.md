# Which executor `cjcl run` should use

- **Date:** 2026-12-26
- **Status:** approved by Adam on 2026-12-26 with all recommendations. Step 1 is done (journal 0082)
- **Follows:** `MIXED-CODE-DESIGN.md` Q4 ("decide on MIR as default after 4b")
- **Evidence:** `bench_results/mir_default_design/`. Base: `94aa49a`

## 1. Recommendation

`cjcl run` should use the MIR executor with register code, **without the optimizer**. That is a third choice beside today's default (`cjc-eval`) and `--mir-opt`.

- It is as fast as `--mir-opt`: the speed now comes from register code, not from the optimizer.
- It does not have the known faults of the optimizer, which may delete a calculation that would have failed.
- `cjcl run --multi-file` already runs this way.

First the few differences between the executors are closed. The old one stays available with `--eval`.

## 2. How `cjcl` chooses today

| Command | Executor |
|---|---|
| `run` | `cjc-eval` |
| `run --mir-opt` | MIR, optimizer with a plan by CANA |
| `run --multi-file` | MIR, no optimizer |
| `eval`, the REPL, `test`, `trace`, `forge`, `gc`, `precision` | `cjc-eval` |
| `parity`, `proof`, `lock`, `ci`, `bench`, `mem` | both |

## 3. Speed

From parsing to the end, minimum of 3 or 9 interleaved runs, in ms, release build without LTO:

| Program | `cjc-eval` | plain MIR | `--mir-opt` |
|---|---|---|---|
| numeric loop | 10,244 | 588 | 598 |
| `fib(32)` | 14,809 | 182 | 196 |
| `08_pinn_heat_equation` | 2,712 | 195 | 195 |
| sum over an array | 1,204 | 95 | 95 |
| `06_reinforcement_learning` | 64 | 14 | 14 |
| `01_mlp_xor` | 44 | 30 | 31 |
| `bench_transformer_throughput` | 1,953 | 1,924 | 2,175 |
| `bench_gc_boundary` | 113 | **122** | 133 |
| `05_transformer_attention` | 0.5 | **0.7** | 1.0 |
| `01_hello_world` | 0.13 | **0.22** | 0.25 |

Plain MIR loses about 0.1 to 0.2 ms at the start, and 8% on `bench_gc_boundary`. Peak memory for an array of 200,000 pairs: 62 MB, `cjc-eval` 182 MB (measured with `--mir-opt`).

## 4. What differs

Compared: result, printed output, error text and, for whole files, the exit code.

| What was run | Programs | Different |
|---|---|---|
| Programs of the repository, `--mir-opt` through the command line | 218 (17 print timings) | 1 |
| The same, plain MIR | 219 (17 print timings) | 1 |
| Programs inside the Rust tests, plain MIR | 3,250 (1 prints timings) | 10 |
| Every name found of a builtin or method, with several arguments, plain MIR | 29,723 calls | 147 |
| Every method, on 27 kinds of receiver, plain MIR | 30,780 calls | 180 |

**D-1. `x as bool` does nothing in MIR.** `0 as bool` prints `0`, not `false`. A wrong result. The cause is in the lowering (`crates/cjc-hir/src/lib.rs:1934`).

**D-2. 20 methods that `cjc-eval` lacks.** Programs that use them fail today and would work:
- options and results: `unwrap`, `unwrap_or`, `is_some`, `is_none`, `is_ok`, `is_err`, `map`, `and_then`
- texts: `trim`, `split`, `contains`, `starts_with`, `ends_with`, `to_upper`, `to_uppercase`, `to_lower`, `to_lowercase`
- arrays: `first`, `last`, `is_empty`

**D-3. Error texts.** Casts that fail (`"5" as i64`) and eight `pinn_train_*` functions with the wrong number of arguments. A program that calls `__main`, the internal name of the top level in MIR, also gets another error. Both executors fail, with other words.

**D-4. Only with the optimizer:** `let b = a;` without an `a`, or `let dead = p * 2.0;` with a text in `p`, is no error if the result is not used. Plain MIR does not do this.

**Found later, in step 1:** a program's own function `float`, `int` or `to_string` replaced the cast in MIR, and a printed lambda had another name in each executor.

Nothing else was found. Same seed, same random numbers; `--format`, `--time` and `--seed` work alike.

**Not compared:** 78 programs that may write files (a small one written for this gave the same), 6 slow PINN programs, 2 endless loops, and builtins that need special arguments, for which only the error was compared.

## 5. Plan

### Step 1: close the differences
- D-1: a cast to `bool` that does what `cjc-eval` does, in every executor.
- D-2: the 20 missing methods in `cjc-eval`. One shared function, so that they cannot drift apart.
- D-3: the same words for the same error.
- The comparison of section 4 becomes a tool of the repository, and a smaller part of it a test.
- **Gate:** no difference left in the rows of section 4, except where time is printed.

### Step 2: switch
- `run` uses plain MIR; `--eval` selects the old executor. `--mir-opt` stays as it is.
- `cjcl eval` and `cjcl test` switch too, so that a test runs what `run` runs.
- **Gate:** the same output, errors and exit codes for all programs before and after; full suite; no program slower by more than 10% and 1 ms, except where section 3 already says so.

Each step ends with a stop, a journal entry, planted mistakes and the full suite. Step 2 needs an ADR.

### Later, not part of this
The REPL (it lists variables, for which MIR has no function yet), and `trace`, `forge`, `gc`, `precision`. The optimizer: whether it still earns its place is a question of its own, because it brings almost no speed in these programs.

## 6. Questions for Adam

- **Q1, the default.** (a) plain MIR, (b) `--mir-opt`, (c) keep `cjc-eval`. *Recommended: (a). It is as fast as (b), without D-4.*
- **Q2, the way back.** A flag `--eval`? *Recommended: yes. If a program behaves differently, that is the first thing to try.*
- **Q3, scope.** `run`, `eval` and `test` together, or only `run`? *Recommended: together.*
- **Q4, the methods of D-2.** Add them to `cjc-eval`? *Recommended: yes. The project's rule is that both executors agree, and `cjc-eval` stays the reference that MIR is compared with.*

## 7. Risks

- **A fault of MIR reaches everyone.** Against this: the comparisons above, about 150,000 fuzz runs per step, `--eval`, and `cjcl parity`.
- **The reference is used less.** Today every `cjcl run` tests `cjc-eval`. Afterwards only the tests and the fuzzer do; they must keep comparing both.
- **Small programs start later,** by about 0.1 ms.

## 8. Found, not part of this

- `cjcl run --format json` and `--format csv` print the output twice: once plain while the program runs, then in the format. JSON readers will fail on it. Both executors.
