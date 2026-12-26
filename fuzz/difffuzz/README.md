# cjc-difffuzz

Generates well-typed CJC-Lang programs and checks each one, to the bit. Design:
`docs/program/PHASE2-DESIGN.md`.

- **A:** `cjc-eval`, MIR, `--mir-opt`, `--mir-mono` and MIR with only the e-graph pass (Phase 4) agree.
- **B:** thread counts, throttling and unit order change nothing (`--profile parallel` only).
- **C:** rewriting tensor operations as scalar code, copies or single rows changes nothing (small
  tensors). Data in another order changes no statistic that sorts or ranks (`--profile stats`).
- **D:** NumPy, Julia and R compute the same operations. Written by `cases`, judged by
  `oracles/fuzz.py`.
- **E:** both backward passes, `reforward` and the script builtins give one gradient. PyTorch, JAX, a
  high-precision reference and Scholium judge it. Written by `grad`, judged by `oracles/grad.py`.
- **Register code (Phase 5):** eval, MIR and optimized MIR agree on programs of numeric functions, with and
  without register code, also on errors and the recursion limit. Run by `numeric`; `values` adds arrays,
  tensors, strings, output and functions that cannot be compiled. Known gap: the optimizer deletes an unused
  computation that would have been a type error.

- **Sweep:** `cjc-eval` and MIR agree on every program in the repository, also those inside Rust tests, and on a
  call of every builtin, method and cast. It reads the names from the source code, so it needs no change for a
  new one. `tests/sweep.rs` runs the methods and casts.

```
cargo run --release -p cjc-difffuzz -- run --seed 0 --count 10000 --profile mixed
cargo run --release -p cjc-difffuzz -- show --seed 42
cargo run --release -p cjc-difffuzz -- probe file.cjcl
cargo run --release -p cjc-difffuzz -- numeric --seed 0 --count 2000
cargo run --release -p cjc-difffuzz -- kinds --profile all --seed 0 --count 1000   # inferred kinds against real values
cargo run --release -p cjc-difffuzz -- evolve --seed 0 --count 10000
cargo run --release -p cjc-difffuzz -- sweep .
```

`run` prints one minimized program per distinct disagreement and exits with 1 if there is any.
`--out DIR` also writes the minimized and the original program. In `run`, a program depends only on the seed,
the profile and `--with-gaps`, so `show` with the same three reproduces it.

`evolve` (Phase 6) breeds programs instead: it edits and combines earlier ones that showed a rare kind of
behaviour. A program then depends on all before it, so `show` cannot reproduce it; the same command can. The
search runs in a child process. If a program ends that process or takes longer than `--limit` seconds (60), it is
reported and the search goes on without it. Use both searches: `evolve` is much better at faults that need
several statements to line up, `run` at some that need one rare expression (`docs/journal/0073-breeding-programs.md`).

| File | Holds |
|---|---|
| `src/ast.rs` | Typed programs and their source form. Array lengths and tensor shapes are in the types |
| `src/gen.rs` | Generator, profiles, the list of known gaps |
| `src/stats.rs` | The statistics functions, their arguments and results. A new one needs a line here |
| `src/run.rs` | Runs the executors and schedules, decides whether they agree, names the failure |
| `src/meta.rs` | The rewrites of tier C and their known gaps |
| `src/teach.rs` | One case per operation, with its exact inputs, for the teachers |
| `src/tidy.rs` | Random data-frame chains, for R |
| `src/grad.rs` | Random autodiff graphs and their checks against themselves |
| `src/numeric.rs` | Programs for register code: functions of numbers (`numeric`), and with arrays, tensors and strings (`values`) |
| `src/evolve.rs` | The breeding search: kinds of behaviour, the choice of parents |
| `src/mutate.rs` | Edits of a program, and the repair that makes the result valid |
| `src/supervise.rs` | `evolve`: the child process and the one that watches it |
| `src/archive.rs` | The kinds of programs reached, with the smallest program of each kind |
| `corpus/cells.cjcl` | Those programs, from `archive --profile all --count 12000`. A test runs them |
| `coverage.py` | Lines of each crate that the fuzzer reaches |
| `baseline.py` | Programs until a planted fault is found, and CPU time; what another search must beat |
| `src/shrink.rs` | Makes a failing program small while it still fails the same way |

When a process dies without a report (stack overflow, out of memory), `--trace FILE` keeps the last
program that was started.

## Measuring the fuzzer

```
cargo run --release -p cjc-difffuzz -- archive --profile all --count 12000 --out cells.cjcl
python fuzz/difffuzz/coverage.py --target DIR --out coverage.md
python fuzz/difffuzz/baseline.py EXE --faults stride,cse --out faults.md   # EXE: a build with planted faults
python fuzz/difffuzz/baseline.py EXE --guide rare --faults cse --out bred.md  # the same for `evolve`
python fuzz/difffuzz/baseline.py EXE --cost 20000 --out cost.md            # run it alone
```

`archive` sorts programs into cells: main kind of operation, highest rank, broadcasting, depth and largest
tensor. It does not steer the generator; `evolve` has an archive of its own. Faults to plant:
`bench_results/phase6_fuzz/plant_faults.py`.

## Memory errors

AddressSanitizer works on Windows with the nightly toolchain and the MSVC build tools. Put the folder with
`clang_rt.asan_dynamic-x86_64.dll` on `PATH` first:

```
RUSTFLAGS=-Zsanitizer=address cargo +nightly run --release --target x86_64-pc-windows-msvc -p cjc-difffuzz -- run
```

This is a separate tool from the cargo-fuzz targets in `fuzz/` and the bolero targets in
`tests/bolero_fuzz/`, which feed bytes to single components.
