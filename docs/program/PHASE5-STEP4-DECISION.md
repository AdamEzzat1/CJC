# Phase 5 step 4: machine code or not

- **Status:** DECIDED 2026-12-24: (a), no machine code now. The owner said to start step 5. Nothing was built.
- **Parent:** `docs/program/PHASE5-DESIGN.md`, step 4
- **Measured:** 2026-12-24 on `7f18108`, release, Windows 11, i7-11390H
- **Evidence:** `bench_results/phase5_step4/`

## 1. The gap that is left

Official baseline rows, time relative to the same Rust program, 7 rounds:

| Program | Before (2026-12-23) | Register code |
|---|---|---|
| float loop, 100,000 iterations | 317x | 19x (17 to 20) |
| `fib(18)` | 537x | 37x (35 to 42) |

## 2. What a simple encoder would reach

I wrote by hand the assembly it would emit, one instruction of register code at a time, with CJC's checks for zero divisors,
`MIN / -1` and call depth. "Slots" keeps every value in memory. "Registers" keeps them where linear scan could put them.
Two runs of 31 rounds; the range covers both.

| Program | Registers, against register code | Slots, against register code | Registers, against Rust |
|---|---|---|---|
| float loop, 1e6 | 16x faster | 7x faster | 1.1x slower |
| `fib(25)` | 17 to 18x faster | 11 to 12x faster | 1.8 to 1.95x slower |
| Collatz below 5,000 | 5x faster | 5x faster | 7x slower |

Rust wins on Collatz because LLVM turns `/ 2` and `% 2` into shifts; the simple encoder divides.

So the encoder would work. These numbers are an upper bound: hand-written, three programs.

## 3. How much CJC code would use it

`regcode::compile` on every `.cjcl` file in the repo, without the fuzzer's:

| Functions | Count |
|---|---|
| all | 346 |
| compiled | 46 (13%), mostly small helpers such as `abs_f` and `sign_of` |
| a parameter or result is not a scalar, or no result type is declared | 236 |
| scalar signature, but the body prints, uses strings, arrays or fields, or calls a builtin | 64 |

Real programs through `cjcl run --mir-opt`, step 3 against the commit before it:

| Program | Old | new/old | old/old |
|---|---|---|---|
| chess demo | 95 ms | 0.96 | 0.96 |
| gradient demo | 22 ms | 1.02 | 1.06 |
| pipeline demo | 22 ms | 0.95 | 0.93 |
| GHZ state | 21 ms | 1.01 | 1.00 |
| MLP benchmark, small | 78 ms | 1.05 | 1.02 |
| PINN heat equation | 2,931 ms | 0.98 | 0.94 |
| `bench_100k` (a `fib` benchmark) | 1,100 ms | 0.15 | 0.99 |

Register code did not make any of the first six measurably faster, so machine code for the same functions would not either.

## 4. What it would cost

- `unsafe` executable memory, with a separate system interface for Windows and for Linux and macOS.
- An x86-64 encoder, and a second one for ARM Macs or the interpreter there. CI runs macOS, but its last run got no machine.
- A fourth execution path that must give the same bits, and that a crash can take down without an error message.

## 5. Question for the owner

- **(a) No machine code now; go on to step 5 (fusion).** Revisit when functions with arrays or builtins can be compiled.
- **(b) Widen register code first** (math builtins, arrays), then decide. Of the 300 functions that are not compiled, 236 are
  held back by their signature, mostly `Any`, so this needs type inference across calls and is a project of its own.
- **(c) Build the encoder now.** 5 to 18 times faster on numeric loops and recursion, for the 13% above.

*Recommended: (a).* The gain is real but almost no program in the repo would see it.

## 6. Found on the way

The thermal-aware planner, on by default with `--mir-opt`, took about half of the chess demo's time: 90 ms with it, 41 ms
with `--no-thermal-aware`. A file with 300 small functions did not finish in 60 s. Fixed the same day, journal 0064.
