# 0062: deep recursion stops with an error instead of a crash

- **Date:** 2026-12-24
- **Phase:** found while designing DAPP Phase 5 step 3; design in `docs/program/RECURSION-DESIGN.md`
- **Claim:** C-83. **Decision:** ADR-0064
- **Tests:** `tests/recursion_limit.rs`

## Problem

`1 + down(n - 1)` aborted the process beyond 111 nested calls in eval and 105 in MIR (release, Windows). The error code
for it, `E8003`, existed and was documented, but nothing raised it. A tail recursion of 100,000 worked in MIR and crashed in
eval, the default for `cjcl run`.

## The change

- Both executors count nested calls. Call 10,001 fails with `E8003` and names the function. An executor's limit can be
  changed with `set_max_call_depth`.
- `cjc_runtime::call_stack::with_deep_stack` runs a closure on a thread with a 1 GB stack. The CLI runs everything in it.
- The builtins moved out of `dispatch_call`. In debug builds that function took 55 to 58 KB of stack for every user call.
- eval now runs tail calls in a loop, with MIR's definition of tail position: the function's result, through `if`, `match`
  and blocks, and `return f(..)`. `x |> f` counts as a call.

**Behaviour that changes:** programs that crashed now work or give `E8003`. No result of a program that worked changes.

## Verification

- 8 tests. In release, 10,000 nested calls work and 10,001 give `E8003` for five shapes of recursion, in eval, MIR and
  optimized MIR. Debug builds check the same with a limit of 50, and one shape at 10,000. Tail calls of 30,000 in eight
  forms, calls that only look like tail calls, and argument order.
- Fuzzer: 10,000 programs, no disagreement. They contain few recursive functions.
- Full suite: 12,923 passed, 0 failed, 125 ignored.
- Speed against the commit before, 41 interleaved rounds on `cjcl run`, median ratio (old against itself 0.95 to 1.04):
  `fib(22)` 1.00 in eval and 0.97 in MIR; 60,000 builtin calls 1.00 and 0.99; an empty program 1.04 and 1.03, under
  1 ms. Tail calls in eval take 0.64x the time (11 rounds). Single rounds varied by up to a factor of two.

## Limits

- A debug build needs about ten times the stack and overflows at about 6,000 calls for the worst shape measured.
- A program that embeds an executor on a small thread can still overflow it.
- Measured on Windows only; the stack is reserved, not used, until the recursion reaches it.

## Interview version

**60 seconds.** "My interpreter crashed at about 105 nested calls. Each call in the language went through about ten Rust
functions, close to 10 KB of stack, and Windows gives the main thread 1 MB. A bigger stack alone only moves the crash,
and a limit alone would have had to be about 60. So I did both: a thread with a large stack, and a limit of 10,000
calls that is reached first. The limit is a count, not a check of free memory, because the language promises that a
program behaves the same on every machine."

**Why add tail calls to one interpreter?** The two interpreters must agree. One already ran tail calls as loops, so a long
tail recursion would have finished in one and hit the limit in the other.

**How does a tail call work in a tree walker?** The call is not made. Its name and evaluated arguments are returned as a
special error, which unwinds to the function boundary, and a loop there runs the next function.

**Why not make the frames smaller?** The locals of every builtin sat in one function that each call passed through; moving
them out helped 15% in release. A hundredfold needs a different design, which is what the register code is.
