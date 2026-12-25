---
title: "ADR-0064: Counted Recursion Limit"
tags: [adr, determinism, runtime, interpreter]
status: Accepted
date: 2026-12-24
---

# ADR-0064: Counted Recursion Limit

- **Status:** Accepted (2026-12-24)
- **Crates:** `cjc-runtime` (`src/call_stack.rs`), `cjc-eval` and `cjc-mir-exec` (`call_function`), `cjc-cli` (`cli_main`)
- **Plan:** `docs/program/RECURSION-DESIGN.md`
- **Related:** [[Determinism Contract]]
- **Tests:** `tests/recursion_limit.rs`

## Context

Recursion aborted the process beyond 111 nested calls in eval and 105 in MIR (release, 1 MB main thread on Windows). `E8003`
was documented and never raised. MIR ran tail calls as loops and eval did not.

## Options considered

- **A bigger stack only.** The crash moves; it does not go away.
- **A limit only.** On 1 MB it would have to be about 60.
- **Check the free stack.** The stopping point would depend on the machine and the build.
- **1,000 calls, like Python.** Safe in debug builds too, but lower than programs need without a benefit in release.

## Decision

### D1: At most 10,000 calls are nested, in every executor
The next call fails with `E8003`. It is a count, so a program stops at the same call on every machine.

### D2: `cjcl` runs on a thread with a 1 GB stack
The limit is reached first: ordinary code uses 5 to 16 KB per call in release. If the thread cannot be created, the main
thread is used. `with_deep_stack` is public for programs that embed an executor.

### D3: Tail calls do not count, and both executors agree on what they are
A tail call is a direct call, by name, to a user function in the function's result (through `if`, `match`, blocks and pipes)
or in `return f(..)`. eval got MIR's rule.

**Owner decision (2026-12-24):** "Approve recommended for the recursion design": D1 with 10,000, and tail calls in eval.

## Measured cost

`cjcl run`, release, Windows 11, 2026-12-24, against `8d658e8`, interleaved. 41 rounds; the last row 11.

| Program | eval, new/old | MIR, new/old |
|---|---|---|
| `fib(22)` | 1.00 | 0.97 |
| 60,000 builtin calls | 1.00 | 0.99 |
| empty program | 1.04 | 1.03 |
| 1,000 tail recursions of 40 | 0.64 | 1.04 |

Old against itself gave 0.95 to 1.04 in the 41-round rows and 0.89 to 1.03 in the last, so only the gain for tail calls in
eval is outside the noise.

## Consequences

- A new executor, such as the register code of Phase 5 step 3, must count calls the same way.
- Changing the limit or the tail rule changes which programs fail; it needs a new decision.
- Debug builds overflow at about 6,000 calls for the worst shape measured.

## Verification

- 8 tests. In release, 10,000 nested calls work and 10,001 give `E8003` for five shapes of recursion, in eval, MIR and
  optimized MIR. Debug builds check the same with a limit of 50, and one shape at 10,000. Tail calls of 30,000 in eight
  forms, calls that only look like tail calls, and argument order.
- Fuzzer: 10,000 programs, no disagreement. They contain few recursive functions.
- Full suite: 12,923 passed, 0 failed, 125 ignored.
