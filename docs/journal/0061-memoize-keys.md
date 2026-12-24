# 0061: `@memoize` returned another function's result

- **Date:** 2026-12-24
- **Phase:** found during DAPP Phase 5, while designing a fix for deep recursion (`docs/program/RECURSION-DESIGN.md`)
- **Claim:** C-82
- **Tests:** `tests/test_decorators.rs`, "@memoize must never change a result"

## Problem

`@memoize fn a(n) { n + 1 }` and `@memoize fn b(n) { n + 100 }`: after `a(1)`, `b(1)` returned 2 instead of 101, in both
executors. The cache key was the hash of the arguments only. Looking for other ways the cache could be wrong gave four more:

| Fault | Where | Effect |
|---|---|---|
| The key left out the function | both | wrong result |
| After a tail call into a memoized function, the result was stored under the caller's arguments | MIR | wrong result |
| A memoized function that ended in a tail call was not stored, and `@trace` logged fewer exits | MIR | output differs from eval |
| The key was computed again after the call | both | wrong result if the function changed a map argument |
| An argument that cannot be hashed, such as a function | both | the program crashed |

The cache also survived a function being redefined, which the REPL allows.

## The change

One function, `cjc_snap::memo_key(name, args)`, makes the key for `@memoize` and `memo_call` in both executors. It returns
nothing if an argument cannot be hashed, and that call is not cached. The key is taken before the call. Registering a
function definition clears the cache.

In MIR, a tail call reuses the caller's stack frame, so the caller is gone when the result arrives. `call_function` now
keeps a list of the decorated functions still waiting for a result. A tail call's result is its caller's result, so one
value serves the whole list. Stopping tail calls at decorated functions would have been simpler, but a memoized tail
recursion of 20,000 works today and would then overflow the stack.

**Behaviour that changes:** the wrong results above; `@trace` in MIR logs an exit for each entry, as eval does; the crash
is now an uncached call.

## Verification

12 new tests; 9 failed on the old code. Fuzzer: 10,000 programs, no disagreement, but it does not generate decorators.
`fib(23)` takes the same time as before within noise.

## Not changed

`@memoize` still assumes that the function depends only on its arguments. One that prints, reads a global or changes a map
does so on the first call only.

**Open finding:** a memoized function that returns a map returns the same map every time, because maps are shared handles. If
the caller changes it, later calls see the change: `let x = mk(1); x.insert("b", 2); mk(1).len()` gives 2 instead of 1.
Python's `lru_cache` behaves the same way with a dict. Arrays and tensors are not affected; they copy on write.

## Interview version

**60 seconds.** "My language has a memoize decorator, and two memoized functions called with the same argument shared one
cache entry, so the second returned the first one's answer. The key was a hash of the arguments without the function
name. There were tests, but each used a single memoized function. I fixed the key, then asked how else a cache can be wrong:
the key is taken too late, stored for the wrong call, or outlives the code it came from. All three happened."

**How did tail calls get involved?** A tail call replaces the caller's frame, so when the result comes back the caller
no longer exists to store it. I keep a small list of the callers that still need the value.

**Why not hash the function's code instead of its name?** A name is unique within a program here. The code could change
only through a redefinition, and then clearing the cache is simpler and also covers functions it calls.

**What would you test next time?** Two of everything: two functions, two argument types, two executors.
