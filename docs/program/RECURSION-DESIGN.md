# Design: recursion that stops with an error instead of crashing

- **Status:** APPROVED 2026-12-24 with the recommended answers: Q1 (a), Q2 (a). Q3 is done (journal 0061).
- **Result:** journal 0062, ADR-0064, claim C-83.
- **Files it would change:** `cjc-eval`, `cjc-mir-exec`, `cjc-cli/src/lib.rs`, `cjc-diag/explanations/E8003.md`

## 1. The problem, measured

Windows gives the main thread 1 MB. Deepest call that works for `if n == 0 { 0 } else { 1 + down(n - 1) }`:

| Build | eval | MIR |
|---|---|---|
| release | 111 | 105 |
| debug | 6 | 6 |

Beyond that the process aborts. `E8003 "stack overflow"` exists and its page promises that "the runtime halts
deterministically", but no code raises it.

**Cause.** One level passes through about ten interpreter functions, and their stack frames add up: about 9.3 KB in eval
and 9.7 KB in MIR (release, read from the compiler's assembly), which predicts the depths above. In debug builds
`dispatch_call` alone takes 55-58 KB, because it holds the locals of every builtin and every user call goes through it.

**A second gap.** MIR turns tail calls into a loop and eval does not. `fn t(n: i64) -> i64 { if n == 0 { 7 } else { t(n - 1) } }`
with 100,000 returns 7 in MIR and crashes in eval, the default for `cjcl run`.

## 2. Prototype results

In a scratch copy: builtins moved out of `dispatch_call` into their own function, and the CLI run on a thread whose
stack size can be set. Five shapes of recursion, both executors:

| Build | Stack per call, 64 MB stack | Needed for 10,000 calls (worst shape) |
|---|---|---|
| release | 4.4 to 14.8 KB | 148 MB |
| debug | 31 to 161 KB | 1.6 GB |

- The move alone raises the depth by 15-18% in release and doubles it in debug.
- With it and a 1 GB stack, `fib(21)` plus 60,000 builtin calls took 0.87x the time in both executors (old against itself:
  1.00 and 0.99; 11 rounds, noisy machine).
- A 1 GB stack is address space; memory is used only as the stack is touched. Checked on Windows only.

## 3. Proposal

1. **One limit in both executors: 10,000 nested calls.** The next one fails with `E8003` and names the function. It is a
   count, not a check of free stack, so the same program stops at the same call on every machine.
2. **The CLI runs on a thread with a 1 GB stack**, so the limit is reached before the stack ends. Everything runs on that
   one thread, so thread-local state (tape, graphs, trace collector, thread policy) behaves as before. If the thread cannot
   be created, the main thread is used.
3. **Builtins move out of `dispatch_call`** in both executors.
4. **eval gets MIR's tail calls**, with the same definition of tail position. Without this, a long tail recursion would work
   in MIR and hit the limit in eval.

### What it does not promise
- A function with a very deeply nested expression around its recursive call can use more than 100 KB per call and still
  overflow first.
- Debug builds overflow at about 6,000 calls for the worst shape measured.
- Programs that embed an executor on a small thread can still overflow. The limit can be set on the executor, and the
  CLI's thread helper is public.

## 4. Rejected

- **Bigger stack only.** The crash moves; it does not go away.
- **Limit only.** On 1 MB it would have to be about 60.
- **Check the free stack.** The stopping point would depend on the machine and the build.
- **Make the frames much smaller.** Splitting `eval_expr` might gain a few times, not the hundred that is needed.

## 5. Questions for the owner

- **Q1, the limit.** (a) 10,000, the number proposed for compiled functions in step 3, so all three paths would agree.
  (b) 1,000, like Python; debug builds would be safe too. *Recommended: (a).*
- **Q2, tail calls in eval.** (a) Add them. (b) Leave them out and document the difference. *Recommended: (a).*
- **Q3, wrong results from decorators.** Found while checking Q2. **Answered 2026-12-24: "Fix memoize first".** Done in
  journal 0061. MIR keeps its tail calls for decorated functions, so eval's can work the same way.

## 6. Checks

Depth 10,000 works and 10,001 gives `E8003`, for each shape, in eval, MIR and optimized MIR; mutual recursion; closures
called from `array_map`; an executor still works after the error; tail recursion of 100,000 in all three;
`tests/test_decorators.rs`. Then the full suite, the fuzzer, and timing against today's build.
