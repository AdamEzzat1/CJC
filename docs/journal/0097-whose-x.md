# 0097: Whose `x`?

- **Date:** 2026-12-27
- **Work:** Run 2 ecosystem prompt, Phase 0; found while building journal 0096
- **Claim:** C-122
- **Code:** `CallScopes`, `lookup`, `visible_mut` in `crates/cjc-eval/src/lib.rs`
- **Tests:** `tests/test_function_scopes.rs`

## Problem

```
let x = 1;
fn g() -> Any { x }
fn f(x: Any) -> Any { let r = g(); r }
print(f(5));
```

`cjcl run` printed 5. The right answer is 1, and MIR gave it. `g` could also *write* the local variables of `f`. There was no message.

`cjc-eval` keeps one stack of scopes for all running functions and searched it from the top to the bottom. So a function saw the variables of every function that was waiting for it.

**It depended on the position of the call.** `fn f(x: Any) -> Any { g() }` gave 1, because a tail call drops the caller's scope first. Moving a call to the end of a function changed the result.

## The change

A running function sees its own scopes, then those of the top level. `CallScopes` holds the two borders. Reading, writing, writing a part, and the builtins that write in place all use it.

**Changes for programs:** a function that read or wrote a variable of its caller now uses the top-level variable, or reports "undefined variable". The 34 shipped programs that were compared print the same.

## Checks

- 17 programs by hand: reading, writing, parts, default arguments, functions as values, closures, recursion, tail calls. 4 programs with undefined names.
- 400 random programs in which four functions call each other and reuse the names `x`, `y` and `a`. `cjc-eval`, MIR and `--mir-opt` agree.
- 7 planted mistakes, all caught, one after a test was added.
- Full suite, with journals 0096 and 0097 together: 13184 passed, 0 failed, 125 ignored.

## Found, not changed

- **Blocks at the top level:** `let x = 1; if true { let x = 2; g(); }`. Here `g` sees 2, in both executors. By the same reasoning it should be 1.

## Interview version

"A function could see the local variables of whoever called it. That is called dynamic scope, and almost no language wants it. The cause was one shared stack of scopes that was searched to the end. Now each call knows where its own scopes begin."

**Q: Why did nobody notice?**
A: It needs a function that uses a top-level name and a caller that has a local variable of the same name. The second executor was right, but the comparisons between the two had no such program.

**Q: How did you find it?**
A: The rule before this one needed the words "a local variable of the running function". To write that down in code, I had to ask where the running function begins, and there was no answer in the code.

**Q: Why did the first experiment say that there was no bug?**
A: The call was the last thing in the function. Such calls replace the caller, so its variables were gone.
