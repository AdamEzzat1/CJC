# 0095: Whose `mean`?

- **Date:** 2026-12-27
- **Work:** Run 2 ecosystem prompt, Phase 0; found while making `col` a normal name (journal 0092)
- **ADR:** ADR-0070, amendment of 2026-12-27
- **Claim:** C-120
- **Code:** `crates/cjc-module/src/resolve.rs`
- **Tests:** `tests/test_library_imports.rs`

## Problem

A library had `pub fn avg(a: Any) -> Any { mean(a) }`. If the main file had its own `fn mean`, the library's average of `[1.0, 2.0]` was whatever that function returned. There was no message.

Functions of a library get a prefix, such as `stats::avg`. Functions of the main file have none. User functions win over builtins, so a bare `mean` in the main file won everywhere.

## The change

The resolver goes through the modules in the order of their imports, the main file last. It remembers which builtins the other modules use. A function of the main file with one of these names becomes `main::mean`, and the uses in the main file follow.

It is one change for both executors, because names are settled before either of them runs.

**Rejected:** a prefix for every function of the main file. It is simpler, but it changes the names in all messages.

**Changes for programs:** a library that relied on the main file to replace a builtin gets the builtin now.

## Checks

- Calls, values, closures, pipes, recursion, default arguments, code that a library runs at its start, and `vizor` functions, in `cjc-eval` and MIR.
- 6 planted mistakes, all caught, one after a test was added.
- Full suite: 13177 passed, 0 failed, 125 ignored.

## Found, not changed

- **A library finds other functions of the main file too**, without an import. This is the same leak, but closing it breaks programs that work by accident. A test records the present state.
- **Variables:** with `let sum = |a: Any| 7;` in the main file, a library's `sum` calls it. Top-level variables are shared between modules (open in ADR-0070).
- **The executors disagree about a local variable with a builtin's name.** With `fn f(mean: Any) { mean([1.0]) }` and a function as argument, `cjc-eval` calls the builtin and MIR the argument. With a number as argument, MIR reports an error. At the top level both call the builtin.
- **Decorators written in CJC-Lang do nothing**, in both executors, without a message.

## Interview version

"If your program had its own function called mean, every library you imported used your mean instead of the built-in one. Library functions had a prefix, but functions of the main file did not. I give a main-file function its full name when a library uses the builtin of the same name."

**Q: Why not always use the full name?**
A: Names appear in error messages. Most programs have no conflict, and they should not see `main::` everywhere.

**Q: Why does the order of the modules matter?**
A: To know whether there is a conflict, all libraries must have been looked at. The main file imports the others, so it always comes last.

**Q: Why not let builtins always win?**
A: Then a new builtin would silently change programs that already have a function of that name.
