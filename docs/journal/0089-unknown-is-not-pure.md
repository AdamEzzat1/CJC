# 0089: Unknown is not pure

- **Date:** 2026-12-27
- **Work:** Run 2 ecosystem prompt, Phase 0, EFF-1
- **Claims:** C-111
- **Code:** `crates/cjc-types/src/effect_registry.rs` (`OTHER_BUILTINS`, `effects_of`), `crates/cjc-types/src/lib.rs` (`check_effect_annotation`, `q_sig`)
- **Tests:** `tests/test_effect_registry_complete.rs`

## Problem

A function can promise its effects: `fn f() / pure`. The type checker compares the promise with the effects of the builtins that the function calls. It skipped a builtin that it did not know, so a pure function could read an environment variable.

The audit counted 176 unknown builtins of 436. That is right for the dispatcher in `cjc-runtime`, but programs reach ten more dispatch functions. In all, 782 builtins can be called and 466 were unknown, among them every `grad_graph_*`, `abng_*` and `state_space_*` function. For the quantum functions the type checker had its own entry, always `alloc`, also for the 21 functions that change their argument.

`is_nondeterministic` answered "no" for unknown names. Nothing calls it except tests.

## The change

- All 466 have effects now. Where I was not sure, an entry has a flag too many, never one too few.
- `is_nondeterministic` answers "yes" for a name that nobody knows.
- The new entries are in a second table. An entry in the old table also means "allowed in `@nogc`" and "does not keep its arguments". Nobody has checked that for the 466, and some are left out on purpose. So the `@nogc` check and the escape analysis see the old table only and behave as before.
- The user's own functions are asked first, because they win at run time. Method calls are not checked against the new table, because the type of the receiver is not known.

**This changes behaviour:** `cjcl check` reports E4002 for annotated functions that it used to accept. Functions without an annotation, and running a program, do not change.

**Rejected:** one table for everything. It would allow hundreds of unchecked functions in `@nogc` code. **Rejected:** treating every unknown name as an effect. A parameter that holds a function is also an unknown name.

## Checks

- The completeness test reads the names from the source of the eleven dispatch functions, so a new builtin without an entry fails. Another test fails if an executor calls a dispatcher that is not on the list. A separate count with a Python script gave the same 782.
- 8 of 8 planted mistakes are caught. One turns the new table off, which is the old behaviour: 4 of 7 tests fail.
- The flags for files, environment, clock, and changes in place come from a search through the code of all dispatch functions. The other entries were sorted by reading names and a sample of the code. No test can prove that a flag is right.
- Full suite: 13,136 passed, 0 failed, 125 ignored.

## Found, not changed

- **A function without an annotation counts as pure.** `fn f() / pure { helper() }` is accepted when `helper` prints.
- **`cjcl check` does not know a function that is used as a value.** `array_map(a, show)` gives E0106, "undefined variable `show`", although the program runs.
- `bisect` has an entry in the dispatcher but no executor implements it.

## Interview version

"Our type checker lets you mark a function as pure. For builtins it looked up the effects in a table, and if the builtin was not in the table, it said nothing. More than half were not in the table. I added all of them, and a test that reads the real dispatch code and fails when one is missing."

**Q: Why does the test read source code?**
A: The problem was a list that nobody kept up to date. A second list would have the same problem. The match arms are the truth: a name that is not there cannot be called.

**Q: Why two tables?**
A: The first table makes three promises at once. I could stand behind one of them for the new entries. A second table says exactly that.

**Q: Is the effect check sound now?**
A: No. A user function without an annotation still counts as pure. That needs effects to be worked out through the call graph, which is a language decision.
