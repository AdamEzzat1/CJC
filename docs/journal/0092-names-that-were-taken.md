# 0092: Names that were taken

- **Date:** 2026-12-27
- **Work:** Run 2 ecosystem prompt, Phase 0, core blockers 4 (Vizor) and 7 (`col`)
- **Design:** `docs/program/CORE-BLOCKERS-DESIGN.md`, parts 1 and 4 (approved); ADR-0070, amendment
- **Claims:** C-114, C-115
- **Code:** `cjc-parser` (`col_is_a_name`), `cjc-module/src/resolve.rs`, `cjc_vizor::dispatch::BUILTINS`
- **Tests:** `tests/test_col_name.rs`, `tests/test_library_imports.rs`

## Problem

**`col`** was a keyword for one form, `col("price")`. So no program could write `let col = 2`, although `row` was fine.

**Vizor** worked in one file but not with `--multi-file`. Those functions never switched the library on, so `vizor_plot` was undefined even after `import vizor`.

## The change

**`col`** is now an identifier. The parser still turns `col("price")` into a column, except in a file that uses `col` in any other way. There it is a normal call. The normal rules then decide: the program's own function wins, otherwise the builtin gives the same column as before. An imported `col` and the REPL need one extra check each, because the parser sees one file or one line.

**Vizor** goes through the module resolver like a library in a file. The resolver knows its 12 function names. So aliases, `pub import` and the import of one function work without extra rules, and a module without the import gets an error with the fix.

**Rejected for `col`:** always a call. An existing test expects the column node, and the node keeps its type in `cjcl check`. **Rejected for Vizor:** switch it on for the whole program. A module without the import would work or fail depending on who uses it.

## Checks

- Every test program runs in both executors, the `col` programs also with `--mir-opt`.
- 66 runs of the example and data programs print the same as before the change.
- 13 planted mistakes: 12 were caught at once, the last one after a test was added (`price("x")` must not become a column).
- Full suite: 13,157 passed, 0 failed, 125 ignored. One test was added after the suite had started and passes on its own.

## Found, not changed

- **The main file can replace a builtin inside a library.** With `fn mean` in the main file, a library that calls `mean` gets that function: 7 instead of 1.5. The main file's functions keep their bare names. A new builtin `sum` would make this more common.
- **The executors disagree on a parameter with a builtin's name.** In `fn f(mean: Any) -> Any { mean([1.0]) }`, called with a lambda, `cjc-eval` runs the builtin and MIR runs the lambda.
- After `import vizor as v` in a single file, `v.vizor_plot` is still undefined.

## Interview version

"Two names were a problem for library authors. `col` was a keyword because of one data function, so nobody could have a variable `col`. And the plotting library did not work when a program had several files. I made `col` a normal name and let the plotting library follow the same import rules as every other module."

**Q: How can `col` be a normal name if `col("price")` is special?**
A: It is special only while nothing else in the file uses the name. If something does, it is a normal call, and the builtin behind that call gives the same result.

**Q: Why must each module import the plotting library itself?**
A: Then a module works the same everywhere. If one import were enough for the whole program, a library could forget it and work only because the main program happens to have it.

**Q: What did you get wrong on the way?**
A: I tested a prototype with a program file that was hours old, because my build command made a different one. It looked as if the fix did not work. Checking the file's date showed it.
