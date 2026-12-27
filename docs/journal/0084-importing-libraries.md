# 0084: Importing libraries

- **Date:** 2026-12-27
- **Work:** Run 2 ecosystem prompt, core blockers 1 and 2 (`docs/program/LIBRARY-IMPORTS-DESIGN.md`, PR 2; ADR-0070)
- **Claims:** C-106
- **Code:** `crates/cjc-module/src/resolve.rs`, `crates/cjc-module/src/lib.rs`, `crates/cjc-parser/src/lib.rs`, `lib/bastion/mod.cjcl`
- **Tests:** `tests/test_library_imports.rs`

## Problem

A library with several files could not be used as one: `import bastion` provided nothing. There was no way to say which module a function comes from. Two mistakes were silent: importing two functions with the same name, and importing a module that does not exist.

## The change

| Program | Before | Now |
|---|---|---|
| `import bastion`, then `rolling_var(..)` | undefined function | works, because `mod.cjcl` uses `pub import` |
| `import bastion.rolling as r`, then `r.rolling_var(..)` | undefined variable `r` | works |
| `import m as r`, then `f()` | works, the alias was ignored | undefined, with a note that says `r.f` |
| two imports with `f`, then `f()` | the first import | an error that names both |
| `import bastoin` | no message | an error that names the files searched |

All of it is name resolution before the program runs. Both executors get the same resolved program. The parser learned only `pub` before `import`; `r.f(x)` already parsed as a method call.

## Found on the way

**Modules started in reverse order in MIR.** A test with three modules that use each other's globals gave 10 in `cjc-eval` and "undefined variable" in MIR. The code put the top-level code of each module in front of the others. Fixed, because nested libraries need it. `cjc-difffuzz sweep` could not find this: it runs single files.

## Checks

- 18 planted mistakes in the parser and the resolver. The first round caught 16; the other two showed two missing tests (a library that imports one function without `pub`, an ambiguous name inside a library). With them, all 18 are caught (`bench_results/library_imports/mutants.py`).
- `import bastion` provides all 56 functions, by name and as `bastion.f`, in both executors.
- Full suite: 13,116 passed, 0 failed, 125 ignored. Two of the new tests were extended afterwards and ran on their own.

## Changed results

The last three rows of the table, and the order of top-level output of nested modules in MIR. No existing test had to change. Only `run --multi-file` is affected.

## Interview version

"Our language could split a program into files, but not use a library properly. I added three things: a library can pass on the functions of its parts, a call can name its module, and a name that could mean two functions is an error instead of a silent choice. The whole feature is one pass that rewrites names before either of our two executors runs, so they cannot disagree about it."

**Q: Why is importing two modules with the same function name allowed at all?**
A: You often need only the other functions. The error comes where the unclear name is used, and it names both choices.

**Q: `r.f(x)` looks like a method call. How do you tell them apart?**
A: By scope. If a variable `r` is visible, it is a method. Otherwise, if `r` is an imported module, it is a function of that module. This is decided before the program runs.

**Q: How did you find the order bug?**
A: I read the code that joins the modules and saw that it inserted at the front. A small test confirmed it.
