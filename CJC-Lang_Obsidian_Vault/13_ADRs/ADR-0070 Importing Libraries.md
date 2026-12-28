---
title: "ADR-0070: Importing Libraries"
tags: [adr, language, modules]
status: Accepted
date: 2026-12-27
---

# ADR-0070: Importing Libraries

- **Status:** Accepted (2026-12-27). Adam approved the design on 2026-12-26.
- **Crates:** `cjc-module` (`src/resolve.rs`, `src/lib.rs`), `cjc-parser`, `cjc-ast` (`ImportDecl::vis`)
- **Amends:** [[ADR-0047 Private Functions Are Module-Private]]: rule 3 (which import wins), and the two open points qualified calls and transitive access
- **Plan:** `docs/program/LIBRARY-IMPORTS-DESIGN.md`, PR 2
- **Related:** [[Module System]], [[ADR-0013 Package Manager]]
- **Tests:** `tests/test_library_imports.rs`

## Context

Bastion has eight modules. `import bastion` gave a program nothing, because imports were not passed on. The call `bastion.descriptive::diff(xs, 1)`, shown in the library itself, did not parse. If two imports had a function with the same name, the first won silently. A module that did not exist gave no message, only "undefined function" later.

## Decision

### D1: `pub import` passes on what it imports
A module provides its own `pub` functions and what it imports with `pub import`. `pub import m.f as g` passes on one function under a new name. A plain `import` stays private to the module. `pub mod m` means `pub import m`.

A module's own function wins over an imported one, inside and outside. That holds for a private function too: then the name is not provided. `pub import m as r` is an error, because an alias of a module is not a function.

Lost: *passing on every import* (the helpers of a library would become visible to its users) and *only in `mod.cjcl`* (a file name would change the meaning of its content).

### D2: `m.f(..)` calls a function of an imported module
After `import a.m` the name before the dot is `m`; after `import a.m as r` it is `r`, and then `f` alone is not known. A variable of that name wins. The parser already read this as a method call; the resolver now replaces it with the function.

Lost: `m::f(..)`. It cannot be confused with a method, but it needs new grammar, and library calls would look different from `Tensor.zeros(..)`.

### D3: A name with two meanings is an error where it is used
It applies if two imports provide *different* functions. The same function through two imports is no conflict. Importing both modules stays allowed.

### D4: An import that finds nothing is an error
This covers a missing file and a missing name in an existing module. `import vizor` stays allowed: that library is part of the runtime (see the amendment below).

### D5: Modules start in the order of their dependencies
Not in the design; found by a test. The MIR executor ran the top-level code of the imported modules in reverse order. A module that used a global of a module it imports failed with "undefined variable", while `cjc-eval` worked. Now both start a module after the modules it imports.

## Consequences

These programs change:

| Program | Before | Now |
|---|---|---|
| `import m as r`, then `f()` | works; the alias was ignored | undefined; the note says `r.f` |
| two imports with `f`, then `f()` | the first import | error |
| an import that finds nothing | ignored | error |
| nested modules with top-level output, in MIR | reverse order | order of dependencies |

- Only `run --multi-file` is affected. Without it, `import` still does nothing except enable `vizor`.
- Libraries do not need a prefix in their function names any more.
- Still open: the names of structs, enums and globals are shared between modules as before, and `m.S` works only for functions. Modules are searched only next to the entry file (package manager).

## Verification

20 tests, every program in both executors. 18 of 18 planted mistakes caught, after two tests were extended. Full suite: 13,116 passed, 0 failed, 125 ignored. Details: `docs/journal/0084-importing-libraries.md`.

## Amendment: libraries inside the runtime (2026-12-27)

`import vizor` did nothing with `--multi-file`: the library was never enabled. **Decision (approved by Adam, `docs/program/CORE-BLOCKERS-DESIGN.md`):** `vizor` follows the same rules as a library in a file.

- Each module that uses a Vizor function must import `vizor` itself. If it does not, the error names the module and the import. The alternative was to enable the library for the whole program; then a module without the import would work or fail depending on who uses it.
- `import vizor as v`, `import vizor.vizor_plot` and `pub import vizor` work as in D1 to D4. A name that Vizor does not have is an error.
- A file `vizor.cjcl` still wins over the library.
- Single files do not change: after `import vizor as v` only the plain name works.

The resolver takes the names from `cjc_vizor::dispatch::BUILTINS`; a unit test compares that list with the dispatch function. Details: `docs/journal/0092-names-that-were-taken.md`.

## Amendment (2026-12-27): functions of the main file

The functions of the main file have no prefix. So a `fn mean` there replaced the builtin `mean` in every module. Now a function of the main file gets the name `main::mean` if another module uses the builtin (or the `vizor` function) of that name. Other names stay as written, so messages do not change.

Not decided: a module still finds functions of the main file that are *no* builtins, without an import. Closing that breaks programs that work by accident. See journal 0095.
