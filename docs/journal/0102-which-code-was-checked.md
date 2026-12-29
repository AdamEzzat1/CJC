# 0102: Which code was checked?

- **Date:** 2026-12-28
- **Work:** Run 2 ecosystem prompt, Phase A, step A2 (`docs/program/PHASE-A-DESIGN.md`)
- **Claim:** C-127
- **Code:** `crates/cjc-cli/src/pkg/hashes.rs`, `crates/cjc-cli/build.rs`, `module_graph_of` in `cjc-module`
- **Tests:** `tests/test_pkg_hashes.rs`

## Problem

The manifest says how well a function is checked (journal 0100). A check belongs to one exact version of the code. If the code changes, the claim must not survive by accident.

A hash of the function's text is not enough. `rolling_zscore` calls `rolling_std`, which calls `rolling_var`. A change of the last one changes the results of all three.

## The change

`cjcl pkg hash lib/bastion` prints two kinds of hash:

- **Code hash**, one per function: its own text and the text of everything that it can reach. Comments, spaces and the order in a file do not count.
- **Runtime hash**, one for all: the sources of the 28 Rust crates that run a program. A builtin such as `window_mean` is written there.

`--write` puts the code hashes into the manifest. `cjcl pkg check` reports a function that changed since.

**How "can reach" is decided:**

- *Functions:* by the module resolver, the same code that the executors use. It knows import aliases and local variables.
- *Types, constants, methods:* by bare name, in all modules. Which method `x.f()` calls is only known when the program runs.
- *Code at the top of a file* runs at the import and can do anything. The whole file then counts for every function.

Where the answer is unclear, the hash covers too much. An unnecessary new check costs seconds. A missed change would keep a wrong label.

**The text alone can lie.** With `import m.one as first` and `import m.two as second`, swapping the two aliases leaves the text of a function equal, and it reaches the same functions. But it now computes something else. So the names after resolving are part of the hash.

**Line ends:** Windows checkouts have other line ends than Linux. The runtime hash leaves the difference out, or the same commit would have two hashes.

**Not chosen:** a hash per file. An edit of `rolling_zscore` would drop the claims of all six functions in `rolling.cjcl`.

## Checks

- 180 random edits in 60 generated libraries: exactly the right functions change.
- One edit in each of Bastion's 56 functions, compared with a search for words in the text.
- 18 planted mistakes. The first run missed two. One showed a missing test, a method call inside an f-string. The other was in a line that nothing needed; the line is gone, and a test checks that it stays unneeded.
- Full suite: 13223 passed, 0 failed, 125 ignored.

## Limits

- The runtime hash changes with every edit in those crates, also in a comment.
- It does not cover the Rust compiler, its flags, or external crates (rayon).
- A released `cjc-cli` reads the runtime hash from a file, because the other crates are not beside it. Nothing writes this file yet; without it the hash is "unknown".

## Interview version

"A test result belongs to one version of the code. I give every library function a hash that covers its own text and everything it calls. If something three calls down changes, the hash changes and the old result no longer counts."

**Q: Why not use the git commit?**
A: Then every commit would invalidate everything, also a change in the documentation. Here only the functions that are really affected change.

**Q: What happens with recursion?**
A: Nothing special. I collect the set of reachable functions first, then hash the set in sorted order. A circle just means that the functions are in each other's sets.

**Q: How do you know that it misses nothing?**
A: I generate libraries whose call graph I know, edit them at random, and compare. And where the language does not tell me what a name means, I include every candidate.
