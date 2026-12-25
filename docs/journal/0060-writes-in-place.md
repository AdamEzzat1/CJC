# 0060: element writes happen in place; a map cannot contain itself

- **Date:** 2026-12-23
- **Phase:** DAPP Phase 5, step 2 (`docs/program/PHASE5-DESIGN.md`)
- **Claims:** C-79, C-80, C-81; closes the defect in C-77
- **Decision:** ADR-0063 (options, decision, cost table)

## Problem

Four thousand writes to a 4,000-element array allocated 1.15 GB, because each write copied the array (M-1). `t = t.set(..)`
copied the tensor (M-2), `dot` copied both inputs, and a map inserted into itself was never freed (M-3).

## The change

Writes go through the variable instead of through a second handle. `dot` borrows its inputs. `insert` and `add` refuse
a value that already holds the map. No numerical result changes. **One behaviour changes here:** an insert that would
create a cycle is now an error, as approved in Q2.

A second change came from checking the first. `a = array_push(a, x)` (ADR-0048) read `a` after `x`, so with
`x = { a = [9]; 3 }` it gave `[9, 3]` while `let c = array_push(a, x)` gave `[1, 2, 3]`. Adam chose to fix it: both now
give `[1, 2, 3]`. ADR-0048's amendment has the argument that was wrong, and the measurement (no slowdown beyond noise).

The memory mosaic's rules became tests first (`tests/mosaic/mod.rs`). On the old code the aliasing tests passed and
the cost and cycle tests failed, as expected.

## Verification

- The tests, mutants, full suite and fuzzer: ADR-0063 "Verification".
- In a first run, 64 CLI tests failed because this new worktree had no `target/debug/cjcl.exe`, which they look for.
  With this build's binary there, all 64 pass. No code or test was changed for it.
- Of 200 sampled fuzzer programs, 78 contain an element write or `set`, so the fuzzer does exercise this change.

## Tradeoff

Inserting a 1,000-element array into a map takes 6.7 times as long as before, because the check reads every element.
Inserting plain values is within noise.

## Teacher

Perceus (Koka) and Lean 4 update in place when a value is unique, and prove uniqueness at compile time where they can.
CJC asks the reference count at run time. The weakness not copied: both accept leaks from cycles through mutable
references; CJC now rejects the one way to make them.

## Open findings

- Reading `s.x` copies the whole struct first (`eval_field` in MIR). Read in the code, not measured.

## Interview version

**60 seconds.** "In my language, writing one element of an array was quadratic. Arrays are copy-on-write: a write copies
only if someone else holds the array. But the interpreter took its own handle before asking, so there was always
someone else: itself. I changed the write to go through the variable directly. Four thousand writes went from 1.15
gigabytes allocated to 1.2 megabytes, and about 75 times faster. The risk in that change is the opposite bug, writing
in place when the value really is shared, so I first wrote a property test that compares random programs against a
model where every variable has its own copy."

**How do you know the test would catch a missing copy?** I switched copy-on-write off on purpose. The random programs
failed, and the test that only counts bytes still passed, so both kinds are needed.

**Why make a map cycle an error instead of adding a collector?** Freeing at a fixed point in the program is part of the
determinism contract. Reference counting gives that only without cycles, so I check the one operation that can make one.

**What did it cost?** Inserting a large array into a map has to look through the array. For 1,000 elements it is 6.7
times slower. Plain values are not measurably slower.
