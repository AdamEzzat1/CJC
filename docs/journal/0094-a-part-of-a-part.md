# 0094: A part of a part

- **Date:** 2026-12-27
- **Work:** Run 2 ecosystem prompt, Phase 0, core blocker 5
- **Design:** `docs/program/CORE-BLOCKERS-DESIGN.md`, part 2 (approved)
- **Claims:** C-118, C-119
- **Code:** `crates/cjc-runtime/src/place.rs`, `op_assign_computes_indices_first` in `crates/cjc-ast/src/lib.rs`, `lower_place` in `crates/cjc-hir/src/lib.rs`, both executors
- **Tests:** `tests/test_nested_assignment.rs`

## Problem

`m[i][j] = v` was a runtime error. The way around it was `let r = m[i]; r[j] = v; m[i] = r;`. There `r` is a second handle to the row, so copy-on-write copied the whole row on every write.

Also, `a[g()] += 5` called `g` twice, in both executors.

## The change

**The path.** An assignment target is a variable and a list of steps, `[i]` or `.field`. `place::assign` first follows the whole path and checks it, then writes. So a failed write changes nothing. Each level goes through `Rc::make_mut`, which copies only if someone else holds the level.

**`op=`.** The index gets a temporary, `{ let t = g(); a[t] = a[t] + 5; }`, unless the target and the right side only read. One function in `cjc-ast` decides this for both executors. With two copies of that decision, they could report different errors first.

**`cjcl check`** reports a write through a record at any depth, and for `op=`.

**Changes for programs:**

- `a[g()] += v` calls `g` once.
- `a[i] += { i = 1; 5 }` writes the part it read. It read `a[0]` and wrote `a[1]` before.

**Not included:** tuples, and `t[i, j] = v` for tensors.

## Three mistakes on the way

- **`nogc` functions.** The temporary was in a block whose result was the assignment. Escape analysis said that the index leaves the function, so `nogc` functions with `m[i] += abs(i)` were refused. The assignment is a statement of the block now.
- **Slower plain writes.** The first version made a list for each write and looked the variable up twice. `a[i] = v` became 30 to 40% slower. Up to four steps now need no list, there is one lookup, and one index into an array has a short path.
- **A measurement of nothing.** Two release builds shared a build folder, and the second was a copy of the first. The first table compared the old version with itself. It was noticed because the "new" version did not know nested assignment.

## Checks

- 600 random programs against the same program with each level read, changed and written back by hand, in `cjc-eval`, MIR and `--mir-opt`.
- 23 planted mistakes. 20 were caught at once. Two showed a missing test, which was added. One did not change the behaviour and was replaced by one that does.
- Full suite: 13,172 passed, 0 failed, 125 ignored.

## Time

Release builds of `efdab62` and this change, run alternately on one machine. Below 1 is faster.

**Nested writes** against the form by hand, wall clock, median of 9 pairs. Measured before the last two small changes, which touch only plain writes and `op=`.

| | `cjc-eval` | `--mir-opt` |
|---|---|---|
| rows of 100 | 0.31 | 0.30 |
| rows of 4,000 | 0.03 | 0.02 |

**Plain writes**, CPU time, ratio of the medians of 15 runs. Old against old gave 0.97 to 1.02.

| | `cjc-eval` | `--mir-opt` |
|---|---|---|
| `a[i] = v` | 1.02 | 1.09 |
| `a[i] += v` | 1.09 | 1.13 |
| `a[i] += f(x)` | 1.06 | 1.10 |

So plain writes are a little slower. The loops do almost nothing else, so real programs should notice less, but this was not measured. The cause of the rest was not found.

## Found, not changed

- `cjcl check` rejects a struct field that holds a record: "expected `R`, found `R`".
- `cjcl check` finds a write to a record only inside functions, not at the top level.

## Interview version

"You could not assign to an element of an inner array. The workaround copied the whole row on every write. Now the interpreter checks the path to the element, then writes in place and copies a level only if another variable shares it. The time no longer depends on the length of the row."

**Q: How can values be independent if nothing is copied?**
A: Arrays are counted references. If the count is one, nobody else can see the write, so it happens in place. If it is higher, that level is copied first.

**Q: Why check the whole path before writing?**
A: Writing while walking could copy the first levels and then fail at the third. The result would be the same value, but the check first is simpler to reason about: an error means nothing was touched.

**Q: How do you know that the optimizer handles this?**
A: It asks one question, "which variable does this write?", and that function already followed any depth. The random programs also run with the optimizer on.
