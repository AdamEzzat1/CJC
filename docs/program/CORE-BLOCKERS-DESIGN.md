# Four language blockers for library authors: design

- **Status:** recommended options approved by Adam on 2026-12-27. All four parts are built: 1 and 4 (journal 0092), 3 (journal 0093), 2 (journal 0094).
- **From:** Run 2 ecosystem prompt, Phase 0, blockers 4 to 7. Blockers 1 to 3 are done (ADR-0070).
- **Checked on:** `ca1ba14`. Both executors gave the same result in every probe below.

Each part has options, a recommendation and what would change for existing programs. The parts do not depend on each other.

## 1. Vizor in programs with several files

**Today.** `import vizor` works in a single file. With `--multi-file`, `vizor_plot` is an undefined function. The multi-file functions in `cjc-mir-exec` never call `scan_ast_imports`, so the library is never switched on. In a scratch copy, switching it on was enough: plots worked from the main file and from a module.

| Option | A module can use Vizor if | For | Against |
|---|---|---|---|
| **A** | any file of the program imports it | few lines | A library that forgets its import works or fails depending on who uses it |
| **B** (recommended) | that module itself has `import vizor` | same rule as for all other modules (ADR-0070) | the name resolver must know Vizor's names |

With B, these follow from ADR-0070 too:

- A module without the import gets an error that says to add `import vizor`.
- `import vizor as v` gives `v.vizor_plot(...)`, and the plain name is then unknown. Today `v.vizor_plot` does not work anywhere.
- A file `vizor.cjcl` next to the program still wins over the built-in library.

**Changes for programs:** none that work today. Single files keep their rule: after `import vizor as v` the plain name still works there.

## 2. Assigning to a nested place

**Today.** `m[i][j] = v`, `s.items[0] = v`, `a[0].x = v` and `s.p.x = v` are runtime errors, and `cjcl check` does not warn. The way around it is `let r = m[i]; r[j] = v; m[i] = r;`, which copies the row on every write. 20,000 such writes took 0.24 s with rows of 100 and 5.4 s with rows of 4,000 (debug build, one run).

| Option | Allowed | For | Against |
|---|---|---|---|
| **A** (recommended) | any mix of `[i]` and `.field`, any depth | one rule, no special cases | more tests |
| **B** | only `[i][j]...` | smaller | `s.items[0] = v` stays an error, and it is common |
| **C** | a builtin such as `array_set_at(m, [i, j], v)` | no change to assignment | clumsy, and people still try `m[i][j]` |

**Rules with A:**

- **Values stay values.** After `let r = m[0]; m[0][1] = 9;`, `r` is unchanged. Only a level that is shared is copied, so a write in a loop no longer copies the row.
- **Order:** first the value, then the indices from left to right, as for `a[i] = v` today.
- **Errors change nothing.** All indices are checked before the write.
- **Records stay immutable.** A path that goes through a record is an error.

**Also fix:** `a[g()] += 5` calls `g()` twice today, in both executors. With nested places this gets worse. The index should be computed once, before the right side.

**Changes for programs:** only `op=` with an index that has side effects.

**Not included:** `t[i, j] = v` for tensors. `t = t.set([i, j], v)` works and already writes in place.

**To check while building:** the optimizer passes that ask "which variable does this write?" In `optimize.rs`, `place_root` already follows any depth. In `escape.rs`, `collect_root_var` does too, but it does not handle `VarLocal`.

## 3. `==` on arrays, and `sum`

### 3a. Equality

**Today.** There are three equality functions, and they disagree:

| Program | Result |
|---|---|
| `[1,2] == [1,2]`, also tuples and `Some(1)` | error |
| `P { x: [1] } == P { x: [1] }` | `true` |
| `P { x: Some(1) } == P { x: Some(1) }` | `false`, **wrong** |
| `P { x: t } == P { x: t }` with a tensor `t` | `false`, **wrong** |
| `1 == 1.0` | `true` |
| `P { x: 1 } == P { x: 1.0 }` | `false` |
| `assert_eq([1,2], [1,2])` | fails: "`[1, 2]` != `[1, 2]`" |

**Recommended:** one function in `cjc-runtime`, used by `==`, `!=` and `assert_eq`, at every depth.

- Arrays, tuples, structs and enums are equal if they have the same shape and equal parts.
- Parts follow the rule for plain values: `1 == 1.0`, `0.0 == -0.0`, NaN and NA are equal to nothing. So `[NaN] == [NaN]` is `false`.
- Parts of different types, as in `[1] == ["a"]`, are not equal. `1 == "a"` alone stays an error.
- Tensors, maps and functions stay an error, now also inside a struct or array.

**Decision T, tensors:** should `t == u` stay an error (recommended), or be `true` if shape and all elements are equal? NumPy users expect one result per element, so an error is safer than either meaning.

**Changes for programs:** `P { x: 1 } == P { x: 1.0 }` becomes `true`. A struct with an enum can now be equal. A struct with a tensor gives an error instead of `false`. `assert_eq` accepts arrays.

### 3b. `sum`

**Today.** `sum([1,2,3])` is an undefined function. `Tensor` has `.sum()`, and `mean`, `cumsum` and `window_sum` exist.

**Recommended:** `sum(x)` for arrays and tensors.

- Only Ints: an Int, and overflow wraps as with `+` (an error since journal 0117). Otherwise a Float.
- Floats use the same summation as `Tensor.sum` (binned). The result does not depend on the order.
- Empty gives `0`. NA is skipped, as in `mean`.
- A function `sum` in a program or library still wins, as with `mean` today.

**Decision S, summation:** binned (recommended) or Kahan? `mean` uses Kahan and loses digits when large numbers cancel: `mean([1e16, 1.0, -1e16])` is `0`, while `Tensor.sum` of the same numbers is `1`. With binned, `sum(a) / n` can differ from `mean(a)` in such cases. With Kahan they agree, and both are wrong. Changing `mean` would change result bits, so it is not part of this.

**Changes for programs:** none.

## 4. `col` as a name

**Today.** `col` is a keyword for `col("price")` in the data functions. It cannot be a variable, parameter, field or function. `col(n)` with a variable is an error too.

| Option | For | Against |
|---|---|---|
| **A** (recommended): `col` is a normal name | `row` and `col` both work, as in all matrix code | `col("x")` depends on whether the program defines `col` |
| **B**: rename the data function | clean | breaks every data program |
| **C**: leave it | no work | each author runs into it once |

With A, `col("price")` works as before unless the program defines its own `col`, which then wins. That is how `mean`, `len` and `desc` work today. `col(n)` with a variable starts to work, because the builtin already exists.

**Changes for programs:** none. For Rust code, the lexer no longer produces `TokenKind::Col`.

## Order of work

One commit each, smallest first: `col`, then Vizor, then equality and `sum`, then nested places. Nested places come last because they touch both executors and the optimizer.

**Tests for each:** the same programs in both executors and with `--mir-opt`, planted mistakes, and the full suite. For nested places also random programs compared with the `let r = m[i]` form, and an interleaved A/B measurement in a release build before any claim about speed.

## Found, not part of this

- `array_unique([1, 1.0, "1"])` gives `[1]` and drops the text. `array_contains([1, 2], "1")` is `true`. Both compare the printed text. Using `==` would mean NA and NaN are never found, so this needs its own decision.
- `m[-1]` reports "index 18446744073709551615 out of bounds".
