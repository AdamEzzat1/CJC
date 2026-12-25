# Typed indices: Dex index sets compared with CJC's `ShapeDim::Symbolic`

- **Status:** design note, DAPP Phase 4 step 6. No code. 2026-12-22.
- **Teacher:** Dex, as documented in Paszke et al., "Getting to the Point: Index Sets and
  Parallelism-Preserving Autodiff for Pointful Array Programming" (ICFP 2021). Dex is not installed; this
  compares documented behaviour, not compiler runs.
- **Evidence for CJC:** the code (cited by line) and `cjcl check` probes run on 2026-12-22 against
  `claude/dapp-phase4-egraph` (`7992f26` plus step 6). Where the code and older docs disagree, the code wins.

## 1. What CJC has today

**Representation.** `Tensor<f64, [N, 3]>` parses to `Type::Tensor { elem, shape: Some([Symbolic("N"), Known(3)]) }`
(`crates/cjc-types/src/lib.rs:4085-4110`, `ShapeDim` at `:423`). There is a shape unifier: `unify_shape_dim` (`:947`)
binds a symbol to a size and equates two unbound symbols; `unify_shapes` (`:1020`) and `broadcast_shapes` (`:1051`)
work per dimension; `check_matmul_shapes` (`:1914`) checks `[M, K] x [K, N]`.

**What runs.** Almost none of it:

- The type checker does not run in `cjcl run`; only `cjcl check`, `ci` and `doctor` call it
  (`crates/cjc-cli/src/lib.rs:983`). A program with a shape error runs until the runtime finds it.
- `check_matmul_shapes` is called only by unit tests. `unify` (which calls `unify_shapes`) is called by
  `inference::InferCtx`, which nothing outside its own tests constructs.
- The checker compares shaped tensor types for equality, structurally. Probes with `cjcl check`:

  | Program | `cjcl check` | Runtime |
  | --- | --- | --- |
  | `a: [N, 3]`, `b: [N, 3]`, `a + b` | **E0101 error** | fine |
  | `a: [2, 3]`, `b: [1, 3]`, `a + b` | **E0101 error** | fine (broadcast) |
  | `a: [N, 3]`, `b: [M, 3]`, `a + b` | E0101 error | fine if N = M |
  | `a: [2, 3]`, `b: [4, 5]`, `matmul(a, b)` | "undefined function `matmul`" | shape error |
  | `a: [2, 3]` returned as `[7, 7]` | nothing | wrong shape flows on |
  | `a: [2, 3]`, `a[5, 9]` | nothing about bounds | index error |

  So the check that does run rejects every correct elementwise program with shaped parameters, and the
  wrong programs pass. Shape annotations are, today, documentation.
- There is an inconsistency inside the unused code: `unify_shape_dim` treats two different unbound symbols
  as equal (`:978-1009`), while `check_matmul_shapes` rejects them (`:1938`).

## 2. What Dex does

- **Index sets are types.** `Fin n` is the type of integers `0..n`; products and user types can be index sets.
  `n` can be a value known only at run time (the types depend on values).
- **Arrays are tables**, `n => Float`: functions from an index set, built with `for i:n. e`. The loop variable
  `i` has type `n`, not `Int`.
- **Indexing** `x.i` requires `i : n` for `x : n => a`. An index of the wrong set is a type error, and an
  index of the right set is in bounds by construction, so there are no bounds checks to forget.
- **Axes are distinguished by type.** For `x : n => m => Float`, writing `x.j.i` with `i : n`, `j : m` is a
  type error when `n` and `m` differ: transposition mistakes are caught.
- Reductions (`sum`), and reverse-mode AD, work over the index set; AD of a `for` stays a `for` (the paper's
  "parallelism-preserving").

## 3. What each catches at compile time

| Error | CJC today | CJC symbolic shapes, if wired in | Dex |
| --- | --- | --- | --- |
| elementwise op on `[2,3]` and `[3,2]` | no (and false errors on correct code) | yes | yes |
| broadcast that cannot broadcast | no | yes, with `broadcast_shapes` | no implicit broadcasting; explicit `for` |
| matmul inner dimension | no | yes, for annotated shapes | yes (shared index set) |
| `N` vs `M` that are equal at run time | false error | a choice: nominal (error) or unify | nominal: error unless the same set |
| index out of bounds | no | no | yes, by construction |
| axes swapped in a loop | no | no | yes |
| loop extent differs from array size | no | no | yes (`for i:n` is the array's set) |
| shapes known only at run time | n/a | symbols, unchecked until bound | `Fin n` with `n` a run-time value |

Symbolic shapes check whole-array operations. Only typed indices check *pointful* code: loops that index
arrays element by element, which is most of CJC's numerical library code and its examples.

## 4. What CJC would need

In order; each step is useful alone.

1. **Run the checker where it matters.** Shape checks in a checker that `cjcl run` skips protect no one.
   Either run it in `cjcl run` (and fix its false errors first, since it would then block programs), or make
   `cjcl check` part of CI for the examples.
2. **Make the existing shape code the rule.** Replace the structural equality for shaped tensors in binary
   operators with `broadcast_shapes`; give the checker the builtin signatures (`matmul` and friends) with
   their shape rules; check return types against declared shapes. Decide the `N` vs `M` question once, in
   `unify_shape_dim`, and make `check_matmul_shapes` agree. This catches the whole-array rows of the table
   and removes the false errors. Parser, AST, MIR and runtime are unchanged.
3. **Typed loop indices.** `for i: N { ... }` (or `for i in axis(t, 0)`) binds `i : Idx<N>`; indexing a
   dimension declared `N` with an `Idx<M>` is an error; `Idx<N>` converts to `i64` freely and back only
   through a checked function. This is Dex's idea at CJC's scale: tables stay `Tensor`, only the index gets a
   type. It catches bounds, swapped axes and loop extents for code that uses it, and old code (plain `i64`
   indices) keeps working. Needs a parser form, a `Type::Index(ShapeDim)`, checker rules, and lowering that
   erases it (an `Idx` is an `i64` at run time, so MIR, both executors and determinism are untouched).
4. **Run-time sizes.** A symbol bound from a value (`let n = len(xs)` gives `xs : [n]`) needs the checker to
   track symbols per scope. Dex does this with dependent types; CJC could do the restricted form: a symbol
   introduced by a parameter's annotation or by a `let` from a size query.

## 5. Cost and risk

| Step | Work | Risk |
| --- | --- | --- |
| 1 | small; a CLI change and a CI job | turning the checker on in `run` breaks programs that hit its false errors (above) |
| 2 | medium; checker rules and builtin signatures, about the size of the exhaustiveness change | new errors in `cjcl check` for code with real shape bugs: wanted |
| 3 | large; parser, types, checker, erasure in HIR | none at run time if erased; needs both executors' parity tests to show it |
| 4 | large; scoped symbol tracking | the type system becomes partly dependent; keep it to sizes |

None changes result bits. Steps 1-2 are where the value is per line of code; step 3 is the one that Dex
teaches and no amount of shape checking replaces.

## 6. Recommendation

Do step 2 first, with step 1's CI job, as one phase of work: it fixes a checker that is wrong in both
directions today. Treat step 3 as a separate decision for the owner, after a small trial on one library
file (for example the matmul or convolution loops in Bastion) shows how often typed indices would have
caught something.
