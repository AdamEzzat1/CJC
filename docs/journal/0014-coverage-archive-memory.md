# 0014: Coverage, an archive of program kinds, and AddressSanitizer

- **Date:** 2026-12-19
- **Phase / step:** Phase 2, step 5
- **Claims:** C-43, C-44
- **Commit(s):** the commit that adds this file (on `9389081`, branch `claude/dapp-phase2-fuzzer`)
- **Status:** workspace suite 12,684 passed, 0 failed, 125 ignored (355 binaries; 8 new tests)

## Four memory errors reachable from safe Rust, fixed

Scripts could not reach any of them. Rust code that calls the crates could.

| Function | Problem | Fix |
|---|---|---|
| `tensor_simd::simd_axpy` | wrote past the end of `c` when `len` was too large | `assert!` instead of `debug_assert!`, which release builds drop |
| `tensor_simd::simd_binop` | read past the end of a shorter `b` | the same |
| `cjc_quantum::kernels::apply_*` | read and wrote outside the state for a qubit that does not exist | one check per gate, outside the loop |
| `ObjectSlab::get_mut` | took `&self`, so it could free what `get` had lent out | takes `&mut self` |

AddressSanitizer reported all four on the code before the fix (`asan_control.rs`). No result changes.
`Gate::apply` now returns an error for a gate that uses one qubit twice; scripts already did. The slab change
breaks callers that hold only `&self`; the repository has none.

Regression tests: `crates/cjc-runtime/tests/unsafe_bounds.rs`, `crates/cjc-quantum/tests/unsafe_bounds.rs`,
and a `compile_fail` example on `get_mut`.

## AddressSanitizer works on this machine

The design doubted that. It needs the nightly toolchain, which was installed, and the MSVC runtime on `PATH`
(`fuzz/difffuzz/README.md`). Clean after the fixes:

- all 1,972 tests of `cjc-runtime`, `cjc-ad`, `cjc-quantum`, `cjc-data`, `cjc-abng`, `cjc-dharht` and the
  fuzzer;
- 5,060 fuzzer programs from every profile, 60 of them with large tensors under 420 schedules;
- 3,984 gradient graphs.

Not covered: `cjc-cli` (its line editor) and `polytrace`, the other crates with unsafe code, and the tests
in the root `tests/` folder.

## Coverage: the vocabulary is the limit

`fuzz/difffuzz/coverage.py`, 12,100 programs and graphs:

| Crate | Lines reached |
|---|---|
| `cjc-repro` | 46% |
| `cjc-ad` | 42% |
| `cjc-mir` | 39% |
| `cjc-parser` | 35% |
| `cjc-eval` | 30% |
| `cjc-mir-exec` | 26% |
| `cjc-data` | 14% |
| `cjc-types` | 14%, the type checker itself 0% |
| `cjc-runtime` | 9% |
| `cjc-quantum`, `cjc-locke`, `cjc-vizor`, `cjc-regex`, `cjc-snap`, `cjc-dharht` | 0% |

With 30 times fewer programs the numbers are almost the same (`cjc-mir-exec` 26%, `cjc-runtime` 9%). More
programs from this generator do not reach new lines. New syntax and new builtins do.

## The archive

A cell is the main kind of operation, the highest rank, the broadcasting, the depth and the size of the
largest tensor. It only measures; the generator does not look at it.

12,000 programs fill 245 cells of at most 2,880, and many of those cannot exist. The count still grows by
about 35 for every doubling, and 62 cells were reached once. So cells, unlike lines, leave room for a
search that aims at them. The smallest program of each cell is in `fuzz/difffuzz/corpus/cells.cjcl`, and a
test runs all of them in every executor.

## Limits

- AddressSanitizer finds bad accesses that happen. It does not see two live references to one value, data
  races, or the standard library's own code. Miri would see the first two; it is not installed.
- `AlignedPool` is `Clone`, but a copy may sit at another address, so its 16-byte alignment is not
  guaranteed. Nothing in the repository relies on a copy. Not changed.
- The saved programs are not shrunk. Shrinking moved the operations into code whose result nobody reads.
- The cost of the new checks was not measured.
- The type checker is not fuzzed at all, and neither are closures, structs and `match`.
