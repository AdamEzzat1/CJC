# 0001: Exact dot without allocation; accumulator bookkeeping out of memory

- **Date:** 2026-12-14
- **Phase / step:** Phase 1 step 1 (design: `docs/program/PHASE1-STEP1-DESIGN.md`)
- **Findings addressed:** audit A-15, asm gaps G-1, G-2, G-3, claim C-21
- **Commit(s):** `5f545b7` (branch `claude/dapp-phase1-determinism`)
- **Status:** committed `5f545b7`; learning gate passed 2026-12-14

## Problem and how it surfaced

The `dot` builtin copied both inputs, collected the products into a third vector and then
summed it (`builtins.rs`, Phase 0 line 1194-1197): 3n doubles allocated per call, 6
allocations measured by the counting allocator, and 9.6× slower than a naive Rust loop on 1e6
elements (`bench_results/baseline/2026-12-13_datawolf`). The same "collect then sum" pattern
was in the private `dot`/`norm_l2` helpers of `optimize.rs` and `sparse_solvers.rs`. The
assembly (`docs/ASM-GAP-ANALYSIS.md`) also showed the exact accumulator's per-element loop
keeping `total_count` and `pending` in memory (G-1) and branching on the sign of each value
(G-2).

## Alternatives rejected

1. **Port Scholium's `ExactAccumulator` (one `i128` per bin)**: rejected by Adam on
   2026-12-14. CJC's ADR-0049 accumulator is already exact and order-invariant and passes
   Scholium's checks; swapping designs would change code without fixing a bug.
2. **Exact dot with unrounded products (two-product via FMA or Dekker splitting)**: more
   accurate, but changes output bits, needs FMA (forbidden implicitly) or a 17-flop split,
   and is a contract change. Left as a separate decision for Adam.
3. **Also drop the two `to_vec()` input copies**: needs a borrow-contiguous-slice API on
   `Tensor`, which touches the view layer where Scholium patch 0003 is still open. Deferred.

## The change

- `crates/cjc-runtime/src/accumulator.rs`: `BinnedAccumulatorF64::add` split into
  `add_to_limbs` (routing + limb update, branchless sign `(d ^ m) - m`) and bookkeeping;
  `add_slice` goes through a private `add_iter` that keeps `count` and `pending` in locals and
  writes them back once. New `pub fn binned_dot_f64(a, b)` feeds `a[i] * b[i]` straight
  into `add_iter`.
- `builtins.rs` (`dot`), `optimize.rs` (`dot`, `norm_l2`), `sparse_solvers.rs` (`dot`) call
  `binned_dot_f64`.
- Why no bit can change: the same rounded products reach the same exact integer state;
  `finalize()` reads only that state. The sign trick and the local counters are integer
  bookkeeping.

## Verification

| Kind | Evidence |
| --- | --- |
| Scholium | not rerun for this change (see Trade-off); no AD or tensor-view code touched |
| Tests | `tests/test_phase1_binned_dot.rs`, 11 tests: bit identity with the old formula (uniform, 2000 wild-value trials incl. NaN/Inf/subnormal/overflow), `add_slice` = `add` loop, chunk+merge = one pass, permutation invariance, zero allocations, `dot` builtin parity in both executors |
| Workspace | `cargo test --workspace --release --no-fail-fast` on 2026-12-14: 330 suites, 12,473 passed, 0 failed, 125 ignored (pre-existing). The first run had 64 failures, all in `test_cli_expansion`/`test_cli_hardening` with the panic "cjc binary not found at target\debug\cjcl.exe" (fresh worktree, no debug build); after `cargo build -p cjc-lang --bin cjcl` both suites pass (48 + 16) |
| Oracles | `oracles/run.py` not rerun (needs a release `cjc` build). The exact-sum oracle `tests/refs/binned_exact.py` backs `test_binned_order_invariance.rs`, which passed in the workspace run |
| Bits | A/B output hash (FNV-1a of result bits) equal old vs new in all 4 cases below |

## Measurements

Interleaved A/B (`cjc-ab-bench`), 2026-12-14: `bench/baseline` built in release against
`560452b` (old) and the working tree (new); 9 rounds, order alternated, each run the median of
its timed batches; ratio = new / old per pair. Windows 11, desktop, nothing else building.
Noise floor from Phase 0 (between-run, not paired): ±52%; the paired ranges below are much
tighter, and the n = 1e6 cases sit wholly outside 1 ± 0.3.

| Case | Old | New | New ÷ old (median, range) | Bits equal | Allocs old → new |
| --- | ---: | ---: | --- | --- | --- |
| `dot` builtin path, n = 1e6 | 11.50 ms | 7.78 ms | **0.70×** (0.62–0.72) | yes | 6 → 5 |
| `dot` builtin path, n = 1e3 | 3.77 µs | 3.72 µs | **1.00×** (0.74–1.14), no change | yes | 6 → 5 |
| exact `sum`, n = 1e6 | 5.76 ms | 3.81 ms | **0.67×** (0.63–0.72) | yes | 1 → 1 |
| exact `sum`, n = 1e3 | 5.40 µs | 3.85 µs | **0.70×** (0.64–0.71) | yes | 1 → 1 |

Reading: the `sum` gain is G-1 + G-2 alone (no allocation changed there). At n = 1e3 `dot`
is dominated by the two `to_vec` copies and call overhead, so it does not move. Allocation
count includes the bench's own input wrapper; the removed one is the products `Vec`.
**Audit milestone M6 ("≤ 1 allocation per `dot` call") is not met**: the two input copies
remain until the view-layer change (Scholium patch 0003).

## Trade-off

None in output. Code: `add` is now two functions; `add_to_limbs` is `#[inline(always)]`.

## Teacher

rustc/LLVM asm (Phase 0 asm-gap crate): LLVM vectorizes neither side of a strict-FP
reduction, so the only thing to copy was allocation-free streaming. Not copied: NumPy/BLAS
`dot`, which reorders and uses FMA.

## Interview version

**60 seconds:** CJC's dot product is exact in the sense that matters for determinism: each
product is rounded once, then all products are added with no rounding at all, into a big
fixed-point integer, and rounded once at the end. That makes the answer independent of the
order you add things in. The old code built that answer the slow way: it copied both inputs,
wrote every product into a new array, then summed the array. I changed it to feed each
product straight into the accumulator as it is computed. Because the accumulator is exact,
the result can't change, and tests compare the new and old bits on thousands of random and
nasty inputs. I also looked at the assembly and found two counters being written to memory on
every element and a branch on the sign, and removed both without touching the math.

**Q1.** Why can streaming the products not change the result, even though the old code
summed an array?
**A.** The accumulator's state after adding a set of values is the exact integer sum, which
doesn't depend on order or batching; both versions add the same rounded products.

**Q2.** Why not make the products exact as well?
**A.** It needs FMA or Dekker splitting and changes output bits, so it's a contract change, not
an optimization; it's left for an explicit decision.

**Q3.** What did LLVM fail to do in the old accumulator loop, and why?
**A.** It kept `total_count` and `pending` in memory because the limb stores use a computed
index into the same struct, so it couldn't prove they don't alias those fields.

## Learning gate

Run 2026-12-14 on commit `5f545b7`: why-pass on the diff → Adam's explain-back → corrections
→ 3 quiz questions → Adam re-explains what he missed. **Result: passed.**

| Step | Adam's answer | Verdict / correction |
| --- | --- | --- |
| Explain-back | "The exact accumulator ignores order, so streaming gives the same bits" | Correct on point 1. Sharpened: streaming doesn't even reorder; exactness makes grouping and normalize timing irrelevant. Points 2 (aliasing keeps counters in memory) and 3 (branchless negation) were missing and were explained |
| Q1 Kahan + streaming? Which test needs exactness? | "yes, same order" | Half: correct that order is kept; missed that `add_slice_then_merge_matches_single_pass` and `dot_is_repeatable_and_order_invariant` need exactness |
| Q2 why locals in `add_iter` but not `add` | "add has no loop" | Correct |
| Q3 `(d ^ m) - m` for d = 5 negative; why `-0.0` is safe | "m = -1, -5" | Half: missed intermediate `5 ^ -1 = -6` and the ±0 early return |
| Re-explain | "Merging reorders sums; -0.0 returns false before limbs" | Correct (precisely: merging regroups; FP addition isn't associative) |

Weak spot to revisit: the difference between *order* and *grouping* invariance, which is
the core of Phase 1 step 2 (fixed-tree combine).
