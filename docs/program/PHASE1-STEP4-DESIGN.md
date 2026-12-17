# Phase 1 step 4: PyTorch determinism checklist and batch invariance (design note)

- **Date:** 2026-12-16
- **Branch:** `claude/dapp-phase1-determinism` (after `eaf6af9`)
- **Program text:** "Go through the PyTorch deterministic-algorithms checklist and audit every CJC
  equivalent op. Check the vLLM batch-invariant mode and JAX `vmap` designs while fixing batch
  invariance."
- **Status:** approved 2026-12-16. **Owner decision (2026-12-16):** "Approve recommended":
  D1(a) fix CSE and LICM now, D2(a) AD softmax / layer_norm / cross_entropy per last axis,
  D3(a) apply Scholium patch 0003 as a CJC commit, D4 reject bad indices, D5 defer NaN rules
  to their own step, D6 add the "vmap as spec" batch-invariance tests.

## How the audit was done

Three read-only sweeps over `crates/*/src`, then a scratch crate (outside the repo) that
reproduces every headline claim on this branch. Claims marked **Reproduced** ran; claims marked
**Code** were read in the code and not run. Where an agent claim did not reproduce it says so.

1. Every op on PyTorch's `use_deterministic_algorithms` list, mapped to its CJC equivalent.
2. Batch invariance (vLLM's sense: row i of a batched call has the same bits as row i alone)
   for every batched op, forward and backward.
3. Float exactness of every MIR optimisation pass (`--mir-opt` must not change a result).

## 1. PyTorch checklist

PyTorch's list exists because CUDA kernels use atomic adds whose order depends on thread
scheduling. CJC has no such kernel: none of these ops goes through `schedule.rs`, so all run
single-threaded in a fixed index order with no size thresholds. The question for CJC is
therefore "is the order fixed *and* the answer right", not "is the order fixed".

| PyTorch op | CJC equivalent | Verdict |
| --- | --- | --- |
| index_add, index_copy, index_put/put_ (accumulate), index_reduce | none (`index_select` is a pure gather) | not present |
| scatter | `scatter`, 1-D/2-D (`tensor.rs:2010`) | fixed order (last write wins), **but f64 indices go through `as usize`: −1.0 and NaN become 0, fractions truncate; some bounds unchecked** (Code) |
| scatter_add, scatter_reduce, bincount, embedding_bag, nll/ctc loss, interpolate/upsample, adaptive pools, MaxUnpool, conv_transpose, grid_sample, reflect/replicate pad | none | not present |
| gather forward | `gather` (`tensor.rs:1955`) | fixed; same index coercion (Code) |
| gather backward | AD `GatherOp` (`cjc-ad/src/lib.rs:1939`) | axis 0: plain `+=` in index order (fixed, fragile under parallelism). **axis≠0 on ndim≥2: forward builds a shape that does not match its data, backward uses flat indices** (Code) |
| embedding | `embedding` forward only (`ml.rs:1581`) | fixed; no backward |
| cumsum, cumprod | flat arrays only (`stats.rs:363`, :374), Kahan / plain `*=` | fixed; no axis form, no backward |
| histc/histogram | `histogram` (`stats.rs:485`) | **NaN counted in bin 0; one +inf puts everything in bin 0** (Code) |
| kthvalue, median, mode | `nth_element`, `median`, `median_fast`, `mode` | `total_cmp`; **`median` and `median_fast` disagree when NaN is present** (Code). Grouped median uses `unwrap_or(Equal)` (H-5) |
| topk, argsort (flat) | `topk`, `argsort` | `total_cmp`, ties by index: deterministic by construction |
| sort | `sort` (`builtins.rs:852`) | H-5 (NaN-order-dependent), unchanged |
| sort / argsort along an axis | `sort_axis`, `argsort_axis` | **wrong on views** (Reproduced: transposed `[[3,1],[2,4]]` sorted on axis 1 gives `[1,3,2,4]`, should be `[2,3,1,4]`). Covered by Scholium patch 0003 (H-12) |
| max/avg pool | `maxpool2d`, `avgpool2d` | fixed; NaN handling differs between `maxpool2d` (−inf start, NaN skipped) and `maxpool1d_raw` (first slot sticks); `avgpool2d` does not check `stride == 0` (Code) |
| conv | `conv1d` (Kahan), `conv2d` (Binned) | one algorithm, no thresholds: deterministic by construction. No backward |
| group-by reductions | `cjc-data` group_by + summarise | first-occurrence order, no hashing, Kahan in row order: deterministic. **Group var is population in `agg_kernels.rs:284` but sample at `lib.rs:4263`** (Code) |
| uninitialised memory | none exposed: pools and scratchpad zero-fill | clean. `Scratchpad::clear` keeps stale bytes hidden by shape |

**Result:** no CJC op is nondeterministic in PyTorch's sense. The real findings are correctness
bugs that sit next to determinism: index coercion, NaN handling that differs between sibling
ops, and view-unaware reads.

## 2. Batch invariance

**Runtime `Tensor` ops are batch-invariant** (Code, spot-checked): softmax (per row, Kahan),
layer_norm (per row, Binned), attention and multi-head attention (bmm, then per-row softmax),
linear (Binned per output), conv2d (Binned per output, batch loop outermost), `*_axis`
reductions (Binned per output slice), matmul and bmm (fixed tree, ADR-0059). The element-wise
SIMD threshold at 100,000 elements does not touch any reduction. H-2 (`dispatch_*` switching
Kahan/Binned by context) is dormant: nothing outside tests calls those kernels.

**Violations, most severe first:**

| # | Op | Finding | Evidence |
| --- | --- | --- | --- |
| B1 | AD `softmax` (`cjc-ad/src/lib.rs:741`, backward :1726) | Normalises over the **whole tensor**, not per row. Its doc says "along the last axis". Wrong values, not only wrong bits. | **Reproduced:** `[[0,1],[5,6]]` row 0 = `[0.0018, 0.0049]`; alone `[0.269, 0.731]`; `Tensor::softmax` gives `[0.269, 0.731]` for both rows |
| B2 | AD `layer_norm` (:806, backward :1768) | Mean and variance over the whole tensor | **Reproduced:** `[[1,2,3],[100,200,300]]` row 0 = `[-0.873, -0.864, -0.855]`; alone `[-1.225, 0, 1.225]` |
| B3 | AD `cross_entropy` (:756, backward :1743) | Log-sum-exp over all B·C logits; one scalar loss | Code (same pattern as B1) |
| B4 | `sum_axis`, `mean_axis`, `var_axis`, `std_axis`, `max_axis`, `min_axis` on views | `to_vec()` compacts, then the loop indexes the copy with the view's offset and strides | **Reproduced:** transposed `[[1,2],[3,4]]`, `sum_axis(0)` = `[4,6]`, should be `[3,7]`; a row slice `sum_axis(1)` **panics**. H-12; Scholium patch 0003 fixes it |
| B5 | AD `batch_norm` | Batch-dependent by definition, but normalises the whole tensor, not per feature as its doc says | Code |
| B6 | `cumsum` | 1-D only, so a batch must be flattened and the running sum crosses rows | Code (missing feature, not a bug) |

**vLLM and JAX, and what CJC should take from them.** vLLM's batch-invariant mode swaps in
kernels whose reduction split does not depend on the batch size (matmul, the softmax family,
mean / RMS norm), which is what ADR-0059 already did for CJC's matmul. JAX's `vmap` makes it a
definition: a batched op *means* the op mapped over rows. CJC's runtime ops already behave that
way; the AD rules B1–B3 do not. The test that follows from both designs is "vmap as the spec":
for each batched op, check bitwise that `op(batch)[i] == op(batch[i..i+1])` for several batch
sizes, forward and backward.

## 3. MIR optimiser float exactness

**Every float rewrite is exact** (Code): constant folding uses the same Rust operators and
`det_powf` as the executor; no pass reassociates, uses FMA, or folds `x*0`, `x+0.0`, `x-x`,
`x/x`, `x==x`; strength reduction only touches literal subtrees and `x*2 → x+x` (exact); no
`x/c → x*(1/c)`; calls are always treated as impure, so RNG and I/O are never moved or merged.

But two passes change **what a program computes**, not its rounding:

| # | Pass | Finding | Evidence |
| --- | --- | --- | --- |
| M1 | CSE (`cjc-mir/src/optimize.rs:1324`) | Merges two identical `let` expressions without checking that their operands were not reassigned in between. Only fires on top-level code (`Var`, not `VarLocal`) | **Reproduced:** `let mut x = 1.0; let a = x*3.0; x = 2.0; let b = x*3.0;` prints `3, 6` plain and **`3, 3` with `--mir-opt`**. Inside a function: correct |
| M2 | LICM (:1536) | A field write `p.x = …` is not counted as modifying `p`, so `let v = p.x` is hoisted out of the loop and goes stale. Also misses assignments inside nested expressions and tail expressions | **Reproduced:** a 3-iteration loop summing `p.x` while incrementing it prints `6` plain and **`3` with `--mir-opt`** |
| M3 | DCE constant-`if` splice, loop_unroll (top-level scoping) | Agent claimed a `let` inside a spliced branch leaks into the outer scope | **Not reproduced:** `let x = 1.0; if 1.0 < 2.0 { let x = 2.0; } print(x);` prints `1` both ways. Left as Code-only for the unroll case |
| M4 | SCCP `Lattice::meet` (`ssa_optimize.rs:243`) | Compares floats with `==`, so `0.0` and `-0.0` merge | Code. Latent: `ssa_optimize` is not on the `--mir-opt` path |
| M5 | DCE / LICM and runtime errors | DCE can delete an Int `a/0`; LICM can raise one for a loop that runs zero times | Code |

The CANA ranker also sorts passes by predicted benefit (`pass_ranker.rs:369`), so the pass
order is not fixed; with M1 that means CSE can run after loop_unroll and see the repeated
`let`s it creates.

**Why existing tests miss M1/M2:** the parity tests compare single literal expressions or
printed output of programs with no reassignment between equal `let`s and no field writes in
loops.

## Proposed fixes and decisions for Adam

Each decision has a recommendation (first option).

**D1. Fix the `--mir-opt` miscompiles M1 and M2 in this step?**
- (a) **Recommended.** Yes. They are D1 violations at the language level (same program, two
  answers depending on a flag), and both executors are meant to agree. Fix: CSE invalidates a
  remembered expression when any variable it reads is assigned; LICM counts field and index
  targets and walks every expression kind. Regression tests with the two repros, plus a
  parity fuzz case that mutates between equal `let`s.
- (b) Disable CSE and LICM on the `--mir-opt` path now, fix later.

**D2. AD softmax / layer_norm / cross_entropy (B1–B3): make them per last axis?**
- (a) **Recommended.** Yes, matching `Tensor::softmax`, `Tensor::layer_norm` and the AD doc
  comment. This **changes values** for any program that calls these on 2-D input; 1-D input is
  unchanged. Callers in the repo: `cjc-ad` tests, `tests/physics_ml/grad_graph_phase3*`. I
  will list every golden that moves before changing any, and not edit a golden to fit without
  your OK.
- (b) Keep the whole-tensor behaviour, fix the doc comments, and add per-row variants.

**D3. View-unaware reductions and sorts (B4, H-12):** apply Scholium patch 0003?
- (a) **Recommended.** Yes, as a CJC commit that cites the Scholium patch (Scholium itself is
  not touched). It covers `sum_axis`, the `reduce_axis` family, `max/min_axis` and
  `sort_axis`/`argsort_axis`. Add the transpose and slice repros as tests.
- (b) Leave it for the Phase 2 Scholium merge.

**D4. Index coercion in `gather` / `scatter` / AD gather:** reject negative, NaN, fractional and
out-of-range indices with an error (recommended), or leave as is and document. Rejecting is a
behaviour change for programs that relied on `-1 → 0`.

**D5. NaN consistency** (`median` vs `median_fast`, `histogram`, the pool NaN rules, H-5
`sort`): defer to a dedicated NaN-semantics step (recommended; it needs one rule chosen for
the whole language, which is a language decision), or fold into this step.

**D6. Add a "vmap as spec" batch-invariance test** for every batched op in the runtime and AD
(recommended), checking `op(batch)[i] == op(row i)` bitwise for batch sizes {1, 2, 7, 64},
forward and backward. It would have caught B1–B3.

Not proposed: implementing the missing PyTorch ops (scatter_add, bincount, upsample, …). That
is coverage, not determinism; listed in the audit so a future implementation knows the order
rule it must follow (fixed index order, `reduce_units` if parallel).

## Scope if approved as recommended

`cjc-mir/src/optimize.rs` (M1, M2); `cjc-ad/src/lib.rs` forward and backward rules for
softmax, layer_norm, cross_entropy; `cjc-runtime/src/tensor.rs` (patch 0003, index checks);
new tests `tests/batch_invariance.rs`, `tests/mir_opt_miscompile.rs`; `DETERMINISM-HAZARDS.md`
(new H-15 for M1/M2, H-12 → fixed); journal 0004; CLAIMS rows. The commits would be split per
decision so each can be reviewed and reverted on its own.

## Verification plan

- Each repro above becomes a test that fails before the fix (checked on `eaf6af9`) and passes
  after.
- Mutation check per fix (revert the fix's key line, confirm the new test catches it).
- `thermal_contract`, the golden hash `0x1f74_89ba_5f5d_518b`, and the full workspace release
  suite.
- An A/B run is needed only for D3 (patch 0003 touches reduction loops); D1/D2 are off the hot
  paths.
