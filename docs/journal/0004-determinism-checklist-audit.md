# 0004: PyTorch determinism checklist, batch invariance, and `--mir-opt` miscompiles

- **Date:** 2026-12-16
- **Phase / step:** Phase 1 step 4 (design and audit: `docs/program/PHASE1-STEP4-DESIGN.md`)
- **Findings addressed:** H-12 (fixed), new H-15, H-16, H-17 (`docs/DETERMINISM-HAZARDS.md`);
  claims C-07, C-10 (updated), C-27, C-28, C-29 (`docs/CLAIMS.md`)
- **Owner decision (2026-12-16):** "Approve recommended" (D1–D6 as recommended in the design)
- **Commit(s):** uncommitted (on `eaf6af9`, branch `claude/dapp-phase1-determinism`)
- **Status:** implemented and tested. Full workspace (`cargo test --workspace --release --no-fail-fast`, 2026-12-17): 12,601 passed, 0 failed, 125 ignored. A/B done (Measurements).

## The problem

The program asked for PyTorch's deterministic-algorithms checklist to be audited against
CJC. That list exists because GPU kernels add with atomics in whatever order threads finish.
CJC has no such kernel: every op on the list runs single-threaded in a fixed index order. So
the useful question turned out to be "is the fixed order also the right answer?", and the
audit found that several were not:

- `--mir-opt` changed what programs print (CSE across a reassignment, LICM past a field
  write, loop unrolling leaking a `let`). Same program, two answers depending on a flag.
- The autodiff softmax, layer norm and cross-entropy normalised over the whole batch, so row 0
  of a batch depended on row 1, and the values were wrong for any batched input.
- Axis reductions and sorts on views read the wrong elements or panicked (Scholium had a patch
  since November); a contiguous row view made softmax fail outright.
- `gather` / `scatter` / `index_select` turned index −1 or NaN into 0.

## Alternatives rejected

- Disabling CSE and LICM on `--mir-opt` (design option D1b): hides the bugs, keeps the loop
  unrolling one, and gives up the passes.
- Keeping whole-tensor AD softmax and adding per-row variants (D2b): leaves the existing name
  wrong against its own doc comment and against `Tensor::softmax`.
- Leaving the view bugs for a Scholium merge in Phase 2 (D3b): they break the batch-invariance
  test this step adds (a row as a view must equal the row alone).
- One rule for NaN everywhere now (D5): it is a language decision, deferred to its own step.

## The change

**Optimizer (`crates/cjc-mir/src/optimize.rs`).** One variable-effects walker, `VarEffects`,
that sees every node kind and treats `p.f = v` and `a[i] = v` as writes to `p` and `a`. CSE
scans statements in order and forgets an expression as soon as anything it reads is written
or rebound, and renames only names bound once in the body. LICM refuses to hoist a `let`
whose inputs the loop touches, or whose name could shadow or be shadowed once it moves out of
the loop. An unrolled copy of a body with a top-level `let` is a block, as the pass's own doc
comment already said; a body with no `let` has nothing to leak and is still spliced flat. The
break/continue check looks inside expressions too. The node counter used by pass diagnostics
now counts nested bodies.

**Autodiff (`crates/cjc-ad/src/lib.rs`).** A `rowwise` module holds the softmax, cross-entropy
and layer-norm formulas once, per row of the last axis, and the forward pass, `reforward` and
both backward passes call it. For a 1-D input the row is the whole tensor and the arithmetic is
unchanged, so 1-D bits are identical. `gather` uses one select-along-axis rule for every rank,
forward and backward, also shared.

**Runtime (`crates/cjc-runtime/src/tensor.rs`).** Scholium patch 0003 applied (Scholium is
untouched). Seven raw-buffer fast paths trimmed to `len()`. `checked_index` refuses indices
that are not exact non-negative integers in range; 2-D `gather` / `scatter` check `dim` and
the index shape; `scatter` requires `src` to match the index shape.

## Verification

- `tests/mir_opt_miscompile.rs`, 14 programs, each through AST eval, plain MIR, `--mir-opt`,
  the default pass sequence and six explicit pass orders. 11 fail on `eaf6af9`; the other 3
  are controls (an unchanged duplicate still merges, a true invariant still hoists).
- `tests/batch_invariance.rs`, 15 tests: row i of the batch equals row i alone and row i as a
  view, bitwise, for batch sizes 1, 2, 7, 64, for runtime and AD ops, forward and backward.
  12 fail on `eaf6af9`; the 3 that pass are ops that were already row-wise plus a pin that
  1-D AD values did not move.
- No existing test was changed. A first version wrapped every unrolled copy in a block and
  edited three `cjc-mir` unit tests to match; the full workspace run then failed the CANA
  corpus gate (`bench/cana_ablation`, `gate_selector_rec_plans_unchanged_on_committed_corpus`):
  the selector scores plans by post-optimization node count, the extra block nodes changed
  `unroll_max_8`'s plan for `compute` from `[dce]` to five passes. Blocks are now emitted only
  when the body binds a name, the three test edits are reverted, and the gate passes unchanged.
- Mutation checks, each caught by the new tests (`bench_results/phase1_step4/mutations.txt`):
  CSE without invalidation (3 failures); LICM ignoring field and index writes (4); unrolled
  copies emptied (7); let-bodies spliced flat (2); row-wise AD kernels treating the tensor as one row (4); fractional
  indices accepted (1); softmax using the untrimmed buffer (1); AD gather inner block forced
  to 1 (1).

## Measurements

Interleaved A/B against `37febd4`'s runtime (unchanged in these paths up to `eaf6af9`), 21
rounds, with an old-vs-old control (`bench_results/phase1_step4/`). Control ratios 0.985–1.024.
New ÷ old: `sum` 1e6 1.005, `mean` 1e6 1.015, `add` 1e6 0.997, `sum_axis(1)` 512² 0.874,
`sum_axis(0)` 1.037, `var_axis(1)` 0.985, `softmax` 512² 0.992, `sort_axis(1)` 256² 0.975.
No measurable cost; the 0.874 is most likely drift (the old binary's own median moved from
1.5 ms in the control to 2.0 ms in the A/B). Bits equal in every case.

## Trade-off

CSE and LICM now fire less often in top-level code (any rebinding blocks them). The optimizer
code got longer by one shared walker, but three hand-rolled partial walkers went away. AD
softmax and layer norm on 2-D input give different numbers from before: they were wrong.

## Learning gate

Not run yet: explain-back and a short quiz on CSE invalidation and batch invariance.

## Interview version

**60 seconds.** PyTorch keeps a list of ops that are nondeterministic on GPUs. I checked every
one against our language: none of ours is, because none runs in parallel. But the audit
turned up things that matter more. Our optimizer changed what some programs print: it reused
a computed value after one of its inputs had changed. Our autodiff softmax normalised across
the whole batch, so one example's output depended on the others. I fixed both, and added a
test that defines batching the way JAX's `vmap` does: row i of a batched call must have the
same bits as row i run alone.

**Q1.** Why can CSE not just merge two identical expressions?
**A.** Identical text is not identical value: if `x` is reassigned between `let a = x*3` and
`let b = x*3`, the two differ. CSE must forget an expression when anything it reads changes.

**Q2.** What does "batch-invariant" buy you?
**A.** The answer for one input does not depend on what else was in the batch, so serving,
training and debugging all see the same numbers for the same input.

**Q3.** Why test the row "as a view" as well as alone?
**A.** A zero-copy slice shares the batch's buffer. That exposed three bug classes that a
fresh copy hides: reductions using the wrong strides, and fast paths reading the whole buffer.
