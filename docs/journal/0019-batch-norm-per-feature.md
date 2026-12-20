# 0019: `batch_norm` normalises each feature

- **Date:** 2026-12-19
- **Phase / step:** Phase 2, decision G5 of journal 0013
- **Claims:** C-42
- **Owner decision (2026-12-19):** "Commit, then G5"
- **Commit(s):** the commit that adds this file (on `4c9625f`, branch `claude/dapp-phase2-fuzzer`)
- **Status:** workspace suite 12,692 passed, 0 failed, 125 ignored (355 binaries; 2 new tests)

## The problem

The documentation of `GradGraph::batch_norm` promised one mean and one variance per feature, over the batch. The code took
one mean and one variance of the whole tensor. A feature with large values therefore flattened all others.

## What changed

Batch normalization is `layer_norm` of the transposed data, so it now uses that rule, forward and backward
(`rowwise::batch_norm` in `crates/cjc-ad/src/lib.rs`). This also removes two copies of the backward code.

**Alternative rejected:** keep the code and change the documentation. Then the name would promise what PyTorch and JAX
users expect and do something else.

## Which results move

- **Every input with more than one feature: the value and the gradient.** `grad_graph_batch_norm` in scripts too.
- Inputs with one feature, `[n]` and `[n, 1]`: none, to the bit.
- The builtin `batch_norm(x, mean, var, gamma, beta, eps)` is another function and is unchanged.

In this repository only tests, the fuzzer and the judges call `grad_graph_batch_norm`. No expected value in a test changed.

## Checks

- Two tests in `crates/cjc-ad/tests/fuzzer_findings.rs`: each feature equals that feature alone, to the bit, for 2-D and 3-D
  inputs, in the value, after `reforward` and in both gradients; and one feature keeps the bits of `layer_norm`.
  Both fail on the old code, the second because of its check of a batch of one row.
- The last exceptions for wrong values are gone from `oracles/grad.py`, and the generator now uses `batch_norm` of any
  shape inside larger graphs. Seeds of `cjc-difffuzz grad` from before therefore give other graphs.
- PyTorch, JAX and the 80-digit reference, seeds from 550,000,000. Old code: 13 of 995 graphs wrong, 62 with `batch_norm`.
  New code: 0 of 5,982, 404 with `batch_norm`. The new run includes the seeds of the old one. What remains is lost
  digits in tails (Scholium job 0001).
- Against itself: 49,765 graphs (seeds from 560,000,000), no difference apart from the sign of a zero (journal 0017).
- Scholium `sweep`: the same 138 of 141. It has no case for `batch_norm`.

Evidence: `bench_results/phase2_g5/`.

## Limits

- **A batch of one row gives zeros and no gradient.** That follows from the definition. PyTorch refuses it in training.
- With three or more axes every position is its own feature. PyTorch's `BatchNorm1d` on `[N, C, L]` also averages
  over `L`.
- There are no running averages for inference, no scale and no shift. Build them from other operations.
- The speed was not measured. The transposing copies the data.
