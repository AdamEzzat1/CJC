# 0016: The `cross_entropy` gradient is right for targets with any sum

- **Date:** 2026-12-19
- **Phase / step:** Phase 2, decision G1 of journal 0013
- **Claims:** C-42
- **Owner decision (2026-12-19):** "Commit, then fix G1"
- **Commit(s):** the commit that adds this file (on `d992970`, branch `claude/dapp-phase2-fuzzer`)
- **Status:** workspace suite 12,686 passed, 0 failed, 125 ignored (355 binaries; 2 new tests)

## The problem

The loss of one row is `-sum(t * log_softmax(x))`. Its gradient is `softmax(x) * sum(t) - t`. CJC used
`softmax(x) - t`, which assumes that the row of targets sums to 1. The loss never checked that, so for other
targets the gradient belonged to a different function. No warning.

| Row of targets, two equal logits | Before | Now |
|---|---|---|
| one-hot `[1, 0]` | `[-0.5, 0.5]` | the same |
| class weight `[3, 1]` | `[-2.5, -0.5]` | `[-1, 1]` |
| masked `[0, 0]`, the loss ignores it | `[0.5, 0.5]` | `[0, 0]` |

## What changed

`rowwise::cross_entropy_backward` in `crates/cjc-ad/src/lib.rs`. Both backward passes call it, so comparing the
two could not show the mistake. The loss value is unchanged, and targets still get no gradient.

**Alternative rejected:** an error for targets that do not sum to 1. It needs a tolerance, and it forbids masks and
class weights, which PyTorch and JAX accept.

## Which results move

- One-hot rows: none. Their sum is exactly 1.0, and a test compares the bits.
- Rows of probabilities whose sum rounds to 1 plus or minus an ulp: the last digits can move.
- Other rows: the gradient was wrong and is now right. **Training with masked or weighted rows changes.**

## Checks

- Two tests in `crates/cjc-ad/tests/fuzzer_findings.rs`. The one for arbitrary sums fails on the old rule.
- The exception for `cross_entropy` is gone from `oracles/grad.py`, and the generator now puts such targets into
  larger graphs too. Seeds of `cjc-difffuzz grad` from before therefore give other graphs.
- PyTorch, JAX and the 80-digit reference, seeds from 500,000,000 (`bench_results/phase2_g1/`):

  | Rule | Graphs | With `cross_entropy` | Wrong because of it |
  |---|---|---|---|
  | old | 1,000 | 88 | 9 |
  | new | 5,970 | 599 | 0 |

  The same 1,000 seeds with the new rule: 0. What remains is known: `batch_norm` (G5), `pow(x, 0)` (G4) and lost digits in tails.
- Scholium `sweep`: the same 136 of 141. It has no case for `cross_entropy`.

## Limits

- `grad_graph_cross_entropy` is the only loss that was wrong. `cross_entropy_loss` gives a value, not a gradient.
- The cost, one sum per row, was not measured.
