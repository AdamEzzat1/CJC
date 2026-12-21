# 0017: `ln` and `silu` round the same way on every path

- **Date:** 2026-12-19
- **Phase / step:** Phase 2, decisions G2 and G3 of journal 0013
- **Claims:** C-42
- **Owner decision (2026-12-19):** "Commit, then G2 and G3"
- **Commit(s):** the commit that adds this file (on `748f426`, branch `claude/dapp-phase2-fuzzer`)
- **Status:** workspace suite 12,688 passed, 0 failed, 125 ignored (355 binaries; 2 new tests)

## The problem

| | One path | All others |
|---|---|---|
| **G2** gradient of `ln` | `backward_with_seed`: `g * (1 / x)` | `backward`, dual numbers: `g / x` |
| **G3** value of `silu` | `GradGraph::silu`: `x * (1 / (1 + exp(-x)))` | `reforward`, `Tensor::silu`, the fused layers: `x / (1 + exp(-x))` |

So the same gradient had other last bits depending on the backward pass, and a graph changed its value when it
was recomputed with the same input.

## What changed

The odd path now computes what the others do (`crates/cjc-ad/src/lib.rs`, one line each). One division rounds
once, the reciprocal twice. Journal 0010 removed the same pattern from tensor / scalar.

`g * (1 / x)` was also infinite for `x` below about 5.6e-309, where `g / x` can be finite.

## Which results move

- `grad_graph_silu`: the value, in the last bit, and everything computed from it.
- `ln` through `backward_with_seed`: the gradient, in the last bit. `backward` is unchanged.

No existing test or golden changed.

## Checks

- Two tests in `crates/cjc-ad/tests/fuzzer_findings.rs`. Both fail on the old code.
- The fuzzer has one exception left for gradients against themselves: the sign of a zero (below). `tier_e.rs`
  fails on every other difference.
  On the old code it reports both bugs in 1,994 graphs: 31 with `ln` and 75 with `silu`.
- New code against itself: 99,529 graphs (seeds from 520,000,000), 40,321 also as scripts,
  no difference apart from the sign of a zero, which is not compared between the two backward passes.
- PyTorch, JAX and the 80-digit reference: 2,990 graphs (seeds from 510,000,000), nothing new. What remains is known:
  `batch_norm` (G5), `pow(x, 0)` (G4) and lost digits in tails.
- Scholium `sweep`: **138 of 141**, was 136. Both `ln` failures are gone and nothing new fails. Ledger intact, last
  hash `3ae90ab701017567fdc1e25d7d3a719c43481430f6cdc140241c6c53266d8291`.

Evidence: `bench_results/phase2_g2_g3/`.

## Limits

- **The two backward passes can still differ in the sign of a zero.** `backward` adds into zeros and never gives
  -0.0; `backward_with_seed` can. The fuzzer skips this on purpose (`plain_zero`), and Scholium reports it for
  `clamp`: 2 of its 3 remaining failures. The third is the approximate Hessian, Scholium job 0002. Fixed in journal
  0046: there is one backward pass, and `plain_zero` is gone.
- The speed was not measured. Both changes remove work: one multiplication, and for `ln` one temporary tensor.
- `log2` computes `g * (1 / (x * ln 2))` in both passes. The bits agree, with one rounding more than needed. Not changed.
