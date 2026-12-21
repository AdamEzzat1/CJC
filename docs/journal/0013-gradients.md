# 0013: PyTorch, JAX, exact arithmetic and Scholium judge the gradients

- **Date:** 2026-12-19
- **Phase / step:** Phase 2, step 4 (tier E)
- **Claims:** C-42
- **Commit(s):** the commit that adds this file (on `ede8bc6`, branch `claude/dapp-phase2-fuzzer`)
- **Status:** workspace suite 12,676 passed, 0 failed, 125 ignored (352 binaries; 7 new tests)

## What it does

`cjc-difffuzz grad` writes random autodiff graphs: one to eight operations out of all 38, with values
shared between operations, broadcasting, and views such as transposes. Each graph is checked three ways:

1. **CJC against itself**, to the bit: `backward` and `backward_with_seed`, a second backward pass,
   `reforward` and a fresh graph, and the same graph as a script through every executor.
2. **`oracles/grad.py`**: PyTorch, JAX, and a reference that decides. The reference has no derivative
   formula. It evaluates the forward definitions at 80 digits and takes central differences, so it cannot
   repeat a formula mistake that CJC and a teacher share.
3. **`oracles/scholium.py`**: `scholium check` on the same operations and shapes. Scholium is only called.

## Three bugs, fixed

All three gave a wrong gradient without a warning.

| Bug | Cause | Reached from scripts |
|---|---|---|
| A value used directly and through a transpose, as in `x^T x`, got the second gradient in the wrong element order | `Tensor::add_assign_unchecked` read the buffer in storage order and ignored views | yes |
| `cat` of 3-D tensors on axis 1 or 2 mixed up elements, in the value and in the gradient | a fallback that joined the flat data | yes |
| `StructField` and `MapLookup`: `backward` ignored which field was read. It gave the gradient to every field, or panicked | the index was unused; `backward_with_seed` was right | no, Rust only |

Both backward passes now share one rule for `cat` and one for fields. Regression tests:
`crates/cjc-ad/tests/fuzzer_findings.rs` (4 tests). Other results keep their bits.

## Found, not changed: these need a decision

G1 was fixed the same day (journal 0016), and so were G2 and G3 (journal 0017), G4 (journal 0018) and
G5 (journal 0019).

| | Finding |
|---|---|
| **G1** | `cross_entropy`: the gradient `softmax - targets` is right only if each row of targets sums to 1. The value accepts any targets, so for others value and gradient disagree. PyTorch and JAX give `softmax * sum(targets) - targets` |
| **G2** | `ln`: `backward` computes `g / x`, `backward_with_seed` computes `g * (1 / x)`. The last bit can differ |
| **G3** | `silu`: `reforward` computes `x / (1 + exp(-x))`, the first pass `x * (1 / (1 + exp(-x)))`. The last bit can differ |
| **G4** | `pow(x, 0)` at `x = 0` has the gradient NaN. PyTorch gives 0, JAX NaN as well |
| **G5** | `batch_norm` normalises the whole tensor instead of each feature. Known before, `DETERMINISM-HAZARDS.md` |

Accuracy in the tails is the known Scholium job 0001, for example `1 - tanh(x)^2` at `x = -34` gives 0. Fixed for sigmoid and tanh in journal 0047; SiLU and GELU still compute `1 - s` and `1 - tanh²`.
CJC and at least one teacher usually lose the same digits. It is also seen in `softmax`, `layer_norm`,
`gelu` and the fused layers.

## Evidence

Everything is in `bench_results/phase2_step4/`.

- **Campaign:** 11,941 graphs (seeds from 80,000,000), 4,755 of them also as scripts. Against itself: only
  G2 (149 graphs) and G3 (413). Against the reference: G1, G4, G5, the tails, and one graph that is
  1.5 times over the estimated rounding (seed 80002099, relative error 1e-13, a small difference of large
  terms). That one counts as rounding; the tolerance was not changed for it.
- **Scholium:** 800 checks on 28 operations. The 36 failures are G2 and signed zeros: `backward` gives
  +0.0 where `backward_with_seed` gives -0.0. Fixed in journal 0046: one backward pass.
- **Planted faults:** 15 of 15 found, the control is clean. They include a sign error in both backward
  passes, the exit criterion of this step, and the three fixed bugs put back.

| Found by | Faults |
|---|---|
| `grad.py` | all 15 |
| Scholium | 9: both sign errors of `sub`, `cos`, `log2`, `gelu`, `mean`, `clamp`, `softmax`, broadcasting |
| CJC against itself | 1: the sign error in `backward` only |

Scholium checks one operation at a time, so it cannot see a fault in how gradients of a shared value add
up. It also missed an error of one part in a million in `pow`.

## Limits

- The transposed-view bug, put back, was caught by only 1 graph of 1,500. A short run could miss it; the
  regression test does not.
- At a kink, such as `relu(0)`, there is no exact answer. CJC then only has to agree with PyTorch or JAX.
- The verdict "accuracy lost, as in a teacher" compares CJC with a teacher, so it would also hide a formula
  mistake that both share if it is small. The report lists those graphs.
- Second derivatives and `jacobian` are not covered (Scholium job 0002, Phase 3).
- The speed of `cat` was not measured.
