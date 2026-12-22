# 0046: one copy of each derivative rule, and one backward pass

- **Date:** 2026-12-20
- **Phase / step:** Phase 3, step 1 (Scholium job 0003), `docs/program/PHASE3-DESIGN.md`
- **Claims:** C-62
- **Owner decision (2026-12-20):** "Approve recommended" (design §6, Q1–Q7), then "Commit, then step 1"
- **Commit(s):** the commit that adds this file (on `ec57142`, branch `claude/dapp-phase3-autodiff`)
- **Status:** workspace suite 12,808 passed, 0 failed, 125 ignored (378 binaries, the fuzzer crate included)

## What changed

| Before | Now | Where |
|---|---|---|
| Each activation's forward value written 4 times (constructor, `reforward`, two fused layers) and its derivative 4 times (two backward passes, each with a fused and an unfused copy); GELU's constant 22 times | each elementwise op's forward value and pullback once, in `rules.rs` | `crates/cjc-ad/src/rules.rs` (new) |
| two backward passes, `backward` and `backward_with_seed` | one, `backward_from(loss, seed)`; `backward` seeds it with ones | `crates/cjc-ad/src/lib.rs` |
| `backward` added a parameter's gradient to +0.0, so -0.0 became +0.0; `backward_with_seed` did not | a slot of zeros takes the gradient as it is, later passes add | `backward_from` |
| fused layers: `(g * o) * (1 - o)` for sigmoid (and likewise silu, selu); relu gave `0.0` where the unfused op gives `g * 0` | the unfused rule, `g * (o * (1 - o))`, `g * 0` | `rules::activation_pullback` |
| fused layers: bias gradient a plain `+=` sum | Kahan, through `unbroadcast`, as the unfused `add` and every reduction | `mlp_affine_backward` |
| `Tensor::gelu` and `kernel::gelu_raw` two copies of GELU | `Tensor::gelu` calls `gelu_raw` | `crates/cjc-runtime/src/tensor.rs` |
| no way to read a tensor's elements without a copy from outside the runtime | `Tensor::with_slice(f)` | `crates/cjc-runtime/src/tensor.rs` |

`lib.rs` went from 4,494 to 3,000 lines; `rules.rs` has 304.

### The rule module

Each op of the enum `Elementwise` has `fwd(x)` and `pullback(x, y, g)`, generic over a trait `Scalar` that `f64` and `Dual`
implement. Its methods are named as `dmath`'s (`det_exp`, `det_tanh`, ...): the source guard
`no_platform_libm_in_library_code` reads `.exp()` as platform libm, and rightly cannot tell a trait method from it. On `f64` each rule is the expression the copies used, in the same order, so it keeps their bits (test
`shared_rules_keep_the_old_bits` compares against the old formulas, copied by hand, on 423 inputs and 7 gradients, edges
included). On `Dual` the same code carries a tangent; that is what step 3 (exact second order, job 0002) runs.

A pullback takes the output `y` as well as the input, because some rules use it (`exp`: `g * y`; `sqrt`: `g * (0.5 / y)`),
and it returns the gradient rather than a slope, because `ln` is `g / x`: `g * (1 / x)` rounds twice.

Branches (`relu`, `abs`, `elu`, `selu`, `clamp`) test the primal value only. At a kink the slope is 0, as in JAX.

`Dual` gained `Copy` and a `Scalar` impl with `tanh` (derivative `1 / cosh²`, which keeps its digits in the tails, unlike
`1 - tanh²`) and `log2`. Nothing used `Dual` in the backward pass before, so no result moves because of it.

**Alternative rejected:** keeping two passes and testing that they agree. They were tested (journal 0041) and still drifted in
the sign of zero; a test can only find a disagreement after it has been written twice.

### Which bits move

Against a build of `ec57142`, the gradient fuzzer's 19,915 graphs (seeds from 940,000,000):

- **The sign of zero**, in 1,873 graphs: parameter gradients that are exactly -0.0 are now -0.0. Every op can produce
  one (`mul`, `clamp`, `relu`, `pow` most often).
- **Values**, in 494 graphs, all of them with a fused layer: the activation rounding above, and the Kahan bias sum.
  Sigmoid, silu and selu move by about an ulp in `dz`; a gradient that is a cancellation of larger terms can move more in
  relative terms (largest 4.6e-3, an element where both versions are within the judge's tolerance).
- Forward values: none.

The 80-digit judge (`oracles/grad.py`, PyTorch, JAX) gives the same verdicts before and after on the 494 graphs whose values
moved: no new finding, the known tail cases of job 0001 and journal 0013 only. Evidence:
`bench_results/phase3_step1/`.

The golden matmul hash does not depend on any of this.

## Checks

- `crates/cjc-ad/tests/one_rule_per_op.rs`, 8 tests: old bits kept by the shared rules; `backward` keeps a -0.0 (fails on the
  old code); `backward` equals `backward_with_seed(ones)` to the bit; a second backward adds and keeps signs; fused
  `mlp_layer` and `mlp_layer_matmul` have the gradients of the same layer built from `matmul`, `transpose`, `add` and the
  activation op, to the bit, for all 9 activations (fails on the old code); the `Dual` tangent agrees with the pullback
  within 1e-12 relative (outside the tails of job 0001); `reforward` reproduces every op; `Tensor::gelu` is the rule.
- The gradient fuzzer no longer forgives the sign of zero between the two entry points (`plain_zero` is gone from
  `fuzz/difffuzz/src/grad.rs`): 19,915 graphs, 0 disagreements.
- Workspace suite, release, the fuzzer crate included (it is whole again since journal 0045): 12,808 passed, 0 failed,
  125 ignored (378 binaries). A first run failed one test, `no_platform_libm_in_library_code`, which read the trait's
  `.exp()` as platform libm; the methods were renamed `det_*`, and the run was repeated on the final code.

## Speed

Interleaved A/B against `ec57142`, release builds, 9 rounds, thread cycles (`QueryThreadCycleTime`, not wall clock: the
machine was loaded and wall-clock ranges reached 0.7–2.4×). Ratio new / old, median and range:

| Case | What | Ratio | Range | Bits |
|---|---|---|---|---|
| `chain` | 8 elementwise ops on 20,000 values, forward and backward | 0.82 | 0.74–0.93 | equal |
| `chain_fwd` | the same, forward only | 1.01 | 0.75–1.20 | equal |
| `tanh_fb` | one `tanh`, forward and backward | 0.85 | 0.72–1.08 | equal |
| `exp_fb` | one `exp` | 0.88 | 0.74–1.07 | equal |
| `gelu_fb` | one `gelu` | 0.92 | 0.79–1.11 | equal |
| `mlp_tanh` | `mlp_layer_matmul`, [64,32] to 64 to 16, tanh | 0.99 | 0.72–1.10 | differ (bias sum) |
| `mlp_sigmoid` | the same, sigmoid | 0.87 | 0.69–1.16 | differ |
| `layer_tanh` | `mlp_layer` then `matmul` | 0.94 | 0.62–1.29 | differ |
| `small` | 400 scalar nodes | 0.88 | 0.71–1.06 | equal |

No case is slower in its median; the ranges are wide (another session's builds), so only `chain` is clearly faster.
Evidence: `bench_results/phase3_step1/ab_final.txt`, `bench.rs`.

The first version was slower (`exp` forward and backward 1.42×): it copied `x`, `y` and `g` into new vectors for every
op. `Tensor::with_slice` borrows them instead, and each tensor chooses its rule once, not once per element.

## Limits

- Structural and row-wise ops (`matmul`, `softmax`, `layer_norm`, `cat`, ...) were already one copy each; they are not
  generic over `Scalar` yet. Step 3 needs their tangent rules.
- `pinn.rs` has its own MLP forward (`mlp_forward_flat`, Kahan dot products) for the PINN trainers; it is a different
  computation, not a copy of a rule, and is left alone.
- Scholium's record of job 0003 is updated in step 7, through the scratch clone and a PR.
