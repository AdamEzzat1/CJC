---
title: "ADR-0050: Exact Second Order by Forward-over-Reverse"
tags: [adr, ad, numerics, determinism]
status: Accepted
date: 2026-12-20
---

# ADR-0050: Exact Second Order by Forward-over-Reverse

- **Status:** Accepted (2026-12-20); owner decision Q4(a) in `docs/program/PHASE3-DESIGN.md`
- **Crates:** `cjc-ad` (`src/lib.rs`: `GradGraph::hvp`, `gradient_and_hvp`, `hessian`, `hessian_diag`,
  `double_backward`, `backward_core`, `forward_op`, `dual_forward`; `src/value.rs`: `GradValue`, `DualTensor`;
  `src/rules.rs`: `Scalar::{Sum, lift, with_tangent_of}`, `KahanSum`, `DualSum`); `cjc-eval` and `cjc-mir-exec`
  (`GradGraph.hessian_diag` method)
- **Plan:** `docs/julia_comparison/ROADMAP.md` P1-1 (reserved this number as ADR-B); DAPP Phase 3 step 3,
  `docs/program/PHASE3-DESIGN.md`; journal `docs/journal/0048-exact-second-order.md`
- **Related:** Scholium job 0002; hazard H-10; issue I-07; claim C-64; journal 0046 (one rule per op, one backward pass)
- **Tests:** `crates/cjc-ad/tests/exact_second_order.rs`; oracle `oracles/hvp.py` (JAX `jvp(grad)`, PyTorch double
  backward, 120-digit nested differences); fuzzer self-check "gradient_and_hvp and backward"

## Context

`hessian`, `hessian_diag` and `double_backward` were central differences of the gradient with a step `eps` (1e-5 by
default). Scholium's sweep on `ebe9cf7` measured a relative error of 3.50e-11, and the "same" Hessian changed with
`eps`. A result that depends on a tuning knob is a determinism hazard (H-10) as well as an accuracy one. The name
`double_backward` claimed AD-over-AD (I-07).

ADR-B in the Julia roadmap asked for forward-over-reverse Hessian-vector products and a `Jet<N>` Taylor type.

## Options considered

1. **A second backward pass written for `Dual`.** A 40-arm copy of `backward`, run on dual tensors. Rejected: journal
   0046 had just removed the duplicate derivative rules; a second pass would bring the drift back (H-11).
2. **Reverse-over-reverse** (PyTorch's `create_graph=True`): record the backward pass as graph nodes and differentiate
   them. Rejected: it grows the graph during `backward`, needs every pullback to be expressed in graph ops, and the
   graph's node order would depend on whether a second derivative is wanted.
3. **Forward-over-reverse on the one backward pass** (chosen). The backward pass and the forward ops are generic over a
   value type; run once on `Tensor` they are the ordinary pass, run on `DualTensor` they give `(g, Hv)`.
4. **Keep the finite differences under `*_fd` names.** Declined by the owner (Q4(a)): the exact versions replace them.

## Decision

### D1: One forward and one backward pass, generic over `GradValue`

`forward_op` and `backward_core` are written once, over `V: GradValue` (`Tensor` or `DualTensor`). `backward` calls
`backward_core` with `V = Tensor`; `gradient_and_hvp` calls it with `V = DualTensor`. Row-wise kernels (softmax,
cross-entropy, layer and batch norm) are generic over `S: Scalar` (`f64` or `Dual`), and each reduction goes through
`S::Sum`: Kahan on `f64`, and Kahan on each part separately for `Dual`.

### D2: The value part is the ordinary pass, to the bit

Every `DualTensor` op computes its value part exactly as `Tensor` does. So the first output of `gradient_and_hvp` is
`backward`'s gradient, bit for bit; the fuzzer checks this on every graph.

### D3: Where a rule's expression differentiates badly, the rule gives its tangent

`Scalar::lift(value, slope)` supplies a function's value and its own derivative, and `with_tangent_of` takes the value
from one expression and the tangent from another. On `f64` neither changes anything (the closures are not called), so
first-order bits do not move. Used for:

- the slopes of sigmoid, tanh and SiLU, whose second derivatives are `-σ' tanh(x/2)`, `-2 tanh tanh'` and
  `σ'(2 - x tanh(x/2))` (differentiating `s / (1 + s)²` cancels near 0; SiLU's `1 / (1 + e^-x)` overflows to NaN);
- an elementwise op's forward tangent, which is its own pullback of the tangent (`f'(x) t`), not the derivative of the
  value's expression (sigmoid at -906 gave NaN);
- cross-entropy's backward, whose quotient-rule tangent cancels its two large terms.

### D4: The API

- `hvp(loss, param, v)` and `gradient_and_hvp(loss, param, v)` take `&self` and do not change the graph.
- `hessian(loss, param)` is `n` products with unit vectors, shape `[n, n]`; `hessian_diag(loss, param)` lost its `eps`;
  `double_backward` is `hessian_diag`.
- Kinks (relu, abs, clamp, elu, selu at the switch) have zero curvature, as in JAX.
- Ops whose value cannot be recomputed from the graph (`StructField`, `MapLookup`) give an error on the path from the
  parameter to the loss.
- `.cjcl`: `g.hessian_diag(loss, p)` and `g.hessian_diag(loss, p, eps)`; `eps` is accepted for compatibility, must be a
  Float, and is not used.

`Jet<N>` (Taylor mode, n-th derivatives) is not part of this ADR.

## Measured cost

Interleaved A/B, `e297a1b` against the new code, first-order work only (`cjc-ab-bench`, thread cycles, release,
Windows 11, 2026-12-20; `bench_results/phase3_step3/`). The machine was noisy, ranges ±20-60%:

| Case | Rounds | new / old (median) |
|---|---|---|
| `chain_fwd` | 15 | 1.00 |
| `chain` (8 elementwise ops, 20,000 values, backward) | 15 | 1.00 |
| `gelu_fb` | 15 | 1.01 |
| `exp_fb` | 15 | 1.15 |
| `tanh_fb` | 9 | 1.03 |
| `mlp_tanh` | 9 | 0.93 |
| `mlp_sigmoid` | 9 | 0.97 |
| `layer_tanh` | 9 | 0.98 |
| `small` (400 scalar nodes) | 9 | 0.90 |

Every range straddles 1 and every output is bit-equal: no measurable first-order cost from the generic passes.

One `gradient_and_hvp` against one `backward` on the same graph: fused MLP layer 3.0×, unfused 4.7×, the elementwise
chain 7.0× (per-element `Dual` values where `f64` has unrolled loops). Not measured: `hessian_diag` against the old
finite differences (2 forward and 2 backward passes per element), since they do not compute the same quantity.

## Consequences

- Every second-order result changes bits (from finite differences to exact). No golden pinned one.
- A new op must be written once in `forward_op` and once in `backward_core`, generically; there is no other place to
  add it, and a missing `GradValue` method is a compile error.
- A rule whose derivative expression loses digits must give its tangent with `lift` or `with_tangent_of`; the H·v
  oracle (`oracles/hvp.py`) is how that is found.
- `hessian_diag` costs `n` H·v products (each 3-7 backward passes, measured above); it was `2n` forward and backward
  passes with finite differences.

## Verification

- `crates/cjc-ad/tests/exact_second_order.rs`, 8 tests: Scholium's `second_order_exact` reference within 1e-13;
  cross-entropy's Hessian `diag(p) - p pᵀ` within 4e-16; ⟨u, Hv⟩ = ⟨Hu, v⟩ on five graph families; the gradient part
  equals `backward` to the bit; linearity under doubling to the bit; determinism and no change to the graph; zero
  curvature at kinks; errors for a wrong shape and an unrecomputable op.
- Fuzzer (`cjc-difffuzz grad`, 19,915 graphs): first-order bits unchanged from `e297a1b`; the self-check
  "gradient_and_hvp and backward" reports no disagreement.
- `oracles/hvp.py` against JAX, PyTorch and a 120-digit reference, first 2,000 fuzzer seeds (1,791 graphs): no "CJC
  wrong"; 80 graphs miss the first-order tolerance where a teacher also does, with CJC's error at most 16 times that
  teacher's. In the sigmoid, SiLU and tanh groups the teachers are up to 1.1e14 tolerances out, CJC 0.1-0.76.
- Workspace suite: 12,820 passed, 0 failed, 125 ignored (380 binaries).
