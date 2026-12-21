# 0048: second order is exact (forward-over-reverse)

- **Date:** 2026-12-20
- **Phase / step:** Phase 3, step 3 (Scholium job 0002), `docs/program/PHASE3-DESIGN.md`
- **Claims:** C-64
- **ADR:** ADR-0050 (`CJC-Lang_Obsidian_Vault/13_ADRs/ADR-0050 Exact Second Order by Forward-over-Reverse.md`)
- **Owner decision (2026-12-20):** "Commit, then step 3"; Q4(a): the exact versions replace the finite differences
  under the same names
- **Commit(s):** the commit that adds this file (on `e297a1b`, branch `claude/dapp-phase3-autodiff`)
- **Status:** done; workspace suite 12,820 passed, 0 failed, 125 ignored (380 binaries)

## What changed

`hessian`, `hessian_diag` and `double_backward` were central differences of the gradient with a step (`eps = 1e-5`):
relative error 3.50e-11 on `ebe9cf7`, and a result that moved with `eps` (hazard H-10). They are now exact up to
rounding, with no step anywhere.

**How.** Forward-over-reverse: push a tangent `v` through the forward pass, then run the backward pass on (value,
tangent) pairs. The value parts are the gradient; the tangent parts are H·v. Journal 0046 left one forward copy and
one backward pass, so they are made generic instead of copied:

- `crates/cjc-ad/src/value.rs` (new): the trait `GradValue` (the 18 tensor operations a pass needs) for `Tensor` and
  for `DualTensor`, a value tensor plus a tangent tensor. Every `DualTensor` op computes its value part exactly as
  `Tensor` does; the tangent follows the product and quotient rules (`a b' + a' b`, `(a' b - a b') / b²`,
  `A B' + A' B` for matmul).
- `crates/cjc-ad/src/lib.rs`: `forward_op` and `backward_core` are generic over `V: GradValue`. `backward` is
  `backward_core` on `Tensor`; `gradient_and_hvp` is `backward_core` on `DualTensor` after `dual_forward`, which
  recomputes only the nodes that depend on the parameter. The row-wise kernels (softmax, cross-entropy, layer and batch
  norm) and the scatter-style backward helpers are generic over `S: Scalar`.
- `crates/cjc-ad/src/rules.rs`: `Scalar` gained `type Sum`, a compensated sum: `KahanAccumulatorF64` for `f64`, and
  `DualSum` (Kahan on each part) for `Dual`. So reductions on dual values are as careful as on plain ones.

**The API** (purposeful changes):

| Before | Now |
|---|---|
| `hessian(&mut self, loss, p)`, finite differences | `hessian(&self, loss, p)`, rows H·e_i |
| `hessian_diag(&mut self, loss, p, eps)` | `hessian_diag(&self, loss, p)` |
| `double_backward(&mut self, loss, p)` | `double_backward(&self, loss, p)`, the same as `hessian_diag` |
| — | `hvp(&self, loss, p, v)`, `gradient_and_hvp(&self, loss, p, v)` |
| `.cjcl` `g.hessian_diag(loss, p, eps)` | also `g.hessian_diag(loss, p)`; a third argument must be a Float and is not used |

None of them changes the graph; the old ones moved each parameter element and restored it. Ops whose value cannot be
recomputed (`StructField`, `MapLookup`) give an error if they lie between the parameter and the loss. Kinks (relu,
abs, clamp, the switch of elu and selu) have zero curvature, as in JAX.

**Alternatives rejected.** A second backward pass written for dual tensors: the 40-arm copy journal 0046 had just
removed. Reverse-over-reverse, as PyTorch does: it records the backward pass as new nodes, so the graph would change
shape depending on whether a second derivative is wanted.

### What the oracle found, and the fixes

`oracles/hvp.py` (new) judges each H·v against JAX (`jvp` of `grad`, forward-over-reverse as here), PyTorch (double
backward) and a reference that takes no derivative formula from anyone: `grad.py`'s gradient by central differences
(step 1e-25), at 120 digits, differenced again along `v` (step 1e-20). The tolerance is `grad.py`'s condition-aware one.

Its first run, on 279 graphs, found three things in CJC. Generic code had made each one a plain consequence of
differentiating a correct first-order expression:

| Finding | Cause | Fix |
|---|---|---|
| NaN at sigmoid(-906) | the forward tangent differentiated `1 / (1 + e^-x)`: `e^906` overflows | an elementwise op's tangent is its own slope times the tangent (`f'(x) t`), from the same rule as the backward |
| tanh, sigmoid: 1e-9 relative error near 0 | differentiating `s / (1 + s)²` cancels | the rule gives its own second derivative through `Scalar::lift`: `-σ' tanh(x/2)`, `-2 tanh tanh'`, and for SiLU `σ'(2 - x tanh(x/2))` |
| cross-entropy: 1.6e-10 relative error, 4,230× the tolerance | the quotient rule on the backward's `(e_j T - t_j E_j) / z` cancels its two large terms | `with_tangent_of`: the value from that expression, the tangent from the same function as `p T - t q` |

On `f64` the closures of `lift` and `with_tangent_of` are never called, so no first-order bit moves (checked below).
The reference itself needed one change: at 80 digits, two nested differences leave about 1e-35 of noise, which the
judge reported against exact zeros. It now runs at 120.

### Which bits move

Every Hessian, diagonal and `double_backward` result. Nothing else: on the 19,915 fuzzer graphs (seeds from
940000000) every value and gradient is the same bit as at `e297a1b`.

## Checks

- `crates/cjc-ad/tests/exact_second_order.rs`, 8 tests: Scholium's `second_order_exact` case (f = Σ sin(x)·x) within
  1e-13 with exact zeros off the diagonal; cross-entropy's Hessian `diag(p) - p pᵀ` within 4e-16; ⟨u, Hv⟩ = ⟨Hu, v⟩
  within 1e-13 on five graph families (mlp, row-wise, elementwise, structure, fused); the gradient part of
  `gradient_and_hvp` equals `backward` to the bit; H(2v) = 2 H(v) to the bit; repeated calls give the same bits and leave
  the graph alone; zero curvature at kinks; errors for a wrong-shape `v` and for an op that cannot be recomputed.
- **Purposeful test change:** `crates/cjc-ad/tests/hessian_broadcast_fix.rs` called `hessian_diag(.., 1e-5)` 13 times;
  the `eps` argument is gone. Its tolerances are unchanged.
- Fuzzer (`cjc-difffuzz grad`): each parameter now also draws a direction (drawn last, so every earlier graph is the
  same), and a new self-check compares `gradient_and_hvp`'s gradient with `backward`'s bit for bit: 19,915 graphs, 0
  disagreements. `oracles/py/grad_batch.py --hvp` gives the teachers' H·v.
- H·v judge on the first 2,000 graphs: 1,791 graphs with an H·v, exit 0, no "CJC wrong". 80 graphs
  (4.5%) are "accuracy lost, as in a teacher": an element outside the tolerance where PyTorch or JAX is also outside it
  and CJC's error is at most 16 times that teacher's (50 mixed graphs, 8 layer_norm, 7 batch_norm, 6 cross_entropy, 6
  gelu, 2 softmax, 1 pow). The tolerance models first-order rounding only. On the 300-graph sample checked by hand, CJC
  was within about 2 times the better teacher or more accurate; the 80 are not all ranked. Among the elements that
  pass, CJC's largest error is 1 tolerance in every group. The teachers' second derivatives of sigmoid, SiLU and tanh
  come from the output-based slope and are up to 1.1e14 tolerances out (CJC: 0.1, 0.76, 0.11).
- Workspace suite, release, the fuzzer crate included: 12,820 passed, 0 failed, 125 ignored (380 binaries);
  `determinism_source_guards` 6 of 6. No new warning.
- `rules::activation_fwd` and `rules::activation_pullback` (added in journal 0046, never released) are removed: the
  generic copies in `lib.rs` are the only ones. Journal 0046 still names the old function, as it was then.

## Speed

Interleaved A/B, `e297a1b` against new, first-order work (`cjc-ab-bench`, thread cycles, release, Windows 11,
2026-12-20). The machine was noisy: ranges of ±20-60%. With 15 rounds the medians of new / old are `chain_fwd` 1.00,
`chain` 1.00, `gelu_fb` 1.01, `exp_fb` 1.15; with 9 rounds the others are `tanh_fb` 1.03, `mlp_tanh` 0.93,
`mlp_sigmoid` 0.97, `layer_tanh` 0.98, `small` 0.90. Every range straddles 1, and the bits are equal in every case: no
measurable change. Making the passes generic did not cost first-order speed that this method can see.

One `gradient_and_hvp` costs 3.0 to 7.0 `backward` passes on the same graph (median thread cycles): fused MLP layer
3.0, unfused 4.7, a chain of eight elementwise ops on 20,000 values 7.0. The chain pays for per-element `Dual` values
where the f64 path has unrolled loops. Finite differences took two forward and two backward passes per parameter element, so `hessian_diag` may now cost
about the same or up to about twice as much; that was not measured, since the old result was not the same quantity.

Evidence: `bench_results/phase3_step3/`.

## Learning gate

Prepared on `15d911d`: `DualTensor::mul_elem` (`crates/cjc-ad/src/value.rs`) as a `todo!()`, with
`crates/cjc-ad/tests/gate_mul_elem.rs` (4 tests: H = 2I for Σ x⊙x exactly, no curvature against a constant, two products
in a row against the closed form 2w²v and `backward` to the bit, and the reference's bits on a mixed graph, within 3 ulp
of mpmath). With the `todo!()` the 4 gate tests and 5 of the 8 `exact_second_order` tests fail. Scholium's sweep, from
the scratch clone pointed at `15d911d`, passes 141 of 141, `second_order_exact` included (rel err 1.29e-16).

**Owner decision (2026-12-20):** "give me the answers for now so I can study it and move to the next step". The
reference body was restored unchanged and explained (product rule from (a + a'ε)(b + b'ε), ε² = 0). **Not run as a
gate**; studied. The test file stays as a regression test.
