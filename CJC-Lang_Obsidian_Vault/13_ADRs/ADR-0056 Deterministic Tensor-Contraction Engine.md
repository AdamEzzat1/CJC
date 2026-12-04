---
title: "ADR-0056: Deterministic Tensor-Contraction Engine"
tags: [adr, determinism, runtime, einsum, tensor-network, quantum, ad]
status: Accepted
date: 2026-12-04
---

# ADR-0056: Deterministic Tensor-Contraction Engine

- **Status:** Accepted (2026-12-04)
- **Crates:** `cjc-runtime` (`src/contraction.rs`, `Tensor::einsum*`, the
  `einsum` and `einsum_path` builtins)
- **Plan:** `docs/tensor_contraction/ROADMAP.md`, phases C0–C2. This ADR
  settles decisions D1–D4 from that plan.
- **Related:** [[ADR-0049 Exact Order-Invariant Binned Summation]] (the
  per-step summation), [[ADR-0005 Binned Accumulator]], [[Determinism Contract]]
- **Tests:** `tests/test_einsum_engine.rs`, oracle
  `tests/refs/einsum_oracle.py` → `tests/refs/einsum_oracle.txt`

## Context

`Tensor::einsum` looped over every output element and every summed index
at once, with a `BTreeMap` lookup in the innermost loop. It cost O(product
of all label sizes) and had no contraction order. Measured at `de00188`,
24×24 matrices:
- `"ij,jk->ik"` took 826 µs, 12× slower than `matmul`;
- `"ij,jk,kl->il"` took 22.9 ms, 209× slower than `(A·B)·C`.

It also read strided views wrongly. It called `to_vec()`, which returns
the row-major contents, then indexed that copy with the view's own
strides. So `einsum("ij->ij", a.transpose())` returned the untransposed
data. No test covered `einsum` at all.

Quantum tensor networks and `einsum`-based neural-network layers both need
a real engine: a pairwise kernel, an order optimiser and a gradient.

## Decision

One engine in `cjc-runtime/src/contraction.rs`, generic over the element
type (`f64`, `ComplexF64`), with integer labels.

1. **Pairwise kernel.**
   - Every label of a step falls into one of six groups: batch, free-A,
     free-B, shared-summed, A-only-summed or B-only-summed.
   - Both operands are gathered so that the summed labels are contiguous.
     Repeated labels become diagonals by adding their strides.
   - Each output element is one exact dot product: products `a*b` (one
     rounding each) go into `BinnedAccumulatorF64`, which is rounded once.
   - Complex: the four real products go into two exact accumulators
     separately, so `ar*br − ai*bi` is not rounded before it is summed.
2. **Path optimiser.**
   - For up to 12 operands (and at most 64 distinct labels): exact dynamic
     programming over subsets. It minimises total multiply-adds, then the
     largest intermediate. Outer products are allowed.
   - Above that: greedy. Among pairs that share a label, contract the pair
     that minimises size(result) − size(a) − size(b). Ties go to the lower
     step cost, then to the lower pair of positions.
   - Paths use `opt_einsum`'s linear format, so they can be compared with
     it and pinned.
   - A process-wide `BTreeMap` cache keyed by labels and sizes.
3. **Executor.** Runs a path step by step. Each intermediate keeps only the
   labels still needed by the output or by a remaining operand.

### D1: the contraction order is part of the semantics

With one or two operands there is a single step, so the result is
correctly rounded per element. It is bit-identical to the old
all-at-once loop on contiguous inputs and does not depend on operand order.

With three or more operands each intermediate is rounded, so the path
changes the last bits. Therefore:
- the optimiser is a pure function of labels and sizes: no data, no clock,
  no hash iteration;
- its behaviour is versioned by `PATH_OPTIMIZER_VERSION` (now 1);
- a golden hash of the paths it chooses on the oracle networks is locked
  in `tests/test_einsum_engine.rs`, so any change shows up as a deliberate
  version bump;
- users can pin a path: `einsum(notation, t1, ..., tn, [[0, 1], [0, 1]])`
  in `.cjcl`, or `Tensor::einsum_with_path` in Rust. `einsum_path`
  shows the chosen path, its multiply-adds and its largest intermediate.

### D2: summation inside a step is exact

Each step uses the ADR-0049 exact accumulator, not `matmul`'s tiled or
Kahan paths. Reasons:
- it keeps `einsum`'s existing semantics, so no golden values move;
- a step's result does not depend on tiling, packing or threads, so later
  kernel work cannot change bits;
- the cost is the exact accumulator's per-add cost. Speeding that up is
  the job of phase C5, which must not change bits.

`matmul` keeps its own three shape-selected paths. `einsum("ij,jk->ik")`
and `matmul` therefore agree to rounding, not to the bit, as before.

### D3: complex values

The kernel is generic (`ContractElem`), with `f64` and `ComplexF64`
implementations. `Tensor` stays real. The quantum backend calls the
generic engine with `ComplexF64` operands directly. A complex `Tensor`
dtype is left to ADR-E (0053, `DetScalar` and typed tensors), which can
plug into the same trait.

### D4: labels

The engine uses `u32` labels, so networks are not limited to 52 letters.
The `.cjcl` notation stays one character per label, as before. Whitespace
is now ignored, and repeated output labels are an error (numpy rejects
them too; before, they silently gave garbage).

## Consequences

**Positive.**
- `einsum` is polynomial in the network's structure rather than the
  product of all sizes. See the measurements below.
- Strided views (transposes, slices) now give correct answers.
- One verified kernel serves `einsum`, its gradient (phase C3) and quantum
  networks (C4).

**Negative.**
- Results with three or more operands depend on the optimiser version.
  This is mitigated by pinning, by the golden hash and by the version
  constant.
- Exact accumulation costs more per multiply-add than `matmul`'s tiled path
  on large shapes.

## Measured cost

**Method.**
- Interleaved A/B: the same benchmark compiled against `cjc-runtime` at
  `d471bbc` (old `einsum`) and at this change (new engine).
- 5 old/new pairs per case. Each run reports the median of 9 timed batches.
- Release build, Windows 11, on a desktop that was busy with another build
  at the time, so treat the ranges as wide.
- Inputs: SplitMix64 values in [−1, 1).

| Case | Old | New | Speed-up (median, range) |
|---|---:|---:|---|
| `"ij,jk->ik"`, 24×24 | 776 µs | 231 µs | **3.2×** (2.0–3.9) |
| `"ij,jk->ik"`, 96×96 | 36.8 ms | 10.0 ms | **3.7×** (2.8–4.0) |
| `"ij,jk,kl->il"`, 24×24 | 20.1 ms | 484 µs | **39×** (33–53) |
| `"bhqd,bhkd->bhqk"`, b=2 h=4 q=k=32 d=16 | 13.6 ms | 3.26 ms | **3.9×** (3.6–4.6) |
| ⟨ψ\|ψ⟩ of a 6-site MPS, bond 8 (12 tensors) | not feasible (≈10⁹ products) | 214 µs | — |

Reference points, new build only:
- `matmul` 24×24: 69 µs;
- `matmul` 96×96: 679 µs;
- `(A·B)·C` 24×24: 116 µs.

**Against the roadmap's exit criteria.**
- The order is right: the three-matrix chain went from 209× to 4.2× of
  `(A·B)·C`.
- The two exit ratios are **not met**:
  - C1 asked for within 1.5× of `matmul` on 24×24; it is 3.3×;
  - C2 asked for within 2× of `(A·B)·C`; it is 4.2×.
- The gap is the exact accumulator, not the path. Per output element the
  kernel pays `new()`, K adds and `finalize()`. For K = 24 the fixed
  `new`/`finalize` cost dominates, while `matmul` at that size uses Kahan.
  Speeding up short exact sums is phase C5; it cannot change bits.

## Verification

- **Value oracle.** `einsum_oracle.py` computes every pairwise step with
  `fractions.Fraction`: products are rounded once, sums are exact and
  rounded once. That is the engine's contract, computed without its code.
  The oracle is also checked against `numpy.einsum` to 1e-12. The Rust test
  requires **bit equality** along the pinned path on 22 cases, including
  chains, stars, an MPS ladder, a tensor-train layer, attention scores,
  diagonals, traces and one-sided sums.
- **Path oracle.** `opt_einsum` 3.4: its exact `dp` optimiser for ≤ 12
  operands, greedy above. The engine's cost must be ≤ `dp` and ≤ 2×
  greedy.
- **Independent naive loop** in the test file. Two-operand results are
  bit-identical to it, and optimiser-chosen paths agree with it to rounding.
- **Regression.** A transposed view now gives correct results; it failed
  before.
- **Both executors** agree on `einsum`, pinned paths, `einsum_path` and on
  errors from invalid paths.

## Gradient (phase C3)

**Op.** `GradOp::Einsum { notation, inputs }` in `cjc-ad`, built by
`GradGraph::einsum(notation, &[nodes])` (panics on bad input) or
`GradGraph::try_einsum` (returns the error; the graph is unchanged). The
notation is checked against the operand shapes when the node is built, so
backward never meets an invalid spec. The forward value is exactly
`Tensor::einsum`, so a scalar output has shape `[1]`. `reforward`,
`hessian_diag`, `hessian`, `jacobian` and `vmap_forward` recompute or
differentiate it like any other node.

**Rule.** For `O = einsum("s1,…,sn->out", X1…Xn)` the gradient of `Xi` is
`einsum("out,s1…(skip i)…sn->si", G, X1…(skip i)…Xn)`
(`cjc_ad::einsum_input_grad`). It goes through `contract_network` with no
pinned path, so it uses its own optimiser-chosen order and is a
deterministic function of the notation, the shapes and the data. The
optimiser and the kernel are unchanged; the path golden does not move.

**Hard cases.**
- *(a) One-sided label* — a label of `si` that is in no other operand and
  not in `out` (`"ij->i"`, `"ij,jk->k"`). `O` does not depend on its index,
  so the contraction is done without it and the result is copied along
  its axis (broadcast).
- *(b) Repeated label* — `"ii->i"`, `"ii->"`, `"iij,jk->ik"`. The forward
  pass reads only the diagonal, so the gradient is the contraction's value
  on the diagonal and exactly `0.0` elsewhere.
- *(c) Same node twice* — each slot gets its own gradient, accumulated
  into the node in slot order by the tape's usual `accumulate_grad`.
- *(d) Scalar output* — the `[1]`-shaped upstream gradient is read as a
  rank-0 operand.

(a) and (b) are pure copies of the contraction's values, so they add no
rounding. Shapes are exact (einsum does not broadcast), so the P2
broadcast-reduction (`unbroadcast`) is never needed for this op.

**Exposure.** `grad_graph_einsum(notation, [node, ...])` in
`cjc_ad::dispatch_grad_graph` (ADR-0016), reached by both executors.
Example: `examples/einsum_attention.cjcl` builds scaled dot-product
attention from `einsum`, `scalar_mul`, `exp`, a row-sum `einsum("bqk->bq")`
and `div`, matches the `attention` builtin to rounding, and backpropagates
to Q, K and V.

**Verification** (`tests/test_einsum_grad.rs`).
- Central differences of an independent naive einsum on 24 notations:
  matmul, batched, attention-shaped, multi-head, bilinear, trace,
  diagonals, one-sided sums, outer product, transpose, 3- and 4-operand
  chains, and a node used twice. The loss is at most quadratic in any one
  element, so the difference has no truncation error and the tolerance is
  a rounding bound, `4(n+2)·ε·L_abs/h` (below 1e-9 in every case).
- `"ij,jk->ik"`: gradients are **bit-identical** to the correctly rounded
  closed forms `G·Bᵀ` and `Aᵀ·G`, and agree with the `MatMul` op to
  rounding.
- Same graph twice, and on another thread: bit-identical gradients.
- `.cjcl` through both executors: identical output, bit-identical to the
  Rust API.
- Mutation check: swapping operand slots in backward, removing the
  diagonal zeroing, or removing the one-sided broadcast each make tests
  fail.

**Known limits.** `GradOp::Softmax` normalises over the whole tensor, not
the last axis, which is why the attention example builds its row softmax
from `exp`, `einsum` and `div`. The method-style `GradGraph` API in the
executors (`g.matmul(a, b)`) has no `einsum` method yet; use
`grad_graph_einsum`.
