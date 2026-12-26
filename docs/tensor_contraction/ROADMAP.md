# Tensor-Network Contraction Roadmap

*Written 2026-12-03 from the code at `d471bbc`.*

**Status (2026-12-04).** C0–C2 are implemented and recorded in ADR-0056 (vault `13_ADRs/`), which also settles D1–D4. The C1/C2 speed exit ratios are not met yet: the kernel is limited by exact-accumulator cost on short sums, which is C5 work. C3 (differentiable `einsum`, `grad_graph_einsum`) is implemented; its section in ADR-0056 is "Gradient (phase C3)". C4 (quantum tensor networks) is implemented; see "Quantum tensor networks (phase C4)" in ADR-0056. C6 moved tensor-train reconstruction onto the engine and kept the MPS/VQE/QAOA/DMRG contractions hand-written, because the engine is slower at the bond dimensions they use; see "Migration (phase C6)".

## Contents

1. Summary
2. What exists today
3. Who benefits: quantum and neural networks
4. Design principles
5. Phases (C0–C6)
6. Order and effort
7. Decisions to make before C1
8. Risks

## 1. Summary

Build one deterministic, general tensor-contraction engine in `cjc-runtime`. It has three parts:

- **Pairwise kernel.** Each contraction of two tensors becomes a matrix multiply, then the result is reshaped.
- **Path optimiser.** Chooses the order in which to contract many tensors.
- **Differentiable `einsum`.** Rebuild `einsum` on the first two parts and give it a gradient.

Quantum simulation then gains a tensor-network backend built on that engine.

The engine serves both workloads:

- **Quantum simulation** gains the most. For shallow or locally connected circuits, a tensor network can go past the 26-qubit statevector cap, because the cost depends on how the network is connected, not on 2ⁿ.
- **Neural networks** gain too, but less. Most of today's layers are already one matrix multiply, and a contraction order adds nothing to a single multiply. The gains are in `einsum`-heavy layers: attention, bilinear layers, tensor-train layers, and batched operations. Gradients also gain, because the gradient of an `einsum` is another `einsum`. Section 3 has the details.

## 2. What exists today

| Piece | Where | State |
|---|---|---|
| `einsum` builtin | `Tensor::einsum`, `crates/cjc-runtime/src/tensor.rs:2753` | **Naive.** One loop over output × all contracted indices at once, with a `BTreeMap` lookup per index in the innermost loop. Real `f64` only. No contraction order. Not differentiable. |
| `matmul` | `tensor.rs:920` | Three paths chosen by shape: sequential with binned sums (all dims < 64), tiled AXPY (≥ 64), and Rayon over rows (feature `parallel`, ≥ 256). Each path is deterministic, but the paths round differently from each other. |
| AD ops | `crates/cjc-ad/src/lib.rs` (`GradOp`) | `MatMul` covers 2-D only. There is no `Einsum`, batched matmul, transpose or permute op. Fused `MlpLayerMatMul` exists. |
| Quantum contractions | `cjc-quantum`: `mps.rs`, `vqe.rs`, `qaoa.rs`, `pure.rs`, `dmrg.rs` | Hand-written per algorithm: MPS gate application, transfer matrices, environments. They use their own complex `DenseMatrix`. There is no general network. |
| Tensor-train compression | `cjc-cana-compress/src/tensor_train.rs` | TT-SVD built on `cjc_quantum::mps`. A future user of the engine. |
| `attention` builtin | `builtins.rs:456` | A fixed kernel (`scaled_dot_product_attention`), not built from contractions. |

### Baseline measurement

Measured 2026-12-03 on Windows 11 with a release build, against `cjc-runtime` at `de00188`. Each number is the median of 9 timed batches.

| Operation (24×24 matrices) | Time | vs pairwise `matmul` |
|---|---:|---:|
| `einsum("ij,jk->ik", A, B)` | 826 µs | 12× slower than `matmul` (67 µs) |
| `einsum("ij,jk,kl->il", A, B, C)` | 22.9 ms | **209× slower** than `(A·B)·C` (110 µs) |

The three-operand gap grows with size. The naive loop costs O(n⁴) for a chain of three n×n matrices; two pairwise products cost O(n³). For networks with many tensors, the right order is the difference between polynomial and exponential cost.

The two methods also disagree in the last bits: the largest difference was 1.8e-15. In CJC-Lang **the contraction order is part of the result**, so it must be fixed and recorded (see D1).

## 3. Who benefits: quantum and neural networks

| Workload | What changes | Expected size of the gain |
|---|---|---|
| Quantum: amplitudes and expectation values of shallow or local circuits | A new tensor-network backend. Its cost depends on the network's treewidth, not on 2ⁿ, so it can go past 26 qubits. | **Large.** This is the main reason for the work. |
| Quantum: MPS, DMRG, VQE, QAOA | The hand-written contractions can move onto the shared engine. | Mostly code reuse and one place to verify. Speed only if the shared kernel beats the hand-written loops. |
| Quantum: statevector at ≤ 26 qubits | No change. | None. |
| NN: MLP and dense layers (`matmul`) | No change in order, because there is only one multiply. A better kernel (C5) would help. | **None from the path optimiser.** Any gain comes from the kernel. |
| NN: attention and multi-head layers written in `.cjcl` | Becomes possible with gradients through `einsum`, e.g. `"bhqd,bhkd->bhqk"`. | Large for code that uses it. It removes the need to write a fixed kernel per layer shape. |
| NN: tensor-train, tensorised and bilinear layers | A real contraction order over 3+ tensors. | Large: polynomial instead of naive cost (see the 209× above). |
| NN: backward pass | Each `einsum` gradient is another `einsum`, contracted with the same engine. | Medium. Shapes in the backward pass are often awkward for hand-written kernels. |
| Data and stats code | Tensor contractions in `cjc-runtime` (covariance, kernels) can reuse it. | Small to medium. |

**Answer to the question.** The engine is shared, so it does help neural networks. It helps where an NN is a network of contractions: attention, tensorised layers and gradients. It does not speed up a plain MLP, which is already one `matmul` per layer. Raw `matmul` speed is a separate lever, covered in phase C5, and C5 helps both workloads.

## 4. Design principles

These follow the determinism rules in `CLAUDE.md`.

1. **The contraction order is a deterministic function of the notation and the shapes alone.**
   - No timing.
   - No unseeded randomness.
   - No hash-map iteration (`BTreeMap` only).
   - Ties are broken by a documented total order.
2. **The chosen order can be inspected and pinned.**
   - `einsum_path` returns the order and its cost.
   - `einsum` can accept a pinned order.
   - Changing the optimiser's algorithm changes bits, so it is versioned and covered by golden hashes.
3. **Each pairwise step has one deterministic kernel.** Permute → reshape → GEMM → reshape, so the step's rounding is that of the GEMM path (see D2).
4. **Both executors agree.** Wire every builtin in all three places: `builtins.rs`, `cjc-eval` and `cjc-mir-exec`. Parity tests run on every builtin.
5. **No fused multiply-add. Reductions follow the summation policy in D2.**
6. **Complex numbers are first class**, because quantum needs them. AD for complex values follows the Wirtinger convention already in `cjc-quantum/src/wirtinger.rs`.

## 5. Phases

Each phase lands on its own, with red-first tests, an independent oracle and a mutation check, as in `docs/julia_comparison/VERIFICATION_LOOP.md`.

### C0 — Baseline and oracle harness (small)

- Add a benchmark of `einsum` against pairwise `matmul`: chains, star shapes and an MPS-style ladder. Measure interleaved A/B, plus allocation counts.
- Build an oracle set of contraction results and costs:
  - `numpy.einsum` with `optimize="optimal"`;
  - `opt_einsum` paths and FLOP counts;
  - Julia `OMEinsum` and `TensorOperations` (Julia 1.10 is installed locally as an offline oracle).
- **Exit:** the baseline numbers are recorded in this file and the oracle files are under `tests/refs/`.

### C1 — Pairwise contraction kernel (medium)

- `contract_pair(a, spec_a, b, spec_b, spec_out)` in `cjc-runtime`. It sorts indices into batch, contracted and free groups, permutes each operand into one contiguous block, runs a batched GEMM, and reshapes the result.
- One deterministic GEMM per step (decision D2). Both real `f64` and complex.
- Rewrite `Tensor::einsum` for **two operands** on top of it. Inputs with more operands keep the naive path until C2.
- **Exit:**
  - Matches the naive einsum and numpy to within the rounding bound of the chosen summation policy.
  - Both executors produce the same bits.
  - On the 24×24 case, `einsum("ij,jk->ik")` costs within 1.5× of `matmul`.

### C2 — Contraction-order optimiser (medium)

- **Exact search for small networks.** Dynamic programming over subsets for up to about 12 tensors. Cost = FLOPs, with a memory cap on the largest intermediate.
- **Greedy for larger networks.** Repeatedly contract the pair that minimises (result size − input sizes), with deterministic tie-breaking.
- Builtins:
  - `einsum_path(notation, shapes...)` returns the order, the FLOP count and the largest intermediate;
  - `einsum(notation, tensors..., path)` accepts a pinned order.
- Cache orders keyed by (notation, shapes) in a `BTreeMap`.
- **Exit:**
  - The FLOP count of the chosen order is ≤ `opt_einsum`'s "optimal" on the oracle set at ≤ 12 tensors, and within 2× of `opt_einsum`'s greedy above that.
  - The three-matrix chain closes most of the 209× gap: within 2× of `(A·B)·C`.
  - The order is identical across runs and operating systems (hashed and checked in CI).

### C3 — Differentiable einsum (medium)

- Add `GradOp::Einsum { spec, inputs, path }` to `cjc-ad`. The backward pass for input i is an `einsum` of the upstream gradient with the other inputs, using the output spec in place of input i's. It goes through the same engine and its own order.
- Batch-broadcast reduction uses the reduction fixed in P2 (PR #19).
- Expose it through the `grad_graph_*` builtins (ADR-0016). Add a `.cjcl` attention example built from `einsum`.
- **Exit:**
  - Gradients match central differences (`Fraction` or mpmath where exact) and the analytic gradients of `matmul`.
  - Both executors produce the same gradients.
  - The `.cjcl` attention example matches the `attention` builtin to rounding.

### C4 — Quantum tensor-network backend (large)

- `TensorNetwork` in `cjc-quantum`: a circuit becomes a network of gate tensors and input/output vectors.
- Supported queries:
  - one amplitude ⟨x|U|0⟩;
  - an expectation ⟨0|U†OU|0⟩ (the network is doubled, with the observable in the middle);
  - a batch of amplitudes.
- **Slicing:** fix some indices so that each slice fits in memory. Sum the slices in a fixed order with exact or binned summation.
- **Exit:**
  - Matches the statevector backend for all circuits of ≤ 20 qubits in the test corpus, within a stated tolerance.
  - Matches MPS on 1-D circuits.
  - Computes amplitudes of a ≥ 40-qubit shallow circuit (e.g. depth-4 1-D brickwork) that the statevector backend cannot represent.
  - A golden hash runs in three-OS CI.

### C5 — Kernel performance (medium, ongoing)

- Faster deterministic GEMM:
  - better blocking and packing;
  - AVX2 without fused multiply-add, as in `cjc-quantum/src/simd_kernel.rs`;
  - deterministic threading split by output blocks, so results don't depend on thread count.
- Fuse the permute into the GEMM's packing step, so no transposed copy is made.
- **Exit:** interleaved A/B against the current `matmul` on NN-sized and quantum-sized shapes, with no change in bits within a path.
- This is the phase that speeds up **plain MLPs** and every other workload.

### C6 — Migration and follow-ups (optional)

- Move the hand-written MPS, VQE and QAOA contractions onto the engine where it is at least as fast. Keep the hand-written version where it is faster, and say why.
- Use the engine in `cjc-cana-compress` TT reconstruction.
- **Later candidates:**
  - seeded randomised-greedy or hypergraph-partitioning optimisers for very large networks;
  - an optional GPU backend with documented determinism limits.

## 6. Order and effort

```
C0 ─► C1 ─► C2 ─► C4 (quantum backend)
         └─► C3 (differentiable einsum: neural networks)
C5 runs alongside, after C1 sets the kernel interface.
```

- **Quantum first:** C0 → C1 → C2 → C4.
- **Neural networks first:** C0 → C1 → C3, then C5.

Effort is in relative units:

| Phase | Effort |
|---|---|
| C0 | small |
| C1 | medium |
| C2 | medium |
| C3 | medium |
| C4 | large |
| C5 | medium, ongoing |
| C6 | optional |

## 7. Decisions to make before C1

Settled in ADR-0056 (0050–0055 are reserved by the proposals in `docs/julia_comparison/ROADMAP.md`).

### D1 — The contraction order is part of the semantics

The bits depend on the order. Recommendation:
- the default optimiser is versioned;
- its output is covered by golden hashes;
- a pinned order is available to anyone who needs bits to stay fixed across upgrades.

### D2 — Summation policy inside GEMM

The options:

1. Binned (exact) per output element. Bit-identical across tile size and thread count, but expensive: about 1.65× for `dot` in the ADR-0049 measurements.
2. A fixed-order tiled AXPY, like today's tiled `matmul`. Deterministic for a given shape and path, much faster, but it rounds differently from the binned path.
3. A hybrid: fixed-order within a tile, binned across tiles.

**Recommendation:** option 2 as the default, with option 1 behind a strict mode, matching how `dispatch_sum_f64` already chooses between Kahan and binned summation. This needs an explicit decision, because it is weaker than ADR-0049's guarantee for `sum`.

### D3 — Complex tensors

Choose between:
- a `ComplexTensor` runtime type;
- a complex flag (dtype) on `Tensor`;
- keeping complex values in `cjc-quantum` and handing the engine a pair of real tensors.

The choice affects both executors and AD (Wirtinger).

### D4 — `einsum` syntax

Single-letter labels, as today, or named indices as well, which large networks need.

## 8. Risks

- **Path-dependent rounding surprises users.**
  - Mitigation: D1, plus documentation that states it.
  - Mitigation: `einsum_path` makes the order visible.
- **Golden values move when `einsum` is rebuilt (C1, C2).**
  - Re-lock only with approval and an explanation in the commit.
- **C4 is only fast for low-treewidth circuits.**
  - Deep random circuits stay exponential. Document the limits and show the cost estimate from `einsum_path` before running.
- **The NN gains depend on C3 and C5, not C2.**
  - If the goal is MLP training speed, do C5 first.
