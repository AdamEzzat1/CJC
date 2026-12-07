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

### After phase C5 (kernel speed, no bits changed)

C5 made two changes, each verified bit-identical:
- **Tiled `matmul`:** a register-blocked 4×8 AVX2 kernel with packed B
  panels. It keeps multiply-then-add, starts every element at +0.0 and
  sums k in increasing order. NaN payloads still match the old kernel.
  - Measured 1.5–3.3× faster, from 64³ to 512³.
  - The workspace suite passed on that branch: 12,406 passed, 0 failed.
- **Exact accumulator:** it now tracks which limbs are touched, so
  `finalize` and `merge` scan only those, and `add` is branch-free.
  - 1.7× faster for 24-term sums and 1.2–1.3× for 10⁶ terms.
  - The Fraction oracle and the 4,000-sum equivalence test pass.

Re-measured on the merged branch. Five rounds, each the median of 9
batches; the table gives the median ratio and its range.

| Case | `einsum` | `matmul` equivalent | Ratio |
|---|---:|---:|---|
| 24×24 product | 119 µs (was 231) | 42 µs | 2.85× (2.53–3.23) |
| Chain of three 24×24 | 210 µs (was 484) | 80 µs | 2.88× (2.27–3.84) |
| 96×96 product | 5.87 ms (was 10.0) | 263 µs | 22× (21–25) |

The exit ratios are still not met. At 24×24 the remaining gap is the
exact add (a 128-bit shift and limb adds) against a plain f64 add.

At 96×96 the gap is structural: `matmul`'s tiled path is now a SIMD GEMM,
while `einsum` sums every element exactly. Closing it requires option 2 of
D2, a fixed-order SIMD GEMM per step, as the *default* `einsum`
summation, with exact summation behind a strict mode. That changes
`einsum`'s bits and weakens its guarantee from correctly rounded per step
to deterministic per shape.

**Owner decision (2026-12-06):** keep exact summation in `einsum` for now
and revisit option 2 later. The exit ratios stay unmet by choice.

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

## Quantum tensor networks (phase C4)

`cjc-quantum::tensor_network` builds a circuit as a network of engine
operands (`DenseOperand<ComplexF64>`) and contracts it with the engine's
pairwise kernel. The engine itself (optimiser, kernel, exact sums) is
unchanged; C4 only chooses paths and slices.

### API

| Rust | `.cjcl` builtin | Result |
|---|---|---|
| `amplitude(c, bits, cfg)` | `qtn_amplitude(circ, bits [, max_intermediate [, max_slices]])` | ⟨x\|U\|0⟩ (Complex) |
| `amplitudes(c, &[bits], cfg)` | `qtn_amplitudes(circ, [bits…] […])` | one plan, re-used per bitstring |
| `expectation(c, paulis, cfg)` | `qtn_expectation(circ, "ZIX…" […])` | ⟨0\|U†OU\|0⟩ (Float, the real part) |
| `TensorNetwork::plan(cfg)` | `qtn_cost(circ, bits_or_paulis […])` | `[multiply-adds, largest intermediate, n_slices]`, before any contraction |
| — | `qtn_circuit(n)` | a circuit handle, 1 ≤ n ≤ 4096 (no statevector) |

- Bitstrings are a `0/1` string (character k = qubit k) or, for n ≤ 62, an
  integer whose bit q is qubit q. Pauli strings use the same order.
- `Circuit::execute` now refuses n > `MAX_STATEVECTOR_QUBITS` (26) with an
  error that points to the `qtn_*` builtins, instead of asserting.

### Network construction

- A dense k-qubit gate is one tensor with labels `[out…, in…]`.
- Diagonal gates (Z, S, T, Rz, CZ) are **hyperedges**: one tensor on the
  existing wire labels, with no new label. This keeps diagonal-heavy
  circuits narrow.
- **Expectation** uses the doubled network ⟨0|U† O U|0⟩:
  - the bra half uses `conj(M)` with in/out swapped (the conjugate, not the
    adjoint, because the labels already run backwards);
  - the Pauli operator sits between the two halves;
  - with `lightcone = true` (the default), gates outside the backward light
    cone of O are dropped on both sides, since U†U = I there.

### Path strategy (`TN_PATH_VERSION = 1`)

Candidates:
- **QubitSweep** orders tensors by (qubit column, time, role, index).
- **TimeSweep** orders them by (time, role, column, index).
- **Engine** is the C2 optimiser, which is a DP for ≤ 12 operands and greedy
  above that. It is a candidate only with ≤ `ENGINE_MAX_OPERANDS` (400)
  tensors, because greedy planning is super-linear (about 220 ms at 511
  tensors).

Before a sweep:
- single-wire tensors are fused (union-find) into their nearest neighbour on
  the same side (ket or bra);
- each fused group is placed at its multi-qubit anchor.

Fusion took the 40-qubit doubled expectation from 5.3 s to 63 ms. Fusing
across ket and bra, or placing a group at its earliest member, instead
produced intermediates of 2^26.

`Auto` picks the lexicographic minimum of these four fields, all from a
count-based `profile` that reproduces the engine's `path_cost` exactly
(tested):
1. exceeds the cap;
2. multiply-adds;
3. largest intermediate;
4. strategy rank.

The chosen path is executed by `execute_path`, which takes the same pairwise
steps in the same operand order as `contract_network`, so it gives the same
bits. The path is part of the result's semantics, as in D1. Changing the
sweeps, the fusion or the Auto key moves bits and must bump
`TN_PATH_VERSION`.

### Memory cap and slicing

`TnConfig { max_intermediate (default 2^24 elements = 256 MiB),
max_slices (default 2^16), strategy, lightcone }`.

If the chosen path's largest intermediate is above the cap:
- **Label choice.** Labels are sliced greedily. Each step takes the label of
  the current largest intermediate that minimises (largest, multiply-adds,
  label id).
- **Fast refusal.** The planner refuses at once when no permitted slice
  count could reach the cap, because fixing a label divides an intermediate
  by at most its size.
- **Summation.** Slices are enumerated in mixed-radix lexicographic order of
  the sliced labels' values. Each output element is summed in
  `BinnedAccumulatorF64` (real and imaginary parts separately). The slice
  sum is exact, so its order does not matter. On the 3×4 grid test, the
  256-slice amplitude is bit-identical to the unsliced one.
- **Refusal message.** The refusal is an `Err` returned before any
  contraction. It names the largest intermediate, the cap, the path and the
  reason.

### Limits

- **Cost.** Cost is exponential in the contraction width, which is roughly
  the treewidth of the circuit's line graph. Shallow circuits (brickwork,
  depth ≤ about 6, light-cone-limited observables) are cheap at 40+ qubits.
- **Deep circuits.** Deep random 2-D circuits stay exponential. The cap
  turns that into an early, clear refusal, not an out-of-memory error.
- **Paths are not globally optimal.** They come from a fixed, deterministic
  heuristic, not a hyper-optimiser.
- **Gates.** Any `Gate` is built from `Gate::matrix` (Toffoli is a dense 3-qubit tensor; the corpus has none). Mid-circuit
  measurement and noise are not supported.

### Verification (`tests/test_quantum_tensor_network.rs`, 12 tests + 8 unit tests)

- **Statevector corpus, ≤ 20 qubits.** 13 circuits: GHZ, random 1-D, brickwork, 2-D grids
  and QFT-like circuits. Amplitudes are checked against
  `tol = 16·g·2⁻⁵³` and expectations against `32·(g+1)·2⁻⁵³`, where g is the
  gate count. The worst observed errors are 2.1e-3 and 4.2e-3 of the
  tolerance.
- **Expectation oracle.** The oracle is an independent ⟨ψ|P|ψ⟩ written in
  the test (see the finding below).
- **1-D circuits against MPS** (`MpsState::apply_gate` and `amplitude`,
  added for this purpose). The worst error is 1.7e-4 of the tolerance.
- **40-qubit depth-4 brickwork against exact-bond MPS** (bond ≤ 16): 8
  amplitudes and ZZ expectations. There are also closed forms: 40-qubit
  GHZ amplitudes (exact), ⟨Z₀Z₃₉⟩ = ⟨X^⊗40⟩ = 1 and ⟨Z₇⟩ = 0, and product-state amplitudes Π cos/sin(θ_q/2).
- **Light cone and forced strategies** agree to rounding.
- **Sliced vs unsliced** at three caps.
- **Over-the-cap refusal** happens before any contraction.
- **Golden hash** `0x6b684a1b1532d586` over 11 result values (40-qubit
  amplitudes and expectations, a grid amplitude, a 256-slice amplitude, a
  QFT expectation). It was the same in debug and release.
- **Determinism and parity.** Repeated runs are bit-identical, and the
  `qtn_*` builtins give identical results in `cjc-eval` and `cjc-mir-exec`.
- **Mutation checks.**
  - Removing `conj` on the bra side fails 6 of the 12 tests: statevector
    expectations, the light cone, MPS, 40-qubit, builtins and golden.
  - Dropping the first or the last slice fails the sliced-vs-unsliced test.
    The golden hash does not catch it, because those slices of the golden
    network contribute exactly zero.

### Measured cost (40-qubit depth-4 brickwork, release, Windows 11)

- 780 gates become 860 tensors. Auto picks `qubit_sweep`: 19,148 multiply-adds, largest intermediate 32 elements, no slicing.
- 8 amplitudes, including planning once and building the network: **54 ms median** (53.4–61.3 ms, 5 runs), single-threaded. The same in debug: about 0.57 s.
- Before same-side fusion, the same circuit took 289,976 multiply-adds, 1,024-element intermediates and about 0.5 s.
- For comparison, a 40-qubit statevector needs 2^40 × 16 B = 16 TiB, and `Circuit::execute` now refuses it.

### Finding: odd-Y sign in the statevector Pauli expectation (fixed)

**Status: fixed** (2026-12-06, after C6).

`FermionicHamiltonian::expectation`, which is behind `q_expect_pauli` and
`q_fermion_expectation`, summed `conj(ψ_k)·phase_k·ψ_k'` where
`P|k⟩ = phase_k|k'⟩`. That evaluates ⟨ψ|Pᵀ|ψ⟩ rather than ⟨ψ|P|ψ⟩.

The error is invisible for Pauli strings with an even number of Y, whose
phases are real. With an odd number of Y it flips the sign (Yᵀ = −Y): for
Rx(π/2)|0⟩, `q_expect_pauli` gave ⟨Y⟩ = +1 where the true value is −1. The
tensor network gave −1 throughout.

The fix conjugates the target amplitude: Σ_k conj(ψ_k')·phase_k·ψ_k
(`fermion::pauli_expectation`). The pure backend's
`PureFermionicHamiltonian::expectation` had the same pairing, reachable via
`q_fermion_add_term` on a `q_fermion_h2("pure")` Hamiltonian, and got the
same fix so the two backends still agree.

Tests:
- `tests/beta_tests/quantum/test_quantum_pauli_odd_y.rs`: closed forms
  (⟨Y⟩ = −1 on Rx(π/2)|0⟩, ⟨XY⟩ = −1 on |+⟩⊗Rx(π/2)|0⟩, ⟨YYY⟩ = −1), both
  backends, and bit-identical results in `cjc-eval` and `cjc-mir-exec`.
- Unit tests in `fermion.rs` and `pure.rs`.
- The C4 tests now compare the tensor network with `q_expect_pauli` for every
  string, odd number of Y included, and check that the backend is
  bit-identical to the test's own ⟨ψ|P|ψ⟩ oracle.

No locked golden changed: the existing Hamiltonians (H₂, LiH, the VQE and
Trotter suites) have only even-Y terms.

## Migration (phase C6)

The rule was to move a hand-written contraction onto the engine only where
the engine is at least as fast, and to keep the hand-written code otherwise.

**Moved: tensor-train reconstruction.** `cjc-cana-compress`
`TensorTrain::reconstruct` now runs a left-to-right sweep through
`contract_network` with a pinned path. It is 2.1–2.8× faster. 2–3% of
entries change in the last bits (max relative difference 5.5e-13). No
locked value depends on it.

**Kept: MPS, VQE, QAOA and DMRG.** The hot contraction in these is the MPS
transfer matrix, `env[j,j']·conj(A[s,j,a])·A[s,j',b]`. The hand-written
loop costs O(χ⁴); the engine does it in two pairwise steps at O(χ³).
Measured (release, Windows 11, best of 7):

| χ | Hand-written | Engine | Engine / hand |
|---:|---:|---:|---:|
| 2 | 0.36 µs | 14.2 µs | 39× |
| 4 | 1.17 µs | 22.4 µs | 19× |
| 8 | 18.9 µs | 57.7 µs | 3.1× |
| 16 | 124 µs | 400 µs | 3.2× |
| 32 | 1.96 ms | 2.79 ms | 1.4× |
| 64 | 32.4 ms | 25.1 ms | 0.77× |
| 128 | 444 ms | 161 ms | 0.36× |

The engine wins only at χ ≥ 64. The code runs at χ = 8–16 in the
tests and in `qml`, and 64 is the default cap. Below the crossover, the
engine's fixed cost per call dominates: label analysis, operand copies
and one exact accumulator per output element. The same holds for the
other hand-written contractions (two-site θ in gate application,
`amplitude`, `to_statevector`), which are small matrix products.

**Follow-up, not done.** The large-χ win comes from the O(χ³) order,
not from the engine itself. Splitting the hand-written loop into two
passes (`env·conj(A)`, then `·A`) would give that order at every χ
without the per-call overhead. It would change last bits of
DMRG/VQE/QAOA results; only run-to-run determinism is tested there, so no
locked value moves. It is left as a separate change.

**Follow-up done (2026-12-07).** The two-pass split landed as merge
`4274ae5` (branch `claude/clever-raman-bf64d8`, commit `8c50918`):
`left_env_conj`/`left_accumulate` and the right-hand pair in `mps.rs`,
used by DMRG, VQE and QAOA. It reports 3–9× faster at χ = 8 and 8–23×
at χ = 16. Fixed loop order, `mul_fixed` (no FMA), zero-skip.

The statement above that no locked value moves was wrong. Two
`qml_train` losses move about 1.4e-15 relative, so the cjc-quantum
cross-platform golden in `tests/cross_platform_golden.rs` was re-locked
from `0x5957_1534_8913_7325` to `0x60ef_f45f_a638_2d1f` with owner approval.
Kernel tests (`6206e5e`) pin the new kernels against the four-deep loops:
bit for bit on integer-valued inputs, where every sum is exact, and to
rounding on float inputs.
