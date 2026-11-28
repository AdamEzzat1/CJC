# Quantum Simulation Research Stack Role Group

**Phase:** Quantum Simulation Competitive Audit
**Date:** 2026-09-24
**Objective:** Compare CJC-Lang's quantum simulation stack against leading open-source classical simulators, identify feature and performance gaps, and turn the findings into a benchmarkable improvement plan for traditional hardware.

---

## Mission Statement

Evaluate `cjc-quantum` as a deterministic, language-integrated quantum simulation stack for traditional hardware: CPUs first, optional commodity GPUs later, and no dependency on specialized quantum-computer hardware. The group should answer four questions:

1. What can CJC-Lang simulate today from `.cjcl` source and from Rust crate APIs?
2. How does that compare with mature open-source alternatives in features, scale, and expected performance?
3. Which gaps matter most for CJC-Lang's identity: deterministic scientific computing, reproducible ML, and language-level workflows?
4. What benchmark suite should be built so future claims are measured rather than inferred?

---

## Stacked Roles

### Role 1: Quantum Surface Cartographer
**Responsibility:** Produce the canonical map of CJC's quantum API surface.

- Separate `.cjcl` builtins from Rust-only crate functionality.
- Verify eval vs MIR-exec parity for every user-visible builtin.
- Track backend variants: Rust backend, `"pure"` backend, statevector, MPS, stabilizer, density, fermion, Trotter, mitigation, VQE/QAOA/QML/QEC/DMRG.
- Identify documentation drift between `docs/QUANTUM_SIMULATION.md`, examples, tests, and `dispatch.rs`.
- Mark each capability as one of: `language-ready`, `crate-ready`, `tested-demo-only`, `partial`, or `missing`.

**Key files:**
- `crates/cjc-quantum/src/dispatch.rs`
- `crates/cjc-quantum/src/lib.rs`
- `docs/QUANTUM_SIMULATION.md`
- `examples/quantum_simulations/README.md`
- `tests/beta_tests/quantum/`

### Role 2: External Simulator Analyst
**Responsibility:** Compare CJC-Lang with current open-source simulators and frameworks.

Primary comparison set:

| Stack | Why it matters |
| --- | --- |
| Qiskit Aer | Broadest production simulator set: statevector, density matrix, stabilizer, extended stabilizer, MPS, unitary, superop, GPU tensor-network paths, noise models. |
| Cirq + qsim | High-performance statevector route for Cirq circuits, with thread options and qsim/cirq integration. |
| PennyLane Lightning | Differentiable quantum programming; CPU/GPU simulator devices; adjoint differentiation; multi-GPU/MPI support in `lightning.gpu`. |
| QuEST | Standalone high-performance C/C++ simulator for statevectors and density matrices with multithreading, GPU acceleration, and distribution. |
| Qulacs | Fast C/C++/Python simulator for large, noisy, and parametric circuits. |
| Stim | Specialized high-performance stabilizer/QEC simulator with detector error model workflows. |
| TensorCircuit | Tensor-network and ML-backend-oriented stack with AD, JIT, hardware acceleration, and vectorized parallelism. |
| NVIDIA cuQuantum | Not a full high-level framework, but a useful reference for commodity-GPU statevector and tensor-network acceleration. |

**External source anchors checked 2026-09-24:**
- Qiskit Aer `AerSimulator`: https://qiskit.github.io/qiskit-aer/stubs/qiskit_aer.AerSimulator.html
- qsim Cirq interface: https://github.com/quantumlib/qsim/blob/main/docs/cirq_interface.md
- PennyLane Lightning GPU: https://docs.pennylane.ai/projects/lightning/en/stable/lightning_gpu/device.html
- QuEST: https://quest.qtechtheory.org/
- Qulacs: https://docs.qulacs.org/en/latest/
- Stim: https://github.com/quantumlib/Stim/blob/main/README.md
- TensorCircuit: https://github.com/tencent-quantum-lab/tensorcircuit
- NVIDIA cuQuantum: https://archive.docs.nvidia.com/cuda/cuquantum/24.03.0/

### Role 3: Performance Benchmark Engineer
**Responsibility:** Design fair, reproducible performance comparisons.

- Build a CJC-native benchmark suite first, then optionally add Python/C++ harnesses for Qiskit Aer, qsim, PennyLane, QuEST, Qulacs, Stim, and TensorCircuit.
- Separate dense statevector, MPS/tensor network, density matrix/noise, stabilizer/QEC, and variational-gradient workloads.
- Record wall time, memory peak, numerical error, deterministic replay status, and backend configuration.
- Do not claim CJC is faster/slower from architecture alone; mark qualitative performance expectations until measured.
- Keep all benchmark seeds explicit and all result files under `bench_results/quantum_simulation_research_stack/`.

**Initial benchmark matrix:**

| Workload | CJC target | External targets | Metrics |
| --- | --- | --- | --- |
| Bell/GHZ correctness, n=2..26 | `qubits`, `q_probs`, `q_sample` | all general simulators | correctness, replay, overhead |
| Random Clifford, n=100..10000 | `stabilizer_new` | Stim, Qiskit Aer stabilizer | shots/sec, memory, detector-model gap |
| Dense random circuits, n=16..28 | statevector | Qiskit Aer, qsim, Qulacs, QuEST, Lightning | gate throughput, memory |
| MPS GHZ/low-entanglement, n=50..1000 | `mps_new`, `mps_*` | Qiskit Aer MPS, TensorCircuit, QuEST if applicable | memory vs bond, time, truncation error |
| Density/noise, n=4..14 | `density_*` | Qiskit Aer, Qulacs, QuEST | trace/purity accuracy, time, channels |
| VQE Heisenberg, n=4, 12, 50 | `vqe_*`, MPS | PennyLane, Qulacs, TensorCircuit | convergence, gradient cost, replay |
| QAOA MaxCut, p=1..4 | `qaoa_*` | Qiskit/PennyLane/TensorCircuit | approximation quality, runtime |
| Fermion H2/LiH + Trotter/ZNE | `q_fermion_*`, `q_trotter_*`, `q_zne_*` | PennyLane/Qiskit chemistry routes | API completeness, error vs exact |

### Role 4: Feature Gap and Roadmap Architect
**Responsibility:** Turn the comparison into a prioritized product/engineering plan.

Prioritize gaps using this scoring:

- **P0:** Blocks credible comparison or correctness claims.
- **P1:** Major user-visible feature gap versus mature simulators.
- **P2:** Important but not central to CJC's deterministic/reproducible identity.
- **P3:** Nice-to-have ecosystem polish.

### Role 5: Reproducibility and Determinism Auditor
**Responsibility:** Protect CJC's differentiator.

- Verify bit-identical replay for seeded measurement, sampling, MPS truncation, VQE/QAOA initialization, and optimizer histories.
- Audit use of `HashMap`, parallel reductions, non-fixed FMA, BLAS/LAPACK calls, and CPU-feature-dependent paths.
- Require deterministic fallback behavior for any future SIMD/GPU/distributed backend.
- Define how CJC reports "deterministic mode" versus "fast mode" if future performance work introduces non-bit-identical acceleration.

### Role 6: Documentation and UX Steward
**Responsibility:** Make the result usable by researchers.

- Update docs so they distinguish crate APIs from `.cjcl` builtins.
- Add runnable examples for every language-ready category.
- Add a "CJC vs external simulators" page that is careful, measured, and source-linked.
- Document known limits, including qubit limits, backend-specific constraints, non-composable return types, and unsupported workflows.

---

## Current CJC Snapshot

### Strengths

- **Determinism is unusually strong.** `cjc-quantum` uses explicit seed threading, SplitMix64 sampling, Kahan-style accumulation, fixed complex multiply sequencing, and deterministic traversal order.
- **Breadth is real.** The crate includes statevector, circuit, MPS, density matrix, stabilizer, VQE, QAOA, DMRG, QEC, QML, fermionic Hamiltonians, Trotter evolution, mitigation, Wirtinger calculus, and adjoint differentiation modules.
- **Language integration is meaningful.** `dispatch_quantum` gives `.cjcl` programs direct builtins, and tests exercise eval/MIR parity.
- **Pure backend direction is distinctive.** The `"pure"` backend makes algorithms more inspectable and modifiable inside the language/runtime model.
- **MPS and stabilizer scale examples are already present.** Tests cover 50-qubit MPS examples and 1000-qubit stabilizer examples.

### Current Gaps

| Priority | Gap | Why it matters |
| --- | --- | --- |
| P0 | No published CJC-vs-external benchmark suite. | Performance claims cannot be trusted without common circuits, machines, and metrics. |
| P0 | Documentation drift between old docs and current dispatch/tests. | Users cannot tell what is language-ready versus crate-only. |
| P0 | Language-level return-type composability is uneven. | Example: evolved states and circuits/observables must compose cleanly for research workflows. |
| P1 | No OpenQASM/QIR import/export story. | Even for classical simulation, mature stacks exchange circuits through common formats and transpiler pipelines. |
| P1 | No commodity GPU/distributed classical backend. | Aer, Lightning, QuEST, qsim/cuQuantum, and TensorCircuit can exploit GPUs or larger parallel systems without requiring quantum hardware. |
| P1 | Limited gate/operator surface versus Qiskit/PennyLane/QuEST. | Arbitrary unitaries, controlled arbitrary gates, multi-controlled gates, reset, delay/barrier, and observable algebra are expected. |
| P1 | Noise modeling is narrower and less ecosystem-rich. | Qiskit Aer has broad noise-model APIs; CJC has useful channel primitives but less depth for classical noisy simulation studies. |
| P1 | Mid-circuit measurement and classical control are not clearly exposed in `.cjcl`. | Needed for teleportation, QEC workflows, adaptive algorithms, and measurement-conditioned simulations. |
| P1 | Stabilizer/QEC tooling lacks Stim-class detector error model and decoder integration. | Stim is the practical reference point for QEC-scale work. |
| P1 | Differentiable quantum workflows are not yet as ergonomic as PennyLane/TensorCircuit. | CJC has adjoint/Wirtinger pieces, but needs high-level trainable circuit APIs and optimizer integration. |
| P2 | No standard circuit optimizer/transpiler/router. | Mature frameworks reduce depth/gate count and target native gate sets. |
| P2 | Visualization and inspection are limited. | State/probability/entanglement/debug views help researchers trust simulations. |
| P2 | Chemistry stack is early. | H2/LiH and fermionic operators are valuable, but OpenFermion-style integrations and active-space tooling are missing. |
| P3 | Ecosystem adapters are thin. | Import/export with Qiskit/Cirq/PennyLane/Stim would make comparisons and adoption easier. |

---

## Feature Comparison Snapshot

| Capability | CJC-Lang | Qiskit Aer | Cirq/qsim | PennyLane Lightning | QuEST | Qulacs | Stim | TensorCircuit |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Dense statevector | Yes, deterministic, ~26 qubit guard | Yes, CPU/GPU | Yes via qsim | Yes, CPU/GPU | Yes, CPU/GPU/distributed | Yes, CPU/GPU | No, stabilizer only | Yes/approx TN |
| Density matrix/noise | Yes, ~14 qubit guard, channels | Yes, broad noise API | Cirq has density tools; qsim focuses statevector | Device dependent; Lightning is primarily statevector | Yes | Yes | QEC/stabilizer noise model focus | Yes/noisy circuits |
| MPS/tensor network | Yes, deterministic MPS | Yes, MPS and GPU tensor network | Not primary qsim path | Lightning tensor exists separately | Not primary | Not primary | No | Yes, core strength |
| Stabilizer | Yes | Yes | Cirq has stabilizer tools | Not primary | Not primary | Not primary | Yes, best-in-class for QEC | Not primary |
| VQE/QAOA/QML | Yes, early/integrated | Via Qiskit ecosystem | Via Cirq ecosystem | Strong differentiable workflows | Lower-level library | Parametric circuits/VQE examples | No | Strong hybrid/AD workflows |
| Adjoint/gradients | Crate support, needs ergonomic surface | Ecosystem dependent | Ecosystem dependent | Strong adjoint support | Not primary | Parametric support | No | Strong ML-backend AD |
| GPU/distributed | Missing | Yes for selected methods | cuQuantum appliance/qsim paths | Yes, multi-GPU/MPI | Yes | GPU support | Not typical | Backend dependent |
| QPU/hardware-provider integration | Out of scope by design | Strong IBM/Qiskit ecosystem | Strong Google/Cirq ecosystem | Broad device ecosystem | Simulator library | Simulator library | Simulator/QEC tool | QPU access claimed by project |
| Traditional hardware acceleration | CPU today; GPU/distributed missing | CPU/GPU | CPU/GPU paths | CPU/GPU/MPI | CPU/GPU/distributed | CPU/GPU | CPU-optimized | ML backend dependent |
| Deterministic replay | Core design goal | Configurable, not central identity | Performance-first | Differentiability/performance-first | Performance-first | Performance-first | Sampling reproducibility exists, speed-first | ML backend dependent |

---

## Performance Hypotheses To Test

These are hypotheses, not claims:

- CJC should be competitive on small deterministic correctness tests because overhead is low and the implementation is direct.
- CJC is likely behind Qiskit Aer, qsim, Qulacs, QuEST, PennyLane Lightning, and cuQuantum-backed stacks on dense statevector throughput because those projects have mature OpenMP/GPU/distributed kernels.
- CJC may compare well on deterministic MPS reproducibility, but needs measurement against TensorCircuit and Aer MPS for runtime and truncation quality.
- CJC stabilizer support is promising but should be expected to trail Stim on QEC-scale workloads until detector error model generation, decoder integration, and specialized sampling paths exist.
- CJC's differentiator is not QPU access or raw speed today; it is deterministic replay plus language-level scientific workflow integration on traditional hardware. Performance work should preserve that.

---

## Research Sprints

### Sprint 1: Surface Audit

- Generate a builtin inventory from `dispatch.rs`.
- Classify each builtin as Rust backend, pure backend, or both.
- Cross-check each builtin against eval/MIR tests.
- Produce `docs/quantum_simulation_research_stack/SURFACE_AUDIT.md`.

### Sprint 2: External Feature Audit

- Fill a capability grid for Qiskit Aer, qsim/Cirq, PennyLane Lightning, QuEST, Qulacs, Stim, TensorCircuit, and cuQuantum.
- Record source URLs and version numbers.
- Identify external APIs that CJC should imitate, avoid, or deliberately differ from.

### Sprint 3: Benchmark Harness

- Add CJC benchmark programs under `bench/quantum_simulation_research_stack/`.
- Add result schema under `bench_results/quantum_simulation_research_stack/`.
- Start with CJC-only benchmarks; add external runners only when dependencies are explicitly installed.
- Store machine metadata, compiler version, CPU flags, GPU availability, seed, circuit descriptor, and output hash.

### Sprint 4: Gap Closure Plan

- Convert gaps into issues or roadmap sections.
- Separate "make docs honest" from "build missing implementation."
- Prioritize P0/P1 items first.

### Sprint 5: Public-Facing Comparison

- Publish a concise comparison page only after measurements exist.
- Include deterministic replay as a first-class row, not a footnote.
- Avoid unsupported speed claims.

---

## Success Criteria

- [ ] `SURFACE_AUDIT.md` exists and distinguishes `.cjcl` builtins from Rust-only APIs.
- [ ] External comparison matrix includes version/date/source for every alternative.
- [ ] CJC-only quantum benchmarks run locally and write JSON/CSV results.
- [ ] At least three external baselines are measured on the same machine: one dense statevector, one stabilizer, one differentiable/variational.
- [ ] P0 documentation drift is fixed in `docs/QUANTUM_SIMULATION.md` and examples.
- [ ] Benchmark results include deterministic replay checks.
- [ ] Missing-feature roadmap has P0/P1/P2/P3 priorities and owner roles.

---

## Immediate Recommendations

1. **Fix docs first.** The docs should reflect the current dispatch and tests, especially MPS, stabilizer, density, pure backend, fermion, Trotter, and mitigation surfaces.
2. **Build benchmark harness before optimizing.** Without a harness, performance discussion will stay fuzzy.
3. **Close composability gaps.** Ensure circuits, statevectors, evolved states, observables, and Hamiltonians compose naturally from `.cjcl`.
4. **Expose trainable workflows ergonomically.** CJC has the ingredients for deterministic VQE/QAOA/QML; make them pleasant at the language level.
5. **Choose a performance lane.** Decide whether the next backend push is CPU SIMD/threading, GPU via an optional backend, or deeper MPS/tensor-network work.
6. **Add import/export.** OpenQASM import/export and at least one bridge to Qiskit/Cirq-style circuits would make validation and adoption much easier, even when CJC remains a classical simulator.
7. **Preserve deterministic mode.** Any fast backend should clearly report when it is bit-identical, statistically reproducible, or performance-only.
