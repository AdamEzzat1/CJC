# Claude Code Prompt: CJC-Lang Quantum Simulation Competitive Audit

You are working in the CJC-Lang repository. Your task is to run a research-stack audit of CJC-Lang's quantum simulation system and compare it to open-source classical quantum simulators.

Important framing: CJC-Lang is intended for **classical simulation on traditional hardware**, not for direct execution on specialized quantum-computer hardware. Assume CPU-first, with optional commodity GPU/distributed classical acceleration as future work. QPU/provider integration is out of scope unless it helps circuit interchange or validation.

## Mission

Evaluate `cjc-quantum` as a deterministic, language-integrated quantum simulation stack. Produce actionable repo artifacts that answer:

1. What can CJC-Lang simulate today from `.cjcl` source?
2. What exists only as Rust crate functionality?
3. How does CJC compare with mature open-source classical simulators in features, scale, and expected performance?
4. What is missing for CJC-Lang, prioritized by impact?
5. What benchmark harness should be built before making performance claims?
6. What test coverage is needed before any feature or performance claim is considered credible?

Use `docs/quantum_simulation_research_stack/STACK_ROLE_GROUP.md` as the authority for scope and role responsibilities.

## Comparison Set

Compare CJC-Lang against:

- Qiskit Aer
- Cirq + qsim
- PennyLane Lightning
- QuEST
- Qulacs
- Stim
- TensorCircuit
- NVIDIA cuQuantum, as a commodity-GPU acceleration reference rather than a full framework

Use current official docs or primary project sources where possible. Record source URLs and access date.

## CJC Files To Inspect

Start with:

- `crates/cjc-quantum/src/dispatch.rs`
- `crates/cjc-quantum/src/lib.rs`
- `crates/cjc-quantum/src/statevector.rs`
- `crates/cjc-quantum/src/gates.rs`
- `crates/cjc-quantum/src/measure.rs`
- `crates/cjc-quantum/src/mps.rs`
- `crates/cjc-quantum/src/density.rs`
- `crates/cjc-quantum/src/stabilizer.rs`
- `crates/cjc-quantum/src/vqe.rs`
- `crates/cjc-quantum/src/qaoa.rs`
- `crates/cjc-quantum/src/qec.rs`
- `crates/cjc-quantum/src/qml.rs`
- `crates/cjc-quantum/src/fermion.rs`
- `crates/cjc-quantum/src/trotter.rs`
- `crates/cjc-quantum/src/mitigation.rs`
- `crates/cjc-quantum/src/adjoint.rs`
- `crates/cjc-quantum/src/wirtinger.rs`
- `crates/cjc-quantum/src/pure.rs`
- `docs/QUANTUM_SIMULATION.md`
- `examples/quantum_simulations/README.md`
- `tests/beta_tests/quantum/`
- `tests/beta_tests/quantum_prop/`
- `tests/quantum_and_piml_demos_parity.rs`

## Required Outputs

Create these files under `docs/quantum_simulation_research_stack/`:

1. `SURFACE_AUDIT.md`
   - Inventory every quantum builtin visible from `.cjcl`.
   - Separate Rust backend and `"pure"` backend support.
   - Separate `.cjcl`-ready, crate-only, partial, tested-demo-only, and missing capabilities.
   - Note eval vs MIR parity coverage.
   - Note documentation drift.

2. `EXTERNAL_COMPARISON.md`
   - Feature matrix comparing CJC with Qiskit Aer, Cirq/qsim, PennyLane Lightning, QuEST, Qulacs, Stim, TensorCircuit, and cuQuantum.
   - Keep the framing classical-simulation-only.
   - Distinguish statevector, density/noise, MPS/tensor network, stabilizer/QEC, VQE/QAOA/QML, gradients, GPU/distributed classical acceleration, circuit import/export, and determinism.
   - Include source URLs and access dates.

3. `MISSING_FEATURES.md`
   - Prioritize gaps as P0/P1/P2/P3.
   - P0 should include anything that blocks credible correctness or performance comparison.
   - Treat QPU/provider execution as out of scope, not as a missing feature.
   - Include concrete engineering recommendations.

4. `BENCHMARK_PLAN.md`
   - Define benchmark workloads, metrics, result schema, and suggested file layout.
   - Include dense statevector, MPS, density/noise, stabilizer/QEC, VQE/QAOA, and fermion/Trotter/ZNE workloads.
   - Include deterministic replay checks and output hashes.
   - Do not claim performance results unless benchmarks are actually run.

5. `VERIFICATION_PLAN.md`
   - Define required unit tests, integration/parity tests, property tests, fuzz tests, and Bolero fuzz targets.
   - Separate current test coverage from proposed new coverage.
   - Cover all major simulator families: statevector, measurement/sampling, gates, MPS, density/noise, stabilizer, VQE/QAOA/QML, QEC, fermion/Trotter/ZNE, adjoint/Wirtinger, and pure backend.
   - Include negative/error tests for invalid qubits, duplicate gate operands, invalid probabilities, unsupported gates, malformed circuit objects, seed handling, and backend mismatch.
   - Include deterministic replay tests that compare bit patterns, not just approximate floats, where bit-identical behavior is promised.
   - Include property tests for unitarity, normalization, probability sums, measurement statistics, gate identities, eval/MIR parity, pure/Rust backend parity, and MPS-vs-statevector agreement on small circuits.
   - Include fuzz targets for random valid/invalid circuits, random measurement seeds, random small Hamiltonians, random graph/QAOA inputs, random noise-channel parameters, and randomized API misuse.
   - Include Bolero fuzz targets for panic freedom, determinism, state normalization, no NaN/Inf leakage unless expected, and bounded memory behavior.

Optionally update `docs/QUANTUM_SIMULATION.md` if you find clear factual drift, but keep changes scoped.

## Audit Rules

- Do not overclaim. Mark unmeasured performance as hypotheses.
- Be aggressively anti-hype. Prefer "implemented", "tested", "partially exposed", "hypothesis", and "unknown" over promotional language.
- Any claim about speed, scale, correctness, determinism, or feature parity must cite one of: source code, tests, benchmarks, docs, or external primary sources.
- If a claim cannot be verified locally, label it as a research question or benchmark hypothesis.
- Avoid phrases like "best", "production-grade", "industry-leading", "full", or "complete" unless the audit proves the narrow meaning and states the evidence.
- Do not treat lack of QPU hardware integration as a CJC gap. CJC is for traditional hardware.
- Do treat missing circuit interchange, such as OpenQASM/QIR import/export, as relevant because it helps classical simulation comparison and validation.
- Distinguish "implemented in Rust" from "usable from `.cjcl`".
- Distinguish "tested directly" from "assumed from implementation".
- Preserve CJC's differentiator: deterministic replay and reproducible scientific workflows.
- If external docs disagree or are unclear, say so.
- Treat missing tests as first-class gaps, not footnotes.

## Suggested P0/P1 Areas To Validate

Validate, revise, or reject these based on code:

- P0: No published CJC-vs-external benchmark suite.
- P0: Documentation drift between `docs/QUANTUM_SIMULATION.md`, examples, tests, and `dispatch.rs`.
- P0: Uneven composability between circuits, statevectors, evolved states, observables, Hamiltonians, and language-level APIs.
- P1: No OpenQASM/QIR import/export.
- P1: No commodity GPU/distributed classical backend.
- P1: Limited arbitrary gate/operator/observable algebra surface.
- P1: Noise modeling less broad than mature simulator ecosystems.
- P1: Mid-circuit measurement and classical control not clearly exposed in `.cjcl`.
- P1: Stabilizer/QEC tooling lacks Stim-class detector error model and decoder workflows.
- P1: Differentiable quantum workflows need a more ergonomic language-level API.

## Verification Requirements

The audit must produce a test strategy, even if it does not implement every test immediately.

Test categories to include:

- **Unit tests:** Individual gates, matrix/channel helpers, measurement primitives, PRNG conversion, SVD sign stabilization, MPS tensor operations, density trace/purity/entropy, stabilizer tableau operations, fermion term multiplication, Trotter step helpers, ZNE coefficient generation, adjoint/Wirtinger primitives.
- **Integration/parity tests:** `.cjcl` builtins through eval and MIR-exec, Rust backend vs `"pure"` backend where both exist, demos through `cjcl parity`, language-level result composability.
- **Property tests:** Random gate sequences preserve normalization; unitary gate inverses recover original states; probability vectors sum to one; Bell/GHZ correlations hold; repeated seeds replay identically; different seeds are non-degenerate; MPS agrees with dense statevector for small low-entanglement circuits; density matrices keep trace one and non-negative probabilities.
- **Statistical tests:** H/Ry measurement distributions pass chi-squared or confidence-interval checks with seeded reproducibility.
- **Fuzz tests:** Random valid circuits, random invalid circuits, random API argument shapes, invalid qubit indices, duplicated controls/targets, randomized noise parameters, random graph inputs for QAOA, random Hamiltonian term lists, malformed pure/Rust backend objects.
- **Bolero fuzz tests:** Panic freedom, no invalid memory growth, deterministic replay under repeated execution, no unexpected NaN/Inf, normalization invariants, density trace invariants, parity between eval/MIR for small generated `.cjcl` programs.

Suggested target locations:

- `tests/beta_tests/quantum/` for focused integration tests.
- `tests/beta_tests/quantum_prop/` for property tests.
- `tests/beta_tests/fuzz/` for fuzz tests.
- Existing Bolero-style test locations if present; otherwise propose `tests/beta_tests/bolero_quantum/`.

Do not skip verification planning because benchmarks are the main request. For this audit, tests and benchmarks are separate gates: tests establish correctness claims; benchmarks establish performance claims.

## Benchmark Workloads To Propose

At minimum, propose:

- Bell/GHZ correctness from 2 to 26 qubits.
- Dense random circuits from 16 to 28 qubits, if memory allows.
- Random Clifford/stabilizer circuits from 100 to 10000 qubits.
- MPS GHZ and low-entanglement circuits from 50 to 1000 qubits.
- Density/noise circuits from 4 to 14 qubits.
- VQE Heisenberg at 4, 12, and 50 qubits.
- QAOA MaxCut at p=1 to p=4.
- Fermion H2/LiH, Trotter evolution, and ZNE examples.

Metrics:

- Wall time
- Peak memory
- Output hash
- Numerical error versus analytic or trusted baseline
- Deterministic replay result
- Backend configuration
- Machine metadata
- Compiler/interpreter version

## Final Response

When done, summarize:

- Files created or updated.
- The highest-priority missing features.
- Whether any unit tests, property tests, fuzz tests, Bolero fuzz tests, or benchmarks were run.
- Any uncertainty that needs follow-up.
