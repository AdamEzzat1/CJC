# CJC-Lang: Determinism, Accuracy, Performance and Proof Program (v2)

> Adam's program text, saved verbatim on 2026-12-13 so later sessions can work from it.
> Progress notes are in `docs/program/PHASE0-STATUS.md`.

You are working on **CJC-Lang** (https://github.com/AdamEzzat1/cjc): a deterministic numerical research compiler in Rust. It has zero external runtime dependencies, a reverse-mode autodiff engine (`cjc-ad`), its own memory model (the **memory mosaic**) and a thermal-awareness layer. I'm Adam, the author.

This program builds on systems that already exist. **Integrate with them; don't rebuild them.**

## Goals, in priority order

1. **Determinism.** Results are bitwise identical across runs, thread counts, machines and thermal states.
2. **Numerical accuracy,** with provable error bounds wherever they can be had.
3. **Performance as close to LLVM as possible on numerical kernels, without using LLVM.**
4. **Memory efficiency,** within the memory mosaic's design.
5. **Keep the existing thermal awareness, made provably invisible to numerical results.**

A sixth goal applies throughout: **I must understand and be able to explain every change in a technical interview.** A change I can't explain counts as unfinished.

---

## Existing systems (find these first)

**Scholium** is my verification-first math agent for CJC. Locate its repo; if you can't find it, stop and ask me where it is.

- `scholium` CLI: `sweep`, `check`, `stability`, `gate`, `ledger verify`. JSON on stdout. Exit code 0 = accept, 1 = fail/retry/escalate, 2 = usage error.
- Crates: `scholium-core` (records, hash-chained ledger, gate), `scholium-check` (gradcheck, adjoint dot-product test, determinism, stability probe), `scholium-cjc` (cjc-ad adapter), `scholium-fixes` (reference fixes with Kani harnesses), `scholium-tensor` (an independent N-d array oracle, if it was merged).
- `tools/`: CAS check, mpmath references, Julia oracle, Herbie emitter. `lean/`: Lean 4 proofs of the core rules (broadcast adjoint, VJP composition, linearity, gradient fan-out), written **without Mathlib**.
- `specs/` (`ops`, `proposed`, and `selftest`, which must fail), `jobs/`, `patches/`, `reports/`.
- Deriver / Implementer / Checker subagents, and a `/scholium` skill.
- **Open work to pick up, not redo:** jobs 0001 (sigmoid/tanh gradient tail accuracy), 0002 (exact second-order AD), 0003 (de-duplicating backward formula copies), and 0004–0006 (matmul batch invariance, `argmax` on empty input, and the rest). Also: the **order-invariant exact accumulator** was built and cross-checked against `math.fsum` but **not yet ported into CJC**, and CJC's binned accumulator was found not to be order-invariant. Check which Scholium patches have been merged into CJC.

**Forge and Cartographer** (if built) form my compiler-improvement agent and code-graph agent. Specialists stay dormant and a router wakes only the ones a change needs. Cartographer tracks impact tiers, determinism-hazard tags and certificates. If they aren't built, use their design docs as conventions; don't build them now.

**Verification policy** (my decision; follow it): Lean is for a **small set of general rules**, not every op. Per-op correctness goes through Scholium's tiered checks: adjoint test, CAS, mpmath references, Herbie, Kani. Add a Lean proof only where a general rule or a theorem-level claim (such as determinism) needs one.

**The memory mosaic** is CJC's own memory/ownership model, and it is **not** Rust ownership. Don't use Rust's borrow checker as its reference. Read `docs/memory_model_2_0.md`, the runtime vault notes and the allocator modules, then write up the mosaic in your own words and **confirm it with me before changing anything memory-related.** What the public docs describe: Stack, per-call frame arena and Rc heap tiers chosen by escape analysis in MIR; COW buffers; slab, binned, aligned and tensor pools; scratchpads; a paged KV cache; static `@nogc` verification; and no cycles (`Weak` only). If my local code differs, the code wins.

---

## Teacher languages (per-area oracles)

Think of this as teacher/student distillation. Other languages are **teachers** for specific parts of CJC, and the "loss" is any measurable gap: a wrong answer, a slower runtime, a worse instruction sequence, more memory. Each teacher covers only its own area, and every teacher has weaknesses CJC must **not** copy. **On determinism, CJC is the standard and no teacher is.**

**Rules for using teachers:**
- Agreement with a teacher is checked **within an error-analyzed tolerance, never bitwise.**
- When CJC and a teacher disagree on a numerical result, **Scholium's mpmath / high-precision reference (BigFloat/MPFR) decides.** CJC may be the more accurate one, especially after correctly rounded math functions are ported.
- Teacher toolchains (Julia, R, Python/NumPy/PyTorch/JAX, rustc, Zig) are dev-only and live in `oracles/`. Each oracle is a script that takes a test case in a shared JSON format and returns results plus version info. Pin teacher versions and record them in every report.
- Every teacher-driven change gets a journal entry naming the teacher, what was learned, and which weakness was deliberately not copied.

| Teacher | Area of CJC | Learn from it | Do NOT copy |
|---|---|---|---|
| **Julia** | Numerics, semantics, autodiff rules, kernel speed | Differential oracle for results; **ChainRules.jl** as the reference spec for derivative rules and their edge cases; dot-fusion broadcasting semantics (the model for the backward-pass broadcasting gap); type specialization and type stability as a speed target | Platform-dependent math functions; results that aren't bitwise identical across thread counts or machines |
| **Rust / rustc-LLVM** | Codegen, performance | **Assembly gap analysis:** write the same kernel in Rust, compare LLVM's output with CJC's, and turn each thing LLVM did that CJC didn't (vectorization, hoisting, bounds-check removal) into a task | Fast-math-style reassociation; LLVM as a dependency; Rust ownership as the reference for the memory mosaic |
| **Cranelift** | Backend | Its aegraph (e-graph) optimizer and its register allocator: a fast non-LLVM code generator, which is exactly CJC's path | Taking it on as a dependency |
| **R / tidyverse** (dplyr, stringr) | TidyView, strings | Differential oracle for NA handling, `group_by` ordering, join semantics, empty-group edge cases, and string behavior on Unicode | Silent vector recycling; loose NA/NaN coercion. CJC raises an error where R quietly does something |
| **NumPy** | Broadcasting, type promotion, views/strides | The de facto spec for broadcasting, type promotion (NEP 50), and view/stride semantics. It's the oracle for the view-aware reduction bugs Scholium found | Summation order that depends on memory layout and SIMD width |
| **PyTorch** | Determinism hazards, gradient checking | The ops `torch.use_deterministic_algorithms` refuses to run (scatter_add, index_add, etc.) as a **checklist**: check every CJC equivalent. Compare `gradcheck`/`gradgradcheck` with Scholium's checks and adopt what Scholium lacks | Non-deterministic defaults |
| **JAX** | Autodiff design, RNG, batching | Autodiff as a **compiler transformation** (`grad`, `jvp`, `vmap`) in contrast to CJC's runtime tape; `hessian = jacfwd(jacrev(f))` as the model for Scholium job 0002; **explicit, splittable random keys** for deterministic parallel randomness (pair them with Philox); `vmap` as the model for matmul batch invariance | XLA fusion that reorders float operations |
| **Zig** | Memory mosaic, specialization | **Allocators passed explicitly as parameters** (arena, fixed-buffer, general-purpose), a better fit for the mosaic than Rust; "no hidden allocation or control flow," the same philosophy as `@nogc`; extend CJC's existing `comptime` borrowing to compile-time specialization on shapes | n/a |
| **vLLM** | Memory mosaic, batch invariance | Reference-counted, copy-on-write sharing of KV-cache blocks between sequences that start with the same prompt. Evaluate generalizing this beyond the paged KV cache. Learn from its **batch-invariant mode** | Outputs that depend on batch size by default (the same bug class as CJC's matmul batch invariance) |
| **Koka (Perceus) / Lean 4 runtime** | Memory mosaic | Reference counting decided at compile time plus reuse analysis; in-place updates when a value is provably unique | n/a |
| **OCaml / Haskell** | Type system, ADTs | Compile-time checking that pattern matches cover every case; a test suite for algebraic data types, which Scholium flagged as untested | n/a |
| **Futhark** | Parallel kernels | Deterministic parallel fusion | n/a |
| **Halide** | Kernel scheduling | Separating what a kernel computes from how it's scheduled | Schedules that change the reduction tree |
| **Dex** | Type system | Typed array indices, so shape errors become type errors. Evaluate against CJC's existing symbolic shape dimensions | n/a |
| **Stan** | Stats autodiff | Autodiff tuned for log-densities; numerically stable log-sum-exp and log1p-style rules | n/a |

---

## Hard rules (every phase)

- **Scholium is a hard floor.** No change may invalidate a result Scholium has accepted or a Scholium certificate. Run `scholium sweep` and `scholium ledger verify` before every merge request.
- **Scholium is read-only to the evolutionary system.** The evolver and its LLM mutator can never modify Scholium's code, specs, tolerances or ledger, which live in a separate repo. Changes to Scholium happen only through a normal PR that I approve.
- **Zero runtime dependencies stays true.** Lean, Z3, Kani, FPTaylor/Gappa, Julia, proptest and fuzzers live in dev-only locations. Check the shipped crates with `cargo tree` at the end of every phase.
- **Discover the code before changing it,** and cite file paths. Never assume structure.
- **Branch per phase, small PRs, no pushes or merges without my approval.** Stop at the end of each phase.
- **No unverified claims.** Every performance, accuracy or determinism claim goes in `docs/CLAIMS.md` with its evidence and verdict. Where a Scholium ledger record backs a claim, cite it.
- **Proof hygiene.** No `sorry`. Run `#print axioms` on every main theorem. State model assumptions explicitly. Keep Scholium's existing proofs Mathlib-free; if a new proof needs Mathlib, put it in a separate Lean project and say why.
- **Floating point is not ℝ.** A proof over ℝ is a specification, not an f64 guarantee. Float rewrites must be float-exact or proven against an IEEE-754 model. Traps: `x + 0.0 → x` fails for `-0.0`, `x * 0 → 0` fails for NaN/∞, `x - x → 0` fails for NaN/∞, and reassociation is always forbidden.
- **No implicit FMA contraction and no reassociation** in codegen unless the source asks for it.
- **Memory changes must preserve the mosaic's invariants:** escape-analysis tiers, `@nogc` verification, the no-cycles rule, COW semantics and deterministic drop order.
- **If a skill or tool isn't installed or doesn't apply, say so and continue.**

---

## Skills and tools

Install these at the start (Claude Code):

```
/plugin marketplace add trailofbits/skills
/plugin install property-based-testing@trailofbits-skills
/plugin install testing-handbook-skills@trailofbits-skills
/plugin marketplace add cameronfreer/lean4-skills
/plugin install lean4
```

From the Anthropic plugin directory, install **code-review**, **learn**, **learning-output-style** and **learning-framework**. Read each SKILL.md first; community skills are unvetted.

| Skill / tool | Use it for |
|---|---|
| `/scholium` | Math verification jobs, sweeps and gates. The primary correctness tool |
| Trail of Bits `property-based-testing` | proptest invariants: determinism, rewrite soundness, mosaic invariants |
| Trail of Bits `testing-handbook-skills` | Fuzzer setup, sanitizers, coverage |
| Turso `differential-fuzzer` (github.com/tursodatabase/turso) | **Read as a template only** |
| `rustc-basics` (mohitmishra786/low-level-dev-skills) | Emitting rustc/LLVM asm and MIR to compare against CJC codegen |
| Rust CLI Skills: `rust-performance`, `rust-memory` | Profiling and allocation work |
| `lean4` (cameronfreer) | New Lean proofs; extending Scholium's `lean/` |
| `jestyr-readiness` (if available) | Benchmark methodology, noise floor, claim ledger, CI gates |
| `jestyr-audit` (if available) | Soundness and design-trap audit, adapted to CJC |
| `skill-creator` | Build the `cjc-audit` and `cjc-change-journal` skills |
| `code-review` | Every PR |
| `learn`, `learning-output-style`, `learning-framework`, plus `explain-first-interrogator`, `teach-back-evaluator`, `self-explanation-prompt-designer`, `error-analysis-protocol` (if available) | Teaching me each change |

Dev-only verification tools: Lean 4, Z3, Kani, Aeneas (optional), FPTaylor or Gappa, and Julia, plus Scholium's mpmath and Herbie tooling.

---

## Cross-cutting requirements

**Change journal** (`docs/journal/NNNN-title.md`, via the `cjc-change-journal` skill). Each entry records: the problem and how it surfaced; alternatives rejected; the change; verification (Scholium records cited by ledger hash, Lean theorems, SMT certificates, e-graph explanations); measurements with noise floor; the tradeoff; and an **interview version**, i.e. a 60-second explanation plus 3 likely follow-up questions with answers.

**Learning gate before each merge:** `/learn why` on the diff → I explain it back → you correct my gaps → 3 quiz questions → I re-explain anything I miss. Each phase, I write at least one core piece myself (`learning-output-style`).

**Review gate:** run `code-review` on every PR. Fix or justify every finding at medium severity or above. Run Scholium sweep and ledger verify.

---

## Phase 0: Survey, inventory, baseline (stop when done)

1. Locate Scholium and run `scholium sweep` plus `scholium ledger verify` on the current CJC to get today's baseline: how many records pass and which jobs are open. Check whether Forge or Cartographer exists.
2. Write `docs/ARCHITECTURE-NOTES.md`: crates, IRs, passes, backend path, runtime and threading, the autodiff tape, the thermal layer, and where reductions, RNG and FMA happen.
3. Write `docs/MEMORY-MOSAIC.md`: the mosaic in your own words, from the code. **Stop and confirm it with me.**
4. Write a **determinism hazard list**, merged with Scholium's findings (the binned accumulator, matmul batch invariance, platform libm).
5. Run a `jestyr-audit`-style audit adapted to CJC, de-duplicated against Scholium's jobs.
6. Build a baseline benchmark harness using `jestyr-readiness` methodology: noise floor, thermal state recorded, with Julia and equivalent rustc/LLVM Rust as baselines.
6b. Set up `oracles/` with the shared JSON case format, and pin teacher versions. Start with Julia, NumPy, PyTorch, JAX and R (dplyr/stringr). Run a first **assembly gap analysis** on 3–5 core kernels against rustc/LLVM, and write a **teacher gap report** (`docs/TEACHER-GAPS.md`) listing, for each teacher area, where CJC is behind, ahead, or not yet measured.
7. Use `skill-creator` to build `cjc-audit` (which calls Scholium for anything mathematical) and `cjc-change-journal`.

**Stop and report.**

---

## Phase 1: Determinism (stop when done)

1. **Port Scholium's order-invariant exact accumulator into CJC** and retire or fix the non-order-invariant binned accumulator.
2. Fixed reduction structure: fixed-size chunks combined in a fixed tree, independent of thread count. Fix matmul batch invariance (Scholium job 0004).
3. **Thermal layer contract:** thermal decisions choose *which worker runs which chunk and when*, never chunk boundaries or combine order. Enforce this with types and an API boundary.
4. Go through the **PyTorch deterministic-algorithms checklist** and audit every CJC equivalent op. Check the **vLLM batch-invariant mode** and **JAX `vmap`** designs while fixing batch invariance.
5. No implicit FMA. Philox RNG with **JAX-style explicit, splittable keys** for parallel streams. Bit-identical math functions in every crate (some crates use platform libm, while the quantum crate already has its own).
6. Property tests: bitwise identity across thread counts, injected throttling schedules, repeated runs and random worker assignments. Add these as checks Scholium can call.
7. **Lean theorem** (a general rule, so it fits the policy): chunked reduction over an arbitrary non-associative combine on a fixed tree is independent of the scheduler. Mathlib-free if feasible. Run `#print axioms` and state the model assumptions. If you don't connect it to the Rust code with Aeneas, say plainly that it proves the model.

**Learning gate:** I write the fixed-tree combine myself.

---

## Phase 2: Differential fuzzer (stop when done)

1. Build `fuzz/` on the Turso template: grammar-guided, well-typed CJC programs.
2. Use these oracles, chosen per area from the teacher table: **Julia** (numerics, via Scholium's Julia oracle), **NumPy** (broadcasting, promotion, views/strides), **PyTorch/JAX** (gradients and higher-order derivatives), **R dplyr/stringr** (TidyView and strings), plus **mpmath references**. When CJC and Julia disagree, the high-precision reference decides, because CJC may be the more accurate one. Also self-determinism (bitwise, across threads and throttling) and gradients via `scholium check`.
3. Seeded runs, minimized reproducers, and a regression test for every confirmed bug. Each confirmed math bug becomes a **Scholium job**.
4. A MAP-Elites archive keyed on behavior (ops used, ranks, broadcasting patterns, depth, memory tier). Sanitizers and coverage via the Testing Handbook skill.

**Stop and report.** This phase shows whether evolution is worth doing.

---

## Phase 3: Autodiff correctness, through Scholium (stop when done)

1. Run Scholium jobs **0002** (exact second-order AD: forward-over-reverse or Taylor mode, justified in the journal), **0001** and **0003** through the normal Deriver → Implementer → Checker → gate flow.
2. Check that the broadcasting fix is merged into CJC and covered by Scholium's broadcast cases. If it isn't, merge it.
3. Cross-check every op's derivative rule and edge-case behavior against **ChainRules.jl**, and use JAX's `jacfwd(jacrev(f))` as the design reference for job 0002. Write up whether CJC should move from a runtime tape toward **JAX-style AD as a compiler transform**: pros, cons, cost. That's a design doc, not an implementation, in this phase. For stats ops, compare log-density rules with **Stan's**.
4. Write `docs/AUTODIFF-SPEC.md`: op, ChainRules.jl reference, verification tier (Lean general rule, CAS, adjoint, mpmath ulps, Herbie), Scholium record hash, status.

**Learning gate:** I implement forward-over-reverse for one op myself and pass it through `scholium check`.

---

## Phase 4: Symbolic layer, e-graph plus certified rewrites (stop when done)

1. CJC's **own e-graph** over its IR (zero deps): hash-consing, union-find, rebuild, bounded equality saturation, cost extraction. Use egg and Cranelift's aegraphs as references only.
2. **Mandatory explanations:** every rewrite records its proof chain, and the journal cites it.
3. **Rule certificates**, stored as Scholium `specs/proposed` entries so Scholium's gate decides:
   - integer and bit-level rules: Z3/Alive2-style certificate;
   - algebraic rules: a Lean proof plus float-exactness or an IEEE-model proof;
   - everything else: restricted to integer/index code, or rejected.
   Every float rule gets tests for `-0.0`, NaN and ∞. Add a known-bad rule to `specs/selftest` to prove the gate rejects it.
4. Kani harnesses on the e-graph and IR code.
5. Type-system teachers: write a design note on **Dex-style typed indices** compared with CJC's symbolic shapes, and add **OCaml/Haskell-style pattern-match exhaustiveness checking** plus an ADT test suite if they're missing.

**Learning gate:** I write the rebuild/congruence-closure step.

---

## Phase 5: Performance and memory, within the mosaic (stop when done)

1. Algorithm/schedule separation (**Halide** style); deterministic parallel fusion (**Futhark**). Schedules never change the reduction tree.
2. Backend work justified by the audit and the **assembly gap analysis**: SSA, linear-scan register allocation (study **Cranelift's** allocator), explicit SIMD, fusion and tiling. Each gap item from the rustc/LLVM comparison becomes a tracked task that is closed or explicitly declined. Use **Julia's type specialization** and **Zig's comptime** as models for specializing on concrete types and shapes.
3. **Memory, mosaic-native.** The references are **Koka's Perceus** (compile-time reference counting with reuse analysis) and **Lean 4's in-place updates when the refcount is 1**, not Rust's borrow checker. Candidate work:
   - compile-time reuse/uniqueness analysis that extends escape analysis, so COW copies are skipped when a buffer is provably unique;
   - more allocations moved to Stack or Arena tiers;
   - liveness-based tensor-pool reuse;
   - in-place backward-pass updates on provably unique tape buffers;
   - Revolve-style tape checkpointing;
   - **Zig-style explicit allocator parameters** where they fit the mosaic's tiers;
   - **vLLM-style refcounted COW block sharing**, evaluated for use beyond the paged KV cache.
   Every change must preserve the `@nogc` proofs, the no-cycles rule and deterministic drop order. Property-test the mosaic invariants.
4. Accuracy bounds: FPTaylor/Gappa on core kernels, recorded in `docs/CLAIMS.md` next to Scholium's ulp measurements.
5. Benchmarks with `jestyr-readiness` methodology against Julia and rustc/LLVM, with noise floor and thermal state. Report honestly.
6. Gates for every optimization: determinism tests, the fuzzer, and **a Scholium sweep with no regressions**.

---

## Phase 6: Evolutionary core, with Scholium as the evaluator (stop when done)

1. A **separate crate**, a generic engine: `Genome`, `Mutator` (LLM, symbolic, or both), `Evaluator` (sandboxed, returns `Result<Fitness, Reject>`), `Selector` (islands, NSGA-II, MAP-Elites, lexicase). It must be reusable by my other agents.
2. **Tiered evaluation**, because Scholium is too slow to run on every candidate:
   - **Tier 1 (cheap, every candidate):** compiles, type-checks, passes fast tests.
   - **Tier 2 (fast):** bitwise determinism across threads and throttling; a quick error check against the mpmath reference.
   - **Tier 3 (Scholium, finalists only):** a `scholium check`/`sweep` subset, plus `scholium gate` for proposed rewrites. Failure here is a hard reject; ignore Scholium's retry/escalate path inside evolution.
   - **Tier 4 (before merge):** a full Scholium sweep, the fuzzer, benchmarks, my review and the learning gate.
3. Every accepted candidate gets a Scholium ledger record. Rejected candidates are logged with the reason they were rejected.
4. Targets: schedule search (GA/CMA-ES), rewrite-rule discovery (Ruler/Enumo style, certificate required; the LLM may propose the proof, and only the checker is trusted), fuzz-program evolution, and Herbie-style accuracy rewrites.
5. **Fitness is the gap to the teachers.** Objectives: error relative to the high-precision reference (with the teacher's error alongside for context), runtime relative to Julia and rustc/LLVM on the same kernel, and memory relative to the teacher, all measured on the same machine with noise floor. **Determinism is a hard reject, not an objective.** Speed, error and memory form an NSGA-II Pareto front. Where CJC is designed to beat a teacher (determinism, correctly rounded math), the teacher is not the target.
6. **Guard against Goodhart's law:** keep held-out benchmarks and a set of Scholium checks the evolver never sees. Re-run the `selftest` specs regularly; they must still fail, which proves the checker hasn't been gamed. Use the evolver's fuzz finds to propose new Scholium cases, which go to me as normal PRs.

---

## Reporting format (end of every phase)

1. What changed, in 5–10 lines
2. Verification: Scholium sweep before/after (pass counts and ledger hashes), Lean theorems with `#print axioms`, SMT certificates, Kani harnesses
3. Measurements with noise floor, or "none"
4. `docs/CLAIMS.md` updates
5. Journal entries
6. Learning-gate result: what I explained well, what to revisit
7. Open risks and the proposed next step

Then stop and wait for my approval.
