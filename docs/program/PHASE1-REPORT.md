# DAPP Phase 1 report: Determinism

- **Branch:** `claude/dapp-phase1-determinism`, base `560452b`, tip `ba93fd5` (not pushed, not merged).
- **Date:** 2026-12-18.
- **Format:** `docs/program/DAPP-PROGRAM-v2.md` "Reporting format".

## 1. What changed

1. **Exact accumulators (step 1, `5f545b7`).** `dot` streams into the exact accumulator without
   collecting products; the accumulator keeps its counters in registers. Owner decision: keep
   CJC's ADR-0049 accumulator (already exact and order-invariant under Scholium) rather than
   port Scholium's i128 design.
2. **Matmul on one fixed reduction tree (step 2, `e047d64`, ADR-0059).** 64-product chunks summed
   left to right, chunk sums combined on a power-of-two-split tree; bits no longer depend on
   shape-selected paths or batch size (Scholium job 0005). Then three same-bits speed-ups
   (`5d90c7c`, `e090d00`, `37febd4`).
3. **Thermal-layer contract (step 3, `500b9ae`, ADR-0060).** `Partition` is built from shapes
   only; the thermal policy decides only how many units run at once. Cross-unit results go
   through `reduce_units` (slots by unit index, then the fixed tree).
4. **PyTorch checklist audit (step 4, `ce79259`).** Every CJC equivalent of the
   `use_deterministic_algorithms` list audited; fixed two `--mir-opt` miscompiles (CSE/LICM
   reusing stale values) and AD softmax normalising across the batch; batch-invariance test
   defined the JAX `vmap` way.
5. **Philox keys, no FMA, no platform libm (step 5, `09fbe11`).** JAX-style splittable keys for
   parallel streams; source guards that fail the build on implicit FMA or platform libm calls.
6. **Property tests (step 6, `d98f05a`).** A forced-schedule hook, proptest properties P1–P4
   (thread count, throttle, worker assignment, repeated runs) over 13 kernels, and
   `tools/cjc-detcheck`, which prints Scholium-shaped JSON.
7. **Lean theorem (step 7, `ba93fd5`).** `proofs/lean/`: core Lean, no Mathlib. For any combine
   with no laws, a fixed-tree reduction does not depend on the finishing order. **It proves
   the model**; a Rust bridge test checks that the Rust tree is the Lean tree.

## 2. Verification

### Scholium (scratch clone of `9eebe04` built against this branch; the Scholium repo is untouched)

| Run | Phase 0 (`ebe9cf7`) | After step 2 (2026-12-15) | Phase 1 end (`ba93fd5`) | Ledger tip (end) |
|---|---|---|---|---|
| `sweep` (AD) | 136/141 | not run | **136/141** | `7cd3d259e80a1fb15202f3b8b6951a55645a6e708b9fbd8c0fba1f304520faa5` |
| `tensor-sweep` | 360/409 | 362/409 | **408/409** | `6b81462a1cf12fddc25225b824ccecc306666b6800f5e26d8b268d2f2c0f4fc3` |
| `ledger verify` | 4/4 intact | n/a | both new ledgers intact (141, 8 entries); Scholium's 4 committed ledgers still intact | |

- **tensor-sweep, +46, no regressions** (verdict-by-verdict diff against the step 2 run): 39
  view-consistency checks, 6 reductions on slice/transpose views (e.g. `sum` of a slice view
  summed the whole underlying buffer: 24015.9 instead of 2.686), 1 edge shape. These are the
  view bugs step 4 fixed (D3, `ce79259`; journal 0004), the only commit after step 2 that
  changes view reads. Not bisected commit by commit.
- **Still failing (1):** `argmax` of an empty tensor returns 0 instead of an error (Scholium job
  0006; outside Phase 1).
- **sweep (AD), 5 failures:** `ln` and `clamp` backward (shapes `[2,3]`, `[5]`) and second-order
  `sum(sin(x)*x)`. Same count as Phase 0; Phase 0's per-record list was not kept, so "same five"
  is not verified. AD was outside Phase 1 (Phase 3).
- Method: scratch clone of Scholium `9eebe04` whose `Cargo.toml` points at this worktree, plus
  the one-line `hessian` `Result` adapter; fresh ledgers in the scratchpad. The Scholium repo
  was not modified. Reports and ledgers: `bench_results/phase1_report/`.

### Lean (`scripts/check_lean.ps1`, output `bench_results/phase1_step7/check_lean.txt`)

| Theorem | `#print axioms` |
|---|---|
| `foldl_finish_keep`, `foldl_finish_untouched`, `runSchedule_mem`, `runSchedule_missing`, `slots_disjoint`, `completion_order_fold_not_independent` | none |
| `splitPoint_bounds`, `splitPoint_pow2`, `tree_congr`, `tree_none_of_empty`, `incomplete_schedule_detected` | `propext`, `Quot.sound` |
| `scheduler_independent` (main) | statement pending the learning gate; the proof checked in scratch uses `propext`, `Quot.sound` |

No `sorry`, no `Classical.choice`. Model assumptions A1–A4 are in the file header and in
journal 0007.

### SMT certificates, Kani harnesses

None in Phase 1. No step called for them; Kani harnesses live in Scholium's `scholium-fixes`.

### Tests

- Workspace `cargo test --workspace --release --no-fail-fast` at step 6: **12,625 passed, 0
  failed, 125 ignored** (Phase 0 baseline: 12,556 before step 2's follow-ups). Step 7 added
  only `tests/lean_model_bridge.rs` (4/4).
- Mutation checks: step 5 7/7 caught; step 6 6/6 caught; step 7's bridge catches a
  balanced-split tree; step 2's FMA mutant in the AVX-512 kernel is caught by three tests.
- Golden hash `0x1f74_89ba_5f5d_518b` unchanged.

### Shipped dependencies

`cargo tree -e normal`: no shipped crate's manifest changed in Phase 1 (`git diff 560452b HEAD
-- 'crates/*/Cargo.toml'` is empty). New manifests: `tools/cjc-detcheck` (root
dev-dependency only; `cargo tree -i cjc-detcheck -e normal` lists no dependents) and the
standalone `bench/matmul_evo`. proptest stays dev-only. Claim C-01 stays QUALIFIED for the
pre-existing reasons (rayon, memmap2, the LSP crates), nothing new.

## 3. Measurements (interleaved A/B, `cjc-ab-bench`; noise floor ±52% between runs, paired ranges below)

| Step | Result |
|---|---|
| 1 | `dot` n = 1e6 0.70× (0.62–0.72), exact `sum` n = 1e6 0.67×, n = 1e3 0.70×; bits equal. Milestone M6 (≤ 1 allocation per `dot`) **not met**: two input copies remain |
| 2 | Fixed tree alone vs `560452b`: 0.16×–1.18× by size (n = 64 ~1.2× slower). After the speed-ups, vs `e047d64`: 0.10× (n = 32) to 0.47× (n = 512), same bits. Vs Julia/OpenBLAS through the API: faster at n = 32, 64; slower at 256 (1.11–1.34×) and 512 single-thread (1.49×), the gap being FMA, which the contract forbids |
| 3 | No measurable cost (matmul and quantum ratios 0.98–1.05, A/A controls clean) |
| 4 | No measurable cost (0.975–1.037; one 0.874 attributed to drift) |
| 5, 6, 7 | None: new builtins, tests and proofs only (step 6 adds one thread-local read per parallel call, not measured) |

## 4. `docs/CLAIMS.md` updates

C-15 (matmul batch invariance), C-16 (`dot` exact), C-19 (Higham bound), C-22 (tiled matmul
baseline), C-24 (ADR-0049 cost), C-27 (`--mir-opt` preserves results), C-28 (batch invariance),
C-29 (PyTorch checklist), C-30 (no implicit FMA), C-31 (bit-identical math), C-32 (keyed draws),
C-33 (worker assignment), C-34 (thread count, thermal, throttling), C-35 (Lean, model).

## 5. Journal entries

`docs/journal/0001`–`0007`, one per step; ADR-0059 (fixed-tree matmul) and ADR-0060 (thermal
contract) in the vault.

## 6. Learning gate

| Step | Gate | Result so far |
|---|---|---|
| 1 | why-pass, explain-back, quiz | **passed** 2026-12-14 |
| 2 | explain-back, quiz | **passed** 2026-12-16 |
| 2 / phase | Adam writes `fixed_tree_reduce` | **pending** (Claude wrote the library body; Adam chose the shape and the split) |
| 3 | Adam writes `reduce_units`; explain-back, quiz | **not met** (Claude wrote it at Adam's request) |
| 4, 5, 6 | explain-back, quiz | not run |
| 7 | Adam states `scheduler_independent` | in progress: Adam chose `Complete n order` ("retries are harmless"), correct; the statement is not yet in the file |

All open gates are running now in the side session "Phase 1 learning gates" (branch
`dapp-phase1-gates`, from `ba93fd5`); its results go into each journal's `## Learning gate`.
Weak spot already recorded (journal 0002): telling the arithmetic contract apart from the
schedule, unprompted.

## 7. Open risks and proposed next step

**Risks and open items**
- The Lean proof is about the model. The link to Rust is a test (shapes n ≤ 64, split n ≤ 2^16).
- Quantum kernels use their own scoped threads; neither the forced-schedule hook nor the Lean
  model covers them (they're covered by thread-count and throttle properties only).
- `tensor_simd` reads out of bounds on a bad index (crashed mutants M3/M4 in step 6's first
  run): a memory-safety bug outside Phase 1's scope.
- dmath lacks `exp2`, `cbrt`, `asinh`, `acosh`; pre-existing clippy errors in dmath.
- H-15 M4/M5, `batch_norm` semantics, NaN semantics (D5) left open from step 4.
- Wiring `cjc-detcheck` into `scholium sweep` is a Scholium PR, not done.
- Scholium HEAD does not build against this branch: `hessian` now returns `Result` (Scholium
  PR #2 still open); the scratch clone carries a one-line adapter.
- Two `--mir-opt` miscompiles were found in step 4; the optimizer may hide more (Phase 2's
  differential fuzzer is the right tool).

**Owner decision (2026-12-20):** Phase 1 merges into `master` without waiting for the learning gates (journal 0045).

**Proposed next step:** finish the learning gates, then merge Phase 1 (with your approval), then
Phase 2: the differential fuzzer (eval vs MIR vs `--mir-opt`, schedule sensitivity via
`cjc-detcheck`), with your evolutionary agent's second iteration measured against it at an
equal budget.
