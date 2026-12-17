---
title: "ADR-0060: Thermal-Layer Contract (Partition vs Schedule)"
tags: [adr, determinism, runtime, threading, thermal]
status: Accepted
date: 2026-12-16
---

# ADR-0060: Thermal-Layer Contract (Partition vs Schedule)

- **Status:** Accepted (2026-12-16); options chosen by Adam 2026-12-16 ("Approve recommended")
- **Crates:** `cjc-runtime` (`src/schedule.rs`: `Partition`, `for_each_unit`, `reduce_units`,
  `max_concurrency`; `src/runtime_policy.rs`: `run_parallel` now crate-private,
  `force_throttle_pattern` test hook; `src/fixed_tree.rs`, `src/tensor.rs`, `src/tensor_simd.rs`
  moved onto the schedule), `cjc-quantum` (`src/kernels.rs`: fixed units), `cjc-cana`
  (`src/thermal_cost_model.rs`: `thermal_may_steer`)
- **Plan:** `docs/program/DAPP-PROGRAM-v2.md` Phase 1 step 3; design note
  `docs/program/PHASE1-STEP3-DESIGN.md`; journal `docs/journal/0003-thermal-layer-contract.md`
- **Related:** [[ADR-0059 Fixed-Tree Matmul Reduction]] (the tree `reduce_units` combines on),
  [[ADR-0025 Runtime Policy Layer]] (the policy this constrains), [[Determinism Contract]]; hazard H-8; program
  goal 5
- **Tests:** `tests/thermal_contract.rs`; `schedule::tests`; `thermal_cost_model::tests`

## Context

Two things read the thermal state, neither from a sensor: the runtime policy (thermal mode,
`--threads`, and a wall-clock burst/sustain throttle that moves work into a cap-sized pool) and
CANA's thermal-aware pass planning (halves the predicted benefit of four "aggressive" passes
under predicted pressure ≥ 0.80).

No thermal decision could change a result on `37febd4`, but only by accident of how each
kernel was written (hazard H-8). Every parallel site split into independent outputs; nothing
stopped a new kernel from sizing chunks by `rayon::current_num_threads()` (which the throttle
deliberately makes report the cap) and summing the chunks. `cjc-quantum` already sized its
ranges by the cap. In CANA, `vectorize`, `specialize` and `monomorphize` are no-op stubs
classified `NoStrictReductions`; implementing `vectorize` would have let thermal pressure
decide whether a reassociating pass runs. No test varied the policy and compared bits.

## Options considered

1. **Tests only** (vary the policy, compare bits). Documents the rule, enforces nothing; a new
   kernel can break it between test updates.
2. **API boundary only** (a schedule module). A kernel can still call rayon directly.
3. **API boundary plus a source scan** (chosen). The scan closes the gap types cannot.

For cross-unit reductions: leave them out until a kernel needs one, or add `reduce_units` now
(chosen): it is the contract's "combine order" half and the subject of step 7's Lean theorem.
For CANA: drop thermal influence on pass choice entirely, or restrict it to float-exact
passes (chosen).

## Decision

> **Partition is a function of the problem. Schedule is a function of the machine.**

### D1: units are fixed by shape; the policy chooses only concurrency

`Partition::new(len, unit_len)` has no constructor that takes a thread count.
`for_each_unit` runs one body per unit over disjoint output slices; `run_parallel` (now
`pub(crate)`) chooses the pool. Matmul bands (32 rows), `bmm` (one batch matrix) and the
SIMD binop (4096 elements) moved onto it with unchanged unit sizes. `max_concurrency()` gives
crates with their own threads the cap, to limit workers, never to size a unit.

### D2: units are combined only in unit order on the fixed tree

`reduce_units(p, map, combine)` computes one value per unit (in parallel, collected in unit
order) and combines them with `fixed_tree_reduce`. It is the only sanctioned cross-unit
reduction: the result is independent of thread count, throttle and completion order even for
a non-associative `combine`. Splitting work across threads is therefore allowed only at
subtree boundaries of the fixed tree.

### D3: quantum runs on fixed units

`cjc-quantum` keeps `std::thread::scope`; ranges are `Partition::new(groups, 2^15)` units dealt
round-robin to `min(cap, groups / 2^15)` workers (`probabilities`: units of 2^16 amplitudes).

### D4: thermal planning steers only float-exact passes

`ThermalAwareCostModel` applies its penalty only when `thermal_may_steer(pass)`, i.e.
`pass_safety_tier(pass) == Universal`. Today that leaves `loop_unroll`; the other three keep
their base estimate under any pressure. `version()` 1 → 2.

### D5: enforcement

`tests/thermal_contract.rs::only_the_schedule_layer_touches_parallelism` fails if any file in
`crates/*/src` outside `schedule.rs`, `runtime_policy.rs`, `builtins.rs` (reports the cap) and
`cjc-cli/src/lib.rs` (applies it at startup) contains `rayon::`, `par_chunks`, `par_iter`,
`into_par_iter`, `current_num_threads`, `current_effective_threads` or `run_parallel` outside
a comment.

## Measured cost

Interleaved A/B against `37febd4`, 51 rounds, release, Windows 11, i7-11390H, 2026-12-16,
default policy. Ratio new ÷ old, median (95% CI). Raw: `bench_results/phase1_step3/`.

| Case | A/A | New ÷ old | Bits |
| --- | --- | --- | --- |
| `Tensor::matmul` n = 64 | — | 1.04 (0.91–1.09) | equal |
| `Tensor::matmul` n = 256 | 0.99 (0.93–1.06) | 0.98 (0.91–1.02) | equal |
| `Tensor::matmul` n = 512 | — | 1.02 (0.95–1.06) | equal |
| quantum, 16 qubits (H on all, CNOT, probabilities) | — | 1.05 (0.98–1.09) | equal |
| quantum, 18 qubits | 0.99 (0.97–1.02) | 0.99 (0.97–1.01) | equal |
| quantum, 20 qubits | — | 0.99 (0.96–1.00) | equal |

No measurable cost anywhere. (The quantum bench's first hash compared states after a
timing-dependent number of steps; it was fixed to hash one step from a fixed state, and old,
new, old agree at 16, 18 and 20 qubits.)

## Consequences

- New parallel code goes through `cjc_runtime::schedule`; the source scan rejects anything
  else. Adding a file to its allow-list needs a reason that it sizes nothing.
- A kernel that partitions by thread count *without* reducing across units is not caught by
  any test (its bits cannot change). The rule still forbids it; the scan catches it only if it
  reads the thread count through one of the listed calls.
- A cross-unit float reduction must use `reduce_units`; its tree is ADR-0059's, so changing
  `fixed_tree_reduce` changes those bits too.
- `runtime_policy`'s `CAPPED_POOL` is sized once per process (unchanged behaviour): within one
  process the throttled pool keeps the first cap it was built with.
- CANA `thermal_aware` cost model is version 2. Implementing `vectorize` / `specialize` /
  `monomorphize` cannot make thermal pressure decide whether they run unless they are
  reclassified `Universal`, which needs its own float-exactness argument.

## Verification

- `tests/thermal_contract.rs` (4): source scan; kernel bits (matmul above and below 2^24,
  `bmm`, SIMD add, quantum gates + CNOT + probabilities) identical across 3 thermal modes ×
  threads {auto, 1, 2, 3, 8} × adaptive on/off × 5 injected throttle patterns (clock, always,
  never, alternate, burst-then-sustain); `reduce_units` equals `fixed_tree_reduce` in unit order
  for a string-shape combine and a float sum of 2^20 values spanning 8 orders of magnitude.
- `schedule::tests` (3), `thermal_cost_model::tests::wrapper_never_steers_a_pass_that_can_change_floats`.
- Mutations, each caught: quantum reading `current_effective_threads` directly (scan names
  `kernels.rs:42`); `thermal_may_steer` always true (CANA test); `reduce_units` combining in
  completion order (both `reduce_units` tests; float sum bits `…824` vs `…826`).
- Existing: golden hash `0x1f74_89ba_5f5d_518b`, `fixed_tree` tests, quantum's
  thread-count test. Runtime + quantum + CANA: 1,384 passed, 0 failed. Workspace: see journal 0003.
