# Phase 1 step 3: thermal-layer contract (design note)

- **Date:** 2026-12-16
- **Branch:** `claude/dapp-phase1-determinism` (after `37febd4`)
- **Program text:** "Thermal layer contract: thermal decisions choose *which worker runs which
  chunk and when*, never chunk boundaries or combine order. Enforce this with types and an API
  boundary."
- **Findings:** hazard H-8 (`docs/DETERMINISM-HAZARDS.md`), program goal 5 ("thermal awareness
  provably invisible to numerical results"), `docs/ARCHITECTURE-NOTES.md` §6.
- **Status:** approved 2026-12-16. **Owner decision (2026-12-16):** "Approve recommended": 1(a) API
  boundary plus source scan, 2(a) `reduce_units` now, 3 quantum on fixed units, 4 CANA penalty
  guarded to `Universal` passes.

## The problem, from the code

Two things read the thermal state. Neither reads a hardware sensor.

**1. The runtime policy** (`crates/cjc-runtime/src/runtime_policy.rs`). `ThermalMode`
(Cool / Balanced / MaxPerf) and `--threads` give a thread cap (`effective_threads`, :325).
`run_parallel` (:455) runs a kernel on the full global pool during a burst and in a cap-sized
pool once the load has lasted 2 s (`SUSTAIN_WINDOW`, :369; `decide_sustained`, a pure function).
Every parallel site in the workspace:

| Site | Work split | Unit size depends on | Cross-unit float reduction |
| --- | --- | --- | --- |
| `fixed_tree.rs:155` matmul bands | 32-row bands (`BAND`) | shape only | none (rows independent, D1) |
| `tensor.rs:1028` `bmm` | one batch matrix per unit | shape only | none |
| `tensor_simd.rs:110` element-wise binop | 4096-element chunks | constant | none |
| `cjc-quantum/src/kernels.rs:36-57, 188` gates, `probabilities` | `groups / threads` ranges | **the thread cap** | none (disjoint amplitudes) |
| `cjc-abng/src/graph.rs:881, 1105` | caller's explicit `n_threads` | caller, not thermal | none |

So today no thermal decision can change a result, but only **by accident of how each kernel is
written**, as H-8 says. Nothing stops the next kernel from sizing its chunks by
`rayon::current_num_threads()` (which `run_parallel` deliberately makes report the cap, :449)
and then summing the chunk results: that kernel would give different bits in Cool and MaxPerf,
and differently again before and after the 2 s burst. Quantum already sizes its ranges by the
cap; it is safe only because a gate never sums across ranges.

H-8's other worry is gone: matmul's band size was `ceil(m / threads)` and is now a constant
(step 2, `37febd4`).

**2. CANA thermal-aware pass planning** (`crates/cjc-cana/src/thermal_cost_model.rs:58`).
Under predicted pressure ≥ 0.80 it halves the benefit of `loop_unroll`, `vectorize`,
`specialize`, `monomorphize`, so pressure can change **which MIR passes run**. Only
`loop_unroll` is implemented; it is classified `Universal` (float-exact, `legality.rs:300`).
The other three are no-op stubs classified `NoStrictReductions`, because a real `vectorize`
would reorder float operations (`legality.rs:303-316`). The day one is implemented, thermal
pressure would decide whether a reassociating pass runs: thermal state would reach the bits.
Nothing prevents that today.

**Tests:** none vary the thermal mode, the thread cap or the burst/sustain decision and compare
output bits (`tests/runtime_policy/` checks the policy API, not results).

## Design

One rule, stated as the module contract and enforced in three places:

> **Partition is a function of the problem. Schedule is a function of the machine.** A kernel
> splits its work into units whose boundaries depend only on shapes and constants; thermal
> policy decides only how many units run at once and on which threads; units are combined,
> if at all, in unit-index order on the fixed tree.

### D1: a `schedule` module owns all parallelism (API boundary)

New `crates/cjc-runtime/src/schedule.rs`:

```rust
/// Work split into `units` pieces of at most `unit_len` items. Built from shape and
/// constants only: there is no constructor that takes a thread count.
pub struct Partition { len: usize, unit_len: usize }
impl Partition {
    pub const fn new(len: usize, unit_len: usize) -> Self;
    pub fn units(&self) -> usize;
    pub fn range(&self, unit: usize) -> std::ops::Range<usize>;
}

/// Run `body` once per unit over disjoint output slices. Policy (thermal mode, cap,
/// burst/sustain) chooses the pool and concurrency, nothing else.
pub fn for_each_unit<T: Send>(p: &Partition, out: &mut [T], per_item: usize,
                              body: impl Fn(usize, &mut [T]) + Sync + Send);

/// Map each unit to a value and combine the values in unit order on the fixed
/// power-of-two tree (`fixed_tree_reduce`). The only sanctioned cross-thread reduction.
pub fn reduce_units<R: Send + Clone>(p: &Partition, map: impl Fn(usize) -> R + Sync + Send,
                                     combine: impl Fn(&R, &R) -> R + Sync) -> Option<R>;
```

`run_parallel` and `capped_pool` become private to `runtime_policy`/`schedule`. The three
rayon sites move onto `for_each_unit`; their unit sizes stay as they are (32 rows, one batch,
4096 elements), so **no bits change**. `reduce_units` is the "split-k at subtree boundaries"
rule from the step 2 quiz, made into the only way to sum across units.

### D2: quantum ranges by a fixed unit

`cjc-quantum` keeps `std::thread::scope` (its zero-dependency choice), but its ranges become
`Partition::new(groups, UNIT)` with a constant `UNIT` (`MIN_GROUPS_PER_THREAD` = 2¹⁵), and the
cap only limits how many run at once. Bits do not change (gates are per-amplitude).

### D3: thermal planning may only choose among float-exact passes

`ThermalAwareCostModel` applies its penalty only to passes whose
`pass_safety_tier(..) == Universal`; for any other pass it returns the base estimate
unchanged, and a test fails if `THERMALLY_AGGRESSIVE_PASSES` contains a pass that is not
`Universal` without that guard. So implementing `vectorize` later cannot let pressure decide
whether a reassociating pass runs.

### D4: mechanical enforcement

A source-scan test (`tests/thermal_contract.rs`) fails if any file outside `schedule.rs` and
`runtime_policy.rs` calls `rayon::current_num_threads`, `current_effective_threads`,
`par_chunks_mut`/`par_iter`, or `run_parallel`, except an explicit allow-list (the CLI's
startup cap and the `runtime_policy_*` builtins that report the cap to users). Types alone
cannot stop a kernel from calling rayon directly; the scan closes that gap.

### D5: bit tests that vary the machine

Property tests, each comparing output bits to the serial result:
- thermal mode × `--threads` 1..=8 × adaptive on/off, for matmul (above and below 2²⁴),
  `bmm`, the SIMD binop above 100 000 elements, quantum gates and `probabilities`;
- **injected throttle schedules**: a test hook makes the burst/sustain decision follow a given
  sequence (always, never, alternate, flip mid-kernel), using the existing pure
  `decide_sustained`;
- `reduce_units` with a non-associative combine (string concatenation, as
  `power_of_two_golden_shapes`) under every schedule: same string every time;
- a whole `.cjcl` program in both executors with `--mir-opt`, thermal-aware planning on/off,
  forced pressure 0.0 and 1.0: same output.

## Decisions for Adam

1. **How strong is "enforce with types"?**
   - (a) API boundary (D1) + source scan (D4). *Recommended:* the only option that catches a
     new kernel calling rayon directly.
   - (b) API boundary only: a later kernel can bypass it unnoticed.
   - (c) Tests only (D5), no API change: documents the contract, enforces nothing.
2. **`reduce_units` now or later?** No kernel needs a cross-unit reduction today.
   - (a) Add it now with tests. *Recommended:* it is the contract's "combine order" half, and
     step 7's Lean theorem is about exactly this function.
   - (b) Leave it out until a kernel needs it (smaller step, closer to "primitives minimal").
3. **Quantum (D2):** move to fixed units (recommended, same bits) or exempt per-element
   kernels from the "partition independent of policy" rule.
4. **CANA (D3):** guard the penalty to `Universal` passes (recommended), or drop thermal
   planning's influence on pass choice entirely.

## Scope

In: D1–D5 above. Out, recorded as follow-ups:
- the stale CLI comment that thermal predictions "don't change PassPlans today"
  (`crates/cjc-cli/src/lib.rs:1087-1092`);
- `NumericMode` and `batch_size`, stored but read by no kernel (`builtins.rs:1921`, :1976);
- ABNG's explicit `n_threads` (caller-chosen, not thermal; already tested at 1/2/4/8);
- float-exactness of the non-thermal passes (`constant_fold`, `strength_reduce`, `cse`): step 4
  (PyTorch checklist audit).

## Verification plan

- Existing: golden hash `0x1f74_89ba_5f5d_518b`, all `fixed_tree` tests, quantum's
  `kernels_match_reference_for_every_gate_position_and_thread_count`.
- New: D3 guard test, D4 source scan, D5 property tests.
- Mutation checks, each must be caught: a kernel sizing its unit by `current_num_threads` and
  summing units (D4 scan, D5 bits); `reduce_units` combining in completion order instead of unit
  order (D5); `vectorize` marked `NoStrictReductions` and penalised (D3).
- Speed: A/B of matmul, `bmm`, SIMD binop and a quantum circuit before/after (moving onto
  `for_each_unit` should cost nothing measurable; it is reported either way).
- Workspace release suite, then ADR-0060 (checking free numbers first) and journal 0003.

**Learning gate (proposal):** Adam writes `reduce_units`'s body: map each unit, then combine
in unit order with `fixed_tree_reduce`. It reuses step 2's combine, now across threads.
