# 0007: Lean proof that a fixed-tree reduction does not depend on the scheduler

- **Date:** 2026-12-18
- **Phase / step:** Phase 1 step 7 (design and audit: `docs/program/PHASE1-STEP7-DESIGN.md`)
- **Findings addressed:** program Phase 1 step 7; claim C-35 (`docs/CLAIMS.md`)
- **Owner decision (2026-12-18):** "Approve recommended" (Q1–Q4 as in the design: proofs in
  `proofs/lean/` in CJC; no Aeneas, a bridge test instead; all five theorems; Adam states the
  main theorem as the learning gate)
- **Commit(s):** uncommitted (on `d98f05a`, branch `claude/dapp-phase1-determinism`)
- **Status:** Lean library builds clean (no warnings, no `sorry`); axiom audit passes; bridge
  test 4/4; bridge mutation caught. **Main theorem `scheduler_independent` awaits the learning
  gate** (its statement is Adam's); its proof was checked in scratch against the obvious
  statement. Workspace suite not rerun: the only Rust change is a new test file.

## The problem

Steps 2–6 made every parallel reduction in CJC go through one fixed tree (`fixed_tree_reduce`,
`crates/cjc-runtime/src/fixed_tree.rs:40`) fed by slots indexed by unit
(`schedule::reduce_units`, `schedule.rs:103`), and step 6 tested that bits don't move under
thousands of schedules. Tests sample schedules; they can't cover all of them. The program asks
for a theorem: chunked reduction over an arbitrary non-associative combine, on a fixed tree,
is independent of the scheduler.

## Alternatives rejected

- *Put the proof in Scholium's `lean/`*: Scholium is read-only to this work; it could be a
  Scholium PR later.
- *Aeneas extraction of `fixed_tree_reduce`*: needs Charon, a nightly Rust and the Aeneas Lean
  library, i.e. new toolchains. The owner chose a bridge test and the plain statement "this
  proves the model".
- *Use Mathlib's `Finset`/`List.Perm` machinery*: not needed; the program wants Mathlib-free.
- *State the schedule as a permutation of the units*: true but weaker. A list in which every
  unit appears at least once also covers retries, and the proof is no harder.
- *Use core's `Nat.nextPowerOfTwo` for the split*: its helper `go` is private, which makes
  bounds awkward. A structurally recursive doubling loop is defined instead, and
  `splitPoint_pow2` pins it to "the largest power of two strictly below n", which is what
  Rust's `n.next_power_of_two() / 2` computes. The bridge test checks the two agree.

## What changed

- `proofs/lean/` (new Lake project, core Lean only, toolchain `leanprover/lean4:v4.36.0`, the
  same as Scholium's): `CJCProofs/FixedTree.lean` with the model and proofs, `AxiomAudit.lean`,
  `Shapes.lean` (prints the tree shape for n = 1..64).
- The model: `splitPoint`, `tree` (leaves are `Option α`; an empty slot makes the result
  `none`), `finish` / `runSchedule` (units finish in `order : List Nat`, each writes only its
  slot), `scheduledReduce`, `reference`, `Complete n order`, and `finishOrderFold` (the naive
  reduction, for the negative theorem).
- Theorems: `splitPoint_bounds`, `splitPoint_pow2`, `tree_congr`, `tree_none_of_empty`,
  `foldl_finish_keep`, `foldl_finish_untouched`, `runSchedule_mem`, `runSchedule_missing`,
  `slots_disjoint` (for `for_each_unit`), `incomplete_schedule_detected`,
  `completion_order_fold_not_independent`. Slot for `scheduler_independent` left as the
  learning gate.
- `tests/lean_model_bridge.rs` and `tests/refs/lean_tree_shapes.txt`: D4 of the design.
- `scripts/check_lean.ps1`: build, `sorry` check, axiom audit, shape-table freshness. Output in
  `bench_results/phase1_step7/check_lean.txt`.
- Deviation from the design: the shape table lives in `tests/refs/` (next to the other test
  references), not `bench_results/phase1_step7/`, because a test `include_str!`s it.

## Model assumptions (also in the Lean file header)

- A1. `map u` is a pure function of `u`; units share no mutable state.
- A2. Unit `u` writes only slot `u` (`chunks_mut`, `iter_mut`, rayon's indexed `collect`).
- A3. Each `combine` call is deterministic in its input bits (IEEE f64 `+`, no FMA, no x87
  extended precision): guarded by steps 1–5, not by Lean.
- A4. A schedule is the order units finish in. Worker count, assignment, throttling and delay
  can only change that order, so quantifying over all orders covers them.
- **This proves the model, not the Rust code.** The bridge test checks the Rust tree equals
  the Lean tree for n ≤ 64 and the split point for n ≤ 2^16 and near 2^17..2^40.

## Verification

- `scripts/check_lean.ps1`: exit 0. `lake build` clean in ~7 s.
- `#print axioms`: `foldl_finish_keep`, `foldl_finish_untouched`, `runSchedule_mem`,
  `runSchedule_missing`, `slots_disjoint`, `completion_order_fold_not_independent` depend on
  **no axioms**. `splitPoint_bounds`, `splitPoint_pow2`, `tree_congr`, `tree_none_of_empty`,
  `incomplete_schedule_detected` depend on `propext` and `Quot.sound` only (from the
  well-founded recursion and `omega`). None uses `Classical.choice` or `sorryAx`.
  A first version of the slot lemma used `simp`/`by_cases` on `i ∈ order` and pulled in
  `Classical.choice`; it was rewritten to decide only `i = u` with `Nat.decEq`.
- Main theorem, scratch check: with hypothesis `Complete n order`, the proof is the one term
  `tree_congr combine _ _ n 0 (fun i _ hi => runSchedule_mem map order i (h i (by omega)))`,
  axioms `propext`, `Quot.sound`.
- Bridge: `cargo test --release --test lean_model_bridge` 4/4.
- Bridge mutation: `fixed_tree_reduce` split changed to `n / 2` (balanced tree) →
  `fixed_tree_shapes_match_lean_table` fails at n = 3; restored byte-for-byte. The two
  split-point tests compare a transcription of Lean's loop with a copy of Rust's formula (the
  split is not exposed), so the shape test is the one that touches the real code.

## Measurements

None needed: no runtime code changed. `cargo tree` unchanged (the Lean project is outside
Cargo).

## Trade-off

The theorem is about a model that is small enough to read in one sitting. Its link to the
code is tested, not proved; a refactor of `fixed_tree_reduce` that kept the shapes for n ≤ 64
but changed them later would pass the bridge. The split-point test over 2^16 values and the
power-of-two characterisation make that unlikely, not impossible.

## Open

- Learning gate: Adam states `scheduler_independent`; then add it to `AxiomAudit.lean`.
- Aeneas, if ever wanted, would replace the bridge with a proof.
- The model covers `reduce_units` and `for_each_unit`; quantum kernels' own thread workers are
  not modelled (as in step 6).
- Offer the proof to Scholium's `lean/` as a PR, if Adam wants it there.

## Interview version

**60 seconds.** CJC promises bit-identical results whatever the thread count. Floating-point
addition isn't associative, so the order of combining partial sums changes bits. We made every
parallel reduction write unit u's result into slot u and then combine the slots on one tree
whose shape depends only on n. Tests sampled thousands of schedules; then I proved it in Lean 4
without Mathlib: for any combine function with no algebraic laws at all, any finishing order in
which every unit appears gives exactly the serial tree's result. A second theorem shows why
the tree is needed: folding in finishing order with a non-associative combine gives different
answers for orders [0,1] and [1,0]. The axiom audit shows no classical choice. The proof is of
the model; a Rust test checks the Rust tree matches the Lean tree.

**Q: Why not assume associativity and be done?** Because f64 `+` isn't associative; the claim
is exactly that we don't need it. The theorem quantifies over any `combine`.

**Q: What does "proves the model" leave out?** That the Rust closures are pure, that units write
disjoint slots (Rust's borrow checker gives that), that each `+` is itself deterministic (no FMA,
guarded by other tests), and that the Rust tree is the Lean tree, which a bridge test checks.

**Q: Why does `Classical.choice` matter?** It doesn't threaten soundness, but a proof with no
axioms, or only `propext`/`Quot.sound`, is constructive: it is a program. It also showed which
tactic was doing more than it needed to.
