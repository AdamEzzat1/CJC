# Phase 1 step 7: Lean theorem, fixed-tree reduction is scheduler-independent

- **Program text** (`docs/program/DAPP-PROGRAM-v2.md:153`): "Lean theorem (a general rule, so it
  fits the policy): chunked reduction over an arbitrary non-associative combine on a fixed tree
  is independent of the scheduler. Mathlib-free if feasible. Run `#print axioms` and state the
  model assumptions. If you don't connect it to the Rust code with Aeneas, say plainly that it
  proves the model."
- **Proof hygiene** (`DAPP-PROGRAM-v2.md:79`): no `sorry`; `#print axioms` on every main theorem;
  model assumptions stated; Scholium's proofs stay Mathlib-free.
- **Branch:** `claude/dapp-phase1-determinism`, on `d98f05a`.
- **Status:** approved 2026-12-18 ("Approve recommended", Q1–Q4 as recommended); implemented (journal 0007) except the learning-gate statement of `scheduler_independent`.

## 1. Audit

| Fact | Where |
|---|---|
| Lean toolchains installed: `leanprover/lean4:v4.35.0`, `v4.36.0` (elan has no default; call with `+leanprover/lean4:v4.36.0`) | `~/.elan` |
| Scholium's Lean project: core only, toolchain v4.36.0, `AxiomAudit.lean` runs `#print axioms` on 16 theorems | `C:/Users/adame/scholium/lean/` (read-only to us) |
| The code being modelled: `fixed_tree_reduce` splits at `n.next_power_of_two() / 2` and combines `(left, right)` | `crates/cjc-runtime/src/fixed_tree.rs:40` |
| Scheduler side: `reduce_units` writes unit u's value at index u (rayon `collect`, or slot u on the forced path), then calls `fixed_tree_reduce` | `crates/cjc-runtime/src/schedule.rs:103` |
| `for_each_unit`: each unit writes only its own disjoint chunk `out[u·unit_len ..]` | `crates/cjc-runtime/src/schedule.rs:67` |
| Aeneas: not installed | — |

**Feasibility probe (done, scratchpad).** Under core Lean 4.36.0, with no `sorry`:

- a structurally recursive `splitPoint` (largest power of two strictly below n);
- its bounds lemma `1 ≤ splitPoint n < n` for `n ≥ 2`;
- the tree over a leaf function (termination proved by `omega` from the bounds lemma);
- the slot lemma: after running units in any order, slot `i` holds `map i` exactly when `i` was run.

`#eval` gives split points `[1,2,2,4,4,8,512]` for n = `[2,3,4,5,8,9,1000]`, which equal Rust's
`n.next_power_of_two() / 2`. The tree for 5 leaves is `(((0 1) (2 3)) 4)`, the shape
`power_of_two_golden_shapes` pins. The proof is feasible Mathlib-free.

## 2. Proposed design

### D1: the model

```lean
namespace CJC.Determinism
variable {α : Type}

def splitPoint (n : Nat) : Nat                      -- largest power of two < n
def tree (combine : α → α → α) (leaf : Nat → α) (lo len : Nat) : Option α
def runSchedule (map : Nat → α) (order : List Nat) : Nat → Option α
def scheduledReduce (combine) (map) (n) (order) : Option α
    -- run `order`, read slots 0..n-1, then `tree` over them (none if a slot is empty)
```

- `combine` is an **arbitrary function**: no associativity, commutativity or identity. That is
  the point: f64 `+` is not associative.
- A **schedule** is `order : List Nat`: the order in which units *finish* (write their slot).
  Any order is allowed, and so are repeats (a unit re-executed after a retry).
- Worker count, worker assignment, thermal throttle and delays are not separate parameters.
  Whatever they do, the only thing they can change is the finishing order, so quantifying over
  every `order` covers all of them.

### D2: the theorems

1. `scheduler_independent` (main):
   `(∀ u < n, u ∈ order) → scheduledReduce combine map n order = tree combine map 0 n`.
   Corollary `any_two_schedules_agree`: two complete orders give the same result.
2. `slots_disjoint` (for `for_each_unit`): with each unit writing only its own slot, the final
   buffer is a function of the unit index alone, independent of `order`.
3. `incomplete_schedule_detected`: if some unit `u < n` never ran, `scheduledReduce` is `none`.
   This matches Rust's `expect("every unit ran")`; it never silently returns a different value.
4. `completion_order_fold_not_independent` (negative, by `decide`): folding in *finishing* order
   with a non-associative combine (`fun a b => 2*a + b` on `Nat`) gives different results for
   orders `[0,1]` and `[1,0]`. This is mutation M1/M2 from step 6 as a theorem: it shows the fixed
   tree, not luck, is doing the work.
5. `splitPoint_bounds`, `splitPoint_pow2` (helpers): `1 ≤ splitPoint n < n` and `splitPoint n` is a
   power of two with `n ≤ 2 * splitPoint n`, which characterises Rust's `next_power_of_two() / 2`.

`AxiomAudit.lean` runs `#print axioms` on every theorem above. Expected: none, or at most
`propext` / `Quot.sound` from `simp`. No `Classical.choice` if avoidable; if it appears it is
reported, not hidden.

### D3: model assumptions (stated in the file header and the journal)

- A1. `map u` is a pure function of `u`: no shared mutable state between units. (In Rust,
  `M: Fn(usize) -> R + Sync`; the closures in CJC kernels read shared inputs and write nothing
  shared. This is a code-review fact, not proved.)
- A2. Unit u writes only slot u (`chunks_mut` disjointness in `for_each_unit`; `iter_mut` slots on
  the forced path; rayon's indexed `collect` on the normal path). Rust's borrow checker enforces
  disjointness; the model takes it as given.
- A3. Each `combine` call is itself deterministic (same inputs, same bits). True for IEEE-754 f64
  `+` without FMA and without x87 extended precision; this is what steps 1–5 guard, not what Lean
  proves.
- A4. The model proves the **model**, not the Rust code. There is no Aeneas extraction.

### D4: connecting the model to the code without Aeneas

A Rust test `tests/lean_model_bridge.rs` that:

- reimplements the Lean `splitPoint` loop literally and checks it equals `n.next_power_of_two() / 2`
  for every n in `2..=1<<16` and at `usize` edges near `2^40`;
- checks `fixed_tree_reduce` with a string-building combine against a golden table of tree shapes
  that `lake env lean --run` printed from the Lean `tree` (checked in under
  `bench_results/phase1_step7/lean_shapes.txt`), for n = 1..=64.

This closes the gap "the Lean `tree` is not the Rust tree" by test, not by proof. The journal says
so plainly.

### D5: layout

```
proofs/lean/                       new Lake project, core Lean only
  lean-toolchain                   leanprover/lean4:v4.36.0 (same as Scholium)
  lakefile.toml
  CJCProofs.lean
  CJCProofs/FixedTree.lean         D1-D2
  AxiomAudit.lean                  #print axioms for each theorem
  README.md                        how to build; assumptions A1-A4
scripts/check_lean.ps1             lake build + axiom audit; output saved to bench_results/phase1_step7/
```

Dev-only: nothing in Cargo depends on it; `cargo tree` is unchanged. No new toolchain.

## 3. Learning gate

Before merge, Adam explains (or writes) one piece. Proposed: **state the main theorem
`scheduler_independent` in Lean**, given the definitions. The interesting choice is the
hypothesis: what must be true of `order` (every unit appears? exactly once? in some order?), and
why repeats are harmless here but would not be for a fold. About 3–5 lines.

## 4. Questions for the owner

- **Q1. Where the proof lives.**
  (a) **`proofs/lean/` in CJC (recommended)**: the claim is about CJC's code, Scholium stays
  untouched. (b) A Scholium PR into `scholium/lean/`, for Adam to approve. (c) Both: CJC now,
  Scholium PR later.
- **Q2. Aeneas.** (a) **No; use the D4 bridge test and say "proves the model" (recommended)**:
  Aeneas needs Charon, a nightly Rust and its own Lean library, which would mean installing new
  toolchains. (b) Try Aeneas on `fixed_tree_reduce` alone (needs your OK to install).
- **Q3. Scope.** (a) **All five theorems of D2 (recommended)**. (b) Main theorem and helpers only.
- **Q4. Who writes the theorem statement.** (a) **Adam states `scheduler_independent` as the
  learning gate; Claude writes everything else and proves it (recommended)**. (b) Claude writes
  it all; Adam explains it at the gate.
