/-
CJC-Lang DAPP Phase 1 step 7: a reduction on a fixed tree does not depend on the
scheduler.

Design: `docs/program/PHASE1-STEP7-DESIGN.md`. Rust code modelled:
`crates/cjc-runtime/src/fixed_tree.rs` (`fixed_tree_reduce`) and
`crates/cjc-runtime/src/schedule.rs` (`reduce_units`, `for_each_unit`).

Core Lean only (no Mathlib). `combine` is an arbitrary function: no associativity,
commutativity or identity is assumed anywhere, because f64 `+` has none of them.

THIS FILE PROVES THE MODEL, NOT THE RUST CODE. There is no Aeneas extraction. The
link to the code is by test: `tests/lean_model_bridge.rs` checks that Rust's split
point and tree shapes equal the ones defined here.

Model assumptions (not proved here):
- A1. `map u` is a pure function of the unit index `u`. Units share no mutable state.
- A2. Unit `u` writes only slot `u`. In Rust, `chunks_mut`, `iter_mut` and rayon's
      indexed `collect` give this; the borrow checker enforces it.
- A3. Each `combine` call is deterministic: same input bits, same output bits. True for
      IEEE-754 f64 `+` without FMA or x87 extended precision; Phase 1 steps 1-5 guard
      that, Lean does not.
- A4. A schedule is the order in which units finish (write their slot). Worker count,
      worker assignment, throttling and delays can only change that order, so
      quantifying over every order covers all of them.
-/

namespace CJC.Determinism

variable {α : Type}

/-! ## The split point -/

/-- Doubling loop behind `splitPoint`: doubles `p` while `2 * p < n`, at most `fuel` times. -/
def pow2Go (n : Nat) : Nat → Nat → Nat
  | 0, p => p
  | fuel + 1, p => if 2 * p < n then pow2Go n fuel (2 * p) else p

/-- The largest power of two strictly below `n` (for `n ≥ 2`). Rust:
`n.next_power_of_two() / 2` in `fixed_tree_reduce`. -/
def splitPoint (n : Nat) : Nat := pow2Go n n 1

theorem pow2Go_bounds (n : Nat) :
    ∀ fuel p, 1 ≤ p → p < n → 1 ≤ pow2Go n fuel p ∧ pow2Go n fuel p < n := by
  intro fuel
  induction fuel with
  | zero => intro p h1 h2; exact ⟨h1, h2⟩
  | succ k ih =>
    intro p h1 h2
    simp only [pow2Go]
    split
    · exact ih _ (by omega) (by omega)
    · exact ⟨h1, h2⟩

/-- Given enough fuel, the loop stops only once `n ≤ 2 * p`. -/
theorem pow2Go_upper (n : Nat) :
    ∀ fuel p, n ≤ p * 2 ^ fuel → n ≤ 2 * pow2Go n fuel p := by
  intro fuel
  induction fuel with
  | zero => intro p h; simp only [Nat.pow_zero, Nat.mul_one] at h; simp only [pow2Go]; omega
  | succ k ih =>
    intro p h
    simp only [pow2Go]
    split
    · apply ih; rw [Nat.pow_succ] at h; rw [Nat.mul_comm 2 p, Nat.mul_assoc, Nat.mul_comm 2]; exact h
    · omega

/-- Every value the loop returns is a power of two, if it starts from one. -/
theorem pow2Go_pow2 (n : Nat) :
    ∀ fuel p, (∃ k, p = 2 ^ k) → ∃ k, pow2Go n fuel p = 2 ^ k := by
  intro fuel
  induction fuel with
  | zero => intro p h; simpa only [pow2Go] using h
  | succ j ih =>
    intro p ⟨k, hk⟩
    simp only [pow2Go]
    split
    · exact ih _ ⟨k + 1, by rw [hk, Nat.pow_succ, Nat.mul_comm]⟩
    · exact ⟨k, hk⟩

/-- `1 ≤ splitPoint n < n` for `n ≥ 2`: both halves of a split are non-empty. -/
theorem splitPoint_bounds (n : Nat) (h : 2 ≤ n) : 1 ≤ splitPoint n ∧ splitPoint n < n :=
  pow2Go_bounds n n 1 (Nat.le_refl 1) (by omega)

/-- `splitPoint n` is a power of two with `splitPoint n < n ≤ 2 * splitPoint n`. That pins it
down uniquely as the largest power of two strictly below `n`, i.e. Rust's
`n.next_power_of_two() / 2`. -/
theorem splitPoint_pow2 (n : Nat) (h : 2 ≤ n) :
    (∃ k, splitPoint n = 2 ^ k) ∧ splitPoint n < n ∧ n ≤ 2 * splitPoint n := by
  refine ⟨pow2Go_pow2 n n 1 ⟨0, rfl⟩, (splitPoint_bounds n h).2, ?_⟩
  apply pow2Go_upper
  rw [Nat.one_mul]
  exact Nat.le_of_lt (Nat.lt_two_pow_self)

/-! ## The fixed tree -/

/-- The fixed tree over leaves `leaf lo, ..., leaf (lo + len - 1)`, combined `(left, right)`
with the left part of size `splitPoint len`. A leaf is `Option α`: `none` is an empty slot
(a unit that never ran), and it makes the whole result `none`. Rust: `fixed_tree_reduce`. -/
def tree (combine : α → α → α) (leaf : Nat → Option α) (lo : Nat) : (len : Nat) → Option α
  | 0 => none
  | 1 => leaf lo
  | len + 2 =>
    have _hb := splitPoint_bounds (len + 2) (by omega)
    match tree combine leaf lo (splitPoint (len + 2)),
          tree combine leaf (lo + splitPoint (len + 2)) (len + 2 - splitPoint (len + 2)) with
    | some x, some y => some (combine x y)
    | _, _ => none
termination_by len => len
decreasing_by all_goals omega

/-- The serial reference: the fixed tree over `map 0, ..., map (n-1)`. -/
def reference (combine : α → α → α) (map : Nat → α) (n : Nat) : Option α :=
  tree combine (fun i => some (map i)) 0 n

/-- The tree reads only the leaves in `[lo, lo + len)`. -/
theorem tree_congr (combine : α → α → α) (f g : Nat → Option α) :
    ∀ len lo, (∀ i, lo ≤ i → i < lo + len → f i = g i) →
      tree combine f lo len = tree combine g lo len := by
  intro len
  induction len using Nat.strongRecOn with
  | ind len ih =>
    intro lo h
    match len, ih, h with
    | 0, _, _ => simp only [tree]
    | 1, _, h => simp only [tree]; exact h lo (Nat.le_refl _) (by omega)
    | len + 2, ih, h =>
      have hb := splitPoint_bounds (len + 2) (by omega)
      rw [tree, tree]
      rw [ih (splitPoint (len + 2)) (by omega) lo (fun i h1 h2 => h i h1 (by omega)),
          ih (len + 2 - splitPoint (len + 2)) (by omega) (lo + splitPoint (len + 2))
            (fun i h1 h2 => h i (by omega) (by omega))]

/-- One empty slot in range makes the whole tree `none`. -/
theorem tree_none_of_empty (combine : α → α → α) (f : Nat → Option α) :
    ∀ len lo u, lo ≤ u → u < lo + len → f u = none → tree combine f lo len = none := by
  intro len
  induction len using Nat.strongRecOn with
  | ind len ih =>
    intro lo u h1 h2 hu
    match len, ih, h2 with
    | 0, _, h2 => simp only [tree]
    | 1, _, h2 => simp only [tree]; rw [← hu]; congr 1; omega
    | len + 2, ih, h2 =>
      have hb := splitPoint_bounds (len + 2) (by omega)
      rw [tree]
      by_cases hl : u < lo + splitPoint (len + 2)
      · rw [ih (splitPoint (len + 2)) (by omega) lo u h1 hl hu]
      · rw [ih (len + 2 - splitPoint (len + 2)) (by omega) (lo + splitPoint (len + 2)) u
              (by omega) (by omega) hu]
        split <;> simp_all

/-! ## Schedules -/

/-- Unit `u` finishes: it writes `map u` into slot `u` and touches no other slot (A1, A2). -/
def finish (map : Nat → α) (slots : Nat → Option α) (u : Nat) : Nat → Option α :=
  fun i => if i = u then some (map u) else slots i

/-- Run a schedule: units finish in the order `order`. Any order is allowed, and repeats
(a unit run again after a retry) are allowed. All slots start empty. -/
def runSchedule (map : Nat → α) (order : List Nat) : Nat → Option α :=
  order.foldl (finish map) (fun _ => none)

/-- What `reduce_units` computes under the schedule `order`: run the units, then reduce the
`n` slots on the fixed tree. -/
def scheduledReduce (combine : α → α → α) (map : Nat → α) (n : Nat) (order : List Nat) :
    Option α :=
  tree combine (runSchedule map order) 0 n

/-- A schedule is complete for `n` units when every unit `0 .. n-1` finishes at least once. -/
def Complete (n : Nat) (order : List Nat) : Prop := ∀ u, u < n → u ∈ order

/-
The slot lemmas below avoid `if i ∈ order` on purpose. Deciding list membership through
`simp`/`by_cases` drags in `Classical.choice`; these proofs only decide `i = u` on `Nat`
(`Nat.decEq`), so they depend on no axioms at all.
-/

theorem finish_same (map : Nat → α) (s : Nat → Option α) (u : Nat) :
    finish map s u u = some (map u) := by
  unfold finish; exact ite_eq_left rfl

theorem finish_other (map : Nat → α) (s : Nat → Option α) (u i : Nat) (h : i ≠ u) :
    finish map s u i = s i := by
  unfold finish; exact ite_eq_right h

/-- A slot that already holds `map i` keeps it: a later unit, or a retry of unit `i`
itself, can only write the same value. -/
theorem foldl_finish_keep (map : Nat → α) (order : List Nat) :
    ∀ (init : Nat → Option α) (i : Nat), init i = some (map i) →
      order.foldl (finish map) init i = some (map i) := by
  induction order with
  | nil => intro init i h; exact h
  | cons u us ih =>
    intro init i h
    rw [List.foldl_cons]
    apply ih
    match Nat.decEq i u with
    | isTrue he => subst he; exact finish_same _ _ _
    | isFalse hn => rw [finish_other _ _ _ _ hn]; exact h

/-- Units other than `i` never touch slot `i` (A2). -/
theorem foldl_finish_untouched (map : Nat → α) (order : List Nat) :
    ∀ (init : Nat → Option α) (i : Nat), i ∉ order →
      order.foldl (finish map) init i = init i := by
  induction order with
  | nil => intro init i _; rfl
  | cons u us ih =>
    intro init i h
    rw [List.foldl_cons, ih _ i (fun hm => h (List.mem_cons_of_mem u hm))]
    exact finish_other map init u i (fun he => h (he ▸ List.mem_cons_self))

/-- After any schedule in which unit `i` ran (at any position, any number of times), slot
`i` holds `map i`. -/
theorem runSchedule_mem (map : Nat → α) (order : List Nat) :
    ∀ i, i ∈ order → runSchedule map order i = some (map i) := by
  unfold runSchedule
  generalize (fun _ => none : Nat → Option α) = init
  induction order generalizing init with
  | nil => intro i h; cases h
  | cons u us ih =>
    intro i h
    rw [List.foldl_cons]
    cases h with
    | head => exact foldl_finish_keep map us _ _ (finish_same _ _ _)
    | tail _ h' => exact ih _ i h'

/-- If unit `i` never ran, slot `i` is still empty. -/
theorem runSchedule_missing (map : Nat → α) (order : List Nat) (i : Nat) (h : i ∉ order) :
    runSchedule map order i = none :=
  foldl_finish_untouched map order _ i h

/-- `for_each_unit`: under any two complete schedules, every slot of the output holds the
same value. Each unit writes only its own slot, so the buffer does not depend on the order. -/
theorem slots_disjoint (map : Nat → α) (n : Nat) (o₁ o₂ : List Nat)
    (h₁ : Complete n o₁) (h₂ : Complete n o₂) :
    ∀ i, i < n → runSchedule map o₁ i = runSchedule map o₂ i := by
  intro i hi
  rw [runSchedule_mem map o₁ i (h₁ i hi), runSchedule_mem map o₂ i (h₂ i hi)]

/-- A unit that never ran is detected: the result is `none`, never a different value.
Rust: `expect("every unit ran")` in `reduce_units`. -/
theorem incomplete_schedule_detected (combine : α → α → α) (map : Nat → α) (n : Nat)
    (order : List Nat) (u : Nat) (hu : u < n) (hmiss : u ∉ order) :
    scheduledReduce combine map n order = none :=
  tree_none_of_empty combine _ n 0 u (Nat.zero_le _) (by omega)
    (runSchedule_missing map order u hmiss)

/-! ## The main theorem -/

-- LEARNING GATE (DAPP Phase 1 step 7, design §3). Adam: state `scheduler_independent` here.
--
-- It should say: for any `combine` (no laws), any `map`, any `n` and any schedule `order`
-- satisfying the right hypothesis, `scheduledReduce combine map n order` equals
-- `reference combine map n`.
--
-- The choice is the hypothesis on `order`. Candidates: `Complete n order`; `order.Nodup`
-- plus `Complete`; `order` is a permutation of `List.range n`. Pick the weakest one that is
-- still true, and be ready to say why retries (repeats) are harmless here but would break
-- `finishOrderFold` below.
--
-- Shape: `theorem scheduler_independent {α : Type} (combine : α → α → α) (map : Nat → α)
--     (n : Nat) (order : List Nat) (h : ...) : ... :=`
-- The proof is one term from `tree_congr` and `runSchedule_mem`; Claude fills it in.

/-! ## Why the tree is needed -/

/-- Folding results in the order units *finish*: what a naive parallel reduction does. -/
def finishOrderFold (combine : α → α → α) (map : Nat → α) (order : List Nat) : Option α :=
  order.foldl (fun acc u => some (match acc with
    | none => map u
    | some a => combine a (map u))) none

/-- With a non-associative, non-commutative `combine`, folding in finishing order depends on
the schedule: orders `[0, 1]` and `[1, 0]` disagree. This is mutation M1/M2 of Phase 1 step 6
as a theorem. -/
theorem completion_order_fold_not_independent :
    ∃ (combine : Nat → Nat → Nat) (map : Nat → Nat),
      finishOrderFold combine map [0, 1] ≠ finishOrderFold combine map [1, 0] :=
  ⟨fun a b => 2 * a + b, fun u => u, by decide⟩

end CJC.Determinism
