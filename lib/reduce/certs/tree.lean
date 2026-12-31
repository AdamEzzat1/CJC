/-
`reduce_tree` of the library `reduce`: which tree does it build?

Modelled: `reduce_tree` and `combine` in `lib/reduce/mod.cjcl`. THIS PROVES THE MODEL, NOT THE CODE.
`tests/test_reduce_proof.rs` compares the trees of both for 1 to 64 values.

Not in the model: `f` returns the same result for the same arguments, and the array does not change
while the tree is built. The numbers of the positions have no upper limit here.

Core Lean only. Check it with `cjcl pkg verify lib/reduce`.
-/

namespace Reduce

variable {α : Type}

/-- `while left * 2 < n { left = left * 2; }`, at most `fuel` times. `loop_ends` shows that `n` times
are enough. -/
def loop (n : Nat) : Nat → Nat → Nat
  | 0, left => left
  | fuel + 1, left => if left * 2 < n then loop n fuel (left * 2) else left

def split (n : Nat) : Nat := loop n n 1

theorem loop_bounds (n : Nat) : ∀ fuel left, 1 ≤ left → left < n → 1 ≤ loop n fuel left ∧ loop n fuel left < n
  | 0, _, h1, h2 => ⟨h1, h2⟩
  | fuel + 1, left, h1, h2 => by
    rw [loop]
    by_cases h : left * 2 < n
    · rw [ite_eq_left h]; exact loop_bounds n fuel _ (by omega) h
    · rw [ite_eq_right h]; exact ⟨h1, h2⟩

theorem split_bounds (n : Nat) (h : 2 ≤ n) : 1 ≤ split n ∧ split n < n :=
  loop_bounds n n 1 (Nat.le_refl 1) h

/-- The condition of the loop is false at the end. -/
theorem loop_ends (n : Nat) : ∀ fuel left, n ≤ left * 2^fuel → n ≤ loop n fuel left * 2
  | 0, left, h => by rw [Nat.pow_zero, Nat.mul_one] at h; rw [loop]; omega
  | fuel + 1, left, h => by
    rw [loop]
    by_cases c : left * 2 < n
    · rw [ite_eq_left c]
      exact loop_ends n fuel _ (by rw [Nat.mul_assoc, ← Nat.pow_succ']; exact h)
    · rw [ite_eq_right c]; exact Nat.le_of_not_lt c

theorem loop_power (n : Nat) : ∀ fuel k, ∃ j, loop n fuel (2^k) = 2^j
  | 0, k => ⟨k, rfl⟩
  | fuel + 1, k => by
    rw [loop]
    by_cases c : 2^k * 2 < n
    · rw [ite_eq_left c, ← Nat.pow_succ]; exact loop_power n fuel (k + 1)
    · rw [ite_eq_right c]; exact ⟨k, rfl⟩

/-- **The left part has the largest power of two below `n`.** -/
theorem split_largest (n : Nat) (h : 2 ≤ n) :
    (∃ j, split n = 2^j) ∧ split n < n ∧ ∀ j, 2^j < n → 2^j ≤ split n := by
  obtain ⟨k, hk⟩ := loop_power n n 0
  have hk : split n = 2^k := hk
  refine ⟨⟨k, hk⟩, (split_bounds n h).2, fun j hj => ?_⟩
  have up : n ≤ split n * 2 := loop_ends n n 1 (by rw [Nat.one_mul]; exact Nat.le_of_lt Nat.lt_two_pow_self)
  rw [hk] at up ⊢
  rw [← Nat.pow_succ] at up
  match Nat.lt_or_ge k j with
  | .inl g => exact absurd (Nat.lt_of_lt_of_le hj (Nat.le_trans up (Nat.pow_le_pow_right (by decide) g))) (Nat.lt_irrefl _)
  | .inr g => exact Nat.pow_le_pow_right (by decide) g

/-- `combine`: the `n` values from `xs lo` on. -/
def combine (f : α → α → α) (xs : Nat → α) (lo : Nat) : (n : Nat) → α
  | 0 => xs lo -- never called: `reduce_tree` refuses an empty array
  | 1 => xs lo
  | n + 2 =>
    have _h := split_bounds (n + 2) (Nat.le_add_left 2 n)
    f (combine f xs lo (split (n + 2))) (combine f xs (lo + split (n + 2)) (n + 2 - split (n + 2)))
termination_by n => n
decreasing_by all_goals omega

/-- `reduce_tree` for `n` values; an error if there is none. -/
def reduceTree (f : α → α → α) (xs : Nat → α) (n : Nat) : Option α :=
  if 0 < n then some (combine f xs 0 n) else none

/-! ## A tree without values: only the positions that are combined -/

inductive Shape where
  | value (position : Nat)
  | join (left right : Shape)

def Shape.eval (f : α → α → α) (xs : Nat → α) : Shape → α
  | .value i => xs i
  | .join l r => f (l.eval f xs) (r.eval f xs)

/-- The positions from left to right. -/
def Shape.positions : Shape → List Nat
  | .value i => [i]
  | .join l r => l.positions ++ r.positions

/-- The shape for `n` values from the position `lo` on. It knows neither the values nor `f`. -/
def shape (lo n : Nat) : Shape := combine Shape.join Shape.value lo n

theorem combine_eq_eval (f : α → α → α) (xs : Nat → α) (n lo : Nat) :
    combine f xs lo n = (shape lo n).eval f xs := by
  induction n using Nat.strongRecOn generalizing lo with
  | ind n ih =>
    match n, ih with
    | 0, _ => rw [shape, combine, combine]; rfl
    | 1, _ => rw [shape, combine, combine]; rfl
    | n + 2, ih =>
      have h := split_bounds (n + 2) (Nat.le_add_left 2 n)
      rw [shape, combine, combine, Shape.eval, ih _ h.2, ih _ (by omega), shape, shape]

/-- **The shape depends only on the number of values.** One shape gives the result for all values and
every `f`; nothing is assumed about `f`, so `f a b` may differ from `f b a`. -/
theorem shape_only_from_number (n : Nat) (h : 0 < n) :
    ∃ s : Shape, ∀ (f : α → α → α) (xs : Nat → α), reduceTree f xs n = some (s.eval f xs) :=
  ⟨shape 0 n, fun f xs => by rw [reduceTree, ite_eq_left h, combine_eq_eval]⟩

theorem positions_shape (n lo : Nat) (h : 0 < n) : (shape lo n).positions = List.range' lo n := by
  induction n using Nat.strongRecOn generalizing lo with
  | ind n ih =>
    match n, ih, h with
    | 1, _, _ => rw [shape, combine]; rfl
    | n + 2, ih, _ =>
      have b := split_bounds (n + 2) (Nat.le_add_left 2 n)
      have i1 := ih _ b.2 lo b.1
      have i2 := ih (n + 2 - split (n + 2)) (by omega) (lo + split (n + 2)) (by omega)
      rw [shape] at i1 i2
      rw [shape, combine, Shape.positions, i1, i2, List.range'_append_1]
      congr 1; omega

/-- **Every value is used exactly once, and the order stays.** -/
theorem every_value_once_in_order (n : Nat) (h : 0 < n) : (shape 0 n).positions = List.range n := by
  rw [positions_shape n 0 h, List.range_eq_range']

/-- The two parts of the tree. -/
theorem shape_splits (n : Nat) (h : 2 ≤ n) (lo : Nat) :
    shape lo n = .join (shape lo (split n)) (shape (lo + split n) (n - split n)) := by
  match n, h with
  | n + 2, _ => rw [shape, combine]; rfl

end Reduce
