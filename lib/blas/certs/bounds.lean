/-
The library `blas`: how far are its results from the exact ones?

Modelled: `matmul_fixed_tree` and `binned_dot_f64` in `crates/cjc-runtime/src`, for one entry of the
result. THIS PROVES THE MODEL, NOT THE RUST CODE. A test compares the results of both, bit for bit.

Every number here is a whole number: a float is a multiple of 2^-1074, an exact product of two floats
one of 2^-2148, and 2^-2148 is the unit. So half the smallest float is `tiny` = 2^1073 units.

What is proved, for every number k of products. S is the sum of their sizes, u = 2^-53:
- `entry_bound`: an entry of `gemm`, `gemv` or `spmv` is off by at most
  ((1 + u)^m - 1) S + (1 + u)^m k 2^-1075, where m = `roundings k`.
- `growth`: (1 + u)^m - 1 is at most m u / (1 - m u).
- `vdot_bound`: `vdot` is off by at most u abs(exact) + u (1 + u) (S + k 2^-1022).
- `axpy_bound`: an element of `axpy` is off by at most
  u (2 + u) abs(a x) + u abs(y) + (1 + u) 2^-1075.
- `rnd_rounds`: rounding to the nearest float, ties to even, is a rounding of the kind that the
  bounds need. So they assume nothing about it.

What the theorems ask for: `entry_bound` and `vdot_bound` hold for every list `z` of exact products,
without a condition. `axpy_bound` asks that `y` is a float (`rnd y = y`).
- Underflow is included. A product below the normal range loses up to half the smallest float, 2^-1075,
  whatever its own size: 1e-200 * 1e-200 gives 0. The last term of each bound counts this, so there the
  error is small in absolute terms, not compared with the result.
- Overflow is not in the model. No theorem excludes it: floats have no upper limit here, so for
  1e200 * 1e200 the model gives a number and the code an infinity. The bounds say something about the
  code only if the inputs and its result are finite.

Also not in the model:
- That the processor rounds like `rnd`, and that the kernels for AVX2 and AVX-512, the tiles and the
  threads add in the order of this model. Tests check the second.

Core Lean only. Check it with `cjcl pkg verify lib/blas`.
-/

set_option exponentiation.threshold 3000

namespace Blas

variable {α : Type}

/-! ## The tree over the blocks

`matmul_fixed_tree` does not call `fixed_tree_reduce`. It keeps the sums of the blocks on a stack, joins
the top two while they cover equally many blocks, and at the end joins the rest from the top. This is the
same tree, evaluated from left to right; `tests/test_blas_proof.rs` compares the results for 1 to 200
blocks. The model below is the recursive form. -/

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

/-- The left part is at least one half, and fits into the next smaller power of two. -/
theorem split_half (n d : Nat) (h : 2 ≤ n) (hd : n ≤ 2^(d + 1)) : split n ≤ 2^d ∧ n ≤ split n * 2 := by
  obtain ⟨k, hk⟩ := loop_power n n 0
  have hk : split n = 2^k := hk
  have up : n ≤ split n * 2 := loop_ends n n 1 (by rw [Nat.one_mul]; exact Nat.le_of_lt Nat.lt_two_pow_self)
  refine ⟨?_, up⟩
  have lt := (split_bounds n h).2
  rw [hk] at lt ⊢
  match Nat.lt_or_ge d k with
  | .inl g => exact absurd (Nat.lt_of_lt_of_le lt (Nat.le_trans hd (Nat.pow_le_pow_right (by decide) g))) (Nat.lt_irrefl _)
  | .inr g => exact Nat.pow_le_pow_right (by decide) g

/-- `combine`: the `n` values from `xs lo` on. -/
def combine (f : α → α → α) (xs : Nat → α) (lo : Nat) : (n : Nat) → α
  | 0 => xs lo -- never called: no product gives 0
  | 1 => xs lo
  | n + 2 =>
    have _h := split_bounds (n + 2) (Nat.le_add_left 2 n)
    f (combine f xs lo (split (n + 2))) (combine f xs (lo + split (n + 2)) (n + 2 - split (n + 2)))
termination_by n => n
decreasing_by all_goals omega

/-! ## Errors -/

/-- `x` is `v` up to `m` roundings. `S` is at least the size of `v`; `T` counts what is lost below the
normal range. With u = 1 / B: abs(x - v) <= ((1 + u)^m - 1) S + (1 + u)^m T. -/
def Err (B m : Nat) (x v : Int) (S T : Nat) : Prop :=
  v.natAbs ≤ S ∧ (x - v).natAbs * B^m + B^m * S ≤ (B + 1)^m * (S + T)

theorem Err.more {B m : Nat} {x v : Int} {S T : Nat} (h : Err B m x v S T) : Err B (m + 1) x v S T := by
  obtain ⟨h1, h2⟩ := h
  refine ⟨h1, ?_⟩
  generalize (x - v).natAbs = e at *
  have a := Nat.mul_le_mul_right (B + 1) h2
  have e1 : (e * B^m + B^m * S) * (B + 1) = e * B^(m + 1) + B^(m + 1) * S + (e * B^m + B^m * S) := by
    rw [Nat.mul_add, Nat.mul_one, Nat.add_mul, Nat.pow_succ, Nat.mul_assoc e, Nat.mul_right_comm]
  have e2 : (B + 1)^m * (S + T) * (B + 1) = (B + 1)^(m + 1) * (S + T) := by
    rw [Nat.pow_succ, Nat.mul_right_comm]
  rw [e1, e2] at a
  exact Nat.le_trans (Nat.le_add_right _ _) a

theorem Err.mono {B m : Nat} {x v : Int} {S T : Nat} (h : Err B m x v S T) (j : Nat) : Err B (m + j) x v S T := by
  induction j with
  | zero => exact h
  | succ j ih => exact ih.more

theorem Err.le {B m n : Nat} {x v : Int} {S T : Nat} (h : Err B m x v S T) (hn : m ≤ n) : Err B n x v S T := by
  have := h.mono (n - m)
  rwa [Nat.add_sub_cancel' hn] at this

/-- **One more rounded addition is one more rounding.** -/
theorem Err.add {B m : Nat} {x y v w r : Int} {S S' T T' : Nat} (hx : Err B m x v S T) (hy : Err B m y w S' T')
    (hr : (r - (x + y)).natAbs * B ≤ (x + y).natAbs) : Err B (m + 1) r (v + w) (S + S') (T + T') := by
  obtain ⟨h1, h2⟩ := hx
  obtain ⟨h3, h4⟩ := hy
  refine ⟨by omega, ?_⟩
  have a1 : (r - (v + w)).natAbs ≤ (r - (x + y)).natAbs + ((x - v).natAbs + (y - w).natAbs) := by omega
  have a2 : (x + y).natAbs ≤ S + S' + ((x - v).natAbs + (y - w).natAbs) := by omega
  generalize (r - (v + w)).natAbs = e at *
  generalize (r - (x + y)).natAbs = f at *
  generalize (x + y).natAbs = z at *
  generalize (x - v).natAbs = p at *
  generalize (y - w).natAbs = q at *
  have a3 : e * B ≤ (S + S') + (B + 1) * (p + q) := by
    have := Nat.mul_le_mul_right B a1
    rw [Nat.add_mul] at this
    have c : (B + 1) * (p + q) = (p + q) * B + (p + q) := by rw [Nat.add_mul, Nat.one_mul, Nat.mul_comm]
    omega
  have a4 : (p + q) * B^m + B^m * (S + S') ≤ (B + 1)^m * (S + S' + (T + T')) := by
    have c : S + S' + (T + T') = (S + T) + (S' + T') := by omega
    rw [c, Nat.add_mul, Nat.mul_add, Nat.mul_add]; omega
  generalize S + S' = Q at *
  generalize T + T' = R at *
  have a5 := Nat.mul_le_mul_right (B^m) a3
  have a6 := Nat.mul_le_mul_left (B + 1) a4
  have e1 : e * B * B^m = e * B^(m + 1) := by rw [Nat.pow_succ, Nat.mul_assoc, Nat.mul_comm B]
  have e2 : (B + 1) * ((B + 1)^m * (Q + R)) = (B + 1)^(m + 1) * (Q + R) := by
    rw [Nat.pow_succ, ← Nat.mul_assoc, Nat.mul_comm (B + 1)]
  have e3 : (Q + (B + 1) * (p + q)) * B^m = B^m * Q + (B + 1) * ((p + q) * B^m) := by
    rw [Nat.add_mul, Nat.mul_comm Q, Nat.mul_assoc]
  have e4 : (B + 1) * ((p + q) * B^m + B^m * Q) = (B + 1) * ((p + q) * B^m) + (B^(m + 1) * Q + B^m * Q) := by
    rw [Nat.mul_add]; congr 1
    rw [Nat.add_mul, Nat.one_mul, ← Nat.mul_assoc, Nat.mul_comm B, ← Nat.pow_succ]
  rw [e1, e3] at a5
  rw [e2, e4] at a6
  omega

/-! ## What the bounds need from a rounding -/

/-- `fl` rounds with an error of at most 1 / B of the value, or `t` below the normal range. `x` is a
float when `fl x = x`. -/
structure Rounds (B t : Nat) (fl : Int → Int) : Prop where
  near : ∀ z, (fl z - z).natAbs * B ≤ z.natAbs + B * t
  /-- Sums of two floats lose nothing below the normal range. -/
  sum : ∀ x y, fl x = x → fl y = y → (fl (x + y) - (x + y)).natAbs * B ≤ (x + y).natAbs
  float : ∀ z, fl (fl z) = fl z

variable {B t : Nat} {fl : Int → Int}

theorem Rounds.product (H : Rounds B t fl) (z : Int) : Err B 1 (fl z) z z.natAbs t := by
  refine ⟨Nat.le_refl _, ?_⟩
  have := H.near z
  rw [Nat.pow_one, Nat.pow_one, Nat.add_mul, Nat.one_mul, Nat.mul_add]
  omega

/-! ## The kernel: products, blocks of 64, tree -/

/-- One block: `s += p` from 0 on. -/
def block (fl : Int → Int) (p : List Int) : Int := p.foldl (fun s x => fl (s + x)) 0

/-- The sum of the block with the number `i`. -/
def blocks (fl : Int → Int) (p : List Int) (i : Nat) : Int := block fl ((p.drop (64 * i)).take 64)

/-- One entry of the result from the exact products `z`. -/
def entry (fl : Int → Int) (z : List Int) : Int :=
  if z.length = 0 then 0
  else combine (fun a b => fl (a + b)) (blocks fl (z.map fl)) 0 ((z.length + 63) / 64)

/-- The least d with n <= 2^d. -/
def depth (n : Nat) : Nat := if n ≤ 1 then 0 else Nat.log2 (n - 1) + 1

/-- How many roundings can one of `k` products meet? -/
def roundings (k : Nat) : Nat := min k 64 + depth ((k + 63) / 64)

def total : List Int → Int
  | [] => 0
  | x :: l => x + total l

/-- S, the sum of the sizes. -/
def size : List Int → Nat
  | [] => 0
  | x :: l => x.natAbs + size l

theorem total_append : ∀ a b, total (a ++ b) = total a + total b
  | [], b => by rw [List.nil_append, total, Int.zero_add]
  | x :: a, b => by rw [List.cons_append, total, total, total_append a b, Int.add_assoc]

theorem size_append : ∀ a b, size (a ++ b) = size a + size b
  | [], b => by rw [List.nil_append, size, Nat.zero_add]
  | x :: a, b => by rw [List.cons_append, size, size, size_append a b, Nat.add_assoc]

theorem foldl_err (H : Rounds B t fl) : ∀ (l : List Int) (m : Nat) (s v : Int) (S T : Nat), 1 ≤ m → fl s = s →
    Err B m s v S T →
      Err B (m + l.length) ((l.map fl).foldl (fun s x => fl (s + x)) s) (v + total l) (S + size l) (T + t * l.length) ∧
      fl ((l.map fl).foldl (fun s x => fl (s + x)) s) = (l.map fl).foldl (fun s x => fl (s + x)) s
  | [], m, s, v, S, T, _, hs, h => by
    refine ⟨?_, hs⟩
    rw [total, size, Int.add_zero]; exact h
  | x :: l, m, s, v, S, T, hm, hs, h => by
    have h1 := h.add ((H.product x).le hm) (H.sum s (fl x) hs (H.float x))
    have h2 := foldl_err H l (m + 1) _ _ _ _ (by omega) (H.float (s + fl x)) h1
    rw [List.map_cons, List.foldl_cons, List.length_cons, total, size, ← Int.add_assoc, ← Nat.add_assoc S]
    have e1 : m + (l.length + 1) = m + 1 + l.length := by omega
    have e2 : T + t * (l.length + 1) = T + t + t * l.length := by rw [Nat.mul_add, Nat.mul_one]; omega
    rw [e1, e2]; exact h2

/-- A block of n products: its first product meets one rounding of its own and n - 1 additions. -/
theorem block_err (H : Rounds B t fl) (h0 : fl 0 = 0) (l : List Int) :
    Err B l.length (block fl (l.map fl)) (total l) (size l) (t * l.length) ∧
      fl (block fl (l.map fl)) = block fl (l.map fl) := by
  match l with
  | [] =>
    refine ⟨⟨Nat.le_refl _, ?_⟩, h0⟩
    show (0 - 0 : Int).natAbs * B^0 + B^0 * 0 ≤ _
    rw [Int.sub_self, Int.natAbs_zero, Nat.zero_mul, Nat.mul_zero]; exact Nat.zero_le _
  | x :: l =>
    have h := foldl_err H l 1 (fl x) x x.natAbs t (Nat.le_refl 1) (H.float x) (H.product x)
    rw [block, List.map_cons, List.foldl_cons, Int.zero_add, H.float, List.length_cons, total, size]
    have e1 : l.length + 1 = 1 + l.length := Nat.add_comm _ _
    have e2 : t * (1 + l.length) = t + t * l.length := by rw [Nat.mul_add, Nat.mul_one]
    rw [e1, e2]; exact h

/-! ## The tree -/

/-- `f lo + ... + f (lo + n - 1)`. -/
def sumI (f : Nat → Int) (lo : Nat) : Nat → Int
  | 0 => 0
  | n + 1 => sumI f lo n + f (lo + n)

def sumN (f : Nat → Nat) (lo : Nat) : Nat → Nat
  | 0 => 0
  | n + 1 => sumN f lo n + f (lo + n)

theorem sumI_add (f : Nat → Int) (lo a : Nat) : ∀ b, sumI f lo (a + b) = sumI f lo a + sumI f (lo + a) b
  | 0 => by rw [Nat.add_zero, sumI, Int.add_zero]
  | b + 1 => by rw [← Nat.add_assoc, sumI, sumI, sumI_add f lo a b, Int.add_assoc, Nat.add_assoc]

theorem sumN_add (f : Nat → Nat) (lo a : Nat) : ∀ b, sumN f lo (a + b) = sumN f lo a + sumN f (lo + a) b
  | 0 => by rw [Nat.add_zero, sumN, Nat.add_zero]
  | b + 1 => by rw [← Nat.add_assoc, sumN, sumN, sumN_add f lo a b, Nat.add_assoc, Nat.add_assoc]

/-- A tree over at most 2^d leaves adds at most d roundings. -/
theorem tree_err (H : Rounds B t fl) (m : Nat) (x v : Nat → Int) (S T : Nat → Nat)
    (hx : ∀ i, Err B m (x i) (v i) (S i) (T i) ∧ fl (x i) = x i) :
    ∀ (d n lo : Nat), 0 < n → n ≤ 2^d →
      Err B (m + d) (combine (fun a b => fl (a + b)) x lo n) (sumI v lo n) (sumN S lo n) (sumN T lo n) ∧
      fl (combine (fun a b => fl (a + b)) x lo n) = combine (fun a b => fl (a + b)) x lo n
  | d, 1, lo, _, _ => by
    rw [combine, sumI, sumN, sumN, sumI, sumN, sumN, Int.zero_add, Nat.zero_add, Nat.zero_add]
    exact ⟨(hx lo).1.mono d, (hx lo).2⟩
  | 0, n + 2, _, _, h => absurd (Nat.le_of_succ_le_succ h) (Nat.not_succ_le_zero n)
  | d + 1, n + 2, lo, _, h => by
    obtain ⟨b1, b2⟩ := split_bounds (n + 2) (Nat.le_add_left 2 n)
    obtain ⟨p1, p2⟩ := split_half (n + 2) d (Nat.le_add_left 2 n) h
    rw [combine]
    generalize split (n + 2) = s at *
    obtain ⟨l1, l2⟩ := tree_err H m x v S T hx d s lo b1 p1
    obtain ⟨r1, r2⟩ := tree_err H m x v S T hx d (n + 2 - s) (lo + s) (Nat.sub_pos_of_lt b2)
      (Nat.le_trans (Nat.sub_le_of_le_add (by rw [← Nat.mul_two]; exact p2)) p1)
    have e : n + 2 = s + (n + 2 - s) := (Nat.add_sub_of_le (Nat.le_of_lt b2)).symm
    refine ⟨?_, H.float _⟩
    rw [show sumI v lo (n + 2) = _ from by rw [e, sumI_add], show sumN S lo (n + 2) = _ from by rw [e, sumN_add],
      show sumN T lo (n + 2) = _ from by rw [e, sumN_add]]
    have k := l1.add r1 (H.sum _ _ l2 r2)
    exact k

theorem le_depth (n : Nat) : n ≤ 2^depth n := by
  rw [depth]
  by_cases h : n ≤ 1
  · rw [ite_eq_left h]; exact h
  · rw [ite_eq_right h]
    have := @Nat.lt_log2_self (n - 1)
    omega

/-! ## The blocks together are the whole list -/

theorem take_add : ∀ (a b : Nat) (l : List Int), l.take (a + b) = l.take a ++ (l.drop a).take b
  | 0, b, l => by rw [Nat.zero_add, List.take_zero, List.drop_zero, List.nil_append]
  | a + 1, b, [] => by rw [List.take_nil, List.take_nil, List.drop_nil, List.take_nil, List.nil_append]
  | a + 1, b, x :: l => by
    rw [Nat.add_right_comm, List.take_succ_cons, List.take_succ_cons, List.drop_succ_cons, take_add a b l, List.cons_append]

theorem take_blocks (l : List Int) (c : Nat) : l.take (64 * (c + 1)) = l.take (64 * c) ++ (l.drop (64 * c)).take 64 := by
  rw [Nat.mul_add, Nat.mul_one, take_add]

theorem total_blocks (l : List Int) : ∀ c, sumI (fun i => total ((l.drop (64 * i)).take 64)) 0 c = total (l.take (64 * c))
  | 0 => by rw [Nat.mul_zero, List.take_zero]; rfl
  | c + 1 => by rw [take_blocks, total_append, sumI, total_blocks l c, Nat.zero_add]

theorem size_blocks (l : List Int) : ∀ c, sumN (fun i => size ((l.drop (64 * i)).take 64)) 0 c = size (l.take (64 * c))
  | 0 => by rw [Nat.mul_zero, List.take_zero]; rfl
  | c + 1 => by rw [take_blocks, size_append, sumN, size_blocks l c, Nat.zero_add]

theorem length_blocks (l : List Int) (t : Nat) :
    ∀ c, sumN (fun i => t * ((l.drop (64 * i)).take 64).length) 0 c = t * (l.take (64 * c)).length
  | 0 => by rw [Nat.mul_zero, List.take_zero]; rfl
  | c + 1 => by rw [take_blocks, List.length_append, Nat.mul_add, sumN, length_blocks l t c, Nat.zero_add]

/-- The bound for every rounding of the right kind. -/
theorem entry_err (H : Rounds B t fl) (h0 : fl 0 = 0) (z : List Int) :
    Err B (roundings z.length) (entry fl z) (total z) (size z) (t * z.length) := by
  rw [entry]
  by_cases hz : z.length = 0
  · rw [ite_eq_left hz]
    match z, hz with
    | [], _ =>
      refine ⟨Nat.le_refl _, ?_⟩
      show (0 - 0 : Int).natAbs * B^0 + B^0 * 0 ≤ _
      rw [Int.sub_self, Int.natAbs_zero, Nat.zero_mul, Nat.mul_zero]; exact Nat.zero_le _
  · rw [ite_eq_right hz, roundings]
    have hx : ∀ i, Err B (min z.length 64) (blocks fl (z.map fl) i) (total ((z.drop (64 * i)).take 64))
        (size ((z.drop (64 * i)).take 64)) (t * ((z.drop (64 * i)).take 64).length) ∧
        fl (blocks fl (z.map fl) i) = blocks fl (z.map fl) i := by
      intro i
      rw [blocks, ← List.map_drop, ← List.map_take]
      obtain ⟨h1, h2⟩ := block_err H h0 ((z.drop (64 * i)).take 64)
      refine ⟨h1.le ?_, h2⟩
      rw [List.length_take, List.length_drop]; omega
    have h := (tree_err H _ _ _ _ _ hx (depth ((z.length + 63) / 64)) ((z.length + 63) / 64) 0 (by omega)
      (le_depth _)).1
    rw [total_blocks, size_blocks, length_blocks, List.take_of_length_le (by omega)] at h
    exact h

/-! ## Rounding to the nearest float -/

/-- The exponent of the last bit that a float of this size has; floats are multiples of 2^1074 units. -/
def last (n : Nat) : Nat := max 1074 (Nat.log2 n - 52)

/-- Is the part that is cut off more than one half, or one half after an odd digit? -/
def up (n : Nat) : Bool :=
  2^(last n - 1) < n % 2^last n || (n % 2^last n == 2^(last n - 1) && n / 2^last n % 2 == 1)

/-- Rounding to the nearest float, ties to even. -/
def rndNat (n : Nat) : Nat := (n / 2^last n + (up n).toNat) * 2^last n

def rnd (z : Int) : Int := if z < 0 then -(rndNat z.natAbs : Int) else rndNat z.natAbs

def tiny : Nat := 2^1073

/-- The error is at most half a step. -/
theorem rndNat_half (n : Nat) : 2 * ((rndNat n : Int) - n).natAbs ≤ 2^last n := by
  have p : 2^last n = 2 * 2^(last n - 1) := by
    have : last n = (last n - 1) + 1 := by have : 1074 ≤ last n := Nat.le_max_left _ _; omega
    rw [show 2^last n = 2^((last n - 1) + 1) from by rw [← this], Nat.pow_succ, Nat.mul_comm]
  have dm := Nat.div_add_mod n (2^last n)
  have lt := Nat.mod_lt n (Nat.two_pow_pos (last n))
  have hu : (up n = true → 2^(last n - 1) ≤ n % 2^last n) ∧ (up n = false → n % 2^last n ≤ 2^(last n - 1)) := by
    rw [up]
    generalize n % 2^last n = r
    generalize n / 2^last n % 2 = o
    generalize 2^(last n - 1) = g
    refine ⟨fun h => ?_, fun h => ?_⟩
    · cases c : decide (g < r) with
      | true => exact Nat.le_of_lt (of_decide_eq_true c)
      | false =>
        rw [c, Bool.false_or] at h
        cases c2 : (r == g) with
        | true => exact Nat.le_of_eq (Nat.eq_of_beq_eq_true c2).symm
        | false => rw [c2, Bool.false_and] at h; exact Bool.noConfusion h
    · cases c : decide (g < r) with
      | true => rw [c, Bool.true_or] at h; exact Bool.noConfusion h
      | false => exact Nat.le_of_not_lt (of_decide_eq_false c)
  rw [rndNat]
  generalize 2^(last n - 1) = g at *
  generalize 2^last n = s at *
  generalize n % s = r at *
  rw [Nat.add_mul, Nat.mul_comm (n / s)]
  generalize s * (n / s) = q at *
  cases c : up n with
  | true => have := hu.1 c; rw [Bool.toNat_true, Nat.one_mul]; omega
  | false => have := hu.2 c; rw [Bool.toNat_false, Nat.zero_mul]; omega

/-- A multiple of the last place stays. -/
theorem rndNat_multiple (n : Nat) (h : n % 2^last n = 0) : rndNat n = n := by
  have u : up n = false := by
    rw [up, h]
    have : 0 < 2^(last n - 1) := Nat.two_pow_pos _
    generalize 2^(last n - 1) = g at *
    match g, this with
    | g + 1, _ => rfl
  rw [rndNat, u, Bool.toNat_false, Nat.add_zero, Nat.mul_comm]
  have := Nat.div_add_mod n (2^last n)
  rw [h, Nat.add_zero] at this; exact this

theorem two_pow_mod (a b q : Nat) (h : a ≤ b) : q * 2^b % 2^a = 0 := by
  have : 2^b = 2^(b - a) * 2^a := by rw [← Nat.pow_add, Nat.sub_add_cancel h]
  rw [this, ← Nat.mul_assoc]; exact Nat.mul_mod_left _ _

theorem rndNat_float (n : Nat) : rndNat (rndNat n) = rndNat n := by
  apply rndNat_multiple
  have q : n / 2^last n + (up n).toNat ≤ 2^53 := by
    have h1 := @Nat.lt_log2_self n
    have h2 : Nat.log2 n + 1 ≤ 53 + last n := by have : Nat.log2 n - 52 ≤ last n := Nat.le_max_right _ _; omega
    have h3 := Nat.lt_of_lt_of_le h1 (Nat.pow_le_pow_right (by decide) h2)
    rw [Nat.pow_add] at h3
    have h4 : n / 2^last n < 2^53 := by
      refine Nat.lt_of_not_le fun c => ?_
      exact absurd (Nat.le_trans (Nat.mul_le_mul_right _ c) (Nat.div_mul_le_self n _)) (Nat.not_le_of_lt h3)
    have h5 : (up n).toNat ≤ 1 := Bool.toNat_le _
    omega
  have big : 1074 ≤ last n := Nat.le_max_left _ _
  rw [rndNat]
  generalize n / 2^last n + (up n).toNat = a at *
  generalize last n = e at *
  match Nat.lt_or_ge a (2^53) with
  | .inl lt =>
    apply two_pow_mod
    rw [last]
    refine Nat.max_le.mpr ⟨big, ?_⟩
    by_cases z : a * 2^e = 0
    · rw [z]; exact Nat.zero_le _
    · have : a * 2^e < 2^(53 + e) := by rw [Nat.pow_add]; exact Nat.mul_lt_mul_of_pos_right lt (Nat.two_pow_pos e)
      have := (Nat.log2_lt z).mpr this
      omega
  | .inr ge =>
    have : a = 2^53 := Nat.le_antisymm q ge
    rw [this, ← Nat.pow_add, last]
    have g := (Nat.log2_lt (Nat.ne_of_gt (Nat.two_pow_pos (53 + e)))).mpr (Nat.pow_lt_pow_succ (by decide : 1 < 2))
    have m : max 1074 (Nat.log2 (2^(53 + e)) - 52) ≤ 53 + e := by
      generalize Nat.log2 (2^(53 + e)) = w at *
      exact Nat.max_le.mpr ⟨by omega, by omega⟩
    have := two_pow_mod _ _ 1 m
    rwa [Nat.one_mul] at this

theorem rndNat_low (n : Nat) : rndNat n % 2^1074 = 0 := two_pow_mod _ _ _ (Nat.le_max_left _ _)

theorem rndNat_near (n : Nat) : ((rndNat n : Int) - n).natAbs * 2^53 ≤ n + 2^53 * tiny ∧
    (n % 2^1074 = 0 → ((rndNat n : Int) - n).natAbs * 2^53 ≤ n) := by
  have h := rndNat_half n
  match Nat.lt_or_ge 1074 (Nat.log2 n - 52) with
  | .inl big =>
    have l : last n = Nat.log2 n - 52 := Nat.max_eq_right (Nat.le_of_lt big)
    have z : n ≠ 0 := by intro c; rw [c, Nat.log2_zero] at big; exact absurd big (by decide)
    have s : 2^last n * 2^52 ≤ n := by
      rw [l, ← Nat.pow_add, show Nat.log2 n - 52 + 52 = Nat.log2 n from by omega]; exact Nat.log2_self_le z
    generalize ((rndNat n : Int) - n).natAbs = e at *
    generalize 2^last n = w at *
    have : e * 2^53 ≤ n := by
      have k := Nat.le_trans (Nat.mul_le_mul_right (2^52) h) s
      rw [Nat.mul_comm 2 e, Nat.mul_assoc] at k; exact k
    exact ⟨Nat.le_trans this (Nat.le_add_right _ _), fun _ => this⟩
  | .inr small =>
    have l : last n = 1074 := Nat.max_eq_left small
    refine ⟨?_, fun m => ?_⟩
    · have p : (2:Nat)^1074 = 2 * tiny := by rw [tiny, ← Nat.pow_succ']
      rw [l, p] at h
      generalize ((rndNat n : Int) - n).natAbs = e at *
      generalize tiny = c at *
      omega
    · rw [rndNat_multiple n (by rw [l]; exact m), Int.sub_self]; exact Nat.zero_le _

theorem rnd_natAbs (z : Int) : (rnd z - z).natAbs = ((rndNat z.natAbs : Int) - z.natAbs).natAbs := by
  rw [rnd]
  by_cases h : z < 0
  · rw [ite_eq_left h]; omega
  · rw [ite_eq_right h]; omega

theorem rnd_size (z : Int) : (rnd z).natAbs = rndNat z.natAbs := by
  rw [rnd]
  by_cases h : z < 0
  · rw [ite_eq_left h]; omega
  · rw [ite_eq_right h]; omega

theorem rnd_multiple (z : Int) (h : rnd z = z) : ∃ q, z = 2^1074 * q := by
  have a := rnd_size z
  rw [h] at a
  have m := rndNat_low z.natAbs
  rw [← a] at m
  have d := Nat.div_add_mod z.natAbs (2^1074)
  rw [m, Nat.add_zero] at d
  have c := congrArg (Nat.cast (R := Int)) d.symm
  rw [Int.natCast_mul, Int.natCast_pow] at c
  match Int.natAbs_eq z with
  | .inl e => exact ⟨(z.natAbs / 2^1074 : Nat), e.trans c⟩
  | .inr e => exact ⟨-(z.natAbs / 2^1074 : Nat), by rw [Int.mul_neg]; exact e.trans (congrArg Neg.neg c)⟩

/-- **Rounding to the nearest float is what the bounds need**: B = 2^53, and half the smallest float. -/
theorem rnd_rounds : Rounds (2^53) tiny rnd where
  near z := by rw [rnd_natAbs]; exact (rndNat_near _).1
  sum x y hx hy := by
    obtain ⟨p, hp⟩ := rnd_multiple x hx
    obtain ⟨q, hq⟩ := rnd_multiple y hy
    rw [rnd_natAbs]
    refine (rndNat_near _).2 ?_
    rw [hp, hq, ← Int.mul_add, Int.natAbs_mul]
    exact Nat.mul_mod_right _ _
  float z := by
    have a := rnd_size z
    by_cases h : z < 0
    · have e : rnd z = -(rndNat z.natAbs : Int) := by rw [rnd, ite_eq_left h]
      by_cases c : rnd z < 0
      · rw [show rnd (rnd z) = -(rndNat (rnd z).natAbs : Int) from by rw [rnd, ite_eq_left c], a, rndNat_float, e]
      · have : rnd z = 0 := by omega
        rw [this]; rfl
    · have e : rnd z = (rndNat z.natAbs : Int) := by rw [rnd, ite_eq_right h]
      have c : ¬ rnd z < 0 := by omega
      rw [show rnd (rnd z) = (rndNat (rnd z).natAbs : Int) from by rw [rnd, ite_eq_right c], a, rndNat_float, e]

/-! ## The bounds -/

/-- **One entry of `gemm`, `gemv` or `spmv`.** `z` are the exact products. -/
theorem entry_bound (z : List Int) :
    (entry rnd z - total z).natAbs * (2^53)^roundings z.length + (2^53)^roundings z.length * size z
      ≤ (2^53 + 1)^roundings z.length * (size z + tiny * z.length) :=
  (entry_err rnd_rounds rfl z).2

/-- **(1 + 1/B)^m <= 1 / (1 - m/B)**, so the first factor of the bound is at most m u / (1 - m u). -/
theorem growth (B : Nat) : ∀ m, m ≤ B → (B + 1)^m * (B - m) ≤ B^m * B
  | 0, _ => by rw [Nat.pow_zero, Nat.pow_zero, Nat.sub_zero]; exact Nat.le_refl _
  | m + 1, h => by
    have ih := growth B m (Nat.le_of_succ_le h)
    obtain ⟨j, hj⟩ : ∃ j, B = m + 1 + j := ⟨B - (m + 1), by omega⟩
    have e1 : B - (m + 1) = j := by omega
    have e2 : B - m = j + 1 := by omega
    rw [e1]; rw [e2] at ih
    have s : (B + 1) * j ≤ B * (j + 1) := by rw [Nat.add_mul, Nat.mul_add, Nat.one_mul, Nat.mul_one]; omega
    calc (B + 1)^(m + 1) * j = (B + 1)^m * ((B + 1) * j) := by rw [Nat.pow_succ, Nat.mul_assoc]
      _ ≤ (B + 1)^m * (B * (j + 1)) := Nat.mul_le_mul_left _ s
      _ = B * ((B + 1)^m * (j + 1)) := by rw [Nat.mul_left_comm]
      _ ≤ B * (B^m * B) := Nat.mul_le_mul_left _ ih
      _ = B^(m + 1) * B := by rw [Nat.pow_succ, ← Nat.mul_assoc, Nat.mul_comm B (B^m)]

/-- `vdot`: the products are rounded, added without error, and the sum is rounded once. -/
def vdot (fl : Int → Int) (z : List Int) : Int := fl (total (z.map fl))

theorem products_err (H : Rounds B t fl) : ∀ z : List Int,
    (total (z.map fl) - total z).natAbs * B ≤ size z + B * (t * z.length)
  | [] => by show (0 - 0 : Int).natAbs * B ≤ _; rw [show (0 - 0 : Int).natAbs = 0 from rfl, Nat.zero_mul]; exact Nat.zero_le _
  | x :: l => by
    have h1 := H.near x
    have h2 := products_err H l
    rw [List.map_cons, total, total, size, List.length_cons]
    have a : (fl x + total (l.map fl) - (x + total l)).natAbs ≤ (fl x - x).natAbs + (total (l.map fl) - total l).natAbs := by omega
    have b := Nat.mul_le_mul_right B a
    have c : B * (t * (l.length + 1)) = B * (t * l.length) + B * t := by rw [Nat.mul_add, Nat.mul_one, Nat.mul_add]
    rw [Nat.add_mul] at b
    omega

/-- A sum of floats is a multiple of the smallest float, so its rounding loses nothing below the
normal range. -/
theorem total_multiple : ∀ z : List Int, ∃ q, total (z.map rnd) = 2^1074 * q
  | [] => ⟨0, rfl⟩
  | x :: l => by
    obtain ⟨p, hp⟩ := rnd_multiple (rnd x) (rnd_rounds.float x)
    obtain ⟨q, hq⟩ := total_multiple l
    exact ⟨p + q, by rw [List.map_cons, total, hp, hq, Int.mul_add]⟩

/-- Two steps in a row: `b` is near `c`, and `a` is `b` rounded. -/
theorem two_steps (a b c : Int) (B S : Nat) (h1 : (a - b).natAbs * B ≤ b.natAbs) (h2 : (b - c).natAbs * B ≤ S) :
    (a - c).natAbs * B * B ≤ B * c.natAbs + (B + 1) * S := by
  have t1 : (a - c).natAbs ≤ (a - b).natAbs + (b - c).natAbs := by omega
  have t2 : b.natAbs ≤ c.natAbs + (b - c).natAbs := by omega
  generalize (a - c).natAbs = e at *
  generalize (a - b).natAbs = f at *
  generalize (b - c).natAbs = g at *
  generalize b.natAbs = x at *
  generalize c.natAbs = y at *
  have u1 := Nat.mul_le_mul_right B t1
  rw [Nat.add_mul] at u1
  have u2 : e * B ≤ y + g + S := by omega
  have u3 := Nat.mul_le_mul_right B u2
  rw [Nat.add_mul, Nat.add_mul] at u3
  rw [Nat.add_mul, Nat.one_mul, Nat.mul_comm B y, Nat.mul_comm B S]
  omega

/-- **`vdot`**: B^2 error <= B abs(exact) + (B + 1) (S + B k tiny). -/
theorem vdot_bound (z : List Int) :
    (vdot rnd z - total z).natAbs * 2^53 * 2^53
      ≤ 2^53 * (total z).natAbs + (2^53 + 1) * (size z + 2^53 * (tiny * z.length)) := by
  have h1 : (vdot rnd z - total (z.map rnd)).natAbs * 2^53 ≤ (total (z.map rnd)).natAbs := by
    obtain ⟨q, hq⟩ := total_multiple z
    rw [vdot, rnd_natAbs]
    refine (rndNat_near _).2 ?_
    rw [hq, Int.natAbs_mul]; exact Nat.mul_mod_right _ _
  exact two_steps _ _ _ _ _ h1 (products_err rnd_rounds z)

/-- One element of `a * x + y`: `p` is the exact product, `y` a float. -/
def axpy (fl : Int → Int) (p y : Int) : Int := fl (fl p + y)

/-- **`axpy`**: B^2 error <= (2 B + 1) abs(a x) + B abs(y) + (B + 1) B tiny. -/
theorem axpy_bound (p y : Int) (hy : rnd y = y) :
    (axpy rnd p y - (p + y)).natAbs * 2^53 * 2^53
      ≤ (2 * 2^53 + 1) * p.natAbs + 2^53 * y.natAbs + (2^53 + 1) * (2^53 * tiny) := by
  have h1 := rnd_rounds.sum (rnd p) y (rnd_rounds.float p) hy
  have h2 : (rnd p + y - (p + y)).natAbs * 2^53 ≤ p.natAbs + 2^53 * tiny := by
    rw [show rnd p + y - (p + y) = rnd p - p from by omega]; exact rnd_rounds.near p
  refine Nat.le_trans (two_steps _ _ _ _ _ h1 h2) ?_
  have t := Nat.mul_le_mul_left (2^53) (Int.natAbs_add_le p y)
  rw [Nat.mul_add] at t
  rw [Nat.mul_add (2^53 + 1), Nat.add_mul (2^53) 1 p.natAbs, Nat.add_mul (2 * 2^53) 1 p.natAbs, Nat.mul_assoc 2]
  generalize (2^53 + 1) * (2^53 * tiny) = w at *
  generalize 2^53 * (p + y).natAbs = q at *
  generalize 2^53 * p.natAbs = q1 at *
  generalize 2^53 * y.natAbs = q2 at *
  omega

end Blas
