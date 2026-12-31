/-
`sum_exact` of the library `reduce`: the exact sum, rounded once.

Modelled: `BinnedAccumulatorF64` in `crates/cjc-runtime/src/accumulator.rs` with `add`, `add_slice`,
`merge` and `finalize`. THIS PROVES THE MODEL, NOT THE RUST CODE. `tests/test_reduce_proof.rs`
compares the results of both, bit for bit.

What is proved, for at most 2^100 values:
- `finalize_eq_spec`: one by one, in blocks or in any tree of merges, the result is `spec`, which
  knows only the values. The 64-bit limbs are modelled with wrap-around, and nothing ever wraps.
- `order_independent`: so the order does not matter either.
- `nearest`: no other finite float is nearer to the exact sum; of two that are as near, it is the even one.
- `overflow`: from half a step beyond the largest float on, the result is an infinity.

Not in the model:
- The way from `sum_exact` in `lib/reduce/mod.cjcl` through the executors and `Tensor.sum` to the
  accumulator, and the conversion of whole numbers to floats.
- `u64` and `u128` in `add` and `finalize` are natural numbers here, and `|` of parts that do not
  overlap is `+`. `total_count` is left out: no result depends on it.
- The compiler and the processor.

Core Lean only. Check it with `cjcl pkg verify lib/reduce`.
-/

set_option exponentiation.threshold 3000

namespace Reduce

/-! ## Limbs and carries -/

/-- The number that limbs stand for, the lowest first: `Σ limbs[k] * 2^(32k)`. -/
def value : List Int → Int
  | [] => 0
  | x :: r => x + 2^32 * value r

/-- What `i64` keeps of a result: the wrap-around of a release build. -/
def wrap (x : Int) : Int := (x + 2^63) % 2^64 - 2^63

theorem wrap_id {x : Int} (h1 : -2^63 ≤ x) (h2 : x < 2^63) : wrap x = x := by
  unfold wrap; omega

/-- `carry l c`: the loop of `f64_normalize_limbs` with the carry `c` on its way. -/
def carry : List Int → Int → List Int
  | [], _ => []
  | [x], c => [wrap (x + c)]
  | x :: y :: r, c =>
    let t := wrap (x + c)
    wrap (t - wrap (t / 2^32 * 2^32)) :: carry (y :: r) (t / 2^32)

def normalize (l : List Int) : List Int := carry l 0

/-- The same without wrap-around. -/
def carryZ : List Int → Int → List Int
  | [], _ => []
  | [x], c => [x + c]
  | x :: y :: r, c => (x + c) % 2^32 :: carryZ (y :: r) ((x + c) / 2^32)

theorem value_carryZ : ∀ (l : List Int) (c : Int), l ≠ [] → value (carryZ l c) = value l + c
  | [], _, h => absurd rfl h
  | [x], c, _ => by simp only [carryZ, value]; omega
  | x :: y :: r, c, _ => by
    have ih := value_carryZ (y :: r) ((x + c) / 2^32) (by intro h; cases h)
    rw [carryZ, value, ih, show value (x :: y :: r) = x + 2^32 * value (y :: r) from rfl]; omega

/-- All limbs but the last are smaller than `B` in size. -/
def Below (B : Int) : List Int → Prop
  | [] => True
  | [_] => True
  | x :: y :: r => -B < x ∧ x < B ∧ Below B (y :: r)

/-- All limbs but the last are digits from 0 to 2^32 - 1. -/
def Digits : List Int → Prop
  | [] => True
  | [_] => True
  | x :: y :: r => 0 ≤ x ∧ x < 2^32 ∧ Digits (y :: r)

def last : List Int → Int
  | [] => 0
  | [x] => x
  | _ :: y :: r => last (y :: r)

def geo : Nat → Int
  | 0 => 0
  | n + 1 => 1 + 2^32 * geo n

def pow32 : Nat → Int
  | 0 => 1
  | n + 1 => 2^32 * pow32 n

/-- The value without the last limb is small. -/
theorem value_last (B : Int) (hB : 0 < B) : ∀ (l : List Int) (n : Nat), l.length = n + 1 → Below B l →
    value l - pow32 n * last l ≤ B * geo n ∧ -(B * geo n) ≤ value l - pow32 n * last l
  | [], _, h, _ => nomatch h
  | [x], n, h, _ => by
    have : n = 0 := (Nat.succ.inj h).symm
    subst this; simp only [value, last, pow32, geo]; exact ⟨by omega, by omega⟩
  | x :: y :: r, 0, h, _ => nomatch h
  | x :: y :: r, n + 1, h, hb => by
    obtain ⟨i1, i2⟩ := value_last B hB (y :: r) n (Nat.succ.inj h) hb.2.2
    obtain ⟨h1, h2, _⟩ := hb
    have e1 : B * geo (n + 1) = B + 2^32 * (B * geo n) := by
      rw [geo, Int.mul_add, Int.mul_one, ← Int.mul_assoc, ← Int.mul_assoc, Int.mul_comm B]
    have e2 : pow32 (n + 1) * last (x :: y :: r) = 2^32 * (pow32 n * last (y :: r)) := by
      rw [pow32, last, Int.mul_assoc]
    rw [e1, e2, show value (x :: y :: r) = x + 2^32 * value (y :: r) from rfl]
    exact ⟨by omega, by omega⟩

theorem length_carryZ : ∀ (l : List Int) (c : Int), (carryZ l c).length = l.length
  | [], _ => rfl
  | [_], _ => rfl
  | x :: y :: r, c => by
    rw [carryZ, List.length_cons, length_carryZ (y :: r)]; rfl

theorem carryZ_cons (y : Int) (r : List Int) (c : Int) : ∃ z s, carryZ (y :: r) c = z :: s := by
  cases r with
  | nil => exact ⟨_, _, rfl⟩
  | cons a b => exact ⟨_, _, rfl⟩

theorem digits_carryZ : ∀ (l : List Int) (c : Int), Digits (carryZ l c)
  | [], _ => trivial
  | [_], _ => trivial
  | x :: y :: r, c => by
    have ih := digits_carryZ (y :: r) ((x + c) / 2^32)
    obtain ⟨z, s, e⟩ := carryZ_cons y r ((x + c) / 2^32)
    rw [carryZ, e]; rw [e] at ih
    exact ⟨by omega, by omega, ih⟩

theorem below_of_digits : ∀ (l : List Int), Digits l → Below (2^32) l
  | [], _ => trivial
  | [_], _ => trivial
  | _ :: y :: r, ⟨h1, h2, h3⟩ => ⟨by omega, h2, below_of_digits (y :: r) h3⟩

/-- If nothing leaves the range of `i64`, the loop on `i64` is the loop on integers. -/
theorem carry_eq : ∀ (l : List Int) (c : Int), Below (2^62 + 2^34) l → -2^32 ≤ c → c ≤ 2^32 →
    -2^63 ≤ last (carryZ l c) → last (carryZ l c) < 2^63 → carry l c = carryZ l c
  | [], _, _, _, _, _, _ => rfl
  | [x], c, _, _, _, h1, h2 => by
    simp only [carryZ, last] at h1 h2
    rw [carry, carryZ, wrap_id h1 h2]
  | x :: y :: r, c, ⟨h1, h2, h3⟩, c1, c2, h4, h5 => by
    obtain ⟨z, s, e⟩ := carryZ_cons y r ((x + c) / 2^32)
    rw [carryZ, e, last, ← e] at h4 h5
    have hw : wrap (x + c) = x + c := wrap_id (by omega) (by omega)
    have hq : wrap ((x + c) / 2^32 * 2^32) = (x + c) / 2^32 * 2^32 := wrap_id (by omega) (by omega)
    have hr : wrap (x + c - (x + c) / 2^32 * 2^32) = (x + c) % 2^32 := by
      rw [wrap_id (by omega) (by omega)]; omega
    simp only [carry, carryZ, hw, hq, hr]
    rw [carry_eq (y :: r) _ h3 (by omega) (by omega) h4 h5]

/-! ## Rounding -/

/-- The size of the float with the bits `b < 2^63`, in units of 2^-1074. -/
def size (b : Nat) : Nat :=
  if b / 2^52 = 0 then b % 2^52 else (b % 2^52 + 2^52) * 2^(b / 2^52 - 1)

/-- The bits of infinity. All smaller ones are finite floats that are not negative. -/
def inf : Nat := 2047 * 2^52

/-- The last part of `finalize`, on a whole number instead of its limbs. -/
def round (n : Nat) : Nat :=
  if n < 2^53 then n else
    let lo := Nat.log2 n - 52
    let mant := n / 2^lo
    let up := n / 2^(lo - 1) % 2 = 1 ∧ (n % 2^(lo - 1) ≠ 0 ∨ mant % 2 = 1)
    let mant := if up then mant + 1 else mant
    let e := if mant = 2^53 then lo + 2 else lo + 1
    let mant := if mant = 2^53 then mant / 2 else mant
    if 2047 ≤ e then inf else e * 2^52 + mant % 2^52

theorem size_split (e f : Nat) (hf : f < 2^52) :
    size (e * 2^52 + f) = if e = 0 then f else (f + 2^52) * 2^(e - 1) := by
  have h1 : (e * 2^52 + f) / 2^52 = e := by omega
  have h2 : (e * 2^52 + f) % 2^52 = f := by omega
  rw [size, h1, h2]

theorem size_succ (b : Nat) : size (b + 1) = size b + 2^(b / 2^52 - 1) := by
  have hb : b = (b / 2^52) * 2^52 + b % 2^52 := by omega
  have hf : b % 2^52 < 2^52 := by omega
  generalize b / 2^52 = e at hb ⊢
  generalize b % 2^52 = f at hb hf
  subst hb
  rw [size_split e f hf]
  match Nat.lt_or_ge (f + 1) (2^52) with
  | .inl h =>
    rw [Nat.add_assoc, size_split e (f + 1) h]
    match e with
    | 0 => rfl
    | e + 1 =>
      rw [ite_eq_right (Nat.succ_ne_zero e), ite_eq_right (Nat.succ_ne_zero e), Nat.add_sub_cancel,
        show f + 1 + 2^52 = (f + 2^52) + 1 by omega, Nat.succ_mul]
  | .inr h =>
    have : f = 2^52 - 1 := by omega
    subst this
    rw [show e * 2^52 + (2^52 - 1) + 1 = (e + 1) * 2^52 + 0 by omega,
      size_split (e + 1) 0 (by omega), ite_eq_right (Nat.succ_ne_zero e), Nat.add_sub_cancel]
    match e with
    | 0 => rfl
    | e + 1 =>
      rw [ite_eq_right (Nat.succ_ne_zero e), Nat.add_sub_cancel, Nat.pow_succ]; omega

theorem size_lt_succ (b : Nat) : size b < size (b + 1) := by
  rw [size_succ]; exact Nat.lt_add_of_pos_right (Nat.two_pow_pos _)

theorem size_le {b c : Nat} (h : b ≤ c) : size b ≤ size c := by
  induction h with
  | refl => exact Nat.le_refl _
  | step _ ih => exact Nat.le_trans ih (Nat.le_of_lt (size_lt_succ _))

/-- `f` is the last float not above `n`; `r` is the nearer one of `f` and the next, or the even one. -/
def Rounds (n f r : Nat) : Prop :=
  size f ≤ n ∧ n < size (f + 1) ∧
  ((r = f ∧ (2 * n < size f + size (f + 1) ∨ (2 * n = size f + size (f + 1) ∧ f % 2 = 0))) ∨
   (r = f + 1 ∧ (size f + size (f + 1) < 2 * n ∨ (2 * n = size f + size (f + 1) ∧ f % 2 = 1))))

theorem size_small {n : Nat} (h : n < 2^53) : size n = n := by
  have hd : n / 2^52 = 0 ∨ n / 2^52 = 1 := by omega
  rw [size]
  match hd with
  | .inl h0 => rw [ite_eq_left h0]; omega
  | .inr h1 => rw [h1, ite_eq_right (by decide)]; omega

theorem round_spec (n : Nat) : ∃ f r, Rounds n f r ∧ round n = if inf ≤ r then inf else r := by
  match Nat.lt_or_ge n (2^53) with
  | .inl h =>
    have h1 := size_small h
    have h2 := size_lt_succ n
    refine ⟨n, n, ⟨by omega, by omega, .inl ⟨rfl, .inl (by omega)⟩⟩, ?_⟩
    rw [round, ite_eq_left h, ite_eq_right (by unfold inf; omega)]
  | .inr h =>
    have hn : n ≠ 0 := by omega
    have b1 : 2^(Nat.log2 n) ≤ n := Nat.log2_self_le hn
    have b2 : n < 2^(Nat.log2 n + 1) := Nat.lt_log2_self
    have b3 : 53 ≤ Nat.log2 n := (Nat.le_log2 hn).2 h
    obtain ⟨k, hk⟩ : ∃ k, Nat.log2 n = k + 53 := ⟨Nat.log2 n - 53, by omega⟩
    rw [hk] at b1 b2
    have e0 : (2:Nat)^(k + 53) = 2^53 * 2^k := by rw [Nat.pow_add, Nat.mul_comm]
    have e1 : (2:Nat)^(k + 53 + 1) = 2^54 * 2^k := by
      rw [Nat.add_assoc, Nat.pow_add, Nat.mul_comm]
    have e2 : (2:Nat)^(k + 1) = 2 * 2^k := by rw [Nat.pow_succ, Nat.mul_comm]
    have hu : 0 < 2^k := Nat.two_pow_pos k
    rw [e0] at b1
    rw [e1] at b2
    -- half = n / 2^k has 54 bits: the 53 bits of `mant`, and the round bit.
    have d1 := Nat.div_add_mod n (2^k)
    have d2 := Nat.mod_lt n hu
    have hm : n / 2^(k + 1) = n / 2^k / 2 := by rw [e2, Nat.mul_comm, Nat.div_div_eq_div_mul]
    have hlo : 2^53 ≤ n / 2^k := (Nat.le_div_iff_mul_le hu).2 b1
    have hhi : n / 2^k < 2^54 := (Nat.div_lt_iff_lt_mul hu).2 b2
    have hr : round n = round n := rfl
    conv at hr => rhs; rw [round, ite_eq_right (Nat.not_lt.2 h), hk]
    simp only [show k + 53 - 52 = k + 1 by omega, Nat.add_sub_cancel, hm] at hr
    generalize hq : n / 2^k = q at *
    generalize hs : n % 2^k = s at *
    generalize hU : 2^k = u at *
    -- f = bits of the float with the 53 bits `q / 2`.
    have sf : size ((k + 2) * 2^52 + (q / 2 - 2^52)) = q / 2 * (2 * u) := by
      rw [size_split _ _ (by omega), ite_eq_right (by omega), show k + 2 - 1 = k + 1 by omega, e2,
        show q / 2 - 2^52 + 2^52 = q / 2 by omega]
    have sg : size ((k + 2) * 2^52 + (q / 2 - 2^52) + 1) = q / 2 * (2 * u) + 2 * u := by
      rw [size_succ, sf, show ((k + 2) * 2^52 + (q / 2 - 2^52)) / 2^52 - 1 = k + 1 by omega, e2]
    have hqu : u * q = q / 2 * (2 * u) + q % 2 * u := by
      have : q = 2 * (q / 2) + q % 2 := by omega
      calc u * q = u * (2 * (q / 2) + q % 2) := by rw [← this]
        _ = _ := by rw [Nat.mul_add, Nat.mul_comm u (q % 2), ← Nat.mul_assoc, Nat.mul_comm (u * 2), Nat.mul_comm u 2]
    generalize hA : q / 2 * (2 * u) = A at *
    have hpar : ((k + 2) * 2^52 + (q / 2 - 2^52)) % 2 = q / 2 % 2 := by omega
    -- What is left, if the code rounds up, and if it does not.
    have goes_up : (q % 2 = 1 ∧ (s ≠ 0 ∨ q / 2 % 2 = 1)) →
        round n = if inf ≤ (k + 2) * 2^52 + (q / 2 - 2^52) + 1 then inf
          else (k + 2) * 2^52 + (q / 2 - 2^52) + 1 := by
      intro up
      simp only [ite_eq_left up] at hr
      clear up
      rw [hr]
      by_cases t : q / 2 + 1 = 2^53
      · simp only [ite_eq_left t]
        by_cases o : 2047 ≤ k + 1 + 2
        · rw [ite_eq_left o, ite_eq_left (by unfold inf; omega)]
        · rw [ite_eq_right o, ite_eq_right (by unfold inf; omega)]; omega
      · simp only [ite_eq_right t]
        by_cases o : 2047 ≤ k + 1 + 1
        · rw [ite_eq_left o, ite_eq_left (by unfold inf; omega)]
        · rw [ite_eq_right o, ite_eq_right (by unfold inf; omega)]; omega
    have stays : ¬ (q % 2 = 1 ∧ (s ≠ 0 ∨ q / 2 % 2 = 1)) →
        round n = if inf ≤ (k + 2) * 2^52 + (q / 2 - 2^52) then inf
          else (k + 2) * 2^52 + (q / 2 - 2^52) := by
      intro up
      simp only [ite_eq_right up] at hr
      clear up goes_up
      rw [hr]
      have t : ¬ q / 2 = 2^53 := by omega
      simp only [ite_eq_right t]
      by_cases o : 2047 ≤ k + 1 + 1
      · rw [ite_eq_left o, ite_eq_left (by unfold inf; omega)]
      · rw [ite_eq_right o, ite_eq_right (by unfold inf; omega)]; omega
    clear hr
    match Nat.mod_two_eq_zero_or_one q, Nat.decEq s 0, Nat.mod_two_eq_zero_or_one (q / 2) with
    | .inl z, _, _ =>
      refine ⟨(k + 2) * 2^52 + (q / 2 - 2^52), _, ?_, stays (fun up => absurd (z.symm.trans up.1) (by decide))⟩
      clear stays goes_up
      rw [z, Nat.zero_mul] at hqu
      exact ⟨by omega, by omega, .inl ⟨rfl, .inl (by omega)⟩⟩
    | .inr z, .isFalse hs0, _ =>
      refine ⟨(k + 2) * 2^52 + (q / 2 - 2^52), _, ?_, goes_up ⟨z, .inl hs0⟩⟩
      clear stays goes_up
      rw [z, Nat.one_mul] at hqu
      exact ⟨by omega, by omega, .inr ⟨rfl, .inl (by omega)⟩⟩
    | .inr z, .isTrue hs0, .inr w =>
      refine ⟨(k + 2) * 2^52 + (q / 2 - 2^52), _, ?_, goes_up ⟨z, .inr w⟩⟩
      clear stays goes_up
      rw [z, Nat.one_mul] at hqu
      exact ⟨by omega, by omega, .inr ⟨rfl, .inr ⟨by omega, by omega⟩⟩⟩
    | .inr z, .isTrue hs0, .inl w =>
      refine ⟨(k + 2) * 2^52 + (q / 2 - 2^52), _, ?_, stays (fun up => up.2.elim (fun h => h hs0) (fun h => absurd (w.symm.trans h) (by decide)))⟩
      clear stays goes_up
      rw [z, Nat.one_mul] at hqu
      exact ⟨by omega, by omega, .inl ⟨rfl, .inr ⟨by omega, by omega⟩⟩⟩

/-- The distance of two whole numbers. -/
def dist (a b : Nat) : Nat := (a - b) + (b - a)

theorem size_lt {b c : Nat} (h : b < c) : size b < size c :=
  Nat.lt_of_lt_of_le (size_lt_succ b) (size_le h)

/-- A finite result is a nearest float, and the even one of two. -/
theorem round_nearest (n c : Nat) (hr : round n ≠ inf) :
    round n < inf ∧ dist n (size (round n)) ≤ dist n (size c) ∧
    (dist n (size (round n)) = dist n (size c) → c ≠ round n → round n % 2 = 0) := by
  obtain ⟨f, r, ⟨h1, h2, h3⟩, e⟩ := round_spec n
  by_cases o : inf ≤ r
  · rw [ite_eq_left o] at e; exact absurd e hr
  · rw [ite_eq_right o] at e
    rw [e]
    clear hr e
    refine ⟨Nat.lt_of_not_le o, ?_⟩
    clear o
    unfold dist
    -- Where `c` is, and which of the two floats around `n` was taken.
    have near : (r = f ∧ 2 * n < size f + size (f + 1)) ∨
        (r = f ∧ 2 * n = size f + size (f + 1) ∧ f % 2 = 0) ∨
        (r = f + 1 ∧ size f + size (f + 1) < 2 * n) ∨
        (r = f + 1 ∧ 2 * n = size f + size (f + 1) ∧ f % 2 = 1) :=
      match h3 with
      | .inl ⟨a, .inl b⟩ => .inl ⟨a, b⟩
      | .inl ⟨a, .inr b⟩ => .inr (.inl ⟨a, b⟩)
      | .inr ⟨a, .inl b⟩ => .inr (.inr (.inl ⟨a, b⟩))
      | .inr ⟨a, .inr b⟩ => .inr (.inr (.inr ⟨a, b⟩))
    clear h3
    have hc : c < f ∨ c = f ∨ c = f + 1 ∨ f + 1 < c := by omega
    rcases hc with h | h | h | h
    · have := size_lt h
      clear h
      rcases near with ⟨a, b⟩ | ⟨a, b, d⟩ | ⟨a, b⟩ | ⟨a, b, d⟩ <;> subst a <;>
        exact ⟨by omega, fun _ _ => by omega⟩
    · subst h
      rcases near with ⟨a, b⟩ | ⟨a, b, d⟩ | ⟨a, b⟩ | ⟨a, b, d⟩ <;> subst a <;>
        exact ⟨by omega, fun _ _ => by omega⟩
    · subst h
      rcases near with ⟨a, b⟩ | ⟨a, b, d⟩ | ⟨a, b⟩ | ⟨a, b, d⟩ <;> subst a <;>
        exact ⟨by omega, fun _ _ => by omega⟩
    · have := size_lt h
      clear h
      rcases near with ⟨a, b⟩ | ⟨a, b, d⟩ | ⟨a, b⟩ | ⟨a, b, d⟩ <;> subst a <;>
        exact ⟨by omega, fun _ _ => by omega⟩

/-- The result is infinite from half a step above the largest float on, as IEEE 754 wants. -/
theorem round_inf (n : Nat) : round n = inf ↔ 2^2098 - 2^2044 ≤ n := by
  obtain ⟨f, r, ⟨h1, h2, h3⟩, e⟩ := round_spec n
  have z1 : size (inf - 1) = 2^2098 - 2^2045 := by decide
  have z2 : size inf = 2^2098 := by decide
  have key : inf ≤ r ↔ 2^2098 - 2^2044 ≤ n := by
    have hf : f + 1 ≤ inf - 1 ∨ f = inf - 1 ∨ inf ≤ f := by unfold inf; omega
    rcases hf with h | h | h
    · have m := size_le h
      rw [z1] at m
      have hr : r ≤ f + 1 := h3.elim (fun a => by rw [a.1]; exact Nat.le_succ f) (fun a => by rw [a.1]; exact Nat.le_refl _)
      clear h3 e z1 z2
      unfold inf at h ⊢
      exact ⟨fun _ => by omega, fun _ => by omega⟩
    · subst h
      rw [show inf - 1 + 1 = inf from rfl, z1, z2] at h3
      rw [show inf - 1 + 1 = inf from rfl, z2] at h2
      rw [z1] at h1
      clear e z1 z2
      rcases h3 with ⟨a, b | ⟨_, b⟩⟩ | ⟨a, b | ⟨b, _⟩⟩
      · subst a; unfold inf; exact ⟨fun _ => by omega, fun _ => by omega⟩
      · exact absurd b (by decide)
      · subst a; exact ⟨fun _ => by omega, fun _ => Nat.le_refl _⟩
      · subst a; exact ⟨fun _ => by omega, fun _ => Nat.le_refl _⟩
    · have m := size_le h
      rw [z2] at m
      have hr : f ≤ r := h3.elim (fun a => by rw [a.1]; exact Nat.le_refl _) (fun a => by rw [a.1]; exact Nat.le_succ f)
      clear h3 e z1 z2
      exact ⟨fun _ => by omega, fun _ => Nat.le_trans h hr⟩
  rw [← key, e]
  by_cases o : inf ≤ r
  · rw [ite_eq_left o]; exact ⟨fun _ => o, fun _ => rfl⟩
  · rw [ite_eq_right o]; exact ⟨fun h => absurd (Nat.le_of_eq h.symm) o, fun h => absurd h o⟩

/-! ## Adding to three limbs, and adding all limbs -/

def add3 : Nat → Int → Int → Int → List Int → List Int
  | 0, a, b, c, x :: y :: z :: r => wrap (x + a) :: wrap (y + b) :: wrap (z + c) :: r
  | k + 1, a, b, c, x :: r => x :: add3 k a b c r
  | _, _, _, _, l => l

def addAll : List Int → List Int → List Int
  | x :: r, y :: s => wrap (x + y) :: addAll r s
  | _, _ => []

theorem below_mono {A B : Int} (h : A ≤ B) : ∀ (l : List Int), Below A l → Below B l
  | [], _ => trivial
  | [_], _ => trivial
  | _ :: y :: r, ⟨h1, h2, h3⟩ => ⟨by omega, by omega, below_mono h (y :: r) h3⟩

theorem below_cons {B x : Int} {l : List Int} (h1 : -B < x) (h2 : x < B) (h : Below B l) : Below B (x :: l) := by
  cases l with
  | nil => trivial
  | cons y r => exact ⟨h1, h2, h⟩

theorem below_tail {B x : Int} {l : List Int} (h : Below B (x :: l)) : Below B l := by
  cases l with
  | nil => trivial
  | cons y r => exact h.2.2

theorem below_head {B x : Int} {l : List Int} (h : Below B (x :: l)) (hl : l ≠ []) : -B < x ∧ x < B := by
  cases l with
  | nil => exact absurd rfl hl
  | cons y r => exact ⟨h.1, h.2.1⟩

theorem add3_ok (B a b c : Int) (hB : B ≤ 2^62 + 2^33) (a1 : -2^32 < a) (a2 : a < 2^32) (b1 : -2^32 < b)
    (b2 : b < 2^32) (c1 : -2^32 < c) (c2 : c < 2^32) : ∀ (k : Nat) (l : List Int), k + 4 ≤ l.length → Below B l →
      value (add3 k a b c l) = value l + pow32 k * (a + 2^32 * b + 2^64 * c) ∧
      (add3 k a b c l).length = l.length ∧ Below (B + 2^32) (add3 k a b c l)
  | 0, x :: y :: z :: t :: r, _, ⟨x1, x2, y1, y2, z1, z2, h⟩ => by
    have hx : wrap (x + a) = x + a := wrap_id (by omega) (by omega)
    have hy : wrap (y + b) = y + b := wrap_id (by omega) (by omega)
    have hz : wrap (z + c) = z + c := wrap_id (by omega) (by omega)
    simp only [add3, hx, hy, hz]
    refine ⟨?_, rfl, ⟨by omega, by omega, by omega, by omega, by omega, by omega, below_mono (by omega) _ h⟩⟩
    simp only [value, pow32]; omega
  | k + 1, x :: y :: r, h, hb => by
    obtain ⟨i1, i2, i3⟩ := add3_ok B a b c hB a1 a2 b1 b2 c1 c2 k (y :: r) (Nat.le_of_succ_le_succ h) (below_tail hb)
    obtain ⟨x1, x2⟩ := below_head hb (fun h => nomatch h)
    refine ⟨?_, congrArg (· + 1) i2, below_cons (by omega) (by omega) i3⟩
    show x + 2^32 * value (add3 k a b c (y :: r)) = x + 2^32 * value (y :: r) + 2^32 * pow32 k * _
    rw [i1, Int.mul_add, ← Int.add_assoc, ← Int.mul_assoc]
  | k + 1, [x], h, _ => absurd h (by simp only [List.length_cons, List.length_nil]; omega)
  | 0, [], h, _ => nomatch h
  | k + 1, [], h, _ => nomatch h
  | 0, [_], h, _ => absurd h (by simp only [List.length_cons, List.length_nil]; omega)
  | 0, [_, _], h, _ => absurd h (by simp only [List.length_cons, List.length_nil]; omega)
  | 0, [_, _, _], h, _ => absurd h (by simp only [List.length_cons, List.length_nil]; omega)

/-- The last sum is not covered: whether it fits follows from the value. -/
theorem addAll_ok (A B : Int) (hAB : A + B ≤ 2^63) : ∀ (l m : List Int), l.length = m.length → Below A l → Below B m →
    -2^63 ≤ last l + last m → last l + last m < 2^63 →
      value (addAll l m) = value l + value m ∧ (addAll l m).length = l.length ∧ Below (A + B) (addAll l m)
  | [], [], _, _, _, _, _ => ⟨rfl, rfl, trivial⟩
  | [x], [y], _, _, _, h1, h2 => by
    refine ⟨?_, rfl, trivial⟩
    simp only [last] at h1 h2
    simp only [addAll, value, wrap_id h1 h2]; omega
  | x :: x' :: r, y :: y' :: s, h, hl, hm, h1, h2 => by
    obtain ⟨i1, i2, i3⟩ := addAll_ok A B hAB (x' :: r) (y' :: s) (Nat.succ.inj h) hl.2.2 hm.2.2 h1 h2
    obtain ⟨x1, x2, _⟩ := hl
    obtain ⟨y1, y2, _⟩ := hm
    have hx : wrap (x + y) = x + y := wrap_id (by omega) (by omega)
    refine ⟨?_, congrArg (· + 1) i2, ?_⟩
    · show wrap (x + y) + 2^32 * value (addAll (x' :: r) (y' :: s)) =
        x + 2^32 * value (x' :: r) + (y + 2^32 * value (y' :: s))
      rw [i1, hx]; omega
    · show Below (A + B) (wrap (x + y) :: addAll (x' :: r) (y' :: s))
      rw [hx]; exact below_cons (by omega) (by omega) i3
  | [], _ :: _, h, _, _, _, _ => nomatch h
  | _ :: _, [], h, _, _, _, _ => nomatch h
  | [_], _ :: _ :: _, h, _, _, _, _ => nomatch Nat.succ.inj h
  | _ :: _ :: _, [_], h, _, _, _, _ => nomatch Nat.succ.inj h

/-! ## 68 limbs -/

/-- A value of at most 2^2200 leaves the last of 68 limbs far inside `i64`. -/
theorem last_small (l : List Int) (h : l.length = 68) (hb : Below (2^63) l) (v1 : -2^2200 ≤ value l)
    (v2 : value l ≤ 2^2200) : -2^61 < last l ∧ last l < 2^61 := by
  obtain ⟨h1, h2⟩ := value_last (2^63) (by decide) l 67 h hb
  have g : (2:Int)^63 * geo 67 ≤ 2^2177 := by decide +kernel
  have p : pow32 67 = 2^2144 := by decide +kernel
  rw [p] at h1 h2
  generalize (2:Int)^63 * geo 67 = q at *
  exact ⟨by omega, by omega⟩

theorem normalize_ok (l : List Int) (h : l.length = 68) (hb : Below (2^62 + 2^34) l) (v1 : -2^2200 ≤ value l)
    (v2 : value l ≤ 2^2200) : value (normalize l) = value l ∧ (normalize l).length = 68 ∧ Digits (normalize l) := by
  have ne : l ≠ [] := by intro e; subst e; cases h
  have hv : value (carryZ l 0) = value l := by rw [value_carryZ l 0 ne, Int.add_zero]
  have hl : (carryZ l 0).length = 68 := (length_carryZ l 0).trans h
  have hd := digits_carryZ l 0
  obtain ⟨s1, s2⟩ := last_small _ hl (below_mono (by decide) _ (below_of_digits _ hd)) (hv ▸ v1) (hv ▸ v2)
  have e : normalize l = carryZ l 0 := carry_eq l 0 hb (by decide) (by decide) (by omega) (by omega)
  rw [e]; exact ⟨hv, hl, hd⟩

theorem digits_value : ∀ (l : List Int) (n : Nat), l.length = n + 1 → Digits l →
    0 ≤ value l - pow32 n * last l ∧ value l - pow32 n * last l < pow32 n
  | [], _, h, _ => nomatch h
  | [x], n, h, _ => by
    have : n = 0 := (Nat.succ.inj h).symm
    subst this; simp only [value, last, pow32]; exact ⟨by omega, by omega⟩
  | x :: y :: r, 0, h, _ => nomatch h
  | x :: y :: r, n + 1, h, ⟨x1, x2, hd⟩ => by
    obtain ⟨i1, i2⟩ := digits_value (y :: r) n (Nat.succ.inj h) hd
    have e2 : pow32 (n + 1) * last (x :: y :: r) = 2^32 * (pow32 n * last (y :: r)) := by
      rw [pow32, last, Int.mul_assoc]
    rw [e2, pow32, show value (x :: y :: r) = x + 2^32 * value (y :: r) from rfl]
    exact ⟨by omega, by omega⟩

/-- In digits, the last limb has the sign of the whole. -/
theorem last_sign (l : List Int) (h : l.length = 68) (hd : Digits l) : last l < 0 ↔ value l < 0 := by
  obtain ⟨h1, h2⟩ := digits_value l 67 h hd
  have p : pow32 67 = 2^2144 := by decide +kernel
  rw [p] at h1 h2
  exact ⟨fun _ => by omega, fun _ => by omega⟩

/-! ## Reading bits from the limbs -/

def nat : List Nat → Nat
  | [] => 0
  | x :: r => x + 2^32 * nat r

def Small : List Nat → Prop
  | [] => True
  | [_] => True
  | x :: y :: r => x < 2^32 ∧ Small (y :: r)

/-- The highest bit that is set. -/
def topBit : List Nat → Option Nat
  | [] => none
  | x :: r => match topBit r with
    | some h => some (32 + h)
    | none => if x = 0 then none else some (Nat.log2 x)

def limb : List Nat → Nat → Nat
  | [], _ => 0
  | x :: _, 0 => x
  | _ :: r, k + 1 => limb r k

/-- `f64_extract_bits`: `n` bits from bit `lo` on. The three parts do not overlap, so `+` is `|`. -/
def extract (l : List Nat) (lo n : Nat) : Nat :=
  let d := l.drop (lo / 32)
  (limb d 0 + 2^32 * limb d 1 + 2^64 * limb d 2) / 2^(lo % 32) % 2^n

/-- `f64_any_below`, for the bit `32 * k + off`. -/
def anyBelow : List Nat → Nat → Nat → Bool
  | [], _, _ => false
  | x :: _, 0, off => x % 2^off != 0
  | x :: r, k + 1, off => x != 0 || anyBelow r k off

theorem topBit_spec : ∀ (l : List Nat), Small l → match topBit l with
    | none => nat l = 0
    | some h => 2^h ≤ nat l ∧ nat l < 2^(h + 1)
  | [], _ => rfl
  | x :: r, hs => by
    have hr : Small r := by cases r with
      | nil => trivial
      | cons y s => exact hs.2
    have ih := topBit_spec r hr
    rw [topBit]
    generalize topBit r = t at ih ⊢
    match t with
    | some h =>
      have hx : x < 2^32 := by cases r with
        | nil => exact absurd ih.1 (Nat.not_le.2 (Nat.two_pow_pos h))
        | cons y s => exact hs.1
      obtain ⟨i1, i2⟩ := ih
      show 2^(32 + h) ≤ x + 2^32 * nat r ∧ x + 2^32 * nat r < 2^(32 + h + 1)
      rw [Nat.add_assoc, Nat.pow_add, Nat.pow_add 2 32 (h + 1)]
      generalize 2^h = p at *
      generalize 2^(h + 1) = p' at *
      exact ⟨by omega, by omega⟩
    | none =>
      show match (if x = 0 then none else some (Nat.log2 x)) with
        | none => nat (x :: r) = 0
        | some h => 2^h ≤ nat (x :: r) ∧ nat (x :: r) < 2^(h + 1)
      have e : nat (x :: r) = x := by show x + 2^32 * nat r = x; rw [show nat r = 0 from ih]; omega
      rw [e]
      by_cases hx : x = 0
      · rw [ite_eq_left hx]; exact hx
      · rw [ite_eq_right hx]; exact ⟨Nat.log2_self_le hx, Nat.lt_log2_self⟩

theorem nat_drop : ∀ (k : Nat) (l : List Nat), k < l.length → Small l →
    nat (l.drop k) = nat l / 2^(32 * k) ∧ Small (l.drop k)
  | 0, l, _, h => by rw [Nat.mul_zero, Nat.pow_zero, Nat.div_one]; exact ⟨rfl, h⟩
  | k + 1, [], h, _ => nomatch h
  | k + 1, [_], h, _ => nomatch Nat.lt_of_succ_lt_succ h
  | k + 1, x :: y :: r, h, ⟨h1, h2⟩ => by
    obtain ⟨i1, i2⟩ := nat_drop k (y :: r) (Nat.lt_of_succ_lt_succ h) h2
    refine ⟨?_, i2⟩
    show nat ((y :: r).drop k) = (x + 2^32 * nat (y :: r)) / _
    rw [i1, Nat.mul_succ, Nat.add_comm (32 * k), Nat.pow_add, ← Nat.div_div_eq_div_mul,
      show (x + 2^32 * nat (y :: r)) / 2^32 = nat (y :: r) by omega]

theorem nat_window (d : List Nat) : ∃ t, nat d = limb d 0 + 2^32 * limb d 1 + 2^64 * limb d 2 + 2^96 * t := by
  match d with
  | [] => exact ⟨0, rfl⟩
  | [x] => exact ⟨0, by simp only [nat, limb]⟩
  | [x, y] => exact ⟨0, by simp only [nat, limb]; omega⟩
  | x :: y :: z :: r => exact ⟨nat r, by simp only [nat, limb]; omega⟩

theorem extract_eq (l : List Nat) (lo n : Nat) (h : lo / 32 < l.length) (hs : Small l) (hn : n ≤ 53) :
    extract l lo n = nat l / 2^lo % 2^n := by
  obtain ⟨h1, _⟩ := nat_drop (lo / 32) l h hs
  obtain ⟨t, ht⟩ := nat_window (l.drop (lo / 32))
  show (_ : Nat) / _ % _ = _
  generalize limb (l.drop (lo / 32)) 0 + 2^32 * limb (l.drop (lo / 32)) 1 + 2^64 * limb (l.drop (lo / 32)) 2 = w at *
  have hlo : 2^lo = 2^(32 * (lo / 32)) * 2^(lo % 32) := by
    rw [← Nat.pow_add, Nat.div_add_mod]
  have hp : 2^96 = 2^(lo % 32) * (2^n * 2^(96 - lo % 32 - n)) := by
    rw [← Nat.pow_add, ← Nat.pow_add]; congr 1 <;> omega
  rw [hlo, ← Nat.div_div_eq_div_mul, ← h1, ht, hp, Nat.mul_assoc,
    Nat.add_mul_div_left _ _ (Nat.two_pow_pos _), Nat.mul_assoc, Nat.add_mul_mod_self_left]

theorem add_mul_mod (x v b : Nat) (hx : x < 2^32) (hb : 0 < b) :
    (x + 2^32 * v) % (2^32 * b) = x + 2^32 * (v % b) := by
  have h1 := Nat.div_add_mod v b
  have h2 : v % b + 1 ≤ b := Nat.mod_lt v hb
  have h3 : 2^32 * (v % b + 1) ≤ 2^32 * b := Nat.mul_le_mul_left _ h2
  have e : x + 2^32 * v = x + 2^32 * (v % b) + 2^32 * b * (v / b) := by
    rw [Nat.mul_assoc]; omega
  rw [e, Nat.add_mul_mod_self_left]
  exact Nat.mod_eq_of_lt (by omega)

theorem same {a b : Nat} (h : a = b) : (a == b) = true := decide_eq_true h
theorem not_same {a b : Nat} (h : a ≠ b) : (a == b) = false := decide_eq_false h

theorem differ {a b : Nat} (h : a ≠ b) : (a != b) = true := by
  rw [bne, show (a == b) = false from decide_eq_false h]; rfl

theorem differ_iff {a b : Nat} : (a != b) = true ↔ a ≠ b :=
  ⟨fun h e => by
    rw [e, bne, show (b == b) = true from decide_eq_true rfl] at h; exact absurd h (by decide), differ⟩

theorem anyBelow_eq (off : Nat) (ho : off < 32) : ∀ (k : Nat) (l : List Nat), k < l.length → Small l →
    (anyBelow l k off = true ↔ nat l % 2^(32 * k + off) ≠ 0)
  | _, [], h, _ => nomatch h
  | 0, x :: r, _, _ => by
    have hp : 2^32 = 2^off * 2^(32 - off) := by rw [← Nat.pow_add]; congr 1 <;> omega
    show (x % 2^off != 0) = true ↔ (x + 2^32 * nat r) % 2^(32 * 0 + off) ≠ 0
    rw [Nat.mul_zero, Nat.zero_add, hp, Nat.mul_assoc, Nat.add_mul_mod_self_left]
    exact differ_iff
  | k + 1, [_], h, _ => nomatch Nat.lt_of_succ_lt_succ h
  | k + 1, x :: y :: r, h, ⟨h1, h2⟩ => by
    have ih := anyBelow_eq off ho k (y :: r) (Nat.lt_of_succ_lt_succ h) h2
    have e : nat (x :: y :: r) % 2^(32 * (k + 1) + off) = x + 2^32 * (nat (y :: r) % 2^(32 * k + off)) := by
      rw [show 32 * (k + 1) + off = 32 + (32 * k + off) by omega, Nat.pow_add]
      exact add_mul_mod x _ _ h1 (Nat.two_pow_pos _)
    rw [e]
    show (x != 0 || anyBelow (y :: r) k off) = true ↔ _
    generalize nat (y :: r) % 2^(32 * k + off) = z at *
    match hx : Nat.decEq x 0 with
    | .isTrue h0 =>
      subst h0
      rw [show ((0:Nat) != 0) = false from rfl, Bool.false_or, ih]
      clear ih e
      exact ⟨fun _ => by omega, fun _ => by omega⟩
    | .isFalse h0 =>
      rw [differ h0, Bool.true_or]
      clear ih e
      exact ⟨fun _ => by omega, fun _ => rfl⟩

/-- The bits of the result without its sign, as `finalize` computes them from the limbs. -/
def magnitude (l : List Nat) (h : Nat) : Nat :=
  if h ≤ 52 then extract l 0 53 else
    let lo := h - 52
    let mant := extract l lo 53
    let up := extract l (lo - 1) 1 = 1 ∧ (anyBelow l ((lo - 1) / 32) ((lo - 1) % 32) = true ∨ mant % 2 = 1)
    let mant := if up then mant + 1 else mant
    let e := if mant = 2^53 then lo + 2 else lo + 1
    let mant := if mant = 2^53 then mant / 2 else mant
    if 2047 ≤ e then inf else e * 2^52 + mant % 2^52

theorem magnitude_eq (l : List Nat) (hl : l.length = 68) (hs : Small l) (hv : nat l ≤ 2^2200) (h : Nat)
    (h1 : 2^h ≤ nat l) (h2 : nat l < 2^(h + 1)) : magnitude l h = round (nat l) := by
  have hn : nat l ≠ 0 := Nat.ne_of_gt (Nat.lt_of_lt_of_le (Nat.two_pow_pos h) h1)
  have hh : Nat.log2 (nat l) = h := (Nat.log2_eq_iff hn).2 ⟨h1, h2⟩
  rw [magnitude, round]
  by_cases c : h ≤ 52
  · have : nat l < 2^53 := Nat.lt_of_lt_of_le h2 (Nat.pow_le_pow_right (by decide) (by omega))
    rw [ite_eq_left c, ite_eq_left this, extract_eq l 0 53 (by rw [hl]; decide) hs (by decide), Nat.pow_zero, Nat.div_one,
      Nat.mod_eq_of_lt this]
  · have big : ¬ nat l < 2^53 :=
      Nat.not_lt.2 (Nat.le_trans (Nat.pow_le_pow_right (by decide) (by omega)) h1)
    have hh' : h ≤ 2200 := Nat.le_of_not_lt fun g => absurd
      (Nat.le_trans (Nat.pow_le_pow_right (by decide : 0 < 2) g) (Nat.le_trans h1 hv)) (by decide +kernel)
    have mant : nat l / 2^(h - 52) % 2^53 = nat l / 2^(h - 52) := by
      apply Nat.mod_eq_of_lt
      rw [Nat.div_lt_iff_lt_mul (Nat.two_pow_pos _), ← Nat.pow_add, show 53 + (h - 52) = h + 1 by omega]
      exact h2
    have low : (anyBelow l ((h - 52 - 1) / 32) ((h - 52 - 1) % 32) = true) = (nat l % 2^(h - 52 - 1) ≠ 0) := by
      have := anyBelow_eq ((h - 52 - 1) % 32) (Nat.mod_lt _ (by decide)) ((h - 52 - 1) / 32) l (by omega) hs
      rw [Nat.div_add_mod] at this
      exact propext this
    rw [ite_eq_right c, ite_eq_right big, hh]
    simp only [extract_eq l (h - 52) 53 (by omega) hs (by decide),
      extract_eq l (h - 52 - 1) 1 (by omega) hs (by decide), mant, low, Nat.pow_one]

/-! ## The accumulator

A float is given by its 64 bits, as a number below 2^64. -/

def expo (b : Nat) : Nat := b / 2^52 % 2048
def frac (b : Nat) : Nat := b % 2^52
def negative (b : Nat) : Bool := b / 2^63 != 0
def isNaN (b : Nat) : Bool := expo b == 2047 && frac b != 0
def isPosInf (b : Nat) : Bool := expo b == 2047 && frac b == 0 && !negative b
def isNegInf (b : Nat) : Bool := expo b == 2047 && frac b == 0 && negative b

/-- The value of a finite float, in units of 2^-1074. 0 for infinities and NaN. -/
def toInt (b : Nat) : Int :=
  if expo b = 2047 then 0 else if negative b then -(size (b % 2^63) : Int) else size (b % 2^63)

structure Acc where
  limbs : List Int
  pending : Nat
  posInf : Nat
  negInf : Nat
  nan : Bool

def empty : Acc := ⟨List.replicate 68 0, 0, 0, 0, false⟩

/-- `saturating_add` of `u32`. -/
def sat (a b : Nat) : Nat := min (a + b) (2^32 - 1)

def add (a : Acc) (b : Nat) : Acc :=
  if expo b = 2047 then
    if frac b ≠ 0 then { a with nan := true }
    else if negative b then { a with negInf := sat a.negInf 1 }
    else { a with posInf := sat a.posInf 1 }
  else
    let mant := if expo b = 0 then frac b else frac b + 2^52
    let pos := if expo b = 0 then 0 else expo b - 1
    if mant = 0 then a else
      let w := mant * 2^(pos % 32)
      let sign : Int := if negative b then -1 else 1
      let limbs := add3 (pos / 32) (sign * (w % 2^32 : Nat)) (sign * (w / 2^32 % 2^32 : Nat))
        (sign * (w / 2^64 : Nat)) a.limbs
      if a.pending + 1 ≥ 2^30 then { a with limbs := normalize limbs, pending := 0 }
      else { a with limbs := limbs, pending := a.pending + 1 }

def merge (a b : Acc) : Acc :=
  let sums := if a.pending + b.pending + 1 ≥ 2^30 then (addAll (normalize a.limbs) (normalize b.limbs), 1)
    else (addAll a.limbs b.limbs, a.pending + b.pending + 1)
  ⟨sums.1, sums.2, sat a.posInf b.posInf, sat a.negInf b.negInf, a.nan || b.nan⟩

/-- `f64::NAN`. -/
def nanBits : Nat := inf + 2^51

def finalize (a : Acc) : Nat :=
  if a.nan then nanBits
  else if 0 < a.posInf ∧ 0 < a.negInf then nanBits
  else if 0 < a.posInf then inf
  else if 0 < a.negInf then 2^63 + inf
  else
    let l := normalize a.limbs
    let neg := last l < 0
    let l := if neg then normalize (l.map fun x => wrap (-x)) else l
    let d := l.map Int.toNat
    match topBit d with
    | none => 0
    | some h => (if neg then 2^63 else 0) + magnitude d h

/-- Everything that can be done with accumulators: `Run a xs` says that `a` can be the result of
adding the values `xs` one by one, in blocks, or in any tree of merges. -/
inductive Run : Acc → List Nat → Prop
  | empty : Run empty []
  | add {a xs} (b : Nat) : b < 2^64 → Run a xs → Run (add a b) (xs ++ [b])
  | merge {a b xs ys} : Run a xs → Run b ys → Run (merge a b) (xs ++ ys)

/-! ## What it computes -/

/-- The exact sum of the finite values, in units of 2^-1074. -/
def total : List Nat → Int
  | [] => 0
  | b :: r => toInt b + total r

/-- The promise of `sum_exact`. -/
def spec (xs : List Nat) : Nat :=
  if xs.any isNaN then nanBits
  else if xs.any isPosInf ∧ xs.any isNegInf then nanBits
  else if xs.any isPosInf then inf
  else if xs.any isNegInf then 2^63 + inf
  else if total xs = 0 then 0
  else (if total xs < 0 then 2^63 else 0) + round (total xs).natAbs

theorem size_inf : size inf = 2^2098 := by decide +kernel

theorem expo_lt (b : Nat) (h : ¬ expo b = 2047) : b % 2^63 < inf := by
  unfold expo at h; unfold inf; omega

theorem toInt_small (b : Nat) : -2^2098 < toInt b ∧ toInt b < 2^2098 := by
  rw [toInt]
  by_cases h : expo b = 2047
  · rw [ite_eq_left h]; decide +kernel
  · have := size_lt (expo_lt b h)
    rw [size_inf] at this
    rw [ite_eq_right h]
    cases negative b with
    | true => rw [ite_eq_left rfl]; exact ⟨by omega, by omega⟩
    | false => rw [ite_eq_right (by decide)]; exact ⟨by omega, by omega⟩

theorem total_append : ∀ (xs ys : List Nat), total (xs ++ ys) = total xs + total ys
  | [], ys => by rw [List.nil_append, total, Int.zero_add]
  | x :: xs, ys => by rw [List.cons_append, total, total, total_append xs ys, Int.add_assoc]

theorem total_bound : ∀ (xs : List Nat), -(2^2098 * (xs.length : Int)) ≤ total xs ∧ total xs ≤ 2^2098 * (xs.length : Int)
  | [] => by decide +kernel
  | x :: xs => by
    obtain ⟨h1, h2⟩ := total_bound xs
    obtain ⟨h3, h4⟩ := toInt_small x
    rw [total, List.length_cons, Int.natCast_add, Int.natCast_one]
    exact ⟨by omega, by omega⟩

theorem total_small (xs : List Nat) (h : xs.length ≤ 2^100) : -2^2200 ≤ total xs ∧ total xs ≤ 2^2200 := by
  obtain ⟨h1, h2⟩ := total_bound xs
  exact ⟨by omega, by omega⟩

/-- What is true after every step. -/
structure Inv (a : Acc) (xs : List Nat) : Prop where
  length : a.limbs.length = 68
  value : value a.limbs = total xs
  pending : a.pending < 2^30
  below : Below ((a.pending + 1) * 2^32) a.limbs
  nan : a.nan = xs.any isNaN
  posInf : decide (0 < a.posInf) = xs.any isPosInf
  negInf : decide (0 < a.negInf) = xs.any isNegInf

theorem sat_pos (a b : Nat) : decide (0 < sat a b) = (decide (0 < a) || decide (0 < b)) := by
  have : 0 < sat a b ↔ (0 < a ∨ 0 < b) := by
    rw [sat, Nat.lt_min]
    constructor
    · intro ⟨h, _⟩; omega
    · intro h; exact ⟨by omega, by decide⟩
  rw [← Bool.decide_or]
  exact decide_eq_decide.2 this

theorem pow32_eq : ∀ k, pow32 k = ((2^(32 * k) : Nat) : Int)
  | 0 => rfl
  | k + 1 => by
    rw [pow32, pow32_eq k, Nat.mul_succ, Nat.pow_add, Int.natCast_mul, Int.mul_comm]; rfl

/-- The three digits at their place are the size of the float. -/
theorem digits_size (b : Nat) (he : ¬ expo b = 2047) :
    let mant := if expo b = 0 then frac b else frac b + 2^52
    let pos := if expo b = 0 then 0 else expo b - 1
    mant < 2^53 ∧ pos ≤ 2045 ∧ size (b % 2^63) = 2^(32 * (pos / 32)) * (mant * 2^(pos % 32)) := by
  intro mant pos
  have e1 : b % 2^63 / 2^52 = expo b := by unfold expo; omega
  have e2 : b % 2^63 % 2^52 = frac b := by unfold frac; omega
  have hs : size (b % 2^63) = mant * 2^pos := by
    rw [size, e1, e2]
    by_cases h : expo b = 0
    · simp only [mant, pos, ite_eq_left h, Nat.pow_zero, Nat.mul_one]
    · simp only [mant, pos, ite_eq_right h]
  have hf : frac b < 2^52 := Nat.mod_lt _ (by decide)
  have hx : expo b < 2048 := Nat.mod_lt _ (by decide)
  refine ⟨?_, ?_, ?_⟩
  · by_cases h : expo b = 0
    · simp only [mant, ite_eq_left h]; omega
    · simp only [mant, ite_eq_right h]; omega
  · by_cases h : expo b = 0
    · simp only [pos, ite_eq_left h]; omega
    · simp only [pos, ite_eq_right h]; omega
  · rw [hs, Nat.mul_left_comm, ← Nat.pow_add, Nat.div_add_mod]

theorem any_snoc (p : Nat → Bool) (xs : List Nat) (b : Nat) : (xs ++ [b]).any p = (xs.any p || p b) := by
  rw [List.any_append, List.any_cons, List.any_nil, Bool.or_false]

theorem inv_empty : Inv empty [] := by
  refine ⟨rfl, by decide +kernel, by decide, ?_, rfl, rfl, rfl⟩
  have : ∀ n, Below 1 (List.replicate n 0) := by
    intro n
    induction n with
    | zero => trivial
    | succ n ih => exact below_cons (by decide) (by decide) ih
  exact below_mono (by decide) _ (this 68)

theorem below_digits_one (l : List Int) (h : Digits l) : Below ((((0:Nat):Int) + 1) * 2^32) l :=
  below_of_digits l h

theorem inv_add {a : Acc} {xs : List Nat} (b : Nat) (hi : Inv a xs)
    (hn : (xs ++ [b]).length ≤ 2^100) : Inv (add a b) (xs ++ [b]) := by
  obtain ⟨h1, h2, h3, h4, h5, h6, h7⟩ := hi
  have ht : total (xs ++ [b]) = total xs + toInt b := by rw [total_append, total, total, Int.add_zero]
  obtain ⟨t1, t2⟩ := total_small _ hn
  rw [add]
  by_cases he : expo b = 2047
  · have tz : toInt b = 0 := by rw [toInt, ite_eq_left he]
    have hv : value a.limbs = total (xs ++ [b]) := by rw [ht, tz, Int.add_zero, h2]
    have ee : (expo b == 2047) = true := same he
    rw [ite_eq_left he]
    by_cases hf : frac b = 0
    · have ff : (frac b != 0) = false := by rw [hf]; rfl
      have fe : (frac b == 0) = true := same hf
      rw [ite_eq_right (fun h => h hf)]
      cases hs : negative b with
      | true =>
        rw [ite_eq_left rfl]
        refine ⟨h1, hv, h3, h4, ?_, ?_, ?_⟩
        · rw [any_snoc, isNaN, ff, Bool.and_false, Bool.or_false]; exact h5
        · rw [any_snoc, isPosInf, hs, Bool.not_true, Bool.and_false, Bool.or_false]; exact h6
        · rw [any_snoc, isNegInf, hs, ee, fe, ← h7]; exact sat_pos _ _
      | false =>
        rw [ite_eq_right (by decide)]
        refine ⟨h1, hv, h3, h4, ?_, ?_, ?_⟩
        · rw [any_snoc, isNaN, ff, Bool.and_false, Bool.or_false]; exact h5
        · rw [any_snoc, isPosInf, hs, ee, fe, ← h6]; exact sat_pos _ _
        · rw [any_snoc, isNegInf, hs, Bool.and_false, Bool.or_false]; exact h7
    · have ff : (frac b != 0) = true := differ hf
      have fe : (frac b == 0) = false := not_same hf
      rw [ite_eq_left hf]
      refine ⟨h1, hv, h3, h4, ?_, ?_, ?_⟩
      · rw [any_snoc, isNaN, ff, ee]; exact (Bool.or_true _).symm
      · rw [any_snoc, isPosInf, fe, Bool.and_false, Bool.false_and, Bool.or_false]; exact h6
      · rw [any_snoc, isNegInf, fe, Bool.and_false, Bool.false_and, Bool.or_false]; exact h7
  · have ee : (expo b == 2047) = false := not_same he
    have n5 : a.nan = (xs ++ [b]).any isNaN := by
      rw [any_snoc, isNaN, ee, Bool.false_and, Bool.or_false]; exact h5
    have n6 : decide (0 < a.posInf) = (xs ++ [b]).any isPosInf := by
      rw [any_snoc, isPosInf, ee, Bool.false_and, Bool.false_and, Bool.or_false]; exact h6
    have n7 : decide (0 < a.negInf) = (xs ++ [b]).any isNegInf := by
      rw [any_snoc, isNegInf, ee, Bool.false_and, Bool.false_and, Bool.or_false]; exact h7
    rw [ite_eq_right he]
    obtain ⟨m1, m2, m3⟩ := digits_size b he
    simp only
    generalize (if expo b = 0 then frac b else frac b + 2^52) = mant at *
    generalize (if expo b = 0 then 0 else expo b - 1) = pos at *
    by_cases hm : mant = 0
    · rw [ite_eq_left hm]
      have : toInt b = 0 := by
        rw [toInt, ite_eq_right he, m3, hm, Nat.zero_mul, Nat.mul_zero]
        cases negative b <;> rfl
      exact ⟨h1, by rw [ht, this, Int.add_zero, h2], h3, h4, n5, n6, n7⟩
    · rw [ite_eq_right hm]
      have hw : mant * 2^(pos % 32) < 2^84 := by
        have h31 : 2^(pos % 32) ≤ 2^31 := Nat.pow_le_pow_right (by decide) (by omega)
        have := Nat.mul_lt_mul_of_lt_of_le m1 h31 (Nat.two_pow_pos _)
        exact Nat.lt_of_lt_of_le this (by decide)
      generalize mant * 2^(pos % 32) = w at *
      have hB : ((a.pending : Int) + 1) * 2^32 ≤ 2^62 + 2^33 := by omega
      -- The sign, once for the three digits and once for the whole.
      have key : ∃ s : Int, (s = 1 ∨ s = -1) ∧ (if negative b then (-1 : Int) else 1) = s ∧
          toInt b = pow32 (pos / 32) * (s * (w % 2^32 : Nat) + 2^32 * (s * (w / 2^32 % 2^32 : Nat)) + 2^64 * (s * (w / 2^64 : Nat))) := by
        have wide : ((w % 2^32 : Nat) : Int) + 2^32 * ((w / 2^32 % 2^32 : Nat) : Int) + 2^64 * ((w / 2^64 : Nat) : Int) = w := by
          omega
        rw [toInt, ite_eq_right he, m3, pow32_eq, Int.natCast_mul]
        generalize ((2^(32 * (pos / 32)) : Nat) : Int) = p
        cases negative b with
        | true =>
          refine ⟨-1, .inr rfl, rfl, ?_⟩
          rw [ite_eq_left rfl, ← wide, ← Int.mul_neg]; congr 1; omega
        | false =>
          refine ⟨1, .inl rfl, rfl, ?_⟩
          rw [ite_eq_right (by decide), ← wide]; simp only [Int.one_mul]
      obtain ⟨s, s1, s2, s3⟩ := key
      rw [s2]
      have d0 : w % 2^32 < 2^32 := Nat.mod_lt _ (by decide)
      have d1 : w / 2^32 % 2^32 < 2^32 := Nat.mod_lt _ (by decide)
      have d2 : w / 2^64 < 2^32 := by omega
      have small : ∀ d : Nat, d < 2^32 → -2^32 < s * (d : Int) ∧ s * (d : Int) < 2^32 := by
        intro d hd
        rcases s1 with h | h <;> subst h
        · exact ⟨by omega, by omega⟩
        · exact ⟨by omega, by omega⟩
      obtain ⟨r1, r2, r3⟩ := add3_ok _ _ _ _ hB (small _ d0).1 (small _ d0).2 (small _ d1).1 (small _ d1).2
        (small _ d2).1 (small _ d2).2 (pos / 32) a.limbs (by rw [h1]; omega) h4
      rw [← s3, h2, ← ht] at r1
      rw [h1] at r2
      generalize add3 (pos / 32) _ _ _ a.limbs = l at *
      by_cases hp : a.pending + 1 ≥ 2^30
      · rw [ite_eq_left hp]
        obtain ⟨q1, q2, q3⟩ := normalize_ok l r2 (below_mono (by omega) _ r3) (r1 ▸ t1) (r1 ▸ t2)
        exact ⟨q2, q1.trans r1, (by decide : 0 < 2^30), below_digits_one _ q3, n5, n6, n7⟩
      · rw [ite_eq_right hp]
        refine ⟨r2, r1, Nat.lt_of_not_le hp, below_mono ?_ _ r3, n5, n6, n7⟩
        show _ ≤ (((a.pending + 1 : Nat) : Int) + 1) * 2^32
        omega

theorem last_addAll (l m : List Int) (hl : l.length = 68) (hm : m.length = 68) (A B : Int) (hA : A ≤ 2^62 + 2^32)
    (hB : B ≤ 2^62 + 2^32) (bl : Below A l) (bm : Below B m) (v1 : -2^2200 ≤ value l) (v2 : value l ≤ 2^2200)
    (v3 : -2^2200 ≤ value m) (v4 : value m ≤ 2^2200) : -2^63 ≤ last l + last m ∧ last l + last m < 2^63 := by
  obtain ⟨h1, h2⟩ := last_small l hl (below_mono (by omega) _ bl) v1 v2
  obtain ⟨h3, h4⟩ := last_small m hm (below_mono (by omega) _ bm) v3 v4
  exact ⟨by omega, by omega⟩

theorem inv_merge {a b : Acc} {xs ys : List Nat} (hx : Inv a xs) (hy : Inv b ys)
    (hn : (xs ++ ys).length ≤ 2^100) : Inv (merge a b) (xs ++ ys) := by
  rw [List.length_append] at hn
  obtain ⟨a1, a2, a3, a4, a5, a6, a7⟩ := hx
  obtain ⟨b1, b2, b3, b4, b5, b6, b7⟩ := hy
  obtain ⟨t1, t2⟩ := total_small xs (by omega)
  obtain ⟨t3, t4⟩ := total_small ys (by omega)
  have e5 : (a.nan || b.nan) = (xs ++ ys).any isNaN := by rw [List.any_append, a5, b5]
  have e6 : decide (0 < sat a.posInf b.posInf) = (xs ++ ys).any isPosInf := by
    rw [List.any_append, sat_pos, a6, b6]
  have e7 : decide (0 < sat a.negInf b.negInf) = (xs ++ ys).any isNegInf := by
    rw [List.any_append, sat_pos, a7, b7]
  rw [← a2] at t1 t2
  rw [← b2] at t3 t4
  rw [merge]
  by_cases hp : a.pending + b.pending + 1 ≥ 2^30
  · simp only [ite_eq_left hp]
    obtain ⟨p1, p2, p3⟩ := normalize_ok _ a1 (below_mono (by omega) _ a4) t1 t2
    obtain ⟨q1, q2, q3⟩ := normalize_ok _ b1 (below_mono (by omega) _ b4) t3 t4
    have p4 := below_of_digits _ p3
    have q4 := below_of_digits _ q3
    obtain ⟨s1, s2⟩ := last_addAll _ _ p2 q2 _ _ (by decide) (by decide) p4 q4 (p1 ▸ t1) (p1 ▸ t2) (q1 ▸ t3) (q1 ▸ t4)
    obtain ⟨r1, r2, r3⟩ := addAll_ok _ _ (by decide) _ _ (p2.trans q2.symm) p4 q4 s1 s2
    refine ⟨r2.trans p2, by rw [r1, p1, q1, a2, b2, total_append], (by decide : 1 < 2^30), ?_, e5, e6, e7⟩
    exact below_mono (by decide : (2^32 + 2^32 : Int) ≤ (((1 : Nat) : Int) + 1) * 2^32) _ r3
  · simp only [ite_eq_right hp]
    obtain ⟨s1, s2⟩ := last_addAll _ _ a1 b1 _ _ (by omega) (by omega) a4 b4 t1 t2 t3 t4
    obtain ⟨r1, r2, r3⟩ := addAll_ok _ _ (by omega) _ _ (a1.trans b1.symm) a4 b4 s1 s2
    refine ⟨r2.trans a1, by rw [r1, a2, b2, total_append], Nat.lt_of_not_le hp, below_mono ?_ _ r3, e5, e6, e7⟩
    show _ ≤ (((a.pending + b.pending + 1 : Nat) : Int) + 1) * 2^32
    omega

theorem run_inv {a : Acc} {xs : List Nat} (h : Run a xs) (hn : xs.length ≤ 2^100) : Inv a xs := by
  induction h with
  | empty => exact inv_empty
  | add b _ _ ih =>
    exact inv_add b (ih (Nat.le_trans (by rw [List.length_append]; exact Nat.le_add_right _ _) hn)) hn
  | merge _ _ ih1 ih2 =>
    exact inv_merge (ih1 (Nat.le_trans (by rw [List.length_append]; exact Nat.le_add_right _ _) hn))
      (ih2 (Nat.le_trans (by rw [List.length_append]; exact Nat.le_add_left _ _) hn)) hn

/-- Digits with a last limb that is not negative, read as natural numbers. -/
theorem toNat_ok : ∀ (l : List Int), Digits l → 0 ≤ last l →
    ((nat (l.map Int.toNat) : Nat) : Int) = value l ∧ Small (l.map Int.toNat)
  | [], _, _ => ⟨rfl, trivial⟩
  | [x], _, h => by
    simp only [last] at h
    refine ⟨?_, trivial⟩
    simp only [List.map, nat, value]; omega
  | x :: y :: r, ⟨h1, h2, h3⟩, h => by
    obtain ⟨i1, i2⟩ := toNat_ok (y :: r) h3 h
    refine ⟨?_, ⟨by omega, i2⟩⟩
    show ((x.toNat + 2^32 * nat ((y :: r).map Int.toNat) : Nat) : Int) = x + 2^32 * value (y :: r)
    rw [← i1]; omega

theorem negate_ok : ∀ (l : List Int), Digits l → -2^61 < last l → last l < 2^61 →
    value (l.map fun x => wrap (-x)) = -value l ∧ Below (2^62) (l.map fun x => wrap (-x))
  | [], _, _, _ => ⟨rfl, trivial⟩
  | [x], _, h1, h2 => by
    simp only [last] at h1 h2
    refine ⟨?_, trivial⟩
    simp only [List.map, value, wrap_id (x := -x) (by omega) (by omega)]; omega
  | x :: y :: r, ⟨x1, x2, h3⟩, h1, h2 => by
    obtain ⟨i1, i2⟩ := negate_ok (y :: r) h3 h1 h2
    have hx : wrap (-x) = -x := wrap_id (by omega) (by omega)
    refine ⟨?_, ?_⟩
    · show wrap (-x) + 2^32 * value ((y :: r).map fun x => wrap (-x)) = -(x + 2^32 * value (y :: r))
      rw [i1, hx]; omega
    · show Below (2^62) (wrap (-x) :: (y :: r).map fun x => wrap (-x))
      rw [hx]; exact below_cons (by omega) (by omega) i2

/-- The part after the sign is known. -/
theorem read_ok (l : List Int) (hl : l.length = 68) (hd : Digits l) (v1 : 0 ≤ value l) (v2 : value l ≤ 2^2200) (s : Nat) :
    (match topBit (l.map Int.toNat) with | none => 0 | some h => s + magnitude (l.map Int.toNat) h) =
      if value l = 0 then 0 else s + round (value l).natAbs := by
  have h0 : 0 ≤ last l := Int.not_lt.1 (fun h => absurd ((last_sign l hl hd).1 h) (Int.not_lt.2 v1))
  obtain ⟨h1, h2⟩ := toNat_ok l hd h0
  have h3 : (value l).natAbs = nat (l.map Int.toNat) := by omega
  have h4 : (l.map Int.toNat).length = 68 := by rw [List.length_map]; exact hl
  have ht := topBit_spec _ h2
  rw [h3]
  rw [← h1] at v2 ⊢
  generalize l.map Int.toNat = d at *
  generalize topBit d = t at ht ⊢
  match t with
  | none =>
    have ht : nat d = 0 := ht
    rw [ht]; rfl
  | some h =>
    obtain ⟨t1, t2⟩ := ht
    have : 0 < nat d := Nat.lt_of_lt_of_le (Nat.two_pow_pos h) t1
    rw [ite_eq_right (by omega), ← magnitude_eq d h4 h2 (by omega) h t1 t2]

/-- **The theorem.** However the values were added, `finalize` gives what `spec` says. -/
theorem finalize_eq_spec {a : Acc} {xs : List Nat} (h : Run a xs) (hn : xs.length ≤ 2^100) :
    finalize a = spec xs := by
  obtain ⟨h1, h2, h3, h4, h5, h6, h7⟩ := run_inv h hn
  obtain ⟨t1, t2⟩ := total_small xs hn
  rw [finalize, spec, ← h5, ← h6, ← h7]
  simp only [decide_eq_true_eq]
  congr 1; congr 1; congr 1; congr 1
  obtain ⟨n1, n2, n3⟩ := normalize_ok _ h1 (below_mono (by omega) _ h4) (h2 ▸ t1) (h2 ▸ t2)
  rw [h2] at n1
  have hs := last_sign _ n2 n3
  rw [n1] at hs
  generalize normalize a.limbs = l at *
  by_cases c : last l < 0
  · have c' := hs.1 c
    clear hs
    obtain ⟨s1, s2⟩ := last_small l n2 (below_mono (by decide) _ (below_of_digits _ n3)) (n1 ▸ t1) (n1 ▸ t2)
    obtain ⟨g1, g2⟩ := negate_ok l n3 s1 s2
    rw [n1] at g1
    obtain ⟨m1, m2, m3⟩ := normalize_ok _ (by rw [List.length_map]; exact n2) (below_mono (by decide) _ g2)
      (by rw [g1]; omega) (by rw [g1]; omega)
    rw [g1] at m1
    have := read_ok _ m2 m3 (by rw [m1]; omega) (by rw [m1]; omega) (2^63)
    simp only [ite_eq_left c]
    rw [this, m1, ite_eq_right (by omega), ite_eq_right (by omega), ite_eq_left c', Int.natAbs_neg]
  · have c' : ¬ total xs < 0 := fun x => c (hs.2 x)
    clear hs
    have := read_ok _ n2 n3 (by rw [n1]; omega) (by rw [n1]; omega) 0
    simp only [ite_eq_right c]
    rw [this, n1, ite_eq_right c']

/-! ## What `spec` means -/

theorem total_perm {xs ys : List Nat} (h : xs.Perm ys) : total xs = total ys := by
  induction h with
  | nil => rfl
  | cons x _ ih => rw [total, total, ih]
  | swap x y l => simp only [total]; omega
  | trans _ _ ih1 ih2 => exact ih1.trans ih2

theorem any_perm (p : Nat → Bool) {xs ys : List Nat} (h : xs.Perm ys) : xs.any p = ys.any p := by
  induction h with
  | nil => rfl
  | cons x _ ih => rw [List.any_cons, List.any_cons, ih]
  | swap x y l => simp only [List.any_cons]; cases p x <;> cases p y <;> rfl
  | trans _ _ ih1 ih2 => exact ih1.trans ih2

/-- The order of the values, the blocks and the tree of merges do not matter. -/
theorem order_independent {a b : Acc} {xs ys : List Nat} (ha : Run a xs) (hb : Run b ys) (h : xs.Perm ys)
    (hn : xs.length ≤ 2^100) : finalize a = finalize b := by
  rw [finalize_eq_spec ha hn, finalize_eq_spec hb (h.length_eq ▸ hn), spec, spec, total_perm h, any_perm _ h,
    any_perm _ h, any_perm _ h]

theorem toInt_pos (r : Nat) (h : r < inf) : toInt r = size r := by
  have h1 : ¬ expo r = 2047 := by unfold inf at h; unfold expo; omega
  have h2 : negative r = false := by
    have : r / 2^63 = 0 := by unfold inf at h; omega
    rw [negative, this]; rfl
  have h3 : r % 2^63 = r := by unfold inf at h; omega
  rw [toInt, ite_eq_right h1, h2, h3]; rfl

theorem toInt_neg (r : Nat) (h : r < inf) : toInt (2^63 + r) = -(size r : Int) := by
  have h1 : ¬ expo (2^63 + r) = 2047 := by unfold inf at h; unfold expo; omega
  have h2 : negative (2^63 + r) = true := by
    have : (2^63 + r) / 2^63 = 1 := by unfold inf at h; omega
    rw [negative, this]; rfl
  have h3 : (2^63 + r) % 2^63 = r := by unfold inf at h; omega
  rw [toInt, ite_eq_right h1, h2, h3]; rfl

/-- All values are finite. -/
def Finite (xs : List Nat) : Prop := ∀ b ∈ xs, ¬ expo b = 2047

theorem finite_any {xs : List Nat} (h : Finite xs) (p : Nat → Bool) (hp : ∀ b, ¬ expo b = 2047 → p b = false) :
    xs.any p = false := by
  induction xs with
  | nil => rfl
  | cons x r ih =>
    rw [List.any_cons, hp x (h x List.mem_cons_self), ih (fun b hb => h b (List.mem_cons_of_mem x hb))]; rfl

theorem spec_finite {xs : List Nat} (h : Finite xs) :
    spec xs = if total xs = 0 then 0 else (if total xs < 0 then 2^63 else 0) + round (total xs).natAbs := by
  have e : ∀ b, ¬ expo b = 2047 → (expo b == 2047) = false := fun _ h => not_same h
  have h1 := finite_any h isNaN (fun b hb => by rw [isNaN, e b hb]; rfl)
  have h2 := finite_any h isPosInf (fun b hb => by rw [isPosInf, e b hb]; rfl)
  have h3 := finite_any h isNegInf (fun b hb => by rw [isNegInf, e b hb]; rfl)
  rw [spec, h1, h2, h3]; rfl

/-- **Nearest, ties to even.** For finite values whose exact sum is not beyond the largest float by half a
step or more: the result is finite, no other finite float `c` is nearer to the exact sum, and if another
one is as near, the last bit of the result is 0. -/
theorem nearest {a : Acc} {xs : List Nat} (h : Run a xs) (hn : xs.length ≤ 2^100) (hf : Finite xs)
    (small : (total xs).natAbs < 2^2098 - 2^2044) (c : Nat) (hc : ¬ expo c = 2047) :
    ¬ expo (finalize a) = 2047 ∧
    (total xs - toInt (finalize a)).natAbs ≤ (total xs - toInt c).natAbs ∧
    ((total xs - toInt (finalize a)).natAbs = (total xs - toInt c).natAbs → toInt c ≠ toInt (finalize a) →
      finalize a % 2 = 0) := by
  rw [finalize_eq_spec h hn, spec_finite hf]
  generalize total xs = S at *
  clear h hn hf
  have hc' : toInt c = size (c % 2^63) ∨ toInt c = -(size (c % 2^63) : Int) := by
    rw [toInt, ite_eq_right hc]
    cases negative c
    · exact .inl rfl
    · exact .inr rfl
  generalize toInt c = C at *
  generalize c % 2^63 = m at *
  clear hc
  by_cases z : S = 0
  · subst z
    rw [ite_eq_left rfl]
    have t0 : toInt 0 = 0 := by decide +kernel
    rw [t0]
    exact ⟨by decide, by omega, fun _ _ => rfl⟩
  · rw [ite_eq_right z]
    have hr : round S.natAbs ≠ inf := fun e => absurd ((round_inf _).1 e) (Nat.not_le.2 small)
    obtain ⟨r1, r2, r3⟩ := round_nearest S.natAbs m hr
    have z2 := (round_nearest S.natAbs 0 hr).2.1
    rw [show size 0 = 0 from rfl] at z2
    clear hr small
    generalize round S.natAbs = r at *
    have ne : size m ≠ size r → m ≠ r := fun h e => h (by rw [e])
    -- A float with the other sign is at least as far as 0 is.
    have even : dist S.natAbs (size r) = dist S.natAbs (size m) → size m ≠ size r → r % 2 = 0 :=
      fun h1 h2 => r3 h1 (ne h2)
    clear r3 ne
    unfold dist at r2 z2 even
    have finite : r < inf → ¬ expo (2^63 + r) = 2047 ∧ ¬ expo r = 2047 := by
      intro h; unfold inf at h; unfold expo; exact ⟨by omega, by omega⟩
    obtain ⟨f1, f2⟩ := finite r1
    clear finite
    by_cases n : S < 0
    · rw [ite_eq_left n, toInt_neg r r1]
      refine ⟨f1, ?_, ?_⟩
      · clear f1 f2 even; rcases hc' with e | e <;> subst e <;> omega
      · intro h1 h2
        clear f1 f2
        rcases hc' with e | e
        · subst e
          by_cases zm : size m = 0
          · have := even (by clear even; omega) (by clear even; omega)
            clear even; omega
          · exfalso; clear even; omega
        · subst e
          have := even (by clear even; omega) (by clear even; omega)
          clear even; omega
    · rw [ite_eq_right n, Nat.zero_add, toInt_pos r r1]
      refine ⟨f2, ?_, ?_⟩
      · clear f1 f2 even; rcases hc' with e | e <;> subst e <;> omega
      · intro h1 h2
        clear f1 f2
        rcases hc' with e | e
        · subst e
          exact even (by clear even; omega) (by clear even; omega)
        · subst e
          by_cases zm : size m = 0
          · exact even (by clear even; omega) (by clear even; omega)
          · exfalso; clear even; omega

/-- **Overflow.** From half a step beyond the largest float on, the result is the infinity of that sign. -/
theorem overflow {a : Acc} {xs : List Nat} (h : Run a xs) (hn : xs.length ≤ 2^100) (hf : Finite xs)
    (large : 2^2098 - 2^2044 ≤ (total xs).natAbs) :
    finalize a = if total xs < 0 then 2^63 + inf else inf := by
  rw [finalize_eq_spec h hn, spec_finite hf, (round_inf _).2 large]
  generalize total xs = S at *
  rw [ite_eq_right (by omega)]
  by_cases n : S < 0
  · rw [ite_eq_left n, ite_eq_left n]
  · rw [ite_eq_right n, ite_eq_right n, Nat.zero_add]

end Reduce
