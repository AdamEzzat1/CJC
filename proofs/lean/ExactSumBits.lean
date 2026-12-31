-- Runs the model of the exact sum. Not a file of its own: scripts/check_lean.ps1 puts it behind
-- lib/reduce/certs/exact_sum.lean, and compares the output with tests/refs/lean_exact_sum.txt.
-- `tests/test_reduce_proof.rs` compares that table with the Rust code.
--
-- A line is `DOUBLED RESULT VALUES`, all but the first in hexadecimal bits: the values are added,
-- and the accumulator is merged with itself DOUBLED times.
open Reduce

def hex (b : Nat) : String := let s := String.ofList (Nat.toDigits 16 b); "".pushn '0' (16 - s.length) ++ s

def unhex (s : String) : Nat :=
  s.foldl (fun n c => 16 * n + (if c.isDigit then c.toNat - '0'.toNat else c.toNat - 'a'.toNat + 10)) 0

def double : Nat → Acc → Acc
  | 0, a => a
  | n + 1, a => double n (merge a a)

def row (doubled : Nat) (xs : List Nat) : IO Unit := do
  let a := double doubled (xs.foldl add empty)
  IO.println (" ".intercalate (toString doubled :: hex (finalize a) :: xs.map hex))

def minus (b : Nat) : Nat := 2^63 + b
def one : Nat := 1023 * 2^52
/-- 2^`e` -/
def power (e : Nat) : Nat := (1023 + e) * 2^52
def largest : Nat := inf - 1

#eval show IO Unit from do
  -- Special values.
  for xs in [[], [0], [minus 0, minus 0], [nanBits], [one, minus nanBits, inf], [inf, one], [minus inf, one],
      [inf, minus inf], [inf + 1, one], [one], [minus one]] do row 0 xs; row 3 xs
  -- Subnormal numbers, and the step to the normal ones.
  for xs in [[1], [1, 1, minus 2], [2^52 - 1, 1], [2^52, minus 1], [2^53 - 1, 1], [2^53, 1], [2^53 + 1, 1], [2^53, 1, 1, 1]] do
    row 0 xs; row 0 (xs.map (2^63 ^^^ ·)); row 1 xs
  -- Ties, just below them and just above.
  for last in [0, 1, minus 1] do
    for xs in [[one, one - 53 * 2^52], [one + 1, one - 53 * 2^52], [power 52, one - 2^52], [power 1 - 1, one - 53 * 2^52]] do
      row 0 (xs ++ [last]); row 0 ((xs ++ [last]).map (2^63 ^^^ ·))
  -- The largest float, half a step beyond it, and a little less.
  for xs in [[largest], [largest, power 970], [largest, power 970, minus 1], [largest, power 969], [largest, largest, minus largest]] do
    row 0 xs; row 0 (xs.map (2^63 ^^^ ·)); row 1 xs
  -- Many values: 2^30 make the code carry before it merges; 2^100 is the most that is proved.
  for n in [29, 30, 31, 40, 98] do
    row n [largest, minus largest, 1]; row n [one, minus (one + 1), 1]; row n [2^53 - 1, power 3]
  for n in [28, 29, 30] do row n (List.replicate 5 (one - 1)); row n (List.replicate 5 (minus (one - 1)))
  for n in [40, 60, 98] do row n [largest]; row n [minus largest]
  -- A tie, broken by one more bit just below it, at every place in a limb.
  for e in List.range 32 do row 0 [power e, power e - 53 * 2^52, power e - 55 * 2^52]
  -- The hard lists of tests/refs/exact_mean.py.
  for line in ← IO.FS.lines "../../tests/refs/exact_mean.txt" do
    row 0 (((line.splitOn " ").drop 2).map unhex)
