-- Runs the model of the library blas. Not a file of its own: scripts/check_lean.ps1 puts it behind
-- lib/blas/certs/bounds.lean, and compares the output with tests/refs/lean_blas.txt.
-- `tests/test_blas_proof.rs` makes the same inputs and compares the table with the Rust code.
--
-- `dot KIND K ENTRY VDOT`: K products of two vectors that the generator below gives.
-- `one ENTRY VDOT A B`: one product, near or below the smallest float.
-- `axpy RESULT A X Y`. All floats in hexadecimal bits.
open Blas

def hex (b : Nat) : String := let s := String.ofList (Nat.toDigits 16 b); "".pushn '0' (16 - s.length) ++ s

/-- The value of a finite float, in units of 2^-1074. -/
def value (b : Nat) : Int :=
  let e := b / 2^52 % 2048
  let n : Nat := if e = 0 then b % 2^52 else (b % 2^52 + 2^52) * 2^(e - 1)
  if b / 2^63 = 0 then n else -(n : Int)

/-- The bits of a result, which is a multiple of 2^1074 units. -/
def bits (r : Int) : Nat :=
  let q := r.natAbs / 2^1074
  let lo := Nat.log2 q - 52
  (if r < 0 then 2^63 else 0) + (if q < 2^52 then q else lo * 2^52 + q / 2^lo)

def step (s : Nat) : Nat := (s * 6364136223846793005 + 1442695040888963407) % 2^64

/-- The next float and the next state. Kinds: 0 like sizes, 1 very different sizes, 2 products below
the normal range, 3 few digits, so that sums often lie halfway between two floats. -/
def float (kind s : Nat) : Nat × Nat :=
  let a := step s
  let b := step a
  let c := step b
  let (x, y, z) := (a / 2^32, b / 2^32, c / 2^32)
  let any := (x * 2^20 + y / 2^12) % 2^52
  let (e, m) := match kind with
    | 0 => (1015 + z % 17, any)
    | 1 => (873 + z % 301, any)
    | 2 => (483 + z % 12, any)
    | _ => (1023 + z % 2 * 27, x % 4 * (if y % 3 = 0 then 1 else 2^50))
  (z / 2^31 * 2^63 + e * 2^52 + m, c)

def floats (kind : Nat) : Nat → Nat → List Nat × Nat
  | 0, s => ([], s)
  | n + 1, s =>
    let (l, s) := floats kind n s
    let (b, s) := float kind s
    (b :: l, s)

#eval show IO Unit from do
  for kind in List.range 4 do
    for k in [0, 1, 2, 3, 63, 64, 65, 127, 128, 129, 191, 192, 193, 256, 257, 320, 321, 449, 1000] do
      let (xs, s) := floats kind k (1000 * kind + k)
      let (ys, _) := floats kind k s
      let z := List.zipWith (fun x y => value x * value y) xs ys
      IO.println s!"dot {kind} {k} {hex (bits (entry rnd z))} {hex (bits (vdot rnd z))}"
  -- 1e-200, 3e-162, 2^-537 and 2^-538 with their squares; then 1.5 and 0.5 times the smallest float.
  for (a, b) in [(0x16687e92154ef7ac, 0x16687e92154ef7ac), (0x1e659843e8c86a09, 0x1e659843e8c86a09),
      (0x1e60000000000000, 0x1e60000000000000), (0x1e50000000000000, 0x1e60000000000000),
      (0x1e50000000000000, 0x1e50000000000000), (0x1e50000000000001, 0x1e60000000000000),
      (1, 0x3ff8000000000000), (1, 0x3fe0000000000000), (1, 0x3fe0000000000001), (1, 0xbfe0000000000001)] do
    let z := [value a * value b]
    IO.println s!"one {hex (bits (entry rnd z))} {hex (bits (vdot rnd z))} {hex a} {hex b}"
  for kind in List.range 4 do
    for i in List.range 12 do
      let (l, _) := floats kind 3 (77 * i + kind)
      let (a, x, y) := (l[0]!, l[1]!, l[2]!)
      let p := value a * value x
      IO.println s!"axpy {hex (bits (axpy rnd p (value y * 2^1074)))} {hex a} {hex x} {hex y}"
      -- `y` is the rounded product with the other sign, or its neighbour: nearly all cancels.
      let y := (bits (rnd p) ^^^ 2^63) + i % 2
      IO.println s!"axpy {hex (bits (axpy rnd p (value y * 2^1074)))} {hex a} {hex x} {hex y}"
  for k in List.range 400 ++ [1000, 4095, 4096, 4097, 8192, 8193, 100000] do
    IO.println s!"roundings {k} {roundings k}"
