-- Prints the fixed-tree shape for n = 1..64 leaves, one line per n: "<n> <shape>".
-- `tests/lean_model_bridge.rs` compares Rust's `fixed_tree_reduce` against this table.
-- Regenerate: lake env lean Shapes.lean > ../../tests/refs/lean_tree_shapes.txt
import CJCProofs
open CJC.Determinism

def shape (n : Nat) : String :=
  match tree (fun a b => s!"({a} {b})") (fun i => some (toString i)) 0 n with
  | some s => s
  | none => "none"

#eval IO.println (String.intercalate "\n" ((List.range 64).map fun i => s!"{i + 1} {shape (i + 1)}"))
