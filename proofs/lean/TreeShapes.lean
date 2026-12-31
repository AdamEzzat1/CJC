-- Prints the trees of `reduce_tree`. Not a file of its own: scripts/check_lean.ps1 puts it behind
-- lib/reduce/certs/tree.lean, and the output must be tests/refs/lean_tree_shapes.txt, which
-- `tests/test_reduce_library.rs` compares with `reduce_tree`.
open Reduce

#eval show IO Unit from do
  for n in List.range 64 do
    if let some s := reduceTree (fun a b => s!"({a} {b})") toString (n + 1) then
      IO.println s!"{n + 1} {s}"
