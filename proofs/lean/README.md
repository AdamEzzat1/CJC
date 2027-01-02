# CJC-Lang Lean proofs

Core Lean 4 (toolchain pinned in `lean-toolchain`), no Mathlib. Dev-only: nothing in Cargo
depends on this folder.

- `CJCProofs/FixedTree.lean`: a reduction on the fixed tree does not depend on the scheduler,
  for any combine function (DAPP Phase 1 step 7; `docs/program/PHASE1-STEP7-DESIGN.md`,
  `docs/journal/0007-lean-fixed-tree-scheduler-independence.md`). Model assumptions A1-A4 are
  in the file header. **It proves the model, not the Rust code**; `tests/lean_model_bridge.rs`
  checks the Rust tree matches.
- `AxiomAudit.lean`: `#print axioms` for every theorem. Allowed: none, `propext`, `Quot.sound`.
- `ExactSumBits.lean`, `TreeShapes.lean`: run the models of the library `reduce` and print their tables
  in `tests/refs`. The models and proofs are in `lib/reduce/certs`; `cjcl pkg verify lib/reduce` checks
  them (`docs/journal/0109-an-exact-sum-with-a-proof.md`).
- `BlasBits.lean`: the same for the error bounds of the library `blas`, in `lib/blas/certs/bounds.lean`
  (`docs/journal/0112-how-wrong-can-it-be.md`).
- `Shapes.lean`: prints tree shapes for n = 1..64 into `tests/refs/lean_tree_shapes.txt`.

Check everything: `powershell -File scripts/check_lean.ps1` from the repo root.
