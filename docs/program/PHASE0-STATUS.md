# Phase 0 status (handoff, 2026-12-13)

**2026-12-14: Phase 0 approved by Adam.** Steps 2, 4, 5, 6, 6b and 7 are done; the end-of-phase report is `docs/program/PHASE0-REPORT.md`. Still open: mosaic section 6 answers (step 3), skill evals and skill install. Nothing committed yet.

Program: `docs/program/DAPP-PROGRAM-v2.md`. Worktree branch `claude/cjc-lang-dapp-v2-acea01`, based on master `ebe9cf7`. Nothing is committed on this branch yet.

## Done

- **Step 1, Scholium located:** `C:\Users\adame\scholium` (master `9eebe04`, remote `AdamEzzat1/scholium`).
  - Scholium's three CJC patches live on branch `scholium/fix-broadcast-and-hessian-diag`; a checkout is at `C:\Users\adame\cjc-scholium`.
  - Forge and Cartographer don't exist: `C:\Users\adame\CJC\.cjc-forge` is an empty folder.
- **Scholium didn't compile against CJC master.** CJC PR #19 (`994e332`) made `hessian`/`hessian_diag`/`double_backward` return `Result`.
  - Fix: **AdamEzzat1/scholium#2** (`fix/cjc-hessian-result-api`, commit `4e55d08`). Open, not merged. Adam approved opening it.
- **How to run Scholium against this worktree:** Scholium's `Cargo.toml` expects CJC at `../cjc`, which on this machine resolves to `C:\Users\adame\CJC`. That checkout is on branch `bruchion-kernels-m1`, which lacks PR #19.
  - Workaround: export Scholium with `git archive` into the scratchpad, point the two `cjc-*` paths in that copy's `Cargo.toml` at this worktree, and apply the PR #2 change.
  - A built copy is at `C:\Users\adame\AppData\Local\Temp\claude\s\877866135329\scratchpad\scholium-baseline`. That scratchpad may have been cleared; rebuild if so.
  - Never edit `C:\Users\adame\scholium` itself except through an approved PR.
- **Baseline on CJC `ebe9cf7`, seed `20261117`:**
  - `scholium sweep`: 141 records, 136 pass, 5 fail, 0 error. The failures:
    - `ln`: backward paths differ by 1 ulp.
    - `clamp`: the two backward paths differ only in the sign of zero.
    - Second order: `hessian`, `hessian_diag` and `double_backward` have rel err 3.50e-11 (finite differences, job 0002).
    - Ledger tip: `4a46b93b541d45a12817a723a3952295a8cd6c54200876e21359438bedc01d7b`.
  - `scholium tensor-sweep`: 409 checks, 49 not passing. Ledger tip: `9e5061a1737550c4277f4c8b193ed3164cbf9b8432e7d2df95ff962951ba8836`.
    - view consistency: 39, plus reductions on views: 6 (patch 0003 not merged)
    - matmul batch invariance: 2 (job 0005)
    - `sort_axis` on `[0,3]` and `argmax` of an empty tensor: 2 (job 0006)
  - Before PR #19 (CJC `31058a8`): 45 of 141 sweep records failed.
  - `scholium ledger verify`: all four committed ledgers are intact. Tips:

    | Ledger | Tip |
    |---|---|
    | scholium | `cec2473d…0edac2` |
    | after-fix | `8e1d0cc3…d3cf98` |
    | tensor | `0000accd…0f36b` |
    | tensor-after | `b332813d…ef73b` |
- **Corrections to the program's assumptions:**
  - Scholium's job numbers differ: 0004 is the binned accumulator, 0005 matmul batch invariance, 0006 `argmax` on empty input.
  - Master already has an **exact, order-invariant** binned accumulator (`170f5ed`, ADR-0049: Kulisch-style, 68 i64 limbs). Scholium's order-invariance checks pass on it. Scholium's `ExactAccumulator` (one i128 per bin) is a different design, so Phase 1 step 1 is a choice between the two designs (Adam's call), not a port into a broken accumulator.
  - Patch 0001 (broadcast gradients and Hessian): its fixes were redone independently in PR #19; the patch no longer applies.
  - Patch 0002 (GELU/ELU/SELU cancellation): doesn't apply, and whether master covers it is **unchecked**.
  - Patch 0003 (reductions read the view, not the buffer): **not in master**, applies cleanly.
- **Step 3:** the mosaic draft is in `docs/MEMORY-MOSAIC.md`. **Waiting on Adam's answers to its section 6.** Nothing memory-related changes until he confirms.

## Done after the handoff

Steps 2, 4, 5, 6, 6b, 7: see `docs/program/PHASE0-REPORT.md`.

## Environment notes

- The `claude` CLI is not on PATH. Plugins are installed through the app's install cards.
- **Installed:**
  - lean4, property-based-testing, testing-handbook-skills, code-review, learning-output-style
  - learn and learning-framework, if Adam installed them from the cards
  - `rustc-basics`, as a project skill in this worktree's `.claude/skills/` (git-ignored); reviewed, text only. `skills-lock.json` at the repo root is untracked.
- **Toolchains:** Julia (`~/.julia`) and Lean (`~/.elan`) exist; their versions haven't been checked yet.
