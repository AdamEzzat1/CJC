# Phase 3 step 7 evidence (journal 0052)

Scholium scratch clone, branch `cjc-phase3-jobs` at `f62046c` (on Scholium `9eebe04`), checking CJC `ebc0cfe`.

- `check-all.log`: Scholium's `scripts/check-all.sh` (the Checker's run). Ran: unit tests, sweep (141/141), tensor
  sweep (409 checks, 1 fail: argmax of empty, job 0006), CAS, stability, Lean, Julia oracle, fsum cross-check.
  Skipped: Kani (not installed). Failed besides argmax: GELU stability and Julia oracle (job 0007). Exit 1.
- `<job>/gate.jsonl`: each job's gate ledger, attempt 1 `retry`, attempt 2 `accept`; `<job>/RESULT.md`.
- `scholium-commit-stat.txt`: files of Scholium commit `f62046c`.
