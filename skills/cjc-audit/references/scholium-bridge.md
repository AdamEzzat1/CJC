# Calling Scholium from a CJC audit

Scholium (`C:\Users\adame\scholium`, `AdamEzzat1/scholium`) is Adam's verification-first math
agent for CJC. It is **read-only** from CJC work: never edit its code, specs, tolerances or
ledger in place. Changes to Scholium go through a normal PR Adam approves.

## What to ask Scholium (and not decide by reading)

| Question | Command |
| --- | --- |
| Is this op's gradient right, on every shape and both backward paths? Bit-reproducible? | `scholium sweep --cjc <cjc-checkout>` |
| One op, specific shapes | `scholium check --op <name> --shapes 2x3,3` |
| Forward tensor ops, views, sums/matmul accuracy, order and batch invariance | `scholium tensor-sweep --cjc <cjc-checkout>` |
| ulp accuracy vs a correctly rounded reference, scaled by conditioning | `scholium stability --op <name> [--grad] --reference <file>` |
| Is a proposed rewrite/derivation acceptable? | `scholium gate --attempt N --records <records.json>` |
| Has anyone edited the ledger? | `scholium ledger verify` |

All print JSON on stdout. Exit code 0 = accept, 1 = fail/retry/escalate, 2 = usage error.
Cite results by **ledger tip hash**, not by prose. Reference values for `stability` can come
from CJC's `oracles/run.py --export-scholium DIR` (mpmath double-double, ReferencePoint JSON).

## Running Scholium against a CJC worktree without editing Scholium

Scholium's `Cargo.toml` points at `../cjc`. On this machine that resolves to
`C:\Users\adame\CJC`, the main checkout, which may be on another branch. To test a worktree:

1. Export Scholium (an export, not a checkout of Scholium):
   `git -C C:\Users\adame\scholium archive --format=tar HEAD | tar -x -C <scratch>/scholium-run`
2. In that copy's `Cargo.toml`, point the `cjc-*` path dependencies at the worktree under
   audit.
3. If the worktree has a newer API than Scholium master expects, apply the matching
   *approved* Scholium PR's diff to the copy. For example, AdamEzzat1/scholium#2 handles the
   `Result`-returning `hessian` API from CJC PR #19. If no approved fix exists, stop and tell
   Adam.
4. Run `cargo build --release -p scholium-cli` in the copy, then the commands above with
   `--cjc <worktree>`.

Record in the report: the Scholium commit, the CJC commit, which PR diff was applied, and the
ledger tips.

## Turning a finding into a Scholium job (proposal only)

Write it the way `C:\Users\adame\scholium\jobs\0005-matmul-batch-invariance\job.md` is written:
the CJC revision, how it was found, an evidence table, the cause, options, and a "Done when"
checklist of testable items. Put the proposal in the CJC repo (for example
`docs/audit/proposed-scholium-jobs/`) and give it to Adam. Don't create it inside Scholium.
