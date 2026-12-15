---
name: cjc-change-journal
description: Write a CJC-Lang change-journal entry (docs/journal/NNNN-title.md) for a change to the compiler, runtime, autodiff, accumulators, memory mosaic or thermal layer — problem and how it surfaced, rejected alternatives, the change, verification cited by Scholium ledger hash / Lean theorem / certificate, measurements with noise floor, the trade-off, the teacher language consulted and the weakness not copied, and an interview version (60-second explanation plus three follow-up questions with answers). Use this whenever a CJC change is about to be committed, merged or proposed, when a phase step finishes, when a Scholium job is accepted, when someone asks "write up what we changed" or "how would I explain this in an interview", or when docs/CLAIMS.md gains a verdict — even if they only say "document this" or "journal it".
---

# CJC change journal

Adam's DAPP program (`docs/program/DAPP-PROGRAM-v2.md`) has a sixth goal next to determinism,
accuracy, performance, memory and thermal invisibility: **Adam must be able to explain every
change in a technical interview.** A change he cannot explain counts as unfinished. The
journal is how that goal is met and checked, so the entries are written *for Adam to learn
from and to be quizzed on*, not as a changelog.

## When an entry is needed
- Every change that touches behaviour, numerics, determinism, memory or performance.
- Every accepted Scholium job, every teacher-driven change (the teacher table in the program),
  and every verdict change in `docs/CLAIMS.md`.
- Not for pure formatting, comment typos or doc-only fixes (mention those in the commit only).

## Numbering and placement
`docs/journal/NNNN-kebab-title.md`, four digits, next free number. Check every branch before
taking a number (`git log --all --name-only -- docs/journal | grep -o 'docs/journal/[0-9]\{4\}' | sort -u`),
because several sessions work in parallel worktrees. Never renumber an existing entry; an
entry that is superseded gets a "Superseded by NNNN" line at the top.

## How to write it
Copy `assets/entry-template.md` and fill every section. The sections exist for a reason:

- **Problem and how it surfaced.** Name the finding id (audit A-NN, hazard H-N, Scholium job,
  claim C-NN) and the evidence that showed it. An interviewer's first question is "how did
  you know it was broken?"
- **Alternatives rejected.** At least two, each with the concrete reason. This is the section
  that shows judgement; "we considered nothing else" is a red flag in a review and in an
  interview.
- **The change.** Files and the mechanism, in a few lines, with `file:line` anchors. Link the
  commit when it exists.
- **Verification.** Cite, do not paraphrase:
  - Scholium: command, ledger tip hash before and after (`scholium sweep`,
    `scholium ledger verify`);
  - Lean: theorem name and the `#print axioms` output (no `sorry`; state the model
    assumptions; say plainly when a proof is about a model, not the Rust code);
  - SMT / e-graph: certificate path or explanation chain;
  - tests: names and counts, and both executors.
  A claim without one of these is not verified; say "unverified" rather than soften it.
- **Measurements.** Method (interleaved A/B per the `cjc-ab-bench` skill, or
  `bench/baseline/run.py`), the noise floor, median ratio with its interval, allocation
  counts for memory changes, machine and date. "None" is an acceptable answer; an unstated
  method is not.
- **Trade-off.** What got worse (speed, memory, API, complexity) and why it is accepted.
- **Teacher.** If a teacher language informed the change: which one, what was learned, and
  which of its weaknesses was deliberately *not* copied (from the program's teacher table).
  Write "none" otherwise.
- **Interview version.** A 60-second explanation in plain spoken English (about 150 words, no
  file paths), then three questions an interviewer would likely ask, each with a short,
  correct answer. Pick questions that probe understanding, not trivia: "why not just use
  Kahan everywhere?", "what would break if the thread count changed?", "how do you know the
  proof covers the code?"

After writing, update `docs/journal/README.md` (one line per entry: number, title, date,
finding ids) and add or update the matching `docs/CLAIMS.md` rows.

## Learning gate hand-off
The program's learning gate runs before each merge: Adam explains the change back, gaps are
corrected, three quiz questions, re-explain what was missed. The interview version is the
answer key for that gate. Write it so it could be checked against Adam's explanation, and
record the gate's outcome in the entry's "Learning gate" section when it happens (what Adam
explained well, what to revisit). Do not fill that section in yourself before the gate runs.
