---
name: cjc-audit
description: Audit CJC-Lang code or a CJC-Lang change for soundness, determinism and numerical accuracy — silent wrong values, NaN/±0/overflow traps, reductions whose bits depend on size, threads, build features or thermal state, executor-parity blind spots, unpinned semantics — and hand every mathematical question to Scholium instead of judging it by reading. Produces findings with S0–S4 severity, Confirmed/Suspected/Question evidence labels, runnable .cjcl repros, de-duplication against Scholium jobs, and docs/CLAIMS.md rows. Use this whenever someone asks whether CJC-Lang code is correct, deterministic, reproducible, batch-invariant or accurate, wants a review of a CJC PR, a kernel, a builtin, an accumulator, the lexer/parser, autodiff or the thermal layer, asks "what could go wrong here", or is about to claim "bit-identical" — even if they never say "audit".
---

# CJC-Lang audit

CJC-Lang (`C:\Users\adame\CJC`, worktrees under `.claude/worktrees/`) is a deterministic
numerical language: Lexer → Parser → AST, then either `cjc-eval` (tree-walk) or
AST → HIR → MIR → `cjc-mir-exec`. **There is no native backend**; all speed comes from Rust
builtins in `cjc-runtime`, `cjc-ad`, etc. Three facts drive this skill:

1. **Executor parity is CJC's main correctness net, and it is blind in two directions.** Both
   executors share the front end (lexer, parser, AST constants) and the runtime builtins. A bug
   above the split or below it gives the *same* wrong answer in both, so parity passes. The
   Phase 0 audit's two S0s (literals evaluating to 0, NaN sort) were exactly that shape. Every
   finding about values therefore needs an *independent* oracle: Scholium, `oracles/`, or a
   hand-computed expected value — never "eval and MIR agree".
2. **Determinism has levels.** D1: same program, input, build, machine → same bits. D2: also
   across thread counts, batch/input sizes, build features and thermal/throttle schedules. D3:
   also across OS, CPU and toolchain. Name the level in every determinism finding; most real
   CJC hazards are D2 or D3, and "it reproduced twice on my machine" only shows D1.
3. **Mathematics is Scholium's job.** Derivative rules, error bounds, conditioning, stability,
   tensor-op semantics: run Scholium (`references/scholium-bridge.md`). Do not certify maths by
   reading code. Scholium is read-only from here: never edit its code, specs, tolerances or
   ledger; changes go through a PR Adam approves.

## Workflow

### 0. Orient (do not skip)
Read `docs/ARCHITECTURE-NOTES.md` and `docs/DETERMINISM-HAZARDS.md` in the CJC checkout you are
auditing, then the code you were asked about. Note the commit (`git rev-parse HEAD`) and
whether `crates/` is dirty. Collect what the code *claims* (doc comments, ADRs, README,
`docs/CLAIMS.md`): every claim is a hypothesis to attack.

### 1. Sweep the CJC trap catalog
Work `references/cjc-trap-catalog.md` against the code in scope. Prioritise **silent** wrong
values over loud failures, and **accidental** semantics (behaviour nobody decided) over
documented ones.

### 2. Reproduce
A finding is only *Confirmed* when you have run it. Write the smallest `.cjcl` repro and run it
in **both** executors:

```
cjcl run repro.cjcl                                   # cjc-eval
cjcl run --mir-opt --no-thermal-aware repro.cjcl      # cjc-mir-exec, optimised
cjcl run --mir-opt repro.cjcl                         # + thermal-aware planning (default with --mir-opt)
```

Build `cjcl` from the tree under audit (`cargo build --release -p cjc-cli` gives
`target/release/cjc[.exe]`, same CLI). Do not use a binary from another branch. Use
`fn main() { ... }` with no explicit `main();` call (the CLI calls `main` itself).
For numerical values, run the case through `oracles/` (`python oracles/run.py --case ID`) so
CJC is compared against the mpmath reference and the teachers in one step. Do not run
benchmarks and builds at the same time: on this machine parallel `cargo` builds cause
300 ms stalls that look like slowdowns.

### 3. Falsify before reporting
Each Confirmed finding must pass all six gates, or it goes to an "Unverified leads" list:
1. exact repro command and its pasted output;
2. a control that makes the symptom go away (e.g. `1.5e3` works while `2.5f64` does not);
3. at least two alternative explanations, each ruled out;
4. every `file:line` re-read just before writing it down;
5. prior art: tests, ADRs (`CJC-Lang_Obsidian_Vault/13_ADRs/`, `docs/adr/`), Scholium jobs
   (`C:\Users\adame\scholium\jobs\`), TODOs — a tracked issue reported as new is a false positive;
6. consequence in the project's terms (wrong number, broken determinism level, unpinned spec).

Never promote Suspected to Confirmed to make the report look stronger. Report what you could
not check as "not examined" with the reason.

### 4. De-duplicate against Scholium
Read `C:\Users\adame\scholium\jobs\*/job.md` and Scholium's latest sweep report. For each
finding say: **new**, **extends job NNNN** (with the new facts), or **already covered** (cite
it, do not re-file). Mathematical findings that are new become proposed Scholium jobs for
Adam, written like the existing `job.md` files; you do not create them in Scholium's repo.

### 5. Write it up
Use the format in `references/report-format.md` (the same shape as
`docs/audit/PHASE0-AUDIT.md`): scope, summary by severity, findings, non-findings,
de-duplication table, milestones with testable acceptance criteria, and the
unspecified-behaviour inventory. Put each repro under `docs/audit/repros/`. Add or update a
row in `docs/CLAIMS.md` for every claim you tested, with verdict and evidence. Do not fix code
in an audit unless asked; separate what the code does from what you would change. If a change
follows from the audit, record it with the `cjc-change-journal` skill.

## Severity

| | Meaning |
| --- | --- |
| **S0** | silently wrong value or violated stated guarantee from ordinary CJC-Lang code |
| **S1** | correct per implementation but reliably surprises competent users (silent divergence from every teacher language counts) |
| **S2** | accidental or undocumented behaviour; not wrong yet, but unpinned |
| **S3** | panic, crash, hang or misleading diagnostic |
| **S4** | ergonomics or performance, no correctness impact |

Modifier **[determinism Dn]**: escalate one level when the finding threatens D2 or D3; name the
level. Rank inside a band by detectability: a wrong value no test would catch outranks one
that fails loudly.

## Things that are not findings
- Different bits from a teacher language (Julia, NumPy, PyTorch) by themselves: teachers are
  compared within an error-analysed tolerance, and the mpmath reference decides who is right.
  CJC is often the more accurate one (its sums are correctly rounded).
- Nondeterminism of `clock`, `datetime_now`, `getenv`: documented by design.
- Order-dependent but fixed-order reductions are D1-reproducible; report them as D2 risks,
  not as nondeterminism.
