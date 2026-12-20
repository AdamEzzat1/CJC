# Audit report format

Derive every section from one finding list, so the views can't drift apart. For a worked
example, see `docs/audit/PHASE0-AUDIT.md`.

```markdown
# CJC-Lang audit, <scope> (<date>)
Method line; commit audited; binary used.

## Scope
What was examined, what was not, and why.

## Summary
Table: severity × (new / extends a Scholium job / total). Then the two or three things that matter most.

## Findings
### A-NN [S0][determinism D2] <short title>
- **Where:** file:line (re-read before writing)
- **Confidence:** Confirmed | Suspected | Question
- **What happens:** mechanism, concretely
- **Repro:** docs/audit/repros/<file>.cjcl, both executors, observed vs expected table
- **Alternatives ruled out:** at least two
- **Prior art:** tests / ADRs / Scholium jobs searched, and what was found
- **Why it matters:** in the project's terms
- **Suggested fix (options):** with trade-offs, not a single mandate

## Non-findings
Table of what was checked and found fine (makes the audit's silence meaningful).

## De-duplication against Scholium
Table: Scholium job/patch → status on this commit → what this audit did (not re-filed / extended / new).

## Issues (milestones)
Shipping units, each with testable acceptance criteria.

## Unspecified / implementation-defined inventory
Item → current behaviour → OPEN | PROPOSED | DECIDED.

## Unverified leads
Findings that failed a gate, with the gate they failed.
```

Every claim you test also gets a `docs/CLAIMS.md` row with these fields:
- id;
- the claim and its source;
- verdict: VERIFIED, QUALIFIED, UNSUPPORTED, REFUTED, UNTESTABLE or UNTESTED;
- the conditions it was tested under;
- the evidence path or ledger hash;
- suggested wording.
