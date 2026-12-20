# NNNN: <title>

- **Date:** YYYY-MM-DD
- **Phase / step:** e.g. Phase 1 step 2
- **Findings addressed:** A-NN, H-N, Scholium job NNNN, claim C-NN
- **Commit(s):** <sha> on <branch> (or "not committed")
- **Status:** proposed | merged | superseded by NNNN

## Problem and how it surfaced

<What was wrong, concretely, and the evidence that showed it: repro output, Scholium record,
oracle case, benchmark row.>

## Alternatives rejected

1. **<alternative>**: rejected because <concrete reason>.
2. **<alternative>**: rejected because <concrete reason>.

## The change

<Mechanism in a few lines, with file:line anchors.>

## Verification

| Kind | Evidence |
| --- | --- |
| Scholium sweep | before: N/M pass, ledger tip `…`; after: N/M pass, ledger tip `…` |
| Scholium ledger verify | `…` |
| Lean | theorem `…`, `#print axioms`: `…`; model assumptions: `…` |
| Certificates / e-graph explanations | path |
| Tests | names, counts, both executors |
| Oracles | `oracles/` case ids and verdicts |

## Measurements

Method, machine, date, noise floor, median ratio [interval], allocations per call. Or "none".

## Trade-off

<What got worse and why it is accepted.>

## Teacher

<Teacher language, what was learned, which weakness was deliberately not copied. Or "none".>

## Interview version

**60 seconds:** <~150 words, spoken English, no file paths.>

**Q1.** <question>
**A.** <answer>

**Q2.** <question>
**A.** <answer>

**Q3.** <question>
**A.** <answer>

## Learning gate

<Filled in after the gate runs: what Adam explained well, what to revisit. Leave empty until then.>
