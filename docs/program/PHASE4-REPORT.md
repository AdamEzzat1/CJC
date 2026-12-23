# DAPP Phase 4 report: an e-graph with certified rewrites

- **Branch:** `claude/dapp-phase4-egraph`, 7 commits to `c44d66d` on base `26a1c05` (`master`); not pushed, not
  merged. This report and the step 7 tests come after `c44d66d`.
- **Scholium:** [PR #4](https://github.com/AdamEzzat1/scholium/pull/4) (`ce37d9f`), open, stacked on PR #3, which is
  also open. Scholium has no CI on these PRs.
- **Date:** 2026-12-22. **Accepted by the owner 2026-12-22** (merge not yet decided).
- **Format:** `docs/program/DAPP-PROGRAM-v2.md` "Reporting format". Design: `PHASE4-DESIGN.md`.

## 1. What changed

1. **The rewrite contract** (ADR-0062): a rule fires only if it gives the same bits, type, error and effects for every
   input. Decoders now quiet signaling NaNs, so `x * 1 → x` keeps every bit (`d86601b`, journal 0053).
2. **`cjc-egraph`**, CJC's own e-graph with no dependencies: hash-consing, union-find, deferred rebuild, bounded
   saturation, cost extraction, a reason for every union (`4ef8528`, journal 0054).
3. **The `egraph` MIR pass**: 15 rules (21 forms) that two hand-written copies held between them. It runs only when
   named; it is not in the default sequence (your Q4) (`8800bf0`, journal 0055).
4. **A certificate for every rule** through Scholium job 0008: Z3 for all forms, Lean for the ring and Bool forms
   (`7992f26`, journal 0056).
5. **The three Kani properties as property tests** (`d2372b1`, journal 0057). **Kani was not run** (your Q3).
6. **F1 fixed, exhaustiveness, ADT suite, typed-indices note** (`c44d66d`, journal 0058): `eval` now matches unit
   variants as MIR does; `cjcl check` finds nested missing cases and unreachable arms by Maranget's algorithm.
7. **Proof chains for MIR rewrites** (step 7): the program asks that journals cite them, and none did. Journal
   0055 now cites one, and a test replays the proof of every rewrite on 10,000 random trees.

**Behaviour that changed:**

| Change | Who sees it |
|---|---|
| A signaling NaN read from bytes gets its quiet bit | programs decoding such bytes; no other bits change |
| `eval` output for matches on unit variants, or on `None` against a non-enum value | no tracked program; `eval` now prints what MIR printed |
| `cjcl check` rejects incomplete matches it used to accept | no tracked program; `cjcl run` is unaffected |

## 2. Verification

- **Workspace suite** (debug, on step 6's tree): 12,886 passed, 0 failed, 125 ignored. The golden hash
  `0x1f74_89ba_5f5d_518b` holds. Step 7 added two tests and a doc comment; after it, `cjc-mir` (207), `cjc-egraph`
  (16) and the three e-graph test targets pass. The full suite was not rerun for step 7.
- **Fuzzer**, rerun on `c44d66d` because step 6 changed `eval`: 10,000 programs in five executors, 8,270 ran to a
  value, 18,510 metamorphic rewrites, 0 disagreements.
- **Corpus**, pass on and off, 184 tracked programs (run at step 3): 166 same, 0 differ. Not compared: 16 whose
  output depends on the clock, 1 over the 300 s limit, 1 parse-error fixture.
- **Z3**, rerun on `c44d66d`: 31 records `unsat`, 3 known-bad rules refuted; the records equal CJC's copy apart from
  the revision.
- **Lean:** builds; axioms `propext`, `Classical.choice`, `Quot.sound` for the ring forms, none for the Bool forms.
- **Scholium sweep** on `c44d66d`, seeds 20261117, 1, 42, 987654321: gradient sweep 141 of 141 at each. Tensor sweep
  408 of 409 at each; the failure is the known argmax of an empty tensor (job 0006). Ledgers intact, this run's (596
  entries, kept in scratch, head `445bace42f3c`) and the four in the repository.
- **Mutations:** rules' conditions, the e-graph, the specs, the old `eval`, the old checker and the recorded reasons
  were each broken on purpose and caught, with two exceptions: R9 without "trivial" is blocked by a second guard
  (journal 0055), and one of rebuild's checks is redundant, so removing it changes nothing (journal 0054).
- **Dependencies:** `cargo tree -p cjc-egraph` shows none; `cjc-mir` depends only on CJC crates; `Cargo.lock` gains
  no external package.

**Not proved:**
- That Z3's model is the runtime: it is transcribed from `binop_int`, `binop_float` and `eval_unary`, and must be
  updated with them.
- That the pass checks each condition correctly: tested on random trees, not proved.
- NaN payloads: they rest on ADR-0062 D2 and a hardware test on x86-64. AArch64 is argued, not tested.
- Exhaustiveness against real OCaml: not installed, so its documented behaviour was the reference.

## 3. Measurements

One, by thread cycles, both passes interleaved, 15 rounds, release, Windows 11: **`egraph` costs 19.3× strength
reduction** (range 16.1-24.2), about 86,000 cycles per function over 904 functions. It is off by default, so no
program pays this. From reading the code, not profiling: it builds a new e-graph and all 21 rules for every arithmetic
tree, even `i + 1`.

It also gains little today. MIR has no types at this stage, so rules fire only on trees built from literals; on the
corpus the pass made 24 rule unions. **What Phase 4 delivers is a certified way to add rules, not faster programs.**

## 4. `docs/CLAIMS.md` updates

C-70 (no signaling NaNs), C-71 (e-graph congruence and explanations, extended in step 7), C-72 (same bits as today's
pipeline), C-73 (every rule exact; the only one marked proved, against a model), C-74 (invariants and conditions),
C-75 (`eval` and MIR agree on unit variants), C-76 (exhaustiveness).

## 5. Journal entries

0053 rewrite contract · 0054 e-graph · 0055 the pass, with addenda from steps 5 and 7 · 0056 certificates · 0057
Kani's properties as tests · 0058 F1 and exhaustiveness. Each has an interview version. Decision record: ADR-0062.
Design note: `PHASE4-TYPED-INDICES.md`.

## 6. Learning gate

The rebuild step (`EGraph::rebuild`), prepared with `todo!()`, its contract and 16 tests. You chose to study the
answer, so **it was not passed as a gate**. To revisit: why only a merged class's parents can break congruence, and
why the loop must repeat.

## 7. Deviations from the plan

- Kani: not run; property tests instead (Q3).
- Rewrite specs are in Scholium's `specs/rewrite/`, not `specs/proposed/`, whose files all go to the VJP checker.
- The first answer to Q1 rested on a wrong premise in the design (that no program can see NaN bits). Asked again, you
  chose "no signaling NaNs".

## 8. Open risks and next step

**Decisions for you:**
1. Merge this branch into `master`. It is 7 commits ahead of `origin/master` and 0 behind, before
   step 7 is committed.
2. Scholium's PRs #2, #3 and #4 are all open; #4 needs #3 first.
3. Does `egraph` replace the two strength-reduction copies? Recommended: not yet. First cut its cost, and give MIR the
   static types that would let rules fire on variables.

**Follow-ups:**
- Build the rules once per function and skip trees no rule can match.
- Shape checking: `cjcl check` rejects valid `[2,3] + [1,3]`, does not know `matmul`, and misses out-of-range constant
  indices. The design note recommends wiring the existing shape rules first, and typed indices only after a trial.
- `cjc-abng`, `cjc-cana-compress` and `cjc-locke` decode raw float bits without quieting NaNs.
- From Phase 3, unchanged: SiLU's slope, GELU's tails (job 0007), (1/x)″ at the edges, argmax of an empty tensor (job
  0006), 14 Kahan copies outside `cjc-repro`, H·v from `.cjcl`, ADR-0061, interview versions in journals 0046-0052.

**Proposed next step:** Phase 5 (performance and memory). Nothing memory-related changes until you confirm the mosaic.
