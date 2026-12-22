# 0052: Scholium jobs 0001-0003 closed; the gate judges each kind of record by its own checks

- **Date:** 2026-12-21
- **Phase / step:** Phase 3, step 7, `docs/program/PHASE3-DESIGN.md`
- **Claims:** C-69
- **Owner decision (2026-12-21):** the gate returned `retry` with no failing check; asked how to proceed, Adam chose
  "Per-kind checks": each kind of record gets its own required checks, in Scholium's gate.
- **Scholium:** scratch clone, branch `cjc-phase3-jobs`, commit `f62046c`; a PR to `AdamEzzat1/scholium` waits on
  Adam's approval. The real repository (`C:/Users/adame/scholium`, `9eebe04`) is untouched.
- **Status:** done in the scratch clone; PR not opened.

## What was done

Scholium's own procedure (its `.claude/skills/scholium/SKILL.md`), on a clean checkout of CJC `ebc0cfe`:

1. **Deriver and Implementer** outputs written from the CJC commits that did the work (`f0486bf`, `e297a1b`,
   `15d911d`): `derivation.md`, `spec.json`, `patch.diff`, `sites.md` per job. Job 0001's spec states what the code
   computes, `e^-|x| / (1 + e^-|x|)²`; SymPy passes it numerically at 50 digits (not symbolically, because of `Abs`).
   `specs/ops/sigmoid.json` and `tanh.json` now hold these forms; the proposed copies are removed.
2. **Checker**: a subagent that never saw the derivations ran `check-all.sh` and 300 targeted checks, and wrote
   each job's records. Every one of 2,221 check results passed.
3. **Gate, attempt 1: `retry` for all three, with no failing check.** The gate asked every record for gradcheck,
   the adjoint test and determinism; second-order and stability records cannot carry those, so job 0002's own
   evidence could never be accepted.
4. **Owner decision, then the gate change** (`crates/scholium-core/src/gate.rs`): per-op records keep the three
   checks; second-order records need all three exactness checks, `determinism` and `hvp_symmetry`; stability
   records need `stability_probe`. A skipped check still never passes; a record mixing kinds is a per-op record.
   Four new gate tests. The second-order check gained the two new checks (`crates/scholium-cjc/src/second_order.rs`):
   bit-identical Hessians on fresh graphs and repeated calls, and ⟨u, Hv⟩ = ⟨Hu, v⟩ on a function with a full
   Hessian (relative 5.1e-17). The adapter follows the new cjc-ad API (no `eps`, `Result`).
5. **Gate, attempt 2: `accept` for all three** (records `entry_hash`: 0001 `b430a29a2b20`, 0002 `dbf926969c48`,
   0003 `c67454adedd6`).

## Done-when, honestly

- 0001: helpers "called from every site" exist as one rule table, not as the named helpers; stability passes
  (0 and 1 ulp; 2 ulp at the subnormal tanh'(±372)).
- 0002: all three met, two of them now by Scholium records.
- 0003: **`grep -c 0.044715` = 1 is not met as written**: one copy in `cjc-ad`, one in `cjc-runtime`'s forward-only
  GELU kernel, which cannot depend on `cjc-ad`; a CJC test keeps them bit-identical.

## Also found

- `double_backward` is `hessian_diag` under its old name (it was the diagonal before too); my first derivation
  called it H·1, corrected before the gate (the Checker never reads derivations).
- `.cjcl`'s `hessian_diag` accepts an unused third `eps` argument in both executors.
- Scholium's `mp_reference.py --grad` divides by zero for tanh at |x| ≥ 100.
- `check-all.sh` exits 1 on the GELU stability probes (job 0007) and argmax of an empty tensor (job 0006), both
  known.

## Checks

Scholium unit tests 54 passed; sweep of `ebc0cfe` 141/141 at 4 seeds; ledger `ledger/scholium.jsonl` intact
(1,316 entries, head `6552c2eb231b`); Lean builds, `#print axioms`: only `propext`, `Classical.choice`,
`Quot.sound`, no `sorryAx`. Evidence: `bench_results/phase3_step7/`.
