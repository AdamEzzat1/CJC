# DAPP Phase 3 report: autodiff correctness, through Scholium

- **Branch:** `claude/dapp-phase3-autodiff`, base `2f38c75` (Phases 1 and 2 merged), not pushed, not merged.
- **Scholium:** scratch clone, branch `cjc-phase3-jobs` at `f62046c` (on `9eebe04`); PR not opened.
- **Date:** 2026-12-21.
- **Format:** `docs/program/DAPP-PROGRAM-v2.md` "Reporting format". Design: `PHASE3-DESIGN.md`.

## 1. What changed

1. **One copy of each derivative rule** (`rules.rs`, generic over `f64` and `Dual`); one backward pass (`f0486bf`,
   journal 0046, job 0003).
2. **sigmoid and tanh slopes from the input**: right in the tails (`e297a1b`, journal 0047, job 0001).
3. **Exact second order** by forward-over-reverse; no step size (`15d911d`, journal 0048, ADR-0050, job 0002).
4. **Every rule cross-checked** against ChainRules, JAX and 60-digit closed forms at edge inputs; three fixes: Kahan
   keeps infinities, strong zeros, elu/selu through expm1 (`094dbb6`, `e642dd1`, journal 0049).
5. **AD as a compiler transform: not now** (design only, `b01737e`, journal 0050).
6. **`docs/AUTODIFF-SPEC.md`**: one row per op, enforced by a test (`ebc0cfe`, journal 0051).
7. **Scholium jobs 0001-0003 accepted** by its gate, after a gate change you decided (journal 0052).

## 2. Verification

- **Scholium sweep.** Before: its committed report (CJC `31058a8`) has 45 of 141 records not passing; job 0001
  records 140/141 at `7143d8d` (second order open). Phase 3's base `2f38c75` was not re-measured. After: 141/141 on
  `ebc0cfe` at seeds 20261117, 1, 42, 987654321. Ledger `ledger/scholium.jsonl` intact, 1,316 entries, head
  `6552c2eb231b`; gate ledgers per job (attempt 2 `accept`: 0001 `b430a29a2b20`, 0002 `dbf926969c48`, 0003
  `c67454adedd6`).
- **Lean** (Scholium `lean/`): builds; `#print axioms` gives only `propext`, `Classical.choice`, `Quot.sound` for the
  VJP, broadcast and matmul theorems, none for the view counterexamples. No `sorryAx`.
- **SMT certificates:** none in this phase. **Kani:** not installed, not run.
- **CJC:** workspace suite 12,829 passed, 0 failed, 125 ignored at step 4 (later steps changed docs and one test
  file; `cjc-ad` 165 passed at step 6). Fuzzer 19,915 graphs, 0 disagreements; H·v judge on 1,791 graphs, no "CJC
  wrong"; rules judge 861 cases, 0 unknown.

## 3. Measurements

Interleaved A/B (`cjc-ab-bench`, thread cycles, release, Windows 11):

| Step | Result |
|---|---|
| 1 | no case slower in median (0.82-0.99); only `chain` clearly faster |
| 2 | `tanh` forward + backward 1.44× (an exponential per element, the price of the right tails); layers 1.1× |
| 3 | first order unchanged; one H·v costs 3.0-7.0 backward passes |
| 4 | Kahan `add` 1.05× (1.03-1.13); expm1 and strong zeros not measurable |
| 5 | tape vs hand-written adjoint: 81-115× in Rust, 1.8-2.5× from `.cjcl` (wall clock) |

Noise: ranges of ±10-60% on this machine; only the ratios whose ranges exclude 1 are claims.

## 4. `docs/CLAIMS.md` updates

C-62 to C-69 (journal 0046 to 0052). C-65 corrected in journal 0051 (SiLU's slope 6.7 ulp, not ≤ 2.7).

## 5. Journal entries

0046 one rule per op · 0047 sigmoid/tanh tails · 0048 exact second order · 0049 rules cross-check · 0050 AD as a
transform · 0051 autodiff spec · 0052 Scholium jobs closed. Bits that changed are named in 0046, 0047, 0048, 0049.

## 6. Learning gate

Forward-over-reverse for one op (`DualTensor::mul_elem`), prepared with a `todo!()` and four tests (`8a10c56`).
Owner decision: you studied the answer instead of running it as a gate. What to revisit: why the tangent of a
product needs both terms (the product rule inside the pullback), and why strong zeros keep H·v linear in v.

## 7. Open risks and next step

- **The Scholium PR** (`f62046c`): opens on your approval. It changes Scholium's gate (per-kind checks) and its
  adapter needs this branch's cjc-ad API, so it can merge only after this branch reaches CJC `master`.
- **Not fixed, each a decision:** SiLU's slope (6.7 ulp at x = 20; the fix moves every SiLU gradient's bits); GELU's
  tails (job draft 0007); (1/x)″ at ±0 and ±inf; 14 hand-written Kahan loops outside `cjc-repro`; `.cjcl`'s ignored
  `eps` argument to `hessian_diag`; H·v and forward mode not reachable from `.cjcl` (journal 0050's option A).
- **Known failures outside Phase 3:** argmax of an empty tensor (job 0006) in Scholium's tensor sweep.
- **Proposed next step:** merge this branch into CJC `master` (with your approval), then open the Scholium PR.
