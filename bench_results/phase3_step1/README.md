# Phase 3 step 1 evidence (journal 0046)

Base: `ec57142` (= `master` `2f38c75` plus the Phase 3 design). New: the working tree of journal 0046.

- `fuzz_self_check.txt`: `cjc-difffuzz grad --seed 940000000 --count 20000` on the new code, with the sign of zero no longer
  forgiven between `backward` and `backward_with_seed`.
- `bits_against_ec57142.txt`: the same 19,915 graphs' gradients, new against a build of `ec57142`, by kind of change
  (`cmpgrad.py` in the scratchpad: sign of zero, or value; the largest relative change per kernel).
- `judge_changed_old.md`, `judge_changed_new.md`: `oracles/grad.py` (PyTorch, JAX, 80-digit reference) on the 494 graphs whose
  gradient values changed, old and new. Same verdicts; both exit 0.
- `ab_final.txt`: interleaved A/B, 9 rounds, `bench.rs`. The columns say `us`, but the timer is the thread's cycle count
  (`QueryThreadCycleTime`) times 1e-9, so the unit is thousands of cycles. Ratios are new / old.
- `ab_before_borrow.txt`: the same before `Tensor::with_slice` (7 rounds): `exp` forward and backward 1.42x slower.
