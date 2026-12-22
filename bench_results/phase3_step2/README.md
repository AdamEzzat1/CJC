# Phase 3 step 2 evidence (journal 0047)

Base: `f0486bf` (step 1). New: the working tree of journal 0047.

- `act_grad.txt`: `oracles/act_grad.py` on the output of `actdump.rs` (12,045 inputs): old and new slopes of sigmoid and
  tanh against mpmath at 50 digits, in ulp.
- `fuzz_self_check.txt`: `cjc-difffuzz grad --seed 940000000 --count 20000` on the new code.
- `bits_against_f0486bf.txt`: the same 19,915 graphs' gradients, new against step 1.
- `judge_changed_old.md`, `judge_changed_new.md`: `oracles/grad.py` (PyTorch, JAX, 80-digit reference) on the 1,468
  graphs whose gradients changed, step 1 and step 2. Both exit 0.
- `ab.txt`: interleaved A/B, 9 rounds, `bench_results/phase3_step1/bench.rs`, step 1 against step 2. The `us` columns
  are thousands of thread cycles (`QueryThreadCycleTime`). Ratios are new / old.
