# 0003: Thermal-layer contract (partition vs schedule)

- **Date:** 2026-12-16
- **Phase / step:** Phase 1 step 3 (design: `docs/program/PHASE1-STEP3-DESIGN.md`)
- **Findings addressed:** hazard H-8, program goal 5, `docs/ARCHITECTURE-NOTES.md` §6
- **Decision record:** ADR-0060 (`CJC-Lang_Obsidian_Vault/13_ADRs/ADR-0060 Thermal-Layer Contract (Partition vs Schedule).md`)
- **Commit(s):** the commit after `37febd4` (branch `claude/dapp-phase1-determinism`)
- **Status:** implemented and tested; workspace release suite 333 suites, 12,569 passed,
  1 failed (pre-existing `cjc-cronos-gan` fuzz case, reproduced on `37febd4`, fixed in the next
  commit), 125 ignored; learning gate not met (below)

## The problem

Thermal mode, `--threads` and a wall-clock throttle decide how much parallelism runs, and
CANA's thermal planner decides which MIR passes run. None of it changed a result on
`37febd4`, but only because every kernel happened to split into independent outputs. A new
kernel could size its chunks by the live thread count and sum them; quantum already sized its
ranges by the cap; a real `vectorize` pass would have let thermal pressure decide whether
float sums get reassociated. No test varied the policy and compared bits (hazard H-8).

## Alternatives rejected

- Tests only: they document the rule but a new kernel can break it unseen.
- API boundary only: a kernel can still call rayon directly.
- Dropping thermal influence on CANA's pass choice entirely: more than needed; restricting it
  to float-exact passes keeps the feature and removes the risk.

## The change

One rule: **partition is a function of the problem, schedule is a function of the machine.**
- `cjc_runtime::schedule`: `Partition` (built from shape and constants only), `for_each_unit`,
  `reduce_units` (unit order, fixed tree), `max_concurrency`. `run_parallel` is crate-private.
- Matmul bands, `bmm`, the SIMD binop and quantum gates run on fixed units; unit sizes unchanged
  except quantum (from `groups / threads` to fixed 2^15-group units), so no bits change.
- CANA applies its thermal penalty only to `Universal` passes (cost model version 2).
- `tests/thermal_contract.rs`: a source scan that rejects parallelism outside the schedule
  layer, and bit tests under injected throttle patterns (`runtime_policy::force_throttle_pattern`).

## Verification

- `tests/thermal_contract.rs` 4/4; runtime + quantum + CANA 1,384 passed, 0 failed.
- Bits identical across 3 thermal modes × 5 thread settings × adaptive on/off × 5 throttle
  patterns, for matmul (above and below 2^24), `bmm`, SIMD add, quantum gates and
  probabilities.
- Mutations caught: quantum reading the thread count directly (scan); CANA guard disabled
  (CANA test); `reduce_units` combining in completion order (string shape differs; the float
  sum of 2^20 values ends in `…824` instead of `…826`).
- One test value changed on purpose: `wrapper_identifies_itself_for_audit` now expects version
  2, because the cost model's behaviour changed.

## Measurements

Interleaved A/B vs `37febd4`, 51 rounds, A/A controls clean: `Tensor::matmul` n = 64 1.04
(CI 0.91–1.09), 256 0.98 (0.91–1.02), 512 1.02 (0.95–1.06); quantum 16/18/20 qubits 1.05
(0.98–1.09) / 0.99 (0.97–1.01) / 0.99 (0.96–1.00). No measurable cost. Bits equal everywhere
(the quantum bench's own hash first compared timing-dependent states; fixed and re-checked).
Raw: `bench_results/phase1_step3/`.

## Trade-off

A little indirection (one module every parallel kernel goes through) and a text-scan test
that has to be told about any new file allowed to read the thread count. In exchange the
thermal layer cannot reach the numbers without a test failing. Not caught: a kernel that
partitions by thread count but never reduces across units; its bits cannot change, so only
the scan (if it reads the count through a listed call) catches it.

## Learning gate

The design proposed that Adam write `reduce_units`. Adam got a skeleton hint, then asked
Claude to write it ("make the changes and run the tests"); Claude wrote the 5 lines.
**Not met as written.** Explain-back and quiz for step 3 not run. To revisit with the step 2
`fixed_tree_reduce` exercise (`gate2` scratch crate), which uses the same idea.

## Interview version

**60 seconds.** Our laptop slows its thread pool down when it runs hot, and floating-point
sums give different bits if you regroup them. So the risk was that temperature could change
answers. We split responsibilities: the problem decides how the work is cut into units, and
the machine only decides how many units run at once. Cross-unit sums go through one function
that adds results in unit order on a fixed tree, and a test scans the source so no kernel can
read the thread count to size its work. Bits are identical under every thermal mode and
throttle pattern we inject, at no measurable cost.

**Q1.** Why isn't "each thread computes independent rows" enough on its own?
**A.** It is enough for those kernels, but nothing enforced it; the first kernel that sums
across threads would make the bits depend on the thread count. The contract makes the safe
pattern the only available one.

**Q2.** Why collect results in unit order instead of adding them as threads finish?
**A.** Completion order depends on scheduling; adding in that order moves the parentheses.
The mutation test showed it: the same million numbers summed to bits ending `…824` vs `…826`.

**Q3.** Why let CANA's thermal planner steer `loop_unroll` but not `vectorize`?
**A.** Unrolling replays the same operations in the same order (float-exact); vectorizing
can reorder additions. Thermal state may choose among passes that cannot change a result.
*Update 2026-12-16 (journal 0004):* unrolling turned out to be float-exact but not
scope-exact: its copies leaked top-level `let`s, so toggling it could change a result (H-15,
M3). Fixed in step 4.
