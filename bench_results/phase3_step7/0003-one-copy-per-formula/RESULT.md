# Job 0003 result: accepted (attempt 2), one criterion not met as written

- **CJC revision checked:** `ebc0cfe` (change in `f0486bf`); Scholium branch `cjc-phase3-jobs`.
- **Gate:** attempt 1 `retry` (`1ba13f2c2008`): only the sweep's second-order record lacked the VJP checks.
  Attempt 2 `accept` (`c67454adedd6`). Ledger: `gate.jsonl`, intact.
- **Records:** 361, all pass: the 141-record sweep and 220 targeted checks (21 unary ops, broadcast add/sub/mul/div,
  matmul; both backward paths; 2 seeds).

## Done when
- [ ] each formula's constants once (`grep -c 0.044715` returns 1): **not met as written.** Two code copies, one per
  crate: `cjc-ad/src/rules.rs:37` and `cjc-runtime/src/kernel_bridge.rs:183` (the forward-only `Tensor::gelu`;
  `cjc-runtime` cannot depend on `cjc-ad`). CJC's test `runtime_gelu_is_the_rule` keeps them bit-identical. Also 4
  doc comments and 3 test lines that pin the old formulas on purpose.
- [x] `backward_consistency` trivially true: `backward` and `backward_with_seed` both call `backward_from`; passes in
  all 361 records.
- [x] fused and unfused MLP gradients bit-identical: CJC test and the Checker's probe. Not a Scholium record.
