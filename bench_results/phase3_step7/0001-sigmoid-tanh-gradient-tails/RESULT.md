# Job 0001 result: accepted (attempt 2)

- **CJC revision checked:** `ebc0cfe` (change in `e297a1b`); Scholium branch `cjc-phase3-jobs`.
- **Gate:** attempt 1 `retry` (`a1203337fa44`): no failing check; 36 required-check-missing on stability records,
  which the gate then judged by the VJP checks. Attempt 2 `accept` (`b430a29a2b20`) under per-kind required checks
  (owner decision 2026-12-21). Ledger: `jobs/0001-sigmoid-tanh-gradient-tails/gate.jsonl`, intact.
- **Records:** 96, all pass (`records.attempt2.json`): 8 sweep records, 80 targeted `scholium check` runs (sigmoid,
  tanh × 5 shapes × both backward paths × 4 seeds), 12 stability records.

## Done when
- [~] helpers called from every site: **met in substance, not as written.** No `sigmoid_grad_scalar` /
  `tanh_grad_scalar`; the single rule `Elementwise::pullback` (`crates/cjc-ad/src/rules.rs`, job 0003) is called by
  every path. Checked by reading the source, not by a record.
- [x] `stability --op sigmoid --grad` and `--op tanh --grad` pass: 0 and 1 ulp worst on check-all's probes; 2 ulp
  worst on extended probes (-745 to 745). The 2 ulp is tanh' at x = ±372, a subnormal (33 % relative), allowed by the
  condition number.
- [x] sweep 141/141 (better than the 140/141 asked: job 0002 closed second order); `backward_consistency` passes.
- [x] fused and unfused MLP gradients bit-identical: CJC test `fused_layers_have_the_gradients_of_their_parts` and
  the Checker's saturated-input probe (32 combinations). Not a Scholium record.

## Not checked
NaN and ±inf inputs to these rules (CJC's `oracles/rules.py` covers them, journal 0049). Kani not installed.
`tools/cas/mp_reference.py --grad` divides by zero for tanh at |x| ≥ 100 (tool limitation; reference built by hand).
