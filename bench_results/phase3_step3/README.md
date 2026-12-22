# Phase 3 step 3 evidence (journal 0048)

Base: `e297a1b` (step 2). New: the working tree of journal 0048.

- `fuzzer_report.txt`: `cjc-difffuzz grad --seed 940000000 --count 20000` on the new code (19,915 graphs, the new
  self-check "gradient_and_hvp and backward" included): 0 new kinds of disagreement.
- `first_order_bits_vs_e297a1b.txt`: the same graphs' values and gradients, new against `e297a1b`: no bit differs.
- `hvp_first_run_300.md`: `oracles/hvp.py` on the first 300 seeds, before the three fixes of journal 0048 and with the
  reference at 80 digits.
- `hvp_after_fixes_300.md`: the same graphs after the fixes, reference at 120 digits.
- `hvp_2000.md`: `oracles/hvp.py` on the first 2,000 seeds (1,791 graphs with an H·v). Exit 0: no "CJC wrong"; the 80
  "accuracy lost, as in a teacher" graphs are listed with one example each.
- `ab_9_rounds.txt`, `ab_15_rounds.txt`: interleaved A/B of first-order work, `e297a1b` against new, with `ab_bench.rs`
  (the step 1 bench source). The `us` columns are thousands of thread cycles. Ratios are new / old; bits equal in
  every case.
- `hvp_cost.txt`, `hvpcost.rs`: one `gradient_and_hvp` against one `backward`, same graph, same build.
