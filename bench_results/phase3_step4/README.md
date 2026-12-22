# Phase 3 step 4 evidence (journal 0049)

Base: `8a10c56` (same code as `15d911d`, step 3). New: the working tree of journal 0049.

- `rules_before.md`, `rules_after.md`: `oracles/rules.py` on `cjc-difffuzz rules` (861 cases) before and after the three
  fixes: largest error per op against the 60-digit reference, every case where CJC is off it, and the conventions
  (inputs with no reference where CJC's kind differs from ChainRules' or JAX's). Before: 42 cases off. After: 17, all
  known (GELU's tails; sigmoid and SiLU below x = -745); exit 0.
- `fuzzer_report.txt`: `cjc-difffuzz grad --seed 940000000 --count 20000` on the new code.
- `bits_vs_15d911d.txt`, `cmp4.py`: the same 19,915 graphs against step 3. Every change is in a graph with elu or selu;
  no other value, gradient or H·v moved.
- `hvp_2000.md`: `oracles/hvp.py` on the first 2,000 seeds; exit 0, the same known groups as in step 3.
- `ab.txt`, `ab_bench.rs`: interleaved A/B, 11 rounds, `8a10c56` against new. `us` columns are thousands of thread
  cycles; ratios new / old; bits equal in every case (the cases return gradients, which elu's fix does not move).
