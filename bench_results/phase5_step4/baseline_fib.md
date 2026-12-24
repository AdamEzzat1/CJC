# Baseline benchmark, 2026-12-24T09:48:28

Method: `bench/baseline/run.py` (jestyr-readiness A/A noise floor + cjc-ab-bench interleaved paired ratios). 7 interleaved rounds per pair, 1 session(s), alternating order; each sample is the in-process median of 9 batches (~50 ms each).

## Environment (start of run)

- **date**: `2026-12-24T09:48:28`
- **machine**: `datawolf`
- **os**: `Windows-10-10.0.26300-SP0`
- **cpu**: `11th Gen Intel(R) Core(TM) i7-11390H @ 3.40GHz`
- **cores_logical**: `8`
- **cpu_clock_mhz_current_max**: `3418/3418`
- **cpu_load_pct**: `36`
- **power_plan**: `Power Scheme GUID: 381b4222-f694-41f0-9685-ff5bb260df2e  (Balanced)`
- **thermal_zone**: `unavailable without admin: Access denied`
- **competing_processes**: `none`
- **rustc**: `rustc 1.97.1 (8bab26f4f 2026-07-14)`
- **julia**: `julia version 1.10.13`
- **cjc_commit**: `7f1810867008efcfbaddd7047bb5d339ed679af7`
- **cjc_crates_dirty**: `False`
- **cjc_thread_policy**: `fixed per row (CJC_BENCH_THREADS, adaptive off; CJC_BLAS_THREADS for Julia): 1 unless the row says otherwise`
- **build_profile**: `release, lto = true, codegen-units = 1 (same as root Cargo.toml:158-160); target x86_64 baseline (no target-cpu)`

- **competing processes at end**: `none`, CPU clock at end `3418/3418`

## Noise floor (A/A)

| case | when | median A/B | range | 95% CI of median | output bit-stable |
|---|---|---|---|---|---|
| sum_rust@1000000 | start | 1.067 | 1.003-1.251 | 1.020-1.127 | True |
| matmul_cjc@128 | start | 0.934 | 0.793-1.310 | 0.897-1.098 | True |
| sum_rust@1000000 | end | 1.041 | 0.976-1.093 | 0.992-1.082 | True |
| matmul_cjc@128 | end | 1.032 | 0.869-1.304 | 0.940-1.165 | True |

**Noise floor: ±31.0%** (worst A/A deviation from 1.0). A ratio counts as a difference only if its whole 95% interval lies outside 1 ± floor.

## CJC vs teachers (ratio = CJC time / teacher time; > 1 means CJC is slower)

| family | n | threads | CJC case | teacher | CJC median | teacher median | ratio median [range] | 95% CI | verdict | CJC allocs/call | bits = rust |
|---|---|---|---|---|---|---|---|---|---|---|---|
| fib | 18 | 1 | fib_lang_mir | rust | 3.275e-04 s | 8.303e-06 s | 36.73 [30.57-42.64] | 35.23-41.83 | CJC slower | 333 | yes |
| fib | 18 | 1 | fib_lang_mir | julia | 3.740e-04 s | 1.884e-05 s | 19.52 [14.25-30.10] | 17.99-26.46 | CJC slower | 333 | n/a |
| fib | 18 | 1 | fib_lang_eval | rust | 2.976e-02 s | 8.131e-06 s | 3411.35 [3130.61-4498.40] | 3383.32-3755.36 | CJC slower | 242527 | yes |

## Memory of one call (exact counts, no timing)

| case | n | allocations | bytes allocated | peak live bytes |
|---|---|---|---|---|
| arrw_lang_mir | 1000 | 1,291 | 325,585 | 105,506 |
| arrw_lang_mir | 2000 | 2,292 | 617,041 | 179,234 |
| arrw_lang_mir | 4000 | 4,293 | 1,199,953 | 326,690 |
| arrw_lang_eval | 4000 | 16,140 | 1,195,950 | 313,438 |
| arrw_rust | 4000 | 12 | 65,512 | 32,776 |
| tset_lang_mir | 1000 | 12,315 | 689,976 | 54,177 |
| tset_lang_mir | 2000 | 24,315 | 1,345,976 | 78,177 |
| tset_lang_mir | 4000 | 48,315 | 2,657,976 | 126,177 |
| tset_lang_eval | 4000 | 52,146 | 2,645,365 | 111,755 |
| chain_cjc | 1000000 | 19 | 24,000,248 | 24,000,192 |
| chain_rust | 1000000 | 1 | 8,000,000 | 8,000,000 |
| tape_cjc | 100000 | 1,859 | 163,274,558 | 83,236,942 |
| loop_lang_mir | 100000 | 303 | 28,583 | 16,781 |
| loop_lang_eval | 100000 | 300,090 | 313,578 | 13,547 |
| fib_lang_mir | 18 | 333 | 37,017 | 15,527 |
| fib_lang_eval | 18 | 242,527 | 29,951,164 | 72,959 |
| sum_cjc | 1000000 | 2 | 16 | 16 |
| dot_cjc | 1000000 | 3 | 24 | 8 |
| matmul_cjc | 256 | 109 | 1,110,894 | 1,110,040 |

## Known limits

- One Windows machine, one session; no CPU pinning (Windows has no `taskset` equivalent used here); turbo and SMT not controlled.
- No hardware temperature sensor is readable without admin rights; CPU clock current/max is recorded as a throttling proxy.
- Julia `dot` and `matmul` call OpenBLAS (the row's thread count); Julia `sum` is pairwise SIMD. Those are different algorithms from CJC's exact sums and fixed-tree matmul: the ratio measures the determinism tax plus implementation quality, not one alone.
- Rust teacher kernels are naive but idiomatic (what rustc/LLVM does with straightforward code under strict IEEE semantics); they are not BLAS.
- `sum_rust` and `dot_rust` are not order-invariant; CJC's are (sum) or partly (dot). Correctness differences are measured in `oracles/`, not here.
