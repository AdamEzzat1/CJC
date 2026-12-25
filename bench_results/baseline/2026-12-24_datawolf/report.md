# Baseline benchmark, 2026-12-24T16:49:52

Method: `bench/baseline/run.py` (jestyr-readiness A/A noise floor + cjc-ab-bench interleaved paired ratios). 7 interleaved rounds per pair, 1 session(s), alternating order; each sample is the in-process median of 9 batches (~50 ms each).

## Environment (start of run)

- **date**: `2026-12-24T16:49:52`
- **machine**: `datawolf`
- **os**: `Windows-10-10.0.26300-SP0`
- **cpu**: `11th Gen Intel(R) Core(TM) i7-11390H @ 3.40GHz`
- **cores_logical**: `8`
- **cpu_clock_mhz_current_max**: `3418/3418`
- **cpu_load_pct**: `57`
- **power_plan**: `Power Scheme GUID: 381b4222-f694-41f0-9685-ff5bb260df2e  (Balanced)`
- **thermal_zone**: `unavailable without admin: Access denied`
- **competing_processes**: `none`
- **rustc**: `rustc 1.97.1 (8bab26f4f 2026-07-14)`
- **julia**: `julia version 1.10.13`
- **cjc_commit**: `9b270494df52c68a022a906e97bfb1002d07c5ae`
- **cjc_crates_dirty**: `False`
- **cjc_thread_policy**: `fixed per row (CJC_BENCH_THREADS, adaptive off; CJC_BLAS_THREADS for Julia): 1 unless the row says otherwise`
- **build_profile**: `release, lto = true, codegen-units = 1 (same as root Cargo.toml:158-160); target x86_64 baseline (no target-cpu)`

- **competing processes at end**: `none`, CPU clock at end `3418/3418`

## Noise floor (A/A)

| case | when | median A/B | range | 95% CI of median | output bit-stable |
|---|---|---|---|---|---|
| sum_rust@1000000 | start | 1.044 | 0.920-1.161 | 1.027-1.157 | True |
| matmul_cjc@128 | start | 0.968 | 0.905-1.247 | 0.906-1.019 | True |
| sum_rust@1000000 | end | 0.987 | 0.830-1.127 | 0.863-1.090 | True |
| matmul_cjc@128 | end | 1.229 | 0.999-1.446 | 1.007-1.289 | True |

**Noise floor: ±44.6%** (worst A/A deviation from 1.0). A ratio counts as a difference only if its whole 95% interval lies outside 1 ± floor.

## CJC vs teachers (ratio = CJC time / teacher time; > 1 means CJC is slower)

| family | n | threads | CJC case | teacher | CJC median | teacher median | ratio median [range] | 95% CI | verdict | CJC allocs/call | bits = rust |
|---|---|---|---|---|---|---|---|---|---|---|---|
| sum | 1000000 | 1 | sum_cjc | rust | 4.583e-03 s | 1.124e-03 s | 3.72 [2.96-4.22] | 3.63-4.08 | CJC slower | 1 | no |
| sum | 1000000 | 1 | sum_cjc | julia | 4.523e-03 s | 2.527e-04 s | 16.52 [11.71-21.41] | 12.75-20.95 | CJC slower | 1 | n/a |
| sum | 1000 | 1 | sum_cjc | rust | 5.234e-06 s | 1.431e-06 s | 3.55 [2.28-4.84] | 3.10-4.52 | CJC slower | 1 | no |
| sum | 1000 | 1 | sum_cjc | julia | 4.619e-06 s | 2.903e-07 s | 19.36 [8.16-24.82] | 15.34-21.01 | CJC slower | 1 | n/a |
| dot | 1000000 | 1 | dot_cjc | rust | 5.415e-03 s | 1.511e-03 s | 3.66 [3.49-5.44] | 3.58-4.73 | CJC slower | 1 | no |
| dot | 1000000 | 1 | dot_cjc | julia | 5.794e-03 s | 1.010e-03 s | 5.50 [5.21-8.56] | 5.39-6.54 | CJC slower | 1 | n/a |
| matmul | 32 | 1 | matmul_cjc | rust | 3.198e-06 s | 6.165e-05 s | 0.06 [0.04-0.11] | 0.05-0.08 | CJC faster | 5 | yes |
| matmul | 32 | 1 | matmul_cjc | julia | 3.127e-06 s | 1.499e-05 s | 0.23 [0.15-0.31] | 0.18-0.26 | CJC faster | 5 | n/a |
| matmul | 64 | 1 | matmul_cjc | rust | 4.097e-05 s | 4.329e-04 s | 0.10 [0.08-0.12] | 0.09-0.12 | CJC faster | 5 | yes |
| matmul | 64 | 1 | matmul_cjc | julia | 4.402e-05 s | 6.452e-05 s | 0.74 [0.51-0.83] | 0.65-0.83 | within noise | 5 | n/a |
| matmul | 128 | 1 | matmul_cjc | rust | 3.201e-04 s | 3.064e-03 s | 0.11 [0.09-0.12] | 0.10-0.11 | CJC faster | 5 | no |
| matmul | 128 | 1 | matmul_cjc | julia | 2.984e-04 s | 2.515e-04 s | 1.16 [0.88-1.45] | 1.08-1.39 | within noise | 5 | n/a |
| matmul | 256 | 1 | matmul_cjc | rust | 1.894e-03 s | 2.577e-02 s | 0.08 [0.07-0.10] | 0.07-0.08 | CJC faster | 27 | no |
| matmul | 256 | 1 | matmul_cjc | julia | 1.848e-03 s | 1.448e-03 s | 1.26 [1.05-1.86] | 1.17-1.41 | within noise | 27 | n/a |
| matmul | 512 | 1 | matmul_cjc | julia | 1.405e-02 s | 8.934e-03 s | 1.54 [1.18-2.04] | 1.28-1.64 | within noise | 43 | n/a |
| matmul | 512 | 4 | matmul_cjc | julia | 5.579e-03 s | 5.458e-03 s | 1.00 [0.77-1.20] | 0.84-1.10 | within noise | 76 | n/a |
| dot | 1000 | 1 | dot_cjc | rust | 4.391e-06 s | 1.448e-06 s | 3.34 [2.42-6.35] | 2.74-5.86 | CJC slower | 1 | no |
| dot | 1000 | 1 | dot_cjc | julia | 4.827e-06 s | 2.637e-07 s | 19.57 [10.44-35.52] | 16.22-28.03 | CJC slower | 1 | n/a |
| exp | 1000000 | 1 | exp_cjc | rust | 1.429e-02 s | 8.584e-03 s | 1.56 [1.40-2.35] | 1.47-1.96 | CJC slower | 1 | no |
| exp | 1000000 | 1 | exp_cjc | julia | 1.229e-02 s | 8.855e-03 s | 1.49 [1.28-1.83] | 1.31-1.66 | within noise | 1 | n/a |
| loop | 100000 | 1 | loop_lang_mir | rust | 2.890e-03 s | 1.461e-04 s | 19.48 [15.21-21.36] | 18.94-20.96 | CJC slower | 303 | yes |
| loop | 100000 | 1 | loop_lang_mir | julia | 2.986e-03 s | 1.812e-04 s | 17.13 [15.40-21.64] | 15.67-20.32 | CJC slower | 303 | n/a |
| loop | 100000 | 1 | loop_lang_eval | rust | 8.931e-02 s | 1.627e-04 s | 562.08 [513.83-727.45] | 537.87-631.52 | CJC slower | 300090 | yes |
| fib | 18 | 1 | fib_lang_mir | rust | 3.574e-04 s | 8.904e-06 s | 41.59 [33.15-104.83] | 37.04-58.36 | CJC slower | 333 | yes |
| fib | 18 | 1 | fib_lang_mir | julia | 3.460e-04 s | 1.842e-05 s | 18.22 [13.36-22.50] | 14.68-21.57 | CJC slower | 333 | n/a |
| fib | 18 | 1 | fib_lang_eval | rust | 3.052e-02 s | 9.382e-06 s | 3877.71 [2964.36-5619.05] | 2974.60-4298.69 | CJC slower | 242527 | yes |
| array write | 1000 | 1 | arrw_lang_mir | rust | 9.635e-04 s | 2.325e-06 s | 402.90 [305.73-508.78] | 334.85-414.29 | CJC slower | 1291 | yes |
| array write | 1000 | 1 | arrw_lang_mir | julia | 6.935e-04 s | 2.074e-05 s | 39.36 [23.82-69.08] | 31.54-50.82 | CJC slower | 1291 | n/a |
| array write | 4000 | 1 | arrw_lang_mir | rust | 4.142e-03 s | 7.825e-06 s | 634.04 [337.30-878.67] | 467.57-830.15 | CJC slower | 4293 | yes |
| array write | 4000 | 1 | arrw_lang_mir | julia | 3.463e-03 s | 8.048e-05 s | 43.36 [31.24-64.70] | 38.31-47.60 | CJC slower | 4293 | n/a |
| array write | 4000 | 1 | arrw_lang_eval | rust | 5.365e-03 s | 5.752e-06 s | 1012.40 [888.62-1131.02] | 938.37-1048.75 | CJC slower | 16140 | yes |
| tensor write | 4000 | 1 | tset_lang_mir | rust | 6.673e-03 s | 5.377e-06 s | 1241.03 [617.90-1820.60] | 818.02-1818.73 | CJC slower | 36306 | yes |
| chain a*b+c-d | 1000 | 1 | chain_cjc | rust | 1.546e-06 s | 5.038e-07 s | 3.73 [2.55-5.46] | 3.03-3.86 | CJC slower | 7 | yes |
| chain a*b+c-d | 1000 | 1 | chain_cjc | julia | 1.607e-06 s | 5.600e-06 s | 0.32 [0.18-0.71] | 0.25-0.41 | CJC faster | 7 | n/a |
| chain a*b+c-d | 1000000 | 1 | chain_cjc | rust | 1.209e-02 s | 3.772e-03 s | 3.05 [2.61-3.78] | 2.62-3.67 | CJC slower | 7 | yes |
| chain a*b+c-d | 1000000 | 1 | chain_cjc | julia | 1.150e-02 s | 4.495e-03 s | 2.56 [2.29-2.80] | 2.30-2.71 | CJC slower | 7 | n/a |

## Memory of one call (exact counts, no timing)

| case | n | allocations | bytes allocated | peak live bytes |
|---|---|---|---|---|
| arrw_lang_mir | 1000 | 1,291 | 325,585 | 105,506 |
| arrw_lang_mir | 2000 | 2,292 | 617,041 | 179,234 |
| arrw_lang_mir | 4000 | 4,293 | 1,199,953 | 326,690 |
| arrw_lang_eval | 4000 | 16,140 | 1,195,950 | 313,438 |
| arrw_rust | 4000 | 12 | 65,512 | 32,776 |
| tset_lang_mir | 1000 | 9,306 | 649,912 | 38,817 |
| tset_lang_mir | 2000 | 18,306 | 1,265,912 | 46,817 |
| tset_lang_mir | 4000 | 36,306 | 2,497,912 | 62,817 |
| tset_lang_eval | 4000 | 40,137 | 2,485,301 | 49,469 |
| chain_cjc | 1000000 | 7 | 24,000,152 | 24,000,144 |
| chain_rust | 1000000 | 1 | 8,000,000 | 8,000,000 |
| tape_cjc | 100000 | 845 | 163,263,246 | 83,234,542 |
| loop_lang_mir | 100000 | 303 | 28,583 | 16,781 |
| loop_lang_eval | 100000 | 300,090 | 313,578 | 13,547 |
| fib_lang_mir | 18 | 333 | 37,017 | 15,527 |
| fib_lang_eval | 18 | 242,527 | 29,951,164 | 72,959 |
| sum_cjc | 1000000 | 1 | 8 | 8 |
| dot_cjc | 1000000 | 1 | 8 | 8 |
| matmul_cjc | 256 | 106 | 1,110,878 | 1,110,072 |

## Known limits

- One Windows machine, one session; no CPU pinning (Windows has no `taskset` equivalent used here); turbo and SMT not controlled.
- No hardware temperature sensor is readable without admin rights; CPU clock current/max is recorded as a throttling proxy.
- Julia `dot` and `matmul` call OpenBLAS (the row's thread count); Julia `sum` is pairwise SIMD. Those are different algorithms from CJC's exact sums and fixed-tree matmul: the ratio measures the determinism tax plus implementation quality, not one alone.
- Rust teacher kernels are naive but idiomatic (what rustc/LLVM does with straightforward code under strict IEEE semantics); they are not BLAS.
- `sum_rust` and `dot_rust` are not order-invariant; CJC's are (sum) or partly (dot). Correctness differences are measured in `oracles/`, not here.
