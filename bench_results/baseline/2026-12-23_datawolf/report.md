# Baseline benchmark, 2026-12-23T16:56:23

Method: `bench/baseline/run.py` (jestyr-readiness A/A noise floor + cjc-ab-bench interleaved paired ratios). 7 interleaved rounds per pair, 1 session(s), alternating order; each sample is the in-process median of 9 batches (~50 ms each).

## Environment (start of run)

- **date**: `2026-12-23T16:56:23`
- **machine**: `datawolf`
- **os**: `Windows-10-10.0.26300-SP0`
- **cpu**: `11th Gen Intel(R) Core(TM) i7-11390H @ 3.40GHz`
- **cores_logical**: `8`
- **cpu_clock_mhz_current_max**: `3418/3418`
- **cpu_load_pct**: `40`
- **power_plan**: `Power Scheme GUID: 381b4222-f694-41f0-9685-ff5bb260df2e  (Balanced)`
- **thermal_zone**: `unavailable without admin: Access denied`
- **competing_processes**: `none`
- **rustc**: `rustc 1.97.1 (8bab26f4f 2026-07-14)`
- **julia**: `julia version 1.10.13`
- **cjc_commit**: `dc7ef1c924617ea61eef7a48e01ad9419e097943`
- **cjc_crates_dirty**: `False`
- **cjc_thread_policy**: `fixed per row (CJC_BENCH_THREADS, adaptive off; CJC_BLAS_THREADS for Julia): 1 unless the row says otherwise`
- **build_profile**: `release, lto = true, codegen-units = 1 (same as root Cargo.toml:158-160); target x86_64 baseline (no target-cpu)`

- **competing processes at end**: `none`, CPU clock at end `3418/3418`

## Noise floor (A/A)

| case | when | median A/B | range | 95% CI of median | output bit-stable |
|---|---|---|---|---|---|
| sum_rust@1000000 | start | 0.965 | 0.925-1.022 | 0.931-1.015 | True |
| matmul_cjc@128 | start | 1.013 | 0.931-1.179 | 0.969-1.048 | True |
| sum_rust@1000000 | end | 0.965 | 0.824-1.114 | 0.889-1.034 | True |
| matmul_cjc@128 | end | 1.028 | 0.871-1.126 | 0.941-1.039 | True |

**Noise floor: ±17.9%** (worst A/A deviation from 1.0). A ratio counts as a difference only if its whole 95% interval lies outside 1 ± floor.

## CJC vs teachers (ratio = CJC time / teacher time; > 1 means CJC is slower)

| family | n | threads | CJC case | teacher | CJC median | teacher median | ratio median [range] | 95% CI | verdict | CJC allocs/call | bits = rust |
|---|---|---|---|---|---|---|---|---|---|---|---|
| sum | 1000000 | 1 | sum_cjc | rust | 4.548e-03 s | 1.333e-03 s | 3.25 [2.91-3.96] | 3.08-3.92 | CJC slower | 2 | no |
| sum | 1000000 | 1 | sum_cjc | julia | 4.273e-03 s | 3.486e-04 s | 13.37 [8.06-19.30] | 12.15-18.38 | CJC slower | 2 | n/a |
| sum | 1000 | 1 | sum_cjc | rust | 4.090e-06 s | 1.139e-06 s | 3.96 [3.37-5.29] | 3.80-4.15 | CJC slower | 2 | no |
| sum | 1000 | 1 | sum_cjc | julia | 3.839e-06 s | 2.617e-07 s | 15.14 [9.75-18.91] | 12.83-17.59 | CJC slower | 2 | n/a |
| dot | 1000000 | 1 | dot_cjc | rust | 7.999e-03 s | 1.085e-03 s | 7.32 [6.39-8.29] | 7.01-7.37 | CJC slower | 5 | no |
| dot | 1000000 | 1 | dot_cjc | julia | 8.263e-03 s | 6.992e-04 s | 11.57 [9.55-12.65] | 11.36-12.60 | CJC slower | 5 | n/a |
| matmul | 32 | 1 | matmul_cjc | rust | 3.198e-06 s | 5.194e-05 s | 0.06 [0.05-0.09] | 0.06-0.07 | CJC faster | 8 | yes |
| matmul | 32 | 1 | matmul_cjc | julia | 3.469e-06 s | 1.213e-05 s | 0.28 [0.18-0.32] | 0.23-0.31 | CJC faster | 8 | n/a |
| matmul | 64 | 1 | matmul_cjc | rust | 3.854e-05 s | 3.517e-04 s | 0.12 [0.09-0.17] | 0.10-0.13 | CJC faster | 8 | yes |
| matmul | 64 | 1 | matmul_cjc | julia | 3.805e-05 s | 5.812e-05 s | 0.71 [0.53-0.87] | 0.60-0.85 | within noise | 8 | n/a |
| matmul | 128 | 1 | matmul_cjc | rust | 3.305e-04 s | 3.159e-03 s | 0.10 [0.07-0.11] | 0.09-0.11 | CJC faster | 8 | no |
| matmul | 128 | 1 | matmul_cjc | julia | 2.826e-04 s | 2.397e-04 s | 1.05 [0.91-1.33] | 1.00-1.20 | within noise | 8 | n/a |
| matmul | 256 | 1 | matmul_cjc | rust | 1.666e-03 s | 2.384e-02 s | 0.07 [0.06-0.08] | 0.07-0.07 | CJC faster | 30 | no |
| matmul | 256 | 1 | matmul_cjc | julia | 1.750e-03 s | 1.284e-03 s | 1.49 [1.22-2.32] | 1.36-1.58 | CJC slower | 30 | n/a |
| matmul | 512 | 1 | matmul_cjc | julia | 1.520e-02 s | 1.021e-02 s | 1.59 [1.08-1.96] | 1.33-1.91 | CJC slower | 46 | n/a |
| matmul | 512 | 4 | matmul_cjc | julia | 8.340e-03 s | 7.537e-03 s | 1.11 [0.91-1.35] | 1.03-1.25 | within noise | 79 | n/a |
| dot | 1000 | 1 | dot_cjc | rust | 8.654e-06 s | 1.958e-06 s | 4.62 [4.13-5.18] | 4.29-5.06 | CJC slower | 5 | no |
| dot | 1000 | 1 | dot_cjc | julia | 8.177e-06 s | 3.690e-07 s | 22.83 [18.17-32.66] | 20.63-24.52 | CJC slower | 5 | n/a |
| exp | 1000000 | 1 | exp_cjc | rust | 1.602e-02 s | 1.046e-02 s | 1.42 [1.34-2.03] | 1.40-1.55 | CJC slower | 1 | no |
| exp | 1000000 | 1 | exp_cjc | julia | 1.691e-02 s | 1.205e-02 s | 1.48 [1.35-1.64] | 1.46-1.61 | CJC slower | 1 | n/a |
| loop | 100000 | 1 | loop_lang_mir | rust | 4.888e-02 s | 1.482e-04 s | 316.98 [291.93-350.59] | 310.32-338.19 | CJC slower | 148 | yes |
| loop | 100000 | 1 | loop_lang_mir | julia | 4.708e-02 s | 1.606e-04 s | 300.54 [274.49-333.09] | 293.20-307.11 | CJC slower | 148 | n/a |
| loop | 100000 | 1 | loop_lang_eval | rust | 9.896e-02 s | 1.537e-04 s | 638.11 [584.61-723.12] | 592.28-701.77 | CJC slower | 300090 | yes |
| fib | 18 | 1 | fib_lang_mir | rust | 5.285e-03 s | 9.757e-06 s | 537.31 [460.27-619.88] | 503.13-606.74 | CJC slower | 8518 | yes |
| fib | 18 | 1 | fib_lang_mir | julia | 5.664e-03 s | 2.579e-05 s | 207.90 [177.17-275.35] | 200.24-252.91 | CJC slower | 8518 | n/a |
| fib | 18 | 1 | fib_lang_eval | rust | 4.321e-02 s | 1.024e-05 s | 4081.47 [3746.40-4275.68] | 3768.51-4191.86 | CJC slower | 242526 | yes |
| array write | 1000 | 1 | arrw_lang_mir | rust | 3.498e-02 s | 4.579e-06 s | 7536.54 [6810.25-8259.07] | 7175.70-8188.15 | CJC slower | 4286 | yes |
| array write | 1000 | 1 | arrw_lang_mir | julia | 1.653e-02 s | 2.192e-05 s | 786.13 [559.48-1287.71] | 667.79-853.80 | CJC slower | 4286 | n/a |
| array write | 4000 | 1 | arrw_lang_mir | rust | 2.892e-01 s | 7.854e-06 s | 36078.37 [34057.97-40780.17] | 35142.65-40427.84 | CJC slower | 16288 | yes |
| array write | 4000 | 1 | arrw_lang_mir | julia | 2.955e-01 s | 8.060e-05 s | 3246.52 [2614.22-3826.73] | 3142.17-3826.31 | CJC slower | 16288 | n/a |
| array write | 4000 | 1 | arrw_lang_eval | rust | 2.854e-01 s | 8.393e-06 s | 36023.18 [18504.99-41308.40] | 21372.86-39989.05 | CJC slower | 32140 | yes |
| tensor write | 4000 | 1 | tset_lang_mir | rust | 1.843e-02 s | 8.198e-06 s | 2309.92 [1883.43-2630.63] | 1944.70-2416.94 | CJC slower | 72310 | yes |
| chain a*b+c-d | 1000 | 1 | chain_cjc | rust | 3.428e-06 s | 6.389e-07 s | 5.23 [5.01-6.53] | 5.12-5.80 | CJC slower | 19 | yes |
| chain a*b+c-d | 1000 | 1 | chain_cjc | julia | 2.664e-06 s | 6.238e-06 s | 0.44 [0.28-0.64] | 0.40-0.52 | CJC faster | 19 | n/a |
| chain a*b+c-d | 1000000 | 1 | chain_cjc | rust | 1.116e-02 s | 3.880e-03 s | 2.88 [2.72-3.43] | 2.80-3.04 | CJC slower | 19 | yes |
| chain a*b+c-d | 1000000 | 1 | chain_cjc | julia | 1.010e-02 s | 3.466e-03 s | 2.86 [2.36-2.99] | 2.69-2.95 | CJC slower | 19 | n/a |

## Memory of one call (exact counts, no timing)

| case | n | allocations | bytes allocated | peak live bytes |
|---|---|---|---|---|
| arrw_lang_mir | 1000 | 4,286 | 72,365,847 | 177,403 |
| arrw_lang_mir | 2000 | 8,287 | 288,698,303 | 323,131 |
| arrw_lang_mir | 4000 | 16,288 | 1,153,363,215 | 614,587 |
| arrw_lang_eval | 4000 | 32,140 | 1,153,363,950 | 601,335 |
| arrw_rust | 4000 | 12 | 65,512 | 32,776 |
| tset_lang_mir | 1000 | 18,310 | 8,625,238 | 54,177 |
| tset_lang_mir | 2000 | 36,310 | 33,217,238 | 78,177 |
| tset_lang_mir | 4000 | 72,310 | 130,401,238 | 126,177 |
| tset_lang_eval | 4000 | 80,146 | 130,393,365 | 111,755 |
| chain_cjc | 1000000 | 19 | 24,000,248 | 24,000,192 |
| chain_rust | 1000000 | 1 | 8,000,000 | 8,000,000 |
| tape_cjc | 100000 | 1,859 | 163,274,558 | 83,236,942 |
| loop_lang_mir | 100000 | 148 | 12,751 | 10,712 |
| loop_lang_eval | 100000 | 300,090 | 313,578 | 13,547 |
| fib_lang_mir | 18 | 8,518 | 620,253 | 14,162 |
| fib_lang_eval | 18 | 242,526 | 29,950,945 | 73,190 |
| sum_cjc | 1000000 | 2 | 16 | 16 |
| dot_cjc | 1000000 | 5 | 16,000,024 | 16,000,000 |
| matmul_cjc | 256 | 109 | 1,110,894 | 1,110,040 |

## Known limits

- One Windows machine, one session; no CPU pinning (Windows has no `taskset` equivalent used here); turbo and SMT not controlled.
- No hardware temperature sensor is readable without admin rights; CPU clock current/max is recorded as a throttling proxy.
- Julia `dot` and `matmul` call OpenBLAS (the row's thread count); Julia `sum` is pairwise SIMD. Those are different algorithms from CJC's exact sums and fixed-tree matmul: the ratio measures the determinism tax plus implementation quality, not one alone.
- Rust teacher kernels are naive but idiomatic (what rustc/LLVM does with straightforward code under strict IEEE semantics); they are not BLAS.
- `sum_rust` and `dot_rust` are not order-invariant; CJC's are (sum) or partly (dot). Correctness differences are measured in `oracles/`, not here.
