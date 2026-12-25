# Baseline benchmark, 2026-12-23T17:08:36

Method: `bench/baseline/run.py` (jestyr-readiness A/A noise floor + cjc-ab-bench interleaved paired ratios). 7 interleaved rounds per pair, 1 session(s), alternating order; each sample is the in-process median of 9 batches (~50 ms each).

## Environment (start of run)

- **date**: `2026-12-23T17:08:36`
- **machine**: `datawolf`
- **os**: `Windows-10-10.0.26300-SP0`
- **cpu**: `11th Gen Intel(R) Core(TM) i7-11390H @ 3.40GHz`
- **cores_logical**: `8`
- **cpu_clock_mhz_current_max**: `3418/3418`
- **cpu_load_pct**: `35`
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
| sum_rust@1000000 | start | 1.012 | 0.957-1.165 | 0.975-1.094 | True |
| matmul_cjc@128 | start | 0.945 | 0.869-1.072 | 0.903-1.024 | True |
| sum_rust@1000000 | end | 0.998 | 0.900-1.081 | 0.930-1.076 | True |
| matmul_cjc@128 | end | 1.069 | 0.867-1.105 | 0.924-1.093 | True |

**Noise floor: ±16.5%** (worst A/A deviation from 1.0). A ratio counts as a difference only if its whole 95% interval lies outside 1 ± floor.

## CJC vs teachers (ratio = CJC time / teacher time; > 1 means CJC is slower)

| family | n | threads | CJC case | teacher | CJC median | teacher median | ratio median [range] | 95% CI | verdict | CJC allocs/call | bits = rust |
|---|---|---|---|---|---|---|---|---|---|---|---|
| chain a*b+c-d | 1000 | 1 | chain_cjc | rust | 2.698e-06 s | 5.328e-07 s | 5.58 [4.24-6.17] | 4.51-5.86 | CJC slower | 19 | yes |
| chain a*b+c-d | 1000 | 1 | chain_cjc | julia | 3.418e-06 s | 5.931e-06 s | 0.62 [0.43-0.80] | 0.45-0.70 | CJC faster | 19 | n/a |
| chain a*b+c-d | 1000000 | 1 | chain_cjc | rust | 1.288e-02 s | 5.123e-03 s | 2.73 [2.41-3.03] | 2.64-2.95 | CJC slower | 19 | yes |
| chain a*b+c-d | 1000000 | 1 | chain_cjc | julia | 1.125e-02 s | 4.115e-03 s | 2.93 [2.64-3.20] | 2.69-3.17 | CJC slower | 19 | n/a |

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
