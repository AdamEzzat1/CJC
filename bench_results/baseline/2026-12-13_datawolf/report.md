# Baseline benchmark, 2026-12-13T23:02:04

Method: `bench/baseline/run.py` (jestyr-readiness A/A noise floor + cjc-ab-bench interleaved paired ratios). 9 interleaved rounds per pair, alternating order; each sample is the in-process median of 9 batches (~50 ms each).

## Environment (start of run)

- **date**: `2026-12-13T23:02:04`
- **machine**: `datawolf`
- **os**: `Windows-10-10.0.26300-SP0`
- **cpu**: `11th Gen Intel(R) Core(TM) i7-11390H @ 3.40GHz`
- **cores_logical**: `8`
- **cpu_clock_mhz_current_max**: `3418/3418`
- **cpu_load_pct**: `7`
- **power_plan**: `Power Scheme GUID: 381b4222-f694-41f0-9685-ff5bb260df2e  (Balanced)`
- **thermal_zone**: `unavailable without admin: Access denied`
- **competing_processes**: `none`
- **rustc**: `rustc 1.97.1 (8bab26f4f 2026-07-14)`
- **julia**: `julia version 1.10.13`
- **cjc_commit**: `ebe9cf78dcc182c893e4aeda3a58fe32011cf1d0`
- **cjc_crates_dirty**: `False`
- **cjc_thread_policy**: `default RuntimePolicy (ThermalMode::Balanced = cores/2); no --threads flag. All sizes here except matmul 256 (parallel feature, Kahan row-parallel path) run single-threaded.`
- **build_profile**: `release, lto = true, codegen-units = 1 (same as root Cargo.toml:158-160); target x86_64 baseline (no target-cpu)`

- **competing processes at end**: `none`, CPU clock at end `3418/3418`

## Noise floor (A/A)

| case | when | median A/B | range | 95% CI of median | output bit-stable |
|---|---|---|---|---|---|
| sum_rust@1000000 | start | 1.050 | 0.824-1.234 | 0.890-1.161 | True |
| matmul_cjc@128 | start | 1.067 | 0.834-1.522 | 0.862-1.142 | True |
| sum_rust@1000000 | end | 0.999 | 0.874-1.223 | 0.929-1.097 | True |
| matmul_cjc@128 | end | 1.016 | 0.895-1.138 | 0.907-1.059 | True |

**Noise floor: ±52.2%** (worst A/A deviation from 1.0). A ratio counts as a difference only if its whole 95% interval lies outside 1 ± floor.

## CJC vs teachers (ratio = CJC time / teacher time; > 1 means CJC is slower)

| family | n | CJC case | teacher | CJC median | teacher median | ratio median [range] | 95% CI | verdict | CJC allocs/call | bits = rust |
|---|---|---|---|---|---|---|---|---|---|---|
| sum | 1000000 | sum_cjc | rust | 7.611e-03 s | 1.420e-03 s | 5.46 [4.65-7.36] | 4.75-6.49 | CJC slower | 1 | no |
| sum | 1000000 | sum_cjc | julia | 7.925e-03 s | 2.342e-04 s | 31.81 [22.24-36.96] | 25.89-34.61 | CJC slower | 1 | n/a |
| sum | 1000 | sum_cjc | rust | 6.521e-06 s | 1.256e-06 s | 5.01 [3.58-6.74] | 4.50-6.07 | CJC slower | 1 | no |
| sum | 1000 | sum_cjc | julia | 7.733e-06 s | 2.941e-07 s | 30.52 [13.08-70.09] | 18.75-34.52 | CJC slower | 1 | n/a |
| dot | 1000000 | dot_cjc | rust | 1.364e-02 s | 1.442e-03 s | 9.59 [7.35-11.77] | 8.76-10.66 | CJC slower | 6 | no |
| dot | 1000000 | dot_cjc | julia | 1.416e-02 s | 9.576e-04 s | 13.88 [12.41-20.17] | 12.73-16.32 | CJC slower | 6 | n/a |
| matmul | 32 | matmul_cjc | rust | 1.178e-04 s | 5.531e-05 s | 2.25 [1.80-2.73] | 2.13-2.61 | CJC slower | 10 | no |
| matmul | 32 | matmul_cjc | julia | 1.063e-04 s | 1.280e-05 s | 8.08 [7.07-11.06] | 7.61-9.70 | CJC slower | 10 | n/a |
| matmul | 64 | matmul_cjc | rust | 1.289e-04 s | 4.077e-04 s | 0.33 [0.24-0.46] | 0.28-0.37 | CJC faster | 10 | yes |
| matmul | 64 | matmul_cjc | julia | 1.381e-04 s | 5.634e-05 s | 2.69 [1.28-3.18] | 2.41-3.09 | CJC slower | 10 | n/a |
| matmul | 128 | matmul_cjc | rust | 9.544e-04 s | 3.077e-03 s | 0.31 [0.27-0.38] | 0.29-0.35 | CJC faster | 10 | yes |
| matmul | 128 | matmul_cjc | julia | 1.021e-03 s | 2.634e-04 s | 3.88 [2.91-5.08] | 3.16-4.79 | CJC slower | 10 | n/a |
| matmul | 256 | matmul_cjc | rust | 1.155e-02 s | 2.396e-02 s | 0.44 [0.41-0.61] | 0.42-0.53 | within noise | 111 | no |
| matmul | 256 | matmul_cjc | julia | 1.142e-02 s | 1.424e-03 s | 7.72 [6.76-12.87] | 6.94-11.87 | CJC slower | 111 | n/a |
| exp | 1000000 | exp_cjc | rust | 1.276e-02 s | 6.624e-03 s | 1.83 [1.40-2.55] | 1.52-1.96 | within noise | 1 | no |
| exp | 1000000 | exp_cjc | julia | 1.273e-02 s | 8.876e-03 s | 1.50 [1.11-1.79] | 1.16-1.71 | within noise | 1 | n/a |
| loop | 100000 | loop_lang_mir | rust | 3.881e-02 s | 1.436e-04 s | 267.86 [221.76-314.16] | 240.79-294.98 | CJC slower | 148 | yes |
| loop | 100000 | loop_lang_mir | julia | 3.879e-02 s | 1.490e-04 s | 265.82 [199.58-314.74] | 248.56-275.71 | CJC slower | 148 | n/a |
| loop | 100000 | loop_lang_eval | rust | 7.090e-02 s | 1.387e-04 s | 511.26 [323.19-575.61] | 435.20-572.36 | CJC slower | 300090 | yes |

## Known limits

- One Windows machine, one session; no CPU pinning (Windows has no `taskset` equivalent used here); turbo and SMT not controlled.
- No hardware temperature sensor is readable without admin rights; CPU clock current/max is recorded as a throttling proxy.
- Julia `dot` and `matmul` call OpenBLAS (1 thread); Julia `sum` is pairwise SIMD. Those are different algorithms from CJC's exact/Kahan paths: the ratio measures the determinism tax plus implementation quality, not one alone.
- Rust teacher kernels are naive but idiomatic (what rustc/LLVM does with straightforward code under strict IEEE semantics); they are not BLAS.
- `sum_rust` and `dot_rust` are not order-invariant; CJC's are (sum) or partly (dot). Correctness differences are measured in `oracles/`, not here.
