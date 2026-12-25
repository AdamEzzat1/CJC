# Whole programs, `cjcl run --mir-opt`

2026-12-24, release, Windows 11, i7-11390H. Interleaved rounds, medians of paired ratios. `old/old` is the noise.
`bench_mini_t1` prints its own timings, so its output always differs.

```
chain_4.cjcl old    140 ms  shared layout/old 0.53  with in-place/old 0.36  old/old 1.04  rounds 20 same output True
chain_64.cjcl old    126 ms  shared layout/old 0.57  with in-place/old 0.43  old/old 1.02  rounds 23 same output True
chain_1000.cjcl old    149 ms  shared layout/old 0.65  with in-place/old 0.53  old/old 1.00  rounds 19 same output True
chain_100000.cjcl old    342 ms  shared layout/old 1.14  with in-place/old 0.36  old/old 1.11  rounds 9 same output True
chain_1000000.cjcl old    301 ms  shared layout/old 0.92  with in-place/old 0.84  old/old 0.94  rounds 9 same output True
examples/01_mlp_xor.cjcl                     old     99 ms  shared layout/old 0.82  with in-place/old 0.83  old/old 1.01  rounds 23 same output True
examples/07_physics_informed_ml.cjcl         old     59 ms  shared layout/old 0.92  with in-place/old 0.85  old/old 0.97  rounds 37 same output True
n_bench/results/generated/bench_mini_t1.cjcl old     86 ms  shared layout/old 0.98  with in-place/old 1.01  old/old 1.00  rounds 23 same output False
jupyter/examples/tfim_ground_state.cjcl      old     57 ms  shared layout/old 1.04  with in-place/old 0.89  old/old 1.00  rounds 37 same output True
demos/state_space_chess/demo.cjcl            old     51 ms  shared layout/old 1.01  with in-place/old 1.02  old/old 0.94  rounds 40 same output True
```

In-place alone, first prototype:

```
chain_4.cjcl old    502 ms  in-place/old 0.84  old/old 1.03  rounds 9 same output True
chain_64.cjcl old    368 ms  in-place/old 0.87  old/old 0.99  rounds 9 same output True
chain_1000.cjcl old    315 ms  in-place/old 0.82  old/old 0.86  rounds 9 same output True
chain_100000.cjcl old    840 ms  in-place/old 0.31  old/old 1.06  rounds 9 same output True
chain_1000000.cjcl old    626 ms  in-place/old 0.82  old/old 1.03  rounds 9 same output True
examples/01_mlp_xor.cjcl                     old    124 ms  in-place/old 0.92  old/old 0.99  rounds 20 same output True
examples/07_physics_informed_ml.cjcl         old     66 ms  in-place/old 0.96  old/old 1.05  rounds 31 same output True
n_bench/results/generated/bench_mini_t1.cjcl old    100 ms  in-place/old 1.00  old/old 1.05  rounds 24 same output False
jupyter/examples/tfim_ground_state.cjcl      old     54 ms  in-place/old 0.98  old/old 0.98  rounds 31 same output True
demos/state_space_chess/demo.cjcl            old     47 ms  in-place/old 0.95  old/old 0.96  rounds 31 same output True
```

Final code of step 5 against `749a2c9`:

```
chain_4.cjcl old    195 ms  new/old 0.39  old/old 0.97  rounds 25 same output True
chain_64.cjcl old    180 ms  new/old 0.40  old/old 1.00  rounds 27 same output True
chain_1000.cjcl old    202 ms  new/old 0.51  old/old 1.03  rounds 24 same output True
chain_100000.cjcl old    523 ms  new/old 0.23  old/old 1.00  rounds 11 same output True
chain_1000000.cjcl old    311 ms  new/old 0.64  old/old 0.98  rounds 15 same output True
examples/01_mlp_xor.cjcl                     old    130 ms  new/old 0.72  old/old 0.99  rounds 32 same output True
examples/07_physics_informed_ml.cjcl         old     74 ms  new/old 0.81  old/old 0.97  rounds 40 same output True
n_bench/results/generated/bench_mini_t1.cjcl old     73 ms  new/old 0.95  old/old 0.96  rounds 40 same output False
jupyter/examples/tfim_ground_state.cjcl      old     68 ms  new/old 0.89  old/old 1.03  rounds 40 same output True
demos/state_space_chess/demo.cjcl            old     42 ms  new/old 0.96  old/old 0.95  rounds 40 same output True
```
