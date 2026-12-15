# Oracle report, 2026-12-13

Machine: `datawolf`, Windows-10-10.0.26300-SP0, Intel64 Family 6 Model 140 Stepping 2, GenuineIntel

CJC: `{"cjcl": "cjcl 0.1.11", "commit": "ebe9cf7", "crates_dirty": false, "cjcl_path": "C:/Users/adame/CJC/.claude/worktrees/cjc-lang-dapp-v2-acea01/target/release/cjc.exe", "python": "3.11.3"}`

Teacher versions seen:

- **jax**: `{"backend": "cpu", "jax": "0.4.35", "python": "3.11.3"}`
- **julia**: `{"ForwardDiff": "1.5.0", "JSON3": "1.14.4", "julia": "1.10.13", "threads": 1}`
- **mpmath**: `{"mpmath": "1.3.0", "python": "3.11.3"}`
- **numpy**: `{"numpy": "2.2.6", "python": "3.11.3"}`
- **r**: `{"R": "4.4.0", "dplyr": "1.2.1", "jsonlite": "2.0.0", "stringr": "1.6.0"}`
- **torch**: `{"deterministic_algorithms": false, "python": "3.11.3", "torch": "2.9.1+cpu"}`

**Note:** `higham_pass_line` is undecided; every participant is judged against the textbook bound (1.0).

## Executor parity (blocking)

cjc-eval and cjc-mir-exec agree on every case that ran.

## Results

Max ulp error against the mpmath double-double reference (lower is better), or agreement with the spec teacher.

| case | tol | cjc | julia | numpy | torch | jax | r |
|---|---|---|---|---|---|---|---|
| broadcast-3x1-1x4 | spec | agree | agree | agree | agree | agree |  |
| broadcast-incompatible | spec | agree | agree | agree | agree | agree |  |
| broadcast-rank-1-1x3 | spec | agree | agree | agree | agree | agree |  |
| dot-illcond-001 | higham<= 1.0 | 0.0471 ulp / 2.4e-18 bnd | 2.25e+15 ulp / 0.11 bnd | 2.25e+15 ulp / 0.11 bnd | 0.0471 ulp / 2.4e-18 bnd | 2.25e+15 ulp / 0.11 bnd |  |
| exp-edge | 1.0 | 0.674 | 0.326 | 0.326 | 0.326 | 0.326 |  |
| expm1-edge | 1.0 | 0.426 | 0.426 | 0.988 | 0.426 | 0.591 |  |
| log1p-edge | 1.0 | 0.289 | 0.289 | 0.289 | 0.289 | 0.289 |  |
| matmul-8x40x16 | higham<= 1.0 | 19.1 ulp / 0.0094 bnd | 21.7 ulp / 0.034 bnd | 21.7 ulp / 0.034 bnd | 21.7 ulp / 0.034 bnd | 52.7 ulp / 0.044 bnd |  |
| mean-skipna-001 | 0.5 | not-measured | 0 | 0 |  |  | 0 |
| sigmoid-grad-tail | 4.0 | **OUTSIDE** 5.51e+15 | 0.945 |  | **OUTSIDE** 5.51e+15 | **OUTSIDE** 5.51e+15 |  |
| sin-argreduction | 1.0 | 0.222 | 0.222 | 0.222 | 0.222 | 0.222 |  |
| str-len-unicode | spec | DISAGREE | agree | agree |  |  | agree |
| sum-cancel-001 | 0.5 | 0 | **OUTSIDE** 2.25e+15 | **OUTSIDE** 2.25e+15 | **OUTSIDE** 2.25e+15 | 0 | 0 |
| sum-scholium-job0004 | 0.5 | 0 | **OUTSIDE** 1 | **OUTSIDE** 1 | **OUTSIDE** 1 | **OUTSIDE** 1 | 0 |
| sum-uniform-1000 | 0.5 | 0.5 | **OUTSIDE** 4.5 | **OUTSIDE** 1.5 | **OUTSIDE** 2.5 | **OUTSIDE** 2.5 | 0.5 |
| tanh-edge | 2.0 | 0.435 | 0.435 | 0.565 | 0.605 | 0.435 |  |
| tanh-grad-tail | 4.0 | **OUTSIDE** 5.51e+15 | 1.21 |  | **OUTSIDE** 5.51e+15 | **OUTSIDE** 5.51e+15 |  |

## Details

- `mean-skipna-001` / cjc: not-measured op mean_skipna 
- `sigmoid-grad-tail` / torch: OUTSIDE  [0.115, 0.638, 0.0, 0.055, 178866730.638, 5514679113423396.0]
- `sigmoid-grad-tail` / jax: OUTSIDE  [0.115, 0.638, 0.0, 0.055, 178866730.638, 5514679113423396.0]
- `sigmoid-grad-tail` / cjc: OUTSIDE  [0.885, 0.638, 0.0, 0.055, 178866730.638, 5514679113423396.0]
- `str-len-unicode` / cjc: DISAGREE got [3, 2, 3, 4, 6, 0] shape [6], spec [3, 1, 2, 1, 2, 0] shape [6] 
- `sum-cancel-001` / julia: OUTSIDE  [2251799813685248.0]
- `sum-cancel-001` / numpy: OUTSIDE  [2251799813685248.0]
- `sum-cancel-001` / torch: OUTSIDE  [2251799813685248.0]
- `sum-scholium-job0004` / julia: OUTSIDE  [1.0]
- `sum-scholium-job0004` / numpy: OUTSIDE  [1.0]
- `sum-scholium-job0004` / torch: OUTSIDE  [1.0]
- `sum-scholium-job0004` / jax: OUTSIDE  [1.0]
- `sum-uniform-1000` / julia: OUTSIDE  [4.5]
- `sum-uniform-1000` / numpy: OUTSIDE  [1.5]
- `sum-uniform-1000` / torch: OUTSIDE  [2.5]
- `sum-uniform-1000` / jax: OUTSIDE  [2.5]
- `tanh-grad-tail` / torch: OUTSIDE  [5514679113423396.0, 1.209, 0.0, 1.209, 5514679113423396.0]
- `tanh-grad-tail` / jax: OUTSIDE  [5514679113423396.0, 1.209, 0.0, 1.209, 5514679113423396.0]
- `tanh-grad-tail` / cjc: OUTSIDE  [5514679113423396.0, 1.209, 0.0, 1.209, 5514679113423396.0]
