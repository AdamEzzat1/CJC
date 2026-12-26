Profile `all`, 20 starts of at most 4000 programs, seeds from 200000000.
Median and range are programs until the first disagreement. A start without one counts as over the cap.

| Fault | Found | Median | Range |
|---|---|---|---|
| `none` | 0 of 20 | over 4000 | over 4000 to over 4000 |
| `cse` | 1 of 20 | over 4000 | 298 to over 4000 |
| `licm` | 0 of 20 | over 4000 | over 4000 to over 4000 |
| `early` | 20 of 20 | 20 | 5 to 56 |
| `noguard` | 20 of 20 | 14 | 1 to 120 |
| `unroll` | 20 of 20 | 607 | 69 to 3507 |
| `mod` | 20 of 20 | 62 | 5 to 288 |
| `zero` | 17 of 20 | 1290 | 20 to over 4000 |
| `stride` | 20 of 20 | 41 | 7 to 263 |
| `view` | 20 of 20 | 272 | 9 to 810 |
| `softview` | 20 of 20 | 373 | 80 to 1925 |
| `matmul` | 20 of 20 | 7 | 1 to 97 |
| `batch` | 20 of 20 | 35 | 2 to 141 |
| `sched_k` | 20 of 20 | 100 | 50 to 550 |
| `sched_order` | 20 of 20 | 100 | 50 to 550 |
| `sched_div` | 20 of 20 | 1150 | 50 to 4000 |
