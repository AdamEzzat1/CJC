Final comparison, 2026-12-25. The search was frozen first (source hash and first seed: 4a9adb0d3b9f 5960496500). Faults: plant_faults.py.

## generator

Profile `all`, 20 starts of at most 4000 programs, seeds from 5960496500.
Median and range are programs until the first disagreement. A start without one counts as over the cap.

| Fault | Found | Median | Range |
|---|---|---|---|
| `none` | 0 of 20 | over 4000 | over 4000 to over 4000 |
| `cse` | 4 of 20 | over 4000 | 837 to over 4000 |
| `licm` | 0 of 20 | over 4000 | over 4000 to over 4000 |
| `early` | 20 of 20 | 8 | 1 to 90 |
| `noguard` | 20 of 20 | 15 | 2 to 99 |
| `unroll` | 20 of 20 | 376 | 3 to 1734 |
| `mod` | 20 of 20 | 41 | 1 to 251 |
| `zero` | 19 of 20 | 2112 | 82 to over 4000 |
| `stride` | 20 of 20 | 39 | 4 to 314 |
| `view` | 20 of 20 | 394 | 49 to 1857 |
| `softview` | 20 of 20 | 326 | 4 to 2771 |
| `matmul` | 20 of 20 | 17 | 1 to 43 |
| `batch` | 20 of 20 | 29 | 3 to 182 |
| `sched_k` | 20 of 20 | 150 | 50 to 650 |
| `sched_order` | 20 of 20 | 150 | 100 to 1150 |
| `sched_div` | 20 of 20 | 600 | 50 to 3400 |
| `h_shadow` | 0 of 20 | over 4000 | over 4000 to over 4000 |
| `h_self` | 0 of 20 | over 4000 | over 4000 to over 4000 |
| `h_outside` | 5 of 20 | over 4000 | 278 to over 4000 |
| `h_read` | 0 of 20 | over 4000 | over 4000 to over 4000 |
| `h_break` | 20 of 20 | 5 | 1 to 16 |
| `h_mod` | 20 of 20 | 53 | 2 to 238 |
| `h_addzero` | 0 of 20 | over 4000 | over 4000 to over 4000 |
| `h_reuse` | 20 of 20 | 934 | 74 to 3633 |
| `h_axis` | 0 of 20 | over 4000 | over 4000 to over 4000 |

## rare

Search `evolve --guide rare`, 20 starts of at most 4000 programs, seeds from 5960496500.
Median and range are programs until the first disagreement. A start without one counts as over the cap.

| Fault | Found | Median | Range |
|---|---|---|---|
| `none` | 0 of 20 | over 4000 | over 4000 to over 4000 |
| `cse` | 20 of 20 | 103 | 34 to 711 |
| `licm` | 10 of 20 | 3978 | 838 to over 4000 |
| `early` | 20 of 20 | 47 | 1 to 286 |
| `noguard` | 20 of 20 | 32 | 2 to 266 |
| `unroll` | 20 of 20 | 420 | 2 to 2525 |
| `mod` | 20 of 20 | 77 | 1 to 815 |
| `zero` | 12 of 20 | 2880 | 91 to over 4000 |
| `stride` | 20 of 20 | 58 | 6 to 504 |
| `view` | 20 of 20 | 426 | 52 to 2498 |
| `softview` | 20 of 20 | 495 | 70 to 2214 |
| `matmul` | 20 of 20 | 25 | 1 to 81 |
| `batch` | 20 of 20 | 79 | 3 to 307 |
| `sched_k` | 20 of 20 | 150 | 50 to 650 |
| `sched_order` | 20 of 20 | 150 | 100 to 1150 |
| `sched_div` | 20 of 20 | 600 | 50 to 3400 |
| `h_shadow` | 6 of 20 | over 4000 | 112 to over 4000 |
| `h_self` | 0 of 20 | over 4000 | over 4000 to over 4000 |
| `h_outside` | 5 of 20 | over 4000 | 397 to over 4000 |
| `h_read` | 0 of 20 | over 4000 | over 4000 to over 4000 |
| `h_break` | 20 of 20 | 7 | 1 to 31 |
| `h_mod` | 20 of 20 | 66 | 2 to 456 |
| `h_addzero` | 0 of 20 | over 4000 | over 4000 to over 4000 |
| `h_reuse` | 18 of 20 | 1084 | 74 to over 4000 |
| `h_axis` | 0 of 20 | over 4000 | over 4000 to over 4000 |

## any

Search `evolve --guide any`, 20 starts of at most 4000 programs, seeds from 5960496500.
Median and range are programs until the first disagreement. A start without one counts as over the cap.

| Fault | Found | Median | Range |
|---|---|---|---|
| `none` | 0 of 20 | over 4000 | over 4000 to over 4000 |
| `cse` | 20 of 20 | 239 | 9 to 1834 |
| `licm` | 14 of 20 | 2729 | 173 to over 4000 |
| `zero` | 16 of 20 | 1390 | 358 to over 4000 |
| `unroll` | 20 of 20 | 320 | 56 to 3039 |
| `h_shadow` | 2 of 20 | over 4000 | 1560 to over 4000 |
| `h_outside` | 5 of 20 | over 4000 | 426 to over 4000 |
| `h_read` | 0 of 20 | over 4000 | over 4000 to over 4000 |
| `h_reuse` | 14 of 20 | 2595 | 469 to over 4000 |

# h_sumaxis, added after these results, same frozen search

Search `evolve --guide none`, 20 starts of at most 1000 programs, seeds from 5960496500.
Median and range are programs until the first disagreement. A start without one counts as over the cap.

| Fault | Found | Median | Range |
|---|---|---|---|
| `none` | 0 of 20 | over 1000 | over 1000 to over 1000 |
| `h_sumaxis` | 6 of 20 | over 1000 | 18 to over 1000 |

Search `evolve --guide rare`, 20 starts of at most 1000 programs, seeds from 5960496500.
Median and range are programs until the first disagreement. A start without one counts as over the cap.

| Fault | Found | Median | Range |
|---|---|---|---|
| `none` | 0 of 20 | over 1000 | over 1000 to over 1000 |
| `h_sumaxis` | 5 of 20 | over 1000 | 18 to over 1000 |

Search `evolve --guide any`, 20 starts of at most 1000 programs, seeds from 5960496500.
Median and range are programs until the first disagreement. A start without one counts as over the cap.

| Fault | Found | Median | Range |
|---|---|---|---|
| `none` | 0 of 20 | over 1000 | over 1000 to over 1000 |
| `h_sumaxis` | 4 of 20 | over 1000 | 554 to over 1000 |

# The generator with the CPU time of breeding (1.6 times the programs, cost.txt)

Profile `all`, 20 starts of at most 6400 programs, seeds from 5960496500.
Median and range are programs until the first disagreement. A start without one counts as over the cap.

| Fault | Found | Median | Range |
|---|---|---|---|
| `none` | 0 of 20 | over 6400 | over 6400 to over 6400 |
| `cse` | 4 of 20 | over 6400 | 1002 to over 6400 |
| `licm` | 0 of 20 | over 6400 | over 6400 to over 6400 |
| `h_shadow` | 2 of 20 | over 6400 | 2210 to over 6400 |
