# 0073: breeding test programs

- **Date:** 2026-12-25
- **Phase:** DAPP Phase 6, step 3 (`docs/program/PHASE6-DESIGN.md`)
- **Claims:** C-95
- **Tests:** `fuzz/difffuzz/tests/evolve.rs`, unit tests in `src/evolve.rs` and `src/mutate.rs`
- **Evidence:** `bench_results/phase6_fuzz/`

## Problem

The fuzzer writes every program from nothing. In Phase 2 it hardly ever found two of the 15 planted faults: `licm` (0 of 20 starts) and `cse` (1 of 20). Measured again on today's code
(`baseline_today.md`): 0 and 1 of 20. Both need several statements to line up, such as compute, overwrite, compute again. The plan was to breed programs: edit and combine earlier ones, starting from
those that did something rare.

## What was built

`cjc-difffuzz evolve`. No CJC crate changed, and `run` makes the same programs as before.

- **Edits** (`src/mutate.rs`): change an expression, take statements from another program, repeat, move, wrap in a loop. A repair pass then drops or replaces what no longer has a meaning, so a child is always a valid program.
- **Rare** (`src/evolve.rs`): every program shows kinds of behaviour, such as "a value is computed again after a write" or "this optimizer pass changed it". The archive keeps the smallest program of each kind; the rarest of eight drawn is the parent.
- **Child process** (`src/supervise.rs`): a program that crashes the process or takes over 60 s is reported, and the search goes on without it.

## Results

The search was frozen before this comparison. 20 starts of at most 4,000 programs, on seeds not used for tuning (`comparison.md`). Starts that found the fault, and the median number of programs:

| fault | generator | bred from rare | bred from any |
|---|---|---|---|
| `cse` | 4 | **20** (103) | **20** (239) |
| `licm` | 0 | **10** (3,978) | **14** (2,729) |
| `zero` | **19** (2,112) | 12 (2,880) | 16 (1,390) |
| `unroll` | 20 (376) | 20 (420) | 20 (320) |
| held back: `h_shadow` | 0 | 6 | 2 |
| held back: `h_outside` | 5 | 5 | 5 |
| held back: `h_read` | 0 | 0 | 0 |
| held back: `h_reuse` | 20 (934) | 18 (1,084) | 14 (2,595) |
| late: `h_sumaxis` (1,000 programs) | 6 | 5 | 4 |

The other 11 old faults, and the held-back `h_break` and `h_mod`, are found by the generator and by breeding from rare programs in 20 of 20 starts. Breeding needs more programs for ten of these 13 and as many for the three about threads.
No search raised a false alarm.

- **Breeding helps where statements must line up.** `cse` and `licm`: p below 0.001 (Fisher's exact test on the number of starts). But the search was tuned on these two.
- **On faults it had not seen, a gain is not shown.** `h_shadow` has p = 0.02, but that is one of seven faults compared, and with equal CPU time it is gone (below).
- **It is worse at `zero`** (p = 0.02), which needs one rare expression, not a pattern of statements.
- **Preferring rare programs is not shown to help.** No difference between the last two columns is beyond chance. The gain comes from the edits, not from the archive, which was the idea of this step.

**Cost.** A bred program takes 1.61 times the CPU time of a generated one, 1.41 times when bred from any (medians of 5 interleaved rounds; the generator against itself gave 1.08; `cost.txt`).
With equal CPU time instead of equal programs, 6,400 for the generator, it finds `cse` in 4 of 20 starts, `licm` in 0 and `h_shadow` in 2. So `cse` and `licm` stay clear, and `h_shadow` (6 against 2, p = 0.24) does not.

**Hunt.** 70,000 bred programs on the real code: no disagreement, crash or hang (`hunt.txt`). So nothing goes to Scholium from this step.

**What to use:** both searches. `run` is cheaper and better at rare expressions, `evolve` at rare sequences.

## What went wrong on the way

- **Three of my nine held-back faults were bad tests.** The generator found them 0 times in 80,000 programs, so I tried to trigger them by hand (`reach/`), before the breeding results existed. `h_axis` was in a function that programs never reach;
  `h_addzero` needs a float plus an integer literal, which the fuzzer never writes; `h_self` is blocked by another check of the optimizer (three attempts). They are left out. `h_sumaxis` replaces `h_axis` and was planted after the first results, with the search unchanged.
- **The first version found neither `cse` nor `licm`.** A repeated `let` kept its name, and the optimizer leaves names alone that are bound twice; and many edits changed values that never reached the result.
- **One to three edits per child made the search worse than the generator.** A generated program tests about a hundred new expressions, a small edit a few. With 8 to 32 it won (`tuning.md`). My first explanation, that keeping the smallest program was to blame, did not hold when tested.
- **One tuning comparison was void:** the switch was not in the build, so three settings ran the same code.

## Found, not changed

- `cse` renames only top-level variables. Inside functions the MIR has `VarLocal`, which `apply_cse_replacements_expr` (`crates/cjc-mir/src/optimize.rs`) leaves alone, so the merge saves nothing there. A lost speed-up, not a wrong result.

## Limits

- 20 starts per fault: only large differences show. 4,000 programs is one budget; a longer search may rank them differently.
- Seven fair unseen faults, all planted by me, most of them in the optimizer.
- The search depends on everything before it, so one program cannot be repeated alone, only the whole command.
- Windows only so far.
- Full suite: 13,032 passed, 0 failed, 125 ignored (`suite.txt`).

## Checks

34 planted mistakes, 33 caught (`planted_mistakes.txt`): 27 at first, 6 after I added checks. The last one is harmless: it lets edits write a known gap, but none ever arises, 0 in 218,771 operations.

## Interview version

**60 seconds.** "My fuzzer writes random programs and checks that five ways of running them agree. It kept missing optimizer bugs that need a pattern, like compute, overwrite, compute again. So I built a second search that edits earlier programs instead of starting over.
On one such bug it went from 4 of 20 attempts to 20 of 20, on another from 0 to 10. But I also ran two controls. Bugs I had hidden from myself showed no clear gain, and picking parents at random worked as well as my clever choice of rare ones.
So I kept the tool and dropped the claim that rarity is what makes it work."

**Why keep it if the main idea failed?** The edits do work on a class of bug the generator misses, and that class is where compilers break. It is an extra search, not a replacement: it is worse at another class.

**How did you make sure the test was fair?** I set some faults aside before writing the search, froze it, and ran each fault once. Three of them turned out to be impossible to trigger. I left them out before I saw the results of breeding, and said so.

**Why did more edits per child matter so much?** Each program costs about the same to check. One with a single change asks one new question, a fresh one asks a hundred. An edit has to pay for the program it reuses.
