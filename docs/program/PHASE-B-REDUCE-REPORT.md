# Phase B, library 1: closing report for `cjc-reduce`

- **Branch:** `claude/cjc-reduce`, draft pull request 24. Steps: R1 `e5119a5`, R2 `a5e0d50`, R3 `12fd4cc`, checker fix `a141be0`; R4 comes with this report.
- **Date:** 2026-12-31
- **Format:** ecosystem prompt, "Reporting format". Design: `REDUCE-DESIGN.md`.

## 1. What changed

1. **`mean` of an array uses the exact sum, and counters in the accumulators cannot wrap** (R1). This changes results: `mean` can differ in the last digits, and an infinity is no longer forgotten after 2^32 values.
2. **A library with four functions**, `lib/reduce`, with its evidence (R2).
3. **Two of them are proved in Lean**, about models of the code (R3).
4. **`cjcl pkg verify --write` no longer renews a proof by itself** after a change of the runtime (checker fix).
5. **A trial of Kani on the real Rust function `add`** (R4). It proves all calls but one rare kind. You decided to keep it, as a CI job.

## 2. Trust table

| Function | Level | Certificates | Code hash |
|---|---|---|---|
| `sum_exact` | **Proven-Model** | parity, replay, tests, lean_sum | `b2b0cc564e13` |
| `reduce_tree` | **Proven-Model** | parity, replay, tests, lean_tree | `36ee1b26823c` |
| `mean_exact` | Tested | parity, replay, tests | `52035ab3d916` |
| `sum_tree` | Tested | parity, replay, tests | `dc75eb1716ef` |

The certificate files (first 12 digits of SHA-256): parity `19865024639f`, replay `56266fd31359`, tests `0b1626f70328`, lean_sum `3d30029de227`, lean_tree `f4a37a0706fb`.

| Function | Scope, in short | Assumptions |
|---|---|---|
| `sum_exact` | the exact sum, rounded once to the nearest float; the order does not matter | an array of Float and Int; at most 2^100 values; every Int at most 2^53 in size |
| `reduce_tree` | a tree whose shape depends only on the number of values | `f` gives the same result for the same arguments |
| `mean_exact` | `sum_exact` divided by the number; two roundings, so not always the float nearest to the true mean | as for `sum_exact`, without the limit on the number |
| `sum_tree` | the bits of a `matmul` entry; rounds at every step and depends on the order | an array, or a tensor with one dimension, of numbers |

The full texts are in `lib/reduce/cjc.toml`.

**Nothing is Proven-Code.** No machine compared the whole Rust code with the model.

## 3. Verification

- `cjcl pkg verify --no-cache lib/reduce`: 5 of 5 certificates pass, 4 functions, 0 worth less than declared. `lib/bastion`: 56 functions, 0 worth less.
- **Replay:** 85 lines, equal to the recorded ones, in every executor and with 1 and 8 threads.
- **Against Python:** 77 calls with the bits of `math.fsum` or of the same tree in Python; no tolerance.
- **Model against code:** 344 cases have the same bits in Lean and in Rust.
- **Audit probes of Phase 0:** BAS-1, BAS-3, SNAP-2, SNAP-3, RGX-1 and EFF-1 pass in the suite. BAS-2 and SNAP-1 are still open; both are learning gates.
- Full suite at `a141be0`: 13294 passed, 0 failed, 125 ignored. This report changes no code.
- **CI has not run on this branch.** The workflows start only for `master`, and pull request 24 goes to the branch of pull request 23. The workflow "Kani" is the exception: it starts for a pull request to any branch.

**Planted mistakes: 90, of which 88 were caught.**

| Where | Planted | Caught | The rest |
|---|---|---|---|
| `mean` and counters | 20 | 20 | |
| the library | 22 | 21 | one gives the same bits |
| the Lean models | 17 | 17 | |
| a copy of the Rust accumulator, by the 344 cases | 21 | 20 | one changes no result |
| the checker fix | 2 | 2 | |
| the Rust accumulator, by Kani | 8 | 8 | |

Three of the 20 in the fourth row were caught only after the table got the missing cases.

### The trial of Kani

Kani 0.69.0 with CBMC 6.11.0, in Debian 13 under WSL. Details: journal 0111.

| Question | Answer | Time |
|---|---|---|
| Does one call of `add` do what the Lean model says, for every float and every allowed state? | **Proved** for calls that do not carry digits over | 81 s |
| The same for the call that also carries digits over, once every 2^30 values | **No answer** at the limit of 25 minutes | 1500 s |
| Are eight planted mistakes refused? | All, each at the assertion that it breaks | 30 to 136 s |

**You decided to keep it** (2026-12-31): `proofs/kani/add.rs`, `scripts/check_kani.sh` and the workflow "Kani", which runs when the accumulator or the statement changes. It is quick, and it replaces a part of the comparison by eye. **It lifts no level.** Not covered: the carrying call, `merge`, `finalize`, and that the statement in Rust and the one in Lean say the same.

## 4. Performance

Teacher: `math.fsum` of Python 3.11.3, which also gives the exact sum rounded once. Release build, `cjcl run --multi-file`, the same floats, 7 alternating rounds, Windows 11, 2026-12-31.

| Function | Values | Ours, ns per value | `fsum`, ns per value | Median ratio (range) | Same bits |
|---|---|---|---|---|---|
| `sum_exact` | 100,000 | 10.0 | 16.7 | 0.59 (0.43 to 0.73) | yes |
| `sum_exact` | 100 | 36.5 | 16.1 | 2.09 (1.84 to 2.53) | yes |
| `mean_exact` | 100,000 | 8.8 | 16.7 | 0.53 (0.42 to 0.77) | yes |
| `sum_tree` | 100,000 | 1101 | 18.6 | 56 (49 to 77) | no, it rounds at every step |

**Noise floor:** two runs of the same program differ by up to 37%. So the large sums are faster than `fsum`, but the factor is uncertain. Small sums are about twice as slow. `sum_tree` runs its loop in the interpreter; for a plain sum, use `sum_exact`.

One kind of data only: numbers between -500 and 500.

## 5. Agent results

None. The agent is Phase D.

## 6. Journal and learning gate

- Journals 0107 to 0111, each with an interview version. Claims C-132 to C-135, and C-129 amended.
- **The learning gate was `combine`**, the tree in `lib/reduce/mod.cjcl`. You asked for the answer, so I wrote it. Study that one first, then why a proof about a model needs a person after a change (journal 0110).

## 7. Decisions that wait for you

1. **Kani:** decided, it stays as a CI job.
2. **The next library.** The prompt says `cjc-blas`: `dot`, `axpy`, GEMV, GEMM and SpMV with error bounds. For the level Bounded it needs a tool for bounds, and neither FPTaylor nor Gappa is installed.
3. **`mean` in data frames** (`summarise`, `group_by`) still uses compensated sums, and so can differ from `mean` of an array. Shall it use the exact sum too?
4. **Pull requests 23 and 24:** merging is your decision, 23 first.
5. Still open from Phase A: BAS-2 and SNAP-1, which are yours to write, and p-values of 0 in the permutation tests.

## 8. Risks

- **The step from model to code rests on 344 cases and a person**, apart from what Kani proves.
- **Every change of a runtime crate asks for a person at two certificates.** Most such changes have nothing to do with the accumulator. If it becomes a habit that nobody thinks about, the certificates should name the files that the model describes.
- **Kani uses its own Rust, a beta of 1.102.** This project is built with 1.97.1. Kani checks the meaning of the source, not the machine code.

**Proposed next step:** a design for `cjc-blas` that first answers how an error bound gets checked, before any code.
