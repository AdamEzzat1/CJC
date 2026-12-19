# 0011: NumPy, Julia and R judge what CJC computes

- **Date:** 2026-12-19
- **Phase / step:** Phase 2 step 3 (design: `docs/program/PHASE2-DESIGN.md`, tier D)
- **Claims:** C-40, C-41; C-03 and C-04 get wider evidence
- **Commit(s):** the commits that add this file (on `ed3b84a`, branch `claude/dapp-phase2-fuzzer`)
- **Status:** workspace suite 12,662 passed, 0 failed. One parity bug fixed. Six differences wait for an owner decision.

## The problem

Tiers A to C compare CJC with itself. A wrong constant, a wrong divisor or a missing row looks the same
in every executor, and has no scalar form to compare with.

## What changed

- **One operation per case** (`fuzz/difffuzz/src/teach.rs`). A whole program cannot be judged with a
  tolerance: errors add up, and one cancellation makes any bound useless. So a program is flattened to
  one operation per `let`, and each becomes a case with the exact input bits CJC used and its result.
- **Batch teachers:** `oracles/py/batch.py`, `oracles/julia/batch.jl`, `oracles/r/batch.R`. Versions are
  checked against `teachers.lock.json`; a mismatch stops the run.
- **The judge,** `oracles/fuzz.py`:

  | Kind of operation | CJC must give | Decided by |
  |---|---|---|
  | `+ - * / %`, `sqrt`, `floor`, copies, integers, strings | the one right answer | teachers screen; exact fractions or mpmath decide |
  | `sum`, `sum_axis` | the nearest f64 (C-03) | exact, every case |
  | `mean`, `exp`, `tanh`, `var`, `std`, `gelu`, `softmax`, `matmul` | a result inside an error bound | exact or mpmath, every case |
  | anything with NaN, infinity or overflow | no "more precise" answer exists | reported as `semantics` |

- **Data frames** (`src/tidy.rs`): random chains of 11 verbs over CSV frames, through every executor
  (tier A, for the first time) and through dplyr. Four CJC rules that differ from dplyr are applied on
  the R side, so they do not hide others: T5 below, groups keep the order of first appearance, a left join fills with NaN, 0 or
  `""` instead of NA, and `NaN != v` is true in a filter.

## Bug fixed

**`df.view()` turned integer columns into floats in MIR**, not in `cjc-eval`. Integers above 2^53 lost
digits. 1,199 of the first 2,000 chains disagreed; none of 5,000 after the fix. Cause: each executor has
its own copy of `value_array_to_column`. Test: `tests/dataframe_view_parity.rs`.

## Waiting for an owner decision

T1, T2, T5 and T6 were decided and fixed the same day: journal 0012.

Both executors agree on these, and fixing them changes results. T1 to T4 are listed in `KNOWN` in
`oracles/fuzz.py`; T5 is applied in `oracles/r/batch.R`;
T6 was found by reading and confirmed with a small Rust program, since CSV frames have no categoricals.

| | Today | Teachers |
|---|---|---|
| **T1** integer `**` | goes through f64. `(-2197) ** 5` gives -51185893014090752, exact is ...757 | exact |
| **T2** integer `**` past 2^63 | sticks at the largest integer, while `+` and `*` wrap | wrap |
| **T3** `max`, `min`, `max_axis`, `min_axis`, `relu` on NaN | NaN is skipped; all-NaN gives an infinity; `relu(NaN)` is 0 | NaN |
| **T4** `var`, `std` of values near 1e300 | infinity, where the exact result is finite | the plain formula overflows the same way |
| **T5** `arrange` with `desc` | NaN rows come **first**; the documentation of `arrange` says NaN sorts last | last, in both directions |
| **T6** `left_join` with a categorical column on the right | an unmatched row gets the **first category**, a value that was never in the data for it (`gather_column_nullable`, `crates/cjc-data/src/lib.rs`) | NA |

T1, T2, T5 and T6 were fixed in journal 0012, T3 in journal 0020, T4 in journal 0021.

Also seen: the comment on `left_join` promised 0.0 for missing floats, but the code gives NaN; the comment
is corrected.

## Does it work?

Faults that every executor shares, from fixed seeds (50,000,000): 1,000 programs, or 500 chains. Script
and output: `bench_results/phase2_step3/`. Tiers A to C ran on 1,000 `tensor` and 1,000 `mixed` programs.

| Fault | Found by tier D | By tiers A to C |
|---|---|---|
| none (control), both profiles | clean | clean |
| `recip`: tensor / scalar as `t * (1/s)` | yes, 58 cases | yes |
| `mod`: `%` as the Euclidean remainder | yes | yes |
| `sum`: plain addition instead of the exact sum | yes | no |
| `var`: divides by n - 1 | yes | no |
| `gelu`: 0.04471 for 0.044715 | yes | no |
| `softmax`: 1e-12 added to the denominator | yes | no |
| `exp`: as `exp(x/2)` squared | yes | no |
| `max`: starts from 0 | yes | no |
| `floor`: truncates | yes | no |
| `len`: counts characters | yes | no |
| `desc`: a descending sort is not stable | yes | not applicable |
| `join`: a left join keeps only the first match | yes | not applicable |
| `mean`: a group mean divides by n - 1 | yes | not applicable |
| `tail`: `slice_tail` takes one row too many | yes | not applicable |

`recip` is the tensor / scalar bug of journal 0010, put back: the step's exit criterion.

## Results

- Campaign (seeds from 60,000,000): 8,000 programs gave 116,168 operations, and 4,000 data-frame chains.
  Nothing outside T1 to T4. The largest errors, against the exact result: `sum` 0.5 ulp (3,310 cases),
  `exp` 0.81 ulp, `tanh` 1.58 ulp.
- Workspace suite: 12,662 passed, 0 failed, 125 ignored (349 binaries; 5 new tests). A comment in `cjc-data` changed
  after that run.

## Mistakes the harness made first

- The judge compared a `softmax` row with a -inf entry bit for bit, though it has an exact answer. The
  affected cases were judged again after the fix.
- dplyr's `coalesce` does not turn NA into NaN, which hid T5 behind a false difference.
- JSON3.jl 1.14.4 misreads integers close to the smallest i64. Integers now travel as text.
- NumPy's and Julia's `matmul` uses fused multiply-add, which can miss an overflow that CJC's contract
  has. For such rows the plain sum is the reference.
- An mpmath result like exp(1e300) has an exponent of 300 digits. Turning it into a fraction hung the
  judge; exponents are capped far outside the f64 range.

## Limits

- R sees 11 verbs, one join key and one sort of CSV frame. No missing values in the input, no pivots, no
  categoricals, no `full_join`. Float cells are compared with a tolerance.
- Strings: `+`, `==`, `!=`, `len`. `len` counts bytes, where stringr counts code points: a known,
  separate decision (`docs/TEACHER-GAPS.md`).
- Not asked: `to_string`, array operations, operations that fail, and type promotion between integers and
  floats beyond a scalar with a tensor.
- The judge needs Python, Julia and R, so it is not part of `cargo test`. The tests check the cases
  (`fuzz/difffuzz/tests/tier_d.rs`).

## Sharp edge

A teacher can be wrong in the same way as CJC: the `gelu` and `softmax` scripts use CJC's published
formula, not an independent definition. They check the arithmetic, not the choice of formula.
