# `oracles/`: teacher-language oracles (dev-only)

Program reference: `docs/program/DAPP-PROGRAM-v2.md`, "Teacher languages".

Each **teacher** (Julia, NumPy, PyTorch, JAX, R) is a script that reads one test case in
the shared JSON format below and prints one result in the shared result format. A
**reference** oracle (mpmath, double-double output) decides numerical disagreements. CJC
itself is run through the same interface (`cjc/oracle.py`, both executors) so it can be
compared on equal terms.

Nothing in this directory is a dependency of any shipped crate. CJC never links or calls a
teacher at build time or run time. `cargo tree` on the shipped crates must not change
because of this directory.

## Rules (from the program; enforced by `run.py` where possible)

1. Agreement with a teacher is judged **within an error-analysed tolerance, never bitwise.**
   Each case states its tolerance and *why* (`tolerance.why`).
2. When CJC and a teacher disagree, the **reference oracle decides** (mpmath at a precision
   raised until the f64 rounding settles, the same scheme as Scholium's
   `tools/cas/mp_reference.py`). CJC may be the more accurate one.
3. On **determinism** no teacher is the standard; teachers are never asked to be bit-stable.
4. Teacher versions are **pinned** in `teachers.lock.json`. `run.py` records the versions it
   actually saw in every report and refuses to run when they differ from the lock, unless
   `--allow-version-drift` is given (and then the report says so at the top).
5. Inputs are stored as **IEEE-754 bit patterns** (hex), so every teacher sees the exact same
   doubles; no decimal parsing is involved on the teacher side.

## Case format: `cjc-oracle-case/1`

```json
{
  "schema": "cjc-oracle-case/1",
  "id": "sum-cancel-001",
  "area": "numerics.reduction",
  "op": "sum",
  "inputs": { "x": { "dtype": "f64", "shape": [4], "bits": ["4341c37937e08000", "..."] } },
  "params": {},
  "outputs": ["y"],
  "teachers": ["julia", "numpy", "torch", "jax"],
  "reference": "mpmath",
  "tolerance": { "metric": "ulp", "max": 0.5, "why": "error analysis behind the bound" },
  "notes": "free text: which program item / Scholium job this case serves"
}
```

- `dtype` is one of `f64`, `i64`, `str`, `bool`. For `str` the values go in `"values"`
  (UTF-8 strings) instead of `"bits"`. A missing value (R `NA`) is `null` in `"values"`.
- `shape` is row-major. A scalar has shape `[]` and one entry.
- `tolerance.metric` is `ulp` (against the reference's `hi + lo`, in units of the reference's
  ulp), `rel` (relative), or `exact` (integers and strings).
- `op` names come from the op vocabulary below. An oracle that does not implement an op
  answers `"status": "unsupported"`. That is a result, not an error.

## Result format: `cjc-oracle-result/1`

```json
{
  "schema": "cjc-oracle-result/1",
  "case": "sum-cancel-001",
  "teacher": "numpy",
  "versions": { "python": "3.11.3", "numpy": "2.2.6" },
  "status": "ok",
  "message": "",
  "outputs": { "y": { "dtype": "f64", "shape": [], "bits": ["..."] } }
}
```

The reference oracle adds `"lo_bits"` next to `"bits"`: the value is the double-double
`hi + lo`. For single-input elementwise cases, `run.py --export-scholium DIR` writes the
reference as Scholium `ReferencePoint` JSON (`inputs`, `reference`, `condition`, `label`),
which `scholium stability --reference` reads unchanged.

## Op vocabulary (v1)

| op | inputs | output | areas |
| --- | --- | --- | --- |
| `sum` | `x: f64[n]` | `y: f64[]` | numerics.reduction |
| `dot` | `a, b: f64[n]` | `y: f64[]` | numerics.reduction |
| `matmul` | `a: f64[m,k]`, `b: f64[k,n]` | `y: f64[m,n]` | numerics.linalg |
| `exp`, `log1p`, `expm1`, `sin`, `tanh`, `sigmoid` | `x: f64[n]` | `y: f64[n]` elementwise | numerics.elementary |
| `sigmoid_grad`, `tanh_grad` | `x: f64[n]` | `y: f64[n]`, d/dx elementwise | autodiff |
| `add_broadcast` | `a: f64[...]`, `b: f64[...]` | `y` broadcast shape | broadcasting |
| `mean_skipna` | `x: f64[n]` with `null` = missing | `y: f64[]` | data.na |
| `str_len` | `s: str[n]` | `y: i64[n]` | strings.unicode |

## Running

```
python oracles/run.py                     # every case in oracles/cases/
python oracles/run.py --case sum-cancel-001
python oracles/run.py --pin               # rewrite teachers.lock.json from what is installed
```

Results go to `bench_results/oracles/<date>/` as `results.jsonl` plus `report.md`.

`cjc/oracle.py` needs a built `cjcl` (default `target/release/cjcl`, override with
`CJCL=path`). It runs every case through **both** executors (`cjcl run` = `cjc-eval`,
`cjcl run --mir-opt --no-thermal-aware` = `cjc-mir-exec`) and reports an executor mismatch as
a blocking failure before any accuracy number.

## Fuzz batches

`fuzz.py` judges operations recorded from generated programs (journal 0011):

```
cargo run --release -p cjc-difffuzz -- cases --profile teacher --count 1000 --out cases.jsonl
python oracles/fuzz.py cases.jsonl --report report.md      # also --profile tidy, for data frames
```

One line per case: `id`, `kernel` (CJC's operation), `expr`, `op` (what the teachers compute), `params`,
`inputs`, and `cjc`, the result. Values use the encoding above, except that `i64` values are text: JSON3.jl
misreads integers close to the smallest one. A batch teacher (`py/batch.py`, `julia/batch.jl`,
`r/batch.R`) prints its versions, then one line per case it knows: `id` and `y` or `error`.

Exit code 0: only differences listed in `KNOWN`. 1: a new one. 2: a teacher failed or has another version
than `teachers.lock.json`.

## Gradients

`grad.py` judges the gradients of random autodiff graphs (journal 0013):

```
cargo run --release -p cjc-difffuzz -- grad --count 2000 --out graphs.jsonl
python oracles/grad.py graphs.jsonl --report report.md
python oracles/scholium.py graphs.jsonl --scholium PATH/TO/scholium.exe
```

One line per graph: `leaves` (parameters and inputs), `nodes` (arguments number the leaves first, then the
nodes), the `seed` that enters the last node, its `value`, and the gradient of every leaf. Numbers are hex
bits.

PyTorch and JAX run from `py/grad_batch.py`. The reference holds **no derivative formula**: it evaluates
the forward definitions at 80 digits and takes central differences. `scholium.py` only calls Scholium, which
must be built against the `cjc-ad` under test. Exit codes are those of `fuzz.py`.

Second order and single rules (Phase 3):

```
python oracles/hvp.py graphs.jsonl --report hvp.md          # H·v of the same graphs (journal 0048)
cargo run --release -p cjc-difffuzz -- rules --out rules.jsonl
python oracles/rules.py rules.jsonl --report rules.md       # every rule at edge inputs (journal 0049)
```

`hvp.py` differences `grad.py`'s gradient again along each graph's direction, at 120 digits, and runs
JAX (`jvp` of `grad`) and PyTorch (double backward) through `py/grad_batch.py --hvp`. `rules.py` judges one
op at a time at 27 fixed points against closed forms at 60 digits, ChainRules (`julia/rules.jl`, pinned as
`julia_rules` in `teachers.lock.json`) and JAX (`py/rules_jax.py`); where there is no reference
(infinities, NaN, kinks) it lists the conventions instead.

Rewrite rules (Phase 6, needs `z3-solver` as pinned in `teachers.lock.json`):

```
cargo run --release -p cjc-rules -- search --nodes 3 > rules.txt
python oracles/rule_cert.py rules.txt --out certified.txt           # proves or refutes each rule (journal 0074)
cargo run --release -p cjc-rules -- search --nodes 3 --inputs certified.txt    # again, with the counterexamples
python oracles/rule_cert.py oracles/rule_cert_bad.txt --out bad.txt  # every one of these must be refuted
```

## Relationship to existing harnesses

- `docs/julia_comparison/ACCURACY_HARNESS_PLAN.md` designs `bench/julia_compare/` (Rust runner,
  CSV goldens, slices S1-S6). That harness is the long-run home of *gated* accuracy slices.
  `oracles/` is the cross-teacher layer: small JSON cases, every teacher, report-only. Its
  principles (bit-exact inputs, double-double references, both executors, report first and
  gate later) are the same.
- Scholium (`C:\Users\adame\scholium`, separate repo) owns accepted results and certificates.
  `oracles/` never writes to Scholium; it only exports reference files Scholium can read.
