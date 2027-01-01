# Changelog

All notable changes to CJC-Lang (Computational Jacobian Core) will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/).

## [Unreleased]

## [0.2.0] — 2027-01-01

Some programs that ran with 0.1.11 now stop with an error, and some results change. This is why the version is 0.2.0 and not 0.1.12. Look for **Programs change** and **Results change** below. The ones most likely to matter:

- A whole-number result that does not fit in 64 bits is an error (it wrapped around). `wrapping_add`, `wrapping_sub` and `wrapping_mul` still wrap.
- A whole number where `f64` is declared is an error. Write `7.0`, or `float(n)`.
- A number literal that cannot be read is an error (it was 0).
- A broken regular expression is an error (it was "no match").
- Functions without `pub` cannot be called from other files. With `import m as r`, write `r.f(x)`.
- A gate on a quantum circuit returns a new circuit and leaves the old one as it was.

### Packages

- `cjc-lang` needs six crates that were not on crates.io before: `cjc-egraph`, `cjc-cana`, `cjc-cana-nss`, `cjc-cana-compress`, `cjc-nss` and `cjc-horus`. They are internal parts of `cjcl`, and their Rust APIs can change in any version.
- The package of `crates/horus` is now called `cjc-horus`, because `horus` on crates.io is another project. In Rust code it is still `horus`.
- The libraries `bastion` and `reduce` are not in the crates.io package. Copy them from `lib/` in the repository, next to your program.

### Security and build

- `rust-toolchain.toml` pins Rust 1.97.1 for local builds and CI.
- `crossbeam-epoch`, `memmap2` and `serde_json` are updated past five advisories. CI runs `cargo deny` with `deny.toml`.
- CI actions are pinned by commit. CI proves the optimizer's rewrite rules again with Z3.
- Python bindings: PyO3 and rust-numpy 0.29. Arrays that are not aligned in memory raise `ValueError`; see `python/CHANGELOG.md`.

### Changed

#### Integer overflow
- **Programs change:** a whole-number result that does not fit in 64 bits is error E8006. It used to wrap around: `9223372036854775807 + 1` was negative. This holds for `+ - * / **`, `-x`, `abs`, `sum` and whole-number columns of data frames. `0 ** -1` is an error too.
- New: `wrapping_add`, `wrapping_sub` and `wrapping_mul`, for programs that want to wrap, such as hash functions.

#### Whole numbers where `f64` is declared
- **Programs change:** a whole number for a parameter, return value, variable, constant or struct field declared `f64` or `f32` is an error when the program runs. It used to stay a whole number, so `x / 2` gave 3 for 7. Write `7.0`, or `float(n)`.

#### Number literals
- **Wrong results fixed:** literals with a suffix were 0: `1000f64`, `1.5f64`, `7i64`. So was `-9223372036854775808`. They have their values now.
- **Programs change:** a number that cannot be read was 0 and is an error now: whole numbers beyond 64 bits (beyond 32 with `i32`), `1e` and `1.5i64`.

#### `mean` of an array
- **Wrong results fixed:** `mean([1.0, 1e100, 1.0, -1e100])` gave 0; it is 0.5. `mean` uses the exact sum, as `sum` and tensors do. The last digits of other means can change, by up to about 1e-14 relative on ordinary data.
- An exact sum of more than 2^32 infinities, or an f32 sum of more than 2^32 values of similar size, no longer loses them.

#### Variance, skewness and correlation
- **Wrong results fixed:** for values that are large compared with their spread, `skewness` and `z_score` lost most digits (2e-4 off for values near 1e12), `kurtosis`, `cor`, `cov` and `variance` some. They are right to about 14 digits now, in tensors too. Ordinary variances, covariances and correlations keep their bits; `skewness`, `kurtosis` and `z_score` can change in the last digits.

#### Bastion: rolling functions
- **Wrong results fixed:** `rolling_var`, `rolling_std`, `rolling_zscore`, `rolling_cov`, `rolling_corr` and `rolling_beta` lost their digits for values that are large compared with their spread: near 1e8 they could be wrong in every digit. Other results change in the last digits.
- The time no longer grows with the window. For small windows, `rolling_var`, `rolling_std` and `rolling_cov` are somewhat slower than before.

#### Bastion: permutation tests
- **Wrong results fixed:** `permutation_test_mean` and `permutation_test_corr` lost ties by rounding, so the p-value could be far too small: 0.035 instead of 0.10 for `[0.1, 0.2, 0.3]` against `[0.4, 0.5, 0.6]`. P-values stay the same or become larger.
- Data with NaN or infinity gives the p-value NaN. It gave 0.

#### Loops over tensors
- `for x in t` works in both executors for a tensor with one dimension; before, only in MIR. Tensors with another number of dimensions are an error in both.

#### Loops and f-strings in the MIR executor
- **Wrong results fixed:** `for x in array` called the program's own `len` if there was one, and `f"{x}"` its own `to_string`.
- `for x in value` with a string, tuple or number gives the same error as in `cjc-eval`. An empty string or tuple used to run zero times.

#### Which variable a name means
- **Wrong results fixed in `cjc-eval`** (the default of `cjcl run`): a function could read and overwrite the local variables of the function that called it. It sees its own and the top-level ones now, as in MIR.
- A local variable that holds a function wins over a builtin of that name, in both executors. If it holds something else, the builtin is called.

#### Functions of the main file no longer replace builtins inside libraries
- **Programs change:** with `fn mean` in the main file, `mean(..)` in an imported file called that function. It calls the builtin now. The main file still sees its own function.

#### Assignment to a part at any depth
- `m[i][j] = v`, `s.items[0] = v`, `a[0].x = v` and the `op=` forms work, in any mix. Copies keep their value, and only a level that is shared is copied.
- **Programs change:** `a[g()] += v` calls `g` once, not twice. The index is computed before `v`, so `a[i] += { i = 1; 5 }` writes the part it read.
- `cjcl check` reports E0160 also for a part of a record's field (`r.x[0] = v`) and for `op=`.

#### `==` on arrays, tuples and enums; new builtin `sum`
- `==` and `!=` compare arrays, tuples and enums part by part. `assert_eq` uses the same rule, so `assert_eq([1, 2], [1, 2])` passes.
- **Programs change:** parts compare as plain values do, so `P { x: 1 } == P { x: 1.0 }` is now `true`, and so is `assert_eq(1, 1.0)`. Two structs with equal enums are now equal. Comparing structs whose parts are tensors, maps or functions is an error; it gave `false`.
- `sum(x)` adds an array or a tensor. Ints give an Int; otherwise the result is the one of `Tensor.sum`. A function `sum` of the program wins.
- Rust API: new `cjc_runtime::equality::equal`; `builtins::values_equal` is removed.

#### `col` is a normal name
- `col` can name variables, parameters, fields and functions. `col("price")` is still a column, unless the program defines a function `col`.
- `col(name)` with a variable works.
- Rust API: `TokenKind::Col` is gone; `col` is an identifier.

#### Vizor in programs with several files
- `import vizor` works with `--multi-file`, also as `import vizor as v` with `v.vizor_plot(..)`. Each module that draws plots must import it.

#### Regular expressions: a broken pattern is an error
- **Programs change:** a pattern that is not valid used to count as "no match". A broken literal `/(abc/` is now the compile error E0006, also in code that never runs. A broken pattern in a string is a runtime error in `str_detect`, `str_extract`, `str_extract_all`, `str_replace_all`, `str_count`, `regex_captures`, `regex_named_capture` and `regex_capture_count`.
- **Now refused:** a `)` without `(` (the rest of the pattern was ignored), a range in the wrong order such as `[z-a]`, and flags other than `i`, `g`, `m`, `s`, `x`.
- **Fixed:** with the flag `x`, a blank or comment before `)`, `|`, a quantifier or the end made a valid pattern fail.
- Rust API: new `cjc_regex::Regex` with `Regex::new(pattern, flags) -> Result`. The old functions still treat a broken pattern as "no match".

#### `cjcl check`: effect annotations know every builtin
- A function marked `/ pure` (or with other effects) that calls a builtin such as `getenv` or `svd` now gets E4002. 466 builtins used to be skipped. Functions without an annotation do not change.
- Rust API: new `effect_registry::effects_of`; `is_nondeterministic` returns `true` for unknown names.

#### Regular expressions: the size limit holds during compilation
- A short pattern with huge or nested counts, such as `a{99999999999}`, is refused at once. It used to exhaust memory. The same patterns are accepted as before.
- The error text is now "NFA too large: more than 65536 nodes".

#### `snap_decode`: damaged categories and sparse matrices are errors
- A category code without a category used to become an empty text. It is now an error.
- A sparse matrix whose row offsets or columns point outside it is now an error. It used to load and panic later.
- Rust API: new variant `SnapError::InvalidData(String)`.

#### `snap_load`: a damaged length no longer panics
- A `.snap` file with a very large data length in its header gives the error "truncated file".

#### Importing libraries with `--multi-file` (ADR-0070)
- New: `pub import m` passes on the functions of `m`. `import bastion` now provides all of Bastion.
- New: `m.f(x)` calls a function through its module, and `r.f(x)` after `import m as r`.
- **Programs change:** after `import m as r`, `f(x)` alone is no longer known. Using a name that two imports provide is an error; before, the first import won. An import that finds no file or no such name is an error; before, it was ignored.
- **Fixed:** nested modules ran their top-level code in reverse order. A module that used a global of a module it imports failed.

#### Bastion can be imported
- `import bastion.rolling`, and the same for the other seven modules, now works with `--multi-file`. Before, every function was private.
- **Removed from Bastion:** `acf`, `cohens_d`, `diff`, `ewma`, `jarque_bera` and `robust_scale`. The builtins with these names stay and need no import.
- **Results change** in the last digits: `pacf`, `acf_with_ci`, `rolling_autocorr` and `hedges_g` now use the builtins. `hedges_g` reports an error for a group with fewer than two values.
- `norm_logpdf` and `lognorm_pdf` always failed with "undefined variable `PI`". Fixed.
- **Results change:** `norm_sf`, `norm_logsf` and `exp_ppf` keep their digits in the tails. `norm_sf(10.0)` was 0 and is 7.6e-24.
- **Results change:** `fractional_diff` had the wrong sign in its weights and computed (1+B)^d, not (1-B)^d. With `d = 1` it added neighbours; now it subtracts them.

#### `cjcl run` with and without `--mir-opt`: casts, methods and errors are the same
- **Results change** with `--mir-opt`: `x as bool` gives a `bool`; before, it gave the number. A program's own function `float`, `int` or `to_string` no longer replaces a cast.
- Without `--mir-opt`, these methods now exist too: `unwrap`, `unwrap_or`, `is_some`, `is_none`, `is_ok`, `is_err`, `map` and `and_then` of options and results; `trim`, `split`, `contains`, `starts_with`, `ends_with`, `to_upper`, `to_uppercase`, `to_lower` and `to_lowercase` of strings; `first`, `last` and `is_empty` of arrays.
- A printed lambda is `<fn <lambda>(1)>`, without an internal number. Some error texts of casts and of `pinn_train_*` changed.
- New developer command: `cjc-difffuzz sweep`.

#### `--mir-opt`: lambdas without captures no longer get mixed up
- **Results change** for programs that had the problem. Two lambdas with the same number of parameters both ran the second one, and a `let` inside a lambda could overwrite a variable of the function that called it. `cjcl run` without `--mir-opt` was right.
- With `--multi-file`, a lambda with captures in an imported module could call a lambda of the main file, or fail with "undefined function". Fixed.

#### `--mir-opt`: the optimizer knows what a local variable holds (ADR-0068)
- It can now simplify `i * 1` or `i + 0` when it has proved that `i` is a number. Results do not change. New developer command: `cjc-difffuzz kinds`.

#### `--mir-opt`: functions with arrays, tensors and strings run as register code (ADR-0069)
- Until now only functions of numbers did. `examples/08_pinn_heat_equation.cjcl` takes 0.12 of the time. Programs that spend their time inside tensor builtins do not change. Results, errors and output are the same.
- Functions with method calls such as `t.sum()` do too. `examples/06_reinforcement_learning.cjcl` takes 0.6 of the time.
- New developer command: `cjc-difffuzz values`.

#### `--mir-opt`: more numeric functions run as register code (ADR-0065)
- A computed local such as `let i = k * 3;` could keep a numeric function in the interpreter, about 17 times slower. It no longer does. Results do not change.

#### GELU, SiLU's gradient and Mish: more accurate, faster, other bits (ADR-0067)
- `gelu` was `-0.0` below about x = -7.2, and its gradient was 0 there and NaN beyond |x| = 1e154. Both keep their digits now.
- The gradient of `silu` no longer loses digits for large x.
- **Results change** in the last bits for `gelu` and `mish`, and for models trained with GELU or SiLU; for negative GELU inputs by more. `silu` itself keeps its bits.
- `gelu` takes 0.74 and `mish` 0.34 of the time.

#### Math builtins are now bit-identical across platforms (ADR-0046 amendment)
- Every transcendental a `.cjcl` program can observe — the math builtins (`sin`, `cos`, `tan`, `asin`, `acos`, `atan`, `atan2`, `sinh`, `cosh`, `tanh`, `exp`, `log`, `log2`, `log10`, `pow`, …), tensor ops and activations, distributions (including `randn`), stats functions, autodiff, the `**` operator in both executors, MIR constant folding, and data-frame `DExpr` functions — now uses `cjc_repro::dmath` instead of the platform C math library. The same program and seed give the **same bits on Windows, Linux, and macOS**; previously the libraries disagreed in the last bit (e.g. Windows' `atanh` is off by up to 8 ulps near ±1).
- **Results may change in the last bit** on any given OS. Four golden hashes moved and were re-locked, each with its previous value recorded: the `bench_v0_1` primitive master hash and three ABNG `.cjcl` chain-head canaries. The chess RL weight hash is unchanged.
- **`**` is more accurate:** `dmath::pow` is now fdlibm `e_pow.c` (0.81 ulp max measured), replacing `exp(y · ln x)`, which lost ~|y · ln x| ulps.
- **New in `dmath`:** `tan`, `asin`, `acos`, `atan`, `atan2`, `sinh`, `cosh`, `tanh`, `atanh`, `exp_m1`, `ln_1p`, `log2`, `log10`, `hypot`, plus the `DetMath` trait (`x.det_exp()`) used to migrate 387 call sites. Verified against mpmath over 609,860 evaluations (`verification/dmath_ext_check.py`); the musl-derived functions are bit-identical to musl's own C code (`verification/musl_bitcompare/`). Measured max errors are documented per function — five inherit >1 ulp from musl's algorithms (`atan2`, `cosh`, `atanh`, `sinh`, `tanh`, ≤ 1.95 ulp).
- The analytics crates (`cjc-vizor`, `cjc-nss`, `cjc-cana`, `cjc-cana-compress`, `cjc-abng`, `cjc-locke`, `cjc-cronos-gan`; 91 sites) use `dmath` too, so no workspace crate calls platform libm transcendentals outside tests.

#### Quantum: faster statevector simulation, same bits
- Gates are applied by new strided kernels (`cjc-quantum/src/kernels.rs`). They walk only the amplitude pairs a gate touches and split large states across threads (`std::thread::scope`; the count comes from `cjc_runtime::runtime_policy`, and threads are used only above 2^15 pairs per thread).
  - Each pair is owned by one thread and nothing is reduced across threads, so output is bit-identical at any thread count.
  - Over whole circuits at 20–22 qubits this is 1.2–1.5× faster, measured as an interleaved A/B.
- Seeded sampling (`q_sample`, `Circuit::sample`) builds one monotone prefix array and binary-searches it per shot. It is O(2ⁿ + shots·n) instead of O(shots·2ⁿ), with the same shots bit for bit. 1,000 shots at 22 qubits went from ~4–9 s to ~15–23 ms.
- A circuit value caches its executed statevector (≤ 24 qubits), so observing one circuit several times (`q_probs`, then `q_sample`, then `q_measure`) simulates it once: 2.3× faster for three observations at 20 qubits.
- The AVX2 kernels in `simd_kernel.rs` were measured and left unused: 3–5× slower than the scalar loop.
- The cross-platform golden hash is unchanged by these changes.

#### Quantum: circuits are values; simulator states are documented handles (ADR-0044)
- **Breaking:** a gate on a circuit (`q_h`, `q_rx`, `q_cx`, `q_toffoli`, …, both backends) now returns a **new** circuit and leaves its argument unchanged. Before, every name bound to one circuit shared it, so `let b = a; b = q_x(b, 1);` also added the X to `a`, and so did building parameter-sweep variants from a shared base circuit. A gate call whose result is discarded (`q_x(c, 0);`) is now a no-op. No shipped demo or test relied on the old aliasing.
- MPS, stabilizer, and density operations keep updating their state in place. That behaviour is now documented, not incidental: copying those states on every gate would cost 10–1000× (measured in ADR-0044), and measurement collapse must change the state.
- Simulation results are unchanged for code that reassigns (`c = q_h(c, 0)`).

#### Quantum: platform-independent transcendental functions (ADR-0046)
- New `cjc_repro::dmath` provides `sin`, `cos`, `sin_cos`, `exp`, `ln`, `pow`, and `powi` built from IEEE `+ - * /` only (fdlibm algorithms plus a `u128` Payne–Hanek reduction). They are accurate to < 1 ulp against mpmath, over 348k evaluations.
- All 59 non-test `sin`/`cos`/`exp`/`ln`/`pow` calls in `cjc-quantum` now use it. The same program and seed give **bit-identical results on Windows, Linux, and macOS**. Before, Windows and Linux disagreed on 6.0% of gate angles.
- A 348,004-line output dump is byte-identical on Windows (UCRT) and Linux (glibc 2.36). The `golden_hash_is_platform_independent` test runs on all three CI operating systems.
- Quantum outputs on a given OS may change in the last bit. For example, `sin(π/6)` is now 0.5 on every platform.

#### Multi-file programs: module-scoped name resolution; private functions are module-private (ADR-0047) — breaking
- Both executors now resolve function names in multi-file programs through one shared pass (`cjc_module::resolve_modules`). Before, they disagreed and each was wrong somewhere:
  - two modules with a private `helper` of the same name: AST-eval gave 202 and MIR-exec 101, where the correct result was 102;
  - a module calling a `pub fn` of its own import: MIR-exec failed;
  - a private `fn abs` in one module shadowed the builtin `abs` in every module that imported it.
- **Breaking:** a function without `pub` is no longer callable from other modules. Such a call fails with ``undefined function `f` `` plus ``note: `f` is a private function of module `m`; mark it `pub` to use it from other modules``, identically in both executors. A `pub fn` can still call its module's private helpers.
- `import m.f` (lowercase `f`) now imports the function `f` of module `m`. It was silently ignored before.
- Docs no longer show `m::f(x)` calls, which do not parse.

### Added

#### Library `reduce`
- `import reduce` gives `sum_exact`, `mean_exact`, `reduce_tree(xs, f)` and `sum_tree`: an exact sum, and a tree whose shape depends only on the number of values. What each promises is in `lib/reduce/cjc.toml`. The folder must be next to the program, as for Bastion.
- `sum_exact` and `reduce_tree` are proved in Lean, about models of the code (`lib/reduce/certs`). Tests compare the models with the code.

#### Library manifests
- `cjcl pkg check FOLDER` compares a library's manifest `cjc.toml` with its `pub fn`s. The manifest names a trust level, the scope and the assumptions of each function. `lib/bastion` has one. The evidence for the levels is not checked yet.
- `cjcl pkg hash [--write] FOLDER` gives each function a hash of its code with everything that it uses, and one hash for the Rust runtime. `cjcl pkg check` reports functions that changed since their hash was written.
- `cjcl pkg attest [--write] FOLDER` runs a library's program `certs/attest.cjcl` in `cjc-eval`, MIR and optimized MIR with 1 and 8 threads, and compares the bits. `--write` records the result as certificates.
- `cjcl pkg trust FOLDER` says what each level is still worth after changes of the code, the runtime or the evidence.
- `cjcl pkg verify [--write] [--no-cache] FOLDER` runs the evidence of every certificate again: programs in all executors, comparisons with other software, and Lean, Z3 and Scholium where a certificate names them. A missing tool is reported, and its certificate does not count. `--write` does not renew a proof after a change of the code or the runtime; a person has to confirm it. A certificate of the kind `bound` is a proof in Lean. Tested, and so every level above it, needs a certificate of the kind `tests`: parity and replay only repeat what the code gives, and a function that always returns 0 has both.
- `cjcl pkg check` reports a function that claims more than one it uses, unless `assumptions` names that one.
- A manifest can name dependencies (`[[dependency]]`, local paths), the least that their used functions must be worth (`[policy]`), and exceptions with a reason (`[[override]]`). `check` and `verify` follow them; proofs of a dependency run only with `--run-proofs`.
- `cjcl pkg audit [--json] FOLDER` prints the dependency tree with levels, assumptions and problems.
- `cjcl pkg selftest` forges a small library in 14 ways and checks that each forgery is refused for the right reason.

#### Quantum: OpenQASM 2.0 import and export
- `q_to_qasm(circuit)` returns OpenQASM 2.0 text. `q_from_qasm(text[, "pure"])` parses it into a circuit. Both work on both backends and in both executors.
- The accepted subset is the `qelib1` gates CJC simulates exactly: `h x y z s t rx ry rz cx CX cz swap ccx id`, plus `barrier`, `creg`, multiple `qreg`s (flattened in declaration order), whole-register broadcast, and trailing `measure`. Parameter expressions take `pi`, `+ - * / ^`, and `sin cos tan exp ln sqrt`, evaluated with `cjc_repro::dmath`.
- Anything else is an error naming the line, never a silent drop, including `u1`–`u3`, `sdg`, gate definitions, `reset`, `if`, OpenQASM 3, and more than 26 qubits.
- Angles print in shortest round-trip form, so export then import is bit-identical.
- **Tests:** `tests/beta_tests/quantum/test_qasm.rs` (6), including four Qiskit-written fixtures that reproduce Qiskit Aer's amplitudes to < 1e-12, 200 seeded round trips, and a malformed-input sweep. Also 9 unit tests in `qasm.rs`. The fuzz and Bolero builtin lists now have 84 names.

#### Quantum benchmark harness (`bench/quantum_compare`)
- A seeded circuit generator:
  - W1: dense GHZ
  - W2: random
  - W3: Clifford
  - W4: MPS GHZ and brickwork
  - W6: one circuit observed three times
- It emits each circuit as QASM, Stim, and `.cjcl`, and runs it through the Rust API, `cjc-eval`, and `cjc-mir-exec`.
- It writes `cjc-quantum-bench/v1` records with SHA-256 output hashes, fresh-process replay, and a cross-path byte-identity check.
- Python drivers for Qiskit Aer (1 thread without fusion, and default) and Stim (tableau and bulk sampler), with versions pinned in `externals/requirements.lock`.
- `report.py` renders `REPORT.md`.
- `quantum_compare kernels` runs interleaved old-vs-new A/B timings.
- Results for one machine are in `bench_results/quantum_compare/2026-09-25_*`. They are summarised in `docs/QUANTUM_SIMULATION.md` → "Measured Performance (harness)".

#### Quantum: passing states between builtins (ADR-0045)
- `q_probs`, `q_amplitudes`, `q_sample`, `q_measure`, `q_n_qubits`, `q_fermion_expectation`, and `q_trotter_evolve` accept a statevector (from `q_run` / `q_trotter_evolve`) as well as a circuit. Seeded sampling and measurement give the same bits for `c` and `q_run(c)`. The pure backend's `q_fermion_expectation` accepts a circuit as well as a statevector.
- `q_expect_pauli(state, "XZIY")`: the expectation of a single Pauli string, where character k acts on qubit k.
- `q_fermion_add_term(h, "ZZ", coeff)`: returns a new Hamiltonian with the term added, on both backends. `q_fermion_new(n)` is now usable.
- `density_from_state(state)`: ρ = |ψ⟩⟨ψ| (≤ 14 qubits), so noise can be applied to a prepared state. Pure-backend input gives a pure-backend density matrix.
- `q_copy(value)`: an independent deep copy of any quantum value.
- Type-checker overloads for the statevector forms and the new builtins.
- **Tests:**
  - `tests/beta_tests/quantum/test_quantum_value_semantics.rs` (11)
  - `tests/beta_tests/quantum/test_quantum_state_interop.rs` (16)
  - 7 `dmath` unit tests in `cjc-repro`
  - fuzz and Bolero builtin lists extended to 82 names

### Fixes

#### Tampered ABNG blobs could overflow a tensor shape (`cjc-abng`, `cjc-runtime`)
- A tampered blob could carry a tensor shape with several huge dimensions and one zero. `decode_tensor` guarded the element count with a saturating multiply, so the count came out as 0 and passed the size check. `Tensor::from_vec` then recomputed it with an unchecked product, which overflowed: a panic in debug builds, a silently wrapped count in release.
  - CI's debug builds failed `fuzz_abng_tamper_no_panic` and `fuzz_abng_smart_replay_tamper_no_panic` on all three operating systems. Local `--release` runs passed.
- `decode_tensor` now rejects a shape whose running product overflows.
- `Tensor::from_vec`, `Tensor::reshape`, and `Tensor::from_bytes` return an error for any shape whose element count or strides do not fit in `usize`. Valid shapes, including empty ones, are unchanged.
- **Tests:** `crates/cjc-abng/tests/tamper_exhaustive.rs` flips every bit and inverts every byte of two serialized graphs (88 and 59 single-bit flips panicked before); `crates/cjc-runtime/tests/tensor_shape_overflow.rs`.

#### CI test job could not compile on Linux and macOS
- `tests/test_cjc_v0_1_hardening.rs` used `#[path = "../…"]` inside inline modules, which resolves through a directory that does not exist. Windows tolerated it; Linux and macOS did not, so the workspace test job never compiled there.
- The job now runs `cargo test --workspace --no-fail-fast` (timeout 60 minutes), so one failing binary no longer hides the results of every crate after it.

#### State-space builtins were never reachable
- `crates/cjc-runtime/src/state_space.rs` (ADR-0020/0021: `state_space_*`, `tensor_concat_1d`) was committed without its `mod` declaration or dispatch hook, so the module was never compiled and every `state_space_*` call was an unknown builtin. It is now reached from `dispatch_builtin`'s fallback arm, as the ADR describes; both executors inherit it.

#### Three test suites that never ran
- `tests/state_space_tests/` (62 tests) and `tests/final_phase_hardening_before_vm/` (53) had no `[[test]]` entry, and `tests/audit_tests/test_parallel_matmul.rs` was never declared as a module. All are wired in and pass.
- `final_phase_hardening_before_vm` had drifted from the language: it used a bare trailing expression as the program result, match arms without commas, trait signatures without `;`, `Color::Red` variant paths, `rand()`, `array_get`, `GradGraph::variable` and `Value == Value`. Its parity tests now compare printed output, and they fail if nothing is printed; the old form compared `Void` with `Void` and could not fail.
- Its module-visibility test expected private functions of an imported module not to be aliased, but they were. That test exposed the privacy hole fixed by ADR-0047 (see Changed); it now passes with its original assertion.

#### Quantum: MPS truncation discarded the wrong directions
- The one-sided Jacobi SVD in `mps.rs` solved for the rotation with the wrong sign. Its reconstructions were exact, but its singular values and U were wrong whenever two columns had unequal norms (|UᴴU − I| ≈ 0.99 on a random rank-2 matrix), so χ-truncation kept arbitrary directions.
  - Found by the new harness: on a 50-qubit depth-8 brickwork at χ = 16, ⟨Z_i⟩ differed from Qiskit Aer by 0.53, although χ = 16 is exact for that circuit. They now agree within 8.5e-11, and against a dense statevector within 1e-14.
- Truncation also now happens in mixed-canonical form. When a two-site update would drop more than round-off (`TRUNC_REL_TOL` = 1e-10 relative), the chain is canonicalised around that bond, the top χ Schmidt values are kept, and they are rescaled to preserve the norm.
- **Outputs change** for MPS, DMRG, QML, and QAOA-on-MPS results. The cross-platform golden hash moves from `0x65eead6855ab878d` to `0x5957153489137325`. Reverting only the rotation sign restores the old hash.
- **Tests:** 4 new `mps.rs` `accuracy_tests`:
  - rank and orthonormality of the SVD
  - exact ⟨Z_i⟩ when χ covers the Schmidt rank
  - error that shrinks with χ while the norm is preserved
  - deterministic truncation

#### Quantum documentation matches the code (audit drift D1–D26)
- `docs/QUANTUM_SIMULATION.md` has a new **Builtin Reference** covering all 82 builtins: arguments, return values, pure-backend and type-signature support, and caps. The test `fuzz_dispatch_reference_documents_every_builtin` fails if a builtin is added to `dispatch.rs` without a row.
- Corrected claims:
  - "every builtin is type-checked": 65 of 82 have signatures, and `cjcl run` does not type-check;
  - pure backend "CJC all the way down", "modifiable without recompiling", and "AD integration": it is a second Rust implementation with read-only inspection;
  - "both backends bit-identical": each backend is bit-identical with itself, and the two agree to 1e-10;
  - SIMD kernels presented as active: nothing calls them;
  - density caps (14 everywhere), stabilizer complexity, and test counts (regenerated);
  - performance tables, now labelled unverified.
- The `cjc-quantum` crate header no longer says "No noise model" or "~25-30 qubits".
- The QML docs say finite differences, not parameter shift.
- The depolarizing docstring states the 4p/3 replacement probability.
- `examples/quantum_simulations/README.md` no longer says density, MPS, stabilizer, QEC, and VQE are unexposed.
- The vault note no longer says "~500K+ LOC" (the crate is ~16K lines).
- `cjcl --version` printed a hard-coded `0.1.4`. It now reports the crate version.
- `bench_20q_dmrg` ran 8 qubits for 3 sweeps. It is renamed `bench_8q_dmrg`, with a matching message.

#### Quantum determinism claims now verified end to end
- `crates/cjc-quantum/tests/cross_platform_golden.rs` hashes the bits of every transcendental-dependent output on both backends. That covers rotation gates, MPS, Trotter, density channels and entropy, QAOA, VQE, QML, and noise scaling. The test runs in the Linux/Windows/macOS CI matrix, and the hash matched on Windows and Linux. The "across platforms" wording in `lib.rs`, `measure.rs`, and `pure.rs` is now backed by this test, and states its one scope limit: angles computed with `cjc-runtime` math builtins.

#### Quantum research stack: `STACK_ROLE_GROUP.md`
- The audit brief cited `docs/quantum_simulation_research_stack/STACK_ROLE_GROUP.md` as its scope authority, but the file did not exist. It is now written in the format of the other phases' role files. It codifies the brief's scope and rules, and records per-role status.

#### Quantum: QAOA optimizer never moved (`cjc-quantum`)
- **`qaoa_maxcut` returned its random initial point.** The optimizer applied a ±π/2 parameter shift to γ and β, but those parameters are *shared* across all cost gates `e^{-iγZZ}` and all mixer gates `e^{-iβX}`. The energy is π-periodic in each of them, so every "gradient" was exactly 0. Across 31 iterations the energy varied by ~1e-14.
- **Fix:** new `qaoa::qaoa_gradient` computes exact gradients with per-gate shifts (`f(θ+π/4) − f(θ−π/4)` per gate, summed over the gates each parameter drives). `build_qaoa_ansatz` output is unchanged (bit-identical).
- **Effect:** on a 4-vertex path (optimum 3) the seeded result goes from 1.439 to 2.609; on an 8-cycle (optimum 8) from 3.859 to 5.685. `qaoa_maxcut` results therefore **change** for all inputs.
- **Test that exposed it:** `qaoa_4_cycle_finds_good_cut` had failed since 66b65bd. That commit fixed `svd_sign_stabilized` for wide matrices; before it, MPS QAOA energies disagreed with a dense statevector (1.52 vs 1.71). The test's old threshold had been calibrated against that wrong state.
- **New tests:** `qaoa_mps_energy_matches_dense_oracle` (fails without the SVD fix), `qaoa_gradient_matches_finite_differences`, and `qaoa_4_path_optimizer_improves_and_matches_dense_oracle`.

#### Quantum: malformed `.cjcl` input no longer crashes the process (`cjc-quantum` dispatch)
- **Nine audited inputs panicked `cjcl` (exit 101), and one aborted on a 16 TiB allocation.** Examples: `density_depolarize(d, 0, 1.5)`, non-adjacent `mps_cnot`, out-of-range `stabilizer_measure`, `density_new(15)`, `mps_new(0)`, `mps_new(-1)`, `mps_ry(m, 0)`, Trotter size mismatch or `n_steps = 0`, and `density_new(20, "pure")`. All now return a runtime error, identically in both executors.
- **Validation at the language boundary:** `dispatch_quantum` now checks, before any backend runs:
  - arity, for every builtin;
  - qubit indices against the state's size and for duplicates;
  - MPS adjacency, probability domains, and finite numbers (NaN/∞ rejected);
  - size caps: density ≤ 14 qubits, now on the pure backend too; MPS ≤ 100,000; stabilizer ≤ 32,768; QEC distance ≤ 1,024.
- **Library APIs are unchanged.** The Rust `assert!` contracts remain but are no longer reachable from `.cjcl`.

#### Quantum: silent defaults are now errors
- These inputs are now runtime errors:
  - `q_cx(c, 0, 0)` and other duplicate-operand gates (previously a silent no-op).
  - `qec_decode` on a surface code (previously applied the repetition decoder and returned a meaningless correction). No surface-code decoder exists yet.
  - `mps_energy` with an unknown Hamiltonian name (previously Ising). `"ising"` is now accepted explicitly.
  - `q_scale_noise` with an unknown noise type (previously depolarizing).
  - A Trotter `order` other than 1 or 2 (previously 1st order).
  - Non-integral float indices such as `mps_h(m, 1.9)` (previously truncated to 1).
  - Non-numeric QML/ZNE array elements and non-0/1 syndrome entries (previously 0.0 / 0).
  - QML sample rows whose length differs from `n_qubits`, and labels ≥ `n_classes`.
- Clearer messages for a pure-backend circuit passed to an unsupported builtin, and for a statevector passed where a circuit is expected.

#### Quantum: LiH Hamiltonian replaced; H₂ documentation corrected
- **`q_fermion_lih` / `lih_hamiltonian()` did not describe LiH.** Its 2-electron ground state was −10.009 Ha, about 2.1 Ha below the true value. Its "nuclear repulsion" constant was −7.4983 (true: +1.027), and its one-body terms were H₂'s.
- It is now a **frozen-core CAS(2,2) STO-3G Hamiltonian at R = 1.546 Å**, generated with PySCF 2.14.0 + OpenFermion 1.8.1 by `docs/quantum_simulation_research_stack/verification/gen_lih_hamiltonian.py`. It has 27 Pauli terms, and its eigenvalues are total energies:
  - HF = −7.8631336887 Ha
  - ground state = −7.8633736643 Ha
- **H₂ coefficients are unchanged.** The docs now state that the H₂ Hamiltonian is electronic-only (add 1/R = 0.713754 Ha). Its ground state matches FCI to 1.75e-4 Ha, but its excited levels are off by 19–24 mHa.
- **New tests:** `tests/beta_tests/quantum/test_quantum_chemistry_reference.rs` asserts the PySCF reference energies through CJC's own expectation path.

#### Quantum: `StabilizerState::to_statevector` returned a zero vector for some states
- It projected |+…+⟩ onto the stabilizer group, which gives zero for states orthogonal to |+…+⟩, such as |−⟩. It now falls back to computational basis states. Found by the new property tests.

#### Quantum test-suite integrity
- The two quantum Bolero targets wrapped their assertions in a discarded `catch_unwind`, so they could never fail. They now assert properly.
- New Bolero target `fuzz_quantum_dispatch_no_panic`.
- New seeded sweep `test_fuzz_quantum_dispatch.rs`: 250 random calls per builtin across all 82 builtins, plus checks that the builtin list matches `dispatch.rs`. It aborts against the previous dispatch code.
- `beta_tests/quantum_prop/` compiled 0 tests. It now holds 8 proptest properties:
  - normalization;
  - inverse circuits;
  - bit-identical replay;
  - MPS ≡ dense, density ≡ dense, and stabilizer ≡ dense;
  - channel trace and purity;
  - eval ≡ MIR on generated `.cjcl` programs.
- Removed three byte-identical duplicate test files (46 tests counted twice, plus one uncompiled orphan copy).
- Quantum demos 04–06 are now in the CI parity gate.
#### Optimizer identity rewrites respect operand types (`cjc-mir`)
- **Strength reduction changed program results on untyped operands.** MIR carries no types, but both optimizers applied identity rewrites as if every operand were an `Int` (or `Bool`): `s * 1 => s` and `s / 1 => s` erased the runtime type error for a String `s`; `s * 2 => s + s` turned that error into `"aa"`; `z + 0 => z` kept `-0.0` where the runtime produces `+0.0` (so `1.0 / w` flipped from `inf` to `-inf`); in the SSA optimizer, `x * 1.0` / `x + 0.0` silently turned an Int into a Float, `x - (-0.0)` flipped `-0.0`, and `true && x`, `x || false`, `!!x`, `--x` erased type errors for non-Bool / non-numeric `x`.
- **Fix:** a new `StaticKind` classifier (`optimize::static_kind`) proves an expression's kind *if it succeeds* (Int / Float / Bool; variables and calls are `Unknown`), mirroring the executors' `binop_int` / `binop_float` / `eval_unary` result types. Each rewrite now fires only when it is exact — same type and bits — for that kind: `x + 0` Int only; `x - 0`, `x * 1`, `x / 1` Int or Float with an Int literal (Float literals only for Float `x`, and never `-0.0`); `x * 2 => x + x` for trivial numeric operands; logic identities that return `x` only for Bool `x`; `--x` numeric, `!!x` Bool. The short-circuit rules `false && x => false` and `true || x => true` stay unconditional (`x` is never evaluated).
- **Trade-off:** on untyped variables these rewrites no longer fire. None of them affected executor results or determinism goldens; the full workspace suite is unchanged.
- **Tests:** unit tests for every rule × operand kind in both optimizers; `tests/test_optimizer_identity_parity.rs` checks AST-eval ↔ MIR ↔ `--mir-opt` ↔ default-pass pipeline parity (verified to fail against the old behaviour).

#### Data DSL integer arithmetic no longer panics (`cjc-data`)
- **`DExpr` integer `/` by zero panicked** ("attempt to divide by zero") in both the row evaluator (`eval_binop`) and the vectorized column evaluator (`vectorized_binop`), and `i64::MIN / -1` and overflowing `+ - *` panicked too (the latter in debug builds). Integer arithmetic no longer panics (overflow is an error, see "Integer overflow" above), and division by zero returns an `invalid operation: integer division by zero` error — byte-identical from both evaluators.

#### Fuzz targets can fail again — and the bugs they had been hiding
- **Bolero fuzz targets were unable to fail.** ~37 targets in `tests/bolero_fuzz/` wrapped their bodies in `let _ = panic::catch_unwind(..)`, discarding every panic and failed assertion. They now run directly (determinism / oracle / parity properties) or assert `catch_unwind(..).is_ok()` naming the input (panic-freedom properties). Each target was verified to fail when its property is deliberately broken. The three `hybrid_streaming_fuzz` targets were additionally vacuous — their decoder required ≥ 4096 input bytes, so every case returned early — and now expand inputs of any length.
- **New grammar-aware program generator** (`tests/bolero_fuzz/program_gen.rs`): random bytes almost never parse, so the MIR-verifier / AST / optimizer-parity targets had only ever checked the empty program. Generated programs (typed state, helper fns, `if`/`for`, int edge values, `/ % **`) now feed those targets plus two new ones: `fuzz_generated_programs_parse` and `fuzz_generated_eval_mir_parity` (AST-eval ↔ MIR-exec output parity, prime directive 7).
- **Lexer panicked on non-ASCII input** (`cjc-lexer`): an unexpected multi-byte UTF-8 character outside a literal left the byte cursor mid-character and slicing the source panicked (`"aʄ1"`). Also `b'é'` and `b'\x즉'`. The lexer now maintains the "cursor is on a char boundary" invariant and reports one `E0002`/`E0004` diagnostic naming the real character.
- **Non-ASCII text in literals was mangled** (`cjc-lexer`, `cjc-parser`): string, f-string, raw-string and regex literal contents were pushed one byte per `char`, so `"é"` became `"Ã©"` (double-encoded through f-strings), `len("é")` was 4 instead of 2, and `/é/` could never match `"café"`. Literal text now reaches both executors verbatim.
- **`i64::MIN / -1` and `i64::MIN % -1` panicked** ("attempt to divide with overflow") in both executors and in both constant folders; **`-i64::MIN` panicked in debug builds**. `MIN % -1` is 0; `MIN / -1` and `-MIN` are errors (see "Integer overflow" above).
- **Optimizer changed program results** (`cjc-mir`): (1) int `**` was folded with an exact `wrapping_pow` while both executors compute it through f64 (saturating), so `--mir-opt` printed different numbers beyond 2^53 (`3 ** 39`, `3 ** 40`); both now give the exact result, or an error if it does not fit. (2) Strength reduction rewrote `x * 0 => 0` for any `x`, erasing runtime errors (`(0 % 0) * 0`) and turning `tensor * 0` into `Int 0`; it now applies only to operands that are certainly-`Int` and cannot fail. `x * 2 => x + x` no longer duplicates non-trivial operands (a call would run twice).
- **MIR-exec tail calls escaped their expression** (`cjc-mir-exec`): any body whose result was a direct call was treated as a tail call, including `if`-expression branches nested in a call argument and loop bodies. At top level this surfaced as `Err(TailCall)`; inside a function the trampoline jumped to the callee mid-expression and **silently returned the wrong value** (`add(1, if c { inc(10) } else { 0 })` returned 11, not 12). Tail position is now tracked explicitly (function body → result `if`/`match`/block branches); genuine tail recursion is still trampolined (200k-deep recursion verified).
- **ABNG `density_score` returned NaN** (`cjc-abng`) for extreme-but-finite features: the Welford variance and `diff²` both overflowed to `+inf` and `inf / inf = NaN`. The Mahalanobis term now rescales on that path only (ordinary scores stay bit-identical) and saturates to `density = 1.0`.
- **Tests:** new `tests/test_unicode_literals.rs`, `tests/test_int_arith_edge_parity.rs`, `tests/test_tail_call_position.rs` (all eval ↔ MIR ↔ MIR-opt parity), lexer / optimizer / density unit regressions, and a generator coverage check (most generated programs must run to completion). The frozen-dictionary fuzz oracle was corrected to the documented contract (a known value resolves to its existing code after `freeze`; only unknown values are rejected).

#### Executor parity: calling a closure/function value bound to a local (`cjc-eval`)
- **Closed an AST-eval ↔ MIR-exec parity gap** (determinism invariant 7). Calling a closure held in a local — `let f = |x: i64| x + offset; f(i)` — raised `runtime error: undefined function \`f\`` under the AST tree-walk interpreter (`cjcl run`), while the MIR executor (`cjcl run --mir-opt`) evaluated it correctly. Both executors now produce byte-identical output.
- **Cause:** `cjc-eval::dispatch_call` resolved a callee name only against registered functions and builtins; it never consulted the scope chain for a variable holding a `Value::Closure` / `Value::Fn`. `cjc-mir-exec::dispatch_call` already did. The fix mirrors that branch: when a name is neither a user function nor a known builtin, look it up in scope and dispatch through it (prepending the captured env for closures). The `eval_call` catch-all (arbitrary-expression callees) likewise gained the `Value::Closure` arm for symmetry.
- **Higher-order forms** — passing a closure or a named function value as an argument and calling it inside the callee — are covered by the same path and verified at parity.
- **Tests:** 6 new dual-executor parity tests in `tests/test_builtin_parity.rs` (direct call in a loop, no-capture lambda, repeated invocation, closure-as-argument, named-`fn`-value-as-argument, multiple closures in scope). The parity gate now catches this form.

#### Executor parity: lexical capture for escaping closures (`cjc-eval`)
- **Closed the deeper half of the same parity gap.** A closure that *escapes* its defining scope (e.g. returned from a factory) diverged between executors: cjc-eval lowered every lambda to a plain `Value::Fn` and resolved free variables by **dynamic scoping** (whatever was live at the *call* site), while cjc-mir-exec does proper **lexical capture** (the values live at the *creation* site). For `make_adder(5)` returning `|x| x + n`, eval produced `1003`/`undefined variable n` where MIR produced the correct `8`.
- **Fix:** cjc-eval's lambda evaluation now performs closure conversion, mirroring cjc-hir's analysis. It lifts the lambda to a function whose parameters are `[captured…, explicit…]` and snapshots the captured variables' current values into a `Value::Closure { fn_name, env, arity }`. A free name is captured iff it resolves to a live local binding at creation time — so function names, builtins, enum variants, and names `let`-bound inside the body are *not* captured (resolved by name at call time), matching MIR-exec's capture set. Lambdas with no captures still lower to a plain `Value::Fn` (unchanged). The AST free-variable collectors are ported into cjc-eval so the v1 interpreter takes no dependency on the HIR/MIR pipeline.
- **Now-live code:** eval's `Value::Closure` arms in `array_map` / `array_filter` / `array_reduce` / `array_any` / `array_all` (previously unreachable, since eval never produced a `Closure`) now correctly prepend the captured env to per-element arguments.
- **Tests:** 7 further parity tests (escaping factory, post-creation mutation is a snapshot, multiple instances with distinct captures, multi-variable capture, factory closure called in a loop, capturing closure through `array_map`/`array_reduce`). Regression: 460+ tests green across eval, parity, closures, decorators, variadic, vizor, physics_ml, and chess_rl_v2; 0 failures.

## [0.1.11] — 2026-06-02

No entry was written for this version. It added `cjc-locke` (data validation, drift and leakage checks) and its Python package.

## [0.1.10] — 2026-05-23

### Green Compute — Runtime Policy Layer, Adaptive Scheduling & Fused Kernels

A green-compute layer that bounds thermal/CPU load deterministically. The heat/speed knobs **provably never change output** — same seed, same bits, across every profile, thread count, and both executors.

#### Runtime Policy Layer (`cjc-runtime`)
- **`RuntimePolicy`** — thermal profiles via `--profile cool | balanced | max-perf`, a thread cap via `--threads N`, an advisory batch size, audit depth, and a numeric-mode hint. The default is `balanced` (≈ ½ cores), deliberately not "all cores forever."
- **Deterministic energy estimate** — `energy_estimate(flops, bytes)` is a pure function of the workload, never of wall-clock time: same seed → same joules, bit-for-bit. Plus `energy_per_flop` / `energy_per_byte`.
- Policy query/set builtins (`runtime_policy_*`), routed through the shared dispatch so both executors agree.

#### Race-to-Idle Adaptive Scheduling
- Parallel kernels run at full width during short bursts and throttle to the cap only once load is **sustained** — recovering most of the throughput a fixed cap costs while keeping the thermal bound. `--no-adaptive` applies the cap uniformly for reproducible benchmarking.
- **Determinism preserved:** only the *schedule* adapts; thread count, pool size, and chunk count never change the numeric result.

#### Fused Elementwise Kernels (GC-06 Phase 3a)
- `fused_axpy(α, x, y)`, `fused_mul_sub(a, b, c)`, `fused_sub_sq(a, b)` — single-pass kernels that eliminate intermediate tensor allocations (~40% less memory traffic, one allocation instead of two). Bit-identical to the unfused sequence (software two-rounding, **no hardware FMA**).

#### CLI
- New flags applied once at startup across all commands: `--profile`, `--threads`, `--batch-size`, `--audit-mode`, `--no-adaptive`.

#### Fixes
- Renamed the runtime-policy `--audit` flag to `--audit-mode` to avoid colliding with the `abng inspect --audit` subcommand flag.

#### Tests
- 80 new tests (unit, dual-executor parity, property, and fuzz) covering the policy/scheduling layer and the fused kernels.

## [0.1.5] — 2026-04-14

### Physics-Informed Neural Networks (PINNs) & Scientific Machine Learning

CJC-Lang can now solve partial differential equations using neural networks — entirely from scratch, zero external dependencies.

#### PINN Infrastructure (`cjc-ad`)
- **Full MLP architecture** — `DenseLayer`, `Mlp` struct with Xavier-uniform initialization, deterministic forward pass on `GradGraph`
- **8 activation functions** — `Tanh`, `Sigmoid`, `ReLU`, `GELU`, `SiLU`, `ELU`, `SELU`, `SinAct` (sinusoidal activation for periodic PDEs)
- **Physics loss components** — `data_loss_mse()`, `physics_residual_harmonic()`, central finite differences for spatial derivatives
- **`PinnConfig` + `PinnResult` + `TrainLog`** — full training configuration, convergence history, and error metrics

#### 12 PDE Problem Solvers
Each solver trains a neural network to satisfy both boundary conditions and the governing PDE:

| Problem | Type | Domain |
|---------|------|--------|
| Harmonic Oscillator | 1D ODE | Time domain |
| Heat Equation | 1D Parabolic | Spatial |
| Burgers Equation | 1D Hyperbolic | Spatial-temporal |
| Poisson Equation | 2D Elliptic | Spatial |
| Wave Equation | 2D Hyperbolic | Spatial-temporal |
| Helmholtz Equation | 2D Helmholtz | Spatial |
| Diffusion-Reaction | 2D Coupled | Spatial |
| Allen-Cahn | Reaction-diffusion | Phase field |
| Korteweg-de Vries | 1D Dispersive | Soliton dynamics |
| Schrodinger (NLS) | Quantum wave | Complex field |
| Navier-Stokes 2D | Fluid dynamics | Velocity-pressure |
| Burgers 2D | 2D Extension | Multi-dimensional |

#### Optimization Methods
- **Adam optimizer** — β1=0.9, β2=0.999, element-wise with native `adam_step` builtin
- **L-BFGS** — Two-loop recursion for second-order convergence
- **TwoStageOptimizer** — Adam (80% of epochs) → L-BFGS (final 20%) for fast convergence + fine-tuning

#### Graph Reuse for Multi-Epoch Training
- **`reforward()` method** — re-evaluate computation graph with updated inputs without rebuilding
- **`set_tensor()` + `reforward()`** — PINN training builds graph once, updates collocation points per epoch
- Eliminates O(epochs × graph_size) allocations

#### Tests
- **`pinn_correctness.rs`** — L2 error bounds, residual convergence, gradient flow
- **`pinn_expansion_tests.rs`** — 537 tests across all 12 PDE solvers
- **`pinn_parity.rs`** — 188 tests verifying eval/mir-exec produce identical PINN results
- **`pinn_pde_problems.rs`** — 621 tests for PDE-specific validation

### Autodiff Engine Rewrite (v2.4–v2.5)

Major performance overhaul of the reverse-mode automatic differentiation engine:

#### Arena-Based GradGraph (v2.4)
- **Replaced `Vec<Rc<RefCell<GradNode>>>` with flat arrays** — `ops: Vec<GradOp>`, `tensors: Vec<Tensor>`, `param_grads: Vec<Option<Tensor>>`
- **Dead node elimination** — reachability analysis before backward pass; unreachable nodes skipped (20-30% for multi-head networks)
- **Result:** 1.89× backward pass speedup (47% time reduction)

#### In-Place Gradient Accumulation (v2.5)
- **`Tensor::add_assign_unchecked`** — mutates gradient tensors in-place, eliminating ~N/2 tensor allocations per backward pass
- **`backward_collect()`** — batches zero_grad + backward + gradient collection into one call
- **Fused MLP layer** — `GradOp::MlpLayer` collapses transpose + matmul + bias-add + activation into one graph node (3× fewer nodes per layer)
- **Result:** 2.76× total speedup from v2.3 baseline

### Chess RL v2.1–v2.5

In-place upgrade of the chess reinforcement learning benchmark with advanced training infrastructure:

- **Adam optimizer** — native `adam_step` builtin (9× speedup over CJC-Lang scalar loop)
- **A2C with GAE** — Advantage Actor-Critic with Generalized Advantage Estimation
- **Advantage/return whitening, temperature annealing, resignation threshold**
- **31-tensor checkpoint bundle** + CSV training log + Elo-lite rating system
- **PGN export** (long-algebraic notation) + Vizor training curve SVGs
- **Native hot-path kernels** — `encode_state_fast`, `score_moves_batch` (7.7× rollout speedup)
- **Profiling infrastructure** — `profile_zone_start`/`profile_zone_stop`/`profile_dump` builtins
- **10 new builtins:** `adam_step`, `file_append`, `profile_zone_start`, `profile_zone_stop`, `profile_dump`, `encode_state_fast`, `score_moves_batch`, `categorical_sample`, `log`, `exp`

### virtual-frame / TidyView Engine (companion crate)

The TidyView columnar data engine (`virtual-frame` on crates.io) was expanded from 7 modules to 23:

- **Adaptive Dictionary Encoding** — automatic encoding decisions based on cardinality thresholds (4.3× filter speedup, 7.2× memory reduction for low-cardinality columns)
- **Vectorized Expression Kernels** — word-level (64-row) predicate evaluation with AND/OR/NOT fast paths; expression-to-kernel gap reduced from 4.7× to 1.71×
- **Deterministic Join Planner** — automatic strategy selection (SortMerge / BTreeMapHash / NestedLoop) based on sortedness and column types
- **11 new subsystems:** Query Plan Optimizer, Columnar Compression (RLE/Delta/BitPack), Zone Maps, Null-Aware Engine, Parallel Deterministic Execution, .tvf Storage Format, Streaming/Out-of-Core, Advanced Joins (sort-merge/semi/anti/cross), Row Lineage/Provenance

---

## [0.1.4] — 2026-04-06

### Rebrand: CJC → CJC-Lang
- **Project renamed from CJC to CJC-Lang** — the acronym still stands for Computational Jacobian Core
- **CLI command changed from `cjc` to `cjcl`** — all 30 commands now use `cjcl` prefix (e.g., `cjcl run`, `cjcl flow`)
- **File extension changed from `.cjc` to `.cjcl`** — source files, test fixtures, and examples all updated
- **Install command: `cargo install cjc-lang`** — installs the `cjcl` binary
- **Package name on crates.io: `cjc-lang`** (previously `cjc`)
- All documentation, blog posts, and help text updated to reflect the new name

## [0.1.3] — 2026-04-05

### Install Fix
- **`cargo install cjc` now works** — root package now includes binary entry point (v0.1.2 was library-only on crates.io)
- `cjc-cli` refactored to mixed lib+bin crate, exposing `cli_main()` for the root binary

## [0.1.2] — 2026-04-05

### Data Science Foundation, Statistical Completeness & Hardening Phase

#### Hardening & Safety Fixes
- **Eliminated 28 `.unwrap()` calls on GradGraph downcasts** — 14 in `cjc-eval`, 14 in `cjc-mir-exec`; all converted to proper `ok_or_else` error propagation with descriptive `EvalError::Runtime` / `MirExecError` messages
- **Replaced `HashSet` with `BTreeSet`** in `cjc-data/tidy_dispatch.rs` — eliminates last non-deterministic iteration order in the codebase

#### ML Infrastructure (3 new primitives)
- **`embedding(weights, indices)` builtin** — lookup rows from a weight matrix by index; wired in all three places (runtime, eval, mir-exec)
- **`avgpool2d(kh, kw, sh, sw)` tensor method** — 2D average pooling with configurable kernel and stride; complementary to existing `maxpool2d`
- **`batch_indices(dataset_size, batch_size, seed)` builtin** — deterministic mini-batch index generation using SplitMix64; returns array of `[start, end]` pairs

#### New Test Suites (5 files)
- **`test_mir_exec_coverage.rs`** — 20+ parity tests covering MIR executor edge cases
- **`test_parity_stress.rs`** — 50-seed stress tests across program templates
- **`test_ml_infrastructure.rs`** — embedding, avgpool2d, and batch_indices tests with parity verification
- **`test_type_system_props.rs`** — property-based tests (proptest) for type system invariants
- **`test_mir_fuzz.rs`** — fuzz testing for MIR pipeline robustness

#### Language Ergonomic Gaps (6 features)
- **`tanh(x)` standalone builtin** — unified scalar (Float/Int) and Tensor support; `tanh_scalar` retained as alias
- **`relu(x)` standalone builtin** — scalar (Float returns max(0,x), Int returns max(0,x)) and Tensor support
- **`reshape(tensor, shape)` builtin** — reshape tensors to new dimensions (uses existing `Tensor::reshape`)
- **`as` type casting** — `x as f64`, `x as i64`, `x as bool`, `x as String`; desugars to builtin calls in HIR; high precedence (like Rust); supports chained casts (`x as i64 as f64`)
- **Tuple field access** — `t.0`, `t.1`, etc. for direct tuple element access without `match` destructuring; works in both eval and mir-exec
- **`tensor_slice(t, starts, ends)` and `slice(t, dim, start, end)` builtins** — zero-copy tensor slicing along all dims or a single dim
- **`int()` / `float()` accept Bool** — `int(true) → 1`, `float(false) → 0.0` (enables `as` casting from bool)
- **40 new integration tests** in `test_feature_gaps.rs` — all with eval/mir-exec parity verification and determinism checks

#### NA Type (Missing Values)
- **`NA` literal** across full compiler pipeline (lexer, parser, AST, HIR, MIR, eval, mir-exec, snap, types)
- **SQL-style NA semantics:** `NA == NA → false`, `NA != NA → true`, arithmetic propagation (`NA + x → NA`)
- **Logical propagation:** `NA && true → NA`, `NA || false → NA`
- **Builtins:** `is_na(val)`, `drop_na(arr)` for NA detection and removal
- **`coalesce()` upgraded** to support both scalar mode (`coalesce(NA, 42) → 42`) and array mode
- **Snap serialization:** `TAG_NA = 0x18` for binary round-trip, JSON encodes as `null`

#### Array Higher-Order Functions
- **11 new HOFs** implemented in BOTH executors (eval + mir-exec) for full parity:
  - `range(end)`, `range(start, end)`, `range(start, end, step)` — integer range generation
  - `array_map(arr, fn)` — transform each element
  - `array_filter(arr, fn)` — keep elements matching predicate
  - `array_reduce(arr, init, fn)` — fold with accumulator
  - `array_any(arr, fn)` / `array_all(arr, fn)` — short-circuit predicates
  - `array_find(arr, fn)` — first match or `NA`
  - `array_enumerate(arr)` — index-value tuples
  - `array_zip(arr_a, arr_b)` — pairwise tuples
  - `array_sort_by(arr, key_fn)` — deterministic key-based sort
  - `array_unique(arr)` — deduplicate preserving order
- All HOFs support both named functions and closures with captured environments

#### Function-as-Value
- **Named function references:** `fn double(x: i64) -> i64 { ... }` can be passed as `array_map(arr, double)`
- Eval executor now resolves function names to `Value::Fn` when used as expressions (mir-exec already supported this)

#### Categorical / Factor Data
- **6 new builtins** for categorical data manipulation:
  - `as_factor(string_arr)` — encode string array to Factor struct (levels + codes)
  - `factor_levels(f)` / `factor_codes(f)` — extract components
  - `fct_relevel(f, new_order)` — reorder factor levels
  - `fct_lump(f, n)` — lump rare levels into "Other"
  - `fct_count(f)` — count observations per level
- Factor represented as `Struct { name: "Factor", levels: [...], codes: [...] }`
- Deterministic: level order preserved from first appearance, BTreeMap for frequency counting

#### DataFrame Inspection Methods
- **7 new TidyView methods** for data exploration:
  - `.head(n)` / `.tail(n)` — formatted first/last N rows (default 10)
  - `.shape()` — returns `(nrows, ncols)` tuple
  - `.columns()` — alias for column_names, returns string array
  - `.dtypes()` — returns Struct mapping column names to type strings
  - `.describe()` — statistical summary (count, mean, std, min, 25%, 50%, 75%, max for numeric; count, unique, top for string/categorical)
  - `.glimpse()` — transposed column view with types and first 8 values
- `describe()` uses Kahan summation for numerically stable mean/std computation

#### Tests
- **65 new integration tests** across 3 test files:
  - `test_na_type.rs` — 43 tests: NA semantics, array HOFs, categorical builtins, parity + determinism
  - `test_dataframe_inspect.rs` — 12 tests: shape, columns, dtypes, head, tail, describe, glimpse, determinism
  - `test_e2e_pipelines.rs` — 10 tests: realistic data science workflows (survey cleaning, feature engineering, category encoding, NA-aware aggregation, paired data, sorting, functional composition, mixed types, data validation, determinism stress)
- All tests verify eval/mir-exec **parity** (identical output from both executors)
- All tests verify **determinism** (repeated runs produce bit-identical output)
- **All 6,500+ existing tests continue to pass with zero regressions** (4,780 in `cargo test` summary lines)

#### CLI Enhancements
- **`cjc eval "expr"` command** — evaluate single expressions from the command line
- **`--format` flag** — uniform `--format plain|json|csv` across `cjc run` and `cjc eval`
- **Differentiated exit codes** — 0=success, 1=runtime, 2=parse, 3=type/check, 4=parity

#### Statistical Tests (7 new)
- **Normality tests:** `jarque_bera(data)`, `anderson_darling(data)`, `ks_test(data)` — test if data follows normal distribution
- **Variance tests:** `levene_test(groups...)`, `bartlett_test(groups...)` — test equality of variances
- **Effect sizes:** `cohens_d(x, y)`, `eta_squared(groups...)`, `cramers_v(table, r, c)` — measure effect magnitude
- All tests use Kahan summation for numerical stability
- Full chi-squared survival function with regularized incomplete gamma (Lanczos approximation)

#### Sampling & Cross-Validation (7 builtins)
- **`latin_hypercube(n, dims, seed)`** — space-filling quasi-random sampling (already existed, now exposed)
- **`sobol_sequence(n, dims)`** — low-discrepancy sequence for numerical integration
- **`train_test_split(n, test_frac, seed)`** — deterministic train/test splitting
- **`kfold_indices(n, k, seed)`** — k-fold cross-validation index generation
- **`bootstrap(data, n_resamples, stat_fn, seed)`** — bootstrap CI with point estimate, 95% CI, and SE
- **`permutation_test(x, y, n_perms, seed)`** — non-parametric permutation test for group differences
- **`stratified_split(labels, test_frac, seed)`** — stratified train/test split preserving class proportions
- All samplers use deterministic seeded shuffling (Fisher-Yates)

#### REPL Enhancements
- **`:vars`** — alias for `:env`, show current variable bindings
- **`:time <expr>`** — time an expression and display elapsed duration
- **`:describe <expr>`** — statistical summary (count, mean, std, min, 25%, 50%, 75%, max) for numeric arrays
- **`:save <file>`** — save REPL session to file
- **`:load <file>`** — load and execute a CJC source file in the REPL

#### Additional Tests
- **26 new integration tests** in `test_phase3_stats_sampling.rs`:
  - Normality tests with known normal and skewed data
  - Effect size validation (large/small/no effect)
  - Variance test correctness
  - Sampling shape and determinism verification
  - Bootstrap CI and permutation test validation
  - Stratified split class proportion preservation
  - All tests verify eval/mir-exec parity

## [0.1.1] — 2026-04-02

### Quantum Hardening Phase 3

- **Jordan-Wigner transformation** (`fermion` module): Pauli algebra, `PauliTerm` with multiply/weight, `jw_one_body`/`jw_two_body` transforms, pre-built H₂ and LiH molecular Hamiltonians, Kahan-summed expectation values
- **Suzuki-Trotter time evolution** (`trotter` module): 1st-order (Lie-Trotter) and 2nd-order (Strang splitting) product formulas, diagonal Pauli rotation optimization, Trotter error bounds
- **Zero-Noise Extrapolation** (`mitigation` module): Richardson extrapolation with Vandermonde solve (partial pivoting), linear 2-point extrapolation, noise scaling for depolarizing/dephasing/amplitude-damping channels, `run_zne` workflow helper
- **MPS canonical form**: `left_canonicalize`, `right_canonicalize`, `mixed_canonicalize` via SVD-based orthogonalization with sign stabilization
- **MPS SWAP networks**: `apply_gate_swap_network` for arbitrary-distance 2-qubit gates, `apply_two_qubit_gate` for 4×4 unitary on adjacent sites
- **Pure CJC backends**: `PureFermionicHamiltonian`, `pure_h2_hamiltonian`, `pure_trotter_evolve`, `pure_richardson_extrapolate` — all inspectable, AD-compatible
- **Dispatch wiring**: `q_fermion_h2`, `q_fermion_lih`, `q_fermion_expectation`, `q_trotter_evolve`, `q_trotter_error`, `q_zne_mitigate`, `q_zne_linear`, `q_scale_noise`, `mps_left_canonicalize`, `mps_right_canonicalize`, `mps_mixed_canonicalize`, `mps_swap`
- **52 new unit tests** across fermion, trotter, and mitigation modules
- **46 new integration tests** in `tests/beta_tests/hardening/` (fermion, trotter, mitigation, dual-mode parity)
- **2 new Bolero fuzz targets**: `fuzz_fermion_expectation_determinism`, `fuzz_zne_richardson_determinism`

### AST Evolution v0.3

- **AST Visitor trait** (`visit` module): read-only `AstVisitor` trait with `walk_*` functions covering all 35 `ExprKind`, 9 `StmtKind`, 11 `DeclKind`, and 9 `PatternKind` variants
- **AST Metrics** (`metrics` module): single-pass structural statistics via visitor — node counts, depth measurements, operator frequencies, feature-presence flags
- **AST Validation** (`validate` module): lightweight structural checks — break/continue outside loop, duplicate params/fields, empty match, unreachable code after return, nesting depth limit
- **AST Inspect** (`inspect` module): deterministic text dumps — `dump_ast_summary`, `dump_ast_metrics`, `dump_validation_report`, `dump_expr_tree`
- **Node utility methods** (`node_utils` module): `Expr::child_count`, `is_literal`, `is_place`, `is_compound`; `Block::is_empty`, `stmt_count`, `has_trailing_expr`; `Program::function_count`, `struct_count`, `has_main_function`
- **27 new unit tests** in cjc-ast across 5 modules
- **25 new integration tests** for visitor, metrics, validation, and inspect
- **2 Bolero fuzz targets**: `fuzz_ast_validator`, `fuzz_ast_metrics`

### MIR/CFG/SSA Evolution v0.3

- **SchedulePlan metadata** on loops: descriptive-only execution schedule hints (`SequentialStrict`, `DescriptiveTiled`, `DescriptiveVectorized`, `DescriptiveMaterializeBoundary`, `DescriptiveStaticPartition`) — non-semantic
- **AccumulatorSemantics enum** on reductions: classifies required accumulator type (`Plain`, `Kahan`, `Binned`, `RuntimeDefined`)
- **Enriched LoopInfo**: `is_countable`, `trip_count_hint`, `num_exits`, `schedule` fields
- **Enriched ReductionInfo**: `reassociation_forbidden`, `strict_order_required`, `accumulator_semantics` fields
- **SSA loop/reduction overlay** (`ssa_loop_overlay` module): maps SSA definitions to loops, identifies loop-carried variables, cross-references reductions with SSA accumulators
- **Inspect/diagnostics module** (`inspect` module): deterministic text dumps for loop trees, reduction reports, legality reports, and schedule summaries
- **Expanded legality verifier**: schedule metadata consistency checks, reduction metadata cross-validation
- **14 new integration tests** for schedule metadata, inspect diagnostics, and enriched metadata
- **9 new unit tests** across `ssa_loop_overlay` and `inspect` modules

### CLI Phase 3 — Compiler Visibility & Verification (10 new commands)

- `cjc emit` — dump AST/HIR/MIR intermediate representations with `--opt` and `--diff`
- `cjc explain` — show desugared HIR forms with function signatures and NoGC annotations
- `cjc gc` — GC analysis with allocation timeline and stability checks
- `cjc nogc` — static NoGC verification per function
- `cjc audit` — numerical hygiene analysis (naive summation, float equality, division-by-zero)
- `cjc precision` — f64 vs f32 precision analysis with relative error reporting
- `cjc lock` — deterministic lockfile generation and cross-platform verification
- `cjc parity` — dual-executor parity checker (eval vs mir-exec)
- `cjc test` — native test runner discovering `test_` functions and `@test` decorators
- `cjc ci` — full CI diagnostic suite (doctor + proof + parity + test + nogc)

### Enhanced CLI Commands

- `cjc mem` — added `--nogc`, `--mir`, `--eval` flags
- `cjc bench` — added `--nogc`, `--mir`, `--eval` flags
- `cjc proof` — added `--seeds` multi-seed mode
- `cjc doctor` — added `--strict` flag for CI pipelines
- `cjc view` — hash display now opt-in via `--hash`

### Design Decisions

- All Pauli terms stored in `Vec` (not HashMap) for deterministic iteration
- Complex arithmetic via `mul_fixed` (no FMA) throughout
- Kahan summation for all floating-point reductions
- MPS canonical form via sign-stabilized SVD preserves bit-identical determinism
- SchedulePlan is strictly non-semantic — the executor ignores it entirely
- All new AST/MIR modules are additive overlays — no existing code paths modified
- Phase 3 CLI commands are read-only analysis tools — they do not modify source files

## [0.1.0] — 2026-03-27

### Added

- **Core language:** functions with type annotations, closures, while/for loops, if/else (statement and expression), pattern matching, structs, enums, traits, generics
- **Type system** with inference, 25+ value types, and generic support
- **Dual execution:** AST tree-walk interpreter (`cjc-eval`) and MIR register-machine executor (`cjc-mir-exec`) with full parity
- **MIR optimization pipeline:** constant folding, strength reduction, DCE, CSE, LICM
- **SSA construction** (Cytron minimal) with 6 SSA optimization passes
- **Loop analysis**, reduction analysis, and legality verification infrastructure
- **282+ builtin functions** across math, string, array, tensor, statistics, and I/O
- **Deterministic execution:** SplitMix64 RNG, Kahan/Binned accumulators, BTreeMap everywhere — same seed = bit-identical output
- **Automatic differentiation:** forward-mode dual numbers and reverse-mode tape with gradient graphs
- **DataFrame library** (tidyverse-inspired): filter, select, mutate, group_by, summarize, join
- **Tensor operations** with SIMD acceleration (no FMA for bit-reproducibility)
- **Sparse linear algebra:** CSR format, SpMV, basic iterative solvers
- **NFA-based regex engine** (zero external dependencies)
- **Binary serialization** (`cjc-snap`)
- **Grammar-of-graphics visualization** (`cjc-vizor`)
- **NoGC verification** pass for allocation-free code paths
- **Escape analysis** for automatic memory tier selection (Stack/Arena/Rc)
- **CLI** with run, repl, check, lex, parse, ast, hir, mir, inspect, schema, bench, and diagnostic commands
- **5,600+ tests** with determinism verification

### Known Limitations

- Single-file programs only (module system is incomplete)
- Visibility modifiers (`pub`/`priv`) parsed but not enforced
- Parser recovery limited to top-level declarations
- Range type exists in type system but no `Value::Range` at runtime
- Some CLI subcommands are stubs (marked experimental)
