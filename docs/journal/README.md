# Change journal

One entry per behaviour-changing CJC change, written with the `cjc-change-journal` skill
(`skills/cjc-change-journal/`). Each entry carries verification (Scholium ledger hashes, Lean
theorems, certificates), measurements with noise floor, the teacher consulted and the weakness
not copied, and an interview version that serves as the answer key for the learning gate.

| # | Title | Date | Findings |
| --- | --- | --- | --- |
| [0001](0001-binned-dot-no-alloc.md) | Exact dot without allocation; accumulator bookkeeping out of memory | 2026-12-14 | A-15 (partial), G-1, G-2, G-3, C-21 |
| [0002](0002-fixed-tree-matmul.md) | Matmul on one fixed reduction tree (batch invariance) | 2026-12-15 | A-05, H-1, Scholium job 0005, C-15, C-22, M3 (partial) |
| [0003](0003-thermal-layer-contract.md) | Thermal-layer contract: partition vs schedule | 2026-12-16 | H-8, program goal 5 |
| [0004](0004-determinism-checklist-audit.md) | PyTorch checklist, batch invariance, `--mir-opt` miscompiles | 2026-12-16 | H-12, H-15, H-16, H-17, C-27, C-28, C-29 |
| [0005](0005-philox-keys-fma-libm-guards.md) | Philox keys; guards for no FMA and no platform libm | 2026-12-17 | H-6, H-7, H-18, C-30, C-31, C-32 |
| [0006](0006-determinism-property-tests.md) | Determinism property tests; forced-schedule hook; `cjc-detcheck` | 2026-12-17 | H-8, C-33, C-34 |
| [0007](0007-lean-fixed-tree-scheduler-independence.md) | Lean: fixed-tree reduction is scheduler-independent (model) | 2026-12-18 | C-35, program Phase 1 step 7 |
| [0008](0008-differential-fuzzer.md) | Differential fuzzer for the executors; five parity bugs fixed, B6 narrowed | 2026-12-18 | H-15, C-36, C-37, program Phase 2 step 1 |
| [0009](0009-schedule-and-rewrite-checks.md) | The fuzzer checks CJC against itself: schedules and rewrites | 2026-12-19 | C-38, C-39, program Phase 2 step 2 |
| [0010](0010-tensor-scalar-division.md) | Dividing a tensor by a scalar, and `mean_axis`, round once | 2026-12-19 | C-39, program Phase 2 Q6 |
| [0011](0011-teachers.md) | NumPy, Julia and R judge what CJC computes; `df.view()` keeps integers in MIR | 2026-12-19 | C-40, C-41, program Phase 2 step 3 |
| [0012](0012-power-sort-join.md) | Integer power is exact, NaN sorts last, joins invent no category | 2026-12-19 | C-40, C-41 |
| [0013](0013-gradients.md) | PyTorch, JAX, exact arithmetic and Scholium judge the gradients; three wrong gradients fixed | 2026-12-19 | C-42, program Phase 2 step 4 |
| [0014](0014-coverage-archive-memory.md) | Coverage, an archive of program kinds, AddressSanitizer; four memory errors fixed | 2026-12-19 | C-43, C-44, program Phase 2 step 5 |
| [0015](0015-fuzzer-baseline.md) | The baseline an evolved search must beat; Phase 2 report | 2026-12-19 | C-45, program Phase 2 step 6 |
| [0016](0016-cross-entropy-gradient.md) | The `cross_entropy` gradient is right for targets with any sum | 2026-12-19 | C-42, G1 of journal 0013 |
| [0017](0017-ln-silu-one-rounding.md) | `ln` and `silu` round the same way on every path | 2026-12-19 | C-42, G2 and G3 of journal 0013 |
| [0018](0018-power-of-zero-slope.md) | The slope of `x^0` is 0, also at 0 | 2026-12-19 | C-42, G4 of journal 0013 |
| [0019](0019-batch-norm-per-feature.md) | `batch_norm` normalises each feature | 2026-12-19 | C-42, H-16, G5 of journal 0013 |
| [0020](0020-nan-in-max-min-relu.md) | `max`, `min` and `relu` let NaN through | 2026-12-19 | C-40, T3 of journal 0011 |
| [0021](0021-var-std-overflow.md) | `var` and `std` do not overflow needlessly | 2026-12-19 | C-40, T4 of journal 0011 |
| [0022](0022-nan-in-clamp-argmax-windows.md) | `clamp`, `argmax`, running and sliding extrema let NaN through | 2026-12-19 | C-40, A-03 |
| [0023](0023-missing-cells-in-joins.md) | A join marks missing cells with NaN | 2026-12-19 | C-41 |
| [0024](0024-csv-column-types.md) | The CSV reader decides a column's type from all its cells | 2026-12-19 | C-46 |
| [0025](0025-group-keys-keep-their-type.md) | Group keys keep the type of their column | 2026-12-19 | C-41 |
| [0026](0026-zero-keys.md) | -0 and 0 are one key | 2026-12-19 | C-41 |
| [0027](0027-zero-ranks.md) | -0 and 0 are tied in ranks | 2026-12-19 | C-47 |
| [0028](0028-auc-ties.md) | `auc_roc` counts a tie as half a win | 2026-12-19 | C-47 |
| [0029](0029-rank-test-ties.md) | p-values of the rank tests are corrected for ties | 2026-12-19 | C-47 |
| [0030](0030-lazy-view.md) | a lazy view gives what its steps give | 2026-12-19 | C-48 |
| [0031](0031-grouped-median-nan.md) | a group with a NaN has no median | 2026-12-20 | C-49 |
| [0032](0032-nan-order.md) | NaN has one place in every sort | 2026-12-20 | C-50 |
| [0033](0033-charts-missing-values.md) | charts leave out missing values | 2026-12-20 | C-51 |
| [0034](0034-nan-p-values.md) | an unknown p-value stays NaN | 2026-12-20 | C-52 |
| [0035](0035-bartlett.md) | Bartlett's test | 2026-12-20 | C-53 |
| [0036](0036-f-test.md) | the F-test picks the right tail | 2026-12-20 | C-54 |
| [0037](0037-distribution-edges.md) | distribution functions at their edges | 2026-12-20 | C-55 |
| [0038](0038-large-parameters.md) | distribution functions for large parameters | 2026-12-20 | C-56 |
| [0039](0039-quantiles.md) | quantiles far out and near the middle | 2026-12-20 | C-57 |
| [0040](0040-normal-ppf.md) | the normal quantile to the last digits | 2026-12-20 | C-58 |
| [0041](0041-fuzzer-rerun.md) | the fuzzer and Scholium again, after 0033 to 0040 | 2026-12-20 | |
| [0042](0042-small-p-values.md) | very small p-values keep their digits | 2026-12-20 | C-59 |
| [0043](0043-fuzzer-statistics.md) | the fuzzer generates statistics functions | 2026-12-20 | C-60 |
| [0044](0044-open-findings.md) | four open findings of Phase 2, fixed | 2026-12-20 | C-61 |
| [0045](0045-same-outcome.md) | `same_outcome` is written; Phases 1 and 2 merge before their gates | 2026-12-20 | C-36 |
| [0046](0046-one-rule-per-op.md) | one copy of each derivative rule, and one backward pass | 2026-12-20 | C-62 |
| [0047](0047-sigmoid-tanh-tails.md) | the gradients of sigmoid and tanh keep their digits in the tails | 2026-12-20 | C-63 |
| [0048](0048-exact-second-order.md) | second order is exact (forward-over-reverse) | 2026-12-20 | C-64 |
| [0049](0049-rules-cross-check.md) | every derivative rule against ChainRules, JAX and a 60-digit reference | 2026-12-21 | C-65, C-66 |
| [0050](0050-ad-as-transform.md) | AD as a compiler transform: design only, not now | 2026-12-21 | C-67 |
| [0051](0051-autodiff-spec.md) | the autodiff specification, one row per op | 2026-12-21 | C-68 |
| [0052](0052-scholium-jobs-closed.md) | Scholium jobs 0001-0003 closed; per-kind gate checks | 2026-12-21 | C-69 |
| [0053](0053-rewrite-contract.md) | the rewrite contract; no signaling NaNs | 2026-12-21 | C-70 |
| [0054](0054-egraph-core.md) | CJC's own e-graph | 2026-12-21 | C-71 |
| [0055](0055-egraph-pass.md) | the egraph pass, R1-R15 by equality saturation | 2026-12-22 | C-72 |
| [0056](0056-rewrite-certificates.md) | certificates for the rewrite rules (Z3, Lean, Scholium job 0008) | 2026-12-22 | C-73 |
| [0057](0057-egraph-properties.md) | the Kani properties, as property tests | 2026-12-22 | C-74 |
| [0058](0058-adt-exhaustiveness.md) | unit variants in eval (F1), Maranget exhaustiveness, typed indices | 2026-12-22 | C-75, C-76 |
| [0059](0059-measured-again.md) | performance measured again; the gap list refreshed | 2026-12-23 | C-77, C-78 |
| [0060](0060-writes-in-place.md) | element writes in place; a map cannot contain itself | 2026-12-23 | C-79 to C-81 |
| [0061](0061-memoize-keys.md) | `@memoize` returned another function's result | 2026-12-24 | C-82 |
| [0062](0062-recursion-limit.md) | deep recursion stops with an error instead of a crash | 2026-12-24 | C-83 |
| [0063](0063-register-code.md) | register code for numeric functions, with a linear-scan allocator | 2026-12-24 | C-84 |
| [0064](0064-planner-scaling.md) | the optimizer's planner no longer grows with the fourth power of the program | 2026-12-24 | C-85 |
| [0065](0065-cheap-tensor-operations.md) | a tensor operation allocates twice, not ten times | 2026-12-24 | C-86 |
| [0066](0066-fewer-small-allocations.md) | fewer small allocations, and three memory ideas not built | 2026-12-24 | C-87 |
| [0067](0067-accuracy-bounds.md) | how wrong can `matmul`, `dot`, `sum` and `exp` be? | 2026-12-24 | C-88 |
| [0068](0068-executor-differences.md) | two programs that the executors did not agree on | 2026-12-24 | C-89 |
| [0069](0069-mish-tail.md) | `mish` was zero where it should be small | 2026-12-24 | C-90 |
| [0070](0070-search-engine.md) | a search engine that gives the same run twice | 2026-12-25 | C-91 |
| [0071](0071-formula-search.md) | a search that finds the formulas people found | 2026-12-25 | C-92, C-93 |
| [0072](0072-gelu-slope.md) | GELU's slope, a target without a known answer | 2026-12-25 | C-94 |
| [0073](0073-breeding-programs.md) | breeding test programs, and what that did not improve | 2026-12-25 | C-95 |
| [0074](0074-rule-search.md) | a search for rewrite rules, and why none was added | 2026-12-25 | C-96 |
| [0075](0075-adopting-the-formulas.md) | adopting the formulas the search found: GELU, SiLU's slope, `mish` | 2026-12-25 | C-97 |
| [0076](0076-the-label-that-blocked-register-code.md) | one line kept a function out of register code, and why no test saw it | 2026-12-26 | C-98 |
| [0077](0077-two-lambdas-one-name.md) | with `--mir-opt`, two lambdas could become one, and a lambda could overwrite its caller's variable | 2026-12-26 | C-99 |
| [0078](0078-kinds-in-mir.md) | MIR knows what a variable holds, checked against 2.2 billion real values | 2026-12-26 | C-100 |
| [0079](0079-register-code-with-arrays.md) | a prototype: register code for functions with arrays, 6.7 times faster on the PINN example | 2026-12-26 | C-101 |
| [0080](0080-one-register-code.md) | one register code for numbers, arrays, tensors and strings; 8.6 times faster on the PINN example | 2026-12-26 | C-102 |
| [0081](0081-method-calls-in-register-code.md) | method calls in register code; 1.7 times faster on the reinforcement learning example | 2026-12-26 | C-103 |
| [0082](0082-executors-without-known-differences.md) | casts, 20 methods and error texts are the same in both executors; a sweep checks every name | 2026-12-26 | C-104 |
| [0083](0083-bastion-can-be-imported.md) | the library's functions are `pub`, six duplicates of builtins removed, tests use the shipped files | 2026-12-26 | C-105 |
| [0084](0084-importing-libraries.md) | `pub import`, calls through a module, errors for ambiguous names and missing modules | 2026-12-27 | C-106 |
| [0085](0085-digits-in-the-tail.md) | `norm_sf`, `norm_logsf` and `exp_ppf` keep their digits in the tails | 2026-12-27 | C-107 |
| [0086](0086-a-length-from-a-file.md) | `snap_load` returns an error for a length that overflows | 2026-12-27 | C-108 |
| [0087](0087-data-that-points-outside-itself.md) | The decoder refuses category codes and sparse indices that point outside the data | 2026-12-27 | C-109 |
| [0088](0088-a-limit-that-came-too-late.md) | The regex size limit holds while a pattern is compiled | 2026-12-27 | C-110 |
| [0089](0089-unknown-is-not-pure.md) | All 782 builtins have known effects; 466 were missing | 2026-12-27 | C-111 |
| [0090](0090-pin-what-you-run.md) | Compiler, CI actions and dependencies are pinned and checked; CI proves the rewrite rules | 2026-12-27 | C-01, C-112 |
| [0091](0091-no-match-or-no-pattern.md) | A broken regex pattern is an error, not "no match" | 2026-12-27 | C-113 |
| [0092](0092-names-that-were-taken.md) | `col` is a normal name; Vizor works in programs with several files | 2026-12-27 | C-114, C-115 |
| [0093](0093-the-same-and-equal.md) | One rule for `==`, `!=` and `assert_eq`; new builtin `sum` | 2026-12-27 | C-116, C-117 |
| [0094](0094-a-part-of-a-part.md) | Assignment to a part at any depth; `op=` computes its index once | 2026-12-27 | C-118, C-119 |
| [0095](0095-whose-mean.md) | A function of the main file no longer replaces a builtin inside a library | 2026-12-27 | C-120 |
| [0096](0096-local-wins.md) | A local variable that holds a function wins over a builtin, in both executors | 2026-12-27 | C-121 |
| [0097](0097-whose-x.md) | Wrong results fixed: in `cjc-eval` a function saw its caller's local variables | 2026-12-27 | C-122 |
| [0098](0098-the-loop-that-called-you.md) | Wrong results fixed in MIR: loops and f-strings called the program's own `len` and `to_string` | 2026-12-28 | C-123 |
| [0099](0099-loops-over-vectors.md) | `for x in t` works for tensors with one dimension in both executors | 2026-12-28 | C-124 |
| [0100](0100-what-the-library-claims.md) | A manifest says how well each of Bastion's 56 functions is checked, and `cjcl pkg check` compares it with the files | 2026-12-28 | C-125 |
| [0101](0101-ties-lost-by-rounding.md) | Wrong results fixed: Bastion's permutation tests lost ties by rounding, and p-values were too small | 2026-12-28 | C-126 |
| [0102](0102-which-code-was-checked.md) | A hash for each function covers all that it uses, so a check can be tied to the exact code | 2026-12-28 | C-127 |
| [0103](0103-what-a-label-is-still-worth.md) | Certificates tie a result to the exact code, and an old one no longer counts | 2026-12-29 | C-128 |
| [0104](0104-running-the-evidence-again.md) | `cjcl pkg verify` runs the evidence again and refuses forged proofs | 2026-12-29 | C-129 |
| [0105](0105-what-a-dependency-is-worth.md) | Dependencies, a trust policy and `cjcl pkg audit` | 2026-12-29 | C-130 |
| [0106](0106-testing-the-checker.md) | `cjcl pkg selftest` forges a library in 14 ways; ADR-0071 replaces ADR-0013 | 2026-12-30 | C-131 |
| [0107](0107-a-mean-you-can-trust.md) | Wrong results fixed: `mean` of an array uses the exact sum; counters in the accumulators no longer go back to zero | 2026-12-30 | C-132 |
| [0108](0108-the-library-reduce.md) | The library `reduce`: an exact sum and a fixed tree, with the evidence for each function | 2026-12-30 | C-133 |
| [0109](0109-an-exact-sum-with-a-proof.md) | `sum_exact` and `reduce_tree` are proved in Lean, about models of the code | 2026-12-30 | C-134 |
| [0110](0110-is-it-still-this-code.md) | `cjcl pkg verify --write` no longer renews a proof by itself after a change of the runtime | 2026-12-30 | C-129 |
| [0111](0111-every-float-once.md) | A trial of Kani: one call of the real `add` does what the Lean model says, for every float; one rare call stays open | 2026-12-31 | C-135 |
| [0112](0112-how-wrong-can-it-be.md) | Error bounds for matrix and dot products are proved in Lean, about a model of the kernels; `cjcl pkg verify` checks bounds with Lean | 2026-12-31 | C-136 |
| [0113](0113-a-number-is-never-silently-zero.md) | `1000f64` was 0; literals give their number now, and one that cannot be read is an error | 2026-12-31 | C-137, C-17 |
| [0114](0114-a-whole-number-is-not-an-f64.md) | `half(7)` gave 3 with `x: f64`; a whole number where `f64` is declared is an error now | 2026-12-31 | C-138 |
| [0115](0115-large-values-in-a-small-window.md) | The rolling functions of Bastion lost their digits for large values; each window is calculated from one of its own values now | 2026-12-31 | C-139, C-105 |
| [0116](0116-the-error-every-deviation-shares.md) | Variance, skewness and correlation lost digits near 1e12 because the mean was rounded; the error is measured and taken out at the end | 2026-12-31 | C-140 |
| [0117](0117-a-number-that-does-not-fit.md) | Whole numbers wrapped around; an overflow is an error now, also where the optimizer moved or dropped the calculation | 2027-01-01 | C-141, C-73, C-117 |
| [0118](0118-a-bound-you-can-call.md) | The library `blas`: `vdot`, `axpy`, `gemv` and `gemm` with a proved limit for the rounding error, and `roundings(k)` to compute it | 2027-01-01 | C-142, C-136 |
| [0119](0119-only-the-entries-that-are-there.md) | `spmv` in `blas`: sparse matrix times vector with the proved bound of `matmul`, counted over the stored entries; new builtin `csr_matvec` | 2027-01-01 | C-143, C-142 |
| [0120](0120-the-same-bits-sooner.md) | `vdot`, `gemv`, `axpy` and `spmv` are 1.4 to 11 times faster with the same bits; `compact` for sparse matrices; `gemm` keeps its kernel | 2027-01-01 | C-145, C-144 |
| [0121](0121-where-the-rest-of-the-time-went.md) | A second round: `vdot`, `gemv` and compact `spmv` up to 1.9 times faster again with the same bits; reading a field no longer copies the record | 2027-01-01 | C-146, C-144 |
