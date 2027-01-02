//! Effect Registry -- single source of truth for builtin function effects.
//!
//! Maps every known builtin function name to its [`EffectSet`] flags. This
//! replaces the hardcoded allowlists in `nogc_verify.rs` and `escape.rs`
//! with a single queryable registry.
//!
//! # Architecture
//!
//! The registry is built once via [`builtin_effects`] and cached in a
//! thread-local for fast repeated lookups through [`lookup`]. The NoGC
//! verifier, escape analyser, and optimiser all query this registry
//! instead of maintaining their own lists.
//!
//! Builtins that are **not** registered are treated conservatively by
//! consumers -- the NoGC verifier rejects them and the escape analyser
//! assumes they may capture arguments.
//!
//! # Classification rules
//!
//! | Flag | Meaning |
//! |------|---------|
//! | `PURE` | No side effects, no allocation, deterministic |
//! | `IO` | Prints to stdout, reads/writes files |
//! | `ALLOC` | Creates new heap objects (String, Vec, Tensor, etc.) |
//! | `GC` | Triggers garbage collection (`gc_alloc`, `gc_collect`) |
//! | `NONDET` | Nondeterministic (random, clock, hash-order) |
//! | `MUTATES` | Modifies its arguments in place |
//! | `ARENA_OK` | Result can safely live on a `FrameArena` (non-escaping) |
//! | `CAPTURES` | May store/capture argument references beyond the call |

use std::collections::BTreeMap;

use super::EffectSet;

/// Build the complete builtin effect registry.
///
/// Construct a [`BTreeMap`] mapping every known builtin function name
/// (as used in dispatch) to its [`EffectSet`] flags. The map is ordered
/// deterministically (BTree, not Hash) to guarantee stable iteration.
///
/// # Returns
///
/// A `BTreeMap<&'static str, EffectSet>` covering all registered builtins.
/// Builtins intentionally omitted (e.g. tidy materializing ops) are treated
/// as unknown by consumers, which triggers conservative rejection in the
/// NoGC verifier.
///
/// # Examples
///
/// ```
/// use cjc_types::effect_registry::builtin_effects;
/// use cjc_types::EffectSet;
///
/// let reg = builtin_effects();
/// assert!(reg["sqrt"].is_pure());
/// assert!(reg["gc_alloc"].has(EffectSet::GC));
/// ```
pub fn builtin_effects() -> BTreeMap<&'static str, EffectSet> {
    let mut m = BTreeMap::new();

    // Helper constants for common patterns.
    let pure = EffectSet::PURE;
    let alloc = EffectSet::new(EffectSet::ALLOC);
    let alloc_arena = EffectSet::new(EffectSet::ALLOC | EffectSet::ARENA_OK);
    let io = EffectSet::new(EffectSet::IO);
    let gc = EffectSet::new(EffectSet::GC | EffectSet::ALLOC);
    let _nondet = EffectSet::new(EffectSet::NONDET);
    let nondet_alloc = EffectSet::new(EffectSet::NONDET | EffectSet::ALLOC);
    let mutates = EffectSet::new(EffectSet::MUTATES);
    let mutates_alloc = EffectSet::new(EffectSet::MUTATES | EffectSet::ALLOC);
    let io_alloc = EffectSet::new(EffectSet::IO | EffectSet::ALLOC);

    // -----------------------------------------------------------------
    // GC builtins (trigger GC)
    // -----------------------------------------------------------------
    m.insert("gc_alloc", gc);
    m.insert("gc_collect", EffectSet::new(EffectSet::GC));

    // -----------------------------------------------------------------
    // IO builtins
    // -----------------------------------------------------------------
    m.insert("print", io);
    m.insert("gc_live_count", pure); // query only, no GC

    // -----------------------------------------------------------------
    // Time / nondeterministic
    // -----------------------------------------------------------------
    m.insert("clock", EffectSet::new(EffectSet::IO | EffectSet::NONDET));
    m.insert("Tensor.randn", nondet_alloc);

    // -----------------------------------------------------------------
    // Pure math (scalar) — no allocation, fully deterministic
    // -----------------------------------------------------------------
    for name in &[
        "sqrt", "floor", "int", "float", "isnan", "isinf", "abs",
        "as bool", "as f64", "as i64",
        "log", "exp",
        // Mathematics Hardening Phase: scalar math
        "sin", "cos", "tan", "asin", "acos", "atan", "atan2",
        "sinh", "cosh", "tanh_scalar",
        "pow", "log2", "log10", "log1p", "expm1",
        "ceil", "round",
        "min", "max", "sign",
        "hypot",
        // Mathematics Hardening Phase: constants
        "PI", "E", "TAU", "INF", "NAN_VAL",
        // Mathematics Hardening Phase: vector operations (pure for dot/norm)
        "dot", "norm",
    ] {
        m.insert(name, pure);
    }
    // Mathematics Hardening Phase: vector ops that allocate
    for name in &["outer", "cross"] {
        m.insert(name, alloc);
    }
    // Mathematics Hardening Phase: tensor constructors (allocate)
    for name in &[
        "Tensor.linspace", "Tensor.arange", "Tensor.eye",
        "Tensor.full", "Tensor.diag",
    ] {
        m.insert(name, alloc);
    }
    // Tensor.uniform is nondeterministic (uses RNG)
    m.insert("Tensor.uniform", nondet_alloc);
    // categorical_sample uses the interpreter RNG — nondeterministic + alloc
    m.insert("categorical_sample", nondet_alloc);
    // sample_indices uses RNG — nondeterministic + alloc
    m.insert("sample_indices", nondet_alloc);

    // -----------------------------------------------------------------
    // Type conversion builtins — no allocation, deterministic
    // -----------------------------------------------------------------
    for name in &[
        "f16_to_f64", "f64_to_f16", "f16_to_f32", "f32_to_f16",
        "bf16_to_f32", "f32_to_bf16",
    ] {
        m.insert(name, pure);
    }

    // -----------------------------------------------------------------
    // Assertions — IO (may panic/print), but deterministic
    // -----------------------------------------------------------------
    m.insert("assert", io);
    m.insert("assert_eq", io);

    // -----------------------------------------------------------------
    // Collection queries — no allocation, deterministic
    // -----------------------------------------------------------------
    m.insert("len", pure);
    m.insert("for len", pure);

    // -----------------------------------------------------------------
    // Collection mutations — allocates new collection
    // -----------------------------------------------------------------
    m.insert("push", mutates_alloc);
    m.insert("sort", alloc);
    m.insert("to_string", alloc_arena);
    m.insert("as String", alloc_arena);

    // -----------------------------------------------------------------
    // Tensor construction — allocates tensor buffer
    // -----------------------------------------------------------------
    for name in &[
        "Tensor.zeros", "Tensor.ones", "Tensor.from_vec",
        "Buffer.alloc", "Tensor.from_bytes",
    ] {
        m.insert(name, alloc);
    }

    // -----------------------------------------------------------------
    // Tensor operations — allocate new tensor, deterministic
    // -----------------------------------------------------------------
    for name in &[
        "matmul", "attention",
        "Tensor.softmax", "Tensor.layer_norm",
        "Tensor.relu", "Tensor.gelu",
        "Tensor.bmm", "Tensor.linear", "Tensor.transpose_last_two",
        "Tensor.conv1d", "Tensor.conv2d", "Tensor.maxpool2d",
        "Tensor.binned_sum",
        "Tensor.matmul", "Tensor.add", "Tensor.sub",
        "Tensor.reshape", "Tensor.transpose", "Tensor.neg",
        "Tensor.scalar_mul", "Tensor.mul",
        "Tensor.sum_axis",
    ] {
        m.insert(name, alloc);
    }

    // -----------------------------------------------------------------
    // Tensor queries — no allocation
    // -----------------------------------------------------------------
    for name in &[
        "Tensor.shape", "Tensor.len", "Tensor.get",
    ] {
        m.insert(name, pure);
    }
    m.insert("Tensor.to_vec", alloc); // creates array
    m.insert("Tensor.set", alloc); // COW creates new tensor

    // -----------------------------------------------------------------
    // Tensor views — stack/bitmask only, no heap alloc in the GC sense
    // -----------------------------------------------------------------
    for name in &[
        "Tensor.slice", "Tensor.broadcast_to",
        "Tensor.split_heads", "Tensor.merge_heads", "Tensor.view_reshape",
        "ByteSlice.as_tensor",
    ] {
        m.insert(name, alloc); // allocates tensor buffer but no GC
    }

    // -----------------------------------------------------------------
    // Linalg builtins — allocate result tensors
    // -----------------------------------------------------------------
    for name in &[
        "linalg.lu", "linalg.qr", "linalg.cholesky", "linalg.inv",
    ] {
        m.insert(name, alloc);
    }

    // -----------------------------------------------------------------
    // Sparse tensor ops — allocate result
    // -----------------------------------------------------------------
    for name in &[
        "SparseCsr.matvec", "SparseCsr.to_dense", "SparseCoo.to_csr",
    ] {
        m.insert(name, alloc);
    }

    // v0.1: Broadcasting builtins — allocate new tensors
    m.insert("broadcast", alloc);
    m.insert("broadcast2", alloc);

    // -----------------------------------------------------------------
    // Complex number ops — stack-only, no allocation
    // -----------------------------------------------------------------
    for name in &[
        "Complex.re", "Complex.im", "Complex.abs", "Complex.conj",
        "Complex.norm_sq", "Complex.add", "Complex.mul",
        "Complex.sub", "Complex.div", "Complex.neg", "Complex.scale",
        "Complex.is_nan", "Complex.is_finite",
    ] {
        m.insert(name, pure);
    }
    m.insert("Complex", alloc); // constructor

    // -----------------------------------------------------------------
    // F16 methods — stack-only, no allocation
    // -----------------------------------------------------------------
    for name in &["F16.to_f64", "F16.to_f32"] {
        m.insert(name, pure);
    }

    // -----------------------------------------------------------------
    // Scratchpad / KV-Cache — pre-allocated, no GC
    // -----------------------------------------------------------------
    for name in &[
        "Scratchpad.new", "Scratchpad.append", "Scratchpad.append_tensor",
        "Scratchpad.as_tensor", "Scratchpad.len", "Scratchpad.capacity",
        "Scratchpad.dim", "Scratchpad.clear", "Scratchpad.is_empty",
    ] {
        m.insert(name, alloc); // initial alloc, but no GC
    }

    for name in &[
        "PagedKvCache.new", "PagedKvCache.append", "PagedKvCache.append_tensor",
        "PagedKvCache.as_tensor", "PagedKvCache.clear", "PagedKvCache.len",
        "PagedKvCache.is_empty", "PagedKvCache.max_tokens", "PagedKvCache.dim",
        "PagedKvCache.num_blocks", "PagedKvCache.blocks_in_use",
        "PagedKvCache.get_token",
    ] {
        m.insert(name, alloc);
    }

    for name in &[
        "AlignedByteSlice.from_bytes", "AlignedByteSlice.as_tensor",
        "AlignedByteSlice.was_realigned", "AlignedByteSlice.len",
        "AlignedByteSlice.is_empty",
    ] {
        m.insert(name, alloc);
    }

    // -----------------------------------------------------------------
    // Deterministic Map — no GC, but allocates
    // -----------------------------------------------------------------
    m.insert("Map.new", alloc);
    m.insert("Map.insert", mutates_alloc);
    m.insert("Map.get", pure);
    m.insert("Map.remove", mutates);
    m.insert("Map.len", pure);
    m.insert("Map.contains_key", pure);
    m.insert("Map.keys", alloc);
    m.insert("Map.values", alloc);

    // -----------------------------------------------------------------
    // Tidy view ops — lightweight bitmask/projection, no GC heap
    // Safe inside @nogc (view-only, O(N/64) bitmask or O(K) index)
    // -----------------------------------------------------------------
    for name in &[
        "tidy_filter", "tidy_select", "tidy_mask_and",
        "tidy_nrows", "tidy_ncols", "tidy_column_names",
        "tidy_group_by", "tidy_ungroup", "tidy_ngroups",
        "tidy_slice", "tidy_slice_head", "tidy_slice_tail", "tidy_slice_sample",
        "tidy_distinct",
        "tidy_semi_join", "tidy_anti_join",
        "tidy_relocate", "tidy_drop_cols",
        "tidy_group_by_fast",
        "fct_collapse",
    ] {
        m.insert(name, alloc); // small alloc (bitmask), but no GC
    }

    // -----------------------------------------------------------------
    // Tidy materializing ops — column buffer allocation (NOT safe in @nogc)
    // These are intentionally ABSENT from the registry so that the nogc
    // verifier treats them as unknown → conservative → rejected.
    // -----------------------------------------------------------------
    // NOT registered: tidy_arrange, tidy_summarise, tidy_mutate,
    //   tidy_inner_join, tidy_left_join, tidy_right_join, tidy_full_join,
    //   tidy_inner_join_typed, tidy_left_join_typed,
    //   tidy_pivot_longer, tidy_pivot_wider,
    //   tidy_bind_rows, tidy_bind_cols,
    //   tidy_mutate_across, tidy_summarise_across,
    //   tidy_rename

    // -----------------------------------------------------------------
    // Category / forcats materializing ops — NOT safe in @nogc
    // -----------------------------------------------------------------
    // NOT registered: fct_encode, fct_lump, fct_reorder

    // -----------------------------------------------------------------
    // Tidy builders — small allocation
    // -----------------------------------------------------------------
    for name in &[
        "col", "desc", "asc", "dexpr_binop",
        "tidy_count", "tidy_sum", "tidy_mean", "tidy_min", "tidy_max",
        "tidy_first", "tidy_last",
    ] {
        m.insert(name, alloc_arena);
    }

    // -----------------------------------------------------------------
    // String operations (allocate new strings)
    // -----------------------------------------------------------------
    for name in &[
        "str_extract", "str_extract_all", "str_replace", "str_replace_all",
        "str_split", "str_trim", "str_to_upper", "str_to_lower", "str_sub",
    ] {
        m.insert(name, alloc_arena);
    }

    // String queries — no allocation
    for name in &[
        "str_detect", "str_count", "str_starts", "str_ends", "str_len",
    ] {
        m.insert(name, pure);
    }

    // -----------------------------------------------------------------
    // Statistics builtins
    // -----------------------------------------------------------------
    m.insert("mean", pure); // exact sum / n, no allocation
    m.insert("sum", pure);
    m.insert("median", alloc); // sorts internally
    m.insert("sd", alloc);
    m.insert("variance", alloc);
    m.insert("n_distinct", EffectSet::new(EffectSet::ALLOC | EffectSet::NONDET)); // hash-order
    m.insert("se", alloc);
    m.insert("quantile", alloc);
    // Bastion primitives
    m.insert("nth_element", alloc);
    m.insert("median_fast", alloc);
    m.insert("quantile_fast", alloc);
    m.insert("filter_mask", alloc);
    m.insert("erf", pure);
    m.insert("erfc", pure);
    m.insert("iqr", alloc);
    m.insert("skewness", alloc);
    m.insert("kurtosis", alloc);
    m.insert("z_score", alloc);
    m.insert("standardize", alloc);
    m.insert("cor", alloc);
    m.insert("cov", alloc);
    // Cumulative / ranking
    m.insert("cumsum", alloc);
    m.insert("cumprod", alloc);
    m.insert("cummax", alloc);
    m.insert("cummin", alloc);
    m.insert("lag", alloc);
    m.insert("lead", alloc);
    m.insert("rank", alloc);
    m.insert("dense_rank", alloc);
    m.insert("histogram", alloc);
    // Distributions
    m.insert("normal_cdf", pure);
    // Philox keys: deterministic functions of their arguments (no NONDET,
    // unlike the stateful Tensor.randn stream).
    m.insert("rng_key", pure);
    m.insert("rng_fold_in", pure);
    m.insert("rng_split", alloc);
    m.insert("rng_uniform", alloc);
    m.insert("rng_normal", alloc);
    m.insert("normal_pdf", pure);
    m.insert("normal_ppf", pure);
    m.insert("t_cdf", pure);
    m.insert("chi2_cdf", pure);
    m.insert("f_cdf", pure);
    m.insert("chi2_sf", pure);
    m.insert("f_sf", pure);
    // Stationarity tests
    m.insert("adf_test", alloc);
    m.insert("kpss_test", alloc);
    m.insert("pp_test", alloc);
    // Hypothesis tests
    m.insert("t_test", alloc);
    m.insert("t_test_two_sample", alloc);
    m.insert("chi_squared_test", alloc);
    // Extended linalg
    m.insert("det", alloc);
    m.insert("solve", alloc);
    m.insert("lstsq", alloc);
    m.insert("trace", pure);
    m.insert("norm_frobenius", pure);
    m.insert("eigh", alloc);
    m.insert("matrix_rank", alloc);
    m.insert("kron", alloc);
    // ML
    m.insert("mse_loss", alloc);
    m.insert("cross_entropy_loss", alloc);
    m.insert("huber_loss", alloc);
    m.insert("binary_cross_entropy", alloc);
    m.insert("hinge_loss", alloc);
    m.insert("confusion_matrix", alloc);
    m.insert("auc_roc", alloc);
    // Additional stats
    m.insert("sample_variance", pure);
    m.insert("sample_sd", pure);
    m.insert("sample_cov", pure);
    m.insert("row_number", alloc);
    // Distribution PPFs
    m.insert("t_ppf", pure);
    m.insert("chi2_ppf", pure);
    m.insert("f_ppf", pure);
    // Discrete distributions
    m.insert("binomial_pmf", pure);
    m.insert("binomial_cdf", pure);
    m.insert("poisson_pmf", pure);
    m.insert("poisson_cdf", pure);
    // Additional hypothesis tests
    m.insert("t_test_paired", alloc);
    m.insert("anova_oneway", alloc);
    m.insert("f_test", alloc);
    m.insert("lm", alloc);
    // FFT
    m.insert("rfft", alloc);
    m.insert("psd", alloc);
    // Tensor activations & utilities
    m.insert("sigmoid", alloc);
    m.insert("tanh_activation", alloc);
    m.insert("leaky_relu", alloc);
    m.insert("silu", alloc);
    m.insert("mish", alloc);
    m.insert("argmax", pure);
    m.insert("argmin", pure);
    m.insert("clamp", alloc);
    m.insert("one_hot", alloc);

    // -----------------------------------------------------------------
    // CSV builtins
    // -----------------------------------------------------------------
    for name in &[
        "Csv.parse", "Csv.parse_tsv", "Csv.stream_sum", "Csv.stream_minmax",
    ] {
        m.insert(name, io_alloc);
    }

    // -----------------------------------------------------------------
    // AD (automatic differentiation) — allocates gradient tensors
    // -----------------------------------------------------------------
    m.insert("grad", alloc);
    m.insert("Dual.new", alloc);

    // -----------------------------------------------------------------
    // JSON builtins — allocate parsed structures
    // -----------------------------------------------------------------
    m.insert("json_parse", alloc);     // parses string → nested Value
    m.insert("json_stringify", alloc); // creates string from Value

    // -----------------------------------------------------------------
    // DateTime builtins — mostly pure arithmetic
    // -----------------------------------------------------------------
    m.insert("datetime_now", EffectSet::new(EffectSet::NONDET | EffectSet::IO)); // nondeterministic
    m.insert("datetime_from_epoch", pure);
    m.insert("datetime_from_parts", pure);
    m.insert("datetime_year", pure);
    m.insert("datetime_month", pure);
    m.insert("datetime_day", pure);
    m.insert("datetime_hour", pure);
    m.insert("datetime_minute", pure);
    m.insert("datetime_second", pure);
    m.insert("datetime_diff", pure);
    m.insert("datetime_add_millis", pure);
    m.insert("datetime_format", alloc); // allocates string

    // -----------------------------------------------------------------
    // File I/O builtins — IO effects
    // -----------------------------------------------------------------
    m.insert("file_read", io_alloc);   // reads file, allocates string
    m.insert("file_write", io);        // writes file
    m.insert("file_exists", io);       // filesystem query
    m.insert("file_lines", io_alloc);  // reads file, allocates array

    // ── CJC Snap builtins ──
    m.insert("snap", alloc);           // allocates SnapBlob struct + bytes
    m.insert("restore", alloc);        // allocates decoded Value
    m.insert("snap_hash", alloc);      // allocates String
    m.insert("snap_save", io);         // writes to filesystem
    m.insert("snap_load", io_alloc);   // reads file + allocates Value
    m.insert("snap_to_json", alloc);   // allocates JSON String
    m.insert("memo_call", alloc);      // allocates cached result

    // ── Phase B1: Weighted & robust statistics ──
    m.insert("weighted_mean", alloc);
    m.insert("weighted_var", alloc);
    m.insert("trimmed_mean", alloc);
    m.insert("winsorize", alloc);
    m.insert("mad", alloc);
    m.insert("mode", alloc);
    m.insert("percentile_rank", alloc);

    // ── Phase B2: Rank correlations ──
    m.insert("spearman_cor", alloc);
    m.insert("kendall_cor", alloc);
    m.insert("partial_cor", alloc);
    m.insert("cor_ci", alloc);

    // ── Phase B3: Linear algebra extensions ──
    m.insert("cond", alloc);
    m.insert("norm_1", pure);
    m.insert("norm_inf", pure);
    m.insert("schur", alloc);
    m.insert("matrix_exp", alloc);

    // ── Phase B4: ML training extensions ──
    m.insert("cat", alloc);
    m.insert("stack", alloc);
    m.insert("topk", alloc);
    m.insert("batch_norm", alloc);
    m.insert("dropout_mask", alloc);
    m.insert("lr_step_decay", pure);
    m.insert("lr_cosine", pure);
    m.insert("lr_linear_warmup", pure);
    m.insert("l1_penalty", alloc);
    m.insert("l2_penalty", alloc);

    // ── Phase B6: Advanced FFT & Distributions ──
    m.insert("hann", alloc);
    m.insert("hamming", alloc);
    m.insert("blackman", alloc);
    m.insert("fft_arbitrary", alloc);
    m.insert("fft_2d", alloc);
    m.insert("ifft_2d", alloc);
    m.insert("beta_pdf", pure);
    m.insert("beta_cdf", pure);
    m.insert("gamma_pdf", pure);
    m.insert("gamma_cdf", pure);
    m.insert("exp_pdf", pure);
    m.insert("exp_cdf", pure);
    m.insert("weibull_pdf", pure);
    m.insert("weibull_cdf", pure);

    // ── Phase B7: Non-parametric tests & multiple comparisons ──
    m.insert("tukey_hsd", alloc);
    m.insert("mann_whitney", alloc);
    m.insert("kruskal_wallis", alloc);
    m.insert("wilcoxon_signed_rank", alloc);
    m.insert("bonferroni", alloc);
    m.insert("fdr_bh", alloc);
    m.insert("logistic_regression", alloc);

    // ── Phase B5: Analyst QoL extensions ──
    m.insert("case_when", alloc);
    m.insert("ntile", alloc);
    m.insert("percent_rank", alloc);
    m.insert("cume_dist", alloc);
    m.insert("wls", alloc);

    // ── Window functions ──
    m.insert("window_sum", alloc);   // allocates result array
    m.insert("window_mean", alloc);  // allocates result array
    m.insert("window_min", alloc);   // allocates result array
    m.insert("window_max", alloc);   // allocates result array

    // ── Phase C1: GradGraph Language API ──
    m.insert("GradGraph.new", alloc);
    m.insert("GradGraph.parameter", mutates_alloc);
    m.insert("GradGraph.input", mutates_alloc);
    m.insert("GradGraph.add", mutates_alloc);
    m.insert("GradGraph.sub", mutates_alloc);
    m.insert("GradGraph.mul", mutates_alloc);
    m.insert("GradGraph.div", mutates_alloc);
    m.insert("GradGraph.neg", mutates_alloc);
    m.insert("GradGraph.matmul", mutates_alloc);
    m.insert("GradGraph.sum", mutates_alloc);
    m.insert("GradGraph.mean", mutates_alloc);
    m.insert("GradGraph.sigmoid", mutates_alloc);
    m.insert("GradGraph.relu", mutates_alloc);
    m.insert("GradGraph.tanh", mutates_alloc);
    m.insert("GradGraph.sin", mutates_alloc);
    m.insert("GradGraph.cos", mutates_alloc);
    m.insert("GradGraph.sqrt", mutates_alloc);
    m.insert("GradGraph.pow", mutates_alloc);
    m.insert("GradGraph.exp", mutates_alloc);
    m.insert("GradGraph.ln", mutates_alloc);
    m.insert("GradGraph.scalar_mul", mutates_alloc);
    m.insert("GradGraph.backward", mutates);
    m.insert("GradGraph.value", pure);
    m.insert("GradGraph.tensor", alloc);
    m.insert("GradGraph.grad", alloc);
    m.insert("GradGraph.set_tensor", mutates);
    m.insert("GradGraph.zero_grad", mutates);

    // ── Phase C2: Optimizer builtins ──
    m.insert("Adam.new", alloc);
    m.insert("Sgd.new", alloc);
    m.insert("OptimizerState.step", mutates_alloc);

    // ── Phase C3: Bitwise operations ──
    for name in &["bit_and", "bit_or", "bit_xor", "bit_not", "bit_shl", "bit_shr", "popcount", "wrapping_add", "wrapping_sub", "wrapping_mul"] {
        m.insert(*name, pure);
    }

    // ── Phase C4: Sorting & Tensor Indexing ──
    m.insert("argsort", alloc);
    m.insert("gather", alloc);
    m.insert("scatter", alloc);
    m.insert("index_select", alloc);

    // ── Phase C5: Map & Set ──
    // ── Phase C6: I/O & Collection Utilities ──
    m.insert("read_line", EffectSet::new(EffectSet::IO | EffectSet::NONDET | EffectSet::ALLOC));
    m.insert("array_push", alloc);
    m.insert("array_pop", alloc);
    m.insert("array_contains", pure);
    m.insert("array_reverse", alloc);
    m.insert("array_flatten", alloc);
    m.insert("array_len", pure);
    m.insert("array_slice", alloc);

    m.insert("Set.new", alloc);
    m.insert("Map.insert", mutates);
    m.insert("Map.get", pure);
    m.insert("Map.remove", mutates);
    m.insert("Map.contains_key", pure);
    m.insert("Map.keys", alloc);
    m.insert("Map.values", alloc);
    m.insert("Set.add", mutates);
    m.insert("Set.contains", pure);
    m.insert("Set.remove", mutates);
    m.insert("Set.len", pure);
    m.insert("Set.to_array", alloc);

    // -----------------------------------------------------------------
    // ML Autodiff builtins — pure (semantic markers + simple arithmetic)
    // -----------------------------------------------------------------
    for name in &["stop_gradient", "grad_checkpoint", "clip_grad", "grad_scale"] {
        m.insert(name, pure);
    }

    // -----------------------------------------------------------------
    // Vizor builtins — plot construction (alloc) and file output (io)
    // -----------------------------------------------------------------
    m.insert("vizor_plot", alloc);
    m.insert("vizor_plot_xy", alloc);
    m.insert("vizor_plot_cat", alloc);
    m.insert("vizor_plot_matrix", alloc);
    m.insert("vizor_corr_matrix", alloc);
    m.insert("vizor_displot", alloc);
    m.insert("vizor_catplot", alloc);
    m.insert("vizor_relplot", alloc);
    m.insert("vizor_lmplot", alloc);
    m.insert("vizor_jointplot", alloc);
    m.insert("vizor_pairplot", alloc);
    m.insert("vizor_clustermap", alloc);
    // VizorPlot methods — builder methods allocate new PlotSpec
    for name in &[
        "VizorPlot.geom_point", "VizorPlot.geom_line",
        "VizorPlot.geom_bar", "VizorPlot.geom_histogram",
        "VizorPlot.geom_density", "VizorPlot.geom_density_bw",
        "VizorPlot.geom_area", "VizorPlot.geom_rug", "VizorPlot.geom_ecdf",
        "VizorPlot.geom_box", "VizorPlot.geom_violin",
        "VizorPlot.geom_strip", "VizorPlot.geom_swarm", "VizorPlot.geom_boxen",
        "VizorPlot.geom_tile", "VizorPlot.geom_regression", "VizorPlot.geom_residplot",
        "VizorPlot.geom_dendrogram",
        // Phase 3: Polar + 2D density
        "VizorPlot.geom_pie", "VizorPlot.geom_donut",
        "VizorPlot.geom_rose", "VizorPlot.geom_radar",
        "VizorPlot.coord_polar",
        "VizorPlot.geom_density2d", "VizorPlot.geom_contour",
        // Phase 3.2: Error bars, step, legend, scales
        "VizorPlot.geom_errorbar", "VizorPlot.geom_errorbar_col",
        "VizorPlot.geom_step",
        "VizorPlot.no_legend", "VizorPlot.subtitle",
        "VizorPlot.scale_x_log", "VizorPlot.scale_y_log",
        "VizorPlot.scale_color_diverging", "VizorPlot.show_values",
        "VizorPlot.add_column",
        "VizorPlot.facet_wrap", "VizorPlot.facet_wrap_ncol", "VizorPlot.facet_grid",
        "VizorPlot.title", "VizorPlot.xlab", "VizorPlot.ylab",
        "VizorPlot.xlim", "VizorPlot.ylim",
        "VizorPlot.theme_minimal", "VizorPlot.theme_publication", "VizorPlot.theme_dark",
        "VizorPlot.coord_flip",
        "VizorPlot.size",
        "VizorPlot.annotate_text", "VizorPlot.annotate_regression",
        "VizorPlot.annotate_ci", "VizorPlot.annotate_pvalue",
        "VizorPlot.annotate_event", "VizorPlot.annotate_note",
        "VizorPlot.annotate_data_note", "VizorPlot.annotate_inline_label",
        "VizorPlot.to_svg", "VizorPlot.to_bmp", "VizorPlot.to_png",
    ] {
        m.insert(name, alloc);
    }
    m.insert("VizorPlot.save", io_alloc); // writes file to disk

    m
}

/// Builtins that are not in [`builtin_effects`], with their effects (EFF-1).
///
/// An entry in `builtin_effects` also promises that a builtin may be called in `@nogc` code and
/// does not capture its arguments. Nobody has checked that for the builtins below, so they are
/// kept apart: [`lookup`] does not know them, and the NoGC verifier and the escape analysis stay
/// on the safe side. [`effects_of`] knows both.
///
/// When in doubt an entry has a flag too many, never one too few.
/// `tests/test_effect_registry_complete.rs` fails if a builtin is in neither place.
const OTHER_BUILTINS: &[(u16, &[&str])] = &[
    // Scalars from scalars, or a look into the argument.
    (0, &[
        "date_add", "date_diff", "day", "energy_per_byte", "energy_per_flop", "hour", "is_na",
        "is_not_null", "map_contains", "map_get", "minute", "month", "second", "str_contains",
        "str_ends_with", "str_starts_with", "tensor_all", "tensor_any", "year",
    ]),
    // The clock, the process and its environment.
    (EffectSet::NONDET | EffectSet::IO | EffectSet::ALLOC, &[
        "args", "dir_list", "getenv", "now", "peak_rss",
    ]),
    // Files that are read.
    (EffectSet::IO | EffectSet::ALLOC, &[
        "df_read_csv", "read_csv", "tensor_list_load", "tensor_load",
    ]),
    // Files that are written.
    (EffectSet::IO, &[
        "file_append", "tensor_list_save", "tensor_save", "write_csv",
    ]),
    // Process-wide settings. The defaults come from the machine, and some follow the clock.
    (EffectSet::NONDET | EffectSet::MUTATES | EffectSet::ALLOC, &[
        "runtime_policy_adaptive", "runtime_policy_audit_mode", "runtime_policy_batch_size",
        "runtime_policy_numeric_mode", "runtime_policy_reset", "runtime_policy_set_adaptive",
        "runtime_policy_set_audit_mode", "runtime_policy_set_batch_size",
        "runtime_policy_set_numeric_mode", "runtime_policy_set_thermal_mode",
        "runtime_policy_set_threads", "runtime_policy_summary", "runtime_policy_thermal_mode",
        "runtime_policy_threads",
    ]),
    // Timers with results outside the program.
    (EffectSet::NONDET | EffectSet::MUTATES | EffectSet::ALLOC, &[
        "profile_zone_start", "profile_zone_stop",
    ]),
    (EffectSet::NONDET | EffectSet::IO | EffectSet::MUTATES | EffectSet::ALLOC, &[
        "profile_dump",
    ]),
    // State that lives outside the arguments: graphs, cells and tables behind a handle. A function
    // that only reads it is listed too, because its result depends on earlier calls.
    (EffectSet::MUTATES | EffectSet::ALLOC, &[
        "abng_action_count", "abng_add_node", "abng_audit_len", "abng_blr_features",
        "abng_blr_n_seen", "abng_blr_predict", "abng_blr_predict_with_fallback",
        "abng_blr_state_hash", "abng_blr_update", "abng_calibration_ece", "abng_calibration_n_seen",
        "abng_calibration_observe", "abng_chain_head", "abng_checkpoint_blr", "abng_codebook_dims",
        "abng_codebook_hash", "abng_compact_log", "abng_decide_step", "abng_decision_policy_hash",
        "abng_density_n_seen", "abng_density_observe", "abng_density_score", "abng_descend",
        "abng_descend_traced", "abng_drift_score", "abng_drop", "abng_encode_prefix",
        "abng_expected_epistemic", "abng_force_compress", "abng_force_freeze", "abng_force_grow",
        "abng_force_merge", "abng_force_prune", "abng_force_recapture_expected_epistemic",
        "abng_force_split", "abng_freeze_drift_baseline", "abng_is_frozen", "abng_leaf_forward",
        "abng_leaf_head_dims", "abng_leaf_param", "abng_leaf_param_count", "abng_leaf_params_hash",
        "abng_leaf_set_param", "abng_leaf_set_params_batch", "abng_new", "abng_node_child",
        "abng_node_child_count", "abng_node_count", "abng_node_kind", "abng_node_maturity",
        "abng_node_parent", "abng_node_signature", "abng_node_stats", "abng_node_stats_chain_head",
        "abng_node_stats_version", "abng_observe", "abng_observe_batch", "abng_observe_slice",
        "abng_ood_score", "abng_predict_snap", "abng_provenance_stamp", "abng_replay",
        "abng_reset_blr", "abng_root", "abng_route_path", "abng_route_to_leaf",
        "abng_route_to_leaf_batch", "abng_serialize", "abng_set_blr_prior", "abng_set_calibration",
        "abng_set_codebook", "abng_set_decision_policy", "abng_set_density_tracker",
        "abng_set_expected_epistemic", "abng_set_leaf_head", "abng_stamp_provenance",
        "abng_train_step", "abng_unfreeze", "abng_unfreeze_count", "abng_verify_chain",
        "grad_graph_add", "grad_graph_backward", "grad_graph_backward_collect",
        "grad_graph_batch_norm", "grad_graph_cat", "grad_graph_clip_grad_norm", "grad_graph_const",
        "grad_graph_cos", "grad_graph_cross_entropy", "grad_graph_div", "grad_graph_exp",
        "grad_graph_forward", "grad_graph_gather", "grad_graph_gelu", "grad_graph_input",
        "grad_graph_layer_norm", "grad_graph_len", "grad_graph_ln", "grad_graph_matmul",
        "grad_graph_mean", "grad_graph_mlp_layer", "grad_graph_mul", "grad_graph_neg",
        "grad_graph_new", "grad_graph_param", "grad_graph_param_grad", "grad_graph_pow",
        "grad_graph_reforward", "grad_graph_reshape", "grad_graph_scalar_mul",
        "grad_graph_set_tensor", "grad_graph_silu", "grad_graph_sin", "grad_graph_softmax",
        "grad_graph_sqrt", "grad_graph_sub", "grad_graph_sum", "grad_graph_tanh",
        "grad_graph_zero_grad", "locke_belief_overall", "locke_drift", "locke_drift_n_findings",
        "locke_drift_worst_severity", "locke_ks_d", "locke_missing_count", "locke_missing_rate",
        "locke_psi", "locke_report_count_by_severity", "locke_report_n_findings",
        "locke_report_overall_score", "locke_report_worst_severity", "locke_sample_score",
        "locke_table_add_bool_col", "locke_table_add_float_col", "locke_table_add_int_col",
        "locke_table_add_str_col", "locke_table_freeze", "locke_table_ncols", "locke_table_new",
        "locke_table_nrows", "locke_validate", "seshat_alloc_tag", "seshat_event_count",
        "seshat_mark_boundary", "seshat_mark_copy", "seshat_reset", "seshat_zone_start",
        "seshat_zone_stop", "state_space_clear", "state_space_get_A", "state_space_get_B",
        "state_space_get_C", "state_space_get_b_o", "state_space_hidden_dim", "state_space_init",
        "state_space_input_dim", "state_space_len", "state_space_output_dim", "state_space_readout",
        "state_space_reset", "state_space_restore", "state_space_scan", "state_space_set_state",
        "state_space_snapshot", "state_space_state", "state_space_step", "state_space_step_batched",
        "state_space_step_with_readout",
    ]),
    (EffectSet::IO | EffectSet::MUTATES | EffectSet::ALLOC, &[
        "seshat_dump_trace",
    ]),
    // Quantum states that are changed in place.
    (EffectSet::MUTATES | EffectSet::ALLOC, &[
        "density_amplitude_damp", "density_cnot", "density_dephase", "density_depolarize",
        "density_gate", "mps_cnot", "mps_h", "mps_left_canonicalize", "mps_mixed_canonicalize",
        "mps_right_canonicalize", "mps_ry", "mps_swap", "mps_x", "qec_syndrome", "stabilizer_cnot",
        "stabilizer_h", "stabilizer_measure", "stabilizer_s", "stabilizer_x", "stabilizer_y",
        "stabilizer_z",
    ]),
    // Everything else returns a new value. Functions that draw random numbers take a seed.
    (EffectSet::ALLOC, &[
        "acf", "adam_step", "anderson_darling", "ar_fit", "ar_forecast", "arima_diff", "array_all",
        "array_any", "array_enumerate", "array_filter", "array_find", "array_map", "array_reduce",
        "array_sort_by", "array_unique", "array_zip", "as_factor", "bartlett_test", "batch_indices",
        "bisect", "bootstrap", "broadcast_fma", "coalesce", "cohens_d", "cramers_v", "csr_matvec",
        "cumtrapz", "cut", "date_format", "dbscan", "density_entropy", "density_from_state", "density_new",
        "density_probs", "density_purity", "density_trace", "df_anti_join", "df_distinct",
        "df_drop_na", "df_fill_na", "df_full_join", "df_rename", "df_semi_join", "diff",
        "diff_central", "diff_forward", "dmrg_heisenberg", "dmrg_ising", "drop_na", "einsum",
        "elastic_net", "embedding", "encode_state_fast", "energy_estimate", "eta_squared", "ewma",
        "factor_codes", "factor_levels", "fct_count", "fct_lump", "fct_relevel", "fill_na",
        "fillna", "fused_axpy", "fused_matmul_dot", "fused_matmul_matmul", "fused_matmul_norm",
        "fused_mul_sub", "fused_sub_sq", "gradient_1d", "gru_cell", "interpolate_linear",
        "jarque_bera", "kfold_indices", "kmeans", "ks_test", "label_encode", "lasso_regression",
        "latin_hypercube", "levene_test", "lstm_cell", "map_keys", "map_new", "map_set",
        "map_values", "matvec", "min_max_scale", "mps_energy", "mps_memory", "mps_new", "mps_z_expectation",
        "multi_head_attention", "ode_step", "pack_positions", "parse_date", "path_join", "pca", "pde_step",
        "penalty_objective", "permutation_test", "pinn_train_allen_cahn", "pinn_train_burgers",
        "pinn_train_burgers_2d", "pinn_train_diffreact", "pinn_train_heat", "pinn_train_helmholtz",
        "pinn_train_kdv", "pinn_train_navier_stokes", "pinn_train_poisson",
        "pinn_train_schrodinger", "pinn_train_wave", "pinv", "pivot_longer", "pivot_wider",
        "polyfit", "polyval", "project_box", "projected_gd_step", "q_amplitudes", "q_ccx", "q_cnot",
        "q_copy", "q_cx", "q_cz", "q_expect_pauli", "q_fermion_add_term", "q_fermion_expectation",
        "q_fermion_h2", "q_fermion_lih", "q_fermion_n_terms", "q_fermion_new", "q_from_qasm", "q_h",
        "q_measure", "q_n_gates", "q_n_qubits", "q_probs", "q_run", "q_rx", "q_ry", "q_rz", "q_s",
        "q_sample", "q_scale_noise", "q_swap", "q_t", "q_to_qasm", "q_toffoli", "q_trotter_error",
        "q_trotter_evolve", "q_x", "q_y", "q_z", "q_zne_linear", "q_zne_mitigate",
        "qaoa_graph_cycle", "qaoa_maxcut", "qcut", "qec_decode", "qec_logical_error_rate",
        "qec_repetition_code", "qec_surface_code", "qml_predict", "qml_train", "quantum_inspect",
        "qubits", "range", "regex_capture_count", "regex_captures", "regex_explain",
        "regex_named_capture", "regex_or", "regex_seq", "relu", "reshape", "ridge_regression",
        "robust_scale", "score_moves_batch", "simps", "simpson", "slice", "sobol_sequence",
        "sparse_add", "sparse_arnoldi", "sparse_lanczos", "sparse_lanczos_with_vectors",
        "sparse_matmul", "sparse_sub", "sparse_transpose", "stabilizer_n_qubits", "stabilizer_new",
        "str_chars", "str_join", "str_lower", "str_repeat", "str_substr", "str_upper",
        "stratified_split", "svd", "symbolic_derivative", "tanh", "tensor_argsort_axis",
        "tensor_chunk", "tensor_concat_1d", "tensor_elementwise_abs", "tensor_elementwise_add",
        "tensor_elementwise_div", "tensor_elementwise_mul", "tensor_elementwise_neg",
        "tensor_elementwise_relu", "tensor_elementwise_sqrt", "tensor_elementwise_sub",
        "tensor_flatten", "tensor_list_hash", "tensor_masked_fill", "tensor_mean_axis",
        "tensor_nonzero", "tensor_prod_axis", "tensor_slice", "tensor_sort", "tensor_squeeze",
        "tensor_std_axis", "tensor_unsqueeze", "tensor_var_axis", "tensor_where",
        "train_test_split", "trapezoid", "trapz", "vqe_full_heisenberg", "vqe_heisenberg",
    ]),
];

/// The effects of a builtin, whether or not it is checked for `@nogc` use. `None` means that
/// there is no builtin with this name.
///
/// ```
/// use cjc_types::effect_registry::{effects_of, lookup};
/// use cjc_types::EffectSet;
///
/// assert!(effects_of("getenv").unwrap().has(EffectSet::NONDET));
/// assert!(lookup("getenv").is_none()); // not checked for `@nogc`
/// ```
pub fn effects_of(name: &str) -> Option<EffectSet> {
    thread_local! {
        static OTHER: BTreeMap<&'static str, EffectSet> = OTHER_BUILTINS
            .iter()
            .flat_map(|(bits, names)| names.iter().map(|name| (*name, EffectSet::new(*bits))))
            .collect();
    }
    lookup(name).or_else(|| OTHER.with(|o| o.get(name).copied()))
}

/// The names that have an entry in both tables. A test keeps this empty.
pub fn listed_twice() -> Vec<&'static str> {
    let mut seen = std::collections::BTreeSet::new();
    OTHER_BUILTINS
        .iter()
        .flat_map(|(_, names)| names.iter().copied())
        .filter(|name| lookup(name).is_some() || !seen.insert(*name))
        .collect()
}

/// Look up the effect set for a builtin by name.
///
/// Use a thread-local cache of [`builtin_effects`] so the full registry is
/// built only once per thread. Returns `None` for unknown builtins, which
/// callers should treat conservatively (e.g. the NoGC verifier rejects them).
///
/// # Arguments
///
/// * `name` -- The builtin function name as it appears in dispatch (e.g.
///   `"sqrt"`, `"Tensor.zeros"`, `"gc_alloc"`).
///
/// # Returns
///
/// `Some(EffectSet)` if the builtin is registered, `None` otherwise.
///
/// # Examples
///
/// ```
/// use cjc_types::effect_registry::lookup;
/// use cjc_types::EffectSet;
///
/// assert!(lookup("sqrt").unwrap().is_pure());
/// assert!(lookup("unknown_fn").is_none());
/// ```
pub fn lookup(name: &str) -> Option<EffectSet> {
    // Use a thread-local cache to avoid rebuilding the map every time.
    // In a single-threaded interpreter this is fine.
    thread_local! {
        static REGISTRY: BTreeMap<&'static str, EffectSet> = builtin_effects();
    }
    REGISTRY.with(|r| r.get(name).copied())
}

/// Return `true` if the given builtin is known to trigger garbage collection.
///
/// Only `gc_alloc` and `gc_collect` carry the `GC` flag. Unknown builtins
/// return `false` (i.e. this is **not** conservative -- use [`is_safe_builtin`]
/// when you need a conservative "safe for NoGC" check).
///
/// # Arguments
///
/// * `name` -- Builtin function name.
pub fn is_gc_builtin(name: &str) -> bool {
    lookup(name).map_or(false, |e| e.has(EffectSet::GC))
}

/// Return `true` if the given builtin is known **and** does NOT trigger GC.
///
/// Unknown builtins return `false`, making this the conservative choice for
/// the NoGC verifier: if a builtin is not in the registry, it is assumed
/// unsafe.
///
/// # Arguments
///
/// * `name` -- Builtin function name.
pub fn is_safe_builtin(name: &str) -> bool {
    lookup(name).map_or(false, |e| !e.has(EffectSet::GC))
}

/// Return `true` if the given builtin may capture or store references to its
/// arguments beyond the lifetime of the call.
///
/// Unknown builtins return `true` (conservative), because the escape analyser
/// must assume the worst when it cannot prove otherwise.
///
/// # Arguments
///
/// * `name` -- Builtin function name.
pub fn may_capture(name: &str) -> bool {
    lookup(name).map_or(true, |e| e.has(EffectSet::CAPTURES))
}

/// Return `true` if the given builtin is nondeterministic.
///
/// Nondeterministic builtins include RNG-based functions (`Tensor.randn`,
/// `categorical_sample`), wall-clock queries (`clock`, `datetime_now`), and
/// hash-order-dependent operations (`n_distinct`).
///
/// Unknown names return `true`: nothing is known about them.
///
/// # Arguments
///
/// * `name` -- Builtin function name.
pub fn is_nondeterministic(name: &str) -> bool {
    effects_of(name).map_or(true, |e| e.has(EffectSet::NONDET))
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_gc_builtins_have_gc_flag() {
        let reg = builtin_effects();
        assert!(reg["gc_alloc"].has(EffectSet::GC));
        assert!(reg["gc_collect"].has(EffectSet::GC));
    }

    #[test]
    fn test_pure_math_builtins_are_pure() {
        let reg = builtin_effects();
        for name in &["sqrt", "floor", "abs", "isnan", "isinf", "int", "float"] {
            assert!(
                reg[name].is_pure(),
                "{} should be PURE but is {}",
                name,
                reg[name]
            );
        }
    }

    #[test]
    fn test_nondeterministic_builtins_flagged() {
        let reg = builtin_effects();
        assert!(reg["Tensor.randn"].has(EffectSet::NONDET));
        assert!(reg["clock"].has(EffectSet::NONDET));
        assert!(reg["n_distinct"].has(EffectSet::NONDET));
    }

    #[test]
    fn test_io_builtins_flagged() {
        let reg = builtin_effects();
        assert!(reg["print"].has(EffectSet::IO));
        assert!(reg["clock"].has(EffectSet::IO));
    }

    #[test]
    fn test_allocating_builtins_flagged() {
        let reg = builtin_effects();
        assert!(reg["Tensor.zeros"].has(EffectSet::ALLOC));
        assert!(reg["sort"].has(EffectSet::ALLOC));
        assert!(reg["str_extract"].has(EffectSet::ALLOC));
    }

    #[test]
    fn test_complex_ops_are_pure() {
        let reg = builtin_effects();
        for name in &[
            "Complex.re", "Complex.im", "Complex.abs", "Complex.conj",
            "Complex.norm_sq", "Complex.add", "Complex.mul",
        ] {
            assert!(
                reg[name].is_pure(),
                "{} should be PURE but is {}",
                name,
                reg[name]
            );
        }
    }

    #[test]
    fn test_nogc_safe_classification_matches_legacy() {
        // Every entry in the old is_safe_builtin() should be is_nogc_safe here.
        let legacy_safe = vec![
            "print", "Tensor.zeros", "Tensor.ones", "Tensor.randn",
            "Tensor.from_vec", "matmul", "Buffer.alloc", "len", "push",
            "assert", "assert_eq", "clock", "gc_live_count",
            "linalg.lu", "linalg.qr", "linalg.cholesky", "linalg.inv",
            "Tensor.slice", "Tensor.transpose", "Tensor.broadcast_to",
            "SparseCsr.matvec", "SparseCsr.to_dense", "SparseCoo.to_csr",
            "attention", "Tensor.softmax", "Tensor.layer_norm",
            "Tensor.relu", "Tensor.gelu", "Tensor.bmm", "Tensor.linear",
            "Tensor.transpose_last_two", "Tensor.conv1d", "Tensor.conv2d",
            "Tensor.maxpool2d", "Tensor.binned_sum",
            "Complex.re", "Complex.im", "Complex.abs", "Complex.conj",
            "Complex.norm_sq", "Complex.add", "Complex.mul",
            "F16.to_f64", "F16.to_f32",
            "Tensor.from_bytes", "Tensor.split_heads", "Tensor.merge_heads",
            "Tensor.view_reshape", "ByteSlice.as_tensor",
            "Scratchpad.new", "Scratchpad.append", "Scratchpad.append_tensor",
            "Scratchpad.as_tensor", "Scratchpad.len", "Scratchpad.capacity",
            "Scratchpad.dim", "Scratchpad.clear", "Scratchpad.is_empty",
            "PagedKvCache.new", "PagedKvCache.append", "PagedKvCache.append_tensor",
            "PagedKvCache.as_tensor", "PagedKvCache.clear", "PagedKvCache.len",
            "PagedKvCache.is_empty", "PagedKvCache.max_tokens", "PagedKvCache.dim",
            "PagedKvCache.num_blocks", "PagedKvCache.blocks_in_use",
            "PagedKvCache.get_token",
            "AlignedByteSlice.from_bytes", "AlignedByteSlice.as_tensor",
            "AlignedByteSlice.was_realigned", "AlignedByteSlice.len",
            "AlignedByteSlice.is_empty",
            "Map.new", "Map.insert", "Map.get", "Map.remove",
            "Map.len", "Map.contains_key", "Map.keys", "Map.values",
            "tidy_filter", "tidy_select", "tidy_mask_and",
            "tidy_nrows", "tidy_ncols", "tidy_column_names",
            "tidy_group_by", "tidy_ungroup", "tidy_ngroups",
            "tidy_slice", "tidy_slice_head", "tidy_slice_tail", "tidy_slice_sample",
            "tidy_distinct",
            "tidy_semi_join", "tidy_anti_join",
            "tidy_relocate", "tidy_drop_cols",
            "tidy_group_by_fast",
            "fct_collapse",
        ];
        let reg = builtin_effects();
        for name in &legacy_safe {
            let effects = reg.get(name).unwrap_or_else(|| {
                panic!("Legacy safe builtin '{}' not found in effect registry", name);
            });
            assert!(
                effects.is_nogc_safe(),
                "Legacy safe builtin '{}' should be nogc-safe but has effects: {}",
                name,
                effects
            );
        }
    }

    #[test]
    fn test_gc_builtins_classification_matches_legacy() {
        // gc_alloc and gc_collect are the only GC builtins
        let reg = builtin_effects();
        let gc_builtins: Vec<&str> = reg
            .iter()
            .filter(|(_, e)| e.has(EffectSet::GC))
            .map(|(name, _)| *name)
            .collect();
        assert!(gc_builtins.contains(&"gc_alloc"));
        assert!(gc_builtins.contains(&"gc_collect"));
        assert_eq!(gc_builtins.len(), 2, "Only gc_alloc and gc_collect should have GC flag");
    }
}
