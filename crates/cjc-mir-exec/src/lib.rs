//! CJC MIR Executor (v2 register-machine interpreter).
//!
//! Execute a lowered MIR program by interpreting it directly. This is the v2
//! executor that operates on the [`cjc_mir::MirProgram`] representation produced
//! by the AST -> HIR -> MIR lowering pipeline.
//!
//! # Parity requirement
//!
//! The behavior must be **bit-identical** to the tree-walk AST interpreter
//! ([`cjc_eval`]) for every program+seed pair (Parity Gate G-1 / G-2).
//!
//! # Pipeline
//!
//! ```text
//! AST -> HIR (cjc_hir) -> MIR (cjc_mir) -> [Optimize] -> MirExecutor
//! ```
//!
//! # Entry points
//!
//! | Function | Description |
//! |---|---|
//! | [`run_program`] | Basic AST -> MIR -> exec |
//! | [`run_program_with_executor`] | Same, but returns the executor for inspection |
//! | [`run_program_optimized`] | With MIR optimization (CF + DCE) |
//! | [`run_program_type_checked`] | With compile-time type checking gate |
//! | [`run_program_monomorphized`] | With monomorphization + optimization |
//! | [`run_program_with_modules`] | Multi-file module support |
//! | [`run_program_cfg`] | CFG-based block-walking executor |
//! | [`verify_nogc`] | Static NoGC verification |
//! | [`lower_to_mir`] | Lower AST to MIR for inspection |
//! | [`run_program_instrumented`] | Option B PR 1: same as `run_program_with_executor` but additionally returns a `Vec<MirTraceEvent>` recorded by the [`trace`] module. Empty until PRs 2-4 wire instrumentation sites. |

#[cfg(feature = "kind-check")]
pub mod kind_check;
mod regexec;
pub mod trace;
pub use trace::{with_trace, TraceCollector};

use cjc_repro::dmath::DetMath;
use std::borrow::Cow;
use std::cell::RefCell;
use std::collections::BTreeMap;
use std::fmt;
use std::rc::Rc;
use std::time::Instant;

use cjc_ast::{BinOp, UnaryOp};
use cjc_data::tidy_dispatch;
use cjc_data::{Column, CsvConfig, CsvReader, DataFrame, StreamingCsvProcessor, TidyView};
use cjc_mir::*;
use cjc_repro::Rng;
use cjc_runtime::{GcHeap, Tensor, Value};
use cjc_vizor::dispatch as vizor_dispatch;

/// The operator as a tensor kernel, if tensors have it.
fn tensor_op(op: BinOp) -> Option<cjc_runtime::tensor_simd::BinOp> {
    use cjc_runtime::tensor_simd::BinOp as Kernel;
    match op {
        BinOp::Add => Some(Kernel::Add),
        BinOp::Sub => Some(Kernel::Sub),
        BinOp::Mul => Some(Kernel::Mul),
        BinOp::Div => Some(Kernel::Div),
        _ => None,
    }
}

// ---------------------------------------------------------------------------
// Error type
// ---------------------------------------------------------------------------

/// Runtime errors produced by the MIR executor.
///
/// Mirrors [`cjc_eval::EvalError`] for parity, with additional variants for
/// compile-time type errors ([`MirExecError::TypeErrors`]) and tail-call
/// optimization signaling ([`MirExecError::TailCall`]). Both executors
/// share the [`Coded`](Self::Coded) variant for typed errors carrying a
/// stable [`cjc_diag::ErrorCode`] -- this is required for parity tests
/// to assert that the same input produces the same error code on both
/// backends.
#[derive(Debug)]
pub enum MirExecError {
    /// A `return` statement was executed. The executor unwinds the call stack
    /// until a function boundary catches this variant.
    Return(Value),
    /// A `break` statement -- caught by the innermost loop.
    Break,
    /// A `continue` statement -- caught by the innermost loop.
    Continue,
    /// A runtime error with a human-readable message but no stable code.
    /// Use [`MirExecError::Coded`] for new error sites when a matching
    /// [`cjc_diag::ErrorCode`] exists.
    Runtime(String),
    /// A runtime error carrying a stable typed code plus a human message.
    /// Mirrors [`cjc_eval::EvalError::Coded`] for executor parity -- the
    /// same input must produce the same `(code, msg)` on both backends.
    Coded(cjc_diag::ErrorCode, String),
    /// An error propagated from the runtime crate.
    RuntimeError(cjc_runtime::RuntimeError),
    /// Compile-time type errors collected by [`type_check_program`].
    /// Each entry is a rendered diagnostic message with span information.
    TypeErrors(Vec<String>),
    /// Tail-call trampoline signal (internal, never propagates to the user).
    ///
    /// Emitted by `exec_body` when a direct recursive call is detected in
    /// tail position, allowing `call_function` to loop instead of recursing.
    TailCall {
        /// Name of the function to tail-call.
        name: String,
        /// Pre-evaluated arguments for the tail call.
        args: Vec<Value>,
    },
}

impl fmt::Display for MirExecError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            MirExecError::Return(_) => write!(f, "uncaught return"),
            MirExecError::Break => write!(f, "break outside of loop"),
            MirExecError::Continue => write!(f, "continue outside of loop"),
            MirExecError::Runtime(msg) => write!(f, "runtime error: {msg}"),
            MirExecError::Coded(code, msg) => {
                write!(f, "runtime error [{}]: {}", code.code_str(), msg)?;
                if code.explanation().is_some() {
                    write!(
                        f,
                        "\nhint: for the full explanation: cjcl explain {}",
                        code.code_str()
                    )?;
                }
                Ok(())
            }
            MirExecError::RuntimeError(e) => write!(f, "runtime error: {e}"),
            MirExecError::TypeErrors(errs) => {
                write!(f, "{} compile error(s):\n{}", errs.len(), errs.join("\n"))
            }
            MirExecError::TailCall { name, .. } => {
                write!(f, "internal: uncaught tail call to `{name}`")
            }
        }
    }
}

impl std::error::Error for MirExecError {}

impl From<cjc_runtime::RuntimeError> for MirExecError {
    fn from(e: cjc_runtime::RuntimeError) -> Self {
        MirExecError::RuntimeError(e)
    }
}

/// Result type alias for MIR executor operations.
///
/// Returns a [`Value`] on success or a [`MirExecError`] on failure. Control-flow
/// signals (`Return`, `Break`, `Continue`, `TailCall`) propagate as `Err`
/// variants and are caught at function and loop boundaries.
pub type MirExecResult = Result<Value, MirExecError>;

/// Recursive structural equality for struct/record values.
fn structural_eq(
    n1: &str,
    f1: &BTreeMap<String, Value>,
    n2: &str,
    f2: &BTreeMap<String, Value>,
) -> bool {
    if n1 != n2 || f1.len() != f2.len() {
        return false;
    }
    for (k, v1) in f1.iter() {
        match f2.get(k) {
            Some(v2) => {
                if !value_eq(v1, v2) {
                    return false;
                }
            }
            None => return false,
        }
    }
    true
}

/// Deep equality for values (used by structural equality for nested fields).
fn value_eq(a: &Value, b: &Value) -> bool {
    match (a, b) {
        (Value::Int(x), Value::Int(y)) => x == y,
        (Value::Float(x), Value::Float(y)) => x == y,
        (Value::Bool(x), Value::Bool(y)) => x == y,
        (Value::String(x), Value::String(y)) => x == y,
        (Value::Void, Value::Void) => true,
        (
            Value::Struct {
                name: n1,
                fields: f1,
            },
            Value::Struct {
                name: n2,
                fields: f2,
            },
        ) => structural_eq(n1, f1, n2, f2),
        (Value::Array(a), Value::Array(b)) => {
            a.len() == b.len() && a.iter().zip(b.iter()).all(|(x, y)| value_eq(x, y))
        }
        (Value::Tuple(a), Value::Tuple(b)) => {
            a.len() == b.len() && a.iter().zip(b.iter()).all(|(x, y)| value_eq(x, y))
        }
        _ => false,
    }
}

// ---------------------------------------------------------------------------
// MIR Executor
// ---------------------------------------------------------------------------

/// What `call_function` must do for a decorated function once its result is known.
struct DecoratedCall {
    /// `@trace`: the function's name.
    traced_name: Option<String>,
    /// `@memoize`: where to store the result. `None` if an argument cannot be part of a key.
    memo_key: Option<[u8; 32]>,
}

/// MIR register-machine executor for CJC programs (v2 executor).
///
/// Interpret a lowered [`MirProgram`] by walking MIR statements and
/// expressions. Maintains a scope stack (globals + name-keyed fallback),
/// a slot-resolved call frame for locals, a GC heap, and a deterministic
/// RNG.
///
/// Must produce **bit-identical** results to [`cjc_eval::Interpreter`] for
/// every program+seed pair (parity gate G-1 / G-2).
///
/// # Determinism
///
/// All random state is threaded through a [`cjc_repro::Rng`] (SplitMix64)
/// seeded at construction time. Collections use [`BTreeMap`] to guarantee
/// deterministic iteration order.
///
/// # Usage
///
/// ```ignore
/// let mir = lower_to_mir(&program);
/// let mut exec = MirExecutor::new(42);
/// exec.scan_ast_imports(&program);
/// let result = exec.exec(&mir)?;
/// ```
/// Which of the 4 satellite-dispatcher tables recognized a given builtin
/// name. Populated lazily by `dispatch_call` on first successful resolution
/// and consulted on subsequent calls to short-circuit the satellite chain.
///
/// Tier-0 inline-cache optimization: without this, every builtin call walks
/// the full `runtime → quantum → grad_graph → abng` chain, even though
/// after the first call we know exactly which satellite owns the name.
/// With the cache, repeated calls jump straight to the right dispatcher.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum CallDispatch {
    /// Resolved by `cjc_runtime::builtins::dispatch_builtin`.
    Runtime,
    /// Resolved by `cjc_quantum::dispatch_quantum`.
    Quantum,
    /// Resolved by `cjc_ad::dispatch_grad_graph`.
    GradGraph,
    /// Resolved by `cjc_abng::dispatch_abng`.
    Abng,
    /// Resolved by `cjc_locke::dispatch_locke` (v0.2).
    Locke,
    /// Resolved by `horus::dispatch_seshat` (v0.1 profiler markers).
    Seshat,
}

pub struct MirExecutor {
    /// Function bodies stored as `Rc` to avoid cloning on every call.
    functions: BTreeMap<String, Rc<MirFunction>>,
    struct_defs: BTreeMap<String, MirStructDef>,
    scopes: Vec<BTreeMap<String, Value>>,
    pub gc_heap: GcHeap,
    pub rng: Rng,
    pub output: Vec<String>,
    start_time: Instant,
    pub gc_collections: u64,
    /// Name of the currently-executing function (for TCO detection).
    current_fn: Option<String>,
    /// Count of `AllocHint::Arena`-classified `Let` bindings executed by the tree interpreter.
    /// Register code does not count; it is off while tracing, the only time the count is used.
    ///
    /// **Modeled-heap counter, not a real arena.** It is incremented at
    /// each `Arena`-hinted `Let` (see `exec_stmt`) and feeds the modeled
    /// `heap_bytes` term that the trace/CANA energy model consumes — so
    /// its value is determinism- and corpus-load-bearing and must not
    /// change. There is NO runtime frame-arena: the former
    /// `ArenaStore`/`arena_stack` machinery was pushed/reset/popped on
    /// every call but never actually allocated into (`AllocHint::Arena`
    /// elision is unimplemented — see `docs/PERF_P3_LITERAL_ELISION_DESIGN.md`),
    /// so it was removed. `cjc-eval` never had one; the executors are now
    /// structurally consistent. The `cjc_runtime::ArenaStore` primitive
    /// remains (tested) for when P3 actually wires arena-backed values.
    pub arena_alloc_count: u64,
    /// Snap memoization cache: SHA-256 hash of (fn_name, args) → cached result.
    memo_cache: BTreeMap<[u8; 32], Value>,
    /// Function calls active now, and the most allowed; the next one is `E8003`.
    call_depth: usize,
    max_call_depth: usize,
    register_code: RegisterCode,
    /// Import-gated library set (e.g. "vizor").
    libraries_enabled: std::collections::BTreeSet<String>,
    /// Tier-0 inline cache: builtin name -> which satellite dispatcher
    /// recognized it. Populated lazily by `dispatch_call` after the first
    /// successful resolution; subsequent calls skip the satellite chain.
    /// `BTreeMap` (not `HashMap`) preserves the project-wide determinism
    /// rule about iteration order, even though iteration order isn't
    /// observable for a cache used only via `get`.
    call_cache: BTreeMap<String, CallDispatch>,
    /// Tier-0 perf (T0-b Stage 3): flat call frame for slot-resolved
    /// local bindings.
    ///
    /// Each function whose `MirFunction.local_count > 0` reserves a
    /// contiguous span of `local_count` slots in this vector on entry,
    /// indexed by `frame[frame_stack.last() + slot]`. The frame grows
    /// monotonically as calls nest and shrinks on return / unwind.
    /// Functions with `local_count == 0` (e.g. `__main`, lambda-lifted
    /// closure bodies, match arm bodies in Stage 2) do NOT push a
    /// frame; their lets and var-references route through the
    /// `scopes` name-keyed fallback.
    ///
    /// This is the actual perf payoff for Tier-0: `frame[base+slot]`
    /// is a single indexed read vs `BTreeMap::get(name)` walking the
    /// `scopes` chain.
    frame: Vec<Value>,
    /// Tier-0 perf (Stage 3): saved `frame.len()` per active call.
    ///
    /// Push on function entry (`call_function`), pop on exit. The
    /// current frame's base is `frame_stack.last().copied().unwrap_or(0)`.
    /// On any control-flow exit (return, error, unwind) we truncate
    /// `frame` back to the popped base, so half-executed frames don't
    /// leak data into subsequent calls.
    frame_stack: Vec<usize>,
    /// Option B (PRs 2-4): cached copy of the TLS trace collector's
    /// enabled flag, read once at [`Self::exec`] entry. Instrumentation
    /// sites branch on this bool instead of paying a TLS access per
    /// statement; the uninstrumented fast path is a single predictable
    /// branch.
    trace_enabled: bool,
    #[cfg(feature = "kind-check")]
    kind_check: Option<Box<kind_check::KindCheck>>,
    /// The buffer of [`Self::take_qualified`], kept between calls.
    qualified: String,
    /// Option B: function name → NSS node index, in MIR program order
    /// — the same deterministic assignment `NssPressurePredictor`
    /// builds at predict time, so recorded `block_id`s line up with
    /// the predictor's node map. Built at `exec()` when tracing.
    trace_node_ids: BTreeMap<String, u32>,
    /// Option B: MIR statements executed since the last emitted event.
    trace_instr_count: u32,
    /// Option B: floating-point operations evaluated since the last
    /// emitted event. `thermal_intensity = fp_ops / instructions`.
    /// Scalar float binops count 1 each; tensor operations count their
    /// element-wise FP work (Phase A1 fix — see [`tensor_binop_fp_work`]),
    /// hence `u64`: a single window can hold a whole matmul.
    trace_fp_ops: u64,
    /// Option B: whether an IO-family builtin ran since the last emit.
    trace_io_pending: bool,
    /// Option B: whether a GC collection ran since the last emit.
    trace_gc_pending: bool,
    /// Phase F: bytes of Rc-buffer payload allocated at creation sites
    /// since the last emit. MODEL prices (fixed constants for platform
    /// stability — see [`ARRAY_ELEM_ALLOC_BYTES`]), not `size_of`
    /// truths. Curated under-counting is the safe direction: unlisted
    /// creation sites make programs look allocation-lighter, never
    /// heavier.
    trace_alloc_bytes: u64,
}

// -- Option B tensor FP accounting (Phase A1 fix) ---------------------------
//
// The scalar trace counter increments once per scalar float binop; a
// tensor operation executes `len()` (or `2·m·n·k` for matmul) hardware
// FP operations inside ONE MIR statement, which the A1 probe showed
// makes tensor workloads read as thermally cold (recorded thermal ≈ 0
// where dense scalar FP reads 1.0). These helpers price the curated
// FP-heavy tensor operations; pure data movement (`transpose`,
// `reshape`, `get`, `shape`) deliberately counts 0. Under-counting
// remains the safe direction — unlisted ops make hot code look cooler,
// never the reverse. All values derive from operand shapes (no clocks,
// no sensors — determinism invariant #7).

/// FP work of one tensor-involving BINARY op (element-wise arithmetic
/// or scalar broadcast). Mirrors the scalar sites' "increment before
/// dispatch on the operator" semantics. Returns 0 for non-tensor pairs.
fn tensor_binop_fp_work(a: &Value, b: &Value) -> u64 {
    match (a, b) {
        (Value::Tensor(x), Value::Tensor(y)) => x.len().max(y.len()) as u64,
        (Value::Tensor(t), Value::Float(_))
        | (Value::Float(_), Value::Tensor(t))
        | (Value::Tensor(t), Value::Int(_))
        | (Value::Int(_), Value::Tensor(t)) => t.len() as u64,
        _ => 0,
    }
}

/// FP work of a 2-D matmul `[m×k]·[k×n]`: one multiply + one add per
/// MAC = `2·m·k·n`. Non-2-D or shape-mismatched inputs fall back to
/// the larger element count (the runtime will error or broadcast; the
/// bound stays conservative either way).
fn matmul_fp_work(a: &Value, b: &Value) -> u64 {
    if let (Value::Tensor(x), Value::Tensor(y)) = (a, b) {
        let (sa, sb) = (x.shape(), y.shape());
        if sa.len() == 2 && sb.len() == 2 {
            let m = sa[0] as u64;
            let k = sa[1].min(sb[0]) as u64;
            let n = sb[1] as u64;
            return m.saturating_mul(k).saturating_mul(n).saturating_mul(2);
        }
        return x.len().max(y.len()) as u64;
    }
    0
}

/// FP work of a FREE-CALL builtin (`matmul(a, b)`, `dot(a, b)`,
/// `adam_step(...)`, ...). Curated: names not listed count 0.
fn builtin_tensor_fp_work(name: &str, args: &[Value]) -> u64 {
    match name {
        "matmul" => match (args.first(), args.get(1)) {
            (Some(a), Some(b)) => matmul_fp_work(a, b),
            _ => 0,
        },
        "dot" => match args.first() {
            Some(Value::Tensor(t)) => (t.len() as u64).saturating_mul(2),
            _ => 0,
        },
        "sum" | "mean" | "binned_sum" | "adam_step" => match args.first() {
            Some(Value::Tensor(t)) => t.len() as u64,
            _ => 0,
        },
        _ => 0,
    }
}

/// FP work of a METHOD call on a tensor receiver (`t.sum()`,
/// `t.matmul(u)`, ...). Curated: methods not listed count 0.
fn method_tensor_fp_work(receiver: &Value, method: &str, args: &[Value]) -> u64 {
    let Value::Tensor(t) = receiver else {
        return 0;
    };
    match method {
        "sum" | "mean" | "binned_sum" | "abs" | "relu" | "gelu" | "softmax" | "var" | "std"
        | "add" | "sub" => t.len() as u64,
        "dot" => (t.len() as u64).saturating_mul(2),
        "matmul" => match args.first() {
            Some(b) => matmul_fp_work(receiver, b),
            None => 0,
        },
        _ => 0,
    }
}

// -- Option B allocation accounting (Phase F label fix) ----------------------
//
// The recorded memory label was structurally blind to Rc-buffer memory
// (arrays, tensors, strings — the actual consumers): the heap proxy
// only sees `gc_alloc` objects ×4096 and arena-classified `Let`s ×64,
// measured corpus ceiling 0.0078. These helpers price values CREATED
// at curated sites into `trace_alloc_bytes`, drained per window into
// `MirTraceEvent::alloc_bytes_in_window`. The same A1 discipline as
// the tensor FP helpers above: prices derive from operand shapes only
// (no clocks, no `size_of` — platform-stable model constants), and
// unlisted sites under-count (programs look lighter, never heavier).

/// Model price of one array/tuple ELEMENT slot. A deliberate constant,
/// not `size_of::<Value>()` — labels must be platform-stable.
const ARRAY_ELEM_ALLOC_BYTES: u64 = 16;

/// Model price of one f64 tensor element (exact: the payload is f64).
const TENSOR_ELEM_ALLOC_BYTES: u64 = 8;

/// Allocation bytes of the RESULT of a tensor-involving binary op
/// (element-wise / broadcast ops materialize a new tensor of the
/// larger operand's length).
fn tensor_binop_alloc_bytes(a: &Value, b: &Value) -> u64 {
    match (a, b) {
        (Value::Tensor(x), Value::Tensor(y)) => {
            (x.len().max(y.len()) as u64).saturating_mul(TENSOR_ELEM_ALLOC_BYTES)
        }
        (Value::Tensor(t), Value::Float(_))
        | (Value::Float(_), Value::Tensor(t))
        | (Value::Tensor(t), Value::Int(_))
        | (Value::Int(_), Value::Tensor(t)) => {
            (t.len() as u64).saturating_mul(TENSOR_ELEM_ALLOC_BYTES)
        }
        _ => 0,
    }
}

/// Allocation bytes of a FREE-CALL builtin's result. Curated: names
/// not listed count 0.
fn builtin_alloc_bytes(name: &str, args: &[Value]) -> u64 {
    match name {
        // COW append: one element slot (amortized; in-place when the
        // Rc is unique, a clone otherwise — the model prices the
        // logical growth, not the COW internals).
        "array_push" => ARRAY_ELEM_ALLOC_BYTES,
        // Matmul materializes an [m × n] result.
        "matmul" => match (args.first(), args.get(1)) {
            (Some(Value::Tensor(x)), Some(Value::Tensor(y))) => {
                let (sa, sb) = (x.shape(), y.shape());
                if sa.len() == 2 && sb.len() == 2 {
                    (sa[0] as u64)
                        .saturating_mul(sb[1] as u64)
                        .saturating_mul(TENSOR_ELEM_ALLOC_BYTES)
                } else {
                    (x.len().max(y.len()) as u64).saturating_mul(TENSOR_ELEM_ALLOC_BYTES)
                }
            }
            _ => 0,
        },
        // Element-wise tensor producers: result has the input's length.
        "adam_step" => match args.first() {
            Some(Value::Tensor(t)) => (t.len() as u64).saturating_mul(TENSOR_ELEM_ALLOC_BYTES),
            _ => 0,
        },
        _ => 0,
    }
}

/// Allocation bytes of a METHOD call's result on a tensor receiver.
/// Reductions (`sum`, `mean`, `dot`, ...) produce scalars — count 0.
fn method_alloc_bytes(receiver: &Value, method: &str, args: &[Value]) -> u64 {
    let Value::Tensor(t) = receiver else {
        return 0;
    };
    match method {
        "abs" | "relu" | "gelu" | "softmax" | "add" | "sub" | "transpose" | "reshape" => {
            (t.len() as u64).saturating_mul(TENSOR_ELEM_ALLOC_BYTES)
        }
        "matmul" => match args.first() {
            Some(Value::Tensor(b)) => {
                let (sa, sb) = (t.shape(), b.shape());
                if sa.len() == 2 && sb.len() == 2 {
                    (sa[0] as u64)
                        .saturating_mul(sb[1] as u64)
                        .saturating_mul(TENSOR_ELEM_ALLOC_BYTES)
                } else {
                    (t.len().max(b.len()) as u64).saturating_mul(TENSOR_ELEM_ALLOC_BYTES)
                }
            }
            _ => 0,
        },
        _ => 0,
    }
}

// Shared by the interpreter and the register code, so that their errors cannot differ.

fn division_by_zero() -> MirExecError {
    MirExecError::Coded(cjc_diag::ErrorCode::E8002, "division by zero".to_string())
}

fn modulo_by_zero() -> MirExecError {
    MirExecError::Runtime("modulo by zero".to_string())
}

fn condition_not_bool(what: &str, v: &Value) -> MirExecError {
    MirExecError::Runtime(format!("{what} condition must be Bool, got {}", v.type_name()))
}

/// `obj[at]`, with several indices
fn multi_index_value(obj: &Value, at: &[usize]) -> Result<f64, MirExecError> {
    match obj {
        Value::Tensor(t) => Ok(t.get(at)?),
        _ => Err(MirExecError::Runtime(format!("multi-index not supported on {}", obj.type_name()))),
    }
}

/// `obj[idx]`
fn index_values(obj: &Value, idx: &Value) -> MirExecResult {
    match (obj, idx) {
        (Value::Array(arr), Value::Int(i)) => {
            let i = *i as usize;
            arr.get(i).cloned().ok_or_else(|| {
                MirExecError::Coded(
                    cjc_diag::ErrorCode::E8001,
                    format!("index {i} out of bounds for array of length {}", arr.len()),
                )
            })
        }
        (Value::Tensor(t), Value::Int(i)) => {
            let i = *i as usize;
            if t.ndim() == 1 {
                Ok(Value::Float(t.get(&[i])?))
            } else {
                Err(MirExecError::Runtime(
                    "use multi-index for tensors with ndim > 1".to_string(),
                ))
            }
        }
        _ => Err(MirExecError::Runtime(format!(
            "cannot index {} with {}",
            obj.type_name(),
            idx.type_name()
        ))),
    }
}

/// Register code for the functions that qualify (see [`cjc_mir::regcode`]).
#[derive(Default)]
struct RegisterCode {
    /// Every function runs in the tree interpreter.
    off: bool,
    funcs: Rc<Vec<cjc_mir::regcode::Func>>,
    index: BTreeMap<String, usize>,
    /// Not in use now. A run that starts inside another needs its own.
    stacks: Vec<regexec::Stack>,
}

impl MirExecutor {
    /// Create a new MIR executor with the given deterministic RNG seed.
    ///
    /// The seed is forwarded to [`cjc_repro::Rng::seeded`] and determines all
    /// pseudo-random behavior. Two executors created with the same seed will
    /// produce bit-identical output for the same MIR program.
    ///
    /// # Arguments
    ///
    /// * `seed` - A 64-bit seed for the deterministic SplitMix64 RNG.
    pub fn new(seed: u64) -> Self {
        Self {
            functions: BTreeMap::new(),
            struct_defs: BTreeMap::new(),
            scopes: vec![BTreeMap::new()],
            gc_heap: GcHeap::new(1024),
            rng: Rng::seeded(seed),
            output: Vec::new(),
            start_time: Instant::now(),
            gc_collections: 0,
            current_fn: None,
            arena_alloc_count: 0,
            memo_cache: BTreeMap::new(),
            call_depth: 0,
            max_call_depth: cjc_runtime::call_stack::MAX_CALL_DEPTH,
            register_code: RegisterCode::default(),
            libraries_enabled: std::collections::BTreeSet::new(),
            call_cache: BTreeMap::new(),
            frame: Vec::new(),
            frame_stack: Vec::new(),
            trace_enabled: false,
            #[cfg(feature = "kind-check")]
            kind_check: None,
            qualified: String::new(),
            trace_node_ids: BTreeMap::new(),
            trace_instr_count: 0,
            trace_fp_ops: 0,
            trace_io_pending: false,
            trace_gc_pending: false,
            trace_alloc_bytes: 0,
        }
    }

    // -- Option B trace helpers ---------------------------------------------

    /// The function-name → NSS-node-index assignment captured at
    /// `exec()` when tracing was enabled. Empty on uninstrumented runs.
    /// Consumers (the recorded-trace predictor) pair this with the
    /// event vec returned by `run_program_instrumented`.
    pub fn trace_node_assignments(&self) -> &BTreeMap<String, u32> {
        &self.trace_node_ids
    }

    /// Emit one trace event attributed to the currently-executing
    /// function. Drains the since-last-emit counters (instructions,
    /// FP ops, io/gc flags). No-op when tracing is disabled or the
    /// current function has no node assignment.
    ///
    /// Determinism: every field derives from executor state that is
    /// itself deterministic (frame sizes, counters, heap live counts)
    /// — no clocks, no atomics (OPTION_B_DESIGN.md §4).
    fn trace_emit(&mut self, branch_taken: bool) {
        if !self.trace_enabled {
            return;
        }
        let node = match &self.current_fn {
            Some(name) => match self.trace_node_ids.get(name) {
                Some(&n) => n,
                None => return,
            },
            // Top-level (__main) statements attribute to the entry
            // function's node, which is always assignment 0 candidate;
            // if absent, skip rather than mis-attribute.
            None => match self.trace_node_ids.values().next() {
                Some(&n) => n,
                None => return,
            },
        };
        let instr = std::mem::take(&mut self.trace_instr_count);
        let fp = std::mem::take(&mut self.trace_fp_ops);
        let alloc = std::mem::take(&mut self.trace_alloc_bytes);
        let denom = instr.max(1) as f64;
        let thermal_raw = fp as f64 / denom;
        // Heap proxy: GC-heap live objects at page granularity plus
        // arena allocations at cache-line granularity. Both counters
        // are deterministic executor state (no Rc::strong_count — see
        // design §4.2).
        let gc_live = self.gc_heap.live_count() as u64;
        let heap_gc = gc_live.saturating_mul(4096);
        let heap_arena = self.arena_alloc_count.saturating_mul(64);
        let heap_bytes = heap_gc.saturating_add(heap_arena);
        let event = cjc_nss::mir_adapter::MirTraceEvent {
            tick: 0, // overwritten by the collector
            block_id: node,
            register_pressure: (self.frame.len() as f64 / 256.0).min(1.0),
            heap_bytes_in_use: heap_bytes,
            call_depth: (self.frame_stack.len() as u32).saturating_add(1),
            branch_taken,
            io_event: std::mem::take(&mut self.trace_io_pending),
            gc_event: std::mem::take(&mut self.trace_gc_pending),
            instruction_count: instr.max(1),
            thermal_intensity: thermal_raw.min(1.0),
            alloc_bytes_in_window: alloc,
        };
        trace::with_trace(|c| c.emit(event));
    }

    // -- Tier-0 perf (Stage 3) call-frame helpers --------------------------

    /// Current frame base — index in `self.frame` where the active
    /// function's slots begin. Returns 0 if no frame is active (we're at
    /// the top level / inside `__main`).
    #[inline(always)]
    fn frame_base(&self) -> usize {
        self.frame_stack.last().copied().unwrap_or(0)
    }

    /// Read slot-resolved local at index `slot` in the current frame.
    /// Returns `None` if no frame is active or `slot` is out of range
    /// (defensive — should never happen given the lowering invariants).
    #[inline(always)]
    fn frame_get(&self, slot: u32) -> Option<&Value> {
        if self.frame_stack.is_empty() {
            return None;
        }
        let idx = self.frame_base() + slot as usize;
        self.frame.get(idx)
    }

    /// Write slot-resolved local. Returns true if the write hit the frame
    /// (`frame_stack` non-empty and `slot` in range), false otherwise.
    #[inline(always)]
    fn frame_set(&mut self, slot: u32, val: Value) -> bool {
        if self.frame_stack.is_empty() {
            return false;
        }
        let idx = self.frame_base() + slot as usize;
        if idx < self.frame.len() {
            self.frame[idx] = val;
            true
        } else {
            false
        }
    }

    /// Scan AST import declarations and populate `libraries_enabled`.
    /// Must be called before `exec()` when running from an AST Program.
    pub fn scan_ast_imports(&mut self, program: &cjc_ast::Program) {
        self.libraries_enabled.clear();
        for decl in &program.declarations {
            if let cjc_ast::DeclKind::Import(imp) = &decl.kind {
                if let Some(first) = imp.path.first() {
                    self.libraries_enabled.insert(first.name.clone());
                }
            }
        }
    }

    // -- Scope management ---------------------------------------------------

    fn push_scope(&mut self) {
        self.scopes.push(BTreeMap::new());
    }

    fn pop_scope(&mut self) {
        self.scopes.pop();
    }

    /// Bind a variable in the innermost (current) scope.
    ///
    /// If a variable with the same name already exists in the current scope it
    /// is overwritten. Variables in outer scopes are not affected.
    ///
    /// # Arguments
    ///
    /// * `name` - Variable name.
    /// * `val`  - Value to bind.
    pub fn define(&mut self, name: &str, val: Value) {
        if let Some(scope) = self.scopes.last_mut() {
            scope.insert(name.to_string(), val);
        }
    }

    fn lookup(&self, name: &str) -> Option<&Value> {
        for scope in self.scopes.iter().rev() {
            if let Some(v) = scope.get(name) {
                return Some(v);
            }
        }
        None
    }

    fn assign(&mut self, name: &str, val: Value) -> Result<(), MirExecError> {
        for scope in self.scopes.iter_mut().rev() {
            if scope.contains_key(name) {
                scope.insert(name.to_string(), val);
                return Ok(());
            }
        }
        Err(MirExecError::Runtime(format!(
            "assignment to undefined variable `{name}`"
        )))
    }

    /// Mutable access to the scope-chain binding `assign(name, ..)` would write.
    fn lookup_mut(&mut self, name: &str) -> Option<&mut Value> {
        self.scopes.iter_mut().rev().find_map(|scope| scope.get_mut(name))
    }

    /// Mutable access to the binding that `exec_assign(target, ..)` writes,
    /// for a bare-variable target: the frame slot for `VarLocal` (only
    /// when a frame is active, since `exec_assign` never falls back to
    /// the scope chain for `VarLocal`) and the scope chain for `Var`.
    fn binding_mut(&mut self, target: &MirExprKind) -> Option<&mut Value> {
        match target {
            MirExprKind::Var(name) => self.lookup_mut(name),
            MirExprKind::VarLocal { slot, .. } => {
                if self.frame_stack.is_empty() {
                    return None;
                }
                let idx = self.frame_base() + *slot as usize;
                self.frame.get_mut(idx)
            }
            _ => None,
        }
    }

    /// Option B / Phase F cost accounting for a builtin call: element-wise
    /// FP work and Rc-buffer allocation. Every path that dispatches to a
    /// builtin table runs this exactly once, so traces are the same
    /// whether or not the call took the ADR-0048 move path.
    fn trace_builtin_call(&mut self, name: &str, args: &[Value]) {
        if self.trace_enabled {
            let w = builtin_tensor_fp_work(name, args);
            if w > 0 {
                self.trace_fp_ops = self.trace_fp_ops.saturating_add(w);
            }
            // Phase F: builtin results that materialize Rc buffers.
            let a = builtin_alloc_bytes(name, args);
            if a > 0 {
                self.trace_alloc_bytes = self.trace_alloc_bytes.saturating_add(a);
            }
        }
    }

    // -- Move on last use (ADR-0048) ------------------------------------------

    /// Fast path for `x = f(..., x, ...)` where `f` is an owned-argument
    /// builtin (`cjc_runtime::builtins::OWNED_ARG_BUILTINS`) and `x` is a
    /// variable passed exactly once as a bare argument.
    ///
    /// Semantics are identical to `cjc-eval`'s `try_assign_move`. All
    /// arguments are evaluated left to right. If `x` still holds the array
    /// it had in its argument position, its handle is dropped (leaving
    /// `Void`) so the builtin's `Rc::make_mut` sees refcount 1 and mutates
    /// in place; if a later argument changed `x`, nothing is dropped. On
    /// success the result is written back to `x`; on failure the argument
    /// is restored before the error propagates. No user code runs in
    /// between, so the placeholder is unobservable.
    ///
    /// Binding resolution follows ADR-0024: the target and the argument
    /// must be the same `VarLocal { slot }` (frame storage) or the same
    /// `Var(name)` (scope chain). `binding_mut` returns exactly the storage
    /// `exec_assign` writes. Captured variables inside a lifted closure
    /// body are ordinary `Var` params of that body. Closure envs hold
    /// their own snapshot (an extra refcount), so `make_mut` copies and the
    /// closure never sees the mutation.
    ///
    /// Returns `None` (having evaluated nothing) when the pattern doesn't apply.
    fn try_assign_move(&mut self, target: &MirExpr, value: &MirExpr) -> Option<MirExecResult> {
        if !matches!(target.kind, MirExprKind::Var(_) | MirExprKind::VarLocal { .. }) {
            return None;
        }
        let MirExprKind::Call { callee, args } = &value.kind else { return None };
        // Builtins are emitted as `Var(name)`; a `VarLocal` callee is a
        // local binding, so it never reaches the builtin tables.
        let MirExprKind::Var(fname) = &callee.kind else { return None };
        // Must resolve to the shared builtin exactly as `dispatch_call`
        // would: no user fn shadowing it, and (conservatively) no
        // scope binding of the same name.
        if !cjc_runtime::builtins::is_owned_arg_builtin(fname)
            || self.functions.contains_key(fname.as_str())
            || self.lookup(fname).is_some()
        {
            return None;
        }
        let same_binding = |arg: &MirExpr| match (&arg.kind, &target.kind) {
            (MirExprKind::Var(a), MirExprKind::Var(t)) => a == t,
            (MirExprKind::VarLocal { slot: a, .. }, MirExprKind::VarLocal { slot: t, .. }) => a == t,
            _ => false,
        };
        let mut bare = args.iter().enumerate().filter(|(_, a)| same_binding(a));
        let (pos, _) = bare.next()?;
        if bare.next().is_some() || self.binding_mut(&target.kind).is_none() {
            return None;
        }

        let mut vals: Vec<Value> = Vec::with_capacity(args.len());
        for arg in args {
            match self.eval_expr(arg) {
                Ok(v) => vals.push(v),
                Err(e) => return Some(Err(e)),
            }
        }
        // Drop the binding's handle, unless a later argument gave `x` another value.
        let moved = match self.binding_mut(&target.kind) {
            Some(binding) if cjc_runtime::builtins::is_same_array(binding, &vals[pos]) => {
                *binding = Value::Void;
                true
            }
            _ => false,
        };

        self.trace_builtin_call(fname, &vals);
        match cjc_runtime::builtins::dispatch_builtin_owned(fname, &mut vals) {
            Ok(Some(result)) => {
                let binding = self.binding_mut(&target.kind)?;
                *binding = result;
                Some(Ok(Value::Void))
            }
            outcome => {
                // Restore before propagating so the binding is intact.
                if moved {
                    if let Some(binding) = self.binding_mut(&target.kind) {
                        *binding = std::mem::replace(&mut vals[pos], Value::Void);
                    }
                }
                Some(Err(MirExecError::Runtime(match outcome {
                    Err(msg) => msg,
                    _ => format!("internal: owned-arg builtin `{fname}` was not dispatched"),
                })))
            }
        }
    }

    /// Fast path for `t = t.set(indices, value)`, for the same variable `t` on both sides: writes
    /// through the variable, so the buffer is copied only if something else shares it. Without
    /// it the call holds a second handle, and every write copies the whole tensor.
    ///
    /// As in [`Self::eval_call`], the arguments are evaluated before `t` is read, so they may even
    /// assign `t`. A failed write leaves `t` unchanged. Traces do not move: `set` has no entry in
    /// [`method_tensor_fp_work`] or [`method_alloc_bytes`].
    ///
    /// Returns `None`, having evaluated nothing, when the pattern does not apply. The same as
    /// `cjc-eval`'s `try_tensor_set`.
    fn try_tensor_set(&mut self, target: &MirExpr, value: &MirExpr) -> Option<MirExecResult> {
        let MirExprKind::Call { callee, args } = &value.kind else { return None };
        let MirExprKind::Field { object, name } = &callee.kind else { return None };
        if name != "set" {
            return None;
        }
        let var = match (&object.kind, &target.kind) {
            (MirExprKind::Var(a), MirExprKind::Var(t)) if a == t => a,
            (MirExprKind::VarLocal { slot: a, name }, MirExprKind::VarLocal { slot: t, .. }) if a == t => name,
            _ => return None,
        };
        // `eval_call` prefers a function called `<var>.set`; leave that, and any receiver that
        // is not a tensor, to it.
        if !matches!(self.binding_mut(&target.kind), Some(Value::Tensor(_)))
            || self.functions.contains_key(&format!("{var}.set"))
        {
            return None;
        }
        Some(self.tensor_set(target, object, args))
    }

    fn tensor_set(&mut self, target: &MirExpr, object: &MirExpr, args: &[MirExpr]) -> MirExecResult {
        let args = args.iter().map(|a| self.eval_expr(a)).collect::<Result<Vec<_>, _>>()?;
        if let Some(Value::Tensor(_)) = self.binding_mut(&target.kind) {
            let (indices, val) = self.tensor_set_args(&args)?;
            if let Some(Value::Tensor(t)) = self.binding_mut(&target.kind) {
                t.set(&indices, val)?;
            }
            return Ok(Value::Void);
        }
        // An argument assigned something else to the variable: the ordinary path from here.
        let receiver = self.eval_expr(object)?;
        let val = self.dispatch_method(receiver, "set", args)?;
        self.exec_assign(target, val)?;
        Ok(Value::Void)
    }

    // -- Program execution --------------------------------------------------

    /// Execute a lowered [`MirProgram`].
    ///
    /// Register all function and struct definitions, then execute the
    /// `__main` function body (which contains top-level let/const/stmt
    /// declarations). If a user-defined `main()` function exists it is
    /// called afterward and its return value becomes the program result.
    ///
    /// # Arguments
    ///
    /// * `program` - The lowered MIR program to execute.
    ///
    /// # Returns
    ///
    /// The final [`Value`] produced by the program, or a [`MirExecError`]
    /// if execution fails.
    ///
    /// # Errors
    ///
    /// Returns [`MirExecError::Runtime`] on type mismatches, undefined
    /// variables, division by zero, or other runtime failures.
    pub fn exec(&mut self, program: &MirProgram) -> MirExecResult {
        // Option B: cache the TLS collector's enabled flag once, and
        // build the deterministic fn-name → node-index assignment in
        // MIR program order — the exact assignment the NSS predictor
        // reconstructs at predict time, so recorded block_ids line up.
        self.trace_enabled = trace::with_trace(|c| c.is_enabled());
        if self.trace_enabled {
            self.trace_node_ids.clear();
            for (idx, func) in program.functions.iter().enumerate() {
                self.trace_node_ids.insert(func.name.clone(), idx as u32);
            }
        }

        // A new definition may change what a memoized function returns.
        if program.functions.iter().any(|f| f.name != "__main") {
            self.memo_cache.clear();
        }

        // Register all functions and struct defs
        // P1-5: Store as Rc to avoid cloning bodies on every call.
        let first = self.functions.is_empty() && self.scopes.iter().all(BTreeMap::is_empty);
        for func in &program.functions {
            self.functions
                .insert(func.name.clone(), Rc::new(func.clone()));
        }
        for sd in &program.struct_defs {
            self.struct_defs.insert(sd.name.clone(), sd.clone());
        }

        // Not when tracing: the events describe the interpreter's statements.
        let funcs = if self.register_code.off || self.trace_enabled {
            Vec::new()
        } else {
            // With functions of an earlier run too, because these may call them.
            let functions: Vec<&MirFunction> = self.functions.values().map(|f| &**f).collect();
            let kinds = cjc_mir::kinds::of_functions(&functions, first);
            let names = cjc_mir::regcode::Names {
                is_function: &|name| self.functions.contains_key(name),
                is_builtin: &|name| self.is_known_builtin(name),
                is_in_place: &|name| cjc_runtime::builtins::is_owned_arg_builtin(name) && self.is_known_builtin(name),
            };
            cjc_mir::regcode::compile(&functions, &kinds, &names)
        };
        let code = &mut self.register_code;
        code.index = funcs.iter().enumerate().map(|(i, f)| (f.name.clone(), i)).collect();
        code.funcs = Rc::new(funcs);

        #[cfg(feature = "kind-check")]
        if self.kind_check.is_some() {
            self.kind_check = Some(Box::new(kind_check::KindCheck::new(program, &self.functions)));
        }

        // Execute __main
        let main_fn = self.functions.get("__main").cloned();
        if let Some(main_fn) = main_fn {
            let result = match self.exec_body(&main_fn.body) {
                // `return g(x);` outside a function. No caller will run the call, so it runs here;
                // then it is the same error as any other `return` there.
                Err(MirExecError::TailCall { name, args }) => {
                    return Err(MirExecError::Return(self.call_function(&name, &args)?));
                }
                result => result?,
            };

            // If there is a user-defined `main` function, call it
            if self.functions.contains_key("main") {
                let r = self.call_function("main", &[]);
                if self.trace_enabled {
                    // Option B: drain the residual instruction window.
                    // Without this, statements executed after the LAST
                    // emit site (e.g. straight-lined code whose loops
                    // were optimized away) would never be counted —
                    // under-reporting energy on exactly the programs
                    // optimization helped most.
                    self.trace_emit(false);
                }
                return r;
            }

            if self.trace_enabled {
                self.trace_emit(false);
            }
            return Ok(result);
        }

        Ok(Value::Void)
    }

    /// Execute a body that is NOT in tail position (see [`Self::exec_body_in`]).
    fn exec_body(&mut self, body: &MirBody) -> MirExecResult {
        self.exec_body_in(body, false)
    }

    /// Execute a body. `tail` is true only when this body's value becomes the
    /// enclosing function's return value: the function body itself, and —
    /// recursively — the branches of an `if`/`match`/block that is in tail
    /// position (as a result expression, or as the final statement of a
    /// result-less tail body). Only then may a direct call in result position
    /// be emitted as `TailCall` for the trampoline in `call_function`.
    ///
    /// A body nested anywhere else (a call argument, an operand, a loop body,
    /// `__main`) must use `tail = false`: otherwise the `TailCall` signal
    /// escapes that expression and the trampoline jumps to the callee in the
    /// middle of evaluating the caller — a silently wrong result.
    fn exec_body_in(&mut self, body: &MirBody, tail: bool) -> MirExecResult {
        let mut last = Value::Void;
        let n = body.stmts.len();
        for (i, stmt) in body.stmts.iter().enumerate() {
            let stmt_tail = tail && body.result.is_none() && i + 1 == n;
            last = self.exec_stmt_in(stmt, stmt_tail)?;
        }
        if let Some(ref expr) = body.result {
            if !tail {
                return self.eval_expr(expr);
            }
            // P1-2: Detect tail call in the result-expression position.
            // A body like `fn foo(n) { foo(n-1) }` lowers to a body with no
            // stmts and a result expr that is a direct call.  Emit TailCall so
            // the trampoline in call_function can loop instead of recursing.
            if let MirExprKind::Call { callee, args } = &expr.kind {
                // Tier-0 perf (T0-b Stage 2): callees that resolve to a
                // local binding are emitted as VarLocal. Treat them
                // identically to Var here -- the inner check
                // `functions.contains_key(...)` still gates TCO to
                // user-defined functions (locals holding closure values
                // never satisfy it, so behavior is preserved).
                if let MirExprKind::Var(callee_name)
                | MirExprKind::VarLocal {
                    name: callee_name, ..
                } = &callee.kind
                {
                    if self.functions.contains_key(callee_name.as_str()) {
                        let evaluated_args: Result<Vec<Value>, _> =
                            args.iter().map(|a| self.eval_expr(a)).collect();
                        let evaluated_args = evaluated_args?;
                        return Err(MirExecError::TailCall {
                            name: callee_name.clone(),
                            args: evaluated_args,
                        });
                    }
                }
            }
            self.eval_expr_in_tail(expr)
        } else {
            Ok(last)
        }
    }

    fn exec_body_scoped(&mut self, body: &MirBody) -> MirExecResult {
        self.exec_body_scoped_in(body, false)
    }

    fn exec_body_scoped_in(&mut self, body: &MirBody, tail: bool) -> MirExecResult {
        self.push_scope();
        let result = self.exec_body_in(body, tail);
        self.pop_scope();
        result
    }

    /// Evaluate an expression in tail position: `if` / `match` / block
    /// forward tail position to their branches; anything else is ordinary.
    fn eval_expr_in_tail(&mut self, expr: &MirExpr) -> MirExecResult {
        match &expr.kind {
            MirExprKind::If { cond, then_body, else_body } => {
                self.eval_if(cond, then_body, else_body.as_ref(), true)
            }
            MirExprKind::Match { scrutinee, arms } => self.eval_match(scrutinee, arms, true),
            MirExprKind::Block(body) => self.exec_body_scoped_in(body, true),
            _ => self.eval_expr(expr),
        }
    }

    fn eval_if(
        &mut self,
        cond: &MirExpr,
        then_body: &MirBody,
        else_body: Option<&MirBody>,
        tail: bool,
    ) -> MirExecResult {
        let cond_val = self.eval_expr(cond)?;
        let cond_bool = match cond_val {
            Value::Bool(b) => b,
            other => {
                return Err(condition_not_bool("if", &other));
            }
        };
        if cond_bool {
            self.exec_body_scoped_in(then_body, tail)
        } else if let Some(else_b) = else_body {
            self.exec_body_scoped_in(else_b, tail)
        } else {
            Ok(Value::Void)
        }
    }

    fn eval_match(&mut self, scrutinee: &MirExpr, arms: &[MirMatchArm], tail: bool) -> MirExecResult {
        let scrut_val = self.eval_expr(scrutinee)?;
        for arm in arms {
            if let Some(bindings) = self.match_pattern(&arm.pattern, &scrut_val) {
                self.push_scope();
                // Tier-0 perf (Stage 5a): same source-of-truth
                // discipline as Let -- slot-carrying bindings
                // route through the frame ONLY; slot-less
                // bindings (none after Stage 4 inside fns, but
                // the variant supports them defensively) route
                // through the name chain ONLY.
                for (name, slot, val) in bindings {
                    match slot {
                        Some(s) => {
                            self.frame_set(s, val);
                        }
                        None => {
                            self.define(&name, val);
                        }
                    }
                }
                let result = self.exec_body_in(&arm.body, tail);
                self.pop_scope();
                return result;
            }
        }
        Err(MirExecError::Runtime(
            "non-exhaustive match: no arm matched".to_string(),
        ))
    }

    fn exec_stmt(&mut self, stmt: &MirStmt) -> MirExecResult {
        self.exec_stmt_in(stmt, false)
    }

    /// `tail`: this statement is the final statement of a result-less body in
    /// tail position, so its value is the function's return value.
    fn exec_stmt_in(&mut self, stmt: &MirStmt, tail: bool) -> MirExecResult {
        // Option B: count executed statements between trace events.
        // Single predictable branch on the uninstrumented path.
        if self.trace_enabled {
            self.trace_instr_count = self.trace_instr_count.saturating_add(1);
        }
        match stmt {
            MirStmt::Let {
                name,
                init,
                alloc_hint,
                slot,
                ..
            } => {
                let val = self.eval_expr(init)?;
                // Track arena-classified allocations for diagnostics.
                if let Some(cjc_mir::AllocHint::Arena) = alloc_hint {
                    self.arena_alloc_count += 1;
                }
                // Tier-0 perf (Stage 5a): single source of truth.
                //
                // - `slot.is_some()`: the lowering pass already
                //   slot-resolved every reference to this binding,
                //   so the frame is the only path readers take. Skip
                //   the name binding entirely.
                // - `slot.is_none()`: this is a `__main` top-level
                //   let (or a defensive fallback). References emit
                //   `Var(name)`, which walks the scope chain. Bind
                //   by name only.
                //
                // Stages 2-4 invariant: `slot.is_some()` IFF every
                // reference to `name` in this function emits VarLocal.
                // Closures don't capture by name -- their capture
                // expressions are evaluated at creation time and the
                // captured values are passed as PARAMS to the lifted
                // function, which is itself slot-resolved.
                match slot {
                    Some(s) => {
                        self.frame_set(*s, val);
                    }
                    None => {
                        self.define(name, val);
                    }
                }
                Ok(Value::Void)
            }
            MirStmt::Expr(expr) => {
                self.eval_expr(expr)?;
                Ok(Value::Void)
            }
            MirStmt::If {
                cond,
                then_body,
                else_body,
            } => {
                let cond_val = self.eval_expr(cond)?;
                let cond_bool = match cond_val {
                    Value::Bool(b) => b,
                    other => {
                        return Err(condition_not_bool("if", &other));
                    }
                };
                // Option B: branch resolution — record which way the
                // program actually went on the next emitted event.
                if self.trace_enabled {
                    self.trace_emit(cond_bool);
                }
                if cond_bool {
                    self.exec_body_scoped_in(then_body, tail)
                } else if let Some(else_b) = else_body {
                    self.exec_body_scoped_in(else_b, tail)
                } else {
                    Ok(Value::Void)
                }
            }
            MirStmt::While { cond, body } => {
                loop {
                    let cond_val = self.eval_expr(cond)?;
                    let cond_bool = match cond_val {
                        Value::Bool(b) => b,
                        other => {
                            return Err(condition_not_bool("while", &other));
                        }
                    };
                    if !cond_bool {
                        break;
                    }
                    // Option B: loop-iteration boundary — the single
                    // densest signal source (design §3.4 site 8). One
                    // event per iteration, branch_taken = true (the
                    // loop condition held).
                    if self.trace_enabled {
                        self.trace_emit(true);
                    }
                    match self.exec_body_scoped(body) {
                        Ok(_) => {}
                        Err(MirExecError::Break) => break,
                        Err(MirExecError::Continue) => continue,
                        Err(e) => return Err(e),
                    }
                }
                Ok(Value::Void)
            }
            MirStmt::Return(opt_expr) => {
                // P1-2: Tail-call optimization.
                // If the return value is a direct call to a user-defined function,
                // emit TailCall instead of recursing. The trampoline in
                // call_function will restart the loop without growing the stack.
                if let Some(expr) = opt_expr {
                    if let MirExprKind::Call { callee, args } = &expr.kind {
                        // Tier-0 perf (T0-b Stage 2): also match VarLocal
                        // in callee position. See comment in exec_body.
                        if let MirExprKind::Var(callee_name)
                        | MirExprKind::VarLocal {
                            name: callee_name, ..
                        } = &callee.kind
                        {
                            if self.functions.contains_key(callee_name.as_str()) {
                                // Evaluate all arguments before trampolining.
                                let evaluated_args: Result<Vec<Value>, _> =
                                    args.iter().map(|a| self.eval_expr(a)).collect();
                                let evaluated_args = evaluated_args?;
                                return Err(MirExecError::TailCall {
                                    name: callee_name.clone(),
                                    args: evaluated_args,
                                });
                            }
                        }
                    }
                    // Not a tail call — evaluate normally.
                    let val = self.eval_expr(expr)?;
                    Err(MirExecError::Return(val))
                } else {
                    Err(MirExecError::Return(Value::Void))
                }
            }
            MirStmt::Break => Err(MirExecError::Break),
            MirStmt::Continue => Err(MirExecError::Continue),
            MirStmt::NoGcBlock(body) => self.exec_body_scoped_in(body, tail),
        }
    }

    // -- Expression evaluation ----------------------------------------------

    /// Evaluate a single MIR expression and return its [`Value`].
    ///
    /// This is the core dispatch for MIR expression evaluation. It handles all
    /// [`MirExprKind`] variants including literals, binary/unary ops, variable
    /// lookups, function calls, field access, indexing, match expressions,
    /// closures, tensor literals, and more.
    ///
    /// Built-in function calls are dispatched via
    /// [`cjc_runtime::builtins`] to ensure parity with the AST interpreter.
    ///
    /// # Arguments
    ///
    /// * `expr` - The MIR expression to evaluate.
    ///
    /// # Returns
    ///
    /// The resulting [`Value`], or a [`MirExecError`] on failure.
    #[cfg(not(feature = "kind-check"))]
    #[inline(always)]
    pub fn eval_expr(&mut self, expr: &MirExpr) -> MirExecResult {
        self.eval_expr_inner(expr)
    }

    /// As in a build without `kind-check`, and compares the value with its inferred kind.
    #[cfg(feature = "kind-check")]
    pub fn eval_expr(&mut self, expr: &MirExpr) -> MirExecResult {
        let result = self.eval_expr_inner(expr);
        if let (Some(check), Ok(value)) = (&mut self.kind_check, &result) {
            check.see(expr, value);
        }
        result
    }

    fn eval_expr_inner(&mut self, expr: &MirExpr) -> MirExecResult {
        match &expr.kind {
            MirExprKind::IntLit(v) => Ok(Value::Int(*v)),
            MirExprKind::FloatLit(v) => Ok(Value::Float(*v)),
            MirExprKind::BoolLit(b) => Ok(Value::Bool(*b)),
            MirExprKind::NaLit => Ok(Value::Na),
            MirExprKind::StringLit(s) => Ok(Value::String(Rc::new(s.clone()))),
            MirExprKind::ByteStringLit(bytes) => Ok(Value::ByteSlice(Rc::new(bytes.clone()))),
            MirExprKind::ByteCharLit(b) => Ok(Value::U8(*b)),
            MirExprKind::RawStringLit(s) => Ok(Value::String(Rc::new(s.clone()))),
            MirExprKind::RawByteStringLit(bytes) => Ok(Value::ByteSlice(Rc::new(bytes.clone()))),
            MirExprKind::RegexLit { pattern, flags } => Ok(Value::Regex {
                pattern: pattern.clone(),
                flags: flags.clone(),
            }),
            MirExprKind::TensorLit { rows } => {
                let n_rows = rows.len();
                if n_rows == 0 {
                    return Ok(Value::Tensor(
                        Tensor::from_vec(vec![], &[0])
                            .map_err(|e| MirExecError::Runtime(format!("{e}")))?,
                    ));
                }
                let n_cols = rows[0].len();
                let mut data = Vec::with_capacity(n_rows * n_cols);
                for row in rows {
                    if n_rows > 1 && row.len() != n_cols {
                        return Err(MirExecError::Runtime(format!(
                            "tensor literal: row length mismatch, expected {} but got {}",
                            n_cols,
                            row.len()
                        )));
                    }
                    for expr in row {
                        let val = self.eval_expr(expr)?;
                        match val {
                            Value::Float(f) => data.push(f),
                            Value::Int(i) => data.push(i as f64),
                            _ => {
                                return Err(MirExecError::Runtime(
                                    "tensor literal elements must be numbers".to_string(),
                                ))
                            }
                        }
                    }
                }
                let shape = if n_rows == 1 {
                    vec![n_cols]
                } else {
                    vec![n_rows, n_cols]
                };
                Ok(Value::Tensor(
                    Tensor::from_vec(data, &shape)
                        .map_err(|e| MirExecError::Runtime(format!("{e}")))?,
                ))
            }
            MirExprKind::Var(name) => {
                if let Some(v) = self.lookup(name).cloned() {
                    return Ok(v);
                }
                // Fall back: if name is a registered function, produce a Fn value.
                // This allows passing functions as first-class values (e.g. opt.map(double)).
                if let Some(func) = self.functions.get(name.as_str()) {
                    let arity = func.params.len();
                    return Ok(Value::Fn(cjc_runtime::FnValue {
                        name: name.clone(),
                        arity,
                        body_id: 0,
                    }));
                }
                Err(MirExecError::Runtime(format!(
                    "undefined variable `{name}`"
                )))
            }
            MirExprKind::VarLocal { name, slot } => {
                // Tier-0 perf (Stage 3): frame fast-path. `frame_get`
                // returns `None` when no frame is active (Stage 2
                // structural compat) -- we then fall back to the
                // scope-chain lookup just like Var. The fast path is a
                // single indexed read; the fallback is the slow
                // BTreeMap walk we're trying to avoid.
                if let Some(v) = self.frame_get(*slot) {
                    return Ok(v.clone());
                }
                if let Some(v) = self.lookup(name).cloned() {
                    return Ok(v);
                }
                // Fall back: if name is a registered function, produce a Fn value.
                // This allows passing functions as first-class values (e.g. opt.map(double)).
                if let Some(func) = self.functions.get(name.as_str()) {
                    let arity = func.params.len();
                    return Ok(Value::Fn(cjc_runtime::FnValue {
                        name: name.clone(),
                        arity,
                        body_id: 0,
                    }));
                }
                Err(MirExecError::Runtime(format!(
                    "undefined variable `{name}`"
                )))
            }
            MirExprKind::Binary { op, left, right } => self.eval_binary(*op, left, right),
            MirExprKind::Unary { op, operand } => self.eval_unary(*op, operand),
            MirExprKind::Call { callee, args } => self.eval_call(callee, args),
            MirExprKind::Field { object, name } => self.eval_field(object, name),
            MirExprKind::Index { object, index } => self.eval_index(object, index),
            MirExprKind::MultiIndex { object, indices } => self.eval_multi_index(object, indices),
            MirExprKind::Assign { target, value } => {
                // ADR-0048: `x = f(..., x, ...)` moves `x` into the call.
                if let Some(result) = self.try_assign_move(target, value) {
                    return result;
                }
                if let Some(result) = self.try_tensor_set(target, value) {
                    return result;
                }
                let val = self.eval_expr(value)?;
                self.exec_assign(target, val)?;
                Ok(Value::Void)
            }
            MirExprKind::Block(body) => self.exec_body_scoped(body),
            MirExprKind::StructLit { name, fields } => {
                let mut field_map = BTreeMap::new();
                for (fname, fexpr) in fields {
                    let val = self.eval_expr(fexpr)?;
                    field_map.insert(fname.clone(), val);
                }
                Ok(Value::Struct {
                    name: name.clone(),
                    fields: field_map,
                })
            }
            MirExprKind::ArrayLit(elems) => {
                let mut vals = Vec::with_capacity(elems.len());
                for e in elems {
                    vals.push(self.eval_expr(e)?);
                }
                // Phase F: array literals are the highest-volume Rc
                // creation site in churn loops — price the element
                // slots into the allocation window.
                if self.trace_enabled {
                    self.trace_alloc_bytes = self
                        .trace_alloc_bytes
                        .saturating_add((vals.len() as u64).saturating_mul(ARRAY_ELEM_ALLOC_BYTES));
                }
                Ok(Value::Array(Rc::new(vals)))
            }
            MirExprKind::Col(name) => {
                // Produce a DExpr struct identical to what eval's col() builtin creates
                let mut fields = std::collections::BTreeMap::new();
                fields.insert(
                    "kind".to_string(),
                    Value::String(Rc::new("col".to_string())),
                );
                fields.insert("value".to_string(), Value::String(Rc::new(name.clone())));
                Ok(Value::Struct {
                    name: "DExpr".to_string(),
                    fields,
                })
            }
            MirExprKind::Lambda { params, body } => {
                let lambda_name = format!("<mir_lambda@{}>", params.len());
                // Create a MIR function for the lambda
                let mir_fn = MirFunction {
                    id: MirFnId(u32::MAX),
                    name: lambda_name.clone(),
                    type_params: vec![],
                    params: params.clone(),
                    return_type: None,
                    body: MirBody {
                        stmts: vec![],
                        result: Some(body.clone()),
                    },
                    is_nogc: false,
                    cfg_body: None,
                    decorators: vec![],
                    vis: cjc_ast::Visibility::Private,
                    local_count: 0,
                };
                self.functions.insert(lambda_name.clone(), Rc::new(mir_fn));
                Ok(Value::Fn(cjc_runtime::FnValue {
                    name: lambda_name,
                    arity: params.len(),
                    body_id: 0,
                }))
            }
            MirExprKind::MakeClosure { fn_name, captures } => {
                // Evaluate each capture expression to build the env
                let mut env = Vec::with_capacity(captures.len());
                for cap in captures {
                    env.push(self.eval_expr(cap)?);
                }
                // Look up the lifted function to determine the original
                // arity (total params minus captures)
                let total_params = self
                    .functions
                    .get(fn_name)
                    .map(|f| f.params.len())
                    .unwrap_or(0);
                let arity = total_params - env.len();
                Ok(Value::Closure {
                    fn_name: Rc::from(fn_name.as_str()), // &str -> Rc<str> (once per closure creation)
                    env,
                    arity,
                })
            }
            MirExprKind::If {
                cond,
                then_body,
                else_body,
            } => self.eval_if(cond, then_body, else_body.as_ref(), false),
            MirExprKind::Match { scrutinee, arms } => self.eval_match(scrutinee, arms, false),
            MirExprKind::TupleLit(elems) => {
                let mut vals = Vec::with_capacity(elems.len());
                for e in elems {
                    vals.push(self.eval_expr(e)?);
                }
                // Phase F: same pricing as array literals.
                if self.trace_enabled {
                    self.trace_alloc_bytes = self
                        .trace_alloc_bytes
                        .saturating_add((vals.len() as u64).saturating_mul(ARRAY_ELEM_ALLOC_BYTES));
                }
                Ok(Value::Tuple(Rc::new(vals)))
            }
            // Linalg opcodes
            MirExprKind::LinalgLU { operand } => {
                let val = self.eval_expr(operand)?;
                match val {
                    Value::Tensor(t) => {
                        let (l, u, _pivots) = t.lu_decompose()?;
                        Ok(Value::Tuple(Rc::new(vec![
                            Value::Tensor(l),
                            Value::Tensor(u),
                        ])))
                    }
                    _ => Err(MirExecError::Runtime("LU: expected Tensor".into())),
                }
            }
            MirExprKind::LinalgQR { operand } => {
                let val = self.eval_expr(operand)?;
                match val {
                    Value::Tensor(t) => {
                        let (q, r) = t.qr_decompose()?;
                        Ok(Value::Tuple(Rc::new(vec![
                            Value::Tensor(q),
                            Value::Tensor(r),
                        ])))
                    }
                    _ => Err(MirExecError::Runtime("QR: expected Tensor".into())),
                }
            }
            MirExprKind::LinalgCholesky { operand } => {
                let val = self.eval_expr(operand)?;
                match val {
                    Value::Tensor(t) => {
                        let l = t.cholesky()?;
                        Ok(Value::Tensor(l))
                    }
                    _ => Err(MirExecError::Runtime("Cholesky: expected Tensor".into())),
                }
            }
            MirExprKind::LinalgInv { operand } => {
                let val = self.eval_expr(operand)?;
                match val {
                    Value::Tensor(t) => {
                        let inv = t.inverse()?;
                        Ok(Value::Tensor(inv))
                    }
                    _ => Err(MirExecError::Runtime("Inv: expected Tensor".into())),
                }
            }
            MirExprKind::Broadcast {
                operand,
                target_shape,
            } => {
                let val = self.eval_expr(operand)?;
                let shape: Result<Vec<usize>, _> = target_shape
                    .iter()
                    .map(|e| {
                        self.eval_expr(e).and_then(|v| match v {
                            Value::Int(n) => Ok(n as usize),
                            _ => Err(MirExecError::Runtime(
                                "Broadcast: shape must be integers".into(),
                            )),
                        })
                    })
                    .collect();
                match val {
                    Value::Tensor(t) => {
                        let broadcasted = t.broadcast_to(&shape?)?;
                        Ok(Value::Tensor(broadcasted))
                    }
                    _ => Err(MirExecError::Runtime("Broadcast: expected Tensor".into())),
                }
            }
            MirExprKind::VariantLit {
                enum_name,
                variant,
                fields,
            } => {
                let mut field_vals = Vec::with_capacity(fields.len());
                for f in fields {
                    field_vals.push(self.eval_expr(f)?);
                }
                Ok(Value::Enum {
                    enum_name: enum_name.clone(),
                    variant: variant.clone(),
                    fields: field_vals,
                })
            }
            MirExprKind::Void => Ok(Value::Void),
        }
    }

    /// Try to match a value against a pattern. Returns Some(bindings) if it
    /// matches, None otherwise. Each binding triple is `(name, slot, value)`:
    /// when `slot` is `Some`, the caller writes `frame[base + slot] = value`
    /// AND `self.define(name, value)`; when `None`, only `define`. The
    /// double-bookkeeping is the same Stage 3 safety net (the name binding
    /// keeps closure-capture / Var-fallback paths working until Stage 5).
    fn match_pattern(
        &self,
        pattern: &MirPattern,
        value: &Value,
    ) -> Option<Vec<(String, Option<u32>, Value)>> {
        match pattern {
            MirPattern::Wildcard => Some(vec![]),
            MirPattern::Binding { name, slot } => Some(vec![(name.clone(), *slot, value.clone())]),
            MirPattern::LitInt(v) => match value {
                Value::Int(i) => {
                    if i == v {
                        Some(vec![])
                    } else {
                        None
                    }
                }
                _ => None,
            },
            MirPattern::LitFloat(v) => match value {
                Value::Float(f) => {
                    if f == v {
                        Some(vec![])
                    } else {
                        None
                    }
                }
                _ => None,
            },
            MirPattern::LitBool(v) => match value {
                Value::Bool(b) => {
                    if b == v {
                        Some(vec![])
                    } else {
                        None
                    }
                }
                _ => None,
            },
            MirPattern::LitString(v) => match value {
                Value::String(s) => {
                    if s.as_str() == v {
                        Some(vec![])
                    } else {
                        None
                    }
                }
                _ => None,
            },
            MirPattern::Tuple(pats) => match value {
                Value::Tuple(vals) => {
                    if pats.len() != vals.len() {
                        return None;
                    }
                    let mut all_bindings = Vec::new();
                    for (pat, val) in pats.iter().zip(vals.iter()) {
                        match self.match_pattern(pat, val) {
                            Some(bindings) => all_bindings.extend(bindings),
                            None => return None,
                        }
                    }
                    Some(all_bindings)
                }
                _ => None,
            },
            MirPattern::Struct { name, fields } => match value {
                Value::Struct {
                    name: val_name,
                    fields: val_fields,
                } => {
                    if name != val_name {
                        return None;
                    }
                    let mut all_bindings = Vec::new();
                    for (field_name, field_pat) in fields {
                        match val_fields.get(field_name) {
                            Some(field_val) => match self.match_pattern(field_pat, field_val) {
                                Some(bindings) => all_bindings.extend(bindings),
                                None => return None,
                            },
                            None => return None,
                        }
                    }
                    Some(all_bindings)
                }
                _ => None,
            },
            MirPattern::Variant {
                enum_name: _,
                variant,
                fields,
            } => match value {
                Value::Enum {
                    enum_name: _,
                    variant: val_variant,
                    fields: val_fields,
                } => {
                    if variant != val_variant {
                        return None;
                    }
                    if fields.len() != val_fields.len() {
                        return None;
                    }
                    let mut all_bindings = Vec::new();
                    for (pat, val) in fields.iter().zip(val_fields.iter()) {
                        match self.match_pattern(pat, val) {
                            Some(bindings) => all_bindings.extend(bindings),
                            None => return None,
                        }
                    }
                    Some(all_bindings)
                }
                _ => None,
            },
        }
    }

    // -- Binary operations --------------------------------------------------

    fn eval_binary(&mut self, op: BinOp, left: &MirExpr, right: &MirExpr) -> MirExecResult {
        // Short-circuit for logical operators
        if op == BinOp::And {
            let lv = self.eval_expr(left)?;
            return match lv {
                Value::Bool(false) => Ok(Value::Bool(false)),
                Value::Na => Ok(Value::Na),
                Value::Bool(true) => {
                    let rv = self.eval_expr(right)?;
                    match rv {
                        Value::Bool(b) => Ok(Value::Bool(b)),
                        Value::Na => Ok(Value::Na),
                        _ => Err(MirExecError::Runtime(
                            "`&&` requires Bool operands".to_string(),
                        )),
                    }
                }
                _ => Err(MirExecError::Runtime(
                    "`&&` requires Bool operands".to_string(),
                )),
            };
        }
        if op == BinOp::Or {
            let lv = self.eval_expr(left)?;
            return match lv {
                Value::Bool(true) => Ok(Value::Bool(true)),
                Value::Na => Ok(Value::Na),
                Value::Bool(false) => {
                    let rv = self.eval_expr(right)?;
                    match rv {
                        Value::Bool(b) => Ok(Value::Bool(b)),
                        Value::Na => Ok(Value::Na),
                        _ => Err(MirExecError::Runtime(
                            "`||` requires Bool operands".to_string(),
                        )),
                    }
                }
                _ => Err(MirExecError::Runtime(
                    "`||` requires Bool operands".to_string(),
                )),
            };
        }

        // Regex match/not-match operators
        if op == BinOp::Match || op == BinOp::NotMatch {
            let lv = self.eval_expr(left)?;
            let rv = self.eval_expr(right)?;
            let (hay, pat, flags) = match (&lv, &rv) {
                (Value::ByteSlice(b), Value::Regex { pattern, flags }) => {
                    (b.as_slice(), pattern.as_str(), flags.as_str())
                }
                (Value::String(s), Value::Regex { pattern, flags }) => {
                    (s.as_bytes(), pattern.as_str(), flags.as_str())
                }
                (Value::StrView(b), Value::Regex { pattern, flags }) => {
                    (b.as_slice(), pattern.as_str(), flags.as_str())
                }
                _ => {
                    return Err(MirExecError::Runtime(format!(
                        "`{}` requires (ByteSlice|String|StrView) ~= Regex, got {} and {}",
                        op,
                        lv.type_name(),
                        rv.type_name()
                    )));
                }
            };
            let matched = cjc_regex::is_match(pat, flags, hay);
            return if op == BinOp::Match {
                Ok(Value::Bool(matched))
            } else {
                Ok(Value::Bool(!matched))
            };
        }

        let lv = self.eval_expr(left)?;
        let rv = self.eval_expr(right)?;

        // Option B (Phase A1): tensor binops execute element-wise FP
        // work the scalar sites below cannot see — account it before
        // dispatch, mirroring the scalar counter's semantics.
        if self.trace_enabled {
            let w = tensor_binop_fp_work(&lv, &rv);
            if w > 0 {
                self.trace_fp_ops = self.trace_fp_ops.saturating_add(w);
            }
            // Phase F: the result tensor is a fresh Rc buffer.
            let a = tensor_binop_alloc_bytes(&lv, &rv);
            if a > 0 {
                self.trace_alloc_bytes = self.trace_alloc_bytes.saturating_add(a);
            }
        }

        self.binary_values(op, lv, rv)
    }

    /// `lv op rv`, for the operators that always evaluate both sides, except `~=` and `!~`.
    fn binary_values(&mut self, op: BinOp, lv: Value, rv: Value) -> MirExecResult {
        // The operands are given away, so that a temporary can receive the result.
        let (lv, rv) = match tensor_op(op) {
            Some(op) => match cjc_runtime::tensor_arith::values(lv, rv, op) {
                Ok(result) => return Ok(Value::Tensor(result?)),
                Err(operands) => operands,
            },
            None => (lv, rv),
        };

        match (&lv, &rv) {
            // NA propagation: any operation involving NA returns NA,
            // except == and != which return false/true respectively (SQL semantics).
            (Value::Na, _) | (_, Value::Na) => match op {
                BinOp::Eq => Ok(Value::Bool(false)),
                BinOp::Ne => Ok(Value::Bool(true)),
                _ => Ok(Value::Na),
            },
            (Value::Int(a), Value::Int(b)) => self.binop_int(op, *a, *b),
            (Value::Float(a), Value::Float(b)) => {
                // Option B: FP-op density feeds thermal_intensity
                // (design §3.4 site 4).
                if self.trace_enabled {
                    self.trace_fp_ops = self.trace_fp_ops.saturating_add(1);
                }
                self.binop_float(op, *a, *b)
            }
            (Value::Int(a), Value::Float(b)) => {
                if self.trace_enabled {
                    self.trace_fp_ops = self.trace_fp_ops.saturating_add(1);
                }
                self.binop_float(op, *a as f64, *b)
            }
            (Value::Float(a), Value::Int(b)) => {
                if self.trace_enabled {
                    self.trace_fp_ops = self.trace_fp_ops.saturating_add(1);
                }
                self.binop_float(op, *a, *b as f64)
            }
            (Value::Bool(a), Value::Bool(b)) => match op {
                BinOp::Eq => Ok(Value::Bool(a == b)),
                BinOp::Ne => Ok(Value::Bool(a != b)),
                _ => Err(MirExecError::Runtime(format!(
                    "cannot apply `{op}` to Bool values"
                ))),
            },
            (Value::String(a), Value::String(b)) => match op {
                BinOp::Add => Ok(Value::String(Rc::new(format!("{a}{b}")))),
                BinOp::Eq => Ok(Value::Bool(a == b)),
                BinOp::Ne => Ok(Value::Bool(a != b)),
                _ => Err(MirExecError::Runtime(format!(
                    "cannot apply `{op}` to String values"
                ))),
            },
            // F16 x F16 arithmetic
            (Value::F16(a), Value::F16(b)) => match op {
                BinOp::Add => Ok(Value::F16(a.add(*b))),
                BinOp::Sub => Ok(Value::F16(a.sub(*b))),
                BinOp::Mul => Ok(Value::F16(a.mul(*b))),
                BinOp::Div => Ok(Value::F16(a.div(*b))),
                BinOp::Eq => Ok(Value::Bool(a.to_f64() == b.to_f64())),
                BinOp::Ne => Ok(Value::Bool(a.to_f64() != b.to_f64())),
                BinOp::Lt => Ok(Value::Bool(a.to_f64() < b.to_f64())),
                BinOp::Le => Ok(Value::Bool(a.to_f64() <= b.to_f64())),
                BinOp::Gt => Ok(Value::Bool(a.to_f64() > b.to_f64())),
                BinOp::Ge => Ok(Value::Bool(a.to_f64() >= b.to_f64())),
                _ => Err(MirExecError::Runtime(format!(
                    "cannot apply `{op}` to f16 values"
                ))),
            },
            // Complex x Complex arithmetic
            (Value::Complex(a), Value::Complex(b)) => match op {
                BinOp::Add => Ok(Value::Complex(a.add(*b))),
                BinOp::Sub => Ok(Value::Complex(a.sub(*b))),
                BinOp::Mul => Ok(Value::Complex(a.mul_fixed(*b))),
                BinOp::Div => Ok(Value::Complex(a.div_fixed(*b))),
                BinOp::Eq => Ok(Value::Bool(a.re == b.re && a.im == b.im)),
                BinOp::Ne => Ok(Value::Bool(a.re != b.re || a.im != b.im)),
                _ => Err(MirExecError::Runtime(format!(
                    "cannot apply `{op}` to Complex values"
                ))),
            },
            (Value::Tensor(_), Value::Tensor(_)) => Err(MirExecError::Runtime(format!(
                "cannot apply `{op}` to Tensor values"
            ))),
            // Structural equality for records and structs.
            (
                Value::Struct {
                    name: n1,
                    fields: f1,
                },
                Value::Struct {
                    name: n2,
                    fields: f2,
                },
            ) => match op {
                BinOp::Eq => Ok(Value::Bool(structural_eq(n1, f1, n2, f2))),
                BinOp::Ne => Ok(Value::Bool(!structural_eq(n1, f1, n2, f2))),
                _ => Err(MirExecError::Runtime(format!(
                    "cannot apply `{op}` to {} and {}",
                    n1, n2
                ))),
            },
            _ => Err(MirExecError::Runtime(format!(
                "cannot apply `{op}` to {} and {}",
                lv.type_name(),
                rv.type_name()
            ))),
        }
    }

    fn binop_int(&self, op: BinOp, a: i64, b: i64) -> MirExecResult {
        match op {
            BinOp::Add => Ok(Value::Int(a.wrapping_add(b))),
            BinOp::Sub => Ok(Value::Int(a.wrapping_sub(b))),
            BinOp::Mul => Ok(Value::Int(a.wrapping_mul(b))),
            BinOp::Div => {
                if b == 0 {
                    Err(division_by_zero())
                } else {
                    // Wrapping, like `+ - *`: `i64::MIN / -1` would otherwise panic.
                    Ok(Value::Int(a.wrapping_div(b)))
                }
            }
            BinOp::Mod => {
                if b == 0 {
                    Err(modulo_by_zero())
                } else {
                    Ok(Value::Int(a.wrapping_rem(b)))
                }
            }
            BinOp::Eq => Ok(Value::Bool(a == b)),
            BinOp::Ne => Ok(Value::Bool(a != b)),
            BinOp::Lt => Ok(Value::Bool(a < b)),
            BinOp::Gt => Ok(Value::Bool(a > b)),
            BinOp::Le => Ok(Value::Bool(a <= b)),
            BinOp::Ge => Ok(Value::Bool(a >= b)),
            BinOp::Pow => Ok(Value::Int(cjc_repro::dmath::int_pow(a, b))),
            BinOp::BitAnd => Ok(Value::Int(a & b)),
            BinOp::BitOr => Ok(Value::Int(a | b)),
            BinOp::BitXor => Ok(Value::Int(a ^ b)),
            BinOp::Shl => Ok(Value::Int(a.wrapping_shl(b as u32))),
            BinOp::Shr => Ok(Value::Int(a.wrapping_shr(b as u32))),
            BinOp::And | BinOp::Or | BinOp::Match | BinOp::NotMatch => Err(MirExecError::Runtime(
                format!("cannot apply `{op}` to Int values"),
            )),
        }
    }

    fn binop_float(&self, op: BinOp, a: f64, b: f64) -> MirExecResult {
        match op {
            BinOp::Add => Ok(Value::Float(a + b)),
            BinOp::Sub => Ok(Value::Float(a - b)),
            BinOp::Mul => Ok(Value::Float(a * b)),
            BinOp::Div => Ok(Value::Float(a / b)),
            BinOp::Mod => Ok(Value::Float(a % b)),
            BinOp::Eq => Ok(Value::Bool(a == b)),
            BinOp::Ne => Ok(Value::Bool(a != b)),
            BinOp::Lt => Ok(Value::Bool(a < b)),
            BinOp::Gt => Ok(Value::Bool(a > b)),
            BinOp::Le => Ok(Value::Bool(a <= b)),
            BinOp::Ge => Ok(Value::Bool(a >= b)),
            BinOp::Pow => Ok(Value::Float(a.det_powf(b))),
            BinOp::And
            | BinOp::Or
            | BinOp::Match
            | BinOp::NotMatch
            | BinOp::BitAnd
            | BinOp::BitOr
            | BinOp::BitXor
            | BinOp::Shl
            | BinOp::Shr => Err(MirExecError::Runtime(format!(
                "cannot apply `{op}` to Float values"
            ))),
        }
    }

    // -- Unary operations ---------------------------------------------------

    fn eval_unary(&mut self, op: UnaryOp, operand: &MirExpr) -> MirExecResult {
        let val = self.eval_expr(operand)?;
        self.unary_value(op, val)
    }

    fn unary_value(&mut self, op: UnaryOp, val: Value) -> MirExecResult {
        match (op, &val) {
            // Wrapping, like binary `-`: `-i64::MIN` panics in debug builds.
            (UnaryOp::Neg, Value::Int(v)) => Ok(Value::Int(v.wrapping_neg())),
            (UnaryOp::Neg, Value::Float(v)) => Ok(Value::Float(-v)),
            (UnaryOp::Neg, Value::Tensor(t)) => {
                // Option B (Phase A1): element-wise FP negation.
                if self.trace_enabled {
                    self.trace_fp_ops = self.trace_fp_ops.saturating_add(t.len() as u64);
                }
                Ok(Value::Tensor(t.map(|x| -x)))
            }
            (UnaryOp::Neg, Value::F16(v)) => Ok(Value::F16(v.neg())),
            (UnaryOp::Neg, Value::Complex(z)) => Ok(Value::Complex(z.neg())),
            (UnaryOp::Not, Value::Bool(b)) => Ok(Value::Bool(!b)),
            (UnaryOp::BitNot, Value::Int(v)) => Ok(Value::Int(!v)),
            _ => Err(MirExecError::Runtime(format!(
                "cannot apply `{op}` to {}",
                val.type_name()
            ))),
        }
    }

    // -- Call dispatch -------------------------------------------------------

    fn eval_call(&mut self, callee: &MirExpr, args: &[MirExpr]) -> MirExecResult {
        let mut arg_vals: Vec<Value> = Vec::with_capacity(args.len());
        for arg in args {
            arg_vals.push(self.eval_expr(arg)?);
        }

        match &callee.kind {
            // Tier-0 perf (T0-b Stage 5a): split the Var / VarLocal
            // dispatch paths. `dispatch_call(name, ...)` consults the
            // scope chain to find Closure / Fn values bound to a name
            // -- which works for top-level Var references but NOT for
            // slot-resolved locals (whose binding lives only in the
            // frame after Stage 5a). For `VarLocal`, evaluate the
            // callee through `eval_expr` (which reads `frame[slot]`)
            // and dispatch on the resulting Value -- the same path
            // the catch-all arm below uses.
            MirExprKind::Var(name) => self.dispatch_call(name, arg_vals),
            MirExprKind::VarLocal { name, slot } => {
                // Fast path: top-level function names are still emitted
                // as Var, so a VarLocal callee whose name happens to
                // match a registered fn means the lowering classified
                // it as a local that SHADOWS a top-level fn -- in that
                // case the local binding wins. We still try the
                // registered-functions table first because that's the
                // historic precedence in dispatch_call (`user functions
                // take priority over builtins`), but only if the local
                // slot resolves to a non-Fn / non-Closure value (i.e.,
                // the local isn't actually holding a callable).
                // Stage 5b: read the callee from the frame by REFERENCE
                // and build the owned dispatch state without deep-cloning
                // the whole `Value::Closure`. The old `.cloned()` copied
                // the closure's `env` Vec on every call and then the
                // `extend` reallocated it; here we clone the captured
                // elements straight into a pre-sized `full_args` (no
                // realloc) and clone only the fn name, releasing the frame
                // borrow before dispatching. Allocation-only; dispatch
                // semantics unchanged.
                enum CalleeKind {
                    Func(Rc<str>),
                    Closure(Rc<str>, Vec<Value>),
                    NotCallable(String),
                }
                let kind = match self.frame_get(*slot) {
                    Some(Value::Fn(fv)) => Some(CalleeKind::Func(Rc::from(fv.name.as_str()))),
                    Some(Value::Closure { fn_name, env, .. }) => {
                        let mut full_args = Vec::with_capacity(env.len() + arg_vals.len());
                        full_args.extend(env.iter().cloned());
                        Some(CalleeKind::Closure(fn_name.clone(), full_args))
                    }
                    Some(other) => Some(CalleeKind::NotCallable(other.type_name().to_string())),
                    None => None,
                };
                match kind {
                    Some(CalleeKind::Func(fname)) => {
                        return self.call_function(&fname, &arg_vals);
                    }
                    Some(CalleeKind::Closure(fn_name, mut full_args)) => {
                        full_args.extend(arg_vals);
                        return self.call_function(&fn_name, &full_args);
                    }
                    Some(CalleeKind::NotCallable(type_name)) => {
                        return Err(MirExecError::Runtime(format!(
                            "cannot call value of type {type_name}"
                        )));
                    }
                    None => {}
                }
                // Fallback: frame was empty (no active call) -- treat
                // as a name reference. Should not happen given lowering
                // invariants, but keep the safety net symmetric with
                // VarLocal reads.
                self.dispatch_call(name, arg_vals)
            }
            MirExprKind::Field { object, name } => {
                // Static method: Tensor.zeros(...) etc. The object name
                // for a static dispatch is always a top-level type name
                // (Var), but be permissive and accept VarLocal too in case
                // a future feature binds type names to locals.
                if let MirExprKind::Var(obj_name) | MirExprKind::VarLocal { name: obj_name, .. } =
                    &object.kind
                {
                    let qualified = self.take_qualified(obj_name, name);
                    if self.is_known_builtin(&qualified) || self.functions.contains_key(&qualified)
                    {
                        let result = self.dispatch_call(&qualified, arg_vals);
                        self.qualified = qualified;
                        return result;
                    }
                    self.qualified = qualified;
                }
                // Instance method
                let obj_val = self.eval_expr(object)?;
                self.dispatch_method(obj_val, name, arg_vals)
            }
            _ => {
                let callee_val = self.eval_expr(callee)?;
                match callee_val {
                    Value::Fn(fv) => self.call_function(&fv.name, &arg_vals),
                    Value::Closure { fn_name, env, .. } => {
                        // Prepend captured env values to the argument list
                        let mut full_args = env;
                        full_args.extend(arg_vals);
                        self.call_function(&fn_name, &full_args)
                    }
                    _ => Err(MirExecError::Runtime(format!(
                        "cannot call value of type {}",
                        callee_val.type_name()
                    ))),
                }
            }
        }
    }

    /// `owner.method`, to look up a function of that name. Give it back with
    /// `self.qualified = name`, so that the next call allocates nothing. A nested call finds an
    /// empty buffer.
    fn take_qualified(&mut self, owner: &str, method: &str) -> String {
        let mut name = std::mem::take(&mut self.qualified);
        name.clear();
        name.push_str(owner);
        name.push('.');
        name.push_str(method);
        name
    }

    fn is_known_builtin(&self, name: &str) -> bool {
        matches!(
            name,
            "print"
                | "to_string"
                | "Tensor.zeros"
                | "Tensor.ones"
                | "Tensor.randn"
                | "Tensor.from_vec"
                | "matmul"
                | "Buffer.alloc"
                | "len"
                | "push"
                | "assert"
                | "assert_eq"
                | "clock"
                | "gc_alloc"
                | "gc_collect"
                | "gc_live_count"
                | "peak_rss"
                | "linalg.lu"
                | "linalg.qr"
                | "linalg.cholesky"
                | "linalg.inv"
                | "Map.new"
                | "Map.insert"
                | "Map.get"
                | "Map.remove"
                | "Map.len"
                | "Map.contains_key"
                | "SparseCsr.matvec"
                | "SparseCsr.to_dense"
                | "SparseCoo.to_csr"
                | "Tensor.from_bytes"
                | "Scratchpad.new"
                | "PagedKvCache.new"
                | "AlignedByteSlice.from_bytes"
                | "attention"
                // Phase 8: CSV / Data Logistics
                | "Csv.parse"
                | "Csv.parse_tsv"
                | "Csv.stream_sum"
                | "Csv.stream_minmax"
                | "f16_to_f64"
                | "f64_to_f16"
                | "f16_to_f32"
                | "f32_to_f16"
                | "bf16_to_f32"
                | "f32_to_bf16"
                | "Complex"
                // JSON builtins
                | "json_parse"
                | "json_stringify"
                // DateTime builtins
                | "datetime_now"
                | "datetime_from_epoch"
                | "datetime_from_parts"
                | "datetime_year"
                | "datetime_month"
                | "datetime_day"
                | "datetime_hour"
                | "datetime_minute"
                | "datetime_second"
                | "datetime_diff"
                | "datetime_add_millis"
                | "datetime_format"
                // File I/O builtins
                | "file_read"
                | "file_write"
                | "file_exists"
                | "file_lines"
                // Window functions
                | "window_sum"
                | "window_mean"
                | "window_min"
                | "window_max"
                // Sprint 1: Descriptive statistics
                | "mean"
                | "variance"
                | "sd"
                | "se"
                | "median"
                | "quantile"
                | "iqr"
                | "skewness"
                | "kurtosis"
                | "z_score"
                | "standardize"
                | "n_distinct"
                // Sprint 2: Correlation + Inference
                | "cor"
                | "cov"
                | "normal_cdf"
                // Phase 1 step 5: Philox keys
                | "rng_key"
                | "rng_split"
                | "rng_fold_in"
                | "rng_uniform"
                | "rng_normal"
                | "normal_pdf"
                | "normal_ppf"
                | "t_cdf"
                | "chi2_cdf"
                | "f_cdf"
                | "chi2_sf"
                | "f_sf"
                | "t_test"
                | "t_test_two_sample"
                | "chi_squared_test"
                // Sprint 3: Linalg
                | "det"
                | "solve"
                | "lstsq"
                | "trace"
                | "norm_frobenius"
                | "eigh"
                | "matrix_rank"
                | "kron"
                // Sprint 4: ML
                | "mse_loss"
                | "cross_entropy_loss"
                | "huber_loss"
                | "binary_cross_entropy"
                | "hinge_loss"
                | "confusion_matrix"
                | "auc_roc"
                // Sprint 5: Analyst QoL
                | "cumsum"
                | "cumprod"
                | "cummax"
                | "cummin"
                | "lag"
                | "lead"
                | "rank"
                | "dense_rank"
                | "row_number"
                | "histogram"
                | "sample_variance"
                | "sample_sd"
                | "sample_cov"
                // Sprint 6: Advanced
                | "t_ppf"
                | "chi2_ppf"
                | "f_ppf"
                | "binomial_pmf"
                | "binomial_cdf"
                | "poisson_pmf"
                | "poisson_cdf"
                | "t_test_paired"
                | "anova_oneway"
                | "f_test"
                | "lm"
                | "rfft"
                | "psd"
                // Tensor activations & utilities
                | "sigmoid"
                | "tanh_activation"
                | "leaky_relu"
                | "relu"
                | "silu"
                | "mish"
                | "argmax"
                | "argmin"
                | "clamp"
                | "one_hot"
                // Tensor shape & slicing
                | "reshape"
                | "tensor_slice"
                | "slice"
                // Phase B1: Weighted & robust statistics
                | "weighted_mean"
                | "weighted_var"
                | "trimmed_mean"
                | "winsorize"
                | "mad"
                | "mode"
                | "percentile_rank"
                // Phase B2: Rank correlations
                | "spearman_cor"
                | "kendall_cor"
                | "partial_cor"
                | "cor_ci"
                // Phase B3: Linear algebra extensions
                | "cond"
                | "norm_1"
                | "norm_inf"
                | "schur"
                | "matrix_exp"
                // Phase B4: ML training extensions
                | "cat"
                | "stack"
                | "topk"
                | "batch_norm"
                | "dropout_mask"
                | "lr_step_decay"
                | "lr_cosine"
                | "lr_linear_warmup"
                | "l1_penalty"
                | "l2_penalty"
                // Phase B5: Analyst QoL extensions
                | "case_when"
                | "ntile"
                | "percent_rank"
                | "cume_dist"
                | "wls"
                // Phase B6: Advanced FFT & Distributions
                | "hann"
                | "hamming"
                | "blackman"
                | "fft_arbitrary"
                | "fft_2d"
                | "ifft_2d"
                | "beta_pdf"
                | "beta_cdf"
                | "gamma_pdf"
                | "gamma_cdf"
                | "exp_pdf"
                | "exp_cdf"
                | "weibull_pdf"
                | "weibull_cdf"
                // Phase B7: Non-parametric tests & multiple comparisons
                | "tukey_hsd"
                | "mann_whitney"
                | "kruskal_wallis"
                | "wilcoxon_signed_rank"
                | "bonferroni"
                | "fdr_bh"
                | "logistic_regression"
                // Phase C1: GradGraph Language API
                | "GradGraph.new"
                // Phase C2: Optimizer constructors
                | "Adam.new"
                | "Sgd.new"
                // RNN cells
                | "lstm_cell" | "gru_cell"
                // Phase C3: Bitwise operations
                // Phase C6: I/O & Collection Utilities
                | "read_line"
                | "array_push"
                | "array_pop"
                | "array_contains"
                | "array_reverse"
                | "array_flatten"
                | "array_len"
                | "array_slice"
                // Phase C5: Set constructor
                | "Set.new"
                // Phase C4: Sorting & Tensor Indexing
                | "argsort"
                | "gather"
                | "scatter"
                | "index_select"
                | "bit_and"
                | "bit_or"
                | "bit_xor"
                | "bit_not"
                | "bit_shl"
                | "bit_shr"
                | "popcount"
                // ML primitives: embedding & batch
                | "embedding"
                | "batch_indices"
                // Phase D: RL primitives
                | "log"
                | "exp"
                | "categorical_sample"
                // Phase E: Mathematics Hardening
                | "sin" | "cos" | "tan" | "asin" | "acos" | "atan" | "atan2"
                | "sinh" | "cosh" | "tanh" | "tanh_scalar"
                | "pow" | "log2" | "log10" | "log1p" | "expm1"
                | "ceil" | "round"
                | "min" | "max" | "sign"
                | "hypot"
                | "PI" | "E" | "TAU" | "INF" | "NAN_VAL"
                | "dot" | "outer" | "cross" | "norm"
                // CANA Phase 3.5a: fused tensor primitives
                | "fused_matmul_dot" | "fused_matmul_norm" | "fused_matmul_matmul"
                | "Tensor.linspace" | "Tensor.arange" | "Tensor.eye"
                | "Tensor.full" | "Tensor.diag" | "Tensor.uniform"
                // ML Autodiff builtins
                | "stop_gradient" | "grad_checkpoint" | "clip_grad" | "grad_scale"
                // CJC Snap builtins
                | "snap" | "restore" | "snap_hash"
                | "snap_save" | "snap_load" | "snap_to_json"
                | "memo_call"
                // Parity: builtins present in eval that were missing here
                | "sort" | "sqrt" | "floor" | "abs" | "int" | "float" | "isnan" | "isinf"
                // Tidy builder builtins
                | "col" | "desc" | "asc" | "dexpr_binop"
                | "tidy_count" | "tidy_sum" | "tidy_mean" | "tidy_min" | "tidy_max"
                | "tidy_first" | "tidy_last"
                // regex composition helpers
                | "regex_or" | "regex_seq" | "regex_explain"
                | "regex_captures" | "regex_named_capture" | "regex_capture_count"
                // stringr builtins
                | "str_detect" | "str_extract" | "str_extract_all"
                | "str_replace" | "str_replace_all" | "str_split"
                | "str_count" | "str_trim" | "str_to_upper" | "str_to_lower"
                | "str_starts" | "str_ends" | "str_sub" | "str_len"
                // v0.1: Broadcasting builtins
                | "broadcast" | "broadcast2"
                // Bastion primitives
                | "nth_element" | "median_fast" | "quantile_fast"
                | "filter_mask" | "sample_indices"
                | "erf" | "erfc"
                // Stationarity tests
                | "adf_test" | "kpss_test" | "pp_test"
                // Phase 2 Beta Hardening: I/O & Map builtins
                | "args" | "getenv"
                | "map_new" | "map_set" | "map_get" | "map_keys" | "map_values" | "map_contains"
                // TidyView Phase 1: Data I/O
                | "read_csv" | "write_csv"
                | "dir_list" | "path_join"
                // DataFrame free-standing builtins (DS surface expansion)
                | "df_read_csv"
                | "pivot_wider" | "pivot_longer"
                | "df_distinct" | "df_rename"
                | "df_anti_join" | "df_semi_join" | "df_full_join"
                | "df_fill_na" | "df_drop_na"
                // TidyView Phase 5: Preprocessing builtins
                | "fillna" | "is_na" | "drop_na" | "is_not_null" | "interpolate_linear" | "coalesce"
                | "cut" | "qcut" | "min_max_scale" | "robust_scale"
                // Array higher-order functions
                | "range" | "array_map" | "array_filter" | "array_reduce"
                | "array_any" | "array_all" | "array_find"
                | "array_enumerate" | "array_zip" | "array_sort_by" | "array_unique"
                // Categorical / Factor builtins
                | "as_factor" | "factor_levels" | "factor_codes"
                | "fct_relevel" | "fct_lump" | "fct_count"
                // Sampling & cross-validation
                // Normality tests & effect sizes
                | "jarque_bera" | "anderson_darling" | "ks_test"
                | "cohens_d" | "eta_squared" | "cramers_v"
                | "levene_test" | "bartlett_test"
                // Sampling & cross-validation
                | "latin_hypercube" | "sobol_sequence"
                | "train_test_split" | "kfold_indices"
                | "bootstrap" | "permutation_test" | "stratified_split"
                // Extended date/time builtins
                | "parse_date" | "date_format"
                | "year" | "month" | "day" | "hour" | "minute" | "second"
                | "date_diff" | "date_add" | "now"
                // NA alias
                | "fill_na"
                // Regularized regression
                | "ridge_regression" | "lasso_regression" | "elastic_net"
        ) || (self.libraries_enabled.contains("vizor")
            && matches!(name, "vizor_plot" | "vizor_plot_xy"))
    }

    fn dispatch_call(&mut self, name: &str, args: Vec<Value>) -> MirExecResult {
        // User-defined functions always take priority over builtins
        // (allows shadowing builtin names like "outer", "min", etc.)
        if self.functions.contains_key(name) {
            return self.call_function(name, &args);
        }
        // If the name refers to a variable holding a Closure or Fn value,
        // dispatch through it rather than looking for a named function.
        if !self.is_known_builtin(name) {
            if let Some(val) = self.lookup(name).cloned() {
                match val {
                    Value::Closure { fn_name, env, .. } => {
                        let mut full_args = env;
                        full_args.extend(args);
                        return self.call_function(&fn_name, &full_args);
                    }
                    Value::Fn(fv) => {
                        return self.call_function(&fv.name, &args);
                    }
                    _ => {}
                }
            }
        }

        self.dispatch_builtin_call(name, args)
    }

    /// Kept out of [`Self::dispatch_call`]: this function's locals take up to 58 KB of stack in a
    /// debug build, and every nested user call would hold them.
    #[inline(never)]
    fn dispatch_builtin_call(&mut self, name: &str, args: Vec<Value>) -> MirExecResult {
        // Option B (Phase A1): FP-heavy tensor builtins (`matmul`,
        // `dot`, `sum`, ...) perform element-wise FP work the scalar
        // binop counter cannot see — account it pre-dispatch. Placed
        // after the user-function/closure short-circuits (a user
        // function shadowing `matmul` must not be priced as a tensor
        // op) and before BOTH dispatch paths below (inline cache + slow
        // path), so each call is counted exactly once.
        self.trace_builtin_call(name, &args);

        // Tier-0 inline cache: if we've seen this name resolve to a specific
        // satellite dispatcher before, jump straight there. Skips the slow
        // stateful-builtin match + the 3-of-4 satellite tries that would
        // otherwise miss before the right one matches. This check runs AFTER
        // the user-function and closure-variable checks above so static
        // builtins never shadow dynamic dispatch -- but BEFORE the stateful
        // match below so we save the most work per hit.
        if let Some(&kind) = self.call_cache.get(name) {
            return match kind {
                CallDispatch::Runtime => {
                    match cjc_runtime::builtins::dispatch_builtin(name, &args) {
                        Ok(Some(value)) => Ok(value),
                        Ok(None) => Err(MirExecError::Runtime(format!(
                            "call cache inconsistency: `{name}` cached as Runtime but dispatcher returned None"
                        ))),
                        Err(msg) => Err(MirExecError::Runtime(msg)),
                    }
                }
                CallDispatch::Quantum => match cjc_quantum::dispatch_quantum(name, &args) {
                    Ok(Some(value)) => Ok(value),
                    Ok(None) => Err(MirExecError::Runtime(format!(
                        "call cache inconsistency: `{name}` cached as Quantum but dispatcher returned None"
                    ))),
                    Err(msg) => Err(MirExecError::Runtime(msg)),
                },
                CallDispatch::GradGraph => match cjc_ad::dispatch_grad_graph(name, &args) {
                    Ok(Some(value)) => Ok(value),
                    Ok(None) => Err(MirExecError::Runtime(format!(
                        "call cache inconsistency: `{name}` cached as GradGraph but dispatcher returned None"
                    ))),
                    Err(msg) => Err(MirExecError::Runtime(msg)),
                },
                CallDispatch::Abng => match cjc_abng::dispatch_abng(name, &args) {
                    Ok(Some(value)) => Ok(value),
                    Ok(None) => Err(MirExecError::Runtime(format!(
                        "call cache inconsistency: `{name}` cached as Abng but dispatcher returned None"
                    ))),
                    Err(msg) => Err(MirExecError::Runtime(msg)),
                },
                CallDispatch::Locke => match cjc_locke::dispatch_locke(name, &args) {
                    Ok(Some(value)) => Ok(value),
                    Ok(None) => Err(MirExecError::Runtime(format!(
                        "call cache inconsistency: `{name}` cached as Locke but dispatcher returned None"
                    ))),
                    Err(msg) => Err(MirExecError::Runtime(msg)),
                },
                CallDispatch::Seshat => match horus::dispatch_seshat(name, &args) {
                    Ok(Some(value)) => Ok(value),
                    Ok(None) => Err(MirExecError::Runtime(format!(
                        "call cache inconsistency: `{name}` cached as Seshat but dispatcher returned None"
                    ))),
                    Err(msg) => Err(MirExecError::Runtime(msg)),
                },
            };
        }
        // Stateful builtins that need interpreter state
        match name {
            "print" => {
                // Option B: IO-family builtin (design §3.4 site 5).
                if self.trace_enabled {
                    self.trace_io_pending = true;
                }
                let parts: Vec<String> = args.iter().map(|v| format!("{v}")).collect();
                let line = parts.join(" ");
                println!("{line}");
                self.output.push(line);
                return Ok(Value::Void);
            }
            "Tensor.randn" => {
                let shape = cjc_runtime::builtins::value_to_shape(&args[0])
                    .map_err(MirExecError::Runtime)?;
                let t = Tensor::randn(&shape, &mut self.rng);
                return Ok(Value::Tensor(t));
            }
            "Tensor.uniform" => {
                let shape = cjc_runtime::builtins::value_to_shape(&args[0])
                    .map_err(MirExecError::Runtime)?;
                let total: usize = shape.iter().product();
                let data: Vec<f64> = (0..total)
                    .map(|_| {
                        let u = self.rng.next_f64().abs();
                        u - u.floor()
                    })
                    .collect();
                return Ok(Value::Tensor(
                    Tensor::from_vec(data, &shape)
                        .map_err(|e| MirExecError::Runtime(format!("{e}")))?,
                ));
            }
            "categorical_sample" => {
                if args.len() != 1 {
                    return Err(MirExecError::Runtime(
                        "categorical_sample requires 1 argument: probs tensor".into(),
                    ));
                }
                let probs = match &args[0] {
                    Value::Tensor(t) => t,
                    _ => {
                        return Err(MirExecError::Runtime(format!(
                            "categorical_sample requires a Tensor, got {}",
                            args[0].type_name()
                        )))
                    }
                };
                let u = self.rng.next_f64().abs();
                let u = u - u.floor(); // ensure [0, 1)
                let idx = cjc_runtime::builtins::categorical_sample_with_u(probs, u)
                    .map_err(MirExecError::Runtime)?;
                return Ok(Value::Int(idx));
            }
            "sample_indices" => {
                // sample_indices(n, k, replace, seed) — uses interpreter RNG
                if args.len() < 2 || args.len() > 4 {
                    return Err(MirExecError::Runtime(
                        "sample_indices requires 2-4 arguments: n, k, [replace], [seed]".into(),
                    ));
                }
                let n = match &args[0] {
                    Value::Int(i) => *i as usize,
                    _ => {
                        return Err(MirExecError::Runtime(
                            "sample_indices: n must be an integer".into(),
                        ))
                    }
                };
                let k = match &args[1] {
                    Value::Int(i) => *i as usize,
                    _ => {
                        return Err(MirExecError::Runtime(
                            "sample_indices: k must be an integer".into(),
                        ))
                    }
                };
                let replace = if args.len() >= 3 {
                    match &args[2] {
                        Value::Bool(b) => *b,
                        _ => {
                            return Err(MirExecError::Runtime(
                                "sample_indices: replace must be a bool".into(),
                            ))
                        }
                    }
                } else {
                    false
                };
                // Use interpreter RNG seed (deterministic), or explicit seed if provided
                let seed = if args.len() >= 4 {
                    match &args[3] {
                        Value::Int(i) => *i as u64,
                        _ => {
                            return Err(MirExecError::Runtime(
                                "sample_indices: seed must be an integer".into(),
                            ))
                        }
                    }
                } else {
                    self.rng.next_u64()
                };
                let indices = cjc_runtime::stats::sample_indices(n, k, replace, seed)
                    .map_err(MirExecError::Runtime)?;
                let values: Vec<Value> =
                    indices.into_iter().map(|i| Value::Int(i as i64)).collect();
                return Ok(Value::Array(std::rc::Rc::new(values)));
            }
            "clock" => {
                let elapsed = self.start_time.elapsed().as_secs_f64();
                return Ok(Value::Float(elapsed));
            }
            "datetime_now" | "now" => {
                return Ok(Value::Int(cjc_runtime::datetime::datetime_now()));
            }
            "gc_alloc" => {
                let tag = if args.is_empty() {
                    "anon".to_string()
                } else {
                    format!("{}", args[0])
                };
                let _ref = self.gc_heap.alloc(tag);
                return Ok(Value::Void);
            }
            "gc_collect" => {
                self.gc_heap.collect(&[]);
                self.gc_collections += 1;
                // Option B: GC event (design §3.4 site 7).
                if self.trace_enabled {
                    self.trace_gc_pending = true;
                }
                return Ok(Value::Void);
            }
            "gc_live_count" => {
                return Ok(Value::Int(self.gc_heap.live_count() as i64));
            }
            // Phase C6: read_line (needs IO)
            "read_line" => {
                let mut line = String::new();
                std::io::stdin()
                    .read_line(&mut line)
                    .map_err(|e| MirExecError::Runtime(format!("read_line: {e}")))?;
                if line.ends_with('\n') {
                    line.pop();
                }
                if line.ends_with('\r') {
                    line.pop();
                }
                return Ok(Value::String(Rc::new(line)));
            }
            // Phase 2 Beta Hardening: args() — returns command-line arguments
            "args" => {
                let argv: Vec<Value> = std::env::args()
                    .skip(1)
                    .map(|s| Value::String(Rc::new(s)))
                    .collect();
                return Ok(Value::Array(Rc::new(argv)));
            }
            // ── CJC Snap builtins ─────────────────────────────────────
            "snap" => {
                if args.len() != 1 {
                    return Err(MirExecError::Runtime("snap requires 1 argument".into()));
                }
                if !cjc_snap::is_snappable(&args[0]) {
                    return Err(MirExecError::Runtime(format!(
                        "snap: cannot serialize {} (runtime-only type)",
                        args[0].type_name()
                    )));
                }
                let blob = cjc_snap::snap(&args[0]);
                let hash_hex = cjc_snap::hash::hex_string(&blob.content_hash);
                let size = blob.data.len() as i64;
                let mut fields = BTreeMap::new();
                fields.insert("hash".to_string(), Value::String(Rc::new(hash_hex)));
                fields.insert(
                    "data".to_string(),
                    Value::Bytes(Rc::new(RefCell::new(blob.data))),
                );
                fields.insert("size".to_string(), Value::Int(size));
                return Ok(Value::Struct {
                    name: "SnapBlob".to_string(),
                    fields,
                });
            }
            "restore" => {
                if args.len() != 1 {
                    return Err(MirExecError::Runtime("restore requires 1 argument".into()));
                }
                match &args[0] {
                    Value::Struct { name, fields } if name == "SnapBlob" => {
                        let hash_hex = match fields.get("hash") {
                            Some(Value::String(s)) => s.as_str().to_string(),
                            _ => {
                                return Err(MirExecError::Runtime(
                                    "restore: SnapBlob missing 'hash' field".into(),
                                ))
                            }
                        };
                        let data = match fields.get("data") {
                            Some(Value::Bytes(b)) => b.borrow().clone(),
                            _ => {
                                return Err(MirExecError::Runtime(
                                    "restore: SnapBlob missing 'data' field".into(),
                                ))
                            }
                        };
                        let content_hash = cjc_snap::hash::hex_to_hash(&hash_hex)
                            .map_err(|e| MirExecError::Runtime(format!("restore: {e}")))?;
                        let blob = cjc_snap::SnapBlob { content_hash, data };
                        let value = cjc_snap::restore(&blob)
                            .map_err(|e| MirExecError::Runtime(format!("restore: {e}")))?;
                        return Ok(value);
                    }
                    _ => {
                        return Err(MirExecError::Runtime(
                            "restore requires a SnapBlob struct".into(),
                        ))
                    }
                }
            }
            "snap_hash" => {
                if args.len() != 1 {
                    return Err(MirExecError::Runtime(
                        "snap_hash requires 1 argument".into(),
                    ));
                }
                if !cjc_snap::is_snappable(&args[0]) {
                    return Err(MirExecError::Runtime(format!(
                        "snap_hash: cannot hash {} (runtime-only type)",
                        args[0].type_name()
                    )));
                }
                let blob = cjc_snap::snap(&args[0]);
                let hex = cjc_snap::hash::hex_string(&blob.content_hash);
                return Ok(Value::String(Rc::new(hex)));
            }
            "snap_save" => {
                if args.len() != 2 {
                    return Err(MirExecError::Runtime(
                        "snap_save requires 2 arguments (value, path)".into(),
                    ));
                }
                let path = match &args[1] {
                    Value::String(s) => s.as_str().to_string(),
                    _ => {
                        return Err(MirExecError::Runtime(
                            "snap_save: second argument must be String path".into(),
                        ))
                    }
                };
                cjc_snap::persist::snap_save(&args[0], &path).map_err(MirExecError::Runtime)?;
                return Ok(Value::Void);
            }
            "snap_load" => {
                if args.len() != 1 {
                    return Err(MirExecError::Runtime(
                        "snap_load requires 1 argument (path)".into(),
                    ));
                }
                let path = match &args[0] {
                    Value::String(s) => s.as_str().to_string(),
                    _ => {
                        return Err(MirExecError::Runtime(
                            "snap_load: argument must be String path".into(),
                        ))
                    }
                };
                let value = cjc_snap::persist::snap_load(&path).map_err(MirExecError::Runtime)?;
                return Ok(value);
            }
            "snap_to_json" => {
                if args.len() != 1 {
                    return Err(MirExecError::Runtime(
                        "snap_to_json requires 1 argument".into(),
                    ));
                }
                let json = cjc_snap::snap_to_json(&args[0]).map_err(MirExecError::Runtime)?;
                return Ok(Value::String(Rc::new(json)));
            }
            "memo_call" => {
                if args.len() < 1 {
                    return Err(MirExecError::Runtime(
                        "memo_call requires at least 1 argument (fn_name)".into(),
                    ));
                }
                let fn_name = match &args[0] {
                    Value::String(s) => s.as_str().to_string(),
                    _ => {
                        return Err(MirExecError::Runtime(
                            "memo_call: first argument must be function name (String)".into(),
                        ))
                    }
                };
                let fn_args = args[1..].to_vec();
                let key = cjc_snap::memo_key(&fn_name, &fn_args);
                if let Some(cached) = key.as_ref().and_then(|k| self.memo_cache.get(k)) {
                    return Ok(cached.clone());
                }
                let result = self.dispatch_call(&fn_name, fn_args)?;
                if let Some(key) = key {
                    self.memo_cache.insert(key, result.clone());
                }
                return Ok(result);
            }
            // TidyView Phase 1: read_csv / write_csv
            "read_csv" => {
                if args.len() != 1 {
                    return Err(MirExecError::Runtime(
                        "read_csv requires 1 argument (path)".into(),
                    ));
                }
                let path = match &args[0] {
                    Value::String(s) => s.as_str().to_string(),
                    _ => {
                        return Err(MirExecError::Runtime(
                            "read_csv: argument must be String path".into(),
                        ))
                    }
                };
                let bytes = std::fs::read(&path)
                    .map_err(|e| MirExecError::Runtime(format!("read_csv: {}", e)))?;
                let df = CsvReader::new(CsvConfig::default())
                    .parse(&bytes)
                    .map_err(|e| MirExecError::Runtime(format!("read_csv: {}", e)))?;
                let mut fields = std::collections::BTreeMap::new();
                let mut col_names = Vec::new();
                let nrows = if df.columns.is_empty() {
                    0
                } else {
                    df.columns[0].1.len()
                };
                for (name, col) in &df.columns {
                    col_names.push(Value::String(Rc::new(name.clone())));
                    let arr: Vec<Value> = match col {
                        Column::Int(v) => v.iter().map(|x| Value::Int(*x)).collect(),
                        Column::Float(v) => v.iter().map(|x| Value::Float(*x)).collect(),
                        Column::Str(v) => v
                            .iter()
                            .map(|x| Value::String(Rc::new(x.clone())))
                            .collect(),
                        Column::Bool(v) => v.iter().map(|x| Value::Bool(*x)).collect(),
                        Column::Categorical { levels, codes } => codes
                            .iter()
                            .map(|c| Value::String(Rc::new(levels[*c as usize].clone())))
                            .collect(),
                        Column::CategoricalAdaptive(cc) => (0..cc.len())
                            .map(|i| {
                                let s = match cc.get(i) {
                                    None => String::new(),
                                    Some(b) => String::from_utf8_lossy(b).into_owned(),
                                };
                                Value::String(Rc::new(s))
                            })
                            .collect(),
                        Column::DateTime(v) => v.iter().map(|x| Value::Int(*x)).collect(),
                    };
                    fields.insert(name.clone(), Value::Array(Rc::new(arr)));
                }
                fields.insert("__nrows".to_string(), Value::Int(nrows as i64));
                fields.insert("__columns".to_string(), Value::Array(Rc::new(col_names)));
                return Ok(Value::Struct {
                    name: "DataFrame".to_string(),
                    fields,
                });
            }
            "write_csv" => {
                if args.len() != 2 {
                    return Err(MirExecError::Runtime(
                        "write_csv requires 2 arguments (path, data)".into(),
                    ));
                }
                let path = match &args[0] {
                    Value::String(s) => s.as_str().to_string(),
                    _ => {
                        return Err(MirExecError::Runtime(
                            "write_csv: first argument must be String path".into(),
                        ))
                    }
                };
                let (col_names, fields) = match &args[1] {
                    Value::Struct { fields, .. } => {
                        let names = match fields.get("__columns") {
                            Some(Value::Array(arr)) => arr
                                .iter()
                                .map(|v| match v {
                                    Value::String(s) => s.as_str().to_string(),
                                    _ => format!("{}", v),
                                })
                                .collect::<Vec<_>>(),
                            _ => fields
                                .keys()
                                .filter(|k| !k.starts_with("__"))
                                .cloned()
                                .collect(),
                        };
                        (names, fields.clone())
                    }
                    _ => {
                        return Err(MirExecError::Runtime(
                            "write_csv: second argument must be a DataFrame struct".into(),
                        ))
                    }
                };
                let mut csv = String::new();
                csv.push_str(&col_names.join(","));
                csv.push('\n');
                let nrows = if let Some(Value::Array(arr)) =
                    fields.get(col_names.first().unwrap_or(&String::new()))
                {
                    arr.len()
                } else {
                    0
                };
                for i in 0..nrows {
                    for (ci, cname) in col_names.iter().enumerate() {
                        if ci > 0 {
                            csv.push(',');
                        }
                        if let Some(Value::Array(arr)) = fields.get(cname) {
                            if i < arr.len() {
                                match &arr[i] {
                                    Value::String(s) => csv.push_str(s.as_str()),
                                    v => csv.push_str(&format!("{}", v)),
                                }
                            }
                        }
                    }
                    csv.push('\n');
                }
                std::fs::write(&path, &csv)
                    .map_err(|e| MirExecError::Runtime(format!("write_csv: {}", e)))?;
                return Ok(Value::Bool(true));
            }
            _ => {}
        }

        // Try shared (stateless) builtins. On success, populate the
        // inline cache so future calls to this name skip the chain above
        // and the 3 satellite checks below.
        match cjc_runtime::builtins::dispatch_builtin(name, &args) {
            Ok(Some(value)) => {
                self.call_cache
                    .insert(name.to_string(), CallDispatch::Runtime);
                return Ok(value);
            }
            Err(msg) => return Err(MirExecError::Runtime(msg)),
            Ok(None) => {} // not a shared builtin, fall through
        }

        // Quantum builtins (qubits, q_h, q_cx, q_measure, etc.)
        match cjc_quantum::dispatch_quantum(name, &args) {
            Ok(Some(value)) => {
                self.call_cache
                    .insert(name.to_string(), CallDispatch::Quantum);
                return Ok(value);
            }
            Err(msg) => return Err(MirExecError::Runtime(msg)),
            Ok(None) => {} // not a quantum builtin, fall through
        }

        // Phase 3c: language-level GradGraph primitives (grad_graph_*).
        // Same dispatch as cjc-eval's path so AST and MIR observe the same
        // ambient graph on a single thread.
        match cjc_ad::dispatch_grad_graph(name, &args) {
            Ok(Some(value)) => {
                self.call_cache
                    .insert(name.to_string(), CallDispatch::GradGraph);
                return Ok(value);
            }
            Err(msg) => return Err(MirExecError::Runtime(msg)),
            Ok(None) => {} // not a grad_graph_* builtin, fall through
        }

        // ABNG Phase 0.1: language-level Adaptive Belief Radix Graph
        // primitives (abng_*). Same routing pattern as dispatch_grad_graph
        // — both executors share the same per-thread arena.
        match cjc_abng::dispatch_abng(name, &args) {
            Ok(Some(value)) => {
                self.call_cache.insert(name.to_string(), CallDispatch::Abng);
                return Ok(value);
            }
            Err(msg) => return Err(MirExecError::Runtime(msg)),
            Ok(None) => {} // not an abng_* builtin, fall through
        }

        // Locke v0.2: language-level analytics primitives (locke_*).
        match cjc_locke::dispatch_locke(name, &args) {
            Ok(Some(value)) => {
                self.call_cache
                    .insert(name.to_string(), CallDispatch::Locke);
                return Ok(value);
            }
            Err(msg) => return Err(MirExecError::Runtime(msg)),
            Ok(None) => {} // not a locke_* builtin, fall through
        }

        // Seshat v0.1: language-level cross-language profiler markers (seshat_*).
        // Write-only sink emitters; same routing pattern as cjc-locke so both
        // executors share one per-thread trace sink.
        match horus::dispatch_seshat(name, &args) {
            Ok(Some(value)) => {
                self.call_cache
                    .insert(name.to_string(), CallDispatch::Seshat);
                return Ok(value);
            }
            Err(msg) => return Err(MirExecError::Runtime(msg)),
            Ok(None) => {} // not a seshat_* builtin, fall through
        }

        // PINN training builtins (bypass builtins.rs — cjc-ad dep)
        match name {
            "pinn_train_burgers" => {
                if args.len() != 5 {
                    return Err(MirExecError::Runtime(
                        "pinn_train_burgers requires 5 args (epochs, lr, n_colloc, nu, seed)"
                            .into(),
                    ));
                }
                let epochs = match &args[0] {
                    Value::Int(v) => *v as usize,
                    _ => return Err(MirExecError::Runtime("epochs must be Int".into())),
                };
                let lr = match &args[1] {
                    Value::Float(v) => *v,
                    Value::Int(v) => *v as f64,
                    _ => return Err(MirExecError::Runtime("lr must be numeric".into())),
                };
                let n_colloc = match &args[2] {
                    Value::Int(v) => *v as usize,
                    _ => return Err(MirExecError::Runtime("n_colloc must be Int".into())),
                };
                let nu = match &args[3] {
                    Value::Float(v) => *v,
                    Value::Int(v) => *v as f64,
                    _ => return Err(MirExecError::Runtime("nu must be numeric".into())),
                };
                let seed = match &args[4] {
                    Value::Int(v) => *v as u64,
                    _ => return Err(MirExecError::Runtime("seed must be Int".into())),
                };
                let config = cjc_ad::pinn::BurgersConfig {
                    epochs,
                    lr,
                    nu,
                    n_collocation: n_colloc,
                    seed,
                    ..cjc_ad::pinn::BurgersConfig::default()
                };
                let result = cjc_ad::pinn::pinn_burgers_train(&config);
                return Ok(pinn_result_to_value("BurgersResult", &result));
            }
            "pinn_train_poisson" => {
                if args.len() != 4 {
                    return Err(MirExecError::Runtime(
                        "pinn_train_poisson requires 4 args (epochs, lr, n_colloc, seed)".into(),
                    ));
                }
                let epochs = match &args[0] {
                    Value::Int(v) => *v as usize,
                    _ => return Err(MirExecError::Runtime("epochs must be Int".into())),
                };
                let lr = match &args[1] {
                    Value::Float(v) => *v,
                    Value::Int(v) => *v as f64,
                    _ => return Err(MirExecError::Runtime("lr must be numeric".into())),
                };
                let n_colloc = match &args[2] {
                    Value::Int(v) => *v as usize,
                    _ => return Err(MirExecError::Runtime("n_colloc must be Int".into())),
                };
                let seed = match &args[3] {
                    Value::Int(v) => *v as u64,
                    _ => return Err(MirExecError::Runtime("seed must be Int".into())),
                };
                let config = cjc_ad::pinn::PoissonConfig {
                    epochs,
                    lr,
                    n_collocation: n_colloc,
                    seed,
                    ..cjc_ad::pinn::PoissonConfig::default()
                };
                let result = cjc_ad::pinn::pinn_poisson_2d_train(&config);
                return Ok(pinn_result_to_value("PoissonResult", &result));
            }
            "pinn_train_heat" => {
                if args.len() != 5 {
                    return Err(MirExecError::Runtime(
                        "pinn_train_heat requires 5 args (epochs, lr, n_colloc, alpha, seed)"
                            .into(),
                    ));
                }
                let epochs = match &args[0] {
                    Value::Int(v) => *v as usize,
                    _ => return Err(MirExecError::Runtime("epochs must be Int".into())),
                };
                let lr = match &args[1] {
                    Value::Float(v) => *v,
                    Value::Int(v) => *v as f64,
                    _ => return Err(MirExecError::Runtime("lr must be numeric".into())),
                };
                let n_colloc = match &args[2] {
                    Value::Int(v) => *v as usize,
                    _ => return Err(MirExecError::Runtime("n_colloc must be Int".into())),
                };
                let alpha = match &args[3] {
                    Value::Float(v) => *v,
                    Value::Int(v) => *v as f64,
                    _ => return Err(MirExecError::Runtime("alpha must be numeric".into())),
                };
                let seed = match &args[4] {
                    Value::Int(v) => *v as u64,
                    _ => return Err(MirExecError::Runtime("seed must be Int".into())),
                };
                let config = cjc_ad::pinn::HeatConfig {
                    epochs,
                    lr,
                    alpha,
                    n_collocation: n_colloc,
                    seed,
                    ..cjc_ad::pinn::HeatConfig::default()
                };
                let result = cjc_ad::pinn::pinn_heat_1d_nn_train(&config);
                return Ok(pinn_result_to_value("HeatResult", &result));
            }
            "pinn_train_wave" => {
                if args.len() != 5 {
                    return Err(MirExecError::Runtime(
                        "pinn_train_wave requires 5 args".into(),
                    ));
                }
                let epochs = match &args[0] {
                    Value::Int(v) => *v as usize,
                    _ => return Err(MirExecError::Runtime("epochs must be Int".into())),
                };
                let lr = match &args[1] {
                    Value::Float(v) => *v,
                    Value::Int(v) => *v as f64,
                    _ => return Err(MirExecError::Runtime("lr must be numeric".into())),
                };
                let n_colloc = match &args[2] {
                    Value::Int(v) => *v as usize,
                    _ => return Err(MirExecError::Runtime("n_colloc must be Int".into())),
                };
                let c = match &args[3] {
                    Value::Float(v) => *v,
                    Value::Int(v) => *v as f64,
                    _ => return Err(MirExecError::Runtime("c must be numeric".into())),
                };
                let seed = match &args[4] {
                    Value::Int(v) => *v as u64,
                    _ => return Err(MirExecError::Runtime("seed must be Int".into())),
                };
                let config = cjc_ad::pinn::WaveConfig {
                    epochs,
                    lr,
                    c,
                    n_collocation: n_colloc,
                    seed,
                    ..Default::default()
                };
                return Ok(pinn_result_to_value(
                    "WaveResult",
                    &cjc_ad::pinn::pinn_wave_train(&config),
                ));
            }
            "pinn_train_helmholtz" => {
                if args.len() != 5 {
                    return Err(MirExecError::Runtime(
                        "pinn_train_helmholtz requires 5 args".into(),
                    ));
                }
                let epochs = match &args[0] {
                    Value::Int(v) => *v as usize,
                    _ => return Err(MirExecError::Runtime("epochs must be Int".into())),
                };
                let lr = match &args[1] {
                    Value::Float(v) => *v,
                    Value::Int(v) => *v as f64,
                    _ => return Err(MirExecError::Runtime("lr must be numeric".into())),
                };
                let n_colloc = match &args[2] {
                    Value::Int(v) => *v as usize,
                    _ => return Err(MirExecError::Runtime("n_colloc must be Int".into())),
                };
                let k = match &args[3] {
                    Value::Float(v) => *v,
                    Value::Int(v) => *v as f64,
                    _ => return Err(MirExecError::Runtime("k must be numeric".into())),
                };
                let seed = match &args[4] {
                    Value::Int(v) => *v as u64,
                    _ => return Err(MirExecError::Runtime("seed must be Int".into())),
                };
                let config = cjc_ad::pinn::HelmholtzConfig {
                    epochs,
                    lr,
                    k,
                    n_collocation: n_colloc,
                    seed,
                    ..Default::default()
                };
                return Ok(pinn_result_to_value(
                    "HelmholtzResult",
                    &cjc_ad::pinn::pinn_helmholtz_train(&config),
                ));
            }
            "pinn_train_diffreact" => {
                if args.len() != 6 {
                    return Err(MirExecError::Runtime(
                        "pinn_train_diffreact requires 6 args".into(),
                    ));
                }
                let epochs = match &args[0] {
                    Value::Int(v) => *v as usize,
                    _ => return Err(MirExecError::Runtime("epochs must be Int".into())),
                };
                let lr = match &args[1] {
                    Value::Float(v) => *v,
                    Value::Int(v) => *v as f64,
                    _ => return Err(MirExecError::Runtime("lr must be numeric".into())),
                };
                let n_colloc = match &args[2] {
                    Value::Int(v) => *v as usize,
                    _ => return Err(MirExecError::Runtime("n_colloc must be Int".into())),
                };
                let diffusion = match &args[3] {
                    Value::Float(v) => *v,
                    Value::Int(v) => *v as f64,
                    _ => return Err(MirExecError::Runtime("diffusion must be numeric".into())),
                };
                let reaction = match &args[4] {
                    Value::Float(v) => *v,
                    Value::Int(v) => *v as f64,
                    _ => return Err(MirExecError::Runtime("reaction must be numeric".into())),
                };
                let seed = match &args[5] {
                    Value::Int(v) => *v as u64,
                    _ => return Err(MirExecError::Runtime("seed must be Int".into())),
                };
                let config = cjc_ad::pinn::DiffReactConfig {
                    epochs,
                    lr,
                    diffusion,
                    reaction,
                    n_collocation: n_colloc,
                    seed,
                    ..Default::default()
                };
                return Ok(pinn_result_to_value(
                    "DiffReactResult",
                    &cjc_ad::pinn::pinn_diffreact_train(&config),
                ));
            }
            "pinn_train_allen_cahn" => {
                if args.len() != 5 {
                    return Err(MirExecError::Runtime(
                        "pinn_train_allen_cahn requires 5 args".into(),
                    ));
                }
                let epochs = match &args[0] {
                    Value::Int(v) => *v as usize,
                    _ => return Err(MirExecError::Runtime("epochs must be Int".into())),
                };
                let lr = match &args[1] {
                    Value::Float(v) => *v,
                    Value::Int(v) => *v as f64,
                    _ => return Err(MirExecError::Runtime("lr must be numeric".into())),
                };
                let n_colloc = match &args[2] {
                    Value::Int(v) => *v as usize,
                    _ => return Err(MirExecError::Runtime("n_colloc must be Int".into())),
                };
                let epsilon = match &args[3] {
                    Value::Float(v) => *v,
                    Value::Int(v) => *v as f64,
                    _ => return Err(MirExecError::Runtime("epsilon must be numeric".into())),
                };
                let seed = match &args[4] {
                    Value::Int(v) => *v as u64,
                    _ => return Err(MirExecError::Runtime("seed must be Int".into())),
                };
                let config = cjc_ad::pinn::AllenCahnConfig {
                    epochs,
                    lr,
                    epsilon,
                    n_collocation: n_colloc,
                    seed,
                    ..Default::default()
                };
                return Ok(pinn_result_to_value(
                    "AllenCahnResult",
                    &cjc_ad::pinn::pinn_allen_cahn_train(&config),
                ));
            }
            "pinn_train_kdv" => {
                if args.len() != 4 {
                    return Err(MirExecError::Runtime(
                        "pinn_train_kdv requires 4 args".into(),
                    ));
                }
                let epochs = match &args[0] {
                    Value::Int(v) => *v as usize,
                    _ => return Err(MirExecError::Runtime("epochs must be Int".into())),
                };
                let lr = match &args[1] {
                    Value::Float(v) => *v,
                    Value::Int(v) => *v as f64,
                    _ => return Err(MirExecError::Runtime("lr must be numeric".into())),
                };
                let n_colloc = match &args[2] {
                    Value::Int(v) => *v as usize,
                    _ => return Err(MirExecError::Runtime("n_colloc must be Int".into())),
                };
                let seed = match &args[3] {
                    Value::Int(v) => *v as u64,
                    _ => return Err(MirExecError::Runtime("seed must be Int".into())),
                };
                let config = cjc_ad::pinn::KdvConfig {
                    epochs,
                    lr,
                    n_collocation: n_colloc,
                    seed,
                    ..Default::default()
                };
                return Ok(pinn_result_to_value(
                    "KdvResult",
                    &cjc_ad::pinn::pinn_kdv_train(&config),
                ));
            }
            "pinn_train_schrodinger" => {
                if args.len() != 4 {
                    return Err(MirExecError::Runtime(
                        "pinn_train_schrodinger requires 4 args".into(),
                    ));
                }
                let epochs = match &args[0] {
                    Value::Int(v) => *v as usize,
                    _ => return Err(MirExecError::Runtime("epochs must be Int".into())),
                };
                let lr = match &args[1] {
                    Value::Float(v) => *v,
                    Value::Int(v) => *v as f64,
                    _ => return Err(MirExecError::Runtime("lr must be numeric".into())),
                };
                let n_colloc = match &args[2] {
                    Value::Int(v) => *v as usize,
                    _ => return Err(MirExecError::Runtime("n_colloc must be Int".into())),
                };
                let seed = match &args[3] {
                    Value::Int(v) => *v as u64,
                    _ => return Err(MirExecError::Runtime("seed must be Int".into())),
                };
                let config = cjc_ad::pinn::SchrodingerConfig {
                    epochs,
                    lr,
                    n_collocation: n_colloc,
                    seed,
                    ..Default::default()
                };
                return Ok(pinn_result_to_value(
                    "SchrodingerResult",
                    &cjc_ad::pinn::pinn_schrodinger_train(&config),
                ));
            }
            "pinn_train_navier_stokes" => {
                if args.len() != 5 {
                    return Err(MirExecError::Runtime(
                        "pinn_train_navier_stokes requires 5 args".into(),
                    ));
                }
                let epochs = match &args[0] {
                    Value::Int(v) => *v as usize,
                    _ => return Err(MirExecError::Runtime("epochs must be Int".into())),
                };
                let lr = match &args[1] {
                    Value::Float(v) => *v,
                    Value::Int(v) => *v as f64,
                    _ => return Err(MirExecError::Runtime("lr must be numeric".into())),
                };
                let n_colloc = match &args[2] {
                    Value::Int(v) => *v as usize,
                    _ => return Err(MirExecError::Runtime("n_colloc must be Int".into())),
                };
                let nu = match &args[3] {
                    Value::Float(v) => *v,
                    Value::Int(v) => *v as f64,
                    _ => return Err(MirExecError::Runtime("nu must be numeric".into())),
                };
                let seed = match &args[4] {
                    Value::Int(v) => *v as u64,
                    _ => return Err(MirExecError::Runtime("seed must be Int".into())),
                };
                let config = cjc_ad::pinn::NavierStokesConfig {
                    epochs,
                    lr,
                    nu,
                    n_collocation: n_colloc,
                    seed,
                    ..Default::default()
                };
                return Ok(pinn_result_to_value(
                    "NavierStokesResult",
                    &cjc_ad::pinn::pinn_navier_stokes_train(&config),
                ));
            }
            "pinn_train_burgers_2d" => {
                if args.len() != 5 {
                    return Err(MirExecError::Runtime(
                        "pinn_train_burgers_2d requires 5 args".into(),
                    ));
                }
                let epochs = match &args[0] {
                    Value::Int(v) => *v as usize,
                    _ => return Err(MirExecError::Runtime("epochs must be Int".into())),
                };
                let lr = match &args[1] {
                    Value::Float(v) => *v,
                    Value::Int(v) => *v as f64,
                    _ => return Err(MirExecError::Runtime("lr must be numeric".into())),
                };
                let n_colloc = match &args[2] {
                    Value::Int(v) => *v as usize,
                    _ => return Err(MirExecError::Runtime("n_colloc must be Int".into())),
                };
                let nu = match &args[3] {
                    Value::Float(v) => *v,
                    Value::Int(v) => *v as f64,
                    _ => return Err(MirExecError::Runtime("nu must be numeric".into())),
                };
                let seed = match &args[4] {
                    Value::Int(v) => *v as u64,
                    _ => return Err(MirExecError::Runtime("seed must be Int".into())),
                };
                let config = cjc_ad::pinn::Burgers2DConfig {
                    epochs,
                    lr,
                    nu,
                    n_collocation: n_colloc,
                    seed,
                    ..Default::default()
                };
                return Ok(pinn_result_to_value(
                    "Burgers2DResult",
                    &cjc_ad::pinn::pinn_burgers_2d_train(&config),
                ));
            }
            _ => {}
        }

        // Phase C1: GradGraph constructor (bypasses builtins.rs — cjc-ad dep)
        if name == "GradGraph.new" {
            use std::any::Any;
            use std::cell::RefCell;
            if !args.is_empty() {
                return Err(MirExecError::Runtime(
                    "GradGraph.new takes 0 arguments".into(),
                ));
            }
            let g = cjc_ad::GradGraph::new();
            let erased: Rc<RefCell<dyn Any>> = Rc::new(RefCell::new(g));
            return Ok(Value::GradGraph(erased));
        }

        // CSV / Data Logistics builtins (depend on cjc-data, not in shared module)
        match name {
            "Csv.parse" | "Csv.parse_tsv" => {
                if args.is_empty() || args.len() > 2 {
                    return Err(MirExecError::Runtime(
                        "Csv.parse requires 1 argument: bytes (+ optional max_rows)".to_string(),
                    ));
                }
                let bytes = cjc_runtime::builtins::value_to_bytes(&args[0])
                    .map_err(MirExecError::Runtime)?;
                let max_rows = if args.len() == 2 {
                    Some(
                        cjc_runtime::builtins::value_to_usize(&args[1])
                            .map_err(MirExecError::Runtime)?,
                    )
                } else {
                    None
                };
                let delim = if name == "Csv.parse_tsv" { b'\t' } else { b',' };
                let config = CsvConfig {
                    delimiter: delim,
                    max_rows,
                    ..CsvConfig::default()
                };
                let df = CsvReader::new(config)
                    .parse(&bytes)
                    .map_err(|e| MirExecError::Runtime(format!("Csv.parse error: {}", e)))?;
                return Ok(dataframe_to_value(df));
            }
            "Csv.stream_sum" => {
                if args.is_empty() {
                    return Err(MirExecError::Runtime(
                        "Csv.stream_sum requires 1 argument: bytes".to_string(),
                    ));
                }
                let bytes = cjc_runtime::builtins::value_to_bytes(&args[0])
                    .map_err(MirExecError::Runtime)?;
                let config = CsvConfig::default();
                let (names, sums, count) = StreamingCsvProcessor::new(config)
                    .sum_columns(&bytes)
                    .map_err(|e| {
                    MirExecError::Runtime(format!("Csv.stream_sum error: {}", e))
                })?;
                let mut fields = std::collections::BTreeMap::new();
                for (name, sum) in names.iter().zip(sums.iter()) {
                    fields.insert(name.clone(), Value::Float(*sum));
                }
                fields.insert("__row_count".to_string(), Value::Int(count as i64));
                return Ok(Value::Struct {
                    name: "CsvStats".to_string(),
                    fields,
                });
            }
            "Csv.stream_minmax" => {
                if args.is_empty() {
                    return Err(MirExecError::Runtime(
                        "Csv.stream_minmax requires 1 argument: bytes".to_string(),
                    ));
                }
                let bytes = cjc_runtime::builtins::value_to_bytes(&args[0])
                    .map_err(MirExecError::Runtime)?;
                let config = CsvConfig::default();
                let (names, mins, maxs, count) = StreamingCsvProcessor::new(config)
                    .minmax_columns(&bytes)
                    .map_err(|e| {
                        MirExecError::Runtime(format!("Csv.stream_minmax error: {}", e))
                    })?;
                let mut fields = std::collections::BTreeMap::new();
                for i in 0..names.len() {
                    fields.insert(format!("{}_min", names[i]), Value::Float(mins[i]));
                    fields.insert(format!("{}_max", names[i]), Value::Float(maxs[i]));
                }
                fields.insert("__row_count".to_string(), Value::Int(count as i64));
                return Ok(Value::Struct {
                    name: "CsvMinMax".to_string(),
                    fields,
                });
            }

            // ── Array higher-order functions (need executor to call closures) ──
            "range" => {
                let (start, end, step) = match args.len() {
                    1 => (
                        0i64,
                        match &args[0] {
                            Value::Int(n) => *n,
                            _ => {
                                return Err(MirExecError::Runtime(
                                    "range: argument must be Int".into(),
                                ))
                            }
                        },
                        1i64,
                    ),
                    2 => (
                        match &args[0] {
                            Value::Int(n) => *n,
                            _ => {
                                return Err(MirExecError::Runtime(
                                    "range: start must be Int".into(),
                                ))
                            }
                        },
                        match &args[1] {
                            Value::Int(n) => *n,
                            _ => {
                                return Err(MirExecError::Runtime("range: end must be Int".into()))
                            }
                        },
                        1i64,
                    ),
                    3 => (
                        match &args[0] {
                            Value::Int(n) => *n,
                            _ => {
                                return Err(MirExecError::Runtime(
                                    "range: start must be Int".into(),
                                ))
                            }
                        },
                        match &args[1] {
                            Value::Int(n) => *n,
                            _ => {
                                return Err(MirExecError::Runtime("range: end must be Int".into()))
                            }
                        },
                        match &args[2] {
                            Value::Int(n) => *n,
                            _ => {
                                return Err(MirExecError::Runtime("range: step must be Int".into()))
                            }
                        },
                    ),
                    _ => return Err(MirExecError::Runtime(
                        "range requires 1-3 arguments (end) or (start, end) or (start, end, step)"
                            .into(),
                    )),
                };
                if step == 0 {
                    return Err(MirExecError::Runtime("range: step cannot be 0".into()));
                }
                let mut result = Vec::new();
                let mut i = start;
                if step > 0 {
                    while i < end {
                        result.push(Value::Int(i));
                        i += step;
                    }
                } else {
                    while i > end {
                        result.push(Value::Int(i));
                        i += step;
                    }
                }
                return Ok(Value::Array(Rc::new(result)));
            }
            "array_map" => {
                if args.len() != 2 {
                    return Err(MirExecError::Runtime(
                        "array_map requires 2 arguments (array, fn)".into(),
                    ));
                }
                let arr = match &args[0] {
                    Value::Array(a) => a.as_ref().clone(),
                    _ => {
                        return Err(MirExecError::Runtime(
                            "array_map: first arg must be Array".into(),
                        ))
                    }
                };
                let f = args[1].clone();
                let mut result = Vec::with_capacity(arr.len());
                for item in arr.iter() {
                    let mapped = match &f {
                        Value::Fn(fv) => self.call_function(&fv.name, &[item.clone()])?,
                        Value::Closure { fn_name, env, .. } => {
                            let mut full = env.clone();
                            full.push(item.clone());
                            self.call_function(fn_name, &full)?
                        }
                        _ => {
                            return Err(MirExecError::Runtime(
                                "array_map: second arg must be a function".into(),
                            ))
                        }
                    };
                    result.push(mapped);
                }
                return Ok(Value::Array(Rc::new(result)));
            }
            "array_filter" => {
                if args.len() != 2 {
                    return Err(MirExecError::Runtime(
                        "array_filter requires 2 arguments (array, fn)".into(),
                    ));
                }
                let arr = match &args[0] {
                    Value::Array(a) => a.as_ref().clone(),
                    _ => {
                        return Err(MirExecError::Runtime(
                            "array_filter: first arg must be Array".into(),
                        ))
                    }
                };
                let f = args[1].clone();
                let mut result = Vec::new();
                for item in arr.iter() {
                    let keep = match &f {
                        Value::Fn(fv) => self.call_function(&fv.name, &[item.clone()])?,
                        Value::Closure { fn_name, env, .. } => {
                            let mut full = env.clone();
                            full.push(item.clone());
                            self.call_function(fn_name, &full)?
                        }
                        _ => {
                            return Err(MirExecError::Runtime(
                                "array_filter: second arg must be a function".into(),
                            ))
                        }
                    };
                    if matches!(keep, Value::Bool(true)) {
                        result.push(item.clone());
                    }
                }
                return Ok(Value::Array(Rc::new(result)));
            }
            "array_reduce" => {
                if args.len() != 3 {
                    return Err(MirExecError::Runtime(
                        "array_reduce requires 3 arguments (array, init, fn)".into(),
                    ));
                }
                let arr = match &args[0] {
                    Value::Array(a) => a.as_ref().clone(),
                    _ => {
                        return Err(MirExecError::Runtime(
                            "array_reduce: first arg must be Array".into(),
                        ))
                    }
                };
                let mut acc = args[1].clone();
                let f = args[2].clone();
                for item in arr.iter() {
                    acc = match &f {
                        Value::Fn(fv) => self.call_function(&fv.name, &[acc, item.clone()])?,
                        Value::Closure { fn_name, env, .. } => {
                            let mut full = env.clone();
                            full.push(acc);
                            full.push(item.clone());
                            self.call_function(fn_name, &full)?
                        }
                        _ => {
                            return Err(MirExecError::Runtime(
                                "array_reduce: third arg must be a function".into(),
                            ))
                        }
                    };
                }
                return Ok(acc);
            }
            "array_any" => {
                if args.len() != 2 {
                    return Err(MirExecError::Runtime(
                        "array_any requires 2 arguments (array, fn)".into(),
                    ));
                }
                let arr = match &args[0] {
                    Value::Array(a) => a.as_ref().clone(),
                    _ => {
                        return Err(MirExecError::Runtime(
                            "array_any: first arg must be Array".into(),
                        ))
                    }
                };
                let f = args[1].clone();
                for item in arr.iter() {
                    let result = match &f {
                        Value::Fn(fv) => self.call_function(&fv.name, &[item.clone()])?,
                        Value::Closure { fn_name, env, .. } => {
                            let mut full = env.clone();
                            full.push(item.clone());
                            self.call_function(fn_name, &full)?
                        }
                        _ => {
                            return Err(MirExecError::Runtime(
                                "array_any: second arg must be a function".into(),
                            ))
                        }
                    };
                    if matches!(result, Value::Bool(true)) {
                        return Ok(Value::Bool(true));
                    }
                }
                return Ok(Value::Bool(false));
            }
            "array_all" => {
                if args.len() != 2 {
                    return Err(MirExecError::Runtime(
                        "array_all requires 2 arguments (array, fn)".into(),
                    ));
                }
                let arr = match &args[0] {
                    Value::Array(a) => a.as_ref().clone(),
                    _ => {
                        return Err(MirExecError::Runtime(
                            "array_all: first arg must be Array".into(),
                        ))
                    }
                };
                let f = args[1].clone();
                for item in arr.iter() {
                    let result = match &f {
                        Value::Fn(fv) => self.call_function(&fv.name, &[item.clone()])?,
                        Value::Closure { fn_name, env, .. } => {
                            let mut full = env.clone();
                            full.push(item.clone());
                            self.call_function(fn_name, &full)?
                        }
                        _ => {
                            return Err(MirExecError::Runtime(
                                "array_all: second arg must be a function".into(),
                            ))
                        }
                    };
                    if matches!(result, Value::Bool(false)) {
                        return Ok(Value::Bool(false));
                    }
                }
                return Ok(Value::Bool(true));
            }
            "array_find" => {
                if args.len() != 2 {
                    return Err(MirExecError::Runtime(
                        "array_find requires 2 arguments (array, fn)".into(),
                    ));
                }
                let arr = match &args[0] {
                    Value::Array(a) => a.as_ref().clone(),
                    _ => {
                        return Err(MirExecError::Runtime(
                            "array_find: first arg must be Array".into(),
                        ))
                    }
                };
                let f = args[1].clone();
                for item in arr.iter() {
                    let result = match &f {
                        Value::Fn(fv) => self.call_function(&fv.name, &[item.clone()])?,
                        Value::Closure { fn_name, env, .. } => {
                            let mut full = env.clone();
                            full.push(item.clone());
                            self.call_function(fn_name, &full)?
                        }
                        _ => {
                            return Err(MirExecError::Runtime(
                                "array_find: second arg must be a function".into(),
                            ))
                        }
                    };
                    if matches!(result, Value::Bool(true)) {
                        return Ok(item.clone());
                    }
                }
                return Ok(Value::Na);
            }
            "array_enumerate" => {
                if args.len() != 1 {
                    return Err(MirExecError::Runtime(
                        "array_enumerate requires 1 argument (array)".into(),
                    ));
                }
                let arr = match &args[0] {
                    Value::Array(a) => a.as_ref().clone(),
                    _ => {
                        return Err(MirExecError::Runtime(
                            "array_enumerate: arg must be Array".into(),
                        ))
                    }
                };
                let result: Vec<Value> = arr
                    .iter()
                    .enumerate()
                    .map(|(i, v)| Value::Tuple(Rc::new(vec![Value::Int(i as i64), v.clone()])))
                    .collect();
                return Ok(Value::Array(Rc::new(result)));
            }
            "array_zip" => {
                if args.len() != 2 {
                    return Err(MirExecError::Runtime(
                        "array_zip requires 2 arguments (array_a, array_b)".into(),
                    ));
                }
                let a = match &args[0] {
                    Value::Array(a) => a.as_ref().clone(),
                    _ => {
                        return Err(MirExecError::Runtime(
                            "array_zip: first arg must be Array".into(),
                        ))
                    }
                };
                let b = match &args[1] {
                    Value::Array(b) => b.as_ref().clone(),
                    _ => {
                        return Err(MirExecError::Runtime(
                            "array_zip: second arg must be Array".into(),
                        ))
                    }
                };
                let len = a.len().min(b.len());
                let result: Vec<Value> = (0..len)
                    .map(|i| Value::Tuple(Rc::new(vec![a[i].clone(), b[i].clone()])))
                    .collect();
                return Ok(Value::Array(Rc::new(result)));
            }
            "array_sort_by" => {
                if args.len() != 2 {
                    return Err(MirExecError::Runtime(
                        "array_sort_by requires 2 arguments (array, key_fn)".into(),
                    ));
                }
                let arr = match &args[0] {
                    Value::Array(a) => a.as_ref().clone(),
                    _ => {
                        return Err(MirExecError::Runtime(
                            "array_sort_by: first arg must be Array".into(),
                        ))
                    }
                };
                let f = args[1].clone();
                let mut keyed: Vec<(Value, Value)> = Vec::with_capacity(arr.len());
                for item in arr.iter() {
                    let key = match &f {
                        Value::Fn(fv) => self.call_function(&fv.name, &[item.clone()])?,
                        Value::Closure { fn_name, env, .. } => {
                            let mut full = env.clone();
                            full.push(item.clone());
                            self.call_function(fn_name, &full)?
                        }
                        _ => {
                            return Err(MirExecError::Runtime(
                                "array_sort_by: second arg must be a function".into(),
                            ))
                        }
                    };
                    keyed.push((key, item.clone()));
                }
                keyed.sort_by(|(a, _), (b, _)| match (a, b) {
                    (Value::Int(x), Value::Int(y)) => x.cmp(y),
                    (Value::Float(x), Value::Float(y)) => cjc_runtime::stats::order(x, y),
                    (Value::String(x), Value::String(y)) => x.cmp(y),
                    _ => std::cmp::Ordering::Equal,
                });
                let result: Vec<Value> = keyed.into_iter().map(|(_, v)| v).collect();
                return Ok(Value::Array(Rc::new(result)));
            }
            "array_unique" => {
                if args.len() != 1 {
                    return Err(MirExecError::Runtime(
                        "array_unique requires 1 argument (array)".into(),
                    ));
                }
                let arr = match &args[0] {
                    Value::Array(a) => a.as_ref().clone(),
                    _ => {
                        return Err(MirExecError::Runtime(
                            "array_unique: arg must be Array".into(),
                        ))
                    }
                };
                let mut seen = std::collections::BTreeSet::new();
                let mut result = Vec::new();
                for item in arr.iter() {
                    let key = format!("{}", item);
                    if seen.insert(key) {
                        result.push(item.clone());
                    }
                }
                return Ok(Value::Array(Rc::new(result)));
            }

            _ => {}
        }

        // Try tidy builtins (string functions, tidy aggregators)
        match cjc_data::tidy_dispatch::dispatch_tidy_builtin(name, &args) {
            Ok(Some(value)) => return Ok(value),
            Err(msg) => return Err(MirExecError::Runtime(msg)),
            Ok(None) => {} // not a tidy builtin, fall through
        }

        // Vizor builtins (import-gated): vizor_plot(), vizor_plot_xy().
        if self.libraries_enabled.contains("vizor") {
            match vizor_dispatch::dispatch_vizor_builtin(name, &args) {
                Ok(Some(value)) => return Ok(value),
                Err(msg) => return Err(MirExecError::Runtime(msg)),
                Ok(None) => {} // not a vizor builtin, fall through
            }
        }

        // Try user-defined function.
        if self.functions.contains_key(name) {
            self.call_function(name, &args)
        } else {
            Err(MirExecError::Runtime(format!(
                "undefined function `{name}`"
            )))
        }
    }

    fn dispatch_method(
        &mut self,
        receiver: Value,
        method: &str,
        args: Vec<Value>,
    ) -> MirExecResult {
        // Option B (Phase A1): method-form tensor FP work (`t.sum()`,
        // `t.matmul(u)`, ...) — same accounting as the free-call path.
        if self.trace_enabled {
            let w = method_tensor_fp_work(&receiver, method, &args);
            if w > 0 {
                self.trace_fp_ops = self.trace_fp_ops.saturating_add(w);
            }
            // Phase F: method results that materialize Rc buffers.
            let a = method_alloc_bytes(&receiver, method, &args);
            if a > 0 {
                self.trace_alloc_bytes = self.trace_alloc_bytes.saturating_add(a);
            }
        }
        match (&receiver, method) {
            (Value::Tensor(t), "sum") => Ok(Value::Float(t.sum())),
            (Value::Tensor(t), "mean") => Ok(Value::Float(t.mean())),
            (Value::Tensor(t), "binned_sum") => Ok(Value::Float(t.binned_sum())),
            // Mathematics Hardening Phase: tensor reductions
            (Value::Tensor(t), "max") => {
                let data = t.to_vec();
                if data.is_empty() {
                    return Err(MirExecError::Runtime("max on empty tensor".to_string()));
                }
                Ok(Value::Float(
                    data.iter().cloned().fold(f64::NEG_INFINITY, cjc_runtime::extremum::max),
                ))
            }
            (Value::Tensor(t), "min") => {
                let data = t.to_vec();
                if data.is_empty() {
                    return Err(MirExecError::Runtime("min on empty tensor".to_string()));
                }
                Ok(Value::Float(
                    data.iter().cloned().fold(f64::INFINITY, cjc_runtime::extremum::min),
                ))
            }
            (Value::Tensor(t), "var") => {
                let data = t.to_vec();
                if data.is_empty() {
                    return Err(MirExecError::Runtime("var on empty tensor".to_string()));
                }
                Ok(Value::Float(cjc_runtime::spread::variance(&data, cjc_runtime::spread::plain)))
            }
            (Value::Tensor(t), "std") => {
                let data = t.to_vec();
                if data.is_empty() {
                    return Err(MirExecError::Runtime("std on empty tensor".to_string()));
                }
                Ok(Value::Float(cjc_runtime::spread::std(&data, cjc_runtime::spread::plain)))
            }
            (Value::Tensor(t), "abs") => Ok(Value::Tensor(t.map(|x| x.abs()))),
            (Value::Tensor(t), "mean_axis") => {
                if args.is_empty() {
                    return Err(MirExecError::Runtime(
                        "mean_axis requires an axis argument".to_string(),
                    ));
                }
                let axis = match &args[0] {
                    Value::Int(i) => *i as usize,
                    _ => {
                        return Err(MirExecError::Runtime(
                            "mean_axis: axis must be an integer".to_string(),
                        ))
                    }
                };
                if t.ndim() != 2 {
                    return Err(MirExecError::Runtime(
                        "mean_axis currently requires a 2D tensor".to_string(),
                    ));
                }
                let sum_t = t
                    .sum_axis(axis)
                    .map_err(|e| MirExecError::Runtime(format!("{e}")))?;
                let divisor = t.shape()[axis] as f64;
                Ok(Value::Tensor(sum_t.map(|x| x / divisor)))
            }
            (Value::Tensor(t), "max_axis") => {
                if args.is_empty() {
                    return Err(MirExecError::Runtime(
                        "max_axis requires an axis argument".to_string(),
                    ));
                }
                let axis = match &args[0] {
                    Value::Int(i) => *i as usize,
                    _ => {
                        return Err(MirExecError::Runtime(
                            "max_axis: axis must be an integer".to_string(),
                        ))
                    }
                };
                if t.ndim() != 2 {
                    return Err(MirExecError::Runtime(
                        "max_axis currently requires a 2D tensor".to_string(),
                    ));
                }
                let rows = t.shape()[0];
                let cols = t.shape()[1];
                let data_vec = t.to_vec();
                if axis == 0 {
                    let mut data = vec![f64::NEG_INFINITY; cols];
                    for r in 0..rows {
                        for c in 0..cols {
                            data[c] = cjc_runtime::extremum::max(data[c], data_vec[r * cols + c]);
                        }
                    }
                    Ok(Value::Tensor(
                        Tensor::from_vec(data, &[1, cols])
                            .map_err(|e| MirExecError::Runtime(format!("{e}")))?,
                    ))
                } else {
                    let mut data = vec![f64::NEG_INFINITY; rows];
                    for r in 0..rows {
                        for c in 0..cols {
                            data[r] = cjc_runtime::extremum::max(data[r], data_vec[r * cols + c]);
                        }
                    }
                    Ok(Value::Tensor(
                        Tensor::from_vec(data, &[rows, 1])
                            .map_err(|e| MirExecError::Runtime(format!("{e}")))?,
                    ))
                }
            }
            (Value::Tensor(t), "min_axis") => {
                if args.is_empty() {
                    return Err(MirExecError::Runtime(
                        "min_axis requires an axis argument".to_string(),
                    ));
                }
                let axis = match &args[0] {
                    Value::Int(i) => *i as usize,
                    _ => {
                        return Err(MirExecError::Runtime(
                            "min_axis: axis must be an integer".to_string(),
                        ))
                    }
                };
                if t.ndim() != 2 {
                    return Err(MirExecError::Runtime(
                        "min_axis currently requires a 2D tensor".to_string(),
                    ));
                }
                let rows = t.shape()[0];
                let cols = t.shape()[1];
                let data_vec = t.to_vec();
                if axis == 0 {
                    let mut data = vec![f64::INFINITY; cols];
                    for r in 0..rows {
                        for c in 0..cols {
                            data[c] = cjc_runtime::extremum::min(data[c], data_vec[r * cols + c]);
                        }
                    }
                    Ok(Value::Tensor(
                        Tensor::from_vec(data, &[1, cols])
                            .map_err(|e| MirExecError::Runtime(format!("{e}")))?,
                    ))
                } else {
                    let mut data = vec![f64::INFINITY; rows];
                    for r in 0..rows {
                        for c in 0..cols {
                            data[r] = cjc_runtime::extremum::min(data[r], data_vec[r * cols + c]);
                        }
                    }
                    Ok(Value::Tensor(
                        Tensor::from_vec(data, &[rows, 1])
                            .map_err(|e| MirExecError::Runtime(format!("{e}")))?,
                    ))
                }
            }

            // Complex methods
            (Value::Complex(z), "re") => Ok(Value::Float(z.re)),
            (Value::Complex(z), "im") => Ok(Value::Float(z.im)),
            (Value::Complex(z), "abs") => Ok(Value::Float(z.abs())),
            (Value::Complex(z), "conj") => Ok(Value::Complex(z.conj())),
            (Value::Complex(z), "norm_sq") => Ok(Value::Float(z.norm_sq())),
            (Value::Complex(z), "add") => {
                if let Some(Value::Complex(w)) = args.first() {
                    Ok(Value::Complex(z.add(*w)))
                } else {
                    Err(MirExecError::Runtime(
                        "Complex.add requires a Complex argument".to_string(),
                    ))
                }
            }
            (Value::Complex(z), "mul") => {
                if let Some(Value::Complex(w)) = args.first() {
                    Ok(Value::Complex(z.mul_fixed(*w)))
                } else {
                    Err(MirExecError::Runtime(
                        "Complex.mul requires a Complex argument".to_string(),
                    ))
                }
            }
            (Value::Complex(z), "sub") => {
                if let Some(Value::Complex(w)) = args.first() {
                    Ok(Value::Complex(z.sub(*w)))
                } else {
                    Err(MirExecError::Runtime(
                        "Complex.sub requires a Complex argument".to_string(),
                    ))
                }
            }
            (Value::Complex(z), "div") => {
                if let Some(Value::Complex(w)) = args.first() {
                    Ok(Value::Complex(z.div_fixed(*w)))
                } else {
                    Err(MirExecError::Runtime(
                        "Complex.div requires a Complex argument".to_string(),
                    ))
                }
            }
            (Value::Complex(z), "neg") => Ok(Value::Complex(z.neg())),
            (Value::Complex(z), "scale") => {
                if let Some(Value::Float(s)) = args.first() {
                    Ok(Value::Complex(z.scale(*s)))
                } else if let Some(Value::Int(s)) = args.first() {
                    Ok(Value::Complex(z.scale(*s as f64)))
                } else {
                    Err(MirExecError::Runtime(
                        "Complex.scale requires a numeric argument".to_string(),
                    ))
                }
            }
            (Value::Complex(z), "is_nan") => Ok(Value::Bool(z.is_nan())),
            (Value::Complex(z), "is_finite") => Ok(Value::Bool(z.is_finite())),

            // F16 methods
            (Value::F16(v), "to_f64") => Ok(Value::Float(v.to_f64())),
            (Value::F16(v), "to_f32") => Ok(Value::Float(v.to_f32() as f64)),

            (Value::Tensor(t), "shape") => {
                let shape_vals: Vec<Value> =
                    t.shape().iter().map(|&d| Value::Int(d as i64)).collect();
                Ok(Value::Array(Rc::new(shape_vals)))
            }
            (Value::Tensor(t), "len") => Ok(Value::Int(t.len() as i64)),
            (Value::Tensor(t), "to_vec") => {
                let data: Vec<Value> = t.to_vec().iter().map(|&v| Value::Float(v)).collect();
                Ok(Value::Array(Rc::new(data)))
            }
            (Value::Tensor(t), "matmul") => {
                if args.len() != 1 {
                    return Err(MirExecError::Runtime(
                        "matmul requires 1 Tensor argument".to_string(),
                    ));
                }
                let other = self.value_to_tensor(&args[0])?;
                Ok(Value::Tensor(t.matmul(&other)?))
            }
            (Value::Tensor(t), "add") => {
                if args.len() != 1 {
                    return Err(MirExecError::Runtime(
                        "add requires 1 Tensor argument".to_string(),
                    ));
                }
                let other = self.value_to_tensor(&args[0])?;
                Ok(Value::Tensor(t.add(&other)?))
            }
            (Value::Tensor(t), "sub") => {
                if args.len() != 1 {
                    return Err(MirExecError::Runtime(
                        "sub requires 1 Tensor argument".to_string(),
                    ));
                }
                let other = self.value_to_tensor(&args[0])?;
                Ok(Value::Tensor(t.sub(&other)?))
            }
            (Value::Tensor(t), "reshape") => {
                if args.len() != 1 {
                    return Err(MirExecError::Runtime(
                        "reshape requires 1 shape argument".to_string(),
                    ));
                }
                let shape = self.value_to_shape(&args[0])?;
                Ok(Value::Tensor(t.reshape(&shape)?))
            }
            (Value::Tensor(t), "transpose") => {
                if t.ndim() != 2 {
                    return Err(MirExecError::Runtime(
                        "transpose requires a 2-D tensor".to_string(),
                    ));
                }
                Ok(Value::Tensor(t.transpose()))
            }
            (Value::Tensor(t), "get") => {
                if args.len() != 1 {
                    return Err(MirExecError::Runtime(
                        "get requires 1 index argument".to_string(),
                    ));
                }
                let indices = self.value_to_usize_vec(&args[0])?;
                Ok(Value::Float(t.get(&indices)?))
            }
            (Value::Tensor(t), "neg") => {
                Ok(Value::Tensor(t.neg()))
            }
            (Value::Tensor(t), "scalar_mul") => {
                if args.len() != 1 {
                    return Err(MirExecError::Runtime(
                        "scalar_mul requires 1 Float argument".to_string(),
                    ));
                }
                match &args[0] {
                    Value::Float(s) => Ok(Value::Tensor(t.scalar_mul(*s))),
                    Value::Int(s) => Ok(Value::Tensor(t.scalar_mul(*s as f64))),
                    _ => Err(MirExecError::Runtime(format!(
                        "scalar_mul requires a number, got {}", args[0].type_name()
                    ))),
                }
            }
            (Value::Tensor(t), "mul") => {
                if args.len() != 1 {
                    return Err(MirExecError::Runtime(
                        "mul requires 1 Tensor argument".to_string(),
                    ));
                }
                let other = self.value_to_tensor(&args[0])?;
                Ok(Value::Tensor(t.mul_elem(&other)?))
            }
            (Value::Tensor(t), "sum_axis") => {
                if args.len() != 1 {
                    return Err(MirExecError::Runtime(
                        "sum_axis requires 1 Int argument (axis)".to_string(),
                    ));
                }
                let axis = self.value_to_usize(&args[0])?;
                Ok(Value::Tensor(t.sum_axis(axis)?))
            }
            (Value::Tensor(t), "set") => {
                let (indices, val) = self.tensor_set_args(&args)?;
                let mut t_mut = t.clone();
                t_mut.set(&indices, val)?;
                Ok(Value::Tensor(t_mut))
            }

            // -- Transformer kernel methods --
            (Value::Tensor(t), "softmax") => Ok(Value::Tensor(t.softmax()?)),
            (Value::Tensor(t), "layer_norm") => {
                if args.len() < 2 || args.len() > 3 {
                    return Err(MirExecError::Runtime(
                        "layer_norm requires 2-3 arguments: gamma, beta, [eps]".to_string(),
                    ));
                }
                let gamma = self.value_to_tensor(&args[0])?;
                let beta = self.value_to_tensor(&args[1])?;
                let eps = if args.len() == 3 {
                    match &args[2] {
                        Value::Float(f) => *f,
                        Value::Int(i) => *i as f64,
                        _ => {
                            return Err(MirExecError::Runtime(
                                "layer_norm eps must be a number".to_string(),
                            ))
                        }
                    }
                } else {
                    1e-5
                };
                Ok(Value::Tensor(t.layer_norm(&gamma, &beta, eps)?))
            }
            (Value::Tensor(t), "relu") => Ok(Value::Tensor(t.relu())),
            (Value::Tensor(t), "gelu") => Ok(Value::Tensor(t.gelu())),
            (Value::Tensor(t), "conv1d") => {
                if args.len() < 2 || args.len() > 2 {
                    return Err(MirExecError::Runtime(
                        "conv1d requires 2 arguments: filters, bias".to_string(),
                    ));
                }
                let filters = self.value_to_tensor(&args[0])?;
                let bias = self.value_to_tensor(&args[1])?;
                Ok(Value::Tensor(t.conv1d(&filters, &bias)?))
            }
            // Phase 7: 2D Spatial Vision
            (Value::Tensor(t), "conv2d") => {
                if args.len() < 2 || args.len() > 3 {
                    return Err(MirExecError::Runtime(
                        "conv2d requires 2-3 arguments: filters, bias[, stride]".to_string(),
                    ));
                }
                let filters = self.value_to_tensor(&args[0])?;
                let bias = self.value_to_tensor(&args[1])?;
                let stride = if args.len() == 3 {
                    self.value_to_usize(&args[2])?
                } else {
                    1
                };
                Ok(Value::Tensor(t.conv2d(&filters, &bias, stride)?))
            }
            (Value::Tensor(t), "maxpool2d") => {
                if args.len() != 2 {
                    return Err(MirExecError::Runtime(
                        "maxpool2d requires 2 arguments: pool_h, pool_w".to_string(),
                    ));
                }
                let ph = self.value_to_usize(&args[0])?;
                let pw = self.value_to_usize(&args[1])?;
                Ok(Value::Tensor(t.maxpool2d(ph, pw)?))
            }
            (Value::Tensor(t), "avgpool2d") => {
                if args.len() != 4 {
                    return Err(MirExecError::Runtime(
                        "avgpool2d requires 4 args: kernel_h, kernel_w, stride_h, stride_w".into(),
                    ));
                }
                let kh = match &args[0] {
                    Value::Int(i) => *i as usize,
                    _ => {
                        return Err(MirExecError::Runtime(
                            "avgpool2d: kernel_h must be int".into(),
                        ))
                    }
                };
                let kw = match &args[1] {
                    Value::Int(i) => *i as usize,
                    _ => {
                        return Err(MirExecError::Runtime(
                            "avgpool2d: kernel_w must be int".into(),
                        ))
                    }
                };
                let sh = match &args[2] {
                    Value::Int(i) => *i as usize,
                    _ => {
                        return Err(MirExecError::Runtime(
                            "avgpool2d: stride_h must be int".into(),
                        ))
                    }
                };
                let sw = match &args[3] {
                    Value::Int(i) => *i as usize,
                    _ => {
                        return Err(MirExecError::Runtime(
                            "avgpool2d: stride_w must be int".into(),
                        ))
                    }
                };
                Ok(Value::Tensor(
                    t.avgpool2d(kh, kw, sh, sw)
                        .map_err(|e| MirExecError::Runtime(e.to_string()))?,
                ))
            }
            (Value::Tensor(t), "bmm") => {
                if args.len() != 1 {
                    return Err(MirExecError::Runtime(
                        "bmm requires 1 Tensor argument".to_string(),
                    ));
                }
                let other = self.value_to_tensor(&args[0])?;
                Ok(Value::Tensor(t.bmm(&other)?))
            }
            (Value::Tensor(t), "linear") => {
                if args.len() != 2 {
                    return Err(MirExecError::Runtime(
                        "linear requires 2 arguments: weight, bias".to_string(),
                    ));
                }
                let weight = self.value_to_tensor(&args[0])?;
                let bias = self.value_to_tensor(&args[1])?;
                Ok(Value::Tensor(t.linear(&weight, &bias)?))
            }
            (Value::Tensor(t), "transpose_last_two") => Ok(Value::Tensor(t.transpose_last_two()?)),

            // -- Phase 3: Zero-Copy / Multi-Head methods --
            (Value::Tensor(t), "split_heads") => {
                if args.len() != 1 {
                    return Err(MirExecError::Runtime(
                        "split_heads requires 1 argument: num_heads".to_string(),
                    ));
                }
                let num_heads = self.value_to_usize(&args[0])?;
                Ok(Value::Tensor(t.split_heads(num_heads)?))
            }
            (Value::Tensor(t), "merge_heads") => Ok(Value::Tensor(t.merge_heads()?)),
            (Value::Tensor(t), "view_reshape") => {
                if args.len() != 1 {
                    return Err(MirExecError::Runtime(
                        "view_reshape requires 1 argument: new_shape".to_string(),
                    ));
                }
                let new_shape = self.value_to_shape(&args[0])?;
                Ok(Value::Tensor(t.view_reshape(&new_shape)?))
            }
            (Value::Tensor(_t), "from_bytes") => {
                return Err(MirExecError::Runtime(
                    "use Tensor.from_bytes(bytes, shape, [dtype]) as a constructor".to_string(),
                ));
            }

            // -- KV-Cache Scratchpad methods --
            (Value::Scratchpad(s), "len") => Ok(Value::Int(s.borrow().len() as i64)),
            (Value::Scratchpad(s), "capacity") => Ok(Value::Int(s.borrow().capacity() as i64)),
            (Value::Scratchpad(s), "dim") => Ok(Value::Int(s.borrow().dim() as i64)),
            (Value::Scratchpad(s), "is_empty") => Ok(Value::Bool(s.borrow().is_empty())),
            (Value::Scratchpad(s), "append") => {
                if args.len() != 1 {
                    return Err(MirExecError::Runtime(
                        "Scratchpad.append requires 1 argument: a Tensor or Array".to_string(),
                    ));
                }
                match &args[0] {
                    Value::Tensor(t) => {
                        if t.ndim() == 1 {
                            s.borrow_mut()
                                .append(&t.to_vec())
                                .map_err(|e| MirExecError::Runtime(format!("{e}")))?;
                        } else {
                            s.borrow_mut()
                                .append_tensor(t)
                                .map_err(|e| MirExecError::Runtime(format!("{e}")))?;
                        }
                    }
                    Value::Array(arr) => {
                        let data: Vec<f64> = arr
                            .iter()
                            .map(|v| match v {
                                Value::Float(f) => Ok(*f),
                                Value::Int(i) => Ok(*i as f64),
                                _ => Err(MirExecError::Runtime(
                                    "append: array must contain numbers".into(),
                                )),
                            })
                            .collect::<Result<Vec<_>, _>>()?;
                        s.borrow_mut()
                            .append(&data)
                            .map_err(|e| MirExecError::Runtime(format!("{e}")))?;
                    }
                    _ => {
                        return Err(MirExecError::Runtime(
                            "Scratchpad.append requires a Tensor or Array".to_string(),
                        ))
                    }
                }
                Ok(Value::Void)
            }
            (Value::Scratchpad(s), "as_tensor") => Ok(Value::Tensor(s.borrow().as_tensor())),
            (Value::Scratchpad(s), "clear") => {
                s.borrow_mut().clear();
                Ok(Value::Void)
            }

            // PagedKvCache methods (Phase 4: block-paged KV-cache, zero-alloc)
            (Value::PagedKvCache(c), "len") => Ok(Value::Int(c.borrow().len() as i64)),
            (Value::PagedKvCache(c), "is_empty") => Ok(Value::Bool(c.borrow().is_empty())),
            (Value::PagedKvCache(c), "max_tokens") => {
                Ok(Value::Int(c.borrow().max_tokens() as i64))
            }
            (Value::PagedKvCache(c), "dim") => Ok(Value::Int(c.borrow().dim() as i64)),
            (Value::PagedKvCache(c), "num_blocks") => {
                Ok(Value::Int(c.borrow().num_blocks() as i64))
            }
            (Value::PagedKvCache(c), "blocks_in_use") => {
                Ok(Value::Int(c.borrow().blocks_in_use() as i64))
            }
            (Value::PagedKvCache(c), "append") => {
                if args.len() != 1 {
                    return Err(MirExecError::Runtime(
                        "PagedKvCache.append requires 1 argument".to_string(),
                    ));
                }
                match &args[0] {
                    Value::Tensor(t) => {
                        c.borrow_mut()
                            .append_tensor(t)
                            .map_err(|e| MirExecError::Runtime(format!("{e}")))?;
                    }
                    Value::Array(arr) => {
                        let data: Vec<f64> = arr
                            .iter()
                            .map(|v| match v {
                                Value::Float(f) => Ok(*f),
                                Value::Int(i) => Ok(*i as f64),
                                _ => Err(MirExecError::Runtime(
                                    "append: array must contain numbers".into(),
                                )),
                            })
                            .collect::<Result<Vec<_>, _>>()?;
                        c.borrow_mut()
                            .append(&data)
                            .map_err(|e| MirExecError::Runtime(format!("{e}")))?;
                    }
                    _ => {
                        return Err(MirExecError::Runtime(
                            "PagedKvCache.append requires a Tensor or Array".to_string(),
                        ))
                    }
                }
                Ok(Value::Void)
            }
            (Value::PagedKvCache(c), "as_tensor") => Ok(Value::Tensor(c.borrow().as_tensor())),
            (Value::PagedKvCache(c), "clear") => {
                c.borrow_mut().clear();
                Ok(Value::Void)
            }
            (Value::PagedKvCache(c), "get_token") => {
                if args.len() != 1 {
                    return Err(MirExecError::Runtime(
                        "PagedKvCache.get_token requires 1 argument: index".to_string(),
                    ));
                }
                let idx = self.value_to_usize(&args[0])?;
                let token = c
                    .borrow()
                    .get_token(idx)
                    .map_err(|e| MirExecError::Runtime(format!("{e}")))?;
                let dim = c.borrow().dim();
                Ok(Value::Tensor(
                    Tensor::from_vec(token, &[dim])
                        .map_err(|e| MirExecError::Runtime(format!("{e}")))?,
                ))
            }

            // AlignedByteSlice methods (Phase 4: alignment-aware bytes)
            (Value::AlignedBytes(a), "as_tensor") => {
                if args.is_empty() || args.len() > 2 {
                    return Err(MirExecError::Runtime(
                        "AlignedByteSlice.as_tensor requires 1-2 arguments: shape, [dtype]"
                            .to_string(),
                    ));
                }
                let shape = self.value_to_shape(&args[0])?;
                let dtype_str = if args.len() == 2 {
                    match &args[1] {
                        Value::String(s) => (**s).clone(),
                        _ => return Err(MirExecError::Runtime("dtype must be a string".into())),
                    }
                } else {
                    "f64".to_string()
                };
                Ok(Value::Tensor(
                    a.as_tensor(&shape, &dtype_str)
                        .map_err(|e| MirExecError::Runtime(format!("{e}")))?,
                ))
            }
            (Value::AlignedBytes(a), "was_realigned") => Ok(Value::Bool(a.was_realigned())),
            (Value::AlignedBytes(a), "len") => Ok(Value::Int(a.len() as i64)),
            (Value::AlignedBytes(a), "is_empty") => Ok(Value::Bool(a.is_empty())),

            (Value::Array(arr), "len") => Ok(Value::Int(arr.len() as i64)),
            (Value::String(s), "len") => Ok(Value::Int(s.len() as i64)),
            (Value::String(s), "as_bytes") => Ok(Value::ByteSlice(Rc::new(s.as_bytes().to_vec()))),

            // ByteSlice methods (NoGC-safe)
            (Value::ByteSlice(b), "len") => Ok(Value::Int(b.len() as i64)),
            (Value::ByteSlice(b), "is_empty") => Ok(Value::Bool(b.is_empty())),
            (Value::ByteSlice(b), "get") => {
                if args.len() != 1 {
                    return Err(MirExecError::Runtime(
                        "get requires 1 index argument".into(),
                    ));
                }
                let idx = self.value_to_usize(&args[0])?;
                if idx >= b.len() {
                    return Err(MirExecError::Coded(
                        cjc_diag::ErrorCode::E8001,
                        format!(
                            "index {} out of bounds for ByteSlice of length {}",
                            idx,
                            b.len()
                        ),
                    ));
                }
                Ok(Value::U8(b[idx]))
            }
            (Value::ByteSlice(b), "slice") => {
                if args.len() != 2 {
                    return Err(MirExecError::Runtime(
                        "slice requires 2 arguments: start, end".into(),
                    ));
                }
                let start = self.value_to_usize(&args[0])?;
                let end = self.value_to_usize(&args[1])?;
                if start > end || end > b.len() {
                    return Err(MirExecError::Runtime(format!(
                        "slice bounds [{}, {}) out of range for ByteSlice of length {}",
                        start,
                        end,
                        b.len()
                    )));
                }
                Ok(Value::ByteSlice(Rc::new(b[start..end].to_vec())))
            }
            (Value::ByteSlice(b), "find_byte") => {
                if args.len() != 1 {
                    return Err(MirExecError::Runtime(
                        "find_byte requires 1 u8 argument".into(),
                    ));
                }
                let needle = match &args[0] {
                    Value::U8(v) => *v,
                    Value::Int(v) => *v as u8,
                    _ => {
                        return Err(MirExecError::Runtime(
                            "find_byte requires a byte argument".into(),
                        ))
                    }
                };
                match b.iter().position(|&x| x == needle) {
                    Some(pos) => Ok(Value::Int(pos as i64)),
                    None => Ok(Value::Int(-1)),
                }
            }
            (Value::ByteSlice(b), "split_byte") => {
                if args.len() != 1 {
                    return Err(MirExecError::Runtime(
                        "split_byte requires 1 u8 argument".into(),
                    ));
                }
                let delim = match &args[0] {
                    Value::U8(v) => *v,
                    Value::Int(v) => *v as u8,
                    _ => {
                        return Err(MirExecError::Runtime(
                            "split_byte requires a byte argument".into(),
                        ))
                    }
                };
                let parts: Vec<Value> = b
                    .split(|&x| x == delim)
                    .map(|part| Value::ByteSlice(Rc::new(part.to_vec())))
                    .collect();
                Ok(Value::Array(Rc::new(parts)))
            }
            (Value::ByteSlice(b), "trim_ascii") => {
                let trimmed: &[u8] = b.as_slice();
                let start = trimmed
                    .iter()
                    .position(|c| !c.is_ascii_whitespace())
                    .unwrap_or(trimmed.len());
                let end = trimmed
                    .iter()
                    .rposition(|c| !c.is_ascii_whitespace())
                    .map(|p| p + 1)
                    .unwrap_or(start);
                Ok(Value::ByteSlice(Rc::new(trimmed[start..end].to_vec())))
            }
            (Value::ByteSlice(b), "strip_prefix") => {
                if args.len() != 1 {
                    return Err(MirExecError::Runtime(
                        "strip_prefix requires 1 ByteSlice argument".into(),
                    ));
                }
                let prefix = match &args[0] {
                    Value::ByteSlice(p) => p.clone(),
                    _ => {
                        return Err(MirExecError::Runtime(
                            "strip_prefix requires a ByteSlice argument".into(),
                        ))
                    }
                };
                if b.starts_with(&prefix) {
                    Ok(Value::Enum {
                        enum_name: "Result".into(),
                        variant: "Ok".into(),
                        fields: vec![Value::ByteSlice(Rc::new(b[prefix.len()..].to_vec()))],
                    })
                } else {
                    Ok(Value::Enum {
                        enum_name: "Result".into(),
                        variant: "Err".into(),
                        fields: vec![Value::String(Rc::new("prefix not found".into()))],
                    })
                }
            }
            (Value::ByteSlice(b), "strip_suffix") => {
                if args.len() != 1 {
                    return Err(MirExecError::Runtime(
                        "strip_suffix requires 1 ByteSlice argument".into(),
                    ));
                }
                let suffix = match &args[0] {
                    Value::ByteSlice(s) => s.clone(),
                    _ => {
                        return Err(MirExecError::Runtime(
                            "strip_suffix requires a ByteSlice argument".into(),
                        ))
                    }
                };
                if b.ends_with(&suffix) {
                    Ok(Value::Enum {
                        enum_name: "Result".into(),
                        variant: "Ok".into(),
                        fields: vec![Value::ByteSlice(Rc::new(
                            b[..b.len() - suffix.len()].to_vec(),
                        ))],
                    })
                } else {
                    Ok(Value::Enum {
                        enum_name: "Result".into(),
                        variant: "Err".into(),
                        fields: vec![Value::String(Rc::new("suffix not found".into()))],
                    })
                }
            }
            (Value::ByteSlice(b), "starts_with") => {
                if args.len() != 1 {
                    return Err(MirExecError::Runtime(
                        "starts_with requires 1 ByteSlice argument".into(),
                    ));
                }
                let prefix = match &args[0] {
                    Value::ByteSlice(p) => p.clone(),
                    _ => {
                        return Err(MirExecError::Runtime(
                            "starts_with requires a ByteSlice argument".into(),
                        ))
                    }
                };
                Ok(Value::Bool(b.starts_with(&prefix)))
            }
            (Value::ByteSlice(b), "ends_with") => {
                if args.len() != 1 {
                    return Err(MirExecError::Runtime(
                        "ends_with requires 1 ByteSlice argument".into(),
                    ));
                }
                let suffix = match &args[0] {
                    Value::ByteSlice(s) => s.clone(),
                    _ => {
                        return Err(MirExecError::Runtime(
                            "ends_with requires a ByteSlice argument".into(),
                        ))
                    }
                };
                Ok(Value::Bool(b.ends_with(&suffix)))
            }
            (Value::ByteSlice(b), "count_byte") => {
                if args.len() != 1 {
                    return Err(MirExecError::Runtime(
                        "count_byte requires 1 u8 argument".into(),
                    ));
                }
                let needle = match &args[0] {
                    Value::U8(v) => *v,
                    Value::Int(v) => *v as u8,
                    _ => {
                        return Err(MirExecError::Runtime(
                            "count_byte requires a byte argument".into(),
                        ))
                    }
                };
                let count = b.iter().filter(|&&x| x == needle).count();
                Ok(Value::Int(count as i64))
            }
            (Value::ByteSlice(b), "as_str_utf8") => match std::str::from_utf8(b) {
                Ok(_) => Ok(Value::Enum {
                    enum_name: "Result".into(),
                    variant: "Ok".into(),
                    fields: vec![Value::StrView(b.clone())],
                }),
                Err(e) => Ok(Value::Enum {
                    enum_name: "Result".into(),
                    variant: "Err".into(),
                    fields: vec![Value::Struct {
                        name: "Utf8Error".into(),
                        fields: {
                            let mut m = BTreeMap::new();
                            m.insert("valid_up_to".into(), Value::Int(e.valid_up_to() as i64));
                            m.insert(
                                "error_len".into(),
                                Value::Int(e.error_len().unwrap_or(0) as i64),
                            );
                            m
                        },
                    }],
                }),
            },
            (Value::ByteSlice(b), "eq") => {
                if args.len() != 1 {
                    return Err(MirExecError::Runtime(
                        "eq requires 1 ByteSlice argument".into(),
                    ));
                }
                match &args[0] {
                    Value::ByteSlice(other) => Ok(Value::Bool(**b == **other)),
                    _ => Ok(Value::Bool(false)),
                }
            }
            (Value::ByteSlice(b), "as_tensor") => {
                if args.is_empty() || args.len() > 2 {
                    return Err(MirExecError::Runtime(
                        "as_tensor requires 1-2 arguments: shape, [dtype='f64']".to_string(),
                    ));
                }
                let shape = self.value_to_shape(&args[0])?;
                let dtype = if args.len() == 2 {
                    match &args[1] {
                        Value::String(s) => s.as_str().to_string(),
                        _ => {
                            return Err(MirExecError::Runtime(
                                "as_tensor: dtype must be a string".to_string(),
                            ))
                        }
                    }
                } else {
                    "f64".to_string()
                };
                Ok(Value::Tensor(
                    Tensor::from_bytes(b, &shape, &dtype)
                        .map_err(|e| MirExecError::Runtime(format!("{e}")))?,
                ))
            }

            // StrView methods (NoGC-safe)
            (Value::StrView(b), "len_bytes") => Ok(Value::Int(b.len() as i64)),
            (Value::StrView(b), "as_bytes") => Ok(Value::ByteSlice(b.clone())),
            (Value::StrView(b), "to_string") => {
                let s = std::str::from_utf8(b).unwrap_or("");
                Ok(Value::String(Rc::new(s.to_string())))
            }
            (Value::StrView(b), "eq") => {
                if args.len() != 1 {
                    return Err(MirExecError::Runtime(
                        "eq requires 1 StrView argument".into(),
                    ));
                }
                match &args[0] {
                    Value::StrView(other) => Ok(Value::Bool(**b == **other)),
                    _ => Ok(Value::Bool(false)),
                }
            }

            // Phase 8: DataFrame methods
            (
                Value::Struct {
                    name: sname,
                    fields,
                },
                method_name,
            ) if sname == "DataFrame" => {
                match method_name {
                    "nrows" => Ok(fields.get("__nrows").cloned().unwrap_or(Value::Int(0))),
                    "ncols" => {
                        let n = fields.keys().filter(|k| !k.starts_with("__")).count();
                        Ok(Value::Int(n as i64))
                    }
                    "column_names" => Ok(fields
                        .get("__columns")
                        .cloned()
                        .unwrap_or(Value::Array(Rc::new(vec![])))),
                    "column" => {
                        if args.len() != 1 {
                            return Err(MirExecError::Runtime(
                                "DataFrame.column requires 1 argument: column_name".to_string(),
                            ));
                        }
                        let col_name = match &args[0] {
                            Value::String(s) => s.as_ref().clone(),
                            _ => {
                                return Err(MirExecError::Runtime(
                                    "DataFrame.column: column name must be a String".to_string(),
                                ))
                            }
                        };
                        fields.get(&col_name).cloned().ok_or_else(|| {
                            MirExecError::Runtime(format!("column '{}' not found", col_name))
                        })
                    }
                    "view" => {
                        // df.view() → TidyView
                        let df = rebuild_dataframe_from_struct(fields)?;
                        Ok(tidy_dispatch::wrap_view(TidyView::from_df(df)))
                    }
                    "to_tensor" => {
                        // df.to_tensor(["x", "y"]) → Tensor[nrows, ncols]
                        if args.len() != 1 {
                            return Err(MirExecError::Runtime(
                                "DataFrame.to_tensor requires 1 argument: column_names array"
                                    .to_string(),
                            ));
                        }
                        let col_names: Vec<String> = match &args[0] {
                            Value::Array(arr) => arr
                                .iter()
                                .map(|v| match v {
                                    Value::String(s) => Ok(s.as_ref().clone()),
                                    _ => Err(MirExecError::Runtime(
                                        "to_tensor: column names must be strings".to_string(),
                                    )),
                                })
                                .collect::<Result<Vec<_>, _>>()?,
                            _ => {
                                return Err(MirExecError::Runtime(
                                    "to_tensor: argument must be an array of column names"
                                        .to_string(),
                                ))
                            }
                        };

                        // Rebuild a DataFrame from the Struct fields, then use to_tensor.
                        let _nrows = match fields.get("__nrows") {
                            Some(Value::Int(n)) => *n as usize,
                            _ => 0,
                        };
                        let mut df_cols: Vec<(String, Column)> = Vec::new();
                        for col_name in &col_names {
                            let arr_val = fields.get(col_name).ok_or_else(|| {
                                MirExecError::Runtime(format!("column '{}' not found", col_name))
                            })?;
                            let col = match arr_val {
                                Value::Array(arr) => {
                                    let floats: Vec<f64> = arr
                                        .iter()
                                        .map(|v| match v {
                                            Value::Float(x) => Ok(*x),
                                            Value::Int(x) => Ok(*x as f64),
                                            _ => Err(MirExecError::Runtime(format!(
                                                "column '{}' contains non-numeric values",
                                                col_name
                                            ))),
                                        })
                                        .collect::<Result<Vec<_>, _>>()?;
                                    Column::Float(floats)
                                }
                                _ => {
                                    return Err(MirExecError::Runtime(format!(
                                        "column '{}' has unexpected type",
                                        col_name
                                    )))
                                }
                            };
                            df_cols.push((col_name.clone(), col));
                        }
                        let df = DataFrame::from_columns(df_cols)
                            .map_err(|e| MirExecError::Runtime(format!("DataFrame: {}", e)))?;
                        let col_refs: Vec<&str> = col_names.iter().map(|s| s.as_str()).collect();
                        let t = df
                            .to_tensor(&col_refs)
                            .map_err(|e| MirExecError::Runtime(format!("to_tensor: {}", e)))?;
                        Ok(Value::Tensor(t))
                    }
                    other => {
                        return Err(MirExecError::Runtime(format!(
                            "no method `{}` on DataFrame",
                            other
                        )));
                    }
                }
            }

            // P2-6: Result<T,E> and Option<T> builtin methods.
            (
                Value::Enum {
                    enum_name,
                    variant,
                    fields,
                },
                "unwrap",
            ) => match (enum_name.as_str(), variant.as_str()) {
                ("Option", "Some") | ("Result", "Ok") => {
                    Ok(fields.first().cloned().unwrap_or(Value::Void))
                }
                ("Option", "None") => Err(MirExecError::Runtime(
                    "called `unwrap` on a `None` value".to_string(),
                )),
                ("Result", "Err") => Err(MirExecError::Runtime(format!(
                    "called `unwrap` on an `Err` value: {}",
                    fields.first().map(|v| format!("{v}")).unwrap_or_default()
                ))),
                _ => Err(MirExecError::Runtime(format!(
                    "unwrap not supported on {enum_name}::{variant}"
                ))),
            },
            (
                Value::Enum {
                    enum_name,
                    variant,
                    fields,
                },
                "unwrap_or",
            ) => {
                let default = args.into_iter().next().unwrap_or(Value::Void);
                match (enum_name.as_str(), variant.as_str()) {
                    ("Option", "Some") | ("Result", "Ok") => {
                        Ok(fields.first().cloned().unwrap_or(Value::Void))
                    }
                    ("Option", "None") | ("Result", "Err") => Ok(default),
                    _ => Err(MirExecError::Runtime(format!(
                        "unwrap_or not supported on {enum_name}::{variant}"
                    ))),
                }
            }
            (
                Value::Enum {
                    enum_name,
                    variant,
                    fields: _,
                },
                "is_some",
            ) if enum_name == "Option" => Ok(Value::Bool(variant == "Some")),
            (
                Value::Enum {
                    enum_name,
                    variant,
                    fields: _,
                },
                "is_none",
            ) if enum_name == "Option" => Ok(Value::Bool(variant == "None")),
            (
                Value::Enum {
                    enum_name,
                    variant,
                    fields: _,
                },
                "is_ok",
            ) if enum_name == "Result" => Ok(Value::Bool(variant == "Ok")),
            (
                Value::Enum {
                    enum_name,
                    variant,
                    fields: _,
                },
                "is_err",
            ) if enum_name == "Result" => Ok(Value::Bool(variant == "Err")),
            (
                Value::Enum {
                    enum_name,
                    variant,
                    fields,
                },
                "map",
            ) => {
                // map(|x| expr) — apply closure to Ok/Some value
                let f = args.into_iter().next().unwrap_or(Value::Void);
                match (enum_name.as_str(), variant.as_str()) {
                    ("Option", "None") => Ok(Value::Enum {
                        enum_name: "Option".into(),
                        variant: "None".into(),
                        fields: vec![],
                    }),
                    ("Result", "Err") => Ok(Value::Enum {
                        enum_name: "Result".into(),
                        variant: "Err".into(),
                        fields: fields.clone(),
                    }),
                    ("Option", "Some") | ("Result", "Ok") => {
                        let inner = fields.first().cloned().unwrap_or(Value::Void);
                        let mapped = match f {
                            Value::Fn(fv) => self.call_function(&fv.name, &[inner])?,
                            Value::Closure { fn_name, env, .. } => {
                                let mut full = env;
                                full.push(inner);
                                self.call_function(&fn_name, &full)?
                            }
                            _ => {
                                return Err(MirExecError::Runtime(
                                    "map: argument must be a function".to_string(),
                                ))
                            }
                        };
                        let out_variant = if enum_name == "Option" { "Some" } else { "Ok" };
                        Ok(Value::Enum {
                            enum_name: enum_name.clone(),
                            variant: out_variant.into(),
                            fields: vec![mapped],
                        })
                    }
                    _ => Err(MirExecError::Runtime(format!(
                        "map not supported on {enum_name}::{variant}"
                    ))),
                }
            }
            (
                Value::Enum {
                    enum_name,
                    variant,
                    fields,
                },
                "and_then",
            ) => {
                // and_then(|x| expr) — flatMap
                let f = args.into_iter().next().unwrap_or(Value::Void);
                match (enum_name.as_str(), variant.as_str()) {
                    ("Option", "None") => Ok(Value::Enum {
                        enum_name: "Option".into(),
                        variant: "None".into(),
                        fields: vec![],
                    }),
                    ("Result", "Err") => Ok(Value::Enum {
                        enum_name: "Result".into(),
                        variant: "Err".into(),
                        fields: fields.clone(),
                    }),
                    ("Option", "Some") | ("Result", "Ok") => {
                        let inner = fields.first().cloned().unwrap_or(Value::Void);
                        match f {
                            Value::Fn(fv) => self.call_function(&fv.name, &[inner]),
                            Value::Closure { fn_name, env, .. } => {
                                let mut full = env;
                                full.push(inner);
                                self.call_function(&fn_name, &full)
                            }
                            _ => Err(MirExecError::Runtime(
                                "and_then: argument must be a function".to_string(),
                            )),
                        }
                    }
                    _ => Err(MirExecError::Runtime(format!(
                        "and_then not supported on {enum_name}::{variant}"
                    ))),
                }
            }

            // String methods (len/is_empty handled above with NoGC methods)
            (Value::String(s), "to_upper") | (Value::String(s), "to_uppercase") => {
                Ok(Value::String(Rc::new(s.to_uppercase())))
            }
            (Value::String(s), "to_lower") | (Value::String(s), "to_lowercase") => {
                Ok(Value::String(Rc::new(s.to_lowercase())))
            }
            (Value::String(s), "trim") => Ok(Value::String(Rc::new(s.trim().to_string()))),
            (Value::String(s), "contains") => {
                let needle = match args.first() {
                    Some(Value::String(n)) => n.as_str().to_string(),
                    Some(Value::Int(n)) => ((*n as u8) as char).to_string(),
                    _ => {
                        return Err(MirExecError::Runtime(
                            "contains requires a string argument".to_string(),
                        ))
                    }
                };
                Ok(Value::Bool(s.contains(needle.as_str())))
            }
            (Value::String(s), "starts_with") => {
                let prefix = match args.first() {
                    Some(Value::String(n)) => n.as_str().to_string(),
                    _ => {
                        return Err(MirExecError::Runtime(
                            "starts_with requires a string argument".to_string(),
                        ))
                    }
                };
                Ok(Value::Bool(s.starts_with(prefix.as_str())))
            }
            (Value::String(s), "ends_with") => {
                let suffix = match args.first() {
                    Some(Value::String(n)) => n.as_str().to_string(),
                    _ => {
                        return Err(MirExecError::Runtime(
                            "ends_with requires a string argument".to_string(),
                        ))
                    }
                };
                Ok(Value::Bool(s.ends_with(suffix.as_str())))
            }
            (Value::String(s), "split") => {
                let sep = match args.first() {
                    Some(Value::String(n)) => n.as_str().to_string(),
                    _ => {
                        return Err(MirExecError::Runtime(
                            "split requires a string argument".to_string(),
                        ))
                    }
                };
                let parts: Vec<Value> = s
                    .split(sep.as_str())
                    .map(|p| Value::String(Rc::new(p.to_string())))
                    .collect();
                Ok(Value::Array(Rc::new(parts)))
            }

            // Array methods (len handled above with NoGC methods)
            (Value::Array(arr), "is_empty") => Ok(Value::Bool(arr.is_empty())),
            (Value::Array(arr), "first") => Ok(arr
                .first()
                .map(|v| Value::Enum {
                    enum_name: "Option".into(),
                    variant: "Some".into(),
                    fields: vec![v.clone()],
                })
                .unwrap_or(Value::Enum {
                    enum_name: "Option".into(),
                    variant: "None".into(),
                    fields: vec![],
                })),
            (Value::Array(arr), "last") => Ok(arr
                .last()
                .map(|v| Value::Enum {
                    enum_name: "Option".into(),
                    variant: "Some".into(),
                    fields: vec![v.clone()],
                })
                .unwrap_or(Value::Enum {
                    enum_name: "Option".into(),
                    variant: "None".into(),
                    fields: vec![],
                })),

            // -- Phase C5: Map method dispatch --
            (Value::Map(m), "insert") => {
                if args.len() != 2 {
                    return Err(MirExecError::Runtime(
                        "Map.insert requires 2 args: key, value".into(),
                    ));
                }
                cjc_runtime::det_map::insert_acyclic(m, args[0].clone(), args[1].clone())
                    .map_err(MirExecError::Runtime)?;
                Ok(Value::Void)
            }
            (Value::Map(m), "get") => {
                if args.len() != 1 {
                    return Err(MirExecError::Runtime("Map.get requires 1 arg: key".into()));
                }
                match m.borrow().get(&args[0]) {
                    Some(v) => Ok(v.clone()),
                    None => Ok(Value::Void),
                }
            }
            (Value::Map(m), "remove") => {
                if args.len() != 1 {
                    return Err(MirExecError::Runtime(
                        "Map.remove requires 1 arg: key".into(),
                    ));
                }
                m.borrow_mut().remove(&args[0]);
                Ok(Value::Void)
            }
            (Value::Map(m), "len") => Ok(Value::Int(m.borrow().len() as i64)),
            (Value::Map(m), "contains_key") | (Value::Map(m), "contains") => {
                if args.len() != 1 {
                    return Err(MirExecError::Runtime(
                        "contains_key requires 1 arg: key".into(),
                    ));
                }
                Ok(Value::Bool(m.borrow().contains_key(&args[0])))
            }
            (Value::Map(m), "keys") => Ok(Value::Array(Rc::new(m.borrow().keys()))),
            (Value::Map(m), "values") => Ok(Value::Array(Rc::new(m.borrow().values_vec()))),
            // Set methods (Set is a Map with all values = Void)
            (Value::Map(m), "add") => {
                if args.len() != 1 {
                    return Err(MirExecError::Runtime(
                        "Set.add requires 1 arg: value".into(),
                    ));
                }
                cjc_runtime::det_map::insert_acyclic(m, args[0].clone(), Value::Void)
                    .map_err(MirExecError::Runtime)?;
                Ok(Value::Void)
            }
            (Value::Map(m), "to_array") => Ok(Value::Array(Rc::new(m.borrow().keys()))),

            // -- Phase C1: GradGraph method dispatch --
            (Value::GradGraph(inner), method) => match method {
                "parameter" => {
                    if args.len() != 1 {
                        return Err(MirExecError::Runtime(
                            "parameter requires 1 arg: Tensor".into(),
                        ));
                    }
                    let t = match &args[0] {
                        Value::Tensor(t) => t.clone(),
                        _ => return Err(MirExecError::Runtime("expected Tensor".into())),
                    };
                    let mut borrow = inner.borrow_mut();
                    let graph = borrow
                        .downcast_mut::<cjc_ad::GradGraph>()
                        .ok_or_else(|| MirExecError::Runtime("expected GradGraph object".into()))?;
                    Ok(Value::Int(graph.parameter(t) as i64))
                }
                "input" => {
                    if args.len() != 1 {
                        return Err(MirExecError::Runtime("input requires 1 arg: Tensor".into()));
                    }
                    let t = match &args[0] {
                        Value::Tensor(t) => t.clone(),
                        _ => return Err(MirExecError::Runtime("expected Tensor".into())),
                    };
                    let mut borrow = inner.borrow_mut();
                    let graph = borrow
                        .downcast_mut::<cjc_ad::GradGraph>()
                        .ok_or_else(|| MirExecError::Runtime("expected GradGraph object".into()))?;
                    Ok(Value::Int(graph.input(t) as i64))
                }
                "add" | "sub" | "mul" | "div" | "matmul" => {
                    if args.len() != 2 {
                        return Err(MirExecError::Runtime(format!(
                            "{method} requires 2 args: node_a, node_b"
                        )));
                    }
                    let a = match &args[0] {
                        Value::Int(i) => *i as usize,
                        _ => return Err(MirExecError::Runtime("expected Int (node index)".into())),
                    };
                    let b = match &args[1] {
                        Value::Int(i) => *i as usize,
                        _ => return Err(MirExecError::Runtime("expected Int (node index)".into())),
                    };
                    let mut borrow = inner.borrow_mut();
                    let graph = borrow
                        .downcast_mut::<cjc_ad::GradGraph>()
                        .ok_or_else(|| MirExecError::Runtime("expected GradGraph object".into()))?;
                    let idx = match method {
                        "add" => graph.add(a, b),
                        "sub" => graph.sub(a, b),
                        "mul" => graph.mul(a, b),
                        "div" => graph.div(a, b),
                        "matmul" => graph.matmul(a, b),
                        _ => unreachable!(),
                    };
                    Ok(Value::Int(idx as i64))
                }
                "neg" | "sum" | "mean" | "sigmoid" | "relu" | "tanh" | "sin" | "cos" | "sqrt"
                | "exp" | "ln" => {
                    if args.len() != 1 {
                        return Err(MirExecError::Runtime(format!(
                            "{method} requires 1 arg: node_index"
                        )));
                    }
                    let a = match &args[0] {
                        Value::Int(i) => *i as usize,
                        _ => return Err(MirExecError::Runtime("expected Int (node index)".into())),
                    };
                    let mut borrow = inner.borrow_mut();
                    let graph = borrow
                        .downcast_mut::<cjc_ad::GradGraph>()
                        .ok_or_else(|| MirExecError::Runtime("expected GradGraph object".into()))?;
                    let idx = match method {
                        "neg" => graph.neg(a),
                        "sum" => graph.sum(a),
                        "mean" => graph.mean(a),
                        "sigmoid" => graph.sigmoid(a),
                        "relu" => graph.relu(a),
                        "tanh" => graph.tanh_act(a),
                        "sin" => graph.sin(a),
                        "cos" => graph.cos(a),
                        "sqrt" => graph.sqrt(a),
                        "exp" => graph.exp(a),
                        "ln" => graph.ln(a),
                        _ => unreachable!(),
                    };
                    Ok(Value::Int(idx as i64))
                }
                "pow" => {
                    if args.len() != 2 {
                        return Err(MirExecError::Runtime(
                            "pow requires 2 args: node_index, exponent".into(),
                        ));
                    }
                    let a = match &args[0] {
                        Value::Int(i) => *i as usize,
                        _ => return Err(MirExecError::Runtime("expected Int".into())),
                    };
                    let n = match &args[1] {
                        Value::Float(f) => *f,
                        Value::Int(i) => *i as f64,
                        _ => return Err(MirExecError::Runtime("expected number".into())),
                    };
                    let mut borrow = inner.borrow_mut();
                    let graph = borrow
                        .downcast_mut::<cjc_ad::GradGraph>()
                        .ok_or_else(|| MirExecError::Runtime("expected GradGraph object".into()))?;
                    Ok(Value::Int(graph.pow(a, n) as i64))
                }
                "scalar_mul" => {
                    if args.len() != 2 {
                        return Err(MirExecError::Runtime(
                            "scalar_mul requires 2 args: node_index, scalar".into(),
                        ));
                    }
                    let a = match &args[0] {
                        Value::Int(i) => *i as usize,
                        _ => return Err(MirExecError::Runtime("expected Int".into())),
                    };
                    let s = match &args[1] {
                        Value::Float(f) => *f,
                        Value::Int(i) => *i as f64,
                        _ => return Err(MirExecError::Runtime("expected number".into())),
                    };
                    let mut borrow = inner.borrow_mut();
                    let graph = borrow
                        .downcast_mut::<cjc_ad::GradGraph>()
                        .ok_or_else(|| MirExecError::Runtime("expected GradGraph object".into()))?;
                    Ok(Value::Int(graph.scalar_mul(a, s) as i64))
                }
                "mlp_layer" => {
                    if args.len() != 4 {
                        return Err(MirExecError::Runtime(
                            "mlp_layer requires 4 args: input, weight, bias, activation_str".into(),
                        ));
                    }
                    let input = match &args[0] {
                        Value::Int(i) => *i as usize,
                        _ => return Err(MirExecError::Runtime("expected Int".into())),
                    };
                    let weight = match &args[1] {
                        Value::Int(i) => *i as usize,
                        _ => return Err(MirExecError::Runtime("expected Int".into())),
                    };
                    let bias = match &args[2] {
                        Value::Int(i) => *i as usize,
                        _ => return Err(MirExecError::Runtime("expected Int".into())),
                    };
                    let act_str = match &args[3] {
                        Value::String(s) => s.as_str(),
                        _ => {
                            return Err(MirExecError::Runtime(
                                "expected String for activation".into(),
                            ))
                        }
                    };
                    let activation = match act_str {
                        "tanh" => cjc_ad::pinn::Activation::Tanh,
                        "sigmoid" => cjc_ad::pinn::Activation::Sigmoid,
                        "relu" => cjc_ad::pinn::Activation::Relu,
                        "none" | "" => cjc_ad::pinn::Activation::None,
                        _ => {
                            return Err(MirExecError::Runtime(format!(
                                "unknown activation: {act_str}"
                            )))
                        }
                    };
                    let mut borrow = inner.borrow_mut();
                    let graph = borrow
                        .downcast_mut::<cjc_ad::GradGraph>()
                        .ok_or_else(|| MirExecError::Runtime("expected GradGraph object".into()))?;
                    Ok(Value::Int(
                        graph.mlp_layer(input, weight, bias, activation) as i64
                    ))
                }
                "backward" => {
                    if args.len() != 1 {
                        return Err(MirExecError::Runtime(
                            "backward requires 1 arg: loss_node_index".into(),
                        ));
                    }
                    let loss_idx = match &args[0] {
                        Value::Int(i) => *i as usize,
                        _ => return Err(MirExecError::Runtime("expected Int".into())),
                    };
                    let mut borrow = inner.borrow_mut();
                    let graph = borrow
                        .downcast_mut::<cjc_ad::GradGraph>()
                        .ok_or_else(|| MirExecError::Runtime("expected GradGraph object".into()))?;
                    graph.backward(loss_idx);
                    Ok(Value::Void)
                }
                "value" => {
                    if args.len() != 1 {
                        return Err(MirExecError::Runtime(
                            "value requires 1 arg: node_index".into(),
                        ));
                    }
                    let idx = match &args[0] {
                        Value::Int(i) => *i as usize,
                        _ => return Err(MirExecError::Runtime("expected Int".into())),
                    };
                    let borrow = inner.borrow();
                    let graph = borrow
                        .downcast_ref::<cjc_ad::GradGraph>()
                        .ok_or_else(|| MirExecError::Runtime("expected GradGraph object".into()))?;
                    Ok(Value::Float(graph.value(idx)))
                }
                "tensor" => {
                    if args.len() != 1 {
                        return Err(MirExecError::Runtime(
                            "tensor requires 1 arg: node_index".into(),
                        ));
                    }
                    let idx = match &args[0] {
                        Value::Int(i) => *i as usize,
                        _ => return Err(MirExecError::Runtime("expected Int".into())),
                    };
                    let borrow = inner.borrow();
                    let graph = borrow
                        .downcast_ref::<cjc_ad::GradGraph>()
                        .ok_or_else(|| MirExecError::Runtime("expected GradGraph object".into()))?;
                    Ok(Value::Tensor(graph.tensor(idx)))
                }
                "grad" => {
                    if args.len() != 1 {
                        return Err(MirExecError::Runtime(
                            "grad requires 1 arg: node_index".into(),
                        ));
                    }
                    let idx = match &args[0] {
                        Value::Int(i) => *i as usize,
                        _ => return Err(MirExecError::Runtime("expected Int".into())),
                    };
                    let borrow = inner.borrow();
                    let graph = borrow
                        .downcast_ref::<cjc_ad::GradGraph>()
                        .ok_or_else(|| MirExecError::Runtime("expected GradGraph object".into()))?;
                    match graph.grad(idx) {
                        Some(t) => Ok(Value::Tensor(t)),
                        None => Ok(Value::Void),
                    }
                }
                "set_tensor" => {
                    if args.len() != 2 {
                        return Err(MirExecError::Runtime(
                            "set_tensor requires 2 args: node_index, tensor".into(),
                        ));
                    }
                    let idx = match &args[0] {
                        Value::Int(i) => *i as usize,
                        _ => return Err(MirExecError::Runtime("expected Int".into())),
                    };
                    let t = match &args[1] {
                        Value::Tensor(t) => t.clone(),
                        _ => return Err(MirExecError::Runtime("expected Tensor".into())),
                    };
                    let mut borrow = inner.borrow_mut();
                    let graph = borrow
                        .downcast_mut::<cjc_ad::GradGraph>()
                        .ok_or_else(|| MirExecError::Runtime("expected GradGraph object".into()))?;
                    graph.set_tensor(idx, t);
                    Ok(Value::Void)
                }
                "zero_grad" => {
                    if !args.is_empty() {
                        return Err(MirExecError::Runtime("zero_grad takes 0 arguments".into()));
                    }
                    let mut borrow = inner.borrow_mut();
                    let graph = borrow
                        .downcast_mut::<cjc_ad::GradGraph>()
                        .ok_or_else(|| MirExecError::Runtime("expected GradGraph object".into()))?;
                    graph.zero_grad();
                    Ok(Value::Void)
                }
                "backward_collect" => {
                    if args.len() != 2 {
                        return Err(MirExecError::Runtime(
                            "backward_collect requires 2 args: loss_idx, param_indices".into(),
                        ));
                    }
                    let loss_idx = match &args[0] {
                        Value::Int(i) => *i as usize,
                        _ => return Err(MirExecError::Runtime("expected Int".into())),
                    };
                    let indices: Vec<usize> = match &args[1] {
                        Value::Array(arr) => arr
                            .iter()
                            .map(|v| match v {
                                Value::Int(i) => Ok(*i as usize),
                                _ => Err(MirExecError::Runtime(
                                    "expected Int in indices array".into(),
                                )),
                            })
                            .collect::<Result<Vec<_>, _>>()?,
                        _ => {
                            return Err(MirExecError::Runtime(
                                "expected Array of param indices".into(),
                            ))
                        }
                    };
                    let mut borrow = inner.borrow_mut();
                    let graph = borrow
                        .downcast_mut::<cjc_ad::GradGraph>()
                        .ok_or_else(|| MirExecError::Runtime("expected GradGraph object".into()))?;
                    let grads = graph.backward_collect(loss_idx, &indices);
                    let values: Vec<Value> = grads
                        .into_iter()
                        .map(|opt| match opt {
                            Some(t) => Value::Tensor(t),
                            None => Value::Void,
                        })
                        .collect();
                    Ok(Value::Array(std::rc::Rc::new(values)))
                }
                "jacobian" => {
                    if args.len() != 2 {
                        return Err(MirExecError::Runtime(
                            "jacobian requires 2 args: output_idx, param_idx".into(),
                        ));
                    }
                    let output_idx = match &args[0] {
                        Value::Int(i) => *i as usize,
                        _ => return Err(MirExecError::Runtime("expected Int".into())),
                    };
                    let param_idx = match &args[1] {
                        Value::Int(i) => *i as usize,
                        _ => return Err(MirExecError::Runtime("expected Int".into())),
                    };
                    let mut borrow = inner.borrow_mut();
                    let graph = borrow
                        .downcast_mut::<cjc_ad::GradGraph>()
                        .ok_or_else(|| MirExecError::Runtime("expected GradGraph object".into()))?;
                    let jac = graph.jacobian(output_idx, param_idx);
                    Ok(Value::Tensor(jac))
                }
                "hessian_diag" => {
                    if args.len() < 2 || args.len() > 3 {
                        return Err(MirExecError::Runtime(
                            "hessian_diag requires 2-3 args: loss_idx, param_idx[, eps (unused)]".into(),
                        ));
                    }
                    let loss_idx = match &args[0] {
                        Value::Int(i) => *i as usize,
                        _ => return Err(MirExecError::Runtime("expected Int".into())),
                    };
                    let param_idx = match &args[1] {
                        Value::Int(i) => *i as usize,
                        _ => return Err(MirExecError::Runtime("expected Int".into())),
                    };
                    // Exact since journal 0048 (forward-over-reverse). The
                    // finite-difference step `eps` is still accepted, so older
                    // scripts run, and is not used.
                    if args.len() == 3 && !matches!(args[2], Value::Float(_)) {
                        return Err(MirExecError::Runtime("expected Float for eps".into()));
                    }
                    let borrow = inner.borrow();
                    let graph = borrow
                        .downcast_ref::<cjc_ad::GradGraph>()
                        .ok_or_else(|| MirExecError::Runtime("expected GradGraph object".into()))?;
                    let hd = graph
                        .hessian_diag(loss_idx, param_idx)
                        .map_err(|e| MirExecError::Runtime(format!("hessian_diag: {e}")))?;
                    Ok(Value::Tensor(hd))
                }
                _ => Err(MirExecError::Runtime(format!(
                    "no method `{method}` on GradGraph"
                ))),
            },

            // -- Phase C2: OptimizerState method dispatch --
            (Value::OptimizerState(inner), "step") => {
                if args.len() != 2 {
                    return Err(MirExecError::Runtime(
                        "step requires 2 args: params_tensor, grads_tensor".into(),
                    ));
                }
                let params_t = match &args[0] {
                    Value::Tensor(t) => t.clone(),
                    _ => return Err(MirExecError::Runtime("expected Tensor for params".into())),
                };
                let grads_t = match &args[1] {
                    Value::Tensor(t) => t.clone(),
                    _ => return Err(MirExecError::Runtime("expected Tensor for grads".into())),
                };
                let mut params = params_t.to_vec();
                let grads = grads_t.to_vec();
                if params.len() != grads.len() {
                    return Err(MirExecError::Runtime(
                        "params and grads must have same length".into(),
                    ));
                }
                let mut borrow = inner.borrow_mut();
                if let Some(adam) = borrow.downcast_mut::<cjc_runtime::ml::AdamState>() {
                    if params.len() != adam.m.len() {
                        return Err(MirExecError::Runtime(format!(
                            "param size mismatch: optimizer expects {}, got {}",
                            adam.m.len(),
                            params.len()
                        )));
                    }
                    cjc_runtime::ml::adam_step(&mut params, &grads, adam);
                } else if let Some(sgd) = borrow.downcast_mut::<cjc_runtime::ml::SgdState>() {
                    if params.len() != sgd.velocity.len() {
                        return Err(MirExecError::Runtime(format!(
                            "param size mismatch: optimizer expects {}, got {}",
                            sgd.velocity.len(),
                            params.len()
                        )));
                    }
                    cjc_runtime::ml::sgd_step(&mut params, &grads, sgd);
                } else {
                    return Err(MirExecError::Runtime("unknown optimizer type".into()));
                }
                Ok(Value::Tensor(Tensor::from_vec(params, params_t.shape())?))
            }
            (Value::OptimizerState(_), method) => Err(MirExecError::Runtime(format!(
                "no method `{method}` on OptimizerState"
            ))),

            // -- VizorPlot dispatch --
            (Value::VizorPlot(inner), _) => {
                match vizor_dispatch::dispatch_vizor_method(inner, method, &args) {
                    Ok(Some(val)) => Ok(val),
                    Ok(None) => Err(MirExecError::Runtime(format!(
                        "no method `{method}` on VizorPlot"
                    ))),
                    Err(msg) => Err(MirExecError::Runtime(msg)),
                }
            }

            (Value::Struct { name: sname, .. }, _) => {
                let qualified = self.take_qualified(sname, method);
                let known = self.functions.contains_key(&qualified);
                if known {
                    let mut full_args = vec![receiver.clone()];
                    full_args.extend(args);
                    let result = self.call_function(&qualified, &full_args);
                    self.qualified = qualified;
                    result
                } else {
                    self.qualified = qualified;
                    Err(MirExecError::Runtime(format!(
                        "no method `{method}` on struct `{sname}`"
                    )))
                }
            }
            // -- TidyView dispatch (all tidy verbs) --
            (Value::TidyView(inner), _) => {
                match tidy_dispatch::dispatch_tidy_method(inner, method, &args) {
                    Ok(Some(Value::String(s))) if method == "print" => {
                        let line = s.as_ref().clone();
                        println!("{line}");
                        self.output.push(line);
                        Ok(Value::Void)
                    }
                    Ok(Some(val)) => Ok(val),
                    Ok(None) => Err(MirExecError::Runtime(format!(
                        "no method `{method}` on TidyView"
                    ))),
                    Err(msg) => Err(MirExecError::Runtime(msg)),
                }
            }

            // -- GroupedTidyView dispatch --
            (Value::GroupedTidyView(inner), _) => {
                match tidy_dispatch::dispatch_grouped_method(inner, method, &args) {
                    Ok(Some(val)) => Ok(val),
                    Ok(None) => Err(MirExecError::Runtime(format!(
                        "no method `{method}` on GroupedTidyView"
                    ))),
                    Err(msg) => Err(MirExecError::Runtime(msg)),
                }
            }

            _ => Err(MirExecError::Runtime(format!(
                "no method `{method}` on type {}",
                receiver.type_name()
            ))),
        }
    }

    /// Change the limit on nested calls, for an embedder that runs programs on a small stack.
    /// The default is [`cjc_runtime::call_stack::MAX_CALL_DEPTH`].
    pub fn set_max_call_depth(&mut self, limit: usize) {
        self.max_call_depth = limit;
    }

    /// Whether the next [`Self::exec`] compiles functions to register code (the default).
    /// Results, errors and output are the same without it.
    pub fn set_register_code(&mut self, on: bool) {
        self.register_code.off = !on;
    }

    /// The functions that the last [`Self::exec`] compiled to register code, sorted.
    pub fn compiled_functions(&self) -> impl Iterator<Item = &str> {
        self.register_code.index.keys().map(String::as_str)
    }

    fn call_function(&mut self, name: &str, args: &[Value]) -> MirExecResult {
        if self.call_depth >= self.max_call_depth {
            return Err(MirExecError::Coded(
                cjc_diag::ErrorCode::E8003,
                cjc_runtime::call_stack::depth_error(name, self.max_call_depth),
            ));
        }
        self.call_depth += 1;
        let result = self.run_function(name, args);
        self.call_depth -= 1;
        result
    }

    fn run_function(&mut self, name: &str, args: &[Value]) -> MirExecResult {
        // P1-2: Tail-call trampoline. The first call to call_function sets up
        // a scope and executes the body. If the body ends with a self-tail-call,
        // the current scope is reused (params rebound) and execution restarts
        // instead of growing the Rust call stack.
        // Tier-0 perf (T0-b Stage 5b): borrow on the common
        // (non-tail-call) path. The trampoline only needs OWNED
        // name/args when a tail call actually loops; eagerly
        // materializing them with `to_string()` / `to_vec()` cost one
        // String + one Vec heap allocation on EVERY call_function entry
        // — the hottest path in the executor, and doubly wasteful on the
        // closure-callee path (which already built an owned `full_args`
        // that was then re-copied here). `Cow::Borrowed` elides both;
        // the `TailCall` arm below switches to `Cow::Owned` for the next
        // iteration. Determinism-safe: allocation-only, no value /
        // order / FP / RNG change (DETERMINISM_CONTRACT.md).
        let mut current_name: Cow<'_, str> = Cow::Borrowed(name);
        let mut current_args: Cow<'_, [Value]> = Cow::Borrowed(args);
        // Decorated functions that ended in a tail call and still wait for their result.
        let mut waiting: Vec<DecoratedCall> = Vec::new();

        loop {
            match self.run_register_code(&current_name, &current_args) {
                Some(Ok(result)) => {
                    self.finish_decorated(waiting, &result);
                    return Ok(result);
                }
                Some(Err(MirExecError::TailCall { name, args })) => {
                    current_name = Cow::Owned(name);
                    current_args = Cow::Owned(args);
                    continue;
                }
                Some(Err(e)) => return Err(e),
                None => {}
            }

            let func = self.functions.get(current_name.as_ref()).cloned().ok_or_else(|| {
                MirExecError::Runtime(format!("undefined function `{}`", current_name))
            })?;

            // Check if the function has a variadic parameter (must be last).
            let has_variadic = func.params.last().map_or(false, |p| p.is_variadic);
            // Count required params (those without defaults, excluding variadic which accepts 0+).
            let required = func
                .params
                .iter()
                .filter(|p| p.default.is_none() && !p.is_variadic)
                .count();
            let max_positional = if has_variadic {
                usize::MAX
            } else {
                func.params.len()
            };
            if current_args.len() < required || current_args.len() > max_positional {
                return Err(MirExecError::Runtime(format!(
                    "function `{}` expects {}{} arguments, got {}",
                    current_name,
                    required,
                    if !has_variadic && required < func.params.len() {
                        format!("-{}", func.params.len())
                    } else if has_variadic {
                        "+".to_string()
                    } else {
                        String::new()
                    },
                    current_args.len()
                )));
            }

            // --- Decorator: @memoize — check cache before executing ---
            let has_memoize = func.decorators.iter().any(|d| d == "memoize");
            let has_trace = func.decorators.iter().any(|d| d == "trace");

            // The key is taken before the call, which may change a map in the arguments.
            let memo_key = if has_memoize {
                cjc_snap::memo_key(&current_name, &current_args)
            } else {
                None
            };
            if let Some(key) = &memo_key {
                if let Some(cached) = self.memo_cache.get(key).cloned() {
                    if has_trace {
                        let args_str: Vec<String> =
                            current_args.iter().map(|a| format!("{a:?}")).collect();
                        self.output.push(format!(
                            "[trace] {}({}) => {:?} (cached)",
                            current_name,
                            args_str.join(", "),
                            cached
                        ));
                    }
                    self.finish_decorated(waiting, &cached);
                    return Ok(cached);
                }
            }

            // --- Decorator: @trace — log entry ---
            if has_trace {
                let args_str: Vec<String> = current_args.iter().map(|a| format!("{a:?}")).collect();
                self.output.push(format!(
                    "[trace] {}({}) enter",
                    current_name,
                    args_str.join(", ")
                ));
            }
            if has_trace || memo_key.is_some() {
                waiting.push(DecoratedCall {
                    traced_name: has_trace.then(|| current_name.to_string()),
                    memo_key,
                });
            }

            self.push_scope();

            // Tier-0 perf (Stage 3): if this function uses slot-resolved
            // locals (`local_count > 0`), reserve a span in the flat frame
            // for them. The frame base is the current `frame.len()` BEFORE
            // the resize, so nested calls don't overlap.
            //
            // `pushed_frame` records whether THIS iteration pushed, so the
            // exit paths below pop exactly what was pushed (tail-call
            // trampolines may switch to a function with different
            // `local_count`).
            let pushed_frame = func.local_count > 0;
            let frame_base = self.frame.len();
            if pushed_frame {
                self.frame_stack.push(frame_base);
                self.frame
                    .resize(frame_base + func.local_count as usize, Value::Void);
            }

            // Bind parameters: use provided args, then fall back to defaults.
            // Variadic params collect remaining args into an array.
            //
            // Stage 5a: single source of truth -- when `pushed_frame`,
            // the body's references resolve to slots so we write the
            // frame ONLY. When the function has `local_count = 0`
            // (currently `__main` and any closure body that escaped
            // Stage 4's lift, which should never happen post-Stage-4),
            // the body uses name lookup so we bind by name ONLY.
            //
            // Params occupy slots 0..n_params in declaration order --
            // matches `HirToMir::enter_function` invariant.
            for (i, param) in func.params.iter().enumerate() {
                let val = if param.is_variadic {
                    // Pack all remaining args into a deterministic array.
                    let rest: Vec<Value> = current_args[i..].to_vec();
                    Value::Array(Rc::new(rest))
                } else if i < current_args.len() {
                    current_args[i].clone()
                } else if let Some(ref default_expr) = param.default {
                    self.eval_expr(default_expr)?
                } else {
                    return Err(MirExecError::Runtime(format!(
                        "missing required argument `{}`",
                        param.name
                    )));
                };
                if pushed_frame {
                    self.frame[frame_base + i] = val;
                } else {
                    self.define(&param.name, val);
                }
            }

            // Track which function we're in for TCO detection.
            let prev_fn = self.current_fn.take();
            // Stage 5b: `current_fn` is read ONLY by `trace_emit`, which
            // early-returns when `trace_enabled` is false (the normal hot
            // path). Materializing the owned name string on every
            // untraced call was pure waste; gate it. `trace_enabled` is
            // constant for the run (cached at `exec` entry), so a call is
            // wholly traced or wholly untraced — no mid-run skew.
            if self.trace_enabled {
                self.current_fn = Some(current_name.as_ref().to_string());
            }

            // Option B: function-entry event (design §3.4 site 2) —
            // attributes the since-last-emit counters to the CALLER's
            // window and stamps this function's node with its entry
            // state. Placed after current_fn is set so attribution
            // lands on the entered function.
            if self.trace_enabled {
                self.trace_emit(false);
            }

            #[cfg(feature = "kind-check")]
            if let Some(check) = &mut self.kind_check {
                let slots = if pushed_frame { &self.frame[frame_base..] } else { &[] };
                check.enter(&current_name, slots.iter());
            }
            let body_result = self.exec_body_in(&func.body, true);
            #[cfg(feature = "kind-check")]
            if let Some(check) = &mut self.kind_check {
                check.leave();
            }
            let result = match body_result {
                Ok(val) => val,
                Err(MirExecError::Return(val)) => val,
                Err(MirExecError::TailCall {
                    name: tco_name,
                    args: tco_args,
                }) => {
                    // Tail call detected — pop scope, loop.
                    self.pop_scope();
                    // Stage 3: also unwind this iteration's frame. The
                    // next loop iteration's func may have a different
                    // local_count, and it will push fresh.
                    if pushed_frame {
                        self.frame_stack.pop();
                        self.frame.truncate(frame_base);
                    }
                    self.current_fn = prev_fn;
                    current_name = Cow::Owned(tco_name);
                    current_args = Cow::Owned(tco_args);
                    continue;
                }
                Err(e) => {
                    self.pop_scope();
                    if pushed_frame {
                        self.frame_stack.pop();
                        self.frame.truncate(frame_base);
                    }
                    self.current_fn = prev_fn;
                    return Err(e);
                }
            };

            self.pop_scope();
            if pushed_frame {
                self.frame_stack.pop();
                self.frame.truncate(frame_base);
            }
            self.current_fn = prev_fn;

            self.finish_decorated(waiting, &result);
            return Ok(result);
        }
    }

    /// Log the exit and store the result of each decorated call, innermost first. A tail call's
    /// result is its caller's result, so one value serves the whole chain.
    fn finish_decorated(&mut self, calls: Vec<DecoratedCall>, result: &Value) {
        for call in calls.into_iter().rev() {
            if let Some(name) = call.traced_name {
                self.output.push(format!("[trace] {name}() => {result:?}"));
            }
            if let Some(key) = call.memo_key {
                self.memo_cache.insert(key, result.clone());
            }
        }
    }

    // -- Field access -------------------------------------------------------

    fn eval_field(&mut self, object: &MirExpr, field: &str) -> MirExecResult {
        let obj = self.eval_expr(object)?;
        match &obj {
            Value::Struct { fields, name, .. } => fields.get(field).cloned().ok_or_else(|| {
                MirExecError::Runtime(format!("no field `{field}` on struct `{name}`"))
            }),
            Value::Tensor(t) => match field {
                "shape" => {
                    let shape_vals: Vec<Value> =
                        t.shape().iter().map(|&d| Value::Int(d as i64)).collect();
                    Ok(Value::Array(Rc::new(shape_vals)))
                }
                _ => Err(MirExecError::Runtime(format!(
                    "no field `{field}` on Tensor"
                ))),
            },
            Value::Array(arr) => match field {
                "len" => Ok(Value::Int(arr.len() as i64)),
                _ => Err(MirExecError::Runtime(format!(
                    "no field `{field}` on Array"
                ))),
            },
            Value::Tuple(elems) => {
                // Tuple field access: t.0, t.1, etc.
                if let Ok(idx) = field.parse::<usize>() {
                    if idx < elems.len() {
                        Ok(elems[idx].clone())
                    } else {
                        Err(MirExecError::Coded(
                            cjc_diag::ErrorCode::E8001,
                            format!(
                                "tuple index {idx} out of bounds for tuple of length {}",
                                elems.len()
                            ),
                        ))
                    }
                } else {
                    Err(MirExecError::Runtime(format!(
                        "no field `{field}` on Tuple"
                    )))
                }
            }
            _ => Err(MirExecError::Runtime(format!(
                "cannot access field `{field}` on {}",
                obj.type_name()
            ))),
        }
    }

    // -- Indexing ------------------------------------------------------------

    fn eval_index(&mut self, object: &MirExpr, index: &MirExpr) -> MirExecResult {
        let obj = self.eval_expr(object)?;
        let idx = self.eval_expr(index)?;

        index_values(&obj, &idx)
    }

    fn eval_multi_index(&mut self, object: &MirExpr, indices: &[MirExpr]) -> MirExecResult {
        let obj = self.eval_expr(object)?;
        let mut idx_vals = Vec::with_capacity(indices.len());
        for idx_expr in indices {
            let v = self.eval_expr(idx_expr)?;
            match v {
                Value::Int(i) => idx_vals.push(i as usize),
                _ => {
                    return Err(MirExecError::Runtime(format!(
                        "index must be Int, got {}",
                        v.type_name()
                    )));
                }
            }
        }
        multi_index_value(&obj, &idx_vals).map(Value::Float)
    }

    // -- Assignment ---------------------------------------------------------

    /// The variable that `x[i] = ..` or `x.f = ..` writes to, in place. A clone here would be a
    /// second handle, and copy-on-write would then copy the whole value on every write.
    /// A `VarLocal` lives in its frame slot; the scope chain is its fallback when no frame is active.
    fn assigned_object(&mut self, object: &MirExpr) -> Result<&mut Value, MirExecError> {
        let (MirExprKind::Var(name) | MirExprKind::VarLocal { name, .. }) = &object.kind else {
            return Err(MirExecError::Runtime("invalid assignment target".to_string()));
        };
        if self.binding_mut(&object.kind).is_some() {
            return Ok(self.binding_mut(&object.kind).expect("checked above"));
        }
        self.lookup_mut(name)
            .ok_or_else(|| MirExecError::Runtime(format!("undefined variable `{name}`")))
    }


    fn exec_assign(&mut self, target: &MirExpr, val: Value) -> Result<(), MirExecError> {
        match &target.kind {
            // Tier-0 perf (T0-b Stage 5a): single source of truth.
            // `Var(name)` targets the scope chain (top-level / unresolved
            // fallback path). `VarLocal { slot, .. }` targets the frame
            // ONLY -- the name binding has nothing to keep in sync since
            // every read goes through the slot.
            MirExprKind::Var(name) => self.assign(name, val),
            MirExprKind::VarLocal { slot, .. } => {
                if self.frame_set(*slot, val) {
                    Ok(())
                } else {
                    // Defensive: frame_set returns false only when no
                    // frame is active. A `VarLocal` outside any frame
                    // shouldn't happen given the lowering invariants,
                    // but emit a clear runtime error if it ever does.
                    Err(MirExecError::Runtime(
                        "VarLocal assignment with no active call frame".to_string(),
                    ))
                }
            }
            MirExprKind::Field { object, name } => {
                if !matches!(object.kind, MirExprKind::Var(_) | MirExprKind::VarLocal { .. }) {
                    return Err(MirExecError::Runtime(
                        "complex field assignment not supported".to_string(),
                    ));
                }
                // Enforce record immutability at runtime.
                if let Value::Struct { name: struct_name, .. } = self.assigned_object(object)? {
                    let struct_name = struct_name.clone();
                    if self.struct_defs.get(&struct_name).is_some_and(|sd| sd.is_record) {
                        return Err(MirExecError::Runtime(format!(
                            "cannot assign to field `{name}` of record `{struct_name}`: records are immutable",
                        )));
                    }
                }
                match self.assigned_object(object)? {
                    Value::Struct { fields, .. } => {
                        fields.insert(name.clone(), val);
                        Ok(())
                    }
                    other => Err(MirExecError::Runtime(format!(
                        "cannot assign field on {}",
                        other.type_name()
                    ))),
                }
            }
            MirExprKind::Index { object, index } => {
                let idx = self.eval_expr(index)?;
                let idx = match idx {
                    Value::Int(i) => i as usize,
                    _ => return Err(MirExecError::Runtime("index must be Int".to_string())),
                };
                if !matches!(object.kind, MirExprKind::Var(_) | MirExprKind::VarLocal { .. }) {
                    return Err(MirExecError::Runtime(
                        "complex index assignment not supported".to_string(),
                    ));
                }
                match self.assigned_object(object)? {
                    Value::Array(arr) => {
                        if idx >= arr.len() {
                            return Err(MirExecError::Coded(
                                cjc_diag::ErrorCode::E8001,
                                format!(
                                    "index {idx} out of bounds for array of length {}",
                                    arr.len()
                                ),
                            ));
                        }
                        // Copies only if another handle to the array exists.
                        Rc::make_mut(arr)[idx] = val;
                        Ok(())
                    }
                    other => Err(MirExecError::Runtime(format!(
                        "cannot index-assign on {}",
                        other.type_name()
                    ))),
                }
            }
            _ => Err(MirExecError::Runtime(
                "invalid assignment target".to_string(),
            )),
        }
    }

    // -- Value conversion helpers -------------------------------------------

    /// The checked arguments of `t.set(indices, value)`.
    fn tensor_set_args(&self, args: &[Value]) -> Result<(Vec<usize>, f64), MirExecError> {
        if args.len() != 2 {
            return Err(MirExecError::Runtime(
                "set requires 2 arguments: indices and value".to_string(),
            ));
        }
        let indices = self.value_to_usize_vec(&args[0])?;
        match &args[1] {
            Value::Float(f) => Ok((indices, *f)),
            Value::Int(i) => Ok((indices, *i as f64)),
            _ => Err(MirExecError::Runtime("set value must be a number".to_string())),
        }
    }

    fn value_to_shape(&self, val: &Value) -> Result<Vec<usize>, MirExecError> {
        match val {
            Value::Array(arr) => {
                let mut shape = Vec::with_capacity(arr.len());
                for v in arr.iter() {
                    shape.push(self.value_to_usize(v)?);
                }
                Ok(shape)
            }
            _ => Err(MirExecError::Runtime(format!(
                "expected Array for shape, got {}",
                val.type_name()
            ))),
        }
    }

    fn value_to_usize(&self, val: &Value) -> Result<usize, MirExecError> {
        match val {
            Value::Int(i) => {
                if *i < 0 {
                    Err(MirExecError::Runtime(format!(
                        "expected non-negative integer, got {i}"
                    )))
                } else {
                    Ok(*i as usize)
                }
            }
            _ => Err(MirExecError::Runtime(format!(
                "expected Int, got {}",
                val.type_name()
            ))),
        }
    }

    fn value_to_usize_vec(&self, val: &Value) -> Result<Vec<usize>, MirExecError> {
        match val {
            Value::Array(arr) => {
                let mut indices = Vec::with_capacity(arr.len());
                for v in arr.iter() {
                    indices.push(self.value_to_usize(v)?);
                }
                Ok(indices)
            }
            _ => Err(MirExecError::Runtime(format!(
                "expected Array for indices, got {}",
                val.type_name()
            ))),
        }
    }

    fn value_to_tensor<'a>(&self, val: &'a Value) -> Result<&'a Tensor, MirExecError> {
        match val {
            Value::Tensor(t) => Ok(t),
            _ => Err(MirExecError::Runtime(format!(
                "expected Tensor, got {}",
                val.type_name()
            ))),
        }
    }
}

impl Default for MirExecutor {
    fn default() -> Self {
        Self::new(0)
    }
}

// ---------------------------------------------------------------------------
// Convenience: full pipeline AST -> HIR -> MIR -> Execute
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Type-checking gate
// ---------------------------------------------------------------------------

/// Run the CJC type checker on `program`.
///
/// Returns `Ok(())` if there are no type errors, or
/// `Err(MirExecError::TypeErrors(...))` with rendered diagnostics on failure.
///
/// This is the **compile-time safety gate** that enforces:
/// - Non-exhaustive match is an error (not a warning).
/// - Undefined variables are an error.
/// - Type mismatches in binary ops / function calls are errors.
///
/// All diagnostics carry `Span` information (file offset, line, column) because
/// the type checker stores them in `DiagnosticBag` with `Diagnostic::error(..., span)`.
pub fn type_check_program(program: &cjc_ast::Program) -> Result<(), MirExecError> {
    let mut checker = cjc_types::TypeChecker::new();
    checker.check_program(program);
    if checker.diagnostics.has_errors() {
        let messages: Vec<String> = checker
            .diagnostics
            .diagnostics
            .iter()
            .filter(|d| d.severity == cjc_diag::Severity::Error)
            .map(|d| {
                // Include span information in the rendered message
                let span = &d.span;
                format!(
                    "error[{}] at {}..{}: {}",
                    d.code, span.start, span.end, d.message
                )
            })
            .collect();
        return Err(MirExecError::TypeErrors(messages));
    }
    Ok(())
}

/// Run a full AST program through the HIR -> MIR -> MIR-Exec pipeline.
///
/// Lower the AST to HIR, then to MIR, annotate escape information, and
/// execute the resulting MIR program. This is the simplest entry point for
/// single-file programs that do not require optimization or type checking.
///
/// # Arguments
///
/// * `program` - The parsed AST program.
/// * `seed`    - Deterministic RNG seed for reproducible execution.
///
/// # Returns
///
/// The final [`Value`] produced by the program.
///
/// # Errors
///
/// Returns [`MirExecError::Runtime`] on execution failures.
pub fn run_program(program: &cjc_ast::Program, seed: u64) -> MirExecResult {
    let mut ast_lowering = cjc_hir::AstLowering::new();
    let hir = ast_lowering.lower_program(program);

    let mut hir_to_mir = cjc_mir::HirToMir::new();
    let mut mir = hir_to_mir.lower_program(&hir);
    cjc_mir::escape::annotate_program(&mut mir);

    let mut executor = MirExecutor::new(seed);
    executor.scan_ast_imports(program);
    executor.exec(&mir)
}

/// Run a full AST program and return both the result and the executor.
///
/// Same pipeline as [`run_program`] but also returns the [`MirExecutor`],
/// allowing callers to inspect captured output (`executor.output`), GC
/// statistics, arena allocation counts, and other internal state.
///
/// # Arguments
///
/// * `program` - The parsed AST program.
/// * `seed`    - Deterministic RNG seed for reproducible execution.
///
/// # Returns
///
/// A tuple of `(Value, MirExecutor)` on success.
pub fn run_program_with_executor(
    program: &cjc_ast::Program,
    seed: u64,
) -> Result<(Value, MirExecutor), MirExecError> {
    let mut ast_lowering = cjc_hir::AstLowering::new();
    let hir = ast_lowering.lower_program(program);

    let mut hir_to_mir = cjc_mir::HirToMir::new();
    let mut mir = hir_to_mir.lower_program(&hir);
    cjc_mir::escape::annotate_program(&mut mir);

    let mut executor = MirExecutor::new(seed);
    executor.scan_ast_imports(program);
    let result = executor.exec(&mir)?;
    Ok((result, executor))
}

/// **Option B PR 1** — instrumented variant of [`run_program_with_executor`].
///
/// Enables the per-thread [`trace::TRACE_COLLECTOR`] for the duration
/// of the executor run, then returns the recorded events alongside the
/// usual `(Value, MirExecutor)` tuple.
///
/// **Today (PR 1):** the executor has no instrumentation sites wired
/// in yet, so the returned `Vec<MirTraceEvent>` is empty. The value
/// of this entry point right now is that:
///
///   1. It demonstrates the TLS plumbing works without breaking the
///      AST/MIR parity gate.
///   2. Tests that compare uninstrumented vs instrumented output
///      can already be written (and serve as a regression gate when
///      PRs 2-4 land actual instrumentation sites).
///   3. Downstream code can build against this signature now, so
///      PRs 2-4 don't need to change the public API.
///
/// **Future (PRs 2-4):** each PR will populate one or more
/// instrumentation sites (basic-block entry, FP-op count, call
/// entry/exit, etc.) via the [`trace::with_trace`] helper. The
/// returned event vec grows as each PR lands; the entry-point
/// signature doesn't change.
///
/// # Determinism contract
///
/// Two consecutive calls to `run_program_instrumented(p, s)` must
/// produce:
///   - byte-identical `Value` (same as the uninstrumented run)
///   - byte-identical `MirExecutor.output` (same as the uninstrumented run)
///   - byte-identical `Vec<MirTraceEvent>` (event sequence is
///     deterministic per the [`trace`] module's contract)
///
/// The first two are critical — instrumentation breaking program
/// semantics would silently corrupt every downstream consumer.
pub fn run_program_instrumented(
    program: &cjc_ast::Program,
    seed: u64,
) -> Result<(Value, MirExecutor, Vec<cjc_nss::mir_adapter::MirTraceEvent>), MirExecError> {
    // Clear any stale TLS state from a prior instrumented run on this
    // thread (defensive — the previous run should have called reset
    // itself, but this protects against panics that bypassed the
    // cleanup path).
    trace::with_trace(|c| c.reset());

    trace::with_trace(|c| c.enable());

    // Run the normal executor pipeline. Future PRs will add emit
    // sites inside this; for now the collector receives zero events.
    let result = run_program_with_executor(program, seed);

    let events = trace::with_trace(|c| {
        c.disable();
        c.take()
    });

    match result {
        Ok((value, executor)) => Ok((value, executor, events)),
        Err(e) => Err(e),
    }
}

/// Build a CANA-aware optimization plan for a MIR program.
///
/// Calls into `cjc-cana` to:
/// 1. Extract per-function features from the lowered MIR.
/// 2. Run the default `PassRanker` (LinearCostModel + DefaultLegalityGate)
///    to produce per-function pass recommendations.
/// 3. Convert the recommendations to a `cjc_mir::optimize::PassPlan`.
///
/// Functions for which CANA has no recommendation get the default 6-pass
/// sequence (via the `PassPlan` fallback). This guarantees byte-identical
/// behaviour to the pre-Phase-2 optimizer for any function CANA chose not
/// to override.
///
/// ## Why this is safe to call by default
///
/// CANA's `DefaultLegalityGate` refuses any pass-reordering that would
/// touch a function with a `StrictFold` reduction (the determinism
/// trip-wire). The `PassPlan` produced here therefore can only ever
/// (a) preserve the default sequence, or (b) recommend a subset/permutation
/// of semantics-preserving passes. Either way, output is byte-identical
/// to the AST tree-walk interpreter — the parity contract is intact.
fn cana_plan_for(mir: &cjc_mir::MirProgram) -> cjc_mir::optimize::PassPlan {
    let (_report, plan) = cjc_cana::recommend_pass_plan(mir);
    plan
}

/// Plan builder for the PINN v2 path (`cjcl run --pinn-weights PATH`).
///
/// Stack: `PinnPhysicalCostModel<LinearCostModel::trained(),
/// NssPressurePredictor>` with the TRAINED thermal head attached —
/// the multi-axis physical model SUPERSEDES the single-axis
/// `ThermalAwareCostModel` wrapper (stacking both double-penalizes
/// thermal; see `cjc-cana/src/pinn_cost_model.rs` module docs), which
/// is why `--pinn-weights` takes precedence over `--thermal-aware`
/// rather than composing with it. Same `PerPassLegalityGate` as the
/// §19/§20 paths, so legality verdicts stay consistent across
/// `--mir-opt` / `--thermal-aware` / `--pinn-weights`.
fn cana_pinn_v2_plan_for(
    mir: &cjc_mir::MirProgram,
    head: &cjc_cana::pinn_thermal_v2::PinnThermalV2,
) -> cjc_mir::optimize::PassPlan {
    let features = cjc_cana::analyze_program(mir).features;
    let cost_model = cjc_cana::pinn_cost_model::PinnPhysicalCostModel::new(
        cjc_cana::LinearCostModel::trained(),
        cjc_cana::pressure::PredictOnce::new(
            cjc_cana_nss::NssPressurePredictor::default(),
            mir,
            &features,
        ),
    )
    .with_thermal_head(head.clone());
    let ranker = cjc_cana::pass_ranker::PassRanker::new(
        cost_model,
        cjc_cana::legality::PerPassLegalityGate::new(),
    );
    let report = ranker.rank(mir, &features);
    cjc_cana::pass_ranker::pass_plan_from(&report.sequence)
}

/// Run a full AST program with the PINN v2 trained-thermal-head
/// optimization plan. Wired through `cjcl run --pinn-weights PATH`;
/// the caller loads the CPB0 bundle (weights are trained OFFLINE by
/// `bench/cana_train_pinn` — compilation only ever loads them).
pub fn run_program_optimized_pinn_v2(
    program: &cjc_ast::Program,
    seed: u64,
    head: &cjc_cana::pinn_thermal_v2::PinnThermalV2,
) -> MirExecResult {
    let mut ast_lowering = cjc_hir::AstLowering::new();
    let hir = ast_lowering.lower_program(program);

    let mut hir_to_mir = cjc_mir::HirToMir::new();
    let mir = hir_to_mir.lower_program(&hir);

    let plan = cana_pinn_v2_plan_for(&mir, head);
    let mut optimized = cjc_mir::optimize::optimize_program_with_plan(&mir, &plan);
    cjc_mir::escape::annotate_program(&mut optimized);

    let mut executor = MirExecutor::new(seed);
    executor.scan_ast_imports(program);
    executor.exec(&optimized)
}

/// [`run_program_optimized_pinn_v2`] variant that also returns the
/// [`MirExecutor`] for post-execution inspection (the `--format
/// json/csv` path needs the captured output).
pub fn run_program_optimized_pinn_v2_with_executor(
    program: &cjc_ast::Program,
    seed: u64,
    head: &cjc_cana::pinn_thermal_v2::PinnThermalV2,
) -> Result<(Value, MirExecutor), MirExecError> {
    let mut ast_lowering = cjc_hir::AstLowering::new();
    let hir = ast_lowering.lower_program(program);

    let mut hir_to_mir = cjc_mir::HirToMir::new();
    let mir = hir_to_mir.lower_program(&hir);

    let plan = cana_pinn_v2_plan_for(&mir, head);
    let mut optimized = cjc_mir::optimize::optimize_program_with_plan(&mir, &plan);
    cjc_mir::escape::annotate_program(&mut optimized);

    let mut executor = MirExecutor::new(seed);
    executor.scan_ast_imports(program);
    let result = executor.exec(&optimized)?;
    Ok((result, executor))
}

/// Build a pass plan using a CANA ranker wrapped in the **thermal-aware
/// cost model** (NSS Phase 4, Option C — see
/// `docs/cana/CANA_PHASE_4_NSS_BRIDGE_DESIGN_OPTIONS.md`).
///
/// Wraps the trained [`cjc_cana::LinearCostModel`] in a
/// [`cjc_cana::thermal_cost_model::ThermalAwareCostModel`] backed by
/// [`cjc_cana_nss::NssPressurePredictor`] (Option C, structural-only).
/// Today the NSS predictor returns empty thermal maps so the wrapping
/// is a behavioural no-op — the resulting plan is byte-identical to
/// what the default ranker would produce. When Option A or Option B
/// lands and the NSS predictor starts returning non-empty maps, this
/// is the path along which thermal feedback will reach the ranker.
///
/// Wired through `cjcl run --thermal-aware`. Falls back gracefully:
/// the trained model is the same one validated by §3A.1 and §3A.3,
/// and the empty-map composition is validated by
/// `cjc-cana-nss::tests::thermal_aware_composes_with_empty_predictor_as_noop`.
fn cana_thermal_aware_plan_for(mir: &cjc_mir::MirProgram) -> cjc_mir::optimize::PassPlan {
    let features = cjc_cana::analyze_program(mir).features;
    let report = cjc_cana::thermal_cost_model::rank_thermal_aware(
        cjc_cana::LinearCostModel::trained(),
        cjc_cana_nss::NssPressurePredictor::default(),
        mir,
        &features,
    );
    cjc_cana::pass_ranker::pass_plan_from(&report.sequence)
}

/// Run a full AST program through the optimized MIR pipeline.
///
/// Phase 2 change (2026-06): the pass sequence is now selected by CANA's
/// `PassRanker`. Functions CANA has no opinion on continue to receive the
/// default 6-pass sequence (CF → SR → DCE → CSE → LICM → CF). Enabled
/// by the `--mir-opt` CLI flag.
///
/// # Arguments
///
/// * `program` - The parsed AST program.
/// * `seed`    - Deterministic RNG seed for reproducible execution.
///
/// # Returns
///
/// The final [`Value`] produced by the optimized program. Output is
/// byte-identical to `cjc-eval` (the AST tree-walk interpreter) for every
/// program — verified by the AST/MIR parity gate in `tests/fixtures/`.
pub fn run_program_optimized(program: &cjc_ast::Program, seed: u64) -> MirExecResult {
    let mut ast_lowering = cjc_hir::AstLowering::new();
    let hir = ast_lowering.lower_program(program);

    let mut hir_to_mir = cjc_mir::HirToMir::new();
    let mir = hir_to_mir.lower_program(&hir);

    let plan = cana_plan_for(&mir);
    let mut optimized = cjc_mir::optimize::optimize_program_with_plan(&mir, &plan);
    cjc_mir::escape::annotate_program(&mut optimized);

    let mut executor = MirExecutor::new(seed);
    executor.scan_ast_imports(program);
    executor.exec(&optimized)
}

/// Run a full AST program through the optimized MIR pipeline, returning the executor.
///
/// Same as [`run_program_optimized`] but also returns the [`MirExecutor`]
/// for post-execution inspection of output, GC stats, and arena counts.
///
/// # Arguments
///
/// * `program` - The parsed AST program.
/// * `seed`    - Deterministic RNG seed for reproducible execution.
///
/// # Returns
///
/// A tuple of `(Value, MirExecutor)` on success.
pub fn run_program_optimized_with_executor(
    program: &cjc_ast::Program,
    seed: u64,
) -> Result<(Value, MirExecutor), MirExecError> {
    let mut ast_lowering = cjc_hir::AstLowering::new();
    let hir = ast_lowering.lower_program(program);

    let mut hir_to_mir = cjc_mir::HirToMir::new();
    let mir = hir_to_mir.lower_program(&hir);

    // Phase 2: CANA-driven pass selection (see `run_program_optimized`
    // for the parity contract).
    let plan = cana_plan_for(&mir);
    let mut optimized = cjc_mir::optimize::optimize_program_with_plan(&mir, &plan);
    cjc_mir::escape::annotate_program(&mut optimized);

    let mut executor = MirExecutor::new(seed);
    executor.scan_ast_imports(program);
    let result = executor.exec(&optimized)?;
    Ok((result, executor))
}

/// Run a full AST program through the optimized MIR pipeline using the
/// **thermal-aware** CANA ranker.
///
/// Same as [`run_program_optimized`] but the pass-plan recommendation
/// is sourced from a `ThermalAwareCostModel<LinearCostModel,
/// NssPressurePredictor>` composition (§4B.2 Option C). The thermal
/// predictor currently returns empty maps, so the composed cost model
/// is a behavioural no-op vs the default ranker — output is
/// byte-identical and the §3A.2 PINN AB-test holds. The path is wired
/// now so that future migrations to Option A (synthetic trace) or
/// Option B (real MIR-exec instrumentation) only need to change the
/// internals of `NssPressurePredictor`.
///
/// Wired through `cjcl run --thermal-aware`. The flag implies
/// `--mir-opt` — both produce optimized output, the thermal flag
/// changes the cost model behind that optimization.
///
/// # Arguments
///
/// * `program` - The parsed AST program.
/// * `seed`    - Deterministic RNG seed for reproducible execution.
///
/// # Returns
///
/// The final [`Value`] produced by the optimized program. Output is
/// byte-identical to `cjc-eval` for every program (the AST/MIR parity
/// gate enforces this regardless of which ranker selected the plan).
pub fn run_program_optimized_thermal_aware(program: &cjc_ast::Program, seed: u64) -> MirExecResult {
    let mut ast_lowering = cjc_hir::AstLowering::new();
    let hir = ast_lowering.lower_program(program);

    let mut hir_to_mir = cjc_mir::HirToMir::new();
    let mir = hir_to_mir.lower_program(&hir);

    let plan = cana_thermal_aware_plan_for(&mir);
    let mut optimized = cjc_mir::optimize::optimize_program_with_plan(&mir, &plan);
    cjc_mir::escape::annotate_program(&mut optimized);

    let mut executor = MirExecutor::new(seed);
    executor.scan_ast_imports(program);
    executor.exec(&optimized)
}

/// `run_program_optimized_thermal_aware` variant that also returns the
/// [`MirExecutor`] for post-execution inspection. Mirrors the
/// [`run_program_optimized_with_executor`] / [`run_program_optimized`]
/// pair.
pub fn run_program_optimized_thermal_aware_with_executor(
    program: &cjc_ast::Program,
    seed: u64,
) -> Result<(Value, MirExecutor), MirExecError> {
    let mut ast_lowering = cjc_hir::AstLowering::new();
    let hir = ast_lowering.lower_program(program);

    let mut hir_to_mir = cjc_mir::HirToMir::new();
    let mir = hir_to_mir.lower_program(&hir);

    let plan = cana_thermal_aware_plan_for(&mir);
    let mut optimized = cjc_mir::optimize::optimize_program_with_plan(&mir, &plan);
    cjc_mir::escape::annotate_program(&mut optimized);

    let mut executor = MirExecutor::new(seed);
    executor.scan_ast_imports(program);
    let result = executor.exec(&optimized)?;
    Ok((result, executor))
}

/// Run a full AST program with the **type-checking compile-time gate** enabled.
///
/// This is the production-safe variant. It runs `type_check_program` first and
/// returns `Err(MirExecError::TypeErrors(...))` if there are any type errors
/// (including non-exhaustive matches, type mismatches, or undefined variables).
///
/// Use this when you want compile-time safety enforcement. The standard
/// `run_program` skips the type checker to maintain backward compatibility while
/// the type checker's builtin coverage is still being expanded.
pub fn run_program_type_checked(program: &cjc_ast::Program, seed: u64) -> MirExecResult {
    // Phase 0: Type-check (compile-time safety gate).
    type_check_program(program)?;

    let mut ast_lowering = cjc_hir::AstLowering::new();
    let hir = ast_lowering.lower_program(program);

    let mut hir_to_mir = cjc_mir::HirToMir::new();
    let mut mir = hir_to_mir.lower_program(&hir);
    cjc_mir::escape::annotate_program(&mut mir);

    let mut executor = MirExecutor::new(seed);
    executor.scan_ast_imports(program);
    executor.exec(&mir)
}

/// Run a full AST program through the MIR pipeline with monomorphization and optimization.
///
/// Apply [`cjc_mir::monomorph::monomorphize_program`] to specialize generic
/// functions, then optimize with CF + DCE before execution. This is the
/// most aggressive compilation pipeline.
///
/// # Arguments
///
/// * `program` - The parsed AST program.
/// * `seed`    - Deterministic RNG seed for reproducible execution.
///
/// # Returns
///
/// The final [`Value`] produced by the monomorphized and optimized program.
pub fn run_program_monomorphized(program: &cjc_ast::Program, seed: u64) -> MirExecResult {
    let mut ast_lowering = cjc_hir::AstLowering::new();
    let hir = ast_lowering.lower_program(program);

    let mut hir_to_mir = cjc_mir::HirToMir::new();
    let mir = hir_to_mir.lower_program(&hir);

    // Monomorphize before optimization
    let (monomorphized, _report) = cjc_mir::monomorph::monomorphize_program(&mir);

    let mut optimized = cjc_mir::optimize::optimize_program(&monomorphized);
    cjc_mir::escape::annotate_program(&mut optimized);

    let mut executor = MirExecutor::new(seed);
    executor.scan_ast_imports(program);
    executor.exec(&optimized)
}

/// [`run_program_monomorphized`] variant that returns the [`MirExecutor`]
/// for post-execution inspection (output capture, GC stats). Mirrors the
/// [`run_program_optimized_with_executor`] pair convention.
pub fn run_program_monomorphized_with_executor(
    program: &cjc_ast::Program,
    seed: u64,
) -> Result<(Value, MirExecutor), MirExecError> {
    let mut ast_lowering = cjc_hir::AstLowering::new();
    let hir = ast_lowering.lower_program(program);

    let mut hir_to_mir = cjc_mir::HirToMir::new();
    let mir = hir_to_mir.lower_program(&hir);

    let (monomorphized, _report) = cjc_mir::monomorph::monomorphize_program(&mir);

    let mut optimized = cjc_mir::optimize::optimize_program(&monomorphized);
    cjc_mir::escape::annotate_program(&mut optimized);

    let mut executor = MirExecutor::new(seed);
    executor.scan_ast_imports(program);
    let result = executor.exec(&optimized)?;
    Ok((result, executor))
}

/// [`run_program_monomorphized_with_executor`] with one explicit pass list for every
/// function instead of [`cjc_mir::optimize::DEFAULT_PASS_SEQUENCE`]. For differential
/// tests of optimizer passes (DAPP Phase 4: the `"egraph"` pass against
/// `"strength_reduce"`, ADR-0062).
pub fn run_program_with_passes_with_executor(
    program: &cjc_ast::Program,
    seed: u64,
    passes: &[&str],
) -> Result<(Value, MirExecutor), MirExecError> {
    let mut ast_lowering = cjc_hir::AstLowering::new();
    let hir = ast_lowering.lower_program(program);
    let mut hir_to_mir = cjc_mir::HirToMir::new();
    let mir = hir_to_mir.lower_program(&hir);
    let (monomorphized, _report) = cjc_mir::monomorph::monomorphize_program(&mir);

    let list: Vec<String> = passes.iter().map(|p| p.to_string()).collect();
    let mut plan = cjc_mir::optimize::PassPlan::empty();
    for f in &monomorphized.functions {
        plan = plan.with_function(f.name.clone(), list.clone());
    }
    let mut optimized = cjc_mir::optimize::optimize_program_with_plan(&monomorphized, &plan);
    cjc_mir::escape::annotate_program(&mut optimized);

    let mut executor = MirExecutor::new(seed);
    executor.scan_ast_imports(program);
    let result = executor.exec(&optimized)?;
    Ok((result, executor))
}

/// Run a multi-file CJC program starting from the entry file path.
///
/// This function:
/// 1. Builds the module graph (resolving imports, detecting cycles)
/// 2. Merges all modules into a single MIR program (symbol-prefixed)
/// 3. Runs escape analysis annotation
/// 4. Executes the merged program
///
/// Returns the execution result or an error.
pub fn run_program_with_modules(entry_path: &std::path::Path, seed: u64) -> MirExecResult {
    let graph = cjc_module::build_module_graph(entry_path)
        .map_err(|e| MirExecError::Runtime(format!("module error: {}", e)))?;
    cjc_module::enforce_visibility(&graph).map_err(MirExecError::Runtime)?;

    let resolved = cjc_module::resolve_modules(&graph)
        .map_err(|e| MirExecError::Runtime(format!("module error: {}", e)))?;
    let mut mir = cjc_module::merge_resolved(&graph, &resolved)
        .map_err(|e| MirExecError::Runtime(format!("module merge error: {}", e)))?;

    cjc_mir::escape::annotate_program(&mut mir);

    let mut executor = MirExecutor::new(seed);
    executor.exec(&mir).map_err(|e| explain_module_error(e, &resolved))
}

/// Add [`cjc_module::explain_undefined`]'s note to a runtime error.
fn explain_module_error(e: MirExecError, resolved: &cjc_module::ResolvedModules) -> MirExecError {
    match e {
        MirExecError::Runtime(m) => {
            MirExecError::Runtime(cjc_module::explain_undefined(m, &resolved.private_hints))
        }
        other => other,
    }
}

/// Run a multi-file CJC program and return the executor for inspection.
pub fn run_program_with_modules_executor(
    entry_path: &std::path::Path,
    seed: u64,
) -> Result<(Value, MirExecutor), MirExecError> {
    let graph = cjc_module::build_module_graph(entry_path)
        .map_err(|e| MirExecError::Runtime(format!("module error: {}", e)))?;
    cjc_module::enforce_visibility(&graph).map_err(MirExecError::Runtime)?;

    let resolved = cjc_module::resolve_modules(&graph)
        .map_err(|e| MirExecError::Runtime(format!("module error: {}", e)))?;
    let mut mir = cjc_module::merge_resolved(&graph, &resolved)
        .map_err(|e| MirExecError::Runtime(format!("module merge error: {}", e)))?;

    cjc_mir::escape::annotate_program(&mut mir);

    let mut executor = MirExecutor::new(seed);
    let result = executor
        .exec(&mir)
        .map_err(|e| explain_module_error(e, &resolved))?;
    Ok((result, executor))
}

/// Run NoGC verification on a program's MIR.
/// Returns Ok(()) if clean, or a descriptive error message.
pub fn verify_nogc(program: &cjc_ast::Program) -> Result<(), String> {
    let mut ast_lowering = cjc_hir::AstLowering::new();
    let hir = ast_lowering.lower_program(program);

    let mut hir_to_mir = cjc_mir::HirToMir::new();
    let mir = hir_to_mir.lower_program(&hir);

    match cjc_mir::nogc_verify::verify_nogc(&mir) {
        Ok(()) => Ok(()),
        Err(errors) => {
            let msgs: Vec<String> = errors.iter().map(|e| e.to_string()).collect();
            Err(msgs.join("\n"))
        }
    }
}

/// Lower an AST program to MIR and return it (for inspection).
pub fn lower_to_mir(program: &cjc_ast::Program) -> cjc_mir::MirProgram {
    let mut ast_lowering = cjc_hir::AstLowering::new();
    let hir = ast_lowering.lower_program(program);

    let mut hir_to_mir = cjc_mir::HirToMir::new();
    hir_to_mir.lower_program(&hir)
}

// ---------------------------------------------------------------------------
// CFG Executor — walks basic blocks instead of tree-form MIR
// ---------------------------------------------------------------------------

impl MirExecutor {
    /// Execute a function body using its CFG representation.
    ///
    /// Walks basic blocks, executing CfgStmt instructions and following
    /// Terminator edges until a Return is reached.
    fn exec_cfg_body(&mut self, cfg: &cjc_mir::cfg::MirCfg) -> MirExecResult {
        use cjc_mir::cfg::{CfgStmt, Terminator};

        let mut current_block = cfg.entry;

        loop {
            let block = cfg.block(current_block);

            // Execute all statements in the current block
            for stmt in &block.statements {
                match stmt {
                    CfgStmt::Let { name, init, .. } => {
                        let val = self.eval_expr(init)?;
                        self.define(name, val);
                    }
                    CfgStmt::Expr(expr) => {
                        self.eval_expr(expr)?;
                    }
                }
            }

            // Follow the terminator
            match &block.terminator {
                Terminator::Goto(target) => {
                    current_block = *target;
                }
                Terminator::Branch {
                    cond,
                    then_block,
                    else_block,
                } => {
                    let cond_val = self.eval_expr(cond)?;
                    let cond_bool = match cond_val {
                        Value::Bool(b) => b,
                        other => {
                            return Err(MirExecError::Runtime(format!(
                                "branch condition must be Bool, got {}",
                                other.type_name()
                            )));
                        }
                    };
                    current_block = if cond_bool { *then_block } else { *else_block };
                }
                Terminator::Return(opt_expr) => {
                    return if let Some(expr) = opt_expr {
                        self.eval_expr(expr)
                    } else {
                        Ok(Value::Void)
                    };
                }
                Terminator::Unreachable => {
                    return Err(MirExecError::Runtime("reached unreachable block".into()));
                }
            }
        }
    }
}

/// Run a full AST program through the CFG-based MIR pipeline.
///
/// This is the new execution path that:
/// 1. Lowers AST → HIR → MIR (tree-form)
/// 2. Builds CFG for all functions
/// 3. Executes using the CFG executor (block-walking)
///
/// The result must be identical to `run_program_with_executor`.
pub fn run_program_cfg(
    program: &cjc_ast::Program,
    seed: u64,
) -> Result<(Value, MirExecutor), MirExecError> {
    let mut ast_lowering = cjc_hir::AstLowering::new();
    let hir = ast_lowering.lower_program(program);

    let mut hir_to_mir = cjc_mir::HirToMir::new();
    let mut mir = hir_to_mir.lower_program(&hir);
    cjc_mir::escape::annotate_program(&mut mir);

    // Build CFG for all functions
    mir.build_all_cfgs();

    // Execute using CFG: register functions, then run __main via CFG
    let mut executor = MirExecutor::new(seed);
    executor.scan_ast_imports(program);

    // Register all functions and struct defs
    for func in &mir.functions {
        executor
            .functions
            .insert(func.name.clone(), Rc::new(func.clone()));
    }
    for sd in &mir.struct_defs {
        executor.struct_defs.insert(sd.name.clone(), sd.clone());
    }

    // Find and execute __main via CFG
    let main_fn = executor
        .functions
        .get("__main")
        .ok_or_else(|| MirExecError::Runtime("no __main function".into()))?
        .clone();
    let cfg = main_fn
        .cfg_body
        .as_ref()
        .ok_or_else(|| MirExecError::Runtime("__main has no CFG body".into()))?
        .clone();

    executor.push_scope();
    let result = executor.exec_cfg_body(&cfg)?;
    executor.pop_scope();

    Ok((result, executor))
}

// ---------------------------------------------------------------------------
// Phase 8: DataFrame helper (mirrors cjc-eval's dataframe_to_value)
// ---------------------------------------------------------------------------

/// Convert a `DataFrame` into a `Value::Struct { name: "DataFrame", fields }`.
///
/// Convert a [`cjc_ad::pinn::PinnResult`] into a `Value::Struct`.
fn pinn_result_to_value(struct_name: &str, r: &cjc_ad::pinn::PinnResult) -> Value {
    use std::collections::BTreeMap;
    let mut fields = BTreeMap::new();
    fields.insert(
        "l2_error".into(),
        Value::Float(r.l2_error.unwrap_or(f64::NAN)),
    );
    fields.insert(
        "max_error".into(),
        Value::Float(r.max_error.unwrap_or(f64::NAN)),
    );
    fields.insert("mean_residual".into(), Value::Float(r.mean_residual));
    fields.insert("n_epochs".into(), Value::Int(r.history.len() as i64));
    let loss_arr: Vec<Value> = r
        .history
        .iter()
        .map(|h| Value::Float(h.total_loss))
        .collect();
    fields.insert("loss_history".into(), Value::Array(Rc::new(loss_arr)));
    let params_tensor =
        cjc_runtime::tensor::Tensor::from_vec(r.final_params.clone(), &[r.final_params.len()])
            .unwrap_or_else(|_| cjc_runtime::tensor::Tensor::zeros(&[0]));
    fields.insert("final_params".into(), Value::Tensor(params_tensor));
    Value::Struct {
        name: struct_name.into(),
        fields,
    }
}

/// Column data is stored as `Value::Array` keyed by column name.
/// A special `"__columns"` field stores ordered column names.
/// A special `"__nrows"` field stores the row count.
fn dataframe_to_value(df: DataFrame) -> Value {
    let col_names: Vec<Value> = df
        .column_names()
        .iter()
        .map(|&n| Value::String(Rc::new(n.to_string())))
        .collect();

    let mut fields = std::collections::BTreeMap::new();
    fields.insert("__columns".to_string(), Value::Array(Rc::new(col_names)));
    fields.insert("__nrows".to_string(), Value::Int(df.nrows() as i64));

    for (name, col) in &df.columns {
        let arr: Value = match col {
            Column::Float(v) => Value::Array(Rc::new(v.iter().map(|&x| Value::Float(x)).collect())),
            Column::Int(v) => Value::Array(Rc::new(v.iter().map(|&x| Value::Int(x)).collect())),
            Column::Str(v) => Value::Array(Rc::new(
                v.iter()
                    .map(|s| Value::String(Rc::new(s.clone())))
                    .collect(),
            )),
            Column::Bool(v) => Value::Array(Rc::new(v.iter().map(|&x| Value::Bool(x)).collect())),
            Column::Categorical {
                ref levels,
                ref codes,
            } => Value::Array(Rc::new(
                codes
                    .iter()
                    .map(|&c| {
                        Value::String(Rc::new(levels.get(c as usize).cloned().unwrap_or_default()))
                    })
                    .collect(),
            )),
            Column::CategoricalAdaptive(cc) => Value::Array(Rc::new(
                (0..cc.len())
                    .map(|i| {
                        let s = match cc.get(i) {
                            None => String::new(),
                            Some(b) => String::from_utf8_lossy(b).into_owned(),
                        };
                        Value::String(Rc::new(s))
                    })
                    .collect(),
            )),
            Column::DateTime(v) => {
                Value::Array(Rc::new(v.iter().map(|&x| Value::Int(x)).collect()))
            }
        };
        fields.insert(name.clone(), arr);
    }

    Value::Struct {
        name: "DataFrame".to_string(),
        fields,
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use cjc_ast::*;

    fn span() -> Span {
        Span::dummy()
    }

    fn ident(name: &str) -> Ident {
        Ident::dummy(name)
    }

    fn int_expr(v: i64) -> Expr {
        Expr {
            kind: ExprKind::IntLit(v),
            span: span(),
        }
    }

    fn float_expr(v: f64) -> Expr {
        Expr {
            kind: ExprKind::FloatLit(v),
            span: span(),
        }
    }

    fn bool_expr(v: bool) -> Expr {
        Expr {
            kind: ExprKind::BoolLit(v),
            span: span(),
        }
    }

    fn ident_expr(name: &str) -> Expr {
        Expr {
            kind: ExprKind::Ident(ident(name)),
            span: span(),
        }
    }

    fn binary(op: BinOp, left: Expr, right: Expr) -> Expr {
        Expr {
            kind: ExprKind::Binary {
                op,
                left: Box::new(left),
                right: Box::new(right),
            },
            span: span(),
        }
    }

    fn call(callee: Expr, args: Vec<Expr>) -> Expr {
        let call_args: Vec<CallArg> = args
            .into_iter()
            .map(|value| CallArg {
                name: None,
                value,
                span: span(),
            })
            .collect();
        Expr {
            kind: ExprKind::Call {
                callee: Box::new(callee),
                args: call_args,
            },
            span: span(),
        }
    }

    fn field_expr(object: Expr, name: &str) -> Expr {
        Expr {
            kind: ExprKind::Field {
                object: Box::new(object),
                name: ident(name),
            },
            span: span(),
        }
    }

    fn pipe_expr(left: Expr, right: Expr) -> Expr {
        Expr {
            kind: ExprKind::Pipe {
                left: Box::new(left),
                right: Box::new(right),
            },
            span: span(),
        }
    }

    fn array_expr(elems: Vec<Expr>) -> Expr {
        Expr {
            kind: ExprKind::ArrayLit(elems),
            span: span(),
        }
    }

    fn assign_expr(target: Expr, value: Expr) -> Expr {
        Expr {
            kind: ExprKind::Assign {
                target: Box::new(target),
                value: Box::new(value),
            },
            span: span(),
        }
    }

    fn let_stmt_ast(name: &str, init: Expr) -> Stmt {
        Stmt {
            kind: StmtKind::Let(LetStmt {
                name: ident(name),
                mutable: false,
                ty: None,
                init: Box::new(init),
            }),
            span: span(),
        }
    }

    fn let_mut_stmt(name: &str, init: Expr) -> Stmt {
        Stmt {
            kind: StmtKind::Let(LetStmt {
                name: ident(name),
                mutable: true,
                ty: None,
                init: Box::new(init),
            }),
            span: span(),
        }
    }

    fn expr_stmt(expr: Expr) -> Stmt {
        Stmt {
            kind: StmtKind::Expr(expr),
            span: span(),
        }
    }

    fn return_stmt(expr: Option<Expr>) -> Stmt {
        Stmt {
            kind: StmtKind::Return(expr),
            span: span(),
        }
    }

    fn dummy_type_expr() -> TypeExpr {
        TypeExpr {
            kind: TypeExprKind::Named {
                name: ident("i64"),
                args: vec![],
            },
            span: span(),
        }
    }

    fn make_param(name: &str) -> Param {
        Param {
            name: ident(name),
            ty: dummy_type_expr(),
            default: None,
            is_variadic: false,
            span: span(),
        }
    }

    fn make_fn_decl(name: &str, params: Vec<&str>, body: Block) -> Decl {
        Decl {
            kind: DeclKind::Fn(FnDecl {
                name: ident(name),
                type_params: vec![],
                params: params.into_iter().map(make_param).collect(),
                return_type: None,
                body,
                is_nogc: false,
                effect_annotation: None,
                decorators: vec![],
                vis: cjc_ast::Visibility::Private,
            }),
            span: span(),
        }
    }

    fn make_block(stmts: Vec<Stmt>, expr: Option<Expr>) -> Block {
        Block {
            stmts,
            expr: expr.map(Box::new),
            span: span(),
        }
    }

    #[test]
    fn test_mir_pipeline_arithmetic() {
        let program = Program {
            declarations: vec![make_fn_decl(
                "main",
                vec![],
                make_block(vec![], Some(binary(BinOp::Add, int_expr(2), int_expr(3)))),
            )],
        };
        let result = run_program(&program, 0).unwrap();
        assert!(matches!(result, Value::Int(5)));
    }

    #[test]
    fn test_mir_pipeline_function_call() {
        let program = Program {
            declarations: vec![
                make_fn_decl(
                    "add",
                    vec!["a", "b"],
                    make_block(
                        vec![],
                        Some(binary(BinOp::Add, ident_expr("a"), ident_expr("b"))),
                    ),
                ),
                make_fn_decl(
                    "main",
                    vec![],
                    make_block(
                        vec![],
                        Some(call(ident_expr("add"), vec![int_expr(3), int_expr(4)])),
                    ),
                ),
            ],
        };
        let result = run_program(&program, 0).unwrap();
        assert!(matches!(result, Value::Int(7)));
    }

    #[test]
    fn test_mir_pipeline_while_loop() {
        let program = Program {
            declarations: vec![make_fn_decl(
                "main",
                vec![],
                make_block(
                    vec![
                        let_mut_stmt("i", int_expr(0)),
                        let_mut_stmt("sum", int_expr(0)),
                        Stmt {
                            kind: StmtKind::While(WhileStmt {
                                condition: binary(BinOp::Lt, ident_expr("i"), int_expr(5)),
                                body: make_block(
                                    vec![
                                        expr_stmt(assign_expr(
                                            ident_expr("sum"),
                                            binary(BinOp::Add, ident_expr("sum"), ident_expr("i")),
                                        )),
                                        expr_stmt(assign_expr(
                                            ident_expr("i"),
                                            binary(BinOp::Add, ident_expr("i"), int_expr(1)),
                                        )),
                                    ],
                                    None,
                                ),
                            }),
                            span: span(),
                        },
                    ],
                    Some(ident_expr("sum")),
                ),
            )],
        };
        let result = run_program(&program, 0).unwrap();
        assert!(matches!(result, Value::Int(10)));
    }

    #[test]
    fn test_mir_pipeline_pipe_desugaring() {
        let program = Program {
            declarations: vec![
                make_fn_decl(
                    "double",
                    vec!["x"],
                    make_block(
                        vec![],
                        Some(binary(BinOp::Mul, ident_expr("x"), int_expr(2))),
                    ),
                ),
                make_fn_decl(
                    "main",
                    vec![],
                    make_block(
                        vec![],
                        Some(pipe_expr(int_expr(5), call(ident_expr("double"), vec![]))),
                    ),
                ),
            ],
        };
        let result = run_program(&program, 0).unwrap();
        assert!(matches!(result, Value::Int(10)));
    }

    #[test]
    fn test_mir_pipeline_tensor_operations() {
        let program = Program {
            declarations: vec![make_fn_decl(
                "main",
                vec![],
                make_block(
                    vec![let_stmt_ast(
                        "t",
                        call(
                            field_expr(ident_expr("Tensor"), "zeros"),
                            vec![array_expr(vec![int_expr(2), int_expr(3)])],
                        ),
                    )],
                    Some(call(
                        field_expr(ident_expr("Tensor"), "zeros"),
                        vec![array_expr(vec![int_expr(2), int_expr(3)])],
                    )),
                ),
            )],
        };
        let result = run_program(&program, 0).unwrap();
        match &result {
            Value::Tensor(t) => {
                assert_eq!(t.shape(), &[2, 3]);
                assert_eq!(t.len(), 6);
            }
            _ => panic!("expected Tensor"),
        }
    }

    #[test]
    fn test_mir_pipeline_recursive_factorial() {
        let fact_body = make_block(
            vec![
                Stmt {
                    kind: StmtKind::If(IfStmt {
                        condition: binary(BinOp::Le, ident_expr("n"), int_expr(1)),
                        then_block: make_block(vec![return_stmt(Some(int_expr(1)))], None),
                        else_branch: None,
                    }),
                    span: span(),
                },
                return_stmt(Some(binary(
                    BinOp::Mul,
                    ident_expr("n"),
                    call(
                        ident_expr("factorial"),
                        vec![binary(BinOp::Sub, ident_expr("n"), int_expr(1))],
                    ),
                ))),
            ],
            None,
        );

        let program = Program {
            declarations: vec![
                make_fn_decl("factorial", vec!["n"], fact_body),
                make_fn_decl(
                    "main",
                    vec![],
                    make_block(
                        vec![],
                        Some(call(ident_expr("factorial"), vec![int_expr(5)])),
                    ),
                ),
            ],
        };
        let result = run_program(&program, 0).unwrap();
        assert!(matches!(result, Value::Int(120)));
    }

    #[test]
    fn test_mir_pipeline_if_else() {
        let program = Program {
            declarations: vec![make_fn_decl(
                "main",
                vec![],
                make_block(
                    vec![Stmt {
                        kind: StmtKind::If(IfStmt {
                            condition: bool_expr(false),
                            then_block: make_block(vec![], Some(int_expr(1))),
                            else_branch: Some(ElseBranch::Else(make_block(
                                vec![],
                                Some(int_expr(2)),
                            ))),
                        }),
                        span: span(),
                    }],
                    None,
                ),
            )],
        };
        let result = run_program(&program, 0).unwrap();
        assert!(matches!(result, Value::Int(2)));
    }

    #[test]
    fn test_mir_pipeline_print_output() {
        let program = Program {
            declarations: vec![make_fn_decl(
                "main",
                vec![],
                make_block(
                    vec![expr_stmt(call(
                        ident_expr("print"),
                        vec![Expr {
                            kind: ExprKind::StringLit("hello world".to_string()),
                            span: span(),
                        }],
                    ))],
                    None,
                ),
            )],
        };
        let (_, executor) = run_program_with_executor(&program, 0).unwrap();
        assert_eq!(executor.output, vec!["hello world"]);
    }

    // -----------------------------------------------------------------
    // Tier-0 perf (T0-b Stage 3) frame fast-path tests
    // -----------------------------------------------------------------
    //
    // These tests pin the runtime contracts for the slot-resolved
    // frame: parameters land in slots 0..n, lets land at slot_counter,
    // VarLocal reads see the frame, and nested calls don't collide.

    /// Helper: build a user-defined function `fn name(params...) {
    /// body }`, plus a `main` that calls it and returns the result.
    fn fn_calling_main(callee: Decl, call_args: Vec<Expr>) -> Program {
        Program {
            declarations: vec![
                callee.clone(),
                make_fn_decl(
                    "main",
                    vec![],
                    make_block(
                        vec![],
                        Some(call(
                            ident_expr(if let DeclKind::Fn(f) = &callee.kind {
                                &f.name.name
                            } else {
                                panic!("expected Fn")
                            }),
                            call_args,
                        )),
                    ),
                ),
            ],
        }
    }

    #[test]
    fn t0b_stage3_params_route_through_frame() {
        // fn add3(a, b, c) { a + b + c }
        // main: add3(10, 20, 30) -> 60
        let add3 = make_fn_decl(
            "add3",
            vec!["a", "b", "c"],
            make_block(
                vec![],
                Some(binary(
                    BinOp::Add,
                    binary(BinOp::Add, ident_expr("a"), ident_expr("b")),
                    ident_expr("c"),
                )),
            ),
        );
        let program = fn_calling_main(add3, vec![int_expr(10), int_expr(20), int_expr(30)]);
        let result = run_program(&program, 0).unwrap();
        assert!(matches!(result, Value::Int(60)));
    }

    #[test]
    fn t0b_stage3_let_writes_frame_slot() {
        // fn compute(x) { let y = x + 1; let z = y * 2; z }
        // main: compute(5) -> 12
        let compute = make_fn_decl(
            "compute",
            vec!["x"],
            make_block(
                vec![
                    let_stmt_ast("y", binary(BinOp::Add, ident_expr("x"), int_expr(1))),
                    let_stmt_ast("z", binary(BinOp::Mul, ident_expr("y"), int_expr(2))),
                ],
                Some(ident_expr("z")),
            ),
        );
        let program = fn_calling_main(compute, vec![int_expr(5)]);
        let result = run_program(&program, 0).unwrap();
        assert!(matches!(result, Value::Int(12)));
    }

    #[test]
    fn t0b_stage3_shadowing_in_let_rhs_reads_outer() {
        // fn f(x) { let x = x + 100; x }   // RHS x is outer (param)
        // main: f(7) -> 107
        let f = make_fn_decl(
            "f",
            vec!["x"],
            make_block(
                vec![let_stmt_ast(
                    "x",
                    binary(BinOp::Add, ident_expr("x"), int_expr(100)),
                )],
                Some(ident_expr("x")),
            ),
        );
        let program = fn_calling_main(f, vec![int_expr(7)]);
        let result = run_program(&program, 0).unwrap();
        assert!(matches!(result, Value::Int(107)));
    }

    #[test]
    fn t0b_stage3_nested_calls_dont_collide_in_frame() {
        // fn inner(a) { a + 1 }
        // fn outer(x) { inner(x) + inner(x + 10) }
        // main: outer(1) -> (1+1) + (11+1) = 2 + 12 = 14
        //
        // Verifies that `inner`'s frame base differs from `outer`'s,
        // so the param slot 0 in `inner` doesn't overwrite `outer`'s.
        let inner = make_fn_decl(
            "inner",
            vec!["a"],
            make_block(
                vec![],
                Some(binary(BinOp::Add, ident_expr("a"), int_expr(1))),
            ),
        );
        let outer = make_fn_decl(
            "outer",
            vec!["x"],
            make_block(
                vec![],
                Some(binary(
                    BinOp::Add,
                    call(ident_expr("inner"), vec![ident_expr("x")]),
                    call(
                        ident_expr("inner"),
                        vec![binary(BinOp::Add, ident_expr("x"), int_expr(10))],
                    ),
                )),
            ),
        );
        let main_decl = make_fn_decl(
            "main",
            vec![],
            make_block(vec![], Some(call(ident_expr("outer"), vec![int_expr(1)]))),
        );
        let program = Program {
            declarations: vec![inner, outer, main_decl],
        };
        let result = run_program(&program, 0).unwrap();
        assert!(matches!(result, Value::Int(14)));
    }

    #[test]
    fn t0b_stage3_recursive_call_grows_frame() {
        // fn fact(n) { if n <= 1 { 1 } else { n * fact(n - 1) } }
        // main: fact(5) -> 120
        //
        // Every recursive call pushes a fresh `n` slot onto the frame.
        // Slot bases must increment so each recursion level sees its
        // own `n`. (Note: this is NOT a tail call -- the multiplication
        // wraps the recursion -- so the TCO trampoline doesn't fire.)
        let fact = make_fn_decl(
            "fact",
            vec!["n"],
            make_block(
                vec![Stmt {
                    kind: StmtKind::If(IfStmt {
                        condition: binary(BinOp::Le, ident_expr("n"), int_expr(1)),
                        then_block: make_block(vec![return_stmt(Some(int_expr(1)))], None),
                        else_branch: None,
                    }),
                    span: span(),
                }],
                Some(binary(
                    BinOp::Mul,
                    ident_expr("n"),
                    call(
                        ident_expr("fact"),
                        vec![binary(BinOp::Sub, ident_expr("n"), int_expr(1))],
                    ),
                )),
            ),
        );
        let program = fn_calling_main(fact, vec![int_expr(5)]);
        let result = run_program(&program, 0).unwrap();
        assert!(matches!(result, Value::Int(120)));
    }

    #[test]
    fn t0b_stage3_tail_call_unwinds_frame() {
        // fn count_down(n) { if n == 0 { 0 } else { return count_down(n - 1); } }
        // main: count_down(100) -> 0
        //
        // Tail call: the TCO trampoline should reset the frame on each
        // iteration so frame doesn't grow unbounded for large `n`.
        let count_down = make_fn_decl(
            "count_down",
            vec!["n"],
            make_block(
                vec![Stmt {
                    kind: StmtKind::If(IfStmt {
                        condition: binary(BinOp::Eq, ident_expr("n"), int_expr(0)),
                        then_block: make_block(vec![return_stmt(Some(int_expr(0)))], None),
                        else_branch: None,
                    }),
                    span: span(),
                }],
                Some(call(
                    ident_expr("count_down"),
                    vec![binary(BinOp::Sub, ident_expr("n"), int_expr(1))],
                )),
            ),
        );
        let program = fn_calling_main(count_down, vec![int_expr(100)]);
        let (result, executor) = run_program_with_executor(&program, 0).unwrap();
        assert!(matches!(result, Value::Int(0)));
        // Critical: the frame must be fully unwound on return -- if
        // TCO doesn't pop, this stack-of-stacks would have grown to
        // hundreds of usize entries.
        assert!(
            executor.frame.is_empty(),
            "frame should be empty after the program returns, got len={}",
            executor.frame.len()
        );
        assert!(
            executor.frame_stack.is_empty(),
            "frame_stack should be empty after the program returns, got len={}",
            executor.frame_stack.len()
        );
    }

    #[test]
    fn t0b_stage3_mutable_assign_writes_frame() {
        // fn f(x) { let mut y = x; y = y + 100; y }
        // main: f(7) -> 107
        // Tests that `Assign { target: VarLocal{slot}, ... }` writes
        // through to the frame slot, not just the name binding.
        let f = make_fn_decl(
            "f",
            vec!["x"],
            make_block(
                vec![
                    let_mut_stmt("y", ident_expr("x")),
                    expr_stmt(Expr {
                        kind: ExprKind::Assign {
                            target: Box::new(ident_expr("y")),
                            value: Box::new(binary(BinOp::Add, ident_expr("y"), int_expr(100))),
                        },
                        span: span(),
                    }),
                ],
                Some(ident_expr("y")),
            ),
        );
        let program = fn_calling_main(f, vec![int_expr(7)]);
        let result = run_program(&program, 0).unwrap();
        assert!(matches!(result, Value::Int(107)));
    }

    // -----------------------------------------------------------------
    // Tier-0 perf (T0-b Stage 4) end-to-end runtime tests
    // -----------------------------------------------------------------
    //
    // These tests exercise the runtime contract: closure bodies use
    // the slot-resolved frame fast-path, and match arm pattern
    // bindings write to frame[base+slot] in addition to the name
    // chain.
    //
    // Match-via-AST is awkward because the AST doesn't have a
    // dedicated match-statement constructor surfaced in these helpers;
    // we trust the cjc-mir lib tests to pin the MIR-level invariants
    // and exercise the executor pattern-matcher only through the
    // existing match-using integration tests + the chess_rl_v2 suite
    // (which uses match heavily for board state).

    #[test]
    fn t0b_stage4_recursive_call_through_frame() {
        // Already verified that `fact(5) = 120` works under Stage 3.
        // Re-run under Stage 4 to confirm match-free / closure-free
        // paths are unchanged.
        let fact = make_fn_decl(
            "fact",
            vec!["n"],
            make_block(
                vec![Stmt {
                    kind: StmtKind::If(IfStmt {
                        condition: binary(BinOp::Le, ident_expr("n"), int_expr(1)),
                        then_block: make_block(vec![return_stmt(Some(int_expr(1)))], None),
                        else_branch: None,
                    }),
                    span: span(),
                }],
                Some(binary(
                    BinOp::Mul,
                    ident_expr("n"),
                    call(
                        ident_expr("fact"),
                        vec![binary(BinOp::Sub, ident_expr("n"), int_expr(1))],
                    ),
                )),
            ),
        );
        let main_decl = make_fn_decl(
            "main",
            vec![],
            make_block(vec![], Some(call(ident_expr("fact"), vec![int_expr(6)]))),
        );
        let program = Program {
            declarations: vec![fact, main_decl],
        };
        let result = run_program(&program, 0).unwrap();
        assert!(matches!(result, Value::Int(720)));
    }

    #[test]
    fn t0b_stage3_main_does_not_push_frame() {
        // __main has local_count=0 in Stage 2/3 (not slot-resolved).
        // Top-level let should NOT push a frame.
        let program = Program {
            declarations: vec![make_fn_decl(
                "main",
                vec![],
                make_block(vec![let_stmt_ast("x", int_expr(42))], Some(ident_expr("x"))),
            )],
        };
        let (result, executor) = run_program_with_executor(&program, 0).unwrap();
        assert!(matches!(result, Value::Int(42)));
        // frame_stack remains empty because no user fn was called.
        // (`main` is wrapped through `__main` but neither is slot-
        // resolved in Stage 3.) The frame may have grown internally
        // and shrunk back to empty -- we check the resting state.
        assert_eq!(
            executor.frame_stack.len(),
            0,
            "frame_stack should be empty at end of execution"
        );
    }
}

/// Rebuild a `DataFrame` from a Struct-encoded representation for the TidyView layer.
fn rebuild_dataframe_from_struct(
    fields: &std::collections::BTreeMap<String, Value>,
) -> Result<DataFrame, MirExecError> {
    let col_names: Vec<String> = match fields.get("__columns") {
        Some(Value::Array(arr)) => arr
            .iter()
            .filter_map(|v| {
                if let Value::String(s) = v {
                    Some(s.as_ref().clone())
                } else {
                    None
                }
            })
            .collect(),
        _ => {
            // fallback: use all non-meta keys
            fields
                .keys()
                .filter(|k| !k.starts_with("__"))
                .cloned()
                .collect()
        }
    };
    let mut df_cols: Vec<(String, Column)> = Vec::new();
    for name in &col_names {
        let arr_val = fields.get(name).ok_or_else(|| {
            MirExecError::Runtime(format!("column '{}' not found in DataFrame struct", name))
        })?;
        let col = value_array_to_column(arr_val, name)?;
        df_cols.push((name.clone(), col));
    }
    DataFrame::from_columns(df_cols)
        .map_err(|e| MirExecError::Runtime(format!("DataFrame rebuild: {e}")))
}

/// Convert a `Value::Array` to a `Column`, inferring the type from the first element.
fn value_array_to_column(v: &Value, col_name: &str) -> Result<Column, MirExecError> {
    match v {
        Value::Array(arr) => {
            if arr.is_empty() {
                return Ok(Column::Float(vec![]));
            }
            match &arr[0] {
                Value::Float(_) | Value::Int(_) => {
                    // An all-integer column stays one, as in `cjc-eval`.
                    let ints: Option<Vec<i64>> = arr
                        .iter()
                        .map(|v| if let Value::Int(i) = v { Some(*i) } else { None })
                        .collect();
                    if let Some(ints) = ints {
                        return Ok(Column::Int(ints));
                    }
                    let mut floats = Vec::with_capacity(arr.len());
                    for v in arr.iter() {
                        match v {
                            Value::Float(f) => floats.push(*f),
                            Value::Int(i) => floats.push(*i as f64),
                            _ => {
                                return Err(MirExecError::Runtime(format!(
                                    "column '{}' has mixed types",
                                    col_name
                                )))
                            }
                        }
                    }
                    Ok(Column::Float(floats))
                }
                Value::String(_) => {
                    let strs: Vec<String> = arr
                        .iter()
                        .map(|v| match v {
                            Value::String(s) => Ok(s.as_ref().clone()),
                            _ => Err(MirExecError::Runtime(format!(
                                "column '{}' has mixed types",
                                col_name
                            ))),
                        })
                        .collect::<Result<Vec<_>, _>>()?;
                    Ok(Column::Str(strs))
                }
                Value::Bool(_) => {
                    let bools: Vec<bool> = arr
                        .iter()
                        .map(|v| match v {
                            Value::Bool(b) => Ok(*b),
                            _ => Err(MirExecError::Runtime(format!(
                                "column '{}' has mixed types",
                                col_name
                            ))),
                        })
                        .collect::<Result<Vec<_>, _>>()?;
                    Ok(Column::Bool(bools))
                }
                _ => Err(MirExecError::Runtime(format!(
                    "unsupported column type for '{}'",
                    col_name
                ))),
            }
        }
        _ => Err(MirExecError::Runtime(format!(
            "column '{}' must be an array",
            col_name
        ))),
    }
}
