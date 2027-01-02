//! CJC Tree-Walk Interpreter (v1 executor).
//!
//! This crate provides the AST tree-walk interpreter for CJC programs.
//! It evaluates a [`cjc_ast::Program`] by recursively walking the AST nodes.
//!
//! # Supported features
//!
//! - Arithmetic on integers, floats, booleans, and tensors
//! - User-defined functions with lexical scoping and closures
//! - Structs, records, enums (value types) and field access
//! - Built-in functions: `print`, `Tensor` constructors, `matmul`, `Buffer.alloc`
//! - Pipe operator (`|>`)
//! - If/else, while loops, for loops, early return, break, continue
//! - Match expressions with structural destructuring
//! - Reproducible RNG via [`cjc_repro::Rng`] (deterministic seed threading)
//! - DataFrame / tidy DSL operations via [`cjc_data`]
//! - Snap memoization cache for pure-function results
//!
//! # Parity requirement
//!
//! Every program must produce **bit-identical** results whether executed by this
//! tree-walk interpreter or by the MIR register-machine executor
//! ([`cjc_mir_exec`]). This is enforced by parity gate tests (G-1 / G-2).
//!
//! # Entry points
//!
//! - [`Interpreter::new`] + [`Interpreter::exec`] for single-file programs.
//! - [`run_program_with_modules_eval`] for multi-file module programs.

use cjc_repro::dmath::DetMath;
use std::borrow::Cow;
use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::rc::Rc;
use std::time::Instant;

use cjc_ast::{
    BinOp, Block, CallArg, Decl, DeclKind, ElseBranch, Expr, ExprKind, FnDecl, ForIter, ForStmt,
    IfStmt, LetStmt, MatchArm, Program, Stmt, StmtKind, StructDecl, TraitDecl, UnaryOp, WhileStmt,
};
use cjc_data::{Column, CsvConfig, CsvReader, DataFrame, StreamingCsvProcessor, TidyView};
use cjc_data::tidy_dispatch;
use cjc_repro::Rng;
use cjc_runtime::place::{self, Path, PlaceError, Step};
use cjc_runtime::value::shown_name;
use cjc_types::declared;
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

/// The scopes that a running function sees: its own from `own` on, then the first `top`, which were
/// there when the top level called a function. Those in between belong to its callers.
#[derive(Debug, Clone, Copy)]
struct CallScopes {
    top: usize,
    own: usize,
}

/// A variable, and the type of floats that it is declared to have.
#[derive(Debug, Clone)]
struct Variable {
    value: Value,
    float: Option<declared::FloatType>,
}

type Scope = BTreeMap<String, Variable>;

/// The type of floats that `ty` is, if it is one.
fn float_of(ty: &cjc_ast::TypeExpr) -> Option<declared::FloatType> {
    match &ty.kind {
        cjc_ast::TypeExprKind::Named { name, args } if args.is_empty() => declared::float_type(&name.name),
        _ => None,
    }
}

#[cold]
fn int_overflow() -> EvalError {
    EvalError::Coded(cjc_diag::ErrorCode::E8006, cjc_repro::dmath::INT_OVERFLOW.to_string())
}

fn int_or_overflow(result: Option<i64>) -> EvalResult {
    result.map(Value::Int).ok_or_else(int_overflow)
}

/// The error if `value` is a whole number and `float` says that it must be a float.
fn check_float(value: &Value, float: impl FnOnce() -> Option<String>) -> Result<(), EvalError> {
    if let Value::Int(n) = value {
        if let Some(what) = float() {
            return Err(EvalError::Runtime(declared::not_a_float(*n, &what)));
        }
    }
    Ok(())
}

/// The scopes that running code sees, the innermost first.
fn visible_mut(
    scopes: &mut [Scope],
    call: Option<CallScopes>,
) -> impl Iterator<Item = &mut Scope> {
    let CallScopes { top, own } = call.unwrap_or(CallScopes { top: 0, own: 0 });
    let (below, own) = scopes.split_at_mut(own);
    own.iter_mut().rev().chain(below[..top].iter_mut().rev())
}

/// Runtime errors produced by the tree-walk interpreter.
///
/// Includes control-flow signals ([`EvalError::Return`], [`EvalError::Break`],
/// [`EvalError::Continue`]) that are caught internally by function and loop
/// boundaries, as well as genuine runtime failures ([`EvalError::Runtime`]
/// for legacy lossy-string errors, and [`EvalError::Coded`] for typed
/// errors that carry a stable [`cjc_diag::ErrorCode`] for telemetry,
/// pattern-matching, and pedagogy-hint auto-discovery).
#[derive(Debug)]
pub enum EvalError {
    /// A `return` statement was executed. The interpreter unwinds the call
    /// stack until a function boundary catches this variant.
    Return(Value),

    /// A `break` statement was executed. Caught by the innermost loop.
    Break,

    /// A `continue` statement was executed. Caught by the innermost loop.
    Continue,

    /// A call in tail position. Caught by the function boundary, which then runs `name` in place
    /// of the current function, so the stack does not grow.
    TailCall { name: String, args: Vec<Value> },

    /// A runtime error with a human-readable message but no stable code.
    /// Use [`EvalError::Coded`] for new error sites when a matching
    /// [`cjc_diag::ErrorCode`] exists -- it enables stable test assertions
    /// and auto-attaches the pedagogy discovery hint on display.
    Runtime(String),

    /// A runtime error carrying a stable typed code plus a human message.
    /// On [`Display`], renders as `runtime error [EXXXX]: msg`, with an
    /// auto-appended `hint: for the full explanation: cjcl explain EXXXX`
    /// footer when the code has a written explanation. This is the
    /// migration target for the lossy-string [`EvalError::Runtime`].
    Coded(cjc_diag::ErrorCode, String),

    /// An error propagated from the runtime crate.
    RuntimeError(cjc_runtime::RuntimeError),
}

impl fmt::Display for EvalError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            EvalError::Return(_) => write!(f, "uncaught return"),
            EvalError::TailCall { name, .. } => {
                write!(f, "internal: uncaught tail call to `{name}`")
            }
            EvalError::Break => write!(f, "break outside of loop"),
            EvalError::Continue => write!(f, "continue outside of loop"),
            EvalError::Runtime(msg) => write!(f, "runtime error: {msg}"),
            EvalError::Coded(code, msg) => {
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
            EvalError::RuntimeError(e) => write!(f, "runtime error: {e}"),
        }
    }
}

impl std::error::Error for EvalError {}

impl From<cjc_runtime::RuntimeError> for EvalError {
    fn from(e: cjc_runtime::RuntimeError) -> Self {
        EvalError::RuntimeError(e)
    }
}

/// Result type alias for interpreter operations.
///
/// Returns a [`Value`] on success or an [`EvalError`] on failure. Control-flow
/// signals (`Return`, `Break`, `Continue`) propagate as `Err` variants and are
/// caught at function and loop boundaries.
pub type EvalResult = Result<Value, EvalError>;

// ---------------------------------------------------------------------------
// Interpreter
// ---------------------------------------------------------------------------

/// Tree-walk interpreter for CJC programs (v1 executor).
///
/// Walk the AST directly, evaluating expressions and executing statements in
/// a scope-stack environment. This is the reference executor that the MIR
/// executor ([`cjc_mir_exec::MirExecutor`]) must match bit-for-bit on every
/// program+seed pair (parity gate G-1 / G-2).
///
/// # Determinism
///
/// All random state is threaded through a [`cjc_repro::Rng`] (SplitMix64)
/// seeded at construction time. Floating-point reductions use Kahan or
/// binned accumulators. Collections use [`BTreeMap`] / [`BTreeSet`] to
/// guarantee deterministic iteration order.
///
/// # Usage
///
/// ```ignore
/// let mut interp = Interpreter::new(42);
/// let result = interp.exec(&program)?;
/// ```
pub struct Interpreter {
    /// User-defined functions indexed by name.
    functions: BTreeMap<String, FnDecl>,

    /// User-defined struct declarations indexed by name.
    struct_defs: BTreeMap<String, cjc_ast::StructDecl>,

    /// Maps variant name → enum name for variant resolution.
    variant_to_enum: BTreeMap<String, String>,

    /// The buffer of [`Self::take_qualified`], kept between calls.
    qualified: String,

    /// Scope stack. The last entry is the innermost scope.
    scopes: Vec<Scope>,

    /// GC heap for class instances.
    pub gc_heap: GcHeap,

    /// Deterministic RNG for reproducibility.
    pub rng: Rng,

    /// Captured print output (for testing).
    pub output: Vec<String>,

    /// High-resolution clock epoch for `clock()` builtin.
    start_time: Instant,

    /// Number of GC collections triggered so far.
    pub gc_collections: u64,

    /// Names of record types (immutable value types).
    record_names: BTreeSet<String>,

    /// Snap memoization cache: SHA-256 hash of (fn_name, args) → cached result.
    memo_cache: BTreeMap<[u8; 32], Value>,
    /// Function calls active now, and the most allowed; the next one is `E8003`.
    call_depth: usize,
    max_call_depth: usize,
    /// The scopes that the running function sees; `None` at the top level, which sees all.
    call_scopes: Option<CallScopes>,

    /// Libraries enabled via `import <lib>` declarations.
    libraries_enabled: BTreeSet<String>,

    /// Trait definitions indexed by name, for validating impl blocks.
    trait_defs: BTreeMap<String, TraitDecl>,
}

/// What `run_function` must do for a decorated function once its result is known.
struct DecoratedCall {
    /// `@trace`: the function's name.
    traced_name: Option<String>,
    /// `@memoize`: where to store the result. `None` if an argument cannot be part of a key.
    memo_key: Option<[u8; 32]>,
}

impl Interpreter {
    /// Create a new interpreter with the given deterministic RNG seed.
    ///
    /// The seed is forwarded to [`cjc_repro::Rng::seeded`] and determines all
    /// pseudo-random behavior (e.g. `rand()`, `categorical_sample`). Two
    /// interpreters created with the same seed will produce bit-identical
    /// output for the same program.
    ///
    /// # Arguments
    ///
    /// * `seed` - A 64-bit seed for the deterministic SplitMix64 RNG.
    pub fn new(seed: u64) -> Self {
        let mut variant_to_enum = BTreeMap::new();
        // Register prelude variant names
        variant_to_enum.insert("Some".into(), "Option".into());
        variant_to_enum.insert("None".into(), "Option".into());
        variant_to_enum.insert("Ok".into(), "Result".into());
        variant_to_enum.insert("Err".into(), "Result".into());

        Self {
            functions: BTreeMap::new(),
            struct_defs: BTreeMap::new(),
            variant_to_enum,
            qualified: String::new(),
            scopes: vec![BTreeMap::new()],
            gc_heap: GcHeap::new(1024),
            rng: Rng::seeded(seed),
            output: Vec::new(),
            start_time: Instant::now(),
            gc_collections: 0,
            record_names: BTreeSet::new(),
            memo_cache: BTreeMap::new(),
            call_depth: 0,
            call_scopes: None,
            max_call_depth: cjc_runtime::call_stack::MAX_CALL_DEPTH,
            libraries_enabled: BTreeSet::new(),
            trait_defs: BTreeMap::new(),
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
    /// is overwritten. Variables in outer scopes are not affected (use
    /// [`Interpreter::assign`](Self) for mutation of existing bindings).
    ///
    /// # Arguments
    ///
    /// * `name` - Variable name.
    /// * `val`  - Value to bind.
    pub fn define(&mut self, name: &str, val: Value) {
        self.define_variable(name, val, None);
    }

    fn define_variable(&mut self, name: &str, value: Value, float: Option<declared::FloatType>) {
        if let Some(scope) = self.scopes.last_mut() {
            scope.insert(name.to_string(), Variable { value, float });
        }
    }

    /// `let name: ty = value`
    fn define_declared(&mut self, name: &str, value: Value, ty: Option<&cjc_ast::TypeExpr>) -> Result<(), EvalError> {
        let float = ty.and_then(float_of);
        check_float(&value, || float.map(|ty| declared::variable(name, ty)))?;
        self.define_variable(name, value, float);
        Ok(())
    }

    /// Return all variable bindings visible in the current scope stack.
    /// Each entry is (name, type_tag, value_preview). Ordered by name (BTreeMap).
    pub fn list_bindings(&self) -> Vec<(String, String, String)> {
        let mut seen = std::collections::BTreeMap::new();
        // Walk from innermost to outermost; first wins (shadowing)
        for scope in self.scopes.iter().rev() {
            for (name, Variable { value: val, .. }) in scope {
                seen.entry(name.clone()).or_insert_with(|| {
                    let ty = val.type_name().to_string();
                    let preview = format!("{}", val);
                    // Truncate long previews
                    let preview = if preview.len() > 60 {
                        format!("{}...", &preview[..57])
                    } else {
                        preview
                    };
                    (ty, preview)
                });
            }
        }
        seen.into_iter().map(|(name, (ty, preview))| (name, ty, preview)).collect()
    }

    /// Return the names of all user-defined functions.
    pub fn list_functions(&self) -> Vec<&str> {
        self.functions.keys().map(|s| s.as_str()).collect()
    }

    /// Return the names of all user-defined structs.
    pub fn list_structs(&self) -> Vec<&str> {
        self.struct_defs.keys().map(|s| s.as_str()).collect()
    }

    fn lookup(&self, name: &str) -> Option<&Value> {
        let CallScopes { top, own } = self.call_scopes.unwrap_or(CallScopes { top: 0, own: 0 });
        let mut scopes = self.scopes[own..].iter().rev().chain(self.scopes[..top].iter().rev());
        scopes.find_map(|scope| scope.get(name)).map(|variable| &variable.value)
    }

    fn assign(&mut self, name: &str, val: Value) -> Result<(), EvalError> {
        for scope in visible_mut(&mut self.scopes, self.call_scopes) {
            if let Some(variable) = scope.get_mut(name) {
                check_float(&val, || variable.float.map(|ty| declared::variable(name, ty)))?;
                variable.value = val;
                return Ok(());
            }
        }
        Err(EvalError::Runtime(format!(
            "assignment to undefined variable `{name}`"
        )))
    }

    /// Mutable access to the binding `assign(name, ..)` would write.
    fn lookup_mut(&mut self, name: &str) -> Option<&mut Value> {
        visible_mut(&mut self.scopes, self.call_scopes).find_map(|scope| scope.get_mut(name)).map(|v| &mut v.value)
    }

    // -- Move on last use (ADR-0048) ------------------------------------------

    /// Fast path for `x = f(..., x, ...)` where `f` is an owned-argument
    /// builtin (`cjc_runtime::builtins::OWNED_ARG_BUILTINS`) and `x` is a
    /// variable passed exactly once as a bare argument.
    ///
    /// All arguments are evaluated left to right, as in an ordinary call, so
    /// the argument vector holds a second handle on `x`'s array. If `x` still
    /// holds that array afterwards, its own handle is dropped (leaving
    /// `Void`), so the builtin holds the only reference and its
    /// `Rc::make_mut` mutates in place. If a later argument assigned or wrote
    /// `x`, the call uses the array `x` held in its argument position, and
    /// `x` keeps its new value until the result is assigned.
    ///
    /// The placeholder is never observable:
    /// - no user code runs between the take and the write-back (owned-arg
    ///   builtins are stateless and never call back into the program);
    /// - on success the result is assigned to `x`;
    /// - on failure the argument is restored to the binding before the
    ///   error propagates (`dispatch_builtin_owned` leaves `args`
    ///   untouched on `Err`).
    ///
    /// Returns `None` when the pattern doesn't apply. Nothing has been
    /// evaluated in that case, and the caller takes the ordinary path.
    /// Semantics are identical to `cjc-mir-exec`'s `try_assign_move`.
    fn try_assign_move(&mut self, target: &Expr, value: &Expr) -> Option<EvalResult> {
        let ExprKind::Ident(dst) = &target.kind else { return None };
        let ExprKind::Call { callee, args } = &value.kind else { return None };
        let ExprKind::Ident(callee_id) = &callee.kind else { return None };
        let fname = callee_id.name.as_str();
        // Must resolve to the shared builtin exactly as `eval_call` would:
        // no user fn or variant constructor shadowing it, and (to stay
        // conservative) no local binding of the same name.
        if !cjc_runtime::builtins::is_owned_arg_builtin(fname)
            || self.functions.contains_key(fname)
            || self.variant_to_enum.contains_key(fname)
            || self.lookup(fname).is_some()
        {
            return None;
        }
        let name = dst.name.as_str();
        let mut bare = args
            .iter()
            .enumerate()
            .filter(|(_, a)| matches!(&a.value.kind, ExprKind::Ident(id) if id.name == name));
        let (pos, _) = bare.next()?;
        if bare.next().is_some() || self.lookup(name).is_none() {
            return None;
        }

        let mut vals: Vec<Value> = Vec::with_capacity(args.len());
        for arg in args {
            match self.eval_expr(&arg.value) {
                Ok(v) => vals.push(v),
                Err(e) => return Some(Err(e)),
            }
        }
        // Drop the binding's handle, unless a later argument gave `x` another value.
        let moved = match self.lookup_mut(name) {
            Some(binding) if cjc_runtime::builtins::is_same_array(binding, &vals[pos]) => {
                *binding = Value::Void;
                true
            }
            _ => false,
        };

        match cjc_runtime::builtins::dispatch_builtin_owned(fname, &mut vals) {
            Ok(Some(result)) => Some(self.assign(name, result).map(|()| Value::Void)),
            outcome => {
                // Restore before propagating so the binding is intact.
                if moved {
                    if let Some(binding) = self.lookup_mut(name) {
                        *binding = std::mem::replace(&mut vals[pos], Value::Void);
                    }
                }
                Some(Err(EvalError::Runtime(match outcome {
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
    /// assign `t`. A failed write leaves `t` unchanged.
    ///
    /// Returns `None`, having evaluated nothing, when the pattern does not apply. The same as
    /// `cjc-mir-exec`'s `try_tensor_set`.
    fn try_tensor_set(&mut self, target: &Expr, value: &Expr) -> Option<EvalResult> {
        let ExprKind::Ident(dst) = &target.kind else { return None };
        let ExprKind::Call { callee, args } = &value.kind else { return None };
        let ExprKind::Field { object, name } = &callee.kind else { return None };
        let ExprKind::Ident(obj) = &object.kind else { return None };
        // `eval_call` prefers a function called `<var>.set`; leave that, and any receiver that
        // is not a tensor, to it.
        if name.name != "set"
            || obj.name != dst.name
            || !matches!(self.lookup(&dst.name), Some(Value::Tensor(_)))
            || self.functions.contains_key(&format!("{}.set", dst.name))
        {
            return None;
        }
        Some(self.tensor_set(target, object, &dst.name, args))
    }

    fn tensor_set(&mut self, target: &Expr, object: &Expr, var: &str, args: &[CallArg]) -> EvalResult {
        let args = args.iter().map(|a| self.eval_expr(&a.value)).collect::<Result<Vec<_>, _>>()?;
        if let Some(Value::Tensor(_)) = self.lookup(var) {
            let (indices, val) = self.tensor_set_args(&args)?;
            if let Some(Value::Tensor(t)) = self.lookup_mut(var) {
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

    // -- Lambda free-variable analysis (lexical capture) --------------------
    //
    // These mirror the closure-conversion analysis cjc-hir performs for
    // cjc-mir-exec (`collect_var_refs` / `collect_var_refs_stmt` /
    // `collect_var_refs_block` in cjc-hir::lower_expr). They are ported here
    // verbatim so the AST tree-walker captures the same set of free variables
    // the MIR pipeline does — keeping the two executors at parity for
    // escaping closures. Kept private and self-contained so cjc-eval does not
    // take a dependency on the HIR/MIR pipeline crates.

    /// Collect every `Ident` reference reachable from `expr`, in source order
    /// (with duplicates). Descends into nested-lambda *bodies* (a nested
    /// lambda referencing an outer variable still references it) but performs
    /// no scope bookkeeping — the caller filters params/locals afterward.
    fn collect_var_refs(expr: &cjc_ast::Expr, out: &mut Vec<String>) {
        match &expr.kind {
            cjc_ast::ExprKind::Ident(id) => out.push(id.name.clone()),
            cjc_ast::ExprKind::Binary { left, right, .. } => {
                Self::collect_var_refs(left, out);
                Self::collect_var_refs(right, out);
            }
            cjc_ast::ExprKind::Unary { operand, .. } => {
                Self::collect_var_refs(operand, out);
            }
            cjc_ast::ExprKind::Call { callee, args } => {
                Self::collect_var_refs(callee, out);
                for a in args {
                    Self::collect_var_refs(&a.value, out);
                }
            }
            cjc_ast::ExprKind::Field { object, .. } => {
                Self::collect_var_refs(object, out);
            }
            cjc_ast::ExprKind::Index { object, index } => {
                Self::collect_var_refs(object, out);
                Self::collect_var_refs(index, out);
            }
            cjc_ast::ExprKind::MultiIndex { object, indices } => {
                Self::collect_var_refs(object, out);
                for i in indices {
                    Self::collect_var_refs(i, out);
                }
            }
            cjc_ast::ExprKind::Assign { target, value } => {
                Self::collect_var_refs(target, out);
                Self::collect_var_refs(value, out);
            }
            cjc_ast::ExprKind::Pipe { left, right } => {
                Self::collect_var_refs(left, out);
                Self::collect_var_refs(right, out);
            }
            cjc_ast::ExprKind::Block(block) => {
                for stmt in &block.stmts {
                    Self::collect_var_refs_stmt(stmt, out);
                }
                if let Some(e) = &block.expr {
                    Self::collect_var_refs(e, out);
                }
            }
            cjc_ast::ExprKind::StructLit { fields, .. } => {
                for f in fields {
                    Self::collect_var_refs(&f.value, out);
                }
            }
            cjc_ast::ExprKind::ArrayLit(elems) => {
                for e in elems {
                    Self::collect_var_refs(e, out);
                }
            }
            cjc_ast::ExprKind::Lambda { body, .. } => {
                // Descend into the nested lambda body to find references to
                // *this* lambda's scope; the nested lambda performs its own
                // capture analysis when it is itself evaluated.
                Self::collect_var_refs(body, out);
            }
            cjc_ast::ExprKind::Match { scrutinee, arms } => {
                Self::collect_var_refs(scrutinee, out);
                for arm in arms {
                    Self::collect_var_refs(&arm.body, out);
                }
            }
            cjc_ast::ExprKind::TupleLit(elems) => {
                for e in elems {
                    Self::collect_var_refs(e, out);
                }
            }
            cjc_ast::ExprKind::FStringLit(segments) => {
                for (_lit, interp) in segments {
                    if let Some(e) = interp {
                        Self::collect_var_refs(e, out);
                    }
                }
            }
            cjc_ast::ExprKind::IntLit(_)
            | cjc_ast::ExprKind::FloatLit(_)
            | cjc_ast::ExprKind::StringLit(_)
            | cjc_ast::ExprKind::ByteStringLit(_)
            | cjc_ast::ExprKind::ByteCharLit(_)
            | cjc_ast::ExprKind::RawStringLit(_)
            | cjc_ast::ExprKind::RawByteStringLit(_)
            | cjc_ast::ExprKind::RegexLit { .. }
            | cjc_ast::ExprKind::BoolLit(_)
            | cjc_ast::ExprKind::NaLit
            | cjc_ast::ExprKind::Col(_) => {}
            cjc_ast::ExprKind::TensorLit { rows } => {
                for row in rows {
                    for expr in row {
                        Self::collect_var_refs(expr, out);
                    }
                }
            }
            cjc_ast::ExprKind::Try(inner) => {
                Self::collect_var_refs(inner, out);
            }
            cjc_ast::ExprKind::VariantLit { fields, .. } => {
                for f in fields {
                    Self::collect_var_refs(f, out);
                }
            }
            cjc_ast::ExprKind::CompoundAssign { target, value, .. } => {
                Self::collect_var_refs(target, out);
                Self::collect_var_refs(value, out);
            }
            cjc_ast::ExprKind::Cast { expr, .. } => {
                Self::collect_var_refs(expr, out);
            }
            cjc_ast::ExprKind::IfExpr { condition, then_block, else_branch } => {
                Self::collect_var_refs(condition, out);
                for stmt in &then_block.stmts {
                    Self::collect_var_refs_stmt(stmt, out);
                }
                if let Some(e) = &then_block.expr {
                    Self::collect_var_refs(e, out);
                }
                if let Some(eb) = else_branch {
                    match eb {
                        cjc_ast::ElseBranch::ElseIf(elif) => {
                            Self::collect_var_refs(&cjc_ast::Expr {
                                kind: cjc_ast::ExprKind::IfExpr {
                                    condition: Box::new(elif.condition.clone()),
                                    then_block: elif.then_block.clone(),
                                    else_branch: elif.else_branch.clone(),
                                },
                                span: elif.condition.span.clone(),
                            }, out);
                        }
                        cjc_ast::ElseBranch::Else(block) => {
                            for stmt in &block.stmts {
                                Self::collect_var_refs_stmt(stmt, out);
                            }
                            if let Some(e) = &block.expr {
                                Self::collect_var_refs(e, out);
                            }
                        }
                    }
                }
            }
        }
    }

    fn collect_var_refs_stmt(stmt: &cjc_ast::Stmt, out: &mut Vec<String>) {
        match &stmt.kind {
            cjc_ast::StmtKind::Let(l) => {
                Self::collect_var_refs(&l.init, out);
            }
            cjc_ast::StmtKind::Expr(e) => {
                Self::collect_var_refs(e, out);
            }
            cjc_ast::StmtKind::Return(e) => {
                if let Some(e) = e {
                    Self::collect_var_refs(e, out);
                }
            }
            cjc_ast::StmtKind::If(if_stmt) => {
                Self::collect_var_refs(&if_stmt.condition, out);
                Self::collect_var_refs_block(&if_stmt.then_block, out);
                if let Some(ref else_branch) = if_stmt.else_branch {
                    match else_branch {
                        cjc_ast::ElseBranch::ElseIf(elif) => {
                            Self::collect_var_refs(&elif.condition, out);
                            Self::collect_var_refs_block(&elif.then_block, out);
                        }
                        cjc_ast::ElseBranch::Else(block) => {
                            Self::collect_var_refs_block(block, out);
                        }
                    }
                }
            }
            cjc_ast::StmtKind::While(w) => {
                Self::collect_var_refs(&w.condition, out);
                Self::collect_var_refs_block(&w.body, out);
            }
            cjc_ast::StmtKind::For(f) => {
                match &f.iter {
                    cjc_ast::ForIter::Range { start, end } => {
                        Self::collect_var_refs(start, out);
                        Self::collect_var_refs(end, out);
                    }
                    cjc_ast::ForIter::Expr(expr) => {
                        Self::collect_var_refs(expr, out);
                    }
                }
                Self::collect_var_refs_block(&f.body, out);
            }
            cjc_ast::StmtKind::NoGcBlock(block) => {
                Self::collect_var_refs_block(block, out);
            }
            cjc_ast::StmtKind::Break | cjc_ast::StmtKind::Continue => {}
        }
    }

    fn collect_var_refs_block(block: &cjc_ast::Block, out: &mut Vec<String>) {
        for stmt in &block.stmts {
            Self::collect_var_refs_stmt(stmt, out);
        }
        if let Some(e) = &block.expr {
            Self::collect_var_refs(e, out);
        }
    }

    // -- Program execution --------------------------------------------------

    /// Execute a full [`Program`] AST.
    ///
    /// Performs two passes over the top-level declarations:
    ///
    /// 1. **Registration pass** -- register all function, struct, enum, record,
    ///    trait, and impl declarations so they are available during execution.
    /// 2. **Execution pass** -- evaluate top-level `let`, `const`, and
    ///    statement declarations in source order.
    ///
    /// After both passes, if a user-defined `main()` function exists it is
    /// called and its return value becomes the program result. Otherwise the
    /// value of the last top-level statement is returned.
    ///
    /// # Arguments
    ///
    /// * `program` - The parsed AST program to execute.
    ///
    /// # Returns
    ///
    /// The final [`Value`] produced by the program, or an [`EvalError`] if a
    /// runtime error occurs.
    ///
    /// # Errors
    ///
    /// Returns [`EvalError::Runtime`] on type mismatches, undefined variables,
    /// division by zero, or other runtime failures.
    pub fn exec(&mut self, program: &Program) -> EvalResult {
        // Scan imports to enable libraries.
        self.libraries_enabled.clear();
        for decl in &program.declarations {
            if let DeclKind::Import(imp) = &decl.kind {
                if let Some(first) = imp.path.first() {
                    self.libraries_enabled.insert(first.name.clone());
                }
            }
        }

        self.exec_declarations(program)
    }

    /// Execute a program with the libraries that are enabled already.
    fn exec_declarations(&mut self, program: &Program) -> EvalResult {
        // First pass: register all function and struct declarations.
        for decl in &program.declarations {
            self.register_decl(decl);
        }

        // Second pass: execute top-level let bindings and statements.
        let mut last = Value::Void;
        for decl in &program.declarations {
            match &decl.kind {
                DeclKind::Let(let_stmt) => {
                    self.exec_let(let_stmt)?;
                }
                DeclKind::Stmt(stmt) => {
                    last = self.exec_stmt(stmt)?;
                }
                DeclKind::Const(c) => {
                    // P2-3: Evaluate const initializer and bind as immutable.
                    let val = self.eval_expr(&c.value)?;
                    self.define_declared(&c.name.name, val, Some(&c.ty))?;
                }
                DeclKind::Fn(_) | DeclKind::Struct(_) | DeclKind::Class(_)
                | DeclKind::Record(_)
                | DeclKind::Trait(_) | DeclKind::Impl(_) | DeclKind::Import(_)
                | DeclKind::Enum(_) => {
                    // Already registered or not needed at runtime.
                }
            }
        }

        // If there is a `main` function, call it.
        if self.functions.contains_key("main") {
            last = self.call_function("main", &[])?;
        }

        Ok(last)
    }

    /// Execute a dependency module: register declarations and run top-level
    /// let/const/stmt bindings. Does NOT call `main()` and does NOT change
    /// `libraries_enabled`.
    ///
    /// Used by `run_program_with_modules_eval` to load dependency modules
    /// into the interpreter scope before executing the entry module.
    pub fn exec_module(&mut self, program: &Program) -> EvalResult {
        // Register all function, struct, enum, record, impl declarations.
        for decl in &program.declarations {
            self.register_decl(decl);
        }

        // Execute top-level let/const/stmt declarations.
        let mut last = Value::Void;
        for decl in &program.declarations {
            match &decl.kind {
                DeclKind::Let(let_stmt) => {
                    self.exec_let(let_stmt)?;
                }
                DeclKind::Stmt(stmt) => {
                    last = self.exec_stmt(stmt)?;
                }
                DeclKind::Const(c) => {
                    let val = self.eval_expr(&c.value)?;
                    self.define_declared(&c.name.name, val, Some(&c.ty))?;
                }
                _ => { /* already registered or not needed */ }
            }
        }

        Ok(last)
    }

    fn register_decl(&mut self, decl: &Decl) {
        // A new definition may change what a memoized function returns.
        if matches!(decl.kind, DeclKind::Fn(_) | DeclKind::Impl(_)) {
            self.memo_cache.clear();
        }
        match &decl.kind {
            DeclKind::Fn(f) => {
                self.functions.insert(f.name.name.clone(), f.clone());
            }
            DeclKind::Struct(s) => {
                self.struct_defs.insert(s.name.name.clone(), s.clone());
            }
            DeclKind::Record(r) => {
                // Records are registered like structs; immutability is enforced
                // by the type checker (E0160) and at runtime via is_record flag.
                self.struct_defs.insert(
                    r.name.name.clone(),
                    StructDecl {
                        name: r.name.clone(),
                        type_params: r.type_params.clone(),
                        fields: r.fields.clone(),
                        vis: r.vis,
                    },
                );
                self.record_names.insert(r.name.name.clone());
            }
            DeclKind::Trait(trait_decl) => {
                self.trait_defs.insert(trait_decl.name.name.clone(), trait_decl.clone());
            }
            DeclKind::Impl(impl_decl) => {
                // Register methods with qualified names: `TypeName.method_name`
                let type_name = match &impl_decl.target.kind {
                    cjc_ast::TypeExprKind::Named { name, .. } => name.name.clone(),
                    _ => return,
                };
                for method in &impl_decl.methods {
                    let qualified = format!("{}.{}", type_name, method.name.name);
                    self.functions.insert(qualified, method.clone());
                }
                // If this is a trait impl, validate all required methods are present.
                if let Some(ref trait_ref) = impl_decl.trait_ref {
                    if let cjc_ast::TypeExprKind::Named { name: trait_name, .. } = &trait_ref.kind {
                        if let Some(trait_def) = self.trait_defs.get(&trait_name.name) {
                            let impl_method_names: BTreeSet<String> = impl_decl.methods.iter()
                                .map(|m| m.name.name.clone())
                                .collect();
                            for required in &trait_def.methods {
                                if !impl_method_names.contains(&required.name.name) {
                                    // Note: This is a soft warning for now; a type checker
                                    // should catch this earlier. We still register what we have.
                                    eprintln!(
                                        "warning: impl {} for {} is missing required method `{}`",
                                        trait_name.name, type_name, required.name.name
                                    );
                                }
                            }
                        }
                    }
                }
            }
            DeclKind::Enum(e) => {
                for v in &e.variants {
                    self.variant_to_enum
                        .insert(v.name.name.clone(), e.name.name.clone());
                }
            }
            _ => {}
        }
    }

    // -- Statement execution ------------------------------------------------

    //
    // `tail`: the value computed here becomes the enclosing function's return value, so a call to a
    // user function may be handed to `run_function` as `EvalError::TailCall`. The rules are those
    // of cjc-mir-exec's `exec_body_in`; both executors must agree, or a program could reach the
    // recursion limit in only one of them.

    fn exec_block(&mut self, block: &Block) -> EvalResult {
        self.exec_block_in(block, false)
    }

    fn exec_block_in(&mut self, block: &Block, tail: bool) -> EvalResult {
        self.push_scope();
        let result = self.exec_block_inner(block, tail);
        self.pop_scope();
        result
    }

    fn exec_block_inner(&mut self, block: &Block, tail: bool) -> EvalResult {
        let mut last = Value::Void;
        let n = block.stmts.len();
        for (i, stmt) in block.stmts.iter().enumerate() {
            last = self.exec_stmt_in(stmt, tail && block.expr.is_none() && i + 1 == n)?;
        }
        match &block.expr {
            Some(expr) if tail => self.eval_expr_in_tail(expr),
            Some(expr) => self.eval_expr(expr),
            None => Ok(last),
        }
    }

    /// Evaluate an expression in tail position: `if`, `match` and blocks pass it on to their
    /// branches.
    fn eval_expr_in_tail(&mut self, expr: &Expr) -> EvalResult {
        match &expr.kind {
            ExprKind::Block(block) => self.exec_block_in(block, true),
            ExprKind::Match { scrutinee, arms } => self.eval_match(scrutinee, arms, true),
            ExprKind::IfExpr { condition, then_block, else_branch } => {
                self.eval_if(condition, then_block, else_branch.as_ref(), true)
            }
            _ => self.eval_or_tail_call(expr),
        }
    }

    /// If `expr` is a call to a user function by name, evaluate its arguments and return
    /// [`EvalError::TailCall`]. Otherwise evaluate it. `a |> f(b)` is the call `f(a, b)`.
    fn eval_or_tail_call(&mut self, expr: &Expr) -> EvalResult {
        let (piped, callee, rest): (Option<&Expr>, &Expr, &[CallArg]) = match &expr.kind {
            ExprKind::Call { callee, args } => (None, callee, args),
            ExprKind::Pipe { left, right } => match &right.kind {
                ExprKind::Call { callee, args } => (Some(left), callee, args),
                _ => (Some(left), right, &[]),
            },
            _ => return self.eval_expr(expr),
        };
        let ExprKind::Ident(id) = &callee.kind else { return self.eval_expr(expr) };
        // At depth 0 no function boundary would catch the signal.
        if self.call_depth == 0
            || !self.functions.contains_key(&id.name)
            || self.variant_to_enum.contains_key(&id.name)
        {
            return self.eval_expr(expr);
        }
        let args = piped
            .into_iter()
            .chain(rest.iter().map(|a| &a.value))
            .map(|a| self.eval_expr(a))
            .collect::<Result<Vec<_>, _>>()?;
        Err(EvalError::TailCall { name: id.name.clone(), args })
    }

    fn exec_stmt(&mut self, stmt: &Stmt) -> EvalResult {
        self.exec_stmt_in(stmt, false)
    }

    fn exec_stmt_in(&mut self, stmt: &Stmt, tail: bool) -> EvalResult {
        match &stmt.kind {
            StmtKind::Let(let_stmt) => {
                self.exec_let(let_stmt)?;
                Ok(Value::Void)
            }
            StmtKind::Expr(expr) => {
                self.eval_expr(expr)?;
                Ok(Value::Void)
            }
            StmtKind::Return(opt_expr) => {
                let val = match opt_expr {
                    Some(expr) => self.eval_or_tail_call(expr)?,
                    None => Value::Void,
                };
                Err(EvalError::Return(val))
            }
            StmtKind::Break => Err(EvalError::Break),
            StmtKind::Continue => Err(EvalError::Continue),
            StmtKind::If(if_stmt) => self.exec_if_in(if_stmt, tail),
            StmtKind::While(while_stmt) => self.exec_while(while_stmt),
            StmtKind::For(for_stmt) => self.exec_for(for_stmt),
            StmtKind::NoGcBlock(block) => {
                // NoGc enforcement is done by the type checker; at runtime,
                // just execute the block normally.
                self.exec_block_in(block, tail)
            }
        }
    }

    fn exec_let(&mut self, let_stmt: &LetStmt) -> Result<(), EvalError> {
        let val = self.eval_expr(&let_stmt.init)?;
        self.define_declared(&let_stmt.name.name, val, let_stmt.ty.as_ref())
    }

    /// Execute an if/else-if/else statement.
    ///
    /// Evaluate the condition expression and execute the matching branch. If no
    /// branch matches and there is no `else`, return [`Value::Void`].
    ///
    /// # Arguments
    ///
    /// * `if_stmt` - The [`IfStmt`] AST node containing the condition,
    ///   then-block, and optional else branch.
    ///
    /// # Errors
    ///
    /// Returns [`EvalError::Runtime`] if the condition does not evaluate to a
    /// boolean.
    pub fn exec_if(&mut self, if_stmt: &IfStmt) -> EvalResult {
        self.exec_if_in(if_stmt, false)
    }

    fn exec_if_in(&mut self, if_stmt: &IfStmt, tail: bool) -> EvalResult {
        self.eval_if(&if_stmt.condition, &if_stmt.then_block, if_stmt.else_branch.as_ref(), tail)
    }

    fn eval_if(
        &mut self,
        condition: &Expr,
        then_block: &Block,
        else_branch: Option<&ElseBranch>,
        tail: bool,
    ) -> EvalResult {
        let cond = self.eval_expr(condition)?;
        let cond_bool = match cond {
            Value::Bool(b) => b,
            other => {
                return Err(EvalError::Runtime(format!(
                    "if condition must be Bool, got {}",
                    other.type_name()
                )));
            }
        };

        if cond_bool {
            self.exec_block_in(then_block, tail)
        } else {
            match else_branch {
                Some(ElseBranch::ElseIf(elif)) => self.exec_if_in(elif, tail),
                Some(ElseBranch::Else(block)) => self.exec_block_in(block, tail),
                None => Ok(Value::Void),
            }
        }
    }

    fn eval_match(&mut self, scrutinee: &Expr, arms: &[MatchArm], tail: bool) -> EvalResult {
        let scrut_val = self.eval_expr(scrutinee)?;
        for arm in arms {
            if let Some(bindings) = Self::match_pattern(&self.variant_to_enum, &arm.pattern, &scrut_val) {
                self.push_scope();
                for (name, val) in bindings {
                    self.define(&name, val);
                }
                let result = if tail {
                    self.eval_expr_in_tail(&arm.body)
                } else {
                    self.eval_expr(&arm.body)
                };
                self.pop_scope();
                return result;
            }
        }
        Err(EvalError::Runtime(
            "non-exhaustive match: no arm matched".to_string(),
        ))
    }

    fn exec_while(&mut self, while_stmt: &WhileStmt) -> EvalResult {
        loop {
            let cond = self.eval_expr(&while_stmt.condition)?;
            let cond_bool = match cond {
                Value::Bool(b) => b,
                other => {
                    return Err(EvalError::Runtime(format!(
                        "while condition must be Bool, got {}",
                        other.type_name()
                    )));
                }
            };
            if !cond_bool {
                break;
            }
            match self.exec_block(&while_stmt.body) {
                Ok(_) => {}
                Err(EvalError::Break) => break,
                Err(EvalError::Continue) => continue,
                Err(e) => return Err(e),
            }
        }
        Ok(Value::Void)
    }

    fn exec_for(&mut self, for_stmt: &ForStmt) -> EvalResult {
        match &for_stmt.iter {
            ForIter::Range { start, end } => {
                let start_val = self.eval_expr(start)?;
                let end_val = self.eval_expr(end)?;
                let start_int = match start_val {
                    Value::Int(v) => v,
                    other => {
                        return Err(EvalError::Runtime(format!(
                            "for range start must be Int, got {}",
                            other.type_name()
                        )));
                    }
                };
                let end_int = match end_val {
                    Value::Int(v) => v,
                    other => {
                        return Err(EvalError::Runtime(format!(
                            "for range end must be Int, got {}",
                            other.type_name()
                        )));
                    }
                };
                let mut i = start_int;
                while i < end_int {
                    self.push_scope();
                    self.define(&for_stmt.ident.name, Value::Int(i));
                    match self.exec_block(&for_stmt.body) {
                        Ok(_) => {}
                        Err(EvalError::Break) => {
                            self.pop_scope();
                            break;
                        }
                        Err(EvalError::Continue) => {
                            self.pop_scope();
                            i += 1;
                            continue;
                        }
                        Err(e) => {
                            self.pop_scope();
                            return Err(e);
                        }
                    }
                    self.pop_scope();
                    i += 1;
                }
                Ok(Value::Void)
            }
            ForIter::Expr(expr) => {
                let collection = self.eval_expr(expr)?;
                cjc_runtime::builtins::for_len(&collection).map_err(EvalError::Runtime)?;
                let items: Vec<Value> = match &collection {
                    Value::Array(arr) => (**arr).clone(),
                    Value::Tensor(t) => t.to_vec().into_iter().map(Value::Float).collect(),
                    other => unreachable!("`for_len` accepted {}", other.type_name()),
                };
                for item in items {
                    self.push_scope();
                    self.define(&for_stmt.ident.name, item);
                    match self.exec_block(&for_stmt.body) {
                        Ok(_) => {}
                        Err(EvalError::Break) => {
                            self.pop_scope();
                            break;
                        }
                        Err(EvalError::Continue) => {
                            self.pop_scope();
                            continue;
                        }
                        Err(e) => {
                            self.pop_scope();
                            return Err(e);
                        }
                    }
                    self.pop_scope();
                }
                Ok(Value::Void)
            }
        }
    }

    // -- Expression evaluation ----------------------------------------------

    /// Evaluate a single AST expression and return its [`Value`].
    ///
    /// This is the core dispatch for expression evaluation. It handles all
    /// [`ExprKind`] variants including literals, binary/unary ops, variable
    /// lookups, function calls, field access, indexing, match expressions,
    /// closures, tensor literals, and more.
    ///
    /// Built-in function calls are dispatched via
    /// [`cjc_runtime::builtins`] to ensure parity with the MIR executor.
    ///
    /// # Arguments
    ///
    /// * `expr` - The AST expression to evaluate.
    ///
    /// # Returns
    ///
    /// The resulting [`Value`], or an [`EvalError`] on failure.
    pub fn eval_expr(&mut self, expr: &Expr) -> EvalResult {
        match &expr.kind {
            ExprKind::IntLit(v) => Ok(Value::Int(*v)),
            ExprKind::FloatLit(v) => Ok(Value::Float(*v)),
            ExprKind::StringLit(s) => Ok(Value::String(Rc::new(s.clone()))),
            ExprKind::ByteStringLit(bytes) => Ok(Value::ByteSlice(Rc::new(bytes.clone()))),
            ExprKind::ByteCharLit(b) => Ok(Value::U8(*b)),
            ExprKind::RawStringLit(s) => Ok(Value::String(Rc::new(s.clone()))),
            ExprKind::RawByteStringLit(bytes) => Ok(Value::ByteSlice(Rc::new(bytes.clone()))),
            ExprKind::FStringLit(segments) => {
                // P2-5: Evaluate each interpolated expression and concat into a String.
                let mut result = String::new();
                for (lit, interp) in segments {
                    result.push_str(lit);
                    if let Some(e) = interp {
                        let val = self.eval_expr(e)?;
                        result.push_str(&format!("{val}"));
                    }
                }
                Ok(Value::String(Rc::new(result)))
            }
            ExprKind::RegexLit { pattern, flags } => Ok(Value::Regex { pattern: pattern.clone(), flags: flags.clone() }),
            ExprKind::TensorLit { rows } => {
                // Evaluate all elements, flatten to f64 vec, infer shape
                let n_rows = rows.len();
                if n_rows == 0 {
                    return Ok(Value::Tensor(Tensor::from_vec(vec![], &[0])?));
                }
                let n_cols = rows[0].len();
                let mut data = Vec::with_capacity(n_rows * n_cols);
                for row in rows {
                    if n_rows > 1 && row.len() != n_cols {
                        return Err(EvalError::Runtime(format!(
                            "tensor literal: row length mismatch, expected {} but got {}",
                            n_cols, row.len()
                        )));
                    }
                    for expr in row {
                        let val = self.eval_expr(expr)?;
                        match val {
                            Value::Float(f) => data.push(f),
                            Value::Int(i) => data.push(i as f64),
                            _ => return Err(EvalError::Runtime(
                                "tensor literal elements must be numbers".to_string(),
                            )),
                        }
                    }
                }
                let shape = if n_rows == 1 {
                    vec![n_cols]
                } else {
                    vec![n_rows, n_cols]
                };
                Ok(Value::Tensor(Tensor::from_vec(data, &shape)?))
            }
            ExprKind::BoolLit(b) => Ok(Value::Bool(*b)),
            ExprKind::NaLit => Ok(Value::Na),

            ExprKind::Ident(id) => {
                // First check if it's a local variable
                if let Some(val) = self.lookup(&id.name) {
                    return Ok(val.clone());
                }
                // Check if it's a unit variant (like None)
                if let Some(enum_name) = self.variant_to_enum.get(&id.name).cloned() {
                    return Ok(Value::Enum {
                        enum_name,
                        variant: id.name.clone(),
                        fields: vec![],
                    });
                }
                // Check if it's a named function (function-as-value)
                if let Some(fn_decl) = self.functions.get(&id.name) {
                    return Ok(Value::Fn(cjc_runtime::FnValue {
                        name: id.name.clone(),
                        arity: fn_decl.params.len(),
                        body_id: 0,
                    }));
                }
                Err(EvalError::Runtime(format!(
                    "undefined variable `{}`",
                    id.name
                )))
            }

            ExprKind::Binary { op, left, right } => self.eval_binary(*op, left, right),
            ExprKind::Unary { op, operand } => self.eval_unary(*op, operand),
            ExprKind::Call { callee, args } => self.eval_call(callee, args),
            ExprKind::Field { object, name } => self.eval_field(object, &name.name),
            ExprKind::Index { object, index } => self.eval_index(object, index),
            ExprKind::MultiIndex { object, indices } => self.eval_multi_index(object, indices),

            ExprKind::Assign { target, value } => {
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

            ExprKind::Pipe { left, right } => self.eval_pipe(left, right),
            ExprKind::Block(block) => self.exec_block(block),

            ExprKind::StructLit { name, fields } => {
                let mut field_map = BTreeMap::new();
                for fi in fields {
                    let val = self.eval_expr(&fi.value)?;
                    check_float(&val, || {
                        let ty = Self::float_field(&self.struct_defs, &name.name, &fi.name.name)?;
                        Some(declared::field(&name.name, &fi.name.name, ty))
                    })?;
                    field_map.insert(fi.name.name.clone(), val);
                }
                Ok(Value::Struct {
                    name: name.name.clone(),
                    fields: field_map,
                })
            }

            ExprKind::ArrayLit(elems) => {
                let mut vals = Vec::with_capacity(elems.len());
                for e in elems {
                    vals.push(self.eval_expr(e)?);
                }
                Ok(Value::Array(Rc::new(vals)))
            }

            // The parser writes a call if the program defines `col`. In the REPL, an earlier line can.
            ExprKind::Col(name) if self.functions.contains_key("col") => {
                self.eval_expr(&ExprKind::col_call(name, expr.span))
            }

            ExprKind::Col(name) => {
                // Build a proper DExpr struct so that downstream tidy dispatch
                // correctly resolves the column name without any prefix.
                Ok(tidy_dispatch::build_col_expr(name))
            }

            ExprKind::Lambda { params, body } => {
                // Lexical capture (closure conversion). Lift the lambda to a
                // named function whose parameter list is
                // `[captured vars..., explicit params...]`, and snapshot the
                // captured variables' *current* values into a `Value::Closure`
                // env. This mirrors the closure conversion cjc-hir performs for
                // cjc-mir-exec (`HirExprKind::Closure` + `MirExprKind::MakeClosure`),
                // so an escaping closure observes the bindings live at its
                // creation site, not at its call site — keeping the two
                // executors at parity.
                //
                // A free name is captured iff it resolves to a live local
                // binding right now (`lookup`). Function names, builtins, and
                // enum variants are not local bindings (lookup returns `None`),
                // so they stay unbound and are resolved by name at call time —
                // exactly MIR-exec's capture set. Names `let`-bound *inside* the
                // body are not in scope yet, so they are not captured either.
                // A lambda with no captures lowers to a plain `Value::Fn`, as
                // before (backward compatible — same registered shape).
                let mut refs: Vec<String> = Vec::new();
                Self::collect_var_refs(body, &mut refs);
                let param_names: BTreeSet<&str> =
                    params.iter().map(|p| p.name.name.as_str()).collect();

                let mut seen: BTreeSet<String> = BTreeSet::new();
                let mut capture_names: Vec<String> = Vec::new();
                let mut env: Vec<Value> = Vec::new();
                for name in &refs {
                    if !seen.insert(name.clone()) {
                        continue; // already captured (first occurrence wins)
                    }
                    if param_names.contains(name.as_str()) {
                        continue; // shadowed by this lambda's own parameter
                    }
                    if let Some(val) = self.lookup(name) {
                        capture_names.push(name.clone());
                        env.push(val.clone());
                    }
                }

                let lambda_name = format!("<lambda@{}>", expr.span.start);

                // Lifted parameter list: captured params first (positionally
                // aligned with `env`), then the lambda's explicit params. The
                // captured params carry an `Any` annotation — eval binds by
                // value and does not type-check call sites.
                let any_ty = || cjc_ast::TypeExpr {
                    kind: cjc_ast::TypeExprKind::Named {
                        name: cjc_ast::Ident::dummy("Any"),
                        args: vec![],
                    },
                    span: cjc_ast::Span::dummy(),
                };
                let mut lifted_params: Vec<cjc_ast::Param> =
                    Vec::with_capacity(capture_names.len() + params.len());
                for cap in &capture_names {
                    lifted_params.push(cjc_ast::Param {
                        name: cjc_ast::Ident::dummy(cap),
                        ty: any_ty(),
                        default: None,
                        is_variadic: false,
                        span: cjc_ast::Span::dummy(),
                    });
                }
                lifted_params.extend(params.iter().cloned());

                let fn_decl = FnDecl {
                    name: cjc_ast::Ident::dummy(&lambda_name),
                    type_params: vec![],
                    params: lifted_params,
                    return_type: None,
                    body: Block {
                        stmts: vec![],
                        expr: Some(body.clone()),
                        span: body.span,
                    },
                    is_nogc: false,
                    effect_annotation: None,
                    decorators: vec![],
                    vis: cjc_ast::Visibility::Private,
                };
                self.functions.insert(lambda_name.clone(), fn_decl);

                if env.is_empty() {
                    // No captures → plain function value (unchanged behavior).
                    Ok(Value::Fn(cjc_runtime::FnValue {
                        name: lambda_name,
                        arity: params.len(),
                        body_id: 0,
                    }))
                } else {
                    Ok(Value::Closure {
                        fn_name: lambda_name.into(), // String -> Rc<str>
                        env,
                        arity: params.len(),
                    })
                }
            }

            ExprKind::Match { scrutinee, arms } => self.eval_match(scrutinee, arms, false),

            ExprKind::TupleLit(elems) => {
                let mut vals = Vec::with_capacity(elems.len());
                for e in elems {
                    vals.push(self.eval_expr(e)?);
                }
                Ok(Value::Tuple(Rc::new(vals)))
            }

            ExprKind::Cast { expr, target_type } => {
                let value = self.eval_expr(expr)?;
                cjc_runtime::cast::cast(&target_type.name, &value).map_err(EvalError::Runtime)
            }

            ExprKind::Try(inner) => {
                // `expr?` desugars to: match on Result, Ok(v) => v, Err(e) => return Err(e)
                let inner_val = self.eval_expr(inner)?;
                match &inner_val {
                    Value::Enum {
                        enum_name,
                        variant,
                        fields,
                    } if enum_name == "Result" => {
                        if variant == "Ok" {
                            Ok(fields.first().cloned().unwrap_or(Value::Void))
                        } else {
                            // Err — propagate via early return
                            Err(EvalError::Return(Value::Enum {
                                enum_name: "Result".into(),
                                variant: "Err".into(),
                                fields: fields.clone(),
                            }))
                        }
                    }
                    _ => Err(EvalError::Runtime(format!(
                        "`?` operator requires Result value, got {}",
                        inner_val.type_name()
                    ))),
                }
            }

            ExprKind::VariantLit {
                enum_name,
                variant,
                fields,
            } => {
                let resolved_enum = if let Some(en) = enum_name {
                    en.name.clone()
                } else {
                    self.variant_to_enum
                        .get(&variant.name)
                        .cloned()
                        .unwrap_or_default()
                };
                let mut field_vals = Vec::with_capacity(fields.len());
                for f in fields {
                    field_vals.push(self.eval_expr(f)?);
                }
                Ok(Value::Enum {
                    enum_name: resolved_enum,
                    variant: variant.name.clone(),
                    fields: field_vals,
                })
            }

            ExprKind::CompoundAssign { op, target, value } => {
                if target.op_assign_computes_indices_first(value) {
                    return self.eval_op_assign(*op, target, value);
                }
                let current = self.eval_expr(target)?;
                let rhs = self.eval_expr(value)?;
                let result = self.eval_binary_values(*op, current, rhs)?;
                self.exec_assign(target, result)?;
                Ok(Value::Void)
            }

            ExprKind::IfExpr { condition, then_block, else_branch } => {
                self.eval_if(condition, then_block, else_branch.as_ref(), false)
            }
        }
    }

    /// Try to match a value against a pattern. Returns Some(bindings) on match.
    ///
    /// `variants` is every declared variant name (prelude and user enums). A bare name
    /// that is a variant is a unit-variant pattern, never a binding, as in HIR's
    /// `lower_pattern` (crates/cjc-hir/src/lib.rs): it matches only that variant with no
    /// fields, and never a non-enum value. (Before DAPP Phase 4 step 6 only `None` was
    /// treated so, and even it bound a non-enum value: finding F1.)
    fn match_pattern(
        variants: &BTreeMap<String, String>,
        pattern: &cjc_ast::Pattern,
        value: &Value,
    ) -> Option<Vec<(String, Value)>> {
        use cjc_ast::PatternKind;
        match &pattern.kind {
            PatternKind::Wildcard => Some(vec![]),
            PatternKind::Binding(id) if variants.contains_key(&id.name) => match value {
                Value::Enum { variant, fields, .. } if variant == &id.name && fields.is_empty() => Some(vec![]),
                _ => None,
            },
            PatternKind::Binding(id) => Some(vec![(id.name.clone(), value.clone())]),
            PatternKind::LitInt(v) => match value {
                Value::Int(i) if i == v => Some(vec![]),
                _ => None,
            },
            PatternKind::LitFloat(v) => match value {
                Value::Float(f) if f == v => Some(vec![]),
                _ => None,
            },
            PatternKind::LitBool(v) => match value {
                Value::Bool(b) if b == v => Some(vec![]),
                _ => None,
            },
            PatternKind::LitString(v) => match value {
                Value::String(s) if s.as_str() == v => Some(vec![]),
                _ => None,
            },
            PatternKind::Tuple(pats) => match value {
                Value::Tuple(vals) if pats.len() == vals.len() => {
                    let mut all = Vec::new();
                    for (p, v) in pats.iter().zip(vals.iter()) {
                        match Self::match_pattern(variants, p, v) {
                            Some(bindings) => all.extend(bindings),
                            None => return None,
                        }
                    }
                    Some(all)
                }
                _ => None,
            },
            PatternKind::Struct { name, fields } => match value {
                Value::Struct {
                    name: val_name,
                    fields: val_fields,
                } if &name.name == val_name => {
                    let mut all = Vec::new();
                    for f in fields {
                        let field_val = val_fields.get(&f.name.name)?;
                        if let Some(ref p) = f.pattern {
                            match Self::match_pattern(variants, p, field_val) {
                                Some(bindings) => all.extend(bindings),
                                None => return None,
                            }
                        } else {
                            // Shorthand: `Point { x }` means bind x
                            all.push((f.name.name.clone(), field_val.clone()));
                        }
                    }
                    Some(all)
                }
                _ => None,
            },
            PatternKind::Variant {
                enum_name: _,
                variant,
                fields,
            } => match value {
                Value::Enum {
                    enum_name: _,
                    variant: val_variant,
                    fields: val_fields,
                } => {
                    if variant.name != *val_variant {
                        return None;
                    }
                    if fields.len() != val_fields.len() {
                        return None;
                    }
                    let mut all = Vec::new();
                    for (pat, val) in fields.iter().zip(val_fields.iter()) {
                        match Self::match_pattern(variants, pat, val) {
                            Some(bindings) => all.extend(bindings),
                            None => return None,
                        }
                    }
                    Some(all)
                }
                _ => None,
            },
        }
    }

    // -- Binary operations --------------------------------------------------

    fn eval_binary(&mut self, op: BinOp, left: &Expr, right: &Expr) -> EvalResult {
        // Short-circuit for logical operators.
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
                        _ => Err(EvalError::Runtime(
                            "`&&` requires Bool operands".to_string(),
                        )),
                    }
                }
                _ => Err(EvalError::Runtime(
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
                        _ => Err(EvalError::Runtime(
                            "`||` requires Bool operands".to_string(),
                        )),
                    }
                }
                _ => Err(EvalError::Runtime(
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
                    return Err(EvalError::Runtime(format!(
                        "`{}` requires (ByteSlice|String|StrView) ~= Regex, got {} and {}",
                        op, lv.type_name(), rv.type_name()
                    )));
                }
            };
            let regex = cjc_regex::Regex::new(pat, flags)
                .map_err(|e| EvalError::Runtime(format!("`{op}`: {e}")))?;
            let matched = regex.is_match(hay);
            return if op == BinOp::Match {
                Ok(Value::Bool(matched))
            } else {
                Ok(Value::Bool(!matched))
            };
        }

        let lv = self.eval_expr(left)?;
        let rv = self.eval_expr(right)?;
        self.eval_binary_values(op, lv, rv)
    }

    /// Apply an operator to two values. `a op b` and `a op= b` both end here, so they cannot differ.
    fn eval_binary_values(&mut self, op: BinOp, lv: Value, rv: Value) -> EvalResult {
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
            // Int x Int
            (Value::Int(a), Value::Int(b)) => self.binop_int(op, *a, *b),
            // Float x Float
            (Value::Float(a), Value::Float(b)) => self.binop_float(op, *a, *b),
            // Int x Float or Float x Int -- promote Int to Float
            (Value::Int(a), Value::Float(b)) => self.binop_float(op, *a as f64, *b),
            (Value::Float(a), Value::Int(b)) => self.binop_float(op, *a, *b as f64),
            // Bool equality
            (Value::Bool(a), Value::Bool(b)) => match op {
                BinOp::Eq => Ok(Value::Bool(a == b)),
                BinOp::Ne => Ok(Value::Bool(a != b)),
                _ => Err(EvalError::Runtime(format!(
                    "cannot apply `{op}` to Bool values"
                ))),
            },
            // String concatenation
            (Value::String(a), Value::String(b)) => match op {
                BinOp::Add => Ok(Value::String(Rc::new(format!("{a}{b}")))),
                BinOp::Eq => Ok(Value::Bool(a == b)),
                BinOp::Ne => Ok(Value::Bool(a != b)),
                _ => Err(EvalError::Runtime(format!(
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
                _ => Err(EvalError::Runtime(format!(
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
                _ => Err(EvalError::Runtime(format!(
                    "cannot apply `{op}` to Complex values"
                ))),
            },
            // Tensor x Tensor
            (Value::Tensor(_), Value::Tensor(_)) => Err(EvalError::Runtime(format!(
                "cannot apply `{op}` to Tensor values"
            ))),
            (Value::Array(_), Value::Array(_))
            | (Value::Tuple(_), Value::Tuple(_))
            | (Value::Struct { .. }, Value::Struct { .. })
            | (Value::Enum { .. }, Value::Enum { .. })
                if matches!(op, BinOp::Eq | BinOp::Ne) =>
            {
                let equal = cjc_runtime::equality::equal(&lv, &rv)
                    .map_err(|e| EvalError::Runtime(format!("`{op}`: {e}")))?;
                Ok(Value::Bool(equal == (op == BinOp::Eq)))
            }
            (Value::Struct { name: n1, .. }, Value::Struct { name: n2, .. }) => Err(EvalError::Runtime(
                format!("cannot apply `{op}` to {n1} and {n2}"),
            )),
            _ => Err(EvalError::Runtime(format!(
                "cannot apply `{op}` to {} and {}",
                lv.type_name(),
                rv.type_name()
            ))),
        }
    }

    fn binop_int(&self, op: BinOp, a: i64, b: i64) -> EvalResult {
        match op {
            BinOp::Add => int_or_overflow(a.checked_add(b)),
            BinOp::Sub => int_or_overflow(a.checked_sub(b)),
            BinOp::Mul => int_or_overflow(a.checked_mul(b)),
            BinOp::Div => {
                if b == 0 {
                    Err(EvalError::Coded(
                        cjc_diag::ErrorCode::E8002,
                        "division by zero".to_string(),
                    ))
                } else {
                    int_or_overflow(a.checked_div(b))
                }
            }
            BinOp::Mod => {
                if b == 0 {
                    Err(EvalError::Runtime("modulo by zero".to_string()))
                } else {
                    // `i64::MIN % -1` is 0, though the quotient would overflow.
                    Ok(Value::Int(a.wrapping_rem(b)))
                }
            }
            BinOp::Eq => Ok(Value::Bool(a == b)),
            BinOp::Ne => Ok(Value::Bool(a != b)),
            BinOp::Lt => Ok(Value::Bool(a < b)),
            BinOp::Gt => Ok(Value::Bool(a > b)),
            BinOp::Le => Ok(Value::Bool(a <= b)),
            BinOp::Ge => Ok(Value::Bool(a >= b)),
            BinOp::Pow => int_or_overflow(cjc_repro::dmath::int_pow(a, b)),
            BinOp::BitAnd => Ok(Value::Int(a & b)),
            BinOp::BitOr => Ok(Value::Int(a | b)),
            BinOp::BitXor => Ok(Value::Int(a ^ b)),
            BinOp::Shl => Ok(Value::Int(a.wrapping_shl(b as u32))),
            BinOp::Shr => Ok(Value::Int(a.wrapping_shr(b as u32))),
            BinOp::And | BinOp::Or | BinOp::Match | BinOp::NotMatch => Err(EvalError::Runtime(format!(
                "cannot apply `{op}` to Int values"
            ))),
        }
    }

    fn binop_float(&self, op: BinOp, a: f64, b: f64) -> EvalResult {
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
            BinOp::BitAnd | BinOp::BitOr | BinOp::BitXor | BinOp::Shl | BinOp::Shr => Err(EvalError::Runtime(format!(
                "cannot apply `{op}` to Float values"
            ))),
            BinOp::And | BinOp::Or | BinOp::Match | BinOp::NotMatch => Err(EvalError::Runtime(format!(
                "cannot apply `{op}` to Float values"
            ))),
        }
    }

    // -- Unary operations ---------------------------------------------------

    fn eval_unary(&mut self, op: UnaryOp, operand: &Expr) -> EvalResult {
        let val = self.eval_expr(operand)?;
        match (op, &val) {
            (UnaryOp::Neg, Value::Int(v)) => int_or_overflow(v.checked_neg()),
            (UnaryOp::Neg, Value::Float(v)) => Ok(Value::Float(-v)),
            (UnaryOp::Neg, Value::Tensor(t)) => Ok(Value::Tensor(t.map(|x| -x))),
            (UnaryOp::Neg, Value::F16(v)) => Ok(Value::F16(v.neg())),
            (UnaryOp::Neg, Value::Complex(z)) => Ok(Value::Complex(z.neg())),
            (UnaryOp::Not, Value::Bool(b)) => Ok(Value::Bool(!b)),
            (UnaryOp::BitNot, Value::Int(v)) => Ok(Value::Int(!v)),
            _ => Err(EvalError::Runtime(format!(
                "cannot apply `{op}` to {}",
                val.type_name()
            ))),
        }
    }

    // -- Function / method calls --------------------------------------------

    fn eval_call(&mut self, callee: &Expr, args: &[CallArg]) -> EvalResult {
        // Evaluate arguments eagerly.
        let mut arg_vals: Vec<Value> = Vec::with_capacity(args.len());
        for arg in args {
            arg_vals.push(self.eval_expr(&arg.value)?);
        }

        match &callee.kind {
            ExprKind::Ident(id) => {
                // Check if this is a variant constructor call (e.g., Some(42), Ok(v))
                if let Some(enum_name) = self.variant_to_enum.get(&id.name).cloned() {
                    return Ok(Value::Enum {
                        enum_name,
                        variant: id.name.clone(),
                        fields: arg_vals,
                    });
                }
                self.dispatch_call(&id.name, arg_vals)
            }
            ExprKind::Field { object, name } => {
                // Could be a static method like `Tensor.zeros(...)` or an
                // instance method like `t.sum()`.
                //
                // Try static dispatch first (object is an identifier that
                // names a type).
                if let ExprKind::Ident(obj_id) = &object.kind {
                    let qualified = self.take_qualified(&obj_id.name, &name.name);
                    if self.is_known_builtin(&qualified) || self.functions.contains_key(&qualified) {
                        let result = self.dispatch_call(&qualified, arg_vals);
                        self.qualified = qualified;
                        return result;
                    }
                    self.qualified = qualified;
                }

                // Instance method: evaluate the object and call the method.
                let obj_val = self.eval_expr(object)?;
                self.dispatch_method(obj_val, &name.name, arg_vals)
            }
            _ => {
                // Callee is an arbitrary expression — evaluate it and
                // dispatch if it yields a callable. Mirrors the matching
                // catch-all in cjc-mir-exec::eval_call (Fn + Closure).
                let callee_val = self.eval_expr(callee)?;
                match callee_val {
                    Value::Fn(fv) => self.call_function(&fv.name, &arg_vals),
                    Value::Closure { fn_name, env, .. } => {
                        // Prepend captured env values to the argument list.
                        let mut full_args = env;
                        full_args.extend(arg_vals);
                        self.call_function(&fn_name, &full_args)
                    }
                    _ => Err(EvalError::Runtime(format!(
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
                | "Tensor.zeros"
                | "Tensor.ones"
                | "Tensor.randn"
                | "Tensor.from_vec"
                | "matmul"
                | "Buffer.alloc"
                | "len"
                | "push"
                | "sort"
                | "sqrt"
                | "floor"
                | "abs"
                | "int"
                | "float"
                | "isnan"
                | "isinf"
                | "assert"
                | "assert_eq"
                | "clock"
                | "gc_alloc"
                | "gc_collect"
                | "gc_live_count"
                | "peak_rss"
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
                // Tidy builder builtins
                | "col"
                | "desc"
                | "asc"
                | "dexpr_binop"
                | "tidy_count"
                | "tidy_sum"
                | "tidy_mean"
                | "tidy_min"
                | "tidy_max"
                | "tidy_first"
                | "tidy_last"
                // regex composition helpers
                | "regex_or"
                | "regex_seq"
                | "regex_explain"
                // regex capture builtins
                | "regex_captures"
                | "regex_named_capture"
                | "regex_capture_count"
                // stringr builtins
                | "str_detect"
                | "str_extract"
                | "str_extract_all"
                | "str_replace"
                | "str_replace_all"
                | "str_split"
                | "str_count"
                | "str_trim"
                | "str_to_upper"
                | "str_to_lower"
                | "str_starts"
                | "str_ends"
                | "str_sub"
                | "str_len"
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
                // Phase C6: I/O & Collection Utilities
                | "read_line"
                | "array_push"
                | "array_pop"
                | "array_contains"
                | "array_reverse"
                | "array_flatten"
                | "array_len"
                | "array_slice"
                | "array_map"
                | "array_filter"
                | "array_reduce"
                | "array_any"
                | "array_all"
                | "array_find"
                | "array_enumerate"
                | "array_zip"
                | "array_sort_by"
                | "array_unique"
                | "range"
                // Phase C5: Map & Set constructors
                | "Map.new"
                | "Set.new"
                // Phase C4: Sorting & Tensor Indexing
                | "argsort"
                | "gather"
                | "scatter"
                | "index_select"
                // Phase C3: Bitwise operations
                | "bit_and"
                | "bit_or"
                | "bit_xor"
                | "bit_not"
                | "bit_shl"
                | "bit_shr"
                | "popcount"
                | "wrapping_add"
                | "wrapping_sub"
                | "wrapping_mul"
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
                | "dot" | "outer" | "cross" | "norm" | "csr_matvec" | "matvec" | "pack_positions"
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
                // Parity: builtins present in MIR-exec that were missing here
                | "to_string"
                | "linalg.lu" | "linalg.qr" | "linalg.cholesky" | "linalg.inv"
                | "Map.insert" | "Map.get" | "Map.remove" | "Map.len" | "Map.contains_key"
                | "SparseCsr.matvec" | "SparseCsr.to_dense" | "SparseCoo.to_csr"
                // v0.1: Broadcasting builtins
                | "broadcast" | "broadcast2"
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
                // Parity: Bastion primitives (present in MIR-exec)
                | "mean"
                | "nth_element" | "median_fast" | "quantile_fast"
                | "filter_mask" | "sample_indices"
                | "erf" | "erfc"
                // Parity: Stationarity tests (present in MIR-exec)
                | "adf_test" | "kpss_test" | "pp_test"
                // Extended date/time builtins
                | "parse_date" | "date_format"
                | "year" | "month" | "day" | "hour" | "minute" | "second"
                | "date_diff" | "date_add" | "now"
                // NA alias
                | "fill_na"
                // Regularized regression
                | "ridge_regression" | "lasso_regression" | "elastic_net"
        ) || (self.libraries_enabled.contains("vizor") && matches!(name,
                "vizor_plot" | "vizor_plot_xy"
        ))
    }

    fn dispatch_call(&mut self, name: &str, args: Vec<Value>) -> EvalResult {
        // User-defined functions always take priority over builtins
        // (allows shadowing builtin names like "outer", "min", etc.)
        if self.functions.contains_key(name) {
            return self.call_function(name, &args);
        }
        // If the name refers to a variable holding a Closure or Fn value,
        // dispatch through it rather than looking for a named function.
        //
        // Parity with cjc-mir-exec::dispatch_call (see its Closure/Fn
        // branch): closes the AST-eval gap where calling a closure bound
        // to a local — `let f = |x| ...; f(x)` — errored `undefined
        // function`. AST-eval lowers lambdas to a `Value::Fn` naming a
        // synthetic `<lambda@..>` function, so the `Value::Fn` arm is the
        // one that fires here; the `Value::Closure` arm keeps the dispatch
        // symmetric with MIR-exec, which captures lexically into a Closure.
        // A local variable of the running function wins over a builtin too, a
        // top-level variable does not (matching MIR-exec's precedence).
        let variable = if self.is_known_builtin(name) {
            self.call_scopes.and_then(|call| self.scopes[call.own..].iter().rev().find_map(|scope| scope.get(name)).map(|v| &v.value))
        } else {
            self.lookup(name)
        };
        if let Some(val) = variable.cloned() {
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
        self.dispatch_builtin_call(name, args)
    }

    /// Kept out of [`Self::dispatch_call`]: this function's locals take up to 58 KB of stack in a
    /// debug build, and every nested user call would hold them.
    #[inline(never)]
    fn dispatch_builtin_call(&mut self, name: &str, args: Vec<Value>) -> EvalResult {
        // Stateful builtins that need interpreter state
        match name {
            "print" => {
                let parts: Vec<String> = args.iter().map(|v| format!("{v}")).collect();
                let line = parts.join(" ");
                println!("{line}");
                self.output.push(line);
                return Ok(Value::Void);
            }
            "Tensor.randn" => {
                let shape = cjc_runtime::builtins::value_to_shape(&args[0])
                    .map_err(EvalError::Runtime)?;
                let t = Tensor::randn(&shape, &mut self.rng);
                return Ok(Value::Tensor(t));
            }
            "Tensor.uniform" => {
                let shape = cjc_runtime::builtins::value_to_shape(&args[0])
                    .map_err(EvalError::Runtime)?;
                let total: usize = shape.iter().product();
                let data: Vec<f64> = (0..total).map(|_| {
                    let u = self.rng.next_f64().abs();
                    u - u.floor()
                }).collect();
                return Ok(Value::Tensor(Tensor::from_vec(data, &shape).map_err(|e| EvalError::Runtime(format!("{e}")))?));
            }
            "categorical_sample" => {
                if args.len() != 1 {
                    return Err(EvalError::Runtime("categorical_sample requires 1 argument: probs tensor".into()));
                }
                let probs = match &args[0] {
                    Value::Tensor(t) => t,
                    _ => return Err(EvalError::Runtime(format!(
                        "categorical_sample requires a Tensor, got {}", args[0].type_name()
                    ))),
                };
                let u = self.rng.next_f64().abs();
                let u = u - u.floor(); // ensure [0, 1)
                let idx = cjc_runtime::builtins::categorical_sample_with_u(probs, u)
                    .map_err(EvalError::Runtime)?;
                return Ok(Value::Int(idx));
            }
            "sample_indices" => {
                // sample_indices(n, k, replace, seed) — uses interpreter RNG
                if args.len() < 2 || args.len() > 4 {
                    return Err(EvalError::Runtime("sample_indices requires 2-4 arguments: n, k, [replace], [seed]".into()));
                }
                let n = match &args[0] {
                    Value::Int(i) => *i as usize,
                    _ => return Err(EvalError::Runtime("sample_indices: n must be an integer".into())),
                };
                let k = match &args[1] {
                    Value::Int(i) => *i as usize,
                    _ => return Err(EvalError::Runtime("sample_indices: k must be an integer".into())),
                };
                let replace = if args.len() >= 3 {
                    match &args[2] {
                        Value::Bool(b) => *b,
                        _ => return Err(EvalError::Runtime("sample_indices: replace must be a bool".into())),
                    }
                } else { false };
                let seed = if args.len() >= 4 {
                    match &args[3] {
                        Value::Int(i) => *i as u64,
                        _ => return Err(EvalError::Runtime("sample_indices: seed must be an integer".into())),
                    }
                } else {
                    self.rng.next_u64()
                };
                let indices = cjc_runtime::stats::sample_indices(n, k, replace, seed)
                    .map_err(EvalError::Runtime)?;
                let values: Vec<Value> = indices.into_iter().map(|i| Value::Int(i as i64)).collect();
                return Ok(Value::Array(Rc::new(values)));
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
                return Ok(Value::Void);
            }
            "gc_live_count" => {
                return Ok(Value::Int(self.gc_heap.live_count() as i64));
            }
            // Phase C6: read_line (needs IO)
            "read_line" => {
                let mut line = String::new();
                std::io::stdin().read_line(&mut line).map_err(|e| EvalError::Runtime(format!("read_line: {e}")))?;
                // Strip trailing newline
                if line.ends_with('\n') { line.pop(); }
                if line.ends_with('\r') { line.pop(); }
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
                    return Err(EvalError::Runtime("snap requires 1 argument".into()));
                }
                if !cjc_snap::is_snappable(&args[0]) {
                    return Err(EvalError::Runtime(format!(
                        "snap: cannot serialize {} (runtime-only type)",
                        args[0].type_name()
                    )));
                }
                let blob = cjc_snap::snap(&args[0]);
                let hash_hex = cjc_snap::hash::hex_string(&blob.content_hash);
                let size = blob.data.len() as i64;
                let mut fields = BTreeMap::new();
                fields.insert("hash".to_string(), Value::String(Rc::new(hash_hex)));
                fields.insert("data".to_string(), Value::Bytes(Rc::new(RefCell::new(blob.data))));
                fields.insert("size".to_string(), Value::Int(size));
                return Ok(Value::Struct { name: "SnapBlob".to_string(), fields });
            }
            "restore" => {
                if args.len() != 1 {
                    return Err(EvalError::Runtime("restore requires 1 argument".into()));
                }
                match &args[0] {
                    Value::Struct { name, fields } if name == "SnapBlob" => {
                        let hash_hex = match fields.get("hash") {
                            Some(Value::String(s)) => s.as_str().to_string(),
                            _ => return Err(EvalError::Runtime("restore: SnapBlob missing 'hash' field".into())),
                        };
                        let data = match fields.get("data") {
                            Some(Value::Bytes(b)) => b.borrow().clone(),
                            _ => return Err(EvalError::Runtime("restore: SnapBlob missing 'data' field".into())),
                        };
                        let content_hash = cjc_snap::hash::hex_to_hash(&hash_hex)
                            .map_err(|e| EvalError::Runtime(format!("restore: {e}")))?;
                        let blob = cjc_snap::SnapBlob { content_hash, data };
                        let value = cjc_snap::restore(&blob)
                            .map_err(|e| EvalError::Runtime(format!("restore: {e}")))?;
                        return Ok(value);
                    }
                    _ => return Err(EvalError::Runtime("restore requires a SnapBlob struct".into())),
                }
            }
            "snap_hash" => {
                if args.len() != 1 {
                    return Err(EvalError::Runtime("snap_hash requires 1 argument".into()));
                }
                if !cjc_snap::is_snappable(&args[0]) {
                    return Err(EvalError::Runtime(format!(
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
                    return Err(EvalError::Runtime("snap_save requires 2 arguments (value, path)".into()));
                }
                let path = match &args[1] {
                    Value::String(s) => s.as_str().to_string(),
                    _ => return Err(EvalError::Runtime("snap_save: second argument must be String path".into())),
                };
                cjc_snap::persist::snap_save(&args[0], &path)
                    .map_err(EvalError::Runtime)?;
                return Ok(Value::Void);
            }
            "snap_load" => {
                if args.len() != 1 {
                    return Err(EvalError::Runtime("snap_load requires 1 argument (path)".into()));
                }
                let path = match &args[0] {
                    Value::String(s) => s.as_str().to_string(),
                    _ => return Err(EvalError::Runtime("snap_load: argument must be String path".into())),
                };
                let value = cjc_snap::persist::snap_load(&path)
                    .map_err(EvalError::Runtime)?;
                return Ok(value);
            }
            "snap_to_json" => {
                if args.len() != 1 {
                    return Err(EvalError::Runtime("snap_to_json requires 1 argument".into()));
                }
                let json = cjc_snap::snap_to_json(&args[0])
                    .map_err(EvalError::Runtime)?;
                return Ok(Value::String(Rc::new(json)));
            }
            "memo_call" => {
                if args.len() < 1 {
                    return Err(EvalError::Runtime("memo_call requires at least 1 argument (fn_name)".into()));
                }
                let fn_name = match &args[0] {
                    Value::String(s) => s.as_str().to_string(),
                    _ => return Err(EvalError::Runtime("memo_call: first argument must be function name (String)".into())),
                };
                let fn_args = args[1..].to_vec();
                let key = cjc_snap::memo_key(&fn_name, &fn_args);
                if let Some(cached) = key.as_ref().and_then(|k| self.memo_cache.get(k)) {
                    return Ok(cached.clone());
                }
                // Cache miss — call the function
                let result = self.dispatch_call(&fn_name, fn_args)?;
                if let Some(key) = key {
                    self.memo_cache.insert(key, result.clone());
                }
                return Ok(result);
            }
            // TidyView Phase 1: read_csv / write_csv
            "read_csv" => {
                if args.len() != 1 {
                    return Err(EvalError::Runtime("read_csv requires 1 argument (path)".into()));
                }
                let path = match &args[0] {
                    Value::String(s) => s.as_str().to_string(),
                    _ => return Err(EvalError::Runtime("read_csv: argument must be String path".into())),
                };
                let bytes = std::fs::read(&path)
                    .map_err(|e| EvalError::Runtime(format!("read_csv: {}", e)))?;
                let df = CsvReader::new(CsvConfig::default())
                    .parse(&bytes)
                    .map_err(|e| EvalError::Runtime(format!("read_csv: {}", e)))?;
                // Convert DataFrame to Value::Struct with column arrays
                let mut fields = BTreeMap::new();
                let mut col_names = Vec::new();
                let nrows = if df.columns.is_empty() { 0 } else { df.columns[0].1.len() };
                for (name, col) in &df.columns {
                    col_names.push(Value::String(Rc::new(name.clone())));
                    let arr: Vec<Value> = match col {
                        Column::Int(v) => v.iter().map(|x| Value::Int(*x)).collect(),
                        Column::Float(v) => v.iter().map(|x| Value::Float(*x)).collect(),
                        Column::Str(v) => v.iter().map(|x| Value::String(Rc::new(x.clone()))).collect(),
                        Column::Bool(v) => v.iter().map(|x| Value::Bool(*x)).collect(),
                        Column::Categorical { levels, codes } => {
                            codes.iter().map(|c| Value::String(Rc::new(levels[*c as usize].clone()))).collect()
                        }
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
                return Ok(Value::Struct { name: "DataFrame".to_string(), fields });
            }
            "write_csv" => {
                if args.len() != 2 {
                    return Err(EvalError::Runtime("write_csv requires 2 arguments (path, data)".into()));
                }
                let path = match &args[0] {
                    Value::String(s) => s.as_str().to_string(),
                    _ => return Err(EvalError::Runtime("write_csv: first argument must be String path".into())),
                };
                let (col_names, fields) = match &args[1] {
                    Value::Struct { fields, .. } => {
                        let names = match fields.get("__columns") {
                            Some(Value::Array(arr)) => arr.iter().map(|v| match v {
                                Value::String(s) => s.as_str().to_string(),
                                _ => format!("{}", v),
                            }).collect::<Vec<_>>(),
                            _ => {
                                // Fallback: use field keys excluding __ prefixed
                                fields.keys().filter(|k| !k.starts_with("__")).cloned().collect()
                            }
                        };
                        (names, fields.clone())
                    }
                    _ => return Err(EvalError::Runtime("write_csv: second argument must be a DataFrame struct".into())),
                };
                let mut csv = String::new();
                // Header
                csv.push_str(&col_names.join(","));
                csv.push('\n');
                // Determine number of rows
                let nrows = if let Some(Value::Array(arr)) = fields.get(col_names.first().unwrap_or(&String::new())) {
                    arr.len()
                } else { 0 };
                // Data rows
                for i in 0..nrows {
                    for (ci, cname) in col_names.iter().enumerate() {
                        if ci > 0 { csv.push(','); }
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
                    .map_err(|e| EvalError::Runtime(format!("write_csv: {}", e)))?;
                return Ok(Value::Bool(true));
            }
            _ => {}
        }

        // ── Array higher-order functions (need interpreter to call closures) ──
        match name {
            "range" => {
                let (start, end, step) = match args.len() {
                    1 => (0i64, match &args[0] { Value::Int(n) => *n, _ => return Err(EvalError::Runtime("range: argument must be Int".into())) }, 1i64),
                    2 => (match &args[0] { Value::Int(n) => *n, _ => return Err(EvalError::Runtime("range: start must be Int".into())) },
                          match &args[1] { Value::Int(n) => *n, _ => return Err(EvalError::Runtime("range: end must be Int".into())) }, 1i64),
                    3 => (match &args[0] { Value::Int(n) => *n, _ => return Err(EvalError::Runtime("range: start must be Int".into())) },
                          match &args[1] { Value::Int(n) => *n, _ => return Err(EvalError::Runtime("range: end must be Int".into())) },
                          match &args[2] { Value::Int(n) => *n, _ => return Err(EvalError::Runtime("range: step must be Int".into())) }),
                    _ => return Err(EvalError::Runtime("range requires 1-3 arguments (end) or (start, end) or (start, end, step)".into())),
                };
                if step == 0 { return Err(EvalError::Runtime("range: step cannot be 0".into())); }
                let mut result = Vec::new();
                let mut i = start;
                if step > 0 { while i < end { result.push(Value::Int(i)); i += step; } }
                else { while i > end { result.push(Value::Int(i)); i += step; } }
                return Ok(Value::Array(Rc::new(result)));
            }
            "array_map" => {
                if args.len() != 2 { return Err(EvalError::Runtime("array_map requires 2 arguments (array, fn)".into())); }
                let arr = match &args[0] { Value::Array(a) => a.as_ref().clone(), _ => return Err(EvalError::Runtime("array_map: first arg must be Array".into())) };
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
                        _ => return Err(EvalError::Runtime("array_map: second arg must be a function".into())),
                    };
                    result.push(mapped);
                }
                return Ok(Value::Array(Rc::new(result)));
            }
            "array_filter" => {
                if args.len() != 2 { return Err(EvalError::Runtime("array_filter requires 2 arguments (array, fn)".into())); }
                let arr = match &args[0] { Value::Array(a) => a.as_ref().clone(), _ => return Err(EvalError::Runtime("array_filter: first arg must be Array".into())) };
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
                        _ => return Err(EvalError::Runtime("array_filter: second arg must be a function".into())),
                    };
                    if matches!(keep, Value::Bool(true)) { result.push(item.clone()); }
                }
                return Ok(Value::Array(Rc::new(result)));
            }
            "array_reduce" => {
                if args.len() != 3 { return Err(EvalError::Runtime("array_reduce requires 3 arguments (array, init, fn)".into())); }
                let arr = match &args[0] { Value::Array(a) => a.as_ref().clone(), _ => return Err(EvalError::Runtime("array_reduce: first arg must be Array".into())) };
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
                        _ => return Err(EvalError::Runtime("array_reduce: third arg must be a function".into())),
                    };
                }
                return Ok(acc);
            }
            "array_any" => {
                if args.len() != 2 { return Err(EvalError::Runtime("array_any requires 2 arguments (array, fn)".into())); }
                let arr = match &args[0] { Value::Array(a) => a.as_ref().clone(), _ => return Err(EvalError::Runtime("array_any: first arg must be Array".into())) };
                let f = args[1].clone();
                for item in arr.iter() {
                    let result = match &f {
                        Value::Fn(fv) => self.call_function(&fv.name, &[item.clone()])?,
                        Value::Closure { fn_name, env, .. } => { let mut full = env.clone(); full.push(item.clone()); self.call_function(fn_name, &full)? }
                        _ => return Err(EvalError::Runtime("array_any: second arg must be a function".into())),
                    };
                    if matches!(result, Value::Bool(true)) { return Ok(Value::Bool(true)); }
                }
                return Ok(Value::Bool(false));
            }
            "array_all" => {
                if args.len() != 2 { return Err(EvalError::Runtime("array_all requires 2 arguments (array, fn)".into())); }
                let arr = match &args[0] { Value::Array(a) => a.as_ref().clone(), _ => return Err(EvalError::Runtime("array_all: first arg must be Array".into())) };
                let f = args[1].clone();
                for item in arr.iter() {
                    let result = match &f {
                        Value::Fn(fv) => self.call_function(&fv.name, &[item.clone()])?,
                        Value::Closure { fn_name, env, .. } => { let mut full = env.clone(); full.push(item.clone()); self.call_function(fn_name, &full)? }
                        _ => return Err(EvalError::Runtime("array_all: second arg must be a function".into())),
                    };
                    if matches!(result, Value::Bool(false)) { return Ok(Value::Bool(false)); }
                }
                return Ok(Value::Bool(true));
            }
            "array_find" => {
                if args.len() != 2 { return Err(EvalError::Runtime("array_find requires 2 arguments (array, fn)".into())); }
                let arr = match &args[0] { Value::Array(a) => a.as_ref().clone(), _ => return Err(EvalError::Runtime("array_find: first arg must be Array".into())) };
                let f = args[1].clone();
                for item in arr.iter() {
                    let result = match &f {
                        Value::Fn(fv) => self.call_function(&fv.name, &[item.clone()])?,
                        Value::Closure { fn_name, env, .. } => { let mut full = env.clone(); full.push(item.clone()); self.call_function(fn_name, &full)? }
                        _ => return Err(EvalError::Runtime("array_find: second arg must be a function".into())),
                    };
                    if matches!(result, Value::Bool(true)) { return Ok(item.clone()); }
                }
                return Ok(Value::Na);
            }
            "array_enumerate" => {
                if args.len() != 1 { return Err(EvalError::Runtime("array_enumerate requires 1 argument (array)".into())); }
                let arr = match &args[0] { Value::Array(a) => a.as_ref().clone(), _ => return Err(EvalError::Runtime("array_enumerate: arg must be Array".into())) };
                let result: Vec<Value> = arr.iter().enumerate().map(|(i, v)| {
                    Value::Tuple(Rc::new(vec![Value::Int(i as i64), v.clone()]))
                }).collect();
                return Ok(Value::Array(Rc::new(result)));
            }
            "array_zip" => {
                if args.len() != 2 { return Err(EvalError::Runtime("array_zip requires 2 arguments (array_a, array_b)".into())); }
                let a = match &args[0] { Value::Array(a) => a.as_ref().clone(), _ => return Err(EvalError::Runtime("array_zip: first arg must be Array".into())) };
                let b = match &args[1] { Value::Array(b) => b.as_ref().clone(), _ => return Err(EvalError::Runtime("array_zip: second arg must be Array".into())) };
                let len = a.len().min(b.len());
                let result: Vec<Value> = (0..len).map(|i| {
                    Value::Tuple(Rc::new(vec![a[i].clone(), b[i].clone()]))
                }).collect();
                return Ok(Value::Array(Rc::new(result)));
            }
            "array_sort_by" => {
                if args.len() != 2 { return Err(EvalError::Runtime("array_sort_by requires 2 arguments (array, key_fn)".into())); }
                let arr = match &args[0] { Value::Array(a) => a.as_ref().clone(), _ => return Err(EvalError::Runtime("array_sort_by: first arg must be Array".into())) };
                let f = args[1].clone();
                let mut keyed: Vec<(Value, Value)> = Vec::with_capacity(arr.len());
                for item in arr.iter() {
                    let key = match &f {
                        Value::Fn(fv) => self.call_function(&fv.name, &[item.clone()])?,
                        Value::Closure { fn_name, env, .. } => { let mut full = env.clone(); full.push(item.clone()); self.call_function(fn_name, &full)? }
                        _ => return Err(EvalError::Runtime("array_sort_by: second arg must be a function".into())),
                    };
                    keyed.push((key, item.clone()));
                }
                keyed.sort_by(|(a, _), (b, _)| {
                    match (a, b) {
                        (Value::Int(x), Value::Int(y)) => x.cmp(y),
                        (Value::Float(x), Value::Float(y)) => cjc_runtime::stats::order(x, y),
                        (Value::String(x), Value::String(y)) => x.cmp(y),
                        _ => std::cmp::Ordering::Equal,
                    }
                });
                let result: Vec<Value> = keyed.into_iter().map(|(_, v)| v).collect();
                return Ok(Value::Array(Rc::new(result)));
            }
            "array_unique" => {
                if args.len() != 1 { return Err(EvalError::Runtime("array_unique requires 1 argument (array)".into())); }
                let arr = match &args[0] { Value::Array(a) => a.as_ref().clone(), _ => return Err(EvalError::Runtime("array_unique: arg must be Array".into())) };
                let mut seen = std::collections::BTreeSet::new();
                let mut result = Vec::new();
                for item in arr.iter() {
                    let key = format!("{}", item);
                    if seen.insert(key) { result.push(item.clone()); }
                }
                return Ok(Value::Array(Rc::new(result)));
            }
            _ => {}
        }

        // Try shared (stateless) builtins
        match cjc_runtime::builtins::dispatch_builtin(name, &args) {
            Ok(Some(value)) => return Ok(value),
            Err(msg) => return Err(EvalError::Runtime(msg)),
            Ok(None) => {} // not a shared builtin, fall through
        }

        // Quantum builtins (qubits, q_h, q_cx, q_measure, etc.)
        match cjc_quantum::dispatch_quantum(name, &args) {
            Ok(Some(value)) => return Ok(value),
            Err(msg) => return Err(EvalError::Runtime(msg)),
            Ok(None) => {} // not a quantum builtin, fall through
        }

        // Phase 3c: language-level GradGraph primitives (grad_graph_*).
        // Lives in cjc-ad to avoid cjc-runtime → cjc-ad dependency cycle;
        // routed identically to dispatch_quantum so AST and MIR executors
        // share one ambient graph per thread.
        match cjc_ad::dispatch_grad_graph(name, &args) {
            Ok(Some(value)) => return Ok(value),
            Err(msg) => return Err(EvalError::Runtime(msg)),
            Ok(None) => {} // not a grad_graph_* builtin, fall through
        }

        // ABNG Phase 0.1: language-level Adaptive Belief Radix Graph
        // primitives (abng_*). Lives in cjc-abng for the same
        // dependency-cycle reason as cjc-ad; routed identically.
        match cjc_abng::dispatch_abng(name, &args) {
            Ok(Some(value)) => return Ok(value),
            Err(msg) => return Err(EvalError::Runtime(msg)),
            Ok(None) => {} // not an abng_* builtin, fall through
        }

        // Locke v0.2: language-level analytics primitives (locke_*).
        // Same satellite-dispatch pattern as cjc-ad / cjc-abng / cjc-quantum.
        match cjc_locke::dispatch_locke(name, &args) {
            Ok(Some(value)) => return Ok(value),
            Err(msg) => return Err(EvalError::Runtime(msg)),
            Ok(None) => {} // not a locke_* builtin, fall through
        }

        // Seshat v0.1: language-level cross-language profiler markers (seshat_*).
        // Write-only event emitters into a per-thread trace sink; same
        // satellite-dispatch pattern as cjc-ad / cjc-abng / cjc-locke so AST and
        // MIR executors share one sink per thread (builtin parity).
        match horus::dispatch_seshat(name, &args) {
            Ok(Some(value)) => return Ok(value),
            Err(msg) => return Err(EvalError::Runtime(msg)),
            Ok(None) => {} // not a seshat_* builtin, fall through
        }

        // PINN training builtins (bypass builtins.rs — cjc-ad dep)
        match name {
            "pinn_train_burgers" => {
                // pinn_train_burgers(epochs, lr, n_colloc, nu, seed) → Struct
                if args.len() != 5 {
                    return Err(EvalError::Runtime("pinn_train_burgers requires 5 args (epochs, lr, n_colloc, nu, seed)".into()));
                }
                let epochs = match &args[0] { Value::Int(v) => *v as usize, _ => return Err(EvalError::Runtime("epochs must be Int".into())) };
                let lr = match &args[1] { Value::Float(v) => *v, Value::Int(v) => *v as f64, _ => return Err(EvalError::Runtime("lr must be numeric".into())) };
                let n_colloc = match &args[2] { Value::Int(v) => *v as usize, _ => return Err(EvalError::Runtime("n_colloc must be Int".into())) };
                let nu = match &args[3] { Value::Float(v) => *v, Value::Int(v) => *v as f64, _ => return Err(EvalError::Runtime("nu must be numeric".into())) };
                let seed = match &args[4] { Value::Int(v) => *v as u64, _ => return Err(EvalError::Runtime("seed must be Int".into())) };
                let config = cjc_ad::pinn::BurgersConfig {
                    epochs, lr, nu, n_collocation: n_colloc, seed,
                    ..cjc_ad::pinn::BurgersConfig::default()
                };
                let result = cjc_ad::pinn::pinn_burgers_train(&config);
                return Ok(pinn_result_to_value("BurgersResult", &result));
            }
            "pinn_train_poisson" => {
                // pinn_train_poisson(epochs, lr, n_colloc, seed) → Struct
                if args.len() != 4 {
                    return Err(EvalError::Runtime("pinn_train_poisson requires 4 args (epochs, lr, n_colloc, seed)".into()));
                }
                let epochs = match &args[0] { Value::Int(v) => *v as usize, _ => return Err(EvalError::Runtime("epochs must be Int".into())) };
                let lr = match &args[1] { Value::Float(v) => *v, Value::Int(v) => *v as f64, _ => return Err(EvalError::Runtime("lr must be numeric".into())) };
                let n_colloc = match &args[2] { Value::Int(v) => *v as usize, _ => return Err(EvalError::Runtime("n_colloc must be Int".into())) };
                let seed = match &args[3] { Value::Int(v) => *v as u64, _ => return Err(EvalError::Runtime("seed must be Int".into())) };
                let config = cjc_ad::pinn::PoissonConfig {
                    epochs, lr, n_collocation: n_colloc, seed,
                    ..cjc_ad::pinn::PoissonConfig::default()
                };
                let result = cjc_ad::pinn::pinn_poisson_2d_train(&config);
                return Ok(pinn_result_to_value("PoissonResult", &result));
            }
            "pinn_train_heat" => {
                // pinn_train_heat(epochs, lr, n_colloc, alpha, seed) → Struct
                if args.len() != 5 {
                    return Err(EvalError::Runtime("pinn_train_heat requires 5 args (epochs, lr, n_colloc, alpha, seed)".into()));
                }
                let epochs = match &args[0] { Value::Int(v) => *v as usize, _ => return Err(EvalError::Runtime("epochs must be Int".into())) };
                let lr = match &args[1] { Value::Float(v) => *v, Value::Int(v) => *v as f64, _ => return Err(EvalError::Runtime("lr must be numeric".into())) };
                let n_colloc = match &args[2] { Value::Int(v) => *v as usize, _ => return Err(EvalError::Runtime("n_colloc must be Int".into())) };
                let alpha = match &args[3] { Value::Float(v) => *v, Value::Int(v) => *v as f64, _ => return Err(EvalError::Runtime("alpha must be numeric".into())) };
                let seed = match &args[4] { Value::Int(v) => *v as u64, _ => return Err(EvalError::Runtime("seed must be Int".into())) };
                let config = cjc_ad::pinn::HeatConfig {
                    epochs, lr, alpha, n_collocation: n_colloc, seed,
                    ..cjc_ad::pinn::HeatConfig::default()
                };
                let result = cjc_ad::pinn::pinn_heat_1d_nn_train(&config);
                return Ok(pinn_result_to_value("HeatResult", &result));
            }
            "pinn_train_wave" => {
                if args.len() != 5 {
                    return Err(EvalError::Runtime("pinn_train_wave requires 5 args (epochs, lr, n_colloc, c, seed)".into()));
                }
                let epochs = match &args[0] { Value::Int(v) => *v as usize, _ => return Err(EvalError::Runtime("epochs must be Int".into())) };
                let lr = match &args[1] { Value::Float(v) => *v, Value::Int(v) => *v as f64, _ => return Err(EvalError::Runtime("lr must be numeric".into())) };
                let n_colloc = match &args[2] { Value::Int(v) => *v as usize, _ => return Err(EvalError::Runtime("n_colloc must be Int".into())) };
                let c = match &args[3] { Value::Float(v) => *v, Value::Int(v) => *v as f64, _ => return Err(EvalError::Runtime("c must be numeric".into())) };
                let seed = match &args[4] { Value::Int(v) => *v as u64, _ => return Err(EvalError::Runtime("seed must be Int".into())) };
                let config = cjc_ad::pinn::WaveConfig { epochs, lr, c, n_collocation: n_colloc, seed, ..Default::default() };
                let result = cjc_ad::pinn::pinn_wave_train(&config);
                return Ok(pinn_result_to_value("WaveResult", &result));
            }
            "pinn_train_helmholtz" => {
                if args.len() != 5 {
                    return Err(EvalError::Runtime("pinn_train_helmholtz requires 5 args (epochs, lr, n_colloc, k, seed)".into()));
                }
                let epochs = match &args[0] { Value::Int(v) => *v as usize, _ => return Err(EvalError::Runtime("epochs must be Int".into())) };
                let lr = match &args[1] { Value::Float(v) => *v, Value::Int(v) => *v as f64, _ => return Err(EvalError::Runtime("lr must be numeric".into())) };
                let n_colloc = match &args[2] { Value::Int(v) => *v as usize, _ => return Err(EvalError::Runtime("n_colloc must be Int".into())) };
                let k = match &args[3] { Value::Float(v) => *v, Value::Int(v) => *v as f64, _ => return Err(EvalError::Runtime("k must be numeric".into())) };
                let seed = match &args[4] { Value::Int(v) => *v as u64, _ => return Err(EvalError::Runtime("seed must be Int".into())) };
                let config = cjc_ad::pinn::HelmholtzConfig { epochs, lr, k, n_collocation: n_colloc, seed, ..Default::default() };
                let result = cjc_ad::pinn::pinn_helmholtz_train(&config);
                return Ok(pinn_result_to_value("HelmholtzResult", &result));
            }
            "pinn_train_diffreact" => {
                if args.len() != 6 {
                    return Err(EvalError::Runtime("pinn_train_diffreact requires 6 args (epochs, lr, n_colloc, diffusion, reaction, seed)".into()));
                }
                let epochs = match &args[0] { Value::Int(v) => *v as usize, _ => return Err(EvalError::Runtime("epochs must be Int".into())) };
                let lr = match &args[1] { Value::Float(v) => *v, Value::Int(v) => *v as f64, _ => return Err(EvalError::Runtime("lr must be numeric".into())) };
                let n_colloc = match &args[2] { Value::Int(v) => *v as usize, _ => return Err(EvalError::Runtime("n_colloc must be Int".into())) };
                let diffusion = match &args[3] { Value::Float(v) => *v, Value::Int(v) => *v as f64, _ => return Err(EvalError::Runtime("diffusion must be numeric".into())) };
                let reaction = match &args[4] { Value::Float(v) => *v, Value::Int(v) => *v as f64, _ => return Err(EvalError::Runtime("reaction must be numeric".into())) };
                let seed = match &args[5] { Value::Int(v) => *v as u64, _ => return Err(EvalError::Runtime("seed must be Int".into())) };
                let config = cjc_ad::pinn::DiffReactConfig { epochs, lr, diffusion, reaction, n_collocation: n_colloc, seed, ..Default::default() };
                let result = cjc_ad::pinn::pinn_diffreact_train(&config);
                return Ok(pinn_result_to_value("DiffReactResult", &result));
            }
            "pinn_train_allen_cahn" => {
                if args.len() != 5 {
                    return Err(EvalError::Runtime("pinn_train_allen_cahn requires 5 args (epochs, lr, n_colloc, epsilon, seed)".into()));
                }
                let epochs = match &args[0] { Value::Int(v) => *v as usize, _ => return Err(EvalError::Runtime("epochs must be Int".into())) };
                let lr = match &args[1] { Value::Float(v) => *v, Value::Int(v) => *v as f64, _ => return Err(EvalError::Runtime("lr must be numeric".into())) };
                let n_colloc = match &args[2] { Value::Int(v) => *v as usize, _ => return Err(EvalError::Runtime("n_colloc must be Int".into())) };
                let epsilon = match &args[3] { Value::Float(v) => *v, Value::Int(v) => *v as f64, _ => return Err(EvalError::Runtime("epsilon must be numeric".into())) };
                let seed = match &args[4] { Value::Int(v) => *v as u64, _ => return Err(EvalError::Runtime("seed must be Int".into())) };
                let config = cjc_ad::pinn::AllenCahnConfig { epochs, lr, epsilon, n_collocation: n_colloc, seed, ..Default::default() };
                let result = cjc_ad::pinn::pinn_allen_cahn_train(&config);
                return Ok(pinn_result_to_value("AllenCahnResult", &result));
            }
            "pinn_train_kdv" => {
                if args.len() != 4 {
                    return Err(EvalError::Runtime("pinn_train_kdv requires 4 args (epochs, lr, n_colloc, seed)".into()));
                }
                let epochs = match &args[0] { Value::Int(v) => *v as usize, _ => return Err(EvalError::Runtime("epochs must be Int".into())) };
                let lr = match &args[1] { Value::Float(v) => *v, Value::Int(v) => *v as f64, _ => return Err(EvalError::Runtime("lr must be numeric".into())) };
                let n_colloc = match &args[2] { Value::Int(v) => *v as usize, _ => return Err(EvalError::Runtime("n_colloc must be Int".into())) };
                let seed = match &args[3] { Value::Int(v) => *v as u64, _ => return Err(EvalError::Runtime("seed must be Int".into())) };
                let config = cjc_ad::pinn::KdvConfig { epochs, lr, n_collocation: n_colloc, seed, ..Default::default() };
                let result = cjc_ad::pinn::pinn_kdv_train(&config);
                return Ok(pinn_result_to_value("KdvResult", &result));
            }
            "pinn_train_schrodinger" => {
                if args.len() != 4 {
                    return Err(EvalError::Runtime("pinn_train_schrodinger requires 4 args (epochs, lr, n_colloc, seed)".into()));
                }
                let epochs = match &args[0] { Value::Int(v) => *v as usize, _ => return Err(EvalError::Runtime("epochs must be Int".into())) };
                let lr = match &args[1] { Value::Float(v) => *v, Value::Int(v) => *v as f64, _ => return Err(EvalError::Runtime("lr must be numeric".into())) };
                let n_colloc = match &args[2] { Value::Int(v) => *v as usize, _ => return Err(EvalError::Runtime("n_colloc must be Int".into())) };
                let seed = match &args[3] { Value::Int(v) => *v as u64, _ => return Err(EvalError::Runtime("seed must be Int".into())) };
                let config = cjc_ad::pinn::SchrodingerConfig { epochs, lr, n_collocation: n_colloc, seed, ..Default::default() };
                let result = cjc_ad::pinn::pinn_schrodinger_train(&config);
                return Ok(pinn_result_to_value("SchrodingerResult", &result));
            }
            "pinn_train_navier_stokes" => {
                if args.len() != 5 {
                    return Err(EvalError::Runtime("pinn_train_navier_stokes requires 5 args (epochs, lr, n_colloc, nu, seed)".into()));
                }
                let epochs = match &args[0] { Value::Int(v) => *v as usize, _ => return Err(EvalError::Runtime("epochs must be Int".into())) };
                let lr = match &args[1] { Value::Float(v) => *v, Value::Int(v) => *v as f64, _ => return Err(EvalError::Runtime("lr must be numeric".into())) };
                let n_colloc = match &args[2] { Value::Int(v) => *v as usize, _ => return Err(EvalError::Runtime("n_colloc must be Int".into())) };
                let nu = match &args[3] { Value::Float(v) => *v, Value::Int(v) => *v as f64, _ => return Err(EvalError::Runtime("nu must be numeric".into())) };
                let seed = match &args[4] { Value::Int(v) => *v as u64, _ => return Err(EvalError::Runtime("seed must be Int".into())) };
                let config = cjc_ad::pinn::NavierStokesConfig { epochs, lr, nu, n_collocation: n_colloc, seed, ..Default::default() };
                let result = cjc_ad::pinn::pinn_navier_stokes_train(&config);
                return Ok(pinn_result_to_value("NavierStokesResult", &result));
            }
            "pinn_train_burgers_2d" => {
                if args.len() != 5 {
                    return Err(EvalError::Runtime("pinn_train_burgers_2d requires 5 args (epochs, lr, n_colloc, nu, seed)".into()));
                }
                let epochs = match &args[0] { Value::Int(v) => *v as usize, _ => return Err(EvalError::Runtime("epochs must be Int".into())) };
                let lr = match &args[1] { Value::Float(v) => *v, Value::Int(v) => *v as f64, _ => return Err(EvalError::Runtime("lr must be numeric".into())) };
                let n_colloc = match &args[2] { Value::Int(v) => *v as usize, _ => return Err(EvalError::Runtime("n_colloc must be Int".into())) };
                let nu = match &args[3] { Value::Float(v) => *v, Value::Int(v) => *v as f64, _ => return Err(EvalError::Runtime("nu must be numeric".into())) };
                let seed = match &args[4] { Value::Int(v) => *v as u64, _ => return Err(EvalError::Runtime("seed must be Int".into())) };
                let config = cjc_ad::pinn::Burgers2DConfig { epochs, lr, nu, n_collocation: n_colloc, seed, ..Default::default() };
                let result = cjc_ad::pinn::pinn_burgers_2d_train(&config);
                return Ok(pinn_result_to_value("Burgers2DResult", &result));
            }
            _ => {}
        }

        // Phase C1: GradGraph constructor (bypasses builtins.rs — cjc-ad dep)
        if name == "GradGraph.new" {
            use std::any::Any;
            use std::cell::RefCell;
            if !args.is_empty() {
                return Err(EvalError::Runtime("GradGraph.new takes 0 arguments".into()));
            }
            let g = cjc_ad::GradGraph::new();
            let erased: Rc<RefCell<dyn Any>> = Rc::new(RefCell::new(g));
            return Ok(Value::GradGraph(erased));
        }

        // CSV / Data Logistics builtins (depend on cjc-data, not in shared module)
        match name {
            "Csv.parse" | "Csv.parse_tsv" => {
                if args.is_empty() || args.len() > 2 {
                    return Err(EvalError::Runtime(
                        "Csv.parse requires 1 argument: bytes (+ optional max_rows)".to_string(),
                    ));
                }
                let bytes = cjc_runtime::builtins::value_to_bytes(&args[0])
                    .map_err(EvalError::Runtime)?;
                let max_rows = if args.len() == 2 {
                    Some(cjc_runtime::builtins::value_to_usize(&args[1])
                        .map_err(EvalError::Runtime)?)
                } else {
                    None
                };
                let delim = if name == "Csv.parse_tsv" { b'\t' } else { b',' };
                let config = CsvConfig { delimiter: delim, max_rows, ..CsvConfig::default() };
                let df = CsvReader::new(config)
                    .parse(&bytes)
                    .map_err(|e| EvalError::Runtime(format!("Csv.parse error: {}", e)))?;
                return Ok(dataframe_to_value(df));
            }
            "Csv.stream_sum" => {
                if args.is_empty() {
                    return Err(EvalError::Runtime(
                        "Csv.stream_sum requires 1 argument: bytes".to_string(),
                    ));
                }
                let bytes = cjc_runtime::builtins::value_to_bytes(&args[0])
                    .map_err(EvalError::Runtime)?;
                let config = CsvConfig::default();
                let (names, sums, count) = StreamingCsvProcessor::new(config)
                    .sum_columns(&bytes)
                    .map_err(|e| EvalError::Runtime(format!("Csv.stream_sum error: {}", e)))?;
                let mut fields = std::collections::BTreeMap::new();
                for (name, sum) in names.iter().zip(sums.iter()) {
                    fields.insert(name.clone(), Value::Float(*sum));
                }
                fields.insert("__row_count".to_string(), Value::Int(count as i64));
                return Ok(Value::Struct { name: "CsvStats".to_string(), fields });
            }
            "Csv.stream_minmax" => {
                if args.is_empty() {
                    return Err(EvalError::Runtime(
                        "Csv.stream_minmax requires 1 argument: bytes".to_string(),
                    ));
                }
                let bytes = cjc_runtime::builtins::value_to_bytes(&args[0])
                    .map_err(EvalError::Runtime)?;
                let config = CsvConfig::default();
                let (names, mins, maxs, count) = StreamingCsvProcessor::new(config)
                    .minmax_columns(&bytes)
                    .map_err(|e| EvalError::Runtime(format!("Csv.stream_minmax error: {}", e)))?;
                let mut fields = std::collections::BTreeMap::new();
                for i in 0..names.len() {
                    fields.insert(format!("{}_min", names[i]), Value::Float(mins[i]));
                    fields.insert(format!("{}_max", names[i]), Value::Float(maxs[i]));
                }
                fields.insert("__row_count".to_string(), Value::Int(count as i64));
                return Ok(Value::Struct { name: "CsvMinMax".to_string(), fields });
            }
            _ => {}
        }

        // Tidy builder builtins: col(), desc(), asc(), tidy_sum(), etc.
        match tidy_dispatch::dispatch_tidy_builtin(name, &args) {
            Ok(Some(value)) => return Ok(value),
            Err(msg) => return Err(EvalError::Runtime(msg)),
            Ok(None) => {} // not a tidy builtin, fall through
        }

        // Vizor builtins (import-gated): vizor_plot(), vizor_plot_xy().
        if self.libraries_enabled.contains("vizor") {
            match vizor_dispatch::dispatch_vizor_builtin(name, &args) {
                Ok(Some(value)) => return Ok(value),
                Err(msg) => return Err(EvalError::Runtime(msg)),
                Ok(None) => {} // not a vizor builtin, fall through
            }
        }

        // Try user-defined function.
        if self.functions.contains_key(name) {
            self.call_function(name, &args)
        } else {
            Err(EvalError::Runtime(format!(
                "undefined function `{name}`"
            )))
        }
    }

    fn dispatch_method(&mut self, receiver: Value, method: &str, args: Vec<Value>) -> EvalResult {
        match (&receiver, method) {
            // Tensor methods
            (Value::Tensor(t), "sum") => Ok(Value::Float(t.sum())),
            (Value::Tensor(t), "mean") => Ok(Value::Float(t.mean())),
            (Value::Tensor(t), "binned_sum") => Ok(Value::Float(t.binned_sum())),
            // Mathematics Hardening Phase: tensor reductions
            (Value::Tensor(t), "max") => {
                let data = t.to_vec();
                if data.is_empty() { return Err(EvalError::Runtime("max on empty tensor".to_string())); }
                Ok(Value::Float(data.iter().cloned().fold(f64::NEG_INFINITY, cjc_runtime::extremum::max)))
            }
            (Value::Tensor(t), "min") => {
                let data = t.to_vec();
                if data.is_empty() { return Err(EvalError::Runtime("min on empty tensor".to_string())); }
                Ok(Value::Float(data.iter().cloned().fold(f64::INFINITY, cjc_runtime::extremum::min)))
            }
            (Value::Tensor(t), "var") => {
                let data = t.to_vec();
                if data.is_empty() { return Err(EvalError::Runtime("var on empty tensor".to_string())); }
                Ok(Value::Float(cjc_runtime::spread::variance(&data, cjc_runtime::spread::plain)))
            }
            (Value::Tensor(t), "std") => {
                let data = t.to_vec();
                if data.is_empty() { return Err(EvalError::Runtime("std on empty tensor".to_string())); }
                Ok(Value::Float(cjc_runtime::spread::std(&data, cjc_runtime::spread::plain)))
            }
            (Value::Tensor(t), "abs") => {
                Ok(Value::Tensor(t.map(|x| x.abs())))
            }
            (Value::Tensor(t), "mean_axis") => {
                if args.is_empty() { return Err(EvalError::Runtime("mean_axis requires an axis argument".to_string())); }
                let axis = match &args[0] {
                    Value::Int(i) => *i as usize,
                    _ => return Err(EvalError::Runtime("mean_axis: axis must be an integer".to_string())),
                };
                if t.ndim() != 2 { return Err(EvalError::Runtime("mean_axis currently requires a 2D tensor".to_string())); }
                let sum_t = t.sum_axis(axis).map_err(|e| EvalError::Runtime(format!("{e}")))?;
                let divisor = t.shape()[axis] as f64;
                Ok(Value::Tensor(sum_t.map(|x| x / divisor)))
            }
            (Value::Tensor(t), "max_axis") => {
                if args.is_empty() { return Err(EvalError::Runtime("max_axis requires an axis argument".to_string())); }
                let axis = match &args[0] {
                    Value::Int(i) => *i as usize,
                    _ => return Err(EvalError::Runtime("max_axis: axis must be an integer".to_string())),
                };
                if t.ndim() != 2 { return Err(EvalError::Runtime("max_axis currently requires a 2D tensor".to_string())); }
                let rows = t.shape()[0];
                let cols = t.shape()[1];
                let data_vec = t.to_vec();
                if axis == 0 {
                    let mut data = vec![f64::NEG_INFINITY; cols];
                    for r in 0..rows { for c in 0..cols { data[c] = cjc_runtime::extremum::max(data[c], data_vec[r * cols + c]); } }
                    Ok(Value::Tensor(Tensor::from_vec(data, &[1, cols]).map_err(|e| EvalError::Runtime(format!("{e}")))?))
                } else {
                    let mut data = vec![f64::NEG_INFINITY; rows];
                    for r in 0..rows { for c in 0..cols { data[r] = cjc_runtime::extremum::max(data[r], data_vec[r * cols + c]); } }
                    Ok(Value::Tensor(Tensor::from_vec(data, &[rows, 1]).map_err(|e| EvalError::Runtime(format!("{e}")))?))
                }
            }
            (Value::Tensor(t), "min_axis") => {
                if args.is_empty() { return Err(EvalError::Runtime("min_axis requires an axis argument".to_string())); }
                let axis = match &args[0] {
                    Value::Int(i) => *i as usize,
                    _ => return Err(EvalError::Runtime("min_axis: axis must be an integer".to_string())),
                };
                if t.ndim() != 2 { return Err(EvalError::Runtime("min_axis currently requires a 2D tensor".to_string())); }
                let rows = t.shape()[0];
                let cols = t.shape()[1];
                let data_vec = t.to_vec();
                if axis == 0 {
                    let mut data = vec![f64::INFINITY; cols];
                    for r in 0..rows { for c in 0..cols { data[c] = cjc_runtime::extremum::min(data[c], data_vec[r * cols + c]); } }
                    Ok(Value::Tensor(Tensor::from_vec(data, &[1, cols]).map_err(|e| EvalError::Runtime(format!("{e}")))?))
                } else {
                    let mut data = vec![f64::INFINITY; rows];
                    for r in 0..rows { for c in 0..cols { data[r] = cjc_runtime::extremum::min(data[r], data_vec[r * cols + c]); } }
                    Ok(Value::Tensor(Tensor::from_vec(data, &[rows, 1]).map_err(|e| EvalError::Runtime(format!("{e}")))?))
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
                    Err(EvalError::Runtime("Complex.add requires a Complex argument".to_string()))
                }
            }
            (Value::Complex(z), "mul") => {
                if let Some(Value::Complex(w)) = args.first() {
                    Ok(Value::Complex(z.mul_fixed(*w)))
                } else {
                    Err(EvalError::Runtime("Complex.mul requires a Complex argument".to_string()))
                }
            }
            (Value::Complex(z), "sub") => {
                if let Some(Value::Complex(w)) = args.first() {
                    Ok(Value::Complex(z.sub(*w)))
                } else {
                    Err(EvalError::Runtime("Complex.sub requires a Complex argument".to_string()))
                }
            }
            (Value::Complex(z), "div") => {
                if let Some(Value::Complex(w)) = args.first() {
                    Ok(Value::Complex(z.div_fixed(*w)))
                } else {
                    Err(EvalError::Runtime("Complex.div requires a Complex argument".to_string()))
                }
            }
            (Value::Complex(z), "neg") => Ok(Value::Complex(z.neg())),
            (Value::Complex(z), "scale") => {
                if let Some(Value::Float(s)) = args.first() {
                    Ok(Value::Complex(z.scale(*s)))
                } else if let Some(Value::Int(s)) = args.first() {
                    Ok(Value::Complex(z.scale(*s as f64)))
                } else {
                    Err(EvalError::Runtime("Complex.scale requires a numeric argument".to_string()))
                }
            }
            (Value::Complex(z), "is_nan") => Ok(Value::Bool(z.is_nan())),
            (Value::Complex(z), "is_finite") => Ok(Value::Bool(z.is_finite())),

            // F16 methods
            (Value::F16(v), "to_f64") => Ok(Value::Float(v.to_f64())),
            (Value::F16(v), "to_f32") => Ok(Value::Float(v.to_f32() as f64)),
            (Value::Tensor(t), "shape") => {
                let shape_vals: Vec<Value> = t.shape().iter().map(|&d| Value::Int(d as i64)).collect();
                Ok(Value::Array(Rc::new(shape_vals)))
            }
            (Value::Tensor(t), "len") => Ok(Value::Int(t.len() as i64)),
            (Value::Tensor(t), "to_vec") => {
                let data: Vec<Value> = t.to_vec().iter().map(|&v| Value::Float(v)).collect();
                Ok(Value::Array(Rc::new(data)))
            }
            (Value::Tensor(t), "matmul") => {
                if args.len() != 1 {
                    return Err(EvalError::Runtime(
                        "matmul requires 1 Tensor argument".to_string(),
                    ));
                }
                let other = self.value_to_tensor(&args[0])?;
                Ok(Value::Tensor(t.matmul(&other)?))
            }
            (Value::Tensor(t), "add") => {
                if args.len() != 1 {
                    return Err(EvalError::Runtime(
                        "add requires 1 Tensor argument".to_string(),
                    ));
                }
                let other = self.value_to_tensor(&args[0])?;
                Ok(Value::Tensor(t.add(&other)?))
            }
            (Value::Tensor(t), "sub") => {
                if args.len() != 1 {
                    return Err(EvalError::Runtime(
                        "sub requires 1 Tensor argument".to_string(),
                    ));
                }
                let other = self.value_to_tensor(&args[0])?;
                Ok(Value::Tensor(t.sub(&other)?))
            }
            (Value::Tensor(t), "reshape") => {
                if args.len() != 1 {
                    return Err(EvalError::Runtime(
                        "reshape requires 1 shape argument".to_string(),
                    ));
                }
                let shape = self.value_to_shape(&args[0])?;
                Ok(Value::Tensor(t.reshape(&shape)?))
            }
            (Value::Tensor(t), "get") => {
                if args.len() != 1 {
                    return Err(EvalError::Runtime(
                        "get requires 1 index argument".to_string(),
                    ));
                }
                let indices = self.value_to_usize_vec(&args[0])?;
                Ok(Value::Float(t.get(&indices)?))
            }
            (Value::Tensor(t), "transpose") => {
                if t.ndim() != 2 {
                    return Err(EvalError::Runtime(
                        "transpose requires a 2-D tensor".to_string(),
                    ));
                }
                Ok(Value::Tensor(t.transpose()))
            }
            (Value::Tensor(t), "neg") => {
                Ok(Value::Tensor(t.neg()))
            }
            (Value::Tensor(t), "scalar_mul") => {
                if args.len() != 1 {
                    return Err(EvalError::Runtime(
                        "scalar_mul requires 1 Float argument".to_string(),
                    ));
                }
                match &args[0] {
                    Value::Float(s) => Ok(Value::Tensor(t.scalar_mul(*s))),
                    Value::Int(s) => Ok(Value::Tensor(t.scalar_mul(*s as f64))),
                    _ => Err(EvalError::Runtime(format!(
                        "scalar_mul requires a number, got {}", args[0].type_name()
                    ))),
                }
            }
            (Value::Tensor(t), "mul") => {
                if args.len() != 1 {
                    return Err(EvalError::Runtime(
                        "mul requires 1 Tensor argument".to_string(),
                    ));
                }
                let other = self.value_to_tensor(&args[0])?;
                Ok(Value::Tensor(t.mul_elem(&other)?))
            }
            (Value::Tensor(t), "sum_axis") => {
                if args.len() != 1 {
                    return Err(EvalError::Runtime(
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
            (Value::Tensor(t), "softmax") => {
                Ok(Value::Tensor(t.softmax()?))
            }
            (Value::Tensor(t), "layer_norm") => {
                if args.len() < 2 || args.len() > 3 {
                    return Err(EvalError::Runtime(
                        "layer_norm requires 2-3 arguments: gamma, beta, [eps]".to_string(),
                    ));
                }
                let gamma = self.value_to_tensor(&args[0])?;
                let beta = self.value_to_tensor(&args[1])?;
                let eps = if args.len() == 3 {
                    match &args[2] {
                        Value::Float(f) => *f,
                        Value::Int(i) => *i as f64,
                        _ => return Err(EvalError::Runtime(
                            "layer_norm eps must be a number".to_string(),
                        )),
                    }
                } else {
                    1e-5
                };
                Ok(Value::Tensor(t.layer_norm(&gamma, &beta, eps)?))
            }
            (Value::Tensor(t), "relu") => {
                Ok(Value::Tensor(t.relu()))
            }
            (Value::Tensor(t), "gelu") => {
                Ok(Value::Tensor(t.gelu()))
            }
            (Value::Tensor(t), "conv1d") => {
                if args.len() < 2 || args.len() > 2 {
                    return Err(EvalError::Runtime(
                        "conv1d requires 2 arguments: filters, bias".to_string(),
                    ));
                }
                let filters = self.value_to_tensor(&args[0])?;
                let bias = self.value_to_tensor(&args[1])?;
                Ok(Value::Tensor(t.conv1d(&filters, &bias)?))
            }
            // Phase 7: 2D Spatial Vision
            (Value::Tensor(t), "conv2d") => {
                // conv2d(filters, bias)  — stride defaults to 1
                // conv2d(filters, bias, stride)
                if args.len() < 2 || args.len() > 3 {
                    return Err(EvalError::Runtime(
                        "conv2d requires 2-3 arguments: filters, bias[, stride]".to_string(),
                    ));
                }
                let filters = self.value_to_tensor(&args[0])?;
                let bias    = self.value_to_tensor(&args[1])?;
                let stride  = if args.len() == 3 {
                    self.value_to_usize(&args[2])?
                } else {
                    1
                };
                Ok(Value::Tensor(t.conv2d(&filters, &bias, stride)?))
            }
            (Value::Tensor(t), "maxpool2d") => {
                // maxpool2d(ph, pw)
                if args.len() != 2 {
                    return Err(EvalError::Runtime(
                        "maxpool2d requires 2 arguments: pool_h, pool_w".to_string(),
                    ));
                }
                let ph = self.value_to_usize(&args[0])?;
                let pw = self.value_to_usize(&args[1])?;
                Ok(Value::Tensor(t.maxpool2d(ph, pw)?))
            }
            (Value::Tensor(t), "avgpool2d") => {
                if args.len() != 4 { return Err(EvalError::Runtime("avgpool2d requires 4 args: kernel_h, kernel_w, stride_h, stride_w".into())); }
                let kh = match &args[0] { Value::Int(i) => *i as usize, _ => return Err(EvalError::Runtime("avgpool2d: kernel_h must be int".into())) };
                let kw = match &args[1] { Value::Int(i) => *i as usize, _ => return Err(EvalError::Runtime("avgpool2d: kernel_w must be int".into())) };
                let sh = match &args[2] { Value::Int(i) => *i as usize, _ => return Err(EvalError::Runtime("avgpool2d: stride_h must be int".into())) };
                let sw = match &args[3] { Value::Int(i) => *i as usize, _ => return Err(EvalError::Runtime("avgpool2d: stride_w must be int".into())) };
                Ok(Value::Tensor(t.avgpool2d(kh, kw, sh, sw).map_err(|e| EvalError::Runtime(e.to_string()))?))
            }
            (Value::Tensor(t), "bmm") => {
                if args.len() != 1 {
                    return Err(EvalError::Runtime(
                        "bmm requires 1 Tensor argument".to_string(),
                    ));
                }
                let other = self.value_to_tensor(&args[0])?;
                Ok(Value::Tensor(t.bmm(&other)?))
            }
            (Value::Tensor(t), "linear") => {
                if args.len() != 2 {
                    return Err(EvalError::Runtime(
                        "linear requires 2 arguments: weight, bias".to_string(),
                    ));
                }
                let weight = self.value_to_tensor(&args[0])?;
                let bias = self.value_to_tensor(&args[1])?;
                Ok(Value::Tensor(t.linear(&weight, &bias)?))
            }
            (Value::Tensor(t), "transpose_last_two") => {
                Ok(Value::Tensor(t.transpose_last_two()?))
            }

            // -- Phase 3: Zero-Copy / Multi-Head methods --
            (Value::Tensor(t), "split_heads") => {
                if args.len() != 1 {
                    return Err(EvalError::Runtime(
                        "split_heads requires 1 argument: num_heads".to_string(),
                    ));
                }
                let num_heads = self.value_to_usize(&args[0])?;
                Ok(Value::Tensor(t.split_heads(num_heads)?))
            }
            (Value::Tensor(t), "merge_heads") => {
                Ok(Value::Tensor(t.merge_heads()?))
            }
            (Value::Tensor(t), "view_reshape") => {
                if args.len() != 1 {
                    return Err(EvalError::Runtime(
                        "view_reshape requires 1 argument: new_shape".to_string(),
                    ));
                }
                let new_shape = self.value_to_shape(&args[0])?;
                Ok(Value::Tensor(t.view_reshape(&new_shape)?))
            }
            (Value::Tensor(_t), "from_bytes") => {
                // instance method variant: tensor_bytes.from_bytes(shape, [dtype])
                // Not typical — prefer Tensor.from_bytes(). But wiring for completeness.
                return Err(EvalError::Runtime(
                    "use Tensor.from_bytes(bytes, shape, [dtype]) as a constructor".to_string(),
                ));
            }

            // -- KV-Cache Scratchpad methods --
            (Value::Scratchpad(s), "len") => {
                Ok(Value::Int(s.borrow().len() as i64))
            }
            (Value::Scratchpad(s), "capacity") => {
                Ok(Value::Int(s.borrow().capacity() as i64))
            }
            (Value::Scratchpad(s), "dim") => {
                Ok(Value::Int(s.borrow().dim() as i64))
            }
            (Value::Scratchpad(s), "is_empty") => {
                Ok(Value::Bool(s.borrow().is_empty()))
            }
            (Value::Scratchpad(s), "append") => {
                if args.len() != 1 {
                    return Err(EvalError::Runtime(
                        "Scratchpad.append requires 1 argument: a Tensor or Array".to_string(),
                    ));
                }
                match &args[0] {
                    Value::Tensor(t) => {
                        if t.ndim() == 1 {
                            s.borrow_mut().append(&t.to_vec())?;
                        } else {
                            s.borrow_mut().append_tensor(t)?;
                        }
                    }
                    Value::Array(arr) => {
                        let data: Vec<f64> = arr.iter().map(|v| match v {
                            Value::Float(f) => Ok(*f),
                            Value::Int(i) => Ok(*i as f64),
                            _ => Err(EvalError::Runtime("append: array must contain numbers".into())),
                        }).collect::<Result<Vec<_>, _>>()?;
                        s.borrow_mut().append(&data)?;
                    }
                    _ => return Err(EvalError::Runtime(
                        "Scratchpad.append requires a Tensor or Array".to_string(),
                    )),
                }
                Ok(Value::Void)
            }
            (Value::Scratchpad(s), "as_tensor") => {
                Ok(Value::Tensor(s.borrow().as_tensor()))
            }
            (Value::Scratchpad(s), "clear") => {
                s.borrow_mut().clear();
                Ok(Value::Void)
            }

            // PagedKvCache methods (Phase 4: block-paged KV-cache, zero-alloc)
            (Value::PagedKvCache(c), "len") => {
                Ok(Value::Int(c.borrow().len() as i64))
            }
            (Value::PagedKvCache(c), "is_empty") => {
                Ok(Value::Bool(c.borrow().is_empty()))
            }
            (Value::PagedKvCache(c), "max_tokens") => {
                Ok(Value::Int(c.borrow().max_tokens() as i64))
            }
            (Value::PagedKvCache(c), "dim") => {
                Ok(Value::Int(c.borrow().dim() as i64))
            }
            (Value::PagedKvCache(c), "num_blocks") => {
                Ok(Value::Int(c.borrow().num_blocks() as i64))
            }
            (Value::PagedKvCache(c), "blocks_in_use") => {
                Ok(Value::Int(c.borrow().blocks_in_use() as i64))
            }
            (Value::PagedKvCache(c), "append") => {
                if args.len() != 1 {
                    return Err(EvalError::Runtime(
                        "PagedKvCache.append requires 1 argument".to_string(),
                    ));
                }
                match &args[0] {
                    Value::Tensor(t) => {
                        c.borrow_mut().append_tensor(t)?;
                    }
                    Value::Array(arr) => {
                        let data: Vec<f64> = arr.iter().map(|v| match v {
                            Value::Float(f) => Ok(*f),
                            Value::Int(i) => Ok(*i as f64),
                            _ => Err(EvalError::Runtime("append: array must contain numbers".into())),
                        }).collect::<Result<Vec<_>, _>>()?;
                        c.borrow_mut().append(&data)?;
                    }
                    _ => return Err(EvalError::Runtime(
                        "PagedKvCache.append requires a Tensor or Array".to_string(),
                    )),
                }
                Ok(Value::Void)
            }
            (Value::PagedKvCache(c), "as_tensor") => {
                Ok(Value::Tensor(c.borrow().as_tensor()))
            }
            (Value::PagedKvCache(c), "clear") => {
                c.borrow_mut().clear();
                Ok(Value::Void)
            }
            (Value::PagedKvCache(c), "get_token") => {
                if args.len() != 1 {
                    return Err(EvalError::Runtime(
                        "PagedKvCache.get_token requires 1 argument: index".to_string(),
                    ));
                }
                let idx = self.value_to_usize(&args[0])?;
                let token = c.borrow().get_token(idx)?;
                Ok(Value::Tensor(Tensor::from_vec(token, &[c.borrow().dim()])?))
            }

            // AlignedByteSlice methods (Phase 4: alignment-aware bytes)
            (Value::AlignedBytes(a), "as_tensor") => {
                if args.is_empty() || args.len() > 2 {
                    return Err(EvalError::Runtime(
                        "AlignedByteSlice.as_tensor requires 1-2 arguments: shape, [dtype]".to_string(),
                    ));
                }
                let shape = self.value_to_shape(&args[0])?;
                let dtype_str = if args.len() == 2 {
                    match &args[1] {
                        Value::String(s) => (**s).clone(),
                        _ => return Err(EvalError::Runtime("dtype must be a string".into())),
                    }
                } else {
                    "f64".to_string()
                };
                Ok(Value::Tensor(a.as_tensor(&shape, &dtype_str)?))
            }
            (Value::AlignedBytes(a), "was_realigned") => {
                Ok(Value::Bool(a.was_realigned()))
            }
            (Value::AlignedBytes(a), "len") => {
                Ok(Value::Int(a.len() as i64))
            }
            (Value::AlignedBytes(a), "is_empty") => {
                Ok(Value::Bool(a.is_empty()))
            }

            // Array methods
            (Value::Array(arr), "len") => Ok(Value::Int(arr.len() as i64)),

            // String methods
            (Value::String(s), "len") => Ok(Value::Int(s.len() as i64)),
            (Value::String(s), "as_bytes") => {
                Ok(Value::ByteSlice(Rc::new(s.as_bytes().to_vec())))
            }

            // ByteSlice methods (NoGC-safe)
            (Value::ByteSlice(b), "len") => Ok(Value::Int(b.len() as i64)),
            (Value::ByteSlice(b), "is_empty") => Ok(Value::Bool(b.is_empty())),
            (Value::ByteSlice(b), "get") => {
                if args.len() != 1 {
                    return Err(EvalError::Runtime("get requires 1 index argument".into()));
                }
                let idx = self.value_to_usize(&args[0])?;
                if idx >= b.len() {
                    return Err(EvalError::Coded(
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
                    return Err(EvalError::Runtime("slice requires 2 arguments: start, end".into()));
                }
                let start = self.value_to_usize(&args[0])?;
                let end = self.value_to_usize(&args[1])?;
                if start > end || end > b.len() {
                    return Err(EvalError::Runtime(format!(
                        "slice bounds [{}, {}) out of range for ByteSlice of length {}", start, end, b.len()
                    )));
                }
                Ok(Value::ByteSlice(Rc::new(b[start..end].to_vec())))
            }
            (Value::ByteSlice(b), "find_byte") => {
                if args.len() != 1 {
                    return Err(EvalError::Runtime("find_byte requires 1 u8 argument".into()));
                }
                let needle = match &args[0] {
                    Value::U8(v) => *v,
                    Value::Int(v) => *v as u8,
                    _ => return Err(EvalError::Runtime("find_byte requires a byte argument".into())),
                };
                match b.iter().position(|&x| x == needle) {
                    Some(pos) => Ok(Value::Int(pos as i64)),
                    None => Ok(Value::Int(-1)),
                }
            }
            (Value::ByteSlice(b), "split_byte") => {
                if args.len() != 1 {
                    return Err(EvalError::Runtime("split_byte requires 1 u8 argument".into()));
                }
                let delim = match &args[0] {
                    Value::U8(v) => *v,
                    Value::Int(v) => *v as u8,
                    _ => return Err(EvalError::Runtime("split_byte requires a byte argument".into())),
                };
                let parts: Vec<Value> = b.split(|&x| x == delim)
                    .map(|part| Value::ByteSlice(Rc::new(part.to_vec())))
                    .collect();
                Ok(Value::Array(Rc::new(parts)))
            }
            (Value::ByteSlice(b), "trim_ascii") => {
                let trimmed: &[u8] = b.as_slice();
                let start = trimmed.iter().position(|c| !c.is_ascii_whitespace()).unwrap_or(trimmed.len());
                let end = trimmed.iter().rposition(|c| !c.is_ascii_whitespace()).map(|p| p + 1).unwrap_or(start);
                Ok(Value::ByteSlice(Rc::new(trimmed[start..end].to_vec())))
            }
            (Value::ByteSlice(b), "strip_prefix") => {
                if args.len() != 1 {
                    return Err(EvalError::Runtime("strip_prefix requires 1 ByteSlice argument".into()));
                }
                let prefix = match &args[0] {
                    Value::ByteSlice(p) => p.clone(),
                    _ => return Err(EvalError::Runtime("strip_prefix requires a ByteSlice argument".into())),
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
                    return Err(EvalError::Runtime("strip_suffix requires 1 ByteSlice argument".into()));
                }
                let suffix = match &args[0] {
                    Value::ByteSlice(s) => s.clone(),
                    _ => return Err(EvalError::Runtime("strip_suffix requires a ByteSlice argument".into())),
                };
                if b.ends_with(&suffix) {
                    Ok(Value::Enum {
                        enum_name: "Result".into(),
                        variant: "Ok".into(),
                        fields: vec![Value::ByteSlice(Rc::new(b[..b.len() - suffix.len()].to_vec()))],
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
                    return Err(EvalError::Runtime("starts_with requires 1 ByteSlice argument".into()));
                }
                let prefix = match &args[0] {
                    Value::ByteSlice(p) => p.clone(),
                    _ => return Err(EvalError::Runtime("starts_with requires a ByteSlice argument".into())),
                };
                Ok(Value::Bool(b.starts_with(&prefix)))
            }
            (Value::ByteSlice(b), "ends_with") => {
                if args.len() != 1 {
                    return Err(EvalError::Runtime("ends_with requires 1 ByteSlice argument".into()));
                }
                let suffix = match &args[0] {
                    Value::ByteSlice(s) => s.clone(),
                    _ => return Err(EvalError::Runtime("ends_with requires a ByteSlice argument".into())),
                };
                Ok(Value::Bool(b.ends_with(&suffix)))
            }
            (Value::ByteSlice(b), "count_byte") => {
                if args.len() != 1 {
                    return Err(EvalError::Runtime("count_byte requires 1 u8 argument".into()));
                }
                let needle = match &args[0] {
                    Value::U8(v) => *v,
                    Value::Int(v) => *v as u8,
                    _ => return Err(EvalError::Runtime("count_byte requires a byte argument".into())),
                };
                let count = b.iter().filter(|&&x| x == needle).count();
                Ok(Value::Int(count as i64))
            }
            (Value::ByteSlice(b), "as_str_utf8") => {
                match std::str::from_utf8(b) {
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
                                m.insert("error_len".into(), Value::Int(e.error_len().unwrap_or(0) as i64));
                                m
                            },
                        }],
                    }),
                }
            }
            (Value::ByteSlice(b), "eq") => {
                if args.len() != 1 {
                    return Err(EvalError::Runtime("eq requires 1 ByteSlice argument".into()));
                }
                match &args[0] {
                    Value::ByteSlice(other) => Ok(Value::Bool(**b == **other)),
                    _ => Ok(Value::Bool(false)),
                }
            }
            (Value::ByteSlice(b), "as_tensor") => {
                // as_tensor(shape, [dtype])
                if args.is_empty() || args.len() > 2 {
                    return Err(EvalError::Runtime(
                        "as_tensor requires 1-2 arguments: shape, [dtype='f64']".to_string(),
                    ));
                }
                let shape = self.value_to_shape(&args[0])?;
                let dtype = if args.len() == 2 {
                    match &args[1] {
                        Value::String(s) => s.as_str().to_string(),
                        _ => return Err(EvalError::Runtime(
                            "as_tensor: dtype must be a string".to_string(),
                        )),
                    }
                } else {
                    "f64".to_string()
                };
                Ok(Value::Tensor(Tensor::from_bytes(b, &shape, &dtype)?))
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
                    return Err(EvalError::Runtime("eq requires 1 StrView argument".into()));
                }
                match &args[0] {
                    Value::StrView(other) => Ok(Value::Bool(**b == **other)),
                    _ => Ok(Value::Bool(false)),
                }
            }

            // Phase 8: DataFrame methods
            (Value::Struct { name: sname, fields }, method_name)
                if sname == "DataFrame" =>
            {
                match method_name {
                    "nrows" => {
                        Ok(fields.get("__nrows").cloned().unwrap_or(Value::Int(0)))
                    }
                    "ncols" => {
                        // Count fields that are not meta fields (__columns, __nrows).
                        let n = fields.keys().filter(|k| !k.starts_with("__")).count();
                        Ok(Value::Int(n as i64))
                    }
                    "column_names" => {
                        Ok(fields.get("__columns").cloned().unwrap_or(Value::Array(Rc::new(vec![]))))
                    }
                    "column" => {
                        // df.column("salary") → Array of values
                        if args.len() != 1 {
                            return Err(EvalError::Runtime(
                                "DataFrame.column requires 1 argument: column_name".to_string(),
                            ));
                        }
                        let col_name = match &args[0] {
                            Value::String(s) => s.as_ref().clone(),
                            _ => return Err(EvalError::Runtime(
                                "DataFrame.column: column name must be a String".to_string(),
                            )),
                        };
                        fields.get(&col_name).cloned().ok_or_else(|| {
                            EvalError::Runtime(format!("column '{}' not found", col_name))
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
                            return Err(EvalError::Runtime(
                                "DataFrame.to_tensor requires 1 argument: column_names array".to_string(),
                            ));
                        }
                        let col_names: Vec<String> = match &args[0] {
                            Value::Array(arr) => {
                                arr.iter()
                                    .map(|v| match v {
                                        Value::String(s) => Ok(s.as_ref().clone()),
                                        _ => Err(EvalError::Runtime(
                                            "to_tensor: column names must be strings".to_string(),
                                        )),
                                    })
                                    .collect::<Result<Vec<_>, _>>()?
                            }
                            _ => return Err(EvalError::Runtime(
                                "to_tensor: argument must be an array of column names".to_string(),
                            )),
                        };

                        // Rebuild a DataFrame from the Struct fields, then use to_tensor.
                        let _nrows = match fields.get("__nrows") {
                            Some(Value::Int(n)) => *n as usize,
                            _ => 0,
                        };
                        let mut df_cols: Vec<(String, Column)> = Vec::new();
                        for col_name in &col_names {
                            let arr_val = fields.get(col_name).ok_or_else(|| {
                                EvalError::Runtime(format!("column '{}' not found", col_name))
                            })?;
                            let col = match arr_val {
                                Value::Array(arr) => {
                                    let floats: Vec<f64> = arr.iter()
                                        .map(|v| match v {
                                            Value::Float(x) => Ok(*x),
                                            Value::Int(x)   => Ok(*x as f64),
                                            _ => Err(EvalError::Runtime(format!(
                                                "column '{}' contains non-numeric values", col_name
                                            ))),
                                        })
                                        .collect::<Result<Vec<_>, _>>()?;
                                    Column::Float(floats)
                                }
                                _ => return Err(EvalError::Runtime(format!(
                                    "column '{}' has unexpected type", col_name
                                ))),
                            };
                            df_cols.push((col_name.clone(), col));
                        }
                        let df = DataFrame::from_columns(df_cols)
                            .map_err(|e| EvalError::Runtime(format!("DataFrame: {}", e)))?;
                        let col_refs: Vec<&str> = col_names.iter().map(|s| s.as_str()).collect();
                        let t = df.to_tensor(&col_refs)
                            .map_err(|e| EvalError::Runtime(format!("to_tensor: {}", e)))?;
                        Ok(Value::Tensor(t))
                    }
                    other => {
                        return Err(EvalError::Runtime(format!(
                            "no method `{}` on DataFrame", other
                        )));
                    }
                }
            }

            // -- Phase C5: Map method dispatch --
            (Value::Map(m), "insert") => {
                if args.len() != 2 { return Err(EvalError::Runtime("Map.insert requires 2 args: key, value".into())); }
                cjc_runtime::det_map::insert_acyclic(m, args[0].clone(), args[1].clone())
                    .map_err(EvalError::Runtime)?;
                Ok(Value::Void)
            }
            (Value::Map(m), "get") => {
                if args.len() != 1 { return Err(EvalError::Runtime("Map.get requires 1 arg: key".into())); }
                match m.borrow().get(&args[0]) {
                    Some(v) => Ok(v.clone()),
                    None => Ok(Value::Void),
                }
            }
            (Value::Map(m), "remove") => {
                if args.len() != 1 { return Err(EvalError::Runtime("Map.remove requires 1 arg: key".into())); }
                m.borrow_mut().remove(&args[0]);
                Ok(Value::Void)
            }
            (Value::Map(m), "len") => {
                Ok(Value::Int(m.borrow().len() as i64))
            }
            (Value::Map(m), "contains_key") | (Value::Map(m), "contains") => {
                if args.len() != 1 { return Err(EvalError::Runtime("contains_key requires 1 arg: key".into())); }
                Ok(Value::Bool(m.borrow().contains_key(&args[0])))
            }
            (Value::Map(m), "keys") => {
                Ok(Value::Array(Rc::new(m.borrow().keys())))
            }
            (Value::Map(m), "values") => {
                Ok(Value::Array(Rc::new(m.borrow().values_vec())))
            }
            // Set methods (Set is a Map with all values = Void)
            (Value::Map(m), "add") => {
                if args.len() != 1 { return Err(EvalError::Runtime("Set.add requires 1 arg: value".into())); }
                cjc_runtime::det_map::insert_acyclic(m, args[0].clone(), Value::Void)
                    .map_err(EvalError::Runtime)?;
                Ok(Value::Void)
            }
            (Value::Map(m), "to_array") => {
                Ok(Value::Array(Rc::new(m.borrow().keys())))
            }

            // -- Phase C1: GradGraph method dispatch --
            (Value::GradGraph(inner), method) => {
                match method {
                    "parameter" => {
                        if args.len() != 1 { return Err(EvalError::Runtime("parameter requires 1 arg: Tensor".into())); }
                        let t = match &args[0] { Value::Tensor(t) => t.clone(), _ => return Err(EvalError::Runtime("expected Tensor".into())) };
                        let mut borrow = inner.borrow_mut();
                        let graph = borrow.downcast_mut::<cjc_ad::GradGraph>().ok_or_else(|| EvalError::Runtime("expected GradGraph object".into()))?;
                        Ok(Value::Int(graph.parameter(t) as i64))
                    }
                    "input" => {
                        if args.len() != 1 { return Err(EvalError::Runtime("input requires 1 arg: Tensor".into())); }
                        let t = match &args[0] { Value::Tensor(t) => t.clone(), _ => return Err(EvalError::Runtime("expected Tensor".into())) };
                        let mut borrow = inner.borrow_mut();
                        let graph = borrow.downcast_mut::<cjc_ad::GradGraph>().ok_or_else(|| EvalError::Runtime("expected GradGraph object".into()))?;
                        Ok(Value::Int(graph.input(t) as i64))
                    }
                    "add" | "sub" | "mul" | "div" | "matmul" => {
                        if args.len() != 2 { return Err(EvalError::Runtime(format!("{method} requires 2 args: node_a, node_b"))); }
                        let a = match &args[0] { Value::Int(i) => *i as usize, _ => return Err(EvalError::Runtime("expected Int (node index)".into())) };
                        let b = match &args[1] { Value::Int(i) => *i as usize, _ => return Err(EvalError::Runtime("expected Int (node index)".into())) };
                        let mut borrow = inner.borrow_mut();
                        let graph = borrow.downcast_mut::<cjc_ad::GradGraph>().ok_or_else(|| EvalError::Runtime("expected GradGraph object".into()))?;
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
                    "neg" | "sum" | "mean" | "sigmoid" | "relu" | "tanh" | "sin" | "cos" | "sqrt" | "exp" | "ln" => {
                        if args.len() != 1 { return Err(EvalError::Runtime(format!("{method} requires 1 arg: node_index"))); }
                        let a = match &args[0] { Value::Int(i) => *i as usize, _ => return Err(EvalError::Runtime("expected Int (node index)".into())) };
                        let mut borrow = inner.borrow_mut();
                        let graph = borrow.downcast_mut::<cjc_ad::GradGraph>().ok_or_else(|| EvalError::Runtime("expected GradGraph object".into()))?;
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
                        if args.len() != 2 { return Err(EvalError::Runtime("pow requires 2 args: node_index, exponent".into())); }
                        let a = match &args[0] { Value::Int(i) => *i as usize, _ => return Err(EvalError::Runtime("expected Int".into())) };
                        let n = match &args[1] { Value::Float(f) => *f, Value::Int(i) => *i as f64, _ => return Err(EvalError::Runtime("expected number".into())) };
                        let mut borrow = inner.borrow_mut();
                        let graph = borrow.downcast_mut::<cjc_ad::GradGraph>().ok_or_else(|| EvalError::Runtime("expected GradGraph object".into()))?;
                        Ok(Value::Int(graph.pow(a, n) as i64))
                    }
                    "scalar_mul" => {
                        if args.len() != 2 { return Err(EvalError::Runtime("scalar_mul requires 2 args: node_index, scalar".into())); }
                        let a = match &args[0] { Value::Int(i) => *i as usize, _ => return Err(EvalError::Runtime("expected Int".into())) };
                        let s = match &args[1] { Value::Float(f) => *f, Value::Int(i) => *i as f64, _ => return Err(EvalError::Runtime("expected number".into())) };
                        let mut borrow = inner.borrow_mut();
                        let graph = borrow.downcast_mut::<cjc_ad::GradGraph>().ok_or_else(|| EvalError::Runtime("expected GradGraph object".into()))?;
                        Ok(Value::Int(graph.scalar_mul(a, s) as i64))
                    }
                    "mlp_layer" => {
                        if args.len() != 4 { return Err(EvalError::Runtime("mlp_layer requires 4 args: input, weight, bias, activation_str".into())); }
                        let input = match &args[0] { Value::Int(i) => *i as usize, _ => return Err(EvalError::Runtime("expected Int".into())) };
                        let weight = match &args[1] { Value::Int(i) => *i as usize, _ => return Err(EvalError::Runtime("expected Int".into())) };
                        let bias = match &args[2] { Value::Int(i) => *i as usize, _ => return Err(EvalError::Runtime("expected Int".into())) };
                        let act_str = match &args[3] { Value::String(s) => s.as_str(), _ => return Err(EvalError::Runtime("expected String for activation".into())) };
                        let activation = match act_str {
                            "tanh" => cjc_ad::pinn::Activation::Tanh,
                            "sigmoid" => cjc_ad::pinn::Activation::Sigmoid,
                            "relu" => cjc_ad::pinn::Activation::Relu,
                            "none" | "" => cjc_ad::pinn::Activation::None,
                            _ => return Err(EvalError::Runtime(format!("unknown activation: {act_str}"))),
                        };
                        let mut borrow = inner.borrow_mut();
                        let graph = borrow.downcast_mut::<cjc_ad::GradGraph>().ok_or_else(|| EvalError::Runtime("expected GradGraph object".into()))?;
                        Ok(Value::Int(graph.mlp_layer(input, weight, bias, activation) as i64))
                    }
                    "backward" => {
                        if args.len() != 1 { return Err(EvalError::Runtime("backward requires 1 arg: loss_node_index".into())); }
                        let loss_idx = match &args[0] { Value::Int(i) => *i as usize, _ => return Err(EvalError::Runtime("expected Int".into())) };
                        let mut borrow = inner.borrow_mut();
                        let graph = borrow.downcast_mut::<cjc_ad::GradGraph>().ok_or_else(|| EvalError::Runtime("expected GradGraph object".into()))?;
                        graph.backward(loss_idx);
                        Ok(Value::Void)
                    }
                    "value" => {
                        if args.len() != 1 { return Err(EvalError::Runtime("value requires 1 arg: node_index".into())); }
                        let idx = match &args[0] { Value::Int(i) => *i as usize, _ => return Err(EvalError::Runtime("expected Int".into())) };
                        let borrow = inner.borrow();
                        let graph = borrow.downcast_ref::<cjc_ad::GradGraph>().ok_or_else(|| EvalError::Runtime("expected GradGraph object".into()))?;
                        Ok(Value::Float(graph.value(idx)))
                    }
                    "tensor" => {
                        if args.len() != 1 { return Err(EvalError::Runtime("tensor requires 1 arg: node_index".into())); }
                        let idx = match &args[0] { Value::Int(i) => *i as usize, _ => return Err(EvalError::Runtime("expected Int".into())) };
                        let borrow = inner.borrow();
                        let graph = borrow.downcast_ref::<cjc_ad::GradGraph>().ok_or_else(|| EvalError::Runtime("expected GradGraph object".into()))?;
                        Ok(Value::Tensor(graph.tensor(idx)))
                    }
                    "grad" => {
                        if args.len() != 1 { return Err(EvalError::Runtime("grad requires 1 arg: node_index".into())); }
                        let idx = match &args[0] { Value::Int(i) => *i as usize, _ => return Err(EvalError::Runtime("expected Int".into())) };
                        let borrow = inner.borrow();
                        let graph = borrow.downcast_ref::<cjc_ad::GradGraph>().ok_or_else(|| EvalError::Runtime("expected GradGraph object".into()))?;
                        match graph.grad(idx) {
                            Some(t) => Ok(Value::Tensor(t)),
                            None => Ok(Value::Void),
                        }
                    }
                    "set_tensor" => {
                        if args.len() != 2 { return Err(EvalError::Runtime("set_tensor requires 2 args: node_index, tensor".into())); }
                        let idx = match &args[0] { Value::Int(i) => *i as usize, _ => return Err(EvalError::Runtime("expected Int".into())) };
                        let t = match &args[1] { Value::Tensor(t) => t.clone(), _ => return Err(EvalError::Runtime("expected Tensor".into())) };
                        let mut borrow = inner.borrow_mut();
                        let graph = borrow.downcast_mut::<cjc_ad::GradGraph>().ok_or_else(|| EvalError::Runtime("expected GradGraph object".into()))?;
                        graph.set_tensor(idx, t);
                        Ok(Value::Void)
                    }
                    "zero_grad" => {
                        if !args.is_empty() { return Err(EvalError::Runtime("zero_grad takes 0 arguments".into())); }
                        let mut borrow = inner.borrow_mut();
                        let graph = borrow.downcast_mut::<cjc_ad::GradGraph>().ok_or_else(|| EvalError::Runtime("expected GradGraph object".into()))?;
                        graph.zero_grad();
                        Ok(Value::Void)
                    }
                    "backward_collect" => {
                        // backward_collect(loss_idx, param_indices_array) → Array of Tensors
                        if args.len() != 2 { return Err(EvalError::Runtime("backward_collect requires 2 args: loss_idx, param_indices".into())); }
                        let loss_idx = match &args[0] { Value::Int(i) => *i as usize, _ => return Err(EvalError::Runtime("expected Int".into())) };
                        let indices: Vec<usize> = match &args[1] {
                            Value::Array(arr) => arr.iter().map(|v| match v { Value::Int(i) => Ok(*i as usize), _ => Err(EvalError::Runtime("expected Int in indices array".into())) }).collect::<Result<Vec<_>, _>>()?,
                            _ => return Err(EvalError::Runtime("expected Array of param indices".into())),
                        };
                        let mut borrow = inner.borrow_mut();
                        let graph = borrow.downcast_mut::<cjc_ad::GradGraph>().ok_or_else(|| EvalError::Runtime("expected GradGraph object".into()))?;
                        let grads = graph.backward_collect(loss_idx, &indices);
                        let values: Vec<Value> = grads.into_iter().map(|opt| match opt {
                            Some(t) => Value::Tensor(t),
                            None => Value::Void,
                        }).collect();
                        Ok(Value::Array(std::rc::Rc::new(values)))
                    }
                    "jacobian" => {
                        if args.len() != 2 { return Err(EvalError::Runtime("jacobian requires 2 args: output_idx, param_idx".into())); }
                        let output_idx = match &args[0] { Value::Int(i) => *i as usize, _ => return Err(EvalError::Runtime("expected Int".into())) };
                        let param_idx = match &args[1] { Value::Int(i) => *i as usize, _ => return Err(EvalError::Runtime("expected Int".into())) };
                        let mut borrow = inner.borrow_mut();
                        let graph = borrow.downcast_mut::<cjc_ad::GradGraph>().ok_or_else(|| EvalError::Runtime("expected GradGraph object".into()))?;
                        let jac = graph.jacobian(output_idx, param_idx);
                        Ok(Value::Tensor(jac))
                    }
                    "hessian_diag" => {
                        if args.len() < 2 || args.len() > 3 { return Err(EvalError::Runtime("hessian_diag requires 2-3 args: loss_idx, param_idx[, eps (unused)]".into())); }
                        let loss_idx = match &args[0] { Value::Int(i) => *i as usize, _ => return Err(EvalError::Runtime("expected Int".into())) };
                        let param_idx = match &args[1] { Value::Int(i) => *i as usize, _ => return Err(EvalError::Runtime("expected Int".into())) };
                        // Exact since journal 0048 (forward-over-reverse). The
                        // finite-difference step `eps` is still accepted, so older
                        // scripts run, and is not used.
                        if args.len() == 3 && !matches!(args[2], Value::Float(_)) {
                            return Err(EvalError::Runtime("expected Float for eps".into()));
                        }
                        let borrow = inner.borrow();
                        let graph = borrow.downcast_ref::<cjc_ad::GradGraph>().ok_or_else(|| EvalError::Runtime("expected GradGraph object".into()))?;
                        let hd = graph.hessian_diag(loss_idx, param_idx).map_err(|e| EvalError::Runtime(format!("hessian_diag: {e}")))?;
                        Ok(Value::Tensor(hd))
                    }
                    _ => Err(EvalError::Runtime(format!("no method `{method}` on GradGraph"))),
                }
            }

            // -- Phase C2: OptimizerState method dispatch --
            (Value::OptimizerState(inner), "step") => {
                if args.len() != 2 {
                    return Err(EvalError::Runtime("step requires 2 args: params_tensor, grads_tensor".into()));
                }
                let params_t = match &args[0] { Value::Tensor(t) => t.clone(), _ => return Err(EvalError::Runtime("expected Tensor for params".into())) };
                let grads_t = match &args[1] { Value::Tensor(t) => t.clone(), _ => return Err(EvalError::Runtime("expected Tensor for grads".into())) };
                let mut params = params_t.to_vec();
                let grads = grads_t.to_vec();
                if params.len() != grads.len() {
                    return Err(EvalError::Runtime("params and grads must have same length".into()));
                }
                let mut borrow = inner.borrow_mut();
                // Try Adam first, then SGD
                if let Some(adam) = borrow.downcast_mut::<cjc_runtime::ml::AdamState>() {
                    if params.len() != adam.m.len() {
                        return Err(EvalError::Runtime(format!(
                            "param size mismatch: optimizer expects {}, got {}",
                            adam.m.len(), params.len()
                        )));
                    }
                    cjc_runtime::ml::adam_step(&mut params, &grads, adam);
                } else if let Some(sgd) = borrow.downcast_mut::<cjc_runtime::ml::SgdState>() {
                    if params.len() != sgd.velocity.len() {
                        return Err(EvalError::Runtime(format!(
                            "param size mismatch: optimizer expects {}, got {}",
                            sgd.velocity.len(), params.len()
                        )));
                    }
                    cjc_runtime::ml::sgd_step(&mut params, &grads, sgd);
                } else {
                    return Err(EvalError::Runtime("unknown optimizer type".into()));
                }
                Ok(Value::Tensor(Tensor::from_vec(params, params_t.shape())?))
            }
            (Value::OptimizerState(_), method) => {
                Err(EvalError::Runtime(format!("no method `{method}` on OptimizerState")))
            }

            // -- TidyView dispatch (all tidy verbs) --
            (Value::TidyView(inner), _) => {
                match tidy_dispatch::dispatch_tidy_method(inner, method, &args) {
                    Ok(Some(Value::String(s))) if method == "print" => {
                        // print returns a formatted string; output it
                        let line = s.as_ref().clone();
                        println!("{line}");
                        self.output.push(line);
                        Ok(Value::Void)
                    }
                    Ok(Some(val)) => Ok(val),
                    Ok(None) => Err(EvalError::Runtime(format!(
                        "no method `{method}` on TidyView"
                    ))),
                    Err(msg) => Err(EvalError::Runtime(msg)),
                }
            }

            // -- GroupedTidyView dispatch --
            (Value::GroupedTidyView(inner), _) => {
                match tidy_dispatch::dispatch_grouped_method(inner, method, &args) {
                    Ok(Some(val)) => Ok(val),
                    Ok(None) => Err(EvalError::Runtime(format!(
                        "no method `{method}` on GroupedTidyView"
                    ))),
                    Err(msg) => Err(EvalError::Runtime(msg)),
                }
            }

            // -- VizorPlot dispatch --
            (Value::VizorPlot(inner), _) => {
                match vizor_dispatch::dispatch_vizor_method(inner, method, &args) {
                    Ok(Some(val)) => Ok(val),
                    Ok(None) => Err(EvalError::Runtime(format!(
                        "no method `{method}` on VizorPlot"
                    ))),
                    Err(msg) => Err(EvalError::Runtime(msg)),
                }
            }

            // Struct: try qualified method lookup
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
                    Err(EvalError::Runtime(format!(
                        "no method `{method}` on struct `{sname}`"
                    )))
                }
            }

            _ => cjc_runtime::methods::dispatch(&receiver, method, &args, EvalError::Runtime, |name, args| {
                self.call_function(name, args)
            })
            .unwrap_or_else(|| {
                Err(EvalError::Runtime(format!("no method `{method}` on type {}", receiver.type_name())))
            }),
        }
    }

    /// Change the limit on nested calls, for an embedder that runs programs on a small stack.
    /// The default is [`cjc_runtime::call_stack::MAX_CALL_DEPTH`].
    pub fn set_max_call_depth(&mut self, limit: usize) {
        self.max_call_depth = limit;
    }

    fn call_function(&mut self, name: &str, args: &[Value]) -> EvalResult {
        if self.call_depth >= self.max_call_depth {
            return Err(EvalError::Coded(
                cjc_diag::ErrorCode::E8003,
                cjc_runtime::call_stack::depth_error(name, self.max_call_depth),
            ));
        }
        self.call_depth += 1;
        let own = self.scopes.len();
        let caller = self.call_scopes;
        self.call_scopes = Some(CallScopes { top: caller.map_or(own, |c| c.top), own });
        let result = self.run_function(name, args);
        self.call_scopes = caller;
        self.call_depth -= 1;
        result
    }

    /// Run a function, and the functions it tail-calls, in a loop.
    fn run_function(&mut self, name: &str, args: &[Value]) -> EvalResult {
        let mut current_name: Cow<'_, str> = Cow::Borrowed(name);
        let mut current_args: Cow<'_, [Value]> = Cow::Borrowed(args);
        // Decorated functions that ended in a tail call and still wait for their result.
        let mut waiting: Vec<DecoratedCall> = Vec::new();
        // What is declared for the first of these functions that must return a float: the result
        // of a tail call is its result too.
        let mut returns_float: Option<String> = None;

        loop {
            let (name, args) = (current_name.as_ref(), current_args.as_ref());
            let func = self.functions.get(name).cloned().ok_or_else(|| {
                EvalError::Runtime(format!("undefined function `{name}`"))
            })?;

            // Check if the function has a variadic parameter (must be last).
            let has_variadic = func.params.last().map_or(false, |p| p.is_variadic);
            // Count required params (those without defaults, excluding variadic which accepts 0+).
            let required = func.params.iter()
                .filter(|p| p.default.is_none() && !p.is_variadic)
                .count();
            let max_positional = if has_variadic {
                usize::MAX // variadic accepts unlimited args
            } else {
                func.params.len()
            };
            if args.len() < required || args.len() > max_positional {
                return Err(EvalError::Runtime(format!(
                    "function `{}` expects {}{} arguments, got {}",
                    cjc_runtime::value::shown_name(name),
                    required,
                    if !has_variadic && required < func.params.len() {
                        format!("-{}", func.params.len())
                    } else if has_variadic {
                        "+".to_string()
                    } else {
                        String::new()
                    },
                    args.len()
                )));
            }

            // --- Decorator: @memoize — check cache before executing ---
            let has_memoize = func.decorators.iter().any(|d| d.name.name == "memoize");
            let has_trace = func.decorators.iter().any(|d| d.name.name == "trace");

            // The key is taken before the call, which may change a map in `args`.
            let memo_key = if has_memoize { cjc_snap::memo_key(name, args) } else { None };
            if let Some(key) = &memo_key {
                if let Some(cached) = self.memo_cache.get(key).cloned() {
                    if has_trace {
                        let args_str: Vec<String> = args.iter().map(|a| format!("{a:?}")).collect();
                        self.output.push(format!("[trace] {}({}) => {:?} (cached)", name, args_str.join(", "), cached));
                    }
                    self.finish_decorated(waiting, &cached);
                    return Ok(cached);
                }
            }

            // --- Decorator: @trace — log entry ---
            if has_trace {
                let args_str: Vec<String> = args.iter().map(|a| format!("{a:?}")).collect();
                self.output.push(format!("[trace] {}({}) enter", name, args_str.join(", ")));
            }
            if has_trace || memo_key.is_some() {
                waiting.push(DecoratedCall { traced_name: has_trace.then(|| name.to_string()), memo_key });
            }

            self.push_scope();

            // Bind parameters: use provided args, then fall back to defaults.
            // Variadic params collect remaining args into an array.
            for (i, param) in func.params.iter().enumerate() {
                let float = float_of(&param.ty);
                let what = || float.map(|ty| declared::parameter(shown_name(name), &param.name.name, ty));
                let val = if param.is_variadic {
                    for value in &args[i..] {
                        self.leave_on_error(check_float(value, what))?;
                    }
                    // Pack all remaining args into a deterministic array.
                    let rest: Vec<Value> = args[i..].to_vec();
                    Value::Array(Rc::new(rest))
                } else if i < args.len() {
                    args[i].clone()
                } else if let Some(ref default_expr) = param.default {
                    self.eval_expr(default_expr)?
                } else {
                    return Err(EvalError::Runtime(format!(
                        "missing required argument `{}`", param.name.name
                    )));
                };
                if param.is_variadic {
                    self.define(&param.name.name, val);
                } else {
                    self.leave_on_error(check_float(&val, what))?;
                    self.define_variable(&param.name.name, val, float);
                }
            }

            // Execute body, catching Return errors.
            let result = match self.exec_block_inner(&func.body, true) {
                Ok(val) => val,
                Err(EvalError::Return(val)) => val,
                Err(EvalError::TailCall { name, args }) => {
                    self.pop_scope();
                    if returns_float.is_none() {
                        returns_float = Self::float_result(&func, &current_name);
                    }
                    current_name = Cow::Owned(name);
                    current_args = Cow::Owned(args);
                    continue;
                }
                Err(e) => {
                    self.pop_scope();
                    return Err(e);
                }
            };

            self.pop_scope();

            check_float(&result, || returns_float.or_else(|| Self::float_result(&func, &current_name)))?;
            self.finish_decorated(waiting, &result);
            return Ok(result);
        }
    }

    /// Leave the scope of a function whose arguments are being bound, if `result` is an error.
    fn leave_on_error(&mut self, result: Result<(), EvalError>) -> Result<(), EvalError> {
        if result.is_err() {
            self.pop_scope();
        }
        result
    }

    /// What is declared, if `func` must return a float.
    fn float_result(func: &FnDecl, name: &str) -> Option<String> {
        let ty = float_of(func.return_type.as_ref()?)?;
        Some(declared::result(shown_name(name), ty))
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

    fn eval_field(&mut self, object: &Expr, field: &str) -> EvalResult {
        if let Some(Value::Struct { fields, .. }) = self.place(object) {
            if let Some(v) = fields.get(field) {
                return Ok(v.clone());
            }
        }
        let obj = self.eval_expr(object)?;
        Self::field_of(&obj, field)
    }

    /// The value of a variable, or of a field of a record in one, where it is. Evaluating it instead
    /// copies the whole record.
    fn place(&self, e: &Expr) -> Option<&Value> {
        match &e.kind {
            ExprKind::Ident(id) => self.lookup(&id.name),
            ExprKind::Field { object, name } => match self.place(object)? {
                Value::Struct { fields, .. } => fields.get(&name.name),
                _ => None,
            },
            _ => None,
        }
    }

    fn field_of(obj: &Value, field: &str) -> EvalResult {
        match obj {
            Value::Struct { fields, name, .. } => {
                fields.get(field).cloned().ok_or_else(|| {
                    EvalError::Runtime(format!("no field `{field}` on struct `{name}`"))
                })
            }
            Value::Tensor(t) => match field {
                "shape" => {
                    let shape_vals: Vec<Value> =
                        t.shape().iter().map(|&d| Value::Int(d as i64)).collect();
                    Ok(Value::Array(Rc::new(shape_vals)))
                }
                _ => Err(EvalError::Runtime(format!(
                    "no field `{field}` on Tensor"
                ))),
            },
            Value::Array(arr) => match field {
                "len" => Ok(Value::Int(arr.len() as i64)),
                _ => Err(EvalError::Runtime(format!(
                    "no field `{field}` on Array"
                ))),
            },
            Value::Tuple(elems) => {
                // Tuple field access: t.0, t.1, etc.
                if let Ok(idx) = field.parse::<usize>() {
                    if idx < elems.len() {
                        Ok(elems[idx].clone())
                    } else {
                        Err(EvalError::Coded(
                            cjc_diag::ErrorCode::E8001,
                            format!(
                                "tuple index {idx} out of bounds for tuple of length {}",
                                elems.len()
                            ),
                        ))
                    }
                } else {
                    Err(EvalError::Runtime(format!(
                        "no field `{field}` on Tuple"
                    )))
                }
            },
            _ => Err(EvalError::Runtime(format!(
                "cannot access field `{field}` on {}",
                obj.type_name()
            ))),
        }
    }

    // -- Indexing ------------------------------------------------------------

    fn eval_index(&mut self, object: &Expr, index: &Expr) -> EvalResult {
        let obj = self.eval_expr(object)?;
        let idx = self.eval_expr(index)?;
        Self::element_of(&obj, &idx)
    }

    fn element_of(obj: &Value, idx: &Value) -> EvalResult {
        match (obj, idx) {
            (Value::Array(arr), Value::Int(i)) => {
                let i = *i as usize;
                arr.get(i).cloned().ok_or_else(|| {
                    EvalError::Coded(
                        cjc_diag::ErrorCode::E8001,
                        format!(
                            "index {i} out of bounds for array of length {}",
                            arr.len()
                        ),
                    )
                })
            }
            (Value::Tensor(t), Value::Int(i)) => {
                // 1-D tensor indexing: t[i]
                let i = *i as usize;
                if t.ndim() == 1 {
                    Ok(Value::Float(t.get(&[i])?))
                } else {
                    Err(EvalError::Runtime(
                        "use multi-index for tensors with ndim > 1".to_string(),
                    ))
                }
            }
            _ => Err(EvalError::Runtime(format!(
                "cannot index {} with {}",
                obj.type_name(),
                idx.type_name()
            ))),
        }
    }

    fn eval_multi_index(&mut self, object: &Expr, indices: &[Expr]) -> EvalResult {
        let obj = self.eval_expr(object)?;
        let mut idx_vals = Vec::with_capacity(indices.len());
        for idx_expr in indices {
            let v = self.eval_expr(idx_expr)?;
            match v {
                Value::Int(i) => idx_vals.push(i as usize),
                _ => {
                    return Err(EvalError::Runtime(format!(
                        "index must be Int, got {}",
                        v.type_name()
                    )));
                }
            }
        }

        match &obj {
            Value::Tensor(t) => Ok(Value::Float(t.get(&idx_vals)?)),
            _ => Err(EvalError::Runtime(format!(
                "multi-index not supported on {}",
                obj.type_name()
            ))),
        }
    }

    // -- Assignment ---------------------------------------------------------

    /// The variable that `target` is a part of. Evaluates the indices, from left to right.
    fn place_steps<'e>(&mut self, target: &'e Expr, steps: &mut Path<'e>) -> Result<&'e str, EvalError> {
        match &target.kind {
            ExprKind::Ident(id) => Ok(&id.name),
            ExprKind::Field { object, name } => {
                let root = self.place_steps(object, steps)?;
                steps.push(Step::Field(&name.name));
                Ok(root)
            }
            ExprKind::Index { object, index } => {
                let root = self.place_steps(object, steps)?;
                let index = self.eval_expr(index)?;
                steps.push(Self::index_step(&index)?);
                Ok(root)
            }
            _ => Err(EvalError::Runtime("invalid assignment target".to_string())),
        }
    }

    fn index_step(index: &Value) -> Result<Step<'static>, EvalError> {
        match index {
            Value::Int(i) => Ok(Step::Index(*i as usize)),
            _ => Err(EvalError::Runtime("index must be Int".to_string())),
        }
    }

    /// The declared type of this field, if it is a type of floats.
    fn float_field(structs: &BTreeMap<String, StructDecl>, owner: &str, field: &str) -> Option<declared::FloatType> {
        float_of(&structs.get(owner)?.fields.iter().find(|f| f.name.name == field)?.ty)
    }

    /// Writes in place. A clone of the variable would be a second handle, and copy-on-write would
    /// then copy the whole value on every write.
    fn assign_part(&mut self, root: &str, path: &Path, val: Value) -> Result<(), EvalError> {
        // Not `lookup_mut`: that borrows `record_names` too.
        let Some(root) = visible_mut(&mut self.scopes, self.call_scopes).find_map(|scope| scope.get_mut(root)) else {
            return Err(EvalError::Runtime(format!("undefined variable `{root}`")));
        };
        let refuse = |owner: &str, field: &str, n: i64| {
            let ty = Self::float_field(&self.struct_defs, owner, field)?;
            Some(declared::not_a_float(n, &declared::field(owner, field, ty)))
        };
        place::assign_declared(&mut root.value, path, val, |name| self.record_names.contains(name), refuse).map_err(|e| match e {
            PlaceError::OutOfBounds(text) => EvalError::Coded(cjc_diag::ErrorCode::E8001, text),
            PlaceError::Other(text) => EvalError::Runtime(text),
        })
    }

    /// `target op= value` where the indices are computed once, before `value`. HIR does the same
    /// with a `let` for each index.
    fn eval_op_assign(&mut self, op: BinOp, target: &Expr, value: &Expr) -> EvalResult {
        let Some((root, indices)) = target.place() else {
            return Err(EvalError::Runtime("invalid assignment target".to_string()));
        };
        let indices = indices.into_iter().map(|i| self.eval_expr(i)).collect::<Result<Vec<_>, _>>()?;
        let current = self.read_place(target, &mut indices.iter())?;
        let rhs = self.eval_expr(value)?;
        let result = self.eval_binary_values(op, current, rhs)?;
        let mut path = Path::new();
        let mut left = indices.iter();
        Self::place_steps_at(target, &mut left, &mut path)?;
        self.assign_part(&root.name, &path, result)?;
        Ok(Value::Void)
    }

    /// The value at `target`, with the indices already computed.
    fn read_place<'v>(&mut self, target: &Expr, indices: &mut impl Iterator<Item = &'v Value>) -> EvalResult {
        match &target.kind {
            ExprKind::Field { object, name } => {
                let object = self.read_place(object, indices)?;
                Self::field_of(&object, &name.name)
            }
            ExprKind::Index { object, .. } => {
                let object = self.read_place(object, indices)?;
                let index = indices.next().expect("one value for each index");
                Self::element_of(&object, index)
            }
            _ => self.eval_expr(target),
        }
    }

    /// As [`Self::place_steps`], with the indices already computed.
    fn place_steps_at<'e, 'v>(
        target: &'e Expr,
        indices: &mut impl Iterator<Item = &'v Value>,
        steps: &mut Path<'e>,
    ) -> Result<(), EvalError> {
        match &target.kind {
            ExprKind::Field { object, name } => {
                Self::place_steps_at(object, indices, steps)?;
                steps.push(Step::Field(&name.name));
            }
            ExprKind::Index { object, .. } => {
                Self::place_steps_at(object, indices, steps)?;
                steps.push(Self::index_step(indices.next().expect("one value for each index"))?);
            }
            _ => {}
        }
        Ok(())
    }

    fn exec_assign(&mut self, target: &Expr, val: Value) -> Result<(), EvalError> {
        match &target.kind {
            ExprKind::Ident(id) => self.assign(&id.name, val),
            ExprKind::Field { .. } | ExprKind::Index { .. } => {
                let mut path = Path::new();
                let root = self.place_steps(target, &mut path)?;
                self.assign_part(root, &path, val)
            }
            _ => Err(EvalError::Runtime(
                "invalid assignment target".to_string(),
            )),
        }
    }

    // -- Pipe operator ------------------------------------------------------

    fn eval_pipe(&mut self, left: &Expr, right: &Expr) -> EvalResult {
        // `a |> f(b, c)` desugars to `f(a, b, c)`.
        let left_val = self.eval_expr(left)?;

        match &right.kind {
            ExprKind::Call { callee, args } => {
                // Insert `left_val` as the first argument.
                let mut new_args = Vec::with_capacity(args.len() + 1);
                new_args.push(left_val);
                for arg in args {
                    new_args.push(self.eval_expr(&arg.value)?);
                }

                match &callee.kind {
                    ExprKind::Ident(id) => self.dispatch_call(&id.name, new_args),
                    ExprKind::Field { object, name } => {
                        if let ExprKind::Ident(obj_id) = &object.kind {
                            let qualified = format!("{}.{}", obj_id.name, name.name);
                            if self.is_known_builtin(&qualified)
                                || self.functions.contains_key(&qualified)
                            {
                                return self.dispatch_call(&qualified, new_args);
                            }
                        }
                        let obj_val = self.eval_expr(object)?;
                        self.dispatch_method(obj_val, &name.name, new_args)
                    }
                    _ => {
                        let callee_val = self.eval_expr(callee)?;
                        match callee_val {
                            Value::Fn(fv) => self.call_function(&fv.name, &new_args),
                            _ => Err(EvalError::Runtime(
                                "pipe target must be a function call".to_string(),
                            )),
                        }
                    }
                }
            }
            ExprKind::Ident(id) => {
                // `a |> f` is shorthand for `f(a)`.
                self.dispatch_call(&id.name, vec![left_val])
            }
            _ => Err(EvalError::Runtime(
                "right side of pipe must be a function call or identifier".to_string(),
            )),
        }
    }

    // -- Value conversion helpers -------------------------------------------

    /// The checked arguments of `t.set(indices, value)`.
    fn tensor_set_args(&self, args: &[Value]) -> Result<(Vec<usize>, f64), EvalError> {
        if args.len() != 2 {
            return Err(EvalError::Runtime(
                "set requires 2 arguments: indices and value".to_string(),
            ));
        }
        let indices = self.value_to_usize_vec(&args[0])?;
        match &args[1] {
            Value::Float(f) => Ok((indices, *f)),
            Value::Int(i) => Ok((indices, *i as f64)),
            _ => Err(EvalError::Runtime("set value must be a number".to_string())),
        }
    }

    fn value_to_shape(&self, val: &Value) -> Result<Vec<usize>, EvalError> {
        match val {
            Value::Array(arr) => {
                let mut shape = Vec::with_capacity(arr.len());
                for v in arr.iter() {
                    shape.push(self.value_to_usize(v)?);
                }
                Ok(shape)
            }
            _ => Err(EvalError::Runtime(format!(
                "expected Array for shape, got {}",
                val.type_name()
            ))),
        }
    }

    fn value_to_usize(&self, val: &Value) -> Result<usize, EvalError> {
        match val {
            Value::Int(i) => {
                if *i < 0 {
                    Err(EvalError::Runtime(format!(
                        "expected non-negative integer, got {i}"
                    )))
                } else {
                    Ok(*i as usize)
                }
            }
            _ => Err(EvalError::Runtime(format!(
                "expected Int, got {}",
                val.type_name()
            ))),
        }
    }

    fn value_to_usize_vec(&self, val: &Value) -> Result<Vec<usize>, EvalError> {
        match val {
            Value::Array(arr) => {
                let mut indices = Vec::with_capacity(arr.len());
                for v in arr.iter() {
                    indices.push(self.value_to_usize(v)?);
                }
                Ok(indices)
            }
            _ => Err(EvalError::Runtime(format!(
                "expected Array for indices, got {}",
                val.type_name()
            ))),
        }
    }

    fn value_to_tensor<'a>(&self, val: &'a Value) -> Result<&'a Tensor, EvalError> {
        match val {
            Value::Tensor(t) => Ok(t),
            _ => Err(EvalError::Runtime(format!(
                "expected Tensor, got {}",
                val.type_name()
            ))),
        }
    }

}

// ---------------------------------------------------------------------------
// Phase 8 helpers
// ---------------------------------------------------------------------------

/// Convert a `cjc_data::DataFrame` into a `Value::Struct` with name
/// `"DataFrame"`. Each column becomes a named field:
/// - `Float` column → `Value::Array` of `Value::Float`
/// - `Int`   column → `Value::Array` of `Value::Int`
/// - `Str`   column → `Value::Array` of `Value::String`
/// - `Bool`  column → `Value::Array` of `Value::Bool`
///
/// Convert a [`cjc_ad::pinn::PinnResult`] into a `Value::Struct`.
fn pinn_result_to_value(struct_name: &str, r: &cjc_ad::pinn::PinnResult) -> Value {
    use std::collections::BTreeMap;
    let mut fields = BTreeMap::new();
    fields.insert("l2_error".into(), Value::Float(r.l2_error.unwrap_or(f64::NAN)));
    fields.insert("max_error".into(), Value::Float(r.max_error.unwrap_or(f64::NAN)));
    fields.insert("mean_residual".into(), Value::Float(r.mean_residual));
    fields.insert("n_epochs".into(), Value::Int(r.history.len() as i64));
    // Loss history as array of floats
    let loss_arr: Vec<Value> = r.history.iter().map(|h| Value::Float(h.total_loss)).collect();
    fields.insert("loss_history".into(), Value::Array(Rc::new(loss_arr)));
    // Final params as tensor
    let params_tensor = cjc_runtime::tensor::Tensor::from_vec(
        r.final_params.clone(),
        &[r.final_params.len()],
    ).unwrap_or_else(|_| cjc_runtime::tensor::Tensor::zeros(&[0]));
    fields.insert("final_params".into(), Value::Tensor(params_tensor));
    Value::Struct { name: struct_name.into(), fields }
}

/// A special `"__columns"` field holds a `Value::Array` of
/// `Value::String` with the ordered column names (for to_tensor ordering).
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
            Column::Int(v)   => Value::Array(Rc::new(v.iter().map(|&x| Value::Int(x)).collect())),
            Column::Str(v)   => Value::Array(Rc::new(
                v.iter().map(|s| Value::String(Rc::new(s.clone()))).collect(),
            )),
            Column::Bool(v)  => Value::Array(Rc::new(v.iter().map(|&x| Value::Bool(x)).collect())),
            Column::Categorical { ref levels, ref codes } => {
                Value::Array(Rc::new(codes.iter().map(|&c| {
                    Value::String(Rc::new(levels.get(c as usize).cloned().unwrap_or_default()))
                }).collect()))
            }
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
            Column::DateTime(v) => Value::Array(Rc::new(v.iter().map(|&x| Value::Int(x)).collect())),
        };
        fields.insert(name.clone(), arr);
    }

    Value::Struct { name: "DataFrame".to_string(), fields }
}

/// Rebuild a `cjc_data::DataFrame` from a `Value::Struct { name: "DataFrame", fields }`.
///
/// Reads `__columns` for column ordering, then converts each `Value::Array`
/// back into a `Column`. Used by `DataFrame.view()` to bridge the legacy
/// Struct-encoded representation into the typed TidyView layer.
fn rebuild_dataframe_from_struct(
    fields: &std::collections::BTreeMap<String, Value>,
) -> Result<DataFrame, EvalError> {
    let col_names: Vec<String> = match fields.get("__columns") {
        Some(Value::Array(arr)) => arr
            .iter()
            .filter_map(|v| {
                if let Value::String(s) = v { Some(s.as_ref().clone()) } else { None }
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
            EvalError::Runtime(format!("column '{}' not found in DataFrame struct", name))
        })?;
        let col = value_array_to_column(arr_val, name)?;
        df_cols.push((name.clone(), col));
    }
    DataFrame::from_columns(df_cols)
        .map_err(|e| EvalError::Runtime(format!("DataFrame rebuild: {e}")))
}

/// Convert a `Value::Array` to a `Column`, inferring the type from the first element.
fn value_array_to_column(v: &Value, col_name: &str) -> Result<Column, EvalError> {
    match v {
        Value::Array(arr) => {
            if arr.is_empty() {
                return Ok(Column::Float(vec![])); // default to float for empty
            }
            match &arr[0] {
                Value::Float(_) | Value::Int(_) => {
                    // Try float first
                    let mut floats = Vec::with_capacity(arr.len());
                    let mut all_int = true;
                    for v in arr.iter() {
                        match v {
                            Value::Float(f) => { floats.push(*f); all_int = false; }
                            Value::Int(i) => { floats.push(*i as f64); }
                            _ => return Err(EvalError::Runtime(format!(
                                "column '{}' has mixed types", col_name
                            ))),
                        }
                    }
                    if all_int {
                        Ok(Column::Int(arr.iter().map(|v| if let Value::Int(i) = v { *i } else { 0 }).collect()))
                    } else {
                        Ok(Column::Float(floats))
                    }
                }
                Value::String(_) => {
                    let strs: Result<Vec<_>, _> = arr.iter().map(|v| match v {
                        Value::String(s) => Ok(s.as_ref().clone()),
                        _ => Err(EvalError::Runtime(format!("column '{}' has mixed types", col_name))),
                    }).collect();
                    Ok(Column::Str(strs?))
                }
                Value::Bool(_) => {
                    let bools: Result<Vec<_>, _> = arr.iter().map(|v| match v {
                        Value::Bool(b) => Ok(*b),
                        _ => Err(EvalError::Runtime(format!("column '{}' has mixed types", col_name))),
                    }).collect();
                    Ok(Column::Bool(bools?))
                }
                other => Err(EvalError::Runtime(format!(
                    "unsupported column element type: {}", other.type_name()
                ))),
            }
        }
        _ => Err(EvalError::Runtime(format!(
            "expected Array for column '{}', got {}", col_name, v.type_name()
        ))),
    }
}

impl Default for Interpreter {
    fn default() -> Self {
        Self::new(0)
    }
}

// ---------------------------------------------------------------------------
// Multi-file module execution (AST evaluator)
// ---------------------------------------------------------------------------

/// Run a multi-file CJC program through the AST evaluator.
///
/// Parse all modules via `cjc_module::build_module_graph`, retrieve the
/// deterministic topological ordering, and execute each module's AST in
/// dependency order using a single [`Interpreter`] instance whose scope
/// persists across modules.
///
/// Non-entry modules have their declarations registered and top-level
/// statements executed (via [`Interpreter::exec_module`]). The entry module
/// is executed last via [`Interpreter::exec`], which also invokes `main()`
/// if present.
///
/// # Arguments
///
/// * `entry_path` - Filesystem path to the entry `.cjcl` source file.
/// * `seed` - Deterministic RNG seed forwarded to the [`Interpreter`].
///
/// # Returns
///
/// The final [`Value`] produced by the entry module, or an [`EvalError`]
/// if module resolution or execution fails.
///
/// # Errors
///
/// Returns [`EvalError::Runtime`] if the module graph cannot be built
/// (e.g. circular dependencies, missing files) or if execution fails.
pub fn run_program_with_modules_eval(
    entry_path: &std::path::Path,
    seed: u64,
) -> Result<Value, EvalError> {
    let graph = cjc_module::build_module_graph(entry_path)
        .map_err(|e| EvalError::Runtime(format!("module error: {}", e)))?;
    cjc_module::enforce_visibility(&graph).map_err(EvalError::Runtime)?;

    // Module-scoped names (ADR-0047): every function reference is already
    // qualified, so the interpreter's single namespace cannot confuse two
    // modules' functions, and private functions are out of scope elsewhere.
    let resolved = cjc_module::resolve_modules(&graph)
        .map_err(|e| EvalError::Runtime(format!("module error: {}", e)))?;
    run_resolved_modules(&resolved, seed).map(|(value, _)| value)
}

/// Run modules whose names are resolved; the last one is the program. The interpreter has the output.
pub fn run_resolved_modules(
    resolved: &cjc_module::ResolvedModules,
    seed: u64,
) -> Result<(Value, Interpreter), EvalError> {
    let explain = |e: EvalError| match e {
        EvalError::Runtime(m) => {
            EvalError::Runtime(cjc_module::explain_undefined(m, resolved))
        }
        other => other,
    };

    let mut interp = Interpreter::new(seed);
    interp.libraries_enabled = resolved.libraries.clone();
    let Some(((_, entry), dependencies)) = resolved.modules.split_last() else {
        return Ok((Value::Void, interp));
    };
    // Dependencies: register declarations and run top-level statements, without calling main().
    for (_, ast) in dependencies {
        interp.exec_module(ast).map_err(explain)?;
    }
    let value = interp.exec_declarations(entry).map_err(explain)?;
    Ok((value, interp))
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use cjc_ast::*;

    // -- Helpers for building AST nodes -------------------------------------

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

    fn string_expr(s: &str) -> Expr {
        Expr {
            kind: ExprKind::StringLit(s.to_string()),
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

    fn unary(op: UnaryOp, operand: Expr) -> Expr {
        Expr {
            kind: ExprKind::Unary {
                op,
                operand: Box::new(operand),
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

    fn assign_expr(target: Expr, value: Expr) -> Expr {
        Expr {
            kind: ExprKind::Assign {
                target: Box::new(target),
                value: Box::new(value),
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

    fn struct_lit(name: &str, fields: Vec<(&str, Expr)>) -> Expr {
        Expr {
            kind: ExprKind::StructLit {
                name: ident(name),
                fields: fields
                    .into_iter()
                    .map(|(n, v)| FieldInit {
                        name: ident(n),
                        value: v,
                        span: span(),
                    })
                    .collect(),
            },
            span: span(),
        }
    }

    fn index_expr(object: Expr, index: Expr) -> Expr {
        Expr {
            kind: ExprKind::Index {
                object: Box::new(object),
                index: Box::new(index),
            },
            span: span(),
        }
    }

    fn multi_index_expr(object: Expr, indices: Vec<Expr>) -> Expr {
        Expr {
            kind: ExprKind::MultiIndex {
                object: Box::new(object),
                indices,
            },
            span: span(),
        }
    }

    fn let_stmt(name: &str, init: Expr) -> Stmt {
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
                params: params.into_iter().map(|n| make_param(n)).collect(),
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

    fn make_let_decl(name: &str, init: Expr) -> Decl {
        Decl {
            kind: DeclKind::Let(LetStmt {
                name: ident(name),
                mutable: false,
                ty: None,
                init: Box::new(init),
            }),
            span: span(),
        }
    }

    fn make_struct_decl(name: &str, fields: Vec<&str>) -> Decl {
        Decl {
            kind: DeclKind::Struct(StructDecl {
                name: ident(name),
                type_params: vec![],
                fields: fields
                    .into_iter()
                    .map(|f| FieldDecl {
                        name: ident(f),
                        ty: dummy_type_expr(),
                        default: None,
                        vis: cjc_ast::Visibility::Private,
                        span: span(),
                    })
                    .collect(),
                vis: cjc_ast::Visibility::Private,
            }),
            span: span(),
        }
    }

    // -- Tests --------------------------------------------------------------

    #[test]
    fn test_basic_arithmetic_int() {
        let mut interp = Interpreter::new(0);
        // 2 + 3
        let result = interp
            .eval_expr(&binary(BinOp::Add, int_expr(2), int_expr(3)))
            .unwrap();
        assert!(matches!(result, Value::Int(5)));

        // 10 - 4
        let result = interp
            .eval_expr(&binary(BinOp::Sub, int_expr(10), int_expr(4)))
            .unwrap();
        assert!(matches!(result, Value::Int(6)));

        // 3 * 7
        let result = interp
            .eval_expr(&binary(BinOp::Mul, int_expr(3), int_expr(7)))
            .unwrap();
        assert!(matches!(result, Value::Int(21)));

        // 15 / 4
        let result = interp
            .eval_expr(&binary(BinOp::Div, int_expr(15), int_expr(4)))
            .unwrap();
        assert!(matches!(result, Value::Int(3)));

        // 17 % 5
        let result = interp
            .eval_expr(&binary(BinOp::Mod, int_expr(17), int_expr(5)))
            .unwrap();
        assert!(matches!(result, Value::Int(2)));
    }

    #[test]
    fn test_basic_arithmetic_float() {
        let mut interp = Interpreter::new(0);
        let result = interp
            .eval_expr(&binary(BinOp::Add, float_expr(1.5), float_expr(2.5)))
            .unwrap();
        match result {
            Value::Float(v) => assert!((v - 4.0).abs() < 1e-12),
            _ => panic!("expected Float"),
        }

        let result = interp
            .eval_expr(&binary(BinOp::Mul, float_expr(3.0), float_expr(2.0)))
            .unwrap();
        match result {
            Value::Float(v) => assert!((v - 6.0).abs() < 1e-12),
            _ => panic!("expected Float"),
        }
    }

    #[test]
    fn test_comparison_operators() {
        let mut interp = Interpreter::new(0);

        let result = interp
            .eval_expr(&binary(BinOp::Lt, int_expr(3), int_expr(5)))
            .unwrap();
        assert!(matches!(result, Value::Bool(true)));

        let result = interp
            .eval_expr(&binary(BinOp::Ge, int_expr(3), int_expr(5)))
            .unwrap();
        assert!(matches!(result, Value::Bool(false)));

        let result = interp
            .eval_expr(&binary(BinOp::Eq, int_expr(7), int_expr(7)))
            .unwrap();
        assert!(matches!(result, Value::Bool(true)));

        let result = interp
            .eval_expr(&binary(BinOp::Ne, int_expr(7), int_expr(8)))
            .unwrap();
        assert!(matches!(result, Value::Bool(true)));
    }

    #[test]
    fn test_boolean_logic() {
        let mut interp = Interpreter::new(0);

        let result = interp
            .eval_expr(&binary(BinOp::And, bool_expr(true), bool_expr(false)))
            .unwrap();
        assert!(matches!(result, Value::Bool(false)));

        let result = interp
            .eval_expr(&binary(BinOp::Or, bool_expr(false), bool_expr(true)))
            .unwrap();
        assert!(matches!(result, Value::Bool(true)));
    }

    #[test]
    fn test_unary_operators() {
        let mut interp = Interpreter::new(0);

        let result = interp
            .eval_expr(&unary(UnaryOp::Neg, int_expr(42)))
            .unwrap();
        assert!(matches!(result, Value::Int(-42)));

        let result = interp
            .eval_expr(&unary(UnaryOp::Not, bool_expr(true)))
            .unwrap();
        assert!(matches!(result, Value::Bool(false)));
    }

    #[test]
    fn test_function_call() {
        // fn add(a, b) { a + b }
        // add(3, 4)  => 7
        let func_decl = make_fn_decl(
            "add",
            vec!["a", "b"],
            make_block(
                vec![],
                Some(binary(BinOp::Add, ident_expr("a"), ident_expr("b"))),
            ),
        );

        let program = Program {
            declarations: vec![
                func_decl,
                make_fn_decl(
                    "main",
                    vec![],
                    make_block(vec![], Some(call(ident_expr("add"), vec![int_expr(3), int_expr(4)]))),
                ),
            ],
        };

        let mut interp = Interpreter::new(0);
        let result = interp.exec(&program).unwrap();
        assert!(matches!(result, Value::Int(7)));
    }

    #[test]
    fn test_recursive_function() {
        // fn factorial(n) {
        //     if n <= 1 { return 1; }
        //     return n * factorial(n - 1);
        // }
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

        let mut interp = Interpreter::new(0);
        let result = interp.exec(&program).unwrap();
        assert!(matches!(result, Value::Int(120)));
    }

    #[test]
    fn test_if_else() {
        let mut interp = Interpreter::new(0);

        let if_stmt = IfStmt {
            condition: bool_expr(true),
            then_block: make_block(vec![], Some(int_expr(42))),
            else_branch: Some(ElseBranch::Else(make_block(vec![], Some(int_expr(99))))),
        };

        let result = interp.exec_if(&if_stmt).unwrap();
        assert!(matches!(result, Value::Int(42)));

        let if_stmt_false = IfStmt {
            condition: bool_expr(false),
            then_block: make_block(vec![], Some(int_expr(42))),
            else_branch: Some(ElseBranch::Else(make_block(vec![], Some(int_expr(99))))),
        };

        let result = interp.exec_if(&if_stmt_false).unwrap();
        assert!(matches!(result, Value::Int(99)));
    }

    #[test]
    fn test_while_loop() {
        // let mut i = 0;
        // let mut sum = 0;
        // while i < 5 { sum = sum + i; i = i + 1; }
        // sum  => 0+1+2+3+4 = 10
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

        let mut interp = Interpreter::new(0);
        let result = interp.exec(&program).unwrap();
        assert!(matches!(result, Value::Int(10)));
    }

    #[test]
    fn test_struct_creation_and_field_access() {
        // struct Point { x, y }
        // let p = Point { x: 10, y: 20 };
        // p.x + p.y  => 30
        let program = Program {
            declarations: vec![
                make_struct_decl("Point", vec!["x", "y"]),
                make_fn_decl(
                    "main",
                    vec![],
                    make_block(
                        vec![let_stmt(
                            "p",
                            struct_lit("Point", vec![("x", int_expr(10)), ("y", int_expr(20))]),
                        )],
                        Some(binary(
                            BinOp::Add,
                            field_expr(ident_expr("p"), "x"),
                            field_expr(ident_expr("p"), "y"),
                        )),
                    ),
                ),
            ],
        };

        let mut interp = Interpreter::new(0);
        let result = interp.exec(&program).unwrap();
        assert!(matches!(result, Value::Int(30)));
    }

    #[test]
    fn test_tensor_operations() {
        let mut interp = Interpreter::new(42);

        // Tensor.zeros([2, 3])
        let result = interp
            .eval_expr(&call(
                field_expr(ident_expr("Tensor"), "zeros"),
                vec![array_expr(vec![int_expr(2), int_expr(3)])],
            ))
            .unwrap();
        match &result {
            Value::Tensor(t) => {
                assert_eq!(t.shape(), &[2, 3]);
                assert_eq!(t.len(), 6);
                assert!((t.sum() - 0.0).abs() < 1e-12);
            }
            _ => panic!("expected Tensor"),
        }

        // Tensor.ones([3])
        let result = interp
            .eval_expr(&call(
                field_expr(ident_expr("Tensor"), "ones"),
                vec![array_expr(vec![int_expr(3)])],
            ))
            .unwrap();
        match &result {
            Value::Tensor(t) => {
                assert_eq!(t.shape(), &[3]);
                assert!((t.sum() - 3.0).abs() < 1e-12);
            }
            _ => panic!("expected Tensor"),
        }

        // Tensor.from_vec([1.0, 2.0, 3.0, 4.0], [2, 2])
        let result = interp
            .eval_expr(&call(
                field_expr(ident_expr("Tensor"), "from_vec"),
                vec![
                    array_expr(vec![
                        float_expr(1.0),
                        float_expr(2.0),
                        float_expr(3.0),
                        float_expr(4.0),
                    ]),
                    array_expr(vec![int_expr(2), int_expr(2)]),
                ],
            ))
            .unwrap();
        match &result {
            Value::Tensor(t) => {
                assert_eq!(t.shape(), &[2, 2]);
                assert!((t.get(&[0, 0]).unwrap() - 1.0).abs() < 1e-12);
                assert!((t.get(&[1, 1]).unwrap() - 4.0).abs() < 1e-12);
            }
            _ => panic!("expected Tensor"),
        }
    }

    #[test]
    fn test_tensor_arithmetic() {
        let mut interp = Interpreter::new(0);

        // Create two tensors and add them.
        interp.define("a", Value::Tensor(
            Tensor::from_vec(vec![1.0, 2.0, 3.0], &[3]).unwrap(),
        ));
        interp.define("b", Value::Tensor(
            Tensor::from_vec(vec![4.0, 5.0, 6.0], &[3]).unwrap(),
        ));

        let result = interp
            .eval_expr(&binary(BinOp::Add, ident_expr("a"), ident_expr("b")))
            .unwrap();
        match &result {
            Value::Tensor(t) => {
                assert_eq!(t.to_vec(), vec![5.0, 7.0, 9.0]);
            }
            _ => panic!("expected Tensor"),
        }

        let result = interp
            .eval_expr(&binary(BinOp::Mul, ident_expr("a"), ident_expr("b")))
            .unwrap();
        match &result {
            Value::Tensor(t) => {
                assert_eq!(t.to_vec(), vec![4.0, 10.0, 18.0]);
            }
            _ => panic!("expected Tensor"),
        }
    }

    #[test]
    fn test_matmul() {
        let mut interp = Interpreter::new(0);

        interp.define("a", Value::Tensor(
            Tensor::from_vec(vec![1.0, 2.0, 3.0, 4.0], &[2, 2]).unwrap(),
        ));
        interp.define("b", Value::Tensor(
            Tensor::from_vec(vec![5.0, 6.0, 7.0, 8.0], &[2, 2]).unwrap(),
        ));

        let result = interp
            .eval_expr(&call(
                ident_expr("matmul"),
                vec![ident_expr("a"), ident_expr("b")],
            ))
            .unwrap();

        match &result {
            Value::Tensor(t) => {
                assert_eq!(t.shape(), &[2, 2]);
                assert!((t.get(&[0, 0]).unwrap() - 19.0).abs() < 1e-12);
                assert!((t.get(&[0, 1]).unwrap() - 22.0).abs() < 1e-12);
                assert!((t.get(&[1, 0]).unwrap() - 43.0).abs() < 1e-12);
                assert!((t.get(&[1, 1]).unwrap() - 50.0).abs() < 1e-12);
            }
            _ => panic!("expected Tensor"),
        }
    }

    #[test]
    fn test_pipe_operator() {
        // fn double(x) { x * 2 }
        // fn add_one(x) { x + 1 }
        // 5 |> double() |> add_one()  => 11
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
                    "add_one",
                    vec!["x"],
                    make_block(
                        vec![],
                        Some(binary(BinOp::Add, ident_expr("x"), int_expr(1))),
                    ),
                ),
                make_fn_decl(
                    "main",
                    vec![],
                    make_block(
                        vec![],
                        Some(pipe_expr(
                            pipe_expr(
                                int_expr(5),
                                call(ident_expr("double"), vec![]),
                            ),
                            call(ident_expr("add_one"), vec![]),
                        )),
                    ),
                ),
            ],
        };

        let mut interp = Interpreter::new(0);
        let result = interp.exec(&program).unwrap();
        assert!(matches!(result, Value::Int(11)));
    }

    #[test]
    fn test_pipe_with_extra_args() {
        // fn add(a, b) { a + b }
        // 10 |> add(5)  => 15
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
                        Some(pipe_expr(
                            int_expr(10),
                            call(ident_expr("add"), vec![int_expr(5)]),
                        )),
                    ),
                ),
            ],
        };

        let mut interp = Interpreter::new(0);
        let result = interp.exec(&program).unwrap();
        assert!(matches!(result, Value::Int(15)));
    }

    #[test]
    fn test_print_builtin() {
        let mut interp = Interpreter::new(0);

        interp
            .eval_expr(&call(
                ident_expr("print"),
                vec![string_expr("hello"), int_expr(42)],
            ))
            .unwrap();

        assert_eq!(interp.output.len(), 1);
        assert_eq!(interp.output[0], "hello 42");
    }

    #[test]
    fn test_array_literal_and_indexing() {
        let mut interp = Interpreter::new(0);

        interp.define(
            "arr",
            Value::Array(Rc::new(vec![Value::Int(10), Value::Int(20), Value::Int(30)])),
        );

        let result = interp
            .eval_expr(&index_expr(ident_expr("arr"), int_expr(1)))
            .unwrap();
        assert!(matches!(result, Value::Int(20)));
    }

    #[test]
    fn test_tensor_multi_index() {
        let mut interp = Interpreter::new(0);

        interp.define(
            "t",
            Value::Tensor(
                Tensor::from_vec(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3]).unwrap(),
            ),
        );

        // t[1, 2] => 6.0
        let result = interp
            .eval_expr(&multi_index_expr(
                ident_expr("t"),
                vec![int_expr(1), int_expr(2)],
            ))
            .unwrap();
        match result {
            Value::Float(v) => assert!((v - 6.0).abs() < 1e-12),
            _ => panic!("expected Float"),
        }
    }

    #[test]
    fn test_variable_assignment() {
        let mut interp = Interpreter::new(0);

        let program = Program {
            declarations: vec![make_fn_decl(
                "main",
                vec![],
                make_block(
                    vec![
                        let_mut_stmt("x", int_expr(10)),
                        expr_stmt(assign_expr(ident_expr("x"), int_expr(20))),
                    ],
                    Some(ident_expr("x")),
                ),
            )],
        };

        let result = interp.exec(&program).unwrap();
        assert!(matches!(result, Value::Int(20)));
    }

    #[test]
    fn test_nested_scopes() {
        let mut interp = Interpreter::new(0);

        let program = Program {
            declarations: vec![make_fn_decl(
                "main",
                vec![],
                make_block(
                    vec![
                        let_stmt("x", int_expr(1)),
                        let_stmt(
                            "y",
                            Expr {
                                kind: ExprKind::Block(make_block(
                                    vec![let_stmt("x", int_expr(99))],
                                    Some(ident_expr("x")),
                                )),
                                span: span(),
                            },
                        ),
                    ],
                    // x should still be 1 (inner x was in its own scope).
                    Some(binary(BinOp::Add, ident_expr("x"), ident_expr("y"))),
                ),
            )],
        };

        let result = interp.exec(&program).unwrap();
        // x=1 (outer), y=99 (from inner block), 1+99=100
        assert!(matches!(result, Value::Int(100)));
    }

    #[test]
    fn test_early_return() {
        // fn early(x) {
        //     if x > 0 { return x; }
        //     return 0;
        // }
        let func = make_fn_decl(
            "early",
            vec!["x"],
            make_block(
                vec![
                    Stmt {
                        kind: StmtKind::If(IfStmt {
                            condition: binary(BinOp::Gt, ident_expr("x"), int_expr(0)),
                            then_block: make_block(
                                vec![return_stmt(Some(ident_expr("x")))],
                                None,
                            ),
                            else_branch: None,
                        }),
                        span: span(),
                    },
                    return_stmt(Some(int_expr(0))),
                ],
                None,
            ),
        );

        let program = Program {
            declarations: vec![
                func,
                make_fn_decl(
                    "main",
                    vec![],
                    make_block(
                        vec![],
                        Some(binary(
                            BinOp::Add,
                            call(ident_expr("early"), vec![int_expr(5)]),
                            call(ident_expr("early"), vec![int_expr(-3)]),
                        )),
                    ),
                ),
            ],
        };

        let mut interp = Interpreter::new(0);
        let result = interp.exec(&program).unwrap();
        // early(5)=5, early(-3)=0, 5+0=5
        assert!(matches!(result, Value::Int(5)));
    }

    #[test]
    fn test_string_concatenation() {
        let mut interp = Interpreter::new(0);

        let result = interp
            .eval_expr(&binary(
                BinOp::Add,
                string_expr("hello "),
                string_expr("world"),
            ))
            .unwrap();
        match result {
            Value::String(s) => assert_eq!(s.as_str(), "hello world"),
            _ => panic!("expected String"),
        }
    }

    #[test]
    fn test_division_by_zero() {
        let mut interp = Interpreter::new(0);
        let result = interp.eval_expr(&binary(BinOp::Div, int_expr(10), int_expr(0)));
        assert!(result.is_err());
    }

    #[test]
    fn test_undefined_variable() {
        let mut interp = Interpreter::new(0);
        let result = interp.eval_expr(&ident_expr("nonexistent"));
        assert!(result.is_err());
    }

    #[test]
    fn test_tensor_randn_deterministic() {
        // Two interpreters with the same seed should produce identical random tensors.
        let mut interp1 = Interpreter::new(42);
        let mut interp2 = Interpreter::new(42);

        let create_randn = call(
            field_expr(ident_expr("Tensor"), "randn"),
            vec![array_expr(vec![int_expr(3), int_expr(4)])],
        );

        let t1 = interp1.eval_expr(&create_randn).unwrap();
        let t2 = interp2.eval_expr(&create_randn).unwrap();

        match (&t1, &t2) {
            (Value::Tensor(a), Value::Tensor(b)) => {
                assert_eq!(a.to_vec(), b.to_vec());
            }
            _ => panic!("expected Tensors"),
        }
    }

    #[test]
    fn test_if_else_chain() {
        // if false { 1 } else if false { 2 } else { 3 }  => 3
        let mut interp = Interpreter::new(0);

        let if_stmt = IfStmt {
            condition: bool_expr(false),
            then_block: make_block(vec![], Some(int_expr(1))),
            else_branch: Some(ElseBranch::ElseIf(Box::new(IfStmt {
                condition: bool_expr(false),
                then_block: make_block(vec![], Some(int_expr(2))),
                else_branch: Some(ElseBranch::Else(make_block(vec![], Some(int_expr(3))))),
            }))),
        };

        let result = interp.exec_if(&if_stmt).unwrap();
        assert!(matches!(result, Value::Int(3)));
    }

    #[test]
    fn test_struct_field_assignment() {
        let mut interp = Interpreter::new(0);

        let program = Program {
            declarations: vec![
                make_struct_decl("Point", vec!["x", "y"]),
                make_fn_decl(
                    "main",
                    vec![],
                    make_block(
                        vec![
                            let_mut_stmt(
                                "p",
                                struct_lit(
                                    "Point",
                                    vec![("x", int_expr(10)), ("y", int_expr(20))],
                                ),
                            ),
                            expr_stmt(assign_expr(
                                field_expr(ident_expr("p"), "x"),
                                int_expr(42),
                            )),
                        ],
                        Some(field_expr(ident_expr("p"), "x")),
                    ),
                ),
            ],
        };

        let result = interp.exec(&program).unwrap();
        assert!(matches!(result, Value::Int(42)));
    }

    #[test]
    fn test_mixed_int_float_arithmetic() {
        let mut interp = Interpreter::new(0);

        // Int + Float should promote to Float.
        let result = interp
            .eval_expr(&binary(BinOp::Add, int_expr(2), float_expr(3.5)))
            .unwrap();
        match result {
            Value::Float(v) => assert!((v - 5.5).abs() < 1e-12),
            _ => panic!("expected Float"),
        }
    }
}
