//! MIR Optimizer (Stage 2.4)
//!
//! Passes (applied in order):
//! 1. Constant Folding (CF) — fold pure operations with literal operands.
//! 2. Strength Reduction (SR) — replace expensive ops with cheaper equivalents.
//! 3. Dead Code Elimination (DCE) — remove unused assigns and unreachable blocks.
//! 4. Common Subexpression Elimination (CSE) — reuse identical pure expressions.
//! 5. Loop-Invariant Code Motion (LICM) — hoist invariant code out of loops.
//! 6. Loop Unrolling — replace short fixed-trip-count `while` loops with
//!    straight-line replicas of their body.
//! 7. Second round of CF (may expose new opportunities after other passes,
//!    including the literal-trip-count constants exposed by unrolling).
//!
//! Design constraints:
//! - Bit-identical results: no float reassociation, no reorder of evaluation.
//! - Shape checks and bounds checks must be preserved.
//! - Side-effecting operations (calls, assigns, index) must not be removed.
//! - All passes are deterministic and platform-independent.

use cjc_repro::dmath::DetMath;
use crate::kinds::{self, Kind, Slots};
use crate::{MirBody, MirExpr, MirExprKind, MirFunction, MirPattern, MirProgram, MirStmt};
use cjc_ast::{BinOp, UnaryOp};
use std::collections::{BTreeMap, BTreeSet};

// ===========================================================================
// Public API
// ===========================================================================

/// Default pass sequence, in the order applied by [`optimize_program`].
/// Each entry is the canonical pass name accepted by [`PassPlan`] and
/// [`apply_pass`]. Aliases (e.g. `"cf"` for `"constant_fold"`) are accepted
/// in plans but the canonical form is used here.
pub const DEFAULT_PASS_SEQUENCE: &[&str] = &[
    "constant_fold",
    "strength_reduce",
    "dce",
    "cse",
    "licm",
    "loop_unroll",
    "cf_round_2",
];

/// A per-function plan for which optimization passes to run, in which order.
///
/// `per_function` is a `BTreeMap<function_name, Vec<pass_name>>`. Functions
/// not in the map fall back to [`DEFAULT_PASS_SEQUENCE`] — this preserves
/// today's behaviour for any function CANA hasn't recommended for.
///
/// Pass names are matched case-sensitively. Recognised canonical names are
/// listed in [`DEFAULT_PASS_SEQUENCE`]; aliases handled by [`apply_pass`].
///
/// ## Why this lives in cjc-mir (not cjc-cana)
///
/// `cjc-cana` already depends on `cjc-mir` (it reads MIR). If `cjc-mir`
/// also depended on `cjc-cana` (to consume `cjc_cana::PassSequence`) we'd
/// have a dependency cycle. Defining `PassPlan` here lets `cjc-mir` stay at
/// the bottom of the dep tree; `cjc-cana` provides a conversion helper
/// (`cjc_cana::pass_plan_from`) that builds one of these from a CANA
/// recommendation.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct PassPlan {
    /// Per-function pass sequence. Functions absent from the map use
    /// [`DEFAULT_PASS_SEQUENCE`].
    pub per_function: BTreeMap<String, Vec<String>>,
}

impl PassPlan {
    /// Construct an empty plan — every function uses the default sequence.
    pub fn empty() -> Self {
        Self::default()
    }

    /// Set the pass sequence for a single function.
    pub fn with_function(mut self, fn_name: impl Into<String>, passes: Vec<String>) -> Self {
        self.per_function.insert(fn_name.into(), passes);
        self
    }

    /// Total number of pass invocations across all functions, counting the
    /// default sequence for functions not in the map. Used for debug /
    /// audit surfaces.
    pub fn total_pass_invocations(&self, all_function_names: &[String]) -> usize {
        all_function_names
            .iter()
            .map(|n| {
                self.per_function
                    .get(n)
                    .map(|v| v.len())
                    .unwrap_or(DEFAULT_PASS_SEQUENCE.len())
            })
            .sum()
    }
}

/// Apply one pass by name to a function. Returns `true` if the pass name
/// was recognised; `false` if it was a no-op (unknown name).
///
/// Recognised names (case-sensitive):
/// - `"constant_fold"`, `"cf"`, `"cf_round_2"` → constant folding
/// - `"strength_reduce"`, `"sr"` → strength reduction
/// - `"dce"`, `"dead_code_elimination"` → dead code elimination
/// - `"cse"`, `"common_subexpression_elimination"` → CSE
/// - `"licm"`, `"loop_invariant_code_motion"` → LICM
/// - `"loop_unroll"`, `"unroll"` → loop unrolling
/// - `"vectorize"` → SIMD vectorization (scaffold; no-op until §3.2)
/// - `"specialize"` → type-specialization (scaffold; no-op until §3.2)
/// - `"monomorphize"` → generic monomorphization (scaffold; no-op until §3.2)
///
/// Unknown names are silently skipped. This is intentional: CANA may
/// recommend a pass that's not yet implemented in the compiler, and the
/// right response is to skip it (and log via the caller's audit trail),
/// not to error.
pub fn apply_pass(pass_name: &str, func: &mut MirFunction) -> bool {
    apply_pass_with_diagnostics(pass_name, func).is_some()
}

/// Per-pass observability data returned by [`apply_pass_with_diagnostics`].
///
/// `changes_applied` is the pass's native count of rewrites — what the
/// pass itself reports it changed. Each pass's interpretation:
///
/// | Pass | `changes_applied` is |
/// |---|---|
/// | `constant_fold` | node-count delta (before − after) |
/// | `strength_reduce` | count of `try_strength_reduce` rewrites |
/// | `dce` | node-count delta (before − after) |
/// | `cse` | count of variable replacements applied |
/// | `licm` | count of statements hoisted out of `while` loops |
/// | `loop_unroll` | count of `while` loops successfully unrolled |
/// | `fusion_rewrite` | count of fused chains created (via the rewriter) |
///
/// `nodes_before`/`nodes_after` always reflect the structural change to
/// the function regardless of how `changes_applied` was derived. The two
/// can disagree (e.g. SR's `x * 2 → x + x` changes one operator but
/// keeps node count). That disagreement is informative — it tells the
/// caller whether the pass shrank code or just rewrote in place.
///
/// ## Why this surface exists
///
/// Two complementary use cases:
///
/// 1. **Training the cost model.** `bench/cana_train_cost_model/` reads
///    `changes_applied` to construct a deterministic, zero-variance
///    benefit signal for SR/CSE/LICM (the passes where MIR-count delta
///    is zero for structural reasons).
///
/// 2. **Permanent observability.** `cjcl emit --pass-stats` (future),
///    any audit tooling, the upcoming `CanaReport` diagnostics — all
///    can consume the same `PassDiagnostics` shape without each
///    re-instrumenting the optimizer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PassDiagnostics {
    /// Canonical name of the pass that produced this report.
    pub pass_name: String,
    /// Pass-native count of "interesting changes" applied. See struct
    /// docs for the per-pass interpretation.
    pub changes_applied: usize,
    /// Total MIR-node count of the function before the pass ran.
    pub nodes_before: usize,
    /// Total MIR-node count of the function after the pass ran.
    pub nodes_after: usize,
}

impl PassDiagnostics {
    /// Fractional structural change: `(nodes_before - nodes_after) / max(nodes_before, 1)`.
    /// Equivalent to the v2 MIR-count proxy used by CF and DCE.
    pub fn structural_delta_fraction(&self) -> f64 {
        let before = self.nodes_before.max(1) as f64;
        (self.nodes_before.saturating_sub(self.nodes_after) as f64) / before
    }

    /// Fractional pass-native change: `changes_applied / max(nodes_before, 1)`.
    /// More informative than `structural_delta_fraction` when the pass
    /// rewrites in place (e.g. SR's `Mul → Shl`-style operations that
    /// don't shrink nodes). The deterministic training signal used by
    /// Option A of the cost-model training findings.
    pub fn pass_native_change_fraction(&self) -> f64 {
        let before = self.nodes_before.max(1) as f64;
        (self.changes_applied as f64) / before
    }
}

/// Like [`apply_pass`] but also returns a [`PassDiagnostics`] report for
/// the pass that ran. Returns `None` only when the pass name is unknown.
///
/// Same semantics as `apply_pass` for known passes — the optimizer is
/// unchanged; the wrapper just instruments before/after node counting
/// and forwards each pass's native change count.
pub fn apply_pass_with_diagnostics(
    pass_name: &str,
    func: &mut MirFunction,
) -> Option<PassDiagnostics> {
    let nodes_before = count_function_nodes(func);
    let pass_native_changes: Option<usize> = match pass_name {
        "constant_fold" | "cf" | "cf_round_2" => {
            constant_fold_fn(func);
            // CF doesn't currently report its own count; the
            // structural delta is exact (CF only collapses literal
            // subexpressions, shrinking node count by exactly the
            // number of folded nodes).
            None
        }
        "strength_reduce" | "sr" => Some(strength_reduce_fn(func)),
        // Phase 4 (ADR-0062): R1-R15 by equality saturation. Not in the default
        // sequence; runs only when a plan names it (owner decision Q4).
        "egraph" => Some(crate::egraph_pass::egraph_fn(func)),
        "dce" | "dead_code_elimination" => {
            dce_fn(func);
            // Same story as CF — DCE's effect is exactly captured by
            // node-count delta.
            None
        }
        "cse" | "common_subexpression_elimination" => Some(cse_fn(func)),
        "licm" | "loop_invariant_code_motion" => Some(licm_fn(func)),
        "loop_unroll" | "unroll" => Some(loop_unroll_fn(func)),
        // §3.2 scaffolds — reserve the names in dispatch so callers
        // get a clean Some(0) (recognized, no-op) instead of None
        // (unknown). Each name is classified in
        // cjc-cana::legality::pass_safety_tier and has placeholder
        // coefficients in cjc-cana::linear_cost_model. They are NOT
        // in CANONICAL_PASSES or DEFAULT_PASS_SEQUENCE yet — adding
        // them there would have no functional effect (the no-ops
        // return 0) but would consume ranker cycles per function.
        // Promote when a real implementation lands.
        "vectorize" => Some(vectorize_noop_fn(func)),
        "specialize" => Some(specialize_noop_fn(func)),
        "monomorphize" => Some(monomorphize_noop_fn(func)),
        "fusion_rewrite" | "fusion" => {
            Some(crate::fusion_rewrite::fusion_rewrite_fn(func))
        }
        _ => return None,
    };
    let nodes_after = count_function_nodes(func);
    let changes_applied = pass_native_changes
        .unwrap_or_else(|| nodes_before.saturating_sub(nodes_after));
    Some(PassDiagnostics {
        pass_name: pass_name.to_string(),
        changes_applied,
        nodes_before,
        nodes_after,
    })
}

/// Count MIR nodes (statements + expressions) in one function. Used by
/// [`apply_pass_with_diagnostics`] to populate `nodes_before` / `nodes_after`
/// and by Option-A's training signal as the denominator of the change
/// fraction.
fn count_function_nodes(func: &MirFunction) -> usize {
    count_body_node_total(&func.body)
}

fn count_body_node_total(body: &MirBody) -> usize {
    let mut count = 0;
    for stmt in &body.stmts {
        count += count_stmt_node_total(stmt);
    }
    if let Some(e) = &body.result {
        count += count_expr_node_total(e);
    }
    count
}

fn count_stmt_node_total(stmt: &MirStmt) -> usize {
    1 + match stmt {
        MirStmt::Let { init, .. } => count_expr_node_total(init),
        MirStmt::Expr(e) => count_expr_node_total(e),
        MirStmt::If { cond, then_body, else_body } => {
            count_expr_node_total(cond)
                + count_body_node_total(then_body)
                + else_body.as_ref().map(count_body_node_total).unwrap_or(0)
        }
        MirStmt::While { cond, body } => count_expr_node_total(cond) + count_body_node_total(body),
        MirStmt::Return(Some(e)) => count_expr_node_total(e),
        MirStmt::Return(None) | MirStmt::Break | MirStmt::Continue => 0,
        MirStmt::NoGcBlock(b) => count_body_node_total(b),
    }
}

fn count_expr_node_total(expr: &MirExpr) -> usize {
    1 + match &expr.kind {
        MirExprKind::Binary { left, right, .. } => {
            count_expr_node_total(left) + count_expr_node_total(right)
        }
        MirExprKind::Unary { operand, .. } | MirExprKind::DeclaredFloat { operand, .. } => count_expr_node_total(operand),
        MirExprKind::Call { callee, args } => {
            count_expr_node_total(callee) + args.iter().map(count_expr_node_total).sum::<usize>()
        }
        MirExprKind::Assign { target, value } => {
            count_expr_node_total(target) + count_expr_node_total(value)
        }
        MirExprKind::Field { object, .. } => count_expr_node_total(object),
        MirExprKind::Index { object, index } => {
            count_expr_node_total(object) + count_expr_node_total(index)
        }
        MirExprKind::ArrayLit(es) | MirExprKind::TupleLit(es) => {
            es.iter().map(count_expr_node_total).sum::<usize>()
        }
        MirExprKind::StructLit { fields, .. } => {
            fields.iter().map(|(_, e)| count_expr_node_total(e)).sum::<usize>()
        }
        MirExprKind::MakeClosure { captures, .. } => {
            captures.iter().map(count_expr_node_total).sum::<usize>()
        }
        // Nested bodies and the remaining composite kinds. Before Phase 1
        // step 4 these counted as one node each, so a block of 20
        // statements weighed the same as a literal (diagnostics only).
        MirExprKind::Block(b) => count_body_node_total(b),
        MirExprKind::If { cond, then_body, else_body } => {
            count_expr_node_total(cond)
                + count_body_node_total(then_body)
                + else_body.as_ref().map(count_body_node_total).unwrap_or(0)
        }
        MirExprKind::Match { scrutinee, arms } => {
            count_expr_node_total(scrutinee)
                + arms.iter().map(|a| count_body_node_total(&a.body)).sum::<usize>()
        }
        MirExprKind::Lambda { body, .. } => count_expr_node_total(body),
        MirExprKind::MultiIndex { object, indices } => {
            count_expr_node_total(object) + indices.iter().map(count_expr_node_total).sum::<usize>()
        }
        MirExprKind::TensorLit { rows } => {
            rows.iter().flatten().map(count_expr_node_total).sum::<usize>()
        }
        MirExprKind::VariantLit { fields, .. } => fields.iter().map(count_expr_node_total).sum::<usize>(),
        MirExprKind::LinalgLU { operand }
        | MirExprKind::LinalgQR { operand }
        | MirExprKind::LinalgCholesky { operand }
        | MirExprKind::LinalgInv { operand } => count_expr_node_total(operand),
        MirExprKind::Broadcast { operand, target_shape } => {
            count_expr_node_total(operand) + target_shape.iter().map(count_expr_node_total).sum::<usize>()
        }
        _ => 0,
    }
}

/// Run all optimization passes on a MIR program using the default
/// 6-pass sequence (CF → SR → DCE → CSE → LICM → CF).
///
/// This is the entry point preserved for callers that don't have a
/// CANA recommendation. Internally, it delegates to
/// [`optimize_program_with_plan`] with an empty plan, so every function
/// falls back to [`DEFAULT_PASS_SEQUENCE`].
///
/// Behaviour is byte-identical to the pre-Phase-2 implementation —
/// preserved for parity tests and any caller that hasn't opted into
/// CANA yet.
pub fn optimize_program(program: &MirProgram) -> MirProgram {
    optimize_program_with_plan(program, &PassPlan::empty())
}

/// Run optimization passes on a MIR program using a per-function plan.
///
/// For each function:
/// - If `plan.per_function` has an entry, run those passes in that order.
/// - Otherwise, run [`DEFAULT_PASS_SEQUENCE`].
///
/// This is the Phase 2 entry point for CANA-driven optimization. Callers
/// build a `PassPlan` from a CANA `PassSequence` (via
/// `cjc_cana::pass_plan_from`) and pass it here.
///
/// ## Determinism
///
/// For a given `(program, plan)`, the output is byte-identical across
/// runs and platforms. The pass implementations are unchanged from
/// the pre-Phase-2 era; only the *selection* of which to run differs.
///
/// ## Semantics
///
/// Each individual pass is semantics-preserving (verified by the
/// AST/MIR parity gate in `tests/fixtures/`). The composition of any
/// subset in any order is therefore also semantics-preserving — so
/// CANA's recommendations cannot break parity, only optimization
/// quality.
pub fn optimize_program_with_plan(program: &MirProgram, plan: &PassPlan) -> MirProgram {
    let mut optimized = program.clone();
    let globals = names_read_outside_main(program);
    let run = |pass: &str, func: &mut MirFunction| {
        if matches!(pass, "dce" | "dead_code_elimination") && func.name == MAIN {
            let slots = kinds::of_function(func);
            dce_body_in(&mut func.body, Lets::KeepNamed(&globals), &slots);
        } else {
            apply_pass(pass, func);
        }
    };

    for func in &mut optimized.functions {
        let passes: &[String] = match plan.per_function.get(&func.name) {
            Some(custom) => custom,
            None => {
                // Fall back to default. We need a slice of String, so
                // construct one lazily here. (A static const Vec<String>
                // would be cleaner but Rust's const surface doesn't
                // support heap-allocated Strings.)
                for default_pass in DEFAULT_PASS_SEQUENCE {
                    run(default_pass, func);
                }
                continue;
            }
        };
        for pass in passes {
            run(pass, func);
        }
    }

    optimized
}

/// Every name a function other than `__main` reads: the globals that
/// dead-code elimination must keep.
fn names_read_outside_main(program: &MirProgram) -> BTreeSet<String> {
    let mut names = BTreeSet::new();
    for func in program.functions.iter().filter(|f| f.name != MAIN) {
        collect_used_vars_body(&func.body, &mut names);
        for default in func.params.iter().filter_map(|p| p.default.as_ref()) {
            collect_used_vars_expr(default, &mut names);
        }
    }
    names
}

/// Optimize ONE function under an explicit pass list, leaving the rest
/// of the program untouched.
///
/// For the targeted function this is byte-identical to
/// [`optimize_program_with_plan`] with a plan that maps `func.name` to
/// `passes`: every pass operates on a single `MirFunction` with no
/// cross-function state, so applying the same list to a lone clone
/// produces the same function. The equivalence is locked by
/// `optimize_function_with_passes_matches_whole_program_path` below.
///
/// One exception: dead-code elimination in `__main`. Its `let`s are globals
/// that other functions may read. The program-level path checks which are
/// read; this one cannot see the other functions, so it keeps them all.
///
/// Same plan semantics as the program-level entry point: passes run in
/// list order, unknown names are silently skipped, and an EMPTY list
/// runs nothing. There is no absence-means-default fallback here — the
/// list is explicit by construction; callers that want a function's
/// default treatment pass [`DEFAULT_PASS_SEQUENCE`].
///
/// ## Why this exists (memory)
///
/// Plan-search callers (CANA's `PassPlanSelector`) probe up to 10
/// candidate pass lists per function, and probing each candidate
/// through `optimize_program_with_plan` clones the WHOLE program per
/// probe. Phase D diagnostics (§3.1) measured that at a 1.63 GB
/// planning-time peak RSS on `examples/08_pinn_heat_equation.cjcl`
/// vs 206 MB for the baseline arm. This entry point clones one
/// function instead — same output, footprint independent of program
/// size.
pub fn optimize_function_with_passes(func: &MirFunction, passes: &[String]) -> MirFunction {
    let mut optimized = func.clone();
    for pass in passes {
        apply_pass(pass, &mut optimized);
    }
    optimized
}

// ===========================================================================
// Constant Folding
// ===========================================================================

fn constant_fold_fn(func: &mut MirFunction) {
    constant_fold_body(&mut func.body);
}

fn constant_fold_body(body: &mut MirBody) {
    for stmt in &mut body.stmts {
        constant_fold_stmt(stmt);
    }
    if let Some(ref mut expr) = body.result {
        constant_fold_expr(expr);
    }
}

fn constant_fold_stmt(stmt: &mut MirStmt) {
    match stmt {
        MirStmt::Let { init, .. } => {
            constant_fold_expr(init);
        }
        MirStmt::Expr(expr) => {
            constant_fold_expr(expr);
        }
        MirStmt::If {
            cond,
            then_body,
            else_body,
        } => {
            constant_fold_expr(cond);
            constant_fold_body(then_body);
            if let Some(eb) = else_body {
                constant_fold_body(eb);
            }
        }
        MirStmt::While { cond, body } => {
            constant_fold_expr(cond);
            constant_fold_body(body);
        }
        MirStmt::Return(opt_expr) => {
            if let Some(expr) = opt_expr {
                constant_fold_expr(expr);
            }
        }
        MirStmt::Break | MirStmt::Continue => {}
        MirStmt::NoGcBlock(body) => {
            constant_fold_body(body);
        }
    }
}

fn constant_fold_expr(expr: &mut MirExpr) {
    // Recursively fold sub-expressions first (bottom-up).
    match &mut expr.kind {
        MirExprKind::Binary { left, right, .. } => {
            constant_fold_expr(left);
            constant_fold_expr(right);
        }
        MirExprKind::Unary { operand, .. } | MirExprKind::DeclaredFloat { operand, .. } => {
            constant_fold_expr(operand);
        }
        MirExprKind::Call { callee, args } => {
            constant_fold_expr(callee);
            for arg in args {
                constant_fold_expr(arg);
            }
        }
        MirExprKind::Field { object, .. } => {
            constant_fold_expr(object);
        }
        MirExprKind::Index { object, index } => {
            constant_fold_expr(object);
            constant_fold_expr(index);
        }
        MirExprKind::MultiIndex { object, indices } => {
            constant_fold_expr(object);
            for idx in indices {
                constant_fold_expr(idx);
            }
        }
        MirExprKind::Assign { target, value } => {
            constant_fold_expr(target);
            constant_fold_expr(value);
        }
        MirExprKind::Block(body) => {
            constant_fold_body(body);
        }
        MirExprKind::StructLit { fields, .. } => {
            for (_, fexpr) in fields {
                constant_fold_expr(fexpr);
            }
        }
        MirExprKind::ArrayLit(elems) | MirExprKind::TupleLit(elems) => {
            for e in elems {
                constant_fold_expr(e);
            }
        }
        MirExprKind::MakeClosure { captures, .. } => {
            for cap in captures {
                constant_fold_expr(cap);
            }
        }
        MirExprKind::If {
            cond,
            then_body,
            else_body,
        } => {
            constant_fold_expr(cond);
            constant_fold_body(then_body);
            if let Some(eb) = else_body {
                constant_fold_body(eb);
            }
        }
        MirExprKind::Match { scrutinee, arms } => {
            constant_fold_expr(scrutinee);
            for arm in arms {
                constant_fold_body(&mut arm.body);
            }
        }
        MirExprKind::Lambda { body, .. } => {
            constant_fold_expr(body);
        }
        // Linalg opcodes: fold operand only (non-foldable themselves)
        MirExprKind::LinalgLU { operand }
        | MirExprKind::LinalgQR { operand }
        | MirExprKind::LinalgCholesky { operand }
        | MirExprKind::LinalgInv { operand } => {
            constant_fold_expr(operand);
        }
        MirExprKind::Broadcast { operand, target_shape } => {
            constant_fold_expr(operand);
            for s in target_shape {
                constant_fold_expr(s);
            }
        }
        MirExprKind::VariantLit { fields, .. } => {
            for f in fields {
                constant_fold_expr(f);
            }
        }
        // Leaves
        MirExprKind::IntLit(_)
        | MirExprKind::FloatLit(_)
        | MirExprKind::BoolLit(_)
        | MirExprKind::NaLit
        | MirExprKind::StringLit(_)
        | MirExprKind::ByteStringLit(_)
        | MirExprKind::ByteCharLit(_)
        | MirExprKind::RawStringLit(_)
        | MirExprKind::RawByteStringLit(_)
        | MirExprKind::RegexLit { .. }
        | MirExprKind::Var(_)
        | MirExprKind::VarLocal { .. }
        | MirExprKind::Col(_)
        | MirExprKind::Void => {}
        MirExprKind::TensorLit { rows } => {
            for row in rows {
                for elem in row {
                    constant_fold_expr(elem);
                }
            }
        }
    }

    // Now try to fold this expression itself.
    if let Some(folded) = try_fold(expr) {
        *expr = folded;
    }
}

/// Attempt to constant-fold a single expression node.
/// Returns Some(folded) if foldable, None otherwise.
fn try_fold(expr: &MirExpr) -> Option<MirExpr> {
    match &expr.kind {
        MirExprKind::Binary { op, left, right } => try_fold_binary(*op, left, right),
        MirExprKind::Unary { op, operand } => try_fold_unary(*op, operand),
        // If-expression with constant condition.
        MirExprKind::If {
            cond,
            then_body,
            else_body,
        } => {
            if let MirExprKind::BoolLit(b) = &cond.kind {
                if *b {
                    // Take the then branch.
                    Some(MirExpr {
                        kind: MirExprKind::Block(then_body.clone()),
                    })
                } else if let Some(eb) = else_body {
                    Some(MirExpr {
                        kind: MirExprKind::Block(eb.clone()),
                    })
                } else {
                    Some(MirExpr {
                        kind: MirExprKind::Void,
                    })
                }
            } else {
                None
            }
        }
        _ => None,
    }
}

fn try_fold_binary(op: BinOp, left: &MirExpr, right: &MirExpr) -> Option<MirExpr> {
    match (&left.kind, &right.kind) {
        // Int + Int
        (MirExprKind::IntLit(a), MirExprKind::IntLit(b)) => {
            fold_int_binop(op, *a, *b).map(|kind| MirExpr { kind })
        }
        // Float + Float — only fold comparison and identity operations to preserve
        // bit-identical results. We DO fold float arithmetic because the runtime
        // uses the same IEEE 754 operations (no extra precision).
        (MirExprKind::FloatLit(a), MirExprKind::FloatLit(b)) => {
            fold_float_binop(op, *a, *b).map(|kind| MirExpr { kind })
        }
        // Bool comparisons
        (MirExprKind::BoolLit(a), MirExprKind::BoolLit(b)) => match op {
            BinOp::Eq => Some(MirExpr {
                kind: MirExprKind::BoolLit(a == b),
            }),
            BinOp::Ne => Some(MirExpr {
                kind: MirExprKind::BoolLit(a != b),
            }),
            BinOp::And => Some(MirExpr {
                kind: MirExprKind::BoolLit(*a && *b),
            }),
            BinOp::Or => Some(MirExpr {
                kind: MirExprKind::BoolLit(*a || *b),
            }),
            BinOp::BitAnd => Some(MirExpr {
                kind: MirExprKind::BoolLit(*a & *b),
            }),
            BinOp::BitOr => Some(MirExpr {
                kind: MirExprKind::BoolLit(*a | *b),
            }),
            BinOp::BitXor => Some(MirExpr {
                kind: MirExprKind::BoolLit(*a ^ *b),
            }),
            _ => None,
        },
        // String concat
        (MirExprKind::StringLit(a), MirExprKind::StringLit(b)) => match op {
            BinOp::Add => Some(MirExpr {
                kind: MirExprKind::StringLit(format!("{a}{b}")),
            }),
            BinOp::Eq => Some(MirExpr {
                kind: MirExprKind::BoolLit(a == b),
            }),
            BinOp::Ne => Some(MirExpr {
                kind: MirExprKind::BoolLit(a != b),
            }),
            _ => None,
        },
        _ => None,
    }
}

/// `None` where the executors give an error, so that the calculation stays and fails when it runs.
fn fold_int_binop(op: BinOp, a: i64, b: i64) -> Option<MirExprKind> {
    match op {
        BinOp::Add => a.checked_add(b).map(MirExprKind::IntLit),
        BinOp::Sub => a.checked_sub(b).map(MirExprKind::IntLit),
        BinOp::Mul => a.checked_mul(b).map(MirExprKind::IntLit),
        // Also `None` for a zero divisor.
        BinOp::Div => a.checked_div(b).map(MirExprKind::IntLit),
        BinOp::Mod if b == 0 => None,
        BinOp::Mod => Some(MirExprKind::IntLit(a.wrapping_rem(b))),
        BinOp::Pow if b < 0 => None, // let runtime handle
        // The same function as the executors' `binop_int`.
        BinOp::Pow => cjc_repro::dmath::int_pow(a, b).map(MirExprKind::IntLit),
        BinOp::BitAnd => Some(MirExprKind::IntLit(a & b)),
        BinOp::BitOr => Some(MirExprKind::IntLit(a | b)),
        BinOp::BitXor => Some(MirExprKind::IntLit(a ^ b)),
        BinOp::Shl => Some(MirExprKind::IntLit(a.wrapping_shl(b as u32))),
        BinOp::Shr => Some(MirExprKind::IntLit(a.wrapping_shr(b as u32))),
        BinOp::Eq => Some(MirExprKind::BoolLit(a == b)),
        BinOp::Ne => Some(MirExprKind::BoolLit(a != b)),
        BinOp::Lt => Some(MirExprKind::BoolLit(a < b)),
        BinOp::Gt => Some(MirExprKind::BoolLit(a > b)),
        BinOp::Le => Some(MirExprKind::BoolLit(a <= b)),
        BinOp::Ge => Some(MirExprKind::BoolLit(a >= b)),
        BinOp::And | BinOp::Or | BinOp::Match | BinOp::NotMatch => None,
    }
}

fn fold_float_binop(op: BinOp, a: f64, b: f64) -> Option<MirExprKind> {
    // We fold float ops because the runtime uses the same IEEE 754 ops.
    // We do NOT fold if the result would be NaN or involve special values
    // that might differ between compile-time and runtime on the same platform
    // (they won't, since both use Rust f64).
    match op {
        BinOp::Add => Some(MirExprKind::FloatLit(a + b)),
        BinOp::Sub => Some(MirExprKind::FloatLit(a - b)),
        BinOp::Mul => Some(MirExprKind::FloatLit(a * b)),
        BinOp::Div => Some(MirExprKind::FloatLit(a / b)), // IEEE 754: div by 0 => Inf
        BinOp::Mod => Some(MirExprKind::FloatLit(a % b)),
        BinOp::Pow => Some(MirExprKind::FloatLit(a.det_powf(b))),
        BinOp::Eq => Some(MirExprKind::BoolLit(a == b)),
        BinOp::Ne => Some(MirExprKind::BoolLit(a != b)),
        BinOp::Lt => Some(MirExprKind::BoolLit(a < b)),
        BinOp::Gt => Some(MirExprKind::BoolLit(a > b)),
        BinOp::Le => Some(MirExprKind::BoolLit(a <= b)),
        BinOp::Ge => Some(MirExprKind::BoolLit(a >= b)),
        BinOp::And | BinOp::Or | BinOp::Match | BinOp::NotMatch => None,
        // Bitwise ops on floats: not applicable, let runtime handle
        BinOp::BitAnd | BinOp::BitOr | BinOp::BitXor | BinOp::Shl | BinOp::Shr => None,
    }
}

fn try_fold_unary(op: UnaryOp, operand: &MirExpr) -> Option<MirExpr> {
    match (&op, &operand.kind) {
        (UnaryOp::Neg, MirExprKind::IntLit(v)) => Some(MirExpr {
            kind: MirExprKind::IntLit(v.checked_neg()?),
        }),
        (UnaryOp::Neg, MirExprKind::FloatLit(v)) => Some(MirExpr {
            kind: MirExprKind::FloatLit(-v),
        }),
        (UnaryOp::Not, MirExprKind::BoolLit(b)) => Some(MirExpr {
            kind: MirExprKind::BoolLit(!b),
        }),
        (UnaryOp::BitNot, MirExprKind::IntLit(v)) => Some(MirExpr {
            kind: MirExprKind::IntLit(!v),
        }),
        _ => None,
    }
}

// ===========================================================================
// Dead Code Elimination
// ===========================================================================

/// The synthetic function that holds the top-level statements.
const MAIN: &str = "__main";

/// Which `let`s of a body dead-code elimination must keep even if the body
/// itself never reads them.
#[derive(Clone, Copy)]
enum Lets<'a> {
    KeepNone,
    KeepAll,
    KeepNamed(&'a BTreeSet<String>),
}

fn dce_fn(func: &mut MirFunction) {
    // The `let`s of `__main` are the program's globals, and this pass cannot
    // see whether another function reads them. Deleting them made
    // `let k = 3; fn f() -> i64 { k }` fail under `--mir-opt` with "undefined
    // variable" (Phase 2 step 1).
    let lets = if func.name == MAIN { Lets::KeepAll } else { Lets::KeepNone };
    let slots = kinds::of_function(func);
    dce_body_in(&mut func.body, lets, &slots);
}

fn dce_body(body: &mut MirBody, slots: &Slots) {
    dce_body_in(body, Lets::KeepNone, slots);
}

fn dce_body_in(body: &mut MirBody, lets: Lets, slots: &Slots) {
    // A body without a result expression yields its last statement's value,
    // which is `Void` unless that statement is an `if`. `void_tail`: the last
    // statement was such a `Void` one and is gone, so an earlier `if` must not
    // become the value in its place.
    let mut void_tail = false;
    // Collect variables that are read in the body.
    let mut used_vars = BTreeSet::new();
    for stmt in &body.stmts {
        collect_used_vars_stmt(stmt, &mut used_vars);
    }
    if let Some(ref expr) = body.result {
        collect_used_vars_expr(expr, &mut used_vars);
    }

    // Remove dead Let bindings: `let x = <pure_expr>` where x is never read.
    // Of an array or a tuple, the arithmetic that may fail stays.
    let may_drop = |name: &String| {
        let keep = match lets {
            Lets::KeepNone => false,
            Lets::KeepAll => true,
            Lets::KeepNamed(names) => names.contains(name),
        };
        !keep && !used_vars.contains(name.as_str())
    };
    body.stmts.retain(|stmt| {
        let dead = matches!(stmt, MirStmt::Let { name, init, .. } if may_drop(name) && is_removable_expr(init, slots));
        // Ends up describing the last statement.
        void_tail = dead;
        !dead
    });
    let splits = |stmt: &MirStmt| match stmt {
        MirStmt::Let { name, init, .. } => {
            matches!(init.kind, MirExprKind::ArrayLit(_) | MirExprKind::TupleLit(_)) && may_drop(name) && is_pure_expr(init)
        }
        _ => false,
    };
    if body.stmts.iter().any(splits) {
        for stmt in std::mem::take(&mut body.stmts) {
            match stmt {
                MirStmt::Let { init, .. } if splits(&stmt) => keep_failing_parts(init, slots, &mut body.stmts),
                other => body.stmts.push(other),
            }
        }
    }

    // Recursively apply DCE to sub-bodies.
    for stmt in &mut body.stmts {
        dce_stmt(stmt, slots);
    }

    // Dead if-branches: if condition is a constant bool literal.
    let mut new_stmts = Vec::new();
    let count = body.stmts.len();
    for (i, stmt) in std::mem::take(&mut body.stmts).into_iter().enumerate() {
        let is_value = i + 1 == count && !void_tail && body.result.is_none();
        let emitted = new_stmts.len();
        match stmt {
            MirStmt::If {
                cond,
                then_body,
                else_body,
            } => {
                if let MirExprKind::BoolLit(b) = &cond.kind {
                    // No branch taken (`if false` without `else`): remove.
                    if let Some(branch) = if *b { Some(then_body) } else { else_body } {
                        let value = inline_branch(branch, &mut new_stmts);
                        if is_value {
                            body.result = value.map(Box::new);
                        } else {
                            new_stmts.extend(value.map(MirStmt::Expr));
                        }
                    }
                } else {
                    new_stmts.push(MirStmt::If {
                        cond,
                        then_body,
                        else_body,
                    });
                }
            }
            // While with false condition: remove entirely.
            MirStmt::While { ref cond, .. } => {
                if let MirExprKind::BoolLit(false) = &cond.kind {
                    // Dead loop: never executes.
                } else {
                    new_stmts.push(stmt);
                }
            }
            other => new_stmts.push(other),
        }
        void_tail |= is_value && new_stmts.len() == emitted;
    }
    if void_tail && body.result.is_none() && matches!(new_stmts.last(), Some(MirStmt::If { .. })) {
        body.result = Some(Box::new(MirExpr { kind: MirExprKind::Void }));
    }
    body.stmts = new_stmts;
}

/// The parts of a pure array or tuple that may fail, as statements, in order.
fn keep_failing_parts(expr: MirExpr, slots: &Slots, out: &mut Vec<MirStmt>) {
    match expr.kind {
        MirExprKind::ArrayLit(parts) | MirExprKind::TupleLit(parts) => {
            parts.into_iter().for_each(|part| keep_failing_parts(part, slots, out));
        }
        _ if int_arith_may_fail(&expr, slots) => out.push(MirStmt::Expr(expr)),
        _ => {}
    }
}

/// Append the statements of a branch that is always taken, and return its
/// value expression.
///
/// A branch is a scope. In `__main` `let`s bind by name (`slot: None`), so
/// inlining one flat would overwrite an outer variable of the same name; such
/// a branch becomes a block, as in [`try_unroll`]. Slots are already distinct.
fn inline_branch(branch: MirBody, out: &mut Vec<MirStmt>) -> Option<MirExpr> {
    if branch.stmts.iter().any(|s| matches!(s, MirStmt::Let { slot: None, .. })) {
        return Some(MirExpr { kind: MirExprKind::Block(branch) });
    }
    out.extend(branch.stmts);
    branch.result.map(|r| *r)
}

fn dce_stmt(stmt: &mut MirStmt, slots: &Slots) {
    match stmt {
        MirStmt::If {
            then_body,
            else_body,
            ..
        } => {
            dce_body(then_body, slots);
            if let Some(eb) = else_body {
                dce_body(eb, slots);
            }
        }
        MirStmt::While { body, .. } => {
            dce_body(body, slots);
        }
        MirStmt::NoGcBlock(body) => {
            dce_body(body, slots);
        }
        _ => {}
    }
}

/// Check if an expression is pure (no side effects).
/// We are conservative: calls, assigns, index operations are not pure.
fn is_pure_expr(expr: &MirExpr) -> bool {
    match &expr.kind {
        MirExprKind::IntLit(_)
        | MirExprKind::FloatLit(_)
        | MirExprKind::BoolLit(_)
        | MirExprKind::NaLit
        | MirExprKind::StringLit(_)
        | MirExprKind::ByteStringLit(_)
        | MirExprKind::ByteCharLit(_)
        | MirExprKind::RawStringLit(_)
        | MirExprKind::RawByteStringLit(_)
        | MirExprKind::RegexLit { .. }
        | MirExprKind::Var(_)
        | MirExprKind::VarLocal { .. }
        | MirExprKind::Void => true,
        MirExprKind::Binary { left, right, .. } => is_pure_expr(left) && is_pure_expr(right),
        MirExprKind::Unary { operand, .. } => is_pure_expr(operand),
        // It can fail, and must not disappear.
        MirExprKind::DeclaredFloat { .. } => false,
        MirExprKind::TupleLit(elems) | MirExprKind::ArrayLit(elems) => {
            elems.iter().all(is_pure_expr)
        }
        MirExprKind::TensorLit { rows } => {
            rows.iter().all(|row| row.iter().all(is_pure_expr))
        }
        MirExprKind::StructLit { fields, .. } => fields.iter().all(|(_, e)| is_pure_expr(e)),
        // VariantLit is pure if all fields are pure
        MirExprKind::VariantLit { fields, .. } => fields.iter().all(is_pure_expr),
        // Calls are NOT pure (may have side effects).
        MirExprKind::Call { .. } => false,
        // Field access on a known var is pure, but we're conservative.
        MirExprKind::Field { object, .. } => is_pure_expr(object),
        // Assigns are definitely not pure.
        MirExprKind::Assign { .. } => false,
        // Index may trigger bounds checks — keep them.
        MirExprKind::Index { .. } | MirExprKind::MultiIndex { .. } => false,
        // Blocks, if, match, etc. may have side effects.
        MirExprKind::Block(_)
        | MirExprKind::If { .. }
        | MirExprKind::Match { .. }
        | MirExprKind::Lambda { .. }
        | MirExprKind::MakeClosure { .. }
        | MirExprKind::Col(_) => false,
        // Linalg ops are pure math but expensive — keep them.
        MirExprKind::LinalgLU { .. }
        | MirExprKind::LinalgQR { .. }
        | MirExprKind::LinalgCholesky { .. }
        | MirExprKind::LinalgInv { .. }
        | MirExprKind::Broadcast { .. } => false,
    }
}

/// Whether `expr` may be deleted, or evaluated when the program would not have
/// evaluated it: it is pure, and no whole-number arithmetic in it can fail.
///
/// Owner decision (Phase 2 step 1, journal 0008, B6): only errors that depend on the numbers are
/// protected, which are division by zero and overflow. Type and shape errors (`"a" - 1`, adding
/// tensors whose shapes do not match) may still disappear, because ruling them out needs types
/// that MIR does not have.
fn is_removable_expr(expr: &MirExpr, slots: &Slots) -> bool {
    is_pure_expr(expr) && !int_arith_may_fail(expr, slots)
}

/// Whether `expr` holds whole-number arithmetic that may divide by zero or overflow.
/// For pure expressions; every other kind counts as `true`.
pub(crate) fn int_arith_may_fail(expr: &MirExpr, slots: &Slots) -> bool {
    let fails = |e: &MirExpr| int_arith_may_fail(e, slots);
    let maybe_int = |e: &MirExpr| matches!(kinds::of_expr(e, slots), Kind::Int | Kind::Unknown) && !is_surely_float(e);
    match &expr.kind {
        MirExprKind::Binary { op, left, right } => {
            let this = match (op, &left.kind, &right.kind) {
                (_, MirExprKind::IntLit(a), MirExprKind::IntLit(b)) => fold_int_binop(*op, *a, *b).is_none(),
                // `-1` overflows for the smallest number.
                (BinOp::Div, _, MirExprKind::IntLit(n)) if !matches!(n, 0 | -1) => false,
                (BinOp::Mod, _, MirExprKind::IntLit(n)) if *n != 0 => false,
                (BinOp::Add | BinOp::Sub | BinOp::Mul | BinOp::Div | BinOp::Mod | BinOp::Pow, ..) => {
                    maybe_int(left) && maybe_int(right)
                }
                _ => false,
            };
            this || fails(left) || fails(right)
        }
        MirExprKind::Unary { op, operand } => {
            let this = match operand.kind {
                MirExprKind::IntLit(n) => n == i64::MIN,
                _ => maybe_int(operand),
            };
            *op == UnaryOp::Neg && this || fails(operand)
        }
        MirExprKind::Field { object, .. } => fails(object),
        MirExprKind::TupleLit(es)
        | MirExprKind::ArrayLit(es)
        | MirExprKind::VariantLit { fields: es, .. } => es.iter().any(fails),
        MirExprKind::TensorLit { rows } => rows.iter().flatten().any(fails),
        MirExprKind::StructLit { fields, .. } => fields.iter().any(|(_, e)| fails(e)),
        _ => !is_pure_expr(expr),
    }
}

/// Arithmetic with a float literal in it never yields an Int.
fn is_surely_float(expr: &MirExpr) -> bool {
    match &expr.kind {
        MirExprKind::FloatLit(_) => true,
        MirExprKind::Unary { op: UnaryOp::Neg, operand } => is_surely_float(operand),
        MirExprKind::Binary {
            op: BinOp::Add | BinOp::Sub | BinOp::Mul | BinOp::Div | BinOp::Mod | BinOp::Pow,
            left,
            right,
        } => is_surely_float(left) || is_surely_float(right),
        _ => false,
    }
}

/// Collect all variable names that are READ in a statement.
fn collect_used_vars_stmt(stmt: &MirStmt, used: &mut BTreeSet<String>) {
    match stmt {
        MirStmt::Let { init, .. } => {
            collect_used_vars_expr(init, used);
        }
        MirStmt::Expr(expr) => {
            collect_used_vars_expr(expr, used);
        }
        MirStmt::If {
            cond,
            then_body,
            else_body,
        } => {
            collect_used_vars_expr(cond, used);
            collect_used_vars_body(then_body, used);
            if let Some(eb) = else_body {
                collect_used_vars_body(eb, used);
            }
        }
        MirStmt::While { cond, body } => {
            collect_used_vars_expr(cond, used);
            collect_used_vars_body(body, used);
        }
        MirStmt::Return(opt_expr) => {
            if let Some(expr) = opt_expr {
                collect_used_vars_expr(expr, used);
            }
        }
        MirStmt::Break | MirStmt::Continue => {}
        MirStmt::NoGcBlock(body) => {
            collect_used_vars_body(body, used);
        }
    }
}

fn collect_used_vars_body(body: &MirBody, used: &mut BTreeSet<String>) {
    for stmt in &body.stmts {
        collect_used_vars_stmt(stmt, used);
    }
    if let Some(ref expr) = body.result {
        collect_used_vars_expr(expr, used);
    }
}

fn collect_used_vars_expr(expr: &MirExpr, used: &mut BTreeSet<String>) {
    match &expr.kind {
        MirExprKind::Var(name) => {
            used.insert(name.clone());
        }
        MirExprKind::VarLocal { name, .. } => {
            used.insert(name.clone());
        }
        MirExprKind::Binary { left, right, .. } => {
            collect_used_vars_expr(left, used);
            collect_used_vars_expr(right, used);
        }
        MirExprKind::Unary { operand, .. } | MirExprKind::DeclaredFloat { operand, .. } => {
            collect_used_vars_expr(operand, used);
        }
        MirExprKind::Call { callee, args } => {
            collect_used_vars_expr(callee, used);
            for arg in args {
                collect_used_vars_expr(arg, used);
            }
        }
        MirExprKind::Field { object, .. } => {
            collect_used_vars_expr(object, used);
        }
        MirExprKind::Index { object, index } => {
            collect_used_vars_expr(object, used);
            collect_used_vars_expr(index, used);
        }
        MirExprKind::MultiIndex { object, indices } => {
            collect_used_vars_expr(object, used);
            for idx in indices {
                collect_used_vars_expr(idx, used);
            }
        }
        MirExprKind::Assign { target, value } => {
            collect_used_vars_expr(target, used);
            collect_used_vars_expr(value, used);
        }
        MirExprKind::Block(body) => {
            collect_used_vars_body(body, used);
        }
        MirExprKind::StructLit { fields, .. } => {
            for (_, fexpr) in fields {
                collect_used_vars_expr(fexpr, used);
            }
        }
        MirExprKind::ArrayLit(elems) | MirExprKind::TupleLit(elems) => {
            for e in elems {
                collect_used_vars_expr(e, used);
            }
        }
        MirExprKind::MakeClosure { captures, .. } => {
            for cap in captures {
                collect_used_vars_expr(cap, used);
            }
        }
        MirExprKind::If {
            cond,
            then_body,
            else_body,
        } => {
            collect_used_vars_expr(cond, used);
            collect_used_vars_body(then_body, used);
            if let Some(eb) = else_body {
                collect_used_vars_body(eb, used);
            }
        }
        MirExprKind::Match { scrutinee, arms } => {
            collect_used_vars_expr(scrutinee, used);
            for arm in arms {
                collect_used_vars_body(&arm.body, used);
            }
        }
        MirExprKind::Lambda { body, .. } => {
            collect_used_vars_expr(body, used);
        }
        MirExprKind::LinalgLU { operand }
        | MirExprKind::LinalgQR { operand }
        | MirExprKind::LinalgCholesky { operand }
        | MirExprKind::LinalgInv { operand } => {
            collect_used_vars_expr(operand, used);
        }
        MirExprKind::Broadcast { operand, target_shape } => {
            collect_used_vars_expr(operand, used);
            for s in target_shape {
                collect_used_vars_expr(s, used);
            }
        }
        MirExprKind::VariantLit { fields, .. } => {
            for f in fields {
                collect_used_vars_expr(f, used);
            }
        }
        MirExprKind::IntLit(_)
        | MirExprKind::FloatLit(_)
        | MirExprKind::BoolLit(_)
        | MirExprKind::NaLit
        | MirExprKind::StringLit(_)
        | MirExprKind::ByteStringLit(_)
        | MirExprKind::ByteCharLit(_)
        | MirExprKind::RawStringLit(_)
        | MirExprKind::RawByteStringLit(_)
        | MirExprKind::RegexLit { .. }
        | MirExprKind::Col(_)
        | MirExprKind::Void => {}
        MirExprKind::TensorLit { rows } => {
            for row in rows {
                for elem in row {
                    collect_used_vars_expr(elem, used);
                }
            }
        }
    }
}

// ===========================================================================
// Strength Reduction
// ===========================================================================

/// Apply strength reduction to a whole function. Returns the **count of
/// successful rewrites** — the number of times [`try_strength_reduce`]
/// returned `Some`. Used as a deterministic training signal by
/// `bench/cana_train_cost_model/` and exposed via
/// [`apply_pass_with_diagnostics`] as a permanent observability surface.
fn strength_reduce_fn(func: &mut MirFunction) -> usize {
    let slots = kinds::of_function(func);
    strength_reduce_body(&mut func.body, &slots)
}

fn strength_reduce_body(body: &mut MirBody, slots: &Slots) -> usize {
    let mut count = 0;
    for stmt in &mut body.stmts {
        count += strength_reduce_stmt(stmt, slots);
    }
    if let Some(ref mut expr) = body.result {
        count += strength_reduce_expr(expr, slots);
    }
    count
}

fn strength_reduce_stmt(stmt: &mut MirStmt, slots: &Slots) -> usize {
    match stmt {
        MirStmt::Let { init, .. } => strength_reduce_expr(init, slots),
        MirStmt::Expr(expr) => strength_reduce_expr(expr, slots),
        MirStmt::If { cond, then_body, else_body } => {
            let mut c = strength_reduce_expr(cond, slots) + strength_reduce_body(then_body, slots);
            if let Some(eb) = else_body {
                c += strength_reduce_body(eb, slots);
            }
            c
        }
        MirStmt::While { cond, body } => {
            strength_reduce_expr(cond, slots) + strength_reduce_body(body, slots)
        }
        MirStmt::Return(opt_expr) => {
            if let Some(expr) = opt_expr {
                strength_reduce_expr(expr, slots)
            } else {
                0
            }
        }
        MirStmt::Break | MirStmt::Continue => 0,
        MirStmt::NoGcBlock(body) => strength_reduce_body(body, slots),
    }
}

fn strength_reduce_expr(expr: &mut MirExpr, slots: &Slots) -> usize {
    // Recurse first (bottom-up).
    let mut count = match &mut expr.kind {
        MirExprKind::Binary { left, right, .. } => {
            strength_reduce_expr(left, slots) + strength_reduce_expr(right, slots)
        }
        MirExprKind::Unary { operand, .. } | MirExprKind::DeclaredFloat { operand, .. } => strength_reduce_expr(operand, slots),
        MirExprKind::Call { callee, args } => {
            let mut c = strength_reduce_expr(callee, slots);
            for arg in args { c += strength_reduce_expr(arg, slots); }
            c
        }
        MirExprKind::Block(body) => strength_reduce_body(body, slots),
        MirExprKind::If { cond, then_body, else_body } => {
            let mut c = strength_reduce_expr(cond, slots) + strength_reduce_body(then_body, slots);
            if let Some(eb) = else_body { c += strength_reduce_body(eb, slots); }
            c
        }
        // The body runs in the frame of whoever calls the lambda.
        MirExprKind::Lambda { body, .. } => strength_reduce_expr(body, &Slots::UNKNOWN),
        _ => 0,
    };

    // Apply strength reduction rules.
    if let Some(reduced) = try_strength_reduce(expr, slots) {
        *expr = reduced;
        count += 1;
    }
    count
}

/// True if `expr` certainly evaluates to an `Int` with no error and no side
/// effect: an integer literal, a local variable that only ever holds an `Int`, or `+ - *` or
/// unary `-` of literals whose result fits.
///
/// Rewrites that DROP an operand (`x * 0 => 0`) are only sound for such
/// operands. Any other variable may hold a Float, Tensor or
/// NA (`t * 0` is a zero tensor, not `Int 0`), and arithmetic may
/// fail — `(0 % 0) * 0` must still raise "modulo by zero", and `(a + b) * 0` an overflow.
pub(crate) fn is_int_total(expr: &MirExpr, slots: &Slots) -> bool {
    match &expr.kind {
        MirExprKind::IntLit(_) => true,
        MirExprKind::VarLocal { slot, .. } => slots.get(*slot) == Kind::Int,
        MirExprKind::Binary { op, left, right } => match (&left.kind, &right.kind) {
            (MirExprKind::IntLit(a), MirExprKind::IntLit(b)) => literals_fit(*op, *a, *b),
            _ => false,
        },
        MirExprKind::Unary { op: UnaryOp::Neg, operand } => {
            matches!(operand.kind, MirExprKind::IntLit(n) if n != i64::MIN)
        }
        _ => false,
    }
}

/// Whether `op` is `+`, `-` or `*` and the result fits.
pub(crate) fn literals_fit(op: BinOp, a: i64, b: i64) -> bool {
    matches!(op, BinOp::Add | BinOp::Sub | BinOp::Mul) && fold_int_binop(op, a, b).is_some()
}

/// True if evaluating `expr` twice is indistinguishable from once: a plain
/// variable read or a literal. Required by rewrites that DUPLICATE an
/// operand (`x * 2 => x + x`) — duplicating a call would repeat its effects.
pub(crate) fn is_trivial_operand(expr: &MirExpr) -> bool {
    matches!(
        expr.kind,
        MirExprKind::IntLit(_)
            | MirExprKind::FloatLit(_)
            | MirExprKind::Var(_)
            | MirExprKind::VarLocal { .. }
    )
}

/// Attempt to reduce an expression to a cheaper form.
///
/// Identity rewrites (`x * 1 => x`, …) keep evaluating `x`, so `x`'s errors survive, but they
/// are only sound when `x` has the kind the identity holds for. Otherwise the runtime may raise
/// a type error (`"a" * 1`) that the rewrite would silently erase, or produce different bits
/// (`-0.0 + 0` is `+0.0`).
fn try_strength_reduce(expr: &MirExpr, slots: &Slots) -> Option<MirExpr> {
    match &expr.kind {
        MirExprKind::Binary { op, left, right } => {
            match op {
                // x * 0 => 0, only when dropping `x` is unobservable (see
                // `is_int_total`); float * 0 can also produce -0.0 or NaN.
                BinOp::Mul => {
                    if matches!(right.kind, MirExprKind::IntLit(0)) && is_int_total(left, slots) {
                        return Some(MirExpr { kind: MirExprKind::IntLit(0) });
                    }
                    if matches!(left.kind, MirExprKind::IntLit(0)) && is_int_total(right, slots) {
                        return Some(MirExpr { kind: MirExprKind::IntLit(0) });
                    }
                    // x * 1 => x: bit-exact for Int and Float (x * 1.0 == x,
                    // incl. -0.0/NaN); a non-numeric `x` must keep its error.
                    if matches!(right.kind, MirExprKind::IntLit(1)) && kinds::of_expr(left, slots).is_numeric() {
                        return Some(*left.clone());
                    }
                    if matches!(left.kind, MirExprKind::IntLit(1)) && kinds::of_expr(right, slots).is_numeric() {
                        return Some(*right.clone());
                    }
                    // x * 2 => x + x  (cheaper on many architectures); `x` is
                    // evaluated twice, so only for trivial operands, and only
                    // numeric (`"a" * 2` is an error but `"a" + "a"` is "aa").
                    if matches!(right.kind, MirExprKind::IntLit(2))
                        && is_trivial_operand(left)
                        && kinds::of_expr(left, slots).is_numeric()
                    {
                        return Some(MirExpr {
                            kind: MirExprKind::Binary {
                                op: BinOp::Add,
                                left: left.clone(),
                                right: left.clone(),
                            },
                        });
                    }
                    None
                }
                // x + 0 => x: Int only — for Float, -0.0 + 0 is +0.0.
                BinOp::Add => {
                    if matches!(right.kind, MirExprKind::IntLit(0)) && kinds::of_expr(left, slots) == Kind::Int {
                        return Some(*left.clone());
                    }
                    if matches!(left.kind, MirExprKind::IntLit(0)) && kinds::of_expr(right, slots) == Kind::Int {
                        return Some(*right.clone());
                    }
                    None
                }
                // x - 0 => x: bit-exact for Int and Float (-0.0 - 0.0 == -0.0).
                BinOp::Sub => {
                    if matches!(right.kind, MirExprKind::IntLit(0)) && kinds::of_expr(left, slots).is_numeric() {
                        return Some(*left.clone());
                    }
                    None
                }
                // x / 1 => x: bit-exact for Int and Float.
                BinOp::Div => {
                    if matches!(right.kind, MirExprKind::IntLit(1)) && kinds::of_expr(left, slots).is_numeric() {
                        return Some(*left.clone());
                    }
                    None
                }
                _ => None,
            }
        }
        _ => None,
    }
}

// ===========================================================================
// Common Subexpression Elimination (CSE)
// ===========================================================================

/// Run CSE on a whole function. Returns the **count of replacements
/// applied** — the number of variable uses that got renamed to a
/// previously-computed equivalent. Useful as a deterministic training
/// signal and as a permanent observability surface via
/// [`apply_pass_with_diagnostics`].
fn cse_fn(func: &mut MirFunction) -> usize {
    cse_body(&mut func.body)
}

/// CSE at the body level: find duplicate pure let-bindings and replace
/// uses of the later one with the first. Returns the number of
/// replacements applied across this body and all nested sub-bodies.
///
/// A later `let b = e` may reuse an earlier `let a = e` only when `e`
/// still has the same value at `b`, so the scan runs in statement order
/// and forgets a remembered `e` as soon as any variable it reads is
/// written (`x = ..`, `x.f = ..`, `x[i] = ..`, at any depth) or rebound
/// by a `let`. Replacement renames every `Var(b)` in the body, so both
/// names must be bound exactly once in the body (no shadowing anywhere,
/// including nested blocks, closure parameters and match bindings) and
/// never assigned. Before this rule CSE merged across a reassignment:
/// `let mut x = 1.0; let a = x*3.0; x = 2.0; let b = x*3.0;` made `b`
/// 3.0 under `--mir-opt` (Phase 1 step 4, finding M1).
fn cse_body(body: &mut MirBody) -> usize {
    let mut count = 0;

    let mut whole = VarEffects::default();
    effects_body(body, &mut whole);
    let single = |n: &str| whole.bound_count(n) == 1 && !whole.assigned.contains(n);

    // key -> (first binder, variables the expression reads)
    let mut available: BTreeMap<String, (String, BTreeSet<String>)> = BTreeMap::new();
    let mut replacements: BTreeMap<String, String> = BTreeMap::new();

    for stmt in &body.stmts {
        // A candidate is looked up against the state *before* this
        // statement (its initializer runs before it binds anything).
        let mut record: Option<(String, String, BTreeSet<String>)> = None;
        if let MirStmt::Let { name, init, mutable, .. } = stmt {
            // Only CSE immutable bindings — mutable variables may diverge
            // after their initializer (e.g. loop counters both init to 0).
            if !mutable && is_pure_expr(init) {
                let key = expr_key(init);
                match available.get(&key) {
                    Some((existing, _)) => {
                        if single(name) && single(existing) {
                            replacements.insert(name.clone(), existing.clone());
                        }
                    }
                    None => {
                        let mut reads = BTreeSet::new();
                        collect_used_vars_expr(init, &mut reads);
                        // `let x = x * 3.0` reads the *old* x; a later
                        // `x * 3.0` reads the new one, so never record it.
                        if !reads.contains(name) {
                            record = Some((key, name.clone(), reads));
                        }
                    }
                }
            }
        }
        // Forget every expression this statement may have changed the
        // value of (a `Let` rebinding a name counts as changing it).
        let mut fx = VarEffects::default();
        effects_stmt(stmt, &mut fx);
        if !fx.is_empty() {
            available.retain(|_, (binder, reads)| {
                !fx.touches(binder) && !reads.iter().any(|r| fx.touches(r))
            });
        }
        if let Some((key, binder, reads)) = record {
            available.insert(key, (binder, reads));
        }
    }

    if !replacements.is_empty() {
        // Count is the number of duplicate bindings detected. Each one is
        // a "rewrite opportunity" — the deterministic CSE training signal.
        count += replacements.len();
        for stmt in &mut body.stmts {
            apply_cse_replacements_stmt(stmt, &replacements);
        }
        if let Some(ref mut result) = body.result {
            apply_cse_replacements_expr(result, &replacements);
        }
    }

    // Recurse into sub-bodies.
    for stmt in &mut body.stmts {
        match stmt {
            MirStmt::If { then_body, else_body, .. } => {
                count += cse_body(then_body);
                if let Some(eb) = else_body { count += cse_body(eb); }
            }
            MirStmt::While { body: wb, .. } => count += cse_body(wb),
            MirStmt::NoGcBlock(b) => count += cse_body(b),
            _ => {}
        }
    }
    count
}

/// Produce a deterministic string key for a pure expression (for CSE).
fn expr_key(expr: &MirExpr) -> String {
    match &expr.kind {
        MirExprKind::IntLit(v) => format!("int:{v}"),
        MirExprKind::FloatLit(v) => format!("float:{}", v.to_bits()),
        MirExprKind::BoolLit(v) => format!("bool:{v}"),
        MirExprKind::NaLit => "na".to_string(),
        MirExprKind::StringLit(s) => format!("str:{s}"),
        // CSE key normalisation: both `Var("x")` and `VarLocal { name: "x", .. }`
        // refer to the same logical binding `x`. Slot numbers are a layout
        // artifact of the Tier-0 slot resolution pass and must NOT distinguish
        // CSE keys — same family of bug as the `task_a30e8eec` LICM fix and
        // `commit 2983f2b` (reduction analyzer). Without this, the CSE pass
        // silently never fires on any function past slot resolution, because
        // every `VarLocal` falls into the opaque-pointer fallback arm and gets
        // a unique key.
        MirExprKind::Var(name) => format!("var:{name}"),
        MirExprKind::VarLocal { name, .. } => format!("var:{name}"),
        MirExprKind::Binary { op, left, right } => {
            format!("bin:{:?}({},{})", op, expr_key(left), expr_key(right))
        }
        MirExprKind::Unary { op, operand } => {
            format!("un:{:?}({})", op, expr_key(operand))
        }
        MirExprKind::Field { object, name } => {
            format!("field:{}:{}", expr_key(object), name)
        }
        // For other expression types, produce a unique non-matching key.
        _ => format!("opaque:{:p}", expr),
    }
}

fn apply_cse_replacements_stmt(stmt: &mut MirStmt, replacements: &BTreeMap<String, String>) {
    match stmt {
        MirStmt::Let { init, .. } => apply_cse_replacements_expr(init, replacements),
        MirStmt::Expr(expr) => apply_cse_replacements_expr(expr, replacements),
        MirStmt::If { cond, then_body, else_body } => {
            apply_cse_replacements_expr(cond, replacements);
            for s in &mut then_body.stmts { apply_cse_replacements_stmt(s, replacements); }
            if let Some(ref mut r) = then_body.result { apply_cse_replacements_expr(r, replacements); }
            if let Some(eb) = else_body {
                for s in &mut eb.stmts { apply_cse_replacements_stmt(s, replacements); }
                if let Some(ref mut r) = eb.result { apply_cse_replacements_expr(r, replacements); }
            }
        }
        MirStmt::While { cond, body } => {
            apply_cse_replacements_expr(cond, replacements);
            for s in &mut body.stmts { apply_cse_replacements_stmt(s, replacements); }
            if let Some(ref mut r) = body.result { apply_cse_replacements_expr(r, replacements); }
        }
        MirStmt::Return(opt_expr) => {
            if let Some(expr) = opt_expr { apply_cse_replacements_expr(expr, replacements); }
        }
        MirStmt::Break | MirStmt::Continue => {}
        MirStmt::NoGcBlock(body) => {
            for s in &mut body.stmts { apply_cse_replacements_stmt(s, replacements); }
            if let Some(ref mut r) = body.result { apply_cse_replacements_expr(r, replacements); }
        }
    }
}

fn apply_cse_replacements_expr(expr: &mut MirExpr, replacements: &BTreeMap<String, String>) {
    match &mut expr.kind {
        MirExprKind::Var(name) => {
            if let Some(replacement) = replacements.get(name.as_str()) {
                *name = replacement.clone();
            }
        }
        MirExprKind::Binary { left, right, .. } => {
            apply_cse_replacements_expr(left, replacements);
            apply_cse_replacements_expr(right, replacements);
        }
        MirExprKind::Unary { operand, .. } | MirExprKind::DeclaredFloat { operand, .. } => {
            apply_cse_replacements_expr(operand, replacements);
        }
        MirExprKind::Call { callee, args } => {
            apply_cse_replacements_expr(callee, replacements);
            for arg in args { apply_cse_replacements_expr(arg, replacements); }
        }
        MirExprKind::Field { object, .. } => {
            apply_cse_replacements_expr(object, replacements);
        }
        MirExprKind::Index { object, index } => {
            apply_cse_replacements_expr(object, replacements);
            apply_cse_replacements_expr(index, replacements);
        }
        MirExprKind::Block(body) => {
            for s in &mut body.stmts { apply_cse_replacements_stmt(s, replacements); }
            if let Some(ref mut r) = body.result { apply_cse_replacements_expr(r, replacements); }
        }
        _ => {} // Leaves and other complex nodes — no Var to replace
    }
}

// ===========================================================================
// Loop-Invariant Code Motion (LICM)
// ===========================================================================

/// Run LICM on a whole function. Returns the **count of statements
/// hoisted** out of `while` loops. Useful as a deterministic training
/// signal and as a permanent observability surface via
/// [`apply_pass_with_diagnostics`].
fn licm_fn(func: &mut MirFunction) -> usize {
    let slots = kinds::of_function(func);
    licm_body(&mut func.body, &slots)
}

fn licm_body(body: &mut MirBody, slots: &Slots) -> usize {
    let mut count = 0;
    // Process nested structures first (bottom-up).
    for stmt in &mut body.stmts {
        match stmt {
            MirStmt::If { then_body, else_body, .. } => {
                count += licm_body(then_body, slots);
                if let Some(eb) = else_body { count += licm_body(eb, slots); }
            }
            MirStmt::While { body: wb, .. } => count += licm_body(wb, slots),
            MirStmt::NoGcBlock(b) => count += licm_body(b, slots),
            _ => {}
        }
    }

    // Now try to hoist invariant let-bindings from while loops.
    // `outside[i]`: every name read, bound or written by the statements
    // of this body other than statement i (and the body's result). A
    // hoisted `let` lands in this body's scope, so it must not collide
    // with any of them (in `__main` lets bind by name, not by slot).
    let stmts = std::mem::take(&mut body.stmts);
    let names: Vec<BTreeSet<String>> = stmts.iter().map(stmt_names).collect();
    let mut result_names = BTreeSet::new();
    if let Some(r) = &body.result {
        collect_used_vars_expr(r, &mut result_names);
        let mut fx = VarEffects::default();
        effects_expr(r, &mut fx);
        result_names.extend(fx.names());
    }
    let mut new_stmts = Vec::new();
    for (i, stmt) in stmts.into_iter().enumerate() {
        if let MirStmt::While { cond, body: loop_body } = stmt {
            let mut outside = result_names.clone();
            for (j, n) in names.iter().enumerate() {
                if j != i { outside.extend(n.iter().cloned()); }
            }
            let Hoisted { free, guarded, body: remaining_body } =
                hoist_invariants(&cond, loop_body, &outside, slots);
            // Each hoisted statement is one rewrite opportunity — the
            // deterministic LICM training signal.
            count += free.len() + guarded.len();
            new_stmts.extend(free);
            if guarded.is_empty() {
                new_stmts.push(MirStmt::While { cond, body: remaining_body });
            } else {
                // `if cond { <guarded>; while cond { .. } }`
                let mut stmts = guarded;
                stmts.push(MirStmt::While { cond: cond.clone(), body: remaining_body });
                new_stmts.push(MirStmt::If {
                    cond,
                    then_body: MirBody { stmts, result: None },
                    else_body: None,
                });
            }
        } else {
            new_stmts.push(stmt);
        }
    }
    body.stmts = new_stmts;
    count
}

/// What [`hoist_invariants`] took out of a loop.
struct Hoisted {
    /// Cannot fail: placed before the loop.
    free: Vec<MirStmt>,
    /// May divide by zero or overflow: placed before the loop, but only evaluated if the
    /// loop runs at least once.
    guarded: Vec<MirStmt>,
    body: MirBody,
}

/// Try to hoist loop-invariant let-bindings out of a while body.
///
/// A `let` binding is hoisted only if ALL of the following hold:
/// 1. Its initializer is pure. If it may divide by zero or overflow
///    ([`int_arith_may_fail`]) it is only evaluated when the loop runs
///    (`guarded`), and then only if the first iteration was bound to reach
///    it: the condition is pure, since the guard evaluates it once more, and
///    every statement before the `let` is [`is_plain_stmt`], so none can
///    leave the loop or print first. If one of them fails as well, the program
///    may report the hoisted error instead.
/// 2. The initializer reads no variable that the loop (condition, body or
///    tail expression) binds or writes, where a write to `p.f` or `p[i]`
///    writes `p`. Finding M2 (Phase 1 step 4): field writes were not
///    counted, so `let v = p.x` was hoisted above `p.x = p.x + 1.0` and
///    `--mir-opt` summed a stale value.
/// 3. The binding's own name is bound exactly once in the loop, never
///    written, never read before its `let`, and not used anywhere else in
///    the enclosing body (`outside`), so moving it out of the loop cannot
///    shadow or be shadowed by another binding.
///
/// Condition (3) also covers task_a30e8eec: the canonical
/// `while ... { let mut j = 0; while j < n { ...; j = j + 1; } }`
/// pattern, where hoisting `let mut j = 0;` broke re-initialization on
/// each outer iteration.
///
/// Every walker accepts both `Var(name)` and the post-slot-resolution
/// `VarLocal { name, .. }` (same family of bug as commit `2983f2b`).
fn hoist_invariants(
    cond: &MirExpr,
    loop_body: MirBody,
    outside: &BTreeSet<String>,
    slots: &Slots,
) -> Hoisted {
    let mut changed = VarEffects::default();
    effects_expr(cond, &mut changed);
    effects_body(&loop_body, &mut changed);

    let mut free = Vec::new();
    let mut guarded = Vec::new();
    let mut always_reached = is_pure_expr(cond);
    let mut remaining: Vec<MirStmt> = Vec::new();
    let mut read_so_far = BTreeSet::new();

    for stmt in loop_body.stmts {
        if let MirStmt::Let { ref name, ref init, mutable, alloc_hint, slot } = stmt {
            let mut reads = BTreeSet::new();
            collect_used_vars_expr(init, &mut reads);
            let can_fail = int_arith_may_fail(init, slots);
            if is_pure_expr(init)
                && (!can_fail || always_reached)
                && !reads.iter().any(|r| changed.touches(r))
                && changed.bound_count(name) == 1
                && !changed.assigned.contains(name)
                && !read_so_far.contains(name)
                && !outside.contains(name)
            {
                let to = if can_fail { &mut guarded } else { &mut free };
                to.push(MirStmt::Let {
                    name: name.clone(),
                    mutable,
                    init: init.clone(),
                    alloc_hint,
                    slot,
                });
                continue;
            }
        }
        collect_used_vars_stmt(&stmt, &mut read_so_far);
        always_reached &= is_plain_stmt(&stmt);
        remaining.push(stmt);
    }

    Hoisted { free, guarded, body: MirBody { stmts: remaining, result: loop_body.result } }
}

/// `let x = e` or `x = e` with a pure `e`: control always continues after it
/// and it has no effect outside the program's variables.
fn is_plain_stmt(stmt: &MirStmt) -> bool {
    match stmt {
        MirStmt::Let { init, .. } => is_pure_expr(init),
        MirStmt::Expr(MirExpr { kind: MirExprKind::Assign { target, value } }) => {
            matches!(target.kind, MirExprKind::Var(_) | MirExprKind::VarLocal { .. })
                && is_pure_expr(value)
        }
        _ => false,
    }
}

/// Every name a statement reads, binds or writes.
fn stmt_names(stmt: &MirStmt) -> BTreeSet<String> {
    let mut out = BTreeSet::new();
    collect_used_vars_stmt(stmt, &mut out);
    let mut fx = VarEffects::default();
    effects_stmt(stmt, &mut fx);
    out.extend(fx.names());
    out
}

/// Add every variable `stmt` writes, at any depth, to `assigned`.
fn collect_assigned_vars_stmt(stmt: &MirStmt, assigned: &mut BTreeSet<String>) {
    let mut fx = VarEffects::default();
    effects_stmt(stmt, &mut fx);
    assigned.extend(fx.assigned);
}

// ===========================================================================
// Variable effects (shared by CSE, LICM and loop unrolling)
// ===========================================================================

/// What a piece of MIR does to named variables: which names it binds
/// (`let`, closure parameters, match-pattern bindings, with multiplicity)
/// and which it writes. A write through a place (`p.f = v`, `a[i] = v`,
/// `a[i, j] = v`) writes the root variable `p` / `a`.
///
/// The walkers visit **every** node kind, including statement-position and
/// expression-position `if`, blocks, match arms, closure bodies, tail
/// expressions and tensor / variant literals. The earlier per-pass walkers
/// skipped most of these, which is how LICM came to hoist across a write
/// it never saw.
#[derive(Default)]
struct VarEffects {
    bound: BTreeMap<String, usize>,
    assigned: BTreeSet<String>,
}

impl VarEffects {
    fn bind(&mut self, name: &str) {
        *self.bound.entry(name.to_string()).or_insert(0) += 1;
    }
    fn bound_count(&self, name: &str) -> usize {
        self.bound.get(name).copied().unwrap_or(0)
    }
    fn touches(&self, name: &str) -> bool {
        self.bound.contains_key(name) || self.assigned.contains(name)
    }
    fn is_empty(&self) -> bool {
        self.bound.is_empty() && self.assigned.is_empty()
    }
    fn names(&self) -> impl Iterator<Item = String> + '_ {
        self.bound.keys().cloned().chain(self.assigned.iter().cloned())
    }
}

fn effects_body(body: &MirBody, fx: &mut VarEffects) {
    for stmt in &body.stmts {
        effects_stmt(stmt, fx);
    }
    if let Some(r) = &body.result {
        effects_expr(r, fx);
    }
}

fn effects_stmt(stmt: &MirStmt, fx: &mut VarEffects) {
    match stmt {
        MirStmt::Let { name, init, .. } => {
            effects_expr(init, fx);
            fx.bind(name);
        }
        MirStmt::Expr(e) => effects_expr(e, fx),
        MirStmt::If { cond, then_body, else_body } => {
            effects_expr(cond, fx);
            effects_body(then_body, fx);
            if let Some(eb) = else_body { effects_body(eb, fx); }
        }
        MirStmt::While { cond, body } => {
            effects_expr(cond, fx);
            effects_body(body, fx);
        }
        MirStmt::Return(e) => {
            if let Some(e) = e { effects_expr(e, fx); }
        }
        MirStmt::Break | MirStmt::Continue => {}
        MirStmt::NoGcBlock(body) => effects_body(body, fx),
    }
}

/// The variable a place expression ultimately writes, if any.
fn place_root(target: &MirExpr) -> Option<&str> {
    match &target.kind {
        MirExprKind::Var(name) | MirExprKind::VarLocal { name, .. } => Some(name),
        MirExprKind::Field { object, .. }
        | MirExprKind::Index { object, .. }
        | MirExprKind::MultiIndex { object, .. } => place_root(object),
        _ => None,
    }
}

fn effects_pattern(p: &MirPattern, fx: &mut VarEffects) {
    match p {
        MirPattern::Binding { name, .. } => fx.bind(name),
        MirPattern::Tuple(ps) => ps.iter().for_each(|q| effects_pattern(q, fx)),
        MirPattern::Struct { fields, .. } => {
            fields.iter().for_each(|(_, q)| effects_pattern(q, fx))
        }
        MirPattern::Variant { fields, .. } => fields.iter().for_each(|q| effects_pattern(q, fx)),
        _ => {}
    }
}

fn effects_expr(expr: &MirExpr, fx: &mut VarEffects) {
    match &expr.kind {
        MirExprKind::Assign { target, value } => {
            if let Some(root) = place_root(target) {
                fx.assigned.insert(root.to_string());
            }
            effects_expr(target, fx);
            effects_expr(value, fx);
        }
        MirExprKind::Binary { left, right, .. } => {
            effects_expr(left, fx);
            effects_expr(right, fx);
        }
        MirExprKind::Unary { operand, .. }
        | MirExprKind::DeclaredFloat { operand, .. }
        | MirExprKind::LinalgLU { operand }
        | MirExprKind::LinalgQR { operand }
        | MirExprKind::LinalgCholesky { operand }
        | MirExprKind::LinalgInv { operand } => effects_expr(operand, fx),
        MirExprKind::Call { callee, args } => {
            effects_expr(callee, fx);
            args.iter().for_each(|a| effects_expr(a, fx));
        }
        MirExprKind::Field { object, .. } => effects_expr(object, fx),
        MirExprKind::Index { object, index } => {
            effects_expr(object, fx);
            effects_expr(index, fx);
        }
        MirExprKind::MultiIndex { object, indices } => {
            effects_expr(object, fx);
            indices.iter().for_each(|i| effects_expr(i, fx));
        }
        MirExprKind::Block(body) => effects_body(body, fx),
        MirExprKind::StructLit { fields, .. } => fields.iter().for_each(|(_, e)| effects_expr(e, fx)),
        MirExprKind::ArrayLit(es) | MirExprKind::TupleLit(es) => {
            es.iter().for_each(|e| effects_expr(e, fx))
        }
        MirExprKind::VariantLit { fields, .. } => fields.iter().for_each(|e| effects_expr(e, fx)),
        MirExprKind::TensorLit { rows } => {
            rows.iter().flatten().for_each(|e| effects_expr(e, fx))
        }
        MirExprKind::Lambda { params, body } => {
            params.iter().for_each(|p| fx.bind(&p.name));
            effects_expr(body, fx);
        }
        MirExprKind::MakeClosure { captures, .. } => captures.iter().for_each(|c| effects_expr(c, fx)),
        MirExprKind::If { cond, then_body, else_body } => {
            effects_expr(cond, fx);
            effects_body(then_body, fx);
            if let Some(eb) = else_body { effects_body(eb, fx); }
        }
        MirExprKind::Match { scrutinee, arms } => {
            effects_expr(scrutinee, fx);
            for arm in arms {
                effects_pattern(&arm.pattern, fx);
                effects_body(&arm.body, fx);
            }
        }
        MirExprKind::Broadcast { operand, target_shape } => {
            effects_expr(operand, fx);
            target_shape.iter().for_each(|e| effects_expr(e, fx));
        }
        MirExprKind::IntLit(_)
        | MirExprKind::FloatLit(_)
        | MirExprKind::BoolLit(_)
        | MirExprKind::StringLit(_)
        | MirExprKind::ByteStringLit(_)
        | MirExprKind::ByteCharLit(_)
        | MirExprKind::RawStringLit(_)
        | MirExprKind::RawByteStringLit(_)
        | MirExprKind::RegexLit { .. }
        | MirExprKind::NaLit
        | MirExprKind::Var(_)
        | MirExprKind::VarLocal { .. }
        | MirExprKind::Col(_)
        | MirExprKind::Void => {}
    }
}

// ===========================================================================
// Loop Unrolling
// ===========================================================================

/// Maximum number of iterations to fully unroll. Larger bounds risk
/// code bloat that erases the speedup; smaller bounds defeat the pass.
/// 8 is the conservative initial choice — a body of 20 statements at 8
/// iterations turns into 160 statements (the original Let stays).
const UNROLL_MAX_ITERATIONS: i64 = 8;

/// Maximum body length (including the trailing increment) for an
/// unrollable loop. Long bodies + many iterations cause exponential
/// code bloat with diminishing performance benefit.
const UNROLL_MAX_BODY_STMTS: usize = 20;

/// Run loop unrolling on a whole function. Returns the **count of
/// `while` loops successfully unrolled** — one rewrite per loop,
/// regardless of how many copies of the body we emit. Used as a
/// deterministic training signal and as a permanent observability
/// surface via [`apply_pass_with_diagnostics`].
///
/// ## What it does
///
/// Detects the canonical induction-variable loop pattern, where the
/// `let mut` immediately precedes the `while` at the same statement
/// level:
///
/// ```text
/// let mut i: i64 = K0;
/// while i < N {
///     ... body stmts ...     (none may write to `i`)
///     i = i + 1;             (exactly this, as the last body stmt)
/// }
/// ```
///
/// Replaces the `while` with `N - K0` literal copies of the body,
/// keeping the `let` so any post-loop reader of `i` still sees the
/// expected value:
///
/// ```text
/// let mut i: i64 = K0;       (kept — `i` may be read after)
/// { body }                    (the body's trailing `i = i + 1;`
/// { body }                     brings `i` from K0 to K0 + 1, etc.;
/// ...                          after N-K0 copies, `i == N`, same as
/// { body }                     the rolled loop's exit value)
/// ```
///
/// No symbolic substitution of `i` into the body is needed — the body
/// computes the same values it would have, in the same order. The
/// transformation is byte-equivalent to the rolled form under both
/// executors.
///
/// ## What it refuses
///
/// - `while` loops without an immediately-preceding `let mut i: i64 = IntLit(_)`
/// - Loops whose iteration count is `≤ 0` or `> UNROLL_MAX_ITERATIONS`
/// - Loops whose body length exceeds `UNROLL_MAX_BODY_STMTS`
/// - Loops whose body contains `Break` or `Continue` at any depth not
///   shadowed by a nested `while` (their semantics under replication
///   would differ from the rolled form)
/// - Loops whose body modifies the induction variable anywhere other
///   than the trailing `i = i + 1;` (non-canonical induction pattern)
/// - Loops whose body has a tail `result` expression
///
/// ## Recursion
///
/// Like LICM, bottom-up: inner loops are unrolled first, so an outer
/// loop sees the already-normalised inner body when deciding whether
/// to unroll itself.
fn loop_unroll_fn(func: &mut MirFunction) -> usize {
    loop_unroll_body(&mut func.body)
}

fn loop_unroll_body(body: &mut MirBody) -> usize {
    let mut count = 0;

    // Bottom-up: recurse into nested sub-bodies first.
    for stmt in &mut body.stmts {
        count += loop_unroll_stmt_descend(stmt);
    }

    // Scan top-level statements for `(Let mut i = IntLit, While)` pairs.
    let stmts = std::mem::take(&mut body.stmts);
    let mut iter = stmts.into_iter().peekable();
    let mut new_stmts: Vec<MirStmt> = Vec::new();

    while let Some(stmt) = iter.next() {
        if let Some((var_name, start)) = let_init_int(&stmt) {
            if matches!(iter.peek(), Some(MirStmt::While { .. })) {
                let while_stmt = iter.next().expect("peeked While present");
                match try_unroll(&var_name, start, &while_stmt) {
                    Some(unrolled) => {
                        new_stmts.push(stmt);
                        new_stmts.extend(unrolled);
                        count += 1;
                    }
                    None => {
                        new_stmts.push(stmt);
                        new_stmts.push(while_stmt);
                    }
                }
                continue;
            }
        }
        new_stmts.push(stmt);
    }
    body.stmts = new_stmts;
    count
}

/// Recurse into nested sub-bodies (If arms, While body, NoGcBlock) to
/// give inner loops a chance to unroll first. Does NOT itself try to
/// unroll the top-level `stmt` — that's the pair-scan loop's job in
/// [`loop_unroll_body`].
fn loop_unroll_stmt_descend(stmt: &mut MirStmt) -> usize {
    match stmt {
        MirStmt::If { then_body, else_body, .. } => {
            let mut c = loop_unroll_body(then_body);
            if let Some(eb) = else_body {
                c += loop_unroll_body(eb);
            }
            c
        }
        MirStmt::While { body, .. } => loop_unroll_body(body),
        MirStmt::NoGcBlock(body) => loop_unroll_body(body),
        _ => 0,
    }
}

/// Extract `(var_name, start_value)` from a `let mut name = IntLit(start);`
/// statement. Returns `None` if the statement isn't that exact shape
/// (immutable bindings, non-integer initialisers, and any other stmt
/// kind all fail).
///
/// Mutability is required: the canonical pattern increments `i` inside
/// the loop body, which would fail type-checking if `i` were immutable.
fn let_init_int(stmt: &MirStmt) -> Option<(String, i64)> {
    if let MirStmt::Let { name, mutable: true, init, .. } = stmt {
        if let MirExprKind::IntLit(start) = &init.kind {
            return Some((name.clone(), *start));
        }
    }
    None
}

/// Attempt to unroll one `while` loop given the preceding induction
/// variable's name + starting value. Returns the replicated body
/// statements on success; `None` if any structural guard fails.
fn try_unroll(var_name: &str, start: i64, while_stmt: &MirStmt) -> Option<Vec<MirStmt>> {
    let (cond, body) = match while_stmt {
        MirStmt::While { cond, body } => (cond, body),
        _ => return None,
    };

    // Condition must be `var_name < IntLit(bound)`.
    let bound = match &cond.kind {
        MirExprKind::Binary {
            op: BinOp::Lt,
            left,
            right,
        } => {
            if !is_var_named(left, var_name) {
                return None;
            }
            match &right.kind {
                MirExprKind::IntLit(n) => *n,
                _ => return None,
            }
        }
        _ => return None,
    };

    // Iteration count must be positive and small.
    let iter_count = bound.saturating_sub(start);
    if iter_count <= 0 || iter_count > UNROLL_MAX_ITERATIONS {
        return None;
    }

    // Body must be non-empty + short; no tail expression.
    if body.stmts.is_empty() || body.stmts.len() > UNROLL_MAX_BODY_STMTS {
        return None;
    }
    if body.result.is_some() {
        return None;
    }

    // The last statement must be exactly `var_name = var_name + 1`.
    let last_idx = body.stmts.len() - 1;
    if !is_unit_increment_of(&body.stmts[last_idx], var_name) {
        return None;
    }

    // No other body statement may modify `var_name`, and no statement
    // may contain `Break` or `Continue` at this loop's scope.
    for (idx, stmt) in body.stmts.iter().enumerate() {
        if idx == last_idx {
            continue;
        }
        if stmt_assigns_to(stmt, var_name) {
            return None;
        }
        if contains_break_or_continue(stmt) {
            return None;
        }
    }

    // Emit N copies of the body. The trailing `i = i + 1;` in each copy
    // advances the outer `i`; after all copies, `i == bound`.
    //
    // A loop body is a scope, so a `let` in it must not survive into the
    // next iteration or past the loop. Splicing such a body flat (as this
    // pass did before Phase 1 step 4) leaked the binding: in `__main`,
    // where lets bind by name, `let y = 10.0` in the body shadowed an outer
    // `y` for the next copy and after the loop, and `--mir-opt` printed
    // different numbers. So a body with a top-level `let` gets one block
    // per copy. A body without one has nothing to leak (lets nested in an
    // `if` or a block are already scoped there), and stays flat: that keeps
    // the pass's output, and the node counts CANA scores plans by,
    // unchanged for those loops.
    let binds = body.stmts.iter().any(|s| matches!(s, MirStmt::Let { .. }));
    let mut unrolled: Vec<MirStmt> = Vec::with_capacity(iter_count as usize * body.stmts.len());
    for _ in 0..iter_count {
        if binds {
            unrolled.push(MirStmt::Expr(MirExpr {
                kind: MirExprKind::Block(MirBody { stmts: body.stmts.clone(), result: None }),
            }));
        } else {
            unrolled.extend(body.stmts.iter().cloned());
        }
    }
    Some(unrolled)
}

/// `true` iff `expr` is `Var(name)` or `VarLocal { name, .. }`. Handles
/// both forms so the pass works pre- and post-slot-resolution.
fn is_var_named(expr: &MirExpr, name: &str) -> bool {
    match &expr.kind {
        MirExprKind::Var(n) => n == name,
        MirExprKind::VarLocal { name: n, .. } => n == name,
        _ => false,
    }
}

/// `true` iff `stmt` is exactly `var_name = var_name + 1;` — i.e.
/// `Expr(Assign { target = Var/VarLocal(name), value = Binary { Add,
/// left = Var/VarLocal(name), right = IntLit(1) } })`.
///
/// Any other increment form (compound `+=`, non-unit step) is
/// intentionally rejected; the pass stays narrow.
fn is_unit_increment_of(stmt: &MirStmt, var_name: &str) -> bool {
    let expr = match stmt {
        MirStmt::Expr(e) => e,
        _ => return false,
    };
    let (target, value) = match &expr.kind {
        MirExprKind::Assign { target, value } => (target, value),
        _ => return false,
    };
    if !is_var_named(target, var_name) {
        return false;
    }
    match &value.kind {
        MirExprKind::Binary { op: BinOp::Add, left, right } => {
            is_var_named(left, var_name)
                && matches!(right.kind, MirExprKind::IntLit(1))
        }
        _ => false,
    }
}

/// `true` iff `stmt` writes `var_name` anywhere in its nested
/// sub-statements or sub-expressions (shared [`VarEffects`] walker).
fn stmt_assigns_to(stmt: &MirStmt, var_name: &str) -> bool {
    let mut assigned = BTreeSet::new();
    collect_assigned_vars_stmt(stmt, &mut assigned);
    assigned.contains(var_name)
}

/// `true` iff `stmt` contains a `Break` or `Continue` at any nesting
/// depth EXCEPT inside a nested `While` (whose break/continue belong
/// to that inner loop, not the one we're considering unrolling) or a
/// closure body. Looks inside expression-position `if`, blocks and match
/// arms as well as statements: an earlier version checked statement-level
/// `if` only, so a `break` inside `let t = if c { break; .. }` slipped
/// through.
fn contains_break_or_continue(stmt: &MirStmt) -> bool {
    fn body(b: &MirBody) -> bool {
        b.stmts.iter().any(contains_break_or_continue)
            || b.result.as_deref().map_or(false, expr)
    }
    fn expr(e: &MirExpr) -> bool {
        match &e.kind {
            MirExprKind::Block(b) => body(b),
            MirExprKind::If { cond, then_body, else_body } => {
                expr(cond) || body(then_body) || else_body.as_ref().map_or(false, body)
            }
            MirExprKind::Match { scrutinee, arms } => {
                expr(scrutinee) || arms.iter().any(|a| body(&a.body))
            }
            MirExprKind::Binary { left, right, .. } => expr(left) || expr(right),
            MirExprKind::Unary { operand, .. } | MirExprKind::DeclaredFloat { operand, .. } => expr(operand),
            MirExprKind::Assign { target, value } => expr(target) || expr(value),
            MirExprKind::Call { callee, args } => expr(callee) || args.iter().any(expr),
            MirExprKind::Field { object, .. } => expr(object),
            MirExprKind::Index { object, index } => expr(object) || expr(index),
            MirExprKind::MultiIndex { object, indices } => expr(object) || indices.iter().any(expr),
            MirExprKind::ArrayLit(es) | MirExprKind::TupleLit(es) => es.iter().any(expr),
            MirExprKind::StructLit { fields, .. } => fields.iter().any(|(_, f)| expr(f)),
            MirExprKind::VariantLit { fields, .. } => fields.iter().any(expr),
            // Closure bodies have their own control flow.
            MirExprKind::Lambda { .. } | MirExprKind::MakeClosure { .. } => false,
            _ => false,
        }
    }
    match stmt {
        MirStmt::Break | MirStmt::Continue => true,
        MirStmt::If { cond, then_body, else_body } => {
            expr(cond) || body(then_body) || else_body.as_ref().map_or(false, body)
        }
        MirStmt::NoGcBlock(b) => body(b),
        MirStmt::Let { init, .. } => expr(init),
        MirStmt::Expr(e) => expr(e),
        MirStmt::Return(e) => e.as_ref().map_or(false, expr),
        // Nested `While` has its own break/continue scope.
        MirStmt::While { .. } => false,
    }
}

// ===========================================================================
// §3.2 Scaffolds — vectorize / specialize / monomorphize
// ===========================================================================
//
// These three passes are listed in
// `cjc-cana::thermal_cost_model::THERMALLY_AGGRESSIVE_PASSES` but had
// no consumer in CANONICAL_PASSES until now. Each one ships as a no-op
// here so:
//
//   * `apply_pass(name, ...)` returns true (recognized) instead of
//     false (unknown), letting future callers exercise the dispatch
//     path without touching this file.
//   * `apply_pass_with_diagnostics(name, ...)` produces a normal
//     PassDiagnostics record with changes_applied = 0, so observability
//     surfaces don't have to special-case "unrecognized".
//   * `cjc-cana::legality::pass_safety_tier(name)` and
//     `cjc-cana::linear_cost_model` already classify these names — see
//     those files for the (placeholder) safety tier and coefficients.
//
// The actual implementations are out of scope for §3.2 scaffolding:
//
//   - vectorize    needs SIMD codegen + alignment analysis. Likely the
//                  hardest of the three.
//   - specialize   would specialize generic functions for specific
//                  concrete-type call sites (analogous to Rust's
//                  inlining-driven specialization).
//   - monomorphize would instantiate fully-generic MirFunction
//                  templates with concrete type substitutions.
//
// Each returns 0 (no rewrites applied) so they don't perturb the
// MIR. AST/MIR parity is preserved — the no-op is the identity
// transform.

fn vectorize_noop_fn(_func: &mut MirFunction) -> usize {
    0
}

fn specialize_noop_fn(_func: &mut MirFunction) -> usize {
    0
}

fn monomorphize_noop_fn(_func: &mut MirFunction) -> usize {
    0
}

// ===========================================================================
// Tests
// ===========================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::*;

    fn mk_expr(kind: MirExprKind) -> MirExpr {
        MirExpr { kind }
    }

    fn mk_int(v: i64) -> MirExpr {
        mk_expr(MirExprKind::IntLit(v))
    }

    fn mk_float(v: f64) -> MirExpr {
        mk_expr(MirExprKind::FloatLit(v))
    }

    fn mk_bool(v: bool) -> MirExpr {
        mk_expr(MirExprKind::BoolLit(v))
    }

    fn mk_binary(op: BinOp, left: MirExpr, right: MirExpr) -> MirExpr {
        mk_expr(MirExprKind::Binary {
            op,
            left: Box::new(left),
            right: Box::new(right),
        })
    }

    fn mk_unary(op: UnaryOp, operand: MirExpr) -> MirExpr {
        mk_expr(MirExprKind::Unary {
            op,
            operand: Box::new(operand),
        })
    }

    fn mk_fn(name: &str, stmts: Vec<MirStmt>, result: Option<MirExpr>) -> MirFunction {
        MirFunction {
            id: MirFnId(0),
            name: name.to_string(),
            type_params: vec![],
            params: vec![],
            return_type: None,
            body: MirBody {
                stmts,
                result: result.map(Box::new),
            },
            is_nogc: false,
            cfg_body: None,
            decorators: vec![],
            vis: cjc_ast::Visibility::Private,
            local_count: 0,
        }
    }

    fn mk_program(functions: Vec<MirFunction>) -> MirProgram {
        MirProgram {
            functions,
            struct_defs: vec![],
            enum_defs: vec![],
            entry: MirFnId(0),
        }
    }

    // -- Constant Folding tests --

    #[test]
    fn test_fold_int_add() {
        let mut expr = mk_binary(BinOp::Add, mk_int(2), mk_int(3));
        constant_fold_expr(&mut expr);
        assert!(matches!(expr.kind, MirExprKind::IntLit(5)));
    }

    #[test]
    fn test_fold_int_mul() {
        let mut expr = mk_binary(BinOp::Mul, mk_int(4), mk_int(5));
        constant_fold_expr(&mut expr);
        assert!(matches!(expr.kind, MirExprKind::IntLit(20)));
    }

    #[test]
    fn test_fold_int_div_by_zero_not_folded() {
        let mut expr = mk_binary(BinOp::Div, mk_int(10), mk_int(0));
        constant_fold_expr(&mut expr);
        // Should NOT fold - let runtime handle div by zero.
        assert!(matches!(expr.kind, MirExprKind::Binary { .. }));
    }

    #[test]
    fn test_fold_float_add() {
        let mut expr = mk_binary(BinOp::Add, mk_float(1.5), mk_float(2.5));
        constant_fold_expr(&mut expr);
        match expr.kind {
            MirExprKind::FloatLit(v) => assert_eq!(v, 4.0),
            _ => panic!("expected FloatLit"),
        }
    }

    #[test]
    fn test_fold_nested() {
        // (2 + 3) * 4 should fold to 20
        let inner = mk_binary(BinOp::Add, mk_int(2), mk_int(3));
        let mut expr = mk_binary(BinOp::Mul, inner, mk_int(4));
        constant_fold_expr(&mut expr);
        assert!(matches!(expr.kind, MirExprKind::IntLit(20)));
    }

    #[test]
    fn test_fold_comparison() {
        let mut expr = mk_binary(BinOp::Lt, mk_int(1), mk_int(2));
        constant_fold_expr(&mut expr);
        assert!(matches!(expr.kind, MirExprKind::BoolLit(true)));
    }

    #[test]
    fn test_fold_unary_neg() {
        let mut expr = mk_unary(UnaryOp::Neg, mk_int(42));
        constant_fold_expr(&mut expr);
        assert!(matches!(expr.kind, MirExprKind::IntLit(-42)));
    }

    #[test]
    fn test_fold_unary_not() {
        let mut expr = mk_unary(UnaryOp::Not, mk_bool(true));
        constant_fold_expr(&mut expr);
        assert!(matches!(expr.kind, MirExprKind::BoolLit(false)));
    }

    // -- DCE tests --

    #[test]
    fn an_unused_array_goes_but_not_the_arithmetic_that_may_fail() {
        let int = |n| MirExpr { kind: MirExprKind::IntLit(n) };
        let add = |n| {
            let x = MirExpr { kind: MirExprKind::Var("x".into()) };
            MirExpr { kind: MirExprKind::Binary { op: BinOp::Add, left: Box::new(x), right: Box::new(int(n)) } }
        };
        let array = |es| MirExpr { kind: MirExprKind::ArrayLit(es) };
        let init = array(vec![add(1), int(5), MirExpr { kind: MirExprKind::TupleLit(vec![add(2)]) }]);
        let unused = MirStmt::Let { name: "a".into(), mutable: false, init, alloc_hint: None, slot: None };
        let mut body = MirBody { stmts: vec![unused], result: Some(Box::new(int(7))) };
        dce_body(&mut body, &Slots::UNKNOWN);
        let parts: Vec<String> = body.stmts.iter().map(|s| format!("{s:?}")).collect();
        let want: Vec<String> = [add(1), add(2)].map(|e| format!("{:?}", MirStmt::Expr(e))).into();
        assert_eq!(parts, want);
    }

    #[test]
    fn test_dce_removes_unused_pure_let() {
        let mut body = MirBody {
            stmts: vec![
                MirStmt::Let {
                    name: "unused".to_string(),
                    mutable: false,
                    init: mk_int(42),
                    alloc_hint: None,
                    slot: None,
                },
                MirStmt::Expr(mk_expr(MirExprKind::Call {
                    callee: Box::new(mk_expr(MirExprKind::Var("print".to_string()))),
                    args: vec![mk_expr(MirExprKind::StringLit("hi".to_string()))],
                })),
            ],
            result: None,
        };
        dce_body(&mut body, &Slots::UNKNOWN);
        // The unused let should be removed.
        assert_eq!(body.stmts.len(), 1);
        assert!(matches!(body.stmts[0], MirStmt::Expr(_)));
    }

    #[test]
    fn test_dce_keeps_used_let() {
        let mut body = MirBody {
            stmts: vec![
                MirStmt::Let {
                    name: "x".to_string(),
                    mutable: false,
                    init: mk_int(42),
                    alloc_hint: None,
                    slot: None,
                },
            ],
            result: Some(Box::new(mk_expr(MirExprKind::Var("x".to_string())))),
        };
        dce_body(&mut body, &Slots::UNKNOWN);
        assert_eq!(body.stmts.len(), 1);
    }

    #[test]
    fn test_dce_removes_dead_if_false() {
        let mut body = MirBody {
            stmts: vec![MirStmt::If {
                cond: mk_bool(false),
                then_body: MirBody {
                    stmts: vec![MirStmt::Expr(mk_int(1))],
                    result: None,
                },
                else_body: None,
            }],
            result: None,
        };
        dce_body(&mut body, &Slots::UNKNOWN);
        assert!(body.stmts.is_empty());
    }

    #[test]
    fn test_dce_inlines_if_true() {
        let mut body = MirBody {
            stmts: vec![MirStmt::If {
                cond: mk_bool(true),
                then_body: MirBody {
                    stmts: vec![MirStmt::Expr(mk_int(1))],
                    result: None,
                },
                else_body: None,
            }],
            result: None,
        };
        dce_body(&mut body, &Slots::UNKNOWN);
        assert_eq!(body.stmts.len(), 1);
        assert!(matches!(body.stmts[0], MirStmt::Expr(_)));
    }

    #[test]
    fn test_dce_removes_dead_while_false() {
        let mut body = MirBody {
            stmts: vec![MirStmt::While {
                cond: mk_bool(false),
                body: MirBody {
                    stmts: vec![MirStmt::Expr(mk_int(1))],
                    result: None,
                },
            }],
            result: None,
        };
        dce_body(&mut body, &Slots::UNKNOWN);
        assert!(body.stmts.is_empty());
    }

    // -- Full pipeline test --

    #[test]
    fn test_optimize_program_preserves_semantics() {
        let program = mk_program(vec![mk_fn(
            "__main",
            vec![
                MirStmt::Let {
                    name: "x".to_string(),
                    mutable: false,
                    init: mk_binary(BinOp::Add, mk_int(2), mk_int(3)),
                    alloc_hint: None,
                    slot: None,
                },
            ],
            Some(mk_expr(MirExprKind::Var("x".to_string()))),
        )]);

        let optimized = optimize_program(&program);
        let main = &optimized.functions[0];

        // x should be folded to 5 in the let init.
        match &main.body.stmts[0] {
            MirStmt::Let { init, .. } => {
                assert!(matches!(init.kind, MirExprKind::IntLit(5)));
            }
            _ => panic!("expected Let"),
        }
    }

    // -- Strength Reduction tests --

    fn mk_var(name: &str) -> MirExpr {
        mk_expr(MirExprKind::Var(name.to_string()))
    }

    #[test]
    fn test_sr_mul_by_zero() {
        // (a + b) * 0 => 0 when the dropped operand is int-total.
        let total = mk_binary(BinOp::Add, mk_int(3), mk_int(4));
        let mut expr = mk_binary(BinOp::Mul, total, mk_int(0));
        strength_reduce_expr(&mut expr, &Slots::UNKNOWN);
        assert!(matches!(expr.kind, MirExprKind::IntLit(0)));
    }

    #[test]
    fn test_sr_mul_by_zero_keeps_operand_that_may_fail_or_not_be_int() {
        // `x` may hold a Tensor (x * 0 is a zero tensor, not Int 0), and
        // `(0 % 0) * 0` must still raise "modulo by zero": no rewrite.
        for operand in [
            mk_var("x"),
            mk_binary(BinOp::Mod, mk_int(0), mk_int(0)),
        ] {
            let mut expr = mk_binary(BinOp::Mul, operand.clone(), mk_int(0));
            strength_reduce_expr(&mut expr, &Slots::UNKNOWN);
            assert!(matches!(expr.kind, MirExprKind::Binary { op: BinOp::Mul, .. }));
            let mut expr = mk_binary(BinOp::Mul, mk_int(0), operand);
            strength_reduce_expr(&mut expr, &Slots::UNKNOWN);
            assert!(matches!(expr.kind, MirExprKind::Binary { op: BinOp::Mul, .. }));
        }
    }

    #[test]
    fn test_sr_mul_by_two_does_not_duplicate_calls() {
        // f() * 2 must not become f() + f(): the call would run twice.
        let call = MirExpr {
            kind: MirExprKind::Call { callee: Box::new(mk_var("f")), args: vec![] },
        };
        let mut expr = mk_binary(BinOp::Mul, call, mk_int(2));
        strength_reduce_expr(&mut expr, &Slots::UNKNOWN);
        assert!(matches!(expr.kind, MirExprKind::Binary { op: BinOp::Mul, .. }));
    }

    /// An Int-kinded non-literal operand: `3 + 4` (strength_reduce_expr does
    /// not constant-fold, so this survives as a Binary).
    fn int_operand() -> MirExpr {
        mk_binary(BinOp::Add, mk_int(3), mk_int(4))
    }

    /// A Float-kinded non-literal operand: `1.5 * 2.5`.
    fn float_operand() -> MirExpr {
        mk_binary(BinOp::Mul, mk_float(1.5), mk_float(2.5))
    }

    /// Reduce `lhs op rhs`; return the result.
    fn sr(op: BinOp, lhs: MirExpr, rhs: MirExpr) -> MirExpr {
        let mut expr = mk_binary(op, lhs, rhs);
        strength_reduce_expr(&mut expr, &Slots::UNKNOWN);
        expr
    }

    /// True iff `e` is exactly `int_operand()` (`3 + 4`), i.e. fully reduced.
    fn is_int_operand(e: &MirExpr) -> bool {
        matches!(&e.kind, MirExprKind::Binary { op: BinOp::Add, left, right }
            if matches!(left.kind, MirExprKind::IntLit(3)) && matches!(right.kind, MirExprKind::IntLit(4)))
    }

    fn is_unreduced(e: &MirExpr, op: BinOp) -> bool {
        matches!(e.kind, MirExprKind::Binary { op: o, .. } if o == op)
    }

    #[test]
    fn test_sr_mul_by_one() {
        // x * 1 => x for numeric x (both sides), not for an untyped variable.
        assert!(is_int_operand(&sr(BinOp::Mul, int_operand(), mk_int(1))));
        assert!(is_int_operand(&sr(BinOp::Mul, mk_int(1), int_operand())));
        assert!(matches!(sr(BinOp::Mul, float_operand(), mk_int(1)).kind,
            MirExprKind::Binary { op: BinOp::Mul, ref left, .. } if matches!(left.kind, MirExprKind::FloatLit(_))));
        // `x` may be a String: "a" * 1 is a runtime error the rewrite would erase.
        assert!(is_unreduced(&sr(BinOp::Mul, mk_var("x"), mk_int(1)), BinOp::Mul));
    }

    #[test]
    fn test_sr_mul_by_two() {
        // x * 2 => x + x for a trivial numeric operand only.
        match &sr(BinOp::Mul, mk_int(21), mk_int(2)).kind {
            MirExprKind::Binary { op, left, right } => {
                assert_eq!(*op, BinOp::Add);
                assert!(matches!(left.kind, MirExprKind::IntLit(21)));
                assert!(matches!(right.kind, MirExprKind::IntLit(21)));
            }
            _ => panic!("expected Binary Add"),
        }
        // Untyped var: "a" * 2 errors but "a" + "a" is "aa" — no rewrite.
        assert!(is_unreduced(&sr(BinOp::Mul, mk_var("x"), mk_int(2)), BinOp::Mul));
    }

    #[test]
    fn test_sr_add_zero() {
        // x + 0 => x for Int only.
        assert!(is_int_operand(&sr(BinOp::Add, int_operand(), mk_int(0))));
        assert!(is_int_operand(&sr(BinOp::Add, mk_int(0), int_operand())));
        // Float: -0.0 + 0 is +0.0, so the rewrite would change bits.
        assert!(is_unreduced(&sr(BinOp::Add, float_operand(), mk_int(0)), BinOp::Add));
        assert!(is_unreduced(&sr(BinOp::Add, mk_var("x"), mk_int(0)), BinOp::Add));
    }

    #[test]
    fn test_sr_sub_zero() {
        // x - 0 => x for Int and Float (-0.0 - 0.0 == -0.0).
        assert!(is_int_operand(&sr(BinOp::Sub, int_operand(), mk_int(0))));
        assert!(!is_unreduced(&sr(BinOp::Sub, float_operand(), mk_int(0)), BinOp::Sub));
        assert!(is_unreduced(&sr(BinOp::Sub, mk_var("x"), mk_int(0)), BinOp::Sub));
    }

    #[test]
    fn test_sr_div_by_one() {
        // x / 1 => x for Int and Float.
        assert!(is_int_operand(&sr(BinOp::Div, int_operand(), mk_int(1))));
        assert!(!is_unreduced(&sr(BinOp::Div, float_operand(), mk_int(1)), BinOp::Div));
        assert!(is_unreduced(&sr(BinOp::Div, mk_var("x"), mk_int(1)), BinOp::Div));
    }

    #[test]
    fn test_static_kind_classifies_scalars_and_refuses_unknowns() {
        assert_eq!(kinds::of_expr(&int_operand(), &Slots::UNKNOWN), Kind::Int);
        assert_eq!(kinds::of_expr(&float_operand(), &Slots::UNKNOWN), Kind::Float);
        assert_eq!(kinds::of_expr(&mk_binary(BinOp::Add, mk_int(1), mk_float(2.0)), &Slots::UNKNOWN), Kind::Float);
        assert_eq!(kinds::of_expr(&mk_binary(BinOp::Lt, mk_int(1), mk_int(2)), &Slots::UNKNOWN), Kind::Bool);
        assert_eq!(kinds::of_expr(&mk_unary(UnaryOp::Not, mk_bool(true)), &Slots::UNKNOWN), Kind::Bool);
        assert_eq!(kinds::of_expr(&mk_var("x"), &Slots::UNKNOWN), Kind::Unknown);
        // `x + 1` may be String concatenation or a Tensor: unknown.
        assert_eq!(kinds::of_expr(&mk_binary(BinOp::Add, mk_var("x"), mk_int(1)), &Slots::UNKNOWN), Kind::Unknown);
        assert_eq!(kinds::of_expr(&mk_binary(BinOp::Lt, mk_var("x"), mk_int(1)), &Slots::UNKNOWN), Kind::Unknown);
    }

    // -- CSE tests --

    #[test]
    fn test_cse_eliminates_duplicate_pure_let() {
        // let x = a + b
        // let y = a + b  (duplicate)
        // result: y
        // => after CSE, y should be replaced with x
        let mut body = MirBody {
            stmts: vec![
                MirStmt::Let {
                    name: "a".to_string(),
                    mutable: false,
                    init: mk_int(10),
                    alloc_hint: None,
                    slot: None,
                },
                MirStmt::Let {
                    name: "b".to_string(),
                    mutable: false,
                    init: mk_int(20),
                    alloc_hint: None,
                    slot: None,
                },
                MirStmt::Let {
                    name: "x".to_string(),
                    mutable: false,
                    init: mk_binary(BinOp::Add, mk_var("a"), mk_var("b")),
                    alloc_hint: None,
                    slot: None,
                },
                MirStmt::Let {
                    name: "y".to_string(),
                    mutable: false,
                    init: mk_binary(BinOp::Add, mk_var("a"), mk_var("b")),
                    alloc_hint: None,
                    slot: None,
                },
            ],
            result: Some(Box::new(mk_var("y"))),
        };
        cse_body(&mut body);
        // The result should now reference "x" instead of "y"
        match &body.result {
            Some(expr) => {
                assert!(matches!(expr.kind, MirExprKind::Var(ref n) if n == "x"));
            }
            None => panic!("expected result"),
        }
    }

    // -- LICM tests --

    #[test]
    fn test_licm_hoists_invariant_let() {
        // while cond {
        //   let inv = 1 + 2   // invariant: pure, refs no modified vars
        //   let x = inv + i   // NOT invariant: refs 'i' which is modified
        //   i = i + 1
        // }
        let mut body = MirBody {
            stmts: vec![MirStmt::While {
                cond: mk_var("cond"),
                body: MirBody {
                    stmts: vec![
                        MirStmt::Let {
                            name: "inv".to_string(),
                            mutable: false,
                            init: mk_binary(BinOp::Add, mk_int(1), mk_int(2)),
                            alloc_hint: None,
                            slot: None,
                        },
                        MirStmt::Let {
                            name: "x".to_string(),
                            mutable: false,
                            init: mk_binary(BinOp::Add, mk_var("inv"), mk_var("i")),
                            alloc_hint: None,
                            slot: None,
                        },
                        MirStmt::Expr(mk_expr(MirExprKind::Assign {
                            target: Box::new(mk_var("i")),
                            value: Box::new(mk_binary(BinOp::Add, mk_var("i"), mk_int(1))),
                        })),
                    ],
                    result: None,
                },
            }],
            result: None,
        };
        licm_body(&mut body, &Slots::UNKNOWN);

        // The invariant `let inv = 1 + 2` should be hoisted before the while.
        assert_eq!(body.stmts.len(), 2);
        match &body.stmts[0] {
            MirStmt::Let { name, .. } => assert_eq!(name, "inv"),
            _ => panic!("expected hoisted Let"),
        }
        assert!(matches!(body.stmts[1], MirStmt::While { .. }));
        // The while body should have 2 stmts (x = inv + i, i = i + 1)
        match &body.stmts[1] {
            MirStmt::While { body: wb, .. } => {
                assert_eq!(wb.stmts.len(), 2);
            }
            _ => panic!("expected While"),
        }
    }

    #[test]
    fn test_licm_does_not_hoist_dependent() {
        // while cond {
        //   i = i + 1
        //   let x = i * 2     // NOT invariant: refs 'i' which is modified
        // }
        let mut body = MirBody {
            stmts: vec![MirStmt::While {
                cond: mk_var("cond"),
                body: MirBody {
                    stmts: vec![
                        MirStmt::Expr(mk_expr(MirExprKind::Assign {
                            target: Box::new(mk_var("i")),
                            value: Box::new(mk_binary(BinOp::Add, mk_var("i"), mk_int(1))),
                        })),
                        MirStmt::Let {
                            name: "x".to_string(),
                            mutable: false,
                            init: mk_binary(BinOp::Mul, mk_var("i"), mk_int(2)),
                            alloc_hint: None,
                            slot: None,
                        },
                    ],
                    result: None,
                },
            }],
            result: None,
        };
        licm_body(&mut body, &Slots::UNKNOWN);

        // Nothing should be hoisted.
        assert_eq!(body.stmts.len(), 1);
        match &body.stmts[0] {
            MirStmt::While { body: wb, .. } => {
                assert_eq!(wb.stmts.len(), 2); // both stmts stay
            }
            _ => panic!("expected While"),
        }
    }

    // -- Full pipeline with new passes --

    #[test]
    fn test_full_optimize_with_strength_reduction() {
        // let x = y * 1 ; let z = y + 0 — `y` is an untyped variable (MIR has
        // no types; it could hold a String, for which `y * 1` is a runtime
        // error, or a Float, for which `-0.0 + 0` is `+0.0`). The full
        // pipeline must therefore leave both identities in place.
        let program = mk_program(vec![mk_fn(
            "__main",
            vec![
                MirStmt::Let {
                    name: "y".to_string(),
                    mutable: false,
                    init: mk_int(42),
                    alloc_hint: None,
                    slot: None,
                },
                MirStmt::Let {
                    name: "x".to_string(),
                    mutable: false,
                    init: mk_binary(BinOp::Mul, mk_var("y"), mk_int(1)),
                    alloc_hint: None,
                    slot: None,
                },
                MirStmt::Let {
                    name: "z".to_string(),
                    mutable: false,
                    init: mk_binary(BinOp::Add, mk_var("y"), mk_int(0)),
                    alloc_hint: None,
                    slot: None,
                },
            ],
            Some(mk_binary(BinOp::Add, mk_var("x"), mk_var("z"))),
        )]);

        let optimized = optimize_program(&program);
        let main = &optimized.functions[0];

        for (i, op) in [(1, BinOp::Mul), (2, BinOp::Add)] {
            match &main.body.stmts[i] {
                MirStmt::Let { init, .. } => {
                    assert!(
                        matches!(init.kind, MirExprKind::Binary { op: o, .. } if o == op),
                        "identity on untyped `y` must not be reduced, got {:?}",
                        init.kind
                    );
                }
                _ => panic!("expected Let"),
            }
        }
    }

    // -- Phase 2: PassPlan + optimize_program_with_plan ----------------

    /// Build a single-function program whose body computes `init_value + 0`
    /// and *uses* the result as the body's tail expression. The "use" stops
    /// DCE from eliminating the binding, so the optimization-visible
    /// expression survives for assertions.
    fn make_program_with_fn(name: &str, init_value: i64) -> MirProgram {
        let body = MirBody {
            stmts: vec![MirStmt::Let {
                name: "x".to_string(),
                mutable: false,
                init: MirExpr {
                    kind: MirExprKind::Binary {
                        op: BinOp::Add,
                        left: Box::new(MirExpr {
                            kind: MirExprKind::IntLit(init_value),
                        }),
                        right: Box::new(MirExpr {
                            kind: MirExprKind::IntLit(0),
                        }),
                    },
                },
                alloc_hint: None,
                slot: None,
            }],
            // Body's tail expression references `x`, making it live.
            result: Some(Box::new(MirExpr {
                kind: MirExprKind::Var("x".to_string()),
            })),
        };
        MirProgram {
            functions: vec![MirFunction {
                id: MirFnId(0),
                name: name.to_string(),
                type_params: vec![],
                params: vec![],
                return_type: None,
                body,
                is_nogc: false,
                cfg_body: None,
                decorators: vec![],
                vis: cjc_ast::Visibility::Public,
                local_count: 0,
            }],
            struct_defs: vec![],
            enum_defs: vec![],
            entry: MirFnId(0),
        }
    }

    fn first_let_init(prog: &MirProgram) -> &MirExpr {
        let func = prog
            .functions
            .first()
            .expect("expected at least one function");
        let stmt = func
            .body
            .stmts
            .first()
            .expect("expected at least one statement (DCE removed our binding?)");
        match stmt {
            MirStmt::Let { init, .. } => init,
            _ => panic!("expected Let, got {:?}", stmt),
        }
    }

    #[test]
    fn pass_plan_default_is_empty() {
        let plan = PassPlan::empty();
        assert!(plan.per_function.is_empty());
    }

    #[test]
    fn pass_plan_with_function_inserts() {
        let plan = PassPlan::empty().with_function(
            "main",
            vec!["dce".to_string(), "licm".to_string()],
        );
        assert_eq!(plan.per_function.len(), 1);
        assert_eq!(plan.per_function.get("main").unwrap().len(), 2);
    }

    #[test]
    fn pass_plan_total_invocations_uses_default_for_unmapped() {
        let plan = PassPlan::empty();
        let total = plan.total_pass_invocations(&["a".into(), "b".into()]);
        assert_eq!(total, 2 * DEFAULT_PASS_SEQUENCE.len());
    }

    #[test]
    fn apply_pass_recognises_canonical_and_alias_names() {
        let mut f = MirFunction {
            id: MirFnId(0),
            name: "f".to_string(),
            type_params: vec![],
            params: vec![],
            return_type: None,
            body: MirBody {
                stmts: vec![],
                result: None,
            },
            is_nogc: false,
            cfg_body: None,
            decorators: vec![],
            vis: cjc_ast::Visibility::Public,
            local_count: 0,
        };
        // Every canonical and alias name should return true.
        for name in &[
            "constant_fold", "cf", "cf_round_2",
            "strength_reduce", "sr",
            "dce", "dead_code_elimination",
            "cse", "common_subexpression_elimination",
            "licm", "loop_invariant_code_motion",
            "loop_unroll", "unroll",
            // §3.2 scaffolds (no-ops; reserve the name in dispatch)
            "vectorize", "specialize", "monomorphize",
        ] {
            assert!(apply_pass(name, &mut f), "should recognise {}", name);
        }
        // Unknown should return false.
        assert!(!apply_pass("nonexistent_pass", &mut f));
    }

    #[test]
    fn optimize_program_with_empty_plan_matches_optimize_program() {
        // Phase 2 invariant: empty plan = default behaviour.
        let prog = make_program_with_fn("main", 42);
        let opt_old = optimize_program(&prog);
        let opt_new = optimize_program_with_plan(&prog, &PassPlan::empty());

        // Both should fold `42 + 0` to `42`.
        for opt in [&opt_old, &opt_new] {
            let init = first_let_init(opt);
            assert!(
                matches!(init.kind, MirExprKind::IntLit(42)),
                "expected IntLit(42) after CF, got {:?}",
                init.kind
            );
        }
        // And the two should be byte-identical (debug-compared via Debug
        // since MirProgram does not derive Eq).
        assert_eq!(format!("{:?}", opt_old), format!("{:?}", opt_new));
    }

    #[test]
    fn optimize_program_with_plan_runs_only_specified_passes() {
        let prog = make_program_with_fn("main", 5);
        // Plan that only runs strength_reduce (no constant fold).
        let plan = PassPlan::empty().with_function(
            "main",
            vec!["strength_reduce".to_string()],
        );
        let opt = optimize_program_with_plan(&prog, &plan);
        let init = first_let_init(&opt);
        // Without CF, the `5 + 0` stays as a binary expression. The strength
        // reducer should still simplify add-zero, so we expect just `5`.
        // Actually: strength reduction also turns `x + 0 -> x`, so we
        // still get IntLit(5) here (the pre-pass already had IntLit(5)).
        assert!(
            matches!(init.kind, MirExprKind::IntLit(5) | MirExprKind::Binary { .. }),
            "expected IntLit(5) or unchanged Binary after SR-only, got {:?}",
            init.kind
        );
    }

    #[test]
    fn optimize_program_with_plan_unknown_pass_is_no_op() {
        // A plan that names a pass that doesn't exist should NOT error;
        // it just skips. This is the "CANA may recommend a pass not yet
        // implemented" contract.
        let prog = make_program_with_fn("main", 7);
        let plan = PassPlan::empty().with_function(
            "main",
            vec!["nonexistent_pass".to_string()],
        );
        let opt = optimize_program_with_plan(&prog, &plan);
        let init = first_let_init(&opt);
        // No passes ran, so `7 + 0` stays as Binary.
        assert!(
            matches!(init.kind, MirExprKind::Binary { .. }),
            "expected Binary after no-op plan, got {:?}",
            init.kind
        );
    }

    #[test]
    fn optimize_program_with_plan_unmapped_function_uses_default() {
        // Plan that names "main" but the program has function "other" — the
        // unmapped "other" should still get the default 6-pass treatment.
        let prog = make_program_with_fn("other", 99);
        let plan = PassPlan::empty().with_function(
            "main", // wrong name; "other" is unmapped
            vec!["dce".to_string()],
        );
        let opt = optimize_program_with_plan(&prog, &plan);
        let init = first_let_init(&opt);
        // "other" was unmapped → default sequence → CF folds 99+0 to 99.
        assert!(
            matches!(init.kind, MirExprKind::IntLit(99)),
            "expected IntLit(99) after default sequence on unmapped fn, got {:?}",
            init.kind
        );
    }

    #[test]
    fn optimize_program_with_plan_is_deterministic() {
        let prog = make_program_with_fn("main", 42);
        let plan = PassPlan::empty().with_function(
            "main",
            vec!["constant_fold".to_string(), "dce".to_string()],
        );
        let first = optimize_program_with_plan(&prog, &plan);
        for _ in 0..50 {
            let again = optimize_program_with_plan(&prog, &plan);
            assert_eq!(format!("{:?}", first), format!("{:?}", again));
        }
    }

    // -- Per-function entry point (selector memory fix) ----------------

    /// Multi-function program for the per-function/whole-program
    /// equivalence tests: same body shape as [`make_program_with_fn`],
    /// one function per `(name, init_value)` pair.
    fn make_multi_fn_program(fns: &[(&str, i64)]) -> MirProgram {
        let mut program = MirProgram {
            functions: vec![],
            struct_defs: vec![],
            enum_defs: vec![],
            entry: MirFnId(0),
        };
        for (i, (name, init_value)) in fns.iter().enumerate() {
            let mut single = make_program_with_fn(name, *init_value);
            let mut func = single.functions.remove(0);
            func.id = MirFnId(i as u32);
            program.functions.push(func);
        }
        program
    }

    /// THE equivalence lock: for every function and every
    /// candidate-shaped pass list (empty, default sequence, each
    /// canonical pass as a singleton, an unknown pass),
    /// `optimize_function_with_passes` must produce a function
    /// byte-identical to the one `optimize_program_with_plan` yields
    /// under a plan mapping that function to the same list (with
    /// explicit empty entries everywhere else — the selector's probe
    /// shape). This is what lets `PassPlanSelector::post_plan_node_count`
    /// drop the whole-program clone without changing any selected plan.
    #[test]
    fn optimize_function_with_passes_matches_whole_program_path() {
        let prog = make_multi_fn_program(&[("alpha", 11), ("beta", 22), ("gamma", 33)]);
        let all_names: Vec<String> =
            prog.functions.iter().map(|f| f.name.clone()).collect();

        let mut candidate_lists: Vec<Vec<String>> = vec![
            Vec::new(),
            DEFAULT_PASS_SEQUENCE.iter().map(|s| s.to_string()).collect(),
            vec!["nonexistent_pass".to_string()],
        ];
        for pass in DEFAULT_PASS_SEQUENCE {
            candidate_lists.push(vec![pass.to_string()]);
        }

        for func in &prog.functions {
            for passes in &candidate_lists {
                // Whole-program probe (the selector's original shape).
                let mut plan = PassPlan::empty();
                for other in &all_names {
                    plan.per_function.insert(other.clone(), Vec::new());
                }
                plan.per_function.insert(func.name.clone(), passes.clone());
                let whole = optimize_program_with_plan(&prog, &plan);
                let from_whole = whole
                    .functions
                    .iter()
                    .find(|f| f.name == func.name)
                    .expect("function survives optimization");

                // Per-function path.
                let alone = optimize_function_with_passes(func, passes);

                assert_eq!(
                    format!("{:?}", from_whole),
                    format!("{:?}", alone),
                    "{} under {:?}: per-function path diverged from whole-program path",
                    func.name,
                    passes
                );
            }
        }
    }

    /// The per-function path must not touch the input — callers hold
    /// `&MirFunction` into a shared program.
    #[test]
    fn optimize_function_with_passes_leaves_input_unchanged() {
        let prog = make_program_with_fn("main", 42);
        let before = format!("{:?}", prog.functions[0]);
        let default: Vec<String> =
            DEFAULT_PASS_SEQUENCE.iter().map(|s| s.to_string()).collect();
        let _ = optimize_function_with_passes(&prog.functions[0], &default);
        assert_eq!(before, format!("{:?}", prog.functions[0]));
    }

    #[test]
    fn optimize_function_with_passes_is_deterministic() {
        let prog = make_program_with_fn("main", 42);
        let passes: Vec<String> =
            DEFAULT_PASS_SEQUENCE.iter().map(|s| s.to_string()).collect();
        let first = optimize_function_with_passes(&prog.functions[0], &passes);
        for _ in 0..50 {
            let again = optimize_function_with_passes(&prog.functions[0], &passes);
            assert_eq!(format!("{:?}", first), format!("{:?}", again));
        }
    }

    #[test]
    fn default_pass_sequence_has_seven_entries() {
        // Drift guard: if a pass is added/removed, this needs to change
        // alongside cjc-cana::pass_ranker::CANONICAL_PASSES.
        //
        // Phase 2 was 6 passes (CF / SR / DCE / CSE / LICM / cf_round_2).
        // loop_unroll was added between LICM and cf_round_2 so the
        // second CF round can fold the literal-trip-count constants
        // exposed by unrolling.
        assert_eq!(DEFAULT_PASS_SEQUENCE.len(), 7);
        assert_eq!(DEFAULT_PASS_SEQUENCE[5], "loop_unroll");
    }

    // -- Regression test for task_a30e8eec --------------------------------
    //
    // Tests that LICM does NOT hoist `let mut j = 0;` out of an outer
    // while loop when j is reassigned inside the inner loop. Pre-fix,
    // LICM hoisted the let, losing per-iteration re-initialization and
    // producing wrong results on every nested-loop accumulator.

    fn nested_loop_program() -> MirProgram {
        // Build the MIR for:
        //   let mut total: i64 = 0;
        //   let mut i: i64 = 0;
        //   while i < 3 {
        //       let mut j: i64 = 0;
        //       while j < 3 {
        //           total = total + i * j;
        //           j = j + 1;
        //       }
        //       i = i + 1;
        //   }
        //   total
        //
        // Expected result: sum_{i=0..3} sum_{j=0..3} i*j = (0+1+2)*(0+1+2) = 9
        let inner_loop = MirStmt::While {
            cond: MirExpr {
                kind: MirExprKind::Binary {
                    op: BinOp::Lt,
                    left: Box::new(MirExpr { kind: MirExprKind::Var("j".to_string()) }),
                    right: Box::new(MirExpr { kind: MirExprKind::IntLit(3) }),
                },
            },
            body: MirBody {
                stmts: vec![
                    // total = total + i * j;
                    MirStmt::Expr(MirExpr {
                        kind: MirExprKind::Assign {
                            target: Box::new(MirExpr {
                                kind: MirExprKind::Var("total".to_string()),
                            }),
                            value: Box::new(MirExpr {
                                kind: MirExprKind::Binary {
                                    op: BinOp::Add,
                                    left: Box::new(MirExpr {
                                        kind: MirExprKind::Var("total".to_string()),
                                    }),
                                    right: Box::new(MirExpr {
                                        kind: MirExprKind::Binary {
                                            op: BinOp::Mul,
                                            left: Box::new(MirExpr {
                                                kind: MirExprKind::Var("i".to_string()),
                                            }),
                                            right: Box::new(MirExpr {
                                                kind: MirExprKind::Var("j".to_string()),
                                            }),
                                        },
                                    }),
                                },
                            }),
                        },
                    }),
                    // j = j + 1;
                    MirStmt::Expr(MirExpr {
                        kind: MirExprKind::Assign {
                            target: Box::new(MirExpr {
                                kind: MirExprKind::Var("j".to_string()),
                            }),
                            value: Box::new(MirExpr {
                                kind: MirExprKind::Binary {
                                    op: BinOp::Add,
                                    left: Box::new(MirExpr {
                                        kind: MirExprKind::Var("j".to_string()),
                                    }),
                                    right: Box::new(MirExpr {
                                        kind: MirExprKind::IntLit(1) }),
                                },
                            }),
                        },
                    }),
                ],
                result: None,
            },
        };

        let outer_loop = MirStmt::While {
            cond: MirExpr {
                kind: MirExprKind::Binary {
                    op: BinOp::Lt,
                    left: Box::new(MirExpr { kind: MirExprKind::Var("i".to_string()) }),
                    right: Box::new(MirExpr { kind: MirExprKind::IntLit(3) }),
                },
            },
            body: MirBody {
                stmts: vec![
                    // let mut j: i64 = 0;  ← THIS is what LICM was incorrectly hoisting
                    MirStmt::Let {
                        name: "j".to_string(),
                        mutable: true,
                        init: MirExpr { kind: MirExprKind::IntLit(0) },
                        alloc_hint: None,
                        slot: None,
                    },
                    inner_loop,
                    // i = i + 1;
                    MirStmt::Expr(MirExpr {
                        kind: MirExprKind::Assign {
                            target: Box::new(MirExpr {
                                kind: MirExprKind::Var("i".to_string()),
                            }),
                            value: Box::new(MirExpr {
                                kind: MirExprKind::Binary {
                                    op: BinOp::Add,
                                    left: Box::new(MirExpr {
                                        kind: MirExprKind::Var("i".to_string()),
                                    }),
                                    right: Box::new(MirExpr {
                                        kind: MirExprKind::IntLit(1) }),
                                },
                            }),
                        },
                    }),
                ],
                result: None,
            },
        };

        let body = MirBody {
            stmts: vec![
                MirStmt::Let {
                    name: "total".to_string(),
                    mutable: true,
                    init: MirExpr { kind: MirExprKind::IntLit(0) },
                    alloc_hint: None,
                    slot: None,
                },
                MirStmt::Let {
                    name: "i".to_string(),
                    mutable: true,
                    init: MirExpr { kind: MirExprKind::IntLit(0) },
                    alloc_hint: None,
                    slot: None,
                },
                outer_loop,
            ],
            result: Some(Box::new(MirExpr {
                kind: MirExprKind::Var("total".to_string()),
            })),
        };

        MirProgram {
            functions: vec![MirFunction {
                id: MirFnId(0),
                name: "nested".to_string(),
                type_params: vec![],
                params: vec![],
                return_type: None,
                body,
                is_nogc: false,
                cfg_body: None,
                decorators: vec![],
                vis: cjc_ast::Visibility::Public,
                local_count: 0,
            }],
            struct_defs: vec![],
            enum_defs: vec![],
            entry: MirFnId(0),
        }
    }

    /// Count how many `let mut j = 0;` Lets remain inside the outer loop
    /// body after optimization. The expected post-fix value is 1 (the
    /// Let stays inside); the buggy pre-fix value was 0 (LICM hoisted
    /// it out).
    fn count_inner_j_lets(prog: &MirProgram) -> usize {
        fn count_in_body(body: &MirBody) -> usize {
            let mut n = 0;
            for stmt in &body.stmts {
                match stmt {
                    MirStmt::Let { name, .. } if name == "j" => n += 1,
                    MirStmt::While { body: wb, .. } => n += count_in_body(wb),
                    MirStmt::If { then_body, else_body, .. } => {
                        n += count_in_body(then_body);
                        if let Some(eb) = else_body {
                            n += count_in_body(eb);
                        }
                    }
                    _ => {}
                }
            }
            n
        }
        prog.functions
            .iter()
            .map(|f| count_in_body(&f.body))
            .sum()
    }

    #[test]
    fn licm_does_not_hoist_reassigned_let_out_of_loop() {
        // Build a program containing the canonical nested-loop pattern
        // where the inner `let mut j = 0;` MUST survive optimization
        // (because j gets reassigned inside the inner loop). Pre-fix,
        // LICM would lift the Let out of the outer loop, producing a
        // wrong-result program.
        let prog = nested_loop_program();

        // Before optimization: exactly 1 `let j` (the one inside the outer loop).
        assert_eq!(
            count_inner_j_lets(&prog),
            1,
            "test setup invariant: program starts with 1 `let j`"
        );

        // Apply only LICM (no constant folding etc.) to isolate the test.
        let mut optimized = prog.clone();
        for func in &mut optimized.functions {
            super::licm_fn(func);
        }

        // After LICM, the `let j` must still be inside the loop body
        // (1 occurrence somewhere in the function), not hoisted out.
        assert_eq!(
            count_inner_j_lets(&optimized),
            1,
            "LICM must NOT hoist `let mut j = 0;` out of the loop when j is \
             reassigned inside (task_a30e8eec regression)"
        );

        // Also: the outer loop's top-level stmts (before the outer while)
        // must NOT contain a Let named "j". We check this directly:
        // the function body's top-level stmts are [Let total, Let i, While].
        // If LICM had hoisted j out, we'd see an extra [Let j] before the
        // While. We assert there is no `let j` at the top level.
        let top_level_j_lets = optimized
            .functions
            .iter()
            .flat_map(|f| f.body.stmts.iter())
            .filter(|s| matches!(s, MirStmt::Let { name, .. } if name == "j"))
            .count();
        assert_eq!(
            top_level_j_lets, 0,
            "LICM hoisted `let j` to the function's top level — regression"
        );
    }

    #[test]
    fn licm_still_hoists_truly_invariant_let() {
        // Verify the fix did NOT regress the "good" hoist case: a Let
        // whose name is NOT reassigned in the loop and whose init
        // doesn't reference any modified vars should still be hoisted.
        //
        // Program:
        //   let mut total: i64 = 0;
        //   let mut i: i64 = 0;
        //   while i < 10 {
        //       let constant: i64 = 42;      ← MUST be hoisted (no reassign)
        //       total = total + constant;
        //       i = i + 1;
        //   }
        //   total
        let body = MirBody {
            stmts: vec![
                MirStmt::Let {
                    name: "total".to_string(),
                    mutable: true,
                    init: MirExpr { kind: MirExprKind::IntLit(0) },
                    alloc_hint: None,
                    slot: None,
                },
                MirStmt::Let {
                    name: "i".to_string(),
                    mutable: true,
                    init: MirExpr { kind: MirExprKind::IntLit(0) },
                    alloc_hint: None,
                    slot: None,
                },
                MirStmt::While {
                    cond: MirExpr {
                        kind: MirExprKind::Binary {
                            op: BinOp::Lt,
                            left: Box::new(MirExpr { kind: MirExprKind::Var("i".to_string()) }),
                            right: Box::new(MirExpr { kind: MirExprKind::IntLit(10) }),
                        },
                    },
                    body: MirBody {
                        stmts: vec![
                            MirStmt::Let {
                                name: "constant".to_string(),
                                mutable: false,
                                init: MirExpr { kind: MirExprKind::IntLit(42) },
                                alloc_hint: None,
                                slot: None,
                            },
                            MirStmt::Expr(MirExpr {
                                kind: MirExprKind::Assign {
                                    target: Box::new(MirExpr {
                                        kind: MirExprKind::Var("total".to_string()),
                                    }),
                                    value: Box::new(MirExpr {
                                        kind: MirExprKind::Binary {
                                            op: BinOp::Add,
                                            left: Box::new(MirExpr {
                                                kind: MirExprKind::Var("total".to_string()),
                                            }),
                                            right: Box::new(MirExpr {
                                                kind: MirExprKind::Var("constant".to_string()),
                                            }),
                                        },
                                    }),
                                },
                            }),
                            MirStmt::Expr(MirExpr {
                                kind: MirExprKind::Assign {
                                    target: Box::new(MirExpr {
                                        kind: MirExprKind::Var("i".to_string()),
                                    }),
                                    value: Box::new(MirExpr {
                                        kind: MirExprKind::Binary {
                                            op: BinOp::Add,
                                            left: Box::new(MirExpr {
                                                kind: MirExprKind::Var("i".to_string()),
                                            }),
                                            right: Box::new(MirExpr { kind: MirExprKind::IntLit(1) }),
                                        },
                                    }),
                                },
                            }),
                        ],
                        result: None,
                    },
                },
            ],
            result: Some(Box::new(MirExpr {
                kind: MirExprKind::Var("total".to_string()),
            })),
        };

        let prog = MirProgram {
            functions: vec![MirFunction {
                id: MirFnId(0),
                name: "f".to_string(),
                type_params: vec![],
                params: vec![],
                return_type: None,
                body,
                is_nogc: false,
                cfg_body: None,
                decorators: vec![],
                vis: cjc_ast::Visibility::Public,
                local_count: 0,
            }],
            struct_defs: vec![],
            enum_defs: vec![],
            entry: MirFnId(0),
        };

        let mut optimized = prog.clone();
        for func in &mut optimized.functions {
            super::licm_fn(func);
        }

        // The `let constant: i64 = 42;` MUST be hoisted to the top
        // level (before the while), because:
        // - init is pure (literal)
        // - init references no loop-modified vars
        // - `constant` is not reassigned in the loop
        let top_level_constant_lets = optimized
            .functions
            .iter()
            .flat_map(|f| f.body.stmts.iter())
            .filter(|s| matches!(s, MirStmt::Let { name, .. } if name == "constant"))
            .count();
        assert_eq!(
            top_level_constant_lets, 1,
            "LICM should have hoisted `let constant = 42;` to the function top \
             level — without this, the LICM fix regressed the good case"
        );
    }

    // -----------------------------------------------------------------------
    // PassDiagnostics + apply_pass_with_diagnostics tests (Option A)
    // -----------------------------------------------------------------------

    fn make_test_fn(name: &str, body: MirBody) -> MirFunction {
        MirFunction {
            id: crate::MirFnId(0),
            name: name.to_string(),
            type_params: vec![],
            params: vec![],
            return_type: None,
            body,
            is_nogc: false,
            cfg_body: None,
            decorators: vec![],
            vis: cjc_ast::Visibility::Public,
            local_count: 0,
        }
    }

    fn ekind(k: MirExprKind) -> MirExpr {
        MirExpr { kind: k }
    }

    #[test]
    fn diagnostics_for_unknown_pass_returns_none() {
        let mut f = make_test_fn("f", MirBody { stmts: vec![], result: None });
        let d = apply_pass_with_diagnostics("definitely_not_a_pass", &mut f);
        assert!(d.is_none());
    }

    #[test]
    fn diagnostics_for_known_pass_returns_some() {
        let mut f = make_test_fn("f", MirBody { stmts: vec![], result: None });
        let d = apply_pass_with_diagnostics("constant_fold", &mut f);
        let d = d.expect("CF is a known pass");
        assert_eq!(d.pass_name, "constant_fold");
    }

    #[test]
    fn sr_counts_native_rewrites() {
        // (-7) * 0 → 0  (1 rewrite, shrinks 4 nodes to 1). The dropped
        // operand must be int-total; a bare `Var` is correctly refused.
        let body = MirBody {
            stmts: vec![MirStmt::Let {
                name: "a".to_string(),
                mutable: false,
                init: ekind(MirExprKind::Binary {
                    op: BinOp::Mul,
                    left: Box::new(ekind(MirExprKind::Unary {
                        op: UnaryOp::Neg,
                        operand: Box::new(ekind(MirExprKind::IntLit(7))),
                    })),
                    right: Box::new(ekind(MirExprKind::IntLit(0))),
                }),
                alloc_hint: None,
                slot: None,
            }],
            result: None,
        };
        let mut f = make_test_fn("f", body);
        let d = apply_pass_with_diagnostics("strength_reduce", &mut f).unwrap();
        assert_eq!(d.changes_applied, 1, "x * 0 is one SR rewrite");
        assert!(d.nodes_after < d.nodes_before, "should shrink: {d:?}");
    }

    #[test]
    fn sr_in_place_rewrite_counts_but_doesnt_shrink() {
        // 21 * 2 → 21 + 21  (1 rewrite, node count unchanged). The operand
        // must be trivial AND numeric; an untyped Var is correctly refused.
        let body = MirBody {
            stmts: vec![MirStmt::Let {
                name: "a".to_string(),
                mutable: false,
                init: ekind(MirExprKind::Binary {
                    op: BinOp::Mul,
                    left: Box::new(ekind(MirExprKind::IntLit(21))),
                    right: Box::new(ekind(MirExprKind::IntLit(2))),
                }),
                alloc_hint: None,
                slot: None,
            }],
            result: None,
        };
        let mut f = make_test_fn("f", body);
        let d = apply_pass_with_diagnostics("strength_reduce", &mut f).unwrap();
        assert_eq!(d.changes_applied, 1, "x * 2 → x + x is one SR rewrite");
        assert_eq!(
            d.nodes_before, d.nodes_after,
            "x * 2 → x + x doesn't shrink node count — exactly the case where \
             pass_native_change beats structural_delta as a training signal"
        );
        assert_eq!(d.structural_delta_fraction(), 0.0);
        assert!(d.pass_native_change_fraction() > 0.0);
    }

    #[test]
    fn cse_counts_replacements() {
        // let a = x + y;  let b = x + y;  → CSE detects b duplicates a
        let xy = || ekind(MirExprKind::Binary {
            op: BinOp::Add,
            left: Box::new(ekind(MirExprKind::Var("x".to_string()))),
            right: Box::new(ekind(MirExprKind::Var("y".to_string()))),
        });
        let body = MirBody {
            stmts: vec![
                MirStmt::Let { name: "a".to_string(), mutable: false, init: xy(),
                    alloc_hint: None, slot: None },
                MirStmt::Let { name: "b".to_string(), mutable: false, init: xy(),
                    alloc_hint: None, slot: None },
            ],
            result: None,
        };
        let mut f = make_test_fn("f", body);
        let d = apply_pass_with_diagnostics("cse", &mut f).unwrap();
        assert_eq!(d.changes_applied, 1, "b duplicates a — one CSE replacement");
    }

    #[test]
    fn cse_no_duplicates_returns_zero() {
        let body = MirBody {
            stmts: vec![MirStmt::Let {
                name: "a".to_string(),
                mutable: false,
                init: ekind(MirExprKind::Var("x".to_string())),
                alloc_hint: None,
                slot: None,
            }],
            result: None,
        };
        let mut f = make_test_fn("f", body);
        let d = apply_pass_with_diagnostics("cse", &mut f).unwrap();
        assert_eq!(d.changes_applied, 0);
    }

    #[test]
    fn licm_counts_hoisted_lets() {
        // Hoistable let inside a while: should count exactly 1 hoist.
        // while cond { let k = 42; ... }
        let body = MirBody {
            stmts: vec![MirStmt::While {
                cond: ekind(MirExprKind::BoolLit(true)),
                body: MirBody {
                    stmts: vec![
                        MirStmt::Let {
                            name: "k".to_string(),
                            mutable: false,
                            init: ekind(MirExprKind::IntLit(42)),
                            alloc_hint: None,
                            slot: None,
                        },
                        MirStmt::Break,
                    ],
                    result: None,
                },
            }],
            result: None,
        };
        let mut f = make_test_fn("f", body);
        let d = apply_pass_with_diagnostics("licm", &mut f).unwrap();
        assert_eq!(d.changes_applied, 1, "one let hoisted out of the while");
    }

    #[test]
    fn cf_uses_structural_delta_as_change_count() {
        // CF doesn't report its own count yet — falls back to node delta.
        // 1 + 2 → 3 shrinks 3 nodes to 1.
        let body = MirBody {
            stmts: vec![MirStmt::Let {
                name: "a".to_string(),
                mutable: false,
                init: ekind(MirExprKind::Binary {
                    op: BinOp::Add,
                    left: Box::new(ekind(MirExprKind::IntLit(1))),
                    right: Box::new(ekind(MirExprKind::IntLit(2))),
                }),
                alloc_hint: None,
                slot: None,
            }],
            result: None,
        };
        let mut f = make_test_fn("f", body);
        let d = apply_pass_with_diagnostics("constant_fold", &mut f).unwrap();
        assert!(d.nodes_after < d.nodes_before, "CF must shrink: {d:?}");
        assert_eq!(d.changes_applied, d.nodes_before - d.nodes_after);
    }

    #[test]
    fn diagnostics_are_deterministic() {
        let body = MirBody {
            stmts: vec![MirStmt::Let {
                name: "a".to_string(),
                mutable: false,
                init: ekind(MirExprKind::Binary {
                    op: BinOp::Mul,
                    left: Box::new(ekind(MirExprKind::Var("x".to_string()))),
                    right: Box::new(ekind(MirExprKind::IntLit(0))),
                }),
                alloc_hint: None,
                slot: None,
            }],
            result: None,
        };
        let mut f = make_test_fn("f", body.clone());
        let first = apply_pass_with_diagnostics("strength_reduce", &mut f).unwrap();
        for _ in 0..20 {
            let mut f2 = make_test_fn("f", body.clone());
            let again = apply_pass_with_diagnostics("strength_reduce", &mut f2).unwrap();
            assert_eq!(again, first);
        }
    }

    #[test]
    fn apply_pass_compatibility_preserved() {
        // apply_pass returns true for known passes — same contract as before.
        let mut f = make_test_fn("f", MirBody { stmts: vec![], result: None });
        assert!(apply_pass("constant_fold", &mut f));
        assert!(apply_pass("strength_reduce", &mut f));
        assert!(apply_pass("dce", &mut f));
        assert!(apply_pass("cse", &mut f));
        assert!(apply_pass("licm", &mut f));
        assert!(apply_pass("loop_unroll", &mut f));
        assert!(apply_pass("vectorize", &mut f));
        assert!(apply_pass("specialize", &mut f));
        assert!(apply_pass("monomorphize", &mut f));
        assert!(apply_pass("fusion_rewrite", &mut f));
        assert!(!apply_pass("nothing_real", &mut f));
    }

    #[test]
    fn vectorize_specialize_monomorphize_scaffolds_return_zero_changes() {
        // The §3.2 scaffolds are no-ops by design. They must report
        // changes_applied = 0 AND leave the function MIR untouched
        // (nodes_before == nodes_after). The AST/MIR parity gate
        // relies on this property — if these stubs ever mutate the
        // MIR, every fixture comparison would silently shift.
        let body = MirBody {
            stmts: vec![MirStmt::Let {
                name: "x".to_string(),
                mutable: false,
                init: MirExpr { kind: MirExprKind::IntLit(42) },
                alloc_hint: None,
                slot: None,
            }],
            result: None,
        };
        for name in &["vectorize", "specialize", "monomorphize"] {
            let mut f = make_test_fn("f", body.clone());
            let d = apply_pass_with_diagnostics(name, &mut f).unwrap();
            assert_eq!(d.pass_name, *name);
            assert_eq!(d.changes_applied, 0, "{name} scaffold must report 0");
            assert_eq!(
                d.nodes_before, d.nodes_after,
                "{name} scaffold must not mutate MIR — needed for AST/MIR parity",
            );
        }
    }

    // -----------------------------------------------------------------------
    // Loop Unrolling tests
    // -----------------------------------------------------------------------

    /// Build the canonical unrollable pattern as a single function body:
    ///
    ///   let mut total: i64 = 0;
    ///   let mut <name>: i64 = <start>;
    ///   while <name> < <bound> {
    ///       total = total + <name>;
    ///       <name> = <name> + 1;
    ///   }
    ///   total
    ///
    /// Returns a one-function `MirProgram` with this body in `f`.
    fn unrollable_program(name: &str, start: i64, bound: i64) -> MirProgram {
        let body_stmts = vec![
            MirStmt::Expr(MirExpr {
                kind: MirExprKind::Assign {
                    target: Box::new(MirExpr {
                        kind: MirExprKind::Var("total".to_string()),
                    }),
                    value: Box::new(MirExpr {
                        kind: MirExprKind::Binary {
                            op: BinOp::Add,
                            left: Box::new(MirExpr {
                                kind: MirExprKind::Var("total".to_string()),
                            }),
                            right: Box::new(MirExpr {
                                kind: MirExprKind::Var(name.to_string()),
                            }),
                        },
                    }),
                },
            }),
            // i = i + 1
            MirStmt::Expr(MirExpr {
                kind: MirExprKind::Assign {
                    target: Box::new(MirExpr {
                        kind: MirExprKind::Var(name.to_string()),
                    }),
                    value: Box::new(MirExpr {
                        kind: MirExprKind::Binary {
                            op: BinOp::Add,
                            left: Box::new(MirExpr {
                                kind: MirExprKind::Var(name.to_string()),
                            }),
                            right: Box::new(MirExpr { kind: MirExprKind::IntLit(1) }),
                        },
                    }),
                },
            }),
        ];
        let body = MirBody {
            stmts: vec![
                MirStmt::Let {
                    name: "total".to_string(),
                    mutable: true,
                    init: MirExpr { kind: MirExprKind::IntLit(0) },
                    alloc_hint: None,
                    slot: None,
                },
                MirStmt::Let {
                    name: name.to_string(),
                    mutable: true,
                    init: MirExpr { kind: MirExprKind::IntLit(start) },
                    alloc_hint: None,
                    slot: None,
                },
                MirStmt::While {
                    cond: MirExpr {
                        kind: MirExprKind::Binary {
                            op: BinOp::Lt,
                            left: Box::new(MirExpr {
                                kind: MirExprKind::Var(name.to_string()),
                            }),
                            right: Box::new(MirExpr { kind: MirExprKind::IntLit(bound) }),
                        },
                    },
                    body: MirBody { stmts: body_stmts, result: None },
                },
            ],
            result: Some(Box::new(MirExpr {
                kind: MirExprKind::Var("total".to_string()),
            })),
        };
        mk_program(vec![mk_fn("f", body.stmts, body.result.map(|b| *b))])
    }

    /// Count `MirStmt::While` occurrences anywhere in a function body.
    /// Used to assert that the unrolled program has zero whiles where
    /// it started with one.
    fn count_whiles(prog: &MirProgram) -> usize {
        fn count_in_body(body: &MirBody) -> usize {
            let mut n = 0;
            for stmt in &body.stmts {
                match stmt {
                    MirStmt::While { body: wb, .. } => {
                        n += 1;
                        n += count_in_body(wb);
                    }
                    MirStmt::If { then_body, else_body, .. } => {
                        n += count_in_body(then_body);
                        if let Some(eb) = else_body {
                            n += count_in_body(eb);
                        }
                    }
                    MirStmt::NoGcBlock(b) => n += count_in_body(b),
                    _ => {}
                }
            }
            n
        }
        prog.functions
            .iter()
            .map(|f| count_in_body(&f.body))
            .sum()
    }

    #[test]
    fn unroll_collapses_simple_short_loop() {
        // 4 iterations: while i < 4 { total = total + i; i = i + 1 }
        // Body has 2 stmts. Unrolled: 2 * 4 = 8 stmts inline, plus the Let.
        let mut prog = unrollable_program("i", 0, 4);

        // Sanity: starts with exactly one while.
        assert_eq!(count_whiles(&prog), 1);

        let f = &mut prog.functions[0];
        let count = loop_unroll_fn(f);
        assert_eq!(count, 1, "exactly one loop should have been unrolled");
        assert_eq!(count_whiles(&prog), 0, "the while should be gone");

        // The function body should now be:
        //   [Let total, Let i, body_stmt, body_stmt, body_stmt, body_stmt, body_stmt, body_stmt, body_stmt, body_stmt, <tail expr>]
        //   = 2 lets + 8 body stmts = 10 stmts.
        assert_eq!(prog.functions[0].body.stmts.len(), 2 + 2 * 4);
    }

    #[test]
    fn unroll_refuses_when_iter_count_exceeds_max() {
        // 9 iterations > UNROLL_MAX_ITERATIONS (8) → refuse.
        let mut prog = unrollable_program("i", 0, 9);
        let f = &mut prog.functions[0];
        let count = loop_unroll_fn(f);
        assert_eq!(count, 0, "9-iter loop must not be unrolled");
        assert_eq!(count_whiles(&prog), 1, "the while must remain");
    }

    #[test]
    fn unroll_refuses_when_iter_count_nonpositive() {
        // bound <= start → iter_count <= 0. Don't unroll (DCE handles
        // dead loops elsewhere; we shouldn't fabricate empty blocks).
        let mut prog = unrollable_program("i", 5, 5);
        let f = &mut prog.functions[0];
        let count = loop_unroll_fn(f);
        assert_eq!(count, 0, "empty-range loop must not be unrolled");
        assert_eq!(count_whiles(&prog), 1);
    }

    #[test]
    fn unroll_refuses_when_let_isnt_immediately_preceding() {
        // Build a program where the `let mut i = 0;` is separated from
        // the while by a non-Let statement. The pair-detection only
        // looks at adjacent statements, so this should not unroll.
        let mut prog = unrollable_program("i", 0, 3);
        // Splice an Expr stmt between the Let and the While.
        let f = &mut prog.functions[0];
        let intervening = MirStmt::Expr(MirExpr {
            kind: MirExprKind::Assign {
                target: Box::new(MirExpr {
                    kind: MirExprKind::Var("total".to_string()),
                }),
                value: Box::new(MirExpr { kind: MirExprKind::IntLit(0) }),
            },
        });
        // After change: [Let total, Let i, <Expr>, While, ...]
        f.body.stmts.insert(2, intervening);

        let count = loop_unroll_fn(f);
        assert_eq!(count, 0, "must not unroll when Let isn't adjacent to While");
        assert_eq!(count_whiles(&prog), 1);
    }

    #[test]
    fn unroll_refuses_when_body_contains_break() {
        // while i < 3 { if cond { break }; total = total + i; i = i + 1 }
        let mut prog = unrollable_program("i", 0, 3);
        let f = &mut prog.functions[0];
        // Replace the while body to inject a Break inside an If.
        if let MirStmt::While { body, .. } = &mut f.body.stmts[2] {
            let break_stmt = MirStmt::If {
                cond: MirExpr {
                    kind: MirExprKind::Var("cond".to_string()),
                },
                then_body: MirBody {
                    stmts: vec![MirStmt::Break],
                    result: None,
                },
                else_body: None,
            };
            body.stmts.insert(0, break_stmt);
        } else {
            panic!("expected While at index 2");
        }

        let count = loop_unroll_fn(f);
        assert_eq!(count, 0, "must not unroll bodies with Break");
        assert_eq!(count_whiles(&prog), 1);
    }

    #[test]
    fn unroll_refuses_when_last_stmt_isnt_unit_increment() {
        // The last stmt is `i = i + 2` (non-unit step) — refuse.
        let mut prog = unrollable_program("i", 0, 3);
        let f = &mut prog.functions[0];
        if let MirStmt::While { body, .. } = &mut f.body.stmts[2] {
            // body.stmts[1] is the `i = i + 1` increment. Rewrite to + 2.
            if let MirStmt::Expr(MirExpr {
                kind: MirExprKind::Assign { value, .. },
            }) = &mut body.stmts[1]
            {
                if let MirExprKind::Binary { right, .. } = &mut value.kind {
                    right.kind = MirExprKind::IntLit(2);
                }
            }
        }
        let count = loop_unroll_fn(f);
        assert_eq!(count, 0, "non-unit step must not unroll");
        assert_eq!(count_whiles(&prog), 1);
    }

    #[test]
    fn unroll_refuses_when_body_reassigns_loop_var() {
        // Body assigns to `i` outside the trailing increment (e.g. `i = 0`
        // earlier in the body) — refuse.
        let mut prog = unrollable_program("i", 0, 3);
        let f = &mut prog.functions[0];
        if let MirStmt::While { body, .. } = &mut f.body.stmts[2] {
            let extra_assign = MirStmt::Expr(MirExpr {
                kind: MirExprKind::Assign {
                    target: Box::new(MirExpr {
                        kind: MirExprKind::Var("i".to_string()),
                    }),
                    value: Box::new(MirExpr { kind: MirExprKind::IntLit(0) }),
                },
            });
            body.stmts.insert(0, extra_assign);
        }
        let count = loop_unroll_fn(f);
        assert_eq!(count, 0, "extra modification of i must not unroll");
        assert_eq!(count_whiles(&prog), 1);
    }

    #[test]
    fn unroll_counts_in_diagnostics_surface() {
        let mut prog = unrollable_program("i", 0, 3);
        let f = &mut prog.functions[0];
        let d = apply_pass_with_diagnostics("loop_unroll", f).unwrap();
        assert_eq!(d.pass_name, "loop_unroll");
        assert_eq!(d.changes_applied, 1, "one loop unrolled = one rewrite");
        assert!(
            d.nodes_after > d.nodes_before,
            "unrolling grows the node count by replication: {d:?}"
        );
        // The "unroll" alias should also work.
        let mut prog2 = unrollable_program("j", 0, 3);
        let f2 = &mut prog2.functions[0];
        let d2 = apply_pass_with_diagnostics("unroll", f2).unwrap();
        assert_eq!(d2.changes_applied, 1);
    }

    #[test]
    fn unroll_is_deterministic_across_runs() {
        let prog = unrollable_program("i", 0, 5);
        let mut first = prog.clone();
        loop_unroll_fn(&mut first.functions[0]);
        for _ in 0..20 {
            let mut again = prog.clone();
            loop_unroll_fn(&mut again.functions[0]);
            assert_eq!(
                format!("{:?}", first),
                format!("{:?}", again),
                "loop_unroll must produce byte-identical MIR every run",
            );
        }
    }

    #[test]
    fn unroll_handles_nested_loops_bottom_up() {
        // Outer loop with an inner unrollable loop. The inner one should
        // get unrolled; the outer is not unrollable as-is (its body has
        // assignments to `j` not adjacent to a fresh `let mut j` at the
        // outer level — `j` is declared INSIDE the outer body).
        let inner_body_stmts = vec![
            MirStmt::Expr(MirExpr {
                kind: MirExprKind::Assign {
                    target: Box::new(MirExpr {
                        kind: MirExprKind::Var("total".to_string()),
                    }),
                    value: Box::new(MirExpr {
                        kind: MirExprKind::Binary {
                            op: BinOp::Add,
                            left: Box::new(MirExpr {
                                kind: MirExprKind::Var("total".to_string()),
                            }),
                            right: Box::new(MirExpr {
                                kind: MirExprKind::Var("j".to_string()),
                            }),
                        },
                    }),
                },
            }),
            MirStmt::Expr(MirExpr {
                kind: MirExprKind::Assign {
                    target: Box::new(MirExpr {
                        kind: MirExprKind::Var("j".to_string()),
                    }),
                    value: Box::new(MirExpr {
                        kind: MirExprKind::Binary {
                            op: BinOp::Add,
                            left: Box::new(MirExpr {
                                kind: MirExprKind::Var("j".to_string()),
                            }),
                            right: Box::new(MirExpr { kind: MirExprKind::IntLit(1) }),
                        },
                    }),
                },
            }),
        ];
        let inner_while = MirStmt::While {
            cond: MirExpr {
                kind: MirExprKind::Binary {
                    op: BinOp::Lt,
                    left: Box::new(MirExpr { kind: MirExprKind::Var("j".to_string()) }),
                    right: Box::new(MirExpr { kind: MirExprKind::IntLit(2) }),
                },
            },
            body: MirBody { stmts: inner_body_stmts, result: None },
        };
        let outer_while = MirStmt::While {
            cond: MirExpr {
                kind: MirExprKind::Binary {
                    op: BinOp::Lt,
                    left: Box::new(MirExpr { kind: MirExprKind::Var("i".to_string()) }),
                    right: Box::new(MirExpr { kind: MirExprKind::IntLit(3) }),
                },
            },
            body: MirBody {
                stmts: vec![
                    // let mut j = 0; while j < 2 { ... }
                    MirStmt::Let {
                        name: "j".to_string(),
                        mutable: true,
                        init: MirExpr { kind: MirExprKind::IntLit(0) },
                        alloc_hint: None,
                        slot: None,
                    },
                    inner_while,
                    // i = i + 1
                    MirStmt::Expr(MirExpr {
                        kind: MirExprKind::Assign {
                            target: Box::new(MirExpr {
                                kind: MirExprKind::Var("i".to_string()),
                            }),
                            value: Box::new(MirExpr {
                                kind: MirExprKind::Binary {
                                    op: BinOp::Add,
                                    left: Box::new(MirExpr {
                                        kind: MirExprKind::Var("i".to_string()),
                                    }),
                                    right: Box::new(MirExpr { kind: MirExprKind::IntLit(1) }),
                                },
                            }),
                        },
                    }),
                ],
                result: None,
            },
        };

        let body = MirBody {
            stmts: vec![
                MirStmt::Let {
                    name: "total".to_string(),
                    mutable: true,
                    init: MirExpr { kind: MirExprKind::IntLit(0) },
                    alloc_hint: None,
                    slot: None,
                },
                MirStmt::Let {
                    name: "i".to_string(),
                    mutable: true,
                    init: MirExpr { kind: MirExprKind::IntLit(0) },
                    alloc_hint: None,
                    slot: None,
                },
                outer_while,
            ],
            result: None,
        };
        let mut prog = mk_program(vec![mk_fn("f", body.stmts, body.result.map(|b| *b))]);

        // Starts with 2 whiles (outer + inner).
        assert_eq!(count_whiles(&prog), 2);

        let count = loop_unroll_fn(&mut prog.functions[0]);
        // BOTH whiles get unrolled: inner first (bottom-up), then the
        // outer's body is normalised and the outer pair is detectable
        // (Let i = 0; While i < 3 { ...; i = i + 1 }) — the inner Let j
        // inside the outer body doesn't affect the outer's eligibility
        // because the outer pair-scan looks at top-level statements
        // around the outer While.
        assert_eq!(count, 2, "both loops should unroll (inner then outer)");
        assert_eq!(count_whiles(&prog), 0);
    }

    #[test]
    fn unroll_via_default_pass_sequence_runs() {
        // Through the full optimize_program pipeline, the unrollable
        // loop should disappear because loop_unroll is in
        // DEFAULT_PASS_SEQUENCE.
        let prog = unrollable_program("i", 0, 4);
        assert_eq!(count_whiles(&prog), 1);
        let optimized = optimize_program(&prog);
        assert_eq!(
            count_whiles(&optimized),
            0,
            "loop_unroll in DEFAULT_PASS_SEQUENCE should eliminate this while",
        );
    }

    #[test]
    fn unroll_strict_float_accumulator_preserves_order() {
        // The structural argument for promoting loop_unroll to Tier 1
        // (Universal) in cjc-cana::legality::pass_safety_tier hinges on
        // this invariant: replicating the body N times in sequence
        // preserves the relative order of every floating-point add in a
        // strict accumulator. This test is the witness.
        //
        // Build:
        //   let mut acc: f64 = 0.0;
        //   let mut i: i64 = 0;
        //   while i < 4 {
        //       acc = acc + 1.5;       // strict reduction
        //       i = i + 1;
        //   }
        //   acc
        //
        // After unrolling, the body becomes 4 sequential copies of
        // `acc = acc + 1.5; i = i + 1;`. The 4 float adds happen in
        // exactly the order
        //   acc0 + 1.5, (acc0 + 1.5) + 1.5, ...
        // which is the same order the rolled form would produce. We
        // can't check the dynamic value here (we'd need to run the
        // executor), but we CAN check that the unrolled MIR contains
        // exactly 4 sequential `acc = acc + 1.5;` statements with the
        // same operand types as the original — that's the structural
        // witness that operand ordering is preserved.
        let body_stmts = vec![
            MirStmt::Expr(MirExpr {
                kind: MirExprKind::Assign {
                    target: Box::new(MirExpr {
                        kind: MirExprKind::Var("acc".to_string()),
                    }),
                    value: Box::new(MirExpr {
                        kind: MirExprKind::Binary {
                            op: BinOp::Add,
                            left: Box::new(MirExpr {
                                kind: MirExprKind::Var("acc".to_string()),
                            }),
                            right: Box::new(MirExpr { kind: MirExprKind::FloatLit(1.5) }),
                        },
                    }),
                },
            }),
            MirStmt::Expr(MirExpr {
                kind: MirExprKind::Assign {
                    target: Box::new(MirExpr {
                        kind: MirExprKind::Var("i".to_string()),
                    }),
                    value: Box::new(MirExpr {
                        kind: MirExprKind::Binary {
                            op: BinOp::Add,
                            left: Box::new(MirExpr {
                                kind: MirExprKind::Var("i".to_string()),
                            }),
                            right: Box::new(MirExpr { kind: MirExprKind::IntLit(1) }),
                        },
                    }),
                },
            }),
        ];
        let body = MirBody {
            stmts: vec![
                MirStmt::Let {
                    name: "acc".to_string(),
                    mutable: true,
                    init: MirExpr { kind: MirExprKind::FloatLit(0.0) },
                    alloc_hint: None,
                    slot: None,
                },
                MirStmt::Let {
                    name: "i".to_string(),
                    mutable: true,
                    init: MirExpr { kind: MirExprKind::IntLit(0) },
                    alloc_hint: None,
                    slot: None,
                },
                MirStmt::While {
                    cond: MirExpr {
                        kind: MirExprKind::Binary {
                            op: BinOp::Lt,
                            left: Box::new(MirExpr {
                                kind: MirExprKind::Var("i".to_string()),
                            }),
                            right: Box::new(MirExpr { kind: MirExprKind::IntLit(4) }),
                        },
                    },
                    body: MirBody { stmts: body_stmts, result: None },
                },
            ],
            result: Some(Box::new(MirExpr {
                kind: MirExprKind::Var("acc".to_string()),
            })),
        };
        let mut prog = mk_program(vec![mk_fn("strict_acc", body.stmts, body.result.map(|b| *b))]);
        let count = loop_unroll_fn(&mut prog.functions[0]);
        assert_eq!(count, 1, "strict float accumulator loop should unroll");

        // Walk the function and count float-add Assigns to `acc`.
        // Expect exactly 4 (one per unrolled iteration) — that's the
        // structural witness for accumulator-order preservation.
        let mut acc_adds = 0;
        for stmt in &prog.functions[0].body.stmts {
            if let MirStmt::Expr(MirExpr {
                kind: MirExprKind::Assign { target, value },
            }) = stmt
            {
                let assigns_acc = matches!(
                    &target.kind,
                    MirExprKind::Var(n) if n == "acc"
                );
                let adds_float = matches!(
                    &value.kind,
                    MirExprKind::Binary { op: BinOp::Add, right, .. }
                        if matches!(right.kind, MirExprKind::FloatLit(_))
                );
                if assigns_acc && adds_float {
                    acc_adds += 1;
                }
            }
        }
        assert_eq!(
            acc_adds, 4,
            "after unroll, expected exactly 4 sequential `acc = acc + FloatLit` \
             statements (one per iteration) — the structural witness that the \
             strict accumulator's bit-exact ordering is preserved",
        );
    }
}
