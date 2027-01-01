//! SSA-aware optimizer passes for CFG-form MIR.
//!
//! These passes operate on `MirCfg` and use SSA analysis (dominator tree,
//! phi nodes, variable versioning) for more precise optimization than the
//! tree-form optimizer.
//!
//! ## Passes (in order)
//!
//! 1. **Constant Folding** — Fold constant expressions in CFG basic blocks.
//! 2. **SCCP** (Sparse Conditional Constant Propagation) — Propagate constants
//!    through SSA variables and across control flow, prune unreachable branches.
//! 3. **Dead Code Elimination** — Remove unused variable definitions using SSA
//!    use counts.
//! 4. **Strength Reduction** — Algebraic simplifications (multiply by 0/1,
//!    add 0, double negation, etc.).
//! 5. **CFG Cleanup** — Remove empty/unreachable blocks, simplify trivial gotos.
//!
//! ## Design constraints
//!
//! - Bit-identical results: no float reassociation, no reorder of evaluation.
//! - Side-effecting operations (calls, index, field access) are never removed.
//! - All passes are deterministic.

use std::collections::BTreeMap;

use crate::kinds::{Kind, Slots};
use crate::cfg::{CfgStmt, MirCfg, Terminator};
use crate::ssa::SsaForm;
use crate::{MirExpr, MirExprKind};
use cjc_ast::{BinOp, UnaryOp};

// ===========================================================================
// Public API
// ===========================================================================

/// Run all SSA-aware optimization passes on a CFG.
///
/// `params` are the function parameter names (needed for SSA construction).
/// Returns a new, optimized CFG.
pub fn optimize_cfg(cfg: &MirCfg, params: &[String]) -> MirCfg {
    let mut opt = cfg.clone();

    // Pass 1: Constant folding (expression-level, no SSA needed)
    constant_fold_cfg(&mut opt);

    // Pass 2: SCCP (uses SSA for cross-block constant propagation)
    sccp_pass(&mut opt, params);

    // Pass 3: Strength reduction
    strength_reduce_cfg(&mut opt);

    // Pass 4: Dead code elimination (SSA-based)
    ssa_dce(&mut opt, params);

    // Pass 5: CFG cleanup
    cfg_cleanup(&mut opt);

    // Pass 6: Second round of constant folding (may expose new opportunities)
    constant_fold_cfg(&mut opt);

    opt
}

// ===========================================================================
// Pass 1: Constant Folding (expression-level)
// ===========================================================================

/// Fold constant sub-expressions in every basic block.
pub fn constant_fold_cfg(cfg: &mut MirCfg) {
    for block in &mut cfg.basic_blocks {
        for stmt in &mut block.statements {
            match stmt {
                CfgStmt::Let { init, .. } => constant_fold_expr(init),
                CfgStmt::Expr(expr) => constant_fold_expr(expr),
            }
        }
        // Fold terminators.
        match &mut block.terminator {
            Terminator::Branch { cond, .. } => constant_fold_expr(cond),
            Terminator::Return(Some(expr)) => constant_fold_expr(expr),
            _ => {}
        }
    }
}

fn constant_fold_expr(expr: &mut MirExpr) {
    // Recurse into sub-expressions first.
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
        MirExprKind::Assign { value, .. } => {
            constant_fold_expr(value);
        }
        _ => {}
    }

    // Try to fold this expression.
    if let Some(folded) = try_fold(expr) {
        *expr = folded;
    }
}

/// Try to fold a constant expression. Returns Some(folded) if foldable.
fn try_fold(expr: &MirExpr) -> Option<MirExpr> {
    match &expr.kind {
        MirExprKind::Binary { op, left, right } => fold_binary(*op, left, right),
        MirExprKind::Unary { op, operand } => fold_unary(*op, operand),
        _ => None,
    }
}

fn fold_binary(op: BinOp, left: &MirExpr, right: &MirExpr) -> Option<MirExpr> {
    match (&left.kind, &right.kind) {
        (MirExprKind::IntLit(a), MirExprKind::IntLit(b)) => {
            let result = match op {
                // `None` where the executors give an error.
                BinOp::Add => a.checked_add(*b).map(MirExprKind::IntLit),
                BinOp::Sub => a.checked_sub(*b).map(MirExprKind::IntLit),
                BinOp::Mul => a.checked_mul(*b).map(MirExprKind::IntLit),
                BinOp::Div => a.checked_div(*b).map(MirExprKind::IntLit),
                BinOp::Mod if *b != 0 => Some(MirExprKind::IntLit(a.wrapping_rem(*b))),
                BinOp::Eq => Some(MirExprKind::BoolLit(a == b)),
                BinOp::Ne => Some(MirExprKind::BoolLit(a != b)),
                BinOp::Lt => Some(MirExprKind::BoolLit(a < b)),
                BinOp::Le => Some(MirExprKind::BoolLit(a <= b)),
                BinOp::Gt => Some(MirExprKind::BoolLit(a > b)),
                BinOp::Ge => Some(MirExprKind::BoolLit(a >= b)),
                _ => None,
            };
            result.map(|kind| MirExpr { kind })
        }
        (MirExprKind::FloatLit(a), MirExprKind::FloatLit(b)) => {
            let result = match op {
                BinOp::Add => Some(MirExprKind::FloatLit(a + b)),
                BinOp::Sub => Some(MirExprKind::FloatLit(a - b)),
                BinOp::Mul => Some(MirExprKind::FloatLit(a * b)),
                BinOp::Div if *b != 0.0 => Some(MirExprKind::FloatLit(a / b)),
                BinOp::Eq => Some(MirExprKind::BoolLit(a == b)),
                BinOp::Ne => Some(MirExprKind::BoolLit(a != b)),
                BinOp::Lt => Some(MirExprKind::BoolLit(a < b)),
                BinOp::Le => Some(MirExprKind::BoolLit(a <= b)),
                BinOp::Gt => Some(MirExprKind::BoolLit(a > b)),
                BinOp::Ge => Some(MirExprKind::BoolLit(a >= b)),
                _ => None,
            };
            result.map(|kind| MirExpr { kind })
        }
        (MirExprKind::BoolLit(a), MirExprKind::BoolLit(b)) => {
            let result = match op {
                BinOp::And => Some(MirExprKind::BoolLit(*a && *b)),
                BinOp::Or => Some(MirExprKind::BoolLit(*a || *b)),
                BinOp::Eq => Some(MirExprKind::BoolLit(a == b)),
                BinOp::Ne => Some(MirExprKind::BoolLit(a != b)),
                _ => None,
            };
            result.map(|kind| MirExpr { kind })
        }
        (MirExprKind::StringLit(a), MirExprKind::StringLit(b)) => {
            if op == BinOp::Add {
                Some(MirExpr {
                    kind: MirExprKind::StringLit(format!("{}{}", a, b)),
                })
            } else {
                None
            }
        }
        _ => None,
    }
}

fn fold_unary(op: UnaryOp, operand: &MirExpr) -> Option<MirExpr> {
    match (&operand.kind, op) {
        (MirExprKind::IntLit(v), UnaryOp::Neg) => {
            Some(MirExpr { kind: MirExprKind::IntLit(v.checked_neg()?) })
        }
        (MirExprKind::FloatLit(v), UnaryOp::Neg) => {
            Some(MirExpr { kind: MirExprKind::FloatLit(-v) })
        }
        (MirExprKind::BoolLit(v), UnaryOp::Not) => {
            Some(MirExpr { kind: MirExprKind::BoolLit(!v) })
        }
        _ => None,
    }
}

// ===========================================================================
// Pass 2: SCCP (Sparse Conditional Constant Propagation)
// ===========================================================================

/// Lattice value for Sparse Conditional Constant Propagation (SCCP).
///
/// The lattice is ordered Top > Constant(v) > Bottom, where:
/// - `Top` means the value has not been determined yet (optimistic).
/// - `Constant(v)` means the value is known to be exactly `v`.
/// - `Bottom` means the value is not a compile-time constant.
#[derive(Debug, Clone, PartialEq)]
enum Lattice {
    /// Not yet determined (optimistic: may still be constant).
    Top,
    /// Known constant value.
    Constant(ConstVal),
    /// Definitely not a constant (multiple reaching values or unknown).
    Bottom,
}

/// Constant values tracked by SCCP.
///
/// Only primitive types are tracked; compound values (arrays, structs, etc.)
/// are conservatively treated as non-constant.
#[derive(Debug, Clone, PartialEq)]
enum ConstVal {
    /// A 64-bit signed integer constant.
    Int(i64),
    /// A 64-bit floating-point constant.
    Float(f64),
    /// A boolean constant.
    Bool(bool),
    /// A string constant.
    Str(String),
}

impl Lattice {
    /// Compute the lattice meet (greatest lower bound) of two values.
    ///
    /// - Top meets X = X  (optimistic, adopt the other)
    /// - Bottom meets X = Bottom  (non-constant dominates)
    /// - Constant(a) meets Constant(b) = Constant(a) if a == b, else Bottom
    fn meet(&self, other: &Lattice) -> Lattice {
        match (self, other) {
            (Lattice::Top, x) | (x, Lattice::Top) => x.clone(),
            (Lattice::Bottom, _) | (_, Lattice::Bottom) => Lattice::Bottom,
            (Lattice::Constant(a), Lattice::Constant(b)) => {
                if a == b {
                    Lattice::Constant(a.clone())
                } else {
                    Lattice::Bottom
                }
            }
        }
    }

    /// Return true if this lattice value is a known constant.
    fn is_constant(&self) -> bool {
        matches!(self, Lattice::Constant(_))
    }
}

/// Run SCCP on the CFG. Replaces constant variables with their values
/// and simplifies branches with constant conditions.
fn sccp_pass(cfg: &mut MirCfg, params: &[String]) {
    let n = cfg.basic_blocks.len();
    if n == 0 {
        return;
    }

    let ssa = SsaForm::construct(cfg, params);

    // Initialize lattice for all variables.
    let mut lattice: BTreeMap<String, Lattice> = BTreeMap::new();

    // Parameters are non-constant.
    for p in params {
        lattice.insert(p.to_string(), Lattice::Bottom);
    }

    // Process each block in RPO (already ordered by block ID for structured CFGs).
    let mut reachable = vec![false; n];
    reachable[cfg.entry.0 as usize] = true;

    // Iterative analysis.
    let mut changed = true;
    while changed {
        changed = false;
        for b in 0..n {
            if !reachable[b] {
                continue;
            }
            let block = &cfg.basic_blocks[b];

            // Process phi nodes.
            for phi in &ssa.phis[b] {
                let mut result = Lattice::Top;
                for (pred, src_var) in &phi.sources {
                    if !reachable[pred.0 as usize] {
                        continue; // Ignore unreachable predecessors.
                    }
                    let src_val = lattice
                        .get(&src_var.name)
                        .cloned()
                        .unwrap_or(Lattice::Top);
                    result = result.meet(&src_val);
                }
                let key = phi.target.name.clone();
                let old = lattice.get(&key).cloned().unwrap_or(Lattice::Top);
                let new = old.meet(&result);
                if new != old {
                    lattice.insert(key, new);
                    changed = true;
                }
            }

            // Process statements.
            for stmt in &block.statements {
                match stmt {
                    CfgStmt::Let { name, init, .. } => {
                        let val = eval_lattice(init, &lattice);
                        let old = lattice.get(name).cloned().unwrap_or(Lattice::Top);
                        let new = old.meet(&val);
                        if new != old {
                            lattice.insert(name.clone(), new);
                            changed = true;
                        }
                    }
                    CfgStmt::Expr(expr) => {
                        if let MirExprKind::Assign { target, value } = &expr.kind {
                            if let MirExprKind::Var(name) = &target.kind {
                                let val = eval_lattice(value, &lattice);
                                let old = lattice
                                    .get(name)
                                    .cloned()
                                    .unwrap_or(Lattice::Top);
                                let new = old.meet(&val);
                                if new != old {
                                    lattice.insert(name.clone(), new);
                                    changed = true;
                                }
                            }
                        }
                    }
                }
            }

            // Process terminator to determine successor reachability.
            match &block.terminator {
                Terminator::Goto(target) => {
                    if !reachable[target.0 as usize] {
                        reachable[target.0 as usize] = true;
                        changed = true;
                    }
                }
                Terminator::Branch {
                    cond,
                    then_block,
                    else_block,
                } => {
                    let cond_val = eval_lattice(cond, &lattice);
                    match &cond_val {
                        Lattice::Constant(ConstVal::Bool(true)) => {
                            if !reachable[then_block.0 as usize] {
                                reachable[then_block.0 as usize] = true;
                                changed = true;
                            }
                        }
                        Lattice::Constant(ConstVal::Bool(false)) => {
                            if !reachable[else_block.0 as usize] {
                                reachable[else_block.0 as usize] = true;
                                changed = true;
                            }
                        }
                        _ => {
                            // Both branches reachable.
                            let t = then_block.0 as usize;
                            let e = else_block.0 as usize;
                            if !reachable[t] {
                                reachable[t] = true;
                                changed = true;
                            }
                            if !reachable[e] {
                                reachable[e] = true;
                                changed = true;
                            }
                        }
                    }
                }
                Terminator::Return(_) | Terminator::Unreachable => {}
            }
        }
    }

    // === Apply SCCP results ===

    // Replace known-constant variables with their values.
    for block in &mut cfg.basic_blocks {
        for stmt in &mut block.statements {
            match stmt {
                CfgStmt::Let { init, .. } => replace_constants(init, &lattice),
                CfgStmt::Expr(expr) => replace_constants(expr, &lattice),
            }
        }
        match &mut block.terminator {
            Terminator::Branch { cond, .. } => replace_constants(cond, &lattice),
            Terminator::Return(Some(expr)) => replace_constants(expr, &lattice),
            _ => {}
        }
    }

    // Simplify branches with constant conditions.
    for b in 0..n {
        let terminator = &cfg.basic_blocks[b].terminator;
        if let Terminator::Branch {
            cond,
            then_block,
            else_block,
        } = terminator
        {
            match &cond.kind {
                MirExprKind::BoolLit(true) => {
                    let target = *then_block;
                    cfg.basic_blocks[b].terminator = Terminator::Goto(target);
                }
                MirExprKind::BoolLit(false) => {
                    let target = *else_block;
                    cfg.basic_blocks[b].terminator = Terminator::Goto(target);
                }
                _ => {}
            }
        }
    }

    // Re-fold after constant substitution.
    constant_fold_cfg(cfg);
}

/// Evaluate an expression in the lattice domain.
fn eval_lattice(expr: &MirExpr, lattice: &BTreeMap<String, Lattice>) -> Lattice {
    match &expr.kind {
        MirExprKind::IntLit(v) => Lattice::Constant(ConstVal::Int(*v)),
        MirExprKind::FloatLit(v) => Lattice::Constant(ConstVal::Float(*v)),
        MirExprKind::BoolLit(v) => Lattice::Constant(ConstVal::Bool(*v)),
        MirExprKind::StringLit(s) => Lattice::Constant(ConstVal::Str(s.clone())),
        MirExprKind::Var(name) => {
            lattice.get(name).cloned().unwrap_or(Lattice::Bottom)
        }
        MirExprKind::Binary { op, left, right } => {
            let l = eval_lattice(left, lattice);
            let r = eval_lattice(right, lattice);
            match (&l, &r) {
                (Lattice::Constant(lv), Lattice::Constant(rv)) => {
                    eval_binary_const(*op, lv, rv)
                }
                (Lattice::Bottom, _) | (_, Lattice::Bottom) => Lattice::Bottom,
                _ => Lattice::Top,
            }
        }
        MirExprKind::Unary { op, operand } => {
            let v = eval_lattice(operand, lattice);
            match &v {
                Lattice::Constant(cv) => eval_unary_const(*op, cv),
                Lattice::Bottom => Lattice::Bottom,
                _ => Lattice::Top,
            }
        }
        // Calls, field accesses, etc. are non-constant.
        _ => Lattice::Bottom,
    }
}

fn eval_binary_const(op: BinOp, left: &ConstVal, right: &ConstVal) -> Lattice {
    match (left, right) {
        (ConstVal::Int(a), ConstVal::Int(b)) => {
            let r = match op {
                // `None` where the executors give an error.
                BinOp::Add => a.checked_add(*b).map(ConstVal::Int),
                BinOp::Sub => a.checked_sub(*b).map(ConstVal::Int),
                BinOp::Mul => a.checked_mul(*b).map(ConstVal::Int),
                BinOp::Div => a.checked_div(*b).map(ConstVal::Int),
                BinOp::Mod if *b != 0 => Some(ConstVal::Int(a.wrapping_rem(*b))),
                BinOp::Eq => Some(ConstVal::Bool(a == b)),
                BinOp::Ne => Some(ConstVal::Bool(a != b)),
                BinOp::Lt => Some(ConstVal::Bool(a < b)),
                BinOp::Le => Some(ConstVal::Bool(a <= b)),
                BinOp::Gt => Some(ConstVal::Bool(a > b)),
                BinOp::Ge => Some(ConstVal::Bool(a >= b)),
                _ => None,
            };
            r.map(Lattice::Constant).unwrap_or(Lattice::Bottom)
        }
        (ConstVal::Float(a), ConstVal::Float(b)) => {
            let r = match op {
                BinOp::Add => Some(ConstVal::Float(a + b)),
                BinOp::Sub => Some(ConstVal::Float(a - b)),
                BinOp::Mul => Some(ConstVal::Float(a * b)),
                BinOp::Div if *b != 0.0 => Some(ConstVal::Float(a / b)),
                BinOp::Lt => Some(ConstVal::Bool(a < b)),
                BinOp::Le => Some(ConstVal::Bool(a <= b)),
                BinOp::Gt => Some(ConstVal::Bool(a > b)),
                BinOp::Ge => Some(ConstVal::Bool(a >= b)),
                _ => None,
            };
            r.map(Lattice::Constant).unwrap_or(Lattice::Bottom)
        }
        (ConstVal::Bool(a), ConstVal::Bool(b)) => {
            let r = match op {
                BinOp::And => Some(ConstVal::Bool(*a && *b)),
                BinOp::Or => Some(ConstVal::Bool(*a || *b)),
                BinOp::Eq => Some(ConstVal::Bool(a == b)),
                BinOp::Ne => Some(ConstVal::Bool(a != b)),
                _ => None,
            };
            r.map(Lattice::Constant).unwrap_or(Lattice::Bottom)
        }
        _ => Lattice::Bottom,
    }
}

fn eval_unary_const(op: UnaryOp, val: &ConstVal) -> Lattice {
    match (val, op) {
        (ConstVal::Int(v), UnaryOp::Neg) => {
            v.checked_neg().map_or(Lattice::Bottom, |v| Lattice::Constant(ConstVal::Int(v)))
        }
        (ConstVal::Float(v), UnaryOp::Neg) => Lattice::Constant(ConstVal::Float(-v)),
        (ConstVal::Bool(v), UnaryOp::Not) => Lattice::Constant(ConstVal::Bool(!v)),
        _ => Lattice::Bottom,
    }
}

/// Replace Var references with constant values where known.
fn replace_constants(expr: &mut MirExpr, lattice: &BTreeMap<String, Lattice>) {
    match &mut expr.kind {
        MirExprKind::Var(name) => {
            if let Some(Lattice::Constant(cv)) = lattice.get(name.as_str()) {
                *expr = const_val_to_expr(cv);
            }
        }
        MirExprKind::Binary { left, right, .. } => {
            replace_constants(left, lattice);
            replace_constants(right, lattice);
        }
        MirExprKind::Unary { operand, .. } | MirExprKind::DeclaredFloat { operand, .. } => {
            replace_constants(operand, lattice);
        }
        MirExprKind::Call { callee, args } => {
            replace_constants(callee, lattice);
            for arg in args {
                replace_constants(arg, lattice);
            }
        }
        MirExprKind::Assign { value, .. } => {
            replace_constants(value, lattice);
        }
        _ => {}
    }
}

fn const_val_to_expr(cv: &ConstVal) -> MirExpr {
    let kind = match cv {
        ConstVal::Int(v) => MirExprKind::IntLit(*v),
        ConstVal::Float(v) => MirExprKind::FloatLit(*v),
        ConstVal::Bool(v) => MirExprKind::BoolLit(*v),
        ConstVal::Str(s) => MirExprKind::StringLit(s.clone()),
    };
    MirExpr { kind }
}

// ===========================================================================
// Pass 3: Strength Reduction
// ===========================================================================

/// Apply algebraic simplifications to all expressions in the CFG.
fn strength_reduce_cfg(cfg: &mut MirCfg) {
    for block in &mut cfg.basic_blocks {
        for stmt in &mut block.statements {
            match stmt {
                CfgStmt::Let { init, .. } => strength_reduce_expr(init),
                CfgStmt::Expr(expr) => strength_reduce_expr(expr),
            }
        }
        match &mut block.terminator {
            Terminator::Branch { cond, .. } => strength_reduce_expr(cond),
            Terminator::Return(Some(expr)) => strength_reduce_expr(expr),
            _ => {}
        }
    }
}

fn strength_reduce_expr(expr: &mut MirExpr) {
    // Recurse first.
    match &mut expr.kind {
        MirExprKind::Binary { left, right, .. } => {
            strength_reduce_expr(left);
            strength_reduce_expr(right);
        }
        MirExprKind::Unary { operand, .. } | MirExprKind::DeclaredFloat { operand, .. } => {
            strength_reduce_expr(operand);
        }
        MirExprKind::Call { callee, args } => {
            strength_reduce_expr(callee);
            for arg in args {
                strength_reduce_expr(arg);
            }
        }
        MirExprKind::Assign { value, .. } => {
            strength_reduce_expr(value);
        }
        _ => {}
    }

    // Apply reductions.
    if let Some(reduced) = try_strength_reduce(expr) {
        *expr = reduced;
    }
}

fn is_zero(kind: &MirExprKind) -> bool {
    matches!(kind, MirExprKind::IntLit(0))
        || matches!(kind, MirExprKind::FloatLit(v) if *v == 0.0)
}

fn is_one(kind: &MirExprKind) -> bool {
    matches!(kind, MirExprKind::IntLit(1))
        || matches!(kind, MirExprKind::FloatLit(v) if *v == 1.0)
}

/// SSA renames variables, so the kinds of slots do not apply here.
fn static_kind(e: &MirExpr) -> Kind {
    crate::kinds::of_expr(e, &Slots::UNKNOWN)
}

/// True if `x op lit` evaluates to exactly `x` — same type AND same bits —
/// for every value `x` can have per [`crate::optimize::static_kind`]. MIR is
/// untyped, so an `Unknown` `x` (e.g. a variable holding a String) never
/// qualifies: `"a" * 1` is a runtime error the rewrite would erase.
///
/// - `x + 0`: Int only — for Float, `-0.0 + 0` is `+0.0`.
/// - `x - 0`: Int or Float with an Int `0`; with a Float literal only `+0.0`
///   (`-0.0 - (-0.0)` is `+0.0`) and only for Float `x` (Int `x - 0.0` is a
///   Float).
/// - `x * 1`, `x / 1`: Int or Float with an Int `1`; a Float `1.0` would
///   turn an Int `x` into a Float.
fn is_exact_identity(op: BinOp, x: &MirExpr, lit: &MirExprKind) -> bool {
    let k = static_kind(x);
    match (op, lit) {
        (BinOp::Add, MirExprKind::IntLit(0)) => k == Kind::Int,
        (BinOp::Sub, MirExprKind::IntLit(0)) => k.is_numeric(),
        (BinOp::Sub, MirExprKind::FloatLit(v)) if *v == 0.0 && v.is_sign_positive() => {
            k == Kind::Float
        }
        (BinOp::Mul | BinOp::Div, MirExprKind::IntLit(1)) => k.is_numeric(),
        (BinOp::Mul | BinOp::Div, MirExprKind::FloatLit(v)) if *v == 1.0 => k == Kind::Float,
        _ => false,
    }
}

fn is_bool(expr: &MirExpr) -> bool {
    static_kind(expr) == Kind::Bool
}

fn try_strength_reduce(expr: &MirExpr) -> Option<MirExpr> {
    match &expr.kind {
        MirExprKind::Binary { op, left, right } => {
            match op {
                // x + 0 => x, 0 + x => x (see `is_exact_identity`)
                BinOp::Add => {
                    if is_zero(&right.kind) && is_exact_identity(BinOp::Add, left, &right.kind) {
                        return Some((**left).clone());
                    }
                    if is_zero(&left.kind) && is_exact_identity(BinOp::Add, right, &left.kind) {
                        return Some((**right).clone());
                    }
                    None
                }
                // x - 0 => x
                BinOp::Sub => {
                    if is_zero(&right.kind) && is_exact_identity(BinOp::Sub, left, &right.kind) {
                        return Some((**left).clone());
                    }
                    None
                }
                // x * 0 => 0, x * 1 => x, 0 * x => 0, 1 * x => x.
                // Dropping `x` is only sound when it cannot fail and is
                // certainly an Int (see `optimize::is_int_total`).
                BinOp::Mul => {
                    if matches!(right.kind, MirExprKind::IntLit(0))
                        && crate::optimize::is_int_total(left, &Slots::UNKNOWN)
                    {
                        return Some(MirExpr { kind: MirExprKind::IntLit(0) });
                    }
                    if matches!(left.kind, MirExprKind::IntLit(0))
                        && crate::optimize::is_int_total(right, &Slots::UNKNOWN)
                    {
                        return Some(MirExpr { kind: MirExprKind::IntLit(0) });
                    }
                    if is_one(&right.kind) && is_exact_identity(BinOp::Mul, left, &right.kind) {
                        return Some((**left).clone());
                    }
                    if is_one(&left.kind) && is_exact_identity(BinOp::Mul, right, &left.kind) {
                        return Some((**right).clone());
                    }
                    None
                }
                // x / 1 => x
                BinOp::Div => {
                    if is_one(&right.kind) && is_exact_identity(BinOp::Div, left, &right.kind) {
                        return Some((**left).clone());
                    }
                    None
                }
                // `&&` / `||` short-circuit, so `false && x => false` and
                // `true || x => true` are always sound (`x` is never
                // evaluated). Rules that return `x` itself need `x` to be a
                // Bool: at runtime a non-Bool right operand is an error
                // ("`&&` requires Bool operands"), which `x` alone would erase.
                BinOp::And => {
                    if matches!(left.kind, MirExprKind::BoolLit(true)) && is_bool(right) {
                        return Some((**right).clone());
                    }
                    if matches!(right.kind, MirExprKind::BoolLit(true)) && is_bool(left) {
                        return Some((**left).clone());
                    }
                    if matches!(left.kind, MirExprKind::BoolLit(false)) {
                        return Some(MirExpr { kind: MirExprKind::BoolLit(false) });
                    }
                    None
                }
                BinOp::Or => {
                    if matches!(left.kind, MirExprKind::BoolLit(false)) && is_bool(right) {
                        return Some((**right).clone());
                    }
                    if matches!(right.kind, MirExprKind::BoolLit(false)) && is_bool(left) {
                        return Some((**left).clone());
                    }
                    if matches!(left.kind, MirExprKind::BoolLit(true)) {
                        return Some(MirExpr { kind: MirExprKind::BoolLit(true) });
                    }
                    None
                }
                _ => None,
            }
        }
        // Double negation: --x => x, only for Float: `-` is an error for the smallest Int, and
        // on other types.
        MirExprKind::Unary { op: UnaryOp::Neg, operand } => {
            if let MirExprKind::Unary { op: UnaryOp::Neg, operand: inner } = &operand.kind {
                if static_kind(inner) == Kind::Float {
                    return Some((**inner).clone());
                }
            }
            None
        }
        // Double not: !!x => x, only for Bool (`!` on non-Bool is an error).
        MirExprKind::Unary { op: UnaryOp::Not, operand } => {
            if let MirExprKind::Unary { op: UnaryOp::Not, operand: inner } = &operand.kind {
                if is_bool(inner) {
                    return Some((**inner).clone());
                }
            }
            None
        }
        _ => None,
    }
}

// ===========================================================================
// Pass 4: SSA-based Dead Code Elimination
// ===========================================================================

/// Remove dead variable definitions using SSA use-count analysis.
///
/// A definition is dead if the variable it defines is never used anywhere
/// in the CFG (no reads, no phi sources referencing it) and the definition
/// has no side effects.
fn ssa_dce(cfg: &mut MirCfg, params: &[String]) {
    // Count uses of each variable name across the CFG.
    let mut use_counts: BTreeMap<String, usize> = BTreeMap::new();

    for block in &cfg.basic_blocks {
        for stmt in &block.statements {
            count_uses_in_stmt(stmt, &mut use_counts);
        }
        count_uses_in_terminator(&block.terminator, &mut use_counts);
    }

    // Remove dead definitions (Let with unused name and pure initializer).
    for block in &mut cfg.basic_blocks {
        block.statements.retain(|stmt| {
            match stmt {
                CfgStmt::Let { name, init, .. } => {
                    let count = use_counts.get(name).copied().unwrap_or(0);
                    if count == 0 && !has_side_effects(init) {
                        return false; // Dead — remove.
                    }
                    true
                }
                CfgStmt::Expr(expr) => {
                    // Remove dead assignments to unused variables.
                    if let MirExprKind::Assign { target, value } = &expr.kind {
                        if let MirExprKind::Var(name) = &target.kind {
                            let count = use_counts.get(name).copied().unwrap_or(0);
                            if count == 0 && !has_side_effects(value) {
                                return false; // Dead — remove.
                            }
                        }
                    }
                    true
                }
            }
        });
    }
}

/// Count variable uses in a statement (excluding the def itself).
fn count_uses_in_stmt(stmt: &CfgStmt, counts: &mut BTreeMap<String, usize>) {
    match stmt {
        CfgStmt::Let { init, .. } => {
            count_uses_in_expr(init, counts);
        }
        CfgStmt::Expr(expr) => {
            // For assignments, count uses in the value side + target side (if complex).
            if let MirExprKind::Assign { target, value } = &expr.kind {
                // The target variable is a "use" only for the purpose of
                // knowing someone assigns to it — but what matters for DCE
                // is whether anyone *reads* it.
                count_uses_in_expr(value, counts);
                // For compound targets like field access, count inner uses.
                if !matches!(target.kind, MirExprKind::Var(_)) {
                    count_uses_in_expr(target, counts);
                }
            } else {
                count_uses_in_expr(expr, counts);
            }
        }
    }
}

fn count_uses_in_expr(expr: &MirExpr, counts: &mut BTreeMap<String, usize>) {
    match &expr.kind {
        MirExprKind::Var(name) => {
            *counts.entry(name.clone()).or_insert(0) += 1;
        }
        MirExprKind::Binary { left, right, .. } => {
            count_uses_in_expr(left, counts);
            count_uses_in_expr(right, counts);
        }
        MirExprKind::Unary { operand, .. } | MirExprKind::DeclaredFloat { operand, .. } => {
            count_uses_in_expr(operand, counts);
        }
        MirExprKind::Call { callee, args } => {
            count_uses_in_expr(callee, counts);
            for arg in args {
                count_uses_in_expr(arg, counts);
            }
        }
        MirExprKind::Assign { target, value } => {
            count_uses_in_expr(target, counts);
            count_uses_in_expr(value, counts);
        }
        MirExprKind::Field { object, .. } => {
            count_uses_in_expr(object, counts);
        }
        MirExprKind::Index { object, index } => {
            count_uses_in_expr(object, counts);
            count_uses_in_expr(index, counts);
        }
        MirExprKind::StructLit { fields, .. } => {
            for (_, expr) in fields {
                count_uses_in_expr(expr, counts);
            }
        }
        MirExprKind::ArrayLit(elems) | MirExprKind::TupleLit(elems) => {
            for e in elems {
                count_uses_in_expr(e, counts);
            }
        }
        MirExprKind::MakeClosure { captures, .. } => {
            for c in captures {
                count_uses_in_expr(c, counts);
            }
        }
        _ => {}
    }
}

fn count_uses_in_terminator(term: &Terminator, counts: &mut BTreeMap<String, usize>) {
    match term {
        Terminator::Branch { cond, .. } => count_uses_in_expr(cond, counts),
        Terminator::Return(Some(expr)) => count_uses_in_expr(expr, counts),
        _ => {}
    }
}

/// Check if an expression has side effects (calls, assignments, indexing) or may fail.
fn has_side_effects(expr: &MirExpr) -> bool {
    match &expr.kind {
        MirExprKind::Call { .. } => true,
        MirExprKind::Assign { .. } => true,
        MirExprKind::Index { .. } => true,   // May panic
        MirExprKind::Field { .. } => true,   // May panic on missing field
        MirExprKind::Binary { left, right, .. } => {
            has_side_effects(left)
                || has_side_effects(right)
                || crate::optimize::int_arith_may_fail(expr, &Slots::UNKNOWN)
        }
        MirExprKind::Unary { operand, .. } => {
            has_side_effects(operand) || crate::optimize::int_arith_may_fail(expr, &Slots::UNKNOWN)
        }
        MirExprKind::DeclaredFloat { .. } => true, // It can fail.
        _ => false,
    }
}

// ===========================================================================
// Pass 5: CFG Cleanup
// ===========================================================================

/// Simplify the CFG structure.
///
/// - Redirects blocks that Goto a block which itself only does Goto (chain
///   folding).
/// - Simplifies branches with constant conditions.
pub fn cfg_cleanup(cfg: &mut MirCfg) {
    let n = cfg.basic_blocks.len();

    // Chain-fold: if block B terminates with Goto(C) and C has no statements
    // and terminates with Goto(D), redirect B to Goto(D).
    let mut changed = true;
    let mut iterations = 0;
    while changed && iterations < 100 {
        changed = false;
        iterations += 1;

        for b in 0..n {
            let term = cfg.basic_blocks[b].terminator.clone();
            match &term {
                Terminator::Goto(target) => {
                    let t = target.0 as usize;
                    if t != b
                        && cfg.basic_blocks[t].statements.is_empty()
                    {
                        if let Terminator::Goto(next) = cfg.basic_blocks[t].terminator {
                            if next.0 as usize != t {
                                cfg.basic_blocks[b].terminator = Terminator::Goto(next);
                                changed = true;
                            }
                        }
                    }
                }
                _ => {}
            }
        }
    }
}

// ===========================================================================
// Stats / diagnostics
// ===========================================================================

/// Statistics about optimizations applied to a CFG.
#[derive(Debug, Clone, Default)]
pub struct OptStats {
    /// Number of expressions constant-folded.
    pub constants_folded: usize,
    /// Number of branches simplified (constant condition).
    pub branches_simplified: usize,
    /// Number of dead definitions removed.
    pub dead_defs_removed: usize,
    /// Number of strength reductions applied.
    pub strength_reductions: usize,
}

// ===========================================================================
// Tests
// ===========================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cfg::{BasicBlock, CfgBuilder, CfgStmt};
    use crate::{BlockId, MirBody, MirExpr, MirExprKind, MirStmt};

    fn int_expr(v: i64) -> MirExpr {
        MirExpr { kind: MirExprKind::IntLit(v) }
    }

    fn bool_expr(b: bool) -> MirExpr {
        MirExpr { kind: MirExprKind::BoolLit(b) }
    }

    fn var_expr(name: &str) -> MirExpr {
        MirExpr { kind: MirExprKind::Var(name.to_string()) }
    }

    fn assign_expr(name: &str, value: MirExpr) -> MirExpr {
        MirExpr {
            kind: MirExprKind::Assign {
                target: Box::new(var_expr(name)),
                value: Box::new(value),
            },
        }
    }

    fn add_expr(left: MirExpr, right: MirExpr) -> MirExpr {
        MirExpr {
            kind: MirExprKind::Binary {
                op: BinOp::Add,
                left: Box::new(left),
                right: Box::new(right),
            },
        }
    }

    fn mul_expr(left: MirExpr, right: MirExpr) -> MirExpr {
        MirExpr {
            kind: MirExprKind::Binary {
                op: BinOp::Mul,
                left: Box::new(left),
                right: Box::new(right),
            },
        }
    }

    // ── Constant folding ─────────────────────────────────────────

    #[test]
    fn test_cf_int_arithmetic() {
        let cfg = MirCfg {
            basic_blocks: vec![BasicBlock {
                id: BlockId(0),
                statements: vec![CfgStmt::Let {
                    name: "x".into(),
                    mutable: false,
                    init: add_expr(int_expr(10), int_expr(32)),
                }],
                terminator: Terminator::Return(Some(var_expr("x"))),
            }],
            entry: BlockId(0),
        };
        let opt = optimize_cfg(&cfg, &[]);
        // After SCCP + folding, x=42 propagates to return, so return is IntLit(42).
        match &opt.basic_blocks[0].terminator {
            Terminator::Return(Some(expr)) => {
                assert!(
                    matches!(expr.kind, MirExprKind::IntLit(42)),
                    "expected return 42, got {:?}",
                    expr.kind
                );
            }
            other => panic!("expected Return, got {:?}", other),
        }
    }

    #[test]
    fn test_cf_bool_comparison() {
        let cfg = MirCfg {
            basic_blocks: vec![BasicBlock {
                id: BlockId(0),
                statements: vec![CfgStmt::Let {
                    name: "b".into(),
                    mutable: false,
                    init: MirExpr {
                        kind: MirExprKind::Binary {
                            op: BinOp::Lt,
                            left: Box::new(int_expr(3)),
                            right: Box::new(int_expr(5)),
                        },
                    },
                }],
                terminator: Terminator::Return(Some(var_expr("b"))),
            }],
            entry: BlockId(0),
        };
        let opt = optimize_cfg(&cfg, &[]);
        match &opt.basic_blocks[0].terminator {
            Terminator::Return(Some(expr)) => {
                assert!(
                    matches!(expr.kind, MirExprKind::BoolLit(true)),
                    "expected return true, got {:?}",
                    expr.kind
                );
            }
            other => panic!("expected Return, got {:?}", other),
        }
    }

    // ── Strength reduction ───────────────────────────────────────

    #[test]
    fn test_sr_multiply_by_one() {
        let cfg = MirCfg {
            basic_blocks: vec![BasicBlock {
                id: BlockId(0),
                statements: vec![CfgStmt::Let {
                    name: "x".into(),
                    mutable: false,
                    init: mul_expr(var_expr("a"), int_expr(1)),
                }],
                terminator: Terminator::Return(Some(var_expr("x"))),
            }],
            entry: BlockId(0),
        };
        let opt = optimize_cfg(&cfg, &["a".to_string()]);
        // `a` is a parameter of unknown type: if it holds a String, `a * 1`
        // is a runtime error that reducing to `a` would erase. No rewrite.
        assert!(
            !cfg_mentions_bare_var_result(&opt, "a"),
            "a * 1 must not reduce to a for an untyped `a`: {opt:?}"
        );
    }

    /// True if the first Let's init — or, if DCE removed it, the return
    /// expression — is the bare variable `name` (i.e. an identity was reduced).
    fn cfg_mentions_bare_var_result(cfg: &MirCfg, name: &str) -> bool {
        let is_var = |e: &MirExpr| matches!(e.kind, MirExprKind::Var(ref n) if n == name);
        match cfg.basic_blocks[0].statements.first() {
            Some(CfgStmt::Let { init, .. }) => is_var(init),
            _ => matches!(&cfg.basic_blocks[0].terminator, Terminator::Return(Some(e)) if is_var(e)),
        }
    }

    // Direct rule tests: which identities are exact for which operand kinds.

    fn bin(op: BinOp, l: MirExpr, r: MirExpr) -> MirExpr {
        MirExpr { kind: MirExprKind::Binary { op, left: Box::new(l), right: Box::new(r) } }
    }
    fn float_expr(v: f64) -> MirExpr {
        MirExpr { kind: MirExprKind::FloatLit(v) }
    }
    fn unary(op: UnaryOp, e: MirExpr) -> MirExpr {
        MirExpr { kind: MirExprKind::Unary { op, operand: Box::new(e) } }
    }
    /// A Float-kinded non-literal: `1.5 * 2.5`.
    fn fop() -> MirExpr {
        bin(BinOp::Mul, float_expr(1.5), float_expr(2.5))
    }
    /// An Int-kinded non-literal: `3 - 4`.
    fn iop() -> MirExpr {
        bin(BinOp::Sub, int_expr(3), int_expr(4))
    }
    /// A Bool-kinded non-literal: `3 < 4`.
    fn bop() -> MirExpr {
        bin(BinOp::Lt, int_expr(3), int_expr(4))
    }
    fn reduces(e: MirExpr) -> bool {
        try_strength_reduce(&e).is_some()
    }

    #[test]
    fn test_sr_identity_rules_respect_operand_kind() {
        // x + 0: Int only (Float -0.0 + 0 is +0.0).
        assert!(reduces(bin(BinOp::Add, iop(), int_expr(0))));
        assert!(!reduces(bin(BinOp::Add, fop(), int_expr(0))));
        assert!(!reduces(bin(BinOp::Add, fop(), float_expr(0.0))));
        // x - 0: Int/Float with Int 0; Float literal only +0.0 and Float x.
        assert!(reduces(bin(BinOp::Sub, fop(), int_expr(0))));
        assert!(reduces(bin(BinOp::Sub, fop(), float_expr(0.0))));
        assert!(!reduces(bin(BinOp::Sub, fop(), float_expr(-0.0))), "-0.0 - -0.0 is +0.0");
        assert!(!reduces(bin(BinOp::Sub, iop(), float_expr(0.0))), "Int - 0.0 is a Float");
        // x * 1.0 / x / 1.0 would turn an Int x into a Float.
        assert!(reduces(bin(BinOp::Mul, fop(), float_expr(1.0))));
        assert!(!reduces(bin(BinOp::Mul, iop(), float_expr(1.0))));
        assert!(!reduces(bin(BinOp::Div, iop(), float_expr(1.0))));
        assert!(reduces(bin(BinOp::Div, iop(), int_expr(1))));
        // Untyped variables never qualify.
        assert!(!reduces(bin(BinOp::Mul, var_expr("s"), int_expr(1))));
    }

    #[test]
    fn test_sr_logic_and_negation_rules_need_known_kinds() {
        // Returning `x` itself needs x: Bool (non-Bool operands are runtime errors).
        assert!(reduces(bin(BinOp::And, bool_expr(true), bop())));
        assert!(!reduces(bin(BinOp::And, bool_expr(true), var_expr("x"))));
        assert!(!reduces(bin(BinOp::Or, var_expr("x"), bool_expr(false))));
        // Short-circuit forms never evaluate x: always sound.
        assert!(reduces(bin(BinOp::And, bool_expr(false), var_expr("x"))));
        assert!(reduces(bin(BinOp::Or, bool_expr(true), var_expr("x"))));
        // !!x needs Bool; --x needs Int/Float.
        assert!(reduces(unary(UnaryOp::Not, unary(UnaryOp::Not, bop()))));
        assert!(!reduces(unary(UnaryOp::Not, unary(UnaryOp::Not, var_expr("x")))));
        assert!(reduces(unary(UnaryOp::Neg, unary(UnaryOp::Neg, fop()))));
        assert!(!reduces(unary(UnaryOp::Neg, unary(UnaryOp::Neg, var_expr("x")))));
    }

    #[test]
    fn test_sr_add_zero() {
        let cfg = MirCfg {
            basic_blocks: vec![BasicBlock {
                id: BlockId(0),
                statements: vec![CfgStmt::Let {
                    name: "y".into(),
                    mutable: false,
                    init: add_expr(var_expr("a"), int_expr(0)),
                }],
                terminator: Terminator::Return(Some(var_expr("y"))),
            }],
            entry: BlockId(0),
        };
        let opt = optimize_cfg(&cfg, &["a".to_string()]);
        // `a` is untyped: for a Float `a = -0.0`, `a + 0` is +0.0 — reducing
        // to `a` would change the bits. No rewrite.
        assert!(
            !cfg_mentions_bare_var_result(&opt, "a"),
            "a + 0 must not reduce to a for an untyped `a`: {opt:?}"
        );
    }

    #[test]
    fn test_sr_multiply_by_zero() {
        let cfg = MirCfg {
            basic_blocks: vec![BasicBlock {
                id: BlockId(0),
                statements: vec![CfgStmt::Let {
                    name: "z".into(),
                    mutable: false,
                    init: mul_expr(var_expr("a"), int_expr(0)),
                }],
                terminator: Terminator::Return(Some(var_expr("z"))),
            }],
            entry: BlockId(0),
        };
        let opt = optimize_cfg(&cfg, &["a".to_string()]);
        // `a` is a parameter of unknown type (it may be a Float or Tensor,
        // for which `a * 0` is not `Int 0`), so SR must NOT drop it.
        if let Some(CfgStmt::Let { init, .. }) = opt.basic_blocks[0].statements.first() {
            assert!(
                !matches!(init.kind, MirExprKind::IntLit(0)),
                "a * 0 must not be reduced to Int 0 for an untyped `a`, got {:?}",
                init.kind
            );
        }
    }

    // ── SCCP: constant propagation ───────────────────────────────

    #[test]
    fn test_sccp_propagates_constant() {
        let cfg = MirCfg {
            basic_blocks: vec![
                BasicBlock {
                    id: BlockId(0),
                    statements: vec![CfgStmt::Let {
                        name: "x".into(),
                        mutable: false,
                        init: int_expr(42),
                    }],
                    terminator: Terminator::Goto(BlockId(1)),
                },
                BasicBlock {
                    id: BlockId(1),
                    statements: vec![CfgStmt::Let {
                        name: "y".into(),
                        mutable: false,
                        init: add_expr(var_expr("x"), int_expr(8)),
                    }],
                    terminator: Terminator::Return(Some(var_expr("y"))),
                },
            ],
            entry: BlockId(0),
        };
        let opt = optimize_cfg(&cfg, &[]);
        // y = x + 8 = 42 + 8 = 50, propagated to return.
        match &opt.basic_blocks[1].terminator {
            Terminator::Return(Some(expr)) => {
                assert!(
                    matches!(expr.kind, MirExprKind::IntLit(50)),
                    "return should be 50, got {:?}",
                    expr.kind
                );
            }
            other => panic!("expected Return(50), got {:?}", other),
        }
    }

    #[test]
    fn test_sccp_simplifies_branch() {
        let cfg = MirCfg {
            basic_blocks: vec![
                BasicBlock {
                    id: BlockId(0),
                    statements: vec![],
                    terminator: Terminator::Branch {
                        cond: bool_expr(true),
                        then_block: BlockId(1),
                        else_block: BlockId(2),
                    },
                },
                BasicBlock {
                    id: BlockId(1),
                    statements: vec![],
                    terminator: Terminator::Return(Some(int_expr(1))),
                },
                BasicBlock {
                    id: BlockId(2),
                    statements: vec![],
                    terminator: Terminator::Return(Some(int_expr(2))),
                },
            ],
            entry: BlockId(0),
        };
        let opt = optimize_cfg(&cfg, &[]);
        // Branch on `true` should become Goto(1).
        assert!(
            matches!(opt.basic_blocks[0].terminator, Terminator::Goto(BlockId(1))),
            "branch on true should simplify to Goto(1), got {:?}",
            opt.basic_blocks[0].terminator
        );
    }

    // ── DCE: dead code elimination ───────────────────────────────

    #[test]
    fn an_integer_overflow_stays_an_error() {
        let int = |n| MirExpr { kind: MirExprKind::IntLit(n) };
        let bin = |op, a, b| MirExpr { kind: MirExprKind::Binary { op, left: Box::new(int(a)), right: Box::new(int(b)) } };
        let neg = |x| MirExpr { kind: MirExprKind::Unary { op: UnaryOp::Neg, operand: Box::new(x) } };
        for (op, a, b) in [(BinOp::Add, i64::MAX, 1), (BinOp::Sub, i64::MIN, 1), (BinOp::Mul, i64::MAX, 2), (BinOp::Div, i64::MIN, -1)] {
            assert!(try_fold(&bin(op, a, b)).is_none(), "{op}");
            assert_eq!(eval_binary_const(op, &ConstVal::Int(a), &ConstVal::Int(b)), Lattice::Bottom, "{op}");
            assert!(has_side_effects(&bin(op, a, b)), "{op}");
            assert!(try_fold(&bin(op, 6, 2)).is_some() && !has_side_effects(&bin(op, 6, 2)), "{op}");
        }
        assert!(try_fold(&neg(int(i64::MIN))).is_none() && has_side_effects(&neg(int(i64::MIN))));
        assert_eq!(eval_unary_const(UnaryOp::Neg, &ConstVal::Int(i64::MIN)), Lattice::Bottom);
        assert!(try_strength_reduce(&neg(neg(int(7)))).is_none());
        assert!(try_strength_reduce(&neg(neg(MirExpr { kind: MirExprKind::FloatLit(7.0) }))).is_some());
    }

    #[test]
    fn test_dce_removes_unused_let() {
        // "unused" is never referenced. "used" is referenced in a call (side-effecting).
        let cfg = MirCfg {
            basic_blocks: vec![BasicBlock {
                id: BlockId(0),
                statements: vec![
                    CfgStmt::Let {
                        name: "unused".into(),
                        mutable: false,
                        init: int_expr(99),
                    },
                    CfgStmt::Expr(MirExpr {
                        kind: MirExprKind::Call {
                            callee: Box::new(var_expr("print")),
                            args: vec![var_expr("used")],
                        },
                    }),
                ],
                terminator: Terminator::Return(None),
            }],
            entry: BlockId(0),
        };
        let opt = optimize_cfg(&cfg, &["used".to_string()]);
        // "unused" should be removed, but the print call stays.
        assert_eq!(
            opt.basic_blocks[0].statements.len(),
            1,
            "dead let should be removed, call should remain"
        );
        assert!(
            matches!(&opt.basic_blocks[0].statements[0], CfgStmt::Expr(_)),
            "remaining statement should be the call"
        );
    }

    #[test]
    fn test_dce_keeps_side_effect() {
        // A let binding with a Call initializer must NOT be removed even if unused,
        // because the call may have side effects.
        let cfg = MirCfg {
            basic_blocks: vec![BasicBlock {
                id: BlockId(0),
                statements: vec![CfgStmt::Let {
                    name: "unused".into(),
                    mutable: false,
                    init: MirExpr {
                        kind: MirExprKind::Call {
                            callee: Box::new(var_expr("print")),
                            args: vec![int_expr(42)],
                        },
                    },
                }],
                terminator: Terminator::Return(None),
            }],
            entry: BlockId(0),
        };
        let opt = optimize_cfg(&cfg, &[]);
        assert_eq!(
            opt.basic_blocks[0].statements.len(),
            1,
            "side-effecting let should be kept"
        );
    }

    // ── CFG cleanup ──────────────────────────────────────────────

    #[test]
    fn test_cleanup_chain_fold() {
        // Block 0 -> Block 1 (empty) -> Block 2.
        // After cleanup, Block 0 should go directly to Block 2.
        let cfg = MirCfg {
            basic_blocks: vec![
                BasicBlock {
                    id: BlockId(0),
                    statements: vec![],
                    terminator: Terminator::Goto(BlockId(1)),
                },
                BasicBlock {
                    id: BlockId(1),
                    statements: vec![],
                    terminator: Terminator::Goto(BlockId(2)),
                },
                BasicBlock {
                    id: BlockId(2),
                    statements: vec![],
                    terminator: Terminator::Return(None),
                },
            ],
            entry: BlockId(0),
        };
        let opt = optimize_cfg(&cfg, &[]);
        assert!(
            matches!(opt.basic_blocks[0].terminator, Terminator::Goto(BlockId(2))),
            "chain should fold: 0->2 directly, got {:?}",
            opt.basic_blocks[0].terminator
        );
    }

    // ── End-to-end: optimize_cfg round-trip ──────────────────────

    #[test]
    fn test_optimize_cfg_preserves_correct_program() {
        // let x = 2 + 3; return x;
        let body = MirBody {
            stmts: vec![MirStmt::Let {
                name: "x".into(),
                mutable: false,
                init: add_expr(int_expr(2), int_expr(3)),
                alloc_hint: None,
                slot: None,
            }],
            result: Some(Box::new(var_expr("x"))),
        };
        let cfg = CfgBuilder::build(&body);
        let opt = optimize_cfg(&cfg, &[]);

        // After optimization, x should be folded to 5 and the return should
        // reference a constant.
        match &opt.basic_blocks[0].terminator {
            Terminator::Return(Some(expr)) => {
                assert!(
                    matches!(expr.kind, MirExprKind::IntLit(5)),
                    "return should be folded to 5, got {:?}",
                    expr.kind
                );
            }
            other => panic!("expected Return, got {:?}", other),
        }
    }

    #[test]
    fn test_optimize_cfg_deterministic() {
        let body = MirBody {
            stmts: vec![
                MirStmt::Let {
                    name: "x".into(),
                    mutable: true,
                    init: int_expr(10),
                    alloc_hint: None,
                    slot: None,
                },
                MirStmt::If {
                    cond: bool_expr(true),
                    then_body: MirBody {
                        stmts: vec![MirStmt::Expr(assign_expr("x", int_expr(20)))],
                        result: None,
                    },
                    else_body: Some(MirBody {
                        stmts: vec![MirStmt::Expr(assign_expr("x", int_expr(30)))],
                        result: None,
                    }),
                },
            ],
            result: Some(Box::new(var_expr("x"))),
        };
        let cfg = CfgBuilder::build(&body);
        let opt1 = optimize_cfg(&cfg, &[]);
        let opt2 = optimize_cfg(&cfg, &[]);

        assert_eq!(opt1.basic_blocks.len(), opt2.basic_blocks.len());
        for (b1, b2) in opt1.basic_blocks.iter().zip(opt2.basic_blocks.iter()) {
            assert_eq!(b1.statements.len(), b2.statements.len());
        }
    }
}
