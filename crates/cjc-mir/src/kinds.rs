//! What the value of an expression is at run time: a number, a string, a tensor
//! (`docs/program/MIR-TYPES-DESIGN.md`, step 2).
//!
//! MIR has no types, and an annotation is only a hint, except that `f64` refuses an `Int`
//! (`cjc_types::declared`): `f("a")` runs even if the parameter says
//! `i64`. So a kind here is proved from what is stored in a variable, and is `Unknown` otherwise.
//! A wrong kind makes the optimizer change a result without an error; `Unknown` only makes it do
//! less. Every inferred kind is compared with the real value by `cjc_mir_exec::kind_check`.
//!
//! - [`of_function`] sees one function: parameters and results of calls are unknown. The rewrites
//!   use this one, because a pass may be given a function without its program.
//! - [`of_program`] also follows calls. It has two answers for each function: one that holds for
//!   every call, and one that holds if the arguments have the kinds of the annotations.

use std::collections::BTreeMap;

use cjc_ast::{BinOp, UnaryOp};
use cjc_types::builtin_kinds::builtin_result;
pub use cjc_types::builtin_kinds::Kind;

use crate::{MirBody, MirExpr, MirExprKind, MirFunction, MirPattern, MirProgram, MirStmt};

/// The kind of `l op r`, if it succeeds. `cjc-eval` and `cjc-mir-exec` agree on these rules
/// (`eval_binary`).
///
/// - A kind is a promise. If two inputs of these kinds can give different kinds of result,
///   the answer is `Unknown`. An error is not a result.
/// - `Unknown` as an operand may be anything, also `NA`.
/// - With `NA` on either side, `==` gives `false` and `!=` gives `true`. `&&` and `||` give
///   `NA` unless the left side decides alone. The rest give `NA`, whose kind is `Unknown`.
/// - `+ - * /` between a tensor and a number, or two tensors, give a tensor. `+` joins strings.
pub fn binary(op: BinOp, l: Kind, r: Kind) -> Kind {
    use Kind::*;
    match op {
        // Everything can be compared, `NA` too; what cannot be is an error.
        BinOp::Eq | BinOp::Ne | BinOp::Match | BinOp::NotMatch => Bool,
        // `NA < 1` and `true && NA` are `NA`, so both sides must be known.
        BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge if l.is_numeric() && r.is_numeric() => Bool,
        BinOp::And | BinOp::Or if l == Bool && r == Bool => Bool,
        BinOp::Add | BinOp::Sub | BinOp::Mul | BinOp::Div | BinOp::Mod | BinOp::Pow => match (l, r) {
            (Int, Int) => Int,
            (Int | Float, Int | Float) => Float,
            (Tensor, Tensor | Int | Float) | (Int | Float, Tensor) => Tensor,
            (Str, Str) => Str,
            _ => Unknown,
        },
        BinOp::BitAnd | BinOp::BitOr | BinOp::BitXor | BinOp::Shl | BinOp::Shr if l == Int && r == Int => Int,
        _ => Unknown,
    }
}

/// The kind of `op x`, if it succeeds.
pub fn unary(op: UnaryOp, x: Kind) -> Kind {
    match op {
        UnaryOp::Neg if x.is_numeric() || x == Kind::Tensor => x,
        // No other operand is accepted, not even `NA`.
        UnaryOp::Not => Kind::Bool,
        UnaryOp::BitNot => Kind::Int,
        UnaryOp::Neg => Kind::Unknown,
    }
}

/// The kinds of a function's local slots.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Slots(Vec<Option<Kind>>);

impl Slots {
    /// Nothing is known.
    pub const UNKNOWN: Slots = Slots(Vec::new());

    #[cfg(test)]
    pub(crate) fn of(kinds: &[Kind]) -> Slots {
        Slots(kinds.iter().copied().map(Some).collect())
    }

    pub fn get(&self, slot: u32) -> Kind {
        self.view(slot).unwrap_or(Kind::Unknown)
    }

    /// `None`: nothing has been stored yet, as far as the search has come.
    fn view(&self, slot: u32) -> Option<Kind> {
        self.0.get(slot as usize).copied().unwrap_or(Some(Kind::Unknown))
    }
}

/// The kind of `expr` in a function with these slots. Calls and globals are unknown.
pub fn of_expr(expr: &MirExpr, slots: &Slots) -> Kind {
    View { slots, calls: None }.expr(expr).unwrap_or(Kind::Unknown)
}

/// The kinds of the slots of `func`, whatever its arguments are.
pub fn of_function(func: &MirFunction) -> Slots {
    let mut search = Search::new(None);
    search.function(func, false);
    search.finish(|s| s.function(func, false));
    search.slots.remove(func.name.as_str()).unwrap_or_default()
}

/// The two answers for a function.
#[derive(Debug, Clone, Default)]
pub struct FunctionKinds {
    /// Holds for every call.
    pub unchecked: Slots,
    /// Holds for a call whose arguments, after defaults, have the kinds of [`Self::params`].
    pub checked: Slots,
    /// The kinds that the annotations promise.
    pub params: Vec<Kind>,
}

/// The kinds of a program that runs by itself. (A REPL line can assign a global of an earlier
/// one, so this does not hold there.)
#[derive(Debug, Clone, Default)]
pub struct ProgramKinds {
    pub functions: BTreeMap<String, FunctionKinds>,
    unchecked: Calls,
    checked: Calls,
}

impl ProgramKinds {
    /// The kind of `expr`, which is in `function`.
    pub fn of_expr(&self, function: &str, checked: bool, expr: &MirExpr) -> Kind {
        let Some(f) = self.functions.get(function) else { return Kind::Unknown };
        let (slots, calls) = if checked { (&f.checked, &self.checked) } else { (&f.unchecked, &self.unchecked) };
        View { slots, calls: Some(calls) }.expr(expr).unwrap_or(Kind::Unknown)
    }

    /// The kind of what `function` returns, if its arguments have the kinds of the annotations.
    pub fn result(&self, function: &str) -> Kind {
        self.checked.results.get(function).copied().flatten().unwrap_or(Kind::Unknown)
    }
}

/// Whether arguments of these kinds certainly match the annotated kinds `params`, so that nothing
/// has to be checked when the function is called.
pub fn accepts(params: &[Kind], args: &[Kind]) -> bool {
    params.len() == args.len() && params.iter().zip(args).all(|(p, a)| *p == Kind::Unknown || p == a)
}

pub fn of_program(program: &MirProgram) -> ProgramKinds {
    of_functions(&program.functions.iter().collect::<Vec<_>>(), true)
}

/// [`of_program`] for these functions. If not `closed`, other code has run or will run with the
/// same globals, as in the REPL: then nothing is known about a name that is not one of them.
pub fn of_functions(functions: &[&MirFunction], closed: bool) -> ProgramKinds {
    let run = |mut search: Search, checked: bool| {
        let all = |s: &mut Search| functions.iter().for_each(|f| s.function(f, checked));
        all(&mut search);
        search.finish(all);
        search
    };
    let params = |f: &MirFunction| f.params.iter().map(annotated).collect::<Vec<_>>();

    let mut calls = Calls { open: !closed, names_fixed: !closed, ..Calls::default() };
    for f in functions {
        let sig = Signature { params: params(f), fixed: !f.params.iter().any(|p| p.is_variadic) };
        calls.signatures.insert(f.name.clone(), sig);
        calls.results.insert(f.name.clone(), None);
        if f.local_count == 0 {
            f.params.iter().for_each(|p| { calls.names.insert(p.name.clone(), None); });
        }
        names_in_body(&f.body, &mut calls.names);
    }
    let unchecked = run(Search::new(Some(calls.clone())), false);
    // A call that is not checked can assign a global, so globals keep their unchecked kinds.
    let first = unchecked.calls.expect("given above");
    calls.names = first.names.clone();
    calls.names_fixed = true;
    calls.unchecked_results = Some(first.results.clone());
    let checked = run(Search::new(Some(calls)), true);

    let functions = functions.iter().map(|f| {
        let slots = |s: &BTreeMap<String, Slots>| s.get(&f.name).cloned().unwrap_or_default();
        let kinds = FunctionKinds { unchecked: slots(&unchecked.slots), checked: slots(&checked.slots), params: params(f) };
        (f.name.clone(), kinds)
    });
    ProgramKinds { functions: functions.collect(), unchecked: first, checked: checked.calls.expect("given above") }
}

fn annotated(p: &crate::MirParam) -> Kind {
    if p.is_variadic { Kind::Array } else { Kind::of_annotation(&p.ty_name) }
}

#[derive(Debug, Clone)]
struct Signature {
    params: Vec<Kind>,
    fixed: bool,
}

/// What is known outside the current function.
#[derive(Debug, Clone, Default)]
struct Calls {
    signatures: BTreeMap<String, Signature>,
    results: BTreeMap<String, Option<Kind>>,
    /// Results for calls whose arguments may not match the annotations.
    unchecked_results: Option<BTreeMap<String, Option<Kind>>>,
    /// Variables that are found by name. One entry for all variables of that name.
    names: BTreeMap<String, Option<Kind>>,
    names_fixed: bool,
    /// Names may mean something that is not seen here.
    open: bool,
}

impl Calls {
    fn result(&self, name: &str, args: &[Kind]) -> Option<Kind> {
        let Some(sig) = self.signatures.get(name) else {
            let shadowed = self.open || self.names.contains_key(name);
            return Some(if shadowed { Kind::Unknown } else { builtin_result(name, args) });
        };
        let results = match &self.unchecked_results {
            Some(unchecked) => {
                if sig.fixed && accepts(&sig.params, args) { &self.results } else { unchecked }
            }
            None => &self.results,
        };
        results.get(name).copied().flatten()
    }
}

// ----- the kind of an expression ----------------------------------------------------------

/// `None` everywhere here: no value has been seen that could be the result.
struct View<'a> {
    slots: &'a Slots,
    calls: Option<&'a Calls>,
}

impl View<'_> {
    fn expr(&self, e: &MirExpr) -> Option<Kind> {
        use MirExprKind::*;
        Some(match &e.kind {
            IntLit(_) => Kind::Int,
            FloatLit(_) => Kind::Float,
            BoolLit(_) => Kind::Bool,
            StringLit(_) | RawStringLit(_) => Kind::Str,
            ArrayLit(_) => Kind::Array,
            TensorLit { .. } | LinalgCholesky { .. } | LinalgInv { .. } | Broadcast { .. } => Kind::Tensor,
            // Only a tensor has several indices.
            MultiIndex { .. } => Kind::Float,
            // An array holds anything; a tensor only numbers.
            Index { object, .. } if self.expr(object)? == Kind::Tensor => Kind::Float,
            VarLocal { slot, .. } => return self.slots.view(*slot),
            Var(name) => {
                let calls = self.calls.filter(|c| !c.open);
                return calls.and_then(|c| c.names.get(name).copied()).unwrap_or(Some(Kind::Unknown));
            }
            Unary { op, operand } => unary(*op, self.expr(operand)?),
            // An `Int` is an error, so there is no result of that kind.
            DeclaredFloat { operand, .. } => match self.expr(operand)? {
                Kind::Int => Kind::Float,
                kind => kind,
            },
            Binary { op, left, right } => binary(*op, self.expr(left)?, self.expr(right)?),
            Call { callee, args } => return self.call(callee, args),
            Block(body) => return self.body(body),
            If { then_body, else_body, .. } => return self.branches(then_body, else_body.as_ref()),
            Match { arms, .. } => return arms.iter().map(|a| self.body(&a.body)).fold(None, join),
            _ => Kind::Unknown,
        })
    }

    fn call(&self, callee: &MirExpr, args: &[MirExpr]) -> Option<Kind> {
        let Some(calls) = self.calls else { return Some(Kind::Unknown) };
        let args = args.iter().map(|a| self.expr(a)).collect::<Option<Vec<_>>>()?;
        match &callee.kind {
            MirExprKind::Var(name) => calls.result(name, &args),
            // `Tensor.zeros(..)`. Such a name comes before a variable called `Tensor`.
            MirExprKind::Field { object, name } => match &object.kind {
                MirExprKind::Var(ty) if !calls.signatures.contains_key(&format!("{ty}.{name}")) => {
                    Some(builtin_result(&format!("{ty}.{name}"), &args))
                }
                _ => Some(Kind::Unknown),
            },
            _ => Some(Kind::Unknown),
        }
    }

    /// The value of a body is its result expression, or else the value of its last statement.
    fn body(&self, b: &MirBody) -> Option<Kind> {
        match (&b.result, b.stmts.last()) {
            (Some(e), _) => self.expr(e),
            (None, Some(MirStmt::If { then_body, else_body, .. })) => self.branches(then_body, else_body.as_ref()),
            (None, Some(MirStmt::NoGcBlock(b))) => self.body(b),
            (None, Some(MirStmt::Return(_) | MirStmt::Break | MirStmt::Continue)) => None,
            (None, _) => Some(Kind::Unknown),
        }
    }

    fn branches(&self, then_body: &MirBody, else_body: Option<&MirBody>) -> Option<Kind> {
        join(self.body(then_body), else_body.map_or(Some(Kind::Unknown), |b| self.body(b)))
    }
}

fn join(a: Option<Kind>, b: Option<Kind>) -> Option<Kind> {
    match (a, b) {
        (Some(a), Some(b)) => Some(a.join(b)),
        (a, b) => a.or(b),
    }
}

// ----- the search -------------------------------------------------------------------------

/// Joins the kinds of everything that is stored in each variable, until nothing changes. The
/// order of statements is ignored: a variable that holds an `Int` and later a `Str` is `Unknown`.
struct Search {
    slots: BTreeMap<String, Slots>,
    calls: Option<Calls>,
    changed: bool,
    /// The function being read, taken out of `slots`.
    name: String,
    current: Slots,
}

impl Search {
    fn new(calls: Option<Calls>) -> Self {
        Search { slots: BTreeMap::new(), calls, changed: false, name: String::new(), current: Slots::default() }
    }

    fn finish(&mut self, mut pass: impl FnMut(&mut Self)) {
        let mut settle = |s: &mut Self| while std::mem::take(&mut s.changed) { pass(s) };
        settle(self);
        // A variable in which nothing is ever stored holds `Void`.
        let slots = self.slots.values_mut().flat_map(|s| s.0.iter_mut());
        let calls = self.calls.iter_mut().flat_map(|c| c.names.values_mut().chain(c.results.values_mut()));
        for kind in slots.chain(calls).filter(|k| k.is_none()) {
            *kind = Some(Kind::Unknown);
            self.changed = true;
        }
        settle(self);
    }

    fn kind(&self, e: &MirExpr) -> Option<Kind> {
        View { slots: &self.current, calls: self.calls.as_ref() }.expr(e)
    }

    fn function(&mut self, f: &MirFunction, checked: bool) {
        self.name.clone_from(&f.name);
        self.current = self.slots.remove(&f.name).unwrap_or_else(|| {
            self.changed = true;
            Slots(vec![None; f.local_count as usize])
        });
        for (i, p) in f.params.iter().enumerate() {
            let kind = Some(if checked { annotated(p) } else { Kind::Unknown });
            // As the executor does: by name if the function has no slots.
            let slot = (f.local_count > 0).then_some(i as u32);
            self.store(slot, &p.name, kind);
            p.default.iter().for_each(|d| self.expr(d));
        }
        self.body(&f.body);
        let result = View { slots: &self.current, calls: self.calls.as_ref() }.body(&f.body);
        self.returns(result);
        self.slots.insert(std::mem::take(&mut self.name), std::mem::take(&mut self.current));
    }

    fn add(changed: &mut bool, old: &mut Option<Kind>, kind: Option<Kind>) {
        let new = join(*old, kind);
        *changed |= new != *old;
        *old = new;
    }

    fn store(&mut self, slot: Option<u32>, name: &str, kind: Option<Kind>) {
        match (slot, &mut self.calls) {
            (Some(slot), _) => {
                if let Some(old) = self.current.0.get_mut(slot as usize) {
                    Self::add(&mut self.changed, old, kind);
                }
            }
            (None, Some(calls)) if !calls.names_fixed => {
                Self::add(&mut self.changed, calls.names.entry(name.into()).or_insert(None), kind);
            }
            _ => {}
        }
    }

    fn returns(&mut self, kind: Option<Kind>) {
        if let Some(calls) = &mut self.calls {
            Self::add(&mut self.changed, calls.results.entry(self.name.clone()).or_insert(None), kind);
        }
    }

    fn body(&mut self, b: &MirBody) {
        for s in &b.stmts {
            in_stmt(s, &mut |c| self.child(c));
            match s {
                MirStmt::Let { name, init, slot, .. } => self.store(*slot, name, self.kind(init)),
                MirStmt::Return(e) => self.returns(e.as_ref().map_or(Some(Kind::Unknown), |e| self.kind(e))),
                _ => {}
            }
        }
        b.result.iter().for_each(|e| self.expr(e));
    }

    fn expr(&mut self, e: &MirExpr) {
        in_expr(e, &mut |c| self.child(c));
        // Writing to an element or a field leaves the kind of the whole as it is.
        if let MirExprKind::Assign { target, value } = &e.kind {
            match &target.kind {
                MirExprKind::Var(name) => self.store(None, name, self.kind(value)),
                MirExprKind::VarLocal { slot, name } => self.store(Some(*slot), name, self.kind(value)),
                _ => {}
            }
        }
        bound(e, &mut |name, slot| self.store(slot, name, Some(Kind::Unknown)));
    }

    fn child(&mut self, c: Child) {
        match c {
            Child::Expr(e) => self.expr(e),
            Child::Body(b) => self.body(b),
        }
    }
}

// ----- walking ----------------------------------------------------------------------------

/// Visit every expression in the body of `func`.
pub fn for_each_expr<'a>(func: &'a MirFunction, f: &mut dyn FnMut(&'a MirExpr)) {
    fn body<'a>(b: &'a MirBody, f: &mut dyn FnMut(&'a MirExpr)) {
        b.stmts.iter().for_each(|s| in_stmt(s, &mut |c| child(c, f)));
        b.result.iter().for_each(|e| child(Expr(e), f));
    }
    fn child<'a>(c: Child<'a>, f: &mut dyn FnMut(&'a MirExpr)) {
        match c {
            Expr(e) => {
                f(e);
                in_expr(e, &mut |c| child(c, f));
            }
            Body(b) => body(b, f),
        }
    }
    body(&func.body, f);
}

enum Child<'a> {
    Expr(&'a MirExpr),
    Body(&'a MirBody),
}
use Child::{Body, Expr};

/// Every name that is not a slot and is given a value somewhere in `b`.
fn names_in_body(b: &MirBody, out: &mut BTreeMap<String, Option<Kind>>) {
    fn child(c: Child, out: &mut BTreeMap<String, Option<Kind>>) {
        let e = match c {
            Body(b) => return names_in_body(b, out),
            Expr(e) => e,
        };
        in_expr(e, &mut |c| child(c, out));
        if let MirExprKind::Assign { target, .. } = &e.kind {
            if let MirExprKind::Var(name) = &target.kind {
                out.insert(name.clone(), None);
            }
        }
        bound(e, &mut |name, slot| if slot.is_none() { out.insert(name.into(), None); });
    }
    for s in &b.stmts {
        in_stmt(s, &mut |c| child(c, out));
        if let MirStmt::Let { name, slot: None, .. } = s {
            out.insert(name.clone(), None);
        }
    }
    b.result.iter().for_each(|e| child(Expr(e), out));
}

/// The variables that a `match` or a lambda binds. Their kinds are unknown.
fn bound(e: &MirExpr, f: &mut dyn FnMut(&str, Option<u32>)) {
    fn pattern(p: &MirPattern, f: &mut dyn FnMut(&str, Option<u32>)) {
        match p {
            MirPattern::Binding { name, slot } => f(name, *slot),
            MirPattern::Tuple(ps) | MirPattern::Variant { fields: ps, .. } => ps.iter().for_each(|p| pattern(p, f)),
            MirPattern::Struct { fields, .. } => fields.iter().for_each(|(_, p)| pattern(p, f)),
            MirPattern::Wildcard
            | MirPattern::LitInt(_)
            | MirPattern::LitFloat(_)
            | MirPattern::LitBool(_)
            | MirPattern::LitString(_) => {}
        }
    }
    match &e.kind {
        MirExprKind::Match { arms, .. } => arms.iter().for_each(|a| pattern(&a.pattern, f)),
        MirExprKind::Lambda { params, .. } => params.iter().for_each(|p| f(&p.name, None)),
        _ => {}
    }
}

fn in_stmt<'a>(s: &'a MirStmt, f: &mut dyn FnMut(Child<'a>)) {
    match s {
        MirStmt::Let { init: e, .. } | MirStmt::Expr(e) | MirStmt::Return(Some(e)) => f(Expr(e)),
        MirStmt::If { cond, then_body, else_body } => {
            f(Expr(cond));
            f(Body(then_body));
            else_body.iter().for_each(|b| f(Body(b)));
        }
        MirStmt::While { cond, body } => {
            f(Expr(cond));
            f(Body(body));
        }
        MirStmt::NoGcBlock(b) => f(Body(b)),
        MirStmt::Return(None) | MirStmt::Break | MirStmt::Continue => {}
    }
}

/// No `_` arm: an expression that is forgotten here would hide an assignment, and so give a
/// wrong kind.
fn in_expr<'a>(e: &'a MirExpr, f: &mut dyn FnMut(Child<'a>)) {
    use MirExprKind::*;
    match &e.kind {
        IntLit(_) | FloatLit(_) | BoolLit(_) | StringLit(_) | ByteStringLit(_) | ByteCharLit(_) | RawStringLit(_)
        | RawByteStringLit(_) | RegexLit { .. } | NaLit | Var(_) | VarLocal { .. } | Col(_) | Void => {}
        Unary { operand: x, .. }
        | DeclaredFloat { operand: x, .. }
        | Field { object: x, .. }
        | LinalgLU { operand: x }
        | LinalgQR { operand: x }
        | LinalgCholesky { operand: x }
        | LinalgInv { operand: x } => f(Expr(x)),
        Binary { left: a, right: b, .. } | Index { object: a, index: b } | Assign { target: a, value: b } => {
            f(Expr(a));
            f(Expr(b));
        }
        Call { callee: x, args: es } | MultiIndex { object: x, indices: es } | Broadcast { operand: x, target_shape: es } => {
            f(Expr(x));
            es.iter().for_each(|e| f(Expr(e)));
        }
        ArrayLit(es) | TupleLit(es) | MakeClosure { captures: es, .. } | VariantLit { fields: es, .. } => {
            es.iter().for_each(|e| f(Expr(e)));
        }
        TensorLit { rows } => rows.iter().flatten().for_each(|e| f(Expr(e))),
        StructLit { fields, .. } => fields.iter().for_each(|(_, e)| f(Expr(e))),
        Block(b) => f(Body(b)),
        If { cond, then_body, else_body } => {
            f(Expr(cond));
            f(Body(then_body));
            else_body.iter().for_each(|b| f(Body(b)));
        }
        Match { scrutinee, arms } => {
            f(Expr(scrutinee));
            arms.iter().for_each(|a| f(Body(&a.body)));
        }
        Lambda { params, body } => {
            params.iter().flat_map(|p| &p.default).for_each(|d| f(Expr(d)));
            f(Expr(body));
        }
    }
}
