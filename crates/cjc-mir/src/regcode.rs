//! Typed register code for numeric functions (DAPP Phase 5, step 3).
//!
//! A function qualifies if every parameter, local and result is an `i64`, `f64` or `bool`, and it
//! uses only scalar operators, control flow and calls to functions that qualify. It is lowered from
//! the MIR tree to a flat list of [`Inst`]s over virtual registers, whose live intervals go to a
//! register allocator. Anything else returns `None` here and runs in the tree interpreter, which
//! defines the semantics: this code must give the same bits, the same errors and the same order
//! of evaluation.
//!
//! Annotations are not enforced at run time, so the caller must check that the actual arguments
//! have the types in [`Func::params`] before it runs the code.

use std::collections::{BTreeMap, BTreeSet};

use cjc_ast::{BinOp, UnaryOp};

use crate::regalloc::{linear_scan, Interval, Loc};
use crate::{AllocHint, MirBody, MirExpr, MirExprKind, MirFunction, MirStmt};

/// Registers in one window. A `u8` cannot name another one, so the executor needs no check.
pub const REGISTERS: usize = 256;
/// A longer function is left to the interpreter; it keeps the liveness analysis small.
const MAX_INSTS: usize = 10_000;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Ty {
    I64,
    F64,
    Bool,
}

impl Ty {
    fn from_name(name: &str) -> Option<Ty> {
        match name {
            "i64" => Some(Ty::I64),
            "f64" => Some(Ty::F64),
            "bool" => Some(Ty::Bool),
            _ => None,
        }
    }
}

/// What an instruction does. `d` is written; `a` and `b` are read; `x` is an index.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[rustfmt::skip]
pub enum Op {
    /// `d = consts[x]`
    Const,
    /// `d = a`
    Copy,
    /// `d = a as f64`, from an `i64`
    ToF64,
    // `d = a op b` on `i64`. `DivI` and `ModI` can fail.
    AddI, SubI, MulI, DivI, ModI, PowI, AndI, OrI, XorI, ShlI, ShrI,
    // `d = a op b` on `f64`
    AddF, SubF, MulF, DivF, ModF, PowF,
    // `d = a op b`, a `bool`. `EqI` and `NeI` also compare `bool`s.
    EqI, NeI, LtI, LeI, EqF, NeF, LtF, LeF,
    // `d = op a`
    NegI, NotI, NegF, NotB,
    /// Go to `x`
    Jump,
    /// Go to `x` if `a` is true / false
    JumpIf, JumpIfNot,
    /// `d = sites[x].func(sites[x].args)`
    Call,
    /// Return `sites[x].func(sites[x].args)`, in the same window
    TailCall,
    /// Return `a`
    Return,
}

impl Op {
    fn writes(self) -> bool {
        !matches!(self, Op::Jump | Op::JumpIf | Op::JumpIfNot | Op::TailCall | Op::Return)
    }

    /// How many of `a`, `b` are read.
    fn reads(self) -> usize {
        match self {
            Op::Const | Op::Jump | Op::Call | Op::TailCall => 0,
            Op::Copy | Op::ToF64 | Op::NegI | Op::NotI | Op::NegF | Op::NotB => 1,
            Op::JumpIf | Op::JumpIfNot | Op::Return => 1,
            _ => 2,
        }
    }
}

/// One instruction over registers `R`: virtual (`u32`) before allocation, `u8` after.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Inst<R> {
    pub op: Op,
    pub d: R,
    pub a: R,
    pub b: R,
    pub x: u32,
}

/// The callee and the arguments of one call.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Site<R> {
    pub func: u32,
    pub args: Vec<R>,
}

/// A compiled function. Values are 64-bit patterns: `i64`, `f64::to_bits`, and 0 or 1 for `bool`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Func {
    pub name: String,
    pub params: Vec<Ty>,
    pub ret: Ty,
    pub code: Vec<Inst<u8>>,
    pub consts: Vec<u64>,
    pub sites: Vec<Site<u8>>,
    /// Where each argument goes when the function is entered.
    pub param_regs: Vec<u8>,
    /// Registers used: all are below this.
    pub frame: usize,
}

/// Compile every function that qualifies. `Site::func` is an index into the result.
///
pub fn compile<'a>(
    functions: impl IntoIterator<Item = &'a MirFunction>,
) -> Vec<Func> {
    // Assume that every function whose signature qualifies does. Drop the ones that do not
    // compile, and start again, because functions that call them do not qualify either.
    let mut candidates: Vec<(&MirFunction, Vec<Ty>, Ty)> =
        functions.into_iter().filter_map(|f| signature(f).map(|(p, r)| (f, p, r))).collect();
    loop {
        let sigs: BTreeMap<&str, (u32, &[Ty], Ty)> = candidates
            .iter()
            .enumerate()
            .map(|(i, (f, params, ret))| (f.name.as_str(), (i as u32, params.as_slice(), *ret)))
            .collect();
        let lowered: Vec<Option<Lowered>> =
            candidates.iter().map(|(f, params, ret)| lower(f, params, *ret, &sigs)).collect();
        // Allocate only once every function that is left can be lowered: it is the slow part.
        let compiled: Vec<Option<Func>> = if lowered.iter().all(Option::is_some) {
            let lowered = lowered.into_iter().flatten();
            candidates.iter().zip(lowered).map(|((f, params, ret), l)| finish(f, params, *ret, l)).collect()
        } else {
            let mut ok = lowered.iter().map(Option::is_some);
            candidates.retain(|_| ok.next().unwrap());
            continue;
        };
        if compiled.iter().all(Option::is_some) {
            return compiled.into_iter().flatten().collect();
        }
        let mut ok = compiled.iter().map(Option::is_some);
        candidates.retain(|_| ok.next().unwrap());
    }
}

/// The types of a function whose signature qualifies.
fn signature(f: &MirFunction) -> Option<(Vec<Ty>, Ty)> {
    let plain = f.type_params.is_empty()
        && f.decorators.is_empty()
        && f.name != "__main"
        && f.local_count as usize >= f.params.len()
        && f.params.iter().all(|p| p.default.is_none() && !p.is_variadic);
    if !plain {
        return None;
    }
    let params = f.params.iter().map(|p| Ty::from_name(&p.ty_name)).collect::<Option<_>>()?;
    Some((params, Ty::from_name(f.return_type.as_deref()?)?))
}

/// A function over virtual registers.
struct Lowered {
    code: Vec<Inst<u32>>,
    consts: Vec<u64>,
    sites: Vec<Site<u32>>,
    regs: usize,
}

fn lower(
    f: &MirFunction,
    params: &[Ty],
    ret: Ty,
    sigs: &BTreeMap<&str, (u32, &[Ty], Ty)>,
) -> Option<Lowered> {
    let mut types = vec![None; f.local_count as usize];
    for (slot, ty) in types.iter_mut().zip(params) {
        *slot = Some(*ty);
    }
    let mut lower = Lower {
        sigs,
        ret,
        types,
        regs: f.local_count,
        code: Vec::new(),
        consts: Vec::new(),
        sites: Vec::new(),
        loops: Vec::new(),
    };
    // Falling off the end returns `Void`, which has no register.
    if lower.body(&f.body, Dest::Tail)? != Out::Never || lower.code.len() > MAX_INSTS {
        return None;
    }
    let Lower { code, consts, sites, regs, .. } = lower;
    Some(Lowered { code, consts, sites, regs: regs as usize })
}

fn finish(
    f: &MirFunction,
    params: &[Ty],
    ret: Ty,
    lowered: Lowered,
) -> Option<Func> {
    let Lowered { code, consts, sites, regs } = lowered;
    let intervals = live_intervals(&code, &sites, params.len(), regs)?;

    // A register that no instruction uses needs no location.
    let used: Vec<usize> = (0..regs).filter(|&r| intervals[r].is_some()).collect();
    let wanted: Vec<Interval> = used.iter().filter_map(|&r| intervals[r]).collect();
    // An operand that an instruction does not use is register 0, also in a function without any.
    let mut locs = vec![0u8; regs.max(1)];
    let mut frame = 0;
    for (&r, loc) in used.iter().zip(linear_scan(&wanted, REGISTERS)) {
        let Loc::Reg(reg) = loc else { return None };
        locs[r] = u8::try_from(reg).ok()?;
        frame = frame.max(reg + 1);
    }
    let at = |r: u32| locs[r as usize];
    Some(Func {
        name: f.name.clone(),
        params: params.to_vec(),
        ret,
        code: code.iter().map(|i| Inst { op: i.op, d: at(i.d), a: at(i.a), b: at(i.b), x: i.x }).collect(),
        consts,
        sites: sites
            .into_iter()
            .map(|s| Site { func: s.func, args: s.args.into_iter().map(at).collect() })
            .collect(),
        param_regs: (0..params.len() as u32).map(at).collect(),
        frame,
    })
}

// ---------------------------------------------------------------------------
// Lowering. `None` means that the function does not qualify.
// ---------------------------------------------------------------------------

/// Where the value of an expression or a body goes.
#[derive(Clone, Copy)]
enum Dest {
    Nowhere,
    Reg(u32),
    /// It is the function's result.
    Tail,
}

/// What a body leaves in its destination.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Out {
    Value(Ty),
    /// `Void`, or a value in one branch only.
    Void,
    /// Control does not get here.
    Never,
}

impl Out {
    fn join(self, other: Out) -> Out {
        match (self, other) {
            (Out::Never, o) | (o, Out::Never) => o,
            (a, b) if a == b => a,
            _ => Out::Void,
        }
    }
}

struct Loop {
    head: u32,
    /// The jumps to patch with the end of the loop.
    breaks: Vec<usize>,
}

struct Lower<'a> {
    sigs: &'a BTreeMap<&'a str, (u32, &'a [Ty], Ty)>,
    ret: Ty,
    /// The type of each slot, once its `let` has been seen. Slot `i` is register `i`.
    types: Vec<Option<Ty>>,
    /// The next free virtual register.
    regs: u32,
    code: Vec<Inst<u32>>,
    consts: Vec<u64>,
    sites: Vec<Site<u32>>,
    loops: Vec<Loop>,
}

impl Lower<'_> {
    fn fresh(&mut self) -> u32 {
        self.regs += 1;
        self.regs - 1
    }

    fn emit(&mut self, op: Op, d: u32, a: u32, b: u32, x: u32) -> usize {
        self.code.push(Inst { op, d, a, b, x });
        self.code.len() - 1
    }

    fn here(&self) -> u32 {
        self.code.len() as u32
    }

    fn patch(&mut self, jump: usize) {
        self.code[jump].x = self.here();
    }

    fn is_slot(&self, reg: u32) -> bool {
        (reg as usize) < self.types.len()
    }

    fn body(&mut self, body: &MirBody, dest: Dest) -> Option<Out> {
        let mut last = Out::Void;
        let n = body.stmts.len();
        let mut ends = false;
        for (i, stmt) in body.stmts.iter().enumerate() {
            // Without a result expression, the value of a body is that of its last statement.
            let is_result = body.result.is_none() && i + 1 == n;
            last = self.stmt(stmt, if is_result { dest } else { Dest::Nowhere })?;
            ends |= last == Out::Never;
        }
        if let Some(result) = &body.result {
            last = self.expr(result, dest)?;
        }
        Some(if ends { Out::Never } else { last })
    }

    fn stmt(&mut self, stmt: &MirStmt, dest: Dest) -> Option<Out> {
        match stmt {
            MirStmt::Let { init, slot, alloc_hint, .. } => {
                // The interpreter counts arena-classified `let`s.
                if matches!(alloc_hint, Some(AllocHint::Arena)) {
                    return None;
                }
                let slot = (*slot)?;
                let ty = self.value(init, slot)?;
                let known = self.types.get_mut(slot as usize)?;
                if known.is_some_and(|k| k != ty) {
                    return None;
                }
                *known = Some(ty);
                Some(Out::Void)
            }
            // The value of an expression statement is `Void`, whatever the expression gives.
            MirStmt::Expr(expr) => match self.expr(expr, Dest::Nowhere)? {
                Out::Never => Some(Out::Never),
                _ => Some(Out::Void),
            },
            MirStmt::If { cond, then_body, else_body } => {
                self.if_(cond, then_body, else_body.as_ref(), dest)
            }
            MirStmt::While { cond, body } => {
                let head = self.here();
                let (ty, c) = self.operand(cond, &[])?;
                if ty != Ty::Bool {
                    return None;
                }
                let exit = self.emit(Op::JumpIfNot, 0, c, 0, 0);
                self.loops.push(Loop { head, breaks: vec![exit] });
                self.body(body, Dest::Nowhere)?;
                self.emit(Op::Jump, 0, 0, 0, head);
                for jump in self.loops.pop()?.breaks {
                    self.patch(jump);
                }
                Some(Out::Void)
            }
            MirStmt::Return(value) => {
                let value = value.as_ref()?;
                // Only a direct call is a tail call here, as in `exec_stmt_in`: the difference
                // is visible in the call depth.
                if let MirExprKind::Call { .. } = value.kind {
                    return self.expr(value, Dest::Tail);
                }
                let (ty, a) = self.operand(value, &[])?;
                self.return_(ty, a)
            }
            MirStmt::Break => {
                let jump = self.emit(Op::Jump, 0, 0, 0, 0);
                self.loops.last_mut()?.breaks.push(jump);
                Some(Out::Never)
            }
            MirStmt::Continue => {
                let head = self.loops.last()?.head;
                self.emit(Op::Jump, 0, 0, 0, head);
                Some(Out::Never)
            }
            MirStmt::NoGcBlock(body) => self.body(body, dest),
        }
    }

    fn return_(&mut self, ty: Ty, a: u32) -> Option<Out> {
        if ty != self.ret {
            return None;
        }
        self.emit(Op::Return, 0, a, 0, 0);
        Some(Out::Never)
    }

    fn if_(&mut self, cond: &MirExpr, then: &MirBody, else_: Option<&MirBody>, dest: Dest) -> Option<Out> {
        let (ty, c) = self.operand(cond, &[])?;
        if ty != Ty::Bool {
            return None;
        }
        let to_else = self.emit(Op::JumpIfNot, 0, c, 0, 0);
        let a = self.body(then, dest)?;
        let Some(else_) = else_ else {
            self.patch(to_else);
            return Some(a.join(Out::Void));
        };
        let to_end = (a != Out::Never).then(|| self.emit(Op::Jump, 0, 0, 0, 0));
        self.patch(to_else);
        let b = self.body(else_, dest)?;
        if let Some(jump) = to_end {
            self.patch(jump);
        }
        Some(a.join(b))
    }

    /// Lower `expr`. With `Dest::Reg`, a value is left in that register.
    fn expr(&mut self, expr: &MirExpr, dest: Dest) -> Option<Out> {
        match &expr.kind {
            MirExprKind::If { cond, then_body, else_body } => {
                self.if_(cond, then_body, else_body.as_ref(), dest)
            }
            MirExprKind::Block(body) => self.body(body, dest),
            MirExprKind::Assign { target, value } => {
                let MirExprKind::VarLocal { slot, .. } = target.kind else { return None };
                let known = (*self.types.get(slot as usize)?)?;
                // `Void` is the value of an assignment.
                (self.value(value, slot)? == known).then_some(Out::Void)
            }
            MirExprKind::Call { callee, args } => {
                let MirExprKind::Var(name) = &callee.kind else { return None };
                let &(func, params, ret) = self.sigs.get(name.as_str())?;
                if args.len() != params.len() {
                    return None;
                }
                let mut regs = Vec::with_capacity(args.len());
                for (i, (arg, want)) in args.iter().zip(params).enumerate() {
                    let later: Vec<&MirExpr> = args[i + 1..].iter().collect();
                    let (ty, reg) = self.operand(arg, &later)?;
                    if ty != *want {
                        return None;
                    }
                    regs.push(reg);
                }
                self.sites.push(Site { func, args: regs });
                let site = self.sites.len() as u32 - 1;
                match dest {
                    Dest::Tail => {
                        self.emit(Op::TailCall, 0, 0, 0, site);
                        (ret == self.ret).then_some(Out::Never)
                    }
                    Dest::Reg(d) => {
                        self.emit(Op::Call, d, 0, 0, site);
                        Some(Out::Value(ret))
                    }
                    Dest::Nowhere => {
                        let d = self.fresh();
                        self.emit(Op::Call, d, 0, 0, site);
                        Some(Out::Value(ret))
                    }
                }
            }
            _ => match dest {
                Dest::Tail => {
                    let (ty, a) = self.operand(expr, &[])?;
                    self.return_(ty, a)
                }
                Dest::Reg(d) => self.scalar(expr, d).map(Out::Value),
                Dest::Nowhere => self.operand(expr, &[]).map(|(ty, _)| Out::Value(ty)),
            },
        }
    }

    /// Lower `expr` into `d`; it must have a value.
    fn value(&mut self, expr: &MirExpr, d: u32) -> Option<Ty> {
        match self.expr(expr, Dest::Reg(d))? {
            Out::Value(ty) => Some(ty),
            _ => None,
        }
    }

    /// Lower `expr` to some register. A local is read in place, unless `later`, which runs before
    /// the value is used, assigns it.
    fn operand(&mut self, expr: &MirExpr, later: &[&MirExpr]) -> Option<(Ty, u32)> {
        if let MirExprKind::VarLocal { slot, .. } = expr.kind {
            if !later.iter().any(|e| assigns(e, slot)) {
                return Some(((*self.types.get(slot as usize)?)?, slot));
            }
        }
        let d = self.fresh();
        Some((self.value(expr, d)?, d))
    }

    /// Literals, locals and operators. `d` is written by the last instruction only, because the
    /// operands may read the local that `d` is.
    fn scalar(&mut self, expr: &MirExpr, d: u32) -> Option<Ty> {
        let (ty, bits) = match &expr.kind {
            MirExprKind::IntLit(v) => (Ty::I64, *v as u64),
            MirExprKind::FloatLit(v) => (Ty::F64, v.to_bits()),
            MirExprKind::BoolLit(v) => (Ty::Bool, *v as u64),
            MirExprKind::VarLocal { .. } => {
                let (ty, a) = self.operand(expr, &[])?;
                self.emit(Op::Copy, d, a, 0, 0);
                return Some(ty);
            }
            MirExprKind::Unary { op, operand } => {
                let (ty, a) = self.operand(operand, &[])?;
                let op = match (op, ty) {
                    (UnaryOp::Neg, Ty::I64) => Op::NegI,
                    (UnaryOp::Neg, Ty::F64) => Op::NegF,
                    (UnaryOp::Not, Ty::Bool) => Op::NotB,
                    (UnaryOp::BitNot, Ty::I64) => Op::NotI,
                    _ => return None,
                };
                self.emit(op, d, a, 0, 0);
                return Some(ty);
            }
            MirExprKind::Binary { op: op @ (BinOp::And | BinOp::Or), left, right } => {
                // The left value is written before the right side runs, so not into a local.
                let t = if self.is_slot(d) { self.fresh() } else { d };
                if self.value(left, t)? != Ty::Bool {
                    return None;
                }
                let skip = if *op == BinOp::And { Op::JumpIfNot } else { Op::JumpIf };
                let jump = self.emit(skip, 0, t, 0, 0);
                if self.value(right, t)? != Ty::Bool {
                    return None;
                }
                self.patch(jump);
                if t != d {
                    self.emit(Op::Copy, d, t, 0, 0);
                }
                return Some(Ty::Bool);
            }
            MirExprKind::Binary { op, left, right } => return self.binary(*op, left, right, d),
            _ => return None,
        };
        let x = self.consts.iter().position(|c| *c == bits).unwrap_or_else(|| {
            self.consts.push(bits);
            self.consts.len() - 1
        });
        self.emit(Op::Const, d, 0, 0, x as u32);
        Some(ty)
    }

    fn binary(&mut self, op: BinOp, left: &MirExpr, right: &MirExpr, d: u32) -> Option<Ty> {
        let (lt, mut a) = self.operand(left, &[right])?;
        let (rt, mut b) = self.operand(right, &[])?;
        if op == BinOp::Gt || op == BinOp::Ge {
            // `a > b` is `b < a`, also for NaN. Both operands have been evaluated.
            std::mem::swap(&mut a, &mut b);
        }
        let (op, ty) = match (lt, rt) {
            (Ty::I64, Ty::I64) => match op {
                BinOp::Add => (Op::AddI, Ty::I64),
                BinOp::Sub => (Op::SubI, Ty::I64),
                BinOp::Mul => (Op::MulI, Ty::I64),
                BinOp::Div => (Op::DivI, Ty::I64),
                BinOp::Mod => (Op::ModI, Ty::I64),
                BinOp::Pow => (Op::PowI, Ty::I64),
                BinOp::BitAnd => (Op::AndI, Ty::I64),
                BinOp::BitOr => (Op::OrI, Ty::I64),
                BinOp::BitXor => (Op::XorI, Ty::I64),
                BinOp::Shl => (Op::ShlI, Ty::I64),
                BinOp::Shr => (Op::ShrI, Ty::I64),
                BinOp::Eq => (Op::EqI, Ty::Bool),
                BinOp::Ne => (Op::NeI, Ty::Bool),
                BinOp::Lt | BinOp::Gt => (Op::LtI, Ty::Bool),
                BinOp::Le | BinOp::Ge => (Op::LeI, Ty::Bool),
                BinOp::And | BinOp::Or | BinOp::Match | BinOp::NotMatch => return None,
            },
            (Ty::Bool, Ty::Bool) => match op {
                BinOp::Eq => (Op::EqI, Ty::Bool),
                BinOp::Ne => (Op::NeI, Ty::Bool),
                _ => return None,
            },
            (Ty::Bool, _) | (_, Ty::Bool) => return None,
            // At least one is a float; the other is converted, as in the interpreter.
            _ => {
                let swapped = matches!(op, BinOp::Gt | BinOp::Ge);
                let (at, bt) = if swapped { (rt, lt) } else { (lt, rt) };
                for (ty, reg) in [(at, &mut a), (bt, &mut b)] {
                    if ty == Ty::I64 {
                        let t = self.fresh();
                        self.emit(Op::ToF64, t, *reg, 0, 0);
                        *reg = t;
                    }
                }
                match op {
                    BinOp::Add => (Op::AddF, Ty::F64),
                    BinOp::Sub => (Op::SubF, Ty::F64),
                    BinOp::Mul => (Op::MulF, Ty::F64),
                    BinOp::Div => (Op::DivF, Ty::F64),
                    BinOp::Mod => (Op::ModF, Ty::F64),
                    BinOp::Pow => (Op::PowF, Ty::F64),
                    BinOp::Eq => (Op::EqF, Ty::Bool),
                    BinOp::Ne => (Op::NeF, Ty::Bool),
                    BinOp::Lt | BinOp::Gt => (Op::LtF, Ty::Bool),
                    BinOp::Le | BinOp::Ge => (Op::LeF, Ty::Bool),
                    _ => return None,
                }
            }
        };
        self.emit(op, d, a, b, 0);
        Some(ty)
    }
}

/// Whether running `expr` may assign `slot`. Kinds that never qualify count as "yes".
fn assigns(expr: &MirExpr, slot: u32) -> bool {
    let body = |b: &MirBody| body_assigns(b, slot);
    match &expr.kind {
        MirExprKind::IntLit(_) | MirExprKind::FloatLit(_) | MirExprKind::BoolLit(_) => false,
        MirExprKind::Var(_) | MirExprKind::VarLocal { .. } => false,
        MirExprKind::Unary { operand, .. } => assigns(operand, slot),
        MirExprKind::Binary { left, right, .. } => assigns(left, slot) || assigns(right, slot),
        MirExprKind::Call { args, .. } => args.iter().any(|a| assigns(a, slot)),
        MirExprKind::Assign { target, value } => {
            !matches!(target.kind, MirExprKind::VarLocal { slot: s, .. } if s != slot) || assigns(value, slot)
        }
        MirExprKind::Block(b) => body(b),
        MirExprKind::If { cond, then_body, else_body } => {
            assigns(cond, slot) || body(then_body) || else_body.as_ref().is_some_and(body)
        }
        _ => true,
    }
}

fn body_assigns(body: &MirBody, slot: u32) -> bool {
    let nested = |b: &MirBody| body_assigns(b, slot);
    body.result.as_ref().is_some_and(|e| assigns(e, slot))
        || body.stmts.iter().any(|stmt| match stmt {
            MirStmt::Let { init, .. } => assigns(init, slot),
            MirStmt::Expr(e) => assigns(e, slot),
            MirStmt::If { cond, then_body, else_body } => {
                assigns(cond, slot) || nested(then_body) || else_body.as_ref().is_some_and(nested)
            }
            MirStmt::While { cond, body } => assigns(cond, slot) || nested(body),
            MirStmt::Return(e) => e.as_ref().is_some_and(|e| assigns(e, slot)),
            MirStmt::Break | MirStmt::Continue => false,
            MirStmt::NoGcBlock(b) => nested(b),
        })
}

// ---------------------------------------------------------------------------
// Live intervals
// ---------------------------------------------------------------------------

/// The live interval of each virtual register, or `None` for one that is never written.
///
/// Instruction `i` reads at `2 * i` and writes at `2 * i + 1` (see [`Interval`]). A register is live
/// where its value may still be read, along every path including the jump back in a loop, so a
/// value carried around a loop covers the whole loop. Parameters are written before position 0 and
/// are all live there.
///
/// Returns `None` if a register other than a parameter may be read before it is written.
fn live_intervals(
    code: &[Inst<u32>],
    sites: &[Site<u32>],
    params: usize,
    regs: usize,
) -> Option<Vec<Option<Interval>>> {
    let n = code.len();
    let reads = |i: usize| -> BTreeSet<u32> {
        let inst = &code[i];
        match inst.op {
            Op::Call | Op::TailCall => sites[inst.x as usize].args.iter().copied().collect(),
            op => [inst.a, inst.b][..op.reads()].iter().copied().collect(),
        }
    };
    // `live[i]`: registers live just before instruction `i`. Grow until nothing changes.
    let mut live: Vec<BTreeSet<u32>> = vec![BTreeSet::new(); n + 1];
    let after = |live: &[BTreeSet<u32>], i: usize| -> BTreeSet<u32> {
        let target = code[i].x as usize;
        match code[i].op {
            Op::Return | Op::TailCall => BTreeSet::new(),
            Op::Jump => live[target].clone(),
            Op::JumpIf | Op::JumpIfNot => &live[i + 1] | &live[target],
            _ => live[i + 1].clone(),
        }
    };
    let mut changed = true;
    while changed {
        changed = false;
        for i in (0..n).rev() {
            let mut now = after(&live, i);
            if code[i].op.writes() {
                now.remove(&code[i].d);
            }
            now.extend(reads(i));
            if now != live[i] {
                live[i] = now;
                changed = true;
            }
        }
    }
    if live[0].iter().any(|&r| r as usize >= params) {
        return None;
    }

    let mut intervals: Vec<Option<Interval>> = vec![None; regs];
    let mut at = |r: u32, position: u32| {
        let i = intervals[r as usize].get_or_insert(Interval { start: position, end: position });
        i.start = i.start.min(position);
        i.end = i.end.max(position);
    };
    for r in 0..params as u32 {
        at(r, 0);
    }
    for i in 0..n {
        let position = 2 * i as u32;
        for &r in &live[i] {
            at(r, position);
        }
        for r in after(&live, i) {
            at(r, position + 1);
        }
        if code[i].op.writes() {
            at(code[i].d, position + 1);
        }
    }
    Some(intervals)
}
