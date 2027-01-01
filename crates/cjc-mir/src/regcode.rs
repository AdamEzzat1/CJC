//! Typed register code (DAPP Phase 5, step 3; MIR types, step 4).
//!
//! A function is lowered from the MIR tree to a flat list of [`Inst`]s. A local or temporary that
//! is certainly an `i64`, `f64` or `bool` lives in a raw 64-bit register; anything else is a
//! `Value` in a register of a second set. Its inferred kind ([`crate::kinds`])
//! decides which, once for the whole function. An instruction on `Value`s does what the tree
//! interpreter's own function for it does.
//!
//! [`compile`] leaves out every function that uses something else (`match`, structs, methods,
//! globals, ...). It runs in the tree interpreter, which defines the semantics: this code must give
//! the same bits, the same errors and the same order of evaluation.
//!
//! Annotations are hardly enforced at run time (`cjc_types::declared`), so the caller must check that the actual arguments
//! have the kinds in [`Func::params`] before it runs the code.

use std::collections::BTreeMap;

use cjc_ast::{BinOp, UnaryOp};
use cjc_types::declared;

use crate::kinds::{accepts, Kind, ProgramKinds};
use crate::regalloc::{linear_scan, Interval, Loc};
use crate::{MirBody, MirExpr, MirExprKind, MirFunction, MirStmt};

/// Registers of each set in one window. A `u8` cannot name another one, so the executor needs no
/// check for the raw ones.
pub const REGISTERS: usize = 256;
/// Marks a virtual register that holds a `Value`.
const V: u32 = 1 << 31;
/// A longer function is left to the interpreter; it keeps the liveness analysis small.
const MAX_INSTS: usize = 10_000;

/// Builtins that `cjc_runtime::builtins::dispatch_builtin` handles alone.
const STATELESS: &[&str] = &[
    "abs", "as String", "as bool", "as f64", "as i64", "cos", "exp", "float", "for len", "int", "len", "ln", "log", "max", "min", "pow", "round", "sin", "sqrt", "tanh",
];

/// What a register holds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Ty {
    I64,
    F64,
    Bool,
    /// Any `Value`
    Val,
}

impl Ty {
    fn of(kind: Kind) -> Ty {
        match kind {
            Kind::Int => Ty::I64,
            Kind::Float => Ty::F64,
            Kind::Bool => Ty::Bool,
            _ => Ty::Val,
        }
    }

    pub fn raw(self) -> bool {
        self != Ty::Val
    }
}

/// A literal that is not raw.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Lit {
    Str(String),
    Na,
    Void,
}

/// What an instruction does. `d` is written; `a` and `b` are read; `x` is an index. `v` stands for
/// a register that holds a `Value`.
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
    /// `d = sites[x].func(..)`. The function is compiled, and the arguments need no check.
    Call,
    /// Return `sites[x].func(..)`, in the same window
    TailCall,
    /// Return `a`, which has the type `Func::ret`
    Return,

    /// `v = lits[x]`
    Lit,
    /// `v = a`
    BoxI, BoxF, BoxB, CopyV,
    /// `d = v`; the kind has been proved.
    UnboxI, UnboxF, UnboxB,
    /// `v = v op v`
    BinV(BinOp),
    // `v = op v`
    NegV, NotV, BitNotV,
    /// `v = v[b]`, `b` an `i64`
    Index,
    /// `d = v[b]`, `v` a tensor, `b` an `i64`, `d` an `f64`
    IndexF,
    /// `v = v[v]`
    IndexV,
    /// `d = v[sites[x].raw]`, an `f64`
    IndexMulti,
    /// `d = v`, one of several indices. It must be an `Int`.
    ToIndex,
    // Go to `x` if the condition `v` is false. It must be a `Bool`.
    IfNot, WhileNot,
    // Go to `x` if `v` alone decides `v && ..`, `v || ..`. It must be a `Bool` or `NA`.
    AndV, OrV,
    /// `v = [sites[x].values]`
    Array,
    /// `v = sites[x].name(..)`, whatever that is
    CallV,
    /// The same for a builtin in [`STATELESS`]
    Builtin,
    /// Return `sites[x].name(..)`, a function that is defined
    TailCallV,
    /// `d = sites[x].name(d, ..)`, a builtin that takes its arguments; the array is given away
    InPlace,
    /// `v = v.name(..)`, with the name and arguments in `sites[x]`. They are evaluated before the
    /// receiver.
    Method,
    /// `d = d.set(..)`, with the arguments in `sites[x]`. A tensor is written in place.
    Set,
    /// Drop the value in `d`
    Clear,
    /// An error if `v` is an `Int`. `sites[x].name` says what is declared to be a float.
    NotInt,
    /// Return `v`
    ReturnV,
}

// The executor reads one of these for each instruction it runs.
const _: () = assert!(std::mem::size_of::<Inst<u8>>() == 8);

impl Op {
    /// Control does not go on to the next instruction.
    fn ends(self) -> bool {
        matches!(self, Op::Jump | Op::TailCall | Op::TailCallV | Op::Return | Op::ReturnV)
    }

    fn jumps(self) -> bool {
        matches!(self, Op::Jump | Op::JumpIf | Op::JumpIfNot | Op::IfNot | Op::WhileNot | Op::AndV | Op::OrV)
    }

    fn writes(self) -> bool {
        !self.jumps() && !self.ends()
    }

    /// How many of `a`, `b` are read.
    fn reads(self) -> usize {
        use Op::*;
        match self {
            Const | Jump | Call | TailCall | Lit | Array | CallV | Builtin | TailCallV | InPlace => 0,
            Set | Clear => 0,
            Copy | ToF64 | NegI | NotI | NegF | NotB | JumpIf | JumpIfNot | Return => 1,
            BoxI | BoxF | BoxB | CopyV | UnboxI | UnboxF | UnboxB | NegV | NotV | BitNotV => 1,
            IndexMulti | ToIndex | IfNot | WhileNot | AndV | OrV | Method | ReturnV | NotInt => 1,
            _ => 2,
        }
    }

    fn has_site(self) -> bool {
        use Op::*;
        matches!(self, Call | TailCall | IndexMulti | Array | CallV | Builtin | TailCallV | InPlace | Method | Set | NotInt)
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

/// The callee and the arguments of one call, or the parts of an array or index.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Site<R> {
    pub name: String,
    /// For `Call` and `TailCall`: which compiled function.
    pub func: u32,
    /// The arguments in raw registers, in order.
    pub raw: Vec<R>,
    /// The arguments in `Value` registers, in order. The parameters that receive them are the
    /// first `Value` registers of the callee.
    pub values: Vec<R>,
}

/// A compiled function. Raw values are 64-bit patterns: `i64`, `f64::to_bits`, and 0 or 1 for
/// `bool`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Func {
    pub name: String,
    /// What each argument must be, or the call runs in the interpreter.
    pub params: Vec<Kind>,
    /// What holds each parameter. One that is also assigned something else is a `Value`, whatever
    /// its annotation says.
    pub param_types: Vec<Ty>,
    pub ret: Ty,
    pub code: Vec<Inst<u8>>,
    pub consts: Vec<u64>,
    pub lits: Vec<Lit>,
    pub sites: Vec<Site<u8>>,
    /// Where each raw argument goes when the function is entered.
    pub param_regs: Vec<u8>,
    /// Raw registers used: all are below this.
    pub frame: usize,
    /// `Value` registers below this are locals. The others are temporaries, which are read once.
    pub locals: usize,
    /// `Value` registers used.
    pub values: usize,
}

/// What the compiler must know about names.
pub struct Names<'a> {
    pub is_function: &'a dyn Fn(&str) -> bool,
    pub is_builtin: &'a dyn Fn(&str) -> bool,
    /// A builtin without state that may reuse an array it is given away.
    pub is_in_place: &'a dyn Fn(&str) -> bool,
}

/// What a caller must know about a function that is compiled.
struct Signature {
    params: Vec<Kind>,
    types: Vec<Ty>,
    ret: Ty,
    /// The function is declared to return a float, and nothing proves that it does. Whoever calls
    /// it directly checks the result, as `run_function` does for other calls.
    check: Option<String>,
}

/// Compile every function that qualifies. `Site::func` is an index into the result.
pub fn compile(functions: &[&MirFunction], kinds: &ProgramKinds, names: &Names) -> Vec<Func> {
    // Assume that every function qualifies whose signature does. Drop the ones that do not
    // compile, and lower again what calls them, because it cannot do so directly.
    let mut signatures: BTreeMap<&str, Signature> =
        functions.iter().filter_map(|f| Some((f.name.as_str(), signature(f, kinds)?))).collect();
    let mut done: BTreeMap<&str, Func> = BTreeMap::new();
    loop {
        let mut failed: Vec<&str> = Vec::new();
        for f in functions.iter().copied() {
            let name = f.name.as_str();
            if signatures.contains_key(name) && !done.contains_key(name) {
                match lower(f, kinds, names, &signatures) {
                    Some(func) => drop(done.insert(name, func)),
                    None => failed.push(name),
                }
            }
        }
        if failed.is_empty() {
            break;
        }
        for name in &failed {
            signatures.remove(name);
        }
        done.retain(|_, f| !f.direct_sites().any(|s| failed.contains(&s.name.as_str())));
    }
    let index: BTreeMap<String, u32> = done.keys().zip(0..).map(|(name, i)| (name.to_string(), i)).collect();
    let mut funcs: Vec<Func> = done.into_values().collect();
    for site in funcs.iter_mut().flat_map(Func::direct_sites_mut) {
        site.func = index[&site.name];
    }
    funcs
}

impl Func {
    fn direct_sites(&self) -> impl Iterator<Item = &Site<u8>> {
        self.sites.iter().filter(|s| s.func == DIRECT)
    }

    fn direct_sites_mut(&mut self) -> impl Iterator<Item = &mut Site<u8>> {
        self.sites.iter_mut().filter(|s| s.func == DIRECT)
    }
}

/// `Site::func` of a direct call until all functions have an index, and of any other site.
const DIRECT: u32 = u32::MAX;
const INDIRECT: u32 = u32::MAX - 1;

fn signature(f: &MirFunction, kinds: &ProgramKinds) -> Option<Signature> {
    let plain = f.type_params.is_empty()
        && f.decorators.is_empty()
        && f.name != "__main"
        && f.local_count as usize >= f.params.len()
        && f.params.iter().all(|p| p.default.is_none() && !p.is_variadic);
    let of = kinds.functions.get(&f.name).filter(|_| plain)?;
    let ret = Ty::of(kinds.result(&f.name));
    let declared = f.return_type.as_deref().and_then(declared::float_type).filter(|_| ret != Ty::F64);
    if declared.is_some() && ret == Ty::I64 {
        return None;
    }
    Some(Signature {
        params: of.params.clone(),
        types: (0..f.params.len() as u32).map(|slot| Ty::of(of.checked.get(slot))).collect(),
        ret,
        check: declared.map(|ty| declared::result(&f.name, ty)),
    })
}

fn lower(
    f: &MirFunction,
    kinds: &ProgramKinds,
    names: &Names,
    signatures: &BTreeMap<&str, Signature>,
) -> Option<Func> {
    let of = &kinds.functions.get(&f.name)?.checked;
    // Slot `i` is raw register `i`, or the next `Value` register.
    let mut locals = 0;
    let slots: Vec<(Ty, u32)> = (0..f.local_count)
        .map(|slot| match Ty::of(of.get(slot)) {
            Ty::Val => {
                locals += 1;
                (Ty::Val, V | (locals - 1))
            }
            ty => (ty, slot),
        })
        .collect();
    let sig = &signatures[f.name.as_str()];
    let mut lower = Lower {
        f,
        kinds,
        names,
        signatures,
        ret: sig.ret,
        check: sig.check.is_some(),
        slots,
        regs: f.local_count,
        temps: locals,
        values: locals,
        code: Vec::new(),
        consts: Vec::new(),
        lits: Vec::new(),
        sites: Vec::new(),
        loops: Vec::new(),
    };
    if lower.body(&f.body, Dest::Tail)? != Out::Never {
        // Falling off the end returns `Void`.
        lower.return_void()?;
    }
    let Lower { slots, regs, values, code, consts, lits, sites, .. } = lower;
    if code.len() > MAX_INSTS || values as usize > REGISTERS {
        return None;
    }
    let raw_params: Vec<u32> = slots[..f.params.len()].iter().filter(|s| s.0.raw()).map(|s| s.1).collect();
    let regs = regs as usize;
    let intervals = live_intervals(&code, &sites, &raw_params, regs)?;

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
    // There are at most `REGISTERS` values, so their numbers fit.
    let at = |r: u32| if r & V != 0 { (r & !V) as u8 } else { locs[r as usize] };
    let all = |regs: Vec<u32>| regs.into_iter().map(at).collect::<Vec<u8>>();
    Some(Func {
        name: f.name.clone(),
        params: sig.params.clone(),
        param_types: sig.types.clone(),
        ret: sig.ret,
        code: code.iter().map(|i| Inst { op: i.op, d: at(i.d), a: at(i.a), b: at(i.b), x: i.x }).collect(),
        consts,
        lits,
        param_regs: all(raw_params),
        sites: sites
            .into_iter()
            .map(|s| Site { name: s.name, func: s.func, raw: all(s.raw), values: all(s.values) })
            .collect(),
        frame,
        locals: locals as usize,
        values: values as usize,
    })
}

// ---------------------------------------------------------------------------
// Lowering. `None` means that the function does not qualify.
// ---------------------------------------------------------------------------

/// Where the value of an expression or a body goes.
#[derive(Clone, Copy)]
enum Dest {
    Nowhere,
    Reg(Ty, u32),
    /// It is the function's result.
    Tail,
}

/// What a body leaves in its destination.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Out {
    Value,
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
    f: &'a MirFunction,
    kinds: &'a ProgramKinds,
    names: &'a Names<'a>,
    signatures: &'a BTreeMap<&'a str, Signature>,
    ret: Ty,
    /// [`Signature::check`] is set.
    check: bool,
    /// The type and register of each slot.
    slots: Vec<(Ty, u32)>,
    /// The next free raw register.
    regs: u32,
    /// The next free `Value` register. Temporaries are given back after each statement.
    temps: u32,
    /// The most `Value` registers used at once.
    values: u32,
    code: Vec<Inst<u32>>,
    consts: Vec<u64>,
    lits: Vec<Lit>,
    sites: Vec<Site<u32>>,
    loops: Vec<Loop>,
}

/// What a call by name runs.
enum Callee<'a> {
    /// A compiled function whose arguments need no check.
    Direct(&'a Signature),
    /// Another function, or a call that must be checked when it runs.
    Function,
    Builtin,
    /// A variable that holds a function, a builtin with state, or an error.
    Other,
}

impl<'a> Lower<'a> {
    fn kind(&self, e: &MirExpr) -> Kind {
        self.kinds.of_expr(&self.f.name, true, e)
    }

    fn ty(&self, e: &MirExpr) -> Ty {
        Ty::of(self.kind(e))
    }

    fn slot(&self, slot: u32) -> Option<(Ty, u32)> {
        self.slots.get(slot as usize).copied()
    }

    fn is_slot(&self, reg: u32) -> bool {
        (reg as usize) < self.slots.len()
    }

    fn fresh(&mut self, ty: Ty) -> u32 {
        if ty.raw() {
            self.regs += 1;
            self.regs - 1
        } else {
            self.temp()
        }
    }

    fn temp(&mut self) -> u32 {
        self.temps += 1;
        self.values = self.values.max(self.temps);
        V | (self.temps - 1)
    }

    fn emit(&mut self, op: Op, d: u32, a: u32, b: u32, x: u32) -> usize {
        self.code.push(Inst { op, d, a, b, x });
        self.code.len() - 1
    }

    fn lit(&mut self, d: u32, lit: Lit) {
        self.lits.push(lit);
        self.emit(Op::Lit, d, 0, 0, self.lits.len() as u32 - 1);
    }

    fn site(&mut self, site: Site<u32>) -> u32 {
        self.sites.push(site);
        self.sites.len() as u32 - 1
    }

    fn here(&self) -> u32 {
        self.code.len() as u32
    }

    fn patch(&mut self, jump: usize) {
        self.code[jump].x = self.here();
    }

    fn body(&mut self, body: &MirBody, dest: Dest) -> Option<Out> {
        let mut last = Out::Void;
        let n = body.stmts.len();
        let mut ends = false;
        for (i, stmt) in body.stmts.iter().enumerate() {
            // Without a result expression, the value of a body is that of its last statement.
            let is_result = body.result.is_none() && i + 1 == n;
            let temps = self.temps;
            last = self.stmt(stmt, if is_result { dest } else { Dest::Nowhere })?;
            self.temps = temps;
            ends |= last == Out::Never;
        }
        if let Some(result) = &body.result {
            last = self.expr(result, dest)?;
        }
        Some(if ends { Out::Never } else { last })
    }

    fn stmt(&mut self, stmt: &MirStmt, dest: Dest) -> Option<Out> {
        match stmt {
            // `alloc_hint` does not matter: escape analysis knows no types, and a `Value` holds
            // its memory by itself.
            MirStmt::Let { init, slot, .. } => {
                let (ty, d) = self.slot((*slot)?)?;
                self.value(init, ty, d)?;
                Some(Out::Void)
            }
            // The value of an expression statement is `Void`, whatever the expression gives.
            MirStmt::Expr(expr) => match self.expr(expr, Dest::Nowhere)? {
                Out::Never => Some(Out::Never),
                _ => Some(Out::Void),
            },
            MirStmt::If { cond, then_body, else_body } => self.if_(cond, then_body, else_body.as_ref(), dest),
            MirStmt::While { cond, body } => {
                let head = self.here();
                let exit = self.unless(cond, Op::WhileNot)?;
                self.loops.push(Loop { head, breaks: vec![exit] });
                self.body(body, Dest::Nowhere)?;
                self.emit(Op::Jump, 0, 0, 0, head);
                for jump in self.loops.pop()?.breaks {
                    self.patch(jump);
                }
                Some(Out::Void)
            }
            MirStmt::Return(None) => self.return_void(),
            MirStmt::Return(Some(value)) => {
                // Only a direct call is a tail call here, as in `exec_stmt_in`: the difference
                // is visible in the call depth.
                if let MirExprKind::Call { .. } = value.kind {
                    return self.expr(value, Dest::Tail);
                }
                self.return_(value)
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

    fn return_(&mut self, value: &MirExpr) -> Option<Out> {
        let (ty, mut a) = self.operand(value, &[])?;
        if ty != self.ret {
            let d = self.fresh(self.ret);
            self.copy(self.ret, d, ty, a)?;
            a = d;
        }
        self.emit(if self.ret.raw() { Op::Return } else { Op::ReturnV }, 0, a, 0, 0);
        Some(Out::Never)
    }

    fn return_void(&mut self) -> Option<Out> {
        if self.ret.raw() {
            return None;
        }
        let v = self.temp();
        self.lit(v, Lit::Void);
        self.emit(Op::ReturnV, 0, v, 0, 0);
        Some(Out::Never)
    }

    /// Jump if `cond` is false; the target is patched later. `checked` is for a condition that may
    /// be something else than a `Bool`.
    fn unless(&mut self, cond: &MirExpr, checked: Op) -> Option<usize> {
        let (ty, c) = self.operand(cond, &[])?;
        match ty {
            Ty::Bool => Some(self.emit(Op::JumpIfNot, 0, c, 0, 0)),
            Ty::Val => Some(self.emit(checked, 0, c, 0, 0)),
            _ => None,
        }
    }

    fn if_(&mut self, cond: &MirExpr, then: &MirBody, else_: Option<&MirBody>, dest: Dest) -> Option<Out> {
        let to_else = self.unless(cond, Op::IfNot)?;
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
        match (&expr.kind, dest) {
            (MirExprKind::If { cond, then_body, else_body }, _) => {
                self.if_(cond, then_body, else_body.as_ref(), dest)
            }
            (MirExprKind::Block(body), _) => self.body(body, dest),
            (MirExprKind::DeclaredFloat { operand, what, .. }, Dest::Reg(ty, d)) => match self.kind(operand) {
                // This fails whenever it runs. The interpreter reports it.
                Kind::Int => None,
                Kind::Unknown => {
                    self.value(operand, ty, d)?;
                    self.not_int(d, what);
                    Some(Out::Value)
                }
                _ => self.expr(operand, dest),
            },
            (MirExprKind::Assign { target, value }, _) => {
                let MirExprKind::VarLocal { slot, .. } = target.kind else { return None };
                let (ty, d) = self.slot(slot)?;
                if !self.in_place(slot, value)? {
                    self.value(value, ty, d)?;
                }
                // `Void` is the value of an assignment.
                Some(Out::Void)
            }
            (MirExprKind::Call { callee, args }, Dest::Tail) => {
                let MirExprKind::Var(name) = &callee.kind else { return self.return_(expr) };
                let (op, site) = match self.callee(name, args) {
                    // Whoever checks the result of this function checks that of the callee too.
                    Callee::Direct(sig) if sig.ret == self.ret && (sig.check.is_none() || self.check) => (Op::TailCall, self.direct(name, sig, args)?),
                    Callee::Direct(_) | Callee::Function => (Op::TailCallV, self.indirect(name, args)?),
                    Callee::Builtin | Callee::Other => return self.return_(expr),
                };
                self.emit(op, 0, 0, 0, site);
                Some(Out::Never)
            }
            (_, Dest::Tail) => self.return_(expr),
            (_, Dest::Reg(ty, d)) => {
                self.leaf(expr, ty, d)?;
                Some(Out::Value)
            }
            (_, Dest::Nowhere) => {
                let (ty, r) = self.operand(expr, &[])?;
                if ty == Ty::Val && !matches!(expr.kind, MirExprKind::VarLocal { .. }) {
                    // A temporary that keeps an array would make the next `array_push` copy it.
                    self.emit(Op::Clear, r, 0, 0, 0);
                }
                Some(Out::Value)
            }
        }
    }

    /// `x = array_push(x, e)`, or another builtin that may reuse the array, or `x = x.set(..)`.
    /// `false`: it is something else.
    fn in_place(&mut self, slot: u32, value: &MirExpr) -> Option<bool> {
        let MirExprKind::Call { callee, args } = &value.kind else { return Some(false) };
        let is_x = |e: &MirExpr| matches!(e.kind, MirExprKind::VarLocal { slot: s, .. } if s == slot);
        if let MirExprKind::Field { object, name } = &callee.kind {
            let (ty, d) = self.slot(slot)?;
            if name != "set" || !is_x(object) || ty.raw() || self.is_name(object, name) {
                return Some(false);
            }
            // `x` is read after the arguments, which may assign it.
            let site = self.indirect(name, args)?;
            self.emit(Op::Set, d, 0, 0, site);
            return Some(true);
        }
        let MirExprKind::Var(name) = &callee.kind else { return Some(false) };
        let Some((first, rest)) = args.split_first() else { return Some(false) };
        if !(self.names.is_in_place)(name) || (self.names.is_function)(name) || !is_x(first) {
            return Some(false);
        }
        // Given away, `x` cannot be read or changed by another argument.
        let (ty, d) = self.slot(slot)?;
        if ty.raw() || rest.iter().any(|e| is_x(e) || assigns(e, slot)) {
            return Some(false);
        }
        let site = self.indirect(name, rest)?;
        self.emit(Op::InPlace, d, 0, 0, site);
        Some(true)
    }

    fn not_int(&mut self, v: u32, what: &str) {
        debug_assert!(v & V != 0);
        let site = self.site(Site { name: what.to_string(), func: INDIRECT, raw: Vec::new(), values: Vec::new() });
        self.emit(Op::NotInt, v, v, 0, site);
    }

    /// Lower `expr` into `d`; it must have a value.
    fn value(&mut self, expr: &MirExpr, ty: Ty, d: u32) -> Option<()> {
        (self.expr(expr, Dest::Reg(ty, d))? == Out::Value).then_some(())
    }

    /// Lower `expr` to some register. A local is read in place, unless `later`, which runs before
    /// the value is used, assigns it.
    fn operand(&mut self, expr: &MirExpr, later: &[&MirExpr]) -> Option<(Ty, u32)> {
        if let MirExprKind::VarLocal { slot, .. } = expr.kind {
            if !later.iter().any(|e| assigns(e, slot)) {
                return self.slot(slot);
            }
        }
        let ty = self.ty(expr);
        let d = self.fresh(ty);
        self.value(expr, ty, d)?;
        Some((ty, d))
    }

    /// The same, as a `Value`.
    fn operand_v(&mut self, expr: &MirExpr, later: &[&MirExpr]) -> Option<u32> {
        let (ty, r) = self.operand(expr, later)?;
        if !ty.raw() {
            return Some(r);
        }
        let v = self.temp();
        self.copy(Ty::Val, v, ty, r)?;
        Some(v)
    }

    /// Whether `x.m`, where `x` is a variable or type, is the name of a function or builtin. Such a
    /// name wins over the method `m` of the value in `x`.
    fn is_name(&self, object: &MirExpr, method: &str) -> bool {
        let (MirExprKind::Var(owner) | MirExprKind::VarLocal { name: owner, .. }) = &object.kind else {
            return false;
        };
        let name = format!("{owner}.{method}");
        (self.names.is_builtin)(&name) || (self.names.is_function)(&name)
    }

    fn callee(&self, name: &str, args: &[MirExpr]) -> Callee<'a> {
        if (self.names.is_function)(name) {
            let sig = self.signatures.get(name).filter(|sig| {
                accepts(&sig.params, &args.iter().map(|a| self.kind(a)).collect::<Vec<_>>())
            });
            return sig.map_or(Callee::Function, Callee::Direct);
        }
        let stateless = STATELESS.contains(&name) && (self.names.is_builtin)(name);
        if stateless { Callee::Builtin } else { Callee::Other }
    }

    /// The site of a call that goes straight to compiled code: each argument in a register of the
    /// type that the parameter has.
    fn direct(&mut self, name: &str, sig: &Signature, args: &[MirExpr]) -> Option<u32> {
        let (mut raw, mut values) = (Vec::new(), Vec::new());
        for (i, (arg, want)) in args.iter().zip(&sig.types).enumerate() {
            let later: Vec<&MirExpr> = args[i + 1..].iter().collect();
            if want.raw() {
                let (ty, r) = self.operand(arg, &later)?;
                if ty != *want {
                    return None;
                }
                raw.push(r);
            } else {
                values.push(self.operand_v(arg, &later)?);
            }
        }
        Some(self.site(Site { name: name.to_string(), func: DIRECT, raw, values }))
    }

    /// The site of any other call, or the items of an array: all are `Value`s. They are cloned or
    /// moved out of their registers when all have been evaluated.
    fn indirect(&mut self, name: &str, args: &[MirExpr]) -> Option<u32> {
        self.indirect_before(name, args, &[])
    }

    /// The same, if `later` also runs before the arguments are used.
    fn indirect_before(&mut self, name: &str, args: &[MirExpr], later: &[&MirExpr]) -> Option<u32> {
        let values = (0..args.len())
            .map(|i| self.operand_v(&args[i], &args[i + 1..].iter().chain(later.iter().copied()).collect::<Vec<_>>()))
            .collect::<Option<_>>()?;
        Some(self.site(Site { name: name.to_string(), func: INDIRECT, raw: Vec::new(), values }))
    }

    /// `d = a`
    fn copy(&mut self, dt: Ty, d: u32, at: Ty, a: u32) -> Option<()> {
        let op = match (dt, at) {
            (Ty::Val, Ty::Val) => Op::CopyV,
            (Ty::Val, Ty::I64) => Op::BoxI,
            (Ty::Val, Ty::F64) => Op::BoxF,
            (Ty::Val, Ty::Bool) => Op::BoxB,
            (Ty::I64, Ty::Val) => Op::UnboxI,
            (Ty::F64, Ty::Val) => Op::UnboxF,
            (Ty::Bool, Ty::Val) => Op::UnboxB,
            (x, y) if x == y => Op::Copy,
            _ => return None,
        };
        self.emit(op, d, a, 0, 0);
        Some(())
    }

    /// Anything but control flow and assignments. `d` is written by the last instruction only,
    /// because the operands may read the local that `d` is.
    fn leaf(&mut self, expr: &MirExpr, dt: Ty, d: u32) -> Option<()> {
        if let MirExprKind::VarLocal { slot, .. } = expr.kind {
            let (ty, a) = self.slot(slot)?;
            return self.copy(dt, d, ty, a);
        }
        let ty = self.produces(expr);
        if ty == dt {
            return self.compute(expr, ty, d);
        }
        let t = self.fresh(ty);
        self.compute(expr, ty, t)?;
        self.copy(dt, d, ty, t)
    }

    /// The type that [`Self::compute`] gives. It may be `Val` although the kind is known.
    fn produces(&self, expr: &MirExpr) -> Ty {
        let raw = |e: &MirExpr| self.ty(e).raw();
        match &expr.kind {
            MirExprKind::Binary { left, right, .. } if raw(left) && raw(right) => self.ty(expr),
            MirExprKind::Unary { operand, .. } if raw(operand) => self.ty(expr),
            MirExprKind::IntLit(_) | MirExprKind::FloatLit(_) | MirExprKind::BoolLit(_) => self.ty(expr),
            MirExprKind::MultiIndex { .. } => Ty::F64,
            MirExprKind::Index { object, index } if self.kind(object) == Kind::Tensor => {
                if self.ty(index) == Ty::I64 { Ty::F64 } else { Ty::Val }
            }
            MirExprKind::Call { callee, args } => match &callee.kind {
                MirExprKind::Var(name) => match self.callee(name, args) {
                    Callee::Direct(sig) => sig.ret,
                    _ => Ty::Val,
                },
                _ => Ty::Val,
            },
            _ => Ty::Val,
        }
    }

    /// Lower `expr` into `d`, which has the type `ty` that [`Self::produces`] says.
    fn compute(&mut self, expr: &MirExpr, ty: Ty, d: u32) -> Option<()> {
        let bits = match &expr.kind {
            MirExprKind::IntLit(v) => *v as u64,
            MirExprKind::FloatLit(v) => v.to_bits(),
            MirExprKind::BoolLit(v) => *v as u64,
            MirExprKind::StringLit(s) => {
                self.lit(d, Lit::Str(s.clone()));
                return Some(());
            }
            MirExprKind::NaLit => {
                self.lit(d, Lit::Na);
                return Some(());
            }
            MirExprKind::Unary { op, operand } => {
                let (at, a) = self.operand(operand, &[])?;
                let op = match (op, at) {
                    (UnaryOp::Neg, Ty::Val) => Op::NegV,
                    (UnaryOp::Not, Ty::Val) => Op::NotV,
                    (UnaryOp::BitNot, Ty::Val) => Op::BitNotV,
                    (UnaryOp::Neg, Ty::I64) => Op::NegI,
                    (UnaryOp::Neg, Ty::F64) => Op::NegF,
                    (UnaryOp::Not, Ty::Bool) => Op::NotB,
                    (UnaryOp::BitNot, Ty::I64) => Op::NotI,
                    _ => return None,
                };
                self.emit(op, d, a, 0, 0);
                return Some(());
            }
            MirExprKind::Binary { op: op @ (BinOp::And | BinOp::Or), left, right } => {
                if ty != Ty::Bool {
                    let test = if *op == BinOp::And { Op::AndV } else { Op::OrV };
                    let t = self.temp();
                    self.value(left, Ty::Val, t)?;
                    let decided = self.emit(test, 0, t, 0, 0);
                    self.value(right, Ty::Val, t)?;
                    // Only checks the right side: both ways lead to the next instruction.
                    let check = self.emit(test, 0, t, 0, 0);
                    self.patch(decided);
                    self.patch(check);
                    return self.copy(Ty::Val, d, Ty::Val, t);
                }
                // The left value is written before the right side runs, so not into a local.
                let t = if self.is_slot(d) { self.fresh(Ty::Bool) } else { d };
                self.value(left, Ty::Bool, t)?;
                let skip = if *op == BinOp::And { Op::JumpIfNot } else { Op::JumpIf };
                let jump = self.emit(skip, 0, t, 0, 0);
                self.value(right, Ty::Bool, t)?;
                self.patch(jump);
                if t != d {
                    self.emit(Op::Copy, d, t, 0, 0);
                }
                return Some(());
            }
            MirExprKind::Binary { op: BinOp::Match | BinOp::NotMatch, .. } => return None,
            MirExprKind::Binary { op, left, right } => {
                if ty.raw() {
                    return (self.binary(*op, left, right, d)? == ty).then_some(());
                }
                let a = self.operand_v(left, &[right])?;
                let b = self.operand_v(right, &[])?;
                self.emit(Op::BinV(*op), d, a, b, 0);
                return Some(());
            }
            MirExprKind::Index { object, index } => {
                let a = self.operand_v(object, &[index])?;
                let (it, b) = self.operand(index, &[])?;
                let op = match it {
                    Ty::I64 if ty == Ty::F64 => Op::IndexF,
                    Ty::I64 => Op::Index,
                    Ty::Val => Op::IndexV,
                    _ => return None,
                };
                self.emit(op, d, a, b, 0);
                return Some(());
            }
            MirExprKind::MultiIndex { object, indices } => {
                let later: Vec<&MirExpr> = indices.iter().collect();
                let a = self.operand_v(object, &later)?;
                let mut raw = Vec::new();
                for (i, e) in indices.iter().enumerate() {
                    let (it, r) = self.operand(e, &later[i + 1..])?;
                    raw.push(match it {
                        Ty::I64 => r,
                        // It is checked before the next index is evaluated.
                        Ty::Val => {
                            let d = self.fresh(Ty::I64);
                            self.emit(Op::ToIndex, d, r, 0, 0);
                            d
                        }
                        _ => return None,
                    });
                }
                let site = self.site(Site { name: String::new(), func: INDIRECT, raw, values: Vec::new() });
                self.emit(Op::IndexMulti, d, a, 0, site);
                return Some(());
            }
            MirExprKind::ArrayLit(items) => {
                let site = self.indirect("", items)?;
                self.emit(Op::Array, d, 0, 0, site);
                return Some(());
            }
            MirExprKind::Call { callee, args } => {
                let (op, site) = match &callee.kind {
                    MirExprKind::Var(name) => match self.callee(name, args) {
                        Callee::Direct(sig) => {
                            let site = self.direct(name, sig, args)?;
                            self.emit(Op::Call, d, 0, 0, site);
                            if let Some(what) = &sig.check {
                                self.not_int(d, what);
                            }
                            return Some(());
                        }
                        Callee::Builtin => (Op::Builtin, self.indirect(name, args)?),
                        Callee::Function | Callee::Other => (Op::CallV, self.indirect(name, args)?),
                    },
                    MirExprKind::Field { object, name } => match &object.kind {
                        // `Tensor.zeros(..)`
                        MirExprKind::Var(owner) if self.is_name(object, name) => {
                            (Op::CallV, self.indirect(&format!("{owner}.{name}"), args)?)
                        }
                        // A global, or a local whose name is that of a type.
                        MirExprKind::Var(_) => return None,
                        _ if self.is_name(object, name) => return None,
                        _ => {
                            let site = self.indirect_before(name, args, &[object])?;
                            let receiver = self.operand_v(object, &[])?;
                            self.emit(Op::Method, d, receiver, 0, site);
                            return Some(());
                        }
                    },
                    _ => return None,
                };
                self.emit(op, d, 0, 0, site);
                return Some(());
            }
            _ => return None,
        };
        let x = self.consts.iter().position(|c| *c == bits).unwrap_or_else(|| {
            self.consts.push(bits);
            self.consts.len() - 1
        });
        self.emit(Op::Const, d, 0, 0, x as u32);
        Some(())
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
            (Ty::Bool | Ty::Val, _) | (_, Ty::Bool | Ty::Val) => return None,
            // At least one is a float; the other is converted, as in the interpreter.
            _ => {
                let swapped = matches!(op, BinOp::Gt | BinOp::Ge);
                let (at, bt) = if swapped { (rt, lt) } else { (lt, rt) };
                for (ty, reg) in [(at, &mut a), (bt, &mut b)] {
                    if ty == Ty::I64 {
                        let t = self.fresh(Ty::F64);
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
        MirExprKind::Unary { operand, .. } | MirExprKind::DeclaredFloat { operand, .. } => assigns(operand, slot),
        MirExprKind::Binary { left, right, .. } => assigns(left, slot) || assigns(right, slot),
        MirExprKind::Call { callee, args } => assigns(callee, slot) || args.iter().any(|a| assigns(a, slot)),
        MirExprKind::Assign { target, value } => {
            !matches!(target.kind, MirExprKind::VarLocal { slot: s, .. } if s != slot) || assigns(value, slot)
        }
        MirExprKind::StringLit(_) | MirExprKind::NaLit => false,
        MirExprKind::Field { object, .. } => assigns(object, slot),
        MirExprKind::Index { object, index } => assigns(object, slot) || assigns(index, slot),
        MirExprKind::MultiIndex { object, indices } => {
            assigns(object, slot) || indices.iter().any(|e| assigns(e, slot))
        }
        MirExprKind::ArrayLit(items) => items.iter().any(|e| assigns(e, slot)),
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

/// A set of registers.
#[derive(Clone, PartialEq, Eq)]
struct Bits(Vec<u64>);

impl Bits {
    fn new(regs: usize) -> Bits {
        Bits(vec![0; regs.div_ceil(64)])
    }

    fn has(&self, r: u32) -> bool {
        self.0[r as usize / 64] >> (r % 64) & 1 != 0
    }

    fn set(&mut self, r: u32, on: bool) {
        let word = &mut self.0[r as usize / 64];
        *word = *word & !(1 << (r % 64)) | (on as u64) << (r % 64);
    }

    /// Call `f` for each register that is in one of the two sets only.
    fn differences(&self, other: &Bits, mut f: impl FnMut(u32)) {
        for (i, (a, b)) in self.0.iter().zip(&other.0).enumerate() {
            let mut rest = a ^ b;
            while rest != 0 {
                f(i as u32 * 64 + rest.trailing_zeros());
                rest &= rest - 1;
            }
        }
    }
}

/// The raw registers that an instruction reads.
fn reads<'a>(inst: &'a Inst<u32>, sites: &'a [Site<u32>]) -> impl Iterator<Item = u32> + 'a {
    let site: &[u32] = if inst.op.has_site() { &sites[inst.x as usize].raw } else { &[] };
    [inst.a, inst.b].into_iter().take(inst.op.reads()).chain(site.iter().copied()).filter(|r| r & V == 0)
}

/// The raw register that an instruction writes.
fn written(inst: &Inst<u32>) -> Option<u32> {
    (inst.op.writes() && inst.d & V == 0).then_some(inst.d)
}

/// The live interval of each raw virtual register, or `None` for one that is never written.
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
    params: &[u32],
    regs: usize,
) -> Option<Vec<Option<Interval>>> {
    // What is live just before each instruction that a jump goes to.
    let mut at_target: BTreeMap<u32, Bits> =
        code.iter().filter(|i| i.op.jumps()).map(|i| (i.x, Bits::new(regs))).collect();
    // Walk backwards, until the jumps back find what the walk has seen at the top of their loop.
    // `see(i, live, next)`: `live` just after instruction `i`, `next` just before `i + 1`.
    let mut walk = |see: &mut dyn FnMut(usize, &Bits, &Bits)| {
        let mut changed = false;
        let mut live = Bits::new(regs);
        for (i, inst) in code.iter().enumerate().rev() {
            if inst.op.ends() || inst.op.jumps() {
                let next = live.clone();
                if inst.op.ends() {
                    live.0.fill(0);
                }
                if inst.op.jumps() {
                    let target = &at_target[&inst.x];
                    live.0.iter_mut().zip(&target.0).for_each(|(a, b)| *a |= b);
                }
                see(i, &live, &next);
            }
            if let Some(d) = written(inst) {
                live.set(d, false);
            }
            reads(inst, sites).for_each(|r| live.set(r, true));
            if let Some(target) = at_target.get_mut(&(i as u32)) {
                changed |= *target != live;
                target.clone_from(&live);
            }
        }
        (changed, live)
    };
    while walk(&mut |_, _, _| {}).0 {}

    let mut intervals: Vec<Option<Interval>> = vec![None; regs];
    let mut at = |r: u32, position: u32| {
        let i = intervals[r as usize].get_or_insert(Interval { start: position, end: position });
        i.start = i.start.min(position);
        i.end = i.end.max(position);
    };
    params.iter().for_each(|&r| at(r, 0));
    // An interval goes from the first to the last position of a register, so only the places count
    // where it becomes live or stops being so: a read, a write, or a jump between other places.
    for (i, inst) in code.iter().enumerate() {
        let position = 2 * i as u32;
        reads(inst, sites).for_each(|r| at(r, position));
        written(inst).into_iter().for_each(|r| at(r, position + 1));
    }
    let (_, first) = walk(&mut |i, live, next| {
        live.differences(next, |r| at(r, 2 * i as u32 + if live.has(r) { 1 } else { 2 }));
    });
    let mut early = false;
    first.differences(&Bits::new(regs), |r| early |= !params.contains(&r));
    (!early).then_some(intervals)
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use super::*;

    /// The definition of [`live_intervals`], one set of registers for each position.
    fn simple(code: &[Inst<u32>], sites: &[Site<u32>], params: &[u32], regs: usize) -> Option<Vec<Option<Interval>>> {
        let n = code.len();
        let mut live: Vec<BTreeSet<u32>> = vec![BTreeSet::new(); n + 1];
        let after = |live: &[BTreeSet<u32>], i: usize| {
            let mut set = if code[i].op.ends() { BTreeSet::new() } else { live[i + 1].clone() };
            if code[i].op.jumps() {
                set.extend(&live[code[i].x as usize]);
            }
            set
        };
        loop {
            let before = live.clone();
            for i in (0..n).rev() {
                live[i] = after(&live, i);
                written(&code[i]).map(|d| live[i].remove(&d));
                live[i].extend(reads(&code[i], sites));
            }
            if live == before {
                break;
            }
        }
        if live[0].iter().any(|r| !params.contains(r)) {
            return None;
        }
        let mut positions: Vec<BTreeSet<u32>> = vec![BTreeSet::new(); regs];
        params.iter().for_each(|&r| drop(positions[r as usize].insert(0)));
        for i in 0..n {
            let at = 2 * i as u32;
            live[i].iter().for_each(|&r| drop(positions[r as usize].insert(at)));
            after(&live, i).into_iter().chain(written(&code[i])).for_each(|r| drop(positions[r as usize].insert(at + 1)));
        }
        Some(positions.iter().map(|p| Some(Interval { start: *p.first()?, end: *p.last()? })).collect())
    }

    #[test]
    fn live_intervals_of_random_code() {
        let mut state = 7u64;
        let mut below = |n: usize| {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (state >> 33) as usize % n
        };
        let (mut some, mut none) = (0, 0);
        for round in 0..4000 {
            let n = 1 + below(24);
            // Also more than one word of registers.
            let regs = if round % 4 == 0 { 70 } else { 1 + below(6) };
            let params: Vec<u32> = (0..below(regs + 1) as u32).collect();
            let mut sites = Vec::new();
            let mut code: Vec<Inst<u32>> = (0..n)
                .map(|_| {
                    let (d, a, b) = (below(regs) as u32, below(regs) as u32, below(regs) as u32);
                    let op = [Op::AddI, Op::AddI, Op::Copy, Op::Const, Op::Call, Op::BoxI, Op::Jump, Op::JumpIf, Op::JumpIfNot, Op::IfNot, Op::Return];
                    let op = op[below(op.len())];
                    let x = match op {
                        Op::Call => {
                            let raw = (0..below(4)).map(|_| below(regs) as u32).collect();
                            sites.push(Site { name: String::new(), func: 0, raw, values: vec![V] });
                            sites.len() - 1
                        }
                        _ => below(n),
                    };
                    match op {
                        Op::BoxI => Inst { op, d: V | d, a, b: 0, x: 0 },
                        Op::IfNot => Inst { op, d: 0, a: V | a, b: 0, x: x as u32 },
                        _ => Inst { op, d, a, b, x: x as u32 },
                    }
                })
                .collect();
            code.push(Inst { op: Op::Return, d: 0, a: 0, b: 0, x: 0 });
            let want = simple(&code, &sites, &params, regs);
            assert_eq!(live_intervals(&code, &sites, &params, regs), want, "{params:?} {code:#?} {sites:?}");
            if want.is_some() { some += 1 } else { none += 1 }
        }
        assert!(some > 500 && none > 500, "{some} {none}");
    }
}
