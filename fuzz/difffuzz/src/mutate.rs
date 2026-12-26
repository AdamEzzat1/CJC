//! Edits of typed programs. A child is one or more edits of a program and a [`repair`], so it
//! is well typed, well scoped and within the generator's limits, like a generated program.

use std::collections::BTreeMap;

use crate::ast::{Expr, Form, Func, Op, Program, Stmt, Ty};
use crate::gen::{concats_in, Gen, Place, CONCAT_BUDGET, MAX_BLOCK_DEPTH, NODE_BUDGET};
use crate::rng::Rng;

type Scope = Vec<(String, Ty)>;

/// Expression nodes per child.
const MAX_NODES: usize = NODE_BUDGET + 80;
/// Statements that run per child, counting every pass of a loop.
const MAX_STEPS: usize = 400;

/// Edits per child. A generated program tests about a hundred new expressions and an edit a few, so
/// with one to three edits per child the search found less than the generator (journal 0073).
const EDITS: [usize; 4] = [8, 16, 24, 32];

/// Edits of `a`, which may take parts of `b`. `None` if the result is too large.
pub fn child(a: &Program, b: &Program, rng: &mut Rng, avoid_gaps: bool) -> Option<Program> {
    let mut p = a.clone();
    for _ in 0..*rng.pick(&EDITS) {
        edit(&mut p, b, rng, avoid_gaps);
    }
    repair(&mut p, rng, avoid_gaps);
    show(&mut p, rng);
    p.schedule_seed = rng.next();
    fits(&p).then_some(p)
}

fn edit(p: &mut Program, b: &Program, rng: &mut Rng, avoid_gaps: bool) {
    let next = next_name(p);
    let inits = inits(&p.body);
    let helpers = p.helpers.clone();
    let concats = concats(p);
    let place = |scope: &Scope, loops: usize, inits: &[Expr]| {
        // The borrow of `inits` ends with the generator's construction.
        (scope.clone(), loops, inits.to_vec())
    };
    let make = |rng: &mut Rng, (scope, loops, inits): (Scope, usize, Vec<Expr>)| {
        let at = Place { helpers: &helpers, scope: &scope, inits: &inits, loops, next_name: next, concats };
        Gen::at(rng, &at, avoid_gaps)
    };
    match rng.below(27) {
        0 => p.top_level = !p.top_level,
        // An expression of the program's value or of a helper.
        1 | 2 => {
            let h = rng.below(p.helpers.len() + 1);
            let (scope, target) = if h < p.helpers.len() {
                (p.helpers[h].params.clone(), &mut p.helpers[h].body)
            } else {
                let scope = top_scope(&p.body);
                if p.outputs.is_empty() || rng.chance(30) {
                    let Some((n, t)) = (!scope.is_empty()).then(|| rng.pick(&scope).clone()) else { return };
                    p.outputs.push(Expr::new(Op::Var(n), vec![], t));
                    return;
                }
                let i = rng.below(p.outputs.len());
                (scope, &mut p.outputs[i])
            };
            // Helpers may only call earlier ones; `repair` checks it.
            let mut g = make(rng, place(&scope, 0, &inits));
            edit_expr(target, &mut g, &inits, rng);
        }
        3..=6 => {
            let donor = donate(b, rng);
            at_gap(&mut p.body, rng, &mut |block, i, scope, loops, _, rng| {
                let mut g = make(rng, place(scope, loops, &inits));
                let new = adopt(&donor, scope, next, &mut g, rng);
                block.splice(i..i, new);
            });
        }
        7..=10 => at_gap(&mut p.body, rng, &mut |block, i, scope, loops, depth, rng| {
            let s = make(rng, place(scope, loops, &inits)).stmt(depth);
            block.insert(i, s);
        }),
        // A second name for a value. Arrays and tensors then share their elements until a write.
        11 => at_gap(&mut p.body, rng, &mut |block, i, scope, _, _, rng| {
            if !scope.is_empty() {
                let (v, t) = rng.pick(scope).clone();
                block.insert(i, Stmt::Let(format!("v{next}"), Expr::new(Op::Var(v), vec![], t)));
            }
        }),
        k => at_gap(&mut p.body, rng, &mut |block, i, scope, loops, depth, rng| {
            let Some(s) = block.get_mut(i) else { return };
            match k {
                12 => drop(block.remove(i)),
                13 => {
                    // Again, at the same place or later. Under its own name mostly, since the
                    // optimizer leaves names alone that are bound twice.
                    let mut s = s.clone();
                    if let Stmt::Let(n, _) = &mut s {
                        if rng.chance(70) {
                            *n = format!("v{next}");
                        }
                    }
                    let to = i + 1 + rng.below(block.len() - i);
                    block.insert(to, s);
                }
                14 => {
                    let to = rng.below(block.len());
                    block.swap(i, to);
                }
                15 if depth < MAX_BLOCK_DEPTH => {
                    let n = 1 + rng.below((block.len() - i).min(4));
                    let inner: Vec<Stmt> = block.drain(i..i + n).collect();
                    let new = if rng.chance(60) {
                        let form = *rng.pick(&[Form::Range, Form::While]);
                        Stmt::Loop(form, format!("k{next}"), *rng.pick(&[0, 1, 2, 3]), inner)
                    } else {
                        Stmt::If(make(rng, place(scope, loops, &inits)).expr(&Ty::Bool, 2), inner, vec![])
                    };
                    block.insert(i, new);
                }
                16 | 17 => rebind(s, scope, rng),
                18..=20 => {
                    let Some(s) = use_of(scope, rng) else { return };
                    // At the end of the block, or here.
                    let to = if rng.chance(50) { block.len() } else { i };
                    block.insert(to, s);
                }
                21..=23 => {
                    // Write to a variable that this statement reads. Half the time the statement
                    // follows again: whoever kept its first result now has a stale one.
                    let mut again = s.clone();
                    let mut read = Vec::new();
                    if let Some(e) = root(s) {
                        e.visit(&mut |x| {
                            if let Op::Var(v) = &x.op {
                                read.extend(scope.iter().rev().find(|(n, _)| n == v && v.starts_with('v')).cloned());
                            }
                        });
                    }
                    let Some((n, t)) = (!read.is_empty()).then(|| rng.pick(&read).clone()) else { return };
                    let mut g = make(rng, place(scope, loops, &inits));
                    let write = match t {
                        Ty::Array(t, len) if rng.chance(60) => Stmt::AssignIndex(n, rng.below(len), g.expr(&t, 2)),
                        t => Stmt::Assign(n, g.expr(&t, 1)),
                    };
                    if rng.chance(50) {
                        block.insert(i + rng.below(2), write);
                    } else {
                        if let Stmt::Let(n, _) = &mut again {
                            // Above the names that `g` may have used.
                            *n = format!("v{}", next + 100);
                        }
                        block.splice(i + 1..i + 1, [write, again]);
                    }
                }
                _ => {
                    if let Stmt::Loop(form, _, n, _) = s {
                        if rng.chance(50) {
                            *form = if *form == Form::Range { Form::While } else { Form::Range };
                        } else {
                            *n = *rng.pick(&[0, 1, 2, 3, 4]);
                        }
                    } else if let Some(e) = root(s) {
                        edit_expr(e, &mut make(rng, place(scope, loops, &inits)), &inits, rng);
                    }
                }
            }
        }),
    }
}

/// A write to an earlier variable that reads a later one, so that the later one's value goes on.
fn use_of(scope: &Scope, rng: &mut Rng) -> Option<Stmt> {
    let from = rng.below(scope.len().max(1));
    let (v, t) = scope.get(from)?;
    let (w, u) = {
        let earlier: Vec<_> = scope[..from].iter().filter(|(n, _)| n.starts_with('v')).collect();
        (!earlier.is_empty()).then(|| *rng.pick(&earlier))?
    };
    let var = |n: &String, t: &Ty| Expr::new(Op::Var(n.clone()), vec![], t.clone());
    let v = var(v, t);
    let value = match (t, u) {
        _ if t == u => v,
        (Ty::Array(e, n), _) if **e == *u => {
            Expr::new(Op::Index, vec![v, Expr::new(Op::Int(rng.below(*n) as i64), vec![], Ty::Int)], u.clone())
        }
        (Ty::Tensor(_), Ty::Float) => Expr::new(Op::Method(rng.pick::<&str>(&["sum", "max", "min"])), vec![v], Ty::Float),
        (Ty::Int, Ty::Float) => Expr::new(Op::Call("float".into()), vec![v], Ty::Float),
        (Ty::Int | Ty::Float | Ty::Bool, Ty::Str) => Expr::new(Op::Call("to_string".into()), vec![v], Ty::Str),
        (Ty::Bool, _) => Expr::new(Op::If, vec![v, var(w, u), Expr::default_of(u)], u.clone()),
        _ => return None,
    };
    let value = match u {
        Ty::Int | Ty::Float if rng.chance(60) => Expr::new(Op::Bin("+"), vec![var(w, u), value], u.clone()),
        _ => value,
    };
    Some(Stmt::Assign(w.clone(), value))
}

/// Add most top-level variables that nothing reads to the result, as the generator does.
fn show(p: &mut Program, rng: &mut Rng) {
    let mut read = std::collections::BTreeSet::new();
    p.visit(&mut |e| {
        if let Op::Var(v) = &e.op {
            read.insert(v.clone());
        }
    });
    for (n, t) in top_scope(&p.body) {
        if read.insert(n.clone()) && rng.chance(75) {
            p.outputs.push(Expr::new(Op::Var(n), vec![], t));
        }
    }
}

/// Change which variable a statement writes, or whether it makes a new one.
fn rebind(s: &mut Stmt, scope: &Scope, rng: &mut Rng) {
    let same = |t: &Ty| -> Vec<String> {
        scope.iter().filter(|(n, u)| u == t && n.starts_with('v')).map(|(n, _)| n.clone()).collect()
    };
    match s {
        Stmt::Let(_, e) | Stmt::Assign(_, e) => {
            let names = same(&e.ty);
            if names.is_empty() {
                return;
            }
            let (to, e) = (rng.pick(&names).clone(), e.clone());
            *s = match s {
                // A `let` of a visible name shadows it.
                Stmt::Assign(..) if rng.chance(40) => Stmt::Let(to, e),
                Stmt::Let(..) if rng.chance(30) => Stmt::Let(to, e),
                _ => Stmt::Assign(to, e),
            };
        }
        Stmt::AssignIndex(n, i, e) => {
            let arrays: Vec<(String, usize)> = scope
                .iter()
                .filter_map(|(v, t)| match t {
                    Ty::Array(elem, len) if **elem == e.ty && v.starts_with('v') => Some((v.clone(), *len)),
                    _ => None,
                })
                .collect();
            if !arrays.is_empty() {
                let (v, len) = rng.pick(&arrays).clone();
                (*n, *i) = (v, rng.below(len));
            }
        }
        _ => {}
    }
}

/// Positions whose value decides whether the program runs at all: an index, an axis, an exponent.
fn keeps_literal(e: &Expr, arg: usize) -> bool {
    arg == 1
        && match &e.op {
            Op::Index | Op::Bin("**" | "/" | "%") => e.args[1].ty == Ty::Int,
            Op::Method(m) => m.ends_with("_axis"),
            _ => false,
        }
}

/// Replace one node: by a new expression, by one the program already has, or by another variable
/// or literal.
fn edit_expr(e: &mut Expr, g: &mut Gen, pool: &[Expr], rng: &mut Rng) {
    fn free(e: &Expr) -> usize {
        1 + (0..e.args.len()).filter(|&i| !keeps_literal(e, i)).map(|i| free(&e.args[i])).sum::<usize>()
    }
    fn node<'a>(e: &'a mut Expr, n: &mut usize) -> Option<&'a mut Expr> {
        if *n == 0 {
            return Some(e);
        }
        *n -= 1;
        let skip: Vec<bool> = (0..e.args.len()).map(|i| keeps_literal(e, i)).collect();
        e.args.iter_mut().zip(skip).filter(|(_, s)| !s).find_map(|(a, _)| node(a, n))
    }
    let mut n = rng.below(free(e));
    let e = node(e, &mut n).expect("counted above");
    let mut fitting = Vec::new();
    for x in pool {
        x.visit(&mut |x| {
            if x.ty == e.ty && !x.args.is_empty() {
                fitting.push(x.clone());
            }
        });
    }
    *e = match rng.below(4) {
        0 => g.expr(&e.ty, 1),
        1 if !fitting.is_empty() => rng.pick(&fitting).clone(),
        _ => g.leaf(&e.ty),
    };
}

/// The expression directly in a statement.
fn root(s: &mut Stmt) -> Option<&mut Expr> {
    match s {
        Stmt::Let(_, e) | Stmt::Assign(_, e) | Stmt::AssignIndex(_, _, e) | Stmt::BreakIf(e) | Stmt::If(e, ..) => Some(e),
        Stmt::Loop(..) => None,
    }
}

/// Call `f` with a random place between two statements: its block, position, visible variables,
/// loops around it and depth.
fn at_gap(
    body: &mut Vec<Stmt>,
    rng: &mut Rng,
    f: &mut dyn FnMut(&mut Vec<Stmt>, usize, &Scope, usize, usize, &mut Rng),
) {
    fn gaps(b: &[Stmt]) -> usize {
        let inner = |s: &Stmt| match s {
            Stmt::If(_, t, e) => gaps(t) + gaps(e),
            Stmt::Loop(_, _, _, b) => gaps(b),
            _ => 0,
        };
        b.len() + 1 + b.iter().map(inner).sum::<usize>()
    }
    type Edit<'a> = &'a mut dyn FnMut(&mut Vec<Stmt>, usize, &Scope, usize, usize, &mut Rng);
    fn walk(b: &mut Vec<Stmt>, n: &mut usize, scope: &mut Scope, at: (usize, usize), rng: &mut Rng, f: Edit) -> bool {
        let mark = scope.len();
        for i in 0..=b.len() {
            if *n == 0 {
                f(b, i, scope, at.0, at.1, rng);
                return true;
            }
            *n -= 1;
            let reached = match b.get_mut(i) {
                Some(Stmt::Let(v, e)) => {
                    scope.push((v.clone(), e.ty.clone()));
                    false
                }
                Some(Stmt::If(_, t, e)) => {
                    let at = (at.0, at.1 + 1);
                    walk(t, n, scope, at, rng, f) || walk(e, n, scope, at, rng, f)
                }
                Some(Stmt::Loop(_, k, _, b)) => {
                    scope.push((k.clone(), Ty::Int));
                    let reached = walk(b, n, scope, (at.0 + 1, at.1 + 1), rng, f);
                    scope.pop();
                    reached
                }
                _ => false,
            };
            if reached {
                return true;
            }
        }
        scope.truncate(mark);
        false
    }
    let mut n = rng.below(gaps(body));
    walk(body, &mut n, &mut Vec::new(), (0, 0), rng, f);
}

/// One to four statements in a row, and the variables visible before them.
fn donate(b: &Program, rng: &mut Rng) -> (Vec<Stmt>, Scope) {
    let mut out = (Vec::new(), Vec::new());
    at_gap(&mut b.body.clone(), rng, &mut |block, i, scope, _, _, rng| {
        let i = i.min(block.len().saturating_sub(1));
        let n = (1 + rng.below(4)).min(block.len() - i);
        out = (block[i..i + n].to_vec(), scope.clone());
    });
    out
}

/// The donor's statements with names of this program. A variable they bind gets a new name. One
/// they only use becomes a variable of the same type, always the same one, or a new `let`.
fn adopt((stmts, theirs): &(Vec<Stmt>, Scope), scope: &Scope, next: usize, g: &mut Gen, rng: &mut Rng) -> Vec<Stmt> {
    // A name in `bound` stands for a binding of the donor, others for variables it only uses.
    struct Names<'a> {
        map: BTreeMap<String, String>,
        next: usize,
        lets: Vec<Stmt>,
        theirs: &'a Scope,
        scope: &'a Scope,
        g: &'a mut Gen,
        rng: &'a mut Rng,
    }
    impl Names<'_> {
        fn fresh(&mut self, prefix: &str) -> String {
            self.next += 1;
            format!("{prefix}{}", self.next - 1)
        }
        fn bind(&mut self, name: &mut String) {
            let new = self.fresh(&name[..1]);
            self.map.insert(std::mem::replace(name, new.clone()), new);
        }
        fn used(&mut self, name: &mut String) {
            if !self.map.contains_key(name) {
                // Unknown only if the donor shadows it later; `repair` replaces those.
                let Some((_, ty)) = self.theirs.iter().rev().find(|(n, _)| n == name) else { return };
                let same: Vec<&String> =
                    self.scope.iter().filter(|(n, t)| t == ty && n.starts_with('v')).map(|(n, _)| n).collect();
                let new = if same.is_empty() || self.rng.chance(20) {
                    let new = self.fresh("v");
                    self.lets.push(Stmt::Let(new.clone(), self.g.expr(ty, 2)));
                    new
                } else {
                    self.rng.pick(&same).to_string()
                };
                self.map.insert(name.clone(), new);
            }
            name.clone_from(&self.map[name]);
        }
        fn expr(&mut self, e: &mut Expr) {
            e.visit_mut(&mut |x| {
                if let Op::Var(v) = &mut x.op {
                    self.used(v);
                }
            });
        }
        fn block(&mut self, b: &mut [Stmt]) {
            for s in b {
                if let Some(e) = root(s) {
                    self.expr(e);
                }
                match s {
                    Stmt::Let(n, _) => self.bind(n),
                    Stmt::Assign(n, _) | Stmt::AssignIndex(n, ..) => self.used(n),
                    Stmt::If(_, t, e) => {
                        self.block(t);
                        self.block(e);
                    }
                    Stmt::Loop(_, k, _, b) => {
                        self.bind(k);
                        self.block(b);
                    }
                    Stmt::BreakIf(_) => {}
                }
            }
        }
    }
    // The generator may have used some numbers for its own names.
    let mut n = Names { map: BTreeMap::new(), next: next + 100, lets: vec![], theirs, scope, g, rng };
    let mut stmts = stmts.clone();
    n.block(&mut stmts);
    let mut out = n.lets;
    out.extend(stmts);
    out
}

/// Make every name mean something again: a read of a missing variable becomes another variable or a
/// literal, a write to one goes away, and so does a `break` outside a loop.
pub fn repair(p: &mut Program, rng: &mut Rng, avoid_gaps: bool) {
    let next = next_name(p);
    let mut r = Repair { helpers: vec![], scope: vec![], loops: 0, next, rng, avoid_gaps };
    for mut h in std::mem::take(&mut p.helpers) {
        r.scope = h.params.clone();
        r.expr(&mut h.body);
        r.helpers.push(h);
    }
    r.scope.clear();
    r.block(&mut p.body, false);
    p.outputs.iter_mut().for_each(|e| r.expr(e));
    p.helpers = r.helpers;
}

struct Repair<'a> {
    helpers: Vec<Func>,
    scope: Scope,
    loops: usize,
    next: usize,
    rng: &'a mut Rng,
    avoid_gaps: bool,
}

impl Repair<'_> {
    /// The type of the variable that `name` means here.
    fn ty(&self, name: &str) -> Option<&Ty> {
        self.scope.iter().rev().find(|(n, _)| n == name).map(|(_, t)| t)
    }

    fn expr(&mut self, e: &mut Expr) {
        let sound = match &e.op {
            Op::Var(v) => self.ty(v) == Some(&e.ty),
            Op::Call(f) if f[1..].chars().all(|c| c.is_ascii_digit()) => self.helpers.iter().any(|h| {
                h.name == *f
                    && h.body.ty == e.ty
                    && h.params.len() == e.args.len()
                    && h.params.iter().zip(&e.args).all(|((_, t), a)| *t == a.ty)
            }),
            _ => true,
        };
        if !sound {
            // Only names that still mean their type may be picked.
            let scope: Scope =
                self.scope.iter().filter(|(n, t)| self.ty(n) == Some(t)).cloned().collect();
            let place = Place {
                helpers: &[],
                scope: &scope,
                inits: &[],
                loops: self.loops,
                next_name: self.next,
                concats: CONCAT_BUDGET,
            };
            *e = Gen::at(self.rng, &place, self.avoid_gaps).leaf(&e.ty);
        }
        e.args.iter_mut().for_each(|a| self.expr(a));
    }

    /// `keep`: leave the block's own variables visible.
    fn block(&mut self, b: &mut Vec<Stmt>, scoped: bool) {
        let mark = self.scope.len();
        let mut stmts = std::mem::take(b);
        for mut s in stmts.drain(..) {
            if let Some(e) = root(&mut s) {
                self.expr(e);
            }
            let sound = match &mut s {
                Stmt::Let(n, e) => {
                    self.scope.push((n.clone(), e.ty.clone()));
                    true
                }
                Stmt::Assign(n, e) => n.starts_with('v') && self.ty(n) == Some(&e.ty),
                Stmt::AssignIndex(n, i, e) => {
                    n.starts_with('v')
                        && matches!(self.ty(n), Some(Ty::Array(t, len)) if **t == e.ty && *i < *len)
                }
                Stmt::BreakIf(_) => self.loops > 0,
                Stmt::If(_, t, e) => {
                    self.block(t, true);
                    self.block(e, true);
                    true
                }
                Stmt::Loop(_, k, _, body) => {
                    self.scope.push((k.clone(), Ty::Int));
                    self.loops += 1;
                    self.block(body, true);
                    self.loops -= 1;
                    self.scope.pop();
                    true
                }
            };
            if sound {
                b.push(s);
            }
        }
        if scoped {
            self.scope.truncate(mark);
        }
    }
}

/// Small enough to run fast and to keep strings short.
fn fits(p: &Program) -> bool {
    fn steps(b: &[Stmt], p: &Program, in_loop: bool) -> Option<usize> {
        let mut n = 0;
        for s in b {
            if in_loop {
                // A string that doubles in every pass would grow without a bound.
                let e = match s {
                    Stmt::Let(_, e) | Stmt::Assign(_, e) | Stmt::AssignIndex(_, _, e) => e,
                    Stmt::BreakIf(e) | Stmt::If(e, ..) => e,
                    Stmt::Loop(..) => &Expr::default_of(&Ty::Int),
                };
                if concats_in(e, &p.helpers) > 0 {
                    return None;
                }
            }
            n += 1 + match s {
                Stmt::If(_, t, e) => steps(t, p, in_loop)? + steps(e, p, in_loop)?,
                Stmt::Loop(_, _, k, b) => k * steps(b, p, true)?,
                _ => 0,
            };
        }
        Some(n)
    }
    let mut nodes = 0;
    p.visit(&mut |_| nodes += 1);
    nodes <= MAX_NODES
        && concats(p) <= CONCAT_BUDGET
        && steps(&p.body, p, false).is_some_and(|n| n <= MAX_STEPS)
        && !p.is_large()
}

fn concats(p: &Program) -> usize {
    let mut n = 0;
    p.clone().roots_mut(&mut |e| n += concats_in(e, &p.helpers));
    n
}

fn inits(b: &[Stmt]) -> Vec<Expr> {
    let mut out = Vec::new();
    for s in b {
        match s {
            Stmt::Let(_, e) if !e.args.is_empty() => out.push(e.clone()),
            Stmt::If(_, t, e) => out.extend(inits(t).into_iter().chain(inits(e))),
            Stmt::Loop(_, _, _, b) => out.extend(inits(b)),
            _ => {}
        }
    }
    out
}

fn top_scope(b: &[Stmt]) -> Scope {
    b.iter()
        .filter_map(|s| match s {
            Stmt::Let(n, e) => Some((n.clone(), e.ty.clone())),
            _ => None,
        })
        .collect()
}

/// A number above that of every name.
fn next_name(p: &Program) -> usize {
    fn names(b: &[Stmt], f: &mut impl FnMut(&str)) {
        for s in b {
            match s {
                Stmt::Let(n, _) => f(n),
                Stmt::If(_, t, e) => {
                    names(t, f);
                    names(e, f);
                }
                Stmt::Loop(_, k, _, b) => {
                    f(k);
                    names(b, f);
                }
                _ => {}
            }
        }
    }
    let mut next = 0;
    let mut see = |n: &str| next = next.max(n[1..].parse::<usize>().map_or(0, |i| i + 1));
    names(&p.body, &mut see);
    for h in &p.helpers {
        see(&h.name);
        h.params.iter().for_each(|(n, _)| see(n));
    }
    next
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_child_stays_small_and_short() {
        let int = |i| Expr::new(Op::Int(i), vec![], Ty::Int);
        let of = |body| Program { helpers: vec![], body, outputs: vec![], top_level: true, schedule_seed: 0 };
        let nest = |n| {
            let inner = Stmt::Loop(Form::Range, "k1".into(), n, vec![Stmt::Let("v0".into(), int(1))]);
            of(vec![Stmt::Loop(Form::Range, "k0".into(), n, vec![inner])])
        };
        // 1 + n * (1 + n) statements.
        assert!(fits(&nest(19)) && !fits(&nest(20)));
        let lets = |n| of((0..n).map(|i| Stmt::Let(format!("v{i}"), int(1))).collect());
        assert!(fits(&lets(MAX_NODES)) && !fits(&lets(MAX_NODES + 1)));
    }
}
