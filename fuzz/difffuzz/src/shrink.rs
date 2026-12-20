//! Greedy shrinking on the typed program.
//!
//! Every candidate stays well typed and well scoped, and is kept only if it
//! still fails the same way and is strictly simpler.

use crate::ast::{Expr, Form, Op, Program, Stmt};

/// Candidates tried per shrink.
pub const MAX_TRIES: usize = 20_000;

/// Size, then variables and literals that are not the simplest, then layout.
/// It strictly decreases, so shrinking always ends.
fn cost(p: &Program) -> (usize, usize, bool) {
    let mut hard = 0;
    p.visit(&mut |e| match &e.op {
        Op::Tensor(d) => hard += d.iter().filter(|v| v.to_bits() != 1f64.to_bits()).count(),
        Op::Int(_) | Op::Float(_) | Op::Bool(_) | Op::Str(_) => hard += usize::from(!is_default(e)),
        // So that replacing a variable by a literal counts as progress.
        Op::Var(_) => hard += 1,
        _ => {}
    });
    (p.size(), hard, p.top_level)
}

/// Compares printed forms, so `-0.0` is not taken for the default `0.0`.
fn is_default(e: &Expr) -> bool {
    e.to_string() == Expr::default_of(&e.ty).to_string()
}

/// `fails` reports whether a candidate still shows the original failure.
pub fn shrink(mut p: Program, mut fails: impl FnMut(&Program) -> bool) -> Program {
    let mut tries = 0;
    'again: loop {
        let now = cost(&p);
        for c in candidates(&p) {
            if cost(&c) >= now {
                continue;
            }
            tries += 1;
            if tries > MAX_TRIES {
                return p;
            }
            if fails(&c) {
                p = c;
                continue 'again;
            }
        }
        return p;
    }
}

/// Simpler programs, biggest cuts first.
fn candidates(p: &Program) -> Vec<Program> {
    let mut out = Vec::new();
    let mut edit = |f: &mut dyn FnMut(&mut Program)| {
        let mut c = p.clone();
        f(&mut c);
        out.push(c);
    };

    let mut nodes = Vec::new();
    p.visit(&mut |e| nodes.push(e.clone()));
    // Any expression without variables can stand alone.
    for e in nodes.iter().filter(|e| !e.args.is_empty() && is_closed(e)) {
        edit(&mut |c| {
            c.body.clear();
            c.outputs = vec![e.clone()];
            let mut calls = false;
            e.visit(&mut |x| calls |= x.name().as_deref() == Some("helper call"));
            if !calls {
                c.helpers.clear();
            }
        });
    }
    if !p.outputs.is_empty() {
        edit(&mut |c| c.outputs.clear());
    }
    if p.outputs.len() > 1 {
        for o in &p.outputs {
            edit(&mut |c| c.outputs = vec![o.clone()]);
        }
    }
    for i in 0..count_stmts(&p.body) {
        for how in [Cut::Remove, Cut::Body, Cut::Else, Cut::FewerIterations] {
            edit(&mut |c| {
                let mut unbound = None;
                cut_stmt(&mut c.body, &mut i.clone(), how, &mut unbound);
                if let Some(name) = unbound {
                    drop_unbound(c, &name);
                }
            });
        }
    }
    for (i, h) in p.helpers.iter().enumerate() {
        let call = Op::Call(h.name.clone());
        edit(&mut |c| {
            c.helpers.remove(i);
            c.visit_mut(&mut |e| {
                if e.op == call {
                    *e = Expr::default_of(&e.ty);
                }
            });
        });
    }
    for (i, e) in nodes.iter().enumerate() {
        for new in simpler(e) {
            edit(&mut |c| replace_node(c, i, &new));
        }
    }
    edit(&mut |c| c.top_level = false);
    out
}

fn is_closed(e: &Expr) -> bool {
    let mut closed = true;
    e.visit(&mut |x| closed &= !matches!(x.op, Op::Var(_)));
    closed
}

/// Simpler expressions of the same type.
fn simpler(e: &Expr) -> Vec<Expr> {
    let mut out = Vec::new();
    if !is_default(e) {
        out.push(Expr::default_of(&e.ty));
    }
    // Grandchildren too: in `t.transpose().transpose()` the child has another type.
    let below = e.args.iter().chain(e.args.iter().flat_map(|a| &a.args));
    out.extend(below.filter(|a| a.ty == e.ty).cloned());
    if let Op::Tensor(data) = &e.op {
        for k in (0..data.len()).filter(|&k| data[k].to_bits() != 1f64.to_bits()) {
            let mut data = data.clone();
            data[k] = 1.0;
            out.push(Expr { op: Op::Tensor(data), ..e.clone() });
        }
    }
    out
}

/// Replace the `i`-th expression in `visit` order.
fn replace_node(p: &mut Program, i: usize, new: &Expr) {
    let mut n = 0;
    p.visit_mut(&mut |x| {
        if n == i {
            *x = new.clone();
        }
        // Counts on into the replacement's children, which only moves past `i`.
        n += 1;
    });
}

#[derive(Clone, Copy)]
enum Cut {
    Remove,
    /// Replace an `if` by its first branch, or a loop by its body.
    Body,
    Else,
    FewerIterations,
}

fn count_stmts(b: &[Stmt]) -> usize {
    b.iter()
        .map(|s| {
            1 + match s {
                Stmt::If(_, t, e) => count_stmts(t) + count_stmts(e),
                Stmt::Loop(_, _, _, b) => count_stmts(b),
                _ => 0,
            }
        })
        .sum()
}

/// Apply `how` to the `n`-th statement in pre-order. `unbound` receives a name
/// whose binding went away. Returns whether the statement was reached.
fn cut_stmt(b: &mut Vec<Stmt>, n: &mut usize, how: Cut, unbound: &mut Option<String>) -> bool {
    for i in 0..b.len() {
        if *n == 0 {
            match (how, b[i].clone()) {
                (Cut::Remove, s) => {
                    b.remove(i);
                    if let Stmt::Let(v, _) = s {
                        *unbound = Some(v);
                    }
                }
                (Cut::Body, Stmt::If(_, t, _)) => drop(b.splice(i..=i, t)),
                (Cut::Else, Stmt::If(_, _, e)) => drop(b.splice(i..=i, e)),
                (Cut::Body, Stmt::Loop(_, v, _, body)) => {
                    let mut body = body;
                    drop_breaks(&mut body);
                    drop(b.splice(i..=i, body));
                    *unbound = Some(v);
                }
                (Cut::FewerIterations, Stmt::Loop(form, v, k, body)) if k > 0 => {
                    b[i] = Stmt::Loop(form, v, k - 1, body);
                }
                _ => {}
            }
            return true;
        }
        *n -= 1;
        let reached = match &mut b[i] {
            Stmt::If(_, t, e) => cut_stmt(t, n, how, unbound) || cut_stmt(e, n, how, unbound),
            Stmt::Loop(_, _, _, body) => cut_stmt(body, n, how, unbound),
            _ => false,
        };
        if reached {
            return true;
        }
    }
    false
}

/// Remove the `break`s that would leave the loop around `b`.
fn drop_breaks(b: &mut Vec<Stmt>) {
    b.retain_mut(|s| {
        if let Stmt::If(_, t, e) = s {
            drop_breaks(t);
            drop_breaks(e);
        }
        !matches!(s, Stmt::BreakIf(_))
    });
}

/// After a binding of `name` is removed, replace reads that no longer have one
/// by the simplest value, and drop writes to it.
fn drop_unbound(p: &mut Program, name: &str) {
    if !fix_block(&mut p.body, name, false) {
        p.outputs.iter_mut().for_each(|e| fix_expr(e, name));
    }
}

fn fix_expr(e: &mut Expr, name: &str) {
    e.visit_mut(&mut |x| {
        if matches!(&x.op, Op::Var(v) if v == name) {
            *x = Expr::default_of(&x.ty);
        }
    });
}

/// `bound`: `name` is already visible. Returns whether it is after the block.
fn fix_block(b: &mut Vec<Stmt>, name: &str, mut bound: bool) -> bool {
    b.retain_mut(|s| match s {
        Stmt::Let(v, e) => {
            if !bound {
                fix_expr(e, name);
            }
            bound |= v == name;
            true
        }
        Stmt::Assign(v, e) | Stmt::AssignIndex(v, _, e) => {
            if !bound {
                fix_expr(e, name);
            }
            bound || v != name
        }
        Stmt::BreakIf(c) => {
            if !bound {
                fix_expr(c, name);
            }
            true
        }
        Stmt::If(c, t, e) => {
            if !bound {
                fix_expr(c, name);
            }
            fix_block(t, name, bound);
            fix_block(e, name, bound);
            true
        }
        Stmt::Loop(form, v, _, body) => {
            fix_block(body, name, bound || v == name);
            // A `while` counter stays visible after its loop.
            bound |= *form == Form::While && v == name;
            true
        }
    });
    bound
}
