//! Tier C: rewrite a program so that the result must not change, and compare.
//!
//! The executors share their tensor kernels, so a wrong kernel makes them
//! agree on a wrong answer. These rewrites compute the same value another way.
//! Each rewritten operation becomes a call to a generated helper, so operands
//! are still evaluated once and in order.

use std::collections::BTreeSet;

use crate::ast::{Expr, Func, Op, Program, Ty};
use crate::run::{run_mir, same_outcome, Outcome};
use crate::stats;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Relation {
    /// A tensor equals a fresh copy of its elements. Finds kernels that ignore
    /// the strides or the offset of a view.
    Copy,
    /// A tensor operation equals the scalar operation on each element. For
    /// `matmul` that is the plain sum, which is the contract (ADR-0059) up to
    /// 64 products per entry; generated programs stay below that.
    Scalar,
    /// A row equals that row computed alone (decision D-1, ADR-0059).
    Row,
    /// A statistic that sorts or ranks its data gives the same for the data in another order.
    Reorder,
}

pub const RELATIONS: [Relation; 4] = [Relation::Copy, Relation::Scalar, Relation::Row, Relation::Reorder];

/// Accepted or undecided differences, skipped unless gaps are asked for:
/// relation, operation, where it is recorded.
pub const KNOWN_GAPS: &[(Relation, &str, &str)] = &[];

/// Signature of the first relation that `p` breaks. `base` is its outcome in
/// plain MIR; `tried` counts the rewritten programs that ran.
pub fn check(p: &Program, base: &Outcome, avoid_gaps: bool, tried: &mut usize) -> Result<Option<String>, String> {
    for r in RELATIONS {
        let breaks = |only: Option<&str>| -> Result<Option<bool>, String> {
            let Some(q) = rewrite(p, r, only, avoid_gaps) else { return Ok(None) };
            let src = q.source();
            let got = run_mir(&src).map_err(|e| format!("{r:?} rewrite: {e}\n{src}"))?;
            Ok(Some(!same_outcome(base, &got)))
        };
        let Some(broken) = breaks(None)? else { continue };
        *tried += 1;
        if broken {
            // Name the operation, so different bugs get different signatures.
            let mut names = BTreeSet::new();
            p.visit(&mut |e| names.extend(e.name()));
            for n in &names {
                if breaks(Some(n))? == Some(true) {
                    return Ok(Some(format!("rewrite {r:?} of `{n}` changes the result")));
                }
            }
            return Ok(Some(format!("rewrite {r:?} of several operations changes the result")));
        }
    }
    Ok(None)
}

/// `p` with every operation that `r` applies to rewritten, or only those named
/// `only`. `None` if there are none.
pub fn rewrite(p: &Program, r: Relation, only: Option<&str>, avoid_gaps: bool) -> Option<Program> {
    let mut q = p.clone();
    let mut made: Vec<Func> = Vec::new();
    q.roots_mut(&mut |e| walk(e, r, only, avoid_gaps, &mut made));
    if made.is_empty() {
        return None;
    }
    q.helpers.extend(made);
    Some(q)
}

/// Children first, so a new helper call is never rewritten again.
fn walk(e: &mut Expr, r: Relation, only: Option<&str>, avoid_gaps: bool, made: &mut Vec<Func>) {
    e.args.iter_mut().for_each(|a| walk(a, r, only, avoid_gaps, made));
    let Some(name) = e.name() else { return };
    let gap = avoid_gaps && KNOWN_GAPS.iter().any(|g| g.0 == r && g.1 == name);
    if gap || only.is_some_and(|o| o != name) {
        return;
    }
    let args = if r == Relation::Copy { vec![e.clone()] } else { e.args.clone() };
    let params: Vec<(String, Ty)> =
        args.iter().enumerate().map(|(i, a)| (format!("q{i}"), a.ty.clone())).collect();
    let q: Vec<Expr> = params.iter().map(|(n, t)| leaf(Op::Var(n.clone()), t.clone())).collect();
    let Some(body) = (match r {
        Relation::Copy => copy(&q[0]),
        Relation::Scalar => scalar(e, &q),
        Relation::Row => row(e, &q),
        Relation::Reorder => reorder(e, &q),
    }) else {
        return;
    };
    let name = format!("m{}", made.len());
    *e = Expr::new(Op::Call(name.clone()), args, e.ty.clone());
    made.push(Func { name, params, body });
}

fn leaf(op: Op, ty: Ty) -> Expr {
    Expr::new(op, vec![], ty)
}

fn shape(e: &Expr) -> Option<&[usize]> {
    match &e.ty {
        Ty::Tensor(s) => Some(s),
        _ => None,
    }
}

fn get(t: &Expr, at: Vec<usize>) -> Expr {
    Expr::new(Op::Get(at), vec![t.clone()], Ty::Float)
}

fn bin(op: &'static str, a: Expr, b: Expr) -> Expr {
    Expr::new(Op::Bin(op), vec![a, b], Ty::Float)
}

fn from_items(items: Vec<Expr>, shape: &[usize]) -> Expr {
    let array = Expr { ty: Ty::Array(Box::new(Ty::Float), items.len()), op: Op::Array, args: items };
    Expr::new(Op::FromVec, vec![array], Ty::Tensor(shape.to_vec()))
}

/// Every index of `shape`, last axis fastest.
fn indices(shape: &[usize]) -> Vec<Vec<usize>> {
    (0..shape.iter().product()).map(|k| unflatten(k, shape)).collect()
}

fn unflatten(mut k: usize, shape: &[usize]) -> Vec<usize> {
    let mut at = vec![0; shape.len()];
    for d in (0..shape.len()).rev() {
        at[d] = k % shape[d];
        k /= shape[d];
    }
    at
}

fn copy(t: &Expr) -> Option<Expr> {
    let n = shape(t)?.iter().product();
    let elements = Expr::new(Op::Method("to_vec"), vec![t.clone()], Ty::Array(Box::new(Ty::Float), n));
    Some(Expr::new(Op::FromVec, vec![elements], t.ty.clone()))
}

/// The same call with every array in the order `n-3, .., 0, n-1, n-2`. Pairs stay pairs, since all
/// arrays change alike. Plain reversal would keep the pair of the first and the last element, and so
/// miss a fault in how that pair is treated.
fn reorder(e: &Expr, q: &[Expr]) -> Option<Expr> {
    let Op::Stat(name, _) = e.op else { return None };
    if !stats::find(name)?.order_free {
        return None;
    }
    let moved = |x: &Expr| {
        let Ty::Array(t, n) = &x.ty else { return x.clone() };
        let at = |i: usize| Expr::new(Op::Index, vec![x.clone(), leaf(Op::Int(i as i64), Ty::Int)], (**t).clone());
        Expr::new(Op::Array, (0..*n).map(|k| at((2 * n - 3 - k) % n)).collect(), x.ty.clone())
    };
    Some(Expr::new(e.op.clone(), q.iter().map(moved).collect(), e.ty.clone()))
}

/// The element of operand `x` that meets output index `at` under broadcasting.
fn operand(x: &Expr, at: &[usize]) -> Expr {
    match (&x.ty, shape(x)) {
        (_, Some(s)) => {
            let at = &at[at.len() - s.len()..];
            get(x, s.iter().zip(at).map(|(&n, &i)| if n == 1 { 0 } else { i }).collect())
        }
        (Ty::Int, _) => Expr::new(Op::Call("float".into()), vec![x.clone()], Ty::Float),
        _ => x.clone(),
    }
}

/// Whether operand shape `s` broadcasts to `out` (false for programs that fail
/// on purpose).
fn fits(x: &Expr, out: &[usize]) -> bool {
    shape(x).map_or(true, |s| {
        s.len() <= out.len() && s.iter().rev().zip(out.iter().rev()).all(|(a, b)| a == b || *a == 1)
    })
}

/// `0.0 + a[0]*b[0] + a[1]*b[1] + ...`, left to right.
fn dot(k: usize, a: impl Fn(usize) -> Expr, b: impl Fn(usize) -> Expr) -> Expr {
    let zero = leaf(Op::Float(0.0), Ty::Float);
    (0..k).fold(zero, |sum, p| bin("+", sum, bin("*", a(p), b(p))))
}

fn scalar(e: &Expr, q: &[Expr]) -> Option<Expr> {
    let out = shape(e)?;
    let each = |f: &dyn Fn(&[usize]) -> Expr| {
        Some(from_items(indices(out).iter().map(|at| f(at)).collect(), out))
    };
    let pairwise = |op: &'static str| {
        if !q.iter().all(|x| fits(x, out)) {
            return None;
        }
        each(&|at| bin(op, operand(&q[0], at), operand(&q[1], at)))
    };
    match &e.op {
        Op::Bin(op) => pairwise(op),
        Op::Method("add") => pairwise("+"),
        Op::Method("sub") => pairwise("-"),
        Op::Method("mul" | "scalar_mul") => pairwise("*"),
        Op::Neg | Op::Method("neg") => {
            each(&|at| Expr::new(Op::Neg, vec![get(&q[0], at.to_vec())], Ty::Float))
        }
        Op::Method("abs") => each(&|at| {
            Expr::new(Op::Call("abs".into()), vec![get(&q[0], at.to_vec())], Ty::Float)
        }),
        Op::Method("transpose" | "transpose_last_two") => each(&|at| {
            let mut from = at.to_vec();
            from.reverse();
            get(&q[0], from)
        }),
        Op::Reshape(_) => {
            let from = shape(&q[0])?;
            let items = (0..from.iter().product()).map(|k| get(&q[0], unflatten(k, from)));
            Some(from_items(items.collect(), out))
        }
        // The sum is compensated, so only the division is rewritten.
        Op::Method("mean_axis") => {
            let Op::Int(axis) = e.args[1].op else { return None };
            let n = *shape(&q[0])?.get(usize::try_from(axis).ok()?)?;
            let sum = Expr::new(Op::Method("sum_axis"), q.to_vec(), e.ty.clone());
            let n = leaf(Op::Float(n as f64), Ty::Float);
            Some(Expr::new(Op::Bin("/"), vec![sum, n], e.ty.clone()))
        }
        Op::Slice(starts) => {
            each(&|at| get(&q[0], at.iter().zip(starts).map(|(i, s)| i + s).collect()))
        }
        Op::Set(i) => {
            each(&|at| if at == i { q[1].clone() } else { get(&q[0], at.to_vec()) })
        }
        Op::Method("matmul" | "bmm") => product(e, q),
        Op::Call(f) if f == "matmul" => product(e, q),
        _ => None,
    }
}

/// `matmul` (2-D) and `bmm` (batch axes in front) as sums of products.
fn product(e: &Expr, q: &[Expr]) -> Option<Expr> {
    let out = shape(e)?;
    let k = *shape(&q[0])?.last()?;
    let entry = |at: &Vec<usize>| {
        let (batch, ij) = at.split_at(at.len() - 2);
        let index = |i, j| batch.iter().copied().chain([i, j]).collect();
        dot(k, |p| get(&q[0], index(ij[0], p)), |p| get(&q[1], index(p, ij[1])))
    };
    Some(from_items(indices(out).iter().map(entry).collect(), out))
}

/// Each output row from its input row alone; for `bmm`, each matrix.
fn row(e: &Expr, q: &[Expr]) -> Option<Expr> {
    let out = shape(e)?;
    // Part `i` of `t` along its first axis, keeping the axis only if asked.
    let part = |t: &Expr, i: usize, keep: bool| {
        let s = shape(t).expect("a tensor operand");
        let items = indices(&s[1..]);
        let items = items.iter().map(|at| get(t, [&[i], &at[..]].concat())).collect();
        from_items(items, &if keep { [&[1], &s[1..]].concat() } else { s[1..].to_vec() })
    };
    // The operation applied to part `i`, and how to read its result.
    let (alone, keep): (Box<dyn Fn(usize) -> Expr>, bool) = match &e.op {
        Op::Method(m @ ("softmax" | "gelu" | "relu")) if out.len() == 2 => {
            let ty = Ty::Tensor(vec![1, out[1]]);
            (Box::new(move |i| Expr::new(Op::Method(m), vec![part(&q[0], i, true)], ty.clone())), true)
        }
        op if *op == Op::Method("matmul") || *op == Op::Call("matmul".into()) => {
            let ty = Ty::Tensor(vec![1, out[1]]);
            let one = move |i| {
                Expr::new(Op::Method("matmul"), vec![part(&q[0], i, true), q[1].clone()], ty.clone())
            };
            (Box::new(one), true)
        }
        Op::Method("bmm") => {
            let ty = Ty::Tensor(out[1..].to_vec());
            let one = move |i| {
                let args = vec![part(&q[0], i, false), part(&q[1], i, false)];
                Expr::new(Op::Method("matmul"), args, ty.clone())
            };
            (Box::new(one), false)
        }
        _ => return None,
    };
    let item = |at: &Vec<usize>| {
        let inner = if keep { [&[0], &at[1..]].concat() } else { at[1..].to_vec() };
        get(&alone(at[0]), inner)
    };
    Some(from_items(indices(out).iter().map(item).collect(), out))
}
