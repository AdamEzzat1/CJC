//! Writes an expression as one fraction of two polynomials and cancels like terms. `x`, each
//! function call and each constant that is not a small number are the polynomials' variables.

use std::collections::BTreeMap;

use crate::expr::{num, Bin, Expr, Un};
use crate::rules::small;

/// The powers of the variables in one product.
type Powers = BTreeMap<Expr, u32>;
/// Coefficients, never 0.
type Poly = BTreeMap<Powers, f64>;

/// More terms than this and the step is given up.
const MAX_TERMS: usize = 12;

fn constant(c: f64) -> Poly {
    if c == 0.0 { Poly::new() } else { Poly::from([(Powers::new(), c)]) }
}

fn add(a: &Poly, b: &Poly, sign: f64) -> Option<Poly> {
    let mut out = a.clone();
    for (p, c) in b {
        let sum = out.get(p).unwrap_or(&0.0) + sign * c;
        if sum == 0.0 {
            out.remove(p);
        } else {
            out.insert(p.clone(), sum);
        }
    }
    check(out)
}

fn mul(a: &Poly, b: &Poly) -> Option<Poly> {
    let mut out = Poly::new();
    for (p, c) in a {
        for (q, d) in b {
            let mut both = p.clone();
            for (v, n) in q {
                *both.entry(v.clone()).or_default() += n;
            }
            out = add(&out, &Poly::from([(both, c * d)]), 1.0)?;
        }
    }
    Some(out)
}

/// Small coefficients only, so that their arithmetic is exact.
fn check(p: Poly) -> Option<Poly> {
    (p.len() <= MAX_TERMS && p.values().all(|c| small(*c))).then_some(p)
}

fn fraction(e: &Expr) -> Option<(Poly, Poly)> {
    let variable = |e: Expr| (Poly::from([(Powers::from([(e, 1)]), 1.0)]), constant(1.0));
    Some(match e {
        Expr::Num(b) if small(f64::from_bits(*b)) => (constant(f64::from_bits(*b)), constant(1.0)),
        Expr::Un(Un::Neg, a) => {
            let (n, d) = fraction(a)?;
            (add(&Poly::new(), &n, -1.0)?, d)
        }
        Expr::Bin(op, a, b) => {
            let ((an, ad), (bn, bd)) = (fraction(a)?, fraction(b)?);
            match op {
                Bin::Mul => (mul(&an, &bn)?, mul(&ad, &bd)?),
                Bin::Div => (mul(&an, &bd)?, mul(&ad, &bn)?),
                Bin::Add | Bin::Sub => {
                    let sign = if *op == Bin::Add { 1.0 } else { -1.0 };
                    if ad == bd {
                        (add(&an, &bn, sign)?, ad)
                    } else {
                        (add(&mul(&an, &bd)?, &mul(&bn, &ad)?, sign)?, mul(&ad, &bd)?)
                    }
                }
            }
        }
        _ => variable(e.clone()),
    })
}

/// The largest product of variables that divides every term.
fn common(p: &Poly) -> Powers {
    let mut terms = p.keys();
    let first = terms.next().cloned().unwrap_or_default();
    terms.fold(first, |acc, t| acc.into_iter().filter_map(|(v, n)| t.get(&v).map(|m| (v, n.min(*m)))).collect())
}

fn divide(p: &Poly, by: &Powers) -> Poly {
    p.iter().map(|(t, c)| (t.iter().map(|(v, n)| (v.clone(), n - by.get(v).unwrap_or(&0))).filter(|(_, n)| *n > 0).collect(), *c)).collect()
}

fn bin(op: Bin, a: Expr, b: Expr) -> Expr {
    Expr::Bin(op, Box::new(a), Box::new(b))
}

fn product(coefficient: f64, powers: &Powers) -> Expr {
    let mut factors: Vec<Expr> = if coefficient == 1.0 { vec![] } else { vec![num(coefficient)] };
    factors.extend(powers.iter().flat_map(|(v, n)| std::iter::repeat_n(v.clone(), *n as usize)));
    factors.into_iter().reduce(|a, b| bin(Bin::Mul, a, b)).unwrap_or(num(1.0))
}

/// `common factor * (sum of the rest)`.
fn write(p: &Poly) -> Expr {
    let outside = common(p);
    let sum = divide(p, &outside)
        .iter()
        .map(|(t, c)| (product(c.abs(), t), *c < 0.0))
        .reduce(|(a, a_neg), (b, b_neg)| match (a_neg, b_neg) {
            (false, false) => (bin(Bin::Add, a, b), false),
            (false, true) => (bin(Bin::Sub, a, b), false),
            (true, false) => (bin(Bin::Sub, b, a), false),
            (true, true) => (bin(Bin::Add, a, b), true),
        })
        .map(|(e, neg)| if neg { Expr::Un(Un::Neg, Box::new(e)) } else { e })
        .unwrap_or(num(0.0));
    match (outside.is_empty(), &sum) {
        (true, _) => sum,
        (false, s) if *s == num(1.0) => product(1.0, &outside),
        _ => bin(Bin::Mul, product(1.0, &outside), sum),
    }
}

/// `e` as one simplified fraction; `None` if that has too many terms or divides by zero.
pub fn as_fraction(e: &Expr) -> Option<Expr> {
    let (n, d) = fraction(e)?;
    let (cn, cd) = (common(&n), common(&d));
    let shared: Powers = cn.iter().filter_map(|(v, a)| cd.get(v).map(|b| (v.clone(), *a.min(b)))).collect();
    let (mut n, mut d) = (divide(&n, &shared), divide(&d, &shared));
    // A coefficient that divides everything, such as 2 / (2 + 2x). None: the divisor is 0.
    let scale = *d.values().next()?;
    if [&n, &d].iter().all(|p| p.values().all(|c| small(c / scale) && c / scale * scale == *c)) {
        n.values_mut().chain(d.values_mut()).for_each(|c| *c /= scale);
    }
    Some(if d == constant(1.0) { write(&n) } else { bin(Bin::Div, write(&n), write(&d)) })
}
