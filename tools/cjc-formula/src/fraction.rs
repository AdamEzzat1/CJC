//! Writes an expression as one fraction of two polynomials and cancels like terms. `x`, each
//! function call and each constant that is not a small number are the polynomials' variables.

use std::collections::BTreeMap;

use crate::expr::{num, Bin, Expr, Un};
use crate::rules::small;

/// The powers of the variables in one product: `(variable, power)` by variable, no power 0. A
/// variable is its place in a sorted list, as whole expressions would be slow to compare.
type Powers = Vec<(usize, u32)>;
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
            let term = times(p, q);
            let sum = out.get(&term).unwrap_or(&0.0) + c * d;
            if sum == 0.0 {
                out.remove(&term);
            } else if small(sum) {
                out.insert(term, sum);
            } else {
                return None;
            }
            if out.len() > MAX_TERMS {
                return None;
            }
        }
    }
    Some(out)
}

fn times(p: &Powers, q: &Powers) -> Powers {
    let mut both = p.clone();
    for &(v, n) in q {
        match both.binary_search_by_key(&v, |t| t.0) {
            Ok(i) => both[i].1 += n,
            Err(i) => both.insert(i, (v, n)),
        }
    }
    both
}

/// Small coefficients only, so that their arithmetic is exact.
fn check(p: Poly) -> Option<Poly> {
    (p.len() <= MAX_TERMS && p.values().all(|c| small(*c))).then_some(p)
}

/// What is a variable: neither arithmetic nor a small number.
fn variables<'a>(e: &'a Expr, out: &mut Vec<&'a Expr>) {
    match e {
        Expr::Num(b) if small(f64::from_bits(*b)) => {}
        Expr::Un(Un::Neg, _) | Expr::Bin(..) => e.children().into_iter().for_each(|c| variables(c, out)),
        _ => out.push(e),
    }
}

fn fraction(e: &Expr, vars: &[&Expr]) -> Option<(Poly, Poly)> {
    Some(match e {
        Expr::Num(b) if small(f64::from_bits(*b)) => (constant(f64::from_bits(*b)), constant(1.0)),
        Expr::Un(Un::Neg, a) => {
            let (n, d) = fraction(a, vars)?;
            (add(&Poly::new(), &n, -1.0)?, d)
        }
        Expr::Bin(op, a, b) => {
            let ((an, ad), (bn, bd)) = (fraction(a, vars)?, fraction(b, vars)?);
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
        _ => {
            let v = vars.binary_search(&e).expect("collected before");
            (Poly::from([(vec![(v, 1)], 1.0)]), constant(1.0))
        }
    })
}

fn power(t: &Powers, v: usize) -> u32 {
    t.iter().find(|(w, _)| *w == v).map_or(0, |(_, n)| *n)
}

/// The largest product that divides both.
fn shared(a: &Powers, b: &Powers) -> Powers {
    a.iter().map(|&(v, n)| (v, n.min(power(b, v)))).filter(|(_, n)| *n > 0).collect()
}

/// The largest product of variables that divides every term.
fn common(p: &Poly) -> Powers {
    let mut terms = p.keys();
    let first = terms.next().cloned().unwrap_or_default();
    terms.fold(first, |acc, t| shared(&acc, t))
}

fn divide(p: &Poly, by: &Powers) -> Poly {
    p.iter().map(|(t, c)| (t.iter().map(|&(v, n)| (v, n - power(by, v))).filter(|(_, n)| *n > 0).collect(), *c)).collect()
}

fn bin(op: Bin, a: Expr, b: Expr) -> Expr {
    Expr::Bin(op, Box::new(a), Box::new(b))
}

fn product(coefficient: f64, powers: &Powers, vars: &[&Expr]) -> Expr {
    let mut factors: Vec<Expr> = if coefficient == 1.0 { vec![] } else { vec![num(coefficient)] };
    factors.extend(powers.iter().flat_map(|(v, n)| std::iter::repeat_n(vars[*v].clone(), *n as usize)));
    factors.into_iter().reduce(|a, b| bin(Bin::Mul, a, b)).unwrap_or(num(1.0))
}

/// `common factor * (sum of the rest)`.
fn write(p: &Poly, vars: &[&Expr]) -> Expr {
    let outside = common(p);
    let sum = divide(p, &outside)
        .iter()
        .map(|(t, c)| (product(c.abs(), t, vars), *c < 0.0))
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
        (false, s) if *s == num(1.0) => product(1.0, &outside, vars),
        _ => bin(Bin::Mul, product(1.0, &outside, vars), sum),
    }
}

/// `e` as one simplified fraction; `None` if that has too many terms or divides by zero.
pub fn as_fraction(e: &Expr) -> Option<Expr> {
    let mut vars = Vec::new();
    variables(e, &mut vars);
    vars.sort();
    vars.dedup();
    let (n, d) = fraction(e, &vars)?;
    let both = shared(&common(&n), &common(&d));
    let (mut n, mut d) = (divide(&n, &both), divide(&d, &both));
    // A coefficient that divides everything, such as 2 / (2 + 2x). None: the divisor is 0.
    let scale = *d.values().next()?;
    if [&n, &d].iter().all(|p| p.values().all(|c| small(c / scale) && c / scale * scale == *c)) {
        n.values_mut().chain(d.values_mut()).for_each(|c| *c /= scale);
    }
    Some(if d == constant(1.0) { write(&n, &vars) } else { bin(Bin::Div, write(&n, &vars), write(&d, &vars)) })
}
