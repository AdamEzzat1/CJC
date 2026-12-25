//! Identities of the real numbers. General ones only: no rule names a target or holds the
//! answer for one. A rule that makes `ln (exp a)` or `1 * a` from any `a` is left out: it fits
//! everywhere and fills formulas with nothing.

use std::sync::OnceLock;

use crate::expr::{num, pattern, Bin, Expr, Part};
use crate::fraction::as_fraction;
use cjc_evolve::Rng;

/// Each is used in both directions, except from a single hole or constant, and where a hole
/// would have to be invented.
pub const IDENTITIES: [(&str, &str); 41] = [
    ("(+ a b)", "(+ b a)"),
    ("(* a b)", "(* b a)"),
    ("(+ (+ a b) c)", "(+ a (+ b c))"),
    ("(* (* a b) c)", "(* a (* b c))"),
    ("(- a b)", "(+ a (neg b))"),
    ("(neg (neg a))", "a"),
    ("(neg (+ a b))", "(+ (neg a) (neg b))"),
    ("(neg (* a b))", "(* (neg a) b)"),
    ("(neg (/ a b))", "(/ (neg a) b)"),
    ("(* -1 a)", "(neg a)"),
    ("(* a (+ b c))", "(+ (* a b) (* a c))"),
    ("(* a (+ 1 b))", "(+ a (* a b))"),
    ("(/ (+ a b) c)", "(+ (/ a c) (/ b c))"),
    ("(* a (/ b c))", "(/ (* a b) c)"),
    ("(/ a (/ b c))", "(/ (* a c) b)"),
    ("(/ (/ a b) c)", "(/ a (* b c))"),
    ("(+ (/ a b) c)", "(/ (+ a (* c b)) b)"),
    ("(* 1 a)", "a"),
    ("(/ a 1)", "a"),
    ("(+ a 0)", "a"),
    ("(/ a a)", "1"),
    ("(- a a)", "0"),
    ("(+ a (neg a))", "0"),
    ("(+ a a)", "(* 2 a)"),
    ("(+ (+ a b) (neg b))", "a"),
    ("(- (+ a b) a)", "b"),
    ("(- (+ a b) (+ a c))", "(- b c)"),
    ("(/ (* a b) (* c b))", "(/ a c)"),
    ("(exp (neg a))", "(/ 1 (exp a))"),
    ("(exp a)", "(/ 1 (exp (neg a)))"),
    ("(exp (+ a b))", "(* (exp a) (exp b))"),
    ("(exp (* 2 a))", "(* (exp a) (exp a))"),
    ("(exp (ln a))", "a"),
    ("(ln (exp a))", "a"),
    ("(expm1 a)", "(- (exp a) 1)"),
    ("(log1p a)", "(ln (+ 1 a))"),
    ("(tanh a)", "(/ (- (exp a) (exp (neg a))) (+ (exp a) (exp (neg a))))"),
    ("(tanh a)", "(/ (- (exp (* 2 a)) 1) (+ (exp (* 2 a)) 1))"),
    ("(tanh a)", "(/ (- 1 (exp (* -2 a))) (+ 1 (exp (* -2 a))))"),
    ("(tanh (neg a))", "(neg (tanh a))"),
    // Multiply above and below by e^-b.
    ("(/ a (+ c (exp b)))", "(/ (* a (exp (neg b))) (+ (* c (exp (neg b))) 1))"),
];

fn holes(e: &Expr, out: &mut Vec<char>) {
    if let Expr::Hole(c) = e {
        out.push(*c);
    }
    e.children().into_iter().for_each(|c| holes(c, out));
}

/// Every usable direction, as `(from, to)`.
pub fn directed() -> &'static [(Expr, Expr)] {
    static RULES: OnceLock<Vec<(Expr, Expr)>> = OnceLock::new();
    RULES.get_or_init(|| {
        let both = IDENTITIES.iter().flat_map(|(l, r)| [(pattern(l), pattern(r)), (pattern(r), pattern(l))]);
        both.filter(|(from, to)| {
            let (mut known, mut used) = (vec![], vec![]);
            holes(from, &mut known);
            holes(to, &mut used);
            from.size() > 1 && used.iter().all(|h| known.contains(h))
        })
        .collect()
    })
}

type Bound<'a> = [Option<&'a Expr>; 4];

fn matches<'a>(p: &Expr, e: &'a Expr, bound: &mut Bound<'a>) -> bool {
    match (p, e) {
        (Expr::Hole(c), _) => {
            let slot = &mut bound[(*c as u8 - b'a') as usize];
            match slot {
                Some(old) => **old == *e,
                None => {
                    *slot = Some(e);
                    true
                }
            }
        }
        (Expr::Un(o, a), Expr::Un(q, b)) => o == q && matches(a, b, bound),
        (Expr::Bin(o, a, b), Expr::Bin(q, c, d)) => o == q && matches(a, c, bound) && matches(b, d, bound),
        _ => p == e,
    }
}

fn fill(p: &Expr, bound: &Bound) -> Expr {
    match p {
        Expr::Hole(c) => bound[(*c as u8 - b'a') as usize].expect("bound by the other side").clone(),
        Expr::Un(o, a) => Expr::Un(*o, Box::new(fill(a, bound))),
        Expr::Bin(o, a, b) => Expr::Bin(*o, Box::new(fill(a, bound)), Box::new(fill(b, bound))),
        _ => p.clone(),
    }
}

pub fn apply((from, to): &(Expr, Expr), e: &Expr) -> Option<Expr> {
    let mut bound = [None; 4];
    matches(from, e, &mut bound).then(|| fill(to, &bound))
}

/// One change at a random place: in one of four cases, that place as one fraction; otherwise a
/// rule that fits somewhere, at one of its places. A part that occurs several times is one place,
/// and changes everywhere or, half of the time, at one occurrence: otherwise most changes would
/// go to whatever is repeated most.
pub fn rewrite(e: &Expr, rng: &mut Rng) -> Expr {
    let parts = e.parts().list;
    let put = |old: &Part, new: &Expr, rng: &mut Rng| {
        let at = &old.places;
        fold(&if at.len() > 1 && rng.below(2) == 0 { e.with(at[rng.below(at.len())], new) } else { e.replace(old.expr, new) })
    };
    if rng.below(4) == 0 {
        let part = &parts[rng.below(parts.len())];
        return as_fraction(part.expr).map_or(e.clone(), |new| put(part, &new, rng));
    }
    let rules = directed();
    // Some rule fits almost every expression; a lone `x` or a number has none.
    for _ in 0..1000 {
        let rule = &rules[rng.below(rules.len())];
        let fits: Vec<_> = parts.iter().filter(|p| matches(&rule.0, p.expr, &mut [None; 4])).collect();
        if !fits.is_empty() {
            let part = fits[rng.below(fits.len())];
            return put(part, &apply(rule, part.expr).expect("it fits"), rng);
        }
    }
    e.clone()
}

/// Multiples of 1/64 below 64: sums and products of two are exact.
pub(crate) fn small(v: f64) -> bool {
    v.abs() < 64.0 && (v * 64.0).fract() == 0.0
}

/// Compute operations on small numbers whose result is exact, such as `2 * 0.5`.
pub fn fold(e: &Expr) -> Expr {
    match e {
        Expr::Un(o, a) => {
            let a = fold(a);
            match (o, &a) {
                (crate::expr::Un::Neg, Expr::Num(b)) => num(-f64::from_bits(*b)),
                _ => Expr::Un(*o, Box::new(a)),
            }
        }
        Expr::Bin(o, a, b) => {
            let (a, b) = (fold(a), fold(b));
            if let (Expr::Num(p), Expr::Num(q)) = (&a, &b) {
                let (p, q) = (f64::from_bits(*p), f64::from_bits(*q));
                let r = match o {
                    Bin::Add => p + q,
                    Bin::Sub => p - q,
                    Bin::Mul => p * q,
                    Bin::Div => p / q,
                };
                // `+ 0.0`: no -0.0, which would be a different constant.
                if small(p) && small(q) && small(r) && (*o != Bin::Div || r * q == p) {
                    return num(r + 0.0);
                }
            }
            Expr::Bin(*o, Box::new(a), Box::new(b))
        }
        _ => e.clone(),
    }
}
