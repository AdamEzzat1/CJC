use cjc_evolve::{Fitness, Reject};

use crate::expr::Tape;
use crate::Formula;

/// A function to improve.
#[derive(Debug, Clone, Copy)]
pub struct Target {
    pub name: &'static str,
    /// The formula in CJC today, where every search starts.
    pub today: &'static str,
    /// A good formula that a person found. The searches never see it.
    pub known: &'static str,
}

/// `c = sqrt(2/pi)`, as `cjc-ad` computes it, and GELU's cubic constant.
pub const TARGETS: [Target; 4] = [
    Target {
        name: "gelu",
        today: "(* (* 0.5 x) (+ 1 (tanh (* 0.7978845608028654 (+ x (* (* (* 0.044715 x) x) x))))))",
        known: "(/ x (+ 1 (exp (* -2 (* 0.7978845608028654 (+ x (* (* (* 0.044715 x) x) x)))))))",
    },
    Target {
        name: "silu_slope",
        today: "(* (/ 1 (+ 1 (exp (neg x)))) (+ 1 (* x (- 1 (/ 1 (+ 1 (exp (neg x))))))))",
        known: "(* (/ 1 (+ 1 (exp (neg x)))) (+ 1 (* x (/ 1 (+ 1 (exp x))))))",
    },
    Target {
        name: "mish",
        today: "(* x (tanh (log1p (exp x))))",
        known: "(if-negative (* x (/ (* (exp x) (+ 2 (exp x))) (+ 2 (* (exp x) (+ 2 (exp x)))))) \
                (* x (/ (+ 1 (* 2 (exp (neg x)))) (+ (+ 1 (* 2 (exp (neg x)))) (* (* 2 (exp (neg x))) (exp (neg x)))))))",
    },
    // Today's formula also overflows to `0 * inf`, a NaN, for |x| above about 1e154.
    Target {
        name: "gelu_slope",
        today: "(+ (* 0.5 (+ 1 (tanh (* 0.7978845608028654 (+ x (* (* (* 0.044715 x) x) x)))))) (* (* (* 0.5 x) (- 1 (* (tanh (* 0.7978845608028654 (+ x (* (* (* 0.044715 x) x) x)))) (tanh (* 0.7978845608028654 (+ x (* (* (* 0.044715 x) x) x))))))) (* 0.7978845608028654 (+ 1 (* (* 0.134145 x) x)))))",
        known: "(if-negative (/ (+ (exp (* 2 (* 0.7978845608028654 (+ x (* (* (* 0.044715 x) x) x))))) (/ (* 1.5957691216057308 (+ (* (exp (* 2 (* 0.7978845608028654 (+ x (* (* (* 0.044715 x) x) x))))) x) (* 0.134145 (* (* (* (exp (* 2 (* 0.7978845608028654 (+ x (* (* (* 0.044715 x) x) x))))) x) x) x)))) (+ 1 (exp (* 2 (* 0.7978845608028654 (+ x (* (* (* 0.044715 x) x) x)))))))) (+ 1 (exp (* 2 (* 0.7978845608028654 (+ x (* (* (* 0.044715 x) x) x))))))) (/ (+ 1 (/ (* 1.5957691216057308 (+ (* (exp (* -2 (* 0.7978845608028654 (+ x (* (* (* 0.044715 x) x) x))))) x) (* 0.134145 (* (* (* (exp (* -2 (* 0.7978845608028654 (+ x (* (* (* 0.044715 x) x) x))))) x) x) x)))) (+ 1 (exp (* -2 (* 0.7978845608028654 (+ x (* (* (* 0.044715 x) x) x)))))))) (+ 1 (exp (* -2 (* 0.7978845608028654 (+ x (* (* (* 0.044715 x) x) x))))))))",
    },
];

pub fn target(name: &str) -> Option<&'static Target> {
    TARGETS.iter().find(|t| t.name == name)
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Point {
    pub region: usize,
    pub x: f64,
    /// The reference is `hi + lo`.
    pub hi: f64,
    pub lo: f64,
    /// How much the function amplifies an error of its input, at least 1.
    pub condition: f64,
}

/// The points of one target from a file of `oracles/formula_refs.py`.
pub fn points(text: &str, target: &str) -> Result<Vec<Point>, String> {
    let mut out = Vec::new();
    for line in text.lines().filter(|l| !l.starts_with('#')) {
        let f: Vec<&str> = line.split(' ').collect();
        let [name, region, x, hi, lo, condition] = f[..] else { return Err(format!("not a point: {line}")) };
        if name != target {
            continue;
        }
        let bits = |h: &str| u64::from_str_radix(h, 16).map(f64::from_bits).map_err(|e| format!("{e}: {line}"));
        out.push(Point {
            region: region.parse().map_err(|e| format!("{e}: {line}"))?,
            x: bits(x)?,
            hi: bits(hi)?,
            lo: bits(lo)?,
            condition: condition.parse::<f64>().map_err(|e| format!("{e}: {line}"))?.max(1.0),
        });
    }
    if out.is_empty() {
        return Err(format!("no points for {target}"));
    }
    Ok(out)
}

/// Error of `got` in ulps of the reference. Infinite for NaN and for a wrong infinity.
pub fn ulps(got: f64, p: &Point) -> f64 {
    let e = ((got - p.hi) - p.lo).abs() / ulp(p.hi);
    if e.is_nan() { f64::INFINITY } else { e }
}

fn ulp(x: f64) -> f64 {
    let x = x.abs();
    f64::from_bits(x.to_bits() + 1) - x
}

/// No error counts for more than this many bits: all of them are wrong then.
const LOST: f64 = 64.0;

/// Lost bits, after allowing for the condition number. 0 is a perfect result, 1 is one ulp.
pub fn lost_bits(got: f64, p: &Point) -> f64 {
    (1.0 + ulps(got, p) / p.condition).log2().min(LOST)
}

/// For each region, the mean lost bits of its worst quarter. A mean over all points would hide
/// a few bad ones; the single worst one is mostly luck. 0 for a region without points.
pub fn regions(f: &Formula, points: &[Point]) -> Vec<f64> {
    let count = points.iter().map(|p| p.region).max().map_or(0, |r| r + 1);
    let mut lost = vec![Vec::new(); count];
    let (mut neg, mut pos) = (Tape::new(&f.neg), f.pos.as_ref().map(Tape::new));
    for p in points {
        let got = match &mut pos {
            Some(t) if !(p.x < 0.0) => t.eval(p.x),
            _ => neg.eval(p.x),
        };
        lost[p.region].push(lost_bits(got, p));
    }
    lost.into_iter()
        .map(|mut l| {
            l.sort_by(|a, b| b.total_cmp(a));
            l.truncate(l.len().div_ceil(4));
            l.iter().sum::<f64>() / l.len().max(1) as f64
        })
        .collect()
}

/// Two objectives: lost bits in the worst region, in steps of 0.05, and cost.
pub fn score(f: &Formula, points: &[Point]) -> Result<Fitness, Reject> {
    f.check_size().map_err(|e| Reject::new(1, e))?;
    let cases = regions(f, points);
    let worst = cases.iter().fold(0.0f64, |a, &b| a.max(b));
    Ok(Fitness { objectives: vec![(worst * 20.0).ceil() / 20.0, f.cost()], cases, cell: f.kind() })
}
