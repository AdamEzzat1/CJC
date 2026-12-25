use std::collections::BTreeMap;
use std::fmt;

use cjc_repro::dmath;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Un {
    Neg,
    Exp,
    Expm1,
    Ln,
    Log1p,
    Tanh,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Bin {
    Add,
    Sub,
    Mul,
    Div,
}

impl Un {
    fn of(self, a: f64) -> f64 {
        match self {
            Un::Neg => -a,
            Un::Exp => dmath::exp(a),
            Un::Expm1 => dmath::exp_m1(a),
            Un::Ln => dmath::ln(a),
            Un::Log1p => dmath::ln_1p(a),
            Un::Tanh => dmath::tanh(a),
        }
    }
}

impl Bin {
    fn of(self, a: f64, b: f64) -> f64 {
        match self {
            Bin::Add => a + b,
            Bin::Sub => a - b,
            Bin::Mul => a * b,
            Bin::Div => a / b,
        }
    }
}

pub const UN: [(Un, &str); 6] = [
    (Un::Neg, "neg"),
    (Un::Exp, "exp"),
    (Un::Expm1, "expm1"),
    (Un::Ln, "ln"),
    (Un::Log1p, "log1p"),
    (Un::Tanh, "tanh"),
];
pub const BIN: [(Bin, &str); 4] = [(Bin::Add, "+"), (Bin::Sub, "-"), (Bin::Mul, "*"), (Bin::Div, "/")];

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub enum Expr {
    X,
    /// A constant, by its bits.
    Num(u64),
    /// A hole in a rule's pattern; never in a candidate.
    Hole(char),
    Un(Un, Box<Expr>),
    Bin(Bin, Box<Expr>, Box<Expr>),
}

pub fn num(v: f64) -> Expr {
    Expr::Num(v.to_bits())
}

impl Expr {
    /// Plain IEEE operations in the order written, and CJC's deterministic math functions.
    pub fn eval(&self, x: f64) -> f64 {
        match self {
            Expr::X => x,
            Expr::Num(b) => f64::from_bits(*b),
            Expr::Hole(_) => unreachable!("a pattern is not evaluated"),
            Expr::Un(op, a) => op.of(a.eval(x)),
            Expr::Bin(op, a, b) => op.of(a.eval(x), b.eval(x)),
        }
    }

    pub fn children(&self) -> Vec<&Expr> {
        match self {
            Expr::Un(_, a) => vec![a],
            Expr::Bin(_, a, b) => vec![a, b],
            _ => vec![],
        }
    }

    pub fn size(&self) -> usize {
        1 + self.children().iter().map(|c| c.size()).sum::<usize>()
    }

    /// The different nodes, children first, each with its places as [`Expr::with`] counts them.
    pub fn parts(&self) -> Parts<'_> {
        let mut parts = Parts { list: Vec::new(), all: 0, known: BTreeMap::new() };
        parts.add(self);
        parts
    }

    /// This expression with the `n`-th of its nodes replaced, counted depth first, itself first.
    pub fn with(&self, n: usize, new: &Expr) -> Expr {
        if n == 0 {
            return new.clone();
        }
        let n = n - 1;
        match self {
            Expr::Un(op, a) => Expr::Un(*op, Box::new(a.with(n, new))),
            Expr::Bin(op, a, b) if n < a.size() => Expr::Bin(*op, Box::new(a.with(n, new)), b.clone()),
            Expr::Bin(op, a, b) => Expr::Bin(*op, a.clone(), Box::new(b.with(n - a.size(), new))),
            _ => panic!("no such node"),
        }
    }

    /// This expression with every `old` in it replaced.
    pub fn replace(&self, old: &Expr, new: &Expr) -> Expr {
        match self {
            _ if self == old => new.clone(),
            Expr::Un(op, a) => Expr::Un(*op, Box::new(a.replace(old, new))),
            Expr::Bin(op, a, b) => Expr::Bin(*op, Box::new(a.replace(old, new)), Box::new(b.replace(old, new))),
            _ => self.clone(),
        }
    }

    /// Weighted operations. An operation that occurs twice counts once, and one on constants
    /// only counts nothing: a compiler would do the same.
    fn cost(&self) -> u32 {
        let own = |p: &Part| match p.expr {
            _ if !p.has_x => 0,
            Expr::Un(Un::Neg, _) => 1,
            Expr::Un(..) => 20,
            Expr::Bin(Bin::Div, ..) => 4,
            Expr::Bin(..) => 1,
            _ => 0,
        };
        self.parts().list.iter().map(own).sum()
    }
}

/// One of the different nodes of an expression.
pub struct Part<'a> {
    pub expr: &'a Expr,
    pub places: Vec<usize>,
    has_x: bool,
    /// Its children, as places in [`Parts::list`].
    children: [usize; 2],
}

pub struct Parts<'a> {
    pub list: Vec<Part<'a>>,
    /// How many nodes there are, equal ones included.
    pub all: usize,
    /// Two nodes are equal if their operations and their children's numbers are. Comparing
    /// numbers instead of whole subtrees made the search several times faster.
    known: BTreeMap<(u8, u64, usize, usize), usize>,
}

impl<'a> Parts<'a> {
    fn add(&mut self, expr: &'a Expr) -> usize {
        let place = self.all;
        self.all += 1;
        let (kind, value, children) = match expr {
            Expr::X => (0, 0, [0; 2]),
            Expr::Num(bits) => (1, *bits, [0; 2]),
            Expr::Hole(c) => (2, *c as u64, [0; 2]),
            Expr::Un(op, a) => (3, *op as u64, [self.add(a), 0]),
            Expr::Bin(op, a, b) => (4, *op as u64, [self.add(a), self.add(b)]),
        };
        let next = self.list.len();
        let i = *self.known.entry((kind, value, children[0], children[1])).or_insert(next);
        if i == next {
            let has_x = match expr {
                Expr::Un(..) => self.list[children[0]].has_x,
                Expr::Bin(..) => children.iter().any(|c| self.list[*c].has_x),
                _ => *expr == Expr::X,
            };
            self.list.push(Part { expr, places: vec![], has_x, children });
        }
        self.list[i].places.push(place);
        i
    }
}

#[derive(Clone, Copy)]
enum Step {
    X,
    Num(f64),
    Un(Un, usize),
    Bin(Bin, usize, usize),
}

/// An expression as a list of steps, each different one once. Same bits as [`Expr::eval`],
/// without computing an `exp` that occurs five times five times.
pub struct Tape {
    steps: Vec<Step>,
    values: Vec<f64>,
}

impl Tape {
    pub fn new(e: &Expr) -> Tape {
        let step = |p: &Part| match p.expr {
            Expr::X => Step::X,
            Expr::Num(b) => Step::Num(f64::from_bits(*b)),
            Expr::Hole(_) => unreachable!("a pattern is not evaluated"),
            Expr::Un(op, _) => Step::Un(*op, p.children[0]),
            Expr::Bin(op, ..) => Step::Bin(*op, p.children[0], p.children[1]),
        };
        let steps: Vec<Step> = e.parts().list.iter().map(step).collect();
        Tape { values: vec![0.0; steps.len()], steps }
    }

    pub fn eval(&mut self, x: f64) -> f64 {
        for i in 0..self.steps.len() {
            self.values[i] = match self.steps[i] {
                Step::X => x,
                Step::Num(v) => v,
                Step::Un(op, a) => op.of(self.values[a]),
                Step::Bin(op, a, b) => op.of(self.values[a], self.values[b]),
            };
        }
        self.values[self.values.len() - 1]
    }
}

/// An expression, or one for `x < 0` and one for the rest.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub struct Formula {
    pub neg: Expr,
    /// `None`: `neg` everywhere.
    pub pos: Option<Expr>,
}

impl Formula {
    pub fn eval(&self, x: f64) -> f64 {
        match &self.pos {
            Some(p) if !(x < 0.0) => p.eval(x),
            _ => self.neg.eval(x),
        }
    }

    /// All nodes, and different nodes in the larger branch: a part that occurs five times is read
    /// five times but computed once.
    pub fn size(&self) -> (usize, usize) {
        let mut size = (0, 0);
        for branch in [Some(&self.neg), self.pos.as_ref()].into_iter().flatten() {
            let parts = branch.parts();
            size.0 += parts.all;
            size.1 = size.1.max(parts.list.len());
        }
        size
    }

    /// Refuses a formula that is too large. [`MAX_SIZE`] alone would not bound the text.
    pub fn check_size(&self) -> Result<(), String> {
        match self.size() {
            (_, n) if n > MAX_SIZE => Err(format!("{n} different nodes in a branch, at most {MAX_SIZE}")),
            (n, _) if n > MAX_TEXT => Err(format!("{n} nodes, at most {MAX_TEXT}")),
            _ => Ok(()),
        }
    }

    /// The mean of the two branches, plus one for the test: half of the inputs take each, and
    /// making one of them cheaper has to count.
    pub fn cost(&self) -> f64 {
        let cost = |e: &Expr| e.cost() as f64;
        self.pos.as_ref().map_or(cost(&self.neg), |p| 1.0 + (cost(p) + cost(&self.neg)) / 2.0)
    }
}

impl Formula {
    /// What the formula is made of: how many different `exp`, `expm1`, logarithms, `tanh` and
    /// divisions it has, each up to 2.
    pub fn kind(&self) -> Vec<u32> {
        let mut count = vec![0; 5];
        for branch in [Some(&self.neg), self.pos.as_ref()].into_iter().flatten() {
            for p in branch.parts().list {
                match p.expr {
                    Expr::Un(Un::Exp, _) => count[0] += 1,
                    Expr::Un(Un::Expm1, _) => count[1] += 1,
                    Expr::Un(Un::Ln | Un::Log1p, _) => count[2] += 1,
                    Expr::Un(Un::Tanh, _) => count[3] += 1,
                    Expr::Bin(Bin::Div, ..) => count[4] += 1,
                    _ => {}
                }
            }
        }
        count.into_iter().map(|c| c.min(2)).collect()
    }
}

impl cjc_evolve::Genome for Formula {
    fn text(&self) -> String {
        self.to_string()
    }
}

impl fmt::Display for Expr {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Expr::X => write!(f, "x"),
            Expr::Num(b) => write!(f, "{}", f64::from_bits(*b)),
            Expr::Hole(c) => write!(f, "{c}"),
            Expr::Un(op, a) => write!(f, "({} {a})", UN.iter().find(|(o, _)| o == op).expect("listed").1),
            Expr::Bin(op, a, b) => write!(f, "({} {a} {b})", BIN.iter().find(|(o, _)| o == op).expect("listed").1),
        }
    }
}

impl fmt::Display for Formula {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match &self.pos {
            None => write!(f, "{}", self.neg),
            Some(p) => write!(f, "(if-negative {} {p})", self.neg),
        }
    }
}

/// Largest formula accepted, in different nodes per branch and in all nodes, and deepest nesting.
pub const MAX_SIZE: usize = 60;
const MAX_TEXT: usize = 1000;
const MAX_DEPTH: usize = 40;

/// Read a formula. `holes`: allow the letters a to d, for patterns.
fn parse_expr(tokens: &mut std::slice::Iter<'_, String>, holes: bool, depth: usize) -> Result<Expr, String> {
    if depth > MAX_DEPTH {
        return Err("nested too deeply".into());
    }
    let t = tokens.next().ok_or("ends too early")?;
    if t != "(" {
        if t == "x" {
            return Ok(Expr::X);
        }
        if let (true, Some(c @ 'a'..='d'), 1) = (holes, t.chars().next(), t.len()) {
            return Ok(Expr::Hole(c));
        }
        return match t.parse::<f64>() {
            Ok(v) if v.is_finite() => Ok(num(v)),
            _ => Err(format!("not a number: {t}")),
        };
    }
    let op = tokens.next().ok_or("ends too early")?;
    let mut arg = || parse_expr(tokens, holes, depth + 1).map(Box::new);
    let e = if let Some((op, _)) = UN.iter().find(|(_, n)| n == op) {
        Expr::Un(*op, arg()?)
    } else if let Some((op, _)) = BIN.iter().find(|(_, n)| n == op) {
        Expr::Bin(*op, arg()?, arg()?)
    } else {
        return Err(format!("no operation {op}"));
    };
    match tokens.next() {
        Some(t) if t == ")" => Ok(e),
        _ => Err(format!("{op}: too many arguments, or no closing bracket")),
    }
}

fn tokens(text: &str) -> Vec<String> {
    text.replace('(', " ( ").replace(')', " ) ").split_whitespace().map(String::from).collect()
}

/// A pattern of a rule.
pub fn pattern(text: &str) -> Expr {
    let t = tokens(text);
    let mut it = t.iter();
    let e = parse_expr(&mut it, true, 0).unwrap_or_else(|e| panic!("{text}: {e}"));
    assert!(it.next().is_none(), "{text}: text after the end");
    e
}

impl std::str::FromStr for Formula {
    type Err = String;
    fn from_str(text: &str) -> Result<Formula, String> {
        let t = tokens(text);
        let mut it = t.iter();
        let f = if t.len() > 2 && t[1] == "if-negative" {
            let mut it2 = t[2..t.len() - 1].iter();
            let f = Formula { neg: parse_expr(&mut it2, false, 0)?, pos: Some(parse_expr(&mut it2, false, 0)?) };
            if t[t.len() - 1] != ")" {
                return Err("no closing bracket".into());
            }
            it = it2;
            f
        } else {
            Formula { neg: parse_expr(&mut it, false, 0)?, pos: None }
        };
        match it.next() {
            Some(t) => Err(format!("text after the end: {t}")),
            None => f.check_size().map(|()| f),
        }
    }
}
