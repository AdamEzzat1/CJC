//! Terms over Int, Float and Bool, and what they evaluate to.

use std::fmt;
use std::rc::Rc;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Kind {
    Int,
    Float,
    Bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum BinOp {
    Add,
    Sub,
    Mul,
    Div,
    Mod,
    Eq,
    Ne,
    Lt,
    Gt,
    Le,
    Ge,
    And,
    Or,
    BitAnd,
    BitOr,
    BitXor,
    Shl,
    Shr,
}

/// `**` is missing: its Float form is a library function that Z3 does not know.
pub const BINOPS: [(BinOp, &str); 18] = [
    (BinOp::Add, "+"),
    (BinOp::Sub, "-"),
    (BinOp::Mul, "*"),
    (BinOp::Div, "/"),
    (BinOp::Mod, "%"),
    (BinOp::Eq, "=="),
    (BinOp::Ne, "!="),
    (BinOp::Lt, "<"),
    (BinOp::Gt, ">"),
    (BinOp::Le, "<="),
    (BinOp::Ge, ">="),
    (BinOp::And, "&&"),
    (BinOp::Or, "||"),
    (BinOp::BitAnd, "&"),
    (BinOp::BitOr, "|"),
    (BinOp::BitXor, "^"),
    (BinOp::Shl, "<<"),
    (BinOp::Shr, ">>"),
];

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum UnOp {
    Neg,
    Not,
    BitNot,
}

pub const UNOPS: [(UnOp, &str); 3] = [(UnOp::Neg, "-"), (UnOp::Not, "!"), (UnOp::BitNot, "~")];

/// An operator with the kinds of its operands, so a node alone tells its own kind and a pattern
/// only matches operands of the right kind.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Op {
    /// The kind, and 0 for `x`, 1 for `y`.
    Var(Kind, u8),
    Int(i64),
    /// Bits.
    Float(u64),
    Bool(bool),
    Un(UnOp, Kind),
    Bin(BinOp, Kind, Kind),
}

impl Op {
    /// `None` if the operator does not take these kinds, which is an error in CJC.
    pub fn bin(op: BinOp, l: Kind, r: Kind) -> Option<Op> {
        use BinOp::*;
        let ok = match op {
            And | Or => l == Kind::Bool && r == Kind::Bool,
            BitAnd | BitOr | BitXor | Shl | Shr => l == Kind::Int && r == Kind::Int,
            Eq | Ne => (l == Kind::Bool) == (r == Kind::Bool),
            _ => l != Kind::Bool && r != Kind::Bool,
        };
        ok.then_some(Op::Bin(op, l, r))
    }

    pub fn un(op: UnOp, k: Kind) -> Option<Op> {
        let ok = match op {
            UnOp::Neg => k != Kind::Bool,
            UnOp::Not => k == Kind::Bool,
            UnOp::BitNot => k == Kind::Int,
        };
        ok.then_some(Op::Un(op, k))
    }

    pub fn kind(self) -> Kind {
        use BinOp::*;
        match self {
            Op::Var(k, _) | Op::Un(_, k) => k,
            Op::Int(_) => Kind::Int,
            Op::Float(_) => Kind::Float,
            Op::Bool(_) => Kind::Bool,
            Op::Bin(Eq | Ne | Lt | Gt | Le | Ge | And | Or, ..) => Kind::Bool,
            Op::Bin(_, Kind::Int, Kind::Int) => Kind::Int,
            Op::Bin(..) => Kind::Float,
        }
    }

    /// Whether it can fail when its operands do not: Int `/` and `%` by zero, and overflow.
    pub fn can_fail(self) -> bool {
        use BinOp::*;
        matches!(self, Op::Bin(Add | Sub | Mul | Div | Mod, Kind::Int, Kind::Int) | Op::Un(UnOp::Neg, Kind::Int))
    }

    /// As in the `egraph` pass (`MirCost`): multiply, divide and remainder count 2.
    pub fn cost(self) -> usize {
        1 + usize::from(matches!(self, Op::Bin(BinOp::Mul | BinOp::Div | BinOp::Mod, ..)))
    }
}

/// A result. Floats are bits, with one NaN, because no CJC program can tell NaNs apart (C-70).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Value {
    Int(i64),
    Float(u64),
    Bool(bool),
    /// `/` by zero, `%` by zero, a result that does not fit.
    DivError,
    ModError,
    Overflow,
}

impl Value {
    pub fn float(x: f64) -> Value {
        Value::Float(if x.is_nan() { f64::NAN.to_bits() } else { x.to_bits() })
    }

    pub fn failed(self) -> bool {
        matches!(self, Value::DivError | Value::ModError | Value::Overflow)
    }

    fn as_f64(self) -> f64 {
        match self {
            Value::Int(i) => i as f64,
            Value::Float(b) => f64::from_bits(b),
            _ => unreachable!("operators are typed"),
        }
    }
}

fn fits(result: Option<i64>) -> Value {
    result.map_or(Value::Overflow, Value::Int)
}

/// One operator on values, as `binop_int`, `binop_float` and `eval_unary` in `cjc-mir-exec`. A test
/// compares it with both executors. `&&` and `||` get both sides here; not reading the right one is
/// up to the caller.
pub fn apply(op: Op, a: Value, b: Value) -> Value {
    use BinOp::*;
    let left_decides = matches!((op, a), (Op::Bin(And, ..), Value::Bool(false)) | (Op::Bin(Or, ..), Value::Bool(true)));
    if a.failed() || left_decides {
        return a;
    }
    if b.failed() {
        return b;
    }
    match (op, a, b) {
        (Op::Un(UnOp::Neg, _), Value::Int(a), _) => fits(a.checked_neg()),
        (Op::Un(UnOp::Neg, _), a, _) => Value::float(-a.as_f64()),
        (Op::Un(UnOp::Not, _), Value::Bool(a), _) => Value::Bool(!a),
        (Op::Un(UnOp::BitNot, _), Value::Int(a), _) => Value::Int(!a),
        (Op::Bin(And | Or, ..), _, b) => b,
        (Op::Bin(op, ..), Value::Bool(a), Value::Bool(b)) => Value::Bool((a == b) == (op == Eq)),
        (Op::Bin(op, ..), Value::Int(a), Value::Int(b)) => match op {
            Add => fits(a.checked_add(b)),
            Sub => fits(a.checked_sub(b)),
            Mul => fits(a.checked_mul(b)),
            Div if b == 0 => Value::DivError,
            Div => fits(a.checked_div(b)),
            Mod if b == 0 => Value::ModError,
            Mod => Value::Int(a.wrapping_rem(b)),
            Eq => Value::Bool(a == b),
            Ne => Value::Bool(a != b),
            Lt => Value::Bool(a < b),
            Gt => Value::Bool(a > b),
            Le => Value::Bool(a <= b),
            Ge => Value::Bool(a >= b),
            BitAnd => Value::Int(a & b),
            BitOr => Value::Int(a | b),
            BitXor => Value::Int(a ^ b),
            Shl => Value::Int(a.wrapping_shl(b as u32)),
            Shr => Value::Int(a.wrapping_shr(b as u32)),
            And | Or => unreachable!("handled above"),
        },
        (Op::Bin(op, ..), a, b) => {
            let (a, b) = (a.as_f64(), b.as_f64());
            match op {
                Add => Value::float(a + b),
                Sub => Value::float(a - b),
                Mul => Value::float(a * b),
                Div => Value::float(a / b),
                Mod => Value::float(a % b),
                Eq => Value::Bool(a == b),
                Ne => Value::Bool(a != b),
                Lt => Value::Bool(a < b),
                Gt => Value::Bool(a > b),
                Le => Value::Bool(a <= b),
                Ge => Value::Bool(a >= b),
                _ => unreachable!("Int or Bool only"),
            }
        }
        _ => unreachable!("operators are typed"),
    }
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct Term {
    pub op: Op,
    pub kids: Vec<Rc<Term>>,
}

impl Term {
    pub fn new(op: Op, kids: Vec<Rc<Term>>) -> Rc<Term> {
        Rc::new(Term { op, kids })
    }

    pub fn size(&self) -> usize {
        1 + self.kids.iter().map(|k| k.size()).sum::<usize>()
    }

    pub fn cost(&self) -> usize {
        self.op.cost() + self.kids.iter().map(|k| k.cost()).sum::<usize>()
    }

    /// Variables in the order in which they first occur.
    pub fn vars(&self) -> Vec<Op> {
        let mut out = Vec::new();
        self.visit(&mut |t| {
            if matches!(t.op, Op::Var(..)) && !out.contains(&t.op) {
                out.push(t.op);
            }
        });
        out
    }

    fn visit(&self, f: &mut impl FnMut(&Term)) {
        f(self);
        self.kids.iter().for_each(|k| k.visit(f));
    }

    /// The inverse of `Display`.
    pub fn parse(text: &str) -> Result<Rc<Term>, String> {
        fn go(s: &mut &str) -> Result<Rc<Term>, String> {
            *s = s.trim_start();
            let Some(rest) = s.strip_prefix('(') else {
                let end = s.find([' ', ')']).unwrap_or(s.len());
                let (word, rest) = s.split_at(end);
                *s = rest;
                let var = |k| Op::Var(k, u8::from(word.starts_with('y')));
                let op = match word {
                    "true" | "false" => Op::Bool(word == "true"),
                    "xi" | "yi" => var(Kind::Int),
                    "xf" | "yf" => var(Kind::Float),
                    "xb" | "yb" => var(Kind::Bool),
                    _ if word.contains('.') => Op::Float(word.parse::<f64>().map_err(|e| format!("{word}: {e}"))?.to_bits()),
                    _ => Op::Int(word.parse().map_err(|e| format!("{word}: {e}"))?),
                };
                return Ok(Term::new(op, vec![]));
            };
            *s = rest;
            let unary = UNOPS.iter().find(|u| s.starts_with(u.1));
            let kinds = |op: Option<Op>| op.ok_or("an operator with operands it does not take");
            let t = if let Some((op, name)) = unary {
                *s = &s[name.len()..];
                let a = go(s)?;
                Term::new(kinds(Op::un(*op, a.op.kind()))?, vec![a])
            } else {
                let a = go(s)?;
                *s = s.trim_start();
                let end = s.find(' ').ok_or("the text ends early")?;
                let (op, _) = BINOPS.iter().find(|b| b.1 == &s[..end]).ok_or(format!("no operator {}", &s[..end]))?;
                *s = &s[end..];
                let b = go(s)?;
                Term::new(kinds(Op::bin(*op, a.op.kind(), b.op.kind()))?, vec![a, b])
            };
            *s = s.trim_start().strip_prefix(')').ok_or("no `)`")?;
            Ok(t)
        }
        let mut s = text;
        let t = go(&mut s)?;
        if s.trim().is_empty() { Ok(t) } else { Err(format!("trailing text in {text}")) }
    }

    /// The result, and the variables read, in order.
    pub fn run(&self, env: &dyn Fn(Op) -> Value, read: &mut Vec<Op>) -> Value {
        match self.op {
            Op::Var(..) => {
                read.push(self.op);
                env(self.op)
            }
            Op::Int(i) => Value::Int(i),
            Op::Float(b) => Value::Float(b),
            Op::Bool(b) => Value::Bool(b),
            Op::Un(..) => {
                let a = self.kids[0].run(env, read);
                apply(self.op, a, a)
            }
            Op::Bin(op, ..) => {
                let a = self.kids[0].run(env, read);
                let stop = a.failed()
                    || op == BinOp::And && a == Value::Bool(false)
                    || op == BinOp::Or && a == Value::Bool(true);
                if stop {
                    return a;
                }
                let b = self.kids[1].run(env, read);
                apply(self.op, a, b)
            }
        }
    }
}

/// CJC source, which `oracles/rule_cert.py` also reads. Every operation has parentheses.
impl fmt::Display for Term {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        match self.op {
            Op::Var(k, i) => write!(f, "{}{}", ["x", "y"][i as usize], ["i", "f", "b"][k as usize]),
            Op::Int(i) => write!(f, "{i}"),
            Op::Float(b) => write!(f, "{:?}", f64::from_bits(b)),
            Op::Bool(b) => write!(f, "{b}"),
            Op::Un(op, _) => {
                let s = UNOPS.iter().find(|x| x.0 == op).expect("listed").1;
                write!(f, "({s}{})", self.kids[0])
            }
            Op::Bin(op, ..) => {
                let s = BINOPS.iter().find(|x| x.0 == op).expect("listed").1;
                write!(f, "({} {s} {})", self.kids[0], self.kids[1])
            }
        }
    }
}
