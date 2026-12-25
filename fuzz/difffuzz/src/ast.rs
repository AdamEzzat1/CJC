//! Typed programs and their CJC source form.

use std::collections::BTreeSet;
use std::fmt::Write;

/// Array lengths and tensor shapes are part of the type, so indices, axes,
/// broadcasting and `matmul` are valid by construction.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Ty {
    Int,
    Float,
    Bool,
    Str,
    Array(Box<Ty>, usize),
    Tensor(Vec<usize>),
}

impl Ty {
    pub fn tensor_len(&self) -> usize {
        match self {
            Ty::Tensor(s) => s.iter().product(),
            _ => panic!("not a tensor: {self:?}"),
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum Op {
    Int(i64),
    /// Finite value. NaN and infinities arise from arithmetic.
    Float(f64),
    Bool(bool),
    Str(String),
    /// `Tensor.from_vec([...], shape)`; the shape is the node's type.
    Tensor(Vec<f64>),
    /// `Tensor.randn(shape)`: the only practical source of a large tensor.
    Randn,
    /// `Tensor.from_vec(args[0], shape)`
    FromVec,
    Var(String),
    Bin(&'static str),
    Neg,
    Not,
    /// `(if c { a } else { b })`
    If,
    Array,
    /// `args[0][args[1]]`
    Index,
    /// Free function: a builtin or a generated helper.
    Call(String),
    /// `args[0].name(args[1..])`
    Method(&'static str),
    /// `args[0].name([dims])`, dims from the node's type.
    Reshape(&'static str),
    /// `args[0].get([i, j, ..])`
    Get(Vec<usize>),
    /// `args[0].set([i, j, ..], args[1])`
    Set(Vec<usize>),
    /// `tensor_slice(args[0], starts, ends)`, lengths from the node's type. The
    /// only operation that makes a view with an offset.
    Slice(Vec<usize>),
    /// `name(args)part`: a number from the result of a statistics function, such as
    /// `f_test(a, b).p_value`.
    Stat(&'static str, &'static str),
}

/// Tensors with at least this many elements are never written as literals.
pub const LARGE: usize = 4096;

#[derive(Debug, Clone, PartialEq)]
pub struct Expr {
    pub op: Op,
    pub args: Vec<Expr>,
    pub ty: Ty,
}

impl Expr {
    pub fn new(op: Op, args: Vec<Expr>, ty: Ty) -> Expr {
        Expr { op, args, ty }
    }

    /// The operation, for coverage counts and failure signatures. `None` for
    /// literals and variables.
    pub fn name(&self) -> Option<String> {
        let tensor = |i: usize| matches!(self.args[i].ty, Ty::Tensor(_));
        Some(match &self.op {
            Op::Bin(op) => match (tensor(0), tensor(1)) {
                (true, true) => format!("{op} tensor"),
                (true, false) => format!("tensor {op} scalar"),
                (false, true) => format!("scalar {op} tensor"),
                (false, false) => (*op).into(),
            },
            Op::Neg if tensor(0) => "neg tensor".into(),
            Op::Neg => "neg".into(),
            Op::Not => "not".into(),
            Op::Method(m) | Op::Reshape(m) => format!(".{m}"),
            Op::Get(_) => ".get".into(),
            Op::Set(_) => ".set".into(),
            Op::Slice(_) => "tensor_slice()".into(),
            Op::If => "if-expression".into(),
            Op::Index => "index".into(),
            Op::Array => "array".into(),
            Op::FromVec => "from_vec".into(),
            // Helpers are named f0, f1, ...
            Op::Call(f) if f[1..].chars().all(|c| c.is_ascii_digit()) => "helper call".into(),
            Op::Call(f) => format!("{f}()"),
            // Without the part: a bug is in the function, and one per part would be noise.
            Op::Stat(f, _) => format!("{f}()"),
            Op::Int(_) | Op::Float(_) | Op::Bool(_) | Op::Str(_) => return None,
            Op::Tensor(_) | Op::Randn | Op::Var(_) => return None,
        })
    }

    /// The simplest expression of a type; every shrink ends here.
    pub fn default_of(ty: &Ty) -> Expr {
        let op = match ty {
            Ty::Int => Op::Int(0),
            Ty::Float => Op::Float(0.0),
            Ty::Bool => Op::Bool(false),
            Ty::Str => Op::Str(String::new()),
            // A literal of a large tensor would be megabytes of text.
            Ty::Tensor(_) if ty.tensor_len() >= LARGE => Op::Randn,
            Ty::Tensor(_) => Op::Tensor(vec![1.0; ty.tensor_len()]),
            Ty::Array(t, n) => {
                return Expr::new(Op::Array, vec![Expr::default_of(t); *n], ty.clone());
            }
        };
        Expr::new(op, vec![], ty.clone())
    }

    pub fn nodes(&self) -> usize {
        1 + self.args.iter().map(Expr::nodes).sum::<usize>()
    }

    pub fn visit(&self, f: &mut impl FnMut(&Expr)) {
        f(self);
        self.args.iter().for_each(|a| a.visit(f));
    }

    /// Pre-order, so `f` may replace a node before its children are visited.
    pub fn visit_mut(&mut self, f: &mut impl FnMut(&mut Expr)) {
        f(self);
        self.args.iter_mut().for_each(|a| a.visit_mut(f));
    }

    fn print(&self, out: &mut String) {
        let a = &self.args;
        match &self.op {
            // `i64::MIN` has no literal: its magnitude does not fit.
            Op::Int(i64::MIN) => out.push_str("(-9223372036854775807 - 1)"),
            Op::Int(v) if *v < 0 => write!(out, "({v})").unwrap(),
            Op::Int(v) => write!(out, "{v}").unwrap(),
            Op::Float(v) => print_float(*v, out),
            Op::Bool(v) => write!(out, "{v}").unwrap(),
            Op::Str(s) => write!(out, "\"{s}\"").unwrap(),
            Op::Tensor(data) => {
                out.push_str("Tensor.from_vec([");
                for (i, v) in data.iter().enumerate() {
                    if i > 0 {
                        out.push_str(", ");
                    }
                    print_float(*v, out);
                }
                let Ty::Tensor(shape) = &self.ty else { panic!("tensor literal of type {:?}", self.ty) };
                write!(out, "], {shape:?})").unwrap();
            }
            Op::Randn | Op::FromVec => {
                let Ty::Tensor(shape) = &self.ty else { panic!("tensor of type {:?}", self.ty) };
                if self.op == Op::Randn {
                    write!(out, "Tensor.randn({shape:?})").unwrap();
                } else {
                    out.push_str("Tensor.from_vec(");
                    a[0].print(out);
                    write!(out, ", {shape:?})").unwrap();
                }
            }
            Op::Var(v) => out.push_str(v),
            Op::Bin(op) => {
                out.push('(');
                a[0].print(out);
                write!(out, " {op} ").unwrap();
                a[1].print(out);
                out.push(')');
            }
            Op::Neg | Op::Not => {
                out.push_str(if self.op == Op::Neg { "(-" } else { "(!" });
                a[0].print(out);
                out.push(')');
            }
            Op::If => {
                out.push_str("(if ");
                a[0].print(out);
                out.push_str(" { ");
                a[1].print(out);
                out.push_str(" } else { ");
                a[2].print(out);
                out.push_str(" })");
            }
            Op::Array => {
                out.push('[');
                print_list(a, out);
                out.push(']');
            }
            Op::Index => {
                a[0].print(out);
                out.push('[');
                a[1].print(out);
                out.push(']');
            }
            Op::Call(f) => {
                write!(out, "{f}(").unwrap();
                print_list(a, out);
                out.push(')');
            }
            Op::Stat(f, part) => {
                write!(out, "{f}(").unwrap();
                print_list(a, out);
                write!(out, "){part}").unwrap();
            }
            Op::Method(m) => {
                a[0].print(out);
                write!(out, ".{m}(").unwrap();
                print_list(&a[1..], out);
                out.push(')');
            }
            Op::Reshape(m) => {
                let Ty::Tensor(shape) = &self.ty else { panic!("reshape to {:?}", self.ty) };
                a[0].print(out);
                write!(out, ".{m}({shape:?})").unwrap();
            }
            Op::Slice(starts) => {
                let Ty::Tensor(shape) = &self.ty else { panic!("slice to {:?}", self.ty) };
                let ends: Vec<usize> = starts.iter().zip(shape).map(|(s, n)| s + n).collect();
                out.push_str("tensor_slice(");
                a[0].print(out);
                write!(out, ", {starts:?}, {ends:?})").unwrap();
            }
            Op::Get(i) => {
                a[0].print(out);
                write!(out, ".get({i:?})").unwrap();
            }
            Op::Set(i) => {
                a[0].print(out);
                write!(out, ".set({i:?}, ").unwrap();
                a[1].print(out);
                out.push(')');
            }
        }
    }
}

impl std::fmt::Display for Expr {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let mut s = String::new();
        self.print(&mut s);
        f.write_str(&s)
    }
}

fn print_list(xs: &[Expr], out: &mut String) {
    for (i, x) in xs.iter().enumerate() {
        if i > 0 {
            out.push_str(", ");
        }
        x.print(out);
    }
}

/// Plain decimal that parses back to exactly `v` (Rust prints the shortest
/// round-tripping digits and never an exponent with `{}`).
fn print_float(v: f64, out: &mut String) {
    assert!(v.is_finite(), "no literal for {v}");
    let mut s = format!("{v}");
    if !s.contains('.') {
        s.push_str(".0");
    }
    if s.starts_with('-') {
        write!(out, "({s})").unwrap();
    } else {
        out.push_str(&s);
    }
}

/// How a counted loop is written. The optimizer hoists and unrolls only
/// `while` loops; `for` lowers to a block those passes do not enter.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Form {
    Range,
    While,
}

#[derive(Debug, Clone, PartialEq)]
pub enum Stmt {
    Let(String, Expr),
    Assign(String, Expr),
    /// `name[index] = value;`
    AssignIndex(String, usize, Expr),
    If(Expr, Vec<Stmt>, Vec<Stmt>),
    /// `if c { break; }`, only inside a loop.
    BreakIf(Expr),
    /// `for var in 0..n { .. }`
    Loop(Form, String, usize, Vec<Stmt>),
}

#[derive(Debug, Clone, PartialEq)]
pub struct Func {
    pub name: String,
    pub params: Vec<(String, Ty)>,
    pub body: Expr,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Program {
    pub helpers: Vec<Func>,
    pub body: Vec<Stmt>,
    /// The program's value: an array of these.
    pub outputs: Vec<Expr>,
    /// Statements at top level instead of inside `main`. The optimizer treats
    /// the two differently (hazard H-15).
    pub top_level: bool,
    /// Chooses the schedules of tier B. Shrinking keeps it.
    pub schedule_seed: u64,
}

impl Program {
    pub fn source(&self) -> String {
        let mut out = String::new();
        for f in &self.helpers {
            let params: Vec<String> =
                f.params.iter().map(|(n, t)| format!("{n}: {}", annotation(t))).collect();
            writeln!(out, "fn {}({}) -> {} {{\n    {}\n}}", f.name, params.join(", "), annotation(&f.body.ty), f.body)
                .unwrap();
        }
        let level = usize::from(!self.top_level);
        if !self.top_level {
            out.push_str("fn main() -> Any {\n");
        }
        print_block(&self.body, level, &self.assigned(), &mut out);
        // Each output gets its own `let`: no optimizer pass rewrites variables
        // inside an array literal, so a wrong rewrite would stay invisible.
        let pad = "    ".repeat(level);
        for (i, e) in self.outputs.iter().enumerate() {
            writeln!(out, "{pad}let o{i} = {e};").unwrap();
        }
        let outs: Vec<String> = (0..self.outputs.len()).map(|i| format!("o{i}")).collect();
        let outs = outs.join(", ");
        if self.top_level {
            // A top-level program has no value of its own, so `main` returns it.
            writeln!(out, "let out = [{outs}];\nfn main() -> Any {{\n    out\n}}").unwrap();
        } else {
            writeln!(out, "    [{outs}]\n}}").unwrap();
        }
        out
    }

    /// Names written after they are bound; only these are printed `let mut`,
    /// because the optimizer merges equal expressions only in plain `let`s.
    fn assigned(&self) -> BTreeSet<&str> {
        fn walk<'a>(b: &'a [Stmt], out: &mut BTreeSet<&'a str>) {
            for s in b {
                match s {
                    Stmt::Assign(n, _) | Stmt::AssignIndex(n, _, _) => drop(out.insert(n)),
                    Stmt::If(_, t, e) => {
                        walk(t, out);
                        walk(e, out);
                    }
                    Stmt::Loop(_, _, _, b) => walk(b, out),
                    Stmt::Let(..) | Stmt::BreakIf(_) => {}
                }
            }
        }
        let mut out = BTreeSet::new();
        walk(&self.body, &mut out);
        out
    }

    pub fn visit(&self, f: &mut impl FnMut(&Expr)) {
        self.helpers.iter().for_each(|h| h.body.visit(f));
        visit_stmts(&self.body, f);
        self.outputs.iter().for_each(|e| e.visit(f));
    }

    pub fn visit_mut(&mut self, f: &mut impl FnMut(&mut Expr)) {
        self.roots_mut(&mut |e| e.visit_mut(f));
    }

    /// Every outermost expression, in `visit` order.
    pub fn roots_mut(&mut self, f: &mut impl FnMut(&mut Expr)) {
        self.helpers.iter_mut().for_each(|h| f(&mut h.body));
        roots_of(&mut self.body, f);
        self.outputs.iter_mut().for_each(f);
    }

    /// Whether it builds a tensor large enough to reach a parallel kernel.
    pub fn is_large(&self) -> bool {
        let mut large = false;
        self.visit(&mut |e| large |= matches!(e.ty, Ty::Tensor(_)) && e.ty.tensor_len() >= LARGE);
        large
    }

    /// Nodes plus statements plus helpers: what shrinking makes smaller.
    pub fn size(&self) -> usize {
        fn stmts(b: &[Stmt]) -> usize {
            b.iter()
                .map(|s| {
                    1 + match s {
                        Stmt::If(_, t, e) => stmts(t) + stmts(e),
                        Stmt::Loop(_, _, n, b) => n + stmts(b),
                        _ => 0,
                    }
                })
                .sum()
        }
        let mut n = self.helpers.len() + stmts(&self.body);
        self.visit(&mut |_| n += 1);
        n
    }
}

fn visit_stmts(b: &[Stmt], f: &mut impl FnMut(&Expr)) {
    for s in b {
        match s {
            Stmt::Let(_, e) | Stmt::Assign(_, e) | Stmt::AssignIndex(_, _, e) | Stmt::BreakIf(e) => {
                e.visit(f)
            }
            Stmt::If(c, t, e) => {
                c.visit(f);
                visit_stmts(t, f);
                visit_stmts(e, f);
            }
            Stmt::Loop(_, _, _, b) => visit_stmts(b, f),
        }
    }
}

fn roots_of(b: &mut [Stmt], f: &mut impl FnMut(&mut Expr)) {
    for s in b {
        match s {
            Stmt::Let(_, e) | Stmt::Assign(_, e) | Stmt::AssignIndex(_, _, e) | Stmt::BreakIf(e) => f(e),
            Stmt::If(c, t, e) => {
                f(c);
                roots_of(t, f);
                roots_of(e, f);
            }
            Stmt::Loop(_, _, _, b) => roots_of(b, f),
        }
    }
}

fn annotation(t: &Ty) -> &'static str {
    match t {
        Ty::Int => "i64",
        Ty::Float => "f64",
        Ty::Bool => "bool",
        Ty::Str => "String",
        Ty::Tensor(_) => "Tensor",
        Ty::Array(..) => "Any",
    }
}

/// `n = n op rhs` is printed as `n op= rhs` in about half of the cases, chosen by the length of
/// `rhs`, so that both forms are tested and a seed always prints the same program.
fn compound(n: &str, e: &Expr) -> Option<(&'static str, String)> {
    let Op::Bin(op @ ("+" | "-" | "*" | "/" | "%" | "**")) = e.op else { return None };
    let rhs = e.args[1].to_string();
    (matches!(&e.args[0].op, Op::Var(v) if v == n) && rhs.len() % 2 == 0).then_some((op, rhs))
}

fn print_block(b: &[Stmt], level: usize, assigned: &BTreeSet<&str>, out: &mut String) {
    let pad = "    ".repeat(level);
    for s in b {
        match s {
            Stmt::Let(n, e) => {
                let keyword = if assigned.contains(n.as_str()) { "let mut" } else { "let" };
                writeln!(out, "{pad}{keyword} {n} = {e};").unwrap()
            }
            Stmt::Assign(n, e) => match compound(n, e) {
                Some((op, rhs)) => writeln!(out, "{pad}{n} {op}= {rhs};").unwrap(),
                None => writeln!(out, "{pad}{n} = {e};").unwrap(),
            },
            Stmt::AssignIndex(n, i, e) => writeln!(out, "{pad}{n}[{i}] = {e};").unwrap(),
            Stmt::BreakIf(c) => {
                writeln!(out, "{pad}if {c} {{\n{pad}    break;\n{pad}}}").unwrap()
            }
            Stmt::If(c, t, e) => {
                writeln!(out, "{pad}if {c} {{").unwrap();
                print_block(t, level + 1, assigned, out);
                if !e.is_empty() {
                    writeln!(out, "{pad}}} else {{").unwrap();
                    print_block(e, level + 1, assigned, out);
                }
                writeln!(out, "{pad}}}").unwrap();
            }
            Stmt::Loop(form, v, n, b) => {
                match form {
                    Form::Range => writeln!(out, "{pad}for {v} in 0..{n} {{").unwrap(),
                    Form::While => {
                        writeln!(out, "{pad}let mut {v} = 0;\n{pad}while {v} < {n} {{").unwrap()
                    }
                }
                print_block(b, level + 1, assigned, out);
                if *form == Form::While {
                    writeln!(out, "{pad}    {v} = {v} + 1;").unwrap();
                }
                writeln!(out, "{pad}}}").unwrap();
            }
        }
    }
}
