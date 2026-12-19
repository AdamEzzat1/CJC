//! Tier D: hand single operations to other languages.
//!
//! Whole programs cannot be compared with a tolerance: errors add up, and a
//! cancellation makes any bound useless. So a program is flattened until every
//! operation has its own `let`, and each operation becomes one case: the exact
//! inputs CJC used and the result it got. `oracles/fuzz.py` judges the cases.

use std::collections::BTreeMap;
use std::fmt::Write;

use crate::ast::{Expr, Op, Program, Stmt, Ty};
use crate::run::{run_mir, Canon, Outcome};

struct Flat<'a> {
    p: &'a Program,
    body: Vec<Stmt>,
}

type Env = BTreeMap<String, Expr>;

impl Flat<'_> {
    /// `e` as a literal or a variable, after adding a `let` for each operation
    /// in it. `env` maps the program's names to such atoms.
    fn atom(&mut self, e: &Expr, env: &Env) -> Expr {
        match &e.op {
            Op::Int(_) | Op::Float(_) | Op::Bool(_) | Op::Str(_) => return e.clone(),
            Op::Var(v) => return env[v].clone(),
            _ => {}
        }
        let args: Vec<Expr> = e.args.iter().map(|a| self.atom(a, env)).collect();
        if let Op::Call(f) = &e.op {
            if let Some(h) = self.p.helpers.iter().find(|h| h.name == *f) {
                let params = h.params.iter().map(|(n, _)| n.clone()).zip(args).collect();
                return self.atom(&h.body, &params);
            }
        }
        let mut e = Expr::new(e.op.clone(), args, e.ty.clone());
        if unsupported(&e) {
            e = Expr::default_of(&e.ty);
        }
        let name = format!("t{}", self.body.len());
        let var = Expr::new(Op::Var(name.clone()), vec![], e.ty.clone());
        self.body.push(Stmt::Let(name, e));
        var
    }
}

/// Operations CJC rejects for this rank. One would end the whole program.
fn unsupported(e: &Expr) -> bool {
    let rank = |i: usize| match &e.args[i].ty {
        Ty::Tensor(s) => s.len(),
        _ => 0,
    };
    match &e.op {
        Op::Method("softmax") => rank(0) == 0,
        Op::Method("mean_axis" | "max_axis" | "min_axis") => rank(0) != 2,
        _ => false,
    }
}

/// `p` as straight-line code with one operation per `let`, returning them all.
/// It need not mean the same as `p`: each operation is judged on the inputs it
/// was given. So control flow and writes to array elements are dropped.
pub fn flatten(p: &Program) -> Program {
    let mut f = Flat { p, body: vec![] };
    let mut env = Env::new();
    for s in &p.body {
        if let Stmt::Let(n, e) | Stmt::Assign(n, e) = s {
            let a = f.atom(e, &env);
            env.insert(n.clone(), a);
        }
    }
    for e in &p.outputs {
        f.atom(e, &env);
    }
    let body = f.body;
    let outputs = body
        .iter()
        .filter_map(|s| match s {
            Stmt::Let(n, e) => Some(Expr::new(Op::Var(n.clone()), vec![], e.ty.clone())),
            _ => None,
        })
        .collect();
    Program { helpers: vec![], body, outputs, top_level: false, schedule_seed: 0 }
}

/// What the teachers call an operation, and its constant arguments as JSON.
/// `None` for operations no teacher is asked about.
fn teacher_op(e: &Expr) -> Option<(String, String)> {
    let tensor = |i: usize| matches!(e.args[i].ty, Ty::Tensor(_));
    let axis = |name: &str| match e.args[1].op {
        Op::Int(a) => Some((name.into(), format!("{{\"axis\": {a}}}"))),
        _ => None,
    };
    let plain = |name: &str| Some((name.into(), "{}".into()));
    match &e.op {
        Op::Bin("&&" | "||") => None,
        Op::Bin(op) => plain(op),
        Op::Neg | Op::Method("neg") => plain("neg"),
        Op::Method("add") => plain("+"),
        Op::Method("sub") => plain("-"),
        Op::Method("mul" | "scalar_mul") => plain("*"),
        Op::Method("binned_sum") => plain("sum"),
        Op::Method("bmm") => plain("matmul"),
        Op::Method("transpose_last_two") => plain("transpose"),
        Op::Method("len" | "to_vec") => None,
        Op::Method(m) if m.ends_with("_axis") => axis(m),
        Op::Method(m) => plain(m),
        Op::Reshape(_) => plain("reshape"),
        Op::Get(i) => Some(("get".into(), format!("{{\"at\": {i:?}}}"))),
        Op::Set(i) => Some(("set".into(), format!("{{\"at\": {i:?}}}"))),
        Op::Slice(i) => Some(("slice".into(), format!("{{\"at\": {i:?}}}"))),
        Op::Call(f) if f == "len" && e.args[0].ty == Ty::Str => plain("str_len"),
        Op::Call(f) if ["sqrt", "abs", "floor", "exp", "tanh", "float"].contains(&&f[..]) => plain(f),
        Op::Call(f) if f == "matmul" && tensor(0) => plain(f),
        _ => None,
    }
}

pub fn json_str(s: &str) -> String {
    let mut out = String::from("\"");
    for c in s.chars() {
        match c {
            '"' | '\\' => {
                out.push('\\');
                out.push(c);
            }
            '\n' => out.push_str("\\n"),
            _ => out.push(c),
        }
    }
    out.push('"');
    out
}

/// The encoding of `oracles/README.md`. `None` for kinds it does not have.
pub fn json_value(c: &Canon) -> Option<String> {
    let hex = |bits: &[u64]| {
        bits.iter().map(|b| format!("\"{b:016x}\"")).collect::<Vec<_>>().join(",")
    };
    let one = |dtype: &str, v: String| format!("{{\"dtype\":\"{dtype}\",\"shape\":[],\"values\":[{v}]}}");
    Some(match c {
        Canon::Float(b) => format!("{{\"dtype\":\"f64\",\"shape\":[],\"bits\":[{}]}}", hex(&[*b])),
        Canon::Tensor(s, b) => format!("{{\"dtype\":\"f64\",\"shape\":{s:?},\"bits\":[{}]}}", hex(b)),
        // As text: JSON3.jl 1.14.4 misreads numbers close to i64::MIN.
        Canon::Int(v) => one("i64", format!("\"{v}\"")),
        Canon::Bool(v) => one("bool", v.to_string()),
        Canon::Str(s) => one("str", json_str(s)),
        Canon::Array(_) | Canon::Other(_) => return None,
    })
}

/// One JSON line per operation that a teacher knows, without its `id`. `Err`
/// holds the outcome of a flattened program that did not run.
pub fn cases(p: &Program) -> Result<Vec<String>, String> {
    let flat = flatten(p);
    let values = match run_mir(&flat.source())? {
        Outcome::Value(Canon::Array(v)) => v,
        other => return Err(format!("{other:?}")),
    };
    let mut seen: BTreeMap<&str, &Canon> = BTreeMap::new();
    let mut out = Vec::new();
    for (s, value) in flat.body.iter().zip(&values) {
        let Stmt::Let(name, e) = s else { unreachable!("flattened") };
        seen.insert(name, value);
        let Some((op, params)) = teacher_op(e) else { continue };
        let mut inputs = String::new();
        let mut shown = e.clone();
        for (i, a) in e.args.iter().enumerate() {
            let c = match &a.op {
                Op::Var(v) => seen[v.as_str()].clone(),
                Op::Int(v) => Canon::Int(*v),
                Op::Float(v) => Canon::Float(v.to_bits()),
                Op::Bool(v) => Canon::Bool(*v),
                Op::Str(v) => Canon::Str(v.clone()),
                _ => unreachable!("flattened"),
            };
            let key = ["a", "b", "c"][i];
            let Some(v) = json_value(&c) else { break };
            write!(inputs, "{}\"{key}\":{v}", if i > 0 { "," } else { "" }).unwrap();
            shown.args[i] = Expr::new(Op::Var(key.into()), vec![], a.ty.clone());
        }
        let Some(result) = json_value(value) else { continue };
        let kernel = e.name().expect("an operation");
        out.push(format!(
            "\"kernel\":{},\"expr\":{},\"op\":{},\"params\":{params},\"inputs\":{{{inputs}}},\"cjc\":{result}",
            json_str(&kernel),
            json_str(&shown.to_string()),
            json_str(&op),
        ));
    }
    Ok(out)
}
