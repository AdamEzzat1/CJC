//! Programs of numeric functions, to compare register code with the interpreters.
//!
//! The functions of `gen` are single expressions, mostly over arrays and tensors, so few of them
//! can be compiled. These are written to be: typed scalars, loops, early exits, recursion, and
//! assignments inside operands. [`generate_values`] adds arrays, tensors, strings, values of a type
//! that is not known, output, and functions that cannot be compiled, to call and be called by.

use cjc_mir_exec::{lower_to_mir, MirExecutor};

use crate::rng::Rng;
use crate::run::Canon;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Ty {
    Int,
    Float,
    Bool,
    Array,
    /// Three elements
    Tensor,
    Str,
    /// Mostly an element of an array
    Any,
}

const TYPES: [Ty; 3] = [Ty::Int, Ty::Float, Ty::Bool];
const VALUES: [Ty; 9] =
    [Ty::Int, Ty::Float, Ty::Bool, Ty::Int, Ty::Float, Ty::Array, Ty::Tensor, Ty::Str, Ty::Any];

impl Ty {
    fn name(self) -> &'static str {
        // There is no annotation for an array that says so.
        ["i64", "f64", "bool", "Any", "Tensor", "str", "Any"][self as usize]
    }
}

struct Fun {
    name: String,
    params: Vec<Ty>,
    ret: Ty,
    /// The first parameter counts down to 0.
    recursive: bool,
}

/// A program and what to run: each call is its own run, because an error ends one.
pub struct Program {
    pub functions: String,
    pub calls: Vec<String>,
    /// The functions that should compile.
    pub compiled: Vec<String>,
}

struct Gen {
    rng: Rng,
    /// The types to choose from
    types: &'static [Ty],
    /// Functions that cannot be compiled
    opaque: Vec<String>,
    done: Vec<Fun>,
    /// Name, type, and whether it may be assigned.
    scope: Vec<(String, Ty, bool)>,
    ret: Ty,
    names: usize,
    loops: usize,
    /// Calls that this function may still contain, and its call of itself. They bound the work.
    calls: usize,
    own: Option<Fun>,
}

/// Functions of numbers only.
pub fn generate(seed: u64) -> Program {
    generate_with(seed, &TYPES)
}

/// Functions with other values too.
pub fn generate_values(seed: u64) -> Program {
    generate_with(seed, &VALUES)
}

fn generate_with(seed: u64, types: &'static [Ty]) -> Program {
    let mut g = Gen {
        rng: Rng::new(seed),
        types,
        opaque: vec![],
        done: vec![],
        scope: vec![],
        ret: Ty::Int,
        names: 0,
        loops: 0,
        calls: 0,
        own: None,
    };
    let count = 1 + g.rng.below(3);
    let functions: Vec<String> = (0..count).map(|i| g.function(i)).collect();
    let mut calls = vec![];
    for i in 0..count {
        for _ in 0..3 {
            let f = &g.done[i];
            let (name, params, recursive) = (f.name.clone(), f.params.clone(), f.recursive);
            let args: Vec<String> = params
                .iter()
                .enumerate()
                .map(|(k, &ty)| match ty {
                    // Sometimes deeper than the limit on nested calls.
                    _ if k == 0 && recursive => g.rng.pick(&["0", "1", "3", "5", "100"]).to_string(),
                    // Annotations are not enforced; this call must run in the interpreter.
                    Ty::Float if g.rng.chance(10) => "3".into(),
                    Ty::Tensor | Ty::Str if g.rng.chance(10) => "2".into(),
                    _ => g.literal(ty),
                })
                .collect();
            calls.push(format!("{name}({})", args.join(", ")));
        }
    }
    let names = (0..count).map(|i| format!("f{i}"));
    let compiled = names.filter(|f| !g.opaque.contains(f)).collect();
    Program { functions: functions.join("\n"), calls, compiled }
}

impl Gen {
    /// A function without parameters that only calls another one, if there is one to call. It uses
    /// no register.
    fn forwarder(&mut self, i: usize) -> String {
        let name = format!("f{i}");
        let callee = self.done.iter().rev().find(|f| f.params.is_empty()).map(|f| (f.name.clone(), f.ret));
        let (body, ret) = match callee {
            Some((callee, ret)) => (format!("{callee}()"), ret),
            None => {
                let ret = *self.rng.pick(self.types);
                (self.literal(ret), ret)
            }
        };
        self.done.push(Fun { name: name.clone(), params: vec![], ret, recursive: false });
        format!("fn {name}() -> {} {{ {body} }}", ret.name())
    }

    fn function(&mut self, i: usize) -> String {
        if self.rng.chance(20) {
            return self.forwarder(i);
        }
        let recursive = self.rng.chance(40);
        let mut params: Vec<Ty> = (0..self.rng.below(5)).map(|_| *self.rng.pick(self.types)).collect();
        if recursive {
            params.resize(params.len().max(1), Ty::Int);
            params[0] = Ty::Int;
        }
        self.ret = *self.rng.pick(self.types);
        let name = format!("f{i}");
        self.scope = params.iter().enumerate().map(|(k, &t)| (format!("p{k}"), t, !(recursive && k == 0))).collect();
        self.calls = 2;
        let values = self.values();
        self.own = recursive.then(|| Fun { name: name.clone(), params: params.clone(), ret: self.ret, recursive });
        let mut body = String::new();
        if values && self.rng.chance(20) {
            body += "let no = match 1 { _ => 0 };\n";
            self.opaque.push(name.clone());
        }
        if recursive {
            let v = self.leaf(self.ret);
            body += &format!("if p0 <= 0 {{ return {v}; }}\n");
        }
        // Parameters cannot be assigned, so copy some.
        for (p, ty, _) in self.scope.clone() {
            if self.rng.chance(50) {
                let v = self.fresh();
                body += &format!("{} {v} = {p};\n", self.let_());
                self.scope.push((v, ty, true));
            }
        }
        for _ in 0..self.rng.below(6) {
            body += &self.stmt(0);
        }
        let ret = self.ret;
        body += &match self.rng.below(4) {
            0 => format!("return {};", self.expr(ret, 0)),
            1 => {
                let c = self.cond(1);
                let a = self.expr(ret, 0);
                format!("if {c} {{ {a} }} else {{ {} }}", self.expr(ret, 0))
            }
            _ => self.expr(ret, 0),
        };
        let list: Vec<String> = params.iter().enumerate().map(|(k, t)| format!("p{k}: {}", t.name())).collect();
        let text = format!("fn {name}({}) -> {} {{\n{body}\n}}", list.join(", "), ret.name());
        self.done.push(Fun { name, params, ret, recursive });
        text
    }

    fn values(&self) -> bool {
        self.types.len() > TYPES.len()
    }

    fn fresh(&mut self) -> String {
        self.names += 1;
        format!("v{}", self.names)
    }

    /// Both forms may be assigned. Escape analysis labels them differently, and code that is
    /// compiled must not depend on the label.
    fn let_(&mut self) -> &'static str {
        if self.rng.chance(50) { "let" } else { "let mut" }
    }

    fn block(&mut self, depth: usize) -> String {
        let mark = self.scope.len();
        let text: String = (0..1 + self.rng.below(3)).map(|_| self.stmt(depth + 1)).collect();
        self.scope.truncate(mark);
        text
    }

    fn stmt(&mut self, depth: usize) -> String {
        if self.values() && self.rng.chance(25) {
            let ty = *self.rng.pick(self.types);
            return match self.rng.below(5) {
                4 => self.set().unwrap_or_default(),
                // The value is dropped.
                0 => format!("{};\n", self.expr(ty, 1)),
                1 => format!("print({});\n", self.expr(ty, 2)),
                _ => self.push().unwrap_or_default(),
            };
        }
        let choice = if depth >= 3 { self.rng.below(4) } else { self.rng.below(9) };
        match choice {
            0 | 1 => {
                let ty = *self.rng.pick(self.types);
                let e = self.expr(ty, 0);
                // Shadowing, possibly with another type.
                let locals: Vec<String> =
                    self.scope.iter().map(|v| v.0.clone()).filter(|v| v.starts_with('v')).collect();
                let name = if !locals.is_empty() && self.rng.chance(15) {
                    self.rng.pick(&locals).clone()
                } else {
                    self.fresh()
                };
                self.scope.push((name.clone(), ty, true));
                format!("{} {name} = {e};\n", self.let_())
            }
            2 | 3 => self.assign().unwrap_or_default(),
            4 => {
                let c = self.cond(1);
                let then = self.block(depth);
                if self.rng.chance(50) {
                    return format!("if {c} {{\n{then}}}\n");
                }
                format!("if {c} {{\n{then}}} else {{\n{}}}\n", self.block(depth))
            }
            5 | 6 if self.loops < 2 => {
                self.loops += 1;
                let n = 1 + self.rng.below(4);
                let i = self.fresh();
                let mark = self.scope.len();
                self.scope.push((i.clone(), Ty::Int, false));
                let body = self.block(depth);
                self.scope.truncate(mark);
                self.loops -= 1;
                if self.rng.chance(50) {
                    format!("for {i} in 0..{n} {{\n{body}}}\n")
                } else {
                    format!("let mut {i} = 0;\nwhile {i} < {n} {{\n{i} = {i} + 1;\n{body}}}\n")
                }
            }
            7 if self.loops > 0 => {
                let word = self.rng.pick(&["break", "continue"]).to_string();
                format!("if {} {{ {word}; }}\n", self.cond(1))
            }
            _ => {
                let c = self.cond(1);
                format!("if {c} {{ return {}; }}\n", self.expr(self.ret, 1))
            }
        }
    }

    /// `NA < 1` is `NA`, so a comparison of unknown values may turn out not to be a condition.
    fn cond(&mut self, depth: usize) -> String {
        if !self.values() || self.rng.chance(60) {
            return self.expr(Ty::Bool, depth);
        }
        let op = self.rng.pick(&["<", ">=", "=="]).to_string();
        let a = self.expr(Ty::Any, depth + 1);
        let unknown = format!("({a} {op} {})", self.expr(Ty::Int, depth + 1));
        if self.rng.chance(70) {
            return unknown;
        }
        let op = self.rng.pick(&["&&", "||"]).to_string();
        let known = self.expr(Ty::Bool, depth + 1);
        if self.rng.chance(50) { format!("({unknown} {op} {known})") } else { format!("({known} {op} {unknown})") }
    }

    /// Something to put in an array. Not something that may contain the array: in a loop, that
    /// would double it each time.
    fn item(&mut self, depth: usize) -> String {
        match *self.rng.pick(self.types) {
            ty @ (Ty::Array | Ty::Str | Ty::Any) => self.literal(ty),
            ty => self.expr(ty, depth),
        }
    }

    /// `a = array_push(a, ..)` or another builtin that may change the array in place.
    fn push(&mut self) -> Option<String> {
        let (name, _) = self.target(Some(Ty::Array))?;
        Some(match *self.rng.pick(&["array_push", "push", "array_reverse"]) {
            "array_reverse" => format!("{name} = array_reverse({name});\n"),
            push => format!("{name} = {push}({name}, {});\n", self.item(2)),
        })
    }

    /// `t = t.set(..)`, which may change the tensor in place. One of the arguments may assign `t`.
    fn set(&mut self) -> Option<String> {
        let ty = if self.rng.chance(85) { Ty::Tensor } else { Ty::Any };
        let (name, _) = self.target(Some(ty))?;
        let i = self.index();
        Some(format!("{name} = {name}.set([{i}], {});\n", self.expr(Ty::Float, 2)))
    }

    /// A tensor, or sometimes something without its methods.
    fn receiver(&mut self, depth: usize) -> String {
        let ty = if self.rng.chance(95) { Ty::Tensor } else { Ty::Any };
        self.expr(ty, depth)
    }

    fn assign(&mut self) -> Option<String> {
        let (name, ty) = self.target(None)?;
        if ty == Ty::Bool && self.rng.chance(40) {
            // The target is read after the left side has been computed.
            let (op, same) = *self.rng.pick(&[("&&", "=="), ("||", "!=")]);
            let a = self.expr(ty, 1);
            return Some(format!("{name} = ({a} {op} ({name} {same} {}));\n", self.expr(ty, 2)));
        }
        Some(format!("{name} = {};\n", self.expr(ty, 0)))
    }

    /// A variable that may be assigned, of type `ty` if given.
    fn target(&mut self, ty: Option<Ty>) -> Option<(String, Ty)> {
        // The innermost variable of a name is the one that the name means.
        let targets: Vec<(String, Ty)> = self
            .scope
            .iter()
            .enumerate()
            .filter(|(_, v)| ty.is_none_or(|t| t == v.1))
            .filter(|(i, v)| v.2 && v.0.starts_with('v') && self.scope[i + 1..].iter().all(|w| w.0 != v.0))
            .map(|(_, v)| (v.0.clone(), v.1))
            .collect();
        if targets.is_empty() {
            return None;
        }
        Some(self.rng.pick(&targets).clone())
    }

    fn literal(&mut self, ty: Ty) -> String {
        match ty {
            Ty::Int => self.rng.pick(&["0", "1", "2", "3", "7", "64", "(-1)", "(-5)", "9223372036854775807"]),
            Ty::Float => self.rng.pick(&["0.0", "(-0.0)", "1.0", "0.1", "2.5", "(-3.7)", "1e300", "1e-300"]),
            Ty::Bool => self.rng.pick(&["true", "false"]),
            Ty::Array => self.rng.pick(&["[]", "[1, 2]", "[0.5, 3]", "[[1], 2.5]", "[true, \"s\", 4]", "[1, NA]"]),
            Ty::Tensor => self.rng.pick(&["Tensor.ones([3])", "Tensor.from_vec([0.5, (-0.0), 1e300], [3])"]),
            Ty::Str => self.rng.pick(&["\"\"", "\"a\"", "\"bc\""]),
            Ty::Any => self.rng.pick(&["[1.5][0]", "[2, 3][1]", "[NA][0]", "[\"t\"][0]", "[0.1, 7][0]"]),
        }
        .to_string()
    }

    fn leaf(&mut self, ty: Ty) -> String {
        let vars: Vec<String> = self
            .scope
            .iter()
            .enumerate()
            .filter(|(i, v)| v.1 == ty && self.scope[i + 1..].iter().all(|w| w.0 != v.0))
            .map(|(_, v)| v.0.clone())
            .collect();
        if vars.is_empty() || self.rng.chance(25) {
            return self.literal(ty);
        }
        self.rng.pick(&vars).clone()
    }

    fn expr(&mut self, ty: Ty, depth: usize) -> String {
        if depth >= 4 || self.rng.chance(15 + 10 * depth) {
            return self.leaf(ty);
        }
        let d = depth + 1;
        if matches!(ty, Ty::Int | Ty::Float | Ty::Any) && self.rng.chance(10) {
            // Read a variable, then assign it in the other operand: the old value counts.
            if let Some((v, _)) = self.target(Some(ty)) {
                let c = self.cond(d);
                let e = self.expr(ty, d);
                let op = self.rng.pick(&["+", "-", "*"]).to_string();
                return format!("({v} {op} (if {c} {{ {v} = {e}; {v} }} else {{ {} }}))", self.expr(ty, d));
            }
        }
        match self.rng.below(10) {
            0 => {
                // An assignment inside an operand: what was read before it must not change.
                let c = self.cond(d);
                let set = self.assign().unwrap_or_default().replace('\n', " ");
                let a = self.expr(ty, d);
                return format!("(if {c} {{ {set}{a} }} else {{ {} }})", self.expr(ty, d));
            }
            1 | 2 => {
                if let Some(call) = self.call(ty, d) {
                    return call;
                }
            }
            _ => {}
        }
        if self.values() && self.rng.chance(30) {
            // A number out of a value.
            match ty {
                Ty::Int if self.rng.chance(30) => return format!("{}.len()", self.receiver(d)),
                Ty::Int => return format!("len({})", self.expr(Ty::Array, d)),
                Ty::Float if self.rng.chance(40) => {
                    let t = self.receiver(d);
                    if self.rng.chance(40) {
                        return format!("{t}.get([{}])", self.index());
                    }
                    return format!("{t}.{}()", self.rng.pick(&["sum", "mean", "max", "min"]));
                }
                Ty::Float => {
                    let t = self.expr(Ty::Tensor, d);
                    return match self.rng.below(4) {
                        0 => format!("float({})", self.expr(Ty::Int, d)),
                        1 => format!("{}({})", self.rng.pick(&["sin", "tanh", "exp"]).to_string(), self.expr(Ty::Float, d)),
                        2 => format!("Tensor.from_vec([1.5, 2.0], [1, 2])[0, {}]", self.index()),
                        _ => format!("{t}[{}]", self.index()),
                    };
                }
                Ty::Bool => {
                    let a = self.expr(Ty::Any, d);
                    return format!("({a} == {})", self.expr(Ty::Any, d));
                }
                _ => {}
            }
        }
        match ty {
            Ty::Array => {
                if self.rng.chance(40) {
                    let a = self.expr(ty, d);
                    return format!("array_push({a}, {})", self.item(d));
                }
                // One item may be anything.
                let first = *self.rng.pick(self.types);
                let mut items = vec![self.expr(first, d)];
                for _ in 0..self.rng.below(3) {
                    items.push(self.item(d));
                }
                format!("[{}]", items.join(", "))
            }
            Ty::Tensor => {
                if self.rng.chance(15) {
                    return format!("(-{})", self.expr(ty, d));
                }
                if self.rng.chance(20) {
                    let t = self.receiver(d);
                    if self.rng.chance(50) {
                        return format!("{t}.{}()", self.rng.pick(&["abs", "relu"]));
                    }
                    let i = self.index();
                    return format!("{t}.set([{i}], {})", self.expr(Ty::Float, d));
                }
                let op = self.rng.pick(&["+", "-", "*", "/"]).to_string();
                let (l, r) = *self.rng.pick(&[(ty, ty), (ty, Ty::Float), (Ty::Float, ty), (ty, Ty::Int)]);
                let a = self.expr(l, d);
                format!("({a} {op} {})", self.expr(r, d))
            }
            Ty::Str => {
                // Not two expressions: `s = s + s` in a loop doubles it each time.
                let a = self.expr(ty, d);
                format!("({a} + {})", self.literal(ty))
            }
            Ty::Any => match self.rng.below(4) {
                0 | 1 => {
                    let a = self.expr(Ty::Array, d);
                    format!("{a}[{}]", self.index())
                }
                2 => {
                    let op = self.rng.pick(&["+", "-", "*", "/"]).to_string();
                    let r = *self.rng.pick(&[Ty::Any, Ty::Int, Ty::Float]);
                    let a = self.expr(ty, d);
                    let r = if r == Ty::Any { self.literal(r) } else { self.expr(r, d) };
                    format!("({a} {op} {r})")
                }
                _ => {
                    // The two branches give different types.
                    let c = self.cond(d);
                    let (l, r) = *self.rng.pick(&[(Ty::Int, Ty::Float), (Ty::Str, Ty::Any), (Ty::Array, Ty::Tensor)]);
                    let a = self.expr(l, d);
                    format!("(if {c} {{ {a} }} else {{ {} }})", self.expr(r, d))
                }
            },
            Ty::Int => match self.rng.below(8) {
                0 => format!("(-{})", self.expr(ty, d)),
                1 => format!("(~{})", self.expr(ty, d)),
                _ => {
                    let op = self.rng.pick(&["+", "-", "*", "+", "-", "*", "/", "%", "**", "&", "|", "^", "<<", ">>"]).to_string();
                    let a = self.expr(ty, d);
                    // Mostly not zero, or few programs would get past a division.
                    if "/%".contains(&op) && self.rng.chance(80) {
                        return format!("({a} {op} {})", self.rng.pick(&["3", "(-2)", "10"]));
                    }
                    format!("({a} {op} {})", self.expr(ty, d))
                }
            },
            Ty::Float => {
                if self.rng.chance(10) {
                    return format!("(-{})", self.expr(ty, d));
                }
                let op = self.rng.pick(&["+", "-", "*", "/", "+", "-", "*", "/", "%", "**"]).to_string();
                let (l, r) = *self.rng.pick(&[(Ty::Float, Ty::Float), (Ty::Int, Ty::Float), (Ty::Float, Ty::Int)]);
                let a = self.expr(l, d);
                format!("({a} {op} {})", self.expr(r, d))
            }
            Ty::Bool => match self.rng.below(6) {
                0 => format!("(!{})", self.expr(ty, d)),
                1 | 2 => {
                    let op = self.rng.pick(&["&&", "||", "==", "!="]).to_string();
                    let a = self.expr(ty, d);
                    format!("({a} {op} {})", self.expr(ty, d))
                }
                _ => {
                    let op = self.rng.pick(&["<", "<=", ">", ">=", "==", "!="]).to_string();
                    let l = *self.rng.pick(&[Ty::Int, Ty::Float]);
                    let r = *self.rng.pick(&[Ty::Int, Ty::Float]);
                    let a = self.expr(l, d);
                    format!("({a} {op} {})", self.expr(r, d))
                }
            },
        }
    }

    /// Mostly one that exists.
    fn index(&mut self) -> String {
        if self.rng.chance(15) {
            return self.expr(Ty::Int, 3);
        }
        self.rng.pick(&["0", "0", "1"]).to_string()
    }

    fn call(&mut self, ty: Ty, d: usize) -> Option<String> {
        // Its own call only outside loops, and once: `f(n - 1)` twice would take 2^n steps.
        let own = self.loops == 0 && self.own.as_ref().is_some_and(|f| f.ret == ty);
        let (name, params, first) = if own {
            let f = self.own.take()?;
            (f.name, f.params, Some("p0 - 1".to_string()))
        } else {
            let fits: Vec<usize> = (0..self.done.len()).filter(|&i| self.done[i].ret == ty).collect();
            if fits.is_empty() || self.calls == 0 {
                return None;
            }
            self.calls -= 1;
            let i = *self.rng.pick(&fits);
            let (name, params, recursive) = (self.done[i].name.clone(), self.done[i].params.clone(), self.done[i].recursive);
            let first = recursive.then(|| format!("({} % 5)", self.leaf(Ty::Int)));
            (name, params, first)
        };
        let args: Vec<String> = params
            .iter()
            .enumerate()
            .map(|(k, &t)| match &first {
                Some(first) if k == 0 => first.clone(),
                _ => self.expr(t, d),
            })
            .collect();
        Some(format!("{name}({})", args.join(", ")))
    }
}

/// Nested calls allowed. Low, so that generated recursion reaches it, on any stack.
const DEPTH: usize = 40;

#[derive(Debug, Default)]
pub struct Report {
    pub runs: usize,
    /// Runs that ended with a value.
    pub values: usize,
    pub functions: usize,
    pub compiled: usize,
    /// The first program with a function that should have been compiled.
    pub missed: Option<String>,
    /// The first program whose runs differ, and how.
    pub found: Option<String>,
}

/// Run every call of a program in eval, MIR, optimized MIR, and both with register code. They must
/// give the same bits or the same error text.
pub fn check(p: &Program, r: &mut Report) -> Result<(), String> {
    r.functions += p.compiled.len();
    for (i, call) in p.calls.iter().enumerate() {
        let src = format!("{}\nfn main() -> Any {{ {call} }}\n", p.functions);
        let (program, diags) = cjc_parser::parse_source(&src);
        if diags.has_errors() {
            return Err(format!("{}\n{src}", diags.render_all_short(&src, "program")));
        }
        let mut eval = cjc_eval::Interpreter::new(42);
        eval.set_max_call_depth(DEPTH);
        let show = |v: Result<cjc_runtime::Value, String>, output: &[String]| match v {
            Ok(v) => format!("{:?}, printed {output:?}", Canon::of(&v)),
            Err(e) => format!("error: {e}, printed {output:?}"),
        };
        let want = eval.exec(&program).map_err(|e| e.to_string());
        r.runs += 1;
        r.values += usize::from(want.is_ok());
        let want = show(want, &eval.output);

        let mut plain = lower_to_mir(&program);
        let mut optimized = cjc_mir::optimize::optimize_program(&plain);
        // As `cjcl run` does; `lower_to_mir` leaves it out.
        cjc_mir::escape::annotate_program(&mut plain);
        cjc_mir::escape::annotate_program(&mut optimized);
        let mut optimized_gives = String::new();
        for (name, mir, registers) in [
            ("mir", &plain, false),
            ("mir-opt", &optimized, false),
            ("registers", &plain, true),
            ("registers-opt", &optimized, true),
        ] {
            let mut exec = MirExecutor::new(42);
            exec.set_max_call_depth(DEPTH);
            exec.set_register_code(registers);
            let got = exec.exec(mir).map_err(|e| e.to_string());
            let got = show(got, &exec.output);
            // Known gap: the optimizer deletes a computation that is not used, also one that would
            // have been a type error. The two runs of the optimized program must still agree.
            let gap = name.ends_with("-opt") && want.starts_with("error") && want.contains("cannot apply");
            let expected = match name {
                _ if !gap => &want,
                "mir-opt" => {
                    optimized_gives.clone_from(&got);
                    continue;
                }
                _ => &optimized_gives,
            };
            if got != *expected {
                r.found = Some(format!("expected: {expected}\n{name}: {got}\n{src}"));
                return Ok(());
            }
            if i == 0 && name == "registers" {
                let (yes, no): (Vec<&String>, Vec<&String>) =
                    p.compiled.iter().partition(|f| exec.compiled_functions().any(|g| g == *f));
                r.compiled += yes.len();
                if !no.is_empty() && r.missed.is_none() {
                    r.missed = Some(format!("{no:?}\n{src}"));
                }
            }
        }
    }
    Ok(())
}
