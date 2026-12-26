//! A search that breeds programs from rare ones.
//!
//! Every program shows some *kinds* of behaviour ([`kinds`]). The archive keeps, for each kind, how
//! often it occurred and the smallest program that shows it. A parent is the program of a rare
//! kind; its child is an edit of it (`mutate`). Some programs still come from the generator.

use std::collections::{BTreeMap, BTreeSet};
use std::rc::Rc;

use cjc_mir::optimize::{apply_pass_with_diagnostics, DEFAULT_PASS_SEQUENCE};

use crate::archive::cell;
use crate::ast::{Expr, Form, Op, Program, Stmt};
use crate::gen;
use crate::mutate;
use crate::rng::Rng;
use crate::run::{Canon, Outcome, Report};

/// The groups of [`kinds`]. A parent is picked from a random group first, because some groups have
/// ten times as many kinds as others.
pub const GROUPS: [&str; 5] = ["cell", "pass", "flow", "ops", "value"];

/// `(group, kind)`.
pub type Kind = (usize, String);

/// How parents are chosen.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Guide {
    /// The program of a rare kind.
    Rare,
    /// Any earlier program. This shows what the archive adds to the edits.
    Any,
}

#[derive(Debug, Clone)]
struct Elite {
    program: Rc<Program>,
    size: usize,
    count: usize,
}

/// One search. [`Search::next`] gives a program and [`Search::learn`] takes what it did.
pub struct Search {
    rng: Rng,
    seed: u64,
    /// `None`: only the generator.
    guide: Option<Guide>,
    avoid_gaps: bool,
    /// Programs so far.
    made: u64,
    archive: [BTreeMap<String, Elite>; GROUPS.len()],
    /// For [`Guide::Any`].
    all: Vec<Rc<Program>>,
    seen: BTreeSet<String>,
}

/// Percentage of small programs that come from the generator.
const FRESH_PCT: usize = 25;
/// Kinds drawn for a parent; the rarest wins.
const DRAWS: usize = 8;

impl Search {
    pub fn new(seed: u64, guide: Option<Guide>, avoid_gaps: bool) -> Search {
        Search {
            rng: Rng::new(seed),
            seed,
            guide,
            avoid_gaps,
            made: 0,
            archive: Default::default(),
            all: Vec::new(),
            seen: BTreeSet::new(),
        }
    }

    /// The next program. One in 50 has large tensors, as in the profile `all`; those only come from
    /// the generator.
    pub fn next(&mut self) -> Program {
        let seed = self.seed + self.made;
        self.made += 1;
        let large = seed % 50 == 49;
        if !large && self.guide.is_some() && !self.rng.chance(FRESH_PCT) {
            // Some edits change nothing or make too much, so try a few times.
            for _ in 0..10 {
                let (Some(a), Some(b)) = (self.parent(), self.parent()) else { break };
                if let Some(c) = mutate::child(&a, &b, &mut self.rng, self.avoid_gaps) {
                    if self.seen.insert(c.source()) {
                        return c;
                    }
                }
            }
        }
        gen::generate(seed, &gen::ALL, self.avoid_gaps)
    }

    fn parent(&mut self) -> Option<Rc<Program>> {
        if self.guide == Some(Guide::Any) {
            return (!self.all.is_empty()).then(|| self.rng.pick(&self.all).clone());
        }
        let groups: Vec<_> = self.archive.iter().filter(|g| !g.is_empty()).collect();
        if groups.is_empty() {
            return None;
        }
        let group = *self.rng.pick(&groups);
        // The rarest of a few.
        let drawn = (0..DRAWS).map(|_| self.rng.below(group.len())).min_by_key(|&i| {
            group.values().nth(i).expect("below its length").count
        });
        drawn.and_then(|i| group.values().nth(i)).map(|e| e.program.clone())
    }

    /// Record a program. One that failed or has large tensors is no parent.
    pub fn learn(&mut self, p: Program, report: &Report) {
        if !report.ran || report.found.is_some() || p.is_large() {
            return;
        }
        let (kinds, size, p) = (kinds(&p, report.outcome.as_ref()), p.size(), Rc::new(p));
        for (group, kind) in kinds {
            let e = self.archive[group].entry(kind).or_insert(Elite { program: p.clone(), size, count: 0 });
            e.count += 1;
            if size < e.size {
                (e.program, e.size) = (p.clone(), size);
            }
        }
        if self.guide == Some(Guide::Any) {
            self.all.push(p);
        }
    }

    /// Kinds seen per group.
    pub fn found(&self) -> [usize; GROUPS.len()] {
        [0, 1, 2, 3, 4].map(|g| self.archive[g].len())
    }
}

/// What a program does, as short texts:
/// - `cell`: its archive cell
/// - `pass`: which optimizer passes changed it, one by one and in pairs
/// - `flow`: what happens to a variable whose value can reach the result, as pairs of events that
///   follow each other, and which expression is computed again
/// - `ops`: which operation is an operand of which
/// - `value`: special values in its result
pub fn kinds(p: &Program, outcome: Option<&Outcome>) -> BTreeSet<Kind> {
    let mut out = BTreeSet::new();
    out.insert((0, cell(p).to_string()));
    passes(p, &mut out);
    flow(p, &mut out);
    p.visit(&mut |e| {
        let Some(outer) = e.name() else { return };
        for (i, inner) in e.args.iter().enumerate() {
            out.insert((3, format!("{outer} {i} {}", inner.name().unwrap_or_else(|| "leaf".into()))));
        }
    });
    if let Some(Outcome::Value(v)) = outcome {
        values(v, &mut out);
    }
    out
}

fn passes(p: &Program, out: &mut BTreeSet<Kind>) {
    let (ast, _) = cjc_parser::parse_source(&p.source());
    let mut mir = cjc_mir_exec::lower_to_mir(&ast);
    for f in &mut mir.functions {
        // The optimizer treats top-level code differently from functions.
        let place = if f.name == "__main" { "top level" } else { "function" };
        let mut fired: Vec<&str> = Vec::new();
        for pass in DEFAULT_PASS_SEQUENCE {
            let n = apply_pass_with_diagnostics(pass, f).map_or(0, |d| d.changes_applied);
            if n > 0 {
                out.insert((1, format!("{place} {pass} {}", n.min(8).next_power_of_two())));
                out.extend(fired.iter().map(|q| (1, format!("{place} {q} and {pass}"))));
                fired.push(pass);
            }
        }
    }
}

/// What happens to a variable, and in which block.
#[derive(Clone)]
struct Event {
    what: &'static str,
    /// The loops and branches around it, outermost first.
    blocks: Vec<(usize, &'static str)>,
}

fn flow(p: &Program, out: &mut BTreeSet<Kind>) {
    struct Walk<'a> {
        last: BTreeMap<String, Event>,
        /// First event of a variable in the innermost loop, to join the end of a pass to the next.
        first: Vec<BTreeMap<String, Event>>,
        blocks: Vec<(usize, &'static str)>,
        next: usize,
        live: BTreeSet<&'a str>,
        /// Text of a pure initializer, and whether a variable in it was written since.
        computed: BTreeMap<String, (Event, BTreeSet<String>, bool)>,
        out: &'a mut BTreeSet<Kind>,
    }
    fn pair(a: &Event, b: &Event, again: &str, out: &mut BTreeSet<Kind>) {
        let shared = a.blocks.iter().zip(&b.blocks).take_while(|(x, y)| x.0 == y.0).count();
        let around = |e: &Event| e.blocks[shared..].last().map_or("", |b| b.1);
        let common = a.blocks[..shared].last().map_or("outside", |b| b.1);
        out.insert((2, format!("{common}{again}: {} {}, {} {}", a.what, around(a), b.what, around(b))));
    }
    impl Walk<'_> {
        fn see(&mut self, name: &str, what: &'static str) {
            let e = Event { what, blocks: self.blocks.clone() };
            if let Some(a) = self.last.get(name) {
                pair(a, &e, "", self.out);
            }
            for f in &mut self.first {
                f.entry(name.into()).or_insert_with(|| e.clone());
            }
            if !what.starts_with("read") {
                for (_, names, changed) in self.computed.values_mut() {
                    *changed |= names.contains(name);
                }
            }
            self.last.insert(name.into(), e);
        }
        fn computes(&mut self, e: &Expr) {
            let now = Event { what: "computed", blocks: self.blocks.clone() };
            if let Some((before, _, changed)) = self.computed.get(&e.to_string()) {
                pair(before, &now, if *changed { " changed" } else { " same" }, self.out);
            }
            self.computed.insert(e.to_string(), (now, variables(e), false));
        }
        fn reads(&mut self, e: &Expr, what: &'static str) {
            variables(e).iter().for_each(|n| self.see(n, what));
        }
        fn block(&mut self, b: &[Stmt], kind: &'static str) {
            self.next += 1;
            self.blocks.push((self.next, kind));
            for s in b {
                self.stmt(s);
            }
            self.blocks.pop();
        }
        fn stmt(&mut self, s: &Stmt) {
            match s {
                Stmt::Let(n, _) | Stmt::Assign(n, _) | Stmt::AssignIndex(n, ..) if !self.live.contains(n.as_str()) => {}
                Stmt::Let(n, e) => {
                    if pure(e) && !e.args.is_empty() {
                        self.computes(e);
                    }
                    self.reads(e, match e.op {
                        Op::Var(_) => "copied by a let",
                        _ if pure(e) => "read by a pure let",
                        _ => "read by a let",
                    });
                    self.see(n, "let");
                }
                Stmt::Assign(n, e) => {
                    self.reads(e, "read by a write");
                    self.see(n, "write");
                }
                Stmt::AssignIndex(n, _, e) => {
                    self.reads(e, "read by a write");
                    self.see(n, "write to an element");
                }
                Stmt::BreakIf(e) => self.reads(e, "read by a break"),
                Stmt::If(c, t, e) => {
                    self.reads(c, "read by a condition");
                    self.block(t, "if");
                    self.block(e, "else");
                }
                Stmt::Loop(form, _, n, b) => {
                    self.first.push(BTreeMap::new());
                    self.block(b, match (form, n) {
                        (_, 0) => "empty loop",
                        (Form::Range, _) => "for",
                        (Form::While, _) => "while",
                    });
                    let first = self.first.pop().expect("pushed above");
                    if *n > 1 {
                        for (name, f) in &first {
                            pair(&self.last[name], f, " again", self.out);
                        }
                    }
                }
            }
        }
    }
    let mut found = BTreeSet::new();
    let mut w = Walk {
        last: BTreeMap::new(),
        first: vec![],
        blocks: vec![],
        next: 0,
        live: live(p),
        computed: BTreeMap::new(),
        out: &mut found,
    };
    p.body.iter().for_each(|s| w.stmt(s));
    p.outputs.iter().for_each(|e| w.reads(e, "read by the result"));
    out.extend(found.into_iter().map(|(g, k)| (g, format!("{} {k}", if p.top_level { "top level" } else { "function" }))));
}

fn variables(e: &Expr) -> BTreeSet<String> {
    let mut names = BTreeSet::new();
    e.visit(&mut |x| {
        if let Op::Var(v) = &x.op {
            names.insert(v.clone());
        }
    });
    names
}

/// Variables whose value can reach the result. A name counts for all variables that have it.
fn live(p: &Program) -> BTreeSet<&str> {
    fn read<'a>(e: &'a Expr, out: &mut BTreeSet<&'a str>) {
        if let Op::Var(v) = &e.op {
            out.insert(v);
        }
        e.args.iter().for_each(|a| read(a, out));
    }
    /// Whether the block writes a live variable.
    fn walk<'a>(b: &'a [Stmt], out: &mut BTreeSet<&'a str>) -> bool {
        let mut any = false;
        for s in b.iter().rev() {
            any |= match s {
                Stmt::Let(n, e) | Stmt::Assign(n, e) | Stmt::AssignIndex(n, _, e) => {
                    let live = out.contains(n.as_str());
                    if live {
                        read(e, out);
                    }
                    live
                }
                Stmt::BreakIf(c) => {
                    read(c, out);
                    false
                }
                Stmt::If(c, t, e) => {
                    let live = walk(t, out) | walk(e, out);
                    if live {
                        read(c, out);
                    }
                    live
                }
                Stmt::Loop(_, _, _, b) => walk(b, out),
            };
        }
        any
    }
    let mut out = BTreeSet::new();
    p.outputs.iter().for_each(|e| read(e, &mut out));
    // A loop can carry a value back to an earlier statement.
    loop {
        let n = out.len();
        walk(&p.body, &mut out);
        if out.len() == n {
            return out;
        }
    }
}

/// Whether the optimizer may move or merge it: only operators, literals and variables.
fn pure(e: &Expr) -> bool {
    let mut pure = true;
    e.visit(&mut |x| {
        pure &= matches!(
            x.op,
            Op::Int(_) | Op::Float(_) | Op::Bool(_) | Op::Str(_) | Op::Var(_) | Op::Bin(_) | Op::Neg | Op::Not | Op::Array
        );
    });
    pure
}

fn values(v: &Canon, out: &mut BTreeSet<Kind>) {
    let class = |bits: u64| {
        let x = f64::from_bits(bits);
        match x.classify() {
            std::num::FpCategory::Nan => "nan",
            std::num::FpCategory::Infinite => "infinite",
            std::num::FpCategory::Subnormal => "subnormal",
            std::num::FpCategory::Zero if x.is_sign_negative() => "-0.0",
            std::num::FpCategory::Zero => "0.0",
            _ => "normal",
        }
    };
    match v {
        Canon::Float(b) => drop(out.insert((4, format!("number {}", class(*b))))),
        Canon::Tensor(shape, data) => {
            out.extend(data.iter().map(|b| (4, format!("tensor of rank {} {}", shape.len(), class(*b)))));
        }
        Canon::Int(i) => {
            let size = 64 - i.unsigned_abs().leading_zeros();
            out.insert((4, format!("integer {} {}", if *i < 0 { "below 0" } else { "from 0" }, size.div_ceil(16))));
        }
        Canon::Array(a) => a.iter().for_each(|x| values(x, out)),
        _ => {}
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_rare_kind_is_the_parent_more_often() {
        let mut s = Search::new(3, Some(Guide::Rare), true);
        for i in 0..20 {
            let mut p = gen::generate(i, &gen::ALL, true);
            p.schedule_seed = i;
            let e = Elite { program: Rc::new(p), size: 1, count: if i == 7 { 1 } else { 100 } };
            s.archive[0].insert(i.to_string(), e);
        }
        let hits = (0..1000).filter(|_| s.parent().expect("not empty").schedule_seed == 7).count();
        // One draw gives 50, and one of eight draws 337.
        assert!((250..450).contains(&hits), "{hits}");
    }

    #[test]
    fn the_smallest_program_of_a_kind_stays() {
        let ok = Report { ran: true, ..Report::default() };
        let small = gen::generate(1, &gen::ALL, true);
        let mut large = small.clone();
        large.body.extend(small.body.clone());
        assert!(large.size() > small.size());
        let mut s = Search::new(3, Some(Guide::Rare), true);
        for p in [&large, &small, &large] {
            s.learn(p.clone(), &ok);
        }
        let e = &s.archive[0][&cell(&small).to_string()];
        assert_eq!((e.count, e.size, &*e.program), (3, small.size(), &small));
    }
}
