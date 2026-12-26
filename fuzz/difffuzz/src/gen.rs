//! Seeded, type-directed program generation.
//!
//! Generation runs backwards from types: to build an expression of type `T`,
//! pick an operation that yields `T`, then build its operands. `(seed,
//! profile, avoid_gaps)` fully determines a program.

use crate::ast::{Expr, Form, Func, Op, Program, Stmt, Ty};
use crate::rng::Rng;
use crate::stats::{self, Arg, Stat};

/// What a program is made of. Each has a weight in a profile, and each program
/// rescales the weights (swarm testing), so rare mixes do occur.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Feature {
    Arith,
    Math,
    Logic,
    Str,
    Array,
    Tensor,
    Broadcast,
    TensorScalar,
    TensorMethod,
    Reduce,
    View,
    Matmul,
    Control,
    Helper,
    /// Type-correct text that must fail at run time: bad index, bad shapes.
    Invalid,
    /// Statistics functions. Only [`STATS`] has them, so the programs of every other profile stay as
    /// they were before these existed.
    Stats,
}

pub const FEATURES: usize = Feature::Stats as usize + 1;

#[derive(Debug, Clone)]
pub struct Profile {
    pub name: &'static str,
    /// In `Feature` order.
    pub weights: [u32; FEATURES],
}

pub const PROFILES: [Profile; 3] = [
    Profile { name: "mixed", weights: [8, 4, 4, 3, 4, 8, 6, 6, 6, 6, 5, 4, 6, 3, 1, 0] },
    Profile { name: "scalar", weights: [10, 5, 6, 4, 5, 0, 0, 0, 0, 0, 0, 0, 10, 5, 1, 0] },
    Profile { name: "tensor", weights: [4, 2, 1, 0, 2, 10, 9, 9, 9, 9, 8, 7, 4, 2, 1, 0] },
];

/// Large tensors, for tier B: only these reach the parallel kernels. Built by
/// [`Gen::large_program`], which ignores the weights. Far slower per program.
pub const PARALLEL: Profile = Profile { name: "parallel", weights: [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0] };

/// For tier D: no control flow, which `teach::flatten` would drop, and nothing
/// that fails on purpose, since one failure ends the program.
pub const TEACHER: Profile =
    Profile { name: "teacher", weights: [8, 8, 2, 3, 1, 8, 8, 8, 8, 9, 5, 7, 0, 2, 0, 0] };

/// Statistics functions on arrays and numbers, with control flow around them. Not part of [`ALL`].
pub const STATS: Profile =
    Profile { name: "stats", weights: [4, 2, 3, 1, 5, 0, 0, 0, 0, 0, 0, 0, 8, 4, 1, 10] };

/// Placeholder for "every profile in turn"; [`generate`] resolves it by seed.
/// One program in 50 is a slow parallel one.
pub const ALL: Profile = Profile { name: "all", weights: [0; FEATURES] };

fn of_seed(seed: u64) -> &'static Profile {
    if seed % 50 == 49 {
        &PARALLEL
    } else {
        &PROFILES[(seed % PROFILES.len() as u64) as usize]
    }
}

pub fn profile(name: &str) -> Option<Profile> {
    PROFILES.iter().chain([&PARALLEL, &TEACHER, &STATS, &ALL]).find(|p| p.name == name).cloned()
}

/// A known difference between the executors. The generator avoids it unless
/// told not to, so it does not hide other bugs; `--with-gaps` retests it.
pub struct KnownGap {
    pub id: &'static str,
    /// Where the difference is recorded.
    pub reference: &'static str,
    pub matches: fn(&Expr) -> bool,
}

pub const KNOWN_GAPS: &[KnownGap] = &[KnownGap {
    id: "optimizer-moves-shape-errors",
    reference: "docs/journal/0008-differential-fuzzer.md, B6: `--mir-opt` may delete an unused tensor \
                operation whose shapes do not match, or hoist it out of a loop that runs zero times",
    matches: |e| {
        if !matches!(e.op, Op::Bin(_)) {
            return false;
        }
        match (&e.args[0].ty, &e.args[1].ty) {
            (Ty::Tensor(a), Ty::Tensor(b)) => {
                a.iter().rev().zip(b.iter().rev()).any(|(x, y)| x != y && *x != 1 && *y != 1)
            }
            _ => false,
        }
    },
}];

pub fn known_gap(e: &Expr) -> Option<&'static str> {
    KNOWN_GAPS.iter().find(|g| (g.matches)(e)).map(|g| g.id)
}

const MAX_DEPTH: usize = 4;
pub const MAX_BLOCK_DEPTH: usize = 2;
/// Expression nodes per program; past it every choice is a leaf.
pub const NODE_BUDGET: usize = 220;
/// String concatenations per program, counting those inside called helpers.
/// Each can double a string, so this bounds the longest one; there are none
/// in loops.
pub const CONCAT_BUDGET: usize = 12;
/// Percentage of programs allowed to fail on purpose. An error ends a program,
/// so most programs avoid them.
const MAY_FAIL_PCT: usize = 20;

#[derive(Clone)]
struct Helper {
    func: Func,
    /// Including those of helpers it calls.
    concats: usize,
}

pub struct Gen {
    rng: Rng,
    weights: [u32; FEATURES],
    avoid_gaps: bool,
    scope: Vec<(String, Ty)>,
    /// Initializers so far, for [`Gen::repeat`].
    inits: Vec<Expr>,
    helpers: Vec<Helper>,
    next_name: usize,
    nodes: usize,
    concats: usize,
    loops: usize,
    may_fail: bool,
}

/// Build the program for `seed`. With `avoid_gaps`, no expression matches a
/// [`KNOWN_GAPS`] entry.
pub fn generate(seed: u64, profile: &Profile, avoid_gaps: bool) -> Program {
    let profile = if profile.name == ALL.name { of_seed(seed) } else { profile };
    let mut rng = Rng::new(seed);
    // Swarm: scale every weight by 0, 1/2, 1, 2 or 4 for this program only.
    let mut weights = profile.weights;
    for w in weights[..Feature::Stats as usize].iter_mut() {
        *w = (*w * *rng.pick(&[0, 1, 2, 2, 4, 8])).div_ceil(2);
    }
    let may_fail = rng.chance(MAY_FAIL_PCT) && profile.weights[Feature::Invalid as usize] > 0;
    if !may_fail {
        weights[Feature::Invalid as usize] = 0;
    }
    let mut g = Gen {
        rng,
        weights,
        avoid_gaps,
        scope: vec![],
        inits: vec![],
        helpers: vec![],
        next_name: 0,
        nodes: 0,
        concats: 0,
        loops: 0,
        may_fail,
    };
    let mut p = if profile.name == PARALLEL.name { g.large_program() } else { g.program() };
    p.schedule_seed = seed;
    p
}

/// A place in a program that exists, for [`Gen::at`].
pub struct Place<'a> {
    pub helpers: &'a [Func],
    pub scope: &'a [(String, Ty)],
    /// Initializers of the program, which a new `let` may repeat.
    pub inits: &'a [Expr],
    /// Loops around the place.
    pub loops: usize,
    /// Names with this number or a higher one are free.
    pub next_name: usize,
    /// String concatenations the program already has.
    pub concats: usize,
}

/// Nodes that one edit may add.
const EDIT_NODES: usize = 60;

fn leaf(op: Op, ty: Ty) -> Expr {
    Expr::new(op, vec![], ty)
}

fn is_array(t: &Ty) -> bool {
    matches!(t, Ty::Array(..))
}

fn array_of(t: &Ty, n: usize) -> Ty {
    Ty::Array(Box::new(t.clone()), n)
}

/// String concatenations in `e`, counting those of the helpers it calls.
pub fn concats_in(e: &Expr, helpers: &[Func]) -> usize {
    let mut n = 0;
    e.visit(&mut |x| match &x.op {
        Op::Bin("+") if x.ty == Ty::Str => n += 1,
        // A helper only calls earlier ones, so this ends.
        Op::Call(f) => {
            if let Some(i) = helpers.iter().position(|h| h.name == *f) {
                n += concats_in(&helpers[i].body, &helpers[..i]);
            }
        }
        _ => {}
    });
    n
}

impl Gen {
    /// A generator for parts of an existing program. Its weights are those of a random program.
    pub fn at(rng: &mut Rng, place: &Place, avoid_gaps: bool) -> Gen {
        let mut weights = rng.pick(&PROFILES).weights;
        for w in weights.iter_mut() {
            *w = (*w * *rng.pick(&[0, 1, 2, 2, 4, 8])).div_ceil(2);
        }
        weights[Feature::Invalid as usize] = 0;
        let helpers = (0..place.helpers.len())
            .map(|i| Helper {
                func: place.helpers[i].clone(),
                concats: concats_in(&place.helpers[i].body, &place.helpers[..i]),
            })
            .collect();
        Gen {
            rng: Rng::new(rng.next()),
            weights,
            avoid_gaps,
            scope: place.scope.to_vec(),
            inits: place.inits.to_vec(),
            helpers,
            next_name: place.next_name,
            nodes: NODE_BUDGET - EDIT_NODES,
            concats: place.concats,
            loops: place.loops,
            may_fail: false,
        }
    }

    fn w(&self, f: Feature) -> u32 {
        self.weights[f as usize]
    }

    fn fresh(&mut self, prefix: &str) -> String {
        self.next_name += 1;
        format!("{prefix}{}", self.next_name - 1)
    }

    fn program(&mut self) -> Program {
        let n_helpers = if self.w(Feature::Helper) > 0 { self.rng.below(3) } else { 0 };
        for _ in 0..n_helpers {
            let n = 1 + self.rng.below(2);
            let params: Vec<(String, Ty)> = (0..n).map(|_| (self.fresh("p"), self.ty())).collect();
            self.scope = params.clone();
            let ret = self.ty();
            // Pushed after its body is built, so helpers never recurse.
            self.concats = 0;
            let body = self.expr(&ret, 1);
            let name = self.fresh("f");
            self.helpers.push(Helper { func: Func { name, params, body }, concats: self.concats });
        }
        self.scope.clear();
        self.concats = 0;
        let top_level = self.rng.chance(40);
        let n = 2 + self.rng.below(7);
        let body: Vec<Stmt> = (0..n).map(|_| self.stmt(0)).collect();
        let mut outputs: Vec<Expr> =
            self.scope.iter().map(|(v, t)| leaf(Op::Var(v.clone()), t.clone())).collect();
        // Leave some bindings unused: dead code is an optimizer target.
        outputs.retain(|_| self.rng.chance(75));
        let t = self.ty();
        outputs.push(self.expr(&t, 0));
        let helpers = std::mem::take(&mut self.helpers).into_iter().map(|h| h.func).collect();
        Program { helpers, body, outputs, top_level, schedule_seed: 0 }
    }

    /// Straight-line code on tensors of 102,400 elements. That size reaches
    /// every parallel kernel: 320x320 is above both the matmul (2^24
    /// multiply-adds) and the element-wise (100,000) threshold, and it
    /// reshapes to 25 matrices of 64x64 for `bmm`.
    fn large_program(&mut self) -> Program {
        let shapes = [vec![320, 320], vec![25, 64, 64], vec![102_400]];
        let mut body = Vec::new();
        for i in 0..4 + self.rng.below(4) {
            let shape = if i < 2 { self.rng.pick(&shapes[..2]) } else { self.rng.pick(&shapes) }.clone();
            let ty = Ty::Tensor(shape.clone());
            let e = if i < 2 { leaf(Op::Randn, ty.clone()) } else { self.large(&shape, &shapes) };
            let name = self.fresh("v");
            self.scope.push((name.clone(), ty));
            body.push(Stmt::Let(name, e));
        }
        let mut outputs = Vec::new();
        for (v, t) in self.scope.clone() {
            let var = leaf(Op::Var(v), t);
            if self.rng.chance(50) {
                let m = *self.rng.pick(&["sum", "mean", "binned_sum"]);
                outputs.push(Expr::new(Op::Method(m), vec![var], Ty::Float));
            } else if self.rng.chance(70) {
                outputs.push(var);
            }
        }
        let top_level = self.rng.chance(40);
        Program { helpers: vec![], body, outputs, top_level, schedule_seed: 0 }
    }

    /// A variable of this shape, or new data.
    fn operand(&mut self, shape: &[usize]) -> Expr {
        let ty = Ty::Tensor(shape.to_vec());
        let vars: Vec<String> =
            self.scope.iter().filter(|(_, t)| *t == ty).map(|(n, _)| n.clone()).collect();
        if vars.is_empty() || self.rng.chance(15) {
            return leaf(Op::Randn, ty);
        }
        leaf(Op::Var(self.rng.pick(&vars).clone()), ty)
    }

    fn large(&mut self, s: &[usize], shapes: &[Vec<usize>]) -> Expr {
        let ty = Ty::Tensor(s.to_vec());
        let op = *self.rng.pick(&["+", "-", "*", "/"]);
        match self.rng.below(8) {
            0..=2 if s.len() > 1 => {
                let m = if s.len() == 2 { "matmul" } else { "bmm" };
                Expr::new(Op::Method(m), vec![self.operand(s), self.operand(s)], ty)
            }
            3 if s.len() > 1 => {
                Expr::new(Op::Method("transpose_last_two"), vec![self.operand(s)], ty)
            }
            4 => {
                let from = self.rng.pick(shapes).clone();
                Expr::new(Op::Reshape("reshape"), vec![self.operand(&from)], ty)
            }
            5 => {
                let x = leaf(Op::Float(self.float()), Ty::Float);
                Expr::new(Op::Bin(op), vec![self.operand(s), x], ty)
            }
            6 => {
                let row = leaf(Op::Randn, Ty::Tensor(vec![s[s.len() - 1]]));
                Expr::new(Op::Bin(op), vec![self.operand(s), row], ty)
            }
            _ => Expr::new(Op::Bin(op), vec![self.operand(s), self.operand(s)], ty),
        }
    }

    // ── Types ────────────────────────────────────────────────────────────

    fn ty(&mut self) -> Ty {
        let w = [3, 5, 2, self.w(Feature::Str), self.w(Feature::Array), self.w(Feature::Tensor)];
        match self.rng.weighted(&w) {
            0 => Ty::Int,
            1 => Ty::Float,
            2 => Ty::Bool,
            3 => Ty::Str,
            4 => {
                let elem = self.rng.pick(&[Ty::Int, Ty::Float, Ty::Float, Ty::Str, Ty::Bool]).clone();
                if elem == Ty::Float && self.w(Feature::Stats) > 0 {
                    return array_of(&elem, *self.rng.pick(&stats::LENGTHS));
                }
                array_of(&elem, 1 + self.rng.below(4))
            }
            _ => Ty::Tensor(self.shape()),
        }
    }

    fn shape(&mut self) -> Vec<usize> {
        let rank = *self.rng.pick(&[1, 1, 2, 2, 2, 2, 3, 0]);
        (0..rank).map(|_| self.dim()).collect()
    }

    fn dim(&mut self) -> usize {
        *self.rng.pick(&[1, 2, 2, 3, 3, 4, 5])
    }

    // ── Statements ───────────────────────────────────────────────────────

    /// Variables a statement may write: never loop counters.
    fn assignable(&self, keep: fn(&Ty) -> bool) -> Vec<(String, Ty)> {
        self.scope.iter().filter(|(n, t)| n.starts_with('v') && keep(t)).cloned().collect()
    }

    /// A variable to write: half the time one that a recent initializer read,
    /// if any, since writes that miss every read cannot expose a stale value.
    fn target(&mut self, vars: &[(String, Ty)]) -> (String, Ty) {
        let mut read = Vec::new();
        for e in self.inits.iter().rev().take(3) {
            e.visit(&mut |x| {
                if let Op::Var(v) = &x.op {
                    read.extend(vars.iter().filter(|(n, _)| n == v).cloned());
                }
            });
        }
        let from = if !read.is_empty() && self.rng.chance(50) { &read } else { vars };
        self.rng.pick(from).clone()
    }

    fn block(&mut self, depth: usize) -> Vec<Stmt> {
        let mark = self.scope.len();
        let n = 1 + self.rng.below(3);
        let b = (0..n).map(|_| self.stmt(depth + 1)).collect();
        self.scope.truncate(mark);
        b
    }

    pub fn stmt(&mut self, depth: usize) -> Stmt {
        let vars = self.assignable(|_| true);
        let arrays = self.assignable(is_array);
        let w = [
            8,
            if vars.is_empty() { 0 } else { 8 },
            if arrays.is_empty() { 0 } else { self.w(Feature::Array) },
            if depth < MAX_BLOCK_DEPTH { self.w(Feature::Control) } else { 0 },
            if depth < MAX_BLOCK_DEPTH { self.w(Feature::Control) } else { 0 },
            if depth < MAX_BLOCK_DEPTH { self.w(Feature::Control).div_ceil(3) } else { 0 },
            if self.loops > 0 { 2 } else { 0 },
        ];
        match self.rng.weighted(&w) {
            0 => {
                // Sometimes shadow a visible name, at the same type.
                let (name, t) = if !vars.is_empty() && self.rng.chance(15) {
                    self.rng.pick(&vars).clone()
                } else {
                    // Often the type of an earlier initializer, so it can repeat.
                    let t = if !self.inits.is_empty() && self.rng.chance(30) {
                        self.rng.pick(&self.inits).ty.clone()
                    } else {
                        self.ty()
                    };
                    (self.fresh("v"), t)
                };
                let e = self.repeat(&t).unwrap_or_else(|| self.expr(&t, 0));
                self.inits.push(e.clone());
                self.scope.push((name.clone(), t));
                Stmt::Let(name, e)
            }
            1 => {
                let (name, t) = self.target(&vars);
                Stmt::Assign(name, self.expr(&t, 0))
            }
            2 => {
                let (name, t) = self.target(&arrays);
                let Ty::Array(elem, n) = t else { unreachable!() };
                let i = self.rng.below(n);
                Stmt::AssignIndex(name, i, self.expr(&elem, 1))
            }
            3 => {
                let c = self.expr(&Ty::Bool, 1);
                let t = self.block(depth);
                let e = if self.rng.chance(60) { self.block(depth) } else { vec![] };
                Stmt::If(c, t, e)
            }
            5 => self.division_loop(depth),
            6 => Stmt::BreakIf(self.expr(&Ty::Bool, 1)),
            _ => {
                let var = self.fresh("k");
                // Zero iterations matter: hoisted code must not run then.
                let n = *self.rng.pick(&[0, 1, 2, 3, 4]);
                self.scope.push((var.clone(), Ty::Int));
                self.loops += 1;
                let b = self.block(depth);
                self.loops -= 1;
                self.scope.pop();
                Stmt::Loop(*self.rng.pick(&[Form::Range, Form::While]), var, n, b)
            }
        }
    }

    /// A loop around a division that does not change from pass to pass and may
    /// be by zero. The program is right as long as the division stays where it
    /// is: the loop runs zero times, or leaves before dividing. Moving it out
    /// of such a loop is the classic loop-optimizer bug, and random loops
    /// almost never set it up.
    fn division_loop(&mut self, depth: usize) -> Stmt {
        let var = self.fresh("k");
        let dividend = self.leaf(&Ty::Int);
        let ints: Vec<String> =
            self.scope.iter().filter(|(_, t)| *t == Ty::Int).map(|(n, _)| n.clone()).collect();
        let divisor = if !ints.is_empty() && self.rng.chance(50) {
            Op::Var(self.rng.pick(&ints).clone())
        } else {
            Op::Int(*self.rng.pick(&[0, 0, 0, 2, -1]))
        };
        let divisor = leaf(divisor, Ty::Int);
        // The third kind does divide by zero, so only programs that may fail.
        let (n, leaves) = match self.rng.below(if self.may_fail { 3 } else { 2 }) {
            0 => (0, false),
            1 => (1 + self.rng.below(3), true),
            _ => (1 + self.rng.below(3), false),
        };
        let mark = self.scope.len();
        self.scope.push((var.clone(), Ty::Int));
        self.loops += 1;
        let mut b = Vec::new();
        if leaves {
            let zero = leaf(Op::Int(0), Ty::Int);
            b.push(Stmt::BreakIf(Expr::new(Op::Bin("=="), vec![divisor.clone(), zero], Ty::Bool)));
        }
        let q = self.fresh("v");
        let op = *self.rng.pick(&["/", "%"]);
        b.push(Stmt::Let(q.clone(), Expr::new(Op::Bin(op), vec![dividend, divisor], Ty::Int)));
        self.scope.push((q, Ty::Int));
        b.extend(self.block(depth));
        self.loops -= 1;
        self.scope.truncate(mark);
        Stmt::Loop(*self.rng.pick(&[Form::Range, Form::While, Form::While]), var, n, b)
    }

    /// An earlier initializer, used again. Optimizer passes that compare
    /// expressions need equal ones, which random choice almost never gives.
    fn repeat(&mut self, ty: &Ty) -> Option<Expr> {
        let fits = |e: &&Expr| {
            let mut ok = e.ty == *ty;
            e.visit(&mut |x| {
                ok &= match &x.op {
                    Op::Var(v) => self.scope.contains(&(v.clone(), x.ty.clone())),
                    // These would escape the concatenation budget.
                    Op::Bin("+") => x.ty != Ty::Str,
                    Op::Call(f) => !f.starts_with('f') || f.starts_with("flo"),
                    _ => true,
                };
            });
            ok && !e.args.is_empty()
        };
        let found: Vec<Expr> = self.inits.iter().filter(fits).cloned().collect();
        (!found.is_empty() && self.rng.chance(40)).then(|| self.rng.pick(&found).clone())
    }

    // ── Expressions ──────────────────────────────────────────────────────

    pub fn expr(&mut self, ty: &Ty, depth: usize) -> Expr {
        self.nodes += 1;
        if depth >= MAX_DEPTH || self.nodes > NODE_BUDGET || self.rng.chance(12 + 8 * depth) {
            return self.leaf(ty);
        }
        let e = self.compound(ty, depth + 1);
        if self.avoid_gaps && known_gap(&e).is_some() {
            return self.leaf(ty);
        }
        e
    }

    pub fn leaf(&mut self, ty: &Ty) -> Expr {
        let vars: Vec<String> =
            self.scope.iter().filter(|(_, t)| t == ty).map(|(n, _)| n.clone()).collect();
        if !vars.is_empty() && self.rng.chance(75) {
            return leaf(Op::Var(self.rng.pick(&vars).clone()), ty.clone());
        }
        let op = match ty {
            Ty::Int => Op::Int(*self.rng.pick(&[
                0, 1, 2, 3, 7, 100, -1, -13, 65536, i64::MAX, i64::MIN, 1 << 53,
            ])),
            Ty::Float => Op::Float(self.float()),
            Ty::Bool => Op::Bool(self.rng.chance(50)),
            Ty::Str => Op::Str(
                self.rng
                    .pick(&["", "a", "ab", "x y", "h\u{e9}llo", "\u{65e5}\u{672c}", "e\u{301}"])
                    .to_string(),
            ),
            Ty::Tensor(_) => Op::Tensor((0..ty.tensor_len()).map(|_| self.float()).collect()),
            Ty::Array(t, n) => {
                let items = (0..*n).map(|_| self.leaf(t)).collect();
                return Expr::new(Op::Array, items, ty.clone());
            }
        };
        leaf(op, ty.clone())
    }

    /// Edge values, small exact values and full-mantissa values in equal
    /// parts; the last are where rounding differences show.
    fn float(&mut self) -> f64 {
        match self.rng.below(3) {
            0 => *self.rng.pick(&[0.0, -0.0, 1.0, -1.0, 0.5, 1e16, 1e-9, 1e300, 5e-324, 49.0]),
            1 => self.rng.below(41) as f64 - 20.0,
            _ => ((self.rng.next() >> 11) as f64 / (1u64 << 53) as f64 - 0.5) * 20.0,
        }
    }

    /// Whether `n` more concatenations fit. Callers then add them.
    fn can_concat(&self, n: usize) -> bool {
        n == 0 || (self.loops == 0 && self.concats + n <= CONCAT_BUDGET)
    }

    fn compound(&mut self, ty: &Ty, d: usize) -> Expr {
        // Operations that can yield any type come first.
        let helpers: Vec<usize> = (0..self.helpers.len())
            .filter(|&i| self.helpers[i].func.body.ty == *ty && self.can_concat(self.helpers[i].concats))
            .collect();
        let is_tensor = matches!(ty, Ty::Tensor(_));
        let scalar = !is_tensor && !is_array(ty);
        let w = [
            60,
            self.w(Feature::Control),
            if helpers.is_empty() { 0 } else { 4 * self.w(Feature::Helper) },
            if scalar { self.w(Feature::Array) } else { 0 },
            if scalar || is_tensor { self.w(Feature::Invalid) } else { 0 },
        ];
        match self.rng.weighted(&w) {
            1 => {
                let c = self.expr(&Ty::Bool, d);
                let (a, b) = (self.expr(ty, d), self.expr(ty, d));
                return Expr::new(Op::If, vec![c, a, b], ty.clone());
            }
            2 => {
                let h = self.helpers[*self.rng.pick(&helpers)].clone();
                self.concats += h.concats;
                let args = h.func.params.iter().map(|(_, t)| self.expr(t, d)).collect();
                return Expr::new(Op::Call(h.func.name), args, ty.clone());
            }
            3 => {
                let n = 1 + self.rng.below(4);
                let i = self.rng.below(n);
                return self.index(ty, n, i, d);
            }
            4 if scalar => {
                let n = 1 + self.rng.below(3);
                let past_end = n + self.rng.below(2);
                return self.index(ty, n, past_end, d);
            }
            4 => return self.bad_shapes(ty, d),
            _ => {}
        }
        match ty {
            Ty::Int => self.int(d),
            Ty::Float => self.float_expr(d),
            Ty::Bool => self.bool_expr(d),
            Ty::Str if self.rng.chance(25) => {
                let t = self.rng.pick(&[Ty::Int, Ty::Float, Ty::Bool]).clone();
                self.call("to_string", &[t], Ty::Str, d)
            }
            Ty::Str if self.can_concat(1) => {
                self.concats += 1;
                self.bin(&["+"], &Ty::Str, Ty::Str, d)
            }
            Ty::Str => self.leaf(ty),
            Ty::Array(t, n) => self.array(t, *n, d),
            Ty::Tensor(s) => self.tensor(s, d),
        }
    }

    fn index(&mut self, ty: &Ty, n: usize, i: usize, d: usize) -> Expr {
        let a = self.expr(&array_of(ty, n), d);
        Expr::new(Op::Index, vec![a, leaf(Op::Int(i as i64), Ty::Int)], ty.clone())
    }

    /// Two operands that cannot broadcast, claiming the type `ty`.
    fn bad_shapes(&mut self, ty: &Ty, d: usize) -> Expr {
        let (m, n) = (2 + self.rng.below(2), 2 + self.rng.below(3));
        let a = self.expr(&Ty::Tensor(vec![m, n]), d);
        let b = self.expr(&Ty::Tensor(vec![m, n + 1]), d);
        Expr::new(Op::Bin(self.rng.pick::<&str>(&["+", "*"])), vec![a, b], ty.clone())
    }

    fn bin(&mut self, ops: &[&'static str], operand: &Ty, ty: Ty, d: usize) -> Expr {
        let op = *self.rng.pick(ops);
        let (a, b) = (self.expr(operand, d), self.expr(operand, d));
        Expr::new(Op::Bin(op), vec![a, b], ty)
    }

    fn call(&mut self, name: &str, args: &[Ty], ty: Ty, d: usize) -> Expr {
        let args = args.iter().map(|t| self.expr(t, d)).collect();
        Expr::new(Op::Call(name.into()), args, ty)
    }

    fn method(&mut self, name: &'static str, args: &[Ty], ty: Ty, d: usize) -> Expr {
        let args = args.iter().map(|t| self.expr(t, d)).collect();
        Expr::new(Op::Method(name), args, ty)
    }

    fn int(&mut self, d: usize) -> Expr {
        let w = [
            3 * self.w(Feature::Arith),
            self.w(Feature::Arith),
            self.w(Feature::Arith),
            self.w(Feature::Array),
            self.w(Feature::Str),
            self.w(Feature::Tensor),
            1,
        ];
        match self.rng.weighted(&w) {
            0 if !self.may_fail && self.rng.chance(40) => {
                let op = *self.rng.pick(&["/", "%"]);
                let by = *self.rng.pick(&[1, 2, 3, 7, -1, -13, i64::MAX, i64::MIN]);
                Expr::new(Op::Bin(op), vec![self.expr(&Ty::Int, d), leaf(Op::Int(by), Ty::Int)], Ty::Int)
            }
            0 if !self.may_fail => self.bin(&["+", "-", "*"], &Ty::Int, Ty::Int, d),
            0 => self.bin(&["+", "-", "*", "/", "%"], &Ty::Int, Ty::Int, d),
            1 => {
                let base = self.expr(&Ty::Int, d);
                let exp = leaf(Op::Int(self.rng.below(6) as i64), Ty::Int);
                Expr::new(Op::Bin("**"), vec![base, exp], Ty::Int)
            }
            2 => Expr::new(Op::Neg, vec![self.expr(&Ty::Int, d)], Ty::Int),
            3 => {
                let t = array_of(&Ty::Float, 1 + self.rng.below(4));
                self.call("len", &[t], Ty::Int, d)
            }
            4 => self.call("len", &[Ty::Str], Ty::Int, d),
            5 => {
                let t = Ty::Tensor(self.shape());
                self.method("len", &[t], Ty::Int, d)
            }
            _ => self.leaf(&Ty::Int),
        }
    }

    fn float_expr(&mut self, d: usize) -> Expr {
        let w = [
            3 * self.w(Feature::Arith),
            self.w(Feature::Arith),
            2 * self.w(Feature::Math),
            self.w(Feature::Math),
            3 * self.w(Feature::Reduce),
            self.w(Feature::Tensor),
            1,
            3 * self.w(Feature::Stats),
        ];
        match self.rng.weighted(&w) {
            0 => self.bin(&["+", "-", "*", "/", "%"], &Ty::Float, Ty::Float, d),
            1 => Expr::new(Op::Neg, vec![self.expr(&Ty::Float, d)], Ty::Float),
            2 => {
                let f = *self.rng.pick(&["sqrt", "abs", "floor", "exp", "tanh"]);
                self.call(f, &[Ty::Float], Ty::Float, d)
            }
            3 => self.call("float", &[Ty::Int], Ty::Float, d),
            4 => {
                let m = *self.rng.pick(&["sum", "mean", "max", "min", "var", "std", "binned_sum"]);
                let t = Ty::Tensor(self.shape());
                self.method(m, &[t], Ty::Float, d)
            }
            5 => {
                let s = self.shape();
                let at = s.iter().map(|&n| self.rng.below(n)).collect();
                Expr::new(Op::Get(at), vec![self.expr(&Ty::Tensor(s), d)], Ty::Float)
            }
            7 => {
                let s = self.rng.pick(stats::NUMBERS);
                let lengths: Vec<usize> = stats::LENGTHS.into_iter().filter(|&n| n >= s.min).collect();
                let n = *self.rng.pick(&lengths);
                let args = self.stat_args(s, n, d);
                Expr::new(Op::Stat(s.name, *self.rng.pick(s.parts)), args, Ty::Float)
            }
            _ => self.leaf(&Ty::Float),
        }
    }

    /// Arguments for `s` with data of length `n`. In a program that may fail, some are out of range.
    fn stat_args(&mut self, s: &Stat, n: usize, d: usize) -> Vec<Expr> {
        let float = |v: f64| leaf(Op::Float(v), Ty::Float);
        let int = |v: i64| leaf(Op::Int(v), Ty::Int);
        s.args
            .iter()
            .map(|a| match a {
                Arg::X => self.expr(&Ty::Float, d),
                Arg::P if self.may_fail && self.rng.chance(30) => self.expr(&Ty::Float, d),
                Arg::P if self.rng.chance(40) => float(*self.rng.pick(&[0.5, 0.025, 0.975, 1e-12, 0.9999999])),
                Arg::P => float((1 + self.rng.below(998)) as f64 / 999.0),
                Arg::Size => float(*self.rng.pick(&[0.5, 1.0, 2.0, 3.5, 10.0, 47.0, 1200.0, 1e6])),
                Arg::K if self.may_fail && self.rng.chance(20) => int(-1),
                Arg::K => int(self.rng.below(13) as i64),
                Arg::Trim => float(*self.rng.pick(&[0.0, 0.1, 0.25, 0.4])),
                Arg::Data => self.data(n, d),
                Arg::Other => {
                    let n = *self.rng.pick(&stats::LENGTHS);
                    self.data(n, d)
                }
                Arg::Positive => {
                    let items = (0..n).map(|_| float((1 + self.rng.below(60)) as f64 / 8.0)).collect();
                    Expr::new(Op::Array, items, array_of(&Ty::Float, n))
                }
                Arg::Labels => {
                    let first = self.rng.below(n);
                    let one = |i: usize, flip: bool| i == first || (i != (first + 1) % n && flip);
                    let items = (0..n).map(|i| float(f64::from(one(i, self.rng.chance(50))))).collect();
                    Expr::new(Op::Array, items, array_of(&Ty::Float, n))
                }
                Arg::Len => int(n as i64),
                Arg::Int(v) => int(*v),
            })
            .collect()
    }

    /// Mostly plain samples, some with equal values. Computed arrays and variables otherwise.
    fn data(&mut self, n: usize, d: usize) -> Expr {
        let ty = array_of(&Ty::Float, n);
        if self.rng.chance(50) {
            return self.expr(&ty, d);
        }
        self.nodes += 1;
        let ties = self.rng.chance(30);
        let value = |g: &mut Self| if ties { g.rng.below(5) as f64 } else { (g.rng.below(1 << 20) as f64 - 524288.0) / 1e5 };
        let items = (0..n).map(|_| leaf(Op::Float(value(self)), Ty::Float)).collect();
        Expr::new(Op::Array, items, ty)
    }

    fn bool_expr(&mut self, d: usize) -> Expr {
        const CMP: [&str; 6] = ["<", "<=", "==", "!=", ">", ">="];
        let logic = self.w(Feature::Logic);
        match self.rng.weighted(&[4, 4, self.w(Feature::Str), logic, logic]) {
            0 => self.bin(&CMP, &Ty::Int, Ty::Bool, d),
            1 => self.bin(&CMP, &Ty::Float, Ty::Bool, d),
            2 => self.bin(&["==", "!="], &Ty::Str, Ty::Bool, d),
            3 => self.bin(&["&&", "||"], &Ty::Bool, Ty::Bool, d),
            _ => Expr::new(Op::Not, vec![self.expr(&Ty::Bool, d)], Ty::Bool),
        }
    }

    fn array(&mut self, elem: &Ty, n: usize, d: usize) -> Expr {
        let ty = array_of(elem, n);
        if *elem == Ty::Float && n >= 2 && self.w(Feature::Stats) > 0 && self.rng.chance(40) {
            let s = self.rng.pick(stats::ARRAYS);
            let args = self.stat_args(s, n, d);
            return Expr::new(Op::Stat(s.name, ""), args, ty);
        }
        if n > 1 && self.rng.chance(35) {
            return self.call("array_push", &[array_of(elem, n - 1), elem.clone()], ty, d);
        }
        if *elem == Ty::Float && self.w(Feature::Tensor) > 0 && self.rng.chance(40) {
            let t = Ty::Tensor(self.refactor(n));
            return self.method("to_vec", &[t], ty, d);
        }
        let items = (0..n).map(|_| self.expr(elem, d)).collect();
        Expr::new(Op::Array, items, ty)
    }

    /// A rank-1 or rank-2 shape with `n` elements (`n > 0`).
    fn refactor(&mut self, n: usize) -> Vec<usize> {
        if self.rng.chance(30) {
            return vec![n];
        }
        let divisors: Vec<usize> = (1..=n).filter(|d| n % d == 0).collect();
        let a = *self.rng.pick(&divisors);
        vec![a, n / a]
    }

    fn tensor(&mut self, s: &[usize], d: usize) -> Expr {
        let ty = Ty::Tensor(s.to_vec());
        let matrix = s.len() == 2;
        let ones: Vec<usize> = (0..s.len()).filter(|&i| s[i] == 1).collect();
        let w = [
            2 * self.w(Feature::Broadcast),
            2 * self.w(Feature::TensorScalar),
            2 * self.w(Feature::TensorMethod),
            self.w(Feature::TensorMethod),
            if ones.is_empty() { 0 } else { 3 * self.w(Feature::Reduce) },
            if s.len() >= 2 { 2 * self.w(Feature::Matmul) } else { 0 },
            if matrix { 2 * self.w(Feature::View) } else { 0 },
            self.w(Feature::View),
            self.w(Feature::Arith),
            if s.is_empty() { 0 } else { self.w(Feature::View) },
            1,
        ];
        match self.rng.weighted(&w) {
            0 => {
                let (a, b) = self.broadcast_pair(s);
                let op = *self.rng.pick(&["+", "-", "*", "/"]);
                let (a, b) = (self.expr(&Ty::Tensor(a), d), self.expr(&Ty::Tensor(b), d));
                Expr::new(Op::Bin(op), vec![a, b], ty)
            }
            1 => {
                let op = *self.rng.pick(&["+", "-", "*", "/"]);
                let st = self.rng.pick(&[Ty::Float, Ty::Float, Ty::Int]).clone();
                let (t, x) = (self.expr(&ty, d), self.expr(&st, d));
                let args = if self.rng.chance(50) { vec![t, x] } else { vec![x, t] };
                Expr::new(Op::Bin(op), args, ty)
            }
            2 => {
                let m = *self.rng.pick(&["relu", "abs", "gelu", "softmax", "neg"]);
                self.method(m, &[ty.clone()], ty, d)
            }
            3 => match self.rng.below(5) {
                0 => self.method("scalar_mul", &[ty.clone(), Ty::Float], ty, d),
                1 => {
                    let at = s.iter().map(|&n| self.rng.below(n)).collect();
                    let args = vec![self.expr(&ty, d), self.expr(&Ty::Float, d)];
                    Expr::new(Op::Set(at), args, ty)
                }
                _ => {
                    let m = *self.rng.pick(&["add", "sub", "mul"]);
                    self.method(m, &[ty.clone(), ty.clone()], ty, d)
                }
            },
            4 => {
                // Axis reductions keep the reduced axis at length 1.
                let axis = *self.rng.pick(&ones);
                let mut from = s.to_vec();
                from[axis] = self.dim();
                let m = *self.rng.pick(&["sum_axis", "mean_axis", "max_axis", "min_axis"]);
                let t = self.expr(&Ty::Tensor(from), d);
                Expr::new(Op::Method(m), vec![t, leaf(Op::Int(axis as i64), Ty::Int)], ty)
            }
            5 if !matrix => {
                let k = self.dim();
                let args = [Ty::Tensor(vec![s[0], s[1], k]), Ty::Tensor(vec![s[0], k, s[2]])];
                self.method("bmm", &args, ty, d)
            }
            5 => {
                let k = self.dim();
                let args = [Ty::Tensor(vec![s[0], k]), Ty::Tensor(vec![k, s[1]])];
                if self.rng.chance(50) {
                    self.method("matmul", &args, ty, d)
                } else {
                    self.call("matmul", &args, ty, d)
                }
            }
            6 => {
                let m = *self.rng.pick(&["transpose", "transpose_last_two"]);
                self.method(m, &[Ty::Tensor(vec![s[1], s[0]])], ty, d)
            }
            7 => {
                let from = Ty::Tensor(self.refactor(ty.tensor_len()));
                let m = *self.rng.pick(&["reshape", "view_reshape"]);
                Expr::new(Op::Reshape(m), vec![self.expr(&from, d)], ty)
            }
            8 => Expr::new(Op::Neg, vec![self.expr(&ty, d)], ty),
            9 => {
                let starts: Vec<usize> = s.iter().map(|_| self.rng.below(3)).collect();
                let from = s.iter().zip(&starts).map(|(n, at)| n + at + self.rng.below(2)).collect();
                Expr::new(Op::Slice(starts), vec![self.expr(&Ty::Tensor(from), d)], ty)
            }
            _ => self.leaf(&ty),
        }
    }

    /// Two shapes that broadcast to `s`: length-1 axes on either side, and
    /// leading axes dropped from one side.
    fn broadcast_pair(&mut self, s: &[usize]) -> (Vec<usize>, Vec<usize>) {
        let (mut a, mut b) = (s.to_vec(), s.to_vec());
        for i in 0..s.len() {
            match self.rng.below(5) {
                0 => a[i] = 1,
                1 => b[i] = 1,
                _ => {}
            }
        }
        // An axis missing on one side must be full length on the other.
        let drop = if s.is_empty() || self.rng.chance(60) { 0 } else { 1 + self.rng.below(s.len()) };
        a[..drop].copy_from_slice(&s[..drop]);
        let b = b.split_off(drop);
        if self.rng.chance(50) {
            (a, b)
        } else {
            (b, a)
        }
    }
}
