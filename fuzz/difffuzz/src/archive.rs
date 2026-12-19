//! MAP-Elites archive: the smallest program found for every kind of behaviour.
//!
//! It only measures. Generation does not look at it, so the numbers are the
//! baseline for a search that does (`docs/program/PHASE2-DESIGN.md`, D5).

use std::collections::BTreeMap;
use std::fmt;

use crate::ast::{Expr, Op, Program, Ty, LARGE};
use crate::run::{self, Outcome};

/// What a program does, read off its text. Coarse on purpose: two programs in
/// one cell should exercise the same parts of CJC.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct Cell {
    /// Most frequent kind of operation; the first of [`FAMILIES`] wins a tie.
    pub family: &'static str,
    /// Highest tensor rank, 0 without tensors.
    pub rank: usize,
    pub broadcast: &'static str,
    /// Deepest expression: 1, 2, 3 to 4, or more.
    pub depth: &'static str,
    /// Largest tensor.
    pub memory: &'static str,
}

/// From special to common, so that a tie goes to the rarer kind.
pub const FAMILIES: [&str; 9] =
    ["matmul", "view", "reduce", "tensor function", "tensor arithmetic", "string", "array", "math", "scalar"];
pub const BROADCASTS: [&str; 5] = ["none", "scalar", "stretch", "rank", "stretch and rank"];
pub const DEPTHS: [&str; 4] = ["1", "2", "3-4", "5+"];
pub const MEMORY: [&str; 4] = ["none", "to 16", "to 4095", "parallel"];
pub const MAX_RANK: usize = 3;

/// Upper bound: many combinations cannot exist, such as a `matmul` without tensors.
pub const CELLS: usize = FAMILIES.len() * (MAX_RANK + 1) * BROADCASTS.len() * DEPTHS.len() * MEMORY.len();

impl fmt::Display for Cell {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{} | rank {} | broadcast {} | depth {} | memory {}",
            self.family, self.rank, self.broadcast, self.depth, self.memory
        )
    }
}

fn family(e: &Expr) -> Option<usize> {
    let tensor = |e: &Expr| matches!(e.ty, Ty::Tensor(_));
    let name = match &e.op {
        Op::Method("matmul" | "bmm") => "matmul",
        Op::Call(f) if f == "matmul" => "matmul",
        Op::Slice(_) | Op::Reshape(_) | Op::Method("transpose" | "transpose_last_two") => "view",
        Op::Method(m) if m.ends_with("_axis") => "reduce",
        Op::Method("sum" | "mean" | "max" | "min" | "var" | "std" | "binned_sum") => "reduce",
        Op::Method("relu" | "abs" | "gelu" | "softmax" | "neg") => "tensor function",
        Op::Method("add" | "sub" | "mul" | "scalar_mul") => "tensor arithmetic",
        Op::Bin(_) | Op::Neg if e.args.iter().any(tensor) => "tensor arithmetic",
        Op::Bin(_) | Op::Call(_) if e.args.iter().any(|a| a.ty == Ty::Str) || e.ty == Ty::Str => "string",
        Op::Array | Op::Index | Op::Get(_) | Op::Set(_) | Op::FromVec | Op::Method(_) => "array",
        Op::Call(f) if f == "array_push" || f == "len" => "array",
        Op::Call(f) if ["sqrt", "abs", "floor", "exp", "tanh"].contains(&f.as_str()) => "math",
        Op::Bin(_) | Op::Neg | Op::Not | Op::If => "scalar",
        _ => return None,
    };
    FAMILIES.iter().position(|f| *f == name)
}

fn depth(e: &Expr) -> usize {
    1 + e.args.iter().map(depth).max().unwrap_or(0)
}

pub fn cell(p: &Program) -> Cell {
    let mut counts = [0usize; FAMILIES.len()];
    let (mut rank, mut largest) = (0, 0);
    let (mut scalar, mut stretch, mut longer) = (false, false, false);
    p.visit(&mut |e| {
        if let Some(f) = family(e) {
            counts[f] += 1;
        }
        if let Ty::Tensor(s) = &e.ty {
            rank = rank.max(s.len());
            largest = largest.max(e.ty.tensor_len().max(1));
        }
        if matches!(e.op, Op::Bin(_) | Op::Method("add" | "sub" | "mul" | "scalar_mul")) {
            match (&e.args[0].ty, &e.args[1].ty) {
                (Ty::Tensor(a), Ty::Tensor(b)) => {
                    longer |= a.len() != b.len();
                    stretch |= a.iter().rev().zip(b.iter().rev()).any(|(x, y)| x != y);
                }
                (Ty::Tensor(_), _) | (_, Ty::Tensor(_)) => scalar = true,
                _ => {}
            }
        }
    });
    let mut deepest = 0;
    p.clone().roots_mut(&mut |e| deepest = deepest.max(depth(e)));
    let top = (0..counts.len()).rev().max_by_key(|&i| counts[i]).expect("families");
    Cell {
        // A program of literals and variables only counts as scalar.
        family: if counts[top] == 0 { "scalar" } else { FAMILIES[top] },
        rank,
        broadcast: BROADCASTS[match (stretch, longer) {
            (true, true) => 4,
            (false, true) => 3,
            (true, false) => 2,
            (false, false) => usize::from(scalar),
        }],
        depth: DEPTHS[match deepest {
            0 | 1 => 0,
            2 => 1,
            3 | 4 => 2,
            _ => 3,
        }],
        memory: MEMORY[match largest {
            0 => 0,
            1..=16 => 1,
            n if n < LARGE => 2,
            _ => 3,
        }],
    }
}

#[derive(Debug, Clone)]
pub struct Elite {
    pub program: Program,
    /// Programs that fell into this cell.
    pub count: usize,
}

#[derive(Debug, Default)]
pub struct Archive {
    pub cells: BTreeMap<Cell, Elite>,
}

impl Archive {
    /// Keep `p` if its cell is empty or holds a larger program.
    pub fn add(&mut self, p: Program) {
        match self.cells.get_mut(&cell(&p)) {
            None => drop(self.cells.insert(cell(&p), Elite { program: p, count: 1 })),
            Some(e) => {
                e.count += 1;
                if p.size() < e.program.size() {
                    e.program = p;
                }
            }
        }
    }

    /// All programs in one text, each after a [`MARK`] line. Not shrunk: that
    /// would move the operations into code whose result nobody sees.
    pub fn corpus(&self) -> String {
        self.cells.iter().map(|(c, e)| format!("{MARK}{c}\n{}", e.program.source())).collect()
    }
}

/// Starts a program in a corpus file.
pub const MARK: &str = "//# ";

/// `(cell, source)` of every program in a corpus text.
pub fn read_corpus(text: &str) -> Vec<(&str, &str)> {
    text.split(MARK).skip(1).map(|p| p.split_once('\n').expect("a program after its cell")).collect()
}

/// Every executor returns the same value.
pub fn runs(src: &str) -> bool {
    run::run_all(src).is_ok_and(|o| matches!(o[0], Outcome::Value(_)) && run::disagreement(&o).is_none())
}
