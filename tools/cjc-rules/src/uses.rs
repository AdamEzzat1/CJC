//! Where rules could apply in real programs.

use std::collections::BTreeMap;

use cjc_ast::visit::{walk_expr, AstVisitor};
use cjc_ast::{BinOp as B, Expr, ExprKind, Program, UnaryOp as U};

use crate::search::Rule;
use crate::term::{BinOp, Kind, Op, Term, UnOp};

fn bin(op: B) -> Option<BinOp> {
    Some(match op {
        B::Add => BinOp::Add,
        B::Sub => BinOp::Sub,
        B::Mul => BinOp::Mul,
        B::Div => BinOp::Div,
        B::Mod => BinOp::Mod,
        B::Eq => BinOp::Eq,
        B::Ne => BinOp::Ne,
        B::Lt => BinOp::Lt,
        B::Gt => BinOp::Gt,
        B::Le => BinOp::Le,
        B::Ge => BinOp::Ge,
        B::And => BinOp::And,
        B::Or => BinOp::Or,
        B::BitAnd => BinOp::BitAnd,
        B::BitOr => BinOp::BitOr,
        B::BitXor => BinOp::BitXor,
        B::Shl => BinOp::Shl,
        B::Shr => BinOp::Shr,
        _ => return None,
    })
}

fn un(op: U) -> UnOp {
    match op {
        U::Neg => UnOp::Neg,
        U::Not => UnOp::Not,
        U::BitNot => UnOp::BitNot,
    }
}

/// The kind of `e` if the expression alone shows it. `None` also stands for tensors and strings.
fn kind(e: &Expr) -> Option<Kind> {
    match &e.kind {
        ExprKind::IntLit(_) => Some(Kind::Int),
        ExprKind::FloatLit(_) => Some(Kind::Float),
        ExprKind::BoolLit(_) => Some(Kind::Bool),
        ExprKind::Unary { op, operand } => Op::un(un(*op), kind(operand)?).map(Op::kind),
        ExprKind::Binary { op, left, right } => Op::bin(bin(*op)?, kind(left)?, kind(right)?).map(Op::kind),
        _ => None,
    }
}

/// Literals, variables and operators that do not fail.
fn pure(e: &Expr) -> bool {
    match &e.kind {
        ExprKind::IntLit(_) | ExprKind::FloatLit(_) | ExprKind::BoolLit(_) | ExprKind::Ident(_) => true,
        ExprKind::Unary { operand, .. } => pure(operand),
        ExprKind::Binary { op, left, right } => !matches!(op, B::Div | B::Mod) && pure(left) && pure(right),
        _ => false,
    }
}

/// Text of an expression without its position in the file.
fn text(e: &Expr) -> String {
    match &e.kind {
        ExprKind::Ident(i) => i.name.clone(),
        ExprKind::Unary { op, operand } => format!("({op:?} {})", text(operand)),
        ExprKind::Binary { op, left, right } => format!("({} {op:?} {})", text(left), text(right)),
        ExprKind::IntLit(i) => i.to_string(),
        ExprKind::FloatLit(x) => format!("{x:?}"),
        // Never equal to another one.
        _ => format!("@{:p}", e),
    }
}

fn matches<'a>(t: &Term, e: &'a Expr, bound: &mut BTreeMap<Op, &'a Expr>, certain: &mut bool) -> bool {
    match (t.op, &e.kind) {
        (Op::Var(k, _), _) => {
            match kind(e) {
                None => *certain = false,
                Some(other) if other != k => return false,
                _ => {}
            }
            match bound.insert(t.op, e) {
                Some(before) => text(before) == text(e),
                None => true,
            }
        }
        (Op::Int(a), ExprKind::IntLit(b)) => a == *b,
        (Op::Float(a), ExprKind::FloatLit(b)) => a == b.to_bits(),
        (Op::Bool(a), ExprKind::BoolLit(b)) => a == *b,
        (Op::Un(a, _), ExprKind::Unary { op, operand }) => a == un(*op) && matches(&t.kids[0], operand, bound, certain),
        (Op::Bin(a, ..), ExprKind::Binary { op, left, right }) => {
            bin(*op) == Some(a) && matches(&t.kids[0], left, bound, certain) && matches(&t.kids[1], right, bound, certain)
        }
        _ => false,
    }
}

/// Places in a program where a rule could apply.
#[derive(Default, Debug, Clone, PartialEq, Eq)]
pub struct Uses {
    /// Operators seen.
    pub operators: usize,
    /// Per rule: places where it applies as MIR is today, and places where it would if every operand
    /// whose kind is not visible had the right one. The second is an upper bound.
    pub rules: Vec<(usize, usize)>,
    /// Places where at least one rule applies, counted the same two ways.
    pub places: (usize, usize),
}

pub fn count(program: &Program, rules: &[Rule], uses: &mut Uses) {
    struct Walk<'a> {
        rules: &'a [Rule],
        uses: &'a mut Uses,
    }
    impl AstVisitor for Walk<'_> {
        fn visit_expr(&mut self, e: &Expr) {
            if matches!(e.kind, ExprKind::Binary { .. } | ExprKind::Unary { .. }) {
                self.uses.operators += 1;
                let (mut now, mut possible) = (false, false);
                for (i, r) in self.rules.iter().enumerate() {
                    let (mut bound, mut certain) = (BTreeMap::new(), true);
                    if matches(&r.lhs, e, &mut bound, &mut certain) && r.pure.iter().all(|v| pure(bound[v])) {
                        self.uses.rules[i].0 += usize::from(certain);
                        self.uses.rules[i].1 += 1;
                        now |= certain;
                        possible = true;
                    }
                }
                self.uses.places.0 += usize::from(now);
                self.uses.places.1 += usize::from(possible);
            }
            walk_expr(self, e);
        }
    }
    uses.rules.resize(rules.len(), (0, 0));
    Walk { rules, uses }.visit_program(program);
}
