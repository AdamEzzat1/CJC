//! Compares every kind that `cjc_mir::kinds` infers with the real value, while a program runs.
//!
//! A test tool: only built with the feature `kind-check`, which the tests and the fuzzer turn on.
//! `cjcl` does not contain it. Register code is off, so that every expression is seen.

use std::collections::BTreeMap;
use std::rc::Rc;

use cjc_mir::kinds::{self, Kind};
use cjc_mir::{MirExpr, MirFunction, MirProgram};
use cjc_runtime::Value;

use crate::{MirExecResult, MirExecutor};

/// The three answers: from the function alone, for every call, and for calls that match the
/// annotations.
pub const LEVELS: [&str; 3] = ["function", "unchecked", "checked"];

#[derive(Debug, Clone, Default)]
pub struct KindReport {
    /// Values that were compared with a known kind, by level.
    pub checks: [u64; 3],
    pub wrong: [u64; 3],
    /// The first wrong ones.
    pub examples: Vec<String>,
    pub calls: u64,
    /// Calls with an argument that is not what its annotation says.
    pub calls_off_annotation: u64,
}

impl KindReport {
    pub fn add(&mut self, other: KindReport) {
        for i in 0..3 {
            self.checks[i] += other.checks[i];
            self.wrong[i] += other.wrong[i];
        }
        self.examples.extend(other.examples);
        self.calls += other.calls;
        self.calls_off_annotation += other.calls_off_annotation;
    }
}

/// Run `program` after `passes` (every function gets the same), and compare all kinds.
pub fn run(program: &cjc_ast::Program, seed: u64, passes: &[&str]) -> (MirExecResult, KindReport) {
    let hir = cjc_hir::AstLowering::new().lower_program(program);
    let mut mir = cjc_mir::HirToMir::new().lower_program(&hir);
    let passes: Vec<String> = passes.iter().map(|p| p.to_string()).collect();
    let mut plan = cjc_mir::optimize::PassPlan::empty();
    for f in &mir.functions {
        plan.per_function.insert(f.name.clone(), passes.clone());
    }
    mir = cjc_mir::optimize::optimize_program_with_plan(&mir, &plan);
    cjc_mir::escape::annotate_program(&mut mir);

    let mut executor = MirExecutor::new(seed);
    executor.scan_ast_imports(program);
    executor.set_register_code(false);
    executor.kind_check = Some(Box::default());
    let result = executor.exec(&mir);
    let report = executor.kind_check.take().map(|c| c.report).unwrap_or_default();
    (result, report)
}

#[derive(Default)]
pub(crate) struct KindCheck {
    /// By address. The executor keeps each function in an `Rc`, so an expression never moves.
    expected: BTreeMap<usize, [Kind; 3]>,
    params: BTreeMap<String, Vec<Kind>>,
    /// For each active call: did the arguments match the annotations?
    calls: Vec<bool>,
    pub(crate) report: KindReport,
}

fn address(e: &MirExpr) -> usize {
    e as *const MirExpr as usize
}

fn kind_of(v: &Value) -> Kind {
    match v {
        Value::Int(_) => Kind::Int,
        Value::Float(_) => Kind::Float,
        Value::Bool(_) => Kind::Bool,
        Value::String(_) => Kind::Str,
        Value::Tensor(_) => Kind::Tensor,
        Value::Array(_) => Kind::Array,
        _ => Kind::Unknown,
    }
}

impl KindCheck {
    pub(crate) fn new(program: &MirProgram, functions: &BTreeMap<String, Rc<MirFunction>>) -> Self {
        let whole = kinds::of_program(program);
        let mut expected = BTreeMap::new();
        for (name, f) in functions {
            let alone = kinds::of_function(f);
            kinds::for_each_expr(f, &mut |e| {
                let levels =
                    [kinds::of_expr(e, &alone), whole.of_expr(name, false, e), whole.of_expr(name, true, e)];
                expected.insert(address(e), levels);
            });
        }
        let params = whole.functions.into_iter().map(|(name, f)| (name, f.params)).collect();
        KindCheck { expected, params, calls: Vec::new(), report: KindReport::default() }
    }

    pub(crate) fn enter<'a>(&mut self, function: &str, args: impl Iterator<Item = &'a Value>) {
        let matches = self.params.get(function).is_some_and(|params| {
            params.iter().zip(args).all(|(p, a)| *p == Kind::Unknown || *p == kind_of(a))
        });
        self.calls.push(matches);
        self.report.calls += 1;
        self.report.calls_off_annotation += u64::from(!matches);
    }

    pub(crate) fn leave(&mut self) {
        self.calls.pop();
    }

    pub(crate) fn see(&mut self, e: &MirExpr, v: &Value) {
        let Some(expected) = self.expected.get(&address(e)) else { return };
        let levels = if *self.calls.last().unwrap_or(&true) { 3 } else { 2 };
        for (i, &kind) in expected.iter().enumerate().take(levels).filter(|(_, k)| **k != Kind::Unknown) {
            self.report.checks[i] += 1;
            if kind != kind_of(v) {
                self.report.wrong[i] += 1;
                if self.report.examples.len() < 5 {
                    let text: String = format!("{:?}", e.kind).chars().take(160).collect();
                    let real = v.type_name();
                    self.report.examples.push(format!("{}: {kind:?}, but {real}: {text}", LEVELS[i]));
                }
            }
        }
    }
}
