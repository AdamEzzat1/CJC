//! Run one program and decide whether it shows a bug: every executor (tier A),
//! every schedule (tier B), every rewrite (tier C, `meta.rs`).

use std::panic::{catch_unwind, AssertUnwindSafe};

use cjc_detcheck::{with_schedule, Property, Schedule};
use cjc_eval::EvalError;
use cjc_mir_exec::MirExecError;
use cjc_runtime::{RuntimeError, Value};

use crate::ast::Program;
use crate::meta;

/// A result in a form that can be compared exactly.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Canon {
    Int(i64),
    /// IEEE-754 bits, with every NaN mapped to one value: NaN payloads are an
    /// open decision (D5, `docs/program/PHASE1-STEP4-DESIGN.md`).
    Float(u64),
    Bool(bool),
    Str(String),
    Array(Vec<Canon>),
    Tensor(Vec<usize>, Vec<u64>),
    /// A kind the generator does not produce.
    Other(String),
}

fn bits(v: f64) -> u64 {
    if v.is_nan() {
        f64::NAN.to_bits()
    } else {
        v.to_bits()
    }
}

impl Canon {
    pub fn of(v: &Value) -> Canon {
        match v {
            Value::Int(i) => Canon::Int(*i),
            Value::Float(f) => Canon::Float(bits(*f)),
            Value::Bool(b) => Canon::Bool(*b),
            Value::String(s) => Canon::Str(s.to_string()),
            Value::Array(a) => Canon::Array(a.iter().map(Canon::of).collect()),
            Value::Tensor(t) => {
                Canon::Tensor(t.shape().to_vec(), t.to_vec().into_iter().map(bits).collect())
            }
            other => Canon::Other(format!("{}: {other}", other.type_name())),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ErrorKind {
    Index,
    Shape,
    DivisionByZero,
    /// No such operation, method or function for these types.
    Unsupported,
    Other,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Outcome {
    Value(Canon),
    Error(ErrorKind, String),
    Panic(String),
}

/// Both executors report most errors as text, so the kind comes from the text.
fn kind_of(msg: &str) -> ErrorKind {
    let m = msg.to_lowercase();
    let has = |words: &[&str]| words.iter().any(|w| m.contains(w));
    if has(&["by zero"]) {
        ErrorKind::DivisionByZero
    } else if has(&["out of bounds"]) {
        ErrorKind::Index
    } else if has(&["shape", "dimension", "broadcast"]) {
        ErrorKind::Shape
    } else if has(&["cannot apply", "no method", "undefined", "unknown function", "requires"]) {
        ErrorKind::Unsupported
    } else {
        ErrorKind::Other
    }
}

fn runtime_kind(e: &RuntimeError) -> ErrorKind {
    match e {
        RuntimeError::IndexOutOfBounds { .. } => ErrorKind::Index,
        RuntimeError::ShapeMismatch { .. } | RuntimeError::DimensionMismatch { .. } => {
            ErrorKind::Shape
        }
        RuntimeError::InvalidOperation(m) => kind_of(m),
    }
}

/// The rule for tiers A, B and C: do two runs of a program agree? `false` is reported as a bug.
///
/// Settled (the unit tests below check it):
/// - values agree only bit for bit; [`Canon`] has already made every NaN the same
/// - errors agree by kind, whatever their wording (Q3, `docs/program/PHASE2-DESIGN.md`)
/// - a value, an error and a panic never agree with each other, and a panic not even with a panic
///
/// - two errors of [`ErrorKind::Other`], which holds every error that fits no other kind,
///   agree only with the same text: the kind says nothing about why they failed (owner
///   decision 2026-12-20; 20,000 programs gave no false alarm, journal 0045)
pub fn same_outcome(a: &Outcome, b: &Outcome) -> bool {
    match (a, b) {
        (Outcome::Value(x), Outcome::Value(y)) => x == y,
        (Outcome::Error(ErrorKind::Other, m), Outcome::Error(ErrorKind::Other, n)) => m == n,
        (Outcome::Error(x, _), Outcome::Error(y, _)) => x == y,
        // A panic is always a bug, even against a panic.
        _ => false,
    }
}

/// `--mir-opt` runs the passes that CANA picks for each function; `--mir-mono`
/// runs the whole default sequence. A pass that CANA skips is tested only by
/// the second. `mir-egraph` runs only the Phase 4 e-graph pass (ADR-0062): with
/// no constant folding before it, its rules fire on literal trees.
pub const EXECUTORS: [&str; 5] = ["eval", "mir", "mir-opt", "mir-mono", "mir-egraph"];

fn guarded(f: impl FnOnce() -> Outcome) -> Outcome {
    catch_unwind(AssertUnwindSafe(f)).unwrap_or_else(|p| {
        let msg = p
            .downcast_ref::<String>()
            .cloned()
            .or_else(|| p.downcast_ref::<&str>().map(|s| s.to_string()))
            .unwrap_or_default();
        Outcome::Panic(msg)
    })
}

fn eval_outcome(r: Result<Value, EvalError>) -> Outcome {
    match r {
        Ok(v) => Outcome::Value(Canon::of(&v)),
        Err(EvalError::RuntimeError(e)) => Outcome::Error(runtime_kind(&e), e.to_string()),
        Err(e) => Outcome::Error(kind_of(&e.to_string()), e.to_string()),
    }
}

fn mir_outcome(r: Result<Value, MirExecError>) -> Outcome {
    match r {
        Ok(v) => Outcome::Value(Canon::of(&v)),
        Err(MirExecError::RuntimeError(e)) => Outcome::Error(runtime_kind(&e), e.to_string()),
        Err(e) => Outcome::Error(kind_of(&e.to_string()), e.to_string()),
    }
}

/// Outcomes in [`EXECUTORS`] order, or the parse errors.
pub fn run_all(src: &str) -> Result<[Outcome; 5], String> {
    let (program, diags) = cjc_parser::parse_source(src);
    if diags.has_errors() {
        return Err(diags.render_all_short(src, "program"));
    }
    // The seed only feeds `Tensor.randn`; it must be the same everywhere.
    Ok([
        guarded(|| eval_outcome(cjc_eval::Interpreter::new(42).exec(&program))),
        guarded(|| mir_outcome(cjc_mir_exec::run_program(&program, 42))),
        guarded(|| mir_outcome(cjc_mir_exec::run_program_optimized(&program, 42))),
        guarded(|| mir_outcome(cjc_mir_exec::run_program_monomorphized(&program, 42))),
        guarded(|| {
            mir_outcome(cjc_mir_exec::run_program_with_passes_with_executor(&program, 42, &["egraph"]).map(|(v, _)| v))
        }),
    ])
}

/// First line only, with every run of digits replaced by `#`.
fn without_numbers(s: &str) -> String {
    let mut out = String::new();
    for c in s.lines().next().unwrap_or("").chars() {
        if !c.is_ascii_digit() {
            out.push(c);
        } else if !out.ends_with('#') {
            out.push('#');
        }
    }
    out
}

/// What an outcome adds to a signature. No values and no numbers, so one bug
/// keeps one signature while its program shrinks.
fn label(o: &Outcome) -> String {
    match o {
        Outcome::Value(_) => "value".into(),
        Outcome::Error(k, m) => format!("{k:?}({})", without_numbers(m)),
        Outcome::Panic(m) => format!("PANIC({})", without_numbers(m)),
    }
}

/// `None` when every executor agrees. Otherwise a signature; failures with
/// equal signatures are treated as one bug.
pub fn disagreement(outcomes: &[Outcome; 5]) -> Option<String> {
    if outcomes.iter().all(|a| outcomes.iter().all(|b| same_outcome(a, b))) {
        return None;
    }
    let labels: Vec<String> =
        EXECUTORS.iter().zip(outcomes).map(|(n, o)| format!("{n}={}", label(o))).collect();
    // When all return values the labels match, so say which differ from eval.
    let apart: Vec<&str> = EXECUTORS
        .iter()
        .zip(outcomes)
        .filter(|(_, o)| !same_outcome(&outcomes[0], o))
        .map(|(n, _)| *n)
        .collect();
    Some(format!("{} | differ from eval: {}", labels.join(" | "), apart.join(", ")))
}

/// `src` in plain MIR only.
pub fn run_mir(src: &str) -> Result<Outcome, String> {
    let (program, diags) = cjc_parser::parse_source(src);
    if diags.has_errors() {
        return Err(diags.render_all_short(src, "program"));
    }
    Ok(guarded(|| mir_outcome(cjc_mir_exec::run_program(&program, 42))))
}

/// What checking one program did.
#[derive(Debug, Default)]
pub struct Report {
    /// The program ran to a value in `cjc-eval`.
    pub ran: bool,
    /// Schedules tried (tier B).
    pub schedules: usize,
    /// Rewritten programs tried (tier C).
    pub rewrites: usize,
    /// Signature of the first failure. Equal signatures are one bug.
    pub found: Option<String>,
    /// What the program did in `cjc-eval`.
    pub outcome: Option<Outcome>,
}

/// Tier A, then B for programs with large tensors or C for all others. B and
/// C compare plain MIR with itself, which is enough: tier A has just shown
/// that the other executors agree with it.
pub fn check(p: &Program, avoid_gaps: bool) -> Result<Report, String> {
    let src = p.source();
    let outcomes = run_all(&src)?;
    let mut r = Report {
        ran: matches!(outcomes[0], Outcome::Value(_)),
        outcome: Some(outcomes[0].clone()),
        ..Report::default()
    };
    r.found = disagreement(&outcomes);
    if r.found.is_some() || !r.ran {
        return Ok(r);
    }
    if p.is_large() {
        for s in schedules(p.schedule_seed) {
            r.schedules += 1;
            if !same_outcome(&outcomes[1], &with_schedule(&s, || run_mir(&src))?) {
                let kind = match s {
                    Schedule::Policy { .. } => "thread policy",
                    Schedule::Forced(_) => "forced order",
                };
                r.found = Some(format!("schedule ({kind}) changes the result"));
                break;
            }
        }
    } else {
        r.found = meta::check(p, &outcomes[1], avoid_gaps, &mut r.rewrites)?;
    }
    Ok(r)
}

/// One thread, then thread counts, throttle patterns and forced orders.
fn schedules(seed: u64) -> Vec<Schedule> {
    let some = |p: Property| p.schedules(seed).into_iter().take(2);
    let mut out = vec![Schedule::reference()];
    out.extend(some(Property::ThreadCount));
    out.extend(some(Property::Throttle));
    out.extend(some(Property::WorkerAssignment));
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn float(v: f64) -> Outcome {
        Outcome::Value(Canon::of(&Value::Float(v)))
    }

    fn error(k: ErrorKind, m: &str) -> Outcome {
        Outcome::Error(k, m.into())
    }

    #[test]
    fn values_agree_only_bit_for_bit() {
        assert!(same_outcome(&float(0.1), &float(0.1)));
        assert!(!same_outcome(&float(0.1), &float(0.1 + f64::EPSILON)));
        assert!(!same_outcome(&float(0.0), &float(-0.0)));
        assert!(!same_outcome(&float(1.0), &Outcome::Value(Canon::Int(1))));
    }

    #[test]
    fn any_nan_agrees_with_any_nan() {
        let odd = f64::from_bits(f64::NAN.to_bits() | (1 << 63) | 5);
        assert!(odd.is_nan());
        assert!(same_outcome(&float(f64::NAN), &float(odd)));
        assert!(!same_outcome(&float(f64::NAN), &float(f64::INFINITY)));
    }

    #[test]
    fn errors_agree_by_kind_not_wording() {
        let a = error(ErrorKind::Shape, "shape mismatch");
        assert!(same_outcome(&a, &error(ErrorKind::Shape, "cannot broadcast")));
        assert!(!same_outcome(&a, &error(ErrorKind::Index, "shape mismatch")));
    }

    #[test]
    fn other_errors_agree_only_with_the_same_text() {
        let a = error(ErrorKind::Other, "t_ppf: p must be in (0,1), got 2");
        assert!(same_outcome(&a, &a.clone()));
        assert!(!same_outcome(&a, &error(ErrorKind::Other, "kurtosis: need at least 4 values")));
        assert!(!same_outcome(&a, &error(ErrorKind::Shape, "t_ppf: p must be in (0,1), got 2")));
    }

    #[test]
    fn success_failure_and_panic_never_mix() {
        let e = error(ErrorKind::Other, "x");
        let p = Outcome::Panic("x".into());
        assert!(!same_outcome(&float(1.0), &e));
        assert!(!same_outcome(&e, &p));
        assert!(!same_outcome(&p, &p), "a panic is always a bug");
    }
}
