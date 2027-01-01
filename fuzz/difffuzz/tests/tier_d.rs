//! The CJC side of tier D. The teachers themselves run from `oracles/fuzz.py`,
//! since tests may not depend on Python, Julia or R.

use std::collections::BTreeSet;

use cjc_difffuzz::ast::{Expr, Op, Stmt};
use cjc_difffuzz::{gen, run, teach, tidy};

fn is_atom(e: &Expr) -> bool {
    matches!(e.op, Op::Var(_) | Op::Int(_) | Op::Float(_) | Op::Bool(_) | Op::Str(_))
}

#[test]
fn every_operation_gets_its_own_let() {
    for seed in 0..200 {
        let p = teach::flatten(&gen::generate(seed, &gen::TEACHER, true));
        assert!(p.helpers.is_empty());
        for s in &p.body {
            let Stmt::Let(_, e) = s else { panic!("seed {seed}: {s:?}") };
            assert!(e.args.iter().all(is_atom), "seed {seed}: {e}");
        }
        assert_eq!(p.outputs.len(), p.body.len());
    }
}

/// An operation that stops reaching the teachers would look clean forever.
#[test]
fn the_teachers_see_every_operation() {
    let mut seen = BTreeSet::new();
    for seed in 0..600 {
        let p = gen::generate(seed, &gen::TEACHER, true);
        let cases = match teach::cases(&p) {
            // It stops before it has a result.
            Err(e) if e.contains("integer overflow") => continue,
            cases => cases.unwrap_or_else(|e| panic!("seed {seed}: {e}\n{}", p.source())),
        };
        for c in cases {
            let op = c.split("\"op\":\"").nth(1).expect("an op").split('"').next().unwrap();
            seen.insert(op.to_string());
        }
    }
    for op in [
        "+", "-", "*", "/", "%", "**", "<", "==", "neg", "abs", "floor", "sqrt", "exp", "tanh", "float", "relu",
        "gelu", "softmax", "sum", "mean", "max", "min", "var", "std", "sum_axis", "mean_axis", "max_axis",
        "min_axis", "matmul", "transpose", "reshape", "get", "set", "slice", "str_len",
    ] {
        assert!(seen.contains(op), "no case for {op}");
    }
}

#[test]
fn a_case_holds_the_exact_inputs_and_result() {
    use cjc_difffuzz::ast::{Program, Ty};
    let x = Expr::new(Op::Float(5.0), vec![], Ty::Float);
    let y = Expr::new(Op::Float(3.0), vec![], Ty::Float);
    let e = Expr::new(Op::Bin("/"), vec![x, y], Ty::Float);
    let p = Program { helpers: vec![], body: vec![], outputs: vec![e], top_level: false, schedule_seed: 0 };
    let f = |v: f64| format!("{{\"dtype\":\"f64\",\"shape\":[],\"bits\":[\"{:016x}\"]}}", v.to_bits());
    let want = format!(
        "\"kernel\":\"/\",\"expr\":\"(a / b)\",\"op\":\"/\",\"params\":{{}},\"inputs\":{{\"a\":{},\"b\":{}}},\"cjc\":{}",
        f(5.0),
        f(3.0),
        f(5.0 / 3.0)
    );
    assert_eq!(teach::cases(&p).unwrap(), [want]);
}

/// Tier A for data frames.
#[test]
fn data_frame_chains_agree_in_every_executor() {
    let mut verbs = BTreeSet::new();
    for seed in 0..600 {
        let chain = tidy::generate(seed);
        let outcomes = run::run_all(&chain.source).expect("chains parse");
        assert_eq!(run::disagreement(&outcomes), None, "seed {seed}:\n{}", chain.source);
        chain.case(&outcomes[0]).unwrap_or_else(|e| panic!("seed {seed}: {e}\n{}", chain.source));
        verbs.extend(chain.kernel.split(" | ").map(str::to_string));
    }
    assert_eq!(verbs.len(), 11, "{verbs:?}");
}
