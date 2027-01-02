//! `==` on arrays, tuples, structs and enums, `assert_eq`, and the builtin `sum` (journal 0093).

use cjc_runtime::value::Value;
use std::rc::Rc;

/// The output, or the error; the same in `cjc-eval`, MIR and MIR with `--mir-opt`.
fn run(src: &str) -> Result<String, String> {
    let (program, diags) = cjc_parser::parse_source(src);
    assert!(!diags.has_errors(), "{src}: {:?}", diags.diagnostics);
    let mut it = cjc_eval::Interpreter::new(1);
    let eval = it.exec(&program).map(|_| it.output.join("\n")).map_err(|e| e.to_string());
    let mir = cjc_mir_exec::run_program_with_executor(&program, 1);
    let mir = mir.map(|(_, it)| it.output.join("\n")).map_err(|e| e.to_string());
    let opt = cjc_mir_exec::run_program_optimized_with_executor(&program, 1);
    let opt = opt.map(|(_, it)| it.output.join("\n")).map_err(|e| e.to_string());
    assert_eq!(eval, mir, "{src}");
    assert_eq!(eval, opt, "{src}: --mir-opt");
    eval
}

const TYPES: &str = "struct P { x: Any } struct Q { x: Any } enum E { A, B(i64), C(i64) } let n = 0.0 / 0.0; let t = Tensor.zeros([2]); fn f(i: i64) -> i64 { i }";

const EQUAL: &[(&str, &str)] = &[
    ("[1, 2]", "[1, 2]"),
    ("[]", "[]"),
    ("[1, 2.0]", "[1.0, 2]"),
    ("[0.0]", "[-0.0]"),
    ("[[1], [2, 3]]", "[[1], [2, 3]]"),
    ("[\"a\", true]", "[\"a\", true]"),
    ("(1, \"a\")", "(1, \"a\")"),
    ("Some(1)", "Some(1)"),
    ("None", "None"),
    ("Some([1])", "Some([1])"),
    ("Ok(1)", "Ok(1.0)"),
    ("B(3)", "B(3)"),
    ("A", "A"),
    ("P { x: 1 }", "P { x: 1.0 }"),
    ("P { x: Some(1) }", "P { x: Some(1) }"),
    ("P { x: P { x: [1] } }", "P { x: P { x: [1] } }"),
];

const DIFFERENT: &[(&str, &str)] = &[
    ("[1, 2]", "[1, 3]"),
    ("[1, 2]", "[1]"),
    ("[1]", "[1, 2]"),
    ("[]", "[[]]"),
    ("[1]", "[\"1\"]"),
    ("[1]", "[true]"),
    ("[1]", "[[1]]"),
    ("[[1]]", "[(1, 2)]"),
    ("(1, 2)", "(1, 2, 3)"),
    ("Some(1)", "Some(2)"),
    ("Some(1)", "None"),
    ("Some(1)", "Ok(1)"),
    ("B(3)", "C(3)"),
    ("P { x: 1 }", "Q { x: 1 }"),
    ("P { x: 1 }", "P { x: 2 }"),
    ("P { x: Some(1) }", "P { x: Some(2) }"),
    // NaN and NA are equal to nothing.
    ("[n]", "[n]"),
    ("P { x: n }", "P { x: n }"),
    ("[NA]", "[NA]"),
    ("[NA]", "[1]"),
    // The first difference decides; the tensors are not looked at.
    ("[1, t]", "[2, t]"),
    ("[t]", "[1]"),
];

#[test]
fn equality_looks_at_all_parts() {
    for (pairs, equal) in [(EQUAL, true), (DIFFERENT, false)] {
        for (a, b) in pairs {
            for (a, b) in [(a, b), (b, a)] {
                let src = format!("{TYPES} let a: Any = {a}; let b: Any = {b}; print(a == b, a != b);");
                assert_eq!(run(&src), Ok(format!("{equal} {}", !equal)), "{a} == {b}");
                // the same in a function, where variables live in slots
                let src = format!("{TYPES} fn g(a: Any, b: Any) -> Any {{ if a == b {{ 1 }} else {{ 2 }} }} print(g({a}, {b}));");
                assert_eq!(run(&src), Ok(if equal { "1" } else { "2" }.into()), "{a} == {b}");
                let r = run(&format!("{TYPES} assert_eq({a}, {b}); print(1);"));
                assert_eq!(r.is_ok(), equal, "assert_eq({a}, {b}): {r:?}");
                assert!(equal || r.unwrap_err().contains("assertion failed"), "{a}, {b}");
            }
        }
    }
}

#[test]
fn what_cannot_be_compared_is_an_error() {
    for (a, b, kind) in [("[t]", "[t]", "Tensor"), ("P { x: t }", "P { x: t }", "Tensor"), ("Some(f)", "Some(f)", "Fn"), ("[1, t]", "[1, t]", "Tensor")] {
        for op in ["==", "!="] {
            let err = run(&format!("{TYPES} print({a} {op} {b});")).unwrap_err();
            assert!(err.contains(&format!("`{op}`: cannot compare two values of type {kind}")), "{a}: {err}");
        }
        let err = run(&format!("{TYPES} assert_eq({a}, {b});")).unwrap_err();
        assert!(err.contains("assert_eq: cannot compare"), "{err}");
    }
    // These errors are as before.
    for (a, b) in [("t", "t"), ("1", "\"a\""), ("[1]", "1"), ("[1]", "(1, 2)"), ("1", "true"), ("f", "f")] {
        let err = run(&format!("{TYPES} print({a} == {b});")).unwrap_err();
        assert!(err.contains("cannot apply `==` to"), "{a} == {b}: {err}");
    }
    for (a, b) in [("[1]", "[2]"), ("Some(1)", "Some(2)"), ("P { x: 1 }", "P { x: 2 }")] {
        for op in ["<", "+"] {
            let err = run(&format!("{TYPES} print({a} {op} {b});")).unwrap_err();
            assert!(err.contains(&format!("cannot apply `{op}` to")), "{a} {op} {b}: {err}");
        }
    }
}

/// Inside an array, plain values compare as they do alone. Where they cannot alone, they differ.
#[test]
fn parts_follow_the_rule_for_plain_values() {
    let plain = ["0", "1", "1.0", "-0.0", "n", "NA", "\"1\"", "\"\"", "true", "false", "9007199254740993", "9007199254740992.0"];
    for a in plain {
        for b in plain {
            let alone = run(&format!("{TYPES} print({a} == {b});")).unwrap_or("false".into());
            assert_eq!(run(&format!("{TYPES} print([{a}] == [{b}]);")), Ok(alone), "{a}, {b}");
        }
    }
}

#[test]
fn sum_adds_arrays_and_tensors() {
    for (arg, want) in [
        ("[1, 2, 3]", "6"),
        ("[]", "0"),
        ("[NA]", "0"),
        ("[1, NA, 2]", "3"),
        ("[1.5, NA, 2]", "3.5"),
        ("[1, 0.5]", "1.5"),
        ("[9223372036854775807, 1, -1]", "9223372036854775807"),
        ("[1.0e16, 1.0, -1.0e16]", "1"),
        ("[1.0, 1.0e16, -1.0e16]", "1"),
        ("Tensor.from_vec([1.0e16, 1.0, -1.0e16], [3])", "1"),
        ("Tensor.zeros([2, 2])", "0"),
        ("[1.0 / 0.0, 1.0]", "inf"),
    ] {
        assert_eq!(run(&format!("print(sum({arg}));")).as_deref(), Ok(want), "{arg}");
        assert_eq!(run(&format!("fn g(a: Any) -> Any {{ sum(a) }} print({arg} |> g());")).as_deref(), Ok(want), "{arg}");
    }
    assert_eq!(run("print([1, 2] |> sum());").as_deref(), Ok("3"));
    for (call, text) in [
        ("sum(1)", "sum: expected Array or Tensor, got Int"),
        ("sum([1, \"a\"])", "sum: expected numeric values in array, got String"),
        ("sum([true])", "got Bool"),
        ("sum()", "sum requires 1 argument"),
        ("sum([1], [2])", "sum requires 1 argument"),
    ] {
        let err = run(&format!("print({call});")).unwrap_err();
        assert!(err.contains(text), "{call}: {err}");
    }
}

#[test]
fn a_program_can_define_its_own_sum() {
    assert_eq!(run("fn sum(a: Any) -> i64 { 7 } print(sum([1]));").as_deref(), Ok("7"));
    assert_eq!(run("let sum = 3; print(sum, sum([4]));").as_deref(), Ok("3 4"));
    // A variable that holds a function wins too, so programs from before `sum` do not change.
    for src in [
        "let sum = |a: Any| 7; print(sum([1]));",
        "fn g(sum: Any) -> Any { sum([1]) } print(g(|a: Any| 7));",
        "fn g() -> Any { let sum = |a: Any| 7; sum([1]) } print(g());",
        "fn h(a: Any) -> i64 { 7 } let sum = h; print(sum([1]));",
    ] {
        assert_eq!(run(src).as_deref(), Ok("7"), "{src}");
    }
    // `sum` as a method of a tensor is untouched.
    assert_eq!(run("print(Tensor.from_vec([1.0, 2.0], [2]).sum());").as_deref(), Ok("3"));
}

/// The kind of the result: an Int only if all parts are Ints.
#[test]
fn sum_keeps_ints() {
    let sum = |v: Vec<Value>| cjc_runtime::builtins::dispatch_builtin("sum", &[Value::Array(Rc::new(v))]);
    assert!(matches!(sum(vec![Value::Int(2), Value::Na]), Ok(Some(Value::Int(2)))));
    assert!(matches!(sum(vec![]), Ok(Some(Value::Int(0)))));
    assert!(matches!(sum(vec![Value::Int(2), Value::Float(1.0)]), Ok(Some(Value::Float(x))) if x == 3.0));
    // The bits of `Tensor.sum`, in every order.
    let mut xs: Vec<f64> = (0..200).map(|i| ((i * 7919 % 200) as f64 - 99.5) * 10f64.powi(i % 40 - 20)).collect();
    let want = cjc_runtime::tensor::Tensor::from_vec(xs.clone(), &[200]).unwrap().sum().to_bits();
    for _ in 0..20 {
        xs.rotate_left(37);
        xs.swap(3, 150);
        let got = sum(xs.iter().map(|x| Value::Float(*x)).collect());
        assert!(matches!(got, Ok(Some(Value::Float(x))) if x.to_bits() == want));
    }
}
