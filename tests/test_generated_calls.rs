//! Calls that the compiler makes itself, for `for x in array` and f-strings, never reach a function
//! or variable of the program (journal 0098).

/// The output and the last error; the same in `cjc-eval`, MIR and `--mir-opt`.
fn run(src: &str) -> Result<String, String> {
    let (program, diags) = cjc_parser::parse_source(src);
    assert!(!diags.has_errors(), "{src}: {:?}", diags.diagnostics);
    let mut it = cjc_eval::Interpreter::new(1);
    let eval = it.exec(&program).map(|_| it.output.join("; ")).map_err(|e| e.to_string());
    let mir = cjc_mir_exec::run_program_with_executor(&program, 1);
    let mir = mir.map(|(_, it)| it.output.join("; ")).map_err(|e| e.to_string());
    let opt = cjc_mir_exec::run_program_optimized_with_executor(&program, 1);
    let opt = opt.map(|(_, it)| it.output.join("; ")).map_err(|e| e.to_string());
    assert_eq!(eval, mir, "{src}");
    assert_eq!(eval, opt, "{src}: --mir-opt");
    eval
}

/// Every way for a program to have its own `NAME` while `BODY` runs.
const OWN: [&str; 6] = [
    "fn NAME(a: Any) -> Any { WRONG } fn f() -> Any { BODY } print(f());",
    "fn f(NAME: Any) -> Any { BODY } print(f(|a: Any| WRONG));",
    "fn f(NAME: Any) -> Any { BODY } print(f(3));",
    "fn f() -> Any { let NAME = |a: Any| WRONG; BODY } print(f());",
    "let NAME = |a: Any| WRONG; fn f() -> Any { BODY } print(f());",
    "fn NAME(a: Any) -> Any { WRONG } let f = |z: Any| { BODY }; print(f(0));",
];

#[test]
fn a_programs_own_len_does_not_change_loops() {
    for own in OWN {
        for wrong in ["1", "0", "9", "\"no\""] {
            for (body, want) in [
                ("let mut s = 0; for x in [1, 2, 3] { s = s * 10 + x; } s", "123"),
                ("let mut s = 0; for x in [] { s = s + 1; } s", "0"),
                ("let mut s = 0; for r in [[1, 2], [3]] { for x in r { s = s * 10 + x; } } s", "123"),
                ("let mut s = 0; for x in [1, 2, 3, 4] { if x == 2 { continue; } if x == 4 { break; } s = s * 10 + x; } s", "13"),
            ] {
                let src = own.replace("BODY", body).replace("NAME", "len").replace("WRONG", wrong);
                assert_eq!(run(&src).as_deref(), Ok(want), "{src}");
            }
        }
    }
}

#[test]
fn a_programs_own_to_string_does_not_change_f_strings() {
    for own in OWN {
        for wrong in ["\"mine\"", "7"] {
            for (body, want) in [
                (r#"f"v={4}""#, "v=4"),
                (r#"f"{1.5}{[1, 2]}{true}{(1, "a")}!""#, "1.5[1, 2]true(1, a)!"),
            ] {
                let src = own.replace("BODY", body).replace("NAME", "to_string").replace("WRONG", wrong);
                assert_eq!(run(&src).as_deref(), Ok(want), "{src}");
            }
        }
    }
}

#[test]
fn the_programs_own_functions_are_still_called_by_name() {
    assert_eq!(run("fn len(a: Any) -> i64 { 7 } for x in [1, 2] { print(len(x)); }").as_deref(), Ok("7; 7"));
    assert_eq!(run("fn to_string(a: Any) -> Any { \"mine\" } print(to_string(1), f\"{to_string(1)}\");").as_deref(), Ok("mine mine"));
}

#[test]
fn both_executors_refuse_the_same_values() {
    for (value, kind) in [("\"ab\"", "String"), ("\"\"", "String"), ("(1, 2)", "Tuple"), ("5", "Int"), ("2.5", "Float"), ("true", "Bool"), ("Some(1)", "Enum"), ("NA", "Na")] {
        let err = run(&format!("for x in {value} {{ print(x); }}")).unwrap_err();
        assert!(err.contains(&format!("for-in expression must be an Array or a Tensor with one dimension, got {kind}")), "{value}: {err}");
    }
}

#[test]
fn loops_over_vectors() {
    for (src, want) in [
        ("for x in Tensor.from_vec([1.0, -0.0, 4.5], [3]) { print(x); }", "1; -0; 4.5"),
        ("for x in Tensor.zeros([0]) { print(x); } print(0);", "0"),
        ("fn len(a: Any) -> i64 { 1 } let mut s = 0.0; for x in Tensor.from_vec([1.0, 2.0, 4.0], [3]) { s = s * 10.0 + x; } print(s);", "124"),
        ("fn f(t: Any) -> Any { let mut s = 0.0; for x in t { if x == 2.0 { continue; } if x > 3.0 { break; } s = s + x; } s } print(f(Tensor.from_vec([1.0, 2.0, 3.0, 4.0], [4])));", "4"),
        // the loop goes over the tensor as it was at the start
        ("let mut t = Tensor.from_vec([1.0, 2.0], [2]); for x in t { t = Tensor.zeros([5]); print(x); } print(t.len());", "1; 2; 5"),
        // a vector made from part of a matrix, and one from a calculation
        ("let m = Tensor.from_vec([1.0, 2.0, 3.0, 4.0], [2, 2]).transpose(); for x in m.reshape([4]) { print(x); }", "1; 3; 2; 4"),
        ("let t = Tensor.from_vec([1.0, 2.0], [2]); for x in t + t { print(x); }", "2; 4"),
    ] {
        assert_eq!(run(src).as_deref(), Ok(want), "{src}");
    }
}

#[test]
fn both_executors_refuse_other_tensors() {
    for (value, n) in [("Tensor.zeros([2, 2])", 2), ("Tensor.zeros([0, 3])", 2), ("Tensor.zeros([1, 1, 1])", 3), ("Tensor.zeros([])", 0)] {
        let err = run(&format!("for x in {value} {{ print(x); }}")).unwrap_err();
        assert!(err.contains(&format!("or a Tensor with one dimension, got a Tensor with {n} dimensions")), "{value}: {err}");
    }
}

#[test]
fn nogc_functions_may_still_loop() {
    let verify = |body: &str| {
        let src = format!("nogc fn f(a: Any) -> i64 {{ {body} }} print(f([1, 2]));");
        cjc_mir_exec::verify_nogc(&cjc_parser::parse_source(&src).0)
    };
    verify("for x in a { let y = x + 1; } 0").unwrap();
    // This is about `s`, not about the loop: a `while` gives the same.
    let returned = |body: &str| assert!(verify(body).unwrap_err().contains("ReturnedFromFn"), "{body}");
    returned("let mut s = 0; for x in a { s = s + x; } s");
    returned("let mut s = 0; while s < 3 { s = s + 1; } s");
}

/// A program cannot call the builtin itself.
#[test]
fn the_name_cannot_be_written() {
    assert!(cjc_parser::parse_source("print(for len([1]));").1.has_errors());
}

#[test]
fn the_optimizer_knows_the_same_about_them() {
    for (made, written) in [("for len", "len"), ("as String", "to_string")] {
        let effects = cjc_types::effect_registry::effects_of;
        assert!(effects(written).is_some());
        assert_eq!(effects(made), effects(written), "{made}");
    }
}
