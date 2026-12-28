//! A local variable with the name of a builtin: called if it holds a function, otherwise the
//! builtin is called (journal 0096).

/// The output, or the error; the same in `cjc-eval`, MIR and `--mir-opt`.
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

fn all_give(programs: &[&str], want: &str) {
    for name in ["mean", "sum", "abs", "len"] {
        for src in programs {
            let src = src.replace("NAME", name);
            assert_eq!(run(&src).as_deref(), Ok(want), "{src}");
        }
    }
}

#[test]
fn a_local_function_wins() {
    all_give(
        &[
            "fn f(NAME: Any) -> Any { NAME([1.0]) } print(f(|a: Any| 7));",
            "fn seven(a: Any) -> Any { 7 } fn f(NAME: Any) -> Any { NAME([1.0]) } print(f(seven));",
            "fn f(k: i64) -> Any { let NAME = |a: Any| k; NAME([1.0]) } print(f(7));",
            "fn f(k: i64) -> Any { if k > 0 { let NAME = |a: Any| k; NAME([1.0]) } else { 0 } } print(f(7));",
            "fn f(k: i64) -> Any { let mut r = 0; for i in 0..2 { let NAME = |a: Any| k; r = NAME([1.0]); } r } print(f(7));",
            "fn f(NAME: Any) -> Any { let g = |a: Any| NAME(a); g([1.0]) } print(f(|a: Any| 7));",
            "fn f(NAME: Any) -> Any { [1.0] |> NAME() } print(f(|a: Any| 7));",
            "fn f(k: i64) -> Any { match Some(|a: Any| 7) { Some(NAME) => NAME([1.0]), None => 0 } } print(f(1));",
            "let g = |NAME: Any| NAME([1.0]); print(g(|a: Any| 7));",
            // The inner variable counts.
            "fn f(NAME: Any) -> Any { let NAME = |a: Any| 7; NAME([1.0]) } print(f(3));",
            "fn f(NAME: Any) -> Any { if true { let NAME = |a: Any| 7; NAME([1.0]) } else { 0 } } print(f(|a: Any| 1));",
            "fn f(NAME: Any) -> Any { if true { let NAME = |a: Any| 1; NAME([1.0]); } NAME([1.0]) } print(f(|a: Any| 7));",
        ],
        "7",
    );
}

#[test]
fn otherwise_the_builtin_is_called() {
    for (call, want) in [("mean([1.0, 2.0])", "1.5"), ("sum([1, 2])", "3"), ("abs(-3)", "3"), ("len([1, 2])", "2")] {
        let name = call.split('(').next().unwrap();
        for src in [
            "fn f(NAME: Any) -> Any { CALL } print(f(9));",
            "fn f(k: i64) -> Any { let NAME = CALL; let r = CALL; r } print(f(9));",
            "fn f(NAME: Any) -> Any { let g = |k: i64| CALL; g(1) } print(f(9));",
            // The local variables of a caller do not count.
            "fn g() -> Any { let r = CALL; r } fn f(k: i64) -> Any { let q = NAMELESS(k); let r = g(); r } fn NAMELESS(k: i64) -> i64 { k } print(f(9));",
        ] {
            let src = src.replace("CALL", call).replace("NAMELESS", "id_of").replace("NAME", name);
            assert_eq!(run(&src).as_deref(), Ok(want), "{src}");
        }
    }
    // A loop over an array uses `len` inside.
    let src = "fn f(len: Any) -> Any { let mut s = 0; for x in [1, 2, 3] { s += x; } s } print(f(1));";
    assert_eq!(run(src).as_deref(), Ok("6"));
    // For a builtin of the executors' own lists, also if the caller's variable holds a function.
    let src = "fn g() -> Any { let r = mean([1.0, 2.0]); r } fn f(mean: Any) -> Any { let r = g(); r } print(f(|a: Any| 7));";
    assert_eq!(run(src).as_deref(), Ok("1.5"));
}

#[test]
fn what_was_and_stays() {
    // At the top level the builtin wins over a variable.
    assert_eq!(run("let mean = |a: Any| 7; print(mean([1.0, 2.0]));").as_deref(), Ok("1.5"));
    assert_eq!(run("let mean = |a: Any| 7; fn f() -> Any { mean([1.0, 2.0]) } print(f());").as_deref(), Ok("1.5"));
    // A function of the program wins over a local variable.
    let src = "fn mean(a: Any) -> Any { 1 } fn f(mean: Any) -> Any { mean([1.0]) } print(f(|a: Any| 7));";
    assert_eq!(run(src).as_deref(), Ok("1"));
    // A name that is no builtin
    let src = "fn f(foo: Any) -> Any { foo([1.0]) } print(f(3));";
    let (program, _) = cjc_parser::parse_source(src);
    assert!(cjc_eval::Interpreter::new(1).exec(&program).is_err());
    let err = cjc_mir_exec::run_program_with_executor(&program, 1).err().unwrap().to_string();
    assert!(err.contains("cannot call value of type Int"), "{err}");
}
