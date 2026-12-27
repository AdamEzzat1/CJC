//! `col` is a normal name; `col("price")` stays a column of the data DSL (journal 0092).

fn both(src: &str) -> Result<String, String> {
    let (program, diags) = cjc_parser::parse_source(src);
    assert!(!diags.has_errors(), "{src}: {:?}", diags.diagnostics);
    let mut it = cjc_eval::Interpreter::new(1);
    let eval = it.exec(&program).map(|_| it.output.join("\n")).map_err(|e| e.to_string());
    let mir = cjc_mir_exec::run_program_with_executor(&program, 1)
        .map(|(_, it)| it.output.join("\n"))
        .map_err(|e| e.to_string());
    let opt = cjc_mir_exec::run_program_optimized_with_executor(&program, 1)
        .map(|(_, it)| it.output.join("\n"))
        .map_err(|e| e.to_string());
    assert_eq!(eval, mir, "{src}");
    assert_eq!(eval, opt, "{src}: --mir-opt");
    eval
}

const COLUMN: &str = "DExpr { kind: col, value: x }";

#[test]
fn col_can_name_anything() {
    for (src, want) in [
        ("let col = 3; print(col + 1);", "4"),
        ("fn f(row: i64, col: i64) -> i64 { row * 10 + col } print(f(1, 2));", "12"),
        ("fn col(m: Any, j: i64) -> Any { m[j] } print(col([4, 5], 1));", "5"),
        ("fn f() { for col in 0..2 { print(col); } } f();", "0\n1"),
        ("struct S { col: i64 } let s = S { col: 1 }; s.col = 6; print(s.col);", "6"),
        ("let f = |col: i64| col + 1; print(f(1));", "2"),
        ("fn f(x: Any) -> Any { match x { Some(col) => col, None => 0 } } print(f(Some(8)));", "8"),
        ("let col = 3; print(f\"c={col}\");", "c=3"),
    ] {
        assert_eq!(both(src).as_deref(), Ok(want), "{src}");
    }
}

#[test]
fn a_column_stays_a_column() {
    for src in [
        "print(col(\"x\"));",
        "fn f() { print(col(\"x\")); } f();",
        "let name = \"x\"; print(col(name));", // was a syntax error
        "struct S { col: i64 } print(col(\"x\"));",
        "fn f(col: i64) -> i64 { col } print(col(\"x\"));",
        "fn f(c: Any) -> Any { c } print(col(\"x\") |> f());",
    ] {
        assert_eq!(both(src).as_deref(), Ok(COLUMN), "{src}");
    }
}

#[test]
fn the_programs_own_function_col_wins() {
    for src in [
        "fn col(s: Any) -> i64 { 7 } print(col(\"x\"));",
        "print(col(\"x\")); fn col(s: Any) -> i64 { 7 }",
        "fn col(s: Any) -> i64 { 7 } fn f() -> Any { let g = |i: i64| col(\"x\"); g(0) } print(f());",
        "fn col(s: Any) -> i64 { 7 } print(\"x\" |> col());",
    ] {
        assert_eq!(both(src).as_deref(), Ok("7"), "{src}");
    }
}

#[test]
fn other_calls_with_a_text_are_not_columns() {
    let src = "fn price(s: Any) -> i64 { 5 } print(price(\"x\")); print(col(\"x\"));";
    assert_eq!(both(src), Ok(format!("5\n{COLUMN}")));
}

/// The REPL parses each line alone, so the parser does not see an earlier definition.
#[test]
fn an_earlier_line_can_define_col() {
    let mut it = cjc_eval::Interpreter::new(1);
    for line in ["print(col(\"x\"));", "fn col(s: Any) -> i64 { 7 }", "print(col(\"x\"));"] {
        let (program, _) = cjc_parser::parse_source(line);
        it.exec(&program).unwrap();
    }
    assert_eq!(it.output, [COLUMN, "7"]);
}

/// Mistakes around `col` are still errors.
#[test]
fn broken_uses_are_errors() {
    assert!(both("print(col);").is_err());
    assert!(both("print(col(1));").is_err());
    assert!(both("print(col());").is_err());
    assert!(cjc_parser::parse_source("print(col(\"x\";").1.has_errors());
}
