//! Maranget exhaustiveness (`crates/cjc-types/src/exhaustive.rs`): missing cases at any
//! depth are errors with example patterns, and unreachable arms are warnings (W0003).

fn diagnostics(src: &str) -> Vec<(String, String)> {
    let (program, diags) = cjc_parser::parse_source(src);
    assert!(!diags.has_errors(), "parse: {:?}\n{src}", diags.diagnostics);
    let mut checker = cjc_types::TypeChecker::new();
    checker.check_program(&program);
    checker
        .diagnostics
        .diagnostics
        .iter()
        .filter(|d| ["E0130", "E0131", "W0003"].contains(&d.code.as_str()))
        .map(|d| (d.code.clone(), d.message.clone()))
        .collect()
}

/// Exactly one non-exhaustive error, showing each of `examples`.
fn missing(src: &str, code: &str, examples: &[&str]) {
    let ds = diagnostics(src);
    let errors: Vec<_> = ds.iter().filter(|(c, _)| c.starts_with('E')).collect();
    assert_eq!(errors.len(), 1, "{ds:?}\n{src}");
    assert_eq!(errors[0].0, code, "{ds:?}");
    for e in examples {
        assert!(errors[0].1.contains(&format!("`{e}`")), "want `{e}` in {:?}", errors[0].1);
    }
}

fn clean(src: &str) {
    let ds = diagnostics(src);
    assert!(ds.is_empty(), "{ds:?}\n{src}");
}

/// No error, and W0003 on exactly these many arms.
fn unreachable(src: &str, n: usize) {
    let ds = diagnostics(src);
    assert!(ds.iter().all(|(c, _)| c == "W0003"), "{ds:?}\n{src}");
    assert_eq!(ds.len(), n, "{ds:?}\n{src}");
}

const ENUMS: &str = "enum Inner { A, B }\nenum Outer { X(Inner), Y(i64, Inner), Z }\nenum Color { Red, Green, Blue }\n";

#[test]
fn a_missing_variant_is_named() {
    missing(&format!("{ENUMS}fn f(c: Color) -> i64 {{ match c {{ Red => 1, Green => 2 }} }}"), "E0130", &["Blue"]);
}

#[test]
fn a_missing_nested_variant_is_named() {
    // The flat check accepted this: it saw `X` covered.
    missing(
        &format!("{ENUMS}fn f(o: Outer) -> i64 {{ match o {{ X(A) => 1, Y(_, _) => 2, Z => 3 }} }}"),
        "E0130",
        &["X(B)"],
    );
}

#[test]
fn a_literal_inside_a_variant_does_not_cover_it() {
    // The flat check accepted this too: `Some(5)` reaches no arm.
    missing("fn f(o: Any) -> i64 { match o { Some(0) => 1, None => 2 } }", "E0130", &["Some(_)"]);
}

#[test]
fn tuples_of_booleans() {
    missing("fn f(a: bool, b: bool) -> i64 { match (a, b) { (true, _) => 1, (_, true) => 2 } }", "E0130", &["(false, false)"]);
    clean("fn f(a: bool, b: bool) -> i64 { match (a, b) { (true, _) => 1, (false, true) => 2, (false, false) => 3 } }");
}

#[test]
fn a_bool_scrutinee_keeps_e0131() {
    missing("fn f(b: bool) -> i64 { match b { true => 1 } }", "E0131", &["false"]);
}

#[test]
fn struct_fields_are_checked() {
    missing(
        "struct P { flag: bool, n: i64 }\nfn f(p: P) -> i64 { match p { P { flag: true, n } => n } }",
        "E0130",
        &["P { flag: false, .. }"],
    );
    clean("struct P { flag: bool, n: i64 }\nfn f(p: P) -> i64 { match p { P { flag: true, n } => n, P { flag: false, n: _ } => 0 } }");
    // Records destructure like structs (CJC V 0.1/examples/04_structs_and_enums.cjcl).
    clean("record Pair { first: i64, second: i64 }\nfn f(p: Pair) -> i64 { match p { Pair { first: a, second: b } => a + b } }");
    missing(
        "record R { ok: bool }\nfn f(r: R) -> i64 { match r { R { ok: true } => 1 } }",
        "E0130",
        &["R { ok: false, .. }"],
    );
}

#[test]
fn integers_need_a_wildcard() {
    missing("fn f(x: i64) -> i64 { match x { 1 => 10, 2 => 20 } }", "E0130", &["_"]);
    clean("fn f(x: i64) -> i64 { match x { 1 => 10, n => n } }");
}

#[test]
fn a_recursive_enum_is_checked_to_any_depth() {
    missing(
        "enum List { Cons(i64, List), Nil }\nfn f(l: List) -> i64 { match l { Cons(_, Nil) => 1, Nil => 0 } }",
        "E0130",
        &["Cons(_, Cons(_, _))"],
    );
}

#[test]
fn complete_matches_are_clean() {
    clean(&format!(
        "{ENUMS}fn f(o: Outer) -> i64 {{ match o {{ X(A) => 1, X(B) => 2, Y(0, A) => 3, Y(_, _) => 4, Z => 5 }} }}"
    ));
    clean(&format!("{ENUMS}fn f(c: Color) -> i64 {{ match c {{ Red => 1, other => 2 }} }}"));
    // A scrutinee of unknown type: `Ok`/`Err` name the prelude `Result`.
    clean("fn f(r: Any) -> i64 { match r { Ok(v) => v, Err(_) => -1 } }");
    clean("fn f(r: Any) -> i64 { match r { Ok(Some(v)) => v, Ok(None) => 0, Err(_) => -1 } }");
}

#[test]
fn unreachable_arms_are_warnings() {
    unreachable(&format!("{ENUMS}fn f(c: Color) -> i64 {{ match c {{ Red => 1, _ => 2, Green => 3 }} }}"), 1);
    unreachable("fn f(o: Any) -> i64 { match o { Some(_) => 1, Some(1) => 2, None => 3 } }", 1);
    unreachable(&format!("{ENUMS}fn f(o: Outer) -> i64 {{ match o {{ X(_) => 1, X(A) => 2, X(B) => 3, _ => 4 }} }}"), 2);
    // `-0.0` and `0.0` match the same floats (the runtime compares with `==`).
    unreachable("fn f(x: f64) -> i64 { match x { 0.0 => 1, -0.0 => 2, _ => 3 } }", 1);
}

#[test]
fn a_variant_name_is_never_a_binding_in_the_checker_either() {
    // `Red` against an Int never matches (F1), so the match needs its `x` arm, which is
    // reachable; and `match 7 { Red => 1 }` is not exhaustive.
    clean(&format!("{ENUMS}fn f() -> i64 {{ match 7 {{ Red => 1, x => x }} }}"));
    missing(&format!("{ENUMS}fn f(x: i64) -> i64 {{ match x {{ Red => 1 }} }}"), "E0130", &["_"]);
}
