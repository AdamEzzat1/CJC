//! A whole number where the program declares `f64` is an error, in every executor
//! (`docs/journal/0114-a-whole-number-is-not-an-f64.md`).

use cjc_eval::Interpreter;
use cjc_mir_exec::{run_program_monomorphized_with_executor, run_program_optimized, run_program_with_executor};

/// What the program prints, or its error. The same in all executors.
fn run(src: &str) -> Result<Vec<String>, String> {
    let (program, diags) = cjc_parser::parse_source(src);
    assert!(!diags.has_errors(), "{src}\n{:?}", diags.diagnostics);
    let mut eval = Interpreter::new(1);
    let result = eval.exec(&program).map(|_| eval.output.clone()).map_err(|e| e.to_string());
    let mir = run_program_with_executor(&program, 1).map(|(_, e)| e.output).map_err(|e| e.to_string());
    assert_eq!(result, mir, "cjc-eval and MIR differ on\n{src}");
    let mono = run_program_monomorphized_with_executor(&program, 1).map(|(_, e)| e.output).map_err(|e| e.to_string());
    assert_eq!(result, mono, "cjc-eval and specialized MIR differ on\n{src}");
    let optimized = run_program_optimized(&program, 1).map(|_| ()).map_err(|e| e.to_string());
    assert_eq!(result.clone().map(|_| ()), optimized, "cjc-eval and optimized MIR differ on\n{src}");
    result
}

fn refused(src: &str, what: &str) {
    let error = run(src).expect_err(src);
    assert!(error.contains(&format!("{what}, but got the whole number")), "{src}\n{error}");
}

const Y: &str = "`y` is declared `f64`";

#[test]
fn every_place_that_is_declared_refuses_a_whole_number() {
    for (src, what) in [
        ("fn f(x: f64) -> f64 { x / 2 } print(f(7));", "parameter `x` of `f` is declared `f64`"),
        ("fn f(x: f32) -> Any { x } print(f(7));", "parameter `x` of `f` is declared `f32`"),
        ("fn f(x: f64 = 7) -> f64 { x / 2 } print(f());", "parameter `x` of `f` is declared `f64`"),
        ("fn f(...xs: f64) -> i64 { len(xs) } print(f(1.0, 2));", "parameter `xs` of `f` is declared `f64`"),
        ("let f = |x: f64| x / 2; print(f(7));", "parameter `x` of `<lambda>` is declared `f64`"),
        ("let k = 2.0; let f = |x: f64| x * k; print(f(7));", "parameter `x` of `<lambda>` is declared `f64`"),
        ("fn f(x: f64) -> f64 { x } let g = f; print(g(7));", "parameter `x` of `f` is declared `f64`"),
        ("fn f(x: f64) -> f64 { x } print(7 |> f());", "parameter `x` of `f` is declared `f64`"),
        ("fn f(x: f64) -> f64 { x } print(array_map([1, 2], f));", "parameter `x` of `f` is declared `f64`"),
        ("struct P { v: f64 } impl P { fn m(self: P, x: f64) -> f64 { x } } let p = P { v: 1.0 }; print(p.m(7));",
            "parameter `x` of `P.m` is declared `f64`"),
        ("fn f() -> f64 { 7 } print(f());", "`f` is declared to return `f64`"),
        ("fn f(n: i64) -> f64 { if n > 0 { return n; } 0.5 } print(f(7));", "`f` is declared to return `f64`"),
        ("@memoize fn f(n: i64) -> f64 { n } print(f(7));", "`f` is declared to return `f64`"),
        ("let y: f64 = 7; print(y / 2);", Y),
        ("const y: f64 = 7; print(y / 2);", Y),
        ("fn f(n: i64) -> Any { let y: f64 = n; y / 2 } print(f(7));", Y),
        ("fn f(n: Any) -> Any { let y: f64 = n; y / 2 } print(f(1.0)); print(f(7));", Y),
        ("let mut y: f64 = 1.0; y = 7; print(y / 2);", Y),
        ("let mut y: f64 = 1.0; if true { y = 7; } print(y);", Y),
        ("let mut y: f64 = 1.0; y += 1.5; y = 3 + 4; print(y);", Y),
        ("fn f(n: Any) -> Any { let mut y: f64 = 1.0; y = n; y / 2 } print(f(7));", Y),
        ("fn f(xs: Any) -> Any { let y: f64 = xs[1]; y / 2 } print(f([1.5, 7]));", Y),
        ("fn g(n: i64) -> i64 { n } fn f(n: i64) -> Any { let y: f64 = g(n); y / 2 } print(f(7));", Y),
        ("fn f(y: f64, n: Any) -> Any { y = n; y / 2 } print(f(1.0, 7));", Y),
        ("let mut y: f64 = 0.0; fn f(n: Any) -> i64 { y = n; 1 } f(7); print(y);", Y),
        ("struct P { v: f64 } let p = P { v: 7 }; print(p.v / 2);", "field `v` of `P` is declared `f64`"),
        ("record R { v: f64 } let r = R { v: 7 }; print(r.v / 2);", "field `v` of `R` is declared `f64`"),
        ("struct P { v: f64 } let mut p = P { v: 1.0 }; p.v = 7; print(p.v / 2);", "field `v` of `P` is declared `f64`"),
        ("struct P { v: f64 } fn f(n: Any) -> Any { let ps = [P { v: 1.0 }]; ps[0].v = n; ps[0].v } print(f(7));",
            "field `v` of `P` is declared `f64`"),
    ] {
        refused(src, what);
    }
}

/// The result of a tail call is the result of the function that made it.
#[test]
fn the_first_function_that_promised_a_float_is_named() {
    let f = "`f` is declared to return `f64`";
    refused("fn g(n: i64) -> i64 { n } fn f(n: i64) -> f64 { g(n) } print(f(7));", f);
    refused("fn g(n: i64) -> f64 { n } fn f(n: i64) -> f64 { return g(n); } print(f(7));", f);
    refused("fn g(n: i64) -> f64 { n } fn h(n: i64) -> Any { g(n) } print(h(7));", "`g` is declared to return `f64`");
    refused("fn g(n: i64) -> f64 { n } fn h(n: i64) -> Any { let a = g(n); a / 2 } print(h(7));", "`g` is declared to return `f64`");
    // `g` has a default value, so it is not compiled, but `f` is.
    refused("fn g(xs: Any, k: i64 = 1) -> Any { xs[k] } fn f(xs: Any) -> f64 { g(xs) } print(f([1.5, 2]));", f);
    // `xs[i]` can be anything, so register code checks these when they run.
    let g = "fn g(xs: Any, i: i64) -> f64 { xs[i] } ";
    let what = "`g` is declared to return `f64`";
    refused(&format!("{g} fn h(xs: Any) -> Any {{ let a = g(xs, 0); let b = g(xs, 1); a + b }} print(h([1.5, 2]));"), what);
    refused(&format!("{g} fn h(xs: Any) -> Any {{ g(xs, 1) }} print(h([1.5, 2]));"), what);
    refused(&format!("{g} fn h(xs: Any) -> Any {{ let a = 1; h2(xs) }} fn h2(xs: Any) -> Any {{ g(xs, 1) }}
        fn k(xs: Any) -> Any {{ let r = h(xs); r }} print(k([1.5, 2]));"), what);
    // It calls itself in place, and only the last call returns.
    let last = "fn last(xs: Any, i: i64) -> f64 { if i == 0 { return xs[0]; } last(xs, i - 1) } ";
    refused(&format!("{last} print(last([7], 50000));"), "`last` is declared to return `f64`");
    assert_eq!(run(&format!("{last} print(last([7.5], 50000));")).unwrap(), ["7.5"]);
}

#[test]
fn everything_else_stays_as_it_was() {
    for (src, output) in [
        ("fn f(x: f64) -> f64 { x / 2 } print(f(7.0));", "3.5"),
        ("let y: f64 = float(7); print(y / 2);", "3.5"),
        ("let mut y: f64 = 1.0; y = y + 1; y = 2 * y; y += 3; print(y);", "7"),
        ("fn f(xs: Any) -> f64 { let mut s: f64 = 0.0; for i in 0..len(xs) { s = s + xs[i]; } s } print(f([1, 2.5]));", "3.5"),
        // Without a declared float, whole numbers stay whole.
        ("fn f(x: Any) -> Any { x / 2 } print(f(7));", "3"),
        ("let y = 1.0; y = 7; print(y / 2);", "3"),
        // Other declared types are not checked, and `f64` refuses whole numbers only.
        ("fn f(x: i64) -> i64 { x } print(f(2.5));", "2.5"),
        ("fn f(x: f64) -> Any { x } print(f(\"a\"));", "a"),
        ("fn f(x: f64) -> f64 { x } print(f(NA));", "NA"),
        ("fn f(x: f64) -> f64 { return; } print(f(1.0));", "void"),
        // Another variable of the same name is another variable.
        ("let y: f64 = 1.0; if true { let y = 7; y = 9; print(y / 2); }", "4"),
        ("let y: f64 = 1.0; let y = 7; y = 9; print(y / 2);", "4"),
        ("fn f(y: f64) -> i64 { let y = 7; y = 9; y / 2 } print(f(1.0));", "4"),
        ("fn f(n: i64) -> Any { let y: f64 = 1.0; if n > 0 { let y = n; y = n + 2; return y / 2; } y } print(f(7));", "4"),
        ("let y: f64 = 1.0; fn f(y: Any) -> Any { y = 9; y / 2 } print(f(1.0));", "4"),
        // Not checked: the elements of an array, and a generic type.
        ("fn f(xs: [f64; 1]) -> Any { xs[0] / 2 } print(f([7]));", "3"),
        ("fn f<T>(a: T, b: T) -> T { b } print(f(1.5, 2));", "2"),
        ("struct P { v: f64, w: i64 } let mut p = P { v: 1.5, w: 1 }; p.w = 7; p.v = 2.5; print(p.v, p.w);", "2.5 7"),
    ] {
        assert_eq!(run(src).unwrap_or_else(|e| panic!("{src}\n{e}")), [output], "{src}");
    }
}

/// Without its variable, a check would still have to fail.
#[test]
fn the_optimizer_does_not_remove_a_check() {
    for src in [
        "fn f(n: Any) -> i64 { let y: f64 = n; 1 } print(f(7));",
        "fn f(n: i64) -> i64 { let mut i = 0; while i < 3 { let y: f64 = n * 2; i = i + 1; } i } print(f(7));",
        "fn f(n: i64) -> i64 { let a = n + 1; let y: f64 = a; 1 } print(f(7));",
        "let y: f64 = 3 + 4; print(1);",
    ] {
        refused(src, Y);
    }
}

#[test]
fn the_error_says_what_to_write() {
    let error = |n: &str| run(&format!("let y: f64 = {n}; print(y);")).unwrap_err();
    assert!(error("7").ends_with("`y` is declared `f64`, but got the whole number 7: write `7.0`, or convert a calculated value with `float(..)`"));
    assert!(error("9007199254740992").contains("write `9007199254740992.0`"));
    // `9007199254740993.0` is another number.
    assert!(error("9007199254740993").contains("a float cannot hold it exactly"));
    assert!(error("9223372036854775807").contains("a float cannot hold it exactly"));
}

/// After an error, the next program of the same interpreter runs in clean scopes.
#[test]
fn an_error_while_arguments_are_bound_leaves_no_scope_behind() {
    let parse = |src: &str| cjc_parser::parse_source(src).0;
    let mut eval = Interpreter::new(1);
    eval.exec(&parse("let y = 1; fn f(y: Any, x: f64) -> Any { y }")).unwrap();
    assert!(eval.exec(&parse("f(5, 7);")).is_err());
    eval.exec(&parse("print(y);")).unwrap();
    assert_eq!(eval.output, ["1"]);
    // A variable of an earlier line keeps what is declared for it.
    eval.exec(&parse("let mut z: f64 = 1.0;")).unwrap();
    assert!(eval.exec(&parse("z = 7;")).is_err());
}
