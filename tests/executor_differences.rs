//! `a op= b` is `a = a op b`, a `return` at the top level is one error, and casts, methods and the
//! names of functions are the same, in every executor.

use cjc_mir_exec::{lower_to_mir, MirExecutor};
use cjc_runtime::call_stack::with_deep_stack;

/// What a program printed, and its error if it failed.
type Outcome = (Vec<String>, Option<String>);

/// Runs in eval, MIR, MIR without register code, and optimized MIR; panics if they differ.
fn run(src: &str) -> Outcome {
    let src = src.to_string();
    with_deep_stack(move || {
        let (program, diags) = cjc_parser::parse_source(&src);
        assert!(!diags.has_errors(), "{}", diags.render_all(&src, "<test>"));
        let mut interp = cjc_eval::Interpreter::new(42);
        let error = interp.exec(&program).err().map(|e| e.to_string());
        let eval = (interp.output.clone(), error);
        let mir = lower_to_mir(&program);
        for (name, code, registers) in [
            ("MIR", mir.clone(), true),
            ("the MIR tree interpreter", mir.clone(), false),
            ("optimized MIR", cjc_mir::optimize::optimize_program(&mir), true),
        ] {
            let mut x = MirExecutor::new(42);
            x.set_register_code(registers);
            let error = x.exec(&code).err().map(|e| e.to_string());
            assert_eq!(eval, (x.output.clone(), error), "eval and {name} differ on\n{src}");
        }
        eval
    })
}

fn prints(src: &str, lines: &[&str]) {
    assert_eq!(run(src), (lines.iter().map(|l| l.to_string()).collect(), None), "{src}");
}

/// One value of each kind that an operator can meet.
const VALUES: [&str; 17] = [
    "7", "-7", "0", "9223372036854775807", "2.5", "-0.0", "true", "\"ab\"", "[1, 2]", "(1, 2)", "NA",
    "Tensor.from_vec([1.0, 2.0], [2])", "Tensor.from_vec([1.0, 2.0, 3.0], [3])", "Tensor.from_vec([1.0, 2.0, 3.0, 4.0], [2, 2])",
    "f64_to_f16(1.5)", "Complex(1.0, 2.0)", "P { x: 1 }",
];

#[test]
fn compound_assignment_is_the_operator_and_an_assignment() {
    let mut worked = 0;
    for a in VALUES {
        for b in VALUES {
            for op in ["+", "-", "*", "/", "%", "**", "&", "|", "^", "<<", ">>"] {
                let program = |write: String| format!("struct P {{ x: i64 }}\nlet mut a = {a};\nlet b = {b};\n{write}\nprint(a);");
                let short = run(&program(format!("a {op}= b;")));
                assert_eq!(short, run(&program(format!("a = a {op} b;"))), "{a} {op} {b}");
                worked += usize::from(short.1.is_none());
            }
        }
    }
    assert!(worked > 400, "only {worked} combinations gave a value");
}

#[test]
fn compound_assignment_on_tensors() {
    let t = "let mut t = Tensor.from_vec([1.0, 2.0], [2]);\n";
    prints(&format!("{t}t += 2; t *= 3; t -= 1; t /= 2;\nprint(t);"), &["Tensor(shape=[2], data=[4.0, 5.5])"]);
    prints(&format!("{t}let mut n = 6;\nn /= t;\nprint(n);"), &["Tensor(shape=[2], data=[6.0, 3.0])"]);
    // Another handle keeps the old values, and so does the caller's variable.
    prints(&format!("{t}let u = t;\nt += 2;\nprint(u);\nprint(t);"),
        &["Tensor(shape=[2], data=[1.0, 2.0])", "Tensor(shape=[2], data=[3.0, 4.0])"]);
    prints(&format!("fn f(p: Any) -> Any {{ let mut q = p; q += 1; q }}\n{t}print(f(t));\nprint(t);"),
        &["Tensor(shape=[2], data=[2.0, 3.0])", "Tensor(shape=[2], data=[1.0, 2.0])"]);
    // The left side is read before the right side runs.
    prints(&format!("{t}t += {{ t = Tensor.from_vec([9.0, 9.0], [2]); 3 }};\nprint(t);"), &["Tensor(shape=[2], data=[4.0, 5.0])"]);
    prints(&format!("{t}let mut a = [t];\na[0] += 2;\nprint(a[0]);\nprint(t);"),
        &["Tensor(shape=[2], data=[3.0, 4.0])", "Tensor(shape=[2], data=[1.0, 2.0])"]);
    prints(&format!("struct Q {{ t: Any }}\n{t}let mut q = Q {{ t: t }};\nq.t += 2;\nprint(q.t);\nprint(t);"),
        &["Tensor(shape=[2], data=[3.0, 4.0])", "Tensor(shape=[2], data=[1.0, 2.0])"]);
}

const G: &str = "fn g(n: i64) -> i64 { print(\"g\", n); n + 1 }\n";

/// The returned call runs first, as it does for `return` of any other expression.
#[test]
fn a_return_at_the_top_level_is_an_error_after_its_value_is_computed() {
    for (program, printed) in [
        ("if true { return g(1); }\nprint(\"no\");", &["g 1"][..]),
        ("if true { return g(g(1)); }", &["g 1", "g 2"]),
        ("if true { return g(1) + 0; }", &["g 1"]),
        ("if true { return 5; }\nprint(\"no\");", &[]),
        ("if true { return; }", &[]),
        ("while true { return g(1); }", &["g 1"]),
        ("for i in 0..3 { return g(i); }", &["g 0"]),
        ("let x = if true { return g(1); } else { 2 };\nprint(x);", &["g 1"]),
        ("const C: i64 = if true { return g(1); } else { 2 };\nprint(C);", &["g 1"]),
        ("match 1 { 1 => { return g(1); }, _ => { 0 } };", &["g 1"]),
        ("print(if true { return g(1); } else { 2 });", &["g 1"]),
        ("fn main() { print(\"no\"); }\nif true { return g(1); }", &["g 1"]),
        ("@memoize\nfn m(n: i64) -> i64 { print(\"m\"); n }\nif true { return m(1); }", &["m"]),
        ("fn d(n: i64) -> i64 { if n == 0 { print(\"end\"); 0 } else { d(n - 1) } }\nif true { return d(20000); }", &["end"]),
    ] {
        let expected = (printed.iter().map(|l| l.to_string()).collect(), Some("uncaught return".to_string()));
        assert_eq!(run(&format!("{G}{program}")), expected, "{program}");
    }
}

#[test]
fn an_error_in_the_returned_call_is_the_error_reported() {
    let (printed, error) = run("fn e(n: i64) -> i64 { print(\"e\"); n / 0 }\nif true { return e(1); }");
    assert_eq!(printed, ["e"]);
    assert!(error.unwrap().contains("division by zero"));
}

/// Inside a function nothing changes: `return` of a call leaves the function.
#[test]
fn a_return_inside_a_function_still_leaves_only_that_function() {
    prints(&format!("{G}fn k() -> i64 {{ let x = if true {{ return g(1); }} else {{ 2 }}; print(\"no\"); x }}\nprint(k());\nprint(\"after\");"),
        &["g 1", "2", "after"]);
    prints(&format!("{G}let h = |x: i64| {{ return g(x); }};\nprint(h(1));"), &["g 1", "2"]);
}

fn fails(src: &str, message: &str) {
    let error = run(src).1.unwrap_or_else(|| panic!("no error: {src}"));
    assert!(error.contains(message), "{src}\n{error}");
}

#[test]
fn casts() {
    prints("print(0 as bool); print(2 as bool); print(0.0 as bool); print(-0.5 as bool); print(true as bool);",
        &["false", "true", "false", "true", "true"]);
    prints("print((0.0 / 0.0) as bool); print(if 3 as bool { 1 } else { 2 });", &["true", "1"]);
    prints("print(-2.9 as i64); print(true as i64); print(7 as f64 / 2.0); print((1, 2) as String);",
        &["-2", "1", "3.5", "(1, 2)"]);
    // In a function, where the kinds are known and the code is compiled
    prints("fn f(n: i64) -> i64 { let c = 0; let i = 0; while i < n { if (i % 3) as bool { c = c + 1; } i = i + 1; } c }\nprint(f(10));",
        &["6"]);
    prints("fn half(n: i64) -> f64 { n as f64 / 2.0 }\nprint(half(7)); print((half(7) as i64) as String);", &["3.5", "3"]);
    fails("print(\"5\" as i64);", "cannot cast String to i64");
    fails("print([1] as f64);", "cannot cast Array to f64");
    fails("print(NA as bool);", "cannot cast Na to bool");
    fails("print(300 as u8);", "unknown cast target type: u8");
    // The value comes first.
    fails("print((1 / 0) as u8);", "division by zero");
}

#[test]
fn a_function_of_the_program_does_not_replace_a_cast() {
    prints("fn float(x: i64) -> i64 { 7 }\nfn int(x: f64) -> i64 { 8 }\nfn to_string(x: i64) -> i64 { 9 }\n\
            print(1 as f64 + 0.5); print(2.5 as i64); print(3 as String);", &["1.5", "2", "3"]);
}

#[test]
fn methods_of_options_and_results() {
    prints("print(Some(3).unwrap()); print(Ok(4).unwrap()); print(None.unwrap_or(5)); print(Err(1).unwrap_or(6)); print(Some(7).unwrap_or(0));",
        &["3", "4", "5", "6", "7"]);
    prints("print(Some(1).is_some(), Some(1).is_none(), None.is_some(), None.is_none());", &["true false false true"]);
    prints("print(Ok(1).is_ok(), Ok(1).is_err(), Err(1).is_ok(), Err(1).is_err());", &["true false false true"]);
    let k = "let k = 10; fn twice(x: i64) -> i64 { x * 2 }\n";
    prints(&format!("{k}print(Some(3).map(|x: i64| x + k)); print(Ok(3).map(twice)); print(None.map(twice)); print(Err(1).map(twice));"),
        &["Some(13)", "Ok(6)", "None", "Err(1)"]);
    prints(&format!("{k}print(Some(3).and_then(|x: i64| if x > k {{ Some(x) }} else {{ None }})); print(Ok(3).and_then(|x: i64| Err(x)));"),
        &["None", "Err(3)"]);
    fails("None.unwrap();", "called `unwrap` on a `None` value");
    fails("Err(\"bad\").unwrap();", "called `unwrap` on an `Err` value: bad");
    fails("Some(1).map(2);", "map: argument must be a function");
    fails("Some(1).is_ok();", "no method `is_ok` on type Enum");
    fails("enum E { A }\nA.unwrap();", "unwrap not supported on E::A");
}

#[test]
fn methods_of_strings_and_arrays() {
    prints("let s = \" a,B \"; print(s.trim(), s.to_upper(), s.to_uppercase(), s.to_lower(), s.to_lowercase());",
        &["a,B  A,B   A,B   a,b   a,b "]);
    prints("let s = \"a,b\"; print(s.split(\",\"), s.contains(\",\"), s.contains(98), s.contains(\"c\"), s.starts_with(\"a\"), s.ends_with(\"a\"));",
        &["[a, b] true true false true false"]);
    prints("print([1, 2].first(), [1, 2].last(), [].first(), [].last(), [].is_empty(), [1].is_empty());",
        &["Some(1) Some(2) None None true false"]);
    fails("\"a\".split(1);", "split requires a string argument");
}

#[test]
fn functions_look_the_same() {
    prints("fn f(x: i64) -> i64 { x }\nlet k = 1; print(f); print(|x: i64| x); print(|x: i64| x + k);",
        &["<fn f(1)>", "<fn <lambda>(1)>", "<closure <lambda>(1)>"]);
    fails("let k = 1; let g = |x: i64| x + k; g(1, 2);", "function `<lambda>` expects 2 arguments, got 3");
    fails("__main();", "undefined function `__main`");
    fails("fn f() -> i64 { __main() + 1 }\nf();", "undefined function `__main`");
}
