//! `a op= b` is `a = a op b`, and a `return` at the top level is one error, in every executor.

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
