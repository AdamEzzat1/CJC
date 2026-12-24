// CJC Test Suite — Decorators (@memoize, @trace)
// Tests lexer, parser, and runtime behavior for decorator syntax.

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

fn run_eval(src: &str) -> Vec<String> {
    let (prog, diag) = cjc_parser::parse_source(src);
    if diag.count() > 0 {
        panic!("parse errors:\n{}", diag.render_all(src, "<test>"));
    }
    let mut interp = cjc_eval::Interpreter::new(42);
    interp.exec(&prog).unwrap();
    interp.output.clone()
}

fn run_mir(src: &str) -> Vec<String> {
    let (prog, diag) = cjc_parser::parse_source(src);
    if diag.count() > 0 {
        panic!("parse errors:\n{}", diag.render_all(src, "<test>"));
    }
    let (_val, exec) = cjc_mir_exec::run_program_with_executor(&prog, 42).unwrap();
    exec.output.clone()
}

// ---------------------------------------------------------------------------
// Lexer tests
// ---------------------------------------------------------------------------

#[test]
fn lex_at_token() {
    let (tokens, diag) = cjc_lexer::Lexer::new("@memoize").tokenize();
    assert_eq!(diag.count(), 0, "no diagnostics expected");
    assert_eq!(tokens[0].kind, cjc_lexer::TokenKind::At);
    assert_eq!(tokens[0].text, "@");
    assert_eq!(tokens[1].kind, cjc_lexer::TokenKind::Ident);
    assert_eq!(tokens[1].text, "memoize");
}

#[test]
fn lex_at_with_args() {
    let (tokens, diag) = cjc_lexer::Lexer::new("@log(42)").tokenize();
    assert_eq!(diag.count(), 0);
    assert_eq!(tokens[0].kind, cjc_lexer::TokenKind::At);
    assert_eq!(tokens[1].kind, cjc_lexer::TokenKind::Ident);
    assert_eq!(tokens[1].text, "log");
    assert_eq!(tokens[2].kind, cjc_lexer::TokenKind::LParen);
    assert_eq!(tokens[3].kind, cjc_lexer::TokenKind::IntLit);
    assert_eq!(tokens[4].kind, cjc_lexer::TokenKind::RParen);
}

// ---------------------------------------------------------------------------
// Parser tests
// ---------------------------------------------------------------------------

#[test]
fn parse_single_decorator() {
    let src = "
@memoize
fn double(x: i64) -> i64 {
    x * 2
}
";
    let (prog, diag) = cjc_parser::parse_source(src);
    if diag.count() > 0 {
        eprintln!("DIAGNOSTICS:\n{}", diag.render_all(src, "<test>"));
    }
    assert_eq!(diag.count(), 0, "no diagnostics");
    assert_eq!(prog.declarations.len(), 1);
    match &prog.declarations[0].kind {
        cjc_ast::DeclKind::Fn(f) => {
            assert_eq!(f.decorators.len(), 1);
            assert_eq!(f.decorators[0].name.name, "memoize");
            assert!(f.decorators[0].args.is_empty());
        }
        _ => panic!("expected FnDecl"),
    }
}

#[test]
fn parse_multiple_decorators() {
    let src = "
@trace
@memoize
fn add(a: i64, b: i64) -> i64 {
    a + b
}
";
    let (prog, diag) = cjc_parser::parse_source(src);
    assert_eq!(diag.count(), 0, "no diagnostics");
    match &prog.declarations[0].kind {
        cjc_ast::DeclKind::Fn(f) => {
            assert_eq!(f.decorators.len(), 2);
            assert_eq!(f.decorators[0].name.name, "trace");
            assert_eq!(f.decorators[1].name.name, "memoize");
        }
        _ => panic!("expected FnDecl"),
    }
}

#[test]
fn parse_decorator_with_args() {
    let src = "
@retry(3)
fn fetch(url: String) -> String {
    url
}
";
    let (prog, diag) = cjc_parser::parse_source(src);
    assert_eq!(diag.count(), 0, "no diagnostics");
    match &prog.declarations[0].kind {
        cjc_ast::DeclKind::Fn(f) => {
            assert_eq!(f.decorators.len(), 1);
            assert_eq!(f.decorators[0].name.name, "retry");
            assert_eq!(f.decorators[0].args.len(), 1);
        }
        _ => panic!("expected FnDecl"),
    }
}

#[test]
fn parse_no_decorator_fn_unchanged() {
    let src = "fn add(a: i64, b: i64) -> i64 { a + b }";
    let (prog, diag) = cjc_parser::parse_source(src);
    assert_eq!(diag.count(), 0);
    match &prog.declarations[0].kind {
        cjc_ast::DeclKind::Fn(f) => {
            assert!(f.decorators.is_empty());
        }
        _ => panic!("expected FnDecl"),
    }
}

// ---------------------------------------------------------------------------
// Runtime: @memoize (eval)
// ---------------------------------------------------------------------------

#[test]
fn eval_memoize_caches_result() {
    let src = r#"
@memoize
fn double(x: i64) -> i64 {
    x * 2
}
let a = double(5);
let b = double(5);
print(a + b);
"#;
    let output = run_eval(src);
    assert!(output.iter().any(|s| s.contains("20")), "expected 20 in output, got {:?}", output);
}

#[test]
fn eval_trace_produces_output() {
    let src = r#"
@trace
fn square(x: i64) -> i64 {
    x * x
}
square(3);
"#;
    let output = run_eval(src);
    // Check trace output — should have entry and exit messages
    assert!(output.len() >= 2, "expected at least 2 trace messages, got {:?}", output);
    assert!(output[0].contains("[trace]") && output[0].contains("enter"),
            "expected entry trace, got: {}", output[0]);
    assert!(output[1].contains("[trace]") && output[1].contains("=>"),
            "expected exit trace, got: {}", output[1]);
}

#[test]
fn eval_memoize_and_trace_combined() {
    let src = r#"
@trace
@memoize
fn add(a: i64, b: i64) -> i64 {
    a + b
}
let x = add(1, 2);
let y = add(1, 2);
print(x + y);
"#;
    let output = run_eval(src);
    // First call: trace enter + trace exit (2 messages)
    // Second call: trace cached (1 message)
    // Then print output
    let trace_msgs: Vec<_> = output.iter().filter(|s| s.contains("[trace]")).collect();
    assert!(trace_msgs.len() >= 3, "expected 3+ trace messages, got {:?}", trace_msgs);
    assert!(trace_msgs[2].contains("cached"), "expected cache hit trace, got: {}", trace_msgs[2]);
}

// ---------------------------------------------------------------------------
// Runtime: @memoize (MIR-exec)
// ---------------------------------------------------------------------------

#[test]
fn mir_memoize_caches_result() {
    let src = r#"
@memoize
fn double(x: i64) -> i64 {
    x * 2
}
let a = double(5);
let b = double(5);
print(a + b);
"#;
    let output = run_mir(src);
    assert!(output.iter().any(|s| s.contains("20")), "expected 20 in output, got {:?}", output);
}

#[test]
fn mir_trace_produces_output() {
    let src = r#"
@trace
fn square(x: i64) -> i64 {
    x * x
}
square(3);
"#;
    let output = run_mir(src);
    assert!(output.len() >= 2, "expected at least 2 trace messages, got {:?}", output);
    assert!(output[0].contains("[trace]") && output[0].contains("enter"),
            "expected entry trace, got: {}", output[0]);
}

// ---------------------------------------------------------------------------
// Parity: eval vs MIR-exec
// ---------------------------------------------------------------------------

#[test]
fn parity_decorator_memoize_fib() {
    let src = r#"
@memoize
fn fib(n: i64) -> i64 {
    if n <= 1 {
        return n;
    }
    fib(n - 1) + fib(n - 2)
}
print(fib(10));
"#;
    let eval_out = run_eval(src);
    let mir_out = run_mir(src);

    // Filter out trace messages, just compare print output
    let eval_prints: Vec<_> = eval_out.iter().filter(|s| !s.contains("[trace]")).collect();
    let mir_prints: Vec<_> = mir_out.iter().filter(|s| !s.contains("[trace]")).collect();

    assert_eq!(eval_prints, mir_prints, "parity: eval={:?} mir={:?}", eval_prints, mir_prints);
    assert!(eval_prints.iter().any(|s| s.contains("55")), "expected 55 in output, got {:?}", eval_prints);
}

// ---------------------------------------------------------------------------
// @memoize must never change a result, and eval, MIR and optimized MIR agree
// ---------------------------------------------------------------------------

fn outputs(src: &str) -> Vec<String> {
    let (program, diag) = cjc_parser::parse_source(src);
    assert!(!diag.has_errors(), "parse errors in {src}");
    let eval = run_eval(src);
    let (_, mir) = cjc_mir_exec::run_program_with_executor(&program, 42).unwrap();
    let (_, opt) = cjc_mir_exec::run_program_optimized_with_executor(&program, 42).unwrap();
    assert_eq!(eval, mir.output, "eval and MIR differ");
    assert_eq!(eval, opt.output, "eval and optimized MIR differ");
    eval
}

#[test]
fn memoize_keeps_functions_apart() {
    let out = outputs(
        "@memoize fn a(n: i64) -> i64 { n + 1 }
         @memoize fn b(n: i64) -> i64 { n + 100 }
         print(a(1)); print(b(1)); print(a(1));",
    );
    assert_eq!(out, ["2", "101", "2"]);
}

#[test]
fn memoize_and_memo_call_do_not_mix_up_arguments() {
    // `f("g", 1)` and `memo_call("g", 1)` once had the same key.
    let out = outputs(
        "@memoize fn f(s: String, n: i64) -> i64 { n + 1000 }
         fn g(n: i64) -> i64 { n + 1 }
         print(f(\"g\", 1)); print(memo_call(\"g\", 1));",
    );
    assert_eq!(out, ["1001", "2"]);
}

#[test]
fn tail_call_into_a_memoized_function() {
    // The result belongs to m(2), not to the caller's argument 1.
    let out = outputs(
        "@memoize fn m(n: i64) -> i64 { print(\"run\", n); n * 10 }
         fn g(n: i64) -> i64 { m(n + 1) }
         fn r(n: i64) -> i64 { return m(n + 1); }
         print(g(1)); print(m(1)); print(m(2)); print(r(1));",
    );
    assert_eq!(out, ["run 2", "20", "run 1", "10", "20", "20"]);
}

#[test]
fn tail_call_out_of_a_memoized_function() {
    // f(1) is stored, so the second call runs neither function.
    let out = outputs(
        "fn g(n: i64) -> i64 { print(\"run\", n); n * 10 }
         @memoize fn f(n: i64) -> i64 { g(n + 1) }
         print(f(1)); print(f(1));",
    );
    assert_eq!(out, ["run 2", "20", "20"]);
}

#[test]
fn memoized_tail_recursion_stores_every_level() {
    let out = outputs(
        "@memoize fn f(n: i64) -> i64 { print(n); if n == 0 { 7 } else { f(n - 1) } }
         print(f(3)); print(f(2)); print(f(4));",
    );
    assert_eq!(out, ["3", "2", "1", "0", "7", "7", "4", "7"]);
}

#[test]
fn trace_logs_an_exit_for_every_entry() {
    let out = outputs(
        "@trace fn f(n: i64) -> i64 { if n == 0 { 7 } else { f(n - 1) } }
         @memoize @trace fn h(n: i64) -> i64 { f(n) }
         h(1); h(1);",
    );
    let exit = |f: &str| format!("[trace] {f}() => Int(7)");
    assert_eq!(
        out,
        [
            "[trace] h(Int(1)) enter".to_string(),
            "[trace] f(Int(1)) enter".to_string(),
            "[trace] f(Int(0)) enter".to_string(),
            exit("f"),
            exit("f"),
            exit("h"),
            "[trace] h(Int(1)) => Int(7) (cached)".to_string(),
        ]
    );
}

#[test]
fn deep_tail_recursion_through_decorators_does_not_use_the_stack() {
    let src = "@memoize fn f(n: i64) -> i64 { if n == 0 { 7 } else { f(n - 1) } }
               print(f(20000)); print(f(20000));";
    assert_eq!(run_mir(src), ["7", "7"]);
}

#[test]
fn the_key_is_the_argument_before_the_call() {
    // The first call changes its map to {k: 5}; that must not answer for a map that is {k: 5}.
    let out = outputs(
        "@memoize fn add(m: Any) -> i64 { let n = m.len(); m.insert(\"k\", 5); n }
         let a = Map.new(); let b = Map.new(); b.insert(\"k\", 5);
         print(add(a)); print(add(b));",
    );
    assert_eq!(out, ["0", "1"]);
}

#[test]
fn arguments_that_cannot_be_a_key_are_not_cached() {
    let out = outputs(
        "@memoize fn h(f: Any, x: i64) -> i64 { f(x) }
         fn one(x: i64) -> i64 { x + 1 }
         fn two(x: i64) -> i64 { x + 2 }
         print(h(one, 1)); print(h(two, 1)); print(memo_call(\"h\", one, 5));",
    );
    assert_eq!(out, ["2", "3", "6"]);
}

#[test]
fn argument_types_and_signs_are_part_of_the_key() {
    let out = outputs(
        "@memoize fn inv(x: Any) -> Any { 1 / x }
         print(inv(2)); print(inv(2.0)); print(inv(0.0)); print(inv(-0.0));",
    );
    assert_eq!(out, ["0", "0.5", "inf", "-inf"]);
}

#[test]
fn redefining_a_function_forgets_its_results() {
    let first = "@memoize fn f(n: i64) -> i64 { n + 1 } print(f(1));";
    let second = "@memoize fn f(n: i64) -> i64 { n + 100 } print(f(1));";
    let parse = |src: &str| cjc_parser::parse_source(src).0;
    let mut eval = cjc_eval::Interpreter::new(42);
    let mut mir = cjc_mir_exec::MirExecutor::new(42);
    for src in [first, second] {
        eval.exec(&parse(src)).unwrap();
        mir.exec(&cjc_mir_exec::lower_to_mir(&parse(src))).unwrap();
    }
    assert_eq!(eval.output, ["2", "101"]);
    assert_eq!(mir.output, ["2", "101"]);
}

#[test]
fn an_error_leaves_no_result_behind() {
    let src = "@memoize fn f(n: i64) -> i64 { 10 / n } f(0);";
    let (program, _) = cjc_parser::parse_source(src);
    let mut eval = cjc_eval::Interpreter::new(42);
    let mut mir = cjc_mir_exec::MirExecutor::new(42);
    assert!(eval.exec(&program).is_err());
    assert!(mir.exec(&cjc_mir_exec::lower_to_mir(&program)).is_err());
    let (again, _) = cjc_parser::parse_source("f(0);");
    assert!(eval.exec(&again).is_err());
    assert!(mir.exec(&cjc_mir_exec::lower_to_mir(&again)).is_err());
}
