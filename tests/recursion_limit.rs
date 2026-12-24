//! Deep recursion stops with `E8003` at the same call in every executor, and tail calls are loops.

use cjc_runtime::call_stack::{with_deep_stack, MAX_CALL_DEPTH};

const LIMIT: i64 = MAX_CALL_DEPTH as i64;

/// The output, or the error text, in eval, MIR and optimized MIR; panics if they differ. MIR also
/// runs without register code, which would otherwise hide its tree interpreter here.
fn run(src: &str) -> Result<Vec<String>, String> {
    let src = src.to_string();
    with_deep_stack(move || {
        let (program, diags) = cjc_parser::parse_source(&src);
        assert!(!diags.has_errors(), "{}", diags.render_all(&src, "<test>"));
        let mut interp = cjc_eval::Interpreter::new(42);
        let eval = interp.exec(&program).map(|_| interp.output.clone()).map_err(|e| e.to_string());
        let mir = cjc_mir_exec::run_program_with_executor(&program, 42);
        let mir = mir.map(|(_, x)| x.output).map_err(|e| e.to_string());
        let opt = cjc_mir_exec::run_program_optimized_with_executor(&program, 42);
        let opt = opt.map(|(_, x)| x.output).map_err(|e| e.to_string());
        let mut tree = cjc_mir_exec::MirExecutor::new(42);
        tree.set_register_code(false);
        let tree = tree.exec(&cjc_mir_exec::lower_to_mir(&program)).map(|_| tree.output.clone()).map_err(|e| e.to_string());
        assert_eq!(eval, tree, "eval and the MIR tree interpreter differ");
        assert_eq!(eval, mir, "eval and MIR differ");
        assert_eq!(eval, opt, "eval and optimized MIR differ");
        eval
    })
}

/// `down(n)` makes `n + 1` nested calls.
const SHAPES: [(&str, &str); 5] = [
    ("operand", "fn down(n: i64) -> i64 { if n == 0 { 0 } else { 1 + down(n - 1) } }"),
    ("let", "fn down(n: i64) -> i64 { if n == 0 { return 0; } let r = down(n - 1); r + 1 }"),
    (
        "loop",
        "fn down(n: i64) -> i64 { let mut i = 0; let mut r = 0;
         while i < 1 { if n > 0 { r = 1 + down(n - 1); } i = i + 1; } r }",
    ),
    ("match", "fn down(n: i64) -> i64 { match n { 0 => 0, _ => 1 + (0 + down(n - 1)) } }"),
    ("mutual", "fn down(n: i64) -> i64 { if n == 0 { 0 } else { 1 + other(n - 1) } }
                fn other(n: i64) -> i64 { if n == 0 { 0 } else { 1 + down(n - 1) } }"),
];

/// Debug frames are about ten times as large. Only the lightest shape fits there.
#[test]
fn the_deepest_call_works_and_the_next_one_is_an_error() {
    for (shape, f) in SHAPES {
        if cfg!(debug_assertions) && shape != "let" {
            continue;
        }
        let deepest = LIMIT - 1;
        assert_eq!(run(&format!("{f}\nprint(down({deepest}));")), Ok(vec![deepest.to_string()]), "{shape}");
        let err = run(&format!("{f}\nprint(down({LIMIT}));")).unwrap_err();
        assert!(err.contains("[E8003]") && err.contains("10000"), "{shape}: {err}");
    }
}

/// The same with a lower limit, so that it also runs in debug builds.
#[test]
fn both_executors_stop_at_the_same_call() {
    with_deep_stack(|| {
        for ((shape, f), registers) in SHAPES.iter().flat_map(|s| [(s, false), (s, true)]) {
            for n in [48, 49, 50, 51] {
                let (program, _) = cjc_parser::parse_source(&format!("{f}\nprint(down({n}));"));
                let mut eval = cjc_eval::Interpreter::new(42);
                let mut mir = cjc_mir_exec::MirExecutor::new(42);
                eval.set_max_call_depth(50);
                mir.set_max_call_depth(50);
                mir.set_register_code(registers);
                let a = eval.exec(&program).map(|_| ()).map_err(|e| e.to_string());
                let b = mir.exec(&cjc_mir_exec::lower_to_mir(&program)).map(|_| ()).map_err(|e| e.to_string());
                assert_eq!(a, b, "{shape} {n}");
                assert_eq!(a.is_ok(), n < 50, "{shape} {n}: {a:?}");
                // The executor is still usable, at full depth.
                let (again, _) = cjc_parser::parse_source("print(down(49));");
                eval.exec(&again).unwrap();
                mir.exec(&cjc_mir_exec::lower_to_mir(&again)).unwrap();
                assert_eq!(eval.output, mir.output);
                assert_eq!(eval.output.last().unwrap(), "49", "{shape}");
            }
        }
    });
}

#[test]
fn calls_through_builtins_count_too() {
    with_deep_stack(|| {
        let src = "fn down(n: i64) -> i64 { let a = array_map([n], |k: i64| if k == 0 { 0 } else { 1 + down(k - 1) }); a[0] }
                   print(down(24)); down(25);";
        let (program, _) = cjc_parser::parse_source(src);
        let mut eval = cjc_eval::Interpreter::new(42);
        let mut mir = cjc_mir_exec::MirExecutor::new(42);
        eval.set_max_call_depth(50);
        mir.set_max_call_depth(50);
        let a = eval.exec(&program).unwrap_err().to_string();
        let b = mir.exec(&cjc_mir_exec::lower_to_mir(&program)).unwrap_err().to_string();
        assert!(a.contains("E8003") && b.contains("E8003"), "{a}\n{b}");
        assert_eq!((&eval.output, &mir.output), (&vec!["24".to_string()], &vec!["24".to_string()]));
    });
}

#[test]
fn tail_calls_do_not_count() {
    let n = 3 * LIMIT;
    for (shape, f) in [
        ("if", "fn t(n: i64, s: i64) -> i64 { if n == 0 { s } else { t(n - 1, s + 1) } }"),
        ("else if", "fn t(n: i64, s: i64) -> i64 { if n == 0 { s } else if n > 0 { t(n - 1, s + 1) } else { 0 } }"),
        ("return", "fn t(n: i64, s: i64) -> i64 { while true { if n == 0 { return s; } return t(n - 1, s + 1); } 0 }"),
        ("match", "fn t(n: i64, s: i64) -> i64 { match n { 0 => s, _ => t(n - 1, s + 1) } }"),
        ("block", "fn t(n: i64, s: i64) -> i64 { let m = n - 1; if n == 0 { s } else { let u = s + 1; { t(m, u) } } }"),
        ("pipe", "fn t(n: i64, s: i64) -> i64 { if n == 0 { s } else { (n - 1) |> t(s + 1) } }"),
        ("mutual", "fn t(n: i64, s: i64) -> i64 { if n == 0 { s } else { u(n - 1, s + 1) } }
                    fn u(n: i64, s: i64) -> i64 { if n == 0 { s } else { t(n - 1, s + 1) } }"),
        ("decorated", "@memoize fn t(n: i64, s: i64) -> i64 { if n == 0 { s } else { t(n - 1, s + 1) } }"),
    ] {
        assert_eq!(run(&format!("{f}\nprint(t({n}, 0));")), Ok(vec![n.to_string()]), "{shape}");
    }
}

#[test]
fn calls_that_only_look_like_tail_calls() {
    // The work after each call must still happen.
    let out = run(
        "fn f(n: i64) -> i64 { n * 2 }
         fn operand(n: i64) -> i64 { f(n) + 1 }
         fn argument(n: i64) -> i64 { f(f(n)) }
         fn condition(n: i64) -> i64 { if f(n) > 4 { 1 } else { 0 } }
         fn scrutinee(n: i64) -> i64 { match f(n) { 6 => 100, _ => 0 } }
         fn in_let(n: i64) -> i64 { let x = if n > 0 { f(n) } else { 0 }; x + 1 }
         fn statement(n: i64) -> i64 { f(n); n }
         fn in_loop(n: i64) -> i64 { let mut i = 0; let mut s = 0; while i < n { s = s + f(i); i = i + 1; } s }
         print(operand(3), argument(3), condition(3), scrutinee(3), in_let(3), statement(3), in_loop(3));",
    );
    assert_eq!(out, Ok(vec!["7 12 1 100 7 3 6".to_string()]));
}

#[test]
fn a_tail_call_evaluates_its_arguments_first_and_in_order() {
    let out = run(
        "fn p(n: i64) -> i64 { print(n); n }
         fn f(a: i64, b: i64) -> i64 { a * 10 + b }
         fn g(x: i64) -> i64 { let y = x + 1; f(p(x), p(y)) }
         fn d(a: i64, b: i64 = 7) -> i64 { a + b }
         fn e(a: i64) -> i64 { d(a) }
         fn v(...xs: i64) -> i64 { array_len(xs) }
         fn w() -> i64 { v(1, 2, 3) }
         print(g(1)); print(e(1)); print(w());",
    );
    assert_eq!(out, Ok(["1", "2", "12", "8", "3"].map(String::from).to_vec()));
}

#[test]
fn a_tail_call_to_the_wrong_number_of_arguments_is_the_same_error() {
    let err = run("fn f(a: i64) -> i64 { a } fn g() -> i64 { f(1, 2) } g();").unwrap_err();
    assert!(err.contains("function `f` expects 1 arguments, got 2"), "{err}");
}

#[test]
fn deep_stack_returns_results_and_panics() {
    let local = vec![1, 2, 3];
    assert_eq!(with_deep_stack(|| local.iter().sum::<i32>()), 6);
    let caught = std::panic::catch_unwind(|| with_deep_stack(|| -> i32 { panic!("inside") }));
    assert_eq!(*caught.unwrap_err().downcast_ref::<&str>().unwrap(), "inside");
}
