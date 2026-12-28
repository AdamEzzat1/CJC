//! A function sees its own variables and those of the top level, not those of the function that
//! called it (journal 0097).

/// The output, or the error; the same in `cjc-eval`, MIR and `--mir-opt`.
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

#[test]
fn a_function_does_not_see_its_callers_variables() {
    for (src, want) in [
        // read
        ("let x = 1; fn g() -> Any { x } fn f(x: Any) -> Any { let r = g(); r } print(f(5));", "1"),
        ("let x = 1; fn g() -> Any { x } fn h() -> Any { let r = g(); r } fn f(x: Any) -> Any { let r = h(); r } print(f(5));", "1"),
        // write, also of a part, and through a builtin that writes in place
        ("let mut n = 1; fn g() -> i64 { n = 9; 0 } fn f(n: i64) -> Any { let r = g(); n } print(f(5), n);", "5 9"),
        ("let mut a = [1]; fn g() -> i64 { a[0] = 9; 0 } fn f(a: Any) -> Any { let r = g(); a } print(f([5]), a);", "[5] [9]"),
        ("let mut a = [1]; fn g() -> i64 { a[0] += 8; 0 } fn f(a: Any) -> Any { let r = g(); a } print(f([5]), a);", "[5] [9]"),
        ("let mut a = [1]; fn g() -> i64 { a = array_push(a, 9); 0 } fn f(a: Any) -> Any { let r = g(); a } print(f([5]), a);", "[5] [1, 9]"),
        // the same, and both variables hold the same array or tensor
        ("let mut a = [1]; fn g() -> i64 { a = array_push(a, 9); 0 } fn f(a: Any) -> Any { let r = g(); a } print(f(a), a);", "[1] [1, 9]"),
        ("let mut t = Tensor.zeros([2]); fn g() -> i64 { t = t.set([0], 9.0); 0 } fn f(t: Any) -> Any { let r = g(); t.sum() } print(f(t), t.sum());", "0 9"),
        // the caller's variables are there again after the call, also after nested and recursive calls
        ("let x = 1; fn g(k: i64) -> i64 { let x = k; if k > 0 { let r = g(k - 1); x * 10 + r } else { x } } print(g(3), x);", "60 1"),
        ("let x = 1; fn g() -> i64 { x } fn f(x: i64) -> i64 { let a = g(); let b = g(); x + a + b } print(f(5));", "7"),
        // default arguments, and functions passed as values
        ("fn g(a: i64, b: i64 = x) -> Any { b } let x = 1; fn f(x: i64) -> Any { let r = g(1); r } print(f(9));", "1"),
        ("let x = 1; fn g(a: Any) -> Any { x } fn f(h: Any, x: Any) -> Any { let r = h(0); r } print(f(g, 5));", "1"),
        ("let x = 1; fn g(a: Any) -> Any { x } fn f(x: Any) -> Any { let r = array_map([0, 0], g); r } print(f(5));", "[1, 1]"),
        // closures keep what they captured
        ("let k = 1; let f = |a: i64| a + k; fn g(k: i64) -> Any { let r = f(1); r } print(g(50));", "2"),
        ("fn mk(k: i64) -> Any { |a: i64| a + k } fn g(k: i64) -> Any { let f = mk(3); let r = f(1); r + k } print(g(50));", "54"),
        // a tail call gives the same as another call
        ("let x = 1; fn g() -> Any { x } fn f(x: Any) -> Any { g() } print(f(5));", "1"),
        // recursion through a local function
        ("fn f(n: i64) -> i64 { let g = |k: i64| k * 2; if n == 0 { 0 } else { let r = f(n - 1); r + g(n) } } print(f(4));", "20"),
    ] {
        assert_eq!(run(src).as_deref(), Ok(want), "{src}");
    }
}

#[test]
fn a_callers_variable_is_undefined() {
    for (src, want) in [
        ("fn g() -> Any { x } fn f(x: Any) -> Any { let r = g(); r } print(f(5));", "undefined variable `x`"),
        ("fn g() -> Any { x = 2; 0 } fn f(x: Any) -> Any { let r = g(); r } print(f(5));", "undefined variable `x`"),
        ("fn g() -> Any { x[0] = 2; 0 } fn f(x: Any) -> Any { let r = g(); r } print(f([5]));", "undefined variable `x`"),
        ("fn g() -> Any { foo(1) } fn f(foo: Any) -> Any { let r = g(); r } print(f(|a: Any| 7));", "undefined function `foo`"),
    ] {
        let err = run(src).unwrap_err();
        assert!(err.contains(want), "{src}: {err}");
    }
}

/// An error in a call does not change what the next program in the same session sees.
#[test]
fn a_session_goes_on_after_an_error() {
    let mut it = cjc_eval::Interpreter::new(1);
    let mut exec = |src: &str| it.exec(&cjc_parser::parse_source(src).0).map(|v| v.to_string());
    assert!(exec("let x = 1; fn g() -> Any { [1][5] } fn f(x: Any) -> Any { let r = g(); r } f(5);").is_err());
    exec("let y = x + 1;").unwrap();
    assert_eq!(exec("fn main() -> Any { x + y }").unwrap(), "3");
}

/// Random calls between functions that all use the same few names.
#[test]
fn random_programs() {
    let mut state = 97u64;
    let mut below = |n: u64| {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (state >> 33) % n
    };
    for _ in 0..400 {
        let mut src = String::from("let mut x = 1; let mut y = 2; let mut a = [3, 4]; ");
        for f in 0..4u64 {
            let param = ["x", "y", "z"][below(3) as usize];
            src += &format!("fn f{f}({param}: i64) -> i64 {{ let mut s = {param}; ");
            for _ in 0..2 + below(4) {
                let v = ["x", "y"][below(2) as usize];
                src += &match below(7) {
                    0 => format!("let mut {v} = {}; ", below(9)),
                    1 => format!("{v} = {v} + {}; ", below(9)),
                    2 => format!("a[{}] += {v}; ", below(2)),
                    3 => format!("if s > {} {{ let {v} = s % 7; s = s + {v}; }} ", below(20)),
                    4 => format!("let mut a = [{v}, 5]; "),
                    _ if f > 0 => format!("s = s + f{}({v} % 50); ", below(f)),
                    _ => format!("s = s * 2 + {v}; "),
                };
            }
            src += &["s + x * 3 + y + a[0] }  ".to_string(), format!("f{}(s % 50) }} ", f.saturating_sub(1))][(f > 0 && below(3) == 0) as usize];
        }
        src += "print(f3(5), x, y, a, f2(x % 50), x, y, a);";
        // A parameter is not mutable everywhere; both executors must still agree.
        assert!(run(&src).is_ok(), "{src}");
    }
}
