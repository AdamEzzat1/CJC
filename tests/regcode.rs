//! Register code must give what the tree interpreter gives: same bits, errors and output.

use cjc_mir_exec::{lower_to_mir, MirExecutor};
use cjc_runtime::{call_stack::with_deep_stack, Value};

/// Everything a program does, with floats as bits, and the functions that were compiled.
fn observe(src: &str, optimize: bool, registers: bool, depth: usize) -> (String, Vec<String>) {
    with_deep_stack(|| observe_here(src, optimize, registers, depth))
}

fn observe_here(src: &str, optimize: bool, registers: bool, depth: usize) -> (String, Vec<String>) {
    let (program, diags) = cjc_parser::parse_source(src);
    assert!(!diags.has_errors(), "{}", diags.render_all(src, "<test>"));
    let mut mir = lower_to_mir(&program);
    if optimize {
        mir = cjc_mir::optimize::optimize_program(&mir);
    }
    // As `cjcl run` does; `lower_to_mir` leaves it out.
    cjc_mir::escape::annotate_program(&mut mir);
    let mut exec = MirExecutor::new(42);
    exec.set_max_call_depth(depth);
    exec.set_register_code(registers);
    let result = match exec.exec(&mir) {
        Ok(Value::Float(v)) => format!("Float {:#x}", v.to_bits()),
        Ok(v) => format!("{v:?}"),
        Err(e) => format!("error: {e}"),
    };
    let compiled = exec.compiled_functions().map(String::from).collect();
    (format!("{result}\n{}", exec.output.join("\n")), compiled)
}

/// Check `src` against the interpreter, with `compiled` the functions that must qualify. Returns
/// what the program did.
#[track_caller]
fn check_at(src: &str, compiled: &[&str], depth: usize) -> String {
    let mut seen = String::new();
    for optimize in [false, true] {
        let (want, none) = observe(src, optimize, false, depth);
        assert!(none.is_empty());
        let (got, names) = observe(src, optimize, true, depth);
        assert_eq!(got, want, "optimize: {optimize}\n{src}");
        assert_eq!(names, compiled, "optimize: {optimize}\n{src}");
        seen = want;
    }
    seen
}

#[track_caller]
fn check(src: &str, compiled: &[&str]) -> String {
    check_at(src, compiled, 60)
}

const INTS: [&str; 9] =
    ["0", "1", "-1", "2", "-7", "64", "65", "9223372036854775807", "(-9223372036854775807 - 1)"];
const FLOATS: [&str; 10] =
    ["0.0", "-0.0", "1.0", "-1.0", "2.5", "-3.7", "1e300", "5e-324", "(1.0 / 0.0)", "(0.0 / 0.0)"];

#[test]
fn every_operator_on_edge_values() {
    let compare = ["==", "!=", "<", ">", "<=", ">="];
    let ints = ["+", "-", "*", "/", "%", "**", "&", "|", "^", "<<", ">>"];
    let floats = ["+", "-", "*", "/", "%", "**"];
    for (at, avs) in [("i64", &INTS[..]), ("f64", &FLOATS[..])] {
        for (bt, bvs) in [("i64", &INTS[..]), ("f64", &FLOATS[..])] {
            let both_int = at == "i64" && bt == "i64";
            let arith = if both_int { &ints[..] } else { &floats[..] };
            for (op, is_test) in arith.iter().map(|o| (o, false)).chain(compare.iter().map(|o| (o, true))) {
                let ret = if is_test { "bool" } else if both_int { "i64" } else { "f64" };
                let f = format!("fn f(a: {at}, b: {bt}) -> {ret} {{ a {op} b }}");
                for a in avs {
                    // All results of a row in one program; each error needs its own.
                    let row: Vec<&&str> = bvs.iter().filter(|b| !(both_int && **b == "0" && "/%".contains(op))).collect();
                    let calls: Vec<String> = row.iter().map(|b| bits(ret, &format!("f({a}, {b})"))).collect();
                    check(&format!("{f}\n{}", calls.join("\n")), &["f"]);
                }
            }
        }
    }
    assert!(check("fn f(a: i64, b: i64) -> i64 { a / b }\nf(1, 0);", &["f"]).contains("division by zero"));
    assert!(check("fn f(a: i64, b: i64) -> i64 { a % b }\nf(1, 0);", &["f"]).contains("modulo by zero"));
}

/// A statement that prints `e` without losing the sign of a zero.
fn bits(ty: &str, e: &str) -> String {
    match ty {
        "f64" => format!("print({e}, 1.0 / ({e}));"),
        _ => format!("print({e});"),
    }
}

#[test]
fn unary_and_logical_operators() {
    for (f, ty, values) in [
        ("fn f(a: i64) -> i64 { -a }", "i64", &INTS[..]),
        ("fn f(a: i64) -> i64 { ~a }", "i64", &INTS[..]),
        ("fn f(a: f64) -> f64 { -a }", "f64", &FLOATS[..]),
        ("fn f(a: bool) -> bool { !a }", "bool", &["true", "false"][..]),
    ] {
        let calls: Vec<String> = values.iter().map(|v| bits(ty, &format!("f({v})"))).collect();
        check(&format!("{f}\n{}", calls.join("\n")), &["f"]);
    }
    for op in ["&&", "||", "==", "!="] {
        check(
            &format!(
                "fn f(a: bool, b: bool) -> bool {{ a {op} b }}
                 print(f(true, true), f(true, false), f(false, true), f(false, false));"
            ),
            &["f"],
        );
    }
    // The right side runs only when it is needed.
    let out = check(
        "fn f(a: i64, b: i64) -> bool { b != 0 && a / b > 1 || b == 0 }
         print(f(6, 2), f(6, 0), f(2, 2));",
        &["f"],
    );
    assert!(out.ends_with("true true false"), "{out}");
}

#[test]
fn a_float_result_is_compared_by_its_bits() {
    for v in ["0.0", "-0.0", "(0.0 / 0.0)"] {
        check(&format!("fn f(a: f64) -> f64 {{ a * 1.0 }}\nfn main() -> Any {{ f({v}) }}"), &["f", "main"]);
    }
}

#[test]
fn control_flow() {
    let out = check(
        "fn sum(n: i64) -> i64 { let mut s = 0; for i in 0..n { if i % 3 == 0 { continue; } if i > 20 { break; } s += i; } s }
         fn nested(n: i64) -> i64 { let mut s = 0; let mut i = 0;
            while i < n { let mut j = 0; while true { if j > i { break; } s = s + i * j; j = j + 1; } i = i + 1; } s }
         fn early(n: i64) -> i64 { let mut i = 0; while true { if i * i >= n { return i; } i = i + 1; } 0 }
         fn choose(n: i64) -> f64 { let x = if n > 2 { let y = n * 2; y } else if n < 0 { 7 } else { return 0.5; }; x / 4 + 0.25 }
         fn chain(n: i64) -> i64 { if n < 0 { 0 - 1 } else if n == 0 { 0 } else { 1 } }
         fn collatz(n: i64) -> i64 { let mut x = n; let mut c = 0; while x != 1 { x = if x % 2 == 0 { x / 2 } else { 3 * x + 1 }; c = c + 1; } c }
         print(sum(10), sum(100), nested(6), early(50), choose(5), choose(-5), choose(1));
         print(chain(-3), chain(0), chain(3), collatz(27));",
        &["chain", "choose", "collatz", "early", "nested", "sum"],
    );
    assert!(out.contains("-1 0 1 111"), "{out}");
}

#[test]
fn values_that_live_around_a_loop_keep_their_register() {
    // `a` and `k` are read only at the top of the loop, after other values had time to take over.
    check(
        "fn f(n: i64, k: i64) -> i64 {
            let a = n * 7; let mut s = 0; let mut i = 0;
            while i < 5 { s = s + a - k; let t = s * 2; let u = t + i; let v = u - t; s = s + v; i = i + 1; }
            s }
         print(f(3, 4), f(-9, 1));",
        &["f"],
    );
    // Assigned in one branch only; read after the join and in the next iteration.
    check(
        "fn f(n: i64) -> i64 { let mut last = 0; let mut i = 0; let mut s = 0;
            while i < n { if i % 4 == 0 { last = i; } let w = i * 3; s = s + last + w; i = i + 1; } s }
         print(f(0), f(1), f(17));",
        &["f"],
    );
}

#[test]
fn operands_are_read_before_later_operands_change_them() {
    let out = check(
        "fn two(a: i64, b: i64) -> i64 { a * 100 + b }
         fn f(n: i64) -> i64 { let mut x = n; x + if n > 0 { x = 10; x } else { 0 } }
         fn g(n: i64) -> i64 { let mut x = n; two(x, { x = x + 1; x }) }
         fn h(n: i64) -> i64 { let mut a = n; let mut b = 1; let t = a; a = b; b = t; a * 10 + b }
         fn k(n: i64) -> i64 { let mut x = n; x = { x = x * 2; x + 1 }; x }
         print(f(3), g(3), h(3), k(3));",
        &["f", "g", "h", "k", "two"],
    );
    assert!(out.ends_with("13 304 13 7"), "{out}");
    // The target of `&&` is also its operand.
    let out = check(
        "fn and(a: bool) -> bool { let mut x = a; x = !x && x; x }
         fn or(a: bool) -> bool { let mut x = a; x = !x || x; x }
         print(and(true), and(false), or(true), or(false));",
        &["and", "or"],
    );
    assert!(out.ends_with("false false true true"), "{out}");
}

#[test]
fn calls() {
    let out = check(
        "fn fib(n: i64) -> i64 { if n < 2 { n } else { fib(n - 1) + fib(n - 2) } }
         fn even(n: i64) -> bool { if n == 0 { true } else { odd(n - 1) } }
         fn odd(n: i64) -> bool { if n == 0 { false } else { even(n - 1) } }
         fn sub(a: i64, b: i64) -> i64 { a - b }
         fn swap(a: i64, b: i64) -> i64 { if a > 100 { a } else { swap(b * 3, a) } }
         fn deep(a: i64, x: f64) -> f64 { sub(sub(a, 1), sub(2, a)) + x * half(a) }
         fn half(a: i64) -> f64 { return a / 2.0; }
         fn drop(a: i64) -> i64 { sub(a, 1); a }
         print(fib(15), even(501), odd(501), swap(1, 2), deep(9, 0.5), drop(4));",
        &["deep", "drop", "even", "fib", "half", "odd", "sub", "swap"],
    );
    assert!(out.contains("610 false true"), "{out}");
}

#[test]
fn functions_without_parameters_or_values() {
    // `g` and `h` only pass a call on, so they use no register at all.
    let out = check(
        "fn f() -> i64 { 7 }
         fn g() -> i64 { f() }
         fn h() -> i64 { return g(); }
         fn k() -> i64 { h() + g() }
         fn forever() -> i64 { while true { } 0 }
         print(f(), g(), h(), k());",
        &["f", "forever", "g", "h", "k"],
    );
    assert!(out.ends_with("7 7 7 14"), "{out}");
}

#[test]
fn a_call_changes_no_register_of_its_caller() {
    let out = check(
        "fn id(a: i64) -> i64 { a }
         fn unused(a: i64, b: i64, c: i64) -> i64 { a }
         fn late(a: i64, b: i64) -> i64 { id(a) + b }
         fn early(a: i64, b: i64) -> i64 { a + id(b) }
         print(late(3, 40), early(50, 6), unused(7, 8, 9));",
        &["early", "id", "late", "unused"],
    );
    assert!(out.ends_with("43 56 7"), "{out}");
}

#[test]
fn call_depth_is_counted_like_the_interpreter_does() {
    with_deep_stack(|| {
        let f = "fn down(n: i64) -> i64 { if n == 0 { 0 } else { 1 + down(n - 1) } }
                 fn via(n: i64) -> i64 { let r = down(n); return r; }
                 fn outer(s: str, n: i64) -> i64 { let r = via(n); r }";
        for n in [16, 17, 18, 19, 20, 21] {
            for call in ["down", "via", "outer"] {
                let arg = if call == "outer" { "\"\", " } else { "" };
                let out = check_at(&format!("{f}\nprint({call}({arg}{n}));"), &["down", "outer", "via"], 20);
                let extra = ["down", "via", "outer"].iter().position(|c| *c == call).unwrap();
                assert_eq!(out.contains("E8003"), n + 1 + extra > 20, "{call} {n}: {out}");
            }
        }
        // At the real limit, which needs no native stack here.
        let (out, _) = observe(&format!("{f}\nprint(down(9999)); down(10000);"), true, true, 10_000);
        assert!(out.contains("E8003") && out.ends_with("9999"), "{out}");
    });
}

#[test]
fn an_error_leaves_the_executor_usable() {
    let mut exec = MirExecutor::new(42);
    let mut run = |src: &str| exec.exec(&lower_to_mir(&cjc_parser::parse_source(src).0)).map(|v| format!("{v:?}"));
    run("fn f(n: i64) -> i64 { if n == 0 { 1 / n } else { 1 + f(n - 1) } }").unwrap();
    assert!(run("f(5);").unwrap_err().to_string().contains("division by zero"));
    // A new definition replaces the compiled one, also for its callers.
    run("fn g(n: i64) -> i64 { f(n) + 1 }").unwrap();
    assert_eq!(run("fn f(n: i64) -> i64 { n * 2 }\nfn main() -> Any { g(4) }").unwrap(), "Int(9)");
    assert_eq!(run("fn f(n: i64) -> Any { 2.5 }\nfn main() -> Any { f(4) }").unwrap(), "Float(2.5)");
}

#[test]
fn arguments_of_another_type_run_in_the_interpreter() {
    // Annotations are not enforced, except that `f64` refuses a whole number.
    assert!(check("fn f(x: i64) -> i64 { x / 2 }\nprint(f(7.0), f(7));", &["f"]).ends_with("3.5 3"));
    assert!(check("fn f(x: f64) -> f64 { x / 2 }\nprint(f(7.0), f(7));", &["f"]).contains("the whole number 7"));
    check("fn f(x: i64) -> i64 { x }\nprint(f(\"text\"), f([1, 2]), f(1.5));", &["f"]);
    check("fn f(x: i64) -> i64 { x }\nf(1, 2);", &["f"]);
}

#[test]
fn functions_that_do_not_qualify() {
    for src in [
        "let top = 5; fn f(x: i64) -> i64 { x + top }\nprint(f(1));",
        "fn f(x: i64, y: i64 = 2) -> i64 { x + y }\nprint(f(1), f(1, 1));",
        "fn f(...xs: i64) -> i64 { 1 }\nprint(f(1, 2));",
        "@memoize fn f(x: i64) -> i64 { x + 1 }\nprint(f(1), f(1));",
        "@trace fn f(x: i64) -> i64 { x + 1 }\nprint(f(1));",
        // This one can only fail.
        "fn f(x: i64) -> i64 { if x { 1 } else { 2 } }\nf(1);",
        "fn f(x: i64) -> i64 { match x { 1 => 5, _ => 6 } }\nprint(f(1), f(2));",
        "struct P { a: i64 }\nfn f(x: i64) -> Any { let p = P { a: x }; p.a }\nprint(f(1));",
        "fn f(x: i64) -> Any { let a = [x, 2]; a[0] = 9; a }\nprint(f(1));",
        "fn f(x: i64) -> Any { let g = |y: i64| x + y; g(2) }\nprint(f(1));",
        "fn f<T>(x: T) -> T { x }\nprint(f(1));",
    ] {
        let (_, names) = observe(src, false, true, 60);
        assert!(!names.iter().any(|n| n == "f"), "{src}");
        check(src, &names.iter().map(String::as_str).collect::<Vec<_>>());
    }
    // A caller of such a function is compiled, and a call of it goes through the interpreter.
    check(
        "fn a(x: i64) -> i64 { match x { _ => x } } fn b(x: i64) -> i64 { a(x) } fn c(x: i64) -> i64 { b(x) + 1 }
         fn ok(x: i64) -> i64 { x * 2 }
         print(c(ok(2)));",
        &["b", "c", "ok"],
    );
}

/// None of these is a function of numbers only, or its annotations are wrong. Before ADR-0069 they
/// were left to the interpreter.
#[test]
fn functions_that_do_not_keep_to_numbers_are_compiled_too() {
    for src in [
        "fn f(x: Any) -> i64 { 1 }\nprint(f(1));",
        "fn f(x: i64) { x; }\nprint(f(1));",
        "fn f(x: i64) -> i64 { }\nprint(f(1));",
        "fn f(x: i64) -> i64 { let y = 1.0; y }\nprint(f(1));",
        "fn f(x: i64) -> i64 { if x > 0 { 1 } }\nprint(f(1), f(0));",
        "fn f(x: i64) -> i64 { if x > 0 { 1 } else { 1.5 } }\nprint(f(1), f(0));",
        "fn f(x: i64) -> i64 { let mut y = x; if x > 0 { y = 2.5; } y }\nprint(f(1), f(0));",
        "fn f(x: i64) -> i64 { if x > 0 { return 1.5; } 2 }\nprint(f(1), f(0));",
        "fn f(x: i64) -> i64 { let s = \"a\"; if s == \"b\" { 1 } else { x } }\nprint(f(1));",
        "fn f(x: i64) -> f64 { sqrt(4.0) }\nprint(f(1));",
        "fn f(x: i64) -> i64 { print(x); x }\nprint(f(1));",
        "fn f(x: bool) -> bool { x < true }\nf(true);",
        "fn f(x: i64) -> bool { x && true }\nf(1);",
        "fn f(x: f64) -> f64 { x & 1.0 }\nf(1.0);",
        "fn f(x: i64) -> i64 { f(1.5) }\nprint(1);",
        "fn f(x: i64) -> i64 { f(x, x) }\nf(1);",
        "fn f(x: Any) -> Any { x.sum() }\nprint(f(Tensor.ones([3])));",
    ] {
        check(src, &["f"]);
    }
}

#[test]
fn too_many_live_values_fall_back_to_the_interpreter() {
    let lets: String = (0..300).map(|i| format!("let v{i} = n * {i}; ")).collect();
    let sum = (0..300).map(|i| format!("v{i}")).collect::<Vec<_>>().join(" + ");
    check(&format!("fn f(n: i64) -> i64 {{ {lets} {sum} }}\nprint(f(3));"), &[]);

    // It is the number of values: the same function with fewer is compiled.
    let lets: String = (0..200).map(|i| format!("let v{i} = n * {i}; ")).collect();
    let sum = (0..200).map(|i| format!("v{i}")).collect::<Vec<_>>().join(" + ");
    check(&format!("fn f(n: i64) -> i64 {{ {lets} {sum} }}\nprint(f(3));"), &["f"]);
}

/// Escape analysis knows no types, so it takes a computed number for a value on the heap (`Arena`),
/// unless it is assigned or part of the result. That used to keep the whole function in the interpreter.
#[test]
fn a_computed_local_that_is_never_assigned_is_compiled() {
    let arena = |src: &str| {
        let (program, _) = cjc_parser::parse_source(src);
        let mut mir = lower_to_mir(&program);
        cjc_mir::escape::annotate_program(&mut mir);
        format!("{mir:?}").contains("Some(Arena)")
    };
    for (body, ret) in [
        ("let mut s = 0; let mut k = 0; while k < n { let i = k * 3; s = s + i; k = k + 1; } s", "i64"),
        ("let i: i64 = n * 3; let r = i + 1; r", "i64"),
        ("let h = n / 4.0; let r = h * h; r", "f64"),
        ("let big = n > 2; let r = !big || n == 5; r", "bool"),
        ("let a = -n; let b = a * a; let r = b - a; r % 7", "i64"),
        ("let q = 10 / n; let mut r = 1; if q > 2 { r = q; } r", "i64"),
        // Two bindings of one name share a label, and here have different types.
        ("let mut r = 0.5; let x = n + 1; if x > 2 { let x = n * 0.5; r = r + x; } r = r + x; r", "f64"),
    ] {
        let src = format!("fn f(n: i64) -> {ret} {{ {body} }}\nprint(f(3), f(1), f(5));");
        assert!(arena(&src), "not the case this test is about:\n{src}");
        check(&src, &["f"]);
    }
    // The error comes from the same place.
    let out = check("fn f(n: i64) -> i64 { let q = 10 / n; let r = q + 1; r }\nf(0);", &["f"]);
    assert!(out.contains("division by zero"), "{out}");
    // What really lives on the heap.
    for body in ["let s = \"a\" + \"b\"; n", "let a = [n, n]; n", "let t = (n, 1); n"] {
        let src = format!("fn f(n: i64) -> i64 {{ {body} }}\nprint(f(3));");
        assert!(arena(&src), "{src}");
        let tuple = body.contains("(n, 1)");
        assert_eq!(observe(&src, false, true, 60).1.is_empty(), tuple, "{src}");
    }
}

#[test]
fn casts_are_compiled() {
    let out = check(
        "fn f(n: i64) -> f64 { let mut s = 0.0; let mut i = 0;
             while i < n { if (i % 3) as bool { s = s + i as f64; } i = i + (2.9 as i64); } s }
         fn main() -> Any { print((f(9) as i64) as String); f(9) }",
        &["f", "main"],
    );
    assert!(out.ends_with("\n14"), "{out}");
}
