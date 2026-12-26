//! Register code for functions that hold arrays, tensors, strings and values of unknown type: the
//! same bits, errors, output and order of evaluation as the tree interpreter (ADR-0069).

use cjc_mir_exec::{lower_to_mir, MirExecutor};
use cjc_runtime::call_stack::with_deep_stack;

/// What a program returns or fails with, what it prints, and the functions that were compiled.
fn observe(src: &str, optimize: bool, registers: bool, depth: usize) -> (String, Vec<String>, Vec<String>) {
    let (program, diags) = cjc_parser::parse_source(src);
    assert!(!diags.has_errors(), "{}", diags.render_all(src, "<test>"));
    let mut mir = lower_to_mir(&program);
    if optimize {
        mir = cjc_mir::optimize::optimize_program(&mir);
    }
    cjc_mir::escape::annotate_program(&mut mir);
    let mut exec = MirExecutor::new(42);
    exec.set_max_call_depth(depth);
    exec.set_register_code(registers);
    let result = match exec.exec(&mir) {
        Ok(v) => format!("{v:?}"),
        Err(e) => format!("error: {e}"),
    };
    let compiled = exec.compiled_functions().map(String::from).collect();
    (result, exec.output, compiled)
}

/// Compare with the interpreter; `compiled` are the functions that must qualify. Returns the
/// output, and the error if there is one.
#[track_caller]
fn check_at(src: &str, compiled: &[&str], depth: usize) -> Vec<String> {
    let mut seen = Vec::new();
    for optimize in [false, true] {
        let (want, output, _) = observe(src, optimize, false, depth);
        let (got, got_output, names) = observe(src, optimize, true, depth);
        assert_eq!((&got, &got_output), (&want, &output), "optimize: {optimize}\n{src}");
        for f in compiled {
            assert!(names.iter().any(|n| n == f), "`{f}` was not compiled, optimize: {optimize}\n{src}");
        }
        seen = output;
        seen.extend(want.starts_with("error").then_some(want));
    }
    seen
}

#[track_caller]
fn check(src: &str, compiled: &[&str]) -> Vec<String> {
    check_at(src, compiled, 60)
}

/// Each needs one thing to be right: the order of evaluation, an error and what is printed before
/// it, sharing, `NA`, calls of all kinds. `f` is always compiled, except where it is decorated.
const CASES: &[(&str, &str)] = &[
    (
        "alias",
        r#"fn f(a: Any) -> Any { let b = a; b = array_push(b, 1); b = array_push(b, 2); return [a, b]; }
           let x = [9]; print(f(x)); print(x);"#,
    ),
    (
        "self_push",
        r#"fn f() -> Any { let a = [1]; a = array_push(a, a); a = array_push(a, len(a)); return a; }
           print(f());"#,
    ),
    (
        "push_other",
        r#"fn f() -> Any { let a = [1]; let b = array_push(a, 2); a = array_push(b, 3); return [a, b]; }
           print(f());"#,
    ),
    (
        "push_err",
        r#"fn f(a: Any) -> Any { a = array_push(a, 1); return a; }
           print(f(3));"#,
    ),
    (
        "order",
        r#"fn g(s: String) -> i64 { print(s); return len(s); }
           fn f(a: Any) -> Any { return a[g("i")] + a[g("jj")] * g("kkk"); }
           print(f([1, 2, 3]));"#,
    ),
    (
        "order_assign",
        r#"fn f(a: Any) -> Any { let x = a[0]; let y = x + (if true { x = 5; x } else { 0 }) + x; return y; }
           print(f([1]));"#,
    ),
    (
        "oob",
        r#"fn f(a: Any, i: i64) -> Any { print("before"); return a[i]; }
           print(f([1,2], 1)); f([1,2], 2);"#,
    ),
    (
        "neg",
        r#"fn f(a: Any, i: i64) -> Any { return a[i]; }
           f([1,2], -1);"#,
    ),
    (
        "tneg",
        r#"fn f(a: Any, i: i64) -> Any { return a[i]; }
           print(f(Tensor.ones([3]), 2)); f(Tensor.ones([3]), -1);"#,
    ),
    (
        "t2d",
        r#"fn f(a: Any) -> Any { return a[0]; }
           f(Tensor.ones([2, 2]));"#,
    ),
    (
        "multi",
        r#"fn f(a: Any) -> Any { return a[1, 1] + a[0, 1]; }
           print(f(Tensor.ones([2, 2]))); f([1]);"#,
    ),
    (
        "multi_oob",
        r#"fn f(a: Any) -> Any { return a[1, 2]; }
           f(Tensor.ones([2, 2]));"#,
    ),
    (
        "badindex",
        r#"fn f(a: Any, i: Any) -> Any { return a[i]; }
           f([1], 1.0);"#,
    ),
    (
        "badobj",
        r#"fn f(a: Any, i: Any) -> Any { return a[i]; }
           f("abc", 1);"#,
    ),
    (
        "na_cond",
        r#"fn f(x: Any) -> Any { if x < 1 { return 1; } return 2; }
           print(f(0)); f(NA);"#,
    ),
    (
        "na_while",
        r#"fn f(x: Any) -> Any { while x < 1 { x = x + 1; } return x; }
           print(f(-3)); f(NA);"#,
    ),
    (
        "na_eq",
        r#"fn f(x: Any) -> Any { return [x == 1, x != 1, x + 1, -1.0 * x]; }
           print(f(NA)); print(f(1)); print(f(2.5));"#,
    ),
    (
        "wrong_arg",
        r#"fn f(x: i64, a: Any) -> Any { return a[0] + x; }
           print(f(1.5, [2])); print(f(1, [2])); f("s", [2]);"#,
    ),
    (
        "arity",
        r#"fn f(x: i64, a: Any) -> Any { return a[0] + x; }
           f(1);"#,
    ),
    (
        "str",
        r#"fn f(s: Any) -> Any { let r = ""; let i = 0; while i < 3 { r = r + s; i = i + 1; } return r; }
           print(f("ab")); f(1);"#,
    ),
    (
        "div0",
        r#"fn f(a: Any) -> Any { return a[0] / a[1]; }
           print(f([1, 2])); print(f([1.0, 0.0])); f([1, 0]);"#,
    ),
    (
        "mod0",
        r#"fn f(a: Any) -> Any { return a[0] % a[1]; }
           f([1, 0]);"#,
    ),
    (
        "deep",
        r#"fn f(a: Any, n: i64) -> Any { if n == 0 { return a[0]; } return 1 + f(a, n - 1); }
           print(f([5], 9000));"#,
    ),
    (
        "too_deep",
        r#"fn f(a: Any, n: i64) -> Any { return 1 + f(a, n + 1); }
           f([5], 0);"#,
    ),
    (
        "tail",
        r#"fn f(a: Any, n: i64) -> Any { if n == 0 { return a; } return f(array_push(a, n), n - 1); }
           print(len(f([], 3000)));
           fn g(a: Any, n: i64) -> Any { if n == 0 { a[0] } else { g(a, n - 1) } }
           print(g([7], 200000));"#,
    ),
    (
        "mutual",
        r#"fn e(a: Any, n: i64) -> Any { if n == 0 { return a[0]; } return o(a, n - 1); }
           fn o(a: Any, n: i64) -> Any { if n == 0 { return a[1]; } return e(a, n - 1); }
           print(e([1, 2], 100001));"#,
    ),
    (
        "void",
        r#"fn f(a: Any) -> Any { if a[0] > 1 { 5 } }
           print(f([2])); print(f([0]));
           fn g(a: Any) { print(a); }
           print(g([1]));"#,
    ),
    (
        "void_let",
        r#"fn h(c: bool) -> Any { if c { 1 } }
           fn f(a: Any) -> Any { let r = h(a[0]); return r; }
           print(f([true])); print(f([false])); "#,
    ),
    (
        "nested",
        r#"fn f(m: Any) -> Any { let s = 0.0; let i = 0; while i < len(m) { let r = m[i]; let j = 0; while j < len(r) { s = s + r[j]; j = j + 1; } i = i + 1; } return s; }
           print(f([[1.5, 2.0], [3], []]));"#,
    ),
    (
        "breaks",
        r#"fn f(a: Any) -> Any { let i = 0; let s = 0; while true { i = i + 1; if i > len(a) { break; } if a[i - 1] % 2 == 0 { continue; } s = s + a[i - 1]; } return s; }
           print(f([1, 2, 3, 4, 5]));"#,
    ),
    (
        "shadow",
        r#"fn tanh(x: f64) -> f64 { return x + 1.0; }
           fn len(a: Any) -> Any { return "mine"; }
           fn f(a: Any) -> Any { return [tanh(a[0]), len(a)]; }
           print(f([0.5]));"#,
    ),
    (
        "global_fn",
        r#"let h = |x: i64| x * 3;
           fn f(a: Any) -> Any { return h(a[0]); }
           print(f([2]));"#,
    ),
    (
        "tensor",
        r#"fn f(a: Any, b: Tensor) -> Any { let c = a * b + a; let d = c; c = c - 1.0; return [c, d, -c, b]; }
           print(f(Tensor.ones([2]), Tensor.from_vec([2.0, 3.0], [2])));"#,
    ),
    (
        "tensor_err",
        r#"fn f(a: Any, b: Tensor) -> Any { return a + b; }
           f(Tensor.ones([2]), Tensor.ones([3]));"#,
    ),
    (
        "map",
        r#"fn f(m: Any) -> Any { let k = m; Map.insert(k, "a", 1); return Map.get(m, "a"); }
           let m = Map.new(); print(f(m));"#,
    ),
    (
        "reassign_param",
        r#"fn f(x: i64, a: Any) -> Any { x = a[0]; return x; }
           print(f(1, ["now a string"]));"#,
    ),
    (
        "builtin_err",
        r#"fn f(a: Any) -> Any { return tanh(a[0]); }
           print(f([1])); f(["x"]);"#,
    ),
    (
        "builtin_arity",
        r#"fn f(a: Any) -> Any { return max(a[0]); }
           f([1]);"#,
    ),
    (
        "nan",
        r#"fn f(a: Any) -> Any { return [a[0] < a[1], a[0] >= a[1], a[0] == a[0], min(a[0], a[1]), max(a[0], a[1])]; }
           print(f([0.0 / 0.0, 1.0])); print(f([-0.0, 0.0]));"#,
    ),
    (
        "undefined",
        r#"fn f(a: Any) -> Any { return nosuch(a[0]); }
           f([1]);"#,
    ),
    (
        "argassign",
        r#"fn g(a: Any, b: Any) -> Any { return [a, b]; }
           fn f(a: Any) -> Any { let x = a[0]; return g(x, if true { x = 2; x } else { 3 }); }
           print(f([1]));"#,
    ),
    (
        "traced",
        r#"@trace
           fn f(a: Any) -> Any { return g(a, 2); }
           fn g(a: Any, n: i64) -> Any { return a[0] + n; }
           print(f([1]));"#,
    ),
    (
        "memo",
        r#"@memoize
           fn f(a: Any) -> Any { return g(a, 2); }
           fn g(a: Any, n: i64) -> Any { print("g"); return a[0] + n; }
           print(f([1])); print(f([1]));"#,
    ),
    (
        "push_assign",
        r#"fn f() -> Any { let a = [1]; a = array_push(a, if true { a = [7, 8]; 5 } else { 6 }); return a; }
           print(f());"#,
    ),
    (
        "rng",
        r#"fn f(n: i64) -> Any { let a = Tensor.randn([n]); let b = Tensor.randn([n]); return a[0] + b[n - 1]; }
           print(f(4)); print(f(4));"#,
    ),
];

#[test]
fn edge_cases() {
    with_deep_stack(|| {
        for (name, src) in CASES {
            let compiled: &[&str] = match *name {
                "traced" | "memo" => &["g"],
                "mutual" => &["e", "o"],
                _ => &["f"],
            };
            check_at(src, compiled, 10_000);
        }
    });
}

#[test]
fn a_tail_call_inside_a_direct_call_returns_to_its_caller() {
    // `outer` calls `mid` directly. `mid` ends in a call of `slow`, which only the interpreter
    // can run: its result belongs to `mid`, not to `outer`.
    let src = "fn slow(n: i64) -> i64 { match n { 0 => 100, _ => mid(n - 1) } }
         fn mid(n: i64) -> i64 { return slow(n); }
         fn outer(n: i64) -> i64 { let r = mid(n); r + 1 }
         fn text(n: i64) -> Any { if n > 0 { return \"s\"; } return mid(n); }
         fn both(n: i64) -> Any { let r = text(n); [r, n] }
         print(outer(0), outer(7), both(1), both(0));";
    assert_eq!(check(src, &["both", "mid", "outer", "text"]), ["101 101 [s, 1] [100, 0]"]);
    // Such a chain takes no more of the stack, and is not counted as nested.
    let long = src.replace("outer(7)", "outer(5000)");
    assert_eq!(check(&long, &["mid", "outer"]), ["101 101 [s, 1] [100, 0]"]);
}

#[test]
fn nested_calls_are_counted_across_both_kinds_of_code() {
    // `down` is compiled, `step` is not, so they call each other through the interpreter.
    let src = "fn step(n: i64) -> i64 { match n { 0 => 0, _ => 1 + down(n - 1) } }
         fn down(n: i64) -> i64 { let r = step(n); r + 1 }
         print(down(N));";
    for n in 0..14 {
        let out = check_at(&src.replace('N', &n.to_string()), &["down"], 20);
        assert_eq!(out[0].contains("E8003"), 2 * n + 2 > 20, "{n}: {out:?}");
    }
    // `rec` ends in a tail call of `slow`, which takes its place, and then nests further.
    let deep = "fn slow(m: Any) -> i64 { match m { 0 => 0, _ => 1 + slow(m - 1) } }
         fn rec(n: i64, m: Any) -> i64 { if n == 0 { return slow(m); } let r = rec(n - 1, m); r + 1 }
         print(rec(9, M));";
    for m in 5..15 {
        let out = check_at(&deep.replace('M', &m.to_string()), &["rec"], 20);
        assert_eq!(out[0].contains("E8003"), 10 + m > 20, "{m}: {out:?}");
    }
    // After an error the count starts again.
    let mut exec = MirExecutor::new(42);
    exec.set_max_call_depth(20);
    let mut run = |src: &str| exec.exec(&lower_to_mir(&cjc_parser::parse_source(src).0)).map(|v| format!("{v:?}"));
    assert!(run(&src.replace('N', "50")).is_err());
    assert_eq!(run("fn main() -> Any { down(8) }").unwrap(), "Int(17)");
}

#[test]
fn windows_of_values_do_not_mix() {
    // `num` holds no value, so it opens no window: the values of `f` must survive what `num` calls.
    let src = "fn val(n: i64) -> i64 { let a = [n, n + 1]; let b = array_push(a, 7); len(b) + n }
         fn num(n: i64) -> i64 { let r = val(n); r * 2 }
         fn swap(n: i64) -> i64 { if n > 3 { return val(n); } return swap(n + 1); }
         fn f(n: i64) -> Any { let keep = [\"k\", n]; let x = num(n) + swap(n); [keep, x, [n], num(x)] }
         fn g(n: i64) -> Any { let s = \"\"; for i in 0..n { let t = f(i); s = s + \"x\"; if num(i) > 8 { s = s + \"y\"; } } s }
         print(f(1), f(5), g(6));";
    let out = check(src, &["f", "g", "num", "swap", "val"]);
    assert_eq!(out, ["[[k, 1], 15, [1], 36] [[k, 5], 24, [5], 54] xxxyxyxyxy"], "{out:?}");
}

#[test]
fn an_array_is_shared_no_longer_than_needed() {
    // Each of these leaves a second handle on `a` in a temporary, if that is not cleared. Then
    // every push copies the array: 150,000 pushes would move 90 GB.
    let src = "fn id(a: Any) -> Any { a }
         fn f(n: i64) -> i64 { let a = []; let i = 0; let s = 0;
            while i < n {
                a = array_push(a, i);
                id(a); s = s + id(a)[0]; if id(a)[i] < 0 { s = 5; }
                i = i + 1;
            }
            len(a) + s }
         print(f(150000));";
    let (_, output, compiled) = observe(src, false, true, 60);
    assert_eq!(output, ["150000"]);
    assert_eq!(compiled, ["f", "id"]);
    // Dropped inside a larger expression, so that the next statement does not use its register.
    let src = "fn id(a: Any) -> Any { a }
         fn f(n: i64) -> i64 { let a = []; let i = 0;
            while i < n { a = array_push(a, i); let k = [i, i][if i >= 0 { id(a); 1 } else { 0 }]; i = i + 1; }
            len(a) }
         print(f(150000));";
    let (_, output, compiled) = observe(src, false, true, 60);
    assert_eq!(output, ["150000"]);
    assert_eq!(compiled, ["f", "id"]);
}

/// Every builtin that the interpreter runs in place (ADR-0048), under each of its names. That they
/// do not copy the array is tested in `small_allocations.rs`.
#[test]
fn builtins_that_reuse_an_array() {
    for name in cjc_runtime::builtins::OWNED_ARG_BUILTINS {
        let (call, n) = match *name {
            "array_push" | "push" => (format!("{name}(a, i)"), 100),
            // A pop gives a pair, so it can be repeated once only.
            "array_pop" => ("array_pop(a)".to_string(), 1),
            _ => (format!("{name}(a)"), 21),
        };
        let build = "let a = []; let k = 0; while k < 20000 { a = array_push(a, k); k = k + 1; }";
        let src = format!(
            "fn f(n: i64) -> Any {{ {build} let b = a; let i = 0; while i < n {{ a = {call}; i = i + 1; }} [len(b), b[0], a] }}
             fn g(a: Any) -> Any {{ a = {call}; a }}
             fn h(a: Any) -> Any {{ let c = a; a = {call}; [a, c] }}
             let i = 5; let r = f({n}); print(r[0], r[1]); print(h([1, 2]));"
        )
        .replace("fn g(a: Any)", "fn g(i: i64, a: Any)")
        .replace("fn h(a: Any)", "fn h(i: i64, a: Any)")
        .replace("h([1, 2])", "h(5, [1, 2]), g(5, [3, 4])");
        let out = check(&src, &["f", "g", "h"]);
        assert_eq!(out[0], "20000 0", "{name}");
        assert!(out[1].contains(", [1, 2]]"), "the other handle changed: {name} {out:?}");
        let out = check(&format!("{}\ng(5, 1);", src.split("let i = 5;").next().unwrap()), &["g"]);
        assert!(out[0].starts_with("error"), "{name} {out:?}");
        let _ = check(&format!("{}\ng(5, []);", src.split("let i = 5;").next().unwrap()), &["g"]);
    }
    // The array twice, and the wrong number of arguments.
    check("fn f(a: Any) -> Any { a = push(a, a); a = array_push(a, a); a }\nprint(f([1]));", &["f"]);
    check("fn f(a: Any) -> Any { print(1); a = push(a); a }\nf([1]);", &["f"]);
}

#[test]
fn a_variable_of_an_earlier_run_can_change_its_type() {
    let mut exec = MirExecutor::new(42);
    let mut run = |src: &str| exec.exec(&lower_to_mir(&cjc_parser::parse_source(src).0)).map(|v| format!("{v:?}"));
    // `read` always gives an `Int` as far as this program shows; so does `size`.
    run("let mut top = 1;
         fn read() -> Any { match 0 { _ => top } }
         fn size(a: Any) -> Any { let n = len(a); n }
         fn f() -> Any { let x = read(); let y = x; [y, size([1])] }")
    .unwrap();
    assert_eq!(run("fn main() -> Any { f() }").unwrap(), "Array([Int(1), Int(1)])");
    run("top = \"text\";").unwrap();
    assert_eq!(run("fn main() -> Any { f() }").unwrap(), "Array([String(\"text\"), Int(1)])");
    // An assignment that never runs says nothing about the value that is there.
    let src = "if len([1]) > 5 { top = 2; }\nfn main() -> Any { f() }";
    assert_eq!(run(src).unwrap(), "Array([String(\"text\"), Int(1)])");
    run("fn len(a: Any) -> Any { 0.5 }").unwrap();
    assert_eq!(run("fn main() -> Any { f() }").unwrap(), "Array([String(\"text\"), Float(0.5)])");
}

#[test]
fn a_direct_call_only_where_the_arguments_are_certain() {
    // `half` must run in the interpreter for an integer: `7 / 2` is 3. The types of `a[i]` and of
    // what `Any` receives are known only at run time.
    let out = check(
        "fn half(x: f64) -> f64 { x / 2 }
         fn any(x: Any) -> Any { x }
         fn f(a: Any) -> Any { [half(7.0), half(7), half(a[0]), half(a[1]), any(7), any(a), half(len(a))] }
         fn g(x: f64) -> f64 { x = x + 1; half(x) }
         print(f([7, 7.0]), g(6.0), g(6));",
        &["any", "f", "g", "half"],
    );
    assert_eq!(out, ["[3.5, 3, 3, 3.5, 7, [7, 7], 1] 3.5 3"], "{out:?}");
    // The wrong number of arguments is an error when the call runs, not before.
    let out = check("fn h(x: Any) -> Any { x }\nfn f(n: i64) -> Any { print(n); if n > 1 { h(n, n) } else { h(n) } }\nprint(f(1)); f(2);", &["f", "h"]);
    assert!(out[2] == "2" && out[3].contains("expects 1 arguments, got 2"), "{out:?}");
}

#[test]
fn only_values_count_against_the_limit_on_values() {
    // 300 numbers, never more than a few in use, and an array.
    let lets: String = (0..300).map(|i| format!("let v{i} = n + {i}; s = s + v{i}; ")).collect();
    check(&format!("fn f(n: i64) -> Any {{ let a = [n]; let s = 0; {lets} [s, a] }}\nprint(f(3));"), &["f"]);
    // 300 arrays: that function stays in the interpreter, and gives the same.
    let lets: String = (0..300).map(|i| format!("let v{i} = [n]; ")).collect();
    let src = format!("fn f(n: i64) -> Any {{ {lets} v299[0] + v0[0] }}\nprint(f(3));");
    assert_eq!(check(&src, &[]), ["6"]);
    assert!(observe(&src, false, true, 60).2.is_empty());
}
