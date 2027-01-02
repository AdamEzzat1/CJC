//! MIR types step 2 (`docs/program/MIR-TYPES-DESIGN.md`): the kinds that `cjc_mir::kinds` infers,
//! compared with real values.

use std::rc::Rc;

use cjc_mir::kinds::{self, Kind};
use cjc_mir::optimize::{optimize_program, DEFAULT_PASS_SEQUENCE};
use cjc_mir::{MirExpr, MirProgram};
use cjc_mir_exec::kind_check::{self, KindReport};
use cjc_mir_exec::lower_to_mir;
use cjc_runtime::{Tensor, Value};
use cjc_types::builtin_kinds::{builtin_result, BUILTIN_RETURNS};

fn parse(src: &str) -> cjc_ast::Program {
    let (program, diags) = cjc_parser::parse_source(src);
    assert!(!diags.has_errors(), "{}", diags.render_all(src, "<test>"));
    program
}

/// Run `src` plain and after each optimizer, and compare every kind.
#[track_caller]
fn compare(src: &str) -> KindReport {
    let program = parse(src);
    let mut total = KindReport::default();
    for passes in [&[][..], DEFAULT_PASS_SEQUENCE, &["egraph"]] {
        let (result, report) = kind_check::run(&program, 42, passes);
        result.unwrap_or_else(|e| panic!("{passes:?}: {e}\n{src}"));
        assert_eq!(report.wrong, [0; 3], "{passes:?}\n{:#?}\n{src}", report.examples);
        total.add(report);
    }
    total
}

/// The kinds of a function's slots: alone, for every call, and for calls that match the annotations.
fn slots(src: &str, function: &str) -> [Vec<Kind>; 3] {
    let mir = lower_to_mir(&parse(src));
    let f = mir.functions.iter().find(|f| f.name == function).unwrap();
    let whole = &kinds::of_program(&mir).functions[function];
    [&kinds::of_function(f), &whole.unchecked, &whole.checked].map(|s| (0..f.local_count).map(|i| s.get(i)).collect())
}

// ----- builtins ---------------------------------------------------------------------------

fn kind_of(v: &Value) -> Kind {
    match v {
        Value::Int(_) => Kind::Int,
        Value::Float(_) => Kind::Float,
        Value::Bool(_) => Kind::Bool,
        Value::String(_) => Kind::Str,
        Value::Tensor(_) => Kind::Tensor,
        Value::Array(_) => Kind::Array,
        _ => Kind::Unknown,
    }
}

fn samples() -> Vec<Value> {
    let array = |v: Vec<Value>| Value::Array(Rc::new(v));
    let tensor = |d: Vec<f64>, s: &[usize]| Value::Tensor(Tensor::from_vec(d, s).unwrap());
    vec![
        Value::Int(2),
        Value::Int(0),
        Value::Int(-3),
        Value::Float(1.5),
        Value::Float(-0.0),
        Value::Float(f64::NAN),
        Value::Bool(true),
        Value::String(Rc::new("ab".into())),
        Value::Na,
        Value::Void,
        Value::U8(7),
        array(vec![]),
        array(vec![Value::Int(2)]),
        array(vec![Value::Float(1.0), Value::Float(2.0)]),
        array(vec![Value::Float(1.0), Value::Na]),
        Value::Tuple(Rc::new(vec![Value::Int(1)])),
        tensor(vec![1.0, 2.0], &[2]),
        tensor(vec![1.0, 2.0, 3.0, 4.0], &[2, 2]),
    ]
}

/// Every builtin in the table, with every combination of up to three sample values.
#[test]
fn builtins_return_what_the_table_says() {
    let samples = samples();
    for (name, _) in BUILTIN_RETURNS {
        let mut values = 0;
        let mut call = |args: &[Value]| {
            // Some builtins panic on arguments that make no sense, such as a huge shape.
            let run = std::panic::AssertUnwindSafe(|| cjc_runtime::builtins::dispatch_builtin(name, args));
            let Ok(Ok(result)) = std::panic::catch_unwind(run) else { return };
            let result = result.unwrap_or_else(|| panic!("`{name}` is not a shared builtin"));
            let args: Vec<Kind> = args.iter().map(kind_of).collect();
            let said = builtin_result(name, &args);
            assert!(said == kind_of(&result), "{name}({args:?}) is {}, table: {said:?}", result.type_name());
            // Knowing less about the arguments must not give another answer.
            for i in 0..args.len() {
                let mut less = args.clone();
                less[i] = Kind::Unknown;
                let said = builtin_result(name, &less);
                assert!(said == Kind::Unknown || said == kind_of(&result), "{name}({less:?})");
            }
            values += 1;
        };
        for a in &samples {
            call(&[a.clone()]);
            for b in &samples {
                call(&[a.clone(), b.clone()]);
                for c in &samples {
                    call(&[a.clone(), b.clone(), c.clone()]);
                }
            }
        }
        assert!(values > 0, "no combination of samples is accepted by `{name}`");
    }
}

#[test]
fn the_builtin_table_is_sorted() {
    assert!(BUILTIN_RETURNS.windows(2).all(|w| w[0].0 < w[1].0));
    assert_eq!(builtin_result("no_such_builtin", &[]), Kind::Unknown);
}

// ----- operators --------------------------------------------------------------------------

/// Every operator on every pair of values, `NA` among them, with both operands known, one known,
/// and none known.
#[test]
fn operators_give_the_kind_that_is_inferred() {
    let operands = ["3", "0", "2.5", "true", "\"a\"", "NA", "[1, 2]", "Tensor.ones([2])", "(1, 2)"];
    let ops = ["+", "-", "*", "/", "%", "**", "==", "!=", "<", ">", "<=", ">=", "&&", "||", "&", "|", "^", "<<", ">>"];
    let mut values = 0;
    let mut try_one = |body: String| {
        let src = format!("fn id(v: Any) -> Any {{ v }}\nfn f() -> Any {{ {body} }}\nf();");
        let (result, report) = kind_check::run(&parse(&src), 42, &[]);
        assert_eq!(report.wrong, [0; 3], "{:#?}\n{src}", report.examples);
        values += u32::from(result.is_ok());
    };
    for a in operands {
        for op in ["-", "!", "~"] {
            try_one(format!("let a = {a}; {op}a"));
            try_one(format!("let a = id({a}); {op}a"));
        }
        for b in operands {
            for op in ops {
                try_one(format!("let a = {a}; let b = {b}; a {op} b"));
                try_one(format!("let a = id({a}); let b = {b}; a {op} b"));
                try_one(format!("let a = {a}; let b = id({b}); a {op} b"));
            }
        }
    }
    assert!(values > 500, "only {values} programs ran to a value");
}

// ----- variables --------------------------------------------------------------------------

#[test]
fn a_variable_has_the_kind_of_everything_stored_in_it() {
    use Kind::*;
    let src = "fn f(n: i64) -> Any {
        let i = 1; let mut x = 0.5; let mut m = 1; let s = \"a\"; let t = Tensor.ones([2]);
        let u = i * 2; let big = u > 1; let half = u * x; let p = n + 1;
        while m < 3 { m = m + 1; x = x * 2.0; }
        let mut two = 1; if big { two = \"now a string\"; }
        let r = len(s); let e = t[0];
        r
    }
    f(3);";
    let [alone, unchecked, checked] = slots(src, "f");
    //                   n        i    x      m    s    t        u    big   half   p        two      r        e
    assert_eq!(alone, [Unknown, Int, Float, Int, Str, Unknown, Int, Bool, Float, Unknown, Unknown, Unknown, Unknown]);
    assert_eq!(unchecked, [Unknown, Int, Float, Int, Str, Tensor, Int, Bool, Float, Unknown, Unknown, Int, Float]);
    assert_eq!(checked, [Int, Int, Float, Int, Str, Tensor, Int, Bool, Float, Int, Unknown, Int, Float]);
    assert!(compare(src).checks.iter().all(|&c| c > 0));
}

/// An assignment counts wherever it is written.
#[test]
fn hidden_assignments_are_found() {
    for hidden in [
        "x = \"s\";",
        "if true { x = \"s\"; }",
        "if false { 1; } else { x = \"s\"; }",
        "let k = if true { x = \"s\"; 1 } else { 2 };",
        "let mut i = 0; while i < 1 { x = \"s\"; i = i + 1; }",
        "match 1 { 1 => { x = \"s\"; }, _ => { 0; } };",
        "print(if true { x = \"s\"; 1 } else { 2 });",
        "let a = [if true { x = \"s\"; 1 } else { 2 }];",
        "let a = (if true { x = \"s\"; 1 } else { 2 }, 3);",
        "let a = -(if true { x = \"s\"; 1 } else { 2 });",
        "for i in 0..1 { x = \"s\"; }",
    ] {
        let src = format!("fn f() -> Any {{ let mut x = 1; {hidden}\n x }}\nprint(f());");
        for s in slots(&src, "f") {
            assert_eq!(s[0], Kind::Unknown, "{src}");
        }
        compare(&src);
    }
}

#[test]
fn a_pattern_variable_is_unknown() {
    let src = "fn f(v: Any) -> Any { match v { (a, b) => a, w => w } }
        print(f((1, \"x\"))); print(f(2.5)); print(f(\"s\"));";
    assert!(slots(src, "f").iter().all(|s| s.iter().all(|&k| k == Kind::Unknown)));
    compare(src);
}

// ----- calls ------------------------------------------------------------------------------

/// `checked` is only true for calls that match the annotations. Nothing stops the other calls.
#[test]
fn an_annotation_is_not_believed() {
    let src = "fn twice(n: i64) -> Any { let d = n + n; d }
        fn call(v: Any) -> Any { let r = twice(v); r }
        fn good() -> Any { let r = twice(4); r }
        print(twice(2)); print(call(\"a\")); print(call(1.5)); print(good());";
    let [_, unchecked, checked] = slots(src, "twice");
    assert_eq!((unchecked[1], checked[1]), (Kind::Unknown, Kind::Int));
    assert_eq!(slots(src, "call")[2][1], Kind::Unknown, "`v` may be anything");
    assert_eq!(slots(src, "good")[1][0], Kind::Unknown);
    assert_eq!(slots(src, "good")[2][0], Kind::Int);
    let report = compare(src);
    assert_eq!(report.calls_off_annotation, 6, "two calls, three times");
}

/// A call that does not match the annotations assigns a global.
#[test]
fn a_global_is_never_checked() {
    let src = "let mut g = 1;
        fn set(v: i64) { g = v; }
        fn read() -> Any { let r = g; r }
        set(3); print(read()); set(\"s\"); print(read());";
    assert!(slots(src, "read").iter().all(|s| s[0] == Kind::Unknown));
    compare(src);
}

#[test]
fn a_function_or_variable_hides_a_builtin() {
    let src = "fn sqrt(x: Any) -> Any { \"mine\" }
        fn f() -> Any { let r = sqrt(4.0); r }
        let floor = |x: f64| \"mine too\";
        fn g() -> Any { let r = floor(1.5); r }
        print(f()); print(floor(1.5));";
    assert_eq!(slots(src, "f")[1][0], Kind::Str);
    assert_eq!(slots(src, "g")[1][0], Kind::Unknown);
    compare(src);
}

/// Without `else`, the value is `Void` when the condition is false.
#[test]
fn an_if_without_else_may_have_no_value() {
    let src = "fn f(c: bool) -> Any { if c { 1 } }
        fn g(c: bool) -> Any { let r = f(c); r }
        print(g(true)); g(false);";
    assert!(slots(src, "g")[1..].iter().all(|s| s[1] == Kind::Unknown));
    compare(src);
}

#[test]
fn recursion_defaults_and_variadics() {
    let report = compare(
        "fn fact(n: i64) -> i64 { if n <= 1 { return 1; } let r = n * fact(n - 1); r }
        fn even(n: i64) -> Any { if n == 0 { return true; } odd(n - 1) }
        fn odd(n: i64) -> Any { if n == 0 { return false; } even(n - 1) }
        fn dflt(x: f64, k: i64 = 3) -> Any { let y = x * k; y }
        fn many(...xs: i64) -> Any { let n = len(xs); n }
        fn make(k: i64) -> Any { |x: i64| x * k }
        fn use_it() -> Any { let h = make(3); let r = h(5); r }
        print(fact(10)); print(even(7)); print(dflt(1.5)); print(dflt(2.0, 2.5)); print(many()); print(many(1.0, 2));
        print(use_it());",
    );
    assert!(report.calls_off_annotation > 0);
}

// ----- the rewrites -----------------------------------------------------------------------

fn multiplications(mir: &MirProgram, function: &str) -> usize {
    let mut n = 0;
    let f = mir.functions.iter().find(|f| f.name == function).unwrap();
    kinds::for_each_expr(f, &mut |e: &MirExpr| {
        n += usize::from(matches!(e.kind, cjc_mir::MirExprKind::Binary { op: cjc_ast::BinOp::Mul, .. }));
    });
    n
}

/// `i * 1` is `i` for a number, but an error for a string. A parameter may be a string.
#[test]
fn a_rewrite_needs_a_proof_and_not_an_annotation() {
    let src = |v: &str| format!("fn f(p: i64) -> Any {{ let mut i = 3; while i < 5 {{ i = i + 1; }} {v} * 1 }}\nf(3);");
    for (v, left) in [("i", 0), ("p", 1)] {
        let mir = optimize_program(&lower_to_mir(&parse(&src(v))));
        assert_eq!(multiplications(&mir, "f"), left, "{v}");
    }
    for passes in [DEFAULT_PASS_SEQUENCE, &["egraph"]] {
        let bad = parse("fn f(p: i64) -> Any { p * 1 }\nprint(f(\"a\"));");
        let error = kind_check::run(&bad, 42, passes).0.unwrap_err().to_string();
        assert!(error.contains("cannot apply `*`"), "{error}");
    }
}

/// Every rule, on a variable of every kind. `-1.5 * 0` is `-0.0`, not `0`.
#[test]
fn rewrites_on_variables_keep_the_result() {
    let mut changed = 0;
    for v in ["3", "0", "-1.5", "0.0", "-0.0", "1.0 / 0.0", "true", "\"a\"", "NA", "Tensor.ones([2])"] {
        for e in [
            "v * 0", "0 * v", "v * 1", "1 * v", "v * 2", "v + 0", "0 + v", "v - 0", "v / 1", "v * 1.0", "1.0 * v",
            "v * 0.0", "v + 0.0", "v - 0.0", "v / 1.0", "-(-v)", "!(!v)", "true && v", "v && true", "false || v",
            "v || false", "v && false", "v || true", "(v - v) * 0", "(v == 1) || false",
        ] {
            let program = parse(&format!("fn f() -> Any {{ let v = {v}; {e} }}\nprint(f());"));
            let run = |passes: &[&str]| {
                let mut exec = cjc_mir_exec::MirExecutor::new(42);
                let mir = lower_to_mir(&program);
                let passes: Vec<String> = passes.iter().map(|p| p.to_string()).collect();
                let mut out = mir.clone();
                for f in &mut out.functions {
                    *f = cjc_mir::optimize::optimize_function_with_passes(f, &passes);
                }
                let result = exec.exec(&out).map(|_| exec.output.clone()).map_err(|e| e.to_string());
                (format!("{result:?}"), format!("{:?}", out.functions))
            };
            let (plain, before) = run(&[]);
            for passes in [&["strength_reduce"][..], &["egraph"]] {
                let (result, after) = run(passes);
                assert_eq!(result, plain, "{passes:?}: v = {v}, {e}");
                changed += usize::from(before != after);
            }
        }
    }
    assert!(changed > 100, "only {changed} functions were rewritten");
}

// ----- lambdas ----------------------------------------------------------------------------

/// The output of `src` in `cjc-eval`, and in `cjc-mir-exec` with and without the optimizer.
#[track_caller]
fn all_print(src: &str, want: &[&str]) {
    let program = parse(src);
    let mut eval = cjc_eval::Interpreter::new(42);
    eval.exec(&program).unwrap();
    assert_eq!(eval.output, want, "eval");
    assert_eq!(cjc_mir_exec::run_program_with_executor(&program, 42).unwrap().1.output, want, "mir");
    assert_eq!(cjc_mir_exec::run_program_optimized_with_executor(&program, 42).unwrap().1.output, want, "mir-opt");
}

/// Both lambdas were stored under a name made of the number of parameters, so the last one won.
#[test]
fn two_lambdas_with_as_many_parameters_are_two_functions() {
    all_print(
        "let f = |x: i64| x + 1; let g = |x: i64| x * 2;
        fn h() -> i64 { let a = |x: i64| x + 1; let b = |x: i64| x * 2; return a(10) * 1000 + b(10); }
        print(f(10)); print(g(10)); print(h());",
        &["11", "20", "11020"],
    );
}

/// A `let` in a lambda had a slot of the function around it, and wrote to that slot of whichever
/// function called the lambda.
#[test]
fn a_local_of_a_lambda_does_not_overwrite_its_callers() {
    all_print(
        "fn apply(f: Any, a: Any) -> Any { let k: Any = \"keep\"; let m: Any = \"me\"; let r: Any = f(a); print(k); print(m); return r; }
        fn go() -> Any { let p: i64 = 1; let g: Any = |x: i64| { let y: i64 = x + 1; let w: i64 = y * 2; w }; return apply(g, 4) + p; }
        print(go());",
        &["keep", "me", "11"],
    );
}

/// A lambda belongs to the function that creates it, whether or not it captures or is called.
#[test]
fn a_nogc_function_may_not_create_a_lambda_that_allocates() {
    let verify = |body: &str| {
        let src = format!("nogc fn f(n: i64) -> i64 {{ {body} return n; }}\nf(1);");
        cjc_mir_exec::verify_nogc(&parse(&src)).is_ok()
    };
    assert!(verify("let g = |x: i64| x + 1;"));
    assert!(!verify("let g = |x: i64| { gc_alloc(\"a\"); x };"));
    assert!(!verify("let g = |x: i64| { let h = |y: i64| { gc_alloc(\"a\"); y }; x };"));
    let block = "fn f(n: i64) -> i64 { nogc { let g = |x: i64| { gc_alloc(\"a\"); x }; } return n; }\nf(1);";
    assert!(cjc_mir_exec::verify_nogc(&parse(block)).is_err());
}
