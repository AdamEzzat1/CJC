//! Whole-number arithmetic that does not fit in 64 bits is an error (E8006), in both executors, the
//! register code and the optimizer. `wrapping_add`, `wrapping_sub` and `wrapping_mul` wrap around.

use cjc_data::{Column, DBinOp, DExpr, DataFrame};

const MIN: i64 = i64::MIN;
const MAX: i64 = i64::MAX;

/// What a program prints, or its error, in both executors and with the optimizer.
fn run(src: &str) -> Result<Vec<String>, String> {
    let (program, diags) = cjc_parser::parse_source(src);
    assert!(!diags.has_errors(), "{src}");
    let mut interp = cjc_eval::Interpreter::new(1);
    let eval = interp.exec(&program).map(|_| interp.output.clone()).map_err(|e| e.to_string());
    let mir = cjc_mir_exec::run_program_with_executor(&program, 1).map(|r| r.1.output).map_err(|e| e.to_string());
    let opt = cjc_mir_exec::run_program_optimized_with_executor(&program, 1);
    assert_eq!(eval, mir, "{src}");
    assert_eq!(eval, opt.map(|r| r.1.output).map_err(|e| e.to_string()), "optimized: {src}");
    eval
}

/// The result under the whole pass sequence, each pass alone, and each after constant folding. What
/// `--mir-opt` runs depends on a cost model, which skips passes for small functions.
fn run_with_every_pass(src: &str) -> Vec<Result<Vec<String>, String>> {
    let (program, _) = cjc_parser::parse_source(src);
    let mir = cjc_mir::HirToMir::new().lower_program(&cjc_hir::AstLowering::new().lower_program(&program));
    let passes = cjc_mir::optimize::DEFAULT_PASS_SEQUENCE.iter().copied().chain(["egraph"]);
    let mut plans = vec![cjc_mir::optimize::DEFAULT_PASS_SEQUENCE.to_vec()];
    plans.extend(passes.flat_map(|p| [vec![p], vec!["constant_fold", p]]));
    let run = |passes: Vec<&str>| {
        let mut plan = cjc_mir::optimize::PassPlan::empty();
        for f in &mir.functions {
            plan.per_function.insert(f.name.clone(), passes.iter().map(|p| p.to_string()).collect());
        }
        let mut executor = cjc_mir_exec::MirExecutor::new(1);
        let optimized = cjc_mir::optimize::optimize_program_with_plan(&mir, &plan);
        executor.exec(&optimized).map(|_| executor.output.clone()).map_err(|e| e.to_string())
    };
    plans.into_iter().map(run).collect()
}

fn overflows(src: &str) {
    let e = run(src).expect_err(src);
    assert!(e.contains("E8006") && e.contains("integer overflow"), "{src}: {e}");
}

fn text(n: i64) -> String {
    if n == MIN { "(-9223372036854775807 - 1)".into() } else { format!("({n})") }
}

/// The exact result, from arithmetic with 128 bits. `None`: it does not fit.
fn exact(op: &str, a: i64, b: i64) -> Option<i64> {
    let (x, y) = (i128::from(a), i128::from(b));
    i64::try_from(match op {
        "+" => x + y,
        "-" => x - y,
        "*" => x * y,
        "/" => x / y,
        _ => x % y,
    })
    .ok()
}

#[test]
fn every_operator_gives_the_exact_result_or_an_error() {
    let numbers = [0, 1, -1, 2, -2, 3, 3037000499, 3037000500, -3037000500, 1 << 62, MAX - 1, MAX, MIN + 1, MIN];
    let mut errors = 0;
    for op in ["+", "-", "*", "/", "%"] {
        let (mut fine, mut want) = (Vec::new(), Vec::new());
        for a in numbers {
            for b in numbers {
                if b == 0 && "/%".contains(op) {
                    continue;
                }
                let (x, y) = (text(a), text(b));
                // Literals that are folded, and a function that becomes register code.
                let both = [format!("{x} {op} {y}"), format!("f({x}, {y})")];
                match exact(op, a, b) {
                    Some(r) => {
                        fine.extend(both);
                        want.extend([r.to_string(), r.to_string()]);
                    }
                    None => {
                        errors += 1;
                        both.iter().for_each(|e| overflows(&format!("fn f(a: i64, b: i64) -> i64 {{ a {op} b }} print({e});")));
                    }
                }
            }
        }
        let prints: String = fine.iter().map(|e| format!("print({e});\n")).collect();
        assert_eq!(run(&format!("fn f(a: i64, b: i64) -> i64 {{ a {op} b }}\n{prints}")), Ok(want), "{op}");
    }
    assert!(errors > 100, "{errors}");
}

#[test]
fn negation_and_abs_fail_only_for_the_smallest_number() {
    assert_eq!(run(&format!("fn f(a: i64) -> i64 {{ -a }} print(f({})); print(abs(-5));", MAX)), Ok(vec![(-MAX).to_string(), "5".into()]));
    for e in ["f(m)", "-m", "-(-m)", "-(-9223372036854775807 - 1)"] {
        overflows(&format!("fn f(a: i64) -> i64 {{ -a }} let m = {}; print({e});", text(MIN)));
    }
    overflows_plain(&format!("print(abs({}));", text(MIN)));
}

#[test]
fn powers() {
    for (a, b, want) in [(2, 62, 1 << 62), (-2, 63, MIN), (3, 39, 4052555153018976267), (-1, MAX, -1), (1, MAX, 1), (0, MAX, 0), (0, 0, 1), (7, -1, 0), (-1, -3, -1)] {
        assert_eq!(run(&format!("fn p(a: i64, b: i64) -> i64 {{ a ** b }} print(({a}) ** ({b})); print(p({a}, {b}));")), Ok(vec![want.to_string(); 2]));
    }
    // `0 ** -1` has no value at all.
    for (a, b) in [(2, 63), (3, 40), (-3, 41), (10, MAX), (2, (1 << 32) + 1), (MIN, 2), (0, -1)] {
        overflows(&format!("print(({a} + 0) ** ({b}));").replace(&format!("{MIN}"), "-9223372036854775807 - 1"));
        overflows(&format!("fn p(a: i64, b: i64) -> i64 {{ a ** b }} print(p({}, {b}));", text(a)));
    }
}

#[test]
fn a_loop_stops_where_the_number_stops_fitting() {
    let src = |n: i64| format!("fn f(n: i64) -> i64 {{ let mut r = 1; for i in 1..n + 1 {{ r *= i; }} r }} print(f({n}));");
    assert_eq!(run(&src(20)), Ok(vec!["2432902008176640000".into()]));
    overflows(&src(21));
}

/// The optimizer must neither lose an overflow nor cause one.
#[test]
fn the_optimizer_keeps_exactly_the_errors_of_the_program() {
    let call = |body: &str| format!("fn f(a: i64, b: i64, n: i64) -> i64 {{ {body} }} print(f({MAX}, 1, 0));");
    for lost in [
        "let unused = a + b; 7",
        "let unused = a * 2; 7",
        "let unused = -(-a - 1); 7",
        "(a + b) * 0",
        "0 * (a + b)",
        "-(-(-a - 1))",
        "let x = a + b; let y = a + b; 7",
        "let mut i = 0; while i < 2 { let k = a + b; i = i + 1; } 7",
        "let c = 9223372036854775807; let unused = c + 1; 7",
        "let unused = 9223372036854775807 + 1; 7",
        "(9223372036854775807 + 1) * 0",
        "let unused = [1, (a, [a + b])]; 7",
        "let m = -a - 1; let unused = -m; 7",
        "let m = -a - 1; let unused = m / -1; 7",
    ] {
        overflows(&call(lost));
        for got in run_with_every_pass(&call(lost)) {
            assert!(got.as_ref().is_err_and(|e| e.contains("E8006")), "{lost}: {got:?}");
        }
    }
    for caused in [
        "let mut i = 0; while i < n { let k = a + b; i = i + 1; } 7",
        "let m = -a - 1; let mut i = 0; while i < n { let k = -m; i = i + 1; } 7",
        "let m = -a - 1; let mut i = 0; while i < n { let k = m / -1; i = i + 1; } 7",
        "let mut i = 0; while i < 3 { if i > 5 { let k = a * 2; print(k); } i = i + 1; } 7",
        "let mut i = 0; while i < 2 { if i == 0 { return 7; } let k = a + b; i = i + 1; } 9",
        "let mut i = 0; while i < 2 { if i == 0 { break; } let k = a + b; i = i + 1; } 7",
        "if n > 0 { let k = a + b; print(k); } 7",
        "if false && a + b > 0 { 1 } else { 7 }",
    ] {
        for got in [vec![run(&call(caused))], run_with_every_pass(&call(caused))].concat() {
            assert_eq!(got, Ok(vec!["7".into()]), "{caused}");
        }
    }
    // Hoisted to before the loop, but what the loop prints first has to come first.
    let src = format!("fn f(a: i64) -> i64 {{ let mut i = 0; while i < 2 {{ print(i); let k = a + 1; i = i + 1; }} 7 }} f({MAX});");
    let (program, _) = cjc_parser::parse_source(&src);
    let mut interp = cjc_eval::Interpreter::new(1);
    assert!(interp.exec(&program).is_err());
    assert_eq!(interp.output, ["0"]);
    overflows(&src);
}

#[test]
fn a_sum_fails_only_if_the_total_does_not_fit() {
    for order in ["m, 1, -1", "1, m, -1", "-1, 1, m", "m, m, -m, 0"] {
        assert_eq!(run(&format!("let m = {MAX}; print(sum([{order}]));")), Ok(vec![MAX.to_string()]), "{order}");
    }
    overflows_plain(&format!("let m = {MAX}; print(sum([m, 1]));"));
    overflows_plain(&format!("let m = {}; print(sum([-1, m]));", text(MIN)));
}

/// An error from a builtin.
fn overflows_plain(src: &str) {
    let e = run(src).expect_err(src);
    assert!(e.contains("integer overflow"), "{src}: {e}");
}

#[test]
fn wrapping_builtins_wrap() {
    for (a, b) in [(MAX, 1), (MIN, -1), (MAX, MAX), (MIN, MIN), (-7, 3), (6364136223846793005, 1442695040888963407)] {
        let src = format!(
            "fn f(a: i64, b: i64) -> Any {{ [wrapping_add(a, b), wrapping_sub(a, b), wrapping_mul(a, b)] }} print(f({}, {}));",
            text(a),
            text(b)
        );
        let want = format!("[{}, {}, {}]", a.wrapping_add(b), a.wrapping_sub(b), a.wrapping_mul(b));
        assert_eq!(run(&src), Ok(vec![want]));
    }
    for (call, got) in [("wrapping_add(1)", "(Int)"), ("wrapping_mul(1.0, 2)", "(Float, Int)"), ("wrapping_sub(1, 2, 3)", "(Int, Int, Int)")] {
        assert!(run(&format!("print({call});")).unwrap_err().contains(&format!("requires 2 Int arguments, got {got}")), "{call}");
    }
    // Not an operator, so the name still belongs to the program.
    assert_eq!(run("fn wrapping_add(a: i64, b: i64) -> i64 { 5 } print(wrapping_add(1, 2));"), Ok(vec!["5".into()]));
}

/// FNV-1a, which needs to wrap.
#[test]
fn a_hash_function_says_that_it_wraps() {
    let src = "fn fnv(bytes: Any) -> i64 { let mut h = -3750763034362895579; for b in bytes { h = wrapping_mul(h ^ b, 1099511628211); } h } print(fnv([97, 98, 99]));";
    let want = b"abc".iter().fold(0xcbf29ce484222325u64, |h, b| (h ^ u64::from(*b)).wrapping_mul(0x100000001b3)) as i64;
    assert_eq!(run(src), Ok(vec![want.to_string()]));
}

#[test]
fn data_frame_columns_overflow_with_an_error() {
    let frame = |a: Vec<i64>| DataFrame::from_columns(vec![("a".into(), Column::Int(a))]).unwrap();
    let plus = |op, n| DExpr::BinOp { op, left: Box::new(DExpr::Col("a".into())), right: Box::new(DExpr::LitInt(n)) };
    let mutate = |a: Vec<i64>, e: DExpr| frame(a).tidy().mutate(&[("b", e)]).map(|f| f.borrow().get_column("b").unwrap().clone());
    let Ok(Column::Int(b)) = mutate(vec![1, MAX - 1], plus(DBinOp::Add, 1)) else { panic!() };
    assert_eq!(b, [2, MAX]);
    for (a, e) in [
        (vec![1, MAX], plus(DBinOp::Add, 1)),
        (vec![MIN, 1], plus(DBinOp::Sub, 1)),
        (vec![1, 2, 1 << 62], plus(DBinOp::Mul, 2)),
        (vec![MIN], plus(DBinOp::Div, -1)),
    ] {
        let error = mutate(a, e).unwrap_err().to_string();
        assert!(error.contains("integer overflow"), "{error}");
    }
}
