//! `--mir-opt` must never change what a program computes (Phase 1 step 4,
//! findings M1 and M2; `docs/program/PHASE1-STEP4-DESIGN.md`).
//!
//! M1: CSE merged two identical `let`s even when a variable the expression
//! reads was reassigned in between. M2: LICM did not count `p.x = ..` as a
//! write to `p`, and missed writes nested inside expression-position `if`,
//! blocks and tail expressions, so it hoisted loads that then went stale. M3: loop unrolling spliced the
//! body copies flat, so a `let` in the body leaked into the next copy and
//! past the loop in top-level code.
//!
//! Every program runs four ways: AST eval, plain MIR, `--mir-opt` (CANA's
//! plan) and the full default pass sequence. It then runs once per explicit
//! pass order below, because CANA reorders passes by predicted benefit and
//! a bug can depend on the order (CSE after loop unrolling sees the
//! repeated `let`s that unrolling creates).

type Outcome = Result<Vec<String>, String>;

fn parse(src: &str) -> cjc_ast::Program {
    let (program, diags) = cjc_parser::parse_source(src);
    assert!(!diags.has_errors(), "parse errors in {src:?}");
    program
}

fn run_eval(src: &str) -> Outcome {
    let mut interp = cjc_eval::Interpreter::new(42);
    interp.exec(&parse(src)).map(|_| interp.output.clone()).map_err(|e| format!("{e:?}"))
}

fn run_plain(src: &str) -> Outcome {
    cjc_mir_exec::run_program_with_executor(&parse(src), 42)
        .map(|(_, e)| e.output)
        .map_err(|e| format!("{e:?}"))
}

fn run_cana(src: &str) -> Outcome {
    cjc_mir_exec::run_program_optimized_with_executor(&parse(src), 42)
        .map(|(_, e)| e.output)
        .map_err(|e| format!("{e:?}"))
}

fn run_default(src: &str) -> Outcome {
    cjc_mir_exec::run_program_monomorphized_with_executor(&parse(src), 42)
        .map(|(_, e)| e.output)
        .map_err(|e| format!("{e:?}"))
}

/// Lower to MIR, apply exactly `passes` in that order to every function,
/// and run.
fn run_passes(src: &str, passes: &[&str]) -> Outcome {
    let program = parse(src);
    let hir = cjc_hir::AstLowering::new().lower_program(&program);
    let mut mir = cjc_mir::HirToMir::new().lower_program(&hir);
    let passes: Vec<String> = passes.iter().map(|p| p.to_string()).collect();
    for f in &mut mir.functions {
        *f = cjc_mir::optimize::optimize_function_with_passes(f, &passes);
    }
    cjc_mir::escape::annotate_program(&mut mir);
    let mut ex = cjc_mir_exec::MirExecutor::new(42);
    ex.scan_ast_imports(&program);
    ex.exec(&mir).map(|_| ex.output.clone()).map_err(|e| format!("{e:?}"))
}

const ORDERS: &[&[&str]] = &[
    &["cse"],
    &["licm"],
    &["loop_unroll", "cse"],
    &["loop_unroll", "licm", "cse"],
    &["licm", "cse", "loop_unroll", "cse"],
    &["constant_fold", "strength_reduce", "dce", "cse", "licm", "loop_unroll", "cf_round_2"],
];

/// Every pipeline must print `expected`.
fn assert_all(src: &str, expected: &[&str]) {
    let want: Outcome = Ok(expected.iter().map(|s| s.to_string()).collect());
    assert_eq!(run_eval(src), want, "AST eval, program:\n{src}");
    assert_eq!(run_plain(src), want, "plain MIR, program:\n{src}");
    assert_eq!(run_cana(src), want, "--mir-opt, program:\n{src}");
    assert_eq!(run_default(src), want, "default passes, program:\n{src}");
    for order in ORDERS {
        assert_eq!(run_passes(src, order), want, "passes {order:?}, program:\n{src}");
    }
}

// ── M1: CSE across a reassignment ──────────────────────────────────────

#[test]
fn cse_does_not_merge_across_reassignment_top_level() {
    // Printed `3, 3` under --mir-opt before the fix.
    assert_all(
        "let mut x = 1.0;\nlet a = x * 3.0;\nx = 2.0;\nlet b = x * 3.0;\nprint(a);\nprint(b);\n",
        &["3", "6"],
    );
}

#[test]
fn cse_does_not_merge_across_reassignment_in_function() {
    assert_all(
        "fn f() -> f64 {\n let mut x = 1.0;\n let a = x * 3.0;\n x = 2.0;\n let b = x * 3.0;\n return a + b;\n}\nprint(f());\n",
        &["9"],
    );
}

#[test]
fn cse_does_not_merge_across_a_write_inside_an_if() {
    assert_all(
        "let mut x = 1.0;\nlet a = x + 1.0;\nif a > 0.0 { x = 5.0; }\nlet b = x + 1.0;\nprint(a);\nprint(b);\n",
        &["2", "6"],
    );
}

#[test]
fn cse_does_not_merge_across_a_field_write() {
    assert_all(
        "struct P { x: f64 }\nlet mut p = P { x: 1.0 };\nlet a = p.x;\np.x = 4.0;\nlet b = p.x;\nprint(a);\nprint(b);\n",
        &["1", "4"],
    );
}

#[test]
fn cse_does_not_rename_a_shadowed_binding() {
    // `b` is a duplicate of `a`, but a later `let b` rebinds the name:
    // renaming every `b` to `a` would print 3 instead of 5.
    assert_all(
        "let x = 1.0;\nlet a = x * 3.0;\nlet b = x * 3.0;\nprint(b);\nlet b = 5.0;\nprint(b);\n",
        &["3", "5"],
    );
}

#[test]
fn cse_still_merges_when_nothing_changed() {
    // The pass must keep working: an unchanged duplicate is still merged,
    // and output is unchanged either way.
    assert_all(
        "let x = 2.0;\nlet a = x * 3.0;\nlet b = x * 3.0;\nprint(a + b);\n",
        &["12"],
    );
}

// ── M2: LICM hoisting a load past a write it did not see ───────────────

#[test]
fn licm_does_not_hoist_a_field_read_past_a_field_write() {
    // Printed 3 under --mir-opt before the fix.
    assert_all(
        "struct P { x: f64 }\nfn main() {\n let mut p = P { x: 1.0 };\n let mut s = 0.0;\n let mut i = 0;\n while i < 3 {\n  let v = p.x;\n  s = s + v;\n  p.x = p.x + 1.0;\n  i = i + 1;\n }\n print(s);\n}\n",
        &["6"],
    );
}

#[test]
fn licm_does_not_hoist_past_a_write_in_an_if_expression() {
    assert_all(
        "fn main() {\n let mut x = 1.0;\n let mut s = 0.0;\n let mut i = 0;\n while i < 3 {\n  let v = x * 2.0;\n  s = s + v;\n  let t = if i < 10 { x = x + 1.0; 0.0 } else { 0.0 };\n  s = s + t;\n  i = i + 1;\n }\n print(s);\n}\n",
        &["12"],
    );
}

#[test]
fn licm_does_not_hoist_past_an_index_write() {
    assert_all(
        "fn main() {\n let mut a = [1.0, 2.0];\n let mut s = 0.0;\n let mut i = 0;\n while i < 3 {\n  let v = a;\n  s = s + v[0];\n  a[0] = a[0] + 1.0;\n  i = i + 1;\n }\n print(s);\n}\n",
        &["6"],
    );
}

#[test]
fn licm_hoisted_let_does_not_shadow_an_outer_name_top_level() {
    // In `__main` lets bind by name. Hoisting `let y = 10.0` out of the
    // loop must not change what the first iteration reads.
    //
    // Loop unrolling used to splice body copies flat, so the copy's
    // `let y` leaked: every pipeline with `loop_unroll` printed 31, 10.
    let src = "let y = 1.0;\nlet mut s = 0.0;\nlet mut i = 0;\nwhile i < 2 {\n s = s + y;\n let y = 10.0;\n s = s + y;\n i = i + 1;\n}\nprint(s);\nprint(y);\n";
    assert_all(src, &["22", "1"]);
}

#[test]
fn unrolled_body_let_does_not_leak_into_the_next_copy() {
    // The body reads `t` (outer) before its own `let t`; the second
    // unrolled copy must still see the outer `t`.
    assert_all(
        "let t = 1.0;\nlet mut s = 0.0;\nlet mut i = 0;\nwhile i < 3 {\n s = s + t;\n let t = 100.0;\n s = s + t;\n i = i + 1;\n}\nprint(s);\n",
        &["303"],
    );
}

#[test]
fn loop_with_break_in_if_expression_is_not_unrolled_wrongly() {
    assert_all(
        "fn main() {\n let mut s = 0;\n let mut i = 0;\n while i < 4 {\n  let t = if i == 2 { break; 0 } else { 1 };\n  s = s + t;\n  i = i + 1;\n }\n print(s);\n}\n",
        &["2"],
    );
}

#[test]
fn licm_still_hoists_a_true_invariant() {
    assert_all(
        "fn main() {\n let k = 3.0;\n let mut s = 0.0;\n let mut i = 0;\n while i < 4 {\n  let c = k * 2.0;\n  s = s + c;\n  i = i + 1;\n }\n print(s);\n}\n",
        &["24"],
    );
}

// ── Determinism ────────────────────────────────────────────────────────

#[test]
fn optimized_output_is_identical_across_repeated_runs() {
    let src = "struct P { x: f64 }\nfn main() {\n let mut p = P { x: 0.1 };\n let mut s = 0.0;\n let mut i = 0;\n while i < 5 {\n  let v = p.x * 3.0;\n  s = s + v;\n  p.x = p.x + 0.1;\n  i = i + 1;\n }\n print(s);\n}\n";
    let first = run_cana(src);
    for _ in 0..5 {
        assert_eq!(run_cana(src), first);
    }
    assert_eq!(first, run_plain(src));
}

// ── Phase 2 step 1: dead-code elimination, found by `cjc-difffuzz` ─────

#[test]
fn dce_keeps_a_top_level_let_that_a_function_reads() {
    // Failed with "undefined variable `k`" under --mir-opt before the fix.
    assert_all("let k = 3;\nfn f() -> i64 { k }\nprint(f());\n", &["3"]);
}

#[test]
fn dce_does_not_leak_a_let_from_a_constant_if() {
    // Printed `2` under --mir-opt before the fix.
    assert_all("let x = 1;\nif true { let x = 2; print(x); }\nprint(x);\n", &["2", "1"]);
    assert_all("let x = 1;\nif false { } else { let x = 2; }\nprint(x);\n", &["1"]);
}

#[test]
fn dce_keeps_the_value_of_a_constant_if() {
    // Returned nothing under --mir-opt before the fix.
    assert_all("fn f() -> i64 { if true { 3 } else { 4 } }\nprint(f());\n", &["3"]);
    assert_all("fn f() -> i64 { if false { 3 } else { let y = 4; y + 1 } }\nprint(f());\n", &["5"]);
    assert_all("fn f() -> i64 { if true { if true { 3 } else { 4 } } else { 5 } }\nprint(f());\n", &["3"]);
}

#[test]
fn dce_does_not_make_an_earlier_if_the_value() {
    for tail in ["let u = 4;", "if false { 5; }", "while false { print(1); }", "if true { }"] {
        assert_all(
            &format!("fn f(c: bool) -> Any {{ if c {{ 3 }} else {{ 4 }}\n {tail}\n}}\nprint(f(true));\n"),
            &["void"],
        );
    }
}

// ── B6: an integer division by zero is neither deleted nor hoisted ─────

#[test]
fn licm_does_not_hoist_a_division_out_of_a_loop_that_may_not_run() {
    // Failed with "division by zero" under --mir-opt before the fix.
    for op in ["/", "%"] {
        assert_all(
            &format!("fn f(n: i64, z: i64) -> i64 {{ let mut k = 0; let mut s = 0; while k < n {{ let q = 1 {op} z; s = s + q; k = k + 1; }} s }}\nprint(f(0, 0));\nprint(f(2, 1));\n"),
            &["0", if op == "/" { "2" } else { "0" }],
        );
    }
}

#[test]
fn dce_keeps_an_unused_division_by_zero() {
    for e in ["1 / z", "1 % z", "[0, -(1 / z)]", "(1 / z) > 0", "1 / 0"] {
        let src = format!("fn f(z: i64) -> i64 {{ let unused = {e}; 7 }}\nprint(f(0));\n");
        let mut results = vec![run_eval(&src), run_plain(&src), run_cana(&src), run_default(&src)];
        results.extend(ORDERS.iter().map(|o| run_passes(&src, o)));
        for r in results {
            assert!(r.as_ref().is_err_and(|e| e.contains("by zero")), "{r:?} for:\n{src}");
        }
    }
}

#[test]
fn divisions_that_cannot_fail_are_still_removed_and_hoisted() {
    let optimized = |src: &str, pass: &str| {
        let hir = cjc_hir::AstLowering::new().lower_program(&parse(src));
        let mir = cjc_mir::HirToMir::new().lower_program(&hir);
        let f = mir.functions.iter().find(|f| f.name == "f").unwrap();
        cjc_mir::optimize::optimize_function_with_passes(f, &[pass.to_string()])
    };
    for (e, safe) in [("x / 2", true), ("x / 2.0", true), ("1.0 / x", true), ("x % 3", true), ("1 / x", false), ("x / 0", false)] {
        let dce = optimized(&format!("fn f(x: Any) -> i64 {{ let unused = {e}; 7 }}\n"), "dce");
        assert_eq!(dce.body.stmts.is_empty(), safe, "dce of {e}");
        let src = format!("fn f(x: Any) -> Any {{ let mut k = 0; let mut s = 0; while k < 99 {{ let q = {e}; s = q; k = k + 1; }} s }}\n");
        let licm = optimized(&src, "licm");
        assert_eq!(licm.body.stmts.len() == 4, safe, "licm of {e}");
        // The rest is hoisted too, behind the loop condition.
        let guard = matches!(licm.body.stmts.last(), Some(cjc_mir::MirStmt::If { .. }));
        assert_eq!(guard, !safe, "licm of {e}");
    }
}

#[test]
fn a_guarded_division_keeps_exits_effects_and_scopes() {
    // A `break`, `continue` or `return` in front of the division still protects it.
    assert_all(
        "fn f(z: i64) -> i64 { let mut k = 0; while k < 3 { k = k + 1; if z == 0 { break; } let q = 6 / z; k = k + q; } k }\nprint(f(0));\nprint(f(2));\n",
        &["1", "4"],
    );
    assert_all(
        "fn f(z: i64) -> i64 { let mut k = 0; while k < 3 { k = k + 1; if z == 0 { return 9; } let q = 6 / z; k = k + q; } k }\nprint(f(0));\n",
        &["9"],
    );
    // A condition with an effect is evaluated exactly as often as written.
    assert_all(
        "fn c(k: i64) -> bool { print(k); k < 2 }\nfn f(z: i64) -> i64 { let mut k = 0; let mut s = 0; while c(k) { let q = 6 / z; s = s + q; k = k + 1; } s }\nprint(f(2));\n",
        &["0", "1", "2", "6"],
    );
    // Nested loops, an inner loop that never runs, and top-level `let`s bound by name.
    assert_all(
        "fn f(n: i64, m: i64, z: i64) -> i64 { let mut i = 0; let mut s = 0; while i < n { let mut j = 0; while j < m { let q = 6 / z; s = s + q; j = j + 1; } i = i + 1; } s }\nprint(f(2, 3, 2));\nprint(f(2, 0, 0));\n",
        &["18", "0"],
    );
    assert_all(
        "let z = 2;\nlet mut k = 0;\nlet mut s = 0;\nwhile k < 3 { let q = 6 / z; s = s + q; k = k + 1; }\nprint(s);\n",
        &["9"],
    );
}

#[test]
fn output_before_a_division_by_zero_is_not_lost() {
    // The print comes first, so the division must stay behind it.
    let src = "fn f(z: i64) -> i64 { let mut k = 0; while k < 2 { print(k); let q = 1 / z; k = k + 1 + q; } k }\n";
    let hir = cjc_hir::AstLowering::new().lower_program(&parse(src));
    let mir = cjc_mir::HirToMir::new().lower_program(&hir);
    let f = mir.functions.iter().find(|f| f.name == "f").unwrap();
    let licm = cjc_mir::optimize::optimize_function_with_passes(f, &["licm".to_string()]);
    assert!(licm.body.stmts.iter().all(|s| !matches!(s, cjc_mir::MirStmt::If { .. })));
}
