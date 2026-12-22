//! DAPP Phase 4 step 3 gate (owner decision Q4): the `"egraph"` pass runs beside today's
//! passes and gives the same results, bit for bit, as the pipelines without it.

use std::panic::{catch_unwind, AssertUnwindSafe};
use std::path::{Path, PathBuf};

use cjc_mir::optimize::DEFAULT_PASS_SEQUENCE;

/// Output lines, or the error, or the panic: compared exactly.
fn outcome(program: &cjc_ast::Program, passes: &[&str]) -> String {
    let r = catch_unwind(AssertUnwindSafe(|| {
        cjc_mir_exec::run_program_with_passes_with_executor(program, 42, passes)
            .map(|(v, ex)| format!("{:?} / {:?}", ex.output, v))
            .map_err(|e| format!("{e:?}"))
    }));
    match r {
        Ok(Ok(s)) => format!("ok: {s}"),
        Ok(Err(e)) => format!("error: {e}"),
        Err(_) => "panic".to_string(),
    }
}

fn pipelines() -> Vec<(&'static str, Vec<&'static str>)> {
    let default: Vec<&str> = DEFAULT_PASS_SEQUENCE.to_vec();
    let replaced: Vec<&str> =
        default.iter().map(|&p| if p == "strength_reduce" { "egraph" } else { p }).collect();
    let mut added = Vec::new();
    for &p in &default {
        added.push(p);
        if p == "strength_reduce" {
            added.push("egraph");
        }
    }
    vec![
        ("default", default),
        ("egraph instead of strength_reduce", replaced),
        ("egraph after strength_reduce", added),
    ]
}

/// Every pipeline agrees with the default, and `egraph` alone agrees with no passes.
fn check(src: &str, name: &str) -> Result<(), String> {
    let (program, diags) = cjc_parser::parse_source(src);
    if diags.has_errors() {
        return Ok(()); // not a program the pass sees
    }
    let all = pipelines();
    let want = outcome(&program, &all[0].1);
    for (label, passes) in &all[1..] {
        let got = outcome(&program, passes);
        if got != want {
            return Err(format!("{name}: `{label}` differs\n  default: {want}\n  {label}: {got}"));
        }
    }
    let (bare, only) = (outcome(&program, &[]), outcome(&program, &["egraph"]));
    if bare != only {
        return Err(format!("{name}: `egraph` alone differs from no passes\n  none: {bare}\n  egraph: {only}"));
    }
    Ok(())
}

fn cjcl_files(dir: &Path, out: &mut Vec<PathBuf>) {
    let mut entries: Vec<PathBuf> = std::fs::read_dir(dir).unwrap().map(|e| e.unwrap().path()).collect();
    entries.sort();
    for p in entries {
        if p.is_dir() {
            cjcl_files(&p, out);
        } else if p.extension().is_some_and(|e| e == "cjcl") {
            out.push(p);
        }
    }
}

#[test]
fn fixtures_and_fuzz_corpus_agree_with_and_without_the_egraph_pass() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let mut files = Vec::new();
    cjcl_files(&root.join("tests/fixtures"), &mut files);
    cjcl_files(&root.join("fuzz/corpus"), &mut files);
    assert!(files.len() >= 30, "corpus found: {}", files.len());
    let failures: Vec<String> = files
        .iter()
        .filter_map(|f| check(&std::fs::read_to_string(f).unwrap(), &f.display().to_string()).err())
        .collect();
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// Literal trees where R1-R15 fire, with the edge values each rule must survive.
const TARGETED: &[&str] = &[
    // R1, R2, R4, R6, R8, R9 on Int, including i64 extremes (wrapping).
    "print((9223372036854775807 + 0) * 1);\nprint((-9223372036854775807 - 1) - 0);\nprint((3 * 4) / 1);\nprint((2 + 3) * 0);\nprint((-9223372036854775807 - 1) * 2);\nprint(--(-9223372036854775807 - 1));",
    // Float identities with -0.0, infinities, NaN.
    "print((-0.0 - 0) * 1);\nprint((0.0 - 0.0) / 1.0);\nprint((-0.0 * 1.0) - 0.0);\nprint((1.0 / 0.0) * 1);\nprint((0.0 / 0.0) * 1.0);\nprint(--(-0.0));\nprint((-0.0) * 2);\nprint((1.0e308 * 10.0) * 2);",
    // Signed zeros through 1/x as well (-inf for -0.0): a second witness of the sign.
    "print(1.0 / ((-0.0 - 0) * 1));\nprint(1.0 / ((-0.0 * 1.0) - 0.0));\nprint(1.0 / (--(-0.0)));\nprint(1.0 / ((-0.0) * 2));\nprint(1.0 / ((-0.0) / 1));\nprint(1.0 / ((0.0 - 0.0) * 1.0));",
    "print(1.0 / (-0.0 + 0));\nprint(1.0 / (0 + -0.0));\nprint(1.0 / (-0.0 - -0.0));\nprint(1.0 / (0.0 - -0.0));\nprint(1.0 / (-0.0 - 0.0));",
    // The traps: these must NOT be rewritten, and must print what the runtime computes.
    "print(-0.0 + 0);\nprint(0 + -0.0);\nprint(1.5 - -0.0);\nprint(-0.0 - -0.0);\nprint((0.0 / 0.0) * 0);\nprint((1.0 / 0.0) * 0);",
    // Mixed Int and Float: the result type changes, the value must not.
    "print(2 * 1.0);\nprint(7 / 1.0);\nprint(7 - 0.0);\nprint(3 * 2);\nprint(3.0 * 2);",
    // `print` shows the Float 2.0 as `2`, so a rule that turned `2 * 1.0` into the Int 2 would
    // pass the line above. Integer division shows the kind: 3.5 as a Float, 3 as an Int.
    "print((7 * 1.0) / 2);\nprint((1.0 * 7) / 2);\nprint((7 / 1.0) / 2);\nprint((7 - 0.0) / 2);\nprint((7 * 1) / 2);",
    // Booleans, short circuit, double not.
    "print(true && (1 < 2));\nprint((1 < 2) && true);\nprint(false || (2 < 1));\nprint((2 < 1) || false);\nprint(!!(1 == 1));\nprint(false && (1 / 0 == 0));\nprint(true || (1 / 0 == 0));",
    // Calls that print, inside arithmetic: never dropped, duplicated or moved. (Arrays are
    // values in CJC, so a call that mutates its argument would show nothing.)
    "fn tick(k: i64) -> i64 { print(k); 5 }\nprint(tick(1) * 0);\nprint(tick(2) * 2);\nprint(tick(3) * 1);\nprint(0 * tick(4));\nprint(false && (tick(5) == 5));",
    // An error inside a dropped operand must survive.
    "print((1 % 0) * 0);",
    "print((10 / 0) * 1);",
    // Strings: `*` and `+` on non-numbers are errors or concatenations, never identities.
    "let s = \"a\";\nprint(s * 1);",
    "let s = \"a\";\nprint(s + 0);",
];

#[test]
fn targeted_programs_agree_and_match_the_interpreter() {
    let mut failures = Vec::new();
    for (i, src) in TARGETED.iter().enumerate() {
        if let Err(e) = check(src, &format!("targeted #{i}")) {
            failures.push(e);
        }
        // And the e-graph pipeline prints what the AST interpreter prints.
        let (program, diags) = cjc_parser::parse_source(src);
        assert!(!diags.has_errors(), "targeted #{i} must parse:\n{src}");
        let mut interp = cjc_eval::Interpreter::new(42);
        let eval = interp.exec(&program).map(|_| interp.output.clone()).map_err(|e| format!("{e:?}"));
        let egraph = cjc_mir_exec::run_program_with_passes_with_executor(&program, 42, &["egraph"])
            .map(|(_, ex)| ex.output)
            .map_err(|e| format!("{e:?}"));
        if eval.is_ok() != egraph.is_ok() || (eval.is_ok() && eval != egraph) {
            failures.push(format!("targeted #{i}: eval {eval:?}\n  egraph {egraph:?}"));
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

#[test]
fn the_pass_actually_fires_on_the_targeted_programs() {
    // Guard against a gate that passes because nothing happened.
    let mut fired = 0;
    for src in TARGETED {
        let (program, _) = cjc_parser::parse_source(src);
        let hir = cjc_hir::AstLowering::new().lower_program(&program);
        let mut mir = cjc_mir::HirToMir::new().lower_program(&hir);
        for f in &mut mir.functions {
            fired += cjc_mir::optimize::apply_pass_with_diagnostics("egraph", f).unwrap().changes_applied;
        }
    }
    eprintln!("rule unions applied: {fired}");
    assert!(fired >= 20, "rule unions applied: {fired}");
}
