//! DAPP Phase 4 step 6: algebraic data types in both executors.
//!
//! Each program in `tests/adt/programs/` runs in the AST interpreter (`cjc-eval`), MIR and
//! optimized MIR. All three must print the expected lines (worked out by hand from the
//! language rules, not copied from an executor), and two runs must be identical.
//!
//! `unit_variants`, `shadowing`: finding F1. Before step 6, `cjc-eval` treated a bare
//! unit-variant name other than `None` as a new binding, and bound `None` against a
//! non-enum value; HIR (and so MIR) treats every declared variant name as the variant.

mod exhaustiveness;

const PROGRAMS: &[(&str, &[&str])] = &[
    ("unit_variants", &["1", "2", "3", "9", "2"]),
    ("tuple_variants", &["12", "13.5", "0", "2", "5"]),
    ("nested", &["1", "2", "30", "42", "53", "6", "3", "-1"]),
    ("recursive", &["6", "3", "2"]),
    ("shadowing", &["7", "8", "2", "2", "3"]),
    ("results", &["3", "-1", "4"]),
];

fn source(name: &str) -> String {
    let path = format!("{}/tests/adt/programs/{name}.cjcl", env!("CARGO_MANIFEST_DIR"));
    std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{path}: {e}"))
}

fn eval(src: &str) -> Result<Vec<String>, String> {
    let (program, diags) = cjc_parser::parse_source(src);
    assert!(!diags.has_errors(), "parse: {:?}", diags.diagnostics);
    let mut interp = cjc_eval::Interpreter::new(42);
    interp.exec(&program).map(|_| interp.output.clone()).map_err(|e| format!("{e:?}"))
}

fn mir(src: &str, optimized: bool) -> Result<Vec<String>, String> {
    let (program, _) = cjc_parser::parse_source(src);
    let r = if optimized {
        cjc_mir_exec::run_program_optimized_with_executor(&program, 42)
    } else {
        cjc_mir_exec::run_program_with_executor(&program, 42)
    };
    r.map(|(_, ex)| ex.output).map_err(|e| format!("{e:?}"))
}

#[test]
fn every_program_prints_what_the_language_says_in_every_executor() {
    let mut failures = Vec::new();
    for (name, want) in PROGRAMS {
        let src = source(name);
        let want: Vec<String> = want.iter().map(|s| s.to_string()).collect();
        for (exec, got) in [("eval", eval(&src)), ("mir", mir(&src, false)), ("mir-opt", mir(&src, true))] {
            if got.as_ref() != Ok(&want) {
                failures.push(format!("{name} [{exec}]: want {want:?}, got {got:?}"));
            }
        }
    }
    assert!(failures.is_empty(), "\n{}", failures.join("\n"));
}

#[test]
fn every_program_is_deterministic() {
    for (name, _) in PROGRAMS {
        let src = source(name);
        assert_eq!(eval(&src), eval(&src), "{name} eval");
        assert_eq!(mir(&src, true), mir(&src, true), "{name} mir-opt");
    }
}
