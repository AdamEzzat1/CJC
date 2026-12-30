//! Imports of libraries (ADR-0070): `pub import`, calls such as `r.f(x)`, names that two imports
//! provide, and modules that do not exist. Every program runs in both executors.

use std::path::Path;

fn write(files: &[(&str, &str)]) -> tempfile::TempDir {
    let dir = tempfile::tempdir().unwrap();
    for (name, text) in files {
        let path = dir.path().join(name);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(path, text).unwrap();
    }
    dir
}

/// The value of `main()`, or the error; the same in both executors.
fn run(files: &[(&str, &str)]) -> Result<String, String> {
    run_in(write(files).path())
}

fn run_in(dir: &Path) -> Result<String, String> {
    let entry = dir.join("main.cjcl");
    let eval = cjc_eval::run_program_with_modules_eval(&entry, 42)
        .map(|v| v.to_string())
        .map_err(|e| e.to_string());
    let mir = cjc_mir_exec::run_program_with_modules(&entry, 42)
        .map(|v| v.to_string())
        .map_err(|e| e.to_string());
    // The two say "runtime error" in slightly different ways; compare from the message on.
    let text = |r: &Result<String, String>| match r {
        Ok(v) => format!("ok {v}"),
        Err(e) => e.split_once("error: ").map_or(e.clone(), |x| x.1.to_string()),
    };
    assert_eq!(text(&eval), text(&mir));
    mir
}

fn gives(files: &[(&str, &str)], want: &str) {
    assert_eq!(run(files).as_deref(), Ok(want));
}

fn fails(files: &[(&str, &str)], parts: &[&str]) {
    let e = run(files).expect_err("the program must fail");
    for part in parts {
        assert!(e.contains(part), "no {part:?} in: {e}");
    }
}

const ONE: (&str, &str) = ("a.cjcl", "pub fn f() -> i64 { 1 }\npub fn g() -> i64 { 10 }");
const TWO: (&str, &str) = ("b.cjcl", "pub fn f() -> i64 { 2 }\npub fn h() -> i64 { 20 }");

// ── pub import ──────────────────────────────────────────────────

#[test]
fn pub_import_passes_functions_on() {
    let lib = ("lib/mod.cjcl", "pub import a\npub import b.h as k");
    gives(&[("main.cjcl", "import lib\nfn main() -> i64 { f() + g() + k() }"), lib, ONE, TWO], "31");
    // through two modules, and one function at a time
    let outer = ("outer.cjcl", "pub import lib");
    gives(&[("main.cjcl", "import outer\nfn main() -> i64 { outer.f() + k() }"), outer, lib, ONE, TWO], "21");
    gives(&[("main.cjcl", "import outer.g as x\nfn main() -> i64 { x() }"), outer, lib, ONE, TWO], "10");
}

#[test]
fn a_plain_import_is_not_passed_on() {
    let lib = ("lib.cjcl", "import a\npub fn own() -> i64 { f() + 5 }");
    gives(&[("main.cjcl", "import lib\nfn main() -> i64 { own() }"), lib, ONE], "6");
    let note = "`f` is a public function of module `a`, which `main` does not import";
    fails(&[("main.cjcl", "import lib\nfn main() -> i64 { f() }"), lib, ONE], &["undefined function `f`", note]);
    fails(&[("main.cjcl", "import lib.f\nfn main() -> i64 { f() }"), lib, ONE], &["`f` not found in module `lib`"]);
    let lib = ("lib.cjcl", "import a.f\npub fn own() -> i64 { f() + 5 }");
    fails(&[("main.cjcl", "import lib\nfn main() -> i64 { own() + f() }"), lib, ONE], &["undefined function `f`", note]);
}

#[test]
fn pub_import_does_not_pass_on_private_functions() {
    let a = ("a.cjcl", "fn f() -> i64 { 1 }");
    let lib = ("lib.cjcl", "pub import a");
    let private = "`f` is a private function of module `a`";
    fails(&[("main.cjcl", "import lib\nfn main() -> i64 { f() }"), lib, a], &[private]);
}

#[test]
fn a_function_of_the_module_wins_over_what_it_passes_on() {
    let lib = ("lib.cjcl", "pub import a\npub fn f() -> i64 { 7 }\npub fn both() -> i64 { f() + g() }");
    gives(&[("main.cjcl", "import lib\nfn main() -> i64 { f() * 100 + both() }"), lib, ONE], "717");
    // a private one too: the name means the same inside and outside
    let lib = ("lib.cjcl", "pub import a\nfn f() -> i64 { 7 }");
    fails(&[("main.cjcl", "import lib\nfn main() -> i64 { f() }"), lib, ONE], &["undefined function `f`"]);
}

#[test]
fn pub_import_with_an_alias_for_the_module_is_an_error() {
    let lib = ("lib.cjcl", "pub import a as r");
    fails(&[("main.cjcl", "import lib\nfn main() -> i64 { 1 }"), lib, ONE], &["`pub import a` in module `lib` cannot have an alias"]);
}

#[test]
fn pub_mod_is_pub_import() {
    gives(&[("main.cjcl", "import lib\nfn main() -> i64 { f() }"), ("lib.cjcl", "pub mod a"), ONE], "1");
}

#[test]
fn a_pub_import_is_printed_with_pub() {
    let (program, diags) = cjc_parser::parse_source("pub import a.b\nimport c as d");
    assert!(!diags.has_errors());
    let text = cjc_ast::PrettyPrinter::new().print_program(&program);
    assert!(text.contains("pub import a.b"), "{text}");
    assert!(!text.contains("pub import c"), "{text}");
}

// ── m.f(..) ─────────────────────────────────────────────────────

#[test]
fn a_function_can_be_called_through_its_module() {
    let deep = ("lib/deep.cjcl", "pub fn f(x: i64) -> i64 { x + 1 }\npub fn g(x: i64) -> i64 { f(x) * 2 }");
    gives(&[("main.cjcl", "import lib.deep\nfn main() -> i64 { deep.f(1) + g(1) }"), deep], "6");
    gives(&[("main.cjcl", "import lib.deep as r\nfn main() -> i64 { r.f(r.g(1)) }"), deep], "5");
    // as a value, in a pipe, in a lambda, in an f-string and in another module
    gives(&[("main.cjcl", "import lib.deep as r\nfn main() -> i64 { let k = r.g; k(1) + (3 |> r.f()) }"), deep], "8");
    gives(&[("main.cjcl", "import lib.deep as r\nfn main() -> Any { let k = |x: i64| r.f(x); f\"{r.f(4)} {k(6)}\" }"), deep], "5 7");
    let mid = ("mid.cjcl", "import lib.deep as r\npub fn m() -> i64 { r.f(40) }");
    gives(&[("main.cjcl", "import mid\nfn main() -> i64 { mid.m() }"), mid, deep], "41");
}

#[test]
fn with_an_alias_only_the_qualified_name_is_known() {
    let note = "`f` is imported as `r.f`";
    fails(&[("main.cjcl", "import a as r\nfn main() -> i64 { f() }"), ONE], &["undefined function `f`", note]);
    fails(&[("main.cjcl", "import a as r\nfn main() -> i64 { a.f() }"), ONE], &["undefined variable `a`"]);
    // so a builtin keeps its meaning
    let a = ("a.cjcl", "pub fn abs(x: f64) -> f64 { 99.0 }");
    gives(&[("main.cjcl", "import a as r\nfn main() -> f64 { abs(-2.0) + r.abs(-2.0) }"), a], "101");
    gives(&[("main.cjcl", "import a\nfn main() -> f64 { abs(-2.0) }"), a], "99");
}

#[test]
fn a_variable_wins_over_a_module() {
    let main = |body: &str| format!("import dist\n{body}");
    let dist = ("dist.cjcl", "pub fn len() -> i64 { 1000 }\npub fn x() -> i64 { 1000 }");
    for body in [
        "fn main() -> i64 { let dist = [1, 2, 3]; dist.len() }",
        "fn k(dist: Any) -> i64 { dist.len() }\nfn main() -> i64 { k([1, 2, 3]) }",
        "let dist = [1, 2, 3];\nfn main() -> i64 { dist.len() }",
        "struct P { x: i64 }\nfn main() -> i64 { let dist = P { x: 3 }; dist.x }",
        "fn main() -> i64 { let k = |dist: Any| dist.len(); k([1, 2, 3]) }",
    ] {
        gives(&[("main.cjcl", &main(body)), dist], "3");
    }
    // the variable is gone after its block
    let body = "fn main() -> i64 { if true { let dist = [1]; dist.len(); } dist.len() }";
    gives(&[("main.cjcl", &main(body)), dist], "1000");
}

#[test]
fn a_missing_or_private_function_of_a_module_is_explained() {
    let a = ("a.cjcl", "fn f() -> i64 { 1 }");
    let note = "`a` is an imported module; it has no public function `f`";
    fails(&[("main.cjcl", "import a\nfn main() -> i64 { a.f() }"), a], &["undefined variable `a`", note]);
}

// ── one name, two functions ─────────────────────────────────────

#[test]
fn a_name_from_two_imports_is_an_error_only_when_used() {
    let main = "import a\nimport b\nfn main() -> i64 { g() + h() + a.f() + b.f() }";
    gives(&[("main.cjcl", main), ONE, TWO], "33");
    for main in [
        "import a\nimport b\nfn main() -> i64 { f() }",
        "import a.f\nimport b\nfn main() -> i64 { f() }",
        "import a.f as f\nimport b.f\nfn main() -> i64 { 1 }\nfn unused() -> i64 { f() }",
    ] {
        fails(&[("main.cjcl", main), ONE, TWO], &["`f` in module `main` is ambiguous", "`a.f` or `b.f`"]);
    }
    // a function of the program, a variable, or a new name settles it
    gives(&[("main.cjcl", "import a\nimport b\nfn f() -> i64 { 3 }\nfn main() -> i64 { f() }"), ONE, TWO], "3");
    gives(&[("main.cjcl", "import a\nimport b\nfn main() -> i64 { let f = 4; f }"), ONE, TWO], "4");
    gives(&[("main.cjcl", "import a\nimport b.f as bf\nfn main() -> i64 { f() * 10 + bf() }"), ONE, TWO], "12");
}

#[test]
fn a_library_that_passes_on_two_functions_with_one_name() {
    let lib = ("lib.cjcl", "pub import a\npub import b");
    gives(&[("main.cjcl", "import lib\nfn main() -> i64 { g() + h() }"), lib, ONE, TWO], "30");
    fails(&[("main.cjcl", "import lib\nfn main() -> i64 { f() }"), lib, ONE, TWO], &["`f` in module `main` is ambiguous"]);
    fails(&[("main.cjcl", "import lib\nfn main() -> i64 { lib.f() }"), lib, ONE, TWO], &["`lib.f` in module `main` is ambiguous"]);
    // the library itself uses the name
    let lib = ("lib.cjcl", "import a\nimport b\npub fn own() -> i64 { f() }");
    fails(&[("main.cjcl", "import lib\nfn main() -> i64 { 1 }"), lib, ONE, TWO], &["`f` in module `lib` is ambiguous"]);
}

#[test]
fn the_same_function_through_two_imports_is_no_conflict() {
    let lib = ("lib.cjcl", "pub import a");
    gives(&[("main.cjcl", "import lib\nimport a\nfn main() -> i64 { f() + lib.f() + a.f() }"), lib, ONE], "3");
}

#[test]
fn two_modules_with_the_same_last_name() {
    let files = [("x/util.cjcl", "pub fn p() -> i64 { 1 }\npub fn q() -> i64 { 1 }"), ("y/util.cjcl", "pub fn q() -> i64 { 2 }\npub fn r() -> i64 { 2 }")];
    let main = |call: &str| format!("import x.util\nimport y.util\nfn main() -> i64 {{ {call} }}");
    gives(&[("main.cjcl", &main("util.p() + util.r()")), files[0], files[1]], "3");
    fails(&[("main.cjcl", &main("util.q()")), files[0], files[1]], &["ambiguous", "`x.util.q` or `y.util.q`"]);
}

// ── modules that do not exist ───────────────────────────────────

#[test]
fn a_missing_module_is_an_error() {
    let main = "import bastoin.rolling\nfn main() -> i64 { 1 }";
    fails(&[("main.cjcl", main)], &["module not found: `bastoin.rolling`", "rolling.cjcl", "mod.cjcl"]);
    fails(&[("main.cjcl", "import a\nfn main() -> i64 { 1 }"), ("a.cjcl", "import nope")], &["module not found: `nope`"]);
    fails(&[("main.cjcl", "import a.Nope\nfn main() -> i64 { 1 }"), ONE], &["`Nope` not found in module `a`"]);
    fails(&[("main.cjcl", "import a.nope\nfn main() -> i64 { 1 }"), ONE], &["`nope` not found in module `a`"]);
}

#[test]
fn other_things_than_functions_can_be_imported_by_name() {
    let a = ("a.cjcl", "pub struct S { x: i64 }\nenum E { A, B }\nlet v = 1;\nconst C: i64 = 2;\npub record R { x: i64 }");
    let lib = ("lib.cjcl", "pub import a");
    for name in ["a.S", "a.E", "a.v", "a.C", "a.R", "lib.S"] {
        let main = format!("import {name}\nfn main() -> i64 {{ 1 }}");
        gives(&[("main.cjcl", &main), lib, a], "1");
    }
}

#[test]
fn a_library_of_the_runtime_needs_no_file() {
    gives(&[("main.cjcl", "import vizor\nfn main() -> i64 { 1 }")], "1");
}

const PLOTS: (&str, &str) = ("plots.cjcl", "import vizor\npub fn chart() -> Any { vizor_plot([1.0, 2.0], [1.0, 2.0]).title(\"t\") }");
const IS_PLOT: &str = "str_len(p.to_svg()) > 100";

#[test]
fn vizor_works_in_every_module_that_imports_it() {
    let main = |head: &str, plot: &str| format!("{head}\nfn main() -> bool {{ let p = {plot}; {IS_PLOT} }}");
    let direct = "vizor_plot([1.0], [1.0])";
    // in the main file, in a module, and in both
    gives(&[("main.cjcl", &main("import vizor", direct))], "true");
    gives(&[("main.cjcl", &main("import plots", "chart()")), PLOTS], "true");
    gives(&[("main.cjcl", &main("import vizor\nimport plots", "chart()")), PLOTS], "true");
    // passed on, behind an alias, and one function
    let lib = ("lib.cjcl", "pub import vizor");
    gives(&[("main.cjcl", &main("import lib", direct)), lib], "true");
    gives(&[("main.cjcl", &main("import vizor as v", &format!("v.{direct}")))], "true");
    gives(&[("main.cjcl", &main("import vizor", &format!("vizor.{direct}")))], "true");
    gives(&[("main.cjcl", &main("import vizor.vizor_plot as q", "q([1.0], [1.0])"))], "true");
    // and at the top level of a file
    let top = format!("import vizor\nlet p = {direct};\nfn main() -> bool {{ {IS_PLOT} }}");
    gives(&[("main.cjcl", &top)], "true");
}

#[test]
fn a_module_that_uses_vizor_must_import_it() {
    let call = "fn main() -> Any { vizor_plot([1.0], [1.0]) }";
    let main = format!("import plots\n{call}");
    fails(&[("main.cjcl", &main), PLOTS], &["`vizor_plot` needs `import vizor` in module `main`"]);
    let bad = ("bad.cjcl", "pub fn chart() -> Any { vizor_plot([1.0], [1.0]) }");
    fails(
        &[("main.cjcl", "import vizor\nimport bad\nfn main() -> Any { chart() }"), bad],
        &["`vizor_plot` needs `import vizor` in module `bad`"],
    );
    let main = format!("import vizor as v\n{call}");
    fails(&[("main.cjcl", &main)], &["`vizor_plot` is imported as `v.vizor_plot`"]);
    fails(&[("main.cjcl", "import vizor.nothing\nfn main() -> i64 { 1 }")], &["nothing", "vizor"]);
    fails(
        &[("main.cjcl", "import vizor as v\nfn main() -> i64 { v.nothing() }")],
        &["no public function `nothing`"],
    );
}

#[test]
fn own_names_win_over_vizor() {
    // a file `vizor.cjcl`, a function, a parameter, and another module's top-level variable
    let own = ("vizor.cjcl", "pub fn vizor_plot(a: i64) -> i64 { a + 1 }");
    gives(&[("main.cjcl", "import vizor\nfn main() -> i64 { vizor_plot(1) }"), own], "2");
    let a = ("a.cjcl", "pub fn vizor_plot(a: i64) -> i64 { a + 2 }\nlet vizor_displot = 5;");
    gives(&[("main.cjcl", "import a\nfn main() -> i64 { vizor_plot(1) + vizor_displot }"), a], "8");
    gives(&[("main.cjcl", "fn f(vizor_plot: i64) -> i64 { vizor_plot }\nfn main() -> i64 { f(4) }")], "4");
}

#[test]
fn a_module_can_provide_a_function_col() {
    let m = ("m.cjcl", "pub fn col(s: Any) -> i64 { 7 }");
    for call in ["col(\"x\")", "col(1)", "m.col(\"x\")"] {
        gives(&[("main.cjcl", &format!("import m\nfn main() -> i64 {{ {call} }}")), m], "7");
    }
    // The data function where the module's own is not imported.
    let main = "import m as r\nfn main() -> Any { col(\"x\") }";
    gives(&[("main.cjcl", main), m], "DExpr { kind: col, value: x }");
    let lib = ("lib.cjcl", "pub fn f() -> Any { col(\"x\") }");
    gives(&[("main.cjcl", "import lib\nfn main() -> Any { f() }"), lib], "DExpr { kind: col, value: x }");
}

// ── order ───────────────────────────────────────────────────────

/// The top-level code of a module runs after that of the modules it imports.
#[test]
fn modules_start_in_the_order_of_their_dependencies() {
    let b = ("b.cjcl", "let base = 5;\npub fn b1() -> i64 { base }");
    let c = ("c.cjcl", "import b\nlet twice = base * 2;\npub fn c1() -> i64 { twice }");
    let d = ("d.cjcl", "import c\nlet more = twice + 1;\npub fn d1() -> i64 { more }");
    gives(&[("main.cjcl", "import c\nfn main() -> i64 { c1() }"), b, c], "10");
    gives(&[("main.cjcl", "import d\nlet last = more * 2;\nfn main() -> i64 { d1() + last }"), b, c, d], "33");
}

// ── Bastion ─────────────────────────────────────────────────────

#[test]
fn import_bastion_provides_every_function() {
    let library = Path::new(env!("CARGO_MANIFEST_DIR")).join("lib/bastion");
    let dir = write(&[("bastion/x", "")]);
    let mut names = Vec::new();
    for file in std::fs::read_dir(library).unwrap() {
        let file = file.unwrap();
        if file.path().is_dir() {
            continue; // `certs`, which is no part of the library
        }
        let text = std::fs::read_to_string(file.path()).unwrap();
        std::fs::write(dir.path().join("bastion").join(file.file_name()), &text).unwrap();
        let module = file.file_name().into_string().unwrap().replace(".cjcl", "");
        for line in text.lines().filter_map(|l| l.strip_prefix("pub fn ")) {
            names.push((module.clone(), line.split('(').next().unwrap().to_string()));
        }
    }
    assert_eq!(names.len(), 56);
    // The function as a value: the resolver must know each name, bare and behind `bastion.`.
    let list = |prefix: &str| names.iter().map(|(_, n)| format!("{prefix}{n}")).collect::<Vec<_>>().join(", ");
    let main = format!(
        "import bastion\nfn main() -> Any {{ let a = [{}]; let b = [{}]; [len(a), len(b)] }}",
        list(""),
        list("bastion.")
    );
    std::fs::write(dir.path().join("main.cjcl"), main).unwrap();
    assert_eq!(run_in(dir.path()).as_deref(), Ok("[56, 56]"));

    let main = "import bastion\nimport bastion.rolling as r\nimport bastion.dist\nfn main() -> Any { let x = [1.0, 2.0, 3.0, 4.0]; [rolling_var(x, 2), r.rolling_var(x, 2), dist.unif_ppf(0.5, 1.0, 3.0)] }";
    std::fs::write(dir.path().join("main.cjcl"), main).unwrap();
    assert_eq!(run_in(dir.path()).as_deref(), Ok("[[0.25, 0.25, 0.25], [0.25, 0.25, 0.25], 2]"));
}

// ── functions of the main file with a builtin's name ────────────

const STATS: (&str, &str) = (
    "stats.cjcl",
    "pub fn avg(a: Any) -> Any { mean(a) }\npub fn total(a: Any) -> Any { let f = |x: Any| sum(x); f(a) }\n\
     pub fn apply(f: Any, a: Any) -> Any { f(a) }\nlet at_start = mean([1.0, 2.0]);\npub fn start() -> Any { at_start }",
);

#[test]
fn a_function_of_the_main_file_does_not_replace_a_builtin_in_a_library() {
    let main = |body: &str| {
        format!("import stats\nfn mean(a: Any) -> Any {{ 70 }}\nfn sum(a: Any) -> Any {{ 700 }}\nfn main() -> Any {{ {body} }}")
    };
    for (body, want) in [
        ("avg([1.0, 2.0])", "1.5"),
        ("total([1, 2])", "3"),
        ("start()", "1.5"),
        // The main file still sees its own functions, also as values and in closures.
        ("mean([1.0, 2.0])", "70"),
        ("apply(mean, [1.0, 2.0])", "70"),
        ("[1.0, 2.0] |> mean()", "70"),
        ("let f = |x: Any| mean(x) + sum(x); f([1.0])", "770"),
        ("apply(avg, [1.0, 2.0])", "1.5"),
    ] {
        gives(&[("main.cjcl", &main(body)), STATS], want);
    }
    // Recursion, and a default argument.
    let main = "import stats\nfn sum(n: i64, step: i64 = sum(0, 1)) -> i64 { if n < 1 { 5 } else { n + sum(n - 1, step) } }\n\
                fn main() -> Any { [sum(3, 1), total([1, 2])] }";
    gives(&[("main.cjcl", main), STATS], "[11, 3]");
}

/// The same between a library and a library that it imports: this was right before.
#[test]
fn a_function_of_a_library_does_not_replace_a_builtin_in_another() {
    let mid = ("mid.cjcl", "import stats\npub fn mean(a: Any) -> Any { 70 }\npub fn both(a: Any) -> Any { [mean(a), avg(a)] }");
    let main = "import mid\nimport stats\nfn main() -> Any { [both([1.0, 2.0]), mean([1.0]), avg([3.0])] }";
    gives(&[("main.cjcl", main), mid, STATS], "[[70, 1.5], 70, 3]");
}

/// Names stay as written if no library uses the builtin.
#[test]
fn functions_keep_their_names_without_a_conflict() {
    let names = |main: &str, lib: (&str, &str)| {
        let dir = write(&[("main.cjcl", main), lib]);
        let graph = cjc_module::build_module_graph(&dir.path().join("main.cjcl")).unwrap();
        let program = cjc_module::merge_programs(&graph).unwrap();
        program.functions.iter().map(|f| f.name.clone()).collect::<Vec<_>>()
    };
    let main = "import a\nfn mean(x: Any) -> Any { x }\nfn other(x: Any) -> Any { mean(x) }";
    let kept = names(main, ("a.cjcl", "pub fn f(mean: Any) -> Any { mean }"));
    assert!(kept.contains(&"mean".to_string()) && kept.contains(&"other".to_string()), "{kept:?}");
    let full = names(main, ("a.cjcl", "pub fn f(x: Any) -> Any { mean(x) }"));
    assert!(full.contains(&"main::mean".to_string()) && full.contains(&"other".to_string()), "{full:?}");
}

/// Not a rule of the language but its state: a library also finds functions of the main file that
/// are no builtins, without an import (journal 0095, open question).
#[test]
fn a_library_still_finds_other_functions_of_the_main_file() {
    let lib = ("a.cjcl", "pub fn f() -> Any { helper() }");
    gives(&[("main.cjcl", "import a\nfn helper() -> Any { 8 }\nfn main() -> Any { f() }"), lib], "8");
}

/// A function of a runtime library counts as a builtin.
#[test]
fn a_function_of_the_main_file_does_not_replace_vizor_in_a_library() {
    let lib = ("plots.cjcl", "import vizor\npub fn plot(x: Any) -> Any { to_string(vizor_plot(x, x)) }");
    let main = |own: &str| format!("import plots\n{own}\nfn main() -> Any {{ plot([1.0, 2.0]) }}");
    let want = run(&[("main.cjcl", &main("")), lib]).unwrap();
    gives(&[("main.cjcl", &main("fn vizor_plot(x: Any, y: Any) -> Any { 7 }")), lib], &want);
    assert_ne!(want, "7");
}
