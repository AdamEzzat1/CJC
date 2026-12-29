//! `cjc.toml` and `cjcl pkg check` (Run 2, step A1; journal 0100).

use std::path::{Path, PathBuf};

use cjc_cli::commands::pkg::report;
use cjc_cli::pkg::exports::{find, open};
use cjc_cli::pkg::manifest::{Manifest, Trust};

const PACKAGE: &str = "[package]\nname = \"demo\"\nversion = \"0.1.0\"\n";

fn export(name: &str) -> String {
    format!(
        "\n[[export]]\nname = \"{name}\"\ntrust = \"Tested\"\ndeterminism = \"attested\"\nscope = \"Something.\"\nassumptions = []\n"
    )
}

fn error(text: &str) -> String {
    Manifest::parse(text).expect_err(text)
}

#[test]
fn a_manifest_is_read() {
    let hash = format!("sha256:{}", "0a".repeat(32));
    let text = format!(
        "{PACKAGE}\n[[export]]\nname = \"m.f\"\ntrust = \"Proven-Model\"\ndeterminism = \"attested\"\n\
         scope = \"One.\"\nassumptions = [\"n > 0\", \"b\"]\ncertificates = [\"certs/a.toml\"]\ncode_hash = \"{hash}\"\n{}",
        export("g")
    );
    let m = Manifest::parse(&text).unwrap();
    assert_eq!((m.name.as_str(), m.version.as_str(), m.exports.len()), ("demo", "0.1.0", 2));
    let f = &m.exports[0];
    assert_eq!((f.name.as_str(), f.trust, f.scope.as_str()), ("m.f", Trust::ProvenModel, "One."));
    assert_eq!(f.assumptions, ["n > 0", "b"]);
    assert_eq!(f.certificates, ["certs/a.toml"]);
    assert_eq!(f.code_hash.as_deref(), Some(hash.as_str()));
    assert_eq!((m.exports[1].code_hash.as_deref(), m.exports[1].certificates.len()), (None, 0));
}

#[test]
fn levels_are_ordered_and_have_the_names_of_the_design() {
    let names = Trust::DECLARED.map(Trust::name);
    assert_eq!(names, ["Tested", "Checked", "Bounded", "Proven-Model", "Proven-Code"]);
    assert!(Trust::DECLARED.windows(2).all(|w| w[0] < w[1]));
    assert!(Trust::DECLARED.iter().all(|t| *t > Trust::Unverified));
}

/// A wrong key must not be ignored: the claim would lose a condition.
#[test]
fn mistakes_in_a_manifest_are_errors() {
    let good = format!("{PACKAGE}{}", export("f"));
    Manifest::parse(&good).unwrap();
    for (old, new, want) in [
        ("assumptions = []", "assumption = []", "`assumptions` is missing"),
        ("assumptions = []", "assumptions = []\nnote = \"x\"", "export `f`: unknown key `note`"),
        ("assumptions = []", "assumptions = \"none\"", "`assumptions` must be an array, not string"),
        ("assumptions = []", "assumptions = [1]", "`assumptions` must be a string, not integer"),
        ("assumptions = []", "assumptions = [\"\"]", "`assumptions` is empty"),
        ("\"Something.\"", "\" \"", "export `f`: `scope` is empty"),
        ("scope = \"Something.\"\n", "", "`scope` is missing"),
        ("\"Tested\"", "\"tested\"", "unknown trust level `tested`; there are Tested, Checked, Bounded"),
        ("\"Tested\"", "\"Unverified\"", "unknown trust level `Unverified`"),
        ("trust = \"Tested\"\n", "", "`trust` is missing"),
        ("\"attested\"", "\"no\"", "only a function with `attested` can be exported"),
        ("determinism = \"attested\"\n", "", "`determinism` is missing"),
        ("name = \"f\"\n", "", "[[export]]: `name` is missing"),
        ("assumptions = []", "assumptions = []\ncode_hash = \"sha256:12\"", "64 hex digits"),
        ("assumptions = []", "assumptions = []\ncertificates = \"a\"", "`certificates` must be an array"),
        ("version = \"0.1.0\"\n", "", "[package]: `version` is missing"),
        ("version = \"0.1.0\"", "version = 1", "`version` must be a string, not integer"),
        ("version = \"0.1.0\"", "version = \"0.1.0\"\nauthor = \"x\"", "[package]: unknown key `author`"),
        ("[package]", "[packages]", "unknown table `[packages]`"),
        ("[[export]]", "[[exports]]", "unknown table `[[exports]]`"),
        ("[package]", "x = 1\n[package]", "before the first table"),
    ] {
        assert!(good.contains(old), "{old}");
        let e = error(&good.replacen(old, new, 1));
        assert!(e.contains(want), "{old} -> {new}: {e}");
    }
    assert_eq!(error(&export("f")), "`[package]` is missing");
    assert_eq!(error(&format!("{good}{}", export("f"))), "export `f` is listed twice");
    assert!(error(&format!("{good}\n[package]\nname = \"b\"\n")).contains("duplicate table"));
}

#[test]
fn names_and_versions() {
    let with = |old: &str, new: &str| Manifest::parse(&PACKAGE.replace(old, new));
    for name in ["a", "bastion", "cjc_stable", "x2"] {
        assert!(with("demo", name).is_ok(), "{name}");
    }
    for name in ["my-lib", "Demo", "2x", "_a", "a.b", "a b", "../a"] {
        assert!(with("demo", name).unwrap_err().contains("cannot be imported"), "{name}");
    }
    for version in ["0.0.0", "1.20.3"] {
        assert!(with("0.1.0", version).is_ok(), "{version}");
    }
    for version in ["1", "1.2", "1.2.3.4", "1.2.x", "01.2.3", "1..3", "v1.2.3", "1.2.-3"] {
        assert!(with("0.1.0", version).unwrap_err().contains("is not like 1.2.3"), "{version}");
    }
}

fn library(files: &[(&str, &str)]) -> (tempfile::TempDir, PathBuf) {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path().join("demo");
    for (name, text) in files {
        let path = root.join(name);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(path, text).unwrap();
    }
    (dir, root)
}

const MOD: (&str, &str) = ("mod.cjcl", "pub import demo.a\npub fn top(x: i64) -> i64 { x }\nfn hidden() -> i64 { 1 }");
const A: (&str, &str) = ("a.cjcl", "// pub fn comment()\npub fn f(x: i64) -> i64 { g(x) }\nfn g(x: i64) -> i64 { x }");
const B: (&str, &str) = ("deep/b.cjcl", "pub fn h() -> i64 { 2 }");
const DEEP: (&str, &str) = ("deep/mod.cjcl", "pub fn k() -> i64 { 3 }");

/// A file that `mod.cjcl` does not mention can still be imported.
#[test]
fn every_public_function_is_found() {
    let (_dir, root) = library(&[MOD, A, B, DEEP, ("notes.txt", "pub fn no() -> i64 { 1 }")]);
    let names: Vec<String> = find(&root).unwrap().functions.into_keys().collect();
    assert_eq!(names, ["a.f", "deep.b.h", "deep.k", "top"]);
}

#[test]
fn the_manifest_must_match_the_files() {
    let check = |package: &str, names: &[&str]| {
        let text: String = names.iter().map(|n| export(n)).collect();
        let (_dir, root) = library(&[MOD, A, ("cjc.toml", &format!("{package}{text}"))]);
        open(&root).unwrap().problems
    };
    assert_eq!(check(PACKAGE, &["a.f", "top"]), Vec::<String>::new());
    let missing = check(PACKAGE, &["top"]);
    assert!(missing.len() == 1 && missing[0].starts_with("`a.f` is `pub` in "), "{missing:?}");
    for wrong in ["a.g", "f", "a.nothing", "hidden"] {
        let p = check(PACKAGE, &["a.f", "top", wrong]);
        assert_eq!(p, [format!("the manifest lists `{wrong}`, but there is no such `pub fn`")]);
    }
    let renamed = check(&PACKAGE.replace("demo", "other"), &["a.f", "top"]);
    assert_eq!(renamed, ["the package is called `other`, its folder `demo`"]);
}

#[test]
fn files_that_cannot_be_read() {
    let manifest = format!("{PACKAGE}{}", export("a.f"));
    let (_dir, root) = library(&[A]);
    assert!(open(&root).unwrap_err().contains("cjc.toml"));
    let (_dir, root) = library(&[("a.cjcl", "pub fn f( {"), ("cjc.toml", &manifest)]);
    assert!(open(&root).unwrap_err().contains("does not parse"));
    let twice = [A, ("a/mod.cjcl", "pub fn f() -> i64 { 1 }"), ("cjc.toml", manifest.as_str())];
    let (_dir, root) = library(&twice);
    assert!(open(&root).unwrap_err().contains("`a.f` is defined twice"));
}

/// Other public things carry no level, and the report says so.
#[test]
fn types_and_methods_are_reported() {
    let types = "struct P { x: i64 }\nenum E { A, B }\nimpl P { fn len2(self: P) -> i64 { 1 } }\nlet limit = 3;\npub fn f() -> i64 { 1 }";
    let (_dir, root) = library(&[("t.cjcl", types), ("cjc.toml", &format!("{PACKAGE}{}", export("t.f")))]);
    let package = open(&root).unwrap();
    let others: Vec<&str> = package.found.others.iter().map(String::as_str).collect();
    assert_eq!(others, ["t.(method) len2", "t.E", "t.P", "t.limit"]);
    assert!(report(&package).contains("without a level (types, constants, methods): t.(method) len2, t.E"));
}

fn bastion() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("lib/bastion")
}

#[test]
fn bastions_manifest_matches_its_files() {
    let package = open(&bastion()).unwrap();
    assert_eq!(package.problems, Vec::<String>::new());
    assert_eq!(package.manifest.exports.len(), 56);
    assert!(package.found.others.is_empty());
    let text = report(&package);
    assert!(text.contains("claimed Tested        56"), "{text}");
    assert!(text.contains("The evidence for the levels was not checked."), "{text}");
}

/// Nothing in the repository supports more than Tested for Bastion yet, and BAS-2 is still open.
#[test]
fn bastion_does_not_claim_too_much() {
    let package = open(&bastion()).unwrap();
    for e in &package.manifest.exports {
        assert_eq!(e.trust, Trust::Tested, "{}", e.name);
        let known = e.assumptions.iter().any(|a| a.contains("BAS-2"));
        assert_eq!(known, e.name.starts_with("rolling."), "{}", e.name);
    }
}

#[test]
fn the_command() {
    let exe = env!("CARGO_BIN_EXE_cjcl");
    let run = |args: &[&str]| std::process::Command::new(exe).arg("pkg").args(args).output().unwrap();
    let ok = run(&["check", bastion().to_str().unwrap()]);
    assert_eq!(ok.status.code(), Some(0));
    assert!(String::from_utf8(ok.stdout).unwrap().starts_with("bastion 0.1.0: 56 functions\n"));
    let (_dir, root) = library(&[MOD, A, ("cjc.toml", &format!("{PACKAGE}{}", export("top")))]);
    let bad = run(&["check", root.to_str().unwrap()]);
    assert_eq!(bad.status.code(), Some(1));
    assert!(String::from_utf8(bad.stdout).unwrap().ends_with("The manifest does not match the files.\n"));
    assert_eq!(run(&["check", "no/such/folder"]).status.code(), Some(1));
    for wrong in [&[][..], &["verify"], &["check", "--fast"], &["check", "a", "b"]] {
        assert_eq!(run(wrong).status.code(), Some(2), "{wrong:?}");
    }
}
