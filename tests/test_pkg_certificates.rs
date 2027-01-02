//! `certs/attest.cjcl`, certificates and `cjcl pkg attest` (Run 2, step A3; journal 0103).

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use cjc_cli::pkg::{attest, references};
use cjc_cli::pkg::certificate::{now, read_all, supports, Certificate, Kind};
use cjc_cli::pkg::exports::{find, open};
use cjc_cli::pkg::hashes::{runtime_hash, text_hash};
use cjc_cli::pkg::manifest::Trust;

fn bastion() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("lib/bastion")
}

const MANIFEST: &str = "[package]\nname = \"demo\"\nversion = \"0.1.0\"\n\n[[export]]\nname = \"a.f\"\ntrust = \"Tested\"\n\
     determinism = \"attested\"\ncertificates = [\"certs/parity.toml\", \"certs/replay.toml\"]\nscope = \"F.\"\nassumptions = []\n";
const PROGRAM: &str = "import demo.a\nprint(f(1));\nprint(\"two\\nlines\");\n";

fn library(program: &str) -> (tempfile::TempDir, PathBuf) {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path().join("demo");
    std::fs::create_dir_all(root.join("certs")).unwrap();
    for (name, text) in [
        ("a.cjcl", "pub fn f(x: i64) -> i64 { g(x) }\nfn g(x: i64) -> i64 { x + 1 }"),
        ("b.cjcl", "fn unused() -> i64 { 1 }"),
        ("cjc.toml", MANIFEST),
        ("certs/attest.cjcl", program),
    ] {
        std::fs::write(root.join(name), text).unwrap();
    }
    (dir, root)
}

fn cjcl(args: &[&str]) -> (i32, String, String) {
    let out = std::process::Command::new(env!("CARGO_BIN_EXE_cjcl")).arg("pkg").args(args).output().unwrap();
    (out.status.code().unwrap(), String::from_utf8(out.stdout).unwrap(), String::from_utf8(out.stderr).unwrap())
}

#[test]
fn the_program_runs_in_every_way() {
    let (_dir, root) = library(PROGRAM);
    assert_eq!(attest::run(&root, &open(&root).unwrap()).unwrap(), ["2", "two\nlines"]);
    let (_dir, root) = library("import demo.a\nprint(1);\n");
    let e = attest::run(&root, &open(&root).unwrap()).unwrap_err();
    assert_eq!(e, "certs/attest.cjcl does not use a.f");
    // The name in a comment, a text or a local variable is not a use.
    let (_dir, root) = library("import demo.a\n// f(1)\nfn h(f: i64) -> i64 { f }\nprint(\"f(1)\", h(1));\n");
    assert!(attest::run(&root, &open(&root).unwrap()).unwrap_err().contains("does not use a.f"));
    let (_dir, root) = library("import demo.a\nprint(f(1), [1][5]);\n");
    assert!(attest::run(&root, &open(&root).unwrap()).unwrap_err().starts_with("certs/attest.cjcl in cjc-eval: "));
}

#[test]
fn every_executor_is_compared() {
    let (_dir, root) = library(PROGRAM);
    let runs = attest::outputs(&root, &open(&root).unwrap()).unwrap();
    assert_eq!(runs.iter().map(|(way, _)| *way).collect::<Vec<_>>(), ["cjc-eval", "MIR", "optimized MIR"]);
    assert_eq!(attest::agree(runs.clone()).unwrap(), ["2", "two\nlines"]);
    for (wrong, way) in [(1, "MIR"), (2, "optimized MIR")] {
        let mut runs = runs.clone();
        runs[wrong].1[0] = "3".into();
        assert_eq!(attest::agree(runs).unwrap_err(), format!("cjc-eval and {way} disagree, line 1: `2` and `3`"));
    }
    assert!(attest::agree(Vec::new()).is_err());
}

/// No program is known whose result depends on the number of threads, so this one is invented.
#[test]
fn one_and_eight_threads_are_compared() {
    let e = attest::same_with_threads(|threads| Ok(format!("same\n{threads}\n"))).unwrap_err();
    assert_eq!(e, "1 and 8 threads disagree, line 2: `1` and `8`");
    assert_eq!(attest::same_with_threads(|_| Ok("same\n".into())).unwrap(), "same\n");
    let fails = |at: &'static str| move |threads: &str| if threads == at { Err(at.to_string()) } else { Ok(String::new()) };
    assert_eq!(attest::same_with_threads(fails("1")).unwrap_err(), "1");
    assert_eq!(attest::same_with_threads(fails("8")).unwrap_err(), "8");
}

#[test]
fn the_first_difference_is_shown() {
    let v = |s: &str| s.split(' ').map(str::to_string).collect::<Vec<_>>();
    assert_eq!(attest::difference(&v("a b"), &v("a b")), None);
    assert_eq!(attest::difference(&v("a b c"), &v("a x y")).unwrap(), "line 2: `b` and `x`");
    assert_eq!(attest::difference(&v("a"), &v("a b")).unwrap(), "1 and 2 lines");
}

/// The evidence is no part of the library: it changes no hash and exports nothing.
#[test]
fn the_folder_with_the_evidence_is_not_the_library() {
    let (_dir, root) = library(PROGRAM);
    let before = open(&root).unwrap();
    std::fs::write(root.join("certs/more.cjcl"), "pub fn extra() -> i64 { 1 }\nprint(1);").unwrap();
    let after = open(&root).unwrap();
    assert_eq!((before.hashes, before.problems.len()), (after.hashes, 0));
    assert_eq!(find(&root).unwrap().modules.into_keys().collect::<Vec<_>>(), ["a", "b"]);
}

#[test]
fn the_command_records_and_compares() {
    let (_dir, root) = library(PROGRAM);
    let folder = root.to_str().unwrap();
    let (code, out, err) = cjcl(&["attest", folder]);
    assert_eq!(code, 0, "{err}");
    let first = "1 functions, 3 lines: the same bits in cjc-eval, MIR and optimized MIR, with 1 and 8 threads\n";
    let hash = text_hash("2\ntwo\nlines\n");
    assert_eq!(out, format!("{first}{hash}\nThere is no recorded result (`--write`).\n"));
    assert!(cjcl(&["trust", folder]).2.contains("cannot read certs/parity.toml"));

    let (code, out, _) = cjcl(&["attest", "--write", folder]);
    assert!(code == 0 && out.ends_with("written: certs/parity.toml\nwritten: certs/replay.toml\n"), "{out}");
    assert!(cjcl(&["attest", folder]).1.ends_with("This is the recorded result.\n"));
    let package = open(&root).unwrap();
    let certificates = read_all(&root, &package).unwrap();
    let now = now(&root, &package, &certificates).unwrap();
    for (path, kind) in [("certs/parity.toml", Kind::Parity), ("certs/replay.toml", Kind::Replay)] {
        let c = &certificates[path];
        assert_eq!((c.kind, &c.functions, &c.result_hash), (kind, &package.hashes, &hash));
        assert_eq!(Some(c.runtime_hash.as_str()), runtime_hash());
        assert_eq!((c.evidence.as_str(), &c.evidence_hash), (attest::PROGRAM, &text_hash(PROGRAM)));
        assert_eq!((&now.runtime_hash, &now.evidence[&c.evidence]), (&c.runtime_hash, &c.evidence_hash));
        assert_eq!(Certificate::parse(&c.text()).as_ref(), Ok(c));
    }

    std::fs::write(root.join("a.cjcl"), "pub fn f(x: i64) -> i64 { x + 2 }").unwrap();
    let (code, _, err) = cjcl(&["attest", folder]);
    assert!(code == 1 && err.contains(&format!("The recorded result is another one: {hash}")), "{err}");
}

/// The whole way: record, change something, and see what is left.
#[test]
fn trust_is_lost_with_a_change() {
    let (_dir, root) = library(PROGRAM);
    let folder = root.to_str().unwrap();
    let note = "The certificates were compared with the code, not checked again.\n";
    let good = (0, format!("1 functions, 0 worth less than declared\n{note}"));
    let bad = (1, format!("a.f: Tested, but worth Unverified\n1 functions, 1 worth less than declared\n{note}"));
    let trust = || {
        let (code, out, err) = cjcl(&["trust", folder]);
        assert_eq!(err, "");
        (code, out)
    };
    assert_eq!(cjcl(&["attest", "--write", folder]).0, 0);
    assert_eq!(trust(), bad, "parity and replay only repeat what the code gives");
    let references = "a ; f(1) ; 2 ; 0\n";
    let parity = std::fs::read_to_string(root.join("certs/parity.toml")).unwrap();
    let tests = parity
        .replace("kind = \"parity\"", "kind = \"tests\"")
        .replace("certs/attest.cjcl", "certs/references.txt")
        .replace(&text_hash(PROGRAM), &text_hash(references));
    std::fs::write(root.join("certs/references.txt"), references).unwrap();
    std::fs::write(root.join("certs/tests.toml"), tests).unwrap();
    let named = std::fs::read_to_string(root.join("cjc.toml")).unwrap();
    let named = named.replace("\"certs/replay.toml\"", "\"certs/replay.toml\", \"certs/tests.toml\"");
    std::fs::write(root.join("cjc.toml"), named).unwrap();
    assert_eq!(trust(), good);
    for (file, old, new) in [
        ("a.cjcl", "x + 1", "1 + x"),
        ("certs/attest.cjcl", "f(1)", "f(2)"),
        ("certs/references.txt", "f(1)", "f(2)"),
        ("certs/tests.toml", "runtime_hash = \"sha256:", "runtime_hash = \"sha256:0000"),
    ] {
        let text = std::fs::read_to_string(root.join(file)).unwrap();
        let mut edited = text.replacen(old, new, 1);
        if new.ends_with("0000") {
            // The same length, or it is no hash at all.
            let at = edited.find("sha256:0000").unwrap() + 11 + 60;
            edited.replace_range(at..at + 4, "");
        }
        assert_ne!(edited, text);
        std::fs::write(root.join(file), edited).unwrap();
        assert_eq!(trust(), bad, "{file}");
        std::fs::write(root.join(file), text).unwrap();
        assert_eq!(trust(), good, "{file}");
    }
}

fn text() -> String {
    let h = |c: &str| format!("sha256:{}", c.repeat(64));
    format!(
        "[certificate]\nkind = \"parity\"\ntool = \"cjcl 0.1.11\"\nevidence = \"certs/attest.cjcl\"\nevidence_hash = \"{}\"\n\
         result_hash = \"{}\"\nruntime_hash = \"{}\"\n\n[[function]]\nname = \"a.f\"\ncode_hash = \"{}\"\n",
        h("1"), h("2"), h("3"), h("4")
    )
}

#[test]
fn mistakes_in_a_certificate_are_errors() {
    Certificate::parse(&text()).unwrap();
    let again = text().split("\n\n").nth(1).unwrap().to_string();
    for (old, new, want) in [
        ("\"parity\"", "\"trust-me\"", "unknown kind `trust-me`; there are parity, replay, tests"),
        ("tool = \"cjcl 0.1.11\"\n", "", "`tool` is missing"),
        ("tool =", "command = \"rm\"\ntool =", "unknown key `command`"),
        ("sha256:1", "sha256:x", "`evidence_hash` is not"),
        ("sha256:2", "2", "`result_hash` is not"),
        ("sha256:3", "3", "`runtime_hash` is not"),
        ("sha256:4", "4", "`code_hash` is not"),
        ("certs/attest.cjcl", "../other/a.cjcl", "is not a path below"),
        ("certs/attest.cjcl", "/etc/passwd", "is not a path below"),
        ("certs/attest.cjcl", "C:/a.cjcl", "is not a path below"),
        ("[[function]]", "theorems = [\"a\"]\n[[function]]", "kinds `lean` and `bound` have `theorems`, and no other has"),
        ("\"parity\"", "\"lean\"", "kinds `lean` and `bound` have `theorems`, and no other has"),
        ("\"parity\"", "\"lean\"\ntheorems = [\"a] do x\"]", "`a] do x` is not a name of a theorem"),
        ("\"parity\"", "\"lean\"\ntheorems = [\"a..b\"]", "`a..b` is not a name of a theorem"),
        ("[certificate]", "[certificat]", "unknown table `[certificat]`"),
        ("[[function]]", "[[functions]]", "unknown table `[[functions]]`"),
        ("[certificate]", "x = 1\n[certificate]", "before the first table"),
        (&again, "", "no `[[function]]`"),
        (&again, &format!("{again}\n{again}"), "`a.f` is listed twice"),
    ] {
        assert!(text().contains(old), "{old}");
        let e = Certificate::parse(&text().replacen(old, new, 1)).expect_err(new);
        assert!(e.contains(want), "{old} -> {new}: {e}");
    }
}

#[test]
fn a_manifest_cannot_name_a_file_outside() {
    let (_dir, root) = library(PROGRAM);
    std::fs::write(root.join("cjc.toml"), MANIFEST.replace("certs/parity.toml", "../parity.toml")).unwrap();
    let e = read_all(&root, &open(&root).unwrap()).unwrap_err();
    assert!(e.contains("`../parity.toml` is not a path below the package's folder"), "{e}");
}

/// The table in section 5 of the design.
#[test]
fn levels_need_their_evidence() {
    use Kind::*;
    let best = |kinds: &[Kind]| {
        let kinds = BTreeSet::from_iter(kinds.iter().copied());
        Trust::DECLARED.into_iter().filter(|t| supports(&kinds, *t)).collect::<Vec<_>>()
    };
    assert_eq!(best(&[]), []);
    assert_eq!(best(&[Parity]), []);
    assert_eq!(best(&[Tests, Replay, Lean, Scholium, Bound]), []);
    // Both are true for a function that always returns 0.
    assert_eq!(best(&[Parity, Replay]), []);
    assert_eq!(best(&[Replay, Tests]), []);
    assert_eq!(best(&[Parity, Tests]), [Trust::Tested]);
    assert_eq!(best(&[Parity, Tests, Scholium]), [Trust::Tested, Trust::Checked]);
    assert_eq!(best(&[Parity, Replay, Bound]), []);
    assert_eq!(best(&[Parity, Tests, Bound]), [Trust::Tested, Trust::Bounded]);
    assert_eq!(best(&[Parity, Replay, Lean]), []);
    assert_eq!(best(&[Parity, Tests, Lean]), [Trust::Tested, Trust::ProvenModel]);
    assert_eq!(best(&Kind::ALL), Trust::DECLARED[..4]);
}

/// The recorded result holds on every platform. If a change of the runtime changes these bits on
/// purpose, run `cjcl pkg verify --write lib/bastion`.
#[test]
fn bastion_prints_the_recorded_bits() {
    let package = open(&bastion()).unwrap();
    let output = attest::run(&bastion(), &package).unwrap();
    let calls = include_str!("../lib/bastion/certs/references.txt").lines().count();
    assert_eq!(output.len(), calls + 1);
    let certificates: BTreeMap<String, Certificate> = read_all(&bastion(), &package).unwrap();
    let references = references::run(&bastion(), &package, "certs/references.txt").unwrap();
    assert_eq!(references.len(), calls);
    assert_eq!(certificates.values().map(|c| c.kind).collect::<Vec<_>>(), [Kind::Parity, Kind::Replay, Kind::Tests]);
    for (path, c) in &certificates {
        let lines = if c.kind == Kind::Tests { &references } else { &output };
        assert_eq!(c.result_hash, text_hash(&(lines.join("\n") + "\n")), "{path}");
        assert_eq!(c.functions, package.hashes, "{path}: run `cjcl pkg verify --write lib/bastion`");
        let program = std::fs::read_to_string(bastion().join(&c.evidence)).unwrap();
        assert_eq!(c.evidence_hash, text_hash(&program), "{path}");
    }
}
