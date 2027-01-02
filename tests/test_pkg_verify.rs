//! `cjcl pkg verify`: the evidence is run again (Run 2, step A4; journal 0104).
//!
//! Lean, Z3 and Scholium are not on every computer. Without a tool, a test checks that its
//! certificate does not count. `CJC_REQUIRE_TOOLS=lean,z3` makes a missing tool an error; the CI job
//! "Library Evidence" sets it.

use std::path::{Path, PathBuf};
use std::process::Command;

use cjc_cli::pkg::references::parse;
use cjc_cli::pkg::tools;
use cjc_cli::pkg::{exports, hashes};

const CODE: &str = "pub fn f(x: f64) -> f64 { g(x) + 1.0 }\npub fn g(x: f64) -> f64 { x * 2.0 }";
const ATTEST: &str = "import demo.a\nprint(f(1.0), g(1.0));\n";
const REFERENCES: &str = "# f and g\na ; f(1.0) ; 3 ; 1e-12\n\na ; g(0.001) ; 0.002 ; 1e-12 rel\n";
const PARITY: &str = "\"certs/parity.toml\", \"certs/replay.toml\"";
const TESTED: &str = "\"certs/parity.toml\", \"certs/replay.toml\", \"certs/tests.toml\"";

struct Library {
    dir: tempfile::TempDir,
    root: PathBuf,
}

/// A certificate as an author begins it. The hashes that only a person can vouch for are right: those of
/// the code, and for a proof also that of the runtime. The others are zeros.
fn certificate(root: &Path, kind: &str, evidence: &str, more: &str) -> String {
    let zero = format!("sha256:{}", "0".repeat(64));
    let runtime = if matches!(kind, "lean" | "bound" | "z3") { hashes::runtime_hash().unwrap() } else { &zero };
    let mut text = format!(
        "[certificate]\nkind = \"{kind}\"\ntool = \"none\"\nevidence = \"{evidence}\"\nevidence_hash = \"{zero}\"\n\
         result_hash = \"{zero}\"\nruntime_hash = \"{runtime}\"\n{more}"
    );
    for (name, hash) in hashes::code_hashes(root, &exports::find(root).unwrap()).unwrap() {
        text += &format!("\n[[function]]\nname = \"{name}\"\ncode_hash = \"{hash}\"\n");
    }
    text
}

impl Library {
    /// `level` and certificates are the same for both functions.
    fn new(level: &str, certificates: &str) -> Library {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().join("demo");
        std::fs::create_dir_all(root.join("certs")).unwrap();
        let mut manifest = "[package]\nname = \"demo\"\nversion = \"0.1.0\"\n".to_string();
        for name in ["f", "g"] {
            manifest += &format!(
                "\n[[export]]\nname = \"a.{name}\"\ntrust = \"{level}\"\ndeterminism = \"attested\"\n\
                 certificates = [{certificates}]\nscope = \"F.\"\nassumptions = []\n"
            );
        }
        let library = Library { dir, root };
        library.write("cjc.toml", &manifest);
        library.write("a.cjcl", CODE);
        library.write("certs/attest.cjcl", ATTEST);
        library.write("certs/references.txt", REFERENCES);
        for kind in ["parity", "replay"] {
            let text = certificate(&library.root, kind, "certs/attest.cjcl", "");
            library.write(&format!("certs/{kind}.toml"), &text);
        }
        library.write("certs/tests.toml", &certificate(&library.root, "tests", "certs/references.txt", ""));
        library
    }

    /// With one more certificate, `certs/more.toml`, for `evidence` in `certs/FILE`.
    fn with(level: &str, kind: &str, file: &str, evidence: &str, more: &str) -> Library {
        // The tests for these kinds add `tests` themselves, or show what is missing without it.
        let first = if matches!(kind, "tests" | "lean" | "bound") { PARITY } else { TESTED };
        let library = Library::new(level, &format!("{first}, \"certs/more.toml\""));
        let file = format!("certs/{file}");
        library.write(&file, evidence);
        library.write("certs/more.toml", &certificate(&library.root, kind, &file, more));
        library
    }

    fn write(&self, name: &str, text: &str) {
        std::fs::write(self.root.join(name), text).unwrap();
    }

    fn read(&self, name: &str) -> String {
        std::fs::read_to_string(self.root.join(name)).unwrap()
    }

    fn edit(&self, name: &str, old: &str, new: &str) {
        let text = self.read(name);
        assert!(text.contains(old), "{name}: {old}");
        self.write(name, &text.replacen(old, new, 1));
    }

    fn cache(&self) -> PathBuf {
        self.dir.path().join("cache")
    }

    fn pkg(&self, args: &[&str]) -> (i32, String) {
        let mut command = Command::new(env!("CARGO_BIN_EXE_cjcl"));
        command.arg("pkg").args(args).arg(&self.root).env("CJC_CACHE_DIR", self.cache());
        let out = command.output().unwrap();
        let text = |bytes: Vec<u8>| String::from_utf8(bytes).unwrap();
        (out.status.code().unwrap(), text(out.stdout) + &text(out.stderr))
    }

    fn renew(&self) {
        let (code, out) = self.pkg(&["verify", "--write"]);
        assert_eq!(code, 0, "{out}");
    }

    /// The line about one certificate.
    fn line(&self, args: &[&str], path: &str) -> (i32, String) {
        let (code, out) = self.pkg(args);
        let line = out.lines().find(|l| l.contains(&format!("  {path}: ")));
        (code, line.unwrap_or_else(|| panic!("no {path} in {out}")).split_once(".toml: ").unwrap().1.to_string())
    }
}

/// Is the tool here? If the environment says that it must be, its absence is an error.
fn has(name: &str) -> bool {
    let found = match name {
        "lean" => tools::lean().map(|_| ()),
        "z3" => tools::z3().map(|_| ()),
        _ => tools::scholium().map(|_| ()),
    };
    let required = std::env::var("CJC_REQUIRE_TOOLS").unwrap_or_default();
    if let Err(why) = &found {
        assert!(!required.split(',').any(|r| r == name), "{name} is required: {why:?}");
        eprintln!("{name} is not here: {why:?}");
    }
    found.is_ok()
}

#[test]
fn good_evidence_passes_and_is_remembered() {
    let library = Library::with("Tested", "tests", "references.txt", REFERENCES, "");
    library.renew();
    let fresh = "\
parity    certs/parity.toml: passed: 1 lines, equal in every executor with 1 and 8 threads
replay    certs/replay.toml: passed: 1 lines, equal to the recorded ones
tests     certs/more.toml: passed: 2 calls against other software, the widest tolerance is 1e-12
2 functions, 0 worth less than declared
";
    let sorted = |text: &str| {
        let mut lines: Vec<String> = text.lines().map(str::to_string).collect();
        lines.sort();
        lines
    };
    let (code, out) = library.pkg(&["verify", "--no-cache"]);
    assert_eq!((code, sorted(&out)), (0, sorted(fresh)));
    let (code, out) = library.pkg(&["verify"]);
    assert_eq!((code, sorted(&out)), (0, sorted(&fresh.replace("passed:", "passed earlier:"))));
    // Nothing changed, so nothing is written.
    let (_, out) = library.pkg(&["verify", "--write"]);
    assert!(!out.contains("renewed"), "{out}");
}

/// What hashes alone cannot see: the certificate fits the code, but is not true.
#[test]
fn an_invented_result_is_refused() {
    let library = Library::new("Tested", TESTED);
    library.renew();
    let recorded = hashes::text_hash("3 2\n");
    assert!(library.read("certs/replay.toml").contains(&recorded));
    library.edit("certs/parity.toml", &recorded, &hashes::text_hash("4 2\n"));
    library.edit("certs/replay.toml", &recorded, &hashes::text_hash("4 2\n"));
    assert_eq!(library.pkg(&["trust"]).0, 0, "`trust` compares only the hashes of code");
    for args in [&["verify"][..], &["verify", "--no-cache"]] {
        let (code, line) = library.line(args, "certs/replay.toml");
        assert!(code == 1 && line.starts_with("FAILED: the result is sha256:"), "{line}");
    }
    assert!(library.pkg(&["verify"]).1.contains("a.f: Tested, but worth Unverified"));
}

#[test]
fn a_change_makes_a_certificate_old() {
    let library = Library::new("Tested", TESTED);
    library.renew();
    let line = |library: &Library| library.line(&["verify"], "certs/parity.toml");

    library.edit("a.cjcl", "* 2.0", "* 3.0"); // in `g`, which `f` calls
    assert_eq!(line(&library), (1, "OLD: `a.f` and 1 more are other functions now".into()));
    library.write("a.cjcl", CODE);
    assert_eq!(line(&library).0, 0);

    library.write("certs/attest.cjcl", &ATTEST.replace("1.0", "2.0"));
    assert_eq!(line(&library), (1, "OLD: certs/attest.cjcl is another one now".into()));
    std::fs::remove_file(library.root.join("certs/attest.cjcl")).unwrap();
    assert_eq!(line(&library), (1, "FAILED: cannot read certs/attest.cjcl".into()));
    library.write("certs/attest.cjcl", ATTEST);

    let runtime = hashes::runtime_hash().unwrap();
    library.edit("certs/parity.toml", runtime, &format!("sha256:{}", "1".repeat(64)));
    assert_eq!(line(&library), (1, "OLD: the runtime is another one now".into()));
    library.renew();
    assert_eq!(line(&library).0, 0);
}

/// The evidence covers many functions, and only the one that changed loses its level.
#[test]
fn an_edit_lowers_only_the_functions_that_reach_it() {
    let library = Library::with("Tested", "tests", "references.txt", REFERENCES, "");
    library.renew();
    // `f` changes and `g`, which it calls, does not. The results stay the same.
    library.edit("a.cjcl", "g(x) + 1.0", "1.0 + g(x)");
    let (code, out) = library.pkg(&["verify"]);
    assert_eq!(code, 1, "{out}");
    assert_eq!(out.matches(": passed: ").count(), 3, "{out}");
    assert_eq!(out.matches("; but `a.f` is another function now\n").count(), 3, "{out}");
    assert!(out.ends_with("a.f: Tested, but worth Unverified\n2 functions, 1 worth less than declared\n"), "{out}");
    // With another result, nobody knows which function it comes from.
    library.edit("a.cjcl", "1.0 + g(x)", "1.5 + g(x)");
    let (code, line) = library.line(&["verify"], "certs/replay.toml");
    let want = "OLD: `a.f` is another function now, and the result is not the recorded one";
    assert_eq!((code, line.as_str()), (1, want));
    assert!(library.pkg(&["verify"]).1.contains("2 functions, 2 worth less than declared"));
}

/// A manifest whose `code_hash` is old is a problem too, though no level rests on it.
#[test]
fn an_old_hash_in_the_manifest_is_shown() {
    let library = Library::new("Tested", TESTED);
    library.renew();
    assert_eq!(library.pkg(&["hash", "--write"]).0, 0);
    assert_eq!(library.pkg(&["verify"]).0, 0);
    library.edit("a.cjcl", "* 2.0", "* 3.0");
    library.edit("certs/attest.cjcl", "f(1.0)", "f(1.5)");
    library.edit("certs/references.txt", "f(1.0) ; 3 ", "f(1.0) ; 4 ");
    library.edit("certs/references.txt", "; 0.002 ;", "; 0.003 ;");
    let (code, out) = library.pkg(&["verify", "--write"]);
    assert!(code == 1 && out.contains("problem: the code of `a.g` is not the one that the manifest names"), "{out}");
    assert!(out.contains("0 worth less"), "{out}");
}

#[test]
fn wrong_results_and_missing_calls_fail() {
    let failing = |references: &str| {
        let library = Library::with("Tested", "tests", "references.txt", references, "");
        let (code, out) = library.pkg(&["verify", "--write"]);
        assert_eq!(code, 1, "{out}");
        let line = out.lines().find(|l| l.starts_with("not renewed: certs/more.toml: "));
        line.unwrap_or_else(|| panic!("{out}"))["not renewed: certs/more.toml: ".len()..].to_string()
    };
    let g = "a ; g(1.0) ; 2 ; 1e-12\n";
    let e = failing(&format!("a ; f(1.0) ; 3.1 ; 1e-12\n{g}"));
    assert!(e.ends_with("certs/references.txt: f(1.0) is 3, expected [3.1]"), "{e}");
    assert_eq!(failing(g), "certs/references.txt does not call `a.f`");
    let e = failing(&format!("a ; f(1.0) ; 3 ; 1e-12\na ; abs(-1.0) ; 1 ; 0\n{g}"));
    assert!(e.contains("`a.abs` is no function of the library"), "{e}");
    assert_eq!(failing("a ; f(1.0) ; 3"), "certs/references.txt, line 1: not `module ; call ; numbers ; tolerance`");
}

#[test]
fn references_are_compared_as_described() {
    let one = |line: &str| parse(line).unwrap().remove(0);
    // Absolute below 1, relative above.
    let r = one("m ; f(1) ; 0.001, 100 ; 0.01");
    assert_eq!(r.function(), "m.f");
    assert!(r.matches("[0.0109, 100.9]") && !r.matches("[0.0111, 100]") && !r.matches("[0.001, 101.1]"));
    let r = one("mod ; f(1) ; 0.001 ; 0.01 rel");
    assert_eq!(r.function(), "f");
    assert!(r.matches("0.001009") && !r.matches("0.00102"));
    let r = one("m ; f(1) ; nan,inf ; 0");
    assert!(r.matches("[NaN, inf]") && !r.matches("[NaN, -inf]") && !r.matches("[1, inf]"));
    // Another number of results, and a text.
    assert!(!r.matches("[NaN]") && !r.matches("[NaN, inf, 1]") && !r.matches("error") && !r.matches(""));
    for (text, want) in [
        ("m ; f(1) ; 1 ; inf", "line 1: the tolerance is not a finite number"),
        ("m ; f(1) ; 1 ; -1", "line 1: the tolerance is not a finite number"),
        ("m ; f(1) ; 1 ; nan", "line 1: the tolerance is not a finite number"),
        ("m ; f(1) ; 1 ; x", "line 1: the tolerance is no number"),
        ("\nm ; f(1) ; one ; 0", "line 2: the expected result is not a list of numbers"),
        ("# nothing\n", "no call"),
    ] {
        assert!(parse(text).unwrap_err().starts_with(want), "{text}");
    }
}

/// An entry counts only for exactly the same code, evidence, runtime and tool, and only passes are
/// kept.
#[test]
fn the_cache_does_not_hide_a_change() {
    let library = Library::new("Tested", TESTED);
    library.renew();
    let entries = || {
        let files = std::fs::read_dir(library.cache()).unwrap().map(|f| f.unwrap().path());
        let mut files: Vec<PathBuf> = files.collect();
        files.sort();
        files
    };
    assert_eq!(entries().len(), 3);
    // The text of another entry under this name.
    let good: Vec<String> = entries().iter().map(|f| std::fs::read_to_string(f).unwrap()).collect();
    for (file, text) in entries().iter().zip(&good) {
        std::fs::write(file, text.replacen("a.f sha256:", "a.f sha256:0", 1)).unwrap();
    }
    assert!(library.line(&["verify"], "certs/parity.toml").1.starts_with("passed: "));
    assert!(library.line(&["verify"], "certs/parity.toml").1.starts_with("passed earlier: "));

    // `f` fails now, in the attest program.
    library.edit("a.cjcl", "g(x) + 1.0", "[g(x)][5]");
    for _ in 0..2 {
        let (code, out) = library.pkg(&["verify", "--write"]);
        assert!(code == 1 && out.contains("not renewed: certs/parity.toml: with 1 threads: "), "{out}");
    }
    assert_eq!(entries().len(), 3);
    // Without the cache nothing is read or written.
    library.write("a.cjcl", CODE);
    std::fs::remove_dir_all(library.cache()).unwrap();
    assert_eq!(library.pkg(&["verify", "--no-cache"]).0, 0);
    assert!(!library.cache().exists());
}

#[test]
fn a_stronger_function_names_the_weaker_ones_it_uses() {
    let library = Library::new("Tested", TESTED);
    library.edit("cjc.toml", "trust = \"Tested\"", "trust = \"Checked\""); // `f`, which calls `g`
    let want = "`a.f` claims Checked, but uses `a.g`, which claims Tested; `assumptions` must name it";
    assert!(library.pkg(&["check"]).1.contains(want));
    assert_eq!(library.pkg(&["verify"]), (1, format!("error: {want}\n")));
    // Another name that contains it is not enough.
    library.edit("cjc.toml", "assumptions = []", "assumptions = [\"a.g2 is right\"]");
    assert!(library.pkg(&["check"]).1.contains(want));
    library.edit("cjc.toml", "a.g2 is right", "The error of a.g.");
    assert!(!library.pkg(&["check"]).1.contains("assumptions"));
}

#[test]
fn unknown_options_are_refused() {
    let library = Library::new("Tested", TESTED);
    for args in [&["verify", "--fast"][..], &["trust", "--write"], &["hash", "--no-cache"], &["verfy"]] {
        let (code, out) = library.pkg(args);
        assert!(code == 2 && out.contains("Usage: cjcl pkg check"), "{args:?}: {out}");
    }
}

const PROOF: &str = "\
theorem one (x y : Nat) : x + y = y + x := Nat.add_comm x y
theorem Two.two' (a b : Prop) (h : a ↔ b) : a = b := propext h
theorem classical (p : Prop) : p ∨ ¬p := Classical.em p
theorem unfinished (x : Nat) : x = 1 := sorry
axiom mine : 1 = 2
theorem assumed : 1 = 2 := mine
def number : Nat := 1
theorem computed : 10 * 10 = 100 := by native_decide
";

fn lean_library(proof: &str, theorems: &str) -> Library {
    Library::with("Proven-Model", "lean", "proof.lean", proof, &format!("theorems = [{theorems}]\n"))
}

fn refusal(library: &Library) -> String {
    let (code, out) = library.pkg(&["verify", "--write"]);
    assert_eq!(code, 1, "{out}");
    let line = out.lines().find(|l| l.starts_with("not renewed: certs/more.toml: "));
    line.unwrap_or_else(|| panic!("{out}"))["not renewed: certs/more.toml: ".len()..].to_string()
}

#[test]
fn lean_checks_a_proof() {
    let library = lean_library(PROOF, "\"one\", \"Two.two'\"");
    if !has("lean") {
        assert_eq!(refusal(&library), format!("{} is not installed", tools::LEAN));
        // Zeros are an old certificate; with the right hashes the tool is what is missing.
        let zeros = format!("evidence_hash = \"sha256:{}\"", "0".repeat(64));
        library.edit("certs/more.toml", &zeros, &format!("evidence_hash = \"{}\"", hashes::text_hash(PROOF)));
        assert!(library.line(&["verify"], "certs/more.toml").1.starts_with("NOT CHECKED HERE: "));
        return;
    }
    let (code, out) = library.pkg(&["verify", "--write"]);
    assert!(out.contains("lean      certs/more.toml: passed earlier: about a model: one, Two.two'"), "{out}");
    // Without tests against other results a proof about a model is worth nothing.
    assert!(code == 1 && out.contains("a.f: Proven-Model, but worth Unverified"), "{out}");
    let text = library.read("certs/more.toml");
    assert!(text.contains("tool = \"leanprover/lean4:v4.36.0\"") && text.contains("[\"one\", \"Two.two'\"]"), "{text}");
    assert!(text.contains(&hashes::text_hash("one: \nTwo.two': propext\n")), "{text}");

    // The proof stays as it is, but the code changed. Only a person can say whether they still fit.
    library.edit("a.cjcl", "* 2.0", "* 3.0");
    assert!(refusal(&library).starts_with("`a.f` changed. If the proof still describes it"));
}

/// A bound on the rounding error is a theorem about a model, so the same rules hold (journal 0112).
#[test]
fn lean_checks_a_bound() {
    let theorems = "theorems = [\"one\"]\n";
    let library = Library::with("Bounded", "bound", "proof.lean", PROOF, theorems);
    if !has("lean") {
        assert_eq!(refusal(&library), format!("{} is not installed", tools::LEAN));
        return;
    }
    let (code, out) = library.pkg(&["verify", "--write"]);
    assert!(out.contains("bound     certs/more.toml: passed earlier: about a model: one"), "{out}");
    // Nothing compares the model with the code yet.
    assert!(code == 1 && out.contains("a.f: Bounded, but worth Unverified"), "{out}");
    library.write("certs/tests.toml", &certificate(&library.root, "tests", "certs/references.txt", ""));
    let old = library.read("cjc.toml");
    library.write("cjc.toml", &old.replace("\"certs/more.toml\"", "\"certs/more.toml\", \"certs/tests.toml\""));
    library.renew();
    // Without the proof the level is gone.
    library.write("certs/proof.lean", "theorem one : 1 = 1 := sorry\n");
    assert!(refusal(&library).contains("sorry"));
}

/// The model can be one of Rust code, which no hash of a function covers (journal 0110).
#[test]
fn a_proof_is_not_renewed_for_another_runtime() {
    let library = lean_library(PROOF, "\"one\"");
    let now = hashes::runtime_hash().unwrap();
    let old = format!("sha256:{}", "1".repeat(64));
    library.edit("certs/more.toml", now, &old);
    library.edit("certs/parity.toml", &"0".repeat(64), &"1".repeat(64));
    let before = library.read("certs/more.toml");
    let e = refusal(&library);
    assert_eq!(e, "the runtime changed. If the proof still describes it, write its hash from `cjcl pkg hash` into the certificate");
    assert_eq!(library.read("certs/more.toml"), before);
    // Evidence that runs the code itself needs nobody's word.
    assert!(library.read("certs/parity.toml").contains(now));
    let (code, line) = library.line(&["verify"], "certs/more.toml");
    assert!(code == 1 && line.starts_with("OLD: the runtime is another one now"), "{line}");
    // A person looked, and says so.
    library.edit("certs/more.toml", &old, now);
    if has("lean") {
        assert!(library.pkg(&["verify", "--write"]).1.contains("renewed: certs/more.toml"));
    }
}

#[test]
fn lean_refuses_what_is_not_proved() {
    if !has("lean") {
        return;
    }
    // Lean itself is told not to look: only the second check of the compiled file sees this.
    let forged = "\
import Lean
open Lean
set_option debug.skipKernelTC true in
#eval show CoreM Unit from addDecl
  (.thmDecl { name := `forged, levelParams := [], type := mkConst `False, value := mkConst `True.intro })
";
    let cases = [
        (PROOF, "classical", "`classical` rests on `Classical.choice`"),
        (PROOF, "unfinished", "`unfinished` rests on `sorryAx`"),
        (PROOF, "assumed", "`assumed` rests on `mine`"),
        (PROOF, "computed", "`computed` rests on `"),
        (PROOF, "number", "`number` is no theorem in the evidence"),
        (PROOF, "absent", "`absent` is no theorem in the evidence"),
        ("theorem wrong : 1 = 2 := rfl", "wrong", "lean says no: "),
        (forged, "forged", "leanchecker says no: "),
    ];
    std::thread::scope(|scope| {
        for part in cases.chunks(2) {
            scope.spawn(move || {
                for (proof, theorem, want) in part {
                    let e = refusal(&lean_library(proof, &format!("\"{theorem}\"")));
                    assert!(e.starts_with(want), "{theorem}: {e}");
                }
            });
        }
    });
}

const RULE: &str = "\
; x + x = x * 2 in 64 bits, for x that is not 0
(set-logic QF_BV)
(declare-const x (_ BitVec 64))
(assert (not (= x #x0000000000000000)))
(assert (not (= (bvadd x x) (bvmul x #x0000000000000002))))
(check-sat)
";

#[test]
fn z3_checks_a_rule() {
    let with = |text: &str| Library::with("Tested", "z3", "rule.smt2", text, "");
    if !has("z3") {
        assert!(refusal(&with(RULE)).starts_with("z3 "));
        return;
    }
    let library = with(RULE);
    library.renew();
    let (code, line) = library.line(&["verify", "--no-cache"], "certs/more.toml");
    assert_eq!((code, line.as_str()), (0, "passed: about a model, which has no counterexample"));
    for (old, new, want) in [
        ("0000000002)", "0000000003)", "z3 says `sat` with all assertions, not `unsat`"),
        // No x at all is left, so the claim says nothing.
        ("(not (= x #x0000000000000000))", "false", "z3 says `unsat` without the last assertion, not `sat`"),
        ("(set-logic", "(echo \"unsat\")\n(set-logic", "the command `echo` is not allowed"),
        ("(bvadd x x)", "(bvadd x y)", "z3 says `(error"),
    ] {
        assert!(RULE.contains(old));
        let e = refusal(&with(&RULE.replacen(old, new, 1)));
        assert!(e.starts_with(want), "{new}: {e}");
    }
}

/// Scholium checks Rust code, so its result is no evidence for these functions.
#[test]
fn scholium_is_run_but_lifts_no_level() {
    let with = |text: &str| Library::with("Checked", "scholium", "operations.txt", text, "");
    let good = "# operation ; shapes\nsoftmax ; 2x3\nmul ; 2x3,3\n";
    if !has("scholium") {
        assert_eq!(refusal(&with(good)), "scholium is not installed");
        return;
    }
    let library = with(good);
    let (code, out) = library.pkg(&["verify", "--write"]);
    let want = "scholium  certs/more.toml: passed earlier: 4 checks of Rust code; they count for no function in CJC-Lang";
    assert!(out.contains(want), "{out}");
    assert!(code == 1 && out.contains("a.f: Checked, but worth Tested"), "{out}");
    assert!(library.pkg(&["trust"]).1.contains("a.f: Checked, but worth Tested"));
    for (text, want) in [
        ("sofmax ; 2x3", "scholium cannot check sofmax on 2x3: "),
        ("--ledger ; 2x3", "`--ledger ; 2x3` is not `operation ; shapes`"),
        ("# none", "there is no operation"),
    ] {
        let e = refusal(&with(text));
        assert!(e.starts_with(want), "{text}: {e}");
    }
}

/// One version of each checker in the whole repository.
#[test]
fn the_versions_are_those_of_the_repository() {
    assert_eq!(include_str!("../proofs/lean/lean-toolchain").trim(), tools::LEAN);
    let lock = include_str!("../oracles/teachers.lock.json");
    assert!(lock.contains(&format!("\"z3-solver\": \"{}.0\"", tools::Z3)));
}
