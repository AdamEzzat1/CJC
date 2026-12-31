//! `cjcl pkg selftest`: does `verify` still refuse what it must refuse?
//!
//! Builds a small library in a temporary folder, checks that it is accepted, damages it in one way at
//! a time, and expects a refusal with the right reason. Any other reason is a failure too: a checker
//! that refuses everything would be no use.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::Command;

use super::certificate::{Certificate, Kind};
use super::tools::{self, Scratch};
use super::{attest, exports, hashes};

const MANIFEST: &str = "\
[package]
name = \"demo\"
version = \"0.1.0\"

[[export]]
name = \"a.f\"
trust = \"Tested\"
determinism = \"attested\"
certificates = [\"certs/parity.toml\", \"certs/replay.toml\", \"certs/tests.toml\"]
scope = \"x + 1.\"
assumptions = []

[[export]]
name = \"a.k\"
trust = \"Tested\"
determinism = \"attested\"
certificates = [\"certs/parity.toml\", \"certs/replay.toml\", \"certs/tests.toml\"]
scope = \"x * 2.\"
assumptions = []
";
const CODE: &str = "pub fn f(x: i64) -> i64 { g(x) }\nfn g(x: i64) -> i64 { x + 1 }\npub fn k(x: i64) -> i64 { x * 2 }\n";
const ATTEST: &str = "import demo.a\nprint(f(1), k(1));\n";
const PROOF: &str = "theorem adds (x y : Nat) : x + y = y + x := Nat.add_comm x y\n";
const REFERENCES: &str = "a ; f(1) ; 2 ; 0\na ; k(3) ; 6 ; 0\n";
const OF_F: &str = "certificates = [\"certs/parity.toml\", \"certs/replay.toml\", \"certs/tests.toml\"]\nscope = \"x + 1.\"";

/// Starts `cjcl pkg ARGS FOLDER` with this folder as its cache: exit code and output.
pub type Run<'a> = &'a dyn Fn(&[&str], &Path, &Path) -> Result<(i32, String), String>;

pub fn run_cjcl(args: &[&str], folder: &Path, cache: &Path) -> Result<(i32, String), String> {
    let exe = std::env::current_exe().map_err(|e| format!("cannot start cjcl again: {e}"))?;
    let output = Command::new(exe).arg("pkg").args(args).arg(folder).env("CJC_CACHE_DIR", cache).output();
    let output = output.map_err(|e| format!("cannot start cjcl again: {e}"))?;
    let text = [output.stdout, output.stderr].map(|bytes| String::from_utf8_lossy(&bytes).into_owned()).concat();
    Ok((output.status.code().unwrap_or(-1), text))
}

/// One library that a case can damage.
struct Lab<'a> {
    /// Holds the package `demo`, others next to it, and the cache.
    side: PathBuf,
    run: Run<'a>,
}

impl Lab<'_> {
    fn demo(&self) -> PathBuf {
        self.side.join("demo")
    }

    fn cache(&self) -> PathBuf {
        self.side.join("cache")
    }

    fn write(&self, file: &str, text: &str) -> Result<(), String> {
        let path = self.side.join(file);
        let folder = path.parent().ok_or("no folder")?;
        std::fs::create_dir_all(folder).map_err(|e| format!("cannot create {}: {e}", folder.display()))?;
        std::fs::write(&path, text).map_err(|e| format!("cannot write {}: {e}", path.display()))
    }

    fn read(&self, file: &str) -> Result<String, String> {
        let path = self.side.join(file);
        std::fs::read_to_string(&path).map_err(|e| format!("cannot read {}: {e}", path.display()))
    }

    /// An edit that changes nothing would make the case worthless.
    fn edit(&self, file: &str, old: &str, new: &str) -> Result<(), String> {
        let text = self.read(file)?;
        match text.contains(old) && old != new {
            true => self.write(file, &text.replacen(old, new, 1)),
            false => Err(format!("{file} does not contain `{old}`")),
        }
    }

    fn cjcl(&self, args: &[&str]) -> Result<(i32, String), String> {
        (self.run)(args, &self.demo(), &self.cache())
    }

    /// The certificate `tests` as an author begins it: the code is right, the results are not known.
    fn begin_tests(&self) -> Result<(), String> {
        let certificate = Certificate {
            kind: Kind::Tests,
            functions: exports::open(&self.demo())?.hashes,
            runtime_hash: hashes::runtime_hash().ok_or("this cjcl does not know its runtime hash")?.into(),
            tool: format!("cjcl {}", env!("CARGO_PKG_VERSION")),
            evidence: "certs/references.txt".into(),
            evidence_hash: hashes::text_hash(&self.read("demo/certs/references.txt")?),
            result_hash: hashes::text_hash("invented"),
            theorems: Vec::new(),
        };
        self.write("demo/certs/tests.toml", &certificate.text())
    }

    /// `a.f` always returns 0, and everything that only repeats its result fits.
    fn always_zero(&self) -> Result<(), String> {
        self.edit("demo/a.cjcl", "{ g(x) }", "{ 0 }")?;
        self.cjcl(&["hash", "--write"])?;
        self.cjcl(&["attest", "--write"]).map(|_| ())
    }

    /// A certificate for `a.f` that fits the files as they are now, with an invented result.
    fn certify(&self, kind: Kind, evidence: &str, tool: &str, theorems: &[&str]) -> Result<(), String> {
        let package = exports::open(&self.demo())?;
        let hash = package.hashes.get("a.f").ok_or("`a.f` is missing")?;
        let certificate = Certificate {
            kind,
            functions: BTreeMap::from([("a.f".to_string(), hash.clone())]),
            runtime_hash: hashes::runtime_hash().ok_or("this cjcl does not know its runtime hash")?.into(),
            tool: tool.into(),
            evidence: evidence.into(),
            evidence_hash: hashes::text_hash(&self.read(&format!("demo/{evidence}"))?),
            result_hash: hashes::text_hash("invented"),
            theorems: theorems.iter().map(|t| t.to_string()).collect(),
        };
        self.write("demo/certs/more.toml", &certificate.text())?;
        let named = OF_F.replace("\"]", "\", \"certs/more.toml\"]");
        self.edit("demo/cjc.toml", OF_F, &named)
    }
}

struct Case {
    what: &'static str,
    /// Changes the good library.
    damage: fn(&Lab) -> Result<(), String>,
    /// Must stand in what `verify` prints.
    reason: &'static str,
    needs_lean: bool,
}

const fn case(what: &'static str, damage: fn(&Lab) -> Result<(), String>, reason: &'static str) -> Case {
    Case { what, damage, reason, needs_lean: false }
}

/// The list of the design, section 8, and what was found since.
const CASES: [Case; 16] = [
    case(
        "a proof file was changed after it was checked",
        |lab| {
            lab.write("demo/certs/proof.lean", PROOF)?;
            lab.certify(Kind::Lean, "certs/proof.lean", tools::LEAN, &["adds"])?;
            lab.edit("demo/certs/proof.lean", "x + y = y + x", "y + x = x + y")
        },
        "certs/more.toml: OLD: certs/proof.lean is another one now",
    ),
    Case {
        what: "a proof has a gap (`sorry`)",
        damage: |lab| {
            lab.write("demo/certs/proof.lean", &PROOF.replace("Nat.add_comm x y", "sorry"))?;
            lab.certify(Kind::Lean, "certs/proof.lean", tools::LEAN, &["adds"])
        },
        reason: "certs/more.toml: FAILED: `adds` rests on `sorryAx`",
        needs_lean: true,
    },
    case(
        "the code changed, and the hash in the manifest is old",
        |lab| {
            lab.edit("demo/a.cjcl", "x + 1", "1 + x")?;
            lab.cjcl(&["verify", "--write"]).map(|_| ())
        },
        "problem: the code of `a.f` is not the one that the manifest names",
    ),
    case(
        "the code and the manifest changed, and the certificate is old",
        |lab| {
            lab.edit("demo/a.cjcl", "{ g(x) }", "{ g(x) + 0 }")?;
            lab.cjcl(&["hash", "--write"]).map(|_| ())
        },
        "a.f: Tested, but worth Unverified",
    ),
    case(
        "a private function further down changed",
        |lab| {
            lab.edit("demo/a.cjcl", "x + 1", "x + 2")?;
            lab.edit("demo/certs/attest.cjcl", "f(1)", "f(0)")?;
            lab.cjcl(&["hash", "--write"])?;
            // Everything but the code fits: the program prints what is recorded, and its hash is right.
            for file in ["demo/certs/parity.toml", "demo/certs/replay.toml"] {
                let new = hashes::text_hash(&ATTEST.replace("f(1)", "f(0)"));
                lab.edit(file, &hashes::text_hash(ATTEST), &new)?;
            }
            Ok(())
        },
        "a.f: Tested, but worth Unverified",
    ),
    case(
        "the certificate is about another runtime",
        |lab| {
            let runtime = hashes::runtime_hash().ok_or("this cjcl does not know its runtime hash")?;
            lab.edit("demo/certs/parity.toml", runtime, &hashes::text_hash("another runtime"))
        },
        "certs/parity.toml: OLD: the runtime is another one now",
    ),
    case(
        "a Scholium ledger with invented results and a rebuilt chain",
        |lab| {
            let (mut ledger, mut before) = (String::new(), "0".repeat(64));
            for op in ["softmax", "mul"] {
                let entry = format!("\"op\":\"cjc-ad::{op}\",\"verdict\":\"pass\",\"prev\":\"{before}\"");
                before = hashes::text_hash(&entry).trim_start_matches("sha256:").to_string();
                ledger += &format!("{{{entry},\"hash\":\"{before}\"}}\n");
            }
            lab.write("demo/certs/ledger.jsonl", &ledger)?;
            lab.certify(Kind::Scholium, "certs/ledger.jsonl", "scholium", &[])?;
            lab.edit("demo/cjc.toml", "\"Tested\"", "\"Checked\"")
        },
        "a.f: Checked, but worth Tested",
    ),
    case(
        "the certificate is about another function",
        |lab| {
            for kind in ["parity", "replay", "tests"] {
                let certificate = lab.read(&format!("demo/certs/{kind}.toml"))?;
                let mut certificate = Certificate::parse(&certificate)?;
                certificate.functions.retain(|name, _| name == "a.k");
                lab.write(&format!("demo/certs/{kind}_k.toml"), &certificate.text())?;
            }
            let named = OF_F.replace("parity", "parity_k").replace("replay", "replay_k").replace("tests", "tests_k");
            lab.edit("demo/cjc.toml", OF_F, &named)
        },
        "a.f: Tested, but worth Unverified",
    ),
    case(
        "the level is higher than the evidence",
        |lab| lab.edit("demo/cjc.toml", "\"Tested\"", "\"Bounded\""),
        "a.f: Bounded, but worth Tested",
    ),
    case(
        "a dependency is worth less than the policy asks for",
        |lab| {
            // `demo` becomes the dependency of a new `demo`.
            std::fs::rename(lab.demo(), lab.side.join("base")).map_err(|e| format!("cannot rename: {e}"))?;
            lab.edit("base/cjc.toml", "\"demo\"", "\"base\"")?;
            lab.edit("base/certs/attest.cjcl", "import demo", "import base")?;
            (lab.run)(&["hash", "--write"], &lab.side.join("base"), &lab.cache())?;
            (lab.run)(&["attest", "--write"], &lab.side.join("base"), &lab.cache())?;
            (lab.run)(&["verify", "--write"], &lab.side.join("base"), &lab.cache())?;
            let policy = "\n[[dependency]]\nname = \"base\"\npath = \"../base\"\n\n[policy]\nmin_trust = \"Checked\"\n";
            lab.write("demo/cjc.toml", &format!("{MANIFEST}{policy}"))?;
            let code = "import base.a as base\npub fn f(x: i64) -> i64 { base.f(x) }\npub fn k(x: i64) -> i64 { x * 2 }\n";
            lab.write("demo/a.cjcl", code)?;
            lab.write("demo/certs/attest.cjcl", ATTEST)?;
            lab.write("demo/certs/references.txt", REFERENCES)?;
            lab.begin_tests()?;
            lab.cjcl(&["attest", "--write"])?;
            lab.cjcl(&["verify", "--write"]).map(|_| ())
        },
        "problem: `base.a.f` is worth Tested, and the policy asks for Checked",
    ),
    case(
        "a public function is missing in the manifest",
        |lab| {
            let code = lab.read("demo/a.cjcl")?;
            lab.write("demo/a.cjcl", &format!("{code}pub fn hidden(x: i64) -> i64 {{ x }}\n"))
        },
        "error: `a.hidden` is `pub` in ",
    ),
    case(
        "the recorded result is wrong",
        |lab| lab.edit("demo/certs/replay.toml", &hashes::text_hash("2 2\n"), &hashes::text_hash("3 2\n")),
        "certs/replay.toml: FAILED: the result is sha256:",
    ),
    // No program is known on which the executors differ, so `outcome` changes an output by hand.
    case("the executors print different results", |_| Ok(()), "cjc-eval and optimized MIR disagree, line 1: `2 2`"),
    case(
        "a cache entry with an invented result and another key",
        |lab| {
            lab.cjcl(&["verify"])?;
            let (good, bad) = (hashes::text_hash("2 2\n"), hashes::text_hash("3 2\n"));
            for entry in std::fs::read_dir(lab.cache()).map_err(|e| format!("there is no cache: {e}"))? {
                let name = entry.map_err(|e| e.to_string())?.file_name();
                let file = format!("cache/{}", name.to_string_lossy());
                if !lab.read(&file)?.contains(&good) {
                    continue; // The entry of `tests`.
                }
                lab.edit(&file, &good, &bad)?;
                lab.edit(&file, "function a.f sha256:", "function a.f sha256:0")?;
            }
            lab.edit("demo/certs/replay.toml", &good, &bad)
        },
        "certs/replay.toml: FAILED: the result is sha256:",
    ),
    case(
        "a function that always returns 0, with parity and replay but no tests",
        |lab| {
            lab.write("demo/cjc.toml", &MANIFEST.replace(", \"certs/tests.toml\"", ""))?;
            lab.always_zero()
        },
        "a.f: Tested, but worth Unverified",
    ),
    case(
        "a function that always returns 0, with tests",
        |lab| {
            lab.always_zero()?;
            lab.begin_tests()
        },
        "certs/tests.toml: FAILED: ",
    ),
];
const EXECUTORS: usize = 12;
const CACHED: usize = 13;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Outcome {
    Refused,
    Accepted,
    /// Refused, but not for the reason of the case.
    OtherReason(String),
    /// A tool is missing.
    NotRun(String),
}

/// Every case with its outcome. An error means that the test itself could not work.
pub fn run(run: Run) -> Result<Vec<(&'static str, Outcome)>, String> {
    let scratch = Scratch::new()?;
    // `import` compares real paths.
    let root = scratch.path().canonicalize().map_err(|e| e.to_string())?;
    let good = Lab { side: root.join("good"), run };
    build(&good)?;
    let mut all = Vec::new();
    for (at, case) in CASES.iter().enumerate() {
        let lab = Lab { side: root.join(format!("case{}", at + 1)), run };
        build_from(&good, &lab)?;
        let outcome = outcome(at, case, &lab).map_err(|e| format!("case {}, {}: {e}", at + 1, case.what))?;
        all.push((case.what, outcome));
    }
    Ok(all)
}

/// The undamaged library, which must be accepted.
fn build(lab: &Lab) -> Result<(), String> {
    lab.write("demo/cjc.toml", MANIFEST)?;
    lab.write("demo/a.cjcl", CODE)?;
    lab.write("demo/certs/attest.cjcl", ATTEST)?;
    lab.write("demo/certs/references.txt", REFERENCES)?;
    lab.begin_tests()?;
    for args in [&["hash", "--write"][..], &["attest", "--write"], &["verify", "--write"], &["verify", "--no-cache"]] {
        let (code, text) = lab.cjcl(args)?;
        if code != 0 {
            return Err(format!("the undamaged library is refused by {}: {}", args[0], text.trim()));
        }
    }
    Ok(())
}

fn build_from(good: &Lab, lab: &Lab) -> Result<(), String> {
    let certs = ["attest.cjcl", "references.txt", "parity.toml", "replay.toml", "tests.toml"];
    for file in ["cjc.toml".into(), "a.cjcl".into()].into_iter().chain(certs.map(|file| format!("certs/{file}"))) {
        lab.write(&format!("demo/{file}"), &good.read(&format!("demo/{file}"))?)?;
    }
    Ok(())
}

fn outcome(at: usize, case: &Case, lab: &Lab) -> Result<Outcome, String> {
    if case.needs_lean {
        if let Err(tools::Problem::Missing(why) | tools::Problem::Refused(why)) = tools::lean() {
            return Ok(Outcome::NotRun(why));
        }
    }
    (case.damage)(lab)?;
    let (code, text) = if at == EXECUTORS {
        // In a process of its own, because the program prints.
        let (_, text) = lab.cjcl(&["attest-here"])?;
        let good: Vec<String> = text.lines().last().map(String::from).into_iter().collect();
        let bad = good.iter().map(|line| format!("{line}1")).collect();
        match attest::agree(vec![("cjc-eval", good.clone()), ("MIR", good), ("optimized MIR", bad)]) {
            Ok(_) => (0, String::new()),
            Err(e) => (1, e),
        }
    } else if at == CACHED {
        lab.cjcl(&["verify"])?
    } else {
        lab.cjcl(&["verify", "--no-cache"])?
    };
    Ok(match code {
        0 => Outcome::Accepted,
        _ if text.contains(case.reason) => Outcome::Refused,
        _ => Outcome::OtherReason(text.trim().to_string()),
    })
}

/// The text of `cjcl pkg selftest`, and whether all is well.
pub fn report(outcomes: &[(&str, Outcome)], require_tools: bool) -> (String, bool) {
    let (mut refused, mut skipped, mut out) = (0, 0, String::new());
    for (at, (what, outcome)) in outcomes.iter().enumerate() {
        let word = match outcome {
            Outcome::Refused => {
                refused += 1;
                "refused".to_string()
            }
            Outcome::Accepted => "ACCEPTED".into(),
            Outcome::OtherReason(text) => format!("REFUSED FOR ANOTHER REASON ({text})"),
            Outcome::NotRun(why) => {
                skipped += 1;
                format!("NOT RUN ({why})")
            }
        };
        out += &format!("{:>2}. {what}: {word}\n", at + 1);
    }
    let wrong = outcomes.len() - refused - skipped;
    out += &format!("{} cases: {refused} refused, {skipped} not run, {wrong} wrong\n", outcomes.len());
    (out, wrong == 0 && !outcomes.is_empty() && (skipped == 0 || !require_tools))
}
