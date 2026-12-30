//! `cjcl pkg`: what a library claims about its functions.

use std::collections::BTreeMap;
use std::path::Path;
use std::process;

use crate::pkg::exports::{self, Package};
use crate::pkg::certificate::{self, Certificate, Kind};
use crate::pkg::manifest::Trust;
use crate::pkg::audit::Audit;
use crate::pkg::tree::{self, Node, Tree};
use crate::pkg::verify::{self, Finding};
use crate::pkg::{attest, hashes, manifest, references, selftest};

pub fn print_help() {
    eprintln!("cjcl pkg: what a library claims about its functions");
    eprintln!();
    eprintln!("Usage: cjcl pkg check [FOLDER]");
    eprintln!("       cjcl pkg hash [--write] [FOLDER]");
    eprintln!("       cjcl pkg attest [--write] [FOLDER]");
    eprintln!("       cjcl pkg trust [FOLDER]");
    eprintln!("       cjcl pkg verify [--write] [--no-cache] [--run-proofs] [FOLDER]");
    eprintln!("       cjcl pkg audit [--json] [FOLDER]");
    eprintln!("       cjcl pkg selftest [--require-tools]");
    eprintln!();
    eprintln!("  check   compare the manifest `cjc.toml` with the library's files (default: this folder)");
    eprintln!("  hash    print a hash of each function's code, with all that it calls, and of the runtime;");
    eprintln!("          --write puts the code hashes into the manifest");
    eprintln!("  attest  run `certs/attest.cjcl` in both executors, with and without the optimizer, with 1 and");
    eprintln!("          8 threads, and compare; --write records the result in certs/parity.toml and replay.toml");
    eprintln!("  trust   what each level is worth, now that the code may have changed; compares only hashes");
    eprintln!("  verify  the same, but runs the evidence of every certificate again. A tool that is not here is");
    eprintln!("          reported, and its certificate does not count. --write puts new hashes into the");
    eprintln!("          certificates whose evidence holds; --no-cache repeats what passed earlier here.");
    eprintln!("          Also runs the evidence of dependencies, their proofs only with --run-proofs");
    eprintln!("  audit   the dependencies, what their functions are worth and whether the policy holds, as");
    eprintln!("          Markdown or JSON; compares only hashes");
    eprintln!("  selftest  damage a small library in 14 ways, and check that verify refuses each one for the");
    eprintln!("          right reason; with --require-tools, a case that needs a missing tool is an error");
    eprintln!();
    eprintln!("verify runs the library's own programs and proofs. Look at a library from strangers first.");
    eprintln!("Tools: Lean from elan or $CJC_LEAN, z3 and scholium from the PATH or $CJC_Z3 and $CJC_SCHOLIUM.");
}

pub fn run(args: &[String]) {
    let words: Vec<&str> = args.iter().map(String::as_str).collect();
    // For `verify`, which starts this program again.
    if let ["tests-here", folder, evidence] = words[..] {
        let folder = Path::new(folder);
        finish(exports::open(folder).and_then(|package| {
            let lines = references::run(folder, &package, evidence)?;
            Ok((attest::child_text(&lines), true))
        }));
        return;
    }
    // Options stand between the command and the folder.
    let (command, rest) = words.split_first().map_or(("", &[][..]), |(command, rest)| (*command, rest));
    let (options, rest) = rest.split_at(rest.iter().take_while(|w| w.starts_with("--")).count());
    let folder = match rest[..] {
        [] => ".",
        [folder] => folder,
        _ => "-",
    };
    let known: &[&str] = match command {
        "hash" | "attest" => &["--write"],
        "verify" => &["--write", "--no-cache", "--run-proofs"],
        "audit" => &["--json"],
        "selftest" => &["--require-tools"],
        "check" | "attest-here" | "trust" => &[],
        _ => {
            print_help();
            process::exit(2);
        }
    };
    if folder.starts_with('-') || options.iter().any(|o| !known.contains(o)) {
        print_help();
        process::exit(2);
    }
    let write = options.contains(&"--write");
    let folder = Path::new(folder);
    if command == "selftest" {
        if !rest.is_empty() {
            print_help();
            process::exit(2);
        }
        let require_tools = options.contains(&"--require-tools");
        finish(selftest::run(&selftest::run_cjcl).map(|outcomes| selftest::report(&outcomes, require_tools)));
        return;
    }
    if let "check" | "verify" | "audit" = command {
        let has = |option| options.contains(&option);
        finish(tree::load(folder).and_then(|tree| match command {
            "check" => {
                let package = &tree.root().package;
                Ok((report(package), package.problems.is_empty() && package.changed().is_empty()))
            }
            "verify" => verify_report(&tree, write, !has("--no-cache"), has("--run-proofs")),
            _ => {
                let audit = Audit::new(&tree)?;
                let text = if has("--json") { audit.json() } else { audit.markdown() };
                Ok((text, audit.problems.is_empty()))
            }
        }));
        return;
    }
    finish(exports::open(folder).and_then(|package| match (command, write) {
        ("attest", _) => attest_with_threads(folder, &package, write).map(|text| (text, true)),
        // For `attest`, which starts this program with different numbers of threads.
        ("attest-here", _) => attest::run(folder, &package).map(|lines| (attest::child_text(&lines), true)),
        ("trust", _) => {
            let certificates = certificate::read_all(folder, &package)?;
            let now = certificate::now(folder, &package, &certificates)?;
            Ok(trust_report(&certificate::worth(&package, &now, &certificates)))
        }
        (_, false) => Ok((hash_report(&package), true)),
        (_, true) => write_hashes(folder, &package).map(|text| (text, true)),
    }));
}

fn finish(result: Result<(String, bool), String>) {
    match result {
        Ok((text, fine)) => {
            print!("{text}");
            if !fine {
                process::exit(1);
            }
        }
        Err(error) => {
            eprintln!("error: {error}");
            process::exit(1);
        }
    }
}

/// The text of `cjcl pkg hash`.
pub fn hash_report(package: &Package) -> String {
    let runtime = hashes::runtime_hash().unwrap_or("unknown");
    let mut out = format!("{runtime}  (runtime, {} crates)\n", hashes::runtime_crates().len());
    for (name, hash) in &package.hashes {
        out += &format!("{hash}  {name}\n");
    }
    out
}

const PARITY: &str = "certs/parity.toml";
const REPLAY: &str = "certs/replay.toml";

fn attest_with_threads(folder: &Path, package: &Package, write: bool) -> Result<String, String> {
    if let Some(problem) = package.problems.first() {
        return Err(problem.clone());
    }
    let one = attest::with_threads(folder)?;
    let result_hash = hashes::text_hash(&one);
    let count = package.manifest.exports.len();
    let mut out = format!(
        "{count} functions, {} lines: the same bits in cjc-eval, MIR and optimized MIR, with 1 and 8 threads\n{result_hash}\n",
        one.lines().count()
    );
    let recorded = std::fs::read_to_string(folder.join(REPLAY)).ok().map(|text| Certificate::parse(&text));
    match recorded {
        _ if write => {}
        None => out += "There is no recorded result (`--write`).\n",
        Some(Err(e)) => return Err(format!("{REPLAY}: {e}")),
        Some(Ok(old)) if old.result_hash == result_hash => out += "This is the recorded result.\n",
        Some(Ok(old)) => return Err(format!("{out}The recorded result is another one: {}", old.result_hash)),
    }
    if write {
        let program = std::fs::read_to_string(folder.join(attest::PROGRAM)).map_err(|e| e.to_string())?;
        for (kind, path) in [(Kind::Parity, PARITY), (Kind::Replay, REPLAY)] {
            let certificate = Certificate {
                kind,
                functions: package.hashes.clone(),
                runtime_hash: hashes::runtime_hash().ok_or("this cjcl does not know its runtime hash")?.into(),
                tool: format!("cjcl {}", env!("CARGO_PKG_VERSION")),
                evidence: attest::PROGRAM.into(),
                evidence_hash: hashes::text_hash(&program),
                result_hash: result_hash.clone(),
                theorems: Vec::new(),
            };
            std::fs::write(folder.join(path), certificate.text()).map_err(|e| format!("cannot write {path}: {e}"))?;
            out += &format!("written: {path}\n");
        }
    }
    Ok(out)
}

/// The text of `cjcl pkg verify`, and whether everything holds.
fn verify_report(tree: &Tree, write: bool, cached: bool, run_proofs: bool) -> Result<(String, bool), String> {
    let Node { folder, package } = tree.root();
    if let Some(problem) = package.problems.first() {
        return Err(problem.clone());
    }
    let cache = verify::cache_folder().filter(|_| cached);
    let cache = cache.as_deref();
    let mut out = String::new();
    if write {
        let lines = verify::renew(folder, package, cache)?;
        out += &lines.iter().map(|line| format!("{line}\n")).collect::<String>();
    }
    let report = verify::verify(folder, package, cache, true)?;
    out += &findings_text(&report);
    let changed = package.changed();
    for name in &changed {
        out += &format!("problem: the code of `{name}` is not the one that the manifest names (`cjcl pkg hash`)\n");
    }
    let mut fine = report.is_fine() && changed.is_empty();

    let mut levels = BTreeMap::new();
    for (name, node) in tree.dependencies() {
        let manifest = &node.package.manifest;
        let report = verify::verify(&node.folder, &node.package, cache, run_proofs).map_err(|e| format!("`{name}`: {e}"))?;
        let used = tree.used(name).len();
        out += &format!("\ndependency {name} {}, {used} of {} functions used\n", manifest.version, manifest.exports.len());
        out += &findings_text(&report);
        // What was not checked lowers a level, and the policy decides whether that is enough.
        fine &= !report.certificates.iter().any(|(_, _, f)| matches!(f, Finding::Old(_) | Finding::Failed(_)));
        levels.insert(name.clone(), report.levels);
    }
    if !levels.is_empty() {
        let violations = tree.violations(&levels);
        out += "\n";
        out += &violations.iter().map(|v| format!("problem: {v}\n")).collect::<String>();
        out += &format!("policy: {} violations\n", violations.len());
        fine &= violations.is_empty();
    }
    Ok((out, fine))
}

fn findings_text(report: &verify::Report) -> String {
    let mut out = String::new();
    for (path, kind, finding) in &report.certificates {
        let (word, why) = match finding {
            Finding::Passed { what, earlier: false } => ("passed", what.clone()),
            Finding::Passed { what, earlier: true } => ("passed earlier", what.clone()),
            Finding::Old(why) => ("OLD", why.clone()),
            Finding::Failed(why) => ("FAILED", why.clone()),
            Finding::NotChecked(why) => ("NOT CHECKED HERE", why.clone()),
        };
        out += &format!("{:<8}  {path}: {word}: {why}\n", kind.name());
    }
    out + &levels_text(&report.levels).0
}

/// The text of `cjcl pkg trust`, and whether every level is worth what it says.
fn trust_report(levels: &[(String, Trust, Trust)]) -> (String, bool) {
    let (mut out, fine) = levels_text(levels);
    out += "The certificates were compared with the code, not checked again.\n";
    (out, fine)
}

fn levels_text(levels: &[(String, Trust, Trust)]) -> (String, bool) {
    let lower: Vec<_> = levels.iter().filter(|(_, declared, worth)| worth < declared).collect();
    let mut out: String =
        lower.iter().map(|(name, declared, worth)| format!("{name}: {declared}, but worth {worth}\n")).collect();
    out += &format!("{} functions, {} worth less than declared\n", levels.len(), lower.len());
    (out, lower.is_empty())
}

/// Put the hashes of the files into the manifest, and say which functions changed.
fn write_hashes(folder: &Path, package: &Package) -> Result<String, String> {
    if let Some(problem) = package.problems.first() {
        return Err(format!("{problem}; nothing was written"));
    }
    let file = folder.join(manifest::FILE);
    let text = std::fs::read_to_string(&file).map_err(|e| format!("cannot read {}: {e}", file.display()))?;
    let new = manifest::with_hashes(&text, &package.hashes)?;
    if new != text {
        std::fs::write(&file, new).map_err(|e| format!("cannot write {}: {e}", file.display()))?;
    }
    let changed = package.changed();
    let mut out: String = changed.iter().map(|name| format!("changed: {name}\n")).collect();
    out += &format!(
        "{} functions: {} changed, {} had no hash\n",
        package.manifest.exports.len(),
        changed.len(),
        package.without_hash()
    );
    Ok(out)
}

/// The text of `cjcl pkg check`.
pub fn report(package: &Package) -> String {
    let manifest = &package.manifest;
    let mut out = format!("{} {}: {} functions\n", manifest.name, manifest.version, manifest.exports.len());
    let mut levels: BTreeMap<_, usize> = BTreeMap::new();
    for export in &manifest.exports {
        *levels.entry(export.trust).or_default() += 1;
    }
    for (level, count) in levels.iter().rev() {
        out += &format!("  claimed {level:<13} {count}\n");
    }
    for dependency in &manifest.dependencies {
        out += &format!("  depends on {}\n", dependency.name);
    }
    if !package.found.others.is_empty() {
        let names: Vec<&str> = package.found.others.iter().map(String::as_str).collect();
        out += &format!("  without a level (types, constants, methods): {}\n", names.join(", "));
    }
    if package.without_hash() > 0 {
        out += &format!("  without a code hash   {}\n", package.without_hash());
    }
    for problem in &package.problems {
        out += &format!("problem: {problem}\n");
    }
    for name in package.changed() {
        out += &format!("problem: the code of `{name}` is not the one that the manifest names (`cjcl pkg hash`)\n");
    }
    out += match package.problems.len() + package.changed().len() {
        0 => "The manifest matches the files. The evidence for the levels was not checked.\n",
        _ => "The manifest does not match the files.\n",
    };
    out
}
