//! `cjcl pkg`: what a library claims about its functions.

use std::collections::BTreeMap;
use std::path::Path;
use std::process;

use crate::pkg::exports::{self, Package};
use crate::pkg::certificate::{self, Certificate, Kind};
use crate::pkg::manifest::Trust;
use crate::pkg::{attest, hashes, manifest};

pub fn print_help() {
    eprintln!("cjcl pkg: what a library claims about its functions");
    eprintln!();
    eprintln!("Usage: cjcl pkg check [FOLDER]");
    eprintln!("       cjcl pkg hash [--write] [FOLDER]");
    eprintln!("       cjcl pkg attest [--write] [FOLDER]");
    eprintln!("       cjcl pkg trust [FOLDER]");
    eprintln!();
    eprintln!("  check   compare the manifest `cjc.toml` with the library's files (default: this folder)");
    eprintln!("  hash    print a hash of each function's code, with all that it calls, and of the runtime;");
    eprintln!("          --write puts the code hashes into the manifest");
    eprintln!("  attest  run `certs/attest.cjcl` in both executors, with and without the optimizer, with 1 and");
    eprintln!("          8 threads, and compare; --write records the result in certs/parity.toml and replay.toml");
    eprintln!("  trust   what each level is worth, now that the code may have changed");
    eprintln!();
    eprintln!("The trust levels are claims of the library's author. Nothing checks their evidence yet.");
}

pub fn run(args: &[String]) {
    let words: Vec<&str> = args.iter().map(String::as_str).collect();
    let (command, write, folder) = match words[..] {
        [command @ ("hash" | "attest"), "--write"] => (command, true, "."),
        [command @ ("hash" | "attest"), "--write", folder] => (command, true, folder),
        [command] => (command, false, "."),
        [command, folder] => (command, false, folder),
        _ => ("", false, ""),
    };
    if !["check", "hash", "attest", "attest-here", "trust"].contains(&command) || folder.starts_with('-') {
        print_help();
        process::exit(2);
    }
    let folder = Path::new(folder);
    let result = exports::open(folder).and_then(|package| match (command, write) {
        ("check", _) => Ok((report(&package), package.problems.is_empty() && package.changed().is_empty())),
        ("attest", _) => attest_with_threads(folder, &package, write).map(|text| (text, true)),
        // For `attest`, which starts this program with different numbers of threads.
        ("attest-here", _) => attest::run(folder, &package).map(|lines| (format!("{RESULT}{}\n", lines.join("\n")), true)),
        ("trust", _) => certificate::worth(folder, &package).map(|levels| trust_report(&levels)),
        (_, false) => Ok((hash_report(&package), true)),
        (_, true) => write_hashes(folder, &package).map(|text| (text, true)),
    });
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

/// Before the result in the output of `attest-here`.
const RESULT: &str = "==== result of attest ====\n";
const PARITY: &str = "certs/parity.toml";
const REPLAY: &str = "certs/replay.toml";

fn attest_with_threads(folder: &Path, package: &Package, write: bool) -> Result<String, String> {
    if let Some(problem) = package.problems.first() {
        return Err(problem.clone());
    }
    let exe = std::env::current_exe().map_err(|e| format!("cannot start cjcl again: {e}"))?;
    let run = |threads: &str| -> Result<String, String> {
        let result = process::Command::new(&exe)
            .args(["pkg", "attest-here"])
            .arg(folder)
            .env("RAYON_NUM_THREADS", threads)
            .output()
            .map_err(|e| format!("cannot start cjcl again: {e}"))?;
        match result.status.success() {
            // The executors print while they run; the result follows once more after `RESULT`.
            true => match String::from_utf8_lossy(&result.stdout).rsplit_once(RESULT) {
                Some((_, text)) => Ok(text.to_string()),
                None => Err(format!("with {threads} threads: no result")),
            },
            false => {
                let text = String::from_utf8_lossy(&result.stderr);
                Err(format!("with {threads} threads: {}", text.trim().trim_start_matches("error: ")))
            }
        }
    };
    let (one, eight) = (run("1")?, run("8")?);
    let lines = |text: &str| text.lines().map(str::to_string).collect::<Vec<_>>();
    if let Some(difference) = attest::difference(&lines(&one), &lines(&eight)) {
        return Err(format!("1 and 8 threads disagree, {difference}"));
    }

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
            };
            std::fs::write(folder.join(path), certificate.text()).map_err(|e| format!("cannot write {path}: {e}"))?;
            out += &format!("written: {path}\n");
        }
    }
    Ok(out)
}

/// The text of `cjcl pkg trust`, and whether every level is worth what it says.
pub fn trust_report(levels: &[(String, Trust, Trust)]) -> (String, bool) {
    let lower: Vec<_> = levels.iter().filter(|(_, declared, worth)| worth < declared).collect();
    let mut out: String =
        lower.iter().map(|(name, declared, worth)| format!("{name}: {declared}, but worth {worth}\n")).collect();
    out += &format!("{} functions, {} worth less than declared\n", levels.len(), lower.len());
    out += "The certificates were compared with the code, not checked again.\n";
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
