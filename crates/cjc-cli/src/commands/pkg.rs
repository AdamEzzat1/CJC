//! `cjcl pkg`: what a library claims about its functions.

use std::collections::BTreeMap;
use std::path::Path;
use std::process;

use crate::pkg::exports::{self, Package};
use crate::pkg::{hashes, manifest};

pub fn print_help() {
    eprintln!("cjcl pkg: what a library claims about its functions");
    eprintln!();
    eprintln!("Usage: cjcl pkg check [FOLDER]");
    eprintln!("       cjcl pkg hash [--write] [FOLDER]");
    eprintln!();
    eprintln!("  check   compare the manifest `cjc.toml` with the library's files (default: this folder)");
    eprintln!("  hash    print a hash of each function's code, with all that it calls, and of the runtime;");
    eprintln!("          --write puts the code hashes into the manifest");
    eprintln!();
    eprintln!("The trust levels are claims of the library's author. Nothing checks their evidence yet.");
}

pub fn run(args: &[String]) {
    let words: Vec<&str> = args.iter().map(String::as_str).collect();
    let (command, write, folder) = match words[..] {
        ["hash", "--write"] => ("hash", true, "."),
        ["hash", "--write", folder] => ("hash", true, folder),
        [command] => (command, false, "."),
        [command, folder] => (command, false, folder),
        _ => ("", false, ""),
    };
    if !["check", "hash"].contains(&command) || folder.starts_with('-') {
        print_help();
        process::exit(2);
    }
    let folder = Path::new(folder);
    let result = exports::open(folder).and_then(|package| match (command, write) {
        ("check", _) => Ok((report(&package), package.problems.is_empty() && package.changed().is_empty())),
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
