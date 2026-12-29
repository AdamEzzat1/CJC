//! `cjcl pkg`: what a library claims about its functions.

use std::collections::BTreeMap;
use std::path::Path;
use std::process;

use crate::pkg::exports::{self, Package};

pub fn print_help() {
    eprintln!("cjcl pkg: what a library claims about its functions");
    eprintln!();
    eprintln!("Usage: cjcl pkg check [FOLDER]");
    eprintln!();
    eprintln!("  check   compare the manifest `cjc.toml` with the library's `pub fn`s (default: this folder)");
    eprintln!();
    eprintln!("The trust levels are claims of the library's author. Nothing checks their evidence yet.");
}

pub fn run(args: &[String]) {
    let folder = match args {
        [command] if command == "check" => ".",
        [command, folder] if command == "check" && !folder.starts_with('-') => folder,
        _ => {
            print_help();
            process::exit(2);
        }
    };
    match exports::open(Path::new(folder)) {
        Ok(package) => {
            print!("{}", report(&package));
            if !package.problems.is_empty() {
                process::exit(1);
            }
        }
        Err(error) => {
            eprintln!("error: {error}");
            process::exit(1);
        }
    }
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
    for problem in &package.problems {
        out += &format!("problem: {problem}\n");
    }
    out += match package.problems.len() {
        0 => "The manifest matches the files. The evidence for the levels was not checked.\n",
        _ => "The manifest does not match the files.\n",
    };
    out
}
