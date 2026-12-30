//! Results from other software, and whether the library computes them. Evidence of the kind `tests`.
//!
//! One line per call: `module ; call ; expected numbers ; tolerance`. The module `mod` is the file
//! `mod.cjcl`. The tolerance is absolute for numbers below 1 and relative above; with `rel` behind
//! it, it is always relative. Empty lines and lines that begin with `#` are skipped.

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use super::attest;
use super::exports::Package;
use super::hashes::package_folder;

#[derive(Debug, Clone, PartialEq)]
pub struct Reference {
    pub module: String,
    pub call: String,
    pub want: Vec<f64>,
    pub tolerance: f64,
    /// Relative also for numbers below 1.
    pub relative: bool,
}

pub fn parse(text: &str) -> Result<Vec<Reference>, String> {
    let mut all = Vec::new();
    for (at, line) in text.lines().enumerate() {
        if line.trim().is_empty() || line.starts_with('#') {
            continue;
        }
        let bad = |what: &str| format!("line {}: {what}", at + 1);
        let [module, call, want, tolerance] = line.split(" ; ").collect::<Vec<_>>()[..] else {
            return Err(bad("not `module ; call ; numbers ; tolerance`"));
        };
        let want: Result<Vec<f64>, _> = want.split(',').map(|v| v.trim().parse()).collect();
        let number = tolerance.trim_end().strip_suffix(" rel");
        let limit: f64 = number.unwrap_or(tolerance).trim().parse().map_err(|_| bad("the tolerance is no number"))?;
        if !(limit.is_finite() && limit >= 0.0) {
            return Err(bad("the tolerance is not a finite number from 0"));
        }
        all.push(Reference {
            module: module.trim().into(),
            call: call.trim().into(),
            want: want.map_err(|_| bad("the expected result is not a list of numbers"))?,
            tolerance: limit,
            relative: number.is_some(),
        });
    }
    match all.is_empty() {
        true => Err("no call".into()),
        false => Ok(all),
    }
}

impl Reference {
    /// The function that is called, named as in the manifest.
    pub fn function(&self) -> String {
        let name = self.call.split('(').next().unwrap_or_default().trim();
        match self.module.as_str() {
            "mod" => name.to_string(),
            module => format!("{module}.{name}"),
        }
    }

    pub fn matches(&self, printed: &str) -> bool {
        let numbers = printed.split(['[', ']', '(', ')', ',', ' ', '\n']).filter(|s| !s.is_empty());
        let Ok(got) = numbers.map(str::parse).collect::<Result<Vec<f64>, _>>() else { return false };
        got.len() == self.want.len() && got.iter().zip(&self.want).all(|(got, want)| self.is_close(*got, *want))
    }

    fn is_close(&self, got: f64, want: f64) -> bool {
        let least = if self.relative { 0.0 } else { 1.0 };
        got == want || (got.is_nan() && want.is_nan()) || (got - want).abs() <= self.tolerance * want.abs().max(least)
    }
}

/// Runs every call in all executors and compares. The result is what was printed.
pub fn run(folder: &Path, package: &Package, evidence: &str) -> Result<Vec<String>, String> {
    let text = std::fs::read_to_string(folder.join(evidence)).map_err(|e| format!("cannot read {evidence}: {e}"))?;
    let references = parse(&text).map_err(|e| format!("{evidence}, {e}"))?;
    let exports: BTreeSet<&str> = package.manifest.exports.iter().map(|e| e.name.as_str()).collect();
    let mut modules: BTreeMap<&str, Vec<&Reference>> = BTreeMap::new();
    for reference in &references {
        // `sum(...)` would run the builtin and say nothing about the library.
        if !exports.contains(reference.function().as_str()) {
            return Err(format!("{evidence}: `{}` is no function of the library", reference.function()));
        }
        modules.entry(&reference.module).or_default().push(reference);
    }

    let (name, _) = package_folder(folder)?;
    let mut lines = Vec::new();
    for (module, references) in modules {
        let import = match module {
            "mod" => name.clone(),
            _ => format!("{name}.{module}"),
        };
        let calls: String = references.iter().map(|r| format!("print({});\n", r.call)).collect();
        let program = format!("import {import}\n{calls}");
        let what = format!("{evidence}, module `{module}`");
        let printed = attest::agree(attest::outputs_of(folder, &what, &program)?.runs)?;
        if printed.len() != references.len() {
            return Err(format!("{what}: {} calls printed {} times", references.len(), printed.len()));
        }
        for (reference, printed) in references.iter().zip(printed) {
            if !reference.matches(&printed) {
                let call = &reference.call;
                return Err(format!("{evidence}: {call} is {printed}, expected {:?}", reference.want));
            }
            lines.push(format!("{} {printed}", reference.function()));
        }
    }
    Ok(lines)
}
