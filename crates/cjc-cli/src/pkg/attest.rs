//! Runs a library's program `certs/attest.cjcl` in every way that a user can, and compares.
//!
//! Equal output shows that the results do not depend on the executor or the optimizer. It does not
//! show that they are right.

use std::collections::BTreeSet;
use std::path::Path;

use super::exports::Package;
use super::hashes::{names_in, package_folder};

/// Below the package's folder.
pub const PROGRAM: &str = "certs/attest.cjcl";
pub const SEED: u64 = 42;

/// The output of the program, the same in all executors.
pub fn run(folder: &Path, package: &Package) -> Result<Vec<String>, String> {
    agree(outputs(folder, package)?)
}

/// The output that all runs have in common.
pub fn agree(runs: Vec<(&str, Vec<String>)>) -> Result<Vec<String>, String> {
    let mut runs = runs.into_iter();
    let (first, output) = runs.next().ok_or("nothing was run")?;
    for (way, other) in runs {
        if let Some(difference) = difference(&output, &other) {
            return Err(format!("{first} and {way} disagree, {difference}"));
        }
    }
    Ok(output)
}

/// What the program prints in each executor.
pub fn outputs(folder: &Path, package: &Package) -> Result<Vec<(&'static str, Vec<String>)>, String> {
    let file = folder.join(PROGRAM);
    let program = std::fs::read_to_string(&file).map_err(|e| format!("cannot read {}: {e}", file.display()))?;
    let (name, root) = package_folder(folder)?;
    let cannot = |e: cjc_module::ModuleError| format!("{PROGRAM}: {e}");
    let graph = cjc_module::module_graph_of(&root, &program).map_err(cannot)?;
    cjc_module::enforce_visibility(&graph)?;
    let resolved = cjc_module::resolve_modules(&graph).map_err(cannot)?;

    let used: BTreeSet<String> = match resolved.modules.last() {
        Some((_, main)) => names_in(&main.declarations).into_iter().collect(),
        None => BTreeSet::new(),
    };
    let full = |export: &str| format!("{name}.{export}").replace('.', "::");
    let missing: Vec<&str> =
        package.manifest.exports.iter().map(|e| e.name.as_str()).filter(|e| !used.contains(&full(e))).collect();
    if !missing.is_empty() {
        return Err(format!("{PROGRAM} does not use {}", missing.join(", ")));
    }

    let mir = cjc_module::merge_resolved(&graph, &resolved).map_err(cannot)?;
    let optimized = cjc_mir::optimize::optimize_program(&mir);
    let (_, eval) =
        cjc_eval::run_resolved_modules(&resolved, SEED).map_err(|e| format!("{PROGRAM} in cjc-eval: {e}"))?;
    let mut outputs = vec![("cjc-eval", eval.output)];
    for (way, mir) in [("MIR", mir), ("optimized MIR", optimized)] {
        let (_, mir) =
            cjc_mir_exec::run_merged_modules(mir, &resolved, SEED).map_err(|e| format!("{PROGRAM} in {way}: {e}"))?;
        outputs.push((way, mir.output));
    }
    Ok(outputs)
}

/// Where two outputs differ first.
pub fn difference(a: &[String], b: &[String]) -> Option<String> {
    if let Some(at) = (0..a.len().min(b.len())).find(|i| a[*i] != b[*i]) {
        return Some(format!("line {}: `{}` and `{}`", at + 1, a[at], b[at]));
    }
    (a.len() != b.len()).then(|| format!("{} and {} lines", a.len(), b.len()))
}
