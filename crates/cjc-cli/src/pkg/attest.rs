//! Runs a library's program `certs/attest.cjcl` in every way that a user can, and compares.
//!
//! Equal output shows that the results do not depend on the executor or the optimizer. It does not
//! show that they are right.

use std::collections::BTreeSet;
use std::ffi::OsStr;
use std::path::Path;
use std::process::Command;

use super::exports::Package;
use super::hashes::{names_in, package_folder, package_of};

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
    let (name, _) = package_folder(folder)?;
    let full = |export: &str| format!("{name}.{export}").replace('.', "::");
    let Outputs { names, runs } = outputs_of(folder, PROGRAM, &program)?;
    let missing: Vec<&str> =
        package.manifest.exports.iter().map(|e| e.name.as_str()).filter(|e| !names.contains(&full(e))).collect();
    match missing.is_empty() {
        true => Ok(runs),
        false => Err(format!("{PROGRAM} does not use {}", missing.join(", "))),
    }
}

pub struct Outputs {
    /// The names that the program uses, as the module resolver writes them: `package::module::f`.
    pub names: BTreeSet<String>,
    /// Executor and what it printed.
    pub runs: Vec<(&'static str, Vec<String>)>,
}

/// Runs `program`, which can import the package in `folder`. `what` names it in errors.
pub fn outputs_of(folder: &Path, what: &str, program: &str) -> Result<Outputs, String> {
    let (package, root) = package_folder(folder)?;
    let cannot = |e: cjc_module::ModuleError| format!("{what}: {e}");
    let graph = cjc_module::module_graph_of(&root, program).map_err(cannot)?;
    cjc_module::enforce_visibility(&graph)?;
    // The hashes of the library cover what its functions reach, but not what this program adds.
    let imports = graph.modules[&graph.entry].imports.iter().filter_map(|i| i.resolved_module.as_ref());
    let other = imports.filter_map(|id| package_of(&graph.modules.get(id)?.file_path, &root)).find(|p| *p != package);
    if let Some(other) = other {
        return Err(format!("{what} imports `{other}`; it can import only `{package}`"));
    }
    let resolved = cjc_module::resolve_modules(&graph).map_err(cannot)?;
    let names = match resolved.modules.last() {
        Some((_, main)) => names_in(&main.declarations).into_iter().collect(),
        None => BTreeSet::new(),
    };

    let mir = cjc_module::merge_resolved(&graph, &resolved).map_err(cannot)?;
    let optimized = cjc_mir::optimize::optimize_program(&mir);
    let (_, eval) =
        cjc_eval::run_resolved_modules(&resolved, SEED).map_err(|e| format!("{what} in cjc-eval: {e}"))?;
    let mut runs = vec![("cjc-eval", eval.output)];
    for (way, mir) in [("MIR", mir), ("optimized MIR", optimized)] {
        let (_, mir) =
            cjc_mir_exec::run_merged_modules(mir, &resolved, SEED).map_err(|e| format!("{what} in {way}: {e}"))?;
        runs.push((way, mir.output));
    }
    Ok(Outputs { names, runs })
}

/// Before the result in the output of a child process: the executors print while they run, and the
/// result follows once more after this line.
const RESULT: &str = "==== result ====\n";

/// What a child process prints for `in_child`.
pub fn child_text(lines: &[String]) -> String {
    format!("{RESULT}{}\n", lines.join("\n"))
}

/// Starts `cjcl pkg ARGS` with this number of threads and returns its result.
pub fn in_child(args: &[&OsStr], threads: &str) -> Result<String, String> {
    let exe = std::env::current_exe().map_err(|e| format!("cannot start cjcl again: {e}"))?;
    let result = Command::new(exe)
        .arg("pkg")
        .args(args)
        .env("RAYON_NUM_THREADS", threads)
        .output()
        .map_err(|e| format!("cannot start cjcl again: {e}"))?;
    if !result.status.success() {
        let text = String::from_utf8_lossy(&result.stderr);
        return Err(format!("with {threads} threads: {}", text.trim().trim_start_matches("error: ")));
    }
    match String::from_utf8_lossy(&result.stdout).rsplit_once(RESULT) {
        Some((_, text)) => Ok(text.to_string()),
        None => Err(format!("with {threads} threads: no result")),
    }
}

/// The output of the program, the same in all executors with 1 and with 8 threads.
pub fn with_threads(folder: &Path) -> Result<String, String> {
    same_with_threads(|threads| in_child(&["attest-here".as_ref(), folder.as_os_str()], threads))
}

/// `run` gets the number of threads.
pub fn same_with_threads(run: impl Fn(&str) -> Result<String, String>) -> Result<String, String> {
    let (one, eight) = (run("1")?, run("8")?);
    let lines = |text: &str| text.lines().map(str::to_string).collect::<Vec<_>>();
    match difference(&lines(&one), &lines(&eight)) {
        Some(difference) => Err(format!("1 and 8 threads disagree, {difference}")),
        None => Ok(one),
    }
}

/// Where two outputs differ first.
pub fn difference(a: &[String], b: &[String]) -> Option<String> {
    if let Some(at) = (0..a.len().min(b.len())).find(|i| a[*i] != b[*i]) {
        return Some(format!("line {}: `{}` and `{}`", at + 1, a[at], b[at]));
    }
    (a.len() != b.len()).then(|| format!("{} and {} lines", a.len(), b.len()))
}
