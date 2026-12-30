//! The checkers that `cjcl pkg verify` starts: Lean, Z3 and Scholium. None is part of cjcl, and
//! none is downloaded. A certificate names a kind and a file; the command is built here.

use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

use cjc_snap::hash::{hex_string, sha256};

/// The version of `proofs/lean/lean-toolchain`. Another one could accept other proofs.
pub const LEAN: &str = "leanprover/lean4:v4.36.0";
/// The version of `oracles/teachers.lock.json`.
pub const Z3: &str = "5.5.0";
/// What a theorem may rest on: the rule of `scripts/check_lean.ps1`.
const AXIOMS: [&str; 2] = ["propext", "Quot.sound"];
const LIMIT: Duration = Duration::from_secs(600);

/// Why there is no result.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Problem {
    /// The tool is not here, or in another version.
    Missing(String),
    /// The tool, or a rule about the evidence, says no.
    Refused(String),
}

use Problem::{Missing, Refused};

/// A checker that is on this computer.
#[derive(Debug, Clone)]
pub struct Tool {
    program: PathBuf,
    /// For the certificate.
    pub name: String,
    /// Two programs that could give different results have different ones.
    pub identity: String,
}

/// `$CJC_LEAN` (the folder with `lean` and `leanchecker`), or what elan has installed.
pub fn lean() -> Result<Tool, Problem> {
    let home = std::env::var_os("ELAN_HOME").map(PathBuf::from).or_else(|| {
        let home = std::env::var_os("USERPROFILE").or_else(|| std::env::var_os("HOME"))?;
        Some(Path::new(&home).join(".elan"))
    });
    let installed = home.map(|h| h.join("toolchains").join(LEAN.replace('/', "--").replace(':', "---")).join("bin"));
    // Not `lean` from the PATH: that is elan, which can download another version.
    let folder = std::env::var_os("CJC_LEAN").map(PathBuf::from).or(installed);
    let folder = folder.filter(|f| f.join(exe("lean")).is_file() && f.join(exe("leanchecker")).is_file());
    let folder = folder.ok_or_else(|| Missing(format!("{LEAN} is not installed")))?;
    let version = run(Command::new(folder.join(exe("lean"))).arg("--version")).map_err(Missing)?.out;
    let number = LEAN.rsplit_once(":v").map_or(LEAN, |(_, number)| number);
    if !version.contains(&format!("version {number},")) {
        return Err(Missing(format!("{LEAN} is needed, but there is {}", version.trim())));
    }
    Ok(Tool { program: folder, name: LEAN.into(), identity: LEAN.into() })
}

/// `$CJC_Z3`, or `z3` from the PATH.
pub fn z3() -> Result<Tool, Problem> {
    let program = find("CJC_Z3", "z3").ok_or_else(|| Missing("z3 is not installed".into()))?;
    let version = run(Command::new(&program).arg("--version")).map_err(Missing)?.out;
    if !version.contains(&format!("version {Z3} ")) {
        return Err(Missing(format!("z3 {Z3} is needed, but there is {}", version.trim())));
    }
    Ok(Tool { program, name: format!("z3 {Z3}"), identity: format!("z3 {Z3}") })
}

/// `$CJC_SCHOLIUM`, or `scholium` from the PATH.
pub fn scholium() -> Result<Tool, Problem> {
    let program = find("CJC_SCHOLIUM", "scholium").ok_or_else(|| Missing("scholium is not installed".into()))?;
    // It contains the `cjc-ad` that it checks, so another build is another tool.
    let bytes = std::fs::read(&program).map_err(|e| Missing(format!("cannot read {}: {e}", program.display())))?;
    let identity = format!("scholium {}", hex_string(&sha256(&bytes)));
    Ok(Tool { program, name: "scholium".into(), identity })
}

impl Tool {
    /// Checks the Lean file and what the theorems rest on. The result names their axioms.
    pub fn check_lean(&self, file: &Path, theorems: &[String]) -> Result<String, Problem> {
        let folder = Scratch::new().map_err(Refused)?;
        let here = &folder.0;
        let cannot = |e: std::io::Error| Refused(format!("cannot write into {}: {e}", here.display()));
        std::fs::copy(file, here.join("Evidence.lean")).map_err(cannot)?;
        std::fs::write(here.join("Audit.lean"), audit(theorems)).map_err(cannot)?;
        let start = |program: &str, args: &[&str]| -> Result<Output, Problem> {
            let mut command = Command::new(self.program.join(exe(program)));
            let output = run(command.args(args).current_dir(here).env("LEAN_PATH", here)).map_err(Refused)?;
            match output.code {
                Some(0) => Ok(output),
                _ => Err(Refused(format!("{program} says no: {}", output.first_line()))),
            }
        };
        start("lean", &["-o", "Evidence.olean", "Evidence.lean"])?;
        // The kernel checks the compiled file again: a program in the source can put statements into it
        // that were never proved.
        start("leanchecker", &["Evidence"])?;
        let result = start("lean", &["Audit.lean"])?.out.replace("\r\n", "\n");
        let lines: Vec<&str> = result.lines().collect();
        if lines.len() != theorems.len() {
            return Err(Refused(format!("the audit printed {} lines for {} theorems", lines.len(), theorems.len())));
        }
        for (line, theorem) in lines.iter().zip(theorems) {
            let axioms = line.strip_prefix(theorem.as_str()).and_then(|rest| rest.strip_prefix(": "));
            let axioms = axioms.ok_or_else(|| Refused(format!("`{theorem}` is no theorem in the evidence")))?;
            if let Some(axiom) = axioms.split_whitespace().find(|a| !AXIOMS.contains(a)) {
                return Err(Refused(format!("`{theorem}` rests on `{axiom}`")));
            }
        }
        Ok(result)
    }

    /// Z3 must find no case for all the assertions, and one without the last. The last assertion is
    /// the opposite of the claim; if the others excluded every case, the claim would say nothing.
    pub fn check_z3(&self, file: &Path) -> Result<String, Problem> {
        let text = std::fs::read_to_string(file).map_err(|e| Refused(format!("cannot read {}: {e}", file.display())))?;
        let commands = smt_commands(&text).map_err(Refused)?;
        let last = commands.iter().rposition(|c| head(c) == "assert").ok_or(Refused("there is no `assert`".into()))?;
        let folder = Scratch::new().map_err(Refused)?;
        for (skip, want) in [(None, "unsat"), (Some(last), "sat")] {
            let kept = commands.iter().enumerate().filter(|(at, _)| Some(*at) != skip).map(|(_, c)| c.as_str());
            let path = folder.0.join("evidence.smt2");
            std::fs::write(&path, kept.collect::<Vec<_>>().join("\n")).map_err(|e| Refused(e.to_string()))?;
            let output = run(Command::new(&self.program).args(["-smt2", "-T:300"]).arg(&path)).map_err(Refused)?;
            if output.code != Some(0) || output.out.trim() != want {
                let which = if skip.is_some() { "without the last assertion" } else { "with all assertions" };
                return Err(Refused(format!("z3 says `{}` {which}, not `{want}`", output.first_line())));
            }
        }
        Ok("unsat\n".into())
    }

    /// Every line `OPERATION ; SHAPES`, with both backward passes.
    pub fn check_scholium(&self, file: &Path) -> Result<String, Problem> {
        let text = std::fs::read_to_string(file).map_err(|e| Refused(format!("cannot read {}: {e}", file.display())))?;
        let mut result = String::new();
        for line in text.lines().map(str::trim).filter(|l| !l.is_empty() && !l.starts_with('#')) {
            let parts = line.split_once(" ; ").filter(|(op, shapes)| !op.starts_with('-') && !shapes.starts_with('-'));
            let (op, shapes) = parts.ok_or_else(|| Refused(format!("`{line}` is not `operation ; shapes`")))?;
            for backward in ["main", "seeded"] {
                // Without `--ledger` it writes nothing.
                let args = ["check", "--op", op, "--shapes", shapes, "--backward", backward];
                let output = run(Command::new(&self.program).args(args)).map_err(Refused)?;
                match output.code {
                    Some(0) => result += &format!("{op} ; {shapes} ; {backward} ; pass\n"),
                    Some(1) => return Err(Refused(format!("scholium refuses {op} on {shapes}, {backward} backward"))),
                    _ => return Err(Refused(format!("scholium cannot check {op} on {shapes}: {}", output.first_line()))),
                }
            }
        }
        match result.is_empty() {
            true => Err(Refused("there is no operation".into())),
            false => Ok(result),
        }
    }
}

/// A Lean program that prints `NAME: AXIOMS` for each theorem.
///
/// `#print axioms` is not enough: for an imported file it repeats the list in the compiled file. This
/// one goes through the terms. `importModules` runs no code of the evidence.
fn audit(theorems: &[String]) -> String {
    let names: Vec<String> = theorems.iter().map(|t| format!("`{t}")).collect();
    AUDIT.replace("THEOREMS", &names.join(", "))
}

const AUDIT: &str = "\
import Lean.Elab.Command
import Init.System.IO
open Lean

partial def axiomsOf (env : Environment) : List Name → NameSet → NameSet → NameSet
  | [], _, found => found
  | name :: rest, seen, found =>
    if seen.contains name then axiomsOf env rest seen found else
    let seen := seen.insert name
    match env.find? name with
    | none => axiomsOf env rest seen (found.insert name)
    | some info =>
      let found := if info matches .axiomInfo _ then found.insert name else found
      let value := (info.value? (allowOpaque := true)).toList
      let more := match info with
        | .inductInfo i => i.ctors
        | _ => []
      let used := (info.type :: value).foldl (fun all e => e.getUsedConstants.toList ++ all) more
      axiomsOf env (used ++ rest) seen found

#eval show IO Unit from do
  let env ← importModules #[{ module := `Evidence }] {}
  for name in [THEOREMS] do
    match env.find? name with
    | some (.thmInfo _) =>
      let axioms := (axiomsOf env [name] {} {}).toArray.map toString
      IO.println s!\"{name}: {\" \".intercalate (axioms.qsort (· < ·)).toList}\"
    | _ => IO.println s!\"{name} is no theorem\"
";

/// The commands of an SMT-LIB file. Only those that state a problem, and one `(check-sat)` at the end:
/// `echo` could print the answer, and options can write files.
fn smt_commands(text: &str) -> Result<Vec<String>, String> {
    const ALLOWED: [&str; 14] = [
        "set-logic", "set-info", "declare-sort", "declare-const", "declare-fun", "declare-datatype",
        "declare-datatypes", "define-sort", "define-const", "define-fun", "define-fun-rec", "define-funs-rec",
        "assert", "check-sat",
    ];
    let mut commands = Vec::new();
    let (mut command, mut depth) = (String::new(), 0);
    let mut chars = text.chars();
    while let Some(c) = chars.next() {
        match c {
            ';' => {
                chars.by_ref().find(|c| *c == '\n');
                command.push('\n');
                continue;
            }
            // A text or a quoted name can contain brackets.
            '"' | '|' if depth > 0 => {
                command.push(c);
                let rest: Vec<char> = chars.clone().take_while(|d| *d != c).collect();
                command.extend(&rest);
                if chars.nth(rest.len()).is_none() {
                    return Err(format!("`{c}` is not closed"));
                }
            }
            '(' => depth += 1,
            ')' if depth > 0 => depth -= 1,
            _ if depth > 0 || c.is_whitespace() => {}
            _ => return Err(format!("`{c}` stands outside of a command")),
        }
        if depth > 0 || !command.trim().is_empty() {
            command.push(c);
        }
        if depth == 0 && !command.trim().is_empty() {
            commands.push(std::mem::take(&mut command).trim().to_string());
        }
    }
    if depth > 0 {
        return Err("a bracket is not closed".into());
    }
    if let Some(other) = commands.iter().map(|c| head(c)).find(|h| !ALLOWED.contains(h)) {
        return Err(format!("the command `{other}` is not allowed"));
    }
    let first = commands.iter().position(|c| head(c) == "check-sat");
    if first.is_none() || first != commands.len().checked_sub(1) {
        return Err("there must be one `(check-sat)`, at the end".into());
    }
    Ok(commands)
}

/// The first word of a command.
fn head(command: &str) -> &str {
    let inner = command.trim_start_matches('(').trim_start();
    &inner[..inner.find(|c: char| c.is_whitespace() || matches!(c, '(' | ')' | '"' | '|')).unwrap_or(inner.len())]
}

fn exe(name: &str) -> String {
    format!("{name}{}", std::env::consts::EXE_SUFFIX)
}

fn find(variable: &str, name: &str) -> Option<PathBuf> {
    match std::env::var_os(variable) {
        Some(path) => Some(PathBuf::from(path)).filter(|p| p.is_file()),
        None => std::env::split_paths(&std::env::var_os("PATH")?).map(|f| f.join(exe(name))).find(|p| p.is_file()),
    }
}

struct Output {
    /// `None`: ended by a signal.
    code: Option<i32>,
    out: String,
    err: String,
}

impl Output {
    fn first_line(&self) -> &str {
        self.out.lines().chain(self.err.lines()).map(str::trim).find(|l| !l.is_empty()).unwrap_or("nothing")
    }
}

fn run(command: &mut Command) -> Result<Output, String> {
    let name = Path::new(command.get_program()).file_stem().unwrap_or_default().to_string_lossy().into_owned();
    command.stdin(Stdio::null()).stdout(Stdio::piped()).stderr(Stdio::piped());
    let mut child = command.spawn().map_err(|e| format!("cannot start {name}: {e}"))?;
    let read = |mut from: Box<dyn Read + Send>| {
        std::thread::spawn(move || {
            let mut bytes = Vec::new();
            let _ = from.read_to_end(&mut bytes);
            String::from_utf8_lossy(&bytes).into_owned()
        })
    };
    let out = child.stdout.take().map(|o| read(Box::new(o)));
    let err = child.stderr.take().map(|e| read(Box::new(e)));
    let begin = Instant::now();
    let status = loop {
        match child.try_wait().map_err(|e| format!("{name}: {e}"))? {
            Some(status) => break status,
            None if begin.elapsed() > LIMIT => {
                let _ = child.kill();
                let _ = child.wait();
                return Err(format!("{name} gave no answer in {} seconds", LIMIT.as_secs()));
            }
            None => std::thread::sleep(Duration::from_millis(10)),
        }
    };
    let text = |thread: Option<std::thread::JoinHandle<String>>| thread.and_then(|t| t.join().ok()).unwrap_or_default();
    Ok(Output { code: status.code(), out: text(out), err: text(err) })
}

/// An empty folder that is removed at the end.
pub(super) struct Scratch(PathBuf);

impl Scratch {
    pub(super) fn path(&self) -> &Path {
        &self.0
    }

    pub(super) fn new() -> Result<Scratch, String> {
        let base = std::env::temp_dir();
        for number in 0..1000 {
            let path = base.join(format!("cjcl-verify-{}-{number}", std::process::id()));
            // Fails if it exists, so nobody else can have prepared it.
            match std::fs::create_dir(&path) {
                Ok(()) => return Ok(Scratch(path)),
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(e) => return Err(format!("cannot create {}: {e}", path.display())),
            }
        }
        Err(format!("{} is full of old folders", base.display()))
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_a_problem_can_stand_in_an_smt_file() {
        let good = "; a (comment\n(declare-const |a) b| Int)\n(assert (= |a) b| 1)) (check-sat)\n";
        assert_eq!(smt_commands(good).unwrap(), ["(declare-const |a) b| Int)", "(assert (= |a) b| 1))", "(check-sat)"]);
        assert_eq!(head("( assert(= 1 1))"), "assert");
        for (text, want) in [
            ("(echo \"unsat\")(check-sat)", "the command `echo` is not allowed"),
            ("(set-option :x 1)(check-sat)", "the command `set-option` is not allowed"),
            ("(assert true)", "one `(check-sat)`"),
            ("(check-sat)(check-sat)", "one `(check-sat)`"),
            ("(check-sat)(assert true)", "one `(check-sat)`"),
            ("", "one `(check-sat)`"),
            ("(assert true", "a bracket is not closed"),
            ("(assert |x)(check-sat)", "`|` is not closed"),
            ("unsat (check-sat)", "`u` stands outside"),
            (")(check-sat)", "`)` stands outside"),
        ] {
            let e = smt_commands(text).unwrap_err();
            assert!(e.contains(want), "{text}: {e}");
        }
    }
}
