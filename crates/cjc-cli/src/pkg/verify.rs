//! `cjcl pkg verify`: is the evidence of the certificates still good? It runs all of it again.
//!
//! A certificate alone proves nothing, because whoever can edit the library can edit it.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use cjc_snap::hash::{hex_string, sha256};

use super::certificate::{self, Certificate, Kind, Now};
use super::exports::Package;
use super::manifest::Trust;
use super::tools::{self, Problem, Tool};
use super::{attest, hashes, references};

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Finding {
    /// The evidence was run and holds, or did so earlier on this computer.
    Passed { what: String, earlier: bool },
    /// The certificate is about other code, another runtime or other evidence.
    Old(String),
    Failed(String),
    /// There is no tool for it here. The certificate does not count.
    NotChecked(String),
}

pub struct Report {
    /// Path, kind and what was found.
    pub certificates: Vec<(String, Kind, Finding)>,
    /// Name, declared, worth.
    pub levels: Vec<(String, Trust, Trust)>,
}

impl Report {
    /// Every certificate passed, and every level is worth what it says.
    pub fn is_fine(&self) -> bool {
        self.certificates.iter().all(|(_, _, f)| matches!(f, Finding::Passed { .. }))
            && self.levels.iter().all(|(_, declared, worth)| declared == worth)
    }
}

/// What a run of the evidence gave.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Outcome {
    result_hash: String,
    what: String,
    earlier: bool,
}

/// Where earlier results are, below the user's folder for such files.
pub fn cache_folder() -> Option<PathBuf> {
    if let Some(folder) = std::env::var_os("CJC_CACHE_DIR") {
        return Some(PathBuf::from(folder));
    }
    let base = std::env::var_os("LOCALAPPDATA").or_else(|| std::env::var_os("XDG_CACHE_HOME")).map(PathBuf::from);
    let base = base.or_else(|| Some(PathBuf::from(std::env::var_os("HOME")?).join(".cache")))?;
    Some(base.join("cjc").join("verify"))
}

/// `proofs`: also run Lean, Z3 and Scholium? A Lean file is a program, so those of a dependency wait
/// until the user asks for them.
pub fn verify(folder: &Path, package: &Package, cache: Option<&Path>, proofs: bool) -> Result<Report, String> {
    let certificates = certificate::read_all(folder, package)?;
    let now = certificate::now(folder, package, &certificates)?;
    let mut runner = Runner { folder, package, now: &now, cache, proofs: true, attest: None };
    runner.proofs = proofs;
    let mut good = BTreeMap::new();
    let mut found = Vec::new();
    for (path, certificate) in &certificates {
        let finding = runner.finding(certificate);
        if matches!(finding, Finding::Passed { .. }) {
            good.insert(path.clone(), certificate.clone());
        }
        found.push((path.clone(), certificate.kind, finding));
    }
    Ok(Report { certificates: found, levels: certificate::worth(package, &now, &good) })
}

/// Runs the evidence for the code as it is now, and writes the new hashes into the certificates
/// whose evidence holds. Returns a line for each.
pub fn renew(folder: &Path, package: &Package, cache: Option<&Path>) -> Result<Vec<String>, String> {
    let certificates = certificate::read_all(folder, package)?;
    let now = certificate::now(folder, package, &certificates)?;
    let mut runner = Runner { folder, package, now: &now, cache, proofs: true, attest: None };
    let mut lines = Vec::new();
    for (path, old) in certificates {
        let new = match runner.renewed(&old) {
            Ok(new) => new,
            Err(Problem::Missing(why) | Problem::Refused(why)) => {
                lines.push(format!("not renewed: {path}: {why}"));
                continue;
            }
        };
        if new != old {
            std::fs::write(folder.join(&path), new.text()).map_err(|e| format!("cannot write {path}: {e}"))?;
            lines.push(format!("renewed: {path}"));
        }
    }
    Ok(lines)
}

struct Runner<'a> {
    folder: &'a Path,
    package: &'a Package,
    now: &'a Now,
    cache: Option<&'a Path>,
    proofs: bool,
    /// `parity` and `replay` look at the same run.
    attest: Option<Result<String, String>>,
}

impl Runner<'_> {
    fn finding(&mut self, certificate: &Certificate) -> Finding {
        if certificate.runtime_hash != self.now.runtime_hash {
            return Finding::Old("the runtime is another one now".into());
        }
        match self.now.evidence.get(&certificate.evidence) {
            Some(hash) if *hash == certificate.evidence_hash => {}
            Some(_) => return Finding::Old(format!("{} is another one now", certificate.evidence)),
            None => return Finding::Failed(format!("cannot read {}", certificate.evidence)),
        }
        // `effective_trust` drops the functions that changed. The others keep their level if the evidence
        // still gives the recorded result.
        let changed = self.changed(certificate);
        let note = match changed[..] {
            [] => String::new(),
            [one] => format!("`{one}` is another function now"),
            [first, ..] => format!("`{first}` and {} more are other functions now", changed.len() - 1),
        };
        if changed.len() == certificate.functions.len() {
            return Finding::Old(note);
        }
        let (outcome, tool) = match self.run(certificate) {
            Ok(done) => done,
            Err(Problem::Missing(why)) => return Finding::NotChecked(why),
            Err(Problem::Refused(why)) => return Finding::Failed(why),
        };
        match tool {
            Some(tool) if tool != certificate.tool => {
                Finding::Old(format!("it was written with {}, and this is {tool}", certificate.tool))
            }
            _ if outcome.result_hash != certificate.result_hash && !note.is_empty() => {
                Finding::Old(format!("{note}, and the result is not the recorded one"))
            }
            _ if outcome.result_hash != certificate.result_hash => {
                Finding::Failed(format!("the result is {}, not the recorded one", outcome.result_hash))
            }
            _ if note.is_empty() => Finding::Passed { what: outcome.what, earlier: outcome.earlier },
            _ => Finding::Passed { what: format!("{}; but {note}", outcome.what), earlier: outcome.earlier },
        }
    }

    fn changed<'c>(&self, certificate: &'c Certificate) -> Vec<&'c str> {
        let differs = |(name, hash): &(&'c String, &String)| self.now.functions.get(*name) != Some(hash);
        certificate.functions.iter().filter(differs).map(|(name, _)| name.as_str()).collect()
    }

    fn renewed(&mut self, old: &Certificate) -> Result<Certificate, Problem> {
        let mut new = old.clone();
        if let Some(name) = old.functions.keys().find(|name| !self.now.functions.contains_key(*name)) {
            return Err(Problem::Refused(format!("there is no function `{name}`")));
        }
        if old.kind.is_proof() {
            // The proof is as true as before, but is it still about this code? No tool sees that.
            if let Some(name) = self.changed(old).first() {
                return Err(Problem::Refused(format!(
                    "`{name}` changed. If the proof still describes it, write the hash from `cjcl pkg hash` into the \
                     certificate"
                )));
            }
            if old.runtime_hash != self.now.runtime_hash {
                return Err(Problem::Refused(
                    "the runtime changed. If the proof still describes it, write its hash from `cjcl pkg hash` into the \
                     certificate"
                        .into(),
                ));
            }
        }
        for (name, hash) in &mut new.functions {
            hash.clone_from(&self.now.functions[name]);
        }
        new.runtime_hash.clone_from(&self.now.runtime_hash);
        let evidence = self.now.evidence.get(&old.evidence);
        let evidence = evidence.ok_or_else(|| Problem::Refused(format!("cannot read {}", old.evidence)))?;
        new.evidence_hash.clone_from(evidence);
        let (outcome, tool) = self.run(&new)?;
        new.result_hash = outcome.result_hash;
        new.tool = tool.unwrap_or_else(|| format!("cjcl {}", env!("CARGO_PKG_VERSION")));
        Ok(new)
    }

    /// Runs the evidence, or finds an earlier run of the same. For a checker from outside also its name.
    fn run(&mut self, certificate: &Certificate) -> Result<(Outcome, Option<String>), Problem> {
        let own = matches!(certificate.kind, Kind::Parity | Kind::Replay | Kind::Tests);
        if !own && !self.proofs {
            return Err(Problem::Missing("proofs of a dependency run only with --run-proofs".into()));
        }
        let tool: Option<Tool> = match certificate.kind {
            Kind::Parity | Kind::Replay | Kind::Tests => None,
            Kind::Lean => Some(tools::lean()?),
            Kind::Z3 => Some(tools::z3()?),
            Kind::Scholium => Some(tools::scholium()?),
            Kind::Bound => return Err(Problem::Missing("no tool for bounds is in use yet".into())),
        };
        let key = self.key(certificate, tool.as_ref());
        let name = tool.as_ref().map(|t| t.name.clone());
        if let Some(outcome) = self.earlier(&key) {
            return Ok((outcome, name));
        }
        let file = self.folder.join(&certificate.evidence);
        let (result, what) = match (certificate.kind, &tool) {
            (Kind::Parity | Kind::Replay, _) => self.attested(certificate)?,
            (Kind::Tests, _) => self.tested(certificate)?,
            (Kind::Lean, Some(tool)) => {
                (tool.check_lean(&file, &certificate.theorems)?, format!("about a model: {}", certificate.theorems.join(", ")))
            }
            (Kind::Z3, Some(tool)) => (tool.check_z3(&file)?, "about a model, which has no counterexample".into()),
            (_, Some(tool)) => {
                let result = tool.check_scholium(&file)?;
                let what = format!("{} checks of Rust code; they count for no function in CJC-Lang", result.lines().count());
                (result, what)
            }
            (kind, None) => return Err(Problem::Missing(format!("no tool for `{}`", kind.name()))),
        };
        let outcome = Outcome { result_hash: hashes::text_hash(&result), what, earlier: false };
        self.remember(&key, &outcome);
        Ok((outcome, name))
    }

    fn attested(&mut self, certificate: &Certificate) -> Result<(String, String), Problem> {
        if certificate.evidence != attest::PROGRAM {
            return Err(Problem::Refused(format!("the evidence must be {}", attest::PROGRAM)));
        }
        let folder = self.folder;
        let text = self.attest.get_or_insert_with(|| attest::with_threads(folder)).clone().map_err(Problem::Refused)?;
        let lines = text.lines().count();
        let what = match certificate.kind {
            Kind::Parity => format!("{lines} lines, equal in every executor with 1 and 8 threads"),
            _ => format!("{lines} lines, equal to the recorded ones"),
        };
        Ok((text, what))
    }

    fn tested(&self, certificate: &Certificate) -> Result<(String, String), Problem> {
        let evidence = &certificate.evidence;
        let text = std::fs::read_to_string(self.folder.join(evidence));
        let text = text.map_err(|e| Problem::Refused(format!("cannot read {evidence}: {e}")))?;
        let all = references::parse(&text).map_err(|e| Problem::Refused(format!("{evidence}, {e}")))?;
        let without = certificate.functions.keys().find(|name| !all.iter().any(|r| r.function() == **name));
        if let Some(name) = without {
            return Err(Problem::Refused(format!("{evidence} does not call `{name}`")));
        }
        let args = ["tests-here".as_ref(), self.folder.as_os_str(), evidence.as_ref()];
        let result = attest::in_child(&args, "1").map_err(Problem::Refused)?;
        let widest = all.iter().map(|r| r.tolerance).fold(0.0, f64::max);
        Ok((result, format!("{} calls against other software, the widest tolerance is {widest:e}", all.len())))
    }

    /// Everything that the result depends on, as text.
    fn key(&self, certificate: &Certificate, tool: Option<&Tool>) -> String {
        let mut key = format!(
            "cjcl pkg verify 1, cjcl {}\nkind {}\ntool {}\nevidence {} {}\nruntime {}\ntheorems {}\n",
            env!("CARGO_PKG_VERSION"),
            certificate.kind.name(),
            tool.map_or("cjcl", |t| &t.identity),
            certificate.evidence,
            self.now.evidence.get(&certificate.evidence).map_or("", String::as_str),
            self.now.runtime_hash,
            certificate.theorems.join(" "),
        );
        // The program can call every function, not only those that the certificate names.
        for (name, hash) in &self.package.hashes {
            let named = if certificate.functions.contains_key(name) { "named" } else { "" };
            key += &format!("function {name} {hash} {named}\n");
        }
        key
    }

    fn cache_file(&self, key: &str) -> Option<PathBuf> {
        Some(self.cache?.join(format!("{}.txt", hex_string(&sha256(key.as_bytes())))))
    }

    fn earlier(&self, key: &str) -> Option<Outcome> {
        let text = std::fs::read_to_string(self.cache_file(key)?).ok()?;
        // The whole key, not only the name of the file.
        let rest = text.strip_prefix(key)?.strip_prefix("result ")?;
        let (result_hash, what) = rest.split_once('\n')?;
        Some(Outcome { result_hash: result_hash.into(), what: what.trim_end().into(), earlier: true })
    }

    /// Only for a run that passed. A cache that cannot be written costs time, nothing else.
    fn remember(&self, key: &str, outcome: &Outcome) {
        if let (Some(folder), Some(file)) = (self.cache, self.cache_file(key)) {
            let _ = std::fs::create_dir_all(folder);
            let _ = std::fs::write(file, format!("{key}result {}\n{}\n", outcome.result_hash, outcome.what));
        }
    }
}
