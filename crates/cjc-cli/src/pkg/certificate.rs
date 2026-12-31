//! Certificates: which evidence was seen, for which exact code. One file each, `certs/*.toml`.
//!
//! A certificate is a claim. Whoever can edit the library can edit it, so `cjcl pkg verify` runs the
//! evidence again.

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use crate::toml_min;

use super::exports::Package;
use super::hashes;
use super::manifest::{is_hash, Fields, Trust};

/// What was done.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Kind {
    /// All executors printed the same bits.
    Parity,
    /// The output is the one that was recorded.
    Replay,
    /// Results were compared with references from other software.
    Tests,
    /// Scholium compared an operation with its specification.
    Scholium,
    /// Lean accepted a proof of a bound on the rounding error, for a model of the code.
    Bound,
    /// Lean accepted a proof about a model of the code.
    Lean,
    /// Z3 found no case in which a statement about a model fails. No level rests on this alone.
    Z3,
}

impl Kind {
    pub const ALL: [Kind; 7] =
        [Kind::Parity, Kind::Replay, Kind::Tests, Kind::Scholium, Kind::Bound, Kind::Lean, Kind::Z3];

    pub fn name(self) -> &'static str {
        match self {
            Kind::Parity => "parity",
            Kind::Replay => "replay",
            Kind::Tests => "tests",
            Kind::Scholium => "scholium",
            Kind::Bound => "bound",
            Kind::Lean => "lean",
            Kind::Z3 => "z3",
        }
    }

    /// Is it about a model, so that a person must say which code the model describes?
    pub fn is_proof(self) -> bool {
        matches!(self, Kind::Bound | Kind::Lean | Kind::Z3)
    }
}

/// Do these kinds of evidence, all valid, support `level`? The table of the design, section 5.
pub fn supports(kinds: &BTreeSet<Kind>, level: Trust) -> bool {
    let has = |kind| kinds.contains(&kind);
    // Parity and replay only repeat what the code gives, so a function that always returns 0 has both.
    let tested = has(Kind::Parity) && has(Kind::Tests);
    match level {
        Trust::Unverified => true,
        Trust::Tested => tested,
        Trust::Checked => tested && has(Kind::Scholium),
        // These two are about a model. `tests` is what compares the code with something else.
        Trust::Bounded => tested && has(Kind::Bound),
        Trust::ProvenModel => tested && has(Kind::Lean),
        // Nothing here can check a link from a proof to the code itself.
        Trust::ProvenCode => false,
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Certificate {
    pub kind: Kind,
    /// Function → its `code_hash` when the evidence was seen.
    pub functions: BTreeMap<String, String>,
    /// The runtime at that time.
    pub runtime_hash: String,
    /// The version of the program that saw it.
    pub tool: String,
    /// A file below the package's folder, and its hash.
    pub evidence: String,
    pub evidence_hash: String,
    /// What the evidence printed.
    pub result_hash: String,
    /// For `lean` and `bound`: the theorems in the evidence that the certificate is about.
    pub theorems: Vec<String>,
}

/// The hashes of the files as they are now.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Now {
    /// Function → `code_hash`.
    pub functions: BTreeMap<String, String>,
    pub runtime_hash: String,
    /// Evidence file → its hash. A file that is missing has no entry.
    pub evidence: BTreeMap<String, String>,
}

/// What is the level `declared` of the function `name` still worth?
///
/// `certificates` are those that the manifest names for this function.
///
/// A certificate counts only if the function, the runtime and the evidence are what they were. The
/// result is the strongest level that the remaining kinds support, but never more than `declared`.
pub fn effective_trust(name: &str, declared: Trust, now: &Now, certificates: &[Certificate]) -> Trust {
    // A function without code has no hash, and `None == None` must not count as "unchanged".
    let Some(code) = now.functions.get(name) else { return Trust::Unverified };
    let still_valid = |c: &&Certificate| {
        c.functions.get(name) == Some(code)
            && c.runtime_hash == now.runtime_hash
            && now.evidence.get(&c.evidence) == Some(&c.evidence_hash)
    };
    let kinds: BTreeSet<Kind> = certificates.iter().filter(still_valid).map(|c| c.kind).collect();
    let strongest_first = Trust::DECLARED.into_iter().rev();
    strongest_first.filter(|level| *level <= declared).find(|level| supports(&kinds, *level)).unwrap_or(Trust::Unverified)
}

impl Certificate {
    pub fn parse(text: &str) -> Result<Certificate, String> {
        let doc = toml_min::parse(text).map_err(|e| e.to_string())?;
        if let Some((name, _)) = doc.tables.iter().find(|(name, _)| name != "certificate") {
            return Err(match name.as_str() {
                "" => "a key stands before the first table".into(),
                _ => format!("unknown table `[{name}]`"),
            });
        }
        if let Some((name, _)) = doc.array_tables.iter().find(|(name, _)| name != "function") {
            return Err(format!("unknown table `[[{name}]]`"));
        }
        let hash = |fields: &mut Fields, key: &str| {
            let hash = fields.string(key)?;
            match is_hash(&hash) {
                true => Ok(hash),
                false => Err(format!("`{key}` is not `sha256:` and 64 hex digits")),
            }
        };
        let table = doc.table("certificate").ok_or("`[certificate]` is missing")?;
        let mut fields = Fields::new("[certificate]", table);
        let kind = fields.string("kind")?;
        let kind = Kind::ALL.into_iter().find(|k| k.name() == kind).ok_or_else(|| {
            format!("unknown kind `{kind}`; there are {}", Kind::ALL.map(Kind::name).join(", "))
        })?;
        let mut certificate = Certificate {
            kind,
            functions: BTreeMap::new(),
            runtime_hash: hash(&mut fields, "runtime_hash")?,
            tool: fields.string("tool")?,
            evidence: fields.string("evidence")?,
            evidence_hash: hash(&mut fields, "evidence_hash")?,
            result_hash: hash(&mut fields, "result_hash")?,
            theorems: match fields.optional("theorems") {
                Some(value) => fields.strings_of("theorems", value)?,
                None => Vec::new(),
            },
        };
        fields.end()?;
        if matches!(kind, Kind::Lean | Kind::Bound) == certificate.theorems.is_empty() {
            return Err("certificates of the kinds `lean` and `bound` have `theorems`, and no other has".into());
        }
        // They become part of a Lean program.
        let is_theorem = |t: &String| {
            t.split('.').all(|part| {
                part.starts_with(|c: char| c.is_ascii_alphabetic() || c == '_')
                    && part.chars().all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '\'')
            })
        };
        if let Some(name) = certificate.theorems.iter().find(|t| !is_theorem(t)) {
            return Err(format!("`{name}` is not a name of a theorem"));
        }
        if !is_inside(&certificate.evidence) {
            return Err(format!("`{}` is not a path below the package's folder", certificate.evidence));
        }
        for table in doc.array_tables("function") {
            let mut fields = Fields::new("[[function]]", table);
            let name = fields.string("name")?;
            let code = hash(&mut fields, "code_hash")?;
            fields.end()?;
            if certificate.functions.insert(name.clone(), code).is_some() {
                return Err(format!("`{name}` is listed twice"));
            }
        }
        match certificate.functions.is_empty() {
            true => Err("no `[[function]]`".into()),
            false => Ok(certificate),
        }
    }

    pub fn text(&self) -> String {
        let mut out = format!(
            "# The hashes are written by `cjcl pkg verify --write`.\n\n[certificate]\nkind = \"{}\"\ntool = \"{}\"\nevidence = \"{}\"\n\
             evidence_hash = \"{}\"\nresult_hash = \"{}\"\nruntime_hash = \"{}\"\n",
            self.kind.name(),
            self.tool,
            self.evidence,
            self.evidence_hash,
            self.result_hash,
            self.runtime_hash
        );
        if !self.theorems.is_empty() {
            out += &format!("theorems = [\"{}\"]\n", self.theorems.join("\", \""));
        }
        for (name, hash) in &self.functions {
            out += &format!("\n[[function]]\nname = \"{name}\"\ncode_hash = \"{hash}\"\n");
        }
        out
    }
}

/// `certs/a.toml`, not `../a`, `/a` or `C:\a`.
pub(super) fn is_inside(path: &str) -> bool {
    !path.contains(['\\', ':']) && path.split('/').all(|part| !part.is_empty() && part != "." && part != "..")
}

/// Every certificate that the manifest names, by its path.
pub fn read_all(folder: &Path, package: &Package) -> Result<BTreeMap<String, Certificate>, String> {
    let mut all = BTreeMap::new();
    for export in &package.manifest.exports {
        for path in &export.certificates {
            if !is_inside(path) {
                return Err(format!("export `{}`: `{path}` is not a path below the package's folder", export.name));
            }
            if !all.contains_key(path) {
                let text = std::fs::read_to_string(folder.join(path)).map_err(|e| format!("cannot read {path}: {e}"))?;
                all.insert(path.clone(), Certificate::parse(&text).map_err(|e| format!("{path}: {e}"))?);
            }
        }
    }
    Ok(all)
}

/// The hashes now, with those of every file that a certificate names as evidence.
pub fn now(folder: &Path, package: &Package, certificates: &BTreeMap<String, Certificate>) -> Result<Now, String> {
    let mut evidence = BTreeMap::new();
    for certificate in certificates.values() {
        if let Ok(text) = std::fs::read_to_string(folder.join(&certificate.evidence)) {
            evidence.insert(certificate.evidence.clone(), hashes::text_hash(&text));
        }
    }
    let runtime_hash = hashes::runtime_hash().ok_or("this cjcl does not know its runtime hash")?.to_string();
    Ok(Now { functions: package.hashes.clone(), runtime_hash, evidence })
}

/// What every function's level is worth with these certificates: (name, declared, worth).
pub fn worth(package: &Package, now: &Now, certificates: &BTreeMap<String, Certificate>) -> Vec<(String, Trust, Trust)> {
    let one = |export: &super::manifest::Export| {
        // Scholium checks operations of `cjc-ad`, which are Rust. Every export is written in CJC-Lang
        // so far, so its result is about other code.
        let counts = |path: &&String| certificates.get(*path).is_some_and(|c| c.kind != Kind::Scholium);
        let own: Vec<Certificate> = export.certificates.iter().filter(counts).map(|p| certificates[p].clone()).collect();
        (export.name.clone(), export.trust, effective_trust(&export.name, export.trust, now, &own))
    };
    package.manifest.exports.iter().map(one).collect()
}
