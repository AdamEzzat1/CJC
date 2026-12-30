//! Certificates: which evidence was seen, for which exact code. One file each, `certs/*.toml`.
//!
//! A certificate is a claim. Whoever can edit the library can edit it, so `cjcl pkg verify` (step
//! A4) runs the evidence again.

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
    /// A bound on the rounding error, computed by a tool.
    Bound,
    /// Lean accepted a proof about a model of the code.
    Lean,
}

impl Kind {
    pub const ALL: [Kind; 6] = [Kind::Parity, Kind::Replay, Kind::Tests, Kind::Scholium, Kind::Bound, Kind::Lean];

    pub fn name(self) -> &'static str {
        match self {
            Kind::Parity => "parity",
            Kind::Replay => "replay",
            Kind::Tests => "tests",
            Kind::Scholium => "scholium",
            Kind::Bound => "bound",
            Kind::Lean => "lean",
        }
    }
}

/// Do these kinds of evidence, all valid, support `level`? The table of the design, section 5.
pub fn supports(kinds: &BTreeSet<Kind>, level: Trust) -> bool {
    let has = |kind| kinds.contains(&kind);
    let tested = has(Kind::Parity) && (has(Kind::Tests) || has(Kind::Replay));
    match level {
        Trust::Unverified => true,
        Trust::Tested => tested,
        Trust::Checked => tested && has(Kind::Scholium),
        Trust::Bounded => tested && has(Kind::Bound),
        // Replay alone links nothing: a test must compare the model with the code.
        Trust::ProvenModel => tested && has(Kind::Tests) && has(Kind::Lean),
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
        };
        fields.end()?;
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
            "# Written by `cjcl pkg attest --write`.\n\n[certificate]\nkind = \"{}\"\ntool = \"{}\"\nevidence = \"{}\"\n\
             evidence_hash = \"{}\"\nresult_hash = \"{}\"\nruntime_hash = \"{}\"\n",
            self.kind.name(),
            self.tool,
            self.evidence,
            self.evidence_hash,
            self.result_hash,
            self.runtime_hash
        );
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

/// What every function's level is worth: (name, declared, worth).
pub fn worth(folder: &Path, package: &Package) -> Result<Vec<(String, Trust, Trust)>, String> {
    let certificates = read_all(folder, package)?;
    let now = now(folder, package, &certificates)?;
    let one = |export: &super::manifest::Export| {
        let own: Vec<Certificate> = export.certificates.iter().map(|path| certificates[path].clone()).collect();
        (export.name.clone(), export.trust, effective_trust(&export.name, export.trust, &now, &own))
    };
    Ok(package.manifest.exports.iter().map(one).collect())
}
