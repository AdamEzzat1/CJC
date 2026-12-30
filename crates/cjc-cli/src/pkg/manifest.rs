//! The manifest of a package, `cjc.toml`.
//!
//! The reader is strict: a key or table that it does not know is an error. A misspelled
//! `assumptions` that is ignored would make a label claim too much.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

use crate::toml_min::{self, TomlTable, TomlValue};

/// The name of the file, in the folder of the package.
pub const FILE: &str = "cjc.toml";

/// How much is known about a function; a later one is stronger.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Trust {
    /// There is no valid evidence. This is a result; a manifest cannot declare it.
    Unverified,
    Tested,
    Checked,
    Bounded,
    ProvenModel,
    ProvenCode,
}

impl Trust {
    /// What a manifest can declare.
    pub const DECLARED: [Trust; 5] =
        [Trust::Tested, Trust::Checked, Trust::Bounded, Trust::ProvenModel, Trust::ProvenCode];

    pub fn name(self) -> &'static str {
        match self {
            Trust::Unverified => "Unverified",
            Trust::Tested => "Tested",
            Trust::Checked => "Checked",
            Trust::Bounded => "Bounded",
            Trust::ProvenModel => "Proven-Model",
            Trust::ProvenCode => "Proven-Code",
        }
    }
}

impl fmt::Display for Trust {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.pad(self.name())
    }
}

/// One exported function.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Export {
    /// Module and function without the package: `rolling.rolling_var`. A function of `mod.cjcl`
    /// has no module.
    pub name: String,
    pub trust: Trust,
    /// What the level covers, in plain words.
    pub scope: String,
    /// What the level depends on.
    pub assumptions: Vec<String>,
    /// `sha256:` and 64 hex digits, written by `cjcl pkg hash --write`.
    pub code_hash: Option<String>,
    /// Files below the package's folder.
    pub certificates: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Manifest {
    pub name: String,
    pub version: String,
    /// In the order of the file.
    pub exports: Vec<Export>,
    pub dependencies: Vec<Dependency>,
    /// What every function of a dependency that this package uses must be worth.
    pub min_trust: Trust,
    pub overrides: Vec<Override>,
}

/// Another package in the folder next to this one.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Dependency {
    pub name: String,
    pub path: String,
}

/// A weaker rule for one dependency.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Override {
    pub dependency: String,
    pub min_trust: Trust,
    pub reason: String,
}

impl Manifest {
    /// What a function of `dependency` must be worth.
    pub fn needed(&self, dependency: &str) -> Trust {
        self.overrides.iter().find(|o| o.dependency == dependency).map_or(self.min_trust, |o| o.min_trust)
    }
}

/// The keys of one table, taken one by one; what is left at the end is unknown.
pub(super) struct Fields<'a> {
    what: String,
    left: Vec<&'a (String, TomlValue)>,
}

impl<'a> Fields<'a> {
    fn trust(&mut self, key: &str) -> Result<Trust, String> {
        let level = self.string(key)?;
        Trust::DECLARED.into_iter().find(|t| t.name() == level).ok_or_else(|| {
            let known = Trust::DECLARED.map(Trust::name).join(", ");
            format!("{}: unknown trust level `{level}`; there are {known}", self.what)
        })
    }

    pub(super) fn new(what: impl Into<String>, table: &'a TomlTable) -> Self {
        Fields { what: what.into(), left: table.iter().collect() }
    }

    pub(super) fn optional(&mut self, key: &str) -> Option<&'a TomlValue> {
        let at = self.left.iter().position(|(k, _)| k == key)?;
        Some(&self.left.remove(at).1)
    }

    fn string_of(&self, key: &str, value: &TomlValue) -> Result<String, String> {
        match value.as_str() {
            Some(s) if !s.trim().is_empty() => Ok(s.to_string()),
            Some(_) => Err(format!("{}: `{key}` is empty", self.what)),
            None => Err(format!("{}: `{key}` must be a string, not {}", self.what, value.type_name())),
        }
    }

    pub(super) fn string(&mut self, key: &str) -> Result<String, String> {
        let value = self.optional(key).ok_or_else(|| format!("{}: `{key}` is missing", self.what))?;
        self.string_of(key, value)
    }

    pub(super) fn strings_of(&self, key: &str, value: &TomlValue) -> Result<Vec<String>, String> {
        let items = value
            .as_array()
            .ok_or_else(|| format!("{}: `{key}` must be an array, not {}", self.what, value.type_name()))?;
        items.iter().map(|v| self.string_of(key, v)).collect()
    }

    pub(super) fn end(self) -> Result<(), String> {
        match self.left.first() {
            Some((key, _)) => Err(format!("{}: unknown key `{key}`", self.what)),
            None => Ok(()),
        }
    }
}

/// Can `name` be written in an `import`?
pub(crate) fn is_name(name: &str) -> bool {
    let mut chars = name.chars();
    chars.next().is_some_and(|c| c.is_ascii_lowercase())
        && chars.all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '_')
}

fn is_version(version: &str) -> bool {
    let parts: Vec<&str> = version.split('.').collect();
    let number = |p: &&str| {
        !p.is_empty() && p.bytes().all(|b| b.is_ascii_digit()) && (p.len() == 1 || !p.starts_with('0'))
    };
    parts.len() == 3 && parts.iter().all(number)
}

pub(super) fn is_hash(hash: &str) -> bool {
    hash.strip_prefix("sha256:")
        .is_some_and(|h| h.len() == 64 && h.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')))
}

impl Manifest {
    pub fn parse(text: &str) -> Result<Manifest, String> {
        let doc = toml_min::parse(text).map_err(|e| e.to_string())?;
        for (name, _) in &doc.tables {
            match name.as_str() {
                "package" | "policy" => {}
                "" => return Err("a key stands before the first table".into()),
                other => return Err(format!("unknown table `[{other}]`")),
            }
        }
        let known = ["export", "dependency", "override"];
        if let Some((name, _)) = doc.array_tables.iter().find(|(name, _)| !known.contains(&name.as_str())) {
            return Err(format!("unknown table `[[{name}]]`"));
        }

        let mut package = Fields::new("[package]", doc.table("package").ok_or("`[package]` is missing")?);
        let name = package.string("name")?;
        if !is_name(&name) {
            return Err(format!(
                "[package]: `{name}` cannot be imported; use small letters, digits and `_`, a letter first"
            ));
        }
        let version = package.string("version")?;
        if !is_version(&version) {
            return Err(format!("[package]: version `{version}` is not like 1.2.3"));
        }
        package.end()?;

        let mut exports = Vec::new();
        let mut seen = BTreeSet::new();
        for table in doc.array_tables("export") {
            let export = Export::read(table)?;
            if !seen.insert(export.name.clone()) {
                return Err(format!("export `{}` is listed twice", export.name));
            }
            exports.push(export);
        }

        let mut dependencies: Vec<Dependency> = Vec::new();
        for table in doc.array_tables("dependency") {
            let mut fields = Fields::new("[[dependency]]", table);
            let dependency = Dependency { name: fields.string("name")?, path: fields.string("path")? };
            fields.end()?;
            if !is_name(&dependency.name) || dependency.name == name {
                return Err(format!("[[dependency]]: `{}` cannot be the name of a dependency", dependency.name));
            }
            if dependencies.iter().any(|d| d.name == dependency.name) {
                return Err(format!("dependency `{}` is listed twice", dependency.name));
            }
            dependencies.push(dependency);
        }

        // An unverified function passes no policy, also without this table.
        let mut min_trust = Trust::Tested;
        if let Some(table) = doc.table("policy") {
            let mut fields = Fields::new("[policy]", table);
            min_trust = fields.trust("min_trust")?;
            fields.end()?;
        }
        let mut overrides: Vec<Override> = Vec::new();
        for table in doc.array_tables("override") {
            let mut fields = Fields::new("[[override]]", table);
            let dependency = fields.string("dependency")?;
            let rule = Override { dependency, min_trust: fields.trust("min_trust")?, reason: fields.string("reason")? };
            fields.end()?;
            if rule.min_trust >= min_trust {
                return Err(format!(
                    "override for `{}`: {} is not weaker than the policy, {min_trust}",
                    rule.dependency, rule.min_trust
                ));
            }
            if overrides.iter().any(|o| o.dependency == rule.dependency) {
                return Err(format!("there are two overrides for `{}`", rule.dependency));
            }
            overrides.push(rule);
        }
        Ok(Manifest { name, version, exports, dependencies, min_trust, overrides })
    }
}

/// The text of a manifest with new code hashes. Comments and everything else stay as they are.
pub fn with_hashes(text: &str, hashes: &BTreeMap<String, String>) -> Result<String, String> {
    let mut wanted = Manifest::parse(text)?;
    for export in &mut wanted.exports {
        export.code_hash = hashes.get(&export.name).cloned();
    }
    let key = |line: &str| line.split_once('=').map(|(k, _)| k.trim().to_string());
    let mut hashes = wanted.exports.iter().map(|e| e.code_hash.as_deref());
    let mut hash = None;
    let mut out = String::new();
    for line in text.split_inclusive('\n') {
        if line.trim_start().starts_with("[[export]]") {
            hash = hashes.next().flatten();
        }
        if key(line).as_deref() == Some("code_hash") {
            continue;
        }
        out += line;
        if key(line).as_deref() == Some("determinism") {
            if let Some(hash) = hash {
                let end = if line.ends_with("\r\n") { "\r\n" } else { "\n" };
                out += &format!("code_hash = \"{hash}\"{end}");
            }
        }
    }
    // The lines were edited without understanding TOML, so look at the result.
    match Manifest::parse(&out) {
        Ok(new) if new == wanted => Ok(out),
        _ => Err("the manifest is written in a way that `--write` cannot change; add the hashes by hand".into()),
    }
}

impl Export {
    /// Does an assumption name this function? As a whole word, so `a.f` is not found in `a.f2`.
    pub fn assumes(&self, function: &str) -> bool {
        let is_name = |c: char| c.is_alphanumeric() || c == '_' || c == '.';
        self.assumptions.iter().any(|a| a.split(|c| !is_name(c)).any(|w| w.trim_end_matches('.') == function))
    }

    fn read(table: &TomlTable) -> Result<Export, String> {
        let name = Fields::new("[[export]]", table).string("name")?;
        let mut fields = Fields::new(format!("export `{name}`"), table);
        fields.optional("name");

        let trust = fields.trust("trust")?;
        let determinism = fields.string("determinism")?;
        if determinism != "attested" {
            return Err(format!(
                "export `{name}`: determinism is `{determinism}`; only a function with `attested` can be exported"
            ));
        }
        let scope = fields.string("scope")?;
        let assumptions =
            fields.optional("assumptions").ok_or_else(|| format!("export `{name}`: `assumptions` is missing"))?;
        let assumptions = fields.strings_of("assumptions", assumptions)?;
        let certificates = match fields.optional("certificates") {
            Some(value) => fields.strings_of("certificates", value)?,
            None => Vec::new(),
        };
        let code_hash = match fields.optional("code_hash") {
            Some(value) => {
                let hash = fields.string_of("code_hash", value)?;
                if !is_hash(&hash) {
                    return Err(format!("export `{name}`: `code_hash` is not `sha256:` and 64 hex digits"));
                }
                Some(hash)
            }
            None => None,
        };
        fields.end()?;
        Ok(Export { name, trust, scope, assumptions, code_hash, certificates })
    }
}
