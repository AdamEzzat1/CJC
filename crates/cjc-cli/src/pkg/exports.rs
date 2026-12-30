//! What a package really exports, from its files, and how that compares with its manifest.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use cjc_ast::{DeclKind, Visibility};

use super::hashes;
use super::manifest::{self, Manifest};

/// The names that other programs can use.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Found {
    /// Every file, named as in an import after the package's name; `mod.cjcl` of the package is "".
    pub modules: BTreeMap<String, PathBuf>,
    /// Every `pub fn`, named as in the manifest, and its file.
    pub functions: BTreeMap<String, PathBuf>,
    /// Types, constants and methods. A trust level is about functions, so these have none.
    pub others: BTreeSet<String>,
}

/// Every file of the package can be imported, whether `mod.cjcl` mentions it or not.
pub fn find(folder: &Path) -> Result<Found, String> {
    let mut found = Found::default();
    find_in(folder, "", &mut found)?;
    Ok(found)
}

fn find_in(folder: &Path, prefix: &str, found: &mut Found) -> Result<(), String> {
    let cannot = |e: std::io::Error| format!("cannot read {}: {e}", folder.display());
    let mut paths = std::fs::read_dir(folder)
        .map_err(cannot)?
        .map(|entry| entry.map(|e| e.path()))
        .collect::<Result<Vec<_>, _>>()
        .map_err(cannot)?;
    paths.sort();
    for path in paths {
        let Some(stem) = path.file_stem().and_then(|s| s.to_str()) else { continue };
        // `certs` holds the evidence, which is no part of the library.
        if path.is_dir() && prefix.is_empty() && stem == "certs" {
            continue;
        }
        if path.is_dir() {
            find_in(&path, &format!("{prefix}{stem}."), found)?;
        } else if path.extension().is_some_and(|e| e == "cjcl") {
            let prefix = if stem == "mod" { prefix.to_string() } else { format!("{prefix}{stem}.") };
            found.modules.insert(prefix.trim_end_matches('.').to_string(), path.clone());
            read_file(&path, &prefix, found)?;
        }
    }
    Ok(())
}

fn read_file(path: &Path, prefix: &str, found: &mut Found) -> Result<(), String> {
    let source = std::fs::read_to_string(path).map_err(|e| format!("cannot read {}: {e}", path.display()))?;
    let (program, diags) = cjc_parser::parse_source(&source);
    if diags.has_errors() {
        let first = diags.diagnostics.first().map_or("", |d| d.message.as_str());
        return Err(format!("{} does not parse: {first}", path.display()));
    }
    for decl in &program.declarations {
        let other = match &decl.kind {
            DeclKind::Fn(f) if f.vis == Visibility::Public => {
                let name = format!("{prefix}{}", f.name.name);
                if let Some(first) = found.functions.insert(name.clone(), path.to_path_buf()) {
                    return Err(format!("`{name}` is defined twice: {} and {}", first.display(), path.display()));
                }
                continue;
            }
            DeclKind::Fn(_) | DeclKind::Import(_) | DeclKind::Stmt(_) => continue,
            DeclKind::Struct(d) => &d.name.name,
            DeclKind::Class(d) => &d.name.name,
            DeclKind::Record(d) => &d.name.name,
            DeclKind::Enum(d) => &d.name.name,
            DeclKind::Trait(d) => &d.name.name,
            DeclKind::Let(d) => &d.name.name,
            DeclKind::Const(d) => &d.name.name,
            DeclKind::Impl(d) => {
                for method in &d.methods {
                    found.others.insert(format!("{prefix}(method) {}", method.name.name));
                }
                continue;
            }
        };
        found.others.insert(format!("{prefix}{other}"));
    }
    Ok(())
}

/// A package whose manifest was read.
#[derive(Debug, Clone)]
pub struct Package {
    pub manifest: Manifest,
    pub found: Found,
    /// Where the lists of functions disagree.
    pub problems: Vec<String>,
    /// `code_hash` of every function, from the files.
    pub hashes: BTreeMap<String, String>,
    /// Function → functions of other packages that it can reach: `bastion.rolling.rolling_var`.
    pub others: BTreeMap<String, BTreeSet<String>>,
}

impl Package {
    /// Functions whose `code_hash` in the manifest is not that of the files.
    pub fn changed(&self) -> Vec<&str> {
        let differs = |e: &&manifest::Export| e.code_hash.is_some() && e.code_hash.as_ref() != self.hashes.get(&e.name);
        self.manifest.exports.iter().filter(differs).map(|e| e.name.as_str()).collect()
    }

    /// Functions without a `code_hash` in the manifest.
    pub fn without_hash(&self) -> usize {
        self.manifest.exports.iter().filter(|e| e.code_hash.is_none()).count()
    }
}

/// Read the package in `folder` and compare its manifest with its files.
pub fn open(folder: &Path) -> Result<Package, String> {
    let file = folder.join(manifest::FILE);
    let text = std::fs::read_to_string(&file).map_err(|e| format!("cannot read {}: {e}", file.display()))?;
    let manifest = Manifest::parse(&text).map_err(|e| format!("{}: {e}", file.display()))?;
    let found = find(folder)?;

    let mut problems = Vec::new();
    // `import bastion` looks for a folder of that name.
    let real = folder.canonicalize().map_err(|e| format!("cannot read {}: {e}", folder.display()))?;
    let folder_name = real.file_name().unwrap_or_default().to_string_lossy();
    if folder_name != manifest.name {
        problems.push(format!("the package is called `{}`, its folder `{folder_name}`", manifest.name));
    }
    let listed: BTreeSet<&str> = manifest.exports.iter().map(|e| e.name.as_str()).collect();
    for (name, path) in &found.functions {
        if !listed.contains(name.as_str()) {
            problems.push(format!("`{name}` is `pub` in {} but not in the manifest", path.display()));
        }
    }
    for name in listed {
        if !found.functions.contains_key(name) {
            problems.push(format!("the manifest lists `{name}`, but there is no such `pub fn`"));
        }
    }
    let (code, imports) = hashes::code_and_imports(folder, &found)?;
    for (name, is_pub) in imports {
        if !manifest.dependencies.iter().any(|d| d.name == name) {
            problems.push(format!("a file imports `{name}`, which is no `[[dependency]]` in the manifest"));
        }
        // Its functions would reach the user without a line in this manifest.
        if is_pub {
            problems.push(format!("`pub import` of `{name}`: a package can export only its own functions"));
        }
    }
    let level: BTreeMap<&str, manifest::Trust> = manifest.exports.iter().map(|e| (e.name.as_str(), e.trust)).collect();
    for export in &manifest.exports {
        let uses = code.get(&export.name).into_iter().flat_map(|c| &c.uses);
        for weaker in uses.filter(|u| level.get(u.as_str()).is_some_and(|l| *l < export.trust)) {
            if !export.assumes(weaker) {
                problems.push(format!(
                    "`{}` claims {}, but uses `{weaker}`, which claims {}; `assumptions` must name it",
                    export.name, export.trust, level[weaker.as_str()]
                ));
            }
        }
    }
    let hashes = code.iter().map(|(name, code)| (name.clone(), code.hash.clone())).collect();
    let others = code.into_iter().map(|(name, code)| (name, code.others)).collect();
    Ok(Package { manifest, found, problems, hashes, others })
}
