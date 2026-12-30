//! A package with all its dependencies, and the rules between them.
//!
//! `import NAME` finds a package only in the folder next to the importing one, so all packages of a
//! tree lie side by side, and a name means the same package everywhere in it.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use super::exports::{self, Package};
use super::hashes::package_folder;
use super::manifest::{Export, Trust};

pub struct Node {
    pub folder: PathBuf,
    pub package: Package,
}

pub struct Tree {
    /// The name of the package that was asked for.
    pub root: String,
    /// It and all that it depends on, directly or not.
    pub packages: BTreeMap<String, Node>,
}

/// Name, declared, worth.
pub type Levels = Vec<(String, Trust, Trust)>;

pub fn load(folder: &Path) -> Result<Tree, String> {
    let package = exports::open(folder)?;
    let root = package.manifest.name.clone();
    // Under another name, `import` and the other packages would not find this folder.
    let (name, side) = package_folder(folder)?;
    let mut tree = Tree { root: root.clone(), packages: BTreeMap::new() };
    if name != root {
        tree.packages.insert(root, Node { folder: folder.into(), package });
        return Ok(tree); // `problems` of the package says so
    }
    tree.add(folder, package, &side, &mut Vec::new())?;
    tree.check();
    Ok(tree)
}

impl Tree {
    pub fn root(&self) -> &Node {
        &self.packages[&self.root]
    }

    /// All but the root.
    pub fn dependencies(&self) -> impl Iterator<Item = (&String, &Node)> {
        self.packages.iter().filter(|(name, _)| **name != self.root)
    }

    fn add(&mut self, folder: &Path, package: Package, side: &Path, above: &mut Vec<String>) -> Result<(), String> {
        let name = package.manifest.name.clone();
        above.push(name.clone());
        for dependency in &package.manifest.dependencies {
            if above.contains(&dependency.name) {
                return Err(format!("packages depend on each other: {} -> {}", above.join(" -> "), dependency.name));
            }
            if self.packages.contains_key(&dependency.name) {
                continue;
            }
            let path = folder.join(&dependency.path);
            let real = path.canonicalize();
            let real = real.map_err(|e| format!("`{name}` depends on {}: cannot read it: {e}", dependency.path))?;
            if real != side.join(&dependency.name) {
                return Err(format!(
                    "`{name}` depends on {}, but `import {}` finds only ../{}",
                    dependency.path, dependency.name, dependency.name
                ));
            }
            let other = exports::open(&path)?;
            if other.manifest.name != dependency.name {
                return Err(format!("the package in {} is called `{}`", dependency.path, other.manifest.name));
            }
            self.add(&path, other, side, above)?;
        }
        above.pop();
        self.packages.insert(name, Node { folder: folder.into(), package });
        Ok(())
    }

    /// `bastion.rolling.rolling_var` → the entry in Bastion's manifest.
    fn export(&self, full: &str) -> Option<(&str, &Export)> {
        let (package, function) = full.split_once('.')?;
        let (name, node) = self.packages.get_key_value(package)?;
        Some((name, node.package.manifest.exports.iter().find(|e| e.name == function)?))
    }

    /// Adds what is wrong between the packages to the problems of the root.
    fn check(&mut self) {
        let mut found = Vec::new();
        for (name, node) in &self.packages {
            if *name != self.root {
                found.extend(node.package.problems.iter().map(|p| format!("in `{name}`: {p}")));
                let changed = node.package.changed().into_iter();
                found.extend(changed.map(|f| format!("in `{name}`: the code of `{f}` is not the one that its manifest names")));
            }
            for export in &node.package.manifest.exports {
                for full in node.package.others.get(&export.name).into_iter().flatten() {
                    let Some((_, used)) = self.export(full) else { continue };
                    if used.trust < export.trust && !export.assumes(full) {
                        found.push(format!(
                            "`{name}.{}` claims {}, but uses `{full}`, which claims {}; `assumptions` must name it",
                            export.name, export.trust, used.trust
                        ));
                    }
                }
            }
        }
        for rule in &self.root().package.manifest.overrides {
            if rule.dependency == self.root || !self.packages.contains_key(&rule.dependency) {
                found.push(format!("there is an override for `{}`, which is no dependency", rule.dependency));
            }
        }
        if let Some(node) = self.packages.get_mut(&self.root) {
            node.package.problems.extend(found);
        }
    }

    /// The exports of `dependency` that a function of the root can reach, directly or not.
    pub fn used(&self, dependency: &str) -> BTreeSet<&str> {
        let reached = self.root().package.others.values().flatten();
        let exports = reached.filter_map(|full| self.export(full)).filter(|(name, _)| *name == dependency);
        exports.map(|(_, export)| export.name.as_str()).collect()
    }

    /// Used functions that are worth less than the root's policy asks for.
    pub fn violations(&self, levels: &BTreeMap<String, Levels>) -> Vec<String> {
        let mut found = Vec::new();
        for (name, _) in self.dependencies() {
            let needed = self.root().package.manifest.needed(name);
            let used = self.used(name);
            for (function, _, worth) in levels.get(name).into_iter().flatten() {
                if used.contains(function.as_str()) && *worth < needed {
                    found.push(format!("`{name}.{function}` is worth {worth}, and the policy asks for {needed}"));
                }
            }
        }
        found
    }
}
