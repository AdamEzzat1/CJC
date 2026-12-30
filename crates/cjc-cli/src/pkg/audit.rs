//! `cjcl pkg audit`: the dependency tree with levels, for a person (Markdown) or a program (JSON).
//!
//! The levels come from comparing hashes. Only `cjcl pkg verify` runs the evidence, and both texts
//! say so.

use std::collections::{BTreeMap, BTreeSet};

use super::certificate;
use super::tree::{Levels, Tree};

pub struct Audit<'a> {
    tree: &'a Tree,
    levels: BTreeMap<String, Levels>,
    /// Everything that makes the audit fail.
    pub problems: Vec<String>,
}

impl<'a> Audit<'a> {
    pub fn new(tree: &'a Tree) -> Result<Audit<'a>, String> {
        let mut levels = BTreeMap::new();
        for (name, node) in &tree.packages {
            let certificates = certificate::read_all(&node.folder, &node.package).map_err(|e| format!("`{name}`: {e}"))?;
            let now = certificate::now(&node.folder, &node.package, &certificates)?;
            levels.insert(name.clone(), certificate::worth(&node.package, &now, &certificates));
        }
        let root = &tree.root().package;
        let mut problems = root.problems.clone();
        let changed = root.changed().into_iter();
        problems.extend(changed.map(|f| format!("the code of `{f}` is not the one that the manifest names")));
        let lower = levels[&tree.root].iter().filter(|(_, declared, worth)| worth < declared);
        problems.extend(lower.map(|(name, declared, worth)| format!("`{name}` claims {declared}, but is worth {worth}")));
        problems.extend(tree.violations(&levels));
        Ok(Audit { tree, levels, problems })
    }

    pub fn markdown(&self) -> String {
        let root = &self.tree.root().package.manifest;
        let mut out = format!("# Audit of {} {}\n\n", root.name, root.version);
        out += "The levels follow from the hashes in the certificates. The evidence was not run; `cjcl pkg verify` does that.\n\n";
        out += &format!("Policy: every used function of a dependency is worth at least {}.\n", root.min_trust);
        for rule in &root.overrides {
            out += &format!("- Except `{}`, at least {}: {}\n", rule.dependency, rule.min_trust, line(&rule.reason));
        }

        out += "\n## Packages\n\n";
        self.branch(&self.tree.root, 0, &mut BTreeSet::new(), &mut out);

        out += "\n## Functions\n\nOf dependencies, only those that are used.\n\n";
        out += "| Function | Claimed | Worth | Needed |\n|---|---|---|---|\n";
        let mut assumptions = String::new();
        for (name, function, declared, worth, needed) in self.functions() {
            out += &format!("| `{name}.{}` | {declared} | {worth} | {needed} |\n", function.name);
            for assumption in &function.assumptions {
                assumptions += &format!("- `{name}.{}`: {}\n", function.name, line(assumption));
            }
        }
        if !assumptions.is_empty() {
            out += &format!("\n## Assumptions\n\n{assumptions}");
        }
        out += "\n## Problems\n\n";
        match self.problems.is_empty() {
            true => out += "None.\n",
            false => self.problems.iter().for_each(|p| out += &format!("- {}\n", line(p))),
        }
        out
    }

    fn branch(&self, name: &str, depth: usize, seen: &mut BTreeSet<String>, out: &mut String) {
        let manifest = &self.tree.packages[name].package.manifest;
        let count = manifest.exports.len();
        let functions = match depth {
            0 => format!("{count} functions"),
            _ => format!("{} of {count} functions used", self.tree.used(name).len()),
        };
        out.push_str(&format!("{}- `{name}` {}: {functions}", "  ".repeat(depth), manifest.version));
        // Two packages can depend on the same one.
        let first = seen.insert(name.to_string());
        out.push_str(if first || manifest.dependencies.is_empty() { "\n" } else { ", see above\n" });
        if first {
            // A package in the wrong folder has no tree.
            let known = manifest.dependencies.iter().filter(|d| self.tree.packages.contains_key(&d.name));
            known.for_each(|d| self.branch(&d.name, depth + 1, seen, out));
        }
    }

    /// Package, function, claimed, worth, needed. All of the root, then the used ones of the others.
    fn functions(&self) -> Vec<(&str, &super::manifest::Export, String, String, String)> {
        let root = self.tree.root.as_str();
        let names = std::iter::once(root).chain(self.tree.dependencies().map(|(name, _)| name.as_str()));
        let mut all = Vec::new();
        for name in names {
            let used = self.tree.used(name);
            let exports = &self.tree.packages[name].package.manifest.exports;
            for (export, (_, declared, worth)) in exports.iter().zip(&self.levels[name]) {
                let needed = match name == root {
                    true => "-".to_string(),
                    false if used.contains(export.name.as_str()) => self.tree.root().package.manifest.needed(name).to_string(),
                    false => continue,
                };
                all.push((name, export, declared.to_string(), worth.to_string(), needed));
            }
        }
        all
    }

    /// With sorted keys and in a fixed order, so two audits can be compared as text.
    pub fn json(&self) -> String {
        let root = &self.tree.root().package.manifest;
        let overrides = root.overrides.iter().map(|o| {
            format!(
                "{{\"dependency\": {}, \"min_trust\": {}, \"reason\": {}}}",
                quoted(&o.dependency), quoted(o.min_trust.name()), quoted(&o.reason)
            )
        });
        let packages = self.tree.packages.iter().map(|(name, node)| {
            let used = self.tree.used(name);
            let functions = node.package.manifest.exports.iter().zip(&self.levels[name]).map(|(e, (_, declared, worth))| {
                format!(
                    "\n        {{\"assumptions\": {}, \"claimed\": {}, \"code_hash\": {}, \"name\": {}, \"scope\": {}, \
                     \"used\": {}, \"worth\": {}}}",
                    list(e.assumptions.iter().map(|a| quoted(a))),
                    quoted(declared.name()),
                    node.package.hashes.get(&e.name).map_or("null".into(), |h| quoted(h)),
                    quoted(&e.name),
                    quoted(&e.scope),
                    *name == self.tree.root || used.contains(e.name.as_str()),
                    quoted(worth.name()),
                )
            });
            format!(
                "\n    {{\n      \"dependencies\": {},\n      \"functions\": {},\n      \"name\": {},\n      \"version\": {}\n    }}",
                list(node.package.manifest.dependencies.iter().map(|d| quoted(&d.name))),
                list(functions),
                quoted(name),
                quoted(&node.package.manifest.version)
            )
        });
        format!(
            "{{\n  \"evidence_was_run\": false,\n  \"package\": {},\n  \"packages\": {},\n  \"policy\": {{\"min_trust\": {}, \
             \"overrides\": {}}},\n  \"problems\": {}\n}}\n",
            quoted(&self.tree.root),
            list(packages),
            quoted(root.min_trust.name()),
            list(overrides),
            list(self.problems.iter().map(|p| quoted(p)))
        )
    }
}

fn list(items: impl Iterator<Item = String>) -> String {
    format!("[{}]", items.collect::<Vec<_>>().join(", "))
}

fn quoted(text: &str) -> String {
    let mut out = String::from("\"");
    for c in text.chars() {
        match c {
            '"' => out += "\\\"",
            '\\' => out += "\\\\",
            c if (c as u32) < 0x20 => out += &format!("\\u{:04x}", c as u32),
            c => out.push(c),
        }
    }
    out + "\""
}

/// Text from a manifest stays on its line, so it cannot look like a heading or another entry.
fn line(text: &str) -> String {
    text.split_whitespace().collect::<Vec<_>>().join(" ")
}
