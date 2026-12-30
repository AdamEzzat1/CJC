//! Which code is a function? Its own text and everything that it can reach.
//!
//! `code_hash` of an export covers the tokens of the function, of every function that it can reach
//! through names, and of the types, constants and methods whose names appear there. Comments and
//! spaces change nothing. It can cover too much, but never too little:
//!
//! - functions: the module resolver says which one a name means, also behind an import alias;
//! - types, constants, methods: every one with that name, in any module;
//! - a file with code that runs when it is imported: the whole file, for every function.
//!
//! `runtime_hash` covers the Rust code below, see `build.rs`.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use cjc_ast::visit::{self, AstVisitor};
use cjc_ast::{Decl, DeclKind, Expr, ExprKind, FnDecl};
use cjc_lexer::{Token, TokenKind};
use cjc_snap::hash::{hex_string, sha256, Sha256};

use super::exports::Found;

/// The Rust code that runs a program; `None` in a release that was built without the value.
pub fn runtime_hash() -> Option<&'static str> {
    Some(env!("CJC_RUNTIME_HASH")).filter(|h| !h.is_empty())
}

/// The crates that `runtime_hash` covers; empty in a release.
pub fn runtime_crates() -> Vec<&'static str> {
    env!("CJC_RUNTIME_CRATES").split_whitespace().collect()
}

/// One declaration.
struct Item {
    /// What it is and says, with the functions that its names mean.
    digest: [u8; 32],
    /// Names as the module resolver left them: `m::f` for a function of a module.
    resolved: BTreeSet<String>,
    /// Every word in the text, also inside f-strings.
    words: BTreeSet<String>,
}

#[derive(Default)]
struct Items {
    all: Vec<Item>,
    /// Full name (`m::f`) → items. Two with one name are a mistake; both count.
    functions: BTreeMap<String, Vec<usize>>,
    /// Bare name → types, constants and methods.
    others: BTreeMap<String, Vec<usize>>,
    /// Runs when a file is imported.
    always: Vec<usize>,
}

/// The name of a package's folder, and the folder in which `import` finds it.
pub(super) fn package_folder(folder: &Path) -> Result<(String, PathBuf), String> {
    let real = folder.canonicalize().map_err(|e| format!("cannot read {}: {e}", folder.display()))?;
    match (real.file_name(), real.parent()) {
        (Some(name), Some(root)) => Ok((name.to_string_lossy().into_owned(), root.to_path_buf())),
        _ => Err(format!("{} has no folder above it", folder.display())),
    }
}

/// The folder or file below `root` that a module belongs to.
pub(super) fn package_of(file: &Path, root: &Path) -> Option<String> {
    let first = file.strip_prefix(root).ok()?.components().next()?.as_os_str().to_string_lossy().into_owned();
    Some(first.trim_end_matches(".cjcl").to_string())
}

fn in_package(file: &Path, root: &Path, package: &str) -> bool {
    package_of(file, root).as_deref() == Some(package)
}

/// `sha256:` and the hash of a text with `\n` line ends.
pub fn text_hash(text: &str) -> String {
    format!("sha256:{}", hex_string(&sha256(text.replace("\r\n", "\n").as_bytes())))
}

/// `code_hash` of every function in `found`, by its name in the manifest.
pub fn code_hashes(folder: &Path, found: &Found) -> Result<BTreeMap<String, String>, String> {
    Ok(code(folder, found)?.into_iter().map(|(name, code)| (name, code.hash)).collect())
}

pub struct Code {
    pub hash: String,
    /// The other functions in `found` that it can reach.
    pub uses: BTreeSet<String>,
    /// Functions of other packages that it can reach, with the name of the package.
    pub others: BTreeSet<String>,
}

pub fn code(folder: &Path, found: &Found) -> Result<BTreeMap<String, Code>, String> {
    Ok(code_and_imports(folder, found)?.0)
}

/// Also the packages, or files next to the package, that its own files import, and whether one of
/// these imports is `pub`.
pub fn code_and_imports(folder: &Path, found: &Found) -> Result<(BTreeMap<String, Code>, BTreeMap<String, bool>), String> {
    let (package, root) = package_folder(folder)?;

    // A program that imports every file.
    let path = |module: &str| match module {
        "" => package.clone(),
        _ => format!("{package}.{module}"),
    };
    let program: String = found.modules.keys().map(|m| format!("import {}\n", path(m))).collect();
    let cannot = |e: cjc_module::ModuleError| format!("the files of `{package}` do not load: {e}");
    let graph = cjc_module::module_graph_of(&root, &program).map_err(cannot)?;
    let resolved = cjc_module::resolve::resolve_modules(&graph).map_err(cannot)?;

    let imports = graph.modules.iter().filter(|(id, m)| **id == graph.entry || in_package(&m.file_path, &root, &package));
    let mut direct = BTreeMap::new();
    for import in imports.flat_map(|(_, m)| &m.imports) {
        let module = import.resolved_module.as_ref().and_then(|id| graph.modules.get(id));
        if let Some(name) = module.and_then(|m| package_of(&m.file_path, &root)).filter(|name| *name != package) {
            *direct.entry(name).or_insert(false) |= import.is_pub;
        }
    }

    let mut items = Items::default();
    for (id, program) in &resolved.modules {
        let module = &graph.modules[id];
        if !module.is_entry {
            let source = std::fs::read_to_string(&module.file_path)
                .map_err(|e| format!("cannot read {}: {e}", module.file_path.display()))?;
            items.add_file(&id.0, &source, &program.declarations)?;
        }
    }
    let full = |name: &str| format!("{package}.{name}").replace('.', "::");
    let mut all = BTreeMap::new();
    for name in found.functions.keys() {
        let start = items.functions.get(&full(name)).ok_or_else(|| format!("`{name}` cannot be imported"))?;
        let reached = items.reached(start);
        let is_used = |other: &&String| {
            *other != name && items.functions.get(&full(other)).is_some_and(|at| at.iter().any(|a| reached.contains(a)))
        };
        let uses = found.functions.keys().filter(is_used).cloned().collect();
        let own = format!("{package}::");
        let others = items.functions.iter().filter(|(f, at)| !f.starts_with(&own) && at.iter().any(|a| reached.contains(a)));
        let others = others.map(|(f, _)| f.replace("::", ".")).collect();
        all.insert(name.clone(), Code { hash: items.hash(&full(name), &reached), uses, others });
    }
    Ok((all, direct))
}

impl Items {
    fn add_file(&mut self, module: &str, source: &str, declarations: &[Decl]) -> Result<(), String> {
        let (tokens, _) = cjc_lexer::Lexer::new(source).tokenize();
        let mut tokens: Vec<&Token> = tokens.iter().filter(|t| t.kind != TokenKind::Eof).collect();
        if declarations.iter().any(|d| matches!(d.kind, DeclKind::Stmt(_)) || starts_code(d, &tokens)) {
            // The end of a top-level `if` or `while` is not known exactly, so the file stays whole.
            let item = item(&format!("file {module}"), &tokens, declarations);
            let at = self.push(item);
            self.always.push(at);
            for decl in declarations {
                self.name(module, decl, at);
            }
            return Ok(());
        }
        for decl in declarations {
            // `pub` and decorators stand before the start that the parser records.
            let end = tokens.iter().position(|t| t.span.start >= decl.span.end).unwrap_or(tokens.len());
            let own: Vec<&Token> = tokens.drain(..end).collect();
            if matches!(decl.kind, DeclKind::Import(_)) {
                continue;
            }
            let at = self.push(item(&format!("{} {module}", kind(decl)), &own, std::slice::from_ref(decl)));
            self.name(module, decl, at);
        }
        match tokens.iter().find(|t| t.kind != TokenKind::Semicolon) {
            Some(token) => Err(format!("module `{module}`: `{}` belongs to no declaration", token.text)),
            None => Ok(()),
        }
    }

    fn push(&mut self, item: Item) -> usize {
        self.all.push(item);
        self.all.len() - 1
    }

    /// Under which names can `decl` be reached?
    fn name(&mut self, module: &str, decl: &Decl, at: usize) {
        let mut other = |name: &str| self.others.entry(name.to_string()).or_default().push(at);
        match &decl.kind {
            DeclKind::Fn(f) => {
                debug_assert!(f.name.name.starts_with(module));
                self.functions.entry(f.name.name.clone()).or_default().push(at);
            }
            DeclKind::Struct(d) => other(&d.name.name),
            DeclKind::Class(d) => other(&d.name.name),
            DeclKind::Record(d) => other(&d.name.name),
            DeclKind::Trait(d) => other(&d.name.name),
            DeclKind::Let(d) => other(&d.name.name),
            DeclKind::Const(d) => other(&d.name.name),
            DeclKind::Enum(d) => {
                other(&d.name.name);
                d.variants.iter().for_each(|v| other(&v.name.name));
            }
            DeclKind::Impl(d) => d.methods.iter().for_each(|m| other(&m.name.name)),
            DeclKind::Import(_) | DeclKind::Stmt(_) => {}
        }
    }

    fn reached(&self, start: &[usize]) -> BTreeSet<usize> {
        let mut open: Vec<usize> = start.iter().chain(&self.always).copied().collect();
        let mut reached = BTreeSet::new();
        while let Some(at) = open.pop() {
            if reached.insert(at) {
                let item = &self.all[at];
                open.extend(item.resolved.iter().filter_map(|n| self.functions.get(n)).flatten());
                open.extend(item.resolved.union(&item.words).filter_map(|n| self.others.get(n)).flatten());
            }
        }
        reached
    }

    fn hash(&self, name: &str, reached: &BTreeSet<usize>) -> String {
        // Sorted, so that the order in the files does not matter.
        let digests: BTreeSet<[u8; 32]> = reached.iter().map(|at| self.all[*at].digest).collect();
        let mut hasher = Sha256::new();
        put(&mut hasher, "cjc code hash 1");
        put(&mut hasher, name);
        digests.iter().for_each(|d| hasher.update(d));
        format!("sha256:{}", hex_string(&hasher.finalize()))
    }
}

/// With its length, so that ("ab", "c") and ("a", "bc") differ.
fn put(hasher: &mut Sha256, text: &str) {
    hasher.update(&(text.len() as u64).to_le_bytes());
    hasher.update(text.as_bytes());
}

fn kind(decl: &Decl) -> &'static str {
    match decl.kind {
        DeclKind::Fn(_) => "fn",
        DeclKind::Impl(_) => "impl",
        _ => "other",
    }
}

/// Does this top-level `let` or `const` do more than hold a value? A call can have effects.
fn starts_code(decl: &Decl, tokens: &[&Token]) -> bool {
    matches!(decl.kind, DeclKind::Let(_) | DeclKind::Const(_))
        && tokens
            .iter()
            .filter(|t| t.span.start >= decl.span.start && t.span.start < decl.span.end)
            .skip_while(|t| t.kind != TokenKind::Eq)
            .any(|t| matches!(t.kind, TokenKind::LParen | TokenKind::LBrace | TokenKind::PipeGt | TokenKind::FStringLit))
}

fn item(what: &str, tokens: &[&Token], declarations: &[Decl]) -> Item {
    let names = names_in(declarations);

    let mut hasher = Sha256::new();
    put(&mut hasher, what);
    hasher.update(&(tokens.len() as u64).to_le_bytes());
    let mut words = BTreeSet::new();
    for token in tokens {
        put(&mut hasher, &format!("{:?}", token.kind));
        put(&mut hasher, &token.text);
        if matches!(token.kind, TokenKind::Ident | TokenKind::FStringLit) {
            let parts = token.text.split(|c: char| !c.is_alphanumeric() && c != '_');
            words.extend(parts.filter(|w| !w.is_empty()).map(str::to_string));
        }
    }
    // The same text can mean another function after a change of an import.
    names.iter().for_each(|n| put(&mut hasher, n));
    Item { digest: hasher.finalize(), resolved: names.into_iter().collect(), words }
}

/// Every name that is used as a value, in order.
pub(super) fn names_in(declarations: &[Decl]) -> Vec<String> {
    let mut names = Names::default();
    declarations.iter().for_each(|d| names.visit_decl(d));
    names.0
}

#[derive(Default)]
struct Names(Vec<String>);

impl AstVisitor for Names {
    fn visit_expr(&mut self, expr: &Expr) {
        if let ExprKind::Ident(id) = &expr.kind {
            self.0.push(id.name.clone());
        }
        visit::walk_expr(self, expr);
    }

    fn visit_fn_decl(&mut self, f: &FnDecl) {
        self.0.extend(f.decorators.iter().map(|d| d.name.name.clone()));
        visit::walk_fn_decl(self, f);
    }
}
