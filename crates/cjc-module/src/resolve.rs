//! Module-scoped name resolution (ADR-0047, ADR-0070).
//!
//! [`resolve_modules`] returns a copy of every module's AST in which each
//! function reference is replaced by the function's fully qualified name:
//!
//! - a module's own top-level functions become `module::name` (the entry
//!   module's stay bare, so `main` is still `main`);
//! - a bare name imported from another module (`import m` exposes the
//!   functions that `m` provides; `import m.f [as g]` exposes one of them)
//!   becomes that function's qualified name;
//! - `m.f` after `import a.m`, or `r.f` after `import a.m as r`, becomes the
//!   qualified name too. With the alias, only `r.f` is exposed, not `f`;
//! - every other name is left alone, so builtins, enum variants and
//!   undefined names resolve exactly as in a single-file program.
//!
//! A library inside the runtime (`import vizor`) follows the same rules. Its
//! functions keep their bare names, because the executors know them by these.
//!
//! A module provides its own `pub` functions and what it imports with
//! `pub import`. If two imports expose different functions under one name,
//! using that name is an error; importing both is not.
//!
//! Both executors run the resolved ASTs, so they agree on what every name
//! means. That removes the old per-executor strategies: `merge_programs`
//! aliasing every imported function under its bare name (which made private
//! functions callable and shadowed builtins), and the AST evaluator's shared
//! namespace (where two modules' private helpers of the same name collided).
//!
//! Resolution is lexically scoped: parameters, `let`, `for`, lambda
//! parameters and match-pattern bindings shadow function names in the
//! region where they are visible. Module-level `let`/`const` names are
//! treated as visible throughout their module.

use std::collections::{BTreeMap, BTreeSet};

use cjc_ast::visit_mut::{self as vm, AstVisitorMut};
use cjc_ast::{
    Block, Decl, DeclKind, Expr, ExprKind, FnDecl, MatchArm, Pattern, PatternKind, Program, Stmt,
    StmtKind, Visibility,
};

use crate::{ModuleGraph, ModuleId};

/// The output of [`resolve_modules`].
#[derive(Debug, Clone)]
pub struct ResolvedModules {
    /// Every module's resolved AST, in dependency (topological) order; the
    /// entry module is last.
    pub modules: Vec<(ModuleId, Program)>,
    /// Names that some module referenced, that did not resolve to a module
    /// function, and that another module declares as a private `fn`:
    /// name → declaring modules. Used by [`explain_undefined`] to say why a
    /// call failed. Such a name may still be a builtin, which is why this is
    /// a hint and not an error.
    pub private_hints: BTreeMap<String, BTreeSet<ModuleId>>,
    /// Why another name may be undefined: name → text of the note.
    pub notes: BTreeMap<String, String>,
    /// The runtime libraries that some module imports. The executors enable these.
    pub libraries: BTreeSet<String>,
}

/// Name → the qualified functions that it can mean. More than one is an error where it is used.
type Names = BTreeMap<String, BTreeSet<String>>;

fn add(names: &mut Names, name: &str, targets: &BTreeSet<String>) {
    names.entry(name.to_string()).or_default().extend(targets.iter().cloned());
}

/// Does `id` declare `name` as anything at all, or pass on a module that does?
fn declares(graph: &ModuleGraph, id: &ModuleId, name: &str) -> bool {
    let Some(module) = graph.modules.get(id) else { return false };
    let own = module.ast.iter().flat_map(|a| &a.declarations).any(|d| match &d.kind {
        DeclKind::Fn(d) => d.name.name == name,
        DeclKind::Struct(d) => d.name.name == name,
        DeclKind::Class(d) => d.name.name == name,
        DeclKind::Record(d) => d.name.name == name,
        DeclKind::Enum(d) => d.name.name == name,
        DeclKind::Trait(d) => d.name.name == name,
        DeclKind::Let(d) => d.name.name == name,
        DeclKind::Const(d) => d.name.name == name,
        DeclKind::Impl(_) | DeclKind::Import(_) | DeclKind::Stmt(_) => false,
    });
    own || module.imports.iter().filter(|i| i.is_pub).any(|i| match (&i.resolved_module, &i.symbol) {
        (Some(m), None) => declares(graph, m, name),
        (Some(m), Some(s)) => i.alias.as_ref().unwrap_or(s) == name && declares(graph, m, s),
        (None, _) => false,
    })
}

/// Resolve every module in `graph`. See the module docs for the rules.
pub fn resolve_modules(graph: &ModuleGraph) -> Result<ResolvedModules, crate::ModuleError> {
    let order = graph.topological_order()?;

    // Top-level functions per module: name → is_pub.
    let mut fns: BTreeMap<&ModuleId, BTreeMap<String, bool>> = BTreeMap::new();
    for (id, module) in &graph.modules {
        let mut m = BTreeMap::new();
        if let Some(ast) = &module.ast {
            for decl in &ast.declarations {
                if let DeclKind::Fn(f) = &decl.kind {
                    m.insert(f.name.name.clone(), f.vis != Visibility::Private);
                }
            }
        }
        fns.insert(id, m);
    }
    let mut private_owners: BTreeMap<&str, BTreeSet<ModuleId>> = BTreeMap::new();
    for (id, m) in &fns {
        for (name, is_pub) in m {
            if !is_pub {
                private_owners
                    .entry(name.as_str())
                    .or_default()
                    .insert((*id).clone());
            }
        }
    }

    // What each module provides to its importers. Dependencies come first in `order`.
    let mut provides: BTreeMap<&ModuleId, Names> = BTreeMap::new();
    let mut out = Vec::with_capacity(order.len());
    let mut notes = BTreeMap::new();
    let mut private_hints: BTreeMap<String, BTreeSet<ModuleId>> = BTreeMap::new();
    let mut libraries = BTreeSet::new();
    // The builtins that the modules so far use. The functions of the main file have no prefix, so
    // one with such a name would replace the builtin there too.
    let mut builtins_used: BTreeSet<String> = BTreeSet::new();

    for id in &order {
        let module = &graph.modules[id];
        let Some(ast) = &module.ast else { continue };
        // The entry comes last, after every module that could use a builtin.
        let own_name = |name: &str, builtins_used: &BTreeSet<String>| match module.is_entry {
            true if builtins_used.contains(name) => format!("main::{name}"),
            true => name.to_string(),
            false => format!("{}{name}", id.symbol_prefix()),
        };

        // Bare names, names behind `m.`, and what the module passes on.
        let mut names = Names::new();
        let mut qualifiers: BTreeMap<String, Names> = BTreeMap::new();
        let mut exports = Names::new();
        for import in &module.imports {
            let library: Names;
            let (target, provided) = match &import.resolved_module {
                Some(target) => match provides.get(target) {
                    Some(provided) => (target.clone(), provided),
                    None => continue,
                },
                // Only a runtime library has no file.
                None => {
                    let name = &import.path[0];
                    libraries.insert(name.clone());
                    if !module.is_entry {
                        let functions = crate::runtime_library(name).unwrap_or_default();
                        builtins_used.extend(functions.iter().map(|f| f.to_string()));
                    }
                    let functions = crate::runtime_library(name).unwrap_or_default();
                    library = functions.iter().map(|f| (f.to_string(), BTreeSet::from([f.to_string()]))).collect();
                    (ModuleId(name.clone()), &library)
                }
            };
            match &import.symbol {
                None => {
                    if import.is_pub && import.alias.is_some() {
                        return Err(crate::ModuleError::PubImportAlias {
                            module_id: id.clone(),
                            import_path: import.path.clone(),
                        });
                    }
                    let last = import.path.last().expect("an import has a path");
                    let q = import.alias.as_ref().unwrap_or(last);
                    let behind = qualifiers.entry(q.clone()).or_default();
                    for (name, targets) in provided {
                        add(behind, name, targets);
                        if import.alias.is_none() {
                            add(&mut names, name, targets);
                        }
                        if import.is_pub {
                            add(&mut exports, name, targets);
                        }
                    }
                }
                Some(sym) => {
                    // A private symbol import is reported by `check_visibility`.
                    if let Some(targets) = provided.get(sym) {
                        let local = import.alias.as_ref().unwrap_or(sym);
                        add(&mut names, local, targets);
                        if import.is_pub {
                            add(&mut exports, local, targets);
                        }
                    } else if !declares(graph, &target, sym) {
                        return Err(crate::ModuleError::SymbolNotFound {
                            symbol: sym.clone(),
                            module_id: target.clone(),
                        });
                    }
                }
            }
        }
        // The module's own functions win over imported ones, inside and outside.
        for (name, is_pub) in &fns[id] {
            let own = BTreeSet::from([own_name(name, &builtins_used)]);
            exports.remove(name);
            if *is_pub {
                exports.insert(name.clone(), own.clone());
            }
            names.insert(name.clone(), own);
        }
        provides.insert(id, exports);

        let mut program = ast.clone();
        let mut globals = BTreeSet::new();
        for decl in &program.declarations {
            match &decl.kind {
                DeclKind::Let(l) => {
                    globals.insert(l.name.name.clone());
                }
                DeclKind::Const(c) => {
                    globals.insert(c.name.name.clone());
                }
                _ => {}
            }
        }
        let mut r = Resolver {
            names: &names,
            qualifiers: &qualifiers,
            scopes: vec![globals],
            unresolved: BTreeSet::new(),
            missing: BTreeMap::new(),
            ambiguous: None,
        };
        vm::walk_program(&mut r, &mut program);
        if let Some((name, targets)) = r.ambiguous {
            return Err(crate::ModuleError::AmbiguousName {
                name,
                user: id.clone(),
                choices: targets.iter().map(|t| t.replace("::", ".")).collect(),
            });
        }
        for name in &r.unresolved {
            let has = |library: &str| crate::runtime_library(library).is_some_and(|f| f.contains(&name.as_str()));
            // Another module's top-level variable is known here too.
            let variable = graph.modules.values().flat_map(|m| &m.ast).flat_map(|a| &a.declarations).any(|d| {
                matches!(&d.kind, DeclKind::Let(l) if l.name.name == *name)
                    || matches!(&d.kind, DeclKind::Const(c) if c.name.name == *name)
            });
            if has("vizor") && !variable {
                let qualified = qualifiers.iter().find(|(_, n)| n.contains_key(name));
                return Err(crate::ModuleError::LibraryNotImported {
                    name: name.clone(),
                    library: "vizor".into(),
                    user: id.clone(),
                    alias: qualified.map(|(q, _)| q.clone()),
                });
            }
        }
        for (q, name) in r.missing {
            let text = format!("`{q}` is an imported module; it has no public function `{name}`");
            notes.entry(q).or_insert(text);
        }
        // Rename this module's top-level function declarations.
        for decl in &mut program.declarations {
            if let DeclKind::Fn(f) = &mut decl.kind {
                f.name.name = own_name(&f.name.name, &builtins_used);
            }
        }

        for name in &r.unresolved {
            if cjc_types::effect_registry::effects_of(name).is_some() {
                builtins_used.insert(name.clone());
            }
        }
        for name in r.unresolved {
            if let Some((q, _)) = qualifiers.iter().find(|(_, n)| n.contains_key(&name)) {
                let text = format!("`{name}` is imported as `{q}.{name}`");
                notes.entry(name.clone()).or_insert(text);
            } else if let Some((m, _)) = fns.iter().find(|(m, f)| **m != id && f.get(&name) == Some(&true)) {
                let text = format!("`{name}` is a public function of module `{m}`, which `{id}` does not import");
                notes.entry(name.clone()).or_insert(text);
            }
            if let Some(owners) = private_owners.get(name.as_str()) {
                let others: BTreeSet<ModuleId> =
                    owners.iter().filter(|o| *o != id).cloned().collect();
                if !others.is_empty() {
                    private_hints.entry(name).or_default().extend(others);
                }
            }
        }
        out.push((id.clone(), program));
    }

    Ok(ResolvedModules { modules: out, private_hints, notes, libraries })
}

/// Rewrites free identifiers using `names`, respecting lexical scope.
struct Resolver<'a> {
    names: &'a Names,
    /// Module names that can stand before a dot, and the functions behind each.
    qualifiers: &'a BTreeMap<String, Names>,
    /// Innermost scope last. Scope 0 holds the module's top-level `let`s.
    scopes: Vec<BTreeSet<String>>,
    /// Free names that did not resolve to a module function.
    unresolved: BTreeSet<String>,
    /// `m.f` where the imported module `m` provides no `f`: m → the first such f.
    missing: BTreeMap<String, String>,
    /// The first name that has several meanings, with all of them.
    ambiguous: Option<(String, BTreeSet<String>)>,
}

impl Resolver<'_> {
    fn is_bound(&self, name: &str) -> bool {
        self.scopes.iter().any(|s| s.contains(name))
    }

    fn bind(&mut self, name: &str) {
        self.scopes
            .last_mut()
            .expect("resolver always has a scope")
            .insert(name.to_string());
    }

    fn bind_pattern(&mut self, pattern: &Pattern) {
        struct Bindings<'b>(&'b mut Vec<String>);
        impl cjc_ast::visit::AstVisitor for Bindings<'_> {
            fn visit_pattern(&mut self, p: &Pattern) {
                if let PatternKind::Binding(id) = &p.kind {
                    self.0.push(id.name.clone());
                }
                cjc_ast::visit::walk_pattern(self, p);
            }
        }
        let mut names = Vec::new();
        cjc_ast::visit::AstVisitor::visit_pattern(&mut Bindings(&mut names), pattern);
        for n in names {
            self.bind(&n);
        }
    }

    /// Resolve a free name, or record it as unresolved.
    fn resolve(&mut self, name: &mut String) {
        if self.is_bound(name) {
            return;
        }
        match self.names.get(name.as_str()) {
            Some(targets) => *name = self.only(name, targets),
            None => {
                self.unresolved.insert(name.clone());
            }
        }
    }

    /// The one function that `name` means; more than one is remembered as an error.
    fn only(&mut self, name: &str, targets: &BTreeSet<String>) -> String {
        if targets.len() > 1 && self.ambiguous.is_none() {
            self.ambiguous = Some((name.to_string(), targets.clone()));
        }
        targets.first().expect("a name has a target").clone()
    }

    /// The function that `object.field` means, if `object` is an imported module.
    fn behind_module(&mut self, object: &Expr, field: &str) -> Option<String> {
        let ExprKind::Ident(module) = &object.kind else { return None };
        if self.is_bound(&module.name) {
            return None;
        }
        let qualifiers = self.qualifiers;
        let functions = qualifiers.get(&module.name)?;
        match functions.get(field) {
            Some(targets) => Some(self.only(&format!("{}.{field}", module.name), targets)),
            None => {
                self.missing.entry(module.name.clone()).or_insert_with(|| field.to_string());
                None
            }
        }
    }
}

impl AstVisitorMut for Resolver<'_> {
    fn visit_fn_decl(&mut self, f: &mut FnDecl) {
        // Decorators name functions (`@log fn f`) and are resolved in the
        // enclosing scope, before the function's parameters exist.
        for dec in &mut f.decorators {
            self.resolve(&mut dec.name.name);
            for arg in &mut dec.args {
                self.visit_expr(arg);
            }
        }
        self.scopes.push(BTreeSet::new());
        for p in &mut f.params {
            if let Some(d) = &mut p.default {
                self.visit_expr(d);
            }
            self.bind(&p.name.name);
        }
        self.visit_block(&mut f.body);
        self.scopes.pop();
    }

    fn visit_block(&mut self, block: &mut Block) {
        self.scopes.push(BTreeSet::new());
        vm::walk_block(self, block);
        self.scopes.pop();
    }

    fn visit_decl(&mut self, decl: &mut Decl) {
        match &mut decl.kind {
            // Top-level `let`: the name is already in scope 0.
            DeclKind::Let(l) => self.visit_expr(&mut l.init),
            _ => vm::walk_decl(self, decl),
        }
    }

    fn visit_stmt(&mut self, stmt: &mut Stmt) {
        match &mut stmt.kind {
            StmtKind::Let(l) => {
                // The initializer cannot see the name it defines.
                self.visit_expr(&mut l.init);
                self.bind(&l.name.name);
            }
            StmtKind::For(f) => {
                match &mut f.iter {
                    cjc_ast::ForIter::Range { start, end } => {
                        self.visit_expr(start);
                        self.visit_expr(end);
                    }
                    cjc_ast::ForIter::Expr(e) => self.visit_expr(e),
                }
                self.scopes.push(BTreeSet::new());
                self.bind(&f.ident.name);
                self.visit_block(&mut f.body);
                self.scopes.pop();
            }
            _ => vm::walk_stmt(self, stmt),
        }
    }

    fn visit_match_arm(&mut self, arm: &mut MatchArm) {
        self.scopes.push(BTreeSet::new());
        self.bind_pattern(&arm.pattern);
        self.visit_expr(&mut arm.body);
        self.scopes.pop();
    }

    fn visit_expr(&mut self, expr: &mut Expr) {
        match &mut expr.kind {
            ExprKind::Ident(id) => self.resolve(&mut id.name),
            // `import m` can bring a function `col`.
            ExprKind::Col(name) if self.names.contains_key("col") => {
                *expr = ExprKind::col_call(name, expr.span);
                self.visit_expr(expr);
            }
            ExprKind::Field { object, name } => match self.behind_module(object, &name.name) {
                Some(qualified) => {
                    let mut id = name.clone();
                    id.name = qualified;
                    expr.kind = ExprKind::Ident(id);
                }
                None => self.visit_expr(object),
            },
            ExprKind::Lambda { params, body } => {
                self.scopes.push(BTreeSet::new());
                for p in params.iter_mut() {
                    if let Some(d) = &mut p.default {
                        self.visit_expr(d);
                    }
                    self.bind(&p.name.name);
                }
                self.visit_expr(body);
                self.scopes.pop();
            }
            _ => vm::walk_expr(self, expr),
        }
    }
}

/// Append a note to an executor's "undefined function/variable `name`"
/// error when the imports explain it: `name` is a private function of another
/// module, or is only known as `m.name`, or is a module without the function
/// that was asked for. Both executors call this, so they report the same text.
pub fn explain_undefined(message: String, resolved: &ResolvedModules) -> String {
    let undefined = |name: &str| {
        message.contains(&format!("undefined function `{name}`"))
            || message.contains(&format!("undefined variable `{name}`"))
    };
    if let Some((_, text)) = resolved.notes.iter().find(|(name, _)| undefined(name)) {
        return format!("{message}\nnote: {text}");
    }
    for (name, owners) in &resolved.private_hints {
        let quoted = format!("`{name}`");
        if undefined(name) {
            let owners: Vec<String> = owners.iter().map(|o| format!("`{o}`")).collect();
            return format!(
                "{message}\nnote: {quoted} is a private function of module {}; \
                 mark it `pub` to use it from other modules",
                owners.join(", ")
            );
        }
    }
    message
}
