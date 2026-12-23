//! Match exhaustiveness and unreachable arms, by Maranget's usefulness algorithm
//! (L. Maranget, "Warnings for pattern matching", JFP 17(3), 2007), the algorithm OCaml and
//! Rust use. DAPP Phase 4 step 6.
//!
//! A pattern vector `q` is *useful* against the rows `P` if some value matches `q` and no
//! row of `P`. Then:
//! - the match is exhaustive iff the all-wildcard row is not useful against all arms, and
//!   the search that proves it useful builds an example of a value no arm matches;
//! - arm `i` is unreachable iff it is not useful against arms `0..i`.
//!
//! Patterns follow the runtime (HIR's `lower_pattern`, and `cjc-eval` since F1): a bare
//! name that is a declared variant is that unit variant, any other name binds. There are no
//! guards. Types come from the checker where it knows them; where it does not (`Any`,
//! a generic field), the column's constructors are inferred from the patterns: a variant
//! name finds its enum, `true`/`false` mean Bool, a tuple pattern its arity. A column of
//! integers, floats or strings has infinitely many constructors, so only `_` or a binding
//! completes it.

use std::collections::BTreeSet;

use cjc_ast::{Pattern as AstPattern, PatternKind};

use crate::{EnumType, Type, TypeEnv};

/// A constructor: what a pattern tests at the head of a value.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Ctor {
    Bool(bool),
    Variant(String),
    Tuple(usize),
    Struct(String),
    /// An integer, float or string literal, as its source text: these types have
    /// infinitely many constructors.
    Lit(String),
}

#[derive(Clone, Debug)]
enum Pat {
    Wild,
    Ctor(Ctor, Vec<Pat>),
    /// Matches no value: a variant with the wrong number of fields, which the runtime
    /// never matches either.
    Never,
}

/// What is known about a column's type.
#[derive(Clone, Debug)]
enum Col {
    Bool,
    Enum(EnumType),
    Tuple(Vec<Option<Type>>),
    Struct(String, Vec<(String, Type)>),
    /// Literals only: never complete.
    Infinite,
}

/// The result for one `match`.
#[derive(Debug, Default)]
pub(crate) struct Report {
    /// Up to three example values that no arm matches, as patterns (`X(B)`, `(true, _)`).
    pub missing: Vec<String>,
    /// Indices of arms no value can reach.
    pub unreachable: Vec<usize>,
}

pub(crate) fn check(env: &TypeEnv, scrutinee: &Type, arms: &[&AstPattern]) -> Report {
    let cx = Cx { env };
    let rows: Vec<Vec<Pat>> = arms.iter().map(|p| vec![cx.lower(p)]).collect();
    let ty = vec![known(scrutinee)];
    let mut report = Report::default();
    for i in 0..rows.len() {
        if !cx.useful(&rows[..i], &rows[i], &ty) {
            report.unreachable.push(i);
        }
    }
    let mut found: Vec<Vec<Pat>> = Vec::new();
    let mut seen = rows.clone();
    while found.len() < 3 {
        match cx.witness(&seen, 1, &ty) {
            Some(w) => {
                seen.push(w.clone());
                found.push(w);
            }
            None => break,
        }
    }
    report.missing = found.iter().map(|w| cx.show(&w[0])).collect();
    report
}

/// `Some(ty)` if the checker's type says something; `None` for `Any` and the like.
fn known(ty: &Type) -> Option<Type> {
    match ty {
        Type::Bool | Type::Enum(_) | Type::Tuple(_) | Type::Struct(_) | Type::Record(_) => Some(ty.clone()),
        Type::I32 | Type::I64 | Type::U8 | Type::F32 | Type::F64 | Type::Str => Some(ty.clone()),
        _ => None,
    }
}

struct Cx<'a> {
    env: &'a TypeEnv,
}

impl Cx<'_> {
    fn is_variant(&self, name: &str) -> bool {
        self.env.lookup_variant_enum(name).is_some()
    }

    fn lower(&self, p: &AstPattern) -> Pat {
        match &p.kind {
            PatternKind::Wildcard => Pat::Wild,
            PatternKind::Binding(id) if self.is_variant(&id.name) => Pat::Ctor(Ctor::Variant(id.name.clone()), vec![]),
            PatternKind::Binding(_) => Pat::Wild,
            PatternKind::LitBool(b) => Pat::Ctor(Ctor::Bool(*b), vec![]),
            PatternKind::LitInt(v) => Pat::Ctor(Ctor::Lit(v.to_string()), vec![]),
            // `-0.0` and `0.0` match the same values (the runtime compares with `==`).
            PatternKind::LitFloat(v) => Pat::Ctor(Ctor::Lit(format!("{:?}", if *v == 0.0 { 0.0 } else { *v })), vec![]),
            PatternKind::LitString(s) => Pat::Ctor(Ctor::Lit(format!("{s:?}")), vec![]),
            PatternKind::Tuple(ps) => Pat::Ctor(Ctor::Tuple(ps.len()), ps.iter().map(|p| self.lower(p)).collect()),
            PatternKind::Variant { variant, fields, .. } => {
                let arity = self.env.lookup_variant_enum(&variant.name).and_then(|e| {
                    e.variants.iter().find(|v| v.name == variant.name).map(|v| v.fields.len())
                });
                match arity {
                    Some(n) if n != fields.len() => Pat::Never,
                    _ => Pat::Ctor(Ctor::Variant(variant.name.clone()), fields.iter().map(|p| self.lower(p)).collect()),
                }
            }
            PatternKind::Struct { name, fields } => match self.struct_fields(&name.name) {
                // In declaration order; a field left out, or written without a pattern
                // (`Point { x }` binds `x`), matches anything.
                Some(decl) => {
                    let args = decl
                        .iter()
                        .map(|(f, _)| {
                            fields
                                .iter()
                                .find(|pf| &pf.name.name == f)
                                .and_then(|pf| pf.pattern.as_ref())
                                .map_or(Pat::Wild, |p| self.lower(p))
                        })
                        .collect();
                    Pat::Ctor(Ctor::Struct(name.name.clone()), args)
                }
                // Unknown struct: a constructor of its own that covers nothing else and
                // is covered by nothing else, so it neither completes nor shadows.
                None => Pat::Ctor(Ctor::Lit(format!("struct {}", name.name)), vec![]),
            },
        }
    }

    fn struct_fields(&self, name: &str) -> Option<Vec<(String, Type)>> {
        // Structs and records destructure the same way.
        match self.env.resolve_type_name(name) {
            Some(Type::Struct(s)) => Some(s.fields),
            Some(Type::Record(r)) => Some(r.fields),
            _ => None,
        }
    }

    /// What the column is, from its type or else from its head constructors.
    fn column(&self, ty: &Option<Type>, heads: &[&Ctor]) -> Col {
        match ty {
            Some(Type::Bool) => return Col::Bool,
            Some(Type::Enum(e)) => return Col::Enum(e.clone()),
            Some(Type::Tuple(ts)) => return Col::Tuple(ts.iter().map(known).collect()),
            Some(Type::Struct(s)) => return Col::Struct(s.name.clone(), s.fields.clone()),
            Some(Type::Record(r)) => return Col::Struct(r.name.clone(), r.fields.clone()),
            Some(_) => return Col::Infinite,
            None => {}
        }
        for h in heads {
            match h {
                Ctor::Bool(_) => return Col::Bool,
                Ctor::Variant(v) => {
                    if let Some(e) = self.env.lookup_variant_enum(v) {
                        return Col::Enum(e.clone());
                    }
                }
                Ctor::Tuple(n) => return Col::Tuple(vec![None; *n]),
                Ctor::Struct(s) => {
                    if let Some(f) = self.struct_fields(s) {
                        return Col::Struct(s.clone(), f);
                    }
                }
                Ctor::Lit(_) => {}
            }
        }
        Col::Infinite
    }

    /// Every constructor of the column with its field types, or `None` if infinite.
    fn signature(col: &Col) -> Option<Vec<(Ctor, Vec<Option<Type>>)>> {
        match col {
            Col::Bool => Some(vec![(Ctor::Bool(false), vec![]), (Ctor::Bool(true), vec![])]),
            Col::Enum(e) => Some(
                e.variants
                    .iter()
                    .map(|v| (Ctor::Variant(v.name.clone()), v.fields.iter().map(known).collect()))
                    .collect(),
            ),
            Col::Tuple(ts) => Some(vec![(Ctor::Tuple(ts.len()), ts.clone())]),
            Col::Struct(n, fs) => Some(vec![(Ctor::Struct(n.clone()), fs.iter().map(|(_, t)| known(t)).collect())]),
            Col::Infinite => None,
        }
    }

    /// Field types of `c` in this column (unknown when the column does not list it).
    fn field_types(col: &Col, c: &Ctor, arity: usize) -> Vec<Option<Type>> {
        Self::signature(col)
            .and_then(|sig| sig.into_iter().find(|(k, _)| k == c).map(|(_, ts)| ts))
            .filter(|ts| ts.len() == arity)
            .unwrap_or_else(|| vec![None; arity])
    }

    /// Rows whose head matches `c`, with the head replaced by its `arity` fields.
    fn specialize(rows: &[Vec<Pat>], c: &Ctor, arity: usize) -> Vec<Vec<Pat>> {
        rows.iter()
            .filter_map(|row| {
                let rest = row[1..].iter().cloned();
                match &row[0] {
                    Pat::Wild => Some(std::iter::repeat(Pat::Wild).take(arity).chain(rest).collect()),
                    Pat::Ctor(k, args) if k == c && args.len() == arity => Some(args.iter().cloned().chain(rest).collect()),
                    _ => None,
                }
            })
            .collect()
    }

    /// Rows whose head is a wildcard, without it.
    fn default_rows(rows: &[Vec<Pat>]) -> Vec<Vec<Pat>> {
        rows.iter().filter(|r| matches!(r[0], Pat::Wild)).map(|r| r[1..].to_vec()).collect()
    }

    fn heads(rows: &[Vec<Pat>]) -> Vec<(&Ctor, usize)> {
        let mut out: Vec<(&Ctor, usize)> = Vec::new();
        for r in rows {
            if let Pat::Ctor(c, args) = &r[0] {
                if !out.iter().any(|(k, _)| *k == c) {
                    out.push((c, args.len()));
                }
            }
        }
        out
    }

    /// The column's signature if the rows' heads name every constructor in it.
    fn complete(col: &Col, heads: &[(&Ctor, usize)]) -> Option<Vec<(Ctor, Vec<Option<Type>>)>> {
        let sig = Self::signature(col)?;
        let named: BTreeSet<&Ctor> = heads.iter().map(|(c, _)| *c).collect();
        sig.iter().all(|(c, _)| named.contains(c)).then_some(sig)
    }

    /// Is there a value that matches `q` and no row?
    fn useful(&self, rows: &[Vec<Pat>], q: &[Pat], tys: &[Option<Type>]) -> bool {
        if q.is_empty() {
            return rows.is_empty();
        }
        let heads = Self::heads(rows);
        match &q[0] {
            Pat::Never => false,
            Pat::Ctor(c, args) => {
                let head_ctors: Vec<&Ctor> = heads.iter().map(|(c, _)| *c).chain([c]).collect();
                let col = self.column(&tys[0], &head_ctors);
                let sub: Vec<Pat> = args.iter().cloned().chain(q[1..].iter().cloned()).collect();
                let ts: Vec<Option<Type>> = Self::field_types(&col, c, args.len()).into_iter().chain(tys[1..].iter().cloned()).collect();
                self.useful(&Self::specialize(rows, c, args.len()), &sub, &ts)
            }
            Pat::Wild => {
                let col = self.column(&tys[0], &heads.iter().map(|(c, _)| *c).collect::<Vec<_>>());
                match Self::complete(&col, &heads) {
                    Some(sig) => sig.iter().any(|(c, fts)| {
                        let sub: Vec<Pat> = std::iter::repeat(Pat::Wild).take(fts.len()).chain(q[1..].iter().cloned()).collect();
                        let ts: Vec<Option<Type>> = fts.iter().cloned().chain(tys[1..].iter().cloned()).collect();
                        self.useful(&Self::specialize(rows, c, fts.len()), &sub, &ts)
                    }),
                    None => self.useful(&Self::default_rows(rows), &q[1..], &tys[1..]),
                }
            }
        }
    }

    /// A vector of `n` patterns that no row matches (built from constructors and `_`), if any.
    fn witness(&self, rows: &[Vec<Pat>], n: usize, tys: &[Option<Type>]) -> Option<Vec<Pat>> {
        if n == 0 {
            return rows.is_empty().then(Vec::new);
        }
        let heads = Self::heads(rows);
        let col = self.column(&tys[0], &heads.iter().map(|(c, _)| *c).collect::<Vec<_>>());
        if let Some(sig) = Self::complete(&col, &heads) {
            for (c, fts) in sig {
                let ts: Vec<Option<Type>> = fts.iter().cloned().chain(tys[1..].iter().cloned()).collect();
                if let Some(w) = self.witness(&Self::specialize(rows, &c, fts.len()), fts.len() + n - 1, &ts) {
                    let (args, rest) = w.split_at(fts.len());
                    return Some(std::iter::once(Pat::Ctor(c, args.to_vec())).chain(rest.iter().cloned()).collect());
                }
            }
            return None;
        }
        let rest = self.witness(&Self::default_rows(rows), n - 1, &tys[1..])?;
        // Name a constructor no row mentions, when the column has finitely many.
        let head = match Self::signature(&col) {
            Some(sig) if !heads.is_empty() => {
                let (c, fts) = sig.into_iter().find(|(c, _)| !heads.iter().any(|(k, _)| *k == c)).expect("incomplete");
                Pat::Ctor(c, vec![Pat::Wild; fts.len()])
            }
            _ => Pat::Wild,
        };
        Some(std::iter::once(head).chain(rest).collect())
    }
}

impl Cx<'_> {
    fn show(&self, p: &Pat) -> String {
        let list = |args: &[Pat]| args.iter().map(|a| self.show(a)).collect::<Vec<_>>().join(", ");
        match p {
            Pat::Wild | Pat::Never => "_".into(),
            Pat::Ctor(Ctor::Bool(b), _) => b.to_string(),
            Pat::Ctor(Ctor::Lit(s), _) => s.clone(),
            Pat::Ctor(Ctor::Variant(v), args) if args.is_empty() => v.clone(),
            Pat::Ctor(Ctor::Variant(v), args) => format!("{v}({})", list(args)),
            Pat::Ctor(Ctor::Tuple(_), args) => format!("({})", list(args)),
            Pat::Ctor(Ctor::Struct(s), args) => {
                let names = self.struct_fields(s).unwrap_or_default();
                let shown: Vec<String> = names
                    .iter()
                    .zip(args)
                    .filter(|(_, a)| !matches!(a, Pat::Wild))
                    .map(|((n, _), a)| format!("{n}: {}", self.show(a)))
                    .collect();
                if shown.is_empty() { format!("{s} {{ .. }}") } else { format!("{s} {{ {}, .. }}", shown.join(", ")) }
            }
        }
    }
}
