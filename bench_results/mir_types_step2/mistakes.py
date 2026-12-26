import sys
root=sys.argv[1]
def edit(p,prs):
    p=root+"/"+p; s=open(p,encoding="utf8",newline="").read().replace("\r\n","\n")
    for a,b in prs:
        assert s.count(a)==1,(s.count(a),a); s=s.replace(a,b)
    open(p,"w",encoding="utf8",newline="").write(s)
M="crate::kinds::mutant(%d)"
edit("crates/cjc-mir/src/kinds.rs",[
("use crate::{MirBody,","pub fn mutant(n: u32) -> bool {\n    static M: std::sync::OnceLock<u32> = std::sync::OnceLock::new();\n    *M.get_or_init(|| std::env::var(\"MUT\").ok().and_then(|v| v.parse().ok()).unwrap_or(0)) == n\n}\n\nuse crate::{MirBody,"),
("BinOp::Ge if l.is_numeric() && r.is_numeric() =>","BinOp::Ge if mutant(1) || l.is_numeric() && r.is_numeric() =>"),
("BinOp::Or if l == Bool && r == Bool =>","BinOp::Or if l == Bool && (mutant(2) || r == Bool) =>"),
("            (Int, Int) => Int,\n","            (Int, Int) => if op == BinOp::Div && mutant(3) { Float } else { Int },\n"),
("        if let MirExprKind::Assign { target, value } = &e.kind {\n            match &target.kind {\n                MirExprKind::Var(name) => self","        if let (MirExprKind::Assign { target, value }, false) = (&e.kind, mutant(4)) {\n            match &target.kind {\n                MirExprKind::Var(name) => self"),
("self.store(slot, name, Some(Kind::Unknown)));\n    }","self.store(slot, name, Some(if mutant(5) { Kind::Int } else { Kind::Unknown })));\n    }"),
("    calls.names_fixed = true;\n","    if mutant(6) { calls.names.values_mut().for_each(|k| *k = None); }\n    calls.names_fixed = !mutant(6);\n"),
("                if sure { &self.results }","                if sure || mutant(7) { &self.results }"),
("Some(if checked { annotated(p) }","Some(if checked || mutant(8) { annotated(p) }"),
("Some(if shadowed { Kind::Unknown }","Some(if shadowed && !mutant(9) { Kind::Unknown }"),
("else_body.map_or(Some(Kind::Unknown), |b| self.body(b))","else_body.map_or(if mutant(10) { None } else { Some(Kind::Unknown) }, |b| self.body(b))"),
("            es.iter().for_each(|e| f(Expr(e)));\n        }\n        TensorLit","            if !mutant(11) { es.iter().for_each(|e| f(Expr(e))); }\n        }\n        TensorLit"),
])
edit("crates/cjc-mir/src/optimize.rs",[("slots.get(*slot) == Kind::Int,","slots.get(*slot) == Kind::Int || crate::kinds::mutant(12) && slots.get(*slot) == Kind::Float,")])
edit("crates/cjc-mir/src/egraph_pass.rs",[("MOp::Opaque(_, Leaf::Var, Kind::Int) => true,","MOp::Opaque(_, Leaf::Var, Kind::Int) => true,\n        MOp::Opaque(_, _, Kind::Float) if crate::kinds::mutant(13) => true,")])
edit("crates/cjc-types/src/builtin_kinds.rs",[("        (SameNumber, [k @ (Int | Float)]) => *k,","        (SameNumber, [k @ (Int | Float)]) => if std::env::var_os(\"MUT\").is_some_and(|m| m == \"14\") { Float } else { *k },")])
