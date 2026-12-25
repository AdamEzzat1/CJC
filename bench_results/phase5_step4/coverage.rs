use std::{collections::BTreeMap, io::BufRead};
fn main() { cjc_runtime::call_stack::with_deep_stack(|| {
    let scalar = |t: &str| matches!(t, "i64" | "f64" | "bool");
    let (mut types, mut calls, mut other) = (BTreeMap::<String, usize>::new(), BTreeMap::<String, usize>::new(), BTreeMap::<&str, usize>::new());
    let (mut n, mut nonscalar, mut blocked) = (0, 0, 0);
    for f in std::io::stdin().lock().lines().map(Result::unwrap) {
        if f.starts_with("fuzz/") { continue }
        let Ok(src) = std::fs::read_to_string(&f) else { continue };
        let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let (p, d) = cjc_parser::parse_source(&src);
            if d.has_errors() { return; }
            let m = cjc_mir_exec::lower_to_mir(&p);
            let done: Vec<String> = cjc_mir::regcode::compile(m.functions.iter()).into_iter().map(|f| f.name).collect();
            for g in m.functions.iter().filter(|f| f.name != "__main") {
                n += 1;
                if done.contains(&g.name) { continue }
                let mut ts: Vec<String> = g.params.iter().map(|p| p.ty_name.clone()).filter(|t| !scalar(t)).collect();
                match g.return_type.as_deref() { Some(t) if !scalar(t) => ts.push(format!("-> {t}")), None => ts.push("-> (none)".into()), _ => {} }
                if !ts.is_empty() { nonscalar += 1; ts.sort(); ts.dedup(); for t in ts { *types.entry(t).or_default() += 1 } continue }
                blocked += 1;
                let s = format!("{:?}", g.body);
                let mut names: Vec<String> = s.split("Call { callee: MirExpr { kind: Var(\"").skip(1).map(|x| x.split('"').next().unwrap().to_string()).collect();
                names.sort(); names.dedup();
                for c in names { *calls.entry(c).or_default() += 1 }
                for k in ["Index", "ArrayLit", "StringLit", "Field", "Match", "MakeClosure", "Lambda", "MethodCall"] { if s.contains(&format!("{k} {{")) || s.contains(&format!("{k}(")) { *other.entry(k).or_default() += 1 } }
            }
        }));
    }
    println!("functions {n}, not scalar in the signature {nonscalar}, scalar signature but blocked {blocked}");
    let show = |m: BTreeMap<String, usize>| { let mut v: Vec<_> = m.into_iter().collect(); v.sort_by_key(|x| std::cmp::Reverse(x.1)); println!("{:?}", &v[..v.len().min(22)]) };
    show(types); show(calls); println!("{other:?}");
})}
