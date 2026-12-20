"""Plant switchable faults (env MUTANT=<id>) in a copy of the tree: plant_mutants.py COPY

All sit in code that every executor shares, or are planted in both executors, so
tier A cannot see them."""
import sys
R=sys.argv[1]+'/'
SW='\n#[doc(hidden)]\nfn planted(id: &str) -> bool {\n    static M: std::sync::OnceLock<String> = std::sync::OnceLock::new();\n    M.get_or_init(|| std::env::var("MUTANT").unwrap_or_default()) == id\n}\n'
def edit(p,reps):
    s=open(R+p,encoding='utf-8',newline='').read().replace('\r\n','\n')
    for a,b in reps:
        assert a in s,(p,a); s=s.replace(a,b)
    open(R+p,'w',encoding='utf-8',newline='').write(s+SW)
BOTH=[
 # The bug fixed in journal 0010, put back.
 ('t.map(|x| x / *s)','t.map(|x| if planted("recip") { x * (1.0 / *s) } else { x / *s })'),
 ('t.map(|x| x / *s as f64)','t.map(|x| if planted("recip") { x * (1.0 / *s as f64) } else { x / *s as f64 })'),
 ('let var = data.iter().map(|x| (x - mean) * (x - mean)).sum::<f64>() / n;',
  'let var = data.iter().map(|x| (x - mean) * (x - mean)).sum::<f64>() / if planted("var") { n - 1.0 } else { n };'),
 ('fold(f64::NEG_INFINITY, f64::max)','fold(if planted("max") { 0.0 } else { f64::NEG_INFINITY }, f64::max)'),
 ('BinOp::Mod => Ok(Value::Float(a % b))','BinOp::Mod => Ok(Value::Float(if planted("mod") { a.rem_euclid(b) } else { a % b }))'),
]
edit('crates/cjc-eval/src/lib.rs',BOTH)
edit('crates/cjc-mir-exec/src/lib.rs',BOTH)
edit('crates/cjc-runtime/src/tensor.rs',[
 ('let inner = sqrt_2_over_pi * (x + 0.044715 * x * x * x);','let inner = sqrt_2_over_pi * (x + if planted("gelu") { 0.04471 } else { 0.044715 } * x * x * x);'),
 ('                comp = (t - sum) - y;\n                sum = t;\n            }\n\n            // Normalize','                comp = (t - sum) - y;\n                sum = t;\n            }\n            if planted("softmax") { sum += 1e-12; }\n\n            // Normalize'),
])
edit('crates/cjc-runtime/src/accumulator.rs',[
 ('pub fn binned_sum_f64(values: &[f64]) -> f64 {\n','pub fn binned_sum_f64(values: &[f64]) -> f64 {\n    if planted("sum") { return values.iter().fold(0.0, |s, x| s + x); }\n'),
])
edit('crates/cjc-runtime/src/builtins.rs',[
 ('Value::Float(f) => Ok(Some(Value::Float(f.det_exp()))),','Value::Float(f) => Ok(Some(Value::Float(if planted("exp") { let h = (f / 2.0).det_exp(); h * h } else { f.det_exp() }))),'),
 ('Value::Float(f) => Ok(Some(Value::Float(f.floor()))),','Value::Float(f) => Ok(Some(Value::Float(if planted("floor") { f.trunc() } else { f.floor() }))),'),
 ('Value::String(s) => Ok(Some(Value::Int(s.len() as i64))),','Value::String(s) => Ok(Some(Value::Int(if planted("len") { s.chars().count() } else { s.len() } as i64))),'),
])
edit('crates/cjc-data/src/lib.rs',[
 ('let raw = compare_column_rows(col, a, b);\n                        if *descending { raw.reverse() } else { raw }',
  'let raw = compare_column_rows(col, a, b);\n                        if *descending && planted("desc") { return raw.reverse().then(b.cmp(&a)); }\n                        if *descending { raw.reverse() } else { raw }'),
 ('                for &r_row in matches {\n                    out_left.push(l_row);\n                    out_right.push(Some(r_row));\n                }\n            }\n            _ => {\n                out_left.push(l_row);\n                out_right.push(None);\n            }\n        }\n    }\n    Ok((out_left, out_right))',
  '                for &r_row in matches.iter().take(if planted("join") { 1 } else { usize::MAX }) {\n                    out_left.push(l_row);\n                    out_right.push(Some(r_row));\n                }\n            }\n            _ => {\n                out_left.push(l_row);\n                out_right.push(None);\n            }\n        }\n    }\n    Ok((out_left, out_right))'),
 ('acc.finalize() / g.row_indices.len() as f64','acc.finalize() / (g.row_indices.len() - usize::from(planted("mean") && g.row_indices.len() > 2)) as f64'),
 ('let start = total.saturating_sub(n);','let start = if planted("tail") { total.saturating_sub(n + 1) } else { total.saturating_sub(n) };'),
])
