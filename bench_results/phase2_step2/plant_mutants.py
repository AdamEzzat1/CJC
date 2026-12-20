import sys
R=sys.argv[1]+'/'
SW='\n#[doc(hidden)]\nfn planted(id: &str) -> bool {\n    static M: std::sync::OnceLock<String> = std::sync::OnceLock::new();\n    M.get_or_init(|| std::env::var("MUTANT").unwrap_or_default()) == id\n}\n'
def edit(p,reps):
    s=open(R+p,encoding='utf-8',newline='').read().replace('\r\n','\n')
    for a,b in reps:
        assert s.count(a)>=1,(p,a); assert s.count(a)==1 or 'map(|x|' in a; s=s.replace(a,b,1)
    open(R+p,'w',encoding='utf-8',newline='').write(s+SW)
edit('crates/cjc-mir/src/optimize.rs',[
 ('        if !fx.is_empty() {\n            available.retain','        if !fx.is_empty() && !planted("cse") {\n            available.retain'),
 ('        | MirExprKind::MultiIndex { object, .. } => place_root(object),','        | MirExprKind::MultiIndex { object, .. } if !planted("licm") => place_root(object),'),
 ('&& (!can_fail || always_reached)','&& (!can_fail || always_reached || planted("early"))'),
 ('let to = if can_fail {','let to = if can_fail && !planted("noguard") {'),
 ('    let binds = body.stmts.iter()','    let binds = !planted("unroll") && body.stmts.iter()'),
])
edit('crates/cjc-mir-exec/src/lib.rs',[
 ('Ok(Value::Int(a.wrapping_rem(b)))','Ok(Value::Int(if planted("mod") { a.wrapping_rem_euclid(b) } else { a.wrapping_rem(b) }))'),
])
edit('crates/cjc-eval/src/lib.rs',[
 ('BinOp::Sub => Ok(Value::Tensor(t.map(|x| *s - x))),','BinOp::Sub => Ok(Value::Tensor(t.map(|x| if planted("zero") { -(x - *s) } else { *s - x }))),'),
])
edit('crates/cjc-runtime/src/tensor.rs',[
 ('                off_b += indices[d] * b_broadcast.strides[d];','                off_b += indices[d] * b_broadcast.strides[if planted("stride") { ndim - 1 - d } else { d }];'),
 ('    pub fn binned_sum(&self) -> f64 {\n','    pub fn binned_sum(&self) -> f64 {\n        if planted("view") {\n            return accumulator::binned_sum_f64(&self.buffer.borrow_data()[..]);\n        }\n'),
])
s=open(R+'crates/cjc-runtime/src/tensor.rs',encoding='utf-8').read()
a='        let data: &[f64] = if self.is_contiguous() && self.offset == 0 {\n            data_ref = self.buffer.borrow_data();\n            // Trim'
assert s.count(a)==1
s=s.replace(a,a.replace('if self.is','if planted("softview") || self.is'))
open(R+'crates/cjc-runtime/src/tensor.rs','w',encoding='utf-8',newline='').write(s)
# Faults that depend on the schedule: partial sums per thread; a reciprocal only on one thread;
# matmul rows written in the order units start.
edit('crates/cjc-runtime/src/tensor_simd.rs',[
 ('        if n >= PARALLEL_THRESHOLD {\n            return simd_binop_parallel(a, b, op);','        if n >= PARALLEL_THRESHOLD {\n            if planted("sched_div") && matches!(op, BinOp::Div) && crate::schedule::max_concurrency() == 1 {\n                return a.iter().zip(b).map(|(x, y)| x * (1.0 / y)).collect();\n            }\n            return simd_binop_parallel(a, b, op);'),
])
edit('crates/cjc-runtime/src/fixed_tree.rs',[
 ('            let bands = crate::schedule::Partition::new(m * n, BAND * n);\n','            if planted("sched_k") {\n                let t = crate::schedule::max_concurrency();\n                for w in 0..t { for i in 0..m { for j in 0..n { let mut s = 0.0; for p in (w * k / t)..((w + 1) * k / t) { s += a[i * k + p] * b[p * n + j]; } c[i * n + j] += s; } } }\n                return c;\n            }\n            let next = std::sync::atomic::AtomicUsize::new(0);\n            let bands = crate::schedule::Partition::new(m * n, BAND * n);\n'),
 ('                let rows = band.len() / n;\n','                let rows = band.len() / n;\n                let bi = if planted("sched_order") { next.fetch_add(1, std::sync::atomic::Ordering::SeqCst).min((m - rows) / BAND) } else { bi };\n'),

 ('    let isa = Isa::detect();\n','    if planted("matmul") {\n        for i in 0..m { for j in 0..n { for p in 0..k { c[i * n + j] += a[i * k + p] * b[j * k + p]; } } }\n        return c;\n    }\n    if planted("batch") && m > 1 {\n        for i in 0..m { for j in 0..n { for p in (0..k).rev() { c[i * n + j] += a[i * k + p] * b[p * n + j]; } } }\n        return c;\n    }\n    let isa = Isa::detect();\n'),
])
