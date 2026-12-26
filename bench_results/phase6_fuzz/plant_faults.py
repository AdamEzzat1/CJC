"""Plant switchable faults in a scratch copy of the repository: python plant_faults.py COPY

Env MUTANT picks one at run time. The first 15 are those of Phase 2
(bench_results/phase2_step2/plant_mutants.py), moved to where their code is now. HELD_BACK was
written before the evolving search existed and is used once, after the search is final.
Three of HELD_BACK cannot be reached by any program of the fuzzer (journal 0073): h_self, h_addzero and
h_axis. LATE replaces h_axis and was added after the first results, with the search unchanged.
"""
import sys

ROOT = sys.argv[1] + "/"
OLD = "cse licm early noguard unroll mod zero stride view softview matmul batch sched_k sched_order sched_div"
HELD_BACK = "h_shadow h_self h_outside h_read h_break h_mod h_addzero h_reuse h_axis"
LATE = "h_sumaxis"
SWITCH = """
#[doc(hidden)]
fn planted(id: &str) -> bool {
    static M: std::sync::OnceLock<String> = std::sync::OnceLock::new();
    M.get_or_init(|| std::env::var("MUTANT").unwrap_or_default()) == id
}
"""


def edit(path, changes):
    text = open(ROOT + path, encoding="utf-8", newline="").read().replace("\r\n", "\n")
    for old, new in changes:
        assert text.count(old) == 1, (path, text.count(old), old)
        text = text.replace(old, new)
    open(ROOT + path, "w", encoding="utf-8", newline="").write(text + SWITCH)


edit("crates/cjc-mir/src/optimize.rs", [
    ("        if !fx.is_empty() {\n            available.retain", '        if !fx.is_empty() && !planted("cse") {\n            available.retain'),
    ("        | MirExprKind::MultiIndex { object, .. } => place_root(object),", '        | MirExprKind::MultiIndex { object, .. } if !planted("licm") => place_root(object),'),
    ("&& (!can_fail || always_reached)", '&& (!can_fail || always_reached || planted("early"))'),
    ("let to = if can_fail {", 'let to = if can_fail && !planted("noguard") {'),
    ("    let binds = body.stmts.iter()", '    let binds = !planted("unroll") && body.stmts.iter()'),
    # Held back. A second binding of the name that replaces the later one.
    ("if single(name) && single(existing) {", 'if single(name) && (single(existing) || planted("h_shadow")) {'),
    # `let x = x * 3.0` is remembered as the value of a later `x * 3.0`.
    ("if !reads.contains(name) {", 'if !reads.contains(name) || planted("h_self") {'),
    # A moved `let` may collide with another one outside the loop.
    ("&& !outside.contains(name)", '&& (!outside.contains(name) || planted("h_outside"))'),
    # A name read in the loop before its `let` means the outer variable.
    ("&& !read_so_far.contains(name)", '&& (!read_so_far.contains(name) || planted("h_read"))'),
    ("        if contains_break_or_continue(stmt) {", '        if contains_break_or_continue(stmt) && !planted("h_break") {'),
    ("let divides = matches!(op, BinOp::Div | BinOp::Mod)", 'let divides = (matches!(op, BinOp::Div) || matches!(op, BinOp::Mod) && !planted("h_mod"))'),
    # -0.0 + 0 is 0.0.
    ("if matches!(right.kind, MirExprKind::IntLit(0)) && static_kind(left) == StaticKind::Int {",
     'if matches!(right.kind, MirExprKind::IntLit(0)) && (static_kind(left) == StaticKind::Int || planted("h_addzero") && static_kind(left).is_numeric()) {'),
])
edit("crates/cjc-mir-exec/src/lib.rs", [
    ("Ok(Value::Int(a.wrapping_rem(b)))", 'Ok(Value::Int(if planted("mod") { a.wrapping_rem_euclid(b) } else { a.wrapping_rem(b) }))'),
])
# In Phase 2 each executor had its own `number - tensor`. Now they share one, so the call differs here.
edit("crates/cjc-eval/src/lib.rs", [
    ("        let (lv, rv) = match tensor_op(op) {\n", """        if planted("zero") && op == BinOp::Sub {
            let s = match &lv { Value::Float(s) => Some(*s), Value::Int(s) => Some(*s as f64), _ => None };
            if let (Some(s), Value::Tensor(t)) = (s, &rv) {
                return Ok(Value::Tensor(t.map(|x| -(x - s))));
            }
        }
        let (lv, rv) = match tensor_op(op) {
"""),
])
edit("crates/cjc-runtime/src/tensor.rs", [
    ("            *step = if repeated { 0 } else { self.strides[d - missing] };",
     '            *step = if repeated { 0 } else if planted("stride") { self.strides[self.shape.len() - 1 - (d - missing)] } else { self.strides[d - missing] };'),
    ("        if self.is_contiguous() {\n            let data = self.buffer.borrow_data();\n            return accumulator::binned_sum_f64(&data[..self.len()]);",
     '        if planted("view") {\n            return accumulator::binned_sum_f64(&self.buffer.borrow_data()[..]);\n        }\n'
     "        if self.is_contiguous() {\n            let data = self.buffer.borrow_data();\n            return accumulator::binned_sum_f64(&data[..self.len()]);"),
    ("        let data: &[f64] = if self.is_contiguous() && self.offset == 0 {\n            data_ref = self.buffer.borrow_data();\n            // Trim",
     '        let data: &[f64] = if planted("softview") || self.is_contiguous() && self.offset == 0 {\n            data_ref = self.buffer.borrow_data();\n            // Trim'),
    # Held back: the steps of the view instead of those of the copy (a real bug of Phase 2).
    ("""        let logical_strides = Self::compute_strides(&self.shape);
        let mut result = Vec::with_capacity(out_numel);""",
     """        let logical_strides = if planted("h_axis") && self.offset == 0 { self.strides.to_vec().into() } else { Self::compute_strides(&self.shape) };
        let mut result = Vec::with_capacity(out_numel);"""),
    # The same mistake where programs reach it. Added after the first results, see journal 0073.
    ("""        let logical_strides = Self::compute_strides(&self.shape);
        let axis_len = self.shape[axis];
        let mut result = vec![0.0f64; out_numel];

        // For each output position, sum over""",
     """        let logical_strides = if planted("h_sumaxis") && self.offset == 0 { self.strides.to_vec().into() } else { Self::compute_strides(&self.shape) };
        let axis_len = self.shape[axis];
        let mut result = vec![0.0f64; out_numel];

        // For each output position, sum over"""),
])
edit("crates/cjc-runtime/src/tensor_arith.rs", [
    # Held back: a transposed temporary receives the result.
    ("        && t.is_contiguous()\n", '        && (t.is_contiguous() || planted("h_reuse"))\n'),
])
edit("crates/cjc-runtime/src/tensor_simd.rs", [
    ("        if n >= PARALLEL_THRESHOLD {\n            return simd_binop_parallel(a, b, op);",
     """        if n >= PARALLEL_THRESHOLD {
            if planted("sched_div") && matches!(op, BinOp::Div) && crate::schedule::max_concurrency() == 1 {
                return a.iter().zip(b).map(|(x, y)| x * (1.0 / y)).collect();
            }
            return simd_binop_parallel(a, b, op);"""),
])
edit("crates/cjc-runtime/src/fixed_tree.rs", [
    ("            let bands = crate::schedule::Partition::new(m * n, BAND * n);\n", """            if planted("sched_k") {
                let t = crate::schedule::max_concurrency();
                for w in 0..t { for i in 0..m { for j in 0..n { let mut s = 0.0; for p in (w * k / t)..((w + 1) * k / t) { s += a[i * k + p] * b[p * n + j]; } c[i * n + j] += s; } } }
                return c;
            }
            let next = std::sync::atomic::AtomicUsize::new(0);
            let bands = crate::schedule::Partition::new(m * n, BAND * n);
"""),
    ("                let rows = band.len() / n;\n", """                let rows = band.len() / n;
                let bi = if planted("sched_order") { next.fetch_add(1, std::sync::atomic::Ordering::SeqCst).min((m - rows) / BAND) } else { bi };
"""),
    ("    let isa = Isa::detect();\n", """    if planted("matmul") {
        for i in 0..m { for j in 0..n { for p in 0..k { c[i * n + j] += a[i * k + p] * b[j * k + p]; } } }
        return c;
    }
    if planted("batch") && m > 1 {
        for i in 0..m { for j in 0..n { for p in (0..k).rev() { c[i * n + j] += a[i * k + p] * b[p * n + j]; } } }
        return c;
    }
    let isa = Isa::detect();
"""),
])
