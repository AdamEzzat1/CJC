"""Plant switchable gradient faults (env MUTANT=<id>) in a copy of the tree: plant_mutants.py COPY

Unless the name says `main`, both backward passes get the fault, so they still
agree with each other."""
import sys
R = sys.argv[1] + '/'
SW = '\n#[doc(hidden)]\nfn planted(id: &str) -> bool {\n    static M: std::sync::OnceLock<String> = std::sync::OnceLock::new();\n    M.get_or_init(|| std::env::var("MUTANT").unwrap_or_default()) == id\n}\n'


def edit(p, reps):
    s = open(R + p, encoding='utf-8', newline='').read().replace('\r\n', '\n')
    for a, b, *n in reps:
        assert s.count(a) == (n[0] if n else 1), (p, s.count(a), a)
        s = s.replace(a, b)
    open(R + p, 'w', encoding='utf-8', newline='').write(s + SW)


edit('crates/cjc-ad/src/lib.rs', [
    # The exit criterion: a sign error.
    ('let neg_grad = grad.neg();\n                    accumulate_grad_unbroadcast(&mut grads, b, &neg_grad',
     'let neg_grad = if planted("sign") || planted("sign_main") { grad.clone() } else { grad.neg() };\n                    accumulate_grad_unbroadcast(&mut grads, b, &neg_grad'),
    ('accumulate_grad_unbroadcast(&mut grads, *b, &grad.neg(), self.tensors[*b].shape());',
     'accumulate_grad_unbroadcast(&mut grads, *b, &if planted("sign") { grad.clone() } else { grad.neg() }, self.tensors[*b].shape());'),
    ('a_val.to_vec().iter().map(|&x| -x.det_sin()).collect()',
     'a_val.to_vec().iter().map(|&x| if planted("cos_sign") { x.det_sin() } else { -x.det_sin() }).collect()', 2),
    ('let ln2 = std::f64::consts::LN_2;', 'let ln2 = if planted("log2") { 1.0 } else { std::f64::consts::LN_2 };', 3),
    # The slope of x + 0.044715 x^3 without its factor 3.
    ('c * (1.0 + 3.0 * 0.044715 * x * x)', 'c * (1.0 + if planted("gelu") { 1.0 } else { 3.0 } * 0.044715 * x * x)', 6),
    ('let grad_val = grad.to_vec()[0] / n_elem;', 'let grad_val = grad.to_vec()[0] / if planted("mean") { n_elem - 0.5 } else { n_elem };', 2),
    ('if x >= min && x <= max { 1.0 } else { 0.0 }', 'if x >= min && (x <= max || planted("clamp")) { 1.0 } else { 0.0 }'),
    ('if x >= *min && x <= *max { 1.0 } else { 0.0 }', 'if x >= *min && (x <= *max || planted("clamp")) { 1.0 } else { 0.0 }'),
    # Two gradients for one value: the second replaces the first.
    ('            existing.add_assign_unchecked(grad);',
     '            if planted("fan_out") { *existing = grad.clone(); } else { existing.add_assign_unchecked(grad); }'),
    # The bugs this step fixed, put back.
    ('    let start = index * (size / total);', '    let start = if planted("slot") { 0 } else { index * (size / total) };'),
    ('    let (outer, total, inner) = gather_layout(grad.shape(), axis);',
     '    let (outer, total, inner) = if planted("cat") && grad.shape().len() > 2 { let (o, t, i) = gather_layout(grad.shape(), axis); (1, o * t, i) } else { gather_layout(grad.shape(), axis) };\n    let sizes = &sizes.iter().map(|s| if planted("cat") && grad.shape().len() > 2 { s * gather_layout(grad.shape(), axis).0 } else { *s }).collect::<Vec<_>>()[..];'),
    ('        shape[axis] = size;\n        pieces', '        shape[axis] = if planted("cat") && shape.len() > 2 { size / gather_layout(grad.shape(), axis).0 } else { size };\n        pieces'),
    ('let upstream = grad.to_vec()[0]; // CE produces a scalar',
     'let upstream = if planted("ce") { 1.0 } else { grad.to_vec()[0] }; // CE produces a scalar'),
    ('let upstream = grad.to_vec()[0];\n', 'let upstream = if planted("ce") { 1.0 } else { grad.to_vec()[0] };\n'),
    ('out.extend(s_row.iter().zip(g_row).map(|(&s, &g)| s * (g - dot)));',
     'out.extend(s_row.iter().zip(g_row).map(|(&s, &g)| if crate::planted("softmax") { s * g * (1.0 - s) } else { s * (g - dot) }));'),
    # Broadcast copies: keep one instead of their sum.
    ('        accs[o].add(v);\n        for d in (0..nd).rev() {',
     '        if planted("unbroadcast") { accs[o] = KahanAccumulatorF64::new(); }\n        accs[o].add(v);\n        for d in (0..nd).rev() {'),
    # One part in a million.
    ('a_val.to_vec().iter().map(|&x| n * x.det_powf(n - 1.0)).collect()',
     'a_val.to_vec().iter().map(|&x| n * x.det_powf(n - 1.0) * if planted("pow") { 1.000001 } else { 1.0 }).collect()'),
    ('a_val.to_vec().iter().map(|&x| exp * x.det_powf(exp - 1.0)).collect()',
     'a_val.to_vec().iter().map(|&x| exp * x.det_powf(exp - 1.0) * if planted("pow") { 1.000001 } else { 1.0 }).collect()'),
])
edit('crates/cjc-runtime/src/tensor.rs', [
    ('        if !self.is_contiguous() || !other.is_contiguous() {\n            // A view',
     '        if !planted("view") && (!self.is_contiguous() || !other.is_contiguous()) {\n            // A view'),
])
