use std::time::Instant;
fn hash(s: &str) -> u64 { s.bytes().fold(0xcbf29ce484222325, |h, b| (h ^ b as u64).wrapping_mul(0x100000001b3)) }

const CASES: &[(&str, &str)] = &[
  // one hoistable float division, used once: the plain cost of not hoisting
  ("float_div", "fn f(n: i64, x: f64, y: f64) -> f64 { let mut i = 0; let mut s = 0.0; while i < n { let q = x / y; s = s + q; i = i + 1; } s }\nprint(f(400000, 3.0, 7.0));\n"),
  // the same, in a loop that does some more work
  ("float_div_body", "fn f(n: i64, x: f64, y: f64) -> f64 { let mut i = 0; let mut s = 0.0; while i < n { let q = x / y; let a = s * 0.5 + q; let b = a * a - q * 0.25; s = sqrt(abs(b) + 1.0) + q; i = i + 1; } s }\nprint(f(200000, 3.0, 7.0));\n"),
  // unused division
  ("float_div_unused", "fn f(n: i64, x: f64, y: f64) -> f64 { let mut i = 0; let mut s = 0.0; while i < n { let q = x / y; s = s + x; i = i + 1; } s }\nprint(f(400000, 3.0, 7.0));\n"),
  // the worst kind: a whole tensor divided by a variable each time round
  ("tensor_div", "fn f(n: i64, t: Tensor, y: f64) -> f64 { let mut i = 0; let mut s = 0.0; while i < n { let q = t / y; s = s + q.get([1]); i = i + 1; } s }\nprint(f(4000, Tensor.ones([4096]), 7.0));\n"),
  // controls: a safe divisor, and no division
  ("control_literal", "fn f(n: i64, x: f64, y: f64) -> f64 { let mut i = 0; let mut s = 0.0; while i < n { let q = x / 7.0; s = s + q; i = i + 1; } s }\nprint(f(400000, 3.0, 7.0));\n"),
  ("control_mul", "fn f(n: i64, x: f64, y: f64) -> f64 { let mut i = 0; let mut s = 0.0; while i < n { let q = x * y; s = s + q; i = i + 1; } s }\nprint(f(400000, 3.0, 7.0));\n"),
];

fn lower(p: &cjc_ast::Program) -> cjc_mir::MirProgram {
    cjc_mir::HirToMir::new().lower_program(&cjc_hir::AstLowering::new().lower_program(p))
}

fn main() {
    std::thread::Builder::new().stack_size(512 << 20).spawn(real).unwrap().join().unwrap();
}
fn real() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    if a[0] == "dump" {
        // file list in a[1]; per file: hash of the MIR after the full default sequence, divisions, functions changed
        for f in std::fs::read_to_string(&a[1]).unwrap().lines() {
            let Ok(src) = std::fs::read_to_string(f) else { println!("{f}\tunreadable"); continue };
            let (p, d) = cjc_parser::parse_source(&src);
            if d.has_errors() { println!("{f}\tparse-error"); continue }
            let mir = lower(&p);
            let o = cjc_mir::optimize::optimize_program(&cjc_mir::monomorph::monomorphize_program(&mir).0);
            let plan = cjc_cana::recommend_pass_plan(&mir).1;
            let c = cjc_mir::optimize::optimize_program_with_plan(&mir, &plan);
            for g in &o.functions { println!("{f}\t{}\tdefault\t{:x}", g.name, hash(&format!("{:?}", g.body))); }
            for g in &c.functions { println!("{f}\t{}\tcana\t{:x}", g.name, hash(&format!("{:?}", g.body))); }
        }
        return;
    }
    let src = match CASES.iter().find(|c| c.0 == a[0]) { Some(c) => c.1.to_string(), None => std::fs::read_to_string(&a[0]).unwrap() };
    let mode = a.get(1).map(|s| s.as_str()).unwrap_or("mono");
    let batches: usize = a.get(2).map_or(7, |s| s.parse().unwrap());
    let (p, _) = cjc_parser::parse_source(&src);
    let run = || match mode {
        "mono" => cjc_mir_exec::run_program_monomorphized_with_executor(&p, 42),
        "opt" => cjc_mir_exec::run_program_optimized_with_executor(&p, 42),
        "plain" => cjc_mir_exec::run_program_with_executor(&p, 42),
        _ => panic!("mode"),
    }.unwrap().1.output.join("\n");
    let mut t = vec![]; let mut out = String::new();
    for _ in 0..batches { let s = Instant::now(); out = run(); t.push(s.elapsed().as_secs_f64()); }
    t.sort_by(f64::total_cmp);
    println!("{:e} {:016x}", t[t.len() / 2], hash(&out));
}
