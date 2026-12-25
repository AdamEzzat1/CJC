// What a simple x86-64 encoder would emit for the register code of three programs, by hand.
use std::{arch::global_asm, hint::black_box, time::Instant};
global_asm!(r#"
.p2align 5
s4_loop_regs:
    xor eax, eax
    movq xmm0, rax
    movq xmm1, rax
2:  cmp rax, rdi
    setl cl
    movzx ecx, cl
    test ecx, ecx
    jz 3f
    movabs rcx, 0x3fe0000000000000
    movq xmm2, rcx
    movapd xmm3, xmm1
    mulsd xmm3, xmm2
    addsd xmm0, xmm3
    movabs rcx, 0x3ff0000000000000
    movq xmm2, rcx
    addsd xmm1, xmm2
    mov ecx, 1
    add rax, rcx
    jmp 2b
3:  ret

.p2align 5
s4_loop_slots:
    sub rsp, 56
    mov [rsp], rdi
    xor eax, eax
    mov [rsp+8], rax
    mov [rsp+16], rax
    mov [rsp+24], rax
2:  mov rax, [rsp+24]
    cmp rax, [rsp]
    setl al
    movzx eax, al
    mov [rsp+32], rax
    cmp qword ptr [rsp+32], 0
    je 3f
    movabs rax, 0x3fe0000000000000
    mov [rsp+32], rax
    movsd xmm0, [rsp+16]
    mulsd xmm0, [rsp+32]
    movsd [rsp+32], xmm0
    movsd xmm0, [rsp+8]
    addsd xmm0, [rsp+32]
    movsd [rsp+8], xmm0
    movabs rax, 0x3ff0000000000000
    mov [rsp+32], rax
    movsd xmm0, [rsp+16]
    addsd xmm0, [rsp+32]
    movsd [rsp+16], xmm0
    mov eax, 1
    mov [rsp+32], rax
    mov rax, [rsp+24]
    add rax, [rsp+32]
    mov [rsp+24], rax
    jmp 2b
3:  movsd xmm0, [rsp+8]
    add rsp, 56
    ret

// r11 counts the calls
.p2align 5
s4_fib_regs:
    xor r11d, r11d
4:  mov ecx, 2
    cmp rdi, rcx
    setl cl
    movzx ecx, cl
    test ecx, ecx
    jz 5f
    mov rax, rdi
    ret
5:  mov ecx, 1
    mov rdx, rdi
    sub rdx, rcx
    cmp r11, 10000
    jae 9f
    inc r11
    push rdi
    mov rdi, rdx
    call 4b
    pop rdi
    dec r11
    mov rcx, rax
    mov edx, 2
    sub rdi, rdx
    cmp r11, 10000
    jae 9f
    inc r11
    push rcx
    call 4b
    pop rcx
    dec r11
    add rax, rcx
    ret
9:  ud2

.p2align 5
s4_fib_slots:
    xor r11d, r11d
4:  sub rsp, 24
    mov [rsp], rdi
    mov eax, 2
    mov [rsp+8], rax
    mov rax, [rsp]
    cmp rax, [rsp+8]
    setl al
    movzx eax, al
    mov [rsp+8], rax
    cmp qword ptr [rsp+8], 0
    je 5f
    mov rax, [rsp]
    add rsp, 24
    ret
5:  mov eax, 1
    mov [rsp+8], rax
    mov rax, [rsp]
    sub rax, [rsp+8]
    mov [rsp+8], rax
    cmp r11, 10000
    jae 9f
    inc r11
    mov rdi, [rsp+8]
    call 4b
    dec r11
    mov [rsp+8], rax
    mov eax, 2
    mov [rsp+16], rax
    mov rax, [rsp]
    sub rax, [rsp+16]
    mov [rsp], rax
    cmp r11, 10000
    jae 9f
    inc r11
    mov rdi, [rsp]
    call 4b
    dec r11
    mov [rsp], rax
    mov rax, [rsp+8]
    add rax, [rsp]
    mov [rsp], rax
    add rsp, 24
    ret
9:  ud2

.p2align 5
s4_len_regs:
    mov r8, rdi
    xor r9d, r9d
2:  mov ecx, 1
    cmp r8, rcx
    setne cl
    movzx ecx, cl
    test ecx, ecx
    jz 8f
    mov ecx, 2
    test rcx, rcx
    jz 9f
    cmp rcx, -1
    je 9f
    mov rax, r8
    cqo
    idiv rcx
    mov rcx, rdx
    xor r10d, r10d
    cmp rcx, r10
    sete cl
    movzx ecx, cl
    test ecx, ecx
    jz 5f
    mov ecx, 2
    test rcx, rcx
    jz 9f
    cmp rcx, -1
    je 9f
    mov rax, r8
    cqo
    idiv rcx
    mov r8, rax
    jmp 6f
5:  mov ecx, 3
    imul rcx, r8
    mov r10d, 1
    lea r8, [rcx + r10]
6:  mov ecx, 1
    add r9, rcx
    jmp 2b
8:  mov rax, r9
    ret
9:  ud2

.p2align 5
s4_len_slots:
    sub rsp, 40
    mov [rsp], rdi
    xor eax, eax
    mov [rsp+8], rax
2:  mov eax, 1
    mov [rsp+16], rax
    mov rax, [rsp]
    cmp rax, [rsp+16]
    setne al
    movzx eax, al
    mov [rsp+16], rax
    cmp qword ptr [rsp+16], 0
    je 8f
    mov eax, 2
    mov [rsp+16], rax
    mov rcx, [rsp+16]
    test rcx, rcx
    jz 9f
    cmp rcx, -1
    je 9f
    mov rax, [rsp]
    cqo
    idiv rcx
    mov [rsp+16], rdx
    xor eax, eax
    mov [rsp+24], rax
    mov rax, [rsp+16]
    cmp rax, [rsp+24]
    sete al
    movzx eax, al
    mov [rsp+16], rax
    cmp qword ptr [rsp+16], 0
    je 5f
    mov eax, 2
    mov [rsp+16], rax
    mov rcx, [rsp+16]
    test rcx, rcx
    jz 9f
    cmp rcx, -1
    je 9f
    mov rax, [rsp]
    cqo
    idiv rcx
    mov [rsp], rax
    jmp 6f
5:  mov eax, 3
    mov [rsp+16], rax
    imul rax, [rsp]
    mov [rsp+16], rax
    mov eax, 1
    mov [rsp+24], rax
    mov rax, [rsp+16]
    add rax, [rsp+24]
    mov [rsp], rax
6:  mov eax, 1
    mov [rsp+16], rax
    mov rax, [rsp+8]
    add rax, [rsp+16]
    mov [rsp+8], rax
    jmp 2b
8:  mov rax, [rsp+8]
    add rsp, 40
    ret
9:  ud2
.globl s4_loop_regs
.globl s4_loop_slots
.globl s4_fib_regs
.globl s4_fib_slots
.globl s4_len_regs
.globl s4_len_slots
"#);
extern "sysv64" {
    fn s4_loop_regs(n: i64) -> f64; fn s4_loop_slots(n: i64) -> f64;
    fn s4_fib_regs(n: i64) -> i64; fn s4_fib_slots(n: i64) -> i64;
    fn s4_len_regs(n: i64) -> i64; fn s4_len_slots(n: i64) -> i64;
}
#[inline(never)] fn r_loop(n: i64) -> f64 { let (mut s, mut x, mut i) = (0.0, 0.0, 0); while i < n { s += x * 0.5; x += 1.0; i += 1; } s }
#[inline(never)] fn r_fib(n: i64) -> i64 { if n < 2 { n } else { r_fib(n - 1) + r_fib(n - 2) } }
#[inline(never)] fn r_len(n: i64) -> i64 { let (mut x, mut c) = (n, 0i64); while x != 1 { x = if x % 2 == 0 { x / 2 } else { 3 * x + 1 }; c += 1; } c }
fn med(mut v: Vec<f64>) -> f64 { v.sort_by(f64::total_cmp); v[v.len() / 2] }
fn main() { cjc_runtime::call_stack::with_deep_stack(|| {
    let all = |f: &dyn Fn(i64) -> i64| (1..5000).map(f).sum::<i64>() as u64;
    type Run<'a> = Box<dyn Fn() -> u64 + 'a>;
    let cjc = |src: &str, on: bool| -> Run {
        let mir = cjc_mir::optimize::optimize_program(&cjc_mir_exec::lower_to_mir(&cjc_parser::parse_source(src).0));
        Box::new(move || { let mut e = cjc_mir_exec::MirExecutor::new(1); e.set_register_code(on);
            match e.exec(&mir).unwrap() { cjc_runtime::Value::Int(v) => v as u64, cjc_runtime::Value::Float(v) => v.to_bits(), _ => panic!() } })
    };
    let l = "fn f(n: i64) -> f64 { let mut s = 0.0; let mut x = 0.0; let mut i = 0; while i < n { s = s + x * 0.5; x = x + 1.0; i = i + 1; } s } fn main() -> f64 { f(1000000) }";
    let f = "fn fib(n: i64) -> i64 { if n < 2 { n } else { fib(n - 1) + fib(n - 2) } } fn main() -> i64 { fib(25) }";
    let c = "fn len(n: i64) -> i64 { let mut x = n; let mut c = 0; while x != 1 { x = if x % 2 == 0 { x / 2 } else { 3 * x + 1 }; c = c + 1; } c } fn main() -> i64 { let mut s = 0; let mut i = 1; while i < 5000 { s = s + len(i); i = i + 1; } s }";
    let cases: Vec<(&str, Vec<Run>)> = vec![
        ("loop 1e6", vec![Box::new(|| r_loop(black_box(1000000)).to_bits()), Box::new(|| r_loop(black_box(1000000)).to_bits()), Box::new(|| unsafe { s4_loop_regs(black_box(1000000)).to_bits() }), Box::new(|| unsafe { s4_loop_slots(black_box(1000000)).to_bits() }), cjc(l, true), cjc(l, false)]),
        ("fib 25", vec![Box::new(|| r_fib(black_box(25)) as u64), Box::new(|| r_fib(black_box(25)) as u64), Box::new(|| unsafe { s4_fib_regs(black_box(25)) as u64 }), Box::new(|| unsafe { s4_fib_slots(black_box(25)) as u64 }), cjc(f, true), cjc(f, false)]),
        ("collatz", vec![Box::new(|| all(&|n| r_len(black_box(n)))), Box::new(|| all(&|n| r_len(black_box(n)))), Box::new(|| all(&|n| unsafe { s4_len_regs(black_box(n)) })), Box::new(|| all(&|n| unsafe { s4_len_slots(black_box(n)) })), cjc(c, true), cjc(c, false)]),
    ];
    let names = ["rust", "rust again", "asm registers", "asm slots", "register code", "interpreter"];
    for (name, v) in &cases {
        let want = v[0]();
        let mut t = vec![vec![]; 6];
        for round in 0..31 { let mut r = [0.0; 6];
            for k in 0..6 { let k = (k + round) % 6; if k == 5 && round % 4 != 0 { continue }
                let s = Instant::now(); let got = black_box(v[k]()); r[k] = s.elapsed().as_secs_f64(); assert_eq!(got, want, "{name} {}", names[k]); }
            for k in 0..6 { if r[k] > 0.0 { t[k].push((r[k], r[k] / r[0], r[4] / r[k])); } } }
        for k in 0..6 { let c = |i: usize| med(t[k].iter().map(|x| [x.0, x.1, x.2][i]).collect());
            println!("{name:9} {:14} {:9.3} ms  x rust {:7.2}  faster than register code {:6.2}", names[k], c(0) * 1e3, c(1), c(2)); }
    }
})}
