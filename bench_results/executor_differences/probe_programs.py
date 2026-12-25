V={'int':'7','flt':'2.5','bool':'true','str':'"ab"','arr':'[1, 2]','tup':'(1, 2)','na':'NA','ten':'Tensor.from_vec([1.0, 2.0], [2])','ten0':'Tensor.from_vec([1.0, 2.0, 3.0], [3])','f16':'f64_to_f16(1.5)','cx':'Complex(1.0, 2.0)','st':'P { x: 1 }','big':'9223372036854775807','zero':'0','neg':'-7'}
H='struct P { x: i64 }\nfn f(n: i64) -> i64 { print("f", n); n }\nfn g(n: i64) -> i64 { print("g", n); n + 1 }\n'
O={'add':'+','sub':'-','mul':'*','div':'/','mod':'%','pow':'**','and':'&','or':'|','xor':'^','shl':'<<','shr':'>>'}
for a in V:
  for b in V:
    # all operators of one pair: one file per operator, compound and plain
    for o in O:
      open(f'c_{a}_{b}_{o}.cjcl','w').write(H+f'let mut a = {V[a]};\nlet b = {V[b]};\na {O[o]}= b;\nprint(a);\n')
S={
'idx_order':'let mut a = [1, 2, 3];\na[f(1)] += g(5);\nprint(a);',
'idx_assign_order':'let mut a = [1, 2, 3];\na[f(1)] = g(5);\nprint(a);',
'idx_ten':'let mut a = [Tensor.from_vec([1.0], [1])];\na[0] += 2;\nprint(a);',
'fld_ten':'struct Q { t: Any }\nlet mut q = Q { t: Tensor.from_vec([1.0], [1]) };\nq.t += 2;\nprint(q.t);',
'fld_int':'let mut p = P { x: 1 };\np.x += g(5);\nprint(p.x);',
'rhs_writes':'let mut a = 1;\na += { a = 10; 3 };\nprint(a);',
'rhs_writes_ten':'let mut t = Tensor.from_vec([1.0], [1]);\nt += { t = Tensor.from_vec([5.0], [1]); 3 };\nprint(t);',
'alias':'let mut t = Tensor.from_vec([1.0], [1]);\nlet u = t;\nt += 2;\nprint(t, u);',
'in_fn':'fn h(t0: Any) -> Any { let mut t = t0; t += 2; t *= 3; t }\nlet t = Tensor.from_vec([1.0], [1]);\nprint(h(t), t);',
'immut':'let t = Tensor.from_vec([1.0], [1]);\nt += 2;\nprint(t);',
'err_keeps':'fn main() { let mut a = "x"; a += 1; print(a); }',
'ret_if':'if true { return g(1); }\nprint("b");','ret_plain_if':'if true { return 5; }\nprint("b");','ret_void_if':'if true { return; }\nprint("b");',
'ret_while':'let mut i = 0;\nwhile true { return g(i); }','ret_for':'for i in 0..3 { return g(i); }','ret_nested':'if true { if true { return g(g(1)); } }',
'ret_builtin':'if true { return abs(-1); }','ret_match':'match 1 { 1 => { return g(1); }, _ => { 0 } };\nprint("b");',
'ret_let':'let x = if true { return g(1); } else { 2 };\nprint(x);','ret_let_match':'let x = match 1 { 1 => { return g(1); }, _ => 0 };\nprint(x);',
'ret_arg':'print(if true { return g(1); } else { 2 });','ret_main':'fn main() { print("main"); }\nif true { return g(1); }',
'ret_err':'fn e(n: i64) -> i64 { n / 0 }\nif true { return e(1); }','ret_deep':'fn d(n: i64) -> i64 { if n == 0 { 0 } else { 1 + d(n - 1) } }\nif true { return d(20000); }',
'ret_tailloop':'fn d(n: i64) -> i64 { if n == 0 { print("end"); 0 } else { d(n - 1) } }\nif true { return d(20000); }',
'ret_closure':'let h = |x: i64| x + 1;\nif true { return h(1); }','ret_memo':'@memoize\nfn m(n: i64) -> i64 { print("m"); n }\nif true { return m(1); }',
'fn_arg_ret':'fn k() -> i64 { print(if true { return g(1); } else { 2 }); 9 }\nprint(k());','fn_let_ret':'fn k() -> i64 { let x = if true { return g(1); } else { 2 }; print("no"); x }\nprint(k());',
'const_ret':'const C: i64 = if true { return g(1); } else { 2 };\nprint(C);','lam_ret':'let h = |x: i64| { return g(x); };\nprint(h(1));',
'try_top':'fn k() -> Any { Err("bad") }\nlet x = k()?;\nprint(x);','brk':'break;','brk_if':'if true { break; }','cont_if':'if true { continue; }','brk_fn':'fn k() { break; }\nk();','brk_fn_loop':'fn k() { break; }\nwhile true { k(); print("x"); break; }',
}
for k,s in S.items(): open(f's_{k}.cjcl','w').write(H+s+'\n')
