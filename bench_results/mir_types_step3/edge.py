import subprocess,sys,os,concurrent.futures as cf
old,new,d=sys.argv[1:4]
P={
"alias":"fn f(a: Any) -> Any { let b = a; b = array_push(b, 1); b = array_push(b, 2); return [a, b]; }\nlet x = [9]; print(f(x)); print(x);",
"self_push":"fn f() -> Any { let a = [1]; a = array_push(a, a); a = array_push(a, len(a)); return a; }\nprint(f());",
"push_other":"fn f() -> Any { let a = [1]; let b = array_push(a, 2); a = array_push(b, 3); return [a, b]; }\nprint(f());",
"push_err":"fn f(a: Any) -> Any { a = array_push(a, 1); return a; }\nprint(f(3));",
"order":"fn g(s: String) -> i64 { print(s); return len(s); }\nfn f(a: Any) -> Any { return a[g(\"i\")] + a[g(\"jj\")] * g(\"kkk\"); }\nprint(f([1, 2, 3]));",
"order_assign":"fn f(a: Any) -> Any { let x = a[0]; let y = x + (if true { x = 5; x } else { 0 }) + x; return y; }\nprint(f([1]));",
"oob":"fn f(a: Any, i: i64) -> Any { print(\"before\"); return a[i]; }\nprint(f([1,2], 1)); f([1,2], 2);",
"neg":"fn f(a: Any, i: i64) -> Any { return a[i]; }\nf([1,2], -1);",
"tneg":"fn f(a: Any, i: i64) -> Any { return a[i]; }\nprint(f(Tensor.ones([3]), 2)); f(Tensor.ones([3]), -1);",
"t2d":"fn f(a: Any) -> Any { return a[0]; }\nf(Tensor.ones([2, 2]));",
"multi":"fn f(a: Any) -> Any { return a[1, 1] + a[0, 1]; }\nprint(f(Tensor.ones([2, 2]))); f([1]);",
"multi_oob":"fn f(a: Any) -> Any { return a[1, 2]; }\nf(Tensor.ones([2, 2]));",
"badindex":"fn f(a: Any, i: Any) -> Any { return a[i]; }\nf([1], 1.0);",
"badobj":"fn f(a: Any, i: Any) -> Any { return a[i]; }\nf(\"abc\", 1);",
"na_cond":"fn f(x: Any) -> Any { if x < 1 { return 1; } return 2; }\nprint(f(0)); f(NA);",
"na_while":"fn f(x: Any) -> Any { while x < 1 { x = x + 1; } return x; }\nprint(f(-3)); f(NA);",
"na_eq":"fn f(x: Any) -> Any { return [x == 1, x != 1, x + 1, -1.0 * x]; }\nprint(f(NA)); print(f(1)); print(f(2.5));",
"wrong_arg":"fn f(x: i64, a: Any) -> Any { return a[0] + x; }\nprint(f(1.5, [2])); print(f(1, [2])); f(\"s\", [2]);",
"arity":"fn f(x: i64, a: Any) -> Any { return a[0] + x; }\nf(1);",
"str":"fn f(s: Any) -> Any { let r = \"\"; let i = 0; while i < 3 { r = r + s; i = i + 1; } return r; }\nprint(f(\"ab\")); f(1);",
"div0":"fn f(a: Any) -> Any { return a[0] / a[1]; }\nprint(f([1, 2])); print(f([1.0, 0.0])); f([1, 0]);",
"mod0":"fn f(a: Any) -> Any { return a[0] % a[1]; }\nf([1, 0]);",
"deep":"fn f(a: Any, n: i64) -> Any { if n == 0 { return a[0]; } return 1 + f(a, n - 1); }\nprint(f([5], 9000));",
"too_deep":"fn f(a: Any, n: i64) -> Any { return 1 + f(a, n + 1); }\nf([5], 0);",
"tail":"fn f(a: Any, n: i64) -> Any { if n == 0 { return a; } return f(array_push(a, n), n - 1); }\nprint(len(f([], 3000)));\nfn g(a: Any, n: i64) -> Any { if n == 0 { a[0] } else { g(a, n - 1) } }\nprint(g([7], 200000));",
"mutual":"fn e(a: Any, n: i64) -> Any { if n == 0 { return a[0]; } return o(a, n - 1); }\nfn o(a: Any, n: i64) -> Any { if n == 0 { return a[1]; } return e(a, n - 1); }\nprint(e([1, 2], 100001));",
"void":"fn f(a: Any) -> Any { if a[0] > 1 { 5 } }\nprint(f([2])); print(f([0]));\nfn g(a: Any) { print(a); }\nprint(g([1]));",
"void_let":"fn h(c: bool) -> Any { if c { 1 } }\nfn f(a: Any) -> Any { let r = h(a[0]); return r; }\nprint(f([true])); print(f([false])); ",
"nested":"fn f(m: Any) -> Any { let s = 0.0; let i = 0; while i < len(m) { let r = m[i]; let j = 0; while j < len(r) { s = s + r[j]; j = j + 1; } i = i + 1; } return s; }\nprint(f([[1.5, 2.0], [3], []]));",
"breaks":"fn f(a: Any) -> Any { let i = 0; let s = 0; while true { i = i + 1; if i > len(a) { break; } if a[i - 1] % 2 == 0 { continue; } s = s + a[i - 1]; } return s; }\nprint(f([1, 2, 3, 4, 5]));",
"shadow":"fn tanh(x: f64) -> f64 { return x + 1.0; }\nfn len(a: Any) -> Any { return \"mine\"; }\nfn f(a: Any) -> Any { return [tanh(a[0]), len(a)]; }\nprint(f([0.5]));",
"global_fn":"let h = |x: i64| x * 3;\nfn f(a: Any) -> Any { return h(a[0]); }\nprint(f([2]));",
"tensor":"fn f(a: Any, b: Tensor) -> Any { let c = a * b + a; let d = c; c = c - 1.0; return [c, d, -c, b]; }\nprint(f(Tensor.ones([2]), Tensor.from_vec([2.0, 3.0], [2])));",
"tensor_err":"fn f(a: Any, b: Tensor) -> Any { return a + b; }\nf(Tensor.ones([2]), Tensor.ones([3]));",
"map":"fn f(m: Any) -> Any { let k = m; Map.insert(k, \"a\", 1); return Map.get(m, \"a\"); }\nlet m = Map.new(); print(f(m));",
"reassign_param":"fn f(x: i64, a: Any) -> Any { x = a[0]; return x; }\nprint(f(1, [\"now a string\"]));",
"builtin_err":"fn f(a: Any) -> Any { return tanh(a[0]); }\nprint(f([1])); f([\"x\"]);",
"builtin_arity":"fn f(a: Any) -> Any { return max(a[0]); }\nf([1]);",
"nan":"fn f(a: Any) -> Any { return [a[0] < a[1], a[0] >= a[1], a[0] == a[0], min(a[0], a[1]), max(a[0], a[1])]; }\nprint(f([0.0 / 0.0, 1.0])); print(f([-0.0, 0.0]));",
"undefined":"fn f(a: Any) -> Any { return nosuch(a[0]); }\nf([1]);",
"argassign":"fn g(a: Any, b: Any) -> Any { return [a, b]; }\nfn f(a: Any) -> Any { let x = a[0]; return g(x, if true { x = 2; x } else { 3 }); }\nprint(f([1]));",
"traced":"@trace\nfn f(a: Any) -> Any { return g(a, 2); }\nfn g(a: Any, n: i64) -> Any { return a[0] + n; }\nprint(f([1]));",
"memo":"@memoize\nfn f(a: Any) -> Any { return g(a, 2); }\nfn g(a: Any, n: i64) -> Any { print(\"g\"); return a[0] + n; }\nprint(f([1])); print(f([1]));",
"push_assign":"fn f() -> Any { let a = [1]; a = array_push(a, if true { a = [7, 8]; 5 } else { 6 }); return a; }\nprint(f());",
"rng":"fn f(n: i64) -> Any { let a = Tensor.randn([n]); let b = Tensor.randn([n]); return a[0] + b[n - 1]; }\nprint(f(4)); print(f(4));",
}
def run(e,f,**env):
    p=subprocess.run([e,"run","--mir-opt",f],capture_output=True,text=True,errors="replace",timeout=60,stdin=subprocess.DEVNULL,env=dict(os.environ,**env)); return p.returncode,p.stdout,p.stderr
def go(k):
    f=f"{d}/{k}.cjcl"; open(f,"w",newline="\n").write(P[k]+"\n")
    a,b=run(old,f),run(new,f); m=[l for l in run(new,f,CJC_SHOW_MIXED="1")[2].split("\n") if l.startswith("raw")]
    return k,a==b,a,b,m[0][:90] if m else "?"
bad=0
with cf.ThreadPoolExecutor(4) as ex:
    for k,ok,a,b,m in ex.map(go,P):
        last=(a[2].strip().split("\n")[-1] or a[1].strip().split("\n")[-1])[:80]
        print("ok  " if ok else "DIFF",k.ljust(15),m.ljust(62),last)
        if not ok: bad+=1; print("   old",a,"\n   new",b)
print(len(P),"cases,",bad,"differ")
