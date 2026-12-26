"""Plant mistakes in register code's handling of `let`: python mistakes.py COPY"""
import subprocess,sys,os
R=sys.argv[1]; p=R+"/crates/cjc-mir/src/regcode.rs"; exe=os.environ["CARGO_TARGET_DIR"]+"/release/cjc-difffuzz.exe"
src=open(p,encoding="utf8",newline="").read(); s=src.replace("\r\n","\n")
a="            MirStmt::Let { init, slot, .. } => {\n"; assert s.count(a)==1
def run(*c): return subprocess.run(c,cwd=R,capture_output=True,text=True,encoding="utf8",errors="replace")
try:
    for label in ("Arena","Rc","Stack"):
        open(p,"w",encoding="utf8",newline="").write(s.replace(a,"            MirStmt::Let { init, slot, alloc_hint, .. } => {\n                if matches!(alloc_hint, Some(crate::AllocHint::%s)) { return None; }\n"%label))
        t=run("cargo","test","--offline","--release","-p","cjc-lang","--test","regcode","--no-fail-fast"); o=t.stdout+t.stderr; assert "test result" in o,o[-800:]
        f=[l.split()[1] for l in o.splitlines() if l.startswith("test ") and l.endswith("FAILED")]
        b=run("cargo","build","--offline","--release","-p","cjc-difffuzz"); assert b.returncode==0,b.stderr[-800:]
        z=run(exe,"numeric","--count","300")
        print(f"refuse a function with the label {label}: tests {'CAUGHT by '+', '.join(f) if f else 'missed'}; fuzzer {'CAUGHT' if z.returncode==1 else 'missed'}: {z.stdout.splitlines()[0]}",flush=True)
finally: open(p,"w",encoding="utf8",newline="").write(src)
