import re,subprocess,sys,os,glob,random
from concurrent.futures import ThreadPoolExecutor
T=sys.argv[1]; C=T+"/ab/d2l.exe"; M=T+"/mlib"
rows=[l.rstrip("\n").split(" ; ") for l in open("tests/refs/bastion.txt")]
sw={" + ":" - "," - ":" + "," * ":" / "," / ":" * "," < ":" <= "," > ":" >= "," <= ":" < "," >= ":" > "," == ":" != "}
muts=[]; src={}
for f in sorted(glob.glob("lib/bastion/*.cjcl")):
    m=os.path.basename(f)[:-5]
    if m!="dist": continue
    s=src[m]=open(f,encoding="utf8").read(); fn=None; pos=0
    for ln in s.split("\n"):
        g=re.match(r"pub fn (\w+)",ln)
        if g: fn=g[1]
        elif fn and not ln.strip().startswith("//"):
            for x in re.finditer(r" (?:\+|-|\*|/|<=|>=|==|<|>) |\d+\.\d+|(?<![\w.])\d+(?![\w.])",ln):
                t=x[0]; n=sw.get(t) or (repr(float(t)*1.01+0.01) if "." in t else str(int(t)+1))
                a=pos+x.start(); muts.append((m,fn,s[:a]+n+s[a+len(t):],ln.strip(),t,n))
        pos+=len(ln)+1
def ok(out,r):
    try: g=[float(v) for v in re.split(r"[\[\], \n]+",out.strip()) if v]
    except ValueError: return False
    w=[float(v) for v in r[2].split(",")]
    return len(g)==len(w) and all(a==b or (a!=a and b!=b) or abs(a-b)<=float(r[3].split()[0])*max(0 if "rel" in r[3] else 1,abs(b)) for a,b in zip(g,w))
def one(k):
    i,(m,fn,t,ln,a,b)=k; d=f"{M}/{i}"; os.makedirs(d+"/bastion",exist_ok=True); open(f"{d}/bastion/{m}.cjcl","w").write(t)
    for r in rows:
        f=r[1].split("(")[0]
        if r[0]!=m: continue
        open(d+"/t.cjcl","w").write(f"import bastion.{m}\nprint({r[1]});\n")
        try: p=subprocess.run([C,"run","--multi-file",d+"/t.cjcl"],capture_output=True,text=True,timeout=4)
        except subprocess.TimeoutExpired: return True
        if p.returncode or ok(p.stdout,r)==False: return True
    return False
random.seed(1)
with ThreadPoolExecutor(6) as P: res=list(P.map(one,enumerate(muts)))
print(len(muts),"mutants, caught",sum(res))
for (m,fn,t,ln,a,b),r in zip(muts,res):
    if not r: print(f"{fn}: {ln}  [{a.strip()} -> {b.strip()}]")
