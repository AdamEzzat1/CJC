# old library (all pub) against new library, same calls, printed bits compared
import subprocess,sys,random,collections,re
from concurrent.futures import ThreadPoolExecutor
T=sys.argv[1]; C=T+"/ab/d2l.exe"; random.seed(11)
sp=["0.0","-0.0","(0.0/0.0)","(1.0/0.0)","1e300","-1e300","1e-310","1e8"]
def num(e): return random.choice(sp) if e and random.random()<.3 else repr(round(random.uniform(-50,50),random.choice([1,14])))
def arr(n,e): return "["+", ".join(num(e) for _ in range(n))+"]"
def args(sig,e):
    n=random.choice([1,2,3,8,20]) if e else random.randint(6,25); o=[]
    for p in sig.split(","):
        a,t=[q.strip() for q in p.split(":")]
        if t=="Any": o.append(arr(n,e))
        elif t=="i64": o.append(str({"b":20,"seed":random.randint(0,99)}.get(a,random.randint(1,4))))
        else: o.append(repr({"trim":.1,"lo_frac":.1,"hi_frac":.2,"conf":.9,"q":random.random(),"tol":1e-9,"d":random.random(),"thresh":.01}.get(a,round(random.uniform(.1,5),3))) if not e or random.random()<.7 else num(1))
    return ", ".join(o)
sigs=[]
import glob,os
for f in sorted(glob.glob(T+"/bas/new/bastion/*.cjcl")):
    for m in re.finditer(r"^pub fn (\w+)\((.*?)\)",open(f).read(),re.M): sigs.append((os.path.basename(f)[:-5],m[1],m[2]))
jobs=[(m,f,f"{f}({args(s,e)})",e) for m,f,s in sigs for e in (0,1) for _ in range(20)]
def one(k):
    i,(m,f,c,e)=k; r=[]
    for d in ("old","new"):
        p=f"{T}/bas/{d}/j{i}.cjcl"; open(p,"w").write(f"import bastion.{m}\nprint({c});\n")
        q=subprocess.run([C,"run","--multi-file",p],capture_output=True,text=True); os.remove(p)
        r.append(q.stdout if q.returncode==0 else "E:"+q.stderr.replace(f"j{i}","").replace(m+"::","")[:200])
    return f,e,r[0]==r[1],c,r
cn=collections.defaultdict(lambda:[0,0,0]); ex={}
with ThreadPoolExecutor(8) as P:
    for f,e,same,c,r in P.map(one,enumerate(jobs)):
        cn[f][2]+=r[1].startswith("E:")
        if not same: cn[f][e]+=1; ex.setdefault(f,(c[:110],r[0][:150],r[1][:150]))
print(len(jobs),"calls,",len(sigs),"functions; errors on the new side:",sum(v[2] for v in cn.values()))
for f,v in cn.items():
    if v[0]+v[1]: print(f,"normal",v[0],"edge",v[1],*ex[f],sep="\n   ")
    elif v[2]>10: print(f,"mostly errors",v[2])
