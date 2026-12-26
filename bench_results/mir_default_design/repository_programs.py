import subprocess,sys,os,re,concurrent.futures as cf,collections
T=sys.argv[1]; root=T+"/ab/s2"; exe=T+"/recfast/release/bothx.exe"
al=[f for f in subprocess.run(["git","ls-files","*.cjcl"],cwd=root,capture_output=True,text=True).stdout.split("\n") if f]
slow=[f for f in al if "physics_ml/pinn" in f]; fz=[f for f in al if "difffuzz" in f and f not in slow]; print("all",len(al),"slow pinn",len(slow),"difffuzz",len(fz))
fs=fz+[f for f in al if f not in slow and f not in fz]
os.makedirs(T+"/repo_out",exist_ok=True)
def go(a):
    i,f=a; o=f"{T}/repo_out/{i}.txt"
    if os.path.exists(o): os.remove(o)
    try: subprocess.run([exe,o,f],cwd=root,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,stdin=subprocess.DEVNULL,timeout=90)
    except subprocess.TimeoutExpired: return f,"timeout"
    d={l.split("\t")[0]:l.rstrip("\n").split("\t")[1:] for l in open(o,encoding="utf8",errors="replace") if "\t" in l}
    if "mir" not in d: return f,"skip (parse error or empty)" if "SKIP" in open(o,encoding="utf8").read() else "died"
    return f,"same" if d["eval"]==d["mir"] else "prints time" if d["eval"]!=d["eval2"] else "DIFFERENT"
g=collections.defaultdict(list)
with cf.ThreadPoolExecutor(5) as x:
    for f,r in x.map(go,enumerate(fs)): g[r].append(f)
for k,v in g.items(): print(len(v),k,v[:6] if k!="same" else "")
