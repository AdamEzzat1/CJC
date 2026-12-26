import subprocess,sys,os,concurrent.futures as cf,time
T,R,mode,jobs,limit,table,tag=sys.argv[1:8]
exe=T+"/tytarget/release/examples/tyrun.exe"; out=f"{T}/ty/{tag}"; os.makedirs(out,exist_ok=True)
files=[f for f in subprocess.run(["git","-C",R,"ls-files","*.cjcl"],capture_output=True,text=True).stdout.split("\n") if f and "difffuzz" not in f]
def go(i):
    f=files[i]; o=f"{out}/{i}.txt"
    if os.path.exists(o): os.remove(o)
    try: p=subprocess.run([exe,f,mode,table,o],cwd=R,stdout=subprocess.DEVNULL,stderr=subprocess.PIPE,timeout=float(limit)); st="done" if os.path.exists(o) else "crash "+p.stderr.decode(errors="replace")[-160:].replace("\n"," ")
    except subprocess.TimeoutExpired: st="timeout"
    return f"{i}\t{f}\t{st}"
t=time.time()
with cf.ThreadPoolExecutor(int(jobs)) as ex: rows=list(ex.map(go,range(len(files))))
open(f"{out}/index.txt","w").write("\n".join(rows))
print(tag,len(files),"files",round(time.time()-t),"s;",{k:sum(r.split("\t")[2].split()[0]==k for r in rows) for k in ("done","timeout","crash")})
print("\n".join(r for r in rows if not r.endswith("done"))[:2500])
if tag=="learn":
    s=set()
    for i in range(len(files)):
        p=f"{out}/{i}.txt"
        if os.path.exists(p): s|={l[5:] for l in open(p,encoding="utf8").read().split("\n") if l.startswith("SEEN\t")}
    open(T+"/ty/table.txt","w",newline="\n").write("\n".join(sorted(s))+"\n"); print("table rows",len(s))
