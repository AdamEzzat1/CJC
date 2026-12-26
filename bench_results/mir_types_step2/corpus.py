import subprocess,sys,re,time,concurrent.futures as cf,os
exe,root,limit,out=sys.argv[1:5]
fs=[f for f in subprocess.run(["git","ls-files","*.cjcl"],cwd=root,capture_output=True,text=True).stdout.split("\n") if f and "difffuzz" not in f]
def go(f):
    try: p=subprocess.run([exe,"kinds",f],cwd=root,capture_output=True,timeout=float(limit)); return f,p.returncode,(p.stdout+p.stderr).decode(errors="replace")
    except subprocess.TimeoutExpired: return f,"timeout",""
t=time.time(); tot={}; bad=[]; st={}
with cf.ThreadPoolExecutor(6) as ex:
    for f,c,o in ex.map(go,fs):
        st[c]=st.get(c,0)+1
        for l,a,b in re.findall(r"^(function|unchecked|checked)\s+(\d+) compared, (\d+) wrong",o,re.M): x=tot.setdefault(l,[0,0]); x[0]+=int(a); x[1]+=int(b)
        if c!=0: bad.append((f,c,o[-300:].replace("\n"," | ")))
r=f"{len(fs)} files, exit codes {st}, {time.time()-t:.0f} s\n"+"\n".join(f"{k}: {v[0]} compared, {v[1]} wrong" for k,v in tot.items())
open(out,"w").write(r+"\n"+"\n".join(map(str,bad))); print(r); print("\n".join(str(b)[:330] for b in bad[:14]))
