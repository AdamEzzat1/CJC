# Interleaved A/B with an A/A control. Usage: ab.py OLD NEW ROUNDS program...
import subprocess,sys,time,hashlib,statistics as st
old,new,n=sys.argv[1],sys.argv[2],int(sys.argv[3])
h=lambda p:hashlib.sha256(open(p,"rb").read()).hexdigest()[:12]
print("old",h(old),"new",h(new)); assert h(old)!=h(new),"the same binary"
def t(e,f):
    a=time.perf_counter(); p=subprocess.run([e,"run","--mir-opt",f],capture_output=True,stdin=subprocess.DEVNULL); return time.perf_counter()-a,(p.returncode,p.stdout)
for f in sys.argv[4:]:
    O=[];N=[];C=[];outs=set()
    for i in range(n):
        order=[("o",old),("n",new),("c",old)]; order=order[i%3:]+order[:i%3]; r={}
        for k,e in order: r[k],o=t(e,f); outs.add(o)
        O.append(r["o"]);N.append(r["n"]);C.append(r["c"])
    q=lambda x,y:sorted(a/b for a,b in zip(x,y))
    s=q(O,N);c=q(O,C)
    print("%-38s old %8.1f ms  new %8.1f ms  old/new %.3f (%.3f-%.3f)  old/old %.3f (%.3f-%.3f)  %s"%(f.replace("\\","/").split("/")[-1],st.median(O)*1e3,st.median(N)*1e3,st.median(s),s[0],s[-1],st.median(c),c[0],c[-1],"same output" if len(outs)==1 else "OUTPUT DIFFERS"))
