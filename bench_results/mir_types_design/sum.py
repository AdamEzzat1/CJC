import sys,os,collections as C
T=sys.argv[1]; syn=("bench_results/phase","fuzz/")
def load(tag):
    d={}
    for r in open(f"{T}/ty/{tag}/index.txt").read().split("\n"):
        i,f,st=r.split("\t"); p=f"{T}/ty/{tag}/{i}.txt"
        if os.path.exists(p): d[f]=[l.split("\t") for l in open(p,encoding="utf8").read().split("\n") if l]
    return d
c=load("count")
real={f:x for f,x in c.items() if not f.startswith(syn) and x[0][0]=="RESULT"}
print("real programs that parse and end:",len(real),"| ok:",sum(x[0][1]=="ok" for x in real.values()))
err=C.Counter(x[0][1][:60] for x in real.values() if x[0][1]!="ok"); print("errors:",err.most_common(6))
w=[0]*3; g=[0,0]; fn=[0,0]; so=[0]*4; eg=[]; ops=C.Counter(); tot=[0]*5; per=[]; fb=C.Counter()
for f,x in c.items():
    for l in x:
        if l[0]=="WRONG":
            v=eval(l[1]); w=[a+b for a,b in zip(w,v)]
            if any(v): eg.append((f,l[2][:230]))
for f,x in real.items():
    q=[0]*5
    for l in x:
        if l[0]=="GUARD": g[0]+=int(l[1]); g[1]+=int(l[2])
        if l[0]=="FNS": fn[0]+=int(l[1]); fn[1]+=int(l[2])
        if l[0]=="SOPS": so=[a+int(b) for a,b in zip(so,l[1:])]
        if l[0]=="FN": fb[l[2]]+=1
        if l[0]=="OP":
            n=int(l[6]); q[0]+=n; q[1]+=n*(l[2]=="1")
            for j in range(3): q[2+j]+=n*(l[3+j]=="1")
            if l[2]=="1": ops[l[1]]+=n
    tot=[a+b for a,b in zip(tot,q)]
    if q[0]: per.append([a/q[0] for a in q])
print("wrong kinds (all programs):",w,eg[:4]); print("guard misses / calls:",g)
print("functions compiled to register code:",fn)
print("static binary ops [all, locals, +params/returns, +builtins]:",so,[round(100*a/so[0],1) for a in so])
print("executed in the tree interpreter [all, both scalar, locals, +params, +builtins]:",tot,[round(100*a/tot[0],1) for a in tot])
print("same, mean over programs:",[round(100*sum(p[i] for p in per)/len(per),1) for i in range(5)],len(per))
print("\nfunction blockers:"); [print("  ",n,b) for b,n in fb.most_common(12)]
allb=C.Counter()
for b,n in fb.items():
    for p in b.split("+"): allb[p]+=n
print("any blocker:",allb.most_common(22))
print("\nexecuted scalar ops by blocker set:"); s=sum(ops.values())
for b,n in ops.most_common(14): print(f"  {100*n/s:5.1f}%",b)
# greedy
have={"compiled","callee/other"}; fam=lambda p:p
allp=set(p for b in ops for p in b.split("+")); 
print("greedy removal (share of scalar ops, share of functions):")
F=sum(fb.values())
for _ in range(14):
    best=max(sorted(allp-have),key=lambda p:(sum(n for b,n in ops.items() if set(b.split("+"))<=have|{p}),sum(n for b,n in fb.items() if set(b.split("+"))<=have|{p})),default=None)
    if not best: break
    have.add(best); print("  +",best,round(100*sum(n for b,n in ops.items() if set(b.split("+"))<=have)/s,1),"%",round(100*sum(n for b,n in fb.items() if set(b.split("+"))<=have)/F,1),"%")
t=load("time"); rows=[]
for f,x in t.items():
    if f.startswith(syn): continue
    for l in x:
        if l[0]=="TIME": rows.append((int(l[1]),int(l[2]),int(l[3]),f))
a=[sum(r[i] for r in rows) for i in range(3)]
print("\ntime: programs",len(rows),"total s",round(a[0]/1e9,1),"in builtins",round(100*a[1]/a[0],1),"% register code",round(100*a[2]/a[0],1),"%")
rows=[r for r in rows if r[0]>5e6]; print("programs over 5 ms:",len(rows)); sh=sorted(100*(r[0]-r[1]-r[2])/r[0] for r in rows); print("interpreter share, quartiles:",[round(sh[len(sh)*k//4 if k<4 else -1]) for k in range(5)])
for r in sorted(rows,reverse=True)[:14]: print("  ",round(r[0]/1e6),"ms builtins",round(100*r[1]/r[0]),"% reg",round(100*r[2]/r[0]),"%",r[3])
