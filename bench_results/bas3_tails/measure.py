import subprocess,sys,random,collections
from mpmath import mp,mpf,erfc,log,log1p,sqrt
T=sys.argv[1]; D=T+"/bas/doc"; mp.dps=60; random.seed(3)
sf=lambda x: erfc(mpf(x)/sqrt(2))/2
F={"norm_sf":(lambda x:f"norm_sf({x!r})",sf,(-12,38)),
"norm_logsf":(lambda x:f"norm_logsf({x!r}, 0.0, 1.0)",lambda x: log1p(-sf(-x)) if x<0 else log(sf(x)),(-12,60)),
"exp_ppf":(lambda x:f"exp_ppf({x!r}, 1.0)",lambda x:-log1p(-mpf(x)),None)}
for f,(call,ref,rng) in F.items():
    xs=[random.uniform(*rng) for _ in range(6000)] if rng else [10**random.uniform(-300,0) if i%2 else random.random() for i in range(6000)]
    if f=="norm_logsf": xs+=[1e3,1e8,1e150,29.99999,30.0,30.00001,-37.0]
    open(D+"/t.cjcl","w").write("import bastion.dist\n"+"".join(f"print({call(x)});\n" for x in xs))
    p=subprocess.run([T+"/ab/d2l.exe","run","--multi-file",D+"/t.cjcl"],capture_output=True,text=True)
    got=[float(v) for v in p.stdout.split()]; assert len(got)==len(xs),p.stderr[:300]
    e=[]
    for x,g in zip(xs,got):
        w=ref(x); e.append((float(abs(mpf(g)-w)/abs(w)) if abs(g)<float("inf") else float("inf"),x,g,float(w)))
    b=lambda lo,hi:max((q for q in e if lo<=q[1]<hi),default=None)
    print(f,"worst",max(e))
    for r in ([(-12,-5),(-5,0),(0,2),(2,5),(5,8),(8,30),(30,38),(38,1e200)] if rng else [(0,1e-17),(1e-17,1e-8),(1e-8,.5),(.5,1)]): 
        q=b(*r); print("  ",r,"%.1e"%q[0] if q else "-")
