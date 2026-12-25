import struct,subprocess,random,math,mpmath as mp
mp.mp.dps=60
b=lambda x: struct.pack(">d",x).hex(); f=lambda h: struct.unpack(">d",bytes.fromhex(h))[0]
r=random.Random(7); R=[("-700..-40",-700,-40),("-40..-5",-40,-5),("-5..-0.5",-5,-.5),("near 0",-.5,.5),("0.5..5",.5,5),("5..40",5,40),("40..1e6",40,1e6)]
xs=[(n,r.uniform(lo,hi)) for n,lo,hi in R for _ in range(6000)]
sp=[0.0,-0.0,math.inf,-math.inf,math.nan,710.,1e300,-708.,-745.,-746.,5e-324,-1e-300,1e-20]
o=subprocess.run([__import__("os").path.abspath("target/release/mishp.exe")],input="\n".join(b(x) for x in [x for _,x in xs]+sp),text=True,capture_output=True).stdout.split("\n")
N=["old","log1p","alg","alg2"]; err={}
def ref(x): X=mp.mpf(x); return X*mp.tanh(mp.log1p(mp.exp(X)))
for (n,x),l in zip(xs,o):
    y=ref(x); u=mp.mpf(math.ulp(float(y)))
    for k,h in zip(N,l.split()): err.setdefault((n,k),[]).append(float(abs(mp.mpf(f(h))-y)/u))
print(f"{'region':12}"+"".join(f"{k:>22}" for k in N)+"   (mean / worst ulp)")
for n,_,_ in R: print(f"{n:12}"+"".join(f"{sum(err[n,k])/6000:11.2f} /{max(err[n,k]):9.3g}" for k in N))
for x,l in zip(sp,o[len(xs):]): print(x,[f(h) for h in l.split()], mp.nstr(ref(x),6) if math.isfinite(x) else "")
