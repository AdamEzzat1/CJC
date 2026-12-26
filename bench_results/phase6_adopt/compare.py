import mpmath as mp,struct,sys
mp.mp.dps=40; C=mp.sqrt(2/mp.pi); Q=mp.mpf(0.044715)
f=lambda b:struct.unpack("<d",struct.pack("<Q",int(b)))[0]
U=lambda r:mp.mpf(2)**(mp.floor(mp.log(abs(r),2))-52)
R={}
for l in open(sys.argv[1]):
    x,oy,ny,od,nd,os,ns,nh=map(f,l.split()); X=mp.mpf(x); k2=2*C*(X+Q*X**3); s=1/(1+mp.exp(-k2)); t=1/(1+mp.exp(k2)); d2=2*C*(1+3*Q*X*X)
    y=X*s; d=s+X*s*t*d2; g=1/(1+mp.exp(-X)); ds=g*(1+X*(1-g))
    h=2*s*t*d2+X*(s*t*(t-s)*d2*d2+s*t*2*C*6*Q*X)
    reg=[-12,-7,-5,-2,-.5,.5,2,5,12]; i=max(j for j in range(8) if x>=reg[j]); key=f"{reg[i]} to {reg[i+1]}"
    for n,a,b,r in (("gelu",oy,ny,y),("gelu slope",od,nd,d),("silu slope",os,ns,ds),("gelu second",None,nh,h)):
        e=R.setdefault((n,key),([],[])); u=U(r)
        if a is not None: e[0].append(abs(a-r)/u)
        e[1].append(abs(b-r)/u)
print("ulp, mean / worst"); p=lambda v:"" if not v else f"{float(sum(v)/len(v)):.3g} / {float(max(v)):.3g}"
for (n,k),(a,b) in sorted(R.items(),key=lambda z:(z[0][0],float(z[0][1].split()[0]))): print(f"| {n} | {k} | {p(a)} | {p(b)} |")
