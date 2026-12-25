# Feasibility only: forward error of dmath::exp on |r| <= ln2/2, in ulp of the result, before scaling.
from mpmath import mp, mpf, floor, log, exp, fabs
import re,sys
mp.prec=120
s=open(sys.argv[1],encoding='utf-8').read()
g=lambda n: mpf(float(re.search(r'const '+n+r': f64 = ([-\d.e+]+);',s)[1]))
P=[g(f'P{i}') for i in range(1,6)]; LO=g('LN2_LO'); HI=g('LN2_HI')
def hu(v): v=fabs(v); return mpf(0) if v==0 else mpf(2)**(int(floor(log(v,2)))-53)   # half an ulp at |v|
print('ln2 split error x 1075:', mp.nstr(1075*fabs(HI+LO-log(2)),3))
def bound(r,kmax,h):
    a=fabs(r)+h; lo=kmax*LO; elo=hu(lo)+kmax*fabs(HI+LO-log(2))
    exr=(hu(a)+elo) if kmax else mpf(0)
    xx=a*a; exx=2*a*exr+hu(xx)
    p=fabs(P[4]); ep=mpf(0); val=P[4]
    for c in P[3::-1]:
        m=xx*p; em=xx*ep+p*exx+hu(m); p=fabs(c)+m; ep=em+hu(p)
    m=xx*p; em=xx*ep+p*exx+hu(m); c=a+m; ec=exr+em+hu(c)
    n=a*c; en=a*ec+c*exr+hu(n); d=2-c if r>0 else mpf(2); ed=ec+hu(mpf(2)+c)
    q=n/d; eq=(en+q*ed)/d+hu(q)
    t=max(fabs(exp(r+h)-1),fabs(exp(r-h)-1)); et=eq+(hu(q+lo) if kmax else 0)+elo+hu(t)
    # truncation, sampled
    z=r*r; c0=r-z*(P[0]+z*(P[1]+z*(P[2]+z*(P[3]+z*P[4])))); tr=fabs(exp(r)-(1+r+r*c0/(2-c0)))
    y=exp(r-h); u=2*hu(y); return (et+tr+hu(exp(r+h)))/u, tr/u
N=600; R=log(2)/2
for kmax in (0,1075):
    w=max((bound(-R+2*R*(i+mpf(.5))/N,kmax,R/N)+(-R+2*R*(i+mpf(.5))/N,) for i in range(N)),key=lambda v:v[0]); print('k up to',kmax,'worst',mp.nstr(w[0],4),'ulp at r =',mp.nstr(w[2],4),' truncation part',mp.nstr(w[1],3))
