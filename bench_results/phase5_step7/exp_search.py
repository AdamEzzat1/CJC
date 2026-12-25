# Port of dmath::exp for 1.5 ln2 <= |x| < 708; exact values by mpmath. Where is it worst?
import random,re,sys,math,time
from mpmath import mp,mpf,exp
mp.prec=110; s=open(sys.argv[1],encoding='utf-8').read()
g=lambda n: float(re.search(r'const '+n+r': f64 = ([-\d.e+]+);',s)[1])
P1,P2,P3,P4,P5,HI,LO,INV=[g(n) for n in('P1','P2','P3','P4','P5','LN2_HI','LN2_LO','INVLN2')]
def core(x):
    k=int(INV*x+(-.5 if x<0 else .5)); hi=x-k*HI; lo=k*LO; r=hi-lo; z=r*r
    c=r-z*(P1+z*(P2+z*(P3+z*(P4+z*P5)))); return 1.0+(r*c/(2.0-c)-lo+hi),k,r
random.seed(3); best={}; t=time.time(); n=0
def err(x):
    y,k,r=core(x); e=exp(mpf(x))*mpf(2)**-k; u=2.0**(math.frexp(float(e))[1]-53); return float(abs(mpf(y)-e))/u,r
while time.time()-t<45:
    n+=1
    if n%4==0: x=random.uniform(-700,700)
    else:
        k=random.choice([-1,1])*random.randint(2,1000); x=k*math.log(2)+random.uniform(-.3466,-.28)
    e,r=err(x); b=round(r*20)/20
    if e>best.get(b,(0,))[0]: best[b]=(e,x)
print(n,'points'); [print(f'r near {b:5.2f}: {best[b][0]:.4f} ulp at x={best[b][1]!r}') for b in sorted(best)]
