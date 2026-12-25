# 1,000,000 points against the slice bounds of oracles/exp_bound.py, in 8 processes. Port of dmath::exp.
import sys,random,math
ROOT='C:/Users/adame/CJC/.claude/worktrees/dapp-phase5-performance'; sys.argv=[sys.argv[0],ROOT+'/crates/cjc-repro/src/dmath.rs','200']; sys.path.insert(0,ROOT+'/oracles')
import exp_bound as B
from mpmath import mp,mpf,exp
from fractions import Fraction as Fr
from multiprocessing import Pool
P1,P2,P3,P4,P5=map(float,B.P); HI,LO=float(B.HI),float(B.LO); INV=1.44269504088896338700
def work(seed):
    mp.prec=110; g=random.Random(seed); ln2=mp.log(2); n=200; half=float(B.LN2[1]/2)+2**-29; w=[[0]*n,[0]*n]
    for i in range(125000):
        if i%2: x=g.uniform(-half,half); k=0; hi=x; lo=0.0; v=x
        else:
            r0=g.uniform(-.34657,.34657) if i%4 else g.uniform(-.34657,-.3); x=g.choice([-1,1])*g.randint(1,1020)*0.6931471805599453+r0
            if not -708<x<709 or abs(x)<1.04: x=x+3
            k=int(INV*x+(-.5 if x<0 else .5)); hi=x-k*HI; lo=k*LO; v=hi-lo
        z=v*v; c=v-z*(P1+z*(P2+z*(P3+z*(P4+z*P5)))); y=1.0+(v*c/(2.0-c)-lo+hi)
        r=mpf(x)-k*ln2; e=exp(r); u=2.0**(math.frexp(float(e))[1]-53)
        j=min(n-1,max(0,int((float(r)+half)/(2*half)*n))); w[k!=0][j]=max(w[k!=0][j],float(abs(mpf(y)-e))/u)
    return w
if __name__=='__main__':
    with Pool(8) as p: R=p.map(work,range(8))
    h=B.LN2[1]/2+Fr(1,2**29); bad=0
    for red in (0,1):
        # neighbouring slices cover points that fall on an edge
        b=[float(B.slice_bound(-h+2*h*Fr(j,200)-Fr(1,2**20),-h+2*h*Fr(j+1,200)+Fr(1,2**20),1075*red)) for j in range(200)]
        m=[max(r[red][j] for r in R) for j in range(200)]; bad+=sum(x>y for x,y in zip(m,b)); q=[x/y for x,y in zip(m,b)]
        print('with reduction' if red else 'no reduction', f'largest error {max(m):.4f} ulp, bound {max(b):.4f}; error/bound per slice {min(q):.2f} to {max(q):.2f}')
    print('1,000,000 points, slices with an error above their bound:',bad)
