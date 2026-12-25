# matmul entry: bound of the plan against exact error, hard inputs, k up to 20000 (the tree, in Python floats)
from fractions import Fraction as F
import random,math
def tree(v):
    n=len(v)
    if n==1: return v[0]
    s=1<<((n-1).bit_length()-1); return tree(v[:s])+tree(v[s:])
def dot(a,b):
    L=[]
    for p in range(0,len(a),64):
        s=0.0
        for x,y in zip(a[p:p+64],b[p:p+64]): s+=x*y
        L.append(s)
    return tree(L)
u=F(1,2**53); random.seed(7)
for k in (1,2,63,64,65,128,1000,4096,20000):
    m=min(k,64)+(math.ceil(math.log2(math.ceil(k/64))) if k>64 else 0); g=m*u/(1-m*u); w=0
    for kind in range(3):
        for _ in range(6):
            a=[random.uniform(.5,1) if kind==0 else random.uniform(-1,1)*2.0**random.randint(-20*kind,20*kind) for _ in range(k)]; b=[random.uniform(.5,1) for _ in range(k)]
            e=abs(F(dot(a,b))-sum(F(x)*F(y) for x,y in zip(a,b))); S=sum(abs(F(x)*F(y)) for x,y in zip(a,b)); w=max(w,float(e/(g*S)))
    print(f'k={k:6} terms in bound {m:3} (plain loop: {k})  worst measured/bound {w:.4f}')
