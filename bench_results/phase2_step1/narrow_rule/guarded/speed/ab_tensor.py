import subprocess,sys
from statistics import median
A=sys.argv[1]; R=31
def run(v,c):
    o=subprocess.run([f'{A}/{v}/target/release/ab_{v}.exe',*c.split()],capture_output=True,text=True,encoding='utf-8',errors='replace',check=True).stdout
    s,h=o.strip().splitlines()[-1].split(); return float(s),h
def cmd(c,m):
    a=c.split(); return ' '.join([a[0],m]+a[1:])
lines=[]
for c in ['tensor_div 41','tensor_div']:
    for m in ['mono','opt']:
        p=[]
        for r in range(R):
            if r%2: n=run('new',cmd(c,m)); o=run('old',cmd(c,m))
            else: o=run('old',cmd(c,m)); n=run('new',cmd(c,m))
            assert o[0]>0 and n[0]>0; p.append((o,n))
        q=sorted(n[0]/o[0] for o,n in p)
        l=f"{cmd(c,m):46} old {median(o[0] for o,n in p)*1e3:8.3f} ms  new {median(n[0] for o,n in p)*1e3:8.3f} ms  new/old {median(q):.3f} [{q[0]:.3f}, {q[-1]:.3f}]  same output {all(o[1]==n[1] for o,n in p)}"
        print(l,flush=True); lines.append(l)
open(f'{A}/ab_tensor.txt','w',newline='\n').write('\n'.join(lines)+'\n')
