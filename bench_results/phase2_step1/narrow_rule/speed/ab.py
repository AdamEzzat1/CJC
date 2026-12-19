import subprocess,sys
from statistics import median
A=sys.argv[1]; R=9
def run(v,c):
    o=subprocess.run([f'{A}/{v}/target/release/ab_{v}.exe',*c.split()],capture_output=True,text=True,encoding='utf-8',errors='replace',check=True).stdout
    s,h=o.strip().splitlines()[-1].split(); return float(s),h
lines=[]
for c in ['float_div','float_div_body','float_div_unused','tensor_div','control_literal','control_mul','examples/05_transformer_attention.cjcl','examples/transformer_forward.cjcl']:
    for m in ['mono','opt']:
        p=[]
        for r in range(R):
            if r%2: n=run('new',f'{c} {m}'); o=run('old',f'{c} {m}')
            else: o=run('old',f'{c} {m}'); n=run('new',f'{c} {m}')
            assert o[0]>0 and n[0]>0; p.append((o,n))
        q=sorted(n[0]/o[0] for o,n in p)
        l=f"{c+' '+m:46} old {median(o[0] for o,n in p)*1e3:8.3f} ms  new {median(n[0] for o,n in p)*1e3:8.3f} ms  new/old {median(q):.3f} [{q[0]:.3f}, {q[-1]:.3f}]  same output {all(o[1]==n[1] for o,n in p)}"
        print(l,flush=True); lines.append(l)
open(f'{A}/ab.txt','w',newline='\n').write('\n'.join(lines)+'\n')
