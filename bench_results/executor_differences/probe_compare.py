import subprocess,glob,sys
from concurrent.futures import ThreadPoolExecutor
exe=sys.argv[1]
def run(f,o):
    p=subprocess.run([exe,'run']+o+[f],capture_output=True,text=True,encoding='utf-8',errors='replace',timeout=60); return p.returncode,(p.stdout+'|'+p.stderr).strip()
def one(f): return f,run(f,[]),run(f,['--mir-opt'])
from collections import defaultdict
G=defaultdict(list); n=0; same=0
with ThreadPoolExecutor(6) as ex:
    for f,a,b in ex.map(one,sorted(glob.glob('*.cjcl'))):
        n+=1
        if a!=b: G[f if f[0]=='s' else ' '.join(f.split('_')[1:3])].append((f,a,b))
        elif f[0]=='s' and '-v' in sys.argv: print('same',f,a[0],a[1][:110].replace('\n','~'))
print(n,'programs',sum(map(len,G.values())),'differ')
for k,v in G.items():
    f,a,b=v[0]; print(f'{k} ({len(v)}): {f}\n   eval {a[0]} {a[1][:150]!r}\n   mir  {b[0]} {b[1][:150]!r}')
