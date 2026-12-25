"""Interleaved `cjcl run`: before Phase 5 (dc7ef1c, cli_p4) and after (9b27049, cli_p5), with an old/old control.
Usage: final_ab.py <folder of the exes> <repo> <opt|eval> <files>"""
import subprocess,time,sys,re,statistics as S
d,root,mode,*fs=sys.argv[1:]
def go(e,f):
    s=time.perf_counter(); p=subprocess.run([f'{d}/cli_{e}.exe','run']+(['--mir-opt'] if mode=='opt' else [])+[f],capture_output=True,cwd=root); t=time.perf_counter()-s
    assert p.returncode==0,(e,f,p.stderr[-300:]); return t,p.stdout
print(f"{mode}: old ms | new ms | new/old median [quartiles] | old/old median [quartiles] | rounds | same output",flush=True)
for f in fs:
    r={k:[] for k in('p4','c','p5')}; o={}; t0=time.time(); i=0
    while i<9 or (time.time()-t0<8 and i<30):
        k=['p4','c','p5']; k=k[i%3:]+k[:i%3]
        for x in k: t,o[x]=go('p4' if x=='c' else x,f); r[x].append(t)
        i+=1
    def q(x):
        a,b,c=S.quantiles([a/b for a,b in zip(r[x],r['p4'])],n=4); return f"{b:.2f} [{a:.2f}-{c:.2f}]"
    print(f"{f.split('/')[-1][:32]:32} {S.median(r['p4'])*1e3:7.0f} {S.median(r['p5'])*1e3:7.0f}  {q('p5')}  {q('c')}  {i:2} {o['p5']==o['p4']}",flush=True)
