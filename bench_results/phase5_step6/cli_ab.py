"""Interleaved: `cjcl run` before (cli_step5) and after (cli_step6), with an old/old control.
Usage: cli_ab.py <folder of the exes> <repo> <mode: opt|eval> <files>"""
import subprocess,time,sys,statistics as S
d,root,mode,*fs=sys.argv[1:]
def go(e,f):
    s=time.perf_counter(); p=subprocess.run([f'{d}/cli_{e}.exe','run']+(['--mir-opt'] if mode=='opt' else [])+[f],capture_output=True,cwd=root); assert p.returncode==0,p.stderr[-300:]; return time.perf_counter()-s,p.stdout
for f in fs:
    r={k:[] for k in('step5','c','step6')}; o={}; t0=time.time(); i=0
    while i<9 or (time.time()-t0<9 and i<40):
        k=['step5','c','step6']; k=k[i%3:]+k[:i%3]
        for x in k: t,o[x]=go('step5' if x=='c' else x,f); r[x].append(t)
        i+=1
    q=lambda x:S.median(a/b for a,b in zip(r[x],r['step5']))
    print(f"{mode:4} {f[-44:]:44} old {S.median(r['step5'])*1e3:6.0f} ms  new/old {q('step6'):.2f}  old/old {q('c'):.2f}  rounds {i} same output {o['step6']==o['step5']}",flush=True)
