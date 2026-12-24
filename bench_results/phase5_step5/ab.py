import subprocess,time,sys,statistics as S
d,root,*fs=sys.argv[1:]
import os
def go(e,f):
    env={**os.environ,**({'INPL':'1'} if e=='both' else {})}; e='lay' if e=='both' else e
    s=time.perf_counter(); p=subprocess.run([f'{d}/cli_{e}.exe','run','--mir-opt',f],capture_output=True,cwd=root,env=env); assert p.returncode==0,p.stderr[-300:]; return time.perf_counter()-s,p.stdout
for f in fs:
    r={k:[] for k in('plan','c','lay','both')}; o={}; t0=time.time(); i=0
    while i<9 or (time.time()-t0<9 and i<40):
        k=['plan','c','lay','both']; k=k[i%4:]+k[:i%4]
        for x in k: t,o[x]=go('plan' if x=='c' else x,f); r[x].append(t)
        i+=1
    q=lambda x:S.median(a/b for a,b in zip(r[x],r['plan']))
    print(f"{f[-44:]:44} old {S.median(r['plan'])*1e3:6.0f} ms  shared layout/old {q('lay'):.2f}  with in-place/old {q('both'):.2f}  old/old {q('c'):.2f}  rounds {i} same output {o['lay']==o['both']==o['plan']}",flush=True)
