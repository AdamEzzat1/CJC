# Which constructs keep interpreted work out of register code? Usage: why.py EXE ROOT
import subprocess,sys,os,re,collections,itertools,concurrent.futures as cf
e,root=sys.argv[1:3]
fs=[f for f in subprocess.run(["git","ls-files","*.cjcl"],cwd=root,capture_output=True,text=True).stdout.split("\n") if f and "physics_ml/pinn" not in f and "difffuzz" not in f]
def run(f,**env):
    try: p=subprocess.run([e,"run","--mir-opt",f],cwd=root,capture_output=True,text=True,errors="replace",timeout=30,stdin=subprocess.DEVNULL,env=dict(os.environ,CJC_WHY="1",**env))
    except subprocess.TimeoutExpired: return None
    why={},{}
    steps={m[1]:int(m[2]) for m in re.finditer(r"^STEPS (\S+) (\d+)$",p.stderr,re.M)}
    w={m[1]:(m[2],tuple(x for x in m[3].split(",") if x)) for m in re.finditer(r"^WHY (\S+) (\S+) ?(.*)$",p.stderr,re.M)}
    t=re.search(r"TIME kinds (\d+) us, all (\d+) us, functions (\d+)",p.stderr)
    return f,steps,w,tuple(map(int,t.groups())) if t else None
with cf.ThreadPoolExecutor(6) as ex:
    now=[x for x in ex.map(run,fs) if x and x[1]]
    raw={x[0]:x for x in ex.map(lambda f:run(f,CJC_NO_MIXED="1"),fs) if x and x[1]}
tot_raw=sum(sum(raw[x[0]][1].values()) for x in now if x[0] in raw); tot=sum(sum(x[1].values()) for x in now)
print(len(now),"programs; interpreted steps: today",tot_raw,", with the prototype",tot)
sets=collections.Counter(); perprog=[]; nfun=collections.Counter()
for f,steps,w,t in now:
    d=collections.Counter()
    s=sum(raw[f][1].values()) or 1
    for g,n in steps.items():
        why=w.get(g,("?",()))[1]; sets[why]+=n; d[why]+=n/s
    perprog.append(d)
    for g,(how,why) in w.items():
        if how=="tree": nfun[why]+=1
print("\nby exact set of obstacles (share of today's steps, functions):")
for k,n in sets.most_common(14): print(f"{100*n/tot_raw:6.2f}%  {nfun[k]:4}  {','.join(k)}")
single=collections.Counter()
for k,n in nfun.items():
    for x in k: single[x]+=n
print("\nfunctions with each obstacle:",dict(single.most_common()))
feats=sorted({x for k in sets for x in k}-{"toplevel"})
def score(have):
    a=sum(n for k,n in sets.items() if set(k)<=have)/tot_raw
    b=sum(sum(v for k,v in d.items() if set(k)<=have) for d in perprog)/len(perprog)
    c=sum(n for k,n in nfun.items() if set(k)<=have)
    return a,b,c
for start,name in ((set(),"without the top level"),({"toplevel"},"with the top level")):
    have=set(start); print("\ngreedy,",name,"| share of steps, mean share per program, functions; start %.1f%% %.1f%% %d"%(100*score(have)[0],100*score(have)[1],score(have)[2]))
    for _ in range(9):
        rest=[c for r in (1,2) for c in itertools.combinations([x for x in feats if x not in have],r)]
        if not rest: break
        best=max(rest,key=lambda c:((score(have|set(c))[1]-score(have)[1]+score(have|set(c))[0]-score(have)[0])/len(c)))
        have|=set(best); s=score(have); print("  + %-28s %5.1f%% %5.1f%% %4d"%("+".join(best),100*s[0],100*s[1],s[2]))
ts=[t for *_,t in now if t]; m=max(ts,key=lambda t:t[1]); print("\ncompile time us (kinds, all, functions): max",m,"median",sorted(t[1] for t in ts)[len(ts)//2])
top=sorted(((n,f,g,w.get(g)) for f,s,w,t in now for g,n in s.items()),reverse=True,key=lambda x:x[0])[:14]
print("\nmost work left:"); [print("%10d %s::%s %s"%(n,f.split("/")[-1],g,w)) for n,f,g,w in top]
