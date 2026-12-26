# Which programs of the repository print something else with another build? Usage: compare.py OLD NEW ROOT [flags]
import subprocess,sys,hashlib,concurrent.futures as cf
old,new,root=sys.argv[1:4]; flags=sys.argv[4:]
h=lambda p:hashlib.sha256(open(p,"rb").read()).hexdigest()[:12]
print("old",h(old),"new",h(new)); assert h(old)!=h(new),"the same binary"
fs=[f for f in subprocess.run(["git","ls-files","*.cjcl"],cwd=root,capture_output=True,text=True).stdout.split("\n") if f and "physics_ml/pinn" not in f]
def r(e,f):
    try:
        p=subprocess.run([e,"run",*flags,f],cwd=root,capture_output=True,timeout=30,stdin=subprocess.DEVNULL); return p.returncode,p.stdout,p.stderr
    except subprocess.TimeoutExpired: return "timeout"
def go(f):
    a,b=r(old,f),r(new,f)
    if a==b: return f,"timeout" if a=="timeout" else "same"
    # A program that prints times differs from itself, too.
    return f,"differs from itself" if r(old,f)!=r(old,f) or r(new,f)!=r(new,f) else "DIFFERENT"
out={}
with cf.ThreadPoolExecutor(3) as ex:
    for f,k in ex.map(go,fs): out.setdefault(k,[]).append(f)
for k,v in sorted(out.items()): print(k,len(v),v if k!="same" else "")
