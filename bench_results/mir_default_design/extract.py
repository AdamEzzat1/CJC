import re,subprocess,sys,os,hashlib
root,out=sys.argv[1:3]; os.makedirs(out,exist_ok=True)
seen={}; skipped=0
W=re.compile(r"file_write|file_append|write_csv|_save|sleep|input\(|read_line")
for f in subprocess.run(["git","ls-files","tests","crates","fuzz"],cwd=root,capture_output=True,text=True).stdout.split("\n"):
    if not f.endswith(".rs"): continue
    s=open(os.path.join(root,f),encoding="utf8",errors="replace").read()
    c=[m[2] for m in re.finditer(r'\br(#*)"(.*?)"\1',s,re.S)]
    rest=re.sub(r'\br(#*)".*?"\1',"0",s,flags=re.S)
    for m in re.finditer(r'"((?:[^"\\]|\\.)*)"',rest,re.S):
        t=re.sub(r"\\\n\s*","",m[1]); t=t.replace("\\n","\n").replace('\\"','"').replace("\\t","\t").replace("\\\\","\\"); c.append(t)
    for t in c:
        for v in {t,t.replace("{{","{").replace("}}","}")}:
            if len(v)<8 or not re.search(r"\b(fn|let|print|return)\b",v): continue
            if W.search(v): skipped+=1; continue
            h=hashlib.sha1(v.encode()).hexdigest()[:12]
            if h not in seen: seen[h]=f; open(f"{out}/{h}.cjcl","w",encoding="utf8",newline="\n").write(v)
open(out+"/origin.txt","w").write("\n".join(f"{h} {f}" for h,f in seen.items()))
print(len(seen),"candidates;",skipped,"skipped because they may write files or wait")
