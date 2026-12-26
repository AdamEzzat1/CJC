import re,glob,os,sys
T=sys.argv[1]; meth=set(); new=set()
def fns(p):
    l=open(p,encoding="utf8",errors="replace").read().split("\n")
    for i,x in enumerate(l):
        m=re.match(r"(\s*)(pub )?(pub\(crate\) )?fn \w*method\w*[(<]",x)
        if not m: continue
        body=[]
        for y in l[i+1:]:
            if y==m[1]+"}": break
            body.append(y)
        yield "\n".join(body)
for c in "eval mir-exec runtime data vizor ad".split():
    for p in glob.glob(f"crates/cjc-{c}/src/**/*.rs",recursive=True):
        for b in fns(p): meth|=set(re.findall(r'"([a-z_][a-z_0-9]*)"(?=\s*(?:\)|\||=>|$|if))',b,re.M)); new|=set(re.findall(r'"([a-z_][a-z_0-9]*)"',b))
bad=re.compile(r"sleep|input|read_line|file_|write|save|exit|load|clock|now|rss")
meth=sorted(m for m in new-meth if not bad.search(m))
R=['Some(3)','None','Ok(3)','Err("e")','Map.new()','Complex(1.0, 2.0)','GradGraph.new()','Scratchpad.new(2, 2)','PagedKvCache.new(4, 2)','b"ab"','true','P { x: 1 }','|x: i64| x','NA','7','Csv.parse("a,b\\n1,2\\n3,4")','Csv.parse("a,b\\n1,2\\n3,4").view()','Csv.parse("a,b\\n1,2\\n3,4").view().group_by(["a"])','Adam.new(2, 0.1)','f64_to_f16(1.5)','vizor_plot([1.0,2.0],[1.0,2.0])','"ab".as_bytes()','AlignedByteSlice.from_bytes(b"abcdefgh")','Tensor.ones([2, 2])','[3, 1, 2]','"a b"','2.5']
d=T+"/names"; [os.remove(x) for x in glob.glob(d+"/*")]; k=0
for m in meth:
    for i,r in enumerate(R):
        for j,a in enumerate(["","0",'"a"','["a"]','1.0, 2.0']):
            pre="import vizor\n" if "vizor" in r else ""
            open(f"{d}/{k:06}_M{m}-{i}_{j}.cjcl","w").write(f"{pre}struct P {{ x: i64 }}\nlet x = {r}; let r = x.{m}({a}); print(r); print(x);"); k+=1
print(len(meth),"methods",len(R),"receivers",k,"programs","unwrap" in meth)
