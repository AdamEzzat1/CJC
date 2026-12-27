import subprocess,sys,os,re
T=sys.argv[1]; R=T+"/s3m"; env=dict(os.environ,CARGO_TARGET_DIR=T+"/mt",CARGO_BUILD_JOBS="5")
r="crates/cjc-module/src/resolve.rs"; l="crates/cjc-module/src/lib.rs"; p="crates/cjc-parser/src/lib.rs"
M=[(r,"if import.is_pub && import.alias.is_some()","if false && import.alias.is_some()","alias of pub import allowed"),
(r,"let q = import.alias.as_ref().unwrap_or(last);","let q = last;","alias ignored before the dot"),
(r,"                        if import.alias.is_none() {\n","                        if true {\n","alias also gives the bare name"),
(r,"                        if import.is_pub {\n                            add(&mut exports, name, targets);","                        if true {\n                            add(&mut exports, name, targets);","every import is passed on"),
(r,"                        if import.is_pub {\n                            add(&mut exports, local, targets);","                        if true {\n                            add(&mut exports, local, targets);","every import of a name is passed on"),
(r,"add(&mut exports, local, targets);","add(&mut exports, sym, targets);","alias of a passed-on name lost"),
(r,"            exports.remove(name);\n","","a private function does not hide"),
(r,"} else if !declares(graph, target, sym) {","} else if false {","missing name accepted"),
(r,"own || module.imports","own || false && module.imports","passed-on types not found"),
(r,"        if self.is_bound(&module.name) {\n            return None;\n        }\n","","module wins over a variable"),
(r,"if targets.len() > 1 && self","if targets.len() > 9 && self","first import wins again"),
(r,'targets.iter().map(|t| t.replace("::", "."))',"targets.iter().map(|t| t.clone())","wrong names in the message"),
(r,"            names.insert(name.clone(), own);","            add(&mut names, name, &own);","own function does not win"),
(r,"if let Some((name, targets)) = r.ambiguous {","if let (Some((name, targets)), true) = (r.ambiguous, module.is_entry) {","ambiguity only reported in the entry"),
(l,"RUNTIME_LIBRARIES.contains(&path_segments[0].as_str())","true","missing module accepted"),
(l,"                    Err(_) if RUNTIME_LIBRARIES.contains(&path_segments[0].as_str()) => None,\n","","vizor needs a file"),
(l,"main_stmts.extend(func.body.stmts);","main_stmts.splice(0..0, func.body.stmts);","old order"),
(p,"self.parse_mod_decl(vis)","self.parse_mod_decl(Visibility::Private)","pub mod ignored")]
def run():
    q=subprocess.run("cargo test --offline --test test_library_imports".split(),cwd=R,env=env,capture_output=True,text=True,encoding="utf8",errors="replace")
    o=q.stdout; f=sorted(set(re.findall(r"^test (\w+) \.\.\. FAILED",o,re.M)))
    return ("does not compile" if "test result" not in o else f"{len(f)} tests fail" if f else "NOT CAUGHT"),f[:2]
print("unchanged:",run()[0],flush=True)
for f,a,b,n in M:
    P=R+"/"+f; s=open(P,encoding="utf8",newline="").read(); t=s.replace("\r\n","\n"); assert t.count(a)==1,(n,t.count(a))
    open(P,"w",encoding="utf8",newline="").write(t.replace(a,b))
    try: print(n,":",*run(),flush=True)
    finally: open(P,"w",encoding="utf8",newline="").write(s)
