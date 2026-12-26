import subprocess,sys,os,time,statistics as st
e=sys.argv[1]
for f in sys.argv[2:]:
    R=[];M=[];C=[]
    for i in range(9):
        r={}
        for k in (["r","m","c"][i%3:]+["r","m","c"][:i%3]):
            env=dict(os.environ); 
            if k=="m": env["CJC_NO_RAW"]="1"
            a=time.perf_counter(); o=subprocess.run([e,"run","--mir-opt",f],capture_output=True,env=env,stdin=subprocess.DEVNULL).stdout; r[k]=time.perf_counter()-a
        R.append(r["r"]);M.append(r["m"]);C.append(r["c"])
    q=sorted(b/a for a,b in zip(R,M)); c=sorted(b/a for a,b in zip(R,C))
    print(f.split("/")[-1],"raw loop %.1f ms, mixed loop %.1f ms, mixed/raw %.2f (%.2f-%.2f), control %.2f (%.2f-%.2f)"%(st.median(R)*1e3,st.median(M)*1e3,st.median(q),q[0],q[-1],st.median(c),c[0],c[-1]))
