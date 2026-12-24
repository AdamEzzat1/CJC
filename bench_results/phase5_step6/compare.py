import subprocess,re,sys,statistics as S
b,root=sys.argv[1:]
F='examples/01_mlp_xor.cjcl examples/02_rnn_sequence.cjcl examples/05_transformer_attention.cjcl examples/06_reinforcement_learning.cjcl examples/07_physics_informed_ml.cjcl examples/physics_ml/pinn_heat_1d_pure.cjcl bench/nn_bench/results/generated/bench_mini_t1.cjcl bench/bench_rnn_latency.cjcl jupyter/examples/tfim_ground_state.cjcl demos/state_space_chess/demo.cjcl'.split()
def go(e,f):
    r=subprocess.run([f'{b}/{e}.exe',f],cwd=root,capture_output=True,text=True,encoding='utf-8',errors='replace'); m=re.search(r'ok (\w+)\s+([\d.]+) ms\s+(\d+) allocs\s+([\d.]+) MB',r.stderr); assert m[1]=='true'; return float(m[2]),int(m[3]),float(m[4]),r.stdout,re.findall('TENSOR OPS.*',r.stderr)
for f in F:
    R=[];A=[]; n=5 if 'pinn' in f else 11
    for i in range(n):
        k=['mem_profile','x','mem_profile2']; k=k[i%3:]+k[:i%3]; v={x:go('mem_profile' if x=='x' else x,f) for x in k}
        R.append(v['mem_profile2'][0]/v['mem_profile'][0]); A.append(v['x'][0]/v['mem_profile'][0])
    o,w=v['mem_profile'],v['mem_profile2']
    print(f"{f[-42:]:42} allocs {o[1]:8} -> {w[1]:8} ({w[1]/o[1]:.2f})  MB {o[2]:6} -> {w[2]:6}  time {S.median(R):.2f} noise {S.median(A):.2f} same {o[3]==w[3]}  {w[4][0][11:] if w[4] else ''}",flush=True)
