import subprocess,time,sys,ctypes
from ctypes import wintypes as w
class P(ctypes.Structure):
    _fields_=[("cb",w.DWORD),("pf",w.DWORD),("peak",ctypes.c_size_t),("ws",ctypes.c_size_t)]+[(f"x{i}",ctypes.c_size_t) for i in range(6)]
k=ctypes.WinDLL("psapi"); exe=sys.argv[1]
for f in sys.argv[2:]:
  for flags in ([],["--mir-opt"]):
    t=time.perf_counter(); p=subprocess.Popen([exe,"run",f+".cjcl",*flags],stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
    try: out=p.communicate(timeout=60)[0].decode(errors="replace").strip()[:110]
    except subprocess.TimeoutExpired: p.kill(); out="TIMEOUT"; p.communicate()
    d=time.perf_counter()-t; c=P(); c.cb=ctypes.sizeof(c); k.GetProcessMemoryInfo(w.HANDLE(int(p._handle)),ctypes.byref(c),c.cb)
    print(f"{f:9} {'mir' if flags else 'eval':5} {d:7.3f}s peak {c.peak/1e6:8.1f} MB  {out}",flush=True)
