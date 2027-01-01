import time, statistics, numpy as np, scipy.sparse as sp
x, pool = 12345, []
for _ in range(262144):
    x = (x * 1103515245 + 12345) % 2147483648
    pool.append(x / 2147483648.0 * 1000.0 - 500.0)
pool = np.array(pool)
def t(n, m=1): return pool[:n * m].copy() if m == 1 else pool[:n * m].reshape(n, m).copy()
def csr(rows, each):
    c = np.array([(i * 7 + j * (rows // each)) % rows for i in range(rows) for j in range(each)])
    return sp.csr_array((t(rows * each), c, np.arange(rows + 1) * each), shape=(rows, rows))
def timeit(name, calls, f):
    ts, last = [], f()
    for _ in range(25):
        a = time.perf_counter()
        for _ in range(calls): last = f()
        ts.append((time.perf_counter() - a) / calls)
    print(name, min(ts) * 1e9, repr(float(np.sum(last))))
c = t(512, 512)
timeit("gemm_512_threads", 2, lambda: c @ c)
