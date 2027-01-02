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
v1, vk, m1, m5, v5, a, b, c, s1, s2, v2 = t(100), t(100000), t(100, 100), t(500, 500), t(500), t(32, 32), t(128, 128), t(512, 512), csr(100, 10), csr(20000, 10), t(20000)
timeit("vdot_100", 500, lambda: v1 @ v1)
timeit("vdot_100000", 4, lambda: vk @ vk)
timeit("axpy_100", 500, lambda: 0.3 * v1 + v1)
timeit("axpy_100000", 5, lambda: 0.3 * vk + vk)
timeit("gemv_100", 100, lambda: m1 @ v1)
timeit("gemv_500", 5, lambda: m5 @ v5)
timeit("gemm_32", 200, lambda: a @ a)
timeit("gemm_128", 5, lambda: b @ b)
timeit("gemm_512", 1, lambda: c @ c)
timeit("spmv_1000", 100, lambda: s1 @ v1)
timeit("spmv_200000", 1, lambda: s2 @ v2)
timeit("spmv_1000_compact", 100, lambda: s1 @ v1)
timeit("spmv_200000_compact", 1, lambda: s2 @ v2)
