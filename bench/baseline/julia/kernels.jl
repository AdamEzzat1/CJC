# Julia baseline for bench/baseline. Usage: julia kernels.jl <case> <n>
# Prints "<seconds_per_call> <fnv1a_hash> na", the same line format as the Rust harness.
# Same SplitMix64 inputs as bench/baseline/src/main.rs. Timing: median of 9 batches of ~50 ms,
# after one warm-up call (so JIT compilation is excluded, as Rust's compile time is).
# BLAS threads: CJC_BLAS_THREADS (default 1, single-core like CJC's serial paths). The count is
# read back from BLAS and reported on stderr; a mismatch is an error, so a "4-thread" Julia run
# can never silently be single-threaded (it was, before 2026-12-15: this line forced 1).
using LinearAlgebra
const BLAS_THREADS = parse(Int, get(ENV, "CJC_BLAS_THREADS", "1"))
BLAS.set_num_threads(BLAS_THREADS)
BLAS.get_num_threads() == BLAS_THREADS ||
    error("asked for $BLAS_THREADS BLAS threads, BLAS reports $(BLAS.get_num_threads())")
println(stderr, "blas_threads=", BLAS.get_num_threads())

function splitmix(seed::Integer, n, lo, hi)
    s = UInt64(seed)   # 0x5EED0001 is a UInt32 literal in Julia
    out = Vector{Float64}(undef, n)
    for i in 1:n
        s += 0x9E3779B97F4A7C15
        z = s
        z = (z ⊻ (z >> 30)) * 0xBF58476D1CE4E5B9
        z = (z ⊻ (z >> 27)) * 0x94D049BB133111EB
        z ⊻= z >> 31
        out[i] = lo + (hi - lo) * (Float64(z >> 11) * (1.0 / Float64(UInt64(1) << 53)))
    end
    out
end

function fnv(xs)
    h = 0xcbf29ce484222325
    for x in xs, b in reinterpret(UInt8, [reinterpret(UInt64, Float64(x))])
        h = (h ⊻ UInt64(b)) * 0x00000100000001b3
    end
    h
end

function measure(f)
    out = f()                                   # warm-up: JIT compile
    t0 = time_ns(); out = f(); one = max((time_ns() - t0) / 1e9, 1e-9)
    iters = clamp(ceil(Int, 0.05 / one), 1, 1_000_000)
    batches = Float64[]
    for _ in 1:9
        t = time_ns()
        for _ in 1:iters
            out = f()
        end
        push!(batches, (time_ns() - t) / 1e9 / iters)
    end
    sort!(batches)
    batches[5], out
end

case, n = ARGS[1], parse(Int, ARGS[2])
x = splitmix(0x5EED0001, n, -1.0, 1.0)
y = splitmix(0x5EED0002, n, -1.0, 1.0)
e = splitmix(0x5EED0003, n, -5.0, 5.0)
# row-major n x n inputs -> Julia matrices; C = A*B row-major equals (B' * A')' column-major
rm(v) = permutedims(reshape(v, n, n))

secs, out = if case == "sum_julia"
    measure(() -> [sum(x)])
elseif case == "dot_julia"
    measure(() -> [dot(x, y)])                  # BLAS ddot
elseif case == "matmul_julia"
    A = rm(splitmix(0x5EED0004, n * n, -1.0, 1.0)); B = rm(splitmix(0x5EED0005, n * n, -1.0, 1.0))
    measure(() -> vec(permutedims(A * B)))      # BLAS dgemm, 1 thread
elseif case == "exp_julia"
    measure(() -> exp.(e))
elseif case == "loop_julia"
    function loop(n)
        s = 0.0; xv = 0.0
        for _ in 1:n
            s += xv * 0.5; xv += 1.0
        end
        s
    end
    measure(() -> [loop(n)])
elseif case == "arrw_julia"
    function arrw(n)
        a = Float64[]
        for _ in 1:n; push!(a, 0.5); end
        for i in 1:n; a[i] += 1.0; end
        a[n]
    end
    measure(() -> [arrw(n)])
elseif case == "chain_julia"
    a, b, c, d = (splitmix(0x5EED0000 + k, n, -1.0, 1.0) for k in 4:7)
    # a function, so the inputs have known types; as globals they cost a dispatch per call
    chain(a, b, c, d) = a .* b .+ c .- d        # broadcast fusion: one loop, one output array
    measure(() -> chain(a, b, c, d))
elseif case == "fib_julia"
    fib(n) = n < 2 ? n : fib(n - 1) + fib(n - 2)
    measure(() -> [Float64(fib(n))])
else
    println(stderr, "unknown case $case"); exit(2)
end
println(string(secs), " ", string(fnv(out), base=16, pad=16), " na")
