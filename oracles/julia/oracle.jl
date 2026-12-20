# Julia teacher oracle. Usage: julia --project=oracles/julia oracles/julia/oracle.jl CASE.json
# Prints one cjc-oracle-result/1 JSON object on stdout. See oracles/README.md.
# Uses only JSON3 (and ForwardDiff for derivatives), both in the user's v1.10 environment.
# Runs single-threaded results-wise: Base.sum on Vector{Float64} is pairwise, with blocking
# that depends on the length only (not the thread count) - recorded, not copied.
using JSON3
using ForwardDiff

f64_from_hex(h) = reinterpret(Float64, parse(UInt64, h; base=16))
hex_from_f64(x) = lpad(string(reinterpret(UInt64, Float64(x)); base=16), 16, '0')

f64_out(vals, shape) = Dict("dtype" => "f64", "shape" => shape, "bits" => [hex_from_f64(v) for v in vals])

function decode(inp)
    if inp["dtype"] == "f64" && haskey(inp, "bits")
        return Float64[f64_from_hex(String(h)) for h in inp["bits"]], collect(Int, inp["shape"])
    end
    return collect(inp["values"]), collect(Int, inp["shape"])
end

# row-major (CJC/NumPy) data -> Julia column-major matrix
rowmajor(v, (m, n)) = permutedims(reshape(v, n, m))

versions() = Dict("julia" => string(VERSION),
                  "JSON3" => string(pkgversion(JSON3)),
                  "ForwardDiff" => string(pkgversion(ForwardDiff)),
                  "threads" => Threads.nthreads())

function result(case, status, message, outputs)
    Dict("schema" => "cjc-oracle-result/1", "case" => case["id"], "teacher" => "julia",
         "versions" => versions(), "status" => status, "message" => message, "outputs" => outputs)
end

sigmoid(x) = 1 / (1 + exp(-x))
const ELEM = Dict("exp" => exp, "log1p" => log1p, "expm1" => expm1, "sin" => sin,
                  "tanh" => tanh, "sigmoid" => sigmoid)

function run(case)
    op = String(case["op"])
    ins = Dict(String(k) => decode(v) for (k, v) in case["inputs"])
    if op == "sum"
        return result(case, "ok", "", Dict("y" => f64_out([sum(ins["x"][1])], Int[])))
    elseif op == "dot"
        a, b = ins["a"][1], ins["b"][1]
        # LinearAlgebra.dot would call BLAS; Base-only dot keeps the oracle dependency-free.
        return result(case, "ok", "Base sum(a .* b): pairwise", Dict("y" => f64_out([sum(a .* b)], Int[])))
    elseif op == "matmul"
        (a, sa), (b, sb) = ins["a"], ins["b"]
        y = rowmajor(a, sa) * rowmajor(b, sb)          # generic or BLAS matmul (Julia default)
        return result(case, "ok", "", Dict("y" => f64_out(vec(permutedims(y)), [size(y)...])))
    elseif op == "add_broadcast"
        (a, sa), (b, sb) = ins["a"], ins["b"]
        # NumPy aligns trailing dims; Julia aligns leading dims. Reverse shapes to match.
        A = permutedims(reshape(a, reverse(sa)...), length(sa):-1:1)
        B = permutedims(reshape(b, reverse(sb)...), length(sb):-1:1)
        nd = max(ndims(A), ndims(B))
        A = reshape(A, (ones(Int, nd - ndims(A))..., size(A)...))
        B = reshape(B, (ones(Int, nd - ndims(B))..., size(B)...))
        y = try A .+ B catch e; return result(case, "error", sprint(showerror, e), Dict()); end
        return result(case, "ok", "", Dict("y" => f64_out(vec(permutedims(y, ndims(y):-1:1)), [size(y)...])))
    elseif haskey(ELEM, op)
        x, s = ins["x"]
        return result(case, "ok", "", Dict("y" => f64_out(ELEM[op].(x), s)))
    elseif op == "sigmoid_grad" || op == "tanh_grad"
        x, s = ins["x"]
        f = op == "sigmoid_grad" ? sigmoid : tanh
        return result(case, "ok", "ForwardDiff on the Float64 formula",
                      Dict("y" => f64_out([ForwardDiff.derivative(f, t) for t in x], s)))
    elseif op == "mean_skipna"
        x = [v for v in ins["x"][1] if v !== nothing]
        return result(case, "ok", "", Dict("y" => f64_out([sum(Float64.(x)) / length(x)], Int[])))
    elseif op == "str_len"
        s, sh = ins["s"]
        return result(case, "ok", "length(): Unicode code points",
                      Dict("y" => Dict("dtype" => "i64", "shape" => sh, "values" => [length(String(t)) for t in s])))
    end
    return result(case, "unsupported", "op $op", Dict())
end

case = JSON3.read(read(ARGS[1], String))
out = try
    run(case)
catch e
    result(case, "error", sprint(showerror, e), Dict())
end
JSON3.write(stdout, out)
println()
