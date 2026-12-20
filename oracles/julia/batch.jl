# Julia on a batch of fuzz cases. Usage: batch.jl CASES.jsonl > RESULTS.jsonl
# First line: versions. Then one line per case: id, and "y" or "error". See
# "Fuzz batches" in oracles/README.md.
using JSON3
import ForwardDiff

# CJC data is row-major: reverse the axes, then swap them back, so that index
# [i, j] means the same in both.
flip(a) = permutedims(a, ndims(a):-1:1)
ints(v) = Int[x for x in v]

function load(v)
    s = ints(v.shape)
    xs = if v.dtype == "f64"
        Float64[reinterpret(Float64, parse(UInt64, h; base=16)) for h in v.bits]
    elseif v.dtype == "i64"
        Int64[parse(Int64, x) for x in v.values]
    else
        [x for x in v.values]
    end
    isempty(s) ? only(xs) : flip(reshape(xs, reverse(s)...))
end

hex(x) = string(reinterpret(UInt64, x); base=16, pad=16)

function dump(y)
    s = y isa AbstractArray ? collect(size(y)) : Int[]
    xs = y isa AbstractArray ? vec(flip(y)) : [y]
    eltype(xs) == Float64 && return (dtype="f64", shape=s, bits=hex.(xs))
    eltype(xs) == Bool && return (dtype="bool", shape=s, values=xs)
    (dtype="i64", shape=s, values=string.(xs))
end

# NumPy and CJC align trailing axes when broadcasting, Julia aligns leading ones.
function align(a, b)
    (a isa AbstractArray && b isa AbstractArray) || return a, b
    n = max(ndims(a), ndims(b))
    pad(x) = reshape(x, ntuple(_ -> 1, n - ndims(x))..., size(x)...)
    pad(a), pad(b)
end
zip2(f) = (p, a, b) -> broadcast(f, align(a, b)...)

divide(x::Int64, y::Int64) = y == -1 ? -x : div(x, y)
divide(x, y) = x / y
remainder(x::Int64, y::Int64) = y == -1 ? 0 : rem(x, y)
remainder(x, y) = rem(x, y)

function softmax(x)
    e = exp.(x .- maximum(x, dims=ndims(x)))
    e ./ sum(e, dims=ndims(x))
end
gelu(x) = 0.5 * x * (1 + tanh(sqrt(2 / pi) * (x + 0.044715 * x^3)))
var(x) = (m = sum(x) / length(x); sum((x .- m) .^ 2) / length(x))

function matmul(a, b)
    ndims(a) == 2 && return a * b
    y = similar(a, size(a, 1), size(a, 2), size(b, 3))
    for i in axes(a, 1)
        y[i, :, :] = a[i, :, :] * b[i, :, :]
    end
    y
end

reshaped(p, a) = isempty(p.shape) ? only(a) : flip(reshape(a isa AbstractArray ? flip(a) : fill(a), reverse(p.shape)...))
put(p, a::AbstractArray, b) = (a = copy(a); a[(p.at .+ 1)...] = b; a)
put(p, _, b) = b
window(p, a) = a[(s+1:s+n for (s, n) in zip(p.at, p.shape))...]
overaxis(f) = (p, a, _) -> f(a, dims=p.axis + 1)

const OPS = Dict{String,Any}(
    "+" => zip2(+), "-" => zip2(-), "*" => zip2(*), "/" => zip2(divide), "%" => zip2(remainder),
    "**" => zip2(^), "<" => zip2(<), "<=" => zip2(<=), ">" => zip2(>), ">=" => zip2(>=),
    "==" => zip2(==), "!=" => zip2(!=), "neg" => (p, a) -> .-a, "abs" => (p, a) -> abs.(a),
    "floor" => (p, a) -> floor.(a), "sqrt" => (p, a) -> a < 0 ? NaN : sqrt(a),
    "exp" => (p, a) -> exp.(a), "tanh" => (p, a) -> tanh.(a), "float" => (p, a) -> Float64(a),
    "relu" => (p, a) -> max.(a, 0.0), "gelu" => (p, a) -> gelu.(a), "softmax" => (p, a) -> softmax(a),
    "sum" => (p, a) -> sum(a), "mean" => (p, a) -> sum(a) / length(a), "max" => (p, a) -> maximum(a),
    "min" => (p, a) -> minimum(a), "var" => (p, a) -> var(a), "std" => (p, a) -> sqrt(var(a)),
    "sum_axis" => overaxis(sum), "mean_axis" => (p, a, _) -> sum(a, dims=p.axis + 1) ./ size(a, p.axis + 1),
    "max_axis" => overaxis(maximum), "min_axis" => overaxis(minimum), "matmul" => (p, a, b) -> matmul(a, b),
    "transpose" => (p, a) -> permutedims(a, (1:ndims(a)-2..., ndims(a), ndims(a) - 1)),
    "reshape" => reshaped, "get" => (p, a) -> a isa AbstractArray ? a[(p.at .+ 1)...] : a, "set" => put,
    "slice" => window,
)

function main()
    println(JSON3.write((julia=string(VERSION), JSON3=string(pkgversion(JSON3)), ForwardDiff=string(pkgversion(ForwardDiff)))))
    for line in eachline(ARGS[1])
        case = JSON3.read(line)
        # Strings go to R: Julia's `*` and `+` mean other things on them.
        (haskey(OPS, case.op) && all(v -> v.dtype != "str", values(case.inputs))) || continue
        p = (axis=get(case.params, :axis, 0), at=ints(get(case.params, :at, Int[])), shape=ints(case.cjc.shape))
        out = try
            y = Base.invokelatest(OPS[case.op], p, (load(v) for v in values(case.inputs))...)
            # Broadcasting over a rank-0 operand gives a plain number.
            (id=case.id, y=dump(y))
        catch e
            (id=case.id, error=first(sprint(showerror, e), 200))
        end
        println(JSON3.write(out))
    end
end
main()
