# ChainRules on the edge cases of `cjc-difffuzz rules`. Usage: rules.jl RULES.jsonl > OUT.jsonl
# First line: versions. Then one line per case with "y", "d" (the rrule's pullback of 1) and
# "h" (ForwardDiff through that pullback: forward-over-reverse, as CJC), or "none" when
# ChainRules has no rule for the op (the activations and softmax live in NNlib), or "error".
using JSON3
import ChainRules, ForwardDiff
using ChainRules: rrule, unthunk

bits(h) = reinterpret(Float64, parse(UInt64, h; base=16))
hex(x) = string(reinterpret(UInt64, Float64(x)); base=16, pad=16)

# op => (primal of x, pullback of 1 with respect to x), each a function of (x, arg).
function rule(op, x, a)
    pick(r, i) = (r[1], unthunk(r[2](one(r[1]))[i]))
    op == "exp" && return pick(rrule(exp, x), 2)
    op == "ln" && return pick(rrule(log, x), 2)
    op == "log2" && return pick(rrule(log2, x), 2)
    op == "sin" && return pick(rrule(sin, x), 2)
    op == "cos" && return pick(rrule(cos, x), 2)
    op == "sqrt" && return pick(rrule(sqrt, x), 2)
    op == "abs" && return pick(rrule(abs, x), 2)
    op == "neg" && return pick(rrule(-, x), 2)
    op == "tanh" && return pick(rrule(tanh, x), 2)
    op == "clamp" && return pick(rrule(clamp, x, -1.0, 1.0), 2)
    op == "scalar_mul" && return pick(rrule(*, x, 2.0), 2)
    op == "recip" && return pick(rrule(/, 1.0, x), 3)
    op == "pow" && return pick(rrule(^, x, a), 2)
    op == "div_num" && return pick(rrule(/, x, a), 2)
    if op == "square"
        y, pb = rrule(*, x, x)
        g = pb(one(y))
        return (y, unthunk(g[2]) + unthunk(g[3]))
    end
    nothing
end

function main(path)
    println(JSON3.write(Dict("julia" => string(VERSION),
        "ChainRules" => string(pkgversion(ChainRules)), "ForwardDiff" => string(pkgversion(ForwardDiff)))))
    for line in eachline(path)
        c = JSON3.read(line)
        haskey(c, :error) && continue
        length(c.x) == 1 || (println(JSON3.write(Dict("op" => c.op, "none" => true))); continue)
        x = bits(c.x[1])
        a = c.arg === nothing ? 0.0 : bits(c.arg)
        key = Dict("op" => c.op, "arg" => c.arg, "x" => c.x)
        r = try
            rule(c.op, x, a)
        catch e
            println(JSON3.write(merge(key, Dict("error" => sprint(showerror, e)[1:min(end, 120)]))))
            continue
        end
        if r === nothing
            println(JSON3.write(merge(key, Dict("none" => true))))
            continue
        end
        h = try
            hex(ForwardDiff.derivative(t -> rule(c.op, t, a)[2], x))
        catch e
            "error: " * sprint(showerror, e)[1:min(end, 80)]
        end
        println(JSON3.write(merge(key, Dict("y" => [hex(r[1])], "d" => [hex(r[2])], "h" => [h]))))
    end
end

main(ARGS[1])
