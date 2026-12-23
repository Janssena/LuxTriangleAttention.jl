# `src/kernels/trimul/params.jl`: the parameters as the kernels read them, and the gradients assembled back in the layer's own
# layout. Feeding the parameters themselves back as "gradients" must return the parameters (their arrays: a fused GLU's empty
# `gate` entry is not returned), for every layout.

using Test, Random, LuxTriangleAttention
import LuxTriangleAttention: Lux
const LTApa = LuxTriangleAttention

leaves(t, p="") = t isa NamedTuple ? reduce(vcat, [leaves(t[k], p * "." * string(k)) for k in keys(t)]; init=Pair{String,Any}[]) :
                  t isa AbstractArray ? [p => t] : Pair{String,Any}[]

@testset "gradients come back in the layer's layout" begin
    for fused in (true, false), fused_glu in (true, false), layer_norm_bias in (true, false), use_bias in (true, false)
        l = TriangleMultiplication(16, 12; fused, fused_glu, layer_norm_bias, use_bias)
        ps, st = Lux.setup(Random.Xoshiro(2), l)
        p = LTApa._trimul_params(l, ps, st)
        g = (; dγi=p.γi, dβi=p.βi, dγo=p.γo, dβo=p.βo, dWab=p.Wab, dbab=p.bab, dWo=p.Wo, dbo=p.bo, dWg=p.Wg, dbg=p.bg)
        @test Dict(leaves(LTApa._trimul_grads(l, ps, g))) == Dict(leaves(ps))
    end
end
