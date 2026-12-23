# `TriMul`'s `:functional` FORWARD IN TOKEN BLOCKS under a trace, on the GPU's Reactant client (`nblocks` in `trimul_tunables`;
# src/kernels/trimul/functional/kernel.jl, ext/LuxTriangleAttentionReactantExt/chunk_trimul.jl): two rolled `stablehlo.while`
# loops with the contraction between them. Against the traced layer (`use_kernel=false`), for the mask shapes and both directions;
# `check_rolled` on the optimized HLO (a quiet unroll passes every number); the kernels' custom calls in the program.
# The gradient of the blocked program (`KernelDispatch.Experimental.compile_traced`) against the unblocked one, which
# `trimul_kernel_grad.test.jl` checks against the CPU client: the backward still runs over all tokens, the forward in blocks.

using Test, Random, Reactant, Enzyme
import LuxTriangleAttention: Lux
import KernelDispatch
using LuxTriangleAttention: TriangleMultiplication, TriMul
const LTAb = LuxTriangleAttention

const _GPU_TBLK = traced_client()

if isnothing(_GPU_TBLK) || isnothing(GPU)
    @warn "no Reactant client or backend for the GPU; skipping the blocked traced TriMul tests" maxlog = 1
else
    prev_backend, prev_kernel = Reactant.XLA.default_backend(), KernelDispatch.current_kernel(TriMul)
    Reactant.set_default_backend(_GPU_TBLK)
    KernelDispatch.use_kernel!(TriMul, :functional)
    try
        dev = Reactant.to_rarray
        l2(x) = sqrt(sum(abs2, Float64.(x)))
        opts = LTAb.chunked_compile_options()
        fwd(l, x, mask, ps, st) = first(l(x, mask, ps, st))
        loss(l, x, mask, ps, st, w) = sum(w .* fwd(l, x, mask, ps, st))
        grad(l, x, mask, ps, st, w) = Enzyme.gradient(Enzyme.Reverse, loss, Enzyme.Const(l), x, Enzyme.Const(mask), ps,
            Enzyme.Const(st), Enzyme.Const(w))

        C, H, N, B = 16, 12, 9, 2                                      # T = 162 = 2·3⁴: 4 blocks becomes 6, 64 becomes 81
        for is_outgoing in (true, false), maskshape in (:full, :shared, :none)
            @testset "outgoing=$is_outgoing mask=$maskshape" begin
                lk = TriangleMultiplication(C, H; is_outgoing, use_bias=true, use_kernel=true)
                lh = TriangleMultiplication(C, H; is_outgoing, use_bias=true)
                ps, st = Lux.setup(Random.Xoshiro(1), lh)
                ps = Lux.fmap(a -> a isa Array{Float32} ? a .+ 0.3f0 .* randn(Random.Xoshiro(length(a)), Float32, size(a)) : a, ps)
                rng = Random.Xoshiro(2)
                x = randn(rng, Float32, C, N, N, B)
                mask = maskshape === :full ? rand(rng, N, N, B) .< 0.8 : maskshape === :shared ? rand(rng, N, N) .< 0.8 : nothing
                d = (dev(x), isnothing(mask) ? nothing : dev(mask), dev(ps), dev(st))
                yh = Array(Reactant.compile(fwd, (lh, d...))(lh, d...))

                for nblocks in (1, 4, 64)
                    LTAb.set_trimul_tunables!(; nblocks)
                    y = Array(Reactant.compile(fwd, (lk, d...); compile_options=opts)(lk, d...))
                    @test l2(y .- yh) <= 1e-5 * l2(yh)
                    mod = repr(Reactant.@code_hlo compile_options = opts optimize = true fwd(lk, d...))
                    @test LTAb.check_rolled(mod) == (nblocks > 1)
                    @test count(TRACED_CALL_TARGET, mod) > 0                 # the kernels' custom calls, not the layer's own ops
                end

                w = dev(randn(rng, Float32, C, N, N, B))
                grads = map((1, 4, 64)) do nblocks
                    LTAb.set_trimul_tunables!(; nblocks)
                    g = KernelDispatch.Experimental.compile_traced(grad, lk, d..., w; compile_options=opts)(lk, d..., w)
                    gtext = KernelDispatch.Experimental.code_autodiff(grad, lk, d..., w; compile_options=opts)
                    @test LTAb.check_rolled(gtext) == (nblocks > 1)            # the blocked forward is in the gradient's program
                    (Array(g[2]), map(Array, Reactant.Functors.fleaves(g[4])))
                end
                for (gx, gps) in grads[2:3]
                    @test all(isfinite, gx) && l2(gx .- grads[1][1]) <= 1e-4 * l2(grads[1][1])
                    @test length(gps) == length(grads[1][2])
                    for (a, b) in zip(gps, grads[1][2])
                        @test l2(a .- b) <= 1e-4 * l2(b)
                    end
                end
            end
        end
    finally
        LTAb.set_trimul_tunables!()
        KernelDispatch.use_kernel!(TriMul, prev_kernel)
        Reactant.set_default_backend(prev_backend)
    end
end
