# `TriangleMultiplication(use_kernel=true)` on `TriMul`'s `:functional` kernel UNDER A TRACE, on the GPU's Reactant client:
#
#   * the forward against the traced layer (`use_kernel=false`);
#   * the gradient compiled by `KernelDispatch.Experimental.@compile` (the kernel's forward and backward as custom calls)
#     against the same program on Reactant's CPU client, where the op runs the layer's own forward and Enzyme
#     differentiates it;
#   * Reactant's own compile of that gradient refuses; so does `:default` (it works in place, eagerly) except on Metal, where it
#     hands over to `:functional` under a trace, and elsewhere it names `:functional`.
#
# Every case checks the kernel's custom calls are in the program: a quiet fallback would pass every comparison.

using Test, Random, Reactant, Enzyme
import LuxTriangleAttention: Lux
import KernelDispatch
using LuxTriangleAttention: TriangleMultiplication, TriMul

const _GPU_TM = traced_client()

if isnothing(_GPU_TM) || isnothing(GPU)
    @warn "no Reactant client or backend for the GPU; skipping the traced TriMul kernel tests" maxlog = 1
else
    prev_backend, prev_kernel = Reactant.XLA.default_backend(), KernelDispatch.current_kernel(TriMul)
    Reactant.set_default_backend(_GPU_TM)
    KernelDispatch.use_kernel!(TriMul, :functional)
    try
        dev = Reactant.to_rarray
        l2(x) = sqrt(sum(abs2, Float64.(x)))
        ncalls(text) = count(TRACED_CALL_TARGET, text)
        function on_host(f)
            Reactant.set_default_backend(Reactant.XLA.client("cpu"))
            try return f() finally Reactant.set_default_backend(_GPU_TM) end
        end

        fwd(l, x, mask, ps, st) = first(l(x, mask, ps, st))
        loss(l, x, mask, ps, st, w) = sum(w .* fwd(l, x, mask, ps, st))
        grad(l, x, mask, ps, st, w) = Enzyme.gradient(Enzyme.Reverse, loss, Enzyme.Const(l), x, Enzyme.Const(mask), ps,
            Enzyme.Const(st), Enzyme.Const(w))

        C, H, N, B = 16, 12, 9, 2
        for is_outgoing in (true, false), (use_bias, maskshape) in ((true, :full), (false, :none))
            @testset "outgoing=$is_outgoing bias=$use_bias mask=$maskshape" begin
                lk = TriangleMultiplication(C, H; is_outgoing, use_bias, use_kernel=true)
                lh = TriangleMultiplication(C, H; is_outgoing, use_bias)
                ps, st = Lux.setup(Random.Xoshiro(1), lh)
                ps = Lux.fmap(a -> a isa Array{Float32} ? a .+ 0.3f0 .* randn(Random.Xoshiro(length(a)), Float32, size(a)) : a, ps)
                rng = Random.Xoshiro(2)
                x, w = randn(rng, Float32, C, N, N, B), randn(rng, Float32, C, N, N, B)
                mask = maskshape === :full ? rand(rng, N, N, B) .< 0.8 : nothing
                args = (x, mask, ps, st)
                d = map(dev, args)

                # forward
                yk = Array(Reactant.@jit fwd(lk, d...))
                yh = Array(Reactant.@jit fwd(lh, d...))
                @test l2(yk .- yh) <= 1e-5 * l2(yh)
                ftext = repr(Reactant.@code_hlo optimize = false fwd(lk, d...))
                @test ncalls(ftext) > 0

                # gradient
                gk = (KernelDispatch.Experimental.@compile grad(lk, d..., dev(w)))(lk, d..., dev(w))
                gh = on_host() do
                    h = (map(dev, args)..., dev(w))
                    Reactant.compile(grad, (lk, h...))(lk, h...)
                end
                for i in (2, 4)                                            # x and ps
                    ka, ha = Array.(Reactant.Functors.fleaves(gk[i])), Array.(Reactant.Functors.fleaves(gh[i]))
                    @test length(ka) == length(ha)
                    for (a, b) in zip(ka, ha)
                        @test all(isfinite, a)
                        @test l2(a .- b) <= 1e-4 * l2(b)
                    end
                end
                gtext = KernelDispatch.Experimental.code_autodiff(grad, lk, d..., dev(w))
                @test !occursin("KDStandIn_", gtext)
                @test ncalls(gtext) > ncalls(ftext)                          # the backward's kernels too
            end
        end

        @testset "refusals" begin
            l = TriangleMultiplication(C, H; use_kernel=true)
            ps, st = Lux.setup(Random.Xoshiro(1), l)
            x = randn(Random.Xoshiro(3), Float32, C, N, N, B)
            d = (dev(x), nothing, dev(ps), dev(st), dev(x))
            msg(f) = try f(); "" catch e; sprint(showerror, e) end
            @test occursin("Experimental.@compile", msg(() -> Reactant.compile(grad, (l, d...))))
        end

        @testset ":default under a trace" begin
            l = TriangleMultiplication(C, H; use_kernel=true)
            ps, st = Lux.setup(Random.Xoshiro(1), l)
            x = randn(Random.Xoshiro(3), Float32, C, N, N, B)
            d = (dev(x), nothing, dev(ps), dev(st), dev(x))
            msg(f) = try f(); "" catch e; sprint(showerror, e) end
            gf = (KernelDispatch.Experimental.@compile grad(l, d...))(l, d...)
            KernelDispatch.use_kernel!(TriMul, :default)
            if GPU === :metal
                gd = (KernelDispatch.Experimental.@compile grad(l, d...))(l, d...)
                @test ncalls(repr(Reactant.@code_hlo optimize = false fwd(l, d[1:4]...))) > 0       # its kernels, not the layer's forward
                for i in (2, 4), (a, b) in zip(Array.(Reactant.Functors.fleaves(gd[i])), Array.(Reactant.Functors.fleaves(gf[i])))
                    @test l2(a .- b) <= 1e-6 * l2(b)                        # the same program as `:functional`
                end
            else
                @test occursin(":functional", msg(() -> KernelDispatch.Experimental.@compile grad(l, d...)))
            end
        end
    finally
        KernelDispatch.use_kernel!(TriMul, prev_kernel)
        Reactant.set_default_backend(prev_backend)
    end
end
