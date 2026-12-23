# `src/kernels/trimul/functional/`: `TriMulFunctional` on the machine's GPU. It runs `:default`'s stages over all tokens at once
# and out of place: the same numbers (the weight gradients up to the order of their sums, which `:default` takes block by block).
# The traced side is in `test/ext/reactant/trimul_kernel_grad.test.jl`.

@testset "TriMul :functional against :default" begin
    kd, kf = LTAg.TriMulBlocked(), LTAg.TriMulFunctional()
    flat(t) = t isa NamedTuple ? reduce(vcat, [flat(v) for v in values(t)]; init=Any[]) : t isa AbstractArray ? Any[t] : Any[]
    function parity(C, H, N, B; T=Float32, fold=nothing, kw...)
        _, kern, ps, st, x, mask = trimul_case(C, H, N, B; kw...)
        fold === nothing || ((ps, st) = LTAg.fold_trimul(ps, st, fold))
        T === Float32 || ((ps, x) = (Lux.fmap(a -> a isa AbstractArray{Float32} ? T.(a) : a, ps), T.(x)))
        args = (kern, x, mask, ps, st)
        yd, yf = KernelDispatch.forward(TriMul(), kd, args...), KernelDispatch.forward(TriMul(), kf, args...)
        (T === Float32 && fold === nothing) || return relerr_max(yf, yd)
        w = DeviceArray(randn(Random.Xoshiro(7), Float32, size(x)...))
        gd, gf = KernelDispatch.backward(TriMul(), kd, args, yd, w), KernelDispatch.backward(TriMul(), kf, args, yf, w)
        return max(relerr_max(yf, yd), relerr_max(gf[2], gd[2]), maximum(relerr_max.(flat(gf[4]), flat(gd[4]))))
    end
    @testset "direction, mask, bias" begin
        for is_outgoing in (true, false), maskshape in (:full, :shared, :none), use_bias in (true, false)
            @test parity(16, 12, 9, 2; is_outgoing, maskshape, use_bias) < 1.0f-5
        end
    end
    @testset "parameter layouts" begin
        for fused in (true, false), fused_glu in (true, false), layer_norm_bias in (true, false)
            @test parity(16, 8, 7, 2; fused, fused_glu, layer_norm_bias, use_bias=true) < 1.0f-5
        end
    end
    @testset "more tokens than one of :default's blocks" begin
        @test parity(16, 8, 130, 1; is_outgoing=false, use_bias=true) < 1.0f-4
    end
    @testset "16-bit forward" begin
        for T in (Float16, BFloat16)
            @test parity(32, 24, 21, 2; T) < 1.0f-2
        end
        @test parity(32, 24, 21, 2; T=Float16, fold=2) < 1.0f-2
    end
    @testset "selected, through the layer" begin
        plain, kern, ps, st, x, mask = trimul_case(32, 16, 13, 1)
        prev = KernelDispatch.current_kernel(TriMul)
        try
            KernelDispatch.use_kernel!(TriMul, :functional)
            y = first(Base.invokelatest(kern, x, mask, ps, st))         # a switch applies from the next world
            @test relerr_max(y, first(plain(x, mask, ps, st))) < 1.0f-5
        finally
            KernelDispatch.use_kernel!(TriMul, prev)
        end
    end
    @testset "a declined backward throws, pointing to use_kernel=false" begin
        _, kern, ps, st, x, mask = trimul_case(16, 8, 7, 1)
        err = try
            KernelDispatch.backward(TriMul(), kf, (kern, Float16.(x), mask, Lux.f16(ps), st), nothing, Float16.(x))
        catch e
            e
        end
        @test err isa ArgumentError && occursin("use_kernel=false", err.msg)
    end
end
