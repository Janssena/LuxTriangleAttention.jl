# `src/kernels/trimul/default/backward.jl` and `kernel.jl`: `TriMulBlocked`'s backward on the machine's GPU. Not here: the Enzyme
# reverse rule end to end (CUDA only, `test/ext/cuda/`) and tracing (`test/ext/reactant/`).

# The backward, called directly (`KernelDispatch.backward`, the function the Enzyme rule calls; Enzyme cannot
# differentiate the Metal code around it, so the rule itself is tested on CUDA, `test/ext/cuda/`). The reference is
# Enzyme over the layer's own forward on the host, with the same cotangent.
@testset "backward" begin
    refloss(plain, st, mask, w, x, ps) = sum(w .* first(plain(x, mask, ps, st)))
    leaves(t, p="") = t isa NamedTuple ? reduce(vcat, [leaves(t[k], p * "." * string(k)) for k in keys(t)]; init=Pair{String,Any}[]) :
                      t isa AbstractArray ? [p => t] : Pair{String,Any}[]
    relerr_(a, b) = maximum(abs.(Array(a) .- b)) / (maximum(abs.(b)) + 1.0f-12)

    function bwd_case(C, H, N, B; maskshape=:full, seed=1, tol=2.0f-4, kw...)
        plain = TriangleMultiplication(C, H; kw...)
        kern = TriangleMultiplication(C, H; use_kernel=true, kw...)
        ps, st = Lux.setup(Random.Xoshiro(seed), plain)
        ps = perturb(ps)
        rng = Random.Xoshiro(2000 + N + seed)
        x = randn(rng, Float32, C, N, N, B); w = randn(rng, Float32, C, N, N, B)
        mask = maskshape === :full ? rand(rng, N, N, B) .< 0.8 : maskshape === :shared ? rand(rng, N, N) .< 0.8 : nothing
        dx = zero(x); dps = Lux.fmap(zero, ps)
        Enzyme.autodiff(set_runtime_activity(Reverse), Const(refloss), Active, Const(plain), Const(st), Const(mask), Const(w),
            Duplicated(x, dx), Duplicated(ps, dps))
        dev(t) = Lux.fmap(a -> a isa Array ? DeviceArray(a) : a, t)
        args = (kern, DeviceArray(x), mask === nothing ? nothing : DeviceArray(mask), dev(ps), dev(st))
        y, st2 = kern(args[2:end]...)
        g = KernelDispatch.backward(TriMul(), LTAg.TriMulBlocked(), args, y, DeviceArray(w))
        @test g[1] === nothing && g[3] === nothing && g[5] === nothing
        ok = relerr_(g[2], dx) < tol
        ref, got = Dict(leaves(dps)), Dict(leaves(g[4]))
        @test keys(ref) == keys(got)
        for (k, v) in ref
            ok &= relerr_(got[k], v) < tol
        end
        return ok
    end

    @testset "direction, mask, batch, bias" begin
        for is_outgoing in (true, false), maskshape in (:full, :shared, :none), B in (1, 2), use_bias in (true, false)
            @test bwd_case(16, 12, 9, B; is_outgoing, maskshape, use_bias)
        end
    end
    @testset "parameter layouts" begin
        for fused in (true, false), fused_glu in (true, false), layer_norm_bias in (true, false)
            @test bwd_case(16, 8, 7, 2; fused, fused_glu, layer_norm_bias, use_bias=true)
        end
    end
    # 130² = 16900 tokens: two blocks of 16384, the second a tail of 516, so the weight gradients sum blocks.
    @testset "several blocks with a tail" begin
        @test bwd_case(16, 8, 130, 1; is_outgoing=false, use_bias=true, tol=1.0f-3)
    end
    @testset "the LayerNorm tile fits local memory" begin
        @test bwd_case(256, 32, 9, 1)
    end
    # The rule itself (KernelDispatch's Enzyme extension), in split mode as in `attention/op.gpu.test.jl`: Enzyme cannot
    # differentiate the Metal code around the op, so the cotangent is seeded by hand. It needs a KernelDispatch
    # whose rule accumulates into a `NamedTuple` of parameters (`_accumulate!`); an older one is skipped.
    @testset "through the Enzyme rule" begin
        ext = Base.get_extension(KernelDispatch, :KernelDispatchEnzymeExt)
        if ext === nothing || !isdefined(ext, :_accumulate!)
            @test_skip false
        else
            C, H, N, B = 8, 6, 5, 2
            plain = TriangleMultiplication(C, H; use_bias=true)
            kern = TriangleMultiplication(C, H; use_bias=true, use_kernel=true)
            ps, st = Lux.setup(Random.Xoshiro(1), plain)
            ps = perturb(ps)
            rng = Random.Xoshiro(2)
            x = randn(rng, Float32, C, N, N, B); w = randn(rng, Float32, C, N, N, B); mask = rand(rng, N, N, B) .< 0.8
            dx = zero(x); dps = Lux.fmap(zero, ps)
            Enzyme.autodiff(set_runtime_activity(Reverse), Const(refloss), Active, Const(plain), Const(st), Const(mask),
                Const(w), Duplicated(x, dx), Duplicated(ps, dps))
            dev(t) = Lux.fmap(a -> a isa Array ? DeviceArray(a) : a, t)
            xd, md, psd, std = DeviceArray(x), DeviceArray(mask), dev(ps), dev(st)
            f(m, x, mask, ps, st) = first(m(x, mask, ps, st))
            gx, gps = DeviceArray(zeros(Float32, size(x))), dev(Lux.fmap(zero, ps))
            fwd, rev = Enzyme.autodiff_thunk(ReverseSplitWithPrimal, Const{typeof(f)}, Duplicated, Const{typeof(kern)},
                Duplicated{typeof(xd)}, Const{typeof(md)}, Duplicated{typeof(psd)}, Const{typeof(std)})
            args = (Const(f), Const(kern), Duplicated(xd, gx), Const(md), Duplicated(psd, gps), Const(std))
            tape, _, shadow = fwd(args...)
            shadow .= DeviceArray(w)
            rev(args..., tape)
            @test relerr_(gx, dx) < 2.0f-4
            ref, got = Dict(leaves(dps)), Dict(leaves(gps))
            @test keys(ref) == keys(got)
            @test all(k -> relerr_(got[k], ref[k]) < 2.0f-4, keys(ref))
        end
    end
    @testset "deterministic" begin
        plain, kern, ps, st, x, mask = trimul_case(16, 8, 130, 1; use_bias=true)
        w = DeviceArray(randn(Random.Xoshiro(5), Float32, 16, 130, 130, 1))
        args = (kern, x, mask, ps, st)
        g1 = KernelDispatch.backward(TriMul(), LTAg.TriMulBlocked(), args, nothing, w)
        g2 = KernelDispatch.backward(TriMul(), LTAg.TriMulBlocked(), args, nothing, w)
        @test Array(g1[2]) == Array(g2[2])
        @test all(((a, b),) -> Array(a.second) == Array(b.second), zip(leaves(g1[4]), leaves(g2[4])))
    end
    @testset "declined calls throw, pointing to use_kernel=false" begin
        plain, kern, ps, st, x, mask = trimul_case(16, 8, 7, 1)
        ps16 = Lux.f16(ps)
        err = try
            KernelDispatch.backward(TriMul(), LTAg.TriMulBlocked(), (kern, Float16.(x), mask, ps16, st), nothing,
                Float16.(x))
        catch e
            e
        end
        @test err isa ArgumentError && occursin("use_kernel=false", err.msg)
    end
end
