# Mirrors `src/kernels/trimul/`: the `TriMul` op (`op`, `common`, `params`, `tunables`) without a device, and its two kernels,
# `default/` (`TriMulBlocked`) and `functional/` (`TriMulFunctional`), on the machine's GPU.
#
# The GPU files share `trimul_case`: a layer with and without the kernel, perturbed parameters (so a dropped or misplaced term
# shows), and the operands moved to the device.

selected("trimul_op"; backend=:cpu) && @testset verbose = VERBOSE "op" begin
    include("op.test.jl")
end

selected("trimul_common") && @testset verbose = VERBOSE "common" begin
    include("common.test.jl")
    include("params.test.jl")
    include("tunables.test.jl")
end

if selected("trimul_op"; backend=:gpu) || selected("trimul_default"; backend=:gpu) || selected("trimul_functional"; backend=:gpu)
    using Random, Enzyme
    using BFloat16s: BFloat16
    import LuxTriangleAttention: Lux
    const LTAg = LuxTriangleAttention

    # Perturbed LayerNorm affines and biases, so a dropped or misplaced term shows.
    perturb(ps) = Lux.fmap(a -> a isa Array{Float32} ? a .+ 0.3f0 .* randn(Random.Xoshiro(length(a)), Float32, size(a)) : a, ps)
    relerr_max(y, r) = maximum(abs.(Array(y) .- Array(r))) / maximum(abs.(Array(r)))

    function trimul_case(C, H, N, B; maskshape=:full, seed=1, kw...)
        plain = TriangleMultiplication(C, H; kw...)
        kern = TriangleMultiplication(C, H; use_kernel=true, kw...)
        ps, st = Lux.setup(Random.Xoshiro(seed), plain)
        ps = perturb(ps)
        rng = Random.Xoshiro(1000 + N + seed)
        x = randn(rng, Float32, C, N, N, B)
        mask = maskshape === :full ? rand(rng, N, N, B) .< 0.8 :
               maskshape === :shared ? rand(rng, N, N) .< 0.8 : nothing
        # The state too: `LayerNormNoBias` keeps its frozen bias there.
        dev(t) = Lux.fmap(a -> a isa Array ? DeviceArray(a) : a, t)
        maskd = mask === nothing ? nothing : DeviceArray(mask)
        return plain, kern, dev(ps), dev(st), DeviceArray(x), maskd
    end

    function check_case(C, H, N, B; tol=1.0e-5, kw...)
        plain, kern, ps, st, x, mask = trimul_case(C, H, N, B; kw...)
        r, _ = plain(x, mask, ps, st)
        y, st2 = kern(x, mask, ps, st)
        @test y isa DeviceArray
        @test size(y) == size(r)
        @test st2 == st
        return relerr_max(y, r) < tol
    end

    selected("trimul_op"; backend=:gpu) && @testset verbose = VERBOSE "op, on the GPU" begin
        include("op.gpu.test.jl")
    end

    selected("trimul_default"; backend=:gpu) && @testset verbose = VERBOSE "default" begin
        @testset verbose = VERBOSE "forward" begin
            include("default/forward.gpu.test.jl")
        end
        @testset verbose = VERBOSE "backward" begin
            include("default/backward.gpu.test.jl")
        end
    end

    selected("trimul_functional"; backend=:gpu) && @testset verbose = VERBOSE "functional" begin
        include("functional/kernel.gpu.test.jl")
    end
end
