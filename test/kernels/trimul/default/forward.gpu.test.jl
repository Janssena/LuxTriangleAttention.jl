# `src/kernels/trimul/default/forward.jl` and `kernel.jl`: `TriMulBlocked` on the machine's GPU against the layer's own forward on
# the same device: every direction, mask shape, batch size, parameter layout and bias setting it covers, a problem of several token
# blocks with a tail, and a channel count whose LayerNorm tile has to shrink to fit local memory; then 16-bit data (Float16 and
# BFloat16, in every contraction mode). The helpers (`trimul_case`, `check_case`) are `runtests.jl`'s.

@testset "TriMul :default against the layer" begin
    @testset "direction, mask, batch, bias" begin
        for is_outgoing in (true, false), maskshape in (:full, :shared, :none), B in (1, 2), use_bias in (true, false)
            @test check_case(32, 24, 37, B; is_outgoing, maskshape, use_bias)
        end
    end
    @testset "parameter layouts" begin
        for fused in (true, false), fused_glu in (true, false), layer_norm_bias in (true, false)
            @test check_case(32, 16, 21, 2; fused, fused_glu, layer_norm_bias, use_bias=true)
        end
    end
    # T = 130²·1 = 16900 tokens: with the block pinned to nb = 4096 (a backend's tuned `nb` can exceed T), four full
    # blocks and a tail of 516.
    @testset "several blocks with a tail" begin
        LTAg.set_trimul_tunables!(; nb=4096)
        try
            @test LTAg._trimul_tunables(backend_tag()).nb < 130^2
            @test check_case(16, 8, 130, 1; is_outgoing=false)
        finally
            LTAg.set_trimul_tunables!()
        end
    end
    # C = 256: a [257, 32] Float32 tile and its reduction buffers take 33 KiB, more than Metal's 32 KiB of
    # threadgroup memory, so there the tile shrinks (CUDA's 48 KiB of static shared memory holds it).
    @testset "the LayerNorm tile fits local memory" begin
        p = LTAg._trimul_point(backend_tag(), 256, 32)
        @test 4 * (257 * p.TB + p.NT + 2p.TB) <= LTAg.KernelDispatch.device_caps(backend_tag()).max_shmem
        @test check_case(256, 32, 19, 1)
    end
end

# 16-bit data: the kernel against the layer's own forward in the same precision (their roundings differ in the order
# of the 16-bit matrix products, hence the tolerance), and against Float32 on the rounded inputs. The contraction
# modes: `HalfSafe` (unscaled parameters; the layer contracts in Float32), `Folded` (pre-scaled parameters), and a
# problem whose contraction overflows Float16 unless it is done in Float32.
@testset "16-bit data" begin
    cast(T, t) = Lux.fmap(a -> a isa Array{Float32} ? T.(a) : a, t)
    function half_case(T, C, H, N, B; fold=nothing, xscale=1.0f0, maskshape=:full, kw...)
        plain, kern, ps, st, x, mask = trimul_case(C, H, N, B; maskshape, kw...)
        ps, st = Lux.fmap(Array, ps), Lux.fmap(Array, st)
        x = xscale .* Array(x)
        if fold !== nothing
            ps, st = LTAg.fold_trimul(ps, st, fold)
        end
        dev(t) = Lux.fmap(a -> a isa Array ? DeviceArray(a) : a, t)
        ps16, st16, x16 = dev(cast(T, ps)), dev(st), DeviceArray(T.(x))
        r, _ = plain(x16, mask, ps16, st16)
        y, _ = kern(x16, mask, ps16, st16)
        # Float32 on the rounded values (the plain layer is only exact enough away from overflow)
        ref32, _ = plain(DeviceArray(Float32.(Array(x16))), mask, dev(cast(Float32, cast(T, ps))), st16)
        @test y isa DeviceArray && eltype(y) === T
        @test all(isfinite, Array(y))
        return relerr_max(y, r), relerr_max(y, ref32), relerr_max(r, ref32)
    end
    for T in (Float16, BFloat16)
        tol = T === Float16 ? 5.0f-3 : 3.0f-2      # measured: 1.6e-3 and 1.3e-2 at worst
        @testset "$T" begin
            @testset "HalfSafe, direction, mask, bias" begin
                for is_outgoing in (true, false), maskshape in (:full, :none), use_bias in (true, false)
                    kr, k32, r32 = half_case(T, 32, 24, 21, 2; is_outgoing, maskshape, use_bias)
                    @test kr < tol
                    @test k32 < max(tol, 3 * r32)
                end
            end
            @testset "parameter layouts" begin
                for fused in (true, false), fused_glu in (true, false), layer_norm_bias in (true, false)
                    kr, = half_case(T, 32, 16, 17, 1; fused, fused_glu, layer_norm_bias, use_bias=true)
                    @test kr < tol
                end
            end
            @testset "Folded" begin
                kr, = half_case(T, 32, 24, 21, 2; fold=2, use_bias=true)
                @test kr < tol
            end
            @testset "several blocks with a tail" begin
                kr, = half_case(T, 16, 8, 130, 1; is_outgoing=false)
                @test kr < tol
            end
        end
    end
    @testset "Float16 contraction that overflows" begin
        # |X| ~ 1e5 in Float16 unless the contraction runs in Float32 (src/precision.jl)
        kr, k32, r32 = half_case(Float16, 32, 24, 48, 1; xscale=60.0f0)
        @test kr < 5.0f-2
        @test k32 < 0.1
    end
end
