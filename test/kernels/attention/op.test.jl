# `src/kernels/attention/op.jl`: the `SDPA` op without a device. How operands become a binary's arguments, and the forward
# parity of every host routing path. (The registered kernels' numbers are `default/` and `mma/`; the exact argument lists
# `stage_args.test.jl`; selection, keys and the manifest `common.test.jl`.)

using Test, Random, LuxTriangleAttention
const LTA = LuxTriangleAttention

@testset "SDPA operands" begin
    @testset "a bias converted to 16-bit saturates instead of overflowing" begin
        # OpenFold / Boltz fold the mask into the bias as `1e9·(mask - 1)`: `-Inf` in Float16.
        @test Float16(-1f9) == -Inf16
        lo = LTA.mask_value(Float16)
        @test LTA._to_storage(Float16, Float32[-1f9, 3, 1f9, -Inf, -2]) == Float16[lo, 3, -lo, lo, -2]
        @test eltype(LTA._to_storage(LTA.BFloat16, Float32[-1f9])) === LTA.BFloat16
        @test Float32(only(LTA._to_storage(LTA.BFloat16, Float32[-1f9]))) ≈ -1f9 rtol = 1e-2   # in range
        # Through `_sdpa_prep`: a Float32 bias beside Float16 activations.
        q = rand(Float16, 8, 2, 6, 6, 1)
        bias = fill(-1f9, 6, 6, 2, 1, 1)
        _, _, _, _, b, _ = LTA._sdpa_prep(q, q, q, nothing, bias, true)
        @test eltype(b) === Float16 && all(==(lo), b)
    end

    @testset "operands as the binaries read them" begin
        q, k, v = (rand(Float32, 8, 2, 6, 6, 1) for _ in 1:3)
        bias, mask = rand(Float32, 6, 6, 2, 1, 1), rand(Bool, 6, 1, 1, 6, 1)
        # A KEEP mask becomes a DROP mask `[Nq, Nj, B]`; the bias `[Nq, Nq, H, B]`.
        _, _, _, m, b, d = LTA._sdpa_prep(q, k, v, mask, bias, true)
        @test m == .!reshape(mask, 6, 6, 1)
        @test size(b) == (6, 6, 2, 1)
        @test (d.hasbias, d.hasmask) == (true, true)
        # Absent: a 1-element placeholder for a kernel with specialisations, else full size.
        _, _, _, m, b, d = LTA._sdpa_prep(q, k, v, nothing, nothing, true)
        @test length(b) == 1 && length(m) == 1 && !d.hasbias && !d.hasmask
        _, _, _, m, b, _ = LTA._sdpa_prep(q, k, v, nothing, nothing, false)
        @test size(b) == (6, 6, 2, 1) && iszero(b)
        @test size(m) == (6, 6, 1) && !any(m)                      # all-live
        # A plain `[hd, H, N, B]` sequence runs at rank 5 with an outer extent of one.
        q4 = rand(Float32, 8, 2, 6, 3)
        q5, = LTA._sdpa_prep(q4, q4, q4, nothing, nothing, true)
        @test size(q5) == (8, 2, 6, 1, 3)
        @test_throws ArgumentError LTA._sdpa_prep(Float64.(q), k, v, nothing, nothing, true)
    end
end

# Forward parity of every SDPA routing path in `src/kernels/attention/op.jl` and `src/layers/chunk.jl`
# against `_sdpa_default` (= `Lux.scaled_dot_product_attention`).
#
# The paths exist only to keep the score tensor small: chunking slices dim 4, a device kernel tiles the keys inside a
# pre-compiled binary. None of them may change the result, so this pins them all to the one reference.
#
# `_chunked_sdpa` is exact (it reassociates nothing). `SDPA()`'s return shape is unconditional, `(output, lse)`, but `lse` is
# `nothing` on the host path, where there is no reverse rule to feed a residual to; a plain host `Array` always resolves to
# `CPUBackend`, which is what every test here uses. `reference_sdpa` (`test/support/sdpa_reference.jl`) is an independent
# ground truth for `lse`; a REGISTERED device kernel's own residual is checked in `test/kernels/launch.gpu.test.jl` and
# `test/ext/reactant/kernel_launch.test.jl`, and the same paths traced by Reactant in `test/ext/reactant/sdpa_op.test.jl`.

@testset "SDPA path parity" begin
    rng = Random.Xoshiro(42)
    T = Float32
    hd, H, N, B = 8, 4, 8, 1

    q = randn(rng, T, hd, H, N, N, B)
    k = randn(rng, T, hd, H, N, N, B)
    v = randn(rng, T, hd, H, N, N, B)
    bias = randn(rng, T, N, N, H, 1, B)          # [Nk, Nq, H, 1, B]
    # Sparse holes only: a fully-masked row softmaxes over all -Inf to NaN, and NaN ≈ NaN is false.
    mask = fill(true, N, 1, 1, N, B)
    mask[2, :, :, 3, :] .= false
    mask[5, :, :, 6, :] .= false

    for (mname, m, b) in (("no mask/bias", nothing, nothing),
        ("bias only", nothing, bias),
        ("mask + bias", mask, bias))
        @testset "$mname" begin
            ref = LuxTriangleAttention._sdpa_default(q, k, v, m, b)
            ref_out, _ = reference_sdpa(q, k, v, m, b)
            @test ref_out ≈ ref   # reference_sdpa agrees with LuxLib's own output

            @test LuxTriangleAttention._chunked_sdpa(4, q, k, v, m, b) ≈ ref

            # A plain host `Array` always resolves to `CPUBackend`, so `SDPA()` runs
            # `_sdpa_default` here REGARDLESS of which kernel is selected — see `SDPA`'s docstring.
            # It returns the `(output, lse)` pair unconditionally, with
            # `lse === nothing` on this path because there is no reverse rule to feed a residual to.
            host_out, host_lse = LuxTriangleAttention.SDPA()(q, k, v, m, b)
            @test host_out ≈ ref rtol = 1.0f-5
            @test host_lse === nothing
        end
    end
end
