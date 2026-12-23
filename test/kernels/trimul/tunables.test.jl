# `src/kernels/trimul/tunables.jl`: the backend's tile and block sizes, the per-process override, and the type the contraction
# runs in. No device: the CPU backend tag stands in (it takes the defaults).

using Test, LuxTriangleAttention
import KernelDispatch
const LTAtu = LuxTriangleAttention

@testset "tunables" begin
    be = KernelDispatch.CPUBackend()
    @test keys(LTAtu.trimul_tunables(be)) == (:TB, :NT, :NTE, :nb, :nblocks)
    @test LTAtu._trimul_tunables(be) == LTAtu.trimul_tunables(be)
    @test LTAtu.trimul_tunables(be).nblocks == 1                        # traced blocks are opt-in
    try
        LTAtu.set_trimul_tunables!(; nb=64)
        @test LTAtu._trimul_tunables(be).nb == 64                       # overridden
        @test LTAtu._trimul_tunables(be).TB == LTAtu.trimul_tunables(be).TB   # the others keep the backend's
        LTAtu.set_trimul_tunables!()
        @test LTAtu._trimul_tunables(be) == LTAtu.trimul_tunables(be)       # no arguments: cleared
        @test_throws ArgumentError LTAtu.set_trimul_tunables!(; blocks=4)
    finally
        LTAtu.set_trimul_tunables!()
    end
end

@testset "block count" begin
    @test LTAtu._block_count(512^2, 64) == 64
    @test LTAtu._block_count(509^2 * 2, 64) == 509          # prime N: the divisor N, not one block
    @test LTAtu._block_count(100, 7) == 10
    @test LTAtu._block_count(100, 1) == 1
    @test LTAtu._block_count(100, 0) == 1
    @test LTAtu._block_count(30, 500) == 30                  # more blocks than tokens: one token each
end

@testset "the contraction type" begin
    be = KernelDispatch.CPUBackend()
    @test LTAtu.trimul_contraction_type(be, Float16, LTAtu.HalfSafe()) === Float32     # overflows 16 bits
    @test LTAtu.trimul_contraction_type(be, Float16, LTAtu.Folded(2)) === Float16      # in range
    @test LTAtu.trimul_contraction_type(be, Float32, LTAtu.HalfSafe()) === Float32
end
