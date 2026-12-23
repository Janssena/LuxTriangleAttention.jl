# `src/kernels/trimul/op.jl` on the machine's GPU: the calls `TriMul` declines (they must run the layer's forward, not fail).
# The helpers (`trimul_case`) are `runtests.jl`'s.

@testset "TriMul declines, the layer's forward runs" begin
    plain, kern, ps, st, x, mask = trimul_case(32, 16, 13, 1)
    # Float16 data with Float32 parameters (mixed precision)
    x16 = Float16.(x)
    @test Array(first(kern(x16, mask, ps, st))) ≈ Array(first(plain(x16, mask, ps, st)))
    # Float64
    ps64, x64 = Lux.fmap(a -> a isa Array ? a : a, ps), x
    @test size(first(kern(x64, mask, ps64, st))) == size(x)
end
