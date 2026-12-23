# `src/kernels/trimul/op.jl` without a device: the host route, which calls the kernels decline, and why (the forward's and the
# backward's reasons). The kernels' numbers are `default/` and `functional/`.

using Test, Random, LuxTriangleAttention
using BFloat16s: BFloat16
import LuxTriangleAttention: Lux
import KernelDispatch
const LTAtm = LuxTriangleAttention

tm_problem(; kw...) = begin
    l = TriangleMultiplication(16, 12; kw...)
    ps, st = Lux.setup(Random.Xoshiro(3), l)
    x = randn(Random.Xoshiro(4), Float32, 16, 7, 7, 2)
    mask = rand(Random.Xoshiro(5), Bool, 7, 7, 2)
    l, ps, st, x, mask
end

@testset "TriMul on the host" begin
    l, ps, st, x, mask = tm_problem()
    lk = TriangleMultiplication(16, 12; use_kernel=true)
    @test l.use_kernel === LTAtm.static(false)
    @test lk.use_kernel === LTAtm.static(true)
    ref = first(l(x, mask, ps, st))
    # Host arrays run the layer's own forward, through the op or not.
    @test first(lk(x, mask, ps, st)) == ref
    @test TriMul()(l, x, mask, ps, st) == ref
    @test_nowarn @inferred lk(x, mask, ps, st)
end

@testset "what the kernel declines" begin
    why(l, x, mask, ps, st) = LTAtm._trimul_unsupported(l, x, mask, ps, st)
    l, ps, st, x, mask = tm_problem()
    @test why(l, x, mask, ps, st) === nothing
    @test why(l, x, nothing, ps, st) === nothing
    @test why(l, x, mask[:, :, 1], ps, st) === nothing                  # a shared [N, N] mask
    @test occursin("parameters", why(l, Float16.(x), mask, ps, st))        # 16-bit data, Float32 parameters
    @test why(l, Float16.(x), mask, Lux.f16(ps), st) === nothing
    @test why(l, BFloat16.(x), mask, Lux.fmap(a -> a isa AbstractArray ? BFloat16.(a) : a, ps), st) === nothing
    @test occursin("Float32, Float16", why(l, Float64.(x), mask, Lux.f64(ps), st))
    @test occursin("parameters", why(l, x, mask, Lux.f64(ps), st))
    @test occursin("mask", why(l, x, Float32.(mask), ps, st))
    @test occursin("mask", why(l, x, mask[1:6, :, :], ps, st))
    psf, stf = LTAtm.fold_trimul(ps, st, 2)
    @test why(l, x, mask, psf, stf) === nothing                         # folded parameters run in the kernel
    # Gates other than the sigmoid.
    lt = TriangleMultiplication(16, 12)
    glu = lt.core.glu_ab.layer
    relu_glu = LTAtm.GatedLinearUnit(glu.fused, Lux.relu, glu.linear, glu.gate, glu.out_chn)
    core = lt.core
    lr = TriangleMultiplication(lt.layer_norm, LTAtm.TriMulCore(core.fused, core.is_outgoing,
        LTAtm.ChannelsLast(relu_glu), core.glu_a, core.glu_b, core.layer_norm_out, core.glu_out, core.chn_hidden))
    @test occursin("sigmoid", why(lr, x, mask, ps, st))
end

@testset "the backward declines what it does not cover" begin
    l, ps, st, x, mask = tm_problem()
    lk = TriangleMultiplication(16, 12; use_kernel=true)
    why(args...) = LTAtm._trimul_bwd_unsupported(args...)
    @test why(lk, x, mask, ps, st, x) === nothing
    @test occursin("Float32", why(lk, Float16.(x), mask, Lux.f16(ps), st, Float16.(x)))
    psf, stf = LTAtm.fold_trimul(ps, st, 2)
    @test occursin("fold", why(lk, x, mask, psf, stf, x))
    @test occursin("cotangent", why(lk, x, mask, ps, st, x[:, 1:3, :, :]))
end
