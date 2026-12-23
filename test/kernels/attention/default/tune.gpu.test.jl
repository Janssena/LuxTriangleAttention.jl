# `src/kernels/attention/default/tune.jl`: the entry point registers every bias/mask specialisation of the length it was asked
# for, with one configuration per stage, and a second call finds them and tunes nothing. (The numbers of the tuned kernels are
# `forward.gpu.test.jl` and `backward.gpu.test.jl`.)

@testset "tune_flash_kernel! registers every specialisation, once" begin
    hd, n, T = 8, 24, Float32
    vs = tune_flash_kernel!(n; dim=hd, T)
    key(hb, hm) = LuxTriangleAttention._attention_variant_key(LuxTriangleAttention.FlashScalar(), T, hd, n; hasbias=hb, hasmask=hm)
    @test all(haskey(vs, key(hb, hm)) for hb in (true, false), hm in (true, false))
    @test Set(keys(LuxTriangleAttention.flash_config(T, hd, n))) == Set(LuxTriangleAttention.tune_stages(LuxTriangleAttention.FlashScalar()))
    before = copy(vs)
    @test tune_flash_kernel!(n; dim=hd, T) == before
end
