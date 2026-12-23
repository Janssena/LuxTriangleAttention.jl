# `src/kernels/attention/mma/tune.jl`: the entry point's argument checks, and the same registration contract as
# `default/tune.gpu.test.jl`. (Calibration and binary builds are also exercised end to end by the forward and backward tests,
# which tune lazily.)

@testset "head dim not a multiple of 8 is refused" begin
    @test_throws ArgumentError tune_flash_mma!(16; dim=12)
end

@testset "tune_flash_mma! registers every specialisation, once" begin
    hd, n = 16, 24
    T = first(MMA_TYPES)                       # a storage type the device's matrix units take as it is
    vs = tune_flash_mma!(n; dim=hd, T)
    key(hb, hm) = LuxTriangleAttention._attention_variant_key(LuxTriangleAttention.FlashMMA(), T, hd, n; hasbias=hb, hasmask=hm)
    @test all(haskey(vs, key(hb, hm)) for hb in (true, false), hm in (true, false))
    @test Set(keys(LuxTriangleAttention.flash_mma_config(T, hd, n))) == Set(LuxTriangleAttention.tune_stages(LuxTriangleAttention.FlashMMA()))
    before = copy(vs)
    @test tune_flash_mma!(n; dim=hd, T) == before
end
