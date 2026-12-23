# `src/kernels/attention/common.jl`: how KernelDispatch sees attention's built-in kernels. Selection, the variant keys and their
# fallbacks (`nearest`), and the manifest. No GPU and no compiled kernel needed: binaries are stand-in files, copied and hashed but
# never opened. (KernelDispatch' own suite covers the op-generic mechanics.)

using Test, LuxTriangleAttention
import KernelDispatch
using KernelDispatch: KernelBinary
const LTA = LuxTriangleAttention
const SDPA = LTA.SDPA

# An isolated cache root, so these tests neither read nor clobber the user's real kernel cache.
const _REG_TMP = mktempdir()

function with_tmp_cache(f)
    old = get(ENV, "KERNELDISPATCH_CACHE", nothing)
    ENV["KERNELDISPATCH_CACHE"] = _REG_TMP
    # The live variant tables (`KernelDispatch.variants`) of the built-in kernels, put back afterwards.
    saved = [k => copy(KernelDispatch.variants(SDPA(), k)) for k in (LTA.FlashScalar(), LTA.FlashMMA())]
    sel = current_kernel(SDPA)
    try
        f()
    finally
        for (k, vs) in saved
            live = KernelDispatch.variants(SDPA(), k)
            empty!(live)
            merge!(live, vs)
        end
        use_kernel!(SDPA, sel)
        old === nothing ? delete!(ENV, "KERNELDISPATCH_CACHE") : (ENV["KERNELDISPATCH_CACHE"] = old)
    end
end

fake_bin(name) = (p = joinpath(mktempdir(), "$name.metallib"); write(p, rand(UInt8, 16)); p)
stand_ins(names) = Dict(n => KernelBinary(fake_bin(String(n)); threadgroup=32, abi=:ka, signature=false) for n in names)

key(; dtype=:Float32, dim=8, n=128, hb=true, hm=true) =
    LTA._attention_variant_key(LTA.FlashScalar(), getfield(Base, dtype), dim, n; hasbias=hb, hasmask=hm)

@testset "attention kernels" begin
    @testset "selection" begin
        # Both built-in kernels are registered by `__init__`, `:default` selected.
        names = [k.name for k in list_kernels(SDPA)]
        @test [:default, :flash_mma] ⊆ names
        prev = current_kernel(SDPA)
        try
            @test KernelDispatch.use_kernel!(SDPA, :flash_mma) === :flash_mma
            @test current_kernel(SDPA) === :flash_mma
            @test KernelDispatch.use_kernel!(:sdpa, :default) === :default          # by op name
            @test KernelDispatch.current_kernel(SDPA) === :default
            @test use_kernel! === KernelDispatch.use_kernel!                  # re-exported, not a second function
            @test_throws ArgumentError KernelDispatch.use_kernel!(SDPA, :not_registered)
            @test_throws ArgumentError KernelDispatch.use_kernel!(:no_such_op, :default)
        finally
            use_kernel!(SDPA, prev)
        end
    end

    @testset "variant keys and their fallbacks" begin
        op, k = SDPA(), LTA.FlashScalar()
        near(ks, q) = KernelDispatch.nearest(op, k, ks, q)
        # What `tune_flash_kernel!(lengths; dim)` registers per length: dtype, head dim, the tuned
        # length, bias/mask presence. The attention geometry (outer extent, heads) is not a key.
        @test key(n=100) == (:Float32, 8, 100, true, true)
        # A call runs the closest tuned length (absolute distance), ties to the larger.
        ln = [key(n=256), key(n=512)]
        @test near(ln, key(n=300)) == key(n=256)
        @test near(ln, key(n=400)) == key(n=512)
        @test near(ln, key(n=384)) == key(n=512)        # equidistant: the larger
        @test near(ln, key(n=64)) == key(n=256)
        @test near(ln, key(n=2000)) == key(n=512)
        @test near([key(n=256), key(n=512), key(n=768), key(n=1024)], key(n=700)) == key(n=768)
        # A different dtype, head dim or bias/mask presence is a different binary: never substituted.
        @test near(ln, key(dtype=:Float16)) === nothing
        @test near(ln, key(dim=16)) === nothing
        @test near(ln, key(hb=false)) === nothing
        # A key of the former (geometry-keyed) shape is never taken for one of the current shape.
        @test near([(:Float32, 8, 128, 128, 0, true, true)], key()) === nothing
    end

    @testset "the manifest survives a restart, unless the kernel sources changed" begin
        with_tmp_cache() do
            op, k = SDPA(), LTA.FlashScalar()
            empty!(KernelDispatch.variants(op, k))
            KernelDispatch.add_variant!(op, k, key(); stand_ins((:fwd, :dq, :dk, :dv))...)
            KernelDispatch.add_variant!(op, k, key(dim=16); stand_ins((:fwd, :dq, :dk, :dv))...)
            snapshot = copy(KernelDispatch.variants(op, k))
            @test length(snapshot) == 2
            # Binaries were copied into the cache, so they survive their originals moving.
            @test all(b -> startswith(b.file, _REG_TMP), [b for v in values(snapshot) for b in values(v)])

            empty!(KernelDispatch.variants(op, k))
            KernelDispatch.register_kernel!(op, k)
            @test KernelDispatch.variants(op, k) == snapshot

            # Built from other kernel sources: the registry holds COPIES of the binaries, so an
            # edited kernel would otherwise keep being served from it. Dropped, to be re-tuned.
            path = joinpath(KernelDispatch.cache_dir(op), "default", "manifest.toml")
            write(path, replace(read(path, String),
                "source_tag = \"$(KernelDispatch.source_tag(k))\"" => "source_tag = \"stale\""))
            empty!(KernelDispatch.variants(op, k))
            KernelDispatch.register_kernel!(op, k)
            @test isempty(KernelDispatch.variants(op, k))
        end
    end
end

@testset "compiled preferences" begin
    @test_logs LTA.check_compiled_preferences()           # this session: what it was compiled with is what is set
    flipped = (deterministic_dbias=(true, false), scale_in_scores=(true, true), output_residual=(false, false))
    @test_logs (:warn, r"compiled with deterministic_dbias = true, but the preference is false") LTA.check_compiled_preferences(flipped)
end
