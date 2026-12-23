# The MEMORY of a traced `TriMul` forward in token blocks, in units of `N²·C·4` bytes (test/bench/kernels/trimul_peak.jl, one
# process per row: MLX never resets its peak). The numbers are tests of jax-mps as much as of this package: it evaluates 64 loop
# iterations at a time, so how well blocks bound the memory depends on it; if it changes, this fails (docs/FEATURE_trimul_chunking.md
# §2.1). Measured on an Apple M1 Pro at N = 256 (C = H = 128, Float32, with a mask), with the bounds' headroom:
#
#   plain layer 19.0 | `:functional` 12.0, 64 blocks 6.3, 256 blocks 5.0

using Test

@testset "Peak memory of the blocked TriMul (jax-mps)" begin
    if isnothing(traced_client())
        @warn "no jax-mps client; skipping the peak memory tests" maxlog = 1
    else
        script = joinpath(@__DIR__, "..", "..", "bench", "kernels", "trimul_peak.jl")
        function units(variant, blocks; N=256)
            out = read(`$(Base.julia_cmd()) --project=$(Base.active_project()) $script $N $variant $blocks`, String)
            return parse(Float64, match(r"\(([\d.]+) units\)", out).captures[1])
        end
        @test units("functional", 64) < 8                         # against 12 unblocked, 19 for the plain layer
    end
end
