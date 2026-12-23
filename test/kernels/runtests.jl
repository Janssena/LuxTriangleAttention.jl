# Mirrors `src/kernels/`: each `<file>.test.jl` tests `src/kernels/<file>.jl`, and each subfolder (`attention/`, `trimul/`)
# has its own `runtests.jl`.
#
# `<file>.gpu.test.jl` needs the machine's GPU backend (found by `support/backend_gpu.jl`; the tests use only its adapter's names,
# `test/ext/<backend>/backend.jl`). Everything that traces with Reactant is in `test/ext/reactant/`, and what is specific to one GPU
# backend in `test/ext/<backend>/`.
#
# `reference_sdpa` (`test/support/sdpa_reference.jl`) is not included here: it is shared with
# `test/layers/` and `test/ext/`, so `test/runtests.jl` includes it ahead of everything.
#
# Each unit is tagged with its component and the backends it needs (see `test/sections.jl`). Order matters:
# "device" must run with no backend loaded, and it does because nothing before it asks for one.

selected("device") && @testset verbose = VERBOSE "device" begin
    include("device.test.jl")
end

@testset verbose = VERBOSE "attention" begin
    include("attention/runtests.jl")
end

@testset verbose = VERBOSE "trimul" begin
    include("trimul/runtests.jl")
end

selected("verify") && @testset verbose = VERBOSE "verify" begin
    include("verify.test.jl")
end

selected("launch"; backend=:gpu) && @testset verbose = VERBOSE "launch" begin
    include("launch.gpu.test.jl")
end

selected("tune") && @testset verbose = VERBOSE "tune" begin
    include("tune.test.jl")
end
