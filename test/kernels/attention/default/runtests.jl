# Mirrors `src/kernels/attention/default/`. `forward`, `backward` and `tune` need SOME device to launch a `@kernel` at all and use the
# machine's GPU for that, but what is under test is the kernel's own math, not the backend's launch machinery (see
# `backward.gpu.test.jl`'s header, and contrast `test/ext/metal/`).

@testset verbose = VERBOSE "forward" begin
    include("forward.gpu.test.jl")
end

@testset verbose = VERBOSE "backward" begin
    include("backward.gpu.test.jl")
end

@testset verbose = VERBOSE "tune" begin
    include("tune.gpu.test.jl")
end
