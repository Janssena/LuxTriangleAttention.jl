# Mirrors `src/kernels/attention/`: `op` and `stage_args` are backend-agnostic where the concept allows it; `default/` and `mma/` need SOME device to launch a `@kernel` at all and use the machine's GPU for that, but what is
# under test there is the kernel's own math, not the backend's launch machinery (see `backward.gpu.test.jl`'s header, and contrast
# `test/ext/metal/`). The tuning tests are `test/kernels/tune.test.jl` (no device: every backend callback is a mock) and, on a
# real device, `test/ext/metal/tune.test.jl`.

selected("attention_common") && @testset verbose = VERBOSE "common" begin
    include("common.test.jl")
end

selected("attention_op"; backend=(:cpu, :reactant)) && @testset verbose = VERBOSE "op" begin
    include("op.test.jl")
end

selected("attention_op"; backend=:gpu) && @testset verbose = VERBOSE "op, on the GPU" begin
    include("op.gpu.test.jl")
end

selected("stage_args") && @testset verbose = VERBOSE "stage_args" begin
    include("stage_args.test.jl")
end

selected("attention_default"; backend=:gpu) && @testset verbose = VERBOSE "default" begin
    include("default/runtests.jl")
end

selected("attention_mma"; backend=:gpu) && @testset verbose = VERBOSE "mma" begin
    include("mma/runtests.jl")
end
