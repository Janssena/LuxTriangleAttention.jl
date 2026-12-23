"""
    trimul_tunables(backend) -> NamedTuple

The tile and block sizes of `TriMul`'s `:default` kernel on this backend:

- `TB`: tokens per LayerNorm group, shrunk automatically until the group's local memory fits the device;
- `NT`: threads per LayerNorm group (a multiple of `TB`);
- `NTE`: threads per group of the elementwise stages;
- `nb`: tokens per block of the input and output stages. It bounds the `[nb, 4H]` projection and the other
  per-block workspaces: larger blocks mean fewer, larger GEMMs and more memory.
- `nblocks`: the number of token blocks `:functional` runs in a rolled loop under a Reactant trace. The default `1` runs it
  whole: blocks bound the memory and cost time, so they are opt-in. On jax-mps memory is lowest from 64 blocks on: it evaluates 64
  loop iterations at a time, so fewer can use more than none.

The default is the optimum measured on an Apple M1 Pro (docs/done/FEATURE_trimul_kernel.md). A backend extension
overloads it for its tag.
"""
trimul_tunables(::KernelDispatch.KernelBackend) = (TB=32, NT=256, NTE=256, nb=16384, nblocks=1)

"""
    trimul_contraction_type(backend, T, mode) -> Type

The storage type of `TriMul`'s `a`, `b` and contraction result `X` for data of type `T` in contraction `mode`
([`ContractionMode`](@ref)): the type the batched matrix product `X = a ⊗ b` runs in. The default is `Float32` on the
[`HalfSafe`](@ref) path, whose contraction overflows 16 bits, and `T` otherwise (a [`Folded`](@ref) contraction is in
range, and in 16 bits it halves the memory and traffic of `a`, `b` and `X`). A backend whose 16-bit batched product is
slow overloads it to say `Float32`: Metal.jl's runs 7× slower than its Float32 one at N = 512 (88 ms against 13 ms),
so `LuxTriangleAttentionMetalExt` widens there. The result is the same or better (the Float32 product is the more
accurate one), only wider.
"""
trimul_contraction_type(::KernelDispatch.KernelBackend, ::Type{T}, mode) where {T} = mode isa HalfSafe ? Float32 : T

const TRIMUL_TUNABLE_OVERRIDE = Ref{NamedTuple}(NamedTuple())

"""
    set_trimul_tunables!(; TB, NT, NTE, nb, nblocks)
    set_trimul_tunables!()

Override some of [`trimul_tunables`](@ref) for this process (the others keep the backend's values), or with no arguments
clear the override. For tuning on a new device (`test/bench/kernels/trimul_tune.bench.jl`): each combination of `TB`,
`NT` and `NTE` is a variant of its own, compiled on first use, while `nb` and `nblocks` are only host-side block sizes. A value the
device cannot run (a LayerNorm tile that does not fit its local memory) is shrunk, as for the default.
"""
function set_trimul_tunables!(; kw...)
    bad = setdiff(keys(kw), (:TB, :NT, :NTE, :nb, :nblocks))
    isempty(bad) || throw(ArgumentError("unknown TriMul tunable(s) $(collect(bad)); they are TB, NT, NTE, nb, nblocks"))
    TRIMUL_TUNABLE_OVERRIDE[] = NamedTuple(kw)
    return nothing
end

# The tunables in force: the backend's, with the process's override on top.
_trimul_tunables(be) = merge(trimul_tunables(be), TRIMUL_TUNABLE_OVERRIDE[])

"""
    _block_count(T, target) -> Int

The number of blocks a rolled loop over `T` tokens runs: the smallest divisor of `T` that is at least `target` (`T` if there is
none). A `stablehlo.while` needs equal blocks; `N²` always has the divisor `N`, so a prime-ish `N` still gets a bound.
"""
function _block_count(T::Integer, target::Integer)
    for d in max(target, 1):T
        T % d == 0 && return Int(d)
    end
    return Int(T)
end
