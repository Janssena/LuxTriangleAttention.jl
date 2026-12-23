# What both `TriMul` kernels share: the variant keys and tunable points, the stage tables and argument lists (the one place the
# stage binaries' arguments are written), and the contraction's derivatives.

KernelDispatch.@default_kernel TriMul TriMulBlocked()

const _TRIMUL_KEY_FORMAT = "t2"

# The tunables for this backend, with the LayerNorm tile shrunk until its local memory fits the device:
# `[D + 1, TB]` + `[NT]` + `[2, TB]` Float32 for the larger of C and H.
function _trimul_point(be, C, H)
    p = _trimul_tunables(be)
    D, shmem = max(C, H), device_caps(be).max_shmem
    TB = p.TB
    while TB > 1 && 4 * ((D + 1) * TB + p.NT + 2TB) > shmem
        TB ÷= 2
    end
    return merge(p, (; TB))
end

# Variant key: storage type of the data, of a/b/X, channels, hidden channels, the compiled tunables and whether a bias /
# mask is present (absent operands are separate binaries that never read them).
_trimul_key(T, Ta, C, H, p, hb, hm) = (nameof(T), nameof(Ta), C, H, p.TB, p.NT, p.NTE, hb, hm)
_storage(name::Symbol) = name === :BFloat16 ? BFloat16 : getfield(Base, name)

"""
    trimul_args(Val(stage), a, s) -> Tuple

The arguments of one `TriMul` stage binary, in slot order — the one place they are written. `a` holds the buffers
by role (`xn`, `x`, `γi`, `βi`, `y`, `X`, `γo`, `βo`, `a`, `b`, `P`, `bias`, `mask`, `out`, `V`, `G`, `bo`, `bg`;
an output is an `InOutArray`), `s` the scalars (`t0`, `n`, `T`, `C`, `mmod`, `εi`, `εo`). The order is
[`trimul_argtypes`](@ref)'s.
"""
trimul_args(::Val{:ln_in}, a, s) = (a.xn, a.x, a.γi, a.βi, s.t0, s.n, s.C, s.εi)
trimul_args(::Val{:ln_out}, a, s) = (a.y, a.X, a.γo, a.βo, s.t0, s.n, s.T, s.εo)
trimul_args(::Val{:glu}, a, s) = (a.a, a.b, a.P, a.bias, a.mask, s.t0, s.n, s.T, s.mmod)
trimul_args(::Val{:gate}, a, s) = (a.out, a.V, a.G, a.bo, a.bg, s.t0, s.n)

# The tunables of the backward stages: the LayerNorm backward holds TWO `[D + 1, TB]` tiles (the input and the
# cotangent) and two reduction buffers, so its tile shrinks further than the forward's.
function _trimul_bwd_point(be, C, H)
    p = _trimul_tunables(be)
    D, shmem = max(C, H), device_caps(be).max_shmem
    TB = p.TB
    while TB > 1 && 4 * (2 * (D + 1) * TB + 2 * p.NT + 4TB) > shmem
        TB ÷= 2
    end
    return merge(p, (; TB))
end

# Variant key of the backward's binaries (`:bwd` marks it; its Float32 is the only type it covers).
_trimul_bwd_key(C, H, p, hb, hm) = (:bwd, :Float32, C, H, p.TB, p.NT, p.NTE, hb, hm)

"""
    trimul_args(Val(stage), a, s) -> Tuple

For the backward stages `:gate_bwd`, `:glu_bwd`, `:ln_out_bwd` and `:ln_in_bwd`, the roles are `V`, `G`, `dout`, `bo`, `bg`
(gate), `P`, `da`, `db`, `bias`, `mask` (GLU), `dx`, `xin`, `dy`, `dy2`, `γ`, `part` (LayerNorm; `dx` an `InOutArray`, `dy2` added to `dy` by `:ln_in_bwd` only) and the scalars
`t0`, `n`, `T`, `mmod`, `ldx`, `dyoff`, `ε`.
"""
trimul_args(::Val{:gate_bwd}, a, s) = (a.V, a.G, a.dout, a.bo, a.bg, s.t0, s.n)
trimul_args(::Val{:glu_bwd}, a, s) = (a.P, a.da, a.db, a.bias, a.mask, s.t0, s.n, s.T, s.mmod)
trimul_args(::Val{:ln_out_bwd}, a, s) = (a.dx, a.xin, a.dy, a.dy2, a.γ, a.part, s.t0, s.n, s.ldx, s.dyoff, s.ε)
trimul_args(::Val{:ln_in_bwd}, a, s) = (a.dx, a.xin, a.dy, a.dy2, a.γ, a.part, s.t0, s.n, s.ldx, s.dyoff, s.ε)

# dA, dB of the contraction `X = a ⊗ b`, the transposes of `_contract`'s products (planes `[N, N, B·H]`).
#   outgoing  X = A·Bᵀ per plane:  dA = dX·B,   dB = dXᵀ·A
#   incoming  X = Aᵀ·B per plane:  dA = B·dXᵀ,  dB = A·dX
_contract_bwd_a(::True, dX, a, b) = Lux.batched_matmul(dX, b)
_contract_bwd_a(::False, dX, a, b) = Lux.batched_matmul(b, Lux.batched_transpose(dX))
_contract_bwd_b(::True, dX, a, b) = Lux.batched_matmul(Lux.batched_transpose(dX), a)
_contract_bwd_b(::False, dX, a, b) = Lux.batched_matmul(a, dX)

"""
    trimul_argtypes(stage, C, H, p, hb, hm, T=Float32, Ta=T) -> Tuple

The argument types of one stage's binary, in slot order (the buffers as `AbstractArray{T}`, then the scalars,
then the compile-time `Val`s), for `ka_compile`. `p` holds the tunables (`trimul_tunables`). `T` is the storage type
of the data and parameters (`Float32`, `Float16`, `BFloat16`), `Ta` that of `a`, `b` and the contraction result `X`:
`T`, or `Float32` for 16-bit data on the [`HalfSafe`](@ref) path, whose contraction runs in Float32. All arithmetic in
the kernels is `Float32`. The binding order is [`trimul_args`](@ref)'s, pinned by `test/kernels/trimul/op.test.jl`.
"""
function trimul_argtypes(stage::Symbol, C::Int, H::Int, p, hb::Bool, hm::Bool, ::Type{T}=Float32, ::Type{Ta}=T) where {T,Ta}
    F, A, AA = Float32, AbstractArray{T}, AbstractArray{Ta}
    return stage === :ln_in ? (A, A, A, A, Int32, Int32, Int32, F, Val{C}, Val{p.TB}, Val{p.NT}, Val{false}) :
           stage === :ln_out ? (A, AA, A, A, Int32, Int32, Int32, F, Val{H}, Val{p.TB}, Val{p.NT}, Val{true}) :
           stage === :glu ? (AA, AA, A, A, AbstractArray{Bool}, Int32, Int32, Int32, Int32,
        Val{H}, Val{p.NTE}, Val{hb}, Val{hm}) :
           stage === :gate ? (A, A, A, A, A, Int32, Int32, Val{C}, Val{p.NTE}, Val{hb}) :
           stage === :gate_bwd ? (A, A, A, A, A, Int32, Int32, Val{C}, Val{p.NTE}, Val{hb}) :
           stage === :glu_bwd ? (A, AA, AA, A, AbstractArray{Bool}, Int32, Int32, Int32, Int32,
        Val{H}, Val{p.NTE}, Val{hb}, Val{hm}) :
           stage === :ln_in_bwd ? (A, A, A, A, A, A, Int32, Int32, Int32, Int32, F,
        Val{C}, Val{p.TB}, Val{p.NT}, Val{false}, Val{true}) :
           stage === :ln_out_bwd ? (AA, AA, A, A, A, A, Int32, Int32, Int32, Int32, F,
        Val{H}, Val{p.TB}, Val{p.NT}, Val{true}, Val{false}) :
           throw(ArgumentError("no TriMul stage `:$stage`; stages are $(TRIMUL_STAGES) and $(TRIMUL_BWD_STAGES)"))
end

const TRIMUL_STAGES = (:ln_in, :glu, :ln_out, :gate)
const TRIMUL_BWD_STAGES = (:gate_bwd, :glu_bwd, :ln_out_bwd, :ln_in_bwd)
const _LN_STAGES = (:ln_in, :ln_out, :ln_in_bwd, :ln_out_bwd)
trimul_stage_kernel(stage::Symbol) =
    stage in (:ln_in, :ln_out) ? trimul_ln! : stage in (:ln_in_bwd, :ln_out_bwd) ? trimul_ln_bwd! :
    stage === :glu ? trimul_glu! : stage === :gate ? trimul_gate! :
    stage === :glu_bwd ? trimul_glu_bwd! : stage === :gate_bwd ? trimul_gate_bwd! :
    throw(ArgumentError("no TriMul stage `:$stage`"))
# Threads per group, and what one group covers (the binary's `tile`): a LayerNorm group covers TB tokens, an
# elementwise group NTE elements.
trimul_stage_threads(stage::Symbol, p) = stage in _LN_STAGES ? p.NT : p.NTE
trimul_stage_tile(stage::Symbol, p) = stage in _LN_STAGES ? p.TB : p.NTE
