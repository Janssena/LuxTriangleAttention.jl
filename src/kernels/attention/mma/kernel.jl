# `:flash_mma`, attention's `FlashMMA` kernel: the op's `forward`/`backward` for it, and what it does around the binaries —
# the Float32 → 16-bit narrowing where the matrix units need it, and the fall-back to `:default`. The kernels are `forward.jl` and
# `backward.jl`, their tuning `tune.jl`.

"""
    FlashMMA

`:flash_mma`: the flash-attention kernel on the GPU's MATRIX units, built by [`tune_flash_mma!`](@ref).

MMA is *matrix multiply-accumulate*: the hardware operation `C += A·B` on a small tile (8×8
`simdgroup_matrix` on Metal; tensor cores on NVIDIA). A simdgroup owns a block of query rows and computes
`Q·Kᵀ` and `P·V` (and the backward products) a fragment at a time; only the row-wise softmax reductions
run on the lanes that hold the fragments. The fragment operations are per-backend hooks (`attention/mma/`),
Metal's in the extension. Contrast [`FlashScalar`](@ref), which uses plain per-thread arithmetic.
"""
struct FlashMMA <: KernelDispatch.AbstractKernel end

KernelDispatch.kernelname(::FlashMMA) = :flash_mma
KernelDispatch.source_tag(::FlashMMA) = flash_mma_source_tag() * "-" * _KEY_FORMAT

function KernelDispatch.forward(op::SDPA, k::FlashMMA, q0, k0, v0, mask, bias)
    T = eltype(q0)
    Tc = mma_compute_type(mma_backend(), T)
    (Tc === nothing || !mma_dim_runs(size(q0, 1))) && return _mma_fallback_forward(op, q0, k0, v0, mask, bias)
    if Tc !== T
        o, lse, rest... = _mma_forward(op, k, _narrow(Tc, q0), _narrow(Tc, k0), _narrow(Tc, v0), mask, _narrow(Tc, bias))
        return (_widen(T, o), lse, rest...)       # `rest`: the residual, kept at the type the kernel computed in
    end
    return _mma_forward(op, k, q0, k0, v0, mask, bias)
end

# `(o, lse)`, or `(o, lse, e)` with the output residual (`output_residual`, 16-bit storage): the backward takes either.
function _mma_forward(op, k, q0, k0, v0, mask, bias)
    q, kk, v, m, b, d = _sdpa_prep(q0, k0, v0, mask, bias, true)
    res = _mma_resid(d.T)
    a = (; o=OutArray(d.T, _full(d)), lse=OutArray(Float32, _res(d)), e=OutArray(d.T, res ? _full(d) : (1,)),
        q, k=kk, v, bias=b, mask=m)
    o, lse, e = call_binary(op, k, :fwd, stage_args(k, Val(:fwd), a, _scalars(d))...;
        key=_key(d), extent=_extent(d))
    o, lse = _finish(o, lse, q0)
    return res ? (o, lse, reshape(e, size(o))) : (o, lse)
end

function KernelDispatch.backward(op::SDPA, k::FlashMMA, (q0, k0, v0, mask, bias), res, (dO, _))
    o, lse = res[1], res[2]
    e = length(res) > 2 ? res[3] : nothing          # the forward's output residual, when it wrote one
    T = eltype(q0)
    Tc = mma_compute_type(mma_backend(), T)
    (isnothing(Tc) || !mma_dim_runs(size(q0, 1))) &&
        return _mma_fallback_backward(op, (q0, k0, v0, mask, bias), (o, lse), (dO, nothing))
    if Tc !== T
        dq, dk, dv, _, db = _mma_backward(op, k, (_narrow(Tc, q0), _narrow(Tc, k0), _narrow(Tc, v0), mask,
            _narrow(Tc, bias)), (_narrow(Tc, o), lse, e), (_narrow(Tc, dO), nothing))
        return (_widen(T, dq), _widen(T, dk), _widen(T, dv), nothing, db === nothing ? nothing : _widen(eltype(bias), db))
    end
    return _mma_backward(op, k, (q0, k0, v0, mask, bias), (o, lse, e), (dO, nothing))
end

# `:flash_mma`'s `dbias` buffer: the bias's own shape, accumulated with atomics, or (`DET_DBIAS`) one partial per outer slice,
# `[key, q, i, bh]`, summed by the op afterwards. The partials are Float32 `Nq²·Nj·H·B`, cubic in `Nq` for a triangle, and
# the kernel indexes them with Int32: a call that needs more than `DBIAS_PARTIAL_LIMIT` bytes (or 2³¹ - 1 elements) is refused
# rather than allowed to run out of memory or wrap around.
const DBIAS_PARTIAL_LIMIT = 8 << 30
function _mma_dbias_shape(d)
    DET_DBIAS || return (d.Nq, d.Nq, d.H, d.B)
    len = Int128(d.Nq)^2 * d.Nj * d.H * d.B
    (len < typemax(Int32) && 4len <= DBIAS_PARTIAL_LIMIT) || throw(ArgumentError(
        "deterministic `dbias` needs $(round(4len / 2^30; digits=1)) GiB of partials for Nq=$(d.Nq), outer extent $(d.Nj), " *
        "$(d.H * d.B) head slices (limit $(DBIAS_PARTIAL_LIMIT >> 30) GiB, indices are 32-bit). Split the call (smaller batch or " *
        "chunked outer axis), or turn it off: `set_preferences!(LuxTriangleAttention, \"deterministic_dbias\" => false)`."))
    return (d.Nq, d.Nq, d.Nj, d.H * d.B)
end

function _mma_backward(op, k, (q0, k0, v0, mask, bias), (o, lse, e), (dO, _))
    q, kk, v, m, b, d = _sdpa_prep(q0, k0, v0, mask, bias, true)
    o, dO, lse =reshape(o, _full(d)), _store(d.T, reshape(dO, _full(d))), reshape(lse, _res(d))
    e = e === nothing ? nothing : reshape(e, _full(d))
    s, key, extent = _scalars(d), _key(d), _extent(d)
    a = (; q, k=kk, v, bias=b, mask=m, dO, lse, delta=_delta(o, dO, e),
        dq=OutArray(d.T, _full(d)), dk=OutArray(d.T, _full(d)), dv=OutArray(d.T, _full(d)),
        dbias=OutArray(Float32, d.hasbias ? _mma_dbias_shape(d) : (1,); zero=true))
    dk, dv, db = call_binary(op, k, :dkv, stage_args(k, Val(:dkv), a, s)...; key, extent)
    dq, = call_binary(op, k, :dq, stage_args(k, Val(:dq), a, s)...; key, extent)
    d.hasbias && DET_DBIAS && (db = reshape(sum(db; dims=3), d.Nq, d.Nq, d.H, d.B))   # over the outer slices, in a fixed order
    return (_as(dq, q0), _as(dk, k0), _as(dv, v0), nothing, d.hasbias ? _as(db, bias) : nothing)
end

# Where a device's matrix units do not take a storage type (CUDA: Float32, whose tensor-core operand would be TF32,
# too coarse to use silently), `:flash_mma` computes the call at the type they do take (`mma_compute_type`):
# the floating-point inputs are cast down, saturating, and the results cast back to the caller's types. Float32 data
# on an NVIDIA GPU is therefore rounded to Float16 INSIDE this kernel (relative error ~1e-3, like Float16 storage),
# accumulated in Float32 as always. `:default` is the kernel that keeps Float32 exact. A type with no such
# fallback type (Float64, or a GPU without tensor cores) runs `:default` instead.
#
# SATURATING because a plain cast sends |x| > floatmax(Float16) = 65504 to ±Inf, and a Float32 bias carries
# masking values like -1e9: saturated they still mean "masked" and stay finite, so a fully masked row stays uniform.
_narrow(::Type, ::Nothing) = nothing
_narrow(::Type{Tc}, x::AbstractArray) where {Tc} =
    eltype(x) <: AbstractFloat && eltype(x) !== Tc ? Tc.(clamp.(x, -floatmax(Tc), floatmax(Tc))) : x
_widen(::Type, ::Nothing) = nothing
_widen(::Type{T}, x::AbstractArray) where {T} = eltype(x) === T ? x : T.(x)

function _mma_fallback_forward(op, args...)
    @info "`:flash_mma` cannot run this storage type or head dimension on this device; running `:default`" maxlog = 1
    return KernelDispatch.forward(op, FlashScalar(), args...)
end
function _mma_fallback_backward(op, args...)
    @info "`:flash_mma` cannot run this storage type or head dimension on this device; running `:default`" maxlog = 1
    return KernelDispatch.backward(op, FlashScalar(), args...)
end
