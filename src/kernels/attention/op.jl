# Attention as a KernelDispatch op: `SDPA`, and how its operands become what every kernel reads.
#
# Everything generic — selection, variants and their manifest, binding a binary's arguments, eager
# launch, embedding in a Reactant trace, the Enzyme rule — is KernelDispatch'. The kernels are in their own
# folders (`default/`: `FlashScalar`, `mma/`: `FlashMMA`), what they share in `common.jl`, and each launch's
# argument list in `stage_args.jl` (pinned by `test/kernels/attention/stage_args.test.jl`).

"""
    SDPA

The attention op: `SDPA()(q, k, v, mask, bias) -> (o, lse)`. `q`, `k`, `v` are `[hd, H, Nq, Nj, B]`
(or a plain `[hd, H, N, B]` sequence), `mask` a KEEP mask and `bias` the pair bias, both optional.
Host arrays run `_sdpa_default` (`lse = nothing`); device arrays the selected kernel —
`use_kernel!(SDPA, :flash_mma)`.

# A fully masked key set
If every key of an `(outer index, batch)` slice is masked, its queries attend UNIFORMLY, as in OpenFold and
Boltz2 (whose finite `1e9·(mask - 1)` bias makes all logits equal): `o` is the mean of `v` over the `n` keys,
never NaN. The reverse gives `dV = dO / n` to every key and nothing to `q`, `k` or `bias` (the logits were
replaced). Every path follows it: `_sdpa_default`, the rolled chunk path and both kernels, which write
`lse = -Inf` for such a query as the marker their backward reads. Only a WHOLE slice is dead this way;
a single query made all `-Inf` by its own bias is not.
"""
struct SDPA <: KernelDispatch.AbstractKernelOp end
KernelDispatch.opname(::SDPA) = :sdpa
KernelDispatch.host(::SDPA, q, k, v, mask, bias) = (_sdpa_default(q, k, v, mask, bias), nothing)
# The registry (and each built-in kernel's calibration, beside its binaries) lives in KernelDispatch'
# default cache, `<cache root>/ops/LuxTriangleAttention.sdpa/<kernel>/`; `KERNELDISPATCH_CACHE` moves the root.

# --- operands -------------------------------------------------------------------------------------


"""
    _seq5(x)

A plain sequence's `[hd, H, N, B]` operand as the rank-5 `[hd, H, N, 1, B]` every kernel speaks:
attention over `N` batched over an outer extent of ONE. A pure reshape — the memory order is
identical.
"""
function _seq5(x::AbstractArray{T,4}) where {T}
    hd, H, N, B = size(x)
    return reshape(x, hd, H, N, 1, B)
end
_seq(x) = ndims(x) == 4 ? _seq5(x) : x
_f32(x) = realtype(eltype(x)) === Float32 ? x : Float32.(x)
const NEG_INF_F32 = -floatmax(Float32)

"""
    _sdpa_prep(q, k, v, mask, bias, skip) -> (q, k, v, mask, bias, d)

The caller's operands as every attention binary reads them: rank-5 `q/k/v` and a `[Nq, Nq, H, B]` bias,
all in the storage type (`q`'s: a `k`, `v` or bias of another precision is converted, see `_store`
and `_to_storage`), and a DROP mask `[Nq, Nj, B]` (the caller's is a KEEP mask). An absent bias or mask
is a 1-element placeholder when `skip` (the kernel has a specialisation that never reads it), else a
zero bias (adds nothing to any score) and an all-live mask. `d` holds the extents and flags.
"""
function _sdpa_prep(q, k, v, mask, bias, skip::Bool)
    q = _seq(q)
    T = realtype(eltype(q))
    _check_eltype(T)
    k, v = _store(T, _seq(k)), _store(T, _seq(v))
    hd, H, Nq, Nj, B = size(q)
    b = bias === nothing ?
        (skip ? KernelDispatch.device_zeros(q, T, 1) : KernelDispatch.device_zeros(q, T, Nq, Nq, H, B)) :
        reshape(realtype(eltype(bias)) === T ? bias : _to_storage(T, bias), Nq, Nq, H, B)
    m = mask === nothing ?
        (skip ? KernelDispatch.device_zeros(q, Bool, 1) : KernelDispatch.device_zeros(q, Bool, Nq, Nj, B)) :
        .!reshape(mask, Nq, Nj, B)
    d = (; T, hd, H, Nq, Nj, B, hasbias=bias !== nothing, hasmask=mask !== nothing)
    return q, k, v, m, b, d
end

# `x` in the storage type `T`. The binaries are compiled for ONE storage type per launch (their recorded
# `signature` has `T` for `q`, `k`, `v`, `dO`, `o` and the bias), and KernelDispatch refuses a launch that
# binds another; a `Float32` `k` beside `Float16` activations is the caller's mixed precision, so it is
# converted here, as the bias is, not reinterpreted and not refused.
_store(::Type{T}, x) where {T} = realtype(eltype(x)) === T ? x : T.(x)

# A bias converted to the storage type SATURATES at `±floatmax(T)/2` (`mask_value`) instead of
# overflowing to `±Inf`. The case it is for: a mask folded into the bias as `1e9·(mask - 1)` (OpenFold,
# Boltz) is finite in Float32 but `-Inf` in Float16 (max 65504), and a query whose every key got `-Inf`
# is `NaN`. Saturated, a masked key still gets weight `exp(-32752) = 0` beside any live key, exactly as
# masking. A query whose EVERY key is masked through the bias alone stays finite but attends by
# `softmax(q·k)`: the uniform weights of the `mask` argument (and, by rounding, of a Float32 `-1e9`) are
# not reproduced; such rows are padding. `max`/`min` rather than `clamp`, which traced arrays also take.
function _to_storage(::Type{T}, b) where {T}
    lo = Float32(mask_value(T))
    return T.(max.(min.(b, -lo), lo))
end

# The scalars every built-in stage takes after its buffers: scale, n, nouter, nh, mheads (see `stage_args`).
_scalars(d) = (Float32(inv(sqrt(d.hd))), Int32(d.Nq), Int32(d.Nj), Int32(d.H), Int32(d.H))
# `Σ_d o·dO`, laid out like `lse`, in Float32 whatever the storage type: the kernels read it as such.
# With the forward's output residual `e` (`output_residual`, `:flash_mma`) δ uses `o + e`, the Float32 output before its rounding.
_delta(o, dO, e=nothing) =
    permutedims(sum((e === nothing ? _f32(o) : _f32(o) .+ _f32(e)) .* _f32(dO); dims=1), (1, 3, 2, 4, 5))
# The pair bias with its two pair axes swapped (queries fastest), and back.
_pair_t(x, d) = d.hasbias ? permutedims(reshape(x, d.Nq, d.Nq, :), (2, 1, 3)) : x
# A plain sequence's results back at its own rank.
_finish(o, lse, q) = ndims(q) == 4 ?
    (reshape(o, size(q)), reshape(lse, 1, size(q, 3), size(q, 2), size(q, 4))) : (o, lse)
# A gradient in its argument's shape and element type (`dbias` accumulates in Float32).
_as(g, x) = (g = reshape(g, size(x)); realtype(eltype(g)) === realtype(eltype(x)) ? g : realtype(eltype(x)).(g))

_res(d) = (1, d.Nq, d.H, d.Nj, d.B)       # lse / delta
_full(d) = (d.hd, d.H, d.Nq, d.Nj, d.B)   # q-shaped
