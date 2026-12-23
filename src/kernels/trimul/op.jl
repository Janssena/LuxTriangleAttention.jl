# Triangle multiplication as a KernelDispatch op: `TriMul`, and which calls the kernels cover.
#
# The kernels are in their own folders (`default/`: `TriMulBlocked`, `functional/`: `TriMulFunctional`), what they share in
# `common.jl`, and how the layer's parameters are read and its gradients assembled in `params.jl`.

"""
    TriMul

The triangle-multiplication op: `TriMul()(layer, x, mask, ps, st) -> y`, the output of a
[`TriangleMultiplication`](@ref) `layer` (the layer's state is not changed by its forward, so the op returns the output
alone: an op's outputs are arrays). Host arrays run the layer's own forward; device arrays the selected
kernel (`KernelDispatch.use_kernel!(TriMul, name)`), `:default` unless changed. A layer routes here when built
with `use_kernel=true`.

The op takes the whole layer, not its arrays: the kernel fuses the input LayerNorm, reads every parameter of the
layer, and runs the layer's own forward for a configuration it does not cover.
"""
struct TriMul <: KernelDispatch.AbstractKernelOp end
KernelDispatch.opname(::TriMul) = :trimul
KernelDispatch.host(::TriMul, m, x, mask, ps, st) = first(_trimul_layer(m, x, mask, ps, st))

# --- what the kernel covers --------------------------------------------------------------------------------------------

# Why the kernel cannot run this call, or `nothing`.
function _trimul_unsupported(m, x, mask, ps, st)
    ndims(x) == 4 || return "it takes a rank-4 `[C, N, N, B]` input"
    T = realtype(eltype(x))                         # a traced array's `eltype` is a `TracedRNumber`
    T in (Float32, Float16, BFloat16) || return "it runs Float32, Float16 and BFloat16 data (got $T)"
    _all_eltype(ps, T) || return "its parameters must have the data's type ($T)"
    core = m.core
    _ln_activation(m.layer_norm) === identity && _ln_activation(core.layer_norm_out) === identity ||
        return "its LayerNorms must have no activation"
    all(g -> g.activation === Lux.sigmoid, _glus(core)) || return "its gates must be sigmoids"
    C, N, _, B = size(x)
    Int64(N)^2 * B * max(C, 4 * core.chn_hidden) < typemax(Int32) || return "N²·B·max(C, 4H) must fit Int32"
    if mask !== nothing
        realtype(eltype(mask)) === Bool || return "its mask must be Bool"
        length(mask) in (N^2, N^2 * B) || return "its mask must be [N, N, B] or [N, N]"
    end
    return nothing
end

_all_eltype(x::AbstractArray, ::Type{T}) where {T} = realtype(eltype(x)) === T
_all_eltype(x::Union{NamedTuple,Tuple}, ::Type{T}) where {T} = all(v -> _all_eltype(v, T), values(x))
_all_eltype(_, ::Type) = true
_ln_activation(l) = _inner_layernorm(l).activation
_glus(core::TriMulCore{True}) = (core.glu_ab.layer, core.glu_out.layer)
_glus(core::TriMulCore{False}) = (core.glu_a.layer, core.glu_b.layer, core.glu_out.layer)

function _trimul_fallback(why, m, x, mask, ps, st)
    @info "`TriMul`'s kernel does not run this call ($why); running the layer's own forward" maxlog = 1
    return first(_trimul_layer(m, x, mask, ps, st))
end


# Why the backward cannot run this call, or `nothing`: the forward's reasons, and the precision (Float32, plain contraction).
function _trimul_bwd_unsupported(m, x, mask, ps, st, dout)
    why = _trimul_unsupported(m, x, mask, ps, st)
    isnothing(why) || return why
    realtype(eltype(x)) === Float32 || return "the backward runs Float32 data only (got $(realtype(eltype(x))))"
    contraction_mode(x, st.core) isa FullPrecision || return "the backward does not cover folded (`fold_trimul`) parameters"
    size(dout) == size(x) && realtype(eltype(dout)) === Float32 || return "the output cotangent must be Float32 and shaped like the input"
    return nothing
end
